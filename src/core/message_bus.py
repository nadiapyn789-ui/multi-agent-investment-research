"""
Message Bus - Agent间通信基础设施
支持发布/订阅模式、请求/响应模式、广播等通信模式
"""

import asyncio
import time
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict


class MessageType(Enum):
    """消息类型"""
    REQUEST = "request"
    RESPONSE = "response"
    BROADCAST = "broadcast"
    COLLABORATION_REQUEST = "collaboration_request"
    COLLABORATION_RESPONSE = "collaboration_response"
    STATUS_UPDATE = "status_update"
    DATA_SHARE = "data_share"
    CONSENSUS_VOTE = "consensus_vote"
    PRIORITY_ALERT = "priority_alert"


class MessagePriority(Enum):
    """消息优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class Message:
    """消息体"""
    sender_id: str
    receiver_id: str
    msg_type: MessageType
    content: Any
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    priority: MessagePriority = MessagePriority.NORMAL
    correlation_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    ttl: float = 300.0  # Time to live (seconds)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        return time.time() - self.timestamp > self.ttl


@dataclass
class MessageEnvelope:
    """消息信封 - 用于路由"""
    message: Message
    delivery_attempts: int = 0
    max_attempts: int = 3
    acknowledged: bool = False


class TopicSubscription:
    """主题订阅"""

    def __init__(self, topic: str, handler: Callable, filter_fn: Optional[Callable] = None):
        self.topic = topic
        self.handler = handler
        self.filter_fn = filter_fn
        self.created_at = time.time()
        self.message_count = 0


class MessageBus:
    """
    消息总线 - 多Agent通信核心

    Features:
    - 点对点通信
    - 发布/订阅模式
    - 请求/响应模式 (带超时)
    - 消息优先级队列
    - 消息持久化
    - 死信队列
    - 消息追踪
    """

    def __init__(self, max_queue_size: int = 10000):
        self._subscribers: Dict[str, Callable] = {}
        self._topic_subscriptions: Dict[str, List[TopicSubscription]] = defaultdict(list)
        self._queues: Dict[str, asyncio.PriorityQueue] = {}
        self._pending_responses: Dict[str, asyncio.Future] = {}
        self._message_history: List[Message] = []
        self._dead_letters: List[MessageEnvelope] = []
        self._max_queue_size = max_queue_size
        self._metrics = MessageBusMetrics()
        self._running = False

    async def start(self) -> None:
        """启动消息总线"""
        self._running = True
        asyncio.create_task(self._process_expired_messages())

    async def stop(self) -> None:
        """停止消息总线"""
        self._running = False

    # ==================== Core Messaging ====================

    def subscribe(self, agent_id: str, handler: Callable) -> None:
        """订阅消息"""
        self._subscribers[agent_id] = handler
        if agent_id not in self._queues:
            self._queues[agent_id] = asyncio.PriorityQueue(self._max_queue_size)

    def unsubscribe(self, agent_id: str) -> None:
        """取消订阅"""
        self._subscribers.pop(agent_id, None)
        self._queues.pop(agent_id, None)

    def subscribe_topic(self, topic: str, handler: Callable,
                        filter_fn: Optional[Callable] = None) -> None:
        """订阅主题"""
        sub = TopicSubscription(topic, handler, filter_fn)
        self._topic_subscriptions[topic].append(sub)

    async def publish(self, message: Message) -> None:
        """发布消息"""
        self._metrics.messages_sent += 1
        self._message_history.append(message)

        envelope = MessageEnvelope(message=message)

        if message.receiver_id == "*":
            # 广播
            await self._broadcast(envelope)
        elif message.receiver_id in self._subscribers:
            # 点对点
            await self._deliver(envelope)
        else:
            # 目标不存在，放入死信队列
            self._dead_letters.append(envelope)
            self._metrics.dead_letters += 1

    async def publish_to_topic(self, topic: str, message: Message) -> None:
        """发布到主题"""
        subscriptions = self._topic_subscriptions.get(topic, [])
        for sub in subscriptions:
            if sub.filter_fn is None or sub.filter_fn(message):
                try:
                    if asyncio.iscoroutinefunction(sub.handler):
                        await sub.handler(message)
                    else:
                        sub.handler(message)
                    sub.message_count += 1
                except Exception:
                    self._metrics.delivery_failures += 1

    async def request_response(self, message: Message, timeout: float = 30.0) -> Any:
        """请求-响应模式"""
        correlation_id = message.message_id
        message.correlation_id = correlation_id

        future = asyncio.get_event_loop().create_future()
        self._pending_responses[correlation_id] = future

        await self.publish(message)

        try:
            response = await asyncio.wait_for(future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            self._metrics.timeouts += 1
            raise TimeoutError(
                f"No response from {message.receiver_id} within {timeout}s"
            )
        finally:
            self._pending_responses.pop(correlation_id, None)

    async def wait_for_response(self, requester_id: str, responder_id: str,
                                timeout: float = 60.0) -> Any:
        """等待指定Agent的响应"""
        future = asyncio.get_event_loop().create_future()
        key = f"{requester_id}:{responder_id}"
        self._pending_responses[key] = future

        try:
            response = await asyncio.wait_for(future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            raise TimeoutError(f"Timeout waiting for response from {responder_id}")
        finally:
            self._pending_responses.pop(key, None)

    # ==================== Internal ====================

    async def _deliver(self, envelope: MessageEnvelope) -> None:
        """投递消息"""
        message = envelope.message
        handler = self._subscribers.get(message.receiver_id)

        if handler:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(message)
                else:
                    handler(message)
                envelope.acknowledged = True
                self._metrics.messages_delivered += 1

                # 检查是否是响应消息，如果是则解析pending future
                if message.correlation_id and message.correlation_id in self._pending_responses:
                    self._pending_responses[message.correlation_id].set_result(message.content)

                # 检查是否是协作响应
                key = f"{message.receiver_id}:{message.sender_id}"
                if key in self._pending_responses:
                    self._pending_responses[key].set_result(message.content)

            except Exception:
                envelope.delivery_attempts += 1
                if envelope.delivery_attempts >= envelope.max_attempts:
                    self._dead_letters.append(envelope)
                    self._metrics.dead_letters += 1
                else:
                    # 重试
                    await asyncio.sleep(0.1 * envelope.delivery_attempts)
                    await self._deliver(envelope)

    async def _broadcast(self, envelope: MessageEnvelope) -> None:
        """广播消息"""
        message = envelope.message
        for agent_id, handler in self._subscribers.items():
            if agent_id != message.sender_id:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(message)
                    else:
                        handler(message)
                except Exception:
                    pass
        self._metrics.broadcasts += 1

    async def _process_expired_messages(self) -> None:
        """清理过期消息"""
        while self._running:
            await asyncio.sleep(60)
            current_time = time.time()
            self._message_history = [
                m for m in self._message_history
                if current_time - m.timestamp < 3600  # 保留1小时
            ]

    # ==================== Consensus ====================

    async def collect_votes(self, topic: str, voters: List[str],
                           timeout: float = 30.0) -> Dict[str, Any]:
        """收集多Agent投票结果"""
        votes: Dict[str, Any] = {}
        vote_futures = {}

        for voter_id in voters:
            future = asyncio.get_event_loop().create_future()
            key = f"vote_{topic}_{voter_id}"
            self._pending_responses[key] = future
            vote_futures[voter_id] = future

        # 等待所有投票
        try:
            done, pending = await asyncio.wait(
                vote_futures.values(),
                timeout=timeout,
                return_when=asyncio.ALL_COMPLETED
            )
            for voter_id, future in vote_futures.items():
                if future in done and not future.cancelled():
                    votes[voter_id] = future.result()
        except Exception:
            pass

        return votes

    # ==================== Metrics ====================

    def get_metrics(self) -> Dict[str, int]:
        """获取总线指标"""
        return {
            "messages_sent": self._metrics.messages_sent,
            "messages_delivered": self._metrics.messages_delivered,
            "dead_letters": self._metrics.dead_letters,
            "timeouts": self._metrics.timeouts,
            "broadcasts": self._metrics.broadcasts,
            "active_subscribers": len(self._subscribers),
        }

    def get_message_trace(self, correlation_id: str) -> List[Message]:
        """追踪消息链路"""
        return [
            m for m in self._message_history
            if m.correlation_id == correlation_id or m.message_id == correlation_id
        ]


@dataclass
class MessageBusMetrics:
    """消息总线指标"""
    messages_sent: int = 0
    messages_delivered: int = 0
    dead_letters: int = 0
    delivery_failures: int = 0
    timeouts: int = 0
    broadcasts: int = 0
