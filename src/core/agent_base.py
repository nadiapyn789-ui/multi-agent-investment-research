"""
Agent Base Class - 所有Agent的抽象基类
实现了Agent生命周期管理、工具注册、状态追踪等核心能力
"""

import asyncio
import uuid
import time
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable, Type
from collections import defaultdict

from .message_bus import MessageBus, Message, MessageType
from .memory import MemoryStore


class AgentState(Enum):
    """Agent状态机"""
    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING = "executing"
    WAITING = "waiting"
    COLLABORATING = "collaborating"
    ERROR = "error"
    COMPLETED = "completed"


class AgentCapability(Enum):
    """Agent能力标签"""
    MACRO_ANALYSIS = "macro_analysis"
    TECHNICAL_ANALYSIS = "technical_analysis"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    RISK_ASSESSMENT = "risk_assessment"
    KNOWLEDGE_GRAPH = "knowledge_graph"
    QUANTITATIVE = "quantitative"
    PORTFOLIO_OPTIMIZATION = "portfolio_optimization"
    DATA_RETRIEVAL = "data_retrieval"
    REPORT_GENERATION = "report_generation"


@dataclass
class AgentContext:
    """Agent执行上下文"""
    task_id: str
    parent_task_id: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    dependency_results: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class AgentResult:
    """Agent执行结果"""
    agent_id: str
    task_id: str
    success: bool
    data: Any = None
    confidence: float = 0.0
    reasoning_chain: List[str] = field(default_factory=list)
    tokens_used: int = 0
    execution_time: float = 0.0
    sub_results: List["AgentResult"] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class Tool:
    """Agent可调用的工具"""
    name: str
    description: str
    func: Callable
    parameters_schema: Dict[str, Any]
    required_capabilities: List[AgentCapability] = field(default_factory=list)


class ReasoningStep:
    """推理链中的单个步骤"""

    def __init__(self, step_type: str, content: str, evidence: Optional[Dict] = None):
        self.step_type = step_type
        self.content = content
        self.evidence = evidence or {}
        self.timestamp = time.time()

    def to_dict(self) -> Dict:
        return {
            "type": self.step_type,
            "content": self.content,
            "evidence": self.evidence,
            "timestamp": self.timestamp,
        }


class AgentBase(ABC):
    """
    Agent基类 - 实现核心Agent功能

    Features:
    - 生命周期管理 (初始化 -> 执行 -> 清理)
    - 工具注册与调用
    - 消息通信
    - 记忆存储
    - 推理链追踪
    - 状态机管理
    - 自我反思与修正
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: str = "BaseAgent",
        capabilities: Optional[List[AgentCapability]] = None,
        message_bus: Optional[MessageBus] = None,
        memory: Optional[MemoryStore] = None,
        llm_config: Optional[Dict] = None,
    ):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.name = name
        self.capabilities = capabilities or []
        self.message_bus = message_bus
        self.memory = memory or MemoryStore()
        self.llm_config = llm_config or {}

        self.state = AgentState.IDLE
        self._tools: Dict[str, Tool] = {}
        self._reasoning_chain: List[ReasoningStep] = []
        self._execution_history: List[AgentResult] = []
        self._observers: List[Callable] = []
        self._max_retries = 3
        self._reflection_threshold = 0.6  # 置信度低于此值触发自我反思

        # 注册消息处理
        if self.message_bus:
            self.message_bus.subscribe(self.agent_id, self._handle_message)

    # ==================== Lifecycle ====================

    async def initialize(self) -> None:
        """初始化Agent，加载必要资源"""
        self._register_default_tools()
        await self._load_knowledge_base()
        self._transition_state(AgentState.IDLE)

    async def execute(self, context: AgentContext) -> AgentResult:
        """
        主执行流程 - 包含完整的推理链

        Flow:
        1. 理解任务 (Comprehend)
        2. 规划步骤 (Plan)
        3. 执行推理 (Reason)
        4. 自我反思 (Reflect)
        5. 生成结果 (Synthesize)
        """
        start_time = time.time()
        self._reasoning_chain = []
        self._transition_state(AgentState.THINKING)

        try:
            # Step 1: 任务理解
            self._add_reasoning_step("comprehend", f"接收任务: {context.task_id}")
            task_understanding = await self._comprehend_task(context)

            # Step 2: 规划
            self._add_reasoning_step("plan", "制定执行计划")
            execution_plan = await self._plan_execution(task_understanding, context)

            # Step 3: 执行推理
            self._transition_state(AgentState.EXECUTING)
            raw_result = await self._execute_reasoning(execution_plan, context)

            # Step 4: 自我反思
            confidence = await self._assess_confidence(raw_result, context)
            if confidence < self._reflection_threshold:
                self._add_reasoning_step("reflect", f"置信度 {confidence:.2f} 低于阈值，触发反思")
                raw_result = await self._self_reflect(raw_result, context)
                confidence = await self._assess_confidence(raw_result, context)

            # Step 5: 综合输出
            self._transition_state(AgentState.COMPLETED)
            result = AgentResult(
                agent_id=self.agent_id,
                task_id=context.task_id,
                success=True,
                data=raw_result,
                confidence=confidence,
                reasoning_chain=[step.content for step in self._reasoning_chain],
                execution_time=time.time() - start_time,
            )

            self._execution_history.append(result)
            await self._store_experience(result)
            return result

        except Exception as e:
            self._transition_state(AgentState.ERROR)
            return AgentResult(
                agent_id=self.agent_id,
                task_id=context.task_id,
                success=False,
                error=str(e),
                reasoning_chain=[step.content for step in self._reasoning_chain],
                execution_time=time.time() - start_time,
            )

    async def shutdown(self) -> None:
        """清理资源"""
        if self.message_bus:
            self.message_bus.unsubscribe(self.agent_id)
        self._transition_state(AgentState.IDLE)

    # ==================== Abstract Methods ====================

    @abstractmethod
    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        """理解并解析任务"""
        pass

    @abstractmethod
    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        """制定执行计划"""
        pass

    @abstractmethod
    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        """执行核心推理逻辑"""
        pass

    @abstractmethod
    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        """评估结果置信度"""
        pass

    # ==================== Tool Management ====================

    def register_tool(self, tool: Tool) -> None:
        """注册工具"""
        self._tools[tool.name] = tool

    async def call_tool(self, tool_name: str, **kwargs) -> Any:
        """调用已注册的工具"""
        if tool_name not in self._tools:
            raise ValueError(f"Tool '{tool_name}' not registered for agent {self.name}")

        tool = self._tools[tool_name]
        self._add_reasoning_step("tool_call", f"调用工具: {tool_name}")

        try:
            if asyncio.iscoroutinefunction(tool.func):
                result = await tool.func(**kwargs)
            else:
                result = tool.func(**kwargs)
            return result
        except Exception as e:
            self._add_reasoning_step("tool_error", f"工具调用失败: {tool_name} - {str(e)}")
            raise

    def _register_default_tools(self) -> None:
        """注册默认工具集 - 子类可覆盖"""
        pass

    # ==================== Communication ====================

    async def send_message(self, target_agent_id: str, content: Any,
                           msg_type: MessageType = MessageType.REQUEST) -> None:
        """发送消息给其他Agent"""
        if not self.message_bus:
            raise RuntimeError("MessageBus not configured")

        message = Message(
            sender_id=self.agent_id,
            receiver_id=target_agent_id,
            msg_type=msg_type,
            content=content,
        )
        await self.message_bus.publish(message)

    async def request_collaboration(self, target_agent_id: str, task: Dict) -> Any:
        """请求其他Agent协作"""
        self._transition_state(AgentState.COLLABORATING)
        self._add_reasoning_step("collaborate", f"请求 {target_agent_id} 协作")

        await self.send_message(target_agent_id, task, MessageType.COLLABORATION_REQUEST)
        response = await self.message_bus.wait_for_response(
            self.agent_id, target_agent_id, timeout=60.0
        )
        self._transition_state(AgentState.EXECUTING)
        return response

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        if message.msg_type == MessageType.COLLABORATION_REQUEST:
            result = await self._handle_collaboration(message.content)
            await self.send_message(
                message.sender_id, result, MessageType.COLLABORATION_RESPONSE
            )

    async def _handle_collaboration(self, task: Dict) -> Any:
        """处理协作请求 - 子类可覆盖"""
        context = AgentContext(
            task_id=f"collab_{uuid.uuid4().hex[:8]}",
            parameters=task,
        )
        result = await self.execute(context)
        return result.data

    # ==================== Reflection & Learning ====================

    async def _self_reflect(self, result: Any, context: AgentContext) -> Any:
        """
        自我反思机制 - 当置信度不足时触发

        Strategies:
        1. 检查推理链一致性
        2. 验证证据充分性
        3. 考虑反面论据
        4. 必要时重新推理
        """
        self._add_reasoning_step("reflect", "开始自我反思...")

        # 检查推理链是否有逻辑断裂
        chain_valid = self._validate_reasoning_chain()
        if not chain_valid:
            self._add_reasoning_step("reflect", "推理链存在断裂，重新规划")
            new_plan = await self._plan_execution(
                {"task": context.parameters, "previous_result": result},
                context
            )
            result = await self._execute_reasoning(new_plan, context)

        return result

    def _validate_reasoning_chain(self) -> bool:
        """验证推理链完整性"""
        if len(self._reasoning_chain) < 2:
            return False
        # 检查是否有连续的工具错误
        error_count = sum(1 for s in self._reasoning_chain if "error" in s.step_type)
        return error_count < self._max_retries

    async def _store_experience(self, result: AgentResult) -> None:
        """将执行经验存入记忆"""
        experience = {
            "task_id": result.task_id,
            "success": result.success,
            "confidence": result.confidence,
            "reasoning_steps": len(result.reasoning_chain),
            "execution_time": result.execution_time,
        }
        self.memory.store(f"experience_{result.task_id}", experience)

    async def _load_knowledge_base(self) -> None:
        """加载知识库 - 子类可覆盖"""
        pass

    # ==================== State Management ====================

    def _transition_state(self, new_state: AgentState) -> None:
        """状态转换"""
        old_state = self.state
        self.state = new_state
        for observer in self._observers:
            observer(self.agent_id, old_state, new_state)

    def add_state_observer(self, observer: Callable) -> None:
        """添加状态观察者"""
        self._observers.append(observer)

    # ==================== Reasoning Chain ====================

    def _add_reasoning_step(self, step_type: str, content: str,
                            evidence: Optional[Dict] = None) -> None:
        """添加推理步骤"""
        step = ReasoningStep(step_type, content, evidence)
        self._reasoning_chain.append(step)

    def get_reasoning_trace(self) -> List[Dict]:
        """获取完整推理链"""
        return [step.to_dict() for step in self._reasoning_chain]

    # ==================== Utility ====================

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(id={self.agent_id[:8]}, state={self.state.value})>"
