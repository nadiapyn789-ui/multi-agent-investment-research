"""
Memory System - 多层次记忆系统
包含短期记忆、长期记忆、情景记忆和语义记忆
"""

import time
import json
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from collections import OrderedDict
import numpy as np


@dataclass
class MemoryEntry:
    """记忆条目"""
    key: str
    value: Any
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    importance: float = 0.5
    decay_rate: float = 0.01
    tags: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None

    @property
    def relevance_score(self) -> float:
        """计算当前相关性分数 (考虑时间衰减)"""
        age = time.time() - self.timestamp
        time_factor = np.exp(-self.decay_rate * age / 3600)  # 按小时衰减
        access_factor = min(1.0, self.access_count / 10.0)
        return self.importance * time_factor * (1 + 0.2 * access_factor)


class MemoryStore:
    """
    基础记忆存储

    Features:
    - LRU缓存策略
    - 重要性评分
    - 时间衰减
    - 标签检索
    """

    def __init__(self, max_size: int = 10000):
        self._store: OrderedDict[str, MemoryEntry] = OrderedDict()
        self._max_size = max_size

    def store(self, key: str, value: Any, importance: float = 0.5,
              tags: Optional[List[str]] = None) -> None:
        """存储记忆"""
        if len(self._store) >= self._max_size:
            self._evict()

        entry = MemoryEntry(
            key=key,
            value=value,
            importance=importance,
            tags=tags or [],
        )
        self._store[key] = entry

    def retrieve(self, key: str) -> Optional[Any]:
        """检索记忆"""
        entry = self._store.get(key)
        if entry:
            entry.access_count += 1
            self._store.move_to_end(key)
            return entry.value
        return None

    def search_by_tags(self, tags: List[str], top_k: int = 10) -> List[MemoryEntry]:
        """按标签搜索"""
        matching = [
            entry for entry in self._store.values()
            if any(tag in entry.tags for tag in tags)
        ]
        matching.sort(key=lambda e: e.relevance_score, reverse=True)
        return matching[:top_k]

    def get_recent(self, n: int = 10) -> List[MemoryEntry]:
        """获取最近的记忆"""
        entries = list(self._store.values())
        entries.sort(key=lambda e: e.timestamp, reverse=True)
        return entries[:n]

    def _evict(self) -> None:
        """淘汰策略: 移除相关性最低的条目"""
        if not self._store:
            return
        min_entry = min(self._store.values(), key=lambda e: e.relevance_score)
        del self._store[min_entry.key]

    def __len__(self) -> int:
        return len(self._store)


class ConversationMemory:
    """
    对话记忆 - 跟踪Agent间的对话历史

    支持滑动窗口和摘要压缩
    """

    def __init__(self, max_turns: int = 100, summary_threshold: int = 50):
        self._history: List[Dict[str, Any]] = []
        self._summaries: List[str] = []
        self._max_turns = max_turns
        self._summary_threshold = summary_threshold

    def add_turn(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """添加对话轮次"""
        turn = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }
        self._history.append(turn)

        if len(self._history) > self._max_turns:
            self._compress()

    def get_context(self, last_n: int = 20) -> List[Dict]:
        """获取对话上下文"""
        return self._history[-last_n:]

    def get_full_context(self) -> Dict:
        """获取完整上下文(含摘要)"""
        return {
            "summaries": self._summaries,
            "recent_history": self._history[-20:],
            "total_turns": len(self._history) + sum(len(s) for s in self._summaries),
        }

    def _compress(self) -> None:
        """压缩早期对话为摘要"""
        to_summarize = self._history[:self._summary_threshold]
        # 简化摘要: 提取关键信息
        summary_parts = []
        for turn in to_summarize:
            if len(turn["content"]) > 100:
                summary_parts.append(f"[{turn['role']}]: {turn['content'][:100]}...")
            else:
                summary_parts.append(f"[{turn['role']}]: {turn['content']}")
        self._summaries.append("\n".join(summary_parts[-10:]))
        self._history = self._history[self._summary_threshold:]

    def clear(self) -> None:
        self._history = []
        self._summaries = []


class EpisodicMemory:
    """
    情景记忆 - 存储完整的分析经历

    用于经验复用和模式识别
    """

    def __init__(self, max_episodes: int = 1000):
        self._episodes: List[Dict[str, Any]] = []
        self._max_episodes = max_episodes
        self._index: Dict[str, List[int]] = {}  # tag -> episode indices

    def store_episode(self, episode: Dict[str, Any]) -> str:
        """存储一次完整分析经历"""
        episode_id = hashlib.md5(
            json.dumps(episode, default=str, sort_keys=True).encode()
        ).hexdigest()[:12]

        episode["episode_id"] = episode_id
        episode["stored_at"] = time.time()
        self._episodes.append(episode)

        # 索引
        for tag in episode.get("tags", []):
            if tag not in self._index:
                self._index[tag] = []
            self._index[tag].append(len(self._episodes) - 1)

        if len(self._episodes) > self._max_episodes:
            self._episodes.pop(0)
            self._rebuild_index()

        return episode_id

    def recall_similar(self, query_tags: List[str], top_k: int = 5) -> List[Dict]:
        """回忆相似经历"""
        scores: Dict[int, float] = {}
        for tag in query_tags:
            for idx in self._index.get(tag, []):
                scores[idx] = scores.get(idx, 0) + 1.0

        sorted_indices = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
        return [self._episodes[i] for i in sorted_indices[:top_k]]

    def get_success_patterns(self, target_type: str) -> List[Dict]:
        """获取成功模式"""
        return [
            ep for ep in self._episodes
            if ep.get("success", False) and ep.get("target_type") == target_type
        ]

    def _rebuild_index(self) -> None:
        """重建索引"""
        self._index = {}
        for i, ep in enumerate(self._episodes):
            for tag in ep.get("tags", []):
                if tag not in self._index:
                    self._index[tag] = []
                self._index[tag].append(i)


class SemanticMemory:
    """
    语义记忆 - 基于向量相似度的知识检索

    用于存储和检索领域知识
    """

    def __init__(self, dimension: int = 768):
        self._entries: List[Dict[str, Any]] = []
        self._embeddings: List[np.ndarray] = []
        self._dimension = dimension

    def add(self, text: str, metadata: Dict[str, Any],
            embedding: Optional[np.ndarray] = None) -> None:
        """添加语义记忆"""
        if embedding is None:
            embedding = self._simple_hash_embedding(text)

        self._entries.append({"text": text, "metadata": metadata, "timestamp": time.time()})
        self._embeddings.append(embedding)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """语义搜索"""
        if not self._embeddings:
            return []

        # 余弦相似度
        similarities = []
        for emb in self._embeddings:
            sim = np.dot(query_embedding, emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(emb) + 1e-8
            )
            similarities.append(sim)

        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [
            {**self._entries[i], "similarity": similarities[i]}
            for i in top_indices
            if similarities[i] > 0.3  # 阈值过滤
        ]

    def _simple_hash_embedding(self, text: str) -> np.ndarray:
        """简单哈希嵌入(生产环境应使用真实embedding模型)"""
        hash_bytes = hashlib.sha256(text.encode()).digest()
        # 将hash展开到目标维度
        np.random.seed(int.from_bytes(hash_bytes[:4], "big"))
        return np.random.randn(self._dimension).astype(np.float32)
