"""
LLM Router - 智能LLM路由
根据任务类型自动选择最优LLM，支持降级和负载均衡
"""

import asyncio
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum


class LLMProvider(Enum):
    DEEPSEEK = "deepseek"
    CLAUDE = "claude"
    GPT4 = "gpt4"
    MIMO = "mimo"
    QWEN = "qwen"


@dataclass
class LLMEndpoint:
    """LLM端点配置"""
    provider: LLMProvider
    model: str
    api_key: str = ""
    base_url: str = ""
    max_tokens: int = 4096
    temperature: float = 0.3
    rate_limit: int = 60  # requests per minute
    priority: int = 0
    is_healthy: bool = True
    last_error_time: float = 0.0
    total_requests: int = 0
    total_tokens: int = 0
    avg_latency: float = 0.0


@dataclass
class LLMRequest:
    """LLM请求"""
    task_type: str
    prompt: str
    system_prompt: str = ""
    max_tokens: int = 2048
    temperature: float = 0.3
    require_json: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """LLM响应"""
    content: str
    provider: LLMProvider
    model: str
    tokens_used: int = 0
    latency: float = 0.0
    cached: bool = False


class LLMRouter:
    """
    LLM智能路由器

    Features:
    - 基于任务类型的模型选择
    - 自动故障转移
    - 速率限制管理
    - 响应缓存
    - 成本优化
    - 延迟监控
    """

    # 任务类型到最佳模型的映射
    TASK_MODEL_MAP = {
        "macro_analysis": [LLMProvider.DEEPSEEK, LLMProvider.CLAUDE],
        "technical_analysis": [LLMProvider.DEEPSEEK, LLMProvider.QWEN],
        "sentiment_analysis": [LLMProvider.DEEPSEEK, LLMProvider.CLAUDE],
        "risk_assessment": [LLMProvider.CLAUDE, LLMProvider.GPT4],
        "report_generation": [LLMProvider.CLAUDE, LLMProvider.DEEPSEEK],
        "code_generation": [LLMProvider.DEEPSEEK, LLMProvider.CLAUDE],
        "reasoning": [LLMProvider.CLAUDE, LLMProvider.DEEPSEEK],
        "general": [LLMProvider.DEEPSEEK, LLMProvider.QWEN],
    }

    def __init__(self):
        self._endpoints: Dict[LLMProvider, LLMEndpoint] = {}
        self._cache: Dict[str, LLMResponse] = {}
        self._request_counts: Dict[LLMProvider, List[float]] = {}
        self._circuit_breaker_threshold = 5  # consecutive failures

    def register_endpoint(self, endpoint: LLMEndpoint) -> None:
        """注册LLM端点"""
        self._endpoints[endpoint.provider] = endpoint
        self._request_counts[endpoint.provider] = []

    async def route(self, request: LLMRequest) -> LLMResponse:
        """路由请求到最佳LLM"""
        # 1. 检查缓存
        cache_key = self._cache_key(request)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            cached.cached = True
            return cached

        # 2. 选择最佳端点
        preferred_providers = self.TASK_MODEL_MAP.get(
            request.task_type,
            self.TASK_MODEL_MAP["general"]
        )

        for provider in preferred_providers:
            endpoint = self._endpoints.get(provider)
            if endpoint and endpoint.is_healthy and self._check_rate_limit(provider):
                try:
                    response = await self._call_llm(endpoint, request)
                    self._cache[cache_key] = response
                    return response
                except Exception:
                    endpoint.is_healthy = False
                    endpoint.last_error_time = time.time()
                    continue

        # 3. 所有首选都失败，尝试任意健康端点
        for provider, endpoint in self._endpoints.items():
            if endpoint.is_healthy:
                try:
                    response = await self._call_llm(endpoint, request)
                    return response
                except Exception:
                    continue

        raise RuntimeError("All LLM endpoints are unavailable")

    async def _call_llm(self, endpoint: LLMEndpoint, request: LLMRequest) -> LLMResponse:
        """调用LLM (模拟)"""
        start = time.time()

        # 模拟API调用
        await asyncio.sleep(0.01)  # 模拟网络延迟

        # 模拟响应
        response_content = f"[{endpoint.provider.value}:{endpoint.model}] Analysis for: {request.prompt[:50]}..."

        latency = time.time() - start
        endpoint.total_requests += 1
        endpoint.avg_latency = (endpoint.avg_latency * 0.9 + latency * 0.1)

        self._request_counts[endpoint.provider].append(time.time())

        return LLMResponse(
            content=response_content,
            provider=endpoint.provider,
            model=endpoint.model,
            tokens_used=len(request.prompt.split()) * 2,
            latency=latency,
        )

    def _check_rate_limit(self, provider: LLMProvider) -> bool:
        """检查速率限制"""
        endpoint = self._endpoints.get(provider)
        if not endpoint:
            return False

        now = time.time()
        # 清理1分钟前的记录
        self._request_counts[provider] = [
            t for t in self._request_counts.get(provider, [])
            if now - t < 60
        ]
        return len(self._request_counts[provider]) < endpoint.rate_limit

    @staticmethod
    def _cache_key(request: LLMRequest) -> str:
        """生成缓存键"""
        import hashlib
        content = f"{request.task_type}:{request.prompt}:{request.temperature}"
        return hashlib.md5(content.encode()).hexdigest()

    def get_stats(self) -> Dict:
        """获取路由统计"""
        return {
            provider.value: {
                "requests": endpoint.total_requests,
                "avg_latency": round(endpoint.avg_latency, 3),
                "healthy": endpoint.is_healthy,
            }
            for provider, endpoint in self._endpoints.items()
        }
