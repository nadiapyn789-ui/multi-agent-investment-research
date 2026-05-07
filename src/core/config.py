"""
System Configuration - 系统配置管理
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class LLMConfig:
    """LLM配置"""
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.3
    max_tokens: int = 4096
    timeout: float = 60.0

    # 多模型路由配置
    routing_rules: Dict[str, str] = field(default_factory=lambda: {
        "macro_analysis": "deepseek-chat",
        "technical_analysis": "deepseek-chat",
        "sentiment_analysis": "deepseek-chat",
        "risk_assessment": "deepseek-chat",
        "report_generation": "deepseek-chat",
    })


@dataclass
class DataSourceConfig:
    """数据源配置"""
    tushare_token: str = ""
    akshare_enabled: bool = True
    wind_enabled: bool = False
    news_api_key: str = ""
    social_api_keys: Dict[str, str] = field(default_factory=dict)


@dataclass
class AgentConfig:
    """单Agent配置"""
    enabled: bool = True
    max_retries: int = 3
    timeout: float = 120.0
    reflection_threshold: float = 0.6
    custom_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemConfig:
    """系统全局配置"""
    # LLM
    llm: LLMConfig = field(default_factory=LLMConfig)

    # 数据源
    data_sources: DataSourceConfig = field(default_factory=DataSourceConfig)

    # Agent配置
    agents: Dict[str, AgentConfig] = field(default_factory=lambda: {
        "orchestrator": AgentConfig(),
        "macro": AgentConfig(),
        "technical": AgentConfig(),
        "sentiment": AgentConfig(),
        "risk": AgentConfig(),
        "knowledge": AgentConfig(),
        "quant": AgentConfig(),
        "portfolio": AgentConfig(),
    })

    # 编排配置
    max_parallel_agents: int = 4
    consensus_strategy: str = "weighted_average"
    dag_timeout: float = 300.0

    # 记忆配置
    memory_max_size: int = 10000
    episodic_memory_size: int = 1000

    # 系统
    log_level: str = "INFO"
    enable_tracing: bool = True
    redis_url: str = "redis://localhost:6379"

    @classmethod
    def from_yaml(cls, path: str) -> "SystemConfig":
        """从YAML文件加载配置"""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        config = cls()
        if "llm" in raw:
            config.llm = LLMConfig(**raw["llm"])
        if "data_sources" in raw:
            config.data_sources = DataSourceConfig(**raw["data_sources"])
        if "agents" in raw:
            for name, agent_cfg in raw["agents"].items():
                config.agents[name] = AgentConfig(**agent_cfg)
        if "system" in raw:
            for key, value in raw["system"].items():
                if hasattr(config, key):
                    setattr(config, key, value)

        # 环境变量覆盖
        config._apply_env_overrides()
        return config

    def _apply_env_overrides(self) -> None:
        """环境变量覆盖"""
        env_map = {
            "MAIRS_LLM_API_KEY": ("llm", "api_key"),
            "MAIRS_LLM_BASE_URL": ("llm", "base_url"),
            "MAIRS_TUSHARE_TOKEN": ("data_sources", "tushare_token"),
            "MAIRS_NEWS_API_KEY": ("data_sources", "news_api_key"),
            "MAIRS_REDIS_URL": (None, "redis_url"),
        }

        for env_var, (section, key) in env_map.items():
            value = os.environ.get(env_var)
            if value:
                if section:
                    obj = getattr(self, section)
                    setattr(obj, key, value)
                else:
                    setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "temperature": self.llm.temperature,
            },
            "agents": {
                name: {"enabled": cfg.enabled, "timeout": cfg.timeout}
                for name, cfg in self.agents.items()
            },
            "system": {
                "max_parallel_agents": self.max_parallel_agents,
                "consensus_strategy": self.consensus_strategy,
            },
        }
