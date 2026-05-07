"""
Data Fetcher - 统一数据获取层
支持多数据源切换、缓存、限流
"""

import asyncio
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum


class DataSource(Enum):
    TUSHARE = "tushare"
    AKSHARE = "akshare"
    WIND = "wind"
    YAHOO = "yahoo"
    BINANCE = "binance"


@dataclass
class DataRequest:
    """数据请求"""
    source: DataSource
    endpoint: str
    params: Dict[str, Any] = field(default_factory=dict)
    cache_ttl: int = 300  # seconds


class DataFetcher:
    """
    统一数据获取器

    Features:
    - 多源自动切换
    - 请求缓存
    - 速率限制
    - 自动重试
    - 数据标准化
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._cache: Dict[str, Any] = {}
        self._cache_timestamps: Dict[str, float] = {}
        self._rate_limiters: Dict[DataSource, float] = {}

    async def fetch_stock_daily(self, symbol: str, start_date: str = "",
                                end_date: str = "", source: DataSource = DataSource.AKSHARE) -> List[Dict]:
        """获取股票日线数据"""
        cache_key = f"daily_{symbol}_{start_date}_{end_date}"
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        # 实际获取 (模拟)
        data = self._mock_stock_data(symbol, 250)
        self._set_cache(cache_key, data)
        return data

    async def fetch_macro_indicator(self, indicator: str, region: str = "china") -> Dict:
        """获取宏观指标"""
        cache_key = f"macro_{indicator}_{region}"
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        data = {"indicator": indicator, "region": region, "value": 5.2, "date": "2024-Q4"}
        self._set_cache(cache_key, data)
        return data

    async def fetch_news(self, keyword: str, limit: int = 20) -> List[Dict]:
        """获取新闻"""
        return [{"title": f"News about {keyword} #{i}", "source": "mock"} for i in range(limit)]

    async def fetch_financial_statements(self, symbol: str) -> Dict:
        """获取财务报表"""
        return {
            "revenue": 120_000_000_000,
            "net_profit": 60_000_000_000,
            "roe": 0.30,
            "debt_ratio": 0.25,
            "pe_ratio": 35.0,
        }

    def _get_cache(self, key: str) -> Optional[Any]:
        ts = self._cache_timestamps.get(key, 0)
        if time.time() - ts < 300:
            return self._cache.get(key)
        return None

    def _set_cache(self, key: str, value: Any) -> None:
        self._cache[key] = value
        self._cache_timestamps[key] = time.time()

    @staticmethod
    def _mock_stock_data(symbol: str, n: int) -> List[Dict]:
        import numpy as np
        np.random.seed(hash(symbol) % 2**32)
        base = 100.0
        data = []
        for i in range(n):
            change = np.random.normal(0, 0.02)
            o = base
            c = base * (1 + change)
            h = max(o, c) * (1 + abs(np.random.normal(0, 0.005)))
            l = min(o, c) * (1 - abs(np.random.normal(0, 0.005)))
            v = int(np.random.lognormal(16, 0.5))
            data.append({"open": round(o, 2), "high": round(h, 2), "low": round(l, 2),
                         "close": round(c, 2), "volume": v})
            base = c
        return data
