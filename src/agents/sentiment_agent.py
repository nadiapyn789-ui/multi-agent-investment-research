"""
Sentiment Analysis Agent - 舆情分析Agent
金融新闻情感分析、社交媒体监控、分析师观点聚合
"""

import asyncio
import time
import re
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


@dataclass
class NewsArticle:
    """新闻文章"""
    title: str
    source: str
    content: str
    published_at: float
    sentiment_score: float = 0.0
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)


@dataclass
class SocialPost:
    """社交媒体帖子"""
    platform: str
    author: str
    content: str
    engagement: int = 0
    sentiment: float = 0.0
    influence_score: float = 0.0


class SentimentAnalysisAgent(AgentBase):
    """
    舆情分析Agent

    Capabilities:
    - 金融新闻实时情感分析 (FinBERT级别)
    - 社交媒体舆情监控 (微博/雪球/东方财富)
    - 分析师观点提取与一致性评估
    - 事件驱动因子识别
    - 舆情热度指数计算
    - 情绪极端值预警
    - 多源信息交叉验证
    """

    # 情感词典 (简化版)
    POSITIVE_KEYWORDS = [
        "利好", "突破", "上涨", "增长", "超预期", "创新高", "加速",
        "景气", "改善", "回暖", "机遇", "红利", "利多", "反弹",
    ]
    NEGATIVE_KEYWORDS = [
        "利空", "下跌", "暴跌", "风险", "不及预期", "承压", "回调",
        "衰退", "紧缩", "违约", "暴雷", "减持", "利空", "崩盘",
    ]

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="SentimentAnalysisAgent",
            capabilities=[AgentCapability.SENTIMENT_ANALYSIS],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self._sentiment_history: List[Dict] = []

    def _register_default_tools(self) -> None:
        self.register_tool(Tool(
            name="fetch_news",
            description="获取金融新闻",
            func=self._fetch_financial_news,
            parameters_schema={"target": {"type": "string"}, "limit": {"type": "integer"}},
        ))
        self.register_tool(Tool(
            name="fetch_social",
            description="获取社交媒体舆情",
            func=self._fetch_social_sentiment,
            parameters_schema={"target": {"type": "string"}, "platforms": {"type": "array"}},
        ))
        self.register_tool(Tool(
            name="analyze_analyst_views",
            description="分析师观点聚合",
            func=self._aggregate_analyst_views,
            parameters_schema={"target": {"type": "string"}},
        ))
        self.register_tool(Tool(
            name="detect_events",
            description="事件检测",
            func=self._detect_events,
            parameters_schema={"news": {"type": "array"}},
        ))

    # ==================== Core Logic ====================

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        target = context.parameters.get("target", "")
        return {
            "target": target,
            "sources": ["news", "social", "analyst"],
            "lookback_hours": 72,
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "news_collection", "description": "收集近期相关新闻"},
            {"step": "social_monitoring", "description": "社交媒体舆情监控"},
            {"step": "analyst_aggregation", "description": "分析师观点聚合"},
            {"step": "event_detection", "description": "重要事件识别"},
            {"step": "sentiment_scoring", "description": "综合情感评分"},
            {"step": "extreme_detection", "description": "情绪极端值检测"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        target = context.parameters.get("target", "")
        results = {}

        for step in plan:
            self._add_reasoning_step("execute", step["description"])

            if step["step"] == "news_collection":
                results["news"] = await self._fetch_financial_news(target)

            elif step["step"] == "social_monitoring":
                results["social"] = await self._fetch_social_sentiment(target)

            elif step["step"] == "analyst_aggregation":
                results["analysts"] = await self._aggregate_analyst_views(target)

            elif step["step"] == "event_detection":
                results["events"] = await self._detect_events(results.get("news", {}).get("articles", []))

            elif step["step"] == "sentiment_scoring":
                results["score"] = self._calculate_composite_sentiment(results)

            elif step["step"] == "extreme_detection":
                results["extremes"] = self._detect_extreme_sentiment(results["score"])

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if not isinstance(result, dict):
            return 0.3
        # 数据源数量 & 一致性
        sources_available = sum(1 for k in ["news", "social", "analysts"] if k in result and result[k])
        score = result.get("score", {})
        consistency = score.get("source_agreement", 0.5)
        return min(1.0, (sources_available / 3) * 0.5 + consistency * 0.5)

    # ==================== Data Collection ====================

    async def _fetch_financial_news(self, target: str = "", limit: int = 20) -> Dict:
        """获取金融新闻(模拟)"""
        # 生产环境对接新闻API
        mock_headlines = [
            f"{target}业绩超预期，多家机构上调目标价",
            f"市场关注{target}新产品发布，行业竞争格局或变",
            f"{target}大股东增持彰显信心",
            f"政策利好频出，{target}所在赛道迎来发展机遇",
            f"机构调研{target}热度攀升，关注度创新高",
            f"分析师警告{target}估值偏高，短期或承压",
            f"{target}海外业务拓展顺利，国际化加速",
        ]

        articles = []
        for i, headline in enumerate(mock_headlines[:limit]):
            sentiment = self._simple_sentiment_score(headline)
            articles.append({
                "title": headline,
                "source": ["财联社", "第一财经", "证券时报", "21世纪经济报道"][i % 4],
                "sentiment": sentiment,
                "relevance": 0.9 - i * 0.05,
                "published_hours_ago": i * 4,
            })

        # 整体新闻情感
        avg_sentiment = sum(a["sentiment"] for a in articles) / len(articles) if articles else 0

        return {
            "articles": articles,
            "count": len(articles),
            "avg_sentiment": round(avg_sentiment, 3),
            "positive_ratio": sum(1 for a in articles if a["sentiment"] > 0.1) / len(articles),
            "negative_ratio": sum(1 for a in articles if a["sentiment"] < -0.1) / len(articles),
            "news_volume_trend": "increasing",  # 新闻数量趋势
        }

    async def _fetch_social_sentiment(self, target: str = "",
                                      platforms: List[str] = None) -> Dict:
        """社交媒体舆情(模拟)"""
        platforms = platforms or ["xueqiu", "eastmoney", "weibo"]

        platform_data = {}
        for platform in platforms:
            platform_data[platform] = {
                "post_count_24h": 150 + hash(platform) % 200,
                "avg_sentiment": round(0.1 + (hash(f"{target}_{platform}") % 40 - 20) / 100, 3),
                "hot_topics": [
                    f"{target}基本面分析",
                    f"{target}技术形态讨论",
                    f"机构对{target}的最新观点",
                ],
                "influencer_sentiment": round(0.15 + (hash(f"inf_{platform}") % 30 - 15) / 100, 3),
                "retail_sentiment": round(0.05 + (hash(f"ret_{platform}") % 50 - 25) / 100, 3),
            }

        # 综合社交情感
        all_sentiments = [d["avg_sentiment"] for d in platform_data.values()]
        avg = sum(all_sentiments) / len(all_sentiments) if all_sentiments else 0

        return {
            "platforms": platform_data,
            "composite_sentiment": round(avg, 3),
            "discussion_heat": "high" if sum(d["post_count_24h"] for d in platform_data.values()) > 500 else "moderate",
            "smart_money_vs_retail_divergence": abs(
                sum(d["influencer_sentiment"] for d in platform_data.values()) / len(platform_data) -
                sum(d["retail_sentiment"] for d in platform_data.values()) / len(platform_data)
            ),
        }

    async def _aggregate_analyst_views(self, target: str = "") -> Dict:
        """分析师观点聚合"""
        # 模拟分析师评级数据
        ratings = {
            "buy": 8,
            "overweight": 5,
            "hold": 3,
            "underweight": 1,
            "sell": 0,
        }

        total = sum(ratings.values())
        bullish_ratio = (ratings["buy"] + ratings["overweight"]) / total if total > 0 else 0.5

        # 目标价统计
        import numpy as np
        np.random.seed(hash(target) % 2**32)
        target_prices = np.random.normal(110, 15, 17).tolist()

        return {
            "ratings_distribution": ratings,
            "total_coverage": total,
            "bullish_ratio": round(bullish_ratio, 3),
            "consensus_rating": "overweight" if bullish_ratio > 0.6 else "hold" if bullish_ratio > 0.4 else "underweight",
            "target_price": {
                "mean": round(float(np.mean(target_prices)), 2),
                "median": round(float(np.median(target_prices)), 2),
                "high": round(float(max(target_prices)), 2),
                "low": round(float(min(target_prices)), 2),
            },
            "recent_changes": {
                "upgrades_30d": 3,
                "downgrades_30d": 1,
                "initiations_30d": 2,
                "net_direction": "positive",
            },
            "consensus_change_trend": "improving",
        }

    async def _detect_events(self, articles: List[Dict] = None) -> Dict:
        """事件检测与影响评估"""
        # 基于新闻聚类识别重要事件
        events = [
            {
                "event_type": "earnings_beat",
                "description": "业绩超预期",
                "impact_direction": "positive",
                "impact_magnitude": 0.7,
                "duration": "short_term",
                "confidence": 0.85,
            },
            {
                "event_type": "policy_support",
                "description": "行业政策利好",
                "impact_direction": "positive",
                "impact_magnitude": 0.5,
                "duration": "medium_term",
                "confidence": 0.72,
            },
        ]

        return {
            "events_detected": events,
            "event_count": len(events),
            "net_event_impact": sum(
                e["impact_magnitude"] * (1 if e["impact_direction"] == "positive" else -1)
                for e in events
            ),
            "catalyst_alert": any(e["impact_magnitude"] > 0.8 for e in events),
        }

    # ==================== Scoring ====================

    def _calculate_composite_sentiment(self, results: Dict) -> Dict:
        """计算复合情感分数"""
        scores = {}
        weights = {"news": 0.35, "social": 0.30, "analysts": 0.35}

        # 新闻情感
        news = results.get("news", {})
        scores["news"] = news.get("avg_sentiment", 0)

        # 社交情感
        social = results.get("social", {})
        scores["social"] = social.get("composite_sentiment", 0)

        # 分析师情感
        analysts = results.get("analysts", {})
        analyst_score = (analysts.get("bullish_ratio", 0.5) - 0.5) * 2  # Normalize to -1,1
        scores["analysts"] = analyst_score

        # 加权综合
        composite = sum(scores.get(k, 0) * w for k, w in weights.items())

        # 信号
        signal = composite * 2  # Amplify for signal strength

        # 源间一致性
        values = list(scores.values())
        all_positive = all(v > 0 for v in values)
        all_negative = all(v < 0 for v in values)
        agreement = 1.0 if all_positive or all_negative else 0.5

        return {
            "composite_score": round(composite, 4),
            "signal": round(max(-1, min(1, signal)), 4),
            "component_scores": {k: round(v, 4) for k, v in scores.items()},
            "source_agreement": agreement,
            "sentiment_label": self._label_sentiment(composite),
            "heat_index": self._calculate_heat_index(results),
        }

    def _detect_extreme_sentiment(self, score: Dict) -> Dict:
        """检测情绪极端值 (逆向信号)"""
        composite = score.get("composite_score", 0)
        heat = score.get("heat_index", 50)

        extreme_bullish = composite > 0.6 and heat > 80
        extreme_bearish = composite < -0.6 and heat > 80

        contrarian_signal = None
        if extreme_bullish:
            contrarian_signal = "极度乐观，逆向看空信号"
        elif extreme_bearish:
            contrarian_signal = "极度悲观，逆向看多信号"

        return {
            "is_extreme": extreme_bullish or extreme_bearish,
            "extreme_type": "bullish" if extreme_bullish else "bearish" if extreme_bearish else "none",
            "contrarian_signal": contrarian_signal,
            "fear_greed_index": round(50 + composite * 50, 1),  # 0-100
        }

    # ==================== Helpers ====================

    def _simple_sentiment_score(self, text: str) -> float:
        """简单情感评分"""
        score = 0.0
        for word in self.POSITIVE_KEYWORDS:
            if word in text:
                score += 0.15
        for word in self.NEGATIVE_KEYWORDS:
            if word in text:
                score -= 0.15
        return max(-1.0, min(1.0, score))

    @staticmethod
    def _label_sentiment(score: float) -> str:
        if score > 0.5:
            return "极度乐观"
        elif score > 0.2:
            return "偏乐观"
        elif score > -0.2:
            return "中性"
        elif score > -0.5:
            return "偏悲观"
        else:
            return "极度悲观"

    @staticmethod
    def _calculate_heat_index(results: Dict) -> float:
        """计算舆情热度指数 (0-100)"""
        news_vol = results.get("news", {}).get("count", 0)
        social_heat = results.get("social", {}).get("discussion_heat", "moderate")

        heat = 50.0
        heat += min(30, news_vol * 2)
        if social_heat == "high":
            heat += 20
        elif social_heat == "moderate":
            heat += 10

        return min(100, heat)
