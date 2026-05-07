"""
Financial NLP Engine - 金融文本理解引擎
情感分析、实体识别、事件抽取、观点挖掘
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class SentimentResult:
    """情感分析结果"""
    text: str
    score: float  # -1 to 1
    label: str  # positive/negative/neutral
    confidence: float
    aspects: Dict[str, float] = field(default_factory=dict)


@dataclass
class NamedEntity:
    """命名实体"""
    text: str
    entity_type: str  # ORG/PERSON/MONEY/PERCENT/DATE/EVENT
    start: int
    end: int
    confidence: float = 0.9


@dataclass
class FinancialEvent:
    """金融事件"""
    event_type: str
    trigger_word: str
    entities: List[str]
    sentiment_impact: float
    time_reference: Optional[str] = None


class FinancialNLPEngine:
    """
    金融NLP引擎

    Models (Production):
    - FinBERT for sentiment
    - Custom NER for financial entities
    - Event extraction via LLM
    - Aspect-based sentiment analysis

    Current Implementation: Rule-based + Dictionary
    """

    # 金融情感词典
    SENTIMENT_DICT = {
        # 强正面
        "大涨": 0.8, "暴涨": 0.9, "涨停": 0.9, "利好": 0.7,
        "突破": 0.6, "创新高": 0.8, "超预期": 0.7, "加速增长": 0.7,
        "大幅增长": 0.7, "景气度提升": 0.6, "业绩翻倍": 0.8,
        # 弱正面
        "上涨": 0.4, "增长": 0.3, "改善": 0.3, "回暖": 0.4,
        "企稳": 0.2, "复苏": 0.4, "机遇": 0.3,
        # 强负面
        "暴跌": -0.9, "跌停": -0.9, "利空": -0.7, "崩盘": -0.9,
        "暴雷": -0.8, "违约": -0.8, "大幅下跌": -0.7, "危机": -0.7,
        # 弱负面
        "下跌": -0.4, "回调": -0.3, "承压": -0.4, "走弱": -0.3,
        "不及预期": -0.5, "放缓": -0.3, "收紧": -0.4,
    }

    # 事件类型模式
    EVENT_PATTERNS = {
        "earnings": r"(业绩|财报|营收|净利润).*(超预期|不及预期|增长|下降|翻倍)",
        "policy": r"(政策|监管|央行|发改委|证监会).*(出台|发布|调整|收紧|放松)",
        "m_and_a": r"(收购|并购|重组|合并|入股|增持|减持)",
        "product": r"(新产品|发布|上市|推出|研发成功)",
        "risk_event": r"(违约|暴雷|诉讼|处罚|调查|退市)",
    }

    def __init__(self):
        self._entity_patterns = self._build_entity_patterns()

    def analyze_sentiment(self, text: str) -> SentimentResult:
        """情感分析"""
        score = 0.0
        matched_words = []

        for word, s in self.SENTIMENT_DICT.items():
            if word in text:
                score += s
                matched_words.append(word)

        # 归一化
        score = max(-1.0, min(1.0, score))

        # 标签
        if score > 0.2:
            label = "positive"
        elif score < -0.2:
            label = "negative"
        else:
            label = "neutral"

        # 置信度 (基于匹配词数量)
        confidence = min(0.95, 0.4 + len(matched_words) * 0.15)

        return SentimentResult(
            text=text,
            score=score,
            label=label,
            confidence=confidence,
            aspects={"price_direction": score * 0.8, "fundamental": score * 0.5},
        )

    def batch_sentiment(self, texts: List[str]) -> List[SentimentResult]:
        """批量情感分析"""
        return [self.analyze_sentiment(t) for t in texts]

    def extract_entities(self, text: str) -> List[NamedEntity]:
        """实体抽取"""
        entities = []

        for pattern_name, pattern in self._entity_patterns.items():
            for match in re.finditer(pattern, text):
                entities.append(NamedEntity(
                    text=match.group(),
                    entity_type=pattern_name,
                    start=match.start(),
                    end=match.end(),
                ))

        return entities

    def extract_events(self, text: str) -> List[FinancialEvent]:
        """事件抽取"""
        events = []

        for event_type, pattern in self.EVENT_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                # 评估事件影响
                sentiment = self.analyze_sentiment(text)
                events.append(FinancialEvent(
                    event_type=event_type,
                    trigger_word=match.group(),
                    entities=[e.text for e in self.extract_entities(text)],
                    sentiment_impact=sentiment.score,
                ))

        return events

    def summarize_opinions(self, texts: List[str]) -> Dict:
        """观点摘要"""
        sentiments = self.batch_sentiment(texts)

        positive = [s for s in sentiments if s.label == "positive"]
        negative = [s for s in sentiments if s.label == "negative"]
        neutral = [s for s in sentiments if s.label == "neutral"]

        return {
            "total_opinions": len(texts),
            "positive_count": len(positive),
            "negative_count": len(negative),
            "neutral_count": len(neutral),
            "avg_sentiment": sum(s.score for s in sentiments) / max(1, len(sentiments)),
            "consensus_level": max(len(positive), len(negative), len(neutral)) / max(1, len(sentiments)),
            "dominant_opinion": "bullish" if len(positive) > len(negative) else "bearish" if len(negative) > len(positive) else "mixed",
        }

    @staticmethod
    def _build_entity_patterns() -> Dict[str, str]:
        """构建实体识别模式"""
        return {
            "ORG": r"[\u4e00-\u9fa5]{2,8}(?:集团|公司|银行|证券|基金|保险)",
            "MONEY": r"[\d.]+(?:万|亿|万亿)?(?:元|美元|港币)",
            "PERCENT": r"[\d.]+%",
            "DATE": r"\d{4}年\d{1,2}月\d{1,2}日|\d{4}[/\-]\d{1,2}[/\-]\d{1,2}",
        }
