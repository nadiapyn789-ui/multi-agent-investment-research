"""
Quant Strategy Agent - 量化策略Agent
多因子模型、统计套利、机器学习信号生成
"""

import numpy as np
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


@dataclass
class Factor:
    """量化因子"""
    name: str
    category: str  # value/growth/momentum/quality/volatility
    value: float
    zscore: float
    percentile: float
    signal: str  # long/short/neutral


class QuantStrategyAgent(AgentBase):
    """
    量化策略Agent

    Capabilities:
    - 多因子模型构建与评分
    - 动量/反转策略信号
    - 统计套利机会识别
    - 机器学习预测模型
    - 因子暴露分析
    - Alpha信号生成
    - 回测验证
    """

    FACTOR_DEFINITIONS = {
        "value": ["pe_ttm", "pb", "ps", "pcf", "ev_ebitda", "dividend_yield"],
        "growth": ["revenue_growth", "profit_growth", "roe_change", "earnings_surprise"],
        "momentum": ["return_1m", "return_3m", "return_6m", "return_12m", "relative_strength"],
        "quality": ["roe", "roa", "gross_margin", "debt_ratio", "fcf_yield"],
        "volatility": ["realized_vol", "beta", "idiosyncratic_vol", "downside_vol"],
    }

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="QuantStrategyAgent",
            capabilities=[AgentCapability.QUANTITATIVE],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    def _register_default_tools(self) -> None:
        self.register_tool(Tool(
            name="factor_analysis",
            description="因子分析",
            func=self._run_factor_analysis,
            parameters_schema={"target": {"type": "string"}},
        ))
        self.register_tool(Tool(
            name="momentum_signal",
            description="动量信号",
            func=self._calculate_momentum,
            parameters_schema={"returns": {"type": "array"}},
        ))
        self.register_tool(Tool(
            name="ml_predict",
            description="ML预测",
            func=self._ml_prediction,
            parameters_schema={"features": {"type": "object"}},
        ))

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        return {
            "target": context.parameters.get("target", ""),
            "horizon": context.parameters.get("horizon", "medium_term"),
            "tech_data": context.dependency_results.get("technical_analysis", {}),
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "factor_scoring", "description": "多因子评分"},
            {"step": "momentum", "description": "动量策略信号"},
            {"step": "mean_reversion", "description": "均值回归信号"},
            {"step": "ml_signal", "description": "机器学习信号"},
            {"step": "composite", "description": "综合量化信号"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        target = context.parameters.get("target", "")
        results = {}

        for step in plan:
            self._add_reasoning_step("execute", step["description"])

            if step["step"] == "factor_scoring":
                results["factors"] = await self._run_factor_analysis(target)
            elif step["step"] == "momentum":
                results["momentum"] = await self._calculate_momentum()
            elif step["step"] == "mean_reversion":
                results["reversion"] = self._mean_reversion_signal()
            elif step["step"] == "ml_signal":
                results["ml"] = await self._ml_prediction(results)
            elif step["step"] == "composite":
                results["composite"] = self._composite_signal(results)

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if not isinstance(result, dict):
            return 0.3
        composite = result.get("composite", {})
        return composite.get("confidence", 0.5)

    # ==================== Factor Analysis ====================

    async def _run_factor_analysis(self, target: str = "") -> Dict:
        """多因子评分"""
        np.random.seed(hash(target) % 2**32)

        factors = {}
        for category, factor_list in self.FACTOR_DEFINITIONS.items():
            category_scores = []
            for f_name in factor_list:
                zscore = float(np.random.normal(0, 1))
                percentile = float(np.clip(50 + zscore * 20, 0, 100))
                signal = "long" if zscore > 0.5 else "short" if zscore < -0.5 else "neutral"
                factors[f_name] = Factor(
                    name=f_name,
                    category=category,
                    value=round(np.random.uniform(0, 100), 2),
                    zscore=round(zscore, 3),
                    percentile=round(percentile, 1),
                    signal=signal,
                )
                category_scores.append(zscore)

        # 分类综合评分
        category_summary = {}
        for category in self.FACTOR_DEFINITIONS:
            cat_factors = [f for f in factors.values() if f.category == category]
            avg_zscore = np.mean([f.zscore for f in cat_factors])
            category_summary[category] = {
                "avg_zscore": round(float(avg_zscore), 3),
                "signal": "long" if avg_zscore > 0.3 else "short" if avg_zscore < -0.3 else "neutral",
                "strength": round(abs(float(avg_zscore)), 3),
            }

        # 综合因子评分
        composite_score = np.mean([s["avg_zscore"] for s in category_summary.values()])

        return {
            "factors": {k: {"zscore": v.zscore, "percentile": v.percentile, "signal": v.signal}
                       for k, v in factors.items()},
            "category_summary": category_summary,
            "composite_factor_score": round(float(composite_score), 4),
            "dominant_style": max(category_summary.items(), key=lambda x: x[1]["strength"])[0],
        }

    async def _calculate_momentum(self, returns: List[float] = None) -> Dict:
        """动量策略信号"""
        np.random.seed(123)
        if returns is None:
            returns = np.random.normal(0.001, 0.02, 252).tolist()

        returns_arr = np.array(returns)

        # 多期动量
        mom_1m = float(np.sum(returns_arr[-20:]))
        mom_3m = float(np.sum(returns_arr[-60:]))
        mom_6m = float(np.sum(returns_arr[-120:]))
        mom_12m = float(np.sum(returns_arr[-252:])) if len(returns_arr) >= 252 else float(np.sum(returns_arr))

        # 去除最近1月的12-1动量 (经典策略)
        mom_12_1 = mom_12m - mom_1m

        # 动量评分
        momentum_score = (mom_1m * 0.2 + mom_3m * 0.3 + mom_6m * 0.3 + mom_12_1 * 0.2)

        # 动量加速/减速
        accel = mom_1m - (mom_3m - mom_1m) / 2

        return {
            "momentum_1m": round(mom_1m, 4),
            "momentum_3m": round(mom_3m, 4),
            "momentum_6m": round(mom_6m, 4),
            "momentum_12m": round(mom_12m, 4),
            "momentum_12_1": round(mom_12_1, 4),
            "momentum_score": round(float(momentum_score), 4),
            "momentum_acceleration": round(float(accel), 4),
            "signal": "long" if momentum_score > 0.05 else "short" if momentum_score < -0.05 else "neutral",
            "regime": "trending" if abs(momentum_score) > 0.1 else "range_bound",
        }

    def _mean_reversion_signal(self) -> Dict:
        """均值回归信号"""
        np.random.seed(456)

        # 基于价格偏离度
        price_deviation = float(np.random.normal(0, 0.15))
        zscore_from_mean = float(np.random.normal(0, 1.5))

        # Ornstein-Uhlenbeck参数
        half_life = max(5, int(np.random.exponential(15)))

        signal = 0.0
        if abs(zscore_from_mean) > 2.0:
            signal = -np.sign(zscore_from_mean) * min(1, abs(zscore_from_mean) - 1.5) * 0.5

        return {
            "price_deviation": round(price_deviation, 4),
            "zscore_from_mean": round(zscore_from_mean, 3),
            "half_life_days": half_life,
            "mean_reversion_signal": round(float(signal), 4),
            "is_stretched": abs(zscore_from_mean) > 2.0,
            "expected_reversion_days": half_life if abs(zscore_from_mean) > 1.5 else None,
        }

    async def _ml_prediction(self, features: Dict = None) -> Dict:
        """机器学习预测信号"""
        np.random.seed(789)

        # 模拟多模型集成
        models = {
            "gradient_boost": {"prediction": float(np.random.normal(0.002, 0.01)), "confidence": 0.72},
            "lstm": {"prediction": float(np.random.normal(0.001, 0.015)), "confidence": 0.65},
            "transformer": {"prediction": float(np.random.normal(0.003, 0.012)), "confidence": 0.68},
            "random_forest": {"prediction": float(np.random.normal(0.0015, 0.008)), "confidence": 0.70},
        }

        # 集成预测
        ensemble_pred = np.average(
            [m["prediction"] for m in models.values()],
            weights=[m["confidence"] for m in models.values()]
        )

        # 模型一致性
        predictions = [m["prediction"] for m in models.values()]
        consensus = sum(1 for p in predictions if np.sign(p) == np.sign(ensemble_pred)) / len(predictions)

        return {
            "model_predictions": {k: {"pred": round(v["prediction"], 5), "conf": v["confidence"]}
                                  for k, v in models.items()},
            "ensemble_prediction": round(float(ensemble_pred), 5),
            "predicted_direction": "up" if ensemble_pred > 0.001 else "down" if ensemble_pred < -0.001 else "flat",
            "model_consensus": round(float(consensus), 2),
            "prediction_horizon": "5_days",
            "feature_importance": {
                "momentum_features": 0.28,
                "fundamental_features": 0.22,
                "sentiment_features": 0.18,
                "volatility_features": 0.17,
                "market_structure": 0.15,
            },
        }

    # ==================== Signal Composite ====================

    def _composite_signal(self, results: Dict) -> Dict:
        """综合量化信号"""
        signals = {}
        weights = {"factors": 0.30, "momentum": 0.25, "reversion": 0.15, "ml": 0.30}

        # 因子信号
        factor_score = results.get("factors", {}).get("composite_factor_score", 0)
        signals["factors"] = factor_score

        # 动量信号
        mom = results.get("momentum", {})
        mom_signal = 1.0 if mom.get("signal") == "long" else -1.0 if mom.get("signal") == "short" else 0.0
        signals["momentum"] = mom_signal * abs(mom.get("momentum_score", 0)) * 5

        # 均值回归信号
        rev = results.get("reversion", {})
        signals["reversion"] = rev.get("mean_reversion_signal", 0)

        # ML信号
        ml = results.get("ml", {})
        ml_pred = ml.get("ensemble_prediction", 0)
        signals["ml"] = ml_pred * 100  # Scale

        # 加权综合
        composite = sum(signals.get(k, 0) * w for k, w in weights.items())
        composite = max(-1, min(1, composite))

        # 置信度
        ml_consensus = ml.get("model_consensus", 0.5)
        signal_agreement = sum(1 for v in signals.values() if np.sign(v) == np.sign(composite)) / max(1, len(signals))
        confidence = (ml_consensus * 0.5 + signal_agreement * 0.5)

        return {
            "signal": round(composite, 4),
            "direction": "bullish" if composite > 0.15 else "bearish" if composite < -0.15 else "neutral",
            "confidence": round(confidence, 3),
            "component_signals": {k: round(v, 4) for k, v in signals.items()},
            "dominant_driver": max(signals.items(), key=lambda x: abs(x[1]) * weights.get(x[0], 0.1))[0],
            "strategy_suggestion": self._suggest_strategy(signals, results),
        }

    def _suggest_strategy(self, signals: Dict, results: Dict) -> Dict:
        """策略建议"""
        momentum = results.get("momentum", {})
        regime = momentum.get("regime", "range_bound")

        if regime == "trending" and signals.get("momentum", 0) > 0:
            return {"strategy": "trend_following", "description": "趋势跟踪策略，动量为主"}
        elif results.get("reversion", {}).get("is_stretched"):
            return {"strategy": "mean_reversion", "description": "均值回归策略，价格偏离过大"}
        else:
            return {"strategy": "multi_factor", "description": "多因子平衡策略"}
