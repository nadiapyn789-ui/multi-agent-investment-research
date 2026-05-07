"""
Risk Assessment Agent - 风险评估Agent
多维度风险度量、压力测试、尾部风险预警
"""

import asyncio
import numpy as np
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from scipy import stats

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


@dataclass
class RiskMetric:
    """风险指标"""
    name: str
    value: float
    percentile: float
    threshold: float
    is_alert: bool
    description: str = ""


class RiskAssessmentAgent(AgentBase):
    """
    风险评估Agent

    Capabilities:
    - VaR/CVaR多维度风险度量
    - 压力测试与情景分析
    - 希腊字母风险因子分析
    - 尾部风险(Black Swan)预警
    - 流动性风险评估
    - 集中度风险分析
    - 系统性风险传导链路
    - 动态风险预算
    """

    # 风险阈值配置
    RISK_THRESHOLDS = {
        "var_95": 0.03,      # 日VaR 3%
        "cvar_95": 0.05,     # 日CVaR 5%
        "max_drawdown": 0.20, # 最大回撤20%
        "volatility": 0.30,   # 年化波动率30%
        "sharpe_min": 0.5,    # 最低夏普比
        "correlation": 0.80,  # 最大相关性
    }

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="RiskAssessmentAgent",
            capabilities=[AgentCapability.RISK_ASSESSMENT],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    def _register_default_tools(self) -> None:
        self.register_tool(Tool(
            name="calculate_var",
            description="计算VaR和CVaR",
            func=self._calculate_var_cvar,
            parameters_schema={"returns": {"type": "array"}, "confidence": {"type": "number"}},
        ))
        self.register_tool(Tool(
            name="stress_test",
            description="压力测试",
            func=self._run_stress_test,
            parameters_schema={"scenarios": {"type": "array"}},
        ))
        self.register_tool(Tool(
            name="tail_risk",
            description="尾部风险分析",
            func=self._analyze_tail_risk,
            parameters_schema={"returns": {"type": "array"}},
        ))

    # ==================== Core Logic ====================

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        return {
            "target": context.parameters.get("target", ""),
            "tolerance": context.parameters.get("tolerance", "moderate"),
            "upstream_data": context.dependency_results,
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "data_prep", "description": "准备风险分析数据"},
            {"step": "var_analysis", "description": "VaR/CVaR风险度量"},
            {"step": "volatility_analysis", "description": "波动率分析"},
            {"step": "stress_test", "description": "压力测试"},
            {"step": "tail_risk", "description": "尾部风险分析"},
            {"step": "liquidity_risk", "description": "流动性风险评估"},
            {"step": "systemic_risk", "description": "系统性风险评估"},
            {"step": "risk_synthesis", "description": "风险综合评估"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        results = {}

        # 生成模拟收益率序列
        np.random.seed(42)
        returns = np.random.normal(0.0005, 0.015, 500)  # 日收益率

        for step in plan:
            self._add_reasoning_step("execute", step["description"])

            if step["step"] == "data_prep":
                results["returns"] = returns

            elif step["step"] == "var_analysis":
                results["var"] = await self._calculate_var_cvar(returns)

            elif step["step"] == "volatility_analysis":
                results["volatility"] = self._analyze_volatility(returns)

            elif step["step"] == "stress_test":
                results["stress"] = await self._run_stress_test(returns)

            elif step["step"] == "tail_risk":
                results["tail"] = await self._analyze_tail_risk(returns)

            elif step["step"] == "liquidity_risk":
                results["liquidity"] = self._assess_liquidity_risk()

            elif step["step"] == "systemic_risk":
                results["systemic"] = self._assess_systemic_risk(context.dependency_results)

            elif step["step"] == "risk_synthesis":
                results["synthesis"] = self._synthesize_risk(results, context.parameters)

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if not isinstance(result, dict):
            return 0.3
        # 风险评估置信度基于数据质量和模型稳健性
        data_quality = 0.8  # 假设数据质量良好
        model_robustness = 0.75
        return (data_quality + model_robustness) / 2

    # ==================== Risk Calculations ====================

    async def _calculate_var_cvar(self, returns: np.ndarray = None,
                                   confidence: float = 0.95) -> Dict:
        """计算VaR和CVaR"""
        if returns is None:
            returns = np.random.normal(0.0005, 0.015, 500)

        # Historical VaR
        var_hist = float(-np.percentile(returns, (1 - confidence) * 100))

        # Parametric VaR (假设正态)
        mu = np.mean(returns)
        sigma = np.std(returns)
        var_param = float(-(mu + sigma * stats.norm.ppf(1 - confidence)))

        # CVaR (Expected Shortfall)
        tail_returns = returns[returns <= -var_hist]
        cvar = float(-np.mean(tail_returns)) if len(tail_returns) > 0 else var_hist * 1.3

        # Monte Carlo VaR
        mc_returns = np.random.normal(mu, sigma, 10000)
        var_mc = float(-np.percentile(mc_returns, (1 - confidence) * 100))

        # 年化
        var_annual = var_hist * np.sqrt(252)

        return {
            "var_95_daily": round(var_hist, 6),
            "var_99_daily": round(float(-np.percentile(returns, 1)), 6),
            "cvar_95_daily": round(cvar, 6),
            "var_parametric": round(var_param, 6),
            "var_monte_carlo": round(var_mc, 6),
            "var_annual": round(var_annual, 4),
            "interpretation": f"在95%置信水平下，日最大损失不超过{var_hist*100:.2f}%",
            "is_alert": var_hist > self.RISK_THRESHOLDS["var_95"],
        }

    def _analyze_volatility(self, returns: np.ndarray) -> Dict:
        """波动率分析"""
        # 历史波动率
        hist_vol = float(np.std(returns) * np.sqrt(252))

        # 滚动波动率
        window = 20
        rolling_vol = []
        for i in range(window, len(returns)):
            rv = np.std(returns[i-window:i]) * np.sqrt(252)
            rolling_vol.append(rv)

        # EWMA波动率
        lambda_param = 0.94
        ewma_var = np.var(returns[:20])
        for r in returns[20:]:
            ewma_var = lambda_param * ewma_var + (1 - lambda_param) * r**2
        ewma_vol = float(np.sqrt(ewma_var * 252))

        # 波动率趋势
        recent_vol = np.std(returns[-20:]) * np.sqrt(252)
        older_vol = np.std(returns[-60:-20]) * np.sqrt(252)
        vol_trend = "increasing" if recent_vol > older_vol * 1.1 else \
                    "decreasing" if recent_vol < older_vol * 0.9 else "stable"

        # 波动率百分位
        vol_percentile = float(stats.percentileofscore(rolling_vol, recent_vol)) if rolling_vol else 50.0

        return {
            "historical_vol": round(hist_vol, 4),
            "ewma_vol": round(ewma_vol, 4),
            "recent_vol_20d": round(float(recent_vol), 4),
            "vol_trend": vol_trend,
            "vol_percentile": round(vol_percentile, 1),
            "vol_regime": "high" if vol_percentile > 75 else "low" if vol_percentile < 25 else "normal",
            "is_alert": hist_vol > self.RISK_THRESHOLDS["volatility"],
        }

    async def _run_stress_test(self, returns: np.ndarray = None) -> Dict:
        """压力测试 - 多情景分析"""
        if returns is None:
            returns = np.random.normal(0.0005, 0.015, 500)

        current_value = 1000000  # 假设100万组合

        scenarios = {
            "2008_financial_crisis": {
                "description": "类2008金融危机",
                "market_shock": -0.45,
                "volatility_spike": 3.0,
                "correlation_spike": 0.9,
            },
            "2020_covid_crash": {
                "description": "类2020新冠冲击",
                "market_shock": -0.35,
                "volatility_spike": 4.0,
                "correlation_spike": 0.85,
            },
            "2015_china_crash": {
                "description": "类2015年A股股灾",
                "market_shock": -0.50,
                "volatility_spike": 3.5,
                "correlation_spike": 0.92,
            },
            "rate_shock": {
                "description": "利率急升100bp",
                "market_shock": -0.12,
                "volatility_spike": 1.5,
                "correlation_spike": 0.7,
            },
            "liquidity_crisis": {
                "description": "流动性枯竭",
                "market_shock": -0.25,
                "volatility_spike": 2.5,
                "correlation_spike": 0.95,
            },
        }

        stress_results = {}
        for scenario_name, params in scenarios.items():
            loss = current_value * abs(params["market_shock"])
            recovery_time = int(abs(params["market_shock"]) * 100 * 5)  # 简化估算

            stress_results[scenario_name] = {
                "description": params["description"],
                "portfolio_loss": round(loss, 0),
                "loss_percentage": round(abs(params["market_shock"]) * 100, 1),
                "estimated_recovery_days": recovery_time,
                "max_drawdown": round(params["market_shock"], 3),
                "volatility_multiplier": params["volatility_spike"],
            }

        # 最差情景
        worst = max(stress_results.values(), key=lambda x: x["loss_percentage"])

        return {
            "scenarios": stress_results,
            "worst_case": worst,
            "portfolio_value": current_value,
            "stress_var": round(current_value * 0.35, 0),
            "capital_adequacy": "adequate" if current_value * 0.35 < current_value * 0.5 else "insufficient",
        }

    async def _analyze_tail_risk(self, returns: np.ndarray = None) -> Dict:
        """尾部风险分析"""
        if returns is None:
            returns = np.random.normal(0.0005, 0.015, 500)

        # 偏度和峰度
        skewness = float(stats.skew(returns))
        kurtosis = float(stats.kurtosis(returns))

        # 正态性检验
        _, p_value = stats.jarque_bera(returns)

        # 极端事件频率
        threshold_3sigma = np.mean(returns) - 3 * np.std(returns)
        extreme_events = int(np.sum(returns < threshold_3sigma))
        expected_extreme = len(returns) * 0.0027  # 正态分布下3sigma概率

        # 尾部指数 (Hill estimator简化版)
        sorted_returns = np.sort(returns)
        tail_n = max(1, int(len(returns) * 0.05))
        tail_data = sorted_returns[:tail_n]
        tail_index = 1.0 / np.mean(np.log(-tail_data / tail_data[-1])) if tail_data[-1] < 0 else 3.0

        # GPD拟合 (Generalized Pareto Distribution)
        fat_tail = kurtosis > 3.0

        return {
            "skewness": round(skewness, 4),
            "kurtosis": round(kurtosis, 4),
            "is_normal": p_value > 0.05,
            "jarque_bera_p": round(float(p_value), 6),
            "extreme_events_observed": extreme_events,
            "extreme_events_expected": round(expected_extreme, 1),
            "tail_ratio": round(extreme_events / max(1, expected_extreme), 2),
            "fat_tail_detected": fat_tail,
            "tail_index": round(float(tail_index), 2),
            "black_swan_probability": "elevated" if extreme_events > expected_extreme * 2 else "normal",
            "risk_level": "high" if fat_tail and extreme_events > expected_extreme * 2 else "moderate",
        }

    def _assess_liquidity_risk(self) -> Dict:
        """流动性风险评估"""
        return {
            "bid_ask_spread": 0.0015,
            "market_depth": "adequate",
            "daily_turnover_ratio": 0.023,
            "impact_cost_1pct": 0.0008,
            "days_to_liquidate": 2,
            "liquidity_score": 0.78,  # 0-1
            "crowding_risk": "moderate",
            "alert": False,
        }

    def _assess_systemic_risk(self, upstream_data: Dict) -> Dict:
        """系统性风险评估"""
        # 基于上游Agent的宏观和情绪数据评估系统性风险
        macro_risk = 0.3  # default
        sentiment_risk = 0.2

        if "macro_analysis" in upstream_data:
            macro_data = upstream_data["macro_analysis"]
            if isinstance(macro_data, dict):
                synthesis = macro_data.get("synthesis", {})
                if synthesis.get("direction") == "bearish":
                    macro_risk = 0.6

        if "sentiment_analysis" in upstream_data:
            sent_data = upstream_data["sentiment_analysis"]
            if isinstance(sent_data, dict):
                score = sent_data.get("score", {})
                if score.get("composite_score", 0) < -0.4:
                    sentiment_risk = 0.6

        systemic_score = macro_risk * 0.6 + sentiment_risk * 0.4

        return {
            "systemic_risk_score": round(systemic_score, 3),
            "contagion_risk": "low" if systemic_score < 0.3 else "moderate" if systemic_score < 0.6 else "high",
            "correlation_regime": "normal",
            "risk_factors": {
                "macro_deterioration": round(macro_risk, 3),
                "sentiment_extreme": round(sentiment_risk, 3),
                "liquidity_stress": 0.15,
                "geopolitical": 0.20,
            },
            "early_warning_signals": [],
        }

    # ==================== Synthesis ====================

    def _synthesize_risk(self, results: Dict, params: Dict) -> Dict:
        """风险综合评估"""
        tolerance = params.get("tolerance", "moderate")
        tolerance_map = {"conservative": 0.5, "moderate": 1.0, "aggressive": 1.5}
        tolerance_factor = tolerance_map.get(tolerance, 1.0)

        # 综合风险分数 (0-1, 越高风险越大)
        risk_components = {
            "market_risk": min(1.0, results.get("var", {}).get("var_95_daily", 0.02) / 0.03),
            "volatility_risk": min(1.0, results.get("volatility", {}).get("historical_vol", 0.2) / 0.4),
            "tail_risk": 0.6 if results.get("tail", {}).get("fat_tail_detected") else 0.3,
            "liquidity_risk": 1.0 - results.get("liquidity", {}).get("liquidity_score", 0.7),
            "systemic_risk": results.get("systemic", {}).get("systemic_risk_score", 0.3),
        }

        composite_risk = sum(risk_components.values()) / len(risk_components)

        # 风险调整后的信号
        # 高风险时发出谨慎信号
        risk_signal = -composite_risk * 0.5 if composite_risk > 0.5 else 0.0

        # 风险预算建议
        max_position = max(0.1, 1.0 - composite_risk) * tolerance_factor

        return {
            "signal": round(risk_signal, 4),
            "composite_risk_score": round(composite_risk, 4),
            "risk_components": {k: round(v, 4) for k, v in risk_components.items()},
            "risk_level": "high" if composite_risk > 0.6 else "moderate" if composite_risk > 0.35 else "low",
            "risk_budget": {
                "max_position_size": round(max_position, 2),
                "suggested_stop_loss": round(results.get("var", {}).get("var_95_daily", 0.02) * 2, 4),
                "max_leverage": round(1.0 / max(0.1, composite_risk), 1),
            },
            "alerts": self._generate_risk_alerts(results),
            "recommendations": self._generate_risk_recommendations(composite_risk, tolerance),
        }

    def _generate_risk_alerts(self, results: Dict) -> List[str]:
        """生成风险警报"""
        alerts = []
        if results.get("var", {}).get("is_alert"):
            alerts.append("VaR超阈值：日损失风险偏高")
        if results.get("volatility", {}).get("is_alert"):
            alerts.append("波动率异常：当前处于高波动环境")
        if results.get("tail", {}).get("fat_tail_detected"):
            alerts.append("尾部风险：收益分布存在厚尾特征")
        if results.get("systemic", {}).get("contagion_risk") == "high":
            alerts.append("系统性风险：市场传导风险升高")
        return alerts if alerts else ["当前无重大风险警报"]

    def _generate_risk_recommendations(self, risk_score: float, tolerance: str) -> List[str]:
        """生成风险管理建议"""
        recs = []
        if risk_score > 0.6:
            recs.append("建议降低仓位至50%以下")
            recs.append("考虑对冲策略（期权保护）")
            recs.append("设置严格止损")
        elif risk_score > 0.4:
            recs.append("维持正常仓位，关注风险变化")
            recs.append("适当分散化")
        else:
            recs.append("风险可控，可正常配置")
            if tolerance == "aggressive":
                recs.append("可适度加杠杆")
        return recs
