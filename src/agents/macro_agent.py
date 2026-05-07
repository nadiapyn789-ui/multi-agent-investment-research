"""
Macro Economic Agent - 宏观经济分析Agent
负责全球宏观经济指标追踪、政策解读、经济周期定位
"""

import asyncio
from typing import Any, Dict, List, Optional

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


class MacroEconomicAgent(AgentBase):
    """
    宏观经济分析Agent

    Capabilities:
    - 宏观经济指标追踪 (GDP/CPI/PMI/M2/社融)
    - 货币政策与财政政策解读
    - 全球流动性分析
    - 经济周期阶段判定
    - 利率/汇率传导效应分析
    - 跨市场宏观因子提取
    """

    # 经济周期阶段
    CYCLE_PHASES = ["recovery", "expansion", "slowdown", "contraction"]

    # 关键宏观指标
    KEY_INDICATORS = {
        "china": ["gdp_yoy", "cpi_yoy", "pmi_mfg", "m2_yoy", "social_financing",
                  "fixed_asset_inv", "retail_sales", "industrial_production"],
        "us": ["gdp_growth", "cpi_yoy", "core_pce", "nonfarm_payroll",
                "unemployment_rate", "fed_funds_rate", "ism_pmi"],
        "global": ["dollar_index", "us10y_yield", "oil_price",
                   "copper_price", "baltic_dry_index"],
    }

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="MacroEconomicAgent",
            capabilities=[AgentCapability.MACRO_ANALYSIS],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self._indicator_cache: Dict[str, Any] = {}
        self._cycle_state: Optional[str] = None

    def _register_default_tools(self) -> None:
        """注册宏观分析工具"""
        self.register_tool(Tool(
            name="fetch_macro_data",
            description="获取宏观经济数据",
            func=self._fetch_macro_data,
            parameters_schema={
                "region": {"type": "string", "enum": ["china", "us", "global"]},
                "indicator": {"type": "string"},
                "period": {"type": "string", "default": "1y"},
            },
        ))
        self.register_tool(Tool(
            name="analyze_policy",
            description="分析货币/财政政策",
            func=self._analyze_policy,
            parameters_schema={
                "policy_type": {"type": "string", "enum": ["monetary", "fiscal"]},
                "region": {"type": "string"},
            },
        ))
        self.register_tool(Tool(
            name="detect_cycle_phase",
            description="检测经济周期阶段",
            func=self._detect_cycle_phase,
            parameters_schema={
                "indicators": {"type": "object"},
            },
        ))
        self.register_tool(Tool(
            name="analyze_liquidity",
            description="分析全球流动性",
            func=self._analyze_liquidity,
            parameters_schema={},
        ))

    # ==================== Core Logic ====================

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        """理解宏观分析任务"""
        target = context.parameters.get("target", "")
        horizon = context.parameters.get("horizon", "medium_term")

        return {
            "target": target,
            "horizon": horizon,
            "required_analyses": [
                "economic_cycle_positioning",
                "monetary_policy_stance",
                "liquidity_conditions",
                "cross_market_impact",
                "sector_rotation_signal",
            ],
            "relevant_regions": self._determine_regions(target),
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        """制定宏观分析计划"""
        regions = understanding["relevant_regions"]
        plan = []

        # Step 1: 数据收集
        plan.append({
            "step": "data_collection",
            "description": "收集各区域宏观经济数据",
            "actions": [
                {"tool": "fetch_macro_data", "params": {"region": r, "period": "1y"}}
                for r in regions
            ],
        })

        # Step 2: 周期定位
        plan.append({
            "step": "cycle_detection",
            "description": "判定当前经济周期阶段",
            "actions": [{"tool": "detect_cycle_phase"}],
        })

        # Step 3: 政策分析
        plan.append({
            "step": "policy_analysis",
            "description": "分析当前政策立场与方向",
            "actions": [
                {"tool": "analyze_policy", "params": {"policy_type": "monetary", "region": "china"}},
                {"tool": "analyze_policy", "params": {"policy_type": "fiscal", "region": "china"}},
            ],
        })

        # Step 4: 流动性分析
        plan.append({
            "step": "liquidity_analysis",
            "description": "评估全球流动性环境",
            "actions": [{"tool": "analyze_liquidity"}],
        })

        # Step 5: 综合判断
        plan.append({
            "step": "synthesis",
            "description": "综合宏观判断与投资启示",
            "actions": [],
        })

        return plan

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        """执行宏观分析推理"""
        results = {}

        for step in plan:
            step_name = step["step"]
            self._add_reasoning_step("execute", f"执行: {step['description']}")

            if step_name == "data_collection":
                results["macro_data"] = await self._collect_all_data(step["actions"])

            elif step_name == "cycle_detection":
                results["cycle"] = await self._detect_cycle_phase(
                    results.get("macro_data", {})
                )

            elif step_name == "policy_analysis":
                results["policy"] = await self._comprehensive_policy_analysis()

            elif step_name == "liquidity_analysis":
                results["liquidity"] = await self._analyze_liquidity()

            elif step_name == "synthesis":
                results["synthesis"] = self._synthesize_macro_view(results)

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        """评估宏观分析置信度"""
        if not isinstance(result, dict):
            return 0.3

        confidence_factors = []

        # 数据完整性
        data_completeness = len(result.get("macro_data", {})) / max(len(self.KEY_INDICATORS), 1)
        confidence_factors.append(min(1.0, data_completeness))

        # 信号一致性
        synthesis = result.get("synthesis", {})
        signal_consistency = synthesis.get("consistency_score", 0.5)
        confidence_factors.append(signal_consistency)

        # 历史验证
        confidence_factors.append(0.7)  # 基线

        return sum(confidence_factors) / len(confidence_factors) if confidence_factors else 0.5

    # ==================== Analysis Tools ====================

    async def _fetch_macro_data(self, region: str = "china",
                                indicator: str = "", period: str = "1y") -> Dict:
        """获取宏观数据(模拟)"""
        # 生产环境对接 tushare / akshare / wind
        import numpy as np

        indicators = self.KEY_INDICATORS.get(region, [])
        data = {}

        for ind in indicators:
            # 模拟数据生成
            np.random.seed(hash(ind) % 2**32)
            data[ind] = {
                "current": round(np.random.uniform(-2, 8), 2),
                "previous": round(np.random.uniform(-2, 8), 2),
                "trend": np.random.choice(["up", "down", "flat"]),
                "percentile_rank": round(np.random.uniform(0, 100), 1),
            }

        self._indicator_cache[region] = data
        return data

    async def _analyze_policy(self, policy_type: str = "monetary",
                              region: str = "china") -> Dict:
        """分析政策"""
        policy_signals = {
            "monetary": {
                "stance": "accommodative",  # tight/neutral/accommodative
                "direction": "easing",  # tightening/stable/easing
                "tools_used": ["MLF利率下调", "降准", "结构性再贷款"],
                "forward_guidance": "保持流动性合理充裕",
                "impact_assessment": {
                    "equity": "positive",
                    "bond": "positive",
                    "currency": "neutral_to_negative",
                    "real_estate": "positive",
                },
            },
            "fiscal": {
                "stance": "proactive",
                "deficit_rate": 3.8,
                "special_bonds": 4.0,  # 万亿
                "focus_areas": ["新基建", "科技创新", "绿色转型", "消费刺激"],
                "impact_assessment": {
                    "infrastructure": "strong_positive",
                    "technology": "positive",
                    "consumption": "moderate_positive",
                },
            },
        }
        return policy_signals.get(policy_type, {})

    async def _detect_cycle_phase(self, indicators: Dict = None) -> Dict:
        """检测经济周期阶段"""
        # 基于领先指标综合判断
        # 生产环境使用OECD CLI、PMI趋势、信贷脉冲等

        cycle_analysis = {
            "current_phase": "recovery",
            "phase_duration_months": 6,
            "transition_probability": {
                "stay_current": 0.55,
                "to_expansion": 0.35,
                "to_slowdown": 0.10,
            },
            "leading_indicators": {
                "pmi_new_orders": {"value": 51.2, "signal": "expansion"},
                "credit_impulse": {"value": 0.8, "signal": "supportive"},
                "yield_curve": {"value": 0.45, "signal": "normal"},
                "m1_m2_scissors": {"value": -2.1, "signal": "cautious"},
            },
            "sector_implications": {
                "cyclicals": "overweight",
                "defensives": "underweight",
                "growth": "neutral",
                "value": "overweight",
            },
        }

        self._cycle_state = cycle_analysis["current_phase"]
        return cycle_analysis

    async def _analyze_liquidity(self) -> Dict:
        """全球流动性分析"""
        return {
            "global_liquidity": {
                "fed_balance_sheet_trend": "stable",
                "global_m2_growth": 4.2,
                "cross_border_flows": "neutral",
                "dollar_liquidity": "adequate",
            },
            "china_liquidity": {
                "interbank_rate": {"dr007": 1.82, "r007": 1.95},
                "excess_reserve_ratio": 1.5,
                "net_injection_7d": 200,  # 亿
                "assessment": "reasonably_adequate",
            },
            "risk_signals": {
                "credit_spread_widening": False,
                "funding_stress": "low",
                "market_leverage": "moderate",
            },
            "overall_score": 0.7,  # 0-1, higher = more liquidity
        }

    async def _comprehensive_policy_analysis(self) -> Dict:
        """综合政策分析"""
        monetary = await self._analyze_policy("monetary", "china")
        fiscal = await self._analyze_policy("fiscal", "china")
        return {"monetary": monetary, "fiscal": fiscal}

    # ==================== Helpers ====================

    async def _collect_all_data(self, actions: List[Dict]) -> Dict:
        """并行收集所有数据"""
        results = {}
        tasks = []
        for action in actions:
            params = action.get("params", {})
            tasks.append(self._fetch_macro_data(**params))

        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        for i, action in enumerate(actions):
            region = action.get("params", {}).get("region", f"region_{i}")
            if not isinstance(gathered[i], Exception):
                results[region] = gathered[i]

        return results

    def _synthesize_macro_view(self, results: Dict) -> Dict:
        """综合宏观视图"""
        cycle = results.get("cycle", {})
        policy = results.get("policy", {})
        liquidity = results.get("liquidity", {})

        # 综合信号
        cycle_signal = 0.3 if cycle.get("current_phase") in ["recovery", "expansion"] else -0.3
        policy_signal = 0.4 if policy.get("monetary", {}).get("stance") == "accommodative" else -0.2
        liquidity_signal = (liquidity.get("overall_score", 0.5) - 0.5) * 0.8

        net_signal = cycle_signal + policy_signal + liquidity_signal

        # 信号一致性 (各子信号方向是否一致)
        signals = [cycle_signal, policy_signal, liquidity_signal]
        positive = sum(1 for s in signals if s > 0)
        consistency = positive / len(signals) if positive > len(signals) / 2 else (len(signals) - positive) / len(signals)

        return {
            "signal": max(-1.0, min(1.0, net_signal)),
            "direction": "bullish" if net_signal > 0.2 else "bearish" if net_signal < -0.2 else "neutral",
            "cycle_phase": cycle.get("current_phase", "unknown"),
            "policy_stance": "supportive" if policy_signal > 0 else "restrictive",
            "liquidity_condition": "abundant" if liquidity_signal > 0 else "tight",
            "consistency_score": consistency,
            "key_risks": self._identify_macro_risks(results),
            "investment_implications": self._derive_implications(cycle, policy, liquidity),
        }

    def _determine_regions(self, target: str) -> List[str]:
        """确定相关区域"""
        # 默认分析中国 + 全球
        return ["china", "global", "us"]

    def _identify_macro_risks(self, results: Dict) -> List[str]:
        """识别宏观风险"""
        risks = []
        liquidity = results.get("liquidity", {})
        if liquidity.get("risk_signals", {}).get("credit_spread_widening"):
            risks.append("信用利差扩大，信用风险上升")
        if liquidity.get("risk_signals", {}).get("funding_stress") == "high":
            risks.append("资金面紧张")

        cycle = results.get("cycle", {})
        if cycle.get("transition_probability", {}).get("to_slowdown", 0) > 0.3:
            risks.append("经济放缓风险较高")

        if not risks:
            risks.append("当前无重大宏观风险信号")
        return risks

    def _derive_implications(self, cycle: Dict, policy: Dict, liquidity: Dict) -> Dict:
        """推导投资启示"""
        phase = cycle.get("current_phase", "unknown")
        sector_impl = cycle.get("sector_implications", {})

        return {
            "asset_allocation": {
                "equity": "overweight" if phase in ["recovery", "expansion"] else "underweight",
                "bond": "underweight" if phase == "expansion" else "overweight",
                "commodity": "overweight" if phase == "expansion" else "neutral",
                "cash": "underweight" if phase in ["recovery", "expansion"] else "overweight",
            },
            "sector_rotation": sector_impl,
            "style_preference": "value" if phase == "recovery" else "growth" if phase == "expansion" else "defensive",
        }
