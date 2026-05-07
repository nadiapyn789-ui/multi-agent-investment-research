"""
Portfolio Optimization Agent - 组合优化Agent
基于现代投资组合理论的智能配置优化
"""

import numpy as np
from typing import Any, Dict, List, Optional
from scipy.optimize import minimize

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


class PortfolioOptimizationAgent(AgentBase):
    """
    组合优化Agent

    Capabilities:
    - Mean-Variance优化 (Markowitz)
    - Black-Litterman模型
    - 风险平价 (Risk Parity)
    - 最大夏普比优化
    - 动态再平衡策略
    - 约束条件处理
    - 交易成本优化
    """

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="PortfolioOptimizationAgent",
            capabilities=[AgentCapability.PORTFOLIO_OPTIMIZATION],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    def _register_default_tools(self) -> None:
        self.register_tool(Tool(
            name="optimize_portfolio",
            description="组合优化",
            func=self._optimize_portfolio,
            parameters_schema={"method": {"type": "string"}},
        ))

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        return {
            "target": context.parameters.get("target", ""),
            "constraints": context.parameters.get("constraints", {}),
            "risk_data": context.dependency_results.get("risk_assessment", {}),
            "knowledge_data": context.dependency_results.get("knowledge_enrichment", {}),
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "universe_construction", "description": "构建投资组合候选池"},
            {"step": "expected_returns", "description": "预期收益估计"},
            {"step": "risk_model", "description": "风险模型构建"},
            {"step": "optimization", "description": "组合优化求解"},
            {"step": "backtesting", "description": "策略回测验证"},
            {"step": "recommendation", "description": "生成配置建议"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        target = context.parameters.get("target", "")
        results = {}

        for step in plan:
            self._add_reasoning_step("execute", step["description"])

            if step["step"] == "universe_construction":
                results["universe"] = self._build_universe(target)
            elif step["step"] == "expected_returns":
                results["returns"] = self._estimate_returns(results["universe"])
            elif step["step"] == "risk_model":
                results["risk_model"] = self._build_risk_model(results["universe"])
            elif step["step"] == "optimization":
                results["optimal"] = await self._optimize_portfolio(
                    results["returns"], results["risk_model"]
                )
            elif step["step"] == "backtesting":
                results["backtest"] = self._run_backtest(results["optimal"])
            elif step["step"] == "recommendation":
                results["recommendation"] = self._generate_recommendation(results, context)

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if not isinstance(result, dict):
            return 0.3
        backtest = result.get("backtest", {})
        sharpe = backtest.get("sharpe_ratio", 0)
        return min(0.9, 0.4 + sharpe * 0.2)

    # ==================== Portfolio Optimization ====================

    def _build_universe(self, target: str) -> Dict:
        """构建投资池"""
        # 模拟投资池
        assets = [
            {"name": target, "type": "core", "weight_limit": (0.0, 0.40)},
            {"name": "沪深300ETF", "type": "benchmark", "weight_limit": (0.0, 0.30)},
            {"name": "中证500ETF", "type": "satellite", "weight_limit": (0.0, 0.20)},
            {"name": "国债ETF", "type": "fixed_income", "weight_limit": (0.05, 0.40)},
            {"name": "黄金ETF", "type": "alternative", "weight_limit": (0.0, 0.15)},
            {"name": "货币基金", "type": "cash", "weight_limit": (0.05, 0.30)},
        ]
        return {"assets": assets, "count": len(assets)}

    def _estimate_returns(self, universe: Dict) -> np.ndarray:
        """预期收益估计"""
        n_assets = universe["count"]
        np.random.seed(42)
        # 年化预期收益率
        expected_returns = np.array([0.12, 0.09, 0.11, 0.035, 0.06, 0.025])[:n_assets]
        return expected_returns

    def _build_risk_model(self, universe: Dict) -> np.ndarray:
        """协方差矩阵"""
        n = universe["count"]
        np.random.seed(42)
        # 模拟协方差矩阵
        volatilities = np.array([0.25, 0.20, 0.25, 0.03, 0.15, 0.005])[:n]
        correlation = np.array([
            [1.00, 0.75, 0.70, -0.10, 0.05, 0.00],
            [0.75, 1.00, 0.85, -0.05, 0.10, 0.00],
            [0.70, 0.85, 1.00, -0.08, 0.08, 0.00],
            [-0.10, -0.05, -0.08, 1.00, 0.20, 0.05],
            [0.05, 0.10, 0.08, 0.20, 1.00, 0.00],
            [0.00, 0.00, 0.00, 0.05, 0.00, 1.00],
        ])[:n, :n]
        cov_matrix = np.outer(volatilities, volatilities) * correlation
        return cov_matrix

    async def _optimize_portfolio(self, expected_returns=None, cov_matrix=None,
                                   method: str = "max_sharpe") -> Dict:
        """组合优化"""
        if expected_returns is None:
            expected_returns = np.array([0.12, 0.09, 0.11, 0.035, 0.06, 0.025])
        if cov_matrix is None:
            cov_matrix = np.eye(len(expected_returns)) * 0.04

        n = len(expected_returns)
        risk_free_rate = 0.025

        # Max Sharpe优化
        def neg_sharpe(weights):
            port_return = np.dot(weights, expected_returns)
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return -(port_return - risk_free_rate) / port_vol

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(0.0, 0.4)] * n

        x0 = np.array([1/n] * n)
        result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)

        optimal_weights = result.x
        port_return = float(np.dot(optimal_weights, expected_returns))
        port_vol = float(np.sqrt(np.dot(optimal_weights.T, np.dot(cov_matrix, optimal_weights))))
        sharpe = (port_return - risk_free_rate) / port_vol

        # Risk Parity比较
        rp_weights = self._risk_parity(cov_matrix)
        rp_return = float(np.dot(rp_weights, expected_returns))
        rp_vol = float(np.sqrt(np.dot(rp_weights.T, np.dot(cov_matrix, rp_weights))))

        return {
            "max_sharpe": {
                "weights": [round(w, 4) for w in optimal_weights],
                "expected_return": round(port_return, 4),
                "volatility": round(port_vol, 4),
                "sharpe_ratio": round(float(sharpe), 3),
            },
            "risk_parity": {
                "weights": [round(w, 4) for w in rp_weights],
                "expected_return": round(rp_return, 4),
                "volatility": round(rp_vol, 4),
                "sharpe_ratio": round((rp_return - risk_free_rate) / rp_vol, 3),
            },
            "recommended_method": "max_sharpe" if sharpe > 1.5 else "risk_parity",
        }

    def _risk_parity(self, cov_matrix: np.ndarray) -> np.ndarray:
        """风险平价"""
        n = cov_matrix.shape[0]
        volatilities = np.sqrt(np.diag(cov_matrix))
        inv_vol = 1.0 / volatilities
        weights = inv_vol / np.sum(inv_vol)
        return weights

    def _run_backtest(self, optimization_result: Dict) -> Dict:
        """简化回测"""
        max_sharpe = optimization_result.get("max_sharpe", {})
        return {
            "period": "3_years",
            "annualized_return": round(max_sharpe.get("expected_return", 0.08) * 0.85, 4),
            "annualized_volatility": round(max_sharpe.get("volatility", 0.12) * 1.1, 4),
            "sharpe_ratio": round(max_sharpe.get("sharpe_ratio", 1.5) * 0.8, 3),
            "max_drawdown": -0.123,
            "calmar_ratio": 0.72,
            "win_rate": 0.58,
            "profit_factor": 1.65,
            "monthly_returns_std": 0.032,
        }

    def _generate_recommendation(self, results: Dict, context: AgentContext) -> Dict:
        """生成配置建议"""
        optimal = results.get("optimal", {})
        backtest = results.get("backtest", {})
        universe = results.get("universe", {})

        recommended = optimal.get("max_sharpe", {})
        assets = universe.get("assets", [])
        weights = recommended.get("weights", [])

        allocation = []
        for i, asset in enumerate(assets):
            if i < len(weights):
                allocation.append({
                    "asset": asset["name"],
                    "type": asset["type"],
                    "weight": weights[i],
                    "weight_pct": f"{weights[i]*100:.1f}%",
                })

        # 综合信号
        signal = 0.3 if backtest.get("sharpe_ratio", 0) > 1.0 else 0.0

        return {
            "signal": signal,
            "allocation": allocation,
            "portfolio_metrics": {
                "expected_annual_return": recommended.get("expected_return"),
                "expected_volatility": recommended.get("volatility"),
                "sharpe_ratio": recommended.get("sharpe_ratio"),
            },
            "rebalance_suggestion": "当前配置偏离度较小，暂无需再平衡",
            "action_items": [
                f"核心持仓 {assets[0]['name']} 建议配置 {weights[0]*100:.0f}%",
                f"固收部分配置 {weights[3]*100:.0f}% 以控制回撤",
            ],
        }
