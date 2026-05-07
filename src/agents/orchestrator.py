"""
Orchestrator Agent - 顶层编排Agent
负责理解用户意图、任务分解、Agent调度、结果聚合
"""

import asyncio
from typing import Any, Dict, List, Optional

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore
from ..core.orchestrator import OrchestrationEngine, ResearchRequest, ResearchReport


class OrchestratorAgent(AgentBase):
    """
    编排Agent - 系统入口

    负责:
    - 用户意图理解
    - 分析任务分解
    - Agent调度编排
    - 结果质量控制
    - 最终报告生成
    """

    def __init__(self, engine: OrchestrationEngine,
                 message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None,
                 llm_config: Optional[Dict] = None):
        super().__init__(
            name="OrchestratorAgent",
            capabilities=[AgentCapability.REPORT_GENERATION],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self.engine = engine

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        params = context.parameters
        return {
            "target": params.get("target", ""),
            "depth": params.get("analysis_depth", "comprehensive"),
            "horizon": params.get("time_horizon", "medium_term"),
            "tolerance": params.get("risk_tolerance", "moderate"),
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "build_request", "description": "构建研究请求"},
            {"step": "dispatch", "description": "调度各Agent执行"},
            {"step": "quality_check", "description": "结果质量验证"},
            {"step": "report", "description": "生成最终报告"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        understanding = await self._comprehend_task(context)

        request = ResearchRequest(
            target=understanding["target"],
            analysis_depth=understanding["depth"],
            time_horizon=understanding["horizon"],
            risk_tolerance=understanding["tolerance"],
        )

        report = await self.engine.run_research(request)
        return self._format_report(report)

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if isinstance(result, dict):
            return result.get("overall_confidence", 0.5)
        return 0.5

    def _format_report(self, report: ResearchReport) -> Dict:
        """格式化最终报告"""
        return {
            "target": report.request.target,
            "timestamp": None,
            "executive_summary": {
                "recommendation": report.final_recommendation,
                "confidence": report.confidence,
            },
            "detailed_analysis": {
                "macro": report.macro_analysis,
                "technical": report.technical_signals,
                "sentiment": report.sentiment_score,
                "risk": report.risk_metrics,
                "knowledge": report.knowledge_insights,
                "quant": report.quant_signals,
                "portfolio": report.portfolio_suggestion,
            },
            "agent_performance": report.agent_contributions,
            "execution_time": report.execution_time,
            "overall_confidence": report.confidence,
            "signal": report.final_recommendation.get("consensus", {}).get("net_signal", 0) if report.final_recommendation else 0,
        }
