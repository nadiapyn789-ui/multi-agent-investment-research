"""
MAIRS - Multi-Agent Investment Research System
主入口文件
"""

import asyncio
import argparse
import json
import time
from typing import Optional

from .core.config import SystemConfig
from .core.message_bus import MessageBus
from .core.memory import MemoryStore, EpisodicMemory
from .core.orchestrator import OrchestrationEngine, ResearchRequest
from .agents.orchestrator import OrchestratorAgent
from .agents.macro_agent import MacroEconomicAgent
from .agents.technical_agent import TechnicalAnalysisAgent
from .agents.sentiment_agent import SentimentAnalysisAgent
from .agents.risk_agent import RiskAssessmentAgent
from .agents.knowledge_agent import KnowledgeGraphAgent
from .agents.quant_agent import QuantStrategyAgent
from .agents.portfolio_agent import PortfolioOptimizationAgent


class MAIRSSystem:
    """MAIRS系统主类"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.message_bus = MessageBus()
        self.memory = MemoryStore(max_size=config.memory_max_size)
        self.episodic_memory = EpisodicMemory(max_episodes=config.episodic_memory_size)

        # 初始化引擎
        self.engine = OrchestrationEngine(self.message_bus, config.to_dict())

        # 初始化Agent
        self._agents = {}
        self._init_agents()

    def _init_agents(self) -> None:
        """初始化所有Agent"""
        agent_classes = {
            "macro": MacroEconomicAgent,
            "technical": TechnicalAnalysisAgent,
            "sentiment": SentimentAnalysisAgent,
            "risk": RiskAssessmentAgent,
            "knowledge": KnowledgeGraphAgent,
            "quant": QuantStrategyAgent,
            "portfolio": PortfolioOptimizationAgent,
        }

        for name, cls in agent_classes.items():
            agent_cfg = self.config.agents.get(name)
            if agent_cfg and agent_cfg.enabled:
                agent = cls(
                    message_bus=self.message_bus,
                    memory=self.memory,
                    llm_config=self.config.llm.__dict__,
                )
                self._agents[name] = agent
                self.engine.register_agent(agent)

        # Orchestrator Agent
        self.orchestrator = OrchestratorAgent(
            engine=self.engine,
            message_bus=self.message_bus,
            memory=self.memory,
            llm_config=self.config.llm.__dict__,
        )
        self._agents["orchestrator"] = self.orchestrator

    async def startup(self) -> None:
        """系统启动"""
        print("=" * 60)
        print("  MAIRS - Multi-Agent Investment Research System")
        print("  多Agent智能投研分析系统 v0.1.0")
        print("=" * 60)
        print(f"\n  已注册Agent: {len(self._agents)}")
        for name, agent in self._agents.items():
            print(f"    - {name}: {agent.name} [{agent.state.value}]")
        print()

        await self.message_bus.start()
        for agent in self._agents.values():
            await agent.initialize()

    async def shutdown(self) -> None:
        """系统关闭"""
        for agent in self._agents.values():
            await agent.shutdown()
        await self.message_bus.stop()
        print("\n系统已关闭")

    async def run_analysis(self, target: str, depth: str = "comprehensive",
                           horizon: str = "medium_term",
                           tolerance: str = "moderate") -> dict:
        """运行完整分析"""
        print(f"\n{'='*60}")
        print(f"  开始分析: {target}")
        print(f"  分析深度: {depth} | 时间视角: {horizon} | 风险偏好: {tolerance}")
        print(f"{'='*60}\n")

        start_time = time.time()

        request = ResearchRequest(
            target=target,
            analysis_depth=depth,
            time_horizon=horizon,
            risk_tolerance=tolerance,
        )

        report = await self.engine.run_research(request)

        elapsed = time.time() - start_time
        print(f"\n分析完成! 耗时: {elapsed:.2f}s")
        print(f"整体置信度: {report.confidence:.2%}")

        if report.final_recommendation:
            rec = report.final_recommendation
            print(f"\n{'='*60}")
            print(f"  最终建议: {rec.get('suggested_action', 'N/A')}")
            print(f"  方向: {rec.get('direction', 'N/A')}")
            print(f"  置信度: {rec.get('confidence', 0):.2%}")
            print(f"{'='*60}")

        # 存储经验
        self.episodic_memory.store_episode({
            "target": target,
            "success": True,
            "confidence": report.confidence,
            "execution_time": elapsed,
            "tags": [target, depth, horizon],
        })

        return {
            "target": target,
            "recommendation": report.final_recommendation,
            "macro": report.macro_analysis,
            "technical": report.technical_signals,
            "sentiment": report.sentiment_score,
            "risk": report.risk_metrics,
            "portfolio": report.portfolio_suggestion,
            "confidence": report.confidence,
            "execution_time": elapsed,
        }


async def main():
    """CLI入口"""
    parser = argparse.ArgumentParser(description="MAIRS - 多Agent智能投研系统")
    parser.add_argument("--target", type=str, default="贵州茅台", help="分析标的")
    parser.add_argument("--mode", type=str, default="full-analysis",
                        choices=["full-analysis", "quick-scan", "risk-only"])
    parser.add_argument("--depth", type=str, default="comprehensive",
                        choices=["quick", "standard", "comprehensive"])
    parser.add_argument("--horizon", type=str, default="medium_term",
                        choices=["short_term", "medium_term", "long_term"])
    parser.add_argument("--tolerance", type=str, default="moderate",
                        choices=["conservative", "moderate", "aggressive"])
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--output", type=str, default=None, help="输出JSON文件路径")

    args = parser.parse_args()

    # 加载配置
    try:
        config = SystemConfig.from_yaml(args.config)
    except FileNotFoundError:
        print(f"配置文件未找到: {args.config}，使用默认配置")
        config = SystemConfig()

    # 初始化系统
    system = MAIRSSystem(config)
    await system.startup()

    try:
        result = await system.run_analysis(
            target=args.target,
            depth=args.depth,
            horizon=args.horizon,
            tolerance=args.tolerance,
        )

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2, default=str)
            print(f"\n结果已保存至: {args.output}")

    finally:
        await system.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
