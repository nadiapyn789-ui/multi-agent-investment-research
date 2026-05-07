"""
Quick Start Example - 快速上手示例
演示如何使用MAIRS进行投研分析
"""

import asyncio
from src.core.config import SystemConfig
from src.main import MAIRSSystem


async def example_full_analysis():
    """完整分析示例"""
    # 使用默认配置
    config = SystemConfig()

    # 初始化系统
    system = MAIRSSystem(config)
    await system.startup()

    try:
        # 运行分析
        result = await system.run_analysis(
            target="贵州茅台",
            depth="comprehensive",
            horizon="medium_term",
            tolerance="moderate",
        )

        # 输出结果
        print("\n" + "=" * 60)
        print("分析结果摘要")
        print("=" * 60)

        rec = result.get("recommendation", {})
        print(f"\n标的: {result['target']}")
        print(f"建议: {rec.get('suggested_action', 'N/A')}")
        print(f"方向: {rec.get('direction', 'N/A')}")
        print(f"置信度: {result['confidence']:.2%}")
        print(f"耗时: {result['execution_time']:.2f}s")

        # 各维度分析
        print("\n--- 宏观分析 ---")
        macro = result.get("macro", {})
        if macro:
            synthesis = macro.get("synthesis", {})
            print(f"  经济周期: {synthesis.get('cycle_phase', 'N/A')}")
            print(f"  政策环境: {synthesis.get('policy_stance', 'N/A')}")
            print(f"  流动性: {synthesis.get('liquidity_condition', 'N/A')}")

        print("\n--- 技术面 ---")
        tech = result.get("technical", {})
        if tech:
            fusion = tech.get("fusion", {})
            print(f"  综合信号: {fusion.get('direction', 'N/A')}")
            print(f"  信号强度: {fusion.get('signal', 0):.4f}")

        print("\n--- 舆情分析 ---")
        sent = result.get("sentiment", {})
        if sent:
            score = sent.get("score", {})
            print(f"  情感评分: {score.get('composite_score', 0):.4f}")
            print(f"  情感标签: {score.get('sentiment_label', 'N/A')}")

        print("\n--- 风险评估 ---")
        risk = result.get("risk", {})
        if risk:
            synthesis = risk.get("synthesis", {})
            print(f"  风险等级: {synthesis.get('risk_level', 'N/A')}")
            print(f"  综合风险分: {synthesis.get('composite_risk_score', 0):.4f}")

    finally:
        await system.shutdown()


async def example_single_agent():
    """单Agent调用示例"""
    from src.agents.macro_agent import MacroEconomicAgent
    from src.core.agent_base import AgentContext

    # 单独使用宏观Agent
    agent = MacroEconomicAgent()
    await agent.initialize()

    context = AgentContext(
        task_id="demo_macro",
        parameters={"target": "A股大盘", "horizon": "short_term"},
    )

    result = await agent.execute(context)
    print(f"\n宏观分析结果:")
    print(f"  成功: {result.success}")
    print(f"  置信度: {result.confidence:.2%}")
    print(f"  推理步骤: {len(result.reasoning_chain)}")
    print(f"  耗时: {result.execution_time:.2f}s")

    if result.data:
        synthesis = result.data.get("synthesis", {})
        print(f"  信号方向: {synthesis.get('direction', 'N/A')}")


if __name__ == "__main__":
    print("=" * 60)
    print("  MAIRS Quick Start Examples")
    print("=" * 60)

    print("\n[1] 完整投研分析流程:")
    asyncio.run(example_full_analysis())

    print("\n\n[2] 单Agent调用:")
    asyncio.run(example_single_agent())
