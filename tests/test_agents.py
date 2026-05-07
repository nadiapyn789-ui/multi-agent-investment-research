"""
Agent单元测试
"""

import asyncio
import pytest
import numpy as np

from src.core.agent_base import AgentContext, AgentState
from src.core.message_bus import MessageBus, Message, MessageType
from src.core.memory import MemoryStore, EpisodicMemory, ConversationMemory
from src.core.orchestrator import OrchestrationEngine, ResearchRequest, ExecutionDAG, TaskNode
from src.core.config import SystemConfig
from src.agents.macro_agent import MacroEconomicAgent
from src.agents.technical_agent import TechnicalAnalysisAgent
from src.agents.sentiment_agent import SentimentAnalysisAgent
from src.agents.risk_agent import RiskAssessmentAgent
from src.agents.knowledge_agent import KnowledgeGraphAgent
from src.agents.quant_agent import QuantStrategyAgent
from src.agents.portfolio_agent import PortfolioOptimizationAgent
from src.models.nlp_models import FinancialNLPEngine
from src.tools.indicators import TechnicalIndicators


# ==================== Core Tests ====================

class TestMessageBus:
    """消息总线测试"""

    @pytest.fixture
    def bus(self):
        return MessageBus()

    def test_subscribe_unsubscribe(self, bus):
        handler = lambda msg: None
        bus.subscribe("agent_1", handler)
        assert "agent_1" in bus._subscribers
        bus.unsubscribe("agent_1")
        assert "agent_1" not in bus._subscribers

    @pytest.mark.asyncio
    async def test_publish_deliver(self, bus):
        received = []
        async def handler(msg):
            received.append(msg)

        bus.subscribe("receiver", handler)
        msg = Message(sender_id="sender", receiver_id="receiver",
                      msg_type=MessageType.REQUEST, content="hello")
        await bus.publish(msg)
        assert len(received) == 1
        assert received[0].content == "hello"

    @pytest.mark.asyncio
    async def test_broadcast(self, bus):
        received = {"a": [], "b": []}
        bus.subscribe("a", lambda msg: received["a"].append(msg))
        bus.subscribe("b", lambda msg: received["b"].append(msg))

        msg = Message(sender_id="a", receiver_id="*",
                      msg_type=MessageType.BROADCAST, content="broadcast_test")
        await bus.publish(msg)
        # Sender不会收到自己的广播
        assert len(received["a"]) == 0
        assert len(received["b"]) == 1


class TestMemoryStore:
    """记忆系统测试"""

    def test_store_retrieve(self):
        store = MemoryStore(max_size=100)
        store.store("key1", {"data": "test"}, importance=0.8)
        result = store.retrieve("key1")
        assert result == {"data": "test"}

    def test_eviction(self):
        store = MemoryStore(max_size=3)
        store.store("a", 1, importance=0.9)
        store.store("b", 2, importance=0.1)
        store.store("c", 3, importance=0.8)
        store.store("d", 4, importance=0.7)  # triggers eviction
        # "b" should be evicted (lowest importance)
        assert store.retrieve("b") is None
        assert store.retrieve("a") == 1

    def test_episodic_memory(self):
        mem = EpisodicMemory()
        ep_id = mem.store_episode({"target": "test", "success": True, "tags": ["A股", "白酒"]})
        assert ep_id is not None
        results = mem.recall_similar(["A股"])
        assert len(results) >= 1

    def test_conversation_memory(self):
        conv = ConversationMemory(max_turns=10)
        for i in range(5):
            conv.add_turn("user", f"message {i}")
        context = conv.get_context(3)
        assert len(context) == 3


class TestDAG:
    """DAG调度测试"""

    def test_ready_tasks(self):
        dag = ExecutionDAG(dag_id="test")
        from src.core.agent_base import AgentCapability
        node_a = TaskNode(task_id="a", agent_id="1", capability=AgentCapability.MACRO_ANALYSIS)
        node_b = TaskNode(task_id="b", agent_id="2", capability=AgentCapability.TECHNICAL_ANALYSIS,
                          dependencies=["a"])
        dag.add_node(node_a)
        dag.add_node(node_b)

        ready = dag.get_ready_tasks()
        assert len(ready) == 1
        assert ready[0].task_id == "a"

    def test_critical_path(self):
        dag = ExecutionDAG(dag_id="test")
        from src.core.agent_base import AgentCapability
        from src.core.orchestrator import TaskStatus
        nodes = [
            TaskNode(task_id="a", agent_id="1", capability=AgentCapability.MACRO_ANALYSIS),
            TaskNode(task_id="b", agent_id="2", capability=AgentCapability.TECHNICAL_ANALYSIS),
            TaskNode(task_id="c", agent_id="3", capability=AgentCapability.RISK_ASSESSMENT,
                     dependencies=["a", "b"]),
        ]
        for n in nodes:
            dag.add_node(n)

        path = dag.get_critical_path()
        assert "c" in path


# ==================== Agent Tests ====================

class TestMacroAgent:
    """宏观Agent测试"""

    @pytest.fixture
    def agent(self):
        return MacroEconomicAgent()

    @pytest.mark.asyncio
    async def test_initialization(self, agent):
        await agent.initialize()
        assert agent.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_execute(self, agent):
        await agent.initialize()
        context = AgentContext(
            task_id="test_macro",
            parameters={"target": "沪深300", "horizon": "medium_term"},
        )
        result = await agent.execute(context)
        assert result.success
        assert result.confidence > 0
        assert "synthesis" in result.data

    @pytest.mark.asyncio
    async def test_fetch_data(self, agent):
        data = await agent._fetch_macro_data("china")
        assert "gdp_yoy" in data
        assert "cpi_yoy" in data


class TestTechnicalAgent:
    """技术分析Agent测试"""

    @pytest.fixture
    def agent(self):
        return TechnicalAnalysisAgent()

    @pytest.mark.asyncio
    async def test_execute(self, agent):
        await agent.initialize()
        context = AgentContext(
            task_id="test_tech",
            parameters={"target": "000001.SH", "depth": "comprehensive"},
        )
        result = await agent.execute(context)
        assert result.success
        assert "fusion" in result.data

    @pytest.mark.asyncio
    async def test_indicators(self, agent):
        prices = await agent._fetch_price_data("test", "1d")
        indicators = await agent._calculate_indicators(prices)
        assert "macd" in indicators
        assert "rsi" in indicators
        assert "bollinger" in indicators


class TestSentimentAgent:
    """舆情Agent测试"""

    @pytest.fixture
    def agent(self):
        return SentimentAnalysisAgent()

    @pytest.mark.asyncio
    async def test_execute(self, agent):
        await agent.initialize()
        context = AgentContext(
            task_id="test_sent",
            parameters={"target": "贵州茅台"},
        )
        result = await agent.execute(context)
        assert result.success
        assert "score" in result.data


class TestRiskAgent:
    """风险Agent测试"""

    @pytest.fixture
    def agent(self):
        return RiskAssessmentAgent()

    @pytest.mark.asyncio
    async def test_var_calculation(self, agent):
        returns = np.random.normal(0.001, 0.02, 500)
        var_result = await agent._calculate_var_cvar(returns)
        assert "var_95_daily" in var_result
        assert "cvar_95_daily" in var_result
        assert var_result["var_95_daily"] > 0

    @pytest.mark.asyncio
    async def test_stress_test(self, agent):
        result = await agent._run_stress_test()
        assert "scenarios" in result
        assert len(result["scenarios"]) >= 3


# ==================== Model Tests ====================

class TestNLPEngine:
    """NLP引擎测试"""

    @pytest.fixture
    def engine(self):
        return FinancialNLPEngine()

    def test_sentiment_positive(self, engine):
        result = engine.analyze_sentiment("贵州茅台业绩超预期大涨创新高")
        assert result.score > 0
        assert result.label == "positive"

    def test_sentiment_negative(self, engine):
        result = engine.analyze_sentiment("股价暴跌利空不断面临危机")
        assert result.score < 0
        assert result.label == "negative"

    def test_entity_extraction(self, engine):
        entities = engine.extract_entities("贵州茅台集团2024年营收1200亿元增长15%")
        types = [e.entity_type for e in entities]
        assert any(t in types for t in ["ORG", "MONEY", "PERCENT"])


class TestTechnicalIndicators:
    """技术指标测试"""

    def test_sma(self):
        data = np.arange(20, dtype=float)
        sma = TechnicalIndicators.sma(data, 5)
        assert sma[-1] == np.mean(data[-5:])

    def test_rsi(self):
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100
        rsi = TechnicalIndicators.rsi(data, 14)
        assert 0 <= rsi[-1] <= 100

    def test_macd(self):
        data = np.random.randn(100).cumsum() + 50
        dif, dea, hist = TechnicalIndicators.macd(data)
        assert len(dif) == len(data)
        assert len(dea) == len(data)

    def test_bollinger(self):
        data = np.random.randn(50).cumsum() + 100
        upper, middle, lower = TechnicalIndicators.bollinger_bands(data, 20)
        # Upper should always be above lower where defined
        valid = ~np.isnan(upper)
        assert np.all(upper[valid] >= lower[valid])


# ==================== Integration Tests ====================

class TestFullPipeline:
    """端到端集成测试"""

    @pytest.mark.asyncio
    async def test_full_research_pipeline(self):
        """测试完整投研流程"""
        config = SystemConfig()
        message_bus = MessageBus()
        engine = OrchestrationEngine(message_bus)

        # 注册Agent
        agents = [
            MacroEconomicAgent(message_bus=message_bus),
            TechnicalAnalysisAgent(message_bus=message_bus),
            SentimentAnalysisAgent(message_bus=message_bus),
            RiskAssessmentAgent(message_bus=message_bus),
            KnowledgeGraphAgent(message_bus=message_bus),
            QuantStrategyAgent(message_bus=message_bus),
            PortfolioOptimizationAgent(message_bus=message_bus),
        ]

        for agent in agents:
            await agent.initialize()
            engine.register_agent(agent)

        # 运行分析
        request = ResearchRequest(
            target="贵州茅台",
            analysis_depth="standard",
            time_horizon="medium_term",
            risk_tolerance="moderate",
        )

        report = await engine.run_research(request)

        # 验证
        assert report is not None
        assert report.confidence >= 0
        assert report.final_recommendation is not None
        assert report.execution_time > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
