"""
Orchestration Engine - 多Agent编排调度引擎
基于DAG的任务分解与并行调度，支持动态重规划
"""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum
from collections import defaultdict

from .agent_base import AgentBase, AgentContext, AgentResult, AgentCapability
from .message_bus import MessageBus, Message, MessageType


class TaskStatus(Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class TaskNode:
    """DAG中的任务节点"""
    task_id: str
    agent_id: str
    capability: AgentCapability
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[AgentResult] = None
    priority: int = 0
    timeout: float = 120.0
    retry_count: int = 0
    max_retries: int = 2


@dataclass
class ExecutionDAG:
    """任务执行DAG"""
    dag_id: str
    nodes: Dict[str, TaskNode] = field(default_factory=dict)
    edges: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def add_node(self, node: TaskNode) -> None:
        self.nodes[node.task_id] = node
        for dep in node.dependencies:
            self.edges[dep].append(node.task_id)

    def get_ready_tasks(self) -> List[TaskNode]:
        """获取所有依赖已满足、可执行的任务"""
        ready = []
        for node in self.nodes.values():
            if node.status != TaskStatus.PENDING:
                continue
            deps_satisfied = all(
                self.nodes[dep].status == TaskStatus.COMPLETED
                for dep in node.dependencies
                if dep in self.nodes
            )
            if deps_satisfied:
                node.status = TaskStatus.READY
                ready.append(node)
        return sorted(ready, key=lambda n: -n.priority)

    def get_critical_path(self) -> List[str]:
        """计算关键路径"""
        # 拓扑排序 + 最长路径
        in_degree = defaultdict(int)
        for node_id, children in self.edges.items():
            for child in children:
                in_degree[child] += 1

        queue = [nid for nid in self.nodes if in_degree[nid] == 0]
        dist = {nid: 0 for nid in self.nodes}
        parent = {nid: None for nid in self.nodes}

        while queue:
            current = queue.pop(0)
            for child in self.edges.get(current, []):
                if dist[current] + 1 > dist[child]:
                    dist[child] = dist[current] + 1
                    parent[child] = current
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        # 回溯关键路径
        end_node = max(dist, key=dist.get)
        path = []
        while end_node is not None:
            path.append(end_node)
            end_node = parent[end_node]
        return list(reversed(path))

    @property
    def is_complete(self) -> bool:
        return all(
            n.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)
            for n in self.nodes.values()
        )

    @property
    def has_failures(self) -> bool:
        return any(n.status == TaskStatus.FAILED for n in self.nodes.values())


class ConsensusStrategy(Enum):
    """多Agent共识策略"""
    MAJORITY_VOTE = "majority_vote"
    WEIGHTED_AVERAGE = "weighted_average"
    HIGHEST_CONFIDENCE = "highest_confidence"
    BAYESIAN_FUSION = "bayesian_fusion"


@dataclass
class ResearchRequest:
    """投研分析请求"""
    target: str
    analysis_depth: str = "comprehensive"
    time_horizon: str = "medium_term"
    risk_tolerance: str = "moderate"
    focus_areas: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResearchReport:
    """投研分析报告"""
    request: ResearchRequest
    macro_analysis: Optional[Dict] = None
    technical_signals: Optional[Dict] = None
    sentiment_score: Optional[Dict] = None
    risk_metrics: Optional[Dict] = None
    knowledge_insights: Optional[Dict] = None
    quant_signals: Optional[Dict] = None
    portfolio_suggestion: Optional[Dict] = None
    final_recommendation: Optional[Dict] = None
    confidence: float = 0.0
    execution_time: float = 0.0
    agent_contributions: Dict[str, Any] = field(default_factory=dict)


class OrchestrationEngine:
    """
    编排引擎 - 管理多Agent协作的核心

    Responsibilities:
    - 任务分解与DAG构建
    - Agent选择与分配
    - 并行调度
    - 结果聚合与共识
    - 动态重规划
    - 全局状态管理
    """

    def __init__(self, message_bus: MessageBus, config: Optional[Dict] = None):
        self.message_bus = message_bus
        self.config = config or {}
        self._agents: Dict[str, AgentBase] = {}
        self._capability_map: Dict[AgentCapability, List[str]] = defaultdict(list)
        self._execution_history: List[ExecutionDAG] = []
        self._consensus_strategy = ConsensusStrategy.WEIGHTED_AVERAGE

    # ==================== Agent Management ====================

    def register_agent(self, agent: AgentBase) -> None:
        """注册Agent"""
        self._agents[agent.agent_id] = agent
        for cap in agent.capabilities:
            self._capability_map[cap].append(agent.agent_id)

    def get_agent_by_capability(self, capability: AgentCapability) -> Optional[AgentBase]:
        """根据能力获取Agent"""
        agent_ids = self._capability_map.get(capability, [])
        if agent_ids:
            return self._agents[agent_ids[0]]
        return None

    # ==================== Core Orchestration ====================

    async def run_research(self, request: ResearchRequest) -> ResearchReport:
        """
        执行完整投研分析流程

        Pipeline:
        1. 任务分解 -> DAG
        2. 并行调度各Agent
        3. 收集中间结果
        4. 交叉验证与共识
        5. 综合报告生成
        """
        start_time = time.time()

        # 1. 构建执行DAG
        dag = self._build_research_dag(request)

        # 2. 执行DAG
        await self._execute_dag(dag)

        # 3. 收集结果
        results = self._collect_results(dag)

        # 4. 共识融合
        consensus = await self._build_consensus(results, request)

        # 5. 生成报告
        report = self._synthesize_report(request, results, consensus)
        report.execution_time = time.time() - start_time

        return report

    def _build_research_dag(self, request: ResearchRequest) -> ExecutionDAG:
        """
        构建投研分析DAG

        DAG Structure:
        Level 0: [Macro, Technical, Sentiment] (并行)
        Level 1: [Knowledge] (依赖 Macro)
        Level 2: [Quant] (依赖 Technical)
        Level 3: [Risk] (依赖 Level 0-2 全部完成)
        Level 4: [Portfolio] (依赖 Risk)
        """
        dag = ExecutionDAG(dag_id=str(uuid.uuid4()))

        # Level 0 - 并行任务
        macro_task = TaskNode(
            task_id="macro_analysis",
            agent_id=self._get_agent_id(AgentCapability.MACRO_ANALYSIS),
            capability=AgentCapability.MACRO_ANALYSIS,
            parameters={"target": request.target, "horizon": request.time_horizon},
            priority=3,
        )

        tech_task = TaskNode(
            task_id="technical_analysis",
            agent_id=self._get_agent_id(AgentCapability.TECHNICAL_ANALYSIS),
            capability=AgentCapability.TECHNICAL_ANALYSIS,
            parameters={"target": request.target, "depth": request.analysis_depth},
            priority=3,
        )

        sentiment_task = TaskNode(
            task_id="sentiment_analysis",
            agent_id=self._get_agent_id(AgentCapability.SENTIMENT_ANALYSIS),
            capability=AgentCapability.SENTIMENT_ANALYSIS,
            parameters={"target": request.target},
            priority=2,
        )

        # Level 1
        knowledge_task = TaskNode(
            task_id="knowledge_enrichment",
            agent_id=self._get_agent_id(AgentCapability.KNOWLEDGE_GRAPH),
            capability=AgentCapability.KNOWLEDGE_GRAPH,
            parameters={"target": request.target},
            dependencies=["macro_analysis"],
            priority=2,
        )

        # Level 2
        quant_task = TaskNode(
            task_id="quant_signals",
            agent_id=self._get_agent_id(AgentCapability.QUANTITATIVE),
            capability=AgentCapability.QUANTITATIVE,
            parameters={"target": request.target, "horizon": request.time_horizon},
            dependencies=["technical_analysis"],
            priority=2,
        )

        # Level 3
        risk_task = TaskNode(
            task_id="risk_assessment",
            agent_id=self._get_agent_id(AgentCapability.RISK_ASSESSMENT),
            capability=AgentCapability.RISK_ASSESSMENT,
            parameters={
                "target": request.target,
                "tolerance": request.risk_tolerance,
            },
            dependencies=[
                "macro_analysis", "technical_analysis",
                "sentiment_analysis", "quant_signals"
            ],
            priority=1,
        )

        # Level 4
        portfolio_task = TaskNode(
            task_id="portfolio_optimization",
            agent_id=self._get_agent_id(AgentCapability.PORTFOLIO_OPTIMIZATION),
            capability=AgentCapability.PORTFOLIO_OPTIMIZATION,
            parameters={
                "target": request.target,
                "constraints": request.constraints,
            },
            dependencies=["risk_assessment", "knowledge_enrichment"],
            priority=0,
        )

        # 添加到DAG
        for task in [macro_task, tech_task, sentiment_task,
                     knowledge_task, quant_task, risk_task, portfolio_task]:
            dag.add_node(task)

        return dag

    async def _execute_dag(self, dag: ExecutionDAG) -> None:
        """执行DAG - 最大化并行度"""
        while not dag.is_complete:
            ready_tasks = dag.get_ready_tasks()
            if not ready_tasks:
                if dag.has_failures:
                    # 动态重规划
                    await self._replan_on_failure(dag)
                break

            # 并行执行所有就绪任务
            tasks = [self._execute_task(node, dag) for node in ready_tasks]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute_task(self, node: TaskNode, dag: ExecutionDAG) -> None:
        """执行单个任务节点"""
        node.status = TaskStatus.RUNNING
        agent = self._agents.get(node.agent_id)

        if not agent:
            node.status = TaskStatus.FAILED
            return

        # 构建上下文，注入依赖结果
        dep_results = {}
        for dep_id in node.dependencies:
            dep_node = dag.nodes.get(dep_id)
            if dep_node and dep_node.result:
                dep_results[dep_id] = dep_node.result.data

        context = AgentContext(
            task_id=node.task_id,
            parameters=node.parameters,
            dependencies=node.dependencies,
            dependency_results=dep_results,
        )

        try:
            result = await asyncio.wait_for(
                agent.execute(context),
                timeout=node.timeout
            )
            node.result = result
            node.status = TaskStatus.COMPLETED if result.success else TaskStatus.FAILED

            if node.status == TaskStatus.FAILED and node.retry_count < node.max_retries:
                node.retry_count += 1
                node.status = TaskStatus.PENDING
        except asyncio.TimeoutError:
            node.status = TaskStatus.FAILED
        except Exception:
            node.status = TaskStatus.FAILED

    async def _replan_on_failure(self, dag: ExecutionDAG) -> None:
        """失败时动态重规划"""
        failed_nodes = [n for n in dag.nodes.values() if n.status == TaskStatus.FAILED]

        for node in failed_nodes:
            # 尝试找替代Agent
            alt_agents = self._capability_map.get(node.capability, [])
            alt_agents = [a for a in alt_agents if a != node.agent_id]

            if alt_agents and node.retry_count < node.max_retries:
                node.agent_id = alt_agents[0]
                node.status = TaskStatus.PENDING
                node.retry_count += 1
            else:
                # 标记下游任务为跳过
                for downstream_id in dag.edges.get(node.task_id, []):
                    dag.nodes[downstream_id].status = TaskStatus.SKIPPED

    # ==================== Consensus & Fusion ====================

    async def _build_consensus(self, results: Dict[str, AgentResult],
                               request: ResearchRequest) -> Dict[str, Any]:
        """多Agent结果共识融合"""
        if self._consensus_strategy == ConsensusStrategy.WEIGHTED_AVERAGE:
            return self._weighted_average_consensus(results)
        elif self._consensus_strategy == ConsensusStrategy.HIGHEST_CONFIDENCE:
            return self._highest_confidence_consensus(results)
        elif self._consensus_strategy == ConsensusStrategy.BAYESIAN_FUSION:
            return self._bayesian_fusion(results)
        else:
            return self._majority_vote_consensus(results)

    def _weighted_average_consensus(self, results: Dict[str, AgentResult]) -> Dict:
        """加权平均共识"""
        signals = {}
        total_weight = 0.0

        # 各Agent的信号权重 (基于置信度和历史表现)
        weight_map = {
            "macro_analysis": 0.20,
            "technical_analysis": 0.25,
            "sentiment_analysis": 0.15,
            "risk_assessment": 0.20,
            "quant_signals": 0.20,
        }

        bullish_score = 0.0
        bearish_score = 0.0

        for task_id, result in results.items():
            if not result or not result.success:
                continue

            base_weight = weight_map.get(task_id, 0.1)
            confidence_weight = base_weight * result.confidence
            total_weight += confidence_weight

            # 从各Agent结果中提取方向性信号
            data = result.data or {}
            signal = data.get("signal", 0.0)  # -1 to 1
            if signal > 0:
                bullish_score += signal * confidence_weight
            else:
                bearish_score += abs(signal) * confidence_weight

        if total_weight > 0:
            net_signal = (bullish_score - bearish_score) / total_weight
        else:
            net_signal = 0.0

        return {
            "net_signal": net_signal,
            "bullish_score": bullish_score,
            "bearish_score": bearish_score,
            "confidence": min(total_weight, 1.0),
            "direction": "bullish" if net_signal > 0.1 else "bearish" if net_signal < -0.1 else "neutral",
        }

    def _highest_confidence_consensus(self, results: Dict[str, AgentResult]) -> Dict:
        """最高置信度共识"""
        best_result = max(
            (r for r in results.values() if r and r.success),
            key=lambda r: r.confidence,
            default=None
        )
        if best_result:
            return {"primary_signal": best_result.data, "confidence": best_result.confidence}
        return {"primary_signal": None, "confidence": 0.0}

    def _bayesian_fusion(self, results: Dict[str, AgentResult]) -> Dict:
        """贝叶斯融合"""
        # Prior: uniform
        prior_bullish = 0.5
        prior_bearish = 0.5

        for result in results.values():
            if not result or not result.success:
                continue
            data = result.data or {}
            signal = data.get("signal", 0.0)
            confidence = result.confidence

            # 简化的贝叶斯更新
            if signal > 0:
                likelihood_bull = 0.5 + signal * confidence * 0.4
                likelihood_bear = 1.0 - likelihood_bull
            else:
                likelihood_bear = 0.5 + abs(signal) * confidence * 0.4
                likelihood_bull = 1.0 - likelihood_bear

            # Posterior
            prior_bullish = prior_bullish * likelihood_bull
            prior_bearish = prior_bearish * likelihood_bear

            # Normalize
            total = prior_bullish + prior_bearish
            if total > 0:
                prior_bullish /= total
                prior_bearish /= total

        return {
            "posterior_bullish": prior_bullish,
            "posterior_bearish": prior_bearish,
            "direction": "bullish" if prior_bullish > 0.6 else "bearish" if prior_bearish > 0.6 else "neutral",
            "conviction": abs(prior_bullish - prior_bearish),
        }

    def _majority_vote_consensus(self, results: Dict[str, AgentResult]) -> Dict:
        """多数投票共识"""
        votes = {"bullish": 0, "bearish": 0, "neutral": 0}
        for result in results.values():
            if not result or not result.success:
                continue
            data = result.data or {}
            signal = data.get("signal", 0.0)
            if signal > 0.1:
                votes["bullish"] += 1
            elif signal < -0.1:
                votes["bearish"] += 1
            else:
                votes["neutral"] += 1
        direction = max(votes, key=votes.get)
        return {"votes": votes, "direction": direction}

    # ==================== Report Synthesis ====================

    def _collect_results(self, dag: ExecutionDAG) -> Dict[str, AgentResult]:
        """收集DAG执行结果"""
        return {
            node.task_id: node.result
            for node in dag.nodes.values()
            if node.result is not None
        }

    def _synthesize_report(self, request: ResearchRequest,
                           results: Dict[str, AgentResult],
                           consensus: Dict) -> ResearchReport:
        """综合研报生成"""
        report = ResearchReport(request=request)

        # 填充各模块结果
        if "macro_analysis" in results and results["macro_analysis"].success:
            report.macro_analysis = results["macro_analysis"].data
        if "technical_analysis" in results and results["technical_analysis"].success:
            report.technical_signals = results["technical_analysis"].data
        if "sentiment_analysis" in results and results["sentiment_analysis"].success:
            report.sentiment_score = results["sentiment_analysis"].data
        if "risk_assessment" in results and results["risk_assessment"].success:
            report.risk_metrics = results["risk_assessment"].data
        if "knowledge_enrichment" in results and results["knowledge_enrichment"].success:
            report.knowledge_insights = results["knowledge_enrichment"].data
        if "quant_signals" in results and results["quant_signals"].success:
            report.quant_signals = results["quant_signals"].data
        if "portfolio_optimization" in results and results["portfolio_optimization"].success:
            report.portfolio_suggestion = results["portfolio_optimization"].data

        # 最终建议
        report.final_recommendation = {
            "consensus": consensus,
            "direction": consensus.get("direction", "neutral"),
            "confidence": consensus.get("confidence", 0.0),
            "suggested_action": self._generate_action(consensus, request),
        }

        report.confidence = consensus.get("confidence", 0.0)
        report.agent_contributions = {
            task_id: {
                "confidence": r.confidence,
                "execution_time": r.execution_time,
                "reasoning_steps": len(r.reasoning_chain),
            }
            for task_id, r in results.items() if r
        }

        return report

    def _generate_action(self, consensus: Dict, request: ResearchRequest) -> str:
        """生成投资建议"""
        direction = consensus.get("direction", "neutral")
        confidence = consensus.get("confidence", 0.0)

        if confidence < 0.3:
            return "HOLD - 信号不足，建议观望"

        if direction == "bullish":
            if confidence > 0.7:
                return "STRONG BUY - 多维信号一致看多，高置信度"
            return "BUY - 偏多信号，建议轻仓布局"
        elif direction == "bearish":
            if confidence > 0.7:
                return "STRONG SELL - 多维信号一致看空，建议减仓"
            return "SELL - 偏空信号，建议降低敞口"
        else:
            return "HOLD - 多空分歧，建议等待明确信号"

    # ==================== Helpers ====================

    def _get_agent_id(self, capability: AgentCapability) -> str:
        """获取具备指定能力的Agent ID"""
        agents = self._capability_map.get(capability, [])
        return agents[0] if agents else ""
