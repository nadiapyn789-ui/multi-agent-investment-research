"""
Knowledge Graph Agent - 知识图谱Agent
产业链关系图谱、公司关联网络、政策影响链路
"""

import asyncio
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from ..core.agent_base import AgentBase, AgentContext, AgentCapability, Tool
from ..core.message_bus import MessageBus
from ..core.memory import MemoryStore


@dataclass
class Entity:
    """知识图谱实体"""
    entity_id: str
    name: str
    entity_type: str  # company/industry/policy/person/product
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    """实体间关系"""
    source_id: str
    target_id: str
    relation_type: str  # supply_chain/compete/invest/regulate/cooperate
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)


class KnowledgeGraphAgent(AgentBase):
    """
    知识图谱Agent

    Capabilities:
    - 产业链上下游关系构建与查询
    - 公司股权/人员关联网络
    - 政策-行业影响链路推理
    - 事件传导路径分析
    - 竞争格局图谱
    - 实时知识更新与融合
    - 多跳推理
    """

    def __init__(self, message_bus: Optional[MessageBus] = None,
                 memory: Optional[MemoryStore] = None, llm_config: Optional[Dict] = None):
        super().__init__(
            name="KnowledgeGraphAgent",
            capabilities=[AgentCapability.KNOWLEDGE_GRAPH],
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self._entities: Dict[str, Entity] = {}
        self._relations: List[Relation] = []
        self._adjacency: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)

    def _register_default_tools(self) -> None:
        self.register_tool(Tool(
            name="build_supply_chain",
            description="构建产业链图谱",
            func=self._build_supply_chain,
            parameters_schema={"target": {"type": "string"}},
        ))
        self.register_tool(Tool(
            name="find_related_companies",
            description="查找关联公司",
            func=self._find_related_companies,
            parameters_schema={"company": {"type": "string"}, "hops": {"type": "integer"}},
        ))
        self.register_tool(Tool(
            name="trace_policy_impact",
            description="追踪政策影响链路",
            func=self._trace_policy_impact,
            parameters_schema={"policy": {"type": "string"}},
        ))
        self.register_tool(Tool(
            name="competition_landscape",
            description="竞争格局分析",
            func=self._analyze_competition,
            parameters_schema={"target": {"type": "string"}},
        ))

    # ==================== Core Logic ====================

    async def _comprehend_task(self, context: AgentContext) -> Dict[str, Any]:
        return {
            "target": context.parameters.get("target", ""),
            "macro_context": context.dependency_results.get("macro_analysis", {}),
        }

    async def _plan_execution(self, understanding: Dict, context: AgentContext) -> List[Dict]:
        return [
            {"step": "build_graph", "description": "构建目标相关知识图谱"},
            {"step": "supply_chain", "description": "产业链分析"},
            {"step": "relations", "description": "关联公司网络"},
            {"step": "policy_impact", "description": "政策影响分析"},
            {"step": "competition", "description": "竞争格局"},
            {"step": "insights", "description": "知识推理与洞察"},
        ]

    async def _execute_reasoning(self, plan: List[Dict], context: AgentContext) -> Any:
        target = context.parameters.get("target", "")
        results = {}

        for step in plan:
            self._add_reasoning_step("execute", step["description"])

            if step["step"] == "build_graph":
                results["graph"] = await self._build_knowledge_graph(target)
            elif step["step"] == "supply_chain":
                results["supply_chain"] = await self._build_supply_chain(target)
            elif step["step"] == "relations":
                results["relations"] = await self._find_related_companies(target, hops=2)
            elif step["step"] == "policy_impact":
                results["policy"] = await self._trace_policy_impact(target)
            elif step["step"] == "competition":
                results["competition"] = await self._analyze_competition(target)
            elif step["step"] == "insights":
                results["insights"] = self._derive_insights(results)

        return results

    async def _assess_confidence(self, result: Any, context: AgentContext) -> float:
        if not isinstance(result, dict):
            return 0.3
        completeness = sum(1 for v in result.values() if v) / max(1, len(result))
        return min(0.85, completeness * 0.8 + 0.2)

    # ==================== Knowledge Graph Operations ====================

    async def _build_knowledge_graph(self, target: str) -> Dict:
        """构建目标相关知识图谱"""
        # 模拟知识图谱数据
        entities = [
            Entity(f"e_{target}", target, "company", {"industry": "白酒", "market_cap": "2万亿"}),
            Entity("e_kweichow", "贵州茅台", "company", {"industry": "白酒", "market_cap": "2.1万亿"}),
            Entity("e_wuliangye", "五粮液", "company", {"industry": "白酒", "market_cap": "5000亿"}),
            Entity("e_luzhou", "泸州老窖", "company", {"industry": "白酒", "market_cap": "3000亿"}),
            Entity("e_grain", "粮食种植", "industry", {"stage": "upstream"}),
            Entity("e_packaging", "包装材料", "industry", {"stage": "upstream"}),
            Entity("e_distribution", "经销渠道", "industry", {"stage": "downstream"}),
            Entity("e_catering", "餐饮行业", "industry", {"stage": "downstream"}),
            Entity("e_consumption_policy", "消费促进政策", "policy", {}),
        ]

        relations = [
            Relation("e_grain", f"e_{target}", "supply", 0.8),
            Relation("e_packaging", f"e_{target}", "supply", 0.6),
            Relation(f"e_{target}", "e_distribution", "distribute", 0.9),
            Relation(f"e_{target}", "e_catering", "serve", 0.7),
            Relation(f"e_{target}", "e_wuliangye", "compete", 0.85),
            Relation(f"e_{target}", "e_luzhou", "compete", 0.7),
            Relation("e_consumption_policy", f"e_{target}", "benefit", 0.6),
        ]

        # 存储
        for e in entities:
            self._entities[e.entity_id] = e
        self._relations = relations
        for r in relations:
            self._adjacency[r.source_id].append((r.target_id, r.relation_type, r.weight))
            self._adjacency[r.target_id].append((r.source_id, r.relation_type, r.weight))

        return {
            "entity_count": len(entities),
            "relation_count": len(relations),
            "entity_types": list(set(e.entity_type for e in entities)),
            "relation_types": list(set(r.relation_type for r in relations)),
        }

    async def _build_supply_chain(self, target: str = "") -> Dict:
        """产业链分析"""
        return {
            "upstream": {
                "raw_materials": [
                    {"name": "高粱/小麦", "dependency": "high", "supply_stability": "stable"},
                    {"name": "水源", "dependency": "critical", "supply_stability": "stable"},
                ],
                "packaging": [
                    {"name": "玻璃瓶", "dependency": "medium", "supply_stability": "stable"},
                    {"name": "纸箱包装", "dependency": "low", "supply_stability": "stable"},
                ],
                "vulnerability_score": 0.2,  # 上游风险低
            },
            "midstream": {
                "production": "自有产能充足",
                "capacity_utilization": 0.85,
                "expansion_plans": "十四五产能扩张中",
            },
            "downstream": {
                "channels": [
                    {"name": "经销商网络", "revenue_share": 0.65, "trend": "stable"},
                    {"name": "直营电商", "revenue_share": 0.15, "trend": "growing"},
                    {"name": "团购/定制", "revenue_share": 0.20, "trend": "growing"},
                ],
                "end_consumers": ["高端商务", "宴席", "收藏投资", "自饮"],
            },
            "chain_health": "healthy",
            "key_risk_points": ["消费降级风险", "政策限制风险"],
        }

    async def _find_related_companies(self, company: str = "", hops: int = 2) -> Dict:
        """多跳关联查找"""
        # BFS遍历
        visited: Set[str] = set()
        related = []
        queue = [(f"e_{company}", 0)]
        visited.add(f"e_{company}")

        while queue:
            node_id, depth = queue.pop(0)
            if depth >= hops:
                continue
            for neighbor_id, rel_type, weight in self._adjacency.get(node_id, []):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    entity = self._entities.get(neighbor_id)
                    if entity:
                        related.append({
                            "name": entity.name,
                            "type": entity.entity_type,
                            "relation": rel_type,
                            "distance": depth + 1,
                            "relevance": weight * (0.8 ** depth),
                        })
                    queue.append((neighbor_id, depth + 1))

        # 按相关性排序
        related.sort(key=lambda x: x["relevance"], reverse=True)

        return {
            "target": company,
            "related_entities": related[:20],
            "total_found": len(related),
            "network_density": len(self._relations) / max(1, len(self._entities) ** 2),
        }

    async def _trace_policy_impact(self, target: str = "") -> Dict:
        """追踪政策影响链路"""
        return {
            "relevant_policies": [
                {
                    "policy": "扩大内需战略",
                    "impact_path": ["政策出台", "消费信心提升", "高端消费增长", "白酒需求上升"],
                    "impact_score": 0.7,
                    "time_lag": "3-6个月",
                    "certainty": "high",
                },
                {
                    "policy": "反腐与限制三公消费",
                    "impact_path": ["政策收紧", "政商消费场景缩减", "部分需求转移"],
                    "impact_score": -0.3,
                    "time_lag": "即时",
                    "certainty": "medium",
                },
                {
                    "policy": "消费税改革",
                    "impact_path": ["税率调整", "终端价格变化", "需求弹性响应"],
                    "impact_score": -0.4,
                    "time_lag": "1-3个月",
                    "certainty": "low",  # 尚未落地
                },
            ],
            "net_policy_impact": 0.3,
            "policy_environment": "overall_supportive",
        }

    async def _analyze_competition(self, target: str = "") -> Dict:
        """竞争格局分析"""
        return {
            "market_position": "leader",
            "market_share": 0.32,
            "competitive_advantages": [
                "品牌壁垒极高",
                "产品稀缺性（产能有限）",
                "定价权强",
                "渠道掌控力",
            ],
            "competitors": [
                {"name": "五粮液", "market_share": 0.18, "threat_level": "medium"},
                {"name": "泸州老窖", "market_share": 0.08, "threat_level": "low"},
                {"name": "汾酒", "market_share": 0.06, "threat_level": "low"},
            ],
            "competitive_dynamics": "stable_oligopoly",
            "moat_strength": "wide",
            "disruption_risk": "very_low",
        }

    # ==================== Insights ====================

    def _derive_insights(self, results: Dict) -> Dict:
        """从知识图谱中推导投资洞察"""
        supply_chain = results.get("supply_chain", {})
        competition = results.get("competition", {})
        policy = results.get("policy", {})

        # 综合信号
        chain_health = 0.3 if supply_chain.get("chain_health") == "healthy" else -0.2
        moat_signal = 0.4 if competition.get("moat_strength") == "wide" else 0.1
        policy_signal = policy.get("net_policy_impact", 0)

        signal = chain_health + moat_signal + policy_signal

        return {
            "signal": round(max(-1, min(1, signal)), 4),
            "key_insights": [
                f"产业链健康度: {supply_chain.get('chain_health', 'unknown')}",
                f"竞争壁垒: {competition.get('moat_strength', 'unknown')}",
                f"政策环境: {policy.get('policy_environment', 'unknown')}",
            ],
            "investment_thesis": self._generate_thesis(results),
            "risk_factors_from_graph": [
                "消费降级对高端白酒的潜在冲击",
                "消费税改革不确定性",
            ],
            "catalyst_from_graph": [
                "产能扩张带来的中长期增长",
                "直营占比提升的利润弹性",
            ],
        }

    def _generate_thesis(self, results: Dict) -> str:
        """生成投资逻辑"""
        competition = results.get("competition", {})
        if competition.get("moat_strength") == "wide":
            return "强品牌壁垒+产能稀缺+定价权，构成长期确定性增长逻辑"
        return "关注竞争格局变化与行业增速"
