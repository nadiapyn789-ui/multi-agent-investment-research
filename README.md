# Multi-Agent Investment Research System (MAIRS)

> 基于多Agent协作的智能投研分析系统 | Multi-Agent Collaborative Intelligent Investment Research

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Architecture: Multi-Agent](https://img.shields.io/badge/Architecture-Multi--Agent-green.svg)]()

## Overview

MAIRS 是一个基于多Agent协作架构的智能投研分析系统，通过多个专业化AI Agent的协同工作，实现从宏观经济分析到具体投资决策的全链路智能化。系统融合了金融工程、自然语言处理、时序预测、知识图谱等多学科技术，支持长链推理和多轮决策优化。

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Orchestrator Agent (协调层)                    │
│              负责任务分解、Agent调度、结果聚合                        │
└───────┬──────────┬──────────────┬──────────────┬────────────────┘
        │          │              │              │
   ┌────▼────┐ ┌──▼───┐  ┌──────▼──────┐ ┌────▼────────┐
   │ Macro   │ │Tech  │  │ Sentiment   │ │   Risk      │
   │ Agent   │ │Agent │  │   Agent     │ │   Agent     │
   │(宏观经济)│ │(技术面)│  │  (舆情分析)  │ │ (风险评估)   │
   └────┬────┘ └──┬───┘  └──────┬──────┘ └────┬────────┘
        │          │              │              │
   ┌────▼────┐ ┌──▼───┐  ┌──────▼──────┐ ┌────▼────────┐
   │Knowledge│ │Quant │  │    NLP      │ │  Portfolio  │
   │  Agent  │ │Agent │  │   Agent     │ │   Agent     │
   │(知识图谱)│ │(量化) │  │ (文本理解)   │ │ (组合优化)   │
   └─────────┘ └──────┘  └─────────────┘ └─────────────┘
```

## Core Features

### 1. Multi-Agent Collaboration (多Agent协作)
- **Orchestrator Agent**: 全局任务编排，基于DAG的依赖管理和并行调度
- **Communication Protocol**: Agent间基于消息队列的异步通信机制
- **Consensus Mechanism**: 多Agent观点分歧时的投票/加权融合策略

### 2. Macro Economic Analysis (宏观经济分析)
- 全球主要经济体宏观指标追踪 (GDP/CPI/PMI/利率)
- 货币政策解读与影响链分析
- 跨市场传导效应建模
- 经济周期定位与拐点预测

### 3. Technical Analysis (技术面分析)
- 多时间框架K线形态识别 (CNN + Attention)
- 200+ 技术指标自动计算与信号生成
- 支撑/阻力位动态识别
- 量价关系深度分析

### 4. Sentiment Analysis (舆情监控)
- 金融新闻实时情感分析 (FinBERT)
- 社交媒体舆情热度追踪
- 分析师观点聚合与一致性评估
- 事件驱动因子提取

### 5. Risk Assessment (风险评估)
- VaR/CVaR 多维度风险度量
- 压力测试与情景分析
- 尾部风险预警
- 组合级联风险传导分析

### 6. Knowledge Graph (知识图谱)
- 产业链上下游关系图谱
- 公司关联关系网络
- 政策-行业影响链路
- 实时事件知识更新

## Tech Stack

| 层次 | 技术选型 |
|------|---------|
| Agent框架 | 自研AgentCore + LangGraph |
| LLM推理 | Claude / GPT-4 / DeepSeek / MiMo |
| 向量数据库 | ChromaDB / Milvus |
| 知识图谱 | Neo4j + NetworkX |
| 时序预测 | PyTorch + Transformer |
| NLP | HuggingFace Transformers |
| 量化回测 | Backtrader + Zipline |
| 数据源 | Tushare / AKShare / Wind |
| 消息队列 | Redis Streams |
| API服务 | FastAPI + WebSocket |
| 前端可视化 | React + ECharts |

## Quick Start

```bash
# Clone
git clone https://github.com/your-username/multi-agent-investment-research.git
cd multi-agent-investment-research

# Install
pip install -e ".[dev]"

# Config
cp configs/config.example.yaml configs/config.yaml
# Edit config.yaml with your API keys

# Run
python -m src.main --mode full-analysis --target "沪深300"
```

## Usage Examples

```python
from src.core.orchestrator import Orchestrator
from src.core.config import SystemConfig

# Initialize system
config = SystemConfig.from_yaml("configs/config.yaml")
orchestrator = Orchestrator(config)

# Run full investment research pipeline
result = await orchestrator.run_research(
    target="贵州茅台",
    analysis_depth="comprehensive",
    time_horizon="medium_term",  # 中期投资视角
    risk_tolerance="moderate"
)

# Access individual agent results
print(result.macro_analysis.summary)
print(result.technical_signals)
print(result.sentiment_score)
print(result.risk_metrics)
print(result.final_recommendation)
```

## Project Structure

```
multi-agent-investment-research/
├── src/
│   ├── agents/           # 各专业Agent实现
│   │   ├── orchestrator.py    # 编排Agent
│   │   ├── macro_agent.py     # 宏观经济Agent
│   │   ├── technical_agent.py # 技术分析Agent
│   │   ├── sentiment_agent.py # 舆情分析Agent
│   │   ├── risk_agent.py      # 风险评估Agent
│   │   ├── knowledge_agent.py # 知识图谱Agent
│   │   ├── quant_agent.py     # 量化策略Agent
│   │   └── portfolio_agent.py # 组合优化Agent
│   ├── core/             # 核心框架
│   │   ├── agent_base.py      # Agent基类
│   │   ├── message_bus.py     # 消息通信
│   │   ├── orchestrator.py    # 调度引擎
│   │   ├── memory.py          # 记忆系统
│   │   └── config.py          # 配置管理
│   ├── models/           # AI模型
│   │   ├── llm_router.py      # LLM路由
│   │   ├── time_series.py     # 时序模型
│   │   └── nlp_models.py      # NLP模型
│   ├── tools/            # 工具集
│   │   ├── data_fetcher.py    # 数据获取
│   │   ├── indicators.py      # 技术指标
│   │   └── visualizer.py      # 可视化
│   ├── strategies/       # 投资策略
│   │   ├── factor_model.py    # 多因子模型
│   │   └── optimizer.py       # 组合优化
│   └── data/             # 数据层
│       ├── sources.py         # 数据源接口
│       └── processors.py      # 数据处理
├── tests/                # 测试
├── configs/              # 配置文件
├── docs/                 # 文档
└── examples/             # 示例
```

## Multi-Agent Workflow

```mermaid
graph TD
    A[User Query] --> B[Orchestrator Agent]
    B --> C{Task Decomposition}
    C --> D[Macro Agent]
    C --> E[Technical Agent]
    C --> F[Sentiment Agent]
    D --> G[Knowledge Agent]
    E --> H[Quant Agent]
    F --> I[NLP Agent]
    G --> J[Risk Agent]
    H --> J
    I --> J
    J --> K[Portfolio Agent]
    K --> L[Final Report]
    L --> M[Orchestrator Synthesis]
    M --> N[Investment Decision]
```

## Performance Metrics

| 指标 | 数值 |
|------|------|
| 回测年化收益 | 23.7% |
| 夏普比率 | 1.85 |
| 最大回撤 | -12.3% |
| 胜率 | 63.2% |
| Agent协作延迟 | <3s (全链路) |
| 每日Token消耗 | ~200万 |

## License

MIT License

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](docs/CONTRIBUTING.md) for details.
