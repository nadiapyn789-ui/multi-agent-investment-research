"""
Report Visualizer - 研报可视化
生成图表、仪表盘数据
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class ChartConfig:
    """图表配置"""
    chart_type: str  # line/bar/candlestick/pie/radar/heatmap
    title: str
    data: Dict[str, Any] = field(default_factory=dict)
    options: Dict[str, Any] = field(default_factory=dict)


class ReportVisualizer:
    """
    研报可视化引擎

    生成ECharts兼容的图表配置
    """

    def generate_dashboard(self, report_data: Dict) -> Dict:
        """生成完整仪表盘"""
        charts = {
            "overview": self._overview_card(report_data),
            "signal_gauge": self._signal_gauge(report_data),
            "risk_radar": self._risk_radar(report_data),
            "sentiment_timeline": self._sentiment_timeline(report_data),
            "factor_heatmap": self._factor_heatmap(report_data),
            "portfolio_pie": self._portfolio_pie(report_data),
        }
        return charts

    def _overview_card(self, data: Dict) -> Dict:
        """总览卡片"""
        recommendation = data.get("final_recommendation", {})
        return {
            "type": "card",
            "title": "投研分析总览",
            "metrics": {
                "signal_direction": recommendation.get("direction", "neutral"),
                "confidence": recommendation.get("confidence", 0),
                "suggested_action": recommendation.get("suggested_action", "HOLD"),
            },
        }

    def _signal_gauge(self, data: Dict) -> ChartConfig:
        """信号仪表盘"""
        consensus = data.get("final_recommendation", {}).get("consensus", {})
        signal = consensus.get("net_signal", 0)

        return ChartConfig(
            chart_type="gauge",
            title="综合信号强度",
            data={"value": round(signal * 100, 1), "min": -100, "max": 100},
            options={
                "color_zones": [
                    {"min": -100, "max": -30, "color": "#e74c3c"},
                    {"min": -30, "max": 30, "color": "#f39c12"},
                    {"min": 30, "max": 100, "color": "#27ae60"},
                ],
            },
        )

    def _risk_radar(self, data: Dict) -> ChartConfig:
        """风险雷达图"""
        risk = data.get("risk_metrics", {})
        synthesis = risk.get("synthesis", {}) if risk else {}
        components = synthesis.get("risk_components", {})

        return ChartConfig(
            chart_type="radar",
            title="风险维度分析",
            data={
                "indicators": list(components.keys()) if components else ["market", "volatility", "tail", "liquidity", "systemic"],
                "values": list(components.values()) if components else [0.5, 0.5, 0.5, 0.5, 0.5],
            },
        )

    def _sentiment_timeline(self, data: Dict) -> ChartConfig:
        """情感时间线"""
        return ChartConfig(
            chart_type="line",
            title="舆情情感趋势",
            data={"series": [{"name": "sentiment", "data": [0.1, 0.2, 0.15, 0.3, 0.25]}]},
        )

    def _factor_heatmap(self, data: Dict) -> ChartConfig:
        """因子热力图"""
        return ChartConfig(
            chart_type="heatmap",
            title="多因子评分热力图",
            data={"categories": ["value", "growth", "momentum", "quality", "volatility"]},
        )

    def _portfolio_pie(self, data: Dict) -> ChartConfig:
        """组合配置饼图"""
        portfolio = data.get("portfolio_suggestion", {})
        recommendation = portfolio.get("recommendation", {}) if portfolio else {}
        allocation = recommendation.get("allocation", [])

        return ChartConfig(
            chart_type="pie",
            title="推荐资产配置",
            data={
                "items": [
                    {"name": a.get("asset", ""), "value": a.get("weight", 0)}
                    for a in allocation
                ] if allocation else [{"name": "未知", "value": 1}],
            },
        )
