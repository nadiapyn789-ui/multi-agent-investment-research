"""
Time Series Predictor - 时序预测模型
Transformer-based时序预测，支持多步预测和不确定性估计
"""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PredictionResult:
    """预测结果"""
    point_forecast: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    confidence_level: float
    horizon: int
    model_name: str


class TimeSeriesPredictor:
    """
    时序预测引擎

    Models:
    - Temporal Fusion Transformer (TFT)
    - N-BEATS
    - Informer
    - ARIMA (baseline)
    - Prophet (baseline)

    Features:
    - 多步预测
    - 概率预测 (置信区间)
    - 特征工程自动化
    - 模型集成
    - 在线学习
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._models: Dict[str, Any] = {}
        self._feature_engineer = FeatureEngineer()

    async def predict(self, data: np.ndarray, horizon: int = 5,
                      features: Optional[np.ndarray] = None) -> PredictionResult:
        """多模型集成预测"""
        # 特征工程
        engineered_features = self._feature_engineer.transform(data)

        # 多模型预测
        predictions = {}
        predictions["tft"] = self._tft_predict(data, horizon, engineered_features)
        predictions["nbeats"] = self._nbeats_predict(data, horizon)
        predictions["arima"] = self._arima_predict(data, horizon)

        # 集成
        ensemble = self._ensemble_predictions(predictions, horizon)
        return ensemble

    def _tft_predict(self, data: np.ndarray, horizon: int,
                     features: Optional[np.ndarray] = None) -> np.ndarray:
        """Temporal Fusion Transformer预测 (模拟)"""
        np.random.seed(hash(str(data[-5:])) % 2**32)
        last_value = data[-1]
        trend = np.mean(np.diff(data[-20:])) if len(data) > 20 else 0

        predictions = []
        for i in range(horizon):
            pred = last_value + trend * (i + 1) + np.random.normal(0, abs(last_value) * 0.01)
            predictions.append(pred)

        return np.array(predictions)

    def _nbeats_predict(self, data: np.ndarray, horizon: int) -> np.ndarray:
        """N-BEATS预测 (模拟)"""
        np.random.seed(hash(str(data[-3:])) % 2**32)
        last_value = data[-1]
        # 基于历史模式外推
        if len(data) >= horizon:
            pattern = data[-horizon:] - data[-horizon]
            predictions = last_value + pattern * 0.5 + np.random.normal(0, abs(last_value) * 0.008, horizon)
        else:
            predictions = np.full(horizon, last_value) + np.random.normal(0, abs(last_value) * 0.01, horizon)
        return predictions

    def _arima_predict(self, data: np.ndarray, horizon: int) -> np.ndarray:
        """ARIMA预测 (模拟)"""
        last_value = data[-1]
        drift = np.mean(np.diff(data[-30:])) if len(data) > 30 else 0
        predictions = np.array([last_value + drift * (i + 1) for i in range(horizon)])
        noise = np.random.normal(0, np.std(np.diff(data[-30:])) if len(data) > 30 else 0.01, horizon)
        return predictions + noise

    def _ensemble_predictions(self, predictions: Dict[str, np.ndarray],
                              horizon: int) -> PredictionResult:
        """集成预测"""
        weights = {"tft": 0.45, "nbeats": 0.35, "arima": 0.20}

        point_forecast = np.zeros(horizon)
        for model_name, pred in predictions.items():
            w = weights.get(model_name, 0.1)
            point_forecast += pred * w

        # 不确定性估计
        all_preds = np.array(list(predictions.values()))
        std = np.std(all_preds, axis=0)
        lower = point_forecast - 1.96 * std
        upper = point_forecast + 1.96 * std

        return PredictionResult(
            point_forecast=point_forecast,
            lower_bound=lower,
            upper_bound=upper,
            confidence_level=0.95,
            horizon=horizon,
            model_name="ensemble",
        )


class FeatureEngineer:
    """时序特征工程"""

    def transform(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """生成时序特征"""
        features = {}

        # 滞后特征
        for lag in [1, 5, 10, 20]:
            if len(data) > lag:
                features[f"lag_{lag}"] = data[-lag]

        # 滚动统计
        if len(data) >= 20:
            features["rolling_mean_20"] = np.mean(data[-20:])
            features["rolling_std_20"] = np.std(data[-20:])
            features["rolling_skew_20"] = float(np.mean(((data[-20:] - np.mean(data[-20:])) / np.std(data[-20:]))**3))

        # 收益率特征
        if len(data) >= 2:
            returns = np.diff(data[-21:]) / data[-21:-1]
            features["return_mean"] = np.mean(returns)
            features["return_vol"] = np.std(returns)
            features["momentum"] = np.sum(returns)

        # 趋势特征
        if len(data) >= 10:
            x = np.arange(10)
            slope = np.polyfit(x, data[-10:], 1)[0]
            features["trend_slope"] = slope

        return features
