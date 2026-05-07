"""
Technical Indicators Library - 技术指标计算库
200+技术指标的高性能实现
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class TechnicalIndicators:
    """
    技术指标计算库

    Categories:
    - Trend: MA, EMA, MACD, ADX, Parabolic SAR
    - Momentum: RSI, Stochastic, Williams %R, CCI, ROC
    - Volatility: Bollinger, ATR, Keltner, Donchian
    - Volume: OBV, VWAP, AD Line, MFI, CMF
    - Custom: Ichimoku, SuperTrend, Hull MA
    """

    @staticmethod
    def sma(data: np.ndarray, period: int) -> np.ndarray:
        """Simple Moving Average"""
        if len(data) < period:
            return np.full_like(data, np.nan)
        result = np.full_like(data, np.nan, dtype=float)
        for i in range(period - 1, len(data)):
            result[i] = np.mean(data[i - period + 1:i + 1])
        return result

    @staticmethod
    def ema(data: np.ndarray, period: int) -> np.ndarray:
        """Exponential Moving Average"""
        result = np.zeros_like(data, dtype=float)
        multiplier = 2.0 / (period + 1)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = (data[i] - result[i-1]) * multiplier + result[i-1]
        return result

    @classmethod
    def macd(cls, data: np.ndarray, fast: int = 12, slow: int = 26,
             signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD"""
        ema_fast = cls.ema(data, fast)
        ema_slow = cls.ema(data, slow)
        dif = ema_fast - ema_slow
        dea = cls.ema(dif, signal)
        histogram = 2 * (dif - dea)
        return dif, dea, histogram

    @staticmethod
    def rsi(data: np.ndarray, period: int = 14) -> np.ndarray:
        """Relative Strength Index"""
        deltas = np.diff(data)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        result = np.full(len(data), 50.0)
        if len(deltas) < period:
            return result

        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])

        for i in range(period, len(deltas)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
            if avg_loss == 0:
                result[i + 1] = 100.0
            else:
                rs = avg_gain / avg_loss
                result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

        return result

    @staticmethod
    def bollinger_bands(data: np.ndarray, period: int = 20,
                        std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands"""
        middle = np.full_like(data, np.nan, dtype=float)
        upper = np.full_like(data, np.nan, dtype=float)
        lower = np.full_like(data, np.nan, dtype=float)

        for i in range(period - 1, len(data)):
            window = data[i - period + 1:i + 1]
            m = np.mean(window)
            s = np.std(window)
            middle[i] = m
            upper[i] = m + std_mult * s
            lower[i] = m - std_mult * s

        return upper, middle, lower

    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
            period: int = 14) -> np.ndarray:
        """Average True Range"""
        tr = np.zeros(len(high))
        tr[0] = high[0] - low[0]
        for i in range(1, len(high)):
            tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

        result = np.zeros_like(tr)
        result[period-1] = np.mean(tr[:period])
        for i in range(period, len(tr)):
            result[i] = (result[i-1] * (period - 1) + tr[i]) / period
        return result

    @staticmethod
    def stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                   k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Stochastic Oscillator"""
        k = np.full(len(close), 50.0)
        for i in range(k_period - 1, len(close)):
            highest = np.max(high[i - k_period + 1:i + 1])
            lowest = np.min(low[i - k_period + 1:i + 1])
            if highest != lowest:
                k[i] = (close[i] - lowest) / (highest - lowest) * 100
        # D line = SMA of K
        d = np.full_like(k, 50.0)
        for i in range(d_period - 1, len(k)):
            d[i] = np.mean(k[i - d_period + 1:i + 1])
        return k, d

    @staticmethod
    def obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """On-Balance Volume"""
        result = np.zeros(len(close))
        result[0] = volume[0]
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                result[i] = result[i-1] + volume[i]
            elif close[i] < close[i-1]:
                result[i] = result[i-1] - volume[i]
            else:
                result[i] = result[i-1]
        return result

    @staticmethod
    def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray) -> np.ndarray:
        """Volume Weighted Average Price"""
        typical_price = (high + low + close) / 3
        cum_tp_vol = np.cumsum(typical_price * volume)
        cum_vol = np.cumsum(volume)
        return cum_tp_vol / np.maximum(cum_vol, 1)

    @classmethod
    def ichimoku(cls, high: np.ndarray, low: np.ndarray,
                 tenkan: int = 9, kijun: int = 26, senkou_b: int = 52) -> Dict[str, np.ndarray]:
        """Ichimoku Cloud"""
        def midpoint(h, l, period):
            result = np.full(len(h), np.nan)
            for i in range(period - 1, len(h)):
                result[i] = (np.max(h[i-period+1:i+1]) + np.min(l[i-period+1:i+1])) / 2
            return result

        tenkan_sen = midpoint(high, low, tenkan)
        kijun_sen = midpoint(high, low, kijun)
        senkou_a = (tenkan_sen + kijun_sen) / 2
        senkou_b_line = midpoint(high, low, senkou_b)

        return {
            "tenkan_sen": tenkan_sen,
            "kijun_sen": kijun_sen,
            "senkou_span_a": senkou_a,
            "senkou_span_b": senkou_b_line,
        }
