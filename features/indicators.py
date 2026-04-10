"""
Advanced Technical Indicators
-------------------------------
Computes a comprehensive set of technical indicators for ML features.
Includes moving averages, oscillators, volatility, momentum, and
band indicators.
"""

import pandas as pd
import numpy as np


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    for i in range(period, len(avg_gain)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    df["BB_Middle"] = df["Close"].rolling(period).mean()
    bb_std = df["Close"].rolling(period).std()
    df["BB_Upper"] = df["BB_Middle"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Middle"] - 2 * bb_std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average True Range -- measures volatility."""
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = true_range.rolling(period).mean()
    return df


def add_volatility(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    daily_ret = df["Close"].pct_change()
    df["Volatility"] = daily_ret.rolling(period).std() * np.sqrt(252) * 100
    return df


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df["Daily_Return"] = df["Close"].pct_change() * 100
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1)) * 100
    return df


def add_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Rate of change and momentum indicators."""
    df["Momentum_10"] = df["Close"] / df["Close"].shift(10) - 1
    df["Momentum_20"] = df["Close"] / df["Close"].shift(20) - 1
    df["ROC"] = df["Close"].pct_change(periods=10) * 100
    return df


def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["Volume_Change"] = df["Volume"].pct_change() * 100
    df["Volume_MA20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_MA20"]
    return df


def add_stochastic(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    low_min = df["Low"].rolling(period).min()
    high_max = df["High"].rolling(period).max()
    df["Stoch_K"] = ((df["Close"] - low_min) / (high_max - low_min)) * 100
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()
    return df


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every indicator suite to the DataFrame."""
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_volatility(df)
    df = add_returns(df)
    df = add_momentum(df)
    df = add_volume_indicators(df)
    df = add_stochastic(df)
    return df


def get_feature_columns() -> list:
    """Feature columns used across all ML models."""
    return [
        "MA10", "MA50", "RSI", "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Upper", "BB_Middle", "BB_Lower", "BB_Width",
        "ATR", "Volatility", "Daily_Return", "Log_Return",
        "Momentum_10", "Momentum_20", "ROC",
        "Volume_Change", "Volume_Ratio",
        "Stoch_K", "Stoch_D",
    ]
