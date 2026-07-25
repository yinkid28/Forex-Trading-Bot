"""
Compute technical indicators on candle DataFrames.

Uses pandas-ta, which adds indicator columns directly to the DataFrame.
All functions here take a DataFrame (with open/high/low/close columns)
and return the same DataFrame with new indicator columns added.
"""

import pandas as pd
import pandas_ta as ta


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add RSI (Relative Strength Index).

    RSI measures momentum on a 0-100 scale.
    - Above 70: overbought (price may have risen too fast)
    - Below 30: oversold (price may have fallen too fast)
    """
    df[f"rsi_{period}"] = ta.rsi(df["close"], length=period)
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Add MACD (Moving Average Convergence Divergence).

    Adds three columns:
    - macd: the MACD line (fast EMA minus slow EMA)
    - macd_signal: the signal line (EMA of the MACD line)
    - macd_hist: histogram (MACD minus signal) — positive = bullish momentum
    """
    macd = ta.macd(df["close"], fast=fast, slow=slow, signal=signal)
    df["macd"] = macd[f"MACD_{fast}_{slow}_{signal}"]
    df["macd_signal"] = macd[f"MACDs_{fast}_{slow}_{signal}"]
    df["macd_hist"] = macd[f"MACDh_{fast}_{slow}_{signal}"]
    return df


def add_sma(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    """Add Simple Moving Averages.

    SMA smooths price over N candles to reveal the trend.
    Default periods are 20 (short-term) and 50 (medium-term).
    When SMA_20 crosses above SMA_50, it's a bullish signal.
    """
    if periods is None:
        periods = [20, 50]
    for p in periods:
        df[f"sma_{p}"] = ta.sma(df["close"], length=p)
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add ATR (Average True Range).

    ATR measures volatility — how much price moves per candle on average.
    Used for sizing stop-losses: a stop tighter than ATR gets hit by noise.
    """
    df[f"atr_{period}"] = ta.atr(df["high"], df["low"], df["close"], length=period)
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all standard indicators with default settings."""
    df = add_rsi(df)
    df = add_macd(df)
    df = add_sma(df)
    df = add_atr(df)
    return df
