#!/usr/bin/env python3
"""
Multi-indicator analysis example.

Demonstrates computing several indicators and combining them into a
pandas DataFrame for analysis. Shows how to handle lookback periods
and align multiple indicator outputs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_sample_ohlcv
from src.utils import get_lookback_count


def main() -> None:
    # Generate 1 year of synthetic daily data
    data = generate_sample_ohlcv(num_bars=252, start_price=150.0, seed=123)

    # Build a DataFrame with date index
    dates = pd.bdate_range(start="2024-01-02", periods=252)
    df = pd.DataFrame(
        {
            "open": data["open"],
            "high": data["high"],
            "low": data["low"],
            "close": data["close"],
            "volume": data["volume"],
        },
        index=dates,
    )

    # --- Overlap Studies ---
    df["SMA_20"] = talib.SMA(df["close"], timeperiod=20)
    df["SMA_50"] = talib.SMA(df["close"], timeperiod=50)
    df["EMA_12"] = talib.EMA(df["close"], timeperiod=12)
    df["BB_upper"], df["BB_middle"], df["BB_lower"] = talib.BBANDS(
        df["close"], timeperiod=20
    )

    # --- Momentum Indicators ---
    df["RSI_14"] = talib.RSI(df["close"], timeperiod=14)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = talib.MACD(df["close"])

    # --- Volatility ---
    df["ATR_14"] = talib.ATR(df["high"], df["low"], df["close"], timeperiod=14)

    # --- Lookback Summary ---
    print("=== Lookback Periods ===")
    for col in ["SMA_20", "SMA_50", "RSI_14", "BB_upper", "MACD", "ATR_14"]:
        lb = get_lookback_count(df[col].to_numpy())
        print(f"  {col:15s}: {lb:3d} bars")

    # --- Analysis: Simple signal generation ---
    # Trim to where all indicators have valid values
    df_valid = df.dropna()
    print(f"\nValid rows after trimming lookback: {len(df_valid)} / {len(df)}")

    # Example signal: RSI overbought/oversold with trend confirmation
    overbought = df_valid["RSI_14"] > 70
    oversold = df_valid["RSI_14"] < 30
    uptrend = df_valid["SMA_20"] > df_valid["SMA_50"]

    print(f"\nSignals in valid range:")
    print(f"  Overbought (RSI > 70):  {overbought.sum()} days")
    print(f"  Oversold (RSI < 30):    {oversold.sum()} days")
    print(f"  Uptrend (SMA20 > SMA50): {uptrend.sum()} days")

    # Show last 5 rows
    print("\n=== Last 5 Trading Days ===")
    display_cols = [
        "close", "SMA_20", "SMA_50", "RSI_14",
        "BB_upper", "BB_lower", "MACD", "ATR_14",
    ]
    print(df[display_cols].tail().to_string(float_format="%.2f"))


if __name__ == "__main__":
    main()
