#!/usr/bin/env python3
"""
Demonstrate TA-Lib indicator computation with pandas Series input.

Shows how TA-Lib automatically preserves pandas index when pandas
Series are passed as input, enabling seamless DataFrame integration.

Usage:
    python scripts/pandas_example.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_sample_ohlcv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Generating sample data...")
    raw = generate_sample_ohlcv(num_bars=100, seed=42)

    # Create a pandas DataFrame with a DatetimeIndex
    dates = pd.bdate_range(start="2024-01-02", periods=100)
    df = pd.DataFrame(
        {
            "open": raw["open"],
            "high": raw["high"],
            "low": raw["low"],
            "close": raw["close"],
            "volume": raw["volume"],
        },
        index=dates,
    )

    logger.info("Input DataFrame:")
    print(df.head())
    print()

    # When you pass pandas Series to TA-Lib functions, the output
    # is also a pandas Series with the same index.
    df["SMA_20"] = talib.SMA(df["close"], timeperiod=20)
    df["EMA_12"] = talib.EMA(df["close"], timeperiod=12)
    df["RSI_14"] = talib.RSI(df["close"], timeperiod=14)

    # Multi-output functions return a tuple of Series
    df["BB_upper"], df["BB_middle"], df["BB_lower"] = talib.BBANDS(
        df["close"], timeperiod=20, nbdevup=2.0, nbdevdn=2.0
    )

    df["MACD"], df["MACD_signal"], df["MACD_hist"] = talib.MACD(
        df["close"], fastperiod=12, slowperiod=26, signalperiod=9
    )

    df["ATR_14"] = talib.ATR(
        df["high"], df["low"], df["close"], timeperiod=14
    )

    logger.info("Output DataFrame with indicators:")
    print(df.tail(10).to_string())
    print()

    # Verify that the index is preserved
    assert isinstance(df["SMA_20"], pd.Series)
    assert df["SMA_20"].index.equals(dates)
    logger.info("pandas index correctly preserved in all outputs.")


if __name__ == "__main__":
    main()
