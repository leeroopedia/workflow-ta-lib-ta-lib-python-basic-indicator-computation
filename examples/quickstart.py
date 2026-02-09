#!/usr/bin/env python3
"""
Quickstart example: compute indicators in 10 lines of code.

This shows the simplest possible usage of TA-Lib to compute
basic technical indicators on numpy arrays.
"""

import numpy as np
import talib

# Generate some sample close prices
close = np.random.random(100)

# Compute indicators - each returns a numpy array of the same length
sma = talib.SMA(close, timeperiod=20)
rsi = talib.RSI(close, timeperiod=14)
upper, middle, lower = talib.BBANDS(close, timeperiod=20)
macd, signal, hist = talib.MACD(close)

# The first few values are NaN (lookback period)
print(f"SMA(20) - first valid value at index 19: {sma[19]:.4f}")
print(f"RSI(14) - first valid value at index 14: {rsi[14]:.4f}")
print(f"BBANDS - upper={upper[-1]:.4f}, middle={middle[-1]:.4f}, lower={lower[-1]:.4f}")
print(f"MACD - macd={macd[-1]:.4f}, signal={signal[-1]:.4f}, hist={hist[-1]:.4f}")
