"""
Momentum indicators: RSI, MACD, and others.

Momentum indicators measure the rate of price change and help identify
overbought/oversold conditions and potential trend reversals.
"""

import logging
from typing import Dict, Tuple

import numpy as np
import talib

logger = logging.getLogger(__name__)


def compute_rsi(close: np.ndarray, timeperiod: int = 14) -> np.ndarray:
    """Compute Relative Strength Index.

    RSI oscillates between 0 and 100. Traditionally, values above 70
    indicate overbought conditions and below 30 indicate oversold.

    Args:
        close: Close price array (float64).
        timeperiod: Number of periods for RSI calculation.

    Returns:
        RSI values as a float64 array. Leading NaN values cover the
        lookback period.
    """
    logger.debug("Computing RSI with timeperiod=%d on %d bars", timeperiod, len(close))
    return talib.RSI(close, timeperiod=timeperiod)


def compute_macd(
    close: np.ndarray,
    fastperiod: int = 12,
    slowperiod: int = 26,
    signalperiod: int = 9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Moving Average Convergence/Divergence.

    Args:
        close: Close price array (float64).
        fastperiod: Period for the fast EMA.
        slowperiod: Period for the slow EMA.
        signalperiod: Period for the signal line EMA.

    Returns:
        Tuple of (macd_line, signal_line, histogram), each a float64 array.
    """
    logger.debug(
        "Computing MACD: fast=%d, slow=%d, signal=%d",
        fastperiod, slowperiod, signalperiod,
    )
    macd, signal, hist = talib.MACD(
        close,
        fastperiod=fastperiod,
        slowperiod=slowperiod,
        signalperiod=signalperiod,
    )
    return macd, signal, hist


def compute_macd_dict(
    close: np.ndarray,
    fastperiod: int = 12,
    slowperiod: int = 26,
    signalperiod: int = 9,
) -> Dict[str, np.ndarray]:
    """Compute MACD and return as a named dictionary.

    Args:
        close: Close price array (float64).
        fastperiod: Period for the fast EMA.
        slowperiod: Period for the slow EMA.
        signalperiod: Period for the signal line EMA.

    Returns:
        Dictionary with keys 'macd', 'signal', 'histogram'.
    """
    macd, signal, hist = compute_macd(
        close, fastperiod=fastperiod, slowperiod=slowperiod,
        signalperiod=signalperiod,
    )
    return {"macd": macd, "signal": signal, "histogram": hist}
