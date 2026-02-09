"""
Volatility indicators: ATR, NATR, True Range.

Volatility indicators measure the degree of price movement and help
assess risk and set position sizes or stop-loss levels.
"""

import logging

import numpy as np
import talib

logger = logging.getLogger(__name__)


def compute_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timeperiod: int = 14,
) -> np.ndarray:
    """Compute Average True Range.

    ATR measures market volatility by decomposing the entire range of
    a price bar. Higher ATR values indicate higher volatility.

    Args:
        high: High price array (float64).
        low: Low price array (float64).
        close: Close price array (float64).
        timeperiod: Number of periods for the ATR calculation.

    Returns:
        ATR values as a float64 array. Leading NaN values cover the
        lookback period.
    """
    logger.debug("Computing ATR with timeperiod=%d on %d bars", timeperiod, len(close))
    return talib.ATR(high, low, close, timeperiod=timeperiod)


def compute_natr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timeperiod: int = 14,
) -> np.ndarray:
    """Compute Normalized Average True Range.

    NATR is ATR expressed as a percentage of the close price, making it
    comparable across instruments with different price levels.

    Args:
        high: High price array (float64).
        low: Low price array (float64).
        close: Close price array (float64).
        timeperiod: Number of periods for the NATR calculation.

    Returns:
        NATR values as a float64 array (percentage).
    """
    logger.debug("Computing NATR with timeperiod=%d on %d bars", timeperiod, len(close))
    return talib.NATR(high, low, close, timeperiod=timeperiod)
