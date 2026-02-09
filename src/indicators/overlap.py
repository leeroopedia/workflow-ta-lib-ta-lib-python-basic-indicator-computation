"""
Overlap Studies indicators: SMA, EMA, Bollinger Bands, and others.

These indicators overlay directly on a price chart and are typically used
to identify trend direction and support/resistance levels.
"""

import logging
from typing import Dict, Tuple

import numpy as np
import talib

logger = logging.getLogger(__name__)


def compute_sma(close: np.ndarray, timeperiod: int = 30) -> np.ndarray:
    """Compute Simple Moving Average.

    Args:
        close: Close price array (float64).
        timeperiod: Number of periods for the moving average.

    Returns:
        SMA values as a float64 array. The first (timeperiod - 1)
        elements are NaN (lookback period).

    Example:
        >>> import numpy as np
        >>> close = np.random.random(100)
        >>> sma = compute_sma(close, timeperiod=20)
        >>> sma.shape == close.shape
        True
    """
    logger.debug("Computing SMA with timeperiod=%d on %d bars", timeperiod, len(close))
    result = talib.SMA(close, timeperiod=timeperiod)
    lookback = timeperiod - 1
    logger.debug("SMA lookback period: %d NaN values", lookback)
    return result


def compute_ema(close: np.ndarray, timeperiod: int = 30) -> np.ndarray:
    """Compute Exponential Moving Average.

    Args:
        close: Close price array (float64).
        timeperiod: Number of periods for the moving average.

    Returns:
        EMA values as a float64 array.
    """
    logger.debug("Computing EMA with timeperiod=%d on %d bars", timeperiod, len(close))
    return talib.EMA(close, timeperiod=timeperiod)


def compute_bbands(
    close: np.ndarray,
    timeperiod: int = 5,
    nbdevup: float = 2.0,
    nbdevdn: float = 2.0,
    matype: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Bollinger Bands.

    Args:
        close: Close price array (float64).
        timeperiod: Number of periods for the middle band (moving average).
        nbdevup: Number of standard deviations for the upper band.
        nbdevdn: Number of standard deviations for the lower band.
        matype: Moving average type (0=SMA, 1=EMA, 2=WMA, etc.).

    Returns:
        Tuple of (upper_band, middle_band, lower_band), each a float64 array.
    """
    logger.debug(
        "Computing BBANDS: timeperiod=%d, nbdevup=%.1f, nbdevdn=%.1f, matype=%d",
        timeperiod, nbdevup, nbdevdn, matype,
    )
    upper, middle, lower = talib.BBANDS(
        close,
        timeperiod=timeperiod,
        nbdevup=nbdevup,
        nbdevdn=nbdevdn,
        matype=matype,
    )
    return upper, middle, lower


def compute_bbands_dict(
    close: np.ndarray,
    timeperiod: int = 5,
    nbdevup: float = 2.0,
    nbdevdn: float = 2.0,
    matype: int = 0,
) -> Dict[str, np.ndarray]:
    """Compute Bollinger Bands and return as a named dictionary.

    Args:
        close: Close price array (float64).
        timeperiod: Number of periods for the middle band.
        nbdevup: Standard deviations above for upper band.
        nbdevdn: Standard deviations below for lower band.
        matype: Moving average type.

    Returns:
        Dictionary with keys 'upper', 'middle', 'lower'.
    """
    upper, middle, lower = compute_bbands(
        close, timeperiod=timeperiod, nbdevup=nbdevup,
        nbdevdn=nbdevdn, matype=matype,
    )
    return {"upper": upper, "middle": middle, "lower": lower}
