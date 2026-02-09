"""
Batch computation of multiple indicators at once.

Computes a standard set of technical indicators on OHLCV data and
returns them as a consolidated dictionary or DataFrame.
"""

import logging
from typing import Any, Dict, List, Union

import numpy as np

from .overlap import compute_sma, compute_ema, compute_bbands
from .momentum import compute_rsi, compute_macd
from .volatility import compute_atr

logger = logging.getLogger(__name__)

# Default indicator configuration
DEFAULT_INDICATORS = [
    {"name": "SMA_20", "function": "sma", "params": {"timeperiod": 20}},
    {"name": "SMA_50", "function": "sma", "params": {"timeperiod": 50}},
    {"name": "EMA_12", "function": "ema", "params": {"timeperiod": 12}},
    {"name": "EMA_26", "function": "ema", "params": {"timeperiod": 26}},
    {"name": "RSI_14", "function": "rsi", "params": {"timeperiod": 14}},
    {"name": "BBANDS", "function": "bbands", "params": {"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0}},
    {"name": "MACD", "function": "macd", "params": {"fastperiod": 12, "slowperiod": 26, "signalperiod": 9}},
    {"name": "ATR_14", "function": "atr", "params": {"timeperiod": 14}},
]

_INDICATOR_DISPATCH = {
    "sma": lambda data, params: {"value": compute_sma(data["close"], **params)},
    "ema": lambda data, params: {"value": compute_ema(data["close"], **params)},
    "rsi": lambda data, params: {"value": compute_rsi(data["close"], **params)},
    "bbands": lambda data, params: dict(
        zip(
            ["upper", "middle", "lower"],
            compute_bbands(data["close"], **params),
        )
    ),
    "macd": lambda data, params: dict(
        zip(
            ["macd", "signal", "histogram"],
            compute_macd(data["close"], **params),
        )
    ),
    "atr": lambda data, params: {
        "value": compute_atr(data["high"], data["low"], data["close"], **params)
    },
}


def compute_indicators_batch(
    data: Dict[str, np.ndarray],
    indicators: Union[List[Dict[str, Any]], None] = None,
) -> Dict[str, np.ndarray]:
    """Compute multiple technical indicators in a single call.

    Args:
        data: Dictionary with keys 'open', 'high', 'low', 'close', 'volume',
            each a float64 numpy array.
        indicators: List of indicator specifications. Each is a dict with:
            - name: Output key name
            - function: Indicator type ('sma', 'ema', 'rsi', 'bbands', 'macd', 'atr')
            - params: Dict of indicator-specific parameters
            If None, uses DEFAULT_INDICATORS.

    Returns:
        Dictionary mapping indicator names to result arrays. Multi-output
        indicators (BBANDS, MACD) use suffixed keys like 'BBANDS_upper'.

    Raises:
        ValueError: If an unsupported indicator function is specified.
    """
    if indicators is None:
        indicators = DEFAULT_INDICATORS

    results: Dict[str, np.ndarray] = {}

    for spec in indicators:
        name = spec["name"]
        func_key = spec["function"]
        params = spec.get("params", {})

        if func_key not in _INDICATOR_DISPATCH:
            raise ValueError(
                f"Unsupported indicator function: '{func_key}'. "
                f"Supported: {list(_INDICATOR_DISPATCH.keys())}"
            )

        logger.info("Computing %s (%s) with params %s", name, func_key, params)
        outputs = _INDICATOR_DISPATCH[func_key](data, params)

        if len(outputs) == 1 and "value" in outputs:
            results[name] = outputs["value"]
        else:
            for suffix, arr in outputs.items():
                results[f"{name}_{suffix}"] = arr

    logger.info("Batch computation complete: %d output arrays", len(results))
    return results
