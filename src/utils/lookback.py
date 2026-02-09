"""
Handle lookback periods in indicator output.

Every TA-Lib indicator has an initial lookback period during which it cannot
produce meaningful output. Those positions are filled with NaN. This module
provides utilities for inspecting and handling lookback NaN values.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def get_lookback_count(result: np.ndarray) -> int:
    """Count the number of leading NaN values (lookback period) in an indicator result.

    Args:
        result: Output array from a TA-Lib indicator function.

    Returns:
        Number of leading NaN elements.
    """
    count = 0
    for val in result:
        if np.isnan(val):
            count += 1
        else:
            break
    return count


def strip_lookback(result: np.ndarray) -> np.ndarray:
    """Remove the leading NaN lookback period from an indicator result.

    Args:
        result: Output array from a TA-Lib indicator function.

    Returns:
        Array with leading NaN values removed. Length will be shorter
        than the input by the lookback count.
    """
    lookback = get_lookback_count(result)
    stripped = result[lookback:]
    logger.debug(
        "Stripped %d lookback NaN values, %d -> %d elements",
        lookback, len(result), len(stripped),
    )
    return stripped


def align_indicators(*arrays: np.ndarray) -> list:
    """Align multiple indicator results by trimming to the longest lookback.

    Finds the maximum lookback period across all arrays and trims each
    array to start from that point, so all outputs are aligned with no NaN.

    Args:
        *arrays: Variable number of indicator result arrays (same length).

    Returns:
        List of trimmed arrays, all starting from the same index.
    """
    max_lookback = max(get_lookback_count(arr) for arr in arrays)
    aligned = [arr[max_lookback:] for arr in arrays]
    logger.debug(
        "Aligned %d arrays at lookback=%d, resulting length=%d",
        len(arrays), max_lookback, len(aligned[0]) if aligned else 0,
    )
    return aligned
