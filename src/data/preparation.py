"""
Prepare and validate price data for TA-Lib indicator computation.

TA-Lib requires float64 numpy arrays with no integer types. This module
handles conversion from numpy, pandas, and polars formats.
"""

import logging
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)


def prepare_price_array(data: "Union[np.ndarray, 'pandas.Series', 'polars.Series']") -> np.ndarray:
    """Convert price data to a float64 numpy array suitable for TA-Lib.

    TA-Lib functions require float64 numpy arrays. This function handles
    conversion from pandas Series, polars Series, or existing numpy arrays.

    Args:
        data: Price data as a numpy array, pandas Series, or polars Series.

    Returns:
        A float64 numpy array.

    Raises:
        TypeError: If the input type is not supported.
        ValueError: If the data is empty.
    """
    if hasattr(data, "to_numpy"):
        # pandas Series or polars Series
        arr = data.to_numpy()
    elif isinstance(data, (list, tuple)):
        arr = np.array(data)
    elif isinstance(data, np.ndarray):
        arr = data
    else:
        raise TypeError(
            f"Unsupported data type: {type(data).__name__}. "
            "Expected numpy array, pandas Series, polars Series, list, or tuple."
        )

    if arr.size == 0:
        raise ValueError("Price data array is empty.")

    return arr.astype(np.float64)


def validate_price_data(
    data: np.ndarray,
    name: str = "data",
    check_nan: bool = True,
    min_length: int = 1,
) -> None:
    """Validate a price data array before passing it to TA-Lib.

    Args:
        data: The price array to validate.
        name: Descriptive name for error messages.
        check_nan: If True, warn about NaN values in the input.
        min_length: Minimum required array length.

    Raises:
        ValueError: If validation fails.
    """
    if not isinstance(data, np.ndarray):
        raise ValueError(f"{name}: expected numpy array, got {type(data).__name__}")

    if data.ndim != 1:
        raise ValueError(f"{name}: expected 1-D array, got shape {data.shape}")

    if data.dtype != np.float64:
        raise ValueError(
            f"{name}: expected float64 dtype, got {data.dtype}. "
            "Use prepare_price_array() to convert."
        )

    if len(data) < min_length:
        raise ValueError(
            f"{name}: array length {len(data)} is less than minimum {min_length}"
        )

    if check_nan:
        nan_count = np.isnan(data).sum()
        if nan_count > 0:
            logger.warning(
                "%s: input contains %d NaN values which will propagate through "
                "indicator computation",
                name,
                nan_count,
            )
