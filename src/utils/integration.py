"""
Integrate indicator results into pandas/polars DataFrames.

TA-Lib natively supports pandas and polars Series as input (preserving
index and type). This module provides additional utilities for combining
multiple indicator outputs into a single DataFrame.
"""

import logging
from typing import Dict, Union

import numpy as np

logger = logging.getLogger(__name__)


def results_to_dataframe(
    results: Dict[str, np.ndarray],
    dates: Union[np.ndarray, None] = None,
    backend: str = "pandas",
) -> "Union[pandas.DataFrame, polars.DataFrame]":
    """Convert a dictionary of indicator results to a DataFrame.

    Args:
        results: Dictionary mapping indicator names to numpy arrays.
        dates: Optional date array for the DataFrame index (pandas)
            or as a column (polars).
        backend: 'pandas' or 'polars'.

    Returns:
        DataFrame with one column per indicator.

    Raises:
        ValueError: If backend is not 'pandas' or 'polars'.
        ImportError: If the requested backend is not installed.
    """
    if backend == "pandas":
        import pandas as pd

        df = pd.DataFrame(results)
        if dates is not None:
            df.index = pd.to_datetime(dates)
            df.index.name = "date"
        logger.info("Created pandas DataFrame with %d rows, %d columns", len(df), len(df.columns))
        return df

    elif backend == "polars":
        import polars as pl

        data = dict(results)
        if dates is not None:
            data["date"] = dates
        df = pl.DataFrame(data)
        logger.info("Created polars DataFrame with %d rows, %d columns", df.height, df.width)
        return df

    else:
        raise ValueError(f"Unsupported backend: '{backend}'. Use 'pandas' or 'polars'.")
