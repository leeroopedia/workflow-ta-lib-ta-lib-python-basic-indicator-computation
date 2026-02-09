"""Utility functions for lookback handling and result integration."""

from .lookback import get_lookback_count, strip_lookback
from .integration import results_to_dataframe

__all__ = [
    "get_lookback_count",
    "strip_lookback",
    "results_to_dataframe",
]
