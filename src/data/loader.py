"""
Load price data from various sources.

Supports CSV files and synthetic data generation for testing.
"""

import logging
from pathlib import Path
from typing import Dict, Union

import numpy as np

logger = logging.getLogger(__name__)


def load_csv(
    filepath: str,
    date_column: str = "Date",
    ohlcv_columns: Union[Dict[str, str], None] = None,
) -> Dict[str, np.ndarray]:
    """Load OHLCV price data from a CSV file.

    Args:
        filepath: Path to the CSV file.
        date_column: Name of the date/timestamp column.
        ohlcv_columns: Mapping of canonical names to CSV column names.
            Defaults to {"open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume"}.

    Returns:
        Dictionary with keys 'open', 'high', 'low', 'close', 'volume'
        as float64 numpy arrays, plus 'dates' as a string array.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    import pandas as pd

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    if ohlcv_columns is None:
        ohlcv_columns = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }

    df = pd.read_csv(filepath, parse_dates=[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)

    missing = [col for col in ohlcv_columns.values() if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    result = {}
    for key, col in ohlcv_columns.items():
        result[key] = df[col].to_numpy(dtype=np.float64)
    result["dates"] = df[date_column].astype(str).to_numpy()

    logger.info("Loaded %d rows from %s", len(result["close"]), filepath)
    return result


def generate_sample_ohlcv(
    num_bars: int = 252,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate synthetic OHLCV data for testing and demonstration.

    Uses a geometric random walk to produce realistic-looking price data.

    Args:
        num_bars: Number of price bars to generate.
        start_price: Starting price for the series.
        volatility: Daily volatility (standard deviation of returns).
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with keys 'open', 'high', 'low', 'close', 'volume'
        as float64 numpy arrays.
    """
    rng = np.random.default_rng(seed)

    # Generate close prices via geometric random walk
    returns = rng.normal(0, volatility, num_bars)
    close = start_price * np.exp(np.cumsum(returns))

    # Derive OHLV from close
    intraday_range = close * volatility * rng.uniform(0.5, 1.5, num_bars)
    high = close + intraday_range * rng.uniform(0.3, 0.7, num_bars)
    low = close - intraday_range * rng.uniform(0.3, 0.7, num_bars)
    open_prices = low + (high - low) * rng.uniform(0.2, 0.8, num_bars)
    volume = rng.integers(100_000, 10_000_000, num_bars).astype(np.float64)

    logger.info("Generated %d bars of synthetic OHLCV data", num_bars)
    return {
        "open": open_prices,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }
