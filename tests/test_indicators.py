"""Tests for indicator computation functions."""

import numpy as np
import pytest
import talib

from src.indicators.overlap import compute_sma, compute_ema, compute_bbands
from src.indicators.momentum import compute_rsi, compute_macd
from src.indicators.volatility import compute_atr
from src.indicators.batch import compute_indicators_batch
from src.utils.lookback import get_lookback_count, strip_lookback


@pytest.fixture
def sample_close():
    """Generate reproducible close price data."""
    rng = np.random.default_rng(42)
    return 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 100)))


@pytest.fixture
def sample_ohlcv():
    """Generate reproducible OHLCV data."""
    rng = np.random.default_rng(42)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 100)))
    high = close * (1 + rng.uniform(0.001, 0.02, 100))
    low = close * (1 - rng.uniform(0.001, 0.02, 100))
    open_prices = low + (high - low) * rng.uniform(0.2, 0.8, 100)
    volume = rng.integers(100_000, 10_000_000, 100).astype(np.float64)
    return {
        "open": open_prices,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


class TestSMA:
    def test_output_shape(self, sample_close):
        result = compute_sma(sample_close, timeperiod=20)
        assert result.shape == sample_close.shape

    def test_lookback(self, sample_close):
        result = compute_sma(sample_close, timeperiod=20)
        assert get_lookback_count(result) == 19

    def test_matches_talib_directly(self, sample_close):
        result = compute_sma(sample_close, timeperiod=30)
        expected = talib.SMA(sample_close, timeperiod=30)
        np.testing.assert_array_equal(result, expected)


class TestEMA:
    def test_output_shape(self, sample_close):
        result = compute_ema(sample_close, timeperiod=12)
        assert result.shape == sample_close.shape


class TestBBands:
    def test_returns_three_arrays(self, sample_close):
        upper, middle, lower = compute_bbands(sample_close, timeperiod=20)
        assert upper.shape == sample_close.shape
        assert middle.shape == sample_close.shape
        assert lower.shape == sample_close.shape

    def test_band_ordering(self, sample_close):
        upper, middle, lower = compute_bbands(sample_close, timeperiod=20)
        # After lookback, upper >= middle >= lower
        valid = ~np.isnan(upper)
        assert np.all(upper[valid] >= middle[valid])
        assert np.all(middle[valid] >= lower[valid])


class TestRSI:
    def test_range(self, sample_close):
        result = compute_rsi(sample_close, timeperiod=14)
        valid = ~np.isnan(result)
        assert np.all(result[valid] >= 0)
        assert np.all(result[valid] <= 100)


class TestMACD:
    def test_returns_three_arrays(self, sample_close):
        macd, signal, hist = compute_macd(sample_close)
        assert macd.shape == sample_close.shape
        assert signal.shape == sample_close.shape
        assert hist.shape == sample_close.shape


class TestATR:
    def test_output_shape(self, sample_ohlcv):
        result = compute_atr(
            sample_ohlcv["high"],
            sample_ohlcv["low"],
            sample_ohlcv["close"],
            timeperiod=14,
        )
        assert result.shape == sample_ohlcv["close"].shape

    def test_positive_values(self, sample_ohlcv):
        result = compute_atr(
            sample_ohlcv["high"],
            sample_ohlcv["low"],
            sample_ohlcv["close"],
        )
        valid = ~np.isnan(result)
        assert np.all(result[valid] > 0)


class TestBatchComputation:
    def test_default_indicators(self, sample_ohlcv):
        results = compute_indicators_batch(sample_ohlcv)
        assert len(results) > 0
        for key, arr in results.items():
            assert isinstance(arr, np.ndarray), f"{key} is not an array"
            assert len(arr) == len(sample_ohlcv["close"]), f"{key} length mismatch"

    def test_custom_indicators(self, sample_ohlcv):
        custom = [
            {"name": "MySMA", "function": "sma", "params": {"timeperiod": 10}},
        ]
        results = compute_indicators_batch(sample_ohlcv, indicators=custom)
        assert "MySMA" in results

    def test_invalid_function_raises(self, sample_ohlcv):
        bad = [{"name": "X", "function": "nonexistent", "params": {}}]
        with pytest.raises(ValueError, match="Unsupported indicator"):
            compute_indicators_batch(sample_ohlcv, indicators=bad)


class TestLookback:
    def test_get_lookback_count(self):
        arr = np.array([np.nan, np.nan, np.nan, 1.0, 2.0])
        assert get_lookback_count(arr) == 3

    def test_strip_lookback(self):
        arr = np.array([np.nan, np.nan, 1.0, 2.0, 3.0])
        stripped = strip_lookback(arr)
        np.testing.assert_array_equal(stripped, [1.0, 2.0, 3.0])

    def test_no_lookback(self):
        arr = np.array([1.0, 2.0, 3.0])
        assert get_lookback_count(arr) == 0
        np.testing.assert_array_equal(strip_lookback(arr), arr)
