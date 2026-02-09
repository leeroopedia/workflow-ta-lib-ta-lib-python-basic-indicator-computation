"""Tests for data preparation and validation."""

import numpy as np
import pytest

from src.data.preparation import prepare_price_array, validate_price_data
from src.data.loader import generate_sample_ohlcv


class TestPrepareArray:
    def test_numpy_passthrough(self):
        arr = np.array([1.0, 2.0, 3.0])
        result = prepare_price_array(arr)
        assert result.dtype == np.float64

    def test_list_conversion(self):
        result = prepare_price_array([1, 2, 3])
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            prepare_price_array(np.array([]))

    def test_bad_type_raises(self):
        with pytest.raises(TypeError, match="Unsupported"):
            prepare_price_array("not an array")


class TestValidation:
    def test_valid_array(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        validate_price_data(arr)  # Should not raise

    def test_wrong_dtype(self):
        arr = np.array([1, 2, 3], dtype=np.int32)
        with pytest.raises(ValueError, match="float64"):
            validate_price_data(arr)

    def test_wrong_ndim(self):
        arr = np.array([[1.0, 2.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="1-D"):
            validate_price_data(arr)

    def test_too_short(self):
        arr = np.array([1.0], dtype=np.float64)
        with pytest.raises(ValueError, match="less than minimum"):
            validate_price_data(arr, min_length=5)


class TestSampleGenerator:
    def test_generates_correct_length(self):
        data = generate_sample_ohlcv(num_bars=50)
        for key in ["open", "high", "low", "close", "volume"]:
            assert key in data
            assert len(data[key]) == 50

    def test_reproducible(self):
        d1 = generate_sample_ohlcv(num_bars=50, seed=99)
        d2 = generate_sample_ohlcv(num_bars=50, seed=99)
        np.testing.assert_array_equal(d1["close"], d2["close"])

    def test_high_above_low(self):
        data = generate_sample_ohlcv(num_bars=100)
        assert np.all(data["high"] > data["low"])
