#!/usr/bin/env python3
"""
Compute technical analysis indicators on price data.

This is the main entry point for the Basic Indicator Computation workflow.
It loads price data, computes a configurable set of indicators, and outputs
the results as a CSV file or prints a summary to the console.

Usage:
    python scripts/compute_indicators.py --config config/default.yaml
    python scripts/compute_indicators.py --csv data/prices.csv --output results.csv
    python scripts/compute_indicators.py --demo
    python scripts/compute_indicators.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_sample_ohlcv, prepare_price_array, validate_price_data
from src.indicators import (
    compute_sma,
    compute_ema,
    compute_bbands,
    compute_rsi,
    compute_macd,
    compute_atr,
    compute_indicators_batch,
)
from src.utils import get_lookback_count, results_to_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    import yaml

    with open(config_path) as f:
        return yaml.safe_load(f)


def run_demo() -> None:
    """Run a demonstration with synthetic data showing all indicator types."""
    logger.info("Running demo with synthetic OHLCV data...")

    # Step 1: Prepare Price Data
    data = generate_sample_ohlcv(num_bars=252, start_price=100.0, seed=42)
    close = data["close"]
    validate_price_data(close, name="close")

    logger.info("Generated %d bars of price data", len(close))
    logger.info("Close price range: %.2f - %.2f", np.nanmin(close), np.nanmax(close))

    # Step 2: Select and Call Indicator Functions
    sma_20 = compute_sma(close, timeperiod=20)
    sma_50 = compute_sma(close, timeperiod=50)
    ema_12 = compute_ema(close, timeperiod=12)
    rsi = compute_rsi(close, timeperiod=14)
    upper, middle, lower = compute_bbands(close, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
    macd_line, signal_line, histogram = compute_macd(close)
    atr = compute_atr(data["high"], data["low"], close, timeperiod=14)

    # Step 3: Handle Lookback Period in Output
    logger.info("--- Lookback Periods ---")
    logger.info("SMA(20) lookback: %d bars", get_lookback_count(sma_20))
    logger.info("SMA(50) lookback: %d bars", get_lookback_count(sma_50))
    logger.info("RSI(14) lookback: %d bars", get_lookback_count(rsi))
    logger.info("BBANDS(20) lookback: %d bars", get_lookback_count(upper))
    logger.info("MACD lookback: %d bars", get_lookback_count(macd_line))
    logger.info("ATR(14) lookback: %d bars", get_lookback_count(atr))

    # Step 4: Integrate Results
    results = {
        "close": close,
        "SMA_20": sma_20,
        "SMA_50": sma_50,
        "EMA_12": ema_12,
        "RSI_14": rsi,
        "BBANDS_upper": upper,
        "BBANDS_middle": middle,
        "BBANDS_lower": lower,
        "MACD": macd_line,
        "MACD_signal": signal_line,
        "MACD_histogram": histogram,
        "ATR_14": atr,
    }

    df = results_to_dataframe(results)
    logger.info("--- Results Summary ---")
    print(df.describe().to_string())
    print()
    print("Last 5 rows:")
    print(df.tail().to_string())


def run_from_csv(csv_path: str, output_path: str, config: dict) -> None:
    """Run indicator computation on CSV price data."""
    from src.data import load_csv

    logger.info("Loading price data from %s", csv_path)
    data = load_csv(csv_path)

    for key in ["open", "high", "low", "close"]:
        validate_price_data(data[key], name=key)

    indicators_config = config.get("indicators", None)
    results = compute_indicators_batch(data, indicators=indicators_config)

    # Add original price data
    results["close"] = data["close"]

    df = results_to_dataframe(results, dates=data.get("dates"))

    if output_path:
        df.to_csv(output_path)
        logger.info("Results saved to %s", output_path)
    else:
        print(df.tail(20).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with synthetic data (no external data needed)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        help="Path to CSV file with OHLCV price data",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="",
        help="Path to write output CSV (default: print to console)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug-level logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.demo:
        run_demo()
    elif args.csv:
        config = {}
        config_path = Path(args.config)
        if config_path.exists():
            config = load_config(str(config_path))
        run_from_csv(args.csv, args.output, config)
    else:
        # Default to demo if no arguments provided
        logger.info("No input specified, running demo. Use --help for options.")
        run_demo()


if __name__ == "__main__":
    main()
