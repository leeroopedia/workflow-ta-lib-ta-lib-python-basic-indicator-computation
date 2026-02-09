# TA-Lib Basic Indicator Computation

> Compute technical analysis indicators (SMA, EMA, Bollinger Bands, RSI, MACD, ATR) on financial time series data using the TA-Lib Function API.

## Overview

### What is this?

A structured workflow for computing standard technical analysis indicators on stock or financial price data. It wraps [TA-Lib](https://ta-lib.org/) — the widely used C library with 150+ indicators — in a clean Python project layout with data loading, indicator computation, lookback handling, and result integration organized into separate modules.

### Why use this?

Computing technical indicators correctly requires handling several concerns: ensuring the right data types (float64 arrays), understanding lookback periods that produce leading NaN values, aligning multiple indicators with different lookback lengths, and preserving pandas/polars index information. This workflow handles all of those concerns so you can focus on the analysis.

### When to use this?

Use this when you have historical OHLCV (open, high, low, close, volume) price data and need to compute technical indicators for:

- **Trading strategy development** — generate signals from indicator crossovers, overbought/oversold levels, or volatility measures
- **Backtesting** — add indicator columns to a DataFrame of historical prices
- **Market analysis** — screen stocks or assets using technical criteria
- **Data pipelines** — compute indicator features for machine learning models

**Example use cases:**
- Compute SMA(20), SMA(50), RSI(14), and MACD on daily close prices and export to CSV
- Add Bollinger Bands and ATR columns to a pandas DataFrame for charting
- Batch-compute a configurable set of indicators across multiple instruments

---

## Quick Start

### Prerequisites

- Python 3.9+
- TA-Lib C library installed ([installation guide](https://github.com/TA-Lib/ta-lib-python#dependencies))
- numpy, pandas

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ta-lib-ta-lib-python-basic-indicator-computation.git
cd workflow-ta-lib-ta-lib-python-basic-indicator-computation
pip install -r requirements.txt
```

**Note:** The TA-Lib Python package requires the TA-Lib C library to be installed first. On Ubuntu/Debian:

```bash
sudo apt-get install -y ta-lib
pip install TA-Lib
```

On macOS with Homebrew:

```bash
brew install ta-lib
pip install TA-Lib
```

### Basic Usage

```bash
# Run the demo with synthetic data (no external files needed)
python scripts/compute_indicators.py --demo

# Run with your own CSV data
python scripts/compute_indicators.py --csv data/prices.csv --output results.csv

# See all options
python scripts/compute_indicators.py --help
```

Minimal code example:

```python
import numpy as np
import talib

close = np.random.random(100)

sma = talib.SMA(close, timeperiod=20)
rsi = talib.RSI(close, timeperiod=14)
upper, middle, lower = talib.BBANDS(close, timeperiod=20)
macd, signal, hist = talib.MACD(close)
```

---

## Project Structure

```
workflow-ta-lib-ta-lib-python-basic-indicator-computation/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── config/
│   └── default.yaml              # Indicator parameters and data settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # CSV loading and synthetic data generation
│   │   └── preparation.py        # Array conversion and validation
│   ├── indicators/
│   │   ├── __init__.py
│   │   ├── overlap.py            # SMA, EMA, Bollinger Bands
│   │   ├── momentum.py           # RSI, MACD
│   │   ├── volatility.py         # ATR, NATR
│   │   └── batch.py              # Compute multiple indicators at once
│   └── utils/
│       ├── __init__.py
│       ├── lookback.py           # NaN lookback period handling
│       └── integration.py        # DataFrame construction from results
├── scripts/
│   ├── compute_indicators.py     # Main entry point
│   └── pandas_example.py         # Pandas Series integration demo
├── examples/
│   ├── quickstart.py             # Minimal 10-line example
│   └── multi_indicator_analysis.py  # Full analysis with signal generation
└── tests/
    ├── __init__.py
    ├── test_indicators.py        # Indicator computation tests
    └── test_data.py              # Data loading and validation tests
```

**Why this structure?** Technical analysis workflows involve distinct concerns: loading/preparing data, computing indicators (grouped by category), handling lookback artifacts, and integrating results. The `src/indicators/` directory mirrors TA-Lib's own function group categories (Overlap Studies, Momentum, Volatility), making it natural to find and extend indicator code.

---

## Configuration

The `config/default.yaml` file controls which indicators are computed and with what parameters.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `timeperiod` | Lookback window for most indicators | Varies by indicator |
| `nbdevup` / `nbdevdn` | Standard deviations for Bollinger Bands | `2.0` |
| `matype` | Moving average type (0=SMA, 1=EMA, 2=WMA, ...) | `0` |
| `fastperiod` / `slowperiod` | MACD EMA periods | `12` / `26` |
| `signalperiod` | MACD signal line EMA period | `9` |

### Customizing Indicators

Edit `config/default.yaml` to add or modify indicators:

```yaml
indicators:
  - name: SMA_10
    function: sma
    params:
      timeperiod: 10

  - name: RSI_7
    function: rsi
    params:
      timeperiod: 7
```

---

## Detailed Usage

### Workflow Steps

This workflow follows four steps, matching the TA-Lib Function API pattern:

#### Step 1: Prepare Price Data

Load or generate OHLCV data as float64 numpy arrays. The `src/data/` module handles CSV loading, type conversion, and validation:

```python
from src.data import generate_sample_ohlcv, prepare_price_array, validate_price_data

data = generate_sample_ohlcv(num_bars=252)
close = prepare_price_array(data["close"])
validate_price_data(close, name="close")
```

#### Step 2: Call Indicator Functions

Use the indicator functions from `src/indicators/` or call TA-Lib directly:

```python
from src.indicators import compute_sma, compute_rsi, compute_bbands, compute_macd, compute_atr

sma = compute_sma(close, timeperiod=20)
rsi = compute_rsi(close, timeperiod=14)
upper, middle, lower = compute_bbands(close, timeperiod=20)
macd, signal, hist = compute_macd(close)
atr = compute_atr(data["high"], data["low"], close, timeperiod=14)
```

Or compute a batch of indicators from config:

```python
from src.indicators import compute_indicators_batch

results = compute_indicators_batch(data)  # Uses config/default.yaml definitions
```

#### Step 3: Handle Lookback Periods

Each indicator produces leading NaN values during its lookback period:

```python
from src.utils import get_lookback_count, strip_lookback

lookback = get_lookback_count(sma)   # e.g., 19 for SMA(20)
clean_sma = strip_lookback(sma)       # Remove leading NaNs
```

#### Step 4: Integrate Results

Combine results into a pandas or polars DataFrame:

```python
from src.utils import results_to_dataframe

df = results_to_dataframe({"SMA_20": sma, "RSI_14": rsi}, dates=data.get("dates"))
```

### Using pandas Series Directly

TA-Lib natively supports pandas Series — index is preserved automatically:

```python
import pandas as pd
import talib

df = pd.DataFrame({"close": close_data}, index=date_index)
df["SMA_20"] = talib.SMA(df["close"], timeperiod=20)  # Returns pd.Series with same index
```

See `scripts/pandas_example.py` for a full example.

---

## Development

### Running Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

### Adding New Indicators

1. Add the computation function to the appropriate file in `src/indicators/` (overlap, momentum, or volatility)
2. Register it in `src/indicators/batch.py` `_INDICATOR_DISPATCH` for batch support
3. Add tests in `tests/test_indicators.py`

---

## References

- [TA-Lib Python](https://github.com/TA-Lib/ta-lib-python) — Python wrapper for TA-Lib
- [TA-Lib](https://ta-lib.org/) — TA-Lib C library documentation
- [Function API docs](https://github.com/TA-Lib/ta-lib-python/blob/master/docs/func.md) — TA-Lib Python function API reference

---

## License

MIT
