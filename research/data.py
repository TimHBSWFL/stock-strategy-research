"""Research price cache: daily OHLC straight from yfinance.

Separate from the production pipeline (stock-data-etl -> Databricks -> dbt), so
research can use any ticker list without touching the daily jobs or dbt tests.
One download of everything also gives a single, consistent price adjustment.
"""
import os
import pandas as pd
from research.backtest import REPO_ROOT

DATA_DIR = os.path.join(REPO_ROOT, "data")

def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """yfinance's wide (Price, Ticker) columns -> long rows, one per ticker-day."""
    long = raw.stack(level="Ticker").dropna(subset=["Close"]).reset_index()
    long.columns = [c.lower() for c in long.columns]
    return long.rename(columns={"date": "trade_date"})[
        ["ticker", "trade_date", "open", "high", "low", "close", "volume"]
    ]

def load_ohlc(tickers, name, start="2019-01-01", end=None, refresh=False) -> pd.DataFrame:
    """Daily adjusted OHLC for tickers, cached as data/ohlc_<name>.parquet."""
    path = os.path.join(DATA_DIR, f"ohlc_{name}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)

    import yfinance as yf
    raw = yf.download(
        sorted(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    ohlc = tidy(raw)

    missing = sorted(set(tickers) - set(ohlc["ticker"]))
    if missing:
        print(f"No data for {len(missing)} tickers: {missing}")

    rows = ohlc.groupby("ticker").size()
    thin = rows[rows < 20].index.tolist()
    if thin:
        print(f"Only a few rows for {len(thin)} tickers (partial download?): {thin}")

    os.makedirs(DATA_DIR, exist_ok=True)
    ohlc.to_parquet(path, index=False)

    return ohlc

def wide(ohlc: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """Dates x tickers table of one field (close, high, low, ...)."""
    return ohlc.pivot(index="trade_date", columns="ticker", values=field).sort_index()
