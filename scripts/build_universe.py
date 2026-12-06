"""Snapshot today's S&P 500 constituents and cache their daily OHLC.

Run from the repo root:  python scripts/build_universe.py
Writes research/universe/sp500_<date>.csv (committed) and data/ohlc_sp500.parquet (ignored).
"""

import os
import sys
from datetime import date
from io import StringIO

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research.backtest import REPO_ROOT
from research.data import load_ohlc, wide

URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

def fetch_sp500() -> pd.DataFrame:
    html = requests.get(URL, headers={
        "User-Agent": "strategy-research/0.1"
    }, timeout=30).text
    sp = pd.read_html(StringIO(html), attrs={
        "id": "constituents"
    })[0]

    return pd.DataFrame({
        "ticker": sp["Symbol"].str.replace(".", "-", regex=False),
        "name": sp["Security"],
        "sector": sp["GICS Sector"],
        "date_added": pd.to_datetime(sp["Date added"], errors="coerce")
    })

if __name__ == "__main__":
    universe = fetch_sp500()
    out_dir = os.path.join(REPO_ROOT, "research", "universe")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"sp500_{date.today()}.csv")
    universe.to_csv(path, index=False)
    print(f"{len(universe)} tickers -> {path}")
    print(universe["sector"].value_counts().to_string())

    ohlc = load_ohlc(universe["ticker"].to_list(), name="sp500", refresh=True)
    print(ohlc.shape, ohlc["ticker"].nunique(), "tickers downloaded")

    coverage = wide(ohlc).notna().mean().sort_values()
    print("tickers with < 90% of days:", (coverage < 0.9).sum())
    print(coverage.head(15).to_string())