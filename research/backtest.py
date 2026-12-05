import os
import numpy as np
import pandas as pd
import vectorbt as vbt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(REPO_ROOT, "data", "prices.pkl")
WATCHLIST = os.path.join(REPO_ROOT, "..", "stock-data-etl", "files", "sp500_watchlist.csv")

vbt.settings.array_wrapper["freq"] = "1D"
vbt.settings.returns["year_freq"] = "252 days"

def load_close(refresh: bool = False) -> pd.DataFrame:
    """Wide close prices (dates x tickers) for the current watchlist.

    Reads the local cache; pulls from Databricks only when the cache is missing
    or refresh=True.
    """
    if refresh or not os.path.exists(CACHE):
        from scripts.compute_macd import load_prices
        prices = load_prices()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        prices.to_pickle(CACHE)
    else:
        prices = pd.read_pickle(CACHE)

    watchlist = pd.read_csv(WATCHLIST)["tickers"]
    close = prices.pivot(
        index="trade_date",
        columns="ticker",
        values="close"
    ).sort_index()

    return close[sorted(watchlist)]

def simulate(close, entries, exits, init_cash=100_000, position_size=10_000,
             fees=0.001, slippage=0.001):
    """One shared-cash account per parameter combination.

    Groups by every column level except ticker, so it works for any strategy's
    parameter names.
    """
    params = [name for name in entries.columns.names if name != "ticker"]

    return vbt.Portfolio.from_signals(
        close, entries, exits,
        init_cash=init_cash,
        size=position_size,
        size_type="value",
        allow_partial=False,
        group_by=params,
        cash_sharing=True,
        call_seq="auto",
        fees=fees,
        slippage=slippage
    )

def summarize(pf) -> pd.DataFrame:
    """Sharpe, return, drawdown, trades and exposure per account."""
    metrics = pd.DataFrame({
        "sharpe": pf.sharpe_ratio(),
        "total_return": pf.total_return(),
        "max_dd": pf.max_drawdown(),
        "trades": pf.trades.count(),
        "exposure": pf.gross_exposure().mean(),
        "avg_hold": pf.trades.duration.mean()
    })

    # An account that never trades has zero volatility, so Sharpe comes back inf.
    metrics["sharpe"] = metrics["sharpe"].replace([np.inf, -np.inf], np.nan)

    return metrics

def buy_hold(close, init_cash=100_000):
    """Equal-dollar buy & hold of every ticker, as one account."""
    return vbt.Portfolio.from_holding(close, init_cash=init_cash / close.shape[1],
                        group_by=True)