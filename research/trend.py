"""Volatility-targeted trend following for futures and crypto.

Returns-based backtest in pandas: positions can be short and leveraged, and
are resized daily, which vectorbt's cash account doesn't handle well.
"""

import numpy as np
import pandas as pd

def clean_returns(close, k=8, vol_window=60):
    """Daily returns with bad ticks and large roll gaps set to NaN.

    Drops non-positive prices (CL=F on 2020-04-20), then any return larger
    than k times the market's recent daily volatility (past data only).
    """

    r = close.where(close > 0).pct_change(fill_method=None)
    vol = r.rolling(vol_window, min_periods=20).std().shift(1)
    return r.mask(r.abs() > k * vol)

def price_index(returns):
    """Cumulative price index from cleaned returns, NaN before a market starts."""
    started = returns.notna().cummax()
    return (1 + returns.fillna(0)).cumprod().where(started)

def tsmom_signal(px, lookback):
    """Time-series momentum: +1 if up over the lookback, -1 if downn."""
    return np.sign(px / px.shift(lookback) - 1)

def ma_signal(px, fast, slow):
    """+1 if the fast moving average is above the slow one, -1 if below."""
    return np.sign(px.rolling(fast).mean() - px.rolling(slow).mean())

def vol_weights(signal, returns, target_vol=0.40, span=60, days_per_year=252):
    """Position per market: signal x target_vol / recent annual vol,
    divided by the number of markets trading that day."""

    vol = returns.ewm(span=span, min_periods=span).std() * np.sqrt(days_per_year)
    w = signal * target_vol / vol
    n_live = w.notna().sum(axis=1).replace(0, np.nan)
    return w.div(n_live, axis=0).fillna(0)

def portfolio_returns(weights, returns, cost=0.0, cost_vol=0.0, span=60):
    """Yesterday's weights times today's returns, minus trading costs.

    cost: fixed cost per unit traded (0.001 = 0.1% per side).
    cost_vol: cost as a multiple of each market's daily volatility
              (0.02 -> ES ~0.02%, 2-year Treasury ~0.002% per side).
    """
    gross = (weights.shift(1) * returns.fillna(0)).sum(axis=1)
    traded = weights.diff().abs()
    daily_vol = returns.ewm(span=span, min_periods=span).std()

    return gross - (traded * (cost + cost_vol * daily_vol)).sum(axis=1)

def perf(r, days_per_year = 252):
    """Sharpe, annual return, annual volatility and max drawdown of daily returns."""
    r = r.dropna()
    vol = r.std() * np.sqrt(days_per_year)
    equity = (1 + r).cumprod()

    return pd.Series({
        "sharpe": r.mean() * days_per_year / vol,
        "ann_return": equity.iloc[-1] ** (days_per_year / len(r)) - 1,
        "ann_vol": vol,
        "max_dd": (equity / equity.cummax() - 1).min()
    })

def run_signals(signals, returns, cost=0.0, cost_vol=0.0, **weight_kwargs):
    """Daily portfolio returns for each signal: DataFrame, one column per signal."""
    return pd.DataFrame({
        name: portfolio_returns(vol_weights(s, returns, **weight_kwargs), returns, cost, cost_vol)
        for name, s in signals.items()
    })


def walk_forward(rets, test_years, days_per_year = 252):
    """Each year, pick the signal with the best Sharpe on all earlier years.
    returns: output of run_signals. Returns (picks table, stitched test-year returns)"""

    rows, out = [], []
    for year in test_years:
        train = rets.loc[:f"{year - 1}-12-31"]
        sharpe = train.mean() / train.std() * np.sqrt(days_per_year)
        best = sharpe.idxmax()
        test = rets.loc[f"{year}-01-01":f"{year}-12-31", best]
        out.append(test)
        rows.append({
            "year": year,
            "pick": best,
            "train_sharpe": sharpe[best],
            "test_sharpe": perf(test, days_per_year)["sharpe"]
        })

    return pd.DataFrame(rows).set_index("year"), pd.concat(out)

def avg_hold(signal):
    """Average days between signal changes, across all markets."""
    changes = (signal.diff().abs() > 0).sum().sum()
    return signal.notna().sum().sum() / changes

def random_signs(like, avg_hold, n_seeds=100, seed=42):
    """Random +1/-1 signals that flip with probability 1/avg_hold each day.
    NaN wherever 'like' is NaN, so random markets start when real ones do."""

    rng = np.random.default_rng(seed)
    out = []

    for _ in range(n_seeds):
        flips = rng.random(like.shape) < 1 / avg_hold
        start = rng.choice([-1.0, 1.0], size=like.shape[1])
        sign = start * np.where(flips.cumsum(axis=0) % 2 == 0, 1.0, -1.0)
        out.append(pd.DataFrame(sign, index=like.index, columns=like.columns).where(like.notna()))
    return out