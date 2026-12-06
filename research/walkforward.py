import pandas as pd
from research.backtest import buy_hold, simulate, summarize
from research.strategies import random_signals

def walk_forward(close, entries, exits, test_years, min_trades_per_year=20,
                overlay=None, **sim_kwargs):
    """Expanding-window walk-forward.

    For each test year: simulate every combination on all data before that year
    and pick the highest Sharpe among combos with enough trades. Then simulate
    the test year with a fresh account and record only the picked combination.
    """
    rows, returns = [], []

    for year in test_years:
        train = slice(None, f"{year - 1}-12-31")
        test = slice(f"{year}-01-01", f"{year}-12-31")

        m_train = summarize(simulate(close[train], entries[train], exits[train],
                        **sim_kwargs))
        train_years = len(close[train]) / 252
        eligible = m_train[m_train["trades"] >= min_trades_per_year * train_years]
        best = eligible["sharpe"].idxmax()

        pf_test = simulate(close[test], entries[test], exits[test], **sim_kwargs)
        m_test = summarize(pf_test)
        bh = buy_hold(close[test])
        returns.append(pd.DataFrame({
            "strategy": account_returns(pf_test, close[test], overlay)[best],
            "buy_hold": bh.returns()
        }))

        rows.append({
            "year": year,
            "params": best,
            "train_sharpe": m_train.loc[best, "sharpe"],
            "sharpe": m_test.loc[best, "sharpe"],
            "return": m_test.loc[best, "total_return"],
            "max_dd": m_test.loc[best, "max_dd"],
            "trades": m_test.loc[best, "trades"],
            "exposure": m_test.loc[best, "exposure"],
            "avg_hold": m_test.loc[best, "avg_hold"],
            "median_combo_sharpe": m_test["sharpe"].median(),
            "bh_sharpe": bh.sharpe_ratio(),
            "bh_return": bh.total_return(),
            "bh_max_dd": bh.max_drawdown()
        })

    return pd.DataFrame(rows).set_index("year"), pd.concat(returns)

def yearly_returns(close, entries, exits, test_years, overlay=None, **sim_kwargs):
    """Daily returns of every account, with a fresh account each year, stitched."""
    returns = []

    for year in test_years:
        test = slice(f"{year}-01-01", f"{year}-12-31")
        pf = simulate(close[test], entries[test], exits[test], **sim_kwargs)
        returns.append(account_returns(pf, close[test], overlay))
    return pd.concat(returns)

def account_returns(pf, close, overlay=None):
    """Daily returns of each account.

    overlay=None: idle cash earns nothing (plain strategy).
    overlay=cost: idle cash sits in the equal-weight index of the same stocks.
    Each dollar moved between index and stocks pays `cost`.
    """
    if overlay is None:
        return pf.returns()

    cash, value = pf.cash(), pf.value()
    init = pf.init_cash
    prev_cash = cash.shift(1).fillna(init)
    prev_value = value.shift(1).fillna(init)

    idle = prev_cash / prev_value
    index_r = buy_hold(close).returns()
    moved = (cash - prev_cash).abs() / prev_value

    return pf.returns() + idle.mul(index_r, axis=0) - overlay * moved

def random_probs(exposure, avg_hold):
      """Daily entry/exit probabilities for random signals with a given exposure and holding period."""
      exit_prob = 1 / avg_hold
      entry_prob = exit_prob * exposure / (1 - exposure)
      return entry_prob, exit_prob


def stitched(rets):
    """Sharpe, total return and max drawdown of each column of stitched daily returns."""
    r = rets.vbt.returns()
    return pd.DataFrame({
        "sharpe": r.sharpe_ratio(),
        "total_return": r.total(),
        "max_dd": r.max_drawdown()
    })

def vs_random(close, table, rets, test_years, n_seeds=100, **sim_kwargs):
    """Walk-forward result vs random accounts matched on exposure and holding period."""
    p, q = random_probs(table["exposure"].mean(), table["avg_hold"].mean())
    re_, rx = random_signals(close, p, q, n_seeds=n_seeds)
    rand = stitched(yearly_returns(close, re_, rx, test_years, **sim_kwargs))
    s = stitched(rets).loc["strategy"]
    return pd.Series({
        "sharpe": s["sharpe"],
        "total_return": s["total_return"],
        "max_dd": s["max_dd"],
        "exposure": table["exposure"].mean(),
        "avg_hold": table["avg_hold"].mean(),
        "trades_per_year": table["trades"].mean(),
        "random_median": rand["sharpe"].median(),
        "random_5%": rand["sharpe"].quantile(0.05),
        "random_95%": rand["sharpe"].quantile(0.95),
        "frac_random_better": (rand["sharpe"] > s["sharpe"]).mean()
    })