import pandas as pd
from research.backtest import buy_hold, simulate, summarize

def walk_forward(close, entries, exits, test_years, min_trades_per_year=20,
                 **sim_kwargs):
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
            "strategy": pf_test.returns()[best],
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

def yearly_returns(close, entries, exits, test_years, **sim_kwargs):
    """Daily returns of every account, with a fresh account each year, stitched."""
    returns = []

    for year in test_years:
        test = slice(f"{year}-01-01", f"{year}-12-31")
        returns.append(simulate(close[test], entries[test], exits[test],
            **sim_kwargs).returns())
    return pd.concat(returns)

def random_probs(exposure, avg_hold):
      """Daily entry/exit probabilities for random signals with a given exposure and holding period."""
      exit_prob = 1 / avg_hold
      entry_prob = exit_prob * exposure / (1 - exposure)
      return entry_prob, exit_prob