"""Regime measures (mirroring dbt int_market_regime) and entry gating."""
import numpy as np
import pandas as pd

def efficiency_ratio(close, window=10):
      """Net move / total path over the window: 1 = straight line, 0 = pure back-and-forth."""
      path = close.diff().abs().rolling(window).sum()
      return (close - close.shift(window)).abs() / path.where(path > 0)

def choppiness(high, low, close, window=14):
    """Choppiness index: ~100 = range-bound, ~0 = strong trend (dbt chop_14)."""
    prev = close.shift()
    true_range = np.maximum(high, prev) - np.minimum(low, prev)
    span = high.rolling(window).max() - low.rolling(window).min()
    return 100 * np.log10(true_range.rolling(window).sum() / span.where(span> 0)) / np.log10(window)

def daily_regime(high, low, close):
    """Daily label per stock, same rules as dbt int_market_regime."""
    er = efficiency_ratio(close, 10)
    chop = choppiness(high, low, close, 14)
    trend = (chop < 38.2) & (er > 0.3)
    up = close > close.shift(10)
    labels = pd.DataFrame("neutral", index=close.index, columns=close.columns)
    labels[trend & up] = "trending_up"
    labels[trend & ~up] = "trending_down"
    labels[(chop > 61.8) & (er < 0.3)] = "choppy"

    return labels.where(er.notna() & chop.notna())

def gate(entries, allowed):
    """Keep entries only where allowed (dates x tickers) is True, for every param combo."""

    mask = allowed.reindex(index=entries.index)[entries.columns.get_level_values("ticker")]

    return entries & mask.fillna(False).to_numpy()
