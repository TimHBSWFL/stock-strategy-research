import numpy as np
import pandas as pd
import vectorbt as vbt

def uptrend(close, window=200):
    """True where close is above its moving average."""
    return close > vbt.MA.run(close, window=window).ma[window]

def rsi_grid(close, windows, entry_levels, exit_levels, trend=(False, True)):
    """Buy when RSI crosses below entry, sell when it crosses above exit"""
    up = uptrend(close)
    rsi = vbt.RSI.run(close, window=list(windows)).rsi
    entries, exits = {}, {}

    for w in windows:
        r = rsi[w]
        for lo in entry_levels:
            dip = r.vbt.crossed_below(lo)
            for hi in exit_levels:
                rebound = r.vbt.crossed_above(hi)
                for tf in trend:
                    entries[(w, lo, hi, tf)] = (dip & up) if tf else dip
                    exits[(w, lo, hi, tf)] = rebound

    names = ["window", "entry", "exit", "trend"]

    return pd.concat(entries, axis=1, names=names), pd.concat(exits, axis=1, names=names)

def random_signals(close, entry_prob, exit_prob, n_seeds=100, seed=42):
    """Coin-flip entries/exits per ticker per day: a no-skill baseline"""
    rng = np.random.default_rng(seed)
    entries, exits = {}, {}

    for s in range(n_seeds):
        entries[s] = (rng.random(close.shape) < entry_prob) & close.notna()
        exits[s] = pd.DataFrame(rng.random(close.shape) < exit_prob,
                                index = close.index, columns=close.columns)

    return pd.concat(entries, axis=1, names=["seed"]), pd.concat(exits, axis=1, names=["seed"])

def ma_trend_grid(close, fast_windows, slow_windows):
    """Hold while the fast MA is above the slow MA (state, not just the cross day)."""
    windows = sorted(set(fast_windows) | set(slow_windows))
    ma = vbt.MA.run(close, window=windows).ma
    entries, exits = {}, {}

    for f in fast_windows:
        for s in slow_windows:
            if f >= s:
                continue
            entries[(f, s)] = ma[f] > ma[s]
            exits[(f, s)] = ma[f] < ma[s]
    names = ["fast", "slow"]
    return pd.concat(entries, axis=1, names=names), pd.concat(exits, axis=1, names=names)

def macd_grid(close, fast_windows, slow_windows, signal_windows, trend=(False, True)):
    """Hold while the MACD line is above its signal line (EMAs, as in signals/macd.py)"""
    up = uptrend(close)
    ema = {w: close.ewm(span=w, adjust=False).mean() for w in set(fast_windows) | set(slow_windows)}

    entries, exits = {}, {}

    for f in fast_windows:
        for s in slow_windows:
            if f >= s:
                continue
            line = ema[f] - ema[s]
            for g in signal_windows:
                above = line > line.ewm(span=g, adjust=False).mean()
                for tf in trend:
                    entries[(f, s, g, tf)] = (above & up) if tf else above
                    exits[(f, s, g, tf)] = ~above
    names = ["fast", "slow", "signal", "trend"]

    return pd.concat(entries, axis=1, names=names), pd.concat(exits, axis=1, names=names)

def connors_grid(close, rsi_windows, entry_levels, exit_windows, trend=(False, True)):
    """Buy when short RSI is below entry (in an uptrend); sell when close > short MA."""
    up = uptrend(close)
    rsi = vbt.RSI.run(close, window=list(rsi_windows)).rsi
    ma = vbt.MA.run(close, window=list(exit_windows)).ma

    entries, exits = {}, {}
    for w in rsi_windows:
        for lo in entry_levels:
            dip = rsi[w] < lo
            for m in exit_windows:
                above_ma = close > ma[m]
                for tf in trend:
                    entries[(w, lo, m, tf)] = (dip & up) if tf else dip
                    exits[(w, lo, m, tf)] = above_ma
    names = ["window", "entry", "exit_ma", "trend"]

    return pd.concat(entries, axis=1, names=names), pd.concat(exits, axis=1, names=names)