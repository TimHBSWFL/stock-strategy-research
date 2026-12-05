# Walk-Forward + Random Baselines: Findings (2026-11-30)

Notebook: `notebooks/02_walk_forward.ipynb`
Code: `research/backtest.py`, `research/strategies.py`, `research/walkforward.py`
Follows: `notes/2026-11-28-rsi-sweep-results.md`

## Bottom line

Re-picking RSI parameters each year from past data and trading the next year
did worse than buy & hold *and* worse than 99% of random-entry accounts with the
same concentration. RSI on this universe is worse than no skill.

A moving-average trend rule (hold while fast MA > slow MA) went through the same
walk-forward and beat every random account at matched exposure. It matched buy &
hold's Sharpe (1.50 vs 1.46) with about a third less drawdown (-14% vs -22%),
but with lower total return. This is the first result that clears the
random baseline.

MACD (~3-week holds) and Connors RSI-2 (~1-week holds) were indistinguishable
from random accounts with the same exposure and holding period. On this
universe, only the multi-month trend rule shows skill: holding period is the
dividing line.

## Method

- **Package:** shared `research/` module so every notebook uses one `simulate()`
  (shared cash, `call_seq="auto"`, `allow_partial=False`, fees 0.1% + slippage
  0.1%). Reproduced the corrected v3 numbers exactly (B&H 1.119; 14/40/80 off/on
  1.220 / 1.189; 21/40/70 on 1.065).
- **Walk-forward:** expanding window. For each test year 2021–2026, train on
  2019 → previous year, pick the combination with the highest Sharpe among those
  with ≥ 20 trades per training year (fixed before running), then trade only the
  test year with a fresh $100k account. Buy & hold also restarts each year.
  The 6 test years are joined into one out-of-sample record (2021-01-04 → 2026-11-27).
- **Indicators** computed on the full history, signals sliced by year (no lookahead).
- **Random baseline:** coin-flip entries/exits per ticker per day
  (`random_signals`), 200 seeds, same sizing and yearly restarts.
  Entry/exit probabilities set so the random accounts trade and stay invested
  like the strategy being tested.
- **2026 is partial** (through Nov 27).

## 1. RSI walk-forward ($10k slots, max 10 positions)

Grid: window 2/3/5/7/10/14/21 × entry 10/20/30/40 × exit 60/70/80 × trend on/off (168).

| Year | Picked | Sharpe | B&H Sharpe | Return | B&H return | Max DD | B&H max DD |
|---|---|---|---|---|---|---|---|
| 2021 | 14/40/80 off | 2.06 | 2.16 | 48% | 41% | -0.08 | -0.07 |
| 2022 | 14/40/80 off | -0.59 | -0.22 | -25% | -9% | -0.36 | -0.22 |
| 2023 | 14/40/80 off | 2.38 | 2.74 | 48% | 65% | -0.11 | -0.11 |
| 2024 | 14/40/80 off | 1.81 | 2.46 | 42% | 61% | -0.10 | -0.11 |
| 2025 | 14/40/80 on | 0.23 | 1.59 | 2% | 42% | -0.33 | -0.21 |
| 2026 | 14/40/80 on | 0.49 | 0.91 | 8% | 19% | -0.19 | -0.13 |

| Stitched 2021–2026 | Sharpe | Total return | Max DD |
|---|---|---|---|
| RSI walk-forward | 0.76 | 159% | -0.36 |
| Equal-weight B&H | 1.46 | 477% | -0.22 |
| Random 10-slot, median (5th–95th pct) | 1.21 (0.90–1.51) | 321% | -0.25 |

- Random baseline: entry prob 4.6%, exit prob 1.7% per ticker-day (RSI 14/40/80's
  signal rates over 2021+). **99% of random accounts beat the RSI walk-forward.**
- Selection was stable (14/40/80 every year), so this isn't parameter churn.
- It lost 25% in 2022, the year a dip-buying rule with a trend filter was meant to
  help. The rule chose filter-off going into 2022, because 2019–2021 rewarded
  staying invested.
- **Concentration is not the explanation:** random 10-stock accounts did roughly as
  well as buy & hold. The RSI rule itself selects badly.
- Likely reason: "sell when RSI > 80" exits the strongest stocks exactly when
  they're running, and "buy at RSI 40" refills with laggards. On a universe chosen
  for strong past returns, that fights momentum.
- Average holding period ~97 calendar days.

## 2. Sizing change: equal weight ($100k / 39 per position)

With trend rules, more than 10 stocks qualify at once, and vectorbt fills
same-day ties in alphabetical order, so 10 slots would mostly measure ticker
names. Sizing each position at $100k / 39 means every signal can be filled: same
weights as equal-weight B&H, with the rule deciding when each stock is held.

RSI re-run at this sizing for reference: stitched Sharpe 0.77, return 76%,
max DD -0.19, exposure 32–75%. Still well below random.

## 3. MA trend walk-forward (equal weight)

Grid: fast 5/10/20/50 × slow 50/100/150/200, fast < slow (15 combos).
Entry is the **state** (fast > slow every day), not the cross day, so a fresh
account on Jan 1 buys everything already in an uptrend.

| Year | Picked | Sharpe | B&H Sharpe | Return | B&H return | Max DD | B&H max DD | Exposure |
|---|---|---|---|---|---|---|---|---|
| 2021 | 10/150 | 1.97 | 2.16 | 32% | 41% | -0.06 | -0.07 | 86% |
| 2022 | 5/150 | -0.66 | -0.22 | -8% | -9% | -0.13 | -0.22 | 56% |
| 2023 | 5/150 | 2.35 | 2.74 | 41% | 65% | -0.09 | -0.11 | 84% |
| 2024 | 5/150 | 2.38 | 2.46 | 52% | 61% | -0.11 | -0.11 | 88% |
| 2025 | 5/150 | 1.52 | 1.59 | 26% | 42% | -0.14 | -0.21 | 83% |
| 2026 | 5/150 | 1.02 | 0.91 | 17% | 19% | -0.10 | -0.13 | 64% |

| Stitched 2021–2026 | Sharpe | Total return | Max DD |
|---|---|---|---|
| **MA trend walk-forward** | **1.50** | 281% | **-0.14** |
| Equal-weight B&H | 1.46 | 477% | -0.22 |
| Random equal-weight, median (5th–95th pct, max) | 1.25 (1.12–1.36, 1.47) | 225% | -0.19 |

- Random baseline: entry prob 5%, exit prob 1%, ~76% invested vs ~77% for MA trend.
  **0 of 200 random accounts beat 1.50.**
- Selection settled on 5/150 from 2022. Each year's median combo Sharpe was close
  to the picked one: the whole family works, not one lucky setting.
- Drawdown cut showed up out of sample in 2022 (-13% vs -22%) and 2025
  (-14% vs -21%).
- Sharpe vs B&H (1.50 vs 1.46) is noise over 6 years. The gain is the same
  risk-adjusted return with a shallower drawdown, paid for with ~23% time in cash.

## 4. MACD and Connors RSI-2 walk-forwards (equal weight)

- **MACD grid:** fast 5/8/12/19 × slow 26/39/52/100 × signal 5/9/15 × trend
  on/off (192 combos). EMAs with `adjust=False`, matching `signals/macd.py`
  (vectorbt's `vbt.MACD` defaults to SMAs). Hold while MACD line > signal line.
- **Connors grid:** RSI window 2/3/4 × entry < 5/10/15/20/25 × exit when close >
  5/10-day MA × trend on/off (120 combos). This is the real Connors exit, which
  notebook 01 never tested.

| Year | MACD pick | Sharpe | Return | Exposure | Connors pick | Sharpe | Return | Exposure | B&H Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| 2021 | 19/26/15 off | 1.70 | 14% | 47% | 3/25/5 on | 0.43 | 3% | 25% | 2.16 |
| 2022 | 19/26/15 off | -0.16 | -5% | 58% | 4/25/10 off | 0.06 | 0% | 38% | -0.22 |
| 2023 | 19/26/15 off | 2.17 | 23% | 49% | 4/25/10 off | 1.77 | 12% | 27% | 2.74 |
| 2024 | 19/26/15 off | 2.49 | 26% | 48% | 4/25/10 off | 1.18 | 9% | 29% | 2.46 |
| 2025 | 19/26/15 on | 0.73 | 7% | 42% | 3/10/5 on | 0.44 | 2% | 15% | 1.59 |
| 2026 | 19/52/15 on | 0.04 | 0% | 35% | 3/10/5 on | 0.06 | 0% | 14% | 0.91 |

### All three vs matched random baselines

Random entry/exit probabilities come from each strategy's own average exposure
and holding period (`random_probs`: exit prob = 1 / hold, entry prob set for the
target exposure). 200 seeds each.

| Stitched 2021–2026 | Sharpe | Return | Max DD | Invested | Avg hold (trading days) | Random median (5–95%) | Random beating it |
|---|---|---|---|---|---|---|---|
| MA trend | **1.50** | 281% | -0.14 | 77% | 68 | 1.22 (1.08–1.36) | **0%** |
| MACD | 0.93 | 79% | -0.21 | 46% | 17 | 0.97 (0.76–1.19) | 64% |
| Connors RSI-2 | 0.52 | 28% | -0.12 | 25% | 5 | 0.37 (0.02–0.74) | 24% |
| Equal-weight B&H | 1.46 | 477% | -0.22 | 100% | – | | |

(MA trend's matched random median is 1.22 here vs 1.25 in section 3, which
used hand-picked probabilities 5% / 1%. Same conclusion.)

- **MACD:** stable picks (19/26/15 four of six years) but no edge over chance, and
  a worse drawdown than the random median (-0.21 vs -0.13). Short-term MACD/signal
  crosses on daily data look like noise here.
- **Connors RSI-2:** ~76th percentile of random, not significant. Unstable picks
  (3/25/5 → 4/25/10 → 3/10/5), weak even in training (Sharpe 0.45–0.70). Entry 25
  sits on the grid edge, but extending it drifts back toward plain RSI, which
  failed. Five-day holds pay ~0.4% round-trip costs each time.
- **Pattern:** multi-month trend works on this universe; 1–3 week signals add
  nothing. Consistent with a universe picked for persistent strength.

## Caveats

- One real bear market (2022), and a mild one for this universe (B&H -9% for the year).
- Same survivorship-biased universe, picked from past top performers. Momentum
  rules benefit most from that bias, so the MA result is probably overstated.
- Idle cash earns 0%. With T-bill yield, the MA trend return gap would narrow.
- 480 RSI combos were tested in notebook 01 before this. The MA grid is new
  (15 combos) and was not tuned after seeing results.
- Lower drawdown at equal Sharpe only helps if it's used: holding through
  drawdowns, or modest leverage.

## Lessons

- Compare to a random baseline with the **same sizing and exposure**, not just
  to buy & hold. It separated "concentration hurts" (wrong) from "the rule picks
  badly" (right).
- Walk-forward tests the *process* (pick from the past, trade the future), not
  one parameter set. Stable picks + a flat median-combo Sharpe = robust.
- Position sizing changes what's being tested. Slot limits plus alphabetical
  tie-breaking can dominate trend strategies.
- State-based entries matter when accounts restart.

## Open questions / ideas

- **Regime-dependent strategies.** This universe looks suited to trend/momentum,
  and mean reversion might suit choppy names. To test that without hindsight, the
  "trending vs choppy" label must use only past data (e.g. rolling efficiency
  ratio, ADX, or autocorrelation over the prior year), be recomputed each
  walk-forward year, and be validated like any other parameter. Labelling stocks
  by how they turned out repeats the universe's survivorship bias.
  `int_market_regime.sql` (untracked, dbt) is a related starting point.
- **Futures and crypto.** Trend following has its longest documented record in
  diversified futures. Needs continuous, roll-adjusted contract data. Crypto daily
  data is easy to get, but history is short and dominated by one regime.
  The `research/` package works for any wide close-price table, so either can
  reuse it once the data is loaded.
  Connors RSI-2 is the natural first test on a "choppy" universe.
- **MA trend follow-ups:** T-bill yield on idle cash; vary the universe (does it
  hold outside past winners?); a stop or volatility-scaled sizing.
- **Code:** `summarize()` fails on a single-account portfolio (vectorbt returns
  scalars). Fix when next editing `backtest.py`.
