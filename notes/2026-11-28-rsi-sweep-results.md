# RSI Parameter Sweep: Findings (2026-11-28)

Notebook: `notebooks/01_rsi_sweep.ipynb`
Results: `results/rsi_sweep_train_v1.csv`, `_v2.csv`, `_v3_shared_cash.csv`

## Bottom line

Plain RSI mean-reversion rules on this watchlist do not beat buy & hold. The best
parameter sets behave like a slightly less-invested version of buy & hold. The
trend filter reduced drawdowns in the training period (which contained the 2020
crash and 2022 bear market), but that advantage did not show up in the held-out
period. RSI-oversold days actually had *lower* forward returns than a random day.

## Setup

- **Universe:** 39 tickers from `stock-data-etl/files/sp500_watchlist.csv`.
  Old symbols BK, WBD, PSKY dropped. PLTR starts 2020-09-30 (IPO).
- **Data:** `analytics.stock_prices`, daily closes 2019-01-02 → 2026-11-27
  (1,988 sessions), cached locally in `data/prices.pkl`.
- **Split:** train 2019-01-02 → 2023-12-29 (1,258 days),
  held-out 2024-01-02 → 2026-11-27 (730 days).
- **Indicators** computed on the full history, then signals sliced by period
  (warm-up without lookahead).
- **Costs:** fees 0.1% + slippage 0.1% per side.
- **Annualization:** `freq="1D"`, `year_freq="252 days"`.

## Data issues found and fixed first

- **BNY and SKYD gaps.** Both were missing every session from 2025-12-19 until the
  symbol joined the daily pipeline (BNY: 121 days, SKYD: 200 days). Cause: the
  2019 backfill ended 2025-12-18, and those symbols weren't on the watchlist yet.
  Fixed by re-running `backfill_ticker.py 2025-12-19 2026-11-27`.
- **Price-adjustment seam.** Rows before 2025-12-19 are adjusted as of the
  backfill date, later rows as of their pull date. Partially fixed by the re-pull
  above. A full 2019 → today re-pull is still needed for complete consistency,
  and should be repeated periodically (`auto_adjust=True` + daily loads drift).
- **dbt `assert_full_ticker_coverage` failed locally.** Caused by building from a
  stale local branch, not by `main` (which has had `expected_ticker_count: 39`
  since PR #22). Resolved by switching to an updated `main`.

## Baseline check against dbt

Reproduced `mart_fact_rsi_results` (RSI-14 < 30, 10-day hold, overlapping trades):

| | Trades | Avg return | Win rate |
|---|---|---|---|
| dbt mart (`analytics_dev`) | 6,838 | 1.10% | 56.7% |
| vectorbt / pandas | 6,748 | 1.01% | 56.5% |

The gap comes from dbt's partial-window warm-up, RSI rounding, and the old
symbols still present in `stg_stock_prices`.

**Random-entry comparison (the key finding):**

| 10-day forward return | Trades | Avg return | Win rate |
|---|---|---|---|
| Any day | 76,702 | 1.30% | 57.3% |
| RSI-14 < 30 days | 6,783 | 1.07% | 56.7% |

RSI-oversold entries did slightly *worse* than entering on a random day. The
strong-looking dbt results reflect the universe's upward drift, not the signal.

## Experiments

### 1. Separate $10k account per ticker (39 accounts per combination)

- **Grid v0** (not saved): RSI window 7/10/14/21 × entry 20/25/30/35 × exit 50/60/70.
  Best was 14/35/70 at median Sharpe 0.50. Best values sat at the grid edge.
- **Grid v1** (`_v1.csv`, 96 combos): entry extended to 40/45, exit to 80.
  Best was 21/30/80 at median Sharpe 0.65. The surface sloped smoothly toward
  high entry / high exit. Top combos were 61–82% invested, with drawdowns
  (≈ -0.48 to -0.54) no better than buy & hold.
- **Buy & hold (per ticker, train):** median Sharpe 0.78, median max DD -0.53.
- Only 4/39 tickers beat buy & hold with RSI-14 30/70. The biggest losses were on
  the biggest winners (NVDA 115% vs 1,366% B&H, SMCI 337% vs 1,783%).

### 2. Trend filter + short windows (`_v2.csv`, 168 combos)

Window 2/3/5/7/10/14/21 × entry 10/20/30/40 × exit 60/70/80 × trend filter
(close > 200-day MA) on/off.

| Median across combos | Sharpe | Max DD | Return | Trades |
|---|---|---|---|---|
| Filter off | 0.31 | -0.48 | 0.18 | 1,137 |
| Filter on | 0.24 | -0.34 | 0.08 | 593 |

- The filter cut drawdowns about a third but gave up as much return, so Sharpe
  did not improve. Filtered accounts can't trade until ~Oct 2019 (200-day warm-up).
- RSI-2 with RSI-based exits failed (Sharpe -0.11 to 0.17). This is not the
  Connors setup (which exits on close > 5-day MA), so RSI-2 itself is untested.
- Single-stock accounts penalize part-time strategies: idle cash lowers Sharpe
  by roughly √(exposure).

### 3. One shared-cash account per combination (`_v3_shared_cash.csv`)

Same 168-combo grid. $100k account, $10k per position, `allow_partial=False`,
`cash_sharing=True`, `call_seq="auto"`. Benchmark: $100k split equally across
the 39 stocks and held.

> **Correction (2026-11-29):** the notebook's training-sweep cell was missing
> `call_seq="auto"` (the held-out cell had it), so on days with both an exit and
> an entry, the buy could run before the sale's cash was available.
> `_v3_shared_cash.csv` was produced without it. The table below is the
> corrected re-run (via `research/backtest.py`). Original values in brackets.

| Train 2019–2023 | Sharpe | Max DD | Return | Exposure |
|---|---|---|---|---|
| Equal-weight B&H | 1.12 | -0.40 | 299% | 100% |
| 14/40/80, filter off | 1.22 [1.09] | -0.31 [-0.34] | 257% [219%] | 85% [87%] |
| 14/40/80, filter on | 1.19 [1.10] | -0.29 [-0.29] | 201% [181%] | 70% [71%] |
| 21/40/70, filter on | 1.07 [1.11] | -0.33 [-0.28] | 153% [158%] | 62% [61%] |

- Only the 14/40/80 pair beat B&H Sharpe (combos with < 100 trades excluded),
  and only slightly (1.22 / 1.19 vs 1.12). The filter-on version did it with a
  ~27% smaller drawdown. Everything else trailed B&H.
- Median combo: Sharpe 0.56 (filter off) / 0.44 (filter on).
- "Entry 40" is a mild pullback, not oversold. The best rule is effectively
  "buy pullbacks in uptrends, sell strength."
- Known bias: when cash is short, same-day signals fill in alphabetical column order.
- Idle cash earned 0%. In practice it would sit in T-bills or an index fund.

## Held-out test (run once)

**Combinations tested before picking finalists:** 480 (48 + 96 + 168 + 168).

**Finalists (picked on training data, before looking):** 21/40/70 trend-on and
14/40/80 trend-on. (With the corrected training run, 21/40/70 would not have
qualified; 14/40/80 filter-off would have taken its place. The held-out cell
already used `call_seq="auto"`, so the held-out numbers below are unaffected.)

**Hypothesis:** on 2024+, they match equal-weight B&H Sharpe with a meaningfully
smaller max drawdown.

| Held-out 2024-01-02 → 2026-11-27 | Sharpe | Return | Max DD | Trades | Exposure |
|---|---|---|---|---|---|
| Equal-weight B&H | 1.41 | 158% | -0.24 | – | 100% |
| 14/40/80, filter on | 1.56 | 153% | -0.23 | 178 | 83% |
| 21/40/70, filter on | 0.90 | 69% | -0.21 | 136 | 79% |

**Verdict: hypothesis not confirmed.**
- 14/40/80 matched B&H Sharpe, but its drawdown advantage disappeared (-0.23 vs -0.24).
- 21/40/70 failed on Sharpe.
- The finalists looked nearly identical in the original training run (1.10 vs
  1.11) but split sharply on new data. In the corrected run they were already
  further apart (1.19 vs 1.07), so the split is less surprising, but 14/40/80
  still only matched B&H out of sample.
- Over ~3 years, Sharpe's margin of error is roughly ±0.8, so 1.56 vs 1.41 is noise.
- The held-out period had no severe bear market (B&H max DD only -24%), so the
  trend filter's crash protection couldn't show. Any drawdown benefit is regime-dependent.
- **The 2024+ period is now used up** for this strategy family.

## Lessons

- Always include a random-entry / buy & hold baseline. Comparing strategies only
  to each other hid the fact that none of them added value.
- When the best parameters are on the grid edge, extend the grid. But if the
  edge just leads toward "always invested", stop.
- Check neighbours: a smooth slope is real structure, a lone peak is luck.
- Judge part-time strategies in one shared-cash account, not per-ticker accounts.
- Write finalists and the hypothesis down before touching held-out data.
- Keep simulation settings in one shared function. Retyping them per cell let
  the training and held-out runs silently differ (`call_seq`).
- The universe was picked from past top performers (returns, drawdown, Sharpe),
  so survivorship bias is built in. Any long-only rule looks good on it.

## Next ideas

1. **Walk-forward analysis:** rolling train/test splits to get several held-out
   results, including the 2022 bear market.
2. **Broader, less biased universe:** ideally including stocks later removed
   from the S&P 500.
3. **Other strategies through the same pipeline:** MACD (`signals/macd.py`),
   Connors RSI-2 with a 5-day MA exit, stop-losses (`sl_stop`), ranking same-day
   signals by how oversold they are.
4. **dbt:** add an "any day" 10-day forward-return baseline row to the strategy
   comparison marts.
5. **Housekeeping:** full 2019 → today price re-pull; fix `stock_prices` date
   partitioning (1,974 tiny files); move `load_prices()` into `db/`.
