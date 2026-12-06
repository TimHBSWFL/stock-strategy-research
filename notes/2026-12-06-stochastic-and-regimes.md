# Stochastic, S&P 500 Universe and Regime Gating: Findings (2026-12-06)

Notebooks: `notebooks/03_stochastic.ipynb`, `notebooks/04_regimes.ipynb`,
`notebooks/05_costs.ipynb`, `notebooks/06_overlay.ipynb`
Code: `research/data.py`, `research/regimes.py`, `research/strategies.py`,
`scripts/build_universe.py`
Follows: `notes/2026-11-30-walk-forward-results.md`

## Bottom line

- **Stochastic oscillator:** fails on both universes (worse than 90% of random
  accounts on the watchlist, 100% on the S&P 500).
- **"Trending" vs "choppy" is not a lasting stock trait.** No trend/chop measure,
  and no per-stock strategy edge, persists from one year to the next. Labelling
  stocks once a year and routing them to strategies would be routing on noise.
- **Daily regime gating** (dbt `int_market_regime` labels) mostly removes trades
  without improving them.
- **The universe decides which strategy fits.** The 39 hand-picked past winners
  favour trend following; the broad S&P 500 favours mean reversion. MA trend's
  edge mostly disappears on the S&P 500, while RSI and Connors improve.
- **Connors RSI-2 is the strongest broad-universe result:** it beats every random
  account, but its edge is about the size of the assumed trading costs.
- **Cost sensitivity (section 5):** nothing beats buy-and-hold at realistic
  costs. Connors matches it on Sharpe only at ≤ 0.02% per side; RSI ties it at
  ≤ 0.1% with half the exposure; MA trend never catches it.
- **Index overlay (section 6):** putting idle cash in the index doesn't help.
  Overlays trail B&H and tie or trail random overlays. RSI's standalone edge was
  sitting partly in cash, not picking better stocks.

## Data: yfinance OHLC cache

- The stochastic needs high/low, but the Databricks cache only had closes.
  `research/data.py` (`load_ohlc`, `tidy`, `wide`) downloads adjusted OHLC
  straight from yfinance (1.8.0) into `data/ohlc_<name>.parquet`, separate from
  the production pipeline.
- **Parity with Databricks (39 tickers):** median absolute close difference
  6e-8; mean ~0.06% per year 2019–2025 (one or two tickers with a small dividend
  adjustment), ~0.008% in 2026. One download also removes the adjustment seam.
- MA trend and Connors walk-forwards on yfinance closes: Sharpe 1.52 / 0.52 vs
  1.50 / 0.52 on Databricks closes. Same results.

## 1. Stochastic oscillator (39-stock watchlist)

`stochastic()` mirrors dbt `mart_stochastic_signals`: %K = 14-day position of
close in its high-low range, smoothed 3 days; %D = 3-day mean of %K. Same NaN
warm-up as dbt's `day_num` guards.

- **dbt parity:** 2,578 bullish crosses (14-day, %D < 20) in pandas vs 2,579 in
  `analytics.mart_stochastic_signals` (one signal near the threshold).
- **Grid** (72 combos): window 5/9/14/21 × oversold 10/20/30 × exit
  (`cross80` = %K crosses below %D above 80, `ma5` = close > 5-day MA,
  `hold10` = 10 days after entry) × trend filter on/off. `hold10` is
  approximate (no time stop in free vectorbt).
- Equal-weight sizing ($100k / 39), walk-forward 2021–2026, matched random baseline.

| Stitched 2021–2026 | Sharpe | Return | Max DD | Invested | Avg hold | Random median (5–95%) | Random beating it |
|---|---|---|---|---|---|---|---|
| Stochastic | 0.43 | 15% | -0.11 | 13% | 22 | 0.82 (0.34–1.21) | 90% |
| MA trend | 1.52 | 288% | -0.14 | 77% | 68 | 1.23 (1.06–1.38) | 0% |
| Connors | 0.52 | 28% | -0.12 | 25% | 5 | 0.41 (0.06–0.73) | 33% |

- Unstable picks (window 5 → 21, three different exits), training Sharpe < 0.85.
- A typing bug (the `return` indented inside the window loop) built only
  window 5: Sharpe 0.30, worse than all random accounts. So both versions fail.

## 2. S&P 500 universe

- `scripts/build_universe.py` snapshots Wikipedia's constituents to
  `research/universe/sp500_2026-12-06.csv` (503 tickers, with sector and date
  added; `BRK.B` → `BRK-B`) and downloads OHLC: 977,772 rows, 2019-01-02 →
  2026-12-04.
- **Excluded: TECH and AES.** Yahoo returned one row for each, on two separate
  downloads (likely broken adjusted history). Recheck on the next rebuild.
  Universe used: 501 tickers.
- 20 other tickers have < 90% coverage; all start at real IPO/spin-off dates
  (e.g. ABNB 2020, GEV 2024, VYLR 2026).
- **Remaining bias:** today's members applied back to 2019 (index-membership
  lookahead), and stocks removed since 2019 are missing.

## 3. Do stock regimes persist? (S&P 500)

Year-to-year Spearman rank correlation of each per-stock yearly measure
(stocks with ≥ 200 days in both years):

| Measure | Year → next year correlation |
|---|---|
| ER10 / CHOP14 composite (dbt windows) | 0.02 – 0.18 |
| Efficiency ratio, 20 / 60 / 120 day | -0.13 – 0.23 (sign flips) |
| Daily return autocorrelation | -0.03 – 0.21 |
| Variance ratio VR(10) | -0.08 – 0.12 |
| MA 5/150 excess return vs B&H, per stock | -0.31 – 0.20 |
| Connors 3/10/5 excess return vs B&H, per stock | -0.36 – 0.20 |
| Volatility (reference) | 0.70 – 0.84 |

- Tercile transition matrix (choppy / neutral / trending, ER+CHOP composite):
  a choppy stock stays choppy next year 36% of the time vs 33% by chance.
- The strategy rows flip sign in 2022: regime looks market-driven and
  short-lived, not a stock trait. Only volatility persists.

## 4. Daily regime gating (S&P 500)

`daily_regime()` reproduces dbt `int_market_regime` (ER10, CHOP14; trending
if CHOP < 38.2 and ER > 0.3, split up/down by the 10-day move; choppy if
CHOP > 61.8 and ER < 0.3). Label shares: neutral 78%, trending_up 8.8%,
choppy 7.8%, trending_down 5.4%. `gate()` keeps entries only on allowed days;
exits unchanged. Mean-reversion rules gated to `choppy`, MA trend to
`trending_up`.

Equal weight ($100k / 501), walk-forward 2021–2026, 100 random seeds.
**Equal-weight B&H Sharpe: 1.06** (vs 1.46 on the 39-stock watchlist).

| Stitched 2021–2026 | Sharpe | Return | Max DD | Invested | Avg hold | Random median (5–95%) | Random beating it |
|---|---|---|---|---|---|---|---|
| RSI, all days | 0.94 | 55% | -0.11 | 47% | 93 | 0.88 (0.80–0.95) | 7% |
| RSI, choppy only | 1.02 | 8% | -0.02 | 7% | 46 | 0.77 (0.51–1.01) | 5% |
| Connors, all days | 0.16 | 4% | -0.08 | 20% | 4 | -0.53 (-0.67 – -0.41) | **0%** |
| Connors, choppy only | -0.13 | 0% | -0.01 | 2% | 4 | -0.59 (-0.91 – -0.15) | 5% |
| Stochastic, all days | 0.41 | 22% | -0.11 | 36% | 27 | 0.70 (0.60–0.82) | 100% |
| Stochastic, choppy only | 0.75 | 4% | -0.01 | 4% | 27 | 0.64 (0.29–0.94) | 31% |
| MA trend, all days | 0.89 | 62% | -0.13 | 68% | 56 | 0.82 (0.76–0.87) | 3% |
| MA trend, trending_up only | 0.74 | 36% | -0.11 | 50% | 71 | 0.84 (0.78–0.93) | 99% |

Grids (smaller for 501 stocks): RSI 14/21 × 30/40 × 70/80 × trend; Connors
2/3 × 5/10/20 × MA5 × trend; stochastic 14/21 × 20/30 × cross80/ma5 × trend;
MA fast 5/10/20 × slow 100/150/200.

- **Gating removes trades without improving them.** It hurt MA trend badly.
  Mean-reversion setups (sharp 2–3 day drops) are directional moves, which
  lower the choppiness index, so they are rarely labelled `choppy`. The label
  describes the past 10–14 days; the strategies react to the last few.
- **Universe matters more than regime labels.** MA trend: beats all random on
  the watchlist, barely beats random on the S&P 500, and trails B&H
  (0.89 vs 1.06). RSI: worse than 99% of random on the watchlist, better than
  93% here. Most of the watchlist's trend edge was survivorship bias.
- **Connors:** random 4-day accounts lose money (-0.53) to 0.4% round-trip
  costs on ~7,000 trades/yr. Connors reaches +0.16 under the same costs, so its
  stocks really do bounce after short drops, by about the cost per trade.
- **Multiple testing:** many strategy × gate variants were tested; a 5–7% result
  (RSI, gated RSI) is expected by chance. Only Connors (0%) and the clear
  failures (stochastic, gated MA trend) stand out.

## 5. Cost sensitivity (S&P 500)

Notebook: `notebooks/05_costs.ipynb`. Results: `results/cost_sensitivity_sp500.csv`.

Same grids, universe and walk-forward as section 4 (all days, no gating), with
parameters re-picked at each cost level. The whole per-side cost goes into
`fees` (`slippage=0`). Random baselines pay the same costs. `stitched` and
`vs_random` now live in `research/walkforward.py`.

**Equal-weight B&H: Sharpe 1.06, return 151%, max DD -0.19.**

| Cost per side | Connors Sharpe | Connors return | Random beating it | RSI Sharpe | RSI return | Random beating it | MA trend Sharpe | Random beating it |
|---|---|---|---|---|---|---|---|---|
| 0.20% | 0.16 | 4% | 0% | 0.94 | 55% | 7% | 0.89 | 3% |
| 0.10% | 0.63 | 14% | 0% | 1.03 | 71% | 1% | 0.90 | 20% |
| 0.05% | 0.86 | 18% | 0% | 1.04 | 73% | 1% | 0.93 | 23% |
| 0.02% | 1.04 | 22% | 2% | 1.05 | 74% | 2% | 0.94 | 29% |
| 0 | 1.16 | 25% | 4% | 1.06 | 75% | 2% | 0.95 | 29% |

Random medians (0.2% → 0): Connors -0.53 / 0.19 / 0.57 / 0.80 / 0.95;
RSI 0.88 / 0.90 / 0.92 / 0.94 / 0.95; MA trend 0.82 / 0.88 / 0.90 / 0.92 / 0.93.

- **Connors** (~5,000–7,000 trades/yr, ~4-day holds, 15–20% invested): each
  0.1% per side moves Sharpe by ~0.4. It matches B&H's Sharpe only at ≤ 0.02%
  per side, and even at zero cost returns 25% vs B&H's 151% because it is
  mostly in cash. Its lead over random shrinks as costs fall (0% → 4% of random
  accounts better), so part of the 0.2% "edge" was trading less than random.
  The bounce effect is real but modest (1.16 vs random 0.95 at zero cost).
- **RSI** (~1,000 trades/yr, ~80-day holds, ~50% invested): barely
  cost-sensitive. At ≤ 0.1% it ties B&H on Sharpe (1.03–1.06) with a smaller
  drawdown (-0.15 vs -0.19) and beats 98–99% of random accounts. Same Sharpe
  at half the exposure, not more return.
- **MA trend:** never reaches B&H, and 20–29% of random accounts beat it at
  low costs. No edge on the broad universe.
- **Realistic costs:** roughly 0.01–0.05% per side for S&P 500 stocks at a
  commission-free broker with small orders. The backtest also trades at the
  signal's own close; in practice that means market-on-close orders sent
  minutes earlier. Paper trading will measure the real figure.
- **Bottom line:** nothing beats B&H at realistic costs. Connors (if costs
  ≤ 0.02%) and RSI are worth keeping, but both are held back by low
  exposure, which leads to the index-overlay test.

## 6. Index overlay (S&P 500)

Notebook: `notebooks/06_overlay.ipynb`. Results: `results/overlay_sp500.csv`.

Idle cash sits in the equal-weight index of the same 501 stocks; each trade is
funded by selling an index slice. `account_returns(pf, close, overlay=cost)` in
`research/walkforward.py`:

`overlay return = strategy return + yesterday's idle share × index return − cost × cash moved`

- Every dollar moved between index and stocks pays the stock cost again
  (conservative; an equal-weight ETF is cheaper to trade).
- Sanity check: an account that never trades matches the index exactly
  (max difference 0.0).
- Parameters are still picked on standalone Sharpe. Random baselines get the
  same overlay and costs.

**Equal-weight B&H: Sharpe 1.06, return 151%, max DD -0.19.**

| Cost per side | Connors overlay Sharpe | Return | Max DD | Random median (5–95%) | Random beating it | RSI overlay Sharpe | Return | Random median (5–95%) | Random beating it |
|---|---|---|---|---|---|---|---|---|---|
| 0.10% | 0.88 | 112% | -0.21 | 0.94 (0.92–0.96) | 100% | 0.98 | 136% | 1.02 (0.99–1.06) | 99% |
| 0.05% | 0.98 | 133% | -0.21 | 1.00 (0.98–1.02) | 95% | 1.00 | 140% | 1.04 (1.01–1.07) | 98% |
| 0.02% | 1.04 | 147% | -0.20 | 1.04 (1.01–1.06) | 28% | 1.01 | 143% | 1.05 (1.02–1.08) | 98% |

- **Neither overlay beats B&H at any cost**, and both tie or trail random
  overlays, the reverse of their standalone results.
- **Why:** the overlay is always ~100% invested, so the only difference from
  the index is which stocks it holds (minus extra costs).
  - **RSI:** its stocks slightly lag the index while held (falling stocks tend to
    keep lagging for a few months). Its standalone edge over random came from
    sitting partly in cash (lower volatility, smaller drawdown), not from stock
    selection.
  - **Connors:** the 3–4 day bounce is real but pays costs on both legs. It only
    breaks even with random overlays at 0.02% per side.
- **Conclusion:** none of the daily-bar, long-only rules tested (RSI, MA trend,
  MACD, Connors, stochastic) improves on holding the S&P 500 once universe,
  costs and exposure are accounted for. That is the expected result for
  well-known rules on large caps; the pipeline (walk-forward, matched random
  baselines, cost and overlay tests, broad universe) is the lasting output.

## Lessons

- Check that a regime label persists over the horizon you'll use it for,
  before building strategies on it.
- A gate has to agree with the signal's timing. A slow label on a fast signal
  just filters it out.
- Re-test findings on a broader universe. Hand-picked universes decide which
  strategy "works".
- Check grid shapes (`entries.shape`) after building them. An indentation bug
  can silently drop most of a grid.
- yfinance can return partial data without errors. Check row counts per ticker
  (`load_ohlc` now warns on tickers with < 20 rows).

## Next ideas

1. **Done:** cost sensitivity (section 5), index overlay (section 6).
2. **Stops and targets:** `sl_stop`, `tp_stop`, trailing stops, starting with Connors.
3. **Market-wide regime:** index above/below 200-day MA or realized-volatility
   regimes, switching between trend and mean reversion over time.
4. **Volatility split:** the one persistent stock trait. Does mean reversion fit
   low-vol stocks and trend high-vol ones?
5. **Universe:** S&P 1500 locally as a middle step; survivorship-free,
   liquidity-based universes on QuantConnect (or Norgate) for confirmation.
6. **Code:** move `stitched` / `vs_random` into `research/walkforward.py` (now
   copied in three notebooks); fix `'trending'` → `'trending_up'` in dbt `mart_fact_regime_strategy_results`.
