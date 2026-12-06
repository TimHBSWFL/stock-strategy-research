# Stochastic, S&P 500 Universe and Regime Gating: Findings (2026-12-06)

Notebooks: `notebooks/03_stochastic.ipynb`, `notebooks/04_regimes.ipynb`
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
  account, but its edge is about the size of the assumed trading costs. Next step
  is a cost-sensitivity test.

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

1. **Cost sensitivity:** Connors and RSI on the S&P 500 at 0.2% / 0.1% / 0.05% /
   0.02% per side. Where do they overtake B&H?
2. **Stops and targets:** `sl_stop`, `tp_stop`, trailing stops, starting with Connors.
3. **Market-wide regime:** index above/below 200-day MA or realized-volatility
   regimes, switching between trend and mean reversion over time.
4. **Volatility split:** the one persistent stock trait. Does mean reversion fit
   low-vol stocks and trend high-vol ones?
5. **Universe:** S&P 1500 locally as a middle step; survivorship-free,
   liquidity-based universes on QuantConnect (or Norgate) for confirmation.
6. **Code:** move `stitched` / `vs_random` into `research/walkforward.py` (now
   copied in three notebooks); fix `'trending'` → `'trending_up'` in dbt `mart_fact_regime_strategy_results`.
