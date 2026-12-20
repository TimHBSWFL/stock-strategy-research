# Trend Following on Futures and Crypto: Findings (2026-12-13)

Notebook: `notebooks/07_trend_futures_crypto.ipynb`
Code: `research/trend.py`
Follows: `notes/2026-12-06-stochastic-and-regimes.md`

## Bottom line

- **Futures trend following has a real but modest edge.** Time-series momentum
  (12-month, TSMOM-250) on 31 futures, 2006–2026, after realistic costs: Sharpe
  0.41, beating all 100 random long/short accounts with the same holding period.
  On its own it trails SPY (0.62).
- **Its value is diversification.** Correlation with SPY is -0.05, and it made
  money in the stock crashes (2008: +11% vs SPY -37%; 2022: +16% vs -18%).
  Holding SPY plus a 50% trend overlay raises Sharpe from 0.62 to 0.71 and
  cuts max drawdown from -0.55 to -0.50. **This is the first result in this
  project that improves on buy-and-hold.**
- **Crypto (BTC + ETH, long/flat):** walk-forward Sharpe 0.96 vs 0.85 for
  buy-and-hold, with max drawdown -0.38 vs -0.62. The best fixed rule (TSMOM-60,
  1.26) beats 99% of random accounts, but only 2 coins and 7 years.
- **Both results hold on QuantConnect data (section 4).** Coinbase prices
  reproduce the crypto table; roll-adjusted futures confirm trend (TSMOM 250
  Sharpe 0.45 vs 0.34 on Yahoo, same 9 markets) and show Yahoo's long-only
  futures were inflated (0.63 vs 0.34).
- **LEAN backtest (section 5):** BTC/ETH long/flat trend with a ±5% band,
  Coinbase fees: $10k → $83.7k (2019 → Sept 2026), Sharpe 1.18, max drawdown -40%
  vs BTC's -77%. Fees (~0.78% per trade) are the main cost; the band cut
  them 59%. Rules frozen for paper trading.
- **Slow beats fast.** 250-day momentum > 120 > 60 > 20 on futures; fast
  signals are eaten by costs. Moving-average crossovers trail TSMOM.

## Data (yfinance, cached in `data/`)

| Cache | Contents | History |
|---|---|---|
| `ohlc_futures.parquet` | 31 continuous front-month futures (`=F`): equity indices, Treasuries, FX, energy, metals, agriculture | 2000 → 2026-12-11 (RTY from 2017) |
| `ohlc_etf_check.parquet` | SPY, IEF, GLD, USO, UNG, FXE (roll-adjusted comparison) | 2000–2007 → 2026-12-11 |
| `ohlc_crypto.parquet` | 10 coins (BTC, ETH, XRP, LTC, BCH, ADA, BNB, DOGE, LINK, SOL) | 2014 / 2017 / 2020 → 2026-12-13 |

**Data problems found by the audit (largest one-day moves):**

- Bad ticks: `6J=F` 2001-12-17 (a 900% "move"), `PL=F` April 2000.
- Negative price: `CL=F` −$37 on 2020-04-20.
- Roll gaps: Yahoo's `=F` series splice front-month contracts with no
  adjustment, so each roll appears as a fake return (`ZC=F` −24% on
  2013-07-15, `NG=F` −47% on 2026-01-29; `NG=F` has 133 days over 10%).
- **Missing roll cost.** Annual return 2008–2026, futures vs ETF:

| Futures | ETF | Futures | ETF | Note |
|---|---|---|---|---|
| ES | SPY | 8.7% | 10.6% | expected: futures exclude dividends |
| GC | GLD | 8.3% | 8.0% | match |
| 6E | FXE | −1.6% | −1.5% | match |
| CL | USO | +2.2% | −5.8% | ~8%/yr roll cost missing |
| NG | UNG | −3.4% | −27.3% | ~24%/yr roll cost missing |

**Handling:** `clean_returns` drops non-positive prices and any return larger
than 8× the market's recent volatility (85 returns removed); signals use a
clean price index built from those returns; futures start 2001. Smaller roll
gaps and the missing roll cost remain, which inflates **long-only** futures
results (Sharpe 0.55) and adds noise to trend signals. Confirm on
roll-adjusted data (QuantConnect) before trusting the details.

## Method (`research/trend.py`)

Returns-based backtest in pandas instead of vectorbt: positions are long or
short, leveraged, and resized daily.

- **Signals:** TSMOM (`sign(price / price n days ago − 1)`, n = 20/60/120/250)
  and MA crossovers (10/50, 20/100, 50/200).
- **Volatility targeting:** each market sized to 40% annual vol (60-day EWMA),
  divided by the number of live markets. Portfolio vol ~13%; average gross
  notional ~4.5× capital (normal for futures, which only need margin).
- **No lookahead:** `pnl = weights.shift(1) × returns − costs`.
- **Costs:** futures `cost_vol=0.02` (cost = 2% of each market's daily vol:
  ES ~0.02%, 2-year Treasury ~0.002% per side). A flat 0.03% overcharged
  bonds and FX by ~10×. Crypto: flat 0.1% per side.
- **Walk-forward:** expanding yearly, pick the best training Sharpe. Futures
  test years 2006–2026, crypto 2019–2026.
- **Random baseline:** `random_signs` flips ±1 with probability 1/hold per
  day (hold matched to the strategy), same sizing and costs, 100 seeds.

## 1. Futures (31 markets, 2006–2026, `cost_vol=0.02`)

| | Sharpe | Annual return | Annual vol | Max DD |
|---|---|---|---|---|
| TSMOM 20 | -0.00 | -0.9% | 13% | -0.54 |
| TSMOM 60 | 0.23 | 2.1% | 13% | -0.35 |
| TSMOM 120 | 0.35 | 3.8% | 13% | -0.34 |
| **TSMOM 250** | **0.41** | 4.7% | 13% | -0.33 |
| MA 10/50 | 0.19 | 1.6% | 13% | -0.54 |
| MA 20/100 | 0.18 | 1.6% | 13% | -0.50 |
| MA 50/200 | 0.13 | 0.9% | 13% | -0.44 |
| Walk-forward (TSMOM 250 every year) | 0.41 | 4.7% | 13% | -0.33 |
| Long-only, vol-weighted (inflated by roll gaps) | 0.55 | 8.1% | 17% | -0.53 |

- **Random baseline** (hold 37 days): median -0.11 (5–95%: -0.47 to 0.29);
  **0% of random accounts beat TSMOM 250.**
- **Cost sensitivity (TSMOM 250):** Sharpe 0.48 gross (no costs), 0.41 at
  `cost_vol` 0.02, 0.31 at 0.05. TSMOM 20 goes from 0.23 gross to
  negative.
- Year-to-year results are lumpy: losing years include 2009, 2011–12, 2016,
  2018–19, 2023.

**SPY plus a trend overlay** (trend scaled to 10% vol; SPY 100% invested,
trend held on margin):

| | Sharpe | Annual return | Max DD |
|---|---|---|---|
| SPY | 0.62 | 10.6% | -0.55 |
| Trend alone (10% vol) | 0.41 | 3.7% | -0.26 |
| SPY + 20% trend | 0.66 | 11.5% | -0.53 |
| SPY + 30% trend | 0.68 | 12.0% | -0.52 |
| SPY + 50% trend | 0.71 | 12.8% | -0.50 |

| Year | 2008 | 2009 | 2016 | 2020 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| SPY | -36.8% | +26.4% | +11.7% | +18.3% | -18.2% | +26.2% |
| Trend (10% vol) | +10.6% | -9.7% | -16.5% | +11.1% | +15.9% | -5.4% |

## 2. Crypto (BTC + ETH, long/flat, 0.1% per side, 2019–2026)

| | Sharpe | Annual return | Annual vol | Max DD |
|---|---|---|---|---|
| TSMOM 20 | 1.20 | 33% | 27% | -0.38 |
| TSMOM 60 | 1.26 | 38% | 29% | -0.40 |
| TSMOM 120 | 1.12 | 33% | 29% | -0.40 |
| TSMOM 250 | 0.92 | 27% | 31% | -0.48 |
| MA 10/50 | 1.22 | 36% | 28% | -0.35 |
| MA 20/100 | 1.14 | 33% | 29% | -0.34 |
| MA 50/200 | 0.69 | 17% | 30% | -0.53 |
| **Walk-forward** | **0.96** | 25% | 27% | -0.38 |
| Buy-and-hold (vol-weighted) | 0.85 | 30% | 40% | -0.62 |

- **Random baseline** for TSMOM 60 (hold 23 days, long/flat): median 0.65
  (5–95%: 0.24 to 1.02); 1% beat it. TSMOM 60 was chosen after seeing the
  table, so the walk-forward (0.96) is the honest figure; its picks switched
  between TSMOM 250, TSMOM 20 and MA 10/50.
- **Long/short** was worse (shorts lost in bull runs): best fixed 1.03,
  walk-forward 0.04.
- **All 10 coins** looked better (walk-forward 1.23) but is survivorship-biased:
  today's top coins are the survivors.

## 3. Stock indicators on futures (exploratory, prototype only)

Same 31 futures, long/short versions of the stock rules, vol-weighted,
2006–2026:

| | Sharpe, no costs | Sharpe, `cost_vol` 0.02 | Invested |
|---|---|---|---|
| Connors RSI-2 (200-day trend filter, exit on 5-day MA) | 0.62 | 0.06 | 23% |
| Connors RSI-2, no trend filter | 0.17 | -0.58 | 56% |
| RSI-14 30/70 | -0.10 | -0.34 | 26% |
| Stochastic 20/80 | -0.02 | -0.26 | 45% |
| Golden cross (MA 50/200) | 0.16 | 0.13 | 98% |
| TSMOM 250 (reference) | 0.48 | 0.41 | 98% |

By sector, with costs: Connors RSI-2 holds up only in **equity index (0.50)**
and **Treasury (0.45)** futures, and loses in agriculture (-0.61). Short-term
mean reversion in index futures matches the stock results, but the sector
split was chosen after seeing results (multiple testing). Not walk-forward
tested.

## 4. QuantConnect confirmation

QuantConnect research notebook (`research.ipynb` in the QuantConnect project),
with the `trend.py` functions pasted into a cell. Same code as notebook 07;
only the data source changes.

**Crypto (Coinbase via `qb.add_crypto`, from 2015-01 BTC / 2016-06 ETH):**

- QuantConnect stamps daily bars at their **end** (midnight UTC the next day);
  Yahoo labels them by the day they cover. Fix:
  `close.index = close.index.normalize() - pd.Timedelta(days=1)` (run once).
- After the shift, closes agree within ~0.1% on normal days (2.3% on the
  2020-03-12 crash day, exchange vs cross-exchange average).

| Sharpe, 2019–2026 | Yahoo | QuantConnect |
|---|---|---|
| TSMOM 20 / 60 / 120 / 250 | 1.20 / 1.26 / 1.12 / 0.92 | 1.15 / 1.25 / 1.06 / 0.89 |
| MA 10/50 / 50/200 | 1.22 / 0.69 | 1.20 / 0.67 |
| Buy-and-hold | 0.85 | 0.84 |
| Walk-forward | 0.96 | 1.15 |

Fixed rules agree within ~0.06. The walk-forward picked TSMOM 20 every
year on QuantConnect (longer ETH history changes the training windows), so
its result is fragile: call it 1.0–1.15. The robust finding is that every
lookback from 20 to 120 days beats buy-and-hold on Sharpe and drawdown.

**Roll-adjusted futures** (`qb.add_future`, `DataNormalizationMode.BACKWARDS_RATIO`,
`DataMappingMode.OPEN_INTEREST`, front contract), 9 markets, 2010–2026:

| Long-only annual return | Yahoo `=F` | QuantConnect |
|---|---|---|
| NG | -4.2% | -26.9% |
| CL | +5.3% | -2.7% |
| ZC | +2.2% | -1.3% |
| ES / NQ | 12.2% / 17.0% | 11.5% / 15.2% |
| ZN / ZB | -0.3% / -0.9% | +0.7% / +1.3% |
| 6E | -1.7% | -3.1% |
| GC (QuantConnect starts 2012-11) | 8.2% | 5.3% |

| Sharpe, same 9 markets | Yahoo | QuantConnect |
|---|---|---|
| Long-only | 0.63 | 0.34 |
| TSMOM 60 | 0.20 | 0.27 |
| TSMOM 120 | 0.50 | 0.51 |
| TSMOM 250 | 0.34 | 0.45 |

- The NG and CL gaps match the earlier ETF estimates (UNG, USO): Yahoo's
  missing roll cost was real and large.
- **Long-only futures on Yahoo were inflated** (0.63 vs 0.34).
- **The trend result holds on clean data, slightly better.** TSMOM shorts
  persistently falling, contango-heavy markets like NG and earns the roll
  instead of paying it. On roll-adjusted data trend beats long-only.
- Volatility is 16–17% vs 13% with 31 markets: fewer markets, less
  diversification.

## 5. LEAN backtest: BTC/ETH long/flat trend

QuantConnect project `main.py`, class `CryptoTrend` (event-driven version of
the research rule). Backtest 2019-01-01 → 2026-09-15, $10,000 start,
`BrokerageName.COINBASE`, `AccountType.CASH` (no shorting or leverage), daily
Coinbase bars.

- **The backtests end in September, not 2026-12-12.** QuantConnect holds back
  the most recent 90 days as out-of-sample (`outOfSampleDays: 90` in the
  results JSON's `algorithmConfiguration`), so the end date moves with the run
  date (2026-09-15 for runs on 12-14, 2026-09-21 for a run on 12-20). The 2026
  column below is year-to-date to mid-September.
- **Restart-safe live version** (`in_trend` rebuilt from holdings on the first
  bar, daily `self.log` in live mode only): the first 209 orders are identical
  to the ±5% band run; the one extra order and higher end equity ($92,967)
  come only from the 6 extra days of data. Behavior unchanged.

**Rules (frozen for paper trading):**

- Signal: 60-day momentum (`close / close 60 days ago − 1`) from `self.history`.
- **Band:** go in when momentum > +5%, go out when < −5%; in between, keep
  the previous state (`self.in_trend` dict, the event-driven version of `ffill`).
- Size: 40% annual vol target per coin (60-day EWMA, √365), divided by 2
  coins, capped at 50% of the portfolio.
- Skip trades smaller than 5% of the portfolio (exits always go through).
- `set_holdings` market orders once a day; benchmark BTC.

| | No band | ±5% band |
|---|---|---|
| Orders | 347 | 209 |
| Traded volume | $4.04M | $1.64M |
| **Total fees** | **$31,600** | **$12,900** |
| End equity | $72,300 | $83,700 |
| Annual return | 29.2% | 31.7% |
| Sharpe (LEAN, net of risk-free rate) | 1.11 | 1.18 |
| Max drawdown | -44.7% | -39.5% |
| Win rate | 47% | 70% |

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| No band | +58% | +90% | +63% | -33% | +49% | +35% | +13% | -4% |
| ±5% band | +71% | +49% | +66% | -29% | +53% | +50% | +20% | +3% |
| BTC | | +302% | +63% | -65% | +155% | +119% | -4% | -14% |

- **Fees:** LEAN's Coinbase model charged ~0.78% of traded value, about 8× the
  0.1% assumed in research. Without the band, fees ate ~37% of gross gains;
  93% of traded volume was entries and exits (the 60-day signal flipping
  around zero), only 7% resizing.
- **The band** cut traded volume and fees by 59% and improved return and
  drawdown, as research predicted. Research (Yahoo, cost 0.78%, 50% cap):
  Sharpe 0.96 → 1.15, entries 19.7 → 8.0 per year across both coins; at 0.1%
  cost the band also didn't hurt (1.29 → 1.31). ±5% was chosen after seeing
  that table, so treat it as a tuning choice; no further tuning on 2019–2026.
- **Trade-off:** the band enters rallies later (2020: +49% vs +90%) but
  avoids false starts. Long/flat still lost 29% in 2022 (each rally pulls it
  back in), about half of BTC's -65%.
- **vs BTC buy-and-hold:** lower total return in a 7-year bull run
  (information ratio -0.86), with max drawdown -40% vs about -77%.
- Event-driven gotcha: attributes used in `initialize` must be assigned before
  use (`self.in_trend` built from `self.symbols` failed when placed first).

**Paper-trading plan:** deploy with *QuantConnect Paper Trading* (needs a live
node; check plan limits) for 2–3 months to check mechanics: orders on the
right days, fills and fees vs backtest, restarts and data gaps. At ~8 entries
per year, judging performance needs a year or more. Before trading live,
compare venues: Coinbase retail fees (~0.78%) vs maker/limit orders, other
exchanges, or spot BTC/ETH ETFs (IBIT, ETHA) at a commission-free broker
(~0.25%/yr expense ratio, US market hours only).

## vectorbt vs pandas

The pandas engine runs the whole notebook in about a minute.

- **Smaller problem.** 31 markets × 7 signals here, vs 4,000–50,000 accounts in
  the S&P 500 tests.
- **No path dependence.** Positions depend only on prices, never on cash left,
  so the whole history is a few array operations.
- **vectorbt is still the right tool** when results depend on the account's
  own history: cash limits, stops and targets, partial fills, per-trade
  records.
- **What the pandas engine gives up:** whole contracts, margin and per-trade
  records. These matter for a small account: one micro E-mini is ~$30k notional.

## Lessons

- Audit new data before using it: the largest daily moves per market found bad
  ticks, a negative price and roll gaps in one table.
- Compare against a cleaner source (here ETFs) to size a data problem; roll
  cost turned out to be a bias, not just noise.
- Fit the cost model to the market: a flat percentage overcharged
  low-volatility markets by ~10×.
- Typo check: a misspelled dict key (`"shapre"`) surfaces as a `KeyError`
  far from where it was made; restart the kernel after editing a module.

## Next ideas

1. **Done (section 4):** crypto and roll-adjusted futures confirmed on
   QuantConnect data. LEAN algorithm for BTC/ETH long/flat trend backtested
   (section 5); next: paper trade with the frozen rules, then an ETF version. Later: the futures overlay with whole
   micro contracts at a realistic account size.
2. **Ensemble of lookbacks** (120 + 250) and weekly rebalancing to cut turnover.
3. **Connors RSI-2 on equity index and Treasury futures:** walk-forward and
   random baseline before trusting the sector result.
4. **Crypto:** survivorship-free coin universe (coins ranked by market cap at
   each date), and exchange-realistic costs and funding for shorts.
5. **Stops and targets** with vectorbt on the stock and crypto rules.
