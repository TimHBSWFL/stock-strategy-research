# region imports
from AlgorithmImports import *
import numpy as np

class CryptoTrend(QCAlgorithm):
    """Long/flat 60-day time-series momentum on BTC and ETH, volatility-targeted."""

    def initialize(self):
        self.set_start_date(2019, 1, 1)
        self.set_end_date(2026, 12, 12)
        self.set_account_currency("USD")
        self.set_cash(10_000)
        self.set_brokerage_model(BrokerageName.COINBASE, AccountType.CASH)

        self.symbols = [
            self.add_crypto(ticker, Resolution.DAILY, Market.COINBASE).symbol
            for ticker in ["BTCUSD", "ETHUSD"]
        ]

        self.set_benchmark(self.symbols[0])

        self.lookback = 60
        self.target_vol = 0.40
        self.max_weight = 0.50
        self.threshold = 0.05
        self.band = 0.05
        self.in_trend = None

    def on_data(self, data: Slice):
        if self.in_trend is None:
            self.in_trend = {s: self.portfolio[s].invested for s in self.symbols}

        hist = self.history(self.symbols, self.lookback + 61, Resolution.DAILY)
        if hist.empty:
            return
        close = hist["close"].unstack(level=0)
        returns = close.pct_change()

        momentum = close.iloc[-1] / close.iloc[-1 - self.lookback] - 1
        vol = returns.ewm(span=60, min_periods=60).std().iloc[-1] * np.sqrt(365)

        total = self.portfolio.total_portfolio_value
        for symbol in self.symbols:
            if momentum[symbol] > self.band:
                self.in_trend[symbol] = True
            elif momentum[symbol] < -self.band:
                self.in_trend[symbol] = False

            if self.in_trend[symbol] and vol[symbol] > 0:
                target = min(self.target_vol / vol[symbol] / len(self.symbols),
                self.max_weight)
            else:
                target = 0.0

            current = self.portfolio[symbol].holdings_value / total
            if abs(target - current) > self.threshold or (target == 0 and current > 0):
                self.set_holdings(symbol, target)

            self.plot("Weights", str(symbol), target)

            if self.live_mode:
                self.log(f"{symbol.value} mom {momentum[symbol]:+.3f} vol {vol[symbol]:.2f} "
                         f"in_trend {self.in_trend[symbol]} target {target:.3f} current {current:.3f}")
