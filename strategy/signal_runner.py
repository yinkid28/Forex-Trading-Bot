"""Signal runner — feeds stored candle data into a strategy for evaluation.

Bridges the candle store and the MA crossover strategy so signals can be
watched and sanity-checked before wiring to execution.

Three modes:
- scan(): historical signal scan over a date range
- latest(): evaluate the most recent bar
- watch(): live monitoring loop that polls the store
"""

import logging
import threading
from datetime import datetime

import pandas as pd

from data.candle_store import CandleStore
from data.indicators import add_sma
from strategy.ma_crossover import MACrossoverStrategy, Signal

logger = logging.getLogger(__name__)


class SignalRunner:
    """Runs a strategy against stored candle data.

    Wraps a CandleStore and MACrossoverStrategy together so callers
    don't need to manually load data and call evaluate().
    """

    def __init__(
        self,
        store: CandleStore,
        strategy: MACrossoverStrategy,
        symbol: str,
        timeframe: str,
    ):
        self.store = store
        self.strategy = strategy
        self.symbol = symbol
        self.timeframe = timeframe

    def scan(
        self,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> list[Signal]:
        """Scan historical data for BUY/SELL crossover signals.

        Computes SMAs once on the full DataFrame, then iterates through
        consecutive row pairs checking for crossovers inline. This avoids
        the O(n^2) cost of calling evaluate() per slice.

        NOTE: The 4-line crossover comparison here duplicates logic from
        MACrossoverStrategy.evaluate(). This is intentional — computing
        SMAs once and scanning is O(n) vs O(n^2) for per-slice evaluation.

        Args:
            start: Only scan candles at or after this time.
            end: Only scan candles at or before this time.

        Returns:
            List of BUY/SELL signals in chronological order.
            Returns [] if data is insufficient (not an error).
        """
        df = self.store.load(self.symbol, self.timeframe, start=start, end=end)

        min_rows = self.strategy.slow_period + 1
        if len(df) < min_rows:
            return []

        fast_col = f"sma_{self.strategy.fast_period}"
        slow_col = f"sma_{self.strategy.slow_period}"

        # Compute SMAs once on the full DataFrame
        add_sma(df, periods=[self.strategy.fast_period, self.strategy.slow_period])

        signals: list[Signal] = []

        # Iterate consecutive pairs starting from the first row where both
        # SMAs are valid (index slow_period onward).
        for i in range(self.strategy.slow_period, len(df)):
            prev = df.iloc[i - 1]
            curr = df.iloc[i]

            prev_fast = prev[fast_col]
            prev_slow = prev[slow_col]
            curr_fast = curr[fast_col]
            curr_slow = curr[slow_col]

            if any(pd.isna(v) for v in [prev_fast, prev_slow, curr_fast, curr_slow]):
                continue

            timestamp = curr.name  # DatetimeIndex value

            if prev_fast <= prev_slow and curr_fast > curr_slow:
                signals.append(Signal(
                    signal="BUY",
                    fast_ma=curr_fast,
                    slow_ma=curr_slow,
                    timestamp=timestamp,
                ))
            elif prev_fast >= prev_slow and curr_fast < curr_slow:
                signals.append(Signal(
                    signal="SELL",
                    fast_ma=curr_fast,
                    slow_ma=curr_slow,
                    timestamp=timestamp,
                ))

        return signals

    def latest(self) -> Signal:
        """Evaluate the most recent bar for a signal.

        Loads candles from the store and delegates to strategy.evaluate().
        Requires at least slow_period + 1 rows of data.

        Returns:
            A Signal (BUY, SELL, or HOLD).

        Raises:
            ValueError: If not enough data is available.
        """
        df = self.store.load(self.symbol, self.timeframe)

        if df.empty:
            raise ValueError(
                f"No data in store for {self.symbol} {self.timeframe}"
            )

        return self.strategy.evaluate(df)

    def watch(
        self,
        interval: int = 60,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Poll the store for new candles and log signals.

        Runs in a loop, checking for new candles every `interval` seconds.
        Only logs when a new candle appears (compares timestamps).
        BUY/SELL at INFO, HOLD at DEBUG (matches ma_crossover.py convention).

        Stops on KeyboardInterrupt or when stop_event is set.

        Args:
            interval: Seconds between polls.
            stop_event: Optional threading.Event to signal shutdown.
        """
        if stop_event is None:
            stop_event = threading.Event()

        last_seen_ts = None
        logger.info(
            "Watching %s %s every %ds (Ctrl+C to stop)...",
            self.symbol, self.timeframe, interval,
        )

        try:
            while not stop_event.is_set():
                try:
                    sig = self.latest()
                except ValueError as exc:
                    logger.debug("Skipping tick: %s", exc)
                    stop_event.wait(interval)
                    continue

                # Only log when a new candle appears
                if sig.timestamp != last_seen_ts:
                    last_seen_ts = sig.timestamp
                    if sig.signal in ("BUY", "SELL"):
                        logger.info(
                            "%s signal on %s %s at %s — fast=%.5f slow=%.5f",
                            sig.signal, self.symbol, self.timeframe,
                            sig.timestamp, sig.fast_ma, sig.slow_ma,
                        )
                    else:
                        logger.debug(
                            "HOLD on %s %s at %s — fast=%.5f slow=%.5f",
                            self.symbol, self.timeframe,
                            sig.timestamp, sig.fast_ma, sig.slow_ma,
                        )

                stop_event.wait(interval)
        except KeyboardInterrupt:
            logger.info("Watch interrupted — stopping.")
