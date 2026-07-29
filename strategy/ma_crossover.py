"""Moving-average crossover strategy — emits BUY/SELL/HOLD signals.

Compares a fast SMA to a slow SMA over the last two candles.
When the fast crosses above the slow, it's a BUY. Below, SELL.
No crossover means HOLD.

This module only produces signals — it does NOT place trades.
A future runner will map signals to risk_guard.open_market_order().
"""

import logging
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from data.indicators import add_sma

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Signal:
    """Outcome of a strategy evaluation on one candle."""
    signal: str       # "BUY", "SELL", or "HOLD"
    fast_ma: float    # current fast MA value
    slow_ma: float    # current slow MA value
    timestamp: datetime  # candle timestamp that triggered the signal


class MACrossoverStrategy:
    """Simple dual-SMA crossover strategy.

    Evaluates the last two bars of a DataFrame to detect crossovers:
    - Fast MA crosses above slow MA → BUY
    - Fast MA crosses below slow MA → SELL
    - No crossover → HOLD
    """

    def __init__(self, fast_period: int = 20, slow_period: int = 50):
        self.fast_period = fast_period
        self.slow_period = slow_period

    def evaluate(self, df: pd.DataFrame) -> Signal:
        """Evaluate the latest candle for a crossover signal.

        Expects a DataFrame with at least a 'close' column. SMA columns
        are computed automatically if not already present.

        Args:
            df: Candle data with at least slow_period + 1 rows.

        Returns:
            A Signal indicating BUY, SELL, or HOLD.

        Raises:
            ValueError: If the DataFrame has too few rows or contains
                NaN values in the MA columns for the last two bars.
        """
        min_rows = self.slow_period + 1
        if len(df) < min_rows:
            raise ValueError(
                f"Need at least {min_rows} rows for crossover detection "
                f"(slow_period={self.slow_period} + 1), got {len(df)}"
            )

        fast_col = f"sma_{self.fast_period}"
        slow_col = f"sma_{self.slow_period}"

        # Compute SMAs if the columns don't exist yet
        if fast_col not in df.columns or slow_col not in df.columns:
            add_sma(df, periods=[self.fast_period, self.slow_period])

        # Grab the last two rows for crossover comparison
        prev = df.iloc[-2]
        curr = df.iloc[-1]

        prev_fast = prev[fast_col]
        prev_slow = prev[slow_col]
        curr_fast = curr[fast_col]
        curr_slow = curr[slow_col]

        # Check for NaN — can happen during the MA warmup period
        values = [prev_fast, prev_slow, curr_fast, curr_slow]
        if any(pd.isna(v) for v in values):
            raise ValueError(
                "MA values contain NaN for the last two bars — not enough "
                "data for the warmup period"
            )

        # Determine crossover
        timestamp = curr.get("time", curr.name)

        if prev_fast <= prev_slow and curr_fast > curr_slow:
            sig = Signal(
                signal="BUY",
                fast_ma=curr_fast,
                slow_ma=curr_slow,
                timestamp=timestamp,
            )
            logger.info(
                "MA crossover BUY signal: fast=%.5f crossed above slow=%.5f "
                "at %s",
                curr_fast, curr_slow, timestamp,
            )
        elif prev_fast >= prev_slow and curr_fast < curr_slow:
            sig = Signal(
                signal="SELL",
                fast_ma=curr_fast,
                slow_ma=curr_slow,
                timestamp=timestamp,
            )
            logger.info(
                "MA crossover SELL signal: fast=%.5f crossed below slow=%.5f "
                "at %s",
                curr_fast, curr_slow, timestamp,
            )
        else:
            sig = Signal(
                signal="HOLD",
                fast_ma=curr_fast,
                slow_ma=curr_slow,
                timestamp=timestamp,
            )
            logger.debug(
                "MA crossover HOLD: fast=%.5f slow=%.5f at %s",
                curr_fast, curr_slow, timestamp,
            )

        return sig
