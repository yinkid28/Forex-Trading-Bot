"""Trade simulator — replays signals against historical close prices.

Given a list of signals and their corresponding candle close prices,
simulates opening and closing positions as if trading live. Produces a
list of SimulatedTrade records for performance analysis.

No spread, slippage, or commission — fills at candle close price.
"""

from dataclasses import dataclass
from datetime import datetime

from strategy.ma_crossover import Signal

# Direction constants matching order_executor / signal_executor
_BUY = 0
_SELL = 1

_SIGNAL_TO_DIRECTION = {"BUY": _BUY, "SELL": _SELL}


@dataclass(frozen=True)
class SimulatedTrade:
    """A completed (closed) simulated trade."""

    direction: int       # 0=BUY, 1=SELL
    volume: float
    open_price: float
    open_time: datetime
    close_price: float
    close_time: datetime
    profit: float        # (close - open) * volume * point_value for BUY, inverted for SELL


class _OpenPosition:
    """Mutable representation of an open position during simulation."""

    __slots__ = ("direction", "volume", "open_price", "open_time")

    def __init__(self, direction: int, volume: float, open_price: float,
                 open_time: datetime):
        self.direction = direction
        self.volume = volume
        self.open_price = open_price
        self.open_time = open_time


def _calculate_profit(direction: int, open_price: float, close_price: float,
                      volume: float, point_value: float) -> float:
    """Compute P&L for a closed trade.

    BUY:  (close - open) * volume * point_value
    SELL: (open - close) * volume * point_value
    """
    if direction == _BUY:
        return (close_price - open_price) * volume * point_value
    return (open_price - close_price) * volume * point_value


class TradeSimulator:
    """Simulates trades from a sequence of signals and candle close prices.

    Args:
        volume: Position size for every trade. Must be > 0.
        point_value: Multiplier converting price delta to currency.
            Default 1.0 gives P&L in raw price terms. Pass 100000
            for standard forex lot USD P&L.
    """

    def __init__(self, volume: float, point_value: float = 1.0):
        if volume <= 0:
            raise ValueError(f"volume must be > 0, got {volume}")
        if point_value <= 0:
            raise ValueError(f"point_value must be > 0, got {point_value}")
        self._volume = volume
        self._point_value = point_value

    def run(self, signals: list[Signal], candle_closes: dict[datetime, float],
            end_price: float, end_time: datetime) -> list[SimulatedTrade]:
        """Simulate trades from signals against candle close prices.

        Args:
            signals: Chronologically ordered BUY/SELL signals from
                SignalRunner.scan().
            candle_closes: Mapping of signal timestamps to close prices.
                Built from CandleStore.load() DataFrame.
            end_price: Close price of the last candle — used to force-close
                any open position at the end.
            end_time: Timestamp of the last candle.

        Returns:
            List of completed SimulatedTrade records.

        Raises:
            KeyError: If a signal timestamp is not found in candle_closes.
                Indicates a bug (mismatched data sources).
        """
        if not signals:
            return []

        trades: list[SimulatedTrade] = []
        position: _OpenPosition | None = None

        for signal in signals:
            direction = _SIGNAL_TO_DIRECTION[signal.signal]
            close_price = candle_closes[signal.timestamp]

            if position is None:
                # No position — open new
                position = _OpenPosition(
                    direction=direction,
                    volume=self._volume,
                    open_price=close_price,
                    open_time=signal.timestamp,
                )
            elif position.direction == direction:
                # Same direction — no-op
                continue
            else:
                # Opposite direction — close old, open new
                profit = _calculate_profit(
                    position.direction, position.open_price, close_price,
                    position.volume, self._point_value,
                )
                trades.append(SimulatedTrade(
                    direction=position.direction,
                    volume=position.volume,
                    open_price=position.open_price,
                    open_time=position.open_time,
                    close_price=close_price,
                    close_time=signal.timestamp,
                    profit=profit,
                ))
                position = _OpenPosition(
                    direction=direction,
                    volume=self._volume,
                    open_price=close_price,
                    open_time=signal.timestamp,
                )

        # Force-close any remaining open position at end
        if position is not None:
            profit = _calculate_profit(
                position.direction, position.open_price, end_price,
                position.volume, self._point_value,
            )
            trades.append(SimulatedTrade(
                direction=position.direction,
                volume=position.volume,
                open_price=position.open_price,
                open_time=position.open_time,
                close_price=end_price,
                close_time=end_time,
                profit=profit,
            ))

        return trades
