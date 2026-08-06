"""Trade simulator — replays signals against historical candle data.

Given a list of signals and their corresponding candle data, simulates
opening and closing positions as if trading live. Supports optional
stop-loss and take-profit exits using intrabar high/low prices.

Produces a list of SimulatedTrade records for performance analysis.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple

from strategy.ma_crossover import Signal

# Direction constants matching order_executor / signal_executor
_BUY = 0
_SELL = 1

_SIGNAL_TO_DIRECTION = {"BUY": _BUY, "SELL": _SELL}


class CandleBar(NamedTuple):
    """OHLC data for a single candle, decoupled from pandas."""

    open: float
    high: float
    low: float
    close: float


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
    close_reason: str = "signal"  # "signal", "stop_loss", "take_profit", "forced"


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
    """Simulates trades from a sequence of signals and candle data.

    Args:
        volume: Position size for every trade. Must be > 0.
        point_value: Multiplier converting price delta to currency.
            Default 1.0 gives P&L in raw price terms. Pass 100000
            for standard forex lot USD P&L.
        stop_loss: Fixed price distance for stop-loss. E.g., 0.0050
            means 50 pips. None disables stop-loss.
        take_profit: Fixed price distance for take-profit. None
            disables take-profit.
        spread: Bid-ask spread as a price distance (e.g., 0.00020
            for 2 pips on a 5-decimal pair). Deducted as a flat cost
            from each trade's profit. Also covers slippage when set
            slightly above the broker's quoted spread. Default 0.0.
        commission_per_lot: Round-trip commission per standard lot
            in account currency (e.g., 7.0 for $7/lot). Scaled by
            volume. Default 0.0.
    """

    def __init__(self, volume: float, point_value: float = 1.0,
                 stop_loss: float | None = None,
                 take_profit: float | None = None,
                 spread: float = 0.0,
                 commission_per_lot: float = 0.0):
        if volume <= 0:
            raise ValueError(f"volume must be > 0, got {volume}")
        if point_value <= 0:
            raise ValueError(f"point_value must be > 0, got {point_value}")
        if stop_loss is not None and stop_loss <= 0:
            raise ValueError(f"stop_loss must be > 0, got {stop_loss}")
        if take_profit is not None and take_profit <= 0:
            raise ValueError(f"take_profit must be > 0, got {take_profit}")
        if spread < 0:
            raise ValueError(f"spread must be >= 0, got {spread}")
        if commission_per_lot < 0:
            raise ValueError(
                f"commission_per_lot must be >= 0, got {commission_per_lot}"
            )
        self._volume = volume
        self._point_value = point_value
        self._stop_loss = stop_loss
        self._take_profit = take_profit
        self._spread = spread
        self._commission_per_lot = commission_per_lot

    def _make_trade(self, position: _OpenPosition, exit_price: float,
                    exit_time: datetime, reason: str) -> SimulatedTrade:
        """Build a SimulatedTrade from an open position and exit info.

        Subtracts transaction costs (spread + commission) from raw profit.
        """
        raw_profit = _calculate_profit(
            position.direction, position.open_price, exit_price,
            position.volume, self._point_value,
        )
        # Spread cost: spread * volume * point_value (paid once per trade)
        # Commission: commission_per_lot * volume (round-trip, scaled by lot size)
        cost = (self._spread * position.volume * self._point_value
                + self._commission_per_lot * position.volume)
        profit = raw_profit - cost

        return SimulatedTrade(
            direction=position.direction,
            volume=position.volume,
            open_price=position.open_price,
            open_time=position.open_time,
            close_price=exit_price,
            close_time=exit_time,
            profit=profit,
            close_reason=reason,
        )

    def _check_sl_tp(
        self,
        position: _OpenPosition,
        sorted_timestamps: list[datetime],
        candle_ohlc: dict[datetime, CandleBar],
        start_idx: int,
        end_idx: int,
    ) -> SimulatedTrade | None:
        """Check candles for stop-loss or take-profit hits.

        Iterates candles from start_idx to end_idx (exclusive) in the
        sorted_timestamps list. Returns a SimulatedTrade if SL/TP is
        triggered, or None if the position survives.

        When both SL and TP are hit on the same candle, the candle
        open price is used as a directional hint. If the open has
        gapped through a level, that level was hit. Otherwise, SL
        wins (pessimistic default).

        Gap-through fills: when price gaps past SL/TP, the exit price
        is the candle open (worse than SL for stops, better than TP
        for takes).
        """
        sl = self._stop_loss
        tp = self._take_profit

        # Compute SL/TP price levels
        if position.direction == _BUY:
            sl_level = position.open_price - sl if sl is not None else None
            tp_level = position.open_price + tp if tp is not None else None
        else:
            sl_level = position.open_price + sl if sl is not None else None
            tp_level = position.open_price - tp if tp is not None else None

        for i in range(start_idx, end_idx):
            ts = sorted_timestamps[i]
            bar = candle_ohlc[ts]

            sl_hit = False
            tp_hit = False

            if position.direction == _BUY:
                if sl_level is not None and bar.low <= sl_level:
                    sl_hit = True
                if tp_level is not None and bar.high >= tp_level:
                    tp_hit = True
            else:
                if sl_level is not None and bar.high >= sl_level:
                    sl_hit = True
                if tp_level is not None and bar.low <= tp_level:
                    tp_hit = True

            # Disambiguate same-candle hits using open price
            if sl_hit and tp_hit:
                if position.direction == _BUY:
                    if bar.open <= sl_level:
                        tp_hit = False  # gapped through SL
                    elif bar.open >= tp_level:
                        sl_hit = False  # gapped through TP
                    else:
                        tp_hit = False  # ambiguous → SL wins (pessimistic)
                else:
                    if bar.open >= sl_level:
                        tp_hit = False  # gapped through SL
                    elif bar.open <= tp_level:
                        sl_hit = False  # gapped through TP
                    else:
                        tp_hit = False  # ambiguous → SL wins (pessimistic)

            if sl_hit:
                # Gap-through: fill at open if it's worse than SL level
                if position.direction == _BUY:
                    exit_price = min(sl_level, bar.open)
                else:
                    exit_price = max(sl_level, bar.open)
                return self._make_trade(position, exit_price, ts, "stop_loss")

            if tp_hit:
                # Gap-through: fill at open if it's better than TP level
                if position.direction == _BUY:
                    exit_price = max(tp_level, bar.open)
                else:
                    exit_price = min(tp_level, bar.open)
                return self._make_trade(position, exit_price, ts, "take_profit")

        return None

    def run(self, signals: list[Signal], candle_closes: dict[datetime, float],
            end_price: float, end_time: datetime,
            candle_ohlc: dict[datetime, CandleBar] | None = None,
            ) -> list[SimulatedTrade]:
        """Simulate trades from signals against candle data.

        Args:
            signals: Chronologically ordered BUY/SELL signals from
                SignalRunner.scan().
            candle_closes: Mapping of candle timestamps to close prices.
                Built from CandleStore.load() DataFrame.
            end_price: Close price of the last candle — used to force-close
                any open position at the end.
            end_time: Timestamp of the last candle.
            candle_ohlc: Mapping of candle timestamps to CandleBar OHLC
                data. Required when stop_loss or take_profit is set.

        Returns:
            List of completed SimulatedTrade records.

        Raises:
            KeyError: If a signal timestamp is not found in candle_closes.
            ValueError: If SL/TP is set but candle_ohlc is not provided.
        """
        sl_tp_enabled = self._stop_loss is not None or self._take_profit is not None

        if sl_tp_enabled and candle_ohlc is None:
            raise ValueError(
                "candle_ohlc is required when stop_loss or take_profit is set"
            )

        if not signals:
            return []

        # Build sorted timestamp index for SL/TP scanning
        sorted_timestamps: list[datetime] = []
        ts_to_idx: dict[datetime, int] = {}
        if sl_tp_enabled:
            sorted_timestamps = sorted(candle_ohlc.keys())
            ts_to_idx = {ts: i for i, ts in enumerate(sorted_timestamps)}

        trades: list[SimulatedTrade] = []
        position: _OpenPosition | None = None

        for signal in signals:
            direction = _SIGNAL_TO_DIRECTION[signal.signal]
            close_price = candle_closes[signal.timestamp]

            # Check SL/TP on candles between position open and this signal
            if position is not None and sl_tp_enabled:
                start_idx = ts_to_idx[position.open_time] + 1
                end_idx = ts_to_idx[signal.timestamp] + 1  # inclusive of signal candle
                sl_tp_trade = self._check_sl_tp(
                    position, sorted_timestamps, candle_ohlc,
                    start_idx, end_idx,
                )
                if sl_tp_trade is not None:
                    trades.append(sl_tp_trade)
                    position = None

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
                trades.append(self._make_trade(
                    position, close_price, signal.timestamp, "signal",
                ))
                position = _OpenPosition(
                    direction=direction,
                    volume=self._volume,
                    open_price=close_price,
                    open_time=signal.timestamp,
                )

        # After all signals — check remaining candles for SL/TP
        if position is not None and sl_tp_enabled:
            start_idx = ts_to_idx[position.open_time] + 1
            end_idx = len(sorted_timestamps)
            sl_tp_trade = self._check_sl_tp(
                position, sorted_timestamps, candle_ohlc,
                start_idx, end_idx,
            )
            if sl_tp_trade is not None:
                trades.append(sl_tp_trade)
                position = None

        # Force-close any remaining open position at end
        if position is not None:
            trades.append(self._make_trade(
                position, end_price, end_time, "forced",
            ))

        return trades
