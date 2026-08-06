"""Backtest performance report — computes metrics from simulated trades.

Produces a BacktestReport with P&L stats, win rate, max drawdown,
profit factor, and an equity curve. All metrics are computed in a
single O(n) pass over the trade list.
"""

from dataclasses import dataclass
from datetime import datetime

from backtest.simulator import SimulatedTrade


@dataclass(frozen=True)
class EquityPoint:
    """One point on the equity curve (cumulative realized P&L at trade close)."""

    timestamp: datetime
    cumulative_pnl: float


@dataclass(frozen=True)
class BacktestReport:
    """Complete performance summary of a backtest run."""

    # Identification
    symbol: str
    timeframe: str
    start: datetime
    end: datetime

    # Strategy params
    fast_period: int
    slow_period: int
    volume: float
    point_value: float

    # Trade counts
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float           # 0.0 if no trades

    # P&L
    total_pnl: float
    average_pnl: float        # 0.0 if no trades
    largest_win: float         # 0.0 if no winning trades
    largest_loss: float        # 0.0 if no losing trades
    gross_wins: float
    gross_losses: float
    profit_factor: float       # inf if no losses, 0.0 if no wins or no trades

    # Risk
    max_drawdown: float        # peak-to-trough of realized cumulative P&L (positive number)

    # Close reason counts (sum to total_trades)
    signal_closes: int
    sl_closes: int
    tp_closes: int
    forced_closes: int

    # Data
    equity_curve: list[EquityPoint]
    trades: list[SimulatedTrade]

    # Buy-and-hold benchmark (None when start/end prices not provided)
    bah_pnl: float | None = None
    bah_return: float | None = None
    excess_pnl: float | None = None


def build_report(
    trades: list[SimulatedTrade],
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    fast_period: int,
    slow_period: int,
    volume: float,
    point_value: float,
    *,
    start_price: float | None = None,
    end_price: float | None = None,
) -> BacktestReport:
    """Build a BacktestReport from a list of simulated trades.

    Handles empty trade lists gracefully (all zeros/defaults).
    Computes equity curve and max drawdown in a single O(n) pass.
    """
    # Buy-and-hold benchmark (computed regardless of trade count)
    bah_pnl = bah_return = excess_pnl = None
    if start_price is not None and end_price is not None and start_price != 0:
        bah_pnl = (end_price - start_price) * volume * point_value
        bah_return = (end_price - start_price) / start_price

    if not trades:
        if bah_pnl is not None:
            excess_pnl = 0.0 - bah_pnl
        return BacktestReport(
            symbol=symbol, timeframe=timeframe, start=start, end=end,
            fast_period=fast_period, slow_period=slow_period,
            volume=volume, point_value=point_value,
            total_trades=0, winning_trades=0, losing_trades=0, win_rate=0.0,
            total_pnl=0.0, average_pnl=0.0, largest_win=0.0, largest_loss=0.0,
            gross_wins=0.0, gross_losses=0.0, profit_factor=0.0,
            max_drawdown=0.0,
            signal_closes=0, sl_closes=0, tp_closes=0, forced_closes=0,
            equity_curve=[], trades=[],
            bah_pnl=bah_pnl, bah_return=bah_return, excess_pnl=excess_pnl,
        )

    # Single pass: accumulate all metrics
    winning_trades = 0
    losing_trades = 0
    gross_wins = 0.0
    gross_losses = 0.0
    largest_win = 0.0
    largest_loss = 0.0

    signal_closes = 0
    sl_closes = 0
    tp_closes = 0
    forced_closes = 0

    cumulative_pnl = 0.0
    peak_pnl = 0.0
    max_drawdown = 0.0
    equity_curve: list[EquityPoint] = []

    for trade in trades:
        if trade.profit > 0:
            winning_trades += 1
            gross_wins += trade.profit
            if trade.profit > largest_win:
                largest_win = trade.profit
        elif trade.profit < 0:
            losing_trades += 1
            gross_losses += trade.profit  # negative
            if trade.profit < largest_loss:
                largest_loss = trade.profit

        reason = trade.close_reason
        if reason == "signal":
            signal_closes += 1
        elif reason == "stop_loss":
            sl_closes += 1
        elif reason == "take_profit":
            tp_closes += 1
        elif reason == "forced":
            forced_closes += 1

        cumulative_pnl += trade.profit
        equity_curve.append(EquityPoint(
            timestamp=trade.close_time,
            cumulative_pnl=cumulative_pnl,
        ))

        if cumulative_pnl > peak_pnl:
            peak_pnl = cumulative_pnl
        drawdown = peak_pnl - cumulative_pnl
        if drawdown > max_drawdown:
            max_drawdown = drawdown

    total_trades = len(trades)
    total_pnl = cumulative_pnl

    win_rate = winning_trades / total_trades
    average_pnl = total_pnl / total_trades

    if gross_wins == 0.0:
        profit_factor = 0.0
    elif gross_losses == 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = gross_wins / abs(gross_losses)

    if bah_pnl is not None:
        excess_pnl = total_pnl - bah_pnl

    return BacktestReport(
        symbol=symbol, timeframe=timeframe, start=start, end=end,
        fast_period=fast_period, slow_period=slow_period,
        volume=volume, point_value=point_value,
        total_trades=total_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        win_rate=win_rate,
        total_pnl=total_pnl,
        average_pnl=average_pnl,
        largest_win=largest_win,
        largest_loss=largest_loss,
        gross_wins=gross_wins,
        gross_losses=gross_losses,
        profit_factor=profit_factor,
        max_drawdown=max_drawdown,
        signal_closes=signal_closes,
        sl_closes=sl_closes,
        tp_closes=tp_closes,
        forced_closes=forced_closes,
        equity_curve=equity_curve,
        trades=trades,
        bah_pnl=bah_pnl,
        bah_return=bah_return,
        excess_pnl=excess_pnl,
    )
