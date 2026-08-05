"""CLI entry point for the backtesting engine.

Usage:
    python -m backtest [--config CONFIG] [--start DATE] [--end DATE]
                       [--symbol SYMBOL] [--point-value FLOAT]

Loads config from YAML, replays signals from CandleStore data through
the TradeSimulator, and prints a performance report.
"""

import argparse
import sys
from datetime import datetime

from backtest.report import BacktestReport, build_report
from backtest.simulator import TradeSimulator
from config_loader import load_config
from data.candle_store import CandleStore
from strategy.ma_crossover import MACrossoverStrategy
from strategy.signal_runner import SignalRunner


def run_backtest(
    config_path: str,
    start: str,
    end: str,
    symbol: str | None = None,
    point_value: float = 1.0,
) -> BacktestReport:
    """Run a backtest and return a BacktestReport.

    Args:
        config_path: Path to YAML config file.
        start: Start date (ISO format string).
        end: End date (ISO format string).
        symbol: Trading symbol. Defaults to first symbol in config.
        point_value: Multiplier for P&L. Default 1.0 = raw price terms.

    Returns:
        A BacktestReport with all metrics and trade data.
    """
    config = load_config(config_path)
    strat_cfg = config["strategy"]

    fast_period = strat_cfg["fast_period"]
    slow_period = strat_cfg["slow_period"]
    timeframe = strat_cfg["timeframe"]
    volume = strat_cfg["volume"]

    if symbol is None:
        symbol = strat_cfg["symbols"][0]

    strategy = MACrossoverStrategy(fast_period=fast_period, slow_period=slow_period)
    store = CandleStore()

    try:
        # Load candle data
        df = store.load(symbol, timeframe, start=start, end=end)

        if df.empty:
            return build_report(
                trades=[], symbol=symbol, timeframe=timeframe,
                start=datetime.fromisoformat(start),
                end=datetime.fromisoformat(end),
                fast_period=fast_period, slow_period=slow_period,
                volume=volume, point_value=point_value,
            )

        # Generate signals via SignalRunner
        runner = SignalRunner(store, strategy, symbol, timeframe)
        signals = runner.scan(start=start, end=end)

        # Build candle_closes dict from DataFrame
        candle_closes = {ts: row["close"] for ts, row in df.iterrows()}

        # Determine end price/time from last candle
        end_price = df.iloc[-1]["close"]
        end_time = df.index[-1]

        # Simulate trades
        simulator = TradeSimulator(volume=volume, point_value=point_value)
        trades = simulator.run(signals, candle_closes, end_price, end_time)

        return build_report(
            trades=trades, symbol=symbol, timeframe=timeframe,
            start=df.index[0], end=df.index[-1],
            fast_period=fast_period, slow_period=slow_period,
            volume=volume, point_value=point_value,
        )
    finally:
        store.close()


def _print_report(report: BacktestReport) -> None:
    """Print a formatted backtest report to stdout."""
    print("=" * 60)
    print("BACKTEST REPORT")
    print("=" * 60)
    print(f"Symbol:       {report.symbol}")
    print(f"Timeframe:    {report.timeframe}")
    print(f"Period:       {report.start} -> {report.end}")
    print(f"Strategy:     MA Crossover (fast={report.fast_period}, "
          f"slow={report.slow_period})")
    print(f"Volume:       {report.volume}")
    print(f"Point value:  {report.point_value}")
    print()

    print("-" * 40)
    print("PERFORMANCE METRICS")
    print("-" * 40)
    print(f"Total trades:   {report.total_trades}")
    print(f"Winning:        {report.winning_trades}")
    print(f"Losing:         {report.losing_trades}")
    print(f"Win rate:       {report.win_rate:.1%}")
    print()
    print(f"Total P&L:      {report.total_pnl:>12.2f}")
    print(f"Average P&L:    {report.average_pnl:>12.2f}")
    print(f"Largest win:    {report.largest_win:>12.2f}")
    print(f"Largest loss:   {report.largest_loss:>12.2f}")
    print(f"Gross wins:     {report.gross_wins:>12.2f}")
    print(f"Gross losses:   {report.gross_losses:>12.2f}")

    pf = "inf" if report.profit_factor == float("inf") else f"{report.profit_factor:.2f}"
    print(f"Profit factor:  {pf:>12}")
    print(f"Max drawdown:   {report.max_drawdown:>12.2f}")
    print()

    if report.trades:
        print("-" * 60)
        print("TRADES")
        print("-" * 60)
        print(f"{'#':>3}  {'Dir':>4}  {'Open':>10}  {'Close':>10}  "
              f"{'Profit':>10}  {'Open Time'}")
        for i, t in enumerate(report.trades, 1):
            direction = "BUY" if t.direction == 0 else "SELL"
            print(f"{i:>3}  {direction:>4}  {t.open_price:>10.5f}  "
                  f"{t.close_price:>10.5f}  {t.profit:>10.2f}  {t.open_time}")

    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a backtest on historical candle data.",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--start", required=True,
        help="Start date in ISO format (e.g. 2024-01-01)",
    )
    parser.add_argument(
        "--end", required=True,
        help="End date in ISO format (e.g. 2024-12-31)",
    )
    parser.add_argument(
        "--symbol", default=None,
        help="Trading symbol (default: first symbol in config)",
    )
    parser.add_argument(
        "--point-value", type=float, default=1.0,
        help="P&L multiplier (default: 1.0 = raw price terms)",
    )

    args = parser.parse_args()

    report = run_backtest(
        config_path=args.config,
        start=args.start,
        end=args.end,
        symbol=args.symbol,
        point_value=args.point_value,
    )

    _print_report(report)


if __name__ == "__main__":
    main()
