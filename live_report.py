"""Generate a performance report from the live trade ledger.

Reads TradeStore (SQLite), converts closed TradeRecords to SimulatedTrades,
and produces the same BacktestReport / _print_report output used by the
backtester. This lets you compare live results against backtest expectations.

Note: LoggingOrderExecutor records profit=0.0, so profit is recomputed from
open/close prices here.

Usage:
    python live_report.py [--db PATH] [--config CONFIG] [--point-value FLOAT]
                          [--symbol SYMBOL]
"""

import argparse
from datetime import datetime

from backtest.report import BacktestReport, build_report
from backtest.simulator import SimulatedTrade
from config_loader import load_config
from engine.trade_store import TradeRecord, TradeStore


def _trade_record_to_simulated(
    record: TradeRecord, point_value: float,
) -> SimulatedTrade | None:
    """Convert a closed TradeRecord to a SimulatedTrade.

    Returns None for open trades (no close_price/close_time).
    Recomputes profit from prices since the trade store records 0.0.
    """
    if record.close_price is None or record.close_time is None:
        return None

    diff = record.close_price - record.open_price
    if record.order_type == 1:  # SELL
        diff = -diff
    profit = diff * record.volume * point_value

    return SimulatedTrade(
        direction=record.order_type,
        volume=record.volume,
        open_price=record.open_price,
        open_time=datetime.fromisoformat(record.open_time),
        close_price=record.close_price,
        close_time=datetime.fromisoformat(record.close_time),
        profit=profit,
        close_reason="signal",  # TradeRecord doesn't track close reason
    )


def run_live_report(
    db_path: str | None = None,
    config_path: str = "config.yaml",
    point_value: float = 1.0,
    symbol: str | None = None,
) -> BacktestReport | None:
    """Build a BacktestReport from the live trade ledger.

    Args:
        db_path: Path to the TradeStore SQLite file. None uses default.
        config_path: YAML config for strategy params.
        point_value: P&L multiplier (default 1.0 = raw price terms).
        symbol: Filter to this symbol. None uses first in config.

    Returns:
        A BacktestReport, or None if no closed trades exist.
    """
    config = load_config(config_path)
    strat_cfg = config["strategy"]

    if symbol is None:
        symbol = strat_cfg["symbols"][0]

    store = TradeStore(db_path)
    try:
        all_records = store.get_all_trades()
    finally:
        store.close()

    # Filter to symbol and closed trades
    closed_records = [
        r for r in all_records
        if r.symbol == symbol and r.close_time is not None
    ]

    if not closed_records:
        return None

    trades = []
    for record in closed_records:
        sim = _trade_record_to_simulated(record, point_value)
        if sim is not None:
            trades.append(sim)

    if not trades:
        return None

    return build_report(
        trades=trades,
        symbol=symbol,
        timeframe=strat_cfg["timeframe"],
        start=trades[0].open_time,
        end=trades[-1].close_time,
        fast_period=strat_cfg["fast_period"],
        slow_period=strat_cfg["slow_period"],
        volume=strat_cfg["volume"],
        point_value=point_value,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a performance report from the live trade ledger.",
    )
    parser.add_argument(
        "--db", default=None,
        help="Path to TradeStore SQLite file (default: trades.db in project root)",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--point-value", type=float, default=1.0,
        help="P&L multiplier (default: 1.0 = raw price terms)",
    )
    parser.add_argument(
        "--symbol", default=None,
        help="Filter to this symbol (default: first in config)",
    )

    args = parser.parse_args()

    report = run_live_report(
        db_path=args.db,
        config_path=args.config,
        point_value=args.point_value,
        symbol=args.symbol,
    )

    if report is None:
        print("No closed trades found.")
        return

    # Reuse the backtest CLI's report printer
    from backtest.__main__ import _print_report

    print()
    print("  LIVE TRADE PERFORMANCE REPORT")
    print()
    _print_report(report)


if __name__ == "__main__":
    main()
