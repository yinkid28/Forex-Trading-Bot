"""CLI entry point — scan or watch strategy signals on stored candle data.

Usage:
    python run_signals.py scan [--config CONFIG] [--start DATE] [--end DATE]
    python run_signals.py watch [--config CONFIG] [--interval SECONDS]

Reads strategy config (symbol, timeframe, periods) from config.yaml.
Runs against the first symbol in config.strategy.symbols.
"""

import argparse
import logging
import sys

from config_loader import load_config
from data.candle_store import CandleStore
from strategy.ma_crossover import MACrossoverStrategy
from strategy.signal_runner import SignalRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


def _build_runner(config_path: str) -> tuple[SignalRunner, CandleStore]:
    """Build a SignalRunner from config. Returns (runner, store) so the
    caller can close the store when done."""
    cfg = load_config(config_path)
    strat_cfg = cfg["strategy"]

    fast = strat_cfg.get("fast_period", 20)
    slow = strat_cfg.get("slow_period", 50)
    timeframe = strat_cfg.get("timeframe", "H1")
    symbols = strat_cfg.get("symbols", ["EURUSD"])
    symbol = symbols[0]

    strategy = MACrossoverStrategy(fast_period=fast, slow_period=slow)
    store = CandleStore()
    runner = SignalRunner(store, strategy, symbol, timeframe)

    return runner, store


def cmd_scan(args: argparse.Namespace) -> None:
    """Run a historical signal scan and print results."""
    runner, store = _build_runner(args.config)

    try:
        signals = runner.scan(start=args.start, end=args.end)

        if not signals:
            print("No signals found.")
            return

        # Print header
        print(f"{'Timestamp':<28} {'Signal':<6} {'Fast MA':>12} {'Slow MA':>12}")
        print("-" * 60)

        for sig in signals:
            print(
                f"{str(sig.timestamp):<28} {sig.signal:<6} "
                f"{sig.fast_ma:>12.5f} {sig.slow_ma:>12.5f}"
            )

        print(f"\n{len(signals)} signal(s) found.")
    finally:
        store.close()


def cmd_watch(args: argparse.Namespace) -> None:
    """Run the live monitoring loop until Ctrl+C."""
    runner, store = _build_runner(args.config)

    try:
        runner.watch(interval=args.interval)
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan or watch MA crossover signals on stored candle data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- scan --
    scan_parser = subparsers.add_parser(
        "scan", help="Historical signal scan",
    )
    scan_parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    scan_parser.add_argument(
        "--start", default=None,
        help="Start date filter (ISO format, e.g. 2024-01-01)",
    )
    scan_parser.add_argument(
        "--end", default=None,
        help="End date filter (ISO format, e.g. 2024-12-31)",
    )

    # -- watch --
    watch_parser = subparsers.add_parser(
        "watch", help="Live signal monitoring loop",
    )
    watch_parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    watch_parser.add_argument(
        "--interval", type=int, default=60,
        help="Poll interval in seconds (default: 60)",
    )

    args = parser.parse_args()

    if args.command == "scan":
        cmd_scan(args)
    elif args.command == "watch":
        cmd_watch(args)


if __name__ == "__main__":
    main()
