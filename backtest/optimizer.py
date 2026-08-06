"""Grid search over MA crossover parameters.

Loads candle data once, precomputes all SMA periods once, then iterates
over every valid (fast, slow) pair to find the best-performing parameter
combination. Produces a sorted list of OptimizationResult summaries.

Usage:
    python -m backtest.optimizer --start 2024-01-01 --end 2024-12-31
"""

import argparse
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from backtest.report import build_report
from backtest.simulator import CandleBar, TradeSimulator
from config_loader import load_config
from data.candle_store import CandleStore
from data.indicators import add_sma
from strategy.ma_crossover import Signal


@dataclass(frozen=True)
class OptimizationResult:
    """Performance summary for one (fast_period, slow_period) combination."""

    fast_period: int
    slow_period: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float          # 0.0 if no trades
    total_pnl: float
    average_pnl: float       # 0.0 if no trades
    profit_factor: float     # inf if no losses, 0.0 if no wins or no trades
    max_drawdown: float      # positive number


_SORTABLE_METRICS = frozenset({
    "total_pnl", "win_rate", "profit_factor",
    "max_drawdown", "average_pnl", "total_trades",
})


def _scan_signals(
    df: pd.DataFrame,
    fast_period: int,
    slow_period: int,
) -> list[Signal]:
    """Scan precomputed SMA columns for crossover signals.

    Mirrors the crossover detection logic from SignalRunner.scan()
    but operates on SMA columns that are already present on the
    DataFrame. This avoids re-loading data and re-computing SMAs
    for each parameter combination.

    Args:
        df: DataFrame with DatetimeIndex and precomputed sma_{p} columns.
        fast_period: Fast MA period (column: sma_{fast_period}).
        slow_period: Slow MA period (column: sma_{slow_period}).

    Returns:
        List of BUY/SELL signals in chronological order.
    """
    fast_col = f"sma_{fast_period}"
    slow_col = f"sma_{slow_period}"

    if len(df) < slow_period + 1:
        return []

    signals: list[Signal] = []

    for i in range(slow_period, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]

        prev_fast = prev[fast_col]
        prev_slow = prev[slow_col]
        curr_fast = curr[fast_col]
        curr_slow = curr[slow_col]

        if any(pd.isna(v) for v in [prev_fast, prev_slow, curr_fast, curr_slow]):
            continue

        timestamp = curr.name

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


def run_optimization(
    config_path: str,
    start: str,
    end: str,
    fast_range: tuple[int, int, int],
    slow_range: tuple[int, int, int],
    symbol: str | None = None,
    point_value: float = 1.0,
    sort_by: str = "total_pnl",
    min_trades: int = 1,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    spread: float = 0.0,
    commission_per_lot: float = 0.0,
) -> tuple[list[OptimizationResult], float | None, float | None]:
    """Run a grid search over (fast_period, slow_period) combinations.

    Loads candle data once, precomputes all unique SMA periods, then
    iterates over every valid (fast, slow) pair where fast < slow.

    Args:
        config_path: Path to YAML config file.
        start: Start date (ISO format string).
        end: End date (ISO format string).
        fast_range: (start, end_inclusive, step) for fast MA periods.
        slow_range: (start, end_inclusive, step) for slow MA periods.
        symbol: Trading symbol. Defaults to first symbol in config.
        point_value: Multiplier for P&L. Default 1.0.
        sort_by: Metric to sort results by. Default "total_pnl".
        min_trades: Minimum trades to include in results. Default 1.
        stop_loss: Fixed price distance for stop-loss. None disables.
        take_profit: Fixed price distance for take-profit. None disables.
        spread: Bid-ask spread as price distance. Default 0.0.
        commission_per_lot: Round-trip commission per lot. Default 0.0.

    Returns:
        Tuple of (results, bah_pnl, bah_return) where results is a
        list of OptimizationResult sorted by sort_by (descending,
        except max_drawdown which sorts ascending). bah_pnl and
        bah_return are the buy-and-hold benchmark values (None if
        no data).

    Raises:
        ValueError: If sort_by is not a recognized metric name.
    """
    if sort_by not in _SORTABLE_METRICS:
        raise ValueError(
            f"sort_by must be one of {sorted(_SORTABLE_METRICS)}, "
            f"got {sort_by!r}"
        )

    config = load_config(config_path)
    strat_cfg = config["strategy"]
    volume = strat_cfg["volume"]
    timeframe = strat_cfg["timeframe"]

    if symbol is None:
        symbol = strat_cfg["symbols"][0]

    # Load candle data once
    store = CandleStore()
    try:
        df = store.load(symbol, timeframe, start=start, end=end)
    finally:
        store.close()

    if df.empty:
        return ([], None, None)

    # Build period lists and precompute all SMAs once
    fast_periods = list(range(fast_range[0], fast_range[1] + 1, fast_range[2]))
    slow_periods = list(range(slow_range[0], slow_range[1] + 1, slow_range[2]))
    all_periods = sorted(set(fast_periods + slow_periods))

    add_sma(df, periods=all_periods)

    # Precompute shared data once
    candle_closes = {ts: row["close"] for ts, row in df.iterrows()}
    end_price = df.iloc[-1]["close"]
    end_time = df.index[-1]
    start_time = df.index[0]

    # Build candle_ohlc for SL/TP simulation
    sl_tp_enabled = stop_loss is not None or take_profit is not None
    candle_ohlc = None
    if sl_tp_enabled:
        candle_ohlc = {
            ts: CandleBar(row["open"], row["high"], row["low"], row["close"])
            for ts, row in df.iterrows()
        }

    simulator = TradeSimulator(
        volume=volume, point_value=point_value,
        stop_loss=stop_loss, take_profit=take_profit,
        spread=spread, commission_per_lot=commission_per_lot,
    )

    # Iterate all valid (fast, slow) pairs
    results: list[OptimizationResult] = []

    for fast in fast_periods:
        for slow in slow_periods:
            if fast >= slow:
                continue

            signals = _scan_signals(df, fast, slow)
            trades = simulator.run(
                signals, candle_closes, end_price, end_time,
                candle_ohlc=candle_ohlc,
            )

            report = build_report(
                trades=trades,
                symbol=symbol,
                timeframe=timeframe,
                start=start_time,
                end=end_time,
                fast_period=fast,
                slow_period=slow,
                volume=volume,
                point_value=point_value,
            )

            results.append(OptimizationResult(
                fast_period=fast,
                slow_period=slow,
                total_trades=report.total_trades,
                winning_trades=report.winning_trades,
                losing_trades=report.losing_trades,
                win_rate=report.win_rate,
                total_pnl=report.total_pnl,
                average_pnl=report.average_pnl,
                profit_factor=report.profit_factor,
                max_drawdown=report.max_drawdown,
            ))

    # Filter and sort
    results = [r for r in results if r.total_trades >= min_trades]

    reverse = sort_by != "max_drawdown"
    results.sort(key=lambda r: getattr(r, sort_by), reverse=reverse)

    # Buy-and-hold benchmark (constant across the grid)
    start_price = df.iloc[0]["close"]
    bah_pnl = (end_price - start_price) * volume * point_value
    bah_return = ((end_price - start_price) / start_price
                  if start_price != 0 else None)
    if bah_return is None:
        bah_pnl = None

    return (results, bah_pnl, bah_return)


def _format_metric(result: OptimizationResult, metric: str) -> str:
    """Format a single metric value for display."""
    value = getattr(result, metric)
    if metric == "win_rate":
        return f"{value:.1%}"
    if metric == "profit_factor" and value == float("inf"):
        return "inf"
    if metric == "total_trades":
        return str(value)
    return f"{value:.2f}"


def _print_results(
    results: list[OptimizationResult],
    sort_by: str,
    top_n: int,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    bah_pnl: float | None = None,
    bah_return: float | None = None,
) -> None:
    """Print a formatted optimization results table to stdout."""
    print("=" * 90)
    print("OPTIMIZATION RESULTS")
    print("=" * 90)
    print(f"Symbol: {symbol}   Timeframe: {timeframe}   "
          f"Period: {start} -> {end}")
    print(f"Sorted by: {sort_by}   Showing top {top_n}")
    print()

    if not results:
        print("No parameter combinations produced enough trades.")
        print("=" * 90)
        return

    shown = results[:top_n]

    print(f"{'#':>3}  {'Fast':>5}  {'Slow':>5}  {'Trades':>7}  "
          f"{'Win%':>6}  {'Total PnL':>11}  {'Avg PnL':>9}  "
          f"{'PF':>6}  {'MaxDD':>9}")
    print("-" * 90)

    for i, r in enumerate(shown, 1):
        pf = "inf" if r.profit_factor == float("inf") else f"{r.profit_factor:.2f}"
        print(f"{i:>3}  {r.fast_period:>5}  {r.slow_period:>5}  "
              f"{r.total_trades:>7}  {r.win_rate:>5.1%}  "
              f"{r.total_pnl:>11.2f}  {r.average_pnl:>9.2f}  "
              f"{pf:>6}  {r.max_drawdown:>9.2f}")

    print("=" * 90)
    print(f"Total combinations tested: {len(results)}")

    best = results[0]
    print(f"Best: fast={best.fast_period}, slow={best.slow_period} "
          f"({sort_by}={_format_metric(best, sort_by)})")

    if bah_pnl is not None and bah_return is not None:
        print()
        print(f"Buy & Hold: PnL={bah_pnl:.2f}  Return={bah_return:.1%}")
        beating = sum(1 for r in results if r.total_pnl > bah_pnl)
        print(f"Combos beating B&H: {beating}/{len(results)}")

    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid search over MA crossover parameters.",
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
    parser.add_argument(
        "--fast-range", type=int, nargs=3, metavar=("MIN", "MAX", "STEP"),
        default=[5, 50, 5],
        help="Fast MA period range: MIN MAX STEP (default: 5 50 5)",
    )
    parser.add_argument(
        "--slow-range", type=int, nargs=3, metavar=("MIN", "MAX", "STEP"),
        default=[20, 200, 10],
        help="Slow MA period range: MIN MAX STEP (default: 20 200 10)",
    )
    parser.add_argument(
        "--sort-by", default="total_pnl",
        choices=sorted(_SORTABLE_METRICS),
        help="Metric to sort results by (default: total_pnl)",
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top results to display (default: 20)",
    )
    parser.add_argument(
        "--min-trades", type=int, default=1,
        help="Minimum trades to include a combo in results (default: 1)",
    )
    parser.add_argument(
        "--stop-loss", type=float, default=None,
        help="Fixed price distance for stop-loss (e.g. 0.0050 = 50 pips)",
    )
    parser.add_argument(
        "--take-profit", type=float, default=None,
        help="Fixed price distance for take-profit (e.g. 0.0100 = 100 pips)",
    )
    parser.add_argument(
        "--spread", type=float, default=0.0,
        help="Bid-ask spread as price distance (e.g. 0.00020 = 2 pips). Default: 0",
    )
    parser.add_argument(
        "--commission", type=float, default=0.0, dest="commission_per_lot",
        help="Round-trip commission per standard lot in account currency (e.g. 7.0). Default: 0",
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Show optimization heatmap interactively",
    )
    parser.add_argument(
        "--save-plot", metavar="PATH", default=None,
        help="Save optimization heatmap to file",
    )

    args = parser.parse_args()

    config = load_config(args.config)
    symbol = args.symbol or config["strategy"]["symbols"][0]
    timeframe = config["strategy"]["timeframe"]

    results, bah_pnl, bah_return = run_optimization(
        config_path=args.config,
        start=args.start,
        end=args.end,
        fast_range=tuple(args.fast_range),
        slow_range=tuple(args.slow_range),
        symbol=args.symbol,
        point_value=args.point_value,
        sort_by=args.sort_by,
        min_trades=args.min_trades,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        spread=args.spread,
        commission_per_lot=args.commission_per_lot,
    )

    _print_results(
        results=results,
        sort_by=args.sort_by,
        top_n=args.top_n,
        symbol=symbol,
        timeframe=timeframe,
        start=args.start,
        end=args.end,
        bah_pnl=bah_pnl,
        bah_return=bah_return,
    )

    if args.plot or args.save_plot:
        from backtest.visualization import plot_optimization_heatmap, show_or_save
        fig = plot_optimization_heatmap(results, metric=args.sort_by)
        show_or_save(fig, args.save_plot)


if __name__ == "__main__":
    main()
