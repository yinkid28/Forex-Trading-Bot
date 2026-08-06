"""Walk-forward validation — rolling IS/OOS optimization and testing.

Splits historical data into rolling windows. For each window, optimizes
MA crossover parameters on the in-sample (IS) portion, then tests the
best parameters on the out-of-sample (OOS) portion. Aggregates OOS
performance across all windows for a realistic, unoverfit estimate.

Usage:
    python -m backtest.walk_forward --start 2024-01-01 --end 2024-12-31 \
        --is-days 90 --oos-days 30
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from backtest.optimizer import OptimizationResult, _SORTABLE_METRICS, _scan_signals
from backtest.report import BacktestReport, build_report
from backtest.simulator import CandleBar, SimulatedTrade, TradeSimulator
from config_loader import load_config
from data.candle_store import CandleStore
from data.indicators import add_sma


@dataclass(frozen=True)
class WindowResult:
    """Performance result for one walk-forward window."""

    window_index: int
    is_start: datetime
    is_end: datetime           # exclusive boundary
    oos_start: datetime
    oos_end: datetime          # exclusive boundary

    best_fast: int | None      # None if no viable IS params
    best_slow: int | None

    is_total_pnl: float | None
    is_total_trades: int | None

    oos_report: BacktestReport | None


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregate result of a full walk-forward validation run."""

    # Configuration
    symbol: str
    timeframe: str
    start: datetime
    end: datetime
    is_days: int
    oos_days: int
    step_days: int
    fast_range: tuple[int, int, int]
    slow_range: tuple[int, int, int]

    # Per-window results
    windows: list[WindowResult]

    # Aggregate OOS metrics
    windows_with_trades: int
    windows_without_params: int
    windows_with_positive_oos: int
    total_oos_trades: int
    oos_win_rate: float
    oos_total_pnl: float
    oos_average_pnl: float
    oos_profit_factor: float
    oos_max_drawdown: float           # worst single-window OOS drawdown
    oos_sequential_drawdown: float    # drawdown over concatenated OOS trades
    oos_forced_closes: int


def generate_windows(
    start: datetime,
    end: datetime,
    is_days: int,
    oos_days: int,
    step_days: int | None = None,
) -> list[tuple[datetime, datetime, datetime, datetime]]:
    """Generate rolling (IS_start, IS_end, OOS_start, OOS_end) windows.

    Boundaries are half-open intervals: IS covers [is_start, is_end),
    OOS covers [oos_start, oos_end).

    Args:
        start: Overall start date.
        end: Overall end date.
        is_days: In-sample period length in calendar days.
        oos_days: Out-of-sample period length in calendar days.
        step_days: Advance between windows in calendar days.
            Defaults to oos_days (non-overlapping OOS).

    Returns:
        List of (is_start, is_end, oos_start, oos_end) tuples.
        Empty list if the range is too short for even one window.

    Raises:
        ValueError: If is_days, oos_days, or step_days <= 0.
    """
    if is_days <= 0:
        raise ValueError(f"is_days must be > 0, got {is_days}")
    if oos_days <= 0:
        raise ValueError(f"oos_days must be > 0, got {oos_days}")
    if step_days is not None and step_days <= 0:
        raise ValueError(f"step_days must be > 0, got {step_days}")

    if step_days is None:
        step_days = oos_days

    windows: list[tuple[datetime, datetime, datetime, datetime]] = []
    cursor = start

    while cursor + timedelta(days=is_days + oos_days) <= end:
        is_start = cursor
        is_end = cursor + timedelta(days=is_days)
        oos_start = is_end
        oos_end = is_end + timedelta(days=oos_days)
        windows.append((is_start, is_end, oos_start, oos_end))
        cursor += timedelta(days=step_days)

    return windows


def _optimize_on_slice(
    df,
    target_start: datetime,
    fast_periods: list[int],
    slow_periods: list[int],
    volume: float,
    point_value: float,
    symbol: str,
    timeframe: str,
    sort_by: str,
    min_trades: int,
    stop_loss: float | None,
    take_profit: float | None,
    spread: float = 0.0,
    commission_per_lot: float = 0.0,
) -> OptimizationResult | None:
    """Run optimization on a pre-sliced, pre-SMA'd DataFrame.

    Signals are filtered to only those at or after target_start.
    Builds candle_closes/candle_ohlc from the slice to avoid
    look-ahead beyond window boundaries.

    Returns the best OptimizationResult by sort_by, or None if no
    parameter combo meets min_trades.
    """
    if df.empty:
        return None

    candle_closes = {ts: row["close"] for ts, row in df.iterrows()}
    end_price = df.iloc[-1]["close"]
    end_time = df.index[-1]
    start_time = df.index[0]

    sl_tp_enabled = stop_loss is not None or take_profit is not None
    candle_ohlc = None
    if sl_tp_enabled:
        candle_ohlc = {
            ts: CandleBar(row["open"], row["high"], row["low"], row["close"])
            for ts, row in df.iterrows()
        }

    simulator = TradeSimulator(volume, point_value, stop_loss, take_profit,
                               spread=spread,
                               commission_per_lot=commission_per_lot)
    results: list[OptimizationResult] = []

    for fast in fast_periods:
        for slow in slow_periods:
            if fast >= slow:
                continue

            signals = _scan_signals(df, fast, slow)
            signals = [s for s in signals if s.timestamp >= target_start]

            trades = simulator.run(
                signals, candle_closes, end_price, end_time,
                candle_ohlc=candle_ohlc,
            )

            report = build_report(
                trades, symbol, timeframe, start_time, end_time,
                fast, slow, volume, point_value,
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

    results = [r for r in results if r.total_trades >= min_trades]
    if not results:
        return None

    reverse = sort_by != "max_drawdown"
    results.sort(key=lambda r: getattr(r, sort_by), reverse=reverse)
    return results[0]


def _backtest_on_slice(
    df,
    target_start: datetime,
    fast_period: int,
    slow_period: int,
    volume: float,
    point_value: float,
    symbol: str,
    timeframe: str,
    stop_loss: float | None,
    take_profit: float | None,
    spread: float = 0.0,
    commission_per_lot: float = 0.0,
) -> BacktestReport:
    """Run a single backtest on a pre-sliced, pre-SMA'd DataFrame.

    Signals are filtered to only those at or after target_start.
    Builds candle_closes/candle_ohlc from the slice.
    """
    if df.empty:
        return build_report(
            [], symbol, timeframe,
            datetime.min, datetime.min,
            fast_period, slow_period, volume, point_value,
        )

    signals = _scan_signals(df, fast_period, slow_period)
    signals = [s for s in signals if s.timestamp >= target_start]

    candle_closes = {ts: row["close"] for ts, row in df.iterrows()}
    start_price = df.iloc[0]["close"]
    end_price = df.iloc[-1]["close"]
    end_time = df.index[-1]

    candle_ohlc = None
    if stop_loss is not None or take_profit is not None:
        candle_ohlc = {
            ts: CandleBar(row["open"], row["high"], row["low"], row["close"])
            for ts, row in df.iterrows()
        }

    simulator = TradeSimulator(volume, point_value, stop_loss, take_profit,
                               spread=spread,
                               commission_per_lot=commission_per_lot)
    trades = simulator.run(
        signals, candle_closes, end_price, end_time,
        candle_ohlc=candle_ohlc,
    )

    return build_report(
        trades, symbol, timeframe,
        df.index[0], end_time,
        fast_period, slow_period, volume, point_value,
        start_price=start_price, end_price=end_price,
    )


def _compute_aggregate(windows: list[WindowResult]) -> dict:
    """Compute aggregate OOS metrics from all window results.

    Returns a dict with keys matching WalkForwardResult aggregate fields.
    """
    windows_with_trades = 0
    windows_without_params = 0
    windows_with_positive_oos = 0
    worst_window_dd = 0.0

    all_trades: list[SimulatedTrade] = []

    for w in windows:
        if w.best_fast is None:
            windows_without_params += 1
            continue

        if w.oos_report is not None and w.oos_report.total_trades > 0:
            windows_with_trades += 1
            all_trades.extend(w.oos_report.trades)

            if w.oos_report.max_drawdown > worst_window_dd:
                worst_window_dd = w.oos_report.max_drawdown

            if w.oos_report.total_pnl > 0:
                windows_with_positive_oos += 1

    # Sort trades chronologically for sequential drawdown
    all_trades.sort(key=lambda t: t.open_time)

    n = len(all_trades)
    if n == 0:
        return {
            "windows_with_trades": windows_with_trades,
            "windows_without_params": windows_without_params,
            "windows_with_positive_oos": windows_with_positive_oos,
            "total_oos_trades": 0,
            "oos_win_rate": 0.0,
            "oos_total_pnl": 0.0,
            "oos_average_pnl": 0.0,
            "oos_profit_factor": 0.0,
            "oos_max_drawdown": 0.0,
            "oos_sequential_drawdown": 0.0,
            "oos_forced_closes": 0,
        }

    winning = 0
    gross_wins = 0.0
    gross_losses = 0.0
    forced_closes = 0

    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0

    for t in all_trades:
        if t.profit > 0:
            winning += 1
            gross_wins += t.profit
        elif t.profit < 0:
            gross_losses += t.profit  # negative

        if t.close_reason == "forced":
            forced_closes += 1

        cumulative += t.profit
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > max_dd:
            max_dd = dd

    total_pnl = cumulative

    if gross_wins == 0.0:
        pf = 0.0
    elif gross_losses == 0.0:
        pf = float("inf")
    else:
        pf = gross_wins / abs(gross_losses)

    return {
        "windows_with_trades": windows_with_trades,
        "windows_without_params": windows_without_params,
        "windows_with_positive_oos": windows_with_positive_oos,
        "total_oos_trades": n,
        "oos_win_rate": winning / n,
        "oos_total_pnl": total_pnl,
        "oos_average_pnl": total_pnl / n,
        "oos_profit_factor": pf,
        "oos_max_drawdown": worst_window_dd,
        "oos_sequential_drawdown": max_dd,
        "oos_forced_closes": forced_closes,
    }


def _empty_result(
    symbol: str,
    timeframe: str,
    start_dt: datetime,
    end_dt: datetime,
    is_days: int,
    oos_days: int,
    step_days: int,
    fast_range: tuple[int, int, int],
    slow_range: tuple[int, int, int],
) -> WalkForwardResult:
    """Build a WalkForwardResult with no windows and zero metrics."""
    return WalkForwardResult(
        symbol=symbol, timeframe=timeframe,
        start=start_dt, end=end_dt,
        is_days=is_days, oos_days=oos_days, step_days=step_days,
        fast_range=fast_range, slow_range=slow_range,
        windows=[],
        windows_with_trades=0, windows_without_params=0,
        windows_with_positive_oos=0,
        total_oos_trades=0, oos_win_rate=0.0,
        oos_total_pnl=0.0, oos_average_pnl=0.0,
        oos_profit_factor=0.0,
        oos_max_drawdown=0.0, oos_sequential_drawdown=0.0,
        oos_forced_closes=0,
    )


def run_walk_forward(
    config_path: str,
    start: str,
    end: str,
    is_days: int,
    oos_days: int,
    step_days: int | None = None,
    fast_range: tuple[int, int, int] = (5, 50, 5),
    slow_range: tuple[int, int, int] = (20, 200, 10),
    symbol: str | None = None,
    point_value: float = 1.0,
    sort_by: str = "total_pnl",
    min_trades: int = 1,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    spread: float = 0.0,
    commission_per_lot: float = 0.0,
) -> WalkForwardResult:
    """Run walk-forward validation over rolling windows.

    For each window:
    1. Optimize MA crossover params on the in-sample period.
    2. Backtest the best params on the out-of-sample period.

    Aggregates all OOS trades for the final performance estimate.

    Args:
        config_path: Path to YAML config file.
        start: Overall start date (ISO format).
        end: Overall end date (ISO format).
        is_days: In-sample period in calendar days.
        oos_days: Out-of-sample period in calendar days.
        step_days: Window advance in calendar days. Defaults to oos_days.
        fast_range: (min, max_inclusive, step) for fast MA search.
        slow_range: (min, max_inclusive, step) for slow MA search.
        symbol: Trading symbol. Defaults to first in config.
        point_value: P&L multiplier.
        sort_by: Metric to pick best IS params. Default "total_pnl".
        min_trades: Minimum IS trades to consider a param combo.
        stop_loss: Fixed SL distance. None disables.
        take_profit: Fixed TP distance. None disables.

    Returns:
        WalkForwardResult with per-window and aggregate metrics.

    Raises:
        ValueError: If sort_by is not a recognized metric name.
    """
    if sort_by not in _SORTABLE_METRICS:
        raise ValueError(
            f"sort_by must be one of {sorted(_SORTABLE_METRICS)}, "
            f"got {sort_by!r}"
        )

    effective_step = step_days if step_days is not None else oos_days

    config = load_config(config_path)
    strat_cfg = config["strategy"]
    volume = strat_cfg["volume"]
    timeframe = strat_cfg["timeframe"]

    if symbol is None:
        symbol = strat_cfg["symbols"][0]

    # Build period lists
    fast_periods = list(range(fast_range[0], fast_range[1] + 1, fast_range[2]))
    slow_periods = list(range(slow_range[0], slow_range[1] + 1, slow_range[2]))
    all_periods = sorted(set(fast_periods + slow_periods))
    max_slow = slow_range[1]

    # Parse dates — ensure UTC-aware for pandas DatetimeIndex comparison
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)

    # Generate windows
    windows = generate_windows(start_dt, end_dt, is_days, oos_days, step_days)

    if not windows:
        return _empty_result(
            symbol, timeframe, start_dt, end_dt,
            is_days, oos_days, effective_step, fast_range, slow_range,
        )

    # Warmup: 2x max_slow hours to cover weekend gaps in forex data
    warmup_td = timedelta(hours=max_slow * 2)
    data_start = start_dt - warmup_td

    # Load all candle data once
    store = CandleStore()
    try:
        df = store.load(symbol, timeframe, start=data_start.isoformat(), end=end)
    finally:
        store.close()

    if df.empty:
        return _empty_result(
            symbol, timeframe, start_dt, end_dt,
            is_days, oos_days, effective_step, fast_range, slow_range,
        )

    # Precompute all SMA columns once
    add_sma(df, periods=all_periods)

    # Process each window
    window_results: list[WindowResult] = []

    for i, (is_start, is_end, oos_start, oos_end) in enumerate(windows):
        # Slice IS data with warmup
        warmup_start = is_start - warmup_td
        is_df = df[(df.index >= warmup_start) & (df.index < is_end)]

        if is_df.empty:
            window_results.append(WindowResult(
                window_index=i,
                is_start=is_start, is_end=is_end,
                oos_start=oos_start, oos_end=oos_end,
                best_fast=None, best_slow=None,
                is_total_pnl=None, is_total_trades=None,
                oos_report=None,
            ))
            continue

        # Optimize on IS
        best = _optimize_on_slice(
            is_df, target_start=is_start,
            fast_periods=fast_periods, slow_periods=slow_periods,
            volume=volume, point_value=point_value,
            symbol=symbol, timeframe=timeframe,
            sort_by=sort_by, min_trades=min_trades,
            stop_loss=stop_loss, take_profit=take_profit,
            spread=spread, commission_per_lot=commission_per_lot,
        )

        if best is None:
            window_results.append(WindowResult(
                window_index=i,
                is_start=is_start, is_end=is_end,
                oos_start=oos_start, oos_end=oos_end,
                best_fast=None, best_slow=None,
                is_total_pnl=None, is_total_trades=None,
                oos_report=None,
            ))
            continue

        # Backtest best params on OOS
        oos_warmup = oos_start - warmup_td
        oos_df = df[(df.index >= oos_warmup) & (df.index < oos_end)]

        oos_report = _backtest_on_slice(
            oos_df, target_start=oos_start,
            fast_period=best.fast_period, slow_period=best.slow_period,
            volume=volume, point_value=point_value,
            symbol=symbol, timeframe=timeframe,
            stop_loss=stop_loss, take_profit=take_profit,
            spread=spread, commission_per_lot=commission_per_lot,
        )

        window_results.append(WindowResult(
            window_index=i,
            is_start=is_start, is_end=is_end,
            oos_start=oos_start, oos_end=oos_end,
            best_fast=best.fast_period, best_slow=best.slow_period,
            is_total_pnl=best.total_pnl, is_total_trades=best.total_trades,
            oos_report=oos_report,
        ))

    # Aggregate OOS metrics
    agg = _compute_aggregate(window_results)

    return WalkForwardResult(
        symbol=symbol, timeframe=timeframe,
        start=start_dt, end=end_dt,
        is_days=is_days, oos_days=oos_days, step_days=effective_step,
        fast_range=fast_range, slow_range=slow_range,
        windows=window_results,
        **agg,
    )


def _print_walk_forward(result: WalkForwardResult) -> None:
    """Print a formatted walk-forward validation report to stdout."""
    print("=" * 90)
    print("WALK-FORWARD VALIDATION")
    print("=" * 90)
    print(f"Symbol: {result.symbol}   Timeframe: {result.timeframe}   "
          f"Period: {result.start.date()} -> {result.end.date()}")
    print(f"IS: {result.is_days} days   OOS: {result.oos_days} days   "
          f"Step: {result.step_days} days   Windows: {len(result.windows)}")
    print()

    if not result.windows:
        print("Date range too short for any windows.")
        print("=" * 90)
        return

    # Per-window table
    print(f"{'#':>3}  {'IS Period':^23}  {'OOS Period':^23}  "
          f"{'Fast':>4}  {'Slow':>4}  {'IS PnL':>9}  "
          f"{'OOS PnL':>9}  {'OOS Trades':>10}")
    print("-" * 90)

    for w in result.windows:
        idx = f"{w.window_index + 1:>3}"
        is_period = f"{w.is_start.date()} -> {w.is_end.date()}"
        oos_period = f"{w.oos_start.date()} -> {w.oos_end.date()}"

        if w.best_fast is None:
            print(f"{idx}  {is_period:^23}  {oos_period:^23}  "
                  f"{'--':>4}  {'--':>4}  {'--':>9}  {'--':>9}  {'--':>10}")
            continue

        is_pnl = f"{w.is_total_pnl:>9.2f}" if w.is_total_pnl is not None else f"{'--':>9}"
        oos_pnl = (f"{w.oos_report.total_pnl:>9.2f}"
                   if w.oos_report is not None else f"{'--':>9}")
        oos_trades = (f"{w.oos_report.total_trades:>10}"
                      if w.oos_report is not None else f"{'--':>10}")

        print(f"{idx}  {is_period:^23}  {oos_period:^23}  "
              f"{w.best_fast:>4}  {w.best_slow:>4}  {is_pnl}  "
              f"{oos_pnl}  {oos_trades}")

    print()
    print("-" * 40)
    print("AGGREGATE OOS PERFORMANCE")
    print("-" * 40)
    print(f"Total OOS trades:     {result.total_oos_trades}")
    print(f"Win rate:            {result.oos_win_rate:>5.1%}")
    print(f"Total P&L:          {result.oos_total_pnl:>9.2f}")
    print(f"Average P&L:        {result.oos_average_pnl:>9.2f}")

    pf = ("inf" if result.oos_profit_factor == float("inf")
          else f"{result.oos_profit_factor:.2f}")
    print(f"Profit factor:      {pf:>9}")
    print(f"Max drawdown:       {result.oos_max_drawdown:>9.2f}  "
          f"(worst single window)")
    print(f"Sequential drawdown:{result.oos_sequential_drawdown:>9.2f}  "
          f"(across all windows)")
    print(f"Forced closes:       {result.oos_forced_closes}")
    print(f"Windows profitable:  {result.windows_with_positive_oos} "
          f"/ {len(result.windows)}")

    # Buy & Hold benchmark across OOS windows
    bah_windows = [
        w for w in result.windows
        if w.oos_report is not None and w.oos_report.bah_pnl is not None
    ]
    if bah_windows:
        total_bah = sum(w.oos_report.bah_pnl for w in bah_windows)
        print()
        print(f"Buy & Hold (OOS):   {total_bah:>9.2f}  "
              f"(sum across {len(bah_windows)} windows)")
        excess = result.oos_total_pnl - total_bah
        print(f"Excess vs B&H:      {excess:>9.2f}")

    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Walk-forward validation over rolling IS/OOS windows.",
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
        "--is-days", type=int, required=True,
        help="In-sample period in calendar days",
    )
    parser.add_argument(
        "--oos-days", type=int, required=True,
        help="Out-of-sample period in calendar days",
    )
    parser.add_argument(
        "--step-days", type=int, default=None,
        help="Window advance in calendar days (default: same as --oos-days)",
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
        help="Metric to pick best IS params (default: total_pnl)",
    )
    parser.add_argument(
        "--min-trades", type=int, default=1,
        help="Minimum IS trades to consider a param combo (default: 1)",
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
        help="Show walk-forward OOS equity plot interactively",
    )
    parser.add_argument(
        "--save-plot", metavar="PATH", default=None,
        help="Save walk-forward OOS equity plot to file",
    )

    args = parser.parse_args()

    result = run_walk_forward(
        config_path=args.config,
        start=args.start,
        end=args.end,
        is_days=args.is_days,
        oos_days=args.oos_days,
        step_days=args.step_days,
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

    _print_walk_forward(result)

    if args.plot or args.save_plot:
        from backtest.visualization import plot_walk_forward, show_or_save
        fig = plot_walk_forward(result)
        show_or_save(fig, args.save_plot)


if __name__ == "__main__":
    main()
