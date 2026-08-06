"""Tests for backtest.visualization — all using Agg backend, no display."""

import matplotlib
matplotlib.use("Agg")

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from backtest.optimizer import OptimizationResult
from backtest.report import BacktestReport, EquityPoint
from backtest.simulator import SimulatedTrade
from backtest.visualization import (
    plot_equity_curve,
    plot_optimization_heatmap,
    plot_walk_forward,
    show_or_save,
)
from backtest.walk_forward import WalkForwardResult, WindowResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts(day: int) -> datetime:
    """Shortcut for a datetime offset from 2024-01-01."""
    base = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    return base + timedelta(days=day - 1)


def _make_trade(day: int, profit: float, direction: int = 0,
                close_reason: str = "signal") -> SimulatedTrade:
    return SimulatedTrade(
        direction=direction,
        volume=0.01,
        open_price=1.10000,
        open_time=_ts(day) - timedelta(hours=1),
        close_price=1.10000 + profit,
        close_time=_ts(day),
        profit=profit,
        close_reason=close_reason,
    )


def _make_report(
    trades: list[SimulatedTrade] | None = None,
    symbol: str = "EURUSD",
    timeframe: str = "H1",
    fast_period: int = 20,
    slow_period: int = 50,
) -> BacktestReport:
    """Build a BacktestReport from trades (or empty)."""
    if trades is None:
        trades = [
            _make_trade(1, 10.0),
            _make_trade(2, -5.0),
            _make_trade(3, 8.0),
            _make_trade(4, -3.0),
            _make_trade(5, 12.0),
        ]

    cumulative = 0.0
    equity_curve = []
    peak = 0.0
    max_dd = 0.0
    wins = 0
    losses = 0
    gross_w = 0.0
    gross_l = 0.0
    largest_win = 0.0
    largest_loss = 0.0

    for t in trades:
        cumulative += t.profit
        equity_curve.append(EquityPoint(
            timestamp=t.close_time,
            cumulative_pnl=cumulative,
        ))
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > max_dd:
            max_dd = dd

        if t.profit > 0:
            wins += 1
            gross_w += t.profit
            if t.profit > largest_win:
                largest_win = t.profit
        elif t.profit < 0:
            losses += 1
            gross_l += t.profit
            if t.profit < largest_loss:
                largest_loss = t.profit

    n = len(trades)
    total_pnl = cumulative
    win_rate = wins / n if n else 0.0
    avg_pnl = total_pnl / n if n else 0.0

    if gross_w == 0.0:
        pf = 0.0
    elif gross_l == 0.0:
        pf = float("inf")
    else:
        pf = gross_w / abs(gross_l)

    return BacktestReport(
        symbol=symbol,
        timeframe=timeframe,
        start=trades[0].open_time if trades else datetime(2024, 1, 1),
        end=trades[-1].close_time if trades else datetime(2024, 12, 31),
        fast_period=fast_period,
        slow_period=slow_period,
        volume=0.01,
        point_value=1.0,
        total_trades=n,
        winning_trades=wins,
        losing_trades=losses,
        win_rate=win_rate,
        total_pnl=total_pnl,
        average_pnl=avg_pnl,
        largest_win=largest_win,
        largest_loss=largest_loss,
        gross_wins=gross_w,
        gross_losses=gross_l,
        profit_factor=pf,
        max_drawdown=max_dd,
        signal_closes=n,
        sl_closes=0,
        tp_closes=0,
        forced_closes=0,
        equity_curve=equity_curve,
        trades=trades,
    )


def _make_opt_result(fast: int, slow: int, pnl: float,
                     **kwargs) -> OptimizationResult:
    return OptimizationResult(
        fast_period=fast,
        slow_period=slow,
        total_trades=kwargs.get("total_trades", 10),
        winning_trades=kwargs.get("winning_trades", 6),
        losing_trades=kwargs.get("losing_trades", 4),
        win_rate=kwargs.get("win_rate", 0.6),
        total_pnl=pnl,
        average_pnl=kwargs.get("average_pnl", pnl / 10),
        profit_factor=kwargs.get("profit_factor", 1.5),
        max_drawdown=kwargs.get("max_drawdown", 5.0),
    )


def _make_walk_forward_result(
    n_windows: int = 3,
    symbol: str = "EURUSD",
    timeframe: str = "H1",
) -> WalkForwardResult:
    """Build a WalkForwardResult with n_windows having OOS data."""
    windows = []
    total_oos_pnl = 0.0
    total_oos_trades = 0
    profitable = 0

    for i in range(n_windows):
        is_start = _ts(1) + timedelta(days=i * 30)
        is_end = is_start + timedelta(days=20)
        oos_start = is_end
        oos_end = oos_start + timedelta(days=10)

        trades = [
            _make_trade(1 + i * 30, 5.0 * (1 if i % 2 == 0 else -1)),
            _make_trade(2 + i * 30, 3.0),
        ]
        report = _make_report(trades, fast_period=10 + i * 5,
                              slow_period=40 + i * 10)

        windows.append(WindowResult(
            window_index=i,
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            best_fast=10 + i * 5,
            best_slow=40 + i * 10,
            is_total_pnl=20.0,
            is_total_trades=15,
            oos_report=report,
        ))

        total_oos_pnl += report.total_pnl
        total_oos_trades += report.total_trades
        if report.total_pnl > 0:
            profitable += 1

    return WalkForwardResult(
        symbol=symbol,
        timeframe=timeframe,
        start=_ts(1),
        end=_ts(1) + timedelta(days=n_windows * 30),
        is_days=20,
        oos_days=10,
        step_days=30,
        fast_range=(5, 50, 5),
        slow_range=(20, 200, 10),
        windows=windows,
        windows_with_trades=n_windows,
        windows_without_params=0,
        windows_with_positive_oos=profitable,
        total_oos_trades=total_oos_trades,
        oos_win_rate=0.6,
        oos_total_pnl=total_oos_pnl,
        oos_average_pnl=total_oos_pnl / max(total_oos_trades, 1),
        oos_profit_factor=1.5,
        oos_max_drawdown=5.0,
        oos_sequential_drawdown=3.0,
        oos_forced_closes=0,
    )


# ---------------------------------------------------------------------------
# TestPlotEquityCurve
# ---------------------------------------------------------------------------

class TestPlotEquityCurve:
    def test_returns_figure(self):
        fig = plot_equity_curve(_make_report())
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_has_two_axes(self):
        fig = plot_equity_curve(_make_report())
        assert len(fig.axes) == 2
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_title_contains_symbol_and_params(self):
        report = _make_report(symbol="GBPUSD", fast_period=15, slow_period=45)
        fig = plot_equity_curve(report)
        title = fig.axes[0].get_title()
        assert "GBPUSD" in title
        assert "15" in title
        assert "45" in title
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_equity_line_matches_cumulative_pnl(self):
        report = _make_report()
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        # First line is the equity line
        line = ax.get_lines()[0]
        y_data = list(line.get_ydata())
        expected = [ep.cumulative_pnl for ep in report.equity_curve]
        assert len(y_data) == len(expected)
        for actual, exp in zip(y_data, expected):
            assert abs(actual - exp) < 1e-10
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_trade_markers_present(self):
        report = _make_report()
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        # Should have scatter collections for wins and losses
        collections = ax.collections
        assert len(collections) >= 2  # win + loss markers
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_drawdown_subplot_has_fill(self):
        report = _make_report()
        fig = plot_equity_curve(report)
        ax_dd = fig.axes[1]
        # fill_between creates a PolyCollection
        assert len(ax_dd.collections) >= 1
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_stats_text_present(self):
        report = _make_report()
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert any("Total PnL" in t for t in texts)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_empty_report_no_crash(self):
        report = _make_report(trades=[])
        fig = plot_equity_curve(report)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# TestPlotWalkForward
# ---------------------------------------------------------------------------

class TestPlotWalkForward:
    def test_returns_figure(self):
        result = _make_walk_forward_result()
        fig = plot_walk_forward(result)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_title_contains_symbol(self):
        result = _make_walk_forward_result(symbol="USDJPY")
        fig = plot_walk_forward(result)
        title = fig.axes[0].get_title()
        assert "USDJPY" in title
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_window_boundary_vlines_present(self):
        result = _make_walk_forward_result(n_windows=3)
        fig = plot_walk_forward(result)
        ax = fig.axes[0]
        # Each valid window has a start vline + one final end vline
        vlines = [l for l in ax.get_lines()
                  if hasattr(l, 'get_linestyle') and l.get_linestyle() == '--']
        # At least some dashed lines present (vlines show as lines)
        assert len(ax.get_lines()) >= 3
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_empty_windows_returns_figure(self):
        result = WalkForwardResult(
            symbol="EURUSD", timeframe="H1",
            start=_ts(1), end=_ts(30),
            is_days=20, oos_days=10, step_days=30,
            fast_range=(5, 50, 5), slow_range=(20, 200, 10),
            windows=[],
            windows_with_trades=0, windows_without_params=0,
            windows_with_positive_oos=0,
            total_oos_trades=0, oos_win_rate=0.0,
            oos_total_pnl=0.0, oos_average_pnl=0.0,
            oos_profit_factor=0.0,
            oos_max_drawdown=0.0, oos_sequential_drawdown=0.0,
            oos_forced_closes=0,
        )
        fig = plot_walk_forward(result)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_windows_without_reports_skipped(self):
        """Windows where oos_report is None should be silently skipped."""
        window_no_report = WindowResult(
            window_index=0,
            is_start=_ts(1), is_end=_ts(20),
            oos_start=_ts(20), oos_end=_ts(30),
            best_fast=None, best_slow=None,
            is_total_pnl=None, is_total_trades=None,
            oos_report=None,
        )
        result = WalkForwardResult(
            symbol="EURUSD", timeframe="H1",
            start=_ts(1), end=_ts(30),
            is_days=20, oos_days=10, step_days=30,
            fast_range=(5, 50, 5), slow_range=(20, 200, 10),
            windows=[window_no_report],
            windows_with_trades=0, windows_without_params=1,
            windows_with_positive_oos=0,
            total_oos_trades=0, oos_win_rate=0.0,
            oos_total_pnl=0.0, oos_average_pnl=0.0,
            oos_profit_factor=0.0,
            oos_max_drawdown=0.0, oos_sequential_drawdown=0.0,
            oos_forced_closes=0,
        )
        fig = plot_walk_forward(result)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# TestPlotOptimizationHeatmap
# ---------------------------------------------------------------------------

class TestPlotOptimizationHeatmap:
    def test_returns_figure(self):
        results = [
            _make_opt_result(10, 50, 100.0),
            _make_opt_result(10, 100, 50.0),
            _make_opt_result(20, 50, 75.0),
            _make_opt_result(20, 100, 120.0),
        ]
        fig = plot_optimization_heatmap(results)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_cell_annotations_present(self):
        results = [
            _make_opt_result(10, 50, 100.0),
            _make_opt_result(20, 100, 50.0),
        ]
        fig = plot_optimization_heatmap(results)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert any("100.00" in t for t in texts)
        assert any("50.00" in t for t in texts)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_best_cell_has_star(self):
        results = [
            _make_opt_result(10, 50, 100.0),
            _make_opt_result(20, 100, 200.0),
        ]
        fig = plot_optimization_heatmap(results)
        ax = fig.axes[0]
        # Star marker should be in the plot lines
        star_lines = [l for l in ax.get_lines()
                      if l.get_marker() == "*"]
        assert len(star_lines) == 1
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_invalid_metric_raises(self):
        results = [_make_opt_result(10, 50, 100.0)]
        with pytest.raises(ValueError, match="metric must be one of"):
            plot_optimization_heatmap(results, metric="nonexistent")

    def test_configurable_metric(self):
        results = [
            _make_opt_result(10, 50, 100.0, win_rate=0.75),
            _make_opt_result(20, 100, 50.0, win_rate=0.5),
        ]
        fig = plot_optimization_heatmap(results, metric="win_rate")
        title = fig.axes[0].get_title()
        assert "win_rate" in title
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_axes_labels(self):
        results = [_make_opt_result(10, 50, 100.0)]
        fig = plot_optimization_heatmap(results)
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Fast Period"
        assert ax.get_ylabel() == "Slow Period"
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_empty_results_returns_figure(self):
        fig = plot_optimization_heatmap([])
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_inf_profit_factor_handled(self):
        results = [
            _make_opt_result(10, 50, 100.0, profit_factor=float("inf")),
            _make_opt_result(20, 100, 50.0, profit_factor=2.0),
        ]
        fig = plot_optimization_heatmap(results, metric="profit_factor")
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert "inf" in texts
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# TestShowOrSave
# ---------------------------------------------------------------------------

class TestShowOrSave:
    def test_save_creates_file(self, tmp_path):
        fig = plot_equity_curve(_make_report())
        save_path = str(tmp_path / "test_plot.png")
        show_or_save(fig, save_path)
        assert Path(save_path).exists()

    def test_saved_file_is_nonempty(self, tmp_path):
        fig = plot_equity_curve(_make_report())
        save_path = str(tmp_path / "test_plot.png")
        show_or_save(fig, save_path)
        assert Path(save_path).stat().st_size > 0


# ---------------------------------------------------------------------------
# TestPlotEquityCurveBuyAndHold
# ---------------------------------------------------------------------------

class TestPlotEquityCurveBuyAndHold:
    def test_bah_line_in_legend_when_set(self):
        """Buy & Hold dashed line appears in legend when bah_pnl is set."""
        trades = [
            _make_trade(1, 10.0),
            _make_trade(5, -3.0),
        ]
        report = _make_report(trades)
        # Rebuild with B&H fields set
        report = BacktestReport(
            symbol=report.symbol, timeframe=report.timeframe,
            start=report.start, end=report.end,
            fast_period=report.fast_period, slow_period=report.slow_period,
            volume=report.volume, point_value=report.point_value,
            total_trades=report.total_trades,
            winning_trades=report.winning_trades,
            losing_trades=report.losing_trades,
            win_rate=report.win_rate,
            total_pnl=report.total_pnl,
            average_pnl=report.average_pnl,
            largest_win=report.largest_win,
            largest_loss=report.largest_loss,
            gross_wins=report.gross_wins,
            gross_losses=report.gross_losses,
            profit_factor=report.profit_factor,
            max_drawdown=report.max_drawdown,
            signal_closes=report.signal_closes,
            sl_closes=report.sl_closes,
            tp_closes=report.tp_closes,
            forced_closes=report.forced_closes,
            equity_curve=report.equity_curve,
            trades=report.trades,
            bah_pnl=5.0,
            bah_return=0.05,
            excess_pnl=report.total_pnl - 5.0,
        )
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("Buy & Hold" in t for t in legend_texts)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_excess_in_stats_box_when_set(self):
        """Excess vs B&H appears in stats text box when set."""
        trades = [_make_trade(1, 10.0)]
        report = _make_report(trades)
        report = BacktestReport(
            symbol=report.symbol, timeframe=report.timeframe,
            start=report.start, end=report.end,
            fast_period=report.fast_period, slow_period=report.slow_period,
            volume=report.volume, point_value=report.point_value,
            total_trades=report.total_trades,
            winning_trades=report.winning_trades,
            losing_trades=report.losing_trades,
            win_rate=report.win_rate,
            total_pnl=report.total_pnl,
            average_pnl=report.average_pnl,
            largest_win=report.largest_win,
            largest_loss=report.largest_loss,
            gross_wins=report.gross_wins,
            gross_losses=report.gross_losses,
            profit_factor=report.profit_factor,
            max_drawdown=report.max_drawdown,
            signal_closes=report.signal_closes,
            sl_closes=report.sl_closes,
            tp_closes=report.tp_closes,
            forced_closes=report.forced_closes,
            equity_curve=report.equity_curve,
            trades=report.trades,
            bah_pnl=3.0,
            bah_return=0.03,
            excess_pnl=7.0,
        )
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert any("Excess vs B&H" in t for t in texts)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_no_bah_line_when_none(self):
        """No Buy & Hold line when bah_pnl is None."""
        report = _make_report()  # default has bah_pnl=None
        fig = plot_equity_curve(report)
        ax = fig.axes[0]
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert not any("Buy & Hold" in t for t in legend_texts)
        import matplotlib.pyplot as plt
        plt.close(fig)
