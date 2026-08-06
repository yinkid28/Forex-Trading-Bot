"""Equity curve, drawdown, walk-forward, and optimization heatmap plots.

Pure functions returning matplotlib Figure objects — no side effects.
The caller decides whether to show interactively or save via show_or_save().

No matplotlib backend is set at module level. Tests should use
matplotlib.use("Agg") at the top of the test file. Interactive use
gets the default backend.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from backtest.optimizer import OptimizationResult
from backtest.report import BacktestReport
from backtest.walk_forward import WalkForwardResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_figure(message: str) -> Figure:
    """Return a single-panel figure with centered text."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(
        0.5, 0.5, message,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=14, color="gray",
    )
    ax.set_axis_off()
    return fig


def _date_formatter(ax) -> None:
    """Apply clean date formatting to an axis."""
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


def _marker_size(total_trades: int) -> float:
    """Adaptive marker size — larger for fewer trades."""
    return max(10, min(50, 2000 / max(total_trades, 1)))


# ---------------------------------------------------------------------------
# plot_equity_curve
# ---------------------------------------------------------------------------

def plot_equity_curve(report: BacktestReport) -> Figure:
    """Plot equity curve with trade markers and underwater drawdown.

    Two subplots sharing x-axis:
    - Top: equity line (cumulative PnL) + trade outcome markers + stats box
    - Bottom: underwater drawdown chart (red filled area below zero)

    Returns a valid Figure even with an empty report.
    """
    if not report.equity_curve:
        return _empty_figure("No trades to plot")

    # Extract data
    timestamps = [ep.timestamp for ep in report.equity_curve]
    cumulative = [ep.cumulative_pnl for ep in report.equity_curve]

    # Recompute drawdown series from equity curve
    drawdown = []
    peak = 0.0
    for cpnl in cumulative:
        if cpnl > peak:
            peak = cpnl
        drawdown.append(peak - cpnl)

    # Trade outcome markers
    win_times = []
    win_pnl = []
    loss_times = []
    loss_pnl = []

    running_pnl = 0.0
    for trade in report.trades:
        running_pnl += trade.profit
        if trade.profit >= 0:
            win_times.append(trade.close_time)
            win_pnl.append(running_pnl)
        else:
            loss_times.append(trade.close_time)
            loss_pnl.append(running_pnl)

    ms = _marker_size(report.total_trades)

    # Build figure
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # Equity line
    ax_eq.plot(timestamps, cumulative, linewidth=1.2, color="steelblue",
               label="Equity")
    ax_eq.axhline(0, color="gray", linewidth=0.5, linestyle="--")

    # Buy & hold reference line
    if report.bah_pnl is not None:
        ax_eq.plot(
            [report.start, report.end], [0, report.bah_pnl],
            linestyle="--", color="orange", linewidth=1.0, alpha=0.8,
            label=f"Buy & Hold ({report.bah_pnl:.2f})",
        )

    # Trade markers
    if win_times:
        ax_eq.scatter(win_times, win_pnl, color="green", s=ms,
                      zorder=5, label=f"Win ({len(win_times)})")
    if loss_times:
        ax_eq.scatter(loss_times, loss_pnl, color="red", s=ms,
                      zorder=5, label=f"Loss ({len(loss_times)})")

    # Stats text box
    pf = ("inf" if report.profit_factor == float("inf")
          else f"{report.profit_factor:.2f}")
    stats = (
        f"Total PnL: {report.total_pnl:.2f}\n"
        f"Win rate: {report.win_rate:.1%}\n"
        f"Profit factor: {pf}\n"
        f"Max drawdown: {report.max_drawdown:.2f}"
    )
    if report.excess_pnl is not None:
        stats += f"\nExcess vs B&H: {report.excess_pnl:.2f}"
    ax_eq.text(
        0.02, 0.98, stats,
        transform=ax_eq.transAxes,
        fontsize=9, verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "wheat", "alpha": 0.8},
    )

    ax_eq.set_ylabel("Cumulative P&L")
    ax_eq.legend(loc="upper right", fontsize=8)
    ax_eq.set_title(
        f"Equity Curve \u2014 {report.symbol} {report.timeframe} "
        f"(fast={report.fast_period}, slow={report.slow_period})"
    )

    # Drawdown subplot
    ax_dd.fill_between(timestamps, 0, [-d for d in drawdown],
                       color="red", alpha=0.4)
    ax_dd.plot(timestamps, [-d for d in drawdown], color="red",
               linewidth=0.8)
    ax_dd.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Date")

    _date_formatter(ax_dd)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# plot_walk_forward
# ---------------------------------------------------------------------------

def plot_walk_forward(result: WalkForwardResult) -> Figure:
    """Plot concatenated OOS equity curves from walk-forward validation.

    Each window segment drawn separately (no connecting line across gaps).
    Different color per window. Vertical dashed lines at boundaries.

    Returns a valid Figure even with empty data.
    """
    # Collect windows that have OOS data
    valid_windows = [
        w for w in result.windows
        if w.oos_report is not None and w.oos_report.equity_curve
    ]

    if not valid_windows:
        return _empty_figure("No OOS data to plot")

    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.cm.tab10

    pnl_offset = 0.0

    for i, w in enumerate(valid_windows):
        curve = w.oos_report.equity_curve
        times = [ep.timestamp for ep in curve]
        values = [ep.cumulative_pnl + pnl_offset for ep in curve]

        color = cmap(i % 10)
        label = (f"W{w.window_index + 1} "
                 f"(f={w.best_fast}, s={w.best_slow})")
        ax.plot(times, values, color=color, linewidth=1.0, label=label)

        # Vertical boundary at OOS start
        ax.axvline(w.oos_start, color="gray", linewidth=0.5,
                   linestyle="--", alpha=0.6)

        # Carry forward PnL offset
        pnl_offset += w.oos_report.total_pnl

    # Final boundary
    last_w = valid_windows[-1]
    ax.axvline(last_w.oos_end, color="gray", linewidth=0.5,
               linestyle="--", alpha=0.6)

    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

    # Summary text box
    profitable = result.windows_with_positive_oos
    total_w = len(result.windows)
    stats = (
        f"Total OOS PnL: {result.oos_total_pnl:.2f}\n"
        f"Windows profitable: {profitable}/{total_w}"
    )
    ax.text(
        0.02, 0.98, stats,
        transform=ax.transAxes,
        fontsize=9, verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "wheat", "alpha": 0.8},
    )

    ax.set_ylabel("Cumulative OOS P&L")
    ax.set_xlabel("Date")
    ax.set_title(
        f"Walk-Forward OOS Equity \u2014 {result.symbol} {result.timeframe}"
    )

    _date_formatter(ax)

    # Only show legend if manageable number of windows
    if len(valid_windows) <= 10:
        ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# plot_optimization_heatmap
# ---------------------------------------------------------------------------

# Metrics that are valid fields on OptimizationResult
_HEATMAP_METRICS = frozenset({
    "total_pnl", "win_rate", "profit_factor",
    "max_drawdown", "average_pnl", "total_trades",
    "winning_trades", "losing_trades",
})


def plot_optimization_heatmap(
    results: list[OptimizationResult],
    metric: str = "total_pnl",
) -> Figure:
    """Plot a 2D heatmap of optimization results over (fast, slow) grid.

    Color = metric value (RdYlGn colormap; reversed for max_drawdown).
    Star marker on best cell. Missing cells (NaN) rendered as white.

    Args:
        results: List of OptimizationResult from run_optimization().
        metric: Attribute name to color by. Default "total_pnl".

    Returns:
        A Figure. Returns a "no data" figure if results is empty.

    Raises:
        ValueError: If metric is not a valid OptimizationResult attribute.
    """
    if metric not in _HEATMAP_METRICS:
        raise ValueError(
            f"metric must be one of {sorted(_HEATMAP_METRICS)}, got {metric!r}"
        )

    if not results:
        return _empty_figure("No optimization results to plot")

    # Collect unique fast/slow values, sorted
    fast_vals = sorted({r.fast_period for r in results})
    slow_vals = sorted({r.slow_period for r in results})

    fast_idx = {v: i for i, v in enumerate(fast_vals)}
    slow_idx = {v: i for i, v in enumerate(slow_vals)}

    # Build grid with NaN for missing cells
    grid = np.full((len(slow_vals), len(fast_vals)), np.nan)

    best_val = None
    best_pos = (0, 0)
    reverse = metric != "max_drawdown"

    for r in results:
        val = getattr(r, metric)

        # Replace inf with NaN for coloring, track separately for annotation
        fi = fast_idx[r.fast_period]
        si = slow_idx[r.slow_period]

        if val == float("inf") or val == float("-inf"):
            grid[si, fi] = np.nan
        else:
            grid[si, fi] = val

        # Track best (inf counts as very good for profit_factor)
        if best_val is None:
            best_val = val
            best_pos = (si, fi)
        elif reverse and val > best_val:
            best_val = val
            best_pos = (si, fi)
        elif not reverse and val < best_val:
            best_val = val
            best_pos = (si, fi)

    # Colormap: green=good for most metrics, reversed for drawdown
    cmap_name = "RdYlGn" if reverse else "RdYlGn_r"

    fig, ax = plt.subplots(figsize=(max(8, len(fast_vals) * 0.8 + 2),
                                    max(6, len(slow_vals) * 0.6 + 2)))

    im = ax.imshow(
        grid, cmap=cmap_name, aspect="auto",
        interpolation="nearest",
    )

    # Set tick labels
    ax.set_xticks(range(len(fast_vals)))
    ax.set_xticklabels(fast_vals, fontsize=8)
    ax.set_yticks(range(len(slow_vals)))
    ax.set_yticklabels(slow_vals, fontsize=8)

    ax.set_xlabel("Fast Period")
    ax.set_ylabel("Slow Period")

    # Annotate cells
    result_lookup = {(r.fast_period, r.slow_period): r for r in results}

    for si, slow in enumerate(slow_vals):
        for fi, fast in enumerate(fast_vals):
            r = result_lookup.get((fast, slow))
            if r is None:
                continue

            val = getattr(r, metric)

            if val == float("inf"):
                text = "inf"
            elif val == float("-inf"):
                text = "-inf"
            elif metric == "win_rate":
                text = f"{val:.0%}"
            elif metric in ("total_trades", "winning_trades", "losing_trades"):
                text = str(int(val))
            else:
                text = f"{val:.2f}"

            # Choose text color based on background
            bg_val = grid[si, fi]
            if np.isnan(bg_val):
                color = "black"
            else:
                vmin = np.nanmin(grid)
                vmax = np.nanmax(grid)
                if vmax == vmin:
                    norm = 0.5
                else:
                    norm = (bg_val - vmin) / (vmax - vmin)
                color = "white" if 0.3 < norm < 0.7 else "black"

            ax.text(fi, si, text, ha="center", va="center",
                    fontsize=7, color=color)

    # Star on best cell
    ax.plot(best_pos[1], best_pos[0], marker="*", color="gold",
            markersize=18, markeredgecolor="black", markeredgewidth=0.8,
            zorder=10)

    ax.set_title(f"Optimization Heatmap \u2014 {metric}")
    fig.colorbar(im, ax=ax, shrink=0.8, label=metric)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# show_or_save
# ---------------------------------------------------------------------------

def show_or_save(fig: Figure, save_path: str | None) -> None:
    """Show a figure interactively or save to file.

    If save_path is given, saves there. Otherwise tries plt.show();
    on failure falls back to saving a temp file and printing its path.
    Always closes the figure when done.
    """
    try:
        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Plot saved to {save_path}")
        else:
            plt.show()
    except Exception:
        # Headless fallback — save to temp file
        suffix = ".png"
        if save_path and "." in Path(save_path).name:
            suffix = Path(save_path).suffix
        tmp = tempfile.NamedTemporaryFile(
            suffix=suffix, prefix="plot_", delete=False,
        )
        tmp.close()
        fig.savefig(tmp.name, dpi=150, bbox_inches="tight")
        print(f"Could not display plot. Saved to {tmp.name}")
    finally:
        plt.close(fig)
