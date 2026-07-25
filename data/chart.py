"""
Plot candlestick charts with indicators using mplfinance.

Used for visual sanity-checking: does our data match the broker's charts?
"""

import mplfinance as mpf
import pandas as pd


def plot_candles(
    df: pd.DataFrame,
    title: str = "EURUSD",
    num_candles: int = 100,
    save_path: str | None = None,
) -> None:
    """Plot a candlestick chart with volume and indicators overlaid.

    Args:
        df: DataFrame with OHLCV data and indicator columns.
            Must have a DatetimeIndex and open/high/low/close columns.
        title: Chart title.
        num_candles: How many recent candles to show (too many = unreadable).
        save_path: If set, save the chart to this file path instead of showing it.
    """
    # Take the last N candles so the chart is readable
    plot_df = df.tail(num_candles).copy()

    # mplfinance needs a timezone-naive DatetimeIndex
    if plot_df.index.tz is not None:
        plot_df.index = plot_df.index.tz_localize(None)

    # Build overlay plots for any indicators present in the DataFrame
    added_plots = []

    if "sma_20" in plot_df.columns:
        added_plots.append(
            mpf.make_addplot(plot_df["sma_20"], color="blue", width=1.0)
        )
    if "sma_50" in plot_df.columns:
        added_plots.append(
            mpf.make_addplot(plot_df["sma_50"], color="orange", width=1.0)
        )
    if "rsi_14" in plot_df.columns:
        added_plots.append(
            mpf.make_addplot(plot_df["rsi_14"], panel=2, color="purple", ylabel="RSI")
        )
    if "macd" in plot_df.columns and "macd_signal" in plot_df.columns:
        added_plots.append(
            mpf.make_addplot(plot_df["macd"], panel=3, color="blue", ylabel="MACD")
        )
        added_plots.append(
            mpf.make_addplot(plot_df["macd_signal"], panel=3, color="red")
        )
    if "macd_hist" in plot_df.columns:
        colors = [
            "green" if v >= 0 else "red" for v in plot_df["macd_hist"]
        ]
        added_plots.append(
            mpf.make_addplot(
                plot_df["macd_hist"], panel=3, type="bar", color=colors, width=0.7
            )
        )

    kwargs = {
        "type": "candle",
        "style": "charles",
        "title": title,
        "volume": True,
        "figscale": 1.3,
        "panel_ratios": (4, 1, 1, 1),
    }

    if added_plots:
        kwargs["addplot"] = added_plots

    if save_path:
        kwargs["savefig"] = save_path
        mpf.plot(plot_df, **kwargs)
        print(f"Chart saved to {save_path}")
    else:
        mpf.plot(plot_df, **kwargs)
