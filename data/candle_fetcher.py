"""
Fetch historical candle (OHLCV) data from the MT5 terminal.
"""

from datetime import datetime, timezone

import MetaTrader5 as mt5
import pandas as pd


# Map human-readable timeframe names to MT5 constants.
# MT5 uses integer constants internally (e.g. TIMEFRAME_H1 = 16385).
# This dict lets the rest of our code use plain strings like "H1".
TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,       # 1 minute
    "M5": mt5.TIMEFRAME_M5,       # 5 minutes
    "M15": mt5.TIMEFRAME_M15,     # 15 minutes
    "M30": mt5.TIMEFRAME_M30,     # 30 minutes
    "H1": mt5.TIMEFRAME_H1,       # 1 hour
    "H4": mt5.TIMEFRAME_H4,       # 4 hours
    "D1": mt5.TIMEFRAME_D1,       # 1 day
    "W1": mt5.TIMEFRAME_W1,       # 1 week
    "MN1": mt5.TIMEFRAME_MN1,     # 1 month
}


def fetch_candles(
    symbol: str,
    timeframe: str = "H1",
    num_candles: int = 500,
    from_date: datetime | None = None,
) -> pd.DataFrame:
    """Fetch historical candles from MT5.

    Args:
        symbol: The trading pair, e.g. "EURUSD".
        timeframe: Candle period — one of the keys in TIMEFRAMES.
        num_candles: How many candles to fetch (most recent).
        from_date: If provided, fetch candles starting from this UTC datetime
            instead of the most recent. Useful for incremental sync.

    Returns:
        DataFrame with columns: time, open, high, low, close, tick_volume,
        spread, real_volume. Index is the candle timestamp (UTC).

    Raises:
        ValueError: If the timeframe string is invalid or no data is returned.
    """
    tf = TIMEFRAMES.get(timeframe.upper())
    if tf is None:
        valid = ", ".join(TIMEFRAMES.keys())
        raise ValueError(f"Invalid timeframe '{timeframe}'. Use one of: {valid}")

    if from_date is not None:
        # copy_rates_range fetches all bars between from_date and now.
        # copy_rates_from fetches N bars ENDING at the given date (backward),
        # which is not what incremental sync needs.
        rates = mt5.copy_rates_range(
            symbol, tf, from_date, datetime.now(timezone.utc),
        )
    else:
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, num_candles)

    if rates is None or len(rates) == 0:
        error = mt5.last_error()
        raise ValueError(
            f"No data returned for {symbol} {timeframe}. "
            f"MT5 error: {error}. "
            f"Check that '{symbol}' is available in your MT5 Market Watch."
        )

    df = pd.DataFrame(rates)

    # MT5 returns timestamps as Unix epoch seconds (UTC).
    # Convert to proper datetime for readability and correct time handling.
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.set_index("time", inplace=True)

    # Rename tick_volume → volume so charting libraries (mplfinance) work
    # out of the box. Forex has no central exchange, so tick_volume (number of
    # price changes per candle) is the standard proxy for volume.
    df.rename(columns={"tick_volume": "volume"}, inplace=True)

    return df
