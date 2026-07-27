"""Entry point — starts the candle scheduler.

Keeps the local SQLite database continuously in sync with MT5 so
data is always fresh for strategy signals and backtesting.

Usage:
    python main.py
"""

import logging

from data.scheduler import CandleScheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)


def main():
    scheduler = CandleScheduler()
    scheduler.start()


if __name__ == "__main__":
    main()
