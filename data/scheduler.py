"""Scheduled candle fetching — keeps the local SQLite database in sync with MT5.

Runs APScheduler jobs on a single-thread executor (MT5 is not thread-safe)
to periodically call CandleStore.fetch_and_store() for each configured
(symbol, timeframe) pair.
"""

import signal
import threading
import logging
from pathlib import Path

from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.background import BackgroundScheduler

from data.candle_store import CandleStore
from data.mt5_connection import MT5Connection

logger = logging.getLogger(__name__)

# Default (symbol, timeframe) pairs to keep in sync.
SYNC_PAIRS = [
    ("EURUSD", "H1"),
    ("GBPUSD", "H1"),
    ("USDJPY", "H1"),
    ("EURUSD", "D1"),
]

# How often (in seconds) to re-fetch each timeframe.
# Shorter timeframes need more frequent updates; longer ones can wait.
FETCH_INTERVALS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 300,
    "H4": 900,
    "D1": 3600,
    "W1": 14400,
    "MN1": 86400,
}


def get_fetch_interval(timeframe: str) -> int:
    """Return the fetch interval in seconds for *timeframe*.

    Raises:
        ValueError: If the timeframe is not recognised.
    """
    key = timeframe.strip().upper()
    interval = FETCH_INTERVALS.get(key)
    if interval is None:
        valid = ", ".join(FETCH_INTERVALS)
        raise ValueError(
            f"Unknown timeframe '{timeframe}'. Valid options: {valid}"
        )
    return interval


class CandleScheduler:
    """Periodically fetches candles from MT5 and stores them locally.

    Uses APScheduler's BackgroundScheduler with a single-worker
    ThreadPoolExecutor so that all MT5 calls are serialized (the MT5
    library is not thread-safe).
    """

    def __init__(
        self,
        sync_pairs: list[tuple[str, str]] | None = None,
        db_path: str | Path | None = None,
    ):
        if sync_pairs is None:
            sync_pairs = list(SYNC_PAIRS)

        self._validate_pairs(sync_pairs)

        self.sync_pairs = sync_pairs
        self.db_path = db_path
        self._mt5 = MT5Connection()
        self._store: CandleStore | None = None
        self._scheduler: BackgroundScheduler | None = None
        self._stop_event = threading.Event()

    @staticmethod
    def _validate_pairs(pairs: list[tuple[str, str]]) -> None:
        """Check that every pair has a valid timeframe."""
        for symbol, timeframe in pairs:
            get_fetch_interval(timeframe)

    def _ensure_connected(self) -> bool:
        """Make sure MT5 is connected, reconnecting if needed.

        Returns True if connected, False if reconnection failed.
        """
        if self._mt5.is_connected:
            return True

        logger.warning("MT5 disconnected — attempting reconnect…")
        try:
            return self._mt5.connect()
        except Exception:
            logger.exception("MT5 reconnect failed")
            return False

    def _sync_one(self, symbol: str, timeframe: str) -> None:
        """Fetch and store candles for one (symbol, timeframe) pair.

        This is the APScheduler job callback. All exceptions are caught
        so one failed pair never crashes the whole scheduler.
        """
        try:
            if not self._ensure_connected():
                logger.warning(
                    "Skipping %s %s — MT5 not connected", symbol, timeframe
                )
                return

            if self._store is None:
                logger.warning("Store is not open — skipping sync")
                return

            df = self._store.fetch_and_store(symbol, timeframe)
            logger.info(
                "Synced %s %s — %d candles in store", symbol, timeframe, len(df)
            )
        except Exception:
            logger.exception("Error syncing %s %s", symbol, timeframe)

    def start(self) -> None:
        """Connect to MT5, open the store, schedule jobs, and block until stopped.

        Performs an immediate first sync for every pair, then runs on
        interval. Blocks the calling thread until Ctrl+C / SIGTERM or
        ``stop()`` is called from another thread.
        """
        if not self._mt5.connect():
            raise ConnectionError("Could not connect to MT5 — aborting start")

        self._store = CandleStore(db_path=self.db_path)

        executors = {"default": ThreadPoolExecutor(max_workers=1)}
        self._scheduler = BackgroundScheduler(executors=executors)

        for symbol, timeframe in self.sync_pairs:
            interval = get_fetch_interval(timeframe)
            job_id = f"{symbol}_{timeframe}"
            self._scheduler.add_job(
                self._sync_one,
                trigger="interval",
                seconds=interval,
                args=(symbol, timeframe),
                id=job_id,
                max_instances=1,
                coalesce=True,
            )

        self._scheduler.start()
        logger.info("Scheduler started with %d pairs", len(self.sync_pairs))

        # Immediate first sync — run each pair once right now.
        for symbol, timeframe in self.sync_pairs:
            self._sync_one(symbol, timeframe)

        # Register signal handlers so Ctrl+C and SIGTERM trigger a clean stop.
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info("Waiting for next scheduled sync (Ctrl+C to stop)…")
        self._stop_event.wait()

    def _signal_handler(self, signum, frame):
        """Handle SIGINT / SIGTERM by signalling the stop event."""
        logger.info("Received signal %s — shutting down…", signum)
        self.stop()

    def stop(self) -> None:
        """Shut down the scheduler, store, and MT5 connection."""
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None

        if self._store is not None:
            self._store.close()
            self._store = None

        self._mt5.disconnect()
        self._stop_event.set()
        logger.info("Scheduler stopped.")
