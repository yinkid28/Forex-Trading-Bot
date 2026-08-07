"""Top-level orchestrator — wires all components into a trading loop.

Initializes MT5, stores, risk controls, strategy, and per-symbol
runners/executors from config.yaml. Runs a main loop that fetches
candles, evaluates signals, and executes trades.

Usage:
    python trading_bot.py [--config CONFIG] [--interval SECONDS]
"""

import logging
import signal
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

from config_loader import load_config
from data.candle_store import CandleStore
from data.mt5_connection import MT5Connection
from engine.account_state import AccountStateReader
from engine.logging_executor import LoggingOrderExecutor
from engine.order_executor import OrderExecutor
from engine.reconciler import Reconciler
from engine.risk_guard import RiskGuard
from engine.trade_store import TradeStore
from strategy.ma_crossover import MACrossoverStrategy
from strategy.signal_executor import SignalExecutor
from strategy.signal_runner import SignalRunner

logger = logging.getLogger(__name__)

# Timeframe → expected candle interval in seconds (for stale detection)
_TIMEFRAME_SECONDS = {
    "M1": 60, "M5": 300, "M15": 900, "M30": 1800,
    "H1": 3600, "H4": 14400, "D1": 86400, "W1": 604800,
}

# Log a richer status summary every N ticks
_STATUS_INTERVAL = 12


@dataclass(frozen=True)
class SymbolContext:
    """Per-symbol runner + executor pair."""

    symbol: str
    timeframe: str
    runner: SignalRunner
    executor: SignalExecutor


class TradingBot:
    """Orchestrates the complete trading pipeline.

    Initializes all components from config, runs startup reconciliation,
    then enters a loop: fetch candles -> evaluate signals -> execute.

    Components are injected via __init__ for testability. The
    class method ``from_config()`` handles real construction from YAML.
    """

    def __init__(
        self,
        connection: MT5Connection,
        candle_store: CandleStore,
        trade_store: TradeStore,
        state_reader: AccountStateReader,
        reconciler: Reconciler,
        risk_guard: RiskGuard,
        symbol_contexts: list[SymbolContext],
        config: dict,
        *,
        max_reconnect_failures: int = 5,
    ):
        self._connection = connection
        self._candle_store = candle_store
        self._trade_store = trade_store
        self._state_reader = state_reader
        self._reconciler = reconciler
        self._risk_guard = risk_guard
        self._symbol_contexts = symbol_contexts
        self._config = config
        self._stop_event = threading.Event()
        self._max_reconnect_failures = max_reconnect_failures
        self._consecutive_connect_failures = 0
        self._tick_count = 0
        self._telegram_bot = None

    def set_telegram_bot(self, telegram_bot) -> None:
        """Attach a Telegram bot for remote monitoring and control.

        Must be called before start(). The Telegram bot's daemon thread
        is started and stopped alongside the trading loop.

        Also registers a trade notification callback so the Telegram bot
        sends a message whenever a trade is opened or closed.
        """
        self._telegram_bot = telegram_bot

        # Wire trade notifications through the executor chain
        logging_executor = self._risk_guard._executor
        if hasattr(logging_executor, "add_trade_callback"):
            logging_executor.add_trade_callback(
                telegram_bot.send_notification_threadsafe,
            )

    @classmethod
    def from_config(cls, config_path: str = "config.yaml") -> "TradingBot":
        """Build a fully wired TradingBot from a config file.

        Follows the initialization order:
        1. MT5Connection.connect()
        2. CandleStore(), TradeStore()
        3. AccountStateReader(conn)
        4. Reconciler(state_reader, trade_store)  — .run() deferred to start()
        5. OrderExecutor -> LoggingOrderExecutor
        6. RiskGuard(logging_executor, state_reader, ...)
        7. MACrossoverStrategy(fast, slow)
        8. Per-symbol: SignalRunner + SignalExecutor
        """
        cfg = load_config(config_path)
        risk_cfg = cfg["risk_guard"]
        strat_cfg = cfg["strategy"]

        # 0. Validate strategy name early — fail fast before allocating
        strategy_name = strat_cfg.get("name", "ma_crossover")
        if strategy_name != "ma_crossover":
            raise ValueError(f"Unknown strategy: {strategy_name}")

        # 1. MT5 — connect() returns bool, does not raise
        connection = MT5Connection()
        if not connection.connect():
            raise ConnectionError("Failed to connect to MT5")

        # 2. Stores
        candle_store = CandleStore()
        trade_store = TradeStore()

        # 3. Account state
        state_reader = AccountStateReader(connection)

        # 4. Reconciler (run deferred to start())
        reconciler = Reconciler(state_reader, trade_store)

        # 5. Executor chain
        order_executor = OrderExecutor(connection)
        logging_executor = LoggingOrderExecutor(order_executor, trade_store)

        # 6. Risk guard — calls state_reader.get_account_info() immediately
        risk_guard = RiskGuard(
            logging_executor,
            state_reader,
            max_position_size=risk_cfg["max_position_size"],
            max_daily_loss=risk_cfg["max_daily_loss"],
            max_open_trades=risk_cfg["max_open_trades"],
        )

        max_reconnect_failures = risk_cfg.get("max_reconnect_failures", 5)

        # 7. Strategy
        strategy = MACrossoverStrategy(
            fast_period=strat_cfg.get("fast_period", 20),
            slow_period=strat_cfg.get("slow_period", 50),
        )

        # 8. Per-symbol contexts
        timeframe = strat_cfg.get("timeframe", "H1")
        volume = strat_cfg.get("volume", 0.01)
        symbols = strat_cfg.get("symbols", ["EURUSD"])
        stop_loss = strat_cfg.get("stop_loss")
        take_profit = strat_cfg.get("take_profit")

        symbol_contexts = []
        for sym in symbols:
            runner = SignalRunner(candle_store, strategy, sym, timeframe)
            executor = SignalExecutor(
                risk_guard, trade_store, sym, volume,
                stop_loss=stop_loss, take_profit=take_profit,
            )
            symbol_contexts.append(SymbolContext(
                symbol=sym,
                timeframe=timeframe,
                runner=runner,
                executor=executor,
            ))

        return cls(
            connection=connection,
            candle_store=candle_store,
            trade_store=trade_store,
            state_reader=state_reader,
            reconciler=reconciler,
            risk_guard=risk_guard,
            symbol_contexts=symbol_contexts,
            config=cfg,
            max_reconnect_failures=max_reconnect_failures,
        )

    def _ensure_connected(self) -> bool:
        """Check MT5 connection, reconnecting if needed.

        Returns True if connected, False if reconnection failed.
        Tracks consecutive failures and activates the kill switch
        when the threshold is reached (circuit breaker pattern).
        """
        if self._connection.is_connected:
            self._consecutive_connect_failures = 0
            return True

        logger.warning("MT5 disconnected — attempting reconnect...")
        try:
            connected = self._connection.connect()
        except Exception:
            logger.exception("MT5 reconnect failed")
            connected = False

        if connected:
            self._consecutive_connect_failures = 0
            return True

        self._consecutive_connect_failures += 1
        logger.error(
            "MT5 reconnect failed (%d/%d)",
            self._consecutive_connect_failures,
            self._max_reconnect_failures,
        )

        if self._consecutive_connect_failures >= self._max_reconnect_failures:
            logger.critical(
                "Circuit breaker tripped — %d consecutive connection failures, "
                "activating kill switch",
                self._consecutive_connect_failures,
            )
            self._risk_guard.kill_switch.activate()

        return False

    def start(self, interval: int = 300) -> None:
        """Run the bot: reconcile, then loop.

        Args:
            interval: Seconds between ticks. Defaults to 300 (5 min).
        """
        self._session_start = datetime.now(timezone.utc)

        # Startup reconciliation — adopts orphaned positions, closes phantoms
        logger.info("Running startup reconciliation...")
        report = self._reconciler.run()
        if not report.is_clean:
            logger.warning(
                "Reconciliation found discrepancies: %d adopted, %d closed",
                report.adopted_count, report.closed_count,
            )

        # Register signal handlers — SIGINT always, SIGTERM best-effort
        signal.signal(signal.SIGINT, self._signal_handler)
        try:
            signal.signal(signal.SIGTERM, self._signal_handler)
        except (ValueError, OSError):
            pass  # SIGTERM not supported on Windows

        # Start Telegram bot if configured
        if self._telegram_bot is not None:
            try:
                self._telegram_bot.start()
            except Exception:
                logger.exception(
                    "Failed to start Telegram bot — continuing without it",
                )
                self._telegram_bot = None

        symbols = [ctx.symbol for ctx in self._symbol_contexts]
        logger.info(
            "Trading bot started — symbols=%s, interval=%ds",
            symbols, interval,
        )

        # Initial tick immediately
        self._tick()

        # Main loop
        while not self._stop_event.is_set():
            self._stop_event.wait(interval)
            if not self._stop_event.is_set():
                self._tick()

        logger.info("Main loop exited.")
        self._shutdown()

    def _tick(self) -> None:
        """Run one tick of the trading loop across all symbols.

        Checks MT5 connection first, then processes each symbol.
        Individual symbol failures are caught and logged — they do not
        crash the bot or skip other symbols.
        """
        if not self._ensure_connected():
            logger.error("MT5 not connected — skipping tick")
            return

        for ctx in self._symbol_contexts:
            try:
                self._tick_symbol(ctx)
            except Exception:
                logger.exception(
                    "Error processing %s — skipping this tick",
                    ctx.symbol,
                )

        self._tick_count += 1
        self._log_heartbeat()

        if self._tick_count % _STATUS_INTERVAL == 0:
            self._log_status()

    def _tick_symbol(self, ctx: SymbolContext) -> None:
        """Fetch, evaluate, and execute for a single symbol."""
        # 1. Fetch fresh candle data
        logger.debug("Fetching candles for %s %s", ctx.symbol, ctx.timeframe)
        self._candle_store.fetch_and_store(ctx.symbol, ctx.timeframe)

        # 1b. Check for stale data
        self._check_stale_candle(ctx.symbol, ctx.timeframe)

        # 2. Evaluate latest signal
        try:
            sig = ctx.runner.latest()
        except ValueError as exc:
            logger.debug(
                "Cannot evaluate %s: %s", ctx.symbol, exc,
            )
            return

        logger.info(
            "Signal for %s: %s (fast=%.5f, slow=%.5f, ts=%s)",
            ctx.symbol, sig.signal, sig.fast_ma, sig.slow_ma, sig.timestamp,
        )

        # 3. Execute if actionable
        if sig.signal == "HOLD":
            return

        result = ctx.executor.execute(sig)
        logger.info(
            "Execution result for %s: action=%s, reason=%s",
            ctx.symbol, result.action, result.reason,
        )

    def _log_heartbeat(self) -> None:
        """Log a brief heartbeat after every tick."""
        try:
            positions = self._state_reader.get_positions()
            pos_count = len(positions)
        except Exception:
            pos_count = -1  # unknown

        logger.info(
            "Tick #%d complete — %d symbol(s), %d open position(s)",
            self._tick_count,
            len(self._symbol_contexts),
            pos_count,
        )

    def _log_status(self) -> None:
        """Log a richer status summary every _STATUS_INTERVAL ticks."""
        lines = [f"--- STATUS (tick #{self._tick_count}) ---"]

        # Open positions
        try:
            positions = self._state_reader.get_positions()
            if positions:
                for pos in positions:
                    direction = "LONG" if pos.type == 0 else "SHORT"
                    lines.append(
                        f"  {pos.symbol} {direction} {pos.volume} lots "
                        f"@ {pos.price_open:.5f} (P&L: {pos.profit:.2f})"
                    )
            else:
                lines.append("  No open positions")
        except Exception:
            lines.append("  (failed to read positions)")

        # Closed trades from store
        try:
            all_trades = self._trade_store.get_all_trades()
            closed = [t for t in all_trades if t.close_time is not None]
            lines.append(f"  Closed trades (all time): {len(closed)}")
        except Exception:
            lines.append("  (failed to read trade store)")

        # Kill switch status
        try:
            killed = self._risk_guard.kill_switch.is_killed
            lines.append(f"  Kill switch: {'ACTIVE' if killed else 'off'}")
        except Exception:
            pass

        logger.info("\n".join(lines))

    def _check_stale_candle(self, symbol: str, timeframe: str) -> None:
        """Warn if the latest candle is older than 2× the expected interval.

        This is a monitoring aid — any failure is swallowed silently so it
        never interferes with the trading loop.
        """
        expected_seconds = _TIMEFRAME_SECONDS.get(timeframe.upper())
        if expected_seconds is None:
            return  # unknown timeframe, skip check

        try:
            latest_ts = self._candle_store.latest_timestamp(symbol, timeframe)
            if latest_ts is None:
                return  # no data yet

            # Ensure timezone-aware comparison
            if latest_ts.tzinfo is None:
                latest_ts = latest_ts.replace(tzinfo=timezone.utc)

            age_seconds = (datetime.now(timezone.utc) - latest_ts).total_seconds()
            threshold = expected_seconds * 2

            if age_seconds > threshold:
                logger.warning(
                    "Stale candle data for %s %s — latest candle is %.0fs old "
                    "(threshold: %ds)",
                    symbol, timeframe, age_seconds, threshold,
                )
        except Exception:
            return  # can't check, don't crash

    def _signal_handler(self, signum, frame):
        """Handle SIGINT/SIGTERM by setting the stop event."""
        logger.info("Received signal %s — initiating shutdown...", signum)
        self.stop()

    def stop(self) -> None:
        """Signal the main loop to exit."""
        self._stop_event.set()

    def _log_session_summary(self) -> None:
        """Log a session summary before shutdown."""
        lines = ["=== SESSION SUMMARY ==="]

        # Duration
        session_start = getattr(self, "_session_start", None)
        if session_start is not None:
            elapsed = datetime.now(timezone.utc) - session_start
            total_seconds = int(elapsed.total_seconds())
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            lines.append(f"  Duration: {hours}h {minutes}m {seconds}s")
        else:
            lines.append("  Duration: unknown (start not recorded)")

        # Tick count
        lines.append(f"  Ticks: {self._tick_count}")

        # Session trades
        try:
            all_trades = self._trade_store.get_all_trades()
            if session_start is not None:
                session_iso = session_start.isoformat()
                session_trades = [
                    t for t in all_trades
                    if t.open_time >= session_iso
                ]
            else:
                session_trades = all_trades

            opened = len(session_trades)
            closed = [t for t in session_trades if t.close_time is not None]
            total_profit = sum(t.profit or 0.0 for t in closed)

            lines.append(f"  Trades opened: {opened}")
            lines.append(f"  Trades closed: {len(closed)}")
            lines.append(f"  Realized P&L: {total_profit:.2f}")
        except Exception:
            lines.append("  (failed to read trade store)")

        # Kill switch status
        try:
            killed = self._risk_guard.kill_switch.is_killed
            lines.append(f"  Kill switch: {'ACTIVE' if killed else 'off'}")
        except Exception:
            pass

        logger.info("\n".join(lines))

    def _shutdown(self) -> None:
        """Close all resources in reverse init order.

        Each cleanup is individually wrapped so one failure does not
        prevent the others from running.
        """
        logger.info("Shutting down...")

        self._log_session_summary()

        if self._telegram_bot is not None:
            try:
                self._telegram_bot.stop()
            except Exception:
                logger.exception("Error stopping Telegram bot")

        try:
            self._candle_store.close()
        except Exception:
            logger.exception("Error closing candle store")

        try:
            self._trade_store.close()
        except Exception:
            logger.exception("Error closing trade store")

        try:
            self._connection.disconnect()
        except Exception:
            logger.exception("Error disconnecting MT5")

        logger.info("Shutdown complete.")


def main():
    import argparse

    from dotenv import load_dotenv

    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run the forex trading bot.",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    parser.add_argument(
        "--interval", type=int, default=300,
        help="Seconds between ticks (default: 300)",
    )
    parser.add_argument(
        "--no-telegram", action="store_true",
        help="Disable the Telegram bot",
    )
    args = parser.parse_args()

    bot = TradingBot.from_config(args.config)

    if not args.no_telegram:
        try:
            from tg_bot.bot import TelegramBot

            tg = TelegramBot(bot)
            bot.set_telegram_bot(tg)
            logger.info("Telegram bot configured")
        except (ImportError, ValueError) as exc:
            logger.warning("Telegram bot disabled: %s", exc)

    bot.start(interval=args.interval)


if __name__ == "__main__":
    main()
