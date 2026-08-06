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
        )

    def _ensure_connected(self) -> bool:
        """Check MT5 connection, reconnecting if needed.

        Returns True if connected, False if reconnection failed.
        Follows the pattern from CandleScheduler._ensure_connected().
        """
        if self._connection.is_connected:
            return True

        logger.warning("MT5 disconnected — attempting reconnect...")
        try:
            return self._connection.connect()
        except Exception:
            logger.exception("MT5 reconnect failed")
            return False

    def start(self, interval: int = 300) -> None:
        """Run the bot: reconcile, then loop.

        Args:
            interval: Seconds between ticks. Defaults to 300 (5 min).
        """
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

    def _tick_symbol(self, ctx: SymbolContext) -> None:
        """Fetch, evaluate, and execute for a single symbol."""
        # 1. Fetch fresh candle data
        logger.debug("Fetching candles for %s %s", ctx.symbol, ctx.timeframe)
        self._candle_store.fetch_and_store(ctx.symbol, ctx.timeframe)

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

    def _signal_handler(self, signum, frame):
        """Handle SIGINT/SIGTERM by setting the stop event."""
        logger.info("Received signal %s — initiating shutdown...", signum)
        self.stop()

    def stop(self) -> None:
        """Signal the main loop to exit."""
        self._stop_event.set()

    def _shutdown(self) -> None:
        """Close all resources in reverse init order.

        Each cleanup is individually wrapped so one failure does not
        prevent the others from running.
        """
        logger.info("Shutting down...")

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
    args = parser.parse_args()

    bot = TradingBot.from_config(args.config)
    bot.start(interval=args.interval)


if __name__ == "__main__":
    main()
