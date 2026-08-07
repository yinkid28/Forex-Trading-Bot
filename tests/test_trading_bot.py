"""Tests for TradingBot — all mocked, no MT5.

Uses MagicMock for all components. Follows patterns from
test_signal_executor.py and test_risk_guard.py.
"""

import logging
import signal
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch, call, PropertyMock

import pytest

from engine.reconciler import ReconciliationReport
from strategy.ma_crossover import Signal
from strategy.signal_executor import ExecutionResult
from trading_bot import SymbolContext, TradingBot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(sig: str) -> Signal:
    return Signal(
        signal=sig,
        fast_ma=1.100,
        slow_ma=1.050,
        timestamp=datetime(2024, 6, 1, 12, 0, 0),
    )


def _make_execution_result(action: str, sig: str = "BUY") -> ExecutionResult:
    return ExecutionResult(
        action=action,
        signal=sig,
        symbol="EURUSD",
        close_result=None,
        open_result=None,
        reason="test",
    )


def _make_reconciliation_report(is_clean: bool = True) -> ReconciliationReport:
    return ReconciliationReport(
        broker_positions=0,
        expected_open=0,
        orphaned=[],
        phantom=[],
        adopted_count=0,
        closed_count=0,
        is_clean=is_clean,
        first_run=False,
        timestamp=datetime(2024, 6, 1, 10, 0, 0),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def runner():
    return MagicMock()


@pytest.fixture
def executor():
    return MagicMock()


@pytest.fixture
def ctx(runner, executor):
    return SymbolContext(
        symbol="EURUSD",
        timeframe="H1",
        runner=runner,
        executor=executor,
    )


@pytest.fixture
def bot(ctx):
    """Create a TradingBot with all mocked components."""
    connection = MagicMock()
    connection.is_connected = True

    reconciler = MagicMock()
    reconciler.run.return_value = _make_reconciliation_report()

    config = {
        "risk_guard": {
            "max_position_size": 0.10,
            "max_daily_loss": 100.0,
            "max_open_trades": 3,
        },
        "strategy": {
            "name": "ma_crossover",
            "fast_period": 20,
            "slow_period": 50,
            "timeframe": "H1",
            "volume": 0.01,
            "symbols": ["EURUSD"],
        },
    }

    return TradingBot(
        connection=connection,
        candle_store=MagicMock(),
        trade_store=MagicMock(),
        state_reader=MagicMock(),
        reconciler=reconciler,
        risk_guard=MagicMock(),
        symbol_contexts=[ctx],
        config=config,
    )


# ---------------------------------------------------------------------------
# TestSymbolContext
# ---------------------------------------------------------------------------

class TestSymbolContext:
    def test_frozen(self, ctx):
        with pytest.raises(AttributeError):
            ctx.symbol = "GBPUSD"


# ---------------------------------------------------------------------------
# TestFromConfig
# ---------------------------------------------------------------------------

class TestFromConfig:
    @patch("trading_bot.SignalExecutor")
    @patch("trading_bot.SignalRunner")
    @patch("trading_bot.MACrossoverStrategy")
    @patch("trading_bot.RiskGuard")
    @patch("trading_bot.LoggingOrderExecutor")
    @patch("trading_bot.OrderExecutor")
    @patch("trading_bot.Reconciler")
    @patch("trading_bot.AccountStateReader")
    @patch("trading_bot.TradeStore")
    @patch("trading_bot.CandleStore")
    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_wires_correctly(
        self, mock_config, mock_mt5, mock_candle_store, mock_trade_store,
        mock_state_reader, mock_reconciler, mock_order_exec,
        mock_logging_exec, mock_risk_guard, mock_strategy,
        mock_signal_runner, mock_signal_executor,
    ):
        mock_config.return_value = {
            "risk_guard": {
                "max_position_size": 0.10,
                "max_daily_loss": 100.0,
                "max_open_trades": 3,
            },
            "strategy": {
                "name": "ma_crossover",
                "fast_period": 20,
                "slow_period": 50,
                "timeframe": "H1",
                "volume": 0.01,
                "symbols": ["EURUSD"],
            },
        }
        mock_mt5.return_value.connect.return_value = True

        bot = TradingBot.from_config("test.yaml")

        mock_mt5.return_value.connect.assert_called_once()
        mock_candle_store.assert_called_once()
        mock_trade_store.assert_called_once()
        mock_strategy.assert_called_once_with(fast_period=20, slow_period=50)
        assert len(bot._symbol_contexts) == 1
        assert bot._symbol_contexts[0].symbol == "EURUSD"

    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_connection_error_on_mt5_fail(self, mock_config, mock_mt5):
        mock_config.return_value = {
            "risk_guard": {},
            "strategy": {"name": "ma_crossover"},
        }
        mock_mt5.return_value.connect.return_value = False

        with pytest.raises(ConnectionError, match="Failed to connect"):
            TradingBot.from_config("test.yaml")

    @patch("trading_bot.AccountStateReader")
    @patch("trading_bot.TradeStore")
    @patch("trading_bot.CandleStore")
    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_unknown_strategy_raises(
        self, mock_config, mock_mt5, mock_cs, mock_ts, mock_asr,
    ):
        mock_config.return_value = {
            "risk_guard": {},
            "strategy": {"name": "rsi_divergence"},
        }
        mock_mt5.return_value.connect.return_value = True

        with pytest.raises(ValueError, match="Unknown strategy"):
            TradingBot.from_config("test.yaml")

    @patch("trading_bot.SignalExecutor")
    @patch("trading_bot.SignalRunner")
    @patch("trading_bot.MACrossoverStrategy")
    @patch("trading_bot.RiskGuard")
    @patch("trading_bot.LoggingOrderExecutor")
    @patch("trading_bot.OrderExecutor")
    @patch("trading_bot.Reconciler")
    @patch("trading_bot.AccountStateReader")
    @patch("trading_bot.TradeStore")
    @patch("trading_bot.CandleStore")
    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_multiple_symbols(
        self, mock_config, mock_mt5, mock_cs, mock_ts, mock_asr,
        mock_reconciler, mock_oe, mock_le, mock_rg, mock_strat,
        mock_runner, mock_executor,
    ):
        mock_config.return_value = {
            "risk_guard": {
                "max_position_size": 0.10,
                "max_daily_loss": 100.0,
                "max_open_trades": 3,
            },
            "strategy": {
                "name": "ma_crossover",
                "fast_period": 20,
                "slow_period": 50,
                "timeframe": "H1",
                "volume": 0.01,
                "symbols": ["EURUSD", "GBPUSD"],
            },
        }
        mock_mt5.return_value.connect.return_value = True

        bot = TradingBot.from_config("test.yaml")

        assert len(bot._symbol_contexts) == 2
        assert bot._symbol_contexts[0].symbol == "EURUSD"
        assert bot._symbol_contexts[1].symbol == "GBPUSD"
        assert mock_runner.call_count == 2
        assert mock_executor.call_count == 2


# ---------------------------------------------------------------------------
# TestEnsureConnected
# ---------------------------------------------------------------------------

class TestEnsureConnected:
    def test_already_connected(self, bot):
        bot._connection.is_connected = True

        assert bot._ensure_connected() is True
        bot._connection.connect.assert_not_called()

    def test_reconnects_on_drop(self, bot):
        bot._connection.is_connected = False
        bot._connection.connect.return_value = True

        assert bot._ensure_connected() is True
        bot._connection.connect.assert_called_once()

    def test_returns_false_on_reconnect_failure(self, bot):
        bot._connection.is_connected = False
        bot._connection.connect.return_value = False

        assert bot._ensure_connected() is False

    def test_returns_false_on_exception(self, bot):
        bot._connection.is_connected = False
        bot._connection.connect.side_effect = RuntimeError("MT5 crashed")

        assert bot._ensure_connected() is False

    def test_connected_resets_failure_counter(self, bot):
        """Successful connection resets the consecutive failure counter."""
        bot._connection.is_connected = False
        bot._connection.connect.return_value = False

        # Accumulate some failures
        bot._ensure_connected()
        bot._ensure_connected()
        assert bot._consecutive_connect_failures == 2

        # Now succeed
        bot._connection.connect.return_value = True
        bot._ensure_connected()
        assert bot._consecutive_connect_failures == 0

    def test_already_connected_resets_failure_counter(self, bot):
        """Being already connected resets the counter too."""
        bot._consecutive_connect_failures = 3
        bot._connection.is_connected = True

        bot._ensure_connected()
        assert bot._consecutive_connect_failures == 0


# ---------------------------------------------------------------------------
# TestCircuitBreaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_activates_kill_switch_at_threshold(self):
        """Kill switch triggers after max_reconnect_failures consecutive failures."""
        conn = MagicMock()
        conn.is_connected = False
        conn.connect.return_value = False

        risk_guard = MagicMock()

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=risk_guard,
            symbol_contexts=[],
            config={},
            max_reconnect_failures=3,
        )

        bot._ensure_connected()  # 1
        bot._ensure_connected()  # 2
        risk_guard.kill_switch.activate.assert_not_called()

        bot._ensure_connected()  # 3 — threshold reached
        risk_guard.kill_switch.activate.assert_called_once()

    def test_does_not_trip_below_threshold(self):
        """Kill switch not activated when failures < threshold."""
        conn = MagicMock()
        conn.is_connected = False
        conn.connect.return_value = False

        risk_guard = MagicMock()

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=risk_guard,
            symbol_contexts=[],
            config={},
            max_reconnect_failures=5,
        )

        for _ in range(4):
            bot._ensure_connected()

        risk_guard.kill_switch.activate.assert_not_called()

    def test_resets_on_successful_reconnect(self):
        """Counter resets to 0 after a successful reconnect."""
        conn = MagicMock()
        conn.is_connected = False
        conn.connect.return_value = False

        risk_guard = MagicMock()

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=risk_guard,
            symbol_contexts=[],
            config={},
            max_reconnect_failures=3,
        )

        # 2 failures
        bot._ensure_connected()
        bot._ensure_connected()
        assert bot._consecutive_connect_failures == 2

        # Reconnect succeeds — resets
        conn.connect.return_value = True
        bot._ensure_connected()
        assert bot._consecutive_connect_failures == 0

        # 2 more failures — still below threshold
        conn.connect.return_value = False
        bot._ensure_connected()
        bot._ensure_connected()
        risk_guard.kill_switch.activate.assert_not_called()

    def test_exception_counts_as_failure(self):
        """Exceptions during connect increment the failure counter."""
        conn = MagicMock()
        conn.is_connected = False
        conn.connect.side_effect = RuntimeError("MT5 crashed")

        risk_guard = MagicMock()

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=risk_guard,
            symbol_contexts=[],
            config={},
            max_reconnect_failures=2,
        )

        bot._ensure_connected()  # 1 — exception
        bot._ensure_connected()  # 2 — threshold
        risk_guard.kill_switch.activate.assert_called_once()

    def test_circuit_breaker_logs_critical(self, caplog):
        """CRITICAL log when circuit breaker trips."""
        conn = MagicMock()
        conn.is_connected = False
        conn.connect.return_value = False

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=MagicMock(),
            symbol_contexts=[],
            config={},
            max_reconnect_failures=2,
        )

        with caplog.at_level(logging.CRITICAL, logger="trading_bot"):
            bot._ensure_connected()
            bot._ensure_connected()

        assert "Circuit breaker tripped" in caplog.text


# ---------------------------------------------------------------------------
# TestHeartbeatAndStatus
# ---------------------------------------------------------------------------

class TestHeartbeatAndStatus:
    def test_tick_count_increments(self, bot, runner):
        runner.latest.return_value = _make_signal("HOLD")

        assert bot._tick_count == 0
        bot._tick()
        assert bot._tick_count == 1
        bot._tick()
        assert bot._tick_count == 2
        bot._tick()
        assert bot._tick_count == 3

    def test_heartbeat_logged_every_tick(self, bot, runner, caplog):
        runner.latest.return_value = _make_signal("HOLD")
        bot._state_reader.get_positions.return_value = []

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._tick()

        assert "Tick #1 complete" in caplog.text
        assert "1 symbol(s)" in caplog.text

    def test_status_logged_at_interval(self, bot, runner, caplog):
        """Richer status fires at tick 12 (every _STATUS_INTERVAL ticks)."""
        runner.latest.return_value = _make_signal("HOLD")
        bot._state_reader.get_positions.return_value = []
        bot._trade_store.get_all_trades.return_value = []

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            for _ in range(12):
                bot._tick()

        assert "--- STATUS (tick #12) ---" in caplog.text

    def test_status_not_logged_before_interval(self, bot, runner, caplog):
        runner.latest.return_value = _make_signal("HOLD")
        bot._state_reader.get_positions.return_value = []

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            for _ in range(11):
                bot._tick()

        assert "--- STATUS" not in caplog.text

    def test_status_shows_positions(self, bot, runner, caplog):
        """Status summary includes open position details."""
        from engine.account_state import Position

        runner.latest.return_value = _make_signal("HOLD")
        pos = Position(
            ticket=100001, symbol="EURUSD", type=0, volume=0.01,
            price_open=1.10000, price_current=1.10050, profit=0.50,
            sl=0.0, tp=0.0,
            time_open=datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
            magic=100000, comment="",
        )
        bot._state_reader.get_positions.return_value = [pos]
        bot._trade_store.get_all_trades.return_value = []

        # Fast-forward tick count to trigger status
        bot._tick_count = 11

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._tick()

        assert "EURUSD LONG 0.01 lots" in caplog.text

    def test_heartbeat_handles_position_read_failure(self, bot, runner, caplog):
        """Heartbeat doesn't crash if get_positions raises."""
        runner.latest.return_value = _make_signal("HOLD")
        bot._state_reader.get_positions.side_effect = RuntimeError("MT5 error")

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._tick()  # should not raise

        assert "Tick #1 complete" in caplog.text


# ---------------------------------------------------------------------------
# TestStaleCandleDetection
# ---------------------------------------------------------------------------

class TestStaleCandleDetection:
    def test_stale_candle_warning(self, bot, caplog):
        """Warns when latest candle is older than 2× the expected interval."""
        stale_time = datetime.now(timezone.utc) - timedelta(hours=3)
        bot._candle_store.latest_timestamp.return_value = stale_time

        ctx = bot._symbol_contexts[0]

        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot._check_stale_candle(ctx.symbol, ctx.timeframe)

        assert "Stale candle data" in caplog.text

    def test_fresh_candle_no_warning(self, bot, caplog):
        """No warning when candle is within threshold."""
        fresh_time = datetime.now(timezone.utc) - timedelta(minutes=30)
        bot._candle_store.latest_timestamp.return_value = fresh_time

        ctx = bot._symbol_contexts[0]

        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot._check_stale_candle(ctx.symbol, ctx.timeframe)

        assert "Stale candle data" not in caplog.text

    def test_no_data_no_warning(self, bot, caplog):
        """No warning when there's no candle data yet."""
        bot._candle_store.latest_timestamp.return_value = None

        ctx = bot._symbol_contexts[0]

        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot._check_stale_candle(ctx.symbol, ctx.timeframe)

        assert "Stale candle data" not in caplog.text

    def test_unknown_timeframe_no_warning(self, bot, caplog):
        """No warning for unknown timeframes — skip the check."""
        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot._check_stale_candle("EURUSD", "MN1")

        assert "Stale candle data" not in caplog.text

    def test_naive_timestamp_handled(self, bot, caplog):
        """Naive timestamps (no tzinfo) are treated as UTC."""
        stale_time = datetime.now() - timedelta(hours=5)  # naive
        bot._candle_store.latest_timestamp.return_value = stale_time

        ctx = bot._symbol_contexts[0]

        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot._check_stale_candle(ctx.symbol, ctx.timeframe)

        assert "Stale candle data" in caplog.text


# ---------------------------------------------------------------------------
# TestTick
# ---------------------------------------------------------------------------

class TestTick:
    def test_happy_path(self, bot, runner, executor):
        runner.latest.return_value = _make_signal("BUY")
        executor.execute.return_value = _make_execution_result("opened_buy")

        bot._tick()

        bot._candle_store.fetch_and_store.assert_called_once_with("EURUSD", "H1")
        runner.latest.assert_called_once()
        executor.execute.assert_called_once()

    def test_hold_skips_execute(self, bot, runner, executor):
        runner.latest.return_value = _make_signal("HOLD")

        bot._tick()

        runner.latest.assert_called_once()
        executor.execute.assert_not_called()

    def test_value_error_from_latest_logged_debug(self, bot, runner, executor,
                                                   caplog):
        runner.latest.side_effect = ValueError("Not enough data")

        with caplog.at_level(logging.DEBUG, logger="trading_bot"):
            bot._tick()

        executor.execute.assert_not_called()
        assert "Cannot evaluate" in caplog.text

    def test_disconnected_skips_entire_tick(self, bot, runner):
        bot._connection.is_connected = False
        bot._connection.connect.return_value = False

        bot._tick()

        bot._candle_store.fetch_and_store.assert_not_called()
        runner.latest.assert_not_called()

    def test_exception_does_not_crash(self, bot, runner, executor):
        runner.latest.side_effect = RuntimeError("Unexpected")

        # Should not raise
        bot._tick()


# ---------------------------------------------------------------------------
# TestTickSymbol
# ---------------------------------------------------------------------------

class TestTickSymbol:
    def test_fetch_before_evaluate(self, bot, ctx, runner):
        call_order = []
        bot._candle_store.fetch_and_store.side_effect = (
            lambda *a, **k: call_order.append("fetch")
        )

        def _track_latest():
            call_order.append("latest")
            return _make_signal("HOLD")

        runner.latest.side_effect = _track_latest

        bot._tick_symbol(ctx)

        assert call_order == ["fetch", "latest"]

    def test_hold_skips_execution(self, bot, ctx, runner, executor):
        runner.latest.return_value = _make_signal("HOLD")

        bot._tick_symbol(ctx)

        executor.execute.assert_not_called()

    def test_buy_goes_to_executor(self, bot, ctx, runner, executor):
        runner.latest.return_value = _make_signal("BUY")
        executor.execute.return_value = _make_execution_result("opened_buy")

        bot._tick_symbol(ctx)

        executor.execute.assert_called_once()
        sig_arg = executor.execute.call_args[0][0]
        assert sig_arg.signal == "BUY"

    def test_sell_goes_to_executor(self, bot, ctx, runner, executor):
        runner.latest.return_value = _make_signal("SELL")
        executor.execute.return_value = _make_execution_result(
            "opened_sell", "SELL",
        )

        bot._tick_symbol(ctx)

        executor.execute.assert_called_once()
        sig_arg = executor.execute.call_args[0][0]
        assert sig_arg.signal == "SELL"


# ---------------------------------------------------------------------------
# TestStart
# ---------------------------------------------------------------------------

class TestStart:
    def test_reconciler_runs_first(self, bot):
        """Reconciler must run before any ticks."""
        bot._stop_event.set()  # Exit immediately

        bot.start(interval=1)

        bot._reconciler.run.assert_called_once()

    def test_first_tick_immediate(self, bot, runner, executor):
        """First tick happens before the wait loop."""
        runner.latest.return_value = _make_signal("HOLD")
        bot._stop_event.set()  # Exit after first tick

        bot.start(interval=1)

        runner.latest.assert_called()

    def test_stop_exits_loop(self, bot):
        bot._stop_event.set()

        # Should return without hanging
        bot.start(interval=1)

    def test_shutdown_called_after_loop(self, bot):
        bot._stop_event.set()

        with patch.object(bot, "_shutdown") as mock_shutdown:
            bot.start(interval=1)
            mock_shutdown.assert_called_once()

    def test_reconciliation_warning_on_discrepancies(self, bot, caplog):
        bot._reconciler.run.return_value = _make_reconciliation_report(
            is_clean=False,
        )
        bot._stop_event.set()

        with caplog.at_level(logging.WARNING, logger="trading_bot"):
            bot.start(interval=1)

        assert "discrepancies" in caplog.text


# ---------------------------------------------------------------------------
# TestShutdown
# ---------------------------------------------------------------------------

class TestShutdown:
    def test_all_resources_closed(self, bot):
        bot._shutdown()

        bot._candle_store.close.assert_called_once()
        bot._trade_store.close.assert_called_once()
        bot._connection.disconnect.assert_called_once()

    def test_exception_in_one_does_not_prevent_others(self, bot):
        bot._candle_store.close.side_effect = RuntimeError("DB error")

        bot._shutdown()

        # trade_store and connection should still be closed
        bot._trade_store.close.assert_called_once()
        bot._connection.disconnect.assert_called_once()

    def test_exception_in_trade_store_does_not_prevent_disconnect(self, bot):
        bot._trade_store.close.side_effect = RuntimeError("DB error")

        bot._shutdown()

        bot._connection.disconnect.assert_called_once()


# ---------------------------------------------------------------------------
# TestSessionSummary
# ---------------------------------------------------------------------------

class TestSessionSummary:
    def test_session_summary_logged_on_shutdown(self, bot, caplog):
        """SESSION SUMMARY appears in logs during shutdown."""
        bot._session_start = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
        bot._trade_store.get_all_trades.return_value = []

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._shutdown()

        assert "SESSION SUMMARY" in caplog.text
        assert "Duration:" in caplog.text
        assert "Ticks: 0" in caplog.text

    def test_session_summary_with_trades(self, bot, caplog):
        """Session summary includes trade counts and P&L."""
        from engine.trade_store import TradeRecord

        bot._session_start = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
        trade = TradeRecord(
            ticket=100001, symbol="EURUSD", order_type=0, volume=0.01,
            open_price=1.10000, open_time="2024-06-01T11:00:00+00:00",
            open_order_ticket=200001, open_deal_ticket=300001,
            close_price=1.10050, close_time="2024-06-01T12:00:00+00:00",
            close_order_ticket=200002, close_deal_ticket=300002,
            profit=5.0, sl=0.0, tp=0.0, magic=100000, comment="",
            status="closed", source="bot", closed_by="bot",
        )
        bot._trade_store.get_all_trades.return_value = [trade]

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._shutdown()

        assert "Trades opened: 1" in caplog.text
        assert "Trades closed: 1" in caplog.text
        assert "Realized P&L: 5.00" in caplog.text

    def test_session_summary_no_session_start(self, bot, caplog):
        """Summary works even if _session_start was never set."""
        bot._trade_store.get_all_trades.return_value = []

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._shutdown()  # should not raise

        assert "SESSION SUMMARY" in caplog.text

    def test_session_summary_trade_store_failure(self, bot, caplog):
        """Summary handles trade store read failure gracefully."""
        bot._session_start = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
        bot._trade_store.get_all_trades.side_effect = RuntimeError("DB locked")

        with caplog.at_level(logging.INFO, logger="trading_bot"):
            bot._shutdown()  # should not raise

        assert "SESSION SUMMARY" in caplog.text
        assert "failed to read trade store" in caplog.text


# ---------------------------------------------------------------------------
# TestSignalHandler
# ---------------------------------------------------------------------------

class TestSignalHandler:
    def test_sets_stop_event(self, bot):
        assert not bot._stop_event.is_set()

        bot._signal_handler(signal.SIGINT, None)

        assert bot._stop_event.is_set()


# ---------------------------------------------------------------------------
# TestErrorIsolation
# ---------------------------------------------------------------------------

class TestErrorIsolation:
    def test_first_symbol_error_does_not_skip_second(self):
        """Two symbols: first raises, second must still be processed."""
        conn = MagicMock()
        conn.is_connected = True

        runner_a = MagicMock()
        runner_a.latest.side_effect = RuntimeError("Symbol A broke")

        runner_b = MagicMock()
        runner_b.latest.return_value = _make_signal("BUY")

        executor_b = MagicMock()
        executor_b.execute.return_value = _make_execution_result("opened_buy")

        ctx_a = SymbolContext(
            symbol="EURUSD", timeframe="H1",
            runner=runner_a, executor=MagicMock(),
        )
        ctx_b = SymbolContext(
            symbol="GBPUSD", timeframe="H1",
            runner=runner_b, executor=executor_b,
        )

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=MagicMock(),
            symbol_contexts=[ctx_a, ctx_b],
            config={"strategy": {"timeframe": "H1"}},
        )

        bot._tick()

        # Symbol B should still have been processed
        runner_b.latest.assert_called_once()
        executor_b.execute.assert_called_once()

    def test_executor_exception_does_not_crash(self):
        """Exception in executor is caught, bot continues."""
        conn = MagicMock()
        conn.is_connected = True

        runner = MagicMock()
        runner.latest.return_value = _make_signal("BUY")

        executor = MagicMock()
        executor.execute.side_effect = RuntimeError("Executor blew up")

        ctx = SymbolContext(
            symbol="EURUSD", timeframe="H1",
            runner=runner, executor=executor,
        )

        bot = TradingBot(
            connection=conn,
            candle_store=MagicMock(),
            trade_store=MagicMock(),
            state_reader=MagicMock(),
            reconciler=MagicMock(),
            risk_guard=MagicMock(),
            symbol_contexts=[ctx],
            config={"strategy": {"timeframe": "H1"}},
        )

        # Should not raise
        bot._tick()


# ---------------------------------------------------------------------------
# TestSLTPConfigWiring
# ---------------------------------------------------------------------------

class TestSLTPConfigWiring:
    """SL/TP values from config reach SignalExecutor."""

    @patch("trading_bot.SignalExecutor")
    @patch("trading_bot.SignalRunner")
    @patch("trading_bot.MACrossoverStrategy")
    @patch("trading_bot.RiskGuard")
    @patch("trading_bot.LoggingOrderExecutor")
    @patch("trading_bot.OrderExecutor")
    @patch("trading_bot.Reconciler")
    @patch("trading_bot.AccountStateReader")
    @patch("trading_bot.TradeStore")
    @patch("trading_bot.CandleStore")
    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_sl_tp_from_config(
        self, mock_config, mock_mt5, mock_cs, mock_ts, mock_asr,
        mock_reconciler, mock_oe, mock_le, mock_rg, mock_strat,
        mock_runner, mock_executor,
    ):
        """Config with stop_loss/take_profit passes them to SignalExecutor."""
        mock_config.return_value = {
            "risk_guard": {
                "max_position_size": 0.10,
                "max_daily_loss": 100.0,
                "max_open_trades": 3,
            },
            "strategy": {
                "name": "ma_crossover",
                "fast_period": 20,
                "slow_period": 50,
                "timeframe": "H1",
                "volume": 0.01,
                "stop_loss": 0.0050,
                "take_profit": 0.0100,
                "symbols": ["EURUSD"],
            },
        }
        mock_mt5.return_value.connect.return_value = True

        TradingBot.from_config("test.yaml")

        mock_executor.assert_called_once_with(
            mock_rg.return_value,
            mock_ts.return_value,
            "EURUSD",
            0.01,
            stop_loss=0.0050,
            take_profit=0.0100,
        )

    @patch("trading_bot.SignalExecutor")
    @patch("trading_bot.SignalRunner")
    @patch("trading_bot.MACrossoverStrategy")
    @patch("trading_bot.RiskGuard")
    @patch("trading_bot.LoggingOrderExecutor")
    @patch("trading_bot.OrderExecutor")
    @patch("trading_bot.Reconciler")
    @patch("trading_bot.AccountStateReader")
    @patch("trading_bot.TradeStore")
    @patch("trading_bot.CandleStore")
    @patch("trading_bot.MT5Connection")
    @patch("trading_bot.load_config")
    def test_no_sl_tp_in_config_passes_none(
        self, mock_config, mock_mt5, mock_cs, mock_ts, mock_asr,
        mock_reconciler, mock_oe, mock_le, mock_rg, mock_strat,
        mock_runner, mock_executor,
    ):
        """Config without stop_loss/take_profit passes None."""
        mock_config.return_value = {
            "risk_guard": {
                "max_position_size": 0.10,
                "max_daily_loss": 100.0,
                "max_open_trades": 3,
            },
            "strategy": {
                "name": "ma_crossover",
                "fast_period": 20,
                "slow_period": 50,
                "timeframe": "H1",
                "volume": 0.01,
                "symbols": ["EURUSD"],
            },
        }
        mock_mt5.return_value.connect.return_value = True

        TradingBot.from_config("test.yaml")

        mock_executor.assert_called_once_with(
            mock_rg.return_value,
            mock_ts.return_value,
            "EURUSD",
            0.01,
            stop_loss=None,
            take_profit=None,
        )


# ---------------------------------------------------------------------------
# TestTelegramIntegration
# ---------------------------------------------------------------------------

class TestTelegramIntegration:
    """Tests for Telegram bot integration into TradingBot lifecycle."""

    def test_set_telegram_bot(self, bot):
        tg = MagicMock()
        bot.set_telegram_bot(tg)
        assert bot._telegram_bot is tg

    def test_telegram_bot_default_none(self, bot):
        assert bot._telegram_bot is None

    def test_telegram_started_in_start(self, bot):
        tg = MagicMock()
        bot.set_telegram_bot(tg)

        # Make the bot exit immediately after first tick
        bot._stop_event.set()
        bot.start()

        tg.start.assert_called_once()

    def test_telegram_stopped_in_shutdown(self, bot):
        tg = MagicMock()
        bot.set_telegram_bot(tg)

        bot._shutdown()

        tg.stop.assert_called_once()

    def test_telegram_start_failure_continues(self, bot, caplog):
        tg = MagicMock()
        tg.start.side_effect = RuntimeError("Telegram down")
        bot.set_telegram_bot(tg)

        bot._stop_event.set()
        with caplog.at_level(logging.ERROR):
            bot.start()

        assert "Failed to start Telegram bot" in caplog.text
        # Bot should have cleared telegram_bot reference
        assert bot._telegram_bot is None

    def test_telegram_stop_failure_continues(self, bot, caplog):
        tg = MagicMock()
        tg.stop.side_effect = RuntimeError("Telegram stop error")
        bot.set_telegram_bot(tg)

        with caplog.at_level(logging.ERROR):
            bot._shutdown()

        assert "Error stopping Telegram bot" in caplog.text

    def test_no_telegram_shutdown_safe(self, bot):
        # No telegram bot set — shutdown should not crash
        bot._shutdown()
