"""Tests for TradingBot — all mocked, no MT5.

Uses MagicMock for all components. Follows patterns from
test_signal_executor.py and test_risk_guard.py.
"""

import logging
import signal
from datetime import datetime
from unittest.mock import MagicMock, patch, call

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
