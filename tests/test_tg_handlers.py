"""Tests for tg_bot.handlers — Telegram command handlers."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tg_bot import handlers
from tg_bot.handlers import (
    cmd_help,
    cmd_kill,
    cmd_pnl,
    cmd_positions,
    cmd_resume,
    cmd_status,
    set_authorized_user,
)

AUTHORIZED_ID = 12345


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _set_authorized_user():
    """Set and reset the authorized user for every test."""
    set_authorized_user(AUTHORIZED_ID)
    yield
    handlers.AUTHORIZED_USER_ID = None


def _make_update(user_id: int = AUTHORIZED_ID) -> MagicMock:
    """Create a mock Telegram Update with a specific user ID."""
    update = MagicMock()
    update.effective_user.id = user_id
    update.message.reply_text = AsyncMock()
    return update


def _make_context(trading_bot: MagicMock | None = None) -> MagicMock:
    """Create a mock Telegram context with a trading bot reference."""
    ctx = MagicMock()
    bot = trading_bot or _make_trading_bot()
    ctx.bot_data = {"trading_bot": bot}
    return ctx


def _make_trading_bot() -> MagicMock:
    """Create a mock TradingBot with typical attributes."""
    bot = MagicMock()
    bot._tick_count = 10
    bot._session_start = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    bot._connection.is_connected = True
    bot._risk_guard.kill_switch.is_killed = False
    bot._symbol_contexts = [
        SimpleNamespace(symbol="EURUSD"),
    ]
    bot._state_reader.get_positions.return_value = []
    bot._trade_store.get_all_trades.return_value = []
    bot._state_reader.get_account_info.return_value = SimpleNamespace(
        balance=10000.0, equity=10050.0, profit=50.0, currency="USD",
    )
    return bot


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

class TestAuthorization:
    @pytest.mark.asyncio
    async def test_unauthorized_user_ignored(self):
        update = _make_update(user_id=99999)
        context = _make_context()
        await cmd_status(update, context)
        update.message.reply_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_authorized_user_set(self):
        handlers.AUTHORIZED_USER_ID = None
        update = _make_update(user_id=AUTHORIZED_ID)
        context = _make_context()
        await cmd_status(update, context)
        update.message.reply_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_effective_user(self):
        update = _make_update()
        update.effective_user = None
        context = _make_context()
        await cmd_status(update, context)
        update.message.reply_text.assert_not_called()


# ---------------------------------------------------------------------------
# /status
# ---------------------------------------------------------------------------

class TestCmdStatus:
    @pytest.mark.asyncio
    async def test_happy_path(self):
        update = _make_update()
        context = _make_context()
        await cmd_status(update, context)

        reply = update.message.reply_text
        reply.assert_called_once()
        text = reply.call_args[0][0]
        assert "ALIVE" in text
        assert "10" in text  # tick count
        assert "EURUSD" in text

    @pytest.mark.asyncio
    async def test_no_session_start(self):
        bot = _make_trading_bot()
        del bot._session_start
        update = _make_update()
        context = _make_context(bot)
        await cmd_status(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "ALIVE" in text
        assert "Uptime" not in text

    @pytest.mark.asyncio
    async def test_exception_sends_error(self):
        bot = _make_trading_bot()
        # Make is_connected raise
        type(bot._connection).is_connected = property(
            lambda self: (_ for _ in ()).throw(RuntimeError("MT5 down")),
        )
        update = _make_update()
        context = _make_context(bot)
        await cmd_status(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Failed" in text


# ---------------------------------------------------------------------------
# /positions
# ---------------------------------------------------------------------------

class TestCmdPositions:
    @pytest.mark.asyncio
    async def test_empty(self):
        update = _make_update()
        context = _make_context()
        await cmd_positions(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "No open positions" in text

    @pytest.mark.asyncio
    async def test_with_positions(self):
        bot = _make_trading_bot()
        bot._state_reader.get_positions.return_value = [
            SimpleNamespace(
                symbol="EURUSD", type=0, volume=0.01,
                price_open=1.10000, price_current=1.10100,
                profit=1.00, sl=1.09500, tp=1.10500,
            ),
        ]
        update = _make_update()
        context = _make_context(bot)
        await cmd_positions(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "EURUSD" in text
        assert "BUY" in text

    @pytest.mark.asyncio
    async def test_read_failure(self):
        bot = _make_trading_bot()
        bot._state_reader.get_positions.side_effect = RuntimeError("MT5 error")
        update = _make_update()
        context = _make_context(bot)
        await cmd_positions(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Failed" in text


# ---------------------------------------------------------------------------
# /pnl
# ---------------------------------------------------------------------------

class TestCmdPnl:
    @pytest.mark.asyncio
    async def test_no_trades(self):
        update = _make_update()
        context = _make_context()
        await cmd_pnl(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "No closed trades" in text

    @pytest.mark.asyncio
    async def test_with_trades(self):
        bot = _make_trading_bot()
        bot._trade_store.get_all_trades.return_value = [
            SimpleNamespace(profit=10.0, close_time="2024-01-01T12:00:00"),
            SimpleNamespace(profit=-5.0, close_time="2024-01-01T13:00:00"),
            SimpleNamespace(profit=None, close_time=None),  # open trade
        ]
        update = _make_update()
        context = _make_context(bot)
        await cmd_pnl(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Closed trades: 2" in text

    @pytest.mark.asyncio
    async def test_trade_store_failure(self):
        bot = _make_trading_bot()
        bot._trade_store.get_all_trades.side_effect = RuntimeError("DB locked")
        update = _make_update()
        context = _make_context(bot)
        await cmd_pnl(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Failed" in text

    @pytest.mark.asyncio
    async def test_account_info_failure_still_shows_trades(self):
        bot = _make_trading_bot()
        bot._trade_store.get_all_trades.return_value = [
            SimpleNamespace(profit=10.0, close_time="2024-01-01T12:00:00"),
        ]
        bot._state_reader.get_account_info.side_effect = RuntimeError("MT5 down")
        update = _make_update()
        context = _make_context(bot)
        await cmd_pnl(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Closed trades: 1" in text
        assert "Balance" not in text  # account info failed gracefully


# ---------------------------------------------------------------------------
# /kill
# ---------------------------------------------------------------------------

class TestCmdKill:
    @pytest.mark.asyncio
    async def test_activates_kill_switch(self):
        bot = _make_trading_bot()
        report = SimpleNamespace(
            total_positions=1, closed_count=1, failed_count=0,
            results=[], all_closed=True,
        )
        bot._risk_guard.kill_switch.activate.return_value = report
        update = _make_update()
        context = _make_context(bot)
        await cmd_kill(update, context)

        bot._risk_guard.kill_switch.activate.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert "ACTIVATED" in text

    @pytest.mark.asyncio
    async def test_already_active(self):
        bot = _make_trading_bot()
        bot._risk_guard.kill_switch.is_killed = True
        update = _make_update()
        context = _make_context(bot)
        await cmd_kill(update, context)

        bot._risk_guard.kill_switch.activate.assert_not_called()
        text = update.message.reply_text.call_args[0][0]
        assert "already active" in text

    @pytest.mark.asyncio
    async def test_activate_failure(self):
        bot = _make_trading_bot()
        bot._risk_guard.kill_switch.activate.side_effect = RuntimeError("MT5 error")
        update = _make_update()
        context = _make_context(bot)
        await cmd_kill(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Failed" in text


# ---------------------------------------------------------------------------
# /resume
# ---------------------------------------------------------------------------

class TestCmdResume:
    @pytest.mark.asyncio
    async def test_resets_kill_switch(self):
        bot = _make_trading_bot()
        bot._risk_guard.kill_switch.is_killed = True
        update = _make_update()
        context = _make_context(bot)
        await cmd_resume(update, context)

        bot._risk_guard.kill_switch.reset.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert "RESET" in text

    @pytest.mark.asyncio
    async def test_not_active(self):
        update = _make_update()
        context = _make_context()
        await cmd_resume(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "not active" in text

    @pytest.mark.asyncio
    async def test_reset_failure(self):
        bot = _make_trading_bot()
        bot._risk_guard.kill_switch.is_killed = True
        bot._risk_guard.kill_switch.reset.side_effect = RuntimeError("file error")
        update = _make_update()
        context = _make_context(bot)
        await cmd_resume(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Failed" in text


# ---------------------------------------------------------------------------
# /help
# ---------------------------------------------------------------------------

class TestCmdHelp:
    @pytest.mark.asyncio
    async def test_lists_commands(self):
        update = _make_update()
        context = _make_context()
        await cmd_help(update, context)

        text = update.message.reply_text.call_args[0][0]
        for cmd in ["/status", "/positions", "/pnl", "/kill", "/resume", "/help"]:
            assert cmd in text
