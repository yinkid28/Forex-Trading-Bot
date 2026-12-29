"""Tests for tg_bot.bot — TelegramBot lifecycle and thread management."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from telegram.error import TimedOut

from tg_bot.bot import TelegramBot, _on_error


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_missing_token_raises(self):
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="token"):
                TelegramBot(MagicMock(), token="", authorized_user_id=12345)

    def test_missing_user_id_raises(self):
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="user ID"):
                TelegramBot(MagicMock(), token="fake-token", authorized_user_id=0)

    def test_invalid_user_id_raises(self):
        with patch.dict(
            "os.environ",
            {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_AUTHORIZED_USER_ID": "abc"},
        ):
            with pytest.raises(ValueError, match="Invalid"):
                TelegramBot(MagicMock())

    def test_reads_from_env(self):
        with patch.dict(
            "os.environ",
            {"TELEGRAM_BOT_TOKEN": "env-token", "TELEGRAM_AUTHORIZED_USER_ID": "99"},
        ):
            tg = TelegramBot(MagicMock())
            assert tg._token == "env-token"
            assert tg._authorized_user_id == 99

    def test_params_override_env(self):
        with patch.dict(
            "os.environ",
            {"TELEGRAM_BOT_TOKEN": "env-token", "TELEGRAM_AUTHORIZED_USER_ID": "99"},
        ):
            tg = TelegramBot(
                MagicMock(), token="param-token", authorized_user_id=42,
            )
            assert tg._token == "param-token"
            assert tg._authorized_user_id == 42

    def test_stores_trading_bot_reference(self):
        bot = MagicMock()
        tg = TelegramBot(bot, token="tok", authorized_user_id=1)
        assert tg._trading_bot is bot


# ---------------------------------------------------------------------------
# Application build
# ---------------------------------------------------------------------------

class TestBuildApplication:
    def test_registers_all_handlers(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)

        with patch("tg_bot.bot.Application") as MockApp:
            mock_app = MagicMock()
            MockApp.builder.return_value.token.return_value.build.return_value = mock_app

            app = tg._build_application()

            # 7 handlers: status, positions, pnl, kill, resume, help, start
            assert mock_app.add_handler.call_count == 7

    def test_stores_trading_bot_in_bot_data(self):
        bot = MagicMock()
        tg = TelegramBot(bot, token="tok", authorized_user_id=1)

        with patch("tg_bot.bot.Application") as MockApp:
            mock_app = MagicMock()
            mock_app.bot_data = {}
            MockApp.builder.return_value.token.return_value.build.return_value = mock_app

            tg._build_application()

            assert mock_app.bot_data["trading_bot"] is bot

    def test_registers_error_handler_on_real_application(self):
        # Real Application (no network on build) so we exercise PTB's API,
        # not just a mock that accepts any call.
        tg = TelegramBot(MagicMock(), token="123:fake", authorized_user_id=1)
        app = tg._build_application()
        assert _on_error in app.error_handlers


# ---------------------------------------------------------------------------
# Token leak prevention + error handling
# ---------------------------------------------------------------------------

@pytest.fixture
def restore_http_log_levels():
    names = ("httpx", "httpcore")
    saved = {n: logging.getLogger(n).level for n in names}
    yield
    for n, level in saved.items():
        logging.getLogger(n).setLevel(level)


class TestTokenNotLogged:
    def test_request_urls_not_logged_after_build(
        self, caplog, restore_http_log_levels,
    ):
        logging.getLogger("httpx").setLevel(logging.NOTSET)
        tg = TelegramBot(MagicMock(), token="123:secret-token", authorized_user_id=1)
        tg._build_application()

        # Mimic what httpx logs for every Telegram request
        with caplog.at_level(logging.INFO):
            logging.getLogger("httpx").info(
                'HTTP Request: POST https://api.telegram.org/bot123:secret-token/getUpdates "HTTP/1.1 200 OK"',
            )

        assert "secret-token" not in caplog.text

    def test_httpx_warnings_still_logged(self, caplog, restore_http_log_levels):
        tg = TelegramBot(MagicMock(), token="123:fake", authorized_user_id=1)
        tg._build_application()

        with caplog.at_level(logging.INFO):
            logging.getLogger("httpx").warning("something went wrong")

        assert "something went wrong" in caplog.text


class TestErrorHandler:
    async def test_network_timeout_logs_single_warning(self, caplog):
        context = MagicMock()
        context.error = TimedOut()

        with caplog.at_level(logging.INFO, logger="tg_bot.bot"):
            await _on_error(None, context)

        records = [r for r in caplog.records if r.name == "tg_bot.bot"]
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING
        assert records[0].exc_info is None  # no traceback

    async def test_other_errors_log_traceback(self, caplog):
        context = MagicMock()
        try:
            raise ValueError("handler bug")
        except ValueError as e:
            context.error = e

        with caplog.at_level(logging.INFO, logger="tg_bot.bot"):
            await _on_error(None, context)

        records = [r for r in caplog.records if r.name == "tg_bot.bot"]
        assert len(records) == 1
        assert records[0].levelno == logging.ERROR
        assert records[0].exc_info is not None
        assert "handler bug" in caplog.text


# ---------------------------------------------------------------------------
# Start / Stop
# ---------------------------------------------------------------------------

class TestStartStop:
    def test_start_creates_daemon_thread(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)

        with patch.object(tg, "_run_in_thread"):
            # Simulate immediate startup
            tg._started.set()
            tg.start()

            assert tg._thread is not None
            assert tg._thread.daemon is True
            assert tg._thread.name == "telegram-bot"

    def test_stop_without_start_no_crash(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)
        tg.stop()  # Should not raise


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

class TestNotifications:
    def test_send_notification_threadsafe_no_loop(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)
        # _loop is None — should not crash
        tg.send_notification_threadsafe("test message")

    def test_send_notification_threadsafe_closed_loop(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)
        loop = asyncio.new_event_loop()
        loop.close()
        tg._loop = loop
        # Closed loop — should not crash
        tg.send_notification_threadsafe("test message")

    async def test_send_notification_no_app(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)
        tg._app = None
        # Should return immediately without error
        await tg._send_notification("test")

    async def test_send_notification_with_app(self):
        tg = TelegramBot(MagicMock(), token="tok", authorized_user_id=1)
        mock_app = MagicMock()
        mock_app.bot.send_message = AsyncMock()
        tg._app = mock_app

        await tg._send_notification("hello")

        mock_app.bot.send_message.assert_called_once_with(
            chat_id=1, text="hello", parse_mode="HTML",
        )
