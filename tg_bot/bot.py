"""Telegram bot lifecycle — bridges async telegram with sync TradingBot.

Runs the python-telegram-bot Application in a dedicated daemon thread
with its own asyncio event loop. The TradingBot main thread starts and
stops this bot via start() and stop().
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import TYPE_CHECKING

from telegram.error import NetworkError
from telegram.ext import Application, CommandHandler, ContextTypes

from tg_bot.handlers import (
    cmd_help,
    cmd_kill,
    cmd_pnl,
    cmd_positions,
    cmd_resume,
    cmd_status,
    set_authorized_user,
)

if TYPE_CHECKING:
    pass  # TradingBot would go here but creates circular import

logger = logging.getLogger(__name__)

# httpx logs every request URL at INFO, and Telegram URLs contain the bot
# token (https://api.telegram.org/bot<TOKEN>/getUpdates).
_TOKEN_LEAKING_LOGGERS = ("httpx", "httpcore")


def _silence_token_leaking_loggers() -> None:
    """Raise httpx/httpcore log level so request URLs (with token) aren't logged."""
    for name in _TOKEN_LEAKING_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


async def _on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log Telegram errors. Network blips get one line; others a traceback.

    python-telegram-bot retries polling on its own after a NetworkError
    (which includes TimedOut), so these are transient and not worth a
    full traceback.
    """
    error = context.error
    if isinstance(error, NetworkError):
        logger.warning("Telegram network error (will retry): %s", error)
    else:
        logger.error("Telegram error", exc_info=error)


class TelegramBot:
    """Manages the Telegram bot lifecycle in a background thread.

    Usage::

        tg = TelegramBot(trading_bot, token="...", authorized_user_id=12345)
        tg.start()   # non-blocking, launches daemon thread
        # ... trading bot runs ...
        tg.stop()    # blocks until telegram shuts down
    """

    def __init__(
        self,
        trading_bot,
        token: str | None = None,
        authorized_user_id: int | None = None,
    ):
        """
        Args:
            trading_bot: The TradingBot instance to read state from.
            token: Telegram bot token. If None, reads TELEGRAM_BOT_TOKEN
                from environment.
            authorized_user_id: Telegram user ID allowed to interact.
                If None, reads TELEGRAM_AUTHORIZED_USER_ID from environment.

        Raises:
            ValueError: If token or user ID is missing/invalid.
        """
        self._trading_bot = trading_bot
        self._token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        user_id_raw = authorized_user_id or os.getenv(
            "TELEGRAM_AUTHORIZED_USER_ID", "",
        )

        if not self._token:
            raise ValueError(
                "Telegram bot token not provided. "
                "Set TELEGRAM_BOT_TOKEN in .env",
            )

        try:
            self._authorized_user_id = int(user_id_raw)
        except (TypeError, ValueError):
            raise ValueError(
                "Invalid Telegram user ID. "
                "Set TELEGRAM_AUTHORIZED_USER_ID in .env (must be an integer)",
            )

        if self._authorized_user_id == 0:
            raise ValueError(
                "Telegram authorized user ID not provided. "
                "Set TELEGRAM_AUTHORIZED_USER_ID in .env",
            )

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._app: Application | None = None
        self._stop_event: asyncio.Event | None = None
        self._started = threading.Event()

    def _build_application(self) -> Application:
        """Build the telegram Application with all command handlers."""
        _silence_token_leaking_loggers()
        app = Application.builder().token(self._token).build()

        # Store trading_bot reference where handlers can find it
        app.bot_data["trading_bot"] = self._trading_bot

        # Register commands
        app.add_handler(CommandHandler("status", cmd_status))
        app.add_handler(CommandHandler("positions", cmd_positions))
        app.add_handler(CommandHandler("pnl", cmd_pnl))
        app.add_handler(CommandHandler("kill", cmd_kill))
        app.add_handler(CommandHandler("resume", cmd_resume))
        app.add_handler(CommandHandler("help", cmd_help))
        app.add_handler(CommandHandler("start", cmd_help))  # Telegram default

        app.add_error_handler(_on_error)

        return app

    def _run_in_thread(self) -> None:
        """Entry point for the daemon thread — runs the asyncio loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._run_polling())
        except Exception:
            logger.exception("Telegram bot thread crashed")
        finally:
            self._loop.close()

    async def _run_polling(self) -> None:
        """Async entry point — initialize and start polling."""
        set_authorized_user(self._authorized_user_id)
        self._app = self._build_application()

        await self._app.initialize()
        await self._app.start()
        await self._app.updater.start_polling(drop_pending_updates=True)

        self._started.set()
        logger.info(
            "Telegram bot started — authorized user: %d",
            self._authorized_user_id,
        )

        # Block until stop() is called
        self._stop_event = asyncio.Event()
        await self._stop_event.wait()

        # Shutdown sequence
        await self._app.updater.stop()
        await self._app.stop()
        await self._app.shutdown()

    def start(self) -> None:
        """Start the Telegram bot in a daemon thread. Non-blocking."""
        self._thread = threading.Thread(
            target=self._run_in_thread,
            name="telegram-bot",
            daemon=True,
        )
        self._thread.start()

        # Wait for the bot to actually start (with timeout)
        if not self._started.wait(timeout=30):
            logger.error(
                "Telegram bot failed to start within 30 seconds",
            )

    def stop(self) -> None:
        """Stop the Telegram bot and wait for the thread to finish."""
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)

        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                logger.warning(
                    "Telegram bot thread did not stop within 10 seconds",
                )

        logger.info("Telegram bot stopped")

    async def _send_notification(self, text: str) -> None:
        """Send a notification message to the authorized user."""
        if self._app is None:
            return
        try:
            await self._app.bot.send_message(
                chat_id=self._authorized_user_id,
                text=text,
                parse_mode="HTML",
            )
        except Exception:
            logger.exception("Failed to send Telegram notification")

    def send_notification_threadsafe(self, text: str) -> None:
        """Send a notification from a sync context (trading bot thread).

        Schedules the async send on the Telegram thread's event loop.
        Safe to call from any thread.
        """
        if self._loop is None or self._loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._send_notification(text), self._loop,
            )
        except RuntimeError:
            # Loop already closed
            pass
