"""Telegram command handlers.

Each handler is an async function matching python-telegram-bot's
CommandHandler signature: async def cmd(update, context) -> None.

Handlers receive the TradingBot reference via context.bot_data["trading_bot"].
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from telegram import Update
from telegram.ext import ContextTypes

from tg_bot.formatter import (
    format_help,
    format_kill_result,
    format_pnl,
    format_positions,
    format_resume,
    format_status,
)

logger = logging.getLogger(__name__)

AUTHORIZED_USER_ID: int | None = None


def set_authorized_user(user_id: int) -> None:
    """Configure the authorized Telegram user ID."""
    global AUTHORIZED_USER_ID
    AUTHORIZED_USER_ID = user_id


def _is_authorized(update: Update) -> bool:
    """Check if the message sender is the authorized user.

    Returns False (silent reject) for unauthorized users — avoids
    leaking that the bot exists.
    """
    if AUTHORIZED_USER_ID is None:
        return False
    return update.effective_user is not None and update.effective_user.id == AUTHORIZED_USER_ID


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /status — bot health, uptime, connection."""
    if not _is_authorized(update):
        return

    bot = context.bot_data["trading_bot"]

    try:
        session_start = getattr(bot, "_session_start", None)
        uptime = (datetime.now(timezone.utc) - session_start) if session_start else None
        is_connected = bot._connection.is_connected
        is_killed = bot._risk_guard.kill_switch.is_killed
        symbols = [ctx.symbol for ctx in bot._symbol_contexts]

        text = format_status(
            is_alive=True,
            tick_count=bot._tick_count,
            uptime=uptime,
            is_connected=is_connected,
            is_killed=is_killed,
            symbols=symbols,
        )
    except Exception:
        logger.exception("Error reading bot status")
        text = "Failed to read bot status."

    await update.message.reply_text(text, parse_mode="HTML")


async def cmd_positions(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /positions — open positions with P&L."""
    if not _is_authorized(update):
        return

    bot = context.bot_data["trading_bot"]

    try:
        positions = bot._state_reader.get_positions()
        text = format_positions(positions)
    except Exception as exc:
        logger.exception("Error reading positions")
        text = f"Failed to read positions: {exc}"

    await update.message.reply_text(text, parse_mode="HTML")


async def cmd_pnl(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /pnl — realized P&L summary."""
    if not _is_authorized(update):
        return

    bot = context.bot_data["trading_bot"]

    try:
        all_trades = bot._trade_store.get_all_trades()
        closed = [t for t in all_trades if t.close_time is not None]
    except Exception:
        logger.exception("Error reading trades")
        await update.message.reply_text("Failed to read trade history.")
        return

    try:
        account = bot._state_reader.get_account_info()
    except Exception:
        account = None

    text = format_pnl(closed, account)
    await update.message.reply_text(text, parse_mode="HTML")


async def cmd_kill(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /kill — activate kill switch, close all positions."""
    if not _is_authorized(update):
        return

    bot = context.bot_data["trading_bot"]

    if bot._risk_guard.kill_switch.is_killed:
        await update.message.reply_text("Kill switch is already active.")
        return

    try:
        # Run in executor since activate() closes positions (may be slow)
        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(
            None, bot._risk_guard.kill_switch.activate,
        )
        text = format_kill_result(report)
    except Exception:
        logger.exception("Error activating kill switch")
        text = "Failed to activate kill switch. Check logs."

    await update.message.reply_text(text, parse_mode="HTML")


async def cmd_resume(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /resume — reset kill switch, resume trading."""
    if not _is_authorized(update):
        return

    bot = context.bot_data["trading_bot"]

    if not bot._risk_guard.kill_switch.is_killed:
        await update.message.reply_text(
            "Kill switch is not active — nothing to resume.",
        )
        return

    try:
        bot._risk_guard.kill_switch.reset()
        text = format_resume()
    except Exception:
        logger.exception("Error resetting kill switch")
        text = "Failed to reset kill switch. Check logs."

    await update.message.reply_text(text, parse_mode="HTML")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help — list available commands."""
    if not _is_authorized(update):
        return

    await update.message.reply_text(format_help(), parse_mode="HTML")
