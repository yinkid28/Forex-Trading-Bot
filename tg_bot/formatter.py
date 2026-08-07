"""Pure formatting functions for Telegram messages.

All functions return plain strings using HTML parse mode.
No Telegram API dependency — testable in isolation.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.account_state import AccountInfo, Position
    from engine.risk_guard import FlattenReport
    from engine.trade_store import TradeRecord

# Maps order_type int to human-readable direction
_DIRECTION = {0: "BUY", 1: "SELL"}


def format_status(
    *,
    is_alive: bool,
    tick_count: int,
    uptime: timedelta | None,
    is_connected: bool,
    is_killed: bool,
    symbols: list[str],
) -> str:
    """Format /status response."""
    lines = ["<b>Bot Status</b>"]

    lines.append(f"State: {'ALIVE' if is_alive else 'STOPPED'}")

    if uptime is not None:
        total_seconds = int(uptime.total_seconds())
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        lines.append(f"Uptime: {hours}h {minutes}m {seconds}s")

    lines.append(f"Ticks: {tick_count}")
    lines.append(f"MT5: {'connected' if is_connected else 'DISCONNECTED'}")
    lines.append(f"Kill switch: {'ACTIVE' if is_killed else 'off'}")
    lines.append(f"Symbols: {', '.join(symbols)}")

    return "\n".join(lines)


def format_positions(positions: list[Position]) -> str:
    """Format /positions response — table of open positions."""
    if not positions:
        return "No open positions."

    lines = [f"<b>Open Positions ({len(positions)})</b>"]

    for pos in positions:
        direction = _DIRECTION.get(pos.type, f"TYPE_{pos.type}")
        pnl_sign = "+" if pos.profit >= 0 else ""
        lines.append(
            f"\n<b>{pos.symbol}</b> {direction} {pos.volume} lot"
            f"\n  Entry: {pos.price_open:.5f}"
            f"\n  Current: {pos.price_current:.5f}"
            f"\n  P&L: {pnl_sign}{pos.profit:.2f}"
            f"\n  SL: {pos.sl:.5f} | TP: {pos.tp:.5f}"
        )

    return "\n".join(lines)


def format_pnl(
    closed_trades: list[TradeRecord],
    account_info: AccountInfo | None = None,
) -> str:
    """Format /pnl response — realized P&L summary."""
    lines = ["<b>P&L Summary</b>"]

    if account_info is not None:
        lines.append(f"Balance: {account_info.balance:.2f} {account_info.currency}")
        lines.append(f"Equity: {account_info.equity:.2f} {account_info.currency}")
        lines.append(f"Floating P&L: {account_info.profit:+.2f}")
        lines.append("")

    if not closed_trades:
        lines.append("No closed trades.")
        return "\n".join(lines)

    total_profit = sum(t.profit or 0.0 for t in closed_trades)
    winners = [t for t in closed_trades if (t.profit or 0.0) > 0]
    losers = [t for t in closed_trades if (t.profit or 0.0) < 0]

    lines.append(f"Closed trades: {len(closed_trades)}")
    lines.append(f"Winners: {len(winners)} | Losers: {len(losers)}")
    if closed_trades:
        win_rate = len(winners) / len(closed_trades) * 100
        lines.append(f"Win rate: {win_rate:.1f}%")
    lines.append(f"Realized P&L: {total_profit:+.2f}")

    return "\n".join(lines)


def format_kill_result(report: FlattenReport) -> str:
    """Format /kill response after activation."""
    lines = ["<b>Kill Switch ACTIVATED</b>"]
    lines.append(f"Positions found: {report.total_positions}")
    lines.append(f"Closed: {report.closed_count}")

    if report.failed_count > 0:
        lines.append(f"Failed to close: {report.failed_count}")
        for r in report.results:
            if not r.success:
                lines.append(f"  {r.symbol} #{r.ticket}: {r.error}")

    if report.all_closed:
        lines.append("\nAll positions closed. Trading halted.")
    else:
        lines.append("\nSome positions failed to close. Check manually.")

    return "\n".join(lines)


def format_resume() -> str:
    """Format /resume response."""
    return "Kill switch RESET. Trading resumed."


def format_help() -> str:
    """Format /help response — list of commands."""
    return (
        "<b>Available Commands</b>\n"
        "/status — Bot status, uptime, connection\n"
        "/positions — Open positions with P&L\n"
        "/pnl — Realized P&L summary\n"
        "/kill — Emergency stop (close all, halt trading)\n"
        "/resume — Reset kill switch, resume trading\n"
        "/help — This message"
    )


def format_trade_notification(
    *,
    action: str,
    symbol: str,
    direction: str,
    volume: float,
    price: float,
    profit: float | None = None,
) -> str:
    """Format a push notification for trade events.

    Args:
        action: "OPENED" or "CLOSED".
        symbol: Trading pair, e.g. "EURUSD".
        direction: "BUY" or "SELL".
        volume: Lot size.
        price: Fill price.
        profit: Realized profit (only for closes).
    """
    emoji = "\u2705" if action == "OPENED" else "\u274c"
    lines = [f"{emoji} <b>Trade {action}</b>"]
    lines.append(f"{symbol} {direction} {volume} lot @ {price:.5f}")

    if profit is not None:
        lines.append(f"Profit: {profit:+.2f}")

    return "\n".join(lines)
