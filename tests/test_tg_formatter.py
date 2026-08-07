"""Tests for tg_bot.formatter — pure formatting functions."""

from datetime import timedelta
from types import SimpleNamespace

from tg_bot.formatter import (
    format_help,
    format_kill_result,
    format_pnl,
    format_positions,
    format_resume,
    format_status,
    format_trade_notification,
)


# ---------------------------------------------------------------------------
# Helpers — lightweight stand-ins that match the real dataclass fields
# ---------------------------------------------------------------------------

def _position(*, symbol="EURUSD", type=0, volume=0.01, price_open=1.10000,
              price_current=1.10100, profit=1.00, sl=1.09500, tp=1.10500):
    return SimpleNamespace(
        symbol=symbol, type=type, volume=volume, price_open=price_open,
        price_current=price_current, profit=profit, sl=sl, tp=tp,
    )


def _trade_record(*, profit=10.0, close_time="2024-01-01T12:00:00"):
    return SimpleNamespace(profit=profit, close_time=close_time)


def _account_info(*, balance=10000.0, equity=10050.0, profit=50.0, currency="USD"):
    return SimpleNamespace(
        balance=balance, equity=equity, profit=profit, currency=currency,
    )


def _flatten_report(*, total_positions=2, closed_count=2, failed_count=0,
                    results=None, all_closed=True):
    return SimpleNamespace(
        total_positions=total_positions, closed_count=closed_count,
        failed_count=failed_count, results=results or [], all_closed=all_closed,
    )


# ---------------------------------------------------------------------------
# format_status
# ---------------------------------------------------------------------------

class TestFormatStatus:
    def test_alive_connected(self):
        text = format_status(
            is_alive=True, tick_count=42,
            uptime=timedelta(hours=2, minutes=15, seconds=30),
            is_connected=True, is_killed=False, symbols=["EURUSD"],
        )
        assert "ALIVE" in text
        assert "42" in text
        assert "2h 15m 30s" in text
        assert "connected" in text
        assert "off" in text  # kill switch off
        assert "EURUSD" in text

    def test_killed_disconnected(self):
        text = format_status(
            is_alive=True, tick_count=0, uptime=None,
            is_connected=False, is_killed=True, symbols=["GBPUSD"],
        )
        assert "DISCONNECTED" in text
        assert "ACTIVE" in text  # kill switch
        assert "GBPUSD" in text

    def test_no_uptime(self):
        text = format_status(
            is_alive=True, tick_count=1, uptime=None,
            is_connected=True, is_killed=False, symbols=[],
        )
        assert "Uptime" not in text

    def test_multiple_symbols(self):
        text = format_status(
            is_alive=True, tick_count=5, uptime=timedelta(minutes=10),
            is_connected=True, is_killed=False,
            symbols=["EURUSD", "GBPUSD", "USDJPY"],
        )
        assert "EURUSD" in text
        assert "GBPUSD" in text
        assert "USDJPY" in text


# ---------------------------------------------------------------------------
# format_positions
# ---------------------------------------------------------------------------

class TestFormatPositions:
    def test_empty(self):
        text = format_positions([])
        assert "No open positions" in text

    def test_single_buy(self):
        pos = _position(type=0, profit=5.50)
        text = format_positions([pos])
        assert "BUY" in text
        assert "EURUSD" in text
        assert "+5.50" in text

    def test_single_sell_negative(self):
        pos = _position(type=1, profit=-3.20)
        text = format_positions([pos])
        assert "SELL" in text
        assert "-3.20" in text

    def test_multiple_positions(self):
        positions = [
            _position(symbol="EURUSD", type=0, profit=10.0),
            _position(symbol="GBPUSD", type=1, profit=-5.0),
        ]
        text = format_positions(positions)
        assert "2" in text  # count
        assert "EURUSD" in text
        assert "GBPUSD" in text


# ---------------------------------------------------------------------------
# format_pnl
# ---------------------------------------------------------------------------

class TestFormatPnl:
    def test_no_trades(self):
        text = format_pnl([], None)
        assert "No closed trades" in text

    def test_with_trades(self):
        trades = [
            _trade_record(profit=10.0),
            _trade_record(profit=-5.0),
            _trade_record(profit=15.0),
        ]
        text = format_pnl(trades, None)
        assert "3" in text  # closed count
        assert "Winners: 2" in text
        assert "Losers: 1" in text
        assert "66.7%" in text  # win rate
        assert "+20.00" in text  # total profit

    def test_with_account_info(self):
        text = format_pnl([], _account_info(balance=10000.0, equity=10050.0))
        assert "10000.00" in text
        assert "10050.00" in text
        assert "+50.00" in text

    def test_all_losers(self):
        trades = [_trade_record(profit=-5.0), _trade_record(profit=-3.0)]
        text = format_pnl(trades, None)
        assert "Win rate: 0.0%" in text
        assert "-8.00" in text


# ---------------------------------------------------------------------------
# format_kill_result
# ---------------------------------------------------------------------------

class TestFormatKillResult:
    def test_all_closed(self):
        report = _flatten_report(total_positions=2, closed_count=2, all_closed=True)
        text = format_kill_result(report)
        assert "ACTIVATED" in text
        assert "Closed: 2" in text
        assert "Trading halted" in text

    def test_partial_failure(self):
        failed = SimpleNamespace(
            success=False, ticket=12345, symbol="EURUSD", error="requote",
        )
        report = _flatten_report(
            total_positions=2, closed_count=1, failed_count=1,
            results=[failed], all_closed=False,
        )
        text = format_kill_result(report)
        assert "Failed to close: 1" in text
        assert "12345" in text
        assert "requote" in text
        assert "Check manually" in text


# ---------------------------------------------------------------------------
# format_resume / format_help
# ---------------------------------------------------------------------------

class TestFormatResumeAndHelp:
    def test_resume(self):
        text = format_resume()
        assert "RESET" in text
        assert "resumed" in text

    def test_help_lists_all_commands(self):
        text = format_help()
        for cmd in ["/status", "/positions", "/pnl", "/kill", "/resume", "/help"]:
            assert cmd in text


# ---------------------------------------------------------------------------
# format_trade_notification
# ---------------------------------------------------------------------------

class TestFormatTradeNotification:
    def test_trade_opened(self):
        text = format_trade_notification(
            action="OPENED", symbol="EURUSD", direction="BUY",
            volume=0.01, price=1.10000,
        )
        assert "OPENED" in text
        assert "EURUSD" in text
        assert "BUY" in text
        assert "1.10000" in text
        assert "Profit" not in text

    def test_trade_closed_with_profit(self):
        text = format_trade_notification(
            action="CLOSED", symbol="GBPUSD", direction="SELL",
            volume=0.05, price=1.25000, profit=25.50,
        )
        assert "CLOSED" in text
        assert "GBPUSD" in text
        assert "SELL" in text
        assert "+25.50" in text
