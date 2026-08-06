"""Tests for live_report — TradeRecord → SimulatedTrade conversion and report."""

from datetime import datetime, timezone

import pytest

from engine.trade_store import TradeRecord
from live_report import _trade_record_to_simulated, run_live_report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trade_record(
    ticket=100001,
    symbol="EURUSD",
    order_type=0,
    volume=0.01,
    open_price=1.10000,
    close_price=1.10050,
    open_time="2024-06-01T11:00:00+00:00",
    close_time="2024-06-01T12:00:00+00:00",
    **overrides,
):
    defaults = dict(
        ticket=ticket,
        symbol=symbol,
        order_type=order_type,
        volume=volume,
        open_price=open_price,
        open_time=open_time,
        open_order_ticket=200001,
        open_deal_ticket=300001,
        close_price=close_price,
        close_time=close_time,
        close_order_ticket=200002,
        close_deal_ticket=300002,
        profit=0.0,
        sl=0.0,
        tp=0.0,
        magic=100000,
        comment="",
        status="closed",
        source="bot",
        closed_by="bot",
    )
    defaults.update(overrides)
    return TradeRecord(**defaults)


# ---------------------------------------------------------------------------
# TestTradeRecordToSimulated
# ---------------------------------------------------------------------------

class TestTradeRecordToSimulated:
    def test_buy_trade_profit(self):
        """BUY: profit = (close - open) * volume * point_value."""
        record = _make_trade_record(
            order_type=0,
            open_price=1.10000,
            close_price=1.10050,
            volume=0.01,
        )
        sim = _trade_record_to_simulated(record, point_value=100_000)
        assert sim is not None
        assert sim.direction == 0
        # (1.10050 - 1.10000) * 0.01 * 100_000 = 0.0005 * 1000 = 0.50
        assert abs(sim.profit - 0.50) < 1e-6

    def test_sell_trade_profit(self):
        """SELL: profit = (open - close) * volume * point_value."""
        record = _make_trade_record(
            order_type=1,
            open_price=1.10050,
            close_price=1.10000,
            volume=0.01,
        )
        sim = _trade_record_to_simulated(record, point_value=100_000)
        assert sim is not None
        assert sim.direction == 1
        # (1.10050 - 1.10000) * 0.01 * 100_000 = 0.50
        assert abs(sim.profit - 0.50) < 1e-6

    def test_buy_trade_loss(self):
        """BUY that loses money."""
        record = _make_trade_record(
            order_type=0,
            open_price=1.10050,
            close_price=1.10000,
            volume=0.01,
        )
        sim = _trade_record_to_simulated(record, point_value=100_000)
        assert sim is not None
        assert abs(sim.profit - (-0.50)) < 1e-6

    def test_open_trade_returns_none(self):
        """Open trades (no close price) return None."""
        record = _make_trade_record(
            close_price=None,
            close_time=None,
            status="open",
        )
        assert _trade_record_to_simulated(record, point_value=1.0) is None

    def test_timestamps_parsed(self):
        """ISO timestamps are parsed to datetime objects."""
        record = _make_trade_record(
            open_time="2024-06-01T11:00:00+00:00",
            close_time="2024-06-01T12:00:00+00:00",
        )
        sim = _trade_record_to_simulated(record, point_value=1.0)
        assert sim is not None
        assert isinstance(sim.open_time, datetime)
        assert isinstance(sim.close_time, datetime)

    def test_point_value_scaling(self):
        """Profit scales with point_value."""
        record = _make_trade_record(
            order_type=0,
            open_price=1.10000,
            close_price=1.10050,
            volume=0.01,
        )
        sim_1x = _trade_record_to_simulated(record, point_value=1.0)
        sim_100k = _trade_record_to_simulated(record, point_value=100_000)
        assert sim_1x is not None and sim_100k is not None
        assert abs(sim_100k.profit / sim_1x.profit - 100_000) < 1e-6


# ---------------------------------------------------------------------------
# TestRunLiveReport
# ---------------------------------------------------------------------------

class TestRunLiveReport:
    def test_with_closed_trades(self, tmp_path):
        """Report includes metrics from closed trades."""
        from engine.trade_store import TradeStore

        db_path = tmp_path / "test_trades.db"
        store = TradeStore(db_path)

        # Insert a closed trade
        store.record_open(
            ticket=100001, symbol="EURUSD", order_type=0, volume=0.01,
            open_price=1.10000, open_time="2024-06-01T11:00:00+00:00",
            open_order_ticket=200001, open_deal_ticket=300001,
            sl=0.0, tp=0.0,
        )
        store.record_close(
            ticket=100001, close_price=1.10050,
            close_time="2024-06-01T12:00:00+00:00",
            close_order_ticket=200002, close_deal_ticket=300002, profit=0.0,
        )
        store.close()

        # Write minimal config
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "risk_guard:\n"
            "  max_position_size: 0.10\n"
            "  max_daily_loss: 100.0\n"
            "  max_open_trades: 3\n"
            "strategy:\n"
            "  name: ma_crossover\n"
            "  fast_period: 20\n"
            "  slow_period: 50\n"
            "  timeframe: H1\n"
            "  volume: 0.01\n"
            "  symbols:\n"
            "    - EURUSD\n"
        )

        report = run_live_report(
            db_path=str(db_path),
            config_path=str(config_path),
            point_value=100_000,
        )

        assert report is not None
        assert report.total_trades == 1
        assert report.symbol == "EURUSD"
        assert abs(report.total_pnl - 0.50) < 1e-6

    def test_empty_store_returns_none(self, tmp_path):
        """No closed trades returns None."""
        from engine.trade_store import TradeStore

        db_path = tmp_path / "empty_trades.db"
        store = TradeStore(db_path)
        store.close()

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "risk_guard:\n"
            "  max_position_size: 0.10\n"
            "  max_daily_loss: 100.0\n"
            "  max_open_trades: 3\n"
            "strategy:\n"
            "  name: ma_crossover\n"
            "  fast_period: 20\n"
            "  slow_period: 50\n"
            "  timeframe: H1\n"
            "  volume: 0.01\n"
            "  symbols:\n"
            "    - EURUSD\n"
        )

        report = run_live_report(
            db_path=str(db_path),
            config_path=str(config_path),
        )

        assert report is None

    def test_open_trades_only_returns_none(self, tmp_path):
        """Only open trades (not closed) returns None."""
        from engine.trade_store import TradeStore

        db_path = tmp_path / "test_trades.db"
        store = TradeStore(db_path)
        store.record_open(
            ticket=100001, symbol="EURUSD", order_type=0, volume=0.01,
            open_price=1.10000, open_time="2024-06-01T11:00:00+00:00",
            open_order_ticket=200001, open_deal_ticket=300001,
            sl=0.0, tp=0.0,
        )
        store.close()

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "risk_guard:\n"
            "  max_position_size: 0.10\n"
            "  max_daily_loss: 100.0\n"
            "  max_open_trades: 3\n"
            "strategy:\n"
            "  name: ma_crossover\n"
            "  fast_period: 20\n"
            "  slow_period: 50\n"
            "  timeframe: H1\n"
            "  volume: 0.01\n"
            "  symbols:\n"
            "    - EURUSD\n"
        )

        report = run_live_report(
            db_path=str(db_path),
            config_path=str(config_path),
        )

        assert report is None

    def test_symbol_filter(self, tmp_path):
        """Only trades matching --symbol are included."""
        from engine.trade_store import TradeStore

        db_path = tmp_path / "test_trades.db"
        store = TradeStore(db_path)

        # EURUSD trade
        store.record_open(
            ticket=100001, symbol="EURUSD", order_type=0, volume=0.01,
            open_price=1.10000, open_time="2024-06-01T11:00:00+00:00",
            open_order_ticket=200001, open_deal_ticket=300001,
            sl=0.0, tp=0.0,
        )
        store.record_close(
            ticket=100001, close_price=1.10050,
            close_time="2024-06-01T12:00:00+00:00",
            close_order_ticket=200002, close_deal_ticket=300002, profit=0.0,
        )

        # GBPUSD trade
        store.record_open(
            ticket=100002, symbol="GBPUSD", order_type=0, volume=0.01,
            open_price=1.25000, open_time="2024-06-01T13:00:00+00:00",
            open_order_ticket=200003, open_deal_ticket=300003,
            sl=0.0, tp=0.0,
        )
        store.record_close(
            ticket=100002, close_price=1.25100,
            close_time="2024-06-01T14:00:00+00:00",
            close_order_ticket=200004, close_deal_ticket=300004, profit=0.0,
        )
        store.close()

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "risk_guard:\n"
            "  max_position_size: 0.10\n"
            "  max_daily_loss: 100.0\n"
            "  max_open_trades: 3\n"
            "strategy:\n"
            "  name: ma_crossover\n"
            "  fast_period: 20\n"
            "  slow_period: 50\n"
            "  timeframe: H1\n"
            "  volume: 0.01\n"
            "  symbols:\n"
            "    - EURUSD\n"
        )

        report = run_live_report(
            db_path=str(db_path),
            config_path=str(config_path),
            symbol="GBPUSD",
        )

        assert report is not None
        assert report.total_trades == 1
        assert report.symbol == "GBPUSD"
