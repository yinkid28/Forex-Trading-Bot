"""Tests for state reconciliation — mock broker, real trade store."""

import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from engine.account_state import Position
from engine.reconciler import Discrepancy, ReconciliationReport, Reconciler
from engine.trade_store import TradeStore


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test_trades.db"
    s = TradeStore(db_path=db)
    yield s
    s.close()


def _make_position(ticket=100001, symbol="EURUSD", pos_type=0, volume=0.01,
                    price_open=1.10000, magic=100000, **kwargs):
    defaults = dict(
        price_current=1.10050,
        profit=0.50,
        sl=0.0,
        tp=0.0,
        time_open=datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
        comment="",
    )
    defaults.update(kwargs)
    return Position(
        ticket=ticket,
        symbol=symbol,
        type=pos_type,
        volume=volume,
        price_open=price_open,
        magic=magic,
        **defaults,
    )


def _make_reader(positions=None):
    reader = MagicMock()
    reader.get_positions.return_value = positions or []
    return reader


def _insert_trade(store, ticket=100001, symbol="EURUSD", order_type=0,
                   **kwargs):
    defaults = dict(
        volume=0.01,
        open_price=1.10000,
        open_time="2024-06-01T12:00:00",
        open_order_ticket=ticket,
        open_deal_ticket=ticket + 1000,
        sl=0.0,
        tp=0.0,
        magic=100000,
        comment="",
        source="bot",
    )
    defaults.update(kwargs)
    store.record_open(ticket=ticket, symbol=symbol, order_type=order_type,
                      **defaults)


# ---------------------------------------------------------------------------
# Clean state
# ---------------------------------------------------------------------------

class TestCleanState:
    def test_no_positions_no_log_is_clean(self, store):
        reader = _make_reader(positions=[])
        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.is_clean is True
        assert report.orphaned == []
        assert report.phantom == []

    def test_matching_positions_is_clean(self, store):
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])
        _insert_trade(store, ticket=100001)

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.is_clean is True
        assert report.orphaned == []
        assert report.phantom == []

    def test_report_counts_correct(self, store):
        pos1 = _make_position(ticket=1)
        pos2 = _make_position(ticket=2)
        reader = _make_reader(positions=[pos1, pos2])
        _insert_trade(store, ticket=1)
        _insert_trade(store, ticket=2)

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.broker_positions == 2
        assert report.expected_open == 2
        assert report.adopted_count == 0
        assert report.closed_count == 0


# ---------------------------------------------------------------------------
# Orphaned positions
# ---------------------------------------------------------------------------

class TestOrphanedPositions:
    def test_broker_position_not_in_log_detected(self, store):
        pos = _make_position(ticket=100001, symbol="GBPUSD")
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert len(report.orphaned) == 1
        assert report.orphaned[0].kind == "orphaned"
        assert report.orphaned[0].ticket == 100001
        assert report.orphaned[0].symbol == "GBPUSD"

    def test_adopted_into_log_with_source_adopted(self, store):
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        reconciler.run()

        trade = store.get_trade(100001)
        assert trade is not None
        assert trade.source == "adopted"
        assert trade.status == "open"

    def test_multiple_orphans(self, store):
        pos1 = _make_position(ticket=1, symbol="EURUSD")
        pos2 = _make_position(ticket=2, symbol="GBPUSD")
        pos3 = _make_position(ticket=3, symbol="USDJPY")
        reader = _make_reader(positions=[pos1, pos2, pos3])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.adopted_count == 3
        assert len(report.orphaned) == 3
        assert all(d.kind == "orphaned" for d in report.orphaned)


# ---------------------------------------------------------------------------
# Phantom positions
# ---------------------------------------------------------------------------

class TestPhantomPositions:
    def test_log_entry_not_at_broker_detected(self, store):
        _insert_trade(store, ticket=100001, symbol="EURUSD")
        reader = _make_reader(positions=[])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert len(report.phantom) == 1
        assert report.phantom[0].kind == "phantom"
        assert report.phantom[0].ticket == 100001
        assert report.phantom[0].symbol == "EURUSD"

    def test_marked_closed_with_reconciler(self, store):
        _insert_trade(store, ticket=100001)
        reader = _make_reader(positions=[])

        reconciler = Reconciler(reader, store)
        reconciler.run()

        trade = store.get_trade(100001)
        assert trade.status == "closed"
        assert trade.closed_by == "reconciler"

    def test_multiple_phantoms(self, store):
        _insert_trade(store, ticket=1)
        _insert_trade(store, ticket=2)
        _insert_trade(store, ticket=3)
        reader = _make_reader(positions=[])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.closed_count == 3
        assert len(report.phantom) == 3
        assert all(d.kind == "phantom" for d in report.phantom)


# ---------------------------------------------------------------------------
# Mixed discrepancies
# ---------------------------------------------------------------------------

class TestMixedDiscrepancies:
    def test_orphans_and_phantoms_together(self, store):
        # Broker has ticket 2 and 3; log has ticket 1 and 2
        _insert_trade(store, ticket=1, symbol="EURUSD")
        _insert_trade(store, ticket=2, symbol="GBPUSD")

        pos2 = _make_position(ticket=2, symbol="GBPUSD")
        pos3 = _make_position(ticket=3, symbol="USDJPY")
        reader = _make_reader(positions=[pos2, pos3])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.adopted_count == 1  # ticket 3
        assert report.closed_count == 1   # ticket 1
        assert report.is_clean is False

    def test_counts_match(self, store):
        _insert_trade(store, ticket=1)
        _insert_trade(store, ticket=2)

        pos3 = _make_position(ticket=3)
        pos4 = _make_position(ticket=4)
        pos5 = _make_position(ticket=5)
        reader = _make_reader(positions=[pos3, pos4, pos5])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.adopted_count == 3  # 3, 4, 5
        assert report.closed_count == 2   # 1, 2
        assert len(report.orphaned) == report.adopted_count
        assert len(report.phantom) == report.closed_count


# ---------------------------------------------------------------------------
# First run
# ---------------------------------------------------------------------------

class TestFirstRun:
    def test_empty_log_with_broker_positions_is_first_run(self, store):
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.first_run is True

    def test_empty_log_no_positions_is_first_run(self, store):
        reader = _make_reader(positions=[])
        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.first_run is True

    def test_populated_log_is_not_first_run(self, store):
        _insert_trade(store, ticket=100001)
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.first_run is False


# ---------------------------------------------------------------------------
# Magic filter
# ---------------------------------------------------------------------------

class TestMagicFilter:
    def test_only_matching_magic_reconciled(self, store):
        pos_ours = _make_position(ticket=1, magic=100000)
        pos_manual = _make_position(ticket=2, magic=0)
        reader = _make_reader(positions=[pos_ours, pos_manual])

        reconciler = Reconciler(reader, store, magic_filter=100000)
        report = reconciler.run()

        # Only ticket 1 is adopted; ticket 2 is ignored
        assert report.adopted_count == 1
        assert report.broker_positions == 1
        assert store.has_ticket(1) is True
        assert store.has_ticket(2) is False

    def test_non_matching_ignored(self, store):
        pos = _make_position(ticket=1, magic=999)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store, magic_filter=100000)
        report = reconciler.run()

        assert report.broker_positions == 0
        assert report.adopted_count == 0

    def test_none_means_all(self, store):
        pos1 = _make_position(ticket=1, magic=100000)
        pos2 = _make_position(ticket=2, magic=0)
        reader = _make_reader(positions=[pos1, pos2])

        reconciler = Reconciler(reader, store, magic_filter=None)
        report = reconciler.run()

        assert report.broker_positions == 2
        assert report.adopted_count == 2


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class TestLogging:
    def test_clean_logs_info(self, store, caplog):
        reader = _make_reader(positions=[])
        reconciler = Reconciler(reader, store)

        with caplog.at_level(logging.INFO, logger="engine.reconciler"):
            reconciler.run()

        assert "clean" in caplog.text.lower()

    def test_orphan_logs_warning(self, store, caplog):
        pos = _make_position(ticket=100001, symbol="EURUSD")
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        with caplog.at_level(logging.WARNING, logger="engine.reconciler"):
            reconciler.run()

        assert "adopted" in caplog.text.lower()

    def test_phantom_logs_warning(self, store, caplog):
        _insert_trade(store, ticket=100001, symbol="EURUSD")
        reader = _make_reader(positions=[])

        reconciler = Reconciler(reader, store)
        with caplog.at_level(logging.WARNING, logger="engine.reconciler"):
            reconciler.run()

        assert "reconciler" in caplog.text.lower()


# ---------------------------------------------------------------------------
# ReconciliationReport
# ---------------------------------------------------------------------------

class TestReconciliationReport:
    def test_frozen(self):
        report = ReconciliationReport(
            broker_positions=0,
            expected_open=0,
            orphaned=[],
            phantom=[],
            adopted_count=0,
            closed_count=0,
            is_clean=True,
            first_run=True,
            timestamp=datetime.now(timezone.utc),
        )
        with pytest.raises(AttributeError):
            report.is_clean = False

    def test_fields_populated(self, store):
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert isinstance(report.timestamp, datetime)
        assert report.broker_positions == 1
        assert isinstance(report.orphaned, list)
        assert isinstance(report.phantom, list)

    def test_is_clean_logic(self, store):
        # Not clean when there are orphans
        pos = _make_position(ticket=100001)
        reader = _make_reader(positions=[pos])

        reconciler = Reconciler(reader, store)
        report = reconciler.run()

        assert report.is_clean is False
        assert report.adopted_count > 0
