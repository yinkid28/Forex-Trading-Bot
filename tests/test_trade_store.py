"""Tests for SQLite trade storage — record, retrieve, close, idempotency."""

import pytest

from engine.trade_store import TradeRecord, TradeStore


@pytest.fixture
def store(tmp_path):
    """Create a TradeStore backed by a temporary database."""
    db = tmp_path / "test_trades.db"
    s = TradeStore(db_path=db)
    yield s
    s.close()


def _insert_trade(store, ticket=100001, symbol="EURUSD", order_type=0,
                   volume=0.01, open_price=1.10000, source="bot", **kwargs):
    """Helper to insert a trade with sensible defaults."""
    defaults = dict(
        open_time="2024-06-01T12:00:00",
        open_order_ticket=ticket,
        open_deal_ticket=ticket + 1000,
        sl=0.0,
        tp=0.0,
        magic=100000,
        comment="",
    )
    defaults.update(kwargs)
    store.record_open(
        ticket=ticket,
        symbol=symbol,
        order_type=order_type,
        volume=volume,
        open_price=open_price,
        source=source,
        **defaults,
    )


# -- Database lifecycle -------------------------------------------------------

class TestTradeStoreLifecycle:
    def test_db_file_created_automatically(self, tmp_path):
        db = tmp_path / "new_trades.db"
        assert not db.exists()
        s = TradeStore(db_path=db)
        assert db.exists()
        s.close()

    def test_context_manager_persists_data(self, tmp_path):
        db = tmp_path / "ctx_trades.db"

        with TradeStore(db_path=db) as store:
            _insert_trade(store, ticket=1)

        with TradeStore(db_path=db) as store:
            assert store.has_ticket(1)


# -- record_open ---------------------------------------------------------------

class TestRecordOpen:
    def test_insert_and_retrieve(self, store):
        _insert_trade(store, ticket=100001)
        trade = store.get_trade(100001)

        assert trade is not None
        assert trade.ticket == 100001
        assert trade.symbol == "EURUSD"
        assert trade.order_type == 0
        assert trade.volume == 0.01
        assert trade.open_price == 1.10000

    def test_status_defaults_to_open(self, store):
        _insert_trade(store, ticket=100001)
        trade = store.get_trade(100001)
        assert trade.status == "open"

    def test_source_defaults_to_bot(self, store):
        _insert_trade(store, ticket=100001)
        trade = store.get_trade(100001)
        assert trade.source == "bot"

    def test_duplicate_ticket_is_idempotent(self, store):
        _insert_trade(store, ticket=100001, open_price=1.10000)
        _insert_trade(store, ticket=100001, open_price=9.99999)

        trade = store.get_trade(100001)
        # INSERT OR IGNORE keeps the first insert
        assert trade.open_price == 1.10000

    def test_fields_roundtrip(self, store):
        store.record_open(
            ticket=55555,
            symbol="GBPUSD",
            order_type=1,
            volume=0.50,
            open_price=1.25000,
            open_time="2024-07-15T09:30:00",
            open_order_ticket=55555,
            open_deal_ticket=66666,
            sl=1.24000,
            tp=1.27000,
            magic=200000,
            comment="test-trade",
            source="adopted",
        )

        trade = store.get_trade(55555)
        assert trade.symbol == "GBPUSD"
        assert trade.order_type == 1
        assert trade.volume == 0.50
        assert trade.open_price == 1.25000
        assert trade.open_time == "2024-07-15T09:30:00"
        assert trade.open_order_ticket == 55555
        assert trade.open_deal_ticket == 66666
        assert trade.sl == 1.24000
        assert trade.tp == 1.27000
        assert trade.magic == 200000
        assert trade.comment == "test-trade"
        assert trade.source == "adopted"
        assert trade.status == "open"
        assert trade.close_price is None
        assert trade.close_time is None
        assert trade.close_order_ticket is None
        assert trade.close_deal_ticket is None
        assert trade.profit is None
        assert trade.closed_by is None


# -- record_close --------------------------------------------------------------

class TestRecordClose:
    def test_marks_trade_closed(self, store):
        _insert_trade(store, ticket=100001)
        store.record_close(
            ticket=100001,
            close_price=1.11000,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=200001,
            close_deal_ticket=300001,
            profit=10.0,
        )

        trade = store.get_trade(100001)
        assert trade.status == "closed"

    def test_fills_close_fields(self, store):
        _insert_trade(store, ticket=100001)
        store.record_close(
            ticket=100001,
            close_price=1.11000,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=200001,
            close_deal_ticket=300001,
            profit=15.50,
            closed_by="bot",
        )

        trade = store.get_trade(100001)
        assert trade.close_price == 1.11000
        assert trade.close_time == "2024-06-01T13:00:00"
        assert trade.close_order_ticket == 200001
        assert trade.close_deal_ticket == 300001
        assert trade.profit == 15.50
        assert trade.closed_by == "bot"

    def test_nonexistent_ticket_raises(self, store):
        with pytest.raises(ValueError, match="No trade found"):
            store.record_close(
                ticket=99999,
                close_price=1.0,
                close_time="2024-06-01T13:00:00",
                close_order_ticket=1,
                close_deal_ticket=1,
            )

    def test_already_closed_raises(self, store):
        _insert_trade(store, ticket=100001)
        store.record_close(
            ticket=100001,
            close_price=1.11000,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=200001,
            close_deal_ticket=300001,
        )

        with pytest.raises(ValueError, match="already closed"):
            store.record_close(
                ticket=100001,
                close_price=1.12000,
                close_time="2024-06-01T14:00:00",
                close_order_ticket=200002,
                close_deal_ticket=300002,
            )


# -- get_open_trades -----------------------------------------------------------

class TestGetOpenTrades:
    def test_returns_only_open(self, store):
        _insert_trade(store, ticket=1, open_time="2024-06-01T10:00:00")
        _insert_trade(store, ticket=2, open_time="2024-06-01T11:00:00")
        _insert_trade(store, ticket=3, open_time="2024-06-01T12:00:00")

        store.record_close(
            ticket=2,
            close_price=1.0,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=1,
            close_deal_ticket=1,
        )

        open_trades = store.get_open_trades()
        tickets = [t.ticket for t in open_trades]
        assert tickets == [1, 3]

    def test_empty_when_all_closed(self, store):
        _insert_trade(store, ticket=1)
        store.record_close(
            ticket=1,
            close_price=1.0,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=1,
            close_deal_ticket=1,
        )

        assert store.get_open_trades() == []

    def test_returns_frozen_records(self, store):
        _insert_trade(store, ticket=1)
        trades = store.get_open_trades()

        with pytest.raises(AttributeError):
            trades[0].status = "hacked"


# -- get_trade -----------------------------------------------------------------

class TestGetTrade:
    def test_returns_by_ticket(self, store):
        _insert_trade(store, ticket=100001)
        trade = store.get_trade(100001)

        assert trade is not None
        assert trade.ticket == 100001

    def test_returns_none_for_missing(self, store):
        assert store.get_trade(99999) is None


# -- has_ticket ----------------------------------------------------------------

class TestHasTicket:
    def test_true_for_existing(self, store):
        _insert_trade(store, ticket=100001)
        assert store.has_ticket(100001) is True

    def test_false_for_missing(self, store):
        assert store.has_ticket(99999) is False

    def test_true_for_closed(self, store):
        _insert_trade(store, ticket=100001)
        store.record_close(
            ticket=100001,
            close_price=1.0,
            close_time="2024-06-01T13:00:00",
            close_order_ticket=1,
            close_deal_ticket=1,
        )
        assert store.has_ticket(100001) is True


# -- get_all_trades ------------------------------------------------------------

class TestGetAllTrades:
    def test_ordered_by_open_time(self, store):
        _insert_trade(store, ticket=3, open_time="2024-06-03T12:00:00")
        _insert_trade(store, ticket=1, open_time="2024-06-01T12:00:00")
        _insert_trade(store, ticket=2, open_time="2024-06-02T12:00:00")

        all_trades = store.get_all_trades()
        tickets = [t.ticket for t in all_trades]
        assert tickets == [1, 2, 3]

    def test_empty_db_returns_empty_list(self, store):
        assert store.get_all_trades() == []
