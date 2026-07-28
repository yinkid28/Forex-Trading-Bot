# Forex Trading Bot

A forex trading application with an in-built bot, built for learning and live trading on a demo account. Connects to MetaTrader 5 via HFM (HFMarketsGlobal-Demo).

## Current Phase: 1 — Data Pipeline & Indicators

The data pipeline is functional: Python connects to MT5, fetches historical candles, computes technical indicators, and plots charts for visual verification.

## What Works So Far

- [x] Project structure (`data/`, `engine/`, `strategy/`, `api/`, `tests/`)
- [x] Python virtual environment with dependencies
- [x] Git repo initialized with `.gitignore` (secrets protected)
- [x] Claude Code hook for automatic README updates on commit
- [x] MT5 connection (connect/disconnect with context manager)
- [x] Historical candle fetching (any symbol, any timeframe)
- [x] Indicator computation (RSI, MACD, SMA, ATR)
- [x] Candlestick chart plotting with indicators overlay
- [x] 22+ passing tests covering data fetching, indicator math, and scheduler
- [x] SQLite storage for historical data
- [x] Scheduled/continuous data fetching

## How to Run

```bash
# 1. Clone the repo
git clone <repo-url>
cd forex-trading-bot

# 2. Create and activate the virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Install dependencies
pip install --pre -r requirements.txt

# 4. Copy .env.example to .env and fill in your MT5 credentials
copy .env.example .env       # Windows
# cp .env.example .env       # Linux/Mac

# 5. Make sure MT5 terminal is running and logged in, then:
python -c "
from data.mt5_connection import MT5Connection
from data.candle_fetcher import fetch_candles
from data.indicators import add_all_indicators
from data.chart import plot_candles

with MT5Connection() as conn:
    df = fetch_candles('EURUSD', timeframe='H1', num_candles=500)
    df = add_all_indicators(df)
    plot_candles(df, title='EURUSD H1', num_candles=100, save_path='chart.png')
"

# 6. Start the scheduler (continuous data sync)
python main.py              # Ctrl+C to stop

# 7. Run tests
python -m pytest tests/ -v
```

## Project Structure

```
forex-trading-bot/
├── main.py                # Entry point — starts the candle scheduler
├── data/
│   ├── mt5_connection.py  # MT5 connect/disconnect, credential loading
│   ├── candle_fetcher.py  # Fetch historical OHLCV candles
│   ├── candle_store.py    # SQLite storage for historical data
│   ├── scheduler.py       # APScheduler-based continuous data sync
│   ├── indicators.py      # RSI, MACD, SMA, ATR computation
│   └── chart.py           # Candlestick chart plotting
├── engine/
│   ├── account_state.py   # Read-only account & position state from MT5
│   └── order_executor.py  # Market order execution (BUY/SELL, close)
├── strategy/              # Strategy logic (Phase 3)
├── api/                   # FastAPI + Telegram (Phase 5)
├── tests/
│   ├── test_account_state.py
│   ├── test_order_executor.py
│   ├── test_candle_fetcher.py
│   ├── test_candle_store.py
│   ├── test_indicators.py
│   └── test_scheduler.py
├── .env.example
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python 3.13** — core language
- **MetaTrader 5** — broker connection via HFM
- **pandas / pandas-ta** — data handling and technical indicators
- **mplfinance** — candlestick chart plotting
- **FastAPI** — API layer (Phase 5)
- **React** — web dashboard (Phase 5)
- **python-telegram-bot** — Telegram interface (Phase 5)

## Changelog

| Phase | Status | Summary |
|-------|--------|---------|
| 1 — Data Pipeline | In Progress | Project skeleton, MT5 connection, candle fetching, indicators (RSI/MACD/SMA/ATR), chart plotting, SQLite storage, scheduled sync |
