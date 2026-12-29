# Forex Trading Bot

A forex trading application with an in-built bot, built for learning and live trading on a demo account. Connects to MetaTrader 5 via HFM (HFMarketsGlobal-Demo).

## Current Phase: 5a — Telegram Bot (done)

Phases 1-4 are complete. Telegram bot enables remote monitoring and control from your phone. Commands: `/status`, `/positions`, `/pnl`, `/kill`, `/resume`, `/help`. Push notifications on trade open/close. See `ROADMAP.md` for the full phase breakdown.

## What Works So Far

### Data Pipeline (Phase 1)
- [x] MT5 connection (connect/disconnect with context manager)
- [x] Historical candle fetching (any symbol, any timeframe)
- [x] SQLite storage for historical data
- [x] Indicator computation (RSI, MACD, SMA, ATR via pandas-ta)
- [x] Candlestick chart plotting (mplfinance)
- [x] Scheduled/continuous data fetching (APScheduler)

### Trading Engine (Phase 2)
- [x] Read-only account and position state from MT5
- [x] Market order execution (BUY/SELL, close by ticket)
- [x] Defensive order handling (fill detection, pre-check, retry on requote)
- [x] State reconciliation (adopt orphan positions, close phantoms on startup)
- [x] Trade ledger (SQLite-backed trade store with logging executor)
- [x] Risk guard (max position size, max daily loss, max open trades)
- [x] Kill switch (flatten all positions, halt trading, persistent across restarts)
- [x] Live SL/TP order placement (distances threaded through full execution chain)

### Strategy & Backtesting (Phase 3)
- [x] MA crossover strategy (configurable fast/slow periods)
- [x] YAML config loader
- [x] Signal runner + signal executor + trading bot orchestrator
- [x] Backtesting engine (trade simulator, performance report)
- [x] Parameter optimization (grid search over MA periods)
- [x] SL/TP simulation (intra-candle hit detection using OHLC)
- [x] Walk-forward validation (rolling IS/OOS windows)
- [x] Equity curve visualization (equity + drawdown, walk-forward OOS, optimization heatmap)
- [x] Transaction costs (spread + commission modeling in backtester)
- [x] Buy-and-hold benchmark (B&H P&L, return, excess vs strategy in all CLIs + charts)

### Paper Trading Hardening (Phase 4)
- [x] Persistent kill switch (file-based, survives restarts)
- [x] Reconnection circuit breaker (auto-kill after N consecutive failures)
- [x] Status logging (heartbeat every tick, rich summary every 12 ticks)
- [x] Stale candle detection (warns when data feed appears stalled)
- [x] Session summary on shutdown (duration, trades, P&L)
- [x] Live performance report (`python live_report.py` — same metrics as backtester)

### Telegram Bot (Phase 5a)
- [x] Remote monitoring from phone (`/status`, `/positions`, `/pnl`)
- [x] Remote control (`/kill`, `/resume`)
- [x] Push notifications on trade open/close
- [x] User authorization (single authorized Telegram user ID)
- [x] Daemon thread with asyncio bridge (Telegram failures cannot crash the trading loop)

### 649 passing tests across all modules.

## How to Run

```bash
# 1. Clone and set up
git clone <repo-url>
cd forex-trading-bot
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
pip install --pre -r requirements.txt

# 2. Copy .env.example to .env and fill in MT5 credentials
copy .env.example .env       # Windows

# 3. Make sure MT5 terminal is running and logged in

# 4. Run a backtest
python -m backtest --start 2024-01-01 --end 2024-12-31

# 5. Run parameter optimization
python -m backtest.optimizer --start 2024-01-01 --end 2024-12-31

# 6. Run walk-forward validation
python -m backtest.walk_forward --start 2024-01-01 --end 2024-12-31 \
    --is-days 90 --oos-days 30

# 7. Any of the above with --plot or --save-plot equity.png

# 8. Run the live bot (demo account, with Telegram)
python trading_bot.py --config config.yaml --interval 300

# 9. Run without Telegram
python trading_bot.py --config config.yaml --interval 300 --no-telegram

# 10. Generate performance report from live trades
python live_report.py [--point-value 100000] [--symbol EURUSD]

# 11. Run tests
python -m pytest tests/ --ignore=tests/test_scheduler.py -v
```

## Project Structure

```
forex-trading-bot/
├── config.yaml              # Strategy + risk guard configuration
├── config_loader.py         # YAML config loader with validation
├── trading_bot.py           # Top-level orchestrator (live trading loop)
├── live_report.py           # Performance report from live trade ledger
├── run_signals.py           # One-shot signal evaluation
├── main.py                  # Entry point for candle scheduler
├── data/
│   ├── mt5_connection.py    # MT5 connect/disconnect, credential loading
│   ├── candle_fetcher.py    # Fetch historical OHLCV candles
│   ├── candle_store.py      # SQLite storage for historical data
│   ├── scheduler.py         # APScheduler-based continuous data sync
│   ├── indicators.py        # RSI, MACD, SMA, ATR computation
│   └── chart.py             # Candlestick chart plotting
├── engine/
│   ├── account_state.py     # Read-only account & position state from MT5
│   ├── order_executor.py    # Market order execution (BUY/SELL, close)
│   ├── logging_executor.py  # Decorator that logs orders to trade store
│   ├── trade_store.py       # SQLite trade ledger
│   ├── reconciler.py        # Startup state reconciliation
│   └── risk_guard.py        # Pre-trade risk checks + kill switch
├── strategy/
│   ├── ma_crossover.py      # MA crossover signal generation
│   ├── signal_runner.py     # Evaluates strategy on candle data
│   └── signal_executor.py   # Maps signals to trade actions
├── backtest/
│   ├── __main__.py          # CLI: python -m backtest
│   ├── simulator.py         # Trade simulator (replays signals)
│   ├── report.py            # Performance metrics + equity curve
│   ├── optimizer.py         # Grid search over MA parameters
│   ├── walk_forward.py      # Rolling IS/OOS validation
│   └── visualization.py     # Equity curves, heatmaps, drawdown charts
├── tg_bot/
│   ├── bot.py               # TelegramBot daemon thread + asyncio bridge
│   ├── handlers.py          # /status, /positions, /pnl, /kill, /resume, /help
│   └── formatter.py         # Message formatting (pure functions)
├── api/                     # FastAPI + React dashboard (Phase 5b)
├── tests/                   # 649 tests across 26 test files
├── PROJECT_BRIEF.md         # Master context and rules
├── ROADMAP.md               # Phase tracking and progress
├── .env.example
└── requirements.txt
```

## Tech Stack

- **Python 3.13** — core language
- **MetaTrader 5** — broker connection via HFM
- **pandas / pandas-ta** — data handling and technical indicators
- **matplotlib / mplfinance** — chart plotting and visualization
- **PyYAML** — configuration
- **FastAPI** — API layer (Phase 5)
- **React** — web dashboard (Phase 5)
- **python-telegram-bot** — Telegram interface (Phase 5)

## Changelog

| Phase | Status | Summary |
|-------|--------|---------|
| 1 — Data Pipeline | Done | MT5 connection, candle fetching, SQLite storage, indicators (RSI/MACD/SMA/ATR), chart plotting, scheduled sync |
| 2 — Trading Engine | Done | Order execution with defensive handling, state reconciliation, trade ledger, risk guard, kill switch, live SL/TP |
| 3 — Strategy & Backtesting | Done | MA crossover strategy, backtester, parameter optimizer, SL/TP simulation, walk-forward validation, equity curve visualization, transaction costs (spread + commission), buy-and-hold benchmark. |
| 4 — Paper Trading | Done | Persistent kill switch, circuit breaker, status logging, stale detection, session summary, live report CLI. |
| 5a — Telegram Bot | Done | Remote monitoring/control from phone, trade notifications, user auth, daemon thread |
| 5b — Web Dashboard | Not Started | React web dashboard, LLM assistant |
| 6 — Deployment | Not Started | VPS hosting (Hetzner/DigitalOcean), API key security |
