# Forex Trading Bot

A forex trading application with an in-built bot, built for learning and live trading on a demo account. Connects to MetaTrader 5 via Exness or HFM.

## Current Phase: 1 — Data Pipeline & Indicators

Setting up the project foundation: folder structure, dependencies, and data pipeline to fetch candles, compute indicators, and plot charts.

## What Works So Far

- [x] Project structure (`data/`, `engine/`, `strategy/`, `api/`, `tests/`)
- [x] Python virtual environment with initial dependencies
- [x] Git repo initialized
- [ ] MT5 connection and candle fetching
- [ ] Indicator computation (RSI, MACD, MA, ATR)
- [ ] Chart plotting with mplfinance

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
```

## Project Structure

```
forex-trading-bot/
├── data/           # Market data fetching, storage, indicators
├── engine/         # Trading engine, order placement, risk controls
├── strategy/       # Trading strategy logic
├── api/            # FastAPI web layer (dashboard + Telegram)
├── tests/          # Automated tests
├── .env.example    # Environment variable template
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python** — core language
- **MetaTrader 5** — broker connection (Exness or HFM)
- **pandas / pandas-ta** — data handling and technical indicators
- **mplfinance** — candlestick chart plotting
- **FastAPI** — API layer (Phase 5)
- **React** — web dashboard (Phase 5)
- **python-telegram-bot** — Telegram interface (Phase 5)

## Changelog

| Phase | Status | Summary |
|-------|--------|---------|
| 1 — Data Pipeline | In Progress | Project structure, venv, git repo, dependencies installed |
