# Roadmap — Forex Trading Bot

> Maps all completed and upcoming work to the phases defined in `PROJECT_BRIEF.md`.
> This is the single source of truth for "where are we and what's next."

---

## Brief Phase 1 — Data Pipeline & Indicators (DONE)

**Goal:** Fetch candles from MT5, store them, compute indicators, plot charts.

| Step | Commit | What was built |
|------|--------|----------------|
| Project setup | `b7283a1` | Folder structure (`data/`, `engine/`, `strategy/`, `api/`, `tests/`), venv, Git repo, `.gitignore` |
| MT5 connection + candle fetching | `952c6e9` | `MT5Connection` (connect/disconnect, context manager), `candle_fetcher` (any symbol/timeframe), indicators (RSI, MACD, SMA, ATR via pandas-ta), chart plotting (mplfinance) |
| SQLite storage | `c5216c3` | `CandleStore` — upsert candles to SQLite, load with date filters |
| Scheduled sync | `52f8a3a` | `CandleScheduler` — APScheduler-based continuous data fetching |

**Key files:** `data/mt5_connection.py`, `data/candle_fetcher.py`, `data/candle_store.py`, `data/indicators.py`, `data/chart.py`, `data/scheduler.py`, `main.py`

---

## Brief Phase 2 — Trading Engine (DONE)

**Goal:** Place orders on demo, track positions, defensive handling, state reconciliation, risk controls, kill switch.

| Step | Commit | What was built |
|------|--------|----------------|
| Account state reader | `37332d4` | Read-only view of account info + open positions from MT5 |
| Market order execution | `233dd51` | `OrderExecutor` — BUY/SELL market orders, close by ticket |
| Defensive order handling | `de118e6` | Fill detection, pre-trade checks, retry with fresh price on requote |
| State reconciliation + trade log | `6338469` | `TradeStore` (SQLite ledger), `Reconciler` (adopt orphans, close phantoms), `LoggingOrderExecutor` (decorator that logs to store) |
| Risk guard + kill switch | `d1239a4` | `RiskGuard` — max position size, max daily loss, max open trades, kill switch that flattens everything |
| Live SL/TP order placement | `8770171` | SL/TP distances threaded through entire execution chain (SignalExecutor -> RiskGuard -> LoggingExecutor -> OrderExecutor -> MT5) |

**Key files:** `engine/account_state.py`, `engine/order_executor.py`, `engine/logging_executor.py`, `engine/trade_store.py`, `engine/reconciler.py`, `engine/risk_guard.py`

---

## Brief Phase 3 — Strategy & Honest Backtesting (DONE)

**Goal:** Write one simple strategy (MA crossover), backtest with fees/slippage, optimize, validate honestly.

| Step | Commit | What was built |
|------|--------|----------------|
| MA crossover strategy + config | `117aeb7` | `MACrossoverStrategy` (fast/slow MA crossover signals), `config_loader` (YAML config), `config.yaml` |
| Signal executor + trading bot | `d65dbd7` | `SignalRunner` (evaluates strategy on candle data), `SignalExecutor` (maps signals to trade actions), `TradingBot` (top-level orchestrator wiring everything) |
| Backtesting engine | `a3539b2` | `TradeSimulator` (replays signals, simulates trades), `build_report()` (computes metrics: PnL, win rate, drawdown, profit factor), CLI via `python -m backtest` |
| Parameter optimization | `d087bd3` | Grid search over (fast, slow) period pairs, sorted by configurable metric, min-trade filter |
| SL/TP simulation | `c7815e3` | Intra-candle SL/TP hit detection using OHLC bars, close reason tracking (signal/stop_loss/take_profit/forced) |
| Walk-forward validation | `478a80c` | Rolling IS/OOS windows, per-window optimization, aggregate OOS metrics, sequential drawdown |
| Equity curve visualization | *(uncommitted)* | `plot_equity_curve()`, `plot_walk_forward()`, `plot_optimization_heatmap()`, `show_or_save()`, `--plot`/`--save-plot` CLI flags on all three CLIs |
| Transaction costs | *(uncommitted)* | `spread` + `commission_per_lot` params on `TradeSimulator`, deducted from each trade's profit. `--spread`/`--commission` CLI flags on all three CLIs. |
| Buy-and-hold benchmark | *(uncommitted)* | `bah_pnl`, `bah_return`, `excess_pnl` on `BacktestReport`. B&H section in CLI, dashed line on equity chart, B&H footer in optimizer, per-window B&H in walk-forward. |

**Key files:** `strategy/ma_crossover.py`, `strategy/signal_runner.py`, `strategy/signal_executor.py`, `backtest/simulator.py`, `backtest/report.py`, `backtest/optimizer.py`, `backtest/walk_forward.py`, `backtest/visualization.py`, `trading_bot.py`, `config_loader.py`, `config.yaml`

---

## Brief Phase 4 — Paper Trading (IN PROGRESS)

**Goal:** Run the full bot live on demo, unattended, for several weeks. Compare live results vs backtest.

| Step | What was built |
|------|----------------|
| Persistent kill switch | `KillSwitch` persists state to file — survives restarts. Reads on startup, writes on activate, deletes on reset. |
| Reconnection circuit breaker | Tracks consecutive MT5 connection failures. Activates kill switch at configurable threshold (default 5). |
| Status logging | Tick counter, heartbeat every tick, richer status summary every 12 ticks with open positions, trade count, kill switch status. |
| Stale candle detection | Warns when latest candle is older than 2× the expected timeframe interval. Timeframe-to-seconds lookup table. |
| Session summary | Logs duration, tick count, trades opened/closed, realized P&L, and kill switch status on shutdown. |
| Live performance report | `live_report.py` CLI — reads TradeStore, converts closed trades to SimulatedTrades (recomputing profit from prices), produces same report as backtester. |

**Key files:** `engine/risk_guard.py`, `trading_bot.py`, `live_report.py`, `config.yaml`

**Remaining:** Run bot on demo for weeks, monitor, compare live vs backtest results.

---

## Brief Phase 5 — Dashboard + Telegram (IN PROGRESS)

**Goal:** Web dashboard (React) + Telegram bot (commands + LLM conversational assistant).

### Phase 5a — Telegram Bot (DONE)

| Step | What was built |
|------|----------------|
| Message formatters | Pure formatting functions for status, positions, P&L, kill result, help, trade notifications |
| Command handlers | Async handlers for `/status`, `/positions`, `/pnl`, `/kill`, `/resume`, `/help` with per-user auth |
| TelegramBot class | Daemon thread lifecycle with asyncio bridge, start/stop, threadsafe notifications |
| Trading bot integration | `set_telegram_bot()`, auto start/stop in lifecycle, `--no-telegram` CLI flag |
| Trade notifications | Callback system in `LoggingOrderExecutor`, push notifications on trade open/close |

**Key files:** `tg_bot/bot.py`, `tg_bot/handlers.py`, `tg_bot/formatter.py`, `trading_bot.py`, `engine/logging_executor.py`

### Phase 5b — Web Dashboard (NOT STARTED)

- **Web dashboard:** positions, P&L, charts (TradingView widgets), history, settings, kill switch
- **Telegram Layer 2:** LLM-powered conversational assistant (Anthropic API)
- **Safety:** conversational layer explains/informs only, never executes trades

---

## Brief Phase 6 — Deployment (NOT STARTED)

**Goal:** Run 24/5 on a VPS. Secure API keys.

- VPS: Hetzner or DigitalOcean (Windows if MT5 needs it)
- API key security: env vars, no committed secrets, IP restriction
- Monitoring and alerting

---

## Test Coverage

| Area | Tests | Count |
|------|-------|-------|
| Data pipeline | `test_candle_fetcher`, `test_candle_store`, `test_indicators`, `test_scheduler` | ~40 |
| Trading engine | `test_account_state`, `test_order_executor`, `test_logging_executor`, `test_trade_store`, `test_reconciler`, `test_risk_guard`, `test_kill_switch` | ~191 |
| Strategy | `test_ma_crossover`, `test_signal_runner`, `test_signal_executor`, `test_trading_bot` | ~112 |
| Backtesting | `test_simulator`, `test_report`, `test_backtest_cli`, `test_optimizer`, `test_walk_forward` | ~200 |
| Visualization | `test_visualization` | 23 |
| Live report | `test_live_report` | 10 |
| Telegram | `test_tg_formatter`, `test_tg_handlers`, `test_tg_bot` | 52 |
| **Total** | | **644** |
