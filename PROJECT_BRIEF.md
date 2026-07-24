# Forex Trading Bot — Project Brief & Working Agreement

> **Purpose of this file:** This is the master context and rulebook for building my forex trading application with an in-built bot. I (Adeyinka) am moving development to Claude Code in the terminal. Read this file fully before doing anything. It carries every decision made so far and the rules for how we work together. Keep it up to date as the source of truth.

---

## 0. Who I am and how I learn (read this first)

- I'm Adeyinka, a Computer Engineering student and part-time software engineer, based in Lagos, Nigeria.
- I build in Python, TypeScript, React, Flutter, and Next.js. I'm comfortable intermediate, not expert in trading systems — **this project is partly a learning project.**
- **The single most important rule of this project: teach me as we go.** I am not here to receive a finished black box. At every meaningful step I want to understand *what was done and why*. See Section 1 for the exact explanation rules — treat them as non-negotiable.
- My style: direct, informal, iterative. I correct things immediately. Don't over-polish or over-trim. Plain conversational language over academic prose.

---

## 1. THE EXPLANATION RULE (most important rule in this document)

This project's #1 goal, alongside working code, is that **I learn**. Therefore:

1. **Explain every meaningful step in the terminal, as we go.** Before or after doing a chunk of work (installing something, writing a module, wiring two pieces together), give me a clear, plain-English explanation of:
   - *What* you just did or are about to do,
   - *Why* it's needed / what problem it solves,
   - *How* it fits into the bigger picture,
   - Anything I should understand or watch out for.
2. **Explanations go in the terminal (preferred)** as part of your normal response, in plain language — not buried in code comments only. Assume I'm reading along and learning.
3. **On every stage transition** (moving from one Phase to the next — see Section 5), give a fuller recap: what the previous stage accomplished, what I should now understand, and what the next stage will do.
4. **Don't skip the "why."** If you make a design choice (a library, a pattern, a structure), tell me why that choice over the alternatives. That's the part I learn the most from.
5. **Match my level.** I know general software engineering; I'm newer to trading systems and quant concepts. Explain trading-specific things more carefully; don't over-explain basic Python.
6. Prefer showing me small pieces I can follow over dumping large finished files silently.

**If you ever find yourself doing several steps without explaining them, stop and explain. The explanation is not optional overhead — it is a primary deliverable.**

---

## 2. Git / commit rules

- **NEVER include "Co-Authored-By" or any "Co-Authored" line in any commit message.** No co-author attribution of any kind. Ever.
- Do not add "Generated with Claude Code" or similar signatures to commits.
- Keep commit messages clean, conventional, and descriptive of the change (e.g. `feat: add MT5 order placement`, `fix: reconnect logic on socket drop`).
- Commit at sensible checkpoints (end of a working sub-step), not giant dumps.

---

## 3. README auto-update via hooks

I want the project's `README.md` to stay current automatically as the project progresses.

- **Use Claude Code hooks** to automatically update `README.md` when we complete an update or move from one stage/phase to another.
- The README should always reflect: current phase, what works so far, how to run it, and a short changelog of what was done at each stage.
- The idea: every time we finish a meaningful chunk or transition stages, the README gets refreshed so it's never stale. Set this up early (Phase 1) so the habit is baked in.
- When we first set up hooks, **explain to me how the hook works** (per Section 1) — this is itself a learning moment.
- Note: hook configuration lives in the project's `.claude/` settings. My global Claude config is at `C:\Users\Administrator\.claude\` (Windows). Confirm the right scope when we set it up.

---

## 4. What we are building (the product)

A **forex trading application with an in-built bot** that I can run from Nigeria. It has three logical systems that live together — keep them mentally separate:

1. **Market data + indicators layer** — pulls prices, computes indicators, stores history.
2. **Trading engine** — places, tracks, and closes real orders, with hard risk controls above it. This touches money; it must be boringly reliable.
3. **The bot (strategy)** — the logic deciding what the engine does. The code to place a trade is ~20% of the work; the strategy and its validation is the hard 80%.

### Interfaces (surfaces onto the same engine)
- **Web dashboard (primary):** live charts, positions, P&L, trade history, settings, and a prominent KILL SWITCH. Likely React. This is the main "cockpit."
- **Telegram bot (secondary / pocket remote):** notifications + commands + conversational assistant. Same engine underneath.

### Telegram — two interaction layers
- **Layer 1 — Commands (free, instant, reliable):** `/status`, `/positions`, `/pnl`, `/pause`, `/kill`. Critical controls (especially `/kill`) live here so they never depend on anything fancy.
- **Layer 2 — Conversational (LLM-powered):** I can message it in plain English ("why did you close that trade?", "what's the market like today?", "should I worry about this drawdown?") and it answers in context. Uses the LLM API — cents-to-a-couple-dollars a month for a single user. Library: `python-telegram-bot`, bot created via @BotFather.
- **Safety separation:** the conversational layer EXPLAINS and INFORMS. Actual trade changes stay behind deliberate commands, never impulsive chat replies. A chatty bot must not become a dangerous one.

---

## 5. The build plan (phases — build in this order)

**Golden principle:** build and validate everything on a DEMO account first. A demo account uses the same live price feed as a real account — real prices, fake money. Do NOT connect a funded account until the bot has proven itself over weeks of paper trading. Build the engine before the pretty screens — a beautiful dashboard over a losing bot is still a losing bot.

### Phase 0 — Foundations & broker decision
- **Broker: Exness or HFM** (both accept Nigerian clients, allow EA/automated trading unrestricted, fund cleanly from Lagos, offer native Naira accounts — HFM especially strong for NGN + local support; Exness smoother for automation).
- OANDA is OUT — does not accept Nigerian retail live clients.
- Automation route: **MetaTrader 5 (MT5)** via the `MetaTrader5` Python library or MQL5 EAs. Note: MT5 automation means running an MT5 terminal that Python talks to — clunkier than a REST API, and it affects hosting later (often needs Windows).
- **Action:** open a DEMO account, get familiar with the MT5 terminal.
- Caution on broker marketing: "unlimited leverage" and "0.0 pips" are real but dangerous framing. High leverage is the fastest way to blow an account. Ignore high-frequency / institutional tiers — not needed for a first bot. Verify broker claims on their own site at signup.

### Phase 1 — Data pipeline & indicators
- Project setup: Python venv, Git repo, clean folder structure (`data/`, `engine/`, `strategy/`, `api/`, `tests/`).
- Connect to MT5, pull historical candles, store them (start with SQLite while learning; TimescaleDB/Postgres later).
- Compute indicators with `pandas-ta` / `ta` (RSI, MACD, moving averages, ATR).
- Sanity-check by plotting (mplfinance).
- **Set up the README auto-update hook here** (Section 3).
- *Done when:* one script fetches candles, stores them, computes indicators, plots a correct-looking chart. Costs nothing.

### Phase 2 — Trading engine (against demo account)
- Place a market order on demo and confirm acceptance.
- Position tracking (holdings, entry price, unrealised P&L).
- Defensive handling of EVERY call — rejections, partial fills, timeouts.
- **State reconciliation:** on startup, ask the broker "what's my actual position?" and trust that, never internal memory. Prevents post-crash disasters.
- Log everything with timestamps ("why did it do that?" must be answerable).
- **Risk controls ABOVE the strategy (not optional):** max position size, max daily loss, max open trades, and a manual KILL SWITCH that flattens everything and stops the bot. Build these now.
- *Done when:* can place, track, and close a single trade reliably on demo, with risk limits and kill switch working.

### Phase 3 — Strategy & honest backtesting
- Write ONE simple strategy (e.g. moving-average crossover). Simple on purpose — one I fully understand beats a complex one I don't.
- Add position sizing + stop-loss / take-profit to every trade.
- Backtest over years of history (Backtrader or vectorbt).
- **INCLUDE fees and slippage** — a strategy profitable only without costs is not profitable.
- Read results honestly: total return, max drawdown, win rate, and whether it beats simply holding.
- **The trap:** overfitting, lookahead bias, ignored costs make backtests lie. Backtests are a filter for BAD ideas, not proof of good ones. Stay skeptical even when it passes.

### Phase 4 — Paper trading (weeks, not days)
- Run the full bot live on the demo account, unattended, for several weeks.
- Compare live paper results vs backtest — big divergence means something's wrong; find it before real money.
- Watch weekend gaps, news spikes, reconnections — edge cases break bots.
- Kill switch always within reach.
- *Done when:* weeks of paper trading roughly match the backtest and it survived real market weirdness. Only THEN a candidate for real money — and start tiny.

### Phase 5 — Dashboard + Telegram
- **Web dashboard (primary):** positions, P&L, charts (TradingView widgets), history, settings, prominent kill switch. React.
- **Telegram (secondary):** notifications + commands (Layer 1) + conversational LLM assistant (Layer 2). Both surfaces read from the same engine.
- **LLM guide philosophy: EXPLAIN, don't COMMAND.** Summarise news, explain why an indicator flipped, describe risk. Never "buy this now." Safer, more trusted, avoids regulatory lines.

### Phase 6 — Deployment (only when live)
- Bot must run 24/5 (forex closes weekends) — can't live on my laptop; offline-while-holding-a-position is dangerous.
- **Hosting:** cheap, predictable VPS — Hetzner (~€4-5/mo) or DigitalOcean ($6/mo). NOTE: MT5 automation may require a Windows VPS — factor this in.
- **Avoid AWS** to start (overkill, surprise-bill risk). **Avoid sleeping free tiers** (Render/Railway/Fly free plans sleep idle apps — fatal for a bot holding a position). Oracle "always free" tier is an option for $0 if willing to fight the setup.
- **Security — API keys are money:** never commit keys; use env vars / secrets manager; scope keys so they can trade but NOT withdraw; encrypt at rest; restrict by IP where possible.

---

## 6. Cost reality (so I plan correctly)

- **Building & validating everything (through paper trading): essentially $0.** My laptop handles it; broker demo + free feed cost nothing.
- **Live phase: ~$6-12/month**, almost entirely the VPS. (Windows VPS for MT5 may cost a bit more than a Linux box — confirm.)
- **LLM API (Telegram Layer 2):** pay-per-use, ~cents to a couple dollars/month for solo use. Effectively free.
- **Premium data (real-time feeds ~$30-200/mo, news feeds, X/social sentiment ~$100+/mo): NOT needed to build or validate.** The broker's own free feed makes valid trade decisions. Only buy premium data if the bot is proven AND I hit a concrete limit. Defer all of it.

---

## 7. Non-negotiable safety & honesty rules

- **Profitable automated trading is HARD.** Most retail bots lose over time. Build to learn and to trade small — not as a money machine. Keep me grounded; don't hype.
- **Not financial advice.** If this ever advises/acts for other people or I charge for it, it can hit SEC Nigeria rules. Keep it private-to-me unless we deliberately decide otherwise. Public Telegram "signal" bots are a known scam format — don't let mine resemble one.
- **Risk only what I can lose.** Smallest live size the broker allows, long after paper trading succeeds.
- **The kill switch is sacred.** Always able to stop the bot and flatten positions instantly — from the web dashboard AND from Telegram.
- **Be honest about my backtests.** If a strategy fails, tell me plainly. Don't let my excitement outrun the evidence.

---

## 8. Tech stack summary

- **Language/core:** Python (engine, strategy, data). FastAPI for the API layer.
- **Broker/automation:** MT5 via `MetaTrader5` Python library (and/or MQL5 EAs) on Exness or HFM.
- **Data/indicators:** `pandas`, `pandas-ta`, `mplfinance`; SQLite → TimescaleDB/Postgres later.
- **Backtesting:** Backtrader or vectorbt.
- **Web dashboard:** React (+ TradingView charts).
- **Telegram:** `python-telegram-bot`, bot via @BotFather.
- **LLM layer:** Anthropic API (Messages API) for the conversational assistant.
- **Hosting (live):** Hetzner / DigitalOcean VPS (Windows if MT5 needs it).

---

## 9. How to start (first session on the terminal)

1. Read this whole file. Confirm you understand the Explanation Rule (Section 1), the Git rules (Section 2, especially NO "Co-Authored"), and the README-hook plan (Section 3).
2. We are at **Phase 0 → Phase 1 transition.** I'll open a demo account on Exness or HFM in parallel.
3. Start Phase 1: set up the project structure, venv, Git repo — **explaining each step as you go.**
4. Set up the README auto-update hook early, and explain how it works.
5. Then connect to MT5 and start pulling data.

**Remember: explain as you go. That's the whole point. Teach me.**