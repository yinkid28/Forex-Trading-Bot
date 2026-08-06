"""Risk controls that wrap the order executor — max position size, max daily
loss, max open trades, and a manual kill switch that flattens everything.

The call chain becomes:
    Strategy → RiskGuard → LoggingOrderExecutor → OrderExecutor → MT5

Close operations always pass through — reducing exposure is never blocked.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from engine.account_state import AccountStateReader
from engine.logging_executor import LoggingOrderExecutor
from engine.order_executor import OrderResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants (overridable via RiskGuard.__init__)
# ---------------------------------------------------------------------------

MAX_POSITION_SIZE = 0.10   # lots — absolute cap per single trade
MAX_DAILY_LOSS = 100.0     # account currency — max equity drawdown per day
MAX_OPEN_TRADES = 3        # maximum concurrent open positions
RISK_GUARD_RETCODE = -1    # sentinel retcode for "blocked by risk guard"

# Default kill switch file — project root, same pattern as trade_store.py
_DEFAULT_KILL_FILE = Path(__file__).resolve().parent.parent / "kill.switch"


# ---------------------------------------------------------------------------
# Dataclasses (all frozen — immutable results)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskCheckResult:
    """Outcome of a pre-trade risk check."""
    allowed: bool
    reason: str


@dataclass(frozen=True)
class FlattenResult:
    """Outcome of closing one position during kill-switch flatten."""
    ticket: int
    symbol: str
    success: bool
    order_result: Optional[OrderResult]
    error: str


@dataclass(frozen=True)
class FlattenReport:
    """Summary of a flatten operation."""
    total_positions: int
    closed_count: int
    failed_count: int
    results: list[FlattenResult]
    all_closed: bool


# ---------------------------------------------------------------------------
# KillSwitch
# ---------------------------------------------------------------------------

class KillSwitch:
    """Emergency stop — flattens all positions and blocks new trades.

    The flag is sticky: once activated, it stays on until explicitly reset.
    State is persisted to a file so it survives restarts.
    """

    def __init__(self, executor: LoggingOrderExecutor,
                 state_reader: AccountStateReader,
                 kill_file: Path | None = None):
        self._executor = executor
        self._state_reader = state_reader
        self._kill_file = kill_file or _DEFAULT_KILL_FILE
        self._killed = self._kill_file.exists()
        if self._killed:
            logger.critical(
                "Kill switch file found on startup (%s) — staying killed",
                self._kill_file,
            )

    @property
    def is_killed(self) -> bool:
        return self._killed

    def activate(self) -> FlattenReport:
        """Set the kill flag and best-effort close every open position.

        Sets the flag BEFORE closing, so no new trades can sneak in.
        Continues closing even if some positions fail.
        """
        self._killed = True
        try:
            self._kill_file.write_text(
                f"activated: {datetime.now(timezone.utc).isoformat()}\n"
            )
        except OSError:
            logger.exception("Failed to write kill switch file %s", self._kill_file)
        logger.critical("KILL SWITCH ACTIVATED — flattening all positions")

        try:
            positions = self._state_reader.get_positions()
        except Exception as exc:
            logger.critical(
                "Kill switch: failed to read positions: %s", exc,
            )
            return FlattenReport(
                total_positions=0,
                closed_count=0,
                failed_count=0,
                results=[],
                all_closed=False,
            )

        if not positions:
            logger.critical("Kill switch: no open positions to close")
            return FlattenReport(
                total_positions=0,
                closed_count=0,
                failed_count=0,
                results=[],
                all_closed=True,
            )

        results: list[FlattenResult] = []
        closed = 0
        failed = 0

        for pos in positions:
            try:
                order_result = self._executor.close_position(pos.ticket)
                if order_result.success:
                    closed += 1
                    results.append(FlattenResult(
                        ticket=pos.ticket,
                        symbol=pos.symbol,
                        success=True,
                        order_result=order_result,
                        error="",
                    ))
                else:
                    failed += 1
                    results.append(FlattenResult(
                        ticket=pos.ticket,
                        symbol=pos.symbol,
                        success=False,
                        order_result=order_result,
                        error=f"Close rejected: retcode={order_result.retcode}, "
                              f"comment='{order_result.comment}'",
                    ))
            except Exception as exc:
                failed += 1
                results.append(FlattenResult(
                    ticket=pos.ticket,
                    symbol=pos.symbol,
                    success=False,
                    order_result=None,
                    error=str(exc),
                ))

        report = FlattenReport(
            total_positions=len(positions),
            closed_count=closed,
            failed_count=failed,
            results=results,
            all_closed=(failed == 0),
        )

        if report.all_closed:
            logger.critical(
                "Kill switch: all %d positions closed successfully",
                report.total_positions,
            )
        else:
            logger.critical(
                "Kill switch: %d/%d closed, %d FAILED — manual intervention needed",
                closed, report.total_positions, failed,
            )

        return report

    def reset(self) -> None:
        """Clear the kill flag. Operator must explicitly decide the crisis is over."""
        self._kill_file.unlink(missing_ok=True)
        self._killed = False
        logger.warning("Kill switch RESET — new trades allowed again")


# ---------------------------------------------------------------------------
# RiskGuard
# ---------------------------------------------------------------------------

class RiskGuard:
    """Pre-trade risk checks that wrap the logging executor.

    Checks (in order):
        1. Kill switch active → block
        2. Volume > max position size → block
        3. Open positions >= max open trades → block
        4. Daily loss >= max daily loss → block

    Close operations are never blocked — reducing exposure is always allowed.
    """

    def __init__(self, executor: LoggingOrderExecutor,
                 state_reader: AccountStateReader,
                 max_position_size: float = MAX_POSITION_SIZE,
                 max_daily_loss: float = MAX_DAILY_LOSS,
                 max_open_trades: int = MAX_OPEN_TRADES,
                 kill_file: Path | None = None):
        self._executor = executor
        self._state_reader = state_reader
        self._max_position_size = max_position_size
        self._max_daily_loss = max_daily_loss
        self._max_open_trades = max_open_trades
        self._kill_switch = KillSwitch(executor, state_reader, kill_file=kill_file)

        # Daily loss baseline — current equity, not persisted
        account = state_reader.get_account_info()
        self._day_start_equity = account.equity
        self._day_start_date = datetime.now(timezone.utc).date()

    @property
    def kill_switch(self) -> KillSwitch:
        return self._kill_switch

    def _maybe_reset_daily_baseline(self) -> None:
        """Reset daily equity baseline if a new UTC day has started."""
        today = datetime.now(timezone.utc).date()
        if today != self._day_start_date:
            account = self._state_reader.get_account_info()
            self._day_start_equity = account.equity
            self._day_start_date = today
            logger.info(
                "Daily equity baseline reset: %.2f (new UTC day)",
                self._day_start_equity,
            )

    def check_risk(self, volume: float) -> RiskCheckResult:
        """Run all pre-trade risk checks in order.

        Public so the strategy can pre-check before expensive signal work.
        """
        # 1. Kill switch
        if self._kill_switch.is_killed:
            return RiskCheckResult(
                allowed=False,
                reason="Kill switch is active",
            )

        # 2. Max position size
        if volume > self._max_position_size:
            return RiskCheckResult(
                allowed=False,
                reason=f"Volume {volume} exceeds max position size "
                       f"{self._max_position_size}",
            )

        # 3. Max open trades
        positions = self._state_reader.get_positions()
        if len(positions) >= self._max_open_trades:
            return RiskCheckResult(
                allowed=False,
                reason=f"Open positions ({len(positions)}) at or above max "
                       f"({self._max_open_trades})",
            )

        # 4. Max daily loss
        self._maybe_reset_daily_baseline()
        account = self._state_reader.get_account_info()
        daily_loss = self._day_start_equity - account.equity
        if daily_loss >= self._max_daily_loss:
            return RiskCheckResult(
                allowed=False,
                reason=f"Daily loss ({daily_loss:.2f}) at or above max "
                       f"({self._max_daily_loss:.2f})",
            )

        return RiskCheckResult(allowed=True, reason="")

    def open_market_order(self, symbol: str, order_type: str, volume: float,
                          **kwargs) -> OrderResult:
        """Check risk, then delegate to executor if allowed."""
        check = self.check_risk(volume)

        if not check.allowed:
            logger.warning(
                "Risk guard BLOCKED %s %s %.2f lots: %s",
                order_type, symbol, volume, check.reason,
            )
            return OrderResult(
                success=False,
                retcode=RISK_GUARD_RETCODE,
                order_ticket=0,
                deal_ticket=0,
                symbol=symbol,
                order_type=0,
                volume=volume,
                price=0.0,
                comment=f"Risk guard: {check.reason}",
                retcode_external=0,
            )

        return self._executor.open_market_order(
            symbol, order_type, volume, **kwargs
        )

    def close_position(self, ticket: int, **kwargs) -> OrderResult:
        """Always delegate — closing reduces risk, never blocked."""
        return self._executor.close_position(ticket, **kwargs)
