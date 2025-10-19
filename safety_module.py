"""
Risk and safety mechanisms shared across execution modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class TradeOutcome:
    """Represents the result of a trade for risk accounting."""

    timestamp: datetime
    pnl: float


class CircuitBreaker:
    """
    Monitors drawdowns, consecutive losses, and API error rate.
    """

    def __init__(
        self,
        max_daily_loss_pct: float,
        consecutive_loss_limit: int,
        api_error_threshold_pct: float,
    ) -> None:
        self.max_daily_loss_pct = max_daily_loss_pct
        self.consecutive_loss_limit = consecutive_loss_limit
        self.api_error_threshold_pct = api_error_threshold_pct
        self.current_day: date | None = None
        self.day_start_equity: float = 0.0
        self.consecutive_losses: int = 0
        self.api_calls: int = 0
        self.api_errors: int = 0

    def _maybe_roll_day(self, timestamp: datetime, equity: float) -> None:
        trade_day = timestamp.date()
        if self.current_day != trade_day:
            self.current_day = trade_day
            self.day_start_equity = equity
            self.consecutive_losses = 0
            self.api_calls = 0
            self.api_errors = 0

    def update_equity(self, timestamp: datetime, equity: float) -> bool:
        """
        Update intra-day equity and evaluate daily loss breach.

        Returns:
            bool: True if trading should halt.
        """
        self._maybe_roll_day(timestamp, equity)
        loss_pct = (equity - self.day_start_equity) / (self.day_start_equity + 1e-8)
        return loss_pct <= -self.max_daily_loss_pct

    def register_trade(self, pnl: float) -> bool:
        """
        Register trade PnL and evaluate consecutive loss breach.

        Returns:
            bool: True if trading should halt.
        """
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        return self.consecutive_losses >= self.consecutive_loss_limit

    def register_api_call(self, success: bool) -> bool:
        """
        Track API error rate and determine if halt is required.
        """
        self.api_calls += 1
        if not success:
            self.api_errors += 1
        if self.api_calls < 20:
            return False
        error_rate = self.api_errors / self.api_calls
        return error_rate >= self.api_error_threshold_pct


class TrailingStopManager:
    """Maintains trailing stop state per symbol."""

    def __init__(self, stop_pct: float) -> None:
        self.stop_pct = stop_pct
        self.highest_price: float = 0.0

    def reset(self) -> None:
        self.highest_price = 0.0

    def update(self, price: float) -> bool:
        """
        Update trailing stop with the latest trade price.

        Returns:
            bool: True if trailing stop is triggered.
        """
        if self.highest_price == 0 or price > self.highest_price:
            self.highest_price = price
            return False
        threshold_price = self.highest_price * (1 - self.stop_pct)
        return price <= threshold_price


class MarketRegimeFilter:
    """Determines if market regime permits new long entries."""

    def __init__(self, disable_threshold: float = 0.7) -> None:
        self.disable_threshold = disable_threshold
        self.symbol_status: Dict[str, bool] = {}

    def update(self, symbol: str, closes: pd.Series) -> None:
        """
        Update regime assessment for a symbol.

        Args:
            symbol: Trading symbol identifier.
            closes: Series of closing prices.
        """
        if len(closes) < 200:
            return
        ema_200 = closes.ewm(span=200, adjust=False).mean()
        below = closes.iloc[-1] < ema_200.iloc[-1]
        self.symbol_status[symbol] = bool(below)

    def allow_entry(self) -> bool:
        """
        Returns True if market regime permits new long positions.
        """
        if not self.symbol_status:
            return True
        below_count = sum(self.symbol_status.values())
        total = len(self.symbol_status)
        return (below_count / total) < self.disable_threshold


class KillSwitch:
    """External manual kill switch monitored via sentinel file."""

    def __init__(self, flag_path: str) -> None:
        self.flag_path = Path(flag_path)

    def is_triggered(self) -> bool:
        return self.flag_path.exists()

