"""
Gym-compatible reinforcement learning environment for Binance spot trading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from ai_crypto_bot.features.anomaly_scanner import compute_modified_z_score
from ai_crypto_bot.features.technical_indicators import (
    compute_ema_ratio,
    compute_log_returns,
    compute_rsi,
    compute_volatility,
    normalize_price_series,
)


@dataclass
class EnvironmentConfig:
    """Environment configuration parameters."""

    window_size: int = 60
    fee_rate: float = 0.001  # 0.1% trading fee
    slippage: float = 0.0005  # 0.05% assumed slippage
    min_notional: float = 10.0
    action_penalty: float = 0.00015
    drawdown_penalty_factor: float = 0.4
    drawdown_penalty_cap: float = 0.02
    hold_bonus: float = 0.00035
    hold_bonus_decay: float = 0.000015
    anomaly_window: int = 45
    anomaly_reward_scale: float = 0.00045
    anomaly_flat_penalty: float = 0.00012
    entry_anomaly_reward_scale: float = 0.00025
    hold_anomaly_boost: float = 0.00018


class BinanceTradingEnv(gym.Env):
    """
    Custom environment modelling single-asset spot trading on Binance.

    Observations:
        - Normalized OHLC data for the last 60 candles (close-based normalization)
        - Normalized volume series
        - RSI(14), EMA(12)/EMA(26) ratio, rolling volatility (20)
        - Current allocation (0.0 or 1.0)

    Actions:
        0 = HOLD, 1 = BUY_FULL, 2 = SELL_FULL
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        data: pd.DataFrame,
        initial_balance: float = 300.0,
        config: Optional[EnvironmentConfig] = None,
    ) -> None:
        super().__init__()
        if data.empty:
            raise ValueError("Historical data must not be empty.")
        required_cols = {"open", "high", "low", "close", "volume", "quote_volume"}
        missing = required_cols.difference(data.columns)
        if missing:
            raise ValueError(f"Dataframe missing required columns: {missing}")

        self.data = data.sort_index()
        self.initial_balance = initial_balance
        self.config = config or EnvironmentConfig()

        self.window_size = self.config.window_size
        self.fee_rate = self.config.fee_rate
        self.slippage = self.config.slippage
        self.min_notional = self.config.min_notional
        self.action_penalty = self.config.action_penalty
        self.drawdown_penalty_factor = self.config.drawdown_penalty_factor
        self.drawdown_penalty_cap = self.config.drawdown_penalty_cap
        self.hold_bonus = self.config.hold_bonus
        self.hold_bonus_decay = self.config.hold_bonus_decay
        self.anomaly_window = self.config.anomaly_window
        self.anomaly_reward_scale = self.config.anomaly_reward_scale
        self.anomaly_flat_penalty = self.config.anomaly_flat_penalty
        self.entry_anomaly_reward_scale = self.config.entry_anomaly_reward_scale
        self.hold_anomaly_boost = self.config.hold_anomaly_boost

        self.action_space = spaces.Discrete(3)
        obs_length = self.window_size * 2 + 4  # prices, volume, indicators + allocation
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_length,),
            dtype=np.float32,
        )

        self._prepare_indicators()
        self.reset()

    def _prepare_indicators(self) -> None:
        """Precompute indicator columns to speed up observation retrieval."""
        self.data["log_return"] = compute_log_returns(self.data["close"])
        self.data["rsi"] = compute_rsi(self.data["close"], window=14)
        self.data["ema_ratio"] = compute_ema_ratio(
            self.data["close"], fast_span=12, slow_span=26
        )
        self.data["volatility"] = compute_volatility(self.data["log_return"], window=20)
        self._compute_anomaly_scores()

    def _compute_anomaly_scores(self) -> None:
        """Derive modified Z-score anomaly signals from recent log returns."""
        window = max(10, int(self.anomaly_window))
        if "log_return" not in self.data.columns:
            self.data["log_return"] = compute_log_returns(self.data["close"])

        def rolling_score(series: pd.Series) -> float:
            score = compute_modified_z_score(series)
            if not np.isfinite(score):
                return 0.0
            return float(score)

        self.data["anomaly_score"] = (
            self.data["log_return"]
            .rolling(window=window, min_periods=max(5, window // 2))
            .apply(rolling_score, raw=False)
            .fillna(0.0)
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> tuple[np.ndarray, Dict]:
        """Reset environment state."""
        super().reset(seed=seed)
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.coin_quantity = 0.0
        self.position = 0  # 0 = USDT, 1 = in coin
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.trades = 0
        self.returns_history: list[float] = []
        self.hold_duration = 0
        return self._get_observation(), {}

    def _get_price_window(self) -> pd.DataFrame:
        start = self.current_step - self.window_size
        end = self.current_step
        return self.data.iloc[start:end]

    def _get_observation(self) -> np.ndarray:
        window = self._get_price_window()
        closes = window["close"]
        normalized_prices = normalize_price_series(closes).to_numpy()
        volume = window["quote_volume"]
        volume_scaled = (volume / (volume.median() + 1e-8)).to_numpy()

        rsi = float(self.data.iloc[self.current_step - 1]["rsi"])
        ema_ratio = float(self.data.iloc[self.current_step - 1]["ema_ratio"])
        volatility = float(self.data.iloc[self.current_step - 1]["volatility"])

        obs = np.concatenate(
            [
                normalized_prices,
                volume_scaled,
                np.array([rsi, ema_ratio, volatility, float(self.position)]),
            ]
        )
        return obs.astype(np.float32)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")

        previous_equity = self.equity
        price = float(self.data.iloc[self.current_step]["close"])
        reward = 0.0
        trade_executed = False
        anomaly_score = float(self.data.iloc[self.current_step]["anomaly_score"])

        if action == 1 and self.position == 0:
            self._open_position(price)
            trade_executed = True
        elif action == 2 and self.position == 1:
            self._close_position(price)
            trade_executed = True

        self._update_equity(price)
        portfolio_return = (self.equity - previous_equity) / (previous_equity + 1e-8)
        reward += portfolio_return

        self.returns_history.append(portfolio_return)
        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = (self.equity - self.peak_equity) / (self.peak_equity + 1e-8)
        if drawdown < 0:
            penalty = self.drawdown_penalty_factor * drawdown
            if self.drawdown_penalty_cap > 0:
                penalty = max(penalty, -self.drawdown_penalty_cap)
            reward += penalty

        if trade_executed:
            reward -= self.action_penalty
            self.trades += 1
            if action == 1:
                reward += self.entry_anomaly_reward_scale * max(anomaly_score, 0.0)
            self.hold_duration = 0
        elif self.position == 1:
            step_bonus = max(
                self.hold_bonus - self.hold_bonus_decay * self.hold_duration, 0.0
            )
            anomaly_component = (
                self.anomaly_reward_scale * anomaly_score
                if anomaly_score >= 0
                else 0.5 * self.anomaly_reward_scale * anomaly_score
            )
            if anomaly_score > 0:
                anomaly_component += self.hold_anomaly_boost * anomaly_score
            reward += step_bonus + anomaly_component
            self.hold_duration += 1
        else:
            if anomaly_score > 0:
                reward -= 0.5 * self.anomaly_flat_penalty * anomaly_score
            elif anomaly_score < 0:
                reward += 0.25 * self.anomaly_flat_penalty * (-anomaly_score)
            self.hold_duration = 0

        self.current_step += 1
        done = self.current_step >= len(self.data)

        if done and self.returns_history:
            downside = [r for r in self.returns_history if r < 0]
            if downside:
                downside_std = np.std(downside) + 1e-8
                sortino = np.mean(self.returns_history) / downside_std
            else:
                sortino = float(np.mean(self.returns_history))
            reward += sortino

        info: Dict[str, float] = {
            "equity": self.equity,
            "balance": self.balance,
            "coin_quantity": self.coin_quantity,
            "drawdown": drawdown,
            "trades": self.trades,
            "anomaly_score": anomaly_score,
        }
        observation = self._get_observation()
        terminated = done
        truncated = False
        return observation, float(reward), terminated, truncated, info

    def _open_position(self, price: float) -> None:
        """Buy the asset with full available balance."""
        effective_price = price * (1 + self.slippage)
        if self.balance < self.min_notional:
            return
        qty = (self.balance * (1 - self.fee_rate)) / effective_price
        self.coin_quantity = qty
        self.balance = 0.0
        self.position = 1

    def _close_position(self, price: float) -> None:
        """Sell the entire position back to USDT."""
        effective_price = price * (1 - self.slippage)
        usdt = self.coin_quantity * effective_price * (1 - self.fee_rate)
        self.balance += usdt
        self.coin_quantity = 0.0
        self.position = 0

    def _update_equity(self, price: float) -> None:
        coin_value = self.coin_quantity * price
        self.equity = self.balance + coin_value

    def render(self, mode: str = "human") -> None:
        print(
            f"Step: {self.current_step} | Equity: {self.equity:.2f} "
            f"| Position: {self.position} | Coin Qty: {self.coin_quantity:.6f}"
        )
