"""
Configuration loading utilities for the AI crypto trading bot.

The configuration file is expected to be stored in YAML format and declares
all environment-specific parameters such as Binance API credentials, runtime
mode defaults, and trading constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml


@dataclass(frozen=True)
class APIKeys:
    """Holds API credentials for the Binance environments."""

    api_key: str
    api_secret: str


@dataclass(frozen=True)
class ExchangeConfig:
    """Exchange connection information for a specific execution mode."""

    base_url: str
    websocket_url: str
    api_keys: APIKeys
    recv_window_ms: int = 5_000


@dataclass(frozen=True)
class RiskLimits:
    """Static risk control thresholds enforced by the trading engine."""

    max_daily_loss_pct: float
    max_monthly_drawdown_pct: float
    trailing_stop_pct: float
    api_error_threshold_pct: float
    consecutive_loss_limit: int


@dataclass(frozen=True)
class MarketUniverse:
    """Universe definition for traded symbols and filters."""

    base_quote: str
    symbols: Sequence[str]
    max_symbols: int
    min_volume_ratio: float
    lookback_candles: int


@dataclass(frozen=True)
class StrategyParams:
    """Parameters controlling the feature engineering and strategy logic."""

    rl_model_path: str
    observation_window: int
    anomaly_threshold: float
    train_start_year: int
    train_end_year: int
    valid_year: int


@dataclass(frozen=True)
class RewardShapingParams:
    """Reward shaping coefficients for the reinforcement learning environment."""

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


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration for runtime diagnostics."""

    log_dir: str
    log_level: str = "INFO"
    flush_interval_sec: int = 10


@dataclass(frozen=True)
class Settings:
    """Root configuration object covering all execution facets."""

    account_size_usd: float
    execution_modes: Dict[str, ExchangeConfig]
    risk: RiskLimits
    universe: MarketUniverse
    strategy: StrategyParams
    logging: LoggingConfig
    reward_shaping: RewardShapingParams = field(default_factory=RewardShapingParams)
    data_dir: str = "data_store"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Settings":
        """
        Build a Settings object from an in-memory dictionary structure.

        Args:
            data: Parsed YAML configuration entries.

        Returns:
            Settings: Fully populated immutable configuration instance.
        """
        execution_modes = {
            key: ExchangeConfig(
                base_url=value["base_url"],
                websocket_url=value["websocket_url"],
                api_keys=APIKeys(
                    api_key=value["api_keys"]["api_key"],
                    api_secret=value["api_keys"]["api_secret"],
                ),
                recv_window_ms=value.get("recv_window_ms", 5_000),
            )
            for key, value in data["execution_modes"].items()
        }

        risk = RiskLimits(
            max_daily_loss_pct=float(data["risk"]["max_daily_loss_pct"]),
            max_monthly_drawdown_pct=float(data["risk"]["max_monthly_drawdown_pct"]),
            trailing_stop_pct=float(data["risk"]["trailing_stop_pct"]),
            api_error_threshold_pct=float(data["risk"]["api_error_threshold_pct"]),
            consecutive_loss_limit=int(data["risk"]["consecutive_loss_limit"]),
        )

        universe = MarketUniverse(
            base_quote=data["universe"]["base_quote"],
            symbols=list(data["universe"]["symbols"]),
            max_symbols=int(data["universe"]["max_symbols"]),
            min_volume_ratio=float(data["universe"]["min_volume_ratio"]),
            lookback_candles=int(data["universe"]["lookback_candles"]),
        )

        strategy = StrategyParams(
            rl_model_path=data["strategy"]["rl_model_path"],
            observation_window=int(data["strategy"]["observation_window"]),
            anomaly_threshold=float(data["strategy"]["anomaly_threshold"]),
            train_start_year=int(data["strategy"]["train_start_year"]),
            train_end_year=int(data["strategy"]["train_end_year"]),
            valid_year=int(data["strategy"]["valid_year"]),
        )

        logging_cfg = LoggingConfig(
            log_dir=data["logging"]["log_dir"],
            log_level=data["logging"].get("log_level", "INFO"),
            flush_interval_sec=int(data["logging"].get("flush_interval_sec", 10)),
        )

        reward_defaults = RewardShapingParams()
        reward_config = data.get("reward_shaping", {}) or {}
        reward = RewardShapingParams(
            action_penalty=float(
                reward_config.get("action_penalty", reward_defaults.action_penalty)
            ),
            drawdown_penalty_factor=float(
                reward_config.get(
                    "drawdown_penalty_factor", reward_defaults.drawdown_penalty_factor
                )
            ),
            drawdown_penalty_cap=float(
                reward_config.get(
                    "drawdown_penalty_cap", reward_defaults.drawdown_penalty_cap
                )
            ),
            hold_bonus=float(
                reward_config.get("hold_bonus", reward_defaults.hold_bonus)
            ),
            hold_bonus_decay=float(
                reward_config.get("hold_bonus_decay", reward_defaults.hold_bonus_decay)
            ),
            anomaly_window=int(
                reward_config.get("anomaly_window", reward_defaults.anomaly_window)
            ),
            anomaly_reward_scale=float(
                reward_config.get(
                    "anomaly_reward_scale", reward_defaults.anomaly_reward_scale
                )
            ),
            anomaly_flat_penalty=float(
                reward_config.get(
                    "anomaly_flat_penalty", reward_defaults.anomaly_flat_penalty
                )
            ),
            entry_anomaly_reward_scale=float(
                reward_config.get(
                    "entry_anomaly_reward_scale",
                    reward_defaults.entry_anomaly_reward_scale,
                )
            ),
            hold_anomaly_boost=float(
                reward_config.get(
                    "hold_anomaly_boost", reward_defaults.hold_anomaly_boost
                )
            ),
        )

        return cls(
            account_size_usd=float(data["account_size_usd"]),
            execution_modes=execution_modes,
            risk=risk,
            universe=universe,
            strategy=strategy,
            logging=logging_cfg,
            reward_shaping=reward,
            data_dir=data.get("data_dir", "data_store"),
        )


def load_settings(path: str | Path) -> Settings:
    """
    Load the application settings from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Settings: Immutable configuration object.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the YAML content is malformed or incomplete.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        try:
            raw_data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML config: {exc}") from exc

    if raw_data is None:
        raise ValueError("Configuration file is empty.")

    required_root_keys = {
        "account_size_usd",
        "execution_modes",
        "risk",
        "universe",
        "strategy",
        "logging",
    }

    missing = required_root_keys.difference(raw_data)
    if missing:
        raise ValueError(f"Missing required configuration sections: {missing}")

    return Settings.from_dict(raw_data)
