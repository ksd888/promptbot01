"""
Training script for the PPO-based trading agent.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

if __package__ is None or __package__ == "":
    package_root = Path(__file__).resolve().parent.parent
    project_root = package_root.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

from ai_crypto_bot.config import Settings, load_settings
from ai_crypto_bot.logger import get_logger, setup_logging
from ai_crypto_bot.rl.trading_env import BinanceTradingEnv, EnvironmentConfig

logger = get_logger(__name__)


def load_market_data(path: Path) -> pd.DataFrame:
    """
    Load historical data from a Parquet file.

    Args:
        path: Path to the Parquet file.

    Returns:
        pd.DataFrame: Time-indexed OHLCV data.
    """
    if not path.exists():
        raise FileNotFoundError(f"Historical data file not found: {path}")
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "open_time" in df.columns:
            df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
            df = df.set_index("open_time")
        else:
            raise ValueError("DataFrame must be indexed by timestamp.")
    return df.sort_index()


def split_train_validation(
    df: pd.DataFrame, train_years: Tuple[int, int], valid_year: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split historical data into training and validation sets by year.
    """
    start_year, end_year = train_years
    train_mask = (df.index.year >= start_year) & (df.index.year <= end_year)
    valid_mask = df.index.year == valid_year
    train_df = df.loc[train_mask]
    valid_df = df.loc[valid_mask]
    if train_df.empty or valid_df.empty:
        raise ValueError("Insufficient data for requested train/validation split.")
    return train_df, valid_df


def make_env(
    data: pd.DataFrame, account_size: float, config: EnvironmentConfig
) -> VecEnv:
    """
    Create a vectorized environment for Stable-Baselines3.
    """

    def _init() -> BinanceTradingEnv:
        return BinanceTradingEnv(
            data.copy(), initial_balance=account_size, config=config
        )

    return VecMonitor(DummyVecEnv([_init]))


def compute_sharpe_ratio(returns: List[float]) -> float:
    """Compute annualized Sharpe ratio from periodic returns."""
    if not returns:
        return 0.0
    arr = np.array(returns)
    std = arr.std(ddof=1)
    if std == 0:
        return 0.0
    sharpe = np.sqrt(365 * 24 * 60) * arr.mean() / (std + 1e-8)
    return float(sharpe)


class ValidationSharpeCallback(BaseCallback):
    """
    Evaluate the agent periodically and save the best model by validation Sharpe.
    """

    def __init__(
        self,
        eval_env: VecEnv,
        eval_freq: int,
        best_model_path: Path,
        n_eval_episodes: int = 3,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.best_model_path = best_model_path
        self.n_eval_episodes = n_eval_episodes
        self.best_sharpe = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        all_returns: List[float] = []
        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = [False]
            last_equity = None
            while not done[0]:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, done, infos = self.eval_env.step(action)
                info = infos[0]
                equity = info.get("equity")
                if equity is None:
                    continue
                if last_equity is not None:
                    step_return = (equity - last_equity) / (last_equity + 1e-8)
                    all_returns.append(step_return)
                last_equity = equity
        sharpe = compute_sharpe_ratio(all_returns)
        logger.info("Validation Sharpe: %.4f (best: %.4f)", sharpe, self.best_sharpe)
        if sharpe > self.best_sharpe:
            self.best_sharpe = sharpe
            self.model.save(str(self.best_model_path))
            logger.info("New best model saved to %s", self.best_model_path)
        return True


def train_agent(
    settings: Settings,
    data_path: Path,
    output_dir: Path,
    symbol: str,
    total_timesteps: int = 2_000_000,
) -> None:
    """
    Train PPO agent and persist the best-performing model.
    """

    setup_logging(settings.logging.log_dir, settings.logging.log_level)

    df = load_market_data(data_path)
    train_df, valid_df = split_train_validation(
        df,
        (settings.strategy.train_start_year, settings.strategy.train_end_year),
        settings.strategy.valid_year,
    )

    reward_cfg = settings.reward_shaping
    env_config = EnvironmentConfig(
        window_size=settings.strategy.observation_window,
        action_penalty=reward_cfg.action_penalty,
        drawdown_penalty_factor=reward_cfg.drawdown_penalty_factor,
        drawdown_penalty_cap=reward_cfg.drawdown_penalty_cap,
        hold_bonus=reward_cfg.hold_bonus,
        hold_bonus_decay=reward_cfg.hold_bonus_decay,
        anomaly_window=reward_cfg.anomaly_window,
        anomaly_reward_scale=reward_cfg.anomaly_reward_scale,
        anomaly_flat_penalty=reward_cfg.anomaly_flat_penalty,
        entry_anomaly_reward_scale=reward_cfg.entry_anomaly_reward_scale,
        hold_anomaly_boost=reward_cfg.hold_anomaly_boost,
    )
    train_env = make_env(train_df, settings.account_size_usd, env_config)
    eval_env = make_env(valid_df, settings.account_size_usd, env_config)

    policy_kwargs = dict(net_arch=[256, 256])
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=512,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        tensorboard_log=str(output_dir / "tensorboard"),
        policy_kwargs=policy_kwargs,
        verbose=1,
    )

    best_model_path = output_dir / "best_model.zip"
    callback = ValidationSharpeCallback(
        eval_env=eval_env,
        eval_freq=10_000,
        best_model_path=best_model_path,
        n_eval_episodes=3,
    )

    logger.info(
        "Starting PPO training for %s with %d timesteps.", symbol, total_timesteps
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)

    final_model_path = output_dir / "ppo_final.zip"
    model.save(str(final_model_path))
    logger.info("Final model saved to %s", final_model_path)

    if best_model_path.exists():
        source_path = best_model_path
        logger.info("Best validation model retained from %s", source_path)
    else:
        logger.warning("Best model file not found; exporting final model instead.")
        source_path = final_model_path

    target_path = Path(settings.strategy.rl_model_path)
    if not target_path.is_absolute():
        target_path = Path.cwd() / target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() != target_path.resolve():
        shutil.copy2(source_path, target_path)
    logger.info("Agent model copied to %s", target_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO trading agent.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Parquet file containing OHLCV data for the target symbol.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ai_crypto_bot/rl"),
        help="Directory for model artifacts.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="BTCUSDT",
        help="Trading symbol used for training context.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=2_000_000,
        help="Total training timesteps.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train_agent(
        settings=settings,
        data_path=args.data_path,
        output_dir=output_dir,
        symbol=args.symbol,
        total_timesteps=args.timesteps,
    )


if __name__ == "__main__":
    main()
