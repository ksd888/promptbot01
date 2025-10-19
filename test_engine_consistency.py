"""
Unit tests ensuring backtest, paper, and live modes share identical state logic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_crypto_bot.config import load_settings
from ai_crypto_bot.data.stream_realtime import Candle
from ai_crypto_bot.engine.trading_engine import TradingEngine
from ai_crypto_bot.rl.trading_env import BinanceTradingEnv


@pytest.fixture(scope="module")
def synthetic_data() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=150, freq="1min", tz="UTC")
    prices = np.linspace(100, 120, num=150)
    frame = pd.DataFrame(
        {
            "open": prices,
            "high": prices * 1.002,
            "low": prices * 0.998,
            "close": prices,
            "volume": np.random.uniform(10, 50, size=150),
            "quote_volume": np.random.uniform(1000, 5000, size=150),
            "number_of_trades": np.random.randint(10, 200, size=150),
        },
        index=index,
    )
    return frame


class _DummyModel:
    def predict(self, observation, deterministic=True):  # pragma: no cover - simple stub
        return np.array([0]), None


@pytest.fixture(autouse=True)
def patch_rl_model(monkeypatch):
    monkeypatch.setattr(
        "ai_crypto_bot.engine.trading_engine.PPO.load",
        lambda *args, **kwargs: _DummyModel(),
    )


def test_observation_alignment(synthetic_data: pd.DataFrame) -> None:
    settings = load_settings(Path("ai_crypto_bot/config/settings.yaml"))
    engine = TradingEngine(
        settings=settings,
        mode="backtest",
        model_path=Path("ai_crypto_bot/rl/agent_model.zip"),
        data_dir=Path("ai_crypto_bot/data_store"),
    )
    symbol = engine.symbols[0]
    window = engine.symbol_windows[symbol]

    for timestamp, row in synthetic_data.iterrows():
        candle = Candle(
            open_time=timestamp,
            open_price=float(row["open"]),
            high_price=float(row["high"]),
            low_price=float(row["low"]),
            close_price=float(row["close"]),
            volume=float(row["volume"]),
            quote_volume=float(row["quote_volume"]),
            trades=int(row["number_of_trades"]),
        )
        window.update(candle)

    env = BinanceTradingEnv(
        data=synthetic_data,
        initial_balance=settings.account_size_usd,
    )
    obs, _ = env.reset()
    env.current_step = len(synthetic_data)
    env_obs = env._get_observation()
    engine_obs = engine._build_observation(symbol, window)
    assert env_obs.shape == engine_obs.shape
    np.testing.assert_allclose(env_obs, engine_obs, atol=1e-5)
