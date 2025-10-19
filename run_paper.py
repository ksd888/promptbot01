"""
Paper trading runner using Binance testnet endpoints.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from ai_crypto_bot.config import load_settings
from ai_crypto_bot.engine.trading_engine import TradingEngine
from ai_crypto_bot.logger import get_logger, setup_logging

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper trading session.")
    parser.add_argument("--config", type=Path, required=True, help="Path to settings.yaml")
    parser.add_argument("--model", type=Path, required=True, help="Path to trained PPO model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)
    setup_logging(settings.logging.log_dir, settings.logging.log_level)

    engine = TradingEngine(
        settings=settings,
        mode="paper",
        model_path=args.model,
    )
    logger.info("Starting paper trading session.")
    try:
        asyncio.run(engine.run_realtime())
    except KeyboardInterrupt:
        logger.info("Paper trading interrupted by user.")


if __name__ == "__main__":
    main()

