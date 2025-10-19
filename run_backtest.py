"""
Command-line entry point for running strategy backtests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd
import quantstats as qs

from ai_crypto_bot.config import load_settings
from ai_crypto_bot.engine.trading_engine import TradingEngine
from ai_crypto_bot.logger import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trading strategy backtest.")
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to settings.yaml"
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Path to trained PPO model."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ai_crypto_bot/data_store"),
        help="Directory containing historical Parquet files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)
    setup_logging(settings.logging.log_dir, settings.logging.log_level)

    engine = TradingEngine(
        settings=settings,
        mode="backtest",
        model_path=args.model,
        data_dir=args.data_dir,
    )
    metrics = engine.run_backtest()
    print("Backtest metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    if engine.equity_curve:
        equity_series = pd.Series(
            [value for _, value in engine.equity_curve],
            index=pd.to_datetime([ts for ts, _ in engine.equity_curve]),
        )
        returns = equity_series.pct_change().dropna()
        report_dir = Path("ai_crypto_bot/reports")
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "backtest_report.html"
        qs.reports.html(
            returns,
            output=str(report_path),
            title="AI Crypto Bot Backtest",
        )
        print(f"QuantStats report written to {report_path}")
    else:
        print("No equity curve available; skipping QuantStats report.")


if __name__ == "__main__":
    main()
