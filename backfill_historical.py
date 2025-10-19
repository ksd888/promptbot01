"""
Batch backfill utility for downloading multi-year Binance spot data.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd

from ai_crypto_bot.config import Settings, load_settings
from ai_crypto_bot.data.fetch_historical import _transform_klines
from ai_crypto_bot.logger import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class BackfillConfig:
    symbols: Sequence[str]
    start_year: int
    end_year: int
    chunk_months: int
    storage_dir: Path
    api_key: str
    api_secret: str


def generate_ranges(
    start_year: int,
    end_year: int,
    chunk_months: int = 3,
) -> List[Tuple[str, str]]:
    """
    Generate inclusive date ranges (start_str, end_str) to query Binance.
    """
    ranges: list[Tuple[str, str]] = []
    for year in range(start_year, end_year + 1):
        month = 1
        while month <= 12:
            end_month = month + chunk_months
            end_year_local = year
            if end_month > 12:
                end_month -= 12
                end_year_local += 1
            start_ts = pd.Timestamp(year=year, month=month, day=1)
            end_ts = pd.Timestamp(year=end_year_local, month=end_month, day=1)
            start_str = f"{start_ts.day} {start_ts:%b, %Y}"
            end_str = f"{end_ts.day} {end_ts:%b, %Y}"
            ranges.append((start_str, end_str))
            if end_year_local > end_year:
                break
            month += chunk_months
    return ranges


def merge_and_save(file_path: Path, frames: Iterable[pd.DataFrame]) -> None:
    """
    Merge newly downloaded frames with existing Parquet contents and deduplicate.
    """
    combined_frames = [frame for frame in frames if not frame.empty]
    if file_path.exists():
        existing = pd.read_parquet(file_path)
        combined_frames.insert(0, existing)
    if not combined_frames:
        logger.warning("No data available to write for %s", file_path.name)
        return
    merged = pd.concat(combined_frames).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    merged.to_parquet(file_path, compression="snappy")
    logger.info("Wrote %s rows to %s", len(merged), file_path)


def backfill_symbol(config: BackfillConfig, symbol: str, ranges: Sequence[Tuple[str, str]]) -> None:
    """
    Download specified ranges for one symbol and persist to Parquet.
    """
    from binance.client import Client

    client = Client(api_key=config.api_key, api_secret=config.api_secret)
    frames: list[pd.DataFrame] = []
    try:
        for start_str, end_str in ranges:
            logger.info("[%s] Downloading %s -> %s", symbol, start_str, end_str)
            klines = client.get_historical_klines(
                symbol=symbol,
                interval=Client.KLINE_INTERVAL_1MINUTE,
                start_str=start_str,
                end_str=end_str,
            )
            if not klines:
                logger.warning("[%s] No data returned for %s -> %s", symbol, start_str, end_str)
                continue
            frame = _transform_klines(klines)
            frames.append(frame)
    finally:
        client.close_connection()

    file_path = config.storage_dir / f"{symbol}_1m.parquet"
    merge_and_save(file_path, frames)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill historical OHLCV data.")
    parser.add_argument("--config", type=Path, required=True, help="Path to settings.yaml")
    parser.add_argument(
        "--start-year", type=int, default=2022, help="First year to backfill (inclusive)"
    )
    parser.add_argument(
        "--end-year", type=int, default=2023, help="Last year to backfill (inclusive)"
    )
    parser.add_argument(
        "--chunk-months",
        type=int,
        default=3,
        help="Number of months per download chunk (Binance limit friendly).",
    )
    parser.add_argument(
        "--symbols",
        nargs="*",
        help="Optional subset of symbols; defaults to all from config universe.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)
    setup_logging(settings.logging.log_dir, settings.logging.log_level)

    storage_dir = Path(settings.data_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    symbols = args.symbols if args.symbols else settings.universe.symbols
    ranges = generate_ranges(args.start_year, args.end_year, args.chunk_months)

    exchange_cfg = settings.execution_modes["backtest"]
    config = BackfillConfig(
        symbols=symbols,
        start_year=args.start_year,
        end_year=args.end_year,
        chunk_months=args.chunk_months,
        storage_dir=storage_dir,
        api_key=exchange_cfg.api_keys.api_key,
        api_secret=exchange_cfg.api_keys.api_secret,
    )

    for symbol in symbols:
        backfill_symbol(config, symbol, ranges)


if __name__ == "__main__":
    main()
