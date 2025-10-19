"""
Utilities to download historical Binance spot market data and store it locally.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import pandas as pd
from binance import AsyncClient
from binance.exceptions import BinanceAPIException, BinanceRequestException

from ai_crypto_bot.logger import get_logger

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]

logger = get_logger(__name__)


def _transform_klines(raw_klines: Sequence[Sequence[str]]) -> pd.DataFrame:
    """Transform raw kline data into a typed pandas DataFrame."""
    if not raw_klines:
        return pd.DataFrame(columns=KLINE_COLUMNS)

    frame = pd.DataFrame(raw_klines, columns=KLINE_COLUMNS)
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]
    frame[numeric_cols] = frame[numeric_cols].astype(float)
    frame["number_of_trades"] = frame["number_of_trades"].astype(int)
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
    frame = frame.drop(columns=["ignore"]).set_index("open_time")
    return frame


async def _download_symbol_klines(
    client: AsyncClient,
    symbol: str,
    interval: str,
    start: str,
    end: str,
    semaphore: asyncio.Semaphore,
) -> pd.DataFrame:
    """
    Download historical klines for a single symbol.

    Binance returns up to 1000 klines per request; the python-binance helper
    manages pagination internally when using ``get_historical_klines``.
    """
    async with semaphore:
        try:
            klines = await client.get_historical_klines(
                symbol=symbol,
                interval=interval,
                start_str=start,
                end_str=end,
            )
            logger.info("Fetched %s klines for %s", len(klines), symbol)
            return _transform_klines(klines)
        except (BinanceAPIException, BinanceRequestException) as err:
            logger.error("Failed to download klines for %s: %s", symbol, err)
            raise


async def download_market_data(
    symbols: Iterable[str],
    start: str,
    end: str,
    storage_dir: str,
    api_key: str,
    api_secret: str,
    interval: str = "1m",
    max_concurrent: int = 3,
) -> None:
    """
    Download historical klines for multiple symbols and store them as Parquet.

    Args:
        symbols: Iterable of symbols to download, e.g. ``["BTCUSDT", "ETHUSDT"]``.
        start: Start date string in Binance-compatible format (e.g. "1 Jan, 2022").
        end: End date string (e.g. "31 Dec, 2024").
        storage_dir: Directory where Parquet files are saved.
        api_key: Binance API key.
        api_secret: Binance API secret.
        interval: Kline interval, defaults to "1m".
        max_concurrent: Maximum number of simultaneous requests.
    """
    Path(storage_dir).mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrent)

    client = await AsyncClient.create(api_key, api_secret)
    try:
        tasks = [
            _download_symbol_klines(
                client=client,
                symbol=symbol,
                interval=interval,
                start=start,
                end=end,
                semaphore=semaphore,
            )
            for symbol in symbols
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for symbol, result in zip(symbols, results, strict=False):
            if isinstance(result, Exception):
                logger.warning("Skipping %s due to prior errors.", symbol)
                continue

            outfile = Path(storage_dir) / f"{symbol}_{interval}.parquet"
            result.to_parquet(outfile, compression="snappy")
            logger.info("Stored %s rows for %s at %s", len(result), symbol, outfile)
    finally:
        await client.close_connection()


def run_download_job(
    symbols: List[str],
    storage_dir: str,
    api_key: str,
    api_secret: str,
    start: str = "1 Jan, 2022",
    end: str = "31 Mar, 2025",
    interval: str = "1m",
    max_concurrent: int = 3,
) -> None:
    """
    Convenience wrapper to launch the asyncio download job.
    """
    logger.info(
        "Starting historical data download for %d symbols (%s to %s).",
        len(symbols),
        start,
        end,
    )
    asyncio.run(
        download_market_data(
            symbols=symbols,
            start=start,
            end=end,
            storage_dir=storage_dir,
            api_key=api_key,
            api_secret=api_secret,
            interval=interval,
            max_concurrent=max_concurrent,
        )
    )


if __name__ == "__main__":
    raise SystemExit(
        "This module is not meant to be executed directly without parameters. "
        "Import `run_download_job` from a runner script."
    )

