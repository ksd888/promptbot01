"""
Real-time data streaming utilities leveraging Binance WebSocket feeds.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable, Deque, Dict, Iterable, Optional

import numpy as np
import pandas as pd
from binance import AsyncClient, BinanceSocketManager

from ai_crypto_bot.features.anomaly_scanner import OpportunityScanner
from ai_crypto_bot.features.technical_indicators import (
    compute_ema_ratio,
    compute_log_returns,
    compute_rsi,
    compute_volatility,
    normalize_price_series,
)
from ai_crypto_bot.logger import get_logger

logger = get_logger(__name__)

UpdateCallback = Callable[[str, "SymbolWindow"], Awaitable[None] | None]


@dataclass
class Candle:
    """Lightweight representation of a 1-minute kline."""

    open_time: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    quote_volume: float
    trades: int


class SymbolWindow:
    """
    Maintains a fixed-length sliding window of candles and derived statistics.
    """

    def __init__(self, max_candles: int = 100) -> None:
        self.max_candles = max_candles
        self.candles: Deque[Candle] = deque(maxlen=max_candles)
        self.log_returns: Deque[float] = deque(maxlen=max_candles)
        self.five_min_returns: Deque[float] = deque(maxlen=max_candles)
        self.volumes: Deque[float] = deque(maxlen=max_candles)
        self.quote_volumes: Deque[float] = deque(maxlen=max_candles)

    def update(self, candle: Candle) -> None:
        """Add a new candle and update derived rolling statistics."""
        prev_close = self.candles[-1].close_price if self.candles else None
        log_return = 0.0
        if prev_close and prev_close > 0:
            log_return = float(np.log(candle.close_price / prev_close))
        self.log_returns.append(log_return)

        if len(self.candles) >= 4:
            ref_close = self.candles[-4].close_price
            if ref_close > 0:
                five_min = float(np.log(candle.close_price / ref_close))
            else:
                five_min = 0.0
        else:
            five_min = 0.0
        self.five_min_returns.append(five_min)

        self.candles.append(candle)
        self.volumes.append(candle.volume)
        self.quote_volumes.append(candle.quote_volume)

    def close_series(self) -> pd.Series:
        """Return a pandas Series of closing prices."""
        return pd.Series(
            [c.close_price for c in self.candles],
            index=[c.open_time for c in self.candles],
        )

    def volume_series(self) -> pd.Series:
        """Return a pandas Series of quote volumes."""
        return pd.Series(
            list(self.quote_volumes),
            index=[c.open_time for c in self.candles],
        )

    def feature_dict(self) -> Dict[str, float]:
        """Compute the latest feature snapshot for RL observations."""
        closes_full = self.close_series()
        returns = compute_log_returns(closes_full)
        closes_window = closes_full.tail(60)
        volume_window = self.volume_series().tail(60)

        def _pad(series: pd.Series, target: int) -> list[float]:
            arr = series.to_numpy()
            if len(arr) >= target:
                return arr[-target:].tolist()
            pad_width = target - len(arr)
            return np.pad(arr, (pad_width, 0), constant_values=0.0).tolist()

        normalized_prices = normalize_price_series(closes_window).fillna(0.0)
        volume_median = volume_window.median() if len(volume_window) > 0 else 1.0
        volume_scaled = (volume_window / (volume_median + 1e-8)).fillna(0.0)

        features = {
            "normalized_prices_tail": _pad(normalized_prices, 60),
            "volume_tail": _pad(volume_scaled, 60),
            "rsi": float(compute_rsi(closes_full, window=14).iloc[-1])
            if len(closes_full) >= 14
            else 50.0,
            "ema_ratio": float(
                compute_ema_ratio(closes_full, fast_span=12, slow_span=26).iloc[-1]
            )
            if len(closes_full) >= 26
            else 1.0,
            "volatility": float(compute_volatility(returns, window=20).iloc[-1])
            if len(returns) >= 20
            else 0.0,
        }
        return features

    def latest_quote_volume(self) -> float:
        return self.quote_volumes[-1] if self.quote_volumes else 0.0

    def to_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame representation of stored candles."""
        data = {
            "open": [c.open_price for c in self.candles],
            "high": [c.high_price for c in self.candles],
            "low": [c.low_price for c in self.candles],
            "close": [c.close_price for c in self.candles],
            "volume": [c.volume for c in self.candles],
            "quote_volume": [c.quote_volume for c in self.candles],
            "trades": [c.trades for c in self.candles],
        }
        index = [c.open_time for c in self.candles]
        return pd.DataFrame(data, index=index)

    def five_minute_return_series(self) -> pd.Series:
        """Return a pandas Series of rolling 5-minute log returns."""
        index = [c.open_time for c in self.candles][-len(self.five_min_returns) :]
        return pd.Series(list(self.five_min_returns), index=index)


class RealtimeDataStreamer:
    """Manage Binance WebSocket subscriptions and feature updates."""

    def __init__(
        self,
        symbols: Iterable[str],
        api_key: str,
        api_secret: str,
        window: int = 100,
        update_callback: Optional[UpdateCallback] = None,
        median_volume_seed: Optional[Dict[str, float]] = None,
    ) -> None:
        self.symbols = [symbol.upper() for symbol in symbols]
        self.api_key = api_key
        self.api_secret = api_secret
        self.window = window
        self.update_callback = update_callback
        self._client: Optional[AsyncClient] = None
        self._bsm: Optional[BinanceSocketManager] = None
        self.symbol_windows: Dict[str, SymbolWindow] = {
            sym: SymbolWindow(max_candles=window) for sym in self.symbols
        }
        self.median_volume_seed: Dict[str, float] = {
            sym: median_volume_seed.get(sym, 0.0) if median_volume_seed else 0.0
            for sym in self.symbols
        }
        self.opportunity_scanner = OpportunityScanner(
            z_threshold=3.0,
            volume_multiplier=1.0,
        )
        self._stop_event = asyncio.Event()

    async def __aenter__(self) -> "RealtimeDataStreamer":
        self._client = await AsyncClient.create(self.api_key, self.api_secret)
        self._bsm = BinanceSocketManager(self._client)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.stop()

    async def stop(self) -> None:
        """Gracefully close the socket manager and client."""
        self._stop_event.set()
        if self._bsm:
            await self._bsm.close()
        if self._client:
            await self._client.close_connection()

    async def run(self) -> None:
        """Start streaming klines for all configured symbols."""
        if self._client is None or self._bsm is None:
            raise RuntimeError("RealtimeDataStreamer must be used within context.")

        streams = [f"{symbol.lower()}@kline_1m" for symbol in self.symbols]
        multiplexer = self._bsm.multiplex_socket(streams)

        async with multiplexer as stream:
            while not self._stop_event.is_set():
                event = await stream.recv()
                await self._handle_event(event)

    async def _handle_event(self, event: Dict) -> None:
        """Process a single kline event."""
        try:
            payload = event["data"]["k"]
        except KeyError:
            logger.warning("Malformed event received: %s", event)
            return

        symbol = payload["s"]
        is_closed = payload["x"]
        if not is_closed:
            return  # wait until the 1m candle is closed

        candle = Candle(
            open_time=datetime.fromtimestamp(payload["t"] / 1000, tz=timezone.utc),
            open_price=float(payload["o"]),
            high_price=float(payload["h"]),
            low_price=float(payload["l"]),
            close_price=float(payload["c"]),
            volume=float(payload["v"]),
            quote_volume=float(payload["q"]),
            trades=int(payload["n"]),
        )

        window = self.symbol_windows[symbol]
        window.update(candle)

        if self.update_callback:
            maybe_coroutine = self.update_callback(symbol, window)
            if asyncio.iscoroutine(maybe_coroutine):
                await maybe_coroutine

    def latest_opportunity(self) -> Optional[str]:
        """
        Evaluate the most recent data and return the best opportunity symbol.
        """
        returns = {
            symbol: window.five_minute_return_series()
            for symbol, window in self.symbol_windows.items()
        }
        current_volumes = {
            symbol: window.latest_quote_volume()
            for symbol, window in self.symbol_windows.items()
        }
        median_volumes = {
            symbol: (
                window.volume_series().median()
                if len(window.volumes) >= self.window
                else self.median_volume_seed.get(symbol, 1.0)
            )
            for symbol, window in self.symbol_windows.items()
        }
        opportunity = self.opportunity_scanner.scan(
            symbol_returns=returns,
            current_volumes=current_volumes,
            median_volumes=median_volumes,
        )
        return opportunity.symbol if opportunity else None

    def update_median_volume(self, symbol: str, value: float) -> None:
        """Update the cached 7-day median volume for a symbol."""
        self.median_volume_seed[symbol.upper()] = value
