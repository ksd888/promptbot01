"""
Unified trading engine for backtesting, paper trading, and live execution.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from binance.client import Client
from stable_baselines3 import PPO

from ai_crypto_bot.config import Settings
from ai_crypto_bot.data.stream_realtime import Candle, RealtimeDataStreamer, SymbolWindow
from ai_crypto_bot.features.anomaly_scanner import Opportunity, OpportunityScanner
from ai_crypto_bot.logger import get_logger
from ai_crypto_bot.risk.safety_module import (
    CircuitBreaker,
    KillSwitch,
    MarketRegimeFilter,
    TrailingStopManager,
)

logger = get_logger(__name__)

ModeLiteral = Literal["backtest", "paper", "live"]


@dataclass
class PortfolioState:
    """Tracks portfolio holdings and performance metrics."""

    balance_usdt: float
    position_symbol: Optional[str] = None
    position_qty: float = 0.0
    entry_price: float = 0.0
    equity: float = 0.0
    peak_equity: float = 0.0


class TradingEngine:
    """
    Production-grade trading engine ensuring execution parity across modes.
    """

    def __init__(
        self,
        settings: Settings,
        mode: ModeLiteral,
        model_path: Path,
        data_dir: Optional[Path] = None,
    ) -> None:
        if mode not in {"backtest", "paper", "live"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.settings = settings
        self.mode = mode
        self.model_path = model_path
        self.data_dir = data_dir or Path(settings.data_dir)

        self.symbols: List[str] = [
            symbol.upper() for symbol in settings.universe.symbols[: settings.universe.max_symbols]
        ]
        self.window_size = settings.strategy.observation_window
        self.rl_model = PPO.load(str(model_path), device="cpu")

        self.portfolio = PortfolioState(
            balance_usdt=settings.account_size_usd,
            equity=settings.account_size_usd,
            peak_equity=settings.account_size_usd,
        )

        risk_limits = settings.risk
        self.circuit_breaker = CircuitBreaker(
            max_daily_loss_pct=risk_limits.max_daily_loss_pct / 100.0,
            consecutive_loss_limit=risk_limits.consecutive_loss_limit,
            api_error_threshold_pct=risk_limits.api_error_threshold_pct / 100.0,
        )
        self.trailing_stop = TrailingStopManager(stop_pct=risk_limits.trailing_stop_pct / 100.0)
        self.market_regime = MarketRegimeFilter(disable_threshold=0.7)
        kill_switch_path = Path(settings.logging.log_dir) / "kill_switch.flag"
        self.kill_switch = KillSwitch(str(kill_switch_path))
        self.opportunity_scanner = OpportunityScanner(z_threshold=settings.strategy.anomaly_threshold)

        self.symbol_windows: Dict[str, SymbolWindow] = {
            symbol: SymbolWindow(max_candles=settings.universe.lookback_candles)
            for symbol in self.symbols
        }
        self.median_volume_cache: Dict[str, float] = {symbol: 0.0 for symbol in self.symbols}

        self.trade_log: List[Dict[str, float | str]] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.current_timestamp: Optional[datetime] = None

        self.client: Optional[Client] = None
        if mode in {"paper", "live"}:
            exchange_cfg = settings.execution_modes[mode]
            self.client = Client(
                api_key=exchange_cfg.api_keys.api_key,
                api_secret=exchange_cfg.api_keys.api_secret,
                testnet=(mode == "paper"),
            )
            self.client.API_URL = exchange_cfg.base_url  # type: ignore[attr-defined]

        logger.info(
            "Initialized TradingEngine in %s mode with %d symbols.",
            mode,
            len(self.symbols),
        )

    # --------------------------------------------------------------------- #
    # Shared state computation
    # --------------------------------------------------------------------- #

    def _build_observation(self, symbol: str, window: SymbolWindow) -> np.ndarray:
        features = window.feature_dict()
        position_flag = 1.0 if self.portfolio.position_symbol == symbol else 0.0
        obs = np.array(
            features["normalized_prices_tail"]
            + features["volume_tail"]
            + [features["rsi"], features["ema_ratio"], features["volatility"], position_flag],
            dtype=np.float32,
        )
        return obs

    def _decide_action(self, symbol: str, window: SymbolWindow) -> int:
        obs = self._build_observation(symbol, window)
        action, _ = self.rl_model.predict(obs, deterministic=True)
        return int(action)

    def _update_equity(self, price: float) -> None:
        if self.portfolio.position_symbol:
            position_value = self.portfolio.position_qty * price
        else:
            position_value = 0.0
        self.portfolio.equity = self.portfolio.balance_usdt + position_value
        self.portfolio.peak_equity = max(self.portfolio.peak_equity, self.portfolio.equity)

    def _simulate_order(
        self,
        action: str,
        symbol: str,
        price: float,
        timestamp: datetime,
    ) -> None:
        fee_rate = 0.001  # 0.1%
        slippage = 0.0005
        if action == "BUY":
            if self.portfolio.balance_usdt <= 0:
                return
            effective_price = price * (1 + slippage)
            qty = (self.portfolio.balance_usdt * (1 - fee_rate)) / effective_price
            if qty <= 0:
                return
            self.portfolio.position_symbol = symbol
            self.portfolio.position_qty = qty
            self.portfolio.entry_price = effective_price
            self.portfolio.balance_usdt = 0.0
            self.trade_log.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "symbol": symbol,
                    "action": "BUY",
                    "price": float(price),
                    "qty": float(qty),
                    "pnl": 0.0,
                    "equity": float(self.portfolio.equity),
                }
            )
            self.trailing_stop.reset()
        elif action == "SELL":
            if self.portfolio.position_symbol != symbol:
                return
            effective_price = price * (1 - slippage)
            proceeds = self.portfolio.position_qty * effective_price * (1 - fee_rate)
            pnl = proceeds - self.portfolio.entry_price * self.portfolio.position_qty
            self.portfolio.balance_usdt += proceeds
            self.trade_log.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "symbol": symbol,
                    "action": "SELL",
                    "price": float(price),
                    "qty": float(self.portfolio.position_qty),
                    "pnl": float(pnl),
                    "equity": float(self.portfolio.equity),
                }
            )
            halted = self.circuit_breaker.register_trade(pnl)
            if halted:
                logger.warning("Circuit breaker triggered due to consecutive losses.")
            self.portfolio.position_symbol = None
            self.portfolio.position_qty = 0.0
            self.portfolio.entry_price = 0.0
            self.trailing_stop.reset()

    async def _submit_market_order(
        self, symbol: str, side: str, quantity: float
    ) -> bool:
        if self.client is None:
            return False
        try:
            self.client.create_order(
                symbol=symbol,
                side=side,
                type=Client.ORDER_TYPE_MARKET,
                quantity=round(quantity, 6),
            )
            self.circuit_breaker.register_api_call(True)
            return True
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Order placement failed for %s: %s", symbol, exc)
            halted = self.circuit_breaker.register_api_call(False)
            if halted:
                logger.warning("Circuit breaker triggered by API errors.")
            return False

    # --------------------------------------------------------------------- #
    # Backtesting
    # --------------------------------------------------------------------- #

    def _load_backtest_data(self) -> Dict[str, pd.DataFrame]:
        datasets: Dict[str, pd.DataFrame] = {}
        for symbol in self.symbols:
            file_path = self.data_dir / f"{symbol}_1m.parquet"
            if not file_path.exists():
                logger.warning("Missing data file for %s at %s", symbol, file_path)
                continue
            df = pd.read_parquet(file_path)
            if "open_time" in df.columns:
                df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
                df = df.set_index("open_time")
            df = df.sort_index()
            float_cols = [
                col
                for col in [
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                    "taker_buy_base_volume",
                    "taker_buy_quote_volume",
                ]
                if col in df.columns
            ]
            df[float_cols] = df[float_cols].astype("float32")
            if "number_of_trades" in df.columns:
                df["number_of_trades"] = df["number_of_trades"].astype("int32")
            df = df.loc[~df.index.duplicated(keep="last")]
            df["median_volume_7d"] = (
                df["quote_volume"].rolling(window=7 * 24 * 60, min_periods=1).median()
            )
            datasets[symbol] = df
            self.median_volume_cache[symbol] = float(df["median_volume_7d"].iloc[-1])
        if not datasets:
            raise FileNotFoundError("No historical datasets found for backtesting.")
        return datasets

    def _backtest_iteration(
        self,
        timestamp: datetime,
        symbol: str,
        row: pd.Series,
    ) -> None:
        candle = Candle(
            open_time=timestamp,
            open_price=float(row["open"]),
            high_price=float(row["high"]),
            low_price=float(row["low"]),
            close_price=float(row["close"]),
            volume=float(row["volume"]),
            quote_volume=float(row["quote_volume"]),
            trades=int(row.get("number_of_trades", 0)),
        )
        window = self.symbol_windows[symbol]
        window.update(candle)
        self.market_regime.update(symbol, window.close_series())
        self.median_volume_cache[symbol] = float(row.get("median_volume_7d", 0.0))

    def run_backtest(self) -> Dict[str, float]:
        datasets = self._load_backtest_data()
        combined_index: Optional[pd.Index] = None
        for df in datasets.values():
            combined_index = df.index if combined_index is None else combined_index.union(df.index)
        if combined_index is None:
            raise RuntimeError("No index available for backtest.")

        total_steps = len(combined_index)

        for step_idx, timestamp in enumerate(combined_index, start=1):
            self.current_timestamp = timestamp
            for symbol, df in datasets.items():
                if timestamp not in df.index:
                    continue
                self._backtest_iteration(timestamp, symbol, df.loc[timestamp])

            if any(len(window.candles) < self.window_size for window in self.symbol_windows.values()):
                continue

            if self.kill_switch.is_triggered():
                logger.warning("Kill switch engaged. Halting backtest.")
                break

            equity_halt = self.circuit_breaker.update_equity(
                timestamp,
                self.portfolio.equity,
            )
            if equity_halt:
                logger.warning("Circuit breaker halted trading due to daily loss.")
                break

            opportunity = self._select_opportunity()
            self._process_trading_logic(timestamp, opportunity)
            self.equity_curve.append((timestamp, self.portfolio.equity))

            if step_idx % 10_000 == 0:
                logger.info(
                    "Backtest progress: %.2f%% (%d/%d)",
                    (step_idx / total_steps) * 100.0,
                    step_idx,
                    total_steps,
                )

        metrics = self._compute_metrics()
        logger.info("Backtest completed. Sharpe: %.3f | MaxDD: %.2f%%", metrics["sharpe"], metrics["max_drawdown"] * 100)
        return metrics

    # --------------------------------------------------------------------- #
    # Shared trading logic
    # --------------------------------------------------------------------- #

    def _select_opportunity(self) -> Optional[Opportunity]:
        returns = {symbol: window.five_minute_return_series() for symbol, window in self.symbol_windows.items()}
        current_volumes = {
            symbol: window.latest_quote_volume() for symbol, window in self.symbol_windows.items()
        }
        opportunity = self.opportunity_scanner.scan(
            symbol_returns=returns,
            current_volumes=current_volumes,
            median_volumes=self.median_volume_cache,
        )
        return opportunity

    def _process_trading_logic(
        self,
        timestamp: datetime,
        opportunity: Optional[Opportunity],
    ) -> None:
        if self.portfolio.position_symbol:
            current_symbol = self.portfolio.position_symbol
            window = self.symbol_windows[current_symbol]
            latest_price = window.candles[-1].close_price
            if self.trailing_stop.update(latest_price):
                logger.info("Trailing stop triggered for %s at %s", current_symbol, timestamp)
                self._simulate_order("SELL", current_symbol, latest_price, timestamp)
            else:
                action = self._decide_action(current_symbol, window)
                if action == 2:  # SELL_FULL
                    self._simulate_order("SELL", current_symbol, latest_price, timestamp)
        else:
            if opportunity and self.market_regime.allow_entry():
                window = self.symbol_windows[opportunity.symbol]
                latest_price = window.candles[-1].close_price
                action = self._decide_action(opportunity.symbol, window)
                if action == 1:  # BUY_FULL
                    self._simulate_order("BUY", opportunity.symbol, latest_price, timestamp)

        if self.portfolio.position_symbol:
            active_symbol = self.portfolio.position_symbol
            price = self.symbol_windows[active_symbol].candles[-1].close_price
        else:
            price = 0.0
        self._update_equity(price)

    # --------------------------------------------------------------------- #
    # Live and paper trading
    # --------------------------------------------------------------------- #

    async def _realtime_callback(self, symbol: str, window: SymbolWindow) -> None:
        candle = window.candles[-1]
        timestamp = candle.open_time
        self.current_timestamp = timestamp
        self.market_regime.update(symbol, window.close_series())
        rolling_median = window.volume_series().median()
        prev_median = self.median_volume_cache.get(symbol, rolling_median)
        self.median_volume_cache[symbol] = float(0.9 * prev_median + 0.1 * rolling_median)

        if len(window.candles) >= self.window_size:
            opportunity = self._select_opportunity()
            if self.kill_switch.is_triggered():
                logger.warning("Kill switch engaged. Stopping engine.")
                await self.stop()
                return
            await self._process_live_logic(timestamp, opportunity)

    async def _process_live_logic(
        self,
        timestamp: datetime,
        opportunity: Optional[Opportunity],
    ) -> None:
        if self.portfolio.position_symbol:
            symbol = self.portfolio.position_symbol
            window = self.symbol_windows[symbol]
            price = window.candles[-1].close_price
            if self.trailing_stop.update(price):
                executed = await self._execute_live_exit(symbol, price)
                if executed:
                    self._update_equity(price)
                return
            action = self._decide_action(symbol, window)
            if action == 2:
                executed = await self._execute_live_exit(symbol, price)
                if executed:
                    self._update_equity(price)
        elif opportunity and self.market_regime.allow_entry():
            symbol = opportunity.symbol
            window = self.symbol_windows[symbol]
            price = window.candles[-1].close_price
            action = self._decide_action(symbol, window)
            if action == 1:
                await self._execute_live_entry(symbol, price)
                self._update_equity(price)

    async def _execute_live_entry(self, symbol: str, price: float) -> None:
        if self.portfolio.balance_usdt <= 0:
            return
        self._update_equity(price)
        qty = (self.portfolio.balance_usdt * 0.999) / price
        success = await self._submit_market_order(symbol, Client.SIDE_BUY, qty)
        if success:
            self.portfolio.position_symbol = symbol
            self.portfolio.position_qty = qty
            self.portfolio.entry_price = price
            self.portfolio.balance_usdt = 0.0
            self.trailing_stop.reset()

    async def _execute_live_exit(self, symbol: str, price: float) -> bool:
        if self.portfolio.position_symbol != symbol:
            return False
        qty = self.portfolio.position_qty
        success = await self._submit_market_order(symbol, Client.SIDE_SELL, qty)
        if success:
            proceeds = qty * price * 0.999
            pnl = proceeds - self.portfolio.entry_price * qty
            self.portfolio.balance_usdt += proceeds
            self.trade_log.append(
                {
                    "timestamp": (self.current_timestamp or datetime.now(timezone.utc)).isoformat(),
                    "symbol": symbol,
                    "action": "SELL",
                    "price": float(price),
                    "qty": float(qty),
                    "pnl": float(pnl),
                    "equity": float(self.portfolio.equity),
                }
            )
            halted = self.circuit_breaker.register_trade(pnl)
            if halted:
                logger.warning("Circuit breaker triggered after live trade.")
            self.portfolio.position_symbol = None
            self.portfolio.position_qty = 0.0
            self.portfolio.entry_price = 0.0
            self.trailing_stop.reset()
        return success

    async def run_realtime(self) -> None:
        exchange_cfg = self.settings.execution_modes[self.mode]
        streamer = RealtimeDataStreamer(
            symbols=self.symbols,
            api_key=exchange_cfg.api_keys.api_key,
            api_secret=exchange_cfg.api_keys.api_secret,
            window=self.settings.universe.lookback_candles,
            update_callback=self._realtime_callback,
            median_volume_seed=self.median_volume_cache,
        )
        self.symbol_windows = streamer.symbol_windows
        async with streamer:
            await streamer.run()

    async def stop(self) -> None:
        if self.client and hasattr(self.client, "close_connection"):
            self.client.close_connection()  # type: ignore[attr-defined]

    # --------------------------------------------------------------------- #
    # Metrics
    # --------------------------------------------------------------------- #

    def _compute_metrics(self) -> Dict[str, float]:
        if not self.equity_curve:
            return {
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "win_rate": 0.0,
                "turnover": 0.0,
            }
        equity_series = pd.Series(
            [value for _, value in self.equity_curve],
            index=[ts for ts, _ in self.equity_curve],
        )
        returns = equity_series.pct_change().dropna()
        sharpe = np.sqrt(365 * 24 * 60) * returns.mean() / (returns.std() + 1e-8)
        drawdown_series = equity_series / equity_series.cummax() - 1
        max_drawdown = float(drawdown_series.min())
        wins = [trade["pnl"] for trade in self.trade_log if trade["pnl"] > 0]
        win_rate = len(wins) / len(self.trade_log) if self.trade_log else 0.0
        turnover = sum(
            abs(trade["qty"] * trade["price"]) for trade in self.trade_log
        ) / (self.settings.account_size_usd + 1e-8)
        return {
            "sharpe": float(sharpe),
            "max_drawdown": max_drawdown,
            "win_rate": float(win_rate),
            "turnover": float(turnover),
        }
