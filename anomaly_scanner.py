"""
Opportunity scanning logic that ranks symbols by modified Z-score of returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

MAD_SCALE = 0.6745


@dataclass(frozen=True)
class Opportunity:
    """Represents a trading opportunity identified by the anomaly scanner."""

    symbol: str
    modified_z: float
    latest_return: float
    volume: float


def compute_modified_z_score(values: pd.Series) -> float:
    """
    Compute the modified Z-score for the most recent value in a series.

    Args:
        values: Series of numerical values (e.g., rolling returns).

    Returns:
        float: Modified Z-score. Returns 0.0 if MAD is zero.
    """
    if values.empty:
        return 0.0

    median = values.median()
    mad = (values - median).abs().median()
    if mad == 0:
        return 0.0

    latest = values.iloc[-1]
    score = MAD_SCALE * (latest - median) / mad
    if np.isnan(score) or np.isinf(score):
        return 0.0
    return float(score)


class OpportunityScanner:
    """
    Scans a universe of symbols and selects the most anomalous return profile.
    """

    def __init__(
        self,
        z_threshold: float = 3.0,
        volume_multiplier: float = 1.0,
    ) -> None:
        """
        Args:
            z_threshold: Minimum absolute modified Z-score to qualify.
            volume_multiplier: Required ratio of current volume to rolling median.
        """
        self.z_threshold = z_threshold
        self.volume_multiplier = volume_multiplier

    def scan(
        self,
        symbol_returns: Dict[str, pd.Series],
        current_volumes: Dict[str, float],
        median_volumes: Dict[str, float],
    ) -> Optional[Opportunity]:
        """
        Evaluate all symbols and select the highest ranking opportunity.

        Args:
            symbol_returns: Mapping of symbol to rolling return series.
            current_volumes: Latest 1-minute quote volumes per symbol.
            median_volumes: Rolling 7-day (1m) median volumes per symbol.

        Returns:
            Opportunity if a qualifying symbol is found; otherwise None.
        """
        ranked: list[Opportunity] = []
        for symbol, returns in symbol_returns.items():
            if returns.empty or len(returns) < 20:
                continue

            vol = current_volumes.get(symbol, 0.0)
            median_vol = median_volumes.get(symbol, np.inf)
            if median_vol == 0:
                median_vol = np.inf

            if vol < self.volume_multiplier * median_vol:
                continue

            score = compute_modified_z_score(returns)
            if abs(score) < self.z_threshold:
                continue

            ranked.append(
                Opportunity(
                    symbol=symbol,
                    modified_z=score,
                    latest_return=float(returns.iloc[-1]),
                    volume=vol,
                )
            )

        if not ranked:
            return None

        ranked.sort(key=lambda opp: abs(opp.modified_z), reverse=True)
        return ranked[0]

