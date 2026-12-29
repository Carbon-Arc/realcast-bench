"""Seasonal naive, as a submitted entry: the reference baseline for the intake-to-score path.

It needs no weights. The point forecast for step h is the value one season earlier at the same
position, and the quantiles are that value plus a normal spread estimated from the context's own
seasonal differences (x[t] - x[t - period]), widening with the number of seasons ahead.
"""
from __future__ import annotations

from math import ceil
from statistics import NormalDist
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

PERIOD = {"daily": 7, "weekly": 52, "monthly": 12}


class SeasonalNaive(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def configure(self, grain: str) -> None:
        self._period = PERIOD.get(grain, 1)

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        period = getattr(self, "_period", 1)
        z = np.array([NormalDist().inv_cdf(float(q)) for q in quantile_levels])
        out = []
        for ctx in contexts:
            x = np.asarray(ctx, dtype=float)
            finite = x[np.isfinite(x)]
            fallback = float(finite[-1]) if finite.size else 0.0
            p = period if len(x) >= period else 1
            point = np.empty(horizon)
            for h in range(horizon):
                # the observation one season before step h, walking back whole seasons until it
                # lands inside the context; never past its end
                idx = len(x) - p + (h % p)
                v = x[idx] if 0 <= idx < len(x) else np.nan
                point[h] = v if np.isfinite(v) else fallback
            lagged = x[p:] - x[:-p] if len(x) > p else np.array([])
            lagged = lagged[np.isfinite(lagged)]
            sd = float(np.std(lagged, ddof=1)) if lagged.size > 1 else 0.0
            seasons_ahead = np.array([ceil((h + 1) / p) for h in range(horizon)], dtype=float)
            spread = sd * np.sqrt(seasons_ahead)
            out.append(point[:, None] + spread[:, None] * z[None, :])
        return self._sort_quantiles(self._stack(out))
