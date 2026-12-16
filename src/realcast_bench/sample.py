"""A small, deterministic, SYNTHETIC weekly panel so adapters can run locally.

It is not Carbon Arc data and says nothing about model accuracy. It has trend, an
annual cycle, noise, a few gaps, and the known-future calendar covariate
`cov_cal_week_index`, which is enough to exercise every adapter code path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DATASET_ID = "sample_weekly"
SEED = 20261117


def make_sample(n_entities: int = 12, n_weeks: int = 156) -> pd.DataFrame:
    """Long-format panel: dataset_id, entity_id, ts, value, cov_cal_week_index."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)
    rows = []
    for e in range(n_entities):
        scale = 1000.0 * 10 ** rng.uniform(0, 2)
        trend = np.exp(np.cumsum(rng.normal(0.002, 0.01, n_weeks)))
        season = 1 + rng.uniform(0.05, 0.25) * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 6.28))
        value = scale * trend * season * rng.normal(1.0, 0.04, n_weeks)
        value[rng.random(n_weeks) < 0.02] = np.nan  # a few gaps
        rows.append(pd.DataFrame({
            "dataset_id": DATASET_ID, "entity_id": f"ent_{e:03d}", "ts": dates,
            "value": value, "cov_cal_week_index": t,
        }))
    return pd.concat(rows, ignore_index=True)
