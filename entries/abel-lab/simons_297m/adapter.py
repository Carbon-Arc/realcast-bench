"""Simons-297M (Abel AI Lab) through the simons-forecasting package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

The model returns nine quantiles, 0.1 to 0.9. When the harness asks for exactly those they are passed through;
any other levels are linearly interpolated between them (and held flat beyond 0.1 and 0.9).

Not exercised against the real package and weights yet: see the pull request.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MODEL_LEVELS = np.arange(1, 10) / 10     # the nine quantiles the model produces: 0.1 ... 0.9
MAX_CONTEXT = 32768                       # the model reads at most this many past steps
BATCH = 256                               # series per forward call; ragged contexts are padded per batch


def _resample(q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(n, h, 9) at MODEL_LEVELS -> (n, h, len(levels)) at `levels` by linear interpolation."""
    if levels.shape == MODEL_LEVELS.shape and np.allclose(levels, MODEL_LEVELS):
        return q
    hi = np.clip(np.searchsorted(MODEL_LEVELS, levels), 1, len(MODEL_LEVELS) - 1)
    lo = hi - 1
    w = np.clip((levels - MODEL_LEVELS[lo]) / (MODEL_LEVELS[hi] - MODEL_LEVELS[lo]), 0.0, 1.0)
    return q[..., lo] * (1.0 - w) + q[..., hi] * w


class Simons297M(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("Simons-297M needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from simons import Simons  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._model = Simons.from_pretrained(weights_dir, device=device)

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        levels = np.asarray([float(q) for q in quantile_levels])
        if not len(contexts):
            return np.zeros((0, horizon, len(levels)))
        out = []
        for start in range(0, len(contexts), BATCH):
            chunk = [np.asarray(c, dtype=float)[-MAX_CONTEXT:] for c in contexts[start:start + BATCH]]
            width = max(max((len(c) for c in chunk), default=0), 1)
            # [batch, time], right-aligned: a shorter history is padded with NaN on the left, and NaN
            # marks a missing observation, so the padding is read as "no data yet", never as zeros.
            batch = np.full((len(chunk), width), np.nan, dtype=np.float32)
            for i, c in enumerate(chunk):
                if len(c):
                    batch[i, width - len(c):] = c
            q = self._model.forecast(self._torch.as_tensor(batch), horizon=horizon)
            q = np.asarray(q.detach().float().cpu().numpy(), dtype=float).reshape(len(chunk), horizon, len(MODEL_LEVELS))
            for i, c in enumerate(chunk):
                if not np.isfinite(q[i]).all():          # an empty or all-NaN context: hold the last value seen
                    seen = c[np.isfinite(c)]
                    q[i] = float(seen[-1]) if seen.size else 0.0
            out.append(_resample(q, levels))
        return self._sort_quantiles(self._stack(list(np.concatenate(out, axis=0))))

    def teardown(self) -> None:
        self._model = None
