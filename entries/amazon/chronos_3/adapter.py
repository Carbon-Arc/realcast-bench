"""Chronos-3 large (Amazon) through the chronos-forecasting package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each series is forecast on its own: cross-series learning is left off, so a forecast never depends on
what else is in the batch. Gaps stay NaN, which Chronos-3 masks. Text steering is not used, so the
text-embedding model named in the config is never loaded.

Everything else is the package's own default for `predict`: context upsampling, symmetric averaging, and
the output post-processing (non-negative clipping and integer snapping, which only apply when the
context itself is non-negative or integer-valued).

The model returns its own fixed quantile levels (`pipeline.quantiles`, 103 of them). When the harness asks
for other levels they are linearly interpolated between the model's, and held flat beyond its lowest and
highest.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

BATCH = 64             # series per forward call


class Chronos3(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("Chronos-3 needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from chronos import Chronos3Pipeline  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._pipe = Chronos3Pipeline.from_pretrained(weights_dir, device_map=device)
        self._native = np.asarray([float(q) for q in self._pipe.quantiles])
        self._max_context = int(self._pipe.model_context_length)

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
        series = [np.asarray(c, dtype=np.float32).reshape(-1)[-self._max_context:] for c in contexts]
        # An empty context still gets a forecast slot (one NaN step) so the batch keeps its shape; its
        # row is replaced below.
        inputs = [s if s.size else np.full(1, np.nan, dtype=np.float32) for s in series]
        preds = self._pipe.predict(
            inputs,
            prediction_length=horizon,
            batch_size=BATCH,
            cross_learning=False,
            limit_prediction_length=False,
        )
        out = []
        for s, p in zip(series, preds):
            arr = p.detach().float().cpu().numpy() if hasattr(p, "detach") else np.asarray(p, dtype=float)
            q = np.asarray(arr, dtype=float)[0].T            # (1, n_quantiles, horizon) -> (horizon, n_quantiles)
            seen = s[np.isfinite(s)]
            # With no observation the model has nothing to scale by, so that case is decided by the
            # context, not by the output: forecast zero. A non-finite output for a series that has data
            # holds the last value seen.
            if not seen.size or not np.isfinite(q).all():
                q = np.full_like(q, float(seen[-1]) if seen.size else 0.0)
            out.append(np.stack([np.interp(levels, self._native, row) for row in q]))
        return self._sort_quantiles(self._stack(out))

    def teardown(self) -> None:
        self._pipe = None
