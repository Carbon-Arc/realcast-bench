"""Moirai 2.0 (Salesforce), small, through the uni2ts package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each series is forecast on its own. The model scales every series by itself, and series are batched only
with others of the same length, so nothing is padded and a forecast never depends on what else is in
the call. Gaps inside a context are filled by the package's own causal-mean imputation (the one the model
was pretrained with); gaps at the start are dropped, since there is nothing earlier to carry forward.

The model returns its own fixed quantile levels (`Moirai2Module.quantile_levels`, 0.1 to 0.9). When the
harness asks for other levels they are linearly interpolated between the model's, and held flat beyond
its lowest and highest.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MAX_CONTEXT = 1024     # the model reads at most this many past steps
BATCH = 128            # series per forward call


class Moirai2(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("Moirai 2.0 needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from uni2ts.model.moirai2 import Moirai2Module  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self._module = Moirai2Module.from_pretrained(weights_dir).to(device).eval()
        self._native = np.asarray([float(q) for q in self._module.quantile_levels])

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        import torch
        from uni2ts.model.moirai2 import Moirai2Forecast

        levels = np.asarray([float(q) for q in quantile_levels])
        if not len(contexts):
            return np.zeros((0, horizon, len(levels)))
        series = []
        for c in contexts:
            c = np.asarray(c, dtype=np.float32).reshape(-1)
            seen = np.flatnonzero(np.isfinite(c))
            series.append(c[seen[0]:][-MAX_CONTEXT:] if seen.size else c[:0])
        out: list = [None] * len(series)
        # Series are batched only with others of the same length. The model can pad a short context, but
        # a padded forecast is not the same as an unpadded one (it moved a forecast by 2% of the series'
        # own spread in a test), and a forecast must not depend on which series share its batch.
        by_length: dict[int, list[int]] = {}
        for i, s in enumerate(series):
            if s.size:
                by_length.setdefault(len(s), []).append(i)
        batches = [idx[k:k + BATCH] for idx in by_length.values() for k in range(0, len(idx), BATCH)]
        for idx in batches:
            width = len(series[idx[0]])
            model = Moirai2Forecast(
                module=self._module, prediction_length=horizon, context_length=width,
                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
            ).to(self._device)
            with torch.no_grad():
                preds = model.predict(past_target=[series[i] for i in idx])     # (n, n_quantiles, horizon)
            preds = np.asarray(preds, dtype=float).reshape(len(idx), len(self._native), horizon)
            for i, p in zip(idx, preds):
                out[i] = p.T                                                    # (horizon, n_quantiles)
        rows = []
        for s, q in zip(series, out):
            seen = s[np.isfinite(s)]
            # With no observation the model has nothing to scale by, so that case is decided by the
            # context, not by the output: forecast zero. A non-finite output for a series that has data
            # holds the last value seen.
            if q is None or not np.isfinite(q).all():
                q = np.full((horizon, len(self._native)), float(seen[-1]) if seen.size else 0.0)
            rows.append(np.stack([np.interp(levels, self._native, row) for row in q]))
        return self._sort_quantiles(self._stack(rows))

    def teardown(self) -> None:
        self._module = None
