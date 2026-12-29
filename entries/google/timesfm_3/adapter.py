"""TimesFM-3.0 (Google) through the timesfm package's benchmark evaluator, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Every series goes to `TimesFM3Evaluator.predict_batch` as a one-dimensional context, with its whole
history: the adapter does not shorten it, and the model reads up to its own limit. Each series is its own
query, so a forecast is made from that series alone. Gaps stay NaN: the package drops a leading gap and
fills the others by linear interpolation itself.

Symmetric averaging is on: each forecast is averaged with the (negated) forecast of the negated series.
That is the evaluator's own benchmark setting, and it is passed explicitly here. The evaluator's other
defaults are left as they are (no padding, no extra normalisation, quantiles sorted, and output held at
zero or above when the context itself has no negative value).

The model returns nine quantiles, 0.1 to 0.9. When the harness asks for exactly those they are passed
through; any other levels are linearly interpolated between them, and held flat beyond 0.1 and 0.9.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MODEL_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # the nine quantiles the model produces
BATCH = 32             # the evaluator's per_core_batch_size (queries per forward call)


def _interp_quantiles(
    values: np.ndarray, native_levels: Sequence[float], target_levels: Sequence[float]
) -> np.ndarray:
    """Re-grid a model's native quantile levels onto the ones asked for.

    `values` is (..., n_native) with the last axis ordered by `native_levels`. Linear interpolation
    between adjacent quantiles; requests outside the native range take the nearest available level
    rather than extrapolating a tail the model never produced.
    """
    native = np.asarray(native_levels, dtype=float)
    target = np.asarray(target_levels, dtype=float)
    if native.shape == target.shape and np.allclose(native, target):
        return values

    order = np.argsort(native)
    native = native[order]
    values = np.take(values, order, axis=-1)

    flat = np.asarray(values, dtype=float).reshape(-1, values.shape[-1])
    out = np.empty((flat.shape[0], len(target)), dtype=float)
    for i in range(flat.shape[0]):      # np.interp takes a 1-D table, so row by row
        out[i] = np.interp(target, native, flat[i])
    return out.reshape(*values.shape[:-1], len(target))


class TimesFM3(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("TimesFM-3.0 needs weights_dir: pass --weights DIR to the local check")
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from timesfm3 import ModelConfig, TimesFM3Evaluator  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            if torch.cuda.is_available():
                device = "cuda:0"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._fc = TimesFM3Evaluator(
            ModelConfig(checkpoint_path=weights_dir, per_core_batch_size=BATCH, device=device)
        )

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        ctxs = [np.asarray(c, dtype=np.float32) for c in contexts]
        outputs = list(
            self._fc.predict_batch(
                ctxs,
                horizon=horizon,
                past_only_covariates=None,       # target-only: nothing goes into the model's covariate slots
                past_future_covariates=None,
                return_quantiles=True,
                use_symmetric_averaging=True,
            )
        )
        out = [
            _interp_quantiles(np.asarray(o.quantiles, dtype=float), MODEL_LEVELS, quantile_levels)
            for o in outputs
        ]
        return self._sort_quantiles(self._stack(out))

    def teardown(self) -> None:
        self._fc = None
