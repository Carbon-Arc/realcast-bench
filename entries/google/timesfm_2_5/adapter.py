"""TimesFM-2.5 200M (Google) through the timesfm package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Every series goes to the package's `forecast` on the target alone, cut to its last 8,192 points. Gaps stay
NaN: the package drops a leading gap and fills the others by linear interpolation itself.

The model is compiled with input normalisation and the continuous quantile head on, a maximum context of
8,192 and a maximum horizon of 256. Everything else is the package's own default, which includes its
sign-flip averaging (each forecast is averaged with the negated forecast of the negated series) and
keeping the output at zero or above when the context has no negative value. The batch size is set to
64 because the package default is one series per forward call; batching does not change a forecast.

The package places the model itself, on the first GPU when there is one and on the CPU otherwise; it has
no device option, so `device` is not passed on.

The model returns the mean and nine quantiles, 0.1 to 0.9. The mean is dropped. When the harness asks
for exactly those nine levels they are passed through; any other levels are linearly interpolated between
them, and held flat beyond 0.1 and 0.9.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MODEL_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # the nine quantiles the model produces
MAX_CONTEXT = 8192     # past steps handed to the model; its own limit is 16,384 including the horizon
MAX_HORIZON = 256      # the longest horizon the compiled model will forecast
BATCH = 64             # series per forward call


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


class TimesFM25(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("TimesFM-2.5 needs weights_dir: pass --weights DIR to the local check")
        os.environ["HF_HUB_OFFLINE"] = "1"
        import timesfm  # imported here so a missing dependency names itself in setup

        self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(weights_dir)
        self._model.compile(
            timesfm.ForecastConfig(
                max_context=MAX_CONTEXT,
                max_horizon=MAX_HORIZON,
                per_core_batch_size=BATCH,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
            )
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
        inputs = [np.asarray(c, dtype=np.float32)[-MAX_CONTEXT:] for c in contexts]
        _point, quantiles = self._model.forecast(horizon=horizon, inputs=inputs)
        q = np.asarray(quantiles, dtype=float)  # (n, >= horizon, 10): mean, then 0.1..0.9
        q = q[:, :horizon, :]
        if q.shape[-1] == 10:
            q = q[..., 1:]
        return self._sort_quantiles(_interp_quantiles(q, MODEL_LEVELS, quantile_levels))

    def teardown(self) -> None:
        self._model = None
