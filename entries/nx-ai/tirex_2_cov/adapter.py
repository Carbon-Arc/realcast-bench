"""TiRex-2 (NXAI) through the tirex-2 package, with covariates.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline. The package reads
`config.json` and `model.safetensors` from that directory.

Covariates go in through the model's own slots on `TimeseriesType`: `past_covariates` is the past-only
columns stacked as [C, T], and `future_covariates` is each known-future column's history followed by its
values over the horizon, stacked as [F, T + horizon]. Covariates are conditioned on, never forecast. A
series with no column of a kind gets None in that slot.

Each series goes in as its own `TimeseriesType` with one target variate, 32 series per batch (the package
halves a batch that runs out of memory and retries it). The whole history is handed over: the package
itself keeps the trailing 2,048 points the checkpoint reads. Gaps stay NaN, in the target and in the
covariates; TiRex-2 builds its own missing-value mask from them.

Everything else is the package's own default for `forecast`. Sign-flip averaging and differencing are
whatever the checkpoint's `config.json` sets (at the pinned commit: differencing on, sign-flip averaging
off). Compilation of the recurrent layers is left off.

The model returns its own fixed quantile levels (nine of them, 0.1 to 0.9). When the harness asks for
exactly those they are passed through; any other levels are linearly interpolated between the model's, and
held flat beyond its lowest and highest.

Not exercised against the real package and weights yet: see the pull request.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

BATCH = 32             # series per forward call


def _interp_quantiles(
    values: np.ndarray, native_levels: Sequence[float], target_levels: Sequence[float]
) -> np.ndarray:
    """Re-grid the model's quantile levels onto the ones asked for.

    `values` is (..., n_native) with the last axis ordered by `native_levels`. Linear interpolation
    between adjacent quantiles; a level outside the model's range takes the nearest one it has.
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
    # np.interp takes a 1-D table, so interpolate row by row.
    for i in range(flat.shape[0]):
        out[i] = np.interp(target, native, flat[i])
    return out.reshape(*values.shape[:-1], len(target))


def _aligned(arr: np.ndarray, length: int, what: str = "covariate") -> np.ndarray:
    """A 1-D float32 copy, checked to match the target context's length."""
    out = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(out) != length:
        raise ValueError(f"{what} length {len(out)} != target context {length}")
    return out


def _future_rows(pairs: Sequence[tuple[np.ndarray, np.ndarray]], length: int, horizon: int) -> np.ndarray:
    """(F, length + horizon): each known-future covariate's history then its horizon values."""
    rows = []
    for past, fut in pairs:
        p = _aligned(past, length, "future covariate history")
        f = np.asarray(fut, dtype=np.float32).reshape(-1)
        if len(f) != horizon:
            raise ValueError(f"future covariate horizon {len(f)} != {horizon}")
        rows.append(np.concatenate([p, f]))
    return np.stack(rows, axis=0)


class TiRex2(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("TiRex-2 needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from tirex2 import TimeseriesType, load_model  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        # load_model accepts only cpu | cuda | mps (not cuda:N).
        load_dev = "cuda" if device.startswith("cuda") else device
        self._torch = torch
        self._series = TimeseriesType
        self._model = load_model(weights_dir, device=load_dev, compile=False)
        self._native = self._model._quantile_levels()

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        torch = self._torch
        ts_list = []
        for i, c in enumerate(contexts):
            t = np.asarray(c, dtype=np.float32)
            past_cov = fut_cov = None
            if past_covariates is not None and len(past_covariates[i]):
                past_cov = torch.from_numpy(
                    np.stack([_aligned(col, len(t)) for col in past_covariates[i]], axis=0)
                )
            if future_covariates is not None and len(future_covariates[i]):
                fut_cov = torch.from_numpy(_future_rows(future_covariates[i], len(t), horizon))
            ts_list.append(
                self._series(
                    target=torch.from_numpy(t).unsqueeze(0),
                    past_covariates=past_cov,
                    future_covariates=fut_cov,
                )
            )
        forecasts = self._model.forecast(
            ts_list,
            prediction_length=horizon,
            output_type="numpy",
            batch_size=BATCH,
        )
        out = []
        for f in forecasts:
            arr = np.asarray(f, dtype=float)
            # (1 target variate, n_quantiles, horizon) -> (horizon, n_quantiles)
            out.append(_interp_quantiles(arr[0].transpose(1, 0), self._native, quantile_levels))
        return self._sort_quantiles(self._stack(out))

    def teardown(self) -> None:
        self._model = None
