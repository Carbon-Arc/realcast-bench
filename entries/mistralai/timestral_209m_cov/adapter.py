"""Timestral-209M (Mistral AI) through the timestral package, with covariates.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Covariates go in through the model's own slots. `past_covariates` takes the past-only columns over the
context, as [series, columns, time]. `known_covariates` takes each known-future column's history
followed by its values over the horizon, as [series, columns, time + horizon]. A known-future column goes
into that slot only; it is not repeated among the past-only ones. Covariates are conditioned on, never
forecast. A call that carries no covariate of a kind leaves that slot empty.

All the series of a call go to the model in one `forecast` call, aligned on the forecast origin: a
shorter history is padded with NaN on the left, target and covariates alike, and a missing value is NaN
too. Timestral masks both itself, so nothing is filled here. Each series, with its covariates, is its own
group inside the model, so a forecast does not read the other series of the batch. No context limit is
set here: the package keeps the most recent 32,768 steps.

Everything else is the package's own default for `forecast`: symmetric averaging (the context and its
negation are both forecast, the covariates negated with it, and the two are averaged) and non-negative
clipping (a series whose observed context is never negative is clamped at zero).

The model returns its own 21 quantile levels (0.01, 0.05, 0.1, ..., 0.9, 0.95, 0.99). When the harness
asks for other levels they are linearly interpolated between the model's, and held flat beyond its
lowest and highest.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster


def _interp_quantiles(
    values: np.ndarray, native_levels: Sequence[float], target_levels: Sequence[float]
) -> np.ndarray:
    """Re-grid the model's quantile levels onto the ones asked for.

    `values` is (..., n_native) with the last axis ordered by `native_levels`. Linear interpolation
    between adjacent quantiles; a request outside the model's range takes the nearest level it has
    rather than a tail the model never produced.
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
    """A 1-D float32 copy, checked to match the context length."""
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


def _left_pad(rows: Sequence[np.ndarray], width: int, fill: float = np.nan) -> np.ndarray:
    """Right-align 1-D (or (C, T)) arrays into one (B, [C,] width) array; the left of a shorter one is `fill`."""
    first = np.asarray(rows[0])
    shape = (len(rows),) + first.shape[:-1] + (width,)
    out = np.full(shape, fill, dtype=np.float32)
    for i, r in enumerate(rows):
        r = np.asarray(r, dtype=np.float32)
        out[i, ..., width - r.shape[-1]:] = r
    return out


class Timestral209M(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("Timestral-209M needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from timestral import TimestralForecaster  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            if torch.cuda.is_available():
                device = "cuda:0"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        # The folder holds config.json and model.safetensors; the package reads those two files.
        self._fc = TimestralForecaster.from_pretrained(weights_dir, device=device)

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        if not len(contexts):
            return np.zeros((0, horizon, len(quantile_levels)))
        ctxs = [np.asarray(c, dtype=np.float32) for c in contexts]
        width = max(len(c) for c in ctxs)
        context = _left_pad(ctxs, width)  # (B, T), NaN = missing or padding
        past = known = None
        if past_covariates is not None and any(len(c) for c in past_covariates):
            past = _left_pad(  # (B, C, T)
                [np.stack([_aligned(c, len(t)) for c in covs], axis=0) for t, covs in zip(ctxs, past_covariates)],
                width,
            )
        if future_covariates is not None and any(len(p) for p in future_covariates):
            known = _left_pad(  # (B, F, T + horizon)
                [_future_rows(pairs, len(t), horizon) for t, pairs in zip(ctxs, future_covariates)],
                width + horizon,
            )
        fc = self._fc.forecast(
            context,
            prediction_length=horizon,
            past_covariates=past,
            known_covariates=known,
        )
        q = fc.quantiles.float().cpu().numpy()[:, 0]  # (B, V=1, H, Q) -> (B, H, Q)
        native = [float(x) for x in fc.quantile_levels]
        return self._sort_quantiles(_interp_quantiles(q, native, quantile_levels))

    def teardown(self) -> None:
        self._fc = None
