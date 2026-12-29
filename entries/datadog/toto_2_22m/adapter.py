"""Toto-2.0-22M (Datadog) through the toto-2 package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each call goes to the model as one batch. Every series is its own row holding a single variate, so a
forecast never attends to another series. Contexts are passed whole (nothing is truncated here),
right-aligned and padded on the left to the longest context in the call, rounded up to a multiple of the
model's 32-step patch.

Padding and gaps (NaN) are marked unobserved in the model's own mask. Toto 2.0 needs a finite number in a
masked cell, so those cells hold a forward-filled placeholder (a leading gap takes the first observed
value; a series with no observation at all holds zeros). The mask, not the placeholder, tells the model
the cell is missing.

The forecast is one pass of the quantile head (`decode_block_size=None`), not block decoding and not
sampling. The package's two optional robustness settings (`scaler_fallback_min_obs`,
`quantile_real_cap_k`) are not passed, so they stay off. On a CUDA device the model runs in bfloat16;
elsewhere in float32.

The model returns nine quantiles, 0.1 to 0.9. When the harness asks for exactly those they are passed
through; any other levels are linearly interpolated between them, and held flat beyond 0.1 and 0.9.

Covariates are not used: the arguments are accepted and ignored.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MODEL_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # the nine quantiles the model produces
PATCH = 32                                                     # the batch width is a multiple of this


def _interp_quantiles(
    values: np.ndarray, native_levels: Sequence[float], target_levels: Sequence[float]
) -> np.ndarray:
    """Re-grid the model's quantile levels onto the ones asked for.

    `values` is (..., n_native) with the last axis ordered by `native_levels`. Linear interpolation
    between adjacent quantiles; a level outside the model's range takes the nearest one it has, not an
    extrapolated tail.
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


def _left_pad(rows: Sequence[np.ndarray], width: int, fill: float = np.nan) -> np.ndarray:
    """Right-align 1-D arrays into one (B, width) array; the left padding is `fill`."""
    first = np.asarray(rows[0])
    shape = (len(rows),) + first.shape[:-1] + (width,)
    out = np.full(shape, fill, dtype=np.float32)
    for i, r in enumerate(rows):
        r = np.asarray(r, dtype=np.float32)
        out[i, ..., width - r.shape[-1]:] = r
    return out


def _ffill(values: np.ndarray) -> np.ndarray:
    """Forward-fill NaN along the last axis; a leading gap takes the first observed value.

    Only to give the model finite placeholder values next to its observed-mask: the mask, not the
    filled value, tells it the cell was missing.
    """
    v = np.array(values, dtype=np.float32, copy=True)
    flat = v.reshape(-1, v.shape[-1])
    for row in flat:
        obs = np.isfinite(row)
        if not obs.any():
            row[:] = 0.0
            continue
        idx = np.where(obs, np.arange(len(row)), 0)
        np.maximum.accumulate(idx, out=idx)
        first = int(np.argmax(obs))
        filled = row[idx]
        filled[:first] = row[first]
        row[:] = filled
    return v


class Toto2(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("Toto-2.0-22M needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from toto2 import Toto2Model  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            if torch.cuda.is_available():
                device = "cuda:0"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = device
        model = Toto2Model.from_pretrained(weights_dir, local_files_only=True)
        model.to(device)
        if device == "cuda" or device.startswith("cuda:"):
            model = model.to(torch.bfloat16)
        model.eval()
        self._model = model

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

        ctxs = [np.asarray(c, dtype=np.float32) for c in contexts]
        width = max(len(c) for c in ctxs)
        width = ((width + PATCH - 1) // PATCH) * PATCH
        raw = _left_pad(ctxs, width)[:, None, :]  # (B, 1, W), NaN for padding and gaps
        mask = np.isfinite(raw)  # False for left padding and for gaps
        series = _ffill(raw)  # finite placeholders; the mask says they are not observed

        device = self._device
        dtype = next(self._model.parameters()).dtype
        b, n_var = raw.shape[:2]
        batch = {
            "target": torch.as_tensor(series, device=device, dtype=dtype),
            "target_mask": torch.as_tensor(mask, device=device),
            "series_ids": torch.zeros(b, n_var, dtype=torch.long, device=device),
        }
        with torch.no_grad():
            q = self._model.forecast(
                batch,
                horizon=horizon,
                decode_block_size=None,
                has_missing_values=not bool(mask.all()),
            )
        # (9, B, 1, H) -> the one variate -> (B, H, 9)
        arr = q.float().cpu().numpy()[:, :, 0, :].transpose(1, 2, 0)
        return self._sort_quantiles(_interp_quantiles(arr, MODEL_LEVELS, quantile_levels))

    def teardown(self) -> None:
        self._model = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
