"""t0-gamma (The Forecasting Company) through the tfc-t0 package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each history is cut to its most recent 8,192 points, the model's context limit. All the series of one call
go to the model together as one right-aligned array with a mask: a cell that only widens a shorter series
is marked as padding and a gap (NaN) as missing, so t0 handles both itself. Masked cells hold 0 as a
placeholder; the mask, not the value, tells the model they are absent.

Symmetric averaging is on: the library also forecasts the negated series and averages the mirrored result
with the direct forecast (it skips a series whose observed history has a minimum of exactly zero). The
library's other optional adjustments (trimming a leading gap, clipping at zero, snapping to integers) are
not passed, so they stay off.

The requested quantile levels are passed to the library, which returns them directly. The checkpoint itself
has 21 quantiles (0.01, then 0.05 to 0.95 in steps of 0.05, then 0.99); any mapping from those to the
levels asked for happens inside the library. Nothing is converted here; each forecast's quantiles are only
sorted so they cannot cross.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster

MAX_CONTEXT = 8192     # the model's context limit; a longer history keeps its most recent points


def _left_pad(rows: Sequence[np.ndarray], width: int, fill: float = np.nan) -> np.ndarray:
    """Right-align 1-D arrays into one (B, width) array."""
    first = np.asarray(rows[0])
    shape = (len(rows),) + first.shape[:-1] + (width,)
    out = np.full(shape, fill, dtype=np.float32)
    for i, r in enumerate(rows):
        r = np.asarray(r, dtype=np.float32)
        out[i, ..., width - r.shape[-1]:] = r
    return out


class T0Gamma(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("t0-gamma needs weights_dir: pass --weights DIR to the local check")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from t0 import T0Forecaster  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            if torch.cuda.is_available():
                device = "cuda:0"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = device
        self._model = T0Forecaster.from_pretrained(weights_dir)
        self._model.eval()
        self._model.to(self._device)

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
        from t0.types import MaskType

        ctxs = [np.asarray(c, dtype=np.float32)[-MAX_CONTEXT:] for c in contexts]
        width = max(len(c) for c in ctxs)
        values = _left_pad(ctxs, width)  # (B, T), NaN for padding and gaps
        mask = np.full(values.shape, int(MaskType.VALID), dtype=np.int64)
        for i, c in enumerate(ctxs):
            mask[i, : width - len(c)] = int(MaskType.PAD)
        mask[(mask == int(MaskType.VALID)) & ~np.isfinite(values)] = int(MaskType.MISSING)
        values = np.where(mask == int(MaskType.VALID), values, 0.0).astype(np.float32)

        with torch.no_grad():
            out = self._model.predict(
                torch.as_tensor(values, device=self._device),
                horizon=horizon,
                quantile_levels=list(quantile_levels),
                mask=torch.as_tensor(mask, device=self._device),
                symmetric_averaging=True,
            )
        q = out.quantiles
        q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        return self._sort_quantiles(np.asarray(q, dtype=float))  # (B, H, Q)

    def teardown(self) -> None:
        self._model = None
