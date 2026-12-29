"""TimeH2O-v1 (H2O.ai) through the h2ofm package, target-only.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each series is forecast on its own, from its own history. The whole call goes to the library's
`forecast_many` at once; batching inside it, and the context limit, are the library's. Contexts are passed
whole as float32, and gaps stay NaN for the library's own missing-value handling.

Everything else is the package's own default: flip-equivariant blending (sign-flip averaging) and patch-size
ensembling are on; no clipping and no integer snapping is asked for.

The model has nine native quantile levels, 0.1 to 0.9. The levels the harness asks for are handed to the
library, which returns them in the order requested, so nothing is re-gridded here.

h2ofm accepts `cpu`, `cuda` or `cuda:N` as a device; anything else (an Apple GPU, say) runs on CPU.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster


class TimeH2O(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        if weights_dir is None:
            raise ValueError("TimeH2O-v1 needs weights_dir: pass --weights DIR to the local check")
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from h2ofm import TimeH2O as _TimeH2O  # imported here so a missing dependency names itself in setup

        if device in (None, "auto"):
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" or device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError(f"requested device {device!r} but no CUDA device is available")
        else:
            device = "cpu"
        self._tm = _TimeH2O.from_pretrained(weights_dir, device=device)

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
        fcs = self._tm.forecast_many(
            ctxs,
            horizon,
            future_covariates=None,  # target-only: the library's known-future slot is left empty
            quantile_levels=[float(q) for q in quantile_levels],
        )
        q = np.stack([np.asarray(f.quantiles, dtype=np.float64) for f in fcs])  # (B, H, Q), requested order
        return self._sort_quantiles(q)

    def teardown(self) -> None:
        self._tm = None
