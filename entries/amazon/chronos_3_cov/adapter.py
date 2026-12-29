"""Chronos-3 large (Amazon) through the chronos-forecasting package, with covariates.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Covariates go in through the model's own slot: each series is a dict with `target`, `past_covariates`
(the past-only columns, plus the history of every known-future column) and `future_covariates` (the
known-future values over the horizon). Covariates are conditioned on, never forecast. They are cut to the
same trailing window as the target, so every array lines up.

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


def _window(col, length: int, max_context: int, what: str) -> np.ndarray:
    """A covariate column as float32, checked against the full context, then cut to the target's window."""
    out = np.asarray(col, dtype=np.float32).reshape(-1)
    if len(out) != length:
        raise ValueError(f"{what} length {len(out)} != target context {length}")
    return out[-max_context:]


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
        inputs = []
        for i, (c, s) in enumerate(zip(contexts, series)):
            past: dict[str, np.ndarray] = {}
            fut: dict[str, np.ndarray] = {}
            n = len(np.asarray(c).reshape(-1))
            if past_covariates is not None:
                for k, col in enumerate(past_covariates[i]):
                    past[f"past_{k}"] = _window(col, n, self._max_context, "past covariate")
            if future_covariates is not None:
                for k, (hist, ahead) in enumerate(future_covariates[i]):
                    past[f"future_{k}"] = _window(hist, n, self._max_context, "future covariate history")
                    ahead = np.asarray(ahead, dtype=np.float32).reshape(-1)
                    if len(ahead) != horizon:
                        raise ValueError(f"future covariate has {len(ahead)} values, expected {horizon}")
                    fut[f"future_{k}"] = ahead
            if not s.size:
                # An empty context still gets a forecast slot (one NaN step) so the batch keeps its
                # shape; its row is replaced below. Its covariates are blank placeholders of the same
                # names, because a batch that mixes plain arrays with covariate dicts is refused.
                past = {k: np.full(1, np.nan, dtype=np.float32) for k in past}
                fut = {k: np.zeros(horizon, dtype=np.float32) for k in fut}
                s = np.full(1, np.nan, dtype=np.float32)
            inputs.append((s, past, fut))
        if any(p for _, p, _ in inputs):
            inputs = [
                {"target": s, "past_covariates": p, **({"future_covariates": f} if f else {})}
                for s, p, f in inputs
            ]
        else:
            inputs = [s for s, _, _ in inputs]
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
