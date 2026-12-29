"""t0-gamma (The Forecasting Company) through the tfc-t0 package, with covariates.

Weights come from `weights_dir` (the staged, hash-verified copy of the pinned Hugging Face commit); nothing
is downloaded: the sandbox has no network, so the Hub client is forced offline.

Each history is cut to its most recent 8,192 points, the model's context limit, and its covariates are cut
to the same window, so every row lines up.

Covariates go in through the model's own roles, as rows of the library's `TimeSeries` input. Each series is
one input: its target row, one `HISTORICAL` row per past-only covariate (observed over the context and
withheld over the horizon) and one `FUTURE` row per known-future covariate (its history followed by its
values over the horizon). Covariates are conditioned on; only the target rows are returned. A gap (NaN) in
any row is marked as missing, with 0 as a placeholder value. The inputs of one call are joined with
`TimeSeries.batch`, which right-aligns them and marks the cells that only widen a shorter series as padding.
A call that carries only known-future covariates takes the same route, because the library's array
interface has no mask for them and could not mark that padding.

A call in which no series has a covariate goes in as the target-only entry sends it: one right-aligned
array with a mask, padding and gaps marked apart.

Symmetric averaging is on: the library also forecasts the negated series (target and covariates) and
averages the mirrored result with the direct forecast (it skips a series whose observed history has a
minimum of exactly zero). The library's other optional adjustments (trimming a leading gap, clipping at
zero, snapping to integers) are not passed, so they stay off.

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
        past_covariates: Sequence[Sequence[np.ndarray]] | None = None,
        future_covariates: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> np.ndarray:
        import torch
        from t0.types import MaskType

        ctxs = [np.asarray(c, dtype=np.float32)[-MAX_CONTEXT:] for c in contexts]
        has_past = past_covariates is not None and any(len(p) for p in past_covariates)
        has_future = future_covariates is not None and any(len(p) for p in future_covariates)
        if has_past or has_future:
            return self._predict_series(
                ctxs, contexts, horizon, quantile_levels, past_covariates, future_covariates
            )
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

    def _predict_series(
        self,
        ctxs: list[np.ndarray],
        originals: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        past_covariates: Sequence[Sequence[np.ndarray]] | None,
        future_covariates: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]] | None,
    ) -> np.ndarray:
        """Covariates as `HISTORICAL` / `FUTURE` rows of the library's `TimeSeries` inputs."""
        import torch
        from t0.data import TimeSeries
        from t0.types import MaskType, VariateType

        dev = self._device

        def observed(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Context cells VALID, or MISSING with value 0; the horizon WITHHELD.
            ok = np.isfinite(values)
            v = np.concatenate([np.where(ok, values, 0.0), np.zeros(horizon)])
            m = np.concatenate(
                [np.where(ok, int(MaskType.VALID), int(MaskType.MISSING)),
                 np.full(horizon, int(MaskType.WITHHELD))]
            )
            return v, m

        items = []
        for i, c in enumerate(ctxs):
            n = len(c)
            full = len(originals[i])
            rows = [(*observed(c), VariateType.TARGET)]
            for cov in (past_covariates[i] if past_covariates is not None else []):
                rows.append((*observed(_aligned(cov, full)[-n:]), VariateType.HISTORICAL))
            if future_covariates is not None and len(future_covariates[i]):
                pairs = [(_aligned(h, full, "future covariate history")[-n:], f) for h, f in future_covariates[i]]
                for row in _future_rows(pairs, n, horizon):
                    ok = np.isfinite(row)  # VALID over context and horizon, as the library's array route marks them
                    rows.append(
                        (np.where(ok, row, 0.0),
                         np.where(ok, int(MaskType.VALID), int(MaskType.MISSING)),
                         VariateType.FUTURE)
                    )
            vals, masks, kinds = zip(*rows)
            k = len(vals)
            items.append(
                TimeSeries(
                    variates=torch.as_tensor(np.stack(vals), dtype=torch.float32, device=dev),
                    mask=torch.as_tensor(np.stack(masks), dtype=torch.int8, device=dev),
                    group_ids=torch.zeros((k, n + horizon), dtype=torch.int64, device=dev),
                    variate_type=torch.as_tensor(
                        np.repeat(np.asarray(kinds)[:, None], n + horizon, axis=1),
                        dtype=torch.int64,
                        device=dev,
                    ),
                )
            )
        # Right-aligned, padding on the left, group ids remapped per input; the forecast
        # region starts at the first WITHHELD target cell, i.e. after the longest context.
        series = TimeSeries.batch(items)
        with torch.no_grad():
            out = self._model.predict(
                series,
                horizon=horizon,
                quantile_levels=list(quantile_levels),
                context_length=max(len(c) for c in ctxs),
                symmetric_averaging=True,
            )
        q = out.quantiles  # (target rows, H, Q), in input order: one per series
        q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        return self._sort_quantiles(np.asarray(q, dtype=float))

    def teardown(self) -> None:
        self._model = None
