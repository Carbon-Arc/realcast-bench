"""Template adapter. Copy to entries/<org>/<model>/adapter.py.

Check it locally with `python -m realcast_bench.check entries/<org>/<model>/adapter.py`.
The contract is in docs/protocol.md.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from realcast_bench.adapter import Forecaster


class YourModel(Forecaster):
    # Name, licence and covariate support are read from entry.yaml, not from this class.
    # Define exactly one class with `predict` in this file.

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        # Load your weights from `weights_dir`: the read-only directory the sandbox
        # mounts, holding the files listed in entry.yaml. It is None in the local check
        # unless you pass --weights DIR. Never download at runtime: there is no network.
        ...

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates=None,
        future_covariates=None,
    ) -> np.ndarray:
        # Return (len(contexts), horizon, len(quantile_levels)).
        # Do not look past the end of a context.
        raise NotImplementedError
