"""The model contract.

A submitted model is a class with a `predict` method (subclass `Forecaster`). This file
is the whole interface; do not edit it to suit one model.

`predict` is batched and ragged: a list of variable-length contexts in, one
(n_series, horizon, n_quantiles) array out.

Batched because GPU models are an order of magnitude faster that way and the
runner groups windows so every batch shares a horizon. Ragged because entity
histories genuinely differ in length and the alternative -- padding here --
would push padding-mask handling into every adapter.

Every model must emit quantiles rather than a point forecast, so that every
model, classical or foundation, is scored on the same footing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    """Registry metadata for a model.

    `license_id` and `commercial_ok` are carried through to the leaderboard on
    purpose. Several of the strongest models on the TIME leaderboard ship
    under non-commercial licences, and a benchmark that ranks them next to
    Apache-2.0 models without saying so invites someone to productionise a
    result we cannot ship.
    """

    key: str
    display_name: str
    kind: str  # "baseline" | "tsfm"
    license_id: str
    commercial_ok: bool
    extra: str | None = None  # pyproject extra providing the backend
    hf_repo: str | None = None
    params: str | None = None
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    # Published label: "yes", "no", or "restricted" for a licence whose terms
    # depend on the licensee (e.g. a revenue cap). Empty = derived from
    # commercial_ok. A conditional licence is labelled "restricted", never
    # "no" or "yes", so the label says nothing about who is running the benchmark.
    commercial_use: str = ""
    license_url: str = ""

    @property
    def commercial_use_label(self) -> str:
        return self.commercial_use or ("yes" if self.commercial_ok else "no")

    @property
    def license_link(self) -> str:
        return self.license_url or (f"https://huggingface.co/{self.hf_repo}" if self.hf_repo else "")


# Panel columns with this prefix are computed from the calendar alone (retail
# week, holidays, distance to Black Friday), so their values over the forecast
# horizon are known at the origin. Every other `cov_*` column is past-only.
KNOWN_FUTURE_PREFIX = "cov_cal_"


class Forecaster(ABC):
    """Produces quantile forecasts for a batch of target contexts.

    Covariates reach a model only through a slot its own library provides:
    past-only covariates (known up to the origin) and known-future covariates
    (calendar columns, known over the horizon too). A model without a slot runs
    target-only. Stacking covariates as extra series to forecast jointly counts
    only where the developer's own published code passes past covariates that
    way (Toto-2's GluonTS wrapper); it is never invented for a model here.
    """

    spec: ModelSpec
    # When True the adapter's predict() conditions on past_covariates. Declared in
    # entry.yaml and confirmed in review: passing the argument and ignoring it does not count.
    supports_past_covariates: bool = False
    # When True the adapter's predict() conditions on future_covariates.
    supports_future_covariates: bool = False

    @property
    def name(self) -> str:
        return self.spec.key

    def setup(self, device: str = "auto", weights_dir: str | None = None) -> None:
        """Load weights / warm up. Called once before any predict().

        `weights_dir` is the read-only directory holding your staged, verified weights
        (the files you listed in entry.yaml). Declare the parameter to receive it; an
        adapter that needs no weights may leave it out. It is None in the local check
        unless you pass `--weights DIR`. The sandbox has no network: load from this
        directory only, never download.
        """

    def configure(self, grain: str) -> None:
        """Tell the model which grain the next panel is at: "daily", "weekly" or "monthly".

        Called before each dataset. Most models do not care -- they see a bare
        array -- but a model that conditions on the sampling interval (or needs
        a seasonal period) will forecast a monthly panel as if it were weekly
        without this.
        """

    def teardown(self) -> None:
        """Release GPU memory. Called once when the run finishes."""

    @abstractmethod
    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        quantile_levels: Sequence[float],
        *,
        past_covariates: Sequence[Sequence[np.ndarray]] | None = None,
        future_covariates: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> np.ndarray:
        """Forecast `horizon` steps for each target context.

        Returns (len(contexts), horizon, len(quantile_levels)), with the last
        axis aligned to `quantile_levels` in the order given. Only the target
        is scored; covariates are conditioning signal only.

        `past_covariates[i]` is a (possibly empty) sequence of 1-D arrays, each
        the same length as `contexts[i]`, aligned to the target calendar.
        Missing values may be NaN. Pass None for a univariate call. Every series
        in a call carries the same covariates in the same order.

        `future_covariates[i]` is a sequence of (past, future) pairs, one per
        known-future covariate: `past` aligned to `contexts[i]`, `future` of
        length `horizon`. Only calendar columns (`KNOWN_FUTURE_PREFIX`) are ever
        passed here; anything else would leak the target period.

        Contexts may contain NaN (a missing observation). Adapters pass gaps to
        the model's own missing-value handling and never fill them with zeros.

        Implementations must not look past the end of a context -- that is
        the leakage boundary, and the runner cannot enforce it from outside.
        """

    # -- helpers for implementations -------------------------------------

    @staticmethod
    def _stack(per_series: list[np.ndarray]) -> np.ndarray:
        out = np.stack(per_series, axis=0)
        if not np.isfinite(out).all():
            raise ValueError("forecaster produced non-finite values")
        return out

    @staticmethod
    def _sort_quantiles(q: np.ndarray) -> np.ndarray:
        """Enforce non-crossing quantiles.

        Independently-decoded quantile heads can cross, especially at long
        horizons on noisy series. Sorting along the quantile axis is the
        standard fix and is what the model meant; leaving crossings in makes
        interval width and coverage meaningless.
        """
        return np.sort(q, axis=-1)
