# Protocol

Models forecast held-out windows of private panels and are scored against the values
that were later observed. Panels, held-out values and raw predictions never leave
Carbon Arc; only aggregated scores are published.

## Contract

A model is an adapter implementing `Forecaster`
(`src/realcast_bench/adapter.py`):

- `predict(contexts, horizon, quantile_levels, *, past_covariates=None, future_covariates=None)`
  returns an array of shape `(len(contexts), horizon, len(quantile_levels))`, last axis
  in the order of `quantile_levels`.
- `setup(device, weights_dir)` loads weights from `weights_dir`, the read-only directory
  holding your staged weights (declare the parameter to receive it; omit it if the model
  has none), `configure(grain)` is told the sampling interval before
  each dataset as a string (`"daily"`, `"weekly"` or `"monthly"`), `teardown()` frees memory.
- `quantile_levels` are the nine deciles `0.1 … 0.9`. Model metadata (name, licence) comes
  from `entry.yaml`, never from the adapter.
- **Leakage boundary:** an adapter must not look past the end of a context. Contexts may
  contain NaN; pass gaps to the model's own missing-value handling, never fill with zeros.
- **Covariates** reach a model only through a slot its own library provides: past-only
  covariates, and known-future covariates (calendar columns only). A model with no slot
  runs target-only. Declare support with `supports_past_covariates` /
  `supports_future_covariates`.

## Scoring

- **MASE** (point accuracy): scale-free; 1.0 means no better than seasonal naive.
- **WQL** (probabilistic accuracy): mean weighted quantile loss, aggregated as a ratio of
  sums so skewed entity scale does not distort it.
- Also reported, not ranked: sMAPE, relative bias, 80% interval coverage and width.

Each model's licence and commercial-use label is carried into the leaderboard. A
conditional licence is labelled `restricted`, never `yes` or `no`.

## Boards

Daily, weekly and monthly boards. Details of the test window and horizons are published
with each release; a model is run once per release with identical inputs.
