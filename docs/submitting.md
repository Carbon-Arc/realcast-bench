# Submitting a model

## What you provide

`entries/<org>/<model>/` containing:

- `entry.yaml`: metadata (below).
- `adapter.py`: a `Forecaster` subclass (see `entries/_template/` and `docs/protocol.md`).
- Optionally a short `README.md`.

**No weights in git.** Host them on Hugging Face and name the repo and one commit; a bot
fetches that commit, checks it and stages it, so what a reviewer approves is exactly what
runs. Use `safetensors`, at most 10 GB in total. Your adapter receives the staged directory as
`setup(device, weights_dir)`; load only from it. Pickled artifacts (`.pkl`, `.pt`, `.pth`, `.ckpt`) are
not accepted. If the repo also holds another export of the same checkpoint beside the `safetensors`
file (`.ckpt`, `.pt`, `.pth`, `.bin`, `.onnx`), that file is left out of the staged copy, so the adapter
must load the `safetensors` file; a repo with no `safetensors` file is refused.

Before opening a PR, run `pip install -e .` and
`python -m realcast_bench.check entries/<org>/<model>/adapter.py` (add `--weights DIR`
to point `weights_dir` at a local copy). It runs your adapter on a small synthetic panel
(no network, no GPU), checks output shape, finite values, non-crossing quantiles, NaN
gaps and batch independence, and validates `entry.yaml`. One bad `entry.yaml` stops the
whole review image from loading, so run it.

## entry.yaml

| Field | Meaning |
|---|---|
| `org`, `model`, `version` | Match the folder names |
| `display_name` | Leaderboard name |
| `organization` | Optional. How your organization reads on the leaderboard (`AWS`); the `org` folder name is used when omitted |
| `license_id`, `license_url` | Licence of code and weights. Both go on the leaderboard as written: prefer the SPDX spelling (`Apache-2.0`) and a link to the licence text |
| `commercial_use` | `yes`, `no` or `restricted` |
| `supports_past_covariates`, `supports_future_covariates` | Booleans, see protocol |
| `weights.source`, `weights.repo`, `weights.revision` | `huggingface`, the repo id, and a full 40-character commit SHA (not a branch or tag) |
| `weights.size_bytes` | Total size of the files to stage; at most 10 GB (10 * 1024^3 bytes) |
| `training_data_cutoff`, `cutoff_evidence_url` | Last day of training data (ISO date, or `none`), and a link that states it. Used to decide which questions a model may be scored on |
| `params` | Parameter count, free text |
| `extras` | Optional list of dependency sets the image must carry, e.g. `[chronos]` (at most 3; never `core`, which is always installed). Each name selects a locked, hash-pinned set: one that already exists, or one a maintainer adds under `locks/` in your pull request (list the packages you need in the PR description and they will lock and review them). A name with no lock fails the image build with the list of locks that exist. Omit it if the base image already has everything your adapter imports; there is no network in the sandbox, so nothing can be installed at run time |

## How an entry is run

1. A PR on the public repo touches only `entries/<org>/<model>/`.
2. An intake workflow copies it into the private repo for review.
3. A maintainer reviews the code and the entry. Once the review is approved and merged,
   the weights are staged, the image is built and the run starts automatically.
4. The model runs in a network-isolated sandbox: **no internet, no runtime installs, no
   AWS credentials in the container**. Everything the adapter needs is in the image or
   in the staged weights.
5. Scores are published; the PR on the public repo is closed with a link to the release.

## What the intake accepts

Only added or modified files under `entries/<org>/<model>/`; folder names
`[A-Za-z0-9._-]`; no symlinks, executables, submodules or binaries; at most 20 files and
1 MiB each. Anything else is left for a maintainer to handle by hand.
