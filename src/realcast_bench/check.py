"""Run a submitted adapter on the synthetic sample and check the contract.

    python -m realcast_bench.check entries/<org>/<model>/adapter.py [--weights DIR]

Checks the adapter (exactly one class with `predict`, output shape, finite values,
non-crossing quantiles, NaN-gap handling, no dependence on the rest of the batch) and,
when an `entry.yaml` sits beside it, that file's fields. Passing this does not make an
entry acceptable (review and the sandbox run decide that); failing it means it will not
run. It needs no network and no GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import numpy as np

from realcast_bench.sample import make_sample

# The levels and the grain the benchmark itself uses (docs/protocol.md).
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
GRAIN = "weekly"  # the sample panel is weekly
HORIZONS = (1, 4, 13)

_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
_COMMERCIAL = {"yes", "no", "restricted"}
_HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# One submission's weights must fit the sandbox instance (ml.g5.xlarge: one 24 GB GPU,
# 16 GiB host RAM) with room to spare. Larger models are a separate, by-request tier.
MAX_WEIGHTS_BYTES = 10 * 1024**3


def load_adapter(path: Path) -> type:
    """The adapter class, chosen the way the sandbox chooses it: the one class defined in
    the file that has a callable `predict`."""
    name = "submitted_adapter"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    found = [
        c for _, c in inspect.getmembers(mod, inspect.isclass)
        if c.__module__ == name and callable(getattr(c, "predict", None)) and not inspect.isabstract(c)
    ]
    if len(found) != 1:
        raise SystemExit(f"{path}: expected exactly one class with predict(), found {len(found)}")
    return found[0]


def check_entry(yaml_path: Path) -> list[str]:
    """Problems with an entry.yaml (empty means it is well formed)."""
    import yaml

    try:
        meta = yaml.safe_load(yaml_path.read_text())
    except (OSError, yaml.YAMLError) as e:
        return [f"entry.yaml unreadable: {e}"]
    if not isinstance(meta, dict):
        return ["entry.yaml must be a mapping"]
    problems: list[str] = []
    for field in ("org", "model", "version", "display_name", "license_id", "commercial_use"):
        if not isinstance(meta.get(field), str) or not meta[field]:
            problems.append(f"entry.yaml needs a non-empty string `{field}`")
    org, model = meta.get("org"), meta.get("model")
    if isinstance(org, str) and isinstance(model, str):
        if not (_SAFE.match(org) and _SAFE.match(model)) or "__" in org + model:
            problems.append("org and model must match [A-Za-z0-9._-] and not contain '__'")
        folder = yaml_path.parent
        if folder.parent.parent.name == "entries" and (org, model) != (folder.parent.name, folder.name):
            problems.append(f"entry.yaml says {org}/{model} but the folder is {folder.parent.name}/{folder.name}")
    if "organization" in meta and (not isinstance(meta["organization"], str) or not meta["organization"].strip()):
        problems.append("`organization`, when given, must be a non-empty string")
    use = meta.get("commercial_use")
    if isinstance(use, str) and use.lower() not in _COMMERCIAL:
        problems.append(f"commercial_use must be one of {sorted(_COMMERCIAL)}, got {use!r}")
    for flag in ("supports_past_covariates", "supports_future_covariates"):
        if flag in meta and not isinstance(meta[flag], bool):
            problems.append(f"`{flag}` must be true or false")
    problems += _check_cutoff(meta)
    if "extras" in meta:
        problems += _check_extras(meta["extras"])
    weights = meta.get("weights")
    if weights is not None:
        problems += _check_weights(weights)
    return problems


MAX_EXTRAS = 3
_EXTRA = re.compile(r"^[a-z][a-z0-9_]{0,30}$")


def _check_extras(extras: object) -> list[str]:
    """`extras` names the dependency sets the image must carry for this model, e.g. `[chronos]`.

    Each name picks a locked, hash-pinned dependency set that the maintainers keep; a name
    with no lock fails the image build, not this check (the locks are not in this package). `core`
    is always installed, so it is not listed. Hyphens and commas are not allowed in a name: a lock
    file is named by joining the names with hyphens.
    """
    if not isinstance(extras, list) or not extras or not all(isinstance(e, str) for e in extras):
        return ["`extras` must be a non-empty list of names, e.g. [chronos]"]
    problems = []
    if len(extras) > MAX_EXTRAS:
        problems.append(f"`extras` lists {len(extras)} names; at most {MAX_EXTRAS}")
    if len(set(extras)) != len(extras):
        problems.append("`extras` lists a name twice")
    for e in extras:
        if e == "core":
            problems.append("`extras` must not list `core`: it is always installed")
        elif not _EXTRA.match(e):
            problems.append(f"extras name {e!r} must match [a-z][a-z0-9_]* (no hyphens or commas)")
    return problems


def _check_cutoff(meta: dict) -> list[str]:
    """`training_data_cutoff` is a date or the word "none"; a date needs its evidence."""
    import datetime as dt

    cutoff = meta.get("training_data_cutoff")
    if isinstance(cutoff, dt.date):  # YAML turns an unquoted 2025-06-30 into a date
        cutoff = cutoff.isoformat()
    if cutoff is None:
        return ["entry.yaml needs `training_data_cutoff` (an ISO date, or \"none\" for a model with no training data)"]
    if cutoff == "none":
        return []
    try:
        dt.date.fromisoformat(str(cutoff))
    except ValueError:
        return [f"training_data_cutoff must be an ISO date (YYYY-MM-DD) or \"none\", got {cutoff!r}"]
    url = meta.get("cutoff_evidence_url")
    if not (isinstance(url, str) and url.startswith("https://")):
        return ["cutoff_evidence_url (an https link to the model card or paper stating the cutoff) is required with a date"]
    return []


def _check_weights(weights: object) -> list[str]:
    """Weights are a Hugging Face repo at one commit: the content a reviewer approves is
    exactly the content that gets staged. No other source is accepted."""
    if not isinstance(weights, dict):
        return ["`weights` must be a mapping with `source`, `repo`, `revision` and `size_bytes`"]
    out: list[str] = []
    if weights.get("source") != "huggingface":
        out.append("weights.source must be \"huggingface\" (no other source is accepted)")
    if not _HF_REPO.match(str(weights.get("repo", ""))):
        out.append("weights.repo must be a Hugging Face repo id, <owner>/<name>")
    if not _COMMIT.match(str(weights.get("revision", ""))):
        out.append("weights.revision must be a full 40-character commit SHA, not a branch or tag")
    size = weights.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        out.append("weights.size_bytes must be a positive integer (the total of the files to stage)")
    elif size > MAX_WEIGHTS_BYTES:
        out.append(f"weights.size_bytes {size} exceeds the {MAX_WEIGHTS_BYTES} byte (10 GB) limit")
    return out


def _setup(model, device: str, weights_dir: str | None) -> None:
    if "weights_dir" in inspect.signature(model.setup).parameters:
        model.setup(device, weights_dir=weights_dir)
    else:
        model.setup(device)


def run_checks(cls: type, device: str = "cpu", weights_dir: str | None = None) -> list[str]:
    """Return a list of problems (empty means the contract held)."""
    problems: list[str] = []
    df = make_sample()
    contexts = [g["value"].to_numpy(float)[:110].copy() for _, g in df.groupby("entity_id")]
    contexts[0][20:23] = np.nan  # gaps must reach the model as NaN, never zeros

    model = cls()
    _setup(model, device, weights_dir)
    try:
        configure = getattr(model, "configure", None)
        if callable(configure):
            configure(GRAIN)  # the sandbox calls it before every panel, with the grain's name
        for h in HORIZONS:
            out = np.asarray(model.predict(contexts, h, LEVELS))
            if out.shape != (len(contexts), h, len(LEVELS)):
                problems.append(f"h={h}: shape {out.shape}, expected {(len(contexts), h, len(LEVELS))}")
                continue
            if not np.isfinite(out).all():
                problems.append(f"h={h}: non-finite values")
            if (np.diff(out, axis=-1) < -1e-9 * (1 + np.abs(out[..., :-1]))).any():
                problems.append(f"h={h}: quantiles cross")
        alone = np.asarray(model.predict(contexts[3:4], 4, LEVELS))
        batch = np.asarray(model.predict(contexts, 4, LEVELS))[3:4]
        if alone.shape == batch.shape and not np.allclose(alone, batch, rtol=1e-2, atol=1e-6):
            problems.append("a series' forecast changes with the rest of the batch (padding or batch leakage)")
    finally:
        teardown = getattr(model, "teardown", None)
        if callable(teardown):
            teardown()
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("adapter", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", type=Path, default=None,
                   help="a local copy of your weights, passed to setup() as weights_dir")
    a = p.parse_args(argv)
    problems: list[str] = []
    yml = a.adapter.parent / "entry.yaml"
    if yml.is_file():
        problems += check_entry(yml)
    else:
        print("note: no entry.yaml beside the adapter; metadata not checked")
    problems += run_checks(load_adapter(a.adapter), a.device, str(a.weights) if a.weights else None)
    for line in problems:
        print(f"FAIL: {line}")
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
