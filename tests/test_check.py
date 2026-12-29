import numpy as np
import pandas as pd
import pytest

from realcast_bench.adapter import Forecaster, ModelSpec
from realcast_bench.check import run_checks
from realcast_bench.sample import make_sample


class _Naive(Forecaster):
    spec = ModelSpec(key="naive", display_name="n", kind="tsfm", license_id="mit", commercial_ok=True)

    def predict(self, contexts, horizon, quantile_levels, **_):
        out = np.zeros((len(contexts), horizon, len(quantile_levels)))
        for i, c in enumerate(contexts):
            last = float(c[~np.isnan(c)][-1])
            out[i] = [last * (0.8 + 0.4 * q) for q in quantile_levels]
        return out


class _Crossing(_Naive):
    def predict(self, contexts, horizon, quantile_levels, **kw):
        return super().predict(contexts, horizon, quantile_levels)[..., ::-1]


class _BatchMean(_Naive):
    def predict(self, contexts, horizon, quantile_levels, **kw):
        out = super().predict(contexts, horizon, quantile_levels)
        return out * (1 + 0.1 * len(contexts))  # depends on batch size


def test_a_conforming_adapter_passes():
    assert run_checks(_Naive) == []


def test_crossing_quantiles_are_caught():
    assert any("cross" in p for p in run_checks(_Crossing))


def test_batch_dependence_is_caught():
    assert any("batch" in p for p in run_checks(_BatchMean))


def test_sample_is_deterministic_and_synthetic():
    a, b = make_sample(), make_sample()
    pd.testing.assert_frame_equal(a, b)
    assert a.dataset_id.eq("sample_weekly").all()


# -- adapter selection, entry.yaml, weights_dir ---------------------------------------

import textwrap

from realcast_bench.check import check_entry, load_adapter, main

_GOOD = """
import numpy as np
class M:
    def setup(self, device="auto", weights_dir=None):
        self.w = weights_dir
    def predict(self, contexts, horizon, quantile_levels, **kw):
        out = np.zeros((len(contexts), horizon, len(quantile_levels)))
        for i, c in enumerate(contexts):
            out[i] = [float(c[~np.isnan(c)][-1]) * (0.8 + 0.4 * q) for q in quantile_levels]
        return out
"""
_YAML = ('org: "acme"\nmodel: "m1"\nversion: "0.1.0"\ndisplay_name: "M1"\nlicense_id: "mit"\n'
         'commercial_use: "yes"\ntraining_data_cutoff: "none"\n')
_HF = ("weights:\n  source: huggingface\n  repo: acme/m1\n  revision: " + "a" * 40 + "\n"
       "  size_bytes: 400000000\n")


def _entry(tmp_path, adapter=_GOOD, yaml_text=_YAML):
    d = tmp_path / "entries" / "acme" / "m1"
    d.mkdir(parents=True)
    (d / "adapter.py").write_text(textwrap.dedent(adapter))
    (d / "entry.yaml").write_text(yaml_text)
    return d


def test_an_adapter_need_not_subclass_forecaster(tmp_path):
    d = _entry(tmp_path)
    assert main([str(d / "adapter.py")]) == 0


def test_two_predict_classes_are_refused_like_the_sandbox_does(tmp_path):
    d = _entry(tmp_path, adapter=_GOOD + "\nclass Helper:\n    def predict(self, *a, **k): ...\n")
    with pytest.raises(SystemExit, match="exactly one"):
        load_adapter(d / "adapter.py")


def test_weights_dir_reaches_setup_only_when_declared(tmp_path):
    seen = {}

    class _W(_Naive):
        def setup(self, device="auto", weights_dir=None):
            seen["dir"] = weights_dir

    assert run_checks(_W, weights_dir="/w") == [] and seen["dir"] == "/w"
    assert run_checks(_Naive, weights_dir="/w") == []  # no weights_dir parameter: not passed


@pytest.mark.parametrize("edit,msg", [
    (lambda y: y.replace('commercial_use: "yes"', 'commercial_use: "maybe"'), "commercial_use"),
    (lambda y: y.replace('model: "m1"', 'model: "m2"'), "folder"),
    (lambda y: y.replace('model: "m1"', 'model: "a__b"'), "__"),
    (lambda y: y + "supports_past_covariates: yes please\n", "true or false"),
    (lambda y: y.replace('training_data_cutoff: "none"\n', ""), "training_data_cutoff"),
    (lambda y: y.replace('"none"', '"last spring"'), "ISO date"),
    (lambda y: y.replace('"none"', '"2025-06-30"'), "cutoff_evidence_url"),
    (lambda y: y + _HF.replace("huggingface", "s3"), "weights.source"),
    (lambda y: y + _HF.replace("acme/m1", "not a repo"), "weights.repo"),
    (lambda y: y + _HF.replace("a" * 40, "main"), "weights.revision"),
    (lambda y: y + _HF.replace("a" * 40, "a" * 39), "weights.revision"),
    (lambda y: y + _HF.replace("400000000", "0"), "weights.size_bytes"),
    (lambda y: y + _HF.replace("400000000", "10737418241"), "10 GB"),
    (lambda y: y + "weights:\n  url: https://x/y.safetensors\n  sha256: " + "a" * 64 + "\n", "weights.source"),
    (lambda y: y + 'organization: ""\n', "`organization`"),
    (lambda y: y + "organization: 7\n", "`organization`"),
])
def test_bad_entry_yaml_is_reported(tmp_path, edit, msg):
    d = _entry(tmp_path, yaml_text=edit(_YAML))
    assert any(msg in p for p in check_entry(d / "entry.yaml"))


def test_good_entry_yaml_passes(tmp_path):
    d = _entry(tmp_path, yaml_text=_YAML + _HF)
    assert check_entry(d / "entry.yaml") == []


def test_an_entry_may_say_how_its_organization_reads_on_the_board(tmp_path):
    d = _entry(tmp_path, yaml_text=_YAML + "organization: Acme Labs\n")
    assert check_entry(d / "entry.yaml") == []


def test_the_weights_limit_is_inclusive(tmp_path):
    d = _entry(tmp_path, yaml_text=_YAML + _HF.replace("400000000", "10737418240"))
    assert check_entry(d / "entry.yaml") == []


def test_a_dated_cutoff_with_evidence_passes_even_unquoted(tmp_path):
    y = _YAML.replace('training_data_cutoff: "none"', "training_data_cutoff: 2025-06-30\ncutoff_evidence_url: https://x.org/card")
    d = _entry(tmp_path, yaml_text=y)
    assert check_entry(d / "entry.yaml") == []


def test_the_template_entry_yaml_is_well_formed():
    from pathlib import Path

    assert check_entry(Path(__file__).parent.parent / "entries" / "_template" / "entry.yaml") == []


@pytest.mark.parametrize("extras,msg", [
    ("yhatmodels", "non-empty list"),                 # a bare string
    ("[]", "non-empty list"),
    ("[core]", "always installed"),
    ("[chronos, chronos]", "twice"),
    ("[a, b, c, d]", "at most 3"),
    ("[Chronos]", "[a-z]"),
    ("[my-extra]", "no hyphens"),
    ("['a,b']", "no hyphens or commas"),
    ("[1]", "non-empty list"),
])
def test_bad_extras_are_reported(tmp_path, extras, msg):
    d = _entry(tmp_path, yaml_text=_YAML + f"extras: {extras}\n")
    assert any(msg in p for p in check_entry(d / "entry.yaml")), check_entry(d / "entry.yaml")


def test_good_extras_pass(tmp_path):
    d = _entry(tmp_path, yaml_text=_YAML + "extras: [chronos, yhatmodels]\n")
    assert check_entry(d / "entry.yaml") == []
