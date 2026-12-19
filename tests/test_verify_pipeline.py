"""Helpers of tests/verify_pipeline.py (I5-08, I5-09): prefix isolation and tampering values.

The script itself needs a real MLflow server; these checks use in-memory stand-ins.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import FEATURES, STATUS, clean_data
from src.pipeline import steps

RAW_SHA = "3" * 64


@pytest.fixture(scope="module")
def verify():
    path = Path(__file__).with_name("verify_pipeline.py")
    spec = importlib.util.spec_from_file_location("verify_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Client:
    """MlflowClient subset used by refuse_reuse; LIKE is emulated with its '_' wildcard."""

    def __init__(self, names=(), models=()):
        self.runs = [SimpleNamespace(info=SimpleNamespace(run_id=f"{i:032x}"),
                                     data=SimpleNamespace(tags={"mlflow.runName": name}))
                     for i, name in enumerate(names)]
        self.models = set(models)

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="7")

    def search_runs(self, experiments, filter_string, run_view_type, max_results):
        import re

        pattern = filter_string.split("LIKE '")[1].rstrip("'")
        regex = re.compile("".join("." if c == "_" else ".*" if c == "%" else re.escape(c)
                                   for c in pattern))
        return [r for r in self.runs if regex.fullmatch(r.data.tags["mlflow.runName"])]

    def search_registered_models(self, filter_string):
        return [name for name in self.models if f"name='{name}'" == filter_string]


def run_of(verify, prefix, scenario="class_balance", intensity=0.7):
    cycle = steps.cycle_identity(verify.DAY, scenario, intensity, raw_sha256=RAW_SHA,
                                 namespace=prefix)["cycle_id"]
    return f"{steps.run_name(cycle)}__{'1' * 12}"


def test_auxiliary_cycle_stays_in_its_own_prefix(verify):
    """The review case: prefix A must not reserve the prefix A-other."""
    for prefix in ("i5-a", "i5-a-other", "x"):
        for scenario in ("none", "class_balance", "age_shift", "limit_shift"):
            other = verify.other_cycle(prefix, scenario, RAW_SHA)
            assert steps.run_name(other).startswith(verify.run_prefix(prefix))
            assert other.split("_")[1] != scenario
    aux = steps.run_name(verify.other_cycle("i5-a", "class_balance", RAW_SHA))
    assert not aux.startswith(verify.run_prefix("i5-a-other"))


def test_a_used_prefix_does_not_block_a_longer_one(verify, tmp_path):
    used = [run_of(verify, "i5-a"),
            f"{steps.run_name(verify.other_cycle('i5-a', 'class_balance', RAW_SHA))}__{'2' * 12}"]
    client = Client(used, models=[f"i5-a-{case}" for case in verify.CASES])
    with pytest.raises(SystemExit, match="was used before"):
        verify.refuse_reuse(client, "i5-a", tmp_path / "i5-a")
    verify.refuse_reuse(client, "i5-a-other", tmp_path / "i5-a-other")  # free
    verify.refuse_reuse(client, "i5-ab", tmp_path / "i5-ab")
    # '_' is a LIKE wildcard: a run of another prefix that LIKE matches is not counted
    client = Client([run_of(verify, "i5-a").replace("retraining_pipeline__", "retraining-pipeline--")])
    verify.refuse_reuse(client, "i5-a", tmp_path / "i5-a")
    with pytest.raises(SystemExit, match="was used before"):  # a model or directory alone
        verify.refuse_reuse(Client(models=["i5-a-unknown"]), "i5-a", tmp_path / "i5-a")
    (tmp_path / "i5-a").mkdir()
    with pytest.raises(SystemExit, match="was used before"):
        verify.refuse_reuse(Client(), "i5-a", tmp_path / "i5-a")


@pytest.fixture(scope="module")
def current():
    n = 600
    df = pd.DataFrame({name: np.arange(n) + 1 for name in FEATURES})
    df["ID"] = np.arange(n) + 1
    df["AGE"] = np.arange(n) % 40 + 20
    df["SEX"] = 1
    for column in STATUS:
        df[column] = np.arange(n) % 11 - 2
    df["EDUCATION"] = np.resize([1, 2, 3, 4], n)
    df["MARRIAGE"] = np.arange(n) % 3 + 1
    df["default payment next month"] = np.arange(n) % 5 == 0
    return clean_data(df)


@pytest.mark.parametrize("scenario, intensity, expected", [
    ("class_balance", 0.7, 0.8), ("class_balance", 0.8, 0.9), ("class_balance", 0.95, 0.85),
    ("limit_shift", 0.35, 0.45), ("limit_shift", 1.0, 0.9), ("age_shift", 5, 6),
    ("age_shift", 61, 60),  # ages 20..59: +62 years would exceed 120
])
def test_tampered_intensity_differs_and_is_valid(verify, current, scenario, intensity, expected):
    """The review case: with --intensity 0.8 the old fixed value 0.8 changed nothing."""
    value = verify.tampered_intensity(scenario, intensity, current)
    assert value == pytest.approx(expected) and value != intensity


def test_no_tampering_value_for_none(verify, current):
    with pytest.raises(SystemExit, match="No other valid intensity"):
        verify.tampered_intensity("none", 0, current)


def test_unchanged_tampering_is_reported(verify, tmp_path):
    path = tmp_path / "report.json"
    path.write_bytes(b"{}\n")
    with pytest.raises(AssertionError, match="unchanged"):
        verify.changed(path, steps.sha256(b"{}\n"), "tamper_report")
    assert verify.changed(path, "0" * 64, "tamper_report") == steps.sha256(b"{}\n")
