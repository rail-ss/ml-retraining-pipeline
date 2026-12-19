import json

import numpy as np
import pandas as pd
import pytest

from src.registry.gate import CONFIG, InvalidPrediction, decide, load_config, validate_output

TOLERANCE = dict(f1_tolerance=.01, roc_auc_tolerance=.01)
PRODUCTION = dict(f1=.50, roc_auc=.75)


def test_shipped_config():
    assert load_config() == TOLERANCE
    assert json.loads(CONFIG.read_text(encoding="utf-8")) == TOLERANCE


@pytest.mark.parametrize("config", [{}, {"f1_tolerance": .01}, dict(TOLERANCE, extra=1),
                                    dict(TOLERANCE, f1_tolerance=-.01),
                                    dict(TOLERANCE, f1_tolerance=1),
                                    dict(TOLERANCE, roc_auc_tolerance="0.01"),
                                    dict(TOLERANCE, roc_auc_tolerance=True)])
def test_invalid_config(tmp_path, config):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_config_drives_decision(tmp_path):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(dict(f1_tolerance=.05, roc_auc_tolerance=0)), encoding="utf-8")
    config = load_config(path)
    assert decide(dict(f1=.46, roc_auc=.75), PRODUCTION, config).passed
    assert not decide(dict(f1=.50, roc_auc=.7499), PRODUCTION, config).passed


def test_better_candidate_passes():
    result = decide(dict(f1=.52, roc_auc=.76), PRODUCTION, TOLERANCE)
    assert result.passed and result.reason.startswith("passed")
    assert result.deltas == pytest.approx(dict(f1=.02, roc_auc=.01))


def test_rejected_by_f1_only():
    result = decide(dict(f1=.489, roc_auc=.80), PRODUCTION, TOLERANCE)
    assert not result.passed
    assert result.reason.startswith("f1_below_tolerance") and "roc_auc" not in result.reason


def test_rejected_by_roc_auc_only():
    result = decide(dict(f1=.60, roc_auc=.739), PRODUCTION, TOLERANCE)
    assert not result.passed
    assert result.reason.startswith("roc_auc_below_tolerance") and "f1_below" not in result.reason


def test_rejected_by_both():
    result = decide(dict(f1=.40, roc_auc=.70), PRODUCTION, TOLERANCE)
    assert not result.passed
    assert "f1_below_tolerance" in result.reason and "roc_auc_below_tolerance" in result.reason


@pytest.mark.parametrize("production,candidate", [
    (dict(f1=.70, roc_auc=.80), dict(f1=.69, roc_auc=.79)),
    (dict(f1=.50, roc_auc=.75), dict(f1=.49, roc_auc=.74)),
    (dict(f1=.510174, roc_auc=.756004), dict(f1=.500174, roc_auc=.746004)),
])
def test_exact_boundary_passes(production, candidate):
    # 0.69 - 0.70 is -0.010000000000000009 in binary floating point.
    assert decide(candidate, production, TOLERANCE).passed


@pytest.mark.parametrize("metric", ["f1", "roc_auc"])
def test_just_below_boundary_fails(metric):
    candidate = dict(f1=.49, roc_auc=.74)
    candidate[metric] -= 1e-9
    assert not decide(candidate, PRODUCTION, TOLERANCE).passed


@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf, -.1, 1.1, "0.5", True])
def test_invalid_candidate_metric_rejected(value):
    result = decide(dict(f1=value, roc_auc=.8), PRODUCTION, TOLERANCE)
    assert not result.passed and result.reason.startswith("invalid_metrics")
    assert result.deltas == dict(f1=None, roc_auc=None)


def test_missing_candidate_metric_rejected():
    assert not decide(dict(f1=.6), PRODUCTION, TOLERANCE).passed


@pytest.mark.parametrize("value", [None, np.nan, np.inf, 2.0])
def test_invalid_production_metric_raises(value):
    with pytest.raises(ValueError, match="Production"):
        decide(dict(f1=.6, roc_auc=.8), dict(f1=.5, roc_auc=value), TOLERANCE)


def output(p, labels=None, index=None):
    p = np.asarray(p, dtype=float)
    labels = (p >= .5).astype(int) if labels is None else labels
    return pd.DataFrame({"probability": p, "prediction": labels}, index=index)


def test_valid_output():
    index = pd.Index([7, 3, 5])
    result = validate_output(output([.1, .5, .9], index=index), index, .5)
    assert result.index.equals(index) and result["prediction"].tolist() == [0, 1, 1]
    assert result["prediction"].dtype == np.int64


@pytest.mark.parametrize("bad,match", [
    (output([np.nan, .2, .3]), "finite"), (output([np.inf, .2, .3]), "finite"),
    (output([1.5, .2, .3], [1, 0, 0]), "within"), (output([-.1, .2, .3]), "within"),
    (output([.1, .2, .3], [0, 2, 0]), "0 or 1"), (output([.1, .2, .9], [0, 0, 0]), "threshold"),
    (output([.1, .2]), "rows"), (output([.1, .2, .3], index=[2, 1, 0]), "rows"),
    (output([.1, .2, .3]).drop(columns="prediction"), "columns"),
    (output([.1, .2, .3]).assign(probability=["a", "b", "c"]), "Non-numeric"),
    (np.array([.1, .2, .3]), "DataFrame"),
])
def test_invalid_output(bad, match):
    with pytest.raises(InvalidPrediction, match=match):
        validate_output(bad, pd.RangeIndex(3), .5)
