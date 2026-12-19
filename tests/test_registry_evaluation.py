import json

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from registry_support import ScoreModel, params, publish, run
from sklearn.metrics import f1_score, roc_auc_score

from src.data.prepare import FEATURES
from src.registry import evaluation
from src.registry.evaluation import (
    EvaluationInputError,
    EvaluationUnavailable,
    IndependenceError,
    compare,
    evaluation_sample,
    training_ids,
)
from src.training.data import partition, training_data


@pytest.fixture
def report(tmp_path):
    return publish(tmp_path)


def test_sample_is_candidate_holdout_of_drifted_current(report):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    frame, _ = training_data(path, "current", None)
    train, reserve, holdout, _ = partition(frame, 42)
    # Same rows and order as the holdout retrain() never fits on, with drift applied once.
    pd.testing.assert_frame_equal(sample.frame[list(FEATURES) + ["default"]], holdout)
    clean = sample.parts["current"].set_index("user_id").loc[sample.frame["user_id"]]
    np.testing.assert_allclose(sample.frame["LIMIT_BAL"], clean["LIMIT_BAL"] * 1.35)
    assert sample.meta["rows"] == len(holdout) and set(sample.frame["default"]) == {0, 1}
    assert sample.meta["version"] == dataset["version"] and sample.meta["scenario"] == "limit_shift"
    assert len(train) + len(reserve) + len(holdout) == 300


def test_sample_checksum_is_reproducible(report):
    path, _ = report
    first, second = evaluation_sample(path, 42), evaluation_sample(path, 42)
    assert first.meta["sha256"] == second.meta["sha256"]
    assert evaluation_sample(path, 7).meta["sha256"] != first.meta["sha256"]


def test_tampered_split_is_refused(report):
    path, dataset = report
    csv = path.parent.parent / "data/processed" / dataset["version"] / "current.csv"
    csv.write_bytes(csv.read_bytes().replace(b"\n1", b"\n2", 1))
    with pytest.raises(ValueError, match="Checksum"):
        evaluation_sample(path, 42)


def test_training_rows_are_disjoint_from_evaluation(report):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    current = training_ids(params(dataset, "current"), sample)
    reference = training_ids(params(dataset, "reference"), sample)
    assert len(current) + len(sample.ids) == 300
    assert sample.ids.isdisjoint(current) and sample.ids.isdisjoint(reference)
    assert sample.ids.isdisjoint(sample.parts["ab"]["user_id"])
    assert reference == set(sample.parts["reference"]["user_id"])


def test_other_session_overlaps(report):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    assert sample.ids & training_ids(params(dataset, "current", session_id=7), sample)


def test_unknown_training_data_is_unverifiable(report):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    for bad in (dict(params(dataset, "reference"), sha256="0" * 64),
                dict(params(dataset, "current"), sample="ab"),
                {k: v for k, v in params(dataset, "current").items() if k != "session_id"}):
        with pytest.raises(IndependenceError):
            training_ids(bad, sample)


def runs(dataset, sample, **candidate):
    production = run("a" * 32, params(dataset, "reference"))
    holdout = dict(holdout_rows=str(sample.meta["rows"]),
                   holdout_defaults=str(sample.meta["defaults"]))
    return production, run("b" * 32, {**params(dataset, "current"), **holdout, **candidate})


def measure(path, dataset, candidate_model, **candidate_params):
    production_run, candidate_run = runs(dataset, evaluation_sample(path, 42), **candidate_params)
    production_model = ScoreModel()
    models = {"prod": production_model, "cand": candidate_model}

    def loader(uri):
        model = models[uri]
        if isinstance(model, Exception):
            raise model
        return model
    result = compare(candidate_run=candidate_run, production_run=production_run,
                     candidate_uri="cand", production_uri="prod", report_path=path, loader=loader)
    return result, production_model


def test_both_models_see_identical_rows(report):
    path, dataset = report
    candidate = ScoreModel("bad")
    result, production = measure(path, dataset, candidate)
    sample = evaluation_sample(path, 42)
    for model in (production, candidate):
        assert len(model.seen) == 1
        pd.testing.assert_frame_equal(model.seen[0], sample.frame[list(FEATURES)])
        assert not {"user_id", "default", "SEX"} & set(model.seen[0])
    y = sample.frame["default"]
    p = (sample.frame["PAY_0"] + 2) / 11
    assert result["production"] == pytest.approx(dict(
        f1=f1_score(y, p >= .5), roc_auc=roc_auc_score(y, p)))
    assert result["candidate"]["roc_auc"] == pytest.approx(1 - result["production"]["roc_auc"])
    assert result["candidate_overlap"] == 0 and result["production_overlap"] == 0


def test_f1_uses_each_models_own_threshold(report):
    path, dataset = report
    result, _ = measure(path, dataset, ScoreModel(threshold=.8), threshold="0.8")
    sample = evaluation_sample(path, 42)
    p = (sample.frame["PAY_0"] + 2) / 11
    assert result["candidate"]["f1"] == pytest.approx(f1_score(sample.frame["default"], p >= .8))
    assert result["candidate"]["roc_auc"] == pytest.approx(result["production"]["roc_auc"])


@pytest.mark.parametrize("kind,prefix", [("nan", "invalid_predictions"),
                                         ("range", "invalid_predictions"),
                                         ("labels", "invalid_predictions"),
                                         ("crash", "invalid_predictions")])
def test_invalid_candidate_output(report, kind, prefix):
    path, dataset = report
    result, _ = measure(path, dataset, ScoreModel(kind))
    assert result["candidate"] is None and result["candidate_error"].startswith(prefix)


def test_threshold_mismatch_is_invalid(report):
    path, dataset = report
    result, _ = measure(path, dataset, ScoreModel(threshold=.5), threshold="0.3")
    assert result["candidate_error"].startswith("invalid_predictions")


def test_candidate_load_failure(report):
    path, dataset = report
    result, _ = measure(path, dataset, OSError("corrupt artifact"))
    assert result["candidate_error"] == "load_failed: OSError: corrupt artifact"
    assert result["production"]["f1"] > 0


@pytest.mark.parametrize("error", [TimeoutError("read timed out"),
                                   ConnectionError("connection reset"),
                                   MlflowException("API request failed with 503")])
def test_transient_candidate_load_failure_is_not_a_rejection(report, error):
    path, dataset = report
    with pytest.raises(EvaluationUnavailable, match=type(error).__name__):
        measure(path, dataset, error)


def test_profiles_seen_in_training_are_excluded_for_both(report, monkeypatch):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    shared = sample.frame.iloc[[0, 5]]
    real = evaluation.training_rows

    def rows(p, s):  # Production saw two holdout input vectors under other user_ids
        found = real(p, s)
        if p["sample"] == "reference":
            found = pd.concat([found, shared.drop(columns="default").assign(user_id=[-1, -2])],
                              ignore_index=True)
        return found
    monkeypatch.setattr(evaluation, "training_rows", rows)
    candidate = ScoreModel()
    result, production = measure(path, dataset, candidate)
    meta = result["sample"]
    assert meta["excluded_profiles"] == 2 and meta["rows"] == sample.meta["rows"] - 2
    assert meta["holdout_rows"] == sample.meta["rows"]
    assert meta["holdout_sha256"] == sample.meta["sha256"] != meta["sha256"]
    expected = sample.frame.drop(index=[0, 5])[list(FEATURES)].reset_index(drop=True)
    for model in (production, candidate):
        pd.testing.assert_frame_equal(model.seen[0], expected)
    assert result["production_overlap"] == 0 and result["candidate_overlap"] == 0


def test_candidate_context_must_match_report(report):
    path, dataset = report
    for changed in (dict(scenario="age_shift"), dict(intensity="0.2"), dict(split_seed="7")):
        with pytest.raises(EvaluationInputError, match="report describes"):
            measure(path, dataset, ScoreModel(), **changed)


def test_logged_holdout_must_match(report):
    path, dataset = report
    result, _ = measure(path, dataset, ScoreModel(), holdout_rows="1")
    assert result["candidate_error"].startswith("unverifiable_training_data")
    assert result["candidate"] is None


def test_candidate_trained_on_all_current_is_rejected(report, monkeypatch):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    everything = evaluation._current(sample.parts, "limit_shift", .35, 42)
    real = evaluation.training_rows
    monkeypatch.setattr(evaluation, "training_rows", lambda p, s: everything
                        if p["sample"] == "current" else real(p, s))
    result, _ = measure(path, dataset, ScoreModel())
    assert result["candidate_error"].startswith("evaluation_overlap")
    assert result["candidate_overlap"] == result["sample"]["rows"]


def test_production_failures_raise(report):
    path, dataset = report
    sample = evaluation_sample(path, 42)
    production_run, candidate_run = runs(dataset, sample)
    production_run.data.params["sha256"] = "f" * 64
    with pytest.raises(IndependenceError):
        compare(candidate_run=candidate_run, production_run=production_run, candidate_uri="c",
                production_uri="p", report_path=path, loader=lambda uri: ScoreModel())
    production_run.data.params.update(params(dataset, "current", session_id=7))
    with pytest.raises(IndependenceError, match="train Production"):
        compare(candidate_run=candidate_run, production_run=production_run, candidate_uri="c",
                production_uri="p", report_path=path, loader=lambda uri: ScoreModel())
    production_run.data.params.update(params(dataset, "reference"))
    with pytest.raises(ValueError, match="finite"):
        compare(candidate_run=candidate_run, production_run=production_run, candidate_uri="c",
                production_uri="p", report_path=path, loader=lambda uri: ScoreModel("nan"))


def test_report_must_be_pinned(report):
    path, _ = report
    with pytest.raises(ValueError):
        evaluation_sample(path.parent / "latest.json", 42)
    with pytest.raises(ValueError, match="version"):
        evaluation_sample(path, 42, version="0" * 32)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["scenario"] == "limit_shift"
