import os
import subprocess
import sys
from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException
from registry_support import ATTEMPT, FakeClient, ScoreModel, params, publish, run
from verify_registry_recovery import unsent

from src.registry import __main__ as cli
from src.registry import evaluation, lifecycle
from src.registry.lifecycle import (
    COMPARISON,
    InvalidTransition,
    NoRollbackTarget,
    RegistryError,
    RegistryStateError,
    evaluate_candidate,
    initialize_baseline,
    promote_to_production,
    register_model,
    registry_state,
    rollback,
)

NAME = "credit-default-model"
BASE = "a" * 32
RUNS = [BASE, *(f"{i:x}" * 32 for i in range(1, 9))]


def run_params():
    return dict(sample="reference", version="v" * 32, sha256="s" * 64, date="2026-12-18",
                session_id="42", scenario="none", intensity="0.0", threshold="0.28")


METRICS = dict(holdout_f1=.51, holdout_auc=.756)


@pytest.fixture(autouse=True)
def approved(tmp_path, monkeypatch):
    """Approved baseline runs per registered model name, as in src/registry/baseline.json."""
    path = tmp_path / "baseline.json"
    path.write_text(f'{{"{NAME}": "{BASE}"}}', encoding="utf-8")
    monkeypatch.setattr(lifecycle, "BASELINE", path)
    return path


@pytest.fixture
def client():
    return FakeClient([run(r, run_params(), METRICS) for r in RUNS])


@pytest.fixture
def measured(monkeypatch):
    """Replace model scoring by fixed metrics per candidate run ID (unit level)."""
    metrics = {}

    def compare(*, candidate_run, production_run, **_):
        found = metrics[candidate_run.info.run_id]
        if isinstance(found, Exception):
            raise found
        error = found if isinstance(found, str) else None
        return dict(sample=dict(sample="current_holdout", report="r/reports/drift_2026-12-18.json",
                                version="d" * 32, date="2026-12-18", scenario="limit_shift",
                                intensity=.35, sha256="e" * 64, rows=1200, defaults=265,
                                holdout_rows=1200, holdout_sha256="e" * 64, excluded_profiles=0),
                    production=dict(f1=.50, roc_auc=.75), production_overlap=0,
                    candidate=None if error else found, candidate_overlap=0, candidate_error=error)
    monkeypatch.setattr(evaluation, "compare", compare)
    return metrics


def state(client):
    return registry_state(NAME, client=client)


def gate(client, run_id, metrics, measured):
    measured[run_id] = metrics
    version = register_model(run_id, client=client)
    return evaluate_candidate(version, "r/reports/drift_2026-12-18.json", client=client)


def test_register_returns_version_and_tags(client):
    assert register_model(BASE, client=client) == 1
    mv = client.get_model_version(NAME, "1")
    assert mv.current_stage == "None" and mv.run_id == BASE
    assert mv.source == f"mlflow-artifacts:/1/{BASE}/artifacts/model"
    assert mv.tags["source_run_id"] == BASE and mv.tags["model_version"] == "1"
    assert mv.tags["gate_decision"] == "not_evaluated"
    assert all(mv.tags[key] == "not_evaluated" for key in COMPARISON)
    assert mv.tags["training_data_version"] == "v" * 32 and mv.tags["threshold"] == "0.28"
    assert [e["op"] for e in lifecycle.history(mv)] == ["register"]
    assert BASE in mv.description


def test_repeated_registration_returns_same_version(client):
    first = register_model(BASE, client=client)
    second = register_model(BASE, client=client)
    assert first == second == 1
    assert client.calls.count("create_model_version") == 1
    assert register_model(RUNS[1], client=client) == 2


@pytest.mark.parametrize("bad", ["", "abc", "A" * 32, None, 123])
def test_register_rejects_bad_run_id(client, bad):
    with pytest.raises(ValueError):
        register_model(bad, client=client)


def test_register_requires_finished_run_with_model():
    client = FakeClient([run("1" * 32, {}, status="FAILED"),
                         run("2" * 32, {}, lifecycle="deleted"),
                         run("3" * 32, {}, artifacts=("model.pkl",))])
    for run_id, match in (("1" * 32, "FAILED"), ("2" * 32, "deleted"), ("3" * 32, "no MLflow")):
        with pytest.raises(RegistryError, match=match):
            register_model(run_id, client=client)
    with pytest.raises(RegistryError, match="MLflow request failed"):
        register_model("4" * 32, client=client)
    assert "create_model_version" not in client.calls


def test_initialize_baseline(client):
    assert initialize_baseline(BASE, client=client) == 1
    mv = client.get_model_version(NAME, "1")
    assert mv.current_stage == "Production" and mv.aliases == ["champion"]
    assert mv.tags["role"] == "baseline" and mv.tags["promotion_basis"] == "initial_baseline"
    assert mv.tags["gate_decision"] == "not_applicable"
    assert "not a promotion by an A/B test" in mv.tags["gate_reason"]
    assert all(mv.tags[key] == "not_applicable" for key in COMPARISON)
    assert mv.tags["reference_holdout_f1"] == "0.51"
    assert [(e["op"], e["to"]) for e in lifecycle.history(mv)] == [
        ("register", "None"), ("initialize", "Production")]
    assert state(client)["aliases"] == {"champion": 1}


def test_repeated_initialization_is_stable(client):
    initialize_baseline(BASE, client=client)
    calls = len(client.calls)
    assert initialize_baseline(BASE, client=client) == 1
    assert "transition_model_version_stage" not in client.calls[calls:]
    assert state(client)["stages"]["Production"] == [1]
    with pytest.raises(RegistryError, match="never replaces"):
        initialize_baseline(RUNS[1], client=client)
    assert state(client)["stages"]["Production"] == [1]
    assert state(client)["stages"]["None"] == []


def test_gate_pass_moves_to_staging(client, measured):
    initialize_baseline(BASE, client=client)
    result = gate(client, RUNS[1], dict(f1=.495, roc_auc=.76), measured)
    assert result["stage"] == "Staging" and result["gate_decision"] == "passed"
    assert state(client)["stages"] == dict(Production=[1], Staging=[2], Archived=[], **{"None": []})
    assert state(client)["aliases"] == {"champion": 1, "challenger": 2}


def test_metadata_is_complete(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.495, roc_auc=.76), measured)
    tags = client.get_model_version(NAME, "2").tags
    assert not [key for key in COMPARISON if tags[key] in ("not_evaluated", "unknown")]
    assert float(tags["delta_f1"]) == pytest.approx(-.005)
    assert float(tags["delta_roc_auc"]) == pytest.approx(.01)
    assert tags["compared_production_version"] == "1" and tags["compared_production_run_id"] == BASE
    assert tags["f1_tolerance"] == "0.01" and tags["eval_rows"] == "1200"
    assert tags["eval_drift_scenario"] == "limit_shift" and tags["eval_data_date"] == "2026-12-18"
    assert tags["source_run_id"] == RUNS[1] and tags["gate_evaluated_at"]
    description = client.get_model_version(NAME, "2").description
    for text in ("passed", "0.495", "limit_shift", "None -> Staging", "eeee"):
        assert text in description


@pytest.mark.parametrize("metrics,reason", [
    (dict(f1=.40, roc_auc=.80), "f1_below_tolerance"),
    (dict(f1=.60, roc_auc=.70), "roc_auc_below_tolerance"),
    (dict(f1=float("nan"), roc_auc=.80), "invalid_metrics"),
    ("load_failed: OSError: broken", "load_failed"),
    ("invalid_predictions: InvalidPrediction: NaN", "invalid_predictions"),
])
def test_rejection_keeps_production_and_staging(client, measured, metrics, reason):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    before = state(client)
    result = gate(client, RUNS[2], metrics, measured)
    assert result["stage"] == "Archived" and result["gate_decision"] == "rejected"
    assert result["gate_reason"].startswith(reason)
    after = state(client)
    assert after["aliases"] == before["aliases"] == {"champion": 1, "challenger": 2}
    assert after["stages"]["Production"] == [1] and after["stages"]["Staging"] == [2]
    assert after["stages"]["Archived"] == [3]


def test_rejected_metadata_marks_missing_candidate_metrics(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], "load_failed: OSError: broken", measured)
    tags = client.get_model_version(NAME, "2").tags
    assert tags["candidate_f1"] == tags["delta_f1"] == "not_applicable"
    assert tags["production_f1"] == "0.5"


def test_new_staging_replaces_previous(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    gate(client, RUNS[2], dict(f1=.52, roc_auc=.76), measured)
    current = state(client)
    assert current["stages"]["Staging"] == [3] and current["stages"]["Archived"] == [2]
    assert current["aliases"] == {"champion": 1, "challenger": 3}
    old = lifecycle.history(client.get_model_version(NAME, "2"))
    assert (old[-1]["op"], old[-1]["from"], old[-1]["to"]) == (
        "replaced_in_staging", "Staging", "Archived")


def test_gate_is_not_repeated(client, measured):
    initialize_baseline(BASE, client=client)
    first = gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    measured[RUNS[1]] = dict(f1=.1, roc_auc=.1)
    again = evaluate_candidate(2, "r/reports/drift_2026-12-18.json", client=client)
    assert again == first


def test_interrupted_gate_resumes(client, measured):
    initialize_baseline(BASE, client=client)
    measured[RUNS[1]] = dict(f1=.5, roc_auc=.75)
    version = register_model(RUNS[1], client=client)
    with unsent(client):  # fails right before the request: provably never sent
        evaluate_candidate(version, "r", client=client)
    assert client.get_model_version(NAME, "2").current_stage == "None"
    measured[RUNS[1]] = dict(f1=0, roc_auc=0)  # the recorded decision is reused, not recomputed
    assert evaluate_candidate(version, "r", client=client)["stage"] == "Staging"
    assert state(client)["aliases"] == {"champion": 1, "challenger": 2}


def test_gate_preconditions(client, measured):
    measured[RUNS[1]] = dict(f1=.5, roc_auc=.75)
    register_model(RUNS[1], client=client)
    with pytest.raises(RegistryError, match="initialize_baseline"):
        evaluate_candidate(1, "r", client=client)
    initialize_baseline(BASE, client=client)
    with pytest.raises(InvalidTransition):
        evaluate_candidate(2, "r", client=client)


def test_promotion(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    result = promote_to_production(2, reason="A/B test decision", client=client)
    assert result == dict(version=2, previous_production=1, changed=True)
    current = state(client)
    assert current["stages"]["Production"] == [2] and current["stages"]["Staging"] == []
    assert current["stages"]["Archived"] == [1]
    assert current["aliases"] == {"champion": 2}
    events = lifecycle.history(client.get_model_version(NAME, "1"))
    assert (events[-1]["op"], events[-1]["to"]) == ("replaced_in_production", "Archived")
    tags = client.get_model_version(NAME, "2").tags
    assert tags["promotion_basis"] == "A/B test decision"
    assert promote_to_production(2, client=client)["changed"] is False


@pytest.mark.parametrize("metrics", [dict(f1=.1, roc_auc=.1), None])
def test_invalid_promotions(client, measured, metrics):
    initialize_baseline(BASE, client=client)
    if metrics:
        gate(client, RUNS[1], metrics, measured)  # archived
    else:
        register_model(RUNS[1], client=client)  # never gated
    before = state(client)
    with pytest.raises(InvalidTransition):
        promote_to_production(2, client=client)
    assert state(client) == before
    with pytest.raises(RegistryError):
        promote_to_production(99, client=client)


def history_of(client):
    return [(e["seq"], e["op"], v) for v in range(1, len(client.models[NAME].versions) + 1)
            for e in lifecycle.history(client.get_model_version(NAME, str(v)))]


def test_rollback_restores_previous_production_not_last_archived(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    promote_to_production(2, reason="A/B", client=client)
    gate(client, RUNS[2], dict(f1=.1, roc_auc=.1), measured)  # v3 is the latest Archived
    gate(client, RUNS[3], dict(f1=.6, roc_auc=.8), measured)  # v4 Staging stays untouched
    result = rollback(reason="incident", client=client)
    assert result == dict(version=1, previous_production=2)
    current = state(client)
    assert current["stages"]["Production"] == [1] and current["stages"]["Staging"] == [4]
    assert current["stages"]["Archived"] == [2, 3]
    assert current["aliases"] == {"champion": 1, "challenger": 4}
    seqs = [seq for seq, _, _ in sorted(history_of(client))]
    assert seqs == list(range(1, len(seqs) + 1))


def test_repeated_rollback_does_not_flip_back(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    promote_to_production(2, client=client)
    gate(client, RUNS[2], dict(f1=.5, roc_auc=.75), measured)
    promote_to_production(3, client=client)
    assert rollback(client=client)["version"] == 2
    assert rollback(client=client)["version"] == 1
    with pytest.raises(NoRollbackTarget):
        rollback(client=client)
    assert state(client)["stages"]["Production"] == [1]
    assert state(client)["aliases"] == {"champion": 1}


def test_rollback_ignores_rejected_candidates(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.1, roc_auc=.1), measured)
    gate(client, RUNS[2], dict(f1=.1, roc_auc=.1), measured)
    with pytest.raises(NoRollbackTarget, match="eligible"):
        rollback(client=client)
    assert state(client)["stages"]["Production"] == [1]


def test_rollback_without_production():
    with pytest.raises(NoRollbackTarget):
        rollback(client=FakeClient())


def test_alias_failure_is_reported_and_repaired(client, measured):
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    client.fail["set_registered_model_alias"] = MlflowException("timeout")
    with pytest.raises(RegistryError, match="timeout"):
        promote_to_production(2, client=client)
    assert state(client)["aliases"]["champion"] == 1  # stale: the call did not claim success
    promote_to_production(2, client=client)
    assert state(client)["aliases"] == {"champion": 2}


def test_inconsistent_state_is_detected(client, measured):
    initialize_baseline(BASE, client=client)
    client.models[NAME].aliases["champion"] = "7"
    with pytest.raises(RegistryStateError, match="champion"):
        lifecycle._verify(client, NAME, 1, None)
    client.models[NAME].aliases["champion"] = "1"
    register_model(RUNS[1], client=client)
    client.models[NAME].versions[2].current_stage = "Production"
    with pytest.raises(RegistryStateError, match="2 versions in Production"):
        rollback(client=client)


def test_mlflow_unavailable_is_wrapped(client):
    client.fail["search_model_versions"] = MlflowException("API request failed: connection refused")
    with pytest.raises(RegistryError, match="connection refused"):
        registry_state(NAME, client=client)


def test_requires_tracking_server(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(RegistryError, match="tracking server"):
        registry_state(NAME)


def test_end_to_end_with_real_comparison(tmp_path):
    """Registry flow through the real evaluation on a synthetic report and stub models."""
    path, dataset = publish(tmp_path)
    sample = evaluation.evaluation_sample(path, 42)
    holdout = dict(holdout_rows=str(sample.meta["rows"]),
                   holdout_defaults=str(sample.meta["defaults"]))
    client = FakeClient([run(BASE, params(dataset, "reference"), METRICS),
                         run(RUNS[1], {**params(dataset, "current"), **holdout}),
                         run(RUNS[2], {**params(dataset, "current"), **holdout})])
    models = {"1": ScoreModel(), "2": ScoreModel(), "3": ScoreModel("bad")}

    def loader(uri):
        return models[uri.rsplit("/", 1)[1]]
    initialize_baseline(BASE, client=client)
    passed = evaluate_candidate(register_model(RUNS[1], client=client), path, client=client,
                                loader=loader)
    rejected = evaluate_candidate(register_model(RUNS[2], client=client), path, client=client,
                                  loader=loader)
    assert passed["stage"] == "Staging" and float(passed["delta_f1"]) == 0
    assert rejected["stage"] == "Archived" and "below_tolerance" in rejected["gate_reason"]
    assert passed["eval_sha256"] == rejected["eval_sha256"] == sample.meta["sha256"]
    assert passed["production_f1"] == rejected["production_f1"]
    assert passed["eval_overlap_candidate_training"] == "0"
    assert passed["eval_overlap_production_training"] == "0"
    assert passed["eval_rows"] == str(len(sample.frame))
    assert state(client)["aliases"] == {"champion": 1, "challenger": 2}


def test_cli_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.registry, "promote_to_production",
                        lambda version, reason, name, operation_id:
                        calls.append((version, reason, name, operation_id)) or {})
    cli.main(["--name", "credit-default-model-it", "promote", "3", "--reason", "A/B"])
    cli.main(["promote", "3", "--reason", "A/B", "--operation-id", "ab-2026-12-19"])
    assert calls == [(3, "A/B", "credit-default-model-it", None),
                     (3, "A/B", "credit-default-model", "ab-2026-12-19")]
    with pytest.raises(SystemExit):
        cli.main(["promote", "3"])  # a promotion always states its basis


def test_import_has_no_side_effects():
    code = ("import mlflow\n"
            "def forbidden(*a, **k): raise SystemExit('MLflow used at import time')\n"
            "mlflow.MlflowClient.__init__ = forbidden\n"
            "mlflow.set_tracking_uri = forbidden\n"
            "import src.registry, src.registry.__main__\n"
            "import sys; assert 'pycaret' not in sys.modules\n")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), MLFLOW_TRACKING_URI="http://127.0.0.1:9")
    done = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


# Regression tests for the independent review of Issue 4 (I4-01 ... I4-07).

def full_history(client, version):
    return [(e["op"], e["from"], e["to"])
            for e in lifecycle.history(client.get_model_version(NAME, str(version)))]


def staged(client, measured):
    """v1 Production (A), v2 Staging after a passed gate."""
    initialize_baseline(BASE, client=client)
    gate(client, RUNS[1], dict(f1=.5, roc_auc=.75), measured)


# ATTEMPT: provably unsent. A failed transition request is unknown, see
# test_registry_operations.py.
PROMOTE_FAILURES = [
    ATTEMPT, ("set_model_version_tag", "promotion_basis"),
    ("set_model_version_tag", "promoted_at"), ("set_model_version_tag", "stage_history"),
    ("set_registered_model_tag", "transition_seq"), ("set_registered_model_alias", "champion"),
    "delete_registered_model_alias", "update_model_version", "delete_registered_model_tag",
]


@pytest.mark.parametrize("failure", PROMOTE_FAILURES)
def test_interrupted_promotion_is_completed_once(client, measured, failure):
    staged(client, measured)
    client.fail[failure] = MlflowException("test interruption")
    with pytest.raises(RegistryError, match="test interruption"):
        promote_to_production(2, reason="A/B test decision", client=client)
    assert state(client)["pending_operation"] == "promote"
    result = promote_to_production(2, reason="A/B test decision", client=client)
    assert result == dict(version=2, previous_production=1, changed=True, resumed=True)
    assert state(client)["pending_operation"] is None
    assert full_history(client, 1)[-1] == ("replaced_in_production", "Production", "Archived")
    assert full_history(client, 2)[-1] == ("promote", "Staging", "Production")
    assert client.get_model_version(NAME, "2").tags["promotion_basis"] == "A/B test decision"
    assert "stage Production" in client.get_model_version(NAME, "2").description
    seqs = sorted(seq for seq, _, _ in history_of(client))
    assert seqs == list(range(1, len(seqs) + 1))  # every event written exactly once
    assert rollback(reason="incident", client=client) == dict(version=1, previous_production=2)
    assert state(client)["aliases"] == {"champion": 1}


def test_failed_plan_changes_nothing(client, measured):
    staged(client, measured)
    before = state(client)
    client.fail[("set_registered_model_tag", lifecycle.PENDING)] = MlflowException("down")
    with pytest.raises(RegistryError, match="down"):
        promote_to_production(2, client=client)
    assert state(client) == before
    assert promote_to_production(2, client=client)["changed"] is True


def test_other_operation_completes_interrupted_promotion_first(client, measured):
    staged(client, measured)
    client.fail[("set_model_version_tag", "stage_history")] = MlflowException("reset")
    with pytest.raises(RegistryError):
        promote_to_production(2, client=client)
    gate(client, RUNS[2], dict(f1=.5, roc_auc=.75), measured)  # recovers, then gates v3
    assert state(client)["stages"] == dict(Production=[2], Staging=[3], Archived=[1],
                                           **{"None": []})
    assert full_history(client, 1)[-1][0] == "replaced_in_production"


@pytest.mark.parametrize("failure", [ATTEMPT,
                                     ("set_registered_model_alias", "champion"),
                                     ("set_model_version_tag", "stage_history")])
def test_interrupted_rollback_is_resumed_not_repeated(client, measured, failure):
    staged(client, measured)
    promote_to_production(2, client=client)
    gate(client, RUNS[2], dict(f1=.5, roc_auc=.75), measured)
    promote_to_production(3, client=client)
    client.fail[failure] = MlflowException("test interruption")
    with pytest.raises(RegistryError):
        rollback(reason="incident", client=client)
    assert rollback(reason="incident", client=client) == dict(
        version=2, previous_production=3, resumed=True)
    assert state(client)["stages"]["Production"] == [2]
    assert state(client)["aliases"] == {"champion": 2}
    assert rollback(reason="again", client=client)["version"] == 1  # a new, deliberate rollback


GATE_FAILURES = [
    ATTEMPT, ("set_model_version_tag", "gate_reason"),
    ("set_model_version_tag", "gate_decision"), ("set_model_version_tag", "delta_f1"),
    ("set_model_version_tag", "stage_history"), ("set_registered_model_alias", "challenger"),
    "update_model_version", "delete_registered_model_tag",
]


@pytest.mark.parametrize("failure", GATE_FAILURES)
def test_interrupted_gate_is_repaired_with_its_own_decision(client, measured, failure):
    staged(client, measured)
    measured[RUNS[2]] = dict(f1=.52, roc_auc=.76)
    version = register_model(RUNS[2], client=client)
    client.fail[failure] = MlflowException("test interruption")
    with pytest.raises(RegistryError, match="test interruption"):
        evaluate_candidate(version, "r", client=client)
    measured[RUNS[2]] = dict(f1=0, roc_auc=0)  # the stored decision is completed, not recomputed
    result = evaluate_candidate(version, "r", client=client)
    assert result["stage"] == "Staging" and result["gate_decision"] == "passed"
    assert result["gate_reason"].startswith("passed:") and result["candidate_f1"] == "0.52"
    assert state(client)["stages"] == dict(Production=[1], Staging=[3], Archived=[2],
                                           **{"None": []})
    assert state(client)["aliases"] == {"champion": 1, "challenger": 3}
    assert "stage Staging" in client.get_model_version(NAME, "3").description
    assert "stage Archived" in client.get_model_version(NAME, "2").description
    assert full_history(client, 2)[-1][0] == "replaced_in_staging"


@pytest.mark.parametrize("failure", GATE_FAILURES[:4])
def test_interrupted_rejection_keeps_the_real_reason(client, measured, failure):
    staged(client, measured)
    measured[RUNS[2]] = dict(f1=.1, roc_auc=.1)
    version = register_model(RUNS[2], client=client)
    client.fail[failure] = MlflowException("test interruption")
    with pytest.raises(RegistryError):
        evaluate_candidate(version, "r", client=client)
    result = evaluate_candidate(version, "r", client=client)
    assert result["stage"] == "Archived" and result["gate_decision"] == "rejected"
    assert result["gate_reason"].startswith("f1_below_tolerance")
    assert result["gate_basis"] == "measured_degradation"
    assert state(client)["aliases"] == {"champion": 1, "challenger": 2}


@pytest.mark.parametrize("failure", [("set_model_version_tag", "model_version"),
                                     ("set_registered_model_tag", "transition_seq"),
                                     ("set_model_version_tag", "stage_history"),
                                     "update_model_version"])
def test_interrupted_registration_is_completed(client, failure):
    client.fail[failure] = MlflowException("test interruption")
    with pytest.raises(RegistryError):
        register_model(BASE, client=client)
    assert register_model(BASE, client=client) == 1
    mv = client.get_model_version(NAME, "1")
    assert mv.tags["model_version"] == "1" and BASE in mv.description
    assert [e["op"] for e in lifecycle.history(mv)] == ["register"]
    assert client.calls.count("create_model_version") == 1


def test_stale_gate_is_discarded_after_production_changed(client, measured):
    """I4-03: a stored decision is never applied against another Production version."""
    initialize_baseline(BASE, client=client)
    measured[RUNS[1]] = dict(f1=.5, roc_auc=.75)
    register_model(RUNS[1], client=client)
    register_model(RUNS[2], client=client)
    client.fail[ATTEMPT] = MlflowException("connection reset")  # provably unsent
    with pytest.raises(RegistryError):
        evaluate_candidate(2, "r", client=client)
    # Production changes outside src.registry, e.g. by hand in the MLflow UI.
    client.transition_model_version_stage(NAME, "3", "Production", archive_existing_versions=True)
    measured[RUNS[1]] = dict(f1=.1, roc_auc=.1)  # v2 is clearly worse than the new Production
    result = evaluate_candidate(2, "r", client=client)
    assert result["stage"] == "Archived" and result["compared_production_version"] == "3"
    trace = lifecycle.json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert trace["decision"] == "passed" and trace["planned"]["production"] == 1
    assert trace["found"]["production"] == 3
    assert state(client)["aliases"] == {"champion": 3}
    assert state(client)["pending_operation"] is None


def test_history_limit_is_checked_before_the_transition(client, measured):
    staged(client, measured)
    v1 = client.models[NAME].versions[1]
    events = lifecycle.history(v1)
    filler = []
    while len(lifecycle._dump([*filler, events[-1], *events])) < 4990:
        filler.append(dict(events[-1], seq=0, reason="x" * 10))
    v1.tags["stage_history"] = lifecycle._dump(filler + events)
    before = state(client)
    with pytest.raises(RegistryError, match="tag limit"):
        promote_to_production(2, client=client)
    assert state(client) == before


def test_recover_reports_completed_operation(client, measured):
    staged(client, measured)
    client.fail[("set_registered_model_alias", "champion")] = MlflowException("timeout")
    with pytest.raises(RegistryError):
        promote_to_production(2, client=client)
    assert lifecycle.recover(NAME, client=client)["recovered"] == "promote"
    assert state(client)["aliases"] == {"champion": 2}
    assert lifecycle.recover(NAME, client=client)["recovered"] is None


def test_transient_failure_leaves_candidate_retryable(client, measured):
    """I4-07: a temporary failure records no decision."""
    initialize_baseline(BASE, client=client)
    measured[RUNS[1]] = lifecycle.EvaluationUnavailable("Candidate artifact temporarily "
                                                        "unavailable: TimeoutError")
    version = register_model(RUNS[1], client=client)
    with pytest.raises(lifecycle.EvaluationUnavailable):
        evaluate_candidate(version, "r", client=client)
    mv = client.get_model_version(NAME, "2")
    assert mv.current_stage == "None" and mv.tags["gate_decision"] == "not_evaluated"
    assert state(client)["pending_operation"] is None
    measured[RUNS[1]] = dict(f1=.5, roc_auc=.75)
    assert evaluate_candidate(version, "r", client=client)["stage"] == "Staging"


@pytest.mark.parametrize("reason,basis", [
    ("unverifiable_training_data: x", "independence_not_proven"),
    ("evaluation_overlap: 3 rows", "independence_not_proven"),
    ("load_failed: OSError: broken", "model_defect"),
])
def test_rejection_basis_is_recorded(client, measured, reason, basis):
    initialize_baseline(BASE, client=client)
    result = gate(client, RUNS[1], reason, measured)
    assert result["gate_basis"] == basis and result["stage"] == "Archived"


@pytest.mark.parametrize("metrics,codes", [
    (dict(f1=.40, roc_auc=.80), "f1_below_tolerance"),
    (dict(f1=.60, roc_auc=.70), "roc_auc_below_tolerance"),
    (dict(f1=.40, roc_auc=.70), "f1_below_tolerance,roc_auc_below_tolerance"),
])
def test_reason_codes_include_every_failed_metric(client, measured, metrics, codes):
    initialize_baseline(BASE, client=client)
    result = gate(client, RUNS[1], metrics, measured)
    assert result["gate_reason_code"] == codes
    assert result["gate_basis"] == "measured_degradation"


def test_baseline_must_be_the_approved_reference_run(client, approved):
    """I4-05: model B, another run or a run without Reference metrics never becomes A."""
    client.runs[RUNS[1]].data.params["sample"] = "current"
    with pytest.raises(RegistryError, match="approved baseline"):
        initialize_baseline(RUNS[1], client=client)
    approved.write_text("{}", encoding="utf-8")  # e.g. a separate test registry name
    with pytest.raises(RegistryError, match="clean Reference"):
        initialize_baseline(RUNS[1], client=client)
    client.runs[RUNS[2]].data.metrics.clear()
    with pytest.raises(RegistryError, match="holdout_f1"):
        initialize_baseline(RUNS[2], client=client)
    client.runs[RUNS[3]].data.params["drift_applied"] = "True"
    with pytest.raises(RegistryError, match="clean Reference"):
        initialize_baseline(RUNS[3], client=client)
    assert "create_model_version" not in client.calls
    assert initialize_baseline(RUNS[4], client=client) == 1


def test_production_baseline_config_names_model_a():
    approved = lifecycle.json.loads(Path(lifecycle.__file__).with_name("baseline.json").read_text())
    assert approved == {"credit-default-model": "15096b91260144338bd6229f38e4adc7"}


def test_cycle_pins_the_dataset_version(tmp_path, monkeypatch):
    """I4-04: a report swapped between training and the gate stops the cycle."""
    from src import training
    from src.registry import cycle

    path, dataset = publish(tmp_path)
    sample = evaluation.evaluation_sample(path, 42)
    holdout = dict(holdout_rows=str(sample.meta["rows"]),
                   holdout_defaults=str(sample.meta["defaults"]))
    client = FakeClient([run(BASE, params(dataset, "reference"), METRICS),
                         run(RUNS[1], {**params(dataset, "current"), **holdout})])
    monkeypatch.setattr(lifecycle, "_client", lambda given: client)
    initialize_baseline(BASE)
    seen = []

    def retrain(report, run_name, *, sample, version):
        seen.append(version)
        publish(tmp_path, scenario="none", intensity=0)  # same date, another dataset version
        return RUNS[1]
    monkeypatch.setattr(training, "retrain", retrain)
    with pytest.raises(ValueError, match="version changed"):
        cycle.run_cycle(path, "test")
    assert seen == [dataset["version"]]
    assert client.get_model_version(NAME, "2").current_stage == "None"
    assert state(client)["pending_operation"] is None
    with pytest.raises(ValueError, match="expected"):
        cycle.pinned_version(path, dataset["version"])


def test_gate_refuses_report_with_other_drift(tmp_path):
    """I4-04: the gate stops if the report no longer describes the candidate's data."""
    path, dataset = publish(tmp_path)
    sample = evaluation.evaluation_sample(path, 42)
    holdout = dict(holdout_rows=str(sample.meta["rows"]),
                   holdout_defaults=str(sample.meta["defaults"]))
    client = FakeClient([run(BASE, params(dataset, "reference"), METRICS),
                         run(RUNS[1], {**params(dataset, "current"), **holdout})])
    initialize_baseline(BASE, client=client)
    version = register_model(RUNS[1], client=client)
    # Another dataset version of the same date; clean Current has the same checksum.
    other, _ = publish(tmp_path, scenario="none", intensity=0)
    with pytest.raises(evaluation.EvaluationInputError):
        evaluate_candidate(version, other, client=client, loader=lambda uri: ScoreModel())
    assert client.get_model_version(NAME, "2").current_stage == "None"


def test_transient_load_error_end_to_end(tmp_path):
    path, dataset = publish(tmp_path)
    sample = evaluation.evaluation_sample(path, 42)
    holdout = dict(holdout_rows=str(sample.meta["rows"]),
                   holdout_defaults=str(sample.meta["defaults"]))
    client = FakeClient([run(BASE, params(dataset, "reference"), METRICS),
                         run(RUNS[1], {**params(dataset, "current"), **holdout})])
    initialize_baseline(BASE, client=client)
    version = register_model(RUNS[1], client=client)

    def flaky(uri):
        if uri.endswith("/2"):
            raise TimeoutError("read timed out")
        return ScoreModel()
    with pytest.raises(evaluation.EvaluationUnavailable, match="TimeoutError"):
        evaluate_candidate(version, path, client=client, loader=flaky)
    assert client.get_model_version(NAME, "2").tags["gate_decision"] == "not_evaluated"
    result = evaluate_candidate(version, path, client=client, loader=lambda uri: ScoreModel())
    assert result["stage"] == "Staging" and result["eval_excluded_profiles"] == "0"
