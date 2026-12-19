"""Retraining DAG steps on synthetic data with in-memory MLflow stand-ins."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import FEATURES, STATUS, clean_data
from src.data.scenarios import apply_drift
from src.pipeline import params as run_params
from src.pipeline import steps
from tests.registry_support import ScoreModel

DAY = "2026-12-19"


@pytest.fixture(autouse=True)
def clear_compose_threshold(monkeypatch):
    monkeypatch.delenv("PSI_THRESHOLD", raising=False)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Synthetic workbook: load_data returns its cleaned frame, the file holds fixed bytes."""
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
    clean = clean_data(df)
    monkeypatch.setattr(steps, "load_data", lambda path: clean.copy())
    path = tmp_path / "raw.xls"
    path.write_bytes(b"synthetic workbook")
    return path


def no_scores(reference, current, name):
    return None, None, None


def prepare(raw, tmp_path, scenario="none", intensity=0.0):
    return steps.prepare_data(DAY, scenario, intensity, root=tmp_path / "pipeline", raw_path=raw)


def test_scenarios_match_apply_drift(raw):
    current = steps.load_data(raw)
    for scenario, intensity in (("none", 0), ("age_shift", 5), ("limit_shift", .1),
                                ("class_balance", .4)):
        assert scenario in run_params.SCENARIOS
        apply_drift(current, scenario, intensity)
    assert len(run_params.SCENARIOS) == 4
    with pytest.raises(ValueError, match="Unknown drift scenario"):
        apply_drift(current, "label_flip", 1)


@pytest.mark.parametrize("given, conf, message", [
    ({"scenario": "drift", "intensity": 0}, {}, "scenario must be"),
    ({"scenario": None, "intensity": 0}, {}, "scenario must be"),
    ({"scenario": "none", "intensity": True}, {}, "finite number"),
    ({"scenario": "none", "intensity": "5"}, {}, "finite number"),
    ({"scenario": "none", "intensity": float("nan")}, {}, "finite number"),
    ({"scenario": "none", "intensity": 0}, {"scenario": "none", "intensty": 5}, "Unknown run"),
])
def test_invalid_parameters(given, conf, message):
    with pytest.raises(ValueError, match=message):
        run_params.validate_params(given, conf)


def test_valid_parameters_use_conf_values():
    assert run_params.validate_params({"scenario": "age_shift", "intensity": 5},
                                      {"scenario": "age_shift", "intensity": 5}) == {
        "scenario": "age_shift", "intensity": 5.0}


def test_cycle_identity_is_stable_and_parameter_specific():
    base = steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="a" * 64)
    assert base == steps.cycle_identity(DAY, "class_balance", 0.70, raw_sha256="a" * 64)
    assert base["cycle_id"].startswith(f"{DAY}_class_balance_")
    others = [steps.cycle_identity(DAY, "class_balance", .8, raw_sha256="a" * 64),
              steps.cycle_identity(DAY, "age_shift", .7, raw_sha256="a" * 64),
              steps.cycle_identity("2026-12-20", "class_balance", .7, raw_sha256="a" * 64),
              steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="b" * 64),
              steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="a" * 64, random_state=1)]
    assert len({base["cycle_id"], *(o["cycle_id"] for o in others)}) == 6
    assert steps.run_name(base["cycle_id"]) == f"retraining_pipeline__{base['cycle_id']}"


def test_namespace_separates_isolated_checks_from_regular_cycles():
    """I5-06: same date and parameters, other namespace: other cycle, directory and runs."""
    regular = steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="a" * 64)
    one = steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="a" * 64, namespace="i5-a")
    two = steps.cycle_identity(DAY, "class_balance", .7, raw_sha256="a" * 64, namespace="i5-b")
    assert regular["namespace"] is None and one["namespace"] == "i5-a"
    assert len({regular["cycle_id"], one["cycle_id"], two["cycle_id"]}) == 3
    assert one["cycle_id"].startswith("i5-a.") and not regular["cycle_id"].startswith("i5-")
    for cycle in (one, two):  # no run name is a prefix of another cycle's run names
        assert not steps.run_name(cycle["cycle_id"]).startswith(steps.run_name(regular["cycle_id"]))
    # The DAG's fingerprints are those of the reviewed version (no namespace key).
    key = dict(dag_id="retraining_pipeline", date=DAY, scenario="class_balance", intensity=.7,
               random_state=42, raw_sha256="a" * 64)
    assert regular["fingerprint"] == steps.sha256(json.dumps(key, sort_keys=True).encode())[:16]
    for bad in ("", "UPPER", "a b", "x" * 41, "a.b", 5):
        with pytest.raises(ValueError, match="namespace"):
            steps.cycle_identity(DAY, "none", 0, raw_sha256="a" * 64, namespace=bad)


def test_prepare_is_repeatable_and_keeps_raw(raw, tmp_path):
    before = raw.read_bytes()
    first = prepare(raw, tmp_path, "age_shift", 5)
    files = {p.name: p.read_bytes() for p in (tmp_path / "pipeline").rglob("*") if p.is_file()}
    assert prepare(raw, tmp_path, "age_shift", 5) == first
    assert {p.name: p.read_bytes() for p in (tmp_path / "pipeline").rglob("*") if p.is_file()} == files
    assert raw.read_bytes() == before
    assert set(first["sha256"]) == {"reference", "current", "ab", "current_scenario"}
    assert json.loads(json.dumps(first)) == first  # XCom-safe and small
    assert len(json.dumps(first)) < 2000


def test_prepare_refuses_to_overwrite_different_content(raw, tmp_path):
    first = prepare(raw, tmp_path)
    target = tmp_path / "pipeline" / "cycles" / first["cycle_id"] / "prepared" / "current.csv"
    target.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="other content"):
        prepare(raw, tmp_path)


def test_prepare_rejects_invalid_intensity_before_writing(raw, tmp_path):
    with pytest.raises(ValueError, match="whole years"):
        prepare(raw, tmp_path, "age_shift", 2.5)
    assert not (tmp_path / "pipeline").exists()


def test_check_uses_issue2_rules_and_publishes_immutable_snapshots(raw, tmp_path):
    """I5-01: a repeat republishes the dated pointer; the earlier snapshot stays valid."""
    prepared = prepare(raw, tmp_path)
    first = steps.check_drift_step(prepared, dag_run_id="manual__1", scorer=no_scores)
    assert first["drift"] is False and first["reasons"] == ["criteria_not_met"]
    report = json.loads(open(first["report_path"], encoding="utf-8").read())
    assert report["pipeline"]["cycle_id"] == prepared["cycle_id"]
    assert report["pipeline"]["dag_run_id"] == "manual__1"
    assert report["dataset"]["sha256"] == first["dataset_sha256"]
    assert report["thresholds"]["significant"] == 0.2  # from thresholds.json, not the DAG
    snapshot = open(first["report_path"], "rb").read()
    assert steps.sha256(snapshot) == first["report_sha256"]
    again = steps.check_drift_step(prepared, dag_run_id="manual__2", scorer=no_scores)
    assert again["data_version"] != first["data_version"]
    assert again["report_path"] != first["report_path"]
    assert again["dataset_sha256"] == first["dataset_sha256"]
    latest = json.loads(open(again["latest_report_path"], encoding="utf-8").read())
    assert latest["dataset"]["version"] == again["data_version"]  # the pointer moved on
    assert open(first["report_path"], "rb").read() == snapshot  # the snapshot did not
    assert steps.branch_on_drift(first) == steps.branch_on_drift(again) == "skip_retraining"
    # The snapshot is loadable in the Issue 2 layout used by training and the gate.
    from src.drift.storage import load_batch

    parts, pinned = load_batch(Path(first["report_path"]).parent.parent, DAY)
    assert pinned["dataset"]["version"] == first["data_version"] and set(parts) == set(steps.SPLITS)
    assert len(json.dumps(first)) < 4000


def test_check_detects_drift_from_production_scores(raw, tmp_path):
    prepared = prepare(raw, tmp_path, "class_balance", .9)

    def scorer(reference, current, name):
        model = ScoreModel()
        return (model.predict(reference)["probability"].to_numpy(),
                model.predict(current)["probability"].to_numpy() ** .2,
                dict(name=name, version=1, run_id="r" * 32))

    result = steps.check_drift_step(prepared, scorer=scorer)
    assert result["drift"] is True and "score" in result["reasons"]
    assert result["score_model"]["version"] == 1
    assert steps.branch_on_drift(result) == "retrain"


def test_check_refuses_tampered_prepared_data(raw, tmp_path):
    prepared = prepare(raw, tmp_path)
    path = tmp_path / "pipeline" / "cycles" / prepared["cycle_id"] / "prepared" / "reference.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        steps.check_drift_step(prepared, scorer=no_scores)
    with pytest.raises(ValueError, match="does not hold"):
        steps.check_drift_step(dict(prepared, intensity=1.0), scorer=no_scores)


def test_check_does_not_hide_scoring_errors(raw, tmp_path):
    def broken(reference, current, name):
        raise ConnectionError("MLflow unavailable")

    with pytest.raises(ConnectionError):
        steps.check_drift_step(prepare(raw, tmp_path), scorer=broken)


@pytest.fixture
def check(raw, tmp_path):
    return steps.check_drift_step(prepare(raw, tmp_path), scorer=no_scores)


@pytest.mark.parametrize("damage", [
    lambda c: None, lambda c: "retrain", lambda c: {"drift": False},
    lambda c: dict(c, drift="false"), lambda c: dict(c, drift=None), lambda c: dict(c, drift=0),
    lambda c: dict(c, data_version="x"), lambda c: dict(c, report_path="/missing/report.json"),
    lambda c: dict(c, drift=True), lambda c: dict(c, cycle_id="other"),
    lambda c: dict(c, report_sha256="0" * 64), lambda c: dict(c, report_sha256=None),
    lambda c: dict(c, context=None), lambda c: dict(c, context={}),
    lambda c: {k: v for k, v in c.items() if k != "report_sha256"},
    lambda c: dict(c, report_path=c["latest_report_path"]),
])
def test_branch_never_turns_a_bad_result_into_no_drift(check, damage):
    with pytest.raises(ValueError):
        steps.branch_on_drift(damage(check))


def test_branch_refuses_unreadable_report(check):
    with open(check["report_path"], "w", encoding="utf-8") as stream:
        stream.write("{broken")
    with pytest.raises(ValueError, match="Cannot read"):
        steps.branch_on_drift(check)


def snapshot_root(check):
    return Path(check["report_path"]).parent.parent


def forge(check, **changes):
    """Copy of the snapshot under a new version with edited report fields and a matching
    XCom (path and checksum): a consistent forgery, not a damaged file."""
    import shutil

    version = "f" * 32
    source = snapshot_root(check)
    target = source.parent / version
    shutil.copytree(source / "data" / "processed" / check["data_version"],
                    target / "data" / "processed" / version)
    report = json.loads(open(check["report_path"], encoding="utf-8").read())
    report.update(changes)
    report["dataset"]["version"] = version
    path = target / "reports" / Path(check["report_path"]).name
    path.parent.mkdir(parents=True)
    body = steps._json(report)
    path.write_bytes(body)
    return dict(check, report_path=path.as_posix(), report_sha256=steps.sha256(body),
                data_version=version)


@pytest.fixture
def drift_check(raw, tmp_path):
    """A drift result as check_drift publishes it (decision forced through the scorer)."""
    prepared = prepare(raw, tmp_path, "class_balance", .7)

    def scorer(reference, current, name):
        return (np.linspace(0, .5, len(reference)), np.linspace(.6, 1, len(current)),
                dict(name=name, version=1, run_id="r" * 32))

    return steps.check_drift_step(prepared, scorer=scorer)


def test_edited_report_is_refused_before_training(drift_check):
    """I5-03: the intensity of the report changed from 0.7 to 0.8 after the PSI check."""
    path = Path(drift_check["report_path"])
    original = path.read_bytes()
    report = json.loads(original)
    report["intensity"] = 0.8
    path.write_bytes(steps._json(report))
    for call in (lambda: steps.branch_on_drift(drift_check),
                 lambda: steps.retrain_step(drift_check, dag_run_id="r", logical_date="d",
                                            client=RunClient(), trainer=pytest.fail)):
        with pytest.raises(ValueError, match="changed after publication"):
            call()
    path.write_bytes(original)
    assert steps.branch_on_drift(drift_check) == "retrain"


@pytest.mark.parametrize("changes, message", [
    (dict(intensity=0.8), r"\['intensity'\]"),
    (dict(scenario="age_shift"), "scenario"),
    (dict(random_state=7), "random_state"),
    (dict(drift=False), "drift"),
])
def test_consistent_forgery_of_report_and_xcom_is_refused(drift_check, changes, message):
    """I5-03: a new report file with its own checksum still has to match the cycle."""
    with pytest.raises(ValueError, match=message):
        steps.validate_check(forge(drift_check, **changes))


@pytest.mark.parametrize("field, value", [("intensity", 0.8), ("random_state", 7),
                                          ("scenario", "age_shift")])
def test_forged_context_does_not_define_the_cycle(drift_check, field, value):
    """I5-03: the context is bound to the cycle ID through the fingerprint."""
    forged = dict(drift_check, context=dict(drift_check["context"], **{field: value}))
    with pytest.raises(ValueError, match="does not define cycle"):
        steps.validate_check(forged)


def test_changed_snapshot_data_is_detected(drift_check):
    """I5-03: the pinned CSVs and the drifted Current that training builds are checked."""
    current = (snapshot_root(drift_check) / "data" / "processed" / drift_check["data_version"]
               / "current.csv")
    original = current.read_bytes()
    current.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        steps.validate_check(drift_check)
    current.write_bytes(original)
    assert steps.validate_check(drift_check) is drift_check


def test_scenario_is_applied_once_to_clean_current(drift_check, monkeypatch):
    """I5-03: a different drifted Current (e.g. the scenario applied twice) is refused."""
    original = steps.apply_drift
    monkeypatch.setattr(steps, "apply_drift", lambda frame, *a, **kw: original(
        original(frame, *a, **kw), *a, **kw))
    with pytest.raises(ValueError, match="drifted Current"):
        steps.validate_check(drift_check)


class RunClient:
    """MlflowClient subset used by retrain_step and evaluate_and_register."""

    def __init__(self):
        self.runs, self.tags_set, self.versions = {}, [], {}

    def add(self, run_id, name, params, status="FINISHED", tags=None, experiment="7",
            artifacts=("model/MLmodel",), stage="active"):
        self.runs[run_id] = SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, status=status, experiment_id=experiment,
                                 lifecycle_stage=stage),
            data=SimpleNamespace(params=dict(params), tags={"mlflow.runName": name, **(tags or {})}),
            artifacts=list(artifacts))
        return self.runs[run_id]

    def get_experiment_by_name(self, name):
        assert name == "credit-default-training"
        return SimpleNamespace(experiment_id="7")

    def search_runs(self, experiments, filter_string, run_view_type, max_results):
        assert "LIKE" in filter_string
        prefix = filter_string.split("LIKE '")[1].rstrip("%'")
        return [r for r in self.runs.values() if r.data.tags["mlflow.runName"].startswith(prefix)
                and r.info.lifecycle_stage == "active"]

    def get_run(self, run_id):
        if run_id not in self.runs:
            raise LookupError(f"Run '{run_id}' not found")
        return self.runs[run_id]

    def list_artifacts(self, run_id, path):
        return [SimpleNamespace(path=p) for p in self.runs[run_id].artifacts]

    def set_tag(self, run_id, key, value):
        self.tags_set.append((run_id, key))
        self.runs[run_id].data.tags[key] = value

    def get_model_version(self, name, version):
        return self.versions.get(version, SimpleNamespace(tags={"gate_decision": "not_evaluated"},
                                                          current_stage="None"))


def run_params_of(check, **changes):
    context = check["context"]
    return dict(dict(sample="current", sha256=context["clean_current_sha256"],
                     scenario=context["scenario"], intensity=str(context["intensity"]),
                     split_seed="42", date=context["date"], version=check["data_version"]),
                **changes)


def trainer_for(client, check, run_id="a" * 32, calls=None, **changes):
    def trainer(report_path, name, sample, version):
        if calls is not None:
            calls.append((report_path, name, sample, version))
        client.add(run_id, name, run_params_of(check, **changes))
        return run_id
    return trainer


def attempt(check, dag_run_id="manual__0"):
    """Intent file of an earlier attempt, as retrain_step writes it before training."""
    return steps._new_attempt(check, dag_run_id=dag_run_id, logical_date="2026-12-19T00:00",
                              try_number=1)


def test_retrain_trains_once_and_reuses_the_finished_run(drift_check):
    client, calls = RunClient(), []
    trainer = trainer_for(client, drift_check, calls=calls)
    first = steps.retrain_step(drift_check, dag_run_id="manual__1", logical_date="2026-12-19T00:00",
                               try_number=1, client=client, trainer=trainer)
    assert first["run_id"] == "a" * 32 and first["reused"] is False
    (report_path, name, sample, version), = calls
    assert (report_path, sample, version) == (drift_check["report_path"], "current",
                                              drift_check["data_version"])
    assert name == f"{steps.run_name(drift_check['cycle_id'])}__{first['attempt_id']}"
    intent = json.loads((steps._cycle_dir(drift_check) / "attempts" /
                         f"{first['attempt_id']}.json").read_text(encoding="utf-8"))
    assert intent["dag_run_id"] == "manual__1" and intent["run_name"] == name
    tags = client.runs["a" * 32].data.tags
    assert tags["airflow.run_id"] == "manual__1" and tags["pipeline.cycle_id"] == drift_check["cycle_id"]
    assert tags["pipeline.attempt_id"] == first["attempt_id"] and "pipeline.reused_by" not in tags
    # Lost XCom, retry, Clear or a new DagRun for the same date: no second training.
    again = steps.retrain_step(drift_check, dag_run_id="manual__2", logical_date="x",
                               client=client, trainer=trainer)
    assert again["run_id"] == "a" * 32 and again["reused"] is True and len(calls) == 1
    assert again["trained_by_dag_run"] == "manual__1"
    assert client.runs["a" * 32].data.tags["airflow.run_id"] == "manual__1"


def test_lost_result_keeps_the_origin_of_the_training(drift_check):
    """I5-05: the run finished, the task died before tagging and returning its ID."""
    client = RunClient()
    trained = trainer_for(client, drift_check)

    def dying(*args, **kwargs):
        trained(*args, **kwargs)
        raise RuntimeError("task killed before XCom")

    with pytest.raises(RuntimeError, match="killed"):
        steps.retrain_step(drift_check, dag_run_id="manual__1", logical_date="2026-12-19T00:00",
                           try_number=1, client=client, trainer=dying)
    assert "airflow.run_id" not in client.runs["a" * 32].data.tags
    for recovering in ("manual__2", "manual__3"):
        result = steps.retrain_step(drift_check, dag_run_id=recovering, logical_date="x",
                                    try_number=2, client=client, trainer=pytest.fail)
        assert result["reused"] is True and result["trained_by_dag_run"] == "manual__1"
    tags = client.runs["a" * 32].data.tags
    assert tags["airflow.run_id"] == "manual__1" and tags["pipeline.training_try"] == "1"
    assert tags["airflow.logical_date"] == "2026-12-19T00:00"
    assert [entry["dag_run_id"] for entry in json.loads(tags["pipeline.reused_by"])] == [
        "manual__2", "manual__3"]


def test_origin_tags_that_contradict_the_intent_are_refused(drift_check):
    client = RunClient()
    intent = attempt(drift_check, dag_run_id="manual__1")
    client.add("a" * 32, intent["run_name"], run_params_of(drift_check),
               tags={"airflow.run_id": "manual__9"})
    with pytest.raises(steps.CandidateRunError, match="contradict"):
        steps.retrain_step(drift_check, dag_run_id="manual__2", logical_date="x", client=client,
                           trainer=pytest.fail)


def test_retrain_ignores_interrupted_attempts(drift_check):
    client = RunClient()
    for run_id, status in (("b" * 32, "RUNNING"), ("c" * 32, "FAILED")):
        client.add(run_id, attempt(drift_check)["run_name"], run_params_of(drift_check), status=status)
    result = steps.retrain_step(drift_check, dag_run_id="r", logical_date="d", client=client,
                                trainer=trainer_for(client, drift_check, run_id="d" * 32))
    assert result["run_id"] == "d" * 32 and result["reused"] is False


def test_retrain_refuses_ambiguous_or_foreign_runs(drift_check):
    client = RunClient()
    for run_id in ("a" * 32, "b" * 32):
        client.add(run_id, attempt(drift_check)["run_name"], run_params_of(drift_check))
    with pytest.raises(steps.CandidateRunError, match="Several finished runs"):
        steps.retrain_step(drift_check, dag_run_id="r", logical_date="d", client=client,
                           trainer=pytest.fail)
    client = RunClient()
    client.add("a" * 32, attempt(drift_check)["run_name"],
               run_params_of(drift_check, scenario="age_shift"))
    with pytest.raises(steps.CandidateRunError, match="trained on"):
        steps.retrain_step(drift_check, dag_run_id="r", logical_date="d", client=client,
                           trainer=pytest.fail)
    # A run with the cycle name but without a recorded attempt has no provable origin.
    for name in (steps.run_name(drift_check["cycle_id"]),
                 steps.run_name(drift_check["cycle_id"]) + "__" + "0" * 12):
        client = RunClient()
        client.add("a" * 32, name, run_params_of(drift_check))
        with pytest.raises(steps.CandidateRunError, match="origin cannot be proven|intent"):
            steps.retrain_step(drift_check, dag_run_id="r", logical_date="d", client=client,
                               trainer=pytest.fail)


def test_retrain_reuses_a_run_trained_on_an_earlier_snapshot(raw, tmp_path, drift_check):
    """I5-01: a new check_drift of the same cycle publishes an equivalent snapshot."""
    client = RunClient()
    steps.retrain_step(drift_check, dag_run_id="manual__1", logical_date="d", client=client,
                       trainer=trainer_for(client, drift_check))
    prepared = prepare(raw, tmp_path, "class_balance", .7)
    later = steps.check_drift_step(prepared, scorer=lambda r, c, name: (
        np.linspace(0, .5, len(r)), np.linspace(.6, 1, len(c)), None))
    assert later["data_version"] != drift_check["data_version"]
    result = steps.retrain_step(later, dag_run_id="manual__2", logical_date="d", client=client,
                                trainer=pytest.fail)
    assert result["reused"] and result["training_data_version"] == drift_check["data_version"]
    assert steps.validate_check(drift_check) is drift_check  # the earlier DagRun still works


def test_retrain_refuses_missing_drift_or_changed_pointer(drift_check, check):
    with pytest.raises(ValueError, match="without drift"):
        steps.retrain_step(check, dag_run_id="r", logical_date="d", client=RunClient(),
                           trainer=pytest.fail)
    with pytest.raises(ValueError, match="not the snapshot"):
        steps.retrain_step(dict(drift_check, data_version="f" * 32), dag_run_id="r",
                           logical_date="d", client=RunClient(), trainer=pytest.fail)


@pytest.fixture
def registry(monkeypatch):
    """Stand-ins for the Issue 4 API, recording calls."""
    import src.registry as api

    state = SimpleNamespace(calls=[], production=[1], stage="Staging", decision="passed",
                            error=None, compared="1")

    def register_model(run_id, name, client=None):
        state.calls.append(("register", run_id))
        if state.error:
            raise state.error
        return 3

    def evaluate_candidate(version, report, data_version, name, client=None):
        state.calls.append(("gate", version, data_version))
        return dict(name=name, version=version, run_id="a" * 32, stage=state.stage,
                    gate_decision=state.decision, gate_reason="passed: f1 delta +0.1",
                    gate_reason_code="passed", gate_basis="measured_quality",
                    candidate_f1="0.8", production_f1="0.7",
                    compared_production_version=state.compared)

    def registry_state(name, client=None):
        return {"stages": {"Production": list(state.production)}}

    monkeypatch.setattr(api, "register_model", register_model)
    monkeypatch.setattr(api, "evaluate_candidate", evaluate_candidate)
    monkeypatch.setattr(api, "registry_state", registry_state)
    return state


@pytest.fixture
def candidate(drift_check):
    """MLflow stand-in holding the cycle's finished candidate and its retrain result."""
    client = RunClient()
    result = steps.retrain_step(drift_check, dag_run_id="manual__1", logical_date="d",
                                client=client, trainer=trainer_for(client, drift_check))
    return client, result


def test_evaluate_registers_and_gates_with_pinned_data(drift_check, registry, candidate):
    client, trained = candidate
    result = steps.evaluate_and_register(drift_check, trained, client=client)
    assert registry.calls == [("register", "a" * 32), ("gate", 3, drift_check["data_version"])]
    assert result["version"] == 3 and result["stage"] == result["gate_stage"] == "Staging"
    assert result["gate_reused"] is False and result["compared_production_version"] == 1
    assert result["production_version"] == 1 and result["comparison_is_current"] is True
    assert json.loads(json.dumps(result)) == result


def test_rejection_is_a_regular_outcome(drift_check, registry, candidate):
    registry.stage, registry.decision = "Archived", "rejected"
    result = steps.evaluate_and_register(drift_check, candidate[1], client=candidate[0])
    assert result["stage"] == result["gate_stage"] == "Archived"
    assert result["gate_decision"] == "rejected"


@pytest.fixture
def prepared_drift(raw, tmp_path, drift_check):
    """The prepare_data result of drift_check (prepare_data repeats with identical content)."""
    return prepare(raw, tmp_path, "class_balance", .7)


def test_stored_decision_is_not_shown_against_the_new_production(drift_check, registry, candidate,
                                                                 prepared_drift):
    """I5-04: rejected against version 1 earlier; Production is version 4 now."""
    client, trained = candidate
    registry.production, registry.stage, registry.decision = [4], "Archived", "rejected"
    client.versions["3"] = SimpleNamespace(tags={"gate_decision": "rejected"}, current_stage="Archived")
    result = steps.evaluate_and_register(drift_check, trained, client=client)
    assert result["gate_reused"] is True and result["gate_decision"] == "rejected"
    assert result["compared_production_version"] == 1 and result["production_version"] == 4
    assert result["comparison_is_current"] is False
    done = steps.summary(dag_run_id="manual__2", logical_date="d", prepared=prepared_drift,
                         check=drift_check, trained=trained, gated=result,
                         now=dict(production_version=4, candidate_stage="Archived"))
    assert done["gate_compared_production_version"] == 1
    assert done["current_production_version"] == 4 and done["score_production_version"] == 1
    assert done["gate_comparison_is_current"] is False and done["gate_decision_reused"] is True
    assert "production_version" not in done


def test_evaluate_propagates_unknown_registry_outcomes(drift_check, registry, candidate):
    from src.registry import OperationUnknown

    registry.error = OperationUnknown("Registration x was sent without a seen reply")
    with pytest.raises(OperationUnknown):
        steps.evaluate_and_register(drift_check, candidate[1], client=candidate[0])
    assert ("gate", 3, drift_check["data_version"]) not in registry.calls


def test_evaluate_detects_a_production_change(drift_check, registry, candidate, monkeypatch):
    import src.registry as api
    from src.registry import RegistryStateError

    original = api.evaluate_candidate

    def promoting(*args, **kwargs):
        registry.production = [3]
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "evaluate_candidate", promoting)
    with pytest.raises(RegistryStateError, match="never promotes"):
        steps.evaluate_and_register(drift_check, candidate[1], client=candidate[0])


@pytest.mark.parametrize("change", [dict(cycle_id="other"), dict(run_id="xyz"),
                                    dict(data_version="f" * 32)])
def test_evaluate_refuses_foreign_training_result(drift_check, registry, candidate, change):
    with pytest.raises(ValueError, match="does not belong"):
        steps.evaluate_and_register(drift_check, dict(candidate[1], **change), client=candidate[0])
    assert registry.calls == []


def foreign(client, check, kind):
    """Existing runs with a well-formed ID that are not the candidate of `check`."""
    name = attempt(check)["run_name"]
    params = run_params_of(check)
    run_id = "e" * 32
    if kind == "reference":  # model A or B: another name, trained on Reference
        client.add(run_id, "credit-default-reference",
                   dict(params, sample="reference", scenario="none", intensity="0.0"))
    elif kind == "other_cycle":
        client.add(run_id, steps.run_name("2026-12-18_class_balance_000000000000") + "__" + "1" * 12,
                   params)
    elif kind == "other_scenario":
        client.add(run_id, name, dict(params, scenario="age_shift"))
    elif kind == "other_intensity":
        client.add(run_id, name, dict(params, intensity="0.8"))
    elif kind == "other_data":
        client.add(run_id, name, dict(params, sha256="0" * 64))
    elif kind == "other_version":
        client.add(run_id, name, dict(params, version="0" * 32))
    elif kind in ("FAILED", "RUNNING", "KILLED"):
        client.add(run_id, name, params, status=kind)
    elif kind == "deleted":
        client.add(run_id, name, params, stage="deleted")
    elif kind == "other_experiment":
        client.add(run_id, name, params, experiment="8")
    elif kind == "child":
        client.add(run_id, name, params, tags={"mlflow.parentRunId": "a" * 32})
    elif kind == "no_model":
        client.add(run_id, name, params, artifacts=())
    elif kind == "no_intent":
        client.add(run_id, steps.run_name(check["cycle_id"]) + "__" + "2" * 12, params)
    elif kind == "tagged_elsewhere":
        client.add(run_id, name, params, tags={"pipeline.cycle_id": "another"})
    return run_id


@pytest.mark.parametrize("kind", ["reference", "other_cycle", "other_scenario", "other_intensity",
                                  "other_data", "other_version", "FAILED", "RUNNING", "KILLED",
                                  "deleted", "other_experiment", "child", "no_model", "no_intent",
                                  "tagged_elsewhere"])
def test_evaluate_refuses_a_foreign_run_before_any_registry_write(drift_check, registry,
                                                                  candidate, kind):
    """I5-02: only run_id of a correct retrain result is replaced."""
    client, trained = candidate
    run_id = foreign(client, drift_check, kind)
    with pytest.raises(steps.CandidateRunError):
        steps.evaluate_and_register(drift_check, dict(trained, run_id=run_id), client=client)
    assert registry.calls == []
    with pytest.raises(LookupError):  # a well-formed ID of no run at all
        steps.evaluate_and_register(drift_check, dict(trained, run_id="9" * 32), client=client)
    assert registry.calls == []


def test_summary_of_both_branches(raw, tmp_path, check, drift_check, candidate, prepared_drift):
    prepared = prepare(raw, tmp_path)
    skipped = steps.summary(dag_run_id="manual__1", logical_date="2026-12-19", prepared=prepared,
                            check=check, trained=None, gated=None,
                            now=dict(production_version=1, candidate_stage=None))
    assert skipped["retraining"].startswith("skipped") and skipped["model_version"] is None
    assert skipped["current_production_version"] == 1
    trained = candidate[1]
    gated = dict(name=steps.MODEL_NAME, version=3, run_id=trained["run_id"],  # as evaluate returns
                 gate_decision="passed", gate_reason="passed",
                 stage="Staging", gate_stage="Staging", gate_reused=False,
                 compared_production_version=1, production_version=1)
    done = steps.summary(dag_run_id="manual__2", logical_date="2026-12-19", prepared=prepared_drift,
                         check=drift_check, trained=trained, gated=gated,
                         now=dict(production_version=1, candidate_stage="Staging"))
    assert (done["mlflow_run_id"], done["model_version"], done["model_stage"]) == ("a" * 32, 3, "Staging")
    assert done["trained_by_dag_run"] == "manual__1" and done["gate_comparison_is_current"] is True
    assert done["report_sha256"] == drift_check["report_sha256"]
    with pytest.raises(ValueError, match="missing"):
        steps.summary(dag_run_id="r", logical_date="d", prepared=prepared_drift, check=drift_check,
                      trained=None, gated=None)
    with pytest.raises(ValueError, match="without drift"):
        steps.summary(dag_run_id="r", logical_date="d", prepared=prepared, check=check,
                      trained=trained, gated=gated)
    with pytest.raises(ValueError, match="gate result of another run"):
        steps.summary(dag_run_id="r", logical_date="d", prepared=prepared_drift, check=drift_check,
                      trained=trained, gated=dict(gated, run_id="b" * 32))


def test_registry_now_reads_the_current_state(monkeypatch):
    import src.registry as api

    monkeypatch.setattr(api, "registry_state",
                        lambda name, client=None: {"stages": {"Production": [4]}})
    client = SimpleNamespace(get_model_version=lambda name, v: SimpleNamespace(current_stage="Archived"))
    assert steps.registry_now(version=3, client=client) == dict(production_version=4,
                                                               candidate_stage="Archived")
    monkeypatch.setattr(api, "registry_state",
                        lambda name, client=None: {"stages": {"Production": []}})
    assert steps.registry_now(client=client) == dict(production_version=None, candidate_stage=None)


def test_production_scores_without_production(monkeypatch):
    import src.registry as api

    monkeypatch.setattr(api, "registry_state",
                        lambda name, client=None: {"stages": {"Production": []}})
    assert steps.production_scores(None, None, client=object()) == (None, None, None)


def test_production_scores_pin_the_production_version(monkeypatch):
    import src.registry as api
    from tests.registry_support import credit_frame

    monkeypatch.setattr(api, "registry_state",
                        lambda name, client=None: {"stages": {"Production": [4]}})
    client = SimpleNamespace(get_model_version=lambda name, v: SimpleNamespace(version=v,
                                                                              run_id="p" * 32))
    loaded = []

    def loader(uri):
        loaded.append(uri)
        return ScoreModel()

    frame = credit_frame(50)
    ref, cur, model = steps.production_scores(frame, frame, client=client, loader=loader)
    assert loaded == ["models:/credit-default-model/4"]
    assert model == dict(name="credit-default-model", version=4, run_id="p" * 32)
    assert len(ref) == len(cur) == 50 and ((ref >= 0) & (ref <= 1)).all()


# --- Round 2: I5-03 (decision vs stored PSI, derived results, one cycle) -------------------


def rewrite(check, change):
    """Edit the snapshot report in place and pin the new bytes: report, SHA-256 and XCom agree."""
    path = Path(check["report_path"])
    report = json.loads(path.read_bytes())
    change(report)
    path.write_bytes(steps._json(report))
    return dict(check, report_sha256=steps.sha256(path.read_bytes()))


def flip(report):
    report["drift"] = not report["drift"]


@pytest.mark.parametrize("which", ["check", "drift_check"])
def test_flipped_decision_is_refused_although_report_and_xcom_agree(request, which):
    original = request.getfixturevalue(which)
    flipped = rewrite(original, flip)
    flipped["drift"] = not original["drift"]
    for call in (steps.branch_on_drift, steps.validate_check):
        with pytest.raises(ValueError, match=r"decision \(drift\)"):
            call(flipped)
    # the review case: none (score PSI below the threshold) turned into drift -> retrain
    calls, client = [], RunClient()
    with pytest.raises(ValueError, match=r"decision \(drift\)"):
        steps.retrain_step(flipped, dag_run_id="manual__1", logical_date="d", client=client,
                           trainer=trainer_for(client, flipped, calls=calls))
    assert calls == [] and client.tags_set == []
    assert not (Path(original["report_path"]).parents[3] / steps.ATTEMPTS).exists()


@pytest.mark.parametrize("change", [
    lambda r: r.update(reasons=["criteria_not_met"]),
    lambda r: r.update(significant_keys=[]),
    lambda r: r.update(score=dict(r["score"], level="none")),
    lambda r: min(r["features"].values(), key=lambda f: f["psi"]).update(level="significant"),
    lambda r: r.update(thresholds=dict(r["thresholds"], significant=0.9)),
])
def test_decision_details_must_follow_the_stored_psi(drift_check, change):
    edited = rewrite(drift_check, change)
    with pytest.raises(ValueError, match="decision"):
        steps.validate_check(edited)


@pytest.mark.parametrize("key, value", [
    ("score_model", dict(name="credit-default-model", version=99, run_id="r" * 32)),
    ("reasons", ["key_features"]), ("score_psi", 0.01), ("max_feature_psi", 0.0),
    ("significant_keys", ["PAY_0"]), ("target_psi", 0.5),
])
def test_results_copied_from_the_report_must_equal_it(drift_check, key, value):
    with pytest.raises(ValueError, match=f"result {key}"):
        steps.validate_check(dict(drift_check, **{key: value}))
    with pytest.raises(ValueError, match=f"result {key}"):
        steps.summary(dag_run_id="r", logical_date="d", prepared={}, check=dict(
            drift_check, **{key: value}), trained=None, gated=None)


def test_psi_of_the_result_must_equal_the_report(drift_check):
    psi = dict(drift_check["psi"], AGE=drift_check["psi"]["AGE"] + 0.5)
    with pytest.raises(ValueError, match="result psi"):
        steps.validate_check(dict(drift_check, psi=psi))


def test_summary_refuses_results_of_two_cycles(raw, tmp_path, drift_check, candidate,
                                               prepared_drift):
    """The review case: prepare_data of intensity 0.7 with the results of intensity 0.8."""
    other = prepare(raw, tmp_path, "class_balance", .8)
    gated = dict(name=steps.MODEL_NAME, version=3, run_id=candidate[1]["run_id"],
                 gate_decision="passed", gate_reason="passed", gate_stage="Staging",
                 stage="Staging")
    with pytest.raises(ValueError, match="another cycle"):
        steps.summary(dag_run_id="r", logical_date="d", prepared=other, check=drift_check,
                      trained=candidate[1], gated=gated)
    for wrong in (dict(candidate[1], cycle_id="other"), dict(candidate[1], data_version="0" * 32),
                  dict(candidate[1], report_path="/elsewhere.json")):
        with pytest.raises(ValueError, match="do not belong to this cycle"):
            steps.summary(dag_run_id="r", logical_date="d", prepared=prepared_drift,
                          check=drift_check, trained=wrong, gated=dict(gated, run_id=wrong["run_id"]))
    for bad in (dict(gated, version="x"), dict(gated, gate_decision="maybe"),
                dict(gated, gate_stage="Production"), {k: v for k, v in gated.items() if k != "name"}):
        with pytest.raises(ValueError, match=r"\['gate result'\]"):
            steps.summary(dag_run_id="r", logical_date="d", prepared=prepared_drift,
                          check=drift_check, trained=candidate[1], gated=bad)
    done = steps.summary(dag_run_id="r", logical_date="d", prepared=prepared_drift,
                         check=drift_check, trained=candidate[1], gated=gated)
    assert done["intensity"] == .7 and done["model_version"] == 3


def test_repeated_cycle_with_a_new_snapshot_keeps_passing(raw, tmp_path, drift_check, registry):
    """A historical repeat: a new check_drift publishes a new snapshot of identical content;
    the run trained on the first snapshot is accepted, and the new snapshot is consistent."""
    client = RunClient()
    trained = steps.retrain_step(drift_check, dag_run_id="manual__1", logical_date="d",
                                 client=client, trainer=trainer_for(client, drift_check))
    prepared = prepare(raw, tmp_path, "class_balance", .7)

    def scorer(reference, current, name):
        return (np.linspace(0, .5, len(reference)), np.linspace(.6, 1, len(current)),
                dict(name=name, version=1, run_id="r" * 32))

    again = steps.check_drift_step(prepared, scorer=scorer)
    assert again["data_version"] != drift_check["data_version"]
    repeat = steps.retrain_step(again, dag_run_id="manual__2", logical_date="d", client=client,
                                trainer=None)
    assert repeat["run_id"] == trained["run_id"] and repeat["reused"] is True
    assert repeat["training_data_version"] == drift_check["data_version"]
    result = steps.evaluate_and_register(again, repeat, client=client)
    assert result["version"] == 3
    done = steps.summary(dag_run_id="manual__2", logical_date="d", prepared=prepared,
                         check=again, trained=repeat, gated=result)
    assert done["trained_by_dag_run"] == "manual__1"


# --- Round 2: I5-05 (one origin check of a candidate, recovery and registration) -----------


def edit_intent(trained, check, change):
    path = Path(check["report_path"]).parents[3] / steps.ATTEMPTS / f"{trained['attempt_id']}.json"
    if change is None:
        path.unlink()
        return
    intent = json.loads(path.read_bytes())
    change(intent)
    path.write_bytes(steps._json(intent))


def other_snapshot(raw, tmp_path):
    """A second snapshot of the same cycle (identical splits, another version)."""
    def scorer(reference, current, name):
        return (np.linspace(0, .5, len(reference)), np.linspace(.6, 1, len(current)),
                dict(name=name, version=1, run_id="r" * 32))

    return steps.check_drift_step(prepare(raw, tmp_path, "class_balance", .7), scorer=scorer)


@pytest.mark.parametrize("case", ["dag_run_id", "report_sha256", "report_path", "snapshot_edit",
                                  "snapshot_csv", "no_intent", "try_number", "extra_field",
                                  "logical_date"])
def test_one_origin_check_for_recovery_and_registration(raw, tmp_path, drift_check, registry,
                                                        candidate, case):
    """The review cases: an intent changed after training is refused by retrain (recovery)
    and by evaluate_and_register, before any registry write."""
    client, trained = candidate
    intent_path = (Path(drift_check["report_path"]).parents[3] / steps.ATTEMPTS
                   / f"{trained['attempt_id']}.json")
    original = json.loads(intent_path.read_bytes())
    snapshot = Path(original["report_path"])
    if case == "dag_run_id":
        edit_intent(trained, drift_check, lambda i: i.update(dag_run_id="other-origin"))
    elif case == "report_sha256":
        edit_intent(trained, drift_check, lambda i: i.update(report_sha256="0" * 64))
    elif case == "report_path":
        later = other_snapshot(raw, tmp_path)
        edit_intent(trained, drift_check, lambda i: i.update(report_path=later["report_path"]))
    elif case == "snapshot_edit":  # bytes of the original snapshot changed, SHA re-pinned
        report = json.loads(snapshot.read_bytes())
        report["intensity"] = 0.8
        snapshot.write_bytes(steps._json(report))
        edit_intent(trained, drift_check,
                    lambda i: i.update(report_sha256=steps.sha256(snapshot.read_bytes())))
    elif case == "snapshot_csv":
        csv = snapshot.parent.parent / "data" / "processed" / original["data_version"] / "current.csv"
        csv.write_bytes(csv.read_bytes() + b"\n")
    elif case == "no_intent":
        edit_intent(trained, drift_check, None)
    elif case == "try_number":
        edit_intent(trained, drift_check, lambda i: i.update(try_number=7))
    elif case == "extra_field":
        edit_intent(trained, drift_check, lambda i: i.update(note="added"))
    elif case == "logical_date":
        edit_intent(trained, drift_check, lambda i: i.update(logical_date="2026-01-01"))
    target = drift_check
    if case in ("snapshot_edit", "snapshot_csv"):  # the original snapshot is no longer the check
        target = other_snapshot(raw, tmp_path)
    for call in (lambda: steps.retrain_step(target, dag_run_id="manual__9", logical_date="d",
                                            client=client, trainer=None),
                 lambda: steps.evaluate_and_register(target, dict(
                     trained, data_version=target["data_version"],
                     report_path=target["report_path"]), client=client)):
        with pytest.raises(steps.CandidateRunError):
            call()
    assert registry.calls == []


def test_missing_origin_tags_are_refused_before_registration(drift_check, registry, candidate):
    client, trained = candidate
    del client.runs[trained["run_id"]].data.tags["airflow.run_id"]
    with pytest.raises(steps.CandidateRunError, match="missing"):
        steps.evaluate_and_register(drift_check, trained, client=client)
    assert registry.calls == []
    # recovery writes the missing tag from the intent; registration then proceeds
    again = steps.retrain_step(drift_check, dag_run_id="manual__2", logical_date="d",
                               client=client, trainer=None)
    assert client.runs[trained["run_id"]].data.tags["airflow.run_id"] == "manual__1"
    assert steps.evaluate_and_register(drift_check, again, client=client)["version"] == 3


def test_retrain_result_must_match_the_intent(drift_check, registry, candidate):
    client, trained = candidate
    for key, value in (("attempt_id", "0" * 12), ("trained_by_dag_run", "other"),
                       ("training_data_version", "0" * 32)):
        with pytest.raises(steps.CandidateRunError, match="contradicts the training intent"):
            steps.evaluate_and_register(drift_check, dict(trained, **{key: value}), client=client)
    assert registry.calls == []


def test_recovery_from_another_dagrun_and_repeated_recovery(drift_check, registry, candidate):
    """A lost XCom: other DagRuns of the same cycle find the run, keep its origin, register once."""
    client, trained = candidate
    first = steps.retrain_step(drift_check, dag_run_id="manual__2", logical_date="d",
                               client=client, trainer=None)
    second = steps.retrain_step(drift_check, dag_run_id="manual__3", logical_date="d",
                                client=client, trainer=None)
    assert first["run_id"] == second["run_id"] == trained["run_id"]
    assert first["trained_by_dag_run"] == second["trained_by_dag_run"] == "manual__1"
    tags = client.runs[trained["run_id"]].data.tags
    assert [e["dag_run_id"] for e in json.loads(tags["pipeline.reused_by"])] == ["manual__2",
                                                                                 "manual__3"]
    for result in (first, second):
        assert steps.evaluate_and_register(drift_check, result, client=client)["version"] == 3
