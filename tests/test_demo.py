"""Unit tests of the end-to-end driver src.demo: raw data check, DagRun and decision checks,
the gap between design and traffic and an invalid A/B attempt."""

import io
import json
import zipfile
from datetime import datetime, timedelta, timezone

import pytest

import src.demo.__main__ as demo
from src.demo.__main__ import (CYCLES, DemoError, check_cycle, check_decision, ensure_raw,
                               sha256)

NAME = "default of credit card clients.xls"
CONTENT = b"original workbook bytes"


def archive(members: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def test_existing_raw_file_is_checked_not_downloaded(tmp_path):
    path = tmp_path / NAME
    path.write_bytes(CONTENT)

    def fetch(url):
        raise AssertionError("no download for an existing file")

    found = ensure_raw(path, expected=sha256(CONTENT), fetch=fetch)
    assert found == dict(path=path.as_posix(), sha256=sha256(CONTENT), downloaded=False)


def test_existing_raw_file_with_other_content_is_refused(tmp_path):
    path = tmp_path / NAME
    path.write_bytes(b"edited")
    with pytest.raises(DemoError, match="not the original UCI file"):
        ensure_raw(path, expected=sha256(CONTENT), fetch=None)
    assert path.read_bytes() == b"edited"


def test_download_extracts_the_workbook_after_the_checksum(tmp_path):
    path = tmp_path / "raw" / NAME
    bundle = archive({NAME: CONTENT, "other.txt": b"x"})
    found = ensure_raw(path, url="https://example.invalid/a.zip", expected=sha256(CONTENT),
                       fetch=lambda url: bundle)
    assert path.read_bytes() == CONTENT
    assert found["downloaded"] and found["archive_sha256"] == sha256(bundle)
    assert not list(path.parent.glob("*.part"))


@pytest.mark.parametrize("bundle, message", [
    (archive({NAME: b"tampered"}), "nothing was written"),
    (archive({"another.xls": CONTENT}), "not the expected archive"),
    (b"not a zip", "not the expected archive"),
])
def test_bad_download_writes_nothing(tmp_path, bundle, message):
    path = tmp_path / NAME
    with pytest.raises(DemoError, match=message):
        ensure_raw(path, expected=sha256(CONTENT), fetch=lambda url: bundle)
    assert not path.exists() and not list(tmp_path.iterdir())


def test_unreachable_source_names_the_alternative(tmp_path):
    def fetch(url):
        raise OSError("no route")

    with pytest.raises(DemoError, match="put the original file"):
        ensure_raw(tmp_path / NAME, expected=sha256(CONTENT), fetch=fetch)


SNAP = dict(registry={"Production": [1], "Staging": [], "Archived": [], "None": []},
            versions=[1], training_runs=["a"])


def dag_run(step, **change):
    drift = step == "s2"
    tasks = dict(guard_start="success", prepare_data="success", check_drift="success",
                 branch_on_drift="success", notify="success", guard_finish="success",
                 retrain="success" if drift else "skipped",
                 evaluate_and_register="success" if drift else "skipped",
                 skip_retraining="skipped" if drift else "success")
    tasks.update(change.pop("tasks", {}))
    notify = dict(drift=drift, scenario=CYCLES[step]["scenario"],
                  intensity=float(CYCLES[step]["intensity"]), model_version=2 if drift else None,
                  mlflow_run_id="b" if drift else None)
    notify.update(change.pop("notify", {}))
    return dict(dict(state="success", tasks=tasks, notify=notify), **change)


def after(**change):
    found = {k: v for k, v in SNAP.items()}
    found.update(change)
    return found


def test_no_drift_cycle_passes():
    assert check_cycle("s1", dag_run("s1"), SNAP, after()) == []


def test_drift_cycle_passes_with_one_new_version_and_run():
    assert check_cycle("s2", dag_run("s2"), SNAP, after(versions=[1, 2],
                                                        training_runs=["a", "b"])) == []


@pytest.mark.parametrize("step, run, later, expected", [
    ("s1", dag_run("s1", state="failed"), after(), "DagRun state failed"),
    ("s1", dag_run("s1", notify=dict(drift=True)), after(), "drift True, expected False"),
    ("s1", dag_run("s1", tasks=dict(retrain="success")), after(), "retrain is success"),
    ("s1", dag_run("s1"), after(versions=[1, 2]), "without drift"),
    ("s1", dag_run("s1"), after(training_runs=["a", "x"]), "without drift"),
    ("s1", dag_run("s1", notify=dict(scenario="age_shift")), after(), "scenario age_shift"),
    ("s2", dag_run("s2", tasks=dict(skip_retraining="success")), after(versions=[1, 2],
     training_runs=["a", "b"]), "skip_retraining is success"),
    ("s2", dag_run("s2"), after(versions=[1, 2, 3], training_runs=["a", "b"]),
     "new versions [2, 3]"),
    ("s2", dag_run("s2"), after(versions=[1, 2], training_runs=["a", "b"],
     registry={"Production": [2], "Staging": [], "Archived": [1], "None": []}),
     "Production changed"),
])
def test_cycle_deviations_are_reported(step, run, later, expected):
    assert any(expected in problem for problem in check_cycle(step, run, SNAP, later))


@pytest.mark.parametrize("decision, stages", [
    ("reject", {"Production": [1], "Staging": [], "Archived": [2], "None": []}),
    ("promote", {"Production": [2], "Staging": [], "Archived": [1], "None": []}),
])
def test_stages_follow_the_decision(decision, stages):
    assert check_decision(decision, 1, 2, stages) == []


@pytest.mark.parametrize("decision, stages", [
    ("reject", {"Production": [1], "Staging": [2], "Archived": [], "None": []}),
    ("reject", {"Production": [2], "Staging": [], "Archived": [1], "None": []}),
    ("promote", {"Production": [1], "Staging": [], "Archived": [2], "None": []}),
])
def test_stages_against_the_decision_are_reported(decision, stages):
    assert check_decision(decision, 1, 2, stages)


def test_traffic_waits_the_gap_after_a_fresh_design(monkeypatch):
    slept = []
    monkeypatch.setattr(demo.time, "sleep", slept.append)
    demo.wait_after(datetime.now(timezone.utc), 90)
    assert len(slept) == 1 and 85 < slept[0] <= 90


def test_no_wait_long_after_the_design(monkeypatch):
    slept = []
    monkeypatch.setattr(demo.time, "sleep", slept.append)
    demo.wait_after(datetime.now(timezone.utc) - timedelta(seconds=300), 90)
    assert slept == []


def test_invalid_attempt_is_recorded_and_its_checks_kept_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DEMO", tmp_path / "demo")
    out = tmp_path / "ab-analysis" / "e2e-x"
    out.mkdir(parents=True)
    checks = dict(status="invalid", checks=[dict(name="design_fixed_before_traffic",
                                                 passed=False, detail="d"),
                                            dict(name="variants_known", passed=True)])
    (out / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
    record = dict(experiment_id="e2e-x", simulation=dict(simulation_id="0123456789abcdef"))
    demo._invalid_attempt(record, out)
    assert "simulation" not in record
    attempt = record["invalid_attempts"][0]
    assert attempt["failed"] == ["design_fixed_before_traffic"]
    assert attempt["simulation"]["simulation_id"] == "0123456789abcdef"
    kept = tmp_path / "ab-analysis" / "e2e-x-invalid-0123456789ab" / "checks.json"
    assert json.loads(kept.read_text(encoding="utf-8")) == checks
    assert not (out / "checks.json").exists()
    assert demo.read("s3_ab") == record
