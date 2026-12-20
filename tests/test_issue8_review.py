"""Regression coverage for independent experiment reports and completed demo steps."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as Record

import pytest

import src.demo.__main__ as demo
from src.analysis import __main__ as cli
from src.analysis import design as ab_design
from test_ab_analysis import (approved, cli_apply, design_for, measured,  # noqa: F401
                              registry, simulate, stand, write_design)
from test_demo import SNAP, after, dag_run


@pytest.mark.parametrize("rows,enough", [(300, False), (12000, True)])
def test_plan_describes_its_own_split(rows, enough):
    design = design_for({"dataset": {"version": "v", "sha256": {"ab": "a"}}}, rows=rows)
    plan = design["design_history"]
    split = design["routing"]["expected_per_group"]
    assert plan["initial_sample_size"]["sufficient"] is enough
    text = design["mde_rationale"]
    assert f"A {split['A']}, B {split['B']}" in text
    assert f"{plan['sensitivity']['detectable']['mde_ci']:.5f}" in text
    assert ("объёма достаточно" in text) is enough
    assert "Issue 6" not in str(design["notes"])


def test_old_design_requires_matching_training_evidence(tmp_path):
    b = dict(version=2, run_id="b", training={"data_version": "v"})
    design = {"model_b": b}
    path = tmp_path / "ab_design.json"
    assert not cli._training_b(design, path, None)
    s2 = tmp_path / "s2.json"
    params = dict(scenario="class_balance", intensity="0.7")
    for run_id in ("other", "b"):
        s2.write_text(json.dumps(dict(model_b=dict(b, run_id=run_id, params=params))))
        assert cli._training_b(design, path, None) == (params if run_id == "b" else {})
    report = tmp_path / "drift.json"
    report.write_text(json.dumps(dict(dataset=dict(version="foreign"), **params)))
    with pytest.raises(ab_design.DesignError):
        cli._training_b(design, path, report)


@pytest.mark.parametrize("scenario,intensity,legacy",
                         [("limit_shift", "0.35", False), ("class_balance", "0.7", True)])
def test_report_at_artifact_upload_and_after_apply(stand, registry, scenario, intensity, legacy):
    simulate(stand)
    path = write_design(stand)
    design = json.loads(path.read_bytes())
    b = design["model_b"]
    if legacy:
        design["mde_rationale"] = "A 4 534, B 4 466 under a different salt"
        design["notes"] = ["Obsolete experiment"]
        record = dict(b, params=dict(scenario=scenario, intensity=intensity))
        path.with_name("s2.json").write_text(json.dumps(dict(model_b=record)))
    else:
        b["training"].update(scenario=scenario, intensity=intensity)
    original = json.dumps(design).encode()
    path.write_bytes(original)
    uploaded = []
    registry.log_artifacts = lambda rid, directory: uploaded.append(
        (Path(directory) / "ab_report.md").read_text(encoding="utf-8"))
    assert cli_apply(stand, registry, ["--design", str(path)]) == (0, 1, 1)
    final = (stand.tmp / "out" / "ab_report.md").read_text(encoding="utf-8")
    assert len(uploaded) == 1 and "`compute`" in uploaded[0] and "`apply`" in final
    for report in [uploaded[0], final]:
        assert path.as_posix() in report
        assert scenario in report and f"интенсивность {intensity}" in report
        assert ("limit_shift" in report) != legacy
        assert ("Исправление пояснений" in report) == legacy
        assert "4 534" not in report and "Obsolete experiment" not in report
    assert path.read_bytes() == original


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DEMO", tmp_path / "demo")
    a, b = dict(version=1, run_id="a"), dict(version=2, run_id="b")
    demo.write("s0_init", dict(done=True, model_a=a, run_id="a"))
    runs = {}
    for step in ("s1", "s2"):
        run = dag_run(step, run_id=step)
        run["notify"].update(dag_run_id=step, gate_stage="Staging" if step == "s2" else None)
        runs[step] = run
        end = after(versions=[1, 2], training_runs=["a", "b"]) if step == "s2" else SNAP
        demo.write(step, dict(done=True, run=run, dag_run_id=step, before=SNAP, after=end,
                              model_b=b if step == "s2" else None))
    params = dict(model_name="model", model_a_version="1", model_b_version="2",
                  model_a_run_id="a", model_b_run_id="b", design_sha256="hash", simulation_id="sim")
    tags = dict(ab_experiment_id="exp", ab_results_sha256="res", ab_decision="reject")
    models = {n: Record(**m, tags=dict(tags, ab_run_id="run", ab_design_sha256="hash"))
              for n, m in enumerate((a, b), 1)}
    run = Record(info=Record(run_id="run", status="FINISHED", lifecycle_stage="active"),
                 data=Record(params=params, tags=dict(tags, ab_application="applied")))
    client = Record(get_model_version=lambda name, n: models[int(n)], get_run=lambda rid: run)
    state = dict(name="model", stages=dict(Production=[1], Staging=[], Archived=[2]),
                 aliases=dict(champion=1), pending_operation=None)
    analysis = dict(mode="apply", decision="reject", experiment_id="exp", results_sha256="res",
                    stages=state["stages"], run_id="run")
    demo.write("s3_ab", dict(done=True, analysis=analysis, registry=state["stages"],
                             experiment_id="exp", design_sha256="hash",
                             simulation=dict(simulation_id="sim")))
    monkeypatch.setattr(demo, "_dag_run", runs.get)
    monkeypatch.setattr(demo, "_client", lambda: client)
    monkeypatch.setattr(demo, "_stages", lambda c: state)
    monkeypatch.setattr(demo, "services", lambda url: {})
    monkeypatch.setattr(demo, "reload_router", lambda *args: {})
    for name in ("_module", "_airflow", "_call", "ensure_raw"):
        monkeypatch.setattr(demo, name, lambda *args: pytest.fail("unexpected new work"))
    return runs, state, models, run


@pytest.mark.parametrize("decision", ["reject", "promote"])
def test_repeat_after_s3_checks_final_state_without_reapplying(saved, decision):
    runs, state, models, run = saved
    s3 = demo.read("s3_ab")
    if decision == "promote":
        state["stages"].update(Production=[2], Archived=[1])
        state["aliases"]["champion"] = 2
        for obj in [run.data, *models.values()]:
            obj.tags["ab_decision"] = decision
        s3["registry"] = state["stages"]
        s3["analysis"].update(decision=decision, stages=state["stages"])
        demo.write("s3_ab", s3)
    before = deepcopy(saved)
    for step in demo.STEPS:
        assert demo.main([step]) == 0
    summary = demo.read("summary")
    assert summary["s3"]["registry"] == state["stages"]
    assert summary["s3"]["aliases"] == state["aliases"]
    assert summary["s0"]["stage"] == ("Production" if decision == "reject" else "Archived")
    assert saved == before


@pytest.mark.parametrize("problem", ["no_dag", "wrong_id", "failed", "no_models", "foreign_a",
                                     "foreign_b", "staging", "alias", "missing_tag",
                                     "wrong_run", "not_applied", "deleted", "missing_result"])
def test_each_entry_point_refuses_stale_records(saved, problem):
    runs, state, models, run = saved
    if problem == "missing_result":
        demo.write("s3_ab", dict(done=True))
    else:
        actions = {
            "no_dag": runs.clear,
            "wrong_id": lambda: runs["s1"].update(run_id="other"),
            "failed": lambda: runs["s2"].update(state="failed"),
            "no_models": models.clear,
            "foreign_a": lambda: setattr(models[1], "run_id", "other"),
            "foreign_b": lambda: setattr(models[2], "run_id", "other"),
            "staging": lambda: state["stages"].update(Archived=[], Staging=[2]),
            "alias": lambda: state["aliases"].update(champion=2),
            "missing_tag": lambda: models[1].tags.pop("ab_run_id"),
            "wrong_run": lambda: setattr(run.info, "run_id", "other"),
            "not_applied": lambda: run.data.tags.update(ab_application="not_applied"),
            "deleted": lambda: setattr(run.info, "lifecycle_stage", "deleted"),
        }
        actions[problem]()
    before = deepcopy(saved)
    for step in demo.STEPS:
        assert demo.main([step]) == 1
    assert saved == before and not demo.read("summary")
    assert demo.read("s0_init")["model_a"]["run_id"] == "a"
