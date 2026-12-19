"""Structure and callables of dags/retraining_pipeline.py. No DagRun is written to Airflow."""

import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from airflow.exceptions import ParamValidationError
from airflow.models import DagBag
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.utils.trigger_rule import TriggerRule

DAGS = Path(__file__).resolve().parents[1] / "dags"
TASKS = {"prepare_data", "check_drift", "branch_on_drift", "retrain", "evaluate_and_register",
         "skip_retraining", "notify"}
GUARDS = {"guard_start", "guard_finish"}


@pytest.fixture(scope="module")
def bag():
    return DagBag(dag_folder=str(DAGS / "retraining_pipeline.py"), include_examples=False)


@pytest.fixture(scope="module")
def dag(bag):
    return bag.get_dag("retraining_pipeline")


def test_imports_without_errors(bag, dag):
    assert bag.import_errors == {}
    assert dag is not None and dag.doc_md and "skip_retraining" in dag.doc_md


def test_schedule_and_concurrency(dag):
    assert dag.schedule_interval == "@daily"
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.is_paused_upon_creation is True
    assert dag.start_date.tzinfo is not None and dag.start_date.utcoffset() == timedelta(0)
    assert set(dag.tags) >= {"retraining", "drift"}
    for task in dag.tasks:
        # guard_finish reads final states: a repeat could not change its answer.
        assert task.retries == (0 if task.task_id == "guard_finish" else 1)
        assert task.retry_delay == timedelta(minutes=2) and task.execution_timeout is not None
    assert dag.get_task("retrain").execution_timeout == timedelta(minutes=45)


def test_tasks_and_dependencies(dag):
    assert set(dag.task_ids) == TASKS | GUARDS
    down = {task.task_id: task.downstream_task_ids - {"guard_finish"} for task in dag.tasks}
    assert down == {"prepare_data": {"check_drift"}, "check_drift": {"branch_on_drift"},
                    "branch_on_drift": {"retrain", "skip_retraining"},
                    "retrain": {"evaluate_and_register"}, "evaluate_and_register": {"notify"},
                    "skip_retraining": {"notify"}, "notify": set(),
                    "guard_start": {"prepare_data"}, "guard_finish": set()}
    assert isinstance(dag.get_task("branch_on_drift"), BranchPythonOperator)
    assert isinstance(dag.get_task("skip_retraining"), EmptyOperator)
    assert dag.get_task("notify").trigger_rule == TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS
    for task in TASKS - {"notify"}:
        assert dag.get_task(task).trigger_rule == TriggerRule.ALL_SUCCESS
    assert [t.task_id for t in dag.leaves] == ["guard_finish"]


def test_guard_decides_the_dagrun_state(dag):
    """I5-01: guard_finish is the teardown of guard_start, after every task, and the only task
    Airflow uses for the DagRun state (DagRun._tis_for_dagrun_state)."""
    from airflow.models.dagrun import DagRun

    start, finish = dag.get_task("guard_start"), dag.get_task("guard_finish")
    assert isinstance(start, EmptyOperator) and start.is_setup and not start.is_teardown
    assert finish.is_teardown and finish.on_failure_fail_dagrun
    assert finish.trigger_rule == TriggerRule.ALL_DONE_SETUP_SUCCESS
    # every task is upstream; the branch only through its two branches (NotPreviouslySkippedDep
    # would skip a direct downstream that an earlier branch result does not list)
    assert finish.upstream_task_ids == TASKS - {"branch_on_drift"} | {"guard_start"}
    assert set(finish.get_flat_relative_ids(upstream=True)) == TASKS | {"guard_start"}
    class FakeTI:  # hashable, as Airflow puts task instances in a set
        def __init__(self, task_id):
            self.task_id, self.state = task_id, "success"

    tis = [FakeTI(task) for task in dag.task_ids]
    leaves = DagRun._tis_for_dagrun_state(None, dag=dag, tis=tis)
    assert [ti.task_id for ti in leaves] == ["guard_finish"]


@pytest.mark.parametrize("task", sorted(TASKS))
def test_clear_of_any_task_clears_the_guards(dag, task):
    """UI, CLI and REST API Clear go through DAG.partial_subset, which adds the setup and
    teardown of a cleared task: a stale guard_finish never survives a Clear."""
    for downstream in (False, True):
        subset = dag.partial_subset(f"^{task}$", include_downstream=downstream,
                                    include_upstream=False)
        assert GUARDS | {task} <= set(subset.task_ids)


def test_branch_does_not_skip_the_guard(dag):
    """BranchMixin and NotPreviouslySkippedDep skip only direct downstream tasks of a branch:
    guard_finish is not one, and it is downstream of both branches."""
    assert "guard_finish" not in dag.get_task("branch_on_drift").downstream_task_ids
    for chosen in ("retrain", "skip_retraining"):
        assert "guard_finish" in dag.get_task(chosen).downstream_task_ids


def _run(states):
    tis = [SimpleNamespace(task_id=task, state=state) for task, state in states.items()]
    return SimpleNamespace(run_id="manual__x", get_task_instances=lambda: tis)


DRIFT = dict(guard_start="success", prepare_data="success", check_drift="success",
             branch_on_drift="success", retrain="success", evaluate_and_register="success",
             skip_retraining="skipped", notify="success", guard_finish="running")
NO_DRIFT = dict(DRIFT, retrain="skipped", evaluate_and_register="skipped",
                skip_retraining="success")


def test_guard_accepts_complete_cycles(dag, caplog):
    finish = dag.get_task("guard_finish")
    for states in (DRIFT, NO_DRIFT):
        with caplog.at_level("INFO", logger="airflow.task"):
            finish.python_callable(ti=SimpleNamespace(task=finish), dag_run=_run(states))
    assert "All tasks of manual__x finished" in caplog.text


@pytest.mark.parametrize("change", [
    # the review scenario: check_drift failed after its reset failed, old successes kept
    dict(check_drift="failed"), dict(check_drift="up_for_retry"), dict(retrain="upstream_failed"),
    dict(notify="skipped"), dict(evaluate_and_register=None), dict(prepare_data="removed")])
def test_guard_fails_an_incomplete_cycle(dag, change):
    from airflow.exceptions import AirflowFailException

    finish = dag.get_task("guard_finish")
    with pytest.raises(AirflowFailException, match="is not complete"):
        finish.python_callable(ti=SimpleNamespace(task=finish), dag_run=_run({**DRIFT, **change}))
    missing = {key: value for key, value in DRIFT.items() if key != "notify"}
    with pytest.raises(AirflowFailException, match="'notify': 'missing'"):
        finish.python_callable(ti=SimpleNamespace(task=finish), dag_run=_run(missing))


def test_params_schema(dag):
    import copy

    params = copy.deepcopy(dag.params)
    assert params.validate() == {"scenario": "none", "intensity": 0}
    assert params.get_param("scenario").schema["enum"] == [
        "none", "age_shift", "limit_shift", "class_balance"]
    for key, value in (("scenario", "unknown"), ("intensity", "high")):
        bad = copy.deepcopy(dag.params)
        with pytest.raises(ParamValidationError):  # ParamsDict validates on assignment
            bad[key] = value


def test_import_reads_no_heavy_modules():
    code = ("import runpy, sys; runpy.run_path(sys.argv[1]); "
            "heavy = {'mlflow', 'pycaret', 'pandas', 'src.pipeline.steps'} & set(sys.modules); "
            "assert not heavy, heavy")
    subprocess.run([sys.executable, "-c", code, str(DAGS / "retraining_pipeline.py")], check=True,
                   cwd=DAGS.parent)


class TI:
    def __init__(self, values, try_number=1):
        self.values, self.pulled, self.try_number = values, [], try_number

    def xcom_pull(self, task_ids):
        self.pulled.append(task_ids)
        return self.values.get(task_ids)


@pytest.fixture
def resets(dag, monkeypatch):
    """Record _reset_downstream calls instead of touching the Airflow metadata DB."""
    calls = []
    module = dag.get_task("prepare_data").python_callable.__globals__
    monkeypatch.setitem(module, "_reset_downstream", lambda ti: calls.append(("reset", ti)) or [])
    return calls


def test_callables_pass_the_run_parameters(dag, monkeypatch, resets):
    from src.pipeline import steps

    seen = {}
    monkeypatch.setattr(steps, "prepare_data", lambda day, scenario, intensity: seen.setdefault(
        "prepare", (day, scenario, intensity)))
    callable_ = dag.get_task("prepare_data").python_callable
    ti = TI({})
    callable_(ti=ti, params={"scenario": "class_balance", "intensity": .7},
              dag_run=SimpleNamespace(conf={"scenario": "class_balance", "intensity": .7}),
              ds="2026-12-19")
    assert seen["prepare"] == ("2026-12-19", "class_balance", .7)
    assert resets == [("reset", ti)]
    with pytest.raises(ValueError, match="Unknown run parameters"):
        callable_(ti=ti, params={"scenario": "none", "intensity": 0},
                  dag_run=SimpleNamespace(conf={"scenaro": "age_shift"}), ds="2026-12-19")


def test_callables_wire_xcom_after_resetting_downstream(dag, monkeypatch, resets):
    from src.pipeline import steps

    calls = resets
    monkeypatch.setattr(steps, "check_drift_step",
                        lambda prepared, dag_run_id: calls.append(("check", prepared, dag_run_id)))
    monkeypatch.setattr(steps, "branch_on_drift", lambda check: calls.append(("branch", check)) or "retrain")
    monkeypatch.setattr(steps, "retrain_step", lambda check, dag_run_id, logical_date, try_number:
                        calls.append(("retrain", check, dag_run_id, logical_date, try_number)))
    monkeypatch.setattr(steps, "evaluate_and_register",
                        lambda check, trained: calls.append(("gate", check, trained)))
    ti = TI({"prepare_data": "P", "check_drift": "C", "retrain": "T"}, try_number=2)
    date = SimpleNamespace(isoformat=lambda: "2026-12-19T00:00:00+00:00")
    dag.get_task("check_drift").python_callable(ti=ti, run_id="manual__x")
    assert dag.get_task("branch_on_drift").python_callable(ti=ti) == "retrain"
    dag.get_task("retrain").python_callable(ti=ti, run_id="manual__x", logical_date=date)
    dag.get_task("evaluate_and_register").python_callable(ti=ti)
    reset = ("reset", ti)
    assert calls == [reset, ("check", "P", "manual__x"), reset, ("branch", "C"),
                     reset, ("retrain", "C", "manual__x", "2026-12-19T00:00:00+00:00", 2),
                     reset, ("gate", "C", "T")]


class Query:
    def __init__(self, rows):
        self.rows, self.filters = rows, []

    def filter(self, *conditions):
        self.filters.extend(conditions)
        return self

    def all(self):
        return self.rows


def test_reset_downstream_clears_only_finished_downstream_tasks(dag, monkeypatch):
    """I5-01: what "Clear with Downstream" would reset, nothing on a first run or retry."""
    import contextlib

    import airflow.models.taskinstance as taskinstance
    import airflow.utils.session as session_module

    module = dag.get_task("prepare_data").python_callable.__globals__
    cleared, queries = [], []
    stale = [SimpleNamespace(task_id="notify", state="success"),
             SimpleNamespace(task_id="evaluate_and_register", state="success")]

    @contextlib.contextmanager
    def create_session():
        yield SimpleNamespace(query=lambda model: queries.append(Query(rows)) or queries[-1])

    monkeypatch.setattr(session_module, "create_session", create_session)
    monkeypatch.setattr(taskinstance, "clear_task_instances",
                        lambda tis, session, dag, dag_run_state: cleared.append(
                            ([t.task_id for t in tis], dag.dag_id, dag_run_state)))
    task = dag.get_task("retrain")
    ti = SimpleNamespace(task=task, task_id="retrain", dag_id=dag.dag_id, run_id="manual__x")
    rows = stale
    assert module["_reset_downstream"](ti) == ["evaluate_and_register=success", "notify=success"]
    assert cleared == [(["notify", "evaluate_and_register"], "retraining_pipeline", False)]
    text = " ".join(str(c) for c in queries[0].filters)
    assert "task_instance.dag_id" in text and "task_instance.run_id" in text
    assert "task_instance.task_id IN" in text and "task_instance.state IN" in text
    assert set(module["FINISHED"]) == {"success", "failed", "skipped", "upstream_failed"}
    rows, cleared[:] = [], []
    assert module["_reset_downstream"](ti) == [] and cleared == []
    # notify is no longer a leaf: a repeat resets a finished guard_finish (I5-01, round 2).
    rows = [SimpleNamespace(task_id="guard_finish", state="success")]
    notify = SimpleNamespace(task=dag.get_task("notify"), task_id="notify", dag_id=dag.dag_id,
                             run_id="manual__x")
    assert module["_reset_downstream"](notify) == ["guard_finish=success"]
    leaf = SimpleNamespace(task=dag.get_task("guard_finish"), task_id="guard_finish",
                           dag_id=dag.dag_id, run_id="manual__x")
    assert module["_reset_downstream"](leaf) == [] and len(queries) == 3


def test_notify_reports_and_fails_on_inconsistency(dag, monkeypatch, caplog, resets):
    from src.pipeline import steps

    seen = {}
    monkeypatch.setattr(steps, "registry_now", lambda version=None: seen.setdefault(
        "now", dict(production_version=1, candidate_stage=None, asked=version)))
    monkeypatch.setattr(steps, "summary", lambda **kw: dict(dag_run_id=kw["dag_run_id"], drift=False,
                                                            now=kw["now"]))
    date = SimpleNamespace(isoformat=lambda: "2026-12-19T00:00:00+00:00")
    notify = dag.get_task("notify").python_callable
    with caplog.at_level("INFO", logger="airflow.task"):
        result = notify(ti=TI({}), run_id="manual__y", logical_date=date)
    assert result["dag_run_id"] == "manual__y" and result["now"]["asked"] is None
    assert "SUMMARY" in caplog.text and "manual__y" in caplog.text
    seen.clear()
    notify(ti=TI({"evaluate_and_register": {"version": 3}}), run_id="manual__y", logical_date=date)
    assert seen["now"]["asked"] == 3
    assert [call[0] for call in resets] == ["reset", "reset"]  # guard_finish reset first

    def broken(**kw):
        raise ValueError("Drift was detected but the retraining results are missing")

    monkeypatch.setattr(steps, "summary", broken)
    with pytest.raises(ValueError):
        notify(ti=TI({}), run_id="manual__y", logical_date=date)


def test_no_task_promotes():
    source = (DAGS / "retraining_pipeline.py").read_text(encoding="utf-8")
    steps_source = (DAGS.parent / "src" / "pipeline" / "steps.py").read_text(encoding="utf-8")
    for text in (source, steps_source):
        assert "promote_to_production" not in text and "transition_model_version_stage" not in text
