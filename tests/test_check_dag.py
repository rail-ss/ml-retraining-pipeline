"""verify() from check_dag.py with substituted Airflow and MLflow responses."""

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

DAG_RUN = "manual__smoke_test"
RUN_ID = "0" * 32


@pytest.fixture
def check_dag(monkeypatch):
    stubs = {name: types.ModuleType(name) for name in
             ("airflow", "airflow.models", "airflow.utils", "airflow.utils.session", "mlflow")}
    stubs["airflow.models"].DagModel = stubs["airflow.models"].DagRun = object
    stubs["airflow.utils.session"].create_session = None
    stubs["mlflow"].MlflowClient = None
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("check_dag", Path(__file__).with_name("check_dag.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "dag_state", lambda run_id: "success" if run_id == DAG_RUN else None)
    return module


class FakeClient:
    """Returns records regardless of lifecycle stage, as get_experiment_by_name and get_run do."""

    def __init__(self, experiment_stage="active", run_stage="active"):
        self.experiment = SimpleNamespace(experiment_id="1", lifecycle_stage=experiment_stage)
        self.run = SimpleNamespace(
            info=SimpleNamespace(run_id=RUN_ID, experiment_id="1", status="FINISHED",
                                 lifecycle_stage=run_stage),
            data=SimpleNamespace(tags={"airflow.run_id": DAG_RUN}, metrics={"reachable": 1}))

    def get_experiment_by_name(self, name):
        return self.experiment if name == "infrastructure-healthcheck" else None

    def get_run(self, run_id):
        assert run_id == RUN_ID
        return self.run

    def search_runs(self, experiment_ids, filter_string):
        assert experiment_ids == ["1"] and DAG_RUN in filter_string
        return [self.run]

    def download_artifacts(self, run_id, path, dst_path):
        target = Path(dst_path, path)
        target.write_text(DAG_RUN)
        return str(target)


def use(check_dag, monkeypatch, client):
    monkeypatch.setattr(check_dag, "MlflowClient", lambda: client)


@pytest.mark.parametrize("expected_run", [RUN_ID, None])
def test_active_records_pass(check_dag, monkeypatch, capsys, expected_run):
    use(check_dag, monkeypatch, FakeClient())
    check_dag.verify(DAG_RUN, expected_run)
    assert json.loads(capsys.readouterr().out) == {
        "dag_run_id": DAG_RUN, "mlflow_run_id": RUN_ID, "experiment_id": "1"}


@pytest.mark.parametrize("expected_run", [RUN_ID, None])
def test_deleted_run_rejected(check_dag, monkeypatch, expected_run):
    use(check_dag, monkeypatch, FakeClient(run_stage="deleted"))
    with pytest.raises(RuntimeError, match=f"MLflow run {RUN_ID} is deleted, expected active"):
        check_dag.verify(DAG_RUN, expected_run)


@pytest.mark.parametrize("run_stage", ["active", "deleted"])
def test_deleted_experiment_rejected(check_dag, monkeypatch, run_stage):
    use(check_dag, monkeypatch, FakeClient(experiment_stage="deleted", run_stage=run_stage))
    with pytest.raises(RuntimeError, match="Smoke experiment 1 is deleted, expected active"):
        check_dag.verify(DAG_RUN, RUN_ID)


@pytest.mark.parametrize("field, value", [
    ("status", "RUNNING"), ("experiment_id", "2"), ("tags", {}), ("metrics", {"reachable": 0})])
def test_unexpected_metadata_rejected(check_dag, monkeypatch, field, value):
    client = FakeClient()
    target = client.run.info if hasattr(client.run.info, field) else client.run.data
    setattr(target, field, value)
    use(check_dag, monkeypatch, client)
    with pytest.raises(RuntimeError, match="Unexpected MLflow run metadata"):
        check_dag.verify(DAG_RUN, RUN_ID)


def test_missing_dag_run_rejected(check_dag, monkeypatch):
    use(check_dag, monkeypatch, FakeClient())
    with pytest.raises(RuntimeError, match="Missing successful DAG run"):
        check_dag.verify("manual__unknown", RUN_ID)
