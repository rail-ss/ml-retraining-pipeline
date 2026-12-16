"""Run in the scheduler. With two IDs, verify a previously completed smoke run."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from airflow.models import DagModel, DagRun
from airflow.utils.session import create_session
from mlflow import MlflowClient


def dag_state(run_id: str) -> str | None:
    with create_session() as session:
        return session.query(DagRun.state).filter_by(dag_id="healthcheck", run_id=run_id).scalar()


def trigger() -> str:
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        with create_session() as session:
            dag = session.get(DagModel, "healthcheck")
            if dag and dag.is_active and not dag.is_paused:
                break
        time.sleep(3)
    else:
        raise TimeoutError("healthcheck was not registered and enabled within 240s")

    run_id = f"manual__smoke_{uuid4().hex}"
    subprocess.run(["airflow", "dags", "trigger", "healthcheck", "--run-id", run_id], check=True)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        state = dag_state(run_id)
        if state == "success":
            return run_id
        if state == "failed":
            raise RuntimeError(f"DAG run failed: {run_id}")
        time.sleep(3)
    raise TimeoutError(f"DAG run still incomplete: {run_id}")


def verify(dag_id: str, expected_run: str | None) -> None:
    if dag_state(dag_id) != "success":
        raise RuntimeError(f"Missing successful DAG run: {dag_id}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name("infrastructure-healthcheck")
    if experiment is None:
        raise LookupError("Missing smoke experiment")
    if experiment.lifecycle_stage != "active":
        raise RuntimeError(f"Smoke experiment {experiment.experiment_id} is "
                           f"{experiment.lifecycle_stage}, expected active")
    if expected_run:
        run = client.get_run(expected_run)
    else:
        runs = client.search_runs([experiment.experiment_id], f"tags.`airflow.run_id` = '{dag_id}'")
        if len(runs) != 1:
            raise RuntimeError(f"Expected one MLflow run, found {len(runs)}")
        run = runs[0]
    if run.info.lifecycle_stage != "active":
        raise RuntimeError(f"MLflow run {run.info.run_id} is {run.info.lifecycle_stage}, expected active")
    if (run.info.experiment_id != experiment.experiment_id or run.info.status != "FINISHED"
            or run.data.tags.get("airflow.run_id") != dag_id
            or run.data.metrics.get("reachable") != 1):
        raise RuntimeError("Unexpected MLflow run metadata")
    with tempfile.TemporaryDirectory() as directory:
        artifact = client.download_artifacts(run.info.run_id, "dag_run_id.txt", directory)
        if Path(artifact).read_text() != dag_id:
            raise RuntimeError("Unexpected artifact contents")
    print(json.dumps({"dag_run_id": dag_id, "mlflow_run_id": run.info.run_id,
                      "experiment_id": experiment.experiment_id}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, metavar=("DAG_RUN_ID", "MLFLOW_RUN_ID"))
    args = parser.parse_args()
    if args.verify:
        verify(*args.verify)
    else:
        verify(trigger(), None)
