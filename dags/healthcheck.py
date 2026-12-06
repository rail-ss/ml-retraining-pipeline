"""Manual connectivity check between Airflow and the MLflow tracking server."""

import os
from urllib.parse import urlparse

import pendulum
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context


@dag(schedule=None, start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
     catchup=False, is_paused_upon_creation=False, max_active_runs=1)
def healthcheck():
    @task
    def track() -> str:
        import mlflow

        uri = os.environ["MLFLOW_TRACKING_URI"]
        if urlparse(uri).scheme not in {"http", "https"} or not urlparse(uri).hostname:
            raise ValueError("MLFLOW_TRACKING_URI must address an HTTP tracking server")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("infrastructure-healthcheck")
        dag_run_id = get_current_context()["run_id"]
        with mlflow.start_run(run_name=dag_run_id, tags={"airflow.run_id": dag_run_id}) as run:
            mlflow.log_param("dag_id", "healthcheck")
            mlflow.log_metric("reachable", 1)
            mlflow.log_text(dag_run_id, "dag_run_id.txt")
            return run.info.run_id

    track()


healthcheck()
