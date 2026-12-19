"""
### retraining_pipeline

Daily drift check of Current against Reference. Only significant drift starts PyCaret
retraining, registration in MLflow Model Registry and the Issue 4 quality gate. The DAG
never promotes a model to Production: that follows an A/B test (Issue 7).

`prepare_data → check_drift → branch_on_drift → retrain → evaluate_and_register → notify`,
without drift `branch_on_drift → skip_retraining → notify`. Two technical tasks frame the
cycle: the setup `guard_start` before `prepare_data` and the teardown `guard_finish` after all
tasks, which alone decides the DagRun state.

**Parameters** (Trigger DAG w/ config): `scenario` — none, age_shift, limit_shift,
class_balance; `intensity` — scenario units: 0 for none, whole years for age_shift, relative
increase 0…1 for limit_shift, target default share in (0, 1) for class_balance. Scheduled runs
use scenario none.

**Idempotency.** One logical cycle = logical date + scenario + intensity + split seed + raw
data checksum. Repeats of a cycle (retry, Clear, a new DagRun for the same date) reuse its
data directory, its finished MLflow run and its registered version. Other parameters for the
same date form a separate cycle. Each check_drift publishes an immutable report snapshot;
the DagRun keeps using its own snapshot after later runs republish the dated report.

**Clear.** A task that runs again resets its downstream tasks of the same DagRun that had
already finished, as "Clear with Downstream" does. Their earlier results are not kept, so the
run ends failed if a repeated task fails for good, and `notify` reports what was executed.
Clear in the UI, the CLI or the REST API also clears `guard_start` and `guard_finish` (Airflow
adds the setup and teardown of every cleared task). `guard_finish` waits for all tasks and
fails unless each one succeeded or was skipped and `notify` succeeded: if a repeated task
fails before or during the reset of its downstream tasks, their earlier successes cannot end
the DagRun "success". After a Clear of branch_on_drift alone, guard_finish may fail once
while the branch runs; the branch resets it and it runs again. Mark Success of a task is an
operator's override and is not checked.

Data: `data/pipeline/cycles/<cycle_id>/`. XCom carries paths, versions, IDs and decisions only.
"""

import logging
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

from src.pipeline.params import DAG_ID, DEFAULTS, SCENARIOS, validate_params

# Heavy modules (pandas, MLflow, PyCaret) are imported inside the callables only.
FINISHED = ("success", "failed", "skipped", "upstream_failed")
GUARDS = ("guard_start", "guard_finish")


def _reset_downstream(ti) -> list:
    """Reset finished downstream tasks of this DagRun before a task runs again.

    Airflow derives the DagRun state from the leaf task only. After a partial Clear, a
    failing repeat of an inner task would leave the earlier success of `notify` in place and
    the run would end "success". Clearing the finished downstream task instances, as the
    UI's "Clear with Downstream" does (airflow.models.taskinstance.clear_task_instances),
    makes them run again on the new upstream result or end upstream_failed. On a first run
    or a retry the downstream tasks have no state and nothing is reset. guard_finish is
    downstream of every task, so a finished one is reset as well. If this reset fails, the
    task fails before its work and guard_finish fails the DagRun (see the DAG doc).
    """
    from airflow.models.taskinstance import TaskInstance, clear_task_instances
    from airflow.utils.session import create_session

    downstream = ti.task.get_flat_relative_ids(upstream=False)
    if not downstream:
        return []
    with create_session() as session:
        stale = (session.query(TaskInstance)
                 .filter(TaskInstance.dag_id == ti.dag_id, TaskInstance.run_id == ti.run_id,
                         TaskInstance.task_id.in_(downstream), TaskInstance.state.in_(FINISHED))
                 .all())
        reset = sorted(f"{item.task_id}={item.state}" for item in stale)
        if stale:
            clear_task_instances(stale, session, dag=ti.task.dag, dag_run_state=False)
    if reset:
        logging.getLogger("airflow.task").warning(
            "%s runs again in %s: reset finished downstream tasks %s", ti.task_id, ti.run_id, reset)
    return reset


def _prepare(ti, params, dag_run, ds):
    from src.pipeline import steps

    _reset_downstream(ti)
    chosen = validate_params(params, dag_run.conf)
    return steps.prepare_data(ds, chosen["scenario"], chosen["intensity"])


def _check(ti, run_id):
    from src.pipeline import steps

    _reset_downstream(ti)
    return steps.check_drift_step(ti.xcom_pull(task_ids="prepare_data"), dag_run_id=run_id)


def _branch(ti):
    from src.pipeline import steps

    _reset_downstream(ti)
    return steps.branch_on_drift(ti.xcom_pull(task_ids="check_drift"))


def _retrain(ti, run_id, logical_date):
    from src.pipeline import steps

    _reset_downstream(ti)
    return steps.retrain_step(ti.xcom_pull(task_ids="check_drift"), dag_run_id=run_id,
                              logical_date=logical_date.isoformat(), try_number=ti.try_number)


def _evaluate(ti):
    from src.pipeline import steps

    _reset_downstream(ti)
    return steps.evaluate_and_register(ti.xcom_pull(task_ids="check_drift"),
                                       ti.xcom_pull(task_ids="retrain"))


def _finish(ti, dag_run):
    """Final state of the cycle: every task succeeded or was skipped, notify succeeded.

    Runs as the teardown of guard_start, after all tasks are done (ALL_DONE_SETUP_SUCCESS),
    and is the only task that decides the DagRun state (on_failure_fail_dagrun). Raising
    AirflowFailException fails it without a retry: the states it reads are final.
    """
    from airflow.exceptions import AirflowFailException

    expected = set(ti.task.dag.task_ids) - set(GUARDS)
    states = {item.task_id: item.state for item in dag_run.get_task_instances()
              if item.task_id in expected}
    problems = {task: state for task, state in sorted(states.items())
                if state not in ("success", "skipped")}
    problems.update({task: "missing" for task in sorted(expected - set(states))})
    if states.get("notify") == "skipped":
        problems["notify"] = "skipped"
    log = logging.getLogger("airflow.task")
    if problems:
        raise AirflowFailException(
            f"The cycle of {dag_run.run_id} is not complete: {problems}. A task that is still "
            "running resets this check when it runs (Clear of branch_on_drift alone); "
            "otherwise the DagRun fails. Clear the failed task to repeat it")
    log.info("All tasks of %s finished: %s", dag_run.run_id, dict(sorted(states.items())))


def _notify(ti, run_id, logical_date):
    import json

    from src.pipeline import steps

    _reset_downstream(ti)
    gated = ti.xcom_pull(task_ids="evaluate_and_register")
    now = steps.registry_now(version=gated["version"] if gated else None)
    result = steps.summary(dag_run_id=run_id, logical_date=logical_date.isoformat(),
                           prepared=ti.xcom_pull(task_ids="prepare_data"),
                           check=ti.xcom_pull(task_ids="check_drift"),
                           trained=ti.xcom_pull(task_ids="retrain"), gated=gated, now=now)
    log = logging.getLogger("airflow.task")
    log.info("Retraining cycle summary:\n%s", "\n".join(f"  {k}: {v}" for k, v in result.items()))
    log.info("SUMMARY %s", json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


with DAG(
    dag_id=DAG_ID,
    description="Daily PSI drift check; retrain, register and gate only on drift",
    doc_md=__doc__,
    schedule="@daily",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    # Paused until enabled on purpose: a schedule must not start on an unprepared stand.
    is_paused_upon_creation=True,
    dagrun_timeout=timedelta(hours=2),
    default_args=dict(
        owner="mlops",
        retries=1,
        # Covers a restart of MLflow (healthy within ~1 min) without delaying the day's run.
        retry_delay=timedelta(minutes=2),
        execution_timeout=timedelta(minutes=10),
    ),
    params={
        "scenario": Param(DEFAULTS["scenario"], type="string", enum=list(SCENARIOS),
                          description="Drift scenario applied to Current"),
        "intensity": Param(DEFAULTS["intensity"], type="number",
                           description="0 for none; years for age_shift; 0…1 for limit_shift; "
                                       "default share in (0, 1) for class_balance"),
    },
    tags=["retraining", "drift", "pycaret", "mlflow"],
) as dag:
    guard_start = EmptyOperator(task_id="guard_start")
    prepare_data = PythonOperator(task_id="prepare_data", python_callable=_prepare)
    check_drift = PythonOperator(task_id="check_drift", python_callable=_check,
                                 execution_timeout=timedelta(minutes=15))
    branch_on_drift = BranchPythonOperator(task_id="branch_on_drift", python_callable=_branch)
    retrain = PythonOperator(task_id="retrain", python_callable=_retrain,
                             # PyCaret compare is limited to 7 min (src.training.automl.BUDGET);
                             # a full cycle on Current took 1-3 min on the test stand.
                             execution_timeout=timedelta(minutes=45))
    evaluate_and_register = PythonOperator(task_id="evaluate_and_register",
                                           python_callable=_evaluate,
                                           execution_timeout=timedelta(minutes=20))
    skip_retraining = EmptyOperator(task_id="skip_retraining")
    notify = PythonOperator(task_id="notify", python_callable=_notify,
                            trigger_rule="none_failed_min_one_success")

    guard_finish = PythonOperator(task_id="guard_finish", python_callable=_finish, retries=0)

    prepare_data >> check_drift >> branch_on_drift >> [retrain, skip_retraining]
    retrain >> evaluate_and_register >> notify
    skip_retraining >> notify
    # Every task is upstream of guard_finish. branch_on_drift is so only through retrain and
    # skip_retraining: a direct edge would let NotPreviouslySkippedDep skip guard_finish in a
    # DagRun whose branch result was stored before guard_finish existed.
    cycle = [prepare_data, check_drift, retrain, evaluate_and_register, skip_retraining, notify]
    guard_start >> prepare_data
    cycle >> guard_finish.as_teardown(setups=guard_start, on_failure_fail_dagrun=True)
