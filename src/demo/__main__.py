"""End-to-end scenario S0-S3 on a clean stand: a thin driver over the existing components.

Each step calls what Issues 2-7 already provide and repeats none of their logic:

    init  (S0, scheduler)  raw UCI file with SHA-256 check -> published split (src.drift.check)
                           -> model A (src.training.retrain) -> Production (initialize_baseline)
                           -> router reload; MLflow, Airflow and router health
    s1    (scheduler)      DAG retraining_pipeline, scenario none: retraining skipped
    s2    (scheduler)      DAG retraining_pipeline, class_balance 0.7: model B in Staging
    s3    (router)         reload A/B, share change via POST /config, design before traffic
                           (src.analysis.design), traffic (src.router.simulate_traffic),
                           analysis and decision (src.analysis --apply)
    summary                the recorded results of all steps

Every step checks its outcome against the Registry, the DagRun and the router, records it in
data/demo/<step>.json and stops with a message and exit code 1 on any deviation. A step that
already finished is not repeated: its record is checked and printed again. The scenario is
meant for a clean stand; it never replaces an existing Production model or reruns a finished
experiment.

Baseline approval. initialize_baseline accepts for credit-default-model only the run listed
in src/registry/baseline.json, the reviewed model A of the original stand. A clean stand has
no such run: init trains model A itself and passes initialize_baseline an approval file of
the stand (data/demo/baseline_approval.json) that lists exactly this run. All other baseline
checks (clean Reference, valid holdout metrics and threshold, never replace Production) stay.

Clock jumps. On Docker Desktop (WSL2) the clock of the containers was seen to jump back and
forth by about 65 s. src.analysis requires the design to be fixed before the earliest request
and label time of the simulation, so s3 starts the traffic only CLOCK_GAP after fixed_at by
the local clock. If the check still fails, no statistics are computed: s3 records the invalid
attempt, keeps the design and sends a new simulation on the next run.
"""

import argparse
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

log = logging.getLogger("src.demo")

DEMO = Path("data/demo")
DAG_ID = "retraining_pipeline"
INIT_ROOT = Path("data/processed/baseline")
RAW_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
# Scenarios confirmed on the Issue 5 stands: none gives no drift, class_balance 0.7 gives
# score drift and a candidate that passes the quality gate. Fixed before any run here.
CYCLES = {"s1": dict(scenario="none", intensity=0),
          "s2": dict(scenario="class_balance", intensity=0.7)}
TIMEOUT = {"s1": 20 * 60, "s2": 60 * 60}
DEMO_SHARE = 0.3  # shown via POST /config before the experiment, then restored
TRAINING_EXPERIMENT = "credit-default-training"
FOLD = re.compile(r"_\d+$")  # per-fold CV metrics (f1_0 ... f1_4) are left in MLflow
CLOCK_GAP = 90  # seconds between fixed_at and the first request; > the 65 s clock jumps seen
DATA_CHECKS_FAILED = 2  # exit code of src.analysis: data (checks.json) or design rejected


class DemoError(RuntimeError):
    """A step did not reach its expected outcome; the message says what to do."""


class ModuleFailed(DemoError):
    """python -m <module> exited with a non-zero code."""

    def __init__(self, module: str, code: int):
        super().__init__(f"python -m {module} exited with {code}")
        self.code = code


# Records -----------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(step: str) -> dict:
    path = DEMO / f"{step}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(step: str, record: dict) -> None:
    DEMO.mkdir(parents=True, exist_ok=True)
    path = DEMO / f"{step}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# S0 ----------------------------------------------------------------------------------------
def _download(url: str) -> bytes:
    with urlopen(url, timeout=120) as response:
        return response.read()


def ensure_raw(path: Path, *, url: str = RAW_URL, expected: str = RAW_SHA256,
               fetch=_download) -> dict:
    """The original UCI workbook at `path`, downloaded if absent; its SHA-256 must match."""
    if path.exists():
        digest = sha256(path.read_bytes())
        if digest != expected:
            raise DemoError(f"{path} has SHA-256 {digest}, expected {expected}: it is not the "
                            "original UCI file. Remove it; init downloads the original")
        return dict(path=path.as_posix(), sha256=digest, downloaded=False)
    log.info("Downloading %s", url)
    try:
        archive = fetch(url)
    except OSError as exc:
        raise DemoError(f"Cannot download {url}: {exc}. Check internet access or put the "
                        f"original file at {path}") from None
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            data = bundle.read(path.name)
    except (zipfile.BadZipFile, KeyError) as exc:
        raise DemoError(f"{url} is not the expected archive with '{path.name}': {exc}") from None
    digest = sha256(data)
    if digest != expected:
        raise DemoError(f"The downloaded '{path.name}' has SHA-256 {digest}, expected "
                        f"{expected}; nothing was written")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, path)
    return dict(path=path.as_posix(), sha256=digest, downloaded=True, source=url,
                archive_sha256=sha256(archive))


def _client():
    from mlflow import MlflowClient

    return MlflowClient()


def _stages(client) -> dict:
    from src.registry import MODEL_NAME, registry_state

    return registry_state(MODEL_NAME, client=client)


def _call(url: str, path: str, body=None, timeout: float = 240) -> tuple[int, dict]:
    from src.router.simulate_traffic import call

    return call(url, path, body, timeout=timeout)


def services(router: str) -> dict:
    """HTTP health of MLflow, the Airflow webserver and the router."""
    from urllib.error import URLError

    found = {}
    for name, url in (("mlflow", os.environ["MLFLOW_TRACKING_URI"].rstrip("/") + "/health"),
                      ("airflow", os.environ.get("DEMO_AIRFLOW_URL", "http://airflow:8080")
                       + "/health"),
                      ("router", router.rstrip("/") + "/health")):
        try:
            with urlopen(url, timeout=30) as response:
                found[name] = response.status
        except (URLError, OSError) as exc:
            raise DemoError(f"{name} is not reachable at {url}: {exc}") from None
    return found


def reload_router(router: str, production: int, staging: int | None) -> dict:
    """POST /reload; the router must serve exactly the Registry's Production and Staging."""
    status, state = _call(router, "/reload", {})
    models = state.get("models") or {}
    got = ((models.get("A") or {}).get("version"), (models.get("B") or {}).get("version"))
    if status != 200 or not state.get("ready") or got != (production, staging):
        raise DemoError(f"Router reload: HTTP {status}, ready {state.get('ready')}, models "
                        f"A/B {got}, expected {(production, staging)}; error "
                        f"{state.get('error')}")
    return state


def _model_record(client, version: int) -> dict:
    from src.registry import MODEL_NAME

    mv = client.get_model_version(MODEL_NAME, str(version))
    run = client.get_run(mv.run_id)
    keys = ("algorithm", "variant", "threshold", "sample", "scenario", "intensity",
            "drift_applied", "session_id", "data_version")
    return dict(version=version, run_id=mv.run_id, stage=mv.current_stage,
                run_name=run.data.tags.get("mlflow.runName"),
                params={k: v for k, v in run.data.params.items() if k in keys},
                metrics={k: round(v, 6) for k, v in sorted(run.data.metrics.items())
                         if k.startswith(("holdout_", "oof_", "cv_")) and not FOLD.search(k)},
                gate={k: v for k, v in mv.tags.items() if k.startswith("gate_")})


def init(args) -> dict:
    from src.data.prepare import RAW
    from src.registry import MODEL_NAME, initialize_baseline

    record = read("s0_init")
    if record.get("done"):
        records, state = _verified_records()
        stages = state["stages"]
        services(args.router_url)
        reload_router(args.router_url, stages["Production"][0],
                      stages["Staging"][0] if stages["Staging"] else None)
        return records["s0_init"]
    if any(read(k).get("done") for k in ("s1", "s2", "s3_ab")):
        raise DemoError("S0 missing while later steps are marked done")
    raw = ensure_raw(RAW)
    client = _client()
    production = _stages(client)["stages"]["Production"]
    if production:
        run_id = client.get_model_version(MODEL_NAME, str(production[0])).run_id
        if run_id != record.get("run_id"):
            raise DemoError(f"Production already holds version {production[0]} (run {run_id}), "
                            "not created by make init; init never replaces it. Use a clean "
                            "stand (new Compose project and volumes)")
    record.update(raw=raw, started_at=record.get("started_at", _now()))
    if "report" not in record:
        from src.drift.check import run as publish

        day = datetime.now(timezone.utc).date().isoformat()
        published = publish(output_root=INIT_ROOT, run_date=day)
        record.update(root=INIT_ROOT.as_posix(), date=day,
                      report=(INIT_ROOT / "reports" / f"drift_{day}.json").as_posix(),
                      data_version=published["dataset"]["version"])
        write("s0_init", record)
    else:
        from src.drift.storage import load_batch

        _, report = load_batch(Path(record["root"]), record["date"])
        if report["dataset"]["version"] != record["data_version"]:
            raise DemoError(f"{record['report']} now points to another data version")
    if "run_id" not in record:
        from src.training import retrain

        started = time.monotonic()
        record["run_id"] = retrain(record["report"], "baseline-A", version=record["data_version"])
        record["training_seconds"] = round(time.monotonic() - started)
        write("s0_init", record)
    approval = DEMO / "baseline_approval.json"
    approval.write_text(json.dumps({MODEL_NAME: record["run_id"]}, indent=2) + "\n",
                        encoding="utf-8")
    version = initialize_baseline(record["run_id"], client=client, config_path=approval)
    record.update(model_a=_model_record(client, version), registry=_stages(client))
    write("s0_init", record)
    return _confirm_init(record, args.router_url)


def _confirm_init(record: dict, router: str) -> dict:
    client = _client()
    state = _stages(client)
    model = _model_record(client, record["model_a"]["version"])
    if model["run_id"] != record["run_id"] or state["stages"]["Production"] != [model["version"]]:
        raise DemoError("S0: Production does not match the baseline version and run_id")
    record["model_a"] = model
    production = state["stages"]["Production"][0]
    staging = state["stages"]["Staging"][0] if state["stages"]["Staging"] else None
    record.update(services=services(router), registry=state,
                  router=_router_view(reload_router(router, production, staging)),
                  done=True, finished_at=record.get("finished_at", _now()))
    write("s0_init", record)
    return record


def _router_view(state: dict) -> dict:
    return dict(ready=state.get("ready"), mode=state.get("mode"),
                config_version=state.get("config_version"),
                models={k: None if v is None else {key: v.get(key) for key in
                                                   ("version", "run_id", "stage", "threshold")}
                        for k, v in (state.get("models") or {}).items()})


# S1, S2 ------------------------------------------------------------------------------------
def _airflow(*args: str) -> str:
    result = subprocess.run(["airflow", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise DemoError(f"airflow {' '.join(args[:3])} failed: {result.stderr.strip()[-500:]}")
    return result.stdout


def _dag_run(run_id: str) -> dict | None:
    from airflow.models import DagRun, TaskInstance, XCom
    from airflow.utils.session import create_session

    with create_session() as session:
        run = session.query(DagRun).filter(DagRun.dag_id == DAG_ID,
                                           DagRun.run_id == run_id).one_or_none()
        if run is None:
            return None
        tasks = {ti.task_id: ti.state for ti in session.query(TaskInstance).filter(
            TaskInstance.dag_id == DAG_ID, TaskInstance.run_id == run_id)}
        found = dict(run_id=run_id, state=run.state, logical_date=run.logical_date.isoformat(),
                     start_date=run.start_date and run.start_date.isoformat(),
                     end_date=run.end_date and run.end_date.isoformat(), tasks=tasks)
        for task in ("check_drift", "evaluate_and_register", "notify"):
            found[task] = XCom.get_one(dag_id=DAG_ID, task_id=task, run_id=run_id,
                                       key="return_value", session=session)
        return found


def _all_runs() -> list:
    from airflow.models import DagRun
    from airflow.utils.session import create_session

    with create_session() as session:
        return [dict(run_id=r.run_id, run_type=r.run_type, state=r.state,
                     conf=r.conf, logical_date=r.logical_date.isoformat())
                for r in session.query(DagRun).filter(DagRun.dag_id == DAG_ID)
                .order_by(DagRun.execution_date)]


def _snapshot(client) -> dict:
    from src.registry import MODEL_NAME

    experiment = client.get_experiment_by_name(TRAINING_EXPERIMENT)
    runs = [] if experiment is None else client.search_runs(
        [experiment.experiment_id], filter_string="attributes.status = 'FINISHED'",
        max_results=1000)
    return dict(registry=_stages(client)["stages"],
                versions=sorted(int(v.version) for v in client.search_model_versions(
                    f"name='{MODEL_NAME}'")),
                training_runs=sorted(r.info.run_id for r in runs
                                     if "mlflow.parentRunId" not in r.data.tags))


def check_cycle(step: str, run: dict, before: dict, after: dict) -> list:
    """Deviations of a finished DagRun from the expected outcome of S1 (no drift) or S2."""
    tasks, summary = run["tasks"], run.get("notify") or {}
    expect_drift = CYCLES[step]["scenario"] != "none"
    wrong = []
    if run["state"] != "success":
        wrong.append(f"DagRun state {run['state']}")
    if summary.get("drift") is not expect_drift:
        wrong.append(f"drift {summary.get('drift')}, expected {expect_drift}")
    if (summary.get("scenario"), summary.get("intensity")) != (
            CYCLES[step]["scenario"], float(CYCLES[step]["intensity"])):
        wrong.append(f"scenario {summary.get('scenario')} {summary.get('intensity')}")
    ran, skipped = (("retrain", "evaluate_and_register"), ("skip_retraining",)) \
        if expect_drift else (("skip_retraining",), ("retrain", "evaluate_and_register"))
    wrong += [f"{t} is {tasks.get(t)}, expected success" for t in
              ("prepare_data", "check_drift", "notify", *ran) if tasks.get(t) != "success"]
    wrong += [f"{t} is {tasks.get(t)}, expected skipped" for t in skipped
              if tasks.get(t) != "skipped"]
    if before["registry"]["Production"] != after["registry"]["Production"]:
        wrong.append(f"Production changed {before['registry']['Production']} -> "
                     f"{after['registry']['Production']}")
    new_versions = sorted(set(after["versions"]) - set(before["versions"]))
    new_runs = sorted(set(after["training_runs"]) - set(before["training_runs"]))
    if not expect_drift and (new_versions or new_runs):
        wrong.append(f"new versions {new_versions} or training runs {new_runs} without drift")
    if expect_drift:
        version = summary.get("model_version")
        if new_versions != [version] or new_runs != [summary.get("mlflow_run_id")]:
            wrong.append(f"new versions {new_versions}, runs {new_runs}; the summary names "
                         f"version {version}, run {summary.get('mlflow_run_id')}")
    return wrong


def _check_run(step: str, record: dict) -> None:
    run_id = record["dag_run_id"]
    run = _dag_run(run_id)
    if not run or run["run_id"] != run_id or record["run"]["run_id"] != run_id:
        raise DemoError(f"{step}: DagRun {run_id} missing or mismatched")
    wrong = check_cycle(step, run, record["before"], record["after"])
    notice = run.get("notify") or {}
    if notice.get("dag_run_id") != run_id or notice != record["run"]["notify"]:
        wrong.append("notify differs from the recorded DagRun")
    if step == "s2":
        b = record["model_b"]
        if (notice.get("model_version"), notice.get("mlflow_run_id"),
                notice.get("gate_stage")) != (b["version"], b["run_id"], "Staging"):
            wrong.append("candidate differs from the S2 gate result")
    if wrong:
        raise DemoError(f"{step} DagRun {run_id}: {'; '.join(wrong)}")


def _check_application(client, record, state, models) -> None:
    result = record["analysis"]
    decision = result["decision"]
    if decision not in ("promote", "reject") or result["mode"] != "apply":
        raise DemoError("S3: no applied decision")
    a, b = models
    stages = state["stages"]
    wrong = check_decision(decision, int(a.version), int(b.version), stages)
    if (wrong or stages != result["stages"] or stages != record["registry"]
            or state["aliases"] != {"champion": stages["Production"][0]}):
        raise DemoError(f"S3: {decision} conflicts with Registry {stages}, aliases "
                        f"{state['aliases']}")
    run_id = result["run_id"]
    run = client.get_run(run_id)
    tags = dict(ab_experiment_id=record["experiment_id"], ab_decision=decision,
                ab_results_sha256=result["results_sha256"])
    params = dict(model_name=state["name"], design_sha256=record["design_sha256"],
                  simulation_id=record["simulation"]["simulation_id"],
                  model_a_version=str(a.version), model_b_version=str(b.version),
                  model_a_run_id=a.run_id, model_b_run_id=b.run_id)
    if (result["experiment_id"] != record["experiment_id"] or not run_id
            or run.info.run_id != run_id or run.info.status != "FINISHED"
            or run.info.lifecycle_stage != "active"
            or run.data.tags.get("ab_application") != "applied"
            or any(run.data.tags.get(k) != v for k, v in tags.items())
            or any(run.data.params.get(k) != v for k, v in params.items())):
        raise DemoError(f"S3: analytical run {run_id} does not confirm the applied decision")
    tags.update(ab_run_id=run_id, ab_design_sha256=record["design_sha256"])
    for model in models:
        if any(model.tags.get(k) != v for k, v in tags.items()):
            raise DemoError(f"S3: v{model.version} has no matching application tags")


def _verify_completed(records: dict) -> dict:
    """Check all finished steps before reusing any one of them, including after S3."""
    s0, s1, s2, s3 = (records[k] for k in ("s0_init", "s1", "s2", "s3_ab"))
    if not s0.get("done") or (s2.get("done") and not s1.get("done")) or (
            s3.get("done") and not s2.get("done")):
        raise DemoError("Inconsistent demo records: missing completed prerequisite")
    for step, record in (("s1", s1), ("s2", s2)):
        if record.get("done"):
            _check_run(step, record)
    client = _client()
    state = _stages(client)
    if state["pending_operation"] is not None:
        raise DemoError("Registry has a pending operation")
    a = s0["model_a"]
    if a["run_id"] != s0["run_id"]:
        raise DemoError("S0: baseline run_id differs from the saved model A")
    models = []
    for expected in [a] + ([s2["model_b"]] if s2.get("done") else []):
        version = expected["version"]
        model = client.get_model_version(state["name"], str(version))
        if (int(model.version), model.run_id) != (version, expected["run_id"]):
            raise DemoError(f"Registry v{version} points to a different training run_id")
        models.append(model)
    if s3.get("done"):
        _check_application(client, s3, state, models)
    else:
        stages = state["stages"]
        if stages["Production"] != [a["version"]] or state["aliases"].get("champion") != a["version"]:
            raise DemoError("S0: expected model A in Production with the champion alias")
        if s2.get("done"):
            b = s2["model_b"]["version"]
            if stages["Staging"] != [b] or state["aliases"].get("challenger") != b:
                raise DemoError("S2: expected model B in Staging with the challenger alias")
    return state


def _verified_records() -> tuple[dict, dict]:
    records = {name: read(name) for name in RECORDS.values()}
    try:
        return records, _verify_completed(records)
    except DemoError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise DemoError(f"Invalid demo record or metadata ({type(exc).__name__})") from exc
    except Exception as exc:
        # Backend messages can contain connection details. Never echo them to the CLI.
        raise DemoError(f"Cannot verify DagRun, registered versions or analytical run "
                        f"({type(exc).__name__})") from exc


def cycle(args) -> dict:
    step = args.step
    records, _ = _verified_records()
    record = records[step]
    if step == "s2" and not records["s1"].get("done"):
        raise DemoError("S2 requires a completed S1")
    if record.get("done"):
        return record
    client = _client()
    if not record.get("dag_run_id"):
        _airflow("dags", "unpause", DAG_ID)
        run_id = f"demo_{step}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        record = dict(dag_run_id=run_id, conf=CYCLES[step], before=_snapshot(client),
                      triggered_at=_now())
        write(step, record)  # before triggering: a rerun waits for this DagRun, never a second
        _airflow("dags", "trigger", DAG_ID, "-r", run_id, "-c", json.dumps(CYCLES[step]))
        log.info("Triggered %s with %s", run_id, CYCLES[step])
    run_id, deadline = record["dag_run_id"], time.monotonic() + TIMEOUT[step]
    while True:
        run = _dag_run(run_id)
        if run is None:
            raise DemoError(f"DagRun {run_id} not found")
        if run["state"] in ("success", "failed"):
            break
        if time.monotonic() > deadline:
            raise DemoError(f"DagRun {run_id} is still {run['state']} after "
                            f"{TIMEOUT[step] // 60} min; see Airflow, then rerun this step")
        log.info("%s: %s %s", run_id, run["state"],
                 {k: v for k, v in sorted(run["tasks"].items()) if v})
        time.sleep(15)
    after = _snapshot(client)
    record.update(run=run, after=after, dag_runs=_all_runs(), finished_at=_now())
    wrong = check_cycle(step, run, record["before"], after)
    summary = run.get("notify") or {}
    if not wrong and step == "s2":
        if summary.get("gate_stage") != "Staging":
            record["outcome"] = "candidate rejected by the quality gate"
            write(step, record)
            raise DemoError(f"Quality gate rejected version {summary.get('model_version')}: "
                            f"{summary.get('gate_reason')}. There is no Staging model for S3; "
                            "the thresholds are not changed")
        record["model_b"] = _model_record(client, summary["model_version"])
    record.update(problems=wrong, done=not wrong)
    write(step, record)
    if wrong:
        raise DemoError(f"{step} DagRun {run_id}: {'; '.join(wrong)}")
    return record


# S3 ----------------------------------------------------------------------------------------
def _module(*args: str) -> dict:
    """python -m <module> ...; the JSON object it prints on stdout. Logs pass through."""
    result = subprocess.run([sys.executable, "-m", *args], stdout=subprocess.PIPE, text=True,
                            check=False)
    if result.returncode != 0:
        raise ModuleFailed(args[0], result.returncode)
    start = result.stdout.find("{")
    return json.loads(result.stdout[start:]) if start >= 0 else {}


def show_share(router: str) -> list:
    """Dynamic share: POST /config to DEMO_SHARE and back, before the experiment."""
    status, config = _call(router, "/config")
    original, steps = config["traffic_b"], []
    for share in (DEMO_SHARE, original):
        status, answer = _call(router, "/config", {"traffic_b": share})
        if status != 200 or answer.get("effective_traffic_b") != share:
            raise DemoError(f"POST /config {share}: HTTP {status}, {answer}")
        steps.append({k: answer.get(k) for k in ("config_version", "traffic_b",
                                                  "effective_traffic_b", "mode", "changed")})
    return steps


def check_decision(decision: str, a: int, b: int, stages: dict) -> list:
    """Stages after the applied decision: promote -> B Production, A Archived; reject -> A
    stays Production, B Archived. Nothing may stay in Staging."""
    production, archived = (b, a) if decision == "promote" else (a, b)
    wrong = []
    if stages["Production"] != [production]:
        wrong.append(f"Production {stages['Production']}, expected [{production}]")
    if archived not in stages["Archived"] or stages["Staging"]:
        wrong.append(f"Archived {stages['Archived']}, Staging {stages['Staging']}; expected "
                     f"{archived} in Archived and no Staging")
    return wrong


def wait_after(moment: datetime, seconds: int) -> None:
    """Sleep until the local clock is `seconds` past `moment` (see Clock jumps above)."""
    left = (moment - datetime.now(timezone.utc)).total_seconds() + seconds
    if left > 0:
        log.info("Traffic starts in %.0f s, %d s after the design was fixed (clock jumps)",
                 left, seconds)
        time.sleep(left)


def _invalid_attempt(record: dict, out: Path) -> None:
    """Data checks rejected the simulation before any statistic: keep its checks apart from
    the analysis folder, record it and let the next run send a new simulation."""
    simulation = record.pop("simulation")
    checks_path = out / "checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    kept = out.with_name(f"{out.name}-invalid-{simulation['simulation_id'][:12]}")
    kept.mkdir(parents=True, exist_ok=True)
    os.replace(checks_path, kept / "checks.json")
    record.setdefault("invalid_attempts", []).append(dict(
        simulation=simulation, checks=(kept / "checks.json").as_posix(), at=_now(),
        failed=[c["name"] for c in checks.get("checks", []) if not c.get("passed")]))
    write("s3_ab", record)
    log.error("Simulation %s failed the data checks %s; no statistics were computed. The "
              "design stays; the next run sends a new simulation",
              simulation["simulation_id"], record["invalid_attempts"][-1]["failed"])


def ab_test(args) -> dict:
    from src.analysis.design import TRAFFIC_B, fixed_at, load_design

    records, _ = _verified_records()
    s0, s2, record = records["s0_init"], records["s2"], records["s3_ab"]
    if not s2.get("done"):
        raise DemoError("S3 requires a completed S2")
    if record.get("done"):
        return record
    router, client = args.router_url, _client()
    a, b = s0["model_a"]["version"], s2["model_b"]["version"]
    design_path = DEMO / "ab_design.json"
    if not design_path.exists():
        stages = _stages(client)["stages"]
        if (stages["Production"], stages["Staging"]) != ([a], [b]):
            raise DemoError(f"Registry holds Production {stages['Production']}, Staging "
                            f"{stages['Staging']}; S3 needs A v{a} and B v{b}")
        record["reload"] = _router_view(reload_router(router, a, b))
        status, config = _call(router, "/config")
        if config.get("traffic_b") != TRAFFIC_B or config.get("mode") != "ab":
            raise DemoError(f"Router share {config.get('traffic_b')} (mode "
                            f"{config.get('mode')}); the design assumes {TRAFFIC_B}. Set "
                            "MODEL_B_TRAFFIC_SHARE and restart the router")
        record["share_change"] = show_share(router)
        experiment = f"e2e-{datetime.now(timezone.utc):%Y%m%d}-v{a}-v{b}"
        _module("src.analysis.design", "--root", s0["root"], "--date", s0["date"],
                "--experiment-id", experiment, "--salt", config["salt"],
                "--revision", "Плановый MDE унаследован из принятой методики до запуска трафика.",
                "--out", design_path.as_posix())
        write("s3_ab", record)
    design, digest = load_design(design_path)
    for side, expected in (("model_a", s0["model_a"]), ("model_b", s2["model_b"])):
        if any(design[side][key] != expected[key] for key in ("version", "run_id")):
            raise DemoError(f"{design_path} compares another {side} version or run_id")
    size = design["sample_size"]
    record.update(design_path=design_path.as_posix(), design_sha256=digest,
                  experiment_id=design["experiment_id"], salt=design["routing"]["salt"],
                  required_per_group=size["required_per_group"],
                  expected_per_group=size["expected_per_group"], sufficient=size["sufficient"])
    write("s3_ab", record)
    if not size["sufficient"]:
        raise DemoError(f"The design needs {size['required_per_group']} users per group, the "
                        f"A/B sample gives {size['expected_per_group']}. No traffic was sent; "
                        "the MDE and the hypotheses are not changed here")
    if "simulation" not in record:
        _, config = _call(router, "/config")
        if config.get("salt") != design["routing"]["salt"]:
            raise DemoError(f"Router salt {config.get('salt')} differs from the design")
        wait_after(fixed_at(design), CLOCK_GAP)
        summary = _module("src.router.simulate_traffic", "--url", router,
                          "--root", s0["root"], "--date", s0["date"])
        record["simulation"] = summary
        write("s3_ab", record)
    out = f"logs/ab-analysis/{design['experiment_id']}"
    try:
        result = _module("src.analysis", "--design", design_path.as_posix(), "--out", out,
                         "--simulation-id", record["simulation"]["simulation_id"], "--apply")
    except ModuleFailed as exc:
        if exc.code == DATA_CHECKS_FAILED and (Path(out) / "checks.json").exists():
            _invalid_attempt(record, Path(out))
        raise
    stages = _stages(client)["stages"]
    wrong = check_decision(result["decision"], a, b, stages)
    record.update(analysis=result, analysis_out=out, registry=stages, problems=wrong)
    if not wrong:
        production = stages["Production"][0]
        record["router_after"] = _router_view(reload_router(router, production, None))
    record.update(done=not wrong, finished_at=_now())
    write("s3_ab", record)
    if wrong:
        raise DemoError(f"Stages do not follow the decision {result['decision']}: {wrong}")
    return record


def summary(args) -> dict:
    found, state = _verified_records()
    if not found["s3_ab"].get("done"):
        raise DemoError("Summary requires a completed S3")
    found["s3_ab"].update(registry=state["stages"], aliases=state["aliases"])
    found["s0_init"]["model_a"]["stage"] = (
        "Production" if found["s0_init"]["model_a"]["version"] in state["stages"]["Production"]
        else "Archived")
    short = dict(
        s0=found["s0_init"].get("model_a"),
        s1={k: (found["s1"].get("run") or {}).get("notify", {}).get(k) for k in
            ("dag_run_id", "drift", "score_psi", "max_feature_psi", "retraining")},
        s2={k: (found["s2"].get("run") or {}).get("notify", {}).get(k) for k in
            ("dag_run_id", "drift", "score_psi", "drift_reasons", "mlflow_run_id",
             "model_version", "gate_decision", "gate_stage")},
        s3={k: found["s3_ab"].get(k) for k in
            ("experiment_id", "required_per_group", "expected_per_group", "simulation",
             "invalid_attempts", "analysis", "registry", "aliases")},
        done={step: bool(record.get("done")) for step, record in found.items()})
    write("summary", short)
    return short


STEPS = {"init": init, "s1": cycle, "s2": cycle, "s3": ab_test, "summary": summary}
RECORDS = {"init": "s0_init", "s1": "s1", "s2": "s2", "s3": "s3_ab"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.demo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--router-url", default=os.environ.get("DEMO_ROUTER_URL",
                                                               "http://router:5001"))
    args = parser.parse_args(argv)
    try:
        result = STEPS[args.step](args)
    except DemoError as exc:
        log.error("%s: %s", args.step, exc)
        return 1
    if args.step != "summary":
        result = dict(step=args.step, done=True, record=(DEMO / f"{RECORDS[args.step]}.json")
                      .as_posix())
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.exit(main())
