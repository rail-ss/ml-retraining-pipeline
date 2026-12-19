"""Steps of the retraining DAG: thin orchestration over src.data, src.drift, src.training
and src.registry. Every step takes and returns small JSON dicts (Airflow XCom); the data
stays on the shared `data/` volume.

Chain of evidence, each link checked by the next step:

    DagRun -> cycle -> immutable report snapshot -> dataset version -> drifted Current
           -> training intent -> MLflow run -> registered version -> quality gate -> summary

Cycle: DAG ID, logical date (`ds`), scenario, intensity, split seed, SHA-256 of the raw
workbook and, for isolated checks only, a namespace. The same cycle always maps to the
directory `<root>/cycles/<cycle_id>/` and to the MLflow run names
`retraining_pipeline__<cycle_id>__<attempt>`, whatever the DagRun, the try number or the
clock. Other parameters for the same date form a different cycle: a result of one scenario
is never reused for another.

Every check_drift execution publishes the dated report of the cycle (`reports/`, the latest
pointer, Issue 2 layout) and an immutable snapshot `snapshots/<version>/` holding the same
report and data. Its XCom pins the snapshot by path and SHA-256, so a historical DagRun keeps
working after a later run republished the pointer. Training and the gate read the snapshot.

The decision of a report is checked against its own PSI values with the Issue 2 rule
(src.drift.check.decide), and every result derived from the report (reasons, PSI, Production
version used for scoring) against the report, so a consistently edited decision is refused.

retrain writes an intent `attempts/<attempt>.json` (DagRun, try, data version, snapshot path
and SHA-256) before it trains, and names the run after the attempt. A run whose XCom was lost
is found by the cycle prefix and keeps the DagRun of its intent as origin; DagRuns that reuse
it are recorded apart. One check, verify_run, proves the origin of a run wherever it is used:
recovery in retrain and evaluate_and_register before any registry write. It requires a
matching intent, the original snapshot the intent names (by SHA-256 and content), origin tags
equal to the intent, FINISHED status, the cycle's training data and a logged model.
"""

import hashlib
import json
import logging
import math
import os
import re
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.data.prepare import FEATURES, RAW, SEED, load_data, split_data
from src.data.scenarios import apply_drift
from src.drift.check import check_drift, decide
from src.drift.storage import NAMES as SPLITS
from src.drift.storage import load_batch, save_batch
from src.pipeline.params import DAG_ID

log = logging.getLogger(__name__)
# Model downloads would print a progress bar line per artifact into the task log.
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "data" / "pipeline"
RAW_PATH = PROJECT / RAW
PREPARED = (*SPLITS, "current_scenario")
MODEL_NAME = "credit-default-model"
SNAPSHOTS, ATTEMPTS = "snapshots", "attempts"
_HEX32, _HEX64 = re.compile("[0-9a-f]{32}"), re.compile("[0-9a-f]{64}")
_ATTEMPT = re.compile("[0-9a-f]{12}")
_NAMESPACE = re.compile("[a-z0-9][a-z0-9-]{0,39}")
CHECK_KEYS = ("cycle_id", "drift", "report_path", "report_sha256", "data_version",
              "dataset_sha256", "context")
CONTEXT_KEYS = ("date", "scenario", "intensity", "random_state", "raw_sha256", "fingerprint",
                "namespace", "clean_current_sha256", "scenario_sha256")
# Results of check_drift copied from its report; each must equal the pinned report.
DERIVED_KEYS = ("reasons", "significant_keys", "significant_features", "max_feature_psi", "psi",
                "score_psi", "target_psi", "score_model")
INTENT_KEYS = ("attempt_id", "run_name", "cycle_id", "dag_id", "dag_run_id", "logical_date",
               "try_number", "data_version", "report_path", "report_sha256", "created_at")
ORIGIN_TAGS = ("airflow.dag_id", "airflow.run_id", "airflow.logical_date", "pipeline.cycle_id",
               "pipeline.attempt_id", "pipeline.training_try")
REUSE_LOG = 20  # DagRuns kept in the pipeline.reused_by tag of a run


class CandidateRunError(RuntimeError):
    """The MLflow run cannot be proven to be the candidate of this cycle."""


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _client(client=None):
    if client is not None:
        return client
    from mlflow import MlflowClient

    uri = os.environ["MLFLOW_TRACKING_URI"]
    return MlflowClient(uri, uri)


def cycle_identity(day: str, scenario: str, intensity: float, *, raw_sha256: str,
                   random_state: int = SEED, namespace: str | None = None) -> dict:
    """Stable key of one logical retraining cycle. No try number, run ID or clock.

    `namespace` separates isolated checks (tests/verify_pipeline.py) from regular cycles:
    its cycles, directories and run names never coincide with those of the DAG.
    """
    day = date.fromisoformat(day).isoformat()
    key = dict(dag_id=DAG_ID, date=day, scenario=scenario, intensity=float(intensity),
               random_state=random_state, raw_sha256=raw_sha256)
    if namespace is not None:
        if not isinstance(namespace, str) or not _NAMESPACE.fullmatch(namespace):
            raise ValueError(f"Invalid namespace {namespace!r}: lowercase letters, digits, '-'")
        key["namespace"] = namespace  # absent for the DAG: its fingerprints stay unchanged
    fingerprint = sha256(json.dumps(key, sort_keys=True).encode())[:16]
    cycle_id = f"{day}_{scenario}_{fingerprint[:12]}"
    if namespace is not None:
        cycle_id = f"{namespace}.{cycle_id}"
    return dict(key, namespace=namespace, fingerprint=fingerprint, cycle_id=cycle_id)


def run_name(cycle_id: str) -> str:
    """Name prefix of the MLflow runs of a cycle; each run adds `__<attempt>`."""
    return f"{DAG_ID}__{cycle_id}"


def _write_once(path: Path, content: bytes) -> None:
    """Write atomically. Identical content is kept, different content is refused."""
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"{path} exists with other content. The cycle is not "
                               "reproducible; inspect it instead of overwriting")
        return
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                      allow_nan=False).encode("utf-8") + b"\n"


def prepare_data(day: str, scenario: str, intensity: float, *, root: Path = DEFAULT_ROOT,
                 raw_path: Path = RAW_PATH, namespace: str | None = None) -> dict:
    """Split the raw workbook (seed 42) and apply the scenario to Current.

    Stores clean Reference, Current, A/B and the scenario sample of Current in
    `<root>/cycles/<cycle_id>/prepared/`. The raw workbook is only read.
    """
    raw_sha256 = sha256(Path(raw_path).read_bytes())
    identity = cycle_identity(day, scenario, intensity, raw_sha256=raw_sha256,
                              namespace=namespace)
    parts = split_data(load_data(raw_path), SEED)
    # apply_drift owns the scenario rules: an invalid intensity stops here, before training.
    shifted = apply_drift(parts["current"], scenario, intensity, random_state=SEED)
    directory = Path(root) / "cycles" / identity["cycle_id"] / "prepared"
    directory.mkdir(parents=True, exist_ok=True)
    hashes, rows = {}, {}
    for name, frame in {**parts, "current_scenario": shifted}.items():
        content = _csv(frame)
        _write_once(directory / f"{name}.csv", content)
        hashes[name], rows[name] = sha256(content), len(frame)
    result = dict(identity, prepared_dir=directory.as_posix(), sha256=hashes, rows=rows,
                  current_default_rate=float(shifted["default"].mean()))
    _write_once(directory / "manifest.json",
                json.dumps(result, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    log.info("Prepared cycle %s: scenario=%s intensity=%s rows=%s default rate of Current=%.4f",
             identity["cycle_id"], scenario, intensity, rows, result["current_default_rate"])
    return result


def _load_prepared(prepared: dict) -> dict:
    """Prepared frames, each checked against the SHA-256 that prepare_data returned."""
    if not isinstance(prepared, dict) or not {"cycle_id", "prepared_dir", "sha256"} <= set(prepared):
        raise ValueError(f"Missing or invalid prepare_data result: {prepared!r}")
    directory = Path(prepared["prepared_dir"])
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest != prepared:
        raise ValueError(f"{directory} does not hold the data prepared for this run")
    frames = {}
    for name in PREPARED:
        content = (directory / f"{name}.csv").read_bytes()
        if sha256(content) != prepared["sha256"][name]:
            raise ValueError(f"Checksum mismatch for prepared {name}")
        frames[name] = pd.read_csv(BytesIO(content))
    expected = apply_drift(frames["current"], prepared["scenario"], prepared["intensity"],
                           random_state=prepared["random_state"])
    if sha256(_csv(expected)) != prepared["sha256"]["current_scenario"]:
        raise ValueError("Scenario sample does not follow from clean Current")
    return frames


def production_scores(reference: pd.DataFrame, current: pd.DataFrame, *,
                      name: str = MODEL_NAME, client=None, loader=None):
    """P(default=1) of the Production version on both samples, or None without Production.

    Feeds the score PSI rule of thresholds.json (prediction drift). Server errors raise:
    an unavailable model never turns into "no drift".
    """
    from src.registry import evaluation, registry_state
    from src.registry.gate import validate_output
    from src.training.data import inputs

    client = _client(client)
    production = registry_state(name, client=client)["stages"]["Production"]
    if not production:
        log.warning("No Production version of %s: score PSI is not available", name)
        return None, None, None
    mv = client.get_model_version(name, str(production[0]))
    model = (loader or evaluation.load_pyfunc)(f"models:/{name}/{mv.version}")
    scores = []
    for frame in (reference, current):
        features = inputs(frame)
        output = validate_output(model.predict(features.copy()), features.index)
        scores.append(output["probability"].to_numpy(dtype=float))
    return *scores, dict(name=name, version=int(mv.version), run_id=mv.run_id)


def _log_report(report: dict) -> None:
    lines = [f"{key:<10} PSI={value['psi']:.6f} level={value['level']}"
             for key, value in sorted(report["features"].items(),
                                      key=lambda item: -item[1]["psi"])]
    score = report["score"]
    log.info("PSI by feature (thresholds %s / %s):\n%s", report["thresholds"]["moderate"],
             report["thresholds"]["significant"], "\n".join(lines))
    log.info("Score PSI=%s, target PSI=%s (diagnostic, no vote)",
             "n/a" if score is None else f"{score['psi']:.6f} level={score['level']}",
             report["target_psi"])
    log.info("Significant key features %s (need %s); decision drift=%s, reasons=%s",
             report["significant_keys"], report["thresholds"]["min_features"],
             report["drift"], report["reasons"])


def _snapshot(cycle: Path, published: dict) -> tuple[Path, str]:
    """Immutable copy of one publication: `snapshots/<version>/` in the Issue 2 layout.

    The dated report of the cycle is a pointer that the next publication replaces; the
    snapshot is never rewritten, so load_batch on it always returns the pinned data.
    """
    version = published["dataset"]["version"]
    root = cycle / SNAPSHOTS / version
    source = cycle / "data" / "processed" / version
    target = root / "data" / "processed" / version
    target.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        content = (source / f"{name}.csv").read_bytes()
        if sha256(content) != published["dataset"]["sha256"][name]:
            raise RuntimeError(f"Published {name} of version {version} changed before the snapshot")
        _write_once(target / f"{name}.csv", content)
    body = _json(published)
    path = root / "reports" / f"drift_{published['date']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_once(path, body)
    return path, sha256(body)


def check_drift_step(prepared: dict, *, dag_run_id: str | None = None,
                     name: str = MODEL_NAME, scorer=production_scores) -> dict:
    """PSI of the prepared Current against Reference by the Issue 2 rules, report published.

    Each execution publishes a new dataset version of identical content: the dated report
    of the cycle points to it, and an immutable snapshot keeps it for this DagRun. The
    returned result pins the snapshot (path and SHA-256) and the cycle context.
    """
    frames = _load_prepared(prepared)
    reference, current = frames["reference"], frames["current_scenario"]
    reference_scores, current_scores, score_model = scorer(reference, current, name=name)
    report = check_drift(reference, current, reference_scores=reference_scores,
                         current_scores=current_scores)
    report.update(date=prepared["date"], scenario=prepared["scenario"],
                  intensity=float(prepared["intensity"]), random_state=prepared["random_state"],
                  current_default_rate=prepared["current_default_rate"],
                  pipeline=dict(dag_id=DAG_ID, dag_run_id=dag_run_id,
                                cycle_id=prepared["cycle_id"],
                                namespace=prepared.get("namespace"),
                                fingerprint=prepared["fingerprint"],
                                raw_sha256=prepared["raw_sha256"],
                                prepared_sha256=prepared["sha256"], score_model=score_model))
    cycle = Path(prepared["prepared_dir"]).parent
    published = save_batch({key: frames[key] for key in SPLITS}, report, cycle)
    dataset = published["dataset"]
    if dataset["sha256"] != {key: prepared["sha256"][key] for key in SPLITS}:
        raise RuntimeError("Published splits differ from the prepared data")
    report_path, report_sha256 = _snapshot(cycle, published)
    _log_report(published)
    features = published["features"]
    context = dict(date=prepared["date"], scenario=prepared["scenario"],
                   intensity=float(prepared["intensity"]),
                   random_state=prepared["random_state"], raw_sha256=prepared["raw_sha256"],
                   fingerprint=prepared["fingerprint"], namespace=prepared.get("namespace"),
                   clean_current_sha256=prepared["sha256"]["current"],
                   scenario_sha256=prepared["sha256"]["current_scenario"])
    result = dict(cycle_id=prepared["cycle_id"], drift=published["drift"],
                  reasons=published["reasons"], report_path=report_path.as_posix(),
                  report_sha256=report_sha256,
                  latest_report_path=(cycle / "reports" / f"drift_{prepared['date']}.json").as_posix(),
                  data_version=dataset["version"], dataset_sha256=dataset["sha256"],
                  context=context, significant_keys=published["significant_keys"],
                  significant_features=published["significant_features"],
                  max_feature_psi=max(value["psi"] for value in features.values()),
                  psi={key: round(value["psi"], 6) for key, value in features.items()},
                  score_psi=None if published["score"] is None else published["score"]["psi"],
                  target_psi=published["target_psi"], score_model=score_model)
    log.info("Report snapshot %s (sha256 %s), dataset version %s; latest pointer %s",
             result["report_path"], report_sha256, dataset["version"],
             result["latest_report_path"])
    return result


def _same_number(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def _check_context(check: dict) -> dict:
    context = check["context"]
    if not isinstance(context, dict) or set(context) != set(CONTEXT_KEYS):
        raise ValueError(f"Missing or incomplete cycle context: {context!r}")
    identity = cycle_identity(context["date"], context["scenario"], context["intensity"],
                              raw_sha256=context["raw_sha256"],
                              random_state=context["random_state"],
                              namespace=context["namespace"])
    if identity["cycle_id"] != check["cycle_id"] or identity["fingerprint"] != context["fingerprint"]:
        raise ValueError(f"Cycle context {context!r} does not define cycle {check['cycle_id']}")
    return context


def _snapshot_data(path: Path, context: dict) -> None:
    """Pinned CSVs by checksum, and the scenario sample derived from clean Current once."""
    parts, report = load_batch(path.parent.parent, context["date"])
    shifted = apply_drift(parts["current"], report["scenario"], report["intensity"],
                          random_state=report["random_state"])
    if sha256(_csv(shifted)) != context["scenario_sha256"]:
        raise ValueError(f"The drifted Current of {path} differs from the sample checked by "
                         "PSI in this cycle")


def _snapshot_path(check: dict, version: str, cycle: Path | None = None) -> Path:
    cycle = Path(check["report_path"]).parents[3] if cycle is None else cycle
    return cycle / SNAPSHOTS / version / "reports" / f"drift_{check['context']['date']}.json"


def _decision_errors(report: dict) -> list:
    """Differences between the stored decision and the Issue 2 rule applied to the stored PSI."""
    try:
        stored = report["features"]
        if set(stored) != set(FEATURES):
            return ["features"]
        # check_drift orders features as FEATURES; the JSON snapshot sorts its keys.
        features = {key: stored[key]["psi"] for key in FEATURES}
        score = report["score"]["psi"] if report.get("score") is not None else None
        decision = decide(features, score)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"decision cannot be recomputed: {exc}"]
    wrong = [key for key in ("drift", "reasons", "significant_keys", "significant_features",
                             "thresholds", "score", "score_available")
             if report.get(key) != decision[key]]
    levels = {key: value["level"] for key, value in decision["features"].items()}
    if {key: value.get("level") for key, value in report["features"].items()} != levels:
        wrong.append("feature levels")
    return wrong


def _report_errors(report: dict, check: dict, version: str) -> list:
    """Fields of a published report that contradict the cycle of `check` (dataset `version`)."""
    context = check["context"]
    pipeline, dataset = report.get("pipeline") or {}, report.get("dataset") or {}
    expected = dict(cycle_id=check["cycle_id"], version=version,
                    dataset_sha256=check["dataset_sha256"], date=context["date"],
                    scenario=context["scenario"], random_state=context["random_state"],
                    fingerprint=context["fingerprint"], raw_sha256=context["raw_sha256"],
                    namespace=context["namespace"], clean_current=context["clean_current_sha256"],
                    scenario_sample=context["scenario_sha256"])
    actual = dict(cycle_id=pipeline.get("cycle_id"), version=dataset.get("version"),
                  dataset_sha256=dataset.get("sha256"), date=report.get("date"),
                  scenario=report.get("scenario"), random_state=report.get("random_state"),
                  fingerprint=pipeline.get("fingerprint"), raw_sha256=pipeline.get("raw_sha256"),
                  namespace=pipeline.get("namespace"),
                  clean_current=(dataset.get("sha256") or {}).get("current"),
                  scenario_sample=(pipeline.get("prepared_sha256") or {}).get("current_scenario"))
    wrong = sorted(key for key in expected if actual[key] != expected[key])
    if not _same_number(report.get("intensity"), context["intensity"]):
        wrong.append("intensity")
    return wrong + [f"decision ({item})" for item in _decision_errors(report)]


def _derived(report: dict) -> dict:
    """What check_drift_step copies from the report into its result."""
    features, score = report["features"], report.get("score")
    return dict(reasons=report["reasons"], significant_keys=report["significant_keys"],
                significant_features=report["significant_features"],
                max_feature_psi=max(value["psi"] for value in features.values()),
                psi={key: round(value["psi"], 6) for key, value in features.items()},
                score_psi=None if score is None else score["psi"],
                target_psi=report.get("target_psi"),
                score_model=(report.get("pipeline") or {}).get("score_model"))


def validate_check(check, *, data: bool = True) -> dict:
    """A check_drift result that still matches its immutable snapshot, or ValueError.

    Checks the report bytes against the pinned SHA-256, the report fields against the
    cycle context, the stored decision against the Issue 2 rule applied to the stored PSI,
    every result derived from the report (decision, reasons, PSI, scoring Production) against
    the report, the context against the cycle ID and, with `data`, the snapshot CSVs and the
    drifted Current that training will build from them. A missing or damaged result never
    means "no drift".
    """
    if not isinstance(check, dict) or not set(CHECK_KEYS) | set(DERIVED_KEYS) <= set(check):
        raise ValueError(f"Missing or incomplete check_drift result: {check!r}")
    if type(check["drift"]) is not bool:
        raise ValueError(f"check_drift returned drift={check['drift']!r}, expected a boolean")
    if not isinstance(check["data_version"], str) or not _HEX32.fullmatch(check["data_version"]):
        raise ValueError(f"Invalid dataset version {check['data_version']!r}")
    if not isinstance(check["report_sha256"], str) or not _HEX64.fullmatch(check["report_sha256"]):
        raise ValueError(f"Invalid report checksum {check['report_sha256']!r}")
    context = _check_context(check)
    path = Path(str(check["report_path"]))
    if (len(path.parents) < 5 or path != _snapshot_path(check, check["data_version"],
                                                         path.parents[3])
            or path.parents[3].name != check["cycle_id"]):
        raise ValueError(f"{path} is not the snapshot of version {check['data_version']} "
                         f"in cycle {check['cycle_id']}")
    try:
        body = path.read_bytes()
        report = json.loads(body)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read drift report {path}: {exc}") from exc
    if sha256(body) != check["report_sha256"]:
        raise ValueError(f"{path} changed after publication (SHA-256 differs from the pinned "
                         "value). Inspect the cycle; a new check_drift creates a new snapshot")
    wrong = _report_errors(report, check, check["data_version"])
    if report.get("drift") != check["drift"]:
        wrong.append("drift")
    try:
        derived = _derived(report)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path} lacks the drift results: {exc}") from exc
    wrong += [f"result {key}" for key in DERIVED_KEYS
              if not _same_result(check[key], derived[key])]
    if wrong:
        raise ValueError(f"{path} does not match the check_drift result of this cycle: {wrong}")
    if data:
        _snapshot_data(path, context)
    return check


def _same_result(a, b) -> bool:
    """Equality of JSON results; numbers equal up to float rounding of the JSON round trip."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_result(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_result(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _same_number(a, b)
    return a == b


def branch_on_drift(check) -> str:
    check = validate_check(check)
    task = "retrain" if check["drift"] else "skip_retraining"
    log.info("drift=%s (%s) -> %s", check["drift"], check.get("reasons"), task)
    return task


def _cycle_dir(check: dict) -> Path:
    return Path(check["report_path"]).parents[3]


def _cycle_runs(client, prefix: str) -> list:
    """Active parent runs of the training experiment named `<prefix>` or `<prefix>__*`."""
    from mlflow.entities import ViewType

    from src.training.run import EXPERIMENT

    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    # '_' is a LIKE wildcard: the search is a superset, the exact prefix is checked here.
    runs = client.search_runs([experiment.experiment_id],
                              filter_string=f"tags.`mlflow.runName` LIKE '{prefix}%'",
                              run_view_type=ViewType.ACTIVE_ONLY, max_results=200)
    return [run for run in runs if "mlflow.parentRunId" not in run.data.tags
            and (run.data.tags.get("mlflow.runName") == prefix
                 or run.data.tags.get("mlflow.runName", "").startswith(prefix + "__"))]


def _new_attempt(check: dict, *, dag_run_id: str, logical_date: str,
                 try_number: int | None) -> dict:
    """Record who trains, before the run exists. The run name carries the attempt ID."""
    attempt_id = uuid4().hex[:12]
    intent = dict(attempt_id=attempt_id, run_name=f"{run_name(check['cycle_id'])}__{attempt_id}",
                  cycle_id=check["cycle_id"], dag_id=DAG_ID, dag_run_id=dag_run_id,
                  logical_date=logical_date, try_number=try_number,
                  data_version=check["data_version"], report_path=check["report_path"],
                  report_sha256=check["report_sha256"], created_at=_now())
    directory = _cycle_dir(check) / ATTEMPTS
    directory.mkdir(parents=True, exist_ok=True)
    _write_once(directory / f"{attempt_id}.json", _json(intent))
    return intent


def _origin(intent: dict) -> dict:
    """Origin tags of a run, taken from its training intent."""
    return {"airflow.dag_id": intent["dag_id"], "airflow.run_id": intent["dag_run_id"],
            "airflow.logical_date": intent["logical_date"], "pipeline.cycle_id": intent["cycle_id"],
            "pipeline.attempt_id": intent["attempt_id"],
            "pipeline.training_try": str(intent["try_number"])}


def _intent_errors(intent, check: dict, attempt_id: str, name: str) -> list:
    """Fields of a training intent that contradict the run and the cycle of `check`."""
    if not isinstance(intent, dict) or set(intent) != set(INTENT_KEYS):
        return [f"fields {sorted(intent) if isinstance(intent, dict) else intent!r}"]
    wrong = [key for key, value in dict(attempt_id=attempt_id, run_name=name,
                                        cycle_id=check["cycle_id"], dag_id=DAG_ID).items()
             if intent[key] != value]
    for key in ("dag_run_id", "logical_date", "created_at"):
        if not isinstance(intent[key], str) or not intent[key]:
            wrong.append(key)
    if intent["try_number"] is not None and (type(intent["try_number"]) is not int
                                             or intent["try_number"] < 1):
        wrong.append("try_number")
    if not isinstance(intent["data_version"], str) or not _HEX32.fullmatch(intent["data_version"]):
        return wrong + ["data_version"]
    if not isinstance(intent["report_sha256"], str) or not _HEX64.fullmatch(intent["report_sha256"]):
        wrong.append("report_sha256")
    if (not isinstance(intent["report_path"], str)
            or Path(intent["report_path"]) != _snapshot_path(check, intent["data_version"])):
        wrong.append("report_path (not the snapshot of its data_version in this cycle)")
    return wrong


def _training_snapshot(intent: dict, check: dict, run_id: str) -> None:
    """The snapshot the intent trained on: pinned bytes, this cycle, same splits, same data.

    A repeated check_drift publishes a new version of identical content, so the snapshot of
    the intent may differ from the current one: it is compared with its own SHA-256 from
    the intent and with the splits and context of this cycle, never with the hash of the
    current snapshot.
    """
    path = Path(intent["report_path"])
    try:
        body = path.read_bytes()
        report = json.loads(body)
    except (OSError, ValueError) as exc:
        raise CandidateRunError(f"Training snapshot {path} of run {run_id} is unreadable: "
                                f"{exc}") from exc
    if sha256(body) != intent["report_sha256"]:
        raise CandidateRunError(f"Training snapshot {path} of run {run_id} differs from the "
                                "SHA-256 recorded in its training intent")
    wrong = _report_errors(report, check, intent["data_version"])
    if report.get("drift") is not True:
        wrong.append("drift (training needs a drift decision)")
    if wrong:
        raise CandidateRunError(f"Training snapshot {path} of run {run_id} contradicts this "
                                f"cycle: {wrong}")
    try:
        _snapshot_data(path, check["context"])
    except (OSError, ValueError, KeyError) as exc:
        raise CandidateRunError(f"Data of training snapshot {path} of run {run_id}: {exc}") from exc


def verify_run(run, check: dict, *, client, tagged: bool = True) -> dict:
    """Prove that `run` is the candidate of the cycle; return its training intent.

    The one origin check of a candidate, used by retrain (new and recovered runs) and by
    evaluate_and_register before any registry write. Required: FINISHED, active, a parent
    run of the training experiment, named after an attempt of this cycle whose intent file
    describes it (attempt, cycle, DAG, DagRun, try, data version, snapshot path and SHA-256);
    that snapshot still pinned, of this cycle and with its splits; MLflow origin tags equal
    to the intent (all present when `tagged`; retrain passes False only before it writes
    missing tags); parameters of the training data equal to the snapshot; an MLflow model.
    Missing or contradictory evidence raises CandidateRunError.
    """
    from src.training.run import EXPERIMENT

    info, tags, params = run.info, run.data.tags, run.data.params
    run_id, cycle_id = info.run_id, check["cycle_id"]
    context = check["context"]
    if info.status != "FINISHED" or getattr(info, "lifecycle_stage", "active") != "active":
        raise CandidateRunError(f"Run {run_id} is {info.status}/"
                                f"{getattr(info, 'lifecycle_stage', '?')}, expected FINISHED/active")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None or str(info.experiment_id) != str(experiment.experiment_id):
        raise CandidateRunError(f"Run {run_id} is not in experiment {EXPERIMENT}")
    if "mlflow.parentRunId" in tags:
        raise CandidateRunError(f"Run {run_id} is a child run, not a training run")
    name, prefix = tags.get("mlflow.runName", ""), run_name(cycle_id) + "__"
    attempt_id = name[len(prefix):] if name.startswith(prefix) else ""
    if not _ATTEMPT.fullmatch(attempt_id):
        raise CandidateRunError(f"Run {run_id} is named {name!r}, not an attempt of cycle "
                                f"{cycle_id}; its origin cannot be proven")
    path = _cycle_dir(check) / ATTEMPTS / f"{attempt_id}.json"
    try:
        intent = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CandidateRunError(f"No readable training intent {path} for run {run_id}: {exc}") from exc
    wrong = _intent_errors(intent, check, attempt_id, name)
    if wrong:
        raise CandidateRunError(f"Training intent {path} does not describe run {run_id} of "
                                f"cycle {cycle_id}: {wrong}")
    origin = _origin(intent)
    conflicts = {key: tags[key] for key, value in origin.items()
                 if key in tags and tags[key] != value}
    missing = [key for key in origin if key not in tags] if tagged else []
    if conflicts or missing:
        raise CandidateRunError(f"Origin tags of run {run_id} contradict its training intent "
                                f"{attempt_id}: {conflicts or ''} {missing and f'missing {missing}' or ''}")
    _training_snapshot(intent, check, run_id)
    expected = dict(sample="current", sha256=context["clean_current_sha256"],
                    scenario=context["scenario"], split_seed=str(context["random_state"]),
                    date=context["date"], version=intent["data_version"])
    actual = {key: params.get(key) for key in expected}
    if actual != expected or not _same_number(params.get("intensity"), context["intensity"]):
        raise CandidateRunError(f"Run {run_id} was trained on {actual}, intensity "
                                f"{params.get('intensity')}; the cycle expects {expected}, "
                                f"intensity {context['intensity']}")
    if "model/MLmodel" not in {a.path for a in client.list_artifacts(run_id, "model")}:
        raise CandidateRunError(f"Run {run_id} has no MLflow model at artifact path 'model'")
    return intent


def retrain_step(check: dict, *, dag_run_id: str, logical_date: str,
                 try_number: int | None = None, client=None, trainer=None) -> dict:
    """Candidate run of the cycle: the one finished run of the cycle, else a new training.

    A FINISHED run is searched by the cycle prefix first, so a repeat after a lost XCom or
    a cleared task does not train a second candidate. Runs of interrupted attempts
    (RUNNING, FAILED, KILLED) are never reused. Origin tags come from the training intent,
    never from the DagRun that recovers the run; recoveries go to pipeline.reused_by.
    """
    check = validate_check(check)
    if not check["drift"]:
        raise ValueError("retrain called without drift")
    client = _client(client)
    prefix = run_name(check["cycle_id"])
    runs = _cycle_runs(client, prefix)
    finished = [run for run in runs if run.info.status == "FINISHED"]
    if len(finished) > 1:
        listed = ", ".join(run.info.run_id for run in finished)
        raise CandidateRunError(f"Several finished runs of {prefix}: {listed}. Choose by hand")
    stale = [f"{run.info.run_id} {run.info.status}" for run in runs
             if run.info.status != "FINISHED"]
    if stale:
        log.warning("Earlier attempts of %s left unfinished runs, not reused: %s", prefix, stale)
    if finished:
        run, reused = finished[0], True
        log.info("Found finished run %s of cycle %s, no new training", run.info.run_id,
                 check["cycle_id"])
    else:
        if trainer is None:
            from src.training import retrain as trainer
        intent = _new_attempt(check, dag_run_id=dag_run_id, logical_date=logical_date,
                              try_number=try_number)
        log.info("Training candidate %s on dataset version %s (intent %s)", intent["run_name"],
                 check["data_version"], intent["attempt_id"])
        run_id = trainer(check["report_path"], intent["run_name"], sample="current",
                         version=check["data_version"])
        run, reused = client.get_run(run_id), False
    intent = verify_run(run, check, client=client, tagged=False)
    run_id = run.info.run_id
    present = client.get_run(run_id).data.tags
    for key, value in _origin(intent).items():
        if key not in present:
            client.set_tag(run_id, key, value)
    run = client.get_run(run_id)
    verify_run(run, check, client=client)  # the same proof evaluate_and_register requires
    present = run.data.tags
    reused_by = json.loads(present.get("pipeline.reused_by", "[]"))
    if reused:
        reused_by = (reused_by + [dict(dag_run_id=dag_run_id, at=_now())])[-REUSE_LOG:]
        client.set_tag(run_id, "pipeline.reused_by", json.dumps(reused_by))
    log.info("MLflow run_id=%s (reused=%s), trained by DagRun %s (attempt %s, try %s)", run_id,
             reused, intent["dag_run_id"], intent["attempt_id"], intent["try_number"])
    return dict(run_id=run_id, run_name=intent["run_name"], reused=reused,
                cycle_id=check["cycle_id"], data_version=check["data_version"],
                report_path=check["report_path"], attempt_id=intent["attempt_id"],
                trained_by_dag_run=intent["dag_run_id"],
                training_data_version=intent["data_version"])


def _trained_errors(trained, check: dict) -> list:
    """Fields of a retrain result that do not belong to the check_drift result `check`."""
    if not isinstance(trained, dict):
        return [f"result {trained!r}"]
    expected = dict(cycle_id=check["cycle_id"], data_version=check["data_version"],
                    report_path=check["report_path"])
    wrong = [key for key, value in expected.items() if trained.get(key) != value]
    if not _HEX32.fullmatch(str(trained.get("run_id"))):
        wrong.append("run_id")
    return wrong


def _prepared_errors(prepared, check: dict) -> list:
    """Fields of a prepare_data result that belong to another cycle than `check`."""
    if not isinstance(prepared, dict):
        return [f"result {prepared!r}"]
    context = check["context"]
    expected = dict(cycle_id=check["cycle_id"], date=context["date"],
                    scenario=context["scenario"], random_state=context["random_state"],
                    raw_sha256=context["raw_sha256"], fingerprint=context["fingerprint"],
                    namespace=context["namespace"])
    wrong = [key for key, value in expected.items() if prepared.get(key) != value]
    if not _same_number(prepared.get("intensity"), context["intensity"]):
        wrong.append("intensity")
    hashes = prepared.get("sha256") if isinstance(prepared.get("sha256"), dict) else {}
    if (hashes.get("current"), hashes.get("current_scenario")) != (
            context["clean_current_sha256"], context["scenario_sha256"]):
        wrong.append("sha256")
    if Path(str(prepared.get("prepared_dir"))) != _cycle_dir(check) / "prepared":
        wrong.append("prepared_dir")
    return wrong


GATE_KEYS = ("version", "stage", "gate_decision", "gate_reason_code", "gate_basis",
             "candidate_f1", "candidate_roc_auc", "production_f1", "production_roc_auc",
             "delta_f1", "delta_roc_auc", "compared_production_version")
DECIDED = {"passed": "Staging", "rejected": "Archived"}


def _version_number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def evaluate_and_register(check: dict, trained: dict, *, name: str = MODEL_NAME,
                          client=None) -> dict:
    """register_model + evaluate_candidate (Issue 4): Staging or Archived, never Production.

    The run is proven to be this cycle's candidate before any registry write. A rejected
    candidate is a regular outcome. A version decided earlier keeps its decision
    (gate_reused=True); compared_production_version names the Production of that decision,
    production_version the Production when this task ran. Unknown registry outcomes keep
    raising the Issue 4 errors (OperationUnknown and others) until an operator resolves them.
    """
    from src.registry import RegistryStateError, evaluate_candidate, register_model, registry_state

    check = validate_check(check)
    if not check["drift"]:
        raise ValueError("evaluate_and_register called without drift")
    wrong = _trained_errors(trained, check)
    if wrong:
        raise ValueError(f"retrain result {trained!r} does not belong to this check_drift "
                         f"result: {wrong}")
    client = _client(client)
    intent = verify_run(client.get_run(trained["run_id"]), check, client=client)
    recorded = dict(attempt_id=intent["attempt_id"], trained_by_dag_run=intent["dag_run_id"],
                    training_data_version=intent["data_version"])
    if any(key in trained and trained[key] != value for key, value in recorded.items()):
        raise CandidateRunError(f"retrain result {trained!r} contradicts the training intent "
                                f"{intent['attempt_id']} of run {trained['run_id']}")
    production = registry_state(name, client=client)["stages"]["Production"]
    version = register_model(trained["run_id"], name=name, client=client)
    log.info("Run %s (attempt %s) is version %s of %s", trained["run_id"], intent["attempt_id"],
             version, name)
    earlier = client.get_model_version(name, str(version)).tags.get("gate_decision")
    gate = evaluate_candidate(version, check["report_path"], data_version=check["data_version"],
                              name=name, client=client)
    after = registry_state(name, client=client)["stages"]["Production"]
    if after != production:
        raise RegistryStateError(f"Production of {name} changed from {production} to {after} "
                                 "during the cycle; this DAG never promotes. Check other writers")
    result = {key: gate.get(key) for key in GATE_KEYS}
    current = after[0] if after else None
    compared = _version_number(gate.get("compared_production_version"))
    result.update(name=name, run_id=trained["run_id"], gate_reason=(gate["gate_reason"] or "")[:500],
                  gate_reused=earlier in DECIDED, gate_stage=DECIDED.get(gate["gate_decision"]),
                  compared_production_version=compared, production_version=current,
                  comparison_is_current=compared is not None and compared == current)
    log.info("Quality gate of version %s: %s -> %s (%s); %s decision against Production "
             "version %s, Production now version %s", version, result["gate_decision"],
             result["gate_stage"], result["gate_reason"],
             "stored" if result["gate_reused"] else "new", compared, current)
    return result


def registry_now(name: str = MODEL_NAME, *, version=None, client=None) -> dict:
    """Production version and the stage of `version` as the registry holds them now."""
    from src.registry import registry_state

    client = _client(client)
    production = registry_state(name, client=client)["stages"]["Production"]
    stage = None if version is None else client.get_model_version(name, str(version)).current_stage
    return dict(production_version=production[0] if production else None, candidate_stage=stage)


def summary(*, dag_run_id: str, logical_date: str, prepared: dict, check: dict,
            trained: dict | None, gated: dict | None, now: dict | None = None) -> dict:
    """Final record of a run. Inconsistent upstream results raise instead of being hidden.

    Keeps apart: the Production that scored PSI (score_production_version), the one the
    candidate was compared with (gate_compared_production_version, possibly from an
    earlier decision), and the one at summary time (current_production_version, from
    `now`); likewise the stage set by the gate and the current stage of the candidate.
    """
    check = validate_check(check, data=False)
    wrong = _prepared_errors(prepared, check)
    if wrong:
        raise ValueError(f"prepare_data result belongs to another cycle than check_drift: {wrong}")
    if check["drift"] and (trained is None or gated is None):
        raise ValueError("Drift was detected but the retraining results are missing")
    if not check["drift"] and (trained is not None or gated is not None):
        raise ValueError("Retraining results exist for a run without drift")
    if gated is not None:
        wrong = _trained_errors(trained, check)
        if not isinstance(gated, dict) or gated.get("run_id") != trained.get("run_id"):
            wrong.append("gate result of another run")
        elif (gated.get("name") is None or _version_number(gated.get("version")) is None
              or gated.get("gate_decision") not in DECIDED
              or gated.get("gate_stage") != DECIDED[gated["gate_decision"]]):
            wrong.append("gate result")
        if wrong:
            raise ValueError(f"Training and gate results do not belong to this cycle: {wrong}")
    now = now or {}
    score_model = check.get("score_model") or {}
    current = now.get("production_version")
    result = dict(dag_run_id=dag_run_id, logical_date=logical_date, cycle_id=check["cycle_id"],
                  scenario=prepared["scenario"], intensity=prepared["intensity"],
                  drift=check["drift"], drift_reasons=check["reasons"],
                  max_feature_psi=check["max_feature_psi"], score_psi=check["score_psi"],
                  score_production_version=score_model.get("version"),
                  report_path=check["report_path"], report_sha256=check["report_sha256"],
                  data_version=check["data_version"],
                  retraining="performed" if check["drift"] else "skipped: no significant drift",
                  mlflow_run_id=None, run_reused=None, trained_by_dag_run=None, attempt_id=None,
                  model_version=None, gate_decision=None, gate_reason=None,
                  gate_decision_reused=None, gate_stage=None,
                  gate_compared_production_version=None, gate_comparison_is_current=None,
                  model_stage=None, current_production_version=current)
    if gated is not None:
        compared = gated.get("compared_production_version")
        result.update(mlflow_run_id=trained["run_id"], run_reused=trained["reused"],
                      trained_by_dag_run=trained.get("trained_by_dag_run"),
                      attempt_id=trained.get("attempt_id"), model_version=gated["version"],
                      gate_decision=gated["gate_decision"], gate_reason=gated["gate_reason"],
                      gate_decision_reused=gated.get("gate_reused"),
                      gate_stage=gated.get("gate_stage"),
                      gate_compared_production_version=compared,
                      gate_comparison_is_current=(None if current is None or compared is None
                                                  else compared == current),
                      model_stage=now.get("candidate_stage", gated.get("stage")))
    return result
