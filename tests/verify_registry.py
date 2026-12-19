"""Registry checks against the real MLflow server of the running stand (not collected by pytest).

controlled  Run the whole lifecycle on a separate registered model with controlled models:
            passed and rejected gate outcomes, Staging replacement, promotion, rollback.
faults      Interrupted writes, stale decisions, swapped reports, transient load errors and
            a wrong baseline, each under its own registered model name <prefix>-<scenario>.
snapshot    Write stages, aliases, tags, history and prediction digests of a registered model.
check       Compare the current state with a snapshot, e.g. after restarting MLflow.
paired      Informational paired bootstrap interval of the metric differences.

Run inside the scheduler container, from /opt/airflow.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.prepare import FEATURES
from src.registry import evaluation, lifecycle
from src.registry.gate import validate_output
from src.registry.lifecycle import (InvalidTransition, NoRollbackTarget, evaluate_candidate,
                                    initialize_baseline, promote_to_production, register_model,
                                    rollback)
from src.training.data import partition, training_data
from src.training.model import DefaultModel

EXPERIMENT = "registry-integration-tests"


class NanModel(mlflow.pyfunc.PythonModel):
    """Controlled invalid output: NaN probabilities."""

    def predict(self, context, model_input):
        return pd.DataFrame({"probability": np.nan, "prediction": 0}, index=model_input.index)


class BrokenModel(mlflow.pyfunc.PythonModel):
    """Controlled deserialization failure."""

    def load_context(self, context):
        raise RuntimeError("controlled load failure")

    def predict(self, context, model_input):
        raise AssertionError("never reached")


def client() -> MlflowClient:
    uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(uri, uri)


def provenance(run_id: str) -> dict:
    """Training data parameters copied from a real run so independence checks apply."""
    keys = ("sample", "version", "sha256", "date", "split_seed", "session_id", "scenario",
            "intensity", "holdout_rows", "holdout_defaults")
    params = client().get_run(run_id).data.params
    return {k: params[k] for k in keys}


def log_controlled(name: str, model, params: dict, artifacts=None) -> str:
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.set_tag("purpose", "controlled registry test, not an AutoML candidate")
        mlflow.pyfunc.log_model("model", python_model=model, artifacts=artifacts)
    return run.info.run_id


def weak_model(report: str, baseline: str, seed: int) -> str:
    """Age-only logistic regression on Reference training rows: a deliberately worse model."""
    frame, _ = training_data(report, "reference", None)
    train = partition(frame, 42)[0]
    pipeline = Pipeline([("age", ColumnTransformer([("keep", "passthrough", ["AGE"])])),
                         ("lr", LogisticRegression(random_state=seed))])
    pipeline.fit(train[list(FEATURES)], train["default"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pipeline.pkl"
        joblib.dump(pipeline, path)
        return log_controlled(f"weak-age-only-{seed}", DefaultModel(.22),
                              {**provenance(baseline), "threshold": .22, "algorithm": "lr_age"},
                              {"pipeline": str(path)})


def copy_of(baseline: str) -> str:
    """A second run serving the identical pipeline and threshold of model A."""
    path = mlflow.artifacts.download_artifacts(f"runs:/{baseline}/model/artifacts/pipeline.pkl")
    threshold = float(client().get_run(baseline).data.params["threshold"])
    return log_controlled("copy-of-model-A", DefaultModel(threshold),
                          {**provenance(baseline), "threshold": threshold, "copied_from": baseline},
                          {"pipeline": path})


def state(name: str) -> dict:
    return lifecycle.registry_state(name)


def step(log: list, title: str, name: str, result=None, **expect) -> None:
    """Record a step and fail on unexpected results: stage, decision, reason prefix, version."""
    current = state(name)
    stages = current["stages"]
    assert len(stages["Production"]) <= 1 and len(stages["Staging"]) <= 1, current
    assert current["pending_operation"] is None, current
    for key, want in expect.items():
        found = result[key]
        ok = found.startswith(want) if key == "gate_reason" else found == want
        assert ok, f"{title}: {key} is {found!r}, expected {want!r}"
    log.append(dict(step=title, result=result, stages=stages, aliases=current["aliases"]))
    print(f"{title}: {json.dumps(result, default=str)[:400]}", file=sys.stderr)


def check_uri(uri: str, sample) -> dict:
    model = mlflow.pyfunc.load_model(uri)
    features = sample.frame[list(FEATURES)]
    output = validate_output(model.predict(features.copy()), features.index)
    digest = hashlib.sha256(output.round(12).to_csv().encode()).hexdigest()
    return dict(uri=uri, rows=len(output), positives=int(output["prediction"].sum()),
                min=float(output["probability"].min()), max=float(output["probability"].max()),
                sha256=digest)


def controlled(args) -> dict:
    name, report, log = args.name, args.report, []
    assert name != lifecycle.MODEL_NAME, "controlled scenarios must not touch the main model"
    assert not state(name)["stages"]["Production"], f"{name} already exists; use a new name"
    gate = lambda version: evaluate_candidate(version, report, name=name)  # noqa: E731
    runs = dict(weak=weak_model(report, args.baseline, 1), nan=None, broken=None,
                copy=copy_of(args.baseline), weak2=weak_model(report, args.baseline, 2))
    runs["nan"] = log_controlled("nan-probabilities", NanModel(),
                                 {**provenance(args.baseline), "threshold": .5})
    runs["broken"] = log_controlled("load-failure", BrokenModel(),
                                    {**provenance(args.baseline), "threshold": .5})
    step(log, "init model A", name, initialize_baseline(args.baseline, name=name))
    step(log, "repeat init", name, initialize_baseline(args.baseline, name=name))
    repeat = register_model(args.repeat, name=name)
    step(log, "register repeat run of A", name,
         dict(version=repeat, again=register_model(args.repeat, name=name)))
    step(log, "gate repeat run of A", name, gate(repeat), stage="Staging", gate_decision="passed")
    for key, reason in (("weak", "f1_below_tolerance"), ("nan", "invalid_predictions"),
                        ("broken", "load_failed")):
        step(log, f"gate {key}", name, gate(register_model(runs[key], name=name)),
             stage="Archived", gate_reason=reason)
    step(log, "gate copy of A", name, gate(register_model(runs["copy"], name=name)),
         stage="Staging", gate_decision="passed")
    sample = evaluation.evaluation_sample(report, 42)
    step(log, "load before promotion", name, [check_uri(f"models:/{name}/{ref}", sample) for ref in
                                             ("Production", "Staging")] +
         [check_uri(f"models:/{name}@{alias}", sample) for alias in ("champion", "challenger")])
    staging = state(name)["stages"]["Staging"][0]
    try:
        promote_to_production(state(name)["stages"]["Archived"][-1], reason="test", name=name)
        raise AssertionError("archived version promoted")
    except InvalidTransition as exc:
        step(log, "refuse promoting a rejected version", name, str(exc))
    step(log, "promote Staging", name,
         promote_to_production(staging, reason="controlled promotion test, no A/B test", name=name),
         version=staging, previous_production=1, changed=True)
    step(log, "gate weak model after promotion", name,
         gate(register_model(runs["weak2"], name=name)), stage="Archived",
         gate_reason="f1_below_tolerance", compared_production_version=str(staging))
    step(log, "rollback", name, rollback(reason="controlled rollback test", name=name),
         version=1, previous_production=staging)
    try:
        rollback(reason="second rollback", name=name)
        raise AssertionError("second rollback found a target")
    except NoRollbackTarget as exc:
        step(log, "repeated rollback has no target", name, str(exc))
    step(log, "load after rollback", name, [check_uri(f"models:/{name}/Production", sample),
                                            check_uri(f"models:/{name}@champion", sample)])
    return dict(name=name, runs=runs, steps=log, snapshot=snapshot_of(name, report))


class Interrupting(MlflowClient):
    """Real MLflow client that fails once on one request: (method, key) or method."""

    def __init__(self, trigger):
        uri = os.environ["MLFLOW_TRACKING_URI"]
        super().__init__(uri, uri)
        self.trigger = trigger

    def _check(self, method, key=None):
        if self.trigger in ((method, key), method):
            self.trigger = None
            raise MlflowException(f"controlled interruption of {method} {key or ''}".strip())

    def transition_model_version_stage(self, *args, **kwargs):
        self._check("transition_model_version_stage")
        return super().transition_model_version_stage(*args, **kwargs)

    def set_model_version_tag(self, name, version, key, value):
        self._check("set_model_version_tag", key)
        return super().set_model_version_tag(name, version, key, value)

    def set_registered_model_alias(self, name, alias, version):
        self._check("set_registered_model_alias", alias)
        return super().set_registered_model_alias(name, alias, version)

    def set_registered_model_tag(self, name, key, value):
        # ("set_registered_model_tag", "attempt"): the mark stored right before a
        # transition request; failing it proves that the request was never sent.
        plan = json.loads(value) if key == lifecycle.PENDING else {}
        attempt = plan.get("attempt") is not None and not plan.get("applied")
        self._check("set_registered_model_tag", "attempt" if attempt else key)
        return super().set_registered_model_tag(name, key, value)


def interrupted(func, trigger, **kwargs) -> str:
    """Call func with a client that fails once, and return the reported error."""
    try:
        func(client=Interrupting(trigger), **kwargs)
    except lifecycle.RegistryError as exc:
        return str(exc)
    raise AssertionError(f"{trigger} did not interrupt {func.__name__}")


def history_ops(name: str, version: int) -> list:
    mv = client().get_model_version(name, str(version))
    return [(e["op"], e["from"], e["to"]) for e in lifecycle.history(mv)]


def faults(args) -> dict:
    """Partial failures, stale decisions, changed inputs and transient errors on the real
    server, each under its own registered model name `<prefix>-<scenario>`."""
    prefix, report, a, repeat, b = args.prefix, args.report, args.baseline, args.repeat, args.b
    log, out = [], {}
    names = {key: f"{prefix}-{key}" for key in ("promote", "alias", "reason", "register",
                                                "stale", "transport", "bootstrap", "pin")}
    for name in names.values():
        assert name != lifecycle.MODEL_NAME and not client().search_model_versions(
            f"name='{name}'"), f"{name} already exists; use a new prefix"
    weak = weak_model(report, a, 3)
    copy = copy_of(a)

    # I4-01: interrupted promotion is completed once, the old Production stays a rollback target.
    name = names["promote"]
    initialize_baseline(a, name=name)
    step(log, "promote: gate repeat of A", name,
         evaluate_candidate(register_model(repeat, name=name), report, name=name),
         stage="Staging")
    error = interrupted(promote_to_production, ("set_model_version_tag", "promotion_basis"),
                        version=2, reason="controlled test", name=name)
    pending = state(name)["pending_operation"]
    step(log, "promote: resumed", name,
         promote_to_production(2, reason="controlled test", name=name), version=2,
         previous_production=1, changed=True, resumed=True)
    out["promote"] = dict(error=error, pending_after_error=pending,
                          history_v1=history_ops(name, 1), history_v2=history_ops(name, 2))
    assert out["promote"]["history_v1"][-1][0] == "replaced_in_production"
    step(log, "promote: rollback to A", name, rollback(reason="controlled test", name=name),
         version=1, previous_production=2)

    # I4-02: interrupted challenger alias during a gate that replaces Staging.
    name = names["alias"]
    initialize_baseline(a, name=name)
    evaluate_candidate(register_model(repeat, name=name), report, name=name)
    v3 = register_model(b, name=name)
    error = interrupted(evaluate_candidate, ("set_registered_model_alias", "challenger"),
                        version=v3, report_path=report, name=name)
    step(log, "alias: resumed gate", name, evaluate_candidate(v3, report, name=name),
         stage="Staging", gate_decision="passed")
    current = state(name)
    assert current["aliases"] == {"champion": 1, "challenger": v3}, current
    assert current["stages"]["Archived"] == [2], current
    description = client().get_model_version(name, str(v3)).description
    assert "stage Staging" in description
    out["alias"] = dict(error=error, state=current, description=description)

    # I4-02: interrupted gate_reason of a rejected candidate keeps the real reason.
    name = names["reason"]
    initialize_baseline(a, name=name)
    v2 = register_model(weak, name=name)
    error = interrupted(evaluate_candidate, ("set_model_version_tag", "gate_reason"),
                        version=v2, report_path=report, name=name)
    step(log, "reason: resumed rejection", name, evaluate_candidate(v2, report, name=name),
         stage="Archived", gate_reason="f1_below_tolerance", gate_basis="measured_degradation")
    out["reason"] = dict(error=error)

    # I4-02: interrupted registration metadata is completed by the repeated call.
    name = names["register"]
    error = interrupted(register_model, ("set_model_version_tag", "model_version"),
                        run_id=copy, name=name)
    version = register_model(copy, name=name)
    mv = client().get_model_version(name, str(version))
    assert mv.tags["model_version"] == str(version) and copy in mv.description
    assert history_ops(name, version) == [("register", None, "None")]
    out["register"] = dict(error=error, version=version, history=history_ops(name, version))

    # I4-03: a stored decision is discarded once Production changed outside src.registry.
    name = names["stale"]
    initialize_baseline(a, name=name)
    v2, v3 = register_model(repeat, name=name), register_model(copy, name=name)
    # Interrupted right before the request (provably unsent). A failed request itself is
    # unknown and needs resolve_unknown, see test_registry_uncertainty.py.
    error = interrupted(evaluate_candidate, ("set_registered_model_tag", "attempt"), version=v2,
                        report_path=report, name=name)
    client().transition_model_version_stage(name, str(v3), "Production",
                                            archive_existing_versions=True)  # as in the UI
    result = evaluate_candidate(v2, report, name=name)
    trace = json.loads(client().get_model_version(name, str(v2)).tags["discarded_operation"])
    assert result["compared_production_version"] == str(v3), result
    assert trace["planned"]["production"] == 1 and trace["found"]["production"] == v3
    step(log, "stale: discarded and re-evaluated", name, result)
    out["stale"] = dict(error=error, trace=trace, result=result)

    # I4-07 and I4-06: a transient load error leaves B retryable; then B is measured on
    # the holdout without profiles seen in training.
    name = names["transport"]
    initialize_baseline(a, name=name)
    v2 = register_model(b, name=name)

    def flaky(uri):
        if uri.endswith(f"/{v2}"):
            raise TimeoutError("controlled read timeout")
        return evaluation.load_pyfunc(uri)
    try:
        evaluate_candidate(v2, report, name=name, loader=flaky)
        raise AssertionError("transient failure produced a decision")
    except evaluation.EvaluationUnavailable as exc:
        error = str(exc)
    mv = client().get_model_version(name, str(v2))
    assert mv.current_stage == "None" and mv.tags["gate_decision"] == "not_evaluated"
    result = evaluate_candidate(v2, report, name=name)
    step(log, "transport: B after retry", name, result, stage="Staging")
    out["transport"] = dict(error=error, result=result)

    # I4-05: model B is never accepted as the baseline of an empty registry.
    name = names["bootstrap"]
    try:
        initialize_baseline(b, name=name)
        raise AssertionError("B accepted as baseline")
    except lifecycle.RegistryError as exc:
        out["bootstrap"] = dict(error=str(exc), versions=len(
            client().search_model_versions(f"name='{name}'")))
    assert out["bootstrap"]["versions"] == 0

    # I4-04: the report is swapped for another dataset version of the same date.
    name = names["pin"]
    initialize_baseline(a, name=name)
    v2 = register_model(b, name=name)
    version = client().get_run(b).data.params["version"]
    swapped = Path(tempfile.mkdtemp(dir=args.scratch))
    shutil.copytree(Path(args.other).parent.parent / "data", swapped / "data")
    (swapped / "reports").mkdir()
    shutil.copy(args.other, swapped / "reports" / Path(args.other).name)
    other = swapped / "reports" / Path(args.other).name
    errors = {}
    for label, kwargs in (("pinned", dict(data_version=version)), ("unpinned", {})):
        try:
            evaluate_candidate(v2, other, name=name, **kwargs)
            raise AssertionError(f"{label}: swapped report accepted")
        except ValueError as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"
    assert client().get_model_version(name, str(v2)).current_stage == "None"
    shutil.rmtree(swapped)
    out["pin"] = dict(candidate_version=version, errors=errors)
    return dict(prefix=prefix, controlled_runs=dict(weak=weak, copy=copy), steps=log,
                scenarios=out, snapshots={n: snapshot_of(n, report) for k, n in names.items()
                                          if k not in ("bootstrap", "register")})


def snapshot_of(name: str, report: str) -> dict:
    mlflow_client = client()
    sample = evaluation.evaluation_sample(report, 42)
    current = state(name)
    versions = {}
    for mv in mlflow_client.search_model_versions(f"name='{name}'"):
        versions[mv.version] = dict(stage=mv.current_stage, run_id=mv.run_id, tags=mv.tags,
                                    description=mv.description, aliases=sorted(mv.aliases))
    loads = []
    for ref in ("Production", "Staging"):
        if current["stages"][ref]:
            loads.append(check_uri(f"models:/{name}/{ref}", sample))
    for alias in sorted(current["aliases"]):
        loads.append(check_uri(f"models:/{name}@{alias}", sample))
    return dict(state=current, versions=dict(sorted(versions.items(), key=lambda i: int(i[0]))),
                loads=loads)


def paired(args) -> dict:
    """Informational paired bootstrap of candidate - Production on the gate's rows.
    The quality gate itself compares point estimates, as Issue 4 specifies."""
    from sklearn.metrics import f1_score, roc_auc_score

    api = client()
    versions = [api.get_model_version(args.name, str(i))
                for i in (args.production, args.candidate)]
    prod, cand = [api.get_run(mv.run_id) for mv in versions]
    tags = versions[1].tags
    sample, error, _ = evaluation.comparison_sample(
        cand, prod, args.report, tags.get("eval_data_version"))
    if error:
        raise evaluation.IndependenceError(error)
    if (tags.get("compared_production_run_id") != prod.info.run_id
            or tags.get("eval_holdout_sha256", sample.meta["holdout_sha256"])
            != sample.meta["holdout_sha256"]):
        raise ValueError("Different Production or holdout from the recorded gate")
    recorded = tags["eval_sha256"]
    if recorded not in (sample.meta["sha256"], sample.meta["holdout_sha256"]):
        raise ValueError("Evaluation digest differs from the recorded gate")
    features, y = sample.frame[list(FEATURES)], sample.frame["default"].to_numpy()
    out = {v: validate_output(evaluation.load_pyfunc(f"models:/{args.name}/{v}")
                              .predict(features.copy()), features.index,
                              evaluation.threshold(run.data.params))
           for v, run in ((args.production, prod), (args.candidate, cand))}
    metrics = {str(v): dict(f1=f1_score(y, pred.prediction),
                            roc_auc=roc_auc_score(y, pred.probability))
               for v, pred in out.items()}

    def deltas(idx):
        a, b = out[args.production].iloc[idx], out[args.candidate].iloc[idx]
        return (f1_score(y[idx], b.prediction) - f1_score(y[idx], a.prediction),
                roc_auc_score(y[idx], b.probability) - roc_auc_score(y[idx], a.probability))
    rng = np.random.default_rng(42)
    draws = np.array([deltas(rng.integers(0, len(y), len(y))) for _ in range(args.repeats)])
    point = deltas(np.arange(len(y)))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return dict(rows=len(y), defaults=int(y.sum()), repeats=args.repeats, seed=42,
                eval_sha256=sample.meta["sha256"], recorded_sha256=recorded,
                historical=recorded != sample.meta["sha256"], metrics=metrics,
                share_either_below_minus_001=float((draws < -.01).any(axis=1).mean()),
                delta_f1=dict(point=point[0], low=low[0], high=high[0]),
                delta_roc_auc=dict(point=point[1], low=low[1], high=high[1]),
                share_delta_f1_below_minus_001=float((draws[:, 0] < -.01).mean()),
                share_delta_auc_below_minus_001=float((draws[:, 1] < -.01).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    boot = commands.add_parser("paired")
    boot.add_argument("--name", required=True)
    boot.add_argument("--report", required=True)
    boot.add_argument("--production", required=True)
    boot.add_argument("--candidate", required=True)
    boot.add_argument("--repeats", type=int, default=10000)
    run = commands.add_parser("controlled")
    run.add_argument("--name", required=True)
    run.add_argument("--report", required=True)
    run.add_argument("--baseline", required=True)
    run.add_argument("--repeat", required=True)
    fault = commands.add_parser("faults")
    fault.add_argument("--prefix", required=True)
    fault.add_argument("--report", required=True)
    fault.add_argument("--other", required=True, help="report of another dataset version")
    fault.add_argument("--baseline", required=True)
    fault.add_argument("--repeat", required=True)
    fault.add_argument("--b", required=True, help="run of the real candidate B")
    fault.add_argument("--scratch", default="/tmp")
    for command in ("snapshot", "check"):
        sub = commands.add_parser(command)
        sub.add_argument("--name", required=True)
        sub.add_argument("--report", required=True)
        if command == "check":
            sub.add_argument("expected", help="snapshot JSON written before")
    args = parser.parse_args()
    if args.command == "paired":
        result = paired(args)
    elif args.command == "controlled":
        result = controlled(args)
    elif args.command == "faults":
        result = faults(args)
    elif args.command == "snapshot":
        result = snapshot_of(args.name, args.report)
    else:
        expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
        current = snapshot_of(args.name, args.report)
        if "pending_operation" not in expected["state"]:  # snapshot of the first version
            assert current["state"].pop("pending_operation") is None
        assert current == expected, "registry state differs from the snapshot"
        result = dict(name=args.name, identical=True, versions=len(current["versions"]),
                      loads=current["loads"])
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
