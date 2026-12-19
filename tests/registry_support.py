"""In-memory stand-ins for the MLflow registry API and a small synthetic drift report."""

import copy
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from src.data.prepare import BILLS, FEATURES, PAYMENTS, STATUS
from src.drift.storage import save_batch

DAY = "2026-12-18"


def run(run_id, params, metrics=None, status="FINISHED", lifecycle="active",
        artifacts=("model/MLmodel",)):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status=status, lifecycle_stage=lifecycle,
                             artifact_uri=f"mlflow-artifacts:/1/{run_id}/artifacts"),
        data=SimpleNamespace(params=dict(params), metrics=dict(metrics or {}), tags={}),
        artifacts=artifacts)


def missing(what):
    return MlflowException(f"{what} not found", error_code=RESOURCE_DOES_NOT_EXIST)


# client.fail key for the attempt mark stored right before a transition request.
# Failing it proves that the request was never sent.
ATTEMPT = ("set_registered_model_tag", "attempt")


def _attempt_mark(key, value):
    if key != "pending_operation":
        return False
    plan = json.loads(value)
    return plan.get("attempt") is not None and not plan.get("applied")


class FakeClient:
    """Implements the subset of MlflowClient used by src.registry, with MLflow semantics
    for archive_existing_versions, aliases and last_updated_timestamp (changed by stage
    transitions and description updates only). Like the SQL store, one write takes the
    current millisecond for every version it changes; `step=0` freezes the clock, so two
    writes get equal values. `fail` maps a method to a one-shot error."""

    def __init__(self, runs=()):
        self.runs = {r.info.run_id: r for r in runs}
        self.models = {}
        self.fail = {}
        self.calls = []
        self.clock = 1_700_000_000_000
        self.step = 1

    def _touch(self, *versions):
        self.clock += self.step
        for mv in versions:
            mv.last_updated_timestamp = self.clock

    def _call(self, method, key=None):
        """`fail` keys are a method name or (method, tag key), e.g. a single version tag."""
        self.calls.append(method)
        for trigger in ((method, key), method):
            if trigger in self.fail:
                raise self.fail.pop(trigger)

    def _model(self, name):
        if name not in self.models:
            raise missing(name)
        return self.models[name]

    def _version(self, name, version):
        versions = self._model(name).versions
        if int(version) not in versions:
            raise missing(f"{name} v{version}")
        return versions[int(version)]

    def get_run(self, run_id):
        self._call("get_run")
        if run_id not in self.runs:
            raise missing(run_id)
        return copy.deepcopy(self.runs[run_id])

    def list_artifacts(self, run_id, path):
        self._call("list_artifacts")
        return [SimpleNamespace(path=p) for p in self.runs[run_id].artifacts
                if p.startswith(path + "/")]

    def get_registered_model(self, name):
        self._call("get_registered_model")
        model = self._model(name)
        return SimpleNamespace(name=name, tags=dict(model.tags), aliases=dict(model.aliases))

    def create_registered_model(self, name, tags=None, description=None):
        self._call("create_registered_model")
        self.models[name] = SimpleNamespace(tags=dict(tags or {}), aliases={}, versions={},
                                            description=description)

    def set_registered_model_tag(self, name, key, value):
        self._call("set_registered_model_tag", ATTEMPT[1] if _attempt_mark(key, value) else key)
        assert len(str(value)) <= 5000
        self._model(name).tags[key] = str(value)

    def delete_registered_model_tag(self, name, key):
        self._call("delete_registered_model_tag")
        self._model(name).tags.pop(key, None)

    def search_model_versions(self, filter_string):
        self._call("search_model_versions")
        match = re.fullmatch(r"name='([^']+)'(?: and run_id='([^']+)')?", filter_string)
        name, run_id = match.groups()
        if name not in self.models:
            return []
        return [self._snapshot(name, v) for v in self.models[name].versions.values()
                if run_id is None or v.run_id == run_id]

    def _snapshot(self, name, mv):
        aliases = [a for a, v in self.models[name].aliases.items() if int(v) == int(mv.version)]
        return SimpleNamespace(**{**copy.deepcopy(vars(mv)), "aliases": aliases})

    def create_model_version(self, name, source, run_id=None, tags=None, **_):
        self._call("create_model_version")
        model = self._model(name)
        number = len(model.versions) + 1
        assert all(isinstance(v, str) for v in (tags or {}).values())
        model.versions[number] = SimpleNamespace(
            name=name, version=str(number), source=source, run_id=run_id, status="READY",
            current_stage="None", tags=dict(tags or {}), description="")
        self._touch(model.versions[number])
        return self._snapshot(name, model.versions[number])

    def get_model_version(self, name, version):
        self._call("get_model_version")
        return self._snapshot(name, self._version(name, version))

    def set_model_version_tag(self, name, version, key, value):
        self._call("set_model_version_tag", key)
        assert isinstance(value, str) and len(value) <= 5000
        self._version(name, version).tags[key] = value

    def update_model_version(self, name, version, description=None):
        self._call("update_model_version")
        self._version(name, version).description = description
        self._touch(self._version(name, version))

    def transition_model_version_stage(self, name, version, stage, archive_existing_versions=False):
        self._call("transition_model_version_stage")
        target = self._version(name, version)
        changed = [target]
        if archive_existing_versions and stage in ("Production", "Staging"):
            for other in self._model(name).versions.values():
                if other is not target and other.current_stage == stage:
                    other.current_stage = "Archived"
                    changed.append(other)
        target.current_stage = stage
        self._touch(*changed)
        return target  # MlflowClient returns the updated ModelVersion

    def set_registered_model_alias(self, name, alias, version):
        self._call("set_registered_model_alias", alias)
        self._version(name, version)
        self._model(name).aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self._call("delete_registered_model_alias")
        del self._model(name).aliases[alias]


def credit_frame(n=900, seed=0) -> pd.DataFrame:
    """Valid synthetic clients whose default depends on PAY_0. Every profile is unique."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "LIMIT_BAL": 10_000.0 + np.arange(n) * 10, "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n), "AGE": rng.integers(21, 70, n),
        **{name: rng.integers(-2, 10, n) for name in STATUS},
        **{name: rng.integers(-500, 50_000, n).astype(float) for name in BILLS},
        **{name: rng.integers(0, 5_000, n).astype(float) for name in PAYMENTS},
    })[list(FEATURES)]
    noisy = rng.random(n) < .15
    frame["default"] = ((frame["PAY_0"] >= 1) ^ noisy).astype(int)
    frame["user_id"] = np.arange(n) + 100_000
    frame["SEX"] = 1
    return frame


def publish(root, scenario="limit_shift", intensity=.35, seed=0):
    frame = credit_frame(seed=seed)
    parts = dict(reference=frame.iloc[:400], current=frame.iloc[400:700], ab=frame.iloc[700:])
    report = save_batch(parts, dict(date=DAY, scenario=scenario, intensity=intensity,
                                    random_state=42), root)
    return root / "reports" / f"drift_{DAY}.json", report["dataset"]


def params(dataset, sample, *, session_id=42, scenario="limit_shift", intensity=.35,
           threshold=.5, **extra):
    return dict(sample=sample, sha256=dataset["sha256"][sample], version=dataset["version"],
                date=DAY, session_id=str(session_id), split_seed="42", scenario=scenario,
                intensity=str(intensity), threshold=str(threshold), **extra)


class ScoreModel:
    """Deterministic pyfunc stand-in. kind: good, bad, nan, range, labels, crash."""

    def __init__(self, kind="good", threshold=.5):
        self.kind, self.threshold, self.seen = kind, threshold, []

    def predict(self, frame):
        self.seen.append(frame.copy())
        if self.kind == "crash":
            raise RuntimeError("inference failed")
        p = ((frame["PAY_0"] + 2) / 11).astype(float)
        if self.kind == "bad":
            p = 1 - p
        out = pd.DataFrame({"probability": p, "prediction": (p >= self.threshold).astype(int)},
                           index=frame.index)
        if self.kind == "nan":
            out.iloc[0, 0] = np.nan
        if self.kind == "range":
            out.iloc[0, 0] = 1.5
        if self.kind == "labels":
            out.iloc[0, 1] = 2
        return out
