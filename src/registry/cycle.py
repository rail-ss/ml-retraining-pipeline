"""Retraining cycle up to Staging. Promotion is left to the A/B decision (Issue 7)."""

import json
from pathlib import Path

from src.registry.lifecycle import MODEL_NAME, evaluate_candidate, register_model


def pinned_version(report_path, version: str | None = None) -> str:
    """Dataset version of the report at the start of a cycle; `version` must match it."""
    found = json.loads(Path(report_path).read_text(encoding="utf-8"))["dataset"]["version"]
    if version is not None and version != found:
        raise ValueError(f"Report points to dataset version {found}, expected {version}")
    return found


def run_cycle(report_path, run_name: str, *, version: str | None = None,
              name: str = MODEL_NAME) -> dict:
    """Retrain on Current of a drift report, register the run and apply the quality gate.

    The dataset version is pinned when the cycle starts. Training and the gate both refuse
    a report that points to another version by then, and the gate also refuses a report
    whose drift scenario, intensity or seed differ from the candidate's training run.
    """
    from src.training import retrain  # PyCaret is imported only when a cycle really runs

    version = pinned_version(report_path, version)
    run_id = retrain(report_path, run_name, sample="current", version=version)
    model_version = register_model(run_id, name=name)
    result = evaluate_candidate(model_version, report_path, data_version=version, name=name)
    return dict(result, run_id=run_id, data_version=version)
