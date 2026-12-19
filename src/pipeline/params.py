"""Run parameters of the retraining DAG. Standard library only: safe to import while parsing."""

from math import isfinite
from numbers import Real

DAG_ID = "retraining_pipeline"
# Every scenario accepted by src.data.scenarios.apply_drift (checked by the tests).
SCENARIOS = ("none", "age_shift", "limit_shift", "class_balance")
DEFAULTS = {"scenario": "none", "intensity": 0}


def validate_params(params: dict, conf: dict | None = None) -> dict:
    """Scenario and intensity of a run, before any data is read.

    `conf` is the DagRun configuration: a key other than scenario or intensity is refused,
    so a mistyped name is not silently replaced by its default. Scenario-specific ranges
    (whole years, shares, relative increases) are checked by apply_drift in prepare_data.
    """
    unknown = sorted(set(conf or {}) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown run parameters {unknown}; allowed: {sorted(DEFAULTS)}")
    scenario, intensity = params.get("scenario"), params.get("intensity")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}, got {scenario!r}")
    if isinstance(intensity, bool) or not isinstance(intensity, Real) or not isfinite(intensity):
        raise ValueError(f"intensity must be a finite number, got {intensity!r}")
    return {"scenario": scenario, "intensity": float(intensity)}
