"""Compute mode: metrics, statistics and the decision of one validated experiment. No writes."""

import hashlib
import json
import math

import numpy as np

from src.analysis import stats
from src.analysis.data import Experiment
from src.analysis.decision import decide
from src.analysis.design import detectable_effect, planned_power
from src.router.balance import BALANCE_ALPHA, BINARY, NUMERIC, _binary, _numeric


def comparability(frame) -> dict:
    """Issue 6 balance checks of AGE, LIMIT_BAL, SEX and the default rate (descriptive)."""
    a, b = frame[frame["variant"] == "A"], frame[frame["variant"] == "B"]
    result = {name: _numeric(a[name], b[name]) for name in NUMERIC}
    result.update({name: _binary(a[name], b[name], value) for name, value in BINARY.items()})
    return dict(alpha=BALANCE_ALPHA, fields=result,
                passed=all(r["passed"] for r in result.values()),
                note="alpha 0.05 per test without multiplicity correction; not a promotion "
                     "condition")


def _clean(value):
    """JSON-safe copy: NaN becomes None, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def canonical(results: dict) -> bytes:
    return json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")


def analyse(experiment: Experiment, design: dict, design_sha256: str) -> tuple[dict, dict]:
    """Return (results, bootstrap distributions). Results carry no timestamps."""
    groups = {v: experiment.group(v) for v in ("A", "B")}
    measured = {v: stats.metrics(g["y"], g["probability"], g["prediction"])
                for v, g in groups.items()}
    users = experiment.frame.groupby("variant")["user_id"].nunique().to_dict()
    srm = stats.srm(users, experiment.config["effective_traffic_b"])
    boot = design["bootstrap"]
    comparison = stats.bootstrap_difference(groups["A"], groups["B"],
                                            iterations=boot["iterations"],
                                            random_state=boot["random_state"])
    distribution = comparison.pop("distribution")
    errors = stats.error_rate_test(measured["A"], measured["B"])
    required = design["sample_size"]["required_per_group"]
    decision = decide(delta_f1=comparison["delta"], p_value=comparison["p_value"],
                      ci_low=comparison["ci_low"], auc_a=measured["A"]["roc_auc"],
                      auc_b=measured["B"]["roc_auc"], srm_p=srm["p_value"],
                      n_a=measured["A"]["n"], n_b=measured["B"]["n"], required=required,
                      alpha=design["alpha"], auc_tolerance=design["auc_tolerance"],
                      srm_alpha=design["srm_alpha"])
    results = _clean(dict(
        experiment_id=design["experiment_id"], design_sha256=design_sha256,
        sources=experiment.sources, config=experiment.config,
        simulation=dict((k, experiment.summary.get(k)) for k in (
            "simulation_id", "rows", "sent", "succeeded", "failed", "variant_mismatches",
            "variants", "succeeded_by_config", "stopped", "config_version", "finished_at")),
        checks=experiment.checks, excluded_requests=experiment.excluded_requests,
        users=dict(total=int(experiment.frame["user_id"].nunique()), **users),
        required_per_group=required,
        planned_power=planned_power(design, measured["A"]["n"], measured["B"]["n"]),
        detectable_effect=detectable_effect(
            design["prior"]["sigma_a"], design["prior"]["sigma_b"], measured["A"]["n"],
            measured["B"]["n"], alpha=design["alpha"], power=design["power"]),
        metrics=measured, differences=stats.differences(measured["A"], measured["B"]),
        bootstrap=comparison, error_rate=errors, srm=srm,
        comparability=comparability(experiment.frame), decision=decision.as_dict()))
    results["results_sha256"] = hashlib.sha256(canonical(results)).hexdigest()
    return results, distribution
