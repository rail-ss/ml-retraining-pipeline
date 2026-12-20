"""Explicit apply mode: record the A/B result in MLflow and move the stages it decides.

Order: (0) the result must belong to the design it is applied with (`check_result`):
experiment, design hash, both models, routing, sample size, bootstrap and a decision that
the rule reproduces from the result's own numbers; otherwise InvalidResult and nothing is
written. (1) The Registry must hold exactly the experiment's versions (Production = A,
Staging = B, aliases mirroring them) or the state this same decision leaves behind;
anything else is a stale decision and nothing is written. (2) One MLflow run per
experiment and result: a repeat finds it by tags and creates no second run. (3) The
Registry is checked again right before the stage change, which goes through the Issue 4
lifecycle: `promote_to_production` with a fixed operation_id (its gate must have been
evaluated against the current Production), or `archive_challenger` with the expected
Production of the experiment; both are idempotent, so a repeat never moves a version again.
If the Registry changed in between, no stage and no version tag is written and the run is
tagged `ab_application=not_applied`. (4) `ab_*` version tags on A and B; gate tags
(`gate_*`, `candidate_*`, ...) are untouched.
"""

import hashlib
import json
import logging
import math
from pathlib import Path

from src.analysis.compute import canonical
from src.analysis.decision import decide
from src.registry import lifecycle
from src.registry.lifecycle import ARCHIVED, PRODUCTION, STAGING

log = logging.getLogger(__name__)

EXPERIMENT = "credit-default-ab-analysis"
MODEL_KEYS = ("name", "version", "run_id", "threshold")


class StaleDecision(RuntimeError):
    """The Registry no longer holds the versions the experiment compared."""


class InvalidResult(ValueError):
    """The result does not belong to the design it is applied with, or contradicts itself."""


def _close(x, y) -> bool:
    return (isinstance(x, (int, float)) and isinstance(y, (int, float))
            and math.isclose(x, y, rel_tol=0, abs_tol=1e-12))


def check_result(results: dict, design: dict, design_sha256: str) -> None:
    """Prove that `results` were computed from this design; raise InvalidResult otherwise.

    Checked before any write: experiment and design hash, the result hash over its content,
    both models (name, version, run_id, threshold), routing, required sample size and
    bootstrap settings of the design, and the decision recomputed by the rule from the
    result's metrics, bootstrap and SRM with the design's parameters.
    """
    problems = []

    def need(ok, text):
        if not ok:
            problems.append(text)

    body = {k: v for k, v in results.items() if k != "results_sha256"}
    need(results.get("experiment_id") == design["experiment_id"],
         f"experiment {results.get('experiment_id')} != design {design['experiment_id']}")
    need(results.get("design_sha256") == design_sha256,
         "result was computed from another design file (design_sha256 differs)")
    need(results.get("results_sha256") == hashlib.sha256(canonical(body)).hexdigest(),
         "results_sha256 does not match the result content")
    config = results.get("config") or {}
    for side in ("model_a", "model_b"):
        got = {k: (config.get(side) or {}).get(k) for k in MODEL_KEYS}
        want = {k: design[side][k] for k in MODEL_KEYS}
        need(got == want and want["name"] == design["model_name"],
             f"{side} of the result {got} != design {want}")
    routing = design["routing"]
    need(all(config.get(k) == routing[k] for k in ("salt", "traffic_b", "mode"))
         and config.get("effective_traffic_b") == routing["traffic_b"],
         "routing of the result differs from the design")
    required = design["sample_size"]["required_per_group"]
    need(results.get("required_per_group") == required, "required sample size differs")
    boot = results.get("bootstrap") or {}
    need(boot.get("iterations") == design["bootstrap"]["iterations"]
         and boot.get("random_state") == design["bootstrap"]["random_state"],
         "bootstrap settings differ from the design")
    if problems:
        raise InvalidResult("; ".join(problems))
    try:
        _check_decision(results, design, boot, required, need)
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"result is incomplete: {type(exc).__name__}: {exc}")
    if problems:
        raise InvalidResult("; ".join(problems))


def _check_decision(results, design, boot, required, need) -> None:
    m = results["metrics"]
    need(_close(boot["f1_a"], m["A"]["f1"]) and _close(boot["f1_b"], m["B"]["f1"])
         and _close(boot["delta"], m["B"]["f1"] - m["A"]["f1"]),
         "bootstrap point estimates differ from the metrics")
    expected = decide(delta_f1=boot["delta"], p_value=boot["p_value"], ci_low=boot["ci_low"],
                      auc_a=m["A"]["roc_auc"], auc_b=m["B"]["roc_auc"],
                      srm_p=results["srm"]["p_value"], n_a=m["A"]["n"], n_b=m["B"]["n"],
                      required=required, alpha=design["alpha"],
                      auc_tolerance=design["auc_tolerance"],
                      srm_alpha=design["srm_alpha"]).as_dict()
    stored = results["decision"]
    need(stored.get("decision") == expected["decision"]
         and stored.get("conclusion") == expected["conclusion"]
         and [(c["name"], c["passed"]) for c in stored.get("conditions", [])]
         == [(c["name"], c["passed"]) for c in expected["conditions"]],
         f"stored decision {stored.get('decision')} is not what the rule gives "
         f"({expected['decision']})")


def operation_id(experiment_id: str) -> str:
    return f"{experiment_id}-promote"


def registry_reason(results: dict) -> str:
    """Deterministic reason text: the same results always give the same reason."""
    d, boot = results["decision"], results["bootstrap"]
    return (f"A/B {results['experiment_id']}: {d['conclusion']} ({d['decision']}); "
            f"dF1 {boot['delta']:+.4f}, 95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}], "
            f"p {boot['p_value']:.4f}; failed: "
            + (",".join(c["name"] for c in d["conditions"] if not c["passed"]) or "none"))


def _versions(client, name, design):
    a = client.get_model_version(name, str(design["model_a"]["version"]))
    b = client.get_model_version(name, str(design["model_b"]["version"]))
    if a.run_id != design["model_a"]["run_id"] or b.run_id != design["model_b"]["run_id"]:
        raise StaleDecision("Registry versions point to other runs than the design")
    return a, b


def check_registry(client, name: str, design: dict, results: dict) -> str:
    """'before' (apply), 'applied' (this decision is already in place) or StaleDecision."""
    state = lifecycle.registry_state(name, client=client)
    if state["pending_operation"] is not None:
        raise StaleDecision(f"Interrupted {state['pending_operation']} operation: run "
                            "`python -m src.registry recover` and analyse again")
    a, b = _versions(client, name, design)
    va, vb = int(a.version), int(b.version)
    stages, aliases = state["stages"], state["aliases"]
    if (stages[PRODUCTION] == [va] and stages[STAGING] == [vb]
            and aliases == {"champion": va, "challenger": vb}):
        return "before"
    promote = results["decision"]["decision"] == "promote"
    tags = client.get_registered_model(name).tags
    if promote:
        receipt = json.loads(tags.get(f"promote.{operation_id(results['experiment_id'])}", "{}"))
        if (stages[PRODUCTION] == [vb] and va in stages[ARCHIVED] and not stages[STAGING]
                and aliases == {"champion": vb}
                and (receipt.get("result") or {}).get("version") == vb):
            return "applied"
    else:
        last = max(lifecycle.history(b), key=lambda e: e["seq"], default={})
        if (stages[PRODUCTION] == [va] and vb in stages[ARCHIVED] and not stages[STAGING]
                and aliases == {"champion": va} and last.get("op") == "ab_rejected"
                and b.tags.get("archive_basis") == registry_reason(results)):
            return "applied"
    raise StaleDecision(f"Registry {stages}, aliases {aliases} does not match the experiment "
                        f"(Production {va}, Staging {vb}) nor its applied decision")


def _flat(prefix: str, values: dict) -> dict:
    return {f"{prefix}{k}": float(v) for k, v in values.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}


def _roc_auc_metrics(boot: dict) -> dict:
    auc = boot.get("roc_auc")
    if not auc:
        return {}
    return dict(delta_roc_auc=auc["delta"], delta_roc_auc_ci_low=auc["ci_low"],
                delta_roc_auc_ci_high=auc["ci_high"],
                delta_roc_auc_p_value_two_sided=auc["p_value_two_sided"])


def log_run(results: dict, design: dict, artifacts: Path, *, client) -> tuple[str, bool]:
    """One run per experiment and result hash. Returns (run_id, created)."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = (experiment.experiment_id if experiment
                     else client.create_experiment(EXPERIMENT))
    found = client.search_runs([experiment_id],
                               f"tags.ab_experiment_id = '{results['experiment_id']}'")
    for run in found:
        if run.data.tags.get("ab_results_sha256") != results["results_sha256"]:
            raise StaleDecision(f"Run {run.info.run_id} holds another result of this "
                                "experiment; results are not overwritten")
        if run.info.status == "FINISHED":
            return run.info.run_id, False
    run = client.create_run(experiment_id, run_name=results["experiment_id"], tags={
        "ab_experiment_id": results["experiment_id"],
        "ab_results_sha256": results["results_sha256"]})
    run_id = run.info.run_id
    try:
        params = dict(
            model_name=design["model_name"], model_a_version=design["model_a"]["version"],
            model_a_run_id=design["model_a"]["run_id"],
            model_a_threshold=design["model_a"]["threshold"],
            model_b_version=design["model_b"]["version"],
            model_b_run_id=design["model_b"]["run_id"],
            model_b_threshold=design["model_b"]["threshold"],
            salt=design["routing"]["salt"], traffic_b=design["routing"]["traffic_b"],
            alpha=design["alpha"], power=design["power"], mde=design["mde"],
            initial_mde=design.get("design_history", {}).get("initial_mde"),
            required_per_group=design["sample_size"]["required_per_group"],
            auc_tolerance=design["auc_tolerance"], srm_alpha=design["srm_alpha"],
            bootstrap_iterations=design["bootstrap"]["iterations"],
            bootstrap_random_state=design["bootstrap"]["random_state"],
            design_sha256=results["design_sha256"], data_version=design["data"]["version"],
            simulation_id=results["sources"]["simulation_id"],
            config_version=results["config"]["config_version"])
        for key, value in params.items():
            client.log_param(run_id, key, value)
        metrics = {**_flat("a_", results["metrics"]["A"]), **_flat("b_", results["metrics"]["B"])}
        metrics.update({f"diff_{k}": v["absolute"] for k, v in results["differences"].items()
                        if v["absolute"] == v["absolute"]})
        boot, err, srm = results["bootstrap"], results["error_rate"], results["srm"]
        metrics.update(delta_f1=boot["delta"], delta_f1_ci_low=boot["ci_low"],
                       delta_f1_ci_high=boot["ci_high"], delta_f1_p_value=boot["p_value"],
                       error_rate_chi2=err["statistic"], error_rate_p_value=err["p_value"],
                       srm_chi2=srm["statistic"], srm_p_value=srm["p_value"],
                       **_roc_auc_metrics(boot),
                       required_per_group=design["sample_size"]["required_per_group"])
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        decision = results["decision"]
        client.set_tag(run_id, "ab_decision", decision["decision"])
        client.set_tag(run_id, "ab_conclusion", decision["conclusion"])
        client.set_tag(run_id, "ab_reason", decision["reason"])
        for condition in decision["conditions"]:
            client.set_tag(run_id, f"ab_condition_{condition['name']}",
                           "passed" if condition["passed"] else "failed")
        client.log_artifacts(run_id, str(artifacts))
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")
    return run_id, True


def version_tags(results: dict, run_id: str, role: str) -> dict:
    boot, decision = results["bootstrap"], results["decision"]
    m = results["metrics"]
    return {
        "ab_experiment_id": results["experiment_id"], "ab_role": role,
        "ab_decision": decision["decision"], "ab_conclusion": decision["conclusion"],
        "ab_reason": decision["reason"][:500], "ab_run_id": run_id,
        "ab_design_sha256": results["design_sha256"],
        "ab_results_sha256": results["results_sha256"],
        "ab_n_a": m["A"]["n"], "ab_n_b": m["B"]["n"],
        "ab_required_per_group": results["required_per_group"],
        "ab_f1_a": repr(m["A"]["f1"]), "ab_f1_b": repr(m["B"]["f1"]),
        "ab_roc_auc_a": repr(m["A"]["roc_auc"]), "ab_roc_auc_b": repr(m["B"]["roc_auc"]),
        "ab_delta_f1": repr(boot["delta"]), "ab_ci_low": repr(boot["ci_low"]),
        "ab_ci_high": repr(boot["ci_high"]), "ab_p_value": repr(boot["p_value"]),
        "ab_error_rate_p_value": repr(results["error_rate"]["p_value"]),
        "ab_srm_p_value": repr(results["srm"]["p_value"]),
        **{f"ab_{k}": repr(v) for k, v in _roc_auc_metrics(boot).items()},
    }


def _mark_run(client, run_id: str, status: str, detail: str) -> None:
    client.set_tag(run_id, "ab_application", status)
    client.set_tag(run_id, "ab_application_detail", detail[:500])


def apply(results: dict, design: dict, artifacts: Path, *, design_sha256: str, client=None,
          name: str | None = None) -> dict:
    """Apply a computed decision. Returns the evidence of what was (or already was) done."""
    check_result(results, design, design_sha256)
    if name is not None and name != design["model_name"]:
        raise InvalidResult("Registry target differs from the design's model_name")
    name = design["model_name"]
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    phase = check_registry(client, name, design, results)
    run_id, created = log_run(results, design, Path(artifacts), client=client)
    reason = registry_reason(results)
    va, vb = design["model_a"]["version"], design["model_b"]["version"]
    try:
        # The run took time: the Registry must still be the experiment's (or already decided).
        check_registry(client, name, design, results)
        if results["decision"]["decision"] == "promote":
            outcome = lifecycle.promote_to_production(
                vb, reason=reason, name=name, client=client,
                operation_id=operation_id(results["experiment_id"]))
        else:
            outcome = lifecycle.archive_challenger(
                vb, reason=reason, name=name, client=client,
                expected_production=dict(version=va, run_id=design["model_a"]["run_id"]))
    except (StaleDecision, lifecycle.RegistryError) as exc:
        _mark_run(client, run_id, "not_applied",
                  f"Registry changed after the analysis run was logged: {exc}")
        raise StaleDecision(f"Not applied, the Registry changed: {exc}") from exc
    for side, role in (("model_a", "champion_in_test"), ("model_b", "challenger_in_test")):
        version = str(design[side]["version"])
        current = client.get_model_version(name, version).tags
        for key, value in version_tags(results, run_id, role).items():
            if current.get(key) != str(value):
                client.set_model_version_tag(name, version, key, str(value))
        if "ab_applied_at" not in current:
            client.set_model_version_tag(name, version, "ab_applied_at", lifecycle._now())
    if check_registry(client, name, design, results) != "applied":
        raise StaleDecision("Registry does not show the applied decision")
    _mark_run(client, run_id, "applied", f"{results['decision']['decision']}: {reason}")
    state = lifecycle.registry_state(name, client=client)
    log.info("A/B decision %s applied (%s): %s", results["decision"]["decision"], phase, state)
    return dict(phase=phase, run_id=run_id, run_created=created, registry_result=outcome,
                reason=reason, state=state, results_sha256=results["results_sha256"])
