"""Pre-registered design of the A/B test: prior variance of F1 and the required sample size.

The design is fixed before any confirmatory traffic and is never derived from A/B data.

Prior. The variance of the F1 estimate is taken from an independent sample: the Issue 3
holdout of Reference (the `partition` holdout of the Reference split, 3 001 rows for split
seed 42). Its users are disjoint from the A/B split by construction (`split_data`), it never
entered the fit, the CV or the threshold search of model A, and model B was trained on
Current only. Both models are scored on it with their stored thresholds. The bootstrap
standard deviation of F1 on n0 rows gives the per-user scale sigma = sd * sqrt(n0), so the
standard error of F1 on n users is about sigma / sqrt(n).

Sample size. Two independent groups of n users each: the standard error of the difference is
sqrt((sigma_A^2 + sigma_B^2) / n). `statsmodels.stats.power.NormalIndPower` is used with the
standardized effect d = MDE / sqrt((sigma_A^2 + sigma_B^2) / 2), which reproduces exactly
this standard error for ratio 1. Two sizes are reported: the one-sided test at alpha (rule 2)
and the stricter rule "lower bound of the two-sided 95 % CI > 0" (rule 3), i.e. one-sided
alpha / 2. The required size per group is the larger one. It is the size for each of these
conditions separately at the target power, not the power of the whole composite rule.

Usage (inside a container with the tracking server):
    python -m src.analysis.design --root data/processed/training-20261218 --date 2026-12-18 \
        --experiment-id ab-20261220-v1-v2 --mde 0.055 > reports/ab_design.json
"""

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import stats
from src.data.prepare import FEATURES, SEED
from src.router import routing

log = logging.getLogger(__name__)

ALPHA, POWER, SRM_ALPHA, AUC_TOLERANCE = 0.05, 0.8, 0.01, 0.01
INITIAL_MDE, MDE = 0.05, 0.055
MDE_GRID = (0.04, 0.045, 0.05, 0.055, 0.06)
ITERATIONS = 5000
TRAFFIC_B = 0.5
PRIOR_SAMPLE = "reference_holdout"
INITIAL_RATIONALE = (
    "Preliminary reference point, not a teacher requirement and not a business effect: about "
    "three standard errors of one F1 estimate on the 3 001-row Reference holdout, about three "
    "fold standard deviations of model A's cross-validated F1 (0.016) and about 10 % of "
    "model A's holdout F1 (0.51)."
)
MDE_RATIONALE = (
    "Refined before any confirmatory traffic, from the sensitivity analysis at the fixed "
    "sample of 9 000 unique users (A 4 534, B 4 466 under the design salt) with alpha, power "
    "and the promotion rule unchanged. The smallest effect with power 0.8 for the stricter "
    "condition (lower bound of the 95 % CI > 0) at these sizes is about 0.053; 0.055 is the "
    "nearest step of the 0.005 grid at or above it. It is about 11 % of model A's holdout "
    "F1 (0.51) and about 3.3 standard errors of one F1 estimate on the Reference holdout. "
    "It was not chosen from A/B results and is not a business requirement."
)
HYPOTHESES = {
    "H0": "F1(B) - F1(A) <= 0",
    "H1": "F1(B) - F1(A) > 0",
    "sidedness": "one-sided",
    "metric": "F1 of class 1 (default) from each model's own 0/1 prediction at its stored "
              "threshold",
}
DECISION_RULE = (
    "delta_f1_positive: F1(B) - F1(A) > 0",
    "p_value_below_alpha: one-sided bootstrap p-value < 0.05",
    "ci_lower_above_zero: lower bound of the two-sided 95 % percentile bootstrap CI > 0",
    "auc_not_worse: ROC-AUC(B) >= ROC-AUC(A) - 0.01",
    "srm_passed: SRM chi-square p-value > 0.01",
    "sample_size_reached: n >= required per group in both groups",
)


class DesignError(ValueError):
    """The design file is incomplete or inconsistent."""


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sample_size(sigma_a: float, sigma_b: float, *, mde: float = MDE, alpha: float = ALPHA,
                power: float = POWER) -> dict:
    """Users per group for the one-sided test and for the CI rule (statsmodels, ratio 1)."""
    from statsmodels.stats.power import NormalIndPower

    values = (sigma_a, sigma_b, mde, alpha, power)
    if (not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            or min(sigma_a, sigma_b, mde) <= 0 or not 0 < alpha < 1 or not 0 < power < 1):
        raise ValueError("Expected positive scales and MDE, alpha and power in (0, 1)")
    pooled = math.sqrt((sigma_a ** 2 + sigma_b ** 2) / 2)
    effect = mde / pooled
    solver = NormalIndPower()
    exact_test = float(solver.solve_power(effect_size=effect, alpha=alpha, power=power,
                                          ratio=1.0, alternative="larger"))
    exact_ci = float(solver.solve_power(effect_size=effect, alpha=alpha / 2, power=power,
                                        ratio=1.0, alternative="larger"))
    n_test, n_ci = math.ceil(exact_test - 1e-9), math.ceil(exact_ci - 1e-9)
    return dict(method="statsmodels.stats.power.NormalIndPower, alternative='larger', ratio=1",
                formula="n = (z_{1-a} + z_{1-b})^2 * (sigma_A^2 + sigma_B^2) / MDE^2",
                pooled_sigma=pooled, effect_size=effect, alpha_test=alpha,
                alpha_ci_one_sided=alpha / 2, power=power, mde=mde,
                n_test_exact=exact_test, n_ci_exact=exact_ci, n_test=n_test, n_ci=n_ci,
                required_per_group=max(n_test, n_ci))


def planned_power(design: dict, n_a: int, n_b: int) -> dict:
    """Power of each condition at the actual group sizes, from the design scales only.

    NormalIndPower uses the noncentrality d * sqrt(1 / (1/n1 + 1/n2)); d is chosen so that it
    equals MDE / SE with SE = sqrt(sigma_A^2 / n_A + sigma_B^2 / n_B). No observed effect.
    """
    from statsmodels.stats.power import NormalIndPower

    prior, size = design["prior"], design["sample_size"]
    se = math.sqrt(prior["sigma_a"] ** 2 / n_a + prior["sigma_b"] ** 2 / n_b)
    effect = size["mde"] / se / math.sqrt(1 / (1 / n_a + 1 / n_b))
    solver, ratio = NormalIndPower(), n_b / n_a
    return dict(standard_error=se,
                test=float(solver.power(effect_size=effect, nobs1=n_a, alpha=size["alpha_test"],
                                        ratio=ratio, alternative="larger")),
                ci=float(solver.power(effect_size=effect, nobs1=n_a,
                                      alpha=size["alpha_ci_one_sided"], ratio=ratio,
                                      alternative="larger")))


def detectable_effect(sigma_a: float, sigma_b: float, n_a: int, n_b: int, *,
                      alpha: float = ALPHA, power: float = POWER) -> dict:
    """Smallest F1 difference with the target power at fixed group sizes (statsmodels).

    NormalIndPower solves the standardized effect d for nobs1 = n_A and ratio = n_B / n_A;
    the absolute effect is d * SE * sqrt(1 / (1/n_A + 1/n_B)) with
    SE = sqrt(sigma_A^2 / n_A + sigma_B^2 / n_B).
    """
    from statsmodels.stats.power import NormalIndPower

    se = math.sqrt(sigma_a ** 2 / n_a + sigma_b ** 2 / n_b)
    scale = se * math.sqrt(1 / (1 / n_a + 1 / n_b))
    solver, ratio = NormalIndPower(), n_b / n_a
    found = {}
    for key, level in (("test", alpha), ("ci", alpha / 2)):
        d = float(solver.solve_power(effect_size=None, nobs1=n_a, alpha=level, power=power,
                                     ratio=ratio, alternative="larger"))
        found[key] = d * scale
    return dict(n_a=n_a, n_b=n_b, standard_error=se, alpha=alpha, power=power,
                mde_test=found["test"], mde_ci=found["ci"])


def sensitivity(sigma_a: float, sigma_b: float, split: dict, *, alpha: float = ALPHA,
                power: float = POWER, grid=MDE_GRID) -> dict:
    """Detectable effect at the fixed split and the required size for a grid of MDE values."""
    rows = []
    for mde in grid:
        size = sample_size(sigma_a, sigma_b, mde=mde, alpha=alpha, power=power)
        rows.append(dict(mde=mde, n_test=size["n_test"], n_ci=size["n_ci"],
                         required_per_group=size["required_per_group"],
                         sufficient=min(split.values()) >= size["required_per_group"]))
    return dict(fixed_split=split,
                detectable=detectable_effect(sigma_a, sigma_b, split["A"], split["B"],
                                             alpha=alpha, power=power),
                grid=rows)


def expected_split(salt: str, user_ids, traffic_b: float = TRAFFIC_B) -> dict:
    """Assignment of the A/B users under the design salt. Uses no label or prediction."""
    variants = [routing.variant(salt, uid, traffic_b) for uid in user_ids]
    return dict(A=variants.count("A"), B=variants.count("B"))


def prior_scores(report_path, models: dict, *, loader=None, session_id: int = SEED) -> tuple:
    """Labels and outputs of each model on the Reference holdout of one drift report.

    `models` maps A/B to dicts with `uri`, `threshold` and the run `params` of the model.
    Returns (frame with default, probability_A/B, prediction_A/B; sample metadata).
    """
    from src.registry.evaluation import _digest, load_pyfunc
    from src.registry.gate import validate_output
    from src.training.data import partition, training_data

    loader = loader or load_pyfunc
    frame, meta = training_data(report_path, "reference", None)
    holdout = partition(frame, session_id)[2]
    features = holdout[list(FEATURES)]
    result = pd.DataFrame({"default": holdout["default"].to_numpy(dtype=int)})
    for name, model in models.items():
        params = model["params"]
        if (params.get("split_seed") != str(meta["split_seed"])
                or params.get("sample") not in ("reference", "current")):
            raise DesignError(f"Model {name} was trained on another split of the data")
        if (params.get("sample") == "reference"
                and (params.get("holdout_rows") != str(len(holdout))
                     or params.get("holdout_defaults") != str(int(holdout["default"].sum())))):
            raise DesignError(f"Reference holdout differs from the one logged for model {name}")
        output = validate_output(loader(model["uri"]).predict(features.copy()), features.index,
                                 model["threshold"])
        result[f"probability_{name}"] = output["probability"].to_numpy()
        result[f"prediction_{name}"] = output["prediction"].to_numpy()
    sample = dict(sample=PRIOR_SAMPLE, report=Path(report_path).as_posix(),
                  data_version=meta["version"], reference_sha256=meta["sha256"],
                  split_seed=meta["split_seed"], session_id=session_id, rows=len(holdout),
                  defaults=int(holdout["default"].sum()), sha256=_digest(holdout))
    return result, sample


def prior(scores: pd.DataFrame, *, iterations: int = ITERATIONS,
          random_state: int = SEED) -> dict:
    """Bootstrap standard deviation of F1 per model on the prior sample, and sigma."""
    y = scores["default"].to_numpy(dtype=int)
    n = len(y)
    out = dict(iterations=iterations, random_state=random_state, rows=n)
    for offset, name in enumerate(("a", "b")):
        upper = name.upper()
        pred = scores[f"prediction_{upper}"].to_numpy(dtype=int)
        point = stats.metrics(y, scores[f"probability_{upper}"].to_numpy(), pred)
        draws, degenerate = stats.bootstrap_f1(y, pred, iterations, random_state + offset)
        sd = float(np.std(draws, ddof=1))
        out.update({f"f1_{name}": point["f1"], f"roc_auc_{name}": point["roc_auc"],
                    f"sd_f1_{name}": sd, f"sigma_{name}": sd * math.sqrt(n),
                    f"degenerate_{name}": degenerate})
    return out


def build(*, experiment_id: str, registry_state: dict, models: dict, prior_meta: dict,
          prior_values: dict, ab_frame: pd.DataFrame, data: dict, salt: str,
          traffic_b: float = TRAFFIC_B, mde: float = MDE, initial_mde: float = INITIAL_MDE,
          revision: str | None = None, alpha: float = ALPHA,
          power: float = POWER, iterations: int = ITERATIONS,
          random_state: int = SEED) -> dict:
    """Assemble the design document. Validates that the split can meet the sample size."""
    routing.check_name(experiment_id, "experiment_id")
    routing.check_name(salt, "salt")
    size = sample_size(prior_values["sigma_a"], prior_values["sigma_b"], mde=mde, alpha=alpha,
                       power=power)
    split = expected_split(salt, ab_frame["user_id"], traffic_b)
    required = size["required_per_group"]
    size.update(users=len(ab_frame), expected_per_group=split,
                sufficient=min(split.values()) >= required,
                shortfall={k: max(0, required - v) for k, v in split.items()})
    initial = sample_size(prior_values["sigma_a"], prior_values["sigma_b"], mde=initial_mde,
                          alpha=alpha, power=power)
    initial.update(sufficient=min(split.values()) >= initial["required_per_group"],
                   shortfall={k: max(0, initial["required_per_group"] - v)
                              for k, v in split.items()},
                   rationale=INITIAL_RATIONALE)
    return dict(
        experiment_id=experiment_id, fixed_at=_now(), model_name=registry_state["name"],
        model_a=dict(models["A"], stage="Production", role="champion"),
        model_b=dict(models["B"], stage="Staging", role="challenger"),
        data=data, routing=dict(salt=salt, traffic_b=traffic_b, mode="ab",
                                expected_per_group=split),
        hypotheses=HYPOTHESES, alpha=alpha, power=power, mde=mde, mde_rationale=MDE_RATIONALE,
        design_history=dict(
            initial_mde=initial_mde, initial_sample_size=initial,
            sensitivity=sensitivity(prior_values["sigma_a"], prior_values["sigma_b"], split,
                                    alpha=alpha, power=power),
            revision=revision,
            unchanged="alpha, power, hypotheses, the promotion rule (all six conditions), the "
                      "bootstrap and the sample: only the MDE was refined"),
        auc_tolerance=AUC_TOLERANCE, srm_alpha=SRM_ALPHA,
        prior=dict(prior_meta, **prior_values), sample_size=size,
        bootstrap=dict(iterations=iterations, random_state=random_state, ci="percentile, 95 %",
                       p_value="one-sided, centred (shift) bootstrap: "
                               "p = (1 + #{d* - d >= d}) / (B + 1)",
                       resampling="independent within each group, with replacement, the "
                                  "(label, probability, class) triple of a user kept together; "
                                  "not paired"),
        error_rate_test="Pearson chi-square on the 2x2 table variant x (error, correct) "
                        "without continuity correction, two-sided; z-test of two proportions "
                        "as a cross-check",
        srm_test="chi-square goodness of fit of unique users per variant against the "
                 "configured share",
        decision_rule=list(DECISION_RULE), interim_analysis=False,
        notes=["The A/B users were already sent to A v1 / B v2 in the Issue 6 router "
               "demonstrations with labels logged; model quality was not computed there. "
               "Re-sending the same 9 000 users is not a new sample of clients.",
               "Only the confirmatory run with this salt and one configuration is analysed. "
               "No interim analysis."])


REQUIRED = ("experiment_id", "fixed_at", "model_name", "model_a", "model_b", "data", "routing",
            "hypotheses", "alpha", "power", "mde", "auc_tolerance", "srm_alpha", "prior",
            "sample_size", "bootstrap", "decision_rule")


def load_design(path) -> tuple[dict, str]:
    """Read and validate a design file. Returns the design and the SHA-256 of its bytes."""
    content = Path(path).read_bytes()
    try:
        design = json.loads(content)
    except ValueError as exc:
        raise DesignError(f"Design is not JSON: {exc}") from exc
    missing = [k for k in REQUIRED if k not in design]
    if missing:
        raise DesignError(f"Design misses {missing}")
    for side in ("model_a", "model_b"):
        model = design[side]
        if (not isinstance(model.get("version"), int) or not isinstance(model.get("run_id"), str)
                or not isinstance(model.get("threshold"), (int, float))):
            raise DesignError(f"Design {side} needs version, run_id and threshold")
    if design["model_a"]["version"] == design["model_b"]["version"]:
        raise DesignError("A and B must be different versions")
    boot = design["bootstrap"]
    if (not isinstance(boot.get("iterations"), int) or boot["iterations"] < 2000
            or not isinstance(boot.get("random_state"), int)):
        raise DesignError("Bootstrap needs at least 2000 iterations and a fixed random_state")
    if not isinstance(design["sample_size"].get("required_per_group"), int):
        raise DesignError("Design needs required_per_group")
    routing.check_name(design["routing"]["salt"], "salt")
    routing.traffic_share(design["routing"]["traffic_b"])
    _check_rule_and_parameters(design)
    return design, sha256_bytes(content)


def fixed_at(design: dict) -> datetime:
    """Time the design was fixed, timezone-aware; DesignError if absent or not ISO 8601."""
    try:
        moment = datetime.fromisoformat(str(design["fixed_at"]))
    except ValueError as exc:
        raise DesignError(f"fixed_at is not an ISO 8601 time: {design['fixed_at']!r}") from exc
    if moment.tzinfo is None:
        raise DesignError("fixed_at needs a timezone")
    return moment


def _check_rule_and_parameters(design: dict) -> None:
    """The recorded rule, hypotheses and statistical parameters are the ones the code applies,
    and the required sample size follows from the design's own prior, MDE, alpha and power."""
    fixed_at(design)
    if design["decision_rule"] != list(DECISION_RULE):
        raise DesignError("decision_rule must list the six promotion conditions of the rule")
    if design["hypotheses"] != HYPOTHESES:
        raise DesignError("hypotheses differ from the tested one-sided F1 hypotheses")
    if (design["alpha"], design["srm_alpha"], design["auc_tolerance"]) != (
            ALPHA, SRM_ALPHA, AUC_TOLERANCE):
        raise DesignError("alpha, srm_alpha and auc_tolerance must be the values the decision "
                          f"rule states ({ALPHA}, {SRM_ALPHA}, {AUC_TOLERANCE})")
    power, mde, size = design["power"], design["mde"], design["sample_size"]
    if not (isinstance(power, float) and 0 < power < 1 and isinstance(mde, (int, float))
            and 0 < mde < 1):
        raise DesignError("power must be in (0, 1) and the MDE a positive F1 difference")
    if (size.get("mde"), size.get("alpha_test"), size.get("power")) != (
            mde, design["alpha"], power):
        raise DesignError("sample_size was computed for another MDE, alpha or power")
    try:
        again = sample_size(design["prior"]["sigma_a"], design["prior"]["sigma_b"], mde=mde,
                            alpha=design["alpha"], power=power)["required_per_group"]
    except (KeyError, TypeError, ValueError) as exc:
        raise DesignError(f"Prior scales are missing or invalid: {exc}") from exc
    if again != size["required_per_group"]:
        raise DesignError(f"required_per_group {size['required_per_group']} does not follow "
                          f"from the prior, MDE, alpha and power ({again})")


def _registry_models(client, name: str) -> tuple[dict, dict]:
    from src.registry.lifecycle import PRODUCTION, STAGING, registry_state

    state = registry_state(name, client=client)
    if state["pending_operation"] is not None:
        raise DesignError("Registry has an interrupted operation")
    models = {}
    for key, stage in (("A", PRODUCTION), ("B", STAGING)):
        versions = state["stages"][stage]
        if len(versions) != 1:
            raise DesignError(f"Expected one {stage} version, found {versions}")
        mv = client.get_model_version(name, str(versions[0]))
        params = client.get_run(mv.run_id).data.params
        models[key] = dict(name=name, version=int(mv.version), run_id=mv.run_id,
                           threshold=float(params["threshold"]),
                           training=dict(sample=params.get("sample"),
                                         split_seed=int(params["split_seed"]),
                                         data_version=mv.tags.get("training_data_version")),
                           uri=f"models:/{name}/{mv.version}", params=params)
    if (state["aliases"].get("champion") != models["A"]["version"]
            or state["aliases"].get("challenger") != models["B"]["version"]):
        raise DesignError(f"Aliases do not mirror stages: {state['aliases']}")
    return state, models


def main(argv=None) -> dict:
    from mlflow import MlflowClient

    from src.drift.storage import load_batch
    from src.registry.lifecycle import MODEL_NAME

    p = argparse.ArgumentParser(prog="python -m src.analysis.design", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="data root with reports/")
    p.add_argument("--date", required=True, help="date of the published split set")
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--salt", help="routing salt; default: the experiment ID")
    p.add_argument("--name", default=MODEL_NAME)
    p.add_argument("--mde", type=float, default=MDE, help="absolute F1 difference")
    p.add_argument("--initial-mde", type=float, default=INITIAL_MDE)
    p.add_argument("--revision", help="why the MDE differs from the initial one")
    p.add_argument("--out", type=Path, help="write here instead of stdout")
    args = p.parse_args(argv)
    client = MlflowClient()
    state, models = _registry_models(client, args.name)
    report = args.root / "reports" / f"drift_{args.date}.json"
    scores, meta = prior_scores(report, models)
    values = prior(scores)
    parts, published = load_batch(args.root, args.date)
    ab = parts["ab"]
    data = dict(root=args.root.as_posix(), date=args.date,
                version=published["dataset"]["version"],
                ab_sha256=published["dataset"]["sha256"]["ab"], ab_rows=len(ab),
                ab_defaults=int(ab["default"].sum()), split_seed=published["random_state"])
    public = {k: {f: v[f] for f in ("name", "version", "run_id", "threshold", "training")}
              for k, v in models.items()}
    design = build(experiment_id=args.experiment_id, registry_state=state, models=public,
                   prior_meta=meta, prior_values=values, ab_frame=ab, data=data,
                   salt=args.salt or args.experiment_id, mde=args.mde,
                   initial_mde=args.initial_mde, revision=args.revision)
    text = json.dumps(design, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return design


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    main()
