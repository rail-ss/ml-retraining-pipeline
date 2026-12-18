"""Check approved C3 on the full UCI grid and retain the original verdict."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.data.prepare import BILLS, FEATURES, RAW, SEED, load_data, split_data
from src.data.scenarios import apply_drift
from src.drift.check import check_drift
from verify_psi import SHA256

FINANCE = ("LIMIT_BAL", *BILLS)


def describe(levels, values):
    """Levels are increasing strengths, not necessarily increasing target rates."""
    x, y = np.asarray(levels, dtype=float), np.asarray(values, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 4 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or (y < 0).any() or (np.diff(x) <= 0).any()):
        raise ValueError("Invalid sensitivity series")
    k = len(y) // 4
    first, last = float(np.median(y[:k])), float(np.median(y[-k:]))
    rho = None if np.ptp(y) == 0 else float(spearmanr(x, y).statistic)
    changes = np.diff(y)
    return {
        "n": len(y), "quarter_size": k, "first_median": first, "last_median": last,
        "rho": rho, "passed": rho is not None and rho > 0 and last > first,
        "strict": bool((changes > 0).all()), "plateaus": int((changes == 0).sum()),
        "decreases": [{"from": float(x[j]), "to": float(x[j + 1]),
                       "before": float(y[j]), "after": float(y[j + 1])}
                      for j in np.flatnonzero(changes < 0)],
    }


def evaluate(grid, reference_rate):
    """Use every measured level. The 40% point is required, with no PSI floor."""
    age, limit, balance = (grid[k] for k in ("age_shift", "limit_shift", "class_balance"))
    if (set(age) != set(range(42)) or set(limit) != set(range(101))
            or set(balance) != set(range(1, 100))):
        raise ValueError("Incomplete C3 grid")
    trends = {"AGE": describe(range(42), [age[i]["psi"]["AGE"] for i in range(42)])}
    for key in FINANCE:
        trends[key] = describe(range(101), [limit[i]["psi"][key] for i in range(101)])
    for side, levels in (("down", range(22, 0, -1)), ("up", range(23, 100))):
        distance = [abs(balance[i]["actual_rate"] - reference_rate) for i in levels]
        trends["default_" + side] = describe(distance, [balance[i]["target_psi"] for i in levels])

    baseline = grid["none"][0]["psi"]
    checks = {
        "none": set(baseline) == set(FEATURES) and all(0 <= v < .1 for v in baseline.values()),
        "age_5": age[5]["psi"]["AGE"] > .2,
        "limit_35": all(trends[key]["passed"] and limit[35]["psi"][key] > baseline[key]
                        for key in FINANCE),
        "balance_40": math.isfinite(balance[40]["target_psi"]),
        "balance_45": balance[45]["target_psi"] > .2,
    }
    strict = all(row["strict"] for row in trends.values())
    passed = all(checks.values()) and all(row["passed"] for row in trends.values())
    return {"trends": trends, "controls": checks, "approved_c3": passed,
            "original_c3": strict and checks["age_5"] and checks["balance_45"]}


def exact_limit(ref, cur, percent):
    """Independent rank cuts and integer comparisons, no float scaling of limits."""
    ordered = np.sort(ref.LIMIT_BAL.to_numpy())
    cuts = ordered[np.arange(1, 10) * len(ordered) // 10 - 1]
    cuts = np.unique(cuts[cuts < ordered[-1]])

    def counts(values):
        cumulative = [0, *[int((values <= cut * 100).sum()) for cut in cuts], len(values)]
        return np.diff(cumulative)

    a, b = counts(ordered * 100), counts(cur.LIMIT_BAL.to_numpy() * (100 + percent))
    p = [n / len(ref) or 1e-6 for n in a]
    q = [n / len(cur) or 1e-6 for n in b]
    terms = [(y - x) * math.log(y / x) for x, y in
             zip(np.array(p) / sum(p), np.array(q) / sum(q))]
    return sum(terms), cuts, a, b, np.array(terms)


def measure(ref, sample):
    report = check_drift(ref, sample)
    votes = report["significant_keys"]
    assert not report["score_available"] and report["score"] is None
    assert report["drift"] == (len(votes) >= report["thresholds"]["min_features"])
    return {"n": len(sample), "actual_rate": float(sample["default"].mean()),
            "psi": {k: v["psi"] for k, v in report["features"].items()},
            "target_psi": report["target_psi"], "score": report["score"],
            "significant_keys": votes, "drift": report["drift"]}


def experiment():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected XLS checksum")
    data = load_data()
    parts = split_data(data)
    ref, cur = parts["reference"], parts["current"]
    p = float(ref["default"].mean())
    assert int(cur.AGE.max()) == 79
    grid = {"none": {0: measure(ref, apply_drift(cur, "none", 0))},
            "age_shift": {}, "limit_shift": {}, "class_balance": {}}
    for i in range(42):
        grid["age_shift"][i] = measure(ref, apply_drift(cur, "age_shift", i))
    exact = []
    for i in range(101):
        shifted = apply_drift(cur, "limit_shift", i / 100)
        for key in FINANCE:
            np.testing.assert_allclose(shifted[key], cur[key] * (100 + i) / 100, rtol=1e-14)
        grid["limit_shift"][i] = measure(ref, shifted)
        exact.append(exact_limit(ref, cur, i)[0])
    observed = [row["psi"]["LIMIT_BAL"] for row in grid["limit_shift"].values()]
    np.testing.assert_allclose(exact, observed, atol=1e-12, rtol=0)
    _, cuts, a, b, terms = exact_limit(ref, cur, 3)
    _, _, _, c, new = exact_limit(ref, cur, 4)
    integer_check = {
        "max_error": float(np.max(np.abs(np.array(exact) - observed))),
        "cuts": cuts.tolist(), "reference": a.tolist(), "counts_3": b.tolist(),
        "counts_4": c.tolist(), "term_change": (new - terms).tolist(),
        "decreases": describe(range(101), exact)["decreases"],
    }
    for pct in range(1, 100):
        sample = apply_drift(cur, "class_balance", pct / 100)
        row = measure(ref, sample)
        q = row["actual_rate"]
        # Without replacement the achieved fraction is rounded to a whole row.
        assert abs(q - pct / 100) <= 1 / len(sample)
        expected = (q - p) * math.log(q * (1 - p) / (p * (1 - q)))
        assert math.isclose(row["target_psi"], expected, abs_tol=1e-12)
        row["distance"] = abs(q - p)
        grid["class_balance"][pct] = row
    boundary = {rate: measure(ref, apply_drift(cur, "class_balance", rate))
                for rate in (.427, .428)}
    stress = {}
    for seed in (0, 1, 7, 21, 42, 100):
        split = split_data(data, seed)
        stress[seed] = {}
        for rate in (.45, .97, .99):
            sample = apply_drift(split["current"], "class_balance", rate, random_state=seed)
            stress[seed][rate] = measure(split["reference"], sample)
    return {**evaluate(grid, p), "seed": SEED, "xls_sha256": SHA256, "reference_rate": p,
            "units": {"none": "zero", "age_shift": "years", "limit_shift": "increase_percent",
                      "class_balance": "requested_percent", "boundary_and_stress": "fraction"},
            "grid": grid, "integer_check": integer_check, "boundary": boundary, "stress": stress}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file for the full experiment")
    path = parser.parse_args().output
    result = experiment()
    if path:
        with path.open("x", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False, indent=2)
    for name, row in result["trends"].items():
        print("CHECK", name, row["passed"], row["rho"], row["first_median"],
              row["last_median"], "decreases", len(row["decreases"]))
    print("CHECK controls", result["controls"])
    print("CHECK original C3", result["original_c3"], "approved C3", result["approved_c3"])
    if not result["approved_c3"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    main()
