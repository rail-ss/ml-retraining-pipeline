"""Metrics and statistical comparison of two independent groups of users.

Bootstrap. Each group is resampled with replacement on its own (the groups hold different
users, so the comparison is not paired); a resampled user keeps its label, probability and
class together. F1 of class 1 is computed from counts: 2 TP / (2 TP + FP + FN). A resample is
degenerate when 2 TP + FP + FN = 0 (no actual and no predicted defaults): F1 is undefined
there, such draws are counted and dropped, and more than 1 % of them invalidates the result.

CI: two-sided 95 % percentile interval of the bootstrap differences. With several thousand
users per group the bootstrap distribution of a difference of two F1 estimates is close to
symmetric, and the percentile interval keeps the range of F1 without assuming normality.

p-value of H0: delta <= 0 against H1: delta > 0. The distribution of delta* - delta_hat
approximates the sampling distribution of the estimator around its true value; shifting it
to the boundary of H0 (delta = 0) gives the null approximation, so
p = (1 + #{delta* - delta_hat >= delta_hat}) / (B + 1). The share of positive differences
is not a p-value and is reported only as a description.

ROC-AUC (secondary metric, not part of the promotion rule beyond its tolerance condition).
The same resampled users as for F1 (the same index rows of the same generator) give the
ROC-AUC of each resample from the probabilities, ties counted as one half. A resample with
only one class has no ROC-AUC: it is counted as degenerate and dropped, with the same 1 %
limit. CI: two-sided 95 % percentile interval of AUC(B)* - AUC(A)*. p-value: two-sided,
H0: delta_auc = 0, from the centred distribution:
p = (1 + #{|delta* - delta_hat| >= |delta_hat|}) / (B + 1). Adding ROC-AUC does not change
the F1 draws: the generator, the index rows and their order are the same.
"""

import math

import numpy as np
from scipy.stats import chi2, chi2_contingency, chisquare
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from statsmodels.stats.proportion import proportions_ztest

CHUNK = 250
MAX_DEGENERATE = 0.01


class StatisticsError(ValueError):
    """The input cannot give a valid estimate."""


def _check(y, probability, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    probability = np.asarray(probability, dtype=float)
    if (y.ndim != 1 or len(y) == 0 or not len(y) == len(prediction) == len(probability)
            or not np.isin(y, (0, 1)).all() or not np.isin(prediction, (0, 1)).all()
            or not np.isfinite(probability).all() or (probability < 0).any()
            or (probability > 1).any()):
        raise StatisticsError("Expected equal-length 0/1 labels, 0/1 classes and "
                              "probabilities in [0, 1]")
    return y.astype(int), probability, prediction.astype(int)


def metrics(y, probability, prediction) -> dict:
    """n, F1, ROC-AUC, Precision, Recall, error rate and the confusion counts."""
    y, probability, prediction = _check(y, probability, prediction)
    tp = int(((y == 1) & (prediction == 1)).sum())
    fp = int(((y == 0) & (prediction == 1)).sum())
    fn = int(((y == 1) & (prediction == 0)).sum())
    tn = int(((y == 0) & (prediction == 0)).sum())
    if len(set(y)) < 2:
        raise StatisticsError("ROC-AUC needs both classes")
    denominator = 2 * tp + fp + fn
    return dict(n=int(len(y)), positives=int(y.sum()), predicted_positive=int(prediction.sum()),
                tp=tp, fp=fp, fn=fn, tn=tn,
                f1=2 * tp / denominator if denominator else math.nan,
                roc_auc=float(roc_auc_score(y, probability)),
                precision=float(precision_score(y, prediction, zero_division=np.nan)),
                recall=float(recall_score(y, prediction, zero_division=np.nan)),
                error_rate=(fp + fn) / len(y), errors=fp + fn)


def differences(a: dict, b: dict, names=("f1", "roc_auc", "precision", "recall",
                                         "error_rate")) -> dict:
    """Absolute and relative B - A. Relative is None (undefined) when A is 0 or undefined."""
    result = {}
    for name in names:
        va, vb = a[name], b[name]
        absolute = vb - va if math.isfinite(va) and math.isfinite(vb) else math.nan
        relative = (absolute / va if math.isfinite(absolute) and va != 0 else None)
        result[name] = dict(a=va, b=vb, absolute=absolute, relative=relative,
                            relative_note=None if relative is not None
                            else "undefined: value of A is zero or undefined")
    return result


def _auc_counts(positive, negative) -> np.ndarray:
    """ROC-AUC of each row from per-score-level counts of positives and negatives (ascending
    scores); NaN where a row lacks one class."""
    below = np.cumsum(negative, axis=1) - negative  # negatives with a strictly lower score
    pairs = (positive * (below + 0.5 * negative)).sum(axis=1)
    total = positive.sum(axis=1) * negative.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, pairs / total, np.nan)


def bootstrap_group(y, prediction, iterations: int, random_state: int,
                    probability=None) -> dict:
    """F1 (and ROC-AUC if probabilities are given) of every resample of one group.

    Arrays have one value per iteration, NaN for a degenerate resample. The users of
    resample i are the same for both metrics.
    """
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    if type(iterations) is not int or iterations < 1 or type(random_state) is not int:
        raise ValueError("Expected integer iterations >= 1 and an integer random_state")
    tp = ((y == 1) & (prediction == 1)).astype(np.int64)
    errors = (y != prediction).astype(np.int64)  # FP + FN
    if probability is not None:
        levels, level = np.unique(np.asarray(probability, dtype=float), return_inverse=True)
        width = len(levels)
    rng = np.random.default_rng(random_state)
    n = len(y)
    f1, auc = np.empty(iterations), np.full(iterations, np.nan)
    for start in range(0, iterations, CHUNK):
        size = min(CHUNK, iterations - start)
        index = rng.integers(0, n, size=(size, n))
        t, e = tp[index].sum(axis=1), errors[index].sum(axis=1)
        denominator = 2 * t + e
        with np.errstate(invalid="ignore", divide="ignore"):
            f1[start:start + size] = np.where(denominator > 0, 2 * t / denominator, np.nan)
        if probability is not None:
            cell = (level[index] + width * np.arange(size)[:, None]).ravel()
            label = y[index].ravel().astype(bool)
            positive = np.bincount(cell[label], minlength=size * width).reshape(size, width)
            negative = np.bincount(cell[~label], minlength=size * width).reshape(size, width)
            auc[start:start + size] = _auc_counts(positive, negative)
    return dict(f1=f1, roc_auc=auc)


def bootstrap_f1(y, prediction, iterations: int, random_state: int) -> tuple[np.ndarray, int]:
    """F1 of each valid resample of one group, and the number of degenerate resamples."""
    draws = bootstrap_group(y, prediction, iterations, random_state)["f1"]
    valid = np.isfinite(draws)
    return draws[valid], int((~valid).sum())


def _valid(draws: np.ndarray) -> tuple[np.ndarray, int]:
    keep = np.isfinite(draws)
    return draws[keep], int((~keep).sum())


def bootstrap_difference(a: dict, b: dict, *, iterations: int, random_state: int,
                         confidence: float = 0.95) -> dict:
    """Independent bootstrap of F1(B) - F1(A): percentile CI and centred one-sided p-value.

    `a` and `b` hold `y`, `probability` and `prediction` arrays of each group. Group A uses
    random_state, group B random_state + 1, so the result is fully determined by the inputs
    and the seed. The same resamples give the secondary ROC-AUC comparison (`roc_auc`).
    """
    ga = bootstrap_group(a["y"], a["prediction"], iterations, random_state, a["probability"])
    gb = bootstrap_group(b["y"], b["prediction"], iterations, random_state + 1,
                         b["probability"])
    (fa, da), (fb, db) = _valid(ga["f1"]), _valid(gb["f1"])
    (ua, ea), (ub, eb) = _valid(ga["roc_auc"]), _valid(gb["roc_auc"])
    if max(da, db, ea, eb) > MAX_DEGENERATE * iterations:
        raise StatisticsError(f"Too many degenerate resamples: F1 A {da}, B {db}; "
                              f"ROC-AUC A {ea}, B {eb}")
    # Pair draws by index only to form differences of independent resamples.
    k = min(len(fa), len(fb))
    fa, fb = fa[:k], fb[:k]
    delta = fb - fa
    point_a = metrics(a["y"], a["probability"], a["prediction"])
    point_b = metrics(b["y"], b["probability"], b["prediction"])
    observed = point_b["f1"] - point_a["f1"]
    tail = (1 - confidence) / 2
    low, high = np.quantile(delta, [tail, 1 - tail])
    exceed = int(np.sum(delta - observed >= observed))
    p_value = (1 + exceed) / (len(delta) + 1)
    j = min(len(ua), len(ub))
    ua, ub = ua[:j], ub[:j]
    delta_auc = ub - ua
    observed_auc = point_b["roc_auc"] - point_a["roc_auc"]
    auc_low, auc_high = np.quantile(delta_auc, [tail, 1 - tail])
    auc_exceed = int(np.sum(np.abs(delta_auc - observed_auc) >= abs(observed_auc)))
    roc_auc = dict(
        valid=int(j), degenerate_a=ea, degenerate_b=eb, roc_auc_a=point_a["roc_auc"],
        roc_auc_b=point_b["roc_auc"], delta=observed_auc, ci_low=float(auc_low),
        ci_high=float(auc_high), confidence=confidence, ci_method="percentile",
        p_value_two_sided=float((1 + auc_exceed) / (j + 1)),
        p_value_method="two-sided centred bootstrap (H0: delta_auc = 0)",
        bootstrap_se=float(np.std(delta_auc, ddof=1)),
        role="secondary metric; the promotion rule uses only ROC-AUC(B) >= ROC-AUC(A) - "
             "tolerance, not its significance")
    return dict(iterations=iterations, random_state=random_state, valid=int(k),
                degenerate_a=da, degenerate_b=db, f1_a=point_a["f1"], f1_b=point_b["f1"],
                delta=observed, ci_low=float(low), ci_high=float(high), confidence=confidence,
                ci_method="percentile", p_value=float(p_value),
                p_value_method="one-sided centred bootstrap (H0: delta <= 0)",
                share_positive=float(np.mean(delta > 0)),
                bootstrap_se=float(np.std(delta, ddof=1)), roc_auc=roc_auc,
                distribution=dict(f1_a=fa, f1_b=fb, delta=delta, roc_auc_a=ua,
                                  roc_auc_b=ub, delta_roc_auc=delta_auc))


def srm(counts: dict, traffic_b: float) -> dict:
    """Chi-square goodness of fit of unique users per variant against the configured share."""
    n_a, n_b = int(counts.get("A", 0)), int(counts.get("B", 0))
    total = n_a + n_b
    if total == 0 or not 0 < traffic_b < 1:
        raise StatisticsError("SRM needs users and a share strictly between 0 and 1")
    expected = [total * (1 - traffic_b), total * traffic_b]
    statistic, p_value = chisquare([n_a, n_b], f_exp=expected)
    return dict(test="chi-square goodness of fit, df = 1", observed=dict(A=n_a, B=n_b),
                expected=dict(A=expected[0], B=expected[1]), statistic=float(statistic),
                p_value=float(p_value), share_b=n_b / total)


def error_rate_test(a: dict, b: dict) -> dict:
    """2x2 table variant x (error, correct): Pearson chi-square and the two-proportion z-test."""
    table = np.array([[a["errors"], a["n"] - a["errors"]], [b["errors"], b["n"] - b["errors"]]])
    if (table < 0).any() or (table.sum(axis=0) == 0).any():
        raise StatisticsError("The error table needs errors and correct answers")
    statistic, p_value, dof, expected = chi2_contingency(table, correction=False)
    z, p_z = proportions_ztest([b["errors"], a["errors"]], [b["n"], a["n"]],
                               alternative="two-sided")
    diff = b["error_rate"] - a["error_rate"]
    return dict(test="Pearson chi-square, 2x2, no continuity correction, two-sided",
                table=dict(A=dict(errors=int(table[0, 0]), correct=int(table[0, 1])),
                           B=dict(errors=int(table[1, 0]), correct=int(table[1, 1]))),
                expected=expected.tolist(), statistic=float(statistic), dof=int(dof),
                p_value=float(p_value), critical_value_005=float(chi2.ppf(0.95, dof)),
                rate_a=a["error_rate"], rate_b=b["error_rate"], difference=diff,
                direction=("B has a lower error rate" if diff < 0 else
                           "B has a higher error rate" if diff > 0 else "equal error rates"),
                z_statistic=float(z), z_p_value=float(p_z))
