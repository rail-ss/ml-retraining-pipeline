"""Promotion rule of the A/B test (Issue 7, item 5). Pure function, no I/O.

B is promoted only if all six conditions hold. Otherwise B is archived and A stays in
Production. A non-significant or negative result is a valid outcome of the experiment.
"""

import math
from dataclasses import asdict, dataclass

PROMOTE, REJECT = "promote", "reject"


@dataclass(frozen=True)
class Condition:
    name: str
    passed: bool
    value: str
    requirement: str


@dataclass(frozen=True)
class Decision:
    decision: str  # promote or reject
    conclusion: str  # "переводить" / "не переводить"
    conditions: tuple
    reason: str

    @property
    def promote(self) -> bool:
        return self.decision == PROMOTE

    def as_dict(self) -> dict:
        return dict(decision=self.decision, conclusion=self.conclusion, reason=self.reason,
                    conditions=[asdict(c) for c in self.conditions])


def _finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def decide(*, delta_f1: float, p_value: float, ci_low: float, auc_a: float, auc_b: float,
           srm_p: float, n_a: int, n_b: int, required: int, alpha: float = 0.05,
           auc_tolerance: float = 0.01, srm_alpha: float = 0.01) -> Decision:
    """Apply the rule exactly; an undefined value fails its condition."""
    conditions = (
        Condition("delta_f1_positive", _finite(delta_f1) and delta_f1 > 0,
                  f"{delta_f1:+.6f}", "F1(B) - F1(A) > 0"),
        Condition("p_value_below_alpha", _finite(p_value) and p_value < alpha,
                  f"{p_value:.6f}", f"one-sided p < {alpha:g}"),
        Condition("ci_lower_above_zero", _finite(ci_low) and ci_low > 0,
                  f"{ci_low:+.6f}", "lower bound of the 95 % CI > 0"),
        Condition("auc_not_worse", _finite(auc_a, auc_b) and auc_b >= auc_a - auc_tolerance,
                  f"B {auc_b:.6f} vs A {auc_a:.6f}", f"ROC-AUC(B) >= ROC-AUC(A) - "
                  f"{auc_tolerance:g}"),
        Condition("srm_passed", _finite(srm_p) and srm_p > srm_alpha, f"{srm_p:.6f}",
                  f"SRM p > {srm_alpha:g}"),
        Condition("sample_size_reached", min(n_a, n_b) >= required,
                  f"A {n_a}, B {n_b}", f"n >= {required} in both groups"),
    )
    failed = [c.name for c in conditions if not c.passed]
    if failed:
        return Decision(REJECT, "не переводить", conditions,
                        "B is not promoted: failed " + ", ".join(failed))
    return Decision(PROMOTE, "переводить", conditions, "B is promoted: all six conditions hold")
