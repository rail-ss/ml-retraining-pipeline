"""Row-local summaries of the six statements available at application time."""

import numpy as np
import pandas as pd

from src.data.prepare import BILLS, PAYMENTS, STATUS


def credit_history(X: pd.DataFrame) -> pd.DataFrame:
    """No fitted statistics, labels, IDs or information from other customers."""
    limit = X["LIMIT_BAL"].to_numpy(dtype=float)
    bills = X[list(BILLS)].to_numpy(dtype=float)
    payments = X[list(PAYMENTS)].to_numpy(dtype=float)
    status = X[list(STATUS)].to_numpy(dtype=int)
    usage = bills / limit[:, None]
    # Payment in month t covers the preceding statement (column t+1).
    previous = bills[:, 1:]
    paid = payments[:, :-1]
    fraction = np.divide(paid, previous, out=np.zeros_like(paid), where=previous > 0)
    # Distinguish no balance from a missed payment. Cap overpayments at full cover.
    coverage = np.where(previous > 0, np.minimum(fraction, 1), 1)
    late = status > 0
    return X.assign(
        log_limit=np.log1p(limit),
        log_recent_payment=np.log1p(payments[:, 0]),
        log_mean_payment=np.log1p(payments.mean(axis=1)),
        log_min_payment=np.log1p(payments.min(axis=1)),
        months_unpaid=((previous > 0) & (paid == 0)).sum(axis=1),
        months_paid_in_full=((previous > 0) & (paid >= previous)).sum(axis=1),
        recent_coverage=coverage[:, 0],
        mean_coverage=coverage.mean(axis=1),
        min_coverage=coverage.min(axis=1),
        recent_usage=usage[:, 0],
        mean_usage=usage.mean(axis=1),
        peak_usage=usage.max(axis=1),
        usage_change=usage[:, 0] - usage[:, -1],
        months_near_limit=(usage >= .9).sum(axis=1),
        months_late=late.sum(axis=1),
        ever_late=late.any(axis=1).astype(int),
        max_delay=status.max(axis=1),
        months_two_plus=(status >= 2).sum(axis=1),
        recent_late_months=late[:, :3].sum(axis=1),
    )
