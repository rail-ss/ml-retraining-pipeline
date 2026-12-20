"""Deterministic assignment of users to model variants A and B.

A user's bucket depends only on the experiment salt and the user ID, so repeated requests
of one user under one configuration always reach the same variant. The share of B is held
in whole percent: one bucket is one percent of users.
"""

import re
from hashlib import sha256
from math import isfinite

BUCKETS = 100
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def check_name(value, field: str) -> str:
    """User IDs and salts: 1-64 ASCII letters, digits, '_', '.', '-'; no leading symbol."""
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"{field} must be a string of 1-64 letters, digits, '_', '.' or '-', "
                         "starting with a letter or digit")
    return value


def traffic_share(value) -> float:
    """Validated share of B from 0 to 1 in steps of 0.01."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("traffic_b must be a number from 0 to 1")
    try:
        value = float(value)  # an integer too large for a float is out of range, not a crash
    except OverflowError:
        raise ValueError("traffic_b must be a number from 0 to 1") from None
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("traffic_b must be a number from 0 to 1")
    percent = round(value * BUCKETS)
    if abs(value * BUCKETS - percent) > 1e-9:
        raise ValueError("traffic_b must be a multiple of 0.01: one bucket is 1 % of users")
    return percent / BUCKETS


def bucket(salt: str, user_id: str) -> int:
    return int(sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest(), 16) % BUCKETS


def choose(user_bucket: int, traffic_b: float) -> str:
    """B if bucket < traffic_b * 100, otherwise A.

    The bound is compared in whole percent: in floating point 0.07 * 100 is
    7.000000000000001, which would also send bucket 7 to B.
    """
    return "B" if user_bucket < round(traffic_share(traffic_b) * BUCKETS) else "A"


def variant(salt: str, user_id: str, traffic_b: float) -> str:
    return choose(bucket(salt, user_id), traffic_b)
