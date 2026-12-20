"""Request schema of POST /predict.

The model receives exactly the 22 features of the project in their fixed order. `SEX` is
an audit field for the group balance check and never reaches the model. Values are checked
with the project rules from `src.data.prepare.validate_features`.
"""

from dataclasses import dataclass
from math import isfinite

import pandas as pd

from src.data.prepare import FEATURES
from src.router.routing import check_name
from src.training.data import inputs

FIELDS = ("user_id", "features", "audit")
AUDIT = ("SEX",)
SEX_CODES = (1, 2)


class InvalidRequest(ValueError):
    """The request body does not match the schema; answered with HTTP 400."""


@dataclass(frozen=True)
class PredictRequest:
    user_id: str
    features: pd.DataFrame  # one row, FEATURES in order, project dtypes
    sex: int


def _number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(float(value))
    except OverflowError:
        return False


def _fields(value, expected: tuple, name: str) -> dict:
    if not isinstance(value, dict):
        raise InvalidRequest(f"{name} must be a JSON object")
    missing = [k for k in expected if k not in value]
    unknown = sorted(set(value) - set(expected))
    problems = []
    if missing:
        problems.append(f"missing in {name}: {', '.join(missing)}")
    if unknown:
        problems.append(f"unexpected in {name}: {', '.join(map(str, unknown))}")
    if problems:
        raise InvalidRequest("; ".join(problems))
    return value


def parse_predict(body) -> PredictRequest:
    body = _fields(body, FIELDS, "request")
    try:
        user_id = check_name(body["user_id"], "user_id")
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from None
    features = _fields(body["features"], FEATURES, "features")
    bad = [k for k in FEATURES if not _number(features[k])]
    if bad:
        raise InvalidRequest(f"features must be finite JSON numbers: {', '.join(bad)}")
    try:
        frame = inputs(pd.DataFrame([[features[k] for k in FEATURES]], columns=list(FEATURES)))
    except ValueError as exc:
        raise InvalidRequest(f"invalid feature values: {exc}") from None
    audit = _fields(body["audit"], AUDIT, "audit")
    sex = audit["SEX"]
    if isinstance(sex, bool) or sex not in SEX_CODES or not isinstance(sex, int):
        raise InvalidRequest("audit.SEX must be the integer 1 or 2")
    return PredictRequest(user_id, frame, sex)
