"""Credit card dataset: deterministic cleaning and stratification by borrower."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/default of credit card clients.xls")
SEED = 42
STATUS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILLS = tuple(f"BILL_AMT{i}" for i in range(1, 7))
CATEGORICAL = ("EDUCATION", "MARRIAGE", *STATUS)
PAYMENTS = tuple(f"PAY_AMT{i}" for i in range(1, 7))
FEATURES = ("LIMIT_BAL", "EDUCATION", "MARRIAGE", "AGE", *STATUS, *BILLS, *PAYMENTS)
CODES = {"EDUCATION": range(1, 5), "MARRIAGE": range(1, 4),
         **{name: range(-2, 10) for name in STATUS}}


def category_codes(series: pd.Series) -> pd.Series:
    """Canonical integer representation of UCI codes, never generic string categories."""
    # Do not let a floating-point conversion round a malformed text code to an integer.
    if not pd.api.types.is_numeric_dtype(series):
        text = series.astype("string").str.strip()
        if not text.str.fullmatch(r"[+-]?[0-9]+(?:\.0+)?", na=False).all():
            raise ValueError(f"Invalid categorical code in {series.name}")
        series = pd.to_numeric(text)
    if (series.dtype.kind not in "iuf" or series.isna().any()
            or not series.between(-(2**63), 2**63 - 1).all() or (series % 1 != 0).any()):
        raise ValueError(f"Expected finite integer codes in {series.name}")
    return series.astype("int64")


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate cleaned inputs on both sides, allowing scaled monetary values."""
    result = df.copy(deep=False)
    for name in FEATURES:
        values = df[name]
        if name in CODES:
            codes = category_codes(values)
            if not codes.isin(CODES[name]).all():
                raise ValueError(f"Unknown code in {name}")
            result[name] = codes
        elif (values.dtype.kind not in "iuf" or values.isna().any()
              or not np.isfinite(values).all()):
            raise ValueError(f"Expected finite numbers in {name}")
    if (not df["AGE"].between(18, 120).all() or (df["AGE"] % 1 != 0).any()
            or (df["LIMIT_BAL"] <= 0).any() or (df[list(PAYMENTS)] < 0).any().any()):
        raise ValueError("Invalid age, limit or payment")
    return result


def validate_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("random_state must be a non-negative integer")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [" ".join(str(c).upper().split()) for c in df.columns]
    df.rename(columns={"DEFAULT PAYMENT NEXT MONTH": "default"}, inplace=True)
    expected = ["ID", "SEX", *FEATURES, "default"]
    if not df.columns.is_unique or set(df.columns) != set(expected) or df.empty:
        raise ValueError("Unexpected credit card schema or empty input")
    df = df[expected].apply(pd.to_numeric, errors="raise")
    values = df.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values != np.trunc(values)).any():
        raise ValueError("The UCI workbook must contain finite integer values")
    df = df.astype("int64")
    if not df["ID"].is_unique or set(df["default"]) != {0, 1}:
        raise ValueError("Expected distinct borrower IDs and both binary classes")
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace(0, 3)
    if not df["SEX"].isin([1, 2]).all():
        raise ValueError("Unknown SEX code")
    df = validate_features(df)
    # Assign the key before splitting. Sorting makes it independent of sheet row order.
    df = df.sort_values("ID").drop(columns="ID").reset_index(drop=True)
    df.insert(0, "user_id", [f"u{i:05d}" for i in range(len(df))])
    return df


def load_data(path: Path = RAW) -> pd.DataFrame:
    return clean_data(pd.read_excel(path, header=1, engine="xlrd"))


def split_data(df: pd.DataFrame, random_state: int = SEED) -> dict[str, pd.DataFrame]:
    """Keep identical feature vectors together, even across different labels."""
    validate_seed(random_state)
    if (not df["user_id"].is_unique or df["user_id"].isna().any()
            or set(df["default"]) != {0, 1} or df[list(FEATURES)].isna().any().any()):
        raise ValueError("Expected unique user_id and binary default")
    rng = np.random.default_rng(random_state)
    y = df["default"].to_numpy(dtype=int)
    # Round total sizes first so separate rounding of classes cannot lose a row.
    sizes = np.diff([0, round(len(y) * .5), round(len(y) * .7), len(y)])
    positives = np.rint(sizes * y.mean()).astype(int)
    positives[-1] = y.sum() - positives[:2].sum()
    remaining = np.column_stack((sizes - positives, positives))
    if (remaining <= 0).any():
        raise ValueError("Too few rows to stratify both classes")
    names = ("reference", "current", "ab")
    parts = [[] for _ in names]
    profiles = df[list(FEATURES)].reset_index(drop=True)
    repeated = profiles.duplicated(keep=False).to_numpy()
    # Reserve intact groups first. Single rows then fill the exact class quotas.
    groups = profiles[repeated].groupby(list(FEATURES), sort=False, dropna=False).groups
    for rows in sorted(groups.values(), key=len, reverse=True):
        counts = np.bincount(y[rows], minlength=2)
        weights = remaining.sum(axis=1) * (remaining >= counts).all(axis=1)
        if not weights.any():
            raise ValueError("Cannot fit repeated profiles into class quotas")
        dest = rng.choice(len(parts), p=weights / weights.sum())
        parts[dest].extend(rows)
        remaining[dest] -= counts
    for target in (0, 1):
        rows = rng.permutation(np.flatnonzero((y == target) & ~repeated))
        cuts = np.cumsum(remaining[:2, target])
        for part, positions in zip(parts, np.split(rows, cuts)):
            part.extend(positions)
    return {name: df.iloc[rng.permutation(part)].reset_index(drop=True)
            for name, part in zip(names, parts)}
