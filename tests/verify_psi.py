"""Reproduce the Issue 2 measurements on the original UCI workbook."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.prepare import FEATURES, RAW, SEED, load_data
from src.data.scenarios import apply_drift
from src.drift.check import check_drift, run
from src.drift.psi import calibrate, psi
from src.drift.storage import load_batch

SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
GRID = {
    "age_shift": ("AGE", (2, 5, 8)),
    "limit_shift": ("LIMIT_BAL", (.10, .35, .70)),
    "class_balance": ("default", (.32, .40, .45, .60)),
}
THRESHOLD_CONTROLS = {"age_shift": 5, "class_balance": .45}


def verify_splits(root: Path) -> dict[str, pd.DataFrame]:
    """Compare two complete batches, including saved bytes and profile isolation."""
    data = load_data()
    assert len(data) == 30_000 and data["default"].sum() == 6636
    names = ("reference", "current", "ab")
    def file_hashes(report):
        folder = root / "data" / "processed" / report["dataset"]["version"]
        return {k: hashlib.sha256((folder / f"{k}.csv").read_bytes()).hexdigest() for k in names}

    first = run(output_root=root, run_date="2026-01-01")
    hashes = file_hashes(first)
    second = run(output_root=root, run_date="2026-01-01")
    assert first["dataset"]["version"] != second["dataset"]["version"]
    assert {**first, "dataset": second["dataset"]} == second
    assert hashes == first["dataset"]["sha256"] == file_hashes(second) == file_hashes(first)
    assert json.loads((root / "reports/drift_2026-01-01.json").read_text()) == second
    samples, published = load_batch(root, "2026-01-01")
    assert published == second
    assert [len(frame) for frame in samples.values()] == [15_000, 6_000, 9_000]
    all_rows = pd.concat(samples.values(), ignore_index=True)
    assert all_rows.user_id.is_unique
    pd.testing.assert_frame_equal(data, all_rows.sort_values("user_id").reset_index(drop=True))
    profiles = list(FEATURES)
    distinct = sum(len(part.drop_duplicates(profiles)) for part in samples.values())
    assert distinct == len(data.drop_duplicates(profiles))
    rates = [float(part["default"].mean()) for part in samples.values()]
    assert max(rates) - min(rates) <= .01
    print("CHECK splits", rates, "distinct profiles", distinct, "sha256", hashes)
    return samples


def main() -> None:
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected XLS checksum")
    with TemporaryDirectory() as temp:
        parts = verify_splits(Path(temp))
    ref, cur = parts["reference"], parts["current"]
    identity = max(psi(ref[k], ref[k]) for k in FEATURES)
    control = check_drift(ref, cur)
    maximum = max(v["psi"] for v in control["features"].values())
    print("CHECK none", identity, maximum, control["drift"])
    assert identity <= 1e-6 and maximum < .1 and not control["drift"]
    sizes = {len(cur)}
    sensitive = True
    for scenario, (column, levels) in GRID.items():
        series = []
        for level in (None, *levels):
            sample = cur if level is None else apply_drift(cur, scenario, level)
            report = check_drift(ref, sample)
            value = (report["target_psi"] if column == "default"
                     else report["features"][column]["psi"])
            series.append(value)
            if level is not None and level == THRESHOLD_CONTROLS.get(scenario):
                sensitive &= value > .2
            sizes.add(len(sample))
            print("CHECK", scenario, level, len(sample), round(value, 8),
                  round(max(v["psi"] for v in report["features"].values()), 8),
                  report["significant_keys"], report["drift"])
        increasing = all(a < b for a, b in zip(series, series[1:]))
        print("CHECK historical strict increase on sparse grid", scenario, increasing)
    for size in sorted(sizes):
        print("CHECK bootstrap", calibrate(ref, size, repeats=1000, random_state=SEED))
    if not sensitive:
        raise AssertionError("Sensitivity criteria not met on the specified grid")
    print("CHECK sparse grid only. Run tests/verify_sensitivity.py for approved C3")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    main()
