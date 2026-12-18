"""Publish immutable split sets with the dated report as the only commit point."""

import hashlib
import json
import os
import re
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

NAMES = ("reference", "current", "ab")


def _report_path(root: Path, day: str) -> Path:
    return root / "reports" / f"drift_{date.fromisoformat(day).isoformat()}.json"


def _publish(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                prefix=".drift-", newline="", delete=False)
    temp = Path(handle.name)
    try:
        with handle as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Close before replacement on Windows. Do not unlink the old report first.
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_batch(parts: dict, report: dict, root: Path) -> dict:
    """Unpublished directories are never read, including after process termination."""
    path = _report_path(root, report["date"])
    version = uuid4().hex
    directory = root / "data" / "processed" / version
    if set(parts) != set(NAMES):
        raise ValueError("A complete split set is required")
    ids = set()
    for frame in parts.values():
        keys = frame["user_id"]
        if keys.empty or keys.isna().any() or not keys.is_unique or not ids.isdisjoint(keys):
            raise ValueError("Invalid user_id across splits")
        ids.update(keys)
    hashes = {}
    try:
        directory.mkdir(parents=True, exist_ok=False)
        for name in NAMES:
            csv = directory / f"{name}.csv"
            with csv.open("x", encoding="utf-8", newline="") as stream:
                parts[name].to_csv(stream, index=False, lineterminator="\n")
                stream.flush()
                os.fsync(stream.fileno())
            hashes[name] = hashlib.sha256(csv.read_bytes()).hexdigest()
        published = dict(report, dataset={"version": version, "sha256": hashes})
        _publish(path, published)
        return published
    except PermissionError as exc:
        raise PermissionError("Check output_root permissions and open file handles") from exc


def load_batch(root: Path, day: str) -> tuple[dict, dict]:
    """Pin one version before opening any CSV. Never fall back to loose files."""
    import pandas as pd

    report = json.loads(_report_path(root, day).read_text(encoding="utf-8"))
    dataset = report.get("dataset", {})
    version = dataset.get("version", "")
    if (report.get("date") != day or not re.fullmatch("[0-9a-f]{32}", version)
            or set(dataset.get("sha256", {})) != set(NAMES)):
        raise ValueError("Missing or invalid dataset version")
    directory = root / "data" / "processed" / version
    parts = {}
    for name in NAMES:
        content = (directory / f"{name}.csv").read_bytes()
        if hashlib.sha256(content).hexdigest() != dataset["sha256"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        parts[name] = pd.read_csv(BytesIO(content))
    ids = pd.concat([frame["user_id"] for frame in parts.values()], ignore_index=True)
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Missing or repeated user_id across splits")
    return parts, report
