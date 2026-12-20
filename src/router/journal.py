"""Experiment configurations and the request log of the A/B router.

`ab_configs.jsonl` holds one line per configuration version: salt, share of B, mode and the
exact models A and B. A new version is written whenever any of them changes, so the
analysis can stay within one configuration.

`ab_requests.csv` holds one line per successful prediction. A line is built in memory and
appended under a lock, then synced to disk before the response is sent. A line cut by a
crash has no successful response; it is removed on the next start.

A write that fails after it has started (write, flush or fsync) is undone: the file is cut
back to its size before the write, so a failed request or configuration never stays in
it and counters keep matching the file. If even that fails, the file state is unknown: the
journal is marked broken and refuses every further write until the operator inspects the
last line and restarts the service. One process writes the files: run one worker.
"""

import csv
import io
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from src.data.prepare import FEATURES

log = logging.getLogger(__name__)

COLUMNS = ("timestamp", "request_id", "config_version", "user_id", "bucket", "variant",
           "model_name", "model_version", "model_run_id", "threshold", *FEATURES, "SEX",
           "score", "prediction", "latency_ms")
IDENTITY = ("salt", "traffic_b", "mode", "model_a", "model_b")
MODEL_KEYS = ("name", "version", "run_id", "threshold")


class JournalError(RuntimeError):
    """A log file cannot be used safely; nothing is appended to it."""


class JournalWriteError(JournalError):
    """The write failed and nothing of it is left in the file: the state is unchanged."""


class JournalUncertain(JournalError):
    """A failed write could not be undone: the file may hold an unconfirmed last line."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _drop_partial_tail(path: Path) -> None:
    """Remove bytes after the last newline: an interrupted write, never a confirmed line."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
        with path.open("r+b") as stream:
            stream.truncate(keep)
        log.warning("Removed an incomplete last line of %s (%d bytes)", path, len(data) - keep)


def _append(path: Path, text: str) -> None:
    """Append and sync, or leave the file exactly as it was (or raise JournalUncertain)."""
    data = text.encode("utf-8")
    start = path.stat().st_size if path.exists() else 0
    try:
        # Unbuffered: no data can be written later by closing a buffer after a rollback.
        stream = path.open("ab", buffering=0)
    except OSError as exc:
        raise JournalWriteError(f"{path} cannot be opened for writing: {exc}") from exc
    with stream:
        try:
            view = memoryview(data)
            while view:
                view = view[stream.write(view):]
            os.fsync(stream.fileno())
        except BaseException as exc:
            try:
                os.ftruncate(stream.fileno(), start)
                os.fsync(stream.fileno())
            except OSError as undo:
                raise JournalUncertain(
                    f"{path}: a write failed ({exc}) and the file could not be cut back to "
                    f"{start} bytes ({undo}). The last line may be unconfirmed: check it, remove "
                    "it if it is the failed write, then restart the service") from exc
            raise JournalWriteError(f"{path}: the write failed and was undone ({exc})") from exc


def _model_key(described: dict | None) -> dict | None:
    return None if described is None else {k: described[k] for k in MODEL_KEYS}


class ConfigStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.history = []
        self.broken = None
        if self.path.exists():
            _drop_partial_tail(self.path)
            for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    raise JournalError(f"{self.path}: line {number} is not JSON") from None
                if record.get("config_version") != number:
                    raise JournalError(f"{self.path}: line {number} has config_version "
                                       f"{record.get('config_version')}, expected {number}")
                self.history.append(record)

    @property
    def current(self) -> dict | None:
        return self.history[-1] if self.history else None

    def get(self, version: int) -> dict | None:
        return self.history[version - 1] if 1 <= version <= len(self.history) else None

    def apply(self, *, salt: str, traffic_b: float, models, reason: str) -> tuple[dict, bool]:
        """Return the configuration for these settings, writing a new version if needed."""
        b = models.b.describe() if models.b is not None else None
        record = dict(salt=salt, traffic_b=traffic_b, mode=models.mode,
                      effective_traffic_b=traffic_b if b is not None else 0.0,
                      model_a=_model_key(models.a.describe()), model_b=_model_key(b))
        with self.lock:
            last = self.current
            if last is not None and all(last[k] == record[k] for k in IDENTITY):
                return last, False
            if self.broken:
                raise JournalUncertain(self.broken)
            record = dict(config_version=len(self.history) + 1, created_at=now(), reason=reason,
                          **record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                _append(self.path, json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            except JournalUncertain as exc:
                self.broken = str(exc)
                raise
            # Only a version that is on disk is counted: a failed write reuses no number.
            self.history.append(record)
            log.info("Configuration %s: %s", record["config_version"], record)
            return record, True


class RequestLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.broken = None
        self._reset()
        if self.path.exists() and self.path.stat().st_size:
            _drop_partial_tail(self.path)
            with self.path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                if tuple(next(reader, ())) != COLUMNS:
                    raise JournalError(f"{self.path} has another header. Move the file away to "
                                       "start a new log; it is never rewritten")
                for row in reader:
                    if len(row) != len(COLUMNS):
                        raise JournalError(f"{self.path}: line {reader.line_num} has "
                                           f"{len(row)} fields, expected {len(COLUMNS)}")
                    self._count(int(row[2]), row[5], row[3])

    def _reset(self) -> None:
        self.counts: dict[int, dict[str, int]] = {}
        self.users: dict[int, dict[str, set]] = {}

    def _count(self, config: int, variant: str, user_id: str) -> None:
        self.counts.setdefault(config, {"A": 0, "B": 0})[variant] += 1
        self.users.setdefault(config, {"A": set(), "B": set()})[variant].add(user_id)

    def append(self, record: dict) -> None:
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerow([record[k] for k in COLUMNS])
        with self.lock:
            if self.broken:
                raise JournalUncertain(self.broken)
            try:
                if not self.path.exists() or not self.path.stat().st_size:
                    # A new file: counters describe this file only.
                    self._reset()
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    header = io.StringIO()
                    csv.writer(header, lineterminator="\n").writerow(COLUMNS)
                    _append(self.path, header.getvalue())
                _append(self.path, buffer.getvalue())
            except JournalUncertain as exc:
                self.broken = str(exc)
                raise
            # Counted only after the line is on disk, so /stats equals the file.
            self._count(record["config_version"], record["variant"], record["user_id"])

    def stats(self, config: int) -> dict:
        with self.lock:
            counts = dict(self.counts.get(config, {"A": 0, "B": 0}))
            users = {k: len(v) for k, v in self.users.get(config, {"A": (), "B": ()}).items()}
            versions = {str(k): sum(v.values()) for k, v in sorted(self.counts.items())}
        total = sum(counts.values())
        variants = {k: dict(requests=counts[k], users=users[k],
                            share=round(counts[k] / total, 6) if total else None)
                    for k in ("A", "B")}
        return dict(requests=total, variants=variants, requests_by_config=versions)
