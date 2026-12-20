"""Send the held-out A/B sample to the router as real HTTP requests.

The sample is the `ab` split of one published data version (`src.drift.storage.load_batch`
with an explicit root and date), never a directory chosen by time. Each row becomes one
POST /predict with its stable `user_id`, the 22 model features and `SEX` as the audit
field. The label `default` is never sent: it is appended to `ab_ground_truth.csv` together
with the `request_id` of the answer, the only key that links it to `ab_requests.csv`.

Before sending, the script refuses models trained on another split seed, whose training
rows could include A/B users. It checks every answer against the assignment computed
locally from the published salt and share. If an answer comes with another configuration
version, its label is still saved with the version of the answer, and the run stops: the
summary field `stopped` gives the reason and the exit code is 1. Each configuration is
analysed separately.

Usage (inside the router container):
    python -m src.router.simulate_traffic --root data/processed/<root> --date 2026-12-18
"""

import argparse
import csv
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from src.data.prepare import FEATURES
from src.drift.storage import load_batch
from src.router import routing
from src.router.journal import now

log = logging.getLogger(__name__)

TRUTH = ("simulation_id", "request_id", "user_id", "config_version", "default", "sent_at")
TRAINING_SAMPLES = ("reference", "current")


class SimulationError(RuntimeError):
    pass


def call(url: str, path: str, body=None, timeout: float = 30) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(url.rstrip("/") + path, data=data, method="GET" if body is None else "POST",
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        try:
            return exc.code, json.load(exc)
        except ValueError:
            return exc.code, {"error": exc.reason}


def payload(row) -> dict:
    features = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in FEATURES}
    return {"user_id": str(row["user_id"]), "features": features, "audit": {"SEX": int(row["SEX"])}}


def check_models(health: dict, report: dict) -> None:
    """Both models must come from the split that kept the A/B rows out of training."""
    if not health.get("ready"):
        raise SimulationError(f"The router is not ready: {health.get('error')}")
    for name, model in health["models"].items():
        if model is None:
            continue
        training = model.get("training") or {}
        if (training.get("sample") not in TRAINING_SAMPLES
                or str(training.get("split_seed")) != str(report["random_state"])):
            raise SimulationError(
                f"Model {name} (version {model['version']}) was trained on sample "
                f"{training.get('sample')!r} with split_seed {training.get('split_seed')!r}; "
                f"the A/B rows of seed {report['random_state']} may overlap its training data")


def simulate(url: str, root: Path, day: str, log_dir: Path, limit: int | None = None,
             timeout: float = 30) -> dict:
    parts, report = load_batch(root, day)
    frame = parts["ab"]
    if "default" not in frame or "SEX" not in frame:
        raise SimulationError("The ab split has no default or SEX column")
    if limit is not None:
        frame = frame.head(limit)
    status, health = call(url, "/health", timeout=timeout)
    if status != 200:
        raise SimulationError(f"GET /health returned {status}")
    check_models(health, report)
    status, config = call(url, "/config", timeout=timeout)
    if status != 200 or config.get("config_version") is None:
        raise SimulationError(f"GET /config returned {status}: {config}")

    simulation_id = uuid4().hex
    log_dir.mkdir(parents=True, exist_ok=True)
    truth_path = log_dir / "ab_ground_truth.csv"
    new_file = not truth_path.exists() or truth_path.stat().st_size == 0
    if not new_file:
        with truth_path.open(encoding="utf-8", newline="") as stream:
            if tuple(next(csv.reader(stream), ())) != TRUTH:
                raise SimulationError(f"{truth_path} has another header; move it away")
    errors, variants, mismatches = Counter(), Counter(), 0
    sent = succeeded = 0
    stopped, by_config = None, Counter()
    with truth_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if new_file:
            writer.writerow(TRUTH)
        for row in frame.to_dict("records"):
            user_id = str(row["user_id"])
            sent_at = now()
            sent += 1
            try:
                status, answer = call(url, "/predict", payload(row), timeout=timeout)
            except URLError as exc:
                errors[f"connection: {exc.reason}"] += 1
                continue
            if status != 200:
                errors[f"{status}: {answer.get('error')}"] += 1
                continue
            # The answer is logged by the router: save its label before anything else.
            writer.writerow([simulation_id, answer["request_id"], user_id,
                             answer["config_version"], int(row["default"]), sent_at])
            stream.flush()
            succeeded += 1
            by_config[answer["config_version"]] += 1
            if answer["config_version"] != config["config_version"]:
                stopped = (f"The configuration changed from {config['config_version']} to "
                           f"{answer['config_version']} during simulation {simulation_id}; the "
                           "label of this answer is saved with configuration "
                           f"{answer['config_version']}, the run is stopped")
                log.error("%s", stopped)
                break
            expected = routing.variant(config["salt"], user_id, config["effective_traffic_b"])
            mismatches += answer["variant"] != expected
            variants[answer["variant"]] += 1
            if sent % 1000 == 0:
                log.info("%d sent, %d succeeded", sent, succeeded)
        os.fsync(stream.fileno())
    summary = dict(simulation_id=simulation_id, url=url, data_root=str(root), date=day,
                   data_version=report["dataset"]["version"],
                   ab_sha256=report["dataset"]["sha256"]["ab"], rows=len(frame), sent=sent,
                   succeeded=succeeded, failed=sum(errors.values()), errors=dict(errors),
                   variant_mismatches=int(mismatches), variants=dict(variants),
                   succeeded_by_config={str(k): v for k, v in sorted(by_config.items())},
                   stopped=stopped,
                   config_version=config["config_version"], salt=config["salt"],
                   traffic_b=config["traffic_b"],
                   effective_traffic_b=config["effective_traffic_b"], mode=config["mode"],
                   models={k: None if v is None else v["version"]
                           for k, v in health["models"].items()},
                   finished_at=now())
    (log_dir / f"ab_simulation_{simulation_id}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:5001")
    parser.add_argument("--root", type=Path, required=True,
                        help="results root with reports/drift_<date>.json and data/processed/")
    parser.add_argument("--date", required=True, help="date of the published data version")
    parser.add_argument("--log-dir", type=Path, default=Path(os.environ.get("AB_LOG_DIR", "logs")))
    parser.add_argument("--limit", type=int, help="send only the first N rows")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        summary = simulate(args.url, args.root, args.date, args.log_dir, args.limit)
    except (SimulationError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 2
    print(json.dumps(summary, indent=2))
    ok = summary["failed"] == 0 and summary["variant_mismatches"] == 0 and not summary["stopped"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
