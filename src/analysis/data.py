"""Load one confirmatory A/B run and prove the data are fit for analysis.

Sources: the router journal `ab_requests.csv`, the configuration journal `ab_configs.jsonl`,
the labels `ab_ground_truth.csv` and the summary `ab_simulation_<id>.json` of
`src.router.simulate_traffic`, plus the published split set of the design.

The analysed set is exactly the labels of one simulation (one `simulation_id`), joined to
the journal on `request_id`, the only key between them. Requests without a label of this
simulation (README examples, sticky checks, other runs) are not part of the experiment: they
are counted and excluded, never matched by user. Every check is recorded; if any fails,
`DataQualityError` lists all failures and no metric is computed.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.design import DesignError, fixed_at
from src.data.prepare import FEATURES
from src.drift.storage import load_batch
from src.router import routing
from src.router.journal import COLUMNS

TRUTH = ("simulation_id", "request_id", "user_id", "config_version", "default", "sent_at")
VARIANTS = ("A", "B")


class DataQualityError(ValueError):
    """The experiment data failed at least one check; nothing may be analysed."""

    def __init__(self, checks: list):
        self.checks = checks
        failed = [c for c in checks if not c["passed"]]
        super().__init__("; ".join(f"{c['name']}: {c['detail']}" for c in failed))


@dataclass
class Experiment:
    frame: pd.DataFrame  # one row per user: request, variant, model, score, class, label
    config: dict
    summary: dict
    checks: list = field(default_factory=list)
    excluded_requests: int = 0
    sources: dict = field(default_factory=dict)

    def group(self, variant: str) -> dict:
        part = self.frame[self.frame["variant"] == variant]
        return dict(y=part["default"].to_numpy(dtype=int),
                    probability=part["score"].to_numpy(dtype=float),
                    prediction=part["prediction"].to_numpy(dtype=int))


def _read_csv(path: Path, header: tuple) -> pd.DataFrame:
    with path.open(encoding="utf-8", newline="") as stream:
        found = tuple(next(csv.reader(stream), ()))
    if found != header:
        raise DataQualityError([dict(name=f"header:{path.name}", passed=False,
                                     detail=f"unexpected header {found[:6]}...")])
    # Identifiers stay text; numbers are parsed explicitly below.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _configs(path: Path) -> tuple[dict, list]:
    """Configuration versions by number, and the numbers written more than once."""
    records, repeated = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["config_version"] in records:
                repeated.append(record["config_version"])
            records[record["config_version"]] = record
    return records, repeated


def _times(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, errors="coerce", format="ISO8601")


def _numbers(series: pd.Series, kind=float) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float if kind is float else "Float64")


class _Checks:
    def __init__(self):
        self.items = []

    def add(self, name: str, passed, detail) -> bool:
        self.items.append(dict(name=name, passed=bool(passed), detail=detail))
        return bool(passed)

    def raise_if_failed(self):
        if not all(c["passed"] for c in self.items):
            raise DataQualityError(self.items)


def load_experiment(*, requests: Path, ground_truth: Path, configs: Path, design: dict,
                    data_root: Path, simulation_id: str | None = None,
                    summary: Path | None = None) -> Experiment:
    """Join labels and journal, verify the run against the design and the data version."""
    requests, ground_truth, configs = Path(requests), Path(ground_truth), Path(configs)
    log, truth = _read_csv(requests, COLUMNS), _read_csv(ground_truth, TRUTH)
    records, repeated = _configs(configs)
    checks = _Checks()

    # One simulation, chosen explicitly or the only one in the label file.
    runs = sorted(set(truth["simulation_id"]))
    if simulation_id is None and len(runs) == 1:
        simulation_id = runs[0]
    if not checks.add("single_simulation", simulation_id in runs,
                      f"simulation {simulation_id} among {len(runs)} runs in the label file"):
        checks.raise_if_failed()
    labels = truth[truth["simulation_id"] == simulation_id].copy()
    summary_path = Path(summary) if summary else ground_truth.parent / \
        f"ab_simulation_{simulation_id}.json"
    run = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    checks.add("summary_present", run.get("simulation_id") == simulation_id,
               f"{summary_path.name} {'found' if run else 'missing'}")
    checks.add("run_complete",
               run and run.get("stopped") is None and run.get("failed") == 0
               and run.get("variant_mismatches") == 0 and run.get("sent") == run.get("rows")
               == run.get("succeeded") == design["data"]["ab_rows"],
               f"rows {run.get('rows')}, sent {run.get('sent')}, succeeded "
               f"{run.get('succeeded')}, failed {run.get('failed')}, stopped {run.get('stopped')}")
    checks.add("run_data_version",
               run.get("data_version") == design["data"]["version"]
               and run.get("ab_sha256") == design["data"]["ab_sha256"],
               f"run {run.get('data_version')}, design {design['data']['version']}")

    # Join on request_id only: unique on both sides, no label without a request.
    checks.add("labels_unique_request_id", labels["request_id"].is_unique,
               f"{labels['request_id'].duplicated().sum()} repeated request_id in the labels")
    checks.add("journal_unique_request_id", log["request_id"].is_unique,
               f"{log['request_id'].duplicated().sum()} repeated request_id in the journal")
    joined = labels.merge(log, on="request_id", how="left", suffixes=("_truth", ""),
                          indicator=True, validate="one_to_one"
                          if labels["request_id"].is_unique and log["request_id"].is_unique
                          else None)
    lost = int((joined["_merge"] != "both").sum())
    checks.add("join_without_losses", lost == 0 and len(joined) == len(labels),
               f"{len(labels)} labels, {lost} without a journal row, {len(joined)} joined")
    excluded = int((~log["request_id"].isin(labels["request_id"])).sum())
    joined = joined[joined["_merge"] == "both"].drop(columns="_merge")

    # Users: each once, the same user on both sides, the whole A/B split.
    checks.add("one_request_per_user", joined["user_id"].is_unique,
               f"{joined['user_id'].duplicated().sum()} users with more than one request")
    checks.add("user_matches_label", (joined["user_id"] == joined["user_id_truth"]).all(),
               f"{(joined['user_id'] != joined['user_id_truth']).sum()} user mismatches")
    checks.add("config_matches_label",
               (joined["config_version"] == joined["config_version_truth"]).all(),
               "label and journal configuration versions agree")

    # One configuration, equal to the design; a version number is written once.
    checks.add("configuration_versions_unique", not repeated,
               f"configuration versions written more than once: {sorted(set(repeated))}"
               if repeated else "each configuration version written once")
    versions = sorted(set(joined["config_version"]))
    single = len(versions) == 1
    checks.add("single_configuration", single, f"configuration versions {versions}")
    config = records.get(int(versions[0])) if single and versions[0].isdigit() else None
    expected = dict(salt=design["routing"]["salt"], traffic_b=design["routing"]["traffic_b"],
                    mode="ab")
    model_keys = ("name", "version", "run_id", "threshold")
    same = (config is not None
            and all(config.get(k) == v for k, v in expected.items())
            and config.get("effective_traffic_b") == design["routing"]["traffic_b"]
            and all(config.get(side, {}) and {k: config[side][k] for k in model_keys}
                    == {k: design[side][k] for k in model_keys}
                    for side in ("model_a", "model_b")))
    checks.add("configuration_matches_design", same,
               "salt, share, mode and both models (version, run, threshold) equal the design"
               if same else f"journal config {config}")
    joined_counts = {"by_config": {str(k): int(v) for k, v in
                                   joined["config_version"].value_counts().items()},
                     "variants": {k: int(v) for k, v in
                                  joined["variant"].value_counts().items()}}
    checks.add("run_configuration", run.get("config_version") == (config or {}).get(
        "config_version") and run.get("succeeded_by_config") == joined_counts["by_config"],
               f"summary config {run.get('config_version')}, summary by config "
               f"{run.get('succeeded_by_config')}, joined rows by config "
               f"{joined_counts['by_config']}")
    checks.add("summary_counts_match_joined",
               run.get("succeeded") == len(joined)
               and run.get("variants") == joined_counts["variants"],
               f"summary succeeded {run.get('succeeded')}, variants {run.get('variants')}; "
               f"joined {len(joined)}, variants {joined_counts['variants']}")
    # The design is fixed before the first request of the run (earliest label or journal
    # time; no monotonic order of the timestamps is assumed).
    times = pd.concat([_times(labels["sent_at"]), _times(joined["timestamp"])])
    first = times.min() if times.notna().all() else pd.NaT
    try:
        fixed = pd.Timestamp(fixed_at(design))
    except DesignError as exc:
        fixed = None
        detail = str(exc)
    else:
        detail = (f"design fixed {fixed.isoformat()}, first request {first.isoformat()}"
                  if pd.notna(first) else "request or label times are missing or not ISO 8601")
    checks.add("design_fixed_before_traffic",
               fixed is not None and pd.notna(first) and fixed < first, detail)
    if not single or config is None:
        checks.raise_if_failed()

    # Variant -> model and routing.
    joined["bucket_n"] = _numbers(joined["bucket"])
    joined["score"] = _numbers(joined["score"])
    joined["prediction"] = _numbers(joined["prediction"])
    joined["threshold_n"] = _numbers(joined["threshold"])
    joined["default"] = _numbers(joined["default"])
    checks.add("variants_known", joined["variant"].isin(VARIANTS).all(),
               f"variants {sorted(set(joined['variant']))}")
    wrong_model = 0
    for variant, side in zip(VARIANTS, ("model_a", "model_b")):
        part = joined[joined["variant"] == variant]
        model = config[side]
        wrong_model += int(((part["model_name"] != model["name"])
                            | (part["model_version"] != str(model["version"]))
                            | (part["model_run_id"] != model["run_id"])
                            | (part["threshold_n"] != float(model["threshold"]))).sum())
    checks.add("variant_model_versions", wrong_model == 0,
               f"{wrong_model} rows served by another model than the configured one")
    buckets = joined["user_id"].map(lambda u: routing.bucket(config["salt"], u))
    routed = buckets.map(lambda b: routing.choose(b, config["effective_traffic_b"]))
    checks.add("routing_matches_salt",
               (buckets == joined["bucket_n"]).all() and (routed == joined["variant"]).all(),
               f"{(routed != joined['variant']).sum()} variants differ from the salted hash")

    # Outputs and labels.
    valid_score = joined["score"].between(0, 1) & np.isfinite(joined["score"])
    checks.add("probabilities_valid", valid_score.all(),
               f"{(~valid_score).sum()} scores outside [0, 1] or missing")
    checks.add("classes_valid", joined["prediction"].isin((0, 1)).all(),
               "predictions are 0 or 1")
    threshold_ok = (joined["prediction"] == (joined["score"] >= joined["threshold_n"])
                    .astype(float))
    checks.add("classes_match_thresholds", threshold_ok.all(),
               f"{(~threshold_ok).sum()} classes disagree with score >= stored threshold")
    checks.add("labels_valid", joined["default"].isin((0, 1)).all(), "labels are 0 or 1")

    # Independence and completeness against the published A/B split.
    parts, report = load_batch(Path(data_root), design["data"]["date"])
    checks.add("data_version_matches_design",
               report["dataset"]["version"] == design["data"]["version"]
               and report["dataset"]["sha256"]["ab"] == design["data"]["ab_sha256"],
               f"report {report['dataset']['version']}")
    ab = parts["ab"].assign(user_id=lambda f: f["user_id"].astype(str)).set_index("user_id")
    training_users = set(parts["reference"]["user_id"].astype(str)) | set(
        parts["current"]["user_id"].astype(str))
    users = set(joined["user_id"])
    checks.add("whole_ab_sample", users == set(ab.index) and len(joined) == len(ab),
               f"{len(users)} users analysed, {len(ab)} in the A/B split, "
               f"{len(users - set(ab.index))} outside it")
    checks.add("independent_of_training_splits", users.isdisjoint(training_users),
               f"{len(users & training_users)} users also in Reference or Current")
    aligned = ab.reindex(joined["user_id"])
    checks.add("labels_match_split",
               (aligned["default"].to_numpy(dtype=float) == joined["default"].to_numpy()).all(),
               "logged label equals the label of the published A/B split")
    feature_ok = True
    for name in (*FEATURES, "SEX"):
        if name not in joined:
            feature_ok = False
            break
        left = _numbers(joined[name]).to_numpy()
        right = aligned[name].to_numpy(dtype=float)
        feature_ok &= bool(np.allclose(left, right, rtol=0, atol=1e-9, equal_nan=False))
    checks.add("features_present_and_match_split", feature_ok,
               "22 model features and SEX equal the published A/B rows")
    for side in ("model_a", "model_b"):
        training = design[side].get("training") or {}
        checks.add(f"{side}_trained_outside_ab",
                   training.get("sample") in ("reference", "current")
                   and training.get("split_seed") == report["random_state"],
                   f"trained on {training.get('sample')} of split seed "
                   f"{training.get('split_seed')}, A/B split seed {report['random_state']}")
    checks.raise_if_failed()

    frame = joined.rename(columns={"model_version": "model_version_text"})[
        ["request_id", "user_id", "config_version", "variant", "model_version_text",
         "model_run_id", "threshold_n", "score", "prediction", "default", "AGE",
         "LIMIT_BAL", "SEX"]].rename(
        columns={"model_version_text": "model_version", "threshold_n": "threshold"})
    frame = frame.astype(dict(score=float, prediction=int, default=int, threshold=float,
                              AGE=float, LIMIT_BAL=float, SEX=int))
    frame = frame.sort_values("user_id").reset_index(drop=True)
    return Experiment(frame=frame, config=config, summary=run, checks=checks.items,
                      excluded_requests=excluded,
                      sources=dict(requests=requests.as_posix(),
                                   ground_truth=ground_truth.as_posix(),
                                   configs=configs.as_posix(), summary=summary_path.as_posix(),
                                   simulation_id=simulation_id,
                                   data_root=Path(data_root).as_posix()))
