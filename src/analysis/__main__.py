"""Analyse one confirmatory A/B run: `python -m src.analysis` (see `make ab-analysis`).

Compute mode (default) reads the journals, the labels, the design and the published split
set, and writes to --out: results.json (deterministic, no timestamps), the bootstrap
distributions (bootstrap_distribution.csv), figures/ and ab_report.md. It never writes to
MLflow. --apply additionally records the result in an MLflow run, moves the stages the
decision requires and tags both versions (src.analysis.apply); a repeat changes nothing.

Exit codes: 0 analysis done (either decision), 2 the design or the data failed a check
(nothing analysed; checks.json written for data), 3 nothing applied: the result does not
belong to the design, or the Registry does not match the experiment (or changed before the
stage change; then the analysis run is kept with the tag ab_application=not_applied).
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from src.analysis.compute import analyse, canonical
from src.analysis.data import DataQualityError, load_experiment
from src.analysis.design import DesignError, load_design
from src.analysis.report import figures, render

log = logging.getLogger("src.analysis")


DISTRIBUTION = ("f1_a", "f1_b", "delta", "roc_auc_a", "roc_auc_b", "delta_roc_auc")


def _write_distribution(path: Path, distribution: dict) -> None:
    """One row per valid resample pair; a column shorter than the others (degenerate
    resamples of that metric) is left empty at the end."""
    columns = [distribution[k] for k in DISTRIBUTION]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("iteration", *DISTRIBUTION))
        for i in range(max(len(c) for c in columns)):
            writer.writerow((i, *(repr(float(c[i])) if i < len(c) else "" for c in columns)))


def run(args) -> int:
    try:
        design, design_sha = load_design(args.design)
    except (DesignError, OSError) as exc:
        log.error("Design rejected, nothing analysed and nothing applied: %s", exc)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    try:
        experiment = load_experiment(
            requests=Path(args.requests or log_dir / "ab_requests.csv"),
            ground_truth=Path(args.ground_truth or log_dir / "ab_ground_truth.csv"),
            configs=Path(args.configs or log_dir / "ab_configs.jsonl"),
            design=design, data_root=Path(args.data_root or design["data"]["root"]),
            simulation_id=args.simulation_id, summary=args.summary)
    except (DataQualityError, OSError) as exc:
        checks = getattr(exc, "checks", [dict(name="inputs_readable", passed=False,
                                               detail=f"{type(exc).__name__}: {exc}")])
        (out / "checks.json").write_text(json.dumps(
            dict(status="invalid", design_sha256=design_sha, checks=checks), indent=2,
            ensure_ascii=False) + "\n", encoding="utf-8")
        log.error("Data failed checks, nothing analysed and nothing applied: %s", exc)
        return 2
    results, distribution = analyse(experiment, design, design_sha)
    (out / "results.json").write_bytes(canonical(results) + b"\n")
    _write_distribution(out / "bootstrap_distribution.csv", distribution)
    figures(results, distribution, out / "figures")
    registry = None
    mode = "compute"
    if args.apply:
        from src.analysis.apply import InvalidResult, StaleDecision, apply

        mode = "apply"
        (out / "ab_report.md").write_text(render(results, design, figures_dir="figures",
                                                 registry=None, mode="compute",
                                                 notes=args.note), encoding="utf-8")
        try:
            registry = apply(results, design, out, design_sha256=design_sha)
        except (InvalidResult, StaleDecision) as exc:
            log.error("Not applied: %s", exc)
            return 3
        (out / "registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False,
                                                      default=str) + "\n", encoding="utf-8")
    (out / "ab_report.md").write_text(render(results, design, figures_dir="figures",
                                             registry=registry, mode=mode, notes=args.note),
                                      encoding="utf-8")
    summary = dict(experiment_id=results["experiment_id"], mode=mode,
                   decision=results["decision"]["decision"],
                   conclusion=results["decision"]["conclusion"],
                   reason=results["decision"]["reason"],
                   results_sha256=results["results_sha256"], out=out.as_posix())
    if registry:
        summary.update(run_id=registry["run_id"], phase=registry["phase"],
                       stages=registry["state"]["stages"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, default=Path("reports/ab_design.json"))
    p.add_argument("--log-dir", type=Path, default=Path("logs"),
                   help="directory of the router journals (default for the three files)")
    p.add_argument("--requests", type=Path, help="ab_requests.csv")
    p.add_argument("--ground-truth", type=Path, help="ab_ground_truth.csv")
    p.add_argument("--configs", type=Path, help="ab_configs.jsonl")
    p.add_argument("--summary", type=Path, help="ab_simulation_<id>.json")
    p.add_argument("--simulation-id", help="required if the label file holds several runs")
    p.add_argument("--data-root", type=Path, help="default: the data root of the design")
    p.add_argument("--out", type=Path, default=Path("logs/ab-analysis"))
    p.add_argument("--apply", action="store_true",
                   help="record in MLflow and apply the decision to the Registry")
    p.add_argument("--note", action="append", default=[],
                   help="extra limitation for the report (repeatable)")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
