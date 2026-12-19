"""Failure scenarios of the retraining DAG steps against a real MLflow server (not collected
by pytest). Run inside the scheduler container of a TEST stand, from /opt/airflow:

    python tests/verify_pipeline.py --prefix i5-verify-1

Isolation: the prefix is the cycle namespace (src.pipeline.steps.cycle_identity), so the
cycle ID, its data directory `data/verify/<prefix>/` and the MLflow run names
`retraining_pipeline__<prefix>.<cycle>__<attempt>` never coincide with a DAG cycle or with
another prefix. Registry checks use separate registered models `<prefix>-<case>` whose
Production is the approved model A (run 15096b91…). A prefix is single use: if its
directory, models or runs exist, the script stops before writing anything. Everything the
check writes stays inside its own prefix, so an earlier prefix never blocks another one
(prefixes allow no '.' or '_', so `<prefix>.` and `<prefix>-<case>` name one prefix only).

Checked cases (one PyCaret training in total):

isolation     the regular cycle with the same date and parameters finds no run of this check.
lost_xcom     training finished, the task died before returning run_id; repeats reuse the run,
              keep the DagRun of the training intent as origin and record recoveries apart.
tamper        report edited after PSI (intensity changed to another valid value of the
              scenario), a consistent forged snapshot and a changed CSV are refused before
              training and before registration; each check first proves the bytes changed.
foreign_run   runs of models A (Reference) and B (another Current), of another cycle of the
              same prefix (another scenario) and an unfinished run of this cycle are
              refused before any registry write.
crash_create  the process died right after the create request reached the server;
              the repeat settles the registration as the same version.
lost_reply    the create reply was lost (connection error after the server committed);
              the step finishes with exactly one version.
crash_gate    failure between registration and the quality gate; the repeat gates the
              same version once.
repeat        a repeat after success changes nothing (version, stage, history).
unknown       the create request failed without a reply and without a version: the step
              stays blocked on every repeat (OperationUnknown) until an operator attests
              the outcome; then one version is created.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import requests
from mlflow import MlflowClient
from mlflow.entities import ViewType

import src.registry as api
from src.pipeline import steps
from src.registry import lifecycle
from src.data.scenarios import apply_drift
from src.registry.lifecycle import OperationUnknown
from src.training.run import EXPERIMENT

BASELINE = "15096b91260144338bd6229f38e4adc7"  # model A, Production of the stand
MODEL_B = "38f2f8edc2fd4fa0a79fee2ba5417e67"  # model B, trained on Current limit_shift +35%
DAY = "2026-12-17"
CASES = ("crash_create", "lost_reply", "crash_gate", "unknown", "foreign")


def say(case, **values):
    print(json.dumps(dict(case=case, **values), default=str), flush=True)


def versions(client, name, run_id=None):
    query = f"name='{name}'" + (f" and run_id='{run_id}'" if run_id else "")
    return sorted(int(v.version) for v in client.search_model_versions(query))


def snapshot(client, name):
    found = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    return [(v.version, v.current_stage, v.tags.get("gate_decision"), v.tags.get("stage_history"))
            for v in found] + [sorted(client.get_registered_model(name).tags.items())]


def run_prefix(prefix):
    """Start of every MLflow run name of the prefix: `<DAG>__<prefix>.<cycle>__<attempt>`."""
    return f"{steps.DAG_ID}__{prefix}."


def prefix_runs(client, prefix):
    """Runs of this prefix only, deleted ones included. '_' is a LIKE wildcard: the search is
    a superset, the exact prefix is checked here."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    start = run_prefix(prefix)
    runs = client.search_runs([experiment.experiment_id],
                              f"tags.`mlflow.runName` LIKE '{start}%'",
                              run_view_type=ViewType.ALL, max_results=1000)
    return [r for r in runs if r.data.tags.get("mlflow.runName", "").startswith(start)]


def refuse_reuse(client, prefix, root):
    """A prefix is single use: stop before any write if anything of it exists."""
    found = []
    if root.exists():
        found.append(str(root))
    for case in CASES:
        if client.search_registered_models(f"name='{prefix}-{case}'"):
            found.append(f"model {prefix}-{case}")
    found += [f"run {r.info.run_id}" for r in prefix_runs(client, prefix)]
    if found:
        raise SystemExit(f"Prefix {prefix} was used before ({found[:5]}): choose a new --prefix")


def other_cycle(prefix, scenario, raw_sha256):
    """A cycle of the same prefix and date with another scenario: never the checked cycle and
    never a cycle of another prefix (I5-08, round 2)."""
    other, intensity = ("age_shift", 5) if scenario == "none" else ("none", 0)
    return steps.cycle_identity(DAY, other, intensity, raw_sha256=raw_sha256,
                                namespace=prefix)["cycle_id"]


def tampered_intensity(scenario, intensity, current):
    """Another intensity that apply_drift accepts for the scenario (I5-09, round 2)."""
    step = 1 if scenario == "age_shift" else 0.1
    for value in (intensity + step, intensity - step):
        value = round(value, 10)
        if value == intensity:
            continue
        try:
            apply_drift(current, scenario, value, random_state=42)
        except ValueError:
            continue
        return value
    raise SystemExit(f"No other valid intensity for {scenario} {intensity}")


def changed(path, before_sha256, label):
    """The tampering really changed the bytes: otherwise a refusal would prove nothing."""
    body = Path(path).read_bytes()
    after = steps.sha256(body)
    if after == before_sha256:
        raise AssertionError(f"{label}: the file is unchanged, the check would be void")
    return after


def patched_create(behaviour):
    """Replace the single create request of register_model (lifecycle.http_request)."""
    original = lifecycle.http_request

    def fake(*args, **kwargs):
        if behaviour in ("crash", "lost"):
            original(*args, **kwargs)  # the server commits the new version
        if behaviour == "crash":
            raise KeyboardInterrupt("process killed after the create request")
        raise requests.exceptions.ConnectionError("reply lost")

    lifecycle.http_request = fake
    return lambda: setattr(lifecycle, "http_request", original)


def refused(case, call, expected, *, client, models):
    """`call` must raise `expected` and leave every registered model of the check unchanged."""
    before = {name: snapshot(client, name) for name in models}
    try:
        call()
    except expected as exc:
        message = f"{type(exc).__name__}: {str(exc)[:200]}"
    else:
        raise AssertionError(f"{case}: expected {expected}")
    assert {name: snapshot(client, name) for name in models} == before, case
    say(case, ok=True, refused=message, registry_unchanged=True)


def must_not_train(*args, **kwargs):
    raise AssertionError("must not train again")


def fake_run(client, name, params, status):
    """A real MLflow run without a model, for the provenance checks."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    run = client.create_run(experiment.experiment_id, run_name=name)
    for key, value in params.items():
        client.log_param(run.info.run_id, key, value)
    client.set_terminated(run.info.run_id, status=status)
    return run.info.run_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--scenario", default="class_balance")
    parser.add_argument("--intensity", type=float, default=0.7)
    args = parser.parse_args(argv)
    steps.cycle_identity(DAY, "none", 0, raw_sha256="0" * 64, namespace=args.prefix)  # validate
    client = MlflowClient()
    root = Path("data/verify") / args.prefix
    refuse_reuse(client, args.prefix, root)
    names = {case: f"{args.prefix}-{case}" for case in CASES}
    for name in names.values():
        api.initialize_baseline(BASELINE, name=name, client=client)
    models = list(names.values())
    prepared = steps.prepare_data(DAY, args.scenario, args.intensity, root=root,
                                  namespace=args.prefix)
    check = steps.check_drift_step(prepared, dag_run_id=f"verify__{args.prefix}",
                                   name=names["crash_gate"])
    assert check["drift"] is True, check
    say("setup", cycle=check["cycle_id"], report=check["report_path"],
        report_sha256=check["report_sha256"], score_psi=check["score_psi"])

    # lost_xcom: real PyCaret training, then the task dies before returning the run ID.
    origin = f"verify__{args.prefix}__1"

    def dying(*a, **kw):
        from src.training import retrain

        run_id = retrain(*a, **kw)
        say("lost_xcom", trained=run_id, run_name=a[1])
        raise RuntimeError("task died before XCom push")

    try:
        steps.retrain_step(check, dag_run_id=origin, logical_date=DAY, try_number=1,
                           client=client, trainer=dying)
        raise AssertionError("expected the simulated failure")
    except RuntimeError as exc:
        assert "before XCom" in str(exc)
    for recovering in (f"verify__{args.prefix}__2", f"verify__{args.prefix}__3"):
        trained = steps.retrain_step(check, dag_run_id=recovering, logical_date=DAY,
                                     try_number=2, client=client, trainer=must_not_train)
        assert trained["reused"] and trained["trained_by_dag_run"] == origin, trained
    runs = steps._cycle_runs(client, steps.run_name(check["cycle_id"]))
    assert [r.info.status for r in runs] == ["FINISHED"], runs
    run_id = trained["run_id"]
    tags = client.get_run(run_id).data.tags
    reused_by = [entry["dag_run_id"] for entry in json.loads(tags["pipeline.reused_by"])]
    assert tags["airflow.run_id"] == origin and reused_by == [f"verify__{args.prefix}__2",
                                                              f"verify__{args.prefix}__3"]
    say("lost_xcom", ok=True, run_id=run_id, finished_runs=1, airflow_run_id=tags["airflow.run_id"],
        attempt_id=tags["pipeline.attempt_id"], reused_by=reused_by)

    # isolation: the DAG's cycle for the same date and parameters does not see this run.
    regular = steps.cycle_identity(DAY, args.scenario, args.intensity,
                                   raw_sha256=prepared["raw_sha256"])
    seen = [r.info.run_id for r in steps._cycle_runs(client, steps.run_name(regular["cycle_id"]))]
    assert run_id not in seen and regular["cycle_id"] != check["cycle_id"]
    say("isolation", ok=True, verify_cycle=check["cycle_id"], regular_cycle=regular["cycle_id"],
        regular_cycle_runs=seen)

    # tamper: the report and data a DagRun pinned cannot change under it.
    import pandas as pd

    current_clean = pd.read_csv(Path(prepared["prepared_dir"]) / "current.csv")
    tampered = tampered_intensity(args.scenario, args.intensity, current_clean)
    path = Path(check["report_path"])
    original = path.read_bytes()
    assert steps.sha256(original) == check["report_sha256"]
    report = json.loads(original)
    report["intensity"] = tampered
    path.write_bytes(steps._json(report))
    say("tamper", intensity=args.intensity, tampered_intensity=tampered,
        report_sha256_after=changed(path, check["report_sha256"], "tamper_report"))
    try:
        refused("tamper_report_retrain", lambda: steps.retrain_step(
            check, dag_run_id="verify__tamper", logical_date=DAY, client=client,
            trainer=must_not_train), ValueError, client=client, models=models)
        refused("tamper_report_register", lambda: steps.evaluate_and_register(
            check, trained, name=names["crash_create"], client=client), ValueError,
            client=client, models=models)
    finally:
        path.write_bytes(original)
    forged_version = "f" * 32
    forged_root = path.parents[1].parent / forged_version
    shutil.copytree(path.parents[1] / "data" / "processed" / check["data_version"],
                    forged_root / "data" / "processed" / forged_version)
    report = json.loads(original)
    report["intensity"], report["dataset"]["version"] = tampered, forged_version
    forged_path = forged_root / "reports" / path.name
    forged_path.parent.mkdir(parents=True)
    forged_path.write_bytes(steps._json(report))
    forged = dict(check, report_path=forged_path.as_posix(), data_version=forged_version,
                  report_sha256=changed(forged_path, check["report_sha256"], "tamper_forgery"))
    try:
        refused("tamper_consistent_forgery", lambda: steps.retrain_step(
            forged, dag_run_id="verify__tamper", logical_date=DAY, client=client,
            trainer=must_not_train), ValueError, client=client, models=models)
    finally:
        shutil.rmtree(forged_root)
    current = path.parents[1] / "data" / "processed" / check["data_version"] / "current.csv"
    data = current.read_bytes()
    current.write_bytes(data + b"\n")
    changed(current, check["dataset_sha256"]["current"], "tamper_current_csv")
    try:
        refused("tamper_current_csv", lambda: steps.retrain_step(
            check, dag_run_id="verify__tamper", logical_date=DAY, client=client,
            trainer=must_not_train), ValueError, client=client, models=models)
    finally:
        current.write_bytes(data)
    assert steps.validate_check(check) is check

    # foreign_run: only run_id of a correct retrain result is replaced.
    foreign = []
    for label, other in (("model_a_reference", BASELINE), ("model_b_other_current", MODEL_B)):
        try:
            client.get_run(other)
        except Exception as exc:  # not on this stand
            say("foreign_run", label=label, skipped=f"{type(exc).__name__}")
            continue
        foreign.append((label, other))
    intent = steps._new_attempt(check, dag_run_id="verify__unfinished", logical_date=DAY,
                                try_number=1)
    params = {k: v for k, v in client.get_run(run_id).data.params.items()
              if k in ("sample", "sha256", "scenario", "intensity", "split_seed", "date", "version")}
    foreign.append(("unfinished_same_cycle", fake_run(client, intent["run_name"], params, "FAILED")))
    other = other_cycle(args.prefix, args.scenario, prepared["raw_sha256"])
    assert other != check["cycle_id"] and steps.run_name(other).startswith(run_prefix(args.prefix))
    foreign.append(("other_cycle", fake_run(client, f"{steps.run_name(other)}__{'1' * 12}",
                                            params, "FINISHED")))
    for label, other in foreign:
        refused(f"foreign_run:{label}", lambda other=other: steps.evaluate_and_register(
            check, dict(trained, run_id=other), name=names["foreign"], client=client),
            steps.CandidateRunError, client=client, models=models)
    assert versions(client, names["foreign"]) == [1]

    # crash_create: the server created the version, the process died before the reply.
    name = names["crash_create"]
    restore = patched_create("crash")
    try:
        steps.evaluate_and_register(check, trained, name=name, client=client)
        raise AssertionError("expected the simulated crash")
    except KeyboardInterrupt:
        pass
    finally:
        restore()
    pending = client.get_registered_model(name).tags.get(lifecycle.REGISTRATION)
    assert pending and versions(client, name, run_id) == [2]
    result = steps.evaluate_and_register(check, trained, name=name, client=client)
    assert versions(client, name, run_id) == [2] and result["version"] == 2
    assert lifecycle.REGISTRATION not in client.get_registered_model(name).tags
    say("crash_create", ok=True, version=2, stage=result["stage"], gate=result["gate_decision"])

    # lost_reply: reply lost after commit; register_model settles it in the same call.
    name = names["lost_reply"]
    restore = patched_create("lost")
    try:
        result = steps.evaluate_and_register(check, trained, name=name, client=client)
    finally:
        restore()
    assert versions(client, name, run_id) == [2] and result["version"] == 2
    say("lost_reply", ok=True, version=2, stage=result["stage"])

    # crash_gate: registered, then the task failed before the gate finished.
    name = names["crash_gate"]
    original_gate = api.evaluate_candidate
    api.evaluate_candidate = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("killed"))
    try:
        steps.evaluate_and_register(check, trained, name=name, client=client)
        raise AssertionError("expected the simulated failure")
    except RuntimeError:
        pass
    finally:
        api.evaluate_candidate = original_gate
    mv = client.get_model_version(name, "2")
    assert versions(client, name, run_id) == [2] and mv.current_stage == "None"
    result = steps.evaluate_and_register(check, trained, name=name, client=client)
    assert versions(client, name, run_id) == [2] and result["stage"] in ("Staging", "Archived")
    assert result["gate_reused"] is False
    say("crash_gate", ok=True, version=2, stage=result["stage"], gate=result["gate_decision"])

    # repeat: nothing changes after success; the stored decision is reported as such.
    before = snapshot(client, name)
    again = steps.evaluate_and_register(check, trained, name=name, client=client)
    assert snapshot(client, name) == before and again["version"] == 2 and again["gate_reused"]
    say("repeat", ok=True, unchanged=True, gate_reused=again["gate_reused"],
        compared_production_version=again["compared_production_version"],
        production_version=again["production_version"])

    # unknown: no reply and no version. Every repeat stays blocked until attested.
    name = names["unknown"]
    restore = patched_create("none")
    try:
        for attempt in (1, 2):
            try:
                steps.evaluate_and_register(check, trained, name=name, client=client)
                raise AssertionError("expected OperationUnknown")
            except OperationUnknown as exc:
                say("unknown", attempt=attempt, blocked=str(exc)[:160])
            restore()  # the server is reachable again from the second attempt on
    finally:
        restore()
    assert versions(client, name, run_id) == []
    record = json.loads(client.get_registered_model(name).tags[lifecycle.REGISTRATION])
    api.resolve_unknown(record["id"], applied=False, evidence="verify_pipeline: request "
                        "replaced before sending, no version of the run", name=name,
                        client=client)
    result = steps.evaluate_and_register(check, trained, name=name, client=client)
    assert versions(client, name, run_id) == [2]
    say("unknown", ok=True, resolved=record["id"], version=2, stage=result["stage"])
    say("done", ok=True, run_id=run_id, cycle=check["cycle_id"], models=models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
