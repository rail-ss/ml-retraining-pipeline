"""Exercise Production recovery on fresh names in an isolated MLflow test copy."""

import argparse
import json
import os
import re
import subprocess
import sys
from unittest.mock import patch

import verify_registry as v
from verify_registry_recovery import check, interrupt, records, unsent, verify_history

import src.registry as api
from src.registry import lifecycle as l


def expect(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error as exc:
        assert type(exc) is error, type(exc)
        return
    raise AssertionError(f"Expected {error.__name__}")


def cli(name, *args, error=None):
    cmd = [sys.executable, "-B", "-m", "src.registry", "--name", name, *args]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if error:
        assert p.returncode == 1 and error.__name__ in p.stderr.splitlines()[-1]
    else:
        assert p.returncode == 0
        return json.loads(p.stdout)


def crash(name):
    """Only invoked by the parent against its own test model."""
    c = v.client()
    move = c.transition_model_version_stage

    def stop_after_write(*args, **kwargs):
        move(*args, **kwargs)
        os._exit(73)

    with patch.object(c, "transition_model_version_stage", stop_after_write):
        api.rollback(name=name, client=c, operation_id="crash", reason="incident")


def prepare(args):
    c = v.client()
    names = {key: args.prefix + "-" + key for key in
             ("promo0", "promo1", "roll0", "roll1", "unknown", "later", "e1", "e2", "crash")}
    for name in names.values():
        if c.search_model_versions(f"name='{name}'"):
            raise ValueError("Use a new prefix")

    def build(name, levels):
        assert api.initialize_baseline(args.baseline, name=name) == 1
        for i, rid in enumerate((args.b, args.repeat), 2):
            assert api.register_model(rid, name=name) == i
            assert api.evaluate_candidate(i, args.report, name=name)["stage"] == "Staging"
            if i > levels:
                return
            api.promote_to_production(i, name=name, reason=f"AB{i}")
            if i == levels:
                return

    def manual(name, version, stage="Staging"):
        c.transition_model_version_stage(name, str(version), stage, archive_existing_versions=True)

    for mode in ("promo", "roll"):
        for after in (False, True):
            name = names[mode + str(int(after))]
            promote = mode == "promo"
            build(name, 1 if promote else 3)
            extra = api.register_model(args.weak, name=name)
            fn = api.promote_to_production if promote else api.rollback
            kw = dict(version=2, reason="AB") if promote else dict(operation_id="rk1", reason="incident")
            # after=False: provably unsent (no attempt mark). A failed transition request
            # is unknown instead, see test_registry_uncertainty.py.
            with (interrupt(c, "transition_model_version_stage", after=True) if after
                  else unsent(c)):
                fn(client=c, name=name, **kw)
            manual(name, extra)
            if not after:
                expect(api.OperationDiscarded, fn, name=name, **kw)
                check(name, 1 if promote else 3, extra)
                assert l.history(c.get_model_version(name, "2"))[-1]["op"] not in ("rollback", "promote")
                if not promote:
                    cli(name, "rollback", "--reason", "incident", "--operation-id", "rk1",
                        error=api.OperationDiscarded)
                continue
            # Executed with a lost reply looks exactly like a manual move: unknown.
            expect(api.OperationUnknown, fn, name=name, **kw)  # records the open question
            saved = records(c, name)
            expect(api.OperationUnknown, fn, name=name, **kw)
            assert records(c, name) == saved
            if promote:
                op = json.loads(c.get_registered_model(name).tags[l.PENDING])["id"]
                with interrupt(c, "set_model_version_tag", key="promotion_basis", after=True):
                    api.resolve_unknown(op, applied=True, evidence="test: server call returned",
                                        name=name, client=c)
                for method, key in [("set_model_version_tag", "stage_history"),
                                    ("set_registered_model_alias", "champion")]:
                    with interrupt(c, method, key=key, after=True):
                        fn(name=name, client=c, **kw)
            else:
                expect(api.OperationConflict, fn, name=name, reason="other", operation_id="rk1")
                assert v.state(name)["pending_operation"] == "rollback"
                continue  # resolved after server restart
            result = fn(name=name, client=c, **kw)
            assert result["resumed"] and result["context_changed"] and result["version"] == 2
            assert not fn(name=name, **kw)["changed"]
            check_metadata(c, name, "promote", "AB")
            check(name, 2, 3)

    for key in ("unknown", "later"):
        name = names[key]
        build(name, 3)
        method = "transition_model_version_stage" if key == "unknown" else "set_model_version_tag"
        with interrupt(c, method, key=None if key == "unknown" else "production_transition", after=True):
            api.rollback(name=name, client=c, operation_id="rk1", reason="incident")
        manual(name, 1, "Production")
        c.set_registered_model_alias(name, "champion", "1")
        prior = records_of_version(c, name, "1")
        error = api.OperationUnknown if key == "unknown" else api.OperationSuperseded
        for _ in range(2):
            expect(error, api.rollback, name=name, operation_id="rk1", reason="incident")
        if key == "unknown":
            expect(error, api.recover, name)
            assert v.state(name)["pending_operation"] == "rollback"
            assert l.history(c.get_model_version(name, "2"))[-1]["op"] == "replaced_in_production"
        else:
            check_metadata(c, name, "rollback", "rollback: incident")
            check(name, 1)
        assert prior == records_of_version(c, name, "1")
        print("CHECK", name, error.__name__, v.state(name))

    name = names["e1"]
    build(name, 2)
    with interrupt(c, "delete_registered_model_tag", after=True):
        api.rollback(name=name, client=c, reason="r")
    api.register_model(args.repeat, name=name)
    api.evaluate_candidate(3, args.report, name=name)
    api.promote_to_production(3, name=name, reason="AB2")
    for _ in range(2):
        expect(api.OperationSuperseded, api.rollback, name=name)
    receipt = json.loads(c.get_registered_model(name).tags[l.UNCONFIRMED])
    cli(name, "ack-rollback", receipt["id"])
    check(name, 3)
    assert api.rollback(name=name, reason="new incident")["version"] == 1
    check(name, 1)

    name = names["e2"]
    build(name, 2)
    api.register_model(args.weak, name=name)
    assert api.rollback(name=name, operation_id="k", reason="r")["version"] == 1
    expect(api.OperationConflict, api.rollback, name=name, operation_id="k", reason="other")
    manual(name, 3)
    saved = records(c, name)
    expect(api.RegistryStateError, api.rollback, name=name, operation_id="k", reason="r")
    expect(api.RegistryStateError, api.recover, name)
    assert records(c, name) == saved
    c.set_registered_model_alias(name, "challenger", "3")
    assert api.rollback(name=name, operation_id="k", reason="r")["resumed"]
    check(name, 1, 3)

    name = names["crash"]
    build(name, 3)
    p = subprocess.run([sys.executable, "-B", __file__, "crash", "--prefix", args.prefix],
                       capture_output=True, timeout=90)
    assert p.returncode == 73 and v.state(name)["pending_operation"] == "rollback"
    print("CHECK restart", snapshot(c, args.prefix), flush=True)


def check_metadata(c, name, op, basis):
    mv = c.get_model_version(name, "2")
    assert mv.tags["promotion_basis"] == basis and basis in mv.description
    assert mv.tags["promoted_at"] and l.history(mv)[-1]["op"] == op
    assert sum(e["op"] == op and e["to"] == "Production" for e in l.history(mv)) == 1


def records_of_version(c, name, version):
    mv = c.get_model_version(name, version)
    return mv.tags, mv.description, mv.current_stage


def snapshot(c, prefix):
    import hashlib

    digest = "".join(records(c, prefix + "-" + key) for key in ("roll1", "crash", "unknown"))
    return hashlib.sha256(digest.encode()).hexdigest()


def resume(args):
    c = v.client()
    assert snapshot(c, args.prefix) == args.expected
    name = args.prefix + "-unknown"
    expect(api.OperationUnknown, api.recover, name)
    op = json.loads(c.get_registered_model(name).tags[l.PENDING])["id"]
    # Independent evidence here is the test's successful server call before the injected error.
    resolved = api.resolve_unknown(op, applied=True, evidence="test: after server write", name=name)
    assert resolved["status"] == "applied_superseded"
    expect(api.OperationSuperseded, api.rollback, name=name, operation_id="rk1", reason="incident")
    check_metadata(c, name, "rollback", "rollback: incident")
    check(name, 1)
    for key, op in (("roll1", "rk1"), ("crash", "crash")):
        name = args.prefix + "-" + key
        # Lost reply and process crash after the server call: unknown across restarts.
        expect(api.OperationUnknown, api.rollback, name=name, operation_id=op, reason="incident")
        cli(name, "rollback", "--reason", "incident", "--operation-id", op,
            error=api.OperationUnknown)
        pending = json.loads(c.get_registered_model(name).tags[l.PENDING])["id"]
        cli(name, "resolve", pending, "--applied", "yes", "--evidence", "test: server call returned")
        for _ in range(3):
            result = api.rollback(name=name, operation_id=op, reason="incident")
            assert result["resumed"] and result["version"] == 2
            assert bool(result.get("context_changed")) == (key == "roll1")
        check_metadata(c, name, "rollback", "rollback: incident")
        check(name, 2, 4 if key == "roll1" else None)
        assert cli(name, "rollback", "--reason", "incident", "--operation-id", op) == result
        print("CHECK", key, result, json.loads(c.get_registered_model(name).tags["rollback." + op])["status"])
        if key == "crash":
            verify_history(c, name)
        expect(api.OperationConflict, api.rollback, name=name, operation_id=op, reason="other")
        assert api.rollback(name=name, operation_id="rk2", reason="deliberate")["version"] == 1
        expect(api.OperationSuperseded, api.rollback, name=name, operation_id=op, reason="incident")
        check(name, 1, 4 if key == "roll1" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "resume", "crash"])
    parser.add_argument("--prefix", required=True)
    for option in ("baseline", "b", "repeat", "weak", "report", "expected"):
        parser.add_argument("--" + option)
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch("it4-[a-z0-9-]{1,36}", args.prefix):
        parser.error("Use a fresh it4- prefix and enable assertions")
    if args.phase == "crash":
        crash(args.prefix + "-crash")
    elif args.phase == "prepare":
        prepare(args)
    else:
        resume(args)
