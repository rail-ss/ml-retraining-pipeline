"""Destructive fault injection for fresh test names on an isolated MLflow copy only."""

import argparse
import hashlib
import json
import re
from contextlib import contextmanager
from unittest.mock import patch

import verify_registry as v
from mlflow.exceptions import MlflowException

from src.registry import evaluation, lifecycle as l


@contextmanager
def interrupt(client, method, *, after=False, key=None, match=None):
    """Raise once immediately before or after a real server request.

    `match` narrows the request further by its arguments.
    """
    real = getattr(client, method)
    hit = False

    def request(*args, **kwargs):
        nonlocal hit
        if hit or (key is not None and key not in args) or (match and not match(args)):
            return real(*args, **kwargs)
        hit = True
        if after:
            real(*args, **kwargs)
        raise MlflowException("injected registry failure")

    with patch.object(client, method, request):
        try:
            yield
        except l.RegistryError as exc:
            assert hit and "injected registry failure" in str(exc)
        else:
            raise AssertionError(f"Expected interruption at {method}")



def _attempt_mark(args):
    return args[1] == l.PENDING and json.loads(args[2]).get("attempt") is not None


def unsent(client, *, after=False):
    """Fail at the attempt mark written right before the transition request.

    after=False: the mark is not stored, so the request was provably never sent.
    after=True: the mark is stored, the reply lost; nothing was sent, but this is
    indistinguishable from a lost transition reply.
    """
    return interrupt(client, "set_registered_model_tag", after=after, match=_attempt_mark)

def check(name, production, staging=None):
    state = l.registry_state(name)
    assert state["pending_operation"] is None
    assert state["stages"]["Production"] == [production]
    assert state["stages"]["Staging"] == ([] if staging is None else [staging])
    aliases = {"champion": production}
    if staging:
        aliases["challenger"] = staging
    assert state["aliases"] == aliases, state
    print("CHECK", name, state["stages"], aliases, flush=True)


def expect_discarded(fn, **kwargs):
    try:
        fn(**kwargs)
    except l.OperationDiscarded:
        return
    raise AssertionError("Discarded operation reported as successful")


def records(c, name):
    model = c.get_registered_model(name)
    versions = sorted(c.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version))
    data = [(m.version, m.current_stage, m.tags, m.description, m.run_id) for m in versions]
    return hashlib.sha256(json.dumps([model.tags, model.aliases, data],
                                     sort_keys=True).encode()).hexdigest()


def checkpoint(c, names):
    digest = hashlib.sha256("".join(records(c, n) for n in names.values()).encode()).hexdigest()
    print("CHECK restart", digest, flush=True)
    return digest


def run(args):
    if not __debug__ or not re.fullmatch(r"it4-[a-z0-9-]{1,36}", args.prefix):
        raise ValueError("Use a fresh it4- prefix and enable assertions")
    c = v.client()
    a, repeat, b = args.baseline, args.repeat, args.b
    report = args.report
    names = {k: args.prefix + "-" + k for k in
             ("gate", "promote", "rollback", "chain", "lost", "pending", "better")}
    if args.phase == "resume":
        assert checkpoint(c, names) == args.expected, "Registry changed across restart"
        for key in ("lost", "pending"):
            name = names[key]
            result = l.rollback(name=name, operation_id="restart")
            assert result == dict(version=2, previous_production=3, resumed=True)
            assert l.recover(name)["recovered"] is None
            check(name, 2)
            verify_history(c, name)
            assert l.rollback(name=name, operation_id="next")["version"] == 1
            check(name, 1)
            verify_history(c, name)
        load_pair(c, names["better"], report, 2, 3)
        return
    for name in names.values():
        if c.search_model_versions(f"name='{name}'"):
            raise ValueError("Test name in use")
    weak, other = args.weak or [v.weak_model(report, a, i) for i in (31, 32)]

    def prepare(name, third=b):
        assert l.initialize_baseline(a, name=name) == 1
        assert l.register_model(repeat, name=name) == 2
        assert l.evaluate_candidate(2, report, name=name)["stage"] == l.STAGING
        assert l.register_model(third, name=name) == 3

    def external(name, version, stage, alias):
        c.transition_model_version_stage(name, str(version), stage, archive_existing_versions=True)
        c.set_registered_model_alias(name, alias, str(version))

    for key in ("gate", "better"):
        name = names[key]
        l.initialize_baseline(a, name=name)
        l.register_model(weak, name=name)
        external(name, 2, l.PRODUCTION, l.CHAMPION)
        l.register_model(other if key == "gate" else repeat, name=name)
        if key == "better":
            result = l.evaluate_candidate(3, report, name=name)
            assert float(result["delta_f1"]) > 0 and float(result["delta_roc_auc"]) > 0
            print("CHECK better", result["delta_f1"], result["delta_roc_auc"])
            check(name, 2, 3)
            load_pair(c, name, report, 2, 3)
            continue
        with interrupt(c, "set_model_version_tag", key="candidate_f1"):
            l.evaluate_candidate(3, report, name=name, client=c)
        assert v.state(name)["stages"]["Staging"] == [3]
        external(name, 1, l.PRODUCTION, l.CHAMPION)
        with patch.object(c, "set_registered_model_alias",
                          wraps=c.set_registered_model_alias) as aliases:
            assert l.recover(name, client=c)["discarded"]
            assert l.recover(name, client=c)["recovered"] is None
            assert not any(call.args[1:] == ("champion", "2") for call in aliases.call_args_list)
        check(name, 1)
        assert v.state(name)["stages"]["None"] == [3]
        result = l.evaluate_candidate(3, report, name=name)
        assert result["gate_decision"] == "rejected" and result["stage"] == l.ARCHIVED
        assert result["compared_production_version"] == "1"
        print("CHECK re-evaluated", result["production_f1"], result["candidate_f1"])
        load_pair(c, name, report, 1)
        check(name, 1)

    name = names["promote"]
    prepare(name)
    # Provably unsent (no attempt mark), then the context changes: discarded.
    with unsent(c):
        l.promote_to_production(2, name=name, client=c)
    external(name, 3, l.STAGING, l.CHALLENGER)
    expect_discarded(l.promote_to_production, version=2, name=name)
    check(name, 1, 3)

    name = names["rollback"]
    prepare(name)
    l.promote_to_production(2, name=name)
    with unsent(c):
        l.rollback(name=name, client=c)
    external(name, 3, l.STAGING, l.CHALLENGER)
    expect_discarded(l.rollback, name=name)
    check(name, 2, 3)

    for key in ("chain", "lost", "pending"):
        name = names[key]
        prepare(name)
        l.promote_to_production(2, name=name)
        assert l.evaluate_candidate(3, report, name=name)["stage"] == l.STAGING
        if key == "chain":
            with interrupt(c, "delete_registered_model_tag"):
                l.promote_to_production(3, name=name, client=c)
            obsolete = c.get_registered_model(name).tags[l.PENDING]
            assert l.promote_to_production(3, name=name)["resumed"]
        else:
            l.promote_to_production(3, name=name)
        check(name, 3)
        if key != "chain":
            method = "delete_registered_model_tag" if key == "lost" else "set_registered_model_alias"
            with interrupt(c, method, after=True):
                l.rollback(name=name, operation_id="restart", client=c)
            assert (v.state(name)["pending_operation"] is None) == (key == "lost")
            continue
        with patch.object(c, "transition_model_version_stage",
                          wraps=c.transition_model_version_stage) as moves:
            # First provably before the request, then a lost reply of the real request.
            for after in (False, True):
                with (interrupt(c, "transition_model_version_stage", after=True) if after
                      else unsent(c)):
                    l.rollback(name=name, client=c)
                print("CHECK interruption transition", after, v.state(name)["stages"]["Production"])
            # The lost reply is unknown: nothing is sent until the test, which witnessed
            # the server call, attests it. The attested completion is interrupted again.
            for _ in range(2):
                try:
                    l.rollback(name=name, client=c)
                except l.OperationUnknown:
                    continue
                raise AssertionError("Lost reply must stay unknown")
            assert moves.call_count == 1
            op = json.loads(c.get_registered_model(name).tags[l.PENDING])["id"]
            with interrupt(c, "set_registered_model_alias", after=True, key="champion"):
                l.resolve_unknown(op, applied=True, evidence="test: server call returned",
                                  name=name, client=c)
            for method, after, tag in [("set_registered_model_tag", False, l.UNCONFIRMED),
                                       ("delete_registered_model_tag", True, l.PENDING)]:
                with interrupt(c, method, after=after, key=tag):
                    l.rollback(name=name, client=c)
                print("CHECK interruption", method, after, v.state(name)["stages"]["Production"])
            assert l.rollback(name=name, client=c)["resumed"]
            assert moves.call_count == 1  # only the request whose reply was lost
        check(name, 2)
        verify_history(c, name)
        # A late copy of the old promotion must not undo the later rollback.
        c.set_registered_model_tag(name, l.PENDING, obsolete)
        replay = l.recover(name)
        assert replay["status"] == "applied_superseded" and not replay["discarded"]
        assert replay["actual"]["production"] == 2
        check(name, 2)
        verify_history(c, name)
        assert l.recover(name)["recovered"] is None
        assert l.rollback(name=name, operation_id="deliberate")["version"] == 1
        assert l.rollback(name=name, operation_id="deliberate")["resumed"]
        check(name, 1)
        verify_history(c, name)
    checkpoint(c, names)


def verify_history(c, name):
    events = []
    for mv in c.search_model_versions(f"name='{name}'"):
        history = l.history(mv)
        assert history[-1]["to"] == mv.current_stage
        events.extend(history)
    seq = int(c.get_registered_model(name).tags["transition_seq"])
    assert sorted(e["seq"] for e in events) == list(range(1, seq + 1))
    rollbacks = [e for e in events if e["op"] == "rollback" and e["to"] == l.PRODUCTION]
    assert len(rollbacks) == (1 if v.state(name)["stages"]["Production"] == [2] else 2)


def load_pair(c, name, report, production, staging=None):
    a = c.get_run(c.get_model_version(name, str(production)).run_id)
    b = c.get_run(c.get_model_version(name, str(staging or production)).run_id)
    sample, error, _ = evaluation.comparison_sample(b, a, report)
    assert not error
    refs = [("/Production", "@champion", a)]
    if staging:
        refs.append(("/Staging", "@challenger", b))
    for stage, alias, model_run in refs:
        base = f"models:/{name}"
        cutoff = evaluation.threshold(model_run.data.params)
        scores = [evaluation.score(evaluation.load_pyfunc(base + ref), sample, cutoff)
                  for ref in (stage, alias)]
        assert scores[0] == scores[1]
        assert v.check_uri(base + stage, sample)["sha256"] == v.check_uri(base + alias, sample)["sha256"]
        print("CHECK URI", name, stage, len(sample.frame), scores[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "resume"])
    for arg in ("prefix", "baseline", "repeat", "b", "report"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--weak", nargs=2, help="Two trusted age-only control runs")
    parser.add_argument("--expected", help="Digest printed by prepare, required for resume")
    run(parser.parse_args())
