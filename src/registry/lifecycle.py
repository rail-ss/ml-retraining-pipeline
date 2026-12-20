"""MLflow Model Registry lifecycle of credit-default-model.

MLflow 2.x stages are the source of truth and aliases mirror them: `champion` is the
Production version, `challenger` the Staging version.

Every stage change is journaled. Before the transition, the complete operation (events,
tags, expected stages and aliases, the state it was planned against and the server
timestamps `last_updated_timestamp` of the versions to move) is stored in the registered
model tag `pending_operation`. Right before the request the record is marked `attempt`,
after a successful reply `applied`. Follow-up writes are then applied idempotently, the end
state is verified, and the record is deleted last. Receipts of keyed promotions and
rollbacks survive deletion of the record, so a retry returns the stored result.

Current stages never prove what happened to an interrupted request: an operator may have
made the same move, or undone it. Timestamps do not prove it either: MLflow writes the
current millisecond, two writes may get the same value. Recovery therefore relies on the
journal only. `applied` (or metadata written after it) confirms execution. A record that
was never marked `attempt` proves that the request was never sent. An attempt without a
confirmation is unknown: nothing is moved or written, the plan stays, and only
`resolve_unknown` with independent evidence closes it. Timestamps are diagnostics and may
only block an automatic step (a changed value means someone touched the version).

Registration is not a stage change and has its own record `pending_registration` (run,
source, attempt time), stored before the create request. MlflowClient repeats every HTTP
request on 5xx and read errors, which for a committed create makes a second version, so
the create request is sent exactly once without transport retries. A request without a
seen reply is settled from the registry by run and source; if no version is found it stays
unknown until `resolve_unknown`.

Operations assume one sequential writer: there is no locking between concurrent callers.
"""

import functools
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion, ModelVersionTag
from mlflow.exceptions import MlflowException
from mlflow.protos.model_registry_pb2 import CreateModelVersion
from mlflow.store.model_registry.rest_store import RestStore
from mlflow.utils.proto_json_utils import message_to_json, parse_dict
from mlflow.utils.rest_utils import http_request, verify_rest_response

from src.registry import evaluation
from src.registry.evaluation import EvaluationUnavailable  # noqa: F401  (re-exported)
from src.registry.gate import CONFIG, METRICS, decide, load_config, valid_metric

log = logging.getLogger(__name__)

MODEL_NAME = "credit-default-model"
BASELINE = Path(__file__).with_name("baseline.json")
CHAMPION, CHALLENGER = "champion", "challenger"
PRODUCTION, STAGING, ARCHIVED, NONE = "Production", "Staging", "Archived", "None"
PASSED, REJECTED = "passed", "rejected"
NOT_EVALUATED, NOT_APPLICABLE = "not_evaluated", "not_applicable"
PENDING = "pending_operation"
REVIEW = "operation_review"
UNCONFIRMED = "rollback_unconfirmed"
REGISTRATION = "pending_registration"
CREATE_ENDPOINT = "/api/2.0/mlflow/model-versions/create"
COMPARISON = (
    "candidate_f1", "candidate_roc_auc", "production_f1", "production_roc_auc",
    "delta_f1", "delta_roc_auc", "f1_tolerance", "roc_auc_tolerance",
    "compared_production_version", "compared_production_run_id",
    "eval_sample", "eval_report", "eval_data_version", "eval_data_date",
    "eval_drift_scenario", "eval_drift_intensity", "eval_sha256", "eval_rows", "eval_defaults",
    "eval_holdout_rows", "eval_holdout_sha256", "eval_excluded_profiles",
    "eval_overlap_candidate_training", "eval_overlap_production_training",
)
_RUN_ID = re.compile("[0-9a-f]{32}")
_TAG_LIMIT = 5000  # MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH in MLflow 2.17


class RegistryError(RuntimeError):
    """A registry operation could not be completed."""


class InvalidTransition(RegistryError):
    """The requested stage change is not allowed for this version."""


class NoRollbackTarget(RegistryError):
    """No archived former Production version is eligible for a rollback."""


class RegistryStateError(RegistryError):
    """Stages, aliases or history differ from the expected state."""


class OperationDiscarded(RegistryStateError):
    """The request was proven or attested not executed; its plan was cancelled."""


class OperationSuperseded(RegistryStateError):
    """A confirmed Production transition is no longer the current one."""


class OperationUnknown(RegistryStateError):
    """The request may have been executed. Nothing is changed until resolve_unknown."""


class OperationConflict(RegistryStateError):
    """The supplied parameters do not identify the original request."""


def _mlflow_errors(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except evaluation.TRANSIENT as exc:
            raise RegistryError(f"{func.__name__}: MLflow request failed: {exc}") from exc
    return wrapper


def _client(client):
    if client is not None:
        return client
    uri = os.getenv("MLFLOW_TRACKING_URI", "")
    if not uri.startswith(("http://", "https://")):
        raise RegistryError("MLFLOW_TRACKING_URI must point to the MLflow tracking server")
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _text(value) -> str:
    return "unknown" if value is None else str(value)


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _versions(client, name: str) -> list:
    return list(client.search_model_versions(f"name='{name}'"))


def _single(versions: list, stage: str):
    found = [v for v in versions if v.current_stage == stage]
    if len(found) > 1:
        raise RegistryStateError(f"{len(found)} versions in {stage}: "
                                 f"{sorted(int(v.version) for v in found)}")
    return found[0] if found else None


def _number(version) -> int | None:
    return None if version is None else int(version.version)


def _model_tags(client, name: str) -> dict | None:
    try:
        return client.get_registered_model(name).tags
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def _ensure_model(client, name: str) -> None:
    if _model_tags(client, name) is None:
        client.create_registered_model(name, description=(
            "Credit default classifier. Stages: Production = champion, Staging = challenger. "
            "Lifecycle is managed by src.registry."))


def _set_tags(client, name: str, version: int, tags: dict) -> None:
    for key, value in tags.items():
        client.set_model_version_tag(name, str(version), key, _text(value))


def history(mv) -> list:
    return json.loads(mv.tags.get("stage_history", "[]"))


def _record(client, name: str, version: int, source, target: str, op: str, reason: str) -> None:
    """Append a registration or reconciliation event."""
    seq = int(client.get_registered_model(name).tags.get("transition_seq", "0")) + 1
    client.set_registered_model_tag(name, "transition_seq", str(seq))
    events = history(client.get_model_version(name, str(version)))
    events.append({"seq": seq, "at": _now(), "op": op, "from": source, "to": target,
                   "reason": reason[:160]})
    client.set_model_version_tag(name, str(version), "stage_history", _dump(events))


def _describe(client, name: str, version: int) -> None:
    """Human-readable summary of tags and history, shown on the version page in MLflow."""
    mv = client.get_model_version(name, str(version))
    t = mv.tags.get
    lines = [
        f"Run {mv.run_id}, stage {mv.current_stage}, role {t('role')}.",
        f"Production basis: {t('promotion_basis', NOT_APPLICABLE)}.",
        f"Quality gate: {t('gate_decision')}. {t('gate_reason')}",
        f"F1 candidate {t('candidate_f1')} vs Production {t('production_f1')}, "
        f"delta {t('delta_f1')}, tolerance {t('f1_tolerance')}.",
        f"ROC-AUC candidate {t('candidate_roc_auc')} vs Production {t('production_roc_auc')}, "
        f"delta {t('delta_roc_auc')}, tolerance {t('roc_auc_tolerance')}.",
        f"Compared with Production version {t('compared_production_version')} "
        f"(run {t('compared_production_run_id')}).",
        f"Evaluation: {t('eval_sample')}, {t('eval_rows')} rows, {t('eval_defaults')} defaults "
        f"({t('eval_excluded_profiles')} rows with training profiles excluded), data version "
        f"{t('eval_data_version')}, date {t('eval_data_date')}, drift "
        f"{t('eval_drift_scenario')} {t('eval_drift_intensity')}, sha256 {t('eval_sha256')}.",
        "History: " + "; ".join(f"#{e['seq']} {e['from']} -> {e['to']} ({e['op']}, {e['at']})"
                                for e in history(mv)),
    ]
    client.update_model_version(name, str(version), description="\n".join(lines))


def _sync_aliases(client, name: str, production: int | None, staging: int | None) -> None:
    current = client.get_registered_model(name).aliases
    for alias, version in ((CHAMPION, production), (CHALLENGER, staging)):
        if version is None:
            if alias in current:
                client.delete_registered_model_alias(name, alias)
        elif str(current.get(alias)) != str(version):
            client.set_registered_model_alias(name, alias, str(version))


def _state(client, name: str) -> dict:
    versions = _versions(client, name)
    stages = {stage: sorted(int(v.version) for v in versions if v.current_stage == stage)
              for stage in (PRODUCTION, STAGING, ARCHIVED, NONE)}
    aliases, pending = {}, None
    if versions:
        model = client.get_registered_model(name)
        aliases = {k: int(v) for k, v in model.aliases.items()}
        pending = model.tags.get(PENDING)
    return {"name": name, "stages": stages, "aliases": aliases,
            "pending_operation": None if pending is None else json.loads(pending)["op"]}


def _verify(client, name: str, production: int | None, staging: int | None,
            touched=()) -> dict:
    """Stages and aliases as expected; the history of each touched version ends in its stage."""
    state = _state(client, name)
    problems = []
    for stage, alias, want in ((PRODUCTION, CHAMPION, production), (STAGING, CHALLENGER, staging)):
        expected = [] if want is None else [want]
        if state["stages"][stage] != expected:
            problems.append(f"{stage} holds {state['stages'][stage]}, expected {expected}")
        if state["aliases"].get(alias) != want:
            problems.append(f"alias {alias} -> {state['aliases'].get(alias)}, expected {want}. "
                            "Inspect actual stages and reconcile aliases before retrying")
    for number in touched:
        mv = client.get_model_version(name, str(number))
        events = history(mv)
        if events and max(events, key=lambda e: e["seq"])["to"] != mv.current_stage:
            problems.append(f"history of version {mv.version} ends outside {mv.current_stage}")
    if problems:
        raise RegistryStateError("; ".join(problems))
    return state


def _context(versions: list) -> dict:
    """Production and Staging an operation is planned against."""
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    return dict(production=_number(production), staging=_number(staging),
                production_run=production.run_id if production else None)


def _plan(client, name: str, *, op: str, expected: dict, transition: dict, after: dict, events: list,
          tags: dict, result=None, operation_id=None) -> dict:
    """Store the complete operation before anything changes. Size limits are checked here."""
    versions = {int(v.version): v for v in _versions(client, name)}
    before = _context(list(versions.values()))
    if before != expected or any(versions[e["version"]].current_stage != e["from"]
                                 for e in events):
        raise RegistryStateError("Stages changed while preparing the operation. Retry")
    base = int(client.get_registered_model(name).tags.get("transition_seq", "0"))
    stamped = [dict(event, seq=base + i + 1, at=_now(), reason=event["reason"][:160])
               for i, event in enumerate(events)]
    for number in {e["version"] for e in stamped}:
        future = history(versions[number]) + [e for e in stamped if e["version"] == number]
        if len(_dump(future)) > _TAG_LIMIT:
            raise RegistryError(f"Stage history of version {number} would exceed the tag limit")
    # One MLflow transaction moves the target and archives the version holding its stage.
    moved = {transition["version"]}
    holder = {PRODUCTION: before["production"], STAGING: before["staging"]}.get(
        transition["stage"])
    if transition["archive"] and holder is not None:
        moved.add(holder)
    # attempt=None: journal protocol with an attempt mark, older plans have no such key.
    intent = dict(id=uuid4().hex, op=op, created_at=_now(), before=before, attempt=None,
                  untouched={str(i): _stamp(versions[i]) for i in moved},
                  runs={str(i): versions[i].run_id for i in
                        {before["production"], before["staging"], transition["version"]}
                        if i is not None},
                  transition=transition, after=after, events=stamped,
                  tags={str(k): {key: _text(v) for key, v in values.items()}
                        for k, values in tags.items()}, result=result)
    if operation_id is not None:
        intent["operation_id"] = operation_id
    if len(_dump(intent)) > _TAG_LIMIT:
        raise RegistryError(f"Record of operation {op} exceeds the MLflow tag limit")
    _journal(client, name, intent)
    return intent


def _journal(client, name, intent):
    """Store the plan and read it back: a later step may rely on it being durable."""
    client.set_registered_model_tag(name, PENDING, _dump(intent))
    if client.get_registered_model(name).tags.get(PENDING) != _dump(intent):
        raise RegistryStateError("Operation was not journaled. Check Registry before retrying")


def _event_data(event):
    return {k: event[k] for k in ("seq", "at", "op", "from", "to", "reason")}


def _phase(client, name, intent):
    """Only our own prefix of writes may be replayed, even if stage names match again."""
    versions = {int(v.version): v for v in _versions(client, name)}
    now = _context(list(versions.values()))
    events = intent["events"]
    first, last = events[0]["seq"], events[-1]["seq"]
    seq = int(client.get_registered_model(name).tags.get("transition_seq", 0))
    if seq > last or seq < first - 1:
        return "superseded"
    for number, run_id in intent.get("runs", {}).items():
        if versions[int(number)].run_id != run_id:
            return "superseded"
    planned = {e["seq"]: e for e in events}
    written = set()
    for number, mv in versions.items():
        for entry in history(mv):
            if entry["seq"] < first:
                continue
            event = planned.get(entry["seq"])
            if not event or event["version"] != number or _event_data(event) != entry:
                return "superseded"
            written.add(entry["seq"])
    if seq >= first and (seq != last or written != planned.keys()):
        return "superseded"
    if (not written and seq < first and now == intent["before"]
            and all(versions[e["version"]].current_stage == e["from"] for e in events)):
        return "before"
    if (intent["op"] == "gate" and now["production_run"] != intent["before"]["production_run"]):
        return "conflict"
    if all(versions[e["version"]].current_stage == e["to"] for e in events):
        if all(now[k] == v for k, v in intent["after"].items()):
            return "after"
        # Both sides of the Production move match. A different Staging does
        # not invalidate an already executed promotion or rollback.
        if intent["op"] in ("promote", "rollback"):
            return "changed_staging"
    return "conflict"


def _append_events(client, name, events):
    for number in sorted({e["version"] for e in events}):
        existing = history(client.get_model_version(name, str(number)))
        known = {e["seq"] for e in existing}
        missing = [_event_data(e) for e in events
                   if e["version"] == number and e["seq"] not in known]
        if missing:
            client.set_model_version_tag(name, str(number), "stage_history",
                                         _dump(existing + missing))
    top = events[-1]["seq"]
    if top > int(client.get_registered_model(name).tags.get("transition_seq", "0")):
        client.set_registered_model_tag(name, "transition_seq", str(top))


def _sync_actual(client, name, expected=None, touched=()):
    now = _context(_versions(client, name))
    if expected and any(now[k] != value for k, value in expected.items()):
        raise RegistryStateError("Stages changed during execution. Recover before retrying")
    pair = now["production"], now["staging"]
    _sync_aliases(client, name, *pair)
    _verify(client, name, *pair, touched)


_OPERATION_ID = re.compile(r"[a-zA-Z0-9_-]{1,96}")


def _check_key(operation_id, op):
    if operation_id is not None and (not isinstance(operation_id, str)
                                    or not _OPERATION_ID.fullmatch(operation_id)):
        raise ValueError(f"Invalid {op} operation_id")


def _receipt_key(operation_id, op="rollback"):
    if op == "promote":
        return f"promote.{operation_id}"
    return f"rollback.{operation_id}" if operation_id else UNCONFIRMED


def _reason_hash(reason):
    return hashlib.sha256(reason.encode("utf-8")).hexdigest()


def _intent_reason(intent):
    version = str(intent["transition"]["version"])
    basis = intent["tags"][version]["promotion_basis"]
    return basis.removeprefix("rollback: ") if intent["op"] == "rollback" else basis



def _finish(client, name, intent, status, *, replay=False):
    tags = client.get_registered_model(name).tags
    if json.loads(tags.get(PENDING, "{}")).get("id") != intent["id"]:
        raise RegistryStateError("Pending operation changed before completion")
    # An obsolete copy must not resurrect an acknowledged unkeyed result
    # or replace a newer unconfirmed receipt in the same slot.
    keyed = intent.get("operation_id")
    if (intent["op"] == "rollback" and (not replay or keyed)
            or intent["op"] == "promote" and keyed):
        key = _receipt_key(keyed, intent["op"])
        receipt = dict(id=intent["id"], status=status, result=intent["result"],
                       reason_sha256=_reason_hash(_intent_reason(intent)),
                       seq=intent["events"][0]["seq"])
        if intent.get("evidence"):
            receipt["evidence"] = intent["evidence"]
        # Never overwrite a durable success with a later stale cleanup.
        saved = json.loads(tags.get(key, "{}"))
        if saved and saved["id"] != intent["id"] and keyed:
            raise RegistryStateError(f"{intent['op']} key belongs to a different operation")
        if (saved.get("id") != intent["id"] or
                (not replay and saved.get("status") == "completed"
                 and status == "completed_with_conflict")):
            client.set_registered_model_tag(name, key, _dump(receipt))
            if client.get_registered_model(name).tags.get(key) != _dump(receipt):
                raise RegistryStateError(f"Result of {intent['op']} not persisted. Run recover")
    client.delete_registered_model_tag(name, PENDING)


def _stamp(mv):
    """Server timestamp of a version, None if the client returned no usable value."""
    value = getattr(mv, "last_updated_timestamp", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _stamps(client, name, intent):
    """Diagnostics: unchanged, changed or unavailable per version the request moves.

    Equal values do not prove that nothing happened (one millisecond may be written twice),
    a changed value proves that the version was written after planning.
    """
    found = {}
    for number, stamp in (intent.get("untouched") or {}).items():
        now = _stamp(client.get_model_version(name, number))
        found[number] = ("unavailable" if stamp is None or now is None
                         else "unchanged" if now == stamp else "changed")
    return found


def _untouched(client, name, intent):
    """Required (not sufficient) before a first send: no version to move was written since."""
    found = _stamps(client, name, intent)
    return bool(found) and all(v == "unchanged" for v in found.values())


def _send(client, name, intent):
    """The only place a planned transition is requested. A lost reply leaves it unknown.

    The attempt mark is durable before the request: a plan without it was never sent.
    """
    if intent.get("attempt") is not None or "attempt" not in intent:
        raise RegistryStateError("A transition of this plan may have been sent. Run recover")
    intent["attempt"] = _now()
    _journal(client, name, intent)
    move = intent["transition"]
    reply = client.transition_model_version_stage(name, str(move["version"]), move["stage"],
                                                  archive_existing_versions=move["archive"])
    intent["applied"] = True
    if _stamp(reply) is not None:
        intent["applied_stamp"] = _stamp(reply)  # the target as written by this request
    client.set_registered_model_tag(name, PENDING, _dump(intent))


def _execute(client, name: str, intent: dict):
    """Send the transition only if it is proven unsent; then replay metadata once."""
    phase = _phase(client, name, intent)
    if not intent.get("applied"):
        if phase != "before" or not _untouched(client, name, intent):
            raise RegistryStateError("Registry changed before the transition. Run recover")
        _send(client, name, intent)
        phase = _phase(client, name, intent)
    if phase not in ("after", "changed_staging"):
        raise RegistryStateError("Registry changed during transition. Run recover")
    status = "completed_with_conflict" if phase == "changed_staging" else "completed"
    _write_transition(client, name, intent, status)
    if (_phase(client, name, intent) != phase
            or int(client.get_registered_model(name).tags.get("transition_seq", 0))
            != intent["events"][-1]["seq"]):
        raise RegistryStateError("Registry changed during journal writes. Run recover")
    expected = dict(intent["after"])
    if phase == "changed_staging":
        expected.pop("staging")
    _sync_actual(client, name, expected, {e["version"] for e in intent["events"]})
    _finish(client, name, intent, status)
    intent["status"] = status
    return intent["result"]


def _write_transition(client, name, intent, status):
    if intent["op"] in ("promote", "rollback"):
        # First durable evidence after observing both sides of the move.
        target = str(intent["transition"]["version"])
        marker = dict(id=intent["id"], status=status)
        if intent.get("evidence"):
            marker.update(basis="attested", evidence=intent["evidence"])
        client.set_model_version_tag(name, target, "production_transition", _dump(marker))
    for number, tags in intent["tags"].items():
        _set_tags(client, name, number, tags)
    _append_events(client, name, intent["events"])
    touched = {e["version"] for e in intent["events"]}
    for number in sorted(touched):
        _describe(client, name, number)


def _compensation(client, name, intent, mv, basis):
    """How a confirmed but obsolete gate is withdrawn. Decided once and journaled.

    move: the version is still exactly where this gate put it, as observed by the module
      itself (its own confirmation and the timestamp from the reply), so it goes to None.
    not_needed: it is already in None. manual: it is in the gate's stage but that state
      cannot be attributed to the gate (attested outcome, written again since, or an old
      plan without the reply timestamp): nothing is moved, the operator decides.
    skipped: someone moved it to another stage, the gate tags stay as history.
    """
    stage = mv.current_stage
    if stage == NONE:
        return "not_needed"
    if stage != intent["transition"]["stage"]:
        return "skipped"
    if (basis == "confirmed" and intent.get("applied_stamp") is not None
            and _stamp(mv) == intent["applied_stamp"]):
        return "move"
    return "manual"


def _write_trace(client, name, version, trace):
    client.set_model_version_tag(name, version, "discarded_operation", _dump(trace))
    if client.get_model_version(name, version).tags.get("discarded_operation") != _dump(trace):
        raise RegistryStateError("Cancellation was not journaled. Run recover")


def _discard(client, name, intent, phase, trace, *, applied=False, basis="not_sent",
             review=None):
    """Persist cancellation before compensation so even interrupted cleanup is replayable.

    `applied` comes from evidence (confirmation or attestation), never from the stages
    found now. A gate compensation is a request of its own: it is marked `attempted`
    before it is sent and `done` after the reply, and it is never sent twice. An attempt
    without a reply is unknown unless the version is found in None; `resolve_unknown`
    answers it and never moves a version.
    """
    move = intent["transition"]
    version = str(move["version"])
    mv = client.get_model_version(name, version)
    replay = bool(trace)
    if not trace:
        now = _context(_versions(client, name))
        trace = dict(operation=intent["id"], op=intent["op"], planned=intent["before"],
                     found=now, at=_now(), status="discarded", reason=phase, applied=applied,
                     basis=basis, decision=intent["tags"].get(version, {}).get("gate_decision"))
        if intent.get("evidence"):
            trace["evidence"] = intent["evidence"]
        if intent["op"] == "gate" and applied and phase != "superseded":
            trace["compensation"] = _compensation(client, name, intent, mv, basis)
        _write_trace(client, name, version, trace)

    events = intent["events"]
    invalidation = dict(version=int(version), seq=events[-1]["seq"] + 1,
                        at=trace["at"], op="gate_invalidated",
                        reason=f"Discarded {intent['id']} after registry change",
                        **{"from": move["stage"], "to": NONE})
    compensation = trace.get("compensation")
    if replay and compensation == "move":
        # Decided earlier but never sent: the version may have been written since.
        compensation = _compensation(client, name, intent, mv, trace["basis"])
        if compensation != "move":
            trace["compensation"] = compensation
            _write_trace(client, name, version, trace)
    if (compensation is None and intent["op"] == "gate" and trace["applied"]
            and phase != "superseded" and "attempt" not in intent):
        # Cancellation journaled by an earlier release: its compensation may have run.
        compensation = trace["compensation"] = "attempted"
    if compensation == "attempted":
        review = review or {}
        if review.get("status") == "attested" and review.get("question") == "compensation":
            compensation = "done" if review["applied"] else "manual"
            trace.update(compensation=compensation, compensation_basis="attested",
                         compensation_evidence=review["evidence"])
        elif mv.current_stage == NONE:
            # Whoever moved it, the version is where the compensation was to put it.
            compensation = "done"
            trace.update(compensation=compensation, compensation_basis="found_none")
        else:
            # The request may have run and the version been assigned again since:
            # a second request could undo that later decision.
            _unknown(client, name, intent, review, "compensation")
        _write_trace(client, name, version, trace)
    if trace["applied"] and phase != "superseded":
        # A manual change outside the affected versions may have interrupted a real
        # move. Preserve its factual history, never its obsolete alias snapshot.
        if all(client.get_model_version(name, str(e["version"])).current_stage == e["to"]
               for e in events):
            _append_events(client, name, events)
        if intent["op"] == "gate" and compensation in ("move", "not_needed", "manual", "done"):
            # Withdraw the tentative gate. A fresh gate requires an explicit report.
            _set_tags(client, name, version, dict(gate_decision=NOT_EVALUATED,
                      gate_reason="Production or Staging changed. Repeat the quality gate",
                      gate_reason_code="stale_context", gate_basis=NOT_EVALUATED,
                      gate_evaluated_at=NOT_EVALUATED, **dict.fromkeys(COMPARISON, NOT_EVALUATED)))
            if compensation == "move":
                trace["compensation"] = "attempted"
                _write_trace(client, name, version, trace)
                client.transition_model_version_stage(name, version, NONE)
                compensation = trace["compensation"] = "done"
                trace["compensation_basis"] = "confirmed"
                _write_trace(client, name, version, trace)
            if compensation in ("done", "not_needed"):
                _append_events(client, name, [invalidation])
        for number in sorted({e["version"] for e in events}):
            _describe(client, name, number)
    elif (trace["applied"] and _event_data(invalidation) in history(mv)
          and int(client.get_registered_model(name).tags["transition_seq"]) <= invalidation["seq"]):
        # A previous cleanup wrote the compensating event but failed before its counter.
        _append_events(client, name, [invalidation])
        for number in sorted({e["version"] for e in events}):
            _describe(client, name, number)
    _sync_actual(client, name)
    _finish(client, name, intent, "discarded")
    result = dict(intent, discarded=True)
    if compensation:
        result["compensation"] = compensation
    if compensation == "manual":
        log.warning("Gate %s withdrawn, version %s left in %s: move it or repeat the gate",
                    intent["id"], version, mv.current_stage)
    return result


def _check_current(client, name):
    current = _context(_versions(client, name))
    _verify(client, name, current["production"], current["staging"])
    return current


def _production_conflict(client, name, intent, phase, mv):
    """A confirmed move whose Production changed later. Never issues a transition."""
    events = intent["events"]
    current = _context(_versions(client, name))
    # A later journal has priority. Never rewrite its tags or insert old
    # events into occupied sequence numbers.
    replay = phase == "superseded"
    status = "applied_superseded"
    if not replay:
        _write_transition(client, name, intent, status)
    elif (mv.current_stage == PRODUCTION and history(mv)
          and history(mv)[-1] == _event_data(events[0])):
        # A later registration alone does not supersede Production.
        _check_current(client, name)
        status = "completed_with_conflict"
    _finish(client, name, intent, status, replay=replay)
    return dict(intent, status=status, actual=current)


def _evidence(client, name, intent, mv, review):
    """True: executed, False: not executed, None: unknown. Stages are never evidence."""
    if intent.get("applied"):
        return True, "confirmed"
    marker = json.loads(mv.tags.get("production_transition", "{}"))
    if marker.get("id") == intent["id"] or any(
            _event_data(event) in history(client.get_model_version(name, str(event["version"])))
            for event in intent["events"]):
        return True, "confirmed"
    if review.get("status") == "attested" and review.get("question", "request") == "request":
        return review["applied"], "attested"
    if "attempt" in intent and intent["attempt"] is None:
        return False, "not_sent"  # the journal proves that no request was made
    return None, "unknown"


def _unknown(client, name, intent, review, question="request"):
    """Keep the plan and record the open question once. Nothing else is written.

    question=request: was the planned transition executed?
    question=compensation: was the gate compensation (version to None) executed?
    """
    current = _context(_versions(client, name))
    if review.get("status") != "unknown" or review.get("question", "request") != question:
        review = dict(id=intent["id"], op=intent["op"], status="unknown", question=question,
                      detected_at=_now(), found=current, timestamps=_stamps(client, name, intent))
        if intent.get("operation_id"):
            review["operation_id"] = intent["operation_id"]
        client.set_registered_model_tag(name, REVIEW, _dump(review))
    what = ("the request" if question == "request" else
            f"the compensation (version {intent['transition']['version']} to None)")
    raise OperationUnknown(
        f"Outcome of {intent['op']} {intent['id']} is unknown: {what} may have been "
        f"executed and no confirmation was stored. Actual {current}. Nothing was changed. "
        "Stop writes for this model and call resolve_unknown only with independent evidence")


def _recover(client, name: str) -> dict | None:
    tags = _model_tags(client, name)
    if not tags or PENDING not in tags:
        return None
    intent = json.loads(tags[PENDING])
    mv = client.get_model_version(name, str(intent["transition"]["version"]))
    trace = json.loads(mv.tags.get("discarded_operation", "{}"))
    phase = _phase(client, name, intent)
    review = json.loads(tags.get(REVIEW, "{}"))
    if review.get("id") != intent["id"]:
        review = {}
    if trace.get("operation") == intent["id"]:
        return _discard(client, name, intent, phase, trace, review=review)
    applied, basis = _evidence(client, name, intent, mv, review)
    if applied is None:
        _unknown(client, name, intent, review)
    if review.get("status") == "attested" and review.get("question", "request") == "request":
        intent["evidence"] = review["evidence"]  # kept through interrupted completion
    if applied is False:
        if basis == "not_sent" and phase == "before" and _untouched(client, name, intent):
            _execute(client, name, intent)  # provably the first attempt, context unchanged
            log.info("Completed interrupted %s operation %s", intent["op"], intent["id"])
            return intent
        return _discard(client, name, intent, phase, None, applied=False, basis=basis)
    intent["applied"] = True
    marker = json.loads(mv.tags.get("production_transition", "{}"))
    if phase in ("conflict", "superseded", "before") or (
            marker.get("id") == intent["id"] and marker["status"] == "applied_superseded"):
        if intent["op"] in ("promote", "rollback"):
            return _production_conflict(client, name, intent, phase, mv)
        return _discard(client, name, intent, phase, None, applied=True, basis=basis)
    _execute(client, name, intent)
    log.info("Completed interrupted %s operation %s", intent["op"], intent["id"])
    return intent


@_mlflow_errors
def recover(name: str = MODEL_NAME, *, client=None) -> dict:
    """Finish an interrupted operation, if any, and report what was done."""
    client = _client(client)
    intent = _recover(client, name)
    settled = _settle_registration(client, name)
    actual = _check_current(client, name)
    if intent is None and settled:
        return dict(name=name, recovered="register", run_id=settled[0], version=settled[1])
    if intent is None:
        return dict(name=name, recovered=None)
    result = dict(name=name, recovered=intent["op"], operation=intent["id"],
                  status=intent.get("status", "discarded"), actual=actual,
                  discarded=bool(intent.get("discarded")))
    if intent.get("compensation"):
        result["compensation"] = intent["compensation"]
    return result


@_mlflow_errors
def resolve_unknown(operation: str, *, applied: bool, evidence: str,
                    name: str = MODEL_NAME, client=None) -> dict:
    """Operator attestation of whether an unknown request was executed. Never moves a version.

    The review's `question` says which request is meant. For `request`, applied=True
    records the planned history and metadata as of the original request and reports the
    current state (completed, completed_with_conflict or applied_superseded); an obsolete
    gate is withdrawn without moving the version (compensation=manual). applied=False
    cancels the plan (OperationDiscarded for retries of the same key). For
    `compensation`, applied=True keeps the current stage as a later decision and
    applied=False leaves the version in its stage with the gate withdrawn.
    For an unknown registration (the ID from register_model) only applied=False is
    accepted, while no version of the run exists; the next register_model creates it.
    The evidence reference and the attestation stay in the registry.
    """
    client = _client(client)
    if type(applied) is not bool or not isinstance(evidence, str) or not evidence.strip() \
            or len(evidence) > 500:
        raise ValueError("Specify applied and a non-empty evidence reference (max 500 chars)")
    tags = _model_tags(client, name) or {}
    record = json.loads(tags.get(REGISTRATION, "{}"))
    if operation and record.get("id") == operation:
        return _resolve_registration(client, name, record, applied, evidence.strip())
    intent = json.loads(tags.get(PENDING, "{}"))
    review = json.loads(tags.get(REVIEW, "{}"))
    if (not operation or intent.get("id") != operation or review.get("id") != operation
            or review.get("status") != "unknown"):
        raise OperationConflict("Expected the exact ID of the unknown operation")
    review.update(applied=applied, evidence=evidence.strip(), status="attested",
                  attested_at=_now())
    client.set_registered_model_tag(name, REVIEW, _dump(review))
    return recover(name, client=client)


@_mlflow_errors
def registry_state(name: str = MODEL_NAME, *, client=None) -> dict:
    """Versions per stage, alias targets and any interrupted operation."""
    return _state(_client(client), name)


def _create_once(client, name, source, run_id, tags):
    """POST model-versions/create once, without the transport retries of MlflowClient.

    Its requests session (urllib3 Retry, allowed_methods=None) repeats any method on
    408/429/5xx and on read errors. For a create that was already committed the repeat
    makes a second version of the same run. Stores without HTTP (local SQL, test doubles)
    have no such retries and are called directly.
    """
    registry = getattr(client, "_get_registry_client", None)
    store = registry().store if registry else None
    if not isinstance(store, RestStore):
        return client.create_model_version(name, source=source, run_id=run_id, tags=tags)
    request = CreateModelVersion(name=name, source=source, run_id=run_id,
                                 tags=[ModelVersionTag(k, v).to_proto() for k, v in tags.items()])
    response = http_request(store.get_host_creds(), CREATE_ENDPOINT, "POST", max_retries=0,
                            json=json.loads(message_to_json(request)))
    response = verify_rest_response(response, CREATE_ENDPOINT)
    reply = CreateModelVersion.Response()
    parse_dict(json.loads(response.text), reply)
    return ModelVersion.from_proto(reply.model_version)


def _registered(client, name, run_id, source):
    """The one version of run_id from source, or None. Never chooses among several."""
    found = sorted(client.search_model_versions(f"name='{name}' and run_id='{run_id}'"),
                   key=lambda v: int(v.version))
    if len(found) > 1 or found and found[0].source != source:
        listed = ", ".join(f"v{v.version} {v.current_stage} from {v.source}" for v in found)
        raise RegistryStateError(f"Run {run_id} has {len(found)} versions of {name} ({listed}); "
                                 f"expected at most one from {source}. Decide by hand which "
                                 "version is the candidate, nothing is chosen automatically")
    return found[0] if found else None


def _complete_registration(client, name, mv, run_id) -> int:
    version = int(mv.version)
    if mv.status != "READY":
        raise RegistryError(f"Version {version} of {name} is {mv.status}, expected READY")
    if mv.tags.get("model_version") is None or not history(mv) or not mv.description:
        _set_tags(client, name, version, {"model_version": version})
        if not history(mv):
            _record(client, name, version, None, NONE, "register",
                    f"registered from run {run_id}")
        _describe(client, name, version)
    return version


def _settle_registration(client, name):
    """Finish an earlier create request from what the registry holds, or refuse.

    Returns (run_id, version), None without a record. No version found: OperationUnknown,
    a lost request may still be applied, so nothing is created until resolve_unknown.
    """
    record = json.loads((_model_tags(client, name) or {}).get(REGISTRATION, "{}"))
    if not record:
        return None
    mv = _registered(client, name, record["run_id"], record["source"])
    if mv is None:
        raise OperationUnknown(
            f"Registration {record['id']} of run {record['run_id']} was sent at "
            f"{record['attempt']} without a seen reply and no version is found. Check the "
            f"MLflow server, then resolve_unknown('{record['id']}', applied=False, ...) only "
            "if it was not executed")
    version = _complete_registration(client, name, mv, record["run_id"])
    client.delete_registered_model_tag(name, REGISTRATION)
    log.info("Settled registration %s of run %s as version %s", record["id"],
             record["run_id"], version)
    return record["run_id"], version


def _resolve_registration(client, name, record, applied, evidence):
    if _registered(client, name, record["run_id"], record["source"]) is not None:
        raise OperationConflict(f"A version of run {record['run_id']} exists, registration "
                                f"{record['id']} is not unknown. Call register_model")
    if applied:
        raise OperationConflict(f"No version of run {record['run_id']} exists: an executed "
                                "registration cannot be attested")
    attested = dict(record, applied=False, evidence=evidence, attested_at=_now())
    client.set_registered_model_tag(name, "registration_review", _dump(attested))
    client.delete_registered_model_tag(name, REGISTRATION)
    return dict(name=name, recovered="register", operation=record["id"], status="discarded",
                run_id=record["run_id"], discarded=True)


@_mlflow_errors
def register_model(run_id: str, *, name: str = MODEL_NAME, client=None) -> int:
    """Register runs:/<run_id>/model under `name` and return the version number.

    A run is registered at most once: repeated calls return the same version and complete
    its registration metadata if an earlier call was interrupted. The create request is
    journaled and sent once; a lost reply is settled from the registry by run and source.
    Several versions of the run raise RegistryStateError; a request whose outcome cannot
    be seen raises OperationUnknown and blocks registration until resolve_unknown.
    """
    client = _client(client)
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("Expected a 32-character hexadecimal MLflow run ID")
    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        raise RegistryError(f"Run {run_id} is {run.info.status}/{run.info.lifecycle_stage}, "
                            "expected FINISHED/active")
    if "model/MLmodel" not in {a.path for a in client.list_artifacts(run_id, "model")}:
        raise RegistryError(f"Run {run_id} has no MLflow model at artifact path 'model'")
    _ensure_model(client, name)
    _recover(client, name)
    settled = _settle_registration(client, name)
    if settled and settled[0] == run_id:
        return settled[1]
    source = f"{run.info.artifact_uri}/model"
    mv = _registered(client, name, run_id, source)
    if mv is not None:
        log.info("Run %s is already registered as version %s", run_id, mv.version)
        return _complete_registration(client, name, mv, run_id)
    params = run.data.params
    tags = {
        "source_run_id": run_id, "source_model_uri": f"runs:/{run_id}/model", "role": "candidate",
        "training_sample": params.get("sample"), "training_data_version": params.get("version"),
        "training_data_sha256": params.get("sha256"), "training_data_date": params.get("date"),
        "training_drift_scenario": params.get("scenario"),
        "training_drift_intensity": params.get("intensity"),
        "threshold": params.get("threshold"), "registered_at": _now(),
        "gate_decision": NOT_EVALUATED, "gate_reason": "Awaiting the quality gate",
        **dict.fromkeys(COMPARISON, NOT_EVALUATED),
    }
    record = _dump(dict(id=uuid4().hex, run_id=run_id, source=source, attempt=_now()))
    client.set_registered_model_tag(name, REGISTRATION, record)
    if client.get_registered_model(name).tags.get(REGISTRATION) != record:
        raise RegistryStateError("Registration was not journaled. Retry")
    try:
        _create_once(client, name, source, run_id, {k: _text(v) for k, v in tags.items()})
    except evaluation.TRANSIENT as exc:
        log.warning("Create request for run %s has no usable reply (%s); checking the registry",
                    run_id, exc)
    # The registry, not the reply, decides: exactly one version of this run and source.
    _, version = _settle_registration(client, name)
    log.info("Registered run %s as %s version %s", run_id, name, version)
    return version


def _check_baseline(client, name: str, run_id: str, config_path) -> dict:
    """Model A must be the approved run for this name, trained on clean Reference."""
    approved = json.loads(Path(config_path or BASELINE).read_text(encoding="utf-8"))
    if name in approved and run_id != approved[name]:
        raise RegistryError(f"{name} accepts only the approved baseline run {approved[name]} "
                            "(src/registry/baseline.json)")
    run = client.get_run(run_id)
    params, metrics = run.data.params, run.data.metrics
    if params.get("sample") != "reference" or params.get("drift_applied", "False") != "False":
        raise RegistryError(f"Run {run_id} was trained on sample={params.get('sample')}; "
                            "the baseline must be trained on clean Reference")
    for key in ("holdout_f1", "holdout_auc"):
        if not valid_metric(metrics.get(key)):
            raise RegistryError(f"Run {run_id} lacks a valid Reference {key}")
    try:
        cutoff = float(params["threshold"])
    except (KeyError, ValueError) as exc:
        raise RegistryError(f"Run {run_id} has no valid threshold") from exc
    if not 0 < cutoff < 1:
        raise RegistryError(f"Run {run_id} has threshold {cutoff} outside (0, 1)")
    return metrics


@_mlflow_errors
def initialize_baseline(run_id: str, *, name: str = MODEL_NAME, client=None,
                        config_path=None) -> int:
    """Register the Issue 3 model A and make it Production with alias champion.

    Only the run approved for `name` in baseline.json (if listed), trained on clean
    Reference, is accepted. Safe to repeat. Never replaces an existing Production version.
    """
    client = _client(client)
    _recover(client, name)
    versions = _versions(client, name)
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    if production is not None:
        if production.run_id != run_id:
            raise RegistryError(f"Production already holds version {production.version} "
                                f"from run {production.run_id}; initialization never replaces it")
        version = int(production.version)
        log.info("Baseline already initialized as version %s", version)
        _sync_aliases(client, name, version, _number(staging))
        _verify(client, name, version, _number(staging))
        return version
    metrics = _check_baseline(client, name, run_id, config_path)
    version = register_model(run_id, name=name, client=client)
    mv = client.get_model_version(name, str(version))
    if mv.current_stage != NONE:
        raise InvalidTransition(f"Version {version} is {mv.current_stage}; only a new "
                                "version can become the initial baseline")
    tags = {"role": "baseline", "promotion_basis": "initial_baseline",
            **dict.fromkeys(COMPARISON, NOT_APPLICABLE),
            "reference_holdout_f1": metrics["holdout_f1"],
            "reference_holdout_roc_auc": metrics["holdout_auc"],
            "reference_holdout_note": "Issue 3 holdout of Reference, not Current",
            "gate_reason": "Initial baseline: registered without a quality gate, "
                           "not a promotion by an A/B test",
            "gate_decision": NOT_APPLICABLE}
    intent = _plan(client, name, op="initialize", expected=_context(versions),
                   transition=dict(version=version, stage=PRODUCTION, archive=True),
                   after=dict(production=version, staging=_number(staging)),
                   events=[{"version": version, "from": NONE, "to": PRODUCTION,
                            "op": "initialize",
                            "reason": "initial baseline, not an A/B promotion"}],
                   tags={version: tags})
    _execute(client, name, intent)
    return version


def _summary(client, name: str, version: int) -> dict:
    mv = client.get_model_version(name, str(version))
    keys = ("gate_decision", "gate_reason", "gate_reason_code", "gate_basis", *COMPARISON)
    return dict(name=name, version=version, run_id=mv.run_id, stage=mv.current_stage,
                **{key: mv.tags.get(key) for key in keys})


def _number_text(value) -> str:
    return NOT_APPLICABLE if value is None else repr(float(value))


# What a decision rests on: measured quality, a defect of the model, or missing evidence.
BASIS = {"passed": "measured_quality", "f1_below_tolerance": "measured_degradation",
         "roc_auc_below_tolerance": "measured_degradation", "invalid_metrics": "model_defect",
         "load_failed": "model_defect", "invalid_predictions": "model_defect",
         "unverifiable_training_data": "independence_not_proven",
         "evaluation_overlap": "independence_not_proven"}


def reason_codes(reason: str) -> list:
    return re.findall(r"(?:^|; )([a-z][a-z0-9_]*):", reason)


def decision_basis(reason: str) -> str:
    kinds = {BASIS.get(code, "unknown") for code in reason_codes(reason)}
    return ",".join(sorted(kinds)) or "unknown"


@_mlflow_errors
def evaluate_candidate(version: int, report_path, *, data_version: str | None = None,
                       name: str = MODEL_NAME, client=None, config_path=CONFIG,
                       loader=evaluation.load_pyfunc) -> dict:
    """Quality gate: compare a new version with Production on the same Current slice.

    Passed: the version moves to Staging (previous Staging is archived) and gets the
    challenger alias. Rejected: it moves to Archived. Production is never changed.
    `data_version` pins the dataset version the report must still point to.
    Temporary failures raise EvaluationUnavailable and leave the version unevaluated.
    """
    client = _client(client)
    config = load_config(config_path)
    version = int(version)
    _recover(client, name)
    mv = client.get_model_version(name, str(version))
    if mv.current_stage != NONE:
        if mv.tags.get("gate_decision") in (PASSED, REJECTED):
            log.info("Version %s already has gate decision %s", version, mv.tags["gate_decision"])
            return _summary(client, name, version)
        raise InvalidTransition(f"Version {version} is {mv.current_stage} "
                                f"({mv.tags.get('role')}); only new candidates are gated")
    versions = _versions(client, name)
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    if production is None:
        raise RegistryError("No Production version: run initialize_baseline first")
    prod, stag = int(production.version), _number(staging)
    result = evaluation.compare(
        candidate_run=client.get_run(mv.run_id), production_run=client.get_run(production.run_id),
        candidate_uri=f"models:/{name}/{version}", production_uri=f"models:/{name}/{prod}",
        report_path=report_path, data_version=data_version, loader=loader)
    measured, candidate = result["production"], result["candidate"] or {}
    if result["candidate_error"]:
        passed, reason, deltas = False, result["candidate_error"], dict.fromkeys(METRICS)
    else:
        outcome = decide(candidate, measured, config)
        passed, reason, deltas = outcome.passed, outcome.reason, outcome.deltas
    sample, overlap = result["sample"], result["candidate_overlap"]
    tags = {
        "candidate_f1": _number_text(candidate.get("f1")),
        "candidate_roc_auc": _number_text(candidate.get("roc_auc")),
        "production_f1": repr(measured["f1"]), "production_roc_auc": repr(measured["roc_auc"]),
        "delta_f1": _number_text(deltas["f1"]), "delta_roc_auc": _number_text(deltas["roc_auc"]),
        "f1_tolerance": config["f1_tolerance"], "roc_auc_tolerance": config["roc_auc_tolerance"],
        "compared_production_version": prod, "compared_production_run_id": production.run_id,
        "eval_sample": sample["sample"], "eval_report": sample["report"],
        "eval_data_version": sample["version"], "eval_data_date": sample["date"],
        "eval_drift_scenario": sample["scenario"], "eval_drift_intensity": sample["intensity"],
        "eval_sha256": sample["sha256"], "eval_rows": sample["rows"],
        "eval_defaults": sample["defaults"], "eval_holdout_rows": sample["holdout_rows"],
        "eval_holdout_sha256": sample["holdout_sha256"],
        "eval_excluded_profiles": sample["excluded_profiles"],
        "eval_overlap_candidate_training": NOT_APPLICABLE if overlap is None else overlap,
        "eval_overlap_production_training": result["production_overlap"],
        "gate_evaluated_at": _now(), "gate_reason_code": ",".join(reason_codes(reason)),
        "gate_basis": decision_basis(reason),
        "gate_reason": reason, "gate_decision": PASSED if passed else REJECTED,
    }
    target = STAGING if passed else ARCHIVED
    events = [{"version": version, "from": NONE, "to": target,
               "op": "gate_passed" if passed else "gate_rejected", "reason": reason}]
    if passed and stag is not None:
        events.append({"version": stag, "from": STAGING, "to": ARCHIVED,
                       "op": "replaced_in_staging", "reason": f"replaced by version {version}"})
    log.info("Version %s gate %s: %s", version, "passed" if passed else "rejected", reason)
    intent = _plan(client, name, op="gate", expected=_context(versions),
                   transition=dict(version=version, stage=target, archive=passed),
                   after=dict(production=prod, staging=version if passed else stag),
                   events=events, tags={version: tags})
    _execute(client, name, intent)
    return _summary(client, name, version)


def _unchanged_receipt(client, name, key, mv, reason, result):
    """A keyed call answered without a transition still binds its key to this decision."""
    receipt = _dump(dict(id=uuid4().hex, status="unchanged", result=result,
                         reason_sha256=_reason_hash(reason),
                         seq=max((e["seq"] for e in history(mv)), default=None)))
    client.set_registered_model_tag(name, key, receipt)
    if client.get_registered_model(name).tags.get(key) != receipt:
        raise RegistryStateError("Result of promotion not persisted. Retry with the same key")


def _promotion_result(client, name, receipt):
    """A keyed retry gets the stored result. It never plans or sends a transition."""
    if receipt["status"] == "unchanged":
        # The version was already in Production; still in the same tenure, or superseded.
        version = receipt["result"]["version"]
        target = client.get_model_version(name, str(version))
        current = _context(_versions(client, name))
        if (target.current_stage != PRODUCTION
                or max((e["seq"] for e in history(target)), default=None) != receipt["seq"]):
            raise OperationSuperseded(f"Promotion {receipt['id']} found version {version} in "
                                      f"Production, which changed since: {current}. A new "
                                      "promotion needs a new operation_id")
        _verify(client, name, version, current["staging"])
        return _resumed(receipt)
    if receipt["status"] == "discarded":
        raise OperationDiscarded(f"Promotion {receipt['id']} discarded after registry change")
    version = receipt["result"]["version"]
    target = client.get_model_version(name, str(version))
    events = history(target)
    if not any(e["seq"] == receipt["seq"] and e["op"] == "promote" for e in events):
        raise OperationUnknown(f"Missing promotion history for {receipt['id']}")
    current = _context(_versions(client, name))
    if (receipt["status"] == "applied_superseded" or target.current_stage != PRODUCTION
            or max(e["seq"] for e in events) != receipt["seq"]):
        raise OperationSuperseded(f"Completed promotion {receipt['id']} superseded: {current}. "
                                  "A new promotion needs a new operation_id")
    _verify(client, name, version, current["staging"], [version])
    return _resumed(receipt)


@_mlflow_errors
def promote_to_production(version: int, *, reason: str = "not specified",
                          name: str = MODEL_NAME, client=None,
                          operation_id: str | None = None) -> dict:
    """Move a Staging version that passed the gate to Production (to be called by Issue 7).

    The previous Production version is archived through archive_existing_versions=True,
    champion moves to the new version and challenger is removed with the empty Staging.

    operation_id identifies one promotion decision. Automatic retries must reuse it,
    including after a restart: a completed promotion returns its stored result (or
    OperationSuperseded, OperationDiscarded), it is never executed again, and the same key
    with another version or reason raises OperationConflict. A new key is a new decision.
    A key is bound also when no transition is needed (the version is already Production,
    changed=False): its retry returns that result while the version stays in Production
    and OperationSuperseded once it left; it never moves a version.
    Without a key, a version that was already promoted by this module is never promoted
    again (OperationSuperseded): the call cannot be told from a late retry.
    """
    client = _client(client)
    version = int(version)
    _check_key(operation_id, "promotion")
    key = _receipt_key(operation_id, "promote")
    if operation_id:
        tags = _model_tags(client, name) or {}
        pending = json.loads(tags.get(PENDING, "{}"))
        receipt = json.loads(tags.get(key, "{}"))
        if (pending.get("op") == "promote" and pending.get("operation_id") == operation_id
                and (pending["transition"]["version"] != version
                     or _intent_reason(pending) != reason)
                or receipt and (receipt["result"]["version"] != version
                                or receipt.get("reason_sha256") != _reason_hash(reason))):
            raise OperationConflict(f"Promotion key {operation_id} was used for a different "
                                    "version or reason")
    pending = _recover(client, name)
    if (pending and pending["op"] == "promote" and pending["transition"]["version"] == version
            and pending.get("operation_id") == operation_id):
        if pending.get("discarded"):
            raise OperationDiscarded(f"Promotion {pending['id']} discarded after registry change")
        if pending["status"] == "applied_superseded":
            raise OperationSuperseded(f"Promotion {pending['id']} superseded: {pending['actual']}")
        return _resumed(pending)
    if operation_id:
        saved = (_model_tags(client, name) or {}).get(key)
        if saved:
            return _promotion_result(client, name, json.loads(saved))
    mv = client.get_model_version(name, str(version))
    versions = _versions(client, name)
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    if mv.current_stage == PRODUCTION:
        _verify(client, name, version, _number(staging))
        result = dict(version=version, previous_production=None, changed=False)
        if json.loads(mv.tags.get("production_transition", "{}")).get(
                "status") == "completed_with_conflict":
            result["context_changed"] = True
        if operation_id:
            _unchanged_receipt(client, name, key, mv, reason, result)
        return result
    marker = json.loads(mv.tags.get("production_transition", "{}"))
    if marker.get("status") == "applied_superseded" and not operation_id:
        # Its promotion already ran and was undone outside the module: never repeat it.
        raise OperationSuperseded(f"Promotion {marker['id']} of version {version} was executed "
                                  "and later replaced. A repeat is a new decision: use a new "
                                  "operation_id")
    earlier = [e["seq"] for e in history(mv) if e["op"] == "promote" and e["to"] == PRODUCTION]
    if earlier and not operation_id:
        raise OperationSuperseded(f"Version {version} was already promoted (event #{earlier[-1]}) "
                                  "and later left Production. Without operation_id a repeat "
                                  "cannot be told from a retry: use a new operation_id for a "
                                  "new decision")
    if mv.current_stage != STAGING or mv.tags.get("gate_decision") != PASSED:
        raise InvalidTransition(f"Version {version} is {mv.current_stage} with gate "
                                f"{mv.tags.get('gate_decision')}; only a Staging version that "
                                "passed the quality gate can be promoted")
    previous = _number(production)
    if (not production or mv.tags.get("compared_production_version") != str(previous)
            or mv.tags.get("compared_production_run_id") != production.run_id):
        raise InvalidTransition("The Staging gate was evaluated against a different Production")
    events = [{"version": version, "from": STAGING, "to": PRODUCTION, "op": "promote",
               "reason": reason}]
    if previous is not None:
        events.append({"version": previous, "from": PRODUCTION, "to": ARCHIVED,
                       "op": "replaced_in_production", "reason": f"replaced by version {version}"})
    intent = _plan(client, name, op="promote", expected=_context(versions),
                   transition=dict(version=version, stage=PRODUCTION, archive=True),
                   after=dict(production=version, staging=None), events=events,
                   tags={version: {"promotion_basis": reason, "promoted_at": _now()}},
                   result=dict(version=version, previous_production=previous, changed=True),
                   operation_id=operation_id)
    return _execute(client, name, intent)


@_mlflow_errors
def archive_challenger(version: int, *, reason: str, name: str = MODEL_NAME,
                       client=None, expected_production: dict | None = None) -> dict:
    """Move the Staging version to Archived after a negative A/B decision (Issue 7).

    Production and the champion alias stay unchanged; challenger is removed with the empty
    Staging. The move is journaled like every other transition. A repeat with the same
    reason finds the version archived by this operation and changes nothing (changed=False);
    any other non-Staging version is refused.

    expected_production ({"version": N, "run_id": "..."}) is the Production the decision was
    made against. It is compared with the Production the operation is planned against; the
    plan itself re-reads the Registry and refuses any change, so a decision about another
    champion never archives the challenger (InvalidTransition, nothing changed).
    """
    client = _client(client)
    version = int(version)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Specify the reason of the archive decision")
    _recover(client, name)
    mv = client.get_model_version(name, str(version))
    versions = _versions(client, name)
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    last = max(history(mv), key=lambda e: e["seq"], default=None)
    if (mv.current_stage == ARCHIVED and last and last["op"] == "ab_rejected"
            and mv.tags.get("archive_basis") == reason):
        _verify(client, name, _number(production), _number(staging))
        return dict(version=version, production=_number(production), changed=False)
    if mv.current_stage != STAGING:
        raise InvalidTransition(f"Version {version} is {mv.current_stage}; only the Staging "
                                "version can be archived by an A/B decision")
    if production is None:
        raise RegistryError("No Production version: nothing would serve after archiving")
    prod = int(production.version)
    if expected_production is not None and (
            prod != int(expected_production["version"])
            or production.run_id != expected_production["run_id"]):
        raise InvalidTransition(
            f"Production is version {prod} (run {production.run_id}), the decision was made "
            f"against version {expected_production['version']} (run "
            f"{expected_production['run_id']}); version {version} stays in Staging")
    _verify(client, name, prod, version)
    intent = _plan(client, name, op="archive", expected=_context(versions),
                   transition=dict(version=version, stage=ARCHIVED, archive=False),
                   after=dict(production=prod, staging=None),
                   events=[{"version": version, "from": STAGING, "to": ARCHIVED,
                            "op": "ab_rejected", "reason": reason}],
                   tags={version: {"archive_basis": reason, "archived_at": _now()}},
                   result=dict(version=version, production=prod, changed=True))
    return _execute(client, name, intent)


def _last_exit(mv) -> dict | None:
    last = max(history(mv), key=lambda e: e["seq"], default=None)
    if last and last["op"] == "replaced_in_production" and last["from"] == PRODUCTION:
        return last
    return None


def _acknowledge(client, name):
    """Compatibility for interactive rollback without a caller-supplied key."""
    try:
        client.set_registered_model_tag(name, UNCONFIRMED, "{}")
    except evaluation.TRANSIENT:
        if client.get_registered_model(name).tags.get(UNCONFIRMED) != "{}":
            raise


def _resumed(record):
    result = dict(record["result"], resumed=True)
    if record.get("status") == "completed_with_conflict":
        result["context_changed"] = True
    return result


def _rollback_current(client, name, receipt):
    if receipt["status"] not in ("completed", "completed_with_conflict", "applied_superseded"):
        raise OperationUnknown(f"Unverified rollback receipt {receipt['id']}")
    version = receipt["result"]["version"]
    target = client.get_model_version(name, str(version))
    events = history(target)
    if not any(e["seq"] == receipt["seq"] and e["op"] == "rollback" and e["to"] == PRODUCTION
               for e in events):
        raise OperationUnknown(f"Missing rollback history for {receipt['id']}")
    return (receipt["status"] != "applied_superseded" and target.current_stage == PRODUCTION
            and max(e["seq"] for e in events) == receipt["seq"])


@_mlflow_errors
def acknowledge_rollback(operation: str, *, name: str = MODEL_NAME, client=None) -> dict:
    """Explicitly acknowledge a superseded unkeyed receipt, without starting a rollback."""
    client = _client(client)
    tags = _model_tags(client, name) or {}
    receipt = json.loads(tags.get(UNCONFIRMED, "{}"))
    if not operation or receipt.get("id") != operation or PENDING in tags:
        raise OperationConflict("Expected the stale unkeyed receipt ID and no pending plan")
    current = _check_current(client, name)
    if _rollback_current(client, name, receipt):
        raise RegistryStateError("Rollback is still current. Retry it without a key")
    client.set_registered_model_tag(name, "rollback_acknowledged", _dump(receipt))
    _acknowledge(client, name)
    return dict(acknowledged=operation, actual=current)


def _rollback_result(client, name, receipt, operation_id):
    """A replay may acknowledge only the same actual transition, never choose another."""
    if receipt["status"] == "discarded":
        if not operation_id:
            _acknowledge(client, name)
        raise OperationDiscarded(f"Rollback {receipt['id']} discarded after registry change")
    result = receipt["result"]
    current = _context(_versions(client, name))
    if not _rollback_current(client, name, receipt):
        hint = "" if operation_id else " Inspect and call acknowledge_rollback with this ID."
        raise OperationSuperseded(f"Completed rollback {receipt['id']} superseded: {current}.{hint}")
    _verify(client, name, result["version"], current["staging"], [result["version"]])
    if not operation_id:
        _acknowledge(client, name)
    return _resumed(receipt)


@_mlflow_errors
def rollback(*, reason: str = "not specified", name: str = MODEL_NAME, client=None,
             operation_id: str | None = None) -> dict:
    """Return the most recently archived former Production version to Production.

    Only versions whose last exit from Production was a replacement are eligible:
    rejected candidates never were in Production, and a version removed by a rollback is
    not restored by the next one, so repeated rollbacks walk further back in history.
    For automatic retries supply the same operation_id, including after process restart.
    A new key means a new request. An unkeyed call after acknowledgement is a new intent.
    """
    client = _client(client)
    _check_key(operation_id, "rollback")
    tags = _model_tags(client, name) or {}
    pending = json.loads(tags.get(PENDING, "{}"))
    review = json.loads(tags.get(REVIEW, "{}"))
    if (pending and pending.get("operation_id") != operation_id
            and review.get("id") == pending["id"] and review.get("status") == "unknown"):
        # A new key is a new decision, never a way around an unresolved request.
        raise OperationUnknown(f"Operation {pending['id']} is unresolved. Use resolve_unknown")
    if pending.get("op") == "rollback" and pending.get("operation_id") != operation_id:
        raise RegistryStateError("Another rollback is pending. Recover it first")
    receipt = json.loads(tags.get(_receipt_key(operation_id), "{}"))
    if receipt and pending and pending.get("id") != receipt["id"]:
        raise OperationConflict("A different plan is pending. Inspect it before retrying")
    if operation_id:
        if (pending.get("op") == "rollback" and _intent_reason(pending) != reason
                or receipt and receipt.get("reason_sha256") != _reason_hash(reason)):
            raise OperationConflict("Rollback key has different or unverifiable reason")
    recovered = _recover(client, name)
    if recovered and recovered.get("status") == "applied_superseded":
        raise OperationSuperseded(f"Transition {recovered['id']} superseded: {recovered['actual']}")
    if recovered and recovered["op"] == "rollback" and recovered.get("discarded") and operation_id:
        raise OperationDiscarded(f"Rollback {recovered['id']} discarded after registry change")
    saved = (_model_tags(client, name) or {}).get(_receipt_key(operation_id))
    if saved and saved != "{}":
        return _rollback_result(client, name, json.loads(saved), operation_id)
    if recovered and recovered["op"] == "rollback":
        raise OperationUnknown("Missing rollback receipt after recovery")
    versions = _versions(client, name)
    production, staging = _single(versions, PRODUCTION), _single(versions, STAGING)
    if production is None:
        raise NoRollbackTarget("No Production version to roll back from")
    eligible = []
    for mv in versions:
        last = _last_exit(mv) if mv.current_stage == ARCHIVED else None
        if last is not None:
            eligible.append((last["seq"], mv))
    if not eligible:
        raise NoRollbackTarget("No archived former Production version is eligible")
    target = int(max(eligible, key=lambda item: item[0])[1].version)
    current = int(production.version)
    intent = _plan(client, name, op="rollback", expected=_context(versions),
                   transition=dict(version=target, stage=PRODUCTION, archive=True),
                   after=dict(production=target, staging=_number(staging)),
                   events=[{"version": target, "from": ARCHIVED, "to": PRODUCTION,
                            "op": "rollback", "reason": reason},
                           {"version": current, "from": PRODUCTION, "to": ARCHIVED,
                            "op": "rollback", "reason": f"rolled back to version {target}"}],
                   tags={target: {"promotion_basis": f"rollback: {reason}",
                                  "promoted_at": _now()}},
                   result=dict(version=target, previous_production=current),
                   operation_id=operation_id)
    result = _execute(client, name, intent)
    if not operation_id:
        _acknowledge(client, name)
    return result
