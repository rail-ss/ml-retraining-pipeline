"""Command line access to the registry lifecycle. Every command prints one JSON object."""

import argparse
import json
import logging

from src import registry


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(prog="python -m src.registry", description=__doc__)
    parser.add_argument("--name", default=registry.MODEL_NAME, help="registered model name")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="versions per stage and aliases")
    commands.add_parser("recover", help="complete or discard an interrupted operation")
    ack = commands.add_parser("ack-rollback", help="acknowledge a superseded unkeyed rollback")
    ack.add_argument("operation", help="internal ID from OperationSuperseded")
    resolve = commands.add_parser("resolve", help="attest the outcome of an unknown operation")
    resolve.add_argument("operation", help="internal ID from OperationUnknown")
    resolve.add_argument("--applied", required=True, choices=["yes", "no"],
                         help="whether independent evidence shows the request was executed")
    resolve.add_argument("--evidence", required=True, help="short reference, no secrets")
    commands.add_parser("register", help="register a finished run").add_argument("run_id")
    commands.add_parser("init", help="make model A the Production baseline").add_argument("run_id")
    gate = commands.add_parser("gate", help="quality gate for a registered version")
    gate.add_argument("version", type=int)
    gate.add_argument("report", help="reports/drift_YYYY-MM-DD.json of the evaluated data")
    gate.add_argument("--data-version", help="expected dataset version of the report")
    promote = commands.add_parser("promote", help="Staging -> Production after an A/B test")
    promote.add_argument("version", type=int)
    promote.add_argument("--reason", required=True)
    promote.add_argument("--operation-id", help="same ID for every retry of one decision")
    archive = commands.add_parser("archive", help="Staging -> Archived after an A/B test")
    archive.add_argument("version", type=int)
    archive.add_argument("--reason", required=True)
    back = commands.add_parser("rollback", help="restore the previous Production version")
    back.add_argument("--reason", required=True)
    back.add_argument("--operation-id", help="reuse the same key for retries")
    cycle = commands.add_parser("cycle", help="retrain on Current, register and gate")
    cycle.add_argument("report")
    cycle.add_argument("run_name")
    cycle.add_argument("--version", help="expected dataset version of the report")
    args = parser.parse_args(argv)
    name = args.name
    if args.command == "status":
        return registry.registry_state(name)
    if args.command == "recover":
        return registry.recover(name)
    if args.command == "ack-rollback":
        return registry.acknowledge_rollback(args.operation, name=name)
    if args.command == "resolve":
        return registry.resolve_unknown(args.operation, applied=args.applied == "yes",
                                        evidence=args.evidence, name=name)
    if args.command == "register":
        return dict(version=registry.register_model(args.run_id, name=name))
    if args.command == "init":
        return dict(version=registry.initialize_baseline(args.run_id, name=name))
    if args.command == "gate":
        return registry.evaluate_candidate(args.version, args.report, name=name,
                                           data_version=args.data_version)
    if args.command == "promote":
        return registry.promote_to_production(args.version, reason=args.reason, name=name,
                                              operation_id=args.operation_id)
    if args.command == "archive":
        return registry.archive_challenger(args.version, reason=args.reason, name=name)
    if args.command == "rollback":
        return registry.rollback(reason=args.reason, name=name, operation_id=args.operation_id)
    return registry.run_cycle(args.report, args.run_name, version=args.version, name=name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(json.dumps(main(), ensure_ascii=False, default=str))
