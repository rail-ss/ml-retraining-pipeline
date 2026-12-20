"""Model Registry lifecycle. Importing this package performs no MLflow requests."""

from src.registry.cycle import run_cycle
from src.registry.evaluation import EvaluationInputError, EvaluationUnavailable, IndependenceError
from src.registry.lifecycle import (
    MODEL_NAME,
    InvalidTransition,
    NoRollbackTarget,
    OperationConflict,
    OperationDiscarded,
    OperationSuperseded,
    OperationUnknown,
    RegistryError,
    RegistryStateError,
    acknowledge_rollback,
    archive_challenger,
    evaluate_candidate,
    initialize_baseline,
    promote_to_production,
    recover,
    register_model,
    registry_state,
    resolve_unknown,
    rollback,
)

__all__ = ["MODEL_NAME", "evaluate_candidate", "initialize_baseline", "promote_to_production",
           "recover", "register_model", "registry_state", "rollback", "run_cycle",
           "acknowledge_rollback", "archive_challenger", "resolve_unknown", "RegistryError",
           "RegistryStateError",
           "OperationDiscarded", "OperationSuperseded", "OperationUnknown", "OperationConflict",
           "InvalidTransition", "NoRollbackTarget", "EvaluationUnavailable", "EvaluationInputError",
           "IndependenceError"]
