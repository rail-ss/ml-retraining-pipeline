"""Flask A/B router: model A is Production, model B is Staging.

Endpoints: POST /predict, GET /health, GET and POST /config, GET /stats, POST /reload.
Errors are JSON objects with the field `error`. The service keeps its state in one
process: run it with a single worker.
"""

import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from flask import Flask, jsonify, request
from mlflow import MlflowClient
from werkzeug.exceptions import HTTPException

from src.data.prepare import FEATURES
from src.registry.lifecycle import MODEL_NAME
from src.router import routing
from src.router.journal import (ConfigStore, JournalError, JournalUncertain, JournalWriteError,
                                RequestLog, now)
from src.router.models import load_models, pyfunc_loader
from src.router.schema import InvalidRequest, parse_predict

log = logging.getLogger(__name__)

DEFAULT_SALT = "credit-default-ab-v1"


@dataclass(frozen=True)
class Settings:
    tracking_uri: str
    salt: str = DEFAULT_SALT
    traffic_b: float = 0.5
    log_dir: Path = Path("logs")
    model_name: str = MODEL_NAME

    def __post_init__(self):
        routing.check_name(self.salt, "AB_SALT")
        object.__setattr__(self, "traffic_b", routing.traffic_share(self.traffic_b))

    @classmethod
    def from_env(cls) -> "Settings":
        share = os.environ.get("MODEL_B_TRAFFIC_SHARE", "0.5")
        try:
            value = float(share)
        except ValueError:
            raise ValueError(f"MODEL_B_TRAFFIC_SHARE={share!r} is not a number") from None
        return cls(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
                   salt=os.environ.get("AB_SALT", DEFAULT_SALT), traffic_b=value,
                   log_dir=Path(os.environ.get("AB_LOG_DIR", "logs")),
                   model_name=os.environ.get("AB_MODEL_NAME", MODEL_NAME))


class Unavailable(RuntimeError):
    """The service cannot answer this request now (HTTP 503)."""


class Router:
    def __init__(self, settings: Settings, client, loader):
        self.settings, self.client, self.loader = settings, client, loader
        self.lock = threading.Lock()
        self.traffic_b = settings.traffic_b
        self.models = self.config = self.load_error = self.loaded_at = None
        try:
            self.configs = ConfigStore(settings.log_dir / "ab_configs.jsonl")
            self.log = RequestLog(settings.log_dir / "ab_requests.csv")
            self.journal_error = None
        except (JournalError, OSError) as exc:
            log.error("Journal unusable: %s", exc)
            self.journal_error = str(exc)

    # State -----------------------------------------------------------------------------
    def snapshot(self):
        with self.lock:
            return self.models, self.config

    def journal_problem(self) -> str | None:
        """Why the journals cannot be written, or None."""
        if self.journal_error:
            return self.journal_error
        return self.configs.broken or self.log.broken

    def ready_state(self):
        problem = self.journal_problem()
        if problem:
            raise Unavailable(f"The journals cannot be used: {problem}")
        models, config = self.snapshot()
        if models is None:
            raise Unavailable("No Production model is loaded" +
                              (f": {self.load_error}" if self.load_error else ""))
        return models, config

    def reload(self, reason: str) -> tuple[bool, str | None]:
        """Load Production and Staging. On failure the models served so far stay.

        New models become active together with their configuration and only after that
        configuration is on disk, so every answer and log line names the models that made it.
        """
        try:
            models = load_models(self.client, self.loader, self.settings.model_name)
        except Exception as exc:  # MLflow, network, artifacts or model contract
            log.exception("Model loading failed")
            with self.lock:
                self.load_error = f"{type(exc).__name__}: {exc}"
            return False, self.load_error
        with self.lock:
            if self.journal_error is None:
                try:
                    config, _ = self.configs.apply(
                        salt=self.settings.salt, traffic_b=self.traffic_b, models=models,
                        reason=reason)
                except JournalError as exc:
                    log.error("Configuration not saved, models not switched: %s", exc)
                    self.load_error = (f"The configuration of the loaded models was not saved; "
                                       f"the previous models and configuration stay: {exc}")
                    return False, self.load_error
                self.config = config
            # The journal unusable at start: models are shown in /health, predictions stay refused.
            self.models, self.load_error, self.loaded_at = models, None, now()
        log.info("Models loaded: A=%s B=%s", models.a.version,
                 None if models.b is None else models.b.version)
        return True, None

    def set_share(self, value) -> tuple[dict, bool]:
        share = routing.traffic_share(value)
        with self.lock:
            problem = self.journal_problem()
            if problem:
                raise Unavailable(f"The journals cannot be used: {problem}")
            if self.models is None:
                raise Unavailable("No configuration can be applied before models are loaded")
            # Raises before any change if the version is not saved: the share stays as it was
            # and is never applied later by a reload.
            config, changed = self.configs.apply(
                salt=self.settings.salt, traffic_b=share, models=self.models, reason="config")
            self.traffic_b, self.config = share, config
            return config, changed

    def health(self) -> dict:
        models, config = self.snapshot()
        described = {"A": None, "B": None}
        if models is not None:
            described = {"A": models.a.describe(),
                         "B": None if models.b is None else models.b.describe()}
        problem = self.journal_problem()
        return dict(status="ok", ready=models is not None and not problem,
                    mode="unavailable" if models is None else models.mode,
                    config_version=None if config is None else config["config_version"],
                    models=described, loaded_at=self.loaded_at,
                    error=problem or self.load_error,
                    warnings=[] if models is None else list(models.warnings))

    def config_view(self) -> dict:
        models, config = self.snapshot()
        if config is None:
            return dict(config_version=None, salt=self.settings.salt, traffic_b=self.traffic_b,
                        effective_traffic_b=None, mode="unavailable", model_a=None, model_b=None)
        return dict(config)

    # Prediction ------------------------------------------------------------------------
    def predict(self, body) -> dict:
        started = perf_counter()
        parsed = parse_predict(body)
        models, config = self.ready_state()
        user_bucket = routing.bucket(config["salt"], parsed.user_id)
        variant = routing.choose(user_bucket, config["effective_traffic_b"])
        model = models.a if variant == "A" else models.b
        try:
            probability, prediction = model.predict(parsed.features)
        except Exception as exc:  # never answer for a failed model with the other one
            log.exception("Model %s failed", variant)
            raise Unavailable(f"Model {variant} (version {model.version}) failed: {exc}") from exc
        request_id = uuid4().hex
        features = {k: parsed.features[k].iloc[0].item() for k in FEATURES}
        record = dict(timestamp=now(), request_id=request_id,
                      config_version=config["config_version"], user_id=parsed.user_id,
                      bucket=user_bucket, variant=variant, model_name=model.name,
                      model_version=model.version, model_run_id=model.run_id,
                      threshold=model.threshold, **features, SEX=parsed.sex, score=probability,
                      prediction=prediction,
                      latency_ms=round((perf_counter() - started) * 1000, 3))
        self.log.append(record)  # the answer is sent only for a logged request
        return dict(request_id=request_id, user_id=parsed.user_id, variant=variant,
                    model_name=model.name, model_version=model.version,
                    probability=probability, prediction=prediction, threshold=model.threshold,
                    config_version=config["config_version"], mode=config["mode"])

    def stats(self, version: int | None) -> dict:
        problem = self.journal_problem()
        if problem:
            raise Unavailable(f"The journals cannot be used: {problem}")
        _, current = self.snapshot()
        if version is None:
            if current is None:
                return dict(config_version=None, config=None, requests=0,
                            variants={k: dict(requests=0, users=0, share=None) for k in "AB"},
                            requests_by_config={})
            version = current["config_version"]
        config = self.configs.get(version)
        if config is None:
            raise LookupError(f"Unknown config_version {version}")
        return dict(config_version=version, current=current is not None and
                    version == current["config_version"], config=config,
                    expected_share_b=config["effective_traffic_b"], mode=config["mode"],
                    **self.log.stats(version))


def _error(status: int, message: str):
    return jsonify(error=message), status


def create_app(settings: Settings | None = None, *, client=None, loader=None) -> Flask:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = settings or Settings.from_env()
    client = client or MlflowClient(settings.tracking_uri, registry_uri=settings.tracking_uri)
    loader = loader or pyfunc_loader(settings.tracking_uri)
    router = Router(settings, client, loader)
    router.reload("start")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    app.extensions["ab_router"] = router

    def body():
        data = request.get_json(silent=True)
        if data is None:
            raise InvalidRequest("The body must be a JSON object (Content-Type: application/json)")
        return data

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return _error(exc.code, exc.description)

    @app.errorhandler(InvalidRequest)
    def invalid(exc):
        return _error(400, str(exc))

    @app.errorhandler(Unavailable)
    def unavailable(exc):
        return _error(503, str(exc))

    @app.errorhandler(JournalWriteError)
    def not_written(exc):
        # Nothing of the write is left in the file; the state of the service is unchanged.
        return _error(500, f"Not saved, nothing was changed: {exc}")

    @app.errorhandler(JournalUncertain)
    def uncertain(exc):
        return _error(503, f"The journals cannot be used: {exc}")

    @app.errorhandler(Exception)
    def failure(exc):
        log.exception("Unhandled error")
        return _error(500, f"Internal error, the request was not completed: {type(exc).__name__}")

    @app.get("/health")
    def health():
        return router.health()

    @app.post("/predict")
    def predict():
        return router.predict(body())

    @app.get("/config")
    def get_config():
        return router.config_view()

    @app.post("/config")
    def post_config():
        data = body()
        if not isinstance(data, dict) or set(data) != {"traffic_b"}:
            raise InvalidRequest('Expected exactly {"traffic_b": <0..1 in steps of 0.01>}')
        try:
            config, changed = router.set_share(data["traffic_b"])
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        return dict(config, changed=changed)

    @app.get("/stats")
    def stats():
        raw = request.args.get("config_version")
        version = None
        if raw is not None:
            # ASCII digits only: str.isdigit() also accepts characters such as '²'.
            if not re.fullmatch(r"[1-9][0-9]{0,8}", raw):
                raise InvalidRequest("config_version must be a positive integer")
            version = int(raw)
        try:
            return router.stats(version)
        except LookupError as exc:
            return _error(404, str(exc))

    @app.post("/reload")
    def reload():
        ok, error = router.reload("reload")
        state = router.health()
        if not ok:
            # The models loaded before stay in service; their versions are in `models`.
            return jsonify(dict(state, reloaded=False, error=error)), 503
        return dict(state, reloaded=True)

    return app
