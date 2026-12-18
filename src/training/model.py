"""Portable inference contract. Only load trusted local tracking artifacts."""

from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature

from src.data.prepare import CODES, FEATURES
from src.training.data import DTYPES, inputs
from src.training.metrics import probability

PACKAGES = ("mlflow", "pycaret", "scikit-learn", "numpy", "pandas", "scipy", "joblib",
            "category-encoders", "imbalanced-learn", "cloudpickle", "lightgbm",
            "xgboost-cpu", "catboost")


def predict(pipeline, frame, threshold):
    scores = probability(pipeline, inputs(frame))
    return pd.DataFrame({"probability": scores, "prediction": (scores >= threshold).astype("int64")},
                        index=frame.index)


class DefaultModel(mlflow.pyfunc.PythonModel):
    def __init__(self, threshold):
        self.threshold = threshold

    def load_context(self, context):
        self.pipeline = joblib.load(context.artifacts["pipeline"])

    def predict(self, context, model_input):
        return predict(self.pipeline, model_input, self.threshold)


def log_pipeline(exp, pipeline, threshold):
    # Synthetic example, no rows from the training set.
    example = inputs(pd.DataFrame([{**dict.fromkeys(FEATURES, 1), "AGE": 35, "LIMIT_BAL": 50000.5}]))
    output = predict(pipeline, example, threshold)
    schema = dict(features=list(FEATURES), dtypes=DTYPES, threshold=threshold,
                  categories={k: list(v) for k, v in CODES.items()})
    mlflow.log_dict(schema, "schema.json")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # finalize_model already produced a complete pipeline.
        exp.save_model(pipeline, str(root / "pipeline"), model_only=True, verbose=False)
        src = Path(__file__).resolve().parents[1]
        for name in ("data/prepare.py", "data/scenarios.py", "drift/storage.py",
                     "training/model.py", "training/metrics.py", "training/data.py",
                     "training/features.py"):
            target = root / "src" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(src / name, target)
        mlflow.pyfunc.log_model(
            artifact_path="model", python_model=DefaultModel(threshold),
            artifacts={"pipeline": str(root / "pipeline.pkl")}, code_paths=[str(root / "src")],
            signature=infer_signature(example, output), input_example=example,
            pip_requirements=[f"{p}=={version(p)}" for p in PACKAGES], metadata=schema,
        )
