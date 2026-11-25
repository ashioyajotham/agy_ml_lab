"""Model registry and factory helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models.base import BaseDigitClassifier, ComputeBudgetExceededError
from src.models.logistic import LogisticBaselineClassifier
from src.models.mlp import PyTorchMLPClassifier
from src.models.random_forest import RandomForestDigitClassifier

MODEL_CLASSES: dict[str, type[BaseDigitClassifier]] = {
    "logistic": LogisticBaselineClassifier,
    "random_forest": RandomForestDigitClassifier,
    "mlp": PyTorchMLPClassifier,
}


def build_model(
    model_type: str,
    params: dict[str, Any],
    *,
    seed: int = 42,
    augmentation: dict[str, Any] | None = None,
) -> BaseDigitClassifier:
    """Instantiate a classifier by `model_type` with validated parameters."""
    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Supported: {sorted(MODEL_CLASSES.keys())}"
        )
    cls = MODEL_CLASSES[model_type]
    kwargs = dict(params or {})
    kwargs["seed"] = int(seed)
    if model_type == "mlp" and augmentation is not None:
        kwargs["augmentation"] = dict(augmentation)
    return cls(**kwargs)


def load_saved_model(path: Path, model_type: str) -> BaseDigitClassifier:
    """Load a persisted classifier artifact from disk."""
    if model_type not in MODEL_CLASSES:
        raise ValueError(f"Unknown model_type {model_type!r}")
    return MODEL_CLASSES[model_type].load(Path(path))


__all__ = [
    "BaseDigitClassifier",
    "ComputeBudgetExceededError",
    "LogisticBaselineClassifier",
    "PyTorchMLPClassifier",
    "RandomForestDigitClassifier",
    "MODEL_CLASSES",
    "build_model",
    "load_saved_model",
]
