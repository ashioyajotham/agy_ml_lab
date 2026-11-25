"""Deterministic Random Forest classifier for handwritten digits."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseDigitClassifier, ComputeBudgetExceededError


class RandomForestDigitClassifier(BaseDigitClassifier):
    """Non-linear tree ensemble baseline challenger with deterministic single-thread execution."""

    model_type = "random_forest"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: str | float = "sqrt",
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = int(seed)
        self._clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.seed,
            n_jobs=1,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        compute_budget_seconds: float | None = None,
    ) -> RandomForestDigitClassifier:
        start = time.perf_counter()
        self._clf.fit(np.asarray(X_train, dtype=np.float64), np.asarray(y_train, dtype=np.int64))
        elapsed = time.perf_counter() - start
        if compute_budget_seconds is not None and elapsed > compute_budget_seconds:
            raise ComputeBudgetExceededError(
                f"Random forest training took {elapsed:.3f}s, exceeding budget of {compute_budget_seconds:.2f}s."
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._clf.predict(np.asarray(X, dtype=np.float64)), dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self._clf.predict_proba(np.asarray(X, dtype=np.float64)),
            dtype=np.float64,
        )

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "seed": self.seed,
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_type,
                "params": self.get_params(),
                "clf": self._clf,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> RandomForestDigitClassifier:
        payload = joblib.load(Path(path))
        instance = cls(**payload["params"])
        instance._clf = payload["clf"]
        return instance
