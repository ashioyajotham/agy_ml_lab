"""Logistic Regression baseline classifier with train-only StandardScaler."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseDigitClassifier, ComputeBudgetExceededError


class LogisticBaselineClassifier(BaseDigitClassifier):
    """L2-regularized multinomial logistic regression with isolated preprocessing."""

    model_type = "logistic"

    def __init__(
        self,
        *,
        C: float = 1.0,
        max_iter: int = 1000,
        solver: str = "lbfgs",
        seed: int = 42,
    ) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.solver = str(solver)
        self.seed = int(seed)
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=self.C,
                        max_iter=self.max_iter,
                        solver=self.solver,
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    @property
    def scaler_(self) -> StandardScaler:
        """Expose the train-fitted StandardScaler for leakage verification tests."""
        return self._pipeline.named_steps["scaler"]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        compute_budget_seconds: float | None = None,
    ) -> LogisticBaselineClassifier:
        start = time.perf_counter()
        self._pipeline.fit(np.asarray(X_train, dtype=np.float64), np.asarray(y_train, dtype=np.int64))
        elapsed = time.perf_counter() - start
        if compute_budget_seconds is not None and elapsed > compute_budget_seconds:
            raise ComputeBudgetExceededError(
                f"Logistic regression training took {elapsed:.3f}s, exceeding budget of {compute_budget_seconds:.2f}s."
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._pipeline.predict(np.asarray(X, dtype=np.float64)), dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self._pipeline.predict_proba(np.asarray(X, dtype=np.float64)),
            dtype=np.float64,
        )

    def get_params(self) -> dict[str, Any]:
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "solver": self.solver,
            "seed": self.seed,
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_type,
                "params": self.get_params(),
                "pipeline": self._pipeline,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> LogisticBaselineClassifier:
        payload = joblib.load(Path(path))
        instance = cls(**payload["params"])
        instance._pipeline = payload["pipeline"]
        return instance
