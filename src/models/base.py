"""Base model interface and budget exception for Antigravity ML Lab."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class ComputeBudgetExceededError(RuntimeError):
    """Raised when a training run exceeds its declared wall-clock compute budget."""


class BaseDigitClassifier(ABC):
    """Shared contract implemented by every classifier in Antigravity ML Lab."""

    model_type: str = "base"

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        compute_budget_seconds: float | None = None,
    ) -> BaseDigitClassifier:
        """Fit preprocessing and model strictly on training data."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return integer class predictions in 0..9."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability matrix of shape `(N, 10)`."""

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return serializable hyperparameter dictionary."""

    @abstractmethod
    def save(self, path: Path) -> Path:
        """Persist trained model artifact to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> BaseDigitClassifier:
        """Load a previously saved model artifact from disk."""
