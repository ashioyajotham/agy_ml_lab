"""Deterministic PyTorch MLP classifier with optional train-only augmentation."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data import NUM_CLASSES
from src.models.base import BaseDigitClassifier, ComputeBudgetExceededError
from src.perturbations import augment_training_set


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _build_mlp_network(
    input_dim: int,
    hidden_dims: list[int],
    num_classes: int,
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_dim = input_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, int(h_dim)))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(p=float(dropout)))
        in_dim = int(h_dim)
    layers.append(nn.Linear(in_dim, num_classes))
    return nn.Sequential(*layers)


class PyTorchMLPClassifier(BaseDigitClassifier):
    """Compact deterministic CPU PyTorch MLP with train-only scaling and optional augmentation."""

    model_type = "mlp"

    def __init__(
        self,
        *,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        epochs: int = 60,
        seed: int = 42,
        augmentation: dict[str, Any] | None = None,
    ) -> None:
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.augmentation = dict(augmentation or {"enabled": False})

        self._scaler = StandardScaler()
        self._input_dim = 64
        self._device = torch.device("cpu")
        self._net: nn.Sequential | None = None
        self.training_history_: list[float] = []

    @property
    def scaler_(self) -> StandardScaler:
        """Expose train-fitted StandardScaler for leakage audits."""
        return self._scaler

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        compute_budget_seconds: float | None = None,
    ) -> PyTorchMLPClassifier:
        start = time.perf_counter()
        _seed_everything(self.seed)

        X_raw = np.asarray(X_train, dtype=np.float64)
        y_raw = np.asarray(y_train, dtype=np.int64)
        self._input_dim = X_raw.shape[1]

        # Fit scaler strictly on clean training samples so normalization statistics
        # are never contaminated by validation/test data or synthetic noise.
        self._scaler.fit(X_raw)

        if self.augmentation.get("enabled", False):
            X_fit, y_fit = augment_training_set(X_raw, y_raw, self.augmentation, seed=self.seed)
        else:
            X_fit, y_fit = X_raw, y_raw

        X_scaled = self._scaler.transform(X_fit).astype(np.float32)

        _seed_everything(self.seed)
        self._net = _build_mlp_network(
            input_dim=self._input_dim,
            hidden_dims=self.hidden_dims,
            num_classes=NUM_CLASSES,
            dropout=self.dropout,
        ).to(self._device)

        dataset = TensorDataset(
            torch.from_numpy(X_scaled),
            torch.from_numpy(y_fit.astype(np.int64)),
        )
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        optimizer = torch.optim.AdamW(
            self._net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        self._net.train()
        self.training_history_ = []
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            n_seen = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self._net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(yb)
                n_seen += len(yb)
            self.training_history_.append(epoch_loss / max(n_seen, 1))

            elapsed = time.perf_counter() - start
            if compute_budget_seconds is not None and elapsed > compute_budget_seconds:
                raise ComputeBudgetExceededError(
                    f"PyTorch MLP exceeded compute budget ({elapsed:.2f}s > {compute_budget_seconds:.2f}s) "
                    f"at epoch {epoch + 1}/{self.epochs}."
                )

        self._net.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("PyTorchMLPClassifier must be fit before calling predict_proba.")
        self._net.eval()
        X_scaled = self._scaler.transform(np.asarray(X, dtype=np.float64)).astype(np.float32)
        with torch.no_grad():
            logits = self._net(torch.from_numpy(X_scaled))
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1).astype(np.int64)

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "seed": self.seed,
            "augmentation": dict(self.augmentation),
        }

    def save(self, path: Path) -> Path:
        if self._net is None:
            raise RuntimeError("Cannot save an unfitted PyTorchMLPClassifier.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "params": self.get_params(),
            "input_dim": self._input_dim,
            "state_dict": self._net.state_dict(),
            "scaler_mean": self._scaler.mean_.tolist(),
            "scaler_scale": self._scaler.scale_.tolist(),
            "scaler_var": self._scaler.var_.tolist(),
            "scaler_n_samples_seen": int(self._scaler.n_samples_seen_),
            "training_history": self.training_history_,
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: Path) -> PyTorchMLPClassifier:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        instance = cls(**payload["params"])
        instance._input_dim = int(payload["input_dim"])
        instance._scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
        instance._scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
        instance._scaler.var_ = np.asarray(payload["scaler_var"], dtype=np.float64)
        instance._scaler.n_samples_seen_ = int(payload["scaler_n_samples_seen"])
        instance._scaler.n_features_in_ = instance._input_dim
        instance._net = _build_mlp_network(
            input_dim=instance._input_dim,
            hidden_dims=instance.hidden_dims,
            num_classes=NUM_CLASSES,
            dropout=instance.dropout,
        )
        instance._net.load_state_dict(payload["state_dict"])
        instance._net.eval()
        instance.training_history_ = list(payload.get("training_history") or [])
        return instance
