"""Deterministic dataset loading and fixed stratified splits for Antigravity ML Lab.

This module is part of the locked evaluation protocol. Modifying the split logic,
seed, or test-set guard changes the canonical `split_fingerprint` and invalidates
comparisons with previously registered experiments.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SPLIT_SEED: int = 42
TRAIN_FRACTION: float = 0.60
VAL_FRACTION: float = 0.20
TEST_FRACTION: float = 0.20
NUM_CLASSES: int = 10
IMAGE_SHAPE: tuple[int, int] = (8, 8)
PIXEL_MIN: float = 0.0
PIXEL_MAX: float = 16.0


@dataclass(frozen=True)
class TrainValSplit:
    """Safe dataset container exposing only training and validation splits."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    split_fingerprint: str
    seed: int = SPLIT_SEED


@dataclass(frozen=True)
class HeldoutTestSplit:
    """Locked held-out test split, accessible only with explicit confirmation."""

    X_test: np.ndarray
    y_test: np.ndarray
    test_idx: np.ndarray
    split_fingerprint: str
    seed: int = SPLIT_SEED


def _compute_split_fingerprint(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over all split index arrays."""
    hasher = hashlib.sha256()
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        hasher.update(name.encode("utf-8"))
        hasher.update(np.asarray(idx, dtype=np.int64).tobytes())
    return f"sha256:{hasher.hexdigest()}"


@lru_cache(maxsize=1)
def _load_canonical_splits() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    str,
]:
    """Load scikit-learn Digits and compute immutable stratified 60/20/20 indices."""
    digits = load_digits()
    X = np.asarray(digits.data, dtype=np.float64)
    y = np.asarray(digits.target, dtype=np.int64)
    indices = np.arange(len(y), dtype=np.int64)

    train_idx, temp_idx = train_test_split(
        indices,
        train_size=TRAIN_FRACTION,
        stratify=y,
        random_state=SPLIT_SEED,
    )

    val_relative = VAL_FRACTION / (VAL_FRACTION + TEST_FRACTION)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_relative,
        stratify=y[temp_idx],
        random_state=SPLIT_SEED,
    )

    # Sort indices for canonical ordering while preserving exact split membership
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    # Verify strict disjointness and complete coverage
    assert len(set(train_idx) & set(val_idx)) == 0, "Train/val index overlap detected"
    assert len(set(train_idx) & set(test_idx)) == 0, "Train/test index overlap detected"
    assert len(set(val_idx) & set(test_idx)) == 0, "Val/test index overlap detected"
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(y)

    fingerprint = _compute_split_fingerprint(train_idx, val_idx, test_idx)

    X.setflags(write=False)
    y.setflags(write=False)
    train_idx.setflags(write=False)
    val_idx.setflags(write=False)
    test_idx.setflags(write=False)

    return X, y, train_idx, val_idx, test_idx, fingerprint


def get_split_fingerprint() -> str:
    """Return the canonical SHA-256 fingerprint of the dataset split."""
    _, _, _, _, _, fingerprint = _load_canonical_splits()
    return fingerprint


def get_train_val() -> TrainValSplit:
    """Return defensive copies of the training and validation splits.

    The held-out test set is intentionally omitted from this API to prevent
    accidental tuning or leakage during iterative experimentation.
    """
    X, y, train_idx, val_idx, _, fingerprint = _load_canonical_splits()
    return TrainValSplit(
        X_train=X[train_idx].copy(),
        y_train=y[train_idx].copy(),
        X_val=X[val_idx].copy(),
        y_val=y[val_idx].copy(),
        train_idx=train_idx.copy(),
        val_idx=val_idx.copy(),
        split_fingerprint=fingerprint,
        seed=SPLIT_SEED,
    )


def get_heldout_test(*, confirm: bool = False) -> HeldoutTestSplit:
    """Return defensive copies of the held-out test split.

    Requires explicit `confirm=True` to guard against unauthorized test-set
    evaluation during model selection or hyperparameter tuning.
    """
    if not confirm:
        raise PermissionError(
            "Held-out test set is locked by the research protocol. "
            "Evaluate on the validation split during experimentation, or pass "
            "confirm=True only for final, human-approved verification."
        )
    X, y, _, _, test_idx, fingerprint = _load_canonical_splits()
    return HeldoutTestSplit(
        X_test=X[test_idx].copy(),
        y_test=y[test_idx].copy(),
        test_idx=test_idx.copy(),
        split_fingerprint=fingerprint,
        seed=SPLIT_SEED,
    )


def get_split_metadata() -> dict[str, Any]:
    """Return summary metadata (counts, class balance, fingerprint) without exposing test features."""
    X, y, train_idx, val_idx, test_idx, fingerprint = _load_canonical_splits()
    return {
        "dataset": "sklearn.datasets.load_digits",
        "total_samples": int(len(y)),
        "num_features": int(X.shape[1]),
        "image_shape": list(IMAGE_SHAPE),
        "num_classes": NUM_CLASSES,
        "seed": SPLIT_SEED,
        "split_fingerprint": fingerprint,
        "splits": {
            "train": {
                "count": int(len(train_idx)),
                "fraction": round(len(train_idx) / len(y), 4),
                "class_counts": {int(c): int(n) for c, n in zip(*np.unique(y[train_idx], return_counts=True), strict=True)},
            },
            "val": {
                "count": int(len(val_idx)),
                "fraction": round(len(val_idx) / len(y), 4),
                "class_counts": {int(c): int(n) for c, n in zip(*np.unique(y[val_idx], return_counts=True), strict=True)},
            },
            "test": {
                "count": int(len(test_idx)),
                "fraction": round(len(test_idx) / len(y), 4),
                "class_counts": {int(c): int(n) for c, n in zip(*np.unique(y[test_idx], return_counts=True), strict=True)},
            },
        },
    }
