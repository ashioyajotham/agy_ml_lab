"""Contract, determinism, serialization, and compute-budget tests for all classifiers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data import NUM_CLASSES, get_train_val
from src.models import (
    ComputeBudgetExceededError,
    LogisticBaselineClassifier,
    PyTorchMLPClassifier,
    RandomForestDigitClassifier,
    build_model,
    load_saved_model,
)


@pytest.mark.parametrize(
    ("model_type", "params", "aug"),
    [
        ("logistic", {"C": 1.0, "max_iter": 500}, None),
        ("random_forest", {"n_estimators": 30, "max_depth": 12}, None),
        ("mlp", {"hidden_dims": [32, 16], "epochs": 8, "batch_size": 64}, {"enabled": False}),
        (
            "mlp",
            {"hidden_dims": [32, 16], "epochs": 6, "batch_size": 64},
            {"enabled": True, "copies": 1, "noise_sigma": 1.0, "max_angle_deg": 10.0},
        ),
    ],
)
def test_model_contract_determinism_and_serialization(
    tmp_path: Path,
    model_type: str,
    params: dict,
    aug: dict | None,
) -> None:
    split = get_train_val()

    m1 = build_model(model_type, params, seed=42, augmentation=aug)
    m2 = build_model(model_type, params, seed=42, augmentation=aug)

    m1.fit(split.X_train, split.y_train, compute_budget_seconds=15.0)
    m2.fit(split.X_train, split.y_train, compute_budget_seconds=15.0)

    p1 = m1.predict(split.X_val)
    p2 = m2.predict(split.X_val)
    proba1 = m1.predict_proba(split.X_val)
    proba2 = m2.predict_proba(split.X_val)

    assert p1.shape == (len(split.y_val),)
    assert proba1.shape == (len(split.y_val), NUM_CLASSES)
    np.testing.assert_allclose(proba1.sum(axis=1), 1.0, atol=1e-5)

    # Strict determinism with identical seed
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(proba1, proba2, atol=1e-6)

    # Save & load round-trip
    ext = "pt" if model_type == "mlp" else "joblib"
    saved = m1.save(tmp_path / f"model.{ext}")
    reloaded = load_saved_model(saved, model_type)
    np.testing.assert_array_equal(p1, reloaded.predict(split.X_val))
    np.testing.assert_allclose(proba1, reloaded.predict_proba(split.X_val), atol=1e-6)


def test_compute_budget_enforced_for_mlp() -> None:
    split = get_train_val()
    model = PyTorchMLPClassifier(hidden_dims=[64, 32], epochs=20, seed=42)
    with pytest.raises(ComputeBudgetExceededError):
        model.fit(split.X_train, split.y_train, compute_budget_seconds=1e-7)


def test_invalid_model_type_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model_type"):
        build_model("nonexistent_model", {}, seed=42)


def test_all_registered_models_achieve_sane_accuracy() -> None:
    split = get_train_val()
    for cls, kwargs in (
        (LogisticBaselineClassifier, {"C": 1.0, "seed": 42}),
        (RandomForestDigitClassifier, {"n_estimators": 50, "seed": 42}),
        (PyTorchMLPClassifier, {"hidden_dims": [64, 32], "epochs": 25, "seed": 42}),
    ):
        model = cls(**kwargs).fit(split.X_train, split.y_train, compute_budget_seconds=15.0)
        acc = float(np.mean(model.predict(split.X_val) == split.y_val))
        assert acc >= 0.90, f"{cls.__name__} validation accuracy unexpectedly low: {acc:.3f}"
