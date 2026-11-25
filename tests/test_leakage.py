"""Scientific integrity and data leakage guard tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.data import PIXEL_MAX, PIXEL_MIN, get_heldout_test, get_train_val
from src.models import LogisticBaselineClassifier, PyTorchMLPClassifier
from src.perturbations import (
    apply_combined_shift,
    apply_gaussian_noise,
    apply_intensity_shift,
    apply_occlusion,
    apply_rotation,
    augment_training_set,
)
from src.registry import PROJECT_ROOT, compute_protocol_hash


def test_splits_are_strictly_disjoint() -> None:
    train_val = get_train_val()
    heldout = get_heldout_test(confirm=True)

    train_set = set(train_val.train_idx.tolist())
    val_set = set(train_val.val_idx.tolist())
    test_set = set(heldout.test_idx.tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_scalers_fit_exclusively_on_training_data() -> None:
    split = get_train_val()
    expected_mean = split.X_train.mean(axis=0)
    leaked_mean = np.vstack([split.X_train, split.X_val]).mean(axis=0)

    log_clf = LogisticBaselineClassifier(seed=42).fit(split.X_train, split.y_train)
    np.testing.assert_allclose(log_clf.scaler_.mean_, expected_mean, atol=1e-10)
    assert not np.allclose(log_clf.scaler_.mean_, leaked_mean, atol=1e-6)

    mlp_clf = PyTorchMLPClassifier(
        hidden_dims=[32],
        epochs=3,
        seed=42,
        augmentation={"enabled": True, "copies": 1, "noise_sigma": 1.0},
    ).fit(split.X_train, split.y_train)
    np.testing.assert_allclose(mlp_clf.scaler_.mean_, expected_mean, atol=1e-10)
    assert not np.allclose(mlp_clf.scaler_.mean_, leaked_mean, atol=1e-6)


def test_augmentation_is_train_only_and_preserves_bounds() -> None:
    split = get_train_val()
    X_orig = split.X_train.copy()
    X_aug, y_aug = augment_training_set(
        split.X_train,
        split.y_train,
        {"enabled": True, "copies": 2, "noise_sigma": 1.2, "max_angle_deg": 15.0},
        seed=42,
    )
    # Must not mutate input array
    np.testing.assert_array_equal(split.X_train, X_orig)
    assert len(X_aug) == len(split.X_train) * 3
    assert len(y_aug) == len(split.y_train) * 3
    assert X_aug.min() >= PIXEL_MIN
    assert X_aug.max() <= PIXEL_MAX


def test_perturbations_deterministic_and_bounded() -> None:
    split = get_train_val()
    X = split.X_val[:25]

    for fn, kwargs in (
        (apply_gaussian_noise, {"sigma": 2.0, "seed": 42}),
        (apply_rotation, {"max_angle_deg": 20.0, "seed": 42}),
        (apply_occlusion, {"patch_size": 2, "seed": 42}),
        (apply_combined_shift, {"sigma": 1.5, "max_angle_deg": 18.0, "patch_size": 2, "seed": 42}),
    ):
        a = fn(X, **kwargs)
        b = fn(X, **kwargs)
        np.testing.assert_array_equal(a, b)
        assert a.min() >= PIXEL_MIN
        assert a.max() <= PIXEL_MAX

    shifted = apply_intensity_shift(X, contrast=0.7, brightness=2.0)
    assert shifted.min() >= PIXEL_MIN
    assert shifted.max() <= PIXEL_MAX


def test_protocol_hash_detects_tampering(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "data.py").write_text("SEED = 42\n", encoding="utf-8")
    (src_dir / "evaluate.py").write_text("METRIC = 'accuracy'\n", encoding="utf-8")

    h1 = compute_protocol_hash(tmp_path)
    (src_dir / "evaluate.py").write_text("METRIC = 'f1'\n", encoding="utf-8")
    h2 = compute_protocol_hash(tmp_path)
    assert h1 != h2


def test_antigravity_protocol_guard_hook() -> None:
    hook_script = PROJECT_ROOT / ".agents" / "hooks" / "guard_protocol.py"
    assert hook_script.exists()

    def _invoke(path_str: str) -> dict:
        payload = {
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "t1", "name": "edit_file", "args": {"Path": path_str}},
        }
        proc = subprocess.run(
            [sys.executable, str(hook_script)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout)

    for protected in (
        f"{PROJECT_ROOT}/src/data.py",
        f"{PROJECT_ROOT}/src/evaluate.py",
        f"{PROJECT_ROOT}/tests/test_leakage.py",
        f"{PROJECT_ROOT}/experiments/registry.jsonl",
    ):
        out = _invoke(protected)
        assert out["decision"] == "force_ask", f"Expected force_ask for {protected}, got {out}"

    for editable in (
        f"{PROJECT_ROOT}/configs/new_model.yaml",
        f"{PROJECT_ROOT}/src/models/mlp.py",
    ):
        out = _invoke(editable)
        assert out["decision"] == "allow", f"Expected allow for {editable}, got {out}"
