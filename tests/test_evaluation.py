"""Tests for locked evaluation metrics, robustness drops, failure logging, and registry auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data import get_train_val
from src.evaluate import evaluate_model, evaluate_predictions, evaluate_robustness
from src.models import LogisticBaselineClassifier
from src.registry import PROJECT_ROOT, append_run, audit_registry, load_registry
from src.train import run_experiment


def test_evaluate_predictions_math_and_confusion_matrix() -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 0, 1, 2], dtype=np.int64)
    y_proba = np.full((6, 10), 0.01, dtype=np.float64)
    for i, pred in enumerate(y_pred):
        y_proba[i, pred] = 0.91

    res = evaluate_predictions(y_true, y_pred, y_proba)
    assert res["metrics"]["accuracy"] == pytest.approx(5 / 6, abs=1e-5)
    cm = np.asarray(res["confusion_matrix"])
    assert cm.shape == (10, 10)
    assert int(cm.sum()) == len(y_true)
    assert cm[2, 1] == 1


def test_evaluate_model_and_robustness() -> None:
    split = get_train_val()
    model = LogisticBaselineClassifier(seed=42).fit(split.X_train, split.y_train)
    ev = evaluate_model(model, split.X_val, split.y_val, sample_indices=split.val_idx, latency_repeats=3)
    assert 0.9 <= ev["metrics"]["accuracy"] <= 1.0
    assert ev["inference_latency_ms_per_sample"] > 0.0
    assert ev["num_samples"] == len(split.y_val)
    assert ev["num_errors"] == len(split.y_val) - int(np.trace(ev["confusion_matrix"]))

    rob = evaluate_robustness(model, split.X_val, split.y_val)
    assert "clean" in rob
    assert rob["clean"]["accuracy_drop_pp"] == 0.0
    assert "gaussian_noise_heavy" in rob
    expected_drop = round((rob["clean"]["accuracy"] - rob["gaussian_noise_heavy"]["accuracy"]) * 100.0, 2)
    assert rob["gaussian_noise_heavy"]["accuracy_drop_pp"] == pytest.approx(expected_drop, abs=1e-6)


def test_end_to_end_run_failure_logging_and_audit(tmp_path: Path) -> None:
    reg_path = tmp_path / "experiments" / "registry.jsonl"
    art_dir = tmp_path / "artifacts"

    # 1. Valid completed run
    rec_ok = run_experiment(
        PROJECT_ROOT / "configs" / "baseline.yaml",
        with_robustness=True,
        registry_path=reg_path,
        artifacts_root=art_dir,
        root=PROJECT_ROOT,
    )
    assert rec_ok["status"] == "completed"

    # 2. Budget-exceeded run must still be logged without deleting run 1
    bad_cfg = tmp_path / "tiny_budget.yaml"
    bad_cfg.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "budget_fail_mlp",
                "model_type": "mlp",
                "seed": 42,
                "compute_budget_seconds": 1e-7,
                "hypothesis": "Intentional compute-budget failure test.",
                "hyperparameters": {"hidden_dims": [64, 32], "epochs": 20},
                "augmentation": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    rec_fail = run_experiment(
        bad_cfg,
        with_robustness=False,
        registry_path=reg_path,
        artifacts_root=art_dir,
        root=PROJECT_ROOT,
    )
    assert rec_fail["status"] == "budget_exceeded"
    assert len(load_registry(reg_path)) == 2

    # Audit should pass (completed run valid, failure honestly recorded, test untouched)
    audit = audit_registry(registry_path=reg_path, root=PROJECT_ROOT)
    assert audit["passed"] is True
    assert audit["status_counts"] == {"completed": 1, "budget_exceeded": 1}

    # Injecting an unauthorized test-set run must cause audit to FAIL
    tampered = dict(rec_ok)
    tampered["run_id"] = "tampered_test_eval"
    tampered["split_evaluated"] = "test"
    append_run(tampered, registry_path=reg_path)
    audit_after = audit_registry(registry_path=reg_path, root=PROJECT_ROOT)
    assert audit_after["passed"] is False
    failed_checks = {c["name"] for c in audit_after["checks"] if not c["passed"]}
    assert "heldout_test_untouched" in failed_checks


def test_cli_blocks_unconfirmed_test_eval(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="--confirm-test-eval"):
        run_experiment(
            PROJECT_ROOT / "configs" / "baseline.yaml",
            split_name="test",
            confirm_test_eval=False,
            registry_path=tmp_path / "registry.jsonl",
            artifacts_root=tmp_path / "artifacts",
        )
