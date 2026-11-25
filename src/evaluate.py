"""Locked evaluation protocol and robustness assessment for Antigravity ML Lab.

This module is part of the locked evaluation protocol hashed into every experiment's
`eval_protocol_hash`. Do not modify metrics or evaluation logic without human approval.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from src.data import NUM_CLASSES, get_train_val
from src.models import BaseDigitClassifier, load_saved_model
from src.perturbations import DEFAULT_ROBUSTNESS_CONFIG, apply_condition, load_robustness_suite
from src.registry import DEFAULT_REGISTRY_PATH, PROJECT_ROOT, load_registry


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute canonical classification metrics and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    labels = list(range(NUM_CLASSES))

    # Guard against numerical log(0)
    proba_clipped = np.clip(y_proba, 1e-12, 1.0)
    proba_clipped = proba_clipped / proba_clipped.sum(axis=1, keepdims=True)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    loss = float(log_loss(y_true, proba_clipped, labels=labels))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        str(cls_id): {
            "precision": round(float(prec[cls_id]), 4),
            "recall": round(float(rec[cls_id]), 4),
            "f1": round(float(f1_per_cls[cls_id]), 4),
            "support": int(support[cls_id]),
        }
        for cls_id in labels
    }

    return {
        "metrics": {
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "log_loss": round(loss, 6),
        },
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def measure_inference_latency_ms(
    model: BaseDigitClassifier,
    X: np.ndarray,
    *,
    n_repeats: int = 15,
) -> float:
    """Measure median inference latency in milliseconds per sample."""
    X_arr = np.asarray(X, dtype=np.float64)
    # Warm-up pass
    _ = model.predict(X_arr)
    timings_ms: list[float] = []
    for _ in range(max(1, n_repeats)):
        t0 = time.perf_counter()
        _ = model.predict(X_arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(elapsed_ms / max(len(X_arr), 1))
    return round(float(np.median(timings_ms)), 6)


def collect_misclassified_samples(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    *,
    sample_indices: np.ndarray | None = None,
    max_samples: int = 12,
) -> list[dict[str, Any]]:
    """Collect highest-confidence misclassified examples for error analysis."""
    wrong_mask = y_true != y_pred
    wrong_positions = np.flatnonzero(wrong_mask)
    if len(wrong_positions) == 0:
        return []

    records: list[dict[str, Any]] = []
    for pos in wrong_positions:
        true_lbl = int(y_true[pos])
        pred_lbl = int(y_pred[pos])
        pred_conf = float(y_proba[pos, pred_lbl])
        true_prob = float(y_proba[pos, true_lbl])
        ds_idx = int(sample_indices[pos]) if sample_indices is not None else int(pos)
        records.append(
            {
                "dataset_index": ds_idx,
                "true_label": true_lbl,
                "pred_label": pred_lbl,
                "pred_confidence": round(pred_conf, 4),
                "true_prob": round(true_prob, 4),
                "image": np.asarray(X[pos], dtype=np.float64).reshape(8, 8).round(2).tolist(),
            }
        )

    records.sort(key=lambda item: item["pred_confidence"], reverse=True)
    return records[:max_samples]


def evaluate_model(
    model: BaseDigitClassifier,
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_indices: np.ndarray | None = None,
    latency_repeats: int = 15,
) -> dict[str, Any]:
    """Run complete locked evaluation for a classifier on a feature/label split."""
    y_proba = model.predict_proba(X)
    y_pred = np.argmax(y_proba, axis=1).astype(np.int64)
    result = evaluate_predictions(y, y_pred, y_proba)
    result["inference_latency_ms_per_sample"] = measure_inference_latency_ms(
        model, X, n_repeats=latency_repeats
    )
    result["misclassified"] = collect_misclassified_samples(
        X,
        y,
        y_pred,
        y_proba,
        sample_indices=sample_indices,
    )
    result["num_samples"] = int(len(y))
    result["num_errors"] = int(np.sum(y != y_pred))
    return result


def evaluate_robustness(
    model: BaseDigitClassifier,
    X: np.ndarray,
    y: np.ndarray,
    *,
    robustness_config_path: Path = DEFAULT_ROBUSTNESS_CONFIG,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Evaluate a trained classifier across all perturbation conditions in `robustness.yaml`."""
    suite = load_robustness_suite(robustness_config_path)
    eval_seed = int(suite.get("seed", seed))
    conditions: dict[str, dict[str, Any]] = suite.get("conditions", {})

    results: dict[str, dict[str, Any]] = {}
    clean_acc: float | None = None

    # Ensure clean is evaluated first to anchor degradation calculations
    ordered_names = (["clean"] if "clean" in conditions else []) + [
        name for name in conditions if name != "clean"
    ]

    for idx, cond_name in enumerate(ordered_names):
        spec = conditions[cond_name]
        X_cond = apply_condition(X, spec, seed=eval_seed + idx * 37)
        y_proba = model.predict_proba(X_cond)
        y_pred = np.argmax(y_proba, axis=1).astype(np.int64)
        pred_summary = evaluate_predictions(y, y_pred, y_proba)
        acc = pred_summary["metrics"]["accuracy"]
        if cond_name == "clean":
            clean_acc = acc
        drop_pp = round(((clean_acc - acc) * 100.0) if clean_acc is not None else 0.0, 2)

        results[cond_name] = {
            "label": str(spec.get("label", cond_name)),
            "category": str(spec.get("category", "clean")),
            "severity": str(spec.get("severity", "none")),
            "accuracy": acc,
            "macro_f1": pred_summary["metrics"]["macro_f1"],
            "accuracy_drop_pp": drop_pp,
            "num_errors": int(np.sum(y != y_pred)),
        }
    return results


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Evaluate registered models on robustness suite.")
    parser.add_argument(
        "--robustness-all",
        action="store_true",
        help="Re-evaluate latest completed models from registry on validation perturbations.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to registry JSONL.",
    )
    parser.add_argument(
        "--robustness-config",
        type=Path,
        default=DEFAULT_ROBUSTNESS_CONFIG,
        help="Path to robustness YAML config.",
    )
    args = parser.parse_args()

    if not args.robustness_all:
        parser.print_help()
        return 0

    records = load_registry(args.registry)
    latest_by_name: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("status") == "completed":
            latest_by_name[rec["experiment_name"]] = rec

    if not latest_by_name:
        print("No completed experiments found in registry.")
        return 1

    split = get_train_val()
    for exp_name, rec in latest_by_name.items():
        model_rel = (rec.get("artifacts") or {}).get("model_path")
        if not model_rel:
            continue
        model_path = Path(model_rel)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        model = load_saved_model(model_path, rec["model_type"])
        rob = evaluate_robustness(
            model,
            split.X_val,
            split.y_val,
            robustness_config_path=args.robustness_config,
        )
        print(f"\n=== {exp_name} ({rec['model_type']}) ===")
        for _cond, stats in rob.items():
            print(
                f"  {stats['label']:<24} acc={stats['accuracy']*100:5.1f}%  "
                f"macro_f1={stats['macro_f1']*100:5.1f}%  drop={stats['accuracy_drop_pp']:+5.1f} pp"
            )
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
