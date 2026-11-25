"""Config-driven experiment training, evaluation, artifact generation, and logging."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from src.data import get_heldout_test, get_train_val
from src.evaluate import evaluate_model, evaluate_robustness
from src.models import ComputeBudgetExceededError, build_model
from src.perturbations import DEFAULT_ROBUSTNESS_CONFIG
from src.registry import DEFAULT_REGISTRY_PATH, PROJECT_ROOT, append_run, build_base_record
from src.visualize import plot_confusion_matrix, save_figure_html


def load_experiment_config(config_path: Path) -> dict[str, Any]:
    """Read and validate an experiment YAML configuration."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    required = ("experiment_name", "model_type", "seed")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Config {config_path} missing required keys: {missing}")
    return cfg


def _rel_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def run_experiment(
    config_path: Path,
    *,
    with_robustness: bool = True,
    robustness_config_path: Path = DEFAULT_ROBUSTNESS_CONFIG,
    split_name: str = "val",
    confirm_test_eval: bool = False,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    artifacts_root: Path | None = None,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Execute one full experiment under the locked research protocol and register the outcome."""
    if split_name not in ("val", "test"):
        raise ValueError(f"split_name must be 'val' or 'test', got {split_name!r}")
    if split_name == "test" and not confirm_test_eval:
        raise PermissionError(
            "Held-out test evaluation requires explicit --confirm-test-eval confirmation."
        )

    cfg = load_experiment_config(config_path)
    experiment_name = str(cfg["experiment_name"])
    model_type = str(cfg["model_type"])
    seed = int(cfg["seed"])
    hypothesis = str(cfg.get("hypothesis", ""))
    hyperparameters = dict(cfg.get("hyperparameters") or {})
    augmentation = dict(cfg.get("augmentation") or {"enabled": False})
    compute_budget_seconds = float(cfg.get("compute_budget_seconds", 15.0))

    record = build_base_record(
        experiment_name=experiment_name,
        model_type=model_type,
        config_path=config_path,
        seed=seed,
        split_evaluated=split_name,
        hypothesis=hypothesis,
        hyperparameters=hyperparameters,
        augmentation=augmentation,
        compute_budget_seconds=compute_budget_seconds,
        root=root,
    )

    train_val = get_train_val()
    if split_name == "val":
        X_eval, y_eval, eval_idx = train_val.X_val, train_val.y_val, train_val.val_idx
    else:
        heldout = get_heldout_test(confirm=confirm_test_eval)
        X_eval, y_eval, eval_idx = heldout.X_test, heldout.y_test, heldout.test_idx

    art_dir = Path(artifacts_root) if artifacts_root is not None else (root / "artifacts")
    run_id = record["run_id"]

    model = build_model(
        model_type,
        hyperparameters,
        seed=seed,
        augmentation=augmentation,
    )

    start_train = time.perf_counter()
    try:
        model.fit(
            train_val.X_train,
            train_val.y_train,
            compute_budget_seconds=compute_budget_seconds,
        )
        train_seconds = round(time.perf_counter() - start_train, 4)
    except ComputeBudgetExceededError as exc:
        record["status"] = "budget_exceeded"
        record["training_time_seconds"] = round(time.perf_counter() - start_train, 4)
        record["error_message"] = str(exc)
        append_run(record, registry_path=registry_path)
        return record
    except Exception as exc:
        record["status"] = "failed"
        record["training_time_seconds"] = round(time.perf_counter() - start_train, 4)
        record["error_message"] = f"{type(exc).__name__}: {exc}"
        append_run(record, registry_path=registry_path)
        raise

    eval_result = evaluate_model(model, X_eval, y_eval, sample_indices=eval_idx)
    robustness = (
        evaluate_robustness(
            model,
            X_eval,
            y_eval,
            robustness_config_path=robustness_config_path,
            seed=seed,
        )
        if with_robustness
        else {}
    )

    # Save artifacts
    ext = "pt" if model_type == "mlp" else "joblib"
    model_path = art_dir / "models" / f"{run_id}.{ext}"
    model.save(model_path)

    cm_fig = plot_confusion_matrix(
        eval_result["confusion_matrix"],
        title=f"{experiment_name} — {split_name.upper()} Confusion Matrix (Acc: {eval_result['metrics']['accuracy']*100:.1f}%)",
    )
    cm_path = art_dir / "figures" / f"{run_id}_confusion_matrix.html"
    save_figure_html(cm_fig, cm_path)

    report_payload = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "model_type": model_type,
        "split_evaluated": split_name,
        "metrics": eval_result["metrics"],
        "inference_latency_ms_per_sample": eval_result["inference_latency_ms_per_sample"],
        "num_samples": eval_result["num_samples"],
        "num_errors": eval_result["num_errors"],
        "confusion_matrix": eval_result["confusion_matrix"],
        "per_class": eval_result["per_class"],
        "misclassified": eval_result["misclassified"],
        "robustness": robustness,
    }
    report_path = art_dir / "reports" / f"{run_id}_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    record["status"] = "completed"
    record["training_time_seconds"] = train_seconds
    record["inference_latency_ms_per_sample"] = eval_result["inference_latency_ms_per_sample"]
    record["metrics"] = eval_result["metrics"]
    record["robustness"] = robustness
    record["artifacts"] = {
        "model_path": _rel_path(model_path, root),
        "confusion_matrix_path": _rel_path(cm_path, root),
        "report_path": _rel_path(report_path, root),
    }

    append_run(record, registry_path=registry_path)
    return record


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate a digit classifier experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--with-robustness",
        action="store_true",
        help="Also evaluate across all perturbations in configs/robustness.yaml.",
    )
    parser.add_argument(
        "--robustness-config",
        type=Path,
        default=DEFAULT_ROBUSTNESS_CONFIG,
        help="Path to robustness suite YAML config.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split (default: val; test requires --confirm-test-eval).",
    )
    parser.add_argument(
        "--confirm-test-eval",
        action="store_true",
        help="Explicit human approval flag required to unlock the held-out test set.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Registry JSONL file path.",
    )
    args = parser.parse_args()

    record = run_experiment(
        config_path=args.config,
        with_robustness=args.with_robustness,
        robustness_config_path=args.robustness_config,
        split_name=args.split,
        confirm_test_eval=args.confirm_test_eval,
        registry_path=args.registry,
    )

    if record["status"] != "completed":
        print(
            f"[FAIL] {record['experiment_name']} ({record['status']}): {record['error_message']}",
            file=sys.stderr,
        )
        return 1

    m = record["metrics"]
    print(
        f"[OK] {record['experiment_name']} ({record['run_id']})\n"
        f"     split={record['split_evaluated']} | acc={m['accuracy']*100:.2f}% | "
        f"macro_f1={m['macro_f1']*100:.2f}% | log_loss={m['log_loss']:.4f} | "
        f"train={record['training_time_seconds']:.3f}s | "
        f"latency={record['inference_latency_ms_per_sample']:.4f} ms/sample"
    )
    if record.get("robustness"):
        print("     Robustness summary:")
        for cond, stats in record["robustness"].items():
            if cond == "clean":
                continue
            print(
                f"       - {stats['label']:<22} acc={stats['accuracy']*100:5.1f}% "
                f"(drop {stats['accuracy_drop_pp']:+5.1f} pp)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
