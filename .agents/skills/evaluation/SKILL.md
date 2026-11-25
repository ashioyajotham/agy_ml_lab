---
name: evaluation
description: >-
  Use this skill when evaluating trained models on clean or perturbed validation data,
  analyzing confusion matrices and misclassified digit samples, comparing robustness
  degradation across models, or proposing evidence-backed interventions.
---

# Evaluation & Error Analysis Runbook

Use this workflow to compare models and diagnose systematic failure modes without violating evaluation integrity.

## 1. Run Locked Evaluation & Robustness Suite
- To train and evaluate a config with all perturbations in one step:
  ```bash
  uv run python -m src.train --config configs/<name>.yaml --with-robustness
  ```
- To re-evaluate all latest completed models in `experiments/registry.jsonl` against `configs/robustness.yaml`:
  ```bash
  uv run python -m src.evaluate --robustness-all
  ```

## 2. Inspect Error Artifacts
For each completed run, inspect its structured report in `artifacts/reports/<run_id>_report.json`:
- `metrics`: `accuracy`, `macro_f1`, `weighted_f1`, `log_loss`
- `inference_latency_ms_per_sample`: median latency per digit
- `confusion_matrix` & `per_class`: identify highest-error digit pairs (e.g., `8` vs `1`, `9` vs `4`, `3` vs `5`)
- `misclassified`: highest-confidence validation errors with dataset indices
- `robustness`: per-condition `accuracy`, `macro_f1`, and `accuracy_drop_pp`

## 3. Compare Fairly & Propose Interventions
1. Verify all compared runs share the same `split_fingerprint` and `eval_protocol_hash`.
2. Check for **clean-vs-robustness rank reversals** (whether the highest clean-accuracy model suffers steeper drops under noise, rotation, occlusion, or intensity shift).
3. Ground any proposed intervention (e.g., targeted train-only augmentation or regularization) directly in the largest measured `accuracy_drop_pp` failure modes.
4. Never edit `src/evaluate.py` to change metrics or thresholds without human approval.
