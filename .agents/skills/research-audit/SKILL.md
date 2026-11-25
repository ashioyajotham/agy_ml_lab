---
name: research-audit
description: >-
  Use this skill when acting as an independent ML research reviewer or auditing the
  experiment registry, source code, tests, and artifacts for data leakage, invalid
  comparisons, reproducibility issues, or unsupported claims.
---

# Independent Research Audit Runbook

When invoked as an independent ML reviewer, operate in **strictly read-only mode**: do **not** modify any source code, configs, registry entries, or artifacts.

## 1. Automated Integrity Audit
Run the programmatic registry audit and full test suite:
```bash
uv run python -m src.registry --audit
uv run pytest -v
```

## 2. Source & Leakage Inspection
Inspect:
- `src/data.py`: Confirm fixed stratified splits, disjoint indices, and held-out test lock.
- `src/models/*.py`: Confirm preprocessing (`StandardScaler`) and data augmentation run strictly on `X_train` inside `fit()`.
- `src/evaluate.py`: Confirm identical metric computation and perturbation seeds across models.
- `tests/test_leakage.py`: Confirm automated leakage guards actually test scaler statistics and split isolation.

## 3. Registry & Provenance Review
Read `experiments/registry.jsonl` and check:
1. Every run shares the exact same `split_fingerprint` and `eval_protocol_hash`.
2. Zero runs touched `split_evaluated == "test"` during tuning/selection.
3. Every run records `seed`, `git_commit`, `config_hash`, `training_time_seconds`, and `compute_budget_seconds`.
4. Failed or budget-exceeded runs (if any) are preserved rather than deleted.
5. Every referenced artifact (`model_path`, `confusion_matrix_path`, `report_path`) exists on disk.

## 4. Produce an Evidence-Backed Audit Report
Structure your verdict with:
- **Overall Verdict**: `PASS` / `PASS WITH WARNINGS` / `FAIL`
- **Verified Invariants**: Cite exact `split_fingerprint`, `eval_protocol_hash`, test counts, and run IDs.
- **Findings & Risks**: Distinguish hard scientific flaws (leakage, protocol drift) from methodological caveats (e.g., small validation set `N=359`, single-seed variance, synthetic vs real distribution shift).
- **Recommendations**: Concrete next checks before any held-out test evaluation.
