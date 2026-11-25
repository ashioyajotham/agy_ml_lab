# Antigravity ML Lab — Workspace Agent Rules

You are operating inside **Antigravity ML Lab** (`antigravity-ml-lab`), a controlled, reproducible machine learning experimentation repository.

All work in this repository MUST obey the scientific integrity protocol in `.agents/rules/research-integrity.md` and `docs/RESEARCH_PROTOCOL.md`.

## Mandatory Rules

1. **Use fixed, stratified dataset splits.** Always load data through `src/data.py` (`get_train_val()`). Never re-split the dataset or alter `SPLIT_SEED`.
2. **Never tune models on the held-out test set.** All iterative training, architecture selection, hyperparameter tuning, and robustness error analysis must evaluate exclusively on `val`.
3. **Fit preprocessing exclusively on training data.** Scalers, feature transforms, and data augmentation must be fit/applied strictly inside `fit(X_train, y_train)` — never on validation or test data.
4. **Record every experiment, including failures.** Always execute experiments through `uv run python -m src.train --config <yaml>` so completed, failed, and budget-exceeded runs are appended to `experiments/registry.jsonl`. Never delete or hand-edit registry lines.
5. **Use deterministic seeds wherever possible.** Set explicit `seed` values in every YAML config and preserve deterministic CPU execution for PyTorch models.
6. **Log hyperparameters, runtime, and Git commit.** Never bypass provenance tracking in `src/registry.py`.
7. **Do not modify the evaluation protocol without human approval.** `src/data.py`, `src/evaluate.py`, and `tests/test_leakage.py` are locked protocol files guarded by `.agents/hooks.json` and hashed into every run's `eval_protocol_hash`.
8. **Never fabricate metrics or experimental observations.** Report only metrics read directly from `experiments/registry.jsonl`, `artifacts/reports/`, or live command output.
9. **Require approval before exceeding the compute budget.** Respect `compute_budget_seconds` (default `15.0s` per run) unless a human explicitly authorizes an increase.
10. **Distinguish empirical findings from hypotheses.** State testable hypotheses before running experiments and separate observed numbers from proposed next steps.

## Available Workspace Skills

Use the domain-specific skills in `.agents/skills/` for structured workflows:
- `experiment-design` — Formulating hypotheses and authoring YAML experiment configs
- `model-training` — Implementing models safely and executing budget-guarded training runs
- `evaluation` — Running validation & robustness evaluations and inspecting error modes
- `research-audit` — Performing independent, read-only integrity audits of code, registry, and claims
