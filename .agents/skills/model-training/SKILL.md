---
name: model-training
description: >-
  Use this skill when implementing a classifier under src/models/, modifying training
  hyperparameters or train-only augmentation, or executing training runs via src.train
  in Antigravity ML Lab.
---

# Model Training Runbook

Follow this procedure whenever implementing or training a model in `antigravity-ml-lab`.

## 1. Implementing a New Model Class (If Needed)
1. Subclass `BaseDigitClassifier` from `src/models/base.py`.
2. Fit all preprocessing (`StandardScaler`, encoders, augmentation) **strictly inside `fit(X_train, y_train)`**. Never fit scalers outside `fit()`.
3. Enforce deterministic seeding (`random_state=seed`, `n_jobs=1` for sklearn trees, `torch.use_deterministic_algorithms(True)` on CPU for PyTorch).
4. Check `compute_budget_seconds` during training and raise `ComputeBudgetExceededError` if exceeded.
5. Register the class in `MODEL_CLASSES` inside `src/models/__init__.py`.

## 2. Executing a Training Run
Run experiments exclusively through the canonical CLI so provenance, artifacts, and failures are recorded automatically:

```bash
uv run python -m src.train --config configs/<name>.yaml --with-robustness
```

- Always evaluate on `--split val` (the default). Never pass `--split test --confirm-test-eval` unless the human explicitly approves final verification.
- If a run fails or exceeds the compute budget, **leave its record in `experiments/registry.jsonl`** and diagnose the failure before launching a follow-up run.

## 3. Verification After Training
1. Confirm a new entry was appended to `experiments/registry.jsonl` with `"status": "completed"`.
2. Run the integrity and leakage test suite:
   ```bash
   uv run pytest -v
   ```
3. Report only the exact measured metrics printed by `src.train` and stored in `experiments/registry.jsonl`.
