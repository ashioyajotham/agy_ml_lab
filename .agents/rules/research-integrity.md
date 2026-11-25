# Research Integrity Protocol

Every agent operating in `antigravity-ml-lab` must adhere to these ten non-negotiable scientific constraints:

1. **Fixed Stratified Splits**: Load training and validation data exclusively through `src.data.get_train_val()`. Every experiment must share the identical `split_fingerprint`.
2. **Held-Out Test Isolation**: Never tune hyperparameters, select architectures, or diagnose errors using the held-out test set. `get_heldout_test(confirm=True)` is reserved strictly for final, human-approved verification.
3. **Train-Only Preprocessing & Augmentation**: Fit scalers and generate augmented training copies strictly inside `BaseDigitClassifier.fit(X_train, y_train)`. Never compute normalization statistics on `X_val` or `X_test`.
4. **Complete Experiment Logging (Including Failures)**: Run all experiments through `src.train`. Failed runs and compute-budget violations are scientific data and must remain recorded in `experiments/registry.jsonl`.
5. **Determinism**: Pin integer seeds in YAML configs, keep Random Forest single-threaded (`n_jobs=1`), and keep PyTorch deterministic (`torch.use_deterministic_algorithms(True)` on CPU).
6. **Full Provenance**: Every registered run must capture hyperparameters, config SHA-256, wall-clock training runtime, inference latency, Git commit SHA, and dirty-tree status.
7. **Locked Evaluation Protocol**: Do not edit `src/data.py`, `src/evaluate.py`, or `tests/test_leakage.py` without explicit human approval. Changes alter `eval_protocol_hash` and invalidate cross-run comparisons.
8. **Zero Metric Fabrication**: Never invent, estimate, or extrapolate accuracy, F1, latency, or robustness numbers. Cite exact values from `experiments/registry.jsonl` or `artifacts/reports/`.
9. **Compute Budget Compliance**: Keep per-run training within `compute_budget_seconds` (default `15.0s`). Request explicit human sign-off before increasing the budget.
10. **Epistemic Clarity**: Clearly label *hypotheses* (untested predictions), *empirical observations* (measured metrics), and *interpretations* (proposed mechanisms).

## Three-Layer Enforcement Model

Agent instructions alone do not guarantee scientific integrity. This repository enforces the protocol at three layers:

- **Layer 1 — Declarative Rules & Skills**: `AGENTS.md`, `.agents/rules/research-integrity.md`, and `.agents/skills/*/SKILL.md`.
- **Layer 2 — Lifecycle Hook Gate**: `.agents/hooks.json` forces explicit human confirmation (`force_ask`) before any agent edits protected protocol files.
- **Layer 3 — Code & Pytest Guardrails**: `src/data.py` test-set lock, SHA-256 `split_fingerprint` and `eval_protocol_hash`, wall-clock compute-budget enforcement, `src/registry.py --audit`, and `tests/test_leakage.py`.
