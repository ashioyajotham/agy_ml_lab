# Research Protocol — Antigravity ML Lab

**Research Question:** *Can an agent-assisted ML engineer systematically improve model performance and robustness while maintaining experimental integrity and reproducibility?*

---

## 1. Dataset & Split Contract

- **Dataset:** `sklearn.datasets.load_digits()` — 1,797 grayscale 8×8 handwritten digit images across 10 balanced classes (`0`–`9`), pixel intensities in `[0, 16]`.
- **Canonical Splits (`SPLIT_SEED = 42`, stratified):**
  - **Train:** 60% (1,078 samples) — model fitting, scaler fitting, and train-only augmentation.
  - **Validation:** 20% (359 samples) — model selection, hyperparameter tuning, error analysis, and robustness stress-testing.
  - **Held-Out Test:** 20% (360 samples) — **locked** behind `confirm=True` / `--confirm-test-eval`; never touched during iterative experimentation.
- **Canonical Split Fingerprint:** SHA-256 hash of `(train_idx, val_idx, test_idx)` logged into every `experiments/registry.jsonl` entry.

---

## 2. Locked Evaluation Metrics

Computed exclusively by `src/evaluate.py`:

- **Clean Validation Metrics:** Accuracy, Macro F1, Weighted F1, Multi-class Log Loss, 10×10 Confusion Matrix, Per-Class Precision/Recall/F1.
- **Efficiency Metrics:** Wall-clock training time (seconds) and median inference latency (milliseconds per sample).
- **Robustness Stress Suite (`configs/robustness.yaml`):**
  - Mild & Heavy Gaussian Noise (`sigma = 1.5`, `3.5`)
  - Mild & Heavy Rotation (`±18°`, `±35°`)
  - Mild & Heavy Central Occlusion (`2×2`, `3×3` zeroed stroke patches)
  - Mild & Heavy Intensity/Exposure Shift (`0.8× + 1.0`, `0.6× + 2.5`)
  - Combined Shift (rotation + occlusion + noise)
  - For every condition, accuracy degradation is tracked in percentage points (`accuracy_drop_pp = (clean_acc - shifted_acc) × 100`).

---

## 3. Compute Budget & Determinism

- **Default Per-Run Compute Budget:** `15.0` seconds wall-clock training time. Any run exceeding its budget raises `ComputeBudgetExceededError` and is logged with `status: "budget_exceeded"`.
- **Reproducibility Requirements:**
  - Fixed integer `seed` in every YAML config.
  - Single-threaded Random Forest (`n_jobs=1`) for deterministic tree construction.
  - Deterministic CPU execution (`torch.use_deterministic_algorithms(True)`) for PyTorch MLPs so runs reproduce identically across Apple Silicon, Linux, and Windows.

---

## 4. Three-Layer Integrity Enforcement

| Layer | Mechanism | What It Prevents |
| :--- | :--- | :--- |
| **1. Declarative Rules & Skills** | `AGENTS.md`, `.agents/rules/research-integrity.md`, `.agents/skills/*/SKILL.md` | Guides agent planning, hypothesis discipline, and tool workflows. |
| **2. Antigravity Lifecycle Hook** | `.agents/hooks.json` + `.agents/hooks/guard_protocol.py` | Forces human approval (`force_ask`) before any agent edits `src/data.py`, `src/evaluate.py`, `tests/test_leakage.py`, or `experiments/registry.jsonl`. |
| **3. Hard Code & Pytest Guards** | `split_fingerprint`, `eval_protocol_hash`, test-set lock, `ComputeBudgetExceededError`, `src/registry.py --audit`, `tests/test_leakage.py` | Programmatically detects leakage, silent protocol drift, missing artifacts, or unapproved test-set access. |

---

## 5. Independent Audit Checklist

Before drawing conclusions or presenting results:
1. Run `uv run python -m src.registry --audit` — all 7 integrity checks must pass.
2. Run `uv run pytest -v` — data, model, leakage, and evaluation tests must pass.
3. Verify every reported number matches `experiments/registry.jsonl` and `artifacts/reports/`.
4. Acknowledge methodological limits (e.g., validation sample size `N = 359` implies `±1` error is `~0.28 pp`; single-seed point estimates; synthetic perturbations vs. real-world handwriting shifts).
