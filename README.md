# ANTIGRAVITY ML LAB

**An open laboratory for agent-first machine learning.**

`HYPOTHESIZE · EXPERIMENT · EVALUATE`

Companion repository for the talk by **Victor Ashioya**:  
***From Gradient Descent to Antigravity: Machine Learning in the Agent-First Era***

- **Repository:** `https://github.com/ashioyajotham/agy_ml_lab`
- **Slide Deck:** Open [slides/index.html](slides/index.html) directly in any browser (regenerated from verified runs via `make slides`).

> **Research Question:** *Can an agent-assisted ML engineer systematically improve model performance and robustness while maintaining experimental integrity and reproducibility?*

---

## What This Repository Demonstrates

Instead of building another LLM wrapper, **Antigravity ML Lab** uses Google Antigravity to conduct controlled, reproducible machine learning experiments on handwritten digit recognition (`sklearn.datasets.load_digits`, 1,797 8×8 images, zero GPU or network dependency):

1. **Execution** — Agents implement, train, and evaluate classical (`LogisticRegression`, `RandomForestClassifier`) and neural (`PyTorch MLP`) classifiers through a single deterministic CLI (`src/train.py`).
2. **Experimentation** — Agents formulate falsifiable hypotheses, stress-test models under 9 controlled distribution shifts (Gaussian noise, rotation, occlusion, intensity shift, and compound shift), analyze failure modes, and iterate within a strict `15.0s` compute budget.
3. **Oversight** — Humans enforce scientific integrity across **three layers**:
   - **Layer 1 (Declarative):** Workspace rules (`AGENTS.md`, `.agents/rules/research-integrity.md`) and 4 progressive-disclosure Antigravity skills (`.agents/skills/`).
   - **Layer 2 (Runtime Gate):** Antigravity `PreToolUse` lifecycle hook (`.agents/hooks.json`) that forces human confirmation (`force_ask`) before any agent edits locked protocol files (`src/data.py`, `src/evaluate.py`, `tests/test_leakage.py`, `experiments/registry.jsonl`).
   - **Layer 3 (Code & Tests):** Immutable 60/20/20 stratified split SHA-256 fingerprint, locked evaluation protocol hash, held-out test-set lock, wall-clock compute budget guardrails, programmatic registry audit (`make audit`), and 21 `pytest` leakage & contract tests (`make test`).

---

## Verified Experimental Results

All numbers below are **real measured validation results** (`N = 359` stratified validation split, `SPLIT_SEED = 42`, held-out test set `N = 360` untouched) recorded in [demo/reference_runs/registry.jsonl](demo/reference_runs/registry.jsonl) at commit `03e25e1`:

| Experiment | Model | Clean Acc | Macro F1 | Train (s) | Mild Noise | Heavy Noise | Mild Rot (±18°) | Heavy Rot (±35°) | Mild Occl (2×2) | Heavy Occl (3×3) | Heavy Intensity | Combined Shift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_baseline` | Logistic Regression | 96.66% | 96.65% | 0.006s | 78.0% | 51.0% | 59.1% | 42.1% | 86.4% | 67.1% | 12.0% | 37.0% |
| `random_forest` | Random Forest (200) | 96.94% | 96.93% | 0.169s | **96.4%** | **90.3%** | 86.9% | 70.5% | **90.3%** | **72.1%** | 84.1% | 69.4% |
| `mlp` | PyTorch MLP (128→64) | **98.05%** | **98.03%** | 0.689s | 43.7% | 23.4% | 57.4% | 37.9% | 87.5% | 71.9% | 10.0% | 21.4% |
| `augmented_mlp` | PyTorch MLP + Train Aug | 97.21% | 97.23% | 1.367s | 95.0% | 83.0% | **94.4%** | **86.1%** | 86.6% | 64.1% | **85.0%** | **77.4%** |

### Key Empirical Findings

- **Clean accuracy hides severe fragility:** The unaugmented PyTorch `mlp` leads clean validation accuracy at **98.05%**, yet collapses to **43.7%** under Mild Noise, **10.0%** under Heavy Intensity Shift, and **21.4%** under Combined Shift — largely because `StandardScaler` amplifies noise and exposure offsets on low-variance border pixels.
- **Scale-invariant tree splits shine without augmentation:** `random_forest` trails slightly on clean data (**96.94%**), but retains **96.4%** on Mild Noise, **90.3%** on Heavy Noise, and **72.1%** on Heavy Occlusion.
- **Evidence-driven train-only augmentation flips the leaderboard again:** Training the same PyTorch MLP architecture with strictly train-only rotation, shift, noise, contrast jitter, and mild occlusion (`augmented_mlp`, `1.367s` training time inside the `15.0s` budget) recovers **+56.0 pp** on Combined Shift (**77.4%**, #1 overall) and **+48.2 pp** on Heavy Rotation (**86.1%**, #1 overall), with only a **-0.84 pp** clean accuracy tradeoff (**97.21%**).
- **No single model wins every shift:** `random_forest` still leads on Heavy Noise (**90.3%**) and Heavy 3×3 Occlusion (**72.1%**), underscoring why multi-condition robustness evaluation matters.

---

## Quickstart (Reproduce in < 60 Seconds)

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install locked dependencies
make setup

# 2. Verify data splits, zero leakage, model determinism, and protocol hook
make test

# 3. Run all 4 experiments + full robustness suite locally
make run-all

# 4. Run the programmatic 7-point scientific integrity audit
make audit

# 5. Launch the interactive Experiment Control Center
make dashboard
```

For conference presentations or instant exploration without re-training:
- `make restore-reference` — Copies verified runs from `demo/reference_runs/` into `experiments/` and `artifacts/`.
- `make reset-demo` — Clears active `experiments/` and `artifacts/` back to a clean slate before a live demo.

---

## Repository Structure

```text
antigravity-ml-lab/
├── AGENTS.md                       # Root always-on Antigravity workspace rules
├── .agents/
│   ├── hooks.json                  # PreToolUse hook enforcing human approval on locked files
│   ├── hooks/guard_protocol.py
│   ├── rules/research-integrity.md
│   └── skills/
│       ├── experiment-design/SKILL.md
│       ├── model-training/SKILL.md
│       ├── evaluation/SKILL.md
│       └── research-audit/SKILL.md
├── configs/                        # Declarative YAML experiment & robustness configs
├── src/
│   ├── data.py                     # Locked 60/20/20 stratified splits + SHA-256 fingerprint
│   ├── evaluate.py                 # Locked metrics, latency, error gallery & robustness suite
│   ├── perturbations.py            # Noise, rotation, occlusion, intensity shift & train-only aug
│   ├── registry.py                 # Append-only JSONL registry + 7-point integrity auditor
│   ├── train.py                    # Budget-guarded CLI training & logging entry point
│   ├── visualize.py                # Shared Plotly figures
│   └── models/                     # BaseDigitClassifier + logistic, random_forest, mlp
├── dashboard/app.py                # Streamlit Experiment Control Center
├── tests/                          # pytest suite (data, models, leakage, evaluation)
├── demo/                           # Live prompts, presenter walkthrough, verified reference_runs/
└── docs/                           # RESEARCH_PROTOCOL.md & ARCHITECTURE.md
```

---

## Fork & Experiment Yourself

Try opening this repository in **Google Antigravity** and running the live prompts in [demo/prompts.md](demo/prompts.md), or challenge the leaderboard with your own classifier:

1. Implement a new `BaseDigitClassifier` subclass in `src/models/` (for example, an RBF SVM or a lightweight 2D CNN — keeping preprocessing strictly inside `fit()`).
2. Add a YAML config under `configs/` with a falsifiable hypothesis and explicit `seed: 42`.
3. Run `make train CONFIG=configs/<your_config>.yaml`, verify `make test && make audit`, and refresh `make dashboard`.

See [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details.
