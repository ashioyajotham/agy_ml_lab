# Architecture — Antigravity ML Lab

## Design Philosophy

Antigravity ML Lab separates **agentic reasoning** from **experimental ground truth**:

- **Agents** hypothesize, write model code and YAML configs, invoke training/evaluation runs, analyze failure modes, and audit provenance.
- **Deterministic Python code** owns the dataset splits, preprocessing isolation, compute-budget enforcement, metric calculation, and append-only JSONL logging.
- **Humans** define constraints, approve protocol changes via Antigravity hooks/review gates, and inspect live comparisons in the Experiment Control Center.

---

## System Diagram

```mermaid
flowchart LR
    subgraph Agent["Google Antigravity Layer"]
        RULES["AGENTS.md & .agents/rules/"]
        SKILLS[".agents/skills/ (4 runbooks)"]
        HOOK[".agents/hooks.json (PreToolUse Gate)"]
    end

    subgraph Pipeline["Reproducible ML Pipeline (src/)"]
        CFG["configs/*.yaml"]
        DATA["src/data.py (Fixed Splits)"]
        MODELS["src/models/ (Logistic, RF, PyTorch MLP)"]
        PERT["src/perturbations.py"]
        TRAIN["src/train.py"]
        EVAL["src/evaluate.py (Locked Protocol)"]
        REG["src/registry.py (JSONL + Audit)"]
    end

    subgraph Surfaces["Human Oversight Surfaces"]
        DASH["dashboard/app.py (Streamlit + Plotly)"]
        TESTS["tests/ (pytest Leakage & Contract Suite)"]
        REF["demo/reference_runs/ (Fallback Snapshots)"]
    end

    Agent --> CFG
    Agent --> TRAIN
    CFG --> TRAIN
    DATA --> TRAIN
    MODELS --> TRAIN
    PERT --> MODELS
    PERT --> EVAL
    TRAIN --> EVAL
    EVAL --> REG
    REG --> DASH
    TESTS --> Pipeline
    REG -.snapshot.-> REF
```

---

## Component Responsibilities

| Directory / File | Responsibility |
| :--- | :--- |
| `.agents/` & `AGENTS.md` | Domain-specific Antigravity rules, 4 progressive-disclosure skills, and `PreToolUse` protocol-guard hook. |
| `configs/` | Declarative YAML experiment definitions (`baseline`, `random_forest`, `mlp`, `augmented_mlp`, `robustness`). |
| `src/data.py` | Immutable 60/20/20 stratified Digits splits, SHA-256 `split_fingerprint`, and held-out test lock. |
| `src/models/` | Shared `BaseDigitClassifier` contract with isolated train-only preprocessing and compute-budget guardrails. |
| `src/perturbations.py` | Deterministic noise, rotation, occlusion, intensity-shift, and compound-shift transforms plus train-only augmentation. |
| `src/evaluate.py` | Locked metrics, latency benchmarking, misclassified sample extraction, and robustness suite evaluation. |
| `src/train.py` | End-to-end experiment runner capturing provenance, artifacts, and failures into `experiments/registry.jsonl`. |
| `src/registry.py` | Append-only JSONL persistence, per-run snapshots (`experiments/runs/`), and programmatic 7-point integrity auditor. |
| `src/visualize.py` | Shared Plotly chart builders for confusion matrices, leaderboards, robustness heatmaps, and 8×8 digit grids. |
| `dashboard/app.py` | Live Streamlit Experiment Control Center supporting both active runs and `demo/reference_runs/` fallback. |
| `tests/` | Automated verification of splits, model contracts, zero data leakage, evaluation math, and registry auditing. |

---

## Extending the Lab (For Attendees)

Want to test a new model architecture (e.g., RBF SVM, Histogram Gradient Boosting, or a small 2D CNN)?

1. Subclass `BaseDigitClassifier` in `src/models/<your_model>.py` and register it in `src/models/__init__.py`.
2. Add a YAML config in `configs/<your_model>.yaml` with an explicit hypothesis and `seed: 42`.
3. Run `uv run python -m src.train --config configs/<your_model>.yaml --with-robustness`.
4. Verify integrity with `make test && make audit`, then refresh `make dashboard` to watch your model compete on the live leaderboard!
