---
name: experiment-design
description: >-
  Use this skill when designing a new ML experiment, formulating competing hypotheses,
  proposing model architectures or interventions, or authoring YAML experiment configs
  under configs/ in Antigravity ML Lab.
---

# Experiment Design Runbook

Use this workflow before writing model code or launching training runs.

## 1. Review Current Evidence
1. Read `docs/RESEARCH_PROTOCOL.md` if you have not already reviewed the active constraints.
2. Inspect existing runs in `experiments/registry.jsonl` (if present) using `uv run python -m src.registry` to see baseline metrics, runtime, and failure modes.
3. Never inspect or query the held-out test set.

## 2. Formulate a Falsifiable Hypothesis
Every new experiment must declare:
- **Baseline comparison**: Which existing run it is being compared against.
- **Controlled variable**: What is changing (architecture, regularization, augmentation, hyperparameters) while holding the dataset split, evaluation protocol, and compute budget constant.
- **Predicted measurable outcome**: Expected direction on validation accuracy, macro F1, latency, or specific perturbation conditions (e.g., rotation, occlusion, noise).

## 3. Author a Config Under `configs/`
Create a YAML file in `configs/` matching this schema:

```yaml
experiment_name: descriptive_snake_case_name
model_type: logistic | random_forest | mlp
seed: 42
compute_budget_seconds: 15.0
hypothesis: >-
  Concise, falsifiable statement of what this experiment tests.
hyperparameters:
  # Model-specific parameters
augmentation:
  enabled: false
```

## 4. Pre-Flight Checklist
- [ ] `seed` is an explicit integer (default `42`).
- [ ] `compute_budget_seconds` does not exceed `15.0` without human approval.
- [ ] Only one coherent intervention is tested per config so results remain attributable.
- [ ] No changes to `src/data.py` or `src/evaluate.py` are required.
