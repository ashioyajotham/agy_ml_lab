# Presenter Walkthrough & Rehearsal Runbook

**Talk:** *From Gradient Descent to Antigravity: Machine Learning in the Agent-First Era*  
**Repository:** `antigravity-ml-lab`

---

## 1. Pre-Talk Checklist (5 Minutes Before Stage)

1. Verify environment and test suite:
   ```bash
   make test
   ```
2. Decide your starting state:
   - **Fresh live run (recommended):** Clear active experiments while keeping verified reference runs safe in `demo/reference_runs/`:
     ```bash
     make reset-demo
     ```
   - **Pre-populated fallback:** If conference Wi-Fi or time is tight, restore verified real runs instantaneously:
     ```bash
     make restore-reference
     ```
3. Launch the Experiment Control Center in a dedicated browser window (split-screen alongside Antigravity):
   ```bash
   make dashboard
   ```
   > Note: The Streamlit sidebar automatically defaults to **Reference Runs** when `experiments/registry.jsonl` is empty, and switches cleanly to **Live Registry** as soon as Prompt 1 completes (click **Refresh Registry** in the sidebar).

---

## 2. Live Flow & Timing (~18–20 Minutes Total)

| Segment | Time | Action | Audience Takeaway |
| :--- | :---: | :--- | :--- |
| **0. Setup & Protocol** | 2 min | Open `AGENTS.md`, `.agents/rules/research-integrity.md`, and `.agents/hooks.json`. | We encode ML engineering discipline in the repo, not repeated chat prompts — and enforce it with hooks + tests. |
| **1. Baseline (Prompt 1)** | 3 min | Run Prompt 1 in Antigravity -> click **Refresh Registry** in Dashboard. | Autonomous execution under a locked split and evaluation contract. |
| **2. Challengers (Prompt 2)** | 4 min | Run Prompt 2 (Random Forest + PyTorch MLP) -> compare accuracy, F1, latency. | Competing hypotheses evaluated fairly on identical `split_fingerprint` and `eval_protocol_hash`. |
| **3. Break & Improve (Prompt 3)** | 5 min | Toggle **Clean → Heavy Noise / Rotation / Occlusion / Combined Shift** in Dashboard -> show **Robustness Matrix** & **Error Gallery** -> run `augmented_mlp`. | Clean-data accuracy can mislead; robustness testing reveals rank reversals and motivates targeted train-only augmentation within a fixed compute budget. |
| **4. Independent Audit (Prompt 4)** | 3 min | Run Prompt 4 -> inspect **Audit & Provenance** tab + `make audit` + `make test`. | Independent verification checks leakage, protocol hashes, held-out test isolation, and reproducibility. |
| **5. Oversight Demo (Bonus)** | 1–2 min | Show how `.agents/hooks.json` blocks/gates unauthorized edits to `src/evaluate.py` and `src/data.py`. | Prompts are soft guidelines; hooks + hashes + pytest provide hard guarantees. |

---

## 3. Instant Fallback Recovery

If anything unexpected happens on stage:

- **Dashboard shows no live runs:** Switch the sidebar radio button to **Reference Runs**, or run `make restore-reference`.
- **Single run needs regenerating:** Run `make run-all` (~10–15 seconds total on Apple Silicon, zero network required).
- **Verify zero drift before wrapping up:** Run `make audit && make test`.

---

## 4. After-Talk Attendee Quickstart

Attendees can fork the repository and reproduce every single result locally in under 60 seconds:

```bash
git clone https://github.com/ashioyajotham/agy_ml_lab.git
cd agy_ml_lab
make setup
make test
make run-all
make dashboard
```
