"""Antigravity ML Lab — Interactive Streamlit Experiment Control Center."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import get_split_metadata, get_train_val  # noqa: E402
from src.perturbations import (  # noqa: E402
    DEFAULT_ROBUSTNESS_CONFIG,
    apply_condition,
    load_robustness_suite,
)
from src.registry import DEFAULT_REGISTRY_PATH, audit_registry, load_registry  # noqa: E402
from src.visualize import (  # noqa: E402
    plot_condition_leaderboard,
    plot_confusion_matrix,
    plot_digit_grid,
    plot_robustness_heatmap,
)

REFERENCE_REGISTRY_PATH = PROJECT_ROOT / "demo" / "reference_runs" / "registry.jsonl"

st.set_page_config(
    page_title="Antigravity ML Lab — Experiment Control Center",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .lab-subtitle { color: #64748b; font-size: 0.95rem; margin-top: -0.6rem; margin-bottom: 1.1rem; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-live { background: #e0e7ff; color: #3730a3; }
    .badge-ref { background: #fef3c7; color: #92400e; }
    .badge-pass { background: #dcfce7; color: #166534; }
    .badge-fail { background: #fee2e2; color: #991b1b; }
    .badge-reversal { background: #fae8ff; color: #86198f; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _latest_completed_by_experiment(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("status") == "completed":
            latest[rec["experiment_name"]] = rec
    return list(latest.values())


def _resolve_artifact_path(rel_path: str, base_dir: Path) -> Path:
    p = Path(rel_path)
    return p if p.is_absolute() else (base_dir / p)


def _get_condition_accuracy(record: dict[str, Any], cond_key: str) -> tuple[float, float, float]:
    rob = record.get("robustness") or {}
    if cond_key in rob:
        entry = rob[cond_key]
        return (
            float(entry["accuracy"]),
            float(entry["macro_f1"]),
            float(entry.get("accuracy_drop_pp", 0.0)),
        )
    metrics = record.get("metrics") or {}
    return float(metrics.get("accuracy", 0.0)), float(metrics.get("macro_f1", 0.0)), 0.0


def main() -> None:
    live_exists = DEFAULT_REGISTRY_PATH.exists() and len(load_registry(DEFAULT_REGISTRY_PATH)) > 0
    ref_exists = REFERENCE_REGISTRY_PATH.exists() and len(load_registry(REFERENCE_REGISTRY_PATH)) > 0

    with st.sidebar:
        st.markdown("## ANTIGRAVITY ML LAB")
        st.caption("HYPOTHESIZE · EXPERIMENT · EVALUATE")
        st.divider()

        source_options = []
        if live_exists:
            source_options.append("Live Registry")
        if ref_exists:
            source_options.append("Reference Runs")
        if not source_options:
            source_options = ["Live Registry"]

        selected_source = st.radio(
            "Experiment Data Source",
            options=source_options,
            index=0,
            help="Switch between active live runs (experiments/registry.jsonl) and pre-recorded reference runs.",
        )

        if st.button("Refresh Registry", use_container_width=True):
            st.rerun()

        st.divider()
        split_meta = get_split_metadata()
        st.markdown("### Split Contract")
        st.caption(
            f"Dataset: **Digits** ({split_meta['total_samples']:,} samples, 8×8)\n\n"
            f"Train: **{split_meta['splits']['train']['count']}** · "
            f"Val: **{split_meta['splits']['val']['count']}** · "
            f"Test (Locked): **{split_meta['splits']['test']['count']}**\n\n"
            f"Seed: `{split_meta['seed']}`\n\n"
            f"Fingerprint: `{split_meta['split_fingerprint'][:20]}...`"
        )

    is_reference = selected_source == "Reference Runs"
    registry_path = REFERENCE_REGISTRY_PATH if is_reference else DEFAULT_REGISTRY_PATH
    artifact_base = REFERENCE_REGISTRY_PATH.parent if is_reference else PROJECT_ROOT

    records = load_registry(registry_path)
    audit = audit_registry(
        registry_path=registry_path,
        root=PROJECT_ROOT,
        artifact_base=artifact_base,
    )

    # Header
    source_badge = (
        '<span class="badge badge-ref">Reference Runs</span>'
        if is_reference
        else '<span class="badge badge-live">Live Registry</span>'
    )
    audit_badge = (
        '<span class="badge badge-pass">Protocol Audit: PASSED</span>'
        if audit["passed"]
        else '<span class="badge badge-fail">Protocol Audit: ATTENTION</span>'
    )
    st.markdown("# Antigravity ML Lab")
    st.markdown(
        f'<div class="lab-subtitle">Experiment Control Center &nbsp; {source_badge} {audit_badge}</div>',
        unsafe_allow_html=True,
    )

    if not records:
        st.info(
            "No experiments registered yet. Run `make run-all` or `make train CONFIG=configs/baseline.yaml`, "
            "or run `make restore-reference` to populate verified reference runs."
        )
        return

    latest_models = _latest_completed_by_experiment(records)
    if not latest_models:
        st.warning("Experiments exist in the registry, but none have `status == completed` yet.")
        st.dataframe(pd.DataFrame(records), use_container_width=True)
        return

    suite = load_robustness_suite(DEFAULT_ROBUSTNESS_CONFIG)
    conditions: dict[str, dict[str, Any]] = suite.get("conditions", {})
    condition_keys = list(conditions.keys())
    condition_labels = {k: str(v.get("label", k)) for k, v in conditions.items()}

    # Condition selector right in the main canvas
    selected_cond = st.segmented_control(
        "Evaluation Condition",
        options=condition_keys,
        format_func=lambda k: condition_labels[k],
        default="clean" if "clean" in condition_keys else condition_keys[0],
    )
    if selected_cond is None:
        selected_cond = "clean"

    # Compute KPI leaders
    clean_ranked = sorted(
        latest_models,
        key=lambda r: _get_condition_accuracy(r, "clean")[0],
        reverse=True,
    )
    cond_ranked = sorted(
        latest_models,
        key=lambda r: _get_condition_accuracy(r, selected_cond)[0],
        reverse=True,
    )
    best_clean = clean_ranked[0]
    best_cond = cond_ranked[0]
    best_clean_acc = _get_condition_accuracy(best_clean, "clean")[0]
    best_cond_acc, _, best_cond_drop = _get_condition_accuracy(best_cond, selected_cond)
    rank_reversal = (
        selected_cond != "clean" and best_cond["experiment_name"] != best_clean["experiment_name"]
    )

    failed_count = sum(1 for r in records if r.get("status") != "completed")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Experiments Logged",
        f"{len(records)}",
        delta=f"{len(latest_models)} active models" + (f" · {failed_count} non-completed" if failed_count else ""),
        delta_color="off",
    )
    kpi2.metric(
        "Best Clean Accuracy",
        f"{best_clean_acc * 100:.1f}%",
        delta=best_clean["experiment_name"],
        delta_color="off",
    )
    kpi3.metric(
        f"Best ({condition_labels[selected_cond]})",
        f"{best_cond_acc * 100:.1f}%",
        delta=(
            f"{best_cond['experiment_name']} · 0.0 pp"
            if selected_cond == "clean"
            else f"-{best_cond_drop:.1f} pp ({best_cond['experiment_name']})"
        ),
        delta_color="off" if selected_cond == "clean" else ("normal" if best_cond_drop <= 5.0 else "inverse"),
    )
    kpi4.metric(
        "Dataset Samples",
        f"{split_meta['total_samples']:,}",
        delta="Val N=359 · Test Locked",
        delta_color="off",
    )

    if rank_reversal:
        st.markdown(
            f'<span class="badge badge-reversal">Rank Reversal Detected</span> '
            f"**{best_cond['experiment_name']}** overtakes clean-data leader **{best_clean['experiment_name']}** "
            f"under **{condition_labels[selected_cond]}** ({best_cond_acc * 100:.1f}% accuracy).",
            unsafe_allow_html=True,
        )

    st.divider()

    # Main Competition Row
    left_col, right_col = st.columns([1.45, 1.0], gap="large")
    with left_col:
        fig_lb = plot_condition_leaderboard(
            latest_models,
            condition=selected_cond,
            condition_label=condition_labels[selected_cond],
        )
        st.plotly_chart(fig_lb, use_container_width=True)

    with right_col:
        st.markdown("### Model Inspector")
        model_names = [r["experiment_name"] for r in cond_ranked]
        selected_model_name = st.selectbox("Select Model", options=model_names, index=0)
        selected_rec = next(r for r in cond_ranked if r["experiment_name"] == selected_model_name)

        clean_acc, clean_f1, _ = _get_condition_accuracy(selected_rec, "clean")
        cond_acc, cond_f1, cond_drop = _get_condition_accuracy(selected_rec, selected_cond)

        m1, m2 = st.columns(2)
        m1.metric(f"{condition_labels[selected_cond]} Accuracy", f"{cond_acc * 100:.1f}%")
        m2.metric(
            "Accuracy Degradation",
            f"{-cond_drop:+.1f} pp" if selected_cond != "clean" else "0.0 pp",
            delta=f"Clean: {clean_acc * 100:.1f}%",
            delta_color="off",
        )

        m3, m4 = st.columns(2)
        m3.metric("Training Time", f"{selected_rec.get('training_time_seconds', 0.0):.2f}s")
        m4.metric(
            "Inference Latency",
            f"{selected_rec.get('inference_latency_ms_per_sample', 0.0):.4f} ms",
        )

        aug_enabled = bool((selected_rec.get("augmentation") or {}).get("enabled", False))
        st.caption(
            f"**Type:** `{selected_rec['model_type']}` · "
            f"**Macro F1:** `{cond_f1 * 100:.1f}%` (Clean `{clean_f1 * 100:.1f}%`) · "
            f"**Augmentation:** `{'On' if aug_enabled else 'Off'}`\n\n"
            f"**Seed:** `{selected_rec['seed']}` · "
            f"**Git Commit:** `{selected_rec['git_commit']}` · "
            f"**Run ID:** `{selected_rec['run_id']}`"
        )
        if selected_rec.get("hypothesis"):
            st.info(f"**Hypothesis:** {selected_rec['hypothesis']}")

    # Deep-Dive Tabs
    tab_rob, tab_err, tab_audit = st.tabs(
        ["Robustness Matrix", "Confusion Matrix & Error Gallery", "Audit & Provenance"]
    )

    with tab_rob:
        fig_hm = plot_robustness_heatmap(latest_models, condition_order=condition_keys)
        st.plotly_chart(fig_hm, use_container_width=True)

        summary_rows = []
        for rec in clean_ranked:
            row: dict[str, Any] = {
                "Experiment": rec["experiment_name"],
                "Model": rec["model_type"],
                "Train (s)": rec.get("training_time_seconds"),
                "Latency (ms/sample)": rec.get("inference_latency_ms_per_sample"),
            }
            for ck in condition_keys:
                acc, _, drop = _get_condition_accuracy(rec, ck)
                row[condition_labels[ck]] = f"{acc * 100:.1f}%" if ck == "clean" else f"{acc * 100:.1f}% ({-drop:+.1f}pp)"
            summary_rows.append(row)
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with tab_err:
        err_left, err_right = st.columns([1.05, 1.0], gap="large")
        report_rel = (selected_rec.get("artifacts") or {}).get("report_path")
        report_data: dict[str, Any] | None = None
        if report_rel:
            report_file = _resolve_artifact_path(report_rel, artifact_base)
            if report_file.exists():
                report_data = json.loads(report_file.read_text(encoding="utf-8"))

        with err_left:
            if report_data and "confusion_matrix" in report_data:
                fig_cm = plot_confusion_matrix(
                    report_data["confusion_matrix"],
                    title=f"{selected_rec['experiment_name']} — Validation Confusion Matrix",
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            else:
                st.warning("Confusion matrix report artifact not found for this run.")

        with err_right:
            st.markdown(f"#### Top Validation Misclassifications ({selected_rec['experiment_name']})")
            if report_data and report_data.get("misclassified"):
                mis = report_data["misclassified"][:8]
                imgs = [m["image"] for m in mis]
                titles = [
                    f"{m['true_label']}→{m['pred_label']} ({m['pred_confidence']*100:.0f}%)"
                    for m in mis
                ]
                fig_mis = plot_digit_grid(
                    imgs,
                    titles,
                    cols=4,
                    figure_title="Top Validation Errors (True→Pred, Confidence)",
                )
                st.plotly_chart(fig_mis, use_container_width=True)
            else:
                st.success("Zero misclassifications recorded on clean validation data!")

        st.divider()
        st.markdown("#### Interactive Perturbation Preview (Validation Sample)")
        train_val = get_train_val()
        sample_pos = st.slider(
            "Validation Sample Index",
            min_value=0,
            max_value=len(train_val.y_val) - 1,
            value=0,
        )
        preview_keys = [
            k
            for k in (
                "clean",
                "gaussian_noise_mild",
                "gaussian_noise_heavy",
                "rotation_mild",
                "rotation_heavy",
                "occlusion_mild",
                "occlusion_heavy",
                "combined_shift",
            )
            if k in conditions
        ]
        sample_x = train_val.X_val[sample_pos : sample_pos + 1]
        sample_y = int(train_val.y_val[sample_pos])
        preview_imgs = []
        preview_titles = []
        for idx, pk in enumerate(preview_keys):
            transformed = apply_condition(sample_x, conditions[pk], seed=42 + idx * 37)
            preview_imgs.append(transformed[0].reshape(8, 8))
            preview_titles.append(condition_labels[pk])
        st.plotly_chart(
            plot_digit_grid(
                preview_imgs,
                preview_titles,
                cols=4,
                figure_title=f"True Digit: {sample_y} — Perturbation Suite Visual Comparison",
            ),
            use_container_width=True,
        )

    with tab_audit:
        st.markdown("#### Programmatic Research-Integrity Audit")
        for chk in audit["checks"]:
            icon = "✅" if chk["passed"] else "❌"
            st.markdown(f"- {icon} **{chk['name']}** — {chk['detail']}")

        if audit["findings"]:
            st.error("Audit Findings:\n" + "\n".join(f"- {f}" for f in audit["findings"]))

        st.markdown("#### Full Append-Only Experiment Registry")
        reg_rows = []
        for rec in records:
            m = rec.get("metrics") or {}
            reg_rows.append(
                {
                    "Run ID": rec.get("run_id"),
                    "Timestamp (UTC)": rec.get("timestamp_utc"),
                    "Experiment": rec.get("experiment_name"),
                    "Model": rec.get("model_type"),
                    "Status": rec.get("status"),
                    "Split": rec.get("split_evaluated"),
                    "Seed": rec.get("seed"),
                    "Clean Acc": f"{m['accuracy']*100:.2f}%" if "accuracy" in m else "—",
                    "Macro F1": f"{m['macro_f1']*100:.2f}%" if "macro_f1" in m else "—",
                    "Train (s)": rec.get("training_time_seconds"),
                    "Budget (s)": rec.get("compute_budget_seconds"),
                    "Git Commit": rec.get("git_commit"),
                    "Protocol Hash": str(rec.get("eval_protocol_hash", ""))[:18],
                    "Error": rec.get("error_message") or "",
                }
            )
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
