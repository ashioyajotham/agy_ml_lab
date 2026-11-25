"""Plotly visualization builders shared by CLI artifact exports and the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    *,
    title: str = "Validation Confusion Matrix",
) -> go.Figure:
    """Build an annotated 10x10 confusion matrix heatmap."""
    matrix = np.asarray(cm, dtype=np.int64)
    labels = [str(i) for i in range(matrix.shape[0])]
    row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    norm = matrix / row_sums

    text = [
        [f"{matrix[r, c]}" if matrix[r, c] > 0 else "" for c in range(matrix.shape[1])]
        for r in range(matrix.shape[0])
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=norm,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale="Blues",
            zmin=0.0,
            zmax=1.0,
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{text}<br>Row Recall: %{z:.1%}<extra></extra>",
            colorbar={"title": "Recall", "tickformat": ".0%"},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Digit",
        yaxis_title="True Digit",
        yaxis={"autorange": "reversed", "dtick": 1},
        xaxis={"dtick": 1},
        height=460,
        margin={"l": 50, "r": 30, "t": 55, "b": 50},
    )
    return fig


def plot_condition_leaderboard(
    records: list[dict[str, Any]],
    *,
    condition: str = "clean",
    condition_label: str = "Clean",
) -> go.Figure:
    """Horizontal accuracy comparison bar chart across models for a chosen condition."""
    rows: list[tuple[str, float, float]] = []
    for rec in records:
        if rec.get("status") != "completed":
            continue
        rob = rec.get("robustness") or {}
        if condition in rob:
            acc = float(rob[condition]["accuracy"])
            drop = float(rob[condition].get("accuracy_drop_pp", 0.0))
        elif condition == "clean" and rec.get("metrics"):
            acc = float(rec["metrics"]["accuracy"])
            drop = 0.0
        else:
            continue
        rows.append((rec["experiment_name"], acc * 100.0, drop))

    rows.sort(key=lambda item: item[1], reverse=False)
    names = [r[0] for r in rows]
    accs = [r[1] for r in rows]
    drops = [r[2] for r in rows]

    palette = ["#4f46e5" if i == len(rows) - 1 else "#64748b" for i in range(len(rows))]
    text_labels = [
        f"{acc:.1f}%" if condition == "clean" else f"{acc:.1f}% ({-drop:+.1f} pp)"
        for acc, drop in zip(accs, drops, strict=True)
    ]

    fig = go.Figure(
        go.Bar(
            x=accs,
            y=names,
            orientation="h",
            marker_color=palette,
            text=text_labels,
            textposition="outside",
            hovertemplate="%{y}<br>Accuracy: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Validation Accuracy — {condition_label}",
        xaxis={"title": "Accuracy (%)", "range": [0, 108]},
        yaxis={"title": ""},
        height=max(260, 72 * max(len(rows), 2)),
        margin={"l": 20, "r": 90, "t": 50, "b": 45},
    )
    return fig


def plot_robustness_heatmap(
    records: list[dict[str, Any]],
    *,
    condition_order: list[str] | None = None,
) -> go.Figure:
    """Heatmap of validation accuracy across models (rows) x perturbation conditions (cols)."""
    completed = [r for r in records if r.get("status") == "completed" and r.get("robustness")]
    if not completed:
        return go.Figure()

    if condition_order is None:
        condition_order = list(completed[0]["robustness"].keys())

    col_labels = [
        completed[0]["robustness"].get(c, {}).get("label", c) for c in condition_order
    ]
    model_names = [r["experiment_name"] for r in completed]
    z = []
    text = []
    for rec in completed:
        row_z = []
        row_t = []
        for cond in condition_order:
            val = rec["robustness"].get(cond, {}).get("accuracy")
            if val is None:
                row_z.append(np.nan)
                row_t.append("—")
            else:
                pct = float(val) * 100.0
                row_z.append(pct)
                row_t.append(f"{pct:.1f}%")
        z.append(row_z)
        text.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=col_labels,
            y=model_names,
            text=text,
            texttemplate="%{text}",
            colorscale="RdYlGn",
            zmin=35.0,
            zmax=100.0,
            colorbar={"title": "Accuracy (%)"},
            hovertemplate="Model: %{y}<br>Condition: %{x}<br>Accuracy: %{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Robustness Matrix — Accuracy Across Distribution Shifts",
        xaxis={"tickangle": -25},
        height=max(320, 75 * len(completed) + 120),
        margin={"l": 30, "r": 30, "t": 55, "b": 90},
    )
    return fig


def plot_digit_grid(
    images: list[np.ndarray | list[list[float]]],
    titles: list[str],
    *,
    cols: int = 4,
    figure_title: str = "Digit Samples",
) -> go.Figure:
    """Render a grid of 8x8 grayscale handwritten digits."""
    n = len(images)
    if n == 0:
        return go.Figure()
    cols = max(1, min(cols, n))
    rows = int(np.ceil(n / cols))

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles[:n],
        horizontal_spacing=0.06,
        vertical_spacing=0.18,
    )
    for idx, img in enumerate(images):
        r = idx // cols + 1
        c = idx % cols + 1
        arr = np.asarray(img, dtype=np.float64).reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=arr,
                colorscale="Gray_r",
                zmin=0.0,
                zmax=16.0,
                showscale=False,
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
        fig.update_yaxes(
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            autorange="reversed",
            scaleanchor=f"x{idx + 1 if idx > 0 else ''}",
            row=r,
            col=c,
        )

    fig.update_annotations(font_size=11)
    fig.update_layout(
        title=figure_title,
        height=max(240, rows * 185 + 65),
        margin={"l": 16, "r": 16, "t": 60, "b": 16},
    )
    return fig


def save_figure_html(fig: go.Figure, path: Path) -> Path:
    """Export an interactive Plotly figure to standalone HTML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path
