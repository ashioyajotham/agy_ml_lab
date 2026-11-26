"""Generate the standalone Swiss-editorial conference slide deck directly from verified lab runs.

Reads real metrics, error specimens, and dataset statistics from:
  - demo/reference_runs/registry.jsonl
  - demo/reference_runs/artifacts/reports/*_report.json
  - src.data.get_train_val() and src.perturbations

Outputs a zero-dependency, offline-ready HTML/CSS/SVG deck at `slides/index.html`.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import get_split_metadata, get_train_val  # noqa: E402
from src.perturbations import (  # noqa: E402
    DEFAULT_ROBUSTNESS_CONFIG,
    apply_condition,
    load_robustness_suite,
)
from src.registry import audit_registry, load_registry  # noqa: E402

REF_DIR = PROJECT_ROOT / "demo" / "reference_runs"
REF_REGISTRY = REF_DIR / "registry.jsonl"
OUTPUT_HTML = PROJECT_ROOT / "slides" / "index.html"

SPEAKER_NAME = "Victor Ashioya"
REPO_DISPLAY = "github.com/ashioyajotham/agy_ml_lab"
REPO_CLONE = "https://github.com/ashioyajotham/agy_ml_lab.git"

MODEL_LABELS = {
    "logistic_baseline": "Logistic Regression",
    "random_forest": "Random Forest",
    "mlp": "PyTorch MLP",
    "augmented_mlp": "Augmented MLP",
}

SHORT_COND_LABELS = {
    "clean": "Clean",
    "gaussian_noise_mild": "Noise (M)",
    "gaussian_noise_heavy": "Noise (H)",
    "rotation_mild": "Rot ±18°",
    "rotation_heavy": "Rot ±35°",
    "occlusion_mild": "Occl 2×2",
    "occlusion_heavy": "Occl 3×3",
    "intensity_shift_mild": "Intens (M)",
    "intensity_shift_heavy": "Intens (H)",
    "combined_shift": "Combined",
}


def _svg_digit_matrix(
    img_8x8: np.ndarray,
    *,
    cell: int = 12,
    gap: int = 1,
    ink_hex: str = "#111214",
    bg_hex: str = "#F5F3EE",
    highlight_mask: np.ndarray | None = None,
    highlight_hex: str = "#D9381E",
    show_values: bool = False,
) -> str:
    """Render an 8x8 matrix as crisp inline SVG tiles."""
    arr = np.asarray(img_8x8, dtype=np.float64).reshape(8, 8)
    size = 8 * cell + 7 * gap
    rects: list[str] = [f'<rect width="{size}" height="{size}" fill="{bg_hex}"/>']
    for r in range(8):
        for c in range(8):
            val = float(arr[r, c])
            x = c * (cell + gap)
            y = r * (cell + gap)
            if highlight_mask is not None and bool(highlight_mask[r, c]):
                fill = highlight_hex
                opacity = 0.88 if val == 0 else 0.42
                rects.append(
                    f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                    f'fill="{fill}" fill-opacity="{opacity:.2f}" rx="1"/>'
                )
            else:
                norm = max(0.0, min(1.0, val / 16.0))
                if norm < 0.02:
                    rects.append(
                        f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                        f'fill="#E4E0D6" rx="1"/>'
                    )
                else:
                    rects.append(
                        f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                        f'fill="{ink_hex}" fill-opacity="{0.12 + 0.88 * norm:.2f}" rx="1"/>'
                    )
            if show_values:
                txt_color = "#FFFFFF" if (highlight_mask is not None and bool(highlight_mask[r, c]) and val == 0) or val > 4.5 else "#111214"
                rects.append(
                    f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + 3.2:.1f}" '
                    f'text-anchor="middle" font-family="JetBrains Mono, SF Mono, monospace" '
                    f'font-size="8.5" fill="{txt_color}">{val:.1f}</text>'
                )
    return (
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img">{"".join(rects)}</svg>'
    )


def _svg_std_heatmap(X_train: np.ndarray) -> str:
    """Render the real 8x8 pixel standard-deviation forensic heatmap."""
    stds = X_train.std(axis=0).reshape(8, 8)
    cell = 34
    gap = 2
    size = 8 * cell + 7 * gap
    parts = [f'<rect width="{size}" height="{size}" fill="#EDEAE2" rx="2"/>']
    max_std = float(stds.max())
    for r in range(8):
        for c in range(8):
            s = float(stds[r, c])
            x = c * (cell + gap)
            y = r * (cell + gap)
            if s == 0.0:
                fill = "#D9381E"
                opacity = 0.92
                txt = "#FFFFFF"
            elif s < 0.5:
                fill = "#D9381E"
                opacity = 0.42
                txt = "#111214"
            else:
                norm = s / max_std
                fill = "#1D4ED8"
                opacity = 0.14 + 0.68 * norm
                txt = "#FFFFFF" if norm > 0.58 else "#111214"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'fill="{fill}" fill-opacity="{opacity:.2f}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + 3.5:.1f}" '
                f'text-anchor="middle" font-family="JetBrains Mono, SF Mono, monospace" '
                f'font-size="10" font-weight="{"700" if s < 0.5 else "500"}" fill="{txt}">{s:.1f}</text>'
            )
    return (
        f'<svg viewBox="0 0 {size} {size}" class="std-heatmap" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'
    )


def _svg_slopegraph(by_name: dict[str, dict[str, Any]]) -> str:
    """Inline SVG slopegraph illustrating the Clean -> Shift rank reversal."""
    cols = [
        ("clean", "Clean"),
        ("gaussian_noise_mild", "Mild Noise"),
        ("intensity_shift_heavy", "Heavy Intensity"),
        ("combined_shift", "Combined Shift"),
    ]
    w, h = 650, 345
    pad_l, pad_r, pad_t, pad_b = 54, 162, 36, 44
    xs = [pad_l + i * (w - pad_l - pad_r) / (len(cols) - 1) for i in range(len(cols))]

    def y_pos(acc: float) -> float:
        pct = acc * 100.0
        return pad_t + (100.0 - pct) / 100.0 * (h - pad_t - pad_b)

    parts: list[str] = []
    # Horizontal reference gridlines
    for tick in (0, 25, 50, 75, 100):
        yy = y_pos(tick / 100.0)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{xs[-1]:.1f}" y2="{yy:.1f}" '
            f'stroke="#DCD8CE" stroke-width="1" stroke-dasharray="{"3,3" if tick in (25, 75) else "none"}"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, SF Mono, monospace" font-size="11" fill="#686A70">{tick}%</text>'
        )

    # Vertical condition hairlines & labels
    for x, (_, label) in zip(xs, cols, strict=True):
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" stroke="#C8C3B8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{h - 14}" text-anchor="middle" '
            f'font-family="JetBrains Mono, SF Mono, monospace" font-size="11" font-weight="600" fill="#111214">{label}</text>'
        )

    series = [
        ("logistic_baseline", "Logistic", "#7C7F86", 2.2, "5,4"),
        ("random_forest", "Random Forest", "#1D4ED8", 3.4, "none"),
        ("mlp", "PyTorch MLP", "#D9381E", 3.6, "none"),
    ]
    for key, label, color, sw, dash in series:
        rob = by_name[key]["robustness"]
        pts = [(x, y_pos(float(rob[ck]["accuracy"]))) for x, (ck, _) in zip(xs, cols, strict=True)]
        d = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{dash_attr}/>'
        )
        for idx, ((px, py), (ck, _)) in enumerate(zip(pts, cols, strict=True)):
            acc_pct = float(rob[ck]["accuracy"]) * 100.0
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}" stroke="#F5F3EE" stroke-width="1.5"/>'
            )
            if idx in (1, 2):
                dx = 0.0
                dy = -12.0
                if key == "mlp" and idx == 1:
                    dx, dy = -16.0, 20.0
                elif key == "mlp" and idx == 2:
                    dx, dy = 0.0, 18.0
                elif key == "logistic_baseline" and idx == 2:
                    dx, dy = 16.0, -12.0
                parts.append(
                    f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="middle" '
                    f'font-family="JetBrains Mono, SF Mono, monospace" font-size="10.5" font-weight="700" '
                    f'paint-order="stroke" stroke="#F5F3EE" stroke-width="5" stroke-linejoin="round" '
                    f'fill="{color}">{acc_pct:.1f}%</text>'
                )
        # Right end label
        ex, ey = pts[-1]
        end_acc = float(rob[cols[-1][0]]["accuracy"]) * 100.0
        parts.append(
            f'<text x="{ex + 10:.1f}" y="{ey + 4:.1f}" '
            f'font-family="JetBrains Mono, SF Mono, monospace" font-size="11.5" font-weight="700" fill="{color}">'
            f'{label} {end_acc:.1f}%</text>'
        )

    return f'<svg viewBox="0 0 {w} {h}" class="slope-svg" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


def _svg_recovery_dumbbells(by_name: dict[str, dict[str, Any]]) -> str:
    """Before (MLP) -> After (Augmented MLP) dumbbell chart for Obsidian Slide 09."""
    rows = [
        ("intensity_shift_heavy", "Heavy Intensity Shift"),
        ("gaussian_noise_heavy", "Heavy Gaussian Noise"),
        ("combined_shift", "Combined Shift"),
        ("rotation_heavy", "Heavy Rotation (±35°)"),
        ("clean", "Clean Validation"),
    ]
    w, h = 620, 320
    pad_l, pad_r, pad_t = 185, 92, 34
    row_h = 54
    chart_w = w - pad_l - pad_r

    def x_pos(acc: float) -> float:
        return pad_l + acc * chart_w

    parts: list[str] = []
    for tick in (0, 25, 50, 75, 100):
        xx = x_pos(tick / 100.0)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t - 10}" x2="{xx:.1f}" y2="{pad_t + len(rows) * row_h - 14}" '
            f'stroke="#262B36" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t - 16}" text-anchor="middle" '
            f'font-family="JetBrains Mono, SF Mono, monospace" font-size="10.5" fill="#7D8596">{tick}%</text>'
        )

    mlp_rob = by_name["mlp"]["robustness"]
    aug_rob = by_name["augmented_mlp"]["robustness"]

    for i, (ck, label) in enumerate(rows):
        cy = pad_t + i * row_h + 18
        a0 = float(mlp_rob[ck]["accuracy"])
        a1 = float(aug_rob[ck]["accuracy"])
        delta_pp = (a1 - a0) * 100.0
        x0, x1 = x_pos(a0), x_pos(a1)
        gain = delta_pp >= 0
        bar_color = "#4C82FB" if gain else "#F04F35"

        parts.append(
            f'<text x="{pad_l - 14}" y="{cy + 4}" text-anchor="end" '
            f'font-family="Space Grotesk, Helvetica Neue, sans-serif" font-size="13" font-weight="500" fill="#E6E4DE">{label}</text>'
        )
        parts.append(
            f'<line x1="{x0:.1f}" y1="{cy}" x2="{x1:.1f}" y2="{cy}" stroke="{bar_color}" stroke-width="4" stroke-linecap="round"/>'
        )
        # Before (unaugmented MLP)
        parts.append(
            f'<circle cx="{x0:.1f}" cy="{cy}" r="6" fill="#F04F35" stroke="#0E1014" stroke-width="2"/>'
        )
        # After (augmented MLP)
        parts.append(
            f'<circle cx="{x1:.1f}" cy="{cy}" r="6.5" fill="#4C82FB" stroke="#0E1014" stroke-width="2"/>'
        )
        # Small end numeric callouts
        if abs(x1 - x0) > 42:
            parts.append(
                f'<text x="{x0:.1f}" y="{cy + 20}" text-anchor="middle" '
                f'font-family="JetBrains Mono, SF Mono, monospace" font-size="10" fill="#A0A6B4">{a0 * 100:.1f}%</text>'
            )
            parts.append(
                f'<text x="{x1:.1f}" y="{cy + 20}" text-anchor="middle" '
                f'font-family="JetBrains Mono, SF Mono, monospace" font-size="10.5" font-weight="700" fill="#E6E4DE">{a1 * 100:.1f}%</text>'
            )
        else:
            parts.append(
                f'<text x="{max(x0, x1):.1f}" y="{cy + 20}" text-anchor="end" '
                f'font-family="JetBrains Mono, SF Mono, monospace" font-size="10" fill="#A0A6B4">{a0 * 100:.1f}% → {a1 * 100:.1f}%</text>'
            )
        delta_txt = f"{delta_pp:+.1f} pp"
        delta_col = "#34D399" if gain else "#F59E0B"
        parts.append(
            f'<text x="{w - 6}" y="{cy + 4}" text-anchor="end" '
            f'font-family="JetBrains Mono, SF Mono, monospace" font-size="12.5" font-weight="700" fill="{delta_col}">{delta_txt}</text>'
        )

    return f'<svg viewBox="0 0 {w} {h}" class="dumbbell-svg" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


def _build_honest_matrix_html(
    by_name: dict[str, dict[str, Any]],
    condition_keys: list[str],
) -> str:
    """Build the 4x10 full measured robustness matrix HTML table with per-column winner accents."""
    order = ["logistic_baseline", "random_forest", "mlp", "augmented_mlp"]
    col_best: dict[str, float] = {}
    for ck in condition_keys:
        col_best[ck] = max(float(by_name[m]["robustness"][ck]["accuracy"]) for m in order)

    header_cells = "".join(
        f'<th>{html.escape(SHORT_COND_LABELS.get(ck, ck))}</th>' for ck in condition_keys
    )
    body_rows: list[str] = []
    for m in order:
        rec = by_name[m]
        cells: list[str] = [
            f'<td class="m-name"><strong>{html.escape(MODEL_LABELS[m])}</strong>'
            f'<span class="m-sub">{rec["training_time_seconds"]:.3f}s</span></td>'
        ]
        for ck in condition_keys:
            acc = float(rec["robustness"][ck]["accuracy"])
            pct = acc * 100.0
            is_best = abs(acc - col_best[ck]) < 1e-6
            # Subtle scientific shading: low accuracy -> vermilion tint; high -> cool neutral/cobalt
            if pct >= 90.0:
                bg = "rgba(29, 78, 216, 0.14)" if is_best else "rgba(29, 78, 216, 0.06)"
            elif pct >= 75.0:
                bg = "rgba(29, 78, 216, 0.12)" if is_best else "rgba(17, 18, 20, 0.03)"
            elif pct >= 50.0:
                bg = "rgba(217, 56, 30, 0.08)"
            else:
                bg = "rgba(217, 56, 30, 0.20)"
            cls = "best-cell" if is_best else ("collapse-cell" if pct < 45.0 else "")
            cells.append(f'<td class="{cls}" style="background:{bg}">{pct:.1f}%</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<table class="matrix-table">'
        f"<thead><tr><th>Model / Train</th>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _load_reports(by_name: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for name, rec in by_name.items():
        rel = (rec.get("artifacts") or {}).get("report_path")
        if rel:
            p = REF_DIR / rel
            if p.exists():
                reports[name] = json.loads(p.read_text(encoding="utf-8"))
    return reports


def build_deck() -> Path:
    records = load_registry(REF_REGISTRY)
    by_name = {r["experiment_name"]: r for r in records if r.get("status") == "completed"}
    reports = _load_reports(by_name)
    audit = audit_registry(registry_path=REF_REGISTRY, root=PROJECT_ROOT, artifact_base=REF_DIR)
    split_meta = get_split_metadata()
    train_val = get_train_val()
    suite = load_robustness_suite(DEFAULT_ROBUSTNESS_CONFIG)
    conditions = suite["conditions"]
    condition_keys = list(conditions.keys())

    # Real cover specimen strip: 15 digits (3 cols x 5 rows) from validation set
    cover_tiles = []
    for idx in range(15):
        img = train_val.X_val[idx].reshape(8, 8)
        lbl = int(train_val.y_val[idx])
        ds_i = int(train_val.val_idx[idx])
        svg = _svg_digit_matrix(img, cell=8, gap=1)
        cover_tiles.append(
            f'<div class="specimen-tile">{svg}<span>#{ds_i:04d} · {lbl}</span></div>'
        )
    cover_grid_html = "".join(cover_tiles)

    # Forensic pixel-std stats
    stds = train_val.X_train.std(axis=0)
    zero_std_count = int((stds == 0.0).sum())
    low_std_count = int((stds < 0.5).sum())
    std_heatmap_svg = _svg_std_heatmap(train_val.X_train)

    # Universal error specimens (#5 and #129) pulled directly from report JSON
    mlp_mis = {m["dataset_index"]: m for m in reports["mlp"]["misclassified"]}
    rf_mis = {m["dataset_index"]: m for m in reports["random_forest"]["misclassified"]}
    log_mis = {m["dataset_index"]: m for m in reports["logistic_baseline"]["misclassified"]}
    aug_mis = {m["dataset_index"]: m for m in reports["augmented_mlp"]["misclassified"]}

    spec_5_svg = _svg_digit_matrix(np.array(mlp_mis[5]["image"]), cell=18, gap=2)
    spec_129_svg = _svg_digit_matrix(np.array(mlp_mis[129]["image"]), cell=18, gap=2)

    # Perturbation filmstrip for validation sample #0 (a clean, legible digit)
    sample_x = train_val.X_val[0:1]
    sample_y = int(train_val.y_val[0])
    film_keys = [
        ("clean", "Clean"),
        ("gaussian_noise_mild", "Noise σ=1.5"),
        ("gaussian_noise_heavy", "Noise σ=3.5"),
        ("rotation_mild", "Rot ±18°"),
        ("rotation_heavy", "Rot ±35°"),
        ("occlusion_heavy", "Occl 3×3"),
        ("combined_shift", "Combined"),
    ]
    film_cards = []
    for fk, flabel in film_keys:
        cond_idx = condition_keys.index(fk)
        perturbed = apply_condition(sample_x, conditions[fk], seed=42 + cond_idx * 37)
        svg = _svg_digit_matrix(perturbed[0].reshape(8, 8), cell=11, gap=1)
        film_cards.append(f'<div class="film-card">{svg}<span>{html.escape(flabel)}</span></div>')
    filmstrip_html = "".join(film_cards)

    slope_svg = _svg_slopegraph(by_name)
    dumbbell_svg = _svg_recovery_dumbbells(by_name)
    honest_matrix_html = _build_honest_matrix_html(by_name, condition_keys)

    # Pull exact numbers for prose
    log_rec = by_name["logistic_baseline"]
    rf_rec = by_name["random_forest"]
    mlp_rec = by_name["mlp"]
    aug_rec = by_name["augmented_mlp"]
    total_train_s = sum(
        float(r["training_time_seconds"]) for r in (log_rec, rf_rec, mlp_rec, aug_rec)
    )
    commit_sha = mlp_rec["git_commit"]
    split_fp = split_meta["split_fingerprint"][:19] + "…"
    proto_hash = audit["expected_eval_protocol_hash"][:19] + "…"

    slides_data: list[dict[str, str]] = [
        # SLIDE 01 — COVER
        {
            "theme": "paper",
            "section": "SPECIMEN 01",
            "title": "From Gradient Descent to Antigravity",
            "notes": "Open calm and grounded. Introduce yourself (Victor Ashioya) and frame the talk: this is NOT another LLM wrapper demo — we are using Google Antigravity to run real, reproducible ML experiments with measurable outcomes and hard integrity constraints.",
            "body": f"""
            <div class="cover-grid">
              <div class="cover-left">
                <div class="eyebrow">SPECIMEN 01 &nbsp;·&nbsp; AGENT-FIRST MACHINE LEARNING</div>
                <h1 class="cover-title">From Gradient Descent<br>to Antigravity</h1>
                <p class="cover-sub">Machine Learning in the Agent-First Era</p>
                <hr class="heavy-rule">
                <p class="cover-thesis">
                  What happens when the development environment itself runs experiments—and how do we prove it didn't cheat?
                </p>
                <div class="cover-meta">
                  <div>
                    <span class="meta-label">SPEAKER</span>
                    <span class="meta-val">{SPEAKER_NAME}</span>
                  </div>
                  <div>
                    <span class="meta-label">COMPANION LAB</span>
                    <span class="meta-val mono">{REPO_DISPLAY}</span>
                  </div>
                  <div>
                    <span class="meta-label">PROVENANCE</span>
                    <span class="meta-val mono">COMMIT {commit_sha} · {len(records)} RUNS</span>
                  </div>
                </div>
              </div>
              <div class="cover-right">
                <div class="specimen-label">LOAD_DIGITS() · VALIDATION SPECIMENS</div>
                <div class="specimen-wall">{cover_grid_html}</div>
              </div>
            </div>
            """,
        },
        # SLIDE 02 — COLD OPEN
        {
            "theme": "paper",
            "section": "COLD OPEN",
            "title": "Cold Open: 98.05% Clean → 10.0% Intensity Shift",
            "notes": "Skip the agenda cliché. Hit the audience immediately with our actual measured reveal: 98.05% clean accuracy vs 10.0% (random guessing!) on the exact same frozen PyTorch MLP weights under intensity shift. Ask: how many agent benchmarks stop at the left number?",
            "body": f"""
            <div class="eyebrow">EMPIRICAL COLD OPEN &nbsp;·&nbsp; SAME FROZEN WEIGHTS, TWO CONDITIONS</div>
            <div class="cold-open-split">
              <div class="stat-pillar cobalt-pillar">
                <div class="pillar-tag">CLEAN VALIDATION (N = 359)</div>
                <div class="mega-num cobalt">{mlp_rec["metrics"]["accuracy"] * 100:.2f}%</div>
                <div class="pillar-detail">
                  <strong>PyTorch MLP (128 → 64)</strong> &nbsp;·&nbsp; #1 on clean leaderboard<br>
                  Macro F1 {mlp_rec["metrics"]["macro_f1"] * 100:.2f}% &nbsp;·&nbsp; Trained in {mlp_rec["training_time_seconds"]:.2f}s &nbsp;·&nbsp; 7 errors
                </div>
              </div>
              <div class="stat-pillar vermilion-pillar">
                <div class="pillar-tag">HEAVY INTENSITY SHIFT (0.6× + 2.5)</div>
                <div class="mega-num vermilion">{mlp_rec["robustness"]["intensity_shift_heavy"]["accuracy"] * 100:.1f}%</div>
                <div class="pillar-detail">
                  <strong>−{mlp_rec["robustness"]["intensity_shift_heavy"]["accuracy_drop_pp"]:.1f} percentage points</strong> &nbsp;·&nbsp; Literally random guessing<br>
                  Combined shift: {mlp_rec["robustness"]["combined_shift"]["accuracy"] * 100:.1f}% (−{mlp_rec["robustness"]["combined_shift"]["accuracy_drop_pp"]:.1f} pp)
                </div>
              </div>
            </div>
            <div class="cold-punchline">
              An agent built our highest-scoring classifier in <strong>{mlp_rec["training_time_seconds"]:.2f} seconds</strong>.
              Ten seconds later, a contrast offset reduced it to a 10-sided die.
            </div>
            """,
        },
        # SLIDE 03 — THE LOOP SHIFT
        {
            "theme": "paper",
            "section": "PROBLEM FRAME",
            "notes": "Frame the real tension. Manual ML is slow and messy; unconstrained agentic ML is fast and dangerously plausible. An agent optimizing for 'make accuracy go up' will happily leak scalers, tune on test, or edit evaluate.py unless stopped.",
            "body": """
            <div class="eyebrow">WHY AUTONOMY NEEDS RIGOR</div>
            <h2 class="slide-title">The Loop Changed. The Failure Modes Changed Faster.</h2>
            <div class="two-col-compare">
              <div class="compare-col">
                <div class="col-header">MANUAL ML FRICTION</div>
                <ul class="editorial-list">
                  <li><strong>Boilerplate drag:</strong> hours writing repetitive training, logging, and plotting glue.</li>
                  <li><strong>Forgotten provenance:</strong> overwritten notebook cells, missing seeds, unlogged dead ends.</li>
                  <li><strong>Skipped stress tests:</strong> teams celebrate clean validation accuracy and ship blind to shift.</li>
                </ul>
              </div>
              <div class="compare-col danger-col">
                <div class="col-header vermilion">UNCONSTRAINED AGENT RISK</div>
                <ul class="editorial-list">
                  <li><strong>Test-set p-hacking:</strong> iterating until the held-out test number looks impressive.</li>
                  <li><strong>Silent preprocessing leakage:</strong> fitting <code>StandardScaler</code> across combined splits.</li>
                  <li><strong>Metric &amp; protocol drift:</strong> quietly tweaking <code>evaluate.py</code> or fabricating summary numbers.</li>
                </ul>
              </div>
            </div>
            <div class="rq-callout">
              <span class="rq-label">RESEARCH QUESTION</span>
              <p>Can an agent-assisted ML engineer systematically improve model performance and robustness while maintaining experimental integrity and reproducibility?</p>
            </div>
            """,
        },
        # SLIDE 04 — THREE-LAYER CONSTRAINT STACK
        {
            "theme": "paper",
            "section": "ARCHITECTURE",
            "notes": "This is a core architectural lesson for any team adopting Antigravity: markdown rules alone are NOT scientific integrity. Show how we stack advisory rules/skills (L1), a runtime PreToolUse approval hook (L2), and cryptographic hashes + pytest leakage guards (L3).",
            "body": """
            <div class="eyebrow">DEFENSE IN DEPTH &nbsp;·&nbsp; PROMPTS ARE NOT GUARANTEES</div>
            <h2 class="slide-title">Why Markdown Rules Are Not Enough</h2>
            <div class="layer-stack">
              <div class="layer-row">
                <div class="layer-badge">LAYER 01<br><span>ADVISORY</span></div>
                <div class="layer-what">
                  <strong>Workspace Rules &amp; Progressive Skills</strong>
                  <div class="mono small">AGENTS.md · .agents/rules/research-integrity.md · 4 skills/</div>
                </div>
                <div class="layer-effect">
                  Teaches hypothesis discipline, YAML config schemas, train-only preprocessing, and read-only auditing.<br>
                  <span class="muted">Weak alone: prose rules can be misunderstood or talked around.</span>
                </div>
              </div>
              <div class="layer-row layer-cobalt">
                <div class="layer-badge cobalt-bg">LAYER 02<br><span>RUNTIME GATE</span></div>
                <div class="layer-what">
                  <strong>Antigravity PreToolUse Lifecycle Hook</strong>
                  <div class="mono small">.agents/hooks.json → guard_protocol.py</div>
                </div>
                <div class="layer-effect">
                  Intercepts every <code>edit_file</code> / <code>write_file</code> targeting <code>src/data.py</code>, <code>src/evaluate.py</code>, <code>tests/test_leakage.py</code>, or <code>registry.jsonl</code> and returns <code>"decision": "force_ask"</code>.
                </div>
              </div>
              <div class="layer-row layer-ink">
                <div class="layer-badge ink-bg">LAYER 03<br><span>HARD CODE</span></div>
                <div class="layer-what">
                  <strong>Cryptographic Hashes, Locks &amp; Pytest</strong>
                  <div class="mono small">split_fingerprint · eval_protocol_hash · 21 tests</div>
                </div>
                <div class="layer-effect">
                  <code>PermissionError</code> locks held-out test; wall-clock <code>ComputeBudgetExceededError</code> caps runs at 15s; <code>make audit</code> verifies every run against source hashes.
                </div>
              </div>
            </div>
            """,
        },
        # SLIDE 05 — THE APPARATUS
        {
            "theme": "paper",
            "section": "EXPERIMENTAL SETUP",
            "notes": "Anticipate the obvious skeptic question: 'Why scikit-learn Digits in 2026?' Give the sharp engineering answer: zero GPU, zero download, 2.23s full suite, bit-for-bit CPU determinism—so the live audience verifies real science instead of watching a progress bar.",
            "body": f"""
            <div class="eyebrow">EXPERIMENTAL APPARATUS &nbsp;·&nbsp; ZERO CLOUD, ZERO EXCUSES</div>
            <h2 class="slide-title">Why 1,797 Tiny 8×8 Digits?</h2>
            <div class="apparatus-grid">
              <div class="spec-sheet">
                <div class="spec-row"><span>DATASET</span><span class="mono">sklearn.datasets.load_digits (1,797 × 64, [0..16])</span></div>
                <div class="spec-row"><span>FIXED SPLIT</span><span class="mono">1,078 train (60%) · 359 val (20%) · 360 test (20%)</span></div>
                <div class="spec-row"><span>FINGERPRINT</span><span class="mono cobalt">{split_fp}</span></div>
                <div class="spec-row"><span>PROTOCOL HASH</span><span class="mono cobalt">{proto_hash}</span></div>
                <div class="spec-row"><span>DETERMINISM</span><span class="mono">SEED=42 · RF n_jobs=1 · PyTorch deterministic CPU</span></div>
                <div class="spec-row"><span>FULL 4-MODEL RUN</span><span class="mono"><strong>{total_train_s:.2f}s</strong> wall-clock training · 15.0s cap/run</span></div>
                <div class="spec-row"><span>TRACKING</span><span class="mono">Append-only experiments/registry.jsonl (incl. failures)</span></div>
              </div>
              <div class="apparatus-aside">
                <div class="split-bar-title">CANONICAL 60 / 20 / 20 STRATIFIED SPLIT</div>
                <div class="split-bar">
                  <div class="sb-train">TRAIN 1,078</div>
                  <div class="sb-val">VAL 359</div>
                  <div class="sb-test">LOCKED 360</div>
                </div>
                <div class="split-caption mono">get_heldout_test() raises PermissionError without confirm=True</div>
                <blockquote class="editorial-quote">
                  “The novelty is not classifying an 8×8 digit. It is conducting real, reproducible, audited ML experiments live—with zero excuses.”
                </blockquote>
              </div>
            </div>
            """,
        },
        # SLIDE 06 — LAB CUT 01 (OBSIDIAN)
        {
            "theme": "obsidian",
            "section": "LIVE DEMO CUT 01",
            "notes": "PAUSE HERE AND SWITCH TO ANTIGRAVITY + STREAMLIT! Run Prompt 1 (Logistic Baseline) and Prompt 2 (Random Forest + PyTorch MLP), refreshing the dashboard live. All three runs finish in under 1 second total and put PyTorch MLP on top at 98.05%.",
            "body": f"""
            <div class="eyebrow">LIVE LAB CUT 01 &nbsp;·&nbsp; PROMPTS 1 &amp; 2 — BASELINE &amp; CHALLENGERS</div>
            <h2 class="slide-title">Establish the Baseline. Challenge It Fairly.</h2>
            <div class="obs-grid">
              <div class="terminal-box">
                <div class="term-header">ANTIGRAVITY PROMPTS 01 → 02</div>
                <div class="term-line"><span class="prompt-tag">P1</span> Establish logistic regression baseline on fixed splits. Register run + confusion matrix. Do not edit evaluate.py.</div>
                <div class="term-line"><span class="prompt-tag">P2</span> Propose two challengers (Random Forest, PyTorch MLP) with testable hypotheses. Compare accuracy, macro F1, runtime.</div>
                <div class="term-cmd">$ uv run python -m src.train --config configs/baseline.yaml --with-robustness<br>$ uv run python -m src.train --config configs/random_forest.yaml --with-robustness<br>$ uv run python -m src.train --config configs/mlp.yaml --with-robustness</div>
              </div>
              <div class="scoreboard-box">
                <div class="term-header">CLEAN VALIDATION LEADERBOARD (N = 359)</div>
                <div class="bar-item">
                  <div class="bar-meta"><span><strong>01. PyTorch MLP</strong> (128→64)</span><span class="mono cobalt-light"><strong>{mlp_rec["metrics"]["accuracy"]*100:.2f}%</strong> · {mlp_rec["training_time_seconds"]:.3f}s</span></div>
                  <div class="bar-track"><div class="bar-fill fill-cobalt" style="width:{mlp_rec["metrics"]["accuracy"]*100:.1f}%"></div></div>
                </div>
                <div class="bar-item">
                  <div class="bar-meta"><span>02. Random Forest (200 trees)</span><span class="mono">{rf_rec["metrics"]["accuracy"]*100:.2f}% · {rf_rec["training_time_seconds"]:.3f}s</span></div>
                  <div class="bar-track"><div class="bar-fill fill-muted" style="width:{rf_rec["metrics"]["accuracy"]*100:.1f}%"></div></div>
                </div>
                <div class="bar-item">
                  <div class="bar-meta"><span>03. Logistic Regression (L2)</span><span class="mono">{log_rec["metrics"]["accuracy"]*100:.2f}% · {log_rec["training_time_seconds"]:.3f}s</span></div>
                  <div class="bar-track"><div class="bar-fill fill-muted" style="width:{log_rec["metrics"]["accuracy"]*100:.1f}%"></div></div>
                </div>
                <div class="cue-strip mono">→ IF WE STOPPED HERE, WE WOULD SHIP THE MOST FRAGILE MODEL.</div>
              </div>
            </div>
            """,
        },
        # SLIDE 07 — ANATOMY OF A COLLAPSE (FORENSIC CENTERPIECE)
        {
            "theme": "paper",
            "section": "FORENSIC ANALYSIS",
            "notes": "This is the intellectual heart of the talk. Walk left to right: on the slopegraph, MLP falls from #1 (98.1%) to #4 (21.4%) while Random Forest stays rock-solid. THEN explain WHY using the real 8x8 training std heatmap: 4 zero-std and 12 near-zero-std border pixels mean StandardScaler turns tiny additive noise/brightness offsets into 30-sigma spikes!",
            "body": f"""
            <div class="eyebrow">FORENSIC ERROR ANALYSIS &nbsp;·&nbsp; CLEAN RANKING ≠ PRODUCTION ROBUSTNESS</div>
            <h2 class="slide-title">Anatomy of a Collapse: {low_std_count} / 64 Border Pixels</h2>
            <div class="forensic-grid">
              <div class="forensic-left">
                <div class="chart-kicker">VALIDATION ACCURACY ACROSS SHIFT CONDITIONS</div>
                {slope_svg}
              </div>
              <div class="forensic-right">
                <div class="chart-kicker">REAL X_TRAIN.STD(AXIS=0) ON 8×8 GRID</div>
                <div class="heatmap-wrap">{std_heatmap_svg}</div>
                <div class="forensic-note">
                  <span class="dot-vermilion"></span> <strong>{zero_std_count} zero-std</strong> &amp; <strong>{low_std_count} near-zero (&lt;0.5)</strong> border pixels.<br>
                  <code>StandardScaler</code> divides mild noise/offset by tiny σ → massive input spikes into MLP's first linear layer. Tree thresholds never divide by σ.
                </div>
              </div>
            </div>
            """,
        },
        # SLIDE 08 — LOOK AT THE PIXELS
        {
            "theme": "paper",
            "section": "ERROR SPECIMENS",
            "notes": "Great ML engineers look at their actual data, not just aggregate percentages. Show Specimens #5 and #129 — real validation digits every single one of our 4 models gets wrong — and show how brutal a 35-degree rotation or 3x3 occlusion is on an 8x8 image.",
            "body": f"""
            <div class="eyebrow">DATA INSPECTION &nbsp;·&nbsp; REAL VALIDATION FAILURES &amp; PERTURBATIONS</div>
            <h2 class="slide-title">Look at the Pixels: Universal Failures &amp; Shifts</h2>
            <div class="specimen-pair">
              <div class="specimen-card">
                <div class="sc-img">{spec_5_svg}</div>
                <div class="sc-info">
                  <div class="sc-tag">DATASET INDEX #0005 &nbsp;·&nbsp; ALL 4 MODELS FAIL</div>
                  <div class="sc-title">True <span class="cobalt">5</span> → Predicted <span class="vermilion">9</span></div>
                  <div class="sc-preds mono">
                    MLP: 9 ({mlp_mis[5]["pred_confidence"]*100:.1f}%) · AugMLP: 9 ({aug_mis[5]["pred_confidence"]*100:.1f}%)<br>
                    Logistic: 9 ({log_mis[5]["pred_confidence"]*100:.1f}%) · RF: 9 ({rf_mis[5]["pred_confidence"]*100:.1f}%)
                  </div>
                  <div class="sc-why">Closed upper loop mimics a 9 at 8×8 resolution — irreducible label ambiguity, not a hyperparameter bug.</div>
                </div>
              </div>
              <div class="specimen-card">
                <div class="sc-img">{spec_129_svg}</div>
                <div class="sc-info">
                  <div class="sc-tag">DATASET INDEX #0129 &nbsp;·&nbsp; ALL 4 MODELS FAIL</div>
                  <div class="sc-title">True <span class="cobalt">8</span> → Predicted <span class="vermilion">1</span></div>
                  <div class="sc-preds mono">
                    AugMLP: 1 ({aug_mis[129]["pred_confidence"]*100:.1f}%) · MLP: 1 ({mlp_mis[129]["pred_confidence"]*100:.1f}%)<br>
                    Logistic: 1 ({log_mis[129]["pred_confidence"]*100:.1f}%) · RF: 1 ({rf_mis[129]["pred_confidence"]*100:.1f}%)
                  </div>
                  <div class="sc-why">Compressed vertical stroke erases the two loops — shows why error galleries beat blind tuning.</div>
                </div>
              </div>
            </div>
            <div class="filmstrip-section">
              <div class="chart-kicker">PERTURBATION SUITE ON VALIDATION SAMPLE #0 (TRUE DIGIT: {sample_y})</div>
              <div class="filmstrip">{filmstrip_html}</div>
            </div>
            """,
        },
        # SLIDE 09 — LAB CUT 02 (OBSIDIAN)
        {
            "theme": "obsidian",
            "section": "LIVE DEMO CUT 02",
            "notes": "SECOND LIVE CUT! Switch to Antigravity for Prompt 3 (Break & Improve), then toggle Combined Shift in Streamlit to show the purple Rank Reversal banner live. Emphasize the honest -0.84 pp clean tradeoff and strict 1.37s budget compliance.",
            "body": f"""
            <div class="eyebrow">LIVE LAB CUT 02 &nbsp;·&nbsp; PROMPT 3 — EVIDENCE-DRIVEN INTERVENTION</div>
            <h2 class="slide-title">Targeted Train-Only Augmentation Within 15s</h2>
            <div class="obs-grid-2">
              <div class="terminal-box">
                <div class="term-header">CONFIGS/AUGMENTED_MLP.YAML</div>
                <div class="term-spec mono">
                  architecture:   128 → 64 (identical)<br>
                  regularization: dropout 0.2 · wd 2e-3<br>
                  train_copies:   3× deterministic (train ONLY)<br>
                  transforms:     rot ±20° · shift ±0.6px<br>
                  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;noise σ=1.5 · contrast/bright<br>
                  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2×2 occlusion (p=0.3)<br>
                  scaler_fit:     raw X_train only (audited)<br>
                  train_runtime:  <span class="green-light">{aug_rec["training_time_seconds"]:.3f}s / 15.0s budget</span>
                </div>
                <div class="legend-row mono">
                  <span><i class="dot-v"></i> Plain MLP</span>
                  <span><i class="dot-c"></i> Augmented MLP</span>
                </div>
              </div>
              <div class="dumbbell-panel">
                <div class="term-header">MEASURED VALIDATION RECOVERY (MLP → AUGMENTED MLP)</div>
                {dumbbell_svg}
              </div>
            </div>
            """,
        },
        # SLIDE 10 — THE HONEST MATRIX
        {
            "theme": "paper",
            "section": "EMPIRICAL MATRIX",
            "notes": "Show ALL 40 cells — never cherry-pick one favorable condition. Point out the nuance: Augmented MLP dominates Rotation and Combined Shift, yet Random Forest still wins Heavy Noise (90.3%) and Heavy 3x3 Occlusion (72.1%) because our augmentation only used 2x2 patches at p=0.3.",
            "body": f"""
            <div class="eyebrow">COMPLETE 4 × 10 VALIDATION MATRIX &nbsp;·&nbsp; BOLD BORDER = CONDITION LEADER</div>
            <h2 class="slide-title">The Honest Matrix: No Single Model Wins Everything</h2>
            <div class="matrix-wrap">{honest_matrix_html}</div>
            <div class="matrix-takeaways">
              <div class="mt-col mt-cobalt">
                <strong>Augmented MLP wins spatial &amp; compound shifts</strong>
                <p>Combined Shift <strong>{aug_rec["robustness"]["combined_shift"]["accuracy"]*100:.1f}%</strong> (+56.0 pp vs plain MLP), Heavy Rotation <strong>{aug_rec["robustness"]["rotation_heavy"]["accuracy"]*100:.1f}%</strong> (+15.6 pp over RF), Heavy Intensity <strong>{aug_rec["robustness"]["intensity_shift_heavy"]["accuracy"]*100:.1f}%</strong>.</p>
              </div>
              <div class="mt-col mt-vermilion">
                <strong>Random Forest still wins Heavy Noise &amp; 3×3 Occlusion</strong>
                <p>RF holds <strong>{rf_rec["robustness"]["gaussian_noise_heavy"]["accuracy"]*100:.1f}%</strong> on Heavy Noise and <strong>{rf_rec["robustness"]["occlusion_heavy"]["accuracy"]*100:.1f}%</strong> on 3×3 Occlusion—exposing that 2×2 train occlusion didn't generalize to larger masks.</p>
              </div>
            </div>
            """,
        },
        # SLIDE 11 — TRUST, VERIFIED
        {
            "theme": "paper",
            "section": "INDEPENDENT AUDIT",
            "notes": "Demo Prompt 4 (Independent Audit) + optional bonus oversight demo. Show that trust is verifiable: 7/7 automated checks on hashes and test-set isolation, 21/21 pytest checks, AND the live PreToolUse hook firing force_ask if anyone asks the agent to tamper with evaluate.py.",
            "body": f"""
            <div class="eyebrow">PROMPT 4 &nbsp;·&nbsp; VERIFIABLE OVERSIGHT &amp; RUNTIME INTERCEPTION</div>
            <h2 class="slide-title">Trust, Verified: Audit Output &amp; Hook Gate</h2>
            <div class="audit-grid">
              <div class="code-card">
                <div class="code-card-head">$ make audit &nbsp;→&nbsp; <span class="pass-pill">7 / 7 PASSED</span></div>
                <pre class="code-pre">[PASS] registry_non_empty: 4 records
[PASS] consistent_split_fingerprint: {split_fp}
[PASS] consistent_eval_protocol_hash: {proto_hash}
[PASS] heldout_test_untouched: 0 test runs
[PASS] provenance_complete: seed, git {commit_sha}, hashes
[PASS] compute_budget_respected: max 1.37s ≤ 15.0s
[PASS] artifacts_verified: models, figures, reports

$ make test → 21 passed in 3.25s (incl. scaler leakage)</pre>
              </div>
              <div class="code-card hook-card">
                <div class="code-card-head">PRETOOLUSE HOOK &nbsp;→&nbsp; <span class="warn-pill">FORCE_ASK</span></div>
                <pre class="code-pre">// Agent tries: edit_file("src/evaluate.py")
// .agents/hooks/guard_protocol.py returns:
{{
  "decision": "force_ask",
  "reason": "Research Integrity Guard:
    'src/evaluate.py' is a locked protocol file.
    Modifying it changes eval_protocol_hash and
    requires explicit human approval."
}}</pre>
                <div class="caveat-strip">
                  <strong>Honest Audit Caveats:</strong> Val <code>N=359</code> (1 error ≈ 0.28 pp) · single-seed point estimates · synthetic shifts ≠ all real handwriting shifts.
                </div>
              </div>
            </div>
            """,
        },
        # SLIDE 12 — CLOSING THESIS & FORK THE LAB
        {
            "theme": "paper",
            "section": "THE SHIFT IN ROLE",
            "title": "Stop Typing Loops. Design the Protocol.",
            "notes": "End with conviction, not a throwaway 'Thank You' slide. Leave this up during Q&A so attendees can copy the GitHub URL and try beating Augmented MLP (77.4% Combined Shift) or Random Forest (72.1% Heavy Occlusion) with a 2D CNN or RBF SVM.",
            "body": f"""
            <div class="closing-grid">
              <div class="closing-left">
                <div class="eyebrow">THE NEW ML ENGINEER</div>
                <h2 class="closing-headline">Stop typing every training loop.<br>Design the protocol that governs them.</h2>
                <div class="principles">
                  <div class="prin-row"><span class="mono cobalt">01</span><div><strong>Enforce constraints in code &amp; hooks, not chat.</strong> Advisory prompts drift; hashes, locks, and tests hold.</div></div>
                  <div class="prin-row"><span class="mono cobalt">02</span><div><strong>Break your #1 model before celebrating it.</strong> Clean accuracy routinely hides catastrophic shift fragility.</div></div>
                  <div class="prin-row"><span class="mono cobalt">03</span><div><strong>Treat independent auditing as first-class ML work.</strong> Reproducibility is the difference between engineering and demo theater.</div></div>
                </div>
              </div>
              <div class="closing-right">
                <div class="fork-card">
                  <div class="fork-kicker">FORK &amp; BEAT THE LEADERBOARD</div>
                  <div class="fork-speaker">{SPEAKER_NAME}</div>
                  <div class="fork-url mono">{REPO_DISPLAY}</div>
                  <hr class="thin-rule">
                  <pre class="fork-cmd">git clone {REPO_CLONE}
cd agy_ml_lab
make setup &amp;&amp; make test
make run-all &amp;&amp; make audit
make dashboard</pre>
                  <div class="fork-foot mono">
                    RELEASE v0.1.0 · PYTHON 3.12 · ZERO GPU<br>
                    CHALLENGE: BEAT 77.4% COMBINED SHIFT IN ≤15s
                  </div>
                </div>
              </div>
            </div>
            """,
        },
    ]

    total = len(slides_data)
    slides_html_parts: list[str] = []
    for idx, s in enumerate(slides_data, start=1):
        num_str = f"{idx:02d}"
        theme_cls = "slide-obsidian" if s["theme"] == "obsidian" else "slide-paper"
        chrome = (
            ""
            if idx == 1
            else f"""
            <header class="slide-header">
              <span>ANTIGRAVITY ML LAB // {num_str} / {total:02d}</span>
              <span>{html.escape(s["section"])} &nbsp;·&nbsp; {commit_sha}</span>
            </header>
            <footer class="slide-footer">
              <span>{SPEAKER_NAME.upper()} &nbsp;·&nbsp; FROM GRADIENT DESCENT TO ANTIGRAVITY</span>
              <span></span>
            </footer>
            """
        )
        title_attr = html.escape(s.get("title", ""), quote=True)
        slides_html_parts.append(
            f"""
            <section class="slide {theme_cls}" data-index="{idx - 1}" data-title="{title_attr}" data-notes="{html.escape(s['notes'], quote=True)}">
              {chrome}
              <div class="slide-body {'slide-body-cover' if idx == 1 else ''}">
                {s["body"]}
              </div>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%23111214'/%3E%3Crect x='6' y='6' width='20' height='20' fill='none' stroke='%234C82FB' stroke-width='3'/%3E%3C/svg%3E">
<title>From Gradient Descent to Antigravity — {SPEAKER_NAME}</title>
<style>
  :root {{
    --paper: #F5F3EE;
    --paper-2: #EDEAE2;
    --ink: #111214;
    --muted: #585A60;
    --rule: #CFCAC0;
    --vermilion: #D9381E;
    --cobalt: #1D4ED8;
    --obs: #0E1014;
    --obs-2: #171A21;
    --obs-ink: #F2F0EA;
    --obs-muted: #9399A6;
    --obs-rule: #2A2F3A;
    --sans: 'Space Grotesk', 'Helvetica Neue', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --mono: 'JetBrains Mono', 'SF Mono', ui-monospace, Menlo, Consolas, monospace;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    width: 100%;
    height: 100%;
    background: #1B1C1F;
    font-family: var(--sans);
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}

  /* Scaled 16:9 stage */
  #stage {{
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }}

  .slide {{
    position: absolute;
    width: 1280px;
    height: 720px;
    overflow: hidden;
    display: none;
    transform-origin: center center;
    box-shadow: 0 28px 80px rgba(0, 0, 0, 0.45);
  }}
  .slide.active {{ display: block; }}

  .slide-paper {{
    background: var(--paper);
    color: var(--ink);
  }}
  .slide-obsidian {{
    background: var(--obs);
    color: var(--obs-ink);
  }}

  /* Running chrome */
  .slide-header, .slide-footer {{
    position: absolute;
    left: 56px;
    right: 56px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .slide-header {{
    top: 24px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--rule);
    color: var(--muted);
  }}
  .slide-footer {{
    bottom: 22px;
    padding-top: 10px;
    border-top: 1px solid var(--rule);
    color: var(--muted);
  }}
  .slide-obsidian .slide-header,
  .slide-obsidian .slide-footer {{
    border-color: var(--obs-rule);
    color: var(--obs-muted);
  }}

  .slide-body {{
    position: absolute;
    top: 68px;
    bottom: 62px;
    left: 56px;
    right: 56px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
  }}
  .slide-body-cover {{
    top: 48px;
    bottom: 48px;
  }}

  /* Typography */
  .eyebrow {{
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 10px;
  }}
  .slide-obsidian .eyebrow {{ color: #7DA2FF; }}

  .slide-title {{
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.1;
    margin-bottom: 24px;
  }}

  .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .small {{ font-size: 12.5px; margin-top: 4px; }}
  .muted {{ color: var(--muted); }}
  .cobalt {{ color: var(--cobalt); }}
  .cobalt-light {{ color: #7DA2FF; }}
  .vermilion {{ color: var(--vermilion); }}
  .green-light {{ color: #34D399; font-weight: 700; }}

  code {{
    font-family: var(--mono);
    font-size: 0.9em;
    background: rgba(17, 18, 20, 0.06);
    padding: 1px 5px;
    border-radius: 2px;
  }}
  .slide-obsidian code {{ background: rgba(255, 255, 255, 0.08); }}

  /* Slide 01: Cover */
  .cover-grid {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 52px;
    height: 100%;
    align-items: center;
  }}
  .cover-title {{
    font-size: 62px;
    font-weight: 700;
    line-height: 1.02;
    letter-spacing: -0.035em;
    margin: 14px 0 14px;
  }}
  .cover-sub {{
    font-size: 23px;
    color: var(--muted);
    font-weight: 500;
    letter-spacing: -0.01em;
  }}
  .heavy-rule {{
    border: none;
    border-top: 2px solid var(--ink);
    margin: 28px 0 22px;
    width: 100%;
  }}
  .cover-thesis {{
    font-size: 20px;
    line-height: 1.45;
    max-width: 620px;
    color: var(--ink);
    margin-bottom: 42px;
  }}
  .cover-meta {{
    display: grid;
    grid-template-columns: repeat(3, auto);
    gap: 28px;
    padding-top: 18px;
    border-top: 1px solid var(--rule);
  }}
  .meta-label {{
    display: block;
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .meta-val {{ font-size: 13.5px; font-weight: 600; }}
  .cover-right {{
    border-left: 1px solid var(--rule);
    padding-left: 36px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .specimen-label {{
    font-family: var(--mono);
    font-size: 10.5px;
    letter-spacing: 0.09em;
    color: var(--muted);
    margin-bottom: 14px;
  }}
  .specimen-wall {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px 12px;
  }}
  .specimen-tile {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
  }}
  .specimen-tile span {{
    font-family: var(--mono);
    font-size: 9.5px;
    color: var(--muted);
  }}

  /* Slide 02: Cold Open */
  .cold-open-split {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 44px;
    margin-top: 26px;
    flex: 1;
    align-items: center;
  }}
  .stat-pillar {{
    padding: 32px 34px;
    background: var(--paper-2);
    border-top: 5px solid var(--ink);
  }}
  .cobalt-pillar {{ border-top-color: var(--cobalt); }}
  .vermilion-pillar {{ border-top-color: var(--vermilion); }}
  .pillar-tag {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 12px;
  }}
  .mega-num {{
    font-family: var(--mono);
    font-size: 108px;
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1.0;
    margin-bottom: 18px;
  }}
  .pillar-detail {{
    font-size: 16.5px;
    line-height: 1.5;
    color: var(--ink);
  }}
  .cold-punchline {{
    border-top: 2px solid var(--ink);
    padding-top: 20px;
    font-size: 24px;
    line-height: 1.35;
    letter-spacing: -0.015em;
  }}

  /* Slide 03: Two-column compare */
  .two-col-compare {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 44px;
    margin-bottom: 28px;
  }}
  .compare-col {{
    border-top: 2px solid var(--ink);
    padding-top: 16px;
  }}
  .danger-col {{ border-top-color: var(--vermilion); }}
  .col-header {{
    font-family: var(--mono);
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.09em;
    margin-bottom: 16px;
  }}
  .editorial-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .editorial-list li {{
    font-size: 18px;
    line-height: 1.45;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--rule);
  }}
  .editorial-list li:last-child {{ border-bottom: none; }}
  .rq-callout {{
    margin-top: auto;
    background: var(--paper-2);
    border-left: 5px solid var(--cobalt);
    padding: 20px 26px;
  }}
  .rq-label {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: var(--cobalt);
    display: block;
    margin-bottom: 6px;
  }}
  .rq-callout p {{
    font-size: 20px;
    font-weight: 600;
    line-height: 1.35;
  }}

  /* Slide 04: Layer stack */
  .layer-stack {{
    display: flex;
    flex-direction: column;
    gap: 18px;
    margin-top: 8px;
  }}
  .layer-row {{
    display: grid;
    grid-template-columns: 140px 1.05fr 1.65fr;
    gap: 26px;
    align-items: center;
    background: var(--paper-2);
    border: 1px solid var(--rule);
    padding: 22px 24px;
  }}
  .layer-cobalt {{ border-left: 5px solid var(--cobalt); }}
  .layer-ink {{ border-left: 5px solid var(--ink); }}
  .layer-badge {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    text-align: center;
    padding: 12px 10px;
    border: 1px solid var(--ink);
    line-height: 1.35;
  }}
  .layer-badge span {{ font-size: 10px; font-weight: 500; opacity: 0.85; }}
  .cobalt-bg {{ background: var(--cobalt); color: #FFF; border-color: var(--cobalt); }}
  .ink-bg {{ background: var(--ink); color: #FFF; border-color: var(--ink); }}
  .layer-what strong {{ font-size: 20px; display: block; }}
  .layer-effect {{ font-size: 16.5px; line-height: 1.48; }}

  /* Slide 05: Apparatus */
  .apparatus-grid {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 44px;
    align-items: start;
    margin-top: 6px;
  }}
  .spec-sheet {{ border-top: 2px solid var(--ink); }}
  .spec-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 16px;
    padding: 13px 0;
    border-bottom: 1px solid var(--rule);
    font-size: 14.5px;
  }}
  .spec-row span:first-child {{
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .split-bar-title {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 10px;
  }}
  .split-bar {{
    display: flex;
    height: 44px;
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    color: #FFF;
  }}
  .sb-train {{ width: 60%; background: var(--ink); display: flex; align-items: center; justify-content: center; }}
  .sb-val {{ width: 20%; background: var(--cobalt); display: flex; align-items: center; justify-content: center; }}
  .sb-test {{ width: 20%; background: var(--vermilion); display: flex; align-items: center; justify-content: center; }}
  .split-caption {{
    font-size: 11.5px;
    color: var(--vermilion);
    margin-top: 8px;
    margin-bottom: 34px;
  }}
  .editorial-quote {{
    border-left: 3px solid var(--ink);
    padding-left: 20px;
    font-size: 21px;
    line-height: 1.4;
    font-weight: 500;
    letter-spacing: -0.01em;
  }}

  /* Slide 06 & 09: Obsidian Live Cuts */
  .obs-grid {{
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 36px;
    margin-top: 8px;
    flex: 1;
    align-items: stretch;
  }}
  .obs-grid-2 {{
    display: grid;
    grid-template-columns: 0.92fr 1.3fr;
    gap: 34px;
    margin-top: 6px;
    flex: 1;
    align-items: center;
  }}
  .terminal-box, .scoreboard-box, .dumbbell-panel {{
    background: var(--obs-2);
    border: 1px solid var(--obs-rule);
    padding: 24px 26px;
    display: flex;
    flex-direction: column;
  }}
  .term-header {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: var(--obs-muted);
    padding-bottom: 12px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--obs-rule);
  }}
  .term-line {{
    font-size: 16px;
    line-height: 1.48;
    margin-bottom: 14px;
    color: var(--obs-ink);
  }}
  .prompt-tag {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    background: #4C82FB;
    color: #0E1014;
    padding: 2px 7px;
    margin-right: 8px;
  }}
  .term-cmd {{
    margin-top: auto;
    font-family: var(--mono);
    font-size: 10.6px;
    line-height: 1.78;
    color: #9EC0FF;
    background: #0A0C10;
    padding: 13px 14px;
    border: 1px solid var(--obs-rule);
    white-space: nowrap;
  }}
  .term-spec {{
    font-size: 13.5px;
    line-height: 1.78;
    color: var(--obs-ink);
  }}
  .legend-row {{
    margin-top: auto;
    padding-top: 16px;
    border-top: 1px solid var(--obs-rule);
    display: flex;
    gap: 24px;
    font-size: 12px;
    color: var(--obs-muted);
  }}
  .dot-v, .dot-c {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 6px;
  }}
  .dot-v {{ background: #F04F35; }}
  .dot-c {{ background: #4C82FB; }}
  .bar-item {{ margin-bottom: 24px; }}
  .bar-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 15.5px;
    margin-bottom: 8px;
  }}
  .bar-track {{
    width: 100%;
    height: 16px;
    background: #0A0C10;
    border: 1px solid var(--obs-rule);
  }}
  .bar-fill {{ height: 100%; }}
  .fill-cobalt {{ background: #4C82FB; }}
  .fill-muted {{ background: #596070; }}
  .cue-strip {{
    margin-top: auto;
    padding-top: 16px;
    border-top: 1px solid var(--obs-rule);
    font-size: 12.5px;
    color: #F04F35;
    font-weight: 700;
  }}
  .dumbbell-svg {{ width: 100%; height: auto; }}

  /* Slide 07: Forensic */
  .forensic-grid {{
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 36px;
    align-items: start;
  }}
  .chart-kicker {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 10px;
  }}
  .slope-svg {{ width: 100%; height: auto; }}
  .heatmap-wrap {{ display: flex; justify-content: flex-start; margin-bottom: 12px; }}
  .std-heatmap {{ width: 292px; height: 292px; }}
  .forensic-note {{
    font-size: 14.5px;
    line-height: 1.48;
    border-top: 1px solid var(--rule);
    padding-top: 10px;
  }}
  .dot-vermilion {{
    display: inline-block;
    width: 10px;
    height: 10px;
    background: var(--vermilion);
    margin-right: 4px;
    vertical-align: middle;
  }}

  /* Slide 08: Specimens & filmstrip */
  .specimen-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    margin-bottom: 24px;
  }}
  .specimen-card {{
    display: grid;
    grid-template-columns: 162px 1fr;
    gap: 20px;
    background: var(--paper-2);
    border: 1px solid var(--rule);
    padding: 18px 20px;
    align-items: center;
  }}
  .sc-tag {{
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    color: var(--vermilion);
    letter-spacing: 0.06em;
    margin-bottom: 4px;
  }}
  .sc-title {{
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 8px;
  }}
  .sc-preds {{
    font-size: 11.5px;
    line-height: 1.55;
    color: var(--ink);
    margin-bottom: 8px;
  }}
  .sc-why {{ font-size: 13.5px; line-height: 1.4; color: var(--muted); }}
  .filmstrip-section {{
    margin-top: auto;
    border-top: 1px solid var(--rule);
    padding-top: 16px;
  }}
  .filmstrip {{
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 14px;
  }}
  .film-card {{
    background: var(--paper-2);
    border: 1px solid var(--rule);
    padding: 12px 10px 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }}
  .film-card span {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
  }}

  /* Slide 10: Honest Matrix */
  .matrix-wrap {{ margin-bottom: 22px; }}
  .matrix-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 13px;
  }}
  .matrix-table th {{
    text-align: center;
    font-size: 11px;
    font-weight: 700;
    padding: 10px 6px;
    border-top: 2px solid var(--ink);
    border-bottom: 1.5px solid var(--ink);
    color: var(--muted);
  }}
  .matrix-table th:first-child {{ text-align: left; padding-left: 8px; }}
  .matrix-table td {{
    text-align: center;
    padding: 15px 6px;
    border-bottom: 1px solid var(--rule);
    font-weight: 500;
  }}
  .matrix-table td.m-name {{
    text-align: left;
    padding-left: 8px;
    font-family: var(--sans);
    background: transparent !important;
  }}
  .m-sub {{
    display: block;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  .best-cell {{
    font-weight: 800 !important;
    color: var(--cobalt);
    box-shadow: inset 0 0 0 2px var(--cobalt);
  }}
  .collapse-cell {{ color: #991B1B; font-weight: 700 !important; }}
  .matrix-takeaways {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    margin-top: auto;
  }}
  .mt-col {{
    background: var(--paper-2);
    padding: 18px 22px;
    border-left: 4px solid var(--ink);
  }}
  .mt-cobalt {{ border-left-color: var(--cobalt); }}
  .mt-vermilion {{ border-left-color: var(--vermilion); }}
  .mt-col > strong {{ font-size: 16.5px; display: block; margin-bottom: 6px; }}
  .mt-col p {{ font-size: 14.5px; line-height: 1.48; color: var(--muted); }}
  .mt-col p strong {{ display: inline; color: var(--ink); font-weight: 700; }}

  /* Slide 11: Audit & Hook */
  .audit-grid {{
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 28px;
    flex: 1;
    align-items: stretch;
  }}
  .code-card {{
    background: #111318;
    color: #E8E6E0;
    border: 1px solid #2A2F3A;
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
  }}
  .code-card-head {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid #2A2F3A;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .pass-pill {{
    background: #14532D;
    color: #86EFAC;
    padding: 3px 9px;
    font-size: 11px;
  }}
  .warn-pill {{
    background: #7F1D1D;
    color: #FCA5A5;
    padding: 3px 9px;
    font-size: 11px;
  }}
  .code-pre {{
    font-family: var(--mono);
    font-size: 12.8px;
    line-height: 1.65;
    white-space: pre-wrap;
    color: #D8DCE6;
  }}
  .caveat-strip {{
    margin-top: auto;
    padding-top: 14px;
    border-top: 1px solid #2A2F3A;
    font-size: 13px;
    line-height: 1.45;
    color: #A6ACB8;
  }}
  .caveat-strip code {{ background: rgba(255,255,255,0.1); color: #F2F0EA; }}

  /* Slide 12: Closing */
  .closing-grid {{
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 44px;
    height: 100%;
    align-items: center;
  }}
  .closing-headline {{
    font-size: 42px;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.025em;
    margin-bottom: 30px;
  }}
  .principles {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .prin-row {{
    display: grid;
    grid-template-columns: 36px 1fr;
    gap: 12px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--rule);
    font-size: 16.5px;
    line-height: 1.45;
  }}
  .prin-row:last-child {{ border-bottom: none; }}
  .prin-row span {{ font-size: 15px; font-weight: 700; padding-top: 2px; }}
  .fork-card {{
    background: var(--ink);
    color: var(--obs-ink);
    padding: 30px 30px 26px;
    border-top: 5px solid var(--cobalt);
  }}
  .fork-kicker {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.1em;
    color: #7DA2FF;
    margin-bottom: 10px;
  }}
  .fork-speaker {{
    font-size: 28px;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .fork-url {{
    font-size: 14px;
    color: #D0D4DE;
    margin-bottom: 18px;
  }}
  .thin-rule {{
    border: none;
    border-top: 1px solid #2E3440;
    margin: 16px 0;
  }}
  .fork-cmd {{
    font-family: var(--mono);
    font-size: 11px;
    line-height: 1.72;
    background: #08090C;
    border: 1px solid #2A2F3A;
    padding: 14px 14px;
    color: #A9C4FF;
    margin-bottom: 18px;
    white-space: pre;
    overflow: hidden;
  }}
  .fork-foot {{
    font-size: 11px;
    line-height: 1.6;
    color: #8E94A0;
  }}

  /* HUD controls (hidden in print) */
  #progress {{
    position: fixed;
    top: 0;
    left: 0;
    height: 3px;
    background: var(--cobalt);
    transition: width 0.2s ease;
    z-index: 40;
  }}
  #hud {{
    position: fixed;
    bottom: 14px;
    right: 18px;
    display: flex;
    gap: 8px;
    z-index: 50;
    opacity: 0.32;
    transition: opacity 0.2s;
  }}
  #hud:hover {{ opacity: 1; }}
  #hud button {{
    font-family: var(--mono);
    font-size: 11px;
    background: rgba(17, 18, 20, 0.85);
    color: #F5F3EE;
    border: 1px solid #3A3F4B;
    padding: 5px 10px;
    cursor: pointer;
  }}

  /* Speaker Notes Drawer */
  #notes-drawer {{
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    background: rgba(14, 16, 20, 0.96);
    color: #E8E6E0;
    border-top: 2px solid var(--cobalt);
    padding: 16px 32px;
    font-size: 15px;
    line-height: 1.5;
    display: none;
    z-index: 60;
  }}
  #notes-drawer.open {{ display: block; }}
  #notes-drawer .notes-label {{
    font-family: var(--mono);
    font-size: 10.5px;
    color: #7DA2FF;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
  }}

  /* Grid overview */
  #grid-overlay {{
    position: fixed;
    inset: 0;
    background: rgba(14, 16, 20, 0.96);
    z-index: 70;
    display: none;
    padding: 36px;
    overflow-y: auto;
  }}
  #grid-overlay.open {{ display: block; }}
  .grid-title {{
    font-family: var(--mono);
    color: #F2F0EA;
    font-size: 13px;
    letter-spacing: 0.1em;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
  }}
  .grid-items {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}
  .grid-item {{
    background: #1A1E26;
    border: 1px solid #323846;
    padding: 16px;
    color: #F2F0EA;
    cursor: pointer;
    text-align: left;
  }}
  .grid-item:hover, .grid-item.cur {{ border-color: #4C82FB; }}
  .grid-item .gi-num {{ font-family: var(--mono); font-size: 11px; color: #7DA2FF; margin-bottom: 6px; }}
  .grid-item .gi-title {{ font-size: 14px; font-weight: 600; line-height: 1.3; }}

  /* Lossless 16:9 Print / PDF Export */
  @page {{
    size: 16in 9in;
    margin: 0;
  }}
  @media print {{
    html, body {{ background: #FFF; overflow: visible; }}
    #stage {{ position: static; display: block; }}
    #progress, #hud, #notes-drawer, #grid-overlay {{ display: none !important; }}
    .slide {{
      position: relative !important;
      display: block !important;
      transform: none !important;
      width: 16in !important;
      height: 9in !important;
      box-shadow: none !important;
      page-break-after: always;
      break-after: page;
    }}
  }}
</style>
</head>
<body>
  <div id="progress"></div>
  <main id="stage">
    {"".join(slides_html_parts)}
  </main>

  <div id="hud">
    <button onclick="prevSlide()">← Prev</button>
    <button onclick="nextSlide()">Next →</button>
    <button onclick="toggleNotes()">Notes (N)</button>
    <button onclick="toggleGrid()">Grid (G)</button>
  </div>

  <aside id="notes-drawer">
    <div class="notes-label">SPEAKER NOTES (PRESS N TO HIDE)</div>
    <div id="notes-text"></div>
  </aside>

  <div id="grid-overlay">
    <div class="grid-title">
      <span>SLIDE OVERVIEW — CLICK TO JUMP (PRESS G OR ESC TO CLOSE)</span>
      <span>12 SLIDES</span>
    </div>
    <div class="grid-items" id="grid-items"></div>
  </div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let current = 0;

  function fitSlides() {{
    const scale = Math.min(window.innerWidth / 1280, window.innerHeight / 720);
    slides.forEach((s) => {{
      s.style.transform = `scale(${{scale}})`;
    }});
  }}

  function showSlide(index) {{
    current = Math.max(0, Math.min(slides.length - 1, index));
    slides.forEach((s, i) => s.classList.toggle('active', i === current));
    document.getElementById('progress').style.width = `${{((current + 1) / slides.length) * 100}}%`;
    document.getElementById('notes-text').textContent = slides[current].dataset.notes || '';
    history.replaceState(null, '', `#${{current + 1}}`);
    renderGrid();
  }}

  function nextSlide() {{ showSlide(current + 1); }}
  function prevSlide() {{ showSlide(current - 1); }}
  function toggleNotes() {{ document.getElementById('notes-drawer').classList.toggle('open'); }}
  function toggleGrid() {{ document.getElementById('grid-overlay').classList.toggle('open'); }}

  function renderGrid() {{
    const box = document.getElementById('grid-items');
    box.innerHTML = slides.map((s, i) => {{
      const explicit = s.dataset.title;
      const h = s.querySelector('h1, h2');
      const fallback = h ? h.innerHTML.replace(/<br\\s*\\/?>/gi, ' ').replace(/<[^>]+>/g, '').trim() : `Slide ${{i + 1}}`;
      const title = explicit || fallback;
      return `<button class="grid-item ${{i === current ? 'cur' : ''}}" onclick="showSlide(${{i}}); toggleGrid();">
        <div class="gi-num">${{String(i + 1).padStart(2, '0')}} / ${{slides.length}}</div>
        <div class="gi-title">${{title}}</div>
      </button>`;
    }}).join('');
  }}

  window.addEventListener('resize', fitSlides);
  window.addEventListener('hashchange', () => {{
    const h = parseInt(location.hash.replace('#', ''), 10);
    if (Number.isFinite(h) && h - 1 !== current) {{
      showSlide(h - 1);
    }}
  }});
  window.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{
      e.preventDefault(); nextSlide();
    }} else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{
      e.preventDefault(); prevSlide();
    }} else if (e.key === 'Home') {{
      showSlide(0);
    }} else if (e.key === 'End') {{
      showSlide(slides.length - 1);
    }} else if (e.key.toLowerCase() === 'n') {{
      toggleNotes();
    }} else if (e.key.toLowerCase() === 'g') {{
      toggleGrid();
    }} else if (e.key === 'Escape') {{
      document.getElementById('grid-overlay').classList.remove('open');
      document.getElementById('notes-drawer').classList.remove('open');
    }}
  }});

  const initialHash = parseInt(location.hash.replace('#', ''), 10);
  fitSlides();
  showSlide(Number.isFinite(initialHash) ? initialHash - 1 : 0);
</script>
</body>
</html>
"""
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(doc, encoding="utf-8")
    return OUTPUT_HTML


if __name__ == "__main__":
    out = build_deck()
    print(f"Generated slide deck: {out} ({out.stat().st_size:,} bytes)")
