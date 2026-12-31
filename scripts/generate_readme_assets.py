"""Generate concise, presentation-quality light/dark README visual assets directly
from Deplume's actual editable ``.deplume.json`` specs and public-domain 1896
Dennis historical scan.

All outputs are written to ``docs/assets/`` with zero private references and zero
technical audit clutter (no matplotlib axes, grids, or metric dumps).

Usage:
    python scripts/generate_readme_assets.py
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
from PIL import Image

from deplume import (
    DeplumeDocument,
    apply_variation,
    assemble_continuous_spine_from_doc,
    document_to_svg,
)
from deplume.stroke import expand_stroke

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs" / "assets"

LIGHT_INK = "#161519"
DARK_INK = "#f0ede6"
LIGHT_SPINE = "#2563eb"
DARK_SPINE = "#60a5fa"
LIGHT_DOT = "#dc2626"
DARK_DOT = "#fb923c"


def _compute_doc_bbox(doc: DeplumeDocument) -> tuple[float, float, float, float]:
    """Compute tight (xmin, ymin, xmax, ymax) across all expanded strokes in a document."""
    pen_map = doc.pen_map()
    pts: list[complex] = []
    for st in doc.strokes:
        pen = pen_map[st.pen_id]
        exp = expand_stroke(st, pen)
        for contour in exp.contours:
            for seg in contour:
                pts.extend([seg.p0, seg.p1, seg.p2, seg.p3])
        if len(exp.spine_pts):
            pts.extend(exp.spine_pts.tolist())
    if not pts:
        return 0.0, 0.0, float(doc.canvas.width), float(doc.canvas.height)
    arr = np.asarray(pts, dtype=np.complex128)
    return float(arr.real.min()), float(arr.imag.min()), float(arr.real.max()), float(arr.imag.max())


def _rewrite_svg_viewbox(
    svg: str,
    vx: float,
    vy: float,
    vw: float,
    vh: float,
    out_w: int,
    out_h: int,
) -> str:
    """Adjust an SVG's viewBox and intrinsic width/height for clean tight framing."""
    return re.sub(
        r'<svg\s+xmlns="http://www\.w3\.org/2000/svg"\s+width="[^"]+"\s+height="[^"]+"\s+viewBox="[^"]+">',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" '
            f'viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}">'
        ),
        svg,
        count=1,
    )


def _render_tight_svg_pair(
    doc: DeplumeDocument,
    stem: str,
    *,
    target_aspect: float | None = None,
    pad_frac: float = 0.06,
    out_width: int = 800,
    fixed_canvas_box: tuple[float, float, float, float] | None = None,
) -> None:
    """Render light and dark transparent SVGs with clean, tight framing."""
    if fixed_canvas_box is not None:
        vx, vy, vw, vh = fixed_canvas_box
    else:
        xmin, ymin, xmax, ymax = _compute_doc_bbox(doc)
        bw = max(1e-3, xmax - xmin)
        bh = max(1e-3, ymax - ymin)
        pad = max(bw, bh) * pad_frac
        vx, vy = xmin - pad, ymin - pad
        vw, vh = bw + 2.0 * pad, bh + 2.0 * pad
        if target_aspect is not None:
            cur_aspect = vw / vh
            if cur_aspect < target_aspect:
                new_w = vh * target_aspect
                vx -= 0.5 * (new_w - vw)
                vw = new_w
            elif cur_aspect > target_aspect:
                new_h = vw / target_aspect
                vy -= 0.5 * (new_h - vh)
                vh = new_h

    out_h = max(1, int(round(out_width * (vh / vw))))
    for suffix, ink in (("light", LIGHT_INK), ("dark", DARK_INK)):
        d = copy.deepcopy(doc)
        d.canvas.background = "none"
        d.canvas.ink_color = ink
        svg = document_to_svg(d)
        svg = _rewrite_svg_viewbox(svg, vx, vy, vw, vh, out_width, out_h)
        (OUT_DIR / f"{stem}_{suffix}.svg").write_text(svg)


def _render_centreline_svg_pair(
    xy: np.ndarray,
    stem: str,
    canvas_w: float,
    canvas_h: float,
    out_width: int = 560,
) -> None:
    """Render an unweighted extracted centreline spine as crisp light/dark vector SVGs."""
    out_h = int(round(out_width * (canvas_h / canvas_w)))
    # Subsample slightly if huge while keeping complete smoothness
    if len(xy) > 400:
        idx = np.linspace(0, len(xy) - 1, 400).round().astype(int)
        pts = xy[idx]
    else:
        pts = xy
    d_parts = [f"M{pts[0, 0]:.2f} {pts[0, 1]:.2f}"]
    d_parts.extend(f"L{p[0]:.2f} {p[1]:.2f}" for p in pts[1:])
    path_d = " ".join(d_parts)
    x0, y0 = float(pts[0, 0]), float(pts[0, 1])
    x1, y1 = float(pts[-1, 0]), float(pts[-1, 1])

    for suffix, stroke_col, end_col in (
        ("light", LIGHT_SPINE, LIGHT_DOT),
        ("dark", DARK_SPINE, DARK_DOT),
    ):
        svg = "\n".join(
            [
                '<?xml version="1.0" encoding="UTF-8"?>',
                (
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_width}" height="{out_h}" '
                    f'viewBox="0 0 {canvas_w:.2f} {canvas_h:.2f}">'
                ),
                (
                    f'  <path d="{path_d}" fill="none" stroke="{stroke_col}" '
                    f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
                ),
                f'  <circle cx="{x0:.2f}" cy="{y0:.2f}" r="4.0" fill="{stroke_col}"/>',
                f'  <circle cx="{x1:.2f}" cy="{y1:.2f}" r="4.0" fill="{end_col}"/>',
                "</svg>",
                "",
            ]
        )
        (OUT_DIR / f"{stem}_{suffix}.svg").write_text(svg)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Hero Ornamental Flourish (from editable double-cartouche spec)
    # ------------------------------------------------------------------
    hero_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "transfer" / "transfer_v2_double_cartouche_whorls.deplume.json").read_text()
    )
    _render_tight_svg_pair(hero_doc, "hero_flourish", pad_frac=0.05, out_width=920)
    print("Wrote docs/assets/hero_flourish_{light,dark}.svg")

    # ------------------------------------------------------------------
    # 2. 4-Stage Pipeline Sequence (Dennis 1896 outer-wing 8-loop train)
    #    1) Historical reference crop (public domain 1896 scan)
    #    2) Extracted unweighted centreline
    #    3) Fitted first-class variable-width strokes
    #    4) Edited / generated variant (apply_variation: 10 loops, rotated, stronger swell)
    # ------------------------------------------------------------------
    # Stage 1: Public-domain 1896 W. E. Dennis scan crop [1280, 340, 1650, 660] -> 370x320
    src_img = Image.open(REPO / "corpus" / "sources" / "dennis_1896_swan_flourish_img7876.jpeg").convert("RGB")
    crop = src_img.crop((1280, 340, 1650, 660))
    crop.resize((560, int(round(560 * 320 / 370))), Image.Resampling.LANCZOS).save(
        OUT_DIR / "pipeline_01_historical_ref.jpg", quality=92, subsampling=0, optimize=True
    )
    print("Wrote docs/assets/pipeline_01_historical_ref.jpg")

    # Stage 2: Extracted unweighted centreline from isolated recovery
    iso_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "isolated" / "d1896_loops_wing_outer.deplume.json").read_text()
    )
    spine, _ = assemble_continuous_spine_from_doc(
        iso_doc, max_bridge_gap_px=10.0, n_samples=520, smooth_sigma_px=2.2
    )
    _render_centreline_svg_pair(
        spine.xy,
        "pipeline_02_extracted_centreline",
        canvas_w=float(iso_doc.canvas.width),
        canvas_h=float(iso_doc.canvas.height),
        out_width=560,
    )
    print("Wrote docs/assets/pipeline_02_extracted_centreline_{light,dark}.svg")

    # Stage 3: Fitted first-class variable-width intrinsic stroke (same 370x320 frame)
    fit_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "fits" / "hero_calibration" / "d1896_loops_wing_outer_intrinsic_fit.deplume.json").read_text()
    )
    _render_tight_svg_pair(
        fit_doc,
        "pipeline_03_fitted_strokes",
        fixed_canvas_box=(0.0, 0.0, float(fit_doc.canvas.width), float(fit_doc.canvas.height)),
        out_width=560,
    )
    print("Wrote docs/assets/pipeline_03_fitted_strokes_{light,dark}.svg")

    # Stage 4: Directly edited / generated variant from compact fitted model
    # (10 loops instead of 8, +22% pressure, arched carrier tilt -> clearly new yet same penmanship)
    compact_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "fits" / "intrinsic_corpus" / "d1896_loops_wing_outer_compact.deplume.json").read_text()
    )
    edited_doc = apply_variation(
        compact_doc,
        loop_count=10,
        pressure_scale=1.35,
        rotation_deg=-10.0,
    )
    # Gently arch the carrier curvature and keep nib shading aligned to the rotated flourish
    st_ed = edited_doc.strokes[0]
    if st_ed.intrinsic_spine is not None:
        st_ed.intrinsic_spine.carrier_kappa = [0.65, 1.35, -1.8]
    if st_ed.continuous_width is not None:
        st_ed.continuous_width.theta_shade_deg = float(st_ed.continuous_width.theta_shade_deg) - 10.0
    _render_tight_svg_pair(
        edited_doc,
        "pipeline_04_edited_result",
        target_aspect=370.0 / 320.0,
        pad_frac=0.05,
        out_width=560,
    )
    print("Wrote docs/assets/pipeline_04_edited_result_{light,dark}.svg")

    # ------------------------------------------------------------------
    # 3. Four Strongest Non-Bird Transfer Examples (uniform 16:10 cards)
    # ------------------------------------------------------------------
    transfers = [
        ("transfer_01_arched_garland", "transfer_v2_arched_botanical_loops_10.deplume.json"),
        ("transfer_02_s_curved_ribbon", "transfer_v2_s_curved_ribbon_loops_12.deplume.json"),
        ("transfer_03_heraldic_crest", "transfer_v2_radial_heraldic_crest_fan.deplume.json"),
        ("transfer_04_nested_medallion", "transfer_v2_kidney_inflected_medallion_4t.deplume.json"),
    ]
    for stem, filename in transfers:
        doc = DeplumeDocument.model_validate_json((REPO / "corpus" / "transfer" / filename).read_text())
        _render_tight_svg_pair(doc, stem, target_aspect=1.6, pad_frac=0.08, out_width=720)
        print(f"Wrote docs/assets/{stem}_{{light,dark}}.svg")


if __name__ == "__main__":
    main()
