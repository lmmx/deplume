"""Build all genuine Deplume procedural SVG plates, interactive studio payloads,
brand mark/favicon derivatives, and web-sized public-domain reference images for
the Zensical documentation site under ``docs/site/assets/``.

All artwork is rendered directly from editable ``.deplume.json`` specifications or
Deplume's public Python API with zero changes to library algorithms and zero private
reference crops.

Usage:
    python docs/scripts/build_site_assets.py
"""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SITE_ASSETS = REPO / "docs" / "site" / "assets"
IMG_DIR = SITE_ASSETS / "images"
GEN_DIR = SITE_ASSETS / "generated"
GAL_DIR = GEN_DIR / "gallery"
JRN_DIR = GEN_DIR / "journal"

from deplume import (  # noqa: E402
    CanvasSpec,
    CompactLoopTrainCurvatureParams,
    ContinuousWidthSpec,
    DeplumeDocument,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    apply_variation,
    assemble_continuous_spine_from_doc,
    compact_loop_train_to_document,
    compose_intrinsic_curve_from_guides,
    document_to_svg,
    edit_stroke,
    eval_compact_loop_train,
    evaluate_continuous_width_spec,
    evaluate_intrinsic_spine_spec,
    export_document_animation,
    intrinsic_curve_to_spine_spec,
    verify_stroke_export_bounds,
)
from deplume.stroke import expand_stroke  # noqa: E402

# Existing Deplume palette (matches scripts/build_wing_plume_monogram.py)
LIGHT_INK = "#141316"
LIGHT_BG = "#FAF7F0"
LIGHT_ACCENT = "#B8470A"
LIGHT_MUTED = "#766D60"
LIGHT_LINE = "#E2DBD0"

DARK_INK = "#FAF7F0"
DARK_BG = "#111014"
DARK_ACCENT = "#F26A1B"
DARK_MUTED = "#A39B8F"
DARK_LINE = "#2C2934"

# Highlight for protected-group demonstration
LIGHT_PROTECTED = "#2E5B7C"
DARK_PROTECTED = "#7AB0D4"


def _compute_doc_bbox(doc: DeplumeDocument) -> tuple[float, float, float, float]:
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


def _frame_box(
    doc: DeplumeDocument,
    *,
    pad_frac: float = 0.06,
    target_aspect: float | None = None,
    fixed_box: tuple[float, float, float, float] | None = None,
) -> tuple[float, float, float, float]:
    if fixed_box is not None:
        return fixed_box
    xmin, ymin, xmax, ymax = _compute_doc_bbox(doc)
    bw = max(1e-3, xmax - xmin)
    bh = max(1e-3, ymax - ymin)
    pad = max(bw, bh) * pad_frac
    vx, vy = xmin - pad, ymin - pad
    vw, vh = bw + 2.0 * pad, bh + 2.0 * pad
    if target_aspect is not None:
        cur = vw / vh
        if cur < target_aspect:
            nw = vh * target_aspect
            vx -= 0.5 * (nw - vw)
            vw = nw
        elif cur > target_aspect:
            nh = vw / target_aspect
            vy -= 0.5 * (nh - vh)
            vh = nh
    return vx, vy, vw, vh


def _rewrite_svg_viewbox(svg: str, box: tuple[float, float, float, float], out_w: int) -> str:
    vx, vy, vw, vh = box
    out_h = max(1, int(round(out_w * (vh / vw))))
    return re.sub(
        r'<svg\s+xmlns="http://www\.w3\.org/2000/svg"\s+width="[^"]+"\s+height="[^"]+"\s+viewBox="[^"]+">',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" '
            f'viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}">'
        ),
        svg,
        count=1,
    )


def _render_doc_pair(
    doc: DeplumeDocument,
    out_stem: Path,
    *,
    pad_frac: float = 0.06,
    target_aspect: float | None = None,
    fixed_box: tuple[float, float, float, float] | None = None,
    out_width: int = 800,
    with_spine: bool = False,
) -> tuple[float, float, float, float]:
    """Write transparent light and dark SVG renders (and optional spine overlays)."""
    box = _frame_box(doc, pad_frac=pad_frac, target_aspect=target_aspect, fixed_box=fixed_box)
    for suffix, ink in (("light", LIGHT_INK), ("dark", DARK_INK)):
        d = copy.deepcopy(doc)
        d.canvas.background = "none"
        d.canvas.ink_color = ink
        svg = document_to_svg(d)
        svg = _rewrite_svg_viewbox(svg, box, out_width)
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{out_stem}_{suffix}.svg").write_text(svg)

    if with_spine:
        _render_doc_spine_overlay_pair(doc, Path(f"{out_stem}_spine"), box, out_width=out_width)
    return box


def _spine_path_d(pts: np.ndarray, max_pts: int = 420) -> str:
    if len(pts) < 2:
        return ""
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).round().astype(int)
        p = pts[idx]
    else:
        p = pts
    parts = [f"M{p[0, 0]:.2f} {p[0, 1]:.2f}"]
    parts.extend(f"L{x:.2f} {y:.2f}" for x, y in p[1:])
    return " ".join(parts)


def _render_doc_spine_overlay_pair(
    doc: DeplumeDocument,
    out_stem: Path,
    box: tuple[float, float, float, float],
    *,
    out_width: int = 800,
) -> None:
    vx, vy, vw, vh = box
    out_h = max(1, int(round(out_width * (vh / vw))))
    sw = max(0.8, vw / 360.0)
    dot_r = sw * 1.9
    pen_map = doc.pen_map()

    paths_d: list[str] = []
    endpoints: list[tuple[float, float, float, float]] = []
    for st in doc.strokes:
        exp = expand_stroke(st, pen_map[st.pen_id])
        if len(exp.spine_pts) >= 2:
            xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
            d = _spine_path_d(xy, max_pts=480)
            if d:
                paths_d.append(d)
                endpoints.append((float(xy[0, 0]), float(xy[0, 1]), float(xy[-1, 0]), float(xy[-1, 1])))

    for suffix, col in (("light", LIGHT_ACCENT), ("dark", DARK_ACCENT)):
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_width}" height="{out_h}" '
                f'viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}">'
            ),
        ]
        for d in paths_d:
            lines.append(
                f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw:.2f}" '
                f'stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>'
            )
        for x0, y0, x1, y1 in endpoints:
            lines.append(f'  <circle cx="{x0:.2f}" cy="{y0:.2f}" r="{dot_r:.2f}" fill="{col}" opacity="0.92"/>')
            lines.append(
                f'  <circle cx="{x1:.2f}" cy="{y1:.2f}" r="{dot_r:.2f}" fill="none" '
                f'stroke="{col}" stroke-width="{max(0.6, sw * 0.65):.2f}" opacity="0.92"/>'
            )
        lines.append("</svg>\n")
        Path(f"{out_stem}_{suffix}.svg").write_text("\n".join(lines))


def _render_protected_pair(
    doc: DeplumeDocument,
    out_stem: Path,
    *,
    protected_group: str,
    box: tuple[float, float, float, float],
    out_width: int = 640,
) -> None:
    """Render a document coloring protected strokes differently from editable flourish strokes."""
    pen_map = doc.pen_map()
    vx, vy, vw, vh = box
    out_h = max(1, int(round(out_width * (vh / vw))))
    for suffix, ink, prot in (("light", LIGHT_INK, LIGHT_PROTECTED), ("dark", DARK_INK, DARK_PROTECTED)):
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_width}" height="{out_h}" '
                f'viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}">'
            ),
        ]
        for st in doc.strokes:
            pen = pen_map[st.pen_id]
            exp = expand_stroke(st, pen)
            fill = prot if st.group == protected_group else ink
            for contour in exp.contours:
                if not contour:
                    continue
                d_parts = [f"M{contour[0].p0.real:.2f} {contour[0].p0.imag:.2f}"]
                for seg in contour:
                    d_parts.append(
                        f"C{seg.p1.real:.2f} {seg.p1.imag:.2f} "
                        f"{seg.p2.real:.2f} {seg.p2.imag:.2f} "
                        f"{seg.p3.real:.2f} {seg.p3.imag:.2f}"
                    )
                d_parts.append("Z")
                lines.append(f'  <path d="{" ".join(d_parts)}" fill="{fill}" fill-rule="nonzero"/>')
        lines.append("</svg>\n")
        Path(f"{out_stem}_{suffix}.svg").write_text("\n".join(lines))


def _save_web_jpeg(src: Path, dst: Path, *, max_width: int = 1200, quality: int = 86) -> None:
    im = Image.open(src).convert("RGB")
    if im.width > max_width:
        nh = int(round(im.height * (max_width / im.width)))
        im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def build_brand_assets() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    src_light = REPO / "brand" / "wing_plume" / "svg" / "deplume_wing_plume_black_transparent.svg"
    src_dark = REPO / "brand" / "wing_plume" / "svg" / "deplume_wing_plume_skate_egg_orange_transparent.svg"
    shutil.copy2(src_light, IMG_DIR / "deplume-mark-light.svg")
    shutil.copy2(src_dark, IMG_DIR / "deplume-mark-dark.svg")

    # Build adaptive square favicon from exact chosen dp wing-plume monogram paths
    raw = src_light.read_text()
    paths = re.findall(r"<path\b[^>]*/>", raw)
    cleaned_paths = [re.sub(r'\s+fill="[^"]*"', "", p) for p in paths]
    fav = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -32 1287 1287">',
            "  <style>",
            "    path { fill: #141316; }",
            "    @media (prefers-color-scheme: dark) { path { fill: #F26A1B; } }",
            "  </style>",
            *[f"  {p}" for p in cleaned_paths],
            "</svg>\n",
        ]
    )
    (IMG_DIR / "favicon.svg").write_text(fav)
    print("Built brand marks and adaptive favicon.")


def build_hero_and_getting_started() -> None:
    # Hero cartouche flourish (clean, zero diagnostic overlays) + matching animation spec
    hero_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "transfer" / "transfer_v2_double_cartouche_whorls.deplume.json").read_text()
    )
    hero_box = _render_doc_pair(hero_doc, GEN_DIR / "hero_cartouche", pad_frac=0.05, out_width=960)
    hero_anim = export_document_animation(
        hero_doc,
        target_duration_s=3.3,
        max_samples_per_stroke=240,
        pad_frac=0.05,
        fixed_box=hero_box,
        decimals=2,
    )
    hero_anim_path = GEN_DIR / "hero_animation.json"
    hero_anim_path.write_text(json.dumps(hero_anim.model_dump(exclude_none=True), separators=(",", ":")))
    print(f"Built hero_animation.json ({hero_anim_path.stat().st_size / 1024.0:.1f} KB, {len(hero_anim.strokes)} strokes).")

    # First editable stroke (matches examples/first_editable_stroke.py)
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.8, max_width=20.0, nib_angle_deg=-52.0)
    curve = compose_intrinsic_curve_from_guides(
        [(46.0, 206.0), (128.0, 102.0), (264.0, 82.0), (384.0, 114.0), (470.0, 48.0)],
        theta0_deg=-60.0,
        theta1_deg=-46.0,
        n_coeffs=8,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    stroke = StrokeSpec(
        id="plume",
        group="flourish",
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=180),
        continuous_width=ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=1.2,
            env_coeffs=[13.0],
            u_peak=0.38,
            sig_l=0.22,
            sig_r=0.25,
            env_power=1.8,
            asym_swell_bias=0.35,
            dir_blend=0.0,
        ),
        start_terminal=TerminalSpec(kind="taper", taper_fraction=0.10, tip_radius=0.2),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.14, tip_radius=0.2),
    )
    doc = DeplumeDocument(
        name="first_editable_stroke",
        canvas=CanvasSpec(width=520.0, height=260.0, background=LIGHT_BG, ink_color=LIGHT_INK),
        pens=[pen],
        strokes=[stroke],
    )
    edited = edit_stroke(doc, "plume", dx=6.0, dy=-8.0, rotate_deg=-7.0, pressure_scale=1.28)
    shared_box = (0.0, 0.0, 520.0, 260.0)
    _render_doc_pair(doc, GEN_DIR / "first_stroke_before", fixed_box=shared_box, out_width=640, with_spine=True)
    _render_doc_pair(edited, GEN_DIR / "first_stroke_after", fixed_box=shared_box, out_width=640, with_spine=True)
    _render_doc_pair(doc, GEN_DIR / "edit_direct_before", fixed_box=shared_box, out_width=640, with_spine=True)
    _render_doc_pair(edited, GEN_DIR / "edit_direct_after", fixed_box=shared_box, out_width=640, with_spine=True)
    print("Built hero cartouche and first editable stroke plates.")


def build_intrinsic_curve_diagram(fit_doc: DeplumeDocument, out_stem: Path) -> None:
    """Render a clean editorial SVG diagram of true signed curvature and continuous half-widths."""
    st = fit_doc.strokes[0]
    ev_sp = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=420)
    wl, wr = evaluate_continuous_width_spec(
        st.continuous_width,
        ev_sp["u"],
        ev_sp["theta"],
        ev_sp["kappa_norm"],
        width_scale=float(st.width_scale),
    )
    u = ev_sp["u"]
    kappa = ev_sp["kappa_norm"]

    W, H = 760.0, 320.0
    ml, mr = 58.0, 24.0
    pw = W - ml - mr

    def _polyline(xs: np.ndarray, ys: np.ndarray, y0: float, y1: float, vmin: float, vmax: float) -> str:
        pts = []
        span = max(1e-6, vmax - vmin)
        for x_val, y_val in zip(xs, ys):
            px = ml + float(x_val) * pw
            py = y1 - ((float(y_val) - vmin) / span) * (y1 - y0)
            pts.append(f"{px:.1f},{py:.1f}")
        return " ".join(pts)

    k_max = float(np.percentile(np.abs(kappa), 98)) * 1.15
    k_min, k_max = -k_max, k_max
    ky0, ky1 = 36.0, 148.0
    k_zero_y = ky1 - ((0.0 - k_min) / (k_max - k_min)) * (ky1 - ky0)
    k_pts = _polyline(u, np.clip(kappa, k_min, k_max), ky0, ky1, k_min, k_max)

    wy0, wy1 = 194.0, 286.0
    w_max = max(float(wl.max()), float(wr.max())) * 1.18
    w_min = -w_max
    w_zero_y = wy1 - ((0.0 - w_min) / (w_max - w_min)) * (wy1 - wy0)
    wl_pts = _polyline(u, wl, wy0, wy1, w_min, w_max)
    wr_pts = _polyline(u, -wr, wy0, wy1, w_min, w_max)
    # Closed shaded ribbon polygon between +wl and -wr
    top_xy = [f"{ml + float(ux) * pw:.1f},{wy1 - ((float(v) - w_min) / (w_max - w_min)) * (wy1 - wy0):.1f}" for ux, v in zip(u, wl)]
    bot_xy = [f"{ml + float(ux) * pw:.1f},{wy1 - ((float(-v) - w_min) / (w_max - w_min)) * (wy1 - wy0):.1f}" for ux, v in zip(u[::-1], wr[::-1])]
    rib_d = "M" + " L".join(top_xy + bot_xy) + " Z"

    for suffix, ink, accent, muted, line in (
        ("light", LIGHT_INK, LIGHT_ACCENT, LIGHT_MUTED, LIGHT_LINE),
        ("dark", DARK_INK, DARK_ACCENT, DARK_MUTED, DARK_LINE),
    ):
        svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="760" height="320" viewBox="0 0 {W:.0f} {H:.0f}" font-family="DM Sans, sans-serif">
  <text x="{ml:.0f}" y="22" fill="{ink}" font-size="12.5" font-weight="600">Signed curvature κ̃(u) = L · κ(uL)</text>
  <text x="{W - mr:.0f}" y="22" fill="{muted}" font-size="11" text-anchor="end">8-loop Dennis 1896 outer wing · {float(st.intrinsic_spine.length):.0f} px arc length</text>
  <line x1="{ml:.0f}" y1="{k_zero_y:.1f}" x2="{W - mr:.0f}" y2="{k_zero_y:.1f}" stroke="{line}" stroke-width="1" stroke-dasharray="4 4"/>
  <line x1="{ml:.0f}" y1="{ky0:.1f}" x2="{ml:.0f}" y2="{ky1:.1f}" stroke="{line}" stroke-width="1"/>
  <text x="{ml - 8:.0f}" y="{ky0 + 6:.1f}" fill="{muted}" font-size="10" text-anchor="end">+{k_max:.0f}</text>
  <text x="{ml - 8:.0f}" y="{k_zero_y + 3:.1f}" fill="{muted}" font-size="10" text-anchor="end">0</text>
  <text x="{ml - 8:.0f}" y="{ky1:.1f}" fill="{muted}" font-size="10" text-anchor="end">−{k_max:.0f}</text>
  <polyline points="{k_pts}" fill="none" stroke="{accent}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>

  <text x="{ml:.0f}" y="180" fill="{ink}" font-size="12.5" font-weight="600">Continuous offset half-widths +w_L(u) and −w_R(u)</text>
  <text x="{W - mr:.0f}" y="180" fill="{muted}" font-size="11" text-anchor="end">pointed-nib cyclic envelope (px)</text>
  <line x1="{ml:.0f}" y1="{w_zero_y:.1f}" x2="{W - mr:.0f}" y2="{w_zero_y:.1f}" stroke="{line}" stroke-width="1" stroke-dasharray="4 4"/>
  <line x1="{ml:.0f}" y1="{wy0:.1f}" x2="{ml:.0f}" y2="{wy1:.1f}" stroke="{line}" stroke-width="1"/>
  <path d="{rib_d}" fill="{ink}" fill-opacity="0.16"/>
  <polyline points="{wl_pts}" fill="none" stroke="{ink}" stroke-width="1.6" stroke-linejoin="round"/>
  <polyline points="{wr_pts}" fill="none" stroke="{accent}" stroke-width="1.6" stroke-linejoin="round"/>
  <text x="{ml - 8:.0f}" y="{wy0 + 6:.1f}" fill="{muted}" font-size="10" text-anchor="end">+{w_max:.1f}</text>
  <text x="{ml - 8:.0f}" y="{w_zero_y + 3:.1f}" fill="{muted}" font-size="10" text-anchor="end">0</text>
  <text x="{ml - 8:.0f}" y="{wy1:.1f}" fill="{muted}" font-size="10" text-anchor="end">−{w_max:.1f}</text>

  <text x="{ml:.0f}" y="308" fill="{muted}" font-size="10.5">u = 0.0 (entry hairline)</text>
  <text x="{(ml + W - mr) / 2:.1f}" y="308" fill="{muted}" font-size="10.5" text-anchor="middle">normalized arc length u</text>
  <text x="{W - mr:.0f}" y="308" fill="{muted}" font-size="10.5" text-anchor="end">u = 1.0 (exit)</text>
</svg>
"""
        Path(f"{out_stem}_{suffix}.svg").write_text(svg)


def build_pipeline_and_edits() -> None:
    # Stage 1: Public-domain 1896 W. E. Dennis outer-wing 8-loop crop [1280, 340, 1650, 660] -> 370x320
    src_img = Image.open(REPO / "corpus" / "sources" / "dennis_1896_swan_flourish_img7876.jpeg").convert("RGB")
    crop = src_img.crop((1280, 340, 1650, 660))
    crop.resize((740, 640), Image.Resampling.LANCZOS).save(
        GEN_DIR / "dennis_1896_crop.jpg", quality=90, subsampling=0, optimize=True, progressive=True
    )

    # Stage 2: Extracted unweighted centreline aligned 1:1 with the 370x320 crop
    iso_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "isolated" / "d1896_loops_wing_outer.deplume.json").read_text()
    )
    spine, _ = assemble_continuous_spine_from_doc(
        iso_doc, max_bridge_gap_px=10.0, n_samples=520, smooth_sigma_px=2.2
    )
    cw, ch = float(iso_doc.canvas.width), float(iso_doc.canvas.height)
    d_sp = _spine_path_d(spine.xy, max_pts=420)
    x0, y0 = float(spine.xy[0, 0]), float(spine.xy[0, 1])
    x1, y1 = float(spine.xy[-1, 0]), float(spine.xy[-1, 1])
    for suffix, col in (("light", LIGHT_ACCENT), ("dark", DARK_ACCENT)):
        svg = "\n".join(
            [
                '<?xml version="1.0" encoding="UTF-8"?>',
                f'<svg xmlns="http://www.w3.org/2000/svg" width="740" height="640" viewBox="0 0 {cw:.2f} {ch:.2f}">',
                f'  <path d="{d_sp}" fill="none" stroke="{col}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>',
                f'  <circle cx="{x0:.2f}" cy="{y0:.2f}" r="4.0" fill="{col}"/>',
                f'  <circle cx="{x1:.2f}" cy="{y1:.2f}" r="4.0" fill="none" stroke="{col}" stroke-width="1.8"/>',
                "</svg>\n",
            ]
        )
        (GEN_DIR / f"pipeline_centreline_{suffix}.svg").write_text(svg)

    # Stage 3: Intrinsic curvature + continuous width diagram
    fit_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "fits" / "hero_calibration" / "d1896_loops_wing_outer_intrinsic_fit.deplume.json").read_text()
    )
    build_intrinsic_curve_diagram(fit_doc, GEN_DIR / "pipeline_intrinsic_curves")

    # Stage 4: Fitted first-class stroke (exact same 370x320 crop frame)
    _render_doc_pair(
        fit_doc,
        GEN_DIR / "pipeline_fitted",
        fixed_box=(0.0, 0.0, float(fit_doc.canvas.width), float(fit_doc.canvas.height)),
        out_width=740,
        with_spine=True,
    )

    # Stage 5: Edited 10-loop arched variant
    compact_doc = DeplumeDocument.model_validate_json(
        (REPO / "corpus" / "fits" / "intrinsic_corpus" / "d1896_loops_wing_outer_compact.deplume.json").read_text()
    )
    edited_doc = apply_variation(compact_doc, loop_count=10, pressure_scale=1.35, rotation_deg=-10.0)
    st_ed = edited_doc.strokes[0]
    if st_ed.intrinsic_spine is not None:
        st_ed.intrinsic_spine.carrier_kappa = [0.65, 1.35, -1.8]
    if st_ed.continuous_width is not None:
        st_ed.continuous_width.theta_shade_deg = float(st_ed.continuous_width.theta_shade_deg) - 10.0
    _render_doc_pair(
        edited_doc,
        GEN_DIR / "pipeline_edited_10loop",
        target_aspect=370.0 / 320.0,
        pad_frac=0.05,
        out_width=740,
        with_spine=True,
    )

    # Equal-scale 5 / 8 / 11 loop transfer triptych (shared physical height/width scale!)
    eq_docs = {
        n: DeplumeDocument.model_validate_json(
            (REPO / "corpus" / "transfer" / f"transfer_v2_equal_scale_{n}loops.deplume.json").read_text()
        )
        for n in (5, 8, 11)
    }
    max_w = max(d.canvas.width for d in eq_docs.values())
    max_h = max(d.canvas.height for d in eq_docs.values())
    for n, d in eq_docs.items():
        # Center horizontally within shared scale frame so physical loop size is preserved identically
        ox = -0.5 * (max_w - d.canvas.width)
        oy = -0.5 * (max_h - d.canvas.height)
        _render_doc_pair(
            d,
            GEN_DIR / f"edit_loops_{n}",
            fixed_box=(ox, oy, max_w, max_h),
            out_width=680,
        )

    # Protected-group edit demonstration: flourishing loop train + locked emblem/anchor strokes
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.8, max_width=14.0, nib_angle_deg=-52.0)
    # Use ornamental_bird_flourish specimen or a clean flourish + protected baseline
    prof = json.loads((REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json").read_text())
    lp = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]
    base_swell = float(np.median(wm["env_coeffs"][:4]))

    p_params = CompactLoopTrainCurvatureParams(
        x0=70.0,
        y0=165.0,
        theta0=math.radians(8.0),
        length=float(lp["length"]) * (7.0 / float(lp["n_loops"])),
        n_loops=7.0,
        handedness=-1,
        phase_offset=float(lp["phase_offset"]),
        wave_cos=list(lp.get("wave_cos", [])),
        wave_sin=list(lp.get("wave_sin", [])),
        bridge_offset=float(lp["bridge_offset"]),
        scale_poly=[-0.10, -0.35, 0.0],
        carrier_kappa=[0.22, 0.0, 0.0],
        entry_frac=float(lp["entry_frac"]),
        exit_frac=float(lp["exit_frac"]),
        wave_kind=str(lp.get("wave_kind", "von_mises")),
        vm_base=float(lp.get("vm_base", 0.25)),
        vm_c_r=float(lp.get("vm_c_r", 3.4)),
        vm_beta_r=float(lp.get("vm_beta_r", 18.0)),
        vm_phi_r=float(lp.get("vm_phi_r", 0.0)),
        vm_c_l=float(lp.get("vm_c_l", 2.5)),
        vm_beta_l=float(lp.get("vm_beta_l", 15.5)),
        vm_phi_l=float(lp.get("vm_phi_l", 4.0)),
        vm_c_arch=float(lp.get("vm_c_arch", 0.0)),
        vm_beta_arch=float(lp.get("vm_beta_arch", 1.5)),
        vm_phi_arch=float(lp.get("vm_phi_arch", 0.8)),
    )
    fl_doc = compact_loop_train_to_document(
        p_params,
        CanvasSpec(width=620.0, height=280.0, background=LIGHT_BG, ink_color=LIGHT_INK),
        width_model=ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=round(float(wm["w_hair"]), 4),
            theta_shade_deg=round(float(wm["theta_shade_deg"]), 3),
            nib_exponent=round(float(np.clip(float(wm["nib_exponent"]), 3.0, 5.2)), 4),
            env_coeffs=[round(base_swell * t, 4) for t in (0.95, 1.05, 1.0, 0.85)],
            asym_base=round(float(np.clip(float(wm.get("asym_base", -0.05)), -0.10, 0.10)), 5),
            asym_kappa_slope=round(float(wm.get("asym_kappa_slope", -0.002)), 6),
            asym_swell_bias=round(float(wm.get("asym_swell_bias", 0.35)), 5),
        ),
        pen=pen,
        stroke_id="flourish_loops",
    )
    fl_doc.strokes[0].group = "flourish"

    anchor_curve = compose_intrinsic_curve_from_guides(
        [(52.0, 224.0), (195.0, 204.0), (385.0, 206.0), (545.0, 178.0)],
        theta0_deg=-10.0,
        theta1_deg=-14.0,
        n_coeffs=6,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    anchor_stroke = StrokeSpec(
        id="protected_baseline",
        group="lettering_anchor",
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(anchor_curve, sample_density_per_turn=140),
        continuous_width=ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=1.8,
            env_coeffs=[8.2],
            u_peak=0.45,
            sig_l=0.28,
            sig_r=0.28,
            env_power=1.6,
            asym_swell_bias=0.2,
            dir_blend=0.0,
        ),
        start_terminal=TerminalSpec(kind="taper", taper_fraction=0.12, tip_radius=0.2),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.12, tip_radius=0.2),
    )
    prot_before = DeplumeDocument(
        name="protected_group_demo",
        canvas=CanvasSpec(width=620.0, height=280.0, background=LIGHT_BG, ink_color=LIGHT_INK),
        pens=[pen],
        strokes=[anchor_stroke, fl_doc.strokes[0]],
        protected_groups=["lettering_anchor"],
    )
    prot_after = apply_variation(
        prot_before,
        loop_count=10,
        pressure_scale=1.35,
        target_groups=["flourish"],
    )
    # Assert mathematically zero drift on protected stroke
    assert prot_after.strokes[0].model_dump() == prot_before.strokes[0].model_dump()
    # Frame both consistently
    b1 = _compute_doc_bbox(prot_before)
    b2 = _compute_doc_bbox(prot_after)
    xmin = min(b1[0], b2[0]) - 22.0
    ymin = min(b1[1], b2[1]) - 22.0
    xmax = max(b1[2], b2[2]) + 22.0
    ymax = max(b1[3], b2[3]) + 22.0
    pbox = (xmin, ymin, xmax - xmin, ymax - ymin)
    _render_protected_pair(prot_before, GEN_DIR / "edit_protected_before", protected_group="lettering_anchor", box=pbox)
    _render_protected_pair(prot_after, GEN_DIR / "edit_protected_after", protected_group="lettering_anchor", box=pbox)
    print("Built pipeline stages, equal-scale loop triptych, and protected-group plates.")


def build_studio_data() -> None:
    """Generate a compact 27-state genuine Deplume intrinsic dataset for the live Flourish Studio.

    Deduplicates the 9 shared spine geometries (carrier x loop_count) under ``spines`` and
    stores per-state continuous half-widths, calligraphic timing, exact finished cubic paths,
    and framing boxes under ``states``. Enables:
    - Smooth Frenet-normal width morphs on pressure changes
    - Smooth intrinsic chord-angle curvature morphs on carrier changes (same loop count)
    - Intentional progressive pointed-pen ribbon redraws on loop-count topology changes
    """
    prof = json.loads((REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json").read_text())
    lp = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]
    base_swell = float(np.median(wm["env_coeffs"][:4]))
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=22.0, nib_angle_deg=55.0)

    carriers = {
        "arched": {
            "label": "Arched garland",
            "theta0_deg": 42.0,
            "carrier_kappa": [0.95, 0.0, 0.0],
            "scale_poly": [-0.20, -0.55, 0.0],
        },
        "s_ribbon": {
            "label": "S-curved ribbon",
            "theta0_deg": 38.0,
            "carrier_kappa": [1.55, -3.10, 0.0],
            "scale_poly": [-0.14, -0.45, 0.0],
        },
        "horizontal": {
            "label": "Horizontal flourish",
            "theta0_deg": 4.0,
            "carrier_kappa": [0.0, 0.0, 0.0],
            "scale_poly": [-0.12, -0.36, 0.0],
        },
    }
    loop_counts = [5, 8, 12]
    pressures = {
        "0.60": {"label": "Hairline", "scale": 0.60},
        "1.00": {"label": "Classic", "scale": 1.00},
        "1.40": {"label": "Bold", "scale": 1.40},
    }

    spines: dict[str, dict] = {}
    states: dict[str, dict] = {}
    for c_key, c_cfg in carriers.items():
        for n_loops in loop_counts:
            params = CompactLoopTrainCurvatureParams(
                x0=0.0,
                y0=0.0,
                theta0=math.radians(c_cfg["theta0_deg"]),
                length=float(lp["length"]) * (n_loops / float(lp["n_loops"])),
                n_loops=float(n_loops),
                handedness=-1,
                phase_offset=float(lp["phase_offset"]),
                wave_cos=list(lp.get("wave_cos", [])),
                wave_sin=list(lp.get("wave_sin", [])),
                bridge_offset=float(lp["bridge_offset"]),
                scale_poly=list(c_cfg["scale_poly"]),
                carrier_kappa=list(c_cfg["carrier_kappa"]),
                entry_frac=float(lp["entry_frac"]),
                exit_frac=float(lp["exit_frac"]),
                wave_kind=str(lp.get("wave_kind", "von_mises")),
                vm_base=float(lp.get("vm_base", 0.25)),
                vm_c_r=float(lp.get("vm_c_r", 3.4)),
                vm_beta_r=float(lp.get("vm_beta_r", 18.0)),
                vm_phi_r=float(lp.get("vm_phi_r", 0.0)),
                vm_c_l=float(lp.get("vm_c_l", 2.5)),
                vm_beta_l=float(lp.get("vm_beta_l", 15.5)),
                vm_phi_l=float(lp.get("vm_phi_l", 4.0)),
                vm_c_arch=float(lp.get("vm_c_arch", 0.0)),
                vm_beta_arch=float(lp.get("vm_beta_arch", 1.5)),
                vm_phi_arch=float(lp.get("vm_phi_arch", 0.8)),
            )
            # Center each spine's bounding box around (0, 0) for seamless in-place carrier morphing
            ev0 = eval_compact_loop_train(params, n_samples=900)
            xy0 = ev0["xy"]
            xmin, ymin = xy0.min(axis=0)
            xmax, ymax = xy0.max(axis=0)
            params.x0 = float(-0.5 * (xmin + xmax))
            params.y0 = float(-0.5 * (ymin + ymax))
            W = float(math.ceil(xmax - xmin + 48.0))
            H = float(math.ceil(ymax - ymin + 48.0))

            d_rot = c_cfg["theta0_deg"] - math.degrees(float(lp["theta0"])) + math.degrees(0.5 * c_cfg["carrier_kappa"][0])
            ang_shade = ((float(wm["theta_shade_deg"]) + d_rot + 180.0) % 360.0) - 180.0
            n_stations = 30 * n_loops + 1
            spine_key = f"{c_key}|{n_loops}"

            for p_key, p_cfg in pressures.items():
                sc = p_cfg["scale"]
                w_spec = ContinuousWidthSpec(
                    regime="cyclic_nib",
                    w_hair=round(float(wm["w_hair"]) * (0.85 + 0.15 * sc), 3),
                    theta_shade_deg=round(ang_shade, 2),
                    nib_exponent=round(float(np.clip(float(wm["nib_exponent"]), 3.0, 5.2)), 3),
                    env_coeffs=[round(base_swell * sc * t, 3) for t in (0.95, 1.08, 1.05, 0.92, 0.72)],
                    asym_base=round(float(np.clip(float(wm.get("asym_base", -0.05)), -0.10, 0.10)), 4),
                    asym_kappa_slope=round(float(wm.get("asym_kappa_slope", -0.002)), 5),
                    asym_swell_bias=round(float(wm.get("asym_swell_bias", 0.35)), 4),
                )
                doc = compact_loop_train_to_document(
                    params,
                    CanvasSpec(width=W, height=H, background="none", ink_color=LIGHT_INK),
                    width_model=w_spec,
                    pen=pen,
                    stroke_id=f"{c_key}_{n_loops}_{p_key}",
                )
                exp = expand_stroke(doc.strokes[0], pen)
                n_cubics = sum(len(ct) for ct in exp.contours)

                anim = export_document_animation(
                    doc,
                    sampling="uniform",
                    fixed_samples=n_stations,
                    include_intrinsic=True,
                    target_duration_s=1.05 + 0.045 * n_loops,
                    pad_frac=0.055,
                    decimals=1,
                )
                tr = anim.strokes[0]
                if spine_key not in spines:
                    spines[spine_key] = {
                        "cx": tr.cx,
                        "cy": tr.cy,
                        "ch": [round(float(v), 2) for v in (tr.ch or [])],
                        "ang": [round(float(v), 3) for v in (tr.ang or [])],
                        "spine_d": tr.spine_d,
                    }

                key = f"{c_key}|{n_loops}|{p_key}"
                states[key] = {
                    "spine_key": spine_key,
                    "carrier": c_key,
                    "carrier_label": c_cfg["label"],
                    "loops": n_loops,
                    "pressure": p_key,
                    "pressure_label": p_cfg["label"],
                    "vb": anim.view_box,
                    "viewBox": " ".join(f"{v:.1f}" for v in anim.view_box),
                    "paths": [tr.finished_d],
                    "hl": [round(float(v), 2) for v in (tr.hl or [])],
                    "hr": [round(float(v), 2) for v in (tr.hr or [])],
                    "t": [round(float(v), 3) for v in tr.t],
                    "duration_s": round(float(tr.duration_s), 3),
                    "length_px": round(float(params.length), 1),
                    "max_width_px": round(float(tr.max_width_px), 1),
                    "n_cubics": n_cubics,
                    "spec": {
                        "intrinsic_spine": {
                            "kind": "compact_loop_train",
                            "wave_kind": params.wave_kind,
                            "n_loops": n_loops,
                            "carrier_kappa": c_cfg["carrier_kappa"],
                            "theta0_deg": c_cfg["theta0_deg"],
                            "length": round(float(params.length), 1),
                        },
                        "continuous_width": {
                            "regime": "cyclic_nib",
                            "w_hair": w_spec.w_hair,
                            "theta_shade_deg": w_spec.theta_shade_deg,
                            "env_coeffs": w_spec.env_coeffs,
                        },
                    },
                }

    payload = {
        "schema_version": "deplume.studio.v2",
        "source_profile": "corpus/profiles/offhand_ornamental_v2.style.json",
        "carriers": [{"id": k, "label": v["label"]} for k, v in carriers.items()],
        "loops": loop_counts,
        "pressures": [{"id": k, "label": v["label"]} for k, v in pressures.items()],
        "default_state": "arched|8|1.00",
        "spines": spines,
        "states": states,
    }
    out_path = GEN_DIR / "studio_data.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Built living Flourish Studio dataset: {len(spines)} spines, {len(states)} states ({size_kb:.1f} KB).")


def build_gallery_assets() -> None:
    GAL_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        # Whorls
        ("whorl_dennis_1896", REPO / "corpus/fits/hero_calibration/d1896_whorl_breast_intrinsic_fit.deplume.json", 1.35, 0.08),
        ("whorl_swan_breast", REPO / "corpus/fits/intrinsic_corpus/swan_whorl_breast_compact.deplume.json", 1.35, 0.08),
        ("whorl_eagle_breast", REPO / "corpus/fits/intrinsic_corpus/eagle_whorl_breast_compact.deplume.json", 1.35, 0.08),
        ("whorl_kidney_medallion", REPO / "corpus/transfer/transfer_v2_kidney_inflected_medallion_4t.deplume.json", 1.5, 0.08),
        # Loops
        ("loops_dennis_outer", REPO / "corpus/fits/hero_calibration/d1896_loops_wing_outer_intrinsic_fit.deplume.json", 1.45, 0.06),
        ("loops_arched_10", REPO / "corpus/transfer/transfer_v2_arched_botanical_loops_10.deplume.json", 1.6, 0.08),
        ("loops_s_ribbon_12", REPO / "corpus/transfer/transfer_v2_s_curved_ribbon_loops_12.deplume.json", 1.6, 0.08),
        ("loops_eq_5", REPO / "corpus/transfer/transfer_v2_equal_scale_5loops.deplume.json", 1.8, 0.10),
        ("loops_eq_11", REPO / "corpus/transfer/transfer_v2_equal_scale_11loops.deplume.json", 1.8, 0.08),
        # Fans
        ("fan_dbird_lower", REPO / "corpus/fits/intrinsic_corpus/dbird_fan_lower_fan_field.deplume.json", 1.45, 0.08),
        ("fan_dennis_tail", REPO / "corpus/fits/intrinsic_corpus/d1896_fan_tail_fan_field.deplume.json", 1.45, 0.08),
        ("fan_swan_wing", REPO / "corpus/fits/intrinsic_corpus/swan_fan_right_wing_fan_field.deplume.json", 1.45, 0.08),
        ("fan_heraldic_crest", REPO / "corpus/transfer/transfer_v2_radial_heraldic_crest_fan.deplume.json", 1.6, 0.08),
        # Compositions & emblem
        ("comp_double_cartouche", REPO / "corpus/transfer/transfer_v2_double_cartouche_whorls.deplume.json", 1.6, 0.06),
        ("comp_divider", REPO / "corpus/transfer/transfer_v2_ornamental_flourish_divider.deplume.json", 1.8, 0.08),
        ("comp_bird_specimen", REPO / "examples/ornamental_bird_flourish.deplume.json", 1.5, 0.08),
        ("emblem_wing_plume", REPO / "brand/wing_plume/specs/deplume_wing_plume.deplume.json", 1.25, 0.08),
    ]
    for stem, spec_path, aspect, pad in specs:
        doc = DeplumeDocument.model_validate_json(spec_path.read_text())
        _render_doc_pair(
            doc,
            GAL_DIR / stem,
            target_aspect=aspect,
            pad_frac=pad,
            out_width=760,
            with_spine=True,
        )

    # Also build homepage featured 2x2 plates from the same crisp specs
    home_picks = [
        ("transfer_01_arched_garland", "corpus/transfer/transfer_v2_arched_botanical_loops_10.deplume.json"),
        ("transfer_02_s_curved_ribbon", "corpus/transfer/transfer_v2_s_curved_ribbon_loops_12.deplume.json"),
        ("transfer_03_heraldic_crest", "corpus/transfer/transfer_v2_radial_heraldic_crest_fan.deplume.json"),
        ("transfer_04_nested_medallion", "corpus/transfer/transfer_v2_kidney_inflected_medallion_4t.deplume.json"),
    ]
    for stem, rel in home_picks:
        doc = DeplumeDocument.model_validate_json((REPO / rel).read_text())
        _render_doc_pair(doc, GEN_DIR / stem, target_aspect=1.6, pad_frac=0.08, out_width=720)

    # Public-domain historical source scans (web-sized progressive JPEGs)
    sources = [
        ("src_dennis_1896_swan.jpg", REPO / "corpus/sources/dennis_1896_swan_flourish_img7876.jpeg"),
        ("src_dennis_bird_fan.jpg", REPO / "corpus/sources/dennis_bird_plume_fan_img7874.jpeg"),
        ("src_eagle_ribbon.jpg", REPO / "corpus/sources/eagle_e_pluribus_unum_img7873.jpeg"),
        ("src_swan_lattice.jpg", REPO / "corpus/sources/swan_lattice_whorl_img7877.jpeg"),
        ("src_vlp_1605_drawing.jpg", REPO / "journal/assets/vlp_200614227_drawing_std.jpg"),
        ("src_vlp_1605_engraving.jpg", REPO / "journal/assets/vlp_200649474_engraving_std.jpg"),
    ]
    for out_name, src in sources:
        _save_web_jpeg(src, GAL_DIR / out_name, max_width=1080, quality=85)
    print(f"Built {len(specs)} gallery SVG plates (with spine overlays) and {len(sources)} public-domain source thumbnails.")


def build_journal_assets() -> None:
    JRN_DIR.mkdir(parents=True, exist_ok=True)
    figures = [
        ("vlp_200614227_drawing.jpg", REPO / "journal/assets/vlp_200614227_drawing_std.jpg"),
        ("vlp_unblinded_comparison.jpg", REPO / "journal/assets/vlp_03_unblinded_comparison_vs_engraving.jpg"),
        ("vlp_protected_lettering.jpg", REPO / "journal/assets/vlp_04_editable_flourish_protected_lettering.jpg"),
        ("hy_two_sheets_regimes.jpg", REPO / "journal/assets/hy_03_hybrid_trajectories_two_sheets_regimes.jpg"),
        ("hero_01_dennis_whorl.jpg", REPO / "corpus/fits/hero_calibration/hero_01_dennis_breast_whorl.png"),
        ("hero_02_dennis_loops.jpg", REPO / "corpus/fits/hero_calibration/hero_02_dennis_outer_loop_train.png"),
        ("exp1_direct_vs_hobby.jpg", REPO / "corpus/fits/diagnostic_attribution/exp1_direct_vs_hobby_attribution.png"),
        ("exp5_von_mises_vs_fourier.jpg", REPO / "corpus/fits/diagnostic_attribution/exp5_von_mises_vs_fourier_loop_waveform.png"),
        ("transfer_loops_5_8_11.jpg", REPO / "corpus/transfer/transfer_v2_loops_5_8_11_equal_scale.png"),
    ]
    for out_name, src in figures:
        _save_web_jpeg(src, JRN_DIR / out_name, max_width=1360, quality=86)
    print(f"Built {len(figures)} web-sized journal figures.")


def main() -> None:
    for d in (IMG_DIR, GEN_DIR, GAL_DIR, JRN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    build_brand_assets()
    build_hero_and_getting_started()
    build_pipeline_and_edits()
    build_studio_data()
    build_gallery_assets()
    build_journal_assets()


if __name__ == "__main__":
    main()
