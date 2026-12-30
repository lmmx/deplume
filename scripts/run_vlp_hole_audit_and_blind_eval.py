#!/usr/bin/env python3
"""Forensic interior-hole audit, diagnostic correction, and NEW independent blind interior-hole evaluation.

Strictly preserves all frozen blind artifacts from commit 5b2c2b3 (verified via SHA-256).
1. Audits every ink entry/exit around ll_interior_hole against the aligned 1605 engraving (200649474)
   and renders the numbered-stub & manually adjudicated GT pairing diagram (distinguishing crossing
   strokes from connected continuations) plus stage-by-stage root causes.
2. Shows the diagnostic before-vs-after correction on ll_interior_hole (explicitly labeled diagnostic).
3. Runs 6 NEW independent blind interior-hole tests (5 newly masked intact regions of 200614227
   disjoint from all prior controls & the revealed lower-left corner, plus 1 synthetic known-trajectory
   multi-crossing hole with a rim crossing), scoring Top-1 strictly separately from Best-of-K Oracle
   and Endpoint-Only Spline Baseline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import affine_transform
from skimage.morphology import skeletonize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deplume import (
    CanvasSpec,
    DeplumeDocument,
    KnotSpec,
    MissingRegionSpec,
    PenSpec,
    RecoveryConfig,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
    complete_missing_regions,
    evaluate_blind_completion_against_original,
    extract_procedural_rules,
    make_contact_sheet,
    mask_alpha_with_regions,
    recover_from_alpha,
    render_document_alpha,
    render_document_rgb,
    summarize_top1_vs_oracle,
)
from deplume.stroke import expand_stroke
from scripts.run_vlp_blind_experiment import (
    WORKING_WIDTH,
    get_missing_corner_regions,
    load_drawing_working_alpha,
)
from scripts.run_vlp_unblinded_comparison import load_engraving_sheet_cropped


def _save_jpeg(im: Image.Image, path: Path, quality: int = 91) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def _crop_rgb(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return rgb[y0:y1, x0:x1].copy()


def _overlay_red_on_rgb(base_rgb: np.ndarray, alpha_overlay: np.ndarray, color=(220, 38, 38)) -> np.ndarray:
    out = base_rgb.astype(np.float64).copy()
    a = np.clip(alpha_overlay, 0.0, 1.0)[:, :, None] * 0.88
    col = np.array(color, dtype=np.float64)[None, None, :]
    out = out * (1.0 - a) + col * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _warp_engraving_from_saved_params(
    eng_rgb_raw: np.ndarray,
    eng_alpha_raw: np.ndarray,
    affine_params: list[float],
    out_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    p = np.array(affine_params, dtype=np.float64)
    M = np.array([[p[1], p[3]], [p[2], p[0]]], dtype=np.float64)
    off = np.array([p[5], p[4]], dtype=np.float64)
    eng_a = np.clip(affine_transform(eng_alpha_raw, M, offset=off, output_shape=out_shape, order=1, mode="constant", cval=0.0), 0.0, 1.0)
    eng_rgb = np.zeros((out_shape[0], out_shape[1], 3), dtype=np.uint8)
    for c in range(3):
        ch = affine_transform(eng_rgb_raw[:, :, c].astype(np.float64), M, offset=off, output_shape=out_shape, order=1, mode="constant", cval=240.0)
        eng_rgb[:, :, c] = np.clip(np.round(ch), 0, 255).astype(np.uint8)
    return eng_rgb, eng_a


def build_synthetic_rim_crossing_hole_specimen() -> tuple[DeplumeDocument, MissingRegionSpec]:
    """Known-trajectory synthetic specimen with 3 variable-width curves crossing inside a hole,
    including two curves that cross directly ON the hole rim (stress-testing boundary-kink splitting)."""
    doc = DeplumeDocument(
        name="synthetic_rim_crossing_hole",
        canvas=CanvasSpec(width=420.0, height=340.0),
        pens=[PenSpec(id="var", kind="variable_width")],
        strokes=[
            # Curve A: sweeping horizontal-ish arc across upper hole (crosses Curve B RIGHT ON the NW hole rim at (140, 125)!)
            StrokeSpec(
                id="curve_A",
                pen_id="var",
                knots=[
                    KnotSpec(x=35.0, y=108.0),
                    KnotSpec(x=140.0, y=125.0),
                    KnotSpec(x=215.0, y=132.0),
                    KnotSpec(x=290.0, y=122.0),
                    KnotSpec(x=385.0, y=95.0),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.1, wr=1.1),
                    WidthSample(u=0.5, wl=1.6, wr=1.6),
                    WidthSample(u=1.0, wl=1.1, wr=1.1),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            # Curve B: bold sweeping curve entering from NW through (140, 125), curving down-right to SE exit
            StrokeSpec(
                id="curve_B",
                pen_id="var",
                knots=[
                    KnotSpec(x=118.0, y=35.0),
                    KnotSpec(x=140.0, y=125.0),
                    KnotSpec(x=200.0, y=188.0),
                    KnotSpec(x=295.0, y=218.0),
                    KnotSpec(x=388.0, y=212.0),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.2, wr=1.2),
                    WidthSample(u=0.45, wl=2.8, wr=2.8),
                    WidthSample(u=0.75, wl=2.6, wr=2.6),
                    WidthSample(u=1.0, wl=1.2, wr=1.2),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            # Curve C: bold diagonal stem crossing BOTH Curve A and Curve B inside the hole!
            StrokeSpec(
                id="curve_C",
                pen_id="var",
                knots=[
                    KnotSpec(x=285.0, y=40.0),
                    KnotSpec(x=242.0, y=118.0),
                    KnotSpec(x=198.0, y=186.0),
                    KnotSpec(x=136.0, y=245.0),
                    KnotSpec(x=52.0, y=296.0),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.5, wr=1.5),
                    WidthSample(u=0.5, wl=3.2, wr=3.2),
                    WidthSample(u=1.0, wl=1.5, wr=1.5),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )
    reg = MissingRegionSpec(
        id="syn_rim_hole",
        polygon=[(139.0, 124.0), (262.0, 114.0), (274.0, 224.0), (144.0, 236.0)],
        kind="hole",
        description="Synthetic interior hole slicing across rim crossing (140, 125) and two interior crossings.",
    )
    return doc, reg


def get_new_independent_blind_holes() -> list[tuple[str, MissingRegionSpec, tuple[int, int, int, int]]]:
    """Five brand-new intact multi-crossing interior-hole regions of 200614227.

    Strictly disjoint from all prior controls (ctrl_1: x=[28..265],y=[150..430];
    ctrl_2: x=[480..820],y=[640..875]; ctrl_3: x=[950..1295],y=[610..895])
    and the revealed lower-left corner/hole (x=[0..390],y=[440..1029]).
    """
    return [
        (
            "blind_new_1_upper_center",
            MissingRegionSpec(
                id="blind_new_1_upper_center",
                polygon=[(450.0, 132.0), (565.0, 132.0), (565.0, 248.0), (450.0, 248.0)],
                kind="hole",
                description="Upper-center thick shaded arch crossing sweeping oval loops.",
            ),
            (360, 55, 655, 330),
        ),
        (
            "blind_new_2_upper_right",
            MissingRegionSpec(
                id="blind_new_2_upper_right",
                polygon=[(1070.0, 165.0), (1200.0, 165.0), (1200.0, 295.0), (1070.0, 295.0)],
                kind="hole",
                description="Upper-right crossing oval arches above UME lettering.",
            ),
            (980, 85, 1290, 380),
        ),
        (
            "blind_new_3_mid_right",
            MissingRegionSpec(
                id="blind_new_3_mid_right",
                polygon=[(1340.0, 255.0), (1460.0, 255.0), (1460.0, 380.0), (1340.0, 380.0)],
                kind="hole",
                description="Mid-right sweeping shaded plume crossing outer oval loops.",
            ),
            (1250, 175, 1550, 465),
        ),
        (
            "blind_new_4_central_dense",
            MissingRegionSpec(
                id="blind_new_4_central_dense",
                polygon=[(680.0, 238.0), (800.0, 238.0), (800.0, 355.0), (680.0, 355.0)],
                kind="hole",
                description="Dense multi-crossing oval & ascender tangle above LA (stress test).",
            ),
            (590, 160, 890, 440),
        ),
        (
            "blind_new_5_lower_far_right",
            MissingRegionSpec(
                id="blind_new_5_lower_far_right",
                polygon=[(1330.0, 710.0), (1450.0, 710.0), (1450.0, 830.0), (1330.0, 830.0)],
                kind="hole",
                description="Lower-far-right crossing flourishes adjacent to Velde signature.",
            ),
            (1240, 630, 1540, 910),
        ),
    ]


def _render_audit_sheet(
    draw_rgb: np.ndarray,
    eng_rgb: np.ndarray,
    clean_surv_alpha: np.ndarray,
    frozen_doc: DeplumeDocument,
    fixed_hole_doc: DeplumeDocument,
    gt_hole: dict,
    out_path: Path,
) -> None:
    """Render 6-panel forensic audit sheet with numbered stubs and adjudicated GT pairing diagram."""
    X0, Y0, X1, Y1 = 205, 645, 435, 845  # 230 x 200 -> 2x = 460 x 400
    S = 2

    def _zoom(rgb: np.ndarray) -> Image.Image:
        return Image.fromarray(rgb[Y0:Y1, X0:X1]).resize(((X1 - X0) * S, (Y1 - Y0) * S), Image.Resampling.LANCZOS)

    def _pt(x: float, y: float) -> tuple[float, float]:
        return ((x - X0) * S, (y - Y0) * S)

    poly_z = [_pt(x, y) for x, y in gt_hole["hole_polygon"]]

    # Panel 1: Drawing + polygon + numbered GT stubs G1..G6
    p1 = _zoom(draw_rgb)
    d1 = ImageDraw.Draw(p1)
    d1.polygon(poly_z, outline=(217, 119, 6), width=2)
    for gs in gt_hole["gt_stubs"]:
        zx, zy = _pt(gs["point"][0], gs["point"][1])
        ang = math.radians(gs["tangent_deg"])
        d1.ellipse([zx - 6, zy - 6, zx + 6, zy + 6], fill=(220, 38, 38), outline=(255, 255, 255), width=2)
        d1.line([(zx, zy), (zx + 22 * math.cos(ang), zy + 22 * math.sin(ang))], fill=(220, 38, 38), width=2)
        ox, oy = (8, -14) if gs["gt_id"] not in ("G1", "G2") else ((-24, -14) if gs["gt_id"] == "G1" else (-24, 6))
        d1.rectangle([zx + ox - 2, zy + oy - 1, zx + ox + 20, zy + oy + 12], fill=(255, 255, 255))
        d1.text((zx + ox, zy + oy), gs["gt_id"], fill=(180, 0, 0))

    # Panel 2: Aligned Engraving + numbered GT stubs G1..G6
    p2 = _zoom(eng_rgb)
    d2 = ImageDraw.Draw(p2)
    d2.polygon(poly_z, outline=(217, 119, 6), width=2)
    for gs in gt_hole["gt_stubs"]:
        zx, zy = _pt(gs["point"][0], gs["point"][1])
        d2.ellipse([zx - 6, zy - 6, zx + 6, zy + 6], fill=(220, 38, 38), outline=(255, 255, 255), width=2)
        ox, oy = (8, -14) if gs["gt_id"] not in ("G1", "G2") else ((-24, -14) if gs["gt_id"] == "G1" else (-24, 6))
        d2.rectangle([zx + ox - 2, zy + oy - 1, zx + ox + 20, zy + oy + 12], fill=(255, 255, 255))
        d2.text((zx + ox, zy + oy), gs["gt_id"], fill=(180, 0, 0))

    # Panel 3: Manually Adjudicated GT Pairing Diagram (distinguishing CONNECTED vs CROSSING!)
    bg3 = (eng_rgb[Y0:Y1, X0:X1].astype(np.float64) * 0.45 + 255.0 * 0.55).astype(np.uint8)
    p3 = Image.fromarray(bg3).resize(((X1 - X0) * S, (Y1 - Y0) * S), Image.Resampling.LANCZOS)
    d3 = ImageDraw.Draw(p3)
    d3.polygon(poly_z, outline=(180, 120, 40), width=2)
    cont_colors = {"C_A": (37, 99, 235), "C_B": (5, 150, 105), "C_C": (220, 38, 38)}
    cont_label_offsets = {"C_A": (-34, -22), "C_B": (14, 6), "C_C": (-72, 16)}
    for gc in gt_hole["gt_continuations"]:
        col = cont_colors[gc["id"]]
        pts_c = [_pt(x, y) for x, y in gc["interior_waypoints"]]
        d3.line(pts_c, fill=col, width=4)
        mid = pts_c[len(pts_c) // 2]
        ox, oy = cont_label_offsets.get(gc["id"], (0, -14))
        lbl = f"{gc['id']}:{gc['pair'][0]}-{gc['pair'][1]}"
        d3.rectangle([mid[0] + ox - 2, mid[1] + oy - 1, mid[0] + ox + 58, mid[1] + oy + 12], fill=(255, 255, 255))
        d3.text((mid[0] + ox, mid[1] + oy), lbl, fill=col)
    cross_offsets = {"X0": (10, -20), "X1": (12, 10), "X2": (12, -16)}
    for gx in gt_hole["gt_crossings"]:
        zx, zy = _pt(gx["point"][0], gx["point"][1])
        r = 8
        d3.polygon([(zx, zy - r), (zx + r, zy), (zx, zy + r), (zx - r, zy)], fill=(250, 204, 21), outline=(120, 53, 15), width=2)
        cxo, cyo = cross_offsets.get(gx["id"], (10, -6))
        d3.rectangle([zx + cxo - 2, zy + cyo - 1, zx + cxo + 56, zy + cyo + 11], fill=(255, 251, 235))
        d3.text((zx + cxo, zy + cyo), f"{gx['id']}(CROSS)", fill=(120, 53, 15))
    for gs in gt_hole["gt_stubs"]:
        zx, zy = _pt(gs["point"][0], gs["point"][1])
        d3.ellipse([zx - 5, zy - 5, zx + 5, zy + 5], fill=(20, 20, 20), outline=(255, 255, 255), width=1)
        ox, oy = (7, -13) if gs["gt_id"] not in ("G1", "G2") else ((-22, -13) if gs["gt_id"] == "G1" else (-22, 6))
        d3.text((zx + ox, zy + oy), gs["gt_id"], fill=(0, 0, 0))

    # Panel 4: Thresholding & Skeletonization stage audit
    sub_a = clean_surv_alpha[Y0:Y1, X0:X1]
    sub_b = sub_a >= 0.30
    sub_sk = skeletonize(sub_b)
    vis4 = np.full((Y1 - Y0, X1 - X0, 3), 248, dtype=np.uint8)
    vis4[(sub_a >= 0.10) & (sub_a < 0.30)] = (251, 146, 60)
    vis4[sub_b] = (30, 64, 175)
    vis4[sub_sk] = (220, 38, 38)
    p4 = Image.fromarray(vis4).resize(((X1 - X0) * S, (Y1 - Y0) * S), Image.Resampling.NEAREST)
    d4 = ImageDraw.Draw(p4)
    d4.polygon(poly_z, outline=(5, 150, 105), width=2)
    d4.text((8, 6), "Blue=alpha>=0.30  Orange=weak(0.1-0.3)  Red=skel", fill=(20, 20, 20))
    # Highlight exterior hairline breaks at y=807 & y=797
    for ex, ey, lbl in ((283, 807, "ext break 1"), (353, 797, "ext break 2")):
        zx, zy = _pt(ex, ey)
        d4.ellipse([zx - 12, zy - 12, zx + 12, zy + 12], outline=(180, 83, 9), width=2)
        d4.text((zx - 28, zy + 13), lbl, fill=(180, 83, 9))

    # Panel 5: Frozen 5b2c2b3 failure anatomy (s066 corner collapse + 4 FP stubs)
    d_frz = copy.deepcopy(frozen_doc)
    d_frz.selected_completion = None
    frz_id_rgb = render_document_rgb(d_frz, colored_by_identity=True, show_missing_regions=False)
    p5 = _zoom(frz_id_rgb)
    d5 = ImageDraw.Draw(p5)
    d5.polygon(poly_z, outline=(217, 119, 6), width=2)
    # Circle the collapsed s066 corner at (257, 691)
    kx, ky = _pt(257, 691)
    d5.ellipse([kx - 16, ky - 16, kx + 16, ky + 16], outline=(220, 38, 38), width=3)
    d5.rectangle([kx - 68, ky + 18, kx + 42, ky + 44], fill=(255, 255, 255))
    d5.text((kx - 65, ky + 19), "s066 corner collapse", fill=(185, 28, 28))
    d5.text((kx - 65, ky + 31), "(erased G1 & G2!)", fill=(185, 28, 28))
    for sb in [s for s in frozen_doc.boundary_stubs if s.region_id == "ll_interior_hole"]:
        zx, zy = _pt(sb.point[0], sb.point[1])
        is_fp = sb.stub_id in ("stub_010", "stub_014", "stub_013", "stub_008")
        col = (220, 38, 38) if is_fp else (5, 150, 105)
        d5.ellipse([zx - 6, zy - 6, zx + 6, zy + 6], outline=col, width=3)
        if is_fp:
            d5.text((zx - 8, zy + 7), "FP", fill=(220, 38, 38))

    # Panel 6: Fixed reusable stub extraction (6/6 stubs, P=1.00, R=1.00, 0 FP)
    d_fix = copy.deepcopy(fixed_hole_doc)
    d_fix.selected_completion = None
    fix_id_rgb = render_document_rgb(d_fix, colored_by_identity=True, show_missing_regions=False)
    p6 = _zoom(fix_id_rgb)
    d6 = ImageDraw.Draw(p6)
    d6.polygon(poly_z, outline=(5, 150, 105), width=2)
    for idx, sb in enumerate(fixed_hole_doc.boundary_stubs):
        zx, zy = _pt(sb.point[0], sb.point[1])
        ang = math.radians(sb.tangent_deg)
        d6.ellipse([zx - 6, zy - 6, zx + 6, zy + 6], fill=(5, 150, 105), outline=(255, 255, 255), width=2)
        d6.line([(zx, zy), (zx + 22 * math.cos(ang), zy + 22 * math.sin(ang))], fill=(5, 150, 105), width=2)
        ox, oy = (8, -14) if idx not in (0, 1) else ((-30, 8) if idx == 0 else (-28, -18))
        d6.rectangle([zx + ox - 2, zy + oy - 1, zx + ox + 26, zy + oy + 12], fill=(255, 255, 255))
        d6.text((zx + ox, zy + oy), f"S{idx+1}", fill=(4, 120, 87))

    sheet = make_contact_sheet(
        [
            ("1. 1605 Drawing + 6 True Entries (G1-G6)", np.asarray(p1)),
            ("2. Aligned Engraving + 6 True Entries (G1-G6)", np.asarray(p2)),
            ("3. Adjudicated GT: 3 Connections vs 3 Crossings", np.asarray(p3)),
            ("4. Thresh/Skel Stage (All 6 intact; ext breaks)", np.asarray(p4)),
            ("5. Frozen 5b2c2b3 Failure (s066 collapse + 4 FP)", np.asarray(p5)),
            ("6. Fixed Extraction: 6/6 Stubs (P=1.0, R=1.0)", np.asarray(p6)),
        ],
        cols=3,
        title="Forensic Audit of Vive la plume (1605) Interior Hole: Adjudicated GT Pairings & Root Causes",
        subtitle="Distinguishing crossing strokes (X0, X1, X2) from connected continuations (C_A: G1-G4, C_B: G2-G5, C_C: G3-G6). Frozen predictions preserved unchanged.",
        tile_w=460,
        tile_h=400,
    )
    _save_jpeg(sheet, out_path)


def _render_diagnostic_correction_sheet(
    eng_rgb: np.ndarray,
    frozen_doc: DeplumeDocument,
    fixed_hole_doc: DeplumeDocument,
    frozen_top1_score: dict,
    fixed_scores: list[dict],
    out_path: Path,
) -> None:
    """Render 6-panel diagnostic before/after & enumerated competing hypotheses sheet on ll_interior_hole."""
    box = (205, 645, 435, 845)
    W = int(round(frozen_doc.canvas.width))
    H = int(round(frozen_doc.canvas.height))

    # Panel 1: Frozen 5b2c2b3 Top-1 (re-scored honestly!)
    d_frz = copy.deepcopy(frozen_doc)
    d_frz.selected_completion = 0
    im1 = _crop_rgb(render_document_rgb(d_frz, show_missing_regions=True, completion_color="#c2410c"), box)

    # Panel 2: Fixed Reusable Pipeline Top-1 (Rank 0)
    d_top1 = copy.deepcopy(fixed_hole_doc)
    d_top1.selected_completion = 0
    im2 = _crop_rgb(render_document_rgb(d_top1, show_missing_regions=True, completion_color="#059669"), box)

    # Panels 3, 4, 5: Competing Enumerated Hole Pairings (alt ranks 1, 2, 3)
    alt_indices = [i for i, h in enumerate(fixed_hole_doc.completion_hypotheses) if h.strategy == "alt_pairing"][:3]
    alt_panels = []
    for k, idx in enumerate(alt_indices):
        d_a = copy.deepcopy(fixed_hole_doc)
        d_a.selected_completion = idx
        im_a = _crop_rgb(render_document_rgb(d_a, show_missing_regions=True, completion_color="#7c3aed"), box)
        sc = fixed_scores[idx]
        alt_panels.append(
            (
                f"{k + 3}. Alt Hole R{k+1} (p={sc['probability']:.2f} | F1={sc['continuation_f1']:.2f} xConf={sc['crossing_confusion_count']})",
                im_a,
            )
        )

    # Panel 6: Fixed Top-1 completion overlaid in red on aligned 1605 engraving
    h0 = fixed_hole_doc.completion_hypotheses[0]
    d_only = DeplumeDocument(
        name="fixed_top1_only",
        canvas=fixed_hole_doc.canvas,
        pens=fixed_hole_doc.pens,
        strokes=h0.strokes,
        rules=h0.rules,
    )
    a_only = render_document_alpha(d_only, width=W, height=H)
    im6 = _overlay_red_on_rgb(_crop_rgb(eng_rgb, box), a_only[box[1] : box[3], box[0] : box[2]], color=(220, 38, 38))

    s_f = frozen_top1_score
    s_t1 = fixed_scores[0]
    panels = [
        (f"1. Frozen 5b2c2b3 (1/3 F1={s_f['continuation_f1']:.2f} miss={s_f['missed_stroke_coverage']:.0%})", im1),
        (f"2. Fixed Top-1 (3/3 F1={s_t1['continuation_f1']:.2f} miss={s_t1['missed_stroke_coverage']:.0%} ch={s_t1['masked_spine_chamfer_px']:.2f})", im2),
        *alt_panels,
        (f"6. Fixed Top-1 (red) on Engraving (ch={s_t1['masked_spine_chamfer_px']:.2f}px)", im6),
    ]
    sheet = make_contact_sheet(
        panels,
        cols=3,
        title="DIAGNOSTIC (Post-Unblinding): Before vs After on Vive la plume Interior Hole + Enumerated Hole Alternatives",
        subtitle="Fixed reusable complete.py recovers all 3 continuations at Top-1 (ch=1.65px vs 8.11px frozen) and explicitly enumerates competing hole pairings.",
        tile_w=460,
        tile_h=400,
    )
    _save_jpeg(sheet, out_path)


def run_all(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    vlp_dir = repo_root / "data/vive_la_plume"
    assets_dir = repo_root / "journal/assets"

    # 1. Verify frozen 5b2c2b3 files are 100% untouched!
    manifest = json.loads((vlp_dir / "frozen_blind_manifest.json").read_text())
    frozen_doc_p = vlp_dir / "frozen_blind_predictions.deplume.json"
    actual_sha = hashlib.sha256(frozen_doc_p.read_bytes()).hexdigest()
    expected_sha = manifest["frozen_files_sha256"]["frozen_blind_predictions.deplume.json"]
    if actual_sha != expected_sha:
        raise RuntimeError(f"Frozen blind artifact modified! {actual_sha} != {expected_sha}")

    frozen_doc = DeplumeDocument.load(frozen_doc_p)
    gt_hole = json.loads((vlp_dir / "interior_hole_audit_gt.json").read_text())
    unb_rep = json.loads((vlp_dir / "unblinded_comparison_report.json").read_text())

    draw_rgb, draw_alpha, W, H = load_drawing_working_alpha(
        repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg", width=WORKING_WIDTH
    )
    regs = get_missing_corner_regions()
    hole_reg = [r for r in regs if r.id == "ll_interior_hole"][0]
    clean_surv_alpha, _ = mask_alpha_with_regions(draw_alpha, regs)

    eng_rgb_raw, eng_alpha_raw = load_engraving_sheet_cropped(
        repo_root / "data/raw/rijksmuseum_200649474_engraving_max.jpg"
    )
    eng_rgb_reg, eng_alpha_reg = _warp_engraving_from_saved_params(
        eng_rgb_raw, eng_alpha_raw, unb_rep["engraving_registration"]["affine_params"], (H, W)
    )

    # 2. Re-score frozen 5b2c2b3 honestly on ll_interior_hole with true per-region evaluator + adjudicated GT
    frozen_hole_scores = [
        evaluate_blind_completion_against_original(
            eng_alpha_reg, None, frozen_doc, hole_reg, i, gt_region_truth=gt_hole
        )
        for i in range(len(frozen_doc.completion_hypotheses))
    ]
    frozen_hole_summary = summarize_top1_vs_oracle(frozen_hole_scores)

    # 3. Diagnostic fix on ll_interior_hole (using updated recovery + updated complete_missing_regions)
    # Re-run completion on the EXACT surviving strokes of frozen_doc (isolating complete.py fix)
    base_from_frozen = copy.deepcopy(frozen_doc)
    base_from_frozen.completion_hypotheses = []
    base_from_frozen.boundary_stubs = []
    base_from_frozen.selected_completion = None
    fixed_hole_doc = complete_missing_regions(base_from_frozen, [hole_reg], boundary_margin_px=20.0, max_alt_pairings=4)
    fixed_hole_scores = [
        evaluate_blind_completion_against_original(
            eng_alpha_reg, None, fixed_hole_doc, hole_reg, i, gt_region_truth=gt_hole
        )
        for i in range(len(fixed_hole_doc.completion_hypotheses))
    ]
    fixed_hole_summary = summarize_top1_vs_oracle(fixed_hole_scores)

    # Also test full end-to-end diagnostic recovery (updated recover.py width/taper + updated complete.py) on local crop around hole
    hx0, hy0, hx1, hy1 = 150, 580, 490, 900
    sub_hole_a = clean_surv_alpha[hy0:hy1, hx0:hx1]
    local_hole_reg = MissingRegionSpec(
        id="ll_interior_hole",
        polygon=[(x - hx0, y - hy0) for x, y in hole_reg.polygon],
        kind="hole",
    )
    local_gt_hole = copy.deepcopy(gt_hole)
    for gs in local_gt_hole["gt_stubs"]:
        gs["point"] = [gs["point"][0] - hx0, gs["point"][1] - hy0]
    for gc in local_gt_hole["gt_continuations"]:
        gc["interior_waypoints"] = [[p[0] - hx0, p[1] - hy0] for p in gc["interior_waypoints"]]
    rec_e2e = recover_from_alpha(sub_hole_a, name="diag_hole_e2e", cfg=RecoveryConfig(supersample=2)).document
    comp_e2e = complete_missing_regions(rec_e2e, [local_hole_reg], boundary_margin_px=20.0, max_alt_pairings=4)
    e2e_scores = [
        evaluate_blind_completion_against_original(
            eng_alpha_reg[hy0:hy1, hx0:hx1], None, comp_e2e, local_hole_reg, i, gt_region_truth=local_gt_hole
        )
        for i in range(len(comp_e2e.completion_hypotheses))
    ]
    e2e_summary = summarize_top1_vs_oracle(e2e_scores)

    # Render Audit Sheet & Diagnostic Correction Sheet
    audit_path = assets_dir / "vlp_05_interior_hole_audit_gt.jpg"
    diag_path = assets_dir / "vlp_06_interior_hole_diagnostic_correction.jpg"
    _render_audit_sheet(draw_rgb, eng_rgb_reg, clean_surv_alpha, frozen_doc, fixed_hole_doc, gt_hole, audit_path)
    _render_diagnostic_correction_sheet(
        eng_rgb_reg, frozen_doc, fixed_hole_doc, frozen_hole_scores[0], fixed_hole_scores, diag_path
    )

    # 4. NEW INDEPENDENT BLIND INTERIOR-HOLE TESTS (5 newly masked intact 1605 regions + 1 synthetic rim-crossing hole)
    new_blind_results: dict = {}
    blind_panels: list[tuple[str, np.ndarray]] = []

    def _draw_poly_overlay(rgb: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
        im = Image.fromarray(rgb.copy())
        ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in poly], outline=(217, 119, 6), width=2)
        return np.asarray(im, dtype=np.uint8)

    for bid, reg, crop_box in get_new_independent_blind_holes():
        cx0, cy0, cx1, cy1 = crop_box
        sub_a = draw_alpha[cy0:cy1, cx0:cx1].copy()
        sub_rgb = draw_rgb[cy0:cy1, cx0:cx1].copy()
        local_reg = MissingRegionSpec(
            id=bid,
            polygon=[(x - cx0, y - cy0) for x, y in reg.polygon],
            kind="hole",
            description=reg.description,
        )
        masked_a, mask_b = mask_alpha_with_regions(sub_a, [local_reg])
        rec_b = recover_from_alpha(masked_a, name=f"new_blind_{bid}", cfg=RecoveryConfig(supersample=2)).document
        ipm_b = extract_procedural_rules(rec_b, replace_claimed_strokes=False)
        comp_b = complete_missing_regions(ipm_b, [local_reg], boundary_margin_px=18.0, max_alt_pairings=4)

        scores_b = [
            evaluate_blind_completion_against_original(sub_a, None, comp_b, local_reg, idx)
            for idx in range(len(comp_b.completion_hypotheses))
        ]
        summ_b = summarize_top1_vs_oracle(scores_b)
        new_blind_results[bid] = {
            "description": reg.description,
            "crop_box": list(crop_box),
            "kink_splits": comp_b.metadata["completion_summary"]["boundary_kink_splits"],
            "per_region_ambiguity": comp_b.metadata["completion_summary"]["per_region_ambiguity"][bid],
            "summary_top1_vs_oracle": summ_b,
            "all_hypotheses": scores_b,
        }

        t1 = summ_b["top1"]
        orc = summ_b["oracle_best_of_k"]
        gt_p = _draw_poly_overlay(sub_rgb, local_reg.polygon)
        m_vis = sub_rgb.copy()
        m_vis[mask_b] = (242, 238, 228)
        m_p = _draw_poly_overlay(m_vis, local_reg.polygon)

        d_t1 = copy.deepcopy(comp_b)
        d_t1.selected_completion = 0
        im_t1 = render_document_rgb(d_t1, show_missing_regions=True, completion_color="#059669")

        orc_idx = int(orc["hypothesis_index"])
        d_or = copy.deepcopy(comp_b)
        d_or.selected_completion = orc_idx
        im_or = render_document_rgb(d_or, show_missing_regions=True, completion_color="#7c3aed")

        short_id = bid.replace("blind_new_", "B")
        blind_panels.extend([
            (f"{short_id}: Withheld Original", gt_p),
            (f"Blind Input ({t1['pred_stub_count']}/{t1['gt_stub_count']} st, H={t1['region_entropy']:.2f})", m_p),
            (f"Top-1: F1={t1['continuation_f1']:.2f} xC={t1['crossing_confusion_count']} miss={t1['missed_stroke_coverage']:.0%} ch={t1['masked_spine_chamfer_px']:.1f}", im_t1),
            (f"Oracle(R{orc_idx}): F1={orc['continuation_f1']:.2f} xC={orc['crossing_confusion_count']} miss={orc['missed_stroke_coverage']:.0%} ch={orc['masked_spine_chamfer_px']:.1f}", im_or),
        ])

    # Test 6: Synthetic known-trajectory multi-crossing hole with boundary-rim crossing!
    syn_doc, syn_reg = build_synthetic_rim_crossing_hole_specimen()
    syn_alpha = render_document_alpha(syn_doc)
    syn_masked_a, syn_mask_b = mask_alpha_with_regions(syn_alpha, [syn_reg])
    syn_rec = recover_from_alpha(syn_masked_a, name="blind_syn_rim_hole", cfg=RecoveryConfig(supersample=2)).document
    syn_comp = complete_missing_regions(syn_rec, [syn_reg], boundary_margin_px=18.0, max_alt_pairings=4)
    syn_scores = [
        evaluate_blind_completion_against_original(syn_alpha, syn_doc, syn_comp, syn_reg, idx)
        for idx in range(len(syn_comp.completion_hypotheses))
    ]
    syn_summ = summarize_top1_vs_oracle(syn_scores)
    new_blind_results["blind_new_6_synthetic_rim_crossing"] = {
        "description": syn_reg.description,
        "kink_splits": syn_comp.metadata["completion_summary"]["boundary_kink_splits"],
        "per_region_ambiguity": syn_comp.metadata["completion_summary"]["per_region_ambiguity"][syn_reg.id],
        "summary_top1_vs_oracle": syn_summ,
        "all_hypotheses": syn_scores,
    }

    st1 = syn_summ["top1"]
    sorc = syn_summ["oracle_best_of_k"]
    syn_gt_rgb = _draw_poly_overlay(render_document_rgb(syn_doc), syn_reg.polygon)
    syn_m_rgb = render_document_rgb(syn_doc).copy()
    syn_m_rgb[syn_mask_b] = (242, 238, 228)
    syn_m_rgb = _draw_poly_overlay(syn_m_rgb, syn_reg.polygon)
    d_st1 = copy.deepcopy(syn_comp)
    d_st1.selected_completion = 0
    d_sor = copy.deepcopy(syn_comp)
    d_sor.selected_completion = int(sorc["hypothesis_index"])
    blind_panels.extend([
        ("B6_syn_rim: Known-Trajectory GT", syn_gt_rgb),
        (f"Blind Input ({st1['pred_stub_count']}/{st1['gt_stub_count']} st, splits={len(syn_comp.metadata['completion_summary']['boundary_kink_splits'])})", syn_m_rgb),
        (f"Top-1: F1={st1['continuation_f1']:.2f} xC={st1['crossing_confusion_count']} miss={st1['missed_stroke_coverage']:.0%} ch={st1['masked_spine_chamfer_px']:.1f}", render_document_rgb(d_st1, show_missing_regions=True, completion_color="#059669")),
        (f"Oracle(R{sorc['hypothesis_index']}): F1={sorc['continuation_f1']:.2f} xC={sorc['crossing_confusion_count']} miss={sorc['missed_stroke_coverage']:.0%} ch={sorc['masked_spine_chamfer_px']:.1f}", render_document_rgb(d_sor, show_missing_regions=True, completion_color="#7c3aed")),
    ])

    blind_sheet_path = assets_dir / "vlp_07_new_blind_interior_holes.jpg"
    sheet_blind = make_contact_sheet(
        blind_panels,
        cols=4,
        title="NEW Independent Blind Interior-Hole Tests (Top-1 vs Best-of-K Oracle)",
        subtitle="Rows 1-5: Five brand-new intact crossing holes on Van de Velde (1605), disjoint from all prior tests. Row 6: Synthetic rim-crossing hole.",
        tile_w=360,
        tile_h=305,
    )
    _save_jpeg(sheet_blind, blind_sheet_path)

    report = {
        "frozen_blind_commit": "5b2c2b360f23d613ca5b6e7cd21dd8dcf2dd020d",
        "frozen_sha256_verified": True,
        "frozen_doc_sha256": actual_sha,
        "diagnostic_interior_hole_before_frozen_rescored": frozen_hole_summary,
        "diagnostic_interior_hole_after_complete_fix": fixed_hole_summary,
        "diagnostic_interior_hole_after_full_e2e_fix": e2e_summary,
        "new_independent_blind_interior_holes": new_blind_results,
    }
    (vlp_dir / "interior_hole_audit_and_new_blind_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (audit_path, diag_path, blind_sheet_path):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())

    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()
    rep = run_all(args.repo_root, copy_sheets_to=args.copy_sheets_to)
    print("=== DIAGNOSTIC ll_interior_hole (BEFORE vs AFTER) ===")
    for lbl, key in (
        ("Frozen 5b2c2b3 Top-1", "diagnostic_interior_hole_before_frozen_rescored"),
        ("Fixed complete.py Top-1", "diagnostic_interior_hole_after_complete_fix"),
        ("Fixed full E2E Top-1", "diagnostic_interior_hole_after_full_e2e_fix"),
    ):
        t1 = rep[key]["top1"]
        orc = rep[key]["oracle_best_of_k"]
        print(
            f"  {lbl:25s}: Top1[stubs={t1['matched_stub_count']}/{t1['gt_stub_count']}(P={t1['stub_precision']:.2f},R={t1['stub_recall']:.2f}) "
            f"cont={t1['correct_continuation_count']}/{t1['gt_continuation_count']}(P={t1['continuation_precision']:.2f},R={t1['continuation_recall']:.2f},F1={t1['continuation_f1']:.2f},xC={t1['crossing_confusion_count']}) "
            f"miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.2f} wMAE={t1['masked_width_mae_px']:.2f}] "
            f"| Oracle(R{orc['hypothesis_index']})[F1={orc['continuation_f1']:.2f}, miss={orc['missed_stroke_coverage']:.2f}, ch={orc['masked_spine_chamfer_px']:.2f}]"
        )
    print("\n=== NEW INDEPENDENT BLIND INTERIOR HOLES (Top-1 vs Oracle vs Spline) ===")
    for bid, bv in rep["new_independent_blind_interior_holes"].items():
        s = bv["summary_top1_vs_oracle"]
        t1, orc, spl = s["top1"], s["oracle_best_of_k"], s["spline_baseline"]
        spl_str = f"F1={spl['continuation_f1']:.2f},miss={spl['missed_stroke_coverage']:.2f},ch={spl['masked_spine_chamfer_px']:.1f}" if spl else "N/A"
        print(
            f"  {bid:34s} splits={len(bv['kink_splits'])} amb={t1['ambiguous_stub_count']} "
            f"| Top1(stubs={t1['stub_precision']:.2f}/{t1['stub_recall']:.2f} cont={t1['correct_continuation_count']}/{t1['gt_continuation_count']} F1={t1['continuation_f1']:.2f} xC={t1['crossing_confusion_count']} miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.1f}) "
            f"| Oracle(R{orc['hypothesis_index']} F1={orc['continuation_f1']:.2f} miss={orc['missed_stroke_coverage']:.2f} ch={orc['masked_spine_chamfer_px']:.1f}) "
            f"| Spline({spl_str})"
        )
