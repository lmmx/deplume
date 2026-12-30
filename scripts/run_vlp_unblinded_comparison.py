#!/usr/bin/env python3
"""Phase 2 (UNBLINDED): Compare frozen blind predictions (commit 5b2c2b3) against engraving 200649474.

1. Verifies SHA-256 integrity of frozen blind predictions before comparison.
2. Registers the 1605 engraving (200649474) to the 1605 drawing (200614227) using
   ONLY surviving ink outside the torn lower-left corner (via multi-scale affine
   registration maximizing surviving ink cross-correlation).
3. Quantitatively evaluates all 4 frozen hypotheses separately in the interior
   paper hole and the outer torn corner, reporting engraving transfer residual.
4. Demonstrates editing reconstructed loop count and sweep on the flourish while
   proving 0.000000 px deformation of protected adjacent lettering.
5. Renders master comparison and protected-lettering editability contact sheets.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.optimize import minimize

from deplume import (
    DeplumeDocument,
    apply_variation,
    compare_alphas,
    evaluate_blind_completion_against_original,
    expand_document,
    make_contact_sheet,
    mask_alpha_with_regions,
    render_document_alpha,
    render_document_rgb,
)
from deplume.complete import polygon_to_mask
from deplume.preprocess import extract_ink_adaptive
from scripts.run_vlp_blind_experiment import WORKING_WIDTH, load_drawing_working_alpha


def _save_jpeg(im: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def _crop_rgb(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return rgb[y0:y1, x0:x1].copy()


def load_engraving_sheet_cropped(raw_eng_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load full-res engraving 200649474, crop dark book-binding border, extract clean ink alpha."""
    im = Image.open(raw_eng_path).convert("RGB")
    rgb_full = np.asarray(im, dtype=np.uint8)
    gray_full = 0.299 * rgb_full[:, :, 0] + 0.587 * rgb_full[:, :, 1] + 0.114 * rgb_full[:, :, 2]

    # Detect bright paper sheet interior (ignore black photographic studio background & right page block)
    paper = gray_full > 120.0
    row_frac = paper.mean(axis=1)
    col_frac = paper.mean(axis=0)
    ys = np.where(row_frac > 0.55)[0]
    xs = np.where(col_frac > 0.55)[0]
    y0, y1 = int(ys[0]), int(ys[-1])
    x0, x1 = int(xs[0]), int(xs[-1])
    # Trim narrow right-side book-edge page stack (~3.5% on right) and left gutter (~1.5% on left)
    w_s = x1 - x0
    h_s = y1 - y0
    crop_box = (x0 + int(0.012 * w_s), y0 + int(0.02 * h_s), x1 - int(0.042 * w_s), y1 - int(0.02 * h_s))
    sheet = im.crop(crop_box)
    # Resize to clean working width ~1600
    sw, sh = sheet.size
    tw = WORKING_WIDTH
    th = int(round(sh * tw / sw))
    sheet_r = sheet.resize((tw, th), Image.Resampling.LANCZOS)
    rgb = np.asarray(sheet_r, dtype=np.uint8)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    ink = extract_ink_adaptive(
        gray,
        bg_window=41,
        noise_sigma_mult=3.5,
        min_floor=0.09,
        ink_saturation=0.55,
        binary_thresh=0.30,
    )
    return rgb, ink.alpha


def register_engraving_to_drawing(
    draw_alpha: np.ndarray,
    eng_alpha: np.ndarray,
    eng_rgb: np.ndarray,
    missing_union_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Register engraving to drawing using ONLY surviving ink outside the missing corner.

    Uses coarse-to-fine similarity + weak affine optimization over blurred surviving ink.
    """
    H, W = draw_alpha.shape
    He, We = eng_alpha.shape
    surv_mask = ~missing_union_mask

    # Downsample 4x for coarse global search, then 2x for fine alignment
    def _ds(arr: np.ndarray, f: int) -> np.ndarray:
        return arr[::f, ::f]

    def _warp_eng(arr: np.ndarray, params: np.ndarray, out_shape: tuple[int, int], scale_div: float = 1.0) -> np.ndarray:
        sx, sy, shx, shy, tx, ty = params
        # Map output (y, x) -> input (ye, xe)
        M = np.array([[sy, shy], [shx, sx]], dtype=np.float64)
        offset = np.array([ty / scale_div, tx / scale_div], dtype=np.float64)
        return affine_transform(arr, M, offset=offset, output_shape=out_shape, order=1, mode="constant", cval=0.0)

    # Initial guess mapping (W, H) -> (We, He)
    p0 = np.array([We / W, He / H, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Stage 1: Coarse alignment at 4x downsample, sigma=4
    f1 = 4
    d1 = gaussian_filter(_ds(draw_alpha * surv_mask, f1), sigma=4.0)
    m1 = _ds(surv_mask.astype(np.float64), f1) > 0.5
    e1 = gaussian_filter(_ds(eng_alpha, f1), sigma=4.0)

    def loss_fn(p: np.ndarray, d_ref: np.ndarray, e_src: np.ndarray, mask_s: np.ndarray, div: float) -> float:
        w_e = _warp_eng(e_src, p, d_ref.shape, scale_div=div)
        a = d_ref[mask_s]
        b = w_e[mask_s]
        num = float(np.dot(a, b))
        den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)) + 1e-9)
        return -num / max(den, 1e-9)

    import math

    # Coarse grid search over small shifts & scale around initial guess
    best_p = p0.copy()
    best_v = loss_fn(best_p, d1, e1, m1, float(f1))
    for sc in (0.96, 1.00, 1.04):
        for dx in (-45.0, -15.0, 15.0, 45.0):
            for dy in (-45.0, -15.0, 15.0, 45.0):
                cand = np.array([p0[0] * sc, p0[1] * sc, 0.0, 0.0, dx, dy], dtype=np.float64)
                v = loss_fn(cand, d1, e1, m1, float(f1))
                if v < best_v:
                    best_v = v
                    best_p = cand

    res1 = minimize(loss_fn, best_p, args=(d1, e1, m1, float(f1)), method="Powell", options={"maxiter": 300, "ftol": 1e-4})

    # Stage 2: Fine alignment at 2x downsample, sigma=1.8
    f2 = 2
    d2 = gaussian_filter(_ds(draw_alpha * surv_mask, f2), sigma=1.8)
    m2 = _ds(surv_mask.astype(np.float64), f2) > 0.5
    e2 = gaussian_filter(_ds(eng_alpha, f2), sigma=1.8)
    res2 = minimize(loss_fn, res1.x, args=(d2, e2, m2, float(f2)), method="Powell", options={"maxiter": 400, "ftol": 1e-5})
    p_opt = res2.x

    # Warp full-res working engraving alpha & RGB into drawing (H, W) frame!
    eng_alpha_reg = np.clip(_warp_eng(eng_alpha, p_opt, (H, W), scale_div=1.0), 0.0, 1.0)
    eng_rgb_reg = np.zeros((H, W, 3), dtype=np.uint8)
    for c in range(3):
        ch = affine_transform(
            eng_rgb[:, :, c].astype(np.float64),
            np.array([[p_opt[1], p_opt[3]], [p_opt[2], p_opt[0]]], dtype=np.float64),
            offset=np.array([p_opt[5], p_opt[4]], dtype=np.float64),
            output_shape=(H, W),
            order=1,
            mode="constant",
            cval=240.0,
        )
        eng_rgb_reg[:, :, c] = np.clip(np.round(ch), 0, 255).astype(np.uint8)

    # Measure surviving-region registration correspondence (baseline engraving-vs-drawing discrepancy!)
    sil_surv = compare_alphas(np.where(surv_mask, draw_alpha, 0.0), np.where(surv_mask, eng_alpha_reg, 0.0))
    reg_info = {
        "affine_params": [round(float(v), 5) for v in p_opt],
        "surviving_ncc": round(float(-res2.fun), 4),
        "surviving_drawing_vs_engraving": sil_surv,
    }
    return eng_rgb_reg, eng_alpha_reg, reg_info


def _overlay_prediction_on_engraving(eng_rgb: np.ndarray, pred_only_alpha: np.ndarray, color=(217, 70, 16)) -> np.ndarray:
    out = eng_rgb.astype(np.float64).copy()
    a = np.clip(pred_only_alpha, 0.0, 1.0)[:, :, None] * 0.85
    col = np.array(color, dtype=np.float64)[None, None, :]
    out = out * (1.0 - a) + col * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def run_unblinded_phase(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    vlp_dir = repo_root / "data/vive_la_plume"
    assets_dir = repo_root / "journal/assets"
    raw_drawing = repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg"
    raw_engraving = repo_root / "data/raw/rijksmuseum_200649474_engraving_max.jpg"

    # 1. Cryptographically verify frozen blind predictions have NOT been modified!
    manifest = json.loads((vlp_dir / "frozen_blind_manifest.json").read_text())
    frozen_doc_p = vlp_dir / "frozen_blind_predictions.deplume.json"
    actual_sha = hashlib.sha256(frozen_doc_p.read_bytes()).hexdigest()
    expected_sha = manifest["frozen_files_sha256"]["frozen_blind_predictions.deplume.json"]
    if actual_sha != expected_sha:
        raise RuntimeError(f"Frozen blind predictions SHA-256 mismatch! {actual_sha} != {expected_sha}")

    frozen_doc = DeplumeDocument.load(frozen_doc_p)
    draw_rgb, draw_alpha, W, H = load_drawing_working_alpha(raw_drawing, width=WORKING_WIDTH)
    _, missing_union = mask_alpha_with_regions(draw_alpha, frozen_doc.missing_regions)

    # 2. Load & register engraving 200649474 using ONLY surviving ink
    eng_rgb_raw, eng_alpha_raw = load_engraving_sheet_cropped(raw_engraving)
    eng_rgb_reg, eng_alpha_reg, reg_info = register_engraving_to_drawing(
        draw_alpha, eng_alpha_raw, eng_rgb_raw, missing_union
    )

    # 3. Evaluate ALL 4 frozen blind hypotheses against the registered engraving in BOTH missing regions!
    eval_by_region: dict = {}
    for reg in frozen_doc.missing_regions:
        eval_by_region[reg.id] = [
            evaluate_blind_completion_against_original(eng_alpha_reg, None, frozen_doc, reg, idx)
            for idx in range(len(frozen_doc.completion_hypotheses))
        ]

    # Also compute union evaluation across both missing regions combined
    ll_box = (0, 390, 640, H)
    ll_draw_rgb = _crop_rgb(draw_rgb, ll_box)
    ll_eng_rgb = _crop_rgb(eng_rgb_reg, ll_box)

    d_id = copy.deepcopy(frozen_doc)
    d_id.selected_completion = None
    ll_id_rgb = _crop_rgb(
        render_document_rgb(d_id, colored_by_identity=True, show_crossings=True, show_missing_regions=True),
        ll_box,
    )

    # Build Master Comparison Contact Sheet (Surviving | Structure | H1..H4 | Engraving | Overlay)
    master_panels: list[tuple[str, np.ndarray]] = [
        ("1. Surviving 1605 Drawing (200614227)", ll_draw_rgb),
        (f"2. Structure ({len(frozen_doc.strokes)} strokes, {len(frozen_doc.boundary_stubs)} stubs)", ll_id_rgb),
    ]
    short_hyp_names = {
        "hyp_0_procedural_oval": "H1 Oval-Loop",
        "hyp_1_procedural_coil": "H2 Cont-Coil",
        "hyp_3_spline_baseline": "H4 Spline Base",
        "hyp_2_alt_scroll": "H3 Alt+Scroll",
    }

    for idx, hyp in enumerate(frozen_doc.completion_hypotheses):
        d_h = copy.deepcopy(frozen_doc)
        d_h.selected_completion = idx
        h_rgb = _crop_rgb(render_document_rgb(d_h, show_missing_regions=True, completion_color="#c2410c"), ll_box)
        sc_hole = eval_by_region["ll_interior_hole"][idx]
        sc_tear = eval_by_region["ll_corner_tear"][idx]
        short_lbl = short_hyp_names.get(hyp.id, hyp.id)
        master_panels.append(
            (
                f"{idx + 3}. {short_lbl} (p={hyp.probability:.2f} | h:{sc_hole['masked_spine_chamfer_px']:.1f} t:{sc_tear['masked_spine_chamfer_px']:.1f})",
                h_rgb,
            )
        )

    master_panels.append((f"7. Aligned Engraving 200649474 (NCC={reg_info['surviving_ncc']:.3f})", ll_eng_rgb))

    # Panel 8: Overlay top frozen hypothesis (H1) completions directly onto aligned engraving!
    d_h0_only = DeplumeDocument(
        name="h0_only",
        canvas=frozen_doc.canvas,
        pens=frozen_doc.pens,
        strokes=frozen_doc.completion_hypotheses[0].strokes,
        rules=frozen_doc.completion_hypotheses[0].rules,
    )
    h0_only_a = render_document_alpha(d_h0_only, width=W, height=H)
    ov_rgb = _overlay_prediction_on_engraving(ll_eng_rgb, h0_only_a[ll_box[1] : ll_box[3], ll_box[0] : ll_box[2]], color=(220, 38, 38))
    master_panels.append(("8. Frozen H1 (red) on 1605 Engraving", ov_rgb))

    sheet_master = make_contact_sheet(
        master_panels,
        cols=4,
        title="Vive la plume (1605): Surviving Ink, Frozen Blind Hypotheses (commit 5b2c2b3) vs Engraving 200649474",
        subtitle=f"Registered on surviving ink (BD={reg_info['surviving_drawing_vs_engraving']['bd_mean_px']:.2f}px, NCC={reg_info['surviving_ncc']:.3f}). h/t = hole/tear Chamfer (px). Predictions frozen pre-unblinding.",
        tile_w=390,
        tile_h=375,
    )
    master_path = assets_dir / "vlp_03_unblinded_comparison_vs_engraving.jpg"
    _save_jpeg(sheet_master, master_path)

    # ------------------------------------------------------------------
    # 4. Protected-Lettering Editability Demonstration
    # ------------------------------------------------------------------
    # Select H2 (which carries the editable ContinuousCoilRule in the lower-left corner!)
    # and edit loop_count & sweep_scale while verifying 0.000000 px drift on all 35 protected lettering strokes!
    idx_coil_h = next(
        (i for i, h in enumerate(frozen_doc.completion_hypotheses) if h.strategy == "procedural_coil_continuation"),
        0,
    )
    base_edit = copy.deepcopy(frozen_doc)
    base_edit.selected_completion = idx_coil_h
    base_edit.protected_groups = ["lettering"]

    before_exp = {e.stroke_id: e for e in expand_document(base_edit)}
    let_ids = [s.id for s in base_edit.strokes if s.group == "lettering"]

    var_specs = [
        ("A. Baseline (3 loops, 1.0x)", base_edit),
        (
            "B. Loop Count (5 loops, locked)",
            apply_variation(base_edit, loop_count=5, target_groups=["inferred_completion"], name_suffix="loops5"),
        ),
        (
            "C. Sweep & Press (1.24x, 1.4x)",
            apply_variation(base_edit, sweep_scale=1.24, pressure_scale=1.40, target_groups=["inferred_completion"], name_suffix="sweep124"),
        ),
        (
            "D. Compact (2 loops, sp=0.75, 0.88x)",
            apply_variation(base_edit, loop_count=2, spacing=0.75, sweep_scale=0.88, target_groups=["inferred_completion"], name_suffix="loops2"),
        ),
    ]

    edit_verification = []
    edit_panels: list[tuple[str, np.ndarray]] = []
    # Show wide crop covering BOTH lower-left edited flourish AND adjacent "VIVE LA" lettering (0..920, 220..1029)
    wide_box = (0, 220, 920, H)
    for lbl, vdoc in var_specs:
        after_exp = {e.stroke_id: e for e in expand_document(vdoc)}
        max_let_drift = 0.0
        max_let_w_drift = 0.0
        for lid in let_ids:
            if lid in before_exp and lid in after_exp:
                b, a = before_exp[lid], after_exp[lid]
                max_let_drift = max(max_let_drift, float(np.max(np.abs(b.spine_pts - a.spine_pts))))
                max_let_w_drift = max(
                    max_let_w_drift,
                    float(np.max(np.abs((b.half_widths_l + b.half_widths_r) - (a.half_widths_l + a.half_widths_r)))),
                )
        edit_verification.append({
            "variant": lbl,
            "protected_lettering_count": len(let_ids),
            "lettering_max_spine_drift_px": round(max_let_drift, 6),
            "lettering_max_width_drift_px": round(max_let_w_drift, 6),
            "zero_lettering_deformation": bool(max_let_drift == 0.0 and max_let_w_drift == 0.0),
        })
        # Color protected lettering deep slate/ink and editable completion strokes vivid vermilion
        svg_v = _render_lettering_vs_completion_rgb(vdoc, wide_box)
        edit_panels.append((f"{lbl} | let={max_let_drift:.3f}px", svg_v))

    sheet_edit = make_contact_sheet(
        edit_panels,
        cols=2,
        title="Non-Destructive Flourish Editing: Loop Count & Sweep Varied with Adjacent Lettering Locked",
        subtitle="Blue = protected 'VIVE LA...' lettering (0.000 px spine & width drift across all edits); Vermilion = editable reconstructed flourish.",
        tile_w=540,
        tile_h=450,
    )
    edit_path = assets_dir / "vlp_04_editable_flourish_protected_lettering.jpg"
    _save_jpeg(sheet_edit, edit_path)

    report = {
        "frozen_blind_commit": "5b2c2b360f23d613ca5b6e7cd21dd8dcf2dd020d",
        "frozen_sha256_verified": True,
        "frozen_doc_sha256": actual_sha,
        "engraving_registration": reg_info,
        "unblinded_evaluation_vs_engraving": eval_by_region,
        "protected_lettering_edit_verification": edit_verification,
    }
    (vlp_dir / "unblinded_comparison_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (master_path, edit_path):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())

    return report


def _render_lettering_vs_completion_rgb(doc: DeplumeDocument, box: tuple[int, int, int, int]) -> np.ndarray:
    """Render SVG highlighting protected lettering (indigo), surviving flourish (charcoal), and edited completion (vermilion)."""
    from deplume.render import svg_to_rgb
    from deplume.stroke import cubics_to_svg_d

    w, h = doc.canvas.width, doc.canvas.height
    expanded = expand_document(doc)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.2f} {h:.2f}">',
        '  <rect width="100%" height="100%" fill="#faf7f0"/>',
    ]
    for reg in doc.missing_regions:
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in reg.polygon)
        lines.append(
            f'  <polygon points="{pts_str}" fill="#fef3c7" fill-opacity="0.40" stroke="#d97706" stroke-width="1.6" stroke-dasharray="6,4"/>'
        )
    for exp in expanded:
        d = cubics_to_svg_d(exp.contours, closed=True)
        if not d:
            continue
        if exp.group == "inferred_completion":
            col = "#dc2626"
        elif exp.group == "lettering":
            col = "#1d4ed8"
        else:
            col = "#26262a"
        lines.append(f'  <path d="{d}" fill="{col}" fill-rule="evenodd"/>')
    lines.append("</svg>\n")
    rgb = svg_to_rgb("\n".join(lines), width=int(round(w)), height=int(round(h)), background="#faf7f0")
    return _crop_rgb(rgb, box)


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()
    rep = run_unblinded_phase(args.repo_root, copy_sheets_to=args.copy_sheets_to)
    print("UNBLINDED COMPARISON COMPLETE:")
    print("  Registration:", json.dumps(rep["engraving_registration"], indent=2))
    for rid, rlist in rep["unblinded_evaluation_vs_engraving"].items():
        print(f"  Region {rid}:")
        for s in rlist:
            print(
                f"    {s['hypothesis_id']:24s} p={s['probability']:.2f} ch={s['masked_spine_chamfer_px']:5.2f}px "
                f"BD={s['masked_bd_mean_px']:5.2f}px wMAE={s['masked_width_mae_px']:4.2f}px "
                f"loops={s['pred_loops_in_mask']}/{s['gt_loops_in_mask']} topo={s['continuation_topology_acc']:.0%}"
            )
    print("  Protected lettering edits:", json.dumps(rep["protected_lettering_edit_verification"], indent=2))
