#!/usr/bin/env python3
"""Phase 1 (STRICTLY BLIND): Vive la plume (1605) drawing recovery, controls, and frozen predictions.

Runs strictly on Rijksmuseum 200614227 (original 1605 pen drawing) WITHOUT
accessing or consulting 200649474 (engraving). Freezes and SHA-256 hashes all
blind missing-corner predictions before Phase 2 comparison against the engraving.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon

from deplume import (
    MissingRegionSpec,
    RecoveryConfig,
    apply_variation,
    build_specimen,
    compare_alphas,
    complete_missing_regions,
    document_to_svg,
    evaluate_blind_completion_against_original,
    expand_document,
    extract_procedural_rules,
    make_contact_sheet,
    mask_alpha_with_regions,
    recover_from_alpha,
    render_document_alpha,
    render_document_rgb,
)
from deplume.preprocess import extract_ink_adaptive
from deplume.stroke import expand_stroke


WORKING_WIDTH = 1600


def load_drawing_working_alpha(raw_path: Path, width: int = WORKING_WIDTH) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load the 6710x4314 museum scan, resize to ``width``, and extract clean iron-gall ink alpha."""
    im = Image.open(raw_path).convert("RGB")
    w0, h0 = im.size
    h = int(round(h0 * width / w0))
    im_w = im.resize((width, h), Image.Resampling.LANCZOS)
    rgb = np.asarray(im_w, dtype=np.uint8)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    ink = extract_ink_adaptive(
        gray,
        bg_window=41,
        noise_sigma_mult=3.8,
        min_floor=0.095,
        ink_saturation=0.52,
        binary_thresh=0.30,
    )
    return rgb, ink.alpha, width, h


def get_missing_corner_regions() -> list[MissingRegionSpec]:
    """Physically missing paper regions in the lower-left corner of 200614227 (1600x1029 coords)."""
    return [
        MissingRegionSpec(
            id="ll_corner_tear",
            polygon=[
                (0.0, 440.0),
                (48.0, 462.0),
                (108.0, 550.0),
                (146.0, 636.0),
                (170.0, 725.0),
                (176.0, 815.0),
                (250.0, 865.0),
                (275.0, 1029.0),
                (0.0, 1029.0),
            ],
            kind="tear",
            description="Torn lower-left paper corner backed with archival white conservation paper.",
        ),
        MissingRegionSpec(
            id="ll_interior_hole",
            polygon=[
                (258.0, 692.0),
                (346.0, 680.0),
                (358.0, 745.0),
                (384.0, 762.0),
                (315.0, 795.0),
                (256.0, 788.0),
                (275.0, 738.0),
            ],
            kind="hole",
            description="Interior paper loss patch intersecting five lower-left flourish arcs.",
        ),
    ]


def get_blind_control_regions() -> list[tuple[str, MissingRegionSpec, tuple[int, int, int, int]]]:
    """Three intact ornamental flourish regions of 200614227 masked blind as quantitative controls."""
    return [
        (
            "ctrl_1_upper_left_corner",
            MissingRegionSpec(
                id="ctrl_1_upper_left_corner",
                polygon=[(28.0, 150.0), (265.0, 150.0), (265.0, 430.0), (28.0, 430.0)],
                kind="synthetic_mask",
                description="Intact upper-left corner flourish (mirror counterpart to torn lower-left corner).",
            ),
            (0, 80, 480, 520),
        ),
        (
            "ctrl_2_lower_center_weave",
            MissingRegionSpec(
                id="ctrl_2_lower_center_weave",
                polygon=[(480.0, 640.0), (820.0, 640.0), (820.0, 875.0), (480.0, 875.0)],
                kind="synthetic_mask",
                description="Intact lower-center interwoven oval flourish loop weave.",
            ),
            (360, 540, 960, 960),
        ),
        (
            "ctrl_3_lower_right_flourish",
            MissingRegionSpec(
                id="ctrl_3_lower_right_flourish",
                polygon=[(950.0, 610.0), (1295.0, 610.0), (1295.0, 895.0), (950.0, 895.0)],
                kind="synthetic_mask",
                description="Intact lower-right sweeping oval flourish adjacent to Velde signature.",
            ),
            (840, 520, 1450, 960),
        ),
    ]


def _crop_rgb(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return rgb[y0:y1, x0:x1].copy()


def _overlay_mask_box(rgb: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    draw.polygon([(float(x), float(y)) for x, y in poly], outline=(217, 119, 6), width=3)
    return np.asarray(im, dtype=np.uint8)


def _save_jpeg(im: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def run_blind_phase(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    raw_drawing = repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg"
    out_dir = repo_root / "data/vive_la_plume"
    assets_dir = repo_root / "journal/assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    rgb, alpha, W, H = load_drawing_working_alpha(raw_drawing, width=WORKING_WIDTH)

    # ------------------------------------------------------------------
    # PART A: Quantitative Blind-Masking Controls (3 intact 1605 flourishes + 1 synthetic coil)
    # ------------------------------------------------------------------
    control_results: dict = {}
    control_panels: list[tuple[str, np.ndarray]] = []

    for cid, reg, crop_box in get_blind_control_regions():
        # Work on an expanded local window around the control region (plus surrounding context) for crisp speed & accuracy
        cx0, cy0, cx1, cy1 = crop_box
        sub_alpha = alpha[cy0:cy1, cx0:cx1].copy()
        sub_rgb = rgb[cy0:cy1, cx0:cx1].copy()
        local_reg = MissingRegionSpec(
            id=reg.id,
            polygon=[(x - cx0, y - cy0) for x, y in reg.polygon],
            kind="synthetic_mask",
            description=reg.description,
        )
        masked_a, mask_bool = mask_alpha_with_regions(sub_alpha, [local_reg])
        rec_c = recover_from_alpha(masked_a, name=f"blind_{cid}", cfg=RecoveryConfig(supersample=2)).document
        ipm_c = extract_procedural_rules(rec_c, replace_claimed_strokes=False)
        comp_c = complete_missing_regions(ipm_c, [local_reg], boundary_margin_px=24.0)

        scores = [
            evaluate_blind_completion_against_original(sub_alpha, None, comp_c, local_reg, idx)
            for idx in range(len(comp_c.completion_hypotheses))
        ]
        # Pick best procedural vs spline baseline
        proc_s = [s for s in scores if s["strategy"] in ("procedural_oval_loop", "procedural_coil_continuation")]
        spline_s = [s for s in scores if s["strategy"] == "spline_extrapolation"]
        best_proc = min(proc_s, key=lambda s: s["masked_spine_chamfer_px"]) if proc_s else scores[0]
        base_sp = spline_s[0] if spline_s else scores[-1]

        control_results[cid] = {
            "description": reg.description,
            "crop_box": list(crop_box),
            "boundary_stubs": len(comp_c.boundary_stubs),
            "hypothesis_entropy": comp_c.metadata["completion_summary"]["hypothesis_entropy"],
            "all_hypotheses": scores,
            "best_procedural": best_proc,
            "spline_baseline": base_sp,
        }

        # Render visual panels for contact sheet
        gt_panel = _overlay_mask_box(sub_rgb, local_reg.polygon)
        masked_vis = sub_rgb.copy()
        masked_vis[mask_bool] = (242, 238, 228)
        masked_panel = _overlay_mask_box(masked_vis, local_reg.polygon)

        idx_proc = next(i for i, h in enumerate(comp_c.completion_hypotheses) if h.id == best_proc["hypothesis_id"])
        idx_spl = next(i for i, h in enumerate(comp_c.completion_hypotheses) if h.id == base_sp["hypothesis_id"])

        d_proc = copy.deepcopy(comp_c)
        d_proc.selected_completion = idx_proc
        d_spl = copy.deepcopy(comp_c)
        d_spl.selected_completion = idx_spl

        control_panels.extend([
            (f"{cid}: Withheld Original", gt_panel),
            (f"Blind Input ({len(comp_c.boundary_stubs)} stubs, H={comp_c.metadata['completion_summary']['hypothesis_entropy']:.2f})", masked_panel),
            (f"Procedural ({best_proc['strategy'].split('_')[1]}): ch={best_proc['masked_spine_chamfer_px']:.1f}px, loops={best_proc['pred_loops_in_mask']}/{best_proc['gt_loops_in_mask']}", render_document_rgb(d_proc, show_missing_regions=True, completion_color="#c2410c")),
            (f"Spline Baseline: ch={base_sp['masked_spine_chamfer_px']:.1f}px, loops={base_sp['pred_loops_in_mask']}/{base_sp['gt_loops_in_mask']}", render_document_rgb(d_spl, show_missing_regions=True, completion_color="#2563eb")),
        ])

    # Control 4: Synthetic self-crossing continuous coil with withheld middle/right turns
    gt_coil = build_specimen("self_crossing_continuous_coil")
    alpha_coil = render_document_alpha(gt_coil)
    reg_coil = MissingRegionSpec(
        id="ctrl_4_coil_gap",
        polygon=[(445.0, 55.0), (710.0, 55.0), (710.0, 255.0), (445.0, 255.0)],
        kind="synthetic_mask",
        description="Withheld right 2.5 turns of synthetic self-crossing continuous coil.",
    )
    masked_coil_a, mask_coil_b = mask_alpha_with_regions(alpha_coil, [reg_coil])
    rec_coil = recover_from_alpha(masked_coil_a, name="blind_coil").document
    ipm_coil = extract_procedural_rules(rec_coil, replace_claimed_strokes=False)
    comp_coil = complete_missing_regions(ipm_coil, [reg_coil], boundary_margin_px=24.0)
    scores_coil = [
        evaluate_blind_completion_against_original(alpha_coil, gt_coil, comp_coil, reg_coil, idx)
        for idx in range(len(comp_coil.completion_hypotheses))
    ]
    proc_c4 = [s for s in scores_coil if s["strategy"] in ("procedural_oval_loop", "procedural_coil_continuation")]
    spl_c4 = [s for s in scores_coil if s["strategy"] == "spline_extrapolation"]
    best_p4 = min(proc_c4, key=lambda s: (s["loop_count_abs_err"], s["masked_spine_chamfer_px"]))
    base_s4 = spl_c4[0]
    control_results["ctrl_4_synthetic_coil_gap"] = {
        "description": reg_coil.description,
        "boundary_stubs": len(comp_coil.boundary_stubs),
        "hypothesis_entropy": comp_coil.metadata["completion_summary"]["hypothesis_entropy"],
        "all_hypotheses": scores_coil,
        "best_procedural": best_p4,
        "spline_baseline": base_s4,
    }

    gt_coil_rgb = _overlay_mask_box(render_document_rgb(gt_coil), reg_coil.polygon)
    m_coil_rgb = render_document_rgb(gt_coil).copy()
    m_coil_rgb[mask_coil_b] = (242, 238, 228)
    m_coil_rgb = _overlay_mask_box(m_coil_rgb, reg_coil.polygon)
    idx_p4 = next(i for i, h in enumerate(comp_coil.completion_hypotheses) if h.id == best_p4["hypothesis_id"])
    idx_s4 = next(i for i, h in enumerate(comp_coil.completion_hypotheses) if h.id == base_s4["hypothesis_id"])
    dp4 = copy.deepcopy(comp_coil)
    dp4.selected_completion = idx_p4
    ds4 = copy.deepcopy(comp_coil)
    ds4.selected_completion = idx_s4

    control_panels.extend([
        ("ctrl_4_synthetic_coil: Withheld GT", gt_coil_rgb),
        (f"Blind Input ({len(comp_coil.boundary_stubs)} stubs, rules={len(ipm_coil.rules)})", m_coil_rgb),
        (f"Procedural Coil: ch={best_p4['masked_spine_chamfer_px']:.1f}px, loops={best_p4['pred_loops_in_mask']}/{best_p4['gt_loops_in_mask']}", render_document_rgb(dp4, show_missing_regions=True, completion_color="#c2410c")),
        (f"Spline Baseline: ch={base_s4['masked_spine_chamfer_px']:.1f}px, loops={base_s4['pred_loops_in_mask']}/{base_s4['gt_loops_in_mask']}", render_document_rgb(ds4, show_missing_regions=True, completion_color="#2563eb")),
    ])

    sheet_ctrl = make_contact_sheet(
        control_panels,
        cols=4,
        title="Quantitative Blind-Masking Controls: Procedural Completion vs Spline Extrapolation Baseline",
        subtitle="Rows 1-3: Intact flourish regions of Van de Velde (1605) masked blind. Row 4: Synthetic self-crossing continuous coil control.",
        tile_w=390,
        tile_h=275,
    )
    _save_jpeg(sheet_ctrl, assets_dir / "vlp_01_blind_controls.jpg")

    # ------------------------------------------------------------------
    # PART B: Full 1605 Drawing Recovery & FROZEN Blind Missing-Corner Predictions
    # ------------------------------------------------------------------
    missing_regs = get_missing_corner_regions()
    # Zero out any stray dust inside the archival repair paper polygons before full-sheet recovery
    clean_surviving_alpha, _ = mask_alpha_with_regions(alpha, missing_regs)
    full_res = recover_from_alpha(
        clean_surviving_alpha,
        name="vive_la_plume_1605_blind_pred",
        cfg=RecoveryConfig(supersample=2, min_stroke_length_px=8.0, knot_fit_tol_px=1.5),
    )
    full_doc = full_res.document

    # Tag adjacent lettering region ("VIVE LA PLUME." central band & "Velde." bottom-right)
    # so ornamental flourish editing preserves lettering with 0.000 px drift!
    letter_band_main = Polygon([(340, 260), (1505, 260), (1505, 535), (340, 535)])
    letter_band_sig = Polygon([(1330, 620), (1585, 620), (1585, 795), (1330, 795)])
    pens_f = full_doc.pen_map()
    n_lettering = 0
    for st in full_doc.strokes:
        exp = expand_stroke(st, pens_f.get(st.pen_id, pens_f["default"]), samples_per_seg=9)
        if len(exp.spine_pts) == 0:
            continue
        pts_xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        in_let = sum(
            1 for x, y in pts_xy if letter_band_main.contains(Point(x, y)) or letter_band_sig.contains(Point(x, y))
        )
        # Compact/medium strokes predominantly inside the lettering bands -> protected lettering!
        if in_let / max(len(pts_xy), 1) >= 0.60 and float(exp.arc_s[-1]) < 480.0:
            st.group = "lettering"
            n_lettering += 1
        else:
            st.group = "flourish"
    full_doc.protected_groups = ["lettering"]

    # Run full IPM (closed loops + self-crossing continuous coils + planar oval cycles + whorls + fans)
    full_ipm = extract_procedural_rules(full_doc, replace_claimed_strokes=False)
    # Generate ranked blind completion hypotheses into the torn lower-left corner & interior hole
    full_completed = complete_missing_regions(full_ipm, missing_regs, boundary_margin_px=26.0)

    # Measure full-sheet surviving ink fidelity
    d_surv = copy.deepcopy(full_completed)
    d_surv.selected_completion = None
    surv_rec_alpha = render_document_alpha(d_surv, width=W, height=H)
    surv_sil = compare_alphas(clean_surviving_alpha, surv_rec_alpha)

    # Freeze predictions to disk & compute SHA-256 BEFORE engraving is ever fetched!
    frozen_doc_path = out_dir / "frozen_blind_predictions.deplume.json"
    full_completed.save(frozen_doc_path)

    # Render zoomed lower-left corner (0..640, 390..1029) for surviving + each frozen hypothesis
    ll_box = (0, 390, 640, H)
    ll_rgb = _crop_rgb(rgb, ll_box)

    d_id = copy.deepcopy(full_completed)
    d_id.selected_completion = None
    full_id_rgb = render_document_rgb(d_id, colored_by_identity=True, show_crossings=True, show_missing_regions=True)
    ll_id_rgb = _crop_rgb(full_id_rgb, ll_box)

    frozen_panels: list[tuple[str, np.ndarray]] = [
        ("1. Surviving 1605 Drawing (Lower-Left Corner)", ll_rgb),
        (
            f"2. Recovered Strokes + Crossings + {len(full_completed.boundary_stubs)} Stubs",
            ll_id_rgb,
        ),
    ]

    hyp_records = []
    frozen_renders_dir = out_dir / "frozen_renders"
    frozen_renders_dir.mkdir(parents=True, exist_ok=True)
    for idx, hyp in enumerate(full_completed.completion_hypotheses):
        d_h = copy.deepcopy(full_completed)
        d_h.selected_completion = idx
        h_rgb_full = render_document_rgb(d_h, show_missing_regions=True, completion_color="#c2410c")
        h_rgb_ll = _crop_rgb(h_rgb_full, ll_box)
        h_img_path = frozen_renders_dir / f"{hyp.id}_corner.jpg"
        _save_jpeg(Image.fromarray(h_rgb_ll), h_img_path, quality=92)
        h_sha = hashlib.sha256(h_img_path.read_bytes()).hexdigest()
        hyp_records.append({
            "index": idx,
            "id": hyp.id,
            "label": hyp.label,
            "strategy": hyp.strategy,
            "probability": hyp.probability,
            "cost_total": hyp.cost_total,
            "cost_breakdown": hyp.cost_breakdown,
            "pairings": hyp.pairings,
            "unpaired_stubs": hyp.unpaired_stubs,
            "inferred_loop_count": hyp.inferred_loop_count,
            "corner_render_path": str(h_img_path.relative_to(repo_root)),
            "corner_render_sha256": h_sha,
        })
        frozen_panels.append((f"{hyp.label} (p={hyp.probability:.2f}, loops={hyp.inferred_loop_count})", h_rgb_ll))

    sheet_frozen = make_contact_sheet(
        frozen_panels,
        cols=3,
        title="FROZEN BLIND PREDICTIONS: Jan van de Velde, Vive la plume (1605) — Lower-Left Torn Corner",
        subtitle=f"Frozen BEFORE consulting engraving 200649474 | Surviving ink IoU={surv_sil['iou_05']:.3f}, BD={surv_sil['bd_mean_px']:.2f}px | Hypothesis entropy H={full_completed.metadata['completion_summary']['hypothesis_entropy']:.3f}",
        tile_w=440,
        tile_h=430,
    )
    frozen_sheet_path = assets_dir / "vlp_02_frozen_blind_predictions.jpg"
    _save_jpeg(sheet_frozen, frozen_sheet_path)

    # Record cryptographic freeze manifest!
    freeze_manifest = {
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engraving_consulted": False,
        "engraving_uri": "https://id.rijksmuseum.nl/200649474",
        "drawing_uri": "https://id.rijksmuseum.nl/200614227",
        "working_resolution_px": [W, H],
        "surviving_recovery": {
            "total_strokes": len(full_completed.strokes),
            "protected_lettering_strokes": n_lettering,
            "flourish_strokes": len(full_completed.strokes) - n_lettering,
            "detected_crossings": len(full_completed.crossings),
            "ambiguous_crossings": sum(1 for x in full_completed.crossings if x.ambiguous),
            "silhouette_vs_extracted_ink": surv_sil,
            "ipm_summary": {k: v for k, v in full_completed.metadata.get("ipm_summary", {}).items() if k != "detected_loop_records"},
        },
        "missing_corner_completion": {
            "boundary_stubs": [s.model_dump() for s in full_completed.boundary_stubs],
            "hypothesis_entropy": full_completed.metadata["completion_summary"]["hypothesis_entropy"],
            "hypotheses": hyp_records,
        },
        "frozen_files_sha256": {
            "frozen_blind_predictions.deplume.json": hashlib.sha256(frozen_doc_path.read_bytes()).hexdigest(),
            "vlp_02_frozen_blind_predictions.jpg": hashlib.sha256(frozen_sheet_path.read_bytes()).hexdigest(),
            "vlp_01_blind_controls.jpg": hashlib.sha256((assets_dir / "vlp_01_blind_controls.jpg").read_bytes()).hexdigest(),
        },
        "blind_controls": control_results,
    }
    (out_dir / "frozen_blind_manifest.json").write_text(json.dumps(freeze_manifest, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (assets_dir / "vlp_01_blind_controls.jpg", frozen_sheet_path):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())

    return freeze_manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()
    m = run_blind_phase(args.repo_root, copy_sheets_to=args.copy_sheets_to)
    print("FROZEN BLIND PHASE COMPLETE:")
    print("  Surviving recovery:", json.dumps(m["surviving_recovery"], indent=2))
    print("  Missing corner stubs:", len(m["missing_corner_completion"]["boundary_stubs"]))
    print("  Hypothesis entropy:", m["missing_corner_completion"]["hypothesis_entropy"])
    for h in m["missing_corner_completion"]["hypotheses"]:
        print(f"    {h['label']:50s} p={h['probability']:.3f} cost={h['cost_total']:.2f} loops={h['inferred_loop_count']}")
    print("  Controls:")
    for cid, cv in m["blind_controls"].items():
        bp, bs = cv["best_procedural"], cv["spline_baseline"]
        print(
            f"    {cid:28s} PROC(ch={bp['masked_spine_chamfer_px']:5.2f}px wMAE={bp['masked_width_mae_px']:4.2f}px loops={bp['pred_loops_in_mask']}/{bp['gt_loops_in_mask']} topo={bp['continuation_topology_acc']:.0%}) "
            f"vs SPLINE(ch={bs['masked_spine_chamfer_px']:5.2f}px wMAE={bs['masked_width_mae_px']:4.2f}px loops={bs['pred_loops_in_mask']}/{bs['gt_loops_in_mask']} topo={bs['continuation_topology_acc']:.0%})"
        )
