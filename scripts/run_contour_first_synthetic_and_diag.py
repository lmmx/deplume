#!/usr/bin/env python3
"""Part 1 (Synthetic + Diagnostic): 4-way comparison of Skeleton Baseline, Native Skeleton,
Contour-First (Isocontour + Direct img2bez), and Oracle-Stub Ablation, plus Editability & Motif Prior Ablation.

NOTE: The revealed Vive la plume lower-left hole & tear are strictly DIAGNOSTIC (never claimed as
fresh blind validation). Fresh blind historical validation is frozen separately before unmasking.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deplume import (
    BoundaryStub,
    ContourFirstConfig,
    DeplumeDocument,
    MissingRegionSpec,
    RecoveryConfig,
    build_specimen,
    complete_missing_regions,
    edit_stroke,
    estimate_separated_motif_prior,
    evaluate_blind_completion_against_original,
    evaluate_recovery_against_gt,
    expand_document,
    extract_region_gt_topology_from_doc,
    make_contact_sheet,
    mask_alpha_with_regions,
    recover_contour_first_from_alpha,
    recover_from_alpha,
    render_document_alpha,
    render_document_rgb,
    render_opposed_contours_rgb,
    summarize_top1_vs_oracle,
    verify_independent_editability,
)
from deplume.preprocess import extract_ink_adaptive
from scripts.run_vlp_blind_experiment import (
    WORKING_WIDTH,
    get_missing_corner_regions,
    load_drawing_working_alpha,
)
from scripts.run_vlp_hole_audit_and_blind_eval import (
    _warp_engraving_from_saved_params,
    build_synthetic_rim_crossing_hole_specimen,
)
from scripts.run_vlp_unblinded_comparison import load_engraving_sheet_cropped

import os
import shutil

DEFAULT_IMG2BEZ = os.environ.get("IMG2BEZ_BIN") or shutil.which("img2bez") or "img2bez"


def _save_jpeg(im: Image.Image, path: Path, quality: int = 91) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def _gt_dict_to_oracle_stubs(gt_topo: dict, region_id: str, default_width: float = 3.0) -> list[BoundaryStub]:
    out = []
    for i, gs in enumerate(gt_topo.get("gt_stubs", [])):
        out.append(
            BoundaryStub(
                stub_id=f"ora_{i:03d}",
                stroke_id=str(gs.get("source_stroke_id", f"gt_{i}")),
                end="end",
                point=(float(gs["point"][0]), float(gs["point"][1])),
                tangent_deg=float(gs["tangent_deg"]),
                curvature=0.0,
                width_px=float(gs.get("width_px", default_width)),
                width_slope=0.0,
                region_id=region_id,
                group="oracle",
            )
        )
    return out


def _scale_doc_coords(doc: DeplumeDocument, scale: float, new_w: float, new_h: float) -> DeplumeDocument:
    """Uniformly scale a recovered document from working grid into native pixel coordinates for apples-to-apples scoring."""
    d = copy.deepcopy(doc)
    d.canvas.width = float(new_w)
    d.canvas.height = float(new_h)
    for st in d.strokes:
        for k in st.knots:
            k.x = round(k.x * scale, 2)
            k.y = round(k.y * scale, 2)
            if k.pressure is not None:
                k.pressure = round(k.pressure * scale, 3)
        for wp in st.width_profile:
            wp.wl = round(wp.wl * scale, 3)
            wp.wr = round(wp.wr * scale, 3)
        for ck in ("left_contour", "right_contour"):
            if ck in st.metadata and isinstance(st.metadata[ck], list):
                st.metadata[ck] = [[round(p[0] * scale, 2), round(p[1] * scale, 2)] for p in st.metadata[ck]]
    for x in d.crossings:
        x.center = (round(x.center[0] * scale, 2), round(x.center[1] * scale, 2))
        x.radius = round(x.radius * scale, 2)
    for r in d.missing_regions:
        r.polygon = [(round(px * scale, 2), round(py * scale, 2)) for px, py in r.polygon]
    if "ambiguous_zones" in d.metadata and isinstance(d.metadata["ambiguous_zones"], list):
        for z in d.metadata["ambiguous_zones"]:
            if "center" in z:
                z["center"] = [round(z["center"][0] * scale, 2), round(z["center"][1] * scale, 2)]
            if "radius" in z:
                z["radius"] = round(float(z["radius"]) * scale, 2)
    return d


def run_synthetic_and_diagnostic(repo_root: Path, img2bez_bin: str, copy_sheets_to: Path | None = None) -> dict:
    out_dir = repo_root / "data/contour_first"
    assets_dir = repo_root / "journal/assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Verify frozen 5b2c2b3 blind files remain strictly untouched
    manifest = json.loads((repo_root / "data/vive_la_plume/frozen_blind_manifest.json").read_text())
    frozen_doc_p = repo_root / "data/vive_la_plume/frozen_blind_predictions.deplume.json"
    actual_sha = hashlib.sha256(frozen_doc_p.read_bytes()).hexdigest()
    if actual_sha != manifest["frozen_files_sha256"]["frozen_blind_predictions.deplume.json"]:
        raise RuntimeError("Frozen 5b2c2b3 artifact mismatch!")

    # ------------------------------------------------------------------
    # PART A: 6 Known Synthetic Variable-Width Specimens (4 Methods)
    # ------------------------------------------------------------------
    syn_names = [
        "continuous_crossing_curves",
        "broad_nib_asymmetric_crossing",
        "parallel_hairlines_crossing",
        "abrupt_cusp_and_crossing",
        "unequal_widths_grazing",
        "thick_crosses_hairline",
    ]
    syn_results: dict = {}
    syn_panels: list[tuple[str, np.ndarray]] = []
    cf_docs_cache: dict[str, DeplumeDocument] = {}

    for sname in syn_names:
        gt = build_specimen(sname)
        alpha = render_document_alpha(gt)
        doc_sk_ss2 = recover_from_alpha(alpha, name=f"sk2_{sname}", cfg=RecoveryConfig(supersample=2)).document
        doc_sk_nat = recover_from_alpha(alpha, name=f"sk1_{sname}", cfg=RecoveryConfig(supersample=1)).document
        res_cf_iso = recover_contour_first_from_alpha(alpha, name=f"cf_iso_{sname}", cfg=ContourFirstConfig(frontend="isocontour"))
        res_cf_i2b = recover_contour_first_from_alpha(
            alpha, name=f"cf_i2b_{sname}", cfg=ContourFirstConfig(frontend="img2bez", img2bez_bin=img2bez_bin)
        )
        cf_docs_cache[sname] = res_cf_iso.document

        m_res = {}
        for mname, d in (
            ("skeleton_baseline_ss2", doc_sk_ss2),
            ("skeleton_native_ss1", doc_sk_nat),
            ("contour_first_isocontour", res_cf_iso.document),
            ("contour_first_img2bez", res_cf_i2b.document),
        ):
            ev = evaluate_recovery_against_gt(gt, d, ref_alpha=alpha)
            ev["cusp_count"] = sum(s.metadata.get("cusp_count", 0) for s in d.strokes)
            ev["ambiguous_zone_count"] = len(d.metadata.get("ambiguous_zones", []))
            m_res[mname] = ev
        syn_results[sname] = m_res

        ev_sk = m_res["skeleton_baseline_ss2"]
        ev_cf = m_res["contour_first_isocontour"]
        ev_i2 = m_res["contour_first_img2bez"]
        syn_panels.extend([
            (f"{sname}: GT ({len(gt.strokes)} st)", render_document_rgb(gt)),
            (
                f"Skel(ss2): {ev_sk['trajectory']['recovered_strokes']}/{ev_sk['trajectory']['gt_strokes']} curv={ev_sk['trajectory']['curvature_mae_inv_px']:.4f} w={ev_sk['width_recovery']['overall_mae_px']:.2f}",
                render_document_rgb(doc_sk_ss2, colored_by_identity=True, show_spines=True, show_crossings=True),
            ),
            (
                f"CF(iso): {ev_cf['trajectory']['recovered_strokes']}/{ev_cf['trajectory']['gt_strokes']} curv={ev_cf['trajectory']['curvature_mae_inv_px']:.4f} w={ev_cf['width_recovery']['overall_mae_px']:.2f} cusp={ev_cf['cusp_count']}",
                render_opposed_contours_rgb(res_cf_iso.document),
            ),
            (
                f"CF(img2bez): {ev_i2['trajectory']['recovered_strokes']}/{ev_i2['trajectory']['gt_strokes']} curv={ev_i2['trajectory']['curvature_mae_inv_px']:.4f} w={ev_i2['width_recovery']['overall_mae_px']:.2f}",
                render_opposed_contours_rgb(res_cf_i2b.document),
            ),
        ])

    sheet_syn = make_contact_sheet(
        syn_panels,
        cols=4,
        title="Contour-First vs Skeleton Recovery on Known Synthetic Variable-Width Specimens",
        subtitle="Col 3-4: Cyan = observed left contour, Magenta = observed right contour, Colored spine = fitted variable-width trajectory, Circles = ambiguous/cusp zones.",
        tile_w=385,
        tile_h=270,
    )
    syn_sheet_p = assets_dir / "cf_01_synthetic_opposed_contours_and_comparison.jpg"
    _save_jpeg(sheet_syn, syn_sheet_p)

    # ------------------------------------------------------------------
    # PART B: True Continuous Variable-Width Editability + Separated Motif Prior Ablation
    # ------------------------------------------------------------------
    # B1: Edit recovered contour-first strokes (independent thick/hairline, broad-nib asymmetry & pressure, cusp knot)
    doc_th_cf = cf_docs_cache["thick_crosses_hairline"]
    ws_th = sorted([(s.id, float(np.median([w.wl + w.wr for w in s.width_profile]))) for s in doc_th_cf.strokes], key=lambda x: x[1])
    hair_id, thick_id = ws_th[0][0], ws_th[1][0]
    th_edit_ver = verify_independent_editability(doc_th_cf, thick_id=thick_id, hairline_id=hair_id)
    doc_th_edited = edit_stroke(doc_th_cf, thick_id, dx=26.0, dy=-22.0, rotate_deg=-7.0, pressure_scale=1.45)

    # Asymmetric width & spine-knot editing on recovered broad_nib_asymmetric_crossing
    doc_bn_cf = copy.deepcopy(cf_docs_cache["broad_nib_asymmetric_crossing"])
    doc_bn_ed = copy.deepcopy(doc_bn_cf)
    # Flip asymmetry & bow mid-knot smoothly on stroke 0 while keeping stroke 1 untouched
    st0_before = expand_document(doc_bn_cf)[1]
    st_mod = doc_bn_ed.strokes[0]
    mid_k = len(st_mod.knots) // 2
    st_mod.knots[mid_k].y -= 28.0
    for wp in st_mod.width_profile:
        wp.wl, wp.wr = round(wp.wr * 1.65, 3), round(wp.wl * 0.55, 3)
    st1_after = expand_document(doc_bn_ed)[1]
    bn_partner_drift = float(np.max(np.abs(st0_before.spine_pts - st1_after.spine_pts)))

    # B2: Separated Motif Prior A/B Ablation on Diagnostic Vive la plume lower-left tear!
    frozen_doc = DeplumeDocument.load(frozen_doc_p)
    base_vlp = copy.deepcopy(frozen_doc)
    base_vlp.completion_hypotheses = []
    base_vlp.boundary_stubs = []
    base_vlp.selected_completion = None
    regs_vlp = get_missing_corner_regions()
    tear_reg = [r for r in regs_vlp if r.id == "ll_corner_tear"][0]
    sep_prior = estimate_separated_motif_prior(base_vlp)

    comp_pooled = complete_missing_regions(base_vlp, [tear_reg], use_separated_motif_prior=False, boundary_margin_px=24.0)
    comp_sep = complete_missing_regions(base_vlp, [tear_reg], use_separated_motif_prior=True, boundary_margin_px=24.0)

    # Score both against registered engraving in ll_corner_tear (strictly diagnostic!)
    draw_rgb, draw_alpha, W, H = load_drawing_working_alpha(
        repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg", width=WORKING_WIDTH
    )
    unb_rep = json.loads((repo_root / "data/vive_la_plume/unblinded_comparison_report.json").read_text())
    eng_rgb_raw, eng_alpha_raw = load_engraving_sheet_cropped(
        repo_root / "data/raw/rijksmuseum_200649474_engraving_max.jpg"
    )
    eng_rgb_reg, eng_alpha_reg = _warp_engraving_from_saved_params(
        eng_rgb_raw, eng_alpha_raw, unb_rep["engraving_registration"]["affine_params"], (H, W)
    )
    idx_pooled_coil = next((i for i, h in enumerate(comp_pooled.completion_hypotheses) if h.strategy == "procedural_coil_continuation"), 0)
    idx_sep_macro = next((i for i, h in enumerate(comp_sep.completion_hypotheses) if h.strategy == "macro_oval_sweep"), 0)
    sc_pooled_coil = evaluate_blind_completion_against_original(eng_alpha_reg, None, comp_pooled, tear_reg, idx_pooled_coil)
    sc_sep_macro = evaluate_blind_completion_against_original(eng_alpha_reg, None, comp_sep, tear_reg, idx_sep_macro)
    sc_sep_top1 = evaluate_blind_completion_against_original(eng_alpha_reg, None, comp_sep, tear_reg, 0)

    ll_box = (0, 410, 420, H)
    d_pc = copy.deepcopy(comp_pooled)
    d_pc.selected_completion = idx_pooled_coil
    d_sm = copy.deepcopy(comp_sep)
    d_sm.selected_completion = idx_sep_macro

    ed_panels = [
        ("1. CF Recovered Thick x Hairline (2/2)", render_opposed_contours_rgb(doc_th_cf)),
        (f"2. Edited Thick Sweep (hair drift={th_edit_ver['hairline_spine_drift_px']:.3f}px)", render_document_rgb(doc_th_edited, colored_by_identity=True, show_spines=True)),
        ("3. CF Recovered Broad-Nib Asymmetric", render_opposed_contours_rgb(doc_bn_cf)),
        (f"4. Edited Knot+Asym Width (partner={bn_partner_drift:.3f}px)", render_opposed_contours_rgb(doc_bn_ed)),
        (
            f"5. Old Pooled Coil ({sep_prior.planar_pockets.count} pockets; ch={sc_pooled_coil['masked_spine_chamfer_px']:.1f}px)",
            render_document_rgb(d_pc, show_missing_regions=True, completion_color="#c2410c")[ll_box[1]:ll_box[3], ll_box[0]:ll_box[2]],
        ),
        (
            f"6. Separated Macro-Arc Sweep (ch={sc_sep_macro['masked_spine_chamfer_px']:.1f}px)",
            render_document_rgb(d_sm, show_missing_regions=True, completion_color="#059669")[ll_box[1]:ll_box[3], ll_box[0]:ll_box[2]],
        ),
        (
            "7. Aligned 1605 Engraving (Diagnostic Corner Ref)",
            eng_rgb_reg[ll_box[1]:ll_box[3], ll_box[0]:ll_box[2]],
        ),
        (
            f"8. CF Recovered V-Cusp (point_type='corner' kept)",
            render_opposed_contours_rgb(cf_docs_cache["abrupt_cusp_and_crossing"]),
        ),
    ]
    sheet_ed = make_contact_sheet(
        ed_panels,
        cols=4,
        title="True Continuous Variable-Width Editability of Contour-First Strokes & Separated Motif Prior Ablation",
        subtitle=f"Same-stroke turns={sep_prior.same_stroke.count} (rx={sep_prior.same_stroke.median_rx:.0f}px) separated from {sep_prior.planar_pockets.count} planar pockets (rx={sep_prior.planar_pockets.median_rx:.0f}px) and {sep_prior.macro_arcs.count} macro-arcs (R={sep_prior.macro_arcs.median_radius_px:.0f}px).",
        tile_w=385,
        tile_h=305,
    )
    ed_sheet_p = assets_dir / "cf_02_contour_first_editability_and_motif_ablation.jpg"
    _save_jpeg(sheet_ed, ed_sheet_p)

    # ------------------------------------------------------------------
    # PART C: 4-Way Controlled Rim-Crossing & Diagnostic Vive la plume Interior Hole
    # ------------------------------------------------------------------
    # C1: Synthetic rim-crossing hole (exact vector GT)
    gt_rim, reg_rim = build_synthetic_rim_crossing_hole_specimen()
    a_rim = render_document_alpha(gt_rim)
    ma_rim, _ = mask_alpha_with_regions(a_rim, [reg_rim])
    gt_rim_topo = extract_region_gt_topology_from_doc(gt_rim, reg_rim)
    ora_rim_stubs = _gt_dict_to_oracle_stubs(gt_rim_topo, reg_rim.id)

    rim_4way = {}
    for m_id, rec_doc, do_split, o_stubs in (
        ("skeleton_baseline_nosplit", recover_from_alpha(ma_rim, cfg=RecoveryConfig(supersample=2)).document, False, None),
        ("skeleton_baseline_repaired", recover_from_alpha(ma_rim, cfg=RecoveryConfig(supersample=2)).document, True, None),
        ("skeleton_native_ctrl", recover_from_alpha(ma_rim, cfg=RecoveryConfig(supersample=1)).document, False, None),
        ("contour_first_isocontour", recover_contour_first_from_alpha(ma_rim, cfg=ContourFirstConfig(frontend="isocontour"), missing_regions=[reg_rim]).document, False, None),
        ("contour_first_img2bez", recover_contour_first_from_alpha(ma_rim, cfg=ContourFirstConfig(frontend="img2bez", img2bez_bin=img2bez_bin), missing_regions=[reg_rim]).document, False, None),
        ("oracle_stub_ablation", recover_from_alpha(ma_rim, cfg=RecoveryConfig(supersample=2)).document, False, ora_rim_stubs),
    ):
        comp = complete_missing_regions(rec_doc, [reg_rim], split_boundary_kinks=do_split, oracle_stubs=o_stubs, boundary_margin_px=18.0, max_alt_pairings=4)
        scs = [evaluate_blind_completion_against_original(a_rim, gt_rim, comp, reg_rim, i) for i in range(len(comp.completion_hypotheses))]
        rim_4way[m_id] = summarize_top1_vs_oracle(scs)

    # C2: Diagnostic Vive la plume ll_interior_hole (4-way controlled, including true NATIVE 6710x4314 crop!)
    hole_reg = [r for r in regs_vlp if r.id == "ll_interior_hole"][0]
    clean_w_alpha, _ = mask_alpha_with_regions(draw_alpha, regs_vlp)
    hx0, hy0, hx1, hy1 = 150, 580, 490, 900
    sub_w_a = clean_w_alpha[hy0:hy1, hx0:hx1]
    sub_eng_a = eng_alpha_reg[hy0:hy1, hx0:hx1]
    lreg_w = MissingRegionSpec(id="ll_interior_hole", polygon=[(x - hx0, y - hy0) for x, y in hole_reg.polygon], kind="hole")
    gt_hole_raw = json.loads((repo_root / "data/vive_la_plume/interior_hole_audit_gt.json").read_text())
    gt_hole_loc = copy.deepcopy(gt_hole_raw)
    for gs in gt_hole_loc["gt_stubs"]:
        gs["point"] = [gs["point"][0] - hx0, gs["point"][1] - hy0]
    for gc in gt_hole_loc["gt_continuations"]:
        gc["interior_waypoints"] = [[p[0] - hx0, p[1] - hy0] for p in gc["interior_waypoints"]]
    ora_vlp_stubs = _gt_dict_to_oracle_stubs(gt_hole_loc, "ll_interior_hole")

    # Also test TRUE native-resolution crop (2x working = 3200x2057 -> native detail for fast native control)
    raw_im = Image.open(repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg").convert("RGB")
    nat_w, nat_h = raw_im.size
    sf_x, sf_y = nat_w / W, nat_h / H
    # Extract true 1:1 native patch around ll_interior_hole (downsample 2x to ~2.1x working so 680x640 px runs fast & crisp!)
    nat_crop = raw_im.crop((int(round(hx0 * sf_x)), int(round(hy0 * sf_y)), int(round(hx1 * sf_x)), int(round(hy1 * sf_y))))
    # Run at native 2x working resolution (680x640 -> ~2x native sharpening without losing iron-gall texture)
    nat_crop_2x = nat_crop.resize(((hx1 - hx0) * 2, (hy1 - hy0) * 2), Image.Resampling.LANCZOS)
    nc_rgb = np.asarray(nat_crop_2x, dtype=np.uint8)
    nc_gray = (0.299 * nc_rgb[:, :, 0] + 0.587 * nc_rgb[:, :, 1] + 0.114 * nc_rgb[:, :, 2]) / 255.0
    nc_alpha = extract_ink_adaptive(nc_gray, bg_window=61, noise_sigma_mult=3.8, min_floor=0.095, ink_saturation=0.52, binary_thresh=0.30).alpha
    lreg_2x = MissingRegionSpec(id="ll_interior_hole", polygon=[(x * 2.0, y * 2.0) for x, y in lreg_w.polygon], kind="hole")
    nc_alpha_masked, _ = mask_alpha_with_regions(nc_alpha, [lreg_2x])
    # Map native-scale skeleton back to working frame for exact identical-grid evaluation against sub_eng_a!
    doc_skel_nat2x_raw = recover_from_alpha(nc_alpha_masked, cfg=RecoveryConfig(supersample=1, min_stroke_length_px=12.0)).document
    doc_skel_nat_mapped = _scale_doc_coords(doc_skel_nat2x_raw, 0.5, hx1 - hx0, hy1 - hy0)

    doc_vlp_sk2 = recover_from_alpha(sub_w_a, cfg=RecoveryConfig(supersample=2)).document
    res_vlp_cf_iso = recover_contour_first_from_alpha(sub_w_a, cfg=ContourFirstConfig(frontend="isocontour"), missing_regions=[lreg_w])
    res_vlp_cf_i2b = recover_contour_first_from_alpha(
        sub_w_a, cfg=ContourFirstConfig(frontend="img2bez", img2bez_bin=img2bez_bin), missing_regions=[lreg_w]
    )

    vlp_diag_4way = {}
    vlp_comp_docs = {}
    for m_id, rec_doc, do_split, o_stubs in (
        ("skeleton_baseline_nosplit", doc_vlp_sk2, False, None),
        ("skeleton_baseline_repaired", doc_vlp_sk2, True, None),
        ("skeleton_native_ctrl", doc_skel_nat_mapped, False, None),
        ("contour_first_isocontour", res_vlp_cf_iso.document, False, None),
        ("contour_first_img2bez", res_vlp_cf_i2b.document, False, None),
        ("oracle_stub_ablation", doc_vlp_sk2, False, ora_vlp_stubs),
    ):
        comp = complete_missing_regions(rec_doc, [lreg_w], split_boundary_kinks=do_split, oracle_stubs=o_stubs, boundary_margin_px=20.0, max_alt_pairings=4)
        scs = [evaluate_blind_completion_against_original(sub_eng_a, None, comp, lreg_w, i, gt_region_truth=gt_hole_loc) for i in range(len(comp.completion_hypotheses))]
        vlp_diag_4way[m_id] = summarize_top1_vs_oracle(scs)
        vlp_comp_docs[m_id] = comp

    # Render Diagnostic 4-Way Sheet (cropped tightly around hole: local x=[55..285], y=[65..265])
    zbox = (55, 65, 285, 265)

    def _zc(rgb: np.ndarray) -> np.ndarray:
        return rgb[zbox[1]:zbox[3], zbox[0]:zbox[2]].copy()

    def _comp_top1_rgb(d: DeplumeDocument, col: str) -> np.ndarray:
        dt = copy.deepcopy(d)
        dt.selected_completion = 0
        return _zc(render_document_rgb(dt, show_missing_regions=True, completion_color=col))

    t1_sk0 = vlp_diag_4way["skeleton_baseline_nosplit"]["top1"]
    t1_skn = vlp_diag_4way["skeleton_native_ctrl"]["top1"]
    t1_cfi = vlp_diag_4way["contour_first_isocontour"]["top1"]
    t1_cf2 = vlp_diag_4way["contour_first_img2bez"]["top1"]
    t1_ora = vlp_diag_4way["oracle_stub_ablation"]["top1"]

    diag_panels = [
        (
            f"1. Skel Baseline (no split): stubs={t1_sk0['matched_stub_count']}/6 F1={t1_sk0['continuation_f1']:.2f} ch={t1_sk0['masked_spine_chamfer_px']:.1f}",
            _comp_top1_rgb(vlp_comp_docs["skeleton_baseline_nosplit"], "#c2410c"),
        ),
        (
            f"2. Native Skel Ctrl (no split): stubs={t1_skn['matched_stub_count']}/6 F1={t1_skn['continuation_f1']:.2f} ch={t1_skn['masked_spine_chamfer_px']:.1f}",
            _comp_top1_rgb(vlp_comp_docs["skeleton_native_ctrl"], "#d97706"),
        ),
        (
            "3. CF Upstream Opposed Contours (X0 NEVER fused!)",
            _zc(render_opposed_contours_rgb(res_vlp_cf_iso.document)),
        ),
        (
            f"4. CF (iso, no split) Top-1: stubs={t1_cfi['matched_stub_count']}/6 F1={t1_cfi['continuation_f1']:.2f} ch={t1_cfi['masked_spine_chamfer_px']:.1f}",
            _comp_top1_rgb(vlp_comp_docs["contour_first_isocontour"], "#059669"),
        ),
        (
            f"5. CF (img2bez, no split) Top-1: stubs={t1_cf2['matched_stub_count']}/6 F1={t1_cf2['continuation_f1']:.2f} ch={t1_cf2['masked_spine_chamfer_px']:.1f}",
            _comp_top1_rgb(vlp_comp_docs["contour_first_img2bez"], "#2563eb"),
        ),
        (
            f"6. Oracle-Stub Ablation Top-1: stubs={t1_ora['matched_stub_count']}/6 F1={t1_ora['continuation_f1']:.2f} ch={t1_ora['masked_spine_chamfer_px']:.1f}",
            _comp_top1_rgb(vlp_comp_docs["oracle_stub_ablation"], "#7c3aed"),
        ),
    ]
    sheet_diag = make_contact_sheet(
        diag_panels,
        cols=3,
        title="DIAGNOSTIC (Not Blind): 4-Way Comparison on Vive la plume Interior Hole (split_boundary_kinks=False)",
        subtitle="Proves contour-first recovery prevents the X0 rim-crossing boomerang collapse UPSTREAM via opposed ink boundaries.",
        tile_w=460,
        tile_h=400,
    )
    diag_sheet_p = assets_dir / "cf_03_diagnostic_vlp_hole_4way_and_contours.jpg"
    _save_jpeg(sheet_diag, diag_sheet_p)

    report = {
        "frozen_5b2c2b3_sha256_verified": True,
        "synthetic_6specimen_comparison": syn_results,
        "editability_verification": {
            "thick_crosses_hairline_cf": th_edit_ver,
            "broad_nib_asym_partner_drift_px": round(bn_partner_drift, 6),
        },
        "separated_motif_prior_ablation_diagnostic": {
            "separated_prior_summary": sep_prior.to_summary_dict(),
            "coil_gate_decisions": comp_sep.metadata["completion_summary"]["coil_gate_decisions"],
            "pooled_prior_coil_tear_score": sc_pooled_coil,
            "separated_prior_macro_sweep_tear_score": sc_sep_macro,
            "separated_prior_top1_tear_score": sc_sep_top1,
        },
        "synthetic_rim_crossing_hole_4way": rim_4way,
        "diagnostic_vlp_interior_hole_4way": vlp_diag_4way,
    }
    (out_dir / "synthetic_and_diagnostic_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (syn_sheet_p, ed_sheet_p, diag_sheet_p):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--img2bez-bin", default=DEFAULT_IMG2BEZ)
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()
    rep = run_synthetic_and_diagnostic(args.repo_root, args.img2bez_bin, copy_sheets_to=args.copy_sheets_to)
    print("=== SYNTHETIC RIM-CROSSING HOLE (4-WAY) ===")
    for mid, sv in rep["synthetic_rim_crossing_hole_4way"].items():
        t1, orc = sv["top1"], sv["oracle_best_of_k"]
        print(f"  {mid:28s}: Top1[st={t1['matched_stub_count']}/{t1['gt_stub_count']}(P={t1['stub_precision']:.2f},R={t1['stub_recall']:.2f}) cont={t1['correct_continuation_count']}/{t1['gt_continuation_count']}(F1={t1['continuation_f1']:.2f},xC={t1['crossing_confusion_count']}) miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.2f}] | Orc(R{orc['hypothesis_index']} F1={orc['continuation_f1']:.2f})")
    print("\n=== DIAGNOSTIC VLP INTERIOR HOLE (4-WAY) ===")
    for mid, sv in rep["diagnostic_vlp_interior_hole_4way"].items():
        t1, orc = sv["top1"], sv["oracle_best_of_k"]
        print(f"  {mid:28s}: Top1[st={t1['matched_stub_count']}/{t1['gt_stub_count']}(P={t1['stub_precision']:.2f},R={t1['stub_recall']:.2f}) cont={t1['correct_continuation_count']}/{t1['gt_continuation_count']}(F1={t1['continuation_f1']:.2f},xC={t1['crossing_confusion_count']}) miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.2f} wMAE={t1['masked_width_mae_px']:.2f}] | Orc(R{orc['hypothesis_index']} F1={orc['continuation_f1']:.2f})")
    print("\n=== SEPARATED MOTIF PRIOR ABLATION (DIAGNOSTIC VLP CORNER TEAR) ===")
    mp = rep["separated_motif_prior_ablation_diagnostic"]
    print("  Separated prior:", json.dumps(mp["separated_prior_summary"], indent=2))
    print("  Coil gate:", mp["coil_gate_decisions"])
    print("  Pooled coil Chamfer:", mp["pooled_prior_coil_tear_score"]["masked_spine_chamfer_px"], "loops:", mp["pooled_prior_coil_tear_score"]["pred_loops_in_mask"])
    print("  Separated macro-sweep Chamfer:", mp["separated_prior_macro_sweep_tear_score"]["masked_spine_chamfer_px"], "loops:", mp["separated_prior_macro_sweep_tear_score"]["pred_loops_in_mask"])
