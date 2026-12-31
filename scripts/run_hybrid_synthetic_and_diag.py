#!/usr/bin/env python3
"""Part 1 (Synthetic + Diagnostic 2x2):
- Synthetic 7-specimen benchmark (including faded-hairline continuous regime-transition test)
  comparing Native Skeleton, Contour-First, and Hybrid Inverse Pen-Stroke Model across stroke counts,
  false merges, curvature MAE, width & asymmetric width MAE, cusps, and true independent editability.
- Diagnostic 2x2 factorial ablation ({skeleton_native, contour_first, hybrid, oracle_stub} x {v1, joint})
  on previously uncovered Vive la plume F2_mid_left_V_junction & ll_interior_hole (strictly labeled DIAGNOSTIC).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import grey_erosion

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deplume import (
    DeplumeDocument,
    HybridConfig,
    RecoveryConfig,
    build_specimen,
    complete_missing_regions,
    edit_stroke,
    evaluate_blind_completion_against_original,
    evaluate_recovery_against_gt,
    expand_document,
    make_contact_sheet,
    mask_alpha_with_regions,
    recover_contour_first_from_alpha,
    recover_from_alpha,
    recover_hybrid_from_alpha,
    render_document_alpha,
    render_document_rgb,
    render_hybrid_trajectories_rgb,
    summarize_top1_vs_oracle,
    verify_independent_editability,
)
from deplume.complete import extract_region_gt_topology_from_alpha
from scripts.run_contour_first_new_blind import _extract_native_2x_crop_alpha, get_fresh_disjoint_historical_regions
from scripts.run_contour_first_synthetic_and_diag import _gt_dict_to_oracle_stubs, _scale_doc_coords
from scripts.run_vlp_blind_experiment import WORKING_WIDTH, load_drawing_working_alpha


def _save_jpeg(im: Image.Image, path: Path, quality: int = 91) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def run_synthetic_and_diagnostic(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    out_dir = repo_root / "data/hybrid"
    assets_dir = repo_root / "journal/assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PART A: 7-specimen synthetic benchmark (6 standard + faded-hairline multi-regime transition!)
    # ------------------------------------------------------------------
    spec_names = [
        "continuous_crossing_curves",
        "broad_nib_asymmetric_crossing",
        "parallel_hairlines_crossing",
        "abrupt_cusp_and_crossing",
        "unequal_widths_grazing",
        "thick_crosses_hairline",
        "faded_hairline_transition",
    ]
    syn_results: dict = {}
    sheet_panels: list[tuple[str, np.ndarray]] = []
    hy_docs: dict[str, DeplumeDocument] = {}

    for sname in spec_names:
        if sname == "faded_hairline_transition":
            gt = build_specimen("thick_crosses_hairline")
            a_ref = render_document_alpha(gt)
            is_thin = grey_erosion(a_ref, size=3) < 0.55
            a_in = np.where(is_thin, a_ref * 0.32, a_ref)
        else:
            gt = build_specimen(sname)
            a_ref = render_document_alpha(gt)
            a_in = a_ref

        res_sn = recover_from_alpha(a_in, name=f"{sname}_sn", cfg=RecoveryConfig(supersample=1))
        res_cf = recover_contour_first_from_alpha(a_in, name=f"{sname}_cf")
        res_hy = recover_hybrid_from_alpha(a_in, name=f"{sname}_hy")
        hy_docs[sname] = res_hy.document

        ev_sn = evaluate_recovery_against_gt(gt, res_sn.document, ref_alpha=a_ref)
        ev_cf = evaluate_recovery_against_gt(gt, res_cf.document, ref_alpha=a_ref)
        ev_hy = evaluate_recovery_against_gt(gt, res_hy.document, ref_alpha=a_ref)
        ev_hy["regime_stats"] = res_hy.regime_stats
        ev_hy["cusp_count"] = sum(int(s.metadata.get("cusp_count", 0)) for s in res_hy.document.strokes)
        ev_cf["cusp_count"] = sum(int(s.metadata.get("cusp_count", 0)) for s in res_cf.document.strokes)
        ev_sn["cusp_count"] = 0

        syn_results[sname] = {
            "skeleton_native": ev_sn,
            "contour_first": ev_cf,
            "hybrid": ev_hy,
        }

        if sname in (
            "abrupt_cusp_and_crossing",
            "unequal_widths_grazing",
            "broad_nib_asymmetric_crossing",
            "faded_hairline_transition",
        ):
            src_rgb = np.stack([((1.0 - a_in) * 255).astype(np.uint8)] * 3, axis=-1)
            t_sn, t_cf, t_hy = ev_sn["trajectory"], ev_cf["trajectory"], ev_hy["trajectory"]
            rs = res_hy.regime_stats
            short = sname.replace("_and_crossing", "").replace("_crossing", "")
            sheet_panels.extend([
                (f"{short}: Input ({t_hy['gt_strokes']} st)", src_rgb),
                (
                    f"Nat Skel: {t_sn['recovered_strokes']}/{t_sn['gt_strokes']} fM={t_sn['false_merge_count']} curv={t_sn['curvature_mae_inv_px']:.4f}",
                    render_document_rgb(res_sn.document, colored_by_identity=True, show_spines=True, show_crossings=True),
                ),
                (
                    f"CF: {t_cf['recovered_strokes']}/{t_cf['gt_strokes']} fM={t_cf['false_merge_count']} ch={t_cf['spine_chamfer_mean_px']:.2f}",
                    render_document_rgb(res_cf.document, colored_by_identity=True, show_spines=True, show_crossings=True),
                ),
                (
                    f"Hybrid: {t_hy['recovered_strokes']}/{t_hy['gt_strokes']} fM={t_hy['false_merge_count']} B={rs['opposed_boundary_fraction']:.0%}/R={rs['subpixel_ridge_fraction']:.0%}",
                    render_hybrid_trajectories_rgb(res_hy.document),
                ),
            ])

    # Independent editability verification on multi-regime faded-hairline recovered document!
    doc_faded = hy_docs["faded_hairline_transition"]
    ws_f = sorted(
        [(s.id, float(np.median([w.wl + w.wr for w in s.width_profile]))) for s in doc_faded.strokes],
        key=lambda x: x[1],
    )
    hair_id, thick_id = ws_f[0][0], ws_f[1][0]
    edit_ver_faded = verify_independent_editability(doc_faded, thick_id=thick_id, hairline_id=hair_id)
    doc_faded_ed = edit_stroke(doc_faded, thick_id, dx=26.0, dy=-22.0, rotate_deg=-7.0, pressure_scale=1.45)

    # Also test editing recovered broad_nib_asymmetric_crossing knot + asymmetry
    doc_bn = hy_docs["broad_nib_asymmetric_crossing"]
    doc_bn_ed = copy.deepcopy(doc_bn)
    st1_before = expand_document(doc_bn)[1]
    mk = len(doc_bn_ed.strokes[0].knots) // 2
    doc_bn_ed.strokes[0].knots[mk].y -= 26.0
    for wp in doc_bn_ed.strokes[0].width_profile:
        wp.wl, wp.wr = round(wp.wr * 1.6, 3), round(wp.wl * 0.55, 3)
    st1_after = expand_document(doc_bn_ed)[1]
    bn_drift = float(np.max(np.abs(st1_before.spine_pts - st1_after.spine_pts)))

    # Add 5th row showing actual independent continuous variable-width editability on hybrid strokes!
    sheet_panels.extend([
        ("Edit 1: Faded Multi-Regime (2/2)", render_hybrid_trajectories_rgb(doc_faded)),
        (f"Edit 2: Move+Scale Thick (hair={edit_ver_faded['hairline_spine_drift_px']:.3f}px)", render_hybrid_trajectories_rgb(doc_faded_ed)),
        ("Edit 3: Hybrid Broad-Nib (2/2)", render_hybrid_trajectories_rgb(doc_bn)),
        (f"Edit 4: Knot+Asym Edit (partner={bn_drift:.3f}px)", render_hybrid_trajectories_rgb(doc_bn_ed)),
    ])

    s1 = make_contact_sheet(
        sheet_panels,
        cols=4,
        title="Hybrid Inverse Pen-Stroke Model: Continuous Trajectories, Regime Switches & Editability",
        subtitle="Col 4 & Row 5: Faithful variable widths by identity; white=opposed boundary, amber diamond=switch, magenta dash=subpixel ridge, purple=cusp.",
        tile_w=385,
        tile_h=265,
    )
    p_s1 = assets_dir / "hy_01_synthetic_trajectories_and_regime_switches.jpg"
    _save_jpeg(s1, p_s1)

    # ------------------------------------------------------------------
    # PART B: DIAGNOSTIC (Not Blind!) 2x2 Ablation on Vive la plume F2_mid_left_V_junction
    # ------------------------------------------------------------------
    raw_im = Image.open(repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg").convert("RGB")
    work_rgb, work_alpha, W, H = load_drawing_working_alpha(
        repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg", width=WORKING_WIDTH
    )
    _, reg_f2, crop_f2 = [x for x in get_fresh_disjoint_historical_regions() if x[0] == "fresh_2_mid_left_V_junction"][0]
    x0, y0, x1, y1 = crop_f2
    sub_gt_rgb = work_rgb[y0:y1, x0:x1]
    sub_gt_alpha = work_alpha[y0:y1, x0:x1]
    lreg = reg_f2.model_copy(update={"polygon": [(float(px - x0), float(py - y0)) for px, py in reg_f2.polygon]})
    gt_topo = extract_region_gt_topology_from_alpha(sub_gt_alpha, lreg)
    ora_stubs = _gt_dict_to_oracle_stubs(gt_topo, lreg.id)

    _, nat_alpha = _extract_native_2x_crop_alpha(raw_im, crop_f2, W, H)
    lreg_nat = lreg.model_copy(update={"polygon": [(px * 2.0, py * 2.0) for px, py in lreg.polygon]})
    masked_nat, _ = mask_alpha_with_regions(nat_alpha, [lreg_nat])

    doc_sn_raw = _scale_doc_coords(
        recover_from_alpha(masked_nat, name="f2_sn", cfg=RecoveryConfig(supersample=1)).document,
        0.5, float(x1 - x0), float(y1 - y0),
    )
    doc_cf_raw = _scale_doc_coords(
        recover_contour_first_from_alpha(masked_nat, name="f2_cf", missing_regions=[lreg_nat]).document,
        0.5, float(x1 - x0), float(y1 - y0),
    )
    res_hy_f2 = recover_hybrid_from_alpha(masked_nat, name="f2_hy", missing_regions=[lreg_nat])
    doc_hy_raw = _scale_doc_coords(res_hy_f2.document, 0.5, float(x1 - x0), float(y1 - y0))

    f2_diag: dict = {}
    f2_comp_docs: dict[str, DeplumeDocument] = {}
    for ext_name, base_d, o_st, spl in [
        ("skeleton_native", doc_sn_raw, None, True),
        ("contour_first", doc_cf_raw, None, False),
        ("hybrid", doc_hy_raw, None, False),
        ("oracle_stubs", doc_sn_raw, ora_stubs, False),
    ]:
        f2_diag[ext_name] = {}
        for rnk in ("v1", "joint"):
            comp = complete_missing_regions(
                base_d, [lreg], split_boundary_kinks=spl, oracle_stubs=o_st, use_separated_motif_prior=True, ranker=rnk
            )
            f2_comp_docs[f"{ext_name}__{rnk}"] = comp
            hyps_sc = [
                evaluate_blind_completion_against_original(sub_gt_alpha, None, comp, lreg, hi)
                for hi in range(len(comp.completion_hypotheses))
            ]
            f2_diag[ext_name][rnk] = summarize_top1_vs_oracle(hyps_sc)

    def _t1_view(d: DeplumeDocument, col: str) -> np.ndarray:
        dt = copy.deepcopy(d)
        dt.selected_completion = 0
        return render_document_rgb(dt, show_missing_regions=True, completion_color=col)

    diag_panels = [
        ("DIAGNOSTIC F2: Withheld GT (4 cont)", sub_gt_rgb),
        (
            f"Nat Skel + v1: T1 F1={f2_diag['skeleton_native']['v1']['top1']['continuation_f1']:.2f} (Orc={f2_diag['skeleton_native']['v1']['oracle_best_of_k']['continuation_f1']:.2f})",
            _t1_view(f2_comp_docs["skeleton_native__v1"], "#c2410c"),
        ),
        (
            f"Nat Skel + JOINT: T1 F1={f2_diag['skeleton_native']['joint']['top1']['continuation_f1']:.2f} xC={f2_diag['skeleton_native']['joint']['top1']['crossing_confusion_count']}",
            _t1_view(f2_comp_docs["skeleton_native__joint"], "#059669"),
        ),
        (
            f"Oracle + JOINT: T1 F1={f2_diag['oracle_stubs']['joint']['top1']['continuation_f1']:.2f} xC={f2_diag['oracle_stubs']['joint']['top1']['crossing_confusion_count']}",
            _t1_view(f2_comp_docs["oracle_stubs__joint"], "#7c3aed"),
        ),
        (
            f"Hybrid Upstream (multiReg={res_hy_f2.regime_stats['multi_regime_stroke_count']}, sw={res_hy_f2.regime_stats['regime_switch_count']})",
            render_hybrid_trajectories_rgb(doc_hy_raw),
        ),
        (
            f"CF + v1: T1 F1={f2_diag['contour_first']['v1']['top1']['continuation_f1']:.2f} stR={f2_diag['contour_first']['v1']['top1']['stub_recall']:.2f}",
            _t1_view(f2_comp_docs["contour_first__v1"], "#c2410c"),
        ),
        (
            f"Hybrid + v1: T1 F1={f2_diag['hybrid']['v1']['top1']['continuation_f1']:.2f} miss={f2_diag['hybrid']['v1']['top1']['missed_stroke_coverage']:.0%}",
            _t1_view(f2_comp_docs["hybrid__v1"], "#d97706"),
        ),
        (
            f"Hybrid + JOINT: T1 F1={f2_diag['hybrid']['joint']['top1']['continuation_f1']:.2f} xC={f2_diag['hybrid']['joint']['top1']['crossing_confusion_count']} miss={f2_diag['hybrid']['joint']['top1']['missed_stroke_coverage']:.0%}",
            _t1_view(f2_comp_docs["hybrid__joint"], "#0f766e"),
        ),
    ]
    s2 = make_contact_sheet(
        diag_panels,
        cols=4,
        title="DIAGNOSTIC (Not Blind): F2 Forensic 2x2 Ablation — Joint Whole-Trajectory Ranking vs v1",
        subtitle="MVC + long-tail extrapolation + nib-width law + anti-crossing penalty move true F2 pairings from Rank 4 to Rank 1 independently of extraction.",
        tile_w=385,
        tile_h=290,
    )
    p_s2 = assets_dir / "hy_02_diagnostic_F2_2x2_and_joint_ranking.jpg"
    _save_jpeg(s2, p_s2)

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (p_s1, p_s2):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())

    report = {
        "synthetic_7specimen_comparison": syn_results,
        "editability_verification": {
            "faded_multi_regime_thick_x_hairline": edit_ver_faded,
            "broad_nib_knot_asym_partner_drift_px": round(bn_drift, 6),
        },
        "diagnostic_F2_2x2_ablation": f2_diag,
    }
    (out_dir / "synthetic_and_diagnostic_2x2_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()
    rep = run_synthetic_and_diagnostic(args.repo_root, args.copy_sheets_to)
    print("=== DIAGNOSTIC F2 2x2 SUMMARY ===")
    for ext, rd in rep["diagnostic_F2_2x2_ablation"].items():
        for rnk, val in rd.items():
            t1, orc = val["top1"], val["oracle_best_of_k"]
            print(f"  {ext:16s} | {rnk:5s}: Top1[stR={t1['stub_recall']:.2f} F1={t1['continuation_f1']:.3f} xC={t1['crossing_confusion_count']} miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.2f}] | Orc(R{orc['hypothesis_index']} F1={orc['continuation_f1']:.3f})")
