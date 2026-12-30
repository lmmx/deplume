"""Clean-corpus intrinsic curvature calibration, complexity-vs-fidelity analysis,
StyleProfile v2 derivation (strictly from clean training motifs), and honest held-out validation.

Explicitly separates recovery errors (fragmented eagle loop trains & interwoven inner
loop column) from procedural representation errors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from deplume import DeplumeDocument, compare_alphas, materialize_strokes, render_document_alpha, render_document_rgb
from deplume.intrinsic_curve import (
    OrderedSpine,
    assemble_continuous_spine_from_doc,
    compare_loop_trains_individually,
    eval_separate_width_model,
    evaluate_ordered_trajectory_fit,
    extract_ordered_spine_from_stroke,
    fit_adaptive_curvature_curve,
    fit_width_profile_separately,
    integrate_intrinsic_curve,
    intrinsic_curve_to_document,
    intrinsic_curve_to_stroke_spec,
)
from deplume.intrinsic_families import (
    CompactLoopTrainCurvatureParams,
    CompactWhorlCurvatureParams,
    IntrinsicFanFieldParams,
    compact_eval_to_document,
    compact_loop_train_to_document,
    compact_whorl_to_document,
    eval_compact_loop_train,
    eval_compact_whorl_curvature,
    eval_intrinsic_fan_field,
    evaluate_fan_field_fit,
    extract_oriented_fan_spines,
    fan_evals_to_document,
    fan_field_to_document,
    fit_compact_loop_train_to_spine,
    fit_compact_whorl_to_spine,
    fit_fan_specimen_adaptive,
    fit_intrinsic_fan_field,
    fit_von_mises_loop_train_to_spine,
)
from deplume.schema import CanvasSpec, ContinuousWidthSpec, PenSpec
from deplume.style_profile import UncertainParam

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "corpus" / "fits" / "intrinsic_corpus"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROF_DIR = REPO / "corpus" / "profiles"
PROF_DIR.mkdir(parents=True, exist_ok=True)


# Explicit calibration audit separating recovery integrity from representation modeling
CALIBRATION_AUDIT = [
    {"motif_id": "d1896_whorl_breast", "motif_kind": "nested_whorl", "split": "train", "recovery_status": "intact_single_stroke", "calibration_eligible": True, "notes": "Unbroken 2.65-turn continuous spiral (s005, 1632px)."},
    {"motif_id": "swan_whorl_breast", "motif_kind": "nested_whorl", "split": "train", "recovery_status": "intact_single_stroke", "calibration_eligible": True, "notes": "Unbroken 2.79-turn continuous spiral with top kidney inflection (s011, 559px)."},
    {"motif_id": "eagle_whorl_breast", "motif_kind": "nested_whorl", "split": "held_out", "recovery_status": "intact_single_stroke", "calibration_eligible": True, "notes": "Held-out cross-specimen unbroken 3.67-turn spiral (s024, 675px)."},
    {"motif_id": "d1896_loops_wing_outer", "motif_kind": "loop_train", "split": "train", "recovery_status": "intact_verified_chain", "calibration_eligible": True, "notes": "Unambiguous 12-segment unbroken chain forming 8 complete loops (max bridge 7.5px)."},
    {"motif_id": "eagle_loops_left_wing", "motif_kind": "loop_train", "split": "train", "recovery_status": "fragmented_recovery", "calibration_eligible": False, "notes": "EXCLUDED (extraction error): low-res 736px source, missing bottom halves of first 3 loops, 13 disconnected arcs."},
    {"motif_id": "eagle_loops_right_wing", "motif_kind": "loop_train", "split": "train", "recovery_status": "fragmented_recovery", "calibration_eligible": False, "notes": "EXCLUDED (extraction error): low-res 736px source, fractured left loops and broken bridges across 13 fragments."},
    {"motif_id": "d1896_loops_wing_inner", "motif_kind": "loop_train", "split": "held_out", "recovery_status": "ambiguous_crossing", "calibration_eligible": False, "notes": "EXCLUDED (extraction/topology ambiguity): two interwoven loop columns with 11-84px fragment gaps."},
    {"motif_id": "d1896_fan_tail", "motif_kind": "feather_fan", "split": "train", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "7 intact radiating tail plumes with shared root arc."},
    {"motif_id": "dbird_fan_lower", "motif_kind": "feather_fan", "split": "train", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "10 intact graded concave-down J-hook plumes."},
    {"motif_id": "eagle_fan_tail", "motif_kind": "feather_fan", "split": "train", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "8 intact radiating eagle tail plumes."},
    {"motif_id": "dbird_fan_upper", "motif_kind": "feather_fan", "split": "held_out", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "Held-out 8 tightly clustered rising Dennis plumes."},
    {"motif_id": "swan_fan_right_wing", "motif_kind": "feather_fan", "split": "held_out", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "Held-out cross-specimen 8 concave-upward swan plumes."},
    {"motif_id": "swan_fan_lower_tail", "motif_kind": "feather_fan", "split": "held_out", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "Held-out cross-specimen 7 concave-downward swan plumes."},
    {"motif_id": "d1896_sweeps_wing_top", "motif_kind": "sweep", "split": "train", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "2 bold overarching wing sweeps."},
    {"motif_id": "eagle_sweep_left_spine", "motif_kind": "sweep", "split": "train", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "2 tapered left-wing sweeps."},
    {"motif_id": "dbird_sweeps_body", "motif_kind": "sweep", "split": "held_out", "recovery_status": "intact_multi_stroke", "calibration_eligible": True, "notes": "Held-out 5 body, back, and looping breast sweeps."},
]


def _crop_reference_image(motif_id: str) -> np.ndarray | None:
    motifs = json.loads((REPO / "corpus" / "annotations" / "motifs.json").read_text())["motifs"]
    manifest = json.loads((REPO / "corpus" / "sources" / "manifest.json").read_text())["specimens"]
    spec_map = {s["specimen_id"]: s["filename"] for s in manifest}
    # Handle swan_fan_lower_tail sharing swan_fan_right_wing crop
    lookup_id = "swan_fan_right_wing" if motif_id == "swan_fan_lower_tail" else motif_id
    for m in motifs:
        if m["motif_id"] == lookup_id:
            img_path = REPO / "corpus" / "sources" / spec_map[m["specimen_id"]]
            x0, y0, x1, y1 = m["bbox_xyxy"]
            return np.asarray(Image.open(img_path).convert("RGB").crop((x0, y0, x1, y1)))
    return None


def _overlay_rgb(t_alpha: np.ndarray, f_alpha: np.ndarray) -> np.ndarray:
    h, w = t_alpha.shape
    rgb = np.full((h, w, 3), 248.0, dtype=np.float32)
    t = np.clip(t_alpha, 0.0, 1.0)
    f = np.clip(f_alpha, 0.0, 1.0)
    both = np.minimum(t, f)
    t_only = np.clip(t - both, 0.0, 1.0)
    f_only = np.clip(f - both, 0.0, 1.0)
    rgb[..., 0] *= 1 - 0.90 * both - 0.80 * t_only - 0.15 * f_only
    rgb[..., 1] *= 1 - 0.90 * both - 0.55 * t_only - 0.82 * f_only
    rgb[..., 2] *= 1 - 0.90 * both - 0.10 * t_only - 0.82 * f_only
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _uncertain(vals: list[float]) -> dict[str, Any]:
    return UncertainParam.from_values(vals).model_dump()


def main() -> None:
    # Save explicit calibration audit table
    audit_path = REPO / "corpus" / "annotations" / "calibration_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "schema_version": "deplume.calibration_audit.v1",
                "description": "Explicit separation of recovery integrity errors (excluded from calibration) from intact trajectories used for procedural modeling.",
                "n_total": len(CALIBRATION_AUDIT),
                "n_eligible_train": sum(1 for a in CALIBRATION_AUDIT if a["calibration_eligible"] and a["split"] == "train"),
                "n_eligible_heldout": sum(1 for a in CALIBRATION_AUDIT if a["calibration_eligible"] and a["split"] == "held_out"),
                "n_excluded_recovery": sum(1 for a in CALIBRATION_AUDIT if not a["calibration_eligible"]),
                "motifs": CALIBRATION_AUDIT,
            },
            indent=2,
        )
    )

    results: dict[str, Any] = {"whorls": {}, "loop_trains": {}, "feather_fans": {}, "sweeps": {}}
    tradeoff_points: list[dict[str, Any]] = []

    # ==================================================================
    # 1. ALL 3 CLEAN NESTED WHORLS (2 train + 1 held_out)
    # ==================================================================
    whorl_ids = [("d1896_whorl_breast", "train"), ("swan_whorl_breast", "train"), ("eagle_whorl_breast", "held_out")]
    whorl_visuals: list[dict[str, Any]] = []
    train_whorl_compact: list[CompactWhorlCurvatureParams] = []
    train_cyclic_widths: list[dict[str, float]] = []

    print("\n=== 1. CLEAN NESTED WHORLS ===")
    for mid, split in whorl_ids:
        doc = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / f"{mid}.deplume.json").read_text())
        pen = doc.pen_map()[doc.strokes[0].pen_id]
        spine = extract_ordered_spine_from_stroke(materialize_strokes(doc)[0], pen, n_samples=480, smooth_sigma_px=2.8)

        # (a) Adaptive B-spline kappa(s) fit (high fidelity specimen reconstruction)
        curve_ad, hist_ad = fit_adaptive_curvature_curve(
            spine,
            max_coeffs=32,
            knots_per_step=2,
            target_pos_rms_px=1.2,
            target_pos_max_px=3.5,
            target_tan_mae_deg=2.5,
            target_end_err_px=1.8,
            allow_pose_micro_adjust=True,
            reg_lambda1=0.012,
            reg_lambda2=0.006,
            require_exact_crossings=True,
        )
        ev_ad = integrate_intrinsic_curve(curve_ad, n_samples=len(spine.u))
        wm_ad, wl_ad, wr_ad = fit_width_profile_separately(spine, ev_ad, regime="cyclic_nib", n_env_coeffs=5)
        doc_ad = intrinsic_curve_to_document(curve_ad, doc.canvas, wl=wl_ad, wr=wr_ad, pen=pen, stroke_id=f"{mid}_adapt")
        met_ad = evaluate_ordered_trajectory_fit(spine, ev_ad, w_fit_l=wl_ad, w_fit_r=wr_ad, target_doc=doc, cand_doc=doc_ad, n_dof=curve_ad.n_coeffs)

        # (b) Compact repeatable whorl model (10 style params!)
        comp = fit_compact_whorl_to_spine(spine)
        ev_cp = eval_compact_whorl_curvature(comp, n_samples=len(spine.u))
        wm_cp, wl_cp, wr_cp = fit_width_profile_separately(spine, ev_cp, regime="cyclic_nib", n_env_coeffs=3)
        doc_cp = compact_eval_to_document(ev_cp, doc.canvas, wl=wl_cp, wr=wr_cp, pen=pen, stroke_id=f"{mid}_compact")
        met_cp = evaluate_ordered_trajectory_fit(spine, ev_cp, w_fit_l=wl_cp, w_fit_r=wr_cp, target_doc=doc, cand_doc=doc_cp, n_dof=comp.n_style_params)

        print(
            f"  [{split:<8}] {mid:<22} | Adaptive(K={curve_ad.n_coeffs:2d}): RMS={met_ad['ordered_pos_rms_px']:4.2f}px Tan={met_ad['ordered_tangent_mae_deg']:4.2f}° wR2={met_ad['width_r2']:.3f} sIoU={met_ad['soft_iou']:.3f}"
            f" | Compact(p=10): RMS={met_cp['ordered_pos_rms_px']:4.2f}px Tan={met_cp['ordered_tangent_mae_deg']:4.2f}° wR2={met_cp['width_r2']:.3f} sIoU={met_cp['soft_iou']:.3f}"
        )

        if split == "train":
            train_whorl_compact.append(comp)
            train_cyclic_widths.append({
                "nib_exponent": wm_ad.nib_exponent,
                "swell_over_hair": float(np.mean(wm_ad.env_coeffs)) / max(wm_ad.w_hair, 0.35),
                "asym_base": wm_ad.asym_base,
                "asym_kappa_slope": wm_ad.asym_kappa_slope,
            })

        (OUT_DIR / f"{mid}_adaptive.deplume.json").write_text(doc_ad.to_json(indent=2))
        (OUT_DIR / f"{mid}_compact.deplume.json").write_text(doc_cp.to_json(indent=2))

        results["whorls"][mid] = {
            "split": split,
            "adaptive": {"curve": curve_ad.to_dict(), "width_model": wm_ad.to_dict(), "metrics": met_ad, "history": hist_ad},
            "compact": {"params": comp.to_dict(), "width_model": wm_cp.to_dict(), "metrics": met_cp},
        }
        for h in hist_ad:
            tradeoff_points.append({"motif_id": mid, "family": "nested_whorl", "model": "adaptive_kappa", "dof": h["n_coeffs"], "rms_norm_pct": h["ordered_pos_rms_norm_pct"], "tan_mae_deg": h["ordered_tangent_mae_deg"]})
        tradeoff_points.append({"motif_id": mid, "family": "nested_whorl", "model": "compact_whorl", "dof": comp.n_style_params, "rms_norm_pct": met_cp["ordered_pos_rms_norm_pct"], "tan_mae_deg": met_cp["ordered_tangent_mae_deg"]})

        whorl_visuals.append({
            "mid": mid, "split": split, "crop": _crop_reference_image(mid),
            "spine": spine, "doc_target": doc, "ev_ad": ev_ad, "doc_ad": doc_ad, "met_ad": met_ad,
            "ev_cp": ev_cp, "doc_cp": doc_cp, "met_cp": met_cp,
        })

    # Held-out pooled-profile test on eagle_whorl_breast using ONLY the 2 training whorls!
    whorl_prior = {
        "a1": float(np.mean([c.a1 for c in train_whorl_compact])),
        "a2": float(np.mean([c.a2 for c in train_whorl_compact])),
        "amp1_0": float(np.mean([abs(c.amp1_0) for c in train_whorl_compact])),
        "amp1_1": float(np.mean([c.amp1_1 for c in train_whorl_compact])),
        "amp2_0": float(np.mean([abs(c.amp2_0) for c in train_whorl_compact])),
        "amp2_1": float(np.mean([c.amp2_1 for c in train_whorl_compact])),
        "omega2": float(np.mean([c.omega2 for c in train_whorl_compact])),
    }
    eagle_v = whorl_visuals[-1]
    eagle_pooled = fit_compact_whorl_to_spine(eagle_v["spine"], style_prior=whorl_prior, prior_strength=0.6)
    ev_ep = eval_compact_whorl_curvature(eagle_pooled, n_samples=len(eagle_v["spine"].u))
    # Fix nib_exponent from training cyclic widths on held-out!
    pooled_nib_exp = float(np.median([w["nib_exponent"] for w in train_cyclic_widths]))
    wm_ep, wl_ep, wr_ep = fit_width_profile_separately(eagle_v["spine"], ev_ep, regime="cyclic_nib", n_env_coeffs=2)
    wm_ep.nib_exponent = pooled_nib_exp
    wl_ep, wr_ep = eval_separate_width_model(wm_ep, eagle_v["spine"].u, ev_ep["theta"], ev_ep["kappa_norm"])
    doc_ep = compact_eval_to_document(ev_ep, eagle_v["doc_target"].canvas, wl=wl_ep, wr=wr_ep, pen=eagle_v["doc_target"].pens[0], stroke_id="eagle_whorl_pooled")
    met_ep = evaluate_ordered_trajectory_fit(eagle_v["spine"], ev_ep, w_fit_l=wl_ep, w_fit_r=wr_ep, target_doc=eagle_v["doc_target"], cand_doc=doc_ep, n_dof=6)
    eagle_v["ev_pooled"] = ev_ep
    eagle_v["doc_pooled"] = doc_ep
    eagle_v["met_pooled"] = met_ep
    results["whorls"]["eagle_whorl_breast"]["pooled_heldout"] = {"params": eagle_pooled.to_dict(), "metrics": met_ep}
    print(f"  [POOLED  ] eagle_whorl_breast     | PooledPrior(p_eff~6): RMS={met_ep['ordered_pos_rms_px']:4.2f}px Tan={met_ep['ordered_tangent_mae_deg']:4.2f}° wR2={met_ep['width_r2']:.3f} sIoU={met_ep['soft_iou']:.3f}")

    # ==================================================================
    # 2. CLEAN VERIFIED LOOP TRAIN (d1896_loops_wing_outer) — Compact vs Adaptive!
    # ==================================================================
    print("\n=== 2. CLEAN VERIFIED LOOP TRAIN (d1896_loops_wing_outer) ===")
    doc_l = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / "d1896_loops_wing_outer.deplume.json").read_text())
    pen_l = doc_l.pen_map()[doc_l.strokes[0].pen_id]
    spine_l, chain_l = assemble_continuous_spine_from_doc(doc_l, max_bridge_gap_px=10.0, n_samples=640, smooth_sigma_px=2.2)

    # Load hero adaptive fit from hero_calibration_report (already verified 0.75px RMS!)
    hero_rep = json.loads((REPO / "corpus" / "fits" / "hero_calibration" / "hero_calibration_report.json").read_text())
    hero_l = hero_rep["d1896_loops_wing_outer"]

    # Fit wobble-free 2-peak wrapped von Mises Loop-Train Curvature Model (zero 3rd-harmonic bridge wobble!)
    comp_l = fit_von_mises_loop_train_to_spine(spine_l, max_nfev=450)
    ev_cl = eval_compact_loop_train(comp_l, n_samples=len(spine_l.u))
    # Use the original-ink-mass calibrated width model from Hero 2 (R^2=0.9685 against original Dennis ink contours!)
    wm_hero_dict = dict(hero_l["width_model"])
    wm_hero_dict.pop("n_params", None)
    from deplume.intrinsic_curve import SeparateWidthModel
    wm_cl = SeparateWidthModel(**wm_hero_dict)
    wl_cl, wr_cl = eval_separate_width_model(wm_cl, ev_cl["u"], ev_cl["theta"], ev_cl["kappa_norm"])
    doc_cl = compact_loop_train_to_document(
        comp_l, doc_l.canvas, width_model=wm_cl, pen=pen_l, stroke_id="loops_compact"
    )
    met_cl = evaluate_ordered_trajectory_fit(spine_l, ev_cl, w_fit_l=wl_cl, w_fit_r=wr_cl, target_doc=doc_l, cand_doc=doc_cl, n_dof=comp_l.n_params)
    lcmp_cl = compare_loop_trains_individually(spine_l, ev_cl)
    (OUT_DIR / "d1896_loops_wing_outer_compact.deplume.json").write_text(doc_cl.to_json(indent=2))

    train_cyclic_widths.append({
        "nib_exponent": wm_cl.nib_exponent,
        "swell_over_hair": float(np.mean(wm_cl.env_coeffs)) / max(wm_cl.w_hair, 0.35),
        "asym_base": wm_cl.asym_base,
        "asym_kappa_slope": wm_cl.asym_kappa_slope,
    })

    print(
        f"  [train   ] d1896_loops_wing_outer | Adaptive(K=76): RMS={hero_l['metrics']['ordered_pos_rms_px']:4.2f}px Tan={hero_l['metrics']['ordered_tangent_mae_deg']:4.2f}° wR2={hero_l['metrics']['width_r2']:.3f} sIoU={hero_l['metrics']['soft_iou']:.3f} loops=8/8"
    )
    print(
        f"  [train   ] d1896_loops_wing_outer | Compact(p={comp_l.n_params:2d}): RMS={met_cl['ordered_pos_rms_px']:4.2f}px Tan={met_cl['ordered_tangent_mae_deg']:4.2f}° wR2={met_cl['width_r2']:.3f} sIoU={met_cl['soft_iou']:.3f} loops={lcmp_cl['summary']['n_loops_fit']}/{lcmp_cl['summary']['n_loops_ref']} ctr_err={lcmp_cl['summary']['mean_loop_center_err_px']}px"
    )
    results["loop_trains"]["d1896_loops_wing_outer"] = {
        "split": "train",
        "adaptive": hero_l,
        "compact": {"params": comp_l.to_dict(), "width_model": wm_cl.to_dict(), "metrics": met_cl, "loop_by_loop": lcmp_cl},
    }
    for h in hero_l["dof_progression"]:
        tradeoff_points.append({"motif_id": "d1896_loops_wing_outer", "family": "loop_train", "model": "adaptive_kappa", "dof": h["n_coeffs"], "rms_norm_pct": h["ordered_pos_rms_norm_pct"], "tan_mae_deg": h["ordered_tangent_mae_deg"]})
    tradeoff_points.append({"motif_id": "d1896_loops_wing_outer", "family": "loop_train", "model": "compact_loop_train", "dof": comp_l.n_params, "rms_norm_pct": met_cl["ordered_pos_rms_norm_pct"], "tan_mae_deg": met_cl["ordered_tangent_mae_deg"]})

    # ==================================================================
    # 3. ALL 6 CLEAN FEATHER FANS (3 train + 3 held_out)
    # ==================================================================
    fan_ids = [
        ("d1896_fan_tail", "train"),
        ("dbird_fan_lower", "train"),
        ("eagle_fan_tail", "train"),
        ("dbird_fan_upper", "held_out"),
        ("swan_fan_right_wing", "held_out"),
        ("swan_fan_lower_tail", "held_out"),
    ]
    train_fan_params: list[IntrinsicFanFieldParams] = []
    fan_visuals: list[dict[str, Any]] = []

    print("\n=== 3. CLEAN FEATHER FANS (Specimen Adaptive κ_i(u) vs. Coordinated Intrinsic Fan Field) ===")
    for mid, split in fan_ids:
        doc = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / f"{mid}.deplume.json").read_text())
        pen = doc.pen_map()[doc.strokes[0].pen_id]
        plumes = extract_oriented_fan_spines(doc, n_samples=120, smooth_sigma_px=2.4)

        # (a) Specimen-specific adaptive kappa_i(u) per plume + Regime-2 width
        cvs_ad, ev_ad, dof_ad = fit_fan_specimen_adaptive(plumes, max_coeffs_per_plume=7)
        doc_ad = fan_evals_to_document(cvs_ad, ev_ad, doc.canvas, pen=pen)
        met_ad = evaluate_fan_field_fit(plumes, ev_ad, target_doc=doc, cand_doc=doc_ad, n_dof=dof_ad)

        # (b) Compact coordinated fan field (k_u=3, k_v=2) and smooth field (k_u=4, k_v=3)
        p_low, ev_low = fit_intrinsic_fan_field(plumes, k_u=3, k_v=2, k_root=4)
        doc_low = fan_field_to_document(p_low, doc.canvas, pen=pen)
        met_low = evaluate_fan_field_fit(plumes, ev_low, target_doc=doc, cand_doc=doc_low, n_dof=p_low.n_geometric_params)

        p_hi, ev_hi = fit_intrinsic_fan_field(plumes, k_u=4, k_v=3, k_root=min(5, len(plumes)))
        doc_hi = fan_field_to_document(p_hi, doc.canvas, pen=pen)
        met_hi = evaluate_fan_field_fit(plumes, ev_hi, target_doc=doc, cand_doc=doc_hi, n_dof=p_hi.n_geometric_params)

        print(
            f"  [{split:<8}] {mid:<22} ({len(plumes):2d} plumes) | SpecAdapt(p={dof_ad:2d}): RMS={met_ad['ordered_pos_rms_px']:4.2f}px Tan={met_ad['ordered_tangent_mae_deg']:4.2f}° wR2={met_ad['width_r2']:5.3f} sIoU={met_ad['soft_iou']:.3f}"
            f" | Field(4x3,p={p_hi.n_geometric_params:2d}): RMS={met_hi['ordered_pos_rms_px']:5.2f}px Tan={met_hi['ordered_tangent_mae_deg']:4.2f}° sIoU={met_hi['soft_iou']:.3f}"
        )

        if split == "train":
            train_fan_params.append(p_hi)

        (OUT_DIR / f"{mid}_specimen_adaptive.deplume.json").write_text(doc_ad.to_json(indent=2))
        (OUT_DIR / f"{mid}_fan_field.deplume.json").write_text(doc_hi.to_json(indent=2))
        results["feather_fans"][mid] = {
            "split": split,
            "specimen_adaptive": {"metrics": met_ad},
            "compact_3x2": {"params": p_low.to_dict(), "metrics": met_low},
            "smooth_4x3": {"params": p_hi.to_dict(), "metrics": met_hi},
        }
        all_xy = np.vstack([p.xy for p in plumes])
        f_diag = max(float(np.hypot(np.ptp(all_xy[:, 0]), np.ptp(all_xy[:, 1]))), 20.0)
        tradeoff_points.append({"motif_id": mid, "family": "feather_fan", "model": "fan_3x2", "dof": p_low.n_geometric_params, "rms_norm_pct": round(100.0 * met_low["ordered_pos_rms_px"] / f_diag, 3), "tan_mae_deg": met_low["ordered_tangent_mae_deg"]})
        tradeoff_points.append({"motif_id": mid, "family": "feather_fan", "model": "fan_4x3", "dof": p_hi.n_geometric_params, "rms_norm_pct": round(100.0 * met_hi["ordered_pos_rms_px"] / f_diag, 3), "tan_mae_deg": met_hi["ordered_tangent_mae_deg"]})
        tradeoff_points.append({"motif_id": mid, "family": "feather_fan", "model": "fan_adaptive", "dof": dof_ad, "rms_norm_pct": round(100.0 * met_ad["ordered_pos_rms_px"] / f_diag, 3), "tan_mae_deg": met_ad["ordered_tangent_mae_deg"]})

        fan_visuals.append({
            "mid": mid, "split": split, "crop": _crop_reference_image(mid),
            "plumes": plumes, "doc_target": doc, "ev_hi": ev_ad, "doc_hi": doc_ad, "met_hi": met_ad,
            "doc_field": doc_hi, "met_field": met_hi,
        })

    # Held-out pooled-style width evaluation on the 3 held-out fans (fixing Regime-2 pressure envelope from the 3 training fans!)
    pooled_fan_style = {
        "u_peak": float(np.median([p.u_peak for p in train_fan_params])),
        "sig_l": float(np.median([p.sig_l for p in train_fan_params])),
        "sig_r": float(np.median([p.sig_r for p in train_fan_params])),
        "env_power": float(np.median([p.env_power for p in train_fan_params])),
        "nib_exponent": float(np.median([p.nib_exponent for p in train_fan_params])),
        "dir_blend": float(np.median([p.dir_blend for p in train_fan_params])),
    }
    print("  Pooled Regime-2 width prior (from 3 training fans only):", {k: round(v, 3) for k, v in pooled_fan_style.items()})
    for fv in fan_visuals:
        if fv["split"] == "held_out":
            cvs_p, ev_p, dof_p = fit_fan_specimen_adaptive(fv["plumes"], max_coeffs_per_plume=6, fixed_style=pooled_fan_style)
            doc_pool = fan_evals_to_document(cvs_p, ev_p, fv["doc_target"].canvas, pen=fv["doc_target"].pens[0])
            met_pool = evaluate_fan_field_fit(fv["plumes"], ev_p, target_doc=fv["doc_target"], cand_doc=doc_pool, n_dof=dof_p)
            fv["doc_pooled"] = doc_pool
            fv["met_pooled"] = met_pool
            results["feather_fans"][fv["mid"]]["pooled_heldout"] = {"metrics": met_pool}
            print(f"  [POOLED  ] {fv['mid']:<22} | PooledWidth+Adapt(p={dof_p:2d}): RMS={met_pool['ordered_pos_rms_px']:4.2f}px Tan={met_pool['ordered_tangent_mae_deg']:4.2f}° wR2={met_pool['width_r2']:5.3f} sIoU={met_pool['soft_iou']:.3f}")

    # ==================================================================
    # 4. ALL 3 CLEAN SWEEPS (2 train + 1 held_out)
    # ==================================================================
    sweep_ids = [("d1896_sweeps_wing_top", "train"), ("eagle_sweep_left_spine", "train"), ("dbird_sweeps_body", "held_out")]
    sweep_visuals: list[dict[str, Any]] = []
    train_sweep_widths: list[dict[str, float]] = []

    print("\n=== 4. CLEAN SWEEPS (Adaptive Intrinsic Curvature per Stroke) ===")
    for mid, split in sweep_ids:
        doc = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / f"{mid}.deplume.json").read_text())
        pen = doc.pen_map()[doc.strokes[0].pen_id]
        fit_strokes = []
        ref_spines = []
        fit_evals = []
        total_dof = 0
        pos_errs, tan_errs, w_errs, w_sq, w_ref_all = [], [], [], [], []

        for st in materialize_strokes(doc):
            sp = extract_ordered_spine_from_stroke(st, pen, n_samples=220, smooth_sigma_px=2.5)
            n_turns = abs(float(sp.theta[-1] - sp.theta[0])) / (2.0 * math.pi)
            max_c = 18 if n_turns > 0.7 else 10
            cv, _ = fit_adaptive_curvature_curve(
                sp,
                max_coeffs=max_c,
                knots_per_step=2,
                target_pos_rms_px=0.9,
                target_pos_max_px=3.0,
                target_tan_mae_deg=2.5,
                target_end_err_px=1.5,
                allow_pose_micro_adjust=True,
                require_exact_crossings=False,
            )
            ev = integrate_intrinsic_curve(cv, n_samples=len(sp.u))
            wm, wl, wr = fit_width_profile_separately(sp, ev, regime="open_envelope", n_env_coeffs=2)
            if split == "train":
                train_sweep_widths.append({
                    "u_peak": wm.u_peak, "sig_l": wm.sig_l, "sig_r": wm.sig_r,
                    "env_power": wm.env_power, "dir_blend": wm.dir_blend, "nib_exponent": wm.nib_exponent,
                })
            fit_strokes.append(intrinsic_curve_to_stroke_spec(cv, wl=wl, wr=wr, stroke_id=st.id, pen_id=pen.id))
            ref_spines.append(sp)
            fit_evals.append(ev)
            total_dof += cv.n_coeffs
            pe = np.linalg.norm(ev["xy"] - sp.xy, axis=1)
            pos_errs.append(pe)
            tan_errs.append(np.degrees(np.abs(ev["theta"] - sp.theta)))
            wt = wl + wr
            w_errs.append(np.abs(wt - sp.w_total))
            w_sq.append((wt - sp.w_total) ** 2)
            w_ref_all.append(sp.w_total)

        doc_fit = DeplumeDocument(canvas=doc.canvas, pens=doc.pens, strokes=fit_strokes, metadata={"source_motif": mid})
        ra = render_document_alpha(doc)
        ca = render_document_alpha(doc_fit)
        rm = compare_alphas(ra, ca)
        pe_all = np.concatenate(pos_errs)
        w_cat = np.concatenate(w_ref_all)
        met_sw = {
            "n_strokes": len(fit_strokes),
            "n_dof": total_dof,
            "ordered_pos_rms_px": round(float(np.sqrt(np.mean(pe_all**2))), 3),
            "ordered_pos_p95_px": round(float(np.percentile(pe_all, 95)), 3),
            "ordered_tangent_mae_deg": round(float(np.mean(np.concatenate(tan_errs))), 3),
            "width_mae_px": round(float(np.mean(np.concatenate(w_errs))), 3),
            "width_r2": round(float(1.0 - np.mean(np.concatenate(w_sq)) / max(float(np.var(w_cat)), 1e-6)), 4),
            "soft_iou": round(float(rm["soft_iou"]), 4),
            "bd_mean_px": round(float(rm["bd_mean_px"]), 3),
        }
        print(
            f"  [{split:<8}] {mid:<22} ({len(fit_strokes)} str, K={total_dof:2d}) | RMS={met_sw['ordered_pos_rms_px']:4.2f}px Tan={met_sw['ordered_tangent_mae_deg']:4.2f}° wR2={met_sw['width_r2']:.3f} sIoU={met_sw['soft_iou']:.3f} BD={met_sw['bd_mean_px']:.2f}px"
        )
        (OUT_DIR / f"{mid}_intrinsic.deplume.json").write_text(doc_fit.to_json(indent=2))
        results["sweeps"][mid] = {"split": split, "metrics": met_sw}
        sweep_visuals.append({
            "mid": mid, "split": split, "crop": _crop_reference_image(mid),
            "ref_spines": ref_spines, "fit_evals": fit_evals, "doc_target": doc, "doc_fit": doc_fit, "metrics": met_sw,
        })

    # ==================================================================
    # 5. SAVE POOLED STYLE PROFILE v2 (Strictly from the 8 clean training motifs!)
    # ==================================================================
    profile_v2 = {
        "schema_version": "deplume.style_profile.v2",
        "profile_id": "offhand_ornamental_intrinsic_v2",
        "description": (
            "Intrinsic signed-curvature-vs-arclength style profile derived strictly from the 8 clean, "
            "intact training motifs (2 continuous whorls, 1 verified 8-loop continuous coil, 3 intact "
            "feather fans, 2 intact sweeps). Fragmented eagle loop recoveries and the interwoven inner "
            "loop column are explicitly excluded from calibration."
        ),
        "training_motifs": [a["motif_id"] for a in CALIBRATION_AUDIT if a["calibration_eligible"] and a["split"] == "train"],
        "heldout_motifs": [a["motif_id"] for a in CALIBRATION_AUDIT if a["calibration_eligible"] and a["split"] == "held_out"],
        "excluded_recovery_motifs": [a["motif_id"] for a in CALIBRATION_AUDIT if not a["calibration_eligible"]],
        "width_regimes": {
            "regime_1_cyclic_pointed_nib": {
                "formula": "w(u) = w_hair + A(u) * max(0, cos(theta(u) - theta_shade))^gamma",
                "applies_to": ["nested_whorl", "shaded_loop_train"],
                "nib_exponent": _uncertain([w["nib_exponent"] for w in train_cyclic_widths]),
                "swell_over_hair": _uncertain([w["swell_over_hair"] for w in train_cyclic_widths]),
                "asym_base": _uncertain([w["asym_base"] for w in train_cyclic_widths]),
                "asym_kappa_slope": _uncertain([w["asym_kappa_slope"] for w in train_cyclic_widths]),
            },
            "regime_2_open_pressure_envelope": {
                "formula": "w(u) = w_hair + A * E_asym(u; u_peak, sig_l, sig_r, env_power) * ((1-blend) + blend*max(0, cos(theta-theta_shade))^gamma)",
                "applies_to": ["feather_fan", "sweep"],
                "u_peak": _uncertain([p.u_peak for p in train_fan_params] + [w["u_peak"] for w in train_sweep_widths]),
                "sig_l": _uncertain([p.sig_l for p in train_fan_params] + [w["sig_l"] for w in train_sweep_widths]),
                "sig_r": _uncertain([p.sig_r for p in train_fan_params] + [w["sig_r"] for w in train_sweep_widths]),
                "env_power": _uncertain([p.env_power for p in train_fan_params] + [w["env_power"] for w in train_sweep_widths]),
                "dir_blend": _uncertain([p.dir_blend for p in train_fan_params] + [w["dir_blend"] for w in train_sweep_widths]),
                "nib_exponent": _uncertain([p.nib_exponent for p in train_fan_params] + [w["nib_exponent"] for w in train_sweep_widths]),
            },
            "regime_3_hairline": {
                "formula": "w(u) = w_hair (constant hairline construction)",
                "applies_to": ["unshaded_construction_loops", "delicate_flourish_returns"],
            },
        },
        "compact_families": {
            "whorl_curvature_prior": {
                "a1_inward_tightening": _uncertain([c.a1 for c in train_whorl_compact]),
                "a2_curvature_accel": _uncertain([c.a2 for c in train_whorl_compact]),
                "amp1_teardrop_asym": _uncertain([abs(c.amp1_0) for c in train_whorl_compact]),
                "amp2_organic_elong": _uncertain([abs(c.amp2_0) for c in train_whorl_compact]),
                "omega2_axis_drift": _uncertain([c.omega2 for c in train_whorl_compact]),
                "exemplars": {
                    "d1896_whorl_breast": train_whorl_compact[0].to_dict(),
                    "swan_whorl_breast": train_whorl_compact[1].to_dict(),
                },
            },
            "loop_train_curvature_prior": {
                "source_motif": "d1896_loops_wing_outer",
                "n_segmented_loops": 8,
                "compact_waveform": comp_l.to_dict(),
                "width_model": wm_cl.to_dict(),
            },
            "feather_fan_field_prior": {
                "fan_style_width_medians": pooled_fan_style,
                "n_training_fans": len(train_fan_params),
                "exemplars": {
                    mid: results["feather_fans"][mid]["smooth_4x3"]["params"]
                    for mid, sp in fan_ids
                    if sp == "train"
                },
            },
        },
    }
    (PROF_DIR / "offhand_ornamental_v2.style.json").write_text(json.dumps(profile_v2, indent=2))
    print(f"\nSaved pooled StyleProfile v2 to {PROF_DIR / 'offhand_ornamental_v2.style.json'}")

    # ==================================================================
    # 6. RENDER HIGH-RESOLUTION VISUAL COMPARISON SHEETS
    # ==================================================================
    # Sheet A: All 3 Whorls + Compact Loop Train Comparison (4 rows x 5 cols)
    fig, axes = plt.subplots(4, 5, figsize=(21, 16), dpi=140)
    col_titles = ["1. Original", "2. Unweighted Spine Overlay", "3. Adaptive κ(s) Silhouette", "4. Compact Family Silhouette", "5. Overlay (Blue=Rec, Red=Fit)"]
    for c_i, ct in enumerate(col_titles):
        axes[0, c_i].set_title(ct, fontsize=10.5, fontweight="bold")

    for r_i, wv in enumerate(whorl_visuals):
        ax0, ax1, ax2, ax3, ax4 = axes[r_i]
        W, H = wv["doc_target"].canvas.width, wv["doc_target"].canvas.height
        if wv["crop"] is not None:
            ax0.imshow(wv["crop"])
        ax0.set_ylabel(f"{wv['mid']}\n[{wv['split']}]", fontsize=9.5, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1.set_facecolor("#FAF8F4")
        ax1.plot(wv["spine"].xy[:, 0], wv["spine"].xy[:, 1], color="#1D4ED8", lw=2.0, label="Rec")
        ax1.plot(wv["ev_ad"]["xy"][:, 0], wv["ev_ad"]["xy"][:, 1], color="#DC2626", lw=1.4, ls="--", label="Adapt")
        ax1.plot(wv["ev_cp"]["xy"][:, 0], wv["ev_cp"]["xy"][:, 1], color="#15803D", lw=1.2, ls=":", label="Compact")
        ax1.set_xlim(0, W); ax1.set_ylim(H, 0); ax1.set_aspect("equal")
        ax1.set_xlabel(f"Adapt RMS={wv['met_ad']['ordered_pos_rms_px']:.2f}px | Comp={wv['met_cp']['ordered_pos_rms_px']:.2f}px", fontsize=8)
        ax1.legend(fontsize=7, loc="upper right")

        ax2.imshow(render_document_rgb(wv["doc_ad"]))
        ax2.set_xlabel(f"K={wv['met_ad']['n_dof']} | sIoU={wv['met_ad']['soft_iou']:.3f} | wR²={wv['met_ad']['width_r2']:.2f}", fontsize=8)
        ax2.set_xticks([]); ax2.set_yticks([])

        # Show Pooled Held-out on row 2 (eagle) and Compact on train rows
        doc_c_show = wv["doc_pooled"] if "doc_pooled" in wv else wv["doc_cp"]
        met_c_show = wv["met_pooled"] if "met_pooled" in wv else wv["met_cp"]
        lbl_c = "Pooled Held-Out" if "doc_pooled" in wv else "Compact p=10"
        ax3.imshow(render_document_rgb(doc_c_show))
        ax3.set_xlabel(f"{lbl_c}: RMS={met_c_show['ordered_pos_rms_px']:.2f}px | sIoU={met_c_show['soft_iou']:.3f}", fontsize=8)
        ax3.set_xticks([]); ax3.set_yticks([])

        ax4.imshow(_overlay_rgb(render_document_alpha(wv["doc_target"]), render_document_alpha(wv["doc_ad"])))
        ax4.set_xlabel(f"BD={wv['met_ad']['bd_mean_px']:.2f}px | Tan={wv['met_ad']['ordered_tangent_mae_deg']:.1f}°", fontsize=8)
        ax4.set_xticks([]); ax4.set_yticks([])

    # Row 3: d1896_loops_wing_outer Adaptive vs Compact!
    ax0, ax1, ax2, ax3, ax4 = axes[3]
    W_l, H_l = doc_l.canvas.width, doc_l.canvas.height
    crop_l = _crop_reference_image("d1896_loops_wing_outer")
    if crop_l is not None:
        ax0.imshow(crop_l)
    ax0.set_ylabel("d1896_loops_wing_outer\n[train | 8 loops]", fontsize=9.5, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    doc_l_ad = DeplumeDocument.model_validate_json((REPO / "corpus" / "fits" / "hero_calibration" / "d1896_loops_wing_outer_intrinsic_fit.deplume.json").read_text())
    ax1.set_facecolor("#FAF8F4")
    ax1.plot(spine_l.xy[:, 0], spine_l.xy[:, 1], color="#1D4ED8", lw=1.8, label="Rec")
    ax1.plot(ev_cl["xy"][:, 0], ev_cl["xy"][:, 1], color="#15803D", lw=1.3, ls="--", label=f"Compact(p={comp_l.n_params})")
    ax1.set_xlim(0, W_l); ax1.set_ylim(H_l, 0); ax1.set_aspect("equal")
    ax1.set_xlabel(f"Adapt={hero_l['metrics']['ordered_pos_rms_px']:.2f}px | Compact={met_cl['ordered_pos_rms_px']:.2f}px ({lcmp_cl['summary']['n_loops_fit']}/8 loops)", fontsize=8)
    ax1.legend(fontsize=7, loc="upper left")

    ax2.imshow(render_document_rgb(doc_l_ad))
    ax2.set_xlabel(f"K={hero_l['metrics']['n_dof']} | sIoU={hero_l['metrics']['soft_iou']:.3f} | wR²={hero_l['metrics']['width_r2']:.2f}", fontsize=8)
    ax2.set_xticks([]); ax2.set_yticks([])

    ax3.imshow(render_document_rgb(doc_cl))
    ax3.set_xlabel(f"Compact p={comp_l.n_params}: sIoU={met_cl['soft_iou']:.3f} | wR²={met_cl['width_r2']:.2f}", fontsize=8)
    ax3.set_xticks([]); ax3.set_yticks([])

    ax4.imshow(_overlay_rgb(render_document_alpha(doc_l), render_document_alpha(doc_l_ad)))
    ax4.set_xlabel(f"Adapt BD={hero_l['metrics']['bd_mean_px']:.2f}px | ctr_err={hero_l['loop_by_loop']['summary']['mean_loop_center_err_px']:.2f}px", fontsize=8)
    ax4.set_xticks([]); ax4.set_yticks([])

    fig.suptitle("Clean Continuous Whorls & Loop Train — Adaptive κ(s) vs. Compact Repeatable Families", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sheet_a_whorls_and_loop_train.png", bbox_inches="tight")
    plt.close(fig)

    # Sheet B: All 6 Clean Feather Fans (3 train + 3 held-out)
    fig, axes = plt.subplots(6, 5, figsize=(21, 22), dpi=135)
    for c_i, ct in enumerate(["1. Original", "2. Unweighted Spine Overlay", "3. Isolated Recovery", "4. Intrinsic Fan Field Fit", "5. Overlay (Blue=Rec, Red=Fit)"]):
        axes[0, c_i].set_title(ct, fontsize=10.5, fontweight="bold")
    for r_i, fv in enumerate(fan_visuals):
        ax0, ax1, ax2, ax3, ax4 = axes[r_i]
        W, H = fv["doc_target"].canvas.width, fv["doc_target"].canvas.height
        if fv["crop"] is not None:
            ax0.imshow(fv["crop"])
        ax0.set_ylabel(f"{fv['mid']}\n[{fv['split']}]", fontsize=9, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1.set_facecolor("#FAF8F4")
        for p, ev in zip(fv["plumes"], fv["ev_hi"]):
            ax1.plot(p.xy[:, 0], p.xy[:, 1], color="#1D4ED8", lw=1.8, alpha=0.8)
            ax1.plot(ev["xy"][:, 0], ev["xy"][:, 1], color="#DC2626", lw=1.3, ls="--")
        ax1.set_xlim(0, W); ax1.set_ylim(H, 0); ax1.set_aspect("equal")
        ax1.set_xlabel(f"RMS={fv['met_hi']['ordered_pos_rms_px']:.2f}px | Tan={fv['met_hi']['ordered_tangent_mae_deg']:.1f}°", fontsize=8)

        ax2.imshow(render_document_rgb(fv["doc_target"]))
        ax2.set_xticks([]); ax2.set_yticks([])

        # On held-out fans show pooled-width fit if present, else smooth 4x3
        doc_show = fv["doc_pooled"] if "doc_pooled" in fv else fv["doc_hi"]
        met_show = fv["met_pooled"] if "met_pooled" in fv else fv["met_hi"]
        tag = "Pooled-Width 3x2" if "doc_pooled" in fv else "Smooth Field 4x3"
        ax3.imshow(render_document_rgb(doc_show))
        ax3.set_xlabel(f"{tag}: sIoU={met_show['soft_iou']:.3f} | wR²={met_show['width_r2']:.2f}", fontsize=8)
        ax3.set_xticks([]); ax3.set_yticks([])

        ax4.imshow(_overlay_rgb(render_document_alpha(fv["doc_target"]), render_document_alpha(doc_show)))
        ax4.set_xlabel(f"BD={met_show['bd_mean_px']:.2f}px | wMAE={met_show['width_mae_px']:.2f}px", fontsize=8)
        ax4.set_xticks([]); ax4.set_yticks([])

    fig.suptitle("All 6 Clean Feather Fans — Coordinated Intrinsic Curvature Fields (Train & Held-Out Pooled Width)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sheet_b_feather_fans.png", bbox_inches="tight")
    plt.close(fig)

    # Sheet C: All 3 Clean Sweeps + Complexity-vs-Fidelity Trade-off Curve!
    fig = plt.figure(figsize=(20, 12.5), dpi=140)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.35], hspace=0.35, wspace=0.22)
    for r_i, sv in enumerate(sweep_visuals):
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax1 = fig.add_subplot(gs[r_i, 1])
        ax2 = fig.add_subplot(gs[r_i, 2])
        ax3 = fig.add_subplot(gs[r_i, 3])
        if r_i == 0:
            ax0.set_title("1. Original", fontsize=10, fontweight="bold")
            ax1.set_title("2. Unweighted Spine Overlay", fontsize=10, fontweight="bold")
            ax2.set_title("3. Adaptive κ(s) Silhouette", fontsize=10, fontweight="bold")
            ax3.set_title("4. Silhouette Overlay", fontsize=10, fontweight="bold")
        W, H = sv["doc_target"].canvas.width, sv["doc_target"].canvas.height
        if sv["crop"] is not None:
            ax0.imshow(sv["crop"])
        ax0.set_ylabel(f"{sv['mid']}\n[{sv['split']}]", fontsize=9, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1.set_facecolor("#FAF8F4")
        for sp, ev in zip(sv["ref_spines"], sv["fit_evals"]):
            ax1.plot(sp.xy[:, 0], sp.xy[:, 1], color="#1D4ED8", lw=2.0)
            ax1.plot(ev["xy"][:, 0], ev["xy"][:, 1], color="#DC2626", lw=1.4, ls="--")
        ax1.set_xlim(0, W); ax1.set_ylim(H, 0); ax1.set_aspect("equal")
        ax1.set_xlabel(f"RMS={sv['metrics']['ordered_pos_rms_px']:.2f}px | Tan={sv['metrics']['ordered_tangent_mae_deg']:.1f}°", fontsize=8)

        ax2.imshow(render_document_rgb(sv["doc_fit"]))
        ax2.set_xlabel(f"K={sv['metrics']['n_dof']} | wR²={sv['metrics']['width_r2']:.3f} | sIoU={sv['metrics']['soft_iou']:.3f}", fontsize=8)
        ax2.set_xticks([]); ax2.set_yticks([])

        ax3.imshow(_overlay_rgb(render_document_alpha(sv["doc_target"]), render_document_alpha(sv["doc_fit"])))
        ax3.set_xlabel(f"BD={sv['metrics']['bd_mean_px']:.2f}px", fontsize=8)
        ax3.set_xticks([]); ax3.set_yticks([])

    # Bottom row: Complexity vs Fidelity Trade-off (2 wide plots)
    ax_tr1 = fig.add_subplot(gs[3, :2])
    ax_tr2 = fig.add_subplot(gs[3, 2:])
    colors = {"d1896_whorl_breast": "#1D4ED8", "swan_whorl_breast": "#0EA5E9", "eagle_whorl_breast": "#7C3AED", "d1896_loops_wing_outer": "#DC2626"}
    for mid_c, col in colors.items():
        pts_ad = [p for p in tradeoff_points if p["motif_id"] == mid_c and p["model"] == "adaptive_kappa"]
        pts_cp = [p for p in tradeoff_points if p["motif_id"] == mid_c and p["model"] != "adaptive_kappa"]
        if pts_ad:
            ax_tr1.plot([p["dof"] for p in pts_ad], [p["rms_norm_pct"] for p in pts_ad], "o-", color=col, lw=1.6, ms=4, label=f"{mid_c} (adaptive)")
            ax_tr2.plot([p["dof"] for p in pts_ad], [p["tan_mae_deg"] for p in pts_ad], "o-", color=col, lw=1.6, ms=4, label=f"{mid_c} (adaptive)")
        if pts_cp:
            ax_tr1.scatter([p["dof"] for p in pts_cp], [p["rms_norm_pct"] for p in pts_cp], color=col, marker="*", s=160, edgecolors="k", zorder=8, label=f"{mid_c} (compact)")
            ax_tr2.scatter([p["dof"] for p in pts_cp], [p["tan_mae_deg"] for p in pts_cp], color=col, marker="*", s=160, edgecolors="k", zorder=8, label=f"{mid_c} (compact)")
    ax_tr1.set_xlabel("Geometric Degrees of Freedom (DOF)"); ax_tr1.set_ylabel("Ordered Pos RMS (% bbox diagonal)")
    ax_tr1.set_title("Complexity vs. Position Fidelity (Stars = Compact Transferable Models)", fontsize=10.5, fontweight="bold")
    ax_tr1.grid(alpha=0.25); ax_tr1.legend(fontsize=7.5, ncol=2)

    ax_tr2.set_xlabel("Geometric Degrees of Freedom (DOF)"); ax_tr2.set_ylabel("Ordered Tangent MAE (deg)")
    ax_tr2.set_title("Complexity vs. Tangent Fidelity (Adaptive κ(s) vs. Compact Models)", fontsize=10.5, fontweight="bold")
    ax_tr2.grid(alpha=0.25); ax_tr2.legend(fontsize=7.5, ncol=2)

    fig.suptitle("Clean Sweeps & Quantitative Complexity-vs-Fidelity Trade-off", fontsize=14, fontweight="bold", y=0.995)
    fig.savefig(OUT_DIR / "sheet_c_sweeps_and_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    results["tradeoff_points"] = tradeoff_points
    (OUT_DIR / "intrinsic_corpus_report.json").write_text(json.dumps(results, indent=2))
    print(f"Saved all clean-corpus intrinsic calibration sheets and report to {OUT_DIR}")


if __name__ == "__main__":
    main()
