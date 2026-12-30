"""Hero gesture calibration: adaptive signed-curvature-vs-arclength fitting for
(1) Dennis 1896 breast whorl (d1896_whorl_breast) and
(2) Dennis 1896 outer-wing loop train (d1896_loops_wing_outer).

Verifies unweighted centreline, curvature profile, turning events/loops/joins,
and separately fitted variable-width silhouette BEFORE generalizing or pooling.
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

from deplume import (
    DeplumeDocument,
    materialize_strokes,
    measure_opposed_ink_widths_along_spine,
    render_document_alpha,
    render_document_rgb,
    verify_stroke_export_bounds,
)
from deplume.intrinsic_curve import (
    OrderedSpine,
    assemble_continuous_spine_from_doc,
    compare_loop_trains_individually,
    detect_inflections,
    detect_self_crossings,
    detect_turning_extrema,
    evaluate_ordered_trajectory_fit,
    extract_ordered_spine_from_stroke,
    fit_adaptive_curvature_curve,
    fit_width_profile_separately,
    integrate_intrinsic_curve,
    intrinsic_curve_to_document,
)

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "corpus" / "fits" / "hero_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _crop_reference_image(motif_id: str) -> np.ndarray | None:
    motifs = json.loads((REPO / "corpus" / "annotations" / "motifs.json").read_text())["motifs"]
    manifest = json.loads((REPO / "corpus" / "sources" / "manifest.json").read_text())["specimens"]
    spec_map = {s["specimen_id"]: s["filename"] for s in manifest}
    for m in motifs:
        if m["motif_id"] == motif_id:
            img_path = REPO / "corpus" / "sources" / spec_map[m["specimen_id"]]
            x0, y0, x1, y1 = m["bbox_xyxy"]
            return np.asarray(Image.open(img_path).convert("RGB").crop((x0, y0, x1, y1)))
    return None


def _crop_ink_alpha(crop_rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * crop_rgb[..., 0] + 0.587 * crop_rgb[..., 1] + 0.114 * crop_rgb[..., 2]
    bg = float(np.percentile(gray, 90))
    fg = float(np.percentile(gray, 3))
    return np.clip((bg - gray) / max(bg - fg, 1.0), 0.0, 1.0)


def _make_overlay_rgb(target_alpha: np.ndarray, fit_alpha: np.ndarray) -> np.ndarray:
    """Blue = recovery only, Red = fit only, Near-black = overlap."""
    h, w = target_alpha.shape
    rgb = np.full((h, w, 3), 248.0, dtype=np.float32)
    t = np.clip(target_alpha, 0.0, 1.0)
    f = np.clip(fit_alpha, 0.0, 1.0)
    # Overlap -> dark charcoal; target-only -> blue; fit-only -> crimson
    both = np.minimum(t, f)
    t_only = np.clip(t - both, 0.0, 1.0)
    f_only = np.clip(f - both, 0.0, 1.0)
    rgb[..., 0] = rgb[..., 0] * (1 - 0.90 * both - 0.80 * t_only - 0.15 * f_only)
    rgb[..., 1] = rgb[..., 1] * (1 - 0.90 * both - 0.55 * t_only - 0.82 * f_only)
    rgb[..., 2] = rgb[..., 2] * (1 - 0.90 * both - 0.10 * t_only - 0.82 * f_only)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _render_hero_figure(
    motif_id: str,
    title: str,
    crop_rgb: np.ndarray | None,
    ref: OrderedSpine,
    curve: Any,
    fit_eval: dict[str, np.ndarray],
    wl_fit: np.ndarray,
    wr_fit: np.ndarray,
    target_doc: DeplumeDocument,
    fit_doc: DeplumeDocument,
    metrics: dict[str, Any],
    history: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(18, 11.5), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.28, wspace=0.22)

    W = target_doc.canvas.width
    H = target_doc.canvas.height

    # Panel 1: Original reference crop
    ax1 = fig.add_subplot(gs[0, 0])
    if crop_rgb is not None:
        ax1.imshow(crop_rgb)
    ax1.set_title("1. Original Historical Reference", fontsize=11, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Unweighted centreline comparison (NO shading!)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FAF8F4")
    ax2.plot(ref.xy[:, 0], ref.xy[:, 1], color="#1D4ED8", lw=2.2, alpha=0.85, label="Recovered spine")
    ax2.plot(fit_eval["xy"][:, 0], fit_eval["xy"][:, 1], color="#DC2626", lw=1.6, ls="--", alpha=0.95, label=f"Fitted κ(s) spine (K={curve.n_coeffs})")
    # Mark adaptive knot positions on the fitted spine
    ku = np.asarray(curve.interior_knots, dtype=np.float64)
    if len(ku) > 0:
        kx = np.interp(ku, fit_eval["u"], fit_eval["xy"][:, 0])
        ky = np.interp(ku, fit_eval["u"], fit_eval["xy"][:, 1])
        ax2.scatter(kx, ky, color="#15803D", s=16, zorder=6, alpha=0.85, label=f"Adaptive knots ({len(ku)})")
    # Mark start/end & crossings
    ax2.scatter([ref.xy[0, 0]], [ref.xy[0, 1]], color="#111827", s=45, marker="o", zorder=7, label="Start (u=0)")
    ax2.scatter([ref.xy[-1, 0]], [ref.xy[-1, 1]], color="#7C3AED", s=50, marker="s", zorder=7, label="End (u=1)")
    cr_fit = detect_self_crossings(fit_eval["xy"], fit_eval["u"])
    if cr_fit:
        ax2.scatter([c["x"] for c in cr_fit], [c["y"] for c in cr_fit], color="#D97706", s=36, marker="x", lw=1.5, zorder=8, label=f"Crossings ({len(cr_fit)})")
    ax2.set_xlim(0, W)
    ax2.set_ylim(H, 0)
    ax2.set_aspect("equal")
    ax2.set_title(
        f"2. Unweighted Centreline Overlay\nRMS={metrics['ordered_pos_rms_px']:.2f}px, Max={metrics['ordered_pos_max_px']:.2f}px, Tan={metrics['ordered_tangent_mae_deg']:.2f}°",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(fontsize=7.5, loc="best", framealpha=0.9)

    # Panel 3: Signed curvature vs arclength
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axhline(0.0, color="#9CA3AF", lw=0.8, ls=":")
    ax3.plot(ref.u, ref.kappa_norm, color="#1D4ED8", lw=1.6, alpha=0.8, label="Recovered L·κ(u)")
    ax3.plot(fit_eval["u"], fit_eval["kappa_norm"], color="#DC2626", lw=1.6, label=f"Fitted B-spline L·κ(u) (R²={metrics['kappa_norm_r2']:.3f})")
    for t in curve.interior_knots:
        ax3.axvline(t, color="#15803D", lw=0.6, alpha=0.35)
    infs = detect_inflections(fit_eval["u"], fit_eval["kappa_norm"])
    if infs:
        ax3.scatter(infs, np.zeros(len(infs)), color="#7C3AED", s=26, zorder=6, label=f"Inflections ({len(infs)})")
    ax3.set_xlabel("Normalized arclength u = s / L")
    ax3.set_ylabel("Dimensionless signed curvature L·κ(u)")
    ax3.set_title(
        f"3. Curvature Profile & Adaptive Knots\nΔθ={metrics['total_turn_fit_deg']:.1f}° vs {metrics['total_turn_ref_deg']:.1f}° (err={metrics['total_turn_err_deg']:.2f}°)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3.legend(fontsize=8, loc="best")
    ax3.grid(alpha=0.25)

    # Panel 4: Variable-width silhouette (Fitted vs Recovered side-by-side / overlay)
    t_rgb = render_document_rgb(target_doc)
    f_rgb = render_document_rgb(fit_doc)
    t_alpha = render_document_alpha(target_doc)
    f_alpha = render_document_alpha(fit_doc)
    ov_rgb = _make_overlay_rgb(t_alpha, f_alpha)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(f_rgb)
    ax4.set_title(
        f"4. Fitted Variable-Width Silhouette\n(1 editable continuous StrokeSpec, {len(fit_doc.strokes[0].knots)} Hobby knots)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(ov_rgb)
    ax5.set_title(
        f"5. Silhouette Overlay (Blue=Rec, Red=Fit, Dark=Match)\nsIoU={metrics.get('soft_iou', 0.0):.3f}, BD={metrics.get('bd_mean_px', 0.0):.2f}px, wR²={metrics.get('width_r2', 0.0):.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax5.axis("off")

    # Panel 6: Width profile (top half) + DOF-vs-Fidelity curve (bottom half via subgridspec)
    sub = gs[1, 2].subgridspec(2, 1, hspace=0.45)
    ax6a = fig.add_subplot(sub[0, 0])
    ax6a.plot(ref.u, ref.w_total, color="#1D4ED8", lw=1.4, alpha=0.8, label="Rec total w(u)")
    ax6a.plot(ref.u, wl_fit + wr_fit, color="#DC2626", lw=1.4, label=f"Fit w(u) (MAE={metrics.get('width_mae_px',0):.2f}px)")
    ax6a.fill_between(ref.u, 0, wl_fit, color="#DC2626", alpha=0.12, label="Fit left/right split")
    ax6a.set_ylabel("Width (px)", fontsize=8.5)
    ax6a.set_title("6a. Separately Fitted Width Profile along u", fontsize=9.5, fontweight="bold")
    ax6a.legend(fontsize=7, loc="upper right")
    ax6a.grid(alpha=0.25)

    ax6b = fig.add_subplot(sub[1, 0])
    ks_h = [h["n_coeffs"] for h in history]
    rms_h = [h["ordered_pos_rms_px"] for h in history]
    tan_h = [h["ordered_tangent_mae_deg"] for h in history]
    ax6b.plot(ks_h, rms_h, "o-", color="#1D4ED8", lw=1.5, ms=4, label="Ordered Pos RMS (px)")
    ax6b.set_xlabel("Curvature B-spline coefficients K", fontsize=8.5)
    ax6b.set_ylabel("Pos RMS (px)", color="#1D4ED8", fontsize=8.5)
    ax6b2 = ax6b.twinx()
    ax6b2.plot(ks_h, tan_h, "s--", color="#D97706", lw=1.3, ms=3.5, label="Tangent MAE (°)")
    ax6b2.set_ylabel("Tan MAE (°)", color="#D97706", fontsize=8.5)
    ax6b.set_title("6b. Adaptive DOF vs. Fidelity Trade-off", fontsize=9.5, fontweight="bold")
    ax6b.grid(alpha=0.25)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_loop_breakdown_figure(
    ref: OrderedSpine,
    fit_eval: dict[str, np.ndarray],
    loop_cmp: dict[str, Any],
    out_path: Path,
) -> None:
    ref_loops = loop_cmp["ref_segmentation"]["loops"]
    fit_loops = loop_cmp["fit_segmentation"]["loops"]
    per_loop = loop_cmp["per_loop"]
    per_join = loop_cmp["per_join"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    # 1. Color-coded individual loops overlay
    ax = axes[0, 0]
    ax.set_facecolor("#FAF8F4")
    cmap = plt.get_cmap("tab10")
    ax.plot(ref.xy[:, 0], ref.xy[:, 1], color="#CBD5E1", lw=1.2)
    for k, lr in enumerate(ref_loops):
        col = cmap(k % 10)
        ia = int(np.searchsorted(ref.u, lr["u_a"]))
        ib = min(len(ref.u) - 1, int(np.searchsorted(ref.u, lr["u_b"])))
        ax.plot(ref.xy[ia : ib + 1, 0], ref.xy[ia : ib + 1, 1], color=col, lw=2.4, alpha=0.75)
        ax.text(lr["center_x"], lr["center_y"], f"L{k+1}", color=col, fontsize=9, fontweight="bold", ha="center", va="center")
    for k, lf in enumerate(fit_loops):
        ia = int(np.searchsorted(fit_eval["u"], lf["u_a"]))
        ib = min(len(fit_eval["u"]) - 1, int(np.searchsorted(fit_eval["u"], lf["u_b"])))
        ax.plot(fit_eval["xy"][ia : ib + 1, 0], fit_eval["xy"][ia : ib + 1, 1], color="#111827", lw=1.1, ls="--")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(
        f"Individual Loops Segmented at Self-Crossings ({len(ref_loops)} ref vs {len(fit_loops)} fit)\nColor=Recovered, Dashed Black=Fitted",
        fontsize=10.5,
        fontweight="bold",
    )

    # 2. Loop major/minor axes progression across loop index
    ax = axes[0, 1]
    idx_l = [p["loop_index"] + 1 for p in per_loop]
    ax.plot(idx_l, [p["major_ref_px"] for p in per_loop], "o-", color="#1D4ED8", lw=2, label="Major radius (Rec)")
    ax.plot(idx_l, [p["major_fit_px"] for p in per_loop], "o--", color="#DC2626", lw=1.6, label="Major radius (Fit)")
    ax.plot(idx_l, [p["minor_ref_px"] for p in per_loop], "s-", color="#0EA5E9", lw=2, label="Minor radius (Rec)")
    ax.plot(idx_l, [p["minor_fit_px"] for p in per_loop], "s--", color="#F97316", lw=1.6, label="Minor radius (Fit)")
    ax.set_xlabel("Loop index")
    ax.set_ylabel("Semi-axis (px)")
    ax.set_title("Per-Loop Scale & Elongation Progression", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3. Inter-loop spacing (pitch) & orientation progression
    ax = axes[1, 0]
    idx_j = [k + 1 for k in range(len(per_join))]
    ax.plot(idx_j, [j["pitch_ref_px"] for j in per_join], "o-", color="#1D4ED8", lw=2, label="Pitch (Rec)")
    ax.plot(idx_j, [j["pitch_fit_px"] for j in per_join], "o--", color="#DC2626", lw=1.6, label="Pitch (Fit)")
    ax.set_xlabel("Join index (k -> k+1)")
    ax.set_ylabel("Inter-loop center pitch (px)", color="#1D4ED8")
    ax2 = ax.twinx()
    ax2.plot(idx_l, [((p["orient_ref_deg"] + 90.0) % 180.0) - 90.0 for p in per_loop], "^-", color="#15803D", lw=1.5, label="Orient° (Rec)")
    ax2.plot(idx_l, [((p["orient_fit_deg"] + 90.0) % 180.0) - 90.0 for p in per_loop], "^--", color="#7C3AED", lw=1.4, label="Orient° (Fit)")
    ax2.set_ylabel("Loop axis orientation mod 180° (deg)", color="#15803D")
    ax.set_title("Varying Loop Spacing (Pitch) & Orientation", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    # 4. Per-loop & per-join error bars
    ax = axes[1, 1]
    x_pos = np.arange(len(per_loop))
    w = 0.35
    ax.bar(x_pos - w / 2, [p["center_err_px"] for p in per_loop], width=w, color="#2563EB", label="Loop center err (px)")
    ax.bar(x_pos + w / 2, [p["crossing_err_px"] for p in per_loop], width=w, color="#D97706", label="Crossing pos err (px)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"L{i+1}" for i in range(len(per_loop))])
    ax.set_ylabel("Error (px)")
    s = loop_cmp["summary"]
    ax.set_title(
        f"Loop & Crossing Errors (Mean ctr={s['mean_loop_center_err_px']}px, Mean xing={s['mean_crossing_err_px']}px, Mean pitch err={s['mean_pitch_err_px']}px)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("d1896_loops_wing_outer — Loop-by-Loop & Join-by-Join Verification", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # HERO 1: Dennis 1896 Breast Whorl (d1896_whorl_breast)
    # ------------------------------------------------------------------
    doc_w = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / "d1896_whorl_breast.deplume.json").read_text())
    pen_w = doc_w.pen_map()[doc_w.strokes[0].pen_id]
    spine_w = extract_ordered_spine_from_stroke(materialize_strokes(doc_w)[0], pen_w, n_samples=480, smooth_sigma_px=3.0)

    curve_w, hist_w = fit_adaptive_curvature_curve(
        spine_w,
        max_coeffs=32,
        knots_per_step=2,
        target_pos_rms_px=1.6,
        target_pos_max_px=4.5,
        target_tan_mae_deg=2.5,
        target_end_err_px=2.0,
        allow_pose_micro_adjust=True,
        reg_lambda1=0.012,
        reg_lambda2=0.006,
        require_exact_crossings=True,
    )
    ev_w = integrate_intrinsic_curve(curve_w, n_samples=len(spine_w.u))
    wmod_w, wl_w, wr_w = fit_width_profile_separately(spine_w, ev_w, regime="cyclic_nib", n_env_coeffs=5)
    fit_doc_w = intrinsic_curve_to_document(
        curve_w,
        doc_w.canvas,
        width_model=wmod_w,
        pen=pen_w,
        stroke_id="s_whorl_fit",
        metadata={"source_motif": "d1896_whorl_breast", "representation": "first_class_intrinsic_bspline_kappa"},
    )
    export_bounds_w = verify_stroke_export_bounds(fit_doc_w.strokes[0], pen_w)
    metrics_w = evaluate_ordered_trajectory_fit(
        spine_w, ev_w, w_fit_l=wl_w, w_fit_r=wr_w, target_doc=doc_w, cand_doc=fit_doc_w, n_dof=curve_w.n_coeffs
    )
    (OUT_DIR / "d1896_whorl_breast_intrinsic_fit.deplume.json").write_text(fit_doc_w.to_json(indent=2))
    _render_hero_figure(
        "d1896_whorl_breast",
        "Hero Gesture 1: Dennis 1896 Breast Whorl — First-Class Intrinsic κ(s) Reconstruction",
        _crop_reference_image("d1896_whorl_breast"),
        spine_w,
        curve_w,
        ev_w,
        wl_w,
        wr_w,
        doc_w,
        fit_doc_w,
        metrics_w,
        hist_w,
        OUT_DIR / "hero_01_dennis_breast_whorl.png",
    )
    print("\n=== HERO 1: d1896_whorl_breast ===")
    for h in hist_w:
        print(
            f"  K={h['n_coeffs']:2d} | RMS={h['ordered_pos_rms_px']:5.2f}px (max={h['ordered_pos_max_px']:5.2f}) "
            f"| end={h['end_err_px']:4.2f}px | Tan={h['ordered_tangent_mae_deg']:4.2f}° "
            f"| dT_err={h['total_turn_err_deg']:4.2f}° | kR2={h['kappa_norm_r2']:6.3f} | xings={h['crossing_count_fit']}/{h['crossing_count_ref']}"
        )
    print(f"  FINAL + WIDTH: wMAE={metrics_w['width_mae_px']}px, wR2={metrics_w['width_r2']}, asymMAE={metrics_w['asymmetry_mae']}, sIoU={metrics_w['soft_iou']}, BD={metrics_w['bd_mean_px']}px")
    print(f"  Export bounds (spine): {export_bounds_w['spine']}")
    report["d1896_whorl_breast"] = {
        "curve": curve_w.to_dict(),
        "width_model": wmod_w.to_dict(),
        "export_bounds": export_bounds_w,
        "metrics": metrics_w,
        "dof_progression": hist_w,
    }

    # ------------------------------------------------------------------
    # HERO 2: Dennis 1896 Outer-Wing Loop Train (d1896_loops_wing_outer)
    # ------------------------------------------------------------------
    doc_l = DeplumeDocument.model_validate_json((REPO / "corpus" / "isolated" / "d1896_loops_wing_outer.deplume.json").read_text())
    pen_l = doc_l.pen_map()[doc_l.strokes[0].pen_id]
    spine_l, chain_l = assemble_continuous_spine_from_doc(doc_l, max_bridge_gap_px=10.0, n_samples=640, smooth_sigma_px=2.2)
    print(f"\n=== HERO 2: d1896_loops_wing_outer (verified chain: {len(chain_l)} segs, max bridge={max(spine_l.bridge_gaps_px):.1f}px) ===")
    print("  Chain:", " -> ".join(f"{'rev(' + sid + ')' if r else sid}" for sid, r in chain_l))

    seg_ref_l = compare_loop_trains_individually(
        spine_l,
        {"u": spine_l.u, "s": spine_l.s, "xy": spine_l.xy, "theta": spine_l.theta, "kappa_norm": spine_l.kappa_norm},
    )["ref_segmentation"]
    print(f"  Detected genuine loops in recovered spine: {seg_ref_l['n_loops']} (total self-crossings: {seg_ref_l['n_total_crossings']})")

    ext_l = detect_turning_extrema(spine_l.u, spine_l.kappa_norm, prominence_frac=0.10, min_u_sep=0.018)
    init_knots_l = [e["u"] for e in ext_l]
    print(f"  Detected genuine turning extrema for knot seeding: {len(init_knots_l)}")
    # Tight signed-log curvature fit (k0=25.0) eliminates L1 overshoot and D-belly while keeping smooth C^2 curvature!
    curve_l, hist_l = fit_adaptive_curvature_curve(
        spine_l,
        init_interior_knots=init_knots_l,
        max_coeffs=80,
        knots_per_step=4,
        target_pos_rms_px=0.55,
        target_pos_max_px=1.6,
        target_tan_mae_deg=1.8,
        target_end_err_px=1.2,
        min_knot_sep=0.006,
        curvature_scale=25.0,
        allow_pose_micro_adjust=True,
        reg_lambda1=0.030,
        reg_lambda2=0.015,
        require_exact_crossings=True,
    )
    ev_l = integrate_intrinsic_curve(curve_l, n_samples=len(spine_l.u))

    # Measure true opposed ink-mass contours directly on the original Dennis 1896 grayscale crop!
    crop_l_rgb = _crop_reference_image("d1896_loops_wing_outer")
    assert crop_l_rgb is not None
    ink_l = _crop_ink_alpha(crop_l_rgb)
    meas_l = measure_opposed_ink_widths_along_spine(
        ev_l["xy"], ev_l["theta"], ink_l, u=ev_l["u"],
        max_half_width=10.0, ridge_search_px=2.2, crossing_exclusion_px=8.0, min_ink=0.18,
    )
    valid_l = meas_l["valid"]
    wl_ink_l = meas_l["wl_from_spine"]
    wr_ink_l = meas_l["wr_from_spine"]
    w_ink_l = meas_l["w_total"]

    wmod_l, wl_l, wr_l = fit_width_profile_separately(
        spine_l,
        ev_l,
        regime="cyclic_nib",
        n_env_coeffs=6,
        use_kappa_release=True,
        wl_target=wl_ink_l,
        wr_target=wr_ink_l,
        valid_mask=valid_l,
        min_nib_exponent=1.8,
        kappa_release_pow=2.0,
        fit_asym_swell_bias=True,
    )
    w_fit_l = wl_l + wr_l
    orig_ink_width_r2 = float(
        1.0 - float(np.mean((w_fit_l[valid_l] - w_ink_l[valid_l]) ** 2)) / max(float(np.var(w_ink_l[valid_l])), 1e-6)
    )
    orig_ink_width_mae = float(np.mean(np.abs(w_fit_l[valid_l] - w_ink_l[valid_l])))
    orig_ink_wl_mae = float(np.mean(np.abs(wl_l[valid_l] - wl_ink_l[valid_l])))
    orig_ink_wr_mae = float(np.mean(np.abs(wr_l[valid_l] - wr_ink_l[valid_l])))

    fit_doc_l = intrinsic_curve_to_document(
        curve_l,
        doc_l.canvas,
        width_model=wmod_l,
        pen=pen_l,
        stroke_id="s_loops_fit",
        metadata={
            "source_motif": "d1896_loops_wing_outer",
            "representation": "first_class_intrinsic_sinh_kappa_bspline",
            "width_calibration": "original_opposed_ink_mass_contours",
        },
    )
    export_bounds_l = verify_stroke_export_bounds(fit_doc_l.strokes[0], pen_l)
    metrics_l = evaluate_ordered_trajectory_fit(
        spine_l, ev_l, w_fit_l=wl_l, w_fit_r=wr_l, target_doc=doc_l, cand_doc=fit_doc_l, n_dof=curve_l.n_coeffs
    )
    metrics_l["orig_ink_width_r2"] = round(orig_ink_width_r2, 4)
    metrics_l["orig_ink_width_mae_px"] = round(orig_ink_width_mae, 3)
    metrics_l["orig_ink_wl_mae_px"] = round(orig_ink_wl_mae, 3)
    metrics_l["orig_ink_wr_mae_px"] = round(orig_ink_wr_mae, 3)
    metrics_l["orig_ink_valid_samples"] = int(valid_l.sum())

    loop_cmp_l = compare_loop_trains_individually(spine_l, ev_l)
    (OUT_DIR / "d1896_loops_wing_outer_intrinsic_fit.deplume.json").write_text(fit_doc_l.to_json(indent=2))
    _render_hero_figure(
        "d1896_loops_wing_outer",
        "Hero Gesture 2: Dennis 1896 Outer-Wing 8-Loop Train — First-Class Intrinsic κ(s) & Original-Ink Contours",
        crop_l_rgb,
        spine_l,
        curve_l,
        ev_l,
        wl_l,
        wr_l,
        doc_l,
        fit_doc_l,
        metrics_l,
        hist_l,
        OUT_DIR / "hero_02_dennis_outer_loop_train.png",
    )
    _render_loop_breakdown_figure(spine_l, ev_l, loop_cmp_l, OUT_DIR / "hero_02b_loop_by_loop_breakdown.png")

    # 3.5x Zoom quality inspection of Loops 1-4 (Original | Constant-Width Spine | Recovery | First-Class Original-Ink Silhouette)
    fig_z, ax_z = plt.subplots(1, 4, figsize=(21, 5.8), dpi=160)
    sl = (slice(115, 285), slice(30, 230))
    ax_z[0].imshow(crop_l_rgb[sl])
    ax_z[0].set_title("1. Original Dennis 1896\n(3.5x zoom, Loops 1–4)", fontsize=10.5, fontweight="bold")
    ax_z[1].imshow(crop_l_rgb[sl], alpha=0.60)
    ax_z[1].plot(ev_l["xy"][:, 0] - 30, ev_l["xy"][:, 1] - 115, color="#DC2626", lw=1.1)
    ax_z[1].set_xlim(0, 200); ax_z[1].set_ylim(170, 0)
    ax_z[1].set_title(
        f"2. Constant-Width Spine on Original\n(K={curve_l.n_coeffs}, RMS={metrics_l['ordered_pos_rms_px']:.2f}px, max={metrics_l['ordered_pos_max_px']:.2f}px)",
        fontsize=10, fontweight="bold",
    )
    ax_z[2].imshow(render_document_rgb(doc_l)[sl])
    ax_z[2].set_title("3. Isolated Recovery (Thickened)\n(12 segments, 3.5x zoom)", fontsize=10.5, fontweight="bold")
    ax_z[3].imshow(render_document_rgb(fit_doc_l)[sl])
    ax_z[3].set_title(
        f"4. First-Class Original-Ink Silhouette\n(w_hair={wmod_l.w_hair:.2f}px, γ={wmod_l.nib_exponent:.2f}, orig ink R²={orig_ink_width_r2:.3f})",
        fontsize=10, fontweight="bold",
    )
    for ax in ax_z:
        ax.axis("off")
    fig_z.tight_layout()
    fig_z.savefig(OUT_DIR / "hero_02c_3x_zoom_quality.png", bbox_inches="tight")
    plt.close(fig_z)

    for h in hist_l:
        print(
            f"  K={h['n_coeffs']:2d} | RMS={h['ordered_pos_rms_px']:5.2f}px (max={h['ordered_pos_max_px']:5.2f}) "
            f"| end={h['end_err_px']:4.2f}px | Tan={h['ordered_tangent_mae_deg']:4.2f}° "
            f"| dT_err={h['total_turn_err_deg']:4.2f}° | kR2={h['kappa_norm_r2']:6.3f} | xings={h['crossing_count_fit']}/{h['crossing_count_ref']}"
        )
    print(f"  ORIGINAL-INK WIDTHS: R2={orig_ink_width_r2:.4f}, wMAE={orig_ink_width_mae:.3f}px, wlMAE={orig_ink_wl_mae:.3f}px, wrMAE={orig_ink_wr_mae:.3f}px (n={int(valid_l.sum())})")
    print(f"  Export bounds (spine): {export_bounds_l['spine']}")
    print(f"  Export bounds (left):  {export_bounds_l['left_edge']}")
    print(f"  Export bounds (right): {export_bounds_l['right_edge']}")
    print(f"  Width model: {wmod_l.to_dict()}")
    print(f"  Loop-by-loop summary: {loop_cmp_l['summary']}")
    for p in loop_cmp_l["per_loop"]:
        print(
            f"    L{p['loop_index']+1}: ctr_err={p['center_err_px']:4.2f}px | a={p['major_fit_px']:4.1f}/{p['major_ref_px']:4.1f} "
            f"| elong={p['elong_fit']:.2f}/{p['elong_ref']:.2f} | ori={p['orient_fit_deg']:5.1f}°/{p['orient_ref_deg']:5.1f}° "
            f"| xing_err={p['crossing_err_px']:4.2f}px ({p['crossing_ang_fit_deg']:4.1f}°/{p['crossing_ang_ref_deg']:4.1f}°)"
        )

    report["d1896_loops_wing_outer"] = {
        "chain_order": [{"stroke_id": sid, "reversed": rev} for sid, rev in chain_l],
        "bridge_gaps_px": [round(g, 3) for g in spine_l.bridge_gaps_px],
        "curve": curve_l.to_dict(),
        "width_model": wmod_l.to_dict(),
        "export_bounds": export_bounds_l,
        "metrics": metrics_l,
        "loop_by_loop": loop_cmp_l,
        "dof_progression": hist_l,
    }

    (OUT_DIR / "hero_calibration_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved hero calibration outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
