"""End-to-end public-facing example demonstrating Deplume's full intrinsic workflow:

1. **Extraction** — Recover intact variable-width pen trajectories from a raster image
   using Deplume's hybrid opposed-boundary + subpixel-ridge extractor (``recover_hybrid_from_alpha``).
2. **Intrinsic Fitting** — Fit each recovered ordered trajectory in first-class signed-curvature
   space (``fit_adaptive_curvature_curve`` -> ``IntrinsicSpineSpec``), measure subpixel opposed
   ink widths directly on the raster (``measure_opposed_ink_widths_along_spine``), and fit a
   decoupled continuous variable-width model (``fit_width_profile_separately`` -> ``ContinuousWidthSpec``)
   alongside the calibrated historical corpus profile (``corpus/profiles/offhand_ornamental_v2.style.json``).
3. **Editing** — Mutate the fitted first-class intrinsic document directly via ``edit_stroke``
   and ``apply_variation`` (pose, rotation, sweep scale, and pressure) and verify lossless JSON
   serialization round-trip.
4. **Re-rendering & Verification** — Verify curvature-aware cubic export bounds on the spine
   and both offset edges (``verify_stroke_export_bounds``), then export clean SVGs and PNGs
   comparing original raster, fitted reconstruction, and edited variant.

Usage:
    python examples/end_to_end_intrinsic_workflow.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from deplume import (
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    apply_variation,
    compose_intrinsic_curve_from_guides,
    document_to_svg,
    edit_stroke,
    evaluate_ordered_trajectory_fit,
    extract_ordered_spine_from_stroke,
    fit_adaptive_curvature_curve,
    fit_width_profile_separately,
    integrate_intrinsic_curve,
    intrinsic_curve_to_document,
    intrinsic_curve_to_spine_spec,
    measure_opposed_ink_widths_along_spine,
    recover_hybrid_from_alpha,
    render_document_alpha,
    render_document_rgb,
    separate_width_model_to_spec,
    verify_stroke_export_bounds,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "examples" / "output" / "end_to_end_intrinsic"


def _make_sample_input_raster() -> tuple[np.ndarray, DeplumeDocument]:
    """Generate a clean, self-contained synthetic variable-width calligraphic sweep raster."""
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.9, max_width=18.0, nib_angle_deg=-52.0)
    guides = [
        (42.0, 225.0),
        (120.0, 118.0),
        (255.0, 96.0),
        (378.0, 124.0),
        (468.0, 58.0),
    ]
    curve = compose_intrinsic_curve_from_guides(
        guides,
        theta0_deg=-62.0,
        theta1_deg=-48.0,
        n_coeffs=8,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    stroke = StrokeSpec(
        id="input_plume",
        group="flourish",
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=180),
        continuous_width=ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=1.5,
            env_coeffs=[13.5],
            u_peak=0.38,
            sig_l=0.22,
            sig_r=0.26,
            env_power=1.8,
            asym_swell_bias=0.35,
            dir_blend=0.0,
        ),
        start_terminal=TerminalSpec(kind="taper", taper_fraction=0.10, tip_radius=0.2),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.14, tip_radius=0.2),
    )
    doc = DeplumeDocument(
        name="synthetic_calligraphic_plume_input",
        canvas=CanvasSpec(width=520.0, height=280.0, background="#FAF7F0", ink_color="#141316"),
        pens=[pen],
        strokes=[stroke],
    )
    alpha = render_document_alpha(doc)
    return alpha, doc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load calibrated historical penmanship profile (Dennis 1896 corpus priors)
    profile = json.loads(PROFILE_PATH.read_text())
    reg2_prior = profile["width_regimes"]["regime_2_open_pressure_envelope"]
    print(f"Loaded StyleProfile v2 ({profile['profile_id']}): open-envelope env_power median={reg2_prior['env_power']['median']:.2f}")

    # 1. EXTRACTION: recover an editable trajectory from a raster ink image
    input_alpha, _ = _make_sample_input_raster()
    rec = recover_hybrid_from_alpha(input_alpha)
    if not rec.document.strokes:
        raise RuntimeError("Hybrid extraction produced zero strokes.")
    # Select the dominant recovered stroke
    rec_stroke = max(rec.document.strokes, key=lambda s: len(s.knots))
    rec_pen = rec.document.pens[0]
    ordered_spine = extract_ordered_spine_from_stroke(rec_stroke, rec_pen, n_samples=220)
    print(f"[1/4 Extraction] Recovered {len(rec.document.strokes)} stroke(s); primary length={ordered_spine.length:.1f} px")

    # 2. FITTING: fit adaptive signed-curvature B-spline + continuous variable-width model
    fitted_curve, _ = fit_adaptive_curvature_curve(
        ordered_spine,
        max_coeffs=12,
        knots_per_step=2,
        target_pos_rms_px=0.8,
        target_pos_max_px=2.5,
        target_tan_mae_deg=2.0,
        target_end_err_px=1.5,
        reg_lambda1=0.018,
        reg_lambda2=0.009,
        require_exact_crossings=False,
    )
    ev = integrate_intrinsic_curve(fitted_curve, n_samples=260)
    traj_metrics = evaluate_ordered_trajectory_fit(ordered_spine, ev, n_dof=fitted_curve.n_coeffs)

    # Measure opposed subpixel ink widths directly on the input raster along the fitted spine
    wm = measure_opposed_ink_widths_along_spine(ev["xy"], ev["theta"], input_alpha, u=ev["u"], max_half_width=24.0)
    valid = wm["valid"]
    ordered_for_width = extract_ordered_spine_from_stroke(rec_stroke, rec_pen, n_samples=len(ev["u"]))
    use_raster_widths = int(valid.sum()) >= 12
    wl_target = wm["wl_from_spine"] if use_raster_widths else ordered_for_width.wl
    wr_target = wm["wr_from_spine"] if use_raster_widths else ordered_for_width.wr
    valid_mask = valid if use_raster_widths else np.ones(len(ev["u"]), dtype=bool)

    width_model, wl_fit, wr_fit = fit_width_profile_separately(
        ordered_for_width,
        ev,
        regime="open_envelope",
        wl_target=wl_target,
        wr_target=wr_target,
        valid_mask=valid_mask,
    )
    width_mae_px = float(np.mean(np.abs((wl_fit + wr_fit) - (wl_target + wr_target))[valid_mask]))
    width_spec = separate_width_model_to_spec(width_model)

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.9, max_width=20.0, nib_angle_deg=-52.0)
    fitted_doc = intrinsic_curve_to_document(
        fitted_curve,
        CanvasSpec(width=520.0, height=280.0, background="#FAF7F0", ink_color="#141316"),
        width_model=width_spec,
        pen=pen,
        stroke_id="fitted_plume",
        metadata={"profile": "corpus/profiles/offhand_ornamental_v2.style.json"},
    )
    print(
        f"[2/4 Fitting] K={fitted_curve.n_coeffs} curvature coeffs | "
        f"pos RMS={traj_metrics['ordered_pos_rms_px']:.2f} px | tan MAE={traj_metrics['ordered_tangent_mae_deg']:.2f}° | "
        f"width MAE={width_mae_px:.2f} px"
    )

    # 3. EDITING: mutate pose, rotation, sweep, and pressure directly on the intrinsic document
    edited_doc = edit_stroke(fitted_doc, "fitted_plume", dx=8.0, dy=-6.0, rotate_deg=-7.0, pressure_scale=1.28)
    varied_doc = apply_variation(edited_doc, sweep_scale=1.04, rotation_deg=3.0)
    # Verify lossless JSON round-trip
    roundtrip_doc = DeplumeDocument.model_validate_json(varied_doc.to_json())
    assert roundtrip_doc.model_dump() == varied_doc.model_dump()
    print(
        f"[3/4 Editing] Direct intrinsic edit + variation verified | "
        f"width_scale={varied_doc.strokes[0].width_scale:.2f}, "
        f"theta0={math.degrees(varied_doc.strokes[0].intrinsic_spine.theta0_rad):.1f}°"
    )

    # 4. RE-RENDERING & EXPORT BOUNDS VERIFICATION
    bounds_fit = verify_stroke_export_bounds(fitted_doc.strokes[0], pen)
    bounds_edit = verify_stroke_export_bounds(varied_doc.strokes[0], pen)

    alpha_fit = render_document_alpha(fitted_doc)
    iou = float(((input_alpha > 0.35) & (alpha_fit > 0.35)).sum() / max(1, ((input_alpha > 0.35) | (alpha_fit > 0.35)).sum()))

    (OUT_DIR / "fitted_plume.deplume.json").write_text(fitted_doc.to_json(indent=2))
    (OUT_DIR / "edited_plume.deplume.json").write_text(varied_doc.to_json(indent=2))
    (OUT_DIR / "fitted_plume.svg").write_text(document_to_svg(fitted_doc))
    (OUT_DIR / "edited_plume.svg").write_text(document_to_svg(varied_doc))

    rgb_in = np.clip(
        np.array([250.0, 247.0, 240.0])[None, None, :] * (1.0 - input_alpha[:, :, None])
        + np.array([20.0, 19.0, 22.0])[None, None, :] * input_alpha[:, :, None],
        0, 255,
    ).astype(np.uint8)
    rgb_fit = render_document_rgb(fitted_doc)
    rgb_edit = render_document_rgb(varied_doc)
    strip = np.concatenate([rgb_in, rgb_fit, rgb_edit], axis=1)
    Image.fromarray(strip).save(OUT_DIR / "workflow_comparison_input_fitted_edited.png")

    print(
        f"[4/4 Re-rendering] IoU vs input raster={iou:.3f} | "
        f"export bounds (fitted): spine={bounds_fit['spine']['pos_max_px']:.4f}px/{bounds_fit['spine']['tan_max_deg']:.2f}°, "
        f"edges<={max(bounds_fit['left_edge']['pos_max_px'], bounds_fit['right_edge']['pos_max_px']):.4f}px | "
        f"edited spine={bounds_edit['spine']['pos_max_px']:.4f}px"
    )
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
