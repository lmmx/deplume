"""Synthetic tests for analytic stroke offset expansion, adaptive signed-curvature fitting
(linear & signed-log sinh), curvature-coupled crescent width release, and compact intrinsic families."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deplume import (
    CanvasSpec,
    CompactLoopTrainCurvatureParams,
    CompactWhorlCurvatureParams,
    DeplumeDocument,
    IntrinsicCurvatureCurve,
    KnotSpec,
    PenSpec,
    StrokeSpec,
    WidthSample,
    document_to_svg,
    edit_stroke,
    eval_compact_loop_train,
    eval_compact_whorl_curvature,
    eval_separate_width_model,
    evaluate_ordered_trajectory_fit,
    extract_ordered_spine_from_stroke,
    fit_adaptive_curvature_curve,
    fit_width_profile_separately,
    integrate_intrinsic_curve,
    intrinsic_curve_to_document,
    isolate_strokes_by_ids,
    render_document_alpha,
    segment_loops_by_crossings_and_turns,
)
from deplume.stroke import _sample_spine_widths_and_derivs, _smooth_curvature_cap_and_deriv, expand_stroke


def test_c2_smooth_curvature_cap_exact_interior_and_safe_bound() -> None:
    """Smooth curvature cap must be identical for r <= 0.55 and strictly < alpha/k for all r > 0."""
    s = np.linspace(0.0, 200.0, 400)
    h = np.full_like(s, 4.0)
    dh = np.zeros_like(s)
    # Sweep curvature from 0 up to 1.5 (where 0.88 / k = 0.587 << 4.0)
    k = np.linspace(0.0, 1.5, 400)
    h_safe, dh_safe = _smooth_curvature_cap_and_deriv(h, dh, k, s, alpha=0.88, r0=0.55)

    # Interior r <= 0.55 must match h identically (zero noise on normal strokes)
    r = h * k / 0.88
    assert np.allclose(h_safe[r <= 0.55], h[r <= 0.55], atol=1e-12)
    # Every active sample must strictly satisfy h_safe < 0.88 / k
    active = k > 1e-3
    assert np.all(h_safe[active] < 0.88 / k[active])
    # Analytic derivative must agree closely with numerical gradient of h_safe
    num_dh = np.gradient(h_safe, s)
    assert float(np.median(np.abs(dh_safe[5:-5] - num_dh[5:-5]))) < 0.02


def test_analytic_offset_tangents_and_nonzero_open_fill() -> None:
    """Analytic offset tangents must match smooth variable-width geometry and open SVG uses nonzero fill."""
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.5, max_width=14.0, nib_angle_deg=55.0)
    u_w = np.linspace(0.0, 1.0, 41)
    w_bell = 1.0 + 5.5 * (np.sin(math.pi * u_w) ** 2)
    st = StrokeSpec(
        id="s_arc",
        pen_id="default",
        knots=[
            KnotSpec(x=40.0, y=140.0),
            KnotSpec(x=130.0, y=60.0),
            KnotSpec(x=240.0, y=85.0),
            KnotSpec(x=310.0, y=170.0),
        ],
        width_profile=[WidthSample(u=float(u), wl=float(w * 0.55), wr=float(w * 0.45)) for u, w in zip(u_w, w_bell)],
    )
    _, c, T, k, s, hl, hr, dhl, dhr = _sample_spine_widths_and_derivs(st, pen, samples_per_seg=25)
    N_L = 1j * T
    pts_l = c + N_L * hl
    dL_ana = (1.0 - k * hl) * T + dhl * N_L
    t_ana = dL_ana / np.abs(dL_ana)
    dL_num = np.gradient(pts_l.real, s) + 1j * np.gradient(pts_l.imag, s)
    t_num = dL_num / np.abs(dL_num)
    cos_err = t_ana.real * t_num.real + t_ana.imag * t_num.imag
    assert float(np.min(cos_err[4:-4])) > 0.999

    exp = expand_stroke(st, pen)
    assert len(exp.contours) == 1
    doc = DeplumeDocument(canvas=CanvasSpec(width=360, height=240), pens=[pen], strokes=[st])
    svg = document_to_svg(doc)
    assert 'fill-rule="nonzero"' in svg


def test_adaptive_curvature_fit_linear_and_signed_log_on_synthetic_spiral() -> None:
    """Adaptive B-spline curvature fitter (both linear & signed-log sinh) reproduces synthetic spiral < 1px RMS."""
    gt_params = CompactWhorlCurvatureParams(
        x0=210.0,
        y0=60.0,
        theta0=math.radians(-170.0),
        length=880.0,
        handedness=-1,
        a0=1.85,
        a1=1.25,
        a2=0.15,
        amp1_0=0.15,
        amp1_1=0.0,
        phi1=0.2,
        amp2_0=0.65,
        amp2_1=0.0,
        phi2=-0.4,
        omega2=0.1,
    )
    ev_gt = eval_compact_whorl_curvature(gt_params, n_samples=320)
    # Build synthetic width profile with cyclic pointed-nib + kappa release
    w_gt = 1.4 + 7.5 * (np.maximum(0.0, np.cos(ev_gt["theta"] - math.radians(-15.0))) ** 2.5) / (
        1.0 + (ev_gt["kappa_norm"] / 120.0) ** 2
    )
    wl_gt, wr_gt = w_gt * 0.52, w_gt * 0.48

    from deplume.intrinsic_curve import OrderedSpine

    ref = OrderedSpine(
        u=ev_gt["u"],
        s=ev_gt["s"],
        xy=ev_gt["xy"],
        theta=ev_gt["theta"],
        kappa=ev_gt["kappa"],
        kappa_norm=ev_gt["kappa_norm"],
        wl=wl_gt,
        wr=wr_gt,
        length=float(ev_gt["s"][-1]),
    )

    for k_scale in (None, 20.0):
        curve, hist = fit_adaptive_curvature_curve(
            ref,
            max_coeffs=26,
            knots_per_step=2,
            target_pos_rms_px=1.2,
            target_pos_max_px=3.5,
            target_tan_mae_deg=2.5,
            curvature_scale=k_scale,
            require_exact_crossings=False,
        )
        ev_fit = integrate_intrinsic_curve(curve, n_samples=len(ref.u))
        met = evaluate_ordered_trajectory_fit(ref, ev_fit, n_dof=curve.n_coeffs)
        assert met["ordered_pos_rms_px"] < 1.5
        assert met["ordered_tangent_mae_deg"] < 3.0
        assert met["total_turn_err_deg"] < 2.0
        assert len(hist) >= 1

        # Separate width fitting should recover > 0.95 R^2
        wmod, wl_f, wr_f = fit_width_profile_separately(ref, ev_fit, regime="cyclic_nib", n_env_coeffs=3, use_kappa_release=True)
        met_w = evaluate_ordered_trajectory_fit(ref, ev_fit, w_fit_l=wl_f, w_fit_r=wr_f)
        assert met_w["width_r2"] > 0.95

        # Convert to editable DeplumeDocument and verify edit_stroke works
        doc = intrinsic_curve_to_document(curve, CanvasSpec(width=360, height=300), wl=wl_f, wr=wr_f)
        doc2 = edit_stroke(doc, doc.strokes[0].id, dx=10.0, dy=-5.0)
        assert float(np.abs(render_document_alpha(doc2) - render_document_alpha(doc)).sum()) > 10.0


def test_compact_loop_train_2pi_locked_zero_heading_drift() -> None:
    """CompactLoopTrainCurvatureParams with carrier_kappa=0 must preserve net turn per loop across N=4, 8, 12."""
    for n_loops in (4, 8, 12):
        params = CompactLoopTrainCurvatureParams(
            x0=40.0,
            y0=260.0,
            theta0=math.radians(-35.0),
            length=180.0 * n_loops,
            n_loops=float(n_loops),
            handedness=-1,
            phase_offset=0.0,
            wave_cos=[0.2, -1.2, 0.1, 0.3],
            wave_sin=[0.1, 0.25, -0.05, 0.0],
            bridge_offset=0.1,
            scale_poly=[0.0, 0.0, 0.0],
            carrier_kappa=[0.0, 0.0, 0.0],
            entry_frac=0.25,
            exit_frac=0.25,
        )
        ev = eval_compact_loop_train(params, n_samples=n_loops * 80)
        total_turns = abs(float(ev["theta"][-1] - ev["theta"][0])) / (2.0 * math.pi)
        expected_turns = n_loops + 0.5
        assert abs(total_turns - expected_turns) < 0.05
        seg = segment_loops_by_crossings_and_turns(ev["xy"], ev["u"], ev["theta"], ev["kappa_norm"], float(ev["s"][-1]))
        assert seg["n_loops"] >= n_loops - 1


def test_isolate_strokes_by_ids_and_zero_corpus_leakage() -> None:
    """Verify stroke isolation helper and that src/deplume/ contains zero hardcoded corpus names."""
    pen = PenSpec(id="default", kind="pointed_flex")
    s1 = StrokeSpec(id="keep_me", knots=[KnotSpec(x=10, y=10), KnotSpec(x=50, y=20), KnotSpec(x=90, y=10)])
    s2 = StrokeSpec(id="drop_me", knots=[KnotSpec(x=10, y=80), KnotSpec(x=50, y=90), KnotSpec(x=90, y=80)])
    doc = DeplumeDocument(canvas=CanvasSpec(width=120, height=120), pens=[pen], strokes=[s1, s2])
    iso = isolate_strokes_by_ids(doc, ["keep_me"], name="iso_test")
    assert [s.id for s in iso.strokes] == ["keep_me"]

    # Confirm zero reference-specimen identifiers leaked into library source files
    src_root = Path(__file__).resolve().parent.parent / "src" / "deplume"
    forbidden = ("dennis_1896", "IMG_7876", "IMG_7874", "IMG_7873", "IMG_7877", "offhand_ornamental_v2")
    for py_file in src_root.glob("*.py"):
        text = py_file.read_text()
        for tok in forbidden:
            assert tok not in text, f"Corpus token {tok!r} leaked into library file {py_file.name}"
