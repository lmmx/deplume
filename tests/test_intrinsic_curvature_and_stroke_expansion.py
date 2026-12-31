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
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.5, max_width=14.0, nib_angle_deg=55.0)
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


def test_first_class_intrinsic_stroke_roundtrip_edit_and_export_bounds() -> None:
    """First-class IntrinsicSpineSpec + ContinuousWidthSpec must round-trip JSON, edit cleanly,
    and satisfy strict curvature-aware SVG cubic export error bounds on spine and both edges."""
    from deplume import (
        ContinuousWidthSpec,
        compact_loop_train_to_document,
        eval_von_mises_loop_waveform,
        verify_stroke_export_bounds,
    )

    # Strictly 2-peak wrapped von Mises waveform must have exactly 2 peaks per cycle and exact 2*pi mean
    phi_grid = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
    wave = eval_von_mises_loop_waveform(
        phi_grid,
        vm_base=0.22,
        vm_c_r=3.2,
        vm_beta_r=14.0,
        vm_phi_r=0.0,
        vm_c_l=2.6,
        vm_beta_l=12.0,
        vm_phi_l=3.8,
        vm_c_arch=0.0,
        vm_beta_arch=1.2,
        vm_phi_arch=1.9,
        bridge_offset=0.08,
    )
    assert abs(float(np.mean(wave)) - 2.0 * math.pi) < 1e-4
    peaks = (wave > np.roll(wave, 1)) & (wave >= np.roll(wave, -1)) & (wave > 0.5)
    assert int(peaks.sum()) == 2, f"Expected strictly 2 peaks per cycle, got {int(peaks.sum())}"

    # Verify exact 2*pi per-loop turning across N=5, 8, 11 (zero cumulative drift) and tight export bounds on N=11
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    turns_by_n: dict[int, float] = {}
    for n_lp in (5, 8, 11):
        params = CompactLoopTrainCurvatureParams(
            x0=40.0,
            y0=260.0,
            theta0=math.radians(64.0),
            length=185.0 * n_lp,
            n_loops=float(n_lp),
            handedness=-1,
            phase_offset=0.9,
            wave_cos=[],
            wave_sin=[],
            bridge_offset=0.08,
            scale_poly=[-0.1, -0.25, 0.0],
            carrier_kappa=[0.4, 0.0, 0.0],
            entry_frac=0.5,
            exit_frac=0.5,
            wave_kind="von_mises",
            vm_base=0.22,
            vm_c_r=3.2,
            vm_beta_r=14.0,
            vm_phi_r=0.0,
            vm_c_l=2.6,
            vm_beta_l=12.0,
            vm_phi_l=3.8,
            vm_c_arch=0.0,
            vm_beta_arch=1.2,
            vm_phi_arch=1.9,
        )
        ev = eval_compact_loop_train(params, n_samples=n_lp * 100)
        # Integer cycles (n_lp + 0.5 + 0.5) => exact -2*pi*(n_lp + 1) + carrier_kappa[0]
        expected_turn = -2.0 * math.pi * (n_lp + 1.0) + 0.4
        actual_turn = float(ev["theta"][-1] - ev["theta"][0])
        turns_by_n[n_lp] = actual_turn
        assert abs(actual_turn - expected_turn) < 0.08

        if n_lp == 11:
            xy = ev["xy"]
            params.x0 += float(-xy[:, 0].min() + 24.0)
            params.y0 += float(-xy[:, 1].min() + 24.0)
            W = int(math.ceil(xy[:, 0].max() - xy[:, 0].min() + 48.0))
            H = int(math.ceil(xy[:, 1].max() - xy[:, 1].min() + 48.0))
            w_spec = ContinuousWidthSpec(
                regime="cyclic_nib",
                w_hair=1.0,
                theta_shade_deg=-130.0,
                nib_exponent=4.2,
                env_coeffs=[4.5, 5.0, 4.8, 4.0],
                asym_base=-0.04,
                asym_kappa_slope=-0.002,
                asym_swell_bias=0.35,
            )
            doc = compact_loop_train_to_document(params, CanvasSpec(width=W, height=H), width_model=w_spec, pen=pen, stroke_id="vm_11")
            assert doc.strokes[0].intrinsic_spine is not None
            assert doc.strokes[0].continuous_width is not None
            assert len(doc.strokes[0].knots) == 0

            # JSON round-trip
            doc_rt = DeplumeDocument.model_validate_json(doc.to_json())
            assert doc_rt.strokes[0].intrinsic_spine is not None
            assert doc_rt.strokes[0].intrinsic_spine.wave_kind == "von_mises"

            # Curvature-aware SVG export bounds must be sub-0.1px and ~1 deg on spine & both edges
            bounds = verify_stroke_export_bounds(doc_rt.strokes[0], pen)
            assert bounds["spine"]["pos_max_px"] < 0.08
            assert bounds["spine"]["tan_max_deg"] < 1.2
            assert bounds["left_edge"]["pos_max_px"] < 0.12
            assert bounds["right_edge"]["pos_max_px"] < 0.12
            assert bounds["left_edge"]["tan_p95_deg"] < 1.0
            assert bounds["right_edge"]["tan_p95_deg"] < 1.0

            svg = document_to_svg(doc_rt)
            assert 'fill-rule="nonzero"' in svg

            # Direct editability (pure translate, then centroid-centered rotate + scale + pressure)
            doc_tr = edit_stroke(doc_rt, "vm_11", dx=12.0, dy=-8.0)
            assert doc_tr.strokes[0].intrinsic_spine is not None
            assert abs(doc_tr.strokes[0].intrinsic_spine.x0 - (doc_rt.strokes[0].intrinsic_spine.x0 + 12.0)) < 1e-4
            assert abs(doc_tr.strokes[0].intrinsic_spine.y0 - (doc_rt.strokes[0].intrinsic_spine.y0 - 8.0)) < 1e-4

            doc_ed = edit_stroke(doc_rt, "vm_11", dx=12.0, dy=-8.0, rotate_deg=6.0, scale=0.92, pressure_scale=1.2)
            assert doc_ed.strokes[0].intrinsic_spine is not None
            assert abs(doc_ed.strokes[0].intrinsic_spine.theta0_rad - (doc_rt.strokes[0].intrinsic_spine.theta0_rad + math.radians(6.0))) < 1e-4
            assert abs(doc_ed.strokes[0].intrinsic_spine.scale - 0.92) < 1e-4
            assert abs(doc_ed.strokes[0].width_scale - 1.2) < 1e-4
            assert float(np.abs(render_document_alpha(doc_ed) - render_document_alpha(doc_rt)).sum()) > 50.0

    # Zero cumulative heading drift per added loop between 5, 8, and 11 loops
    assert abs((turns_by_n[8] - turns_by_n[5]) / 3.0 - (-2.0 * math.pi)) < 0.02
    assert abs((turns_by_n[11] - turns_by_n[8]) / 3.0 - (-2.0 * math.pi)) < 0.02


def test_measure_opposed_ink_widths_optical_mass_conservation() -> None:
    """measure_opposed_ink_widths_along_spine must recover both thin hairlines and wide swells
    accurately even under Gaussian PSF scanner blur."""
    from scipy.ndimage import gaussian_filter

    from deplume import measure_opposed_ink_widths_along_spine

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    u_w = np.linspace(0.0, 1.0, 81)
    w_true = 1.2 + 5.2 * (np.sin(math.pi * u_w) ** 2.2)
    st = StrokeSpec(
        id="s_cal",
        pen_id="default",
        knots=[
            KnotSpec(x=30.0, y=120.0),
            KnotSpec(x=130.0, y=80.0),
            KnotSpec(x=240.0, y=85.0),
            KnotSpec(x=330.0, y=125.0),
        ],
        width_profile=[WidthSample(u=float(u), wl=float(w * 0.62), wr=float(w * 0.38)) for u, w in zip(u_w, w_true)],
    )
    doc = DeplumeDocument(canvas=CanvasSpec(width=360, height=200), pens=[pen], strokes=[st])
    alpha = render_document_alpha(doc)
    # Apply sigma=0.75px PSF blur (simulating scanned historical paper!)
    alpha_blur = gaussian_filter(alpha, sigma=0.75)

    _, c, T, _, s, hl_gt, hr_gt, _, _ = _sample_spine_widths_and_derivs(st, pen, samples_per_seg=35)
    xy = np.column_stack([c.real, c.imag])
    th = np.unwrap(np.arctan2(T.imag, T.real))
    u_s = s / float(s[-1])
    meas = measure_opposed_ink_widths_along_spine(xy, th, alpha_blur, u=u_s, max_half_width=12.0)

    # Check interior away from terminal tapers (u in [0.12, 0.88])
    m = meas["valid"] & (u_s >= 0.12) & (u_s <= 0.88)
    assert int(m.sum()) > 40
    w_gt = hl_gt + hr_gt
    mae = float(np.mean(np.abs(meas["w_total"][m] - w_gt[m])))
    assert mae < 0.35, f"Optical ink-mass width MAE too high under PSF blur: {mae:.3f}px"
    # Verify asymmetry sign preserved (+N_L wider than -N_L on thick center)
    mid = m & (w_gt > 4.0)
    assert float(np.median(meas["wl_from_spine"][mid] - meas["wr_from_spine"][mid])) > 0.35


def test_legacy_hobby_cusp_and_crossing_preserved() -> None:
    """Legacy Hobby documents with sharp cusps and self-crossings must still expand and render cleanly."""
    from deplume import build_specimen

    doc = build_specimen("abrupt_cusp_and_crossing")
    svg = document_to_svg(doc)
    assert "<path" in svg
    alpha = render_document_alpha(doc)
    assert float(alpha.sum()) > 100.0
    for st in doc.strokes:
        exp = expand_stroke(st, doc.pen_map()[st.pen_id])
        assert len(exp.contours) >= 1


def test_compose_intrinsic_curve_from_guides_open_and_looped() -> None:
    """compose_intrinsic_curve_from_guides must preserve smooth open arcs, full 360-degree
    loop winding (without modulo-2pi collapse), and strict curvature-aware export bounds."""
    from deplume import (
        ContinuousWidthSpec,
        compose_intrinsic_curve_from_guides,
        intrinsic_curve_to_spine_spec,
        verify_stroke_export_bounds,
    )

    # 1. Open smooth S-curve with prescribed start/end tangents
    open_guides = [(0.0, 0.0), (50.0, -28.0), (110.0, 12.0), (170.0, -18.0)]
    cv_open = compose_intrinsic_curve_from_guides(
        open_guides,
        theta0_deg=-35.0,
        theta1_deg=-25.0,
        n_coeffs=8,
        reg_d1=0.01,
        reg_d2=0.004,
    )
    ev_open = integrate_intrinsic_curve(cv_open, n_samples=160)
    assert float(np.linalg.norm(ev_open["xy"][0] - np.array(open_guides[0]))) < 1e-3
    assert float(np.linalg.norm(ev_open["xy"][-1] - np.array(open_guides[-1]))) < 1.5
    assert abs(math.degrees(float(ev_open["theta"][-1])) - (-25.0)) < 2.5

    # 2. Full 360-degree loop (like a cursive 'e' or calligraphic oval) must NOT collapse to 0 net turn
    loop_guides = [
        (0.0, 0.0),
        (28.0, -24.0),
        (34.0, -56.0),
        (14.0, -64.0),
        (-2.0, -32.0),
        (2.0, 0.0),
        (28.0, 12.0),
        (64.0, -12.0),
    ]
    cv_loop = compose_intrinsic_curve_from_guides(
        loop_guides,
        theta0_deg=-35.0,
        theta1_deg=-30.0,  # wrapped principal value matching start, yet polyline turns ~ -360 deg!
        n_coeffs=12,
        reg_d1=0.01,
        reg_d2=0.004,
    )
    ev_loop = integrate_intrinsic_curve(cv_loop, n_samples=200)
    net_turn_deg = math.degrees(float(ev_loop["theta"][-1] - ev_loop["theta"][0]))
    assert abs(net_turn_deg) > 250.0, f"Loop collapsed instead of preserving 360° winding: net_turn={net_turn_deg:.1f}°"
    assert float(np.linalg.norm(ev_loop["xy"][-1] - np.array(loop_guides[-1]))) < 0.025 * cv_loop.length

    # First-class stroke wrapping & verified curvature-aware SVG export bounds
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=14.0, nib_angle_deg=55.0)
    st = StrokeSpec(
        id="guided_loop",
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(cv_loop, sample_density_per_turn=180),
        continuous_width=ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=1.3,
            theta_shade_deg=125.0,
            nib_exponent=2.4,
            env_coeffs=[7.5],
        ),
    )
    bounds = verify_stroke_export_bounds(st, pen)
    assert bounds["spine"]["pos_max_px"] < 0.15
    assert bounds["left_edge"]["pos_max_px"] < 0.25
    assert bounds["right_edge"]["pos_max_px"] < 0.25


def test_cutout_polarity_renders_negative_space_mask() -> None:
    """Cutout-polarity strokes must carve true SVG mask holes and reduce rendered ink alpha."""
    from deplume import ContinuousWidthSpec, compose_intrinsic_curve_from_guides, intrinsic_curve_to_spine_spec

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=48.0, nib_angle_deg=55.0)
    cv_body = compose_intrinsic_curve_from_guides([(30.0, 90.0), (100.0, 80.0), (170.0, 90.0)], n_coeffs=6)
    cv_hole = compose_intrinsic_curve_from_guides([(65.0, 86.0), (100.0, 83.0), (135.0, 86.0)], n_coeffs=6)

    s_ink = StrokeSpec(
        id="ink_body",
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(cv_body),
        continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=4.0, env_coeffs=[38.0], u_peak=0.5, sig_l=0.35, sig_r=0.35, dir_blend=0.0),
    )
    s_cut = StrokeSpec(
        id="negative_cut",
        pen_id="default",
        polarity="cutout",
        intrinsic_spine=intrinsic_curve_to_spine_spec(cv_hole),
        continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=2.0, env_coeffs=[12.0], u_peak=0.5, sig_l=0.3, sig_r=0.3, dir_blend=0.0),
    )
    doc_solid = DeplumeDocument(canvas=CanvasSpec(width=200, height=180), pens=[pen], strokes=[s_ink])
    doc_carved = DeplumeDocument(canvas=CanvasSpec(width=200, height=180), pens=[pen], strokes=[s_ink, s_cut])

    svg_opaque = document_to_svg(doc_carved)
    assert 'data-polarity="cutout"' in svg_opaque
    svg_transparent = document_to_svg(doc_carved, background="none")
    assert "<mask" in svg_transparent and 'data-polarity="cutout"' in svg_transparent
    a_solid = render_document_alpha(doc_solid)
    a_carved = render_document_alpha(doc_carved)
    assert float(a_carved.sum()) < float(a_solid.sum()) - 300.0
    # Center of cutout stroke should be carved down near zero ink!
    assert float(a_carved[83, 100]) < 0.15


def test_cutout_z_order_sandwich_and_transparent_rgb_rasterization() -> None:
    """A 3-layer ink (z=0) -> cutout (z=1) -> ink (z=2) sandwich must keep z=2 ink visible
    in both opaque rendering and layered SVG <mask> transparent export, and render_document_rgb
    with background='none' must still carve cutouts."""
    from deplume import (
        ContinuousWidthSpec,
        compose_intrinsic_curve_from_guides,
        intrinsic_curve_to_spine_spec,
        render_document_rgb,
    )

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=60.0)
    cv = compose_intrinsic_curve_from_guides([(30.0, 90.0), (100.0, 90.0), (170.0, 90.0)], n_coeffs=5)
    sp = intrinsic_curve_to_spine_spec(cv)
    s_base = StrokeSpec(
        id="base_ink", pen_id="default", polarity="ink", z_order=0, intrinsic_spine=sp,
        continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=40.0, env_coeffs=[0.0], dir_blend=0.0),
    )
    s_cut = StrokeSpec(
        id="mid_cut", pen_id="default", polarity="cutout", z_order=1, intrinsic_spine=sp,
        continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=22.0, env_coeffs=[0.0], dir_blend=0.0),
    )
    s_top = StrokeSpec(
        id="top_vein", pen_id="default", polarity="ink", z_order=2, intrinsic_spine=sp,
        continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=5.0, env_coeffs=[0.0], dir_blend=0.0),
    )
    doc = DeplumeDocument(canvas=CanvasSpec(width=200, height=180, background="#ffffff", ink_color="#000000"), pens=[pen], strokes=[s_top, s_cut, s_base])

    # Opaque raster: center (y=90) is ink from top_vein, ring at y=83 is cutout (white), outer at y=74 is base_ink!
    alpha = render_document_alpha(doc)
    assert float(alpha[90, 100]) > 0.85, "z=2 top_vein must remain visible above z=1 cutout"
    assert float(alpha[83, 100]) < 0.15, "z=1 cutout ring must carve base_ink"
    assert float(alpha[74, 100]) > 0.85, "z=0 base_ink outer rim must remain visible"

    # Transparent SVG: top_vein MUST appear OUTSIDE </g> of the cutout mask, and debug spines unmasked!
    svg_tr = document_to_svg(doc, background="none", show_spines=True)
    assert svg_tr.count("<mask ") == 1
    assert 'id="deplume-cutout-' in svg_tr
    assert svg_tr.index('id="base_ink"') < svg_tr.index("</g>") < svg_tr.index('id="top_vein"')

    # render_document_rgb with background="none" must still carve cutouts under CairoSVG
    rgb_tr = render_document_rgb(doc, background="none")
    assert int(rgb_tr[83, 100, 0]) > 220, "Cutout ring must be carved in render_document_rgb(background='none')"
    assert int(rgb_tr[90, 100, 0]) < 40, "Top ink vein must remain dark in render_document_rgb(background='none')"


def test_apply_variation_pivot_and_loop_count_on_mixed_intrinsic_and_hobby() -> None:
    """apply_variation must transform intrinsic_spine (x0, y0) identically to Hobby knots around
    the shared pivot, respect protected_groups, and scale compact_loop_train loop_count."""
    from deplume import (
        CompactLoopTrainCurvatureParams,
        ContinuousWidthSpec,
        apply_variation,
        compact_loop_train_to_spine_spec,
        compose_intrinsic_curve_from_guides,
        edit_stroke,
        evaluate_intrinsic_spine_spec,
        intrinsic_curve_to_spine_spec,
    )

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.0, max_width=12.0)
    cv = compose_intrinsic_curve_from_guides([(100.0, 100.0), (150.0, 100.0), (200.0, 100.0)], n_coeffs=4)
    st_int = StrokeSpec(
        id="int_bar", group="ornament", pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(cv),
        continuous_width=ContinuousWidthSpec(regime="hairline", w_hair=2.0),
    )
    st_hob = StrokeSpec(
        id="hob_bar", group="ornament", pen_id="default",
        knots=[KnotSpec(x=100.0, y=100.0), KnotSpec(x=150.0, y=100.0), KnotSpec(x=200.0, y=100.0)],
    )
    st_prot = StrokeSpec(
        id="locked_letter", group="lettering", pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(cv),
        continuous_width=ContinuousWidthSpec(regime="hairline", w_hair=2.0),
    )
    doc = DeplumeDocument(
        canvas=CanvasSpec(width=400, height=400),
        pens=[pen],
        strokes=[st_int, st_hob, st_prot],
        protected_groups=["lettering"],
    )
    doc_unprot = doc.model_copy(deep=True)
    doc_unprot.protected_groups = []
    rot = apply_variation(doc_unprot, rotation_deg=90.0)
    s_i = next(s for s in rot.strokes if s.id == "int_bar")
    s_h = next(s for s in rot.strokes if s.id == "hob_bar")
    assert s_i.intrinsic_spine is not None
    assert abs(s_i.intrinsic_spine.x0 - s_h.knots[0].x) < 1e-4
    assert abs(s_i.intrinsic_spine.y0 - s_h.knots[0].y) < 1e-4

    var_prot = apply_variation(doc, rotation_deg=35.0, sweep_scale=1.25, pressure_scale=1.4)
    p_orig = next(s for s in doc.strokes if s.id == "locked_letter")
    p_after = next(s for s in var_prot.strokes if s.id == "locked_letter")
    assert p_orig.model_dump() == p_after.model_dump()

    lp = CompactLoopTrainCurvatureParams(
        x0=60.0, y0=120.0, theta0=0.0, length=480.0, n_loops=6.0,
        handedness=-1, phase_offset=0.0, wave_cos=[], wave_sin=[],
        bridge_offset=0.0, scale_poly=[0.0], carrier_kappa=[0.0],
        wave_kind="von_mises", vm_base=0.2, vm_c_r=3.0, vm_beta_r=14.0,
        vm_phi_r=0.0, vm_c_l=2.5, vm_beta_l=14.0, vm_phi_l=3.6,
    )
    st_lp = StrokeSpec(
        id="loops", group="ornament", pen_id="default",
        intrinsic_spine=compact_loop_train_to_spine_spec(lp),
        continuous_width=ContinuousWidthSpec(regime="hairline", w_hair=1.5),
    )
    doc_lp = DeplumeDocument(canvas=CanvasSpec(width=400, height=240), pens=[pen], strokes=[st_lp])
    doc_lp_9 = apply_variation(doc_lp, loop_count=9)
    assert doc_lp_9.strokes[0].intrinsic_spine is not None
    assert abs(doc_lp_9.strokes[0].intrinsic_spine.n_loops - 9.0) < 1e-4
    assert abs(doc_lp_9.strokes[0].intrinsic_spine.length - 720.0) < 1e-3
    assert evaluate_intrinsic_spine_spec(doc_lp_9.strokes[0].intrinsic_spine)["xy"].shape[0] >= 480
    doc_deleted = edit_stroke(doc_lp, "loops", delete=True)
    assert len(doc_deleted.strokes) == 0


def test_intrinsic_json_roundtrip_validation_and_public_api_parity() -> None:
    """Verify full JSON round-trip of all 3 intrinsic spine kinds + 3 width regimes, input validation
    guards, guide_tangents_deg[0] handling, determinism, and __init__.__all__ parity."""
    import pytest
    import deplume
    from deplume import (
        CompactLoopTrainCurvatureParams,
        CompactWhorlCurvatureParams,
        ContinuousWidthSpec,
        IntrinsicSpineSpec,
        compact_loop_train_to_document,
        compact_whorl_to_document,
        compose_intrinsic_curve_from_guides,
        evaluate_continuous_width_spec,
        evaluate_intrinsic_spine_spec,
        intrinsic_curve_to_spine_spec,
    )

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.5, max_width=14.0)
    cv_line = compose_intrinsic_curve_from_guides([(20.0, 40.0), (140.0, 40.0)], guide_tangents_deg={0: 0.0, 1: 0.0}, n_coeffs=4)
    ev_line = integrate_intrinsic_curve(cv_line, n_samples=100)
    assert float(np.max(np.abs(ev_line["xy"][:, 1] - 40.0))) < 0.2

    d_whorl = compact_whorl_to_document(
        CompactWhorlCurvatureParams(
            x0=100.0, y0=100.0, theta0=0.2, length=320.0, handedness=-1,
            a0=1.8, a1=1.0, a2=0.0, amp1_0=0.0, amp1_1=0.0, phi1=0.0,
            amp2_0=0.4, amp2_1=0.0, phi2=0.0, omega2=0.0,
        ),
        CanvasSpec(width=240, height=240),
        terminal_length=0.05,
    )
    assert abs(d_whorl.strokes[0].start_terminal.taper_fraction - 0.05) < 1e-6
    assert abs(d_whorl.pens[0].hairline_width - 0.35) < 1e-6

    d_loop = compact_loop_train_to_document(
        CompactLoopTrainCurvatureParams(
            x0=40.0, y0=120.0, theta0=0.0, length=420.0, n_loops=5.0,
            handedness=-1, phase_offset=0.0, wave_cos=[], wave_sin=[],
            bridge_offset=0.0, scale_poly=[0.0], carrier_kappa=[0.0],
            wave_kind="von_mises", vm_base=0.2, vm_c_r=3.0, vm_beta_r=14.0,
            vm_phi_r=0.0, vm_c_l=2.5, vm_beta_l=14.0, vm_phi_l=3.6,
        ),
        CanvasSpec(width=320, height=240),
        terminal_length=0.04,
    )
    assert abs(d_loop.strokes[0].start_terminal.taper_fraction - 0.04) < 1e-6

    combo = DeplumeDocument(
        canvas=CanvasSpec(width=320, height=240),
        pens=[pen],
        strokes=[
            StrokeSpec(
                id="s_bspline", pen_id="default",
                intrinsic_spine=intrinsic_curve_to_spine_spec(cv_line),
                continuous_width=ContinuousWidthSpec(regime="open_envelope", w_hair=1.2, env_coeffs=[8.0]),
            ),
            d_whorl.strokes[0].model_copy(update={"id": "s_whorl", "continuous_width": ContinuousWidthSpec(regime="cyclic_nib", w_hair=1.1, env_coeffs=[5.0])}),
            d_loop.strokes[0].model_copy(update={"id": "s_loop", "polarity": "cutout", "continuous_width": ContinuousWidthSpec(regime="hairline", w_hair=1.5)}),
        ],
    )
    combo_rt = DeplumeDocument.model_validate_json(combo.to_json())
    assert combo_rt.model_dump() == combo.model_dump()
    assert np.allclose(render_document_alpha(combo), render_document_alpha(combo_rt), atol=1e-6)

    with pytest.raises(ValueError):
        evaluate_intrinsic_spine_spec(IntrinsicSpineSpec(kind="bspline_kappa", coeffs=[]))
    with pytest.raises(ValueError):
        evaluate_intrinsic_spine_spec(IntrinsicSpineSpec(kind="bspline_kappa", coeffs=[0.0, float("nan"), 0.0, 0.0]))
    with pytest.raises(ValueError):
        evaluate_continuous_width_spec(
            ContinuousWidthSpec(regime="open_envelope", w_hair=1.0, env_coeffs=[float("nan")]),
            np.linspace(0.0, 1.0, 10), np.zeros(10), np.zeros(10),
        )
    ev_min = evaluate_intrinsic_spine_spec(intrinsic_curve_to_spine_spec(cv_line), n_samples=1)
    assert len(ev_min["u"]) == 2

    cv_a = compose_intrinsic_curve_from_guides([(0.0, 0.0), (50.0, -30.0), (110.0, 10.0)], guide_tangents_deg={0: -35.0}, n_coeffs=6)
    cv_b = compose_intrinsic_curve_from_guides([(0.0, 0.0), (50.0, -30.0), (110.0, 10.0)], guide_tangents_deg={0: -35.0}, n_coeffs=6)
    assert cv_a.coeffs == cv_b.coeffs and cv_a.theta0 == cv_b.theta0 and cv_a.length == cv_b.length

    exported = set(deplume.__all__)
    for name in exported:
        assert hasattr(deplume, name), f"{name} listed in deplume.__all__ but missing from module"
    public_attrs = {
        k for k, v in vars(deplume).items()
        if not k.startswith("_") and getattr(v, "__module__", "").startswith("deplume.")
    }
    missing = public_attrs - exported
    assert not missing, f"Public symbols missing from deplume.__all__: {sorted(missing)}"




