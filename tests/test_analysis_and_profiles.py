"""Synthetic tests for generic kinematic analysis, style profile fitting, constraint checking, and synthesis."""

from __future__ import annotations

import math
from pathlib import Path

from deplume import (
    CanvasSpec,
    DeplumeDocument,
    KnotSpec,
    PenSpec,
    StrokeSpec,
    StyleProfile,
    WidthSample,
    apply_profile_nib_dynamics,
    build_profile_pen,
    build_specimen,
    check_profile_constraints,
    document_to_svg,
    fit_style_profile,
    fit_unconstrained_spline_baseline,
    generate_carrier_trajectory,
    load_style_profile,
    measure_document_constraints,
    measure_stroke_kinematics,
    regenerate_motif_with_profile,
    render_document_alpha,
    synthesize_feather_fan_from_profile,
    synthesize_loop_train_from_profile,
    synthesize_nested_whorl_from_profile,
    synthesize_sweep_from_profile,
)


def test_scale_and_direction_invariance_of_kinematics():
    """Scale-normalized curvature and asymmetry-curvature coupling must be invariant to scale and reversal."""
    pen = PenSpec(kind="variable_width")
    knots = [
        KnotSpec(x=100.0, y=220.0),
        KnotSpec(x=210.0, y=120.0),
        KnotSpec(x=340.0, y=260.0),
        KnotSpec(x=460.0, y=160.0),
    ]
    # Asymmetric width profile coupled to bend side
    wp = [
        WidthSample(u=0.0, wl=0.6, wr=0.6),
        WidthSample(u=0.25, wl=3.2, wr=1.8),
        WidthSample(u=0.50, wl=2.0, wr=2.0),
        WidthSample(u=0.75, wl=1.6, wr=3.4),
        WidthSample(u=1.0, wl=0.6, wr=0.6),
    ]
    from deplume import TerminalSpec

    flat = TerminalSpec(kind="flat")
    st1 = StrokeSpec(id="s1", knots=knots, width_profile=wp, start_terminal=flat, end_terminal=flat)
    # 2x uniformly scaled version
    st2 = StrokeSpec(
        id="s2",
        knots=[KnotSpec(x=k.x * 2.0, y=k.y * 2.0) for k in knots],
        width_profile=[WidthSample(u=w.u, wl=w.wl * 2.0, wr=w.wr * 2.0) for w in wp],
        start_terminal=flat,
        end_terminal=flat,
    )
    # Reversed traversal version (u -> 1-u and left/right half-widths swapped!)
    st_rev = StrokeSpec(
        id="s_rev",
        knots=list(reversed(knots)),
        width_profile=[WidthSample(u=round(1.0 - w.u, 6), wl=w.wr, wr=w.wl) for w in reversed(wp)],
        start_terminal=flat,
        end_terminal=flat,
    )

    k1 = measure_stroke_kinematics(st1, pen)
    k2 = measure_stroke_kinematics(st2, pen)
    kr = measure_stroke_kinematics(st_rev, pen)
    assert k1 is not None and k2 is not None and kr is not None

    # Exact scale invariance of dimensionless curvature, derivative, turning angle, and contrast
    assert abs(k1.kappa_norm_rms - k2.kappa_norm_rms) < 0.05
    assert abs(k1.dkappa_norm_rms - k2.dkappa_norm_rms) < 0.25
    assert abs(k1.total_turning_deg - k2.total_turning_deg) < 1.0
    assert k1.inflection_count == k2.inflection_count >= 1
    assert abs(k1.width_contrast_ratio - k2.width_contrast_ratio) < 0.05

    # Exact direction invariance of total turning, |kappa|, and asymmetry-vs-signed-curvature correlation
    assert abs(k1.total_turning_deg - kr.total_turning_deg) < 1.0
    assert abs(k1.kappa_norm_rms - kr.kappa_norm_rms) < 0.05
    assert abs(k1.asymmetry_curvature_corr - kr.asymmetry_curvature_corr) < 0.06


def test_fit_save_load_and_check_synthetic_style_profile(tmp_path: Path):
    """Fit a StyleProfile on synthetic specimens, round-trip JSON, and validate constraint checking."""
    lt_doc = build_specimen("elliptical_loop_train")
    ff_doc = build_specimen("feather_plume_fan")
    bird_doc = build_specimen("ornamental_bird_flourish")

    # Verify measurement operator works cleanly on arbitrary documents
    m_lt = measure_document_constraints(lt_doc, motif_kind="loop_train")
    assert m_lt["stroke_count_measured"] >= 5
    assert len(m_lt["loop_trains"]) >= 1
    assert m_lt["nib_coupling"]["sample_count"] > 50

    profile = fit_style_profile(
        [
            ("syn_lt", lt_doc, "loop_train"),
            ("syn_ff", ff_doc, "feather_fan"),
            ("syn_mixed", bird_doc, "mixed"),
        ],
        name="synthetic_test_style",
        description="Unit test profile fitted on synthetic specimens",
    )
    assert profile.schema_version == "deplume.style_profile.v1"
    assert profile.loop_train.sample_trains >= 1
    assert profile.feather_fan.sample_fans >= 1
    assert profile.nested_whorl.sample_whorls >= 1
    assert profile.nib_dynamics.width_vs_nib_angle.pearson_r > 0.15

    # Round-trip JSON persistence
    p_path = tmp_path / "test.style.json"
    profile.save(p_path)
    loaded = load_style_profile(p_path)
    assert isinstance(loaded, StyleProfile)
    assert loaded.name == "synthetic_test_style"
    assert math.isclose(loaded.nib_dynamics.nib_angle_deg.median, profile.nib_dynamics.nib_angle_deg.median)

    # Profile-constrained novel transfer synthesis on completely different parametric trajectories
    pen = build_profile_pen(loaded, scale_px=150.0)
    carrier = generate_carrier_trajectory("s_curve", origin=(120.0, 260.0), span=420.0, amplitude=75.0, rotation_deg=-10.0)
    _, loop_sts = synthesize_loop_train_from_profile(carrier, loaded, loop_count=7, pen_id=pen.id)
    _, whorl_sts = synthesize_nested_whorl_from_profile((300.0, 260.0), 85.0, loaded, count=4, pen_id=pen.id)
    anchor = generate_carrier_trajectory("c_arch", origin=(180.0, 320.0), span=110.0, amplitude=20.0, n_knots=3)
    _, fan_sts = synthesize_feather_fan_from_profile(anchor, loaded, count=6, base_length=150.0, pen_id=pen.id)
    sweep_st = synthesize_sweep_from_profile(carrier, loaded, pen_id=pen.id)

    synth_doc = DeplumeDocument(
        name="synthetic_transfer_test",
        canvas=CanvasSpec(width=700, height=500),
        pens=[pen],
        strokes=[sweep_st, *loop_sts, *whorl_sts, *fan_sts],
    )
    svg = document_to_svg(synth_doc)
    assert "<svg" in svg and len(synth_doc.strokes) == 1 + 7 + 4 + 6
    alpha = render_document_alpha(synth_doc, width=350, height=250)
    assert float(alpha.max()) > 0.8 and float(alpha.mean()) > 0.01

    report = check_profile_constraints(synth_doc, loaded)
    assert report.overall_score >= 0.70
    assert report.stroke_count >= 15


def test_heldout_regeneration_and_unconstrained_baseline():
    """Verify generic regeneration and unconstrained baseline operators on synthetic motifs."""
    lt_doc = build_specimen("elliptical_loop_train")
    ff_doc = build_specimen("feather_plume_fan")
    profile = fit_style_profile([("lt", lt_doc, "loop_train"), ("ff", ff_doc, "feather_fan")], name="syn_p")

    regen = regenerate_motif_with_profile(lt_doc, profile, motif_kind="loop_train")
    base = fit_unconstrained_spline_baseline(lt_doc, knots_per_stroke=4)
    assert len(regen.strokes) >= 3
    assert len(base.strokes) >= 3

    rep_regen = check_profile_constraints(regen, profile, motif_kind="loop_train")
    rep_base = check_profile_constraints(base, profile, motif_kind="loop_train")
    # Profile-constrained regeneration must maintain higher nib/style conformance than uniform-width spline baseline
    assert rep_regen.overall_score > rep_base.overall_score


def test_continuous_spiral_whorl_detection():
    """Multi-turn continuous spiral whorls must segment into per-turn nested ovals automatically."""
    from deplume import NestedWhorlRule, measure_nested_whorl_metrics

    doc = DeplumeDocument(
        name="synthetic_continuous_spiral",
        canvas=CanvasSpec(width=500, height=400),
        rules=[
            NestedWhorlRule(
                id="sp_whorl",
                cx=250.0,
                cy=200.0,
                count=3,
                rx_outer=110.0,
                ry_outer=68.0,
                scale_step=0.72,
                drift_x=5.0,
                drift_y=-3.0,
                rotation_deg=-14.0,
                continuous_spiral=True,
            )
        ],
    )
    # Materialize into explicit strokes (simulating recovery of one unbroken spiral trajectory)
    from deplume import materialize_strokes

    mat_doc = DeplumeDocument(
        name="synthetic_continuous_spiral_mat",
        canvas=doc.canvas,
        pens=doc.pens,
        strokes=materialize_strokes(doc),
    )
    whs = measure_nested_whorl_metrics(mat_doc)
    assert len(whs) >= 1
    assert whs[0]["ring_count"] >= 2
    assert 0.55 <= whs[0]["scale_step"] <= 0.88
    assert 0.60 <= whs[0]["eccentricity_mean"] <= 0.90

