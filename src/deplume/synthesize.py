"""Generic profile-constrained procedural synthesis, transfer, and baseline comparison.

Generates novel, fully editable variable-width strokes and multi-motif compositions
governed by any ``StyleProfile`` (``deplume.style_profile.v1``). Reuses ``deplume``'s
Hobby G2 spline solver, procedural rules, and variable-width stroke expander without
hardcoding any specimen-specific geometry or constants.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from .analysis import (
    _detect_loops_broad,
    measure_feather_fan_metrics,
    measure_loop_train_metrics,
    measure_nested_whorl_metrics,
    sample_stroke_kinematics,
)
from .geometry import sample_spine_uniform, solve_hobby_spline
from .procedural import (
    evaluate_feather_fan,
    evaluate_loop_train,
    evaluate_nested_whorl,
    materialize_strokes,
)
from .schema import (
    CanvasSpec,
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
    NestedWhorlRule,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)
from .stroke import expand_stroke
from .style_profile import StyleProfile


CarrierKind = Literal["s_curve", "c_arch", "spiral_arc", "wave", "diagonal_flourish", "crescent"]


def build_profile_pen(
    profile: StyleProfile,
    *,
    scale_px: float = 140.0,
    pen_id: str = "profile_flex",
) -> PenSpec:
    """Build a pointed-flex ``PenSpec`` parameterized directly by ``profile.nib_dynamics``."""
    nd = profile.nib_dynamics
    hair = float(np.clip(nd.hairline_over_length.median * scale_px, 0.7, 3.2))
    contrast = float(np.clip(nd.contrast_ratio.median, 1.8, 14.0))
    max_w = float(np.clip(hair * contrast, hair + 1.5, 22.0))
    dir_strength = float(np.clip(0.35 + 0.60 * max(nd.width_vs_nib_angle.pearson_r, 0.0), 0.30, 0.92))
    asym_mag = float(np.clip(nd.asymmetry_abs_mean.median, 0.0, 0.25))
    asym_sign = 1.0 if nd.asymmetry_vs_signed_kappa.intercept >= 0.0 else -1.0
    return PenSpec(
        id=pen_id,
        kind="pointed_flex",
        hairline_width=round(hair, 3),
        max_width=round(max_w, 3),
        nib_angle_deg=round(float(nd.swell_axis_deg), 2),
        directional_strength=round(dir_strength, 3),
        asymmetry=round(asym_sign * asym_mag * 0.5, 3),
    )


def generate_carrier_trajectory(
    kind: CarrierKind,
    *,
    origin: tuple[float, float] = (140.0, 300.0),
    span: float = 480.0,
    amplitude: float = 90.0,
    rotation_deg: float = 0.0,
    n_knots: int = 5,
) -> list[KnotSpec]:
    """Generate a clean parametric carrier curve without manual knot placement."""
    n = max(3, int(n_knots))
    ts = np.linspace(0.0, 1.0, n)
    ox, oy = origin
    if kind == "s_curve":
        xs = ts * span
        ys = amplitude * np.sin(2.0 * math.pi * ts)
    elif kind == "c_arch":
        xs = ts * span
        ys = -amplitude * np.sin(math.pi * ts)
    elif kind == "crescent":
        angs = np.linspace(-0.72 * math.pi, 0.22 * math.pi, n)
        r = 0.5 * span
        xs = r * (np.cos(angs) - math.cos(angs[0]))
        ys = r * 0.72 * (np.sin(angs) - np.sin(angs[0]))
    elif kind == "spiral_arc":
        angs = np.linspace(0.0, 1.35 * math.pi, n)
        rs = np.linspace(0.55 * span, 0.16 * span, n)
        xs = rs * np.cos(angs) - rs[0]
        ys = rs * np.sin(angs) * (amplitude / max(0.35 * span, 1.0))
    elif kind == "wave":
        xs = ts * span
        ys = amplitude * np.sin(2.5 * math.pi * ts) * (0.45 + 0.55 * np.sin(math.pi * ts))
    elif kind == "diagonal_flourish":
        xs = ts * span
        ys = -0.45 * span * ts + amplitude * np.sin(1.5 * math.pi * ts)
    else:
        raise ValueError(f"Unknown carrier kind: {kind}")

    th = math.radians(rotation_deg)
    ct, st = math.cos(th), math.sin(th)
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    knots: list[KnotSpec] = []
    for x, y in zip(xs, ys):
        dx, dy = float(x) - cx, float(y) - cy
        rx = ox + cx + dx * ct - dy * st
        ry = oy + cy + dx * st + dy * ct
        knots.append(KnotSpec(x=round(rx, 2), y=round(ry, 2), pressure=0.35))
    return knots


def constrain_carrier_curve(
    carrier_knots: Sequence[KnotSpec],
    profile: StyleProfile,
    *,
    max_iterations: int = 10,
) -> list[KnotSpec]:
    """Relax interior carrier knots if scale-normalized curvature/MVC violates ``profile.kinematics``."""
    knots = [k.model_copy() for k in carrier_knots]
    if len(knots) < 3:
        return knots

    pen = PenSpec(kind="variable_width")
    max_m = profile.kinematics.mahalanobis_q95 * 1.15
    max_mvc = profile.kinematics.log_mvc_energy.q90 + 0.45

    for _ in range(max_iterations):
        st = StrokeSpec(id="_carrier_check", knots=knots, closed=False)
        res = sample_stroke_kinematics(st, pen, n_samples=96)
        if res is None:
            break
        kin, _ = res
        md = profile.kinematics.mahalanobis_distance(kin.kappa_norm_rms, kin.dkappa_norm_rms)
        if md <= max_m and kin.log_mvc_energy <= max_mvc:
            break
        # Gentle Laplacian smoothing of interior knots while fixing endpoints
        updated = [knots[0].model_copy()]
        for i in range(1, len(knots) - 1):
            nk = knots[i].model_copy()
            nk.x = round(0.75 * knots[i].x + 0.125 * (knots[i - 1].x + knots[i + 1].x), 3)
            nk.y = round(0.75 * knots[i].y + 0.125 * (knots[i - 1].y + knots[i + 1].y), 3)
            updated.append(nk)
        updated.append(knots[-1].model_copy())
        knots = updated
    return knots


def apply_profile_nib_dynamics(
    stroke: StrokeSpec,
    profile: StyleProfile,
    *,
    base_scale_px: float = 140.0,
    emphasis: float = 1.0,
    n_width_samples: int = 28,
    envelope_mode: Literal["auto", "open_swell", "loop_cyclic"] = "auto",
) -> StrokeSpec:
    """Attach a decoupled editable ``width_profile`` governed by ``profile.nib_dynamics``.

    Couples local width and left/right asymmetric expansion directly to the stroke's
    tangent orientation ``theta(u)`` and scale-normalized curvature ``kappa_norm(u)``
    using the fitted two-factor width law and asymmetry-curvature regression.
    """
    nd = profile.nib_dynamics
    tmp_pen = PenSpec(kind="variable_width")
    res = sample_stroke_kinematics(stroke, tmp_pen, n_samples=96)
    if res is None:
        return stroke.model_copy(deep=True)
    kin, smp = res

    # Scale hairline proportionally to motif scale while keeping razor-sharp calligraphic hairlines
    eff_scale = max(40.0, 0.5 * base_scale_px + 0.5 * kin.length_px)
    hairline = float(np.clip(nd.hairline_over_length.q10 * eff_scale * 1.15, 0.72, 1.85))
    target_contrast = float(np.clip(max(nd.contrast_ratio.q90, nd.contrast_ratio.median * 1.55), 3.2, 9.5))
    max_contrast = float(np.clip(target_contrast * 1.45, 4.0, 12.5))
    nib_deg = float(nd.nib_angle_deg.median)
    gamma = float(nd.nib_exponent)
    law = nd.two_factor_width_law
    # Weight empirical two-factor regression proportionally to its actual explained variance R^2
    r2_weight = float(np.clip(law.r2_joint * 1.5, 0.0, 0.65))

    # Choose uniform sample points u in [0, 1] for C2 WidthSample profile
    us = np.linspace(0.0, 1.0, max(8, n_width_samples))
    idx = np.clip(np.round(us * (len(smp.u) - 1)).astype(int), 0, len(smp.u) - 1)

    is_open = (envelope_mode == "open_swell") or (envelope_mode == "auto" and not stroke.closed)
    peak_u = float(np.clip(nd.peak_width_u.median, 0.28, 0.68))
    fwhm = float(np.clip(nd.swell_fwhm_u.median, 0.25, 0.62))
    sigma_env = max(0.16, fwhm / 2.355)

    # Fitted asymmetry-vs-curvature slope (clamped to physically reasonable pen-tine range)
    asym_slope = float(np.clip(nd.asymmetry_vs_signed_kappa.slope, -0.025, 0.025))
    asym_base = float(np.clip(nd.asymmetry_vs_signed_kappa.intercept, -0.18, 0.18))

    wp_list: list[WidthSample] = []
    for u_val, i_s in zip(us, idx):
        th = float(smp.theta_rad[i_s])
        kn = float(smp.kappa_norm[i_s])
        # Predict directional pointed-flex swell modulated by fitted nib axis and exponent
        dir_f = abs(math.sin(th - math.radians(nib_deg))) ** gamma
        dir_ratio = 1.0 + (target_contrast - 1.0) * dir_f
        # Couple curvature modulation via fitted two-factor law (weighted by explained variance)
        w_ratio_law = law.predict_width_ratio(th, kn, nib_deg, gamma)
        combined_ratio = r2_weight * w_ratio_law + (1.0 - r2_weight) * dir_ratio
        combined_ratio = 1.0 + (combined_ratio - 1.0) * emphasis

        if is_open:
            # Macro pressure swell envelope + smooth hairline entry/exit fade
            env_gauss = math.exp(-0.5 * ((float(u_val) - peak_u) / max(sigma_env * 1.15, 0.16)) ** 2)
            env_ends = math.sin(math.pi * float(u_val)) ** 0.55
            macro_env = 0.18 * env_ends + 0.82 * env_gauss * env_ends
            combined_ratio = 1.0 + (combined_ratio - 1.0) * macro_env

        combined_ratio = float(np.clip(combined_ratio, 0.90, max_contrast))
        full_w = hairline * combined_ratio

        # Direction-invariant asymmetric expansion coupled to signed curvature
        asym = float(np.clip(asym_base + asym_slope * float(np.clip(kn, -15.0, 15.0)), -0.32, 0.32))
        wl = max(0.22, full_w * (0.5 + 0.5 * asym))
        wr = max(0.22, full_w * (0.5 - 0.5 * asym))
        wp_list.append(WidthSample(u=round(float(u_val), 5), wl=round(wl, 4), wr=round(wr, 4)))

    if stroke.closed and len(wp_list) >= 2:
        # Enforce exact periodic continuity on closed loops
        wl_avg = round(0.5 * (wp_list[0].wl + wp_list[-1].wl), 4)
        wr_avg = round(0.5 * (wp_list[0].wr + wp_list[-1].wr), 4)
        wp_list[0] = WidthSample(u=0.0, wl=wl_avg, wr=wr_avg)
        wp_list[-1] = WidthSample(u=1.0, wl=wl_avg, wr=wr_avg)

    out = stroke.model_copy(deep=True)
    out.width_profile = wp_list
    if not out.closed:
        tf_s = float(np.clip(nd.start_taper_fraction.median, 0.06, 0.26))
        tf_e = float(np.clip(nd.end_taper_fraction.median, 0.08, 0.30))
        tip_r = max(0.20, 0.38 * hairline)
        out.start_terminal = TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=round(tf_s, 3))
        out.end_terminal = TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=round(tf_e, 3))
    out.metadata = dict(out.metadata)
    out.metadata["styled_by_profile"] = profile.name
    return out


def synthesize_sweep_from_profile(
    carrier_knots: Sequence[KnotSpec],
    profile: StyleProfile,
    *,
    stroke_id: str = "sweep_00",
    group: str = "sweep",
    pen_id: str = "profile_flex",
    emphasis: float = 1.25,
    base_scale_px: float = 180.0,
) -> StrokeSpec:
    """Synthesize a single profile-constrained calligraphic sweep stroke."""
    safe_knots = constrain_carrier_curve(carrier_knots, profile)
    raw = StrokeSpec(id=stroke_id, group=group, pen_id=pen_id, knots=safe_knots, closed=False)
    return apply_profile_nib_dynamics(raw, profile, base_scale_px=base_scale_px, emphasis=emphasis, envelope_mode="open_swell")


def synthesize_loop_train_from_profile(
    carrier_knots: Sequence[KnotSpec],
    profile: StyleProfile,
    *,
    rule_id: str = "prof_loops",
    group: str = "loops",
    pen_id: str = "profile_flex",
    loop_count: int = 9,
    sweep_scale: float = 1.0,
    rotation_deg: float = 0.0,
    continuous_coil: bool = False,
    emphasis: float = 1.0,
) -> tuple[LoopTrainRule, list[StrokeSpec]]:
    """Synthesize a loop train or continuous coil governed by ``profile.loop_train`` & ``profile.nib_dynamics``."""
    safe_knots = constrain_carrier_curve(carrier_knots, profile)
    segs = solve_hobby_spline(safe_knots, closed=False)
    _, _, s_arc = sample_spine_uniform(segs, n_samples=96)
    carrier_len = max(float(s_arc[-1]) if len(s_arc) else 100.0, 20.0)

    lt = profile.loop_train
    n = max(2, int(loop_count))
    pitch_over_rx = float(np.clip(lt.pitch_over_rx.median, 0.45, 2.2))
    aspect = float(np.clip(lt.aspect_ratio.median, 1.15, 3.2))
    decay = float(np.clip(lt.growth_decay_step.median, 0.78, 1.08))
    tilt_deg = float(lt.relative_tilt_deg.median)
    phase_deg = float(lt.pressure_phase_deg.median)

    # Derive mean major radius rx directly from carrier length, loop count, and profile's pitch/rx law!
    pitch = (carrier_len * 0.92) / max(n - 1, 1)
    mean_rx = float(np.clip(pitch / max(pitch_over_rx, 0.25), 7.0, 95.0))
    total_ratio = float(np.clip(decay ** max(n - 1, 1), 0.35, 1.85))
    rx_start = (2.0 * mean_rx) / (1.0 + total_ratio)
    rx_end = rx_start * total_ratio
    ry_start = rx_start / aspect
    ry_end = rx_end / aspect

    rule = LoopTrainRule(
        id=rule_id,
        group=group,
        pen_id=pen_id,
        carrier_knots=safe_knots,
        loop_count=n,
        spacing=1.0,
        start_u=0.04,
        end_u=0.96,
        rx_start=round(rx_start, 2),
        rx_end=round(rx_end, 2),
        ry_start=round(ry_start, 2),
        ry_end=round(ry_end, 2),
        tilt_deg=round(tilt_deg, 2),
        tilt_end_deg=round(tilt_deg, 2),
        follow_tangent=True,
        continuous_coil=continuous_coil,
        pressure=0.65,
        pressure_phase_deg=round(phase_deg, 1),
        sweep_scale=sweep_scale,
        rotation_deg=rotation_deg,
    )
    raw_strokes = evaluate_loop_train(rule)
    styled = [
        apply_profile_nib_dynamics(
            st,
            profile,
            base_scale_px=max(80.0, mean_rx * 4.5),
            emphasis=emphasis * (1.0 - 0.18 * (idx / max(len(raw_strokes) - 1, 1))),
            envelope_mode="loop_cyclic" if st.closed else "open_swell",
        )
        for idx, st in enumerate(raw_strokes)
    ]
    return rule, styled


def synthesize_nested_whorl_from_profile(
    center: tuple[float, float],
    rx_outer: float,
    profile: StyleProfile,
    *,
    rule_id: str = "prof_whorl",
    group: str = "whorl",
    pen_id: str = "profile_flex",
    count: int = 4,
    rotation_deg: float = -12.0,
    continuous_spiral: bool = False,
    emphasis: float = 1.15,
) -> tuple[NestedWhorlRule, list[StrokeSpec]]:
    """Synthesize a nested oval whorl or spiral constrained by ``profile.nested_whorl``."""
    wh = profile.nested_whorl
    aspect = float(np.clip(wh.aspect_ratio.median, 1.15, 2.8))
    scale_step = float(np.clip(wh.scale_step.median, 0.58, 0.88))
    ry_outer = rx_outer / aspect
    dx = float(np.clip(wh.drift_x_over_rx.median, -0.22, 0.22)) * rx_outer
    dy = float(np.clip(wh.drift_y_over_rx.median, -0.22, 0.22)) * rx_outer
    w_decay = float(np.clip(wh.width_decay_step.median, 0.72, 1.05))

    rule = NestedWhorlRule(
        id=rule_id,
        group=group,
        pen_id=pen_id,
        cx=round(center[0], 2),
        cy=round(center[1], 2),
        count=max(2, int(count)),
        rx_outer=round(rx_outer, 2),
        ry_outer=round(ry_outer, 2),
        scale_step=round(scale_step, 4),
        drift_x=round(dx, 2),
        drift_y=round(dy, 2),
        rotation_deg=round(rotation_deg, 2),
        pressure=0.72,
        pressure_angle_deg=round(float(wh.pressure_phase_deg.median), 1),
        continuous_spiral=continuous_spiral,
    )
    raw_strokes = evaluate_nested_whorl(rule)
    styled = [
        apply_profile_nib_dynamics(
            st,
            profile,
            base_scale_px=max(90.0, rx_outer * 2.2),
            emphasis=emphasis * (w_decay**idx),
            envelope_mode="loop_cyclic" if st.closed else "open_swell",
        )
        for idx, st in enumerate(raw_strokes)
    ]
    return rule, styled


def synthesize_feather_fan_from_profile(
    anchor_knots: Sequence[KnotSpec],
    profile: StyleProfile,
    *,
    rule_id: str = "prof_fan",
    group: str = "feathers",
    pen_id: str = "profile_flex",
    count: int = 7,
    base_length: float = 165.0,
    base_angle_deg: float = -10.0,
    arch_sign: float = 1.0,
    sweep_scale: float = 1.0,
    rotation_deg: float = 0.0,
    emphasis: float = 1.2,
) -> tuple[FeatherFanRule, list[StrokeSpec]]:
    """Synthesize a graded feather-plume fan constrained by ``profile.feather_fan``."""
    ff = profile.feather_fan
    n = max(2, int(count))
    div_step = float(np.clip(abs(ff.divergence_deg_per_stroke.median), 2.5, 14.0))
    total_spread = min(float(np.clip(div_step * (n - 1), 12.0, 68.0)), max(ff.total_spread_deg.q90 * 1.15, 36.0))
    ang_start = base_angle_deg - 0.5 * total_spread
    ang_end = base_angle_deg + 0.5 * total_spread

    len_step = float(np.clip(ff.length_step_ratio.median, 0.88, 1.16))
    len_ratio_tot = float(np.clip(len_step ** max(n - 1, 1), 0.55, 1.85))
    len_start = (2.0 * base_length) / (1.0 + len_ratio_tot)
    len_end = len_start * len_ratio_tot

    # Coupled arch-from-length law
    arch_ratio = float(np.clip(ff.arch_over_length.median, 0.08, 0.34))
    sgn = 1.0 if arch_sign >= 0 else -1.0
    arch_start = sgn * len_start * arch_ratio
    arch_end = sgn * len_end * arch_ratio

    peak_u = float(np.clip(ff.peak_width_u.median, 0.25, 0.65))
    rule = FeatherFanRule(
        id=rule_id,
        group=group,
        pen_id=pen_id,
        anchor_knots=list(anchor_knots),
        count=n,
        spacing=1.0,
        length_start=round(len_start, 2),
        length_end=round(len_end, 2),
        angle_start_deg=round(ang_start, 2),
        angle_end_deg=round(ang_end, 2),
        arch_start=round(arch_start, 2),
        arch_end=round(arch_end, 2),
        pressure=0.75,
        pressure_pos=round(peak_u, 3),
        sweep_scale=sweep_scale,
        rotation_deg=rotation_deg,
    )
    raw_strokes = evaluate_feather_fan(rule)
    styled = [
        apply_profile_nib_dynamics(
            st,
            profile,
            base_scale_px=max(100.0, base_length),
            emphasis=emphasis * (0.85 + 0.30 * math.sin(math.pi * (0.15 + 0.7 * (idx / max(len(raw_strokes) - 1, 1))))),
            envelope_mode="open_swell",
        )
        for idx, st in enumerate(raw_strokes)
    ]
    return rule, styled


def fit_unconstrained_spline_baseline(
    doc: DeplumeDocument,
    *,
    knots_per_stroke: int = 4,
) -> DeplumeDocument:
    """Unconstrained low-knot cubic/Hobby spline baseline with uniform median width (no style profile).

    Used as a controlled baseline in held-out motif validation: fits each stroke's spine
    independently using uniformly spaced knots and constant stroke width, without nib-axis
    or motif-family constraints.
    """
    pens = doc.pen_map()
    mat_strokes = materialize_strokes(doc)
    out_strokes: list[StrokeSpec] = []
    for st in mat_strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=17)
        if len(exp.spine_pts) < 6 or float(exp.arc_s[-1]) < 8.0:
            continue
        tot = float(exp.arc_s[-1])
        k_n = max(3, min(knots_per_stroke, len(st.knots)))
        s_q = np.linspace(0.0, tot, k_n + (1 if st.closed else 0))
        if st.closed:
            s_q = s_q[:-1]
        xs = np.interp(s_q, exp.arc_s, exp.spine_pts.real)
        ys = np.interp(s_q, exp.arc_s, exp.spine_pts.imag)
        med_w = float(np.median(exp.half_widths_l + exp.half_widths_r))
        half = max(0.35, 0.5 * med_w)
        knots = [KnotSpec(x=round(float(x), 2), y=round(float(y), 2), pressure=round(med_w, 3)) for x, y in zip(xs, ys)]
        out_strokes.append(
            StrokeSpec(
                id=f"unconstrained_{st.id}",
                group="unconstrained_baseline",
                pen_id="flat_unconstrained",
                knots=knots,
                closed=st.closed,
                width_profile=[WidthSample(u=0.0, wl=half, wr=half), WidthSample(u=1.0, wl=half, wr=half)],
                start_terminal=TerminalSpec(kind="round", tip_radius=half, taper_fraction=0.0),
                end_terminal=TerminalSpec(kind="round", tip_radius=half, taper_fraction=0.0),
            )
        )
    return DeplumeDocument(
        name=f"{doc.name}_unconstrained_spline",
        description="Unconstrained per-stroke spline fit with uniform width (no style profile)",
        canvas=doc.canvas.model_copy(),
        pens=[PenSpec(id="flat_unconstrained", kind="variable_width")],
        strokes=out_strokes,
    )


def regenerate_motif_with_profile(
    doc: DeplumeDocument,
    profile: StyleProfile,
    *,
    motif_kind: str,
) -> DeplumeDocument:
    """Regenerate a held-out motif using ONLY its macro-scaffold + the fitted ``StyleProfile``.

    - For ``loop_train``: extracts only the macro carrier endpoints/midpoints & loop count,
      then lets ``profile`` determine loop aspect ratio, pitch/radius, tilt, taper, and nib dynamics.
    - For ``nested_whorl``: extracts only outer center, outer radius, orientation, and ring count,
      then lets ``profile`` determine aspect ratio, nesting scale step, center drift, and nib dynamics.
    - For ``feather_fan``: extracts only anchor span, mean length/direction, arch sign, and count,
      then lets ``profile`` determine fan divergence, length progression, arch-from-length, and nib dynamics.
    - For ``sweep`` / ``mixed``: extracts compact 4-knot macro spines, enforces kinematic constraints,
      and applies ``profile``'s coupled two-factor nib-kinematic width & asymmetry dynamics.
    """
    pen = build_profile_pen(profile, scale_px=max(doc.canvas.width, doc.canvas.height) * 0.45)
    strokes_out: list[StrokeSpec] = []
    rules_out = []

    if motif_kind == "nested_whorl":
        whs = measure_nested_whorl_metrics(doc)
        loops = _detect_loops_broad(doc)
        if whs:
            w0 = whs[0]
            # Find outer loop center directly from largest loop
            outer = max(loops, key=lambda l: l.rx) if loops else None
            cx = outer.cx if outer else doc.canvas.width * 0.5
            cy = outer.cy if outer else doc.canvas.height * 0.5
            rx_outer = float(w0["rx_outer_px"])
            rot_deg = float(w0["rotation_deg"])
            count = max(2, int(w0["ring_count"]))
            rule, sts = synthesize_nested_whorl_from_profile(
                (cx, cy), rx_outer, profile, count=count, rotation_deg=rot_deg, pen_id=pen.id
            )
            rules_out.append(rule)
            strokes_out.extend(sts)
    elif motif_kind == "loop_train":
        lts = measure_loop_train_metrics(doc)
        loops = _detect_loops_broad(doc)
        if loops and len(loops) >= 3:
            pts = np.array([[lp.cx, lp.cy] for lp in loops], dtype=np.float64)
            centered = pts - pts.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            order = np.argsort(centered @ vt[0])
            seq = [loops[int(i)] for i in order]
            if seq[0].rx < seq[-1].rx:
                seq = list(reversed(seq))
            c_xy = np.array([[lp.cx, lp.cy] for lp in seq], dtype=np.float64)
            ds = np.hypot(np.diff(c_xy[:, 0]), np.diff(c_xy[:, 1]))
            s = np.concatenate([[0.0], np.cumsum(ds)])
            tot = max(float(s[-1]), 1.0)
            sk = np.linspace(0.0, tot, 3)
            ck = [
                KnotSpec(x=round(float(np.interp(v, s, c_xy[:, 0])), 2), y=round(float(np.interp(v, s, c_xy[:, 1])), 2))
                for v in sk
            ]
            # Infer target loop count from carrier length and profile pitch/radius law
            med_rx = float(np.median([lp.rx for lp in seq]))
            target_pitch = max(8.0, med_rx * float(np.clip(profile.loop_train.pitch_over_rx.median, 0.65, 1.55)))
            est_count = int(np.clip(round(tot / target_pitch) + 1, max(4, len(seq)), 14))
            rule, sts = synthesize_loop_train_from_profile(
                ck, profile, loop_count=est_count, pen_id=pen.id
            )
            rules_out.append(rule)
            strokes_out.extend(sts)
        elif lts:
            ck = [
                KnotSpec(x=doc.canvas.width * 0.15, y=doc.canvas.height * 0.75),
                KnotSpec(x=doc.canvas.width * 0.50, y=doc.canvas.height * 0.50),
                KnotSpec(x=doc.canvas.width * 0.85, y=doc.canvas.height * 0.25),
            ]
            rule, sts = synthesize_loop_train_from_profile(ck, profile, loop_count=int(lts[0]["loop_count"]), pen_id=pen.id)
            rules_out.append(rule)
            strokes_out.extend(sts)
    elif motif_kind == "feather_fan":
        ffs = measure_feather_fan_metrics(doc)
        mat = materialize_strokes(doc)
        pens_src = doc.pen_map()
        if ffs:
            ff0 = ffs[0]
            # Extract minimal macro anchor line & mean angle/arch sign from DOMINANT primary shaded plumes only
            raw_plumes = []
            for st in mat:
                if st.closed:
                    continue
                exp = expand_stroke(st, pens_src.get(st.pen_id, pens_src["default"]), samples_per_seg=13)
                if len(exp.spine_pts) < 6 or float(exp.arc_s[-1]) < 36.0:
                    continue
                pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
                fw = exp.half_widths_l + exp.half_widths_r
                if int(np.argmax(fw)) > len(fw) * 0.55:
                    pts = pts[::-1]
                ch = pts[-1] - pts[0]
                cl = float(np.linalg.norm(ch))
                if cl < 30.0 or cl / max(float(exp.arc_s[-1]), 1e-6) < 0.45:
                    continue
                nx, ny = -ch[1] / cl, ch[0] / cl
                rel = pts - pts[0]
                sa = rel[:, 0] * nx + rel[:, 1] * ny
                arch_v = float(sa[int(np.argmax(np.abs(sa)))])
                raw_plumes.append((float(exp.arc_s[-1]), float(np.percentile(fw, 95)), pts[0], math.atan2(ch[1], ch[0]), arch_v))
            if len(raw_plumes) >= 6:
                l_q50 = float(np.percentile([p[0] for p in raw_plumes], 50))
                w_q50 = float(np.percentile([p[1] for p in raw_plumes], 50))
                filt = [p for p in raw_plumes if p[0] >= l_q50 and p[1] >= w_q50]
                if len(filt) >= 3:
                    raw_plumes = filt
            if len(raw_plumes) >= 2:
                w_ang = np.array([p[0] * p[1] for p in raw_plumes], dtype=np.float64)
                angs = np.array([p[3] for p in raw_plumes], dtype=np.float64)
                mean_ang = math.atan2(float(np.sum(w_ang * np.sin(angs))), float(np.sum(w_ang * np.cos(angs))))
                from .geometry import wrap_pi

                sub_p = [p for p in raw_plumes if abs(math.degrees(wrap_pi(p[3] - mean_ang))) <= 50.0]
                if len(sub_p) >= 2:
                    raw_plumes = sub_p
                r_arr = np.asarray([p[2] for p in raw_plumes], dtype=np.float64)
                rc = r_arr - r_arr.mean(axis=0)
                _, _, vt = np.linalg.svd(rc, full_matrices=False)
                ord_r = np.argsort(rc @ vt[0])
                p_start, p_mid, p_end = r_arr[ord_r[0]], r_arr[ord_r[len(ord_r) // 2]], r_arr[ord_r[-1]]
                anchor = [
                    KnotSpec(x=round(float(p_start[0]), 2), y=round(float(p_start[1]), 2)),
                    KnotSpec(x=round(float(p_mid[0]), 2), y=round(float(p_mid[1]), 2)),
                    KnotSpec(x=round(float(p_end[0]), 2), y=round(float(p_end[1]), 2)),
                ]
                mean_ang_deg = math.degrees(mean_ang)
                arch_sgn = 1.0 if float(np.median([p[4] for p in raw_plumes])) >= 0 else -1.0
                base_len = float(np.median([p[0] for p in raw_plumes]))
                count_fan = int(np.clip(len(raw_plumes), 4, 12))
                rule, sts = synthesize_feather_fan_from_profile(
                    anchor,
                    profile,
                    count=count_fan,
                    base_length=base_len,
                    base_angle_deg=mean_ang_deg,
                    arch_sign=arch_sgn,
                    pen_id=pen.id,
                )
                rules_out.append(rule)
                strokes_out.extend(sts)

    # Fallback or sweep/terminal/interconnection motif: regenerate from compact macro spines + profile nib dynamics
    if not strokes_out:
        pens_src = doc.pen_map()
        for idx, st in enumerate(materialize_strokes(doc)):
            exp = expand_stroke(st, pens_src.get(st.pen_id, pens_src["default"]), samples_per_seg=17)
            if len(exp.spine_pts) < 6 or float(exp.arc_s[-1]) < 14.0:
                continue
            tot = float(exp.arc_s[-1])
            n_k = 6 if st.closed else min(5, max(3, int(round(tot / 45.0)) + 1))
            s_q = np.linspace(0.0, tot, n_k + (1 if st.closed else 0))
            if st.closed:
                s_q = s_q[:-1]
            xs = np.interp(s_q, exp.arc_s, exp.spine_pts.real)
            ys = np.interp(s_q, exp.arc_s, exp.spine_pts.imag)
            knots = [KnotSpec(x=round(float(x), 2), y=round(float(y), 2)) for x, y in zip(xs, ys)]
            if not st.closed:
                knots = constrain_carrier_curve(knots, profile)
            base_st = StrokeSpec(id=f"prof_{idx:02d}", group=motif_kind, pen_id=pen.id, knots=knots, closed=st.closed)
            strokes_out.append(
                apply_profile_nib_dynamics(
                    base_st,
                    profile,
                    base_scale_px=max(80.0, tot),
                    emphasis=1.15,
                    envelope_mode="loop_cyclic" if st.closed else "open_swell",
                )
            )

    return DeplumeDocument(
        name=f"{doc.name}_profile_regenerated",
        description=f"Regenerated with StyleProfile '{profile.name}' ({motif_kind})",
        canvas=doc.canvas.model_copy(),
        pens=[pen],
        strokes=strokes_out,
        rules=[],  # Already materialized with profile nib dynamics so SVG renders exact width_profile
        metadata={
            "source_motif": doc.name,
            "motif_kind": motif_kind,
            "style_profile": profile.name,
            "procedural_rules": [r.model_dump() for r in rules_out],
        },
    )
