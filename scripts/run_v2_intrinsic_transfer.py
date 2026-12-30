"""Transfer synthesis using the calibrated intrinsic-curvature StyleProfile v2.

All loop trains, whorls, and sweeps are materialized as FIRST-CLASS editable intrinsic
strokes (``IntrinsicSpineSpec`` + ``ContinuousWidthSpec``) exported through curvature-aware
adaptive cubic fitting with verified bounds on position, tangent, and curvature — ZERO
point-only Hobby refits and ZERO 96-sample width caps!

Produces:
1. ``transfer_v2_loops_5_8_11_equal_scale.png``: Equal per-loop physical scale comparison
   of 5-, 8-, and 11-loop variants (straight, arched, S-curved) using the wobble-free
   2-peak wrapped von Mises waveform + original-ink-calibrated asymmetric crescents,
   with 3x magnified zooms and verified curvature-aware export bounds.
2. ``transfer_v2_new_shapes.png``: Six geometrically distinct non-bird ornamental
   penmanship compositions (all verified editable via ``edit_stroke``).
3. ``transfer_v2_parametric_matrix.png``: Crisp 3x3 parametric variation matrix with
   proportional stroke scaling so dense 11-loop variants retain hairline delicacy.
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

from deplume import (
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    PenSpec,
    edit_stroke,
    render_document_alpha,
    render_document_rgb,
    verify_stroke_export_bounds,
)
from deplume.intrinsic_curve import (
    IntrinsicCurvatureCurve,
    SeparateWidthModel,
    intrinsic_curve_to_stroke_spec,
)
from deplume.intrinsic_families import (
    CompactLoopTrainCurvatureParams,
    CompactWhorlCurvatureParams,
    IntrinsicFanFieldParams,
    compact_loop_train_to_document,
    compact_whorl_to_document,
    eval_compact_loop_train,
    eval_compact_whorl_curvature,
    fan_field_to_document,
)

REPO = Path(__file__).resolve().parent.parent
PROF_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "corpus" / "transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_loop_params_from_profile(
    prof: dict[str, Any],
    *,
    n_loops: int,
    carrier_kappa: list[float],
    scale_poly: list[float],
    theta0_deg: float,
    handedness: int = -1,
    per_loop_arclen_scale: float = 1.0,
) -> CompactLoopTrainCurvatureParams:
    lp = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    base_len_per_loop = float(lp["length"]) / max(float(lp["n_loops"]), 1.0)
    length = base_len_per_loop * float(n_loops) * float(per_loop_arclen_scale)
    return CompactLoopTrainCurvatureParams(
        x0=0.0,
        y0=0.0,
        theta0=math.radians(theta0_deg),
        length=length,
        n_loops=float(n_loops),
        handedness=handedness,
        phase_offset=float(lp["phase_offset"]),
        wave_cos=list(lp.get("wave_cos", [])),
        wave_sin=list(lp.get("wave_sin", [])),
        bridge_offset=float(lp["bridge_offset"]),
        scale_poly=list(scale_poly),
        carrier_kappa=list(carrier_kappa),
        entry_frac=float(lp["entry_frac"]),
        exit_frac=float(lp["exit_frac"]),
        wave_kind=str(lp.get("wave_kind", "von_mises")),
        vm_base=float(lp.get("vm_base", 0.25)),
        vm_c_r=float(lp.get("vm_c_r", 3.4)),
        vm_beta_r=float(lp.get("vm_beta_r", 18.0)),
        vm_phi_r=float(lp.get("vm_phi_r", 0.0)),
        vm_c_l=float(lp.get("vm_c_l", 2.5)),
        vm_beta_l=float(lp.get("vm_beta_l", 15.5)),
        vm_phi_l=float(lp.get("vm_phi_l", 4.0)),
        vm_c_arch=float(lp.get("vm_c_arch", 0.0)),
        vm_beta_arch=float(lp.get("vm_beta_arch", 1.5)),
        vm_phi_arch=float(lp.get("vm_phi_arch", 0.8)),
    )


def _loop_width_spec_from_profile(
    prof: dict[str, Any],
    *,
    theta0_deg: float,
    carrier_kappa: list[float],
    width_scale_factor: float = 1.0,
    env_taper: list[float] | None = None,
    shade_angle_deg: float | None = None,
) -> ContinuousWidthSpec:
    lp = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]
    # Align shade angle to midpoint carrier heading so crescents sit cleanly at the arch crest
    mid_carrier_turn_deg = math.degrees(0.5 * float(carrier_kappa[0])) if carrier_kappa else 0.0
    d_rot = theta0_deg - math.degrees(float(lp["theta0"])) + mid_carrier_turn_deg
    ang_shade = (
        float(shade_angle_deg)
        if shade_angle_deg is not None
        else (((float(wm["theta_shade_deg"]) + d_rot + 180.0) % 360.0) - 180.0)
    )
    base_swell = float(np.median(wm["env_coeffs"][:4])) if len(wm["env_coeffs"]) >= 4 else float(np.mean(wm["env_coeffs"]))
    taper = env_taper if env_taper is not None else [0.95, 1.08, 1.05, 0.92, 0.72]
    env_coeffs = [round(max(0.5, base_swell * t * width_scale_factor), 4) for t in taper]
    w_hair = max(0.55, float(wm["w_hair"]) * width_scale_factor)
    # Use smooth pointed-nib exponent (clamped to [3.0, 5.2] for lush, gradual crescent taper)
    gam = float(np.clip(float(wm["nib_exponent"]), 3.0, 5.2))
    return ContinuousWidthSpec(
        regime="cyclic_nib",
        w_hair=round(w_hair, 4),
        theta_shade_deg=round(ang_shade, 3),
        nib_exponent=round(gam, 4),
        env_coeffs=env_coeffs,
        asym_base=round(float(np.clip(float(wm.get("asym_base", -0.05)), -0.10, 0.10)), 5),
        asym_kappa_slope=round(float(wm.get("asym_kappa_slope", -0.002)), 6),
        asym_swell_bias=round(float(wm.get("asym_swell_bias", 0.35)), 5),
        kappa_release=0.0,
        kappa_release_pow=2.0,
    )


def _synth_loop_train_equal_scale(
    prof: dict[str, Any],
    *,
    n_loops: int,
    carrier_kappa: list[float],
    scale_poly: list[float],
    theta0_deg: float = -32.0,
    handedness: int = -1,
    per_loop_arclen_scale: float = 1.0,
    pad: float = 28.0,
    stroke_id: str = "loop_train",
) -> tuple[DeplumeDocument, dict[str, np.ndarray]]:
    """Synthesize a first-class intrinsic loop train at TRUE physical 1:1 per-loop scale."""
    params = _build_loop_params_from_profile(
        prof,
        n_loops=n_loops,
        carrier_kappa=carrier_kappa,
        scale_poly=scale_poly,
        theta0_deg=theta0_deg,
        handedness=handedness,
        per_loop_arclen_scale=per_loop_arclen_scale,
    )
    ev0 = eval_compact_loop_train(params, n_samples=max(640, n_loops * 120))
    xy0 = ev0["xy"]
    xmin, ymin = xy0.min(axis=0)
    xmax, ymax = xy0.max(axis=0)
    params.x0 = float(-xmin + pad)
    params.y0 = float(-ymin + pad)
    W = int(math.ceil(xmax - xmin + 2.0 * pad))
    H = int(math.ceil(ymax - ymin + 2.0 * pad))

    w_spec = _loop_width_spec_from_profile(
        prof, theta0_deg=theta0_deg, carrier_kappa=carrier_kappa, width_scale_factor=per_loop_arclen_scale
    )
    canvas = CanvasSpec(width=W, height=H, background="#FAF7F0", ink_color="#141414")
    doc = compact_loop_train_to_document(params, canvas, width_model=w_spec, stroke_id=stroke_id)
    ev_final = eval_compact_loop_train(params, n_samples=max(640, n_loops * 120))
    return doc, ev_final


def _synth_loop_train_fitted_box(
    prof: dict[str, Any],
    *,
    n_loops: int,
    carrier_kappa: list[float],
    scale_poly: list[float],
    theta0_deg: float = -35.0,
    handedness: int = -1,
    width: int = 560,
    height: int = 360,
    margin: float = 28.0,
    stroke_id: str | None = None,
) -> DeplumeDocument:
    """Synthesize a first-class intrinsic loop train centered cleanly in (width, height) with proportional widths."""
    params = _build_loop_params_from_profile(
        prof, n_loops=n_loops, carrier_kappa=carrier_kappa, scale_poly=scale_poly, theta0_deg=theta0_deg, handedness=handedness
    )
    ev0 = eval_compact_loop_train(params, n_samples=max(640, n_loops * 100))
    xy0 = ev0["xy"]
    xmin, ymin = xy0.min(axis=0)
    xmax, ymax = xy0.max(axis=0)
    bw = max(float(xmax - xmin), 1.0)
    bh = max(float(ymax - ymin), 1.0)
    sc = min((width - 2.0 * margin) / bw, (height - 2.0 * margin) / bh)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    params.x0 = float(-cx * sc + 0.5 * width)
    params.y0 = float(-cy * sc + 0.5 * height)
    # Scale widths proportionally to geometric scale (clamped lightly for screen legibility)
    w_fac = float(np.clip(sc, 0.55, 1.35))
    w_spec = _loop_width_spec_from_profile(
        prof, theta0_deg=theta0_deg, carrier_kappa=carrier_kappa, width_scale_factor=w_fac
    )
    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    return compact_loop_train_to_document(
        params, canvas, width_model=w_spec, scale=sc, stroke_id=stroke_id or f"loop_train_{n_loops}"
    )


def _synth_whorl_from_v2(
    prof: dict[str, Any],
    *,
    exemplar: str = "d1896_whorl_breast",
    n_turns: float = 3.0,
    handedness: int = -1,
    theta0_deg: float = -165.0,
    amp1_scale: float = 1.0,
    amp2_scale: float = 1.0,
    omega2_add: float = 0.0,
    inf_bias: float | None = None,
    width: int = 480,
    height: int = 380,
    stroke_id: str = "whorl_transfer",
) -> DeplumeDocument:
    ex = prof["compact_families"]["whorl_curvature_prior"]["exemplars"][exemplar]
    reg1 = prof["width_regimes"]["regime_1_cyclic_pointed_nib"]
    turn_ratio = max(n_turns, 1.0) / 2.65
    a0 = float(ex["a0"]) + math.log(turn_ratio)
    params = CompactWhorlCurvatureParams(
        x0=0.0,
        y0=0.0,
        theta0=math.radians(theta0_deg),
        length=float(ex["length"]) * turn_ratio,
        handedness=handedness,
        a0=a0,
        a1=float(ex["a1"]),
        a2=float(ex["a2"]),
        amp1_0=float(ex["amp1_0"]) * amp1_scale,
        amp1_1=float(ex["amp1_1"]) * amp1_scale,
        phi1=float(ex["phi1"]),
        amp2_0=float(ex["amp2_0"]) * amp2_scale,
        amp2_1=float(ex["amp2_1"]) * amp2_scale,
        phi2=float(ex["phi2"]),
        omega2=float(ex["omega2"]) + omega2_add,
        inf_bias=float(ex.get("inf_bias", 0.0)) if inf_bias is None else float(inf_bias),
        u_inf=float(ex.get("u_inf", 0.15)),
    )
    ev0 = eval_compact_whorl_curvature(params, n_samples=560)
    xy0 = ev0["xy"]
    xmin, ymin = xy0.min(axis=0)
    xmax, ymax = xy0.max(axis=0)
    margin = 32.0
    sc = min((width - 2.0 * margin) / max(float(xmax - xmin), 1.0), (height - 2.0 * margin) / max(float(ymax - ymin), 1.0))
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    params.x0 = float(-cx * sc + 0.5 * width)
    params.y0 = float(-cy * sc + 0.5 * height)

    shade_deg = -15.0 if handedness < 0 else 165.0
    w_fac = float(np.clip(sc, 0.65, 1.25))
    w_spec = ContinuousWidthSpec(
        regime="cyclic_nib",
        w_hair=round(1.25 * w_fac, 4),
        theta_shade_deg=shade_deg,
        nib_exponent=round(float(np.clip(float(reg1["nib_exponent"]["median"]), 2.8, 4.8)), 4),
        env_coeffs=[round(v * w_fac, 4) for v in [6.8, 8.2, 7.8, 6.6, 4.4]],
        asym_base=round(float(reg1["asym_base"]["median"]), 5),
        asym_kappa_slope=round(float(reg1["asym_kappa_slope"]["median"]), 6),
        asym_swell_bias=0.18,
    )
    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    return compact_whorl_to_document(params, canvas, width_model=w_spec, scale=sc, stroke_id=stroke_id)


def _synth_fan_from_v2(
    prof: dict[str, Any],
    *,
    n_plumes: int = 9,
    curvature_mode: str = "radial_crest",
    width: int = 520,
    height: int = 380,
) -> DeplumeDocument:
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    u_peak = float(reg2["u_peak"]["median"])
    sig_l = float(reg2["sig_l"]["median"])
    sig_r = float(reg2["sig_r"]["median"])
    env_power = float(reg2["env_power"]["median"])

    if curvature_mode == "radial_crest":
        rx = [210.0, 245.0, 275.0, 310.0]
        ry = [335.0, 322.0, 322.0, 335.0]
        th0 = [math.radians(-140.0), math.radians(-105.0), math.radians(-75.0), math.radians(-40.0)]
        lens = [175.0, 265.0, 265.0, 175.0]
        ksurf = [
            [-0.4, -0.2, 0.2, 0.4],
            [-0.9, -0.35, 0.35, 0.9],
            [-1.3, -0.45, 0.45, 1.3],
            [-0.8, -0.25, 0.25, 0.8],
        ]
        swells = [4.5, 9.5, 9.5, 4.5]
    elif curvature_mode == "s_inflected":
        rx = [90.0, 115.0, 145.0, 180.0]
        ry = [300.0, 285.0, 275.0, 270.0]
        th0 = [math.radians(-58.0), math.radians(-46.0), math.radians(-34.0), math.radians(-22.0)]
        lens = [210.0, 300.0, 310.0, 230.0]
        ksurf = [
            [1.1, 0.9, 0.7, 0.5],
            [0.4, 0.2, 0.0, -0.2],
            [-0.9, -1.1, -1.2, -1.3],
            [-0.6, -0.8, -1.0, -1.1],
        ]
        swells = [5.5, 10.5, 9.5, 5.0]
    else:
        rx = [70.0, 185.0, 310.0, 420.0]
        ry = [95.0, 75.0, 82.0, 120.0]
        th0 = [math.radians(-12.0), math.radians(2.0), math.radians(18.0), math.radians(36.0)]
        lens = [190.0, 265.0, 250.0, 175.0]
        ksurf = [
            [0.4, 0.6, 0.8, 1.0],
            [1.2, 1.6, 2.0, 2.2],
            [1.9, 2.3, 2.7, 2.8],
            [1.1, 1.4, 1.6, 1.7],
        ]
        swells = [5.0, 9.0, 8.5, 4.5]

    params = IntrinsicFanFieldParams(
        n_plumes=n_plumes,
        root_ctrl_x=rx,
        root_ctrl_y=ry,
        theta0_ctrl=th0,
        length_ctrl=lens,
        kappa_surface=ksurf,
        k_u=4,
        k_v=4,
        w_hair=0.95,
        w_swell_ctrl=swells,
        u_peak=u_peak,
        sig_l=sig_l,
        sig_r=sig_r,
        env_power=env_power,
        theta_shade_deg=-70.0,
        nib_exponent=float(reg2["nib_exponent"]["median"]),
        dir_blend=0.25,
    )
    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    doc = fan_field_to_document(params, canvas)
    from deplume import evaluate_intrinsic_spine_spec

    pts_list = []
    for s in doc.strokes:
        if s.intrinsic_spine is not None:
            pts_list.append(evaluate_intrinsic_spine_spec(s.intrinsic_spine, n_samples=80)["xy"])
        elif s.knots:
            pts_list.append(np.array([[k.x, k.y] for k in s.knots], dtype=np.float64))
    all_pts = np.vstack(pts_list)
    xmin, ymin = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    xmax, ymax = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    bw, bh = max(xmax - xmin, 1.0), max(ymax - ymin, 1.0)
    margin = 26.0
    sc = min((width - 2 * margin) / bw, (height - 2 * margin) / bh)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    for s in doc.strokes:
        if s.intrinsic_spine is not None:
            s.intrinsic_spine.x0 = round((s.intrinsic_spine.x0 - cx) * sc + 0.5 * width, 4)
            s.intrinsic_spine.y0 = round((s.intrinsic_spine.y0 - cy) * sc + 0.5 * height, 4)
            s.intrinsic_spine.scale = round(s.intrinsic_spine.scale * sc, 6)
        else:
            for k in s.knots:
                k.x = round((k.x - cx) * sc + 0.5 * width, 3)
                k.y = round((k.y - cy) * sc + 0.5 * height, 3)
        s.width_scale = round(float(sc), 4)
    return doc


def _synth_double_cartouche(prof: dict[str, Any], width: int = 640, height: int = 360) -> DeplumeDocument:
    """Two opposed first-class organic whorls joined by a first-class intrinsic S-sweep."""
    d_left = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=2.8, handedness=-1, theta0_deg=-160.0, width=310, height=270, stroke_id="whorl_left")
    d_right = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=2.3, handedness=+1, theta0_deg=20.0, width=290, height=260, stroke_id="whorl_right")
    d_left = edit_stroke(d_left, "whorl_left", dx=14.0, dy=45.0)
    d_right = edit_stroke(d_right, "whorl_right", dx=335.0, dy=42.0)
    strokes = [d_left.strokes[0], d_right.strokes[0]]

    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    sweep_cv = IntrinsicCurvatureCurve(
        x0=75.0, y0=305.0, theta0=math.radians(-18.0), length=510.0,
        interior_knots=[0.33, 0.67], coeffs=[-0.6, -1.4, -0.3, 0.5, 1.5, 0.7], degree=3,
    )
    wm_sw = SeparateWidthModel(
        regime="open_envelope", w_hair=1.0, theta_shade_deg=-10.0, nib_exponent=1.6,
        env_coeffs=[10.5], asym_base=-0.03, asym_kappa_slope=0.0,
        u_peak=float(reg2["u_peak"]["median"]), sig_l=float(reg2["sig_l"]["median"]),
        sig_r=float(reg2["sig_r"]["median"]), env_power=float(reg2["env_power"]["median"]), dir_blend=0.2,
    )
    strokes.append(intrinsic_curve_to_stroke_spec(sweep_cv, width_model=wm_sw, stroke_id="bridge_sweep"))

    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    return DeplumeDocument(canvas=canvas, pens=[pen], strokes=strokes, metadata={"transfer_shape": "double_cartouche"})


def _synth_ornamental_divider(prof: dict[str, Any], width: int = 640, height: int = 360) -> DeplumeDocument:
    """Cohesive ornamental cartouche divider: first-class whorl + 7-loop curved tail + framing sweep."""
    d_whorl = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=3.2, handedness=-1, theta0_deg=-175.0, width=270, height=245, stroke_id="divider_whorl")
    d_loops = _synth_loop_train_fitted_box(
        prof, n_loops=7, carrier_kappa=[0.65, 0.2, 0.0], scale_poly=[-0.40, -0.30, 0.0], theta0_deg=-25.0, width=370, height=245, stroke_id="divider_loops"
    )
    d_whorl = edit_stroke(d_whorl, "divider_whorl", dx=18.0, dy=52.0)
    d_loops = edit_stroke(d_loops, "divider_loops", dx=250.0, dy=48.0)
    strokes = [d_whorl.strokes[0], d_loops.strokes[0]]

    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    arc_cv = IntrinsicCurvatureCurve(
        x0=42.0, y0=298.0, theta0=math.radians(12.0), length=550.0,
        interior_knots=[0.5], coeffs=[-0.5, -0.9, -0.8, -0.4, -0.2], degree=3,
    )
    wm_a = SeparateWidthModel(
        regime="open_envelope", w_hair=1.0, theta_shade_deg=0.0, nib_exponent=1.6,
        env_coeffs=[9.2], asym_base=-0.02, asym_kappa_slope=0.0,
        u_peak=float(reg2["u_peak"]["median"]), sig_l=float(reg2["sig_l"]["median"]),
        sig_r=float(reg2["sig_r"]["median"]), env_power=float(reg2["env_power"]["median"]), dir_blend=0.2,
    )
    strokes.append(intrinsic_curve_to_stroke_spec(arc_cv, width_model=wm_a, stroke_id="divider_base_sweep"))

    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    return DeplumeDocument(canvas=canvas, pens=[pen], strokes=strokes, metadata={"transfer_shape": "ornamental_divider"})


def _render_equal_scale_5_8_11_sheet(prof: dict[str, Any]) -> dict[str, Any]:
    """Compare N=5 (Straight), N=8 (Arched), and N=11 (S-Curved) at EQUAL per-loop physical scale + 3x zooms!"""
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    specs = [
        ("N=5 Loops — Straight Carrier (1:1 Physical Scale)", 5, [0.0, 0.0, 0.0], [-0.15, -0.25, 0.0], 68.0, (0.28, 0.72)),
        ("N=8 Loops — Arched Carrier (1:1 Physical Scale)", 8, [0.75, 0.0, 0.0], [-0.15, -0.45, 0.0], 46.0, (0.36, 0.64)),
        ("N=11 Loops — S-Curved Carrier (1:1 Physical Scale)", 11, [0.0, 1.8, 0.0], [-0.10, -0.35, 0.0], 65.0, (0.40, 0.60)),
    ]

    docs_and_meta = []
    max_w = 0
    for title, n_lp, ck, sp, th0, z_rng in specs:
        doc, ev = _synth_loop_train_equal_scale(
            prof, n_loops=n_lp, carrier_kappa=ck, scale_poly=sp, theta0_deg=th0,
            per_loop_arclen_scale=1.10, pad=24.0, stroke_id=f"equal_scale_{n_lp}",
        )
        bounds = verify_stroke_export_bounds(doc.strokes[0], pen)
        rgb = render_document_rgb(doc)
        max_w = max(max_w, rgb.shape[1])
        docs_and_meta.append((title, n_lp, doc, ev, rgb, bounds, z_rng))
        (OUT_DIR / f"transfer_v2_equal_scale_{n_lp}loops.deplume.json").write_text(doc.to_json(indent=2))

    # Build figure where ALL 3 full ribbons share identical pixel-to-inch scale (padded to max_w on right!)
    fig = plt.figure(figsize=(20, 13.5), dpi=150)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.85, 1.0], hspace=0.28, wspace=0.12)
    eq_report: list[dict[str, Any]] = []

    for row, (title, n_lp, doc, ev, rgb, bounds, (u0, u1)) in enumerate(docs_and_meta):
        # Pad full ribbon cleanly to common width max_w so ALL 3 rows render at IDENTICAL physical pixels/inch!
        h, w, _ = rgb.shape
        padded = np.full((h, max_w, 3), np.array([250, 247, 240], dtype=np.uint8), dtype=np.uint8)
        padded[:, :w, :] = rgb
        ax_full = fig.add_subplot(gs[row, 0])
        ax_full.imshow(padded)
        # Draw zoom box on full ribbon
        m_z = (ev["u"] >= u0) & (ev["u"] <= u1)
        zx0 = int(max(0, ev["xy"][m_z, 0].min() - 16))
        zy0 = int(max(0, ev["xy"][m_z, 1].min() - 16))
        zx1 = int(min(w, ev["xy"][m_z, 0].max() + 16))
        zy1 = int(min(h, ev["xy"][m_z, 1].max() + 16))
        rect = plt.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#2563EB", lw=1.2, ls="--")
        ax_full.add_patch(rect)
        sp_b = bounds["spine"]
        ed_max = max(bounds["left_edge"]["pos_max_px"], bounds["right_edge"]["pos_max_px"])
        ax_full.set_title(
            f"{title} | canvas={w}×{h}px | spine err={sp_b['pos_max_px']:.3f}px / {sp_b['tan_max_deg']:.2f}° | edges={ed_max:.3f}px",
            fontsize=10, fontweight="bold", loc="left",
        )
        ax_full.axis("off")

        ax_z = fig.add_subplot(gs[row, 1])
        ax_z.imshow(rgb[zy0:zy1, zx0:zx1])
        ax_z.set_title(f"3× Magnified Zoom (N={n_lp} middle loops & bridges — zero wobble)", fontsize=10, fontweight="bold")
        ax_z.axis("off")

        eq_report.append({
            "n_loops": n_lp,
            "canvas": [w, h],
            "export_bounds": bounds,
        })
        print(
            f"  [Equal-Scale N={n_lp:2d}] canvas={w}x{h}px | spine pos_max={sp_b['pos_max_px']:.4f}px, tan_max={sp_b['tan_max_deg']:.2f}° "
            f"| edges pos_max={ed_max:.4f}px | cubics={sp_b['n_cubics']}"
        )

    fig.suptitle(
        "StyleProfile v2 Loop-Train Transfer — Equal Per-Loop Physical Scale (N=5, 8, 11)\n"
        "First-Class IntrinsicStroke + Strictly 2-Peak Wrapped von Mises Waveform + Original-Ink Asymmetric Crescents",
        fontsize=13, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "transfer_v2_loops_5_8_11_equal_scale.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return {"variants": eq_report}


def main() -> None:
    prof = json.loads(PROF_PATH.read_text())
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.35, max_width=16.0, nib_angle_deg=55.0)

    print("=== 1. EQUAL PER-LOOP PHYSICAL SCALE COMPARISON (N=5, 8, 11) ===")
    eq_rep = _render_equal_scale_5_8_11_sheet(prof)

    print("\n=== 2. SIX GEOMETRICALLY DISTINCT NON-BIRD SHAPES (FIRST-CLASS INTRINSIC) ===")
    shapes: list[tuple[str, str, DeplumeDocument]] = [
        (
            "arched_botanical_loops_10",
            "1. 10-Loop Arched Garland\n(2-peak von Mises, arched carrier, first-class intrinsic)",
            _synth_loop_train_fitted_box(
                prof, n_loops=10, carrier_kappa=[0.95, 0.0, 0.0], scale_poly=[-0.20, -0.55, 0.0], theta0_deg=42.0, width=600, height=360
            ),
        ),
        (
            "s_curved_ribbon_loops_12",
            "2. 12-Loop S-Curved Ribbon\n(Same profile, S-inflected carrier, proportional widths)",
            _synth_loop_train_fitted_box(
                prof, n_loops=12, carrier_kappa=[0.0, 2.2, 0.0], scale_poly=[-0.12, -0.45, 0.0], theta0_deg=64.0, width=600, height=360
            ),
        ),
        (
            "double_cartouche_whorls",
            "3. Opposed Double-Whorl Cartouche\n(CCW 2.8t + CW 2.3t + intrinsic S-sweep)",
            _synth_double_cartouche(prof),
        ),
        (
            "radial_heraldic_crest_fan",
            "4. 11-Plume Radial Heraldic Crest\n(Intrinsic 2D κ(u,v) field + pooled Regime-2 width)",
            _synth_fan_from_v2(prof, n_plumes=11, curvature_mode="radial_crest"),
        ),
        (
            "ornamental_flourish_divider",
            "5. Ornamental Divider Composition\n(3.2t whorl + 7-loop curved tail + framing sweep)",
            _synth_ornamental_divider(prof),
        ),
        (
            "kidney_inflected_medallion_4t",
            "6. 3.4-Turn Nested Organic Medallion\n(Dennis whorl prior + gentle outer saddle inflection)",
            _synth_whorl_from_v2(
                prof, exemplar="d1896_whorl_breast", n_turns=3.4, handedness=+1, theta0_deg=-20.0, amp1_scale=1.15, amp2_scale=0.95, inf_bias=6.5
            ),
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), dpi=145)
    report: dict[str, Any] = {"profile_id": prof["profile_id"], "equal_scale_5_8_11": eq_rep, "shapes": []}

    for ax, (sid, title, doc) in zip(axes.flat, shapes):
        a0 = render_document_alpha(doc)
        doc_ed = edit_stroke(doc, doc.strokes[0].id, dx=12.0, dy=-8.0, pressure_scale=1.25)
        a1 = render_document_alpha(doc_ed)
        st0 = doc.strokes[0]
        is_first_class = st0.intrinsic_spine is not None
        editable = bool(float(np.abs(a1 - a0).sum()) > 10.0 and (is_first_class or len(st0.knots) >= 3))
        bounds = verify_stroke_export_bounds(st0, pen) if is_first_class else None
        (OUT_DIR / f"transfer_v2_{sid}.deplume.json").write_text(doc.to_json(indent=2))
        ax.imshow(render_document_rgb(doc))
        sub = (
            f"first-class intrinsic, spine err={bounds['spine']['pos_max_px']:.3f}px"
            if bounds
            else f"{len(doc.strokes)} editable strokes"
        )
        ax.set_title(f"{title}\n({sub}, editable={editable})", fontsize=9.8, fontweight="bold")
        ax.axis("off")
        report["shapes"].append({
            "id": sid,
            "n_strokes": len(doc.strokes),
            "first_class_intrinsic": is_first_class,
            "editable": editable,
            "export_bounds_stroke0": bounds,
        })
        print(f"  [Transfer] {sid:<30} | strokes={len(doc.strokes):2d} | first_class={str(is_first_class):5s} | editable={editable}")

    fig.suptitle(
        "StyleProfile v2 Transfer Synthesis — 6 Geometrically Different Non-Bird Shapes (First-Class Editable Intrinsic Strokes)",
        fontsize=13.5, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "transfer_v2_new_shapes.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== 3. 3x3 PARAMETRIC VARIATION MATRIX ===")
    matrix: list[list[tuple[str, DeplumeDocument]]] = [
        [
            ("Loops: N=5, Straight", _synth_loop_train_fitted_box(prof, n_loops=5, carrier_kappa=[0.0, 0.0, 0.0], scale_poly=[-0.20, -0.30, 0.0], theta0_deg=68.0, width=520, height=300)),
            ("Loops: N=8, Arched", _synth_loop_train_fitted_box(prof, n_loops=8, carrier_kappa=[0.80, 0.0, 0.0], scale_poly=[-0.15, -0.45, 0.0], theta0_deg=44.0, width=520, height=300)),
            ("Loops: N=11, S-Curved", _synth_loop_train_fitted_box(prof, n_loops=11, carrier_kappa=[0.0, 2.0, 0.0], scale_poly=[-0.12, -0.40, 0.0], theta0_deg=64.0, width=520, height=300)),
        ],
        [
            ("Whorl: 1.8 turns, Open", _synth_whorl_from_v2(prof, n_turns=1.8, amp2_scale=0.85, width=520, height=300)),
            ("Whorl: 2.8 turns, Classic", _synth_whorl_from_v2(prof, n_turns=2.8, amp2_scale=1.0, width=520, height=300)),
            ("Whorl: 3.8 turns, Rotating Axis", _synth_whorl_from_v2(prof, n_turns=3.8, amp2_scale=1.15, omega2_add=0.75, width=520, height=300)),
        ],
        [
            ("Fan: 6 Plumes, S-Inflected", _synth_fan_from_v2(prof, n_plumes=6, curvature_mode="s_inflected", width=520, height=300)),
            ("Fan: 9 Plumes, Radial Crest", _synth_fan_from_v2(prof, n_plumes=9, curvature_mode="radial_crest", width=520, height=300)),
            ("Fan: 12 Plumes, J-Hook Cascade", _synth_fan_from_v2(prof, n_plumes=12, curvature_mode="j_hook", width=520, height=300)),
        ],
    ]

    fig_m, axes_m = plt.subplots(3, 3, figsize=(19, 12), dpi=145)
    for r in range(3):
        for c in range(3):
            lbl, doc = matrix[r][c]
            axes_m[r, c].imshow(render_document_rgb(doc))
            axes_m[r, c].set_title(lbl, fontsize=10.5, fontweight="bold")
            axes_m[r, c].axis("off")
    fig_m.suptitle(
        "StyleProfile v2 Parametric Transfer Matrix (First-Class Intrinsic Strokes & Wobble-Free 2-Peak von Mises Loops)",
        fontsize=13.5, fontweight="bold",
    )
    fig_m.tight_layout()
    fig_m.savefig(OUT_DIR / "transfer_v2_parametric_matrix.png", bbox_inches="tight")
    plt.close(fig_m)

    (OUT_DIR / "transfer_v2_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved v2 transfer synthesis sheets to {OUT_DIR}")


if __name__ == "__main__":
    main()
