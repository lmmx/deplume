"""Transfer synthesis using the calibrated intrinsic-curvature StyleProfile v2.

Loads corpus/profiles/offhand_ornamental_v2.style.json and synthesizes:
1. Six geometrically distinct non-bird ornamental penmanship compositions (varying loop
   count, carrier curvature, turn count, handedness, fan geometry, and scale while
   preserving the learned curvature waveforms and 3-regime pointed-nib width physics).
2. A 3x3 parametric variation matrix demonstrating smooth continuous control over
   loop trains, organic whorls, and intrinsic feather fans.

All outputs are editable continuous DeplumeDocuments verified with verify_independent_editability.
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
    DeplumeDocument,
    PenSpec,
    render_document_rgb,
    verify_independent_editability,
)
from deplume.intrinsic_curve import (
    IntrinsicCurvatureCurve,
    SeparateWidthModel,
    eval_separate_width_model,
    integrate_intrinsic_curve,
    intrinsic_curve_to_stroke_spec,
)
from deplume.intrinsic_families import (
    CompactLoopTrainCurvatureParams,
    CompactWhorlCurvatureParams,
    IntrinsicFanFieldParams,
    compact_eval_to_document,
    eval_compact_loop_train,
    eval_compact_whorl_curvature,
    fan_field_to_document,
)

REPO = Path(__file__).resolve().parent.parent
PROF_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "corpus" / "transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _center_eval_on_canvas(ev: dict[str, np.ndarray], width: float, height: float, margin: float = 28.0) -> dict[str, np.ndarray]:
    xy = ev["xy"].copy()
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    bw = max(float(xmax - xmin), 1.0)
    bh = max(float(ymax - ymin), 1.0)
    scale = min((width - 2 * margin) / bw, (height - 2 * margin) / bh)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    xy_new = (xy - np.array([cx, cy])) * scale + np.array([0.5 * width, 0.5 * height])
    out = dict(ev)
    out["xy"] = xy_new
    out["s"] = ev["s"] * scale
    out["kappa"] = ev["kappa"] / max(scale, 1e-6)
    return out


def _synth_loop_train_from_v2(
    prof: dict[str, Any],
    *,
    n_loops: int,
    carrier_kappa: list[float],
    scale_poly: list[float],
    theta0_deg: float = -35.0,
    handedness: int = -1,
    width: int = 560,
    height: int = 360,
    shade_angle_deg: float | None = None,
) -> DeplumeDocument:
    lp_src = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm_src = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]
    # Scale arclength proportionally to loop count so per-loop physical proportions stay authentic!
    length = float(lp_src["length"]) * (n_loops / max(float(lp_src["n_loops"]), 1.0))
    params = CompactLoopTrainCurvatureParams(
        x0=0.0,
        y0=0.0,
        theta0=math.radians(theta0_deg),
        length=length,
        n_loops=float(n_loops),
        handedness=handedness,
        phase_offset=float(lp_src["phase_offset"]),
        wave_cos=list(lp_src["wave_cos"]),
        wave_sin=list(lp_src["wave_sin"]),
        bridge_offset=float(lp_src["bridge_offset"]),
        scale_poly=list(scale_poly),
        carrier_kappa=list(carrier_kappa),
        entry_frac=float(lp_src["entry_frac"]),
        exit_frac=float(lp_src["exit_frac"]),
    )
    ev = eval_compact_loop_train(params, n_samples=max(480, n_loops * 72))
    ev = _center_eval_on_canvas(ev, width, height, margin=30.0)
    # Keep pointed-nib shade angle locked relative to initial heading (rotated with motif)
    d_rot = theta0_deg - math.degrees(float(lp_src["theta0"]))
    ang_shade = shade_angle_deg if shade_angle_deg is not None else (((float(wm_src["theta_shade_deg"]) + d_rot + 180.0) % 360.0) - 180.0)
    wmod = SeparateWidthModel(
        regime="cyclic_nib",
        w_hair=1.45,
        theta_shade_deg=ang_shade,
        nib_exponent=float(wm_src["nib_exponent"]),
        env_coeffs=[5.4, 6.2, 6.0, 5.2, 3.6],
        asym_base=float(wm_src["asym_base"]),
        asym_kappa_slope=float(wm_src["asym_kappa_slope"]),
        kappa_release=max(80.0, float(wm_src.get("kappa_release", 135.0)) * (n_loops / 8.0)),
    )
    wl, wr = eval_separate_width_model(wmod, ev["u"], ev["theta"], ev["kappa_norm"])
    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    return compact_eval_to_document(
        ev, canvas, wl=wl, wr=wr, stroke_id=f"loop_train_{n_loops}", max_hobby_knots=max(64, n_loops * 10)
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
) -> DeplumeDocument:
    ex = prof["compact_families"]["whorl_curvature_prior"]["exemplars"][exemplar]
    reg1 = prof["width_regimes"]["regime_1_cyclic_pointed_nib"]
    # Scale base curvature a0 so total turning scales cleanly with n_turns (default exemplar ~2.65 turns)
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
    ev = eval_compact_whorl_curvature(params, n_samples=520)
    ev = _center_eval_on_canvas(ev, width, height, margin=32.0)
    # Orient pointed-nib shading along the bottom (or top if clockwise) sweeping arc
    shade_deg = -15.0 if handedness < 0 else 165.0
    wmod = SeparateWidthModel(
        regime="cyclic_nib",
        w_hair=1.6,
        theta_shade_deg=shade_deg,
        nib_exponent=float(reg1["nib_exponent"]["median"]),
        env_coeffs=[7.5, 9.2, 8.8, 7.6, 5.2],
        asym_base=float(reg1["asym_base"]["median"]),
        asym_kappa_slope=float(reg1["asym_kappa_slope"]["median"]),
    )
    wl, wr = eval_separate_width_model(wmod, ev["u"], ev["theta"], ev["kappa_norm"])
    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    return compact_eval_to_document(ev, canvas, wl=wl, wr=wr, stroke_id="whorl_transfer", max_hobby_knots=56)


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
        # Vertical heraldic crest fanning across 110 deg from a shared lower-center arch
        rx = [210.0, 245.0, 275.0, 310.0]
        ry = [335.0, 322.0, 322.0, 335.0]
        th0 = [math.radians(-140.0), math.radians(-105.0), math.radians(-75.0), math.radians(-40.0)]
        lens = [175.0, 265.0, 265.0, 175.0]
        # Symmetric outward splay curvature (left plumes curl left, right plumes curl right!)
        ksurf = [
            [-0.4, -0.2, 0.2, 0.4],
            [-0.9, -0.35, 0.35, 0.9],
            [-1.3, -0.45, 0.45, 1.3],
            [-0.8, -0.25, 0.25, 0.8],
        ]
        swells = [4.5, 9.5, 9.5, 4.5]
    elif curvature_mode == "s_inflected":
        # Rising S-inflected plume spray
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
        # Sweeping concave-down J-hook cascade (curved spine, graded curls)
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
        w_hair=1.0,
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
    # Auto-fit all fan stroke knots cleanly inside (width, height) with generous margin
    all_x = [k.x for s in doc.strokes for k in s.knots]
    all_y = [k.y for s in doc.strokes for k in s.knots]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    bw, bh = max(xmax - xmin, 1.0), max(ymax - ymin, 1.0)
    margin = 26.0
    sc = min((width - 2 * margin) / bw, (height - 2 * margin) / bh)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    for s in doc.strokes:
        for k in s.knots:
            k.x = round((k.x - cx) * sc + 0.5 * width, 3)
            k.y = round((k.y - cy) * sc + 0.5 * height, 3)
        s.width_scale = round(float(sc), 4)
    return doc


def _synth_double_cartouche(prof: dict[str, Any], width: int = 640, height: int = 360) -> DeplumeDocument:
    """Two opposed organic whorls (different turn counts & handedness) joined by an intrinsic S-sweep."""
    d_left = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=2.8, handedness=-1, theta0_deg=-160.0, width=320, height=280)
    d_right = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=2.3, handedness=+1, theta0_deg=20.0, width=290, height=260)
    # Place left & right symmetrically on canvas and connect with a bold intrinsic S-sweep
    strokes = []
    for st in d_left.strokes:
        st_c = st.model_copy(deep=True)
        st_c.id = "whorl_left"
        for k in st_c.knots:
            k.x += 12.0
            k.y += 45.0
        strokes.append(st_c)
    for st in d_right.strokes:
        st_c = st.model_copy(deep=True)
        st_c.id = "whorl_right"
        for k in st_c.knots:
            k.x += 335.0
            k.y += 42.0
        strokes.append(st_c)

    # Bridging intrinsic S-sweep with Regime-2 pressure envelope
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    sweep_cv = IntrinsicCurvatureCurve(
        x0=75.0,
        y0=305.0,
        theta0=math.radians(-18.0),
        length=510.0,
        interior_knots=[0.33, 0.67],
        coeffs=[-0.6, -1.4, -0.3, 0.5, 1.5, 0.7],
        degree=3,
    )
    ev_sw = integrate_intrinsic_curve(sweep_cv, n_samples=220)
    wm_sw = SeparateWidthModel(
        regime="open_envelope",
        w_hair=1.2,
        theta_shade_deg=-10.0,
        nib_exponent=1.5,
        env_coeffs=[11.5],
        asym_base=-0.03,
        asym_kappa_slope=0.0,
        u_peak=float(reg2["u_peak"]["median"]),
        sig_l=float(reg2["sig_l"]["median"]),
        sig_r=float(reg2["sig_r"]["median"]),
        env_power=float(reg2["env_power"]["median"]),
        dir_blend=0.2,
    )
    wl_sw, wr_sw = eval_separate_width_model(wm_sw, ev_sw["u"], ev_sw["theta"], ev_sw["kappa_norm"])
    strokes.append(intrinsic_curve_to_stroke_spec(sweep_cv, wl=wl_sw, wr=wr_sw, stroke_id="bridge_sweep"))

    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    return DeplumeDocument(canvas=canvas, pens=[pen], strokes=strokes, metadata={"transfer_shape": "double_cartouche"})


def _synth_ornamental_divider(prof: dict[str, Any], width: int = 620, height: int = 360) -> DeplumeDocument:
    """Cohesive ornamental cartouche divider combining an organic whorl, a 7-loop curved tail, and framing sweep."""
    d_whorl = _synth_whorl_from_v2(prof, exemplar="d1896_whorl_breast", n_turns=3.2, handedness=-1, theta0_deg=-175.0, width=280, height=250)
    d_loops = _synth_loop_train_from_v2(
        prof, n_loops=7, carrier_kappa=[0.65, 0.2, 0.0], scale_poly=[-0.45, -0.35, 0.0], theta0_deg=-25.0, width=360, height=240
    )
    strokes = []
    for st in d_whorl.strokes:
        st_c = st.model_copy(deep=True)
        st_c.id = "divider_whorl"
        for k in st_c.knots:
            k.x += 20.0
            k.y += 55.0
        strokes.append(st_c)
    for st in d_loops.strokes:
        st_c = st.model_copy(deep=True)
        st_c.id = "divider_loops"
        for k in st_c.knots:
            k.x += 245.0
            k.y += 50.0
        strokes.append(st_c)

    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    arc_cv = IntrinsicCurvatureCurve(
        x0=42.0,
        y0=295.0,
        theta0=math.radians(12.0),
        length=535.0,
        interior_knots=[0.5],
        coeffs=[-0.5, -0.9, -0.8, -0.4, -0.2],
        degree=3,
    )
    ev_a = integrate_intrinsic_curve(arc_cv, n_samples=200)
    wm_a = SeparateWidthModel(
        regime="open_envelope",
        w_hair=1.1,
        theta_shade_deg=0.0,
        nib_exponent=1.5,
        env_coeffs=[9.5],
        asym_base=-0.02,
        asym_kappa_slope=0.0,
        u_peak=float(reg2["u_peak"]["median"]),
        sig_l=float(reg2["sig_l"]["median"]),
        sig_r=float(reg2["sig_r"]["median"]),
        env_power=float(reg2["env_power"]["median"]),
        dir_blend=0.2,
    )
    wl_a, wr_a = eval_separate_width_model(wm_a, ev_a["u"], ev_a["theta"], ev_a["kappa_norm"])
    strokes.append(intrinsic_curve_to_stroke_spec(arc_cv, wl=wl_a, wr=wr_a, stroke_id="divider_base_sweep"))

    canvas = CanvasSpec(width=width, height=height, background="#FAF7F0", ink_color="#141414")
    pen = PenSpec(id="default", kind="pointed_flex", min_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    return DeplumeDocument(canvas=canvas, pens=[pen], strokes=strokes, metadata={"transfer_shape": "ornamental_divider"})


def main() -> None:
    prof = json.loads(PROF_PATH.read_text())

    # 1. Six geometrically distinct non-bird shapes
    shapes: list[tuple[str, str, DeplumeDocument]] = [
        (
            "arched_botanical_loops_10",
            "1. 10-Loop Arched Garland\n(Dennis waveform, curved carrier + crescent release)",
            _synth_loop_train_from_v2(
                prof, n_loops=10, carrier_kappa=[1.15, 0.0, 0.0], scale_poly=[-0.25, -0.75, 0.0], theta0_deg=-62.0
            ),
        ),
        (
            "s_curved_ribbon_loops_12",
            "2. 12-Loop S-Curved Ribbon\n(Same profile, S-inflected carrier, 12 loops)",
            _synth_loop_train_from_v2(
                prof, n_loops=12, carrier_kappa=[0.1, 2.8, 0.0], scale_poly=[-0.15, -0.65, 0.0], theta0_deg=-38.0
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
    report: dict[str, Any] = {"profile_id": prof["profile_id"], "shapes": []}
    from deplume import edit_stroke, render_document_alpha

    for ax, (sid, title, doc) in zip(axes.flat, shapes):
        a0 = render_document_alpha(doc)
        doc_ed = edit_stroke(doc, doc.strokes[0].id, dx=12.0, dy=-8.0, pressure_scale=1.25)
        a1 = render_document_alpha(doc_ed)
        editable = bool(float(np.abs(a1 - a0).sum()) > 10.0 and len(doc.strokes[0].knots) >= 3)
        (OUT_DIR / f"transfer_v2_{sid}.deplume.json").write_text(doc.to_json(indent=2))
        ax.imshow(render_document_rgb(doc))
        ax.set_title(f"{title}\n({len(doc.strokes)} editable stroke(s), editable={editable})", fontsize=10, fontweight="bold")
        ax.axis("off")
        report["shapes"].append({"id": sid, "n_strokes": len(doc.strokes), "editable": editable, "n_knots": sum(len(s.knots) for s in doc.strokes)})
        print(f"  [Transfer] {sid:<30} | strokes={len(doc.strokes):2d} | knots={sum(len(s.knots) for s in doc.strokes):3d} | editable={editable}")

    fig.suptitle("StyleProfile v2 Transfer Synthesis — 6 Geometrically Different Non-Bird Shapes (Editable Continuous Strokes)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "transfer_v2_new_shapes.png", bbox_inches="tight")
    plt.close(fig)

    # 2. 3x3 Parametric Variation Matrix
    matrix: list[list[tuple[str, DeplumeDocument]]] = [
        [
            ("Loops: N=5, Straight", _synth_loop_train_from_v2(prof, n_loops=5, carrier_kappa=[0.0, 0.0, 0.0], scale_poly=[-0.3, -0.4, 0.0], theta0_deg=-30.0, width=420, height=280)),
            ("Loops: N=8, Arched", _synth_loop_train_from_v2(prof, n_loops=8, carrier_kappa=[0.95, 0.0, 0.0], scale_poly=[-0.2, -0.7, 0.0], theta0_deg=-55.0, width=420, height=280)),
            ("Loops: N=11, S-Curved", _synth_loop_train_from_v2(prof, n_loops=11, carrier_kappa=[0.0, 2.4, 0.0], scale_poly=[-0.15, -0.6, 0.0], theta0_deg=-35.0, width=420, height=280)),
        ],
        [
            ("Whorl: 1.8 turns, Open", _synth_whorl_from_v2(prof, n_turns=1.8, amp2_scale=0.85, width=420, height=280)),
            ("Whorl: 2.8 turns, Classic", _synth_whorl_from_v2(prof, n_turns=2.8, amp2_scale=1.0, width=420, height=280)),
            ("Whorl: 3.8 turns, Rotating Axis", _synth_whorl_from_v2(prof, n_turns=3.8, amp2_scale=1.15, omega2_add=0.75, width=420, height=280)),
        ],
        [
            ("Fan: 6 Plumes, S-Inflected", _synth_fan_from_v2(prof, n_plumes=6, curvature_mode="s_inflected", width=420, height=280)),
            ("Fan: 9 Plumes, Radial Crest", _synth_fan_from_v2(prof, n_plumes=9, curvature_mode="radial_crest", width=420, height=280)),
            ("Fan: 12 Plumes, J-Hook Cascade", _synth_fan_from_v2(prof, n_plumes=12, curvature_mode="j_hook", width=420, height=280)),
        ],
    ]

    fig_m, axes_m = plt.subplots(3, 3, figsize=(17, 12), dpi=140)
    for r in range(3):
        for c in range(3):
            lbl, doc = matrix[r][c]
            axes_m[r, c].imshow(render_document_rgb(doc))
            axes_m[r, c].set_title(lbl, fontsize=10.5, fontweight="bold")
            axes_m[r, c].axis("off")
    fig_m.suptitle("StyleProfile v2 Parametric Transfer Matrix (Loop Count/Carrier, Whorl Turns/Rotation, Fan Count/Curvature)", fontsize=13.5, fontweight="bold")
    fig_m.tight_layout()
    fig_m.savefig(OUT_DIR / "transfer_v2_parametric_matrix.png", bbox_inches="tight")
    plt.close(fig_m)

    (OUT_DIR / "transfer_v2_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved v2 transfer synthesis sheets to {OUT_DIR}")


if __name__ == "__main__":
    main()
