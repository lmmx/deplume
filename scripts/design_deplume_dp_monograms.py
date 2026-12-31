"""Reconstruct and develop six genuinely distinct calligraphic 'dp' monogram compositions
directly in first-class intrinsic signed-curvature (``IntrinsicSpineSpec``) and continuous-width
(``ContinuousWidthSpec``) space, calibrated against the Dennis 1896 off-hand ornamental corpus
priors and grounded in the actual letter gestures of the attached reference sheets.

Core calligraphic grammar shared (and individually adapted) across all six compositions:
- The ``d`` bowl sits distinctly HIGHER on the left with an asymmetrical teardrop counter and
  deep crescent shading along its lower-left belly.
- The ``p`` bowl sits distinctly LOWER on the right with a complementary asymmetrical teardrop
  counter, light arching entry, and crescent shading along its right outer flank.
- The shared shaft is a gently curving, tapered S-shaped pen stroke (never a straight ruler
  blade through symmetric ellipses), with bowls and plumes flowing organically into and out of it.

Six distinct compositions (2x3 grid matching the attached reference sheet):
Top row (left -> right):
1. ``dp_01_medallion_whorl``  — Circular off-hand medallion whorl enclosing a tight curving ``dp``,
                                with sweeping dark crescent swell and 3 curved flame-plume tips.
2. ``dp_02_offhand_plume``    — Expansive horizontal off-hand penmanship: slanted ``d`` + lower ``p``
                                unfurling left into a curling ribbon and right into a grand arched
                                bird-wing feather plume.
3. ``dp_03_inkdrop_feather``  — Sculptural solid ink-drop silhouette whose negative-space cutout
                                reveals a bold ``d`` + ``p`` rising into an integral feathered plume
                                tucked inside the pointed apex (100% editable cutout-polarity strokes).

Bottom row (left -> right):
4. ``dp_04_baroque_scroll``   — Tall vertical off-hand cipher: elevated ``d`` crowning into a fountain
                                plume spray, lower ``p`` sweeping into a feathered quill-tail scroll,
                                woven with gossamer oval hairlines.
5. ``dp_05_wing_plume``       — Lower-left ``dp`` quill whose upper arcs expand seamlessly into four
                                sweeping, nested tapered Dennis wing-feather crescents soaring right.
6. ``dp_06_minimal_gesture``  — Pure minimalist calligraphic ``dp``: gently curving S-tapered shaft,
                                lush asymmetric ``d`` crescent with delicate upper hairline halo, and
                                poised lower-right ``p`` teardrop.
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
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    IntrinsicCurvatureCurve,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    compose_intrinsic_curve_from_guides,
    document_to_svg,
    edit_stroke,
    evaluate_intrinsic_spine_spec,
    intrinsic_curve_to_spine_spec,
    render_document_alpha,
    verify_stroke_export_bounds,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
REF_SHADED_PATH = Path("/home/antigravity/upload/1421cd16-2e2a-4322-b6e5-aacd1d382714/39C1BD22-B681-4292-96AB-A4E4937DDE02.png")
REF_TRAJ_PATH = Path("/home/antigravity/upload/301c563b-4d60-486e-9299-1a39ca35f870/image.png")

OUT_DIR = REPO / "brand" / "monograms_dp"
SVG_DIR = OUT_DIR / "svg"
SPEC_DIR = OUT_DIR / "specs"
DIAG_DIR = OUT_DIR / "diagnostics"
for _d in (OUT_DIR, SVG_DIR, SPEC_DIR, DIAG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

WARM_WHITE = "#FAF7F0"
RICH_BLACK_INK = "#141316"
DEEP_BLACK_BG = "#0B0A0D"
SKATE_EGG_ORANGE = "#F26A1B"


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _dennis_priors(prof: dict[str, Any]) -> tuple[float, float, float, float]:
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    return (
        float(reg2["u_peak"]["median"]),
        float(reg2["sig_l"]["median"]),
        float(reg2["sig_r"]["median"]),
        float(reg2["env_power"]["median"]),
    )


def _xy(pts: list[tuple[float, float]], U: float = 120.0) -> list[tuple[float, float]]:
    """Map mathematical Cartesian (x right, y up) points into SVG screen coords (x right, y down)."""
    return [(U * x, -U * y) for x, y in pts]


def _dir_deg(dx: float, dy: float) -> float:
    """Screen-space angle (degrees) for a mathematical (dx right, dy up) tangent vector."""
    return math.degrees(math.atan2(-dy, dx))


def _curve(
    pts: list[tuple[float, float]],
    *,
    U: float = 120.0,
    th0: tuple[float, float] | float | None = None,
    th1: tuple[float, float] | float | None = None,
    mid_tan: dict[int, tuple[float, float] | float] | None = None,
    n_coeffs: int = 10,
    reg_d1: float = 0.04,
    reg_d2: float = 0.015,
) -> IntrinsicCurvatureCurve:
    t0 = _dir_deg(*th0) if isinstance(th0, tuple) else th0
    t1 = _dir_deg(*th1) if isinstance(th1, tuple) else th1
    mt = None
    if mid_tan:
        mt = {k: (_dir_deg(*v) if isinstance(v, tuple) else float(v)) for k, v in mid_tan.items()}
    return compose_intrinsic_curve_from_guides(
        _xy(pts, U=U),
        theta0_deg=t0,
        theta1_deg=t1,
        guide_tangents_deg=mt,
        n_coeffs=n_coeffs,
        reg_d1=reg_d1,
        reg_d2=reg_d2,
    )


def _barb_curve(
    x0: float,
    y0: float,
    theta0_deg: float,
    length: float,
    kappa_coeffs: list[float],
) -> IntrinsicCurvatureCurve:
    K = max(4, len(kappa_coeffs))
    n_in = max(0, K - 4)
    inner = list(np.linspace(0.0, 1.0, n_in + 2)[1:-1]) if n_in > 0 else []
    return IntrinsicCurvatureCurve(
        x0=float(x0),
        y0=float(y0),
        theta0=math.radians(float(theta0_deg)),
        length=float(length),
        interior_knots=inner,
        coeffs=[float(v) for v in kappa_coeffs],
        degree=3,
    )


def _eval_pt_th(curve: IntrinsicCurvatureCurve, u_val: float) -> tuple[float, float, float]:
    spec = intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=140)
    ev = evaluate_intrinsic_spine_spec(spec, n_samples=260)
    u = ev["u"]
    return (
        float(np.interp(u_val, u, ev["xy"][:, 0])),
        float(np.interp(u_val, u, ev["xy"][:, 1])),
        math.degrees(float(np.interp(u_val, u, ev["theta"]))),
    )


def _stroke(
    curve: IntrinsicCurvatureCurve,
    width_spec: ContinuousWidthSpec,
    *,
    stroke_id: str,
    group: str = "dp_core",
    polarity: str = "ink",
    z_order: int = 0,
    start_taper: float = 0.08,
    end_taper: float = 0.08,
    start_min_ratio: float = 0.08,
    end_min_ratio: float = 0.08,
    sample_density: int = 180,
) -> StrokeSpec:
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id="default",
        polarity=polarity,  # type: ignore[arg-type]
        z_order=z_order,
        intrinsic_spine=intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=sample_density),
        continuous_width=width_spec,
        closed=False,
        start_terminal=TerminalSpec(kind="taper", length=start_taper, min_width_ratio=start_min_ratio),
        end_terminal=TerminalSpec(kind="taper", length=end_taper, min_width_ratio=end_min_ratio),
    )


def _crescent_w(
    peak: float,
    *,
    w_hair: float = 1.4,
    u_peak: float = 0.48,
    sig_l: float = 0.24,
    sig_r: float = 0.24,
    env_power: float = 1.75,
    asym: float = 0.35,
) -> ContinuousWidthSpec:
    return ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=w_hair,
        theta_shade_deg=0.0,
        nib_exponent=1.5,
        env_coeffs=[peak],
        asym_swell_bias=asym,
        u_peak=u_peak,
        sig_l=sig_l,
        sig_r=sig_r,
        env_power=env_power,
        dir_blend=0.0,
    )


def _hair_w(w: float = 1.35) -> ContinuousWidthSpec:
    return ContinuousWidthSpec(regime="hairline", w_hair=w)


# ======================================================================================
# 1. TOP-LEFT: CIRCULAR MEDALLION WHORL ('dp' nested in circular plume-crest whorl)
# ======================================================================================
def build_dp_01_medallion_whorl(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 135.0
    st: list[StrokeSpec] = []

    # 1. Smooth circular outer medallion: delicate hairline on right, ONE lush continuous
    #    sweeping dark crescent along upper-left -> left -> bottom (zero ragged seam!)
    outer_circle_right = _curve(
        [
            (-0.14, 1.34),
            (0.64, 1.22),
            (1.18, 0.56),
            (1.18, -0.34),
            (0.74, -1.06),
            (-0.04, -1.32),
        ],
        U=U, th0=(1.0, 0.10), th1=(-1.0, -0.04), n_coeffs=10, reg_d1=0.035, reg_d2=0.014,
    )
    st.append(_stroke(outer_circle_right, _crescent_w(4.2, w_hair=1.25, u_peak=0.84, sig_l=0.34, sig_r=0.22, asym=0.24), stroke_id="medallion_right_arc", group="flourish", start_taper=0.06, end_taper=0.06))

    # Continuous outer-left -> bottom sweeping crescent framing the medallion smoothly
    outer_left_crescent = _curve(
        [
            (0.06, 1.34),
            (-0.74, 1.18),
            (-1.20, 0.44),
            (-1.14, -0.48),
            (-0.56, -1.16),
            (0.28, -1.30),
        ],
        U=U, th0=(-1.0, -0.05), th1=(1.0, 0.14), n_coeffs=10, reg_d1=0.035, reg_d2=0.014,
    )
    st.append(_stroke(outer_left_crescent, _crescent_w(26.0, w_hair=1.35, u_peak=0.40, sig_l=0.28, sig_r=0.32, env_power=1.65, asym=-0.52), stroke_id="medallion_outer_left_swell", group="flourish", start_taper=0.10, end_taper=0.14))

    # Inner swirling lower-left dark whorl crescent sweeping gracefully up from the bottom arc!
    inner_whorl_bot = _curve(
        [
            (0.46, -1.20),
            (-0.14, -1.30),
            (-0.72, -0.94),
            (-0.78, -0.28),
            (-0.24, 0.16),
        ],
        U=U, th0=(-0.94, -0.26), th1=(0.76, 0.64), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(inner_whorl_bot, _crescent_w(28.0, w_hair=1.25, u_peak=0.30, sig_l=0.22, sig_r=0.24, env_power=1.65, asym=-0.50), stroke_id="medallion_inner_whorl", group="flourish", start_taper=0.14, end_taper=0.24))

    # 2. THREE FLAME-LIKE CURVED PLUME TIPS rising tangentially off the top of the circle!
    crest_1 = _curve(
        [(-0.36, 1.30), (0.28, 1.54), (0.76, 2.06), (0.86, 2.52), (0.50, 2.74)],
        U=U, th0=(0.92, 0.34), th1=(-0.92, 0.32), n_coeffs=8, reg_d1=0.05, reg_d2=0.02,
    )
    crest_2 = _curve(
        [(-0.18, 1.34), (0.48, 1.56), (1.06, 1.92), (1.30, 2.38)],
        U=U, th0=(0.95, 0.28), th1=(0.24, 0.96), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    crest_3 = _curve(
        [(0.02, 1.34), (0.66, 1.44), (1.22, 1.62), (1.44, 1.94)],
        U=U, th0=(0.98, 0.14), th1=(0.40, 0.90), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(_stroke(crest_1, _crescent_w(8.4, w_hair=1.1, u_peak=0.44, sig_l=0.24, sig_r=0.24, asym=0.24), stroke_id="medallion_crest_1", group="p_feather", start_taper=0.10, end_taper=0.30))
    st.append(_stroke(crest_2, _crescent_w(7.2, w_hair=1.05, u_peak=0.46, sig_l=0.24, sig_r=0.24, asym=0.22), stroke_id="medallion_crest_2", group="p_feather", start_taper=0.10, end_taper=0.30))
    st.append(_stroke(crest_3, _crescent_w(5.4, w_hair=0.95, u_peak=0.48, sig_l=0.24, sig_r=0.24, asym=0.18), stroke_id="medallion_crest_3", group="p_feather", start_taper=0.10, end_taper=0.30))

    # 3. CENTRAL CURVING 'dp' MONOGRAM (high-left asymmetric 'd', lower-right 'p', bright open counters!)
    dp_stem = _curve(
        [
            (-0.14, 1.24),
            (0.28, 1.14),
            (0.36, 0.74),
            (0.08, 0.22),
            (-0.20, -0.28),
            (-0.24, -0.68),
            (-0.08, -0.84),
            (0.02, -0.76),
        ],
        U=U, th0=(0.94, -0.22), th1=(0.60, 0.78), n_coeffs=11, reg_d1=0.04, reg_d2=0.015,
    )
    st.append(_stroke(dp_stem, _crescent_w(15.0, w_hair=1.25, u_peak=0.34, sig_l=0.20, sig_r=0.24, env_power=1.75, asym=0.16), stroke_id="dp_shared_shaft", group="dp_core", start_taper=0.12, end_taper=0.24))

    # High-left asymmetric teardrop 'd' bowl (crisp hairline returns, lush left-lower crescent!)
    d_bowl = _curve(
        [
            (0.16, 0.52),
            (-0.18, 0.68),
            (-0.62, 0.44),
            (-0.66, -0.06),
            (-0.36, -0.28),
            (-0.02, -0.04),
            (0.20, 0.36),
        ],
        U=U, th0=(-0.82, 0.52), th1=(0.45, 0.88), n_coeffs=10, reg_d1=0.035, reg_d2=0.014,
    )
    st.append(_stroke(d_bowl, _crescent_w(18.0, w_hair=1.15, u_peak=0.45, sig_l=0.18, sig_r=0.18, env_power=1.80, asym=-0.48), stroke_id="d_bowl", group="dp_core", start_taper=0.12, end_taper=0.12))

    # Lower-right asymmetric teardrop 'p' bowl (deep dark right outer crescent, airy teardrop eye!)
    p_bowl = _curve(
        [
            (-0.04, 0.04),
            (0.36, 0.44),
            (0.88, 0.36),
            (1.02, -0.08),
            (0.72, -0.52),
            (0.22, -0.48),
            (0.02, -0.30),
        ],
        U=U, th0=(0.68, 0.72), th1=(-0.82, 0.52), n_coeffs=10, reg_d1=0.035, reg_d2=0.014,
    )
    st.append(_stroke(p_bowl, _crescent_w(23.0, w_hair=1.15, u_peak=0.52, sig_l=0.19, sig_r=0.19, env_power=1.75, asym=0.52), stroke_id="p_bowl", group="dp_core", start_taper=0.12, end_taper=0.16))

    # Delicate inner waist echo
    inner_link = _curve(
        [(-0.06, -0.18), (0.16, 0.02), (0.42, 0.24), (0.36, -0.08), (0.04, -0.34)],
        U=U, th0=(0.72, 0.68), th1=(-0.78, -0.60), n_coeffs=8, reg_d1=0.045, reg_d2=0.018,
    )
    st.append(_stroke(inner_link, _crescent_w(3.6, w_hair=1.05, u_peak=0.50, sig_l=0.26, sig_r=0.26, asym=0.15), stroke_id="dp_waist_echo", group="dp_core", start_taper=0.16, end_taper=0.20))

    return st


# ======================================================================================
# 2. TOP-CENTER: HORIZONTAL OFF-HAND PLUME SWEEP
# Expansive breezy Spencerian/Dennis horizontal sweep: slanted elongated 'd' + lower 'p',
# left curling ribbon, and right soaring plume whose graduated barbs curl OVER LEFT like
# a lush Dennis bird-wing crest!
# ======================================================================================
def build_dp_02_offhand_plume(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 115.0
    u_p, sl, sr, ep = _dennis_priors(prof)
    st: list[StrokeSpec] = []

    # 1. Central slanted elongated 'd' (HIGHER, diagonal Spencerian ascender arching softly over left!)
    d_stem_hook = _curve(
        [
            (-0.18, 1.06),
            (0.24, 1.28),
            (0.62, 1.08),
            (0.32, 0.44),
            (-0.04, -0.04),
            (-0.42, -0.22),
        ],
        U=U, th0=(0.78, 0.62), th1=(-0.94, -0.30), n_coeffs=10, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(d_stem_hook, _crescent_w(12.0, w_hair=1.15, u_peak=0.58, sig_l=0.20, sig_r=0.22, env_power=1.80, asym=0.18), stroke_id="d_ascender_stem", group="dp_core", start_taper=0.22, end_taper=0.18))

    d_bowl = _curve(
        [
            (0.22, 0.36),
            (-0.18, 0.42),
            (-0.62, 0.14),
            (-0.56, -0.18),
            (-0.20, -0.22),
            (0.16, 0.08),
        ],
        U=U, th0=(-0.94, 0.24), th1=(0.74, 0.66), n_coeffs=9, reg_d1=0.04, reg_d2=0.015,
    )
    st.append(_stroke(d_bowl, _crescent_w(13.5, w_hair=1.15, u_peak=0.45, sig_l=0.18, sig_r=0.18, env_power=1.75, asym=-0.46), stroke_id="d_bowl", group="dp_core", start_taper=0.12, end_taper=0.12))

    # 2. Central 'p' (DISTINCTLY LOWER AND RIGHT, tucked beneath the soaring plume axis!)
    p_stem = _curve(
        [
            (0.42, 0.02),
            (0.16, -0.34),
            (-0.18, -0.78),
            (-0.68, -1.08),
        ],
        U=U, th0=(-0.58, -0.80), th1=(-0.94, -0.30), n_coeffs=7, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(p_stem, _crescent_w(11.0, w_hair=1.10, u_peak=0.36, sig_l=0.22, sig_r=0.34, env_power=1.70, asym=0.15), stroke_id="dp_shared_shaft", group="dp_core", start_taper=0.12, end_taper=0.28))

    p_bowl = _curve(
        [
            (0.24, -0.06),
            (0.72, 0.06),
            (1.12, -0.10),
            (0.96, -0.46),
            (0.50, -0.62),
            (0.16, -0.44),
        ],
        U=U, th0=(0.90, 0.38), th1=(-0.82, 0.54), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(p_bowl, _crescent_w(15.0, w_hair=1.15, u_peak=0.52, sig_l=0.18, sig_r=0.18, env_power=1.75, asym=0.48), stroke_id="p_bowl", group="dp_core", start_taper=0.12, end_taper=0.16))

    # 3. LEFT SWEEPING COUNTER-RIBBON (S-wave sweeping far left with delicate spiral curl + hairline)
    left_main_ribbon = _curve(
        [
            (0.24, -0.08),
            (-0.56, -0.12),
            (-1.42, -0.18),
            (-2.34, -0.54),
            (-3.16, -0.82),
            (-3.66, -0.68),
            (-3.58, -0.34),
            (-3.16, -0.22),
            (-3.00, -0.32),
        ],
        U=U, th0=(-0.98, -0.06), th1=(0.72, -0.68), n_coeffs=13, reg_d1=0.045, reg_d2=0.018,
    )
    st.append(_stroke(left_main_ribbon, _crescent_w(11.0, w_hair=1.08, u_peak=0.38, sig_l=0.20, sig_r=0.24, env_power=1.80, asym=0.22), stroke_id="left_counter_ribbon", group="flourish", start_taper=0.08, end_taper=0.22))

    left_under_whip = _curve(
        [
            (-0.22, -0.38),
            (-0.98, -0.16),
            (-1.84, -0.28),
            (-2.72, -0.74),
            (-3.26, -1.24),
        ],
        U=U, th0=(-0.92, 0.30), th1=(-0.48, -0.86), n_coeffs=9, reg_d1=0.055, reg_d2=0.022,
    )
    st.append(_stroke(left_under_whip, _hair_w(1.10), stroke_id="left_counter_whip", group="flourish", start_taper=0.14, end_taper=0.28))

    # 4. RIGHT SOARING ARCHED BIRD-WING FEATHER PLUME (sleek low launch -> overarching Dennis wave!)
    plume_rachis = _curve(
        [
            (0.08, -0.10),
            (0.92, 0.12),
            (1.90, 0.42),
            (2.88, 0.78),
            (3.72, 1.06),
        ],
        U=U, th0=(0.96, 0.24), th1=(0.94, 0.30), n_coeffs=7, reg_d1=0.08, reg_d2=0.035,
    )
    st.append(_stroke(plume_rachis, _crescent_w(8.2, w_hair=1.05, u_peak=0.34, sig_l=0.24, sig_r=0.36, env_power=1.65, asym=0.16), stroke_id="right_plume_rachis", group="p_feather", start_taper=0.08, end_taper=0.28))

    # Graduated sleek upper barbs hugging the rachis at shallow launch angle (-12°..-6°)
    # and curling smoothly up-and-over-left in a breezy horizontal Dennis wing wave!
    upper_barb_defs = [
        # Inner short sleek feather barbs flowing right along the rachis with gentle upward curl
        (0.20, -14.0, 0.56, [-0.18, -0.55, -0.75, -0.25], 2.4),
        (0.28, -14.0, 0.72, [-0.20, -0.62, -0.88, -0.32], 2.8),
        (0.36, -13.0, 0.90, [-0.20, -0.70, -1.04, -0.42], 3.2),
        (0.44, -12.0, 1.08, [-0.20, -0.78, -1.24, -0.56], 3.6),
        (0.52, -10.0, 1.28, [-0.18, -0.86, -1.48, -0.74], 4.0),
        (0.60,  -8.0, 1.56, [-0.16, -0.94, -1.82, -1.08], 4.4),
        # Three grand overarching swan-crest plumes sweeping far right then hooking gracefully OVER LEFT!
        (0.67,  -6.0, 2.12, [-0.14, -1.00, -2.65, -2.25], 4.8),
        (0.74,  -4.0, 2.72, [-0.12, -1.02, -3.10, -2.95], 5.2),
        (0.81,  -2.0, 2.34, [-0.10, -0.88, -2.65, -2.40], 4.4),
        # Delicate trailing right feather tip wisp sweeping smoothly outward & gently curling up
        (0.89,   2.0, 1.18, [-0.08, -0.52, -0.98, -0.60], 2.8),
    ]
    for idx, (u_src, dth, len_u, kc, pw) in enumerate(upper_barb_defs):
        bx, by, bth = _eval_pt_th(plume_rachis, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_u * U, kc)
        st.append(_stroke(cv, _crescent_w(pw, w_hair=0.68, u_peak=u_p * 0.65, sig_l=sl, sig_r=sr, env_power=ep, asym=0.22), stroke_id=f"plume_upper_barb_{idx+1}", group="p_feather", start_taper=0.14, end_taper=0.30))

    # Lush LOWER shaded wing-belly sweeping smoothly underneath the right plume rachis
    lower_belly_1 = _curve(
        [(0.70, 0.10), (1.70, 0.30), (2.78, 0.44), (3.74, 0.32), (4.14, 0.04)],
        U=U, th0=(0.96, 0.26), th1=(0.64, -0.76), n_coeffs=8, reg_d1=0.06, reg_d2=0.025,
    )
    lower_belly_2 = _curve(
        [(0.84, 0.04), (1.88, 0.08), (2.92, -0.10), (3.58, -0.02)],
        U=U, th0=(0.98, 0.10), th1=(0.88, 0.44), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    lower_belly_3 = _curve(
        [(0.96, -0.06), (1.92, -0.26), (2.88, -0.44), (3.52, -0.30)],
        U=U, th0=(0.96, -0.22), th1=(0.90, 0.40), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(_stroke(lower_belly_1, _crescent_w(19.5, w_hair=0.95, u_peak=0.38, sig_l=0.22, sig_r=0.24, env_power=1.70, asym=0.40), stroke_id="plume_lower_belly_1", group="p_feather", start_taper=0.14, end_taper=0.28))
    st.append(_stroke(lower_belly_2, _crescent_w(9.5, w_hair=0.85, u_peak=0.42, sig_l=0.22, sig_r=0.24, env_power=1.75, asym=0.28), stroke_id="plume_lower_belly_2", group="p_feather", start_taper=0.14, end_taper=0.28))
    st.append(_stroke(lower_belly_3, _crescent_w(4.2, w_hair=0.80, u_peak=0.46, sig_l=0.26, sig_r=0.26, env_power=1.75, asym=0.18), stroke_id="plume_lower_belly_3", group="p_feather", start_taper=0.14, end_taper=0.28))

    return st


# ======================================================================================
# 3. TOP-RIGHT: NEGATIVE-SPACE INK-DROP FEATHER EMBLEM
# Solid gap-free sculptural plump flame-teardrop ink body (z=0 ink, smooth dual outer
# shells + fully contained core filler) whose negative-space cutout (z=1 cutout) reveals
# bold asymmetric 'd' (higher-left) + 'p' (lower-right) rising into a lush feathered
# plume tucked inside the curved flame tip, with crisp dark rachis & chevron splits (z=2)!
# ======================================================================================
def build_dp_03_inkdrop_feather(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 135.0
    st: list[StrokeSpec] = []

    # --- LAYER 0 (z=0, polarity="ink"): RAZOR-SMOOTH PLUMP FLAME-TEARDROP BODY ---
    # Two lushly overlapping convex-bottomed outer teardrop shells (meeting smoothly at
    # bottom (0.0, -1.16) with full round base and pinching gracefully into a flickering
    # flame tip at (0.34, 2.38)), backed by a central core strictly inside them!
    drop_left_shell = _curve(
        [
            (0.10, -1.14),
            (-0.50, -1.04),
            (-0.90, -0.48),
            (-0.78, 0.30),
            (-0.22, 1.12),
            (0.24, 1.84),
            (0.34, 2.38),
        ],
        U=U, th0=(-0.99, -0.02), th1=(-0.18, 0.98), n_coeffs=11, reg_d1=0.055, reg_d2=0.022,
    )
    drop_right_shell = _curve(
        [
            (-0.10, -1.14),
            (0.52, -1.04),
            (0.94, -0.46),
            (0.90, 0.32),
            (0.68, 1.10),
            (0.48, 1.80),
            (0.34, 2.38),
        ],
        U=U, th0=(0.99, -0.02), th1=(-0.36, 0.93), n_coeffs=11, reg_d1=0.055, reg_d2=0.022,
    )
    drop_core_fill = _curve(
        [
            (0.00, -1.20),
            (0.02, -0.36),
            (0.14, 0.48),
            (0.30, 1.32),
            (0.34, 1.98),
        ],
        U=U, th0=(0.00, 1.00), th1=(-0.14, 0.99), n_coeffs=7, reg_d1=0.08, reg_d2=0.035,
    )
    shell_w = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.5, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[158.0], asym_swell_bias=0.0,
        u_peak=0.22, sig_l=0.44, sig_r=0.44, env_power=1.32, dir_blend=0.0,
    )
    st.append(
        _stroke(
            drop_left_shell, shell_w,
            stroke_id="inkdrop_left_shell", group="emblem_body", polarity="ink", z_order=0,
            start_taper=0.05, end_taper=0.34, start_min_ratio=0.84, end_min_ratio=0.004,
        )
    )
    st.append(
        _stroke(
            drop_right_shell, shell_w,
            stroke_id="inkdrop_right_shell", group="emblem_body", polarity="ink", z_order=0,
            start_taper=0.05, end_taper=0.34, start_min_ratio=0.84, end_min_ratio=0.004,
        )
    )
    st.append(
        _stroke(
            drop_core_fill,
            ContinuousWidthSpec(
                regime="open_envelope", w_hair=2.0, theta_shade_deg=0.0, nib_exponent=1.5,
                env_coeffs=[194.0], asym_swell_bias=0.0,
                u_peak=0.28, sig_l=0.40, sig_r=0.40, env_power=1.38, dir_blend=0.0,
            ),
            stroke_id="inkdrop_core_fill", group="emblem_body", polarity="ink", z_order=0,
            start_taper=0.12, end_taper=0.32, start_min_ratio=0.58, end_min_ratio=0.01,
        )
    )

    # --- LAYER 1 (z=1, polarity="cutout"): BOLD CARVED WHITE 'dp' + FULL RISING FEATHER ---
    # White shaft tapers smoothly to a fine needle right at the convex bottom edge (zero notch!)
    white_shaft = _curve(
        [
            (-0.18, -1.62),
            (-0.28, -0.96),
            (-0.08, -0.24),
            (0.22, 0.48),
            (0.44, 1.24),
            (0.36, 2.02),
        ],
        U=U, th0=(-0.18, 0.98), th1=(-0.30, 0.95), n_coeffs=9, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(white_shaft, _crescent_w(28.0, w_hair=3.2, u_peak=0.42, sig_l=0.28, sig_r=0.34, env_power=1.55, asym=0.10), stroke_id="dp_shared_shaft", group="dp_core", polarity="cutout", z_order=1, start_taper=0.24, end_taper=0.22, start_min_ratio=0.01, end_min_ratio=0.03))

    # 2. LUSH WHITE asymmetric teardrop 'd' bowl (HIGHER on the left — generous bold white crescent!)
    white_d_bowl = _curve(
        [
            (0.08, 0.34),
            (-0.36, 0.48),
            (-0.88, 0.14),
            (-0.82, -0.36),
            (-0.34, -0.48),
            (0.02, -0.14),
        ],
        U=U, th0=(-0.92, 0.32), th1=(0.64, 0.76), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(white_d_bowl, _crescent_w(54.0, w_hair=6.5, u_peak=0.48, sig_l=0.24, sig_r=0.24, env_power=1.50, asym=-0.46), stroke_id="d_bowl", group="dp_core", polarity="cutout", z_order=1, start_taper=0.14, end_taper=0.14))

    # 3. LUSH WHITE asymmetric teardrop 'p' bowl (LOWER on the right — well inside the plump drop!)
    white_p_bowl = _curve(
        [
            (0.04, -0.10),
            (0.48, 0.08),
            (0.90, -0.22),
            (0.80, -0.78),
            (0.30, -0.94),
            (-0.06, -0.74),
        ],
        U=U, th0=(0.86, 0.48), th1=(-0.86, 0.48), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(white_p_bowl, _crescent_w(54.0, w_hair=6.5, u_peak=0.52, sig_l=0.24, sig_r=0.24, env_power=1.50, asym=0.48), stroke_id="p_bowl", group="dp_core", polarity="cutout", z_order=1, start_taper=0.14, end_taper=0.14))

    # 4. FULL, LUSH CARVED WHITE FEATHER BLOOMING INSIDE THE UPPER FLAME TIP!
    cut_barbs = [
        # Left vane barbs curving gracefully up into the left upper shoulder of the ink-drop
        (0.50, -40.0, 0.72, [0.95, 1.50, 0.90, 0.22], 23.0),
        (0.61, -36.0, 0.72, [0.90, 1.40, 0.84, 0.20], 22.0),
        (0.72, -30.0, 0.64, [0.84, 1.28, 0.74, 0.16], 19.0),
        (0.82, -22.0, 0.48, [0.70, 1.02, 0.56, 0.12], 14.0),
        # Right vane barbs curving gracefully up into the right upper shoulder of the ink-drop
        (0.46,  44.0, 0.86, [-0.55, -0.98, -0.60, -0.12], 25.0),
        (0.58,  38.0, 0.82, [-0.55, -0.96, -0.58, -0.12], 23.0),
        (0.70,  32.0, 0.68, [-0.52, -0.90, -0.52, -0.10], 19.0),
        (0.81,  24.0, 0.50, [-0.46, -0.80, -0.46, -0.08], 14.0),
    ]
    for idx, (u_src, dth, len_u, kc, pw) in enumerate(cut_barbs):
        bx, by, bth = _eval_pt_th(white_shaft, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_u * U, kc)
        st.append(_stroke(cv, _crescent_w(pw, w_hair=2.0, u_peak=0.40, sig_l=0.26, sig_r=0.26, env_power=1.55, asym=0.14), stroke_id=f"cutout_feather_barb_{idx+1}", group="p_feather", polarity="cutout", z_order=1, start_taper=0.08, end_taper=0.30, start_min_ratio=0.24, end_min_ratio=0.04))

    # --- LAYER 2 (z=2, polarity="ink"): CRISP DARK CENTRAL RACHIS & FEATHER CHEVRON SPLITS ---
    dark_vein = _curve(
        [
            (-0.20, -1.52),
            (-0.20, -0.84),
            (0.02, -0.14),
            (0.28, 0.58),
            (0.46, 1.30),
            (0.38, 1.96),
        ],
        U=U, th0=(-0.10, 0.99), th1=(-0.28, 0.96), n_coeffs=8, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(_stroke(dark_vein, _crescent_w(4.0, w_hair=1.4, u_peak=0.44, sig_l=0.28, sig_r=0.32, env_power=1.65, asym=0.0), stroke_id="feather_dark_rachis_line", group="p_feather", polarity="ink", z_order=2, start_taper=0.16, end_taper=0.26))

    # Crisp dark diagonal chevron slits separating the lush white feather blades!
    for idx, (u_src, dth, len_u, kc) in enumerate([
        (0.55, -38.0, 0.64, [0.92, 1.44, 0.86, 0.20]),
        (0.66, -33.0, 0.62, [0.86, 1.32, 0.78, 0.18]),
        (0.77, -26.0, 0.50, [0.76, 1.12, 0.64, 0.14]),
        (0.52,  41.0, 0.78, [-0.55, -0.96, -0.58, -0.12]),
        (0.64,  35.0, 0.70, [-0.52, -0.92, -0.54, -0.10]),
        (0.75,  28.0, 0.54, [-0.48, -0.84, -0.48, -0.08]),
    ]):
        bx, by, bth = _eval_pt_th(white_shaft, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_u * U, kc)
        st.append(_stroke(cv, _crescent_w(3.8, w_hair=1.2, u_peak=0.68, sig_l=0.34, sig_r=0.20, env_power=1.55, asym=0.0), stroke_id=f"feather_dark_slit_{idx+1}", group="p_feather", polarity="ink", z_order=2, start_taper=0.18, end_taper=0.06, start_min_ratio=0.15, end_min_ratio=0.80))

    return st


# ======================================================================================
# 4. BOTTOM-LEFT: VERTICAL BAROQUE OFF-HAND FLOURISHED CIPHER (52° Slanted Dynamic S!)
# Slanted diagonal Spencerian/Dennis cipher: slender leaning 'd' ascender loop, wide
# high-left 'd' bowl & low-right 'p' bowl stagger, cascading asymmetric top fountain
# plumes, bold feathered lower quill-tail scroll, and diagonal gossamer oval hairlines!
# ======================================================================================
def build_dp_04_baroque_scroll(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 108.0
    u_p, sl, sr, ep = _dennis_priors(prof)
    st: list[StrokeSpec] = []

    # 1. Dynamic 52-degree slanted S-stem flowing from upper-right ascender through waist
    # into a bold downward-left shaded descender that curls cleanly into a delicate scroll!
    main_axis = _curve(
        [
            (0.92, 2.38),
            (0.56, 1.54),
            (0.06, 0.64),
            (-0.34, -0.10),
            (-0.74, -0.96),
            (-0.84, -1.78),
            (-0.46, -2.38),
            (0.18, -2.42),
            (0.62, -2.02),
            (0.42, -1.72),
        ],
        U=U, th0=(-0.44, -0.90), th1=(-0.74, -0.66), n_coeffs=15, reg_d1=0.045, reg_d2=0.018,
    )
    st.append(_stroke(main_axis, _crescent_w(21.0, w_hair=1.20, u_peak=0.58, sig_l=0.22, sig_r=0.22, env_power=1.75, asym=0.24), stroke_id="dp_shared_shaft", group="dp_core", start_taper=0.14, end_taper=0.26))

    # Upper slanted shaded stem accent (echoing the reference's upper-right dark stem swell!)
    upper_stem_shade = _curve(
        [
            (0.92, 2.38),
            (0.58, 1.58),
            (0.10, 0.72),
            (-0.24, 0.14),
        ],
        U=U, th0=(-0.44, -0.90), th1=(-0.50, -0.86), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(_stroke(upper_stem_shade, _crescent_w(19.0, w_hair=1.15, u_peak=0.46, sig_l=0.24, sig_r=0.24, env_power=1.75, asym=-0.20), stroke_id="dp_upper_stem_shade", group="dp_core", start_taper=0.14, end_taper=0.18))

    # 2. WIDE ELEVATED HIGH-LEFT 'd' BOWL (generous diagonal stagger far left of stem!)
    d_bowl = _curve(
        [
            (0.16, 1.24),
            (-0.68, 1.38),
            (-1.46, 0.80),
            (-1.34, 0.14),
            (-0.62, 0.12),
            (-0.04, 0.62),
        ],
        U=U, th0=(-0.96, 0.24), th1=(0.64, 0.76), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(d_bowl, _crescent_w(28.0, w_hair=1.18, u_peak=0.46, sig_l=0.18, sig_r=0.19, env_power=1.75, asym=-0.52), stroke_id="d_bowl", group="dp_core", start_taper=0.14, end_taper=0.14))

    # SLENDER 52° diagonal Spencerian ascender loop (sleek oval hugging the slanted shaft — NOT a round B!)
    d_asc_loop = _curve(
        [
            (-0.18, 0.48),
            (0.42, 1.36),
            (1.16, 2.20),
            (1.18, 2.46),
            (0.84, 2.34),
            (0.24, 1.54),
        ],
        U=U, th0=(0.56, 0.82), th1=(-0.56, -0.82), n_coeffs=10, reg_d1=0.045, reg_d2=0.018,
    )
    st.append(_stroke(d_asc_loop, _crescent_w(9.5, w_hair=1.10, u_peak=0.30, sig_l=0.20, sig_r=0.24, env_power=1.75, asym=0.22), stroke_id="d_ascender_loop", group="dp_core", start_taper=0.16, end_taper=0.22))

    # 3. WIDE LOWER-RIGHT 'p' BOWL (distinctly lower & farther right than 'd'!)
    p_bowl = _curve(
        [
            (-0.34, -0.06),
            (0.44, 0.34),
            (1.26, 0.04),
            (1.18, -0.68),
            (0.44, -1.06),
            (-0.38, -0.94),
        ],
        U=U, th0=(0.86, 0.50), th1=(-0.96, 0.20), n_coeffs=10, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(p_bowl, _crescent_w(28.0, w_hair=1.18, u_peak=0.50, sig_l=0.18, sig_r=0.19, env_power=1.75, asym=0.52), stroke_id="p_bowl", group="dp_core", start_taper=0.14, end_taper=0.16))

    # 4. TANGENTIALLY STAGGERED OFF-HAND FOUNTAIN PLUME SPRAY crowning the slanted 'd' ascender!
    # Staggered launches along the top crown eliminate any spiky "palm-tree" pinch vertex!
    fountain_specs = [
        # Soft leftward sweeping curls launching tangentially from the upper shaft crown
        ([(0.78, 2.26), (0.34, 2.74), (-0.42, 2.86), (-0.98, 2.40)], (-0.44, 0.90), (-0.54, -0.84), 4.0),
        ([(0.92, 2.40), (0.58, 2.98), (-0.12, 3.16), (-0.64, 2.86)], (-0.28, 0.96), (-0.78, -0.62), 3.0),
        # Sweeping rightward cascading plumes fanning smoothly along the slanted crown
        ([(0.96, 2.40), (1.46, 2.92), (2.22, 2.84), (2.58, 2.12)], (0.48, 0.88), (0.32, -0.95), 4.8),
        ([(1.06, 2.38), (1.60, 3.08), (2.34, 3.06), (2.70, 2.48)], (0.52, 0.85), (0.38, -0.92), 3.6),
        ([(0.88, 2.36), (1.36, 3.22), (2.06, 3.38)], (0.36, 0.93), (0.94, 0.22), 2.6),
    ]
    for idx, (pts, t0, t1, pw) in enumerate(fountain_specs):
        cv = _curve(pts, U=U, th0=t0, th1=t1, n_coeffs=7, reg_d1=0.06, reg_d2=0.025)
        st.append(_stroke(cv, _crescent_w(pw, w_hair=0.74, u_peak=0.30, sig_l=0.22, sig_r=0.34, env_power=1.75, asym=0.18), stroke_id=f"top_fountain_plume_{idx+1}", group="p_feather", start_taper=0.12, end_taper=0.32))

    # 5. GRACEFULLY FLARING FEATHERED QUILL-TAIL BARBS sweeping clear of the lower 'p' scroll!
    tail_barbs = [
        (0.54, -44.0, 1.12, [-0.52, -0.96, -0.66, -0.20], 4.6),
        (0.60, -40.0, 1.18, [-0.52, -0.98, -0.68, -0.20], 3.8),
        (0.66, -34.0, 1.04, [-0.48, -0.90, -0.60, -0.16], 3.2),
        (0.72, -28.0, 0.84, [-0.42, -0.80, -0.52, -0.14], 2.6),
    ]
    for idx, (u_src, dth, len_u, kc, pw) in enumerate(tail_barbs):
        bx, by, bth = _eval_pt_th(main_axis, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_u * U, kc)
        st.append(_stroke(cv, _crescent_w(pw, w_hair=0.70, u_peak=u_p * 0.72, sig_l=sl, sig_r=sr, env_power=ep, asym=0.18), stroke_id=f"lower_tail_barb_{idx+1}", group="p_feather", start_taper=0.14, end_taper=0.32))

    # 6. DIAGONAL 52° GOSSAMER OFF-HAND OVAL HAIRLINE LOOPS wrapping upper 'd' and lower 'p'!
    oval_upper = _curve(
        [(-1.76, 0.94), (-0.78, 1.74), (0.72, 1.56), (1.38, 0.88), (0.58, 0.24), (-0.82, 0.08), (-1.74, 0.60)],
        U=U, th0=(0.48, 0.88), th1=(-0.45, 0.88), n_coeffs=12, reg_d1=0.045, reg_d2=0.018,
    )
    oval_lower = _curve(
        [(1.72, -0.02), (0.94, 0.56), (-0.52, 0.14), (-1.82, -0.68), (-2.18, -1.42), (-1.30, -1.58), (0.42, -1.00), (1.76, -0.36)],
        U=U, th0=(-0.50, 0.86), th1=(0.42, 0.90), n_coeffs=13, reg_d1=0.045, reg_d2=0.018,
    )
    st.append(_stroke(oval_upper, _hair_w(1.05), stroke_id="baroque_hairline_upper", group="flourish", start_taper=0.16, end_taper=0.22))
    st.append(_stroke(oval_lower, _hair_w(1.05), stroke_id="baroque_hairline_lower", group="flourish", start_taper=0.16, end_taper=0.22))

    return st


# ======================================================================================
# 5. BOTTOM-CENTER: WING-PLUME 'dp' (Four lush crescent-to-hairline Dennis wing plumes!)
# Lower-left asymmetric 'd' (higher) + 'p' (lower) sharing a curved quill stem, whose
# upper arcs expand seamlessly into four grand sweeping nested wing-feather crescents
# swelling darkly on the left arch and melting into gossamer upturned hairline tips!
# ======================================================================================
def build_dp_05_wing_plume(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 115.0
    st: list[StrokeSpec] = []

    # 1. Four sweeping nested Dennis wing crescents: rich left-arch crescent swell -> whip-fine hairline tip!
    wing_1 = _curve(
        [
            (-1.92, -0.84),
            (-1.66, -0.14),
            (-0.74, 0.72),
            (0.46, 1.18),
            (1.68, 1.48),
            (2.44, 1.98),
        ],
        U=U, th0=(0.24, 0.96), th1=(0.56, 0.82), n_coeffs=10, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(wing_1, _crescent_w(28.0, w_hair=1.15, u_peak=0.30, sig_l=0.18, sig_r=0.22, env_power=1.85, asym=-0.50), stroke_id="wing_plume_1", group="p_feather", start_taper=0.16, end_taper=0.30))

    wing_2 = _curve(
        [
            (-0.92, -0.14),
            (-0.18, 0.48),
            (0.76, 0.82),
            (1.68, 0.96),
            (2.36, 1.54),
        ],
        U=U, th0=(0.68, 0.72), th1=(0.62, 0.78), n_coeffs=9, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(wing_2, _crescent_w(23.0, w_hair=1.08, u_peak=0.30, sig_l=0.18, sig_r=0.22, env_power=1.85, asym=-0.46), stroke_id="wing_plume_2", group="p_feather", start_taper=0.14, end_taper=0.30))

    wing_3 = _curve(
        [
            (-0.88, -0.26),
            (-0.12, 0.16),
            (0.78, 0.34),
            (1.64, 0.48),
            (2.12, 0.96),
        ],
        U=U, th0=(0.82, 0.56), th1=(0.62, 0.78), n_coeffs=9, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(wing_3, _crescent_w(19.0, w_hair=1.02, u_peak=0.32, sig_l=0.18, sig_r=0.22, env_power=1.85, asym=-0.44), stroke_id="wing_plume_3", group="p_feather", start_taper=0.14, end_taper=0.30))

    wing_4 = _curve(
        [
            (-0.84, -0.44),
            (-0.08, -0.14),
            (0.78, -0.16),
            (1.48, -0.02),
            (1.78, 0.32),
        ],
        U=U, th0=(0.90, 0.40), th1=(0.64, 0.76), n_coeffs=8, reg_d1=0.055, reg_d2=0.022,
    )
    st.append(_stroke(wing_4, _crescent_w(15.0, w_hair=0.98, u_peak=0.34, sig_l=0.18, sig_r=0.22, env_power=1.85, asym=-0.40), stroke_id="wing_plume_4", group="p_feather", start_taper=0.14, end_taper=0.30))

    # 2. CLEAN HIGH-LEFT 'd' TEARDROP BOWL nestled inside the wing root (uncluttered bright eye!)
    d_bowl_outer = _curve(
        [
            (-0.74, 0.48),
            (-1.38, 0.14),
            (-1.90, -0.52),
            (-1.66, -0.96),
            (-1.02, -0.58),
            (-0.68, 0.10),
        ],
        U=U, th0=(-0.82, -0.56), th1=(0.40, 0.90), n_coeffs=10, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(d_bowl_outer, _crescent_w(26.0, w_hair=1.15, u_peak=0.44, sig_l=0.19, sig_r=0.20, env_power=1.75, asym=-0.50), stroke_id="d_bowl", group="dp_core", start_taper=0.14, end_taper=0.14))

    # 3. SHARED CURVING 'p' QUILL SHAFT descending smoothly down-left from the wing root to a needle point
    p_shaft = _curve(
        [
            (-0.56, -0.18),
            (-0.96, -0.66),
            (-1.38, -1.24),
            (-1.68, -1.94),
        ],
        U=U, th0=(-0.62, -0.78), th1=(-0.34, -0.94), n_coeffs=7, reg_d1=0.055, reg_d2=0.022,
    )
    st.append(_stroke(p_shaft, _crescent_w(16.0, w_hair=1.10, u_peak=0.36, sig_l=0.24, sig_r=0.34, env_power=1.70, asym=0.14), stroke_id="dp_shared_shaft", group="dp_core", start_taper=0.10, end_taper=0.28))

    # 4. LOWER-RIGHT 'p' TEARDROP BOWL nestled cleanly underneath the lower wing crescent
    p_bowl = _curve(
        [
            (-0.96, -0.66),
            (-0.46, -0.44),
            (0.02, -0.64),
            (-0.14, -1.06),
            (-0.66, -1.16),
            (-1.02, -0.98),
        ],
        U=U, th0=(0.86, 0.48), th1=(-0.86, 0.48), n_coeffs=9, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(_stroke(p_bowl, _crescent_w(19.0, w_hair=1.15, u_peak=0.52, sig_l=0.18, sig_r=0.19, env_power=1.75, asym=0.48), stroke_id="p_bowl", group="dp_core", start_taper=0.12, end_taper=0.16))

    p_trail = _curve(
        [(-0.22, -0.52), (0.38, -0.78), (0.98, -0.72), (1.36, -0.42)],
        U=U, th0=(0.90, -0.42), th1=(0.68, 0.72), n_coeffs=7, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(_stroke(p_trail, _hair_w(1.08), stroke_id="p_wing_tail_hairline", group="flourish", start_taper=0.12, end_taper=0.28))

    return st


# ======================================================================================
# 6. BOTTOM-RIGHT: PURE MINIMALIST CALLIGRAPHIC 'dp' (The Essence of the Gesture!)
# Literally 4 pure strokes with dramatic thick-to-hairline off-hand contrast:
# gently curving S-tapered shaft, lush asymmetric 'd' crescent with gossamer upper halo,
# and delicate poised lower-right 'p' teardrop crescent!
# ======================================================================================
def build_dp_06_minimal_gesture(prof: dict[str, Any]) -> list[StrokeSpec]:
    U = 135.0
    st: list[StrokeSpec] = []

    # 1. Whisper-slender, gently curving S-tapered shared shaft
    s_shaft = _curve(
        [
            (1.26, 1.92),
            (0.68, 1.64),
            (0.24, 1.00),
            (-0.04, 0.22),
            (-0.28, -0.58),
            (-0.74, -1.36),
            (-1.46, -1.80),
        ],
        U=U, th0=(-0.92, -0.34), th1=(-0.94, -0.30), n_coeffs=10, reg_d1=0.06, reg_d2=0.025,
    )
    st.append(
        _stroke(
            s_shaft,
            _crescent_w(9.6, w_hair=1.00, u_peak=0.45, sig_l=0.18, sig_r=0.18, env_power=1.90, asym=0.10),
            stroke_id="dp_shared_shaft",
            group="dp_core",
            start_taper=0.30,
            end_taper=0.30,
            start_min_ratio=0.04,
            end_min_ratio=0.04,
        )
    )

    # 2. LUSH HIGHER-LEFT 'd' BOWL — dramatic velvety dark crescent along lower-left belly,
    #    melting rapidly into whisper hairlines at top and bottom!
    d_bowl = _curve(
        [
            (0.06, 0.44),
            (-0.46, 0.48),
            (-1.06, 0.04),
            (-0.98, -0.56),
            (-0.46, -0.70),
            (0.04, -0.30),
            (0.24, 0.14),
        ],
        U=U, th0=(-0.98, 0.12), th1=(0.40, 0.90), n_coeffs=10, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(
        _stroke(
            d_bowl,
            _crescent_w(30.0, w_hair=1.02, u_peak=0.45, sig_l=0.16, sig_r=0.17, env_power=1.95, asym=-0.56),
            stroke_id="d_bowl",
            group="dp_core",
            start_taper=0.18,
            end_taper=0.22,
            start_min_ratio=0.05,
            end_min_ratio=0.05,
        )
    )

    # 3. Delicate concentric upper-left off-hand hairline halo echoing 'd's shoulder
    d_halo = _curve(
        [
            (0.20, 0.80),
            (-0.42, 0.84),
            (-1.06, 0.40),
            (-1.24, -0.22),
            (-0.96, -0.66),
        ],
        U=U, th0=(-0.98, 0.12), th1=(0.74, -0.66), n_coeffs=8, reg_d1=0.05, reg_d2=0.02,
    )
    st.append(_stroke(d_halo, _hair_w(1.02), stroke_id="d_upper_halo", group="flourish", start_taper=0.22, end_taper=0.24))

    # 4. POISED LOWER-RIGHT 'p' BOWL — refined, slightly lighter & more delicate dark right crescent!
    p_bowl = _curve(
        [
            (-0.18, -0.22),
            (0.22, 0.30),
            (0.76, 0.34),
            (0.92, -0.06),
            (0.64, -0.44),
            (0.16, -0.44),
            (-0.08, -0.32),
        ],
        U=U, th0=(0.56, 0.82), th1=(-0.90, 0.40), n_coeffs=10, reg_d1=0.04, reg_d2=0.016,
    )
    st.append(
        _stroke(
            p_bowl,
            _crescent_w(13.5, w_hair=1.00, u_peak=0.52, sig_l=0.16, sig_r=0.17, env_power=1.95, asym=0.50),
            stroke_id="p_bowl",
            group="dp_core",
            start_taper=0.18,
            end_taper=0.22,
            start_min_ratio=0.05,
            end_min_ratio=0.05,
        )
    )

    return st


# ======================================================================================
# FRAMING, RENDERING, DIRECT REFERENCE COMPARISON, & TEXT-FREE 2x3 SHEETS
# ======================================================================================
def _frame_document(
    strokes: list[StrokeSpec],
    *,
    pad_x: float = 52.0,
    pad_y: float = 52.0,
    background: str = WARM_WHITE,
    ink_color: str = RICH_BLACK_INK,
    name: str = "dp_monogram",
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Frame cleanly around each composition's true silhouette (preserving natural aspect ratios!)."""
    pts = []
    for st in strokes:
        assert st.intrinsic_spine is not None
        pts.append(evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=160)["xy"])
    all_xy = np.vstack(pts)
    # Add extra margin for wide strokes (like #3's inkdrop body)
    extra = 120.0 if any(s.group == "emblem_body" for s in strokes) else 26.0
    xmin, ymin = float(all_xy[:, 0].min()) - extra, float(all_xy[:, 1].min()) - extra
    xmax, ymax = float(all_xy[:, 0].max()) + extra, float(all_xy[:, 1].max()) + extra
    W = round(xmax - xmin + 2.0 * pad_x, 1)
    H = round(ymax - ymin + 2.0 * pad_y, 1)
    dx = -xmin + pad_x
    dy = -ymin + pad_y

    shifted = []
    for st in strokes:
        sc = st.model_copy(deep=True)
        assert sc.intrinsic_spine is not None
        sc.intrinsic_spine.x0 = round(sc.intrinsic_spine.x0 + dx, 4)
        sc.intrinsic_spine.y0 = round(sc.intrinsic_spine.y0 + dy, 4)
        shifted.append(sc)

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.1, max_width=360.0, nib_angle_deg=55.0)
    return DeplumeDocument(
        name=name,
        canvas=CanvasSpec(width=W, height=H, background=background, ink_color=ink_color),
        pens=[pen],
        strokes=shifted,
        metadata=metadata or {},
    )


def _recolor_doc(doc: DeplumeDocument, background: str, ink_color: str) -> DeplumeDocument:
    d2 = doc.model_copy(deep=True)
    d2.canvas.background = background
    d2.canvas.ink_color = ink_color
    return d2


def _render_hi_res(doc: DeplumeDocument, max_dim: int = 1000) -> np.ndarray:
    from deplume.render import svg_to_rgb

    sc = max_dim / max(doc.canvas.width, doc.canvas.height)
    w_px = max(1, int(round(doc.canvas.width * sc)))
    h_px = max(1, int(round(doc.canvas.height * sc)))
    svg = document_to_svg(doc)
    return svg_to_rgb(svg, width=w_px, height=h_px, background=doc.canvas.background)


def build_all_monograms(prof: dict[str, Any]) -> dict[str, DeplumeDocument]:
    meta_common = {
        "style_profile": prof["profile_id"],
        "representation": "first_class_intrinsic_bspline_kappa",
        "no_hobby_refit": True,
        "monogram_family": "offhand_dp_reference_study",
    }
    builders = [
        ("dp_01_medallion_whorl", build_dp_01_medallion_whorl),
        ("dp_02_offhand_plume", build_dp_02_offhand_plume),
        ("dp_03_inkdrop_feather", build_dp_03_inkdrop_feather),
        ("dp_04_baroque_scroll", build_dp_04_baroque_scroll),
        ("dp_05_wing_plume", build_dp_05_wing_plume),
        ("dp_06_minimal_gesture", build_dp_06_minimal_gesture),
    ]
    return {
        k: _frame_document(fn(prof), name=k, metadata={**meta_common, "variant": k})
        for k, fn in builders
    }


def _compose_text_free_2x3_sheet(
    docs: dict[str, DeplumeDocument],
    *,
    bg_hex: str,
    ink_hex: str,
    out_path: Path,
) -> np.ndarray:
    """Clean TEXT-FREE 2x3 gallery comparison sheet matching the reference layout."""
    keys = [
        "dp_01_medallion_whorl",
        "dp_02_offhand_plume",
        "dp_03_inkdrop_feather",
        "dp_04_baroque_scroll",
        "dp_05_wing_plume",
        "dp_06_minimal_gesture",
    ]
    bg_rgb = np.array(_hex_to_rgb(bg_hex), dtype=np.uint8)
    ink_rgb = np.array(_hex_to_rgb(ink_hex), dtype=np.float64)
    rule_rgb = np.round(0.91 * bg_rgb.astype(np.float64) + 0.09 * ink_rgb).astype(np.uint8)

    # Generous 2x3 gallery (wider center column to let horizontal #2 & #5 breathe!)
    col_ws = [860, 1260, 860]
    row_hs = [920, 960]
    gap = 52
    outer = 84
    W = outer * 2 + sum(col_ws) + gap * 2
    H = outer * 2 + sum(row_hs) + gap
    canvas = np.full((H, W, 3), bg_rgb, dtype=np.uint8)

    # Hairline gallery dividers (zero text)
    y_mid = outer + row_hs[0] + gap // 2
    x_1 = outer + col_ws[0] + gap // 2
    x_2 = outer + col_ws[0] + gap + col_ws[1] + gap // 2
    canvas[y_mid : y_mid + 2, outer : W - outer] = rule_rgb
    canvas[outer : H - outer, x_1 : x_1 + 2] = rule_rgb
    canvas[outer : H - outer, x_2 : x_2 + 2] = rule_rgb

    xs = [outer, outer + col_ws[0] + gap, outer + col_ws[0] + col_ws[1] + 2 * gap]
    ys = [outer, outer + row_hs[0] + gap]

    for idx, k in enumerate(keys):
        r, c = divmod(idx, 3)
        bw, bh = col_ws[c], row_hs[r]
        img = _render_hi_res(_recolor_doc(docs[k], bg_hex, ink_hex), max_dim=max(bw, bh))
        pad = 30
        ih, iw = img.shape[:2]
        sc = min((bw - 2 * pad) / max(iw, 1), (bh - 2 * pad) / max(ih, 1))
        nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        pil = Image.fromarray(img).resize((nw, nh), Image.Resampling.LANCZOS)
        ox = xs[c] + (bw - nw) // 2
        oy = ys[r] + (bh - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = np.asarray(pil)

    Image.fromarray(canvas).save(out_path, optimize=True)
    return canvas


def _render_direct_reference_comparison(docs: dict[str, DeplumeDocument]) -> None:
    """4-column direct audit sheet comparing Reference Trajectories | Our Unweighted Spines |
    Reference Shaded Ink | Our Inked Continuous-Width Render for every one of the 6 marks."""
    ref_t = np.asarray(Image.open(REF_TRAJ_PATH).convert("RGB")) if REF_TRAJ_PATH.exists() else None
    ref_s = np.asarray(Image.open(REF_SHADED_PATH).convert("RGB")) if REF_SHADED_PATH.exists() else None

    # Exact bounding boxes on the 1536x1024 reference sheets for each of the 6 compositions
    crops = {
        "dp_01_medallion_whorl": (0, 445, 0, 465),
        "dp_02_offhand_plume": (410, 1185, 25, 455),
        "dp_03_inkdrop_feather": (1160, 1536, 0, 465),
        "dp_04_baroque_scroll": (0, 480, 430, 1024),
        "dp_05_wing_plume": (510, 1105, 465, 1010),
        "dp_06_minimal_gesture": (1100, 1536, 485, 1005),
    }

    fig, axes = plt.subplots(len(docs), 4, figsize=(22, 4.1 * len(docs)), dpi=140)
    for row, (key, doc) in enumerate(docs.items()):
        x0, x1, y0, y1 = crops[key]
        ax_rt, ax_os, ax_rs, ax_oi = axes[row]

        if ref_t is not None:
            ax_rt.imshow(ref_t[y0:y1, x0:x1])
        ax_rt.set_title(f"{key} — Ref Pen Trajectories", fontsize=9.5, fontweight="bold")
        ax_rt.axis("off")

        ax_os.set_facecolor(WARM_WHITE)
        for st in doc.strokes:
            assert st.intrinsic_spine is not None
            ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=220)
            if st.polarity == "cutout":
                col, ls, lw = "#DC2626", "-", 1.6
            elif st.group == "emblem_body":
                col, ls, lw = "#6B7280", "--", 1.2
            elif st.group == "p_feather":
                col, ls, lw = "#C2410C", "-", 1.5
            elif st.group == "flourish":
                col, ls, lw = "#2563EB", "-", 1.2
            else:
                col, ls, lw = "#141316", "-", 1.65
            ax_os.plot(ev["xy"][:, 0], ev["xy"][:, 1], color=col, ls=ls, lw=lw)
        ax_os.set_xlim(0, doc.canvas.width)
        ax_os.set_ylim(doc.canvas.height, 0)
        ax_os.set_aspect("equal")
        ax_os.set_title(f"Our Unweighted Intrinsic Spines ({len(doc.strokes)})", fontsize=9.5, fontweight="bold")
        ax_os.grid(alpha=0.14)

        if ref_s is not None:
            ax_rs.imshow(ref_s[y0:y1, x0:x1])
        ax_rs.set_title("Ref Shaded Ink", fontsize=9.5, fontweight="bold")
        ax_rs.axis("off")

        ax_oi.imshow(_render_hi_res(doc, max_dim=780))
        ax_oi.set_title("Our Continuous-Width Ink Render", fontsize=9.5, fontweight="bold")
        ax_oi.axis("off")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "reference_vs_intrinsic_4col_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    prof = json.loads(PROFILE_PATH.read_text())
    docs = build_all_monograms(prof)
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.1, max_width=360.0, nib_angle_deg=55.0)

    report: dict[str, Any] = {
        "profile_id": prof["profile_id"],
        "palettes": {
            "light": {"bg": WARM_WHITE, "ink": RICH_BLACK_INK},
            "orange_dark": {"bg": DEEP_BLACK_BG, "ink": SKATE_EGG_ORANGE},
        },
        "monograms": {},
    }

    print("=== EXPORTING 6 REFERENCE-GROUNDED INTRINSIC 'dp' MONOGRAMS ===")
    for key, doc in docs.items():
        (SPEC_DIR / f"{key}.deplume.json").write_text(doc.to_json(indent=2))

        doc_light = _recolor_doc(doc, WARM_WHITE, RICH_BLACK_INK)
        doc_orange = _recolor_doc(doc, DEEP_BLACK_BG, SKATE_EGG_ORANGE)
        (SVG_DIR / f"{key}_black_on_warm_white.svg").write_text(document_to_svg(doc_light))
        (SVG_DIR / f"{key}_skate_egg_orange_on_black.svg").write_text(document_to_svg(doc_orange))
        (SVG_DIR / f"{key}_black_transparent.svg").write_text(document_to_svg(doc_light, background="none"))
        (SVG_DIR / f"{key}_skate_egg_orange_transparent.svg").write_text(document_to_svg(doc_orange, background="none"))

        a0 = render_document_alpha(doc)
        doc_ed = edit_stroke(doc, "dp_shared_shaft", dx=12.0, dy=-8.0, pressure_scale=1.15)
        a1 = render_document_alpha(doc_ed)
        editable = bool(float(np.abs(a1 - a0).sum()) > 10.0)
        all_first_class = all(s.intrinsic_spine is not None and s.continuous_width is not None and len(s.knots) == 0 for s in doc.strokes)

        worst_sp_pos, worst_sp_tan, worst_ed_pos = 0.0, 0.0, 0.0
        for st in doc.strokes:
            b = verify_stroke_export_bounds(st, pen)
            worst_sp_pos = max(worst_sp_pos, b["spine"]["pos_max_px"])
            worst_sp_tan = max(worst_sp_tan, b["spine"]["tan_max_deg"])
            worst_ed_pos = max(worst_ed_pos, b["left_edge"]["pos_max_px"], b["right_edge"]["pos_max_px"])

        report["monograms"][key] = {
            "n_strokes": len(doc.strokes),
            "canvas": [doc.canvas.width, doc.canvas.height],
            "all_first_class_intrinsic": all_first_class,
            "editable": editable,
            "worst_spine_pos_max_px": round(worst_sp_pos, 4),
            "worst_spine_tan_max_deg": round(worst_sp_tan, 3),
            "worst_edge_pos_max_px": round(worst_ed_pos, 4),
        }
        print(
            f"  {key:<24} | strokes={len(doc.strokes):2d} | first_class={all_first_class} | editable={editable} "
            f"| worst spine={worst_sp_pos:.4f}px/{worst_sp_tan:.2f}° | worst edge={worst_ed_pos:.4f}px"
        )

    (DIAG_DIR / "dp_export_bounds_report.json").write_text(json.dumps(report, indent=2))
    _render_direct_reference_comparison(docs)

    print("\n=== RENDERING CLEAN TEXT-FREE 2x3 COMPARISON SHEETS ===")
    sheet_l = _compose_text_free_2x3_sheet(
        docs, bg_hex=WARM_WHITE, ink_hex=RICH_BLACK_INK,
        out_path=OUT_DIR / "comparison_sheet_2x3_black_on_warm_white.png",
    )
    sheet_o = _compose_text_free_2x3_sheet(
        docs, bg_hex=DEEP_BLACK_BG, ink_hex=SKATE_EGG_ORANGE,
        out_path=OUT_DIR / "comparison_sheet_2x3_skate_egg_orange_on_black.png",
    )
    sh, sw = sheet_l.shape[:2]
    p_l = np.asarray(Image.fromarray(sheet_l).resize((sw // 2, sh // 2), Image.Resampling.LANCZOS))
    p_o = np.asarray(Image.fromarray(sheet_o).resize((sw // 2, sh // 2), Image.Resampling.LANCZOS))
    Image.fromarray(np.concatenate([p_l, p_o], axis=1)).save(OUT_DIR / "comparison_sheet_2x3_dual_palette.png", optimize=True)
    print("Saved reference-grounded 2x3 monogram sheets and 4-column audit to", OUT_DIR)


if __name__ == "__main__":
    main()
