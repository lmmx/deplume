"""Design six overlapping lowercase 'd' + 'p' ('dp') calligraphic monogram variations for Deplume,
all constructed directly in first-class intrinsic signed-curvature (``IntrinsicSpineSpec``) and
continuous-width (``ContinuousWidthSpec``) space calibrated against the Dennis 1896 ornamental
penmanship corpus priors.

Shared construction principle:
The ascending stem of lowercase ``d`` and descending stem of lowercase ``p`` fuse into a single
slanted quill-like axis, with their bowls curling in opposing directions (``d`` on the left,
``p`` on the right).

2x3 Grid Variations (zero Hobby refits, zero bitmap tracing, zero image generation):
Top row (left -> right):
1. ``dp_01_quill_axis``        — Opposing d and p bowls sharing a long slanted stem with delicate terminal loops.
2. ``dp_02_orbit``             — Same shared axis enclosed by two sweeping, interwoven oval flourishes.
3. ``dp_03_plume_crest``       — Ascender branches into tapered feather barbs, with a sweeping loop below.

Bottom row (left -> right):
4. ``dp_04_interlaced_ribbon`` — Compact figure-eight flourish binding the two letter bowls around their shared stem.
5. ``dp_05_feather_scroll``    — Elaborate looping monogram with a miniature feather unfurling inside the p bowl.
6. ``dp_06_crescent_quill``    — Two bold opposing crescents, sharply tapered shared shaft, restrained fan of feather
                                 barbs inside the p (cleanest standalone symbol & favicon hero).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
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
OUT_DIR = REPO / "brand" / "monograms_dp"
SVG_DIR = OUT_DIR / "svg"
SPEC_DIR = OUT_DIR / "specs"
DIAG_DIR = OUT_DIR / "diagnostics"
for _d in (OUT_DIR, SVG_DIR, SPEC_DIR, DIAG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Brand palettes
WARM_WHITE = "#FAF7F0"
RICH_BLACK_INK = "#141316"
DEEP_BLACK_BG = "#0B0A0D"
SKATE_EGG_ORANGE = "#F26A1B"


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@dataclass
class SlantFrame:
    """Slanted Spencerian/Dennis coordinate frame centered on the shared 'dp' quill axis."""

    H: float = 100.0
    slant_deg: float = 56.0

    @property
    def cot_slant(self) -> float:
        return 1.0 / math.tan(math.radians(self.slant_deg))

    @property
    def down_deg(self) -> float:
        return 180.0 - self.slant_deg

    @property
    def up_deg(self) -> float:
        return -self.slant_deg

    def pt(self, sx: float, sy: float) -> tuple[float, float]:
        return (self.H * (sx + self.cot_slant * sy), -self.H * sy)

    def dir_deg(self, dsx: float, dsy: float) -> float:
        dx = dsx + self.cot_slant * dsy
        dy = -dsy
        return math.degrees(math.atan2(dy, dx))


def _dennis_priors(prof: dict[str, Any]) -> tuple[float, float, float, float]:
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    return (
        float(reg2["u_peak"]["median"]),
        float(reg2["sig_l"]["median"]),
        float(reg2["sig_r"]["median"]),
        float(reg2["env_power"]["median"]),
    )


def _make_stroke(
    curve: IntrinsicCurvatureCurve,
    width_spec: ContinuousWidthSpec,
    *,
    stroke_id: str,
    group: str = "dp_core",
    start_taper: float = 0.08,
    end_taper: float = 0.08,
    start_min_ratio: float = 0.10,
    end_min_ratio: float = 0.10,
    sample_density: int = 180,
) -> StrokeSpec:
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id="default",
        intrinsic_spine=intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=sample_density),
        continuous_width=width_spec,
        closed=False,
        start_terminal=TerminalSpec(kind="taper", length=start_taper, min_width_ratio=start_min_ratio),
        end_terminal=TerminalSpec(kind="taper", length=end_taper, min_width_ratio=end_min_ratio),
    )


def _guide_stroke(
    frame: SlantFrame,
    pts_s: list[tuple[float, float]],
    *,
    th0_deg: float | None = None,
    th1_deg: float | None = None,
    mid_tan_deg: dict[int, float] | None = None,
    n_coeffs: int = 9,
    reg_d1: float = 0.04,
    reg_d2: float = 0.015,
) -> IntrinsicCurvatureCurve:
    pts_xy = [frame.pt(sx, sy) for sx, sy in pts_s]
    return compose_intrinsic_curve_from_guides(
        pts_xy,
        theta0_deg=th0_deg,
        theta1_deg=th1_deg,
        guide_tangents_deg=mid_tan_deg,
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
    ev = evaluate_intrinsic_spine_spec(spec, n_samples=240)
    u = ev["u"]
    x = float(np.interp(u_val, u, ev["xy"][:, 0]))
    y = float(np.interp(u_val, u, ev["xy"][:, 1]))
    th_deg = math.degrees(float(np.interp(u_val, u, ev["theta"])))
    return x, y, th_deg


def _build_shared_dp_core(
    frame: SlantFrame,
    *,
    stem_top: float = 2.05,
    stem_bot: float = -2.05,
    stem_w: float = 11.5,
    bowl_w: float = 11.0,
    w_hair: float = 1.55,
    bowl_rx: float = 0.88,
    d_y_shift: float = -0.10,
    p_y_shift: float = +0.10,
    bowl_ry: float = 0.54,
    stem_s_curve: float = 0.04,
    asym_bias: float = 0.34,
    bowl_env_power: float = 1.75,
) -> tuple[list[StrokeSpec], dict[str, IntrinsicCurvatureCurve]]:
    """Build the fused opposing 'd' (left) + 'p' (right) monogram along a shared slanted quill axis."""
    strokes: list[StrokeSpec] = []

    # 1. Shared slanted quill-like axis (subtle graceful S-poise, widest near center, tapered ends)
    w_axis = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=w_hair,
        theta_shade_deg=frame.down_deg,
        nib_exponent=1.8,
        env_coeffs=[stem_w],
        asym_swell_bias=0.04,
        u_peak=0.50,
        sig_l=0.34,
        sig_r=0.34,
        env_power=1.65,
        dir_blend=0.10,
    )
    shaft = _guide_stroke(
        frame,
        [
            (stem_s_curve, stem_top),
            (0.01, stem_top * 0.52),
            (0.00, 0.00),
            (-0.01, stem_bot * 0.52),
            (-stem_s_curve, stem_bot),
        ],
        th0_deg=frame.down_deg - 3.0,
        th1_deg=frame.down_deg + 3.0,
        n_coeffs=7,
        reg_d1=0.09,
        reg_d2=0.04,
    )
    strokes.append(
        _make_stroke(
            shaft, w_axis, stroke_id="dp_shared_shaft", group="dp_core",
            start_taper=0.20, end_taper=0.20, start_min_ratio=0.06, end_min_ratio=0.06,
        )
    )

    # 2. Left 'd' bowl: emerges cleanly from upper-left of shaft, sweeps boldly counter-clockwise
    #    around the left flank with a rich Dennis outer crescent swell, returns to lower-left of shaft
    w_d_bowl = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=w_hair * 0.90,
        theta_shade_deg=frame.down_deg,
        nib_exponent=1.8,
        env_coeffs=[bowl_w],
        asym_swell_bias=-asym_bias,  # swells outward to the LEFT (-N_L on ccw curve => outer edge!)
        u_peak=0.48,
        sig_l=0.24,
        sig_r=0.24,
        env_power=bowl_env_power,
        dir_blend=0.12,
    )
    d_bowl = _guide_stroke(
        frame,
        [
            (-0.01, d_y_shift + bowl_ry * 0.72),
            (-bowl_rx * 0.48, d_y_shift + bowl_ry),
            (-bowl_rx, d_y_shift + bowl_ry * 0.16),
            (-bowl_rx * 0.88, d_y_shift - bowl_ry * 0.78),
            (-bowl_rx * 0.36, d_y_shift - bowl_ry),
            (-0.01, d_y_shift - bowl_ry * 0.62),
        ],
        th0_deg=-152.0,
        th1_deg=-36.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(
        _make_stroke(
            d_bowl, w_d_bowl, stroke_id="d_bowl", group="dp_core",
            start_taper=0.12, end_taper=0.12, start_min_ratio=0.12, end_min_ratio=0.12,
        )
    )

    # 3. Right 'p' bowl: exact opposing calligraphic twin sweeping clockwise around the right flank
    #    with a matching rich Dennis outer crescent swell!
    w_p_bowl = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=w_hair * 0.90,
        theta_shade_deg=frame.down_deg,
        nib_exponent=1.8,
        env_coeffs=[bowl_w],
        asym_swell_bias=+asym_bias,  # swells outward to the RIGHT (+N_L on cw curve => outer edge!)
        u_peak=0.48,
        sig_l=0.24,
        sig_r=0.24,
        env_power=bowl_env_power,
        dir_blend=0.12,
    )
    p_bowl = _guide_stroke(
        frame,
        [
            (0.01, p_y_shift + bowl_ry * 0.62),
            (bowl_rx * 0.36, p_y_shift + bowl_ry),
            (bowl_rx * 0.88, p_y_shift + bowl_ry * 0.78),
            (bowl_rx, p_y_shift - bowl_ry * 0.16),
            (bowl_rx * 0.48, p_y_shift - bowl_ry),
            (0.01, p_y_shift - bowl_ry * 0.72),
        ],
        th0_deg=frame.dir_deg(0.36, 0.78),
        th1_deg=-152.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(
        _make_stroke(
            p_bowl, w_p_bowl, stroke_id="p_bowl", group="dp_core",
            start_taper=0.12, end_taper=0.12, start_min_ratio=0.12, end_min_ratio=0.12,
        )
    )

    return strokes, {"shaft": shaft, "d_bowl": d_bowl, "p_bowl": p_bowl}


# ======================================================================================
# 1. QUILL AXIS (Top-Left)
# Opposing d and p bowls share a long, slanted stem with delicate tangential terminal loops.
# ======================================================================================
def build_dp_01_quill_axis(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=55.0)
    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=2.02,
        stem_bot=-2.02,
        stem_w=12.2,
        bowl_w=12.8,
        w_hair=1.60,
        bowl_rx=0.92,
        d_y_shift=-0.10,
        p_y_shift=+0.10,
        bowl_ry=0.58,
        stem_s_curve=0.04,
        asym_bias=0.38,
    )
    w_loop = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.25, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[4.0], asym_swell_bias=0.16,
        u_peak=0.42, sig_l=0.28, sig_r=0.28, env_power=1.7, dir_blend=0.0,
    )
    # Silky tangential Spencerian ascender terminal loop curving gracefully over and back across the axis
    top_loop = _guide_stroke(
        frame,
        [
            (0.04, 1.98),
            (0.10, 2.38),
            (0.32, 2.52),
            (0.46, 2.26),
            (0.24, 1.94),
            (-0.24, 1.72),
        ],
        th0_deg=frame.up_deg - 3.0,
        th1_deg=-168.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(top_loop, w_loop, stroke_id="top_terminal_loop", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.32, end_min_ratio=0.04))

    # Point-symmetric opposing descender terminal loop at bottom
    bot_loop = _guide_stroke(
        frame,
        [
            (-0.04, -1.98),
            (-0.10, -2.38),
            (-0.32, -2.52),
            (-0.46, -2.26),
            (-0.24, -1.94),
            (0.24, -1.72),
        ],
        th0_deg=frame.down_deg - 3.0,
        th1_deg=12.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(bot_loop, w_loop, stroke_id="bot_terminal_loop", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.32, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# 2. ORBIT (Top-Center)
# The same shared axis enclosed by two sweeping, tangential interwoven oval flourishes.
# ======================================================================================
def build_dp_02_orbit(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=55.0)
    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=1.78,
        stem_bot=-1.78,
        stem_w=13.2,
        bowl_w=14.0,
        w_hair=1.65,
        bowl_rx=0.92,
        d_y_shift=-0.10,
        p_y_shift=+0.10,
        bowl_ry=0.58,
        stem_s_curve=0.04,
        asym_bias=0.40,
    )
    w_orbit = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.30, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[6.6], asym_swell_bias=0.24,
        u_peak=0.38, sig_l=0.26, sig_r=0.28, env_power=1.75, dir_blend=0.0,
    )

    # Orbit 1: launches TANGENTIALLY out of the top quill tip (zero V-corner!), sweeps generously
    #          over the crown and counter-clockwise around the left flank as a tilted penman's cartouche!
    orbit_1 = _guide_stroke(
        frame,
        [
            (0.04, 1.74),
            (0.14, 2.08),
            (-0.42, 2.18),
            (-1.28, 1.56),
            (-1.72, 0.24),
            (-1.34, -1.08),
            (-0.36, -1.68),
            (0.84, -1.38),
            (1.48, -0.44),
            (1.30, 0.56),
        ],
        th0_deg=frame.up_deg - 3.0,
        th1_deg=-104.0,
        n_coeffs=14,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(orbit_1, w_orbit, stroke_id="orbit_oval_upper", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.26, end_min_ratio=0.04))

    # Orbit 2: exact point-symmetric opposing interwoven oval launching tangentially from bottom tip!
    orbit_2 = _guide_stroke(
        frame,
        [
            (-0.04, -1.74),
            (-0.14, -2.08),
            (0.42, -2.18),
            (1.28, -1.56),
            (1.72, -0.24),
            (1.34, 1.08),
            (0.36, 1.68),
            (-0.84, 1.38),
            (-1.48, 0.44),
            (-1.30, -0.56),
        ],
        th0_deg=frame.down_deg - 3.0,
        th1_deg=76.0,
        n_coeffs=14,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(orbit_2, w_orbit, stroke_id="orbit_oval_lower", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.26, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# 3. PLUME CREST (Top-Right)
# The ascender branches into tapered feather barbs, with a silky sweeping loop below.
# ======================================================================================
def build_dp_03_plume_crest(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=54.0)
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    H = frame.H

    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=1.52,
        stem_bot=-1.64,
        stem_w=12.4,
        bowl_w=12.8,
        w_hair=1.55,
        bowl_rx=0.90,
        d_y_shift=-0.12,
        p_y_shift=+0.10,
        bowl_ry=0.56,
        stem_s_curve=0.04,
        asym_bias=0.38,
    )

    # 1. Arching feather rachis continuing tangentially upward-right from the ascender stem
    w_rachis = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.95, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[6.4], asym_swell_bias=0.12,
        u_peak=0.20, sig_l=0.18, sig_r=0.40, env_power=1.65, dir_blend=0.0,
    )
    crest = _guide_stroke(
        frame,
        [
            (0.03, 1.32),
            (0.18, 1.94),
            (0.64, 2.50),
            (1.38, 2.72),
        ],
        th0_deg=frame.up_deg - 2.0,
        th1_deg=-8.0,
        n_coeffs=6,
        reg_d1=0.09,
        reg_d2=0.04,
    )
    strokes.append(_make_stroke(crest, w_rachis, stroke_id="ascender_plume_rachis", group="p_feather", start_taper=0.05, end_taper=0.28, start_min_ratio=0.34, end_min_ratio=0.04))

    # 2. Airy tapered bilateral Dennis feather barbs branching cleanly off the ascender rachis
    w_b_bold = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.72, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[7.4], asym_swell_bias=0.26,
        u_peak=u_peak_d * 0.84, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_b_med = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.68, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[5.2], asym_swell_bias=0.22,
        u_peak=u_peak_d * 0.82, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_b_fine = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.64, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[3.2], asym_swell_bias=0.16,
        u_peak=u_peak_d * 0.78, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    barbs = [
        # Left/upper inner vane with wide airy negative-space channels
        (0.16, -38.0, 1.36, [1.00, 1.54, 0.96, 0.24], w_b_med),
        (0.36, -31.0, 1.28, [0.88, 1.32, 0.78, 0.18], w_b_fine),
        (0.56, -22.0, 0.96, [0.72, 1.04, 0.58, 0.12], w_b_fine),
        # Right/lower outer vane blades sweeping generously right to balance the bottom loop
        (0.18,  36.0, 1.66, [-0.28, -0.58, -0.34, -0.06], w_b_bold),
        (0.35,  29.0, 1.58, [-0.30, -0.60, -0.36, -0.06], w_b_bold),
        (0.54,  20.0, 1.24, [-0.32, -0.60, -0.36, -0.06], w_b_med),
    ]
    for idx, (u_src, dth, len_h, kc, wsp) in enumerate(barbs):
        bx, by, bth = _eval_pt_th(crest, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        strokes.append(_make_stroke(cv, wsp, stroke_id=f"plume_crest_barb_{idx+1}", group="p_feather", start_taper=0.14, end_taper=0.28, start_min_ratio=0.08, end_min_ratio=0.04))

    # 3. Seamless tangential sweeping off-hand loop below the descender cradling the monogram!
    w_sweep = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.22, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[7.8], asym_swell_bias=0.26,
        u_peak=0.44, sig_l=0.26, sig_r=0.28, env_power=1.75, dir_blend=0.0,
    )
    bot_sweep = _guide_stroke(
        frame,
        [
            (-0.03, -1.56),
            (-0.18, -2.14),
            (0.08, -2.58),
            (1.06, -2.30),
            (1.68, -1.52),
            (1.36, -0.96),
            (0.40, -1.08),
        ],
        th0_deg=frame.down_deg + 3.0,
        th1_deg=-170.0,
        n_coeffs=11,
        reg_d1=0.055,
        reg_d2=0.022,
    )
    strokes.append(_make_stroke(bot_sweep, w_sweep, stroke_id="descender_sweeping_loop", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.28, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# 4. INTERLACED RIBBON (Bottom-Left)
# A pure, compact figure-eight calligraphic ribbon binding the two letter bowls tightly
# around their shared stem (zero sharp kite corners!).
# ======================================================================================
def build_dp_04_interlaced_ribbon(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=56.0)
    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=1.86,
        stem_bot=-1.86,
        stem_w=13.0,
        bowl_w=12.6,
        w_hair=1.55,
        bowl_rx=0.84,
        d_y_shift=-0.10,
        p_y_shift=+0.10,
        bowl_ry=0.52,
        stem_s_curve=0.03,
        asym_bias=0.38,
    )

    # Pure, compact figure-eight (∞ / lemniscate) calligraphic ribbon weaving snugly around
    # BOTH bowls and crossing delicately across the shared shaft at the center!
    # Constructed as two seamless point-symmetric interwoven half-ribbons (upper-right lobe
    # and lower-left lobe) so the figure-eight swells cleanly on its outer arcs and thins to
    # gossamer hairline as it threads across the shared stem!
    w_rib_lobe = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.30, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[6.2], asym_swell_bias=0.24,
        u_peak=0.44, sig_l=0.24, sig_r=0.26, env_power=1.75, dir_blend=0.0,
    )
    # Right/upper lobe of the figure-eight wrapping smoothly over the 'p' bowl and threading through center
    rib_right = _guide_stroke(
        frame,
        [
            (-0.62, -0.34),
            (0.00, 0.00),
            (0.56, 0.88),
            (1.22, 0.92),
            (1.38, 0.20),
            (0.92, -0.62),
            (0.18, -0.84),
            (-0.44, -0.58),
        ],
        th0_deg=-26.0,
        th1_deg=-152.0,
        n_coeffs=13,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    # Left/lower lobe of the figure-eight wrapping smoothly around the 'd' bowl (exact 180° twin!)
    rib_left = _guide_stroke(
        frame,
        [
            (0.62, 0.34),
            (0.00, 0.00),
            (-0.56, -0.88),
            (-1.22, -0.92),
            (-1.38, -0.20),
            (-0.92, 0.62),
            (-0.18, 0.84),
            (0.44, 0.58),
        ],
        th0_deg=154.0,
        th1_deg=28.0,
        n_coeffs=13,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(rib_right, w_rib_lobe, stroke_id="figure_eight_lobe_p", group="flourish", start_taper=0.16, end_taper=0.22, start_min_ratio=0.08, end_min_ratio=0.05))
    strokes.append(_make_stroke(rib_left, w_rib_lobe, stroke_id="figure_eight_lobe_d", group="flourish", start_taper=0.16, end_taper=0.22, start_min_ratio=0.08, end_min_ratio=0.05))

    return strokes


# ======================================================================================
# 5. FEATHER SCROLL (Bottom-Center)
# An elaborate looping monogram with a jewel-like miniature feather unfurling inside p.
# ======================================================================================
def build_dp_05_feather_scroll(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=54.0)
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    H = frame.H

    # Spacious opposing bowls (generous bright p counter cradling the unfurling miniature feather!)
    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=1.80,
        stem_bot=-1.80,
        stem_w=11.8,
        bowl_w=12.4,
        w_hair=1.48,
        bowl_rx=1.10,
        d_y_shift=-0.10,
        p_y_shift=+0.12,
        bowl_ry=0.70,
        stem_s_curve=0.04,
        asym_bias=0.38,
    )

    w_scroll_bold = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.18, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[7.0], asym_swell_bias=0.24,
        u_peak=0.42, sig_l=0.26, sig_r=0.28, env_power=1.75, dir_blend=0.0,
    )
    w_scroll_fine = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.08, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[3.8], asym_swell_bias=0.16,
        u_peak=0.46, sig_l=0.26, sig_r=0.28, env_power=1.75, dir_blend=0.0,
    )
    # Elaborate tangential upper Dennis scroll curling generously around top-left
    upper_scroll = _guide_stroke(
        frame,
        [
            (0.04, 1.74),
            (0.32, 2.34),
            (-0.08, 2.68),
            (-1.04, 2.30),
            (-1.58, 1.44),
            (-1.24, 0.86),
            (-0.44, 1.06),
        ],
        th0_deg=frame.up_deg - 3.0,
        th1_deg=12.0,
        n_coeffs=11,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    strokes.append(_make_stroke(upper_scroll, w_scroll_bold, stroke_id="scroll_upper_outer", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.26, end_min_ratio=0.04))

    upper_inner = _guide_stroke(
        frame,
        [
            (0.16, 2.16),
            (-0.44, 2.30),
            (-1.12, 1.80),
            (-1.24, 1.22),
        ],
        th0_deg=-152.0,
        th1_deg=92.0,
        n_coeffs=8,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(upper_inner, w_scroll_fine, stroke_id="scroll_upper_inner", group="flourish", start_taper=0.18, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04))

    # Opposing lower Dennis scroll sweeping under bottom-right
    lower_scroll = _guide_stroke(
        frame,
        [
            (-0.04, -1.74),
            (-0.32, -2.34),
            (0.08, -2.68),
            (1.04, -2.30),
            (1.58, -1.44),
            (1.24, -0.86),
            (0.44, -1.06),
        ],
        th0_deg=frame.down_deg - 3.0,
        th1_deg=-168.0,
        n_coeffs=11,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    strokes.append(_make_stroke(lower_scroll, w_scroll_bold, stroke_id="scroll_lower_outer", group="flourish", start_taper=0.04, end_taper=0.28, start_min_ratio=0.26, end_min_ratio=0.04))

    lower_inner = _guide_stroke(
        frame,
        [
            (-0.16, -2.16),
            (0.44, -2.30),
            (1.12, -1.80),
            (1.24, -1.22),
        ],
        th0_deg=28.0,
        th1_deg=-88.0,
        n_coeffs=8,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(lower_inner, w_scroll_fine, stroke_id="scroll_lower_inner", group="flourish", start_taper=0.18, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04))

    # MINIATURE FEATHER UNFURLING CLEARLY INSIDE THE SPACIOUS 'p' BOWL!
    w_mini_rachis = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.76, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[3.4], asym_swell_bias=0.08,
        u_peak=0.24, sig_l=0.20, sig_r=0.38, env_power=1.6, dir_blend=0.0,
    )
    w_mini_barb = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.62, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[3.4], asym_swell_bias=0.20,
        u_peak=u_peak_d * 0.80, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    mini_rachis = _guide_stroke(
        frame,
        [
            (0.06, -0.34),
            (0.32,  0.00),
            (0.64,  0.30),
            (0.94,  0.50),
        ],
        th0_deg=frame.dir_deg(0.54, 0.78),
        th1_deg=-16.0,
        n_coeffs=6,
        reg_d1=0.10,
        reg_d2=0.04,
    )
    strokes.append(_make_stroke(mini_rachis, w_mini_rachis, stroke_id="mini_feather_rachis", group="p_feather", start_taper=0.06, end_taper=0.30, start_min_ratio=0.36, end_min_ratio=0.04))

    mini_barbs = [
        # Upper-left inner micro-vane (wider flared spread so every barb breathes!)
        (0.22, -44.0, 0.54, [1.35, 2.05, 1.25, 0.28]),
        (0.46, -36.0, 0.46, [1.20, 1.75, 1.05, 0.22]),
        # Lower-right outer micro-vane
        (0.20,  42.0, 0.58, [-0.50, -0.95, -0.58, -0.10]),
        (0.40,  34.0, 0.52, [-0.50, -0.95, -0.58, -0.10]),
        (0.60,  24.0, 0.38, [-0.50, -0.90, -0.54, -0.10]),
    ]
    for idx, (u_src, dth, len_h, kc) in enumerate(mini_barbs):
        bx, by, bth = _eval_pt_th(mini_rachis, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        strokes.append(_make_stroke(cv, w_mini_barb, stroke_id=f"mini_feather_barb_{idx+1}", group="p_feather", start_taper=0.12, end_taper=0.28, start_min_ratio=0.10, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# 6. CRESCENT QUILL (Bottom-Right)  ★ THE CLEANEST STANDALONE SYMBOL
# Two bold opposing crescents, a sharply tapered shared shaft, and a restrained, airy
# fan of feather barbs inside the p. Razor-sharp from billboard to 16px favicon!
# ======================================================================================
def build_dp_06_crescent_quill(prof: dict[str, Any]) -> list[StrokeSpec]:
    frame = SlantFrame(H=100.0, slant_deg=58.0)
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    H = frame.H

    strokes, _ = _build_shared_dp_core(
        frame,
        stem_top=1.96,
        stem_bot=-1.96,
        stem_w=17.0,
        bowl_w=23.5,
        w_hair=1.80,
        bowl_rx=1.00,
        d_y_shift=-0.10,
        p_y_shift=+0.10,
        bowl_ry=0.64,
        stem_s_curve=0.02,
        asym_bias=0.56,
        bowl_env_power=1.60,
    )

    # Restrained, crisp 4-barb feather fan spreading cleanly across the bright 'p' counter
    # with generous airy white negative-space channels between every tapered barb!
    w_fan_bold = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.80, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[5.4], asym_swell_bias=0.22,
        u_peak=u_peak_d * 0.78, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_fan_med = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.76, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[4.0], asym_swell_bias=0.18,
        u_peak=u_peak_d * 0.78, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    fan_specs = [
        (-0.08, frame.dir_deg(0.32, 0.90), 0.72, [0.46, 0.84, 0.56, 0.12], w_fan_med),
        (-0.18, frame.dir_deg(0.56, 0.76), 0.86, [0.22, 0.48, 0.34, 0.08], w_fan_bold),
        (-0.28, frame.dir_deg(0.78, 0.56), 0.82, [0.06, 0.22, 0.18, 0.04], w_fan_bold),
        (-0.38, frame.dir_deg(0.94, 0.28), 0.64, [-0.14, -0.32, -0.22, -0.04], w_fan_med),
    ]
    for idx, (sy0, th0, len_h, kc, wsp) in enumerate(fan_specs):
        bx, by = frame.pt(0.05, sy0)
        cv = _barb_curve(bx, by, th0, len_h * H, kc)
        strokes.append(_make_stroke(cv, wsp, stroke_id=f"crescent_p_barb_{idx+1}", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# FRAMING, RENDERING, 2x3 TEXT-FREE SHEETS, FAVICON TESTS & DIAGNOSTICS
# ======================================================================================
def _frame_square_document(
    strokes: list[StrokeSpec],
    *,
    pad: float = 44.0,
    background: str = WARM_WHITE,
    ink_color: str = RICH_BLACK_INK,
    name: str = "dp_monogram",
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Frame a standalone monogram cleanly centered in a generous balanced canvas."""
    pts = []
    for st in strokes:
        assert st.intrinsic_spine is not None
        pts.append(evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=160)["xy"])
    all_xy = np.vstack(pts)
    xmin, ymin = float(all_xy[:, 0].min()), float(all_xy[:, 1].min())
    xmax, ymax = float(all_xy[:, 0].max()), float(all_xy[:, 1].max())
    bw = xmax - xmin
    bh = ymax - ymin
    side = round(max(bw, bh) + 2.0 * pad, 1)
    dx = (side - bw) * 0.5 - xmin
    dy = (side - bh) * 0.5 - ymin

    shifted = []
    for st in strokes:
        sc = st.model_copy(deep=True)
        assert sc.intrinsic_spine is not None
        sc.intrinsic_spine.x0 = round(sc.intrinsic_spine.x0 + dx, 4)
        sc.intrinsic_spine.y0 = round(sc.intrinsic_spine.y0 + dy, 4)
        shifted.append(sc)

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=30.0, nib_angle_deg=56.0)
    return DeplumeDocument(
        name=name,
        canvas=CanvasSpec(width=side, height=side, background=background, ink_color=ink_color),
        pens=[pen],
        strokes=shifted,
        metadata=metadata or {},
    )


def _recolor_doc(doc: DeplumeDocument, background: str, ink_color: str) -> DeplumeDocument:
    d2 = doc.model_copy(deep=True)
    d2.canvas.background = background
    d2.canvas.ink_color = ink_color
    return d2


def _render_hi_res(doc: DeplumeDocument, size_px: int = 960) -> np.ndarray:
    from deplume.render import svg_to_rgb

    svg = document_to_svg(doc)
    return svg_to_rgb(svg, width=size_px, height=size_px, background=doc.canvas.background)


def build_all_monograms(prof: dict[str, Any]) -> dict[str, DeplumeDocument]:
    meta_common = {
        "style_profile": prof["profile_id"],
        "representation": "first_class_intrinsic_bspline_kappa",
        "no_hobby_refit": True,
        "monogram_family": "overlapping_dp_quill_axis",
    }
    builders = [
        ("dp_01_quill_axis", build_dp_01_quill_axis),
        ("dp_02_orbit", build_dp_02_orbit),
        ("dp_03_plume_crest", build_dp_03_plume_crest),
        ("dp_04_interlaced_ribbon", build_dp_04_interlaced_ribbon),
        ("dp_05_feather_scroll", build_dp_05_feather_scroll),
        ("dp_06_crescent_quill", build_dp_06_crescent_quill),
    ]
    out: dict[str, DeplumeDocument] = {}
    for key, fn in builders:
        out[key] = _frame_square_document(fn(prof), pad=46.0, name=key, metadata={**meta_common, "variant": key})
    return out


def _compose_text_free_2x3_sheet(
    docs: dict[str, DeplumeDocument],
    *,
    bg_hex: str,
    ink_hex: str,
    out_path: Path,
) -> np.ndarray:
    """Pure TEXT-FREE 2x3 comparison sheet (top: 1, 2, 3; bottom: 4, 5, 6)."""
    keys = [
        "dp_01_quill_axis",
        "dp_02_orbit",
        "dp_03_plume_crest",
        "dp_04_interlaced_ribbon",
        "dp_05_feather_scroll",
        "dp_06_crescent_quill",
    ]
    bg_rgb = np.array(_hex_to_rgb(bg_hex), dtype=np.uint8)
    ink_rgb = np.array(_hex_to_rgb(ink_hex), dtype=np.float64)
    rule_rgb = np.round(0.90 * bg_rgb.astype(np.float64) + 0.10 * ink_rgb).astype(np.uint8)

    cell = 880
    gap = 56
    outer = 88
    W = outer * 2 + cell * 3 + gap * 2
    H = outer * 2 + cell * 2 + gap
    canvas = np.full((H, W, 3), bg_rgb, dtype=np.uint8)

    # Subtle 10%-contrast hairline gallery dividers (zero text)
    y_mid = outer + cell + gap // 2
    x_1 = outer + cell + gap // 2
    x_2 = outer + cell * 2 + gap + gap // 2
    canvas[y_mid : y_mid + 2, outer : W - outer] = rule_rgb
    canvas[outer : H - outer, x_1 : x_1 + 2] = rule_rgb
    canvas[outer : H - outer, x_2 : x_2 + 2] = rule_rgb

    for idx, k in enumerate(keys):
        r, c = divmod(idx, 3)
        ox = outer + c * (cell + gap)
        oy = outer + r * (cell + gap)
        img = _render_hi_res(_recolor_doc(docs[k], bg_hex, ink_hex), size_px=cell - 48)
        pad_in = 24
        canvas[oy + pad_in : oy + pad_in + img.shape[0], ox + pad_in : ox + pad_in + img.shape[1]] = img

    Image.fromarray(canvas).save(out_path, optimize=True)
    return canvas


def _render_favicon_test_sheet(docs: dict[str, DeplumeDocument]) -> None:
    """Render true small-size favicon stress tests (64px, 32px, 24px, 16px) for all 6 monograms."""
    keys = [
        ("dp_01_quill_axis", "1. Quill Axis"),
        ("dp_02_orbit", "2. Orbit"),
        ("dp_03_plume_crest", "3. Plume Crest"),
        ("dp_04_interlaced_ribbon", "4. Interlaced Ribbon"),
        ("dp_05_feather_scroll", "5. Feather Scroll"),
        ("dp_06_crescent_quill", "6. Crescent Quill"),
    ]
    sizes = [64, 32, 24, 16]
    fig, axes = plt.subplots(len(keys), len(sizes) * 2, figsize=(20, 15.5), dpi=140)
    for r, (k, title) in enumerate(keys):
        hi_l = _render_hi_res(_recolor_doc(docs[k], WARM_WHITE, RICH_BLACK_INK), size_px=512)
        hi_o = _render_hi_res(_recolor_doc(docs[k], DEEP_BLACK_BG, SKATE_EGG_ORANGE), size_px=512)
        for ci, sz in enumerate(sizes):
            sm_l = Image.fromarray(hi_l).resize((sz, sz), Image.Resampling.LANCZOS).resize((192, 192), Image.Resampling.NEAREST)
            sm_o = Image.fromarray(hi_o).resize((sz, sz), Image.Resampling.LANCZOS).resize((192, 192), Image.Resampling.NEAREST)
            ax_l = axes[r, ci]
            ax_o = axes[r, ci + len(sizes)]
            ax_l.imshow(np.asarray(sm_l))
            ax_o.imshow(np.asarray(sm_o))
            if r == 0:
                ax_l.set_title(f"{sz}px (Light)", fontsize=10, fontweight="bold")
                ax_o.set_title(f"{sz}px (Orange)", fontsize=10, fontweight="bold")
            if ci == 0:
                ax_l.set_ylabel(title, fontsize=10, fontweight="bold", rotation=0, ha="right", va="center", labelpad=10)
            ax_l.set_xticks([])
            ax_l.set_yticks([])
            ax_o.set_xticks([])
            ax_o.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "favicon_tests_all_6.png", bbox_inches="tight")
    plt.close(fig)


def _render_diagnostics(docs: dict[str, DeplumeDocument]) -> None:
    fig, axes = plt.subplots(len(docs), 2, figsize=(14, 3.8 * len(docs)), dpi=140)
    for row, (key, doc) in enumerate(docs.items()):
        ax_s, ax_i = axes[row]
        ax_s.set_facecolor(WARM_WHITE)
        for st in doc.strokes:
            assert st.intrinsic_spine is not None
            ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=220)
            col = "#C2410C" if st.group == "p_feather" else ("#2563EB" if st.group == "flourish" else "#141316")
            lw = 1.6 if st.group == "dp_core" else 1.35
            ax_s.plot(ev["xy"][:, 0], ev["xy"][:, 1], color=col, lw=lw)
        ax_s.set_xlim(0, doc.canvas.width)
        ax_s.set_ylim(doc.canvas.height, 0)
        ax_s.set_aspect("equal")
        ax_s.set_title(f"{key} — Unweighted Intrinsic Spines ({len(doc.strokes)} strokes)", fontsize=10, fontweight="bold")
        ax_s.grid(alpha=0.16)

        ax_i.imshow(_render_hi_res(doc, size_px=640))
        ax_i.set_title(f"{key} — Inked Continuous-Width Render", fontsize=10, fontweight="bold")
        ax_i.axis("off")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "dp_spines_and_inked_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    prof = json.loads(PROFILE_PATH.read_text())
    docs = build_all_monograms(prof)
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=30.0, nib_angle_deg=56.0)

    report: dict[str, Any] = {
        "profile_id": prof["profile_id"],
        "palettes": {
            "light": {"bg": WARM_WHITE, "ink": RICH_BLACK_INK},
            "orange_dark": {"bg": DEEP_BLACK_BG, "ink": SKATE_EGG_ORANGE},
        },
        "monograms": {},
    }

    print("=== EXPORTING 6 OVERLAPPING 'dp' MONOGRAM SPECS & CLEAN SVGs ===")
    for key, doc in docs.items():
        (SPEC_DIR / f"{key}.deplume.json").write_text(doc.to_json(indent=2))

        doc_light = _recolor_doc(doc, WARM_WHITE, RICH_BLACK_INK)
        doc_orange = _recolor_doc(doc, DEEP_BLACK_BG, SKATE_EGG_ORANGE)
        (SVG_DIR / f"{key}_black_on_warm_white.svg").write_text(document_to_svg(doc_light))
        (SVG_DIR / f"{key}_skate_egg_orange_on_black.svg").write_text(document_to_svg(doc_orange))
        (SVG_DIR / f"{key}_black_transparent.svg").write_text(
            document_to_svg(doc_light).replace(f'fill="{WARM_WHITE}"', 'fill="none"')
        )
        (SVG_DIR / f"{key}_skate_egg_orange_transparent.svg").write_text(
            document_to_svg(doc_orange).replace(f'fill="{DEEP_BLACK_BG}"', 'fill="none"')
        )

        a0 = render_document_alpha(doc)
        doc_ed = edit_stroke(doc, "dp_shared_shaft", dx=10.0, dy=-6.0, pressure_scale=1.15)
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
            f"  {key:<26} | strokes={len(doc.strokes):2d} | first_class={all_first_class} | editable={editable} "
            f"| worst spine={worst_sp_pos:.4f}px/{worst_sp_tan:.2f}° | worst edge={worst_ed_pos:.4f}px"
        )

    (DIAG_DIR / "dp_export_bounds_report.json").write_text(json.dumps(report, indent=2))
    _render_diagnostics(docs)
    _render_favicon_test_sheet(docs)

    print("\n=== RENDERING TEXT-FREE 2x3 COMPARISON SHEETS ===")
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
    print("Saved 2x3 monogram comparison sheets & favicon tests to", OUT_DIR)


if __name__ == "__main__":
    main()
