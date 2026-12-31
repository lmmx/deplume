"""Design Deplume's own logotype ('deplume') and standalone calligraphic p-feather mark
directly in first-class intrinsic signed-curvature and continuous-width space, calibrated
from the Dennis 1896 off-hand ornamental penmanship corpus priors.

Zero point-only Hobby refits, zero font tracing, zero image generation.
Every single letter stroke, connector, quill, vane bowl, barb, and flourish is a first-class
``IntrinsicSpineSpec`` + ``ContinuousWidthSpec`` exported via curvature-aware cubic fitting.

Deliverables (saved under ``brand/logotypes/`` without modifying any published site):
- Editable first-class ``.deplume.json`` specs for 4 genuinely distinct ``deplume`` wordmark
  compositions + 1 standalone ``p``-feather mark derived from the exact same ``p``.
- Clean standalone SVGs in both black-on-warm-white (``#141316`` on ``#FAF7F0``) and
  skate-egg-orange-on-black (``#F26A1B`` on ``#0B0A0D``), plus transparent-background SVGs.
- Text-free comparison sheets (zero labels/captions) in black on warm white, skate-egg orange
  on black, and a side-by-side dual-palette diptych.
- Separate diagnostic spine/zoom sheet and verified export-bounds & editability report.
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
    render_document_rgb,
    verify_stroke_export_bounds,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "brand" / "logotypes"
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
class CalligraphicGrid:
    """Slanted Spencerian/Dennis calligraphic coordinate system."""

    H: float = 84.0
    slant_deg: float = 55.0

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


def _make_stroke(
    curve: IntrinsicCurvatureCurve,
    width_spec: ContinuousWidthSpec,
    *,
    stroke_id: str,
    group: str = "wordmark",
    start_taper: float = 0.05,
    end_taper: float = 0.05,
    start_min_ratio: float = 0.14,
    end_min_ratio: float = 0.14,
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
    grid: CalligraphicGrid,
    pts_s: list[tuple[float, float]],
    *,
    th0_deg: float | None = None,
    th1_deg: float | None = None,
    mid_tan_deg: dict[int, float] | None = None,
    n_coeffs: int = 9,
    reg_d1: float = 0.04,
    reg_d2: float = 0.015,
) -> IntrinsicCurvatureCurve:
    pts_xy = [grid.pt(sx, sy) for sx, sy in pts_s]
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
    """Direct curvature-space tapered feather barb / plume curve."""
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


def _eval_curve_point_and_theta(curve: IntrinsicCurvatureCurve, u_val: float) -> tuple[float, float, float]:
    spec = intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=140)
    ev = evaluate_intrinsic_spine_spec(spec, n_samples=240)
    u = ev["u"]
    x = float(np.interp(u_val, u, ev["xy"][:, 0]))
    y = float(np.interp(u_val, u, ev["xy"][:, 1]))
    th_deg = math.degrees(float(np.interp(u_val, u, ev["theta"])))
    return x, y, th_deg


def _build_letter_widths(
    grid: CalligraphicGrid,
    prof: dict[str, Any],
    *,
    w_hair: float = 1.45,
    w_shade: float = 8.4,
    nib_gamma: float = 2.8,
    plume_scale: float = 1.0,
) -> dict[str, ContinuousWidthSpec]:
    """Construct Dennis-calibrated continuous pointed-nib & Regime-2 feather plume width specs."""
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    u_peak_d = float(reg2["u_peak"]["median"])     # 0.4774 from Dennis corpus
    sig_l_d = float(reg2["sig_l"]["median"])       # 0.2842
    sig_r_d = float(reg2["sig_r"]["median"])       # 0.2316
    epow_d = float(reg2["env_power"]["median"])    # 1.7891

    shade_ang = grid.down_deg
    return {
        "letter_nib": ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=w_hair,
            theta_shade_deg=shade_ang,
            nib_exponent=nib_gamma,
            env_coeffs=[w_shade],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.06,
        ),
        "e_nib": ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=w_hair,
            theta_shade_deg=shade_ang - 12.0,
            nib_exponent=max(2.0, nib_gamma - 0.5),
            env_coeffs=[w_shade * 0.96],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.10,
        ),
        "quill_nib": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.78,
            theta_shade_deg=shade_ang,
            nib_exponent=2.2,
            env_coeffs=[w_shade * 1.14],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.10,
            u_peak=0.26,
            sig_l=0.20,
            sig_r=0.38,
            env_power=1.65,
            dir_blend=0.18,
        ),
        "vane_bowl": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.85,
            theta_shade_deg=shade_ang - 12.0,
            nib_exponent=2.0,
            env_coeffs=[w_shade * 1.22],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.34,
            u_peak=0.52,
            sig_l=0.22,
            sig_r=0.22,
            env_power=1.85,
            dir_blend=0.15,
        ),
        "rachis_rib": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.62,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.50 * plume_scale],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.12,
            u_peak=0.30,
            sig_l=0.24,
            sig_r=0.36,
            env_power=1.65,
            dir_blend=0.0,
        ),
        "barb_bold": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.50,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.82 * plume_scale],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.26,
            u_peak=u_peak_d * 0.88,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
        "barb_med": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.46,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.56 * plume_scale],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.22,
            u_peak=u_peak_d * 0.84,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
        "barb_fine": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.44,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.34 * plume_scale],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.14,
            u_peak=u_peak_d * 0.78,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
        "hairline": ContinuousWidthSpec(
            regime="hairline",
            w_hair=w_hair * 0.78,
        ),
        "sweep_bar": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.52,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.76],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=0.10,
            u_peak=0.48,
            sig_l=0.26,
            sig_r=0.26,
            env_power=1.8,
            dir_blend=0.0,
        ),
    }


def _build_base_letters(
    grid: CalligraphicGrid,
    w: dict[str, ContinuousWidthSpec],
    *,
    d_looped: bool = True,
    l_looped: bool = True,
    d_asc_h: float = 2.20,
    l_asc_h: float = 2.20,
    p_quill_depth: float = 2.05,
    p_quill_curl: str = "back",
    e_tail_style: str = "classic",
    xl_offset: float = 0.0,
) -> tuple[list[StrokeSpec], dict[str, Any]]:
    """Compose crisp, silky Spencerian/Dennis lowercase 'd-e-p-l-u-m-e' in curvature space."""
    strokes: list[StrokeSpec] = []

    xd = 0.00
    xe1 = 1.24
    xp = 2.42
    xl = 4.14 + xl_offset
    xu = xl + 0.72
    xm = xu + 1.38
    pm = 0.58
    xe2 = xm + 0.30 + 2 * pm + 0.62

    # 1. 'd'
    d_oval = _guide_stroke(
        grid,
        [
            (xd + 0.66, 0.74),
            (xd + 0.36, 1.00),
            (xd + 0.04, 0.52),
            (xd + 0.28, 0.00),
            (xd + 0.62, 0.34),
            (xd + 0.66, 0.72),
        ],
        th0_deg=-138.0,
        th1_deg=grid.up_deg,
        n_coeffs=9,
        reg_d1=0.035,
        reg_d2=0.015,
    )
    strokes.append(_make_stroke(d_oval, w["letter_nib"], stroke_id="d_oval", group="letters", start_taper=0.06, end_taper=0.08))

    if d_looped:
        d_loop_up = _guide_stroke(
            grid,
            [
                (xd + 0.66, 0.90),
                (xd + 0.76, 1.58),
                (xd + 0.78, d_asc_h - 0.12),
                (xd + 0.71, d_asc_h),
                (xd + 0.66, d_asc_h - 0.14),
            ],
            th0_deg=grid.dir_deg(0.14, 0.97),
            th1_deg=grid.down_deg,
            n_coeffs=8,
            reg_d1=0.025,
            reg_d2=0.010,
        )
        strokes.append(_make_stroke(d_loop_up, w["hairline"], stroke_id="d_loop_up", group="letters", start_taper=0.04, end_taper=0.06))
        d_stem = _guide_stroke(
            grid,
            [
                (xd + 0.66, d_asc_h - 0.14),
                (xd + 0.66, 1.44),
                (xd + 0.66, 0.72),
                (xd + 0.66, 0.14),
                (xd + 0.84, 0.00),
                (xe1 - 0.08, 0.34),
            ],
            th0_deg=grid.down_deg,
            th1_deg=grid.dir_deg(0.55, 0.45),
            n_coeffs=9,
            reg_d1=0.04,
            reg_d2=0.015,
        )
        strokes.append(_make_stroke(d_stem, w["letter_nib"], stroke_id="d_stem", group="letters", start_taper=0.22, end_taper=0.02, start_min_ratio=0.10))
    else:
        d_stem = _guide_stroke(
            grid,
            [
                (xd + 0.66, d_asc_h),
                (xd + 0.66, 1.40),
                (xd + 0.66, 0.72),
                (xd + 0.66, 0.14),
                (xd + 0.84, 0.00),
                (xe1 - 0.08, 0.34),
            ],
            th0_deg=grid.down_deg,
            th1_deg=grid.dir_deg(0.55, 0.45),
            n_coeffs=9,
            reg_d1=0.04,
            reg_d2=0.015,
        )
        strokes.append(_make_stroke(d_stem, w["letter_nib"], stroke_id="d_stem", group="letters", start_taper=0.12, end_taper=0.02, start_min_ratio=0.14))

    # 2. first 'e' — open luminous eye
    e1_curve = _guide_stroke(
        grid,
        [
            (xe1 - 0.08, 0.34),
            (xe1 + 0.28, 0.64),
            (xe1 + 0.36, 0.94),
            (xe1 + 0.16, 1.00),
            (xe1 + 0.00, 0.58),
            (xe1 + 0.00, 0.18),
            (xe1 + 0.26, 0.00),
            (xe1 + 0.62, 0.24),
            (xp - 0.16, 0.82),
        ],
        th0_deg=grid.dir_deg(0.55, 0.45),
        th1_deg=grid.dir_deg(0.28, 0.72),
        n_coeffs=13,
        reg_d1=0.025,
        reg_d2=0.010,
    )
    strokes.append(_make_stroke(e1_curve, w["e_nib"], stroke_id="e1", group="letters", start_taper=0.02, end_taper=0.03))

    # 3. HERO 'p' — CALLIGRAPHIC FEATHER
    p_entry = _guide_stroke(
        grid,
        [
            (xp - 0.16, 0.82),
            (xp - 0.05, 1.06),
            (xp + 0.02, 1.18),
        ],
        th0_deg=grid.dir_deg(0.28, 0.72),
        th1_deg=grid.dir_deg(0.18, 0.55),
        n_coeffs=5,
        reg_d1=0.08,
        reg_d2=0.03,
    )
    strokes.append(_make_stroke(p_entry, w["hairline"], stroke_id="p_entry_join", group="letters", start_taper=0.02, end_taper=0.06))

    if p_quill_curl == "forward_under":
        # Poised descender shaft descending clearly before sweeping forward beneath l-u-m
        p_quill = _guide_stroke(
            grid,
            [
                (xp + 0.02, 1.18),
                (xp + 0.02, 0.58),
                (xp + 0.02, 0.00),
                (xp + 0.02, -0.82),
                (xp + 0.04, -1.46),
                (xp + 0.44, -1.78),
                (xp + 1.66, -1.48),
                (xp + 3.42, -0.96),
            ],
            th0_deg=grid.down_deg,
            th1_deg=-12.0,
            n_coeffs=12,
            reg_d1=0.05,
            reg_d2=0.02,
        )
    elif p_quill_curl == "clean_taper":
        p_quill = _guide_stroke(
            grid,
            [
                (xp + 0.02, 1.16),
                (xp + 0.02, 0.56),
                (xp + 0.02, 0.00),
                (xp + 0.01, -0.78),
                (xp - 0.04, -1.42),
                (xp - 0.16, -p_quill_depth),
            ],
            th0_deg=grid.down_deg,
            th1_deg=grid.down_deg + 8.0,
            n_coeffs=8,
            reg_d1=0.06,
            reg_d2=0.025,
        )
    else:
        p_quill = _guide_stroke(
            grid,
            [
                (xp + 0.02, 1.18),
                (xp + 0.02, 0.58),
                (xp + 0.02, 0.00),
                (xp + 0.01, -0.78),
                (xp - 0.08, -1.46),
                (xp - 0.34, -p_quill_depth),
            ],
            th0_deg=grid.down_deg,
            th1_deg=grid.down_deg + 18.0,
            n_coeffs=9,
            reg_d1=0.06,
            reg_d2=0.025,
        )
    strokes.append(
        _make_stroke(
            p_quill,
            w["quill_nib"],
            stroke_id="p_quill",
            group="p_feather",
            start_taper=0.04,
            end_taper=0.26,
            start_min_ratio=0.22,
            end_min_ratio=0.04,
        )
    )

    # Lower outer vane forming the sculptural 'p' bowl
    p_bowl = _guide_stroke(
        grid,
        [
            (xp + 0.02, 0.64),
            (xp + 0.34, 1.02),
            (xp + 0.76, 0.88),
            (xp + 0.74, 0.32),
            (xp + 0.38, 0.00),
            (xp + 0.06, 0.14),
        ],
        th0_deg=grid.dir_deg(0.32, 0.80),
        th1_deg=-152.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(
        _make_stroke(
            p_bowl,
            w["vane_bowl"],
            stroke_id="p_vane_bowl",
            group="p_feather",
            start_taper=0.08,
            end_taper=0.14,
            start_min_ratio=0.16,
            end_min_ratio=0.08,
        )
    )

    p_exit = _guide_stroke(
        grid,
        [
            (xp + 0.56, 0.04),
            (xp + 1.02, 0.18),
            (xl - 0.04, 0.76),
        ],
        th0_deg=-4.0,
        th1_deg=grid.dir_deg(0.20, 0.94),
        n_coeffs=6,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(p_exit, w["hairline"], stroke_id="p_to_l_join", group="letters", start_taper=0.06, end_taper=0.02))

    # 4. 'l' — sleek tangential Spencerian ascender loop (or clean upright editorial stem)
    if l_looped:
        l_up = _guide_stroke(
            grid,
            [
                (xl - 0.04, 0.76),
                (xl + 0.10, 1.54),
                (xl + 0.12, l_asc_h - 0.12),
                (xl + 0.05, l_asc_h),
                (xl + 0.00, l_asc_h - 0.14),
            ],
            th0_deg=grid.dir_deg(0.16, 0.96),
            th1_deg=grid.down_deg,
            n_coeffs=8,
            reg_d1=0.025,
            reg_d2=0.010,
        )
        strokes.append(_make_stroke(l_up, w["hairline"], stroke_id="l_loop_up", group="letters", start_taper=0.02, end_taper=0.06))
        l_start_y = l_asc_h - 0.14
        l_st_taper, l_st_min = 0.22, 0.10
    else:
        l_start_y = l_asc_h
        l_st_taper, l_st_min = 0.12, 0.14

    l_down = _guide_stroke(
        grid,
        [
            (xl + 0.00, l_start_y),
            (xl + 0.00, 1.38),
            (xl + 0.00, 0.56),
            (xl + 0.04, 0.08),
            (xl + 0.24, 0.00),
            (xu - 0.06, 0.54),
            (xu + 0.02, 0.98),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.dir_deg(0.18, 0.82),
        n_coeffs=10,
        reg_d1=0.04,
        reg_d2=0.015,
    )
    strokes.append(_make_stroke(l_down, w["letter_nib"], stroke_id="l_down", group="letters", start_taper=l_st_taper, end_taper=0.04, start_min_ratio=l_st_min))

    # 5. 'u'
    pu = 0.60
    u1 = _guide_stroke(
        grid,
        [
            (xu + 0.02, 0.98),
            (xu + 0.02, 0.34),
            (xu + 0.20, 0.00),
            (xu + 0.46, 0.36),
            (xu + pu, 0.98),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.dir_deg(0.20, 0.80),
        n_coeffs=8,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    u2 = _guide_stroke(
        grid,
        [
            (xu + pu, 0.98),
            (xu + pu, 0.34),
            (xu + pu + 0.20, 0.00),
            (xu + pu + 0.50, 0.34),
            (xm - 0.14, 0.68),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.dir_deg(0.32, 0.72),
        n_coeffs=8,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    strokes.append(_make_stroke(u1, w["letter_nib"], stroke_id="u_1", group="letters", start_taper=0.06, end_taper=0.04))
    strokes.append(_make_stroke(u2, w["letter_nib"], stroke_id="u_2", group="letters", start_taper=0.06, end_taper=0.04))

    # 6. 'm' — three uniform, generous round Spencerian arches matching Dennis's signature cadence
    m1 = _guide_stroke(
        grid,
        [
            (xm - 0.14, 0.68),
            (xm + 0.02, 0.96),
            (xm + 0.16, 1.00),
            (xm + 0.30, 0.76),
            (xm + 0.30, 0.34),
            (xm + 0.30, 0.02),
        ],
        th0_deg=grid.dir_deg(0.32, 0.72),
        th1_deg=grid.down_deg,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    m2 = _guide_stroke(
        grid,
        [
            (xm + 0.30, 0.22),
            (xm + 0.46, 0.86),
            (xm + 0.30 + 0.40, 1.00),
            (xm + 0.30 + pm, 0.76),
            (xm + 0.30 + pm, 0.34),
            (xm + 0.30 + pm, 0.02),
        ],
        th0_deg=grid.dir_deg(0.20, 0.94),
        th1_deg=grid.down_deg,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    m3 = _guide_stroke(
        grid,
        [
            (xm + 0.30 + pm, 0.22),
            (xm + 0.46 + pm, 0.86),
            (xm + 0.30 + pm + 0.40, 1.00),
            (xm + 0.30 + 2 * pm, 0.76),
            (xm + 0.30 + 2 * pm, 0.24),
            (xm + 0.30 + 2 * pm + 0.20, 0.00),
            (xe2 - 0.08, 0.34),
        ],
        th0_deg=grid.dir_deg(0.20, 0.94),
        th1_deg=grid.dir_deg(0.55, 0.45),
        n_coeffs=11,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(m1, w["letter_nib"], stroke_id="m_1", group="letters", start_taper=0.04, end_taper=0.08))
    strokes.append(_make_stroke(m2, w["letter_nib"], stroke_id="m_2", group="letters", start_taper=0.08, end_taper=0.08))
    strokes.append(_make_stroke(m3, w["letter_nib"], stroke_id="m_3", group="letters", start_taper=0.08, end_taper=0.02))

    # 7. final 'e' + optional Dennis flourish
    if e_tail_style == "whorl_frame":
        e2_curve = _guide_stroke(
            grid,
            [
                (xe2 - 0.08, 0.34),
                (xe2 + 0.28, 0.64),
                (xe2 + 0.36, 0.94),
                (xe2 + 0.16, 1.00),
                (xe2 + 0.00, 0.58),
                (xe2 + 0.00, 0.18),
                (xe2 + 0.26, 0.00),
                (xe2 + 0.84, 0.26),
            ],
            th0_deg=grid.dir_deg(0.55, 0.45),
            th1_deg=-6.0,
            n_coeffs=13,
            reg_d1=0.025,
            reg_d2=0.010,
        )
        strokes.append(_make_stroke(e2_curve, w["e_nib"], stroke_id="e2", group="letters", start_taper=0.02, end_taper=0.04))
        under_loop = _guide_stroke(
            grid,
            [
                (xe2 + 0.84, 0.26),
                (xe2 + 1.20, 0.06),
                (xe2 + 1.18, -0.46),
                (xm + 0.62, -0.94),
                (xu + 0.08, -0.88),
                (xl - 0.42, -0.58),
            ],
            th0_deg=-6.0,
            th1_deg=-164.0,
            n_coeffs=10,
            reg_d1=0.06,
            reg_d2=0.025,
        )
        strokes.append(_make_stroke(under_loop, w["sweep_bar"], stroke_id="offhand_under_flourish", group="flourish", start_taper=0.06, end_taper=0.22, start_min_ratio=0.14, end_min_ratio=0.05))
    else:
        tail_x = xe2 + (0.64 if e_tail_style == "crisp" else 0.86)
        tail_y = 0.26 if e_tail_style == "crisp" else 0.34
        e2_curve = _guide_stroke(
            grid,
            [
                (xe2 - 0.08, 0.34),
                (xe2 + 0.28, 0.64),
                (xe2 + 0.36, 0.94),
                (xe2 + 0.16, 1.00),
                (xe2 + 0.00, 0.58),
                (xe2 + 0.00, 0.18),
                (xe2 + 0.26, 0.00),
                (tail_x, tail_y),
            ],
            th0_deg=grid.dir_deg(0.55, 0.45),
            th1_deg=-22.0,
            n_coeffs=13,
            reg_d1=0.025,
            reg_d2=0.010,
        )
        strokes.append(_make_stroke(e2_curve, w["e_nib"], stroke_id="e2", group="letters", start_taper=0.02, end_taper=0.16))

        if e_tail_style == "under_sweep":
            # Dennis-style subtle S-inflected signature flourish with razor needle tapers
            bar_c = _guide_stroke(
                grid,
                [
                    (xl - 0.26, -0.78),
                    (xu + 0.42, -0.60),
                    (xm + 0.72, -0.62),
                    (xe2 + 1.24, -0.34),
                ],
                th0_deg=-12.0,
                th1_deg=-18.0,
                n_coeffs=7,
                reg_d1=0.10,
                reg_d2=0.04,
            )
            strokes.append(_make_stroke(bar_c, w["sweep_bar"], stroke_id="signature_underbar", group="flourish", start_taper=0.24, end_taper=0.24, start_min_ratio=0.04, end_min_ratio=0.04))

    anchors = {
        "xp": xp,
        "p_quill": p_quill,
        "p_bowl": p_bowl,
    }
    return strokes, anchors


def _add_p_feather_plumes(
    grid: CalligraphicGrid,
    w: dict[str, ContinuousWidthSpec],
    anchors: dict[str, Any],
    *,
    style: str,
) -> list[StrokeSpec]:
    """Compose unified bilateral calligraphic feather vanes & Dennis plumes from the 'p' rachis.

    Anatomy shared across styles:
    - Clean bare calamus/quill shaft below the bowl (zero stray lower scratches).
    - The 'p' bowl IS the sculptural lower outer vane, separated by a crisp natural feather notch
      from the graduated upper outer-vane barbs.
    - Delicate, curving inner-vane barbs hug the upper-left side of the arching rachis so the
      mark reads instantaneously as both a real quill feather and lowercase 'p'.
    """
    xp: float = anchors["xp"]
    p_bowl: IntrinsicCurvatureCurve = anchors["p_bowl"]
    H = grid.H
    plumes: list[StrokeSpec] = []

    if style == "classic_crown":
        # Graceful arching rachis rising seamlessly from the p stem and curving smoothly to a fine tip
        crest = _guide_stroke(
            grid,
            [
                (xp + 0.02, 0.90),
                (xp + 0.22, 1.48),
                (xp + 0.66, 1.98),
                (xp + 1.18, 2.20),
            ],
            th0_deg=grid.dir_deg(0.16, 0.96),
            th1_deg=-8.0,
            n_coeffs=6,
            reg_d1=0.10,
            reg_d2=0.04,
        )
        plumes.append(_make_stroke(crest, w["rachis_rib"], stroke_id="p_plume_crest", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))

        # Cohesive bilateral feather silhouette with airy white channels (clean even at favicon scale):
        # - Upper-left inner vane (3 sleek curved barbs hugging the rachis into a tapered feather tip)
        # - Upper-right outer vane above the bowl notch (3 graduated curved Dennis plume blades + bowl echo)
        barb_specs = [
            # Left/inner vane hugging upper-left of rachis -> bends gently clockwise (positive kappa) toward tip!
            (crest, 0.14, -29.0, 1.18, [0.95, 1.45, 0.90, 0.25], "barb_med"),
            (crest, 0.32, -24.0, 1.10, [0.85, 1.25, 0.72, 0.18], "barb_fine"),
            (crest, 0.50, -17.0, 0.88, [0.70, 1.00, 0.55, 0.12], "hairline"),
            # Right/outer vane rising above the natural feather notch -> sweeps gracefully parallel into the tip!
            (crest, 0.48,  15.0, 1.14, [-0.28, -0.54, -0.32, -0.06], "barb_med"),
            (crest, 0.30,  23.0, 1.44, [-0.26, -0.54, -0.32, -0.06], "barb_bold"),
            (crest, 0.14,  31.0, 1.48, [-0.24, -0.50, -0.28, -0.04], "barb_bold"),
            # Subtle notched lower-vane feather echo bridging the 'p' bowl into the upper outer vane
            (p_bowl, 0.24, -28.0, 0.96, [-0.14, -0.32, -0.20, -0.05], "barb_fine"),
        ]
        for idx, (src_cv, u_src, dth, len_h, kc, wk) in enumerate(barb_specs):
            bx, by, bth = _eval_curve_point_and_theta(src_cv, u_src)
            cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
            plumes.append(
                _make_stroke(
                    cv, w[wk], stroke_id=f"p_barb_{idx+1}", group="p_feather",
                    start_taper=0.14, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04,
                )
            )

    elif style == "arching_back_plume":
        # High, majestic swan-plume soaring cleanly ABOVE d-e with generous negative space,
        # counterbalancing the forward-cradling quill beneath l-u-m!
        crest = _guide_stroke(
            grid,
            [
                (xp + 0.02, 0.94),
                (xp + 0.08, 1.66),
                (xp - 0.42, 2.34),
                (xp - 1.48, 2.58),
                (xp - 2.68, 2.26),
            ],
            th0_deg=grid.dir_deg(0.12, 0.96),
            th1_deg=-208.0,
            n_coeffs=8,
            reg_d1=0.08,
            reg_d2=0.035,
        )
        plumes.append(_make_stroke(crest, w["rachis_rib"], stroke_id="p_plume_crest", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))

        # Cohesive leftward-sweeping Dennis wing plume: launch along the leftward-facing arch
        # (u = 0.44..0.78) so EVERY barb sweeps harmoniously LEFT & slightly down like a real swan plume!
        barb_specs = [
            # Upper/outer convex vane barbs hugging the arch crest smoothly leftward (bth ~ -150..-195, ccw curve)
            (crest, 0.44,  18.0, 1.68, [-0.95, -1.45, -0.88, -0.22], "barb_med"),
            (crest, 0.58,  15.0, 1.48, [-0.80, -1.18, -0.68, -0.15], "barb_fine"),
            (crest, 0.72,  11.0, 1.12, [-0.62, -0.90, -0.50, -0.10], "hairline"),
            # Lower/inner sweeping feather blades cascading harmoniously leftward with crisp air above 'd'
            (crest, 0.52, -16.0, 1.76, [0.16, 0.34, 0.20, 0.02], "barb_bold"),
            (crest, 0.64, -14.0, 1.56, [0.14, 0.30, 0.16, 0.00], "barb_bold"),
            (crest, 0.76, -12.0, 1.24, [0.12, 0.24, 0.12, 0.00], "barb_med"),
        ]
        for idx, (src_cv, u_src, dth, len_h, kc, wk) in enumerate(barb_specs):
            bx, by, bth = _eval_curve_point_and_theta(src_cv, u_src)
            cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
            plumes.append(
                _make_stroke(
                    cv, w[wk], stroke_id=f"p_barb_{idx+1}", group="p_feather",
                    start_taper=0.14, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04,
                )
            )

    elif style == "offhand_lush_fan":
        # Grand Dennis off-hand wing plume soaring cleanly above l-u-m with generous clearance over 'l'
        crest = _guide_stroke(
            grid,
            [
                (xp + 0.02, 0.92),
                (xp + 0.28, 1.80),
                (xp + 1.28, 2.66),
                (xp + 2.84, 2.86),
            ],
            th0_deg=grid.dir_deg(0.16, 0.96),
            th1_deg=-6.0,
            n_coeffs=7,
            reg_d1=0.09,
            reg_d2=0.04,
        )
        plumes.append(_make_stroke(crest, w["rachis_rib"], stroke_id="p_plume_crest", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))

        barb_specs = [
            # Sleek upper-left inner vane hugging the rising rachis
            (crest, 0.16, -24.0, 1.76, [0.82, 1.25, 0.55, 0.05], "barb_med"),
            (crest, 0.34, -18.0, 1.70, [0.68, 1.02, 0.42, 0.00], "barb_fine"),
            (crest, 0.52, -12.0, 1.32, [0.48, 0.72, 0.30, 0.00], "hairline"),
            # Lush S-curved graduated Dennis wing-plume blades clearing 'l' cleanly!
            (crest, 0.54,  10.0, 1.86, [-0.12, -0.34, -0.26, -0.08], "barb_med"),
            (crest, 0.38,  14.0, 2.26, [-0.14, -0.38, -0.28, -0.08], "barb_bold"),
            (crest, 0.24,  18.0, 2.16, [-0.16, -0.40, -0.28, -0.06], "barb_bold"),
            # Sculpted bowl-shoulder vane echo
            (p_bowl, 0.20, -28.0, 1.08, [-0.10, -0.28, -0.20, -0.05], "barb_fine"),
        ]
        for idx, (src_cv, u_src, dth, len_h, kc, wk) in enumerate(barb_specs):
            bx, by, bth = _eval_curve_point_and_theta(src_cv, u_src)
            cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
            plumes.append(
                _make_stroke(
                    cv, w[wk], stroke_id=f"p_barb_{idx+1}", group="p_feather",
                    start_taper=0.14, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04,
                )
            )

    else:  # "editorial_minimal"
        # Crisp, high-legibility sculptural feather crown for editorial & small-scale UI clarity
        crest = _guide_stroke(
            grid,
            [
                (xp + 0.02, 0.90),
                (xp + 0.20, 1.44),
                (xp + 0.58, 1.88),
                (xp + 1.04, 2.04),
            ],
            th0_deg=grid.dir_deg(0.16, 0.96),
            th1_deg=-8.0,
            n_coeffs=6,
            reg_d1=0.10,
            reg_d2=0.04,
        )
        plumes.append(_make_stroke(crest, w["rachis_rib"], stroke_id="p_plume_crest", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))
        barb_specs = [
            # Single crisp inner-vane blade + 3 sculptural graduated outer-vane blades
            (crest, 0.16, -24.0, 1.08, [0.92, 1.38, 0.80, 0.20], "barb_med"),
            (crest, 0.40,  14.0, 1.04, [-0.26, -0.52, -0.32, -0.06], "barb_med"),
            (crest, 0.22,  22.0, 1.24, [-0.22, -0.48, -0.28, -0.05], "barb_bold"),
            (p_bowl, 0.22, -26.0, 0.86, [-0.12, -0.28, -0.18, -0.04], "barb_fine"),
        ]
        for idx, (src_cv, u_src, dth, len_h, kc, wk) in enumerate(barb_specs):
            bx, by, bth = _eval_curve_point_and_theta(src_cv, u_src)
            cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
            plumes.append(
                _make_stroke(
                    cv, w[wk], stroke_id=f"p_barb_{idx+1}", group="p_feather",
                    start_taper=0.14, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04,
                )
            )
    return plumes


def _frame_document(
    strokes: list[StrokeSpec],
    *,
    pad_x: float = 52.0,
    pad_y: float = 46.0,
    background: str = WARM_WHITE,
    ink_color: str = RICH_BLACK_INK,
    name: str = "deplume",
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    pts = []
    for st in strokes:
        assert st.intrinsic_spine is not None
        pts.append(evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=160)["xy"])
    all_xy = np.vstack(pts)
    xmin, ymin = float(all_xy[:, 0].min()), float(all_xy[:, 1].min())
    xmax, ymax = float(all_xy[:, 0].max()), float(all_xy[:, 1].max())
    dx = -xmin + pad_x
    dy = -ymin + pad_y
    W = round(xmax - xmin + 2.0 * pad_x, 1)
    H = round(ymax - ymin + 2.0 * pad_y, 1)

    shifted = []
    for st in strokes:
        sc = st.model_copy(deep=True)
        assert sc.intrinsic_spine is not None
        sc.intrinsic_spine.x0 = round(sc.intrinsic_spine.x0 + dx, 4)
        sc.intrinsic_spine.y0 = round(sc.intrinsic_spine.y0 + dy, 4)
        shifted.append(sc)

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=18.0, nib_angle_deg=55.0)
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


def build_all_compositions(prof: dict[str, Any]) -> dict[str, DeplumeDocument]:
    comps: dict[str, DeplumeDocument] = {}
    meta_common = {
        "style_profile": prof["profile_id"],
        "representation": "first_class_intrinsic_bspline_kappa",
        "no_hobby_refit": True,
    }

    # 1. Classic Copperplate Quill
    g1 = CalligraphicGrid(H=84.0, slant_deg=54.0)
    w1 = _build_letter_widths(g1, prof, w_hair=1.45, w_shade=8.4, nib_gamma=2.8, plume_scale=1.0)
    st1, anc1 = _build_base_letters(g1, w1, d_looped=True, d_asc_h=2.24, l_asc_h=2.24, p_quill_depth=2.05, p_quill_curl="back", e_tail_style="under_sweep", xl_offset=0.22)
    pl1 = _add_p_feather_plumes(g1, w1, anc1, style="classic_crown")
    comps["deplume_01_classic_quill"] = _frame_document(st1 + pl1, name="deplume_classic_quill", metadata={**meta_common, "composition": "classic_quill"})

    # 2. Arching Crown Plume (forward cradling quill + overarching leftward plume soaring cleanly above d-e!)
    g2 = CalligraphicGrid(H=84.0, slant_deg=58.0)
    w2 = _build_letter_widths(g2, prof, w_hair=1.45, w_shade=8.0, nib_gamma=2.7, plume_scale=0.98)
    st2, anc2 = _build_base_letters(g2, w2, d_looped=False, d_asc_h=1.92, l_asc_h=2.14, p_quill_depth=1.95, p_quill_curl="forward_under", e_tail_style="classic", xl_offset=0.04)
    pl2 = _add_p_feather_plumes(g2, w2, anc2, style="arching_back_plume")
    comps["deplume_02_arching_plume"] = _frame_document(st2 + pl2, name="deplume_arching_plume", metadata={**meta_common, "composition": "arching_plume"})

    # 3. Off-Hand Flourished Ribbon (lush Dennis S-inflected wing plume soaring high above l-u-m + seamless under-loop)
    g3 = CalligraphicGrid(H=84.0, slant_deg=52.0)
    w3 = _build_letter_widths(g3, prof, w_hair=1.40, w_shade=8.6, nib_gamma=2.9, plume_scale=1.05)
    st3, anc3 = _build_base_letters(g3, w3, d_looped=True, d_asc_h=2.22, l_asc_h=2.02, p_quill_depth=2.20, p_quill_curl="back", e_tail_style="whorl_frame", xl_offset=0.14)
    pl3 = _add_p_feather_plumes(g3, w3, anc3, style="offhand_lush_fan")
    comps["deplume_03_offhand_ribbon"] = _frame_document(st3 + pl3, name="deplume_offhand_ribbon", metadata={**meta_common, "composition": "offhand_ribbon"})

    # 4. Minimalist Editorial Quill (crisp upright slant, sculptural 4-barb feather crown)
    g4 = CalligraphicGrid(H=84.0, slant_deg=62.0)
    w4 = _build_letter_widths(g4, prof, w_hair=1.55, w_shade=7.6, nib_gamma=2.6, plume_scale=0.92)
    st4, anc4 = _build_base_letters(g4, w4, d_looped=False, d_asc_h=2.14, l_asc_h=2.14, p_quill_depth=1.90, p_quill_curl="clean_taper", e_tail_style="crisp", xl_offset=0.12)
    pl4 = _add_p_feather_plumes(g4, w4, anc4, style="editorial_minimal")
    comps["deplume_04_editorial_quill"] = _frame_document(st4 + pl4, name="deplume_editorial_quill", metadata={**meta_common, "composition": "editorial_quill"})

    # 5. Standalone Feather Mark derived directly from Composition 1's exact p-feather strokes!
    p_mark_strokes = [s for s in (st1 + pl1) if s.group == "p_feather"]
    comps["deplume_05_mark_p_feather"] = _frame_document(
        p_mark_strokes, pad_x=52.0, pad_y=46.0, name="deplume_mark_p_feather",
        metadata={**meta_common, "composition": "standalone_p_feather_mark", "derived_from": "deplume_01_classic_quill"},
    )

    return comps


def _render_hi_res(doc: DeplumeDocument, scale: float = 2.0) -> np.ndarray:
    """Render a crisp high-DPI RGB raster of a DeplumeDocument via scaled SVG rasterization."""
    from deplume.render import svg_to_rgb

    svg = document_to_svg(doc)
    w_px = int(round(doc.canvas.width * scale))
    h_px = int(round(doc.canvas.height * scale))
    return svg_to_rgb(svg, width=w_px, height=h_px, background=doc.canvas.background)


def _compose_text_free_sheet(
    comps: dict[str, DeplumeDocument],
    *,
    bg_hex: str,
    ink_hex: str,
    out_path: Path,
    render_scale: float = 2.2,
) -> np.ndarray:
    """Build a pure TEXT-FREE gallery comparison sheet (zero titles, captions, or labels).

    Layout: 4 distinct ``deplume`` wordmarks on the left/main gallery column (2x2 or 4-row),
    with the standalone ``p``-feather mark prominently balanced in a dedicated emblem panel
    at bottom/right — all rendered cleanly at crisp 2.2x resolution with generous archival margins.
    """
    bg_rgb = np.array(_hex_to_rgb(bg_hex), dtype=np.uint8)
    # Use a crisp 2-column gallery:
    # Top 2x2 grid = the 4 wordmarks; bottom centered band = large standalone p-feather mark (+ small scale echo)
    wordmark_keys = [
        "deplume_01_classic_quill",
        "deplume_02_arching_plume",
        "deplume_03_offhand_ribbon",
        "deplume_04_editorial_quill",
    ]
    mark_key = "deplume_05_mark_p_feather"

    rasters: dict[str, np.ndarray] = {}
    for k in wordmark_keys + [mark_key]:
        rasters[k] = _render_hi_res(_recolor_doc(comps[k], bg_hex, ink_hex), scale=render_scale)

    # Cell dimensions for clean uniform gallery rhythm
    cell_w = 1360
    cell_h = 700
    gap = 64
    outer = 96
    mark_band_h = 680

    total_w = outer * 2 + cell_w * 2 + gap
    total_h = outer * 2 + cell_h * 2 + gap * 2 + mark_band_h
    canvas = np.full((total_h, total_w, 3), bg_rgb, dtype=np.uint8)

    # Subtle hairline gallery divider rules (8% contrast, zero text)
    ink_rgb = np.array(_hex_to_rgb(ink_hex), dtype=np.float64)
    rule_rgb = np.round(0.90 * bg_rgb.astype(np.float64) + 0.10 * ink_rgb).astype(np.uint8)
    # Horizontal dividers
    y_div1 = outer + cell_h + gap // 2
    y_div2 = outer + cell_h * 2 + gap + gap // 2
    x_div = outer + cell_w + gap // 2
    canvas[y_div1 : y_div1 + 2, outer : total_w - outer] = rule_rgb
    canvas[y_div2 : y_div2 + 2, outer : total_w - outer] = rule_rgb
    canvas[outer : y_div2 - 20, x_div : x_div + 2] = rule_rgb

    def _paste_centered(img_arr: np.ndarray, bx: int, by: int, bw: int, bh: int, pad: int = 34) -> None:
        ih, iw = img_arr.shape[:2]
        sc = min((bw - 2 * pad) / max(iw, 1), (bh - 2 * pad) / max(ih, 1))
        nw = max(1, int(round(iw * sc)))
        nh = max(1, int(round(ih * sc)))
        pil = Image.fromarray(img_arr).resize((nw, nh), Image.Resampling.LANCZOS)
        ox = bx + (bw - nw) // 2
        oy = by + (bh - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = np.asarray(pil)

    positions = [
        (outer, outer),
        (outer + cell_w + gap, outer),
        (outer, outer + cell_h + gap),
        (outer + cell_w + gap, outer + cell_h + gap),
    ]
    for k, (px, py) in zip(wordmark_keys, positions):
        _paste_centered(rasters[k], px, py, cell_w, cell_h, pad=28)

    # Bottom band: standalone p-feather mark at hero scale (center-left) + medium & icon scale echoes (center-right)
    y_band = outer + cell_h * 2 + gap * 2
    mark_img = rasters[mark_key]
    _paste_centered(mark_img, outer + 360, y_band, 760, mark_band_h, pad=36)
    _paste_centered(mark_img, outer + 1240, y_band + 120, 420, 420, pad=24)
    _paste_centered(mark_img, outer + 1780, y_band + 220, 210, 210, pad=16)

    Image.fromarray(canvas).save(out_path, optimize=True)
    return canvas


def _render_diagnostics(comps: dict[str, DeplumeDocument]) -> None:
    """Separate diagnostic sheet (kept out of comparison sheets) inspecting unweighted spines & 2.5x zooms."""
    fig, axes = plt.subplots(len(comps), 2, figsize=(20, 3.6 * len(comps)), dpi=140)
    for row, (key, doc) in enumerate(comps.items()):
        ax_s, ax_i = axes[row]
        ax_s.set_facecolor(WARM_WHITE)
        for st in doc.strokes:
            assert st.intrinsic_spine is not None
            ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=220)
            col = "#C2410C" if st.group == "p_feather" else ("#2563EB" if st.group == "flourish" else "#141316")
            lw = 1.6 if st.group == "p_feather" else 1.25
            ax_s.plot(ev["xy"][:, 0], ev["xy"][:, 1], color=col, lw=lw)
        ax_s.set_xlim(0, doc.canvas.width)
        ax_s.set_ylim(doc.canvas.height, 0)
        ax_s.set_aspect("equal")
        ax_s.set_title(f"{key} — Unweighted Intrinsic Spines ({len(doc.strokes)} strokes)", fontsize=10, fontweight="bold")
        ax_s.grid(alpha=0.16)

        ax_i.imshow(_render_hi_res(doc, scale=1.5))
        ax_i.set_title(f"{key} — Inked Continuous-Width Render", fontsize=10, fontweight="bold")
        ax_i.axis("off")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "unweighted_spines_and_inked_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    prof = json.loads(PROFILE_PATH.read_text())
    comps = build_all_compositions(prof)
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=18.0, nib_angle_deg=55.0)

    report: dict[str, Any] = {"profile_id": prof["profile_id"], "palettes": {"light": {"bg": WARM_WHITE, "ink": RICH_BLACK_INK}, "orange_dark": {"bg": DEEP_BLACK_BG, "ink": SKATE_EGG_ORANGE}}, "compositions": {}}

    print("=== EXPORTING EDITABLE FIRST-CLASS DEPLUME SPECS & CLEAN SVGs ===")
    for key, doc in comps.items():
        # Save editable first-class .deplume.json spec
        (SPEC_DIR / f"{key}.deplume.json").write_text(doc.to_json(indent=2))

        # Save clean SVGs in both required colorways + transparent-background variants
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

        # Verify first-class editability and worst-case curvature-aware export bounds across ALL strokes!
        a0 = render_document_alpha(doc)
        doc_ed = edit_stroke(doc, "p_quill", dx=10.0, dy=-6.0, pressure_scale=1.15)
        a1 = render_document_alpha(doc_ed)
        editable = bool(float(np.abs(a1 - a0).sum()) > 10.0)
        all_first_class = all(s.intrinsic_spine is not None and s.continuous_width is not None and len(s.knots) == 0 for s in doc.strokes)

        worst_sp_pos, worst_sp_tan, worst_ed_pos = 0.0, 0.0, 0.0
        for st in doc.strokes:
            b = verify_stroke_export_bounds(st, pen)
            worst_sp_pos = max(worst_sp_pos, b["spine"]["pos_max_px"])
            worst_sp_tan = max(worst_sp_tan, b["spine"]["tan_max_deg"])
            worst_ed_pos = max(worst_ed_pos, b["left_edge"]["pos_max_px"], b["right_edge"]["pos_max_px"])

        report["compositions"][key] = {
            "n_strokes": len(doc.strokes),
            "canvas": [doc.canvas.width, doc.canvas.height],
            "all_first_class_intrinsic": all_first_class,
            "editable": editable,
            "worst_spine_pos_max_px": round(worst_sp_pos, 4),
            "worst_spine_tan_max_deg": round(worst_sp_tan, 3),
            "worst_edge_pos_max_px": round(worst_ed_pos, 4),
        }
        print(
            f"  {key:<28} | strokes={len(doc.strokes):2d} | first_class={all_first_class} | editable={editable} "
            f"| worst spine={worst_sp_pos:.4f}px/{worst_sp_tan:.2f}° | worst edge={worst_ed_pos:.4f}px"
        )

    (DIAG_DIR / "logotype_export_bounds_report.json").write_text(json.dumps(report, indent=2))
    _render_diagnostics(comps)

    print("\n=== RENDERING TEXT-FREE COMPARISON SHEETS ===")
    sheet_light = _compose_text_free_sheet(
        comps,
        bg_hex=WARM_WHITE,
        ink_hex=RICH_BLACK_INK,
        out_path=OUT_DIR / "comparison_sheet_black_on_warm_white.png",
    )
    sheet_orange = _compose_text_free_sheet(
        comps,
        bg_hex=DEEP_BLACK_BG,
        ink_hex=SKATE_EGG_ORANGE,
        out_path=OUT_DIR / "comparison_sheet_skate_egg_orange_on_black.png",
    )
    # Also save a side-by-side text-free dual-palette diptych (scaled cleanly for quick overview)
    sh, sw = sheet_light.shape[:2]
    half_w, half_h = sw // 2, sh // 2
    p_l = np.asarray(Image.fromarray(sheet_light).resize((half_w, half_h), Image.Resampling.LANCZOS))
    p_o = np.asarray(Image.fromarray(sheet_orange).resize((half_w, half_h), Image.Resampling.LANCZOS))
    diptych = np.concatenate([p_l, p_o], axis=1)
    Image.fromarray(diptych).save(OUT_DIR / "comparison_sheet_dual_palette.png", optimize=True)
    print("Saved text-free comparison sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
