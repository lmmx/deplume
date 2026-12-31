"""Explore four genuinely distinct conceptual constructions of the Deplume logotype ('deplume')
plus standalone calligraphic 'p' marks, all built directly in first-class intrinsic signed-curvature
(``IntrinsicSpineSpec``) and continuous-width (``ContinuousWidthSpec``) space calibrated from the
Dennis 1896 ornamental penmanship corpus priors.

Four distinct visual conceits (zero point-only Hobby refits, zero font tracing, zero image gen):
1. ``deplume_01_feathered_p`` — The Feathered ``p``: understated, airy lettering so the ``p`` is
   the reveal; its stem descends like a bare quill and its bowl opens into a fine fan of curved barbs.
2. ``deplume_02_unravelling_feather`` — The Unravelling Feather: a compact calligraphic feather at
   the left gradually unfurls its lower vane into a single silky hairline that writes ``deplume``
   in one flowing penman's gesture.
3. ``deplume_03_counter_feather`` — The Feather Within the Counter: a bold, sculptural crescent
   ``p`` bowl whose negative-space white counter forms a crisp miniature notched feather with a
   fine central rachis (engineered for both display scale and 24px favicon legibility, with true
   transparent cutouts).
4. ``deplume_04_penmans_signature`` — The Penman's Signature: a graceful, restrained ``deplume``
   whose final ``e`` releases into a huge returning feather flourish beneath the entire word,
   composed of nested Dennis crescent strokes.

Standalone marks derived verbatim from their wordmarks:
5. ``deplume_05_mark_feathered_p`` (from #1)
6. ``deplume_06_mark_counter_p`` (from #3 — negative-space counter feather, favicon showcase)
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
OUT_DIR = REPO / "brand" / "concepts"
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


def _dennis_priors(prof: dict[str, Any]) -> tuple[float, float, float, float]:
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    return (
        float(reg2["u_peak"]["median"]),
        float(reg2["sig_l"]["median"]),
        float(reg2["sig_r"]["median"]),
        float(reg2["env_power"]["median"]),
    )


def _make_letter_width_palette(
    grid: CalligraphicGrid,
    prof: dict[str, Any],
    *,
    w_hair: float = 1.40,
    w_shade: float = 7.4,
    nib_gamma: float = 2.7,
) -> dict[str, ContinuousWidthSpec]:
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    shade_ang = grid.down_deg
    return {
        "letter_nib": ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=w_hair,
            theta_shade_deg=shade_ang,
            nib_exponent=nib_gamma,
            env_coeffs=[w_shade],
            asym_swell_bias=0.06,
        ),
        "e_nib": ContinuousWidthSpec(
            regime="cyclic_nib",
            w_hair=w_hair,
            theta_shade_deg=shade_ang - 12.0,
            nib_exponent=max(2.0, nib_gamma - 0.5),
            env_coeffs=[w_shade * 0.94],
            asym_swell_bias=0.10,
        ),
        "hairline": ContinuousWidthSpec(
            regime="hairline",
            w_hair=w_hair * 0.80,
        ),
        "quill_nib": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.78,
            theta_shade_deg=shade_ang,
            nib_exponent=2.2,
            env_coeffs=[w_shade * 1.18],
            asym_swell_bias=0.10,
            u_peak=0.25,
            sig_l=0.20,
            sig_r=0.38,
            env_power=1.65,
            dir_blend=0.16,
        ),
        "barb_bold": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.45,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.84],
            asym_swell_bias=0.26,
            u_peak=u_peak_d * 0.86,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
        "barb_med": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.42,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.58],
            asym_swell_bias=0.20,
            u_peak=u_peak_d * 0.82,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
        "barb_fine": ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=w_hair * 0.40,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[w_shade * 0.36],
            asym_swell_bias=0.14,
            u_peak=u_peak_d * 0.78,
            sig_l=sig_l_d,
            sig_r=sig_r_d,
            env_power=epow_d,
            dir_blend=0.0,
        ),
    }


def _build_de_prefix(
    grid: CalligraphicGrid,
    w: dict[str, ContinuousWidthSpec],
    *,
    xd: float,
    xe1: float,
    xp: float,
    d_looped: bool = False,
    d_asc_h: float = 2.08,
    p_entry_y: float = 1.16,
    connect_to_p: bool = True,
) -> list[StrokeSpec]:
    """Build clean calligraphic 'd' + 'e' prefix with optional entry hairline into 'p'."""
    strokes: list[StrokeSpec] = []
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
                (xd + 0.76, 1.56),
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
        d_start_y = d_asc_h - 0.14
        st_taper, st_min = 0.22, 0.10
    else:
        d_start_y = d_asc_h
        st_taper, st_min = 0.12, 0.14

    d_stem = _guide_stroke(
        grid,
        [
            (xd + 0.66, d_start_y),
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
    strokes.append(_make_stroke(d_stem, w["letter_nib"], stroke_id="d_stem", group="letters", start_taper=st_taper, end_taper=0.02, start_min_ratio=st_min))

    e1_end = (xp - 0.16, 0.82) if connect_to_p else (xe1 + 0.82, 0.44)
    e1_th1 = grid.dir_deg(0.28, 0.72) if connect_to_p else grid.dir_deg(0.45, 0.55)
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
            e1_end,
        ],
        th0_deg=grid.dir_deg(0.55, 0.45),
        th1_deg=e1_th1,
        n_coeffs=13,
        reg_d1=0.025,
        reg_d2=0.010,
    )
    strokes.append(_make_stroke(e1_curve, w["e_nib"], stroke_id="e1", group="letters", start_taper=0.02, end_taper=0.04))

    if connect_to_p:
        p_entry = _guide_stroke(
            grid,
            [
                (xp - 0.16, 0.82),
                (xp - 0.05, p_entry_y - 0.12),
                (xp + 0.02, p_entry_y),
            ],
            th0_deg=grid.dir_deg(0.28, 0.72),
            th1_deg=grid.dir_deg(0.18, 0.55),
            n_coeffs=5,
            reg_d1=0.08,
            reg_d2=0.03,
        )
        strokes.append(_make_stroke(p_entry, w["hairline"], stroke_id="p_entry_join", group="letters", start_taper=0.02, end_taper=0.06))
    return strokes


def _build_lume_suffix(
    grid: CalligraphicGrid,
    w: dict[str, ContinuousWidthSpec],
    *,
    xl: float,
    l_looped: bool = True,
    l_asc_h: float = 2.12,
    p_exit_from: tuple[float, float] | None = None,
    e2_tail_end: tuple[float, float] | None = None,
    e2_tail_th1: float = -20.0,
) -> tuple[list[StrokeSpec], dict[str, float]]:
    """Build clean calligraphic 'l-u-m-e' suffix returning strokes + key x-anchors."""
    strokes: list[StrokeSpec] = []
    xu = xl + 0.72
    xm = xu + 1.38
    pm = 0.58
    xe2 = xm + 0.30 + 2 * pm + 0.62

    if p_exit_from is not None:
        if l_looped:
            p_exit = _guide_stroke(
                grid,
                [
                    p_exit_from,
                    (0.55 * p_exit_from[0] + 0.45 * xl, 0.22),
                    (xl - 0.04, 0.76),
                ],
                th0_deg=-4.0,
                th1_deg=grid.dir_deg(0.16, 0.96),
                n_coeffs=6,
                reg_d1=0.06,
                reg_d2=0.025,
            )
            strokes.append(_make_stroke(p_exit, w["hairline"], stroke_id="p_to_l_join", group="letters", start_taper=0.06, end_taper=0.02))
        else:
            # Clean entry hairline sweeping directly into lower half of unlooped 'l'
            p_exit = _guide_stroke(
                grid,
                [
                    p_exit_from,
                    (0.55 * p_exit_from[0] + 0.45 * xl, 0.20),
                    (xl - 0.02, 0.56),
                ],
                th0_deg=-4.0,
                th1_deg=grid.dir_deg(0.24, 0.84),
                n_coeffs=6,
                reg_d1=0.06,
                reg_d2=0.025,
            )
            strokes.append(_make_stroke(p_exit, w["hairline"], stroke_id="p_to_l_join", group="letters", start_taper=0.06, end_taper=0.10))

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

    # 'u'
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

    # 'm'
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

    # final 'e'
    tail_pt = e2_tail_end if e2_tail_end is not None else (xe2 + 0.72, 0.28)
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
            tail_pt,
        ],
        th0_deg=grid.dir_deg(0.55, 0.45),
        th1_deg=e2_tail_th1,
        n_coeffs=13,
        reg_d1=0.025,
        reg_d2=0.010,
    )
    end_tap = 0.04 if e2_tail_end is not None else 0.16
    strokes.append(_make_stroke(e2_curve, w["e_nib"], stroke_id="e2", group="letters", start_taper=0.02, end_taper=end_tap))
    return strokes, {"xl": xl, "xu": xu, "xm": xm, "xe2": xe2}


# ======================================================================================
# CONCEPT 1: THE FEATHERED 'p'
# Understated, refined lettering so the 'p' is the reveal: its stem descends like a bare
# quill and its bowl OPENS cleanly into a graceful, non-overlapping fan of curved barbs!
# ======================================================================================
def build_concept_01_feathered_p(prof: dict[str, Any]) -> tuple[list[StrokeSpec], list[StrokeSpec]]:
    grid = CalligraphicGrid(H=84.0, slant_deg=60.0)
    # Deliberately understated, light, airy letters so the feathered 'p' is the reveal
    w = _make_letter_width_palette(grid, prof, w_hair=1.35, w_shade=5.2, nib_gamma=2.5)
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    H = grid.H

    xd, xe1, xp, xl = 0.00, 1.24, 2.44, 4.62
    strokes = _build_de_prefix(grid, w, xd=xd, xe1=xe1, xp=xp, d_looped=False, d_asc_h=2.04, p_entry_y=1.14)

    w_quill = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=1.15,
        theta_shade_deg=grid.down_deg,
        nib_exponent=2.2,
        env_coeffs=[9.6],
        asym_swell_bias=0.12,
        u_peak=0.22,
        sig_l=0.18,
        sig_r=0.38,
        env_power=1.65,
        dir_blend=0.18,
    )
    w_bowl_open = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=1.05,
        theta_shade_deg=grid.down_deg - 15.0,
        nib_exponent=2.0,
        env_coeffs=[8.8],
        asym_swell_bias=0.30,
        u_peak=0.42,
        sig_l=0.24,
        sig_r=0.28,
        env_power=1.75,
        dir_blend=0.10,
    )
    w_fan_bold = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.68, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[6.0], asym_swell_bias=0.26,
        u_peak=u_peak_d * 0.84, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_fan_med = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.64, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[4.4], asym_swell_bias=0.22,
        u_peak=u_peak_d * 0.82, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_fan_fine = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.60, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[2.8], asym_swell_bias=0.16,
        u_peak=u_peak_d * 0.78, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )

    p_strokes: list[StrokeSpec] = []
    # 1. Clean bare quill stem curving subtly down-left to a razor needle tip
    p_quill = _guide_stroke(
        grid,
        [
            (xp + 0.02, 1.16),
            (xp + 0.02, 0.58),
            (xp + 0.02, 0.00),
            (xp + 0.00, -0.78),
            (xp - 0.10, -1.46),
            (xp - 0.34, -2.08),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.down_deg + 16.0,
        n_coeffs=9,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    p_strokes.append(_make_stroke(p_quill, w_quill, stroke_id="p_quill", group="p_feather", start_taper=0.06, end_taper=0.26, start_min_ratio=0.18, end_min_ratio=0.04))

    # 2. Lower crescent of the 'p' bowl: curls cleanly around the belly and OPENS into the lowest curved barb
    p_bowl_lower = _guide_stroke(
        grid,
        [
            (xp + 0.04, 0.15),
            (xp + 0.40, 0.00),
            (xp + 0.78, 0.24),
            (xp + 0.96, 0.62),
            (xp + 1.32, 0.88),
        ],
        th0_deg=22.0,
        th1_deg=-8.0,
        n_coeffs=9,
        reg_d1=0.05,
        reg_d2=0.02,
    )
    p_strokes.append(_make_stroke(p_bowl_lower, w_bowl_open, stroke_id="p_bowl_open_lower", group="p_feather", start_taper=0.12, end_taper=0.28, start_min_ratio=0.12, end_min_ratio=0.04))

    # 3. Upper arch of the 'p' bowl: emerges from upper stem, sweeps over the counter,
    #    and unfurls cleanly into a graduated, non-overlapping 5-barb fan clearing 'l'!
    p_bowl_upper = _guide_stroke(
        grid,
        [
            (xp + 0.02, 0.74),
            (xp + 0.30, 1.04),
            (xp + 0.68, 1.30),
            (xp + 1.18, 1.56),
        ],
        th0_deg=grid.dir_deg(0.30, 0.86),
        th1_deg=-10.0,
        n_coeffs=7,
        reg_d1=0.07,
        reg_d2=0.03,
    )
    p_strokes.append(_make_stroke(p_bowl_upper, w_fan_bold, stroke_id="p_bowl_open_upper", group="p_feather", start_taper=0.10, end_taper=0.28, start_min_ratio=0.14, end_min_ratio=0.04))

    # Monotonic, zero-crossover curved fan barbs radiating cleanly OUTWARD from the open bowl!
    fan_defs = [
        # Topmost airy crown barb arching over the upper bowl
        (p_bowl_upper, 0.16, -24.0, 1.32, [0.42, 0.76, 0.48, 0.10], w_fan_fine),
        # Upper-mid curved feather barb
        (p_bowl_upper, 0.30, -10.0, 1.34, [0.18, 0.40, 0.26, 0.06], w_fan_med),
        # Central fan blade unfurling straight outward-and-up from the open bowl
        (p_bowl_upper, 0.42,  14.0, 1.24, [-0.14, -0.34, -0.22, -0.05], w_fan_bold),
        # Lower-mid curved barb fanning gracefully OUTWARD-RIGHT from the open right belly (no cross-bar!)
        (p_bowl_lower, 0.62,  10.0, 1.04, [-0.18, -0.38, -0.24, -0.05], w_fan_med),
        # Delicate bottom trailing barb echoing the opening bowl belly
        (p_bowl_lower, 0.48,  20.0, 0.86, [-0.26, -0.46, -0.26, -0.05], w_fan_fine),
    ]
    for idx, (src_cv, u_src, dth, len_h, kc, wsp) in enumerate(fan_defs):
        bx, by, bth = _eval_curve_point_and_theta(src_cv, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        p_strokes.append(_make_stroke(cv, wsp, stroke_id=f"p_fan_barb_{idx+1}", group="p_feather", start_taper=0.14, end_taper=0.28, start_min_ratio=0.08, end_min_ratio=0.04))

    strokes.extend(p_strokes)
    lume, _ = _build_lume_suffix(grid, w, xl=xl, l_looped=False, l_asc_h=2.04, p_exit_from=(xp + 0.56, 0.04))
    strokes.extend(lume)
    return strokes, p_strokes


# ======================================================================================
# CONCEPT 2: THE UNRAVELLING FEATHER  ★
# A lush, compact, unmistakable calligraphic feather poised at the left gradually unfurls
# its lower vane into a single silky hairline thread that sweeps tangentially into 'd'
# and writes 'deplume' in one flowing gesture!
# ======================================================================================
def build_concept_02_unravelling_feather(prof: dict[str, Any]) -> list[StrokeSpec]:
    grid = CalligraphicGrid(H=84.0, slant_deg=55.0)
    w = _make_letter_width_palette(grid, prof, w_hair=1.35, w_shade=7.2, nib_gamma=2.7)
    u_peak_d, sig_l_d, sig_r_d, epow_d = _dennis_priors(prof)
    H = grid.H

    xd, xe1, xp, xl = 0.00, 1.24, 2.40, 4.04
    strokes: list[StrokeSpec] = []

    # --- LUSH, COMPACT HERO FEATHER POISED AT THE LEFT (unravelling seamlessly into 'd') ---
    w_rachis = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.85, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[5.8], asym_swell_bias=0.12,
        u_peak=0.26, sig_l=0.20, sig_r=0.40, env_power=1.65, dir_blend=0.0,
    )
    w_f_bold = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.68, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[6.8], asym_swell_bias=0.26,
        u_peak=u_peak_d * 0.84, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_f_med = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.64, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[5.0], asym_swell_bias=0.22,
        u_peak=u_peak_d * 0.82, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_f_fine = ContinuousWidthSpec(
        regime="open_envelope", w_hair=0.60, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[3.2], asym_swell_bias=0.16,
        u_peak=u_peak_d * 0.78, sig_l=sig_l_d, sig_r=sig_r_d, env_power=epow_d, dir_blend=0.0,
    )
    w_unravel = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.18, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[4.4], asym_swell_bias=0.14,
        u_peak=0.12, sig_l=0.09, sig_r=0.18, env_power=1.6, dir_blend=0.0,
    )

    fx = -2.56
    rachis = _guide_stroke(
        grid,
        [
            (fx - 0.18, -0.58),
            (fx - 0.02, 0.18),
            (fx + 0.16, 1.04),
            (fx + 0.56, 1.84),
            (fx + 1.18, 2.34),
        ],
        th0_deg=grid.dir_deg(0.14, 0.96),
        th1_deg=-12.0,
        n_coeffs=7,
        reg_d1=0.09,
        reg_d2=0.04,
    )
    strokes.append(_make_stroke(rachis, w_rachis, stroke_id="left_feather_rachis", group="feather_unravel", start_taper=0.22, end_taper=0.28, start_min_ratio=0.04, end_min_ratio=0.04))

    left_barbs = [
        (0.24, -46.0, 1.38, [1.05, 1.68, 1.10, 0.30], w_f_med),
        (0.35, -42.0, 1.56, [1.02, 1.60, 1.02, 0.26], w_f_bold),
        (0.47, -36.0, 1.50, [0.94, 1.44, 0.88, 0.22], w_f_bold),
        (0.60, -29.0, 1.24, [0.80, 1.20, 0.72, 0.16], w_f_med),
        (0.73, -21.0, 0.90, [0.64, 0.94, 0.52, 0.12], w_f_fine),
    ]
    for idx, (u_src, dth, len_h, kc, wsp) in enumerate(left_barbs):
        bx, by, bth = _eval_curve_point_and_theta(rachis, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        strokes.append(_make_stroke(cv, wsp, stroke_id=f"left_vane_barb_{idx+1}", group="feather_unravel", start_taper=0.14, end_taper=0.26, start_min_ratio=0.08, end_min_ratio=0.04))

    right_barbs = [
        (0.72,  24.0, 1.08, [-0.52, -0.88, -0.54, -0.12], w_f_fine),
        (0.59,  32.0, 1.44, [-0.48, -0.84, -0.50, -0.10], w_f_med),
        (0.46,  38.0, 1.62, [-0.44, -0.78, -0.44, -0.08], w_f_bold),
        (0.35,  44.0, 1.54, [-0.26, -0.18,  0.42,  0.38], w_f_med),
    ]
    for idx, (u_src, dth, len_h, kc, wsp) in enumerate(right_barbs):
        bx, by, bth = _eval_curve_point_and_theta(rachis, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        strokes.append(_make_stroke(cv, wsp, stroke_id=f"right_vane_barb_{idx+1}", group="feather_unravel", start_taper=0.14, end_taper=0.28, start_min_ratio=0.08, end_min_ratio=0.04))

    # THE UNRAVELLING THREAD: peels smoothly out of the lower-right vane belly (u=0.26),
    # sweeps gracefully under the gap and merges TANGENTIALLY right into 'd's baseline oval
    # with zero break and zero crossing inside 'd's counter!
    ux0, uy0, uth0 = _eval_curve_point_and_theta(rachis, 0.26)
    unravel_cv = compose_intrinsic_curve_from_guides(
        [
            (ux0, uy0),
            grid.pt(fx + 0.86, 0.56),
            grid.pt(fx + 1.48, 0.02),
            grid.pt(fx + 2.08, -0.18),
            grid.pt(xd + 0.02, -0.08),
            grid.pt(xd + 0.32, 0.00),
            grid.pt(xd + 0.52, 0.16),
        ],
        theta0_deg=uth0 + 44.0,
        theta1_deg=grid.dir_deg(0.55, 0.65),
        n_coeffs=11,
        reg_d1=0.025,
        reg_d2=0.010,
    )
    strokes.append(_make_stroke(unravel_cv, w_unravel, stroke_id="unravelling_thread", group="feather_unravel", start_taper=0.12, end_taper=0.06, start_min_ratio=0.10, end_min_ratio=0.70))

    strokes.extend(_build_de_prefix(grid, w, xd=xd, xe1=xe1, xp=xp, d_looped=True, d_asc_h=2.14, p_entry_y=1.14))

    p_stem = _guide_stroke(
        grid,
        [
            (xp + 0.02, 1.16),
            (xp + 0.02, 0.56),
            (xp + 0.02, 0.00),
            (xp + 0.00, -0.74),
            (xp - 0.12, -1.56),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.down_deg + 10.0,
        n_coeffs=8,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(p_stem, w["quill_nib"], stroke_id="p_quill", group="letters", start_taper=0.04, end_taper=0.26, start_min_ratio=0.20, end_min_ratio=0.05))

    p_bowl = _guide_stroke(
        grid,
        [
            (xp + 0.02, 0.64),
            (xp + 0.34, 1.00),
            (xp + 0.72, 0.86),
            (xp + 0.70, 0.30),
            (xp + 0.36, 0.00),
            (xp + 0.06, 0.14),
        ],
        th0_deg=grid.dir_deg(0.32, 0.80),
        th1_deg=-152.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(p_bowl, w["letter_nib"], stroke_id="p_bowl", group="letters", start_taper=0.08, end_taper=0.12))

    lume, _ = _build_lume_suffix(grid, w, xl=xl, l_looped=True, l_asc_h=2.14, p_exit_from=(xp + 0.54, 0.04))
    strokes.extend(lume)
    return strokes


# ======================================================================================
# CONCEPT 3: THE FEATHER WITHIN THE COUNTER  ★
# Sculptural bold dark crescent 'p' bowl whose WHITE NEGATIVE SPACE INSIDE defines a
# crisp, luminous notched miniature feather (100% pure ink strokes -> true transparent
# cutout on SVG, razor-sharp at both display scale and 24px/32px favicon scale!).
# ======================================================================================
def build_concept_03_counter_feather(prof: dict[str, Any]) -> tuple[list[StrokeSpec], list[StrokeSpec]]:
    grid = CalligraphicGrid(H=88.0, slant_deg=64.0)
    w = _make_letter_width_palette(grid, prof, w_hair=1.55, w_shade=10.6, nib_gamma=2.4)

    xd, xe1, xp, xl = 0.00, 1.30, 2.54, 4.56
    strokes = _build_de_prefix(grid, w, xd=xd, xe1=xe1, xp=xp, d_looped=False, d_asc_h=2.04, p_entry_y=1.06, connect_to_p=True)

    p_strokes: list[StrokeSpec] = []

    # 1. Bold sculpted 'p' stem (head sits cleanly flush with the bowl crown — no protruding spike!)
    w_p_stem = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=1.8,
        theta_shade_deg=grid.down_deg,
        nib_exponent=2.0,
        env_coeffs=[14.4],
        asym_swell_bias=0.12,
        u_peak=0.24,
        sig_l=0.24,
        sig_r=0.40,
        env_power=1.55,
        dir_blend=0.10,
    )
    p_stem = _guide_stroke(
        grid,
        [
            (xp - 0.02, 1.06),
            (xp + 0.00, 0.56),
            (xp + 0.00, 0.00),
            (xp - 0.02, -0.78),
            (xp - 0.14, -1.60),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.down_deg + 8.0,
        n_coeffs=8,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    p_strokes.append(_make_stroke(p_stem, w_p_stem, stroke_id="p_quill", group="p_feather", start_taper=0.06, end_taper=0.28, start_min_ratio=0.38, end_min_ratio=0.04))

    # 2. GENEROUS, BROAD DARK CRESCENT BOWL — richly shaded outer crescent with bright open counter!
    w_crescent_main = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=3.8,
        theta_shade_deg=grid.down_deg - 10.0,
        nib_exponent=1.8,
        env_coeffs=[28.0],
        asym_swell_bias=0.64,
        u_peak=0.48,
        sig_l=0.28,
        sig_r=0.26,
        env_power=1.50,
        dir_blend=0.04,
    )
    p_crescent = _guide_stroke(
        grid,
        [
            (xp - 0.01, 0.94),
            (xp + 0.46, 1.18),
            (xp + 1.04, 0.96),
            (xp + 1.08, 0.38),
            (xp + 0.62, -0.02),
            (xp + 0.04, 0.06),
        ],
        th0_deg=grid.dir_deg(0.55, 0.58),
        th1_deg=-168.0,
        n_coeffs=10,
        reg_d1=0.04,
        reg_d2=0.015,
    )
    p_strokes.append(_make_stroke(p_crescent, w_crescent_main, stroke_id="p_bowl_crescent", group="p_feather", start_taper=0.04, end_taper=0.06, start_min_ratio=0.38, end_min_ratio=0.24))

    # 3. Sculptural upper-left & lower-right cheeks shaping the white counter into a tilted feather silhouette
    w_cheek_upper = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.8, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[14.0], asym_swell_bias=-0.45,
        u_peak=0.42, sig_l=0.26, sig_r=0.28, env_power=1.6, dir_blend=0.0,
    )
    p_cheek_up = _guide_stroke(
        grid,
        [
            (xp + 0.02, 0.66),
            (xp + 0.24, 0.96),
            (xp + 0.58, 1.12),
            (xp + 0.94, 1.02),
        ],
        th0_deg=grid.dir_deg(0.26, 0.86),
        th1_deg=14.0,
        n_coeffs=6,
        reg_d1=0.07,
        reg_d2=0.03,
    )
    p_strokes.append(_make_stroke(p_cheek_up, w_cheek_upper, stroke_id="p_counter_upper_cheek", group="p_feather", start_taper=0.08, end_taper=0.14, start_min_ratio=0.24, end_min_ratio=0.16))

    w_cheek_lower = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.4, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[11.0], asym_swell_bias=0.45,
        u_peak=0.52, sig_l=0.26, sig_r=0.24, env_power=1.6, dir_blend=0.0,
    )
    p_cheek_lo = _guide_stroke(
        grid,
        [
            (xp + 0.14, 0.08),
            (xp + 0.56, 0.12),
            (xp + 0.92, 0.42),
            (xp + 0.94, 0.88),
        ],
        th0_deg=4.0,
        th1_deg=-86.0,
        n_coeffs=6,
        reg_d1=0.07,
        reg_d2=0.03,
    )
    p_strokes.append(_make_stroke(p_cheek_lo, w_cheek_lower, stroke_id="p_counter_lower_cheek", group="p_feather", start_taper=0.12, end_taper=0.18, start_min_ratio=0.14, end_min_ratio=0.10))

    # 4. BOLD TRIANGULAR FEATHER-VANE NOTCH WEDGES rooted DEEP INSIDE the dark crescent wall
    #    (zero floating gap!) tapering to crisp sharp V-bites into the white feather counter!
    w_notch_wedge = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=0.75,
        theta_shade_deg=0.0,
        nib_exponent=1.5,
        env_coeffs=[13.5],
        asym_swell_bias=0.0,
        u_peak=0.06,
        sig_l=0.06,
        sig_r=0.38,
        env_power=1.45,
        dir_blend=0.0,
    )
    # Right-side vane notch (rooted solidly inside the dark right belly at xp+1.04)
    notch_r = _guide_stroke(
        grid,
        [
            (xp + 1.04, 0.46),
            (xp + 0.80, 0.40),
            (xp + 0.62, 0.34),
        ],
        th0_deg=164.0,
        th1_deg=154.0,
        n_coeffs=5,
        reg_d1=0.10,
        reg_d2=0.04,
    )
    # Upper-left vane notch (rooted solidly inside the dark upper crown at xp+0.36, 1.12 -> ZERO gap!)
    notch_l = _guide_stroke(
        grid,
        [
            (xp + 0.36, 1.12),
            (xp + 0.40, 0.90),
            (xp + 0.46, 0.70),
        ],
        th0_deg=80.0,
        th1_deg=72.0,
        n_coeffs=5,
        reg_d1=0.10,
        reg_d2=0.04,
    )
    p_strokes.append(_make_stroke(notch_r, w_notch_wedge, stroke_id="p_counter_notch_right", group="p_feather", start_taper=0.02, end_taper=0.42, start_min_ratio=0.90, end_min_ratio=0.04))
    p_strokes.append(_make_stroke(notch_l, w_notch_wedge, stroke_id="p_counter_notch_left", group="p_feather", start_taper=0.02, end_taper=0.42, start_min_ratio=0.90, end_min_ratio=0.04))

    # 5. Whisper-fine, gracefully curving central rachis emerging from the lower-left stem
    w_counter_rachis = ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=0.55,
        theta_shade_deg=0.0,
        nib_exponent=1.5,
        env_coeffs=[2.4],
        asym_swell_bias=0.0,
        u_peak=0.12,
        sig_l=0.12,
        sig_r=0.42,
        env_power=1.6,
        dir_blend=0.0,
    )
    p_counter_rachis = _guide_stroke(
        grid,
        [
            (xp + 0.08, 0.14),
            (xp + 0.34, 0.40),
            (xp + 0.56, 0.62),
        ],
        th0_deg=grid.dir_deg(0.62, 0.72),
        th1_deg=grid.dir_deg(0.52, 0.82),
        n_coeffs=5,
        reg_d1=0.10,
        reg_d2=0.04,
    )
    p_strokes.append(_make_stroke(p_counter_rachis, w_counter_rachis, stroke_id="p_counter_rachis", group="p_feather", start_taper=0.02, end_taper=0.42, start_min_ratio=0.85, end_min_ratio=0.03))

    strokes.extend(p_strokes)
    lume, _ = _build_lume_suffix(grid, w, xl=xl, l_looped=False, l_asc_h=2.04, p_exit_from=(xp + 0.78, 0.04))
    strokes.extend(lume)
    return strokes, p_strokes


# ======================================================================================
# CONCEPT 4: THE PENMAN'S SIGNATURE
# Restrained, aristocratic 'deplume' whose final 'e' releases into a huge returning
# feather flourish beneath the entire word, built with lush nested Dennis bird crescents!
# ======================================================================================
def build_concept_04_penmans_signature(prof: dict[str, Any]) -> list[StrokeSpec]:
    grid = CalligraphicGrid(H=82.0, slant_deg=54.0)
    w = _make_letter_width_palette(grid, prof, w_hair=1.35, w_shade=7.2, nib_gamma=2.8)
    H = grid.H

    xd, xe1, xp, xl = 0.00, 1.24, 2.40, 4.04
    strokes = _build_de_prefix(grid, w, xd=xd, xe1=xe1, xp=xp, d_looped=True, d_asc_h=2.14, p_entry_y=1.14)

    p_stem = _guide_stroke(
        grid,
        [
            (xp + 0.02, 1.16),
            (xp + 0.02, 0.56),
            (xp + 0.02, 0.00),
            (xp + 0.00, -0.50),
            (xp - 0.08, -0.88),
        ],
        th0_deg=grid.down_deg,
        th1_deg=grid.down_deg + 8.0,
        n_coeffs=7,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(p_stem, w["quill_nib"], stroke_id="p_quill", group="letters", start_taper=0.04, end_taper=0.24, start_min_ratio=0.18, end_min_ratio=0.05))

    p_bowl = _guide_stroke(
        grid,
        [
            (xp + 0.02, 0.64),
            (xp + 0.34, 1.00),
            (xp + 0.72, 0.86),
            (xp + 0.70, 0.30),
            (xp + 0.36, 0.00),
            (xp + 0.06, 0.14),
        ],
        th0_deg=grid.dir_deg(0.32, 0.80),
        th1_deg=-152.0,
        n_coeffs=9,
        reg_d1=0.045,
        reg_d2=0.018,
    )
    strokes.append(_make_stroke(p_bowl, w["letter_nib"], stroke_id="p_bowl", group="letters", start_taper=0.08, end_taper=0.12))

    xm_est = xl + 0.72 + 1.38
    xe2_est = xm_est + 0.30 + 2 * 0.58 + 0.62
    e_release_pt = (xe2_est + 0.86, 0.24)
    lume, anc = _build_lume_suffix(
        grid, w, xl=xl, l_looped=True, l_asc_h=2.14,
        p_exit_from=(xp + 0.54, 0.04),
        e2_tail_end=e_release_pt,
        e2_tail_th1=-4.0,
    )
    strokes.extend(lume)
    xe2 = anc["xe2"]
    xm = anc["xm"]

    w_sig_rib = ContinuousWidthSpec(
        regime="open_envelope", w_hair=1.05, theta_shade_deg=0.0, nib_exponent=1.5,
        env_coeffs=[8.2], asym_swell_bias=0.18,
        u_peak=0.44, sig_l=0.26, sig_r=0.30, env_power=1.75, dir_blend=0.0,
    )
    sig_rib = _guide_stroke(
        grid,
        [
            e_release_pt,
            (xe2 + 1.38, -0.02),
            (xe2 + 1.44, -0.68),
            (xm + 0.70, -1.28),
            (xp + 0.90, -1.42),
            (xe1 - 0.15, -1.32),
            (xd - 1.05, -1.02),
            (xd - 1.95, -0.62),
        ],
        th0_deg=-4.0,
        th1_deg=-154.0,
        n_coeffs=11,
        reg_d1=0.06,
        reg_d2=0.025,
    )
    strokes.append(_make_stroke(sig_rib, w_sig_rib, stroke_id="signature_feather_rib", group="flourish", start_taper=0.04, end_taper=0.26, start_min_ratio=0.14, end_min_ratio=0.04))

    # Rich, bold nested Dennis bird-wing crescent strokes cascading smoothly beneath the returning rib!
    crescent_defs = [
        (0.24,  -6.0, 3.25, [-0.10, -0.38, -1.24, -2.35], 11.4),
        (0.32,  -6.0, 3.04, [-0.10, -0.38, -1.22, -2.28], 10.6),
        (0.40,  -6.0, 2.80, [-0.08, -0.36, -1.16, -2.18],  9.6),
        (0.48,  -5.0, 2.52, [-0.08, -0.34, -1.10, -2.06],  8.4),
        (0.56,  -5.0, 2.22, [-0.06, -0.30, -1.00, -1.90],  7.0),
        (0.64,  -4.0, 1.90, [-0.05, -0.26, -0.88, -1.68],  5.4),
    ]
    for idx, (u_src, dth, len_h, kc, pw) in enumerate(crescent_defs):
        bx, by, bth = _eval_curve_point_and_theta(sig_rib, u_src)
        cv = _barb_curve(bx, by, bth + dth, len_h * H, kc)
        w_cr = ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=0.72,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[pw],
            asym_swell_bias=0.32,
            u_peak=0.30,
            sig_l=0.20,
            sig_r=0.24,
            env_power=1.80,
            dir_blend=0.0,
        )
        strokes.append(_make_stroke(cv, w_cr, stroke_id=f"sig_nested_crescent_{idx+1}", group="flourish", start_taper=0.14, end_taper=0.32, start_min_ratio=0.08, end_min_ratio=0.04))

    return strokes


# ======================================================================================
# FRAMING, RENDERING, COMPARISON SHEETS & DIAGNOSTICS
# ======================================================================================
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

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=32.0, nib_angle_deg=55.0)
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


def _render_hi_res(doc: DeplumeDocument, scale: float = 2.2) -> np.ndarray:
    from deplume.render import svg_to_rgb

    svg = document_to_svg(doc)
    w_px = int(round(doc.canvas.width * scale))
    h_px = int(round(doc.canvas.height * scale))
    return svg_to_rgb(svg, width=w_px, height=h_px, background=doc.canvas.background)


def build_all_concepts(prof: dict[str, Any]) -> dict[str, DeplumeDocument]:
    meta_common = {
        "style_profile": prof["profile_id"],
        "representation": "first_class_intrinsic_bspline_kappa",
        "no_hobby_refit": True,
    }
    st1, p1 = build_concept_01_feathered_p(prof)
    st2 = build_concept_02_unravelling_feather(prof)
    st3, p3 = build_concept_03_counter_feather(prof)
    st4 = build_concept_04_penmans_signature(prof)

    return {
        "deplume_01_feathered_p": _frame_document(st1, name="deplume_feathered_p", metadata={**meta_common, "concept": "01_feathered_p"}),
        "deplume_02_unravelling_feather": _frame_document(st2, name="deplume_unravelling_feather", metadata={**meta_common, "concept": "02_unravelling_feather"}),
        "deplume_03_counter_feather": _frame_document(st3, name="deplume_counter_feather", metadata={**meta_common, "concept": "03_counter_feather"}),
        "deplume_04_penmans_signature": _frame_document(st4, name="deplume_penmans_signature", metadata={**meta_common, "concept": "04_penmans_signature"}),
        "deplume_05_mark_feathered_p": _frame_document(p1, pad_x=48.0, pad_y=44.0, name="deplume_mark_feathered_p", metadata={**meta_common, "concept": "mark_feathered_p", "derived_from": "deplume_01_feathered_p"}),
        "deplume_06_mark_counter_p": _frame_document(p3, pad_x=48.0, pad_y=44.0, name="deplume_mark_counter_p", metadata={**meta_common, "concept": "mark_counter_p", "derived_from": "deplume_03_counter_feather"}),
    }


def _compose_text_free_sheet(
    comps: dict[str, DeplumeDocument],
    *,
    bg_hex: str,
    ink_hex: str,
    out_path: Path,
    render_scale: float = 2.2,
) -> np.ndarray:
    """Pure TEXT-FREE gallery sheet: 2x2 wordmark concepts + dual standalone 'p' mark strip (hero/mid/favicon)."""
    bg_rgb = np.array(_hex_to_rgb(bg_hex), dtype=np.uint8)
    wordmarks = [
        "deplume_01_feathered_p",
        "deplume_02_unravelling_feather",
        "deplume_03_counter_feather",
        "deplume_04_penmans_signature",
    ]
    marks = ["deplume_05_mark_feathered_p", "deplume_06_mark_counter_p"]

    rasters = {k: _render_hi_res(_recolor_doc(comps[k], bg_hex, ink_hex), scale=render_scale) for k in wordmarks + marks}

    cell_w, cell_h, gap, outer, mark_band_h = 1380, 720, 64, 96, 660
    total_w = outer * 2 + cell_w * 2 + gap
    total_h = outer * 2 + cell_h * 2 + gap * 2 + mark_band_h
    canvas = np.full((total_h, total_w, 3), bg_rgb, dtype=np.uint8)

    ink_rgb = np.array(_hex_to_rgb(ink_hex), dtype=np.float64)
    rule_rgb = np.round(0.90 * bg_rgb.astype(np.float64) + 0.10 * ink_rgb).astype(np.uint8)
    y_div1 = outer + cell_h + gap // 2
    y_div2 = outer + cell_h * 2 + gap + gap // 2
    x_div = outer + cell_w + gap // 2
    canvas[y_div1 : y_div1 + 2, outer : total_w - outer] = rule_rgb
    canvas[y_div2 : y_div2 + 2, outer : total_w - outer] = rule_rgb
    canvas[outer : total_h - outer, x_div : x_div + 2] = rule_rgb

    def _paste_centered(img_arr: np.ndarray, bx: int, by: int, bw: int, bh: int, pad: int = 28) -> None:
        ih, iw = img_arr.shape[:2]
        sc = min((bw - 2 * pad) / max(iw, 1), (bh - 2 * pad) / max(ih, 1))
        nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        pil = Image.fromarray(img_arr).resize((nw, nh), Image.Resampling.LANCZOS)
        ox, oy = bx + (bw - nw) // 2, by + (bh - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = np.asarray(pil)

    positions = [
        (outer, outer),
        (outer + cell_w + gap, outer),
        (outer, outer + cell_h + gap),
        (outer + cell_w + gap, outer + cell_h + gap),
    ]
    for k, (px, py) in zip(wordmarks, positions):
        _paste_centered(rasters[k], px, py, cell_w, cell_h, pad=26)

    # Bottom band: left half = standalone feathered 'p' (from #1); right half = counter-feather 'p' (from #3)
    # Each shown at Hero, Medium, and Favicon-small scales!
    y_band = outer + cell_h * 2 + gap * 2
    for col_idx, mk in enumerate(marks):
        bx0 = outer + col_idx * (cell_w + gap)
        m_img = rasters[mk]
        _paste_centered(m_img, bx0 + 80, y_band + 20, 620, mark_band_h - 40, pad=28)
        _paste_centered(m_img, bx0 + 740, y_band + 160, 340, 340, pad=20)
        _paste_centered(m_img, bx0 + 1110, y_band + 255, 160, 160, pad=14)

    Image.fromarray(canvas).save(out_path, optimize=True)
    return canvas


def _render_diagnostics(comps: dict[str, DeplumeDocument]) -> None:
    """Detailed spine + ink audit PLUS 3x zoomed close-ups of every hero conceit & favicon test."""
    fig, axes = plt.subplots(len(comps), 2, figsize=(20, 3.6 * len(comps)), dpi=140)
    for row, (key, doc) in enumerate(comps.items()):
        ax_s, ax_i = axes[row]
        ax_s.set_facecolor(WARM_WHITE)
        for st in doc.strokes:
            assert st.intrinsic_spine is not None
            ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=220)
            col = "#C2410C" if st.group in ("p_feather", "feather_unravel") else ("#2563EB" if st.group == "flourish" else "#141316")
            lw = 1.6 if st.group != "letters" else 1.25
            ax_s.plot(ev["xy"][:, 0], ev["xy"][:, 1], color=col, lw=lw)
        ax_s.set_xlim(0, doc.canvas.width)
        ax_s.set_ylim(doc.canvas.height, 0)
        ax_s.set_aspect("equal")
        ax_s.set_title(f"{key} — Unweighted Intrinsic Spines ({len(doc.strokes)} strokes)", fontsize=10, fontweight="bold")
        ax_s.grid(alpha=0.16)

        ax_i.imshow(_render_hi_res(doc, scale=1.6))
        ax_i.set_title(f"{key} — Inked Continuous-Width Render", fontsize=10, fontweight="bold")
        ax_i.axis("off")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "concepts_spines_and_inked_audit.png", bbox_inches="tight")
    plt.close(fig)

    # Focused close-up & favicon stress-test sheet for #2 (unravelling feather) and #3 (counter feather)
    fig2, ax2 = plt.subplots(2, 4, figsize=(18, 9), dpi=150)
    d2_l = _recolor_doc(comps["deplume_02_unravelling_feather"], WARM_WHITE, RICH_BLACK_INK)
    d2_o = _recolor_doc(comps["deplume_02_unravelling_feather"], DEEP_BLACK_BG, SKATE_EGG_ORANGE)
    d6_l = _recolor_doc(comps["deplume_06_mark_counter_p"], WARM_WHITE, RICH_BLACK_INK)
    d6_o = _recolor_doc(comps["deplume_06_mark_counter_p"], DEEP_BLACK_BG, SKATE_EGG_ORANGE)

    r2_l = _render_hi_res(d2_l, scale=2.5)
    r2_o = _render_hi_res(d2_o, scale=2.5)
    # Crop left half of #2 (feather -> unravelling thread -> 'd')
    ax2[0, 0].imshow(r2_l[:, : int(r2_l.shape[1] * 0.52)])
    ax2[0, 0].set_title("#2 Unravelling Feather Zoom (Warm White)", fontsize=10)
    ax2[0, 1].imshow(r2_o[:, : int(r2_o.shape[1] * 0.52)])
    ax2[0, 1].set_title("#2 Unravelling Feather Zoom (Skate-Egg Orange)", fontsize=10)

    r6_l = _render_hi_res(d6_l, scale=3.0)
    r6_o = _render_hi_res(d6_o, scale=3.0)
    ax2[0, 2].imshow(r6_l)
    ax2[0, 2].set_title("#3 Counter-Feather 'p' Hero Zoom", fontsize=10)
    ax2[0, 3].imshow(r6_o)
    ax2[0, 3].set_title("#3 Counter-Feather 'p' Orange Zoom", fontsize=10)

    # True pixelated favicon renders (64px, 32px, 24px, 16px) upscaled with nearest-neighbor to inspect!
    def _square_favicon(img_arr: np.ndarray, sz: int, bg_hex: str) -> np.ndarray:
        ih, iw = img_arr.shape[:2]
        side = max(ih, iw)
        sq = np.full((side, side, 3), _hex_to_rgb(bg_hex), dtype=np.uint8)
        oy, ox = (side - ih) // 2, (side - iw) // 2
        sq[oy : oy + ih, ox : ox + iw] = img_arr
        small = Image.fromarray(sq).resize((sz, sz), Image.Resampling.LANCZOS)
        return np.asarray(small.resize((256, 256), Image.Resampling.NEAREST))

    for idx, (sz, bg, src, label) in enumerate([
        (64, WARM_WHITE, r6_l, "#3 Counter 'p' — 64px Icon"),
        (32, DEEP_BLACK_BG, r6_o, "#3 Counter 'p' — 32px Favicon"),
        (24, DEEP_BLACK_BG, r6_o, "#3 Counter 'p' — 24px Favicon"),
        (24, WARM_WHITE, r6_l, "#3 Counter 'p' — 24px Light"),
    ]):
        ax2[1, idx].imshow(_square_favicon(src, sz, bg))
        ax2[1, idx].set_title(label, fontsize=10)

    for a in ax2.ravel():
        a.axis("off")
    fig2.tight_layout()
    fig2.savefig(DIAG_DIR / "focus_unravelling_and_counter_favicon.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    prof = json.loads(PROFILE_PATH.read_text())
    comps = build_all_concepts(prof)
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.2, max_width=32.0, nib_angle_deg=55.0)

    report: dict[str, Any] = {
        "profile_id": prof["profile_id"],
        "palettes": {
            "light": {"bg": WARM_WHITE, "ink": RICH_BLACK_INK},
            "orange_dark": {"bg": DEEP_BLACK_BG, "ink": SKATE_EGG_ORANGE},
        },
        "compositions": {},
    }

    print("=== EXPORTING 4 CONCEPTUAL CONSTRUCTIONS + 2 STANDALONE MARKS ===")
    for key, doc in comps.items():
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
        edit_id = "p_quill" if any(s.id == "p_quill" for s in doc.strokes) else doc.strokes[0].id
        doc_ed = edit_stroke(doc, edit_id, dx=10.0, dy=-6.0, pressure_scale=1.15)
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
            f"  {key:<32} | strokes={len(doc.strokes):2d} | first_class={all_first_class} | editable={editable} "
            f"| worst spine={worst_sp_pos:.4f}px/{worst_sp_tan:.2f}° | worst edge={worst_ed_pos:.4f}px"
        )

    (DIAG_DIR / "concepts_export_bounds_report.json").write_text(json.dumps(report, indent=2))
    _render_diagnostics(comps)

    print("\n=== RENDERING TEXT-FREE COMPARISON SHEETS ===")
    sheet_light = _compose_text_free_sheet(
        comps, bg_hex=WARM_WHITE, ink_hex=RICH_BLACK_INK,
        out_path=OUT_DIR / "comparison_sheet_black_on_warm_white.png",
    )
    sheet_orange = _compose_text_free_sheet(
        comps, bg_hex=DEEP_BLACK_BG, ink_hex=SKATE_EGG_ORANGE,
        out_path=OUT_DIR / "comparison_sheet_skate_egg_orange_on_black.png",
    )
    sh, sw = sheet_light.shape[:2]
    half_w, half_h = sw // 2, sh // 2
    p_l = np.asarray(Image.fromarray(sheet_light).resize((half_w, half_h), Image.Resampling.LANCZOS))
    p_o = np.asarray(Image.fromarray(sheet_orange).resize((half_w, half_h), Image.Resampling.LANCZOS))
    Image.fromarray(np.concatenate([p_l, p_o], axis=1)).save(OUT_DIR / "comparison_sheet_dual_palette.png", optimize=True)
    print("Saved conceptual comparison sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
