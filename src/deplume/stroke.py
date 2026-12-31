"""Variable-width stroke expansion with C2 width profiles, cusp clamping, and terminals.

Expands both open chains and closed cyclic Hobby G2 spines into smooth cubic Bézier
closed outlines (or outer+inner contour pairs for closed loops) suitable for SVG,
raster evaluation, and interactive editing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .geometry import CubicSeg, eval_pen_half_widths, solve_hobby_spline
from .schema import PenSpec, StrokeSpec, TerminalSpec


@dataclass
class ExpandedStroke:
    stroke_id: str
    group: str
    rule_id: str | None
    spine_segs: list[CubicSeg]
    contours: list[list[CubicSeg]]  # 1 closed contour for open stroke; 2 (outer, inner) for closed loop
    spine_pts: np.ndarray  # complex128 sampled spine
    half_widths_l: np.ndarray
    half_widths_r: np.ndarray
    arc_s: np.ndarray
    closed: bool = False
    polarity: str = "ink"


def _ellipse_point_and_tangent(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float, phi: float
) -> tuple[complex, complex]:
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(phi), math.sin(phi)
    u, v = rx * cp, ry * sp
    px = cx + u * ct - v * st
    py = cy + u * st + v * ct
    du, dv = -rx * sp, ry * cp
    tx = du * ct - dv * st
    ty = du * st + dv * ct
    m = max(math.hypot(tx, ty), 1e-12)
    return complex(px, py), complex(tx / m, ty / m)


def _ellipse_arc_cubics(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float, phi0: float, phi1: float
) -> list[CubicSeg]:
    delta = phi1 - phi0
    if abs(delta) < 1e-6:
        return []
    n_sub = max(1, int(math.ceil(abs(delta) / (math.pi * 0.5))))
    dphi = delta / n_sub
    alpha = (4.0 / 3.0) * math.tan(dphi * 0.25)
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)

    def map_pt(u: float, v: float) -> complex:
        return complex(cx + u * ct - v * st, cy + u * st + v * ct)

    segs: list[CubicSeg] = []
    for k in range(n_sub):
        a0 = phi0 + k * dphi
        a1 = a0 + dphi
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p0 = map_pt(rx * c0, ry * s0)
        p1 = map_pt(rx * (c0 - alpha * s0), ry * (s0 + alpha * c0))
        p2 = map_pt(rx * (c1 + alpha * s1), ry * (s1 - alpha * c1))
        p3 = map_pt(rx * c1, ry * s1)
        segs.append(CubicSeg(p0, p1, p2, p3))
    return segs


def _auto_contact_angles(
    neck_l: complex,
    neck_r: complex,
    term: TerminalSpec,
) -> tuple[float, float]:
    th = math.radians(term.angle_deg)
    ct, st = math.cos(th), math.sin(th)
    c = complex(term.cx, term.cy)

    def to_local_angle(z: complex) -> float:
        d = z - c
        u = (d.real * ct + d.imag * st) / max(term.rx, 1e-6)
        v = (-d.real * st + d.imag * ct) / max(term.ry, 1e-6)
        return math.atan2(v, u)

    neck_mid = 0.5 * (neck_l + neck_r)
    ang_neck = to_local_angle(neck_mid)
    ang_l = to_local_angle(neck_l)
    ang_r = to_local_angle(neck_r)
    d_short = (ang_r - ang_l + math.pi) % (2.0 * math.pi) - math.pi
    spread = math.radians(52.0)
    if d_short > 0:
        return ang_neck - spread, ang_neck - 2.0 * math.pi + spread
    return ang_neck + spread, ang_neck + 2.0 * math.pi - spread


def build_terminal_cap(
    neck_l: complex,
    tan_l: complex,
    neck_r: complex,
    tan_r: complex,
    term: TerminalSpec,
) -> list[CubicSeg]:
    if term.kind == "flat":
        return [CubicSeg(neck_l, neck_l + (neck_r - neck_l) / 3.0, neck_r - (neck_r - neck_l) / 3.0, neck_r, is_line=True)]

    if term.kind in ("round", "taper"):
        mid = 0.5 * (neck_l + neck_r)
        r_vec = neck_l - mid
        r = abs(r_vec)
        if r < 1e-5:
            return []
        t_avg = tan_l + tan_r
        tm = abs(t_avg)
        t_dir = (t_avg / tm) if tm > 1e-6 else complex(-r_vec.imag / r, r_vec.real / r)
        if t_dir.real * tan_l.real + t_dir.imag * tan_l.imag < 0:
            t_dir = -t_dir
        ext = r * (1.35 if term.kind == "taper" else 1.0)
        apex = mid + t_dir * ext
        k = (0.45 if term.kind == "taper" else 0.5522847498) * r
        s1 = CubicSeg(neck_l, neck_l + tan_l * k, apex + (neck_l - mid) * 0.45, apex)
        s2 = CubicSeg(apex, apex + (neck_r - mid) * 0.45, neck_r + tan_r * k, neck_r)
        return [s1, s2]

    if term.kind == "teardrop":
        auto_l, auto_r = _auto_contact_angles(neck_l, neck_r, term)
        phi_l = math.radians(term.phi_l_deg) if term.phi_l_deg is not None else auto_l
        phi_r = math.radians(term.phi_r_deg) if term.phi_r_deg is not None else auto_r
        sweep = phi_r - phi_l
        if abs(sweep) < 1e-3:
            phi_l, phi_r = auto_l, auto_r
            sweep = phi_r - phi_l
        sweep_sign = 1.0 if sweep > 0 else -1.0

        b_l, u_l = _ellipse_point_and_tangent(term.cx, term.cy, term.rx, term.ry, term.angle_deg, phi_l)
        b_r, u_r = _ellipse_point_and_tangent(term.cx, term.cy, term.rx, term.ry, term.angle_deg, phi_r)
        u_l = u_l * sweep_sign
        u_r = u_r * sweep_sign

        dl = abs(b_l - neck_l)
        c_left = CubicSeg(
            neck_l,
            neck_l + tan_l * (term.neck_t_l * dl),
            b_l - u_l * (term.bulb_t_l * dl),
            b_l,
        )
        arc_segs = _ellipse_arc_cubics(term.cx, term.cy, term.rx, term.ry, term.angle_deg, phi_l, phi_r)
        dr = abs(neck_r - b_r)
        c_right = CubicSeg(
            b_r,
            b_r + u_r * (term.bulb_t_r * dr),
            neck_r + tan_r * (term.neck_t_r * dr),
            neck_r,
        )
        return [c_left, *arc_segs, c_right]

    raise ValueError(f"Unknown terminal kind: {term.kind}")


def _eval_c2_scalar(xs: np.ndarray, ys: np.ndarray, x_eval: np.ndarray, closed: bool = False) -> np.ndarray:
    if len(xs) <= 1:
        return np.full_like(x_eval, ys[0] if len(ys) else 1.0)
    # Deduplicate strictly increasing xs
    keep = np.concatenate([[True], np.diff(xs) > 1e-6])
    xs = xs[keep]
    ys = ys[keep]
    if len(xs) == 1:
        return np.full_like(x_eval, ys[0])
    if len(xs) == 2:
        return np.interp(x_eval, xs, ys)
    if closed and abs(ys[0] - ys[-1]) < 1e-6 and len(xs) >= 4:
        cs = CubicSpline(xs, ys, bc_type="periodic")
    else:
        cs = CubicSpline(xs, ys, bc_type="natural")
    return cs(x_eval)


def _fit_cubic_hermite_samples(pts: np.ndarray, t0: complex, t1: complex) -> tuple[CubicSeg, float]:
    p0, p3 = complex(pts[0]), complex(pts[-1])
    n = len(pts)
    chord = abs(p3 - p0)
    if chord < 1e-6 or n <= 2:
        return CubicSeg(p0, p0 + (p3 - p0) / 3.0, p3 - (p3 - p0) / 3.0, p3, is_line=True), 0.0

    ds = np.abs(np.diff(pts))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot < 1e-9:
        return CubicSeg(p0, p0, p3, p3, is_line=True), 0.0
    u = s / tot
    om = 1.0 - u
    b0 = om**3
    b1 = 3.0 * (om**2) * u
    b2 = 3.0 * om * (u**2)
    b3 = u**3

    base = p0 * (b0 + b1) + p3 * (b2 + b3)
    rhs = pts - base
    v1 = b1 * t0
    v2 = -b2 * t1

    m11 = float(np.sum(v1.real**2 + v1.imag**2))
    m12 = float(np.sum(v1.real * v2.real + v1.imag * v2.imag))
    m22 = float(np.sum(v2.real**2 + v2.imag**2))
    r1 = float(np.sum(v1.real * rhs.real + v1.imag * rhs.imag))
    r2 = float(np.sum(v2.real * rhs.real + v2.imag * rhs.imag))

    det = m11 * m22 - m12 * m12
    if det > 1e-12:
        a = (m22 * r1 - m12 * r2) / det
        b = (-m12 * r1 + m11 * r2) / det
    else:
        a = b = chord / 3.0

    a = min(max(a, 0.06 * chord), 0.72 * chord)
    b = min(max(b, 0.06 * chord), 0.72 * chord)
    seg = CubicSeg(p0, p0 + t0 * a, p3 - t1 * b, p3)
    err = float(np.max(np.abs(seg.points_vec(u) - pts)))
    return seg, err


def _fit_offset_adaptive(
    pts: np.ndarray,
    tans: np.ndarray,
    tol: float = 0.16,
    max_depth: int = 4,
) -> list[CubicSeg]:
    p0, p3 = pts[0], pts[-1]
    chord = p3 - p0
    L = abs(chord)
    if L > 1e-6:
        dir_c = chord / L
        rel = pts - p0
        perp = np.abs(rel.real * (-dir_c.imag) + rel.imag * dir_c.real)
        if float(perp.max()) <= tol * 0.45:
            return [CubicSeg(complex(p0), complex(p0 + chord / 3.0), complex(p3 - chord / 3.0), complex(p3), is_line=True)]

    seg, err = _fit_cubic_hermite_samples(pts, complex(tans[0]), complex(tans[-1]))
    if err <= tol or max_depth <= 0 or len(pts) < 9:
        return [seg]
    mid = len(pts) // 2
    return _fit_offset_adaptive(pts[: mid + 1], tans[: mid + 1], tol=tol, max_depth=max_depth - 1) + _fit_offset_adaptive(
        pts[mid:], tans[mid:], tol=tol, max_depth=max_depth - 1
    )


def _eval_cubic_fit_errors(
    seg: CubicSeg,
    pts: np.ndarray,
    tans: np.ndarray,
    kappas: np.ndarray | None = None,
) -> tuple[float, float, float, int]:
    """Evaluate max position (px), max tangent (deg), max relative curvature error, and worst index."""
    ds = np.abs(np.diff(pts))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot < 1e-9 or len(pts) <= 2:
        return 0.0, 0.0, 0.0, len(pts) // 2
    u = s / tot
    p_c = seg.points_vec(u)
    d1 = seg.deriv_vec(u)
    sp = np.maximum(np.abs(d1), 1e-9)
    t_c = d1 / sp

    pos_e = np.abs(p_c - pts)
    dot = np.clip(t_c.real * tans.real + t_c.imag * tans.imag, -1.0, 1.0)
    tan_e = np.degrees(np.arccos(dot))

    if kappas is not None and len(kappas) == len(pts):
        k_c = seg.curvature_vec(u)
        # Scale-aware curvature discrepancy (normalized by local curvature + gentle baseline 0.02 1/px)
        k_e = np.abs(k_c - kappas) / (np.abs(kappas) + 0.02)
        # Ignore single-sample boundary derivatives if very short
        if len(k_e) >= 5:
            k_e[0] = k_e[-1] = 0.0
    else:
        k_e = np.zeros_like(pos_e)

    combined = pos_e / 0.06 + tan_e / 1.0 + k_e / 0.15
    # Avoid splitting right on endpoints
    if len(combined) > 4:
        worst_idx = int(np.argmax(combined[2:-2])) + 2
    else:
        worst_idx = len(pts) // 2
    return float(pos_e.max()), float(tan_e.max()), float(k_e.max()), worst_idx


def _fit_curve_curvature_aware(
    pts: np.ndarray,
    tans: np.ndarray,
    kappas: np.ndarray | None = None,
    *,
    pos_tol: float = 0.06,
    tan_tol_deg: float = 1.0,
    curv_rel_tol: float = 0.14,
    max_depth: int = 8,
) -> list[CubicSeg]:
    """Adaptive Hermite cubic export enforcing verified bounds on position, tangent, and curvature."""
    if len(pts) <= 2:
        p0, p3 = complex(pts[0]), complex(pts[-1])
        return [CubicSeg(p0, p0 + (p3 - p0) / 3.0, p3 - (p3 - p0) / 3.0, p3, is_line=True)]

    # Split upfront if total turning over this span exceeds 48 deg so cubics stay strictly well-conditioned
    th = np.unwrap(np.arctan2(tans.imag, tans.real))
    span_deg = float(np.degrees(np.max(th) - np.min(th)))
    if span_deg > 48.0 and len(pts) >= 7 and max_depth > 0:
        mid = len(pts) // 2
        k_l = kappas[: mid + 1] if kappas is not None else None
        k_r = kappas[mid:] if kappas is not None else None
        return _fit_curve_curvature_aware(
            pts[: mid + 1], tans[: mid + 1], k_l, pos_tol=pos_tol, tan_tol_deg=tan_tol_deg, curv_rel_tol=curv_rel_tol, max_depth=max_depth - 1
        ) + _fit_curve_curvature_aware(
            pts[mid:], tans[mid:], k_r, pos_tol=pos_tol, tan_tol_deg=tan_tol_deg, curv_rel_tol=curv_rel_tol, max_depth=max_depth - 1
        )

    seg, _ = _fit_cubic_hermite_samples(pts, complex(tans[0]), complex(tans[-1]))
    pe, te, ke, worst_idx = _eval_cubic_fit_errors(seg, pts, tans, kappas)
    if (pe <= pos_tol and te <= tan_tol_deg and ke <= curv_rel_tol) or max_depth <= 0 or len(pts) < 6:
        return [seg]

    split = max(2, min(len(pts) - 3, worst_idx))
    k_l = kappas[: split + 1] if kappas is not None else None
    k_r = kappas[split:] if kappas is not None else None
    return _fit_curve_curvature_aware(
        pts[: split + 1], tans[: split + 1], k_l, pos_tol=pos_tol, tan_tol_deg=tan_tol_deg, curv_rel_tol=curv_rel_tol, max_depth=max_depth - 1
    ) + _fit_curve_curvature_aware(
        pts[split:], tans[split:], k_r, pos_tol=pos_tol, tan_tol_deg=tan_tol_deg, curv_rel_tol=curv_rel_tol, max_depth=max_depth - 1
    )


def _global_unit_tangents(pts: np.ndarray, s_param: np.ndarray, fallback_T: np.ndarray, closed: bool = False) -> np.ndarray:
    if closed and len(pts) >= 4:
        # Wrap periodic finite difference
        prev_p = np.roll(pts[:-1], 1)
        next_p = np.roll(pts[:-1], -1)
        d_core = next_p - prev_p
        d = np.concatenate([d_core, d_core[:1]])
    else:
        dx = np.gradient(pts.real, s_param, edge_order=2 if len(pts) >= 3 else 1)
        dy = np.gradient(pts.imag, s_param, edge_order=2 if len(pts) >= 3 else 1)
        d = dx + 1j * dy
    mags = np.abs(d)
    out = np.where(mags > 1e-7, d / np.maximum(mags, 1e-7), fallback_T)
    dot_ok = (out.real * fallback_T.real + out.imag * fallback_T.imag) > 0.12
    return np.where(dot_ok, out, fallback_T)


def _eval_smooth_width_and_deriv(
    xs: np.ndarray,
    ys: np.ndarray,
    x_eval: np.ndarray,
    scale_dx_ds: float,
    closed: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth, non-ringing half-width and its analytic arc-length derivative dh/ds.

    Uses shape-preserving PCHIP interpolation for open strokes (eliminating natural-cubic
    Runge overshoot/ringing near rapid hairline-to-swell transitions) and periodic cubic
    splines for closed cyclic strokes.
    """
    if len(xs) <= 1:
        val = float(ys[0]) if len(ys) else 1.0
        return np.full_like(x_eval, val, dtype=np.float64), np.zeros_like(x_eval, dtype=np.float64)
    keep = np.concatenate([[True], np.diff(xs) > 1e-6])
    xs = xs[keep]
    ys = ys[keep]
    if len(xs) == 1:
        return np.full_like(x_eval, float(ys[0]), dtype=np.float64), np.zeros_like(x_eval, dtype=np.float64)
    if len(xs) == 2:
        slope = (float(ys[1]) - float(ys[0])) / max(float(xs[1] - xs[0]), 1e-9)
        return np.interp(x_eval, xs, ys), np.full_like(x_eval, slope * scale_dx_ds, dtype=np.float64)
    if closed and abs(float(ys[0]) - float(ys[-1])) < 1e-6 and len(xs) >= 4:
        cs = CubicSpline(xs, ys, bc_type="periodic")
        return cs(x_eval), cs.derivative(1)(x_eval) * scale_dx_ds
    from scipy.interpolate import PchipInterpolator

    pc = PchipInterpolator(xs, ys)
    return pc(x_eval), pc.derivative(1)(x_eval) * scale_dx_ds


def _apply_taper_envelope_and_deriv(
    u: np.ndarray,
    h: np.ndarray,
    dh_ds: np.ndarray,
    tot_len: float,
    start_term: TerminalSpec,
    end_term: TerminalSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply C1 cubic Hermite terminal taper and update dh/ds analytically."""
    out = h.copy()
    dout = dh_ds.copy()
    inv_L = 1.0 / max(tot_len, 1e-9)
    if start_term.kind == "taper" and start_term.taper_fraction > 1e-4:
        tf = min(start_term.taper_fraction, 0.45)
        mask = u < tf
        if np.any(mask):
            t = u[mask] / tf
            ease = 3.0 * t * t - 2.0 * t * t * t
            dease_ds = (6.0 * t * (1.0 - t)) * (inv_L / tf)
            r0 = start_term.tip_radius
            dout[mask] = dout[mask] * ease + (out[mask] - r0) * dease_ds
            out[mask] = r0 + (out[mask] - r0) * ease
    if end_term.kind == "taper" and end_term.taper_fraction > 1e-4:
        tf = min(end_term.taper_fraction, 0.45)
        mask = u > (1.0 - tf)
        if np.any(mask):
            t = (1.0 - u[mask]) / tf
            ease = 3.0 * t * t - 2.0 * t * t * t
            dease_ds = -(6.0 * t * (1.0 - t)) * (inv_L / tf)
            r0 = end_term.tip_radius
            dout[mask] = dout[mask] * ease + (out[mask] - r0) * dease_ds
            out[mask] = r0 + (out[mask] - r0) * ease
    # Smooth C2 soft-floor above 0.18px (identical for h >= 0.20px)
    floor = 0.18
    band = 0.02
    t_f = np.maximum(0.0, (floor + band) - out) / band
    out_floor = np.where(out >= floor + band, out, floor + band * np.exp(-t_f))
    dfloor_dh = np.where(out >= floor + band, 1.0, np.exp(-t_f))
    return out_floor, dout * dfloor_dh


def _smooth_curvature_cap_and_deriv(
    h: np.ndarray,
    dh_ds: np.ndarray,
    kappa_inward: np.ndarray,
    s_all: np.ndarray,
    *,
    alpha: float = 0.88,
    r0: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce inner-offset cusp safety ``h < alpha / kappa_inward`` with a C2-smooth cap.

    For ``r = h * k_+ / alpha <= r0``, returns ``h`` identically (zero perturbation on normal
    regions). For ``r > r0``, sets ``h_safe = h / (r0 + ((r - r0)^3 + (1 - r0)^3)^(1/3))``
    which is C2-continuous at ``r = r0`` (``f(r0)=1, f'(r0)=0, f''(r0)=0``) and strictly
    satisfies ``h_safe < alpha / k_+`` for all ``r > 0``.
    """
    k_pos = np.maximum(kappa_inward, 0.0)
    r = h * k_pos / alpha
    d = 1.0 - r0
    t = np.maximum(0.0, r - r0)
    u3 = t * t * t + d * d * d
    g = r0 + np.cbrt(u3)
    f = 1.0 / g
    h_safe = h * f

    # Exact chain rule: df/dr = -g'(r) / g(r)^2 where g'(r) = t^2 / u3^(2/3)
    dg_dr = np.where(t > 0.0, (t * t) / np.power(u3, 2.0 / 3.0), 0.0)
    df_dr = -dg_dr * (f * f)
    dk_ds = np.clip(np.gradient(k_pos, s_all, edge_order=2 if len(s_all) >= 3 else 1), -2.0, 2.0)
    # dh_safe/ds = (f + r * df/dr) * dh/ds + h * df/dr * (h / alpha) * dk/ds
    dh_safe_ds = (f + r * df_dr) * dh_ds + (h * h / alpha) * df_dr * dk_ds
    return h_safe, dh_safe_ds


def _sample_spine_widths_and_derivs(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    samples_per_seg: int = 21,
) -> tuple[list[CubicSeg], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Internal sampler returning spine kinematics plus smooth half-widths and analytic dh/ds.

    Supports both first-class ``stroke.intrinsic_spine`` / ``stroke.continuous_width``
    (evaluated directly from the continuous curvature and width functions with zero Hobby
    conversion or width-sample caps) and legacy Hobby-knot ``StrokeSpec`` documents.
    """
    empty_c = np.empty(0, dtype=np.complex128)
    empty_f = np.empty(0, dtype=np.float64)

    if stroke.intrinsic_spine is not None:
        from .intrinsic_eval import evaluate_continuous_width_spec, evaluate_intrinsic_spine_spec

        ev = evaluate_intrinsic_spine_spec(stroke.intrinsic_spine)
        c_all = ev["c"]
        T_all = ev["T"]
        kappa_all = ev["kappa"]
        s_all = ev["s"]
        u_all = ev["u"]
        s_max = max(float(s_all[-1]), 1e-9)
        if len(c_all) < 2 or s_max < 1e-5:
            return [], empty_c, empty_c, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f

        # Export curvature-aware spine cubics directly from true intrinsic (c, T, kappa)
        spine_segs = _fit_curve_curvature_aware(
            c_all, T_all, kappa_all, pos_tol=0.06, tan_tol_deg=1.0, curv_rel_tol=0.14, max_depth=9
        )

        if stroke.continuous_width is not None:
            hl, hr = evaluate_continuous_width_spec(
                stroke.continuous_width, u_all, ev["theta"], ev["kappa_norm"], width_scale=stroke.width_scale
            )
            dhl_ds = np.gradient(hl, s_all, edge_order=2 if len(s_all) >= 3 else 1)
            dhr_ds = np.gradient(hr, s_all, edge_order=2 if len(s_all) >= 3 else 1)
        elif stroke.width_profile:
            u_wp = np.array([wp.u for wp in stroke.width_profile], dtype=np.float64)
            wl_wp = np.array([wp.wl for wp in stroke.width_profile], dtype=np.float64)
            wr_wp = np.array([wp.wr for wp in stroke.width_profile], dtype=np.float64)
            order = np.argsort(u_wp)
            hl_raw, dhl_ds = _eval_smooth_width_and_deriv(
                u_wp[order], wl_wp[order] * stroke.width_scale, u_all, 1.0 / s_max, closed=stroke.closed
            )
            hr_raw, dhr_ds = _eval_smooth_width_and_deriv(
                u_wp[order], wr_wp[order] * stroke.width_scale, u_all, 1.0 / s_max, closed=stroke.closed
            )
            hl = np.maximum(0.16, hl_raw)
            hr = np.maximum(0.16, hr_raw)
        else:
            hl, hr = eval_pen_half_widths(pen, T_all, np.full_like(u_all, 0.45), width_scale=stroke.width_scale)
            dhl_ds = np.gradient(hl, s_all, edge_order=2 if len(s_all) >= 3 else 1)
            dhr_ds = np.gradient(hr, s_all, edge_order=2 if len(s_all) >= 3 else 1)

        if not stroke.closed:
            hl, dhl_ds = _apply_taper_envelope_and_deriv(u_all, hl, dhl_ds, s_max, stroke.start_terminal, stroke.end_terminal)
            hr, dhr_ds = _apply_taper_envelope_and_deriv(u_all, hr, dhr_ds, s_max, stroke.start_terminal, stroke.end_terminal)

        hl_safe, dhl_safe_ds = _smooth_curvature_cap_and_deriv(hl, dhl_ds, kappa_all, s_all, alpha=0.88, r0=0.55)
        hr_safe, dhr_safe_ds = _smooth_curvature_cap_and_deriv(hr, dhr_ds, -kappa_all, s_all, alpha=0.88, r0=0.55)
        return spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, dhl_safe_ds, dhr_safe_ds

    spine_segs = solve_hobby_spline(stroke.knots, closed=stroke.closed)
    if not spine_segs:
        return [], empty_c, empty_c, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f

    seg_lens = [max(s.length(), 1e-6) for s in spine_segs]
    knot_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    tot_len = float(knot_s[-1])
    if tot_len < 1e-5:
        return spine_segs, empty_c, empty_c, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f

    c_list, T_list, k_list, s_list = [], [], [], []
    ts = np.linspace(0.0, 1.0, samples_per_seg)
    for idx, seg in enumerate(spine_segs):
        c_pts = seg.points_vec(ts)
        c_d1 = seg.deriv_vec(ts)
        sp = np.maximum(np.abs(c_d1), 1e-9)
        T = c_d1 / sp
        if abs(c_d1[0]) < 1e-7:
            T[0] = seg.unit_tangent(0.0)
        if abs(c_d1[-1]) < 1e-7:
            T[-1] = seg.unit_tangent(1.0)
        kappa = seg.curvature_vec(ts)
        seg_ds = np.abs(np.diff(c_pts))
        local_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
        s_glob = knot_s[idx] + local_s * (seg_lens[idx] / max(float(local_s[-1]), 1e-9))
        if idx > 0:
            c_pts, T, kappa, s_glob = c_pts[1:], T[1:], kappa[1:], s_glob[1:]
        c_list.append(c_pts)
        T_list.append(T)
        k_list.append(kappa)
        s_list.append(s_glob)

    c_all = np.concatenate(c_list)
    T_all = np.concatenate(T_list)
    kappa_all = np.concatenate(k_list)
    s_all = np.concatenate(s_list) + np.linspace(0.0, 1e-6, sum(len(x) for x in s_list))
    s_max = max(float(s_all[-1]), 1e-9)
    u_all = np.clip(s_all / s_max, 0.0, 1.0)

    if stroke.continuous_width is not None:
        from .intrinsic_eval import evaluate_continuous_width_spec

        th_unw = np.unwrap(np.arctan2(T_all.imag, T_all.real))
        hl, hr = evaluate_continuous_width_spec(
            stroke.continuous_width, u_all, th_unw, kappa_all * s_max, width_scale=stroke.width_scale
        )
        dhl_ds = np.gradient(hl, s_all, edge_order=2 if len(s_all) >= 3 else 1)
        dhr_ds = np.gradient(hr, s_all, edge_order=2 if len(s_all) >= 3 else 1)
    elif stroke.width_profile:
        u_wp = np.array([wp.u for wp in stroke.width_profile], dtype=np.float64)
        wl_wp = np.array([wp.wl for wp in stroke.width_profile], dtype=np.float64)
        wr_wp = np.array([wp.wr for wp in stroke.width_profile], dtype=np.float64)
        order = np.argsort(u_wp)
        hl_raw, dhl_ds = _eval_smooth_width_and_deriv(
            u_wp[order], wl_wp[order] * stroke.width_scale, u_all, 1.0 / s_max, closed=stroke.closed
        )
        hr_raw, dhr_ds = _eval_smooth_width_and_deriv(
            u_wp[order], wr_wp[order] * stroke.width_scale, u_all, 1.0 / s_max, closed=stroke.closed
        )
        hl = np.maximum(0.18, hl_raw)
        hr = np.maximum(0.18, hr_raw)
    else:
        knots_for_s = list(stroke.knots) + ([stroke.knots[0]] if stroke.closed else [])
        p_knots = np.array([k.pressure for k in knots_for_s], dtype=np.float64)
        p_eval = np.clip(_eval_c2_scalar(knot_s, p_knots, s_all, closed=stroke.closed), 0.0, 2.5)
        hl, hr = eval_pen_half_widths(pen, T_all, p_eval, width_scale=stroke.width_scale)
        if any(k.wl is not None for k in stroke.knots):
            wl_k = np.array([k.wl if k.wl is not None else 1.0 for k in knots_for_s], dtype=np.float64)
            if pen.kind == "variable_width":
                hl = np.maximum(0.18, _eval_c2_scalar(knot_s, wl_k, s_all, closed=stroke.closed) * stroke.width_scale)
            else:
                hl = np.maximum(0.18, hl * np.clip(_eval_c2_scalar(knot_s, wl_k, s_all, closed=stroke.closed), 0.05, 5.0))
        if any(k.wr is not None for k in stroke.knots):
            wr_k = np.array([k.wr if k.wr is not None else 1.0 for k in knots_for_s], dtype=np.float64)
            if pen.kind == "variable_width":
                hr = np.maximum(0.18, _eval_c2_scalar(knot_s, wr_k, s_all, closed=stroke.closed) * stroke.width_scale)
            else:
                hr = np.maximum(0.18, hr * np.clip(_eval_c2_scalar(knot_s, wr_k, s_all, closed=stroke.closed), 0.05, 5.0))
        dhl_ds = np.gradient(hl, s_all, edge_order=2 if len(s_all) >= 3 else 1)
        dhr_ds = np.gradient(hr, s_all, edge_order=2 if len(s_all) >= 3 else 1)

    if not stroke.closed:
        hl, dhl_ds = _apply_taper_envelope_and_deriv(u_all, hl, dhl_ds, s_max, stroke.start_terminal, stroke.end_terminal)
        hr, dhr_ds = _apply_taper_envelope_and_deriv(u_all, hr, dhr_ds, s_max, stroke.start_terminal, stroke.end_terminal)

    hl_safe, dhl_safe_ds = _smooth_curvature_cap_and_deriv(hl, dhl_ds, kappa_all, s_all, alpha=0.88, r0=0.55)
    hr_safe, dhr_safe_ds = _smooth_curvature_cap_and_deriv(hr, dhr_ds, -kappa_all, s_all, alpha=0.88, r0=0.55)
    return spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, dhl_safe_ds, dhr_safe_ds


def sample_stroke_spine_and_widths(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    samples_per_seg: int = 21,
) -> tuple[list[CubicSeg], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast spine, tangent, curvature, arc-length, and asymmetric half-width sampling without contour fitting.

    Returns ``(spine_segs, spine_pts, unit_tangents, kappa, arc_s, half_widths_l, half_widths_r)``.
    """
    spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, _, _ = _sample_spine_widths_and_derivs(
        stroke, pen, samples_per_seg=samples_per_seg
    )
    return spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe


def _compute_offset_curvature(pts: np.ndarray, tans: np.ndarray) -> np.ndarray:
    """Compute signed curvature along a densely sampled offset curve from exact analytic tangents."""
    ds = np.abs(np.diff(pts))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    th = np.unwrap(np.arctan2(tans.imag, tans.real))
    if len(s) < 3 or float(s[-1]) < 1e-6:
        return np.zeros(len(pts), dtype=np.float64)
    # Guard any near-zero step for gradient stability
    s_mon = s + np.linspace(0.0, 1e-6, len(s))
    return np.gradient(th, s_mon, edge_order=2)


def expand_stroke(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    fit_tol: float = 0.14,
    samples_per_seg: int = 29,
) -> ExpandedStroke:
    """Expand a StrokeSpec into smooth cubic contour(s) using exact analytic offset derivatives.

    For first-class intrinsic strokes (``stroke.intrinsic_spine is not None``), exports both
    offset edges using curvature-aware adaptive cubic fitting with verified bounds on position,
    tangent, and curvature.
    """
    spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, dhl_ds, dhr_ds = _sample_spine_widths_and_derivs(
        stroke, pen, samples_per_seg=samples_per_seg
    )
    if len(c_all) == 0:
        empty = np.empty(0, dtype=np.complex128)
        empty_f = np.empty(0, dtype=np.float64)
        return ExpandedStroke(
            stroke.id, stroke.group, stroke.rule_id, spine_segs, [], empty, empty_f, empty_f, empty_f,
            stroke.closed, stroke.polarity,
        )
    tot_len = float(s_all[-1])

    N_L = 1j * T_all
    pts_l = c_all + N_L * hl_safe
    pts_r = c_all - N_L * hr_safe

    # Exact analytic offset tangents from differential geometry:
    #   d(gamma_L)/ds = (1 - kappa * h_L) * T + (dh_L/ds) * N_L
    #   d(gamma_R)/ds = (1 + kappa * h_R) * T - (dh_R/ds) * N_L
    dL_ds = (1.0 - kappa_all * hl_safe) * T_all + np.clip(dhl_ds, -3.0, 3.0) * N_L
    dR_ds = (1.0 + kappa_all * hr_safe) * T_all - np.clip(dhr_ds, -3.0, 3.0) * N_L
    mL = np.abs(dL_ds)
    mR = np.abs(dR_ds)
    tans_l = np.where(mL > 1e-7, dL_ds / np.maximum(mL, 1e-7), T_all)
    tans_r = np.where(mR > 1e-7, dR_ds / np.maximum(mR, 1e-7), T_all)

    if stroke.intrinsic_spine is not None:
        # Curvature-aware adaptive cubic export with verified bounds on position, tangent, and curvature!
        kl_off = _compute_offset_curvature(pts_l, tans_l)
        kr_off = _compute_offset_curvature(pts_r, tans_r)
        pos_tol = min(0.06, fit_tol)
        left_cubics = _fit_curve_curvature_aware(
            pts_l, tans_l, kl_off, pos_tol=pos_tol, tan_tol_deg=1.0, curv_rel_tol=0.14, max_depth=9
        )
        right_cubics = _fit_curve_curvature_aware(
            pts_r, tans_r, kr_off, pos_tol=pos_tol, tan_tol_deg=1.0, curv_rel_tol=0.14, max_depth=9
        )
    else:
        # Split offset fitting into smooth runs separated by genuine C0 corners (where spine tangent jumps)
        dot_adj = T_all[:-1].real * T_all[1:].real + T_all[:-1].imag * T_all[1:].imag
        corner_splits = [int(idx) + 1 for idx in np.where(dot_adj < 0.92)[0]]

        def _fit_smooth_runs(pts: np.ndarray, tans: np.ndarray) -> list[CubicSeg]:
            run_edges = [0] + corner_splits + [len(pts) - 1]
            out_segs: list[CubicSeg] = []
            for r0, r1 in zip(run_edges[:-1], run_edges[1:]):
                if r1 <= r0:
                    continue
                if r1 == r0 + 1:
                    p0, p3 = complex(pts[r0]), complex(pts[r1])
                    out_segs.append(CubicSeg(p0, p0 + (p3 - p0) / 3.0, p3 - (p3 - p0) / 3.0, p3, is_line=True))
                    continue
                t_run = tans[r0 : r1 + 1].copy()
                if r0 in corner_splits and len(t_run) >= 2:
                    d_out = pts[r0 + 1] - pts[r0]
                    if abs(d_out) > 1e-7:
                        t_run[0] = d_out / abs(d_out)
                if r1 in corner_splits and len(t_run) >= 2:
                    d_in = pts[r1] - pts[r1 - 1]
                    if abs(d_in) > 1e-7:
                        t_run[-1] = d_in / abs(d_in)
                sub_len = float(s_all[r1] - s_all[r0])
                n_ck = max(4 if (stroke.closed and not corner_splits) else 1, int(round(sub_len / 110.0)))
                edges = np.linspace(0, len(t_run) - 1, n_ck + 1, dtype=int)
                p_run = pts[r0 : r1 + 1]
                for ck in range(n_ck):
                    i0, i1 = int(edges[ck]), int(edges[ck + 1])
                    if i1 <= i0 + 1:
                        continue
                    out_segs.extend(_fit_offset_adaptive(p_run[i0 : i1 + 1], t_run[i0 : i1 + 1], tol=fit_tol, max_depth=6))
            return out_segs

        left_cubics = _fit_smooth_runs(pts_l, tans_l)
        right_cubics = _fit_smooth_runs(pts_r, tans_r)

    if stroke.closed:
        right_rev = [CubicSeg(s.p3, s.p2, s.p1, s.p0, is_line=s.is_line) for s in reversed(right_cubics)]
        if left_cubics:
            left_cubics[-1] = CubicSeg(left_cubics[-1].p0, left_cubics[-1].p1, left_cubics[-1].p2, left_cubics[0].p0, left_cubics[-1].is_line)
        if right_rev:
            right_rev[-1] = CubicSeg(right_rev[-1].p0, right_rev[-1].p1, right_rev[-1].p2, right_rev[0].p0, right_rev[-1].is_line)
        contours = [left_cubics, right_rev]
    else:
        end_cap = build_terminal_cap(
            complex(pts_l[-1]), complex(tans_l[-1]), complex(pts_r[-1]), complex(tans_r[-1]), stroke.end_terminal
        )
        right_rev = [CubicSeg(s.p3, s.p2, s.p1, s.p0, is_line=s.is_line) for s in reversed(right_cubics)]
        start_cap = build_terminal_cap(
            complex(pts_r[0]), -complex(tans_r[0]), complex(pts_l[0]), -complex(tans_l[0]), stroke.start_terminal
        )
        contours = [left_cubics + end_cap + right_rev + start_cap]

    return ExpandedStroke(
        stroke_id=stroke.id,
        group=stroke.group,
        rule_id=stroke.rule_id,
        spine_segs=spine_segs,
        contours=contours,
        spine_pts=c_all,
        half_widths_l=hl_safe,
        half_widths_r=hr_safe,
        arc_s=s_all,
        closed=stroke.closed,
        polarity=stroke.polarity,
    )


def verify_stroke_export_bounds(stroke: StrokeSpec, pen: PenSpec) -> dict[str, dict[str, float]]:
    """Verify position, tangent, and curvature export error bounds of ``expand_stroke`` on spine & both edges."""
    spine_segs, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, dhl_ds, dhr_ds = _sample_spine_widths_and_derivs(
        stroke, pen, samples_per_seg=29
    )
    if len(c_all) < 2 or not spine_segs:
        zero = {"n_cubics": 0, "pos_max_px": 0.0, "pos_p95_px": 0.0, "tan_max_deg": 0.0, "tan_p95_deg": 0.0, "kappa_p95_err": 0.0}
        return {"spine": dict(zero), "left_edge": dict(zero), "right_edge": dict(zero)}

    N_L = 1j * T_all
    pts_l = c_all + N_L * hl_safe
    pts_r = c_all - N_L * hr_safe
    dL_ds = (1.0 - kappa_all * hl_safe) * T_all + np.clip(dhl_ds, -3.0, 3.0) * N_L
    dR_ds = (1.0 + kappa_all * hr_safe) * T_all - np.clip(dhr_ds, -3.0, 3.0) * N_L
    tans_l = np.where(np.abs(dL_ds) > 1e-7, dL_ds / np.maximum(np.abs(dL_ds), 1e-7), T_all)
    tans_r = np.where(np.abs(dR_ds) > 1e-7, dR_ds / np.maximum(np.abs(dR_ds), 1e-7), T_all)
    kl = _compute_offset_curvature(pts_l, tans_l)
    kr = _compute_offset_curvature(pts_r, tans_r)

    if stroke.intrinsic_spine is not None:
        left_segs = _fit_curve_curvature_aware(pts_l, tans_l, kl, pos_tol=0.06, tan_tol_deg=1.0, curv_rel_tol=0.14, max_depth=9)
        right_segs = _fit_curve_curvature_aware(pts_r, tans_r, kr, pos_tol=0.06, tan_tol_deg=1.0, curv_rel_tol=0.14, max_depth=9)
    else:
        left_segs = _fit_offset_adaptive(pts_l, tans_l, tol=0.22, max_depth=6)
        right_segs = _fit_offset_adaptive(pts_r, tans_r, tol=0.22, max_depth=6)

    def _measure(segs: list[CubicSeg], pts: np.ndarray, tans: np.ndarray, kappas: np.ndarray) -> dict[str, float]:
        if not segs:
            return {"n_cubics": 0, "pos_max_px": 0.0, "pos_p95_px": 0.0, "tan_max_deg": 0.0, "tan_p95_deg": 0.0, "kappa_p95_err": 0.0}
        ts_e = np.linspace(0.0, 1.0, 16)
        pc_list, tc_list, kc_list = [], [], []
        for idx_s, sg in enumerate(segs):
            pp = sg.points_vec(ts_e)
            dd = sg.deriv_vec(ts_e)
            tt = dd / np.maximum(np.abs(dd), 1e-9)
            kk = sg.curvature_vec(ts_e)
            if idx_s > 0:
                pp, tt, kk = pp[1:], tt[1:], kk[1:]
            pc_list.append(pp); tc_list.append(tt); kc_list.append(kk)
        pc = np.concatenate(pc_list)
        tc = np.concatenate(tc_list)
        kc = np.concatenate(kc_list)
        sc = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(pc)))])
        uc = sc / max(float(sc[-1]), 1e-9)
        sr = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(pts)))])
        ur = sr / max(float(sr[-1]), 1e-9)

        px = np.interp(ur, uc, pc.real); py = np.interp(ur, uc, pc.imag)
        tx = np.interp(ur, uc, tc.real); ty = np.interp(ur, uc, tc.imag)
        tm = np.maximum(np.hypot(tx, ty), 1e-9)
        tx /= tm; ty /= tm
        kq = np.interp(ur, uc, kc)
        pe = np.hypot(px - pts.real, py - pts.imag)
        te = np.degrees(np.arccos(np.clip(tx * tans.real + ty * tans.imag, -1.0, 1.0)))
        ke = np.abs(kq - kappas)
        return {
            "n_cubics": len(segs),
            "pos_max_px": round(float(pe.max()), 4),
            "pos_p95_px": round(float(np.percentile(pe, 95)), 4),
            "tan_max_deg": round(float(te.max()), 3),
            "tan_p95_deg": round(float(np.percentile(te, 95)), 3),
            "kappa_p95_err": round(float(np.percentile(ke, 95)), 5),
        }

    return {
        "spine": _measure(spine_segs, c_all, T_all, kappa_all),
        "left_edge": _measure(left_segs, pts_l, tans_l, kl),
        "right_edge": _measure(right_segs, pts_r, tans_r, kr),
    }


def cubics_to_svg_d(contours: Sequence[Sequence[CubicSeg]], closed: bool = True) -> str:
    """Serialize one or more CubicSeg lists to an SVG path ``d`` attribute."""
    parts: list[str] = []
    for segs in contours:
        if not segs:
            continue
        p0 = segs[0].p0
        parts.append(f"M{p0.real:.3f} {p0.imag:.3f}")
        for s in segs:
            if s.is_line:
                parts.append(f"L{s.p3.real:.3f} {s.p3.imag:.3f}")
            else:
                parts.append(
                    f"C{s.p1.real:.3f} {s.p1.imag:.3f} {s.p2.real:.3f} {s.p2.imag:.3f} {s.p3.real:.3f} {s.p3.imag:.3f}"
                )
        if closed:
            parts.append("Z")
    return " ".join(parts)
