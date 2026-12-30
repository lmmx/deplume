"""Core curve and nib geometry for deplume.

Provides:
- Exact John Hobby (1986) G2 smooth cubic Bézier spline solvers for BOTH open
  chains and closed cyclic loops (solving the cyclic tridiagonal mock-curvature
  system directly).
- Pointed flexible steel nib and elliptical broad-nib calligraphic width models.
- Arc-length sampling, curvature calculation, and rotated ellipse fitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .schema import KnotSpec, PenSpec


@dataclass(frozen=True)
class CubicSeg:
    p0: complex
    p1: complex
    p2: complex
    p3: complex
    is_line: bool = False

    def point(self, t: float) -> complex:
        u = 1.0 - t
        return (u**3) * self.p0 + 3.0 * (u**2) * t * self.p1 + 3.0 * u * (t**2) * self.p2 + (t**3) * self.p3

    def points_vec(self, t: np.ndarray) -> np.ndarray:
        u = 1.0 - t
        return (u**3) * self.p0 + 3.0 * (u**2) * t * self.p1 + 3.0 * u * (t**2) * self.p2 + (t**3) * self.p3

    def deriv(self, t: float) -> complex:
        u = 1.0 - t
        return (
            3.0 * (u**2) * (self.p1 - self.p0)
            + 6.0 * u * t * (self.p2 - self.p1)
            + 3.0 * (t**2) * (self.p3 - self.p2)
        )

    def deriv_vec(self, t: np.ndarray) -> np.ndarray:
        u = 1.0 - t
        return (
            3.0 * (u**2) * (self.p1 - self.p0)
            + 6.0 * u * t * (self.p2 - self.p1)
            + 3.0 * (t**2) * (self.p3 - self.p2)
        )

    def deriv2_vec(self, t: np.ndarray) -> np.ndarray:
        u = 1.0 - t
        return 6.0 * u * (self.p2 - 2.0 * self.p1 + self.p0) + 6.0 * t * (self.p3 - 2.0 * self.p2 + self.p1)

    def unit_tangent(self, t: float) -> complex:
        d = self.deriv(t)
        m = abs(d)
        if m > 1e-9:
            return d / m
        chord = self.p3 - self.p0
        cm = abs(chord)
        return chord / cm if cm > 1e-9 else 1.0 + 0j

    def curvature_vec(self, t: np.ndarray) -> np.ndarray:
        d1 = self.deriv_vec(t)
        d2 = self.deriv2_vec(t)
        sp = np.abs(d1)
        cross = d1.real * d2.imag - d1.imag * d2.real
        return np.where(sp > 1e-7, cross / np.maximum(sp**3, 1e-21), 0.0)

    def length(self, n: int = 32) -> float:
        if self.is_line:
            return abs(self.p3 - self.p0)
        ts = np.linspace(0.0, 1.0, n + 1)
        pts = self.points_vec(ts)
        return float(np.abs(np.diff(pts)).sum())


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def hobby_velocity(theta: float, phi: float) -> float:
    """John Hobby (1986) velocity function (MetaPost).

    Embeds the 1/3 factor directly and matches circular arcs to <0.001 px.
    """
    st, ct = math.sin(theta), math.cos(theta)
    sp, cp = math.sin(phi), math.cos(phi)
    num = 2.0 + math.sqrt(2.0) * (st - sp / 16.0) * (sp - st / 16.0) * (ct - cp)
    den = 3.0 * (1.0 + 0.5 * (math.sqrt(5.0) - 1.0) * ct + 0.5 * (3.0 - math.sqrt(5.0)) * cp)
    v = num / max(den, 1e-6)
    return min(max(v, 0.12), 4.0)


def _solve_hobby_open_chain(
    zs: Sequence[complex],
    tensions_out: Sequence[float],
    tensions_in: Sequence[float],
    start_angle: float | None = None,
    end_angle: float | None = None,
    curl_start: float = 1.0,
    curl_end: float = 1.0,
) -> list[CubicSeg]:
    """Solve Hobby's strictly diagonally dominant tridiagonal G2 system on an open chain."""
    n = len(zs)
    if n < 2:
        return []
    if n == 2:
        p0, p1 = zs[0], zs[1]
        chord = p1 - p0
        d = abs(chord)
        if d < 1e-9:
            return []
        ang_c = math.atan2(chord.imag, chord.real)
        if start_angle is None and end_angle is None:
            return [CubicSeg(p0, p0 + chord / 3.0, p1 - chord / 3.0, p1, is_line=True)]
        th = wrap_pi((start_angle if start_angle is not None else ang_c) - ang_c)
        ph = wrap_pi(ang_c - (end_angle if end_angle is not None else ang_c))
        if start_angle is None:
            th = -ph
        if end_angle is None:
            ph = -th
        r0 = hobby_velocity(th, ph) / max(tensions_out[0], 0.25)
        r1 = hobby_velocity(ph, th) / max(tensions_in[1], 0.25)
        h1 = p0 + (d * r0) * complex(math.cos(ang_c + th), math.sin(ang_c + th))
        h2 = p1 - (d * r1) * complex(math.cos(ang_c - ph), math.sin(ang_c - ph))
        return [CubicSeg(p0, h1, h2, p1, is_line=False)]

    m = n - 1
    chords = [zs[i + 1] - zs[i] for i in range(m)]
    ds = [max(abs(c), 1e-6) for c in chords]
    chord_angs = [math.atan2(c.imag, c.real) for c in chords]
    psi = [0.0] * n
    for i in range(1, n - 1):
        psi[i] = wrap_pi(chord_angs[i] - chord_angs[i - 1])

    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)

    if start_angle is not None:
        A[0, 0] = 1.0
        rhs[0] = wrap_pi(start_angle - chord_angs[0])
    else:
        a0 = max(tensions_out[0], 0.25)
        b1 = max(tensions_in[1], 0.25)
        chi = curl_start
        c0 = 2.0 * a0 * a0 + chi * b1 * b1
        c1 = a0 * a0 + 2.0 * chi * b1 * b1
        A[0, 0] = c0
        A[0, 1] = c1
        rhs[0] = -c1 * psi[1]

    for i in range(1, n - 1):
        b_coef = (max(tensions_in[i], 0.25) ** 2) / ds[i - 1]
        a_coef = (max(tensions_out[i], 0.25) ** 2) / ds[i]
        A[i, i - 1] = b_coef
        A[i, i] = 2.0 * (b_coef + a_coef)
        A[i, i + 1] = a_coef
        rhs[i] = -2.0 * b_coef * psi[i] - a_coef * psi[i + 1]

    if end_angle is not None:
        A[n - 1, n - 1] = 1.0
        rhs[n - 1] = wrap_pi(end_angle - chord_angs[m - 1])
    else:
        an = max(tensions_out[n - 2], 0.25)
        bn = max(tensions_in[n - 1], 0.25)
        chi = curl_end
        A[n - 1, n - 2] = bn * bn + 2.0 * chi * an * an
        A[n - 1, n - 1] = 2.0 * bn * bn + chi * an * an
        rhs[n - 1] = 0.0

    thetas = np.linalg.solve(A, rhs)

    segs: list[CubicSeg] = []
    for i in range(m):
        th = float(thetas[i])
        ph = float(-psi[i + 1] - thetas[i + 1]) if i + 1 < n - 1 else float(-thetas[n - 1])
        r0 = hobby_velocity(th, ph) / max(tensions_out[i], 0.25)
        r1 = hobby_velocity(ph, th) / max(tensions_in[i + 1], 0.25)
        d = ds[i]
        ang_c = chord_angs[i]
        h1 = zs[i] + (d * r0) * complex(math.cos(ang_c + th), math.sin(ang_c + th))
        h2 = zs[i + 1] - (d * r1) * complex(math.cos(ang_c - ph), math.sin(ang_c - ph))
        segs.append(CubicSeg(zs[i], h1, h2, zs[i + 1], is_line=False))
    return segs


def _solve_hobby_closed_cycle(
    zs: Sequence[complex],
    tensions_out: Sequence[float],
    tensions_in: Sequence[float],
) -> list[CubicSeg]:
    """Solve Hobby's cyclic tridiagonal G2 mock-curvature system on a closed loop."""
    n = len(zs)
    if n < 2:
        return []
    chords = [zs[(i + 1) % n] - zs[i] for i in range(n)]
    ds = [max(abs(c), 1e-6) for c in chords]
    chord_angs = [math.atan2(c.imag, c.real) for c in chords]
    psi = [wrap_pi(chord_angs[i] - chord_angs[(i - 1) % n]) for i in range(n)]

    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        im = (i - 1) % n
        ip = (i + 1) % n
        b_coef = (max(tensions_in[i], 0.25) ** 2) / ds[im]
        a_coef = (max(tensions_out[i], 0.25) ** 2) / ds[i]
        A[i, im] += b_coef
        A[i, i] += 2.0 * (b_coef + a_coef)
        A[i, ip] += a_coef
        rhs[i] = -2.0 * b_coef * psi[i] - a_coef * psi[ip]

    thetas = np.linalg.solve(A, rhs)
    segs: list[CubicSeg] = []
    for i in range(n):
        ip = (i + 1) % n
        th = float(thetas[i])
        ph = float(-psi[ip] - thetas[ip])
        r0 = hobby_velocity(th, ph) / max(tensions_out[i], 0.25)
        r1 = hobby_velocity(ph, th) / max(tensions_in[ip], 0.25)
        d = ds[i]
        ang_c = chord_angs[i]
        h1 = zs[i] + (d * r0) * complex(math.cos(ang_c + th), math.sin(ang_c + th))
        h2 = zs[ip] - (d * r1) * complex(math.cos(ang_c - ph), math.sin(ang_c - ph))
        segs.append(CubicSeg(zs[i], h1, h2, zs[ip], is_line=False))
    return segs


def solve_hobby_spline(knots: Sequence[KnotSpec], closed: bool = False) -> list[CubicSeg]:
    """Fit a piecewise Hobby G2 smooth cubic Bézier spine through ``knots``."""
    n = len(knots)
    if n < 2:
        return []

    if closed:
        has_break = any(
            k.point_type in ("corner", "line") or k.in_angle_deg is not None or k.out_angle_deg is not None
            for k in knots
        )
        if not has_break:
            zs = [complex(k.x, k.y) for k in knots]
            t_out = [k.tension_out for k in knots]
            t_in = [k.tension_in for k in knots]
            return _solve_hobby_closed_cycle(zs, t_out, t_in)
        # Rotate to start on a break knot and solve as closed open-chain
        b_idx = next(
            i
            for i, k in enumerate(knots)
            if k.point_type in ("corner", "line") or k.in_angle_deg is not None or k.out_angle_deg is not None
        )
        rot = list(knots[b_idx:]) + list(knots[:b_idx]) + [knots[b_idx]]
        return solve_hobby_spline(rot, closed=False)

    segs: list[CubicSeg] = []
    i = 0
    while i < n - 1:
        if knots[i].point_type == "line":
            p0 = complex(knots[i].x, knots[i].y)
            p1 = complex(knots[i + 1].x, knots[i + 1].y)
            segs.append(CubicSeg(p0, p0 + (p1 - p0) / 3.0, p1 - (p1 - p0) / 3.0, p1, is_line=True))
            i += 1
            continue

        j = i + 1
        while j < n - 1:
            kj = knots[j]
            if kj.point_type in ("corner", "line") or kj.in_angle_deg is not None or kj.out_angle_deg is not None:
                break
            j += 1

        chain = knots[i : j + 1]
        zs = [complex(k.x, k.y) for k in chain]
        t_out = [k.tension_out for k in chain]
        t_in = [k.tension_in for k in chain]

        s_ang: float | None = None
        if chain[0].out_angle_deg is not None:
            s_ang = math.radians(chain[0].out_angle_deg)
        elif i > 0 and knots[i - 1].point_type == "line" and chain[0].point_type == "smooth":
            prev_vec = complex(chain[0].x - knots[i - 1].x, chain[0].y - knots[i - 1].y)
            if abs(prev_vec) > 1e-6:
                s_ang = math.atan2(prev_vec.imag, prev_vec.real)

        e_ang: float | None = None
        if chain[-1].in_angle_deg is not None:
            e_ang = math.radians(chain[-1].in_angle_deg)
        elif j < n - 1 and chain[-1].point_type == "line":
            next_vec = complex(knots[j + 1].x - chain[-1].x, knots[j + 1].y - chain[-1].y)
            if abs(next_vec) > 1e-6:
                e_ang = math.atan2(next_vec.imag, next_vec.real)

        segs.extend(_solve_hobby_open_chain(zs, t_out, t_in, start_angle=s_ang, end_angle=e_ang))
        i = j

    return segs


def eval_pen_half_widths(
    pen: PenSpec,
    tangents: np.ndarray,
    pressures: np.ndarray,
    width_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate left and right half-widths ``(hl, hr)`` in px along sampled tangents."""
    n = len(tangents)
    if pen.kind == "variable_width":
        half = np.maximum(0.25, 0.5 * pressures * width_scale)
        return half.copy(), half.copy()

    if pen.kind == "broad_nib":
        th = math.radians(pen.nib_angle_deg)
        cx, cy = math.cos(th), math.sin(th)
        k = math.hypot(cx, pen.contrast * cy)
        a = (pen.vertical_width * 0.5) / max(k, 1e-9)
        b = a * pen.contrast
        tx, ty = tangents.real, tangents.imag
        base = np.hypot(a * (tx * cy - ty * cx), b * (cx * tx + cy * ty))
        # Allow pressure to gently modulate around 1.0 when non-default
        scale = np.clip(pressures, 0.1, 3.0) * width_scale
        half = np.maximum(0.25, base * scale)
        return half, half.copy()

    # Pointed flexible steel nib (Spencerian / Copperplate off-hand flourishing):
    # Downstroke alignment with nib tine axis opens the tines smoothly under pressure.
    th = math.radians(pen.nib_angle_deg)
    # Tine axis unit vector (along which maximum swell occurs)
    nx, ny = math.cos(th), math.sin(th)
    align = np.abs(tangents.real * nx + tangents.imag * ny)
    # Smooth directional envelope: blend between pure pressure and angle-modulated swell
    dir_factor = (1.0 - pen.directional_strength) + pen.directional_strength * (align**1.35)
    p = np.clip(pressures, 0.0, 2.5)
    full_w = pen.hairline_width + (pen.max_width - pen.hairline_width) * p * dir_factor
    full_w = np.maximum(0.4, full_w * width_scale)
    asym = float(np.clip(pen.asymmetry, -0.45, 0.45))
    hl = full_w * (0.5 + asym)
    hr = full_w * (0.5 - asym)
    return hl, hr


def sample_spine_uniform(
    segs: Sequence[CubicSeg],
    n_samples: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a cubic spine uniformly by arc length.

    Returns ``(points_complex, unit_tangents_complex, s_arc)``.
    """
    if not segs:
        empty = np.empty(0, dtype=np.complex128)
        return empty, empty, np.empty(0, dtype=np.float64)

    pts_list = []
    tans_list = []
    for i, seg in enumerate(segs):
        ts = np.linspace(0.0, 1.0, 33)
        p = seg.points_vec(ts)
        d = seg.deriv_vec(ts)
        sp = np.maximum(np.abs(d), 1e-9)
        t_u = d / sp
        if abs(d[0]) < 1e-7:
            t_u[0] = seg.unit_tangent(0.0)
        if abs(d[-1]) < 1e-7:
            t_u[-1] = seg.unit_tangent(1.0)
        if i > 0:
            p, t_u = p[1:], t_u[1:]
        pts_list.append(p)
        tans_list.append(t_u)

    pts = np.concatenate(pts_list)
    tans = np.concatenate(tans_list)
    ds = np.abs(np.diff(pts))
    s_raw = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s_raw[-1])
    if tot < 1e-8:
        return pts[:1], tans[:1], np.array([0.0])

    s_grid = np.linspace(0.0, tot, max(2, n_samples))
    x = np.interp(s_grid, s_raw, pts.real)
    y = np.interp(s_grid, s_raw, pts.imag)
    tx = np.interp(s_grid, s_raw, tans.real)
    ty = np.interp(s_grid, s_raw, tans.imag)
    tm = np.maximum(np.hypot(tx, ty), 1e-9)
    return x + 1j * y, (tx + 1j * ty) / tm, s_grid


def fit_ellipse_pca(pts_xy: np.ndarray) -> dict[str, float]:
    """Fit a rotated ellipse ``(cx, cy, rx, ry, angle_deg, residual_norm)`` to a 2D loop."""
    if len(pts_xy) < 5:
        c = pts_xy.mean(axis=0) if len(pts_xy) else np.zeros(2)
        return {"cx": float(c[0]), "cy": float(c[1]), "rx": 1.0, "ry": 1.0, "angle_deg": 0.0, "residual": 1.0}

    # Area-weighted / arc-length-weighted centroid & covariance for uniform perimeter weighting
    diffs = np.diff(np.vstack([pts_xy, pts_xy[:1]]), axis=0)
    seg_w = np.hypot(diffs[:, 0], diffs[:, 1])
    w = 0.5 * (seg_w + np.roll(seg_w, 1))
    w_sum = float(w.sum())
    if w_sum < 1e-9:
        w = np.ones(len(pts_xy))
        w_sum = float(len(pts_xy))
    w = w / w_sum

    cx = float(np.sum(w * pts_xy[:, 0]))
    cy = float(np.sum(w * pts_xy[:, 1]))
    rel = pts_xy - np.array([cx, cy])
    cov = (rel.T * w) @ rel
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Largest eigenvalue = major axis
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 1e-6)
    eigvecs = eigvecs[:, idx]

    # Project onto principal axes and solve exact least squares: c0 * u^2 + c1 * v^2 = 1
    u = rel @ eigvecs[:, 0]
    v = rel @ eigvecs[:, 1]
    A_ls = np.column_stack([u * u, v * v])
    coefs, _, _, _ = np.linalg.lstsq(A_ls, np.ones(len(u)), rcond=None)
    if coefs[0] > 1e-9 and coefs[1] > 1e-9:
        rx = 1.0 / math.sqrt(float(coefs[0]))
        ry = 1.0 / math.sqrt(float(coefs[1]))
    else:
        rx = float(np.max(np.abs(u)))
        ry = float(np.max(np.abs(v)))
    if ry > rx:
        rx, ry = ry, rx
        eigvecs = eigvecs[:, ::-1]
        u, v = v, u
    angle_deg = math.degrees(math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0])))
    r_norm = np.hypot(u / max(rx, 1e-6), v / max(ry, 1e-6))
    residual = float(np.sqrt(np.mean((r_norm - 1.0) ** 2)))
    return {
        "cx": cx,
        "cy": cy,
        "rx": float(rx),
        "ry": float(ry),
        "angle_deg": float(angle_deg),
        "residual": residual,
    }
