"""Adaptive signed-curvature-vs-arclength trajectory representation, ordered fitting,
turning-event segmentation, and separate width-profile fitting.

Models a continuous freehand pen stroke directly via Cesaro / Whewell integration of an
adaptively parameterised cubic B-spline dimensionless signed curvature function:

    kappa_tilde(u) = L * kappa(u * L) = sum_j c_j * B_j(u),    u in [0, 1]
    theta(u)       = theta_0 + integral_0^u kappa_tilde(tau) dtau
    gamma(u)       = gamma_0 + L * integral_0^u (cos theta(tau), sin theta(tau)) dtau

Key design properties:
- Exact arclength parameterization (|gamma'(s)| == 1 everywhere).
- Smooth C^2 curvature (C^4 spine) preserving generous freehand arcs without forcing
  circles, ellipses, constant pitch, or constant scale decay.
- Exact analytic Jacobians for fast Gauss-Newton / TRF ordered-trajectory optimization.
- Adaptive knot refinement that adds geometric DOF only where local trajectory, tangent,
  or curvature residuals require it, with curvature regularization calibrated from the
  measured curve's own curvature-derivative scale.
- Turning-event & self-crossing segmentation for loop-by-loop and join-by-join evaluation.
- Separate post-hoc variable-width fitting along matched arclength u.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares, minimize
from scipy.signal import find_peaks

from .evaluate import compare_alphas
from .fit_families import build_width_profile_from_arrays, eval_asym_pressure_envelope, eval_pointed_nib_directed
from .geometry import fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .procedural import materialize_strokes
from .render import render_document_alpha
from .schema import (
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    IntrinsicSpineSpec,
    KnotSpec,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)
from .stroke import sample_stroke_spine_and_widths


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class OrderedSpine:
    """Uniformly arclength-sampled continuous ordered trajectory with measured widths."""

    u: np.ndarray  # (N,) in [0, 1]
    s: np.ndarray  # (N,) arclength in px, s[0]=0, s[-1]=length
    xy: np.ndarray  # (N, 2) spine coordinates
    theta: np.ndarray  # (N,) unwrapped heading (rad)
    kappa: np.ndarray  # (N,) signed curvature (1/px)
    kappa_norm: np.ndarray  # (N,) dimensionless signed curvature L * kappa
    wl: np.ndarray  # (N,) left half-width (px)
    wr: np.ndarray  # (N,) right half-width (px)
    length: float
    segment_breaks_u: list[float] = field(default_factory=list)
    bridge_gaps_px: list[float] = field(default_factory=list)

    @property
    def w_total(self) -> np.ndarray:
        return self.wl + self.wr

    @property
    def bbox_diag(self) -> float:
        return max(float(np.hypot(np.ptp(self.xy[:, 0]), np.ptp(self.xy[:, 1]))), 1.0)


@dataclass
class IntrinsicCurvatureCurve:
    """Adaptively parameterised cubic B-spline signed-curvature curve.

    When ``curvature_scale`` is ``None``, ``kappa_norm(u) = sum_j c_j B_j(u)`` (linear).
    When ``curvature_scale > 0`` (``k0``), ``kappa_norm(u) = k0 * sinh(sum_j c_j B_j(u))``
    (smooth odd signed-log curvature), compressing 40:1 tight-turn-to-broad-arch dynamic
    ranges into a gentle smooth wave with zero Gibbs dents and smooth zero-crossings.
    """

    x0: float
    y0: float
    theta0: float  # radians
    length: float
    interior_knots: list[float]  # strictly increasing in (0, 1)
    coeffs: list[float]  # K = len(interior_knots) + 4 curvature (or eta) coeffs
    degree: int = 3
    curvature_scale: float | None = None

    @property
    def full_knots(self) -> np.ndarray:
        d = int(self.degree)
        inner = np.asarray(sorted(float(t) for t in self.interior_knots if 1e-6 < float(t) < 1.0 - 1e-6), dtype=np.float64)
        return np.concatenate([np.zeros(d + 1), inner, np.ones(d + 1)])

    @property
    def n_coeffs(self) -> int:
        return len(self.coeffs)

    @property
    def n_geometric_dof(self) -> int:
        """Total geometric DOF: curvature coeffs + interior knot locations (start pose & length measured)."""
        return len(self.coeffs) + len(self.interior_knots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x0": round(float(self.x0), 4),
            "y0": round(float(self.y0), 4),
            "theta0_rad": round(float(self.theta0), 6),
            "theta0_deg": round(math.degrees(float(self.theta0)), 4),
            "length": round(float(self.length), 4),
            "degree": int(self.degree),
            "curvature_scale": round(float(self.curvature_scale), 4) if self.curvature_scale is not None else None,
            "interior_knots": [round(float(t), 6) for t in self.interior_knots],
            "coeffs": [round(float(c), 5) for c in self.coeffs],
            "n_coeffs": len(self.coeffs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntrinsicCurvatureCurve:
        cs = data.get("curvature_scale")
        return cls(
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            theta0=float(data["theta0_rad"]),
            length=float(data["length"]),
            interior_knots=[float(t) for t in data["interior_knots"]],
            coeffs=[float(c) for c in data["coeffs"]],
            degree=int(data.get("degree", 3)),
            curvature_scale=float(cs) if cs is not None else None,
        )


@dataclass
class SeparateWidthModel:
    """Separately fitted variable-width model evaluated along matched arclength u."""

    regime: str  # "cyclic_nib" | "open_envelope" | "hairline"
    w_hair: float
    theta_shade_deg: float
    nib_exponent: float
    env_coeffs: list[float]  # smooth amplitude modulation A(u) over [0, 1]
    asym_base: float
    asym_kappa_slope: float
    # Curvature-coupled pressure release (0 = disabled; >0 multiplies swell by 1/(1+(|kappa_norm|/kappa_release)^pow))
    kappa_release: float = 0.0
    kappa_release_pow: float = 2.0
    # Swell-weighted outward/inward asymmetry bias (positive expands +N_L outer crescent edge while keeping -N_L inner edge crisp)
    asym_swell_bias: float = 0.0
    # Open envelope extras (used when regime == "open_envelope")
    u_peak: float = 0.36
    sig_l: float = 0.22
    sig_r: float = 0.28
    env_power: float = 1.6
    dir_blend: float = 0.45

    @property
    def n_params(self) -> int:
        if self.regime == "hairline":
            return 2
        if self.regime == "cyclic_nib":
            return 5 + len(self.env_coeffs) + 3
        return 9 + len(self.env_coeffs) + 3

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_params"] = self.n_params
        return d


def intrinsic_curve_to_spine_spec(
    curve: IntrinsicCurvatureCurve,
    *,
    sample_density_per_turn: int = 180,
) -> IntrinsicSpineSpec:
    """Convert an ``IntrinsicCurvatureCurve`` directly into a first-class ``IntrinsicSpineSpec``."""
    return IntrinsicSpineSpec(
        kind="bspline_kappa",
        x0=round(float(curve.x0), 4),
        y0=round(float(curve.y0), 4),
        theta0_rad=round(float(curve.theta0), 6),
        length=round(float(curve.length), 4),
        degree=int(curve.degree),
        curvature_scale=round(float(curve.curvature_scale), 4) if curve.curvature_scale is not None else None,
        interior_knots=[round(float(t), 6) for t in curve.interior_knots],
        coeffs=[round(float(c), 5) for c in curve.coeffs],
        sample_density_per_turn=int(sample_density_per_turn),
    )


def separate_width_model_to_spec(model: SeparateWidthModel) -> ContinuousWidthSpec:
    """Convert a ``SeparateWidthModel`` directly into a first-class ``ContinuousWidthSpec``."""
    return ContinuousWidthSpec(
        regime=model.regime,  # type: ignore[arg-type]
        w_hair=round(float(model.w_hair), 4),
        theta_shade_deg=round(float(model.theta_shade_deg), 3),
        nib_exponent=round(float(model.nib_exponent), 4),
        env_coeffs=[round(float(v), 4) for v in model.env_coeffs],
        asym_base=round(float(model.asym_base), 5),
        asym_kappa_slope=round(float(model.asym_kappa_slope), 6),
        asym_swell_bias=round(float(model.asym_swell_bias), 5),
        kappa_release=round(float(model.kappa_release), 3),
        kappa_release_pow=round(float(model.kappa_release_pow), 3),
        u_peak=round(float(model.u_peak), 4),
        sig_l=round(float(model.sig_l), 4),
        sig_r=round(float(model.sig_r), 4),
        env_power=round(float(model.env_power), 4),
        dir_blend=round(float(model.dir_blend), 4),
    )


# ---------------------------------------------------------------------------
# B-spline basis & exact Cesaro integration with analytic Jacobians
# ---------------------------------------------------------------------------


def _build_bspline_matrices(
    u: np.ndarray,
    interior_knots: Sequence[float],
    degree: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact B-spline value, antiderivative, 1st-deriv, and 2nd-deriv matrices on grid ``u``.

    Returns ``(knots, B, I, D1, D2)`` where each matrix has shape ``(len(u), K)``.
    """
    inner = np.asarray(sorted(float(t) for t in interior_knots if 1e-6 < float(t) < 1.0 - 1e-6), dtype=np.float64)
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    K = len(knots) - degree - 1
    N = len(u)

    B = np.zeros((N, K), dtype=np.float64)
    I = np.zeros((N, K), dtype=np.float64)
    D1 = np.zeros((N, K), dtype=np.float64)
    D2 = np.zeros((N, K), dtype=np.float64)

    for j in range(K):
        c = np.zeros(K, dtype=np.float64)
        c[j] = 1.0
        sp = BSpline(knots, c, degree, extrapolate=True)
        B[:, j] = sp(u)
        sp_int = sp.antiderivative(1)
        I[:, j] = sp_int(u) - float(sp_int(0.0))
        if degree >= 1:
            D1[:, j] = sp.derivative(1)(u)
        if degree >= 2:
            D2[:, j] = sp.derivative(2)(u)

    return knots, B, I, D1, D2


def _cumtrapz_uniform(vals: np.ndarray, du: float) -> np.ndarray:
    """Cumulative trapezoidal integral along axis 0 for uniform step ``du``."""
    out = np.zeros_like(vals, dtype=np.float64)
    if len(vals) > 1:
        out[1:] = np.cumsum(0.5 * (vals[:-1] + vals[1:]), axis=0) * du
    return out


def integrate_intrinsic_curve(
    curve: IntrinsicCurvatureCurve,
    n_samples: int = 400,
) -> dict[str, np.ndarray]:
    """Integrate ``IntrinsicCurvatureCurve`` along uniform arclength ``u in [0, 1]``."""
    u = np.linspace(0.0, 1.0, max(16, int(n_samples)))
    du = float(u[1] - u[0])
    _, B, I, D1, D2 = _build_bspline_matrices(u, curve.interior_knots, degree=curve.degree)
    c = np.asarray(curve.coeffs, dtype=np.float64)
    if curve.curvature_scale is not None and float(curve.curvature_scale) > 0.0:
        k0 = float(curve.curvature_scale)
        eta = np.clip(B @ c, -6.5, 6.5)
        deta = D1 @ c
        d2eta = D2 @ c
        sh = np.sinh(eta)
        ch = np.cosh(eta)
        kappa_norm = k0 * sh
        dkappa_norm = k0 * ch * deta
        d2kappa_norm = k0 * (sh * (deta**2) + ch * d2eta)
        theta = float(curve.theta0) + _cumtrapz_uniform(kappa_norm, du)
    else:
        kappa_norm = B @ c
        dkappa_norm = D1 @ c
        d2kappa_norm = D2 @ c
        theta = float(curve.theta0) + I @ c
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    L = float(curve.length)
    x = float(curve.x0) + L * _cumtrapz_uniform(cos_t, du)
    y = float(curve.y0) + L * _cumtrapz_uniform(sin_t, du)
    return {
        "u": u,
        "s": u * L,
        "xy": np.column_stack([x, y]),
        "theta": theta,
        "kappa_norm": kappa_norm,
        "kappa": kappa_norm / max(L, 1e-6),
        "dkappa_norm": dkappa_norm,
        "d2kappa_norm": d2kappa_norm,
    }


# ---------------------------------------------------------------------------
# Spine extraction & verified multi-segment chain stitching
# ---------------------------------------------------------------------------


def extract_ordered_spine_from_stroke(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    n_samples: int = 400,
    smooth_sigma_px: float = 3.0,
) -> OrderedSpine:
    """Extract a uniformly arclength-sampled ordered spine from a single ``StrokeSpec``."""
    _, pts, tans, kappas, arc, hl, hr = sample_stroke_spine_and_widths(stroke, pen, samples_per_seg=35)
    xy_raw = np.column_stack([pts.real, pts.imag])
    return _resample_polyline_to_ordered_spine(
        xy_raw,
        hl,
        hr,
        n_samples=n_samples,
        smooth_sigma_px=smooth_sigma_px,
    )


def _resample_polyline_to_ordered_spine(
    xy_raw: np.ndarray,
    wl_raw: np.ndarray,
    wr_raw: np.ndarray,
    *,
    n_samples: int = 400,
    smooth_sigma_px: float = 3.0,
    segment_breaks_u: list[float] | None = None,
    bridge_gaps_px: list[float] | None = None,
) -> OrderedSpine:
    """Resample an ordered polyline + widths uniformly in arclength and compute smooth kinematics."""
    xy = np.asarray(xy_raw, dtype=np.float64)
    wl = np.asarray(wl_raw, dtype=np.float64)
    wr = np.asarray(wr_raw, dtype=np.float64)
    # Remove duplicate consecutive points
    diffs = np.diff(xy, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate([[True], seg_len > 1e-6])
    xy = xy[keep]
    wl = wl[keep]
    wr = wr[keep]

    seg_len = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s_raw = np.concatenate([[0.0], np.cumsum(seg_len)])
    L = float(s_raw[-1])
    u = np.linspace(0.0, 1.0, max(32, int(n_samples)))
    s = u * L

    x = np.interp(s, s_raw, xy[:, 0])
    y = np.interp(s, s_raw, xy[:, 1])
    wl_u = np.interp(s, s_raw, wl)
    wr_u = np.interp(s, s_raw, wr)
    xy_u = np.column_stack([x, y])

    ds = max(L / max(len(u) - 1, 1), 1e-6)
    # Compute smooth tangent and signed curvature at pixel-denoised scale (preserving endpoints)
    sig_samples = max(0.8, float(smooth_sigma_px) / ds)
    xs = gaussian_filter1d(x, sigma=sig_samples, mode="nearest")
    ys = gaussian_filter1d(y, sigma=sig_samples, mode="nearest")
    dx = np.gradient(xs, ds)
    dy = np.gradient(ys, ds)
    ddx = np.gradient(dx, ds)
    ddy = np.gradient(dy, ds)
    speed = np.maximum(np.hypot(dx, dy), 1e-9)
    theta = np.unwrap(np.arctan2(dy, dx))
    kappa = (dx * ddy - dy * ddx) / (speed**3)

    return OrderedSpine(
        u=u,
        s=s,
        xy=xy_u,
        theta=theta,
        kappa=kappa,
        kappa_norm=kappa * L,
        wl=wl_u,
        wr=wr_u,
        length=L,
        segment_breaks_u=list(segment_breaks_u or []),
        bridge_gaps_px=list(bridge_gaps_px or []),
    )


def _trim_endpoint_recovery_hook(
    xy: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    *,
    max_trim_px: float = 8.0,
    kappa_spike_thresh: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trim tiny (< max_trim_px) extreme-curvature endpoint hooks caused by crossing splits."""
    if len(xy) < 12:
        return xy, wl, wr
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    if L < 25.0:
        return xy, wl, wr
    dx = np.gradient(xy[:, 0], s, edge_order=1)
    dy = np.gradient(xy[:, 1], s, edge_order=1)
    ddx = np.gradient(dx, s, edge_order=1)
    ddy = np.gradient(dy, s, edge_order=1)
    spd = np.maximum(np.hypot(dx, dy), 1e-9)
    kap = np.abs((dx * ddy - dy * ddx) / (spd**3))

    i0 = 0
    for idx in range(min(len(xy) // 5, int(np.searchsorted(s, max_trim_px)) + 1)):
        if kap[idx] > kappa_spike_thresh:
            i0 = idx + 1
    i1 = len(xy)
    for idx in range(len(xy) - 1, max(len(xy) - len(xy) // 5, int(np.searchsorted(s, L - max_trim_px)) - 1), -1):
        if kap[idx] > kappa_spike_thresh:
            i1 = idx
    if i1 - i0 < 6:
        return xy, wl, wr
    return xy[i0:i1], wl[i0:i1], wr[i0:i1]


def assemble_continuous_spine_from_doc(
    doc: DeplumeDocument,
    *,
    max_bridge_gap_px: float = 12.0,
    n_samples: int = 500,
    smooth_sigma_px: float = 2.5,
    trim_hooks: bool = True,
) -> tuple[OrderedSpine, list[tuple[str, bool]]]:
    """Assemble a single verified continuous ordered spine from an endpoint-chained document.

    Automatically discovers the unique Hamiltonian endpoint chain (orienting each segment
    consistently) when all consecutive joins have gap <= ``max_bridge_gap_px``.
    Returns ``(ordered_spine, chain_order)`` where ``chain_order`` is ``[(stroke_id, reversed), ...]``.
    Raises ``ValueError`` if segments cannot be linked into a single clean continuous chain.
    """
    pens = doc.pen_map()
    strokes = materialize_strokes(doc)
    if not strokes:
        raise ValueError("Document contains no strokes.")

    if len(strokes) == 1:
        st = strokes[0]
        pen = pens.get(st.pen_id, pens["default"])
        return extract_ordered_spine_from_stroke(
            st, pen, n_samples=n_samples, smooth_sigma_px=smooth_sigma_px
        ), [(st.id, False)]

    # Sample each segment densely
    segs: list[dict[str, Any]] = []
    for st in strokes:
        pen = pens.get(st.pen_id, pens["default"])
        _, pts, _, _, _, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=25)
        xy = np.column_stack([pts.real, pts.imag])
        if trim_hooks:
            xy, hl, hr = _trim_endpoint_recovery_hook(xy, hl, hr)
        segs.append({"id": st.id, "xy": xy, "wl": hl, "wr": hr})

    # Build endpoint adjacency graph to find the exact continuous chain
    n = len(segs)
    # For each segment endpoint (i, end_idx in {0, 1}), find closest endpoint on any j != i
    adj: dict[int, list[tuple[float, int, int, int]]] = {i: [] for i in range(n)}
    for i in range(n):
        for ei, pi in ((0, segs[i]["xy"][0]), (1, segs[i]["xy"][-1])):
            best_d = 1e9
            best_match = None
            for j in range(n):
                if i == j:
                    continue
                for ej, pj in ((0, segs[j]["xy"][0]), (1, segs[j]["xy"][-1])):
                    d = float(np.linalg.norm(pi - pj))
                    if d < best_d:
                        best_d = d
                        best_match = (d, j, ei, ej)
            if best_match is not None and best_match[0] <= max_bridge_gap_px:
                adj[i].append(best_match)

    # Start from a degree-1 terminal segment (preferring leftmost/lower-left for deterministic order)
    terminals = [i for i in range(n) if len(adj[i]) == 1]
    if len(terminals) != 2:
        raise ValueError(
            f"Segments do not form a single unbroken chain (found {len(terminals)} terminals with gap <= {max_bridge_gap_px}px)."
        )
    # Deterministic start terminal: smaller x + 0.1*y (or earlier in document order)
    start_idx = min(terminals, key=lambda idx: (float(segs[idx]["xy"][0, 0]), idx))
    # Orient start segment so its connected end is at the back (end_idx == 1)
    conn_end = adj[start_idx][0][2]
    start_rev = conn_end == 0

    chain: list[tuple[int, bool]] = [(start_idx, start_rev)]
    visited = {start_idx}
    bridge_gaps: list[float] = []

    while len(visited) < n:
        curr_i, curr_rev = chain[-1]
        curr_end_pt = segs[curr_i]["xy"][0] if curr_rev else segs[curr_i]["xy"][-1]
        best = None
        for j in range(n):
            if j in visited:
                continue
            d0 = float(np.linalg.norm(curr_end_pt - segs[j]["xy"][0]))
            d1 = float(np.linalg.norm(curr_end_pt - segs[j]["xy"][-1]))
            if d0 <= d1 and (best is None or d0 < best[0]):
                best = (d0, j, False)
            elif d1 < d0 and (best is None or d1 < best[0]):
                best = (d1, j, True)
        if best is None or best[0] > max_bridge_gap_px:
            raise ValueError(
                f"Chain broke after {len(visited)}/{n} segments (nearest gap={best[0] if best else 999:.1f}px)."
            )
        bridge_gaps.append(best[0])
        chain.append((best[1], best[2]))
        visited.add(best[1])

    # Concatenate with smooth cubic Hermite bridges across the small crossing gaps
    xy_parts: list[np.ndarray] = []
    wl_parts: list[np.ndarray] = []
    wr_parts: list[np.ndarray] = []
    break_arclens: list[float] = []
    cum_len = 0.0

    for k, (idx, rev) in enumerate(chain):
        xy = segs[idx]["xy"][::-1].copy() if rev else segs[idx]["xy"].copy()
        if rev:
            # Reversing stroke swaps left and right half-widths!
            wl = segs[idx]["wr"][::-1].copy()
            wr = segs[idx]["wl"][::-1].copy()
        else:
            wl = segs[idx]["wl"].copy()
            wr = segs[idx]["wr"].copy()

        if k > 0:
            p0 = xy_parts[-1][-1]
            p1 = xy[0]
            gap = float(np.linalg.norm(p1 - p0))
            if gap > 0.25:
                # Smooth Hermite bridge matching incoming and outgoing tangents
                t0 = xy_parts[-1][-1] - xy_parts[-1][max(0, len(xy_parts[-1]) - 4)]
                t1 = xy[min(3, len(xy) - 1)] - xy[0]
                n0 = float(np.linalg.norm(t0))
                n1 = float(np.linalg.norm(t1))
                v0 = (t0 / max(n0, 1e-9)) * gap
                v1 = (t1 / max(n1, 1e-9)) * gap
                n_b = max(3, int(round(gap / 1.0)) + 1)
                tau = np.linspace(0.0, 1.0, n_b)[1:-1]
                h00 = 2 * tau**3 - 3 * tau**2 + 1
                h10 = tau**3 - 2 * tau**2 + tau
                h01 = -2 * tau**3 + 3 * tau**2
                h11 = tau**3 - tau**2
                bridge_xy = (
                    h00[:, None] * p0
                    + h10[:, None] * v0
                    + h01[:, None] * p1
                    + h11[:, None] * v1
                )
                bridge_wl = (1.0 - tau) * wl_parts[-1][-1] + tau * wl[0]
                bridge_wr = (1.0 - tau) * wr_parts[-1][-1] + tau * wr[0]
                xy_parts.append(bridge_xy)
                wl_parts.append(bridge_wl)
                wr_parts.append(bridge_wr)
                cum_len += gap
            break_arclens.append(cum_len)

        seg_d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        cum_len += float(seg_d.sum())
        xy_parts.append(xy)
        wl_parts.append(wl)
        wr_parts.append(wr)

    xy_all = np.vstack(xy_parts)
    wl_all = np.concatenate(wl_parts)
    wr_all = np.concatenate(wr_parts)
    breaks_u = [b / max(cum_len, 1e-6) for b in break_arclens]

    spine = _resample_polyline_to_ordered_spine(
        xy_all,
        wl_all,
        wr_all,
        n_samples=n_samples,
        smooth_sigma_px=smooth_sigma_px,
        segment_breaks_u=breaks_u,
        bridge_gaps_px=bridge_gaps,
    )
    chain_order = [(segs[idx]["id"], rev) for idx, rev in chain]
    return spine, chain_order


# ---------------------------------------------------------------------------
# Event detection: self-crossings, inflections, turning peaks, loop segments
# ---------------------------------------------------------------------------


def detect_self_crossings(
    xy: np.ndarray,
    u: np.ndarray,
    *,
    min_u_sep: float = 0.025,
) -> list[dict[str, float]]:
    """Find exact ordered self-intersections ``(u_a < u_b, x, y, angle_deg)`` along a polyline."""
    pts = np.asarray(xy, dtype=np.float64)
    n = len(pts) - 1
    if n < 4:
        return []
    du = float(u[1] - u[0]) if len(u) > 1 else 1.0 / max(n, 1)
    min_idx_sep = max(3, int(round(min_u_sep / max(du, 1e-6))))

    p = pts[:-1]
    r = pts[1:] - p
    # Bounding boxes for fast pre-filtering
    xmin = np.minimum(p[:, 0], pts[1:, 0])
    xmax = np.maximum(p[:, 0], pts[1:, 0])
    ymin = np.minimum(p[:, 1], pts[1:, 1])
    ymax = np.maximum(p[:, 1], pts[1:, 1])

    raw: list[dict[str, float]] = []
    for i in range(n - min_idx_sep):
        j_start = i + min_idx_sep
        cand = np.where(
            (xmax[i] >= xmin[j_start:])
            & (xmax[j_start:] >= xmin[i])
            & (ymax[i] >= ymin[j_start:])
            & (ymax[j_start:] >= ymin[i])
        )[0]
        if len(cand) == 0:
            continue
        ri = r[i]
        pi = p[i]
        for off in cand:
            j = j_start + int(off)
            rj = r[j]
            denom = ri[0] * rj[1] - ri[1] * rj[0]
            if abs(denom) < 1e-10:
                continue
            qp = p[j] - pi
            t = (qp[0] * rj[1] - qp[1] * rj[0]) / denom
            s_par = (qp[0] * ri[1] - qp[1] * ri[0]) / denom
            if 0.0 <= t <= 1.0 and 0.0 <= s_par <= 1.0:
                pt = pi + t * ri
                ua = float(u[i] + t * (u[i + 1] - u[i]))
                ub = float(u[j] + s_par * (u[j + 1] - u[j]))
                if ub - ua < min_u_sep:
                    continue
                nri = float(np.linalg.norm(ri))
                nrj = float(np.linalg.norm(rj))
                cos_ang = abs(float(np.dot(ri, rj)) / max(nri * nrj, 1e-12))
                ang = math.degrees(math.acos(min(1.0, max(0.0, cos_ang))))
                raw.append({"u_a": ua, "u_b": ub, "x": float(pt[0]), "y": float(pt[1]), "angle_deg": ang})

    # Deduplicate crossings that land within 2*du of each other
    raw.sort(key=lambda c: (c["u_a"], c["u_b"]))
    merged: list[dict[str, float]] = []
    for c in raw:
        if merged and abs(c["u_a"] - merged[-1]["u_a"]) < 0.015 and abs(c["u_b"] - merged[-1]["u_b"]) < 0.015:
            continue
        merged.append(c)
    return merged


def detect_inflections(
    u: np.ndarray,
    kappa_norm: np.ndarray,
    *,
    min_amp_frac: float = 0.06,
    min_u_sep: float = 0.02,
) -> list[float]:
    """Detect significant signed-curvature zero crossings (inflections) along ``u``."""
    k = np.asarray(kappa_norm, dtype=np.float64)
    scale = max(float(np.percentile(np.abs(k), 90)), 1.0)
    thresh = min_amp_frac * scale
    # Smooth lightly to suppress micro-oscillation near zero
    ks = gaussian_filter1d(k, sigma=max(1.0, len(k) / 160.0), mode="nearest")
    out: list[float] = []
    for i in range(len(ks) - 1):
        if ks[i] == 0.0 or (ks[i] * ks[i + 1] < 0.0):
            # Check meaningful excursion on both sides within window
            w = max(3, len(ks) // 50)
            left_ext = float(np.max(np.abs(ks[max(0, i - w) : i + 1])))
            right_ext = float(np.max(np.abs(ks[i + 1 : min(len(ks), i + 1 + w)])))
            if left_ext >= thresh and right_ext >= thresh:
                frac = abs(ks[i]) / max(abs(ks[i]) + abs(ks[i + 1]), 1e-12)
                uz = float(u[i] + frac * (u[i + 1] - u[i]))
                if not out or (uz - out[-1]) >= min_u_sep:
                    out.append(uz)
    return out


def detect_turning_extrema(
    u: np.ndarray,
    kappa_norm: np.ndarray,
    *,
    prominence_frac: float = 0.12,
    min_u_sep: float = 0.02,
) -> list[dict[str, float]]:
    """Detect significant signed-curvature peaks and troughs (turning events) along ``u``."""
    k = np.asarray(kappa_norm, dtype=np.float64)
    ks = gaussian_filter1d(k, sigma=max(1.0, len(k) / 180.0), mode="nearest")
    scale = max(float(np.percentile(np.abs(ks), 95)), 1.0)
    prom = prominence_frac * scale
    min_dist = max(2, int(round(min_u_sep * len(u))))
    pos_idx, _ = find_peaks(ks, prominence=prom, distance=min_dist)
    neg_idx, _ = find_peaks(-ks, prominence=prom, distance=min_dist)
    events = [{"u": float(u[i]), "kappa_norm": float(ks[i]), "sign": +1} for i in pos_idx]
    events += [{"u": float(u[i]), "kappa_norm": float(ks[i]), "sign": -1} for i in neg_idx]
    events.sort(key=lambda e: e["u"])
    return events


def segment_loops_by_crossings_and_turns(
    xy: np.ndarray,
    u: np.ndarray,
    theta: np.ndarray,
    kappa_norm: np.ndarray,
    length: float,
    *,
    max_loop_span_u: float = 0.30,
) -> dict[str, Any]:
    """Segment a continuous loop train into individual loops and inter-loop joins.

    Each genuine loop is identified by a local self-crossing ``(u_a, u_b)`` with loop span
    ``u_b - u_a <= max_loop_span_u`` and turning integral ``|theta(u_b) - theta(u_a)| >= 150 deg``.
    Returns individual loop geometries (center, major/minor axes, elongation, orientation,
    area, turning angle, peak curvature, crossing point & angle) plus inter-loop joins
    (bridge arclength, spacing pitch, carrier angle, minimum curvature).
    """
    crossings = detect_self_crossings(xy, u, min_u_sep=0.015)
    # Filter crossings that form individual tight loops (not distant coil-wide crossings)
    loop_crossings: list[dict[str, float]] = []
    for c in crossings:
        span = c["u_b"] - c["u_a"]
        if span <= 0.015 or span > max_loop_span_u:
            continue
        ia = int(np.searchsorted(u, c["u_a"]))
        ib = min(len(u) - 1, int(np.searchsorted(u, c["u_b"])))
        dtheta = abs(float(theta[ib] - theta[ia]))
        if math.degrees(dtheta) < 140.0:
            continue
        # Avoid nested duplicates overlapping heavily with an already accepted loop
        if any(abs(c["u_a"] - prev["u_a"]) < 0.03 and abs(c["u_b"] - prev["u_b"]) < 0.03 for prev in loop_crossings):
            continue
        loop_crossings.append(c)

    loop_crossings.sort(key=lambda c: 0.5 * (c["u_a"] + c["u_b"]))

    loops: list[dict[str, Any]] = []
    for k, c in enumerate(loop_crossings):
        ia = max(0, int(np.searchsorted(u, c["u_a"])))
        ib = min(len(u) - 1, int(np.searchsorted(u, c["u_b"])))
        pts_k = xy[ia : ib + 1]
        if len(pts_k) < 5:
            continue
        ell = fit_ellipse_pca(pts_k)
        cx, cy = ell["cx"], ell["cy"]
        a_axis, b_axis = ell["rx"], ell["ry"]
        orient_deg = ell["angle_deg"]
        # Signed shoelace area of closed loop
        x_l, y_l = pts_k[:, 0], pts_k[:, 1]
        area = 0.5 * abs(float(np.dot(x_l, np.roll(y_l, -1)) - np.dot(y_l, np.roll(x_l, -1))))
        dtheta_deg = math.degrees(float(theta[ib] - theta[ia]))
        k_slice = kappa_norm[ia : ib + 1]
        # Find local turning peaks inside the loop
        loops.append(
            {
                "index": k,
                "u_a": float(c["u_a"]),
                "u_b": float(c["u_b"]),
                "u_mid": 0.5 * (float(c["u_a"]) + float(c["u_b"])),
                "arc_len_px": float((c["u_b"] - c["u_a"]) * length),
                "center_x": float(cx),
                "center_y": float(cy),
                "major_radius": float(a_axis),
                "minor_radius": float(b_axis),
                "elongation": float(a_axis / max(b_axis, 1e-4)),
                "orientation_deg": float(orient_deg),
                "area_px2": float(area),
                "turn_deg": float(dtheta_deg),
                "kappa_peak_abs": float(np.max(np.abs(k_slice))),
                "crossing_x": float(c["x"]),
                "crossing_y": float(c["y"]),
                "crossing_angle_deg": float(c["angle_deg"]),
            }
        )

    joins: list[dict[str, Any]] = []
    for k in range(len(loops) - 1):
        lp0, lp1 = loops[k], loops[k + 1]
        # Bridge connects loop k's exit (u_b of k, or u_mid) to loop k+1's entry (u_a of k+1)
        u_j0 = min(lp0["u_b"], lp1["u_a"])
        u_j1 = max(lp0["u_b"], lp1["u_a"])
        i0 = max(0, int(np.searchsorted(u, u_j0)))
        i1 = min(len(u) - 1, int(np.searchsorted(u, u_j1)))
        dx_c = lp1["center_x"] - lp0["center_x"]
        dy_c = lp1["center_y"] - lp0["center_y"]
        pitch = float(math.hypot(dx_c, dy_c))
        carrier_ang = math.degrees(math.atan2(dy_c, dx_c))
        k_bridge = kappa_norm[i0 : i1 + 1] if i1 > i0 else np.array([kappa_norm[i0]])
        joins.append(
            {
                "from_loop": k,
                "to_loop": k + 1,
                "u_start": float(lp0["u_b"]),
                "u_end": float(lp1["u_a"]),
                "overlap_u": float(lp0["u_b"] - lp1["u_a"]),
                "bridge_arc_px": float(abs(lp1["u_a"] - lp0["u_b"]) * length),
                "pitch_px": pitch,
                "pitch_over_major": float(pitch / max(0.5 * (lp0["major_radius"] + lp1["major_radius"]), 1e-4)),
                "carrier_angle_deg": float(carrier_ang),
                "bridge_kappa_mean": float(np.mean(k_bridge)),
                "bridge_kappa_min_abs": float(np.min(np.abs(k_bridge))),
            }
        )

    return {
        "n_loops": len(loops),
        "n_total_crossings": len(crossings),
        "loops": loops,
        "joins": joins,
    }


# ---------------------------------------------------------------------------
# Ordered trajectory evaluation (NOT Chamfer alone!)
# ---------------------------------------------------------------------------


def evaluate_ordered_trajectory_fit(
    ref: OrderedSpine,
    fit_eval: dict[str, np.ndarray],
    *,
    w_fit_l: np.ndarray | None = None,
    w_fit_r: np.ndarray | None = None,
    target_doc: DeplumeDocument | None = None,
    cand_doc: DeplumeDocument | None = None,
    n_dof: int = 0,
) -> dict[str, Any]:
    """Evaluate ordered-arclength correspondence, turning events, crossings, and widths."""
    u_ref = ref.u
    u_fit = fit_eval["u"]
    if len(u_fit) != len(u_ref) or np.max(np.abs(u_fit - u_ref)) > 1e-9:
        fx = np.interp(u_ref, u_fit, fit_eval["xy"][:, 0])
        fy = np.interp(u_ref, u_fit, fit_eval["xy"][:, 1])
        fit_xy = np.column_stack([fx, fy])
        fit_th = np.interp(u_ref, u_fit, fit_eval["theta"])
        fit_kn = np.interp(u_ref, u_fit, fit_eval["kappa_norm"])
        fit_L = float(fit_eval["s"][-1])
    else:
        fit_xy = fit_eval["xy"]
        fit_th = fit_eval["theta"]
        fit_kn = fit_eval["kappa_norm"]
        fit_L = float(fit_eval["s"][-1])

    pos_err = np.linalg.norm(fit_xy - ref.xy, axis=1)
    start_err = float(pos_err[0])
    end_err = float(pos_err[-1])
    # Directed (signed, unwrapped) tangent error
    th_diff_deg = np.degrees(np.abs(fit_th - ref.theta))
    ref_turn_deg = math.degrees(float(ref.theta[-1] - ref.theta[0]))
    fit_turn_deg = math.degrees(float(fit_th[-1] - fit_th[0]))

    kn_err = np.abs(fit_kn - ref.kappa_norm)
    kn_var = float(np.var(ref.kappa_norm))
    kn_r2 = float(1.0 - np.mean((fit_kn - ref.kappa_norm) ** 2) / max(kn_var, 1e-9))

    # Inflections
    inf_ref = detect_inflections(u_ref, ref.kappa_norm)
    inf_fit = detect_inflections(u_ref, fit_kn)

    # Turning extrema
    ext_ref = detect_turning_extrema(u_ref, ref.kappa_norm)
    ext_fit = detect_turning_extrema(u_ref, fit_kn)

    # Self-crossings (ordered!)
    cr_ref = detect_self_crossings(ref.xy, u_ref)
    cr_fit = detect_self_crossings(fit_xy, u_ref)
    cr_pos_errs: list[float] = []
    cr_ang_errs: list[float] = []
    cr_order_matched = 0
    if cr_ref and cr_fit:
        used: set[int] = set()
        matched_fit_indices: list[int] = []
        for c_r in cr_ref:
            best_j = None
            best_score = 1e9
            for j, c_f in enumerate(cr_fit):
                if j in used:
                    continue
                du_c = abs(c_r["u_a"] - c_f["u_a"]) + abs(c_r["u_b"] - c_f["u_b"])
                if du_c < best_score:
                    best_score = du_c
                    best_j = j
            if best_j is not None and best_score < 0.12:
                used.add(best_j)
                matched_fit_indices.append(best_j)
                c_f = cr_fit[best_j]
                cr_pos_errs.append(float(math.hypot(c_r["x"] - c_f["x"], c_r["y"] - c_f["y"])))
                cr_ang_errs.append(abs(c_r["angle_deg"] - c_f["angle_deg"]))
        # Check if matched crossings preserved strictly increasing order
        if len(matched_fit_indices) == len(cr_ref) == len(cr_fit) and matched_fit_indices == sorted(matched_fit_indices):
            cr_order_matched = 1

    out: dict[str, Any] = {
        "n_dof": int(n_dof),
        "ordered_pos_rms_px": round(float(np.sqrt(np.mean(pos_err**2))), 3),
        "ordered_pos_mean_px": round(float(np.mean(pos_err)), 3),
        "ordered_pos_p95_px": round(float(np.percentile(pos_err, 95)), 3),
        "ordered_pos_max_px": round(float(np.max(pos_err)), 3),
        "ordered_pos_rms_norm_pct": round(100.0 * float(np.sqrt(np.mean(pos_err**2))) / ref.bbox_diag, 3),
        "start_err_px": round(start_err, 3),
        "end_err_px": round(end_err, 3),
        "length_ref_px": round(float(ref.length), 2),
        "length_fit_px": round(fit_L, 2),
        "length_rel_err_pct": round(100.0 * abs(fit_L - ref.length) / max(ref.length, 1e-6), 3),
        "ordered_tangent_mae_deg": round(float(np.mean(th_diff_deg)), 3),
        "ordered_tangent_p95_deg": round(float(np.percentile(th_diff_deg, 95)), 3),
        "ordered_tangent_max_deg": round(float(np.max(th_diff_deg)), 3),
        "total_turn_ref_deg": round(ref_turn_deg, 2),
        "total_turn_fit_deg": round(fit_turn_deg, 2),
        "total_turn_err_deg": round(abs(fit_turn_deg - ref_turn_deg), 2),
        "kappa_norm_mae": round(float(np.mean(kn_err)), 3),
        "kappa_norm_r2": round(kn_r2, 4),
        "inflection_count_ref": len(inf_ref),
        "inflection_count_fit": len(inf_fit),
        "turning_extrema_ref": len(ext_ref),
        "turning_extrema_fit": len(ext_fit),
        "crossing_count_ref": len(cr_ref),
        "crossing_count_fit": len(cr_fit),
        "crossing_count_diff": abs(len(cr_fit) - len(cr_ref)),
        "crossing_order_exact": bool(cr_order_matched) if cr_ref else (len(cr_fit) == 0),
        "crossing_pos_mae_px": round(float(np.mean(cr_pos_errs)), 3) if cr_pos_errs else None,
        "crossing_angle_mae_deg": round(float(np.mean(cr_ang_errs)), 3) if cr_ang_errs else None,
    }

    if w_fit_l is not None and w_fit_r is not None:
        wf_l = np.interp(u_ref, u_fit, w_fit_l) if len(w_fit_l) != len(u_ref) else w_fit_l
        wf_r = np.interp(u_ref, u_fit, w_fit_r) if len(w_fit_r) != len(u_ref) else w_fit_r
        wf_tot = wf_l + wf_r
        wt_ref = ref.w_total
        w_var = float(np.var(wt_ref))
        out["width_mae_px"] = round(float(np.mean(np.abs(wf_tot - wt_ref))), 3)
        out["width_r2"] = round(float(1.0 - np.mean((wf_tot - wt_ref) ** 2) / max(w_var, 1e-6)), 4) if w_var > 1e-4 else 0.0
        out["left_width_mae_px"] = round(float(np.mean(np.abs(wf_l - ref.wl))), 3)
        out["right_width_mae_px"] = round(float(np.mean(np.abs(wf_r - ref.wr))), 3)
        asym_ref = (ref.wl - ref.wr) / np.maximum(wt_ref, 0.2)
        asym_fit = (wf_l - wf_r) / np.maximum(wf_tot, 0.2)
        out["asymmetry_mae"] = round(float(np.mean(np.abs(asym_fit - asym_ref))), 4)

    if target_doc is not None and cand_doc is not None:
        ra = render_document_alpha(target_doc)
        ca = render_document_alpha(cand_doc)
        rm = compare_alphas(ra, ca)
        out["soft_iou"] = round(float(rm["soft_iou"]), 4)
        out["bd_mean_px"] = round(float(rm["bd_mean_px"]), 3)

    return out


def compare_loop_trains_individually(
    ref: OrderedSpine,
    fit_eval: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare a loop train fit against reference loop-by-loop and join-by-join."""
    seg_ref = segment_loops_by_crossings_and_turns(ref.xy, ref.u, ref.theta, ref.kappa_norm, ref.length)
    fit_L = float(fit_eval["s"][-1])
    seg_fit = segment_loops_by_crossings_and_turns(
        fit_eval["xy"], fit_eval["u"], fit_eval["theta"], fit_eval["kappa_norm"], fit_L
    )

    ref_loops = seg_ref["loops"]
    fit_loops = seg_fit["loops"]
    n_ref = len(ref_loops)
    n_fit = len(fit_loops)

    per_loop: list[dict[str, Any]] = []
    # Match loops by u_mid proximity
    used_fit: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    for i, lr in enumerate(ref_loops):
        best_j = None
        best_du = 1e9
        for j, lf in enumerate(fit_loops):
            if j in used_fit:
                continue
            du = abs(lr["u_mid"] - lf["u_mid"])
            if du < best_du:
                best_du = du
                best_j = j
        if best_j is not None and best_du < 0.08:
            used_fit.add(best_j)
            matched_pairs.append((i, best_j))
            lf = fit_loops[best_j]
            # Wrap orientation diff modulo 180 deg
            ori_diff = abs((lf["orientation_deg"] - lr["orientation_deg"] + 90.0) % 180.0 - 90.0)
            per_loop.append(
                {
                    "loop_index": i,
                    "center_err_px": round(float(math.hypot(lf["center_x"] - lr["center_x"], lf["center_y"] - lr["center_y"])), 3),
                    "major_ref_px": round(lr["major_radius"], 2),
                    "major_fit_px": round(lf["major_radius"], 2),
                    "minor_ref_px": round(lr["minor_radius"], 2),
                    "minor_fit_px": round(lf["minor_radius"], 2),
                    "elong_ref": round(lr["elongation"], 3),
                    "elong_fit": round(lf["elongation"], 3),
                    "elong_err": round(abs(lf["elongation"] - lr["elongation"]), 3),
                    "orient_ref_deg": round(lr["orientation_deg"], 1),
                    "orient_fit_deg": round(lf["orientation_deg"], 1),
                    "orient_err_deg": round(float(ori_diff), 2),
                    "turn_ref_deg": round(lr["turn_deg"], 1),
                    "turn_fit_deg": round(lf["turn_deg"], 1),
                    "crossing_err_px": round(float(math.hypot(lf["crossing_x"] - lr["crossing_x"], lf["crossing_y"] - lr["crossing_y"])), 3),
                    "crossing_ang_ref_deg": round(lr["crossing_angle_deg"], 1),
                    "crossing_ang_fit_deg": round(lf["crossing_angle_deg"], 1),
                    "crossing_ang_err_deg": round(abs(lf["crossing_angle_deg"] - lr["crossing_angle_deg"]), 2),
                }
            )

    per_join: list[dict[str, Any]] = []
    u_ref = ref.u
    u_fit = fit_eval["u"]
    fit_xy_on_ref = np.column_stack(
        [np.interp(u_ref, u_fit, fit_eval["xy"][:, 0]), np.interp(u_ref, u_fit, fit_eval["xy"][:, 1])]
    )
    fit_th_on_ref = np.interp(u_ref, u_fit, fit_eval["theta"])

    for k in range(min(len(seg_ref["joins"]), len(seg_fit["joins"]))):
        jr = seg_ref["joins"][k]
        jf = seg_fit["joins"][k]
        u0 = min(jr["u_start"], jr["u_end"])
        u1 = max(jr["u_start"], jr["u_end"])
        mask = (u_ref >= u0) & (u_ref <= u1)
        if np.any(mask):
            j_pos_rms = float(np.sqrt(np.mean(np.sum((fit_xy_on_ref[mask] - ref.xy[mask]) ** 2, axis=1))))
            j_tan_mae = float(np.mean(np.degrees(np.abs(fit_th_on_ref[mask] - ref.theta[mask]))))
        else:
            j_pos_rms, j_tan_mae = 0.0, 0.0
        per_join.append(
            {
                "join": f"{k}->{k+1}",
                "pitch_ref_px": round(jr["pitch_px"], 2),
                "pitch_fit_px": round(jf["pitch_px"], 2),
                "pitch_err_px": round(abs(jf["pitch_px"] - jr["pitch_px"]), 2),
                "carrier_ang_ref_deg": round(jr["carrier_angle_deg"], 1),
                "carrier_ang_fit_deg": round(jf["carrier_angle_deg"], 1),
                "bridge_pos_rms_px": round(j_pos_rms, 3),
                "bridge_tan_mae_deg": round(j_tan_mae, 2),
            }
        )

    summary = {
        "n_loops_ref": n_ref,
        "n_loops_fit": n_fit,
        "n_loops_matched": len(per_loop),
        "loop_count_exact": (n_ref == n_fit and len(per_loop) == n_ref),
        "mean_loop_center_err_px": round(float(np.mean([p["center_err_px"] for p in per_loop])), 3) if per_loop else None,
        "max_loop_center_err_px": round(float(np.max([p["center_err_px"] for p in per_loop])), 3) if per_loop else None,
        "mean_elong_err": round(float(np.mean([p["elong_err"] for p in per_loop])), 3) if per_loop else None,
        "mean_orient_err_deg": round(float(np.mean([p["orient_err_deg"] for p in per_loop])), 2) if per_loop else None,
        "mean_crossing_err_px": round(float(np.mean([p["crossing_err_px"] for p in per_loop])), 3) if per_loop else None,
        "mean_crossing_ang_err_deg": round(float(np.mean([p["crossing_ang_err_deg"] for p in per_loop])), 2) if per_loop else None,
        "mean_pitch_err_px": round(float(np.mean([j["pitch_err_px"] for j in per_join])), 2) if per_join else None,
        "mean_bridge_pos_rms_px": round(float(np.mean([j["bridge_pos_rms_px"] for j in per_join])), 3) if per_join else None,
    }
    return {
        "summary": summary,
        "ref_segmentation": seg_ref,
        "fit_segmentation": seg_fit,
        "per_loop": per_loop,
        "per_join": per_join,
    }


# ---------------------------------------------------------------------------
# Fast analytic-Jacobian ordered-spine fitting + adaptive knot refinement
# ---------------------------------------------------------------------------


def _solve_fixed_knots_curvature(
    ref: OrderedSpine,
    interior_knots: Sequence[float],
    *,
    init_coeffs: np.ndarray | None = None,
    degree: int = 3,
    curvature_scale: float | None = None,
    allow_pose_micro_adjust: bool = False,
    reg_lambda1: float = 0.015,
    reg_lambda2: float = 0.008,
    w_pos: float = 8.0,
    w_end: float = 12.0,
    w_theta: float = 1.8,
    w_total_turn: float = 4.0,
    w_kappa: float = 0.35,
    max_nfev: int = 120,
) -> IntrinsicCurvatureCurve:
    """Fit B-spline curvature coefficients for fixed interior knots using exact analytic Jacobians."""
    u = ref.u
    N = len(u)
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    knots, B, I, D1, D2 = _build_bspline_matrices(u, interior_knots, degree=degree)
    K = B.shape[1]
    use_sinh = curvature_scale is not None and float(curvature_scale) > 0.0
    k0 = float(curvature_scale) if use_sinh else 1.0

    # Target field in representation space (linear kappa_norm OR signed-log eta = asinh(kappa_norm / k0))
    if use_sinh:
        eta_ref = np.arcsinh(ref.kappa_norm / k0)
        d_ref = np.gradient(eta_ref, du)
        d2_ref = np.gradient(d_ref, du)
        sig_field = max(float(np.sqrt(np.mean(eta_ref**2))), 0.5)
        sig_d1 = max(float(np.sqrt(np.mean(d_ref**2))), 1.0)
        sig_d2 = max(float(np.sqrt(np.mean(d2_ref**2))), 5.0)
    else:
        eta_ref = ref.kappa_norm
        d_ref = np.gradient(ref.kappa_norm, du)
        d2_ref = np.gradient(d_ref, du)
        sig_field = max(float(np.sqrt(np.mean(ref.kappa_norm**2))), 1.0)
        sig_d1 = max(float(np.sqrt(np.mean(d_ref**2))), 5.0)
        sig_d2 = max(float(np.sqrt(np.mean(d2_ref**2))), 25.0)
    S = ref.bbox_diag

    if init_coeffs is None or len(init_coeffs) != K:
        if use_sinh:
            A_init = np.vstack([
                B * sqrt_du,
                0.04 * (D1 / sig_d1) * sqrt_du,
                0.02 * (D2 / sig_d2) * sqrt_du,
            ])
            b_init = np.concatenate([eta_ref * sqrt_du, np.zeros(N), np.zeros(N)])
            c0, *_ = np.linalg.lstsq(A_init, b_init, rcond=None)
        else:
            th_rel = ref.theta - ref.theta[0]
            A_init = np.vstack([
                2.0 * I * sqrt_du,
                0.35 * (B / sig_field) * sqrt_du,
                0.03 * (D1 / sig_d1) * sqrt_du,
                0.015 * (D2 / sig_d2) * sqrt_du,
            ])
            b_init = np.concatenate([
                2.0 * th_rel * sqrt_du,
                0.35 * (ref.kappa_norm / sig_field) * sqrt_du,
                np.zeros(N),
                np.zeros(N),
            ])
            c0, *_ = np.linalg.lstsq(A_init, b_init, rcond=None)
    else:
        c0 = np.asarray(init_coeffs, dtype=np.float64).copy()

    x0_ref = float(ref.xy[0, 0])
    y0_ref = float(ref.xy[0, 1])
    th0_ref = float(ref.theta[0])
    L_ref = float(ref.length)
    dtheta_ref = float(ref.theta[-1] - ref.theta[0])

    z0 = np.concatenate([c0, [0.0, 0.0]]) if allow_pose_micro_adjust else c0

    c_pos = (w_pos / S) * sqrt_du
    c_end = w_end / S
    c_th = w_theta * sqrt_du
    c_dt = w_total_turn
    c_kap = (w_kappa / sig_field) * sqrt_du
    c_r1 = (reg_lambda1 / sig_d1) * sqrt_du
    c_r2 = (reg_lambda2 / sig_d2) * sqrt_du

    def _unpack(z: np.ndarray) -> tuple[np.ndarray, float, float]:
        if allow_pose_micro_adjust:
            c = z[:K]
            th0 = th0_ref + float(z[K])
            L = L_ref * math.exp(float(z[K + 1]))
        else:
            c = z
            th0 = th0_ref
            L = L_ref
        return c, th0, L

    def residual(z: np.ndarray) -> np.ndarray:
        c, th0, L = _unpack(z)
        if use_sinh:
            eta_raw = B @ c
            eta = np.clip(eta_raw, -6.5, 6.5)
            kn = k0 * np.sinh(eta)
            th = th0 + _cumtrapz_uniform(kn, du)
            field_diff = eta - eta_ref
        else:
            kn = B @ c
            th = th0 + I @ c
            field_diff = kn - ref.kappa_norm
        cos_t = np.cos(th)
        sin_t = np.sin(th)
        dx_int = _cumtrapz_uniform(cos_t, du)
        dy_int = _cumtrapz_uniform(sin_t, du)
        x = x0_ref + L * dx_int
        y = y0_ref + L * dy_int

        parts = [
            c_pos * (x - ref.xy[:, 0]),
            c_pos * (y - ref.xy[:, 1]),
            np.array([c_end * (x[-1] - ref.xy[-1, 0]), c_end * (y[-1] - ref.xy[-1, 1])]),
            c_th * (th - ref.theta),
            np.array([c_dt * ((th[-1] - th[0]) - dtheta_ref)]),
            c_kap * field_diff,
            c_r1 * (D1 @ c),
            c_r2 * (D2 @ c),
        ]
        if allow_pose_micro_adjust:
            parts.append(np.array([z[K] / 0.035, z[K + 1] / 0.015]))
        return np.concatenate(parts)

    def jacobian(z: np.ndarray) -> np.ndarray:
        c, th0, L = _unpack(z)
        if use_sinh:
            eta_raw = B @ c
            active = (np.abs(eta_raw) < 6.5).astype(np.float64)
            eta = np.clip(eta_raw, -6.5, 6.5)
            kn = k0 * np.sinh(eta)
            dkn_deta = k0 * np.cosh(eta) * active
            B_eff = active[:, None] * B
            # d(theta)/dc_j = cumtrapz(dkn_deta * B[:, j], du)
            J_thc = _cumtrapz_uniform(dkn_deta[:, None] * B, du)
            th = th0 + _cumtrapz_uniform(kn, du)
        else:
            B_eff = B
            J_thc = I
            th = th0 + I @ c
        cos_t = np.cos(th)
        sin_t = np.sin(th)
        dx_int = _cumtrapz_uniform(cos_t, du)
        dy_int = _cumtrapz_uniform(sin_t, du)

        J_xc = -L * _cumtrapz_uniform(sin_t[:, None] * J_thc, du)
        J_yc = +L * _cumtrapz_uniform(cos_t[:, None] * J_thc, du)

        n_params = len(z)
        rows = [
            c_pos * J_xc,
            c_pos * J_yc,
            c_end * np.vstack([J_xc[-1:], J_yc[-1:]]),
            c_th * J_thc,
            c_dt * (J_thc[-1:] - J_thc[:1]),
            c_kap * B_eff,
            c_r1 * D1,
            c_r2 * D2,
        ]
        J_c = np.vstack(rows)
        if not allow_pose_micro_adjust:
            return J_c

        J_extra = np.zeros((J_c.shape[0] + 2, 2), dtype=np.float64)
        r0 = 0
        J_extra[r0 : r0 + N, 0] = c_pos * (-L * dy_int)
        J_extra[r0 : r0 + N, 1] = c_pos * (L * dx_int)
        r0 += N
        J_extra[r0 : r0 + N, 0] = c_pos * (L * dx_int)
        J_extra[r0 : r0 + N, 1] = c_pos * (L * dy_int)
        r0 += N
        J_extra[r0, 0] = c_end * (-L * dy_int[-1])
        J_extra[r0, 1] = c_end * (L * dx_int[-1])
        J_extra[r0 + 1, 0] = c_end * (L * dx_int[-1])
        J_extra[r0 + 1, 1] = c_end * (L * dy_int[-1])
        r0 += 2
        J_extra[r0 : r0 + N, 0] = c_th * 1.0
        J_extra[-2, 0] = 1.0 / 0.035
        J_extra[-1, 1] = 1.0 / 0.015

        J_full = np.zeros((J_c.shape[0] + 2, n_params), dtype=np.float64)
        J_full[:-2, :K] = J_c
        J_full[:, K:] = J_extra
        return J_full

    if allow_pose_micro_adjust:
        lb = np.concatenate([np.full(K, -np.inf), [-np.inf, -0.05]])
        ub = np.concatenate([np.full(K, np.inf), [np.inf, 0.05]])
        bounds_arg: tuple[Any, Any] = (lb, ub)
    else:
        bounds_arg = (-np.inf, np.inf)

    res = least_squares(
        residual,
        z0,
        jac=jacobian,
        bounds=bounds_arg,
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    c_opt, th0_opt, L_opt = _unpack(res.x)
    clean_inner = [float(t) for t in sorted(interior_knots) if 1e-6 < float(t) < 1.0 - 1e-6]
    return IntrinsicCurvatureCurve(
        x0=x0_ref,
        y0=y0_ref,
        theta0=th0_opt,
        length=L_opt,
        interior_knots=clean_inner,
        coeffs=[float(v) for v in c_opt],
        degree=degree,
        curvature_scale=float(curvature_scale) if use_sinh else None,
    )


def fit_adaptive_curvature_curve(
    ref: OrderedSpine,
    *,
    init_interior_knots: Sequence[float] | None = None,
    max_coeffs: int = 44,
    knots_per_step: int = 2,
    target_pos_rms_px: float = 1.8,
    target_pos_max_px: float = 5.0,
    target_tan_mae_deg: float = 3.0,
    target_end_err_px: float = 2.0,
    min_knot_sep: float = 0.012,
    curvature_scale: float | None = None,
    allow_pose_micro_adjust: bool = True,
    reg_lambda1: float = 0.012,
    reg_lambda2: float = 0.006,
    require_exact_crossings: bool = True,
) -> tuple[IntrinsicCurvatureCurve, list[dict[str, Any]]]:
    """Adaptively fit a smooth signed-curvature B-spline to ``ref``, adding DOF only where needed.

    When ``curvature_scale > 0`` is specified, fits in signed-log curvature space
    ``kappa_norm = k0 * sinh(eta(u))`` so elongated loops with 40:1 bend-to-arch curvature
    ratios reproduce crisp turns and glassy-smooth convex arches with zero Gibbs dents.
    """
    n_turns = abs(float(ref.theta[-1] - ref.theta[0])) / (2.0 * math.pi)
    if init_interior_knots is not None:
        inner = sorted(float(t) for t in init_interior_knots if 0.01 < float(t) < 0.99)
    else:
        n_init = max(2, min(8, int(round(2.5 * max(n_turns, 0.8)))))
        inner = [float(t) for t in np.linspace(0.0, 1.0, n_init + 2)[1:-1]]

    u = ref.u
    du = float(u[1] - u[0])
    sig_k = max(float(np.sqrt(np.mean(ref.kappa_norm**2))), 1.0)
    S = ref.bbox_diag
    use_sinh = curvature_scale is not None and float(curvature_scale) > 0.0

    history: list[dict[str, Any]] = []
    best_curve: IntrinsicCurvatureCurve | None = None
    prev_curve: IntrinsicCurvatureCurve | None = None

    while len(inner) + 4 <= max_coeffs:
        init_c = None
        if prev_curve is not None:
            prev_eval = integrate_intrinsic_curve(prev_curve, n_samples=len(u))
            _, B_new, _, _, _ = _build_bspline_matrices(u, inner, degree=3)
            target_prev = (
                np.arcsinh(prev_eval["kappa_norm"] / float(curvature_scale))
                if use_sinh
                else prev_eval["kappa_norm"]
            )
            init_c, *_ = np.linalg.lstsq(B_new, target_prev, rcond=None)

        curve = _solve_fixed_knots_curvature(
            ref,
            inner,
            init_coeffs=init_c,
            curvature_scale=curvature_scale,
            allow_pose_micro_adjust=allow_pose_micro_adjust,
            reg_lambda1=reg_lambda1,
            reg_lambda2=reg_lambda2,
        )
        ev = integrate_intrinsic_curve(curve, n_samples=len(u))
        metrics = evaluate_ordered_trajectory_fit(ref, ev, n_dof=curve.n_coeffs)
        metrics["n_interior_knots"] = len(inner)
        metrics["n_coeffs"] = curve.n_coeffs
        history.append(metrics)
        best_curve = curve
        prev_curve = curve

        crossings_ok = (not require_exact_crossings) or (metrics["crossing_count_diff"] == 0 and metrics["crossing_order_exact"])
        if (
            metrics["ordered_pos_rms_px"] <= target_pos_rms_px
            and metrics["ordered_pos_max_px"] <= target_pos_max_px
            and metrics["ordered_tangent_mae_deg"] <= target_tan_mae_deg
            and metrics["end_err_px"] <= target_end_err_px
            and crossings_ok
        ):
            break

        if len(inner) + 4 >= max_coeffs:
            break

        pos_e = np.linalg.norm(ev["xy"] - ref.xy, axis=1) / S
        th_e = np.abs(ev["theta"] - ref.theta)
        kn_e = np.abs(ev["kappa_norm"] - ref.kappa_norm) / sig_k
        local_err = pos_e**2 + 0.35 * (th_e**2) + 0.15 * (kn_e**2)

        bounds = [0.0] + list(inner) + [1.0]
        interval_scores: list[tuple[float, float]] = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2.0 * min_knot_sep:
                continue
            mask = (u >= a) & (u <= b)
            if not np.any(mask):
                continue
            w_sub = local_err[mask]
            u_sub = u[mask]
            score = float(np.sum(w_sub) * du)
            if float(np.sum(w_sub)) > 1e-12:
                u_new = float(np.sum(u_sub * w_sub) / np.sum(w_sub))
            else:
                u_new = 0.5 * (a + b)
            u_new = float(np.clip(u_new, a + min_knot_sep, b - min_knot_sep))
            interval_scores.append((score, u_new))

        if not interval_scores:
            break
        interval_scores.sort(key=lambda x: x[0], reverse=True)
        n_add = min(knots_per_step, max_coeffs - (len(inner) + 4), len(interval_scores))
        added = 0
        for _, u_cand in interval_scores:
            if all(abs(u_cand - t) >= min_knot_sep for t in inner):
                inner.append(u_cand)
                added += 1
                if added >= n_add:
                    break
        if added == 0:
            break
        inner.sort()

    assert best_curve is not None
    return best_curve, history


# ---------------------------------------------------------------------------
# Direct subpixel measurement of opposed ink contours on a raster ink image
# ---------------------------------------------------------------------------


def measure_opposed_ink_widths_along_spine(
    xy: np.ndarray,
    theta: np.ndarray,
    ink_alpha: np.ndarray,
    *,
    u: np.ndarray | None = None,
    max_half_width: float = 14.0,
    ridge_search_px: float = 2.5,
    step_px: float = 0.125,
    crossing_exclusion_px: float = 8.0,
    edge_frac: float = 0.48,
    min_ink: float = 0.20,
) -> dict[str, np.ndarray]:
    """Measure true subpixel opposed ink contours along ``+/- N_L(s)`` of any ordered spine.

    Centers each normal ray on the nearest local ink ridge within ``[-ridge_search_px, +ridge_search_px]``,
    isolates the single valley-bounded stroke cross-section lobe, and computes the PSF-invariant
    optical ink-mass equivalent width ``w_total = integral(ink(r) dr)`` and subpixel ink centroid
    ``center_shift_n = integral(r * ink(r) dr) / w_total``. Because optical ink mass is conserved
    under scanner/antialiasing blur, razor-thin hairlines (e.g. 1.0-1.2px strokes blurred to 2.2px
    FWHM at 0.48 peak darkness) are recovered at their true physical stroke thickness.

    Returns a dict with arrays of shape ``(N,)`` (or ``(N, 2)`` for ``ink_mid_xy``):
        ``wl_from_spine, wr_from_spine, w_total, w_fwhm, center_shift_n, ink_mid_xy, peak_ink, valid``.
    """
    pts = np.asarray(xy, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    ink = np.clip(np.asarray(ink_alpha, dtype=np.float64), 0.0, 1.0)
    N = len(pts)
    if u is None:
        ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        u_arr = s / max(float(s[-1]), 1e-9)
    else:
        u_arr = np.asarray(u, dtype=np.float64)

    N_L = np.column_stack([-np.sin(th), np.cos(th)])
    n_side = max(8, int(round(max_half_width / max(step_px, 0.05))))
    r_all = np.linspace(-max_half_width, max_half_width, 2 * n_side + 1)
    dr = float(r_all[1] - r_all[0])
    search_mask = np.abs(r_all) <= float(ridge_search_px)
    search_indices = np.where(search_mask)[0]

    wl_out = np.zeros(N, dtype=np.float64)
    wr_out = np.zeros(N, dtype=np.float64)
    w_tot = np.zeros(N, dtype=np.float64)
    w_fwhm = np.zeros(N, dtype=np.float64)
    shift_n = np.zeros(N, dtype=np.float64)
    peak_ink = np.zeros(N, dtype=np.float64)
    valid = np.zeros(N, dtype=bool)

    for i in range(N):
        xs = pts[i, 0] + r_all * N_L[i, 0]
        ys = pts[i, 1] + r_all * N_L[i, 1]
        vals = map_coordinates(ink, [ys, xs], order=1, mode="nearest")
        local_vals = vals[search_indices]
        best_rel = int(np.argmax(local_vals))
        idx_pk = int(search_indices[best_rel])
        pk = float(vals[idx_pk])
        peak_ink[i] = pk
        if pk < min_ink:
            continue

        # Isolate contiguous lobe around idx_pk bounded by background floor OR local valley
        bg_thr = max(0.025, 0.05 * pk)
        j_hi = len(r_all) - 1
        hit_plus = False
        min_seen = pk
        for j in range(idx_pk + 1, len(r_all)):
            vj = float(vals[j])
            if vj < bg_thr:
                j_hi = j
                hit_plus = True
                break
            if vj < min_seen:
                min_seen = vj
            elif vj > min_seen + 0.05 and min_seen < 0.65 * pk:
                # Reached valley before an adjacent stroke
                j_hi = j - 1
                hit_plus = True
                break

        j_lo = 0
        hit_minus = False
        min_seen = pk
        for j in range(idx_pk - 1, -1, -1):
            vj = float(vals[j])
            if vj < bg_thr:
                j_lo = j
                hit_minus = True
                break
            if vj < min_seen:
                min_seen = vj
            elif vj > min_seen + 0.05 and min_seen < 0.65 * pk:
                j_lo = j + 1
                hit_minus = True
                break

        if not (hit_plus and hit_minus) or j_hi <= j_lo + 1:
            continue

        # Subtract only tiny paper baseline if present without eroding PSF tails
        r_seg = r_all[j_lo : j_hi + 1]
        v_seg = vals[j_lo : j_hi + 1]
        base = min(float(v_seg[0]), float(v_seg[-1]), 0.03)
        v_clean = np.maximum(0.0, v_seg - base)
        mass = float(np.trapezoid(v_clean, r_seg)) if hasattr(np, "trapezoid") else float(np.trapz(v_clean, r_seg))
        if mass <= 0.15:
            continue
        r_cen = (
            float(np.trapezoid(r_seg * v_clean, r_seg))
            if hasattr(np, "trapezoid")
            else float(np.trapz(r_seg * v_clean, r_seg))
        ) / mass

        # Also record FWHM for diagnostic comparison
        thr_hm = max(min_ink * 0.85, float(edge_frac) * pk)
        r_p = float(r_seg[-1])
        for j in range(idx_pk + 1, j_hi + 1):
            if vals[j] < thr_hm:
                v0, v1 = float(vals[j - 1]), float(vals[j])
                r_p = float(r_all[j - 1] + np.clip((v0 - thr_hm) / max(v0 - v1, 1e-6), 0.0, 1.0) * dr)
                break
        r_m = float(r_seg[0])
        for j in range(idx_pk - 1, j_lo - 1, -1):
            if vals[j] < thr_hm:
                v0, v1 = float(vals[j + 1]), float(vals[j])
                r_m = float(r_all[j + 1] - np.clip((v0 - thr_hm) / max(v0 - v1, 1e-6), 0.0, 1.0) * dr)
                break

        w_tot[i] = mass
        w_fwhm[i] = max(0.0, r_p - r_m)
        shift_n[i] = r_cen
        # Preserve exact invariant wl + wr == mass (no artificial hairline inflation from subpixel spine offset)
        r_asym = float(np.clip(r_cen, -0.42 * mass, 0.42 * mass))
        wl_out[i] = max(0.16, 0.5 * mass + r_asym)
        wr_out[i] = max(0.16, 0.5 * mass - r_asym)
        if (
            mass < 1.5 * max_half_width
            and abs(r_all[j_hi]) < max_half_width * 0.90
            and abs(r_all[j_lo]) < max_half_width * 0.90
            and abs(r_cen) <= max(2.2, 0.75 * mass)
        ):
            valid[i] = True

    if crossing_exclusion_px > 0.0 and N >= 12:
        for cr in detect_self_crossings(pts, u_arr):
            d_cr = np.hypot(pts[:, 0] - cr["x"], pts[:, 1] - cr["y"])
            valid &= d_cr > float(crossing_exclusion_px)

    ink_mid_xy = pts + shift_n[:, None] * N_L
    return {
        "wl_from_spine": wl_out,
        "wr_from_spine": wr_out,
        "w_total": w_tot,
        "w_fwhm": w_fwhm,
        "center_shift_n": shift_n,
        "ink_mid_xy": ink_mid_xy,
        "peak_ink": peak_ink,
        "valid": valid,
    }


# ---------------------------------------------------------------------------
# Separate post-hoc width profile fitting along matched arclength u
# ---------------------------------------------------------------------------


def eval_separate_width_model(
    model: SeparateWidthModel,
    u: np.ndarray,
    theta: np.ndarray,
    kappa_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``(wl, wr)`` arrays along ``u`` for a ``SeparateWidthModel``."""
    uu = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    ec = np.asarray(model.env_coeffs, dtype=np.float64)
    if len(ec) <= 1:
        amp = np.full_like(uu, max(0.0, float(ec[0]) if len(ec) == 1 else 0.0))
    else:
        deg = min(3, len(ec) - 1)
        n_inner = max(0, len(ec) - deg - 1)
        inner = np.linspace(0.0, 1.0, n_inner + 2)[1:-1] if n_inner > 0 else np.empty(0)
        knots = np.concatenate([np.zeros(deg + 1), inner, np.ones(deg + 1)])
        amp = np.maximum(0.0, BSpline(knots, ec, deg, extrapolate=True)(uu))

    # Smooth curvature-coupled pressure release (releases pressure smoothly into tight corners!)
    k_rel = float(model.kappa_release)
    k_pow = max(1.0, float(model.kappa_release_pow))
    rel_fac = (
        1.0 / (1.0 + np.power(np.abs(np.asarray(kappa_norm, dtype=np.float64)) / k_rel, k_pow))
        if k_rel > 1e-4
        else 1.0
    )

    w_hair_val = max(0.30, float(model.w_hair))
    if model.regime == "hairline":
        swell = np.zeros_like(uu)
    elif model.regime == "cyclic_nib":
        resp = eval_pointed_nib_directed(theta, model.theta_shade_deg, model.nib_exponent) * rel_fac
        swell = amp * resp
    else:
        env = eval_asym_pressure_envelope(uu, model.u_peak, model.sig_l, model.sig_r, model.env_power)
        resp = eval_pointed_nib_directed(theta, model.theta_shade_deg, model.nib_exponent)
        blend = float(np.clip(model.dir_blend, 0.0, 1.0))
        swell = amp * env * ((1.0 - blend) + blend * resp) * rel_fac

    w_tot = np.maximum(0.30, w_hair_val + swell)
    swell_frac = swell / np.maximum(w_hair_val + swell, 1e-6)
    asym = np.clip(
        float(model.asym_base)
        + float(model.asym_kappa_slope) * np.clip(kappa_norm, -60.0, 60.0)
        + float(model.asym_swell_bias) * swell_frac,
        -0.48,
        0.48,
    )
    wl = np.maximum(0.16, w_tot * (0.5 + 0.5 * asym))
    wr = np.maximum(0.16, w_tot * (0.5 - 0.5 * asym))
    return wl, wr


def fit_width_profile_separately(
    ref: OrderedSpine,
    fit_eval: dict[str, np.ndarray],
    *,
    regime: str = "cyclic_nib",
    n_env_coeffs: int = 5,
    use_kappa_release: bool = True,
    wl_target: np.ndarray | None = None,
    wr_target: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    min_nib_exponent: float = 1.5,
    kappa_release_pow: float = 2.0,
    fit_asym_swell_bias: bool = True,
) -> tuple[SeparateWidthModel, np.ndarray, np.ndarray]:
    """Fit variable width ``(wl, wr)`` separately along the already-fitted spine ``fit_eval``.

    When ``wl_target`` and ``wr_target`` (e.g. measured directly from original opposed ink contours)
    and optional ``valid_mask`` (excluding self-crossings) are provided, optimizes both the total
    width envelope and asymmetric outer/inner swell bias against those contours directly.
    """
    u = ref.u
    th = np.interp(u, fit_eval["u"], fit_eval["theta"]) if len(fit_eval["u"]) != len(u) else fit_eval["theta"]
    kn = np.interp(u, fit_eval["u"], fit_eval["kappa_norm"]) if len(fit_eval["u"]) != len(u) else fit_eval["kappa_norm"]
    wl_ref = np.asarray(wl_target, dtype=np.float64) if wl_target is not None else ref.wl
    wr_ref = np.asarray(wr_target, dtype=np.float64) if wr_target is not None else ref.wr
    w_ref = wl_ref + wr_ref

    if valid_mask is not None and int(np.sum(valid_mask)) >= 12:
        vm = np.asarray(valid_mask, dtype=bool)
    else:
        vm = np.ones(len(u), dtype=bool)

    w_v = w_ref[vm]
    th_v = th[vm]
    kn_v = kn[vm]

    w_hair_init = float(np.percentile(w_v, 15))
    w_swell_init = max(0.2, float(np.percentile(w_v, 96) - w_hair_init))

    if regime == "hairline":
        w_med = float(np.median(w_v))
        asym_ref = (wl_ref[vm] - wr_ref[vm]) / np.maximum(w_v, 0.2)
        model = SeparateWidthModel(
            regime="hairline",
            w_hair=w_med,
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[0.0],
            asym_base=float(np.median(asym_ref)),
            asym_kappa_slope=0.0,
            kappa_release=0.0,
        )
        wl, wr = eval_separate_width_model(model, u, th, kn)
        return model, wl, wr

    K_env = max(1, int(n_env_coeffs))
    if K_env == 1:
        B_env = np.ones((len(u), 1), dtype=np.float64)
    else:
        deg = min(3, K_env - 1)
        n_inner = max(0, K_env - deg - 1)
        inner = np.linspace(0.0, 1.0, n_inner + 2)[1:-1] if n_inner > 0 else np.empty(0)
        _, B_env, _, _, _ = _build_bspline_matrices(u, inner, degree=deg)
    B_v = B_env[vm]
    k_pow = max(1.0, float(kappa_release_pow))

    k_rel_opt = 0.0
    if regime == "cyclic_nib":
        k_med = max(float(np.percentile(np.abs(kn_v), 65)), 8.0)
        k_rel_grid = [0.0, k_med * 0.65, k_med * 1.25, k_med * 2.5] if use_kappa_release else [0.0]
        gam_min = max(1.05, float(min_nib_exponent))

        best_loss = 1e18
        best_tuple = (0.0, max(1.8, gam_min), w_hair_init, 0.0, np.full(K_env, w_swell_init))
        for ang_deg in np.linspace(-180.0, 168.0, 30):
            for gamma in (max(gam_min, 1.6), max(gam_min, 2.4), 3.6):
                base_resp = eval_pointed_nib_directed(th_v, float(ang_deg), float(gamma))
                for kr in k_rel_grid:
                    rf = 1.0 / (1.0 + np.power(np.abs(kn_v) / kr, k_pow)) if kr > 1e-4 else 1.0
                    resp = base_resp * rf
                    X = np.column_stack([np.ones(len(w_v)), B_v * resp[:, None]])
                    reg = np.diag([0.0] + [1e-3] * K_env)
                    coef = np.linalg.solve(X.T @ X + reg, X.T @ w_v)
                    w_h = float(np.clip(coef[0], 0.35, max(0.8, np.percentile(w_v, 40))))
                    ec = np.maximum(0.0, coef[1:])
                    pred = w_h + (B_v @ ec) * resp
                    loss = float(np.mean((pred - w_v) ** 2))
                    if loss < best_loss:
                        best_loss = loss
                        best_tuple = (float(ang_deg), float(gamma), w_h, float(kr), ec)

        ang0, gam0, wh0, kr0, ec0 = best_tuple
        inv_kr0 = (1.0 / kr0) if kr0 > 1e-4 else 0.0

        def obj_cyc(z: np.ndarray) -> float:
            ang = float(z[0])
            gam = float(np.clip(z[1], gam_min, 6.5))
            wh = float(np.clip(z[2], 0.35, 10.0))
            inv_kr = max(0.0, float(z[3])) if use_kappa_release else 0.0
            ec = np.maximum(0.0, z[4:])
            rf = 1.0 / (1.0 + np.power(np.abs(kn_v) * inv_kr, k_pow)) if inv_kr > 1e-7 else 1.0
            resp = eval_pointed_nib_directed(th_v, ang, gam) * rf
            pred = wh + (B_v @ ec) * resp
            mse = float(np.mean((pred - w_v) ** 2))
            smooth = 0.02 * float(np.mean(np.diff(ec) ** 2)) if len(ec) > 1 else 0.0
            return mse + smooth

        z_init = np.concatenate([[ang0, gam0, wh0, inv_kr0], ec0])
        inv_kr_max = (1.0 / max(float(np.percentile(np.abs(kn_v), 12)), 2.0)) if use_kappa_release else 0.0
        bounds = [
            (-360.0, 360.0),
            (gam_min, 6.5),
            (0.35, max(1.6, float(np.percentile(w_v, 45)))),
            (0.0, inv_kr_max),
        ] + [(0.0, max(5.0, 2.5 * float(np.max(w_v))))] * K_env
        res = minimize(obj_cyc, z_init, method="L-BFGS-B", bounds=bounds)
        z_opt = res.x
        ang_opt = ((float(z_opt[0]) + 180.0) % 360.0) - 180.0
        gam_opt = float(z_opt[1])
        wh_opt = float(z_opt[2])
        inv_kr_opt = float(z_opt[3])
        k_rel_opt = (1.0 / inv_kr_opt) if inv_kr_opt > 1e-5 else 0.0
        ec_opt = [round(float(v), 4) for v in np.maximum(0.0, z_opt[4:])]
        u_peak_opt, sig_l_opt, sig_r_opt, epow_opt, dblend_opt = 0.36, 0.22, 0.28, 1.6, 1.0
    else:
        u_v = u[vm]
        idx_pk = int(np.argmax(w_v))
        up0 = float(np.clip(u_v[idx_pk], 0.12, 0.88))
        ang0 = math.degrees(float(th_v[idx_pk]))

        def obj_open(z: np.ndarray) -> float:
            ang = float(z[0])
            gam = float(np.clip(z[1], 0.8, 4.0))
            wh = float(np.clip(z[2], 0.35, 10.0))
            up = float(np.clip(z[3], 0.08, 0.92))
            sl = float(np.clip(z[4], 0.06, 0.65))
            sr = float(np.clip(z[5], 0.06, 0.65))
            ep = float(np.clip(z[6], 0.8, 3.5))
            db = float(np.clip(z[7], 0.0, 1.0))
            ec = np.maximum(0.0, z[8:])
            env = eval_asym_pressure_envelope(u_v, up, sl, sr, ep)
            resp = eval_pointed_nib_directed(th_v, ang, gam)
            pred = wh + (B_v @ ec) * env * ((1.0 - db) + db * resp)
            return float(np.mean((pred - w_v) ** 2))

        z_init = np.concatenate([[ang0, 1.5, w_hair_init, up0, 0.22, 0.28, 1.6, 0.4], np.full(K_env, w_swell_init)])
        bounds = [
            (-360.0, 360.0),
            (0.8, 4.0),
            (0.35, max(2.0, float(np.percentile(w_v, 60)))),
            (0.08, 0.92),
            (0.06, 0.65),
            (0.06, 0.65),
            (0.8, 3.5),
            (0.0, 1.0),
        ] + [(0.0, max(5.0, 3.0 * float(np.max(w_v))))] * K_env
        res = minimize(obj_open, z_init, method="L-BFGS-B", bounds=bounds)
        z_opt = res.x
        ang_opt = ((float(z_opt[0]) + 180.0) % 360.0) - 180.0
        gam_opt = float(z_opt[1])
        wh_opt = float(z_opt[2])
        u_peak_opt = float(z_opt[3])
        sig_l_opt = float(z_opt[4])
        sig_r_opt = float(z_opt[5])
        epow_opt = float(z_opt[6])
        dblend_opt = float(z_opt[7])
        ec_opt = [round(float(v), 4) for v in np.maximum(0.0, z_opt[8:])]

    # Fit asymmetric distribution (wl vs wr) on valid samples, including swell-weighted outer/inner bias
    asym_ref = (wl_ref[vm] - wr_ref[vm]) / np.maximum(w_v, 0.2)
    kn_clip = np.clip(kn_v, -60.0, 60.0)
    wt = np.maximum(w_v - float(np.min(w_v)) + 0.4, 0.4)
    if fit_asym_swell_bias:
        # Compute fitted swell fraction on valid samples
        tmp_mod = SeparateWidthModel(
            regime=regime, w_hair=wh_opt, theta_shade_deg=ang_opt, nib_exponent=gam_opt,
            env_coeffs=ec_opt, asym_base=0.0, asym_kappa_slope=0.0, kappa_release=k_rel_opt,
            kappa_release_pow=k_pow, u_peak=u_peak_opt, sig_l=sig_l_opt, sig_r=sig_r_opt,
            env_power=epow_opt, dir_blend=dblend_opt,
        )
        wl_tmp, wr_tmp = eval_separate_width_model(tmp_mod, u, th, kn)
        w_pred_v = (wl_tmp + wr_tmp)[vm]
        s_frac_v = np.maximum(0.0, w_pred_v - wh_opt) / np.maximum(w_pred_v, 1e-6)
        X_a = np.column_stack([np.ones(len(w_v)), kn_clip, s_frac_v]) * wt[:, None]
        y_a = asym_ref * wt
        reg_a = np.diag([1e-3, 1e-2, 1e-3])
        a_coef = np.linalg.solve(X_a.T @ X_a + reg_a, X_a.T @ y_a)
        asym_base = float(np.clip(a_coef[0], -0.25, 0.25))
        asym_slope = float(np.clip(a_coef[1], -0.02, 0.02))
        asym_swell = float(np.clip(a_coef[2], -0.45, 0.45))
    else:
        X_a = np.column_stack([np.ones(len(w_v)), kn_clip]) * wt[:, None]
        y_a = asym_ref * wt
        a_coef, *_ = np.linalg.lstsq(X_a, y_a, rcond=None)
        asym_base = float(np.clip(a_coef[0], -0.30, 0.30))
        asym_slope = float(np.clip(a_coef[1], -0.025, 0.025))
        asym_swell = 0.0

    model = SeparateWidthModel(
        regime=regime,
        w_hair=round(wh_opt, 4),
        theta_shade_deg=round(ang_opt, 3),
        nib_exponent=round(gam_opt, 4),
        env_coeffs=ec_opt,
        asym_base=round(asym_base, 5),
        asym_kappa_slope=round(asym_slope, 6),
        kappa_release=round(k_rel_opt, 3),
        kappa_release_pow=round(k_pow, 3),
        asym_swell_bias=round(asym_swell, 5),
        u_peak=round(u_peak_opt, 4),
        sig_l=round(sig_l_opt, 4),
        sig_r=round(sig_r_opt, 4),
        env_power=round(epow_opt, 4),
        dir_blend=round(dblend_opt, 4),
    )
    wl, wr = eval_separate_width_model(model, u, th, kn)
    return model, wl, wr


# ---------------------------------------------------------------------------
# Editable continuous DeplumeDocument materialization (First-Class Intrinsic)
# ---------------------------------------------------------------------------


def intrinsic_curve_to_stroke_spec(
    curve: IntrinsicCurvatureCurve,
    *,
    wl: np.ndarray | None = None,
    wr: np.ndarray | None = None,
    width_model: SeparateWidthModel | ContinuousWidthSpec | None = None,
    stroke_id: str = "s000",
    pen_id: str = "default",
    n_eval: int = 500,
    max_hobby_knots: int = 64,
    target_hobby_err_px: float = 0.35,
    legacy_hobby: bool = False,
    sample_density_per_turn: int = 180,
) -> StrokeSpec:
    """Convert an ``IntrinsicCurvatureCurve`` into an editable ``StrokeSpec``.

    By default (``legacy_hobby=False``), stores the curve directly as a first-class
    ``IntrinsicSpineSpec`` (+ ``ContinuousWidthSpec`` when ``width_model`` is provided),
    preserving exact curvature, tangent evolution, and continuous width through editing
    and curvature-aware SVG export with zero Hobby approximation or width-sample caps.
    """
    if not legacy_hobby:
        spine_spec = intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=sample_density_per_turn)
        c_width: ContinuousWidthSpec | None = None
        width_profile: list[WidthSample] = []
        if isinstance(width_model, ContinuousWidthSpec):
            c_width = width_model
        elif isinstance(width_model, SeparateWidthModel):
            c_width = separate_width_model_to_spec(width_model)
        elif wl is not None and wr is not None:
            # Preserve full supplied width resolution without any global 96-sample cap
            u_w = np.linspace(0.0, 1.0, len(wl))
            width_profile = [
                WidthSample(u=round(float(uv), 6), wl=round(float(max(0.16, l)), 4), wr=round(float(max(0.16, r)), 4))
                for uv, l, r in zip(u_w, wl, wr)
            ]
        else:
            c_width = ContinuousWidthSpec(regime="hairline", w_hair=1.8)
        return StrokeSpec(
            id=stroke_id,
            pen_id=pen_id,
            intrinsic_spine=spine_spec,
            continuous_width=c_width,
            width_profile=width_profile,
            closed=False,
            start_terminal=TerminalSpec(kind="taper", taper_fraction=0.03, tip_radius=0.15),
            end_terminal=TerminalSpec(kind="taper", taper_fraction=0.03, tip_radius=0.15),
        )

    ev = integrate_intrinsic_curve(curve, n_samples=n_eval)
    u = ev["u"]
    xy = ev["xy"]
    kn = ev["kappa_norm"]

    cand_u = [0.0, 1.0] + list(curve.interior_knots)
    cand_u += [e["u"] for e in detect_turning_extrema(u, kn, prominence_frac=0.08, min_u_sep=0.015)]
    cand_u += detect_inflections(u, kn, min_amp_frac=0.05, min_u_sep=0.015)
    cand_u.sort()
    knot_u: list[float] = [0.0]
    for uv in cand_u:
        if 0.012 <= uv <= 0.988 and (uv - knot_u[-1]) >= 0.012:
            knot_u.append(float(uv))
    knot_u.append(1.0)

    th = ev["theta"]
    refined_u: list[float] = [knot_u[0]]
    for ua, ub in zip(knot_u[:-1], knot_u[1:]):
        ia = int(np.searchsorted(u, ua))
        ib = min(len(u) - 1, int(np.searchsorted(u, ub)))
        dth = abs(float(th[ib] - th[ia]))
        n_sub = max(1, int(math.ceil(math.degrees(dth) / 60.0)))
        for s_i in range(1, n_sub):
            refined_u.append(ua + (ub - ua) * s_i / n_sub)
        refined_u.append(ub)
    knot_u = refined_u

    for _ in range(max(0, max_hobby_knots - len(knot_u))):
        idx = np.clip(np.searchsorted(u, knot_u), 0, len(u) - 1)
        knot_specs = [KnotSpec(x=float(xy[i, 0]), y=float(xy[i, 1])) for i in idx]
        segs = solve_hobby_spline(knot_specs, closed=False)
        pts_h, _, _ = sample_spine_uniform(segs, n_samples=n_eval)
        h_xy = np.column_stack([pts_h.real, pts_h.imag])
        seg_h = np.hypot(np.diff(h_xy[:, 0]), np.diff(h_xy[:, 1]))
        uh = np.concatenate([[0.0], np.cumsum(seg_h)])
        uh = uh / max(float(uh[-1]), 1e-9)
        hx = np.interp(u, uh, h_xy[:, 0])
        hy = np.interp(u, uh, h_xy[:, 1])
        err = np.hypot(hx - xy[:, 0], hy - xy[:, 1])
        if float(np.max(err)) <= target_hobby_err_px:
            break
        worst_u = float(u[int(np.argmax(err))])
        if all(abs(worst_u - t) >= 0.008 for t in knot_u):
            knot_u.append(worst_u)
            knot_u.sort()
        else:
            break

    idx = np.clip(np.searchsorted(u, knot_u), 0, len(u) - 1)
    knots = [KnotSpec(x=round(float(xy[i, 0]), 3), y=round(float(xy[i, 1]), 3)) for i in idx]

    if wl is not None and wr is not None:
        n_w = min(240, max(48, len(knot_u) * 3))
        uq = np.linspace(0.0, 1.0, n_w)
        u_w = np.linspace(0.0, 1.0, len(wl))
        wlq = np.maximum(0.18, np.interp(uq, u_w, wl))
        wrq = np.maximum(0.18, np.interp(uq, u_w, wr))
        width_profile = [
            WidthSample(u=round(float(uv), 5), wl=round(float(l), 4), wr=round(float(r), 4))
            for uv, l, r in zip(uq, wlq, wrq)
        ]
    else:
        width_profile = build_width_profile_from_arrays(u, np.full_like(u, 1.8), kn, n_samples=24)

    return StrokeSpec(
        id=stroke_id,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=width_profile,
        start_terminal=TerminalSpec(kind="taper", taper_fraction=0.04, tip_radius=0.15),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.04, tip_radius=0.15),
    )


def intrinsic_curve_to_document(
    curve: IntrinsicCurvatureCurve,
    canvas: CanvasSpec,
    *,
    wl: np.ndarray | None = None,
    wr: np.ndarray | None = None,
    width_model: SeparateWidthModel | ContinuousWidthSpec | None = None,
    pen: PenSpec | None = None,
    stroke_id: str = "s000",
    metadata: dict[str, Any] | None = None,
    legacy_hobby: bool = False,
) -> DeplumeDocument:
    """Wrap an ``IntrinsicCurvatureCurve`` as a complete editable first-class ``DeplumeDocument``."""
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    st = intrinsic_curve_to_stroke_spec(
        curve,
        wl=wl,
        wr=wr,
        width_model=width_model,
        stroke_id=stroke_id,
        pen_id=pen_obj.id,
        legacy_hobby=legacy_hobby,
    )
    return DeplumeDocument(canvas=canvas, pens=[pen_obj], strokes=[st], metadata=metadata or {})


def compose_intrinsic_curve_from_guides(
    guides: Sequence[tuple[float, float]],
    *,
    theta0_deg: float | None = None,
    theta1_deg: float | None = None,
    guide_tangents_deg: dict[int, float] | None = None,
    guide_u: Sequence[float] | None = None,
    n_coeffs: int = 8,
    reg_d1: float = 0.08,
    reg_d2: float = 0.03,
    n_grid: int = 180,
    max_nfev: int = 140,
) -> IntrinsicCurvatureCurve:
    """Compose a minimum-bending-energy cubic B-spline ``IntrinsicCurvatureCurve`` directly
    in signed-curvature space through ordered 2D calligraphic guide waypoints and optional
    unwrapped tangent constraints (in degrees).

    Minimizes ``integral((kappa')^2 + (kappa'')^2)`` subject to exact start/end/guide
    positions and tangents using exact analytic Jacobians, producing smooth Euler-elastica-like
    first-class intrinsic strokes with zero Hobby refit.
    """
    pts = np.asarray(guides, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("Need at least 2 guide points")

    seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s_g = np.concatenate([[0.0], np.cumsum(seg_d)])
    chord_L = max(float(s_g[-1]), 1.0)
    if guide_u is not None:
        ug = np.clip(np.asarray(guide_u, dtype=np.float64), 0.0, 1.0)
    else:
        ug = s_g / chord_L

    # Estimate unwrapped chord tangents for smooth warm-starting
    seg_th = np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0]))
    seg_th_unw = np.unwrap(seg_th)
    pt_th = np.empty(len(pts), dtype=np.float64)
    pt_th[0] = float(seg_th_unw[0])
    pt_th[-1] = float(seg_th_unw[-1])
    for j in range(1, len(pts) - 1):
        pt_th[j] = 0.5 * (float(seg_th_unw[j - 1]) + float(seg_th_unw[j]))

    # Honor guide_tangents_deg[0] cleanly when explicit theta0_deg is omitted
    eff_theta0_deg = theta0_deg
    if eff_theta0_deg is None and guide_tangents_deg and 0 in guide_tangents_deg:
        eff_theta0_deg = float(guide_tangents_deg[0])

    fix_th0 = eff_theta0_deg is not None
    th0_init = math.radians(float(eff_theta0_deg)) if fix_th0 else float(pt_th[0])
    # Shift unwrapped guide angles so pt_th[0] aligns with th0_init
    shift0 = round((pt_th[0] - th0_init) / (2.0 * math.pi)) * 2.0 * math.pi
    pt_th = pt_th - shift0
    if fix_th0:
        pt_th[0] = th0_init

    tan_map: dict[int, float] = {}
    if guide_tangents_deg:
        for idx_g, deg_val in guide_tangents_deg.items():
            ig = int(idx_g)
            if 0 < ig < len(pts):
                raw = math.radians(float(deg_val))
                unw = raw + 2.0 * math.pi * round((pt_th[ig] - raw) / (2.0 * math.pi))
                tan_map[ig] = unw
    th1_unw: float | None = None
    if theta1_deg is not None:
        raw1 = math.radians(float(theta1_deg))
        th1_unw = raw1 + 2.0 * math.pi * round((pt_th[-1] - raw1) / (2.0 * math.pi))
        tan_map[len(pts) - 1] = th1_unw
    elif (len(pts) - 1) in tan_map:
        th1_unw = tan_map[len(pts) - 1]
    tan_constraints = sorted(tan_map.items())

    # Build cubic B-spline curvature basis on uniform arclength grid
    K = max(4, int(n_coeffs))
    n_inner = max(0, K - 4)
    inner = list(np.linspace(0.0, 1.0, n_inner + 2)[1:-1]) if n_inner > 0 else []
    u = np.linspace(0.0, 1.0, max(64, int(n_grid)))
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    _, B, I, D1, D2 = _build_bspline_matrices(u, inner, degree=3)

    # Map each guide fraction ug[j] to linear interpolation weights on grid u
    g_idx = []
    for uv in ug:
        pos = uv * (len(u) - 1)
        i0 = min(len(u) - 2, max(0, int(math.floor(pos))))
        fr = float(pos - i0)
        g_idx.append((i0, fr))

    # Warm-start B-spline curvature coefficients from unwrapped guide tangents
    th_warm_u = np.interp(u, ug, pt_th) - th0_init
    if th1_unw is not None:
        th_warm_u = th_warm_u + u * ((th1_unw - th0_init) - float(th_warm_u[-1]))
    A_w = np.vstack([I * sqrt_du, 0.05 * D1 * sqrt_du, 0.02 * D2 * sqrt_du])
    b_w = np.concatenate([th_warm_u * sqrt_du, np.zeros(len(u)), np.zeros(len(u))])
    c0, *_ = np.linalg.lstsq(A_w, b_w, rcond=None)

    L0 = chord_L * 1.06
    scale_ref = max(chord_L, 20.0)
    z0 = np.concatenate([c0, [0.0]]) if fix_th0 else np.concatenate([c0, [0.0, 0.0]])
    w_pos = 18.0 / scale_ref
    w_end = 28.0 / scale_ref
    w_tan = 4.5
    c_r1 = float(reg_d1) * sqrt_du
    c_r2 = float(reg_d2) * sqrt_du

    def _unpack(z: np.ndarray) -> tuple[np.ndarray, float, float]:
        c = z[:K]
        L = L0 * math.exp(float(z[K]))
        th0 = th0_init if fix_th0 else (th0_init + float(z[K + 1]))
        return c, L, th0

    def _interp_grid(arr: np.ndarray, i0: int, fr: float) -> float:
        return float((1.0 - fr) * arr[i0] + fr * arr[i0 + 1])

    def _interp_rows(mat: np.ndarray, i0: int, fr: float) -> np.ndarray:
        return (1.0 - fr) * mat[i0] + fr * mat[i0 + 1]

    def residual(z: np.ndarray) -> np.ndarray:
        c, L, th0 = _unpack(z)
        th = th0 + I @ c
        cos_t = np.cos(th)
        sin_t = np.sin(th)
        dx_int = _cumtrapz_uniform(cos_t, du)
        dy_int = _cumtrapz_uniform(sin_t, du)
        x = float(pts[0, 0]) + L * dx_int
        y = float(pts[0, 1]) + L * dy_int

        res_list: list[float] = []
        for j in range(1, len(pts)):
            i0, fr = g_idx[j]
            wj = w_end if j == len(pts) - 1 else w_pos
            res_list.append(wj * (_interp_grid(x, i0, fr) - float(pts[j, 0])))
            res_list.append(wj * (_interp_grid(y, i0, fr) - float(pts[j, 1])))
        for j_t, th_targ in tan_constraints:
            i0, fr = g_idx[j_t]
            th_val = _interp_grid(th, i0, fr)
            res_list.append(w_tan * (th_val - th_targ))

        return np.concatenate([np.asarray(res_list, dtype=np.float64), c_r1 * (D1 @ c), c_r2 * (D2 @ c)])

    def jacobian(z: np.ndarray) -> np.ndarray:
        c, L, th0 = _unpack(z)
        th = th0 + I @ c
        cos_t = np.cos(th)
        sin_t = np.sin(th)
        dx_int = _cumtrapz_uniform(cos_t, du)
        dy_int = _cumtrapz_uniform(sin_t, du)
        J_xc = -L * _cumtrapz_uniform(sin_t[:, None] * I, du)
        J_yc = +L * _cumtrapz_uniform(cos_t[:, None] * I, du)
        dx_dth0 = -L * dy_int
        dy_dth0 = +L * dx_int

        n_p = len(z)
        rows = []
        for j in range(1, len(pts)):
            i0, fr = g_idx[j]
            wj = w_end if j == len(pts) - 1 else w_pos
            rx = np.zeros(n_p, dtype=np.float64)
            ry = np.zeros(n_p, dtype=np.float64)
            rx[:K] = wj * _interp_rows(J_xc, i0, fr)
            ry[:K] = wj * _interp_rows(J_yc, i0, fr)
            rx[K] = wj * L * _interp_grid(dx_int, i0, fr)
            ry[K] = wj * L * _interp_grid(dy_int, i0, fr)
            if not fix_th0:
                rx[K + 1] = wj * _interp_grid(dx_dth0, i0, fr)
                ry[K + 1] = wj * _interp_grid(dy_dth0, i0, fr)
            rows.append(rx)
            rows.append(ry)

        for j_t, _ in tan_constraints:
            i0, fr = g_idx[j_t]
            rt = np.zeros(n_p, dtype=np.float64)
            rt[:K] = w_tan * _interp_rows(I, i0, fr)
            if not fix_th0:
                rt[K + 1] = w_tan
            rows.append(rt)

        J_top = np.vstack(rows)
        J_r1 = np.zeros((len(u), n_p), dtype=np.float64)
        J_r2 = np.zeros((len(u), n_p), dtype=np.float64)
        J_r1[:, :K] = c_r1 * D1
        J_r2[:, :K] = c_r2 * D2
        return np.vstack([J_top, J_r1, J_r2])

    lb_g = np.full(len(z0), -np.inf, dtype=np.float64)
    ub_g = np.full(len(z0), np.inf, dtype=np.float64)
    lb_g[K], ub_g[K] = -0.45, 0.65
    res = least_squares(residual, z0, jac=jacobian, bounds=(lb_g, ub_g), method="trf", max_nfev=max_nfev)
    c_opt, L_opt, th0_opt = _unpack(res.x)
    return IntrinsicCurvatureCurve(
        x0=float(pts[0, 0]),
        y0=float(pts[0, 1]),
        theta0=float(th0_opt),
        length=float(L_opt),
        interior_knots=[float(t) for t in inner],
        coeffs=[float(v) for v in c_opt],
        degree=3,
        curvature_scale=None,
    )

