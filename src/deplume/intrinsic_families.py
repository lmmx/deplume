"""Compact repeatable intrinsic-curvature families and coordinated multi-stroke fields
derived from adaptive signed-curvature fits.

Provides generic, corpus-agnostic parameterisations that preserve smooth freehand
curvature-vs-arclength dynamics without forcing rigid circles, ellipses, constant pitch,
or mechanical repetition:

1. ``CompactWhorlCurvatureParams`` — heading-locked log-harmonic Whewell curvature model
   for organic multi-turn calligraphic whorls (handles 15:1 bend-to-arch curvature ratios,
   non-constant scale drift, gradual axis rotation, and kidney/saddle inflections).
2. ``CompactLoopTrainCurvatureParams`` — continuous calligraphic loop train generated from a
   2*pi-mean-locked positive log-harmonic per-loop curvature waveform modulated by a smooth
   loop-scale envelope and arbitrary curved carrier curvature kappa_carrier(u). Exact 2*pi
   per-cycle normalization eliminates cumulative heading drift across arbitrary loop counts.
3. ``IntrinsicFanFieldParams`` — coordinated multi-plume feather fan represented by a smooth
   shared root curve r(v), launch angle theta0(v), length L(v), and 2D B-spline intrinsic
   curvature surface kappa_tilde(u, v), plus specimen-specific adaptive per-plume fitting
   for exact complexity-vs-fidelity comparison.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, minimize

from .evaluate import compare_alphas
from .fit_families import build_width_profile_from_arrays, eval_asym_pressure_envelope, eval_pointed_nib_directed
from .geometry import sample_spine_uniform, solve_hobby_spline, wrap_pi
from .intrinsic_curve import (
    IntrinsicCurvatureCurve,
    OrderedSpine,
    SeparateWidthModel,
    _build_bspline_matrices,
    _cumtrapz_uniform,
    _resample_polyline_to_ordered_spine,
    _trim_endpoint_recovery_hook,
    detect_inflections,
    detect_turning_extrema,
    eval_separate_width_model,
    evaluate_ordered_trajectory_fit,
    extract_ordered_spine_from_stroke,
    fit_adaptive_curvature_curve,
    fit_width_profile_separately,
    integrate_intrinsic_curve,
    intrinsic_curve_to_stroke_spec,
    segment_loops_by_crossings_and_turns,
    separate_width_model_to_spec,
)
from .intrinsic_eval import eval_von_mises_loop_waveform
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
# 1. Compact Repeatable Whorl Curvature Model (Log-Harmonic Heading-Locked)
# ---------------------------------------------------------------------------


@dataclass
class CompactWhorlCurvatureParams:
    """Compact heading-locked log-harmonic signed-curvature model for organic multi-turn whorls.

    Model:
        k_pos(u) = exp(a0 + a1*u + a2*u^2
                       + (amp1_0 + amp1_1*u) * cos(th_rel + phi1)
                       + (amp2_0 + amp2_1*u) * cos(2*th_rel + phi2 + omega2*u))
        kappa_norm(u) = sgn * (k_pos(u) - inf_bias * exp(-((u - u_inf) / 0.14)^2))

    Because the curvature modulation is exponential, sharp tight bends (5-15x higher curvature
    than broad sweeping arcs) arise naturally with only 10-12 style parameters, while the
    optional localized ``inf_bias`` captures organic outer-arc saddle/kidney inflections.
    """

    x0: float
    y0: float
    theta0: float
    length: float
    handedness: int  # -1 or +1
    a0: float
    a1: float
    a2: float
    amp1_0: float
    amp1_1: float
    phi1: float
    amp2_0: float
    amp2_1: float
    phi2: float
    omega2: float
    inf_bias: float = 0.0
    u_inf: float = 0.15

    @property
    def n_style_params(self) -> int:
        return 12 if abs(self.inf_bias) > 1e-4 else 10

    @property
    def n_instance_params(self) -> int:
        return 5

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_style_params"] = self.n_style_params
        d["n_instance_params"] = self.n_instance_params
        return d


def eval_compact_whorl_curvature(
    params: CompactWhorlCurvatureParams,
    n_samples: int = 480,
) -> dict[str, np.ndarray]:
    """Integrate ``CompactWhorlCurvatureParams`` via fast heading-locked RK2/Picard integration."""
    u = np.linspace(0.0, 1.0, max(32, int(n_samples)))
    du = float(u[1] - u[0])
    sgn = 1.0 if params.handedness >= 0 else -1.0

    trend = params.a0 + params.a1 * u + params.a2 * (u**2)
    amp1 = params.amp1_0 + params.amp1_1 * u
    amp2 = params.amp2_0 + params.amp2_1 * u
    inf_term = float(params.inf_bias) * np.exp(-(((u - float(params.u_inf)) / 0.14) ** 2))

    # Integrate d(th_rel)/du = sgn * (exp(trend + amp1*cos(th_rel+phi1) + amp2*cos(2*th_rel+phi2+omega2*u)) - inf_term)
    # Using exact sequential midpoint (RK2) step so heading-locked curvature has zero Picard oscillation!
    N = len(u)
    th_rel = np.zeros(N, dtype=np.float64)
    kappa_norm = np.zeros(N, dtype=np.float64)
    th_cur = 0.0
    p1 = float(params.phi1)
    p2 = float(params.phi2)
    om2 = float(params.omega2)

    for i in range(N):
        ui = float(u[i])
        arg = trend[i] + amp1[i] * math.cos(th_cur + p1) + amp2[i] * math.cos(2.0 * th_cur + p2 + om2 * ui)
        k1 = sgn * (math.exp(min(6.0, max(-3.0, arg))) - inf_term[i])
        kappa_norm[i] = k1
        th_rel[i] = th_cur
        if i < N - 1:
            u_mid = ui + 0.5 * du
            th_mid = th_cur + 0.5 * du * k1
            t_mid = params.a0 + params.a1 * u_mid + params.a2 * (u_mid**2)
            a1_mid = params.amp1_0 + params.amp1_1 * u_mid
            a2_mid = params.amp2_0 + params.amp2_1 * u_mid
            inf_mid = float(params.inf_bias) * math.exp(-(((u_mid - float(params.u_inf)) / 0.14) ** 2))
            arg_mid = t_mid + a1_mid * math.cos(th_mid + p1) + a2_mid * math.cos(2.0 * th_mid + p2 + om2 * u_mid)
            k_mid = sgn * (math.exp(min(6.0, max(-3.0, arg_mid))) - inf_mid)
            th_cur += du * k_mid

    theta = float(params.theta0) + th_rel
    L = float(params.length)
    x = float(params.x0) + L * _cumtrapz_uniform(np.cos(theta), du)
    y = float(params.y0) + L * _cumtrapz_uniform(np.sin(theta), du)
    return {
        "u": u,
        "s": u * L,
        "xy": np.column_stack([x, y]),
        "theta": theta,
        "kappa_norm": kappa_norm,
        "kappa": kappa_norm / max(L, 1e-6),
        "psi": th_rel,
    }


def fit_compact_whorl_to_spine(
    ref: OrderedSpine,
    *,
    style_prior: dict[str, float] | None = None,
    prior_strength: float = 0.0,
    max_nfev: int = 240,
) -> CompactWhorlCurvatureParams:
    """Fit ``CompactWhorlCurvatureParams`` directly to an ordered whorl spine.

    Initializes log-harmonic parameters directly by linear regression of ``log(|kappa_norm|)``
    against ``[1, u, u^2, cos(th_rel), sin(th_rel), cos(2*th_rel), sin(2*th_rel)]`` on the
    measured spine (closed-form global warm start!) before refining trajectory error with TRF.
    """
    u = ref.u
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    S = ref.bbox_diag
    dtheta_ref = float(ref.theta[-1] - ref.theta[0])
    handedness = +1 if dtheta_ref >= 0 else -1

    # Closed-form linear regression warm start in log-curvature space!
    sgn_k = handedness * ref.kappa_norm
    th_rel_ref = ref.theta - ref.theta[0]
    # Detect if there is a genuine inflection (sgn_k dipping negative)
    min_sgn_k = float(np.min(sgn_k))
    has_inflection = min_sgn_k < -1.0
    u_inf0 = float(u[int(np.argmin(sgn_k))]) if has_inflection else 0.15
    inf_bias0 = float(min(30.0, max(0.0, -min_sgn_k + 2.0))) if has_inflection else 0.0

    pos_mask = sgn_k > 1.5
    if int(np.sum(pos_mask)) >= 12:
        um = u[pos_mask]
        tm = th_rel_ref[pos_mask]
        ym = np.log(sgn_k[pos_mask])
        X = np.column_stack([
            np.ones_like(um),
            um,
            um**2,
            np.cos(tm),
            np.sin(tm),
            np.cos(2.0 * tm),
            np.sin(2.0 * tm),
        ])
        beta, *_ = np.linalg.lstsq(X, ym, rcond=None)
        a0_0, a1_0, a2_0 = float(beta[0]), float(beta[1]), float(beta[2])
        amp1_0 = float(math.hypot(beta[3], beta[4]))
        phi1_0 = float(math.atan2(-beta[4], beta[3]))
        amp2_0 = float(math.hypot(beta[5], beta[6]))
        phi2_0 = float(math.atan2(-beta[6], beta[5]))
    else:
        a0_0, a1_0, a2_0 = math.log(max(abs(dtheta_ref), 3.0)), 1.0, 0.0
        amp1_0, phi1_0, amp2_0, phi2_0 = 0.25, 0.0, 0.55, 0.0

    z0 = np.array(
        [a0_0, a1_0, a2_0, amp1_0, 0.0, phi1_0, amp2_0, 0.0, phi2_0, 0.0, inf_bias0, u_inf0, 0.0, 0.0],
        dtype=np.float64,
    )
    if style_prior is not None and prior_strength > 0.0:
        # Warm-start shape slopes from prior while keeping phase & scale from specimen
        z0[1] = 0.5 * z0[1] + 0.5 * float(style_prior.get("a1", z0[1]))
        z0[2] = 0.5 * z0[2] + 0.5 * float(style_prior.get("a2", z0[2]))
        z0[6] = 0.5 * z0[6] + 0.5 * float(style_prior.get("amp2_0", z0[6]))

    sig_k = max(float(np.sqrt(np.mean(ref.kappa_norm**2))), 1.0)
    prior_keys = ["a1", "a2", "amp1_0", "amp1_1", "amp2_0", "amp2_1", "omega2"]
    prior_idx = [1, 2, 3, 4, 6, 7, 9]

    def _unpack(z: np.ndarray) -> CompactWhorlCurvatureParams:
        return CompactWhorlCurvatureParams(
            x0=float(ref.xy[0, 0]),
            y0=float(ref.xy[0, 1]),
            theta0=float(ref.theta[0]) + float(z[12]),
            length=float(ref.length) * math.exp(float(np.clip(z[13], -0.06, 0.06))),
            handedness=handedness,
            a0=float(z[0]),
            a1=float(z[1]),
            a2=float(z[2]),
            amp1_0=float(z[3]),
            amp1_1=float(z[4]),
            phi1=float(z[5]),
            amp2_0=float(z[6]),
            amp2_1=float(z[7]),
            phi2=float(z[8]),
            omega2=float(z[9]),
            inf_bias=float(z[10]) if has_inflection else 0.0,
            u_inf=float(z[11]),
        )

    def residual(z: np.ndarray) -> np.ndarray:
        pr = _unpack(z)
        ev = eval_compact_whorl_curvature(pr, n_samples=len(u))
        parts = [
            (8.0 / S) * sqrt_du * (ev["xy"][:, 0] - ref.xy[:, 0]),
            (8.0 / S) * sqrt_du * (ev["xy"][:, 1] - ref.xy[:, 1]),
            np.array([(10.0 / S) * (ev["xy"][-1, 0] - ref.xy[-1, 0]), (10.0 / S) * (ev["xy"][-1, 1] - ref.xy[-1, 1])]),
            1.6 * sqrt_du * (ev["theta"] - ref.theta),
            np.array([4.0 * ((ev["theta"][-1] - ev["theta"][0]) - dtheta_ref)]),
            (0.25 / sig_k) * sqrt_du * (ev["kappa_norm"] - ref.kappa_norm),
            np.array([z[12] / 0.05, z[13] / 0.02]),
        ]
        if style_prior is not None and prior_strength > 0.0:
            p_res = [
                prior_strength * (float(z[idx]) - float(style_prior.get(k, float(z[idx]))))
                for k, idx in zip(prior_keys, prior_idx)
            ]
            parts.append(np.asarray(p_res, dtype=np.float64))
        return np.concatenate(parts)

    lb = [-2.0, -3.0, -4.0, -1.8, -1.8, -4 * math.pi, -1.8, -1.8, -4 * math.pi, -4.0, 0.0, 0.02, -0.15, -0.06]
    ub = [5.5, 4.5, 4.5, 1.8, 1.8, 4 * math.pi, 1.8, 1.8, 4 * math.pi, 4.0, 45.0, 0.95, 0.15, 0.06]
    z0 = np.clip(z0, np.asarray(lb) + 1e-4, np.asarray(ub) - 1e-4)
    res = least_squares(residual, z0, bounds=(lb, ub), method="trf", max_nfev=max_nfev)
    return _unpack(res.x)


# ---------------------------------------------------------------------------
# 2. Compact Repeatable Loop-Train Model (Exact 2*pi-Locked Log-Harmonic!)
# ---------------------------------------------------------------------------


@dataclass
class CompactLoopTrainCurvatureParams:
    """Compact repeatable calligraphic loop-train model with exact 2*pi-per-cycle normalization.

    Supports two waveform kinds:
    - ``"von_mises"`` (recommended): wobble-free 2-peak wrapped von Mises waveform with strictly
      two smooth turnaround peaks (right entry bend + left turnaround), a gentle convex arch lobe,
      and a clean low-curvature bridge baseline — mathematically eliminating 3rd-harmonic bridge
      oscillations.
    - ``"fourier_log"`` (legacy): positive 4-harmonic log-Fourier waveform.

    Each cycle phi in [0, 2*pi) integrates a waveform whose cycle mean is locked to EXACTLY 2*pi,
    guaranteeing zero cumulative heading drift across arbitrary loop counts ``n_loops``.
    """

    x0: float
    y0: float
    theta0: float
    length: float
    n_loops: float
    handedness: int  # -1 or +1
    phase_offset: float
    # Legacy log-harmonic per-loop waveform coefficients (used when wave_kind == "fourier_log")
    wave_cos: list[float]  # 4 harmonics
    wave_sin: list[float]  # 4 harmonics
    bridge_offset: float  # >= 0 allows near-zero or slightly inflected diagonal bridges
    # Smooth loop-size progression across train v in [0, 1]
    scale_poly: list[float]  # [b1, b2, b3]
    # Smooth carrier curvature along train (rad over full length)
    carrier_kappa: list[float]  # [k0, k1, k2]
    entry_frac: float = 0.25
    exit_frac: float = 0.25
    # Waveform selector + wobble-free 2-peak wrapped von Mises parameters
    wave_kind: str = "fourier_log"
    vm_base: float = 0.08
    vm_c_r: float = 1.6
    vm_beta_r: float = 4.0
    vm_phi_r: float = 0.0
    vm_c_l: float = 2.0
    vm_beta_l: float = 5.0
    vm_phi_l: float = math.pi
    vm_c_arch: float = 0.3
    vm_beta_arch: float = 1.2
    vm_phi_arch: float = 0.5 * math.pi

    @property
    def n_params(self) -> int:
        if self.wave_kind == "von_mises":
            return 10 + 1 + len(self.scale_poly) + len(self.carrier_kappa) + 3
        return len(self.wave_cos) + len(self.wave_sin) + 1 + len(self.scale_poly) + len(self.carrier_kappa) + 3

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_params"] = self.n_params
        return d


def _eval_normalized_loop_waveform(
    phi: np.ndarray,
    wave_cos: Sequence[float],
    wave_sin: Sequence[float],
    bridge_offset: float,
) -> np.ndarray:
    """Evaluate positive log-harmonic loop waveform normalized to exact 2*pi cycle mean."""
    grid = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)

    def _raw(ang: np.ndarray) -> np.ndarray:
        arg = np.zeros_like(ang, dtype=np.float64)
        for m, (cm, sm) in enumerate(zip(wave_cos, wave_sin), start=1):
            arg = arg + float(cm) * np.cos(m * ang) + float(sm) * np.sin(m * ang)
        arg = np.clip(arg, -4.5, 4.5)
        return np.exp(arg) - max(0.0, float(bridge_offset))

    raw_grid = _raw(grid)
    mean_raw = float(np.mean(raw_grid))
    if mean_raw < 0.05:
        shift = 0.05 - mean_raw
        raw_vals = _raw(phi) + shift
        mean_raw = 0.05
    else:
        raw_vals = _raw(phi)
    return (2.0 * math.pi / mean_raw) * raw_vals


def eval_compact_loop_train(
    params: CompactLoopTrainCurvatureParams,
    n_samples: int = 640,
) -> dict[str, np.ndarray]:
    """Integrate ``CompactLoopTrainCurvatureParams`` into a continuous loop-train trajectory."""
    u = np.linspace(0.0, 1.0, max(64, int(n_samples)))
    du = float(u[1] - u[0])
    sgn = 1.0 if params.handedness >= 0 else -1.0

    # Smooth relative loop-size progression S(u) (larger loops take proportionally more arclength!)
    poly = np.zeros_like(u)
    for p_i, coef in enumerate(params.scale_poly, start=1):
        poly = poly + float(coef) * ((u - 0.5) ** p_i)
    scale_u = np.exp(np.clip(poly, -1.6, 1.6))

    inv_scale = 1.0 / scale_u
    cyc_raw = _cumtrapz_uniform(inv_scale, du)
    cyc_total = max(1.0, float(params.n_loops)) + float(params.entry_frac) + float(params.exit_frac)
    cyc = cyc_raw / max(float(cyc_raw[-1]), 1e-9) * cyc_total
    dcyc_du = (inv_scale / max(float(cyc_raw[-1]), 1e-9)) * cyc_total
    phi = 2.0 * math.pi * (cyc - float(params.entry_frac)) + float(params.phase_offset)

    # Exact 2*pi-mean-locked per-cycle curvature waveform!
    if params.wave_kind == "von_mises":
        wave = eval_von_mises_loop_waveform(
            phi,
            vm_base=params.vm_base,
            vm_c_r=params.vm_c_r,
            vm_beta_r=params.vm_beta_r,
            vm_phi_r=params.vm_phi_r,
            vm_c_l=params.vm_c_l,
            vm_beta_l=params.vm_beta_l,
            vm_phi_l=params.vm_phi_l,
            vm_c_arch=params.vm_c_arch,
            vm_beta_arch=params.vm_beta_arch,
            vm_phi_arch=params.vm_phi_arch,
            bridge_offset=params.bridge_offset,
        )
    else:
        wave = _eval_normalized_loop_waveform(phi, params.wave_cos, params.wave_sin, params.bridge_offset)

    carrier = np.zeros_like(u)
    for p_i, ck in enumerate(params.carrier_kappa):
        carrier = carrier + float(ck) * ((u - 0.5) ** p_i)

    kappa_norm = sgn * (wave * dcyc_du) + carrier
    theta = float(params.theta0) + _cumtrapz_uniform(kappa_norm, du)
    L = float(params.length)
    x = float(params.x0) + L * _cumtrapz_uniform(np.cos(theta), du)
    y = float(params.y0) + L * _cumtrapz_uniform(np.sin(theta), du)
    return {
        "u": u,
        "s": u * L,
        "xy": np.column_stack([x, y]),
        "theta": theta,
        "kappa_norm": kappa_norm,
        "kappa": kappa_norm / max(L, 1e-6),
        "phi": phi,
    }


def fit_compact_loop_train_to_spine(
    ref: OrderedSpine,
    *,
    n_harmonics: int = 4,
    max_nfev: int = 350,
) -> CompactLoopTrainCurvatureParams:
    """Learn a compact 2*pi-locked repeatable loop-train model from an intact continuous loop spine."""
    u = ref.u
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    S = ref.bbox_diag
    dtheta_ref = float(ref.theta[-1] - ref.theta[0])
    handedness = +1 if dtheta_ref >= 0 else -1

    seg = segment_loops_by_crossings_and_turns(ref.xy, ref.u, ref.theta, ref.kappa_norm, ref.length)
    n_loops = float(max(seg["n_loops"], round(abs(dtheta_ref) / (2.0 * math.pi))))

    # Measure scale progression & exact cycle clock directly from the segmented loops!
    if seg["n_loops"] >= 3:
        loops = seg["loops"]
        u_mids = np.array([lp["u_mid"] for lp in loops])
        r_maj = np.array([lp["major_radius"] for lp in loops])
        log_r = np.log(np.maximum(r_maj, 1.0))
        log_r -= float(np.mean(log_r))
        um = u_mids - 0.5
        sp0, *_ = np.linalg.lstsq(np.column_stack([um, um**2, um**3]), log_r, rcond=None)
        # Measure fractional entry/exit cycle durations so total cycles matches |dtheta_ref|/(2*pi)!
        total_turns = abs(dtheta_ref) / (2.0 * math.pi)
        extra = max(0.1, total_turns - n_loops)
        entry_f = float(np.clip(extra * 0.5, 0.05, 0.7))
        exit_f = float(np.clip(extra - entry_f, 0.05, 0.7))
    else:
        sp0 = np.zeros(3)
        entry_f, exit_f = 0.25, 0.25

    # Closed-form warm start for the log-harmonic waveform by projecting log(|kappa_norm|) onto cycle phase!
    # Build cycle clock from scale_poly
    poly0 = sp0[0] * (u - 0.5) + sp0[1] * ((u - 0.5) ** 2) + sp0[2] * ((u - 0.5) ** 3)
    inv_s0 = np.exp(-np.clip(poly0, -1.4, 1.4))
    cyc_raw = _cumtrapz_uniform(inv_s0, du)
    cyc_tot = n_loops + entry_f + exit_f
    cyc0 = cyc_raw / max(float(cyc_raw[-1]), 1e-9) * cyc_tot
    dcyc0 = (inv_s0 / max(float(cyc_raw[-1]), 1e-9)) * cyc_tot
    phi0 = 2.0 * math.pi * (cyc0 - entry_f)

    # Fit log-Fourier to positive part of (handedness * kappa_norm / dcyc0)
    k_cyc = (handedness * ref.kappa_norm) / np.maximum(dcyc0, 0.5)
    y_log = np.log(np.maximum(k_cyc, 0.6))
    cols = [np.ones_like(phi0)]
    for m in range(1, n_harmonics + 1):
        cols.append(np.cos(m * phi0))
        cols.append(np.sin(m * phi0))
    beta, *_ = np.linalg.lstsq(np.column_stack(cols), y_log, rcond=None)
    wc0 = [float(np.clip(beta[1 + 2 * i], -2.5, 2.5)) for i in range(n_harmonics)]
    ws0 = [float(np.clip(beta[2 + 2 * i], -2.5, 2.5)) for i in range(n_harmonics)]

    def _unpack(z: np.ndarray) -> CompactLoopTrainCurvatureParams:
        idx = 0
        ph_off = float(z[idx]); idx += 1
        wc = [float(v) for v in z[idx : idx + n_harmonics]]; idx += n_harmonics
        ws = [float(v) for v in z[idx : idx + n_harmonics]]; idx += n_harmonics
        boff = float(z[idx]); idx += 1
        sp = [float(v) for v in z[idx : idx + 3]]; idx += 3
        ck = [float(v) for v in z[idx : idx + 3]]; idx += 3
        ef = float(z[idx]); idx += 1
        xf = float(z[idx]); idx += 1
        dth = float(z[idx]); idx += 1
        dlogL = float(z[idx]); idx += 1
        return CompactLoopTrainCurvatureParams(
            x0=float(ref.xy[0, 0]),
            y0=float(ref.xy[0, 1]),
            theta0=float(ref.theta[0]) + dth,
            length=float(ref.length) * math.exp(float(np.clip(dlogL, -0.05, 0.05))),
            n_loops=n_loops,
            handedness=handedness,
            phase_offset=ph_off,
            wave_cos=wc,
            wave_sin=ws,
            bridge_offset=boff,
            scale_poly=sp,
            carrier_kappa=ck,
            entry_frac=ef,
            exit_frac=xf,
        )

    z0 = np.array(
        [0.0] + wc0 + ws0 + [0.15] + list(np.clip(sp0, -2.0, 2.0)) + [0.0, 0.0, 0.0, entry_f, exit_f, 0.0, 0.0],
        dtype=np.float64,
    )

    # Scan phase_offset to lock exact loop registry before TRF
    best_z0 = z0.copy()
    best_loss = 1e18
    for ph in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        zc = z0.copy()
        zc[0] = float(ph)
        ev = eval_compact_loop_train(_unpack(zc), n_samples=len(u))
        loss = float(np.mean(np.sum((ev["xy"] - ref.xy) ** 2, axis=1))) / (S**2) + 0.15 * float(
            np.mean((ev["theta"] - ref.theta) ** 2)
        )
        if loss < best_loss:
            best_loss = loss
            best_z0 = zc

    sig_k = max(float(np.sqrt(np.mean(ref.kappa_norm**2))), 1.0)

    def residual(z: np.ndarray) -> np.ndarray:
        pr = _unpack(z)
        ev = eval_compact_loop_train(pr, n_samples=len(u))
        return np.concatenate(
            [
                (10.0 / S) * sqrt_du * (ev["xy"][:, 0] - ref.xy[:, 0]),
                (10.0 / S) * sqrt_du * (ev["xy"][:, 1] - ref.xy[:, 1]),
                np.array([(12.0 / S) * (ev["xy"][-1, 0] - ref.xy[-1, 0]), (12.0 / S) * (ev["xy"][-1, 1] - ref.xy[-1, 1])]),
                1.8 * sqrt_du * (ev["theta"] - ref.theta),
                np.array([4.0 * ((ev["theta"][-1] - ev["theta"][0]) - dtheta_ref)]),
                (0.20 / sig_k) * sqrt_du * (ev["kappa_norm"] - ref.kappa_norm),
                np.array([z[-2] / 0.08, z[-1] / 0.03]),
            ]
        )

    lb = (
        [-2 * math.pi]
        + [-3.5] * (2 * n_harmonics)
        + [0.0]
        + [-2.5, -3.5, -5.0]
        + [-3.0, -4.0, -6.0]
        + [0.02, 0.02, -0.25, -0.05]
    )
    ub = (
        [2 * math.pi]
        + [3.5] * (2 * n_harmonics)
        + [1.5]
        + [2.5, 3.5, 5.0]
        + [3.0, 4.0, 6.0]
        + [1.2, 1.2, 0.25, 0.05]
    )
    best_z0 = np.clip(best_z0, np.asarray(lb) + 1e-4, np.asarray(ub) - 1e-4)
    res = least_squares(residual, best_z0, bounds=(lb, ub), method="trf", max_nfev=max_nfev)
    return _unpack(res.x)


def fit_von_mises_loop_train_to_spine(
    ref: OrderedSpine,
    *,
    max_nfev: int = 420,
) -> CompactLoopTrainCurvatureParams:
    """Fit a wobble-free, strictly 2-peak wrapped von Mises loop-train curvature model.

    Each cycle consists of strictly two smooth turnaround peaks (right entry bend at ``vm_phi_r``
    and left turnaround at ``vm_phi_l``), a broad convex arch lobe (``vm_beta_arch <= 2.0`` so it
    cannot form a spurious 3rd peak), and a clean low-curvature bridge baseline. Eliminates the
    spurious 3rd-harmonic bridge oscillations found in unconstrained 4-harmonic Fourier fits.
    """
    u = ref.u
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    S = ref.bbox_diag
    dtheta_ref = float(ref.theta[-1] - ref.theta[0])
    handedness = +1 if dtheta_ref >= 0 else -1

    seg = segment_loops_by_crossings_and_turns(ref.xy, ref.u, ref.theta, ref.kappa_norm, ref.length)
    n_loops = float(max(seg["n_loops"], round(abs(dtheta_ref) / (2.0 * math.pi))))

    if seg["n_loops"] >= 3:
        loops = seg["loops"]
        u_mids = np.array([lp["u_mid"] for lp in loops])
        r_maj = np.array([lp["major_radius"] for lp in loops])
        log_r = np.log(np.maximum(r_maj, 1.0))
        log_r -= float(np.mean(log_r))
        um = u_mids - 0.5
        sp0, *_ = np.linalg.lstsq(np.column_stack([um, um**2, um**3]), log_r, rcond=None)
        total_turns = abs(dtheta_ref) / (2.0 * math.pi)
        extra = max(0.1, total_turns - n_loops)
        entry_f = float(np.clip(extra * 0.5, 0.05, 0.7))
        exit_f = float(np.clip(extra - entry_f, 0.05, 0.7))
    else:
        sp0 = np.zeros(3)
        entry_f, exit_f = 0.25, 0.25

    # Phase-fold reference per-cycle curvature onto [0, 2*pi) to locate the 2 turnaround peaks
    poly0 = sp0[0] * (u - 0.5) + sp0[1] * ((u - 0.5) ** 2) + sp0[2] * ((u - 0.5) ** 3)
    inv_s0 = np.exp(-np.clip(poly0, -1.4, 1.4))
    cyc_raw = _cumtrapz_uniform(inv_s0, du)
    cyc_tot = n_loops + entry_f + exit_f
    cyc0 = cyc_raw / max(float(cyc_raw[-1]), 1e-9) * cyc_tot
    dcyc0 = (inv_s0 / max(float(cyc_raw[-1]), 1e-9)) * cyc_tot
    phi0 = np.mod(2.0 * math.pi * (cyc0 - entry_f), 2.0 * math.pi)
    k_cyc = (handedness * ref.kappa_norm) / np.maximum(dcyc0, 0.5)

    n_bins = 64
    bins = np.linspace(0.0, 2.0 * math.pi, n_bins + 1)
    bin_c = 0.5 * (bins[:-1] + bins[1:])
    prof_k = np.zeros(n_bins)
    for bi in range(n_bins):
        m = (phi0 >= bins[bi]) & (phi0 < bins[bi + 1])
        prof_k[bi] = float(np.median(k_cyc[m])) if np.any(m) else 0.0

    # Find highest peak (peak 1) and highest secondary peak at least 0.45*pi away on the circle
    i1 = int(np.argmax(prof_k))
    p1 = float(bin_c[i1])
    ang_dist = np.abs(np.arctan2(np.sin(bin_c - p1), np.cos(bin_c - p1)))
    far_mask = ang_dist > 0.45 * math.pi
    i2 = int(np.argmax(np.where(far_mask, prof_k, -1e9)))
    p2 = float(bin_c[i2])

    # Set vm_phi_r = 0 by absorbing p1 into phase_offset; delta_phi = wrapped (p2 - p1) in [0.45*pi, 1.55*pi]
    dphi0 = float((p2 - p1) % (2.0 * math.pi))
    if dphi0 < 0.45 * math.pi or dphi0 > 1.55 * math.pi:
        dphi0 = math.pi
    ph_off0 = float(-p1)
    # Place gentle arch lobe midway along the shorter arc between the two bends
    phi_arch0 = 0.5 * dphi0

    # Parameter vector:
    # [0] ph_off, [1] vm_base, [2] vm_c_r, [3] vm_beta_r,
    # [4] vm_c_l, [5] vm_beta_l, [6] dphi_l (vm_phi_l = dphi_l, vm_phi_r = 0.0),
    # [7] vm_c_arch, [8] vm_beta_arch, [9] vm_phi_arch, [10] bridge_offset,
    # [11..13] scale_poly, [14..16] carrier_kappa, [17] entry_f, [18] exit_f, [19] dth, [20] dlogL
    def _unpack(z: np.ndarray) -> CompactLoopTrainCurvatureParams:
        return CompactLoopTrainCurvatureParams(
            x0=float(ref.xy[0, 0]),
            y0=float(ref.xy[0, 1]),
            theta0=float(ref.theta[0]) + float(z[19]),
            length=float(ref.length) * math.exp(float(np.clip(z[20], -0.05, 0.05))),
            n_loops=n_loops,
            handedness=handedness,
            phase_offset=float(z[0]),
            wave_cos=[],
            wave_sin=[],
            bridge_offset=float(z[10]),
            scale_poly=[float(z[11]), float(z[12]), float(z[13])],
            carrier_kappa=[float(z[14]), float(z[15]), float(z[16])],
            entry_frac=float(z[17]),
            exit_frac=float(z[18]),
            wave_kind="von_mises",
            vm_base=float(z[1]),
            vm_c_r=float(z[2]),
            vm_beta_r=float(z[3]),
            vm_phi_r=0.0,
            vm_c_l=float(z[4]),
            vm_beta_l=float(z[5]),
            vm_phi_l=float(z[6]),
            vm_c_arch=float(z[7]),
            vm_beta_arch=float(z[8]),
            vm_phi_arch=float(z[9]),
        )

    z0 = np.array(
        [
            ph_off0,
            0.12,
            2.2,
            6.5,
            2.6,
            7.5,
            dphi0,
            0.25,
            1.1,
            phi_arch0,
            0.05,
            float(np.clip(sp0[0], -2.0, 2.0)),
            float(np.clip(sp0[1], -2.0, 2.0)),
            float(np.clip(sp0[2], -2.0, 2.0)),
            0.0,
            0.0,
            0.0,
            entry_f,
            exit_f,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )

    # Scan phase_offset & dphi_l briefly for global loop registry
    best_z0 = z0.copy()
    best_loss = 1e18
    for ph in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        zc = z0.copy()
        zc[0] = float(ph)
        ev = eval_compact_loop_train(_unpack(zc), n_samples=len(u))
        loss = float(np.mean(np.sum((ev["xy"] - ref.xy) ** 2, axis=1))) / (S**2) + 0.15 * float(
            np.mean((ev["theta"] - ref.theta) ** 2)
        )
        if loss < best_loss:
            best_loss = loss
            best_z0 = zc

    sig_k = max(float(np.sqrt(np.mean(ref.kappa_norm**2))), 1.0)

    def residual(z: np.ndarray) -> np.ndarray:
        pr = _unpack(z)
        ev = eval_compact_loop_train(pr, n_samples=len(u))
        return np.concatenate(
            [
                (10.0 / S) * sqrt_du * (ev["xy"][:, 0] - ref.xy[:, 0]),
                (10.0 / S) * sqrt_du * (ev["xy"][:, 1] - ref.xy[:, 1]),
                np.array([(12.0 / S) * (ev["xy"][-1, 0] - ref.xy[-1, 0]), (12.0 / S) * (ev["xy"][-1, 1] - ref.xy[-1, 1])]),
                1.8 * sqrt_du * (ev["theta"] - ref.theta),
                np.array([4.0 * ((ev["theta"][-1] - ev["theta"][0]) - dtheta_ref)]),
                (0.22 / sig_k) * sqrt_du * (ev["kappa_norm"] - ref.kappa_norm),
                np.array([z[19] / 0.08, z[20] / 0.03]),
            ]
        )

    lb = [
        -2.0 * math.pi,  # ph_off
        0.02,            # vm_base
        0.4,             # vm_c_r
        1.2,             # vm_beta_r
        0.4,             # vm_c_l
        1.2,             # vm_beta_l
        0.45 * math.pi,  # dphi_l (strictly distinct opposite turnaround!)
        0.0,             # vm_c_arch
        0.5,             # vm_beta_arch (broad arch lobe — cannot form a sharp 3rd peak!)
        0.15 * math.pi,  # vm_phi_arch
        0.0,             # bridge_offset
        -2.5, -3.5, -5.0,
        -3.0, -4.0, -6.0,
        0.02, 0.02, -0.25, -0.05,
    ]
    ub = [
        2.0 * math.pi,
        1.5,
        12.0,
        24.0,
        12.0,
        24.0,
        1.55 * math.pi,
        1.4,
        2.0,
        1.85 * math.pi,
        0.35,
        2.5, 3.5, 5.0,
        3.0, 4.0, 6.0,
        1.2, 1.2, 0.25, 0.05,
    ]
    best_z0 = np.clip(best_z0, np.asarray(lb) + 1e-4, np.asarray(ub) - 1e-4)
    res = least_squares(residual, best_z0, bounds=(lb, ub), method="trf", max_nfev=max_nfev)
    return _unpack(res.x)


# ---------------------------------------------------------------------------
# 3. Coordinated Intrinsic Feather Fan Field + Specimen Adaptive Fan Fitting
# ---------------------------------------------------------------------------


@dataclass
class IntrinsicFanFieldParams:
    """Coordinated feather fan parameterized by smooth root curve, launch heading,
    arclength progression, and 2D B-spline intrinsic curvature surface kappa_tilde(u, v).
    """

    n_plumes: int
    root_ctrl_x: list[float]
    root_ctrl_y: list[float]
    theta0_ctrl: list[float]
    length_ctrl: list[float]
    kappa_surface: list[list[float]]  # shape (K_u, K_v)
    k_u: int
    k_v: int
    w_hair: float = 1.0
    w_swell_ctrl: list[float] = field(default_factory=lambda: [6.0, 6.0])
    u_peak: float = 0.36
    sig_l: float = 0.22
    sig_r: float = 0.28
    env_power: float = 1.6
    theta_shade_deg: float = 0.0
    nib_exponent: float = 1.6
    dir_blend: float = 0.35
    asym_base: float = 0.0
    asym_kappa_slope: float = 0.005

    @property
    def n_geometric_params(self) -> int:
        return len(self.root_ctrl_x) * 2 + len(self.theta0_ctrl) + len(self.length_ctrl) + self.k_u * self.k_v

    @property
    def n_width_params(self) -> int:
        return 10 + len(self.w_swell_ctrl)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_geometric_params"] = self.n_geometric_params
        d["n_width_params"] = self.n_width_params
        return d


def _eval_1d_bspline(vals: np.ndarray, coeffs: Sequence[float]) -> np.ndarray:
    c = np.asarray(coeffs, dtype=np.float64)
    K = len(c)
    if K == 1:
        return np.full_like(vals, float(c[0]), dtype=np.float64)
    deg = min(3, K - 1)
    n_in = max(0, K - deg - 1)
    inner = np.linspace(0.0, 1.0, n_in + 2)[1:-1] if n_in > 0 else np.empty(0)
    knots = np.concatenate([np.zeros(deg + 1), inner, np.ones(deg + 1)])
    return BSpline(knots, c, deg, extrapolate=True)(vals)


def _normalize_spine_theta0(sp: OrderedSpine) -> OrderedSpine:
    """Shift unwrapped ``sp.theta`` by an integer multiple of 2*pi so ``theta[0] in [-pi, pi)``."""
    shift = 2.0 * math.pi * round(float(sp.theta[0]) / (2.0 * math.pi))
    if abs(shift) < 1e-9:
        return sp
    return OrderedSpine(
        u=sp.u,
        s=sp.s,
        xy=sp.xy,
        theta=sp.theta - shift,
        kappa=sp.kappa,
        kappa_norm=sp.kappa_norm,
        wl=sp.wl,
        wr=sp.wr,
        length=sp.length,
        segment_breaks_u=sp.segment_breaks_u,
        bridge_gaps_px=sp.bridge_gaps_px,
    )


def extract_oriented_fan_spines(
    doc: DeplumeDocument,
    *,
    n_samples: int = 120,
    smooth_sigma_px: float = 2.5,
    trim_hooks: bool = True,
) -> list[OrderedSpine]:
    """Robustly orient and order all plumes in an isolated feather fan from shared root to tip.

    Trims tiny recovery endpoint hooks (<8px), guarantees ``theta[0] in [-pi, pi)``, and
    consistently orients all plumes by maximizing launch-tangent + curvature-sign coherence
    and root-arc compactness.
    """
    pens = doc.pen_map()
    raw_spines: list[OrderedSpine] = []
    for st in materialize_strokes(doc):
        pen = pens.get(st.pen_id, pens["default"])
        _, pts, _, _, _, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=30)
        xy = np.column_stack([pts.real, pts.imag])
        if trim_hooks:
            xy, hl, hr = _trim_endpoint_recovery_hook(xy, hl, hr, max_trim_px=7.0, kappa_spike_thresh=0.45)
        sp = _resample_polyline_to_ordered_spine(xy, hl, hr, n_samples=n_samples, smooth_sigma_px=smooth_sigma_px)
        sp = _normalize_spine_theta0(sp)
        if sp.length >= 15.0:
            raw_spines.append(sp)
    if len(raw_spines) <= 1:
        return raw_spines

    def _reverse_spine(sp: OrderedSpine) -> OrderedSpine:
        xy = sp.xy[::-1].copy()
        th = np.unwrap(sp.theta[::-1] + math.pi)
        shift = 2.0 * math.pi * round(float(th[0]) / (2.0 * math.pi))
        th = th - shift
        kap = -sp.kappa[::-1].copy()
        return OrderedSpine(
            u=sp.u,
            s=sp.s,
            xy=xy,
            theta=th,
            kappa=kap,
            kappa_norm=kap * sp.length,
            wl=sp.wr[::-1].copy(),
            wr=sp.wl[::-1].copy(),
            length=sp.length,
        )

    # Candidate 1: dominant chord alignment (both signs)
    chords = np.array([sp.xy[-1] - sp.xy[0] for sp in raw_spines])
    ch_unit = chords / np.maximum(np.linalg.norm(chords, axis=1, keepdims=True), 1e-6)
    _, _, vt = np.linalg.svd(ch_unit)
    axis = vt[0]
    cand_c1 = [bool(np.dot(ch_unit[i], axis) < 0) for i in range(len(raw_spines))]
    cand_c2 = [not f for f in cand_c1]

    # Candidate 3 & 4: align all plumes so their start tangents match the dominant start-tangent cluster
    # (critical for strongly J-hooked fans where chord reverses!)
    cand_list = [cand_c1, cand_c2]
    longest_i = int(np.argmax([sp.length for sp in raw_spines]))
    for seed_flip in (False, True):
        # Reference root direction from seed stroke
        sp_seed = _reverse_spine(raw_spines[longest_i]) if seed_flip else raw_spines[longest_i]
        # Prefer endpoint closer to the seed's root curve / consistent tangent
        flips = []
        for sp in raw_spines:
            sp_r = _reverse_spine(sp)
            # Match start tangent & curvature sign to seed
            d_keep = abs(wrap_pi(float(sp.theta[0]) - float(sp_seed.theta[0])))
            d_rev = abs(wrap_pi(float(sp_r.theta[0]) - float(sp_seed.theta[0])))
            flips.append(d_rev < d_keep)
        cand_list.append(flips)

    def _order_and_score(flips: list[bool]) -> tuple[float, list[OrderedSpine]]:
        oriented = [_reverse_spine(sp) if fl else sp for sp, fl in zip(raw_spines, flips)]
        # Order plumes along the perpendicular fan-splay axis (using stroke midpoints, stable across fans!)
        mids = np.array([sp.xy[len(sp.xy) // 2] for sp in oriented])
        ch = np.array([sp.xy[-1] - sp.xy[0] for sp in oriented])
        mean_ch = ch.mean(axis=0)
        mn = float(np.linalg.norm(mean_ch))
        if mn > 1e-6:
            perp = np.array([-mean_ch[1] / mn, mean_ch[0] / mn])
        else:
            _, _, vt_m = np.linalg.svd(mids - mids.mean(axis=0))
            perp = vt_m[0]
        order = np.argsort((mids - mids.mean(axis=0)) @ perp)
        ordered = [oriented[int(i)] for i in order]

        r_ord = np.array([sp.xy[0] for sp in ordered])
        e_ord = np.array([sp.xy[-1] for sp in ordered])
        th0s = np.unwrap([float(sp.theta[0]) for sp in ordered])
        diag = max(float(np.hypot(np.ptp(mids[:, 0]), np.ptp(mids[:, 1]))), 20.0)
        tan_std = float(np.std(th0s))
        tan_step = float(np.mean(np.abs(np.diff(th0s))))
        # Root width vs tip width: genuine fans taper wider from root to tip (or start near a smooth spine)
        root_spread = float(np.sqrt(np.sum(np.var(r_ord, axis=0))))
        tip_spread = float(np.sqrt(np.sum(np.var(e_ord, axis=0))))
        # Also check width profile peak location: genuine calligraphy plumes swell earlier (u_peak ~ 0.35-0.48),
        # so penalize if peak width sits at u > 0.65 across most plumes!
        u_peaks = [float(sp.u[int(np.argmax(sp.w_total))]) for sp in ordered]
        w_peak_pen = max(0.0, float(np.median(u_peaks)) - 0.55) * 3.0
        # Penalize erratic root jumps
        r_path = float(np.sum(np.linalg.norm(np.diff(r_ord, axis=0), axis=1))) / (diag * max(len(ordered) - 1, 1))
        inv_pen = max(0.0, (root_spread - tip_spread) / diag) * 1.8
        cost = 2.5 * tan_step + 1.0 * tan_std + 1.2 * r_path + inv_pen + w_peak_pen
        return cost, ordered

    best_cost = 1e18
    best_ordered = raw_spines
    for fl in cand_list:
        c, ord_sp = _order_and_score(fl)
        if c < best_cost:
            best_cost = c
            best_ordered = ord_sp
    return best_ordered


def fit_fan_specimen_adaptive(
    plumes: Sequence[OrderedSpine],
    *,
    max_coeffs_per_plume: int = 7,
    fixed_style: dict[str, Any] | None = None,
) -> tuple[list[IntrinsicCurvatureCurve], list[dict[str, np.ndarray]], int]:
    """Fit each plume in an intact fan with an individual adaptive signed-curvature curve
    (specimen-specific reconstruction bound) + shared Regime-2 width model."""
    curves: list[IntrinsicCurvatureCurve] = []
    evals: list[dict[str, np.ndarray]] = []
    total_dof = 0
    for p in plumes:
        dth_deg = abs(math.degrees(float(p.theta[-1] - p.theta[0])))
        mc = max(max_coeffs_per_plume, 12 if dth_deg > 140.0 else max_coeffs_per_plume)
        cv, _ = fit_adaptive_curvature_curve(
            p,
            init_interior_knots=[0.33, 0.67],
            max_coeffs=mc,
            knots_per_step=1,
            target_pos_rms_px=1.0,
            target_pos_max_px=3.0,
            target_tan_mae_deg=2.5,
            target_end_err_px=1.5,
            allow_pose_micro_adjust=True,
            reg_lambda1=0.015,
            reg_lambda2=0.008,
            require_exact_crossings=False,
        )
        ev = integrate_intrinsic_curve(cv, n_samples=len(p.u))
        curves.append(cv)
        evals.append(ev)
        total_dof += cv.n_coeffs

    # Separately fit Regime-2 width across all plumes!
    if not plumes:
        raise ValueError("fit_fan_specimen_adaptive requires at least one plume.")
    u = plumes[0].u
    if any(len(p.u) != len(u) for p in plumes):
        raise ValueError("All plumes passed to fit_fan_specimen_adaptive must share a uniform u grid length.")
    w_all = np.concatenate([p.w_total for p in plumes])
    w_hair_0 = float(np.percentile(w_all, 10))
    sw_obs = np.array([max(0.2, float(np.percentile(p.w_total, 95) - w_hair_0)) for p in plumes])
    N = len(plumes)

    if fixed_style is not None:
        up, sl, sr, ep, gam, db = (
            float(fixed_style["u_peak"]),
            float(fixed_style["sig_l"]),
            float(fixed_style["sig_r"]),
            float(fixed_style["env_power"]),
            float(fixed_style["nib_exponent"]),
            float(fixed_style["dir_blend"]),
        )
        env = eval_asym_pressure_envelope(u, up, sl, sr, ep)

        def obj_wf(z: np.ndarray) -> float:
            wh = float(np.clip(z[0], 0.35, 10.0))
            ang = float(z[1])
            sw = np.maximum(0.0, z[2:])
            sq = 0.0
            for i, p in enumerate(plumes):
                resp = eval_pointed_nib_directed(evals[i]["theta"], ang, gam)
                pred = wh + float(sw[i]) * env * ((1.0 - db) + db * resp)
                sq += float(np.mean((pred - p.w_total) ** 2))
            return sq / max(N, 1)

        z0 = np.concatenate([[w_hair_0, math.degrees(float(np.mean([p.theta[0] for p in plumes])))], sw_obs])
        bnds = [(0.35, max(2.0, float(np.percentile(w_all, 50)))), (-360.0, 360.0)] + [
            (0.0, max(5.0, 2.5 * float(np.max(w_all))))
        ] * N
        rw = minimize(obj_wf, z0, method="L-BFGS-B", bounds=bnds)
        wh_opt, ang_opt = float(rw.x[0]), float(rw.x[1])
        sw_opt = np.maximum(0.0, rw.x[2:])
    else:
        def obj_w(z: np.ndarray) -> float:
            wh = float(np.clip(z[0], 0.35, 10.0))
            ang = float(z[1])
            up = float(np.clip(z[2], 0.08, 0.92))
            sl = float(np.clip(z[3], 0.06, 0.65))
            sr = float(np.clip(z[4], 0.06, 0.65))
            ep = float(np.clip(z[5], 0.8, 3.5))
            gam = float(np.clip(z[6], 0.6, 5.0))
            db = float(np.clip(z[7], 0.0, 1.0))
            sw = np.maximum(0.0, z[8:])
            env_l = eval_asym_pressure_envelope(u, up, sl, sr, ep)
            sq = 0.0
            for i, p in enumerate(plumes):
                resp = eval_pointed_nib_directed(evals[i]["theta"], ang, gam)
                pred = wh + float(sw[i]) * env_l * ((1.0 - db) + db * resp)
                sq += float(np.mean((pred - p.w_total) ** 2))
            return sq / max(N, 1)

        z0 = np.concatenate([[w_hair_0, math.degrees(float(np.mean([p.theta[0] for p in plumes]))), 0.36, 0.22, 0.28, 1.6, 1.6, 0.35], sw_obs])
        bnds = [
            (0.35, max(2.0, float(np.percentile(w_all, 50)))),
            (-360.0, 360.0),
            (0.08, 0.92),
            (0.06, 0.65),
            (0.06, 0.65),
            (0.8, 3.5),
            (0.6, 5.0),
            (0.0, 1.0),
        ] + [(0.0, max(5.0, 2.5 * float(np.max(w_all))))] * N
        rw = minimize(obj_w, z0, method="L-BFGS-B", bounds=bnds)
        wh_opt, ang_opt = float(rw.x[0]), float(rw.x[1])
        up, sl, sr, ep, gam, db = [float(v) for v in rw.x[2:8]]
        sw_opt = np.maximum(0.0, rw.x[8:])

    env_fin = eval_asym_pressure_envelope(u, up, sl, sr, ep)
    asym_all = np.concatenate([(p.wl - p.wr) / np.maximum(p.w_total, 0.2) for p in plumes])
    kn_all = np.clip(np.concatenate([g["kappa_norm"] for g in evals]), -20.0, 20.0)
    wt = np.maximum(w_all - float(np.min(w_all)) + 0.5, 0.5)
    a_coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(w_all)), kn_all]) * wt[:, None], asym_all * wt, rcond=None)
    ab, asl = float(np.clip(a_coef[0], -0.30, 0.30)), float(np.clip(a_coef[1], -0.02, 0.02))

    for i, ev in enumerate(evals):
        resp = eval_pointed_nib_directed(ev["theta"], ang_opt, gam)
        w_tot = np.maximum(0.35, wh_opt + float(sw_opt[i]) * env_fin * ((1.0 - db) + db * resp))
        asym = np.clip(ab + asl * np.clip(ev["kappa_norm"], -20.0, 20.0), -0.30, 0.30)
        ev["wl"] = np.maximum(0.18, w_tot * (0.5 + 0.5 * asym))
        ev["wr"] = np.maximum(0.18, w_tot * (0.5 - 0.5 * asym))
        ev["w_total"] = ev["wl"] + ev["wr"]

    return curves, evals, total_dof


def eval_intrinsic_fan_field(
    params: IntrinsicFanFieldParams,
    n_samples: int = 120,
) -> list[dict[str, np.ndarray]]:
    """Evaluate all ``n_plumes`` trajectories and separately fitted widths from ``IntrinsicFanFieldParams``."""
    N = max(1, int(params.n_plumes))
    v_vals = np.linspace(0.0, 1.0, N) if N > 1 else np.array([0.5])
    u = np.linspace(0.0, 1.0, max(16, int(n_samples)))
    du = float(u[1] - u[0])

    rx = _eval_1d_bspline(v_vals, params.root_ctrl_x)
    ry = _eval_1d_bspline(v_vals, params.root_ctrl_y)
    th0s = _eval_1d_bspline(v_vals, params.theta0_ctrl)
    lens = np.maximum(10.0, _eval_1d_bspline(v_vals, params.length_ctrl))
    swells = np.maximum(0.0, _eval_1d_bspline(v_vals, params.w_swell_ctrl))

    deg_u = min(3, params.k_u - 1)
    in_u = np.linspace(0.0, 1.0, max(0, params.k_u - deg_u - 1) + 2)[1:-1] if params.k_u > deg_u + 1 else []
    _, B_u, I_u, _, _ = _build_bspline_matrices(u, in_u, degree=deg_u)

    deg_v = min(3, params.k_v - 1)
    in_v = np.linspace(0.0, 1.0, max(0, params.k_v - deg_v - 1) + 2)[1:-1] if params.k_v > deg_v + 1 else []
    _, B_v, _, _, _ = _build_bspline_matrices(v_vals, in_v, degree=deg_v)

    C = np.asarray(params.kappa_surface, dtype=np.float64)
    env_u = eval_asym_pressure_envelope(u, params.u_peak, params.sig_l, params.sig_r, params.env_power)

    out: list[dict[str, np.ndarray]] = []
    for i in range(N):
        c_u = C @ B_v[i]
        kn = B_u @ c_u
        th = float(th0s[i]) + I_u @ c_u
        L = float(lens[i])
        x = float(rx[i]) + L * _cumtrapz_uniform(np.cos(th), du)
        y = float(ry[i]) + L * _cumtrapz_uniform(np.sin(th), du)

        resp = eval_pointed_nib_directed(th, params.theta_shade_deg, params.nib_exponent)
        blend = float(np.clip(params.dir_blend, 0.0, 1.0))
        w_tot = np.maximum(0.35, float(params.w_hair) + float(swells[i]) * env_u * ((1.0 - blend) + blend * resp))
        asym = np.clip(float(params.asym_base) + float(params.asym_kappa_slope) * np.clip(kn, -20.0, 20.0), -0.30, 0.30)
        wl = np.maximum(0.18, w_tot * (0.5 + 0.5 * asym))
        wr = np.maximum(0.18, w_tot * (0.5 - 0.5 * asym))

        out.append(
            {
                "u": u,
                "s": u * L,
                "xy": np.column_stack([x, y]),
                "theta": th,
                "kappa_norm": kn,
                "kappa": kn / max(L, 1e-6),
                "wl": wl,
                "wr": wr,
                "w_total": wl + wr,
            }
        )
    return out


def fit_intrinsic_fan_field(
    plumes: Sequence[OrderedSpine],
    *,
    k_u: int = 4,
    k_v: int = 3,
    k_root: int = 4,
    reg_lambda: float = 0.03,
    fixed_style: dict[str, Any] | None = None,
) -> tuple[IntrinsicFanFieldParams, list[dict[str, np.ndarray]]]:
    """Fit a coordinated ``IntrinsicFanFieldParams`` directly to oriented ordered plumes."""
    N = len(plumes)
    if N == 0:
        raise ValueError("fit_intrinsic_fan_field requires at least one plume.")
    v_vals = np.linspace(0.0, 1.0, N) if N > 1 else np.array([0.5])
    u = plumes[0].u
    if any(len(p.u) != len(u) for p in plumes):
        raise ValueError("All plumes passed to fit_intrinsic_fan_field must share a uniform u grid length.")
    du = float(u[1] - u[0])
    sqrt_du = math.sqrt(du)
    K_u = max(2, int(k_u))
    K_v = max(1, min(int(k_v), N))
    K_r = max(2, min(int(k_root), N))

    deg_u = min(3, K_u - 1)
    in_u = np.linspace(0.0, 1.0, max(0, K_u - deg_u - 1) + 2)[1:-1] if K_u > deg_u + 1 else []
    _, B_u, I_u, D1_u, _ = _build_bspline_matrices(u, in_u, degree=deg_u)

    deg_v = min(3, K_v - 1)
    in_v = np.linspace(0.0, 1.0, max(0, K_v - deg_v - 1) + 2)[1:-1] if K_v > deg_v + 1 else []
    _, B_v, _, _, _ = _build_bspline_matrices(v_vals, in_v, degree=deg_v)

    deg_r = min(3, K_r - 1)
    in_r = np.linspace(0.0, 1.0, max(0, K_r - deg_r - 1) + 2)[1:-1] if K_r > deg_r + 1 else []
    _, B_r, _, _, _ = _build_bspline_matrices(v_vals, in_r, degree=deg_r)

    rx_obs = np.array([p.xy[0, 0] for p in plumes])
    ry_obs = np.array([p.xy[0, 1] for p in plumes])
    # Wrap all theta[0] cleanly before unwrapping!
    th0_obs = np.unwrap([wrap_pi(float(p.theta[0])) for p in plumes])
    L_obs = np.array([p.length for p in plumes])

    c_rx, *_ = np.linalg.lstsq(B_r, rx_obs, rcond=None)
    c_ry, *_ = np.linalg.lstsq(B_r, ry_obs, rcond=None)
    c_th0, *_ = np.linalg.lstsq(B_r, th0_obs, rcond=None)
    c_L, *_ = np.linalg.lstsq(B_r, L_obs, rcond=None)

    rx_fit = B_r @ c_rx
    ry_fit = B_r @ c_ry
    L_fit = np.maximum(15.0, B_r @ c_L)

    C_init = np.zeros((K_u, K_v), dtype=np.float64)
    per_plume_c = np.zeros((N, K_u), dtype=np.float64)
    for i, p in enumerate(plumes):
        th_rel = p.theta - p.theta[0]
        A = np.vstack([2.0 * I_u * sqrt_du, 0.2 * B_u * sqrt_du, 0.08 * D1_u * sqrt_du])
        b = np.concatenate([2.0 * th_rel * sqrt_du, 0.2 * p.kappa_norm * sqrt_du, np.zeros(len(u))])
        per_plume_c[i], *_ = np.linalg.lstsq(A, b, rcond=None)
    for a in range(K_u):
        C_init[a], *_ = np.linalg.lstsq(B_v, per_plume_c[:, a], rcond=None)

    all_xy = np.vstack([p.xy for p in plumes])
    S = max(float(np.hypot(np.ptp(all_xy[:, 0]), np.ptp(all_xy[:, 1]))), 25.0)
    th_refs = [p.theta - p.theta[0] + th0_obs[i] for i, p in enumerate(plumes)]

    z0 = np.concatenate([c_th0, C_init.ravel()])

    def residual(z: np.ndarray) -> np.ndarray:
        cth = z[:K_r]
        C = z[K_r:].reshape((K_u, K_v))
        th0s = B_r @ cth
        parts: list[np.ndarray] = []
        for i, p in enumerate(plumes):
            c_u = C @ B_v[i]
            th = float(th0s[i]) + I_u @ c_u
            L = float(L_fit[i])
            x = float(rx_fit[i]) + L * _cumtrapz_uniform(np.cos(th), du)
            y = float(ry_fit[i]) + L * _cumtrapz_uniform(np.sin(th), du)
            parts.append((8.0 / S) * sqrt_du * (x - p.xy[:, 0]))
            parts.append((8.0 / S) * sqrt_du * (y - p.xy[:, 1]))
            parts.append(np.array([(6.0 / S) * (x[-1] - p.xy[-1, 0]), (6.0 / S) * (y[-1] - p.xy[-1, 1])]))
            parts.append(1.2 * sqrt_du * (th - th_refs[i]))
            parts.append(reg_lambda * sqrt_du * (D1_u @ c_u))
        if K_v > 1:
            parts.append(0.12 * np.diff(C, axis=1).ravel())
        return np.concatenate(parts)

    res = least_squares(residual, z0, method="trf", max_nfev=180)
    c_th0_opt = res.x[:K_r]
    C_opt = res.x[K_r:].reshape((K_u, K_v))

    tmp_params = IntrinsicFanFieldParams(
        n_plumes=N,
        root_ctrl_x=[round(float(v), 4) for v in c_rx],
        root_ctrl_y=[round(float(v), 4) for v in c_ry],
        theta0_ctrl=[round(float(v), 5) for v in c_th0_opt],
        length_ctrl=[round(float(v), 4) for v in c_L],
        kappa_surface=[[round(float(val), 5) for val in row] for row in C_opt],
        k_u=K_u,
        k_v=K_v,
    )
    geom_eval = eval_intrinsic_fan_field(tmp_params, n_samples=len(u))

    w_all = np.concatenate([p.w_total for p in plumes])
    w_hair_0 = float(np.percentile(w_all, 10))
    sw_obs = np.array([max(0.2, float(np.percentile(p.w_total, 95) - w_hair_0)) for p in plumes])
    c_sw0, *_ = np.linalg.lstsq(B_r, sw_obs, rcond=None)
    c_sw0 = np.maximum(0.2, c_sw0)

    if fixed_style is not None:
        up_opt = float(fixed_style.get("u_peak", 0.36))
        sl_opt = float(fixed_style.get("sig_l", 0.22))
        sr_opt = float(fixed_style.get("sig_r", 0.28))
        ep_opt = float(fixed_style.get("env_power", 1.6))
        db_opt = float(fixed_style.get("dir_blend", 0.35))
        gam_opt = float(fixed_style.get("nib_exponent", 1.6))
        env_fix = eval_asym_pressure_envelope(u, up_opt, sl_opt, sr_opt, ep_opt)

        def obj_w_fixed(z: np.ndarray) -> float:
            wh = float(np.clip(z[0], 0.35, 10.0))
            ang = float(z[1])
            sw = np.maximum(0.0, B_r @ z[2:])
            sq = 0.0
            for i, p in enumerate(plumes):
                resp = eval_pointed_nib_directed(geom_eval[i]["theta"], ang, gam_opt)
                pred = wh + float(sw[i]) * env_fix * ((1.0 - db_opt) + db_opt * resp)
                sq += float(np.mean((pred - p.w_total) ** 2))
            return sq / max(N, 1)

        zw0 = np.concatenate([[w_hair_0, math.degrees(float(np.mean(th0_obs)))], c_sw0])
        bnds = [(0.35, max(2.0, float(np.percentile(w_all, 50)))), (-360.0, 360.0)] + [
            (0.0, max(5.0, 2.5 * float(np.max(w_all))))
        ] * K_r
        rw = minimize(obj_w_fixed, zw0, method="L-BFGS-B", bounds=bnds)
        wh_opt = float(rw.x[0])
        ang_opt = ((float(rw.x[1]) + 180.0) % 360.0) - 180.0
        sw_opt = [round(float(v), 4) for v in np.maximum(0.0, rw.x[2:])]
    else:
        def obj_w(z: np.ndarray) -> float:
            wh = float(np.clip(z[0], 0.35, 10.0))
            ang = float(z[1])
            up = float(np.clip(z[2], 0.08, 0.92))
            sl = float(np.clip(z[3], 0.06, 0.65))
            sr = float(np.clip(z[4], 0.06, 0.65))
            ep = float(np.clip(z[5], 0.8, 3.5))
            gam = float(np.clip(z[6], 0.6, 5.0))
            db = float(np.clip(z[7], 0.0, 1.0))
            sw = np.maximum(0.0, B_r @ z[8:])
            env = eval_asym_pressure_envelope(u, up, sl, sr, ep)
            sq = 0.0
            for i, p in enumerate(plumes):
                resp = eval_pointed_nib_directed(geom_eval[i]["theta"], ang, gam)
                pred = wh + float(sw[i]) * env * ((1.0 - db) + db * resp)
                sq += float(np.mean((pred - p.w_total) ** 2))
            return sq / max(N, 1)

        zw0 = np.concatenate([[w_hair_0, math.degrees(float(np.mean(th0_obs))), 0.36, 0.22, 0.28, 1.6, 1.6, 0.35], c_sw0])
        bnds = [
            (0.35, max(2.0, float(np.percentile(w_all, 50)))),
            (-360.0, 360.0),
            (0.08, 0.92),
            (0.06, 0.65),
            (0.06, 0.65),
            (0.8, 3.5),
            (0.6, 5.0),
            (0.0, 1.0),
        ] + [(0.0, max(5.0, 2.5 * float(np.max(w_all))))] * K_r
        rw = minimize(obj_w, zw0, method="L-BFGS-B", bounds=bnds)
        wh_opt = float(rw.x[0])
        ang_opt = ((float(rw.x[1]) + 180.0) % 360.0) - 180.0
        up_opt, sl_opt, sr_opt, ep_opt, gam_opt, db_opt = [float(v) for v in rw.x[2:8]]
        sw_opt = [round(float(v), 4) for v in np.maximum(0.0, rw.x[8:])]

    asym_all = np.concatenate([(p.wl - p.wr) / np.maximum(p.w_total, 0.2) for p in plumes])
    kn_all = np.clip(np.concatenate([g["kappa_norm"] for g in geom_eval]), -20.0, 20.0)
    wt = np.maximum(w_all - float(np.min(w_all)) + 0.5, 0.5)
    a_coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(w_all)), kn_all]) * wt[:, None], asym_all * wt, rcond=None)

    params = IntrinsicFanFieldParams(
        n_plumes=N,
        root_ctrl_x=[round(float(v), 4) for v in c_rx],
        root_ctrl_y=[round(float(v), 4) for v in c_ry],
        theta0_ctrl=[round(float(v), 5) for v in c_th0_opt],
        length_ctrl=[round(float(v), 4) for v in c_L],
        kappa_surface=[[round(float(val), 5) for val in row] for row in C_opt],
        k_u=K_u,
        k_v=K_v,
        w_hair=round(wh_opt, 4),
        w_swell_ctrl=sw_opt,
        u_peak=round(up_opt, 4),
        sig_l=round(sl_opt, 4),
        sig_r=round(sr_opt, 4),
        env_power=round(ep_opt, 4),
        theta_shade_deg=round(ang_opt, 3),
        nib_exponent=round(gam_opt, 4),
        dir_blend=round(db_opt, 4),
        asym_base=round(float(np.clip(a_coef[0], -0.30, 0.30)), 5),
        asym_kappa_slope=round(float(np.clip(a_coef[1], -0.02, 0.02)), 6),
    )
    final_eval = eval_intrinsic_fan_field(params, n_samples=len(u))
    return params, final_eval


def fan_evals_to_document(
    curves: Sequence[IntrinsicCurvatureCurve],
    evals: Sequence[dict[str, np.ndarray]],
    canvas: CanvasSpec,
    *,
    pen: PenSpec | None = None,
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Convert per-plume ``IntrinsicCurvatureCurve`` + width evals to an editable ``DeplumeDocument``."""
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    strokes = [
        intrinsic_curve_to_stroke_spec(
            cv,
            wl=ev["wl"],
            wr=ev["wr"],
            stroke_id=f"plume_{i:02d}",
            pen_id=pen_obj.id,
            n_eval=len(ev["u"]),
            max_hobby_knots=16,
            target_hobby_err_px=0.35,
        )
        for i, (cv, ev) in enumerate(zip(curves, evals))
    ]
    return DeplumeDocument(canvas=canvas, pens=[pen_obj], strokes=strokes, metadata=metadata or {})


def fan_field_to_document(
    params: IntrinsicFanFieldParams,
    canvas: CanvasSpec,
    *,
    pen: PenSpec | None = None,
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Convert an ``IntrinsicFanFieldParams`` into an editable multi-stroke ``DeplumeDocument``."""
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    evals = eval_intrinsic_fan_field(params, n_samples=160)
    deg_u = min(3, params.k_u - 1)
    in_u = [float(t) for t in np.linspace(0.0, 1.0, max(0, params.k_u - deg_u - 1) + 2)[1:-1]] if params.k_u > deg_u + 1 else []
    N = max(1, int(params.n_plumes))
    v_vals = np.linspace(0.0, 1.0, N) if N > 1 else np.array([0.5])
    deg_v = min(3, params.k_v - 1)
    in_v = np.linspace(0.0, 1.0, max(0, params.k_v - deg_v - 1) + 2)[1:-1] if params.k_v > deg_v + 1 else []
    _, B_v, _, _, _ = _build_bspline_matrices(v_vals, in_v, degree=deg_v)
    C = np.asarray(params.kappa_surface, dtype=np.float64)

    curves = [
        IntrinsicCurvatureCurve(
            x0=float(ev["xy"][0, 0]),
            y0=float(ev["xy"][0, 1]),
            theta0=float(ev["theta"][0]),
            length=float(ev["s"][-1]),
            interior_knots=in_u,
            coeffs=(C @ B_v[i]).tolist(),
            degree=deg_u,
        )
        for i, ev in enumerate(evals)
    ]
    return fan_evals_to_document(curves, evals, canvas, pen=pen_obj, metadata=metadata)


def evaluate_fan_field_fit(
    plumes: Sequence[OrderedSpine],
    evals: Sequence[dict[str, np.ndarray]],
    *,
    target_doc: DeplumeDocument | None = None,
    cand_doc: DeplumeDocument | None = None,
    n_dof: int = 0,
) -> dict[str, Any]:
    """Evaluate ordered plume-by-plume trajectory, tangent, curvature, and width errors for a fan."""
    pos_errs, tan_errs, kn_errs, end_errs, w_errs, w_sq, w_ref_all = [], [], [], [], [], [], []
    for p, ev in zip(plumes, evals):
        u = p.u
        fx = np.interp(u, ev["u"], ev["xy"][:, 0])
        fy = np.interp(u, ev["u"], ev["xy"][:, 1])
        fth = np.interp(u, ev["u"], ev["theta"])
        fkn = np.interp(u, ev["u"], ev["kappa_norm"])
        fw = np.interp(u, ev["u"], ev["w_total"])

        pe = np.hypot(fx - p.xy[:, 0], fy - p.xy[:, 1])
        shift = round(float(np.mean(fth - p.theta)) / (2.0 * math.pi)) * 2.0 * math.pi
        te = np.degrees(np.abs((fth - shift) - p.theta))
        pos_errs.append(pe)
        tan_errs.append(te)
        kn_errs.append(np.abs(fkn - p.kappa_norm))
        end_errs.append(float(pe[-1]))
        w_errs.append(np.abs(fw - p.w_total))
        w_sq.append((fw - p.w_total) ** 2)
        w_ref_all.append(p.w_total)

    pe_all = np.concatenate(pos_errs)
    te_all = np.concatenate(tan_errs)
    ke_all = np.concatenate(kn_errs)
    we_all = np.concatenate(w_errs)
    w_ref_cat = np.concatenate(w_ref_all)
    w_var = float(np.var(w_ref_cat))
    w_r2 = float(1.0 - float(np.mean(np.concatenate(w_sq))) / max(w_var, 1e-6)) if w_var > 1e-4 else 0.0

    out: dict[str, Any] = {
        "n_plumes": len(plumes),
        "n_dof": int(n_dof),
        "ordered_pos_rms_px": round(float(np.sqrt(np.mean(pe_all**2))), 3),
        "ordered_pos_mean_px": round(float(np.mean(pe_all)), 3),
        "ordered_pos_p95_px": round(float(np.percentile(pe_all, 95)), 3),
        "end_err_mean_px": round(float(np.mean(end_errs)), 3),
        "ordered_tangent_mae_deg": round(float(np.mean(te_all)), 3),
        "kappa_norm_mae": round(float(np.mean(ke_all)), 3),
        "width_mae_px": round(float(np.mean(we_all)), 3),
        "width_r2": round(w_r2, 4),
    }
    if target_doc is not None and cand_doc is not None:
        ra = render_document_alpha(target_doc)
        ca = render_document_alpha(cand_doc)
        rm = compare_alphas(ra, ca)
        out["soft_iou"] = round(float(rm["soft_iou"]), 4)
        out["bd_mean_px"] = round(float(rm["bd_mean_px"]), 3)
    return out


def compact_eval_to_document(
    ev: dict[str, np.ndarray],
    canvas: CanvasSpec,
    *,
    wl: np.ndarray | None = None,
    wr: np.ndarray | None = None,
    pen: PenSpec | None = None,
    stroke_id: str = "s000",
    max_hobby_knots: int = 80,
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Convert any integrated trajectory evaluation dict into an editable continuous Hobby ``DeplumeDocument``."""
    u = ev["u"]
    xy = ev["xy"]
    kn = ev["kappa_norm"]
    th = ev["theta"]
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.4, max_width=16.0, nib_angle_deg=55.0)
    cand_u = [0.0, 1.0]
    cand_u += [e["u"] for e in detect_turning_extrema(u, kn, prominence_frac=0.08, min_u_sep=0.012)]
    cand_u += detect_inflections(u, kn, min_amp_frac=0.05, min_u_sep=0.012)
    cand_u.sort()
    knot_u: list[float] = [0.0]
    for uv in cand_u:
        if 0.010 <= uv <= 0.990 and (uv - knot_u[-1]) >= 0.010:
            knot_u.append(float(uv))
    knot_u.append(1.0)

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
        ks = [KnotSpec(x=float(xy[i, 0]), y=float(xy[i, 1])) for i in idx]
        segs = solve_hobby_spline(ks, closed=False)
        pts_h, _, _ = sample_spine_uniform(segs, n_samples=len(u))
        h_xy = np.column_stack([pts_h.real, pts_h.imag])
        seg_h = np.hypot(np.diff(h_xy[:, 0]), np.diff(h_xy[:, 1]))
        uh = np.concatenate([[0.0], np.cumsum(seg_h)])
        uh = uh / max(float(uh[-1]), 1e-9)
        err = np.hypot(np.interp(u, uh, h_xy[:, 0]) - xy[:, 0], np.interp(u, uh, h_xy[:, 1]) - xy[:, 1])
        if float(np.max(err)) <= 0.40:
            break
        wu = float(u[int(np.argmax(err))])
        if all(abs(wu - t) >= 0.007 for t in knot_u):
            knot_u.append(wu)
            knot_u.sort()
        else:
            break

    idx = np.clip(np.searchsorted(u, knot_u), 0, len(u) - 1)
    knots = [KnotSpec(x=round(float(xy[i, 0]), 3), y=round(float(xy[i, 1]), 3)) for i in idx]
    if wl is not None and wr is not None:
        n_w = min(96, max(36, len(knot_u) * 2))
        uq = np.linspace(0.0, 1.0, n_w)
        u_w = np.linspace(0.0, 1.0, len(wl))
        width_profile = [
            WidthSample(
                u=round(float(uv), 5),
                wl=round(float(max(0.18, l)), 4),
                wr=round(float(max(0.18, r)), 4),
            )
            for uv, l, r in zip(uq, np.interp(uq, u_w, wl), np.interp(uq, u_w, wr))
        ]
    else:
        width_profile = build_width_profile_from_arrays(u, np.full_like(u, 1.8), kn, n_samples=24)

    st = StrokeSpec(
        id=stroke_id,
        pen_id=pen_obj.id,
        knots=knots,
        closed=False,
        width_profile=width_profile,
        start_terminal=TerminalSpec(kind="taper", taper_fraction=0.04, tip_radius=0.15),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.04, tip_radius=0.15),
    )
    return DeplumeDocument(canvas=canvas, pens=[pen_obj], strokes=[st], metadata=metadata or {})


def compact_whorl_to_spine_spec(
    params: CompactWhorlCurvatureParams,
    *,
    scale: float = 1.0,
    sample_density_per_turn: int = 180,
) -> IntrinsicSpineSpec:
    """Convert ``CompactWhorlCurvatureParams`` directly into a first-class ``IntrinsicSpineSpec``."""
    return IntrinsicSpineSpec(
        kind="compact_whorl",
        x0=round(float(params.x0), 4),
        y0=round(float(params.y0), 4),
        theta0_rad=round(float(params.theta0), 6),
        length=round(float(params.length), 4),
        scale=round(float(scale), 6),
        handedness=int(params.handedness),
        a0=round(float(params.a0), 6),
        a1=round(float(params.a1), 6),
        a2=round(float(params.a2), 6),
        amp1_0=round(float(params.amp1_0), 6),
        amp1_1=round(float(params.amp1_1), 6),
        phi1=round(float(params.phi1), 6),
        amp2_0=round(float(params.amp2_0), 6),
        amp2_1=round(float(params.amp2_1), 6),
        phi2=round(float(params.phi2), 6),
        omega2=round(float(params.omega2), 6),
        inf_bias=round(float(params.inf_bias), 6),
        u_inf=round(float(params.u_inf), 6),
        sample_density_per_turn=int(sample_density_per_turn),
    )


def compact_loop_train_to_spine_spec(
    params: CompactLoopTrainCurvatureParams,
    *,
    scale: float = 1.0,
    sample_density_per_turn: int = 180,
) -> IntrinsicSpineSpec:
    """Convert ``CompactLoopTrainCurvatureParams`` directly into a first-class ``IntrinsicSpineSpec``."""
    return IntrinsicSpineSpec(
        kind="compact_loop_train",
        x0=round(float(params.x0), 4),
        y0=round(float(params.y0), 4),
        theta0_rad=round(float(params.theta0), 6),
        length=round(float(params.length), 4),
        scale=round(float(scale), 6),
        handedness=int(params.handedness),
        n_loops=round(float(params.n_loops), 4),
        phase_offset=round(float(params.phase_offset), 6),
        wave_kind="von_mises" if params.wave_kind == "von_mises" else "fourier_log",
        wave_cos=[round(float(v), 6) for v in params.wave_cos],
        wave_sin=[round(float(v), 6) for v in params.wave_sin],
        vm_base=round(float(params.vm_base), 6),
        vm_c_r=round(float(params.vm_c_r), 6),
        vm_beta_r=round(float(params.vm_beta_r), 6),
        vm_phi_r=round(float(params.vm_phi_r), 6),
        vm_c_l=round(float(params.vm_c_l), 6),
        vm_beta_l=round(float(params.vm_beta_l), 6),
        vm_phi_l=round(float(params.vm_phi_l), 6),
        vm_c_arch=round(float(params.vm_c_arch), 6),
        vm_beta_arch=round(float(params.vm_beta_arch), 6),
        vm_phi_arch=round(float(params.vm_phi_arch), 6),
        bridge_offset=round(float(params.bridge_offset), 6),
        scale_poly=[round(float(v), 6) for v in params.scale_poly],
        carrier_kappa=[round(float(v), 6) for v in params.carrier_kappa],
        entry_frac=round(float(params.entry_frac), 6),
        exit_frac=round(float(params.exit_frac), 6),
        sample_density_per_turn=int(sample_density_per_turn),
    )


def compact_whorl_to_document(
    params: CompactWhorlCurvatureParams,
    canvas: CanvasSpec,
    *,
    width_model: SeparateWidthModel | ContinuousWidthSpec | None = None,
    scale: float = 1.0,
    pen: PenSpec | None = None,
    stroke_id: str = "whorl",
    terminal_length: float = 0.03,
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Materialize ``CompactWhorlCurvatureParams`` as a first-class editable intrinsic ``DeplumeDocument``."""
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    c_width = (
        width_model
        if isinstance(width_model, ContinuousWidthSpec)
        else (separate_width_model_to_spec(width_model) if isinstance(width_model, SeparateWidthModel) else ContinuousWidthSpec(regime="hairline", w_hair=1.4))
    )
    st = StrokeSpec(
        id=stroke_id,
        pen_id=pen_obj.id,
        intrinsic_spine=compact_whorl_to_spine_spec(params, scale=scale),
        continuous_width=c_width,
        closed=False,
        start_terminal=TerminalSpec(kind="taper", taper_fraction=terminal_length, tip_radius=0.15),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=terminal_length, tip_radius=0.15),
    )
    return DeplumeDocument(canvas=canvas, pens=[pen_obj], strokes=[st], metadata=metadata or {})


def compact_loop_train_to_document(
    params: CompactLoopTrainCurvatureParams,
    canvas: CanvasSpec,
    *,
    width_model: SeparateWidthModel | ContinuousWidthSpec | None = None,
    scale: float = 1.0,
    pen: PenSpec | None = None,
    stroke_id: str = "loop_train",
    terminal_length: float = 0.02,
    metadata: dict[str, Any] | None = None,
) -> DeplumeDocument:
    """Materialize ``CompactLoopTrainCurvatureParams`` as a first-class editable intrinsic ``DeplumeDocument``."""
    pen_obj = pen or PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    c_width = (
        width_model
        if isinstance(width_model, ContinuousWidthSpec)
        else (separate_width_model_to_spec(width_model) if isinstance(width_model, SeparateWidthModel) else ContinuousWidthSpec(regime="hairline", w_hair=1.2))
    )
    st = StrokeSpec(
        id=stroke_id,
        pen_id=pen_obj.id,
        intrinsic_spine=compact_loop_train_to_spine_spec(params, scale=scale),
        continuous_width=c_width,
        closed=False,
        start_terminal=TerminalSpec(kind="taper", taper_fraction=terminal_length, tip_radius=0.15),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=terminal_length, tip_radius=0.15),
    )
    return DeplumeDocument(canvas=canvas, pens=[pen_obj], strokes=[st], metadata=metadata or {})
