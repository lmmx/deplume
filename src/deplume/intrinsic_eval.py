"""Zero-dependency leaf evaluator for first-class ``IntrinsicSpineSpec`` and ``ContinuousWidthSpec``.

Keeps ``stroke.py`` free of circular imports while providing exact high-resolution
integration of all three intrinsic spine kinds (``bspline_kappa``, ``compact_whorl``,
``compact_loop_train`` — including the wobble-free 2-peak wrapped von Mises loop waveform)
and exact continuous variable-width evaluation with analytic arc-length derivatives.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.interpolate import BSpline

from .schema import ContinuousWidthSpec, IntrinsicSpineSpec


def _cumtrapz_uniform(vals: np.ndarray, du: float) -> np.ndarray:
    out = np.zeros_like(vals, dtype=np.float64)
    if len(vals) > 1:
        out[1:] = np.cumsum(0.5 * (vals[:-1] + vals[1:]), axis=0) * du
    return out


def eval_von_mises_loop_waveform(
    phi: np.ndarray,
    *,
    vm_base: float,
    vm_c_r: float,
    vm_beta_r: float,
    vm_phi_r: float,
    vm_c_l: float,
    vm_beta_l: float,
    vm_phi_l: float,
    vm_c_arch: float,
    vm_beta_arch: float,
    vm_phi_arch: float,
    bridge_offset: float = 0.0,
) -> np.ndarray:
    """Evaluate a wobble-free, C^inf, 2*pi-mean-locked 2-peak wrapped von Mises loop curvature waveform.

    Has strictly two turnaround peaks (right entry bend at ``vm_phi_r`` and left turnaround
    at ``vm_phi_l``) plus a smooth convex arch lobe (``vm_c_arch``) and clean low-curvature
    bridge baseline (``vm_base - bridge_offset``). By construction, cannot introduce spurious
    3rd-harmonic transition oscillations or flat-spot kinks inside the diagonal bridge.
    """
    grid = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)

    def _raw(ang: np.ndarray) -> np.ndarray:
        peak_r = max(0.0, float(vm_c_r)) * np.exp(max(0.2, float(vm_beta_r)) * (np.cos(ang - float(vm_phi_r)) - 1.0))
        peak_l = max(0.0, float(vm_c_l)) * np.exp(max(0.2, float(vm_beta_l)) * (np.cos(ang - float(vm_phi_l)) - 1.0))
        arch = max(0.0, float(vm_c_arch)) * np.exp(max(0.2, float(vm_beta_arch)) * (np.cos(ang - float(vm_phi_arch)) - 1.0))
        return max(0.0, float(vm_base)) + peak_r + peak_l + arch - max(0.0, float(bridge_offset))

    raw_grid = _raw(grid)
    mean_raw = float(np.mean(raw_grid))
    if mean_raw < 0.05:
        shift = 0.05 - mean_raw
        raw_vals = _raw(phi) + shift
        mean_raw = 0.05
    else:
        raw_vals = _raw(phi)
    return (2.0 * math.pi / mean_raw) * raw_vals


def _eval_fourier_log_loop_waveform(
    phi: np.ndarray,
    wave_cos: Sequence[float],
    wave_sin: Sequence[float],
    bridge_offset: float,
) -> np.ndarray:
    grid = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)

    def _raw(ang: np.ndarray) -> np.ndarray:
        arg = np.zeros_like(ang, dtype=np.float64)
        for m, (cm, sm) in enumerate(zip(wave_cos, wave_sin), start=1):
            arg = arg + float(cm) * np.cos(m * ang) + float(sm) * np.sin(m * ang)
        return np.exp(np.clip(arg, -4.5, 4.5)) - max(0.0, float(bridge_offset))

    raw_grid = _raw(grid)
    mean_raw = float(np.mean(raw_grid))
    if mean_raw < 0.05:
        shift = 0.05 - mean_raw
        raw_vals = _raw(phi) + shift
        mean_raw = 0.05
    else:
        raw_vals = _raw(phi)
    return (2.0 * math.pi / mean_raw) * raw_vals


def evaluate_intrinsic_spine_spec(
    spec: IntrinsicSpineSpec,
    *,
    n_samples: int | None = None,
) -> dict[str, np.ndarray]:
    """Integrate a first-class ``IntrinsicSpineSpec`` at high resolution with exact kinematics.

    Returns ``dict`` with keys ``u, s, xy, c, T, theta, kappa, kappa_norm``.
    """
    if not all(
        math.isfinite(float(v))
        for v in (spec.x0, spec.y0, spec.theta0_rad, spec.length, spec.scale)
    ):
        raise ValueError("IntrinsicSpineSpec pose/length/scale parameters must be finite.")
    L_eff = max(float(spec.length) * float(spec.scale), 1e-4)
    dens = max(64, int(spec.sample_density_per_turn))
    n_req = max(2, int(n_samples)) if n_samples is not None else None

    if spec.kind == "bspline_kappa":
        deg = int(spec.degree)
        if deg < 0:
            raise ValueError(f"IntrinsicSpineSpec degree must be >= 0, got {deg}.")
        c_vec = np.asarray(spec.coeffs, dtype=np.float64)
        if c_vec.ndim != 1 or len(c_vec) < deg + 1:
            raise ValueError(
                f"bspline_kappa requires at least degree + 1 = {deg + 1} coefficients, got {len(c_vec)}."
            )
        if not np.all(np.isfinite(c_vec)):
            raise ValueError("IntrinsicSpineSpec.coeffs must all be finite.")
        inner = np.asarray(
            sorted(float(t) for t in spec.interior_knots if 1e-6 < float(t) < 1.0 - 1e-6),
            dtype=np.float64,
        )
        expected_coeffs = len(inner) + deg + 1
        if len(c_vec) != expected_coeffs:
            raise ValueError(
                f"bspline_kappa coefficient count ({len(c_vec)}) must equal "
                f"len(interior_knots) + degree + 1 ({expected_coeffs})."
            )
        knots = np.concatenate([np.zeros(deg + 1), inner, np.ones(deg + 1)])
        sp = BSpline(knots, c_vec, deg, extrapolate=True)
        if spec.curvature_scale is not None and float(spec.curvature_scale) > 0.0:
            k0 = float(spec.curvature_scale)
            est_turn_mag = float(np.mean(k0 * np.sinh(np.clip(np.abs(c_vec), 0.0, 6.5)))) / (2.0 * math.pi)
        else:
            est_turn_mag = float(np.mean(np.abs(c_vec))) / (2.0 * math.pi)
        est_turns = max(1.0, len(c_vec) / 10.0, est_turn_mag)
        N = n_req if n_req is not None else max(320, min(2800, int(round(est_turns * dens))))
        u = np.linspace(0.0, 1.0, N)
        du = float(u[1] - u[0])
        if spec.curvature_scale is not None and float(spec.curvature_scale) > 0.0:
            k0 = float(spec.curvature_scale)
            eta = np.clip(sp(u), -6.5, 6.5)
            kappa_norm = k0 * np.sinh(eta)
            theta = float(spec.theta0_rad) + _cumtrapz_uniform(kappa_norm, du)
        else:
            kappa_norm = sp(u)
            sp_int = sp.antiderivative(1)
            theta = float(spec.theta0_rad) + (sp_int(u) - float(sp_int(0.0)))

    elif spec.kind == "compact_whorl":
        est_turns = max(1.5, math.exp(min(4.0, float(spec.a0) + 0.5 * float(spec.a1))) / (2.0 * math.pi))
        N = n_req if n_req is not None else max(400, min(2400, int(round(est_turns * dens))))
        u = np.linspace(0.0, 1.0, N)
        du = float(u[1] - u[0])
        sgn = 1.0 if spec.handedness >= 0 else -1.0
        trend = spec.a0 + spec.a1 * u + spec.a2 * (u**2)
        amp1 = spec.amp1_0 + spec.amp1_1 * u
        amp2 = spec.amp2_0 + spec.amp2_1 * u
        inf_term = float(spec.inf_bias) * np.exp(-(((u - float(spec.u_inf)) / 0.14) ** 2))

        th_rel = np.zeros(N, dtype=np.float64)
        kappa_norm = np.zeros(N, dtype=np.float64)
        th_cur = 0.0
        p1, p2, om2 = float(spec.phi1), float(spec.phi2), float(spec.omega2)
        for i in range(N):
            ui = float(u[i])
            arg = trend[i] + amp1[i] * math.cos(th_cur + p1) + amp2[i] * math.cos(2.0 * th_cur + p2 + om2 * ui)
            k1 = sgn * (math.exp(min(6.0, max(-3.0, arg))) - inf_term[i])
            kappa_norm[i] = k1
            th_rel[i] = th_cur
            if i < N - 1:
                u_mid = ui + 0.5 * du
                th_mid = th_cur + 0.5 * du * k1
                t_mid = spec.a0 + spec.a1 * u_mid + spec.a2 * (u_mid**2)
                a1_m = spec.amp1_0 + spec.amp1_1 * u_mid
                a2_m = spec.amp2_0 + spec.amp2_1 * u_mid
                inf_m = float(spec.inf_bias) * np.exp(-(((u_mid - float(spec.u_inf)) / 0.14) ** 2))
                arg_m = t_mid + a1_m * math.cos(th_mid + p1) + a2_m * math.cos(2.0 * th_mid + p2 + om2 * u_mid)
                th_cur += du * (sgn * (math.exp(min(6.0, max(-3.0, arg_m))) - inf_m))
        theta = float(spec.theta0_rad) + th_rel

    elif spec.kind == "compact_loop_train":
        n_lp = max(1.0, float(spec.n_loops))
        N = n_req if n_req is not None else max(480, min(3600, int(round((n_lp + 1.0) * dens))))
        u = np.linspace(0.0, 1.0, N)
        du = float(u[1] - u[0])
        sgn = 1.0 if spec.handedness >= 0 else -1.0

        poly = np.zeros_like(u)
        for p_i, coef in enumerate(spec.scale_poly, start=1):
            poly = poly + float(coef) * ((u - 0.5) ** p_i)
        scale_u = np.exp(np.clip(poly, -1.6, 1.6))
        inv_scale = 1.0 / scale_u
        cyc_raw = _cumtrapz_uniform(inv_scale, du)
        cyc_tot = n_lp + float(spec.entry_frac) + float(spec.exit_frac)
        cyc = cyc_raw / max(float(cyc_raw[-1]), 1e-9) * cyc_tot
        dcyc_du = (inv_scale / max(float(cyc_raw[-1]), 1e-9)) * cyc_tot
        phi = 2.0 * math.pi * (cyc - float(spec.entry_frac)) + float(spec.phase_offset)

        if spec.wave_kind == "von_mises":
            wave = eval_von_mises_loop_waveform(
                phi,
                vm_base=spec.vm_base,
                vm_c_r=spec.vm_c_r,
                vm_beta_r=spec.vm_beta_r,
                vm_phi_r=spec.vm_phi_r,
                vm_c_l=spec.vm_c_l,
                vm_beta_l=spec.vm_beta_l,
                vm_phi_l=spec.vm_phi_l,
                vm_c_arch=spec.vm_c_arch,
                vm_beta_arch=spec.vm_beta_arch,
                vm_phi_arch=spec.vm_phi_arch,
                bridge_offset=spec.bridge_offset,
            )
        else:
            wave = _eval_fourier_log_loop_waveform(phi, spec.wave_cos, spec.wave_sin, spec.bridge_offset)

        carrier = np.zeros_like(u)
        for p_i, ck in enumerate(spec.carrier_kappa):
            carrier = carrier + float(ck) * ((u - 0.5) ** p_i)

        kappa_norm = sgn * (wave * dcyc_du) + carrier
        theta = float(spec.theta0_rad) + _cumtrapz_uniform(kappa_norm, du)
    else:
        raise ValueError(f"Unknown IntrinsicSpineSpec kind: {spec.kind!r}")

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x = float(spec.x0) + L_eff * _cumtrapz_uniform(cos_t, du)
    y = float(spec.y0) + L_eff * _cumtrapz_uniform(sin_t, du)
    s = u * L_eff
    c_all = x + 1j * y
    T_all = cos_t + 1j * sin_t
    kappa = kappa_norm / L_eff
    return {
        "u": u,
        "s": s,
        "xy": np.column_stack([x, y]),
        "c": c_all,
        "T": T_all,
        "theta": theta,
        "kappa": kappa,
        "kappa_norm": kappa_norm,
    }


def evaluate_continuous_width_spec(
    spec: ContinuousWidthSpec,
    u: np.ndarray,
    theta: np.ndarray,
    kappa_norm: np.ndarray,
    *,
    width_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate continuous asymmetric half-widths ``(hl, hr)`` directly on grid ``u`` (zero resampling cap)."""
    uu = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    ec = np.asarray(spec.env_coeffs, dtype=np.float64)
    if ec.size > 0 and not np.all(np.isfinite(ec)):
        raise ValueError("ContinuousWidthSpec.env_coeffs must all be finite.")
    if not (math.isfinite(float(spec.w_hair)) and math.isfinite(float(width_scale))):
        raise ValueError("ContinuousWidthSpec.w_hair and width_scale must be finite.")
    if len(ec) <= 1:
        amp = np.full_like(uu, max(0.0, float(ec[0]) if len(ec) == 1 else 0.0))
    else:
        deg = min(3, len(ec) - 1)
        n_in = max(0, len(ec) - deg - 1)
        inner = np.linspace(0.0, 1.0, n_in + 2)[1:-1] if n_in > 0 else np.empty(0)
        knots = np.concatenate([np.zeros(deg + 1), inner, np.ones(deg + 1)])
        amp = np.maximum(0.0, BSpline(knots, ec, deg, extrapolate=True)(uu))

    k_rel = float(spec.kappa_release)
    k_pow = max(1.0, float(spec.kappa_release_pow))
    rel_fac = (
        1.0 / (1.0 + np.power(np.abs(np.asarray(kappa_norm, dtype=np.float64)) / k_rel, k_pow))
        if k_rel > 1e-4
        else 1.0
    )

    d_ang = np.asarray(theta, dtype=np.float64) - math.radians(float(spec.theta_shade_deg))
    nib_resp = np.maximum(0.0, np.cos(d_ang)) ** max(float(spec.nib_exponent), 0.6)

    if spec.regime == "hairline":
        w_hair_arr = np.full_like(uu, max(0.30, float(spec.w_hair)))
        swell = np.zeros_like(uu)
    elif spec.regime == "cyclic_nib":
        w_hair_arr = np.full_like(uu, max(0.30, float(spec.w_hair)))
        swell = amp * nib_resp * rel_fac
    else:
        diff = uu - float(np.clip(spec.u_peak, 0.08, 0.92))
        sig = np.where(diff < 0.0, max(float(spec.sig_l), 0.06), max(float(spec.sig_r), 0.06))
        bell = np.exp(-0.5 * (np.abs(diff) / sig) ** max(float(spec.env_power), 0.8))
        end_t = np.sin(math.pi * uu) ** 0.40
        env = bell * (0.20 + 0.80 * end_t)
        blend = float(np.clip(spec.dir_blend, 0.0, 1.0))
        w_hair_arr = np.full_like(uu, max(0.30, float(spec.w_hair)))
        swell = amp * env * ((1.0 - blend) + blend * nib_resp) * rel_fac

    w_tot = np.maximum(0.30, (w_hair_arr + swell) * float(width_scale))
    # Combine baseline + curvature asymmetry with swell-weighted outward/inward bias (preserves crisp inner loop cavity!)
    swell_frac = swell / np.maximum(w_hair_arr + swell, 1e-6)
    asym = np.clip(
        float(spec.asym_base)
        + float(spec.asym_kappa_slope) * np.clip(kappa_norm, -60.0, 60.0)
        + float(spec.asym_swell_bias) * swell_frac,
        -0.48,
        0.48,
    )
    hl = np.maximum(0.16, w_tot * (0.5 + 0.5 * asym))
    hr = np.maximum(0.16, w_tot * (0.5 - 0.5 * asym))
    return hl, hr
