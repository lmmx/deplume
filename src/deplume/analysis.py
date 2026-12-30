"""Generic quantitative kinematic, nib-dynamics, and motif-structure analysis for deplume.

Operates on arbitrary ``StrokeSpec`` / ``DeplumeDocument`` instances without any
specimen-specific assumptions. Measures:

1. **Single-stroke kinematics & permissible trajectory limits**:
   - Scale-normalized signed curvature ``kappa_norm(u) = L * kappa(u)``
   - Scale-normalized curvature derivative ``dkappa_norm(u) = L^2 * d(kappa)/ds``
   - Minimum-Variation Curve (MVC) energy ``int (dkappa_norm/du)^2 du`` and Elastica energy
   - Inflection points, total/net turning angles, chord-to-arc ratio
2. **Width, pressure, nib orientation, asymmetric expansion & terminal taper**:
   - Direction-invariant nib-axis law ``w(theta) = w_hair + w_swell * |sin(theta - theta_nib)|^gamma``
   - Joint two-factor motion-width law combining tangent alignment and curvature magnitude
   - Direction-invariant curvature-asymmetry coupling ``a(u) = (wl - wr)/(wl + wr)`` vs ``kappa_norm(u)``
   - Pressure envelope FWHM/skewness, entry/exit terminal taper, and direction uncertainty
3. **Motif-level geometric relations & inter-stroke structure**:
   - Loop trains / coils: eccentricity, aspect ratio, pitch/radius, overlap, relative tilt,
     center drift, growth/decay rate, and width-to-size scaling
   - Nested whorls: eccentricity, nesting scale ratio, normalized center drift, angular drift,
     and ring-to-ring width decay
   - Feather fans: angular divergence, relative length progression, arch-to-length ratio,
     anchor spacing, and peak-pressure progression
   - Crossings & motif transitions: intersection angles, crossing width contrast,
     near-endpoint tangent continuity, and width/scale transitions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString

from .geometry import fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .ipm import DetectedLoop, detect_elliptical_loops, extract_procedural_rules
from .procedural import materialize_strokes
from .schema import DeplumeDocument, PenSpec, StrokeSpec
from .stroke import sample_stroke_spine_and_widths


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(pearson_r, slope, intercept, residual_std)`` safely for finite arrays."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = np.asarray(x[mask], dtype=np.float64)
    yv = np.asarray(y[mask], dtype=np.float64)
    if len(xv) < 3:
        m = float(np.mean(yv)) if len(yv) else 0.0
        return 0.0, 0.0, m, float(np.std(yv)) if len(yv) else 0.0
    sx = float(np.std(xv))
    sy = float(np.std(yv))
    if sx < 1e-10 or sy < 1e-10:
        return 0.0, 0.0, float(np.mean(yv)), sy
    r = float(np.corrcoef(xv, yv)[0, 1])
    if not math.isfinite(r):
        r = 0.0
    slope = r * (sy / sx)
    intercept = float(np.mean(yv) - slope * np.mean(xv))
    resid = yv - (slope * xv + intercept)
    return float(np.clip(r, -1.0, 1.0)), float(slope), float(intercept), float(np.std(resid))


def _angle_diff_pi_deg(a_deg: float, b_deg: float) -> float:
    """Acute unsigned orientation difference modulo 180 deg in ``[0, 90]``."""
    return float(abs(((a_deg - b_deg + 90.0) % 180.0) - 90.0))


def _wrap_signed_90_deg(diff_deg: float) -> float:
    """Wrap orientation difference modulo 180 deg into ``[-90, 90)``."""
    return float(((diff_deg + 90.0) % 180.0) - 90.0)


@dataclass
class StrokeSamples:
    """Uniform arc-length samples along a single stroke (for pooled correlation fitting)."""

    stroke_id: str
    length_px: float
    closed: bool
    u: np.ndarray
    theta_rad: np.ndarray
    kappa_norm: np.ndarray
    dkappa_norm: np.ndarray
    width_px: np.ndarray
    wl_px: np.ndarray
    wr_px: np.ndarray
    asymmetry: np.ndarray


@dataclass
class StrokeKinematics:
    """Scale-normalized kinematic, width, asymmetry, and terminal summary for one stroke."""

    stroke_id: str
    group: str
    closed: bool
    length_px: float
    chord_px: float
    chord_to_arc_ratio: float
    # Scale-normalized curvature (dimensionless: L * kappa)
    kappa_norm_mean_abs: float
    kappa_norm_rms: float
    kappa_norm_p90: float
    kappa_norm_max: float
    kappa_sign_dominance: float
    # Scale-normalized curvature derivative (dimensionless: L^2 * dkappa/ds)
    dkappa_norm_rms: float
    dkappa_norm_p90: float
    dkappa_norm_max: float
    mvc_energy: float
    log_mvc_energy: float
    elastica_energy: float
    # Inflections & turning
    inflection_count: int
    inflection_positions: list[float]
    total_turning_deg: float
    net_turning_deg: float
    # Width & pressure envelope
    width_min_px: float
    width_max_px: float
    width_median_px: float
    width_p10_px: float
    width_p90_px: float
    width_contrast_ratio: float
    peak_width_u: float
    swell_fwhm_u: float
    swell_skewness: float
    swell_energy_fraction: float
    # Asymmetric expansion (direction-invariant coupling with signed curvature)
    asymmetry_mean: float
    asymmetry_abs_mean: float
    asymmetry_p90: float
    asymmetry_curvature_corr: float
    # Terminal taper
    start_tip_ratio: float
    end_tip_ratio: float
    start_taper_fraction: float
    end_taper_fraction: float
    start_taper_slope: float
    end_taper_slope: float
    # Direction uncertainty
    direction_asymmetry_score: float
    direction_ambiguous: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sample_stroke_kinematics(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    n_samples: int = 128,
    smooth_sigma: float = 1.5,
) -> tuple[StrokeKinematics, StrokeSamples] | None:
    """Measure full scale-normalized kinematics and width/asymmetry dynamics for one stroke."""
    spine_segs, spine_pts, t_raw, k_raw, s_raw, hl_raw, hr_raw = sample_stroke_spine_and_widths(
        stroke, pen, samples_per_seg=21
    )
    if len(spine_pts) < 6 or not spine_segs:
        return None

    tot_len = float(s_raw[-1])
    if tot_len < 4.0:
        return None

    # Interpolate onto uniform arc-length grid u in [0, 1]
    u_grid = np.linspace(0.0, 1.0, n_samples)
    s_grid = u_grid * tot_len
    px = np.interp(s_grid, s_raw, spine_pts.real)
    py = np.interp(s_grid, s_raw, spine_pts.imag)
    tx = np.interp(s_grid, s_raw, t_raw.real)
    ty = np.interp(s_grid, s_raw, t_raw.imag)
    tm = np.maximum(np.hypot(tx, ty), 1e-9)
    tx, ty = tx / tm, ty / tm
    theta = np.arctan2(ty, tx)

    # Clamp extreme numerical curvature spikes from tiny micro-segments before smoothing
    k_interp = np.interp(s_grid, s_raw, k_raw)
    k_cap = 60.0 / max(tot_len, 1.0)
    k_interp = np.clip(k_interp, -k_cap, k_cap)

    mode = "wrap" if stroke.closed else "nearest"
    k_smooth = gaussian_filter1d(k_interp, sigma=smooth_sigma, mode=mode) if smooth_sigma > 0 else k_interp

    # Scale-normalized curvature and its derivative w.r.t. normalized arc length u = s / L
    kappa_norm = k_smooth * tot_len
    du = 1.0 / max(n_samples - 1, 1)
    if stroke.closed:
        dkappa_norm = (np.roll(kappa_norm, -1) - np.roll(kappa_norm, 1)) / (2.0 * du)
    else:
        dkappa_norm = np.gradient(kappa_norm, u_grid, edge_order=2)
    dkappa_smooth = gaussian_filter1d(dkappa_norm, sigma=max(1.0, smooth_sigma * 0.75), mode=mode)

    # Interior trimming (2% each end on open strokes) to avoid boundary finite-difference artifacts
    sl = slice(2, -2) if (not stroke.closed and n_samples >= 20) else slice(None)
    kn_eval = kappa_norm[sl]
    dkn_eval = dkappa_smooth[sl]

    # Energies
    mvc_energy = float(np.trapezoid(dkn_eval**2, u_grid[sl]))
    elastica_energy = float(np.trapezoid(kn_eval**2, u_grid[sl]))

    # Turning angles
    total_turning_rad = float(np.trapezoid(np.abs(kappa_norm), u_grid))
    net_turning_rad = float(np.trapezoid(kappa_norm, u_grid))
    sign_dom = float(abs(net_turning_rad) / max(total_turning_rad, 1e-6))

    # Inflection points (hysteresis sign changes of smoothed scale-normalized curvature)
    inf_thresh = max(0.35, 0.08 * float(np.percentile(np.abs(kappa_norm), 90)))
    inf_positions: list[float] = []
    last_sign = 0
    for idx_i, val in enumerate(kappa_norm):
        if val > inf_thresh:
            cur_sign = 1
        elif val < -inf_thresh:
            cur_sign = -1
        else:
            cur_sign = 0
        if cur_sign != 0:
            if last_sign != 0 and cur_sign != last_sign:
                inf_positions.append(round(float(u_grid[idx_i]), 4))
            last_sign = cur_sign

    # Widths & asymmetric expansion
    wl = np.interp(s_grid, s_raw, hl_raw)
    wr = np.interp(s_grid, s_raw, hr_raw)
    w_full = np.maximum(wl + wr, 1e-4)
    asym = (wl - wr) / w_full

    w_min = float(np.min(w_full))
    w_max = float(np.max(w_full))
    w_p10 = float(np.percentile(w_full, 10))
    w_p90 = float(np.percentile(w_full, 90))
    w_p95 = float(np.percentile(w_full, 95))
    w_med = float(np.median(w_full))
    contrast = float(w_p95 / max(w_p10, 0.25))

    peak_idx = int(np.argmax(w_full))
    peak_u = float(u_grid[peak_idx])
    swell_span = max(w_max - w_min, 1e-5)
    p_env = np.clip((w_full - w_min) / swell_span, 0.0, 1.0)
    swell_fwhm = float(np.mean(p_env >= 0.5))
    swell_energy = float(np.trapezoid(p_env, u_grid))
    swell_skew = float(peak_u - 0.5)

    # Direction-invariant asymmetry vs signed curvature correlation
    asym_k_corr, _, _, _ = _safe_pearson(kappa_norm[sl], asym[sl])

    # Terminal tapers (open strokes; for closed strokes taper is 0)
    start_tip_ratio = float(w_full[0] / max(w_max, 1e-4))
    end_tip_ratio = float(w_full[-1] / max(w_max, 1e-4))
    if stroke.closed:
        start_taper_frac = 0.0
        end_taper_frac = 0.0
        start_taper_slope = 0.0
        end_taper_slope = 0.0
    else:
        half_thresh = w_min + 0.5 * (w_max - w_min)
        above_s = np.where(w_full >= half_thresh)[0]
        if len(above_s) > 0:
            start_taper_frac = float(u_grid[int(above_s[0])])
            end_taper_frac = float(1.0 - u_grid[int(above_s[-1])])
        else:
            start_taper_frac = 0.0
            end_taper_frac = 0.0
        k_win = max(3, int(round(0.10 * n_samples)))
        w_norm = w_full / max(w_max, 1e-4)
        start_taper_slope = float((w_norm[k_win] - w_norm[0]) / max(u_grid[k_win], 1e-4))
        end_taper_slope = float((w_norm[-1 - k_win] - w_norm[-1]) / max(1.0 - u_grid[-1 - k_win], 1e-4))

    # Direction ambiguity: symmetric swell + symmetric tips or closed stroke -> uncertain traversal direction
    dir_asym_score = float(abs(peak_u - 0.5) + 0.5 * abs(start_tip_ratio - end_tip_ratio))
    dir_ambiguous = bool(stroke.closed or (dir_asym_score < 0.16 and contrast < 1.8) or dir_asym_score < 0.10)

    chord = float(math.hypot(px[-1] - px[0], py[-1] - py[0]))
    chord_ratio = float(chord / max(tot_len, 1e-6))

    kin = StrokeKinematics(
        stroke_id=stroke.id,
        group=stroke.group,
        closed=stroke.closed,
        length_px=round(tot_len, 3),
        chord_px=round(chord, 3),
        chord_to_arc_ratio=round(chord_ratio, 4),
        kappa_norm_mean_abs=round(float(np.mean(np.abs(kn_eval))), 4),
        kappa_norm_rms=round(float(np.sqrt(np.mean(kn_eval**2))), 4),
        kappa_norm_p90=round(float(np.percentile(np.abs(kn_eval), 90)), 4),
        kappa_norm_max=round(float(np.max(np.abs(kn_eval))), 4),
        kappa_sign_dominance=round(sign_dom, 4),
        dkappa_norm_rms=round(float(np.sqrt(np.mean(dkn_eval**2))), 4),
        dkappa_norm_p90=round(float(np.percentile(np.abs(dkn_eval), 90)), 4),
        dkappa_norm_max=round(float(np.max(np.abs(dkn_eval))), 4),
        mvc_energy=round(mvc_energy, 4),
        log_mvc_energy=round(math.log10(1.0 + max(mvc_energy, 0.0)), 4),
        elastica_energy=round(elastica_energy, 4),
        inflection_count=len(inf_positions),
        inflection_positions=inf_positions,
        total_turning_deg=round(math.degrees(total_turning_rad), 2),
        net_turning_deg=round(math.degrees(net_turning_rad), 2),
        width_min_px=round(w_min, 3),
        width_max_px=round(w_max, 3),
        width_median_px=round(w_med, 3),
        width_p10_px=round(w_p10, 3),
        width_p90_px=round(w_p90, 3),
        width_contrast_ratio=round(contrast, 4),
        peak_width_u=round(peak_u, 4),
        swell_fwhm_u=round(swell_fwhm, 4),
        swell_skewness=round(swell_skew, 4),
        swell_energy_fraction=round(swell_energy, 4),
        asymmetry_mean=round(float(np.mean(asym)), 4),
        asymmetry_abs_mean=round(float(np.mean(np.abs(asym))), 4),
        asymmetry_p90=round(float(np.percentile(np.abs(asym), 90)), 4),
        asymmetry_curvature_corr=round(asym_k_corr, 4),
        start_tip_ratio=round(start_tip_ratio, 4),
        end_tip_ratio=round(end_tip_ratio, 4),
        start_taper_fraction=round(start_taper_frac, 4),
        end_taper_fraction=round(end_taper_frac, 4),
        start_taper_slope=round(start_taper_slope, 4),
        end_taper_slope=round(end_taper_slope, 4),
        direction_asymmetry_score=round(dir_asym_score, 4),
        direction_ambiguous=dir_ambiguous,
    )
    samples = StrokeSamples(
        stroke_id=stroke.id,
        length_px=tot_len,
        closed=stroke.closed,
        u=u_grid,
        theta_rad=theta,
        kappa_norm=kappa_norm,
        dkappa_norm=dkappa_smooth,
        width_px=w_full,
        wl_px=wl,
        wr_px=wr,
        asymmetry=asym,
    )
    return kin, samples


def measure_stroke_kinematics(
    stroke: StrokeSpec,
    pen: PenSpec,
    *,
    n_samples: int = 128,
) -> StrokeKinematics | None:
    """Measure scale-normalized kinematics and width dynamics for a single stroke."""
    res = sample_stroke_kinematics(stroke, pen, n_samples=n_samples)
    return res[0] if res is not None else None


def fit_nib_kinematic_coupling(samples_list: Sequence[StrokeSamples]) -> dict[str, Any]:
    """Fit direction-invariant nib-axis & two-factor motion-width coupling across strokes.

    All quantities fitted here are invariant to stroke traversal reversal (``theta -> theta + pi``,
    ``kappa -> -kappa``, ``asymmetry -> -asymmetry``).
    """
    if not samples_list:
        return {
            "sample_count": 0,
            "nib_angle_deg": -45.0,
            "nib_exponent": 1.5,
            "hairline_width_px": 1.0,
            "peak_width_px": 4.0,
            "contrast_ratio": 4.0,
            "width_vs_nib_angle": {"pearson_r": 0.0, "r2": 0.0, "slope": 0.0, "intercept": 1.0, "residual_std": 0.0},
            "width_vs_abs_kappa": {"pearson_r": 0.0, "r2": 0.0, "slope": 0.0, "intercept": 1.0, "residual_std": 0.0},
            "width_vs_dkappa": {"pearson_r": 0.0, "r2": 0.0, "slope": 0.0, "intercept": 1.0, "residual_std": 0.0},
            "asymmetry_vs_signed_kappa": {"pearson_r": 0.0, "r2": 0.0, "slope": 0.0, "intercept": 0.0, "residual_std": 0.0},
            "two_factor_width_law": {
                "intercept": 1.0,
                "coef_dir": 0.0,
                "coef_log_kappa": 0.0,
                "r2_direction_only": 0.0,
                "r2_joint": 0.0,
                "residual_std": 0.0,
            },
        }

    thetas, kappas, dkappas, ws, w_norms, asyms = [], [], [], [], [], []
    for sp in samples_list:
        # Subsample evenly (~32 samples per stroke) so very long strokes do not dominate
        step = max(1, len(sp.u) // 32)
        sl = slice(2, -2, step) if (not sp.closed and len(sp.u) > 12) else slice(None, None, step)
        w_s = sp.width_px[sl]
        w_base = max(float(np.percentile(sp.width_px, 15)), 0.4)
        thetas.append(sp.theta_rad[sl])
        kappas.append(sp.kappa_norm[sl])
        dkappas.append(sp.dkappa_norm[sl])
        ws.append(w_s)
        w_norms.append(w_s / w_base)
        asyms.append(sp.asymmetry[sl])

    th = np.concatenate(thetas)
    kn = np.concatenate(kappas)
    dkn = np.concatenate(dkappas)
    w_all = np.concatenate(ws)
    wn_all = np.concatenate(w_norms)
    a_all = np.concatenate(asyms)

    # Normalize relative width robustly (log-ratio above hairline for scale invariance across crops!)
    w_hair = float(np.percentile(w_all, 15))
    w_peak = float(np.percentile(w_all, 95))
    # Compute expressive shaded-stroke contrast on substantial strokes (excluding micro-fragments)
    shaded_contrasts = []
    for sp in samples_list:
        if sp.length_px >= 40.0:
            c = float(np.percentile(sp.width_px, 95) / max(float(np.percentile(sp.width_px, 10)), 0.3))
            if c >= 1.8:
                shaded_contrasts.append(c)
    expressive_contrast = float(np.median(shaded_contrasts)) if shaded_contrasts else float(w_peak / max(w_hair, 0.25))
    w_rel = np.clip(wn_all, 0.25, 25.0)
    log_w_rel = np.log1p(np.maximum(w_rel - 1.0, 0.0))

    # Grid search optimal nib axis theta_nib in [-90, 90) and exponent gamma in [1.0, 2.5]
    # Note: |sin(theta - nib_angle)| peaks perpendicular to the hairline axis (equivalently
    # |cos(theta - swell_axis)|); we store the hairline axis theta_nib in [-90, 90) deg so
    # width = w_hair + w_swell * |sin(theta - theta_nib)|^gamma.
    best_r = -2.0
    best_deg = -45.0
    best_gamma = 1.5
    for deg in range(-90, 90, 3):
        rad = math.radians(deg)
        s_base = np.abs(np.sin(th - rad))
        for gamma in (1.0, 1.35, 1.75, 2.2):
            feat = s_base**gamma
            r, _, _, _ = _safe_pearson(feat, log_w_rel)
            if r > best_r:
                best_r = r
                best_deg = float(deg)
                best_gamma = float(gamma)

    # Fine 1-degree refinement around best_deg
    for deg in np.linspace(best_deg - 3.0, best_deg + 3.0, 13):
        rad = math.radians(float(deg))
        feat = np.abs(np.sin(th - rad)) ** best_gamma
        r, _, _, _ = _safe_pearson(feat, log_w_rel)
        if r > best_r:
            best_r = r
            best_deg = float(((deg + 90.0) % 180.0) - 90.0)

    nib_rad = math.radians(best_deg)
    dir_feat = np.abs(np.sin(th - nib_rad)) ** best_gamma
    log_k_feat = np.log1p(np.abs(kn))
    log_dk_feat = np.log1p(np.abs(dkn))

    r_dir, sl_dir, ic_dir, res_dir = _safe_pearson(dir_feat, log_w_rel)
    r_k, sl_k, ic_k, res_k = _safe_pearson(log_k_feat, log_w_rel)
    r_dk, sl_dk, ic_dk, res_dk = _safe_pearson(log_dk_feat, log_w_rel)
    # Clip extreme curvature outliers when fitting linear asymmetry-curvature slope
    k_clip = np.clip(kn, -20.0, 20.0)
    r_asym, sl_asym, ic_asym, res_asym = _safe_pearson(k_clip, a_all)

    # Two-factor joint linear regression: log(1 + max(w/w_hair - 1, 0)) ~ b0 + b_dir * dir_feat + b_k * log(1 + |kappa_norm|)
    X = np.column_stack([np.ones_like(dir_feat), dir_feat, log_k_feat])
    coef, _, _, _ = np.linalg.lstsq(X, log_w_rel, rcond=None)
    pred_joint = X @ coef
    ss_tot = float(np.sum((log_w_rel - np.mean(log_w_rel)) ** 2)) + 1e-12
    ss_res_joint = float(np.sum((log_w_rel - pred_joint) ** 2))
    r2_joint = float(max(0.0, 1.0 - ss_res_joint / ss_tot))

    pred_dir = ic_dir + sl_dir * dir_feat
    ss_res_dir = float(np.sum((log_w_rel - pred_dir) ** 2))
    r2_dir = float(max(0.0, 1.0 - ss_res_dir / ss_tot))

    return {
        "sample_count": int(len(w_all)),
        "nib_angle_deg": round(best_deg, 2),
        "swell_axis_deg": round(_wrap_signed_90_deg(best_deg + 90.0), 2),
        "nib_exponent": round(best_gamma, 3),
        "hairline_width_px": round(w_hair, 3),
        "peak_width_px": round(w_peak, 3),
        "contrast_ratio": round(w_peak / max(w_hair, 0.25), 4),
        "expressive_contrast_ratio": round(expressive_contrast, 4),
        "width_vs_nib_angle": {
            "pearson_r": round(r_dir, 4),
            "r2": round(r2_dir, 4),
            "slope": round(sl_dir, 4),
            "intercept": round(ic_dir, 4),
            "residual_std": round(res_dir, 4),
        },
        "width_vs_abs_kappa": {
            "pearson_r": round(r_k, 4),
            "r2": round(r_k * r_k, 4),
            "slope": round(sl_k, 4),
            "intercept": round(ic_k, 4),
            "residual_std": round(res_k, 4),
        },
        "width_vs_dkappa": {
            "pearson_r": round(r_dk, 4),
            "r2": round(r_dk * r_dk, 4),
            "slope": round(sl_dk, 4),
            "intercept": round(ic_dk, 4),
            "residual_std": round(res_dk, 4),
        },
        "asymmetry_vs_signed_kappa": {
            "pearson_r": round(r_asym, 4),
            "r2": round(r_asym * r_asym, 4),
            "slope": round(sl_asym, 5),
            "intercept": round(ic_asym, 4),
            "residual_std": round(res_asym, 4),
        },
        "two_factor_width_law": {
            "intercept": round(float(coef[0]), 4),
            "coef_dir": round(float(coef[1]), 4),
            "coef_log_kappa": round(float(coef[2]), 4),
            "r2_direction_only": round(r2_dir, 4),
            "r2_joint": round(r2_joint, 4),
            "residual_std": round(float(np.std(log_w_rel - pred_joint)), 4),
        },
    }


def _fit_loop_from_slice(
    stroke_id: str,
    pts_xy: np.ndarray,
    full_w: np.ndarray,
    *,
    max_residual: float = 0.28,
) -> DetectedLoop | None:
    if len(pts_xy) < 12:
        return None
    diag = float(np.hypot(np.ptp(pts_xy[:, 0]), np.ptp(pts_xy[:, 1])))
    if diag < 14.0:
        return None
    ef = fit_ellipse_pca(pts_xy)
    if ef["residual"] > max_residual or ef["ry"] < 4.0 or ef["rx"] / max(ef["ry"], 1e-3) > 5.5:
        return None
    peak_i = int(np.argmax(full_w))
    th = math.radians(ef["angle_deg"])
    ct, st_s = math.cos(th), math.sin(th)
    dx = pts_xy[peak_i, 0] - ef["cx"]
    dy = pts_xy[peak_i, 1] - ef["cy"]
    phase_deg = math.degrees(
        math.atan2((-dx * st_s + dy * ct) / max(ef["ry"], 1e-6), (dx * ct + dy * st_s) / max(ef["rx"], 1e-6))
    )
    return DetectedLoop(
        stroke_id=stroke_id,
        cx=ef["cx"],
        cy=ef["cy"],
        rx=ef["rx"],
        ry=ef["ry"],
        angle_deg=ef["angle_deg"],
        residual=ef["residual"],
        peak_width=float(np.percentile(full_w, 95)),
        min_width=float(np.percentile(full_w, 10)),
        pressure_phase_deg=phase_deg,
    )


def _detect_loops_broad(doc: DeplumeDocument) -> list[DetectedLoop]:
    """Detect elliptical loops from closed strokes, open oval turns, and multi-turn continuous spirals/coils."""
    mat = DeplumeDocument(
        name=doc.name,
        canvas=doc.canvas,
        pens=doc.pens,
        strokes=materialize_strokes(doc),
    )
    pens = mat.pen_map()
    loops: list[DetectedLoop] = []
    for st in mat.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        _, spine_pts, _, _, _, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=15)
        if len(spine_pts) < 12:
            continue
        pts_xy = np.column_stack([spine_pts.real, spine_pts.imag])
        full_w = hl + hr
        if st.closed:
            lp = _fit_loop_from_slice(st.id, pts_xy, full_w, max_residual=0.30)
            if lp is not None:
                loops.append(lp)
            continue
        if len(spine_pts) < 16:
            continue
        dxy = np.diff(pts_xy, axis=0)
        seg_l = np.hypot(dxy[:, 0], dxy[:, 1])
        if int(np.sum(seg_l > 1e-5)) < 10:
            continue
        angs = np.arctan2(dxy[:, 1], dxy[:, 0])
        d_ang = np.array([wrap_pi(float(a)) for a in np.diff(angs)], dtype=np.float64)
        cum_turn_deg = np.concatenate([[0.0, 0.0], np.cumsum(np.degrees(d_ang))])
        net_turn_deg = abs(float(cum_turn_deg[-1]))
        tot_turn_deg = float(np.sum(np.abs(np.degrees(d_ang))))
        sign_dom = net_turn_deg / max(tot_turn_deg, 1e-4)

        # Case 1: Multi-turn continuous spiral or coil (>= 480 deg net turn) -> slice into individual 360-deg turns
        if net_turn_deg >= 480.0 and sign_dom >= 0.65:
            abs_cum = np.abs(cum_turn_deg)
            turn_step = 360.0
            n_turns = int(math.ceil(net_turn_deg / 360.0))
            for t_idx in range(n_turns):
                a0 = t_idx * turn_step
                a1 = min(float(abs_cum[-1]), a0 + 360.0)
                if a1 - a0 < 175.0:
                    continue
                i0 = int(np.searchsorted(abs_cum, a0))
                i1 = int(np.searchsorted(abs_cum, a1))
                lp = _fit_loop_from_slice(f"{st.id}_turn{t_idx}", pts_xy[i0 : i1 + 1], full_w[i0 : i1 + 1], max_residual=0.28)
                if lp is not None:
                    loops.append(lp)
            continue

        # Case 2: Single open oval loop (>= 185 deg consistent-sign turn)
        if net_turn_deg >= 185.0 and sign_dom >= 0.72:
            if net_turn_deg > 390.0:
                abs_cum = np.abs(cum_turn_deg)
                i1 = int(np.searchsorted(abs_cum, 360.0))
                lp = _fit_loop_from_slice(st.id, pts_xy[: i1 + 1], full_w[: i1 + 1], max_residual=0.26)
            else:
                lp = _fit_loop_from_slice(st.id, pts_xy, full_w, max_residual=0.26)
            if lp is not None:
                loops.append(lp)
    return loops


def measure_loop_train_metrics(doc: DeplumeDocument) -> list[dict[str, Any]]:
    """Measure loop eccentricity, pitch, overlap, tilt, center drift, growth/decay, and width scaling."""
    loop_rules = [r for r in doc.rules if r.kind == "loop_train"]
    loops = _detect_loops_broad(doc)
    results: list[dict[str, Any]] = []

    # 1. Measure directly from explicit LoopTrainRules
    seen_rule_ids: set[str] = set()
    for rule in loop_rules:
        if rule.id in seen_rule_ids:
            continue
        seen_rule_ids.add(rule.id)
        n = max(2, int(rule.loop_count))
        segs = solve_hobby_spline(rule.carrier_knots, closed=False)
        if not segs:
            continue
        _, _, s_arc = sample_spine_uniform(segs, n_samples=64)
        carrier_len = float(s_arc[-1]) * abs(rule.end_u - rule.start_u) * rule.spacing
        rx_vals = np.linspace(rule.rx_start, rule.rx_end, n) * rule.sweep_scale
        ry_vals = np.linspace(rule.ry_start, rule.ry_end, n) * rule.sweep_scale
        r_maj = np.maximum(rx_vals, ry_vals)
        r_min = np.minimum(rx_vals, ry_vals)
        ecc = np.sqrt(np.clip(1.0 - (r_min / np.maximum(r_maj, 1e-4)) ** 2, 0.0, 0.999))
        aspect = r_maj / np.maximum(r_min, 1e-4)
        pitch = carrier_len / max(n - 1, 1)
        mean_rx = float(np.mean(r_maj))
        pitch_over_rx = pitch / max(mean_rx, 1e-4)
        overlap_ratio = 1.0 - pitch / max(2.0 * mean_rx, 1e-4)
        ratios = r_maj[1:] / np.maximum(r_maj[:-1], 1e-4)
        growth_decay = float(np.median(ratios)) if len(ratios) else 1.0
        tilt_end = rule.tilt_end_deg if rule.tilt_end_deg is not None else rule.tilt_deg
        results.append(
            {
                "source": "rule",
                "rule_id": rule.id,
                "loop_count": n,
                "carrier_length_px": round(carrier_len, 2),
                "mean_rx_px": round(mean_rx, 3),
                "eccentricity_mean": round(float(np.mean(ecc)), 4),
                "eccentricity_std": round(float(np.std(ecc)), 4),
                "aspect_ratio_mean": round(float(np.mean(aspect)), 4),
                "pitch_px": round(pitch, 3),
                "pitch_over_rx": round(pitch_over_rx, 4),
                "overlap_ratio": round(overlap_ratio, 4),
                "relative_tilt_deg_mean": round(0.5 * (rule.tilt_deg + tilt_end), 2),
                "tilt_progression_deg": round(tilt_end - rule.tilt_deg, 2),
                "center_drift_over_rx": 0.0,
                "growth_decay_step": round(growth_decay, 4),
                "pressure_phase_deg": round(rule.pressure_phase_deg, 2),
                "rx_samples": [round(float(v), 3) for v in r_maj],
                "pitch_samples": [round(float(pitch), 3)] * max(n - 1, 1),
                "width_samples": [],
            }
        )

    # 2. If no LoopTrainRule was formed but >= 3 non-concentric loops exist, analyze their ordered sequence directly
    if not results and len(loops) >= 3:
        pts = np.array([[lp.cx, lp.cy] for lp in loops], dtype=np.float64)
        # Check that centers are spread out (not all concentric)
        spread = float(np.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        mean_r = float(np.mean([lp.rx for lp in loops]))
        if spread > 0.75 * mean_r:
            # Order along principal axis of centers
            centered = pts - pts.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[0]
            order = np.argsort(proj)
            seq = [loops[int(i)] for i in order]
            if seq[0].rx < seq[-1].rx:
                seq = list(reversed(seq))
            c_xy = np.array([[lp.cx, lp.cy] for lp in seq], dtype=np.float64)
            step_dists = np.hypot(np.diff(c_xy[:, 0]), np.diff(c_xy[:, 1]))
            r_maj = np.array([max(lp.rx, lp.ry) for lp in seq], dtype=np.float64)
            r_min = np.array([min(lp.rx, lp.ry) for lp in seq], dtype=np.float64)
            ecc = np.sqrt(np.clip(1.0 - (r_min / np.maximum(r_maj, 1e-4)) ** 2, 0.0, 0.999))
            aspect = r_maj / np.maximum(r_min, 1e-4)
            pair_r = 0.5 * (r_maj[:-1] + r_maj[1:])
            p_over_r_all = step_dists / np.maximum(pair_r, 1e-4)
            # Exclude multi-loop gaps caused by missed intermediate detections
            adj_mask = p_over_r_all <= 2.3
            if not np.any(adj_mask):
                adj_mask = np.ones_like(p_over_r_all, dtype=bool)
            p_over_r = p_over_r_all[adj_mask]
            adj_steps = step_dists[adj_mask]
            overlap = 1.0 - adj_steps / np.maximum(2.0 * pair_r[adj_mask], 1e-4)
            # Smooth quadratic/Hobby carrier through centers to measure center drift & relative tilt
            n_ck = min(4, len(seq))
            s_c = np.concatenate([[0.0], np.cumsum(step_dists)])
            tot_c = float(s_c[-1])
            s_k = np.linspace(0.0, tot_c, n_ck)
            ck = [
                {"x": float(np.interp(sk, s_c, c_xy[:, 0])), "y": float(np.interp(sk, s_c, c_xy[:, 1]))}
                for sk in s_k
            ]
            from .schema import KnotSpec

            c_segs = solve_hobby_spline([KnotSpec(x=k["x"], y=k["y"]) for k in ck], closed=False)
            c_pts, c_tans, c_s = sample_spine_uniform(c_segs, n_samples=max(64, len(seq) * 12))
            c_pts_xy = np.column_stack([c_pts.real, c_pts.imag])
            drifts = []
            rel_tilts = []
            for lp in seq:
                d2 = np.hypot(c_pts_xy[:, 0] - lp.cx, c_pts_xy[:, 1] - lp.cy)
                ni = int(np.argmin(d2))
                drifts.append(float(d2[ni]) / max(lp.rx, 1e-4))
                tang_deg = math.degrees(math.atan2(float(c_tans[ni].imag), float(c_tans[ni].real)))
                rel_tilts.append(_wrap_signed_90_deg(lp.angle_deg - tang_deg))

            # Axial (mod 180 deg) circular mean of relative tilts so +-75 deg transverse tilts do not cancel near 0
            rt_rad2 = np.radians(2.0 * np.asarray(rel_tilts, dtype=np.float64))
            rt_circ_deg = 0.5 * math.degrees(math.atan2(float(np.mean(np.sin(rt_rad2))), float(np.mean(np.cos(rt_rad2)))))
            growth_steps = r_maj[1:] / np.maximum(r_maj[:-1], 1e-4)
            results.append(
                {
                    "source": "detected_sequence",
                    "rule_id": "detected_loop_seq_0",
                    "loop_count": len(seq),
                    "carrier_length_px": round(tot_c, 2),
                    "mean_rx_px": round(float(np.mean(r_maj)), 3),
                    "eccentricity_mean": round(float(np.mean(ecc)), 4),
                    "eccentricity_std": round(float(np.std(ecc)), 4),
                    "aspect_ratio_mean": round(float(np.mean(aspect)), 4),
                    "pitch_px": round(float(np.median(adj_steps)), 3),
                    "pitch_over_rx": round(float(np.median(p_over_r)), 4),
                    "overlap_ratio": round(float(np.median(overlap)), 4),
                    "relative_tilt_deg_mean": round(rt_circ_deg, 2),
                    "tilt_progression_deg": round(float(rel_tilts[-1] - rel_tilts[0]), 2),
                    "center_drift_over_rx": round(float(np.mean(drifts)), 4),
                    "growth_decay_step": round(float(np.median(growth_steps)), 4),
                    "pressure_phase_deg": round(float(np.median([lp.pressure_phase_deg for lp in seq])), 2),
                    "rx_samples": [round(float(v), 3) for v in r_maj],
                    "pitch_samples": [round(float(v), 3) for v in step_dists],
                    "width_samples": [round(float(lp.peak_width), 3) for lp in seq],
                }
            )
    return results


def measure_nested_whorl_metrics(doc: DeplumeDocument) -> list[dict[str, Any]]:
    """Measure eccentricity, nesting scale ratio, center drift, angular drift, and width decay."""
    results: list[dict[str, Any]] = []
    # Check explicit rules first
    for rule in doc.rules:
        if rule.kind != "nested_whorl":
            continue
        r_maj = max(rule.rx_outer, rule.ry_outer)
        r_min = min(rule.rx_outer, rule.ry_outer)
        ecc = math.sqrt(max(0.0, 1.0 - (r_min / max(r_maj, 1e-4)) ** 2))
        results.append(
            {
                "source": "rule",
                "rule_id": rule.id,
                "ring_count": rule.count,
                "rx_outer_px": round(r_maj, 3),
                "eccentricity_mean": round(ecc, 4),
                "aspect_ratio_mean": round(r_maj / max(r_min, 1e-4), 4),
                "scale_step": round(rule.scale_step, 4),
                "drift_x_over_rx": round(rule.drift_x / max(r_maj, 1e-4), 4),
                "drift_y_over_rx": round(rule.drift_y / max(r_maj, 1e-4), 4),
                "drift_mag_over_rx": round(math.hypot(rule.drift_x, rule.drift_y) / max(r_maj, 1e-4), 4),
                "rotation_deg": round(rule.rotation_deg, 2),
                "rotation_drift_deg": 0.0,
                "width_decay_step": 0.92,
                "pressure_phase_deg": round(rule.pressure_angle_deg, 2),
            }
        )
    if results:
        return results

    # Detect nested concentric / drifting loops directly from strokes
    loops = _detect_loops_broad(doc)
    loops.sort(key=lambda l: l.rx, reverse=True)
    used: set[str] = set()
    for outer in loops:
        if outer.stroke_id in used:
            continue
        group = [outer]
        for cand in loops:
            if cand.stroke_id in used or cand.stroke_id == outer.stroke_id:
                continue
            dist = math.hypot(cand.cx - outer.cx, cand.cy - outer.cy)
            if dist <= 0.65 * outer.rx and _angle_diff_pi_deg(cand.angle_deg, outer.angle_deg) <= 35.0:
                if 0.20 * outer.rx <= cand.rx <= 0.96 * group[-1].rx:
                    group.append(cand)
        if len(group) >= 2:
            group.sort(key=lambda l: l.rx, reverse=True)
            r_maj = np.array([max(g.rx, g.ry) for g in group], dtype=np.float64)
            r_min = np.array([min(g.rx, g.ry) for g in group], dtype=np.float64)
            ecc = np.sqrt(np.clip(1.0 - (r_min / np.maximum(r_maj, 1e-4)) ** 2, 0.0, 0.999))
            aspect = r_maj / np.maximum(r_min, 1e-4)
            scale_steps = r_maj[1:] / np.maximum(r_maj[:-1], 1e-4)
            dx = float(np.mean(np.diff([g.cx for g in group])))
            dy = float(np.mean(np.diff([g.cy for g in group])))
            ang_diffs = [_wrap_signed_90_deg(group[i + 1].angle_deg - group[i].angle_deg) for i in range(len(group) - 1)]
            w_steps = [group[i + 1].peak_width / max(group[i].peak_width, 1e-4) for i in range(len(group) - 1)]
            results.append(
                {
                    "source": "detected_nested",
                    "rule_id": f"detected_whorl_{len(results)}",
                    "ring_count": len(group),
                    "rx_outer_px": round(float(r_maj[0]), 3),
                    "eccentricity_mean": round(float(np.mean(ecc)), 4),
                    "aspect_ratio_mean": round(float(np.mean(aspect)), 4),
                    "scale_step": round(float(np.median(scale_steps)), 4),
                    "drift_x_over_rx": round(dx / max(float(r_maj[0]), 1e-4), 4),
                    "drift_y_over_rx": round(dy / max(float(r_maj[0]), 1e-4), 4),
                    "drift_mag_over_rx": round(math.hypot(dx, dy) / max(float(r_maj[0]), 1e-4), 4),
                    "rotation_deg": round(float(outer.angle_deg), 2),
                    "rotation_drift_deg": round(float(np.mean(ang_diffs)) if ang_diffs else 0.0, 2),
                    "width_decay_step": round(float(np.clip(np.median(w_steps), 0.35, 1.35)) if w_steps else 1.0, 4),
                    "pressure_phase_deg": round(float(outer.pressure_phase_deg), 2),
                }
            )
            for g in group:
                used.add(g.stroke_id)
    return results


def measure_feather_fan_metrics(doc: DeplumeDocument) -> list[dict[str, Any]]:
    """Measure fan divergence, length progression, arch-to-length ratio, anchor spacing, and width scaling."""
    mat_strokes = materialize_strokes(doc)
    pens = doc.pen_map()

    @dataclass
    class _Plume:
        stroke_id: str
        p0: np.ndarray
        p1: np.ndarray
        length_px: float
        chord_px: float
        angle_deg: float
        arch_px: float
        peak_width_px: float
        peak_u: float

    plumes: list[_Plume] = []
    for st in mat_strokes:
        if st.closed:
            continue
        pen = pens.get(st.pen_id, pens["default"])
        _, spine_pts, _, _, arc_s, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=15)
        if len(spine_pts) < 8:
            continue
        tot_len = float(arc_s[-1])
        pts = np.column_stack([spine_pts.real, spine_pts.imag])
        chord = pts[-1] - pts[0]
        clen = float(np.linalg.norm(chord))
        if clen < 22.0 or clen / max(tot_len, 1e-6) < 0.45:
            continue
        full_w = hl + hr
        peak_i = int(np.argmax(full_w))
        peak_u = peak_i / max(len(full_w) - 1, 1)
        if peak_u > 0.55:
            pts = pts[::-1]
            full_w = full_w[::-1]
            peak_u = 1.0 - peak_u
            chord = pts[-1] - pts[0]
        ux, uy = chord[0] / clen, chord[1] / clen
        nx, ny = -uy, ux
        rel = pts - pts[0]
        signed_arch = rel[:, 0] * nx + rel[:, 1] * ny
        arch = float(signed_arch[int(np.argmax(np.abs(signed_arch)))])
        plumes.append(
            _Plume(
                stroke_id=st.id,
                p0=pts[0],
                p1=pts[-1],
                length_px=tot_len,
                chord_px=clen,
                angle_deg=math.degrees(math.atan2(uy, ux)),
                arch_px=arch,
                peak_width_px=float(np.percentile(full_w, 95)),
                peak_u=peak_u,
            )
        )

    if len(plumes) < 3:
        return []

    # Filter to substantial primary plumes (excluding short background hairlines/stippling)
    if len(plumes) >= 6:
        len_q45 = float(np.percentile([p.length_px for p in plumes], 45))
        w_q40 = float(np.percentile([p.peak_width_px for p in plumes], 40))
        primary = [p for p in plumes if p.length_px >= max(36.0, len_q45) and p.peak_width_px >= max(1.4, w_q40)]
        if len(primary) >= 3:
            plumes = primary

    # Sort plumes by unwrapped chord orientation to capture fan ordering
    # Use length-weighted circular mean angle as reference
    ang_rads = np.array([math.radians(p.angle_deg) for p in plumes], dtype=np.float64)
    w_ang = np.array([p.length_px * p.peak_width_px for p in plumes], dtype=np.float64)
    mean_ang = math.atan2(float(np.sum(w_ang * np.sin(ang_rads))), float(np.sum(w_ang * np.cos(ang_rads))))
    rel_angs = np.array([math.degrees(wrap_pi(a - mean_ang)) for a in ang_rads], dtype=np.float64)
    # Keep dominant angular cluster within +-55 deg of weighted circular mean
    keep = np.abs(rel_angs) <= 55.0
    if int(np.sum(keep)) < 3:
        return []
    sub = [plumes[i] for i in np.where(keep)[0]]
    sub_rel = rel_angs[keep]
    order = np.argsort(sub_rel)
    seq = [sub[int(i)] for i in order]
    ordered_angs = sub_rel[order]

    lengths = np.array([p.length_px for p in seq], dtype=np.float64)
    arches = np.array([abs(p.arch_px) for p in seq], dtype=np.float64)
    widths = np.array([p.peak_width_px for p in seq], dtype=np.float64)
    peak_us = np.array([p.peak_u for p in seq], dtype=np.float64)
    roots = np.array([p.p0 for p in seq], dtype=np.float64)

    ang_diffs = np.diff(ordered_angs)
    root_steps = np.hypot(np.diff(roots[:, 0]), np.diff(roots[:, 1]))
    mean_len = float(np.mean(lengths))
    len_ratios = lengths[1:] / np.maximum(lengths[:-1], 1e-4)
    arch_over_len = arches / np.maximum(lengths, 1e-4)

    r_al, sl_al, ic_al, _ = _safe_pearson(lengths, arches)
    r_wl, sl_wl, ic_wl, _ = _safe_pearson(lengths, widths)

    return [
        {
            "fan_count": len(seq),
            "mean_length_px": round(mean_len, 2),
            "total_spread_deg": round(float(ordered_angs[-1] - ordered_angs[0]), 2),
            "divergence_deg_per_stroke": round(float(np.median(ang_diffs)), 3),
            "length_progression_ratios": [round(float(v), 4) for v in (lengths / max(float(np.max(lengths)), 1e-4))],
            "length_step_ratio_median": round(float(np.median(len_ratios)), 4),
            "arch_over_length_mean": round(float(np.mean(arch_over_len)), 4),
            "arch_over_length_std": round(float(np.std(arch_over_len)), 4),
            "anchor_spacing_over_length": round(float(np.median(root_steps)) / max(mean_len, 1e-4), 4),
            "peak_width_u_mean": round(float(np.mean(peak_us)), 4),
            "arch_vs_length_corr": round(r_al, 4),
            "arch_vs_length_slope": round(sl_al, 4),
            "width_vs_length_corr": round(r_wl, 4),
            "width_vs_length_slope": round(sl_wl, 5),
            "length_samples": [round(float(v), 2) for v in lengths],
            "arch_samples": [round(float(v), 2) for v in arches],
            "width_samples": [round(float(v), 3) for v in widths],
        }
    ]


def measure_crossings_and_transitions(doc: DeplumeDocument) -> dict[str, Any]:
    """Measure crossing angles, crossing width contrasts, and inter-stroke transition continuity."""
    mat_strokes = materialize_strokes(doc)
    pens = doc.pen_map()

    expanded = []
    lines: list[LineString] = []
    pts_list: list[np.ndarray] = []
    tans_list: list[np.ndarray] = []
    widths_list: list[np.ndarray] = []
    lengths_list: list[float] = []

    for st in mat_strokes:
        pen = pens.get(st.pen_id, pens["default"])
        _, spine_pts, _, _, arc_s, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=11)
        if len(spine_pts) < 4:
            continue
        pts = np.column_stack([spine_pts.real, spine_pts.imag])
        dxy = np.gradient(pts, axis=0)
        dm = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-8)
        tans = dxy / dm[:, None]
        ws = hl + hr
        expanded.append(st)
        lines.append(LineString(pts))
        pts_list.append(pts)
        tans_list.append(tans)
        widths_list.append(ws)
        lengths_list.append(float(arc_s[-1]))

    crossing_angles: list[float] = []
    crossing_contrasts: list[float] = []
    crossing_min_widths: list[float] = []

    n = len(expanded)
    for i in range(n):
        for j in range(i + 1, n):
            if not lines[i].intersects(lines[j]):
                continue
            inter = lines[i].intersection(lines[j])
            geom_pts = []
            if inter.geom_type == "Point":
                geom_pts.append((inter.x, inter.y))
            elif inter.geom_type == "MultiPoint":
                geom_pts.extend((g.x, g.y) for g in inter.geoms)
            elif inter.geom_type == "GeometryCollection":
                for g in inter.geoms:
                    if g.geom_type == "Point":
                        geom_pts.append((g.x, g.y))
            for ix, iy in geom_pts[:3]:
                qi = np.array([ix, iy])
                idx_i = int(np.argmin(np.hypot(pts_list[i][:, 0] - qi[0], pts_list[i][:, 1] - qi[1])))
                idx_j = int(np.argmin(np.hypot(pts_list[j][:, 0] - qi[0], pts_list[j][:, 1] - qi[1])))
                dot = abs(float(np.clip(np.dot(tans_list[i][idx_i], tans_list[j][idx_j]), -1.0, 1.0)))
                ang_deg = math.degrees(math.acos(dot))
                wi = float(widths_list[i][idx_i])
                wj = float(widths_list[j][idx_j])
                crossing_angles.append(ang_deg)
                crossing_contrasts.append(max(wi, wj) / max(min(wi, wj), 0.25))
                crossing_min_widths.append(min(wi, wj))

    # Also include explicit document crossings if geometric intersection found fewer
    ambiguous_crossings = sum(1 for x in doc.crossings if x.ambiguous)
    crossing_entropies = [float(x.entropy) for x in doc.crossings]

    # Measure near-endpoint transitions (joins between strokes where endpoints meet within 12 px)
    join_tan_diffs: list[float] = []
    join_width_ratios: list[float] = []
    join_len_ratios: list[float] = []
    endpoints: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
    for i in range(n):
        if expanded[i].closed:
            continue
        # Outward unit tangent at start (-t0) and end (+t1)
        endpoints.append((i, pts_list[i][0], -tans_list[i][0], float(widths_list[i][0]), lengths_list[i]))
        endpoints.append((i, pts_list[i][-1], tans_list[i][-1], float(widths_list[i][-1]), lengths_list[i]))

    for a_idx in range(len(endpoints)):
        si, pa, ta, wa, la = endpoints[a_idx]
        for b_idx in range(a_idx + 1, len(endpoints)):
            sj, pb, tb, wb, lb = endpoints[b_idx]
            if si == sj:
                continue
            d = float(np.linalg.norm(pa - pb))
            if d <= 12.0:
                # Smooth continuation means ta and tb point nearly opposite (dot ≈ -1)
                dot = float(np.clip(np.dot(ta, -tb), -1.0, 1.0))
                join_tan_diffs.append(math.degrees(math.acos(dot)))
                join_width_ratios.append(max(wa, wb) / max(min(wa, wb), 0.25))
                join_len_ratios.append(max(la, lb) / max(min(la, lb), 1.0))

    r_xc, sl_xc, ic_xc, _ = (
        _safe_pearson(np.asarray(crossing_angles), np.asarray(crossing_contrasts))
        if len(crossing_angles) >= 3
        else (0.0, 0.0, 1.0, 0.0)
    )

    return {
        "geometric_crossing_count": len(crossing_angles),
        "recorded_crossing_count": len(doc.crossings),
        "ambiguous_crossing_count": ambiguous_crossings,
        "crossing_entropy_mean": round(float(np.mean(crossing_entropies)), 4) if crossing_entropies else 0.0,
        "crossing_angles_deg": [round(a, 2) for a in crossing_angles],
        "crossing_angle_median_deg": round(float(np.median(crossing_angles)), 2) if crossing_angles else None,
        "crossing_angle_q10_deg": round(float(np.percentile(crossing_angles, 10)), 2) if crossing_angles else None,
        "crossing_width_contrasts": [round(c, 3) for c in crossing_contrasts],
        "crossing_width_contrast_median": round(float(np.median(crossing_contrasts)), 3) if crossing_contrasts else None,
        "crossing_angle_vs_contrast_corr": round(r_xc, 4),
        "transition_join_count": len(join_tan_diffs),
        "join_tangent_diffs_deg": [round(v, 2) for v in join_tan_diffs],
        "join_width_ratios": [round(v, 3) for v in join_width_ratios],
        "join_length_ratios": [round(v, 3) for v in join_len_ratios],
    }


def measure_document_constraints(
    doc: DeplumeDocument,
    *,
    motif_kind: str | None = None,
    min_stroke_len_px: float = 10.0,
) -> dict[str, Any]:
    """Extract all kinematic, nib-dynamics, motif-geometry, and crossing measurements from a document."""
    pens = doc.pen_map()
    mat_strokes = materialize_strokes(doc)
    kins: list[StrokeKinematics] = []
    samples: list[StrokeSamples] = []
    for st in mat_strokes:
        pen = pens.get(st.pen_id, pens["default"])
        res = sample_stroke_kinematics(st, pen)
        if res is None:
            continue
        kin, smp = res
        if kin.length_px < min_stroke_len_px:
            continue
        kins.append(kin)
        samples.append(smp)

    nib_coupling = fit_nib_kinematic_coupling(samples)
    loop_trains = measure_loop_train_metrics(doc)
    nested_whorls = measure_nested_whorl_metrics(doc)
    feather_fans = measure_feather_fan_metrics(doc)
    crossings = measure_crossings_and_transitions(doc)

    # Stroke-level curvature vs curvature-derivative correlation
    k_rms = np.array([k.kappa_norm_rms for k in kins], dtype=np.float64)
    dk_rms = np.array([k.dkappa_norm_rms for k in kins], dtype=np.float64)
    r_kdk, sl_kdk, ic_kdk, res_kdk = (
        _safe_pearson(np.log1p(k_rms), np.log1p(dk_rms)) if len(kins) >= 3 else (0.0, 0.0, 0.0, 0.0)
    )

    dir_amb_frac = float(np.mean([1.0 if k.direction_ambiguous else 0.0 for k in kins])) if kins else 0.0

    return {
        "document_name": doc.name,
        "motif_kind": motif_kind,
        "stroke_count_measured": len(kins),
        "direction_ambiguous_fraction": round(dir_amb_frac, 4),
        "strokes": [k.to_dict() for k in kins],
        "nib_coupling": nib_coupling,
        "kappa_vs_dkappa_log": {
            "pearson_r": round(r_kdk, 4),
            "slope": round(sl_kdk, 4),
            "intercept": round(ic_kdk, 4),
            "residual_std": round(res_kdk, 4),
            "n": len(kins),
        },
        "loop_trains": loop_trains,
        "nested_whorls": nested_whorls,
        "feather_fans": feather_fans,
        "crossings_and_transitions": crossings,
    }


def isolate_strokes_by_ids(
    doc: DeplumeDocument,
    stroke_ids: Sequence[str],
    *,
    name: str | None = None,
    description: str | None = None,
) -> DeplumeDocument:
    """Extract a sub-document containing only the selected intact stroke IDs in the exact same coordinate frame.

    Preserves asymmetric width profiles, terminals, pens, and all crossing records whose
    participating strokes overlap the selected set.
    """
    keep = set(stroke_ids)
    kept_strokes = [st.model_copy(deep=True) for st in doc.strokes if st.id in keep]
    kept_crossings = [
        x.model_copy(deep=True)
        for x in doc.crossings
        if any(sid in keep for sid in x.stroke_ids)
        or sum(1 for a in x.arms if a.fragment_id in keep) >= 2
    ]
    meta = dict(doc.metadata)
    meta["isolated_stroke_ids"] = list(stroke_ids)
    meta["isolated_from_total_strokes"] = len(doc.strokes)
    return DeplumeDocument(
        name=name or f"{doc.name}_isolated",
        description=description or f"Isolated intact motif strokes from {doc.name}",
        canvas=doc.canvas.model_copy(deep=True),
        pens=[p.model_copy(deep=True) for p in doc.pens],
        strokes=kept_strokes,
        rules=[],
        crossings=kept_crossings,
        metadata=meta,
    )

