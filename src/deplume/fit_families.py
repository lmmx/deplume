"""Generic revised procedural motif families, regime-conditioned width models, and direct trajectory fitting.

Separates motif-specific (instance/scaffold) parameters from population-level (style)
constraints for four ornamental penmanship families:

1. ``ContinuousWhorlModel`` — single unbroken multi-turn calligraphic spiral with
   per-turn scale decay, local-frame center drift, angular drift, and 360-deg periodic
   one-sided pointed-nib shading.
2. ``IntrinsicFeatherFanModel`` — shared-origin graded plume fan parameterized by
   intrinsic polynomial curvature ``kappa(u) * L = phi0 + phi1*(2u-1) + phi2*(6u^2-6u+1)``
   (capturing both gentle S-swept radiating fans and dramatic 90-210 deg curled J-hook fans)
   with Regime-2 asymmetric arc-length pressure envelope + local shading alignment.
3. ``ContinuousLoopTrainModel`` — curved-carrier continuous trochoidal coil (or overlapping
   ovals) with nonlinear radius taper, axial tilt progression, and 360-deg periodic shading.
4. ``ConstrainedSweepModel`` — compact smooth Hobby G2 sweeps with Regime-2 pressure +
   orientation shading.

All fitting operators optimize directly against isolated target trajectories in the exact
same coordinate frame (centerline Chamfer, tangent error, curvature, width profile, and
crossing topology) with zero corpus-specific constants.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .analysis import measure_crossings_and_transitions, sample_stroke_kinematics
from .evaluate import compare_alphas
from .geometry import fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .procedural import materialize_strokes
from .render import render_document_alpha
from .schema import CanvasSpec, DeplumeDocument, KnotSpec, PenSpec, StrokeSpec, TerminalSpec, WidthSample
from .stroke import sample_stroke_spine_and_widths


# ---------------------------------------------------------------------------
# Regime-conditioned width evaluation (validated against measured w(u))
# ---------------------------------------------------------------------------


def eval_asym_pressure_envelope(
    u: np.ndarray,
    u_peak: float = 0.36,
    sig_l: float = 0.22,
    sig_r: float = 0.28,
    env_power: float = 1.6,
    end_taper_pow: float = 0.40,
) -> np.ndarray:
    """Smooth asymmetric arc-length pressure envelope in ``[0, 1]`` for open shaded strokes."""
    uu = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    diff = uu - float(np.clip(u_peak, 0.08, 0.92))
    sig = np.where(diff < 0.0, max(float(sig_l), 0.06), max(float(sig_r), 0.06))
    bell = np.exp(-0.5 * (np.abs(diff) / sig) ** max(float(env_power), 0.8))
    end_t = np.sin(math.pi * uu) ** max(float(end_taper_pow), 0.15)
    return bell * (0.20 + 0.80 * end_t)


def eval_pointed_nib_directed(
    theta_rad: np.ndarray,
    theta_shade_deg: float,
    nib_exponent: float = 1.6,
) -> np.ndarray:
    """360-deg periodic one-sided pointed-flex shading response ``max(0, cos(theta - theta_shade))^gamma``.

    Models the physical asymmetry of a flexible steel nib: pulling along ``theta_shade``
    spreads the tines smoothly, whereas pushing in the opposite return direction
    (``theta_shade + 180 deg``) closes the tines to a hairline.
    """
    d = np.asarray(theta_rad, dtype=np.float64) - math.radians(float(theta_shade_deg))
    return np.maximum(0.0, np.cos(d)) ** max(float(nib_exponent), 0.6)


def build_width_profile_from_arrays(
    u: np.ndarray,
    full_w: np.ndarray,
    kappa_norm: np.ndarray | None = None,
    *,
    asym_slope: float = 0.007,
    asym_base: float = 0.0,
    n_samples: int = 32,
    closed: bool = False,
) -> list[WidthSample]:
    """Convert dense ``(u, full_w, kappa_norm)`` arrays into a compact C2 ``WidthSample`` list."""
    uq = np.linspace(0.0, 1.0, max(8, n_samples))
    wq = np.maximum(0.35, np.interp(uq, u, full_w))
    if kappa_norm is not None and len(kappa_norm) == len(u):
        kq = np.clip(np.interp(uq, u, kappa_norm), -15.0, 15.0)
        asym = np.clip(asym_base + asym_slope * kq, -0.30, 0.30)
    else:
        asym = np.full_like(uq, float(np.clip(asym_base, -0.30, 0.30)))
    wls = np.maximum(0.18, wq * (0.5 + 0.5 * asym))
    wrs = np.maximum(0.18, wq * (0.5 - 0.5 * asym))
    if closed and len(uq) >= 2:
        wl0 = 0.5 * (wls[0] + wls[-1])
        wr0 = 0.5 * (wrs[0] + wrs[-1])
        wls[0] = wls[-1] = wl0
        wrs[0] = wrs[-1] = wr0
    return [
        WidthSample(u=round(float(uv), 5), wl=round(float(wl), 4), wr=round(float(wr), 4))
        for uv, wl, wr in zip(uq, wls, wrs)
    ]


# ---------------------------------------------------------------------------
# Direct trajectory evaluation (geometrically corresponding strokes!)
# ---------------------------------------------------------------------------


def _sample_doc_dense(doc: DeplumeDocument, step_px: float = 2.0) -> dict[str, np.ndarray]:
    """Densely sample all materialized strokes in ``doc`` at ~``step_px`` arc spacing."""
    pens = doc.pen_map()
    pts_all, tan_all, k_all, w_all, asym_all = [], [], [], [], []
    total_len = 0.0
    for st in materialize_strokes(doc):
        pen = pens.get(st.pen_id, pens["default"])
        _, pts, tans, kappas, s, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=25)
        if len(pts) < 3 or float(s[-1]) < 2.0:
            continue
        L = float(s[-1])
        total_len += L
        n_q = max(8, min(600, int(round(L / max(step_px, 0.5))) + 1))
        sq = np.linspace(0.0, L, n_q)
        px = np.interp(sq, s, pts.real)
        py = np.interp(sq, s, pts.imag)
        tx = np.interp(sq, s, tans.real)
        ty = np.interp(sq, s, tans.imag)
        tm = np.maximum(np.hypot(tx, ty), 1e-9)
        kq = np.clip(np.interp(sq, s, kappas), -0.5, 0.5)
        wl = np.interp(sq, s, hl)
        wr = np.interp(sq, s, hr)
        wf = np.maximum(wl + wr, 0.2)
        pts_all.append(np.column_stack([px, py]))
        tan_all.append(np.column_stack([tx / tm, ty / tm]))
        k_all.append(kq)
        w_all.append(wf)
        asym_all.append((wl - wr) / wf)

    if not pts_all:
        empty2 = np.empty((0, 2), dtype=np.float64)
        empty1 = np.empty(0, dtype=np.float64)
        return {"pts": empty2, "tans": empty2, "kappa": empty1, "width": empty1, "asym": empty1, "total_len": 0.0}
    return {
        "pts": np.vstack(pts_all),
        "tans": np.vstack(tan_all),
        "kappa": np.concatenate(k_all),
        "width": np.concatenate(w_all),
        "asym": np.concatenate(asym_all),
        "total_len": total_len,
    }


def evaluate_motif_fit(
    target_doc: DeplumeDocument,
    cand_doc: DeplumeDocument,
    *,
    free_param_count: int = 0,
    include_raster: bool = True,
) -> dict[str, Any]:
    """Evaluate trajectory reconstruction error between geometrically corresponding target and candidate motifs."""
    t_s = _sample_doc_dense(target_doc, step_px=2.0)
    c_s = _sample_doc_dense(cand_doc, step_px=2.0)
    if len(t_s["pts"]) == 0 or len(c_s["pts"]) == 0:
        return {
            "chamfer_mean_px": 999.0,
            "chamfer_p95_px": 999.0,
            "target_to_cand_mean_px": 999.0,
            "cand_to_target_mean_px": 999.0,
            "tangent_mae_deg": 90.0,
            "kappa_abs_mae": 1.0,
            "width_mae_px": 99.0,
            "width_r2": -1.0,
            "asymmetry_mae": 1.0,
            "length_ratio": 0.0,
            "soft_iou": 0.0,
            "bd_mean_px": 999.0,
            "crossing_count_target": 0,
            "crossing_count_cand": 0,
            "free_param_count": free_param_count,
        }

    tree_c = cKDTree(c_s["pts"])
    tree_t = cKDTree(t_s["pts"])
    d_tc, idx_tc = tree_c.query(t_s["pts"])
    d_ct, idx_ct = tree_t.query(c_s["pts"])
    both_d = np.concatenate([d_tc, d_ct])

    # Bidirectional tangent error (modulo 180 deg)
    dot_tc = np.abs(np.sum(t_s["tans"] * c_s["tans"][idx_tc], axis=1))
    dot_ct = np.abs(np.sum(c_s["tans"] * t_s["tans"][idx_ct], axis=1))
    ang_err = np.degrees(np.arccos(np.clip(np.concatenate([dot_tc, dot_ct]), 0.0, 1.0)))

    # Scale-normalized curvature magnitude MAE (normalized by motif bounding diagonal)
    diag = max(float(np.hypot(np.ptp(t_s["pts"][:, 0]), np.ptp(t_s["pts"][:, 1]))), 20.0)
    k_mae = float(np.mean(np.abs(np.abs(t_s["kappa"]) - np.abs(c_s["kappa"][idx_tc])))) * diag

    # Matched width MAE & R^2 on target trajectory
    w_true = t_s["width"]
    w_pred = c_s["width"][idx_tc]
    w_mae = float(np.mean(np.abs(w_true - w_pred)))
    ss_tot = float(np.sum((w_true - np.mean(w_true)) ** 2)) + 1e-9
    ss_res = float(np.sum((w_true - w_pred) ** 2))
    w_r2 = float(1.0 - ss_res / ss_tot)
    asym_mae = float(np.mean(np.abs(t_s["asym"] - c_s["asym"][idx_tc])))

    # Crossing topology comparison (including self-crossings via segment count)
    cx_t = measure_crossings_and_transitions(target_doc)
    cx_c = measure_crossings_and_transitions(cand_doc)

    out: dict[str, Any] = {
        "chamfer_mean_px": round(float(np.mean(both_d)), 3),
        "chamfer_p95_px": round(float(np.percentile(both_d, 95)), 3),
        "target_to_cand_mean_px": round(float(np.mean(d_tc)), 3),
        "cand_to_target_mean_px": round(float(np.mean(d_ct)), 3),
        "tangent_mae_deg": round(float(np.mean(ang_err)), 2),
        "kappa_norm_mae": round(k_mae, 4),
        "width_mae_px": round(w_mae, 3),
        "width_r2": round(max(-1.0, min(1.0, w_r2)), 4),
        "asymmetry_mae": round(asym_mae, 4),
        "length_ratio": round(c_s["total_len"] / max(t_s["total_len"], 1.0), 4),
        "crossing_count_target": int(cx_t["geometric_crossing_count"]),
        "crossing_count_cand": int(cx_c["geometric_crossing_count"]),
        "crossing_angle_med_target": cx_t["crossing_angle_median_deg"],
        "crossing_angle_med_cand": cx_c["crossing_angle_median_deg"],
        "free_param_count": int(free_param_count),
    }

    if include_raster:
        w_img = max(64, int(round(target_doc.canvas.width)))
        h_img = max(64, int(round(target_doc.canvas.height)))
        a_t = render_document_alpha(target_doc, width=w_img, height=h_img)
        a_c = render_document_alpha(cand_doc, width=w_img, height=h_img)
        rm = compare_alphas(a_t, a_c)
        out["soft_iou"] = rm["soft_iou"]
        out["iou_05"] = rm["iou_05"]
        out["bd_mean_px"] = rm["bd_mean_px"]
    return out


# ---------------------------------------------------------------------------
# Family 1: Continuous Multi-Turn Calligraphic Spiral Whorl
# ---------------------------------------------------------------------------


@dataclass
class ContinuousWhorlParams:
    # Instance (motif-specific) parameters
    cx: float
    cy: float
    rx_outer: float
    rotation_deg: float
    turns: float
    phase_start_deg: float
    handedness: int  # +1 or -1
    theta_shade_deg: float
    w_hair: float
    w_swell: float
    # Population-level (style) parameters
    aspect_ratio: float = 1.65  # rx / ry
    scale_step: float = 0.68  # per-turn radial decay
    drift_x_norm: float = 0.0  # per-turn drift along local oval major axis / rx_outer
    drift_y_norm: float = 0.0  # per-turn drift along local oval minor axis / rx_outer
    rotation_drift_deg: float = 0.0
    width_decay_step: float = 0.85
    nib_exponent: float = 1.6
    asym_slope: float = 0.007

    def instance_dict(self) -> dict[str, Any]:
        return {
            "cx": round(self.cx, 3),
            "cy": round(self.cy, 3),
            "rx_outer": round(self.rx_outer, 3),
            "rotation_deg": round(self.rotation_deg, 2),
            "turns": round(self.turns, 3),
            "phase_start_deg": round(self.phase_start_deg, 2),
            "handedness": int(self.handedness),
            "theta_shade_deg": round(self.theta_shade_deg, 2),
            "w_hair": round(self.w_hair, 3),
            "w_swell": round(self.w_swell, 3),
        }

    def style_dict(self) -> dict[str, Any]:
        return {
            "aspect_ratio": round(self.aspect_ratio, 4),
            "scale_step": round(self.scale_step, 4),
            "drift_x_norm": round(self.drift_x_norm, 4),
            "drift_y_norm": round(self.drift_y_norm, 4),
            "rotation_drift_deg": round(self.rotation_drift_deg, 2),
            "width_decay_step": round(self.width_decay_step, 4),
            "nib_exponent": round(self.nib_exponent, 3),
            "asym_slope": round(self.asym_slope, 5),
        }


def _eval_whorl_samples(p: ContinuousWhorlParams, n_per_turn: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate dense ``(pts_xy, unit_tans, full_w, turn_t)`` along the continuous spiral."""
    turns = max(0.5, float(p.turns))
    n = max(24, int(math.ceil(turns * n_per_turn)) + 1)
    t = np.linspace(0.0, turns, n)
    h = 1.0 if p.handedness >= 0 else -1.0
    phi = math.radians(p.phase_start_deg) + 2.0 * math.pi * h * t
    scale = np.clip(p.scale_step, 0.35, 0.96) ** t
    rx = max(4.0, p.rx_outer) * scale
    ry = rx / max(1.05, float(p.aspect_ratio))

    th0 = math.radians(p.rotation_deg)
    c0, s0 = math.cos(th0), math.sin(th0)
    # Drift defined in oval's local rotated coordinate frame (orientation-invariant!)
    dcx_world = p.rx_outer * (p.drift_x_norm * c0 - p.drift_y_norm * s0)
    dcy_world = p.rx_outer * (p.drift_x_norm * s0 + p.drift_y_norm * c0)
    cx_t = p.cx + dcx_world * t
    cy_t = p.cy + dcy_world * t

    rot_t = th0 + np.radians(p.rotation_drift_deg) * t
    cr, sr = np.cos(rot_t), np.sin(rot_t)
    lx = rx * np.cos(phi)
    ly = ry * np.sin(phi)
    x = cx_t + lx * cr - ly * sr
    y = cy_t + lx * sr + ly * cr
    pts = np.column_stack([x, y])

    dxy = np.gradient(pts, axis=0)
    dm = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-8)
    tans = dxy / dm[:, None]
    theta = np.arctan2(tans[:, 1], tans[:, 0])

    # Regime-1 360-deg periodic pointed-nib directed width + turn decay + soft end taper
    dir_resp = eval_pointed_nib_directed(theta, p.theta_shade_deg, p.nib_exponent)
    u = t / max(turns, 1e-6)
    end_fade = np.minimum(1.0, np.minimum(u / 0.04, (1.0 - u) / 0.04)) ** 0.5
    decay = np.clip(p.width_decay_step, 0.45, 1.25) ** t
    w = max(0.35, p.w_hair) + max(0.0, p.w_swell) * decay * dir_resp * end_fade
    return pts, tans, w, t


def synthesize_continuous_whorl(
    p: ContinuousWhorlParams,
    *,
    stroke_id: str = "whorl_spiral",
    group: str = "whorl",
    pen_id: str = "variable",
) -> StrokeSpec:
    """Materialize a ``ContinuousWhorlParams`` into a single unbroken Hobby G2 ``StrokeSpec``."""
    pts, tans, w, t = _eval_whorl_samples(p, n_per_turn=36)
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = max(float(s[-1]), 1e-4)
    u = s / tot

    # 8 knots per turn reproduces elliptical spiral arcs to <0.15 px with Hobby G2 splines
    n_knots = max(7, int(round(max(0.5, p.turns) * 8)) + 1)
    idx_k = np.linspace(0, len(pts) - 1, n_knots).round().astype(int)
    knots = [KnotSpec(x=round(float(pts[i, 0]), 2), y=round(float(pts[i, 1]), 2)) for i in idx_k]

    # Signed scale-normalized curvature along spiral for asymmetric expansion
    dth = np.array([wrap_pi(float(a)) for a in np.diff(np.arctan2(tans[:, 1], tans[:, 0]))])
    kappa = np.concatenate([[0.0], dth / np.maximum(ds, 1e-4)])
    kappa_norm = kappa * tot

    n_wp = max(24, int(round(max(1.0, p.turns) * 18)))
    wp = build_width_profile_from_arrays(u, w, kappa_norm, asym_slope=p.asym_slope, n_samples=n_wp, closed=False)
    tip_r = max(0.22, 0.42 * max(0.35, p.w_hair))
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=wp,
        start_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.04),
        end_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.05),
        metadata={"family": "continuous_whorl", "instance_params": p.instance_dict(), "style_params": p.style_dict()},
    )


def fit_nested_whorl_to_doc(
    target_doc: DeplumeDocument,
    *,
    fixed_style: dict[str, float] | None = None,
) -> tuple[DeplumeDocument, ContinuousWhorlParams, dict[str, Any]]:
    """Directly optimize ``ContinuousWhorlParams`` against an isolated target whorl document."""
    t_s = _sample_doc_dense(target_doc, step_px=2.5)
    pts_t = t_s["pts"]
    tans_t = t_s["tans"]
    w_t = t_s["width"]
    tree_t = cKDTree(pts_t)

    # Estimate initial outer ellipse, turns, and handedness from the primary stroke
    pens = target_doc.pen_map()
    st0 = max(target_doc.strokes, key=lambda s: len(s.knots))
    kin0, smp0 = sample_stroke_kinematics(st0, pens.get(st0.pen_id, pens["default"]), n_samples=200)
    pts0 = np.column_stack([
        np.interp(smp0.u * smp0.length_px, np.linspace(0, smp0.length_px, len(smp0.u)), np.zeros_like(smp0.u)),
        np.zeros_like(smp0.u),
    ])
    _, sp_pts, sp_tans, _, sp_s, sp_hl, sp_hr = sample_stroke_spine_and_widths(st0, pens.get(st0.pen_id, pens["default"]), samples_per_seg=21)
    xy0 = np.column_stack([sp_pts.real, sp_pts.imag])
    w0 = sp_hl + sp_hr
    dxy0 = np.diff(xy0, axis=0)
    angs0 = np.arctan2(dxy0[:, 1], dxy0[:, 0])
    cum_turn = np.concatenate([[0.0, 0.0], np.cumsum([wrap_pi(float(a)) for a in np.diff(angs0)])])
    net_rad = float(cum_turn[-1])
    turns_init = max(1.0, min(6.0, abs(net_rad) / (2.0 * math.pi)))

    # Orient from OUTER (larger radius from centroid) to INNER (smaller radius)
    c_init = np.median(xy0, axis=0)
    r_start = float(np.mean(np.hypot(xy0[: max(5, len(xy0) // 6), 0] - c_init[0], xy0[: max(5, len(xy0) // 6), 1] - c_init[1])))
    r_end = float(np.mean(np.hypot(xy0[-max(5, len(xy0) // 6) :, 0] - c_init[0], xy0[-max(5, len(xy0) // 6) :, 1] - c_init[1])))
    if r_start < r_end:
        xy0 = xy0[::-1]
        w0 = w0[::-1]
        net_rad = -net_rad
        cum_turn = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(cum_turn[::-1])))])
    handed_init = 1 if net_rad >= 0 else -1

    # Fit ellipse to outer first turn (first 360 deg)
    i_t1 = int(np.searchsorted(np.abs(cum_turn), 2.0 * math.pi))
    outer_xy = xy0[: max(15, min(len(xy0), i_t1))]
    ef = fit_ellipse_pca(outer_xy)
    rot_init = ef["angle_deg"]
    rx_init = max(12.0, ef["rx"])
    asp_init = float(np.clip(ef["rx"] / max(ef["ry"], 4.0), 1.15, 2.8))

    # Initial phase_start_deg in local rotated ellipse coordinates
    th_r = math.radians(rot_init)
    dx0, dy0 = xy0[0, 0] - ef["cx"], xy0[0, 1] - ef["cy"]
    lx0 = dx0 * math.cos(th_r) + dy0 * math.sin(th_r)
    ly0 = -dx0 * math.sin(th_r) + dy0 * math.cos(th_r)
    phase_init = math.degrees(math.atan2(ly0 / max(ef["ry"], 1.0), lx0 / max(ef["rx"], 1.0)))

    # Initial 360-deg shading angle from measured stroke tangents & widths
    d_o = np.gradient(xy0, axis=0)
    th_o = np.arctan2(d_o[:, 1], d_o[:, 0])
    w_hair_init = float(np.percentile(w0, 15))
    w_swell_init = max(0.5, float(np.percentile(w0, 96) - w_hair_init))
    best_sh_deg, best_sh_c = 0.0, -1e9
    for deg in range(-180, 180, 5):
        f = eval_pointed_nib_directed(th_o, float(deg), 1.6)
        c = float(np.corrcoef(f, w0)[0, 1]) if np.std(f) > 1e-6 and np.std(w0) > 1e-6 else 0.0
        if c > best_sh_c:
            best_sh_c, best_sh_deg = c, float(deg)

    def unpack(vec: np.ndarray) -> ContinuousWhorlParams:
        if fixed_style is None:
            return ContinuousWhorlParams(
                cx=float(vec[0]),
                cy=float(vec[1]),
                rx_outer=max(10.0, float(vec[2])),
                rotation_deg=float(vec[3]),
                turns=float(np.clip(vec[4], 0.8, 6.5)),
                phase_start_deg=float(vec[5]),
                handedness=handed_init,
                theta_shade_deg=float(vec[6]),
                w_hair=float(np.clip(vec[7], 0.4, 8.0)),
                w_swell=float(np.clip(vec[8], 0.0, 25.0)),
                aspect_ratio=float(np.clip(vec[9], 1.08, 3.2)),
                scale_step=float(np.clip(vec[10], 0.45, 0.92)),
                drift_x_norm=float(np.clip(vec[11], -0.35, 0.35)),
                drift_y_norm=float(np.clip(vec[12], -0.35, 0.35)),
                rotation_drift_deg=float(np.clip(vec[13], -22.0, 22.0)),
                width_decay_step=float(np.clip(vec[14], 0.50, 1.25)),
                nib_exponent=float(np.clip(vec[15], 0.8, 3.5)),
                asym_slope=0.007,
            )
        return ContinuousWhorlParams(
            cx=float(vec[0]),
            cy=float(vec[1]),
            rx_outer=max(10.0, float(vec[2])),
            rotation_deg=float(vec[3]),
            turns=float(np.clip(vec[4], 0.8, 6.5)),
            phase_start_deg=float(vec[5]),
            handedness=handed_init,
            theta_shade_deg=float(vec[6]),
            w_hair=float(np.clip(vec[7], 0.4, 8.0)),
            w_swell=float(np.clip(vec[8], 0.0, 25.0)),
            aspect_ratio=float(fixed_style["aspect_ratio"]),
            scale_step=float(fixed_style["scale_step"]),
            drift_x_norm=float(fixed_style["drift_x_norm"]),
            drift_y_norm=float(fixed_style["drift_y_norm"]),
            rotation_drift_deg=float(fixed_style["rotation_drift_deg"]),
            width_decay_step=float(fixed_style["width_decay_step"]),
            nib_exponent=float(fixed_style["nib_exponent"]),
            asym_slope=float(fixed_style.get("asym_slope", 0.007)),
        )

    def loss(vec: np.ndarray) -> float:
        p = unpack(vec)
        pts_c, tans_c, w_c, _ = _eval_whorl_samples(p, n_per_turn=30)
        tree_c = cKDTree(pts_c)
        d_tc, idx_tc = tree_c.query(pts_t)
        d_ct, idx_ct = tree_t.query(pts_c)
        ch = 0.5 * (float(np.mean(d_tc)) + float(np.mean(d_ct)))
        dot_tc = np.abs(np.sum(tans_t * tans_c[idx_tc], axis=1))
        tan_pen = float(np.mean(1.0 - np.clip(dot_tc, 0.0, 1.0))) * 18.0
        w_mae = float(np.mean(np.abs(w_t - w_c[idx_tc])))
        return ch + tan_pen + 1.8 * w_mae

    if fixed_style is None:
        x0 = np.array([
            ef["cx"], ef["cy"], rx_init, rot_init, turns_init, phase_init,
            best_sh_deg, w_hair_init, w_swell_init,
            asp_init, 0.68, 0.0, 0.0, 0.0, 0.85, 1.6,
        ], dtype=np.float64)
        n_free = 16
    else:
        x0 = np.array([
            ef["cx"], ef["cy"], rx_init, rot_init, turns_init, phase_init,
            best_sh_deg, w_hair_init, w_swell_init,
        ], dtype=np.float64)
        n_free = 9

    res = minimize(loss, x0, method="Powell", options={"maxiter": 60, "ftol": 1e-3, "xtol": 1e-2})
    res2 = minimize(loss, res.x, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-2, "fatol": 1e-3})
    p_opt = unpack(res2.x if res2.fun <= res.fun else res.x)

    st_fit = synthesize_continuous_whorl(p_opt, stroke_id=f"{target_doc.name}_whorl_fit")
    doc_fit = DeplumeDocument(
        name=f"{target_doc.name}_{'pooled' if fixed_style else 'best'}_fit",
        description="Direct continuous-spiral whorl fit",
        canvas=target_doc.canvas.model_copy(),
        pens=[PenSpec(id="variable", kind="variable_width")],
        strokes=[st_fit],
        metadata={"family": "continuous_whorl", "mode": "pooled_style" if fixed_style else "best_specimen", "instance_params": p_opt.instance_dict(), "style_params": p_opt.style_dict()},
    )
    metrics = evaluate_motif_fit(target_doc, doc_fit, free_param_count=n_free)
    return doc_fit, p_opt, metrics


# ---------------------------------------------------------------------------
# Family 2: Shared-Origin Intrinsic-Curvature Feather Fan
# ---------------------------------------------------------------------------


@dataclass
class IntrinsicFeatherFanParams:
    # Instance (motif-specific) parameters
    anchor_pts: list[tuple[float, float]]  # 3-knot shared curved origin spine
    count: int
    angle_start_deg: float
    angle_mid_deg: float
    angle_end_deg: float
    length_start: float
    length_mid: float
    length_end: float
    turn_sign: float  # +1 or -1
    turn_mean_rad: float  # average net turning magnitude (rad)
    w_hair: float
    w_swell: float
    theta_shade_deg: float
    # Population-level (style) parameters
    turn_start_ratio: float = 0.85  # turn_start / turn_mean
    turn_end_ratio: float = 1.15  # turn_end / turn_mean
    clothoid_phi1: float = 0.0  # curvature acceleration along plume (normalized by turn)
    inflect_phi2: float = 0.0  # S-inflection / mid-arch concentration
    u_peak: float = 0.36
    sig_l: float = 0.22
    sig_r: float = 0.28
    env_power: float = 1.6
    dir_mod_weight: float = 0.30
    nib_exponent: float = 1.6
    width_len_exp: float = 0.65
    asym_slope: float = 0.007

    def instance_dict(self) -> dict[str, Any]:
        return {
            "anchor_pts": [[round(x, 2), round(y, 2)] for x, y in self.anchor_pts],
            "count": int(self.count),
            "angle_start_deg": round(self.angle_start_deg, 2),
            "angle_mid_deg": round(self.angle_mid_deg, 2),
            "angle_end_deg": round(self.angle_end_deg, 2),
            "length_start": round(self.length_start, 2),
            "length_mid": round(self.length_mid, 2),
            "length_end": round(self.length_end, 2),
            "turn_sign": float(self.turn_sign),
            "turn_mean_rad": round(self.turn_mean_rad, 4),
            "w_hair": round(self.w_hair, 3),
            "w_swell": round(self.w_swell, 3),
            "theta_shade_deg": round(self.theta_shade_deg, 2),
        }

    def style_dict(self) -> dict[str, Any]:
        return {
            "turn_start_ratio": round(self.turn_start_ratio, 4),
            "turn_end_ratio": round(self.turn_end_ratio, 4),
            "clothoid_phi1": round(self.clothoid_phi1, 4),
            "inflect_phi2": round(self.inflect_phi2, 4),
            "u_peak": round(self.u_peak, 4),
            "sig_l": round(self.sig_l, 4),
            "sig_r": round(self.sig_r, 4),
            "env_power": round(self.env_power, 3),
            "dir_mod_weight": round(self.dir_mod_weight, 4),
            "nib_exponent": round(self.nib_exponent, 3),
            "width_len_exp": round(self.width_len_exp, 4),
            "asym_slope": round(self.asym_slope, 5),
        }


def _quad_interp(a0: float, am: float, a1: float, v: float) -> float:
    """Quadratic Lagrange interpolation through ``(0, a0), (0.5, am), (1, a1)``."""
    return (1.0 - v) * (1.0 - 2.0 * v) * a0 + 4.0 * v * (1.0 - v) * am + v * (2.0 * v - 1.0) * a1


def _integrate_intrinsic_plume(
    x0: float,
    y0: float,
    theta0_rad: float,
    length: float,
    phi0: float,
    phi1: float,
    phi2: float,
    n_pts: int = 41,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate ``kappa_norm(u) = phi0 + phi1*(2u-1) + phi2*(6u^2-6u+1)`` into exact arc-length points."""
    u = np.linspace(0.0, 1.0, n_pts)
    # Analytic integral of kappa_norm(u):
    # int_0^u (phi0 + phi1*(2t-1) + phi2*(6t^2-6t+1)) dt = phi0*u + phi1*(u^2-u) + phi2*(2u^3-3u^2+u)
    psi = theta0_rad + phi0 * u + phi1 * (u * u - u) + phi2 * (2.0 * u**3 - 3.0 * u**2 + u)
    kappa_norm = phi0 + phi1 * (2.0 * u - 1.0) + phi2 * (6.0 * u**2 - 6.0 * u + 1.0)
    du = 1.0 / max(n_pts - 1, 1)
    ct = np.cos(psi)
    st = np.sin(psi)
    # Trapezoidal cumulative integration for sub-0.05 px accuracy
    dx = 0.5 * (ct[:-1] + ct[1:]) * (length * du)
    dy = 0.5 * (st[:-1] + st[1:]) * (length * du)
    x = np.concatenate([[x0], x0 + np.cumsum(dx)])
    y = np.concatenate([[y0], y0 + np.cumsum(dy)])
    return np.column_stack([x, y]), psi, kappa_norm


def _eval_fan_plumes(p: IntrinsicFeatherFanParams, n_pts: int = 33) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return list of ``(pts_xy, psi, kappa_norm, full_w)`` for every plume in the fan."""
    anc = [KnotSpec(x=ax, y=ay) for ax, ay in p.anchor_pts]
    segs = solve_hobby_spline(anc, closed=False) if len(anc) >= 2 else []
    if segs:
        a_pts, _, a_s = sample_spine_uniform(segs, n_samples=max(32, p.count * 6))
        a_tot = float(a_s[-1])
    else:
        a_pts, a_s, a_tot = np.array([complex(p.anchor_pts[0][0], p.anchor_pts[0][1])]), np.array([0.0]), 0.0

    n = max(2, int(p.count))
    vs = np.linspace(0.0, 1.0, n)
    u = np.linspace(0.0, 1.0, n_pts)
    env = eval_asym_pressure_envelope(u, p.u_peak, p.sig_l, p.sig_r, p.env_power)
    mean_L = max(20.0, (p.length_start + 2.0 * p.length_mid + p.length_end) * 0.25)

    out = []
    for v in vs:
        if a_tot > 1e-4:
            sq = float(v) * a_tot
            rx = float(np.interp(sq, a_s, a_pts.real))
            ry = float(np.interp(sq, a_s, a_pts.imag))
        else:
            rx, ry = float(p.anchor_pts[0][0]), float(p.anchor_pts[0][1])
        ang_deg = _quad_interp(p.angle_start_deg, p.angle_mid_deg, p.angle_end_deg, float(v))
        L = max(18.0, _quad_interp(p.length_start, p.length_mid, p.length_end, float(v)))
        t_ratio = p.turn_start_ratio + (p.turn_end_ratio - p.turn_start_ratio) * float(v)
        phi0 = p.turn_sign * abs(p.turn_mean_rad) * t_ratio
        phi1 = p.clothoid_phi1 * phi0
        phi2 = p.inflect_phi2 * max(abs(phi0), 0.5)
        pts, psi, kn = _integrate_intrinsic_plume(rx, ry, math.radians(ang_deg), L, phi0, phi1, phi2, n_pts=n_pts)

        # Regime-2 coupled pressure envelope + motif-local orientation modulation + length-width scaling
        dir_r = eval_pointed_nib_directed(psi, p.theta_shade_deg, p.nib_exponent)
        w_dir = float(np.clip(p.dir_mod_weight, 0.0, 0.95))
        len_scale = (L / mean_L) ** float(np.clip(p.width_len_exp, 0.0, 1.5))
        w = max(0.35, p.w_hair) + max(0.0, p.w_swell) * len_scale * env * ((1.0 - w_dir) + w_dir * dir_r)
        out.append((pts, psi, kn, w))
    return out


def synthesize_intrinsic_feather_fan(
    p: IntrinsicFeatherFanParams,
    *,
    rule_id: str = "fan",
    group: str = "feathers",
    pen_id: str = "variable",
) -> list[StrokeSpec]:
    """Materialize ``IntrinsicFeatherFanParams`` into smooth 6-knot Hobby G2 ``StrokeSpec``s."""
    plumes = _eval_fan_plumes(p, n_pts=41)
    u = np.linspace(0.0, 1.0, 41)
    tip_r = max(0.20, 0.38 * max(0.35, p.w_hair))
    strokes: list[StrokeSpec] = []
    for idx, (pts, psi, kn, w) in enumerate(plumes):
        # 6 evenly spaced knots reproduce high-turning J-hooks up to 220 deg cleanly
        ik = np.linspace(0, len(pts) - 1, 6).round().astype(int)
        knots = [KnotSpec(x=round(float(pts[i, 0]), 2), y=round(float(pts[i, 1]), 2)) for i in ik]
        wp = build_width_profile_from_arrays(u, w, kn, asym_slope=p.asym_slope, n_samples=24, closed=False)
        strokes.append(
            StrokeSpec(
                id=f"{rule_id}_{idx:02d}",
                group=group,
                pen_id=pen_id,
                knots=knots,
                closed=False,
                width_profile=wp,
                start_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.09),
                end_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.14),
                metadata={"family": "intrinsic_feather_fan", "plume_index": idx},
            )
        )
    return strokes


def _extract_oriented_fan_strokes(doc: DeplumeDocument) -> list[dict[str, Any]]:
    """Orient all isolated fan strokes consistently from shared root curve -> radiating/curled tips."""
    pens = doc.pen_map()
    raw = []
    for st in materialize_strokes(doc):
        _, pts, tans, kappas, s, hl, hr = sample_stroke_spine_and_widths(st, pens.get(st.pen_id, pens["default"]), samples_per_seg=21)
        if len(pts) < 6 or float(s[-1]) < 15.0:
            continue
        xy = np.column_stack([pts.real, pts.imag])
        w = hl + hr
        raw.append({"id": st.id, "xy": xy, "w": w, "L": float(s[-1])})
    if not raw:
        return []

    # Step 1: Orient strokes by consistent endpoint proximity (smooth shared root manifold)
    # Use a greedy nearest-endpoint chain starting from the longest stroke, trying both orientations
    # of the seed and choosing the orientation where peak widths sit closer to the root end (u < 0.52)
    # AND roots are tighter than tips.
    def orient_from_seed(seed_rev: bool) -> tuple[list[dict[str, Any]], float]:
        cand = [{"id": r["id"], "xy": r["xy"][::-1].copy() if (i == 0 and seed_rev) else r["xy"].copy(), "w": r["w"][::-1].copy() if (i == 0 and seed_rev) else r["w"].copy(), "L": r["L"]} for i, r in enumerate(raw)]
        # Iteratively align every stroke's start point to the nearest end of its already-oriented neighbors
        ordered_idx = sorted(range(len(cand)), key=lambda i: cand[i]["L"], reverse=True)
        anchor_starts = [cand[ordered_idx[0]]["xy"][0]]
        anchor_tangents = [cand[ordered_idx[0]]["xy"][min(len(cand[ordered_idx[0]]["xy"]) - 1, max(2, len(cand[ordered_idx[0]]["xy"]) // 8))] - cand[ordered_idx[0]]["xy"][0]]
        anchor_tangents[0] = anchor_tangents[0] / max(float(np.linalg.norm(anchor_tangents[0])), 1e-6)

        for idx in ordered_idx[1:]:
            xy = cand[idx]["xy"]
            w = cand[idx]["w"]
            k_step = min(len(xy) - 1, max(2, len(xy) // 8))
            t_fwd = xy[k_step] - xy[0]
            t_fwd = t_fwd / max(float(np.linalg.norm(t_fwd)), 1e-6)
            t_rev = xy[-1 - k_step] - xy[-1]
            t_rev = t_rev / max(float(np.linalg.norm(t_rev)), 1e-6)

            # Compare minimum distance to existing root manifold + root tangent agreement
            a_arr = np.asarray(anchor_starts)
            mean_t = np.mean(anchor_tangents, axis=0)
            mean_t = mean_t / max(float(np.linalg.norm(mean_t)), 1e-6)
            d_fwd = float(np.min(np.linalg.norm(a_arr - xy[0], axis=1)))
            d_rev = float(np.min(np.linalg.norm(a_arr - xy[-1], axis=1)))
            sc_fwd = d_fwd - 45.0 * float(np.dot(t_fwd, mean_t))
            sc_rev = d_rev - 45.0 * float(np.dot(t_rev, mean_t))
            if sc_rev < sc_fwd:
                cand[idx]["xy"] = xy[::-1].copy()
                cand[idx]["w"] = w[::-1].copy()
                anchor_starts.append(cand[idx]["xy"][0])
                anchor_tangents.append(t_rev)
            else:
                anchor_starts.append(cand[idx]["xy"][0])
                anchor_tangents.append(t_fwd)

        # Score global orientation: prefer roots with smaller spread AND peak width in first half (u < 0.55)
        starts = np.array([c["xy"][0] for c in cand])
        ends = np.array([c["xy"][-1] for c in cand])
        s_spread = float(np.mean(np.linalg.norm(starts - starts.mean(axis=0), axis=1)))
        e_spread = float(np.mean(np.linalg.norm(ends - ends.mean(axis=0), axis=1)))
        peak_us = [int(np.argmax(c["w"])) / max(len(c["w"]) - 1, 1) for c in cand]
        mean_pu = float(np.mean(peak_us))
        # Lower score is better: compact roots + peak width near root half (0.25..0.50)
        score = (s_spread / max(s_spread + e_spread, 1.0)) + 1.2 * max(0.0, mean_pu - 0.50)
        return cand, score

    c_fwd, s_fwd = orient_from_seed(False)
    c_rev, s_rev = orient_from_seed(True)
    raw = c_fwd if s_fwd <= s_rev else c_rev

    # Measure root tangent, net turning, and polynomial curvature on each oriented plume
    for r in raw:
        xy = r["xy"]
        dxy = np.diff(xy, axis=0)
        ds = np.hypot(dxy[:, 0], dxy[:, 1])
        s = np.concatenate([[0.0], np.cumsum(ds)])
        tot = max(float(s[-1]), 1e-4)
        u = s / tot
        i_root = max(2, min(len(xy) - 1, int(round(0.10 * len(xy)))))
        v_r = xy[i_root] - xy[0]
        r["root"] = xy[0]
        r["root_ang"] = math.atan2(float(v_r[1]), float(v_r[0]))
        angs = np.arctan2(dxy[:, 1], dxy[:, 0])
        d_ang = np.array([wrap_pi(float(a)) for a in np.diff(angs)], dtype=np.float64)
        psi = np.concatenate([[0.0, 0.0], np.cumsum(d_ang)])
        r["net_turn"] = float(psi[-1])
        A = np.column_stack([u, u * u - u, 2.0 * u**3 - 3.0 * u**2 + u])
        coef, _, _, _ = np.linalg.lstsq(A, psi, rcond=None)
        r["phi0"] = float(coef[0])
        r["phi1"] = float(coef[1])
        r["phi2"] = float(coef[2])
        r["u"] = u

    # Order plumes smoothly along the principal axis of their roots (or midpoints if roots coincide)
    roots = np.array([r["root"] for r in raw])
    mids = np.array([r["xy"][len(r["xy"]) // 2] for r in raw])
    rc = roots - roots.mean(axis=0)
    if float(np.std(rc)) > 8.0:
        _, _, vt = np.linalg.svd(rc, full_matrices=False)
        order = np.argsort(rc @ vt[0])
    else:
        mc = mids - mids.mean(axis=0)
        _, _, vt = np.linalg.svd(mc, full_matrices=False)
        order = np.argsort(mc @ vt[0])
    return [raw[int(i)] for i in order]


def fit_feather_fan_to_doc(
    target_doc: DeplumeDocument,
    *,
    fixed_style: dict[str, float] | None = None,
) -> tuple[DeplumeDocument, IntrinsicFeatherFanParams, dict[str, Any]]:
    """Directly optimize ``IntrinsicFeatherFanParams`` against an isolated target feather fan."""
    plumes = _extract_oriented_fan_strokes(target_doc)
    t_s = _sample_doc_dense(target_doc, step_px=2.5)
    pts_t = t_s["pts"]
    tans_t = t_s["tans"]
    w_t = t_s["width"]
    tree_t = cKDTree(pts_t)

    n = max(2, len(plumes))
    roots = np.array([p["root"] for p in plumes])
    anc_init = [
        (float(roots[0, 0]), float(roots[0, 1])),
        (float(roots[n // 2, 0]), float(roots[n // 2, 1])),
        (float(roots[-1, 0]), float(roots[-1, 1])),
    ]
    # Unwrap root angles smoothly across fan sequence
    raw_angs = [p["root_ang"] for p in plumes]
    unwrapped = [raw_angs[0]]
    for a in raw_angs[1:]:
        unwrapped.append(unwrapped[-1] + wrap_pi(a - unwrapped[-1]))
    ang_degs = [math.degrees(a) for a in unwrapped]
    lens = [p["L"] for p in plumes]
    phi0s = [p["phi0"] for p in plumes]
    turn_sign = 1.0 if float(np.median(phi0s)) >= 0.0 else -1.0
    turn_mean = max(0.15, float(np.mean(np.abs(phi0s))))

    # Width initialization
    all_w = np.concatenate([p["w"] for p in plumes])
    w_hair_init = float(np.percentile(all_w, 12))
    w_swell_init = max(0.5, float(np.percentile(all_w, 95) - w_hair_init))
    # Motif-local shading angle
    all_th = np.concatenate([np.arctan2(np.gradient(p["xy"][:, 1]), np.gradient(p["xy"][:, 0])) for p in plumes])
    best_sh, best_c = 0.0, -1e9
    for deg in range(-180, 180, 6):
        f = eval_pointed_nib_directed(all_th, float(deg), 1.6)
        c = float(np.corrcoef(f, all_w)[0, 1]) if np.std(f) > 1e-6 and np.std(all_w) > 1e-6 else 0.0
        if c > best_c:
            best_c, best_sh = c, float(deg)

    # Initial curvature shape ratios
    t_start_r = float(np.clip(abs(phi0s[0]) / max(turn_mean, 0.15), 0.35, 1.85))
    t_end_r = float(np.clip(abs(phi0s[-1]) / max(turn_mean, 0.15), 0.35, 1.85))
    c_phi1_init = float(np.clip(np.median([p["phi1"] / (p["phi0"] if abs(p["phi0"]) > 0.2 else 0.2) for p in plumes]), -1.5, 1.5))
    c_phi2_init = float(np.clip(np.median([p["phi2"] / max(abs(p["phi0"]), 0.5) for p in plumes]), -1.2, 1.2))

    # Build per-plume KD-trees for 1-to-1 plume correspondence loss (prevents collapsing onto one plume!)
    plume_trees = [cKDTree(p["xy"]) for p in plumes]

    def unpack(vec: np.ndarray) -> IntrinsicFeatherFanParams:
        anc = [(float(vec[0]), float(vec[1])), (float(vec[2]), float(vec[3])), (float(vec[4]), float(vec[5]))]
        if fixed_style is None:
            return IntrinsicFeatherFanParams(
                anchor_pts=anc,
                count=n,
                angle_start_deg=float(vec[6]),
                angle_mid_deg=float(vec[7]),
                angle_end_deg=float(vec[8]),
                length_start=max(20.0, float(vec[9])),
                length_mid=max(20.0, float(vec[10])),
                length_end=max(20.0, float(vec[11])),
                turn_sign=turn_sign,
                turn_mean_rad=float(np.clip(vec[12], 0.05, 4.2)),
                w_hair=float(np.clip(vec[13], 0.4, 6.0)),
                w_swell=float(np.clip(vec[14], 0.0, 26.0)),
                theta_shade_deg=float(vec[15]),
                turn_start_ratio=float(np.clip(vec[16], 0.25, 2.2)),
                turn_end_ratio=float(np.clip(vec[17], 0.25, 2.2)),
                clothoid_phi1=float(np.clip(vec[18], -2.0, 2.0)),
                inflect_phi2=float(np.clip(vec[19], -1.6, 1.6)),
                u_peak=float(np.clip(vec[20], 0.12, 0.78)),
                sig_l=float(np.clip(vec[21], 0.08, 0.55)),
                sig_r=float(np.clip(vec[22], 0.08, 0.65)),
                env_power=float(np.clip(vec[23], 1.0, 3.0)),
                dir_mod_weight=float(np.clip(vec[24], 0.0, 0.90)),
                nib_exponent=float(np.clip(vec[25], 0.8, 3.0)),
                width_len_exp=float(np.clip(vec[26], 0.0, 1.4)),
                asym_slope=0.007,
            )
        return IntrinsicFeatherFanParams(
            anchor_pts=anc,
            count=n,
            angle_start_deg=float(vec[6]),
            angle_mid_deg=float(vec[7]),
            angle_end_deg=float(vec[8]),
            length_start=max(20.0, float(vec[9])),
            length_mid=max(20.0, float(vec[10])),
            length_end=max(20.0, float(vec[11])),
            turn_sign=turn_sign,
            turn_mean_rad=float(np.clip(vec[12], 0.05, 4.2)),
            w_hair=float(np.clip(vec[13], 0.4, 6.0)),
            w_swell=float(np.clip(vec[14], 0.0, 26.0)),
            theta_shade_deg=float(vec[15]),
            turn_start_ratio=float(fixed_style["turn_start_ratio"]),
            turn_end_ratio=float(fixed_style["turn_end_ratio"]),
            clothoid_phi1=float(fixed_style["clothoid_phi1"]),
            inflect_phi2=float(fixed_style["inflect_phi2"]),
            u_peak=float(fixed_style["u_peak"]),
            sig_l=float(fixed_style["sig_l"]),
            sig_r=float(fixed_style["sig_r"]),
            env_power=float(fixed_style["env_power"]),
            dir_mod_weight=float(fixed_style["dir_mod_weight"]),
            nib_exponent=float(fixed_style["nib_exponent"]),
            width_len_exp=float(fixed_style["width_len_exp"]),
            asym_slope=float(fixed_style.get("asym_slope", 0.007)),
        )

    def loss(vec: np.ndarray) -> float:
        p = unpack(vec)
        cand_plumes = _eval_fan_plumes(p, n_pts=25)
        # Paired 1-to-1 plume Chamfer + global Chamfer + matched width MAE
        pair_err = 0.0
        w_err = 0.0
        for idx_p, (c_pts, _, _, c_w) in enumerate(cand_plumes):
            t_p = plumes[idx_p]
            d_ct, idx_ct = plume_trees[idx_p].query(c_pts)
            d_tc, idx_tc = cKDTree(c_pts).query(t_p["xy"])
            pair_err += 0.5 * (float(np.mean(d_ct)) + float(np.mean(d_tc)))
            w_err += float(np.mean(np.abs(t_p["w"] - c_w[idx_tc])))
        pair_err /= len(cand_plumes)
        w_err /= len(cand_plumes)
        return pair_err + 1.6 * w_err

    base_x0 = [
        anc_init[0][0], anc_init[0][1],
        anc_init[1][0], anc_init[1][1],
        anc_init[2][0], anc_init[2][1],
        ang_degs[0], ang_degs[n // 2], ang_degs[-1],
        lens[0], lens[n // 2], lens[-1],
        turn_mean, w_hair_init, w_swell_init, best_sh,
    ]
    if fixed_style is None:
        x0 = np.array(base_x0 + [t_start_r, t_end_r, c_phi1_init, c_phi2_init, 0.36, 0.22, 0.28, 1.6, 0.30, 1.6, 0.65], dtype=np.float64)
        n_free = len(x0)
    else:
        x0 = np.array(base_x0, dtype=np.float64)
        n_free = len(x0)

    res = minimize(loss, x0, method="Powell", options={"maxiter": 45, "ftol": 1e-3, "xtol": 1e-2})
    p_opt = unpack(res.x)
    sts = synthesize_intrinsic_feather_fan(p_opt, rule_id=f"{target_doc.name}_fan")
    doc_fit = DeplumeDocument(
        name=f"{target_doc.name}_{'pooled' if fixed_style else 'best'}_fit",
        description="Direct intrinsic-curvature feather fan fit",
        canvas=target_doc.canvas.model_copy(),
        pens=[PenSpec(id="variable", kind="variable_width")],
        strokes=sts,
        metadata={"family": "intrinsic_feather_fan", "mode": "pooled_style" if fixed_style else "best_specimen", "instance_params": p_opt.instance_dict(), "style_params": p_opt.style_dict()},
    )
    metrics = evaluate_motif_fit(target_doc, doc_fit, free_param_count=n_free)
    return doc_fit, p_opt, metrics


# ---------------------------------------------------------------------------
# Family 3: Continuous Curved-Carrier Trochoidal Loop Train / Coil
# ---------------------------------------------------------------------------


@dataclass
class ContinuousLoopTrainParams:
    # Instance (motif-specific) parameters
    carrier_pts: list[tuple[float, float]]  # 4-knot curved carrier spine
    turns: float
    phase_start_deg: float
    handedness: int
    rx_start: float
    rx_mid: float
    rx_end: float
    theta_shade_deg: float
    w_hair: float
    w_swell: float
    # Population-level (style) parameters
    aspect_ratio: float = 1.85  # rx / ry
    relative_tilt_deg: float = -65.0  # ellipse major axis tilt relative to carrier tangent
    tilt_drift_deg: float = 0.0
    nib_exponent: float = 1.6
    width_taper: float = 0.80  # end/start swell ratio along train
    asym_slope: float = 0.007

    def instance_dict(self) -> dict[str, Any]:
        return {
            "carrier_pts": [[round(x, 2), round(y, 2)] for x, y in self.carrier_pts],
            "turns": round(self.turns, 3),
            "phase_start_deg": round(self.phase_start_deg, 2),
            "handedness": int(self.handedness),
            "rx_start": round(self.rx_start, 2),
            "rx_mid": round(self.rx_mid, 2),
            "rx_end": round(self.rx_end, 2),
            "theta_shade_deg": round(self.theta_shade_deg, 2),
            "w_hair": round(self.w_hair, 3),
            "w_swell": round(self.w_swell, 3),
        }

    def style_dict(self) -> dict[str, Any]:
        return {
            "aspect_ratio": round(self.aspect_ratio, 4),
            "relative_tilt_deg": round(self.relative_tilt_deg, 2),
            "tilt_drift_deg": round(self.tilt_drift_deg, 2),
            "taper_ratio": round(self.rx_end / max(self.rx_start, 1e-4), 4),
            "nib_exponent": round(self.nib_exponent, 3),
            "width_taper": round(self.width_taper, 4),
            "asym_slope": round(self.asym_slope, 5),
        }


def _eval_loop_train_samples(p: ContinuousLoopTrainParams, n_per_turn: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate dense ``(pts_xy, unit_tans, full_w, carrier_len)`` along a continuous trochoidal coil."""
    ck = [KnotSpec(x=x, y=y) for x, y in p.carrier_pts]
    segs = solve_hobby_spline(ck, closed=False)
    if not segs:
        return np.zeros((2, 2)), np.ones((2, 2)), np.ones(2), 1.0
    turns = max(1.0, float(p.turns))
    n = max(40, int(math.ceil(turns * n_per_turn)) + 1)
    c_pts, c_tans, c_s = sample_spine_uniform(segs, n_samples=n)
    c_len = max(float(c_s[-1]), 1.0)
    u = np.linspace(0.0, 1.0, n)
    h = 1.0 if p.handedness >= 0 else -1.0
    phi = math.radians(p.phase_start_deg) + 2.0 * math.pi * h * turns * u

    rx = np.maximum(3.5, (1.0 - u) * (1.0 - 2.0 * u) * p.rx_start + 4.0 * u * (1.0 - u) * p.rx_mid + u * (2.0 * u - 1.0) * p.rx_end)
    ry = rx / max(1.08, float(p.aspect_ratio))

    c_ang = np.arctan2(c_tans.imag, c_tans.real)
    tilt = c_ang + np.radians(p.relative_tilt_deg + p.tilt_drift_deg * u)
    ct, st = np.cos(tilt), np.sin(tilt)
    lx = rx * np.cos(phi)
    ly = ry * np.sin(phi)
    x = c_pts.real + lx * ct - ly * st
    y = c_pts.imag + lx * st + ly * ct
    pts = np.column_stack([x, y])

    dxy = np.gradient(pts, axis=0)
    dm = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-8)
    tans = dxy / dm[:, None]
    theta = np.arctan2(tans[:, 1], tans[:, 0])

    dir_r = eval_pointed_nib_directed(theta, p.theta_shade_deg, p.nib_exponent)
    w_env = 1.0 + (float(np.clip(p.width_taper, 0.35, 1.5)) - 1.0) * u
    end_fade = np.minimum(1.0, np.minimum(u / 0.03, (1.0 - u) / 0.03)) ** 0.5
    w = max(0.35, p.w_hair) + max(0.0, p.w_swell) * w_env * dir_r * end_fade
    return pts, tans, w, c_len


def synthesize_continuous_loop_train(
    p: ContinuousLoopTrainParams,
    *,
    stroke_id: str = "loop_train_coil",
    group: str = "loops",
    pen_id: str = "variable",
) -> StrokeSpec:
    """Materialize ``ContinuousLoopTrainParams`` as a single continuous self-crossing Hobby G2 coil."""
    pts, tans, w, _ = _eval_loop_train_samples(p, n_per_turn=30)
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = max(float(s[-1]), 1e-4)
    u = s / tot

    n_knots = max(10, int(round(max(1.0, p.turns) * 8)) + 1)
    ik = np.linspace(0, len(pts) - 1, n_knots).round().astype(int)
    knots = [KnotSpec(x=round(float(pts[i, 0]), 2), y=round(float(pts[i, 1]), 2)) for i in ik]

    dth = np.array([wrap_pi(float(a)) for a in np.diff(np.arctan2(tans[:, 1], tans[:, 0]))])
    kappa_norm = np.concatenate([[0.0], dth / np.maximum(ds, 1e-4)]) * tot
    n_wp = max(32, int(round(max(1.0, p.turns) * 16)))
    wp = build_width_profile_from_arrays(u, w, kappa_norm, asym_slope=p.asym_slope, n_samples=n_wp, closed=False)
    tip_r = max(0.20, 0.40 * max(0.35, p.w_hair))
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=wp,
        start_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.03),
        end_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.03),
        metadata={"family": "continuous_loop_train", "instance_params": p.instance_dict(), "style_params": p.style_dict()},
    )


def fit_loop_train_to_doc(
    target_doc: DeplumeDocument,
    *,
    fixed_style: dict[str, float] | None = None,
) -> tuple[DeplumeDocument, ContinuousLoopTrainParams, dict[str, Any]]:
    """Directly optimize ``ContinuousLoopTrainParams`` against an isolated target loop train."""
    t_s = _sample_doc_dense(target_doc, step_px=2.5)
    pts_t = t_s["pts"]
    tans_t = t_s["tans"]
    w_t = t_s["width"]
    tree_t = cKDTree(pts_t)

    # Estimate initial 4-knot curved carrier by binning target points along their principal axis!
    mean_p = pts_t.mean(axis=0)
    rel = pts_t - mean_p
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    u_proj = rel @ vt[0]
    v_proj = rel @ vt[1]
    u_lo, u_hi = float(np.percentile(u_proj, 4)), float(np.percentile(u_proj, 96))
    edges = np.linspace(u_lo, u_hi, 5)
    c_knots = []
    half_widths_bin = []
    for b in range(4):
        m = (u_proj >= edges[b]) & (u_proj <= edges[b + 1])
        if np.sum(m) >= 5:
            uc = 0.5 * (edges[b] + edges[b + 1])
            vc = float(np.median(v_proj[m]))
            hw = float(np.percentile(np.abs(v_proj[m] - vc), 88))
        else:
            uc, vc, hw = 0.5 * (edges[b] + edges[b + 1]), 0.0, 20.0
        pt = mean_p + uc * vt[0] + vc * vt[1]
        c_knots.append((float(pt[0]), float(pt[1])))
        half_widths_bin.append(max(8.0, hw))

    # Orient carrier from larger end -> smaller end
    if half_widths_bin[0] < half_widths_bin[-1]:
        c_knots = list(reversed(c_knots))
        half_widths_bin = list(reversed(half_widths_bin))

    rx_s_init = max(8.0, half_widths_bin[0])
    rx_m_init = max(7.0, 0.5 * (half_widths_bin[1] + half_widths_bin[2]))
    rx_e_init = max(6.0, half_widths_bin[-1])
    target_total_len = max(float(t_s["total_len"]), 40.0)
    mean_rx = (rx_s_init + rx_m_init + rx_e_init) / 3.0
    asp_init = float(fixed_style["aspect_ratio"]) if fixed_style else 1.85
    # Perimeter conservation estimate of turn count: L_total ≈ turns * pi * (rx + ry)
    est_perim = math.pi * mean_rx * (1.0 + 1.0 / max(asp_init, 1.1))
    turns_guess = float(np.clip(target_total_len / max(est_perim, 20.0), 2.5, 13.0))

    # Width initialization
    w_hair_init = float(np.percentile(w_t, 15))
    w_swell_init = max(0.2, float(np.percentile(w_t, 95) - w_hair_init))
    th_t = np.arctan2(tans_t[:, 1], tans_t[:, 0])
    best_sh, best_c = 0.0, -1e9
    for deg in range(-180, 180, 10):
        f = eval_pointed_nib_directed(th_t, float(deg), 1.6)
        c = float(np.corrcoef(f, w_t)[0, 1]) if np.std(f) > 1e-6 and np.std(w_t) > 1e-6 else 0.0
        if c > best_c:
            best_c, best_sh = c, float(deg)

    # Coarse grid search over (handedness, turns, relative_tilt, phase_start) using Chamfer + tangent + arc-length!
    tilt_cands = [float(fixed_style["relative_tilt_deg"])] if fixed_style else [-75.0, -50.0, -25.0, 25.0, 50.0, 75.0]
    turn_cands = sorted({float(np.clip(round(turns_guess * f, 1), 2.5, 13.0)) for f in (0.70, 0.85, 1.0, 1.15, 1.35)})

    def _coil_loss_pts(pts_c: np.ndarray, tans_c: np.ndarray, w_c: np.ndarray | None = None) -> float:
        d_tc, idx_tc = cKDTree(pts_c).query(pts_t)
        d_ct, idx_ct = tree_t.query(pts_c)
        ch = 0.5 * (float(np.mean(d_tc)) + float(np.mean(d_ct)))
        dot_tc = np.abs(np.sum(tans_t * tans_c[idx_tc], axis=1))
        dot_ct = np.abs(np.sum(tans_c * tans_t[idx_ct], axis=1))
        tan_pen = 0.5 * (float(np.mean(1.0 - np.clip(dot_tc, 0.0, 1.0))) + float(np.mean(1.0 - np.clip(dot_ct, 0.0, 1.0)))) * 26.0
        len_c = float(np.sum(np.hypot(np.diff(pts_c[:, 0]), np.diff(pts_c[:, 1]))))
        len_pen = abs(math.log(max(len_c, 10.0) / target_total_len)) * 22.0
        w_pen = 1.8 * float(np.mean(np.abs(w_t - w_c[idx_tc]))) if w_c is not None else 0.0
        return ch + tan_pen + len_pen + w_pen

    best_seed_loss = 1e9
    best_seed = (1, turns_guess, tilt_cands[0], 0.0)
    for handed in (1, -1):
        for trn in turn_cands:
            for tlt in tilt_cands:
                for ph0 in (0.0, 90.0, 180.0, 270.0):
                    p_try = ContinuousLoopTrainParams(
                        carrier_pts=c_knots,
                        turns=trn,
                        phase_start_deg=ph0,
                        handedness=handed,
                        rx_start=rx_s_init,
                        rx_mid=rx_m_init,
                        rx_end=rx_e_init,
                        theta_shade_deg=best_sh,
                        w_hair=w_hair_init,
                        w_swell=w_swell_init,
                        aspect_ratio=asp_init,
                        relative_tilt_deg=tlt,
                    )
                    pts_c, tans_c, _, _ = _eval_loop_train_samples(p_try, n_per_turn=14)
                    val = _coil_loss_pts(pts_c, tans_c)
                    if val < best_seed_loss:
                        best_seed_loss = val
                        best_seed = (handed, trn, tlt, ph0)

    handed_opt, turns_opt, tilt_opt, phase_opt = best_seed

    # Re-estimate directed 360-deg shading angle directly on the seed coil's actual traversal tangents!
    p_seed = ContinuousLoopTrainParams(
        carrier_pts=c_knots, turns=turns_opt, phase_start_deg=phase_opt, handedness=handed_opt,
        rx_start=rx_s_init, rx_mid=rx_m_init, rx_end=rx_e_init, theta_shade_deg=best_sh,
        w_hair=w_hair_init, w_swell=w_swell_init, aspect_ratio=asp_init, relative_tilt_deg=tilt_opt,
    )
    pts_sd, tans_sd, _, _ = _eval_loop_train_samples(p_seed, n_per_turn=20)
    _, idx_sd = cKDTree(pts_sd).query(pts_t)
    th_sd = np.arctan2(tans_sd[idx_sd, 1], tans_sd[idx_sd, 0])
    best_sh, best_c = 0.0, -1e9
    for deg in range(-180, 180, 6):
        f = eval_pointed_nib_directed(th_sd, float(deg), 1.6)
        c = float(np.corrcoef(f, w_t)[0, 1]) if np.std(f) > 1e-6 and np.std(w_t) > 1e-6 else 0.0
        if c > best_c:
            best_c, best_sh = c, float(deg)

    def unpack(vec: np.ndarray) -> ContinuousLoopTrainParams:
        cpts = [(float(vec[0]), float(vec[1])), (float(vec[2]), float(vec[3])), (float(vec[4]), float(vec[5])), (float(vec[6]), float(vec[7]))]
        if fixed_style is None:
            return ContinuousLoopTrainParams(
                carrier_pts=cpts,
                turns=float(np.clip(vec[8], 2.0, 14.0)),
                phase_start_deg=float(vec[9]),
                handedness=handed_opt,
                rx_start=float(np.clip(vec[10], 5.0, 120.0)),
                rx_mid=float(np.clip(vec[11], 5.0, 120.0)),
                rx_end=float(np.clip(vec[12], 4.0, 120.0)),
                theta_shade_deg=float(vec[13]),
                w_hair=float(np.clip(vec[14], 0.4, 5.0)),
                w_swell=float(np.clip(vec[15], 0.0, 16.0)),
                aspect_ratio=float(np.clip(vec[16], 1.08, 3.4)),
                relative_tilt_deg=float(vec[17]),
                tilt_drift_deg=float(np.clip(vec[18], -45.0, 45.0)),
                nib_exponent=float(np.clip(vec[19], 0.8, 3.2)),
                width_taper=float(np.clip(vec[20], 0.35, 1.5)),
                asym_slope=0.007,
            )
        return ContinuousLoopTrainParams(
            carrier_pts=cpts,
            turns=float(np.clip(vec[8], 2.0, 14.0)),
            phase_start_deg=float(vec[9]),
            handedness=handed_opt,
            rx_start=float(np.clip(vec[10], 5.0, 120.0)),
            rx_mid=float(np.clip(vec[11], 5.0, 120.0)),
            rx_end=float(np.clip(vec[12], 4.0, 120.0)),
            theta_shade_deg=float(vec[13]),
            w_hair=float(np.clip(vec[14], 0.4, 5.0)),
            w_swell=float(np.clip(vec[15], 0.0, 16.0)),
            aspect_ratio=float(fixed_style["aspect_ratio"]),
            relative_tilt_deg=float(fixed_style["relative_tilt_deg"]),
            tilt_drift_deg=float(fixed_style["tilt_drift_deg"]),
            nib_exponent=float(fixed_style["nib_exponent"]),
            width_taper=float(fixed_style["width_taper"]),
            asym_slope=float(fixed_style.get("asym_slope", 0.007)),
        )

    def loss(vec: np.ndarray) -> float:
        p = unpack(vec)
        pts_c, tans_c, w_c, _ = _eval_loop_train_samples(p, n_per_turn=20)
        return _coil_loss_pts(pts_c, tans_c, w_c)

    base_x0 = [
        c_knots[0][0], c_knots[0][1],
        c_knots[1][0], c_knots[1][1],
        c_knots[2][0], c_knots[2][1],
        c_knots[3][0], c_knots[3][1],
        turns_opt, phase_opt, rx_s_init, rx_m_init, rx_e_init,
        best_sh, w_hair_init, w_swell_init,
    ]
    if fixed_style is None:
        x0 = np.array(base_x0 + [asp_init, tilt_opt, 0.0, 1.6, 0.80], dtype=np.float64)
        n_free = len(x0)
    else:
        x0 = np.array(base_x0, dtype=np.float64)
        n_free = len(x0)

    res = minimize(loss, x0, method="Powell", options={"maxiter": 40, "ftol": 1e-3, "xtol": 1e-2})
    p_opt = unpack(res.x)
    st_fit = synthesize_continuous_loop_train(p_opt, stroke_id=f"{target_doc.name}_coil_fit")
    doc_fit = DeplumeDocument(
        name=f"{target_doc.name}_{'pooled' if fixed_style else 'best'}_fit",
        description="Direct continuous-coil loop train fit",
        canvas=target_doc.canvas.model_copy(),
        pens=[PenSpec(id="variable", kind="variable_width")],
        strokes=[st_fit],
        metadata={"family": "continuous_loop_train", "mode": "pooled_style" if fixed_style else "best_specimen", "instance_params": p_opt.instance_dict(), "style_params": p_opt.style_dict()},
    )
    metrics = evaluate_motif_fit(target_doc, doc_fit, free_param_count=n_free)
    return doc_fit, p_opt, metrics


# ---------------------------------------------------------------------------
# Family 4: Constrained Smooth Sweeps (Hobby G2 spine + Regime-2 Pressure/Orientation)
# ---------------------------------------------------------------------------


def fit_sweeps_to_doc(
    target_doc: DeplumeDocument,
    *,
    fixed_style: dict[str, float] | None = None,
    knots_per_sweep: int = 5,
) -> tuple[DeplumeDocument, dict[str, Any], dict[str, Any]]:
    """Fit compact smooth Hobby G2 sweeps with Regime-2 asymmetric pressure + orientation width profiles."""
    pens = target_doc.pen_map()
    out_strokes: list[StrokeSpec] = []
    style_records: list[dict[str, float]] = []
    n_free = 0

    for idx, st in enumerate(materialize_strokes(target_doc)):
        pen = pens.get(st.pen_id, pens["default"])
        _, pts, tans, kappas, s, hl, hr = sample_stroke_spine_and_widths(st, pen, samples_per_seg=25)
        if len(pts) < 6 or float(s[-1]) < 15.0:
            continue
        tot = float(s[-1])
        u = s / tot
        w = hl + hr
        theta = np.arctan2(tans.imag, tans.real)
        kn = kappas * tot

        # Choose knot count smoothly from turning angle (5 knots for simple sweeps, up to 11 for spiral-ended sweeps)
        dth = np.array([wrap_pi(float(a)) for a in np.diff(theta)])
        tot_turn_deg = math.degrees(float(np.sum(np.abs(dth))))
        k_n = max(knots_per_sweep, min(11, int(round(tot_turn_deg / 55.0)) + 4))
        sq = np.linspace(0.0, tot, k_n)
        kx = np.interp(sq, s, pts.real)
        ky = np.interp(sq, s, pts.imag)
        knots = [KnotSpec(x=round(float(x), 2), y=round(float(y), 2)) for x, y in zip(kx, ky)]
        n_free += k_n * 2

        w_hair_0 = float(np.percentile(w, 10))
        w_swell_0 = max(0.3, float(np.percentile(w, 96) - w_hair_0))
        u_peak_0 = float(u[int(np.argmax(w))])
        best_sh = float(math.degrees(theta[int(np.argmax(w))]))

        if fixed_style is None:
            def w_loss(v):
                env = eval_asym_pressure_envelope(u, v[2], v[3], v[4], v[5])
                dr = eval_pointed_nib_directed(theta, v[6], v[8])
                wd = float(np.clip(v[7], 0.0, 0.90))
                pred = max(0.3, v[0]) + max(0.0, v[1]) * env * ((1.0 - wd) + wd * dr)
                return float(np.mean(np.abs(w - pred)))

            x0 = np.array([w_hair_0, w_swell_0, np.clip(u_peak_0, 0.12, 0.88), 0.24, 0.28, 1.6, best_sh, 0.30, 1.6])
            res = minimize(w_loss, x0, method="Nelder-Mead", options={"maxiter": 250})
            v = res.x
            wh, ws = max(0.3, float(v[0])), max(0.0, float(v[1]))
            up, sl, sr, ep, sh, wd, ne = (
                float(np.clip(v[2], 0.10, 0.90)),
                float(np.clip(v[3], 0.07, 0.60)),
                float(np.clip(v[4], 0.07, 0.65)),
                float(np.clip(v[5], 1.0, 3.0)),
                float(v[6]),
                float(np.clip(v[7], 0.0, 0.90)),
                float(np.clip(v[8], 0.8, 3.2)),
            )
            asym_sl = 0.007
            n_free += 9
            style_records.append({"u_peak": up, "sig_l": sl, "sig_r": sr, "env_power": ep, "dir_mod_weight": wd, "nib_exponent": ne})
        else:
            # Pooled-profile mode: lock envelope shape & nib params, fit only scale (w_hair, w_swell, theta_shade)
            up = float(fixed_style["u_peak"])
            sl = float(fixed_style["sig_l"])
            sr = float(fixed_style["sig_r"])
            ep = float(fixed_style["env_power"])
            wd = float(fixed_style["dir_mod_weight"])
            ne = float(fixed_style["nib_exponent"])
            asym_sl = float(fixed_style.get("asym_slope", 0.007))
            # Check both u and 1-u orientation (canonical peak side)
            env_f = eval_asym_pressure_envelope(u, up, sl, sr, ep)
            env_r = eval_asym_pressure_envelope(1.0 - u, up, sl, sr, ep)
            c_f = float(np.corrcoef(env_f, w)[0, 1]) if np.std(env_f) > 1e-6 else 0.0
            c_r = float(np.corrcoef(env_r, w)[0, 1]) if np.std(env_r) > 1e-6 else 0.0
            env_use = env_f if c_f >= c_r else env_r
            dr = eval_pointed_nib_directed(theta, best_sh, ne)
            feat = env_use * ((1.0 - wd) + wd * dr)
            X = np.column_stack([np.ones_like(feat), feat])
            coef, _, _, _ = np.linalg.lstsq(X, w, rcond=None)
            wh = max(0.35, float(coef[0]))
            ws = max(0.0, float(coef[1]))
            sh = best_sh
            n_free += 3

        env_final = eval_asym_pressure_envelope(u, up, sl, sr, ep) if fixed_style is None else env_use
        dr_final = eval_pointed_nib_directed(theta, sh, ne)
        w_pred = wh + ws * env_final * ((1.0 - wd) + wd * dr_final)
        wp = build_width_profile_from_arrays(u, w_pred, kn, asym_slope=asym_sl, n_samples=28, closed=False)
        tip_r = max(0.20, 0.40 * wh)
        out_strokes.append(
            StrokeSpec(
                id=f"{target_doc.name}_sw_{idx:02d}",
                group="sweep",
                pen_id="variable",
                knots=knots,
                closed=False,
                width_profile=wp,
                start_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.08),
                end_terminal=TerminalSpec(kind="taper", tip_radius=round(tip_r, 3), taper_fraction=0.10),
                metadata={"family": "constrained_sweep"},
            )
        )

    agg_style = (
        {k: round(float(np.median([r[k] for r in style_records])), 4) for k in style_records[0]}
        if style_records
        else (dict(fixed_style) if fixed_style else {})
    )
    doc_fit = DeplumeDocument(
        name=f"{target_doc.name}_{'pooled' if fixed_style else 'best'}_fit",
        description="Direct constrained sweep fit with Regime-2 pressure/orientation width profile",
        canvas=target_doc.canvas.model_copy(),
        pens=[PenSpec(id="variable", kind="variable_width")],
        strokes=out_strokes,
        metadata={"family": "constrained_sweep", "mode": "pooled_style" if fixed_style else "best_specimen", "style_params": agg_style},
    )
    metrics = evaluate_motif_fit(target_doc, doc_fit, free_param_count=n_free)
    return doc_fit, agg_style, metrics
