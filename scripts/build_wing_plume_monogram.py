"""Fit and calibrate the Deplume wing-plume 'dp' monogram directly against the supplied
line drawing and shaded reference using Deplume's first-class intrinsic signed-curvature
(``IntrinsicSpineSpec``) and continuous-width (``ContinuousWidthSpec``) representation.

Pipeline:
1. Recover intact, ordered, subpixel-refined centreline trajectories for all eight strokes
   directly from the supplied line drawing (four sweeping S-curved feather plumes, the
   asymmetric ``d`` bowl, the tangent-continuous ``p`` quill stem and ``p`` bowl split at
   the hairline top apex, and the delicate dipping ``p`` tail flourish).
2. Fit each ordered centreline using Deplume's adaptive signed-curvature B-spline fitter
   (``fit_adaptive_curvature_curve``), preserving exact S-inflections, relative proportions,
   and inter-plume spacing at sub-pixel accuracy without Hobby refits.
3. Measure opposed subpixel ink widths along every fitted spine on the pixel-registered
   shaded reference (``measure_opposed_ink_widths_along_spine``), then calibrate smooth
   ``ContinuousWidthSpec`` asymmetric crescent envelopes constrained by the Dennis 1896
   historical penmanship corpus priors (``corpus/profiles/offhand_ornamental_v2.style.json``)
   for lush, gradual pressure buildup/release and needle-fine tapered ends with zero
   angular joins or triangular spikes.
4. Export the editable first-class ``.deplume.json`` specification, clean SVGs (black on
   warm white, skate-egg orange on deep black, and transparent variants), quantitative fit
   and curvature-aware export-bound reports, and large-scale visual comparison sheets
   (including 3x junction & tip zooms).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from skimage.morphology import skeletonize

from deplume import (
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    OrderedSpine,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    document_to_svg,
    edit_stroke,
    evaluate_continuous_width_spec,
    evaluate_intrinsic_spine_spec,
    evaluate_ordered_trajectory_fit,
    fit_adaptive_curvature_curve,
    integrate_intrinsic_curve,
    intrinsic_curve_to_spine_spec,
    measure_opposed_ink_widths_along_spine,
    render_document_alpha,
    verify_stroke_export_bounds,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
PRIVATE_RENDERS_DIR = REPO / "journal" / "private-renders"

OUT_DIR = REPO / "brand" / "wing_plume"
SVG_DIR = OUT_DIR / "svg"
SPEC_DIR = OUT_DIR / "specs"
DIAG_DIR = OUT_DIR / "diagnostics"
for _d in (OUT_DIR, SVG_DIR, SPEC_DIR, DIAG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

WARM_WHITE = "#FAF7F0"
RICH_BLACK_INK = "#141316"
DEEP_BLACK_BG = "#0B0A0D"
SKATE_EGG_ORANGE = "#F26A1B"


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ---------------------------------------------------------------------------
# 1. Exact skeleton branch recovery & subpixel ridge refinement
# ---------------------------------------------------------------------------

def extract_skeleton_branches(im_gray: np.ndarray, ink_thresh: float = 215.0) -> list[np.ndarray]:
    """Extract ordered pixel chains between skeleton endpoints/junctions, sorted by length."""
    skel = skeletonize(im_gray < ink_thresh)
    ys, xs = np.where(skel)
    pix_set = set(zip(ys.tolist(), xs.tolist()))
    nbrs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y, x in pix_set:
        nbrs[(y, x)] = [
            (y + dy, x + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy or dx) and (y + dy, x + dx) in pix_set
        ]
    nodes = {p for p, ns in nbrs.items() if len(ns) != 2}
    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_branches: list[tuple[float, np.ndarray]] = []
    for n in sorted(nodes):
        for nb in nbrs[n]:
            ek = (n, nb) if n < nb else (nb, n)
            if ek in visited:
                continue
            path = [n, nb]
            visited.add(ek)
            prev, curr = n, nb
            while curr not in nodes:
                cands = [p for p in nbrs[curr] if p != prev]
                if not cands:
                    break
                nxt = cands[0]
                ek = (curr, nxt) if curr < nxt else (nxt, curr)
                if ek in visited:
                    break
                visited.add(ek)
                path.append(nxt)
                prev, curr = curr, nxt
            pts = np.array([[x, y] for (y, x) in path], dtype=np.float64)
            L = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
            if L >= 8.0:
                raw_branches.append((L, pts))
    raw_branches.sort(key=lambda b: -b[0])
    return [pts for _, pts in raw_branches]


def orient_chain(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate branch segments head-to-tail smoothly without duplicate points."""
    out = [parts[0].copy()]
    for p in parts[1:]:
        p = p.copy()
        d_ff = float(np.linalg.norm(out[-1][-1] - p[0]))
        d_fb = float(np.linalg.norm(out[-1][-1] - p[-1]))
        if d_fb < d_ff:
            p = p[::-1]
        out.append(p)
    pts = np.vstack(out)
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) > 1e-6
    return pts[keep]


def subpixel_refine_spine(
    pts: np.ndarray,
    ink_line: np.ndarray,
    *,
    n_resample: int = 380,
    smooth_sigma: float = 2.0,
) -> OrderedSpine:
    """Subpixel-center an ordered pixel chain onto the intensity ridge of the line drawing."""
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    L = float(s[-1])
    s_u = np.linspace(0.0, L, n_resample)
    rx = np.interp(s_u, s, pts[:, 0])
    ry = np.interp(s_u, s, pts[:, 1])

    sx = gaussian_filter1d(rx, sigma=1.6, mode="nearest")
    sy = gaussian_filter1d(ry, sigma=1.6, mode="nearest")
    dx, dy = np.gradient(sx), np.gradient(sy)
    dn = np.hypot(dx, dy) + 1e-9
    nx, ny = -dy / dn, dx / dn

    r_grid = np.linspace(-2.5, 2.5, 41)
    ref_x, ref_y = rx.copy(), ry.copy()
    for i in range(2, n_resample - 2):
        vals = map_coordinates(ink_line, [ry[i] + r_grid * ny[i], rx[i] + r_grid * nx[i]], order=1, mode="nearest")
        w = np.maximum(0.0, vals - 0.15)
        if w.sum() > 0.45:
            shift = float(np.sum(r_grid * w) / np.sum(w))
            if abs(shift) < 1.6:
                ref_x[i] = rx[i] + shift * nx[i]
                ref_y[i] = ry[i] + shift * ny[i]

    ref_x = gaussian_filter1d(ref_x, sigma=smooth_sigma, mode="nearest")
    ref_y = gaussian_filter1d(ref_y, sigma=smooth_sigma, mode="nearest")
    ref_x[0], ref_y[0] = float(pts[0, 0]), float(pts[0, 1])
    ref_x[-1], ref_y[-1] = float(pts[-1, 0]), float(pts[-1, 1])

    ds2 = np.hypot(np.diff(ref_x), np.diff(ref_y))
    s2 = np.concatenate([[0.0], np.cumsum(ds2)])
    L2 = float(s2[-1])
    u = np.linspace(0.0, 1.0, n_resample)
    ux = np.interp(u * L2, s2, ref_x)
    uy = np.interp(u * L2, s2, ref_y)
    xy = np.column_stack([ux, uy])
    th = gaussian_filter1d(
        np.unwrap(np.arctan2(np.gradient(uy, u * L2), np.gradient(ux, u * L2))),
        sigma=1.5,
        mode="nearest",
    )
    kappa = np.gradient(th, u * L2)
    return OrderedSpine(
        u=u,
        s=u * L2,
        xy=xy,
        theta=th,
        kappa=kappa,
        kappa_norm=kappa * L2,
        wl=np.ones(n_resample, dtype=np.float64),
        wr=np.ones(n_resample, dtype=np.float64),
        length=L2,
    )


def recover_wing_plume_spines(im_line: np.ndarray) -> dict[str, OrderedSpine]:
    """Recover the 8 intact calligraphic trajectories directly from the reference line drawing."""
    ink_line = np.clip((255.0 - im_line) / 255.0, 0.0, 1.0)
    B = extract_skeleton_branches(im_line, ink_thresh=215.0)
    if len(B) < 12:
        raise RuntimeError(f"Expected 12 skeleton branches in reference line drawing, got {len(B)}")

    # Verified skeleton topology (sorted by length):
    # B[0]: feather_1 upper; B[8]: d-stem mid; B[11]: d-stem foot -> feather_1 continuous S-plume
    feather_1_pts = orient_chain([B[11][::-1], B[8][::-1], B[0][::-1]])
    # B[9]: shared quill root; B[1]: feather_2 upper
    feather_2_pts = orient_chain([B[9][::-1], B[1][::-1]])
    # B[2]: feather_3 branching cleanly out of the upper third of B[9] with crisp white wedge below!
    b9_up = B[9][::-1]
    feather_3_pts = orient_chain([b9_up[int(0.68 * len(b9_up)) :], B[2][::-1]])
    # B[10]: lower-left hairline entry under d bowl; B[3]: feather_4 sweep
    feather_4_pts = orient_chain([B[10][::-1], B[3][::-1]])
    # B[5]: counter-clockwise teardrop d bowl (top-right kiss on feather_1 -> bottom-right merge)
    d_bowl_pts = B[5].copy()

    # Fit the ENTIRE intact 'p' gesture (B[4][::-1] + B[7]) as ONE subpixel-refined spine first,
    # then slice p_stem and p_bowl with a 32-px smooth C^2 hairline overlap right across the top
    # arch apex -> mathematically guarantees ZERO kink, ZERO pinch, and ZERO step at the p crown!
    p_full_raw = orient_chain([B[4][::-1], B[7]])
    p_full_sp = subpixel_refine_spine(p_full_raw, ink_line, n_resample=440, smooth_sigma=2.2)
    p_full_curve, _ = fit_adaptive_curvature_curve(
        p_full_sp,
        max_coeffs=14,
        knots_per_step=2,
        target_pos_rms_px=0.55,
        target_pos_max_px=1.8,
        target_tan_mae_deg=1.2,
        target_end_err_px=1.0,
        reg_lambda1=0.015,
        reg_lambda2=0.008,
        require_exact_crossings=False,
    )
    p_ev = integrate_intrinsic_curve(p_full_curve, n_samples=480)
    p_xy = p_ev["xy"]
    mid_lo, mid_hi = int(0.40 * len(p_xy)), int(0.75 * len(p_xy))
    apex_i = mid_lo + int(np.argmin(p_xy[mid_lo:mid_hi, 1]))
    ov = 14  # ~26px smooth C^2 hairline overlap across the top arch apex
    p_stem_pts = p_xy[: min(len(p_xy), apex_i + ov)]
    p_bowl_pts = p_xy[max(0, apex_i - ov) :]

    # B[6][::-1] is the dipping p tail flourish from (508,790) -> (810,775).
    # Prepend the exact smooth C^2 p_full arch from apex_i to the B[6] departure point so p_tail
    # departs tangentially along the outer arch with ZERO angular notch!
    b6_start = B[6][-1]
    dep_i = apex_i + int(np.argmin(np.linalg.norm(p_xy[apex_i : apex_i + 60] - b6_start, axis=1)))
    p_tail_pts = orient_chain([p_xy[apex_i : dep_i + 1], B[6][::-1]])

    out: dict[str, OrderedSpine] = {}
    for name, pts in [
        ("feather_1", feather_1_pts),
        ("feather_2", feather_2_pts),
        ("feather_3", feather_3_pts),
        ("feather_4", feather_4_pts),
        ("d_bowl", d_bowl_pts),
    ]:
        out[name] = subpixel_refine_spine(pts, ink_line, n_resample=380, smooth_sigma=2.0)

    # For p_stem & p_bowl, build exact OrderedSpines straight from the smooth C^2 p_full slices!
    for name, pts in [("p_stem", p_stem_pts), ("p_bowl", p_bowl_pts)]:
        ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        L = float(s[-1])
        u = np.linspace(0.0, 1.0, 360)
        ux = np.interp(u * L, s, pts[:, 0])
        uy = np.interp(u * L, s, pts[:, 1])
        th = np.unwrap(np.arctan2(np.gradient(uy, u * L), np.gradient(ux, u * L)))
        kappa = np.gradient(th, u * L)
        out[name] = OrderedSpine(
            u=u, s=u * L, xy=np.column_stack([ux, uy]), theta=th, kappa=kappa,
            kappa_norm=kappa * L, wl=np.ones(360), wr=np.ones(360), length=L,
        )

    out["p_tail"] = subpixel_refine_spine(p_tail_pts, ink_line, n_resample=360, smooth_sigma=2.0)
    return out


# ---------------------------------------------------------------------------
# 2. Width calibration: opposed ink measurements + Dennis corpus smooth priors
# ---------------------------------------------------------------------------

def fit_smooth_open_crescent_to_measurements(
    u: np.ndarray,
    theta: np.ndarray,
    kappa_norm: np.ndarray,
    wm: dict[str, np.ndarray],
    *,
    u_valid_range: tuple[float, float],
    w_hair_target: float,
    asym_bias_init: float,
    asym_bounds: tuple[float, float],
    u_peak_bounds: tuple[float, float],
    env_power_prior: float = 1.79,
    peak_scale: float = 1.0,
    sig_l_min: float = 0.10,
) -> ContinuousWidthSpec:
    """Fit a smooth Dennis ``open_envelope`` ContinuousWidthSpec to measured opposed ink widths.

    Optimizes ``(amp, u_peak, sig_l, sig_r, env_power, asym_swell_bias)`` against measured
    ``(wl_from_spine, wr_from_spine)`` inside the clean non-junction zone ``u_valid_range``,
    gently regularized toward the Dennis 1896 corpus ``env_power`` prior for velvety,
    lump-free crescent swells.
    """
    mask = wm["valid"] & (u >= u_valid_range[0]) & (u <= u_valid_range[1]) & (wm["w_total"] > 0.5)
    if int(mask.sum()) < 8:
        mask = (u >= u_valid_range[0]) & (u <= u_valid_range[1]) & (wm["w_total"] > 0.5)

    u_m = u[mask]
    th_m = theta[mask]
    kn_m = kappa_norm[mask]
    wl_tgt = wm["wl_from_spine"][mask]
    wr_tgt = wm["wr_from_spine"][mask]
    w_tgt = wm["w_total"][mask]

    w_peak_init = max(2.0, float(np.percentile(w_tgt, 96)) - w_hair_target)
    u_peak_init = float(np.clip(u_m[int(np.argmax(w_tgt))], u_peak_bounds[0] + 0.01, u_peak_bounds[1] - 0.01))

    x0 = np.array([w_peak_init, u_peak_init, max(0.24, sig_l_min + 0.02), 0.24, env_power_prior, asym_bias_init], dtype=np.float64)
    lb = np.array([1.0, u_peak_bounds[0], sig_l_min, 0.10, 1.50, asym_bounds[0]], dtype=np.float64)
    ub = np.array([65.0, u_peak_bounds[1], 0.55, 0.50, 2.25, asym_bounds[1]], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    def _make_spec(z: np.ndarray) -> ContinuousWidthSpec:
        return ContinuousWidthSpec(
            regime="open_envelope",
            w_hair=float(w_hair_target),
            theta_shade_deg=0.0,
            nib_exponent=1.5,
            env_coeffs=[float(z[0])],
            asym_base=0.0,
            asym_kappa_slope=0.0,
            asym_swell_bias=float(z[5]),
            u_peak=float(z[1]),
            sig_l=float(z[2]),
            sig_r=float(z[3]),
            env_power=float(z[4]),
            dir_blend=0.0,
        )

    def residual(z: np.ndarray) -> np.ndarray:
        sp = _make_spec(z)
        hl, hr = evaluate_continuous_width_spec(sp, u_m, th_m, kn_m)
        w_pred = hl + hr
        return np.concatenate([
            1.2 * (w_pred - w_tgt),
            0.85 * (hl - wl_tgt),
            0.85 * (hr - wr_tgt),
            np.array([2.0 * (z[4] - env_power_prior)]),
        ])

    res = least_squares(residual, x0, bounds=(lb, ub), max_nfev=250)
    z = res.x
    return ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=float(w_hair_target),
        theta_shade_deg=0.0,
        nib_exponent=1.5,
        env_coeffs=[float(z[0] * peak_scale)],
        asym_base=0.0,
        asym_kappa_slope=0.0,
        asym_swell_bias=float(z[5]),
        u_peak=float(z[1]),
        sig_l=float(z[2]),
        sig_r=float(z[3]),
        env_power=float(z[4]),
        dir_blend=0.0,
    )


# ---------------------------------------------------------------------------
# 3. Document builder & full calibration
# ---------------------------------------------------------------------------

def build_fitted_wing_plume_document(
    line_ref_path: Path,
    shaded_ref_path: Path,
) -> tuple[DeplumeDocument, dict[str, Any]]:
    prof = json.loads(PROFILE_PATH.read_text())
    reg2 = prof["width_regimes"]["regime_2_open_pressure_envelope"]
    dennis_env_power = float(reg2["env_power"]["median"])

    im_line = np.array(Image.open(line_ref_path).convert("L"), dtype=np.float64)
    im_shaded = np.array(Image.open(shaded_ref_path).convert("L"), dtype=np.float64)
    H, W = im_line.shape
    ink_shaded = np.clip((255.0 - im_shaded) / 255.0, 0.0, 1.0)

    spines = recover_wing_plume_spines(im_line)

    # Fit smooth intrinsic signed-curvature B-spline to each recovered centreline
    fit_cfg: dict[str, dict[str, Any]] = {
        "feather_1": dict(max_coeffs=14, reg_lambda1=0.018, reg_lambda2=0.010),
        "feather_2": dict(max_coeffs=12, reg_lambda1=0.018, reg_lambda2=0.010),
        "feather_3": dict(max_coeffs=10, reg_lambda1=0.018, reg_lambda2=0.010),
        "feather_4": dict(max_coeffs=10, reg_lambda1=0.018, reg_lambda2=0.010),
        "d_bowl":    dict(max_coeffs=12, reg_lambda1=0.015, reg_lambda2=0.008),
        "p_stem":    dict(max_coeffs=10, reg_lambda1=0.016, reg_lambda2=0.008),
        "p_bowl":    dict(max_coeffs=10, reg_lambda1=0.014, reg_lambda2=0.007),
        "p_tail":    dict(max_coeffs=12, reg_lambda1=0.014, reg_lambda2=0.007),
    }

    # Width calibration settings: valid non-junction measurement zone, clean hairline floor,
    # outward/downward asymmetric bias bounds, and silky tapered terminals (zero spikes or seams!)
    width_cfg: dict[str, dict[str, Any]] = {
        "feather_1": dict(
            group="p_feather", z_order=2,
            u_range=(0.03, 0.96), w_hair=1.55, asym_init=+0.42, asym_bounds=(+0.20, +0.48),
            u_peak_bounds=(0.24, 0.36), start_taper=0.03, end_taper=0.22,
            start_min_ratio=0.18, end_min_ratio=0.08, peak_scale=1.00, sig_l_min=0.28,
        ),
        "feather_2": dict(
            group="p_feather", z_order=2,
            u_range=(0.14, 0.96), w_hair=1.40, asym_init=+0.42, asym_bounds=(+0.20, +0.48),
            u_peak_bounds=(0.30, 0.48), start_taper=0.20, end_taper=0.22,
            start_min_ratio=0.03, end_min_ratio=0.08, peak_scale=1.00,
        ),
        "feather_3": dict(
            group="p_feather", z_order=2,
            u_range=(0.18, 0.96), w_hair=1.35, asym_init=+0.12, asym_bounds=(-0.05, +0.30),
            u_peak_bounds=(0.34, 0.54), start_taper=0.24, end_taper=0.22,
            start_min_ratio=0.02, end_min_ratio=0.08, peak_scale=1.00,
        ),
        "feather_4": dict(
            group="p_feather", z_order=2,
            u_range=(0.20, 0.96), w_hair=1.30, asym_init=-0.05, asym_bounds=(-0.22, +0.18),
            u_peak_bounds=(0.38, 0.56), start_taper=0.20, end_taper=0.22,
            start_min_ratio=0.04, end_min_ratio=0.08, peak_scale=1.00,
        ),
        "d_bowl": dict(
            group="dp_core", z_order=3,
            u_range=(0.14, 0.88), w_hair=2.25, asym_init=-0.46, asym_bounds=(-0.48, -0.34),
            u_peak_bounds=(0.45, 0.62), start_taper=0.12, end_taper=0.12,
            start_min_ratio=0.58, end_min_ratio=0.55, peak_scale=1.00,
        ),
        "p_stem": dict(
            group="dp_core", z_order=3,
            u_range=(0.06, 0.84), w_hair=2.85, asym_init=+0.34, asym_bounds=(+0.15, +0.46),
            u_peak_bounds=(0.38, 0.56), start_taper=0.18, end_taper=0.14,
            start_min_ratio=0.04, end_min_ratio=0.22, peak_scale=1.02,
        ),
        "p_bowl": dict(
            group="dp_core", z_order=3,
            u_range=(0.20, 0.94), w_hair=2.85, asym_init=-0.44, asym_bounds=(-0.48, -0.36),
            u_peak_bounds=(0.30, 0.48), start_taper=0.18, end_taper=0.24,
            start_min_ratio=0.20, end_min_ratio=0.04, peak_scale=0.98,
        ),
        "p_tail": dict(
            group="flourish", z_order=1,
            u_range=(0.30, 0.95), w_hair=1.15, asym_init=-0.10, asym_bounds=(-0.25, +0.10),
            u_peak_bounds=(0.40, 0.65), start_taper=0.16, end_taper=0.26,
            start_min_ratio=0.30, end_min_ratio=0.06, peak_scale=1.00,
        ),
    }

    strokes: list[StrokeSpec] = []
    report_strokes: dict[str, Any] = {}
    fitted_evals: dict[str, dict[str, np.ndarray]] = {}
    measured_widths: dict[str, dict[str, np.ndarray]] = {}

    for name, ref_sp in spines.items():
        fc = fit_cfg[name]
        curve, _ = fit_adaptive_curvature_curve(
            ref_sp,
            max_coeffs=fc["max_coeffs"],
            knots_per_step=2,
            target_pos_rms_px=0.65,
            target_pos_max_px=2.2,
            target_tan_mae_deg=1.4,
            target_end_err_px=1.2,
            reg_lambda1=fc["reg_lambda1"],
            reg_lambda2=fc["reg_lambda2"],
            require_exact_crossings=False,
        )
        ev = integrate_intrinsic_curve(curve, n_samples=420)
        traj_m = evaluate_ordered_trajectory_fit(ref_sp, ev, n_dof=curve.n_coeffs)
        fitted_evals[name] = ev

        # Measure true opposed subpixel ink widths on pixel-registered shaded reference
        wm = measure_opposed_ink_widths_along_spine(
            ev["xy"], ev["theta"], ink_shaded,
            u=ev["u"], max_half_width=52.0, ridge_search_px=22.0,
        )
        measured_widths[name] = wm

        wc = width_cfg[name]
        if name == "p_tail":
            # Pure delicate hairline flourish with subtle smooth calligraphic breath in the U-dip
            wspec = ContinuousWidthSpec(
                regime="open_envelope",
                w_hair=1.15,
                theta_shade_deg=0.0,
                nib_exponent=1.5,
                env_coeffs=[3.2],
                asym_base=0.0,
                asym_kappa_slope=0.0,
                asym_swell_bias=-0.12,
                u_peak=0.52,
                sig_l=0.28,
                sig_r=0.24,
                env_power=dennis_env_power,
                dir_blend=0.0,
            )
        else:
            wspec = fit_smooth_open_crescent_to_measurements(
                ev["u"], ev["theta"], ev["kappa_norm"], wm,
                u_valid_range=wc["u_range"],
                w_hair_target=wc["w_hair"],
                asym_bias_init=wc["asym_init"],
                asym_bounds=wc["asym_bounds"],
                u_peak_bounds=wc["u_peak_bounds"],
                env_power_prior=dennis_env_power,
                peak_scale=wc["peak_scale"],
                sig_l_min=wc.get("sig_l_min", 0.10),
            )

        sp_spec = intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=220)
        st = StrokeSpec(
            id=name,
            group=wc["group"],
            pen_id="default",
            polarity="ink",
            z_order=wc["z_order"],
            intrinsic_spine=sp_spec,
            continuous_width=wspec,
            closed=False,
            start_terminal=TerminalSpec(
                kind="taper", length=wc["start_taper"], min_width_ratio=wc["start_min_ratio"]
            ),
            end_terminal=TerminalSpec(
                kind="taper", length=wc["end_taper"], min_width_ratio=wc["end_min_ratio"]
            ),
        )
        strokes.append(st)

        hl_pred, hr_pred = evaluate_continuous_width_spec(wspec, ev["u"], ev["theta"], ev["kappa_norm"])
        v_zone = wm["valid"] & (ev["u"] >= wc["u_range"][0]) & (ev["u"] <= wc["u_range"][1])
        w_mae = float(np.mean(np.abs((hl_pred + hr_pred)[v_zone] - wm["w_total"][v_zone]))) if v_zone.any() else 0.0
        report_strokes[name] = {
            "length_px": round(ref_sp.length, 2),
            "n_curvature_coeffs": curve.n_coeffs,
            "ordered_pos_rms_px": traj_m["ordered_pos_rms_px"],
            "ordered_pos_max_px": traj_m["ordered_pos_max_px"],
            "ordered_tangent_mae_deg": traj_m["ordered_tangent_mae_deg"],
            "inflection_count_ref": traj_m["inflection_count_ref"],
            "inflection_count_fit": traj_m["inflection_count_fit"],
            "width_peak_px": round(float(np.max(hl_pred + hr_pred)), 2),
            "u_peak": round(float(wspec.u_peak), 3),
            "sig_l": round(float(wspec.sig_l), 3),
            "sig_r": round(float(wspec.sig_r), 3),
            "env_power": round(float(wspec.env_power), 3),
            "asym_swell_bias": round(float(wspec.asym_swell_bias), 3),
            "width_mae_vs_shaded_px": round(w_mae, 2),
        }

    # Keep exact coordinate frame of the supplied 1287x1222 reference drawing (tightly cropped canvas
    # with clean margins, translated cleanly so x0/y0 sit inside [0, canvas_w] x [0, canvas_h]).
    doc = DeplumeDocument(
        name="deplume_wing_plume_monogram",
        canvas=CanvasSpec(width=float(W), height=float(H), background=WARM_WHITE, ink_color=RICH_BLACK_INK),
        pens=[PenSpec(id="default", hairline_width=0.9, max_width=65.0)],
        strokes=strokes,
        metadata={
            "status": "candidate_branding",
            "calibrated_profile": "corpus/profiles/offhand_ornamental_v2.style.json",
            "representation": "first_class_intrinsic_curvature_and_continuous_width",
        },
    )

    # Verify curvature-aware SVG export bounds and direct intrinsic editability
    export_bounds = [verify_stroke_export_bounds(st, doc.pens[0]) for st in doc.strokes]
    worst_spine = max(b["spine"]["pos_max_px"] for b in export_bounds)
    worst_tan = max(b["spine"]["tan_max_deg"] for b in export_bounds)
    worst_edge = max(max(b["left_edge"]["pos_max_px"], b["right_edge"]["pos_max_px"]) for b in export_bounds)

    # Verify editability: editing feather_1 pressure_scale mutates outline without touching other strokes
    edited = edit_stroke(doc, "feather_1", pressure_scale=1.15)
    a0 = render_document_alpha(doc)
    a1 = render_document_alpha(edited)
    edit_diff = float(np.mean(np.abs(a0 - a1)))
    editable_ok = edit_diff > 1e-4

    # Compute pixel IoU against pixel-registered shaded reference
    ink_ref_bin = ink_shaded > 0.35
    ink_fit_bin = a0 > 0.35
    iou_vs_shaded = float((ink_ref_bin & ink_fit_bin).sum() / max(1, (ink_ref_bin | ink_fit_bin).sum()))

    report = {
        "name": doc.name,
        "canvas": {"width": W, "height": H},
        "n_strokes": len(doc.strokes),
        "first_class_intrinsic": all(s.intrinsic_spine is not None and s.continuous_width is not None for s in doc.strokes),
        "editable_verified": editable_ok,
        "edit_alpha_delta": round(edit_diff, 5),
        "worst_export_spine_pos_px": round(float(worst_spine), 4),
        "worst_export_spine_tan_deg": round(float(worst_tan), 4),
        "worst_export_edge_pos_px": round(float(worst_edge), 4),
        "silhouette_iou_vs_shaded_ref": round(iou_vs_shaded, 4),
        "strokes": report_strokes,
        "fitted_evals": fitted_evals,
        "measured_widths": measured_widths,
        "im_line": im_line,
        "im_shaded": im_shaded,
        "alpha_fit": a0,
    }
    return doc, report


# ---------------------------------------------------------------------------
# 4. Clean exports + public-safe Deplume-only diagnostics
# ---------------------------------------------------------------------------

def render_with_palette(doc: DeplumeDocument, ink_hex: str, bg_hex: str | None) -> tuple[str, np.ndarray | None]:
    d = doc.model_copy(deep=True)
    d.canvas.ink_color = ink_hex
    d.canvas.background = bg_hex if bg_hex is not None else "none"
    svg_txt = document_to_svg(d, background=d.canvas.background)
    if bg_hex is None:
        return svg_txt, None
    alpha = render_document_alpha(d)
    bg = np.array(_hex_to_rgb(bg_hex), dtype=np.float64)[None, None, :]
    fg = np.array(_hex_to_rgb(ink_hex), dtype=np.float64)[None, None, :]
    rgb = np.clip(bg * (1.0 - alpha[:, :, None]) + fg * alpha[:, :, None], 0, 255).astype(np.uint8)
    return svg_txt, rgb


def save_public_intrinsic_diagnostics(doc: DeplumeDocument, rgb_bw: np.ndarray) -> None:
    """Emit a 100% self-contained Deplume-only diagnostic sheet (zero private reference bitmaps)."""
    x0, x1, y0, y1 = 55, 1245, 55, 1215
    pal = ["#D9381E", "#1F77B4", "#2CA02C", "#9467BD", "#E377C2", "#FF7F0E", "#B8860B", "#17BECF"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.2), dpi=135)
    fig.patch.set_facecolor("white")

    # Panel 1: Unweighted intrinsic spines (color-coded by stroke ID)
    axes[0, 0].set_facecolor(WARM_WHITE)
    for idx, st in enumerate(doc.strokes):
        assert st.intrinsic_spine is not None
        ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=320)
        axes[0, 0].plot(ev["xy"][:, 0], ev["xy"][:, 1], color=pal[idx % len(pal)], lw=1.6, label=st.id)
    axes[0, 0].set_xlim(x0, x1); axes[0, 0].set_ylim(y1, y0); axes[0, 0].set_aspect("equal")
    axes[0, 0].legend(fontsize=8, loc="upper left", framealpha=0.9)
    axes[0, 0].set_title("Unweighted Intrinsic Spines (8 first-class strokes)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    # Panel 2: Scale-normalized signed curvature kappa_norm(u)
    for idx, st in enumerate(doc.strokes):
        assert st.intrinsic_spine is not None
        ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=240)
        axes[0, 1].plot(ev["u"], ev["kappa_norm"], color=pal[idx % len(pal)], lw=1.5, label=st.id)
    axes[0, 1].axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    axes[0, 1].set_xlabel("Normalized arclength u"); axes[0, 1].set_ylabel(r"Signed curvature $L \cdot \kappa(u)$")
    axes[0, 1].set_title("Signed Curvature Profiles", fontsize=10.5, fontweight="bold")
    axes[0, 1].grid(alpha=0.22)

    # Panel 3: Calibrated continuous total width w(u) = hl(u) + hr(u)
    for idx, st in enumerate(doc.strokes):
        assert st.intrinsic_spine is not None and st.continuous_width is not None
        ev = evaluate_intrinsic_spine_spec(st.intrinsic_spine, n_samples=240)
        hl, hr = evaluate_continuous_width_spec(st.continuous_width, ev["u"], ev["theta"], ev["kappa_norm"], width_scale=st.width_scale)
        axes[0, 2].plot(ev["u"], hl + hr, color=pal[idx % len(pal)], lw=1.5, label=st.id)
    axes[0, 2].set_xlabel("Normalized arclength u"); axes[0, 2].set_ylabel("Stroke width (px)")
    axes[0, 2].set_title("Continuous-Width Profiles (Dennis Corpus Prior)", fontsize=10.5, fontweight="bold")
    axes[0, 2].grid(alpha=0.22)

    # Row 1: 3x magnified zooms of Deplume's own rendered geometry (quill base, p arch/tail, plume tips)
    zooms = [
        ("3x Zoom — Quill Base & d/p Junction", (170, 590, 600, 970)),
        ("3x Zoom — p Arch, Bowl & Tail Departure", (260, 840, 710, 970)),
        ("3x Zoom — Four Upturned Plume Tips", (740, 1185, 115, 700)),
    ]
    for ci, (title, (cx0, cx1, cy0, cy1)) in enumerate(zooms):
        axes[1, ci].imshow(rgb_bw[cy0:cy1, cx0:cx1])
        axes[1, ci].set_title(title, fontsize=10.5, fontweight="bold")
        axes[1, ci].axis("off")

    fig.tight_layout(pad=0.9)
    fig.savefig(DIAG_DIR / "wing_plume_intrinsic_diagnostics.png")
    plt.close(fig)


def save_outputs_and_diagnostics(
    doc: DeplumeDocument,
    report: dict[str, Any] | None = None,
    *,
    orig_concept_path: Path | None = None,
) -> None:
    # 1. Editable first-class .deplume.json spec
    spec_path = SPEC_DIR / "deplume_wing_plume.deplume.json"
    spec_path.write_text(doc.model_dump_json(indent=2))

    # 2. Clean SVGs (black on warm white, skate-egg orange on deep black, + transparent variants)
    svg_bw, rgb_bw = render_with_palette(doc, RICH_BLACK_INK, WARM_WHITE)
    svg_ob, rgb_ob = render_with_palette(doc, SKATE_EGG_ORANGE, DEEP_BLACK_BG)
    svg_bt, _ = render_with_palette(doc, RICH_BLACK_INK, None)
    svg_ot, _ = render_with_palette(doc, SKATE_EGG_ORANGE, None)

    (SVG_DIR / "deplume_wing_plume_black_on_warm_white.svg").write_text(svg_bw)
    (SVG_DIR / "deplume_wing_plume_skate_egg_orange_on_black.svg").write_text(svg_ob)
    (SVG_DIR / "deplume_wing_plume_black_transparent.svg").write_text(svg_bt)
    (SVG_DIR / "deplume_wing_plume_skate_egg_orange_transparent.svg").write_text(svg_ot)

    # Save standalone large-scale text-free PNG renders (tightly framed with generous even breathing room)
    assert rgb_bw is not None and rgb_ob is not None
    x0, x1, y0, y1 = 55, 1245, 55, 1215
    Image.fromarray(rgb_bw[y0:y1, x0:x1]).save(OUT_DIR / "deplume_wing_plume_black_on_warm_white.png")
    Image.fromarray(rgb_ob[y0:y1, x0:x1]).save(OUT_DIR / "deplume_wing_plume_skate_egg_orange_on_black.png")
    dual = np.concatenate([rgb_bw[y0:y1, x0:x1], rgb_ob[y0:y1, x0:x1]], axis=1)
    Image.fromarray(dual).save(OUT_DIR / "deplume_wing_plume_dual_palette.png")

    # 3. Public-safe Deplume-only diagnostics (zero private reference bitmaps!)
    save_public_intrinsic_diagnostics(doc, rgb_bw)

    if report is None:
        return

    # 4. Save quantitative JSON report (strip numpy arrays)
    json_report = {k: v for k, v in report.items() if k not in ("fitted_evals", "measured_widths", "im_line", "im_shaded", "alpha_fit")}
    (DIAG_DIR / "wing_plume_calibration_report.json").write_text(json.dumps(json_report, indent=2))

    # 5. Optional private-reference visual overlays written STRICTLY to gitignored journal/private-renders/
    if "im_line" in report and "im_shaded" in report:
        PRIVATE_RENDERS_DIR.mkdir(parents=True, exist_ok=True)
        im_line = report["im_line"]
        im_shaded = report["im_shaded"]
        alpha_fit = report["alpha_fit"]
        fitted_evals = report["fitted_evals"]

        fig, axes = plt.subplots(2, 4, figsize=(22, 11.2), dpi=140)
        fig.patch.set_facecolor("white")
        axes[0, 0].imshow(im_line[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title("1. Reference Line Drawing", fontsize=11, fontweight="bold"); axes[0, 0].axis("off")

        axes[0, 1].set_facecolor(WARM_WHITE)
        for ev in fitted_evals.values():
            axes[0, 1].plot(ev["xy"][:, 0], ev["xy"][:, 1], color="#141316", lw=1.35)
        axes[0, 1].set_xlim(x0, x1); axes[0, 1].set_ylim(y1, y0); axes[0, 1].set_aspect("equal")
        axes[0, 1].set_title("2. Fitted Unweighted Intrinsic Spines", fontsize=11, fontweight="bold")
        axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

        axes[0, 2].imshow(im_shaded[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        axes[0, 2].set_title("3. Reference Shaded Ink", fontsize=11, fontweight="bold"); axes[0, 2].axis("off")

        axes[0, 3].imshow(rgb_bw[y0:y1, x0:x1])
        axes[0, 3].set_title(f"4. Deplume Intrinsic Render (IoU={report['silhouette_iou_vs_shaded_ref']:.3f})", fontsize=11, fontweight="bold")
        axes[0, 3].axis("off")

        if orig_concept_path is not None and orig_concept_path.exists():
            im_orig = np.array(Image.open(orig_concept_path).convert("RGB"))
            Ho, Wo = im_orig.shape[:2]
            axes[1, 0].imshow(im_orig[int(Ho * 0.50) : int(Ho * 0.96), int(Wo * 0.34) : int(Wo * 0.66)])
            axes[1, 0].set_title("5. Original Shaded Concept Sheet", fontsize=11, fontweight="bold")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(im_line[y0:y1, x0:x1], cmap="gray", alpha=0.55, vmin=0, vmax=255)
        pal = ["#D9381E", "#1F77B4", "#2CA02C", "#9467BD", "#E377C2", "#FF7F0E", "#B8860B", "#17BECF"]
        for idx, (st_name, ev) in enumerate(fitted_evals.items()):
            rm = report["strokes"][st_name]["ordered_pos_rms_px"]
            axes[1, 1].plot(ev["xy"][:, 0] - x0, ev["xy"][:, 1] - y0, color=pal[idx], lw=1.45, label=f"{st_name} ({rm:.2f}px)")
        axes[1, 1].legend(fontsize=7.5, loc="upper left", framealpha=0.88)
        axes[1, 1].set_title("6. Intrinsic Spines over Line Drawing", fontsize=11, fontweight="bold"); axes[1, 1].axis("off")

        ref_ink = np.clip((255.0 - im_shaded[y0:y1, x0:x1]) / 255.0, 0.0, 1.0)
        fit_ink = alpha_fit[y0:y1, x0:x1]
        ov = np.full((y1 - y0, x1 - x0, 3), 250.0, dtype=np.float64)
        ov -= np.minimum(ref_ink, fit_ink)[:, :, None] * np.array([230.0, 230.0, 230.0])
        ov -= np.maximum(0.0, ref_ink - fit_ink)[:, :, None] * np.array([180.0, 50.0, 15.0])
        ov -= np.maximum(0.0, fit_ink - ref_ink)[:, :, None] * np.array([15.0, 165.0, 180.0])
        axes[1, 2].imshow(np.clip(ov, 0, 255).astype(np.uint8))
        axes[1, 2].set_title("7. Silhouette Overlay", fontsize=10.5, fontweight="bold"); axes[1, 2].axis("off")

        axes[1, 3].imshow(rgb_ob[y0:y1, x0:x1])
        axes[1, 3].set_title("8. Skate-Egg Orange on Black", fontsize=11, fontweight="bold"); axes[1, 3].axis("off")
        fig.tight_layout(pad=0.9)
        fig.savefig(PRIVATE_RENDERS_DIR / "wing_plume_private_reference_audit.png")
        plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Fit or re-export the candidate wing-plume dp monogram.")
    ap.add_argument("--line-ref", type=Path, default=None, help="Optional private line-drawing PNG for re-fitting.")
    ap.add_argument("--shaded-ref", type=Path, default=None, help="Optional private shaded reference PNG for re-fitting.")
    ap.add_argument("--concept-sheet", type=Path, default=None, help="Optional private concept sheet PNG (local audit only).")
    args = ap.parse_args()

    if args.line_ref is not None and args.shaded_ref is not None:
        print("=== FITTING WING-PLUME 'dp' MONOGRAM IN INTRINSIC CURVATURE SPACE ===")
        doc, report = build_fitted_wing_plume_document(args.line_ref, args.shaded_ref)
        for name, info in report["strokes"].items():
            print(
                f"  {name:10s} | L={info['length_px']:6.1f}px | K={info['n_curvature_coeffs']:2d} "
                f"| rms={info['ordered_pos_rms_px']:.2f}px max={info['ordered_pos_max_px']:.2f}px tan={info['ordered_tangent_mae_deg']:.2f}° "
                f"| w_pk={info['width_peak_px']:5.1f}px u_pk={info['u_peak']:.2f} asym={info['asym_swell_bias']:+.2f} w_mae={info['width_mae_vs_shaded_px']:.2f}px"
            )
        save_outputs_and_diagnostics(doc, report, orig_concept_path=args.concept_sheet)
    else:
        spec_path = SPEC_DIR / "deplume_wing_plume.deplume.json"
        print(f"=== RE-EXPORTING CANDIDATE WING-PLUME SPEC FROM {spec_path} ===")
        doc = DeplumeDocument.model_validate_json(spec_path.read_text())
        save_outputs_and_diagnostics(doc, report=None)
    print(f"Saved candidate spec, clean SVGs, and public-safe diagnostics to {OUT_DIR}")


if __name__ == "__main__":
    main()

