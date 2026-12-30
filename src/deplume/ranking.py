"""Joint whole-trajectory continuation ranking for missing-region completion.

Developed independently of stroke extraction after diagnosing why even perfect oracle
boundary stubs ranked the true 4-continuation topology 4th on dense crossing junctions.

Key geometric & calligraphic terms (zero per-specimen heuristics):
1. **Minimum-Variation Curve (MVC) energy** ``L^3 * int (d kappa / ds)^2 ds`` + co-circularity
   (zero for BOTH straight lines AND constant-curvature circular/oval arcs, fixing pure Elastica's
   bias against smooth same-side circular turns).
2. **Long surviving-arc continuation** (up to 140 px on each side): shared circle/line fit AND
   mutual osculating-arc extrapolation from each surviving tail onto its candidate partner, with
   Bayesian tail-length confidence weighting so unmeasured/short endpoints do not incur phantom
   curvature-jump penalties.
3. **Sheet-level nib-angle & pressure width law** estimated unsupervised from surviving strokes:
   evaluates nib-normalized width continuity so smooth downstroke swelling along a curving sweep
   is distinguished from hairline-to-broad-stem mismatches.
4. **Nested macro-oval alignment** using ``SeparatedMotifPrior.macro_arcs`` (strictly excluding
   planar pockets between intersecting strokes).
5. **Joint whole-partition constraints**: permits clean single transverse crossings, penalizes
   grazing overlaps / multi-intersections and hyperbolic anti-crossing ("kissing") swaps, and
   mildly rewards concentric nested oval tracks while retaining calibrated K-best ambiguity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .geometry import sample_spine_uniform, solve_hobby_spline, wrap_pi
from .motif import SeparatedMotifPrior
from .schema import BoundaryStub, DeplumeDocument, MissingRegionSpec
from .stroke import expand_stroke


@dataclass
class NibWidthModel:
    """Unsupervised directional nib width law ``w(theta) = w_hair + w_swell * |sin(theta - nib_angle)|^1.5``."""

    nib_angle_rad: float
    w_hair: float
    w_swell: float
    correlation: float
    sample_count: int

    def expected_width(self, tangent_deg: float) -> float:
        th = math.radians(tangent_deg)
        s = abs(math.sin(th - self.nib_angle_rad))
        return max(0.6, self.w_hair + self.w_swell * (s**1.5))


def estimate_nib_width_model(doc: DeplumeDocument) -> NibWidthModel:
    """Estimate the dominant calligraphic nib axis and swell range from surviving strokes."""
    pens = doc.pen_map()
    thetas: list[float] = []
    widths: list[float] = []
    for st in doc.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=11)
        if len(exp.spine_pts) < 4:
            continue
        pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        dxy = np.gradient(pts, axis=0)
        ws = exp.half_widths_l + exp.half_widths_r
        ang = np.arctan2(dxy[:, 1], dxy[:, 0])
        # Subsample evenly to avoid overweighting dense strokes
        step = max(1, len(pts) // 24)
        thetas.extend(ang[::step].tolist())
        widths.extend(ws[::step].tolist())

    if len(widths) < 20:
        return NibWidthModel(nib_angle_rad=math.radians(-42.0), w_hair=1.2, w_swell=3.2, correlation=0.0, sample_count=len(widths))

    th_arr = np.asarray(thetas, dtype=np.float64)
    w_arr = np.asarray(widths, dtype=np.float64)
    w_hair = float(np.percentile(w_arr, 15))
    w_peak = float(np.percentile(w_arr, 90))
    w_swell = max(0.5, w_peak - w_hair)

    best_ang = math.radians(-42.0)
    best_corr = -1.0
    w_c = w_arr - float(np.mean(w_arr))
    w_std = float(np.linalg.norm(w_c)) + 1e-8
    for deg in range(-90, 90, 5):
        rad = math.radians(deg)
        pred = np.abs(np.sin(th_arr - rad)) ** 1.5
        pc = pred - float(np.mean(pred))
        corr = float(np.dot(pc, w_c) / ((float(np.linalg.norm(pc)) + 1e-8) * w_std))
        if corr > best_corr:
            best_corr = corr
            best_ang = rad

    # Only trust directional modulation if correlation is genuinely positive
    eff_swell = w_swell * float(np.clip(best_corr * 1.4, 0.0, 1.0))
    return NibWidthModel(
        nib_angle_rad=best_ang,
        w_hair=max(0.6, w_hair),
        w_swell=eff_swell,
        correlation=round(float(max(0.0, best_corr)), 4),
        sample_count=len(widths),
    )


def _fit_circle_or_line_signed(
    pts: np.ndarray,
) -> tuple[float, np.ndarray | None, float | None, float]:
    """Fit best circle or line to ordered points ``pts (N, 2)``.

    Returns ``(rms_px, center_xy_or_None, radius_or_None, abs_curvature)``.
    """
    if len(pts) < 3:
        return 0.0, None, None, 0.0
    mean = pts.mean(axis=0)
    q = pts - mean
    cov = np.cov(q.T)
    eigvals, _ = np.linalg.eigh(cov)
    line_rms = float(math.sqrt(max(float(eigvals[0]), 0.0)))

    x, y = q[:, 0], q[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = 0.5 * sol[0], 0.5 * sol[1]
        r2 = sol[2] + cx * cx + cy * cy
        if r2 > 4.0:
            rad = math.sqrt(float(r2))
            if rad < 4500.0:
                dists = np.hypot(x - cx, y - cy) - rad
                circ_rms = float(math.sqrt(float(np.mean(dists * dists))))
                if circ_rms < line_rms * 0.96:
                    return circ_rms, np.array([cx + mean[0], cy + mean[1]]), rad, 1.0 / rad
    except np.linalg.LinAlgError:
        pass
    return line_rms, None, None, 0.0


def _extrapolate_tail_error(
    tail_pts: np.ndarray,
    stub_pt: np.ndarray,
    stub_tan_in: np.ndarray,
    target_pt: np.ndarray,
    target_tan_exit: np.ndarray,
) -> tuple[float, float]:
    """Extrapolate the osculating circle/line of ``tail_pts`` (ordered outward from ``stub_pt``)
    forward to ``target_pt``; return ``(pos_err_px, tan_err_rad)``.
    """
    if len(tail_pts) < 4:
        return 0.0, 0.0
    # Ordered moving TOWARD stub_pt: tail_pts[::-1]
    ordered = tail_pts[::-1]
    rms, center, rad, k_abs = _fit_circle_or_line_signed(ordered)
    chord = target_pt - stub_pt
    dist = max(float(np.linalg.norm(chord)), 1.0)

    if center is not None and rad is not None and 16.0 <= rad <= 1200.0 and rms < max(3.5, 0.08 * dist):
        # Extrapolate along fitted circle
        pos_err = abs(float(np.hypot(target_pt[0] - center[0], target_pt[1] - center[1])) - rad)
        # Expected tangent at target_pt on circle consistent with stub_tan_in
        r_s = stub_pt - center
        r_t = target_pt - center
        # Determine traversal orientation (CCW = +1, CW = -1)
        cross_s = float(r_s[0] * stub_tan_in[1] - r_s[1] * stub_tan_in[0])
        sgn = 1.0 if cross_s >= 0.0 else -1.0
        rt_n = max(float(np.hypot(r_t[0], r_t[1])), 1e-6)
        t_pred = sgn * np.array([-r_t[1] / rt_n, r_t[0] / rt_n])
        dot = float(np.clip(np.dot(t_pred, target_tan_exit), -1.0, 1.0))
        tan_err = math.acos(dot)
        return pos_err, tan_err

    # Fallback: straight-line continuation along robust tail chord tangent
    v_tail = ordered[-1] - ordered[0]
    nt = float(np.linalg.norm(v_tail))
    u_tail = (v_tail / nt) if nt > 2.0 else stub_tan_in
    # Perpendicular distance from target_pt to ray stub_pt + s * u_tail
    proj = float(np.dot(chord, u_tail))
    if proj <= 0.0:
        pos_err = dist
    else:
        perp = chord - proj * u_tail
        pos_err = float(np.linalg.norm(perp))
    dot = float(np.clip(np.dot(u_tail, target_tan_exit), -1.0, 1.0))
    tan_err = math.acos(dot)
    return pos_err, tan_err


def score_pair_joint_trajectory(
    a: BoundaryStub,
    b: BoundaryStub,
    ctx_a: Any | None,
    ctx_b: Any | None,
    region: MissingRegionSpec,
    poly: Polygon,
    motif: Any,
    nib_model: NibWidthModel,
    canvas_w: float,
    canvas_h: float,
    *,
    endpoint_geom_fn: Any,
    build_bridge_fn: Any,
) -> dict[str, Any]:
    """Principled whole-trajectory continuation cost between stubs ``a`` and ``b``.

    Key improvements over v1:
    - Uses Minimum-Variation Curve energy ``L^3 int (d kappa / ds)^2 ds`` + co-circularity so
      clean constant-curvature circular/oval arcs are NOT punished as straight-line failures.
    - Uses longer surviving arcs (up to 140 px) with mutual osculating-arc extrapolation and
      Bayesian tail-length confidence weighting on boundary curvature continuity.
    - Uses sheet-level nib-angle width normalization alongside width-slope continuity.
    - Rewards alignment with ``SeparatedMotifPrior.macro_arcs`` without assuming planar pockets are loops.
    """
    ep = endpoint_geom_fn(a, b)
    mode = str(ep["mode"])
    dist = float(ep["dist"])

    pa = np.array(a.point, dtype=np.float64)
    pb = np.array(b.point, dtype=np.float64)
    chord = pb - pa
    u_ch = chord / max(dist, 1e-6)
    ta_rad = math.radians(a.tangent_deg)
    tb_rad = math.radians(b.tangent_deg)
    va = np.array([math.cos(ta_rad), math.sin(ta_rad)])
    vb = np.array([math.cos(tb_rad), math.sin(tb_rad)])
    ang_c = math.atan2(u_ch[1], u_ch[0])
    alpha_a = wrap_pi(ang_c - ta_rad)
    alpha_b = wrap_pi(math.atan2(-vb[1], -vb[0]) - ang_c)

    # Co-circularity error: ZERO for any perfect circle (including same-side arcs!)
    cocirc_err = abs(wrap_pi(alpha_a - alpha_b))
    turn_total = abs(alpha_a) + abs(alpha_b)

    # For interior holes, allow direct Hobby arc (which naturally traces a constant-curvature circular
    # arc when alpha_a ≈ alpha_b, even for same-side arcs!), rather than artificially expanding outside.
    eff_mode = "across_bridge" if (region.kind == "hole" and mode == "oval_turn") else mode

    st_bridge = build_bridge_fn(
        a,
        b,
        "cand_bridge",
        mode=eff_mode,
        motif=motif,
        expansion_factor=1.0,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
    )
    segs = solve_hobby_spline(st_bridge.knots, closed=False)
    if not segs:
        return {
            **ep,
            "bridge_pts": np.array([a.point, b.point], dtype=np.float64),
            "bridge_kappas": np.zeros(2),
            "c_mvc": 4.0,
            "c_global_arc": 4.0,
            "c_outside": 0.0,
        }

    zs, tans, s_arc = sample_spine_uniform(segs, n_samples=37)
    b_pts = np.column_stack([zs.real, zs.imag])
    L_b = max(float(s_arc[-1]), 1.0)

    # 1. Curvature profile, MVC energy (zero for straight lines AND circular arcs!), mild Elastica,
    #    and calibrated inflection penalty (tolerates gentle calligraphic S-stems!)
    ds = np.maximum(np.diff(s_arc), 1e-4)
    angles = np.unwrap(np.arctan2(tans.imag, tans.real))
    kappas = np.diff(angles) / ds
    dk_ds = np.diff(kappas) / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-4) if len(kappas) >= 2 else np.zeros(0)
    ds_mid = 0.5 * (ds[:-1] + ds[1:]) if len(kappas) >= 2 else np.zeros(0)

    # Minimum-Variation Curve energy (dimensionless): L^3 * int (dk/ds)^2 ds
    mvc_energy = float((L_b**3) * np.sum((dk_ds**2) * ds_mid)) if len(dk_ds) else 0.0
    elastica = float(L_b * np.sum((kappas**2) * ds)) if len(kappas) else 0.0

    # Milder Elastica (does not crush smooth constant-curvature arcs!) + strong MVC + co-circularity!
    k_pos = float(np.max(kappas)) if len(kappas) else 0.0
    k_neg = float(np.min(kappas)) if len(kappas) else 0.0
    minor_lobe = min(abs(k_pos * L_b), abs(k_neg * L_b)) if (k_pos > 0.002 and k_neg < -0.002) else 0.0
    # Only penalize pronounced unmotivated S-hooks (minor_lobe > 0.25 rad); gentle S-stems pay near zero
    inflect_pen = 1.35 * max(0.0, minor_lobe - 0.22) ** 1.6

    # Pure constant-curvature circular arc bonus: when cocirc_err is small and curvature has one sign,
    # bending around a circle is natural calligraphic motion up to ~135 deg!
    is_monotone_arc = (minor_lobe < 0.12) and (turn_total < math.radians(150.0))
    elastica_w = 0.13 if is_monotone_arc else 0.30
    c_mvc = min(0.035 * mvc_energy + elastica_w * elastica + inflect_pen, 12.0)
    c_cocirc = min(1.85 * (cocirc_err**2) + (0.28 * (turn_total**2) if not is_monotone_arc else 0.08 * (turn_total**2)), 8.0)

    # 2. Long surviving-arc compatibility (up to 140 px on each side!):
    #    both shared circle/line RMS AND mutual osculating-arc extrapolation!
    c_global_arc = 0.0
    tail_a_len = float(ctx_a.tail_s[-1]) if (ctx_a is not None and len(ctx_a.tail_s) > 0) else 0.0
    tail_b_len = float(ctx_b.tail_s[-1]) if (ctx_b is not None and len(ctx_b.tail_s) > 0) else 0.0
    conf_a = float(np.clip(tail_a_len / 50.0, 0.0, 1.0))
    conf_b = float(np.clip(tail_b_len / 50.0, 0.0, 1.0))

    if ctx_a is not None and ctx_b is not None and tail_a_len >= 12.0 and tail_b_len >= 12.0:
        ta_m = ctx_a.tail_s <= 135.0
        tb_m = ctx_b.tail_s <= 135.0
        pa_tail = ctx_a.tail_pts[ta_m] if np.sum(ta_m) >= 4 else ctx_a.tail_pts
        pb_tail = ctx_b.tail_pts[tb_m] if np.sum(tb_m) >= 4 else ctx_b.tail_pts
        sa_pts = pa_tail[np.linspace(0, len(pa_tail) - 1, min(16, len(pa_tail))).astype(int)]
        sb_pts = pb_tail[np.linspace(0, len(pb_tail) - 1, min(16, len(pb_tail))).astype(int)]
        comb = np.vstack([sa_pts[::-1], sb_pts])
        rms_px, _, _, k_fit = _fit_circle_or_line_signed(comb)
        span_ref = max(dist, 35.0)
        norm_rms = rms_px / span_ref

        # Mutual osculating-arc extrapolation from each long surviving tail to the opposite stub
        pos_ab, tan_ab = _extrapolate_tail_error(pa_tail, pa, va, pb, -vb)
        pos_ba, tan_ba = _extrapolate_tail_error(pb_tail, pb, vb, pa, -va)
        # Weight each direction by the reliability (length) of the extrapolating surviving tail!
        w_ab = conf_a
        w_ba = conf_b
        w_sum = max(w_ab + w_ba, 1e-4)
        extrap_pos = (w_ab * (pos_ab / span_ref) + w_ba * (pos_ba / span_ref)) / w_sum
        extrap_tan = (w_ab * tan_ab + w_ba * tan_ba) / w_sum

        pair_tail_w = 0.5 * (conf_a + conf_b)
        c_global_arc = pair_tail_w * min(
            22.0 * (norm_rms**2) + 4.5 * (extrap_pos**2) + 0.95 * (extrap_tan**2),
            7.5,
        )
        # Reward matching bridge curvature scale to fitted global arc
        k_bridge_med = float(np.median(np.abs(kappas))) if len(kappas) else 0.0
        c_global_arc += pair_tail_w * min(0.40 * ((abs(k_bridge_med - k_fit) * span_ref) ** 2), 2.0)

    # 3. Bayesian tail-weighted boundary curvature continuity (no phantom penalty when k is unmeasured!)
    k_start = float(np.median(kappas[:4])) if len(kappas) >= 4 else 0.0
    k_end = float(np.median(kappas[-4:])) if len(kappas) >= 4 else 0.0
    # If ctx is absent (e.g. endpoint-only oracle stubs), check if a.curvature is non-zero before penalizing
    eff_ca = conf_a if ctx_a is not None else (0.7 if abs(a.curvature) > 1e-5 else 0.0)
    eff_cb = conf_b if ctx_b is not None else (0.7 if abs(b.curvature) > 1e-5 else 0.0)
    dk_a = abs(k_start - a.curvature) * max(dist, 22.0)
    dk_b = abs(k_end - (-b.curvature)) * max(dist, 22.0)
    c_curv = min(0.42 * (eff_ca * (dk_a**2) + eff_cb * (dk_b**2)), 4.5)
    # Turning-sense consistency bonus when BOTH tails have strong curvature in the SAME circle direction!
    if eff_ca > 0.4 and eff_cb > 0.4 and abs(a.curvature) > 0.004 and abs(b.curvature) > 0.004:
        # Traversing a -> b: a's curvature is +a.curvature, b's expected curvature is -b.curvature
        if (a.curvature * (-b.curvature) > 0.0) and (k_start * a.curvature > 0.0) and (k_end * (-b.curvature) > 0.0):
            c_curv = max(0.0, c_curv - 0.55)

    # 4. Nib-normalized width & pressure evolution continuity
    wa, wb = max(0.6, a.width_px), max(0.6, b.width_px)
    exp_wa = nib_model.expected_width(a.tangent_deg)
    exp_wb = nib_model.expected_width(b.tangent_deg + 180.0)
    # Normalized pressure ratio (removes expected broad-nib directional modulation!)
    norm_log_w = abs(math.log(((wa + 0.5) / (exp_wa + 0.5)) / ((wb + 0.5) / (exp_wb + 0.5))))
    raw_log_w = abs(math.log((wa + 0.5) / (wb + 0.5)))
    # Blend nib-normalized and raw width continuity according to nib model correlation
    alpha_nib = float(np.clip(nib_model.correlation * 1.3, 0.0, 0.65))
    eff_log_w = alpha_nib * norm_log_w + (1.0 - alpha_nib) * raw_log_w
    w_pred_mid_a = wa + a.width_slope * min(dist * 0.5, 45.0)
    w_pred_mid_b = wb + b.width_slope * min(dist * 0.5, 45.0)
    w_slope_err = abs(w_pred_mid_a - w_pred_mid_b) / max(wa + wb + 1.0, 2.0)
    c_w = 2.4 * (eff_log_w**2) + 0.75 * min(w_slope_err**2, 2.5)

    # 5. Negative-evidence interior containment
    c_outside = 0.0
    if region.kind in ("hole", "synthetic_mask") and len(b_pts) > 4:
        p_allow = poly.buffer(7.5)
        inner = b_pts[2:-2]
        n_out = sum(1 for x, y in inner if not p_allow.contains(Point(float(x), float(y))))
        frac_out = n_out / max(len(inner), 1)
        c_outside = 8.0 * (frac_out**2) + (2.5 if frac_out > 0.45 else 0.0)

    # 6. Nested macro-oval geometry alignment (strictly from macro_arcs, NEVER planar pockets!)
    c_macro_bonus = 0.0
    if isinstance(motif, SeparatedMotifPrior) and motif.macro_arcs.count >= 3 and is_monotone_arc:
        k_med = float(np.median(np.abs(kappas))) if len(kappas) else 0.0
        if k_med > 1e-4:
            r_br = 1.0 / k_med
            r_lo = 0.45 * motif.macro_arcs.median_radius_px
            r_hi = 2.0 * max(motif.macro_arcs.p75_radius_px, motif.macro_arcs.median_radius_px)
            if r_lo <= r_br <= r_hi and cocirc_err < math.radians(22.0) and mvc_energy < 8.0:
                c_macro_bonus = -0.35

    # 7. Scale & detour regularity + close-stub pinch guard
    detour = L_b / max(dist, 1.0)
    c_detour = 1.4 * max(0.0, detour - 1.42) ** 2 if eff_mode != "oval_turn" else 0.35 * max(0.0, detour - 2.4) ** 2
    c_self_pinch = 4.5 if (dist < 14.0 and abs(wrap_pi(ta_rad - tb_rad)) > math.radians(25.0)) else 0.0
    c_len = 0.0014 * L_b + c_detour + c_self_pinch

    total = max(0.02, c_mvc + c_cocirc + c_global_arc + c_curv + c_w + c_outside + c_len + c_macro_bonus)
    return {
        "mode": eff_mode,
        "dist": dist,
        "bridge_len": L_b,
        "bridge_pts": b_pts,
        "bridge_kappas": kappas,
        "mvc_energy": float(mvc_energy),
        "elastica": float(elastica),
        "is_monotone_arc": bool(is_monotone_arc),
        "cost": float(total),
        "endpoint_cost": float(ep["cost"]),
        "c_tan": float(c_cocirc + c_mvc),
        "c_mvc": float(c_mvc),
        "c_cocirc": float(c_cocirc),
        "c_bend_energy": float(c_mvc),
        "c_global_arc": float(c_global_arc),
        "c_curv": float(c_curv),
        "c_w": float(c_w),
        "c_outside": float(c_outside),
        "c_macro_bonus": float(c_macro_bonus),
        "c_len": float(c_len),
    }


def score_joint_partition_interaction(
    pairs: list[tuple[int, int]],
    pinfo: dict[tuple[int, int], dict[str, Any]],
) -> float:
    """Joint multi-trajectory interaction term over an entire candidate pairing partition.

    - Clean single transverse crossings (22..90 deg): 0 penalty (natural in flourishing!).
    - Grazing overlaps (< 16 deg) or multiple intersections between the same pair: strong penalty.
    - Hyperbolic anti-crossing ("kissing swap"): two non-crossing curved bridges approaching within
      22 px while bending AWAY from each other with opposite curvature signs -> penalized!
    - Nested concentric oval tracks: two non-crossing bridges running nearly parallel with matching
      curvature sense and consistent spacing (6..38 px) -> mild geometric coherence bonus!
    """
    if len(pairs) < 2:
        return 0.0

    delta = 0.0
    entries: list[tuple[LineString, np.ndarray, np.ndarray, float]] = []
    for k in pairs:
        info = pinfo[k]
        pts = info.get("bridge_pts")
        kaps = info.get("bridge_kappas")
        if pts is not None and len(pts) >= 4:
            ls = LineString([(float(x), float(y)) for x, y in pts])
            ka = np.asarray(kaps, dtype=np.float64) if kaps is not None else np.zeros(len(pts) - 1)
            el = float(info.get("elastica", 0.0))
            entries.append((ls, pts, ka, el))

    for i in range(len(entries)):
        ls_a, pts_a, ka, el_a = entries[i]
        # Interior slices avoid shared-boundary endpoint proximity
        ia_pts = pts_a[3:-3] if len(pts_a) > 8 else pts_a[1:-1]
        for j in range(i + 1, len(entries)):
            ls_b, pts_b, kb, el_b = entries[j]
            ib_pts = pts_b[3:-3] if len(pts_b) > 8 else pts_b[1:-1]

            if ls_a.intersects(ls_b):
                inter = ls_a.intersection(ls_b)
                if inter.geom_type == "Point":
                    ix, iy = inter.x, inter.y
                elif inter.geom_type == "MultiPoint" and len(inter.geoms) > 0:
                    delta += 1.6 * (len(inter.geoms) - 1)
                    ix, iy = inter.geoms[0].x, inter.geoms[0].y
                else:
                    delta += 1.8
                    continue
                ia = int(np.argmin(np.hypot(pts_a[:, 0] - ix, pts_a[:, 1] - iy)))
                ib = int(np.argmin(np.hypot(pts_b[:, 0] - ix, pts_b[:, 1] - iy)))
                va = pts_a[min(len(pts_a) - 1, ia + 1)] - pts_a[max(0, ia - 1)]
                vb = pts_b[min(len(pts_b) - 1, ib + 1)] - pts_b[max(0, ib - 1)]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if na > 1e-5 and nb > 1e-5:
                    ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(va, vb)) / (na * nb)))))
                    if ang < 16.0:
                        delta += 2.0 * ((16.0 - ang) / 16.0) ** 2
                continue

            # Non-crossing pair: measure closest interior approach
            if len(ia_pts) < 2 or len(ib_pts) < 2:
                continue
            diff_m = ia_pts[:, None, :] - ib_pts[None, :, :]
            d_mat = np.hypot(diff_m[:, :, 0], diff_m[:, :, 1])
            flat_idx = int(np.argmin(d_mat))
            ri, rj = divmod(flat_idx, d_mat.shape[1])
            d_min = float(d_mat[ri, rj])
            if d_min > 36.0:
                continue

            # Local tangents and curvature vectors (acceleration toward center of curvature) at closest approach
            pa_c = ia_pts[ri]
            pb_c = ib_pts[rj]
            # Map back into full pts_a / pts_b
            fa = ri + (3 if len(pts_a) > 8 else 1)
            fb = rj + (3 if len(pts_b) > 8 else 1)
            ta = pts_a[min(len(pts_a) - 1, fa + 1)] - pts_a[max(0, fa - 1)]
            tb = pts_b[min(len(pts_b) - 1, fb + 1)] - pts_b[max(0, fb - 1)]
            nta, ntb = float(np.linalg.norm(ta)), float(np.linalg.norm(tb))
            if nta < 1e-5 or ntb < 1e-5:
                continue
            ua, ub = ta / nta, tb / ntb
            par_dot = abs(float(np.dot(ua, ub)))

            # Normal acceleration vectors pointing toward each curve's concave side
            ka_loc = float(ka[min(len(ka) - 1, max(0, fa - 1))]) if len(ka) else 0.0
            kb_loc = float(kb[min(len(kb) - 1, max(0, fb - 1))]) if len(kb) else 0.0
            na_vec = np.array([-ua[1], ua[0]]) * ka_loc
            nb_vec = np.array([-ub[1], ub[0]]) * kb_loc

            sep = pb_c - pa_c
            sep_n = max(float(np.linalg.norm(sep)), 1e-5)
            u_sep = sep / sep_n

            # Check if A curves AWAY from B (na_vec . u_sep < 0) AND B curves AWAY from A (nb_vec . u_sep > 0)
            away_a = -float(np.dot(na_vec, u_sep))
            away_b = float(np.dot(nb_vec, u_sep))
            if d_min < 24.0 and away_a > 0.004 and away_b > 0.004 and min(el_a, el_b) > 0.20:
                # Hyperbolic anti-crossing ("kissing swap") signature!
                strength = min(1.5, 45.0 * min(away_a, away_b)) * math.exp(-d_min / 18.0)
                delta += 1.45 * strength
            elif 6.0 <= d_min <= 34.0 and par_dot > 0.88:
                # Check concentric nested oval track: both curves bend in the SAME direction!
                if float(np.dot(na_vec, nb_vec)) > 0.0 and (abs(ka_loc) > 0.0015 or abs(kb_loc) > 0.0015):
                    delta -= 0.22

    return float(delta)
