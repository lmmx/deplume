"""Reusable blind missing-region completion, global-trajectory ranking, and per-region evaluation.

Infers multiple plausible continuations into physically missing or synthetically
masked regions using boundary-truncated crossing detection, ray-piercing stub
extraction, global reconstructed trajectory scoring (Elastica bending energy,
surviving-tail arc/circle continuity, curvature/width/scale continuity, and
empty-paper negative evidence), and K-best per-region pairing enumeration.
Preserves ambiguity explicitly via posterior probabilities, Shannon entropy,
and per-stub marginal assignment distributions.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from .coils import detect_planar_oval_cycles, detect_self_crossing_turns
from .evaluate import compare_alphas
from .geometry import sample_spine_uniform, solve_hobby_spline, wrap_pi
from .ipm import detect_elliptical_loops
from .motif import (
    SeparatedMotifPrior,
    estimate_separated_motif_prior,
    recommend_oval_turn_depth,
    should_propose_coil_in_region,
)
from .procedural import evaluate_rule, materialize_strokes
from .ranking import (
    NibWidthModel,
    estimate_nib_width_model,
    score_joint_partition_interaction,
    score_pair_joint_trajectory,
)
from .recover import RecoveryConfig, _fit_hobby_knots_to_polyline, recover_from_alpha
from .render import expand_document, render_document_alpha
from .schema import (
    BoundaryStub,
    CompletionHypothesis,
    ContinuousCoilRule,
    DeplumeDocument,
    KnotSpec,
    LoopTrainRule,
    MissingRegionSpec,
    PenSpec,
    ProceduralRule,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)
from .stroke import expand_stroke


def polygon_to_mask(polygon: Sequence[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Rasterize a polygon into a boolean ``(H, W)`` mask."""
    from PIL import Image, ImageDraw

    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    if len(polygon) >= 3:
        draw.polygon([(float(x), float(y)) for x, y in polygon], fill=255)
    return np.asarray(im, dtype=np.uint8) > 127


def mask_alpha_with_regions(alpha: np.ndarray, regions: Sequence[MissingRegionSpec]) -> tuple[np.ndarray, np.ndarray]:
    """Zero out ink alpha inside all ``regions`` and return ``(masked_alpha, union_mask)``."""
    h, w = alpha.shape
    union_m = np.zeros((h, w), dtype=bool)
    for r in regions:
        union_m |= polygon_to_mask(r.polygon, w, h)
    masked = np.where(union_m, 0.0, alpha)
    return masked, union_m


@dataclass
class MotifStats:
    """Empirical ornamental statistics measured strictly from surviving ink outside missing regions."""

    median_rx: float
    median_ry: float
    median_aspect: float
    median_tilt_deg: float
    median_spacing: float
    median_peak_width: float
    median_hairline_width: float
    oval_count: int


@dataclass
class StubContext:
    """Surviving global trajectory history behind a boundary stub."""

    stub: BoundaryStub
    tail_pts: np.ndarray  # (M, 2) ordered from boundary point backwards into surviving ink
    tail_s: np.ndarray  # (M,) arc-length backwards from boundary (0 at boundary)
    tail_widths: np.ndarray  # (M,) total stroke width along surviving tail
    parent_length_px: float = 0.0


def estimate_surviving_motif_stats(doc: DeplumeDocument) -> MotifStats:
    """Estimate empirical oval scale, aspect, spacing, and width range from surviving geometry."""
    ipm_sum = doc.metadata.get("ipm_summary", {})
    recs = ipm_sum.get("detected_loop_records", [])
    if not recs:
        loops = detect_elliptical_loops(doc)
        sc = detect_self_crossing_turns(doc)
        pl = detect_planar_oval_cycles(doc)
        recs = [
            {"cx": l.cx, "cy": l.cy, "rx": l.rx, "ry": l.ry, "angle_deg": l.angle_deg, "peak_width": l.peak_width}
            for l in loops
        ] + [
            {"cx": t.cx, "cy": t.cy, "rx": t.rx, "ry": t.ry, "angle_deg": t.angle_deg, "peak_width": t.peak_width}
            for t in (sc + pl)
        ]

    pens = doc.pen_map()
    all_w: list[float] = []
    for st in doc.strokes:
        if st.width_profile:
            all_w.extend(wp.wl + wp.wr for wp in st.width_profile)
        else:
            exp = expand_stroke(st, pens.get(st.pen_id, pens["default"]), samples_per_seg=9)
            if len(exp.half_widths_l):
                all_w.extend((exp.half_widths_l + exp.half_widths_r).tolist())
    hair_w = float(np.clip(np.percentile(all_w, 12), 1.0, 4.0)) if all_w else 1.6
    peak_w = float(np.clip(np.percentile(all_w, 96), hair_w + 2.0, 24.0)) if all_w else 8.0

    if not recs:
        scale_ref = min(doc.canvas.width, doc.canvas.height)
        return MotifStats(
            median_rx=max(24.0, 0.08 * scale_ref),
            median_ry=max(14.0, 0.045 * scale_ref),
            median_aspect=1.75,
            median_tilt_deg=-15.0,
            median_spacing=max(32.0, 0.09 * scale_ref),
            median_peak_width=peak_w,
            median_hairline_width=hair_w,
            oval_count=0,
        )

    rxs = np.array([r["rx"] for r in recs], dtype=np.float64)
    rys = np.array([r["ry"] for r in recs], dtype=np.float64)
    angs = np.array([r["angle_deg"] for r in recs], dtype=np.float64)
    pws = np.array([r.get("peak_width", peak_w) for r in recs], dtype=np.float64)

    centers = np.array([[r["cx"], r["cy"]] for r in recs], dtype=np.float64)
    if len(centers) >= 2:
        dmat = np.hypot(centers[:, 0:1] - centers[:, 0:1].T, centers[:, 1:2] - centers[:, 1:2].T)
        np.fill_diagonal(dmat, 1e9)
        nn_dists = np.min(dmat, axis=1)
        med_sp = float(np.clip(np.median(nn_dists), 0.7 * float(np.median(rxs)), 3.5 * float(np.median(rxs))))
    else:
        med_sp = float(1.4 * np.median(rxs))

    return MotifStats(
        median_rx=float(np.median(rxs)),
        median_ry=float(np.median(rys)),
        median_aspect=float(np.median(rxs / np.maximum(rys, 1.0))),
        median_tilt_deg=float(np.median(angs)),
        median_spacing=med_sp,
        median_peak_width=float(np.median(pws)),
        median_hairline_width=hair_w,
        oval_count=len(recs),
    )


def _resample_uniform_with_widths(
    pts: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    s_arc: np.ndarray,
    step_px: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tot = float(s_arc[-1])
    n = max(4, int(round(tot / step_px)) + 1)
    s_u = np.linspace(0.0, tot, n)
    px = np.interp(s_u, s_arc, pts[:, 0])
    py = np.interp(s_u, s_arc, pts[:, 1])
    wl_u = np.interp(s_u, s_arc, wl)
    wr_u = np.interp(s_u, s_arc, wr)
    return np.column_stack([px, py]), wl_u, wr_u, s_u


def _ray_pierces_polygon(
    origin: np.ndarray,
    direction: np.ndarray,
    poly: Polygon,
    max_reach: float,
    curvature: float = 0.0,
    buf_px: float = 1.5,
) -> tuple[bool, float]:
    """Return ``(pierces, entry_dist)`` testing whether the forward ray/osculating arc enters ``poly``."""
    p_buf = poly.buffer(buf_px)
    if p_buf.contains(Point(float(origin[0]), float(origin[1]))):
        return True, 0.0

    # Test both straight tangent ray and gentle osculating arc
    steps = np.linspace(0.0, max_reach, max(10, int(math.ceil(max_reach / 1.5)) + 1))
    # 1. Straight ray
    for d in steps[1:]:
        q = origin + direction * float(d)
        if p_buf.contains(Point(float(q[0]), float(q[1]))):
            return True, float(d)

    # 2. Gentle osculating arc (handles curved sweeps approaching the tear rim)
    k_eff = float(np.clip(curvature, -0.035, 0.035))
    if abs(k_eff) > 1e-4:
        th = math.atan2(float(direction[1]), float(direction[0]))
        curr = origin.copy()
        ds = float(steps[1] - steps[0])
        traveled = 0.0
        for _ in range(len(steps) - 1):
            ang_m = th + 0.5 * k_eff * ds
            curr = curr + ds * np.array([math.cos(ang_m), math.sin(ang_m)])
            th += k_eff * ds
            traveled += ds
            if p_buf.contains(Point(float(curr[0]), float(curr[1]))):
                return True, traveled
    return False, 1e9


def split_strokes_at_boundary_kinks(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    *,
    kink_margin_px: float = 12.0,
    min_deflection_deg: float = 42.0,
) -> tuple[DeplumeDocument, list[dict[str, Any]]]:
    """Detect and split strokes fused by a boundary-truncated crossing near a missing region.

    When two crossing strokes intersect right on or just outside a missing-region boundary,
    masking removes their two interior arms and turns a 4-arm X-crossing into a sharp degree-2
    corner on a single traced polyline. This detects sharp interior kinks within ``kink_margin_px``
    of any missing region where BOTH the forward incoming ray and backward outgoing ray pierce
    the missing region, splitting them back into two independent boundary-entering strokes.
    """
    polys = [(r.id, Polygon(r.polygon)) for r in regions if len(r.polygon) >= 3]
    if not polys:
        return copy.deepcopy(doc), []

    out = copy.deepcopy(doc)
    pens = out.pen_map()
    new_strokes: list[StrokeSpec] = []
    split_records: list[dict[str, Any]] = []

    step = 1.5
    win_near = 3  # ~4.5 px away from corner apex
    win_far = 18  # ~27 px away from corner apex

    for st in out.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=21)
        if len(exp.spine_pts) < 12 or float(exp.arc_s[-1]) < 45.0:
            new_strokes.append(st)
            continue

        pts_raw = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        pts, wl, wr, s_u = _resample_uniform_with_widths(
            pts_raw, exp.half_widths_l, exp.half_widths_r, exp.arc_s, step_px=step
        )
        n = len(pts)
        if n < 2 * win_near + 8:
            new_strokes.append(st)
            continue

        # Measure turn angle at every interior point near any missing polygon
        kink_candidates: list[tuple[int, float, str, float]] = []
        i_min = 0 if st.closed else max(win_near + 4, 7)
        i_max = n if st.closed else min(n - win_near - 4, n - 7)

        for i in range(i_min, i_max):
            p = Point(float(pts[i, 0]), float(pts[i, 1]))
            best_rid = None
            best_d = 1e9
            best_poly = None
            for rid, poly in polys:
                d = float(poly.distance(p))
                if d < best_d:
                    best_d = d
                    best_rid = rid
                    best_poly = poly
            if best_rid is None or best_poly is None or best_d > kink_margin_px:
                continue

            if st.closed:
                idx_in = [(i - k) % n for k in range(win_near, min(win_far, n // 3))]
                idx_out = [(i + k) % n for k in range(win_near, min(win_far, n // 3))]
            else:
                idx_in = [i - k for k in range(win_near, min(win_far, i + 1))]
                idx_out = [i + k for k in range(win_near, min(win_far, n - i))]
            if len(idx_in) < 3 or len(idx_out) < 3:
                continue

            # Robust incoming tangent (pointing TOWARD kink i) and outgoing tangent (pointing AWAY from kink i)
            p_in = pts[idx_in]  # ordered from near-kink backwards
            v_in = p_in[0] - p_in[-1]
            p_out = pts[idx_out]  # ordered from near-kink forwards
            v_out = p_out[-1] - p_out[0]
            n_in = float(np.linalg.norm(v_in))
            n_out = float(np.linalg.norm(v_out))
            if n_in < 3.0 or n_out < 3.0:
                continue
            t_in = v_in / n_in
            t_out = v_out / n_out
            dot = float(np.clip(np.dot(t_in, t_out), -1.0, 1.0))
            deflect_deg = math.degrees(math.acos(dot))
            if deflect_deg < min_deflection_deg:
                continue

            # Crucial invariant: BOTH forward incoming ray (+t_in) AND backward outgoing ray (-t_out)
            # must pierce the missing polygon! (True boundary-truncated X-crossing!)
            max_reach = min(best_d + 14.0, 24.0)
            hit_in, _ = _ray_pierces_polygon(pts[i], t_in, best_poly, max_reach, buf_px=2.0)
            hit_out, _ = _ray_pierces_polygon(pts[i], -t_out, best_poly, max_reach, buf_px=2.0)
            if hit_in and hit_out:
                kink_candidates.append((i, deflect_deg, best_rid, best_d))

        if not kink_candidates:
            new_strokes.append(st)
            continue

        # Non-maximum suppression: pick peak deflection index within each contiguous near-boundary cluster
        kink_candidates.sort(key=lambda x: x[0])
        chosen_splits: list[tuple[int, float, str, float]] = []
        cluster: list[tuple[int, float, str, float]] = [kink_candidates[0]]
        for item in kink_candidates[1:]:
            if item[0] - cluster[-1][0] <= 12:
                cluster.append(item)
            else:
                chosen_splits.append(max(cluster, key=lambda c: c[1]))
                cluster = [item]
        chosen_splits.append(max(cluster, key=lambda c: c[1]))

        split_indices = sorted({c[0] for c in chosen_splits})
        trim_k = 6  # ~9 px back from rounded corner apex to escape Hobby G2 corner rounding

        def _trim_and_project_piece(
            seg_pts: np.ndarray,
            seg_wl: np.ndarray,
            seg_wr: np.ndarray,
            cut_start: bool,
            cut_end: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            a_p = seg_pts.copy()
            a_wl = seg_wl.copy()
            a_wr = seg_wr.copy()
            if cut_start and len(a_p) > trim_k + 8:
                apex_s = a_p[0].copy()
                a_p = a_p[trim_k:]
                a_wl = a_wl[trim_k:]
                a_wr = a_wr[trim_k:]
                # Project clean surviving arm back toward the crossing apex along its uncontaminated tangent
                w_end = min(len(a_p) - 1, 10)
                v_s = a_p[0] - a_p[w_end]
                nv = float(np.linalg.norm(v_s))
                if nv > 1e-4:
                    u_s = v_s / nv
                    proj = float(np.clip(np.dot(apex_s - a_p[0], u_s), 2.0, 14.0))
                    tip_s = a_p[0] + u_s * proj
                    a_p = np.vstack([tip_s, a_p])
                    a_wl = np.concatenate([[a_wl[0]], a_wl])
                    a_wr = np.concatenate([[a_wr[0]], a_wr])
            if cut_end and len(a_p) > trim_k + 8:
                apex_e = a_p[-1].copy()
                a_p = a_p[:-trim_k]
                a_wl = a_wl[:-trim_k]
                a_wr = a_wr[:-trim_k]
                w_st = max(0, len(a_p) - 11)
                v_e = a_p[-1] - a_p[w_st]
                nv = float(np.linalg.norm(v_e))
                if nv > 1e-4:
                    u_e = v_e / nv
                    proj = float(np.clip(np.dot(apex_e - a_p[-1], u_e), 2.0, 14.0))
                    tip_e = a_p[-1] + u_e * proj
                    a_p = np.vstack([a_p, tip_e])
                    a_wl = np.concatenate([a_wl, [a_wl[-1]]])
                    a_wr = np.concatenate([a_wr, [a_wr[-1]]])
            return a_p, a_wl, a_wr

        pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]] = []
        if st.closed:
            for k_idx, s_i in enumerate(split_indices):
                s_next = split_indices[(k_idx + 1) % len(split_indices)]
                if s_next > s_i:
                    idxs = list(range(s_i, s_next + 1))
                else:
                    idxs = list(range(s_i, n)) + list(range(0, s_next + 1))
                if len(idxs) >= 6:
                    pp, pwl, pwr = _trim_and_project_piece(pts[idxs], wl[idxs], wr[idxs], True, True)
                    pieces.append((pp, pwl, pwr, True, True))
        else:
            bounds = [0] + split_indices + [n - 1]
            for b_i in range(len(bounds) - 1):
                a_i, e_i = bounds[b_i], bounds[b_i + 1]
                if e_i - a_i >= 6:
                    cs = b_i > 0
                    ce = b_i < len(bounds) - 2
                    pp, pwl, pwr = _trim_and_project_piece(
                        pts[a_i : e_i + 1], wl[a_i : e_i + 1], wr[a_i : e_i + 1], cs, ce
                    )
                    pieces.append((pp, pwl, pwr, cs, ce))

        if len(pieces) <= 1 and not st.closed:
            new_strokes.append(st)
            continue

        for p_idx, (p_pts, p_wl, p_wr, cut_start, cut_end) in enumerate(pieces):
            knots, wp = _fit_hobby_knots_to_polyline(p_pts, p_wl, p_wr, closed=False, tol_px=1.35)
            if len(knots) < 2:
                continue
            st_sub = StrokeSpec(
                id=f"{st.id}_k{p_idx}",
                group=st.group,
                pen_id="recovered_var" if "recovered_var" in pens else st.pen_id,
                knots=knots,
                closed=False,
                width_profile=wp,
                start_terminal=TerminalSpec(kind="round") if cut_start else st.start_terminal,
                end_terminal=TerminalSpec(kind="round") if cut_end else st.end_terminal,
                z_order=st.z_order,
                metadata={
                    **st.metadata,
                    "split_from_stroke": st.id,
                    "split_from_boundary_kink": True,
                },
            )
            new_strokes.append(st_sub)

        for sp_i, sp_deg, sp_rid, sp_d in chosen_splits:
            split_records.append(
                {
                    "stroke_id": st.id,
                    "region_id": sp_rid,
                    "point": [round(float(pts[sp_i, 0]), 2), round(float(pts[sp_i, 1]), 2)],
                    "deflection_deg": round(float(sp_deg), 2),
                    "dist_to_region_px": round(float(sp_d), 2),
                }
            )

    if split_records and "recovered_var" not in pens:
        out.pens.append(PenSpec(id="recovered_var", kind="variable_width"))
    out.strokes = new_strokes
    return out, split_records


def extract_boundary_stubs_with_context(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    *,
    boundary_margin_px: float = 20.0,
    min_surviving_len_px: float = 14.0,
) -> tuple[list[BoundaryStub], dict[str, StubContext]]:
    """Identify open stroke endpoints whose forward trajectories actually pierce a missing region.

    Returns ``(stubs, context_map)`` where ``context_map[stub_id]`` retains up to 120 px of
    surviving stroke geometry behind the boundary for global-trajectory continuation scoring.
    """
    pens = doc.pen_map()
    polys = [(r.id, Polygon(r.polygon)) for r in regions if len(r.polygon) >= 3]
    if not polys:
        return [], {}

    # Pre-collect all open stroke endpoints so exterior micro-breaks outside a region can be rejected
    all_open_ends: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    expanded_cache: list[tuple[StrokeSpec, np.ndarray, np.ndarray, np.ndarray]] = []
    for st in doc.strokes:
        if st.closed:
            continue
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=21)
        if len(exp.spine_pts) < 6 or float(exp.arc_s[-1]) < min_surviving_len_px:
            continue
        pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        ws = exp.half_widths_l + exp.half_widths_r
        s_arc = exp.arc_s
        expanded_cache.append((st, pts, ws, s_arc))
        # Quick endpoint outward vectors for exterior break guard
        v_s = pts[0] - pts[min(5, len(pts) - 1)]
        ns = max(float(np.linalg.norm(v_s)), 1e-8)
        all_open_ends.append((st.id, "start", pts[0], v_s / ns))
        v_e = pts[-1] - pts[max(0, len(pts) - 6)]
        ne = max(float(np.linalg.norm(v_e)), 1e-8)
        all_open_ends.append((st.id, "end", pts[-1], v_e / ne))

    raw_items: list[tuple[BoundaryStub, StubContext, float]] = []
    stub_idx = 0

    for st, pts, ws, s_arc in expanded_cache:
        tot_len = float(s_arc[-1])
        for end_name in ("start", "end"):
            if end_name == "start":
                p_ord = pts
                w_ord = ws
                s_ord = s_arc
            else:
                p_ord = pts[::-1]
                w_ord = ws[::-1]
                s_ord = s_arc[-1] - s_arc[::-1]

            ep_xy = p_ord[0]
            ep = Point(float(ep_xy[0]), float(ep_xy[1]))
            best_rid = None
            best_dist = 1e9
            best_poly = None
            for rid, poly in polys:
                d = float(poly.distance(ep))
                if d < best_dist:
                    best_dist = d
                    best_rid = rid
                    best_poly = poly

            if best_rid is None or best_poly is None or best_dist > boundary_margin_px:
                continue

            # Measure clean tangent & curvature on surviving window [3..38 px] behind boundary
            win = (s_ord >= 3.0) & (s_ord <= min(tot_len, 38.0))
            w_idx = np.where(win)[0]
            if len(w_idx) < 4:
                w_idx = np.arange(0, min(len(p_ord), 8))
            wp = p_ord[w_idx]
            ws_loc = s_ord[w_idx] - s_ord[w_idx[0]]
            ww = w_ord[w_idx]

            if len(wp) >= 5 and float(ws_loc[-1]) > 5.0:
                cx_p = np.polyfit(ws_loc, wp[:, 0], 2)
                cy_p = np.polyfit(ws_loc, wp[:, 1], 2)
                tx_away, ty_away = float(cx_p[1]), float(cy_p[1])
                ax, ay = float(2.0 * cx_p[0]), float(2.0 * cy_p[0])
                sp = max(math.hypot(tx_away, ty_away), 1e-8)
                tx, ty = -tx_away / sp, -ty_away / sp
                kappa = -(tx_away * ay - ty_away * ax) / (sp**3)
            else:
                v = wp[0] - wp[-1]
                sp = max(float(np.linalg.norm(v)), 1e-8)
                tx, ty = float(v[0] / sp), float(v[1] / sp)
                kappa = 0.0

            dir_vec = np.array([tx, ty], dtype=np.float64)
            # Strict ray-piercing test: forward tangent / osculating arc MUST actually enter best_poly!
            max_reach = min(boundary_margin_px + 6.0, max(best_dist * 1.85 + 5.0, 14.0))
            pierces, entry_dist = _ray_pierces_polygon(ep_xy, dir_vec, best_poly, max_reach, curvature=kappa, buf_px=1.5)
            if not pierces:
                continue

            # Exterior micro-break guard: if far outside boundary (>4.5 px) and another opposite-facing
            # stroke endpoint lies directly in front of this ray OUTSIDE the hole, reject as exterior break!
            if best_dist > 4.5:
                is_ext_break = False
                for o_sid, o_end, o_pt, o_dir in all_open_ends:
                    if o_sid == st.id and o_end == end_name:
                        continue
                    diff = o_pt - ep_xy
                    d_o = float(np.linalg.norm(diff))
                    if 0.5 < d_o < min(entry_dist - 1.5, best_dist * 1.15):
                        proj = float(np.dot(diff, dir_vec))
                        perp = abs(float(diff[0] * (-ty) + diff[1] * tx))
                        if proj > 0.0 and perp < 4.5 and float(np.dot(dir_vec, o_dir)) < -0.65:
                            if not best_poly.buffer(1.0).contains(Point(float(o_pt[0]), float(o_pt[1]))):
                                is_ext_break = True
                                break
                if is_ext_break:
                    continue

            # Measure un-tapered surviving width slightly back from the cut rim [5..36 px]
            w_clean_mask = (s_ord >= 5.0) & (s_ord <= min(tot_len, 36.0))
            ww_clean = w_ord[w_clean_mask] if np.sum(w_clean_mask) >= 3 else ww
            width_px = float(np.percentile(ww_clean, 60))
            w_slope = float(np.polyfit(ws_loc, ww, 1)[0]) if len(ws_loc) >= 3 and float(ws_loc[-1]) > 2.0 else 0.0

            sb = BoundaryStub(
                stub_id=f"stub_{stub_idx:03d}",
                stroke_id=st.id,
                end=end_name,  # type: ignore[arg-type]
                point=(round(float(ep_xy[0]), 2), round(float(ep_xy[1]), 2)),
                tangent_deg=round(math.degrees(math.atan2(ty, tx)), 2),
                curvature=round(float(np.clip(kappa, -0.08, 0.08)), 6),
                width_px=round(max(0.6, width_px), 3),
                width_slope=round(float(np.clip(-w_slope, -0.5, 0.5)), 4),
                region_id=best_rid,
                group=st.group,
            )

            # Retain up to 145 px of surviving tail geometry for global/joint trajectory ranking
            tail_mask = s_ord <= min(tot_len, 145.0)
            t_idx = np.where(tail_mask)[0]
            if len(t_idx) < 4:
                t_idx = np.arange(0, min(len(p_ord), 8))
            ctx = StubContext(
                stub=sb,
                tail_pts=p_ord[t_idx].copy(),
                tail_s=s_ord[t_idx].copy(),
                tail_widths=w_ord[t_idx].copy(),
                parent_length_px=tot_len,
            )
            raw_items.append((sb, ctx, best_dist))
            stub_idx += 1

    # Deduplicate overlapping micro-fragments at the exact same position AND same direction
    # (Preserves crossing strokes at a split boundary vertex whose tangents differ >= 22 deg!)
    raw_items.sort(key=lambda it: (it[2], -it[0].width_px))
    kept_stubs: list[BoundaryStub] = []
    kept_ctx: dict[str, StubContext] = {}
    for sb, ctx, _ in raw_items:
        if any(
            sb.region_id == k.region_id
            and math.hypot(sb.point[0] - k.point[0], sb.point[1] - k.point[1]) < 5.5
            and abs(math.degrees(wrap_pi(math.radians(sb.tangent_deg - k.tangent_deg)))) < 22.0
            for k in kept_stubs
        ):
            continue
        kept_stubs.append(sb)
        kept_ctx[sb.stub_id] = ctx

    # Re-index deterministically clockwise around each region for readable numbering
    final_stubs: list[BoundaryStub] = []
    final_ctx: dict[str, StubContext] = {}
    poly_map = dict(polys)
    new_i = 0
    for r in regions:
        r_list = [s for s in kept_stubs if s.region_id == r.id]
        c_pt = poly_map[r.id].centroid if r.id in poly_map else Point(0.0, 0.0)
        # Sort clockwise starting from upper-left (-180..+180 deg)
        r_list.sort(key=lambda s: math.atan2(s.point[1] - c_pt.y, s.point[0] - c_pt.x))
        for sb in r_list:
            old_id = sb.stub_id
            new_id = f"stub_{new_i:03d}"
            sb_copy = sb.model_copy(update={"stub_id": new_id})
            ctx_old = kept_ctx[old_id]
            final_stubs.append(sb_copy)
            final_ctx[new_id] = StubContext(
                stub=sb_copy,
                tail_pts=ctx_old.tail_pts,
                tail_s=ctx_old.tail_s,
                tail_widths=ctx_old.tail_widths,
                parent_length_px=ctx_old.parent_length_px,
            )
            new_i += 1
    return final_stubs, final_ctx


def extract_boundary_stubs(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    *,
    boundary_margin_px: float = 20.0,
    min_surviving_len_px: float = 14.0,
) -> list[BoundaryStub]:
    """Identify open stroke endpoints whose forward trajectories pierce a missing region."""
    stubs, _ = extract_boundary_stubs_with_context(
        doc,
        regions,
        boundary_margin_px=boundary_margin_px,
        min_surviving_len_px=min_surviving_len_px,
    )
    return stubs


def _fit_circle_or_line_rms(pts: np.ndarray) -> tuple[float, np.ndarray | None, float | None, float]:
    """Fit the best circle or straight line to 2D points ``(N, 2)``.

    Returns ``(rms_px, center_xy_or_None, radius_or_None, curvature_abs)``.
    """
    if len(pts) < 3:
        return 0.0, None, None, 0.0
    mean = pts.mean(axis=0)
    q = pts - mean
    # Line residual via PCA
    cov = np.cov(q.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    line_rms = float(math.sqrt(max(float(eigvals[0]), 0.0)))

    # Algebraic Kåsa circle fit: x^2 + y^2 = A x + B y + C
    x, y = q[:, 0], q[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = 0.5 * sol[0], 0.5 * sol[1]
        r2 = sol[2] + cx * cx + cy * cy
        if r2 > 1.0:
            rad = math.sqrt(float(r2))
            if rad < 5000.0:
                dists = np.hypot(x - cx, y - cy) - rad
                circ_rms = float(math.sqrt(float(np.mean(dists * dists))))
                if circ_rms < line_rms * 0.96:
                    return circ_rms, np.array([cx + mean[0], cy + mean[1]]), rad, 1.0 / rad
    except np.linalg.LinAlgError:
        pass
    return line_rms, None, None, 0.0


def _stub_pair_endpoint_geometry(a: BoundaryStub, b: BoundaryStub) -> dict[str, float | str]:
    """Endpoint-only geometry classification and local cost (used for mode & spline baseline)."""
    pa = np.array(a.point, dtype=np.float64)
    pb = np.array(b.point, dtype=np.float64)
    chord = pb - pa
    dist = max(float(np.linalg.norm(chord)), 1e-4)
    u_ch = chord / dist

    ta_rad = math.radians(a.tangent_deg)
    tb_rad = math.radians(b.tangent_deg)
    va = np.array([math.cos(ta_rad), math.sin(ta_rad)])
    vb = np.array([math.cos(tb_rad), math.sin(tb_rad)])

    ang_c = math.atan2(u_ch[1], u_ch[0])
    alpha_a = wrap_pi(ang_c - ta_rad)
    alpha_b = wrap_pi(math.atan2(-vb[1], -vb[0]) - ang_c)

    cross_a = float(u_ch[0] * va[1] - u_ch[1] * va[0])
    cross_b = float(u_ch[0] * vb[1] - u_ch[1] * vb[0])
    dot_ab = float(np.dot(va, vb))
    same_side_turn = (cross_a * cross_b > 0.04) and (dot_ab > -0.45)
    is_across = (not same_side_turn) and (abs(alpha_a) < math.radians(80.0)) and (abs(alpha_b) < math.radians(80.0))

    cocirc_err = abs(wrap_pi(alpha_a - alpha_b))
    bend_err = 0.5 * (abs(alpha_a) + abs(alpha_b))
    width_err = abs(math.log((a.width_px + 0.5) / (b.width_px + 0.5)))

    if is_across:
        mode = "across_bridge"
        c_tan = 2.4 * (bend_err**2) + 2.2 * (cocirc_err**2)
        c_curv = 0.6 * min((abs(a.curvature + b.curvature) * dist) ** 2, 4.0)
        c_len = 0.0022 * dist
    elif same_side_turn:
        mode = "oval_turn"
        sym_turn_err = abs(wrap_pi(alpha_a + alpha_b))
        c_tan = 1.4 * (sym_turn_err**2) + 0.55 * (
            (abs(alpha_a) - math.pi * 0.45) ** 2 + (abs(alpha_b) - math.pi * 0.45) ** 2
        )
        c_curv = 0.35 * min((abs(a.curvature - b.curvature) * dist) ** 2, 3.0)
        c_len = 0.0014 * dist
    else:
        mode = "awkward_s"
        c_tan = 3.5 * (bend_err**2) + 2.5 * (cocirc_err**2) + 1.5
        c_curv = 0.8
        c_len = 0.004 * dist

    c_w = 2.2 * (width_err**2)
    return {
        "mode": mode,
        "dist": dist,
        "cost": float(c_tan + c_curv + c_w + c_len),
        "c_tan": float(c_tan),
        "c_curv": float(c_curv),
        "c_w": float(c_w),
        "c_len": float(c_len),
    }


def _build_bridge_stroke(
    a: BoundaryStub,
    b: BoundaryStub,
    stroke_id: str,
    *,
    mode: str,
    motif: MotifStats,
    expansion_factor: float = 1.0,
    group: str = "inferred_completion",
    pen_id: str = "completion_var",
    canvas_w: float = 2000.0,
    canvas_h: float = 2000.0,
) -> StrokeSpec:
    """Construct a smooth Hobby G2 variable-width bridge between boundary stubs a and b."""
    pa = np.array(a.point, dtype=np.float64)
    pb = np.array(b.point, dtype=np.float64)
    chord = pb - pa
    dist = max(float(np.linalg.norm(chord)), 1.0)
    ta_rad = math.radians(a.tangent_deg)
    tb_rad = math.radians(b.tangent_deg)
    va = np.array([math.cos(ta_rad), math.sin(ta_rad)])
    vb = np.array([math.cos(tb_rad), math.sin(tb_rad)])

    wa = max(0.9, a.width_px)
    wb = max(0.9, b.width_px)

    if mode == "oval_turn":
        mid = 0.5 * (pa + pb)
        n_out = va + vb
        nm = float(np.linalg.norm(n_out))
        if nm < 1e-4:
            u_ch = chord / dist
            n_out = np.array([-u_ch[1], u_ch[0]])
        else:
            n_out = n_out / nm

        if isinstance(motif, SeparatedMotifPrior):
            rec_depth, _ = recommend_oval_turn_depth(a, b, motif)
            base_depth = rec_depth * expansion_factor
        else:
            base_depth = max(0.55 * dist, 0.95 * motif.median_rx) * expansion_factor
        max_allow = max(
            25.0,
            min(
                mid[0] - 18.0 if n_out[0] < -0.2 else 1e5,
                mid[1] - 18.0 if n_out[1] < -0.2 else 1e5,
                (canvas_w - 18.0 - mid[0]) if n_out[0] > 0.2 else 1e5,
                (canvas_h - 18.0 - mid[1]) if n_out[1] > 0.2 else 1e5,
            ),
        )
        depth = min(base_depth, max(0.35 * dist, max_allow * 0.92))
        apex = mid + n_out * depth
        u_ch = chord / dist
        apex_ang_deg = math.degrees(math.atan2(u_ch[1], u_ch[0]))

        knots = [
            KnotSpec(x=round(float(pa[0]), 2), y=round(float(pa[1]), 2), out_angle_deg=round(a.tangent_deg, 2)),
            KnotSpec(
                x=round(float(apex[0]), 2),
                y=round(float(apex[1]), 2),
                in_angle_deg=round(apex_ang_deg, 2),
                out_angle_deg=round(apex_ang_deg, 2),
            ),
            KnotSpec(
                x=round(float(pb[0]), 2),
                y=round(float(pb[1]), 2),
                in_angle_deg=round(math.degrees(math.atan2(-vb[1], -vb[0])), 2),
            ),
        ]
        w_apex = max(0.5 * (wa + wb), min(motif.median_peak_width * 0.82, max(wa, wb) * 1.45))
        wp = [
            WidthSample(u=0.0, wl=round(0.5 * wa, 3), wr=round(0.5 * wa, 3)),
            WidthSample(
                u=0.25,
                wl=round(0.5 * (0.65 * wa + 0.35 * w_apex), 3),
                wr=round(0.5 * (0.65 * wa + 0.35 * w_apex), 3),
            ),
            WidthSample(u=0.50, wl=round(0.5 * w_apex, 3), wr=round(0.5 * w_apex, 3)),
            WidthSample(
                u=0.75,
                wl=round(0.5 * (0.65 * wb + 0.35 * w_apex), 3),
                wr=round(0.5 * (0.65 * wb + 0.35 * w_apex), 3),
            ),
            WidthSample(u=1.0, wl=round(0.5 * wb, 3), wr=round(0.5 * wb, 3)),
        ]
    else:
        exit_ang = math.degrees(math.atan2(-vb[1], -vb[0]))
        if expansion_factor > 1.05 and dist > 20.0:
            mid = 0.5 * (pa + pb)
            u_ch = chord / dist
            n_perp = np.array([-u_ch[1], u_ch[0]])
            k_avg = 0.5 * (a.curvature - b.curvature)
            sag = float(np.clip(-0.125 * k_avg * (dist**2), -0.35 * dist, 0.35 * dist)) * expansion_factor
            p_mid = mid + n_perp * sag
            knots = [
                KnotSpec(x=round(float(pa[0]), 2), y=round(float(pa[1]), 2), out_angle_deg=round(a.tangent_deg, 2)),
                KnotSpec(x=round(float(p_mid[0]), 2), y=round(float(p_mid[1]), 2)),
                KnotSpec(x=round(float(pb[0]), 2), y=round(float(pb[1]), 2), in_angle_deg=round(exit_ang, 2)),
            ]
        else:
            knots = [
                KnotSpec(x=round(float(pa[0]), 2), y=round(float(pa[1]), 2), out_angle_deg=round(a.tangent_deg, 2)),
                KnotSpec(x=round(float(pb[0]), 2), y=round(float(pb[1]), 2), in_angle_deg=round(exit_ang, 2)),
            ]
        # Interpolate midpoint width using surviving width slopes (clamped safely)
        w_mid_est = 0.5 * (
            np.clip(wa + a.width_slope * dist * 0.35, 0.5 * min(wa, wb), 1.6 * max(wa, wb))
            + np.clip(wb + b.width_slope * dist * 0.35, 0.5 * min(wa, wb), 1.6 * max(wa, wb))
        )
        wp = [
            WidthSample(u=0.0, wl=round(0.5 * wa, 3), wr=round(0.5 * wa, 3)),
            WidthSample(u=0.5, wl=round(0.5 * float(w_mid_est), 3), wr=round(0.5 * float(w_mid_est), 3)),
            WidthSample(u=1.0, wl=round(0.5 * wb, 3), wr=round(0.5 * wb, 3)),
        ]

    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=wp,
        start_terminal=TerminalSpec(kind="round"),
        end_terminal=TerminalSpec(kind="round"),
        z_order=10,
        metadata={"completion_pair": [a.stub_id, b.stub_id], "bridge_mode": mode},
    )


def _score_pair_global_trajectory(
    a: BoundaryStub,
    b: BoundaryStub,
    ctx_a: StubContext | None,
    ctx_b: StubContext | None,
    region: MissingRegionSpec,
    poly: Polygon,
    motif: MotifStats,
    canvas_w: float,
    canvas_h: float,
) -> dict[str, Any]:
    """Score candidate pairing ``(a, b)`` using global reconstructed trajectory continuity.

    Evaluates:
    1. Scale-invariant Elastica bending energy + inflection penalty of the actual Hobby G2 bridge.
    2. Global surviving-tail arc/circle fit residual across both incoming stroke trajectories.
    3. Curvature continuity & turning-sense consistency against surviving tails.
    4. Width & width-slope trajectory continuity.
    5. Negative-evidence containment penalty (penalizing bridges that detour across empty intact paper).
    6. Scale regularity relative to region diameter and surviving motif scale.
    """
    ep = _stub_pair_endpoint_geometry(a, b)
    mode = str(ep["mode"])
    dist = float(ep["dist"])

    # For interior holes, same-side U-turns only make sense if they stay inside the hole;
    # otherwise evaluate direct smooth bridge.
    eff_mode = mode
    if region.kind == "hole" and mode == "oval_turn":
        # Check if a direct bridge has lower outside excursion than an expanded oval turn
        eff_mode = "across_bridge"

    st_bridge = _build_bridge_stroke(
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
        return {**ep, "bridge_pts": np.array([a.point, b.point], dtype=np.float64), "c_global_arc": 4.0, "c_bend_energy": 4.0, "c_outside": 0.0}

    zs, tans, s_arc = sample_spine_uniform(segs, n_samples=33)
    b_pts = np.column_stack([zs.real, zs.imag])
    L_b = max(float(s_arc[-1]), 1.0)

    # 1. Scale-invariant Elastica bending energy: L * integral(kappa^2 ds) + inflection penalty
    ds = np.maximum(np.diff(s_arc), 1e-4)
    angles = np.unwrap(np.arctan2(tans.imag, tans.real))
    d_ang = np.diff(angles)
    kappas = d_ang / ds
    elastica = float(L_b * np.sum((kappas**2) * ds))
    # Penalize strong S-curve sign flips (inflection) inside the bridge
    k_pos = float(np.max(kappas)) if len(kappas) else 0.0
    k_neg = float(np.min(kappas)) if len(kappas) else 0.0
    has_inflect = (k_pos > 0.004) and (k_neg < -0.004)
    inflect_pen = 1.8 * min(abs(k_pos * L_b), abs(k_neg * L_b)) if has_inflect else 0.0
    c_bend_energy = min(0.55 * elastica + inflect_pen, 14.0)

    # 2. Global surviving-tail trajectory compatibility (shared circle/line fit over ~65 px each side!)
    c_global_arc = 0.0
    if ctx_a is not None and ctx_b is not None:
        ta_m = ctx_a.tail_s <= 65.0
        tb_m = ctx_b.tail_s <= 65.0
        pa_tail = ctx_a.tail_pts[ta_m] if np.sum(ta_m) >= 3 else ctx_a.tail_pts[:4]
        pb_tail = ctx_b.tail_pts[tb_m] if np.sum(tb_m) >= 3 else ctx_b.tail_pts[:4]
        # Subsample to equal weight per tail
        sa_pts = pa_tail[np.linspace(0, len(pa_tail) - 1, min(12, len(pa_tail))).astype(int)]
        sb_pts = pb_tail[np.linspace(0, len(pb_tail) - 1, min(12, len(pb_tail))).astype(int)]
        comb = np.vstack([sa_pts[::-1], sb_pts])
        rms_px, _, _, k_fit = _fit_circle_or_line_rms(comb)
        span_ref = max(dist, 30.0)
        norm_rms = rms_px / span_ref
        c_global_arc = min(18.0 * (norm_rms**2), 6.0)
        # Also reward matching curvature scale between bridge and global fitted arc
        k_bridge_med = float(np.median(np.abs(kappas))) if len(kappas) else 0.0
        c_global_arc += min(0.35 * ((abs(k_bridge_med - k_fit) * span_ref) ** 2), 2.0)

    # 3. Curvature continuity at both boundaries against surviving curvature histories
    k_start = float(np.median(kappas[:4])) if len(kappas) >= 4 else 0.0
    k_end = float(np.median(kappas[-4:])) if len(kappas) >= 4 else 0.0
    # Note: stub.curvature is signed curvature traversing INTO the region from that stub.
    # For stub b, traversing a -> b reverses b's inward direction so expected end curvature is -b.curvature.
    dk_a = abs(k_start - a.curvature) * max(dist, 20.0)
    dk_b = abs(k_end - (-b.curvature)) * max(dist, 20.0)
    c_curv = min(0.45 * (dk_a**2 + dk_b**2), 4.0)

    # 4. Width & width-slope trajectory continuity
    wa, wb = max(0.6, a.width_px), max(0.6, b.width_px)
    log_w = abs(math.log((wa + 0.5) / (wb + 0.5)))
    w_pred_mid_a = wa + a.width_slope * min(dist * 0.5, 45.0)
    w_pred_mid_b = wb + b.width_slope * min(dist * 0.5, 45.0)
    w_slope_err = abs(w_pred_mid_a - w_pred_mid_b) / max(wa + wb + 1.0, 2.0)
    c_w = 2.0 * (log_w**2) + 0.8 * min(w_slope_err**2, 2.5)

    # 5. Negative-evidence interior containment (for interior holes / bounded synthetic masks)
    c_outside = 0.0
    if region.kind in ("hole", "synthetic_mask") and len(b_pts) > 4:
        p_allow = poly.buffer(7.0)
        inner = b_pts[2:-2]
        n_out = sum(1 for x, y in inner if not p_allow.contains(Point(float(x), float(y))))
        frac_out = n_out / max(len(inner), 1)
        c_outside = 7.5 * (frac_out**2) + (2.5 if frac_out > 0.45 else 0.0)

    # 6. Scale & detour regularity
    detour = L_b / max(dist, 1.0)
    c_detour = 1.6 * max(0.0, detour - 1.35) ** 2 if eff_mode != "oval_turn" else 0.4 * max(0.0, detour - 2.4) ** 2
    # Prevent absurdly tiny hairpin connections between two crossing stubs sitting on top of each other (< 12 px)
    c_self_pinch = 4.5 if (dist < 14.0 and abs(wrap_pi(math.radians(a.tangent_deg - b.tangent_deg))) > math.radians(25.0)) else 0.0
    c_len = 0.0018 * L_b + c_detour + c_self_pinch

    # Blend endpoint tangent fidelity lightly (global Elastica already enforces smooth tangents)
    c_tan = 0.35 * float(ep["c_tan"]) + c_bend_energy
    total = c_tan + c_global_arc + c_curv + c_w + c_outside + c_len
    return {
        "mode": eff_mode,
        "dist": dist,
        "bridge_len": L_b,
        "bridge_pts": b_pts,
        "cost": float(total),
        "endpoint_cost": float(ep["cost"]),
        "c_tan": float(c_tan),
        "c_bend_energy": float(c_bend_energy),
        "c_global_arc": float(c_global_arc),
        "c_curv": float(c_curv),
        "c_w": float(c_w),
        "c_outside": float(c_outside),
        "c_len": float(c_len),
    }


def _matching_crossing_penalty(
    pairs: list[tuple[int, int]],
    pinfo: dict[tuple[int, int], dict[str, Any]],
) -> float:
    """Penalize near-tangent grazing overlaps between bridges in the same matching; allow clean crossings."""
    if len(pairs) < 2:
        return 0.0
    pen = 0.0
    lines: list[tuple[LineString, np.ndarray]] = []
    for k in pairs:
        pts = pinfo[k].get("bridge_pts")
        if pts is not None and len(pts) >= 2:
            lines.append((LineString([(float(x), float(y)) for x, y in pts]), pts))
    for i in range(len(lines)):
        ls_a, pts_a = lines[i]
        for j in range(i + 1, len(lines)):
            ls_b, pts_b = lines[j]
            if not ls_a.intersects(ls_b):
                continue
            inter = ls_a.intersection(ls_b)
            # Extract representative intersection point
            if inter.geom_type == "Point":
                ix, iy = inter.x, inter.y
            elif inter.geom_type == "MultiPoint" and len(inter.geoms) > 0:
                # Multiple intersections between two bridges inside a small hole is suspicious
                pen += 1.2 * (len(inter.geoms) - 1)
                ix, iy = inter.geoms[0].x, inter.geoms[0].y
            else:
                pen += 1.5
                continue
            # Estimate local crossing angle at (ix, iy)
            ia = int(np.argmin(np.hypot(pts_a[:, 0] - ix, pts_a[:, 1] - iy)))
            ib = int(np.argmin(np.hypot(pts_b[:, 0] - ix, pts_b[:, 1] - iy)))
            va = pts_a[min(len(pts_a) - 1, ia + 1)] - pts_a[max(0, ia - 1)]
            vb = pts_b[min(len(pts_b) - 1, ib + 1)] - pts_b[max(0, ib - 1)]
            na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            if na > 1e-5 and nb > 1e-5:
                ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(va, vb)) / (na * nb)))))
                if ang < 14.0:
                    pen += 1.8 * ((14.0 - ang) / 14.0) ** 2
    return float(pen)


def _solve_top_stub_matchings(
    stubs: list[BoundaryStub],
    *,
    pinfo: dict[tuple[int, int], dict[str, Any]] | None = None,
    unpaired_penalty: float = 3.2,
    max_results: int = 6,
    use_crossing_check: bool = True,
    use_joint_interaction: bool = False,
) -> list[tuple[float, list[tuple[int, int]], list[int], dict[tuple[int, int], dict[str, Any]]]]:
    """Find top-K distinct stub-pairing topologies per missing region."""
    n = len(stubs)
    if n == 0:
        return [(0.0, [], [], {})]
    if pinfo is None:
        pinfo = {}
        for i in range(n):
            for j in range(i + 1, n):
                pinfo[(i, j)] = _stub_pair_endpoint_geometry(stubs[i], stubs[j])

    candidates: list[tuple[float, list[tuple[int, int]], list[int]]] = []
    if n <= 10:
        def bt(rem: list[int], pairs: list[tuple[int, int]], unp: list[int], acc: float) -> None:
            if not rem:
                candidates.append((acc, list(pairs), list(unp)))
                return
            first = rem[0]
            rest = rem[1:]
            for idx, partner in enumerate(rest):
                key = (min(first, partner), max(first, partner))
                c = float(pinfo[key]["cost"])
                if c < 2.25 * unpaired_penalty:
                    pairs.append(key)
                    bt(rest[:idx] + rest[idx + 1 :], pairs, unp, acc + c)
                    pairs.pop()
            unp.append(first)
            bt(rest, pairs, unp, acc + unpaired_penalty)
            unp.pop()

        bt(list(range(n)), [], [], 0.0)
    else:
        # Greedy matching + rich 1-swap, pair-drop, and unpaired-swap perturbations
        used: set[int] = set()
        gp: list[tuple[int, int]] = []
        g_cost = 0.0
        for key, info in sorted(pinfo.items(), key=lambda kv: kv[1]["cost"]):
            i, j = key
            if i not in used and j not in used and float(info["cost"]) < 2.0 * unpaired_penalty:
                gp.append(key)
                used.add(i)
                used.add(j)
                g_cost += float(info["cost"])
        unp = [i for i in range(n) if i not in used]
        g_cost += len(unp) * unpaired_penalty
        candidates.append((g_cost, gp, unp))
        for a_idx in range(min(len(gp), 6)):
            # Drop one pair
            base1 = [p for k, p in enumerate(gp) if k != a_idx]
            unp1 = sorted(unp + [gp[a_idx][0], gp[a_idx][1]])
            c1 = sum(float(pinfo[p]["cost"]) for p in base1) + len(unp1) * unpaired_penalty
            candidates.append((c1, base1, unp1))
            # Swap with another pair
            for b_idx in range(a_idx + 1, min(len(gp), 7)):
                i1, j1 = gp[a_idx]
                i2, j2 = gp[b_idx]
                base = [p for k, p in enumerate(gp) if k not in (a_idx, b_idx)]
                for new_p in (
                    [(min(i1, i2), max(i1, i2)), (min(j1, j2), max(j1, j2))],
                    [(min(i1, j2), max(i1, j2)), (min(j1, i2), max(j1, i2))],
                ):
                    c_alt = sum(float(pinfo[p]["cost"]) for p in base + new_p) + len(unp) * unpaired_penalty
                    candidates.append((c_alt, base + new_p, unp))
            # Re-pair one member of gp[a_idx] with an unpaired stub
            for u in unp[:4]:
                i1, j1 = gp[a_idx]
                base = [p for k, p in enumerate(gp) if k != a_idx]
                for keep_e, drop_e in ((i1, j1), (j1, i1)):
                    np_key = (min(keep_e, u), max(keep_e, u))
                    new_u = sorted([x for x in unp if x != u] + [drop_e])
                    c_u = sum(float(pinfo[p]["cost"]) for p in base + [np_key]) + len(new_u) * unpaired_penalty
                    candidates.append((c_u, base + [np_key], new_u))

    candidates.sort(key=lambda x: x[0])
    # Refine top 40 candidates with joint crossing / anti-crossing / concentric interaction check
    dedup_raw: list[tuple[float, list[tuple[int, int]], list[int]]] = []
    seen_sig: set[tuple] = set()
    limit_refine = 44 if use_joint_interaction else 28
    for c, ps, unp in candidates:
        sig = tuple(sorted(ps))
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        if use_joint_interaction:
            c_joint = c + score_joint_partition_interaction(ps, pinfo)
        elif use_crossing_check:
            c_joint = c + _matching_crossing_penalty(ps, pinfo)
        else:
            c_joint = c
        dedup_raw.append((c_joint, ps, unp))
        if len(dedup_raw) >= limit_refine:
            break

    dedup_raw.sort(key=lambda x: x[0])
    return [(c, ps, unp, pinfo) for c, ps, unp in dedup_raw[:max_results]]


def _compute_region_ambiguity(
    region_id: str,
    stubs: list[BoundaryStub],
    matchings: list[tuple[float, list[tuple[int, int]], list[int], dict[tuple[int, int], dict[str, Any]]]],
    temp: float = 1.4,
) -> dict[str, Any]:
    """Compute per-region matching posteriors, Shannon entropy, and ambiguous stub assignments."""
    if not matchings or not stubs:
        return {
            "region_id": region_id,
            "stub_count": len(stubs),
            "matching_count": len(matchings),
            "entropy": 0.0,
            "top_matchings": [],
            "ambiguous_stubs": [],
        }

    min_c = matchings[0][0]
    ws = [math.exp(-(m[0] - min_c) / max(temp, 0.2)) for m in matchings]
    z = sum(ws)
    probs = [w / max(z, 1e-12) for w in ws]
    ent = (
        -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(len(probs))
        if len(probs) > 1
        else 0.0
    )

    # Marginal assignment probabilities per stub
    marg: dict[str, dict[str, float]] = {s.stub_id: {} for s in stubs}
    top_m_records = []
    for rank, ((cost, pairs, unp, _), prob) in enumerate(zip(matchings, probs)):
        pair_ids = [(stubs[i].stub_id, stubs[j].stub_id) for i, j in pairs]
        unp_ids = [stubs[i].stub_id for i in unp]
        top_m_records.append(
            {
                "rank": rank,
                "cost": round(float(cost), 4),
                "probability": round(float(prob), 4),
                "pairings": pair_ids,
                "unpaired": unp_ids,
            }
        )
        for sa, sb in pair_ids:
            marg[sa][sb] = marg[sa].get(sb, 0.0) + prob
            marg[sb][sa] = marg[sb].get(sa, 0.0) + prob
        for su in unp_ids:
            marg[su]["UNPAIRED"] = marg[su].get("UNPAIRED", 0.0) + prob

    ambiguous_stubs = []
    for s in stubs:
        dist_map = sorted(marg[s.stub_id].items(), key=lambda kv: kv[1], reverse=True)
        top_p = dist_map[0][1] if dist_map else 0.0
        runner_p = dist_map[1][1] if len(dist_map) > 1 else 0.0
        if top_p < 0.85 or runner_p >= 0.10:
            ambiguous_stubs.append(
                {
                    "region_id": region_id,
                    "stub_id": s.stub_id,
                    "stroke_id": s.stroke_id,
                    "point": list(s.point),
                    "top_assignment": dist_map[0][0] if dist_map else "UNPAIRED",
                    "top_probability": round(float(top_p), 4),
                    "candidates": [{"partner": k, "probability": round(float(v), 4)} for k, v in dist_map[:4]],
                }
            )

    return {
        "region_id": region_id,
        "stub_count": len(stubs),
        "matching_count": len(matchings),
        "entropy": round(float(ent), 4),
        "top_matchings": top_m_records,
        "ambiguous_stubs": ambiguous_stubs,
    }


def _build_unpaired_continuation(
    stub: BoundaryStub,
    stroke_id: str,
    *,
    style: str,
    motif: MotifStats,
    canvas_w: float,
    canvas_h: float,
    group: str = "inferred_completion",
    pen_id: str = "completion_var",
) -> StrokeSpec:
    """Extrapolate an unpaired boundary stub along its osculating arc (taper or returning scroll)."""
    p0 = np.array(stub.point, dtype=np.float64)
    th0 = math.radians(stub.tangent_deg)
    k0 = float(np.clip(stub.curvature, -0.025, 0.025))
    w0 = max(0.9, stub.width_px)

    if style == "scroll_curl":
        turn_sign = 1.0 if k0 >= 0 else -1.0
        k_eff = turn_sign * max(abs(k0), 1.0 / max(motif.median_rx * 1.15, 22.0))
        arc_len = min(math.pi * 1.15 / max(abs(k_eff), 1e-4), 160.0)
        n_k = 5
    else:
        k_eff = k0
        arc_len = min(max(24.0, 0.45 * motif.median_rx), 75.0)
        n_k = 3

    ds = arc_len / (n_k - 1)
    pts = [p0.copy()]
    ang = th0
    curr = p0.copy()
    for _ in range(1, n_k):
        ang_mid = ang + 0.5 * k_eff * ds
        nxt = curr + ds * np.array([math.cos(ang_mid), math.sin(ang_mid)])
        if nxt[0] < 14.0 or nxt[0] > canvas_w - 14.0 or nxt[1] < 14.0 or nxt[1] > canvas_h - 14.0:
            break
        pts.append(nxt)
        curr = nxt
        ang += k_eff * ds

    if len(pts) < 2:
        pts.append(p0 + 12.0 * np.array([math.cos(th0), math.sin(th0)]))

    knots = [KnotSpec(x=round(float(p[0]), 2), y=round(float(p[1]), 2)) for p in pts]
    knots[0].out_angle_deg = round(stub.tangent_deg, 2)
    wp = [
        WidthSample(u=0.0, wl=round(0.5 * w0, 3), wr=round(0.5 * w0, 3)),
        WidthSample(u=0.5, wl=round(0.5 * max(0.8, w0 * 0.65), 3), wr=round(0.5 * max(0.8, w0 * 0.65), 3)),
        WidthSample(u=1.0, wl=0.35, wr=0.35),
    ]
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=wp,
        start_terminal=TerminalSpec(kind="round"),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.25),
        z_order=10,
        metadata={"completion_unpaired": stub.stub_id, "style": style},
    )


def _build_macro_sweep_unpaired(
    stub: BoundaryStub,
    stroke_id: str,
    *,
    sep_motif: SeparatedMotifPrior,
    canvas_w: float,
    canvas_h: float,
    group: str = "inferred_completion",
    pen_id: str = "completion_var",
) -> StrokeSpec:
    """Extrapolate an unpaired open-corner stub along a sheet-scale macro-oval / long sweeping arc."""
    p0 = np.array(stub.point, dtype=np.float64)
    th0 = math.radians(stub.tangent_deg)
    w0 = max(0.9, stub.width_px)

    # Blend local stub curvature with sheet-scale macro-arc radius (preserving turning sense)
    r_macro = max(sep_motif.macro_arcs.median_radius_px, sep_motif.macro_arcs.sheet_scale_rx, 80.0)
    k_macro = 1.0 / r_macro
    turn_sign = 1.0 if stub.curvature >= 0 else -1.0
    k_eff = turn_sign * float(np.clip(0.55 * abs(stub.curvature) + 0.45 * k_macro, 0.0025, 0.016))
    # Sweep ~75-115 deg along the macro-oval arc (bounded inside margins)
    arc_len = float(np.clip(1.35 / max(abs(k_eff), 1e-4), 85.0, min(260.0, 0.35 * max(canvas_w, canvas_h))))
    n_k = 6
    ds = arc_len / (n_k - 1)
    pts = [p0.copy()]
    ang = th0
    curr = p0.copy()
    for _ in range(1, n_k):
        ang_mid = ang + 0.5 * k_eff * ds
        nxt = curr + ds * np.array([math.cos(ang_mid), math.sin(ang_mid)])
        if nxt[0] < 18.0 or nxt[0] > canvas_w - 18.0 or nxt[1] < 18.0 or nxt[1] > canvas_h - 18.0:
            break
        pts.append(nxt)
        curr = nxt
        ang += k_eff * ds
    if len(pts) < 2:
        pts.append(p0 + 18.0 * np.array([math.cos(th0), math.sin(th0)]))

    knots = [KnotSpec(x=round(float(p[0]), 2), y=round(float(p[1]), 2)) for p in pts]
    knots[0].out_angle_deg = round(stub.tangent_deg, 2)
    wp = [
        WidthSample(u=0.0, wl=round(0.5 * w0, 3), wr=round(0.5 * w0, 3)),
        WidthSample(u=0.35, wl=round(0.5 * max(0.85, w0 * 0.88), 3), wr=round(0.5 * max(0.85, w0 * 0.88), 3)),
        WidthSample(u=0.72, wl=round(0.5 * max(0.65, w0 * 0.50), 3), wr=round(0.5 * max(0.65, w0 * 0.50), 3)),
        WidthSample(u=1.0, wl=0.32, wr=0.32),
    ]
    return StrokeSpec(
        id=stroke_id,
        group=group,
        pen_id=pen_id,
        knots=knots,
        closed=False,
        width_profile=wp,
        start_terminal=TerminalSpec(kind="round"),
        end_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
        z_order=10,
        metadata={"completion_unpaired": stub.stub_id, "style": "macro_oval_sweep", "evidence": "inferred"},
    )


def _infer_truncated_rule_extensions(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    motif: MotifStats,
    pen_id: str,
) -> list[tuple[str, ProceduralRule, int]]:
    """Detect LoopTrainRule or ContinuousCoilRule truncated by a missing region and extrapolate into it."""
    polys = [(r.id, Polygon(r.polygon)) for r in regions if len(r.polygon) >= 3]
    if not polys:
        return []

    extensions: list[tuple[str, ProceduralRule, int]] = []
    for rule in doc.rules:
        if not isinstance(rule, (LoopTrainRule, ContinuousCoilRule)):
            continue
        if len(rule.carrier_knots) < 2:
            continue
        segs = solve_hobby_spline(rule.carrier_knots, closed=False)
        if not segs:
            continue
        pts, tans, s_arc = sample_spine_uniform(segs, n_samples=64)
        tot = float(s_arc[-1])
        n_orig = rule.loop_count if isinstance(rule, LoopTrainRule) else max(2, int(round(rule.turns)))
        emp_spacing = max(12.0, tot / max(n_orig - 1, 1))

        for at_end in (True, False):
            p_tip = np.array([pts[-1].real, pts[-1].imag]) if at_end else np.array([pts[0].real, pts[0].imag])
            t_tip = np.array([tans[-1].real, tans[-1].imag]) if at_end else np.array([-tans[0].real, -tans[0].imag])
            for rid, poly in polys:
                d = float(poly.distance(Point(float(p_tip[0]), float(p_tip[1]))))
                if d > max(emp_spacing * 1.4, 48.0):
                    continue
                ray_len = 0.0
                inside_pts = []
                for step_d in np.linspace(4.0, 260.0, 65):
                    q = p_tip + t_tip * float(step_d)
                    if poly.contains(Point(float(q[0]), float(q[1]))):
                        inside_pts.append(q)
                        ray_len = float(step_d)
                if len(inside_pts) < 2 or ray_len < 0.6 * emp_spacing:
                    continue
                p_start_ext = inside_pts[0]
                p_end_ext = inside_pts[-1]
                ext_len = float(np.linalg.norm(p_end_ext - p_start_ext))
                n_pred = max(1, int(round(ext_len / emp_spacing)) + 1)
                mid_ext = 0.5 * (p_start_ext + p_end_ext)
                ext_knots = [
                    KnotSpec(x=round(float(p_start_ext[0]), 2), y=round(float(p_start_ext[1]), 2)),
                    KnotSpec(x=round(float(mid_ext[0]), 2), y=round(float(mid_ext[1]), 2)),
                    KnotSpec(x=round(float(p_end_ext[0]), 2), y=round(float(p_end_ext[1]), 2)),
                ]
                rx_base = rule.rx_end if at_end else rule.rx_start
                ry_base = rule.ry_end if at_end else rule.ry_start
                tilt_base = (rule.tilt_end_deg if rule.tilt_end_deg is not None else rule.tilt_deg) if at_end else rule.tilt_deg
                if isinstance(rule, LoopTrainRule):
                    ext_rule: ProceduralRule = LoopTrainRule(
                        id=f"ext_{rule.id}_{rid}",
                        group="inferred_completion",
                        pen_id=rule.pen_id,
                        carrier_knots=ext_knots,
                        loop_count=n_pred,
                        spacing=1.0,
                        start_u=0.05,
                        end_u=0.95,
                        rx_start=round(rx_base, 2),
                        rx_end=round(max(4.0, rx_base * 0.82), 2),
                        ry_start=round(ry_base, 2),
                        ry_end=round(max(3.0, ry_base * 0.82), 2),
                        tilt_deg=round(tilt_base, 2),
                        follow_tangent=rule.follow_tangent,
                        continuous_coil=rule.continuous_coil,
                        pressure=rule.pressure,
                        pressure_phase_deg=rule.pressure_phase_deg,
                        z_order=10,
                    )
                else:
                    ext_rule = ContinuousCoilRule(
                        id=f"ext_{rule.id}_{rid}",
                        group="inferred_completion",
                        pen_id=rule.pen_id,
                        carrier_knots=ext_knots,
                        turns=float(max(1.5, n_pred)),
                        phase_start_deg=rule.phase_start_deg,
                        direction=rule.direction,
                        spacing=1.0,
                        start_u=0.02,
                        end_u=0.96,
                        rx_start=round(max(rx_base, 12.0), 2),
                        rx_end=round(max(10.0, rx_base * 0.90), 2),
                        ry_start=round(max(ry_base, 8.0), 2),
                        ry_end=round(max(7.0, ry_base * 0.90), 2),
                        tilt_deg=round(tilt_base, 2),
                        follow_tangent=rule.follow_tangent,
                        pressure=rule.pressure,
                        pressure_phase_deg=rule.pressure_phase_deg,
                        z_order=10,
                    )
                extensions.append((rid, ext_rule, n_pred))
    return extensions


def complete_missing_regions(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    *,
    boundary_margin_px: float = 20.0,
    unpaired_penalty: float = 3.6,
    split_boundary_kinks: bool = True,
    max_alt_pairings: int = 3,
    use_separated_motif_prior: bool = True,
    oracle_stubs: Sequence[BoundaryStub] | None = None,
    ranker: Literal["v1", "joint"] = "v1",
) -> DeplumeDocument:
    """Infer a ranked ensemble of plausible completions into ``regions`` (preserving uncertainty).

    Key capabilities:
    - Splits strokes fused by boundary-truncated crossings (sharp boundary kinks whose both rays
      pierce the missing region).
    - Extracts ray-piercing boundary stubs with surviving global trajectory context (or accepts
      ``oracle_stubs`` for clean upstream-vs-downstream ablation).
    - Separates same-stroke turn priors from planar pockets and sheet-scale macro-arcs
      (``use_separated_motif_prior=True``).
    - Supports both baseline global-trajectory ranking (``ranker="v1"``) and the independent
      joint whole-trajectory objective (``ranker="joint"``: MVC curvature variation, long-tail
      osculating extrapolation, unsupervised nib-angle width law, macro-oval alignment, and joint
      crossing / anti-crossing partition constraints).
    - Enumerates top-K competing stub pairings for EVERY region (including interior holes!)
      and explicitly records ambiguous stub assignments.
    """
    if split_boundary_kinks and oracle_stubs is None:
        out, kink_splits = split_strokes_at_boundary_kinks(doc, regions)
    else:
        out, kink_splits = copy.deepcopy(doc), []

    out.missing_regions = list(regions)
    sep_motif = estimate_separated_motif_prior(out) if use_separated_motif_prior else None
    motif: MotifStats | SeparatedMotifPrior = sep_motif if sep_motif is not None else estimate_surviving_motif_stats(out)
    nib_model: NibWidthModel | None = estimate_nib_width_model(out) if ranker == "joint" else None

    if oracle_stubs is not None:
        stubs = [s.model_copy(deep=True) for s in oracle_stubs]
        # Attach surviving exterior stroke tail context via 1-to-1 Hungarian matching (never sharing one tail!)
        _, auto_ctx = extract_boundary_stubs_with_context(out, regions, boundary_margin_px=boundary_margin_px)
        ctx_list = list(auto_ctx.values())
        ctx_map: dict[str, StubContext] = {}
        if stubs and ctx_list:
            c_mat = np.full((len(stubs), len(ctx_list)), 1e4, dtype=np.float64)
            for i_s, sb in enumerate(stubs):
                for j_c, c in enumerate(ctx_list):
                    d = math.hypot(sb.point[0] - c.stub.point[0], sb.point[1] - c.stub.point[1])
                    ang = abs(math.degrees(wrap_pi(math.radians(sb.tangent_deg - c.stub.tangent_deg))))
                    if d < 18.0 and ang < 65.0:
                        c_mat[i_s, j_c] = d + 0.18 * ang
            ri_m, ci_m = linear_sum_assignment(c_mat)
            for i_s, j_c in zip(ri_m, ci_m):
                if c_mat[i_s, j_c] >= 500.0:
                    continue
                sb = stubs[i_s]
                best_c = ctx_list[j_c]
                # If oracle stub carries placeholder defaults (w=3.0, k=0.0), enrich strictly from matched EXTERIOR ink
                if sb.group == "oracle" and abs(sb.width_px - 3.0) < 1e-3 and abs(sb.curvature) < 1e-6:
                    sb = sb.model_copy(
                        update={
                            "width_px": best_c.stub.width_px,
                            "width_slope": best_c.stub.width_slope,
                            "curvature": best_c.stub.curvature,
                        }
                    )
                    stubs[i_s] = sb
                ctx_map[sb.stub_id] = StubContext(
                    stub=sb,
                    tail_pts=best_c.tail_pts,
                    tail_s=best_c.tail_s,
                    tail_widths=best_c.tail_widths,
                    parent_length_px=best_c.parent_length_px,
                )
    else:
        stubs, ctx_map = extract_boundary_stubs_with_context(out, regions, boundary_margin_px=boundary_margin_px)
    out.boundary_stubs = stubs

    pens = out.pen_map()
    if "completion_var" not in pens:
        out.pens.append(PenSpec(id="completion_var", kind="variable_width"))
    if "completion_flex" not in pens:
        out.pens.append(
            PenSpec(
                id="completion_flex",
                kind="pointed_flex",
                hairline_width=round(motif.median_hairline_width, 2),
                max_width=round(max(motif.median_peak_width, motif.median_hairline_width + 3.0), 2),
                nib_angle_deg=-48.0,
                directional_strength=0.40,
            )
        )

    cw, ch = out.canvas.width, out.canvas.height
    stubs_by_reg: dict[str, list[BoundaryStub]] = {r.id: [] for r in regions}
    for sb in stubs:
        stubs_by_reg.setdefault(sb.region_id, []).append(sb)

    # Solve BOTH global-trajectory top-K matchings AND endpoint-only baseline matchings per region
    top_matchings_by_reg: dict[str, list] = {}
    endpoint_matchings_by_reg: dict[str, list] = {}
    per_region_ambiguity: dict[str, dict[str, Any]] = {}
    all_ambiguous_stubs: list[dict[str, Any]] = []

    for r in regions:
        r_stubs = stubs_by_reg.get(r.id, [])
        poly = Polygon(r.polygon) if len(r.polygon) >= 3 else Polygon()
        pinfo_global: dict[tuple[int, int], dict[str, Any]] = {}
        pinfo_ep: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(len(r_stubs)):
            for j in range(i + 1, len(r_stubs)):
                if ranker == "joint" and nib_model is not None:
                    pinfo_global[(i, j)] = score_pair_joint_trajectory(
                        r_stubs[i],
                        r_stubs[j],
                        ctx_map.get(r_stubs[i].stub_id),
                        ctx_map.get(r_stubs[j].stub_id),
                        r,
                        poly,
                        motif,
                        nib_model,
                        cw,
                        ch,
                        endpoint_geom_fn=_stub_pair_endpoint_geometry,
                        build_bridge_fn=_build_bridge_stroke,
                    )
                else:
                    pinfo_global[(i, j)] = _score_pair_global_trajectory(
                        r_stubs[i],
                        r_stubs[j],
                        ctx_map.get(r_stubs[i].stub_id),
                        ctx_map.get(r_stubs[j].stub_id),
                        r,
                        poly,
                        motif,  # type: ignore[arg-type]
                        cw,
                        ch,
                    )
                pinfo_ep[(i, j)] = _stub_pair_endpoint_geometry(r_stubs[i], r_stubs[j])

        if ranker == "joint":
            eff_unp = unpaired_penalty * (1.05 if r.kind == "hole" else 0.92)
        else:
            eff_unp = unpaired_penalty * (1.25 if r.kind == "hole" else 1.0)
        m_glob = _solve_top_stub_matchings(
            r_stubs,
            pinfo=pinfo_global,
            unpaired_penalty=eff_unp,
            max_results=max(6, max_alt_pairings + 2),
            use_crossing_check=True,
            use_joint_interaction=(ranker == "joint"),
        )
        m_ep = _solve_top_stub_matchings(
            r_stubs,
            pinfo=pinfo_ep,
            unpaired_penalty=unpaired_penalty,
            max_results=2,
            use_crossing_check=False,
        )
        top_matchings_by_reg[r.id] = m_glob
        endpoint_matchings_by_reg[r.id] = m_ep
        amb = _compute_region_ambiguity(r.id, r_stubs, m_glob)
        per_region_ambiguity[r.id] = amb
        all_ambiguous_stubs.extend(amb["ambiguous_stubs"])

    rule_exts = _infer_truncated_rule_extensions(out, regions, motif, "completion_flex")  # type: ignore[arg-type]

    # Decide per region whether a compact coil is actually supported by separated motif priors
    coil_gate_decisions: dict[str, dict[str, Any]] = {}
    for r in regions:
        r_has_ext = any(rid == r.id for rid, _, _ in rule_exts)
        if sep_motif is not None:
            allow_coil, reason = should_propose_coil_in_region(
                stubs_by_reg.get(r.id, []), r, sep_motif, has_truncated_coil_rule=r_has_ext
            )
        else:
            allow_coil = (r.kind != "hole") or r_has_ext
            reason = "legacy_pooled_prior"
        coil_gate_decisions[r.id] = {"propose_coil": allow_coil, "reason": reason}

    raw_hyps: list[CompletionHypothesis] = []

    def _assemble_hypothesis(
        hyp_id: str,
        label: str,
        strategy: str,
        description: str,
        *,
        matching_rank_by_region: dict[str, int] | None = None,
        use_endpoint_only: bool = False,
        oval_expansion: float = 1.0,
        unpaired_style: str = "taper",
        add_coil_rule: bool = False,
        coil_turns_delta: int = 0,
        motif_bonus: float = 0.0,
    ) -> CompletionHypothesis:
        h_strokes: list[StrokeSpec] = []
        h_rules: list[ProceduralRule] = []
        all_pairs: list[tuple[str, str]] = []
        all_unp: list[str] = []
        reg_pair_map: dict[str, list[tuple[str, str]]] = {}
        c_tan = c_curv = c_w = c_len = c_unp = c_glob = c_out = c_cross = 0.0
        loop_cnt = 0

        if strategy in ("procedural_oval_loop", "macro_oval_sweep", "procedural_coil_continuation") and rule_exts:
            for _, ext_r, n_pred in rule_exts:
                er = copy.deepcopy(ext_r)
                if isinstance(er, LoopTrainRule):
                    er.loop_count = max(1, n_pred + coil_turns_delta)
                    loop_cnt += er.loop_count
                elif isinstance(er, ContinuousCoilRule):
                    er.turns = max(1.5, float(n_pred + coil_turns_delta))
                    loop_cnt += int(round(er.turns))
                h_rules.append(er)

        s_counter = 0
        for r in regions:
            r_stubs = stubs_by_reg.get(r.id, [])
            m_src = endpoint_matchings_by_reg if use_endpoint_only else top_matchings_by_reg
            m_list = m_src.get(r.id, [])
            reg_pair_map[r.id] = []
            if not m_list:
                continue
            req_rank = (matching_rank_by_region or {}).get(r.id, 0)
            use_rank = min(max(req_rank, 0), len(m_list) - 1)
            _, pairs, unp, pinfo_used = m_list[use_rank]
            g_pinfo = top_matchings_by_reg[r.id][0][3] if top_matchings_by_reg.get(r.id) else pinfo_used
            eff_unp = unpaired_penalty * (1.25 if r.kind == "hole" else 1.0)

            for i, j in pairs:
                sa, sb = r_stubs[i], r_stubs[j]
                key = (min(i, j), max(i, j))
                info_eval = g_pinfo.get(key, pinfo_used[key])
                mode = str(info_eval["mode"])
                if strategy == "spline_extrapolation":
                    eff_mode = "across_bridge"
                    exp_f = 1.0
                else:
                    eff_mode = mode
                    exp_f = oval_expansion
                if eff_mode == "oval_turn":
                    loop_cnt += 1
                st_b = _build_bridge_stroke(
                    sa,
                    sb,
                    f"{hyp_id}_s{s_counter:02d}",
                    mode=eff_mode,
                    motif=motif,  # type: ignore[arg-type]
                    expansion_factor=exp_f,
                    canvas_w=cw,
                    canvas_h=ch,
                )
                st_b.metadata["region_id"] = r.id
                st_b.metadata["evidence"] = "inferred"
                h_strokes.append(st_b)
                all_pairs.append((sa.stub_id, sb.stub_id))
                reg_pair_map[r.id].append((sa.stub_id, sb.stub_id))
                c_tan += float(info_eval.get("c_tan", 0.0))
                c_glob += float(info_eval.get("c_global_arc", 0.0))
                c_curv += float(info_eval.get("c_curv", 0.0))
                c_w += float(info_eval.get("c_w", 0.0))
                c_out += float(info_eval.get("c_outside", 0.0))
                c_len += float(info_eval.get("c_len", 0.0))
                s_counter += 1

            c_cross += _matching_crossing_penalty(pairs, g_pinfo)

            for idx_u in unp:
                su = r_stubs[idx_u]
                all_unp.append(su.stub_id)
                c_unp += eff_unp
                eff_u_style = unpaired_style
                if strategy == "macro_oval_sweep" and sep_motif is not None and r.kind != "hole":
                    # Extend open framing sweeps using macro-arc radius instead of short local taper!
                    st_u = _build_macro_sweep_unpaired(
                        su,
                        f"{hyp_id}_u{s_counter:02d}",
                        sep_motif=sep_motif,
                        canvas_w=cw,
                        canvas_h=ch,
                    )
                else:
                    st_u = _build_unpaired_continuation(
                        su,
                        f"{hyp_id}_u{s_counter:02d}",
                        style=eff_u_style,
                        motif=motif,  # type: ignore[arg-type]
                        canvas_w=cw,
                        canvas_h=ch,
                    )
                st_u.metadata["region_id"] = r.id
                st_u.metadata["evidence"] = "inferred"
                h_strokes.append(st_u)
                if eff_u_style == "scroll_curl":
                    loop_cnt += 1
                s_counter += 1

            if (
                add_coil_rule
                and coil_gate_decisions.get(r.id, {}).get("propose_coil", False)
                and r.kind != "hole"
                and not h_rules
                and len(r_stubs) >= 2
            ):
                poly = Polygon(r.polygon)
                pts_r = np.array([s.point for s in r_stubs], dtype=np.float64)
                order = np.argsort(pts_r[:, 1])
                p_top = pts_r[order[0]]
                p_bot = pts_r[order[-1]]
                centroid = np.array([poly.centroid.x, poly.centroid.y])
                c0 = 0.72 * p_top + 0.28 * centroid
                c2 = 0.72 * p_bot + 0.28 * centroid
                c1 = 0.40 * (p_top + p_bot) * 0.5 + 0.60 * centroid
                span_l = float(np.linalg.norm(c2 - c0))
                base_rx = sep_motif.same_stroke.median_rx if sep_motif is not None else motif.median_rx
                base_ry = sep_motif.same_stroke.median_ry if sep_motif is not None else motif.median_ry
                rx_c = float(np.clip(base_rx * 0.92, 24.0, 95.0))
                ry_c = float(np.clip(base_ry * 0.85, 14.0, 58.0))
                n_turns_est = max(2, min(3, int(round(span_l / max(rx_c * 1.8, 55.0))) + coil_turns_delta))
                coil_rule = ContinuousCoilRule(
                    id=f"{hyp_id}_coil_{r.id}",
                    group="inferred_completion",
                    pen_id="completion_flex",
                    carrier_knots=[
                        KnotSpec(x=round(float(c0[0]), 2), y=round(float(c0[1]), 2)),
                        KnotSpec(x=round(float(c1[0]), 2), y=round(float(c1[1]), 2)),
                        KnotSpec(x=round(float(c2[0]), 2), y=round(float(c2[1]), 2)),
                    ],
                    turns=float(n_turns_est),
                    direction=1,
                    spacing=1.0,
                    start_u=0.06,
                    end_u=0.94,
                    rx_start=round(rx_c, 2),
                    rx_end=round(rx_c * 0.88, 2),
                    ry_start=round(ry_c, 2),
                    ry_end=round(ry_c * 0.88, 2),
                    tilt_deg=round(motif.median_tilt_deg, 1),
                    follow_tangent=False,
                    pressure=0.42,
                    pressure_phase_deg=115.0,
                    z_order=9,
                )
                h_rules.append(coil_rule)
                loop_cnt += n_turns_est

        total_cost = max(0.05, c_tan + c_glob + c_curv + c_w + c_out + c_len + c_cross + c_unp + motif_bonus)
        return CompletionHypothesis(
            id=hyp_id,
            label=label,
            strategy=strategy,  # type: ignore[arg-type]
            description=description,
            pairings=all_pairs,
            unpaired_stubs=all_unp,
            region_pairings=reg_pair_map,
            ambiguous_assignments=all_ambiguous_stubs,
            strokes=h_strokes,
            rules=h_rules,
            cost_total=round(total_cost, 4),
            cost_breakdown={
                "tangent_bending": round(c_tan, 4),
                "global_arc": round(c_glob, 4),
                "curvature": round(c_curv, 4),
                "width": round(c_w, 4),
                "outside_paper": round(c_out, 4),
                "crossing": round(c_cross, 4),
                "length": round(c_len, 4),
                "unpaired": round(c_unp, 4),
                "motif_prior": round(motif_bonus, 4),
            },
            probability=0.0,
            inferred_loop_count=loop_cnt,
        )

    # 1. Rank-0 Global-Trajectory Procedural Continuation (Top-1 candidate!)
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_0_procedural_oval",
            "H1: Global-Trajectory Procedural Continuation (Rank 0)",
            "procedural_oval_loop",
            "Rank-0 global-trajectory matching (Elastica bending, surviving-tail arc fit, curvature/width/scale continuity, empty-paper containment).",
            matching_rank_by_region={r.id: 0 for r in regions},
            oval_expansion=1.0,
            unpaired_style="taper",
            motif_bonus=-0.35 if motif.oval_count >= 2 else 0.0,
        )
    )

    # 1b. Sheet-scale Macro-Oval / Long-Arc Sweep Continuation (when separated prior sees open non-hole tears!)
    has_non_hole = any(r.kind != "hole" for r in regions)
    if sep_motif is not None and has_non_hole and sep_motif.macro_arcs.count >= 2:
        raw_hyps.append(
            _assemble_hypothesis(
                "hyp_macro_oval_sweep",
                "Macro-Oval / Long-Arc Sheet-Scale Continuation",
                "macro_oval_sweep",
                "Continues open boundary sweeps using sheet-scale macro-arc curvature and framing oval scale without assuming a compact coil.",
                matching_rank_by_region={r.id: 0 for r in regions},
                oval_expansion=1.25,
                unpaired_style="taper",
                motif_bonus=-0.20,
            )
        )

    # 2. Competing Topological Pairings (independently per region so interior-hole alternatives
    #    are never masked by cost jumps in another region!)
    seen_reg_sigs: set[tuple] = {tuple((r.id, 0) for r in regions)}
    for r_focus in regions:
        n_m = len(top_matchings_by_reg.get(r_focus.id, []))
        for alt_r in range(1, min(n_m, max_alt_pairings + 1)):
            rank_map = {r.id: (alt_r if r.id == r_focus.id else 0) for r in regions}
            sig = tuple((r.id, rank_map[r.id]) for r in regions)
            if sig in seen_reg_sigs:
                continue
            seen_reg_sigs.add(sig)
            raw_hyps.append(
                _assemble_hypothesis(
                    f"hyp_alt_{r_focus.id}_r{alt_r}",
                    f"Alt Pairing ({r_focus.id} rank {alt_r})",
                    "alt_pairing",
                    f"Competing rank-{alt_r} stub-pairing topology in {r_focus.id} preserving pairing ambiguity.",
                    matching_rank_by_region=rank_map,
                    oval_expansion=1.0,
                    unpaired_style="taper",
                    motif_bonus=0.0,
                )
            )

    # 3. Procedural Continuous-Coil Continuation (GATED by separated motif prior: only when coil evidence exists!)
    any_coil_allowed = any(v["propose_coil"] for v in coil_gate_decisions.values()) or bool(rule_exts)
    if any_coil_allowed:
        raw_hyps.append(
            _assemble_hypothesis(
                "hyp_procedural_coil",
                "Procedural Continuous-Coil Continuation",
                "procedural_coil_continuation",
                "Continues truncated coil/loop motif with an editable ContinuousCoilRule matched to same-stroke loop rhythm.",
                matching_rank_by_region={r.id: 0 for r in regions},
                oval_expansion=0.92,
                unpaired_style="taper",
                add_coil_rule=True,
                coil_turns_delta=0,
                motif_bonus=0.25,
            )
        )

    # 4. Returning Scroll Closure (if fewer than 4 hypotheses)
    if len(raw_hyps) < 4:
        raw_hyps.append(
            _assemble_hypothesis(
                "hyp_scroll_closure",
                "Returning Scroll Closure",
                "scroll_closure",
                "Closes unpaired boundary sweeps with returning calligraphic scrolls.",
                matching_rank_by_region={r.id: 0 for r in regions},
                oval_expansion=1.15,
                unpaired_style="scroll_curl",
                motif_bonus=0.45,
            )
        )

    # 5. Simpler Endpoint-Only Spline Extrapolation Baseline (benchmark comparator)
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_spline_baseline",
            "Minimal-Bending Spline Extrapolation (Endpoint Baseline)",
            "spline_extrapolation",
            "Endpoint-only matching and direct cubic Hermite/Hobby continuation without global-trajectory ranking or motif expansion.",
            matching_rank_by_region={r.id: 0 for r in regions},
            use_endpoint_only=True,
            oval_expansion=1.0,
            unpaired_style="taper",
            motif_bonus=0.55,
        )
    )

    # Sort strictly by global cost so index 0 is ALWAYS the genuine Top-1 prediction!
    raw_hyps.sort(key=lambda h: h.cost_total)
    min_c = raw_hyps[0].cost_total
    temp = 1.45
    weights = [math.exp(-(h.cost_total - min_c) / temp) for h in raw_hyps]
    z = sum(weights)
    probs = [w / max(z, 1e-12) for w in weights]
    for h, p in zip(raw_hyps, probs):
        h.probability = round(float(p), 4)
    ent = (
        -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(len(probs))
        if len(probs) > 1
        else 0.0
    )

    out.completion_hypotheses = raw_hyps
    out.selected_completion = 0
    out.metadata["completion_summary"] = {
        "missing_region_count": len(regions),
        "boundary_stub_count": len(stubs),
        "used_oracle_stubs": oracle_stubs is not None,
        "used_separated_motif_prior": use_separated_motif_prior,
        "boundary_kink_splits": kink_splits,
        "coil_gate_decisions": coil_gate_decisions,
        "hypothesis_count": len(raw_hyps),
        "hypothesis_entropy": round(float(ent), 4),
        "per_region_ambiguity": per_region_ambiguity,
        "surviving_motif_stats": (
            sep_motif.to_summary_dict()
            if sep_motif is not None
            else {
                "median_rx": round(motif.median_rx, 2),
                "median_ry": round(motif.median_ry, 2),
                "median_spacing": round(motif.median_spacing, 2),
                "median_peak_width": round(motif.median_peak_width, 2),
                "oval_count": motif.oval_count,
            }
        ),
        "truncated_rule_extensions": len(rule_exts),
    }
    return out


# ---------------------------------------------------------------------------
# True Per-Region Ground-Truth Extraction & Continuation Evaluation
# ---------------------------------------------------------------------------


def extract_region_gt_topology_from_doc(
    gt_doc: DeplumeDocument,
    region: MissingRegionSpec,
    *,
    min_inside_len_px: float = 6.0,
) -> dict[str, Any]:
    """Slice exact vector strokes of ``gt_doc`` against ``region`` to extract true GT stubs,
    true GT continuations (pairs that actually connect inside ``region``), and true GT crossings."""
    poly = Polygon(region.polygon)
    if not poly.is_valid:
        poly = poly.buffer(0)

    expanded = expand_document(gt_doc)
    gt_stubs: list[dict[str, Any]] = []
    gt_conts: list[dict[str, Any]] = []
    gt_crossings: list[dict[str, Any]] = []
    stub_counter = 0
    cont_counter = 0

    for exp in expanded:
        if len(exp.spine_pts) < 4:
            continue
        pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        ls = LineString([(float(x), float(y)) for x, y in pts])
        if not ls.intersects(poly):
            continue
        inter = ls.intersection(poly)
        segs_in: list[LineString] = []
        if inter.geom_type == "LineString":
            segs_in = [inter]
        elif inter.geom_type == "MultiLineString":
            segs_in = list(inter.geoms)
        elif inter.geom_type == "GeometryCollection":
            segs_in = [g for g in inter.geoms if g.geom_type == "LineString"]

        for seg in segs_in:
            if seg.length < min_inside_len_px:
                continue
            coords = np.asarray(seg.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            p_start, p_end = coords[0], coords[-1]
            # Check which endpoints actually lie on the boundary of poly (vs terminating inside poly)
            d_b_start = float(poly.boundary.distance(Point(float(p_start[0]), float(p_start[1]))))
            d_b_end = float(poly.boundary.distance(Point(float(p_end[0]), float(p_end[1]))))
            on_start = d_b_start <= 2.5
            on_end = d_b_end <= 2.5
            if not on_start and not on_end:
                continue

            # Inward tangents pointing INTO the region
            v_s = coords[min(len(coords) - 1, 3)] - coords[0]
            ns = max(float(np.linalg.norm(v_s)), 1e-8)
            tan_s = math.degrees(math.atan2(float(v_s[1] / ns), float(v_s[0] / ns)))
            v_e = coords[max(0, len(coords) - 4)] - coords[-1]
            ne = max(float(np.linalg.norm(v_e)), 1e-8)
            tan_e = math.degrees(math.atan2(float(v_e[1] / ne), float(v_e[0] / ne)))

            sid_a = sid_b = None
            if on_start:
                sid_a = f"G{stub_counter + 1}"
                stub_counter += 1
                gt_stubs.append(
                    {
                        "gt_id": sid_a,
                        "point": [round(float(p_start[0]), 2), round(float(p_start[1]), 2)],
                        "tangent_deg": round(tan_s, 2),
                        "source_stroke_id": exp.stroke_id,
                    }
                )
            if on_end:
                sid_b = f"G{stub_counter + 1}"
                stub_counter += 1
                gt_stubs.append(
                    {
                        "gt_id": sid_b,
                        "point": [round(float(p_end[0]), 2), round(float(p_end[1]), 2)],
                        "tangent_deg": round(tan_e, 2),
                        "source_stroke_id": exp.stroke_id,
                    }
                )
            if sid_a is not None and sid_b is not None:
                cid = f"C_{cont_counter}"
                cont_counter += 1
                # Subsample interior waypoints for coverage evaluation
                idx_wp = np.linspace(0, len(coords) - 1, min(15, len(coords))).astype(int)
                gt_conts.append(
                    {
                        "id": cid,
                        "pair": [sid_a, sid_b],
                        "interior_waypoints": [[round(float(x), 2), round(float(y), 2)] for x, y in coords[idx_wp]],
                        "length_px": round(float(seg.length), 2),
                    }
                )

    # Detect true GT crossings between distinct continuations inside region
    for i in range(len(gt_conts)):
        li = LineString(gt_conts[i]["interior_waypoints"])
        for j in range(i + 1, len(gt_conts)):
            lj = LineString(gt_conts[j]["interior_waypoints"])
            if li.intersects(lj):
                inter = li.intersection(lj)
                if inter.geom_type == "Point":
                    gt_crossings.append(
                        {
                            "continuations": [gt_conts[i]["id"], gt_conts[j]["id"]],
                            "point": [round(float(inter.x), 2), round(float(inter.y), 2)],
                        }
                    )

    return {
        "region_id": region.id,
        "gt_stubs": gt_stubs,
        "gt_continuations": gt_conts,
        "gt_crossings": gt_crossings,
        "source": "vector_gt_doc",
    }


def extract_region_gt_topology_from_alpha(
    gt_alpha: np.ndarray,
    region: MissingRegionSpec,
    *,
    pad_px: int = 28,
) -> dict[str, Any]:
    """Extract per-region GT stubs and crossing-resolved GT continuations strictly inside a local
    crop of ``gt_alpha`` (NEVER using whole-image connected components!)."""
    h, w = gt_alpha.shape
    xs = [p[0] for p in region.polygon]
    ys = [p[1] for p in region.polygon]
    x0 = max(0, int(math.floor(min(xs))) - pad_px)
    y0 = max(0, int(math.floor(min(ys))) - pad_px)
    x1 = min(w, int(math.ceil(max(xs))) + pad_px)
    y1 = min(h, int(math.ceil(max(ys))) + pad_px)

    sub_a = gt_alpha[y0:y1, x0:x1]
    local_reg = MissingRegionSpec(
        id=region.id,
        polygon=[(x - x0, y - y0) for x, y in region.polygon],
        kind=region.kind,
    )
    local_doc = recover_from_alpha(
        sub_a,
        name=f"gt_local_{region.id}",
        cfg=RecoveryConfig(supersample=2, min_stroke_length_px=6.0),
    ).document
    topo = extract_region_gt_topology_from_doc(local_doc, local_reg)
    # Shift coordinates back to full-canvas frame
    for gs in topo["gt_stubs"]:
        gs["point"] = [round(gs["point"][0] + x0, 2), round(gs["point"][1] + y0, 2)]
    for gc in topo["gt_continuations"]:
        gc["interior_waypoints"] = [[round(p[0] + x0, 2), round(p[1] + y0, 2)] for p in gc["interior_waypoints"]]
    for gx in topo["gt_crossings"]:
        gx["point"] = [round(gx["point"][0] + x0, 2), round(gx["point"][1] + y0, 2)]
    topo["source"] = "local_crossing_resolved_raster_gt"
    return topo


def _match_pred_stubs_to_gt(
    pred_stubs: list[BoundaryStub],
    gt_stubs: list[dict[str, Any]],
    *,
    max_dist_px: float = 16.0,
    max_angle_deg: float = 55.0,
) -> tuple[dict[str, str], dict[str, str]]:
    """Optimal 1-to-1 bipartite matching between predicted region stubs and GT boundary stubs."""
    if not pred_stubs or not gt_stubs:
        return {}, {}

    BIG = 1e6
    cost = np.full((len(pred_stubs), len(gt_stubs)), BIG, dtype=np.float64)
    for i, ps in enumerate(pred_stubs):
        for j, gs in enumerate(gt_stubs):
            d = math.hypot(ps.point[0] - gs["point"][0], ps.point[1] - gs["point"][1])
            if d > max_dist_px:
                continue
            ang_diff = abs(math.degrees(wrap_pi(math.radians(ps.tangent_deg - float(gs["tangent_deg"])))))
            if ang_diff > max_angle_deg:
                continue
            cost[i, j] = d + 0.18 * ang_diff

    r_idx, c_idx = linear_sum_assignment(cost)
    pred_to_gt: dict[str, str] = {}
    gt_to_pred: dict[str, str] = {}
    for i, j in zip(r_idx, c_idx):
        if cost[i, j] < BIG * 0.5:
            pid = pred_stubs[i].stub_id
            gid = str(gt_stubs[j]["gt_id"])
            pred_to_gt[pid] = gid
            gt_to_pred[gid] = pid
    return pred_to_gt, gt_to_pred


def evaluate_blind_completion_against_original(
    gt_alpha: np.ndarray,
    gt_doc: DeplumeDocument | None,
    completed_doc: DeplumeDocument,
    region: MissingRegionSpec,
    hypothesis_index: int,
    *,
    gt_region_truth: dict[str, Any] | None = None,
    coverage_radius_px: float = 6.0,
) -> dict[str, Any]:
    """Quantitatively score one blind completion hypothesis strictly inside ``region``.

    Measures:
    - Boundary-stub precision, recall, and F1 (Hungarian 1-to-1 matching on ``∂region``).
    - True per-region continuation pairing precision, recall, and F1 (strictly distinguishing
      strokes that actually connect inside ``region`` from strokes that merely cross!).
    - Explicit crossing-confusion count (false pairs connecting two crossing strokes).
    - Missed stroke coverage (fraction of GT stroke skeleton inside ``region`` uncovered by
      predicted continuations) and per-GT-continuation coverage.
    - Geometric error (masked spine Chamfer, p95, BD, IoU, width MAE) and loop counts.
    """
    h, w = gt_alpha.shape
    mask = polygon_to_mask(region.polygon, w, h)
    if not np.any(mask):
        return {"error": "empty mask"}

    eval_doc = copy.deepcopy(completed_doc)
    eval_doc.selected_completion = hypothesis_index
    pred_alpha = render_document_alpha(eval_doc, width=w, height=h)

    gt_m = np.where(mask, gt_alpha, 0.0)
    pred_m = np.where(mask, pred_alpha, 0.0)
    sil = compare_alphas(gt_m, pred_m)

    from scipy.ndimage import distance_transform_edt, label as cc_label
    from skimage.morphology import skeletonize

    gt_b = gt_m >= 0.32
    pr_b = pred_m >= 0.32
    gt_skel = skeletonize(gt_b)
    pr_skel = skeletonize(pr_b)
    gy, gx = np.where(gt_skel)
    py, px = np.where(pr_skel)
    if len(gx) > 0 and len(px) > 0:
        g_xy = np.column_stack([gx, gy]).astype(np.float64)
        p_xy = np.column_stack([px, py]).astype(np.float64)
        d1, idx1 = cKDTree(p_xy).query(g_xy)
        d2, _ = cKDTree(g_xy).query(p_xy)
        chamfer = float(0.5 * (d1.mean() + d2.mean()))
        chamfer_p95 = float(np.percentile(np.concatenate([d1, d2]), 95))
        gt_coverage = float(np.mean(d1 <= coverage_radius_px))
        missed_coverage = 1.0 - gt_coverage
        gt_edt = 2.0 * distance_transform_edt(gt_b)
        pr_edt = 2.0 * distance_transform_edt(pr_b)
        near = d1 <= 12.0
        if np.any(near):
            w_mae = float(np.mean(np.abs(gt_edt[gy[near], gx[near]] - pr_edt[py[idx1[near]], px[idx1[near]]])))
        else:
            w_mae = float(abs(np.median(gt_edt[gy, gx]) - np.median(pr_edt[py, px])))
    else:
        chamfer = chamfer_p95 = w_mae = float("nan")
        gt_coverage = 0.0 if len(gx) > 0 else 1.0
        missed_coverage = 1.0 - gt_coverage
        p_xy = np.zeros((0, 2), dtype=np.float64)

    def _count_ink_loops_in_mask(bin_ink: np.ndarray) -> int:
        ys, xs = np.where(mask)
        y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 4)
        x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 4)
        sub_ink = bin_ink[y0:y1, x0:x1]
        bg = ~sub_ink
        lbl, n_c = cc_label(bg)
        border_lbls = set(lbl[0, :].tolist() + lbl[-1, :].tolist() + lbl[:, 0].tolist() + lbl[:, -1].tolist())
        count = 0
        for l_id in range(1, n_c + 1):
            if l_id in border_lbls:
                continue
            if int(np.sum(lbl == l_id)) >= 45:
                count += 1
        return count

    gt_loops_m = _count_ink_loops_in_mask(gt_alpha >= 0.35)
    pred_loops_m = _count_ink_loops_in_mask(pred_alpha >= 0.35)

    # True per-region GT stubs, GT continuations, and GT crossings (NO whole-image cc_label!)
    if gt_region_truth is not None:
        gt_topo = gt_region_truth
    elif gt_doc is not None:
        gt_topo = extract_region_gt_topology_from_doc(gt_doc, region)
    else:
        gt_topo = extract_region_gt_topology_from_alpha(gt_alpha, region)

    gt_stubs = gt_topo.get("gt_stubs", [])
    gt_conts = gt_topo.get("gt_continuations", [])
    gt_crossings = gt_topo.get("gt_crossings", [])

    # Strictly filter predicted stubs & pairings to THIS region!
    hyp = completed_doc.completion_hypotheses[hypothesis_index]
    reg_stubs = [s for s in completed_doc.boundary_stubs if s.region_id == region.id]
    reg_stub_ids = {s.stub_id for s in reg_stubs}
    if hyp.region_pairings and region.id in hyp.region_pairings:
        reg_pairs = list(hyp.region_pairings[region.id])
    else:
        reg_pairs = [(a, b) for a, b in hyp.pairings if a in reg_stub_ids and b in reg_stub_ids]

    pred_to_gt, _ = _match_pred_stubs_to_gt(reg_stubs, gt_stubs)
    n_gt_stubs = len(gt_stubs)
    n_pred_stubs = len(reg_stubs)
    n_matched_stubs = len(pred_to_gt)
    stub_prec = n_matched_stubs / n_pred_stubs if n_pred_stubs > 0 else (1.0 if n_gt_stubs == 0 else 0.0)
    stub_rec = n_matched_stubs / n_gt_stubs if n_gt_stubs > 0 else (1.0 if n_pred_stubs == 0 else 0.0)
    stub_f1 = (2.0 * stub_prec * stub_rec / (stub_prec + stub_rec)) if (stub_prec + stub_rec) > 0 else 0.0

    # Build GT pair set & crossing-pair set (distinct GT continuations that cross inside the hole!)
    gt_pair_set = {frozenset((str(c["pair"][0]), str(c["pair"][1]))) for c in gt_conts if len(c.get("pair", [])) == 2}
    cont_by_id = {c["id"]: c for c in gt_conts}
    crossing_stub_pairs: set[frozenset[str]] = set()
    for gx in gt_crossings:
        cids = gx.get("continuations", [])
        if len(cids) >= 2 and cids[0] in cont_by_id and cids[1] in cont_by_id:
            pa_s = cont_by_id[cids[0]]["pair"]
            pb_s = cont_by_id[cids[1]]["pair"]
            for sa in pa_s:
                for sb in pb_s:
                    crossing_stub_pairs.add(frozenset((str(sa), str(sb))))

    correct_conts = 0
    crossing_confusions = 0
    matched_gt_pairs: set[frozenset[str]] = set()
    for sid_a, sid_b in reg_pairs:
        ga = pred_to_gt.get(sid_a)
        gb = pred_to_gt.get(sid_b)
        if ga is not None and gb is not None and ga != gb:
            fs = frozenset((ga, gb))
            if fs in gt_pair_set and fs not in matched_gt_pairs:
                correct_conts += 1
                matched_gt_pairs.add(fs)
            elif fs in crossing_stub_pairs:
                crossing_confusions += 1

    n_gt_cont = len(gt_pair_set)
    n_pred_cont = len(reg_pairs)
    cont_prec = correct_conts / n_pred_cont if n_pred_cont > 0 else (1.0 if n_gt_cont == 0 else 0.0)
    cont_rec = correct_conts / n_gt_cont if n_gt_cont > 0 else (1.0 if n_pred_cont == 0 else 0.0)
    cont_f1 = (2.0 * cont_prec * cont_rec / (cont_prec + cont_rec)) if (cont_prec + cont_rec) > 0 else 0.0

    # Per-GT-continuation geometric coverage inside mask
    covered_gt_conts = 0
    if gt_conts and len(p_xy) > 0:
        ptree = cKDTree(p_xy)
        for gc in gt_conts:
            wps = gc.get("interior_waypoints", [])
            if len(wps) < 2:
                continue
            ls = LineString([(float(x), float(y)) for x, y in wps])
            n_samp = max(8, int(round(ls.length / 2.5)))
            spts = np.array([[ls.interpolate(f, normalized=True).x, ls.interpolate(f, normalized=True).y] for f in np.linspace(0.0, 1.0, n_samp)])
            ds_c, _ = ptree.query(spts)
            if float(np.mean(ds_c <= coverage_radius_px)) >= 0.65:
                covered_gt_conts += 1

    per_reg_amb = completed_doc.metadata.get("completion_summary", {}).get("per_region_ambiguity", {}).get(region.id, {})
    amb_stubs = per_reg_amb.get("ambiguous_stubs", [])

    return {
        "hypothesis_index": hypothesis_index,
        "hypothesis_id": hyp.id,
        "strategy": hyp.strategy,
        "probability": hyp.probability,
        "cost_total": hyp.cost_total,
        "region_id": region.id,
        "gt_topology_source": gt_topo.get("source", "unknown"),
        # Boundary-stub precision / recall
        "gt_stub_count": n_gt_stubs,
        "pred_stub_count": n_pred_stubs,
        "matched_stub_count": n_matched_stubs,
        "stub_precision": round(stub_prec, 4),
        "stub_recall": round(stub_rec, 4),
        "stub_f1": round(stub_f1, 4),
        # True per-region continuation pairing precision / recall (crossing vs connecting!)
        "gt_continuation_count": n_gt_cont,
        "pred_continuation_count": n_pred_cont,
        "correct_continuation_count": correct_conts,
        "crossing_confusion_count": crossing_confusions,
        "continuation_precision": round(cont_prec, 4),
        "continuation_recall": round(cont_rec, 4),
        "continuation_f1": round(cont_f1, 4),
        "continuation_topology_acc": round(cont_f1, 4),
        "pairing_count": n_pred_cont,
        # Missed stroke coverage inside mask
        "gt_stroke_coverage": round(gt_coverage, 4),
        "missed_stroke_coverage": round(missed_coverage, 4),
        "covered_gt_continuation_count": covered_gt_conts,
        "covered_gt_continuation_frac": round(covered_gt_conts / n_gt_cont, 4) if n_gt_cont > 0 else 1.0,
        # Geometric & width & loop fidelity
        "masked_iou": sil["iou_05"],
        "masked_soft_iou": sil["soft_iou"],
        "masked_bd_mean_px": sil["bd_mean_px"],
        "masked_spine_chamfer_px": round(chamfer, 3),
        "masked_spine_p95_px": round(chamfer_p95, 3),
        "masked_width_mae_px": round(w_mae, 3),
        "gt_loops_in_mask": gt_loops_m,
        "pred_loops_in_mask": pred_loops_m,
        "loop_count_abs_err": abs(pred_loops_m - gt_loops_m),
        # Ambiguity
        "region_entropy": per_reg_amb.get("entropy", 0.0),
        "ambiguous_stub_count": len(amb_stubs),
        "ambiguous_stubs": amb_stubs,
    }


def summarize_top1_vs_oracle(scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Explicitly separate Top-1 (highest-ranked) prediction from Best-of-K oracle results."""
    if not scores:
        return {}
    # Top-1 is strictly rank 0 (index 0, lowest global cost)
    top1 = scores[0]
    # Best-of-K oracle maximizes continuation_f1, breaking ties by lowest missed_stroke_coverage then Chamfer
    oracle = max(
        scores,
        key=lambda s: (
            float(s.get("continuation_f1", 0.0)),
            -float(s.get("missed_stroke_coverage", 1.0)),
            -(float(s["masked_spine_chamfer_px"]) if not math.isnan(float(s.get("masked_spine_chamfer_px", float("nan")))) else 1e9),
        ),
    )
    spline = next((s for s in scores if s.get("strategy") == "spline_extrapolation"), None)
    return {
        "k_hypotheses": len(scores),
        "top1": top1,
        "oracle_best_of_k": oracle,
        "spline_baseline": spline,
        "oracle_gap": {
            "continuation_f1_gain": round(float(oracle["continuation_f1"]) - float(top1["continuation_f1"]), 4),
            "missed_coverage_reduction": round(
                float(top1["missed_stroke_coverage"]) - float(oracle["missed_stroke_coverage"]), 4
            ),
            "oracle_rank": int(oracle.get("hypothesis_index", 0)),
        },
    }
