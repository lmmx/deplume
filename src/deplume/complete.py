"""Reusable blind missing-region completion and quantitative control benchmarking.

Infers multiple plausible continuations into physically missing or synthetically
masked regions using surviving tangent, curvature, width, spacing, and motif
continuity (ovals, loop trains, continuous coils, scrolls). Preserves ambiguity
via ranked multi-hypothesis completions with posterior probabilities and entropy.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from .coils import detect_planar_oval_cycles, detect_self_crossing_turns
from .evaluate import compare_alphas
from .geometry import CubicSeg, fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .ipm import detect_elliptical_loops
from .procedural import evaluate_rule, materialize_strokes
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

    # Measure empirical stroke widths across surviving strokes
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

    # Estimate typical neighbor center spacing among nearby ovals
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


def extract_boundary_stubs(
    doc: DeplumeDocument,
    regions: Sequence[MissingRegionSpec],
    *,
    boundary_margin_px: float = 20.0,
    min_surviving_len_px: float = 16.0,
) -> list[BoundaryStub]:
    """Identify open stroke endpoints truncated at any missing-region boundary.

    Estimates clean inward tangent (pointing INTO the missing region), curvature,
    width, and width slope from the surviving ink 4..36 px behind the boundary.
    """
    pens = doc.pen_map()
    polys = [(r.id, Polygon(r.polygon)) for r in regions if len(r.polygon) >= 3]
    if not polys:
        return []

    stubs: list[BoundaryStub] = []
    stub_idx = 0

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

        for end_name in ("start", "end"):
            if end_name == "start":
                p_ord = pts
                w_ord = ws
                s_ord = s_arc
            else:
                p_ord = pts[::-1]
                w_ord = ws[::-1]
                s_ord = s_arc[-1] - s_arc[::-1]

            ep = Point(float(p_ord[0, 0]), float(p_ord[0, 1]))
            # Find closest missing region polygon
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

            # Measure tangent & curvature on clean surviving window [3..38 px] from boundary
            win = (s_ord >= 3.0) & (s_ord <= min(float(s_ord[-1]), 38.0))
            w_idx = np.where(win)[0]
            if len(w_idx) < 4:
                w_idx = np.arange(0, min(len(p_ord), 8))
            wp = p_ord[w_idx]
            ws_loc = s_ord[w_idx] - s_ord[w_idx[0]]
            ww = w_ord[w_idx]

            # Outward vector along surviving stroke (away from missing region) -> negate for INTO missing region!
            if len(wp) >= 5 and float(ws_loc[-1]) > 5.0:
                cx_p = np.polyfit(ws_loc, wp[:, 0], 2)
                cy_p = np.polyfit(ws_loc, wp[:, 1], 2)
                tx_away, ty_away = float(cx_p[1]), float(cy_p[1])
                ax, ay = float(2.0 * cx_p[0]), float(2.0 * cy_p[0])
                sp = max(math.hypot(tx_away, ty_away), 1e-8)
                # Flip direction so tangent points INTO the missing region
                tx, ty = -tx_away / sp, -ty_away / sp
                # Flipping traversal direction flips signed curvature sign
                kappa = -(tx_away * ay - ty_away * ax) / (sp**3)
            else:
                v = wp[0] - wp[-1]
                sp = max(float(np.linalg.norm(v)), 1e-8)
                tx, ty = float(v[0] / sp), float(v[1] / sp)
                kappa = 0.0

            # Verify this stub actually aims toward/into the missing region (not pointing straight away!)
            probe_dist = max(best_dist + 6.0, 12.0)
            probe_pt = Point(float(p_ord[0, 0] + tx * probe_dist), float(p_ord[0, 1] + ty * probe_dist))
            probe_dist_poly = float(best_poly.distance(probe_pt))
            if not best_poly.contains(probe_pt) and probe_dist_poly > best_dist + 4.0:
                # Check slightly further along ray (handles angled approach near tear boundary)
                probe2 = Point(float(p_ord[0, 0] + tx * (probe_dist * 2.2)), float(p_ord[0, 1] + ty * (probe_dist * 2.2)))
                if not best_poly.contains(probe2) and float(best_poly.distance(probe2)) > best_dist + 6.0:
                    continue

            width_px = float(np.median(ww))
            w_slope = float(np.polyfit(ws_loc, ww, 1)[0]) if len(ws_loc) >= 3 and float(ws_loc[-1]) > 2.0 else 0.0
            stubs.append(
                BoundaryStub(
                    stub_id=f"stub_{stub_idx:03d}",
                    stroke_id=st.id,
                    end=end_name,  # type: ignore[arg-type]
                    point=(round(float(p_ord[0, 0]), 2), round(float(p_ord[0, 1]), 2)),
                    tangent_deg=round(math.degrees(math.atan2(ty, tx)), 2),
                    curvature=round(float(np.clip(kappa, -0.08, 0.08)), 6),
                    width_px=round(max(0.6, width_px), 3),
                    width_slope=round(float(np.clip(-w_slope, -0.5, 0.5)), 4),
                    region_id=best_rid,
                    group=st.group,
                )
            )
            stub_idx += 1

    # Deduplicate stubs from tiny overlapping micro-fragments at the exact same tear crossing
    stubs.sort(key=lambda s: s.width_px, reverse=True)
    kept: list[BoundaryStub] = []
    for sb in stubs:
        if any(
            math.hypot(sb.point[0] - k.point[0], sb.point[1] - k.point[1]) < 6.0
            and abs(math.degrees(wrap_pi(math.radians(sb.tangent_deg - k.tangent_deg)))) < 25.0
            for k in kept
        ):
            continue
        kept.append(sb)
    return kept


def _stub_pair_geometry(a: BoundaryStub, b: BoundaryStub) -> dict[str, float | str]:
    """Classify and score a candidate pairing between two boundary stubs ``(a, b)``."""
    pa = np.array(a.point, dtype=np.float64)
    pb = np.array(b.point, dtype=np.float64)
    chord = pb - pa
    dist = max(float(np.linalg.norm(chord)), 1e-4)
    u_ch = chord / dist

    ta_rad = math.radians(a.tangent_deg)
    tb_rad = math.radians(b.tangent_deg)
    va = np.array([math.cos(ta_rad), math.sin(ta_rad)])
    vb = np.array([math.cos(tb_rad), math.sin(tb_rad)])

    # A smooth curve from a -> b enters along +va and exits at b along -vb!
    ang_c = math.atan2(u_ch[1], u_ch[0])
    alpha_a = wrap_pi(ang_c - ta_rad)
    alpha_b = wrap_pi(math.atan2(-vb[1], -vb[0]) - ang_c)

    # Distinguish across-hole straight/arc bridge vs same-side oval U-turn!
    # Across-hole bridge: stubs enter from OPPOSITE sides (dot(va, vb) < -0.15) and aim toward each other.
    # Same-side oval turn: stubs enter on the SAME side of chord ab pointing into the missing region!
    cross_a = float(u_ch[0] * va[1] - u_ch[1] * va[0])
    cross_b = float(u_ch[0] * vb[1] - u_ch[1] * vb[0])
    dot_ab = float(np.dot(va, vb))
    same_side_turn = (cross_a * cross_b > 0.04) and (dot_ab > -0.45)
    is_across = (not same_side_turn) and (abs(alpha_a) < math.radians(78.0)) and (abs(alpha_b) < math.radians(78.0))

    cocirc_err = abs(wrap_pi(alpha_a - alpha_b))
    bend_err = 0.5 * (abs(alpha_a) + abs(alpha_b))
    width_err = abs(math.log((a.width_px + 0.5) / (b.width_px + 0.5)))

    if is_across:
        mode = "across_bridge"
        c_tan = 2.6 * (bend_err**2) + 2.4 * (cocirc_err**2)
        c_curv = 0.6 * min((abs(a.curvature + b.curvature) * dist) ** 2, 4.0)
        c_len = 0.0025 * dist
    elif same_side_turn:
        mode = "oval_turn"
        # For a smooth calligraphic oval turn, alpha_a ≈ -alpha_b (symmetric entry/exit into the missing side)
        sym_turn_err = abs(wrap_pi(alpha_a + alpha_b))
        c_tan = 1.4 * (sym_turn_err**2) + 0.55 * ((abs(alpha_a) - math.pi * 0.45) ** 2 + (abs(alpha_b) - math.pi * 0.45) ** 2)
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
        # Construct an authentic calligraphic oval turn extending into the missing corner
        mid = 0.5 * (pa + pb)
        n_out = va + vb
        nm = float(np.linalg.norm(n_out))
        if nm < 1e-4:
            u_ch = chord / dist
            n_out = np.array([-u_ch[1], u_ch[0]])
        else:
            n_out = n_out / nm

        # Determine oval apex depth: blend geometric chord scale with empirical surviving oval scale!
        base_depth = max(0.55 * dist, 0.95 * motif.median_rx) * expansion_factor
        # Keep apex comfortably inside canvas margins
        max_allow = max(25.0, min(mid[0] - 18.0 if n_out[0] < -0.2 else 1e5, mid[1] - 18.0 if n_out[1] < -0.2 else 1e5, (canvas_w - 18.0 - mid[0]) if n_out[0] > 0.2 else 1e5, (canvas_h - 18.0 - mid[1]) if n_out[1] > 0.2 else 1e5))
        depth = min(base_depth, max(0.35 * dist, max_allow * 0.92))

        apex = mid + n_out * depth
        # Tangent at apex runs parallel to chord (a -> b)
        u_ch = chord / dist
        apex_ang_deg = math.degrees(math.atan2(u_ch[1], u_ch[0]))

        # Smooth 3-knot Hobby G2 oval arc matching entry & exit tangents!
        knots = [
            KnotSpec(x=round(float(pa[0]), 2), y=round(float(pa[1]), 2), out_angle_deg=round(a.tangent_deg, 2)),
            KnotSpec(x=round(float(apex[0]), 2), y=round(float(apex[1]), 2), in_angle_deg=round(apex_ang_deg, 2), out_angle_deg=round(apex_ang_deg, 2)),
            KnotSpec(x=round(float(pb[0]), 2), y=round(float(pb[1]), 2), in_angle_deg=round(math.degrees(math.atan2(-vb[1], -vb[0])), 2)),
        ]
        # Swell smoothly around the oval turn apex (consistent with pointed quill shading!)
        w_apex = max(0.5 * (wa + wb), min(motif.median_peak_width * 0.82, max(wa, wb) * 1.45))
        wp = [
            WidthSample(u=0.0, wl=round(0.5 * wa, 3), wr=round(0.5 * wa, 3)),
            WidthSample(u=0.25, wl=round(0.5 * (0.65 * wa + 0.35 * w_apex), 3), wr=round(0.5 * (0.65 * wa + 0.35 * w_apex), 3)),
            WidthSample(u=0.50, wl=round(0.5 * w_apex, 3), wr=round(0.5 * w_apex, 3)),
            WidthSample(u=0.75, wl=round(0.5 * (0.65 * wb + 0.35 * w_apex), 3), wr=round(0.5 * (0.65 * wb + 0.35 * w_apex), 3)),
            WidthSample(u=1.0, wl=round(0.5 * wb, 3), wr=round(0.5 * wb, 3)),
        ]
    else:
        # Smooth Hobby G2 bridge across hole or masked gap matching exact entry & exit tangents
        exit_ang = math.degrees(math.atan2(-vb[1], -vb[0]))
        if expansion_factor > 1.05 and dist > 20.0:
            # Subtle midpoint arch following average curvature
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
        w_mid = 0.5 * (wa + wb)
        wp = [
            WidthSample(u=0.0, wl=round(0.5 * wa, 3), wr=round(0.5 * wa, 3)),
            WidthSample(u=0.5, wl=round(0.5 * w_mid, 3), wr=round(0.5 * w_mid, 3)),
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
        # Returning calligraphic scroll curl inside the missing corner
        turn_sign = 1.0 if k0 >= 0 else -1.0
        k_eff = turn_sign * max(abs(k0), 1.0 / max(motif.median_rx * 1.15, 22.0))
        arc_len = min(math.pi * 1.15 / max(abs(k_eff), 1e-4), 160.0)
        n_k = 5
    else:
        # Conservative spline taper along osculating arc
        k_eff = k0
        arc_len = min(max(24.0, 0.45 * motif.median_rx), 75.0)
        n_k = 3

    ds = arc_len / (n_k - 1)
    pts = [p0.copy()]
    ang = th0
    curr = p0.copy()
    for step in range(1, n_k):
        ang_mid = ang + 0.5 * k_eff * ds
        nxt = curr + ds * np.array([math.cos(ang_mid), math.sin(ang_mid)])
        # Clamp safely inside canvas margin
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


def _solve_top_stub_matchings(
    stubs: list[BoundaryStub],
    *,
    unpaired_penalty: float = 3.2,
    max_results: int = 4,
) -> list[tuple[float, list[tuple[int, int]], list[int], dict[tuple[int, int], dict]]]:
    """Find top-K distinct stub-pairing topologies per missing region."""
    n = len(stubs)
    if n == 0:
        return [(0.0, [], [], {})]
    pinfo: dict[tuple[int, int], dict] = {}
    for i in range(n):
        for j in range(i + 1, n):
            pinfo[(i, j)] = _stub_pair_geometry(stubs[i], stubs[j])

    candidates: list[tuple[float, list[tuple[int, int]], list[int]]] = []
    if n <= 8:
        def bt(rem: list[int], pairs: list[tuple[int, int]], unp: list[int], acc: float) -> None:
            if not rem:
                candidates.append((acc, list(pairs), list(unp)))
                return
            first = rem[0]
            rest = rem[1:]
            for idx, partner in enumerate(rest):
                key = (min(first, partner), max(first, partner))
                c = float(pinfo[key]["cost"])
                if c < 2.2 * unpaired_penalty:
                    pairs.append(key)
                    bt(rest[:idx] + rest[idx + 1 :], pairs, unp, acc + c)
                    pairs.pop()
            unp.append(first)
            bt(rest, pairs, unp, acc + unpaired_penalty)
            unp.pop()

        bt(list(range(n)), [], [], 0.0)
    else:
        # Greedy optimal matching + top single-swap alternatives for dense boundaries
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
        for a_idx in range(min(len(gp), 5)):
            for b_idx in range(a_idx + 1, min(len(gp), 6)):
                i1, j1 = gp[a_idx]
                i2, j2 = gp[b_idx]
                base = [p for k, p in enumerate(gp) if k not in (a_idx, b_idx)]
                for new_p in (
                    [(min(i1, i2), max(i1, i2)), (min(j1, j2), max(j1, j2))],
                    [(min(i1, j2), max(i1, j2)), (min(j1, i2), max(j1, i2))],
                ):
                    c_alt = sum(float(pinfo[p]["cost"]) for p in base + new_p) + len(unp) * unpaired_penalty
                    candidates.append((c_alt, base + new_p, unp))

    candidates.sort(key=lambda x: x[0])
    out = []
    seen: set[tuple] = set()
    for c, ps, unp in candidates:
        sig = tuple(sorted(ps))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((c, ps, unp, pinfo))
        if len(out) >= max_results:
            break
    return out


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

        # Check both ends of the carrier spine for proximity to a missing region
        for at_end in (True, False):
            p_tip = np.array([pts[-1].real, pts[-1].imag]) if at_end else np.array([pts[0].real, pts[0].imag])
            t_tip = np.array([tans[-1].real, tans[-1].imag]) if at_end else np.array([-tans[0].real, -tans[0].imag])
            for rid, poly in polys:
                d = float(poly.distance(Point(float(p_tip[0]), float(p_tip[1]))))
                if d > max(emp_spacing * 1.4, 48.0):
                    continue
                # Ray-march through the missing region along extrapolated carrier tangent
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
    boundary_margin_px: float = 22.0,
    unpaired_penalty: float = 3.2,
) -> DeplumeDocument:
    """Infer a ranked ensemble of plausible completions into ``regions`` (preserving uncertainty).

    Always produces competing hypotheses including:
    - Procedural motif / oval-turn continuation (using surviving curvature, width & oval scale)
    - Editable procedural coil/loop-turn continuation (allowing loop count & sweep editing)
    - Alternative stub-pairing / returning-scroll topology (preserving ambiguity)
    - Simpler spline extrapolation baseline (minimal-bending Hermite/Hobby without motif expansion)
    """
    out = copy.deepcopy(doc)
    out.missing_regions = list(regions)
    motif = estimate_surviving_motif_stats(out)
    stubs = extract_boundary_stubs(out, regions, boundary_margin_px=boundary_margin_px)
    out.boundary_stubs = stubs

    # Ensure completion pens exist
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

    # Group stubs by missing region so interior holes and corner tears are solved cleanly
    stubs_by_reg: dict[str, list[BoundaryStub]] = {r.id: [] for r in regions}
    for sb in stubs:
        stubs_by_reg.setdefault(sb.region_id, []).append(sb)

    top_matchings_by_reg: dict[str, list] = {}
    for r in regions:
        top_matchings_by_reg[r.id] = _solve_top_stub_matchings(
            stubs_by_reg.get(r.id, []), unpaired_penalty=unpaired_penalty, max_results=3
        )

    # Check if any inferred LoopTrainRule / ContinuousCoilRule is truncated at a missing region
    rule_exts = _infer_truncated_rule_extensions(out, regions, motif, "completion_flex")

    cw, ch = out.canvas.width, out.canvas.height
    raw_hyps: list[CompletionHypothesis] = []

    def _assemble_hypothesis(
        hyp_id: str,
        label: str,
        strategy: str,
        description: str,
        *,
        matching_rank: int = 0,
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
        c_tan = c_curv = c_w = c_len = c_unp = 0.0
        loop_cnt = 0

        # Include extrapolated truncated rules if procedural strategy
        if strategy in ("procedural_oval_loop", "procedural_coil_continuation") and rule_exts:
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
            m_list = top_matchings_by_reg.get(r.id, [])
            if not m_list:
                continue
            # Use rank 0 for interior holes unless this is the main corner tear
            use_rank = matching_rank if (r.kind != "hole" and matching_rank < len(m_list)) else 0
            _, pairs, unp, pinfo = m_list[use_rank]

            for i, j in pairs:
                sa, sb = r_stubs[i], r_stubs[j]
                info = pinfo[(min(i, j), max(i, j))]
                mode = str(info["mode"])
                if strategy == "spline_extrapolation":
                    # Simpler spline extrapolation baseline: pure direct cubic bridge (no oval motif expansion!)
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
                    motif=motif,
                    expansion_factor=exp_f,
                    canvas_w=cw,
                    canvas_h=ch,
                )
                h_strokes.append(st_b)
                all_pairs.append((sa.stub_id, sb.stub_id))
                c_tan += float(info["c_tan"])
                c_curv += float(info["c_curv"])
                c_w += float(info["c_w"])
                c_len += float(info["c_len"])
                s_counter += 1

            for idx_u in unp:
                su = r_stubs[idx_u]
                all_unp.append(su.stub_id)
                c_unp += unpaired_penalty
                st_u = _build_unpaired_continuation(
                    su,
                    f"{hyp_id}_u{s_counter:02d}",
                    style=unpaired_style,
                    motif=motif,
                    canvas_w=cw,
                    canvas_h=ch,
                )
                h_strokes.append(st_u)
                if unpaired_style == "scroll_curl":
                    loop_cnt += 1
                s_counter += 1

            # Procedural coil continuation: when no pre-existing truncated rule was found,
            # synthesize a large-scale editable ContinuousCoilRule anchored cleanly between
            # the entering corner stubs and scaled to the drawing's surviving oval grammar!
            if add_coil_rule and r.kind != "hole" and not h_rules and len(r_stubs) >= 2:
                poly = Polygon(r.polygon)
                pts_r = np.array([s.point for s in r_stubs], dtype=np.float64)
                order = np.argsort(pts_r[:, 1])
                p_top = pts_r[order[0]]
                p_bot = pts_r[order[-1]]
                centroid = np.array([poly.centroid.x, poly.centroid.y])
                # Place carrier smoothly through the corner loop interior anchored to top & bottom stubs
                c0 = 0.72 * p_top + 0.28 * centroid
                c2 = 0.72 * p_bot + 0.28 * centroid
                c1 = 0.40 * (p_top + p_bot) * 0.5 + 0.60 * centroid
                span_l = float(np.linalg.norm(c2 - c0))
                # Use authentic empirical oval scale (not tiny mini-loops!)
                rx_c = float(np.clip(motif.median_rx * 0.92, 26.0, 95.0))
                ry_c = float(np.clip(motif.median_ry * 0.85, 16.0, 58.0))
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

        total_cost = max(0.05, c_tan + c_curv + c_w + c_len + c_unp + motif_bonus)
        return CompletionHypothesis(
            id=hyp_id,
            label=label,
            strategy=strategy,  # type: ignore[arg-type]
            description=description,
            pairings=all_pairs,
            unpaired_stubs=all_unp,
            strokes=h_strokes,
            rules=h_rules,
            cost_total=round(total_cost, 4),
            cost_breakdown={
                "tangent": round(c_tan, 4),
                "curvature": round(c_curv, 4),
                "width": round(c_w, 4),
                "length": round(c_len, 4),
                "unpaired": round(c_unp, 4),
                "motif_prior": round(motif_bonus, 4),
            },
            probability=0.0,
            inferred_loop_count=loop_cnt,
        )

    # 1. Procedural Oval-Turn / Motif Continuation
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_0_procedural_oval",
            "H1: Procedural Oval-Loop Continuation",
            "procedural_oval_loop",
            "Pairs compatible boundary stubs and expands corner turns to match surviving oval scale, curvature, and pressure shading.",
            matching_rank=0,
            oval_expansion=1.0,
            unpaired_style="taper",
            motif_bonus=-0.35 if motif.oval_count >= 2 else 0.0,
        )
    )

    # 2. Procedural Continuous-Coil Continuation (editable loop count & sweep!)
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_1_procedural_coil",
            "H2: Procedural Continuous-Coil Continuation",
            "procedural_coil_continuation",
            "Continues truncated motif with an editable self-crossing ContinuousCoilRule matched to surviving loop spacing and rhythm.",
            matching_rank=0,
            oval_expansion=0.92,
            unpaired_style="taper",
            add_coil_rule=True,
            coil_turns_delta=0,
            motif_bonus=0.20,
        )
    )

    # 3. Alternative Topological Pairing / Returning Scroll Closure (preserves ambiguity!)
    has_alt_match = any(len(v) >= 2 for v in top_matchings_by_reg.values())
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_2_alt_scroll",
            "H3: Alternative Pairing & Returning Scroll" if has_alt_match else "H3: Returning Scroll Closure",
            "alt_pairing" if has_alt_match else "scroll_closure",
            "Retains competing second-best boundary pairing with returning calligraphic scroll curls for unpaired sweeps.",
            matching_rank=1 if has_alt_match else 0,
            oval_expansion=1.18,
            unpaired_style="scroll_curl",
            motif_bonus=0.30,
        )
    )

    # 4. Simpler Spline Extrapolation Baseline (no procedural motif expansion)
    raw_hyps.append(
        _assemble_hypothesis(
            "hyp_3_spline_baseline",
            "H4: Minimal-Bending Spline Extrapolation (Baseline)",
            "spline_extrapolation",
            "Direct cubic Hermite/Hobby continuation between paired stubs without motif scale expansion or procedural loop continuation.",
            matching_rank=0,
            oval_expansion=1.0,
            unpaired_style="taper",
            motif_bonus=0.55,
        )
    )

    # Compute Boltzmann posteriors and normalized Shannon entropy (explicit ambiguity preservation!)
    raw_hyps.sort(key=lambda h: h.cost_total)
    min_c = raw_hyps[0].cost_total
    temp = 1.45
    weights = [math.exp(-(h.cost_total - min_c) / temp) for h in raw_hyps]
    z = sum(weights)
    probs = [w / max(z, 1e-12) for w in weights]
    for h, p in zip(raw_hyps, probs):
        h.probability = round(float(p), 4)
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(max(len(probs), 2))

    out.completion_hypotheses = raw_hyps
    out.selected_completion = 0
    out.metadata["completion_summary"] = {
        "missing_region_count": len(regions),
        "boundary_stub_count": len(stubs),
        "hypothesis_count": len(raw_hyps),
        "hypothesis_entropy": round(float(ent), 4),
        "surviving_motif_stats": {
            "median_rx": round(motif.median_rx, 2),
            "median_ry": round(motif.median_ry, 2),
            "median_spacing": round(motif.median_spacing, 2),
            "median_peak_width": round(motif.median_peak_width, 2),
            "oval_count": motif.oval_count,
        },
        "truncated_rule_extensions": len(rule_exts),
    }
    return out


def evaluate_blind_completion_against_original(
    gt_alpha: np.ndarray,
    gt_doc: DeplumeDocument | None,
    completed_doc: DeplumeDocument,
    region: MissingRegionSpec,
    hypothesis_index: int,
) -> dict[str, float | int | str]:
    """Quantitatively score one blind completion hypothesis strictly inside ``region``."""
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

    # Spine Chamfer & width MAE strictly inside the masked region
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize

    gt_b = gt_m >= 0.35
    pr_b = pred_m >= 0.35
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
        # Width MAE via EDT on foreground masks along matched skeleton points
        gt_edt = 2.0 * distance_transform_edt(gt_b)
        pr_edt = 2.0 * distance_transform_edt(pr_b)
        near = d1 <= 12.0
        if np.any(near):
            w_mae = float(np.mean(np.abs(gt_edt[gy[near], gx[near]] - pr_edt[py[idx1[near]], px[idx1[near]]])))
        else:
            w_mae = float(abs(np.median(gt_edt[gy, gx]) - np.median(pr_edt[py, px])))
    else:
        chamfer = chamfer_p95 = w_mae = float("nan")

    # Loop count inside masked region (count interior background holes surrounded by ink!)
    from scipy.ndimage import label as cc_label

    def _count_ink_loops_in_mask(bin_ink: np.ndarray) -> int:
        # Restrict to mask bbox + small border
        ys, xs = np.where(mask)
        y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 4)
        x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 4)
        sub_ink = bin_ink[y0:y1, x0:x1]
        bg = ~sub_ink
        lbl, n_c = cc_label(bg)
        # Holes that do NOT touch the sub-window border and have area >= 45 px^2
        border_lbls = set(lbl[0, :].tolist() + lbl[-1, :].tolist() + lbl[:, 0].tolist() + lbl[:, -1].tolist())
        count = 0
        for l_id in range(1, n_c + 1):
            if l_id in border_lbls:
                continue
            area = int(np.sum(lbl == l_id))
            if area >= 45:
                count += 1
        return count

    gt_loops_m = _count_ink_loops_in_mask(gt_alpha >= 0.35)
    pred_loops_m = _count_ink_loops_in_mask(pred_alpha >= 0.35)

    # Continuation topology: check if paired stubs are connected in the withheld GT ink inside the mask!
    hyp = completed_doc.completion_hypotheses[hypothesis_index]
    stub_map = {s.stub_id: s for s in completed_doc.boundary_stubs}
    gt_cc, _ = cc_label(gt_alpha >= 0.35, structure=np.ones((3, 3), dtype=int))
    topo_hits = 0
    for sid_a, sid_b in hyp.pairings:
        sa, sb = stub_map.get(sid_a), stub_map.get(sid_b)
        if sa is None or sb is None:
            continue
        ax, ay = int(np.clip(round(sa.point[0]), 0, w - 1)), int(np.clip(round(sa.point[1]), 0, h - 1))
        bx, by = int(np.clip(round(sb.point[0]), 0, w - 1)), int(np.clip(round(sb.point[1]), 0, h - 1))
        # Sample 5x5 patch around each stub to get GT component ID
        la = set(gt_cc[max(0, ay - 3) : ay + 4, max(0, ax - 3) : ax + 4].ravel()) - {0}
        lb = set(gt_cc[max(0, by - 3) : by + 4, max(0, bx - 3) : bx + 4].ravel()) - {0}
        if la & lb:
            topo_hits += 1
    topo_acc = topo_hits / len(hyp.pairings) if hyp.pairings else 0.0

    return {
        "hypothesis_id": hyp.id,
        "strategy": hyp.strategy,
        "probability": hyp.probability,
        "masked_iou": sil["iou_05"],
        "masked_soft_iou": sil["soft_iou"],
        "masked_bd_mean_px": sil["bd_mean_px"],
        "masked_spine_chamfer_px": round(chamfer, 3),
        "masked_spine_p95_px": round(chamfer_p95, 3),
        "masked_width_mae_px": round(w_mae, 3),
        "gt_loops_in_mask": gt_loops_m,
        "pred_loops_in_mask": pred_loops_m,
        "loop_count_abs_err": abs(pred_loops_m - gt_loops_m),
        "pairing_count": len(hyp.pairings),
        "continuation_topology_acc": round(topo_acc, 4),
    }
