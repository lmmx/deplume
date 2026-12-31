"""Contour-first variable-width stroke recovery (competing representation to raster skeletonization).

Recovers editable Hobby G2/piecewise-cusp variable-width strokes directly from opposed
subpixel ink boundaries without skeletonization:
1. Extracts oriented subpixel contours at native resolution (via marching-squares iso-contouring
   or directly from img2bez cubic Bezier outlines — NEVER rasterizing outlines back to a skeleton)
   and estimates per-point confidence from local alpha/gradient contrast.
2. Segments contours at concave reflex notches (crossing/rim-crossing corners), convex corners
   (terminals/cusps), and torn-rim boundary contacts — preventing rim crossings from collapsing
   into degree-2 boomerangs upstream.
3. Pairs bilaterally opposed boundary arcs across verified ink interiors (preserving broad-nib
   asymmetry, 14:1 width contrast, and closely spaced parallel hairlines).
4. Explicitly classifies and retains ambiguous observation zones (crossings, grazing contacts,
   torn boundaries, faded ink, legitimate cusps) and solves K-best global continuations using
   surviving trajectory tails, Elastica bending energy, global arc/circle fit, asymmetric width
   evolution, and negative-evidence empty-paper checks.
5. Fits smooth Hobby G2 spines (retaining sharp corner knots at legitimate cusps) jointly with
   asymmetric left/right boundary projections so recovered strokes are genuinely editable as
   continuous variable-width curves while retaining both observed opposed contours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import networkx as nx
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from skimage.measure import find_contours

from .geometry import CubicSeg, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .preprocess import (
    InkExtractionResult,
    extract_img2bez_contours,
    extract_ink_adaptive,
    extract_ink_otsu,
    load_grayscale,
)
from .recover import _rdp_indices
from .schema import (
    CanvasSpec,
    CrossingArm,
    CrossingHypothesis,
    CrossingSpec,
    DeplumeDocument,
    KnotSpec,
    MissingRegionSpec,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)


@dataclass
class ContourFirstConfig:
    """Configuration for contour-first variable-width stroke recovery."""

    frontend: Literal["isocontour", "img2bez"] = "isocontour"
    img2bez_bin: str | None = None
    preprocess_mode: Literal["adaptive", "otsu"] = "adaptive"
    iso_level: float = 0.38
    resample_step_px: float = 1.0
    min_contour_length_px: float = 10.0
    # Corner segmentation thresholds (using INK-ON-LEFT convention)
    concave_corner_deg: float = 34.0
    convex_corner_deg: float = 52.0
    corner_window_px: int = 4
    torn_rim_tol_px: float = 2.8
    # Opposed-boundary pairing parameters
    max_stroke_width_px: float = 38.0
    min_opposed_dot: float = -0.35  # t_a . t_b <= -0.35 (opposite travel directions)
    min_inward_dot: float = 0.38  # chord aligns with inward normal (allows slanted broad-nib!)
    min_interior_alpha: float = 0.25
    min_ribbon_length_px: float = 4.5
    # Ambiguous zone & global continuation weights
    faded_confidence_thresh: float = 0.48
    grazing_angle_deg: float = 24.0
    cusp_min_turn_deg: float = 50.0
    unpaired_penalty: float = 3.2
    softmax_temp: float = 0.95
    ambiguity_prob_thresh: float = 0.78
    ambiguity_gap_thresh: float = 0.35
    min_stroke_length_px: float = 6.0
    knot_fit_tol_px: float = 1.25


@dataclass
class BoundaryArc:
    """One smooth oriented ink-boundary segment (guaranteed INK-ON-LEFT: inward normal = (-ty, tx))."""

    arc_id: int
    contour_id: int
    pts: np.ndarray  # (N, 2) float64 in SVG pixel coordinates (x, y)
    tans: np.ndarray  # (N, 2) unit tangents
    n_in: np.ndarray  # (N, 2) unit inward normals pointing strictly into ink
    curvatures: np.ndarray  # (N,) signed curvature along boundary
    confidence: np.ndarray  # (N,) alpha/gradient confidence in [0, 1]
    closed: bool = False
    is_torn_rim: bool = False
    start_corner_kind: str = "smooth"  # "concave", "convex", "torn_rim", "smooth"
    end_corner_kind: str = "smooth"

    @property
    def length(self) -> float:
        if len(self.pts) < 2:
            return 0.0
        return float(np.hypot(np.diff(self.pts[:, 0]), np.diff(self.pts[:, 1])).sum())


@dataclass
class ContourRibbon:
    """Observed variable-width stroke segment formed by two bilaterally paired opposed boundary arcs."""

    ribbon_id: str
    left_arc_id: int
    right_arc_id: int
    left_pts: np.ndarray  # (K, 2) observed left ink boundary
    right_pts: np.ndarray  # (K, 2) observed right ink boundary (co-indexed with left_pts)
    spine_pts: np.ndarray  # (K, 2) midpoint / initial centreline
    wl: np.ndarray  # (K,) left half-width (projected onto centreline left normal)
    wr: np.ndarray  # (K,) right half-width (projected onto centreline right normal)
    confidence: np.ndarray  # (K,) min(conf_L, conf_R)
    closed: bool = False
    start_is_torn_rim: bool = False
    end_is_torn_rim: bool = False
    start_torn_region: str | None = None
    end_torn_region: str | None = None

    @property
    def length(self) -> float:
        if len(self.spine_pts) < 2:
            return 0.0
        return float(np.hypot(np.diff(self.spine_pts[:, 0]), np.diff(self.spine_pts[:, 1])).sum())


@dataclass
class AmbiguousZone:
    """Explicitly recorded ambiguous boundary observation (crossing, grazing, torn rim, faded ink, cusp)."""

    zone_id: str
    kind: Literal["crossing", "grazing_contact", "torn_boundary", "faded_ink", "cusp"]
    center: tuple[float, float]
    radius: float
    ribbon_ends: list[str]
    confidence: float
    region_id: str | None = None
    notes: str = ""


@dataclass
class ContourFirstResult:
    """Full structured output separating observed boundary/ribbon evidence from inferred continuations."""

    document: DeplumeDocument
    ink: InkExtractionResult
    arcs: list[BoundaryArc] = field(default_factory=list)
    ribbons: list[ContourRibbon] = field(default_factory=list)
    ambiguous_zones: list[AmbiguousZone] = field(default_factory=list)
    img2bez_stats: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Stage 1: Native-resolution subpixel contours + confidence + img2bez parser
# ---------------------------------------------------------------------------


def _sample_alpha_bilinear(alpha: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Sample ``alpha`` at SVG coordinates ``(x, y)`` where pixel centers lie at ``(col + 0.5, row + 0.5)``."""
    if len(pts_xy) == 0:
        return np.empty(0, dtype=np.float64)
    xs = pts_xy[:, 0] - 0.5
    ys = pts_xy[:, 1] - 0.5
    return map_coordinates(alpha, [ys, xs], order=1, mode="constant", cval=0.0)


def _resample_closed_polyline(pts: np.ndarray, step_px: float) -> np.ndarray:
    """Uniformly resample a closed 2D loop ``(N, 2)`` (without duplicate closing vertex)."""
    if len(pts) < 3:
        return pts
    # Drop duplicate last point if closed
    if np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]) < 1e-4:
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    loop = np.vstack([pts, pts[0:1]])
    ds = np.hypot(np.diff(loop[:, 0]), np.diff(loop[:, 1]))
    tot = float(ds.sum())
    if tot < 3.0 * step_px:
        return pts
    s = np.concatenate([[0.0], np.cumsum(ds)])
    n = max(8, int(round(tot / step_px)))
    s_u = np.linspace(0.0, tot, n, endpoint=False)
    px = np.interp(s_u, s, loop[:, 0])
    py = np.interp(s_u, s, loop[:, 1])
    return np.column_stack([px, py])


def _contour_geometry_and_confidence(
    pts: np.ndarray,
    alpha: np.ndarray,
    gmag: np.ndarray,
    g_p95: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize a closed contour to INK-ON-LEFT and compute tangents, inward normals, curvature, confidence."""
    n = len(pts)
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    d = next_p - prev_p
    mag = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-8)
    tans = d / mag[:, None]
    # Candidate inward normal: (-ty, tx)
    n_left = np.column_stack([-tans[:, 1], tans[:, 0]])

    # Guarantee INK-ON-LEFT directly from continuous alpha evidence!
    a_plus = _sample_alpha_bilinear(alpha, pts + 0.65 * n_left)
    a_minus = _sample_alpha_bilinear(alpha, pts - 0.65 * n_left)
    if float(np.mean(a_plus)) < float(np.mean(a_minus)):
        pts = pts[::-1].copy()
        prev_p = np.roll(pts, 1, axis=0)
        next_p = np.roll(pts, -1, axis=0)
        d = next_p - prev_p
        mag = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-8)
        tans = d / mag[:, None]
        n_left = np.column_stack([-tans[:, 1], tans[:, 0]])
        a_plus = _sample_alpha_bilinear(alpha, pts + 0.65 * n_left)
        a_minus = _sample_alpha_bilinear(alpha, pts - 0.65 * n_left)

    # Signed curvature along closed loop
    ang = np.arctan2(tans[:, 1], tans[:, 0])
    d_ang = np.array([wrap_pi(float(ang[(i + 1) % n] - ang[(i - 1) % n])) for i in range(n)], dtype=np.float64)
    ds_local = np.maximum(np.hypot(next_p[:, 0] - prev_p[:, 0], next_p[:, 1] - prev_p[:, 1]), 1e-4)
    curv = d_ang / ds_local

    # Confidence from local ink-vs-paper contrast AND gradient magnitude
    contrast = np.clip(a_plus - a_minus, 0.0, 1.0)
    g_val = _sample_alpha_bilinear(gmag, pts) / max(g_p95, 0.15)
    conf = np.clip(0.65 * contrast + 0.35 * np.clip(g_val, 0.0, 1.0), 0.05, 1.0)
    return pts, tans, n_left, curv, conf


def _extract_raw_closed_contours(
    alpha: np.ndarray,
    cfg: ContourFirstConfig,
) -> tuple[list[np.ndarray], dict[str, Any] | None]:
    """Extract native-resolution subpixel closed contours via marching-squares OR direct img2bez cubics."""
    h, w = alpha.shape
    img2bez_stats: dict[str, Any] | None = None
    raw_loops: list[np.ndarray] = []

    if cfg.frontend == "img2bez":
        if not cfg.img2bez_bin:
            raise ValueError("ContourFirstConfig(frontend='img2bez') requires img2bez_bin path.")
        cubic_contours, outline = extract_img2bez_contours(
            alpha,
            img2bez_bin=cfg.img2bez_bin,
            profile="clean",
            accuracy=0.5,
            grid=0,
        )
        img2bez_stats = {
            "contours": outline.contours,
            "segments": outline.segments,
            "on_curve": outline.on_curve,
            "off_curve": outline.off_curve,
            "smooth_points": outline.smooth_points,
            "direct_vector_parse": True,
        }
        # Evaluate each cubic contour directly into subpixel points (NEVER rasterizing back to a skeleton!)
        for seg_tuples in cubic_contours:
            pts_c: list[np.ndarray] = []
            for p0, c1, c2, p3, is_line in seg_tuples:
                seg = CubicSeg(p0, c1, c2, p3, is_line=is_line)
                chord = abs(p3 - p0)
                n_s = max(2, int(math.ceil(max(chord, abs(c1 - p0) + abs(p3 - c2)) / max(cfg.resample_step_px, 0.6))))
                ts = np.linspace(0.0, 1.0, n_s, endpoint=False)
                zs = seg.points_vec(ts)
                pts_c.append(np.column_stack([zs.real, zs.imag]))
            if pts_c:
                arr = np.vstack(pts_c)
                if len(arr) >= 6:
                    raw_loops.append(arr)
    else:
        # Native-resolution subpixel marching-squares iso-contouring (padded by 1 px so edge strokes close)
        padded = np.pad(alpha, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        contours = find_contours(padded, level=cfg.iso_level)
        for c in contours:
            if len(c) < 6:
                continue
            # Convert padded (row, col) -> exact SVG (x = col - 1 + 0.5, y = row - 1 + 0.5)
            xy = np.column_stack([c[:, 1] - 0.5, c[:, 0] - 0.5])
            raw_loops.append(xy)

    return raw_loops, img2bez_stats


# ---------------------------------------------------------------------------
# Stage 2: Corner (concave reflex vs convex) & Torn-Rim Segmentation
# ---------------------------------------------------------------------------


def _segment_contours_into_arcs(
    raw_loops: list[np.ndarray],
    alpha: np.ndarray,
    missing_regions: Sequence[MissingRegionSpec],
    cfg: ContourFirstConfig,
) -> list[BoundaryArc]:
    """Segment oriented closed contours at concave notches, sharp convex corners, and torn rims."""
    gy, gx = np.gradient(alpha)
    gmag = np.hypot(gx, gy)
    g_nz = gmag[gmag > 0.05]
    g_p95 = float(np.percentile(g_nz, 92)) if len(g_nz) > 20 else 0.35

    miss_polys = [Polygon(r.polygon) for r in missing_regions if len(r.polygon) >= 3]
    miss_bounds = [p.boundary for p in miss_polys]

    arcs: list[BoundaryArc] = []
    arc_id = 0

    for cid, loop_raw in enumerate(raw_loops):
        pts_u = _resample_closed_polyline(loop_raw, cfg.resample_step_px)
        if len(pts_u) < 8:
            continue
        perim = float(np.hypot(np.diff(np.vstack([pts_u, pts_u[0:1]])[:, 0]), np.diff(np.vstack([pts_u, pts_u[0:1]])[:, 1])).sum())
        if perim < cfg.min_contour_length_px:
            continue

        pts, tans, n_in, curv, conf = _contour_geometry_and_confidence(pts_u, alpha, gmag, g_p95)
        n = len(pts)

        # Tag points lying on a missing-region torn boundary rim!
        on_rim = np.zeros(n, dtype=bool)
        if miss_bounds:
            for i in range(n):
                pt = Point(float(pts[i, 0]), float(pts[i, 1]))
                if any(b.distance(pt) <= cfg.torn_rim_tol_px for b in miss_bounds):
                    on_rim[i] = True

        # Multi-scale signed turning angle at each contour point (INK-ON-LEFT: <0 concave notch, >0 convex tip!)
        w_s = min(cfg.corner_window_px, max(2, n // 6))
        w_s2 = min(max(w_s - 1, 2), max(2, n // 8))
        signed_turn = np.zeros(n, dtype=np.float64)
        for i in range(n):
            best_ang = 0.0
            for w_k in (w_s, w_s2):
                v_in = pts[i] - pts[(i - w_k) % n]
                v_out = pts[(i + w_k) % n] - pts[i]
                n1, n2 = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
                if n1 < 1e-4 or n2 < 1e-4:
                    continue
                u1, u2 = v_in / n1, v_out / n2
                cross = float(u1[0] * u2[1] - u1[1] * u2[0])
                dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
                ang_deg = math.degrees(math.atan2(cross, dot))
                if abs(ang_deg) > abs(best_ang):
                    best_ang = ang_deg
            signed_turn[i] = best_ang

        # Collect split indices:
        # 1) Concave reflex corners (crossing / rim-crossing notches: signed_turn <= -concave_corner_deg)
        # 2) Sharp convex corners (terminals / cusps / blunt cut corners: signed_turn >= +convex_corner_deg)
        # 3) Torn-rim transitions
        splits: dict[int, str] = {}

        # Non-maximum suppression over local corner windows
        is_conc = signed_turn <= -cfg.concave_corner_deg
        is_conv = signed_turn >= cfg.convex_corner_deg
        for mask_c, kind_c, sign_c in ((is_conc, "concave", -1.0), (is_conv, "convex", 1.0)):
            idxs = np.where(mask_c)[0]
            if len(idxs) == 0:
                continue
            # Group contiguous circular runs
            runs: list[list[int]] = [[int(idxs[0])]]
            for k in idxs[1:]:
                if int(k) - runs[-1][-1] <= 3:
                    runs[-1].append(int(k))
                else:
                    runs.append([int(k)])
            if len(runs) > 1 and (runs[0][0] + n - runs[-1][-1]) <= 3:
                runs[0] = runs[-1] + runs[0]
                runs.pop()
            for run in runs:
                peak = max(run, key=lambda idx_: sign_c * signed_turn[idx_])
                splits[peak] = kind_c

        if np.any(on_rim) and not np.all(on_rim):
            for i in range(n):
                if on_rim[i] != on_rim[(i - 1) % n]:
                    # Keep concave label if already a concave notch right at rim, otherwise torn_rim
                    splits.setdefault(i, "torn_rim")

        # Merge split indices that are within 2 samples of each other (preferring concave > torn_rim > convex)
        prio = {"concave": 3, "torn_rim": 2, "convex": 1}
        sorted_sp = sorted(splits.keys())
        clean_sp: list[tuple[int, str]] = []
        for idx_s in sorted_sp:
            if clean_sp and (idx_s - clean_sp[-1][0]) <= 2:
                if prio[splits[idx_s]] > prio[clean_sp[-1][1]]:
                    clean_sp[-1] = (idx_s, splits[idx_s])
            else:
                clean_sp.append((idx_s, splits[idx_s]))
        if len(clean_sp) > 1 and (clean_sp[0][0] + n - clean_sp[-1][0]) <= 2:
            if prio[clean_sp[-1][1]] > prio[clean_sp[0][1]]:
                clean_sp[0] = clean_sp[-1]
            clean_sp.pop()

        if len(clean_sp) < 2:
            # Smooth unbroken closed contour (e.g. outer or inner wall of a closed elliptical loop!)
            arcs.append(
                BoundaryArc(
                    arc_id=arc_id,
                    contour_id=cid,
                    pts=pts,
                    tans=tans,
                    n_in=n_in,
                    curvatures=curv,
                    confidence=conf,
                    closed=True,
                    is_torn_rim=bool(np.mean(on_rim) > 0.65),
                )
            )
            arc_id += 1
        else:
            m_sp = len(clean_sp)
            for k in range(m_sp):
                i0, k0 = clean_sp[k]
                i1, k1 = clean_sp[(k + 1) % m_sp]
                if i1 > i0:
                    idxs = list(range(i0, i1 + 1))
                else:
                    idxs = list(range(i0, n)) + list(range(0, i1 + 1))
                if len(idxs) < 3:
                    continue
                sub_pts = pts[idxs]
                sub_rim = on_rim[idxs]
                arcs.append(
                    BoundaryArc(
                        arc_id=arc_id,
                        contour_id=cid,
                        pts=sub_pts,
                        tans=tans[idxs],
                        n_in=n_in[idxs],
                        curvatures=curv[idxs],
                        confidence=conf[idxs],
                        closed=False,
                        is_torn_rim=bool(np.mean(sub_rim) > 0.60),
                        start_corner_kind=k0,
                        end_corner_kind=k1,
                    )
                )
                arc_id += 1

    return arcs


# ---------------------------------------------------------------------------
# Stage 3: Opposed-Boundary Pairing -> Direct Variable-Width Ribbons
# ---------------------------------------------------------------------------


def _pair_opposed_boundary_arcs(
    arcs: list[BoundaryArc],
    alpha: np.ndarray,
    missing_regions: Sequence[MissingRegionSpec],
    cfg: ContourFirstConfig,
) -> list[ContourRibbon]:
    """Pair bilaterally opposed ink-boundary arcs across verified ink interiors (ZERO skeletonization!)."""
    ink_arcs = [a for a in arcs if not a.is_torn_rim and len(a.pts) >= 3]
    if not ink_arcs:
        return []

    # Build global sample table across all non-rim ink arcs
    arc_lookup = {a.arc_id: a for a in ink_arcs}
    pts_list = []
    tans_list = []
    nins_list = []
    aid_list = []
    lidx_list = []
    for a in ink_arcs:
        m = len(a.pts)
        pts_list.append(a.pts)
        tans_list.append(a.tans)
        nins_list.append(a.n_in)
        aid_list.append(np.full(m, a.arc_id, dtype=np.int32))
        lidx_list.append(np.arange(m, dtype=np.int32))

    all_pts = np.vstack(pts_list)
    all_tans = np.vstack(tans_list)
    all_nins = np.vstack(nins_list)
    all_aids = np.concatenate(aid_list)
    all_lidx = np.concatenate(lidx_list)
    total_pts = len(all_pts)
    tree = cKDTree(all_pts)

    # For each sample i, find its best valid opposed boundary partner across verified ink!
    best_partner = np.full(total_pts, -1, dtype=np.int32)
    best_dist = np.full(total_pts, 1e9, dtype=np.float64)

    # Batch neighbor query within max_stroke_width_px
    nbr_lists = tree.query_ball_point(all_pts, r=cfg.max_stroke_width_px)

    for i in range(total_pts):
        nbrs = nbr_lists[i]
        if len(nbrs) <= 1:
            continue
        nbr_arr = np.asarray(nbrs, dtype=np.int32)
        pi = all_pts[i]
        ti = all_tans[i]
        ni = all_nins[i]
        ai = int(all_aids[i])
        li = int(all_lidx[i])

        # Exclude self and nearby points on the exact same arc
        diff_arc = all_aids[nbr_arr] != ai
        if arc_lookup[ai].closed:
            arc_len_n = len(arc_lookup[ai].pts)
            d_circ = np.minimum(np.abs(all_lidx[nbr_arr] - li), arc_len_n - np.abs(all_lidx[nbr_arr] - li))
            valid_id = diff_arc | (d_circ >= 6)
        else:
            valid_id = diff_arc | (np.abs(all_lidx[nbr_arr] - li) >= 6)
        cand = nbr_arr[valid_id]
        if len(cand) == 0:
            continue

        # 1. Opposed contour orientation (t_i . t_j <= min_opposed_dot)
        dots_t = all_tans[cand] @ ti
        m_opp = dots_t <= cfg.min_opposed_dot
        cand = cand[m_opp]
        if len(cand) == 0:
            continue

        # 2. Bilaterally facing inward normals across ink!
        vecs = all_pts[cand] - pi
        ds = np.hypot(vecs[:, 0], vecs[:, 1])
        m_d = ds >= 0.45
        cand, vecs, ds = cand[m_d], vecs[m_d], ds[m_d]
        if len(cand) == 0:
            continue
        u = vecs / ds[:, None]
        dot_in_i = u @ ni
        dot_in_j = -np.sum(u * all_nins[cand], axis=1)
        m_face = (dot_in_i >= cfg.min_inward_dot) & (dot_in_j >= cfg.min_inward_dot)
        cand, vecs, ds, dot_in_i, dot_in_j = cand[m_face], vecs[m_face], ds[m_face], dot_in_i[m_face], dot_in_j[m_face]
        if len(cand) == 0:
            continue

        # Rank valid candidates by nearest normal-aligned distance (prevents wide jumps across crossings!)
        scores = ds * (1.0 + 0.42 * (1.0 - dot_in_i) + 0.42 * (1.0 - dot_in_j))
        order = np.argsort(scores)

        # Verify ink interior on top candidates (never jump across white space between parallel hairlines!)
        for idx_o in order[:5]:
            j = int(cand[idx_o])
            d_ij = float(ds[idx_o])
            pj = all_pts[j]
            if d_ij <= 2.4:
                probes = np.array([0.5 * (pi + pj)], dtype=np.float64)
            elif d_ij <= 8.0:
                probes = np.array([pi + 0.25 * (pj - pi), pi + 0.50 * (pj - pi), pi + 0.75 * (pj - pi)], dtype=np.float64)
            else:
                probes = np.array(
                    [pi + f * (pj - pi) for f in (0.18, 0.35, 0.50, 0.65, 0.82)], dtype=np.float64
                )
            a_vals = _sample_alpha_bilinear(alpha, probes)
            if float(np.min(a_vals)) >= cfg.min_interior_alpha:
                best_partner[i] = j
                best_dist[i] = d_ij
                break

    # Bilateral mutual-consistency filter (rejects unilateral false pairings inside crossing cores!)
    mutual = np.full(total_pts, -1, dtype=np.int32)
    for i in range(total_pts):
        j = int(best_partner[i])
        if j < 0:
            continue
        back = int(best_partner[j])
        if back < 0:
            continue
        if all_aids[back] == all_aids[i]:
            d_back = float(np.hypot(all_pts[back, 0] - all_pts[i, 0], all_pts[back, 1] - all_pts[i, 1]))
            if d_back <= max(4.5, 0.65 * float(best_dist[i])):
                mutual[i] = j

    # Build index offsets per arc to slice contiguous paired ribbon runs cleanly
    arc_offsets: dict[int, int] = {}
    off = 0
    for a in ink_arcs:
        arc_offsets[a.arc_id] = off
        off += len(a.pts)

    miss_polys = [(r.id, Polygon(r.polygon)) for r in missing_regions if len(r.polygon) >= 3]
    rim_arcs = [a for a in arcs if a.is_torn_rim]
    rim_pts = np.vstack([a.pts for a in rim_arcs]) if rim_arcs else np.empty((0, 2), dtype=np.float64)
    rim_tree = cKDTree(rim_pts) if len(rim_pts) > 0 else None

    def _check_torn_end(p_l: np.ndarray, p_r: np.ndarray, end_corner_l: str, end_corner_r: str) -> tuple[bool, str | None]:
        mid = 0.5 * (p_l + p_r)
        # Check explicit missing_regions polygons first
        for rid, poly in miss_polys:
            if (
                poly.boundary.distance(Point(float(mid[0]), float(mid[1]))) <= cfg.torn_rim_tol_px + 2.0
                or poly.boundary.distance(Point(float(p_l[0]), float(p_l[1]))) <= cfg.torn_rim_tol_px + 1.5
                or poly.boundary.distance(Point(float(p_r[0]), float(p_r[1]))) <= cfg.torn_rim_tol_px + 1.5
            ):
                return True, rid
        if end_corner_l == "torn_rim" or end_corner_r == "torn_rim":
            return True, miss_polys[0][0] if miss_polys else "torn_rim"
        if rim_tree is not None:
            dl, _ = rim_tree.query(p_l)
            dr, _ = rim_tree.query(p_r)
            if min(float(dl), float(dr)) <= cfg.torn_rim_tol_px + 1.5:
                return True, miss_polys[0][0] if miss_polys else "torn_rim"
        return False, None

    ribbons: list[ContourRibbon] = []
    used_arc_pairs: set[tuple[int, int, int, int]] = set()
    r_counter = 0

    for a in ink_arcs:
        m = len(a.pts)
        o_a = arc_offsets[a.arc_id]
        partners = mutual[o_a : o_a + m]

        # Extract maximal contiguous runs matched to the SAME partner arc b without sudden width jumps
        runs: list[tuple[int, list[int], list[int]]] = []
        i = 0
        while i < m:
            if partners[i] < 0:
                i += 1
                continue
            b_id = int(all_aids[partners[i]])
            idx_a = [i]
            idx_b = [int(all_lidx[partners[i]])]
            prev_w = float(best_dist[o_a + i])
            j = i + 1
            gap = 0
            while j < m:
                pj = int(partners[j])
                if pj >= 0 and int(all_aids[pj]) == b_id:
                    w_now = float(best_dist[o_a + j])
                    # Split if width jumps discontinuously (entering an opaque crossing bulge!)
                    if abs(w_now - prev_w) > max(4.2, 0.55 * max(prev_w, 2.0)):
                        break
                    idx_a.append(j)
                    idx_b.append(int(all_lidx[pj]))
                    prev_w = w_now
                    gap = 0
                    j += 1
                elif gap < 2 and j + 1 < m and partners[j + 1] >= 0 and int(all_aids[partners[j + 1]]) == b_id:
                    # Bridge tiny 1-2 px sampling hiccup smoothly
                    gap += 1
                    j += 1
                else:
                    break
            if len(idx_a) >= 3:
                runs.append((b_id, idx_a, idx_b))
            i = j

        for b_id, idx_a, idx_b in runs:
            # Canonical deduplication key for symmetric pair (a, b) vs (b, a)
            # (Allow self-paired single arc runs if a.arc_id == b_id, deduplicating by mid-index order)
            if a.arc_id > b_id:
                continue
            if a.arc_id == b_id and idx_a[0] > idx_b[-1]:
                continue
            b_arc = arc_lookup[b_id]
            sig = (a.arc_id, b_id, idx_a[0] // 5, idx_b[-1] // 5)
            if sig in used_arc_pairs:
                continue
            used_arc_pairs.add(sig)

            l_pts = a.pts[idx_a]
            r_pts = b_arc.pts[idx_b]
            spine = 0.5 * (l_pts + r_pts)
            # Check if this ribbon closes seamlessly around a pure closed loop
            is_closed_loop = bool(
                a.closed
                and b_arc.closed
                and a.arc_id != b_id
                and len(idx_a) >= int(0.82 * len(a.pts))
                and float(np.hypot(spine[-1, 0] - spine[0, 0], spine[-1, 1] - spine[0, 1])) <= max(10.0, 2.5 * float(np.median(np.hypot(l_pts[:, 0] - r_pts[:, 0], l_pts[:, 1] - r_pts[:, 1]))))
            )

            L_sp = float(np.hypot(np.diff(spine[:, 0]), np.diff(spine[:, 1])).sum())
            if L_sp < cfg.min_ribbon_length_px:
                continue

            # Project left_pts and right_pts onto centreline normal for EXACT asymmetric (wl, wr)!
            dxy = np.gradient(spine, axis=0)
            mag = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-6)
            # Centreline left normal: (-dy, dx)/mag (matches stroke.py convention!)
            nx = -dxy[:, 1] / mag
            ny = dxy[:, 0] / mag
            # Check which side of spine is +N_L vs -N_L
            proj_l = (l_pts[:, 0] - spine[:, 0]) * nx + (l_pts[:, 1] - spine[:, 1]) * ny
            if float(np.mean(proj_l)) < 0.0:
                # Flip left/right contour labels so left_pts sits on +N_L and right_pts sits on -N_L!
                l_pts, r_pts = r_pts, l_pts
                wl = np.maximum(0.32, (l_pts[:, 0] - spine[:, 0]) * nx + (l_pts[:, 1] - spine[:, 1]) * ny)
                wr = np.maximum(0.32, -((r_pts[:, 0] - spine[:, 0]) * nx + (r_pts[:, 1] - spine[:, 1]) * ny))
            else:
                wl = np.maximum(0.32, proj_l)
                wr = np.maximum(0.32, -((r_pts[:, 0] - spine[:, 0]) * nx + (r_pts[:, 1] - spine[:, 1]) * ny))

            conf_r = np.minimum(a.confidence[idx_a], b_arc.confidence[idx_b])

            s_torn, s_reg = (False, None) if is_closed_loop else _check_torn_end(
                l_pts[0], r_pts[0], a.start_corner_kind if idx_a[0] <= 2 else "smooth", b_arc.end_corner_kind if idx_b[0] >= len(b_arc.pts) - 3 else "smooth"
            )
            e_torn, e_reg = (False, None) if is_closed_loop else _check_torn_end(
                l_pts[-1], r_pts[-1], a.end_corner_kind if idx_a[-1] >= len(a.pts) - 3 else "smooth", b_arc.start_corner_kind if idx_b[-1] <= 2 else "smooth"
            )

            ribbons.append(
                ContourRibbon(
                    ribbon_id=f"r{r_counter:04d}",
                    left_arc_id=a.arc_id,
                    right_arc_id=b_id,
                    left_pts=l_pts.copy(),
                    right_pts=r_pts.copy(),
                    spine_pts=spine.copy(),
                    wl=wl.copy(),
                    wr=wr.copy(),
                    confidence=conf_r.copy(),
                    closed=is_closed_loop,
                    start_is_torn_rim=s_torn,
                    end_is_torn_rim=e_torn,
                    start_torn_region=s_reg,
                    end_torn_region=e_reg,
                )
            )
            r_counter += 1

    return ribbons


# ---------------------------------------------------------------------------
# Stage 4: Explicit Ambiguous Zones & Global Continuation Graph
# ---------------------------------------------------------------------------


@dataclass
class _RibbonEndState:
    arm_id: str
    ribbon: ContourRibbon
    end: Literal["start", "end"]
    point: np.ndarray  # (2,)
    tangent_out: np.ndarray  # (2,) unit vector pointing AWAY from zone (along surviving ribbon)
    tangent_in: np.ndarray  # (2,) unit vector pointing INTO zone (continuing off ribbon end)
    curvature_in: float  # signed curvature when traversing INTO zone
    wl: float
    wr: float
    width_slope: float
    confidence: float
    is_torn_rim: bool
    torn_region: str | None
    tail_pts: np.ndarray  # up to 80 px of surviving spine points ordered away from end


def _measure_ribbon_end(r: ContourRibbon, end: Literal["start", "end"]) -> _RibbonEndState:
    pts = r.spine_pts if end == "start" else r.spine_pts[::-1]
    wl = r.wl if end == "start" else r.wr[::-1]
    wr = r.wr if end == "start" else r.wl[::-1]
    conf = r.confidence if end == "start" else r.confidence[::-1]
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])

    win = (s >= min(2.0, 0.15 * tot)) & (s <= min(tot, 28.0))
    w_idx = np.where(win)[0]
    if len(w_idx) < 4:
        w_idx = np.arange(0, min(len(pts), 8))
    wp = pts[w_idx]
    ws = s[w_idx] - s[w_idx[0]]
    ww = wl[w_idx] + wr[w_idx]

    if len(wp) >= 5 and float(ws[-1]) > 3.5:
        cx = np.polyfit(ws, wp[:, 0], 2)
        cy = np.polyfit(ws, wp[:, 1], 2)
        tx_a, ty_a = float(cx[1]), float(cy[1])
        ax, ay = float(2.0 * cx[0]), float(2.0 * cy[0])
        sp = max(math.hypot(tx_a, ty_a), 1e-8)
        t_out = np.array([tx_a / sp, ty_a / sp], dtype=np.float64)
        kappa_in = -(tx_a * ay - ty_a * ax) / (sp**3)
    else:
        v = wp[-1] - wp[0]
        sp = max(float(np.linalg.norm(v)), 1e-8)
        t_out = v / sp
        kappa_in = 0.0

    w_slope = float(np.polyfit(ws, ww, 1)[0]) if len(ws) >= 3 and float(ws[-1]) > 2.0 else 0.0
    tail_idx = np.where(s <= min(tot, 80.0))[0]
    if len(tail_idx) < 3:
        tail_idx = np.arange(0, len(pts))

    return _RibbonEndState(
        arm_id=f"{r.ribbon_id}:{end}",
        ribbon=r,
        end=end,
        point=pts[0].copy(),
        tangent_out=t_out,
        tangent_in=-t_out,
        curvature_in=float(np.clip(kappa_in, -0.15, 0.15)),
        wl=float(np.median(wl[w_idx])),
        wr=float(np.median(wr[w_idx])),
        width_slope=float(np.clip(-w_slope, -0.6, 0.6)),
        confidence=float(np.median(conf[: min(6, len(conf))])),
        is_torn_rim=r.start_is_torn_rim if end == "start" else r.end_is_torn_rim,
        torn_region=r.start_torn_region if end == "start" else r.end_torn_region,
        tail_pts=pts[tail_idx].copy(),
    )


def _fit_shared_arc_rms(tail_a: np.ndarray, tail_b: np.ndarray) -> float:
    """Shared circle/line RMS residual across both surviving ribbon tails."""
    sa = tail_a[np.linspace(0, len(tail_a) - 1, min(10, len(tail_a))).astype(int)]
    sb = tail_b[np.linspace(0, len(tail_b) - 1, min(10, len(tail_b))).astype(int)]
    comb = np.vstack([sa[::-1], sb])
    if len(comb) < 4:
        return 0.0
    mean = comb.mean(axis=0)
    q = comb - mean
    cov = np.cov(q.T)
    ev, _ = np.linalg.eigh(cov)
    line_rms = float(math.sqrt(max(float(ev[0]), 0.0)))
    x, y = q[:, 0], q[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = 0.5 * sol[0], 0.5 * sol[1]
        r2 = sol[2] + cx * cx + cy * cy
        if r2 > 4.0:
            rad = math.sqrt(float(r2))
            if rad < 4000.0:
                circ_rms = float(math.sqrt(float(np.mean((np.hypot(x - cx, y - cy) - rad) ** 2))))
                return min(line_rms, circ_rms)
    except np.linalg.LinAlgError:
        pass
    return line_rms


def _global_ribbon_pair_cost(
    a: _RibbonEndState,
    b: _RibbonEndState,
    alpha: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Global-trajectory continuation cost between two ribbon ends across an opaque crossing/gap.

    Returns ``(total, tangent_cost, collinearity_arc_cost, curvature_cost, width_cost)``.
    """
    pa, pb = a.point, b.point
    chord = pb - pa
    dist = max(float(np.linalg.norm(chord)), 1e-4)
    u_ch = chord / dist

    # 1. Tangent pass-through alignment (+tangent_in of a aligns with +tangent_out of b!)
    dot_t = float(np.clip(np.dot(a.tangent_in, b.tangent_out), -1.0, 1.0))
    d_tan = math.acos(dot_t)
    c_tan = 2.6 * (d_tan**2)

    # 2. Co-circularity + collinearity across the crossing/gap core
    ang_c = math.atan2(u_ch[1], u_ch[0])
    ang_a = math.atan2(a.tangent_in[1], a.tangent_in[0])
    ang_b = math.atan2(b.tangent_out[1], b.tangent_out[0])
    alpha_a = wrap_pi(ang_c - ang_a)
    alpha_b = wrap_pi(ang_b - ang_c)
    cocirc = abs(wrap_pi(alpha_a - alpha_b))
    bend = 0.5 * (abs(alpha_a) + abs(alpha_b))
    c_col = 2.2 * (cocirc**2) + 1.5 * (bend**2)

    # 3. Global surviving-tail shared arc/circle fit residual
    rms = _fit_shared_arc_rms(a.tail_pts, b.tail_pts)
    span_ref = max(dist, 22.0)
    c_arc = min(14.0 * ((rms / span_ref) ** 2), 4.5)

    # 4. Curvature continuity across both surviving sides
    dk = abs(a.curvature_in + b.curvature_in) * max(dist, 14.0)
    c_curv = 0.55 * min(dk**2, 4.0)

    # 5. Asymmetric width continuity (preserves thick-vs-hairline & broad-nib left/right sides!)
    wa = a.wl + a.wr
    wb = b.wl + b.wr
    log_w = math.log((wa + 0.4) / (wb + 0.4))
    # Also check left/right alignment (when going a->b, a's left side matches b's right side because b reverses!)
    asym_a = (a.wl - a.wr) / max(wa, 1.0)
    asym_b = (b.wr - b.wl) / max(wb, 1.0)
    c_width = 2.5 * (log_w**2) + 0.6 * ((asym_a - asym_b) ** 2)

    # 6. Negative-evidence empty-paper check: penalize bridging through bright white paper outside faded ink!
    c_neg = 0.0
    if dist > 4.0:
        probes = np.array([pa + f * chord for f in (0.25, 0.50, 0.75)], dtype=np.float64)
        a_mid = _sample_alpha_bilinear(alpha, probes)
        min_a = float(np.min(a_mid))
        if min_a < 0.15:
            # Allow modest bridging if BOTH ends are faded ink; otherwise penalize empty paper heavily!
            faded_both = (a.confidence < 0.52) and (b.confidence < 0.52)
            c_neg = (1.2 if faded_both else 4.5) * ((0.15 - min_a) / 0.15)

    total = c_tan + c_col + c_arc + c_curv + c_width + c_neg
    return float(total), float(c_tan), float(c_col + c_arc), float(c_curv), float(c_width)


def _solve_zone_matchings(
    arms_st: list[_RibbonEndState],
    alpha: np.ndarray,
    cfg: ContourFirstConfig,
) -> tuple[list[CrossingHypothesis], float, bool]:
    """Enumerate top-K continuation hypotheses for one ambiguous ink zone."""
    k = len(arms_st)
    pcosts: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    for i in range(k):
        for j in range(i + 1, k):
            # Disallow pairing a ribbon directly back to its own opposite end at the same junction unless long loop
            if arms_st[i].ribbon.ribbon_id == arms_st[j].ribbon.ribbon_id and arms_st[i].ribbon.length < 28.0:
                pcosts[(i, j)] = (25.0, 10.0, 10.0, 2.5, 2.5)
            else:
                pcosts[(i, j)] = _global_ribbon_pair_cost(arms_st[i], arms_st[j], alpha)

    matchings: list[tuple[list[tuple[int, int]], list[int]]] = []
    if k <= 8:
        def bt(rem: list[int], pairs: list[tuple[int, int]], unp: list[int]) -> None:
            if not rem:
                matchings.append((list(pairs), list(unp)))
                return
            first = rem[0]
            rest = rem[1:]
            for idx, partner in enumerate(rest):
                if pcosts[(first, partner)][0] < 2.4 * cfg.unpaired_penalty:
                    pairs.append((first, partner))
                    bt(rest[:idx] + rest[idx + 1 :], pairs, unp)
                    pairs.pop()
            unp.append(first)
            bt(rest, pairs, unp)
            unp.pop()

        bt(list(range(k)), [], [])
    else:
        used: set[int] = set()
        gp: list[tuple[int, int]] = []
        for (i, j), c in sorted(pcosts.items(), key=lambda kv: kv[1][0]):
            if i not in used and j not in used and c[0] < 2.0 * cfg.unpaired_penalty:
                gp.append((i, j))
                used.add(i)
                used.add(j)
        unp = [i for i in range(k) if i not in used]
        matchings.append((gp, unp))
        for p_idx in range(min(len(gp), 5)):
            for q_idx in range(p_idx + 1, min(len(gp), 6)):
                a1, b1 = gp[p_idx]
                a2, b2 = gp[q_idx]
                base = [p for idx_, p in enumerate(gp) if idx_ not in (p_idx, q_idx)]
                matchings.append((base + [(min(a1, a2), max(a1, a2)), (min(b1, b2), max(b1, b2))], unp))
                matchings.append((base + [(min(a1, b2), max(a1, b2)), (min(b1, a2), max(b1, a2))], unp))

    scored = []
    for pairs, unp in matchings:
        tot = len(unp) * cfg.unpaired_penalty
        tc = cc = kc = wc = 0.0
        for i, j in pairs:
            c_tot, c_t, c_c, c_k, c_w = pcosts[(min(i, j), max(i, j))]
            tot += c_tot
            tc += c_t
            cc += c_c
            kc += c_k
            wc += c_w
        scored.append((tot, tc, cc, kc, wc, pairs, unp))

    scored.sort(key=lambda x: x[0])
    top = scored[:6]
    min_e = top[0][0]
    ws = [math.exp(-(s[0] - min_e) / max(cfg.softmax_temp, 0.1)) for s in top]
    z = sum(ws)
    probs = [w / max(z, 1e-12) for w in ws]

    hyps: list[CrossingHypothesis] = []
    for rank, (item, prob) in enumerate(zip(top[:4], probs[:4])):
        tot, tc, cc, kc, wc, pairs, unp = item
        if not unp and len(pairs) >= 2:
            lbl = "pass_through" if rank == 0 else f"alt_crossing_{rank}"
        elif len(unp) == 1 and len(pairs) == 1:
            lbl = "t_abutment"
        elif not pairs:
            lbl = "all_terminate"
        else:
            lbl = f"partial_match_{rank}"
        hyps.append(
            CrossingHypothesis(
                label=lbl,
                pairs=[(arms_st[i].arm_id, arms_st[j].arm_id) for i, j in pairs],
                unpaired=[arms_st[i].arm_id for i in unp],
                total_cost=round(tot, 4),
                tangent_cost=round(tc, 4),
                collinearity_cost=round(cc, 4),
                curvature_cost=round(kc, 4),
                width_cost=round(wc, 4),
                probability=round(prob, 4),
            )
        )

    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(len(probs)) if len(probs) > 1 else 0.0
    p0 = probs[0]
    p1 = probs[1] if len(probs) > 1 else 0.0
    ambiguous = bool(p0 < cfg.ambiguity_prob_thresh or (p0 - p1) < cfg.ambiguity_gap_thresh)
    return hyps, float(ent), ambiguous


# ---------------------------------------------------------------------------
# Stage 5: Joint Variable-Width Spline Fitting (with Legitimate Cusp Retention!)
# ---------------------------------------------------------------------------


def _fit_piecewise_hobby_with_cusps(
    pts: np.ndarray,
    left_obs: np.ndarray,
    right_obs: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    cusp_indices: list[int],
    *,
    closed: bool = False,
    tol_px: float = 1.25,
) -> tuple[list[KnotSpec], list[WidthSample]]:
    """Fit piecewise Hobby G2 knots (retaining sharp point_type='corner' at cusps) jointly with asymmetric (wl, wr)."""
    if len(pts) < 2:
        return [], []

    # Remove near-duplicate points while preserving cusp indices
    cusp_set = set(cusp_indices)
    keep_idx = [0]
    for i in range(1, len(pts)):
        d = float(np.hypot(pts[i, 0] - pts[keep_idx[-1], 0], pts[i, 1] - pts[keep_idx[-1], 1]))
        if d > 0.25 or i in cusp_set or i == len(pts) - 1:
            keep_idx.append(i)
    if len(keep_idx) < 2:
        return [], []

    old_to_new = {old: new for new, old in enumerate(keep_idx)}
    new_cusps = sorted({old_to_new[c] for c in cusp_set if c in old_to_new and 0 < old_to_new[c] < len(keep_idx) - 1})

    pts = pts[keep_idx]
    wl = wl[keep_idx]
    wr = wr[keep_idx]
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot < 1e-4:
        return [], []

    # Smooth gently ONLY within smooth spans (NEVER blur across legitimate cusps!)
    from scipy.ndimage import gaussian_filter1d

    pts_s = pts.copy()
    wl_s = wl.copy()
    wr_s = wr.copy()
    spans = [0] + new_cusps + [len(pts) - 1]
    for sp_i in range(len(spans) - 1):
        a_i, b_i = spans[sp_i], spans[sp_i + 1]
        if b_i - a_i >= 6:
            mode = "wrap" if (closed and not new_cusps) else "nearest"
            pts_s[a_i : b_i + 1, 0] = gaussian_filter1d(pts[a_i : b_i + 1, 0], 1.1, mode=mode)
            pts_s[a_i : b_i + 1, 1] = gaussian_filter1d(pts[a_i : b_i + 1, 1], 1.1, mode=mode)
            if not (closed and not new_cusps):
                pts_s[a_i] = pts[a_i]
                pts_s[b_i] = pts[b_i]
            wl_s[a_i : b_i + 1] = gaussian_filter1d(wl[a_i : b_i + 1], 1.3, mode=mode)
            wr_s[a_i : b_i + 1] = gaussian_filter1d(wr[a_i : b_i + 1], 1.3, mode=mode)

    if closed and not new_cusps:
        n_k = int(np.clip(round(tot / 24.0), 6, 18))
        s_k = np.linspace(0.0, tot, n_k, endpoint=False)
        kx = np.interp(s_k, s, pts_s[:, 0])
        ky = np.interp(s_k, s, pts_s[:, 1])
        kwl = np.interp(s_k, s, wl_s)
        kwr = np.interp(s_k, s, wr_s)
        knots = [
            KnotSpec(x=round(float(x), 2), y=round(float(y), 2), pressure=round(float(l + r), 3))
            for x, y, l, r in zip(kx, ky, kwl, kwr)
        ]
    else:
        # Fit RDP + iterative Hobby refinement independently on each smooth span between cusps!
        idx_all: list[int] = []
        for sp_i in range(len(spans) - 1):
            a_i, b_i = spans[sp_i], spans[sp_i + 1]
            sub = pts_s[a_i : b_i + 1]
            sub_tot = float(s[b_i] - s[a_i])
            eps = max(1.5, tol_px * 1.8)
            loc = _rdp_indices(sub, eps)
            if len(loc) == 2 and sub_tot > 22.0:
                loc = [0, len(sub) // 2, len(sub) - 1]
            for _ in range(5):
                if len(loc) >= 18:
                    break
                ck = [KnotSpec(x=float(sub[k, 0]), y=float(sub[k, 1])) for k in loc]
                segs = solve_hobby_spline(ck, closed=False)
                if len(segs) != len(loc) - 1:
                    break
                worst_e = 0.0
                worst_in = -1
                for si, seg in enumerate(segs):
                    i0, i1 = loc[si], loc[si + 1]
                    if i1 - i0 < 4:
                        continue
                    part = sub[i0 : i1 + 1]
                    fitted = seg.points_vec(np.linspace(0.0, 1.0, len(part)))
                    errs = np.hypot(part[:, 0] - fitted.real, part[:, 1] - fitted.imag)
                    rmax = int(np.argmax(errs))
                    if float(errs[rmax]) > worst_e:
                        worst_e = float(errs[rmax])
                        worst_in = i0 + rmax
                if worst_e <= tol_px or worst_in <= 0 or worst_in in loc:
                    break
                loc = sorted(set(loc + [worst_in]))
            glob_loc = [a_i + k for k in loc]
            if idx_all:
                idx_all.extend(glob_loc[1:])
            else:
                idx_all.extend(glob_loc)

        cusp_new_set = set(new_cusps)
        knots = [
            KnotSpec(
                x=round(float(pts_s[i, 0]), 2),
                y=round(float(pts_s[i, 1]), 2),
                pressure=round(float(wl_s[i] + wr_s[i]), 3),
                point_type="corner" if i in cusp_new_set else "smooth",
            )
            for i in idx_all
        ]

    # Jointly project observed left/right boundaries onto the fitted Hobby spine normal!
    segs_fit = solve_hobby_spline(knots, closed=(closed and not new_cusps))
    n_w = int(np.clip(round(tot / 18.0) + 1, 5, 64))
    u_w = np.linspace(0.0, 1.0, n_w)
    s_w = u_w * tot
    wl_w = np.maximum(0.32, np.interp(s_w, s, wl_s))
    wr_w = np.maximum(0.32, np.interp(s_w, s, wr_s))

    if segs_fit and len(left_obs) >= 4 and len(right_obs) >= 4:
        zs_f, tans_f, s_f = sample_spine_uniform(segs_fit, n_samples=max(n_w * 3, 24))
        tot_f = max(float(s_f[-1]), 1e-4)
        f_xy = np.column_stack([zs_f.real, zs_f.imag])
        # Normal N_L = (-ty, tx)
        f_n = np.column_stack([-tans_f.imag, tans_f.real])
        tree_l = cKDTree(left_obs)
        tree_r = cKDTree(right_obs)
        for k_i, u_val in enumerate(u_w):
            fi = int(np.clip(round(u_val * (len(f_xy) - 1)), 0, len(f_xy) - 1))
            fp = f_xy[fi]
            fn = f_n[fi]
            dl, il = tree_l.query(fp)
            dr, ir = tree_r.query(fp)
            # Only refine from direct boundary observation where the spine sits near observed contours
            # (never distort width inside inferred crossing bridges!)
            base_l, base_r = float(wl_w[k_i]), float(wr_w[k_i])
            if float(dl) <= max(base_l * 1.45 + 1.5, 4.5):
                pl_proj = float(np.dot(left_obs[il] - fp, fn))
                if 0.30 <= pl_proj <= base_l * 1.45 + 1.5:
                    wl_w[k_i] = 0.55 * pl_proj + 0.45 * base_l
            if float(dr) <= max(base_r * 1.45 + 1.5, 4.5):
                pr_proj = float(-np.dot(right_obs[ir] - fp, fn))
                if 0.30 <= pr_proj <= base_r * 1.45 + 1.5:
                    wr_w[k_i] = 0.55 * pr_proj + 0.45 * base_r

    if closed and not new_cusps:
        avg_l = 0.5 * (wl_w[0] + wl_w[-1])
        avg_r = 0.5 * (wr_w[0] + wr_w[-1])
        wl_w[0] = wl_w[-1] = avg_l
        wr_w[0] = wr_w[-1] = avg_r

    width_profile = [
        WidthSample(u=round(float(u), 4), wl=round(float(l), 3), wr=round(float(r), 3))
        for u, l, r in zip(u_w, wl_w, wr_w)
    ]
    return knots, width_profile


def _infer_cf_terminal(widths: np.ndarray, at_start: bool, is_torn: bool, length_px: float) -> TerminalSpec:
    if is_torn or len(widths) < 4:
        return TerminalSpec(kind="round")
    tip = float(widths[0] if at_start else widths[-1])
    inner = float(np.median(widths[: min(8, len(widths))] if at_start else widths[max(0, len(widths) - 8) :]))
    if tip < 1.3 or tip < 0.65 * inner:
        taper_frac = min(0.06, 12.0 / max(length_px, 1.0))
        return TerminalSpec(kind="taper", tip_radius=max(0.28, tip * 0.45), taper_fraction=round(taper_frac, 4))
    return TerminalSpec(kind="round")


def _hermite_bridge_xy(p0: np.ndarray, t0: np.ndarray, p1: np.ndarray, t1: np.ndarray, n_pts: int = 8) -> np.ndarray:
    chord = float(np.linalg.norm(p1 - p0))
    if chord < 1e-4:
        return np.vstack([p0, p1])
    h = min(chord * 0.36, 18.0)
    seg = CubicSeg(
        complex(p0[0], p0[1]),
        complex(p0[0] + t0[0] * h, p0[1] + t0[1] * h),
        complex(p1[0] - t1[0] * h, p1[1] - t1[1] * h),
        complex(p1[0], p1[1]),
    )
    zs = seg.points_vec(np.linspace(0.0, 1.0, max(4, n_pts)))
    return np.column_stack([zs.real, zs.imag])


def recover_contour_first_from_alpha(
    alpha: np.ndarray,
    *,
    name: str = "recovered_cf",
    cfg: ContourFirstConfig | None = None,
    missing_regions: Sequence[MissingRegionSpec] | None = None,
    ink_result: InkExtractionResult | None = None,
) -> ContourFirstResult:
    """Recover editable variable-width strokes directly from opposed subpixel ink boundaries."""
    cfg = cfg or ContourFirstConfig()
    regions = list(missing_regions or [])
    h, w = alpha.shape

    if ink_result is None:
        ink_result = InkExtractionResult(
            alpha=alpha,
            mask=alpha >= cfg.iso_level,
            bg_estimate=np.ones_like(alpha),
            width=w,
            height=h,
            method="direct_alpha",
        )

    # 1. Extract subpixel closed contours (native resolution marching-squares OR direct img2bez cubics)
    raw_loops, img2bez_stats = _extract_raw_closed_contours(alpha, cfg)

    # 2. Segment contours at concave crossing notches, sharp convex corners, and torn-rim contacts
    arcs = _segment_contours_into_arcs(raw_loops, alpha, regions, cfg)

    # 3. Pair bilaterally opposed boundary arcs directly into variable-width ribbons
    ribbons = _pair_opposed_boundary_arcs(arcs, alpha, regions, cfg)

    # 4. Build explicit ambiguous zones over open ribbon ends (keeping torn-rim ends strictly open!)
    open_ribbons = [r for r in ribbons if not r.closed]
    closed_ribbons = [r for r in ribbons if r.closed]
    ribbon_map = {r.ribbon_id: r for r in ribbons}

    end_states: list[_RibbonEndState] = []
    for r in open_ribbons:
        end_states.append(_measure_ribbon_end(r, "start"))
        end_states.append(_measure_ribbon_end(r, "end"))

    ambiguous_zones: list[AmbiguousZone] = []
    torn_ends = [e for e in end_states if e.is_torn_rim]
    interior_ends = [e for e in end_states if not e.is_torn_rim]

    z_counter = 0
    for te in torn_ends:
        ambiguous_zones.append(
            AmbiguousZone(
                zone_id=f"z{z_counter:03d}",
                kind="torn_boundary",
                center=(round(float(te.point[0]), 2), round(float(te.point[1]), 2)),
                radius=round(max(2.0, 0.6 * (te.wl + te.wr)), 2),
                ribbon_ends=[te.arm_id],
                confidence=round(te.confidence, 3),
                region_id=te.torn_region,
                notes="Observed ribbon truncated at torn boundary rim; kept strictly open for downstream completion.",
            )
        )
        z_counter += 1

    # Cluster interior ribbon ends connected across ink (or close faded-ink break)
    G = nx.Graph()
    for idx in range(len(interior_ends)):
        G.add_node(idx)

    for i in range(len(interior_ends)):
        ei = interior_ends[i]
        wi = ei.wl + ei.wr
        for j in range(i + 1, len(interior_ends)):
            ej = interior_ends[j]
            if ei.ribbon.ribbon_id == ej.ribbon.ribbon_id and ei.ribbon.length < 24.0:
                continue
            wj = ej.wl + ej.wr
            d = float(np.hypot(ei.point[0] - ej.point[0], ei.point[1] - ej.point[1]))
            # Side-by-side parallel thin arms pointing the same direction belong to separate
            # adjacent crossings (e.g. parallel hairlines crossing a bold sweep), not one junction!
            same_dir = float(np.dot(ei.tangent_in, ej.tangent_in)) > 0.72
            if same_dir and max(wi, wj) < 4.5 and d > max(5.5, 1.35 * (wi + wj)):
                continue
            max_r = max(7.5, min(26.0, 1.55 * max(wi, wj) + 2.5))
            if d > max_r:
                continue
            # Require ink interior connection between ei and ej (or smooth faded-ink alignment!)
            probes = np.array([ei.point + f * (ej.point - ei.point) for f in (0.25, 0.50, 0.75)], dtype=np.float64)
            a_vals = _sample_alpha_bilinear(alpha, probes)
            ink_linked = float(np.min(a_vals)) >= cfg.min_interior_alpha * 0.85
            if ink_linked:
                G.add_edge(i, j)
            elif d <= 14.0 and (ei.confidence < 0.55 or ej.confidence < 0.55):
                if float(np.dot(ei.tangent_in, ej.tangent_out)) > 0.75:
                    G.add_edge(i, j)

    # Solve crossings, grazing contacts, smooth pass-throughs, and legitimate cusps!
    crossings: list[CrossingSpec] = []
    arm_partner: dict[str, tuple[str, str, CrossingSpec | None]] = {}  # arm_id -> (partner_arm, link_kind, xspec)
    arm_state_map = {e.arm_id: e for e in end_states}
    internal_core_ribbons: set[str] = set()
    x_counter = 0

    for comp in nx.connected_components(G):
        c_list = sorted(comp)
        raw_ends = [interior_ends[idx] for idx in c_list]
        # Exclude short internal core ribbons whose BOTH ends lie inside this exact same cluster!
        end_counts: dict[str, int] = {}
        for e in raw_ends:
            end_counts[e.ribbon.ribbon_id] = end_counts.get(e.ribbon.ribbon_id, 0) + 1
        c_ends: list[_RibbonEndState] = []
        for e in raw_ends:
            r_obj = e.ribbon
            w_med = float(np.median(r_obj.wl + r_obj.wr)) if len(r_obj.wl) else 2.0
            if end_counts.get(r_obj.ribbon_id, 0) >= 2 and r_obj.length <= max(18.0, 2.2 * w_med):
                internal_core_ribbons.add(r_obj.ribbon_id)
                continue
            c_ends.append(e)
        if not c_ends:
            continue
        pts_c = np.array([e.point for e in c_ends], dtype=np.float64)
        cx, cy = float(pts_c[:, 0].mean()), float(pts_c[:, 1].mean())
        spread = float(np.max(np.hypot(pts_c[:, 0] - cx, pts_c[:, 1] - cy))) if len(c_ends) > 1 else 0.0
        rad = max(spread + 1.5, 0.6 * max(e.wl + e.wr for e in c_ends))
        min_conf = float(min(e.confidence for e in c_ends))

        if len(c_ends) == 1:
            e0 = c_ends[0]
            if e0.confidence < cfg.faded_confidence_thresh:
                ambiguous_zones.append(
                    AmbiguousZone(
                        zone_id=f"z{z_counter:03d}",
                        kind="faded_ink",
                        center=(round(cx, 2), round(cy, 2)),
                        radius=round(rad, 2),
                        ribbon_ends=[e0.arm_id],
                        confidence=round(min_conf, 3),
                        notes="Low-confidence faded ink boundary terminal.",
                    )
                )
                z_counter += 1
            continue

        if len(c_ends) == 2:
            e0, e1 = c_ends[0], c_ends[1]
            # Turn angle when traversing e0 -> e1: 0 deg = straight pass-through, 180 deg = sharp V-cusp!
            dot_pass = float(np.clip(np.dot(e0.tangent_in, e1.tangent_out), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(dot_pass))
            c_tot, _, _, _, _ = _global_ribbon_pair_cost(e0, e1, alpha)
            if turn_deg < cfg.cusp_min_turn_deg and c_tot < 2.2 * cfg.unpaired_penalty:
                # Smooth continuation across a minor contour break / width step
                arm_partner[e0.arm_id] = (e1.arm_id, "smooth_bridge", None)
                arm_partner[e1.arm_id] = (e0.arm_id, "smooth_bridge", None)
            elif cfg.cusp_min_turn_deg <= turn_deg <= 176.0:
                # Distinguish a genuine intact sharp cusp (V-point / serif reversal) from an accidental
                # blunt-cut rim crossing when missing_regions weren't passed!
                dist_01 = float(np.hypot(e0.point[0] - e1.point[0], e0.point[1] - e1.point[1]))
                w_avg = 0.5 * ((e0.wl + e0.wr) + (e1.wl + e1.wr))
                # At a legitimate cusp, the two ribbon ends meet closely inside ink with converging tangents
                # (their inward rays point toward a shared sharp apex rather than crossing straight out into blank space!)
                if dist_01 <= max(8.5, 2.2 * w_avg):
                    arm_partner[e0.arm_id] = (e1.arm_id, "cusp_corner", None)
                    arm_partner[e1.arm_id] = (e0.arm_id, "cusp_corner", None)
                    ambiguous_zones.append(
                        AmbiguousZone(
                            zone_id=f"z{z_counter:03d}",
                            kind="cusp",
                            center=(round(cx, 2), round(cy, 2)),
                            radius=round(rad, 2),
                            ribbon_ends=[e0.arm_id, e1.arm_id],
                            confidence=round(min_conf, 3),
                            notes=f"Retained sharp calligraphic cusp (turn={turn_deg:.1f} deg, point_type='corner').",
                        )
                    )
                    z_counter += 1
            continue

        # 3+ ribbon ends: explicit opaque crossing or grazing contact!
        hyps, ent, ambiguous = _solve_zone_matchings(c_ends, alpha, cfg)
        x_arms = [
            CrossingArm(
                arm_id=e.arm_id,
                fragment_id=e.ribbon.ribbon_id,
                end=e.end,
                entry_point=(round(float(e.point[0]), 3), round(float(e.point[1]), 3)),
                tangent_deg=round(math.degrees(math.atan2(float(e.tangent_out[1]), float(e.tangent_out[0]))), 2),
                curvature=round(-e.curvature_in, 5),
                width_px=round(e.wl + e.wr, 3),
                width_slope=round(e.width_slope, 4),
            )
            for e in c_ends
        ]

        # Classify crossing kind (X_crossing vs grazing_contact vs T_junction vs multi_crossing)
        if len(c_ends) == 3:
            x_kind: Literal["X_crossing", "T_junction", "Y_fork", "grazing_contact", "multi_crossing"] = (
                "T_junction" if hyps and len(hyps[0].pairs) == 1 else "Y_fork"
            )
            z_kind: Literal["crossing", "grazing_contact"] = "crossing"
        elif len(c_ends) == 4:
            x_kind = "X_crossing"
            z_kind = "crossing"
            if hyps and len(hyps[0].pairs) == 2:
                e_a = arm_state_map[hyps[0].pairs[0][0]]
                e_b = arm_state_map[hyps[0].pairs[1][0]]
                ang_x = math.degrees(math.acos(min(1.0, abs(float(np.dot(e_a.tangent_out, e_b.tangent_out))))))
                if ang_x < cfg.grazing_angle_deg:
                    x_kind = "grazing_contact"
                    z_kind = "grazing_contact"
        else:
            x_kind = "multi_crossing"
            z_kind = "crossing"

        xspec = CrossingSpec(
            id=f"x{x_counter:03d}",
            center=(round(cx, 2), round(cy, 2)),
            radius=round(rad, 2),
            kind=x_kind,
            arms=x_arms,
            hypotheses=hyps,
            selected_hypothesis=0,
            entropy=round(ent, 4),
            ambiguous=ambiguous,
        )
        crossings.append(xspec)
        x_counter += 1

        ambiguous_zones.append(
            AmbiguousZone(
                zone_id=f"z{z_counter:03d}",
                kind=z_kind,
                center=(round(cx, 2), round(cy, 2)),
                radius=round(rad, 2),
                ribbon_ends=[e.arm_id for e in c_ends],
                confidence=round(min_conf, 3),
                notes=f"{x_kind} (H={ent:.2f}, p0={hyps[0].probability:.2f}, ambiguous={ambiguous}).",
            )
        )
        z_counter += 1

        if hyps:
            for a_id, b_id in hyps[0].pairs:
                arm_partner[a_id] = (b_id, "crossing_bridge", xspec)
                arm_partner[b_id] = (a_id, "crossing_bridge", xspec)

    # 5. Thread observed ribbons into continuous variable-width StrokeSpecs (keeping observed contours separate!)
    visited_ribbons: set[str] = set(internal_core_ribbons)
    strokes: list[StrokeSpec] = []
    s_idx = 0

    def _emit_cf_stroke(
        pts: np.ndarray,
        l_obs: np.ndarray,
        r_obs: np.ndarray,
        wl: np.ndarray,
        wr: np.ndarray,
        cusp_idxs: list[int],
        closed: bool,
        x_ids: list[str],
        ribbon_ids: list[str],
        n_bridges: int,
        start_torn: bool,
        end_torn: bool,
        mean_conf: float,
    ) -> None:
        nonlocal s_idx
        if len(pts) < 2:
            return
        L = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
        if L < cfg.min_stroke_length_px:
            return
        knots, wp = _fit_piecewise_hobby_with_cusps(
            pts, l_obs, r_obs, wl, wr, cusp_idxs, closed=closed, tol_px=cfg.knot_fit_tol_px
        )
        if len(knots) < 2:
            return
        sid = f"s{s_idx:03d}"
        s_idx += 1
        full_w = wl + wr
        # Compact subsampled opposed contours for visualization & verification (every ~4 px)
        step_sub = max(1, len(l_obs) // 120)
        l_sub = [[round(float(x), 2), round(float(y), 2)] for x, y in l_obs[::step_sub]]
        r_sub = [[round(float(x), 2), round(float(y), 2)] for x, y in r_obs[::step_sub]]

        st = StrokeSpec(
            id=sid,
            group="recovered_loop" if closed else "recovered",
            pen_id="recovered_var",
            knots=knots,
            closed=closed,
            width_profile=wp,
            start_terminal=TerminalSpec(kind="round") if closed else _infer_cf_terminal(full_w, True, start_torn, L),
            end_terminal=TerminalSpec(kind="round") if closed else _infer_cf_terminal(full_w, False, end_torn, L),
            metadata={
                "recovery_method": "contour_first",
                "evidence": "observed" if n_bridges == 0 else "observed_with_inferred_crossings",
                "ribbon_ids": ribbon_ids,
                "crossing_ids": sorted(set(x_ids)),
                "inferred_bridge_count": n_bridges,
                "cusp_count": len(cusp_idxs),
                "mean_boundary_confidence": round(mean_conf, 3),
                "arc_length_px": round(L, 2),
                "left_contour": l_sub,
                "right_contour": r_sub,
            },
        )
        strokes.append(st)
        for cid_str in set(x_ids):
            for x in crossings:
                if x.id == cid_str and sid not in x.stroke_ids:
                    x.stroke_ids.append(sid)

    # 5a. Pure closed ribbons first
    for r in closed_ribbons:
        visited_ribbons.add(r.ribbon_id)
        _emit_cf_stroke(
            r.spine_pts,
            r.left_pts,
            r.right_pts,
            r.wl,
            r.wr,
            [],
            True,
            [],
            [r.ribbon_id],
            0,
            False,
            False,
            float(np.mean(r.confidence)),
        )

    def _orient_ribbon(rid: str, enter_end: Literal["start", "end"]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool, bool]:
        r = ribbon_map[rid]
        if enter_end == "start":
            return r.spine_pts, r.left_pts, r.right_pts, r.wl, r.wr, float(np.mean(r.confidence)), r.start_is_torn_rim, r.end_is_torn_rim
        return (
            r.spine_pts[::-1],
            r.right_pts[::-1],
            r.left_pts[::-1],
            r.wr[::-1],
            r.wl[::-1],
            float(np.mean(r.confidence)),
            r.end_is_torn_rim,
            r.start_is_torn_rim,
        )

    def _trace_ribbon_chain(start_rid: str, start_enter: Literal["start", "end"], expect_closed: bool) -> None:
        pts_parts: list[np.ndarray] = []
        l_parts: list[np.ndarray] = []
        r_parts: list[np.ndarray] = []
        wl_parts: list[np.ndarray] = []
        wr_parts: list[np.ndarray] = []
        cusp_idxs: list[int] = []
        x_ids: list[str] = []
        r_ids: list[str] = []
        confs: list[float] = []
        n_bridges = 0
        running_len = 0

        curr_rid = start_rid
        enter_end = start_enter
        is_closed = False
        first_torn = False
        last_torn = False

        while True:
            if curr_rid in visited_ribbons:
                if curr_rid == start_rid and enter_end == start_enter:
                    is_closed = True
                break
            visited_ribbons.add(curr_rid)
            r_ids.append(curr_rid)
            p_sl, l_sl, r_sl, wl_sl, wr_sl, c_m, s_t, e_t = _orient_ribbon(curr_rid, enter_end)
            if not pts_parts:
                first_torn = s_t
            last_torn = e_t
            pts_parts.append(p_sl)
            l_parts.append(l_sl)
            r_parts.append(r_sl)
            wl_parts.append(wl_sl)
            wr_parts.append(wr_sl)
            confs.append(c_m)
            running_len += len(p_sl)

            exit_end: Literal["start", "end"] = "end" if enter_end == "start" else "start"
            exit_arm_id = f"{curr_rid}:{exit_end}"
            if exit_arm_id not in arm_partner:
                break

            partner_arm_id, link_kind, xspec = arm_partner[exit_arm_id]
            if xspec is not None:
                x_ids.append(xspec.id)
            next_rid, next_enter = partner_arm_id.split(":")
            assert next_enter in ("start", "end")

            if link_kind == "cusp_corner":
                # Meet cleanly at the shared cusp vertex and record exact corner index!
                e_a = arm_state_map[exit_arm_id]
                e_b = arm_state_map[partner_arm_id]
                apex = 0.5 * (e_a.point + e_b.point)
                pts_parts.append(apex[None, :])
                wl_parts.append(np.array([0.5 * (float(wl_sl[-1]) + e_b.wr)]))
                wr_parts.append(np.array([0.5 * (float(wr_sl[-1]) + e_b.wl)]))
                cusp_idxs.append(running_len)
                running_len += 1
            else:
                # Smooth Hermite bridge across crossing core / faded break (interpolating asymmetric wl, wr!)
                n_bridges += 1
                e_a = arm_state_map[exit_arm_id]
                e_b = arm_state_map[partner_arm_id]
                p1_sl, _, _, wl1_sl, wr1_sl, _, _, _ = _orient_ribbon(next_rid, next_enter)  # type: ignore[arg-type]
                b_pts = _hermite_bridge_xy(p_sl[-1], e_a.tangent_in, p1_sl[0], e_b.tangent_out, n_pts=8)
                if len(b_pts) > 2:
                    b_in = b_pts[1:-1]
                    frac = np.linspace(0.0, 1.0, len(b_pts))[1:-1]
                    b_wl = float(wl_sl[-1]) + (float(wl1_sl[0]) - float(wl_sl[-1])) * frac
                    b_wr = float(wr_sl[-1]) + (float(wr1_sl[0]) - float(wr_sl[-1])) * frac
                    pts_parts.append(b_in)
                    wl_parts.append(b_wl)
                    wr_parts.append(b_wr)
                    running_len += len(b_in)

            if next_rid == start_rid and next_enter == start_enter:
                is_closed = True
                break
            curr_rid = next_rid
            enter_end = next_enter  # type: ignore[assignment]

        all_pts = np.vstack(pts_parts)
        all_l = np.vstack(l_parts)
        all_r = np.vstack(r_parts)
        all_wl = np.concatenate(wl_parts)
        all_wr = np.concatenate(wr_parts)
        _emit_cf_stroke(
            all_pts,
            all_l,
            all_r,
            all_wl,
            all_wr,
            cusp_idxs,
            is_closed or expect_closed,
            x_ids,
            r_ids,
            n_bridges,
            first_torn,
            last_torn,
            float(np.mean(confs)) if confs else 1.0,
        )

    # 5b. Open chains starting from unpaired/torn-rim ribbon ends
    for r in open_ribbons:
        if r.ribbon_id in visited_ribbons:
            continue
        s_paired = f"{r.ribbon_id}:start" in arm_partner
        e_paired = f"{r.ribbon_id}:end" in arm_partner
        if not s_paired:
            _trace_ribbon_chain(r.ribbon_id, "start", expect_closed=False)
        elif not e_paired:
            _trace_ribbon_chain(r.ribbon_id, "end", expect_closed=False)

    # 5c. Remaining unvisited ribbons form closed multi-crossing loops
    for r in open_ribbons:
        if r.ribbon_id in visited_ribbons:
            continue
        _trace_ribbon_chain(r.ribbon_id, "start", expect_closed=True)

    doc = DeplumeDocument(
        name=name,
        description=f"Recovered via deplume contour-first (frontend={cfg.frontend}, iso={cfg.iso_level})",
        canvas=CanvasSpec(width=float(w), height=float(h)),
        pens=[PenSpec(id="recovered_var", kind="variable_width")],
        strokes=strokes,
        rules=[],
        crossings=crossings,
        missing_regions=regions,
        metadata={
            "recovery_method": "contour_first",
            "contour_frontend": cfg.frontend,
            "img2bez_stats": img2bez_stats,
            "boundary_arc_count": len(arcs),
            "observed_ribbon_count": len(ribbons),
            "crossing_count": len(crossings),
            "ambiguous_crossing_count": sum(1 for x in crossings if x.ambiguous),
            "ambiguous_zones": [
                {
                    "zone_id": z.zone_id,
                    "kind": z.kind,
                    "center": list(z.center),
                    "radius": z.radius,
                    "ribbon_ends": z.ribbon_ends,
                    "confidence": z.confidence,
                    "region_id": z.region_id,
                    "notes": z.notes,
                }
                for z in ambiguous_zones
            ],
        },
    )
    return ContourFirstResult(
        document=doc,
        ink=ink_result,
        arcs=arcs,
        ribbons=ribbons,
        ambiguous_zones=ambiguous_zones,
        img2bez_stats=img2bez_stats,
    )


def recover_contour_first_from_image(
    image_path: Path | str,
    *,
    name: str | None = None,
    cfg: ContourFirstConfig | None = None,
    missing_regions: Sequence[MissingRegionSpec] | None = None,
) -> ContourFirstResult:
    """Load a raster image at native resolution, extract ink, and run contour-first recovery."""
    cfg = cfg or ContourFirstConfig()
    p = Path(image_path)
    gray = load_grayscale(p)
    ink = extract_ink_otsu(gray) if cfg.preprocess_mode == "otsu" else extract_ink_adaptive(gray)
    return recover_contour_first_from_alpha(
        ink.alpha,
        name=name or p.stem,
        cfg=cfg,
        missing_regions=missing_regions,
        ink_result=ink,
    )
