"""Hybrid inverse pen-stroke model: unified opposed-boundary + subpixel intensity-ridge recovery.

Recovers each calligraphic stroke as a single continuous variable-width trajectory
``(gamma(s), wl(s), wr(s), sigma_p(s), sigma_w(s))`` from two complementary observation
regimes of the same latent stroke — NEVER by raster-skeletonizing or concatenating
independent vectorizations:

1. **Opposed-boundary evidence** (native-resolution subpixel contours, ink-on-left, reflex-notch
   and torn-rim segmentation, bilateral interior-verified pairing) wherever two ink boundaries
   are cleanly resolved (medium-to-thick strokes, broad-nib asymmetry, sharp cusps, rim crossings).
2. **Subpixel intensity-ridge evidence** (multi-scale Steger/Hessian subpixel ridge detection on
   the continuous ink alpha field + 1D cross-sectional intensity-profile width estimation) where
   ink thins to ~1 px or fades on aged paper so two opposed boundaries cannot be separated.
3. **Continuous multi-regime transitions**: opposed-boundary spans and subpixel-ridge spans live
   in one unified observation space and weld smoothly across boundary-resolution transitions
   (cosine-ramped ``boundary_weight`` in ``[0, 1]``) prior to global crossing resolution.
4. **Joint centreline & asymmetric width fitting**: piecewise Hobby G2 spline fitting (retaining
   sharp ``point_type="corner"`` knots at legitimate cusps) jointly regularized across both
   observation regimes with explicit per-sample positional/width uncertainty and crossing ambiguity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import networkx as nx
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from .contour_first import (
    AmbiguousZone,
    BoundaryArc,
    ContourFirstConfig,
    ContourRibbon,
    _extract_raw_closed_contours,
    _fit_piecewise_hobby_with_cusps,
    _global_ribbon_pair_cost,
    _hermite_bridge_xy,
    _infer_cf_terminal,
    _measure_ribbon_end,
    _pair_opposed_boundary_arcs,
    _segment_contours_into_arcs,
    _solve_zone_matchings,
)
from .geometry import sample_spine_uniform, solve_hobby_spline, wrap_pi
from .preprocess import (
    InkExtractionResult,
    extract_img2bez_contours,
    extract_ink_adaptive,
    extract_ink_otsu,
    load_grayscale,
)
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

EvidenceRegime = Literal["opposed_boundary", "transition", "subpixel_ridge"]


@dataclass
class HybridConfig:
    """Configuration for hybrid opposed-boundary + subpixel-ridge inverse pen-stroke recovery."""

    # Base opposed-boundary parameters
    frontend: Literal["isocontour", "img2bez"] = "isocontour"
    img2bez_bin: str | None = None
    preprocess_mode: Literal["adaptive", "otsu"] = "adaptive"
    iso_level: float = 0.38
    resample_step_px: float = 1.0
    min_contour_length_px: float = 10.0
    concave_corner_deg: float = 34.0
    convex_corner_deg: float = 52.0
    corner_window_px: int = 4
    torn_rim_tol_px: float = 2.8
    max_stroke_width_px: float = 38.0
    min_opposed_dot: float = -0.35
    min_inward_dot: float = 0.38
    min_interior_alpha: float = 0.25
    min_ribbon_length_px: float = 4.5
    # Subpixel Steger/Hessian intensity-ridge parameters (for unresolved faint/thin strokes)
    ridge_sigmas: tuple[float, ...] = (0.75, 1.15)
    ridge_min_alpha: float = 0.14
    ridge_min_response: float = 0.045
    ridge_anisotropy_ratio: float = 1.85
    ridge_subpixel_tol: float = 0.68
    ridge_link_max_px: float = 3.6
    ridge_min_chain_len_px: float = 5.0
    ridge_max_half_width_px: float = 2.8
    # Continuous regime-transition welding parameters
    regime_seam_max_px: float = 11.5
    ridge_fade_gap_max_px: float = 6.5
    transition_blend_px: float = 8.0
    # Crossing, cusp & fitting parameters
    faded_confidence_thresh: float = 0.45
    grazing_angle_deg: float = 24.0
    cusp_min_turn_deg: float = 50.0
    unpaired_penalty: float = 3.2
    softmax_temp: float = 0.95
    ambiguity_prob_thresh: float = 0.78
    ambiguity_gap_thresh: float = 0.35
    min_stroke_length_px: float = 6.0
    knot_fit_tol_px: float = 1.2

    def to_contour_first_config(self) -> ContourFirstConfig:
        return ContourFirstConfig(
            frontend=self.frontend,
            img2bez_bin=self.img2bez_bin,
            preprocess_mode=self.preprocess_mode,
            iso_level=self.iso_level,
            resample_step_px=self.resample_step_px,
            min_contour_length_px=self.min_contour_length_px,
            concave_corner_deg=self.concave_corner_deg,
            convex_corner_deg=self.convex_corner_deg,
            corner_window_px=self.corner_window_px,
            torn_rim_tol_px=self.torn_rim_tol_px,
            max_stroke_width_px=self.max_stroke_width_px,
            min_opposed_dot=self.min_opposed_dot,
            min_inward_dot=self.min_inward_dot,
            min_interior_alpha=self.min_interior_alpha,
            min_ribbon_length_px=self.min_ribbon_length_px,
            faded_confidence_thresh=self.faded_confidence_thresh,
            grazing_angle_deg=self.grazing_angle_deg,
            cusp_min_turn_deg=self.cusp_min_turn_deg,
            unpaired_penalty=self.unpaired_penalty,
            softmax_temp=self.softmax_temp,
            ambiguity_prob_thresh=self.ambiguity_prob_thresh,
            ambiguity_gap_thresh=self.ambiguity_gap_thresh,
            min_stroke_length_px=self.min_stroke_length_px,
            knot_fit_tol_px=self.knot_fit_tol_px,
        )


@dataclass
class UnifiedEvidenceSpan:
    """Continuous stroke observation span unifying opposed-boundary and subpixel-ridge regimes."""

    span_id: str
    spine_pts: np.ndarray  # (K, 2)
    left_pts: np.ndarray  # (K, 2) observed left contour (boundary regime) or profile-estimated left edge
    right_pts: np.ndarray  # (K, 2) observed right contour (boundary regime) or profile-estimated right edge
    wl: np.ndarray  # (K,) left half-width
    wr: np.ndarray  # (K,) right half-width
    boundary_weight: np.ndarray  # (K,) in [0, 1]: 1=opposed_boundary, 0=subpixel_ridge, (0,1)=transition
    confidence: np.ndarray  # (K,) observation confidence in [0, 1]
    pos_std: np.ndarray  # (K,) centreline positional uncertainty (px)
    width_std: np.ndarray  # (K,) half-width uncertainty (px)
    closed: bool = False
    start_is_torn_rim: bool = False
    end_is_torn_rim: bool = False
    start_torn_region: str | None = None
    end_torn_region: str | None = None
    source_ids: list[str] = field(default_factory=list)

    @property
    def length(self) -> float:
        if len(self.spine_pts) < 2:
            return 0.0
        return float(np.hypot(np.diff(self.spine_pts[:, 0]), np.diff(self.spine_pts[:, 1])).sum())

    def to_ribbon(self) -> ContourRibbon:
        return ContourRibbon(
            ribbon_id=self.span_id,
            left_arc_id=-1,
            right_arc_id=-1,
            left_pts=self.left_pts,
            right_pts=self.right_pts,
            spine_pts=self.spine_pts,
            wl=self.wl,
            wr=self.wr,
            confidence=self.confidence,
            closed=self.closed,
            start_is_torn_rim=self.start_is_torn_rim,
            end_is_torn_rim=self.end_is_torn_rim,
            start_torn_region=self.start_torn_region,
            end_torn_region=self.end_torn_region,
        )


@dataclass
class HybridRecoveryResult:
    """Full structured output of hybrid inverse pen-stroke recovery."""

    document: DeplumeDocument
    ink: InkExtractionResult | None
    arcs: list[BoundaryArc]
    boundary_ribbons: list[ContourRibbon]
    ridge_spans: list[UnifiedEvidenceSpan]
    unified_spans: list[UnifiedEvidenceSpan]
    ambiguous_zones: list[AmbiguousZone]
    regime_stats: dict[str, Any] = field(default_factory=dict)


def _sample_alpha_bilinear(alpha: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    h, w = alpha.shape
    xs = np.clip(pts_xy[:, 0], 0.0, w - 1.0)
    ys = np.clip(pts_xy[:, 1], 0.0, h - 1.0)
    return map_coordinates(alpha, [ys, xs], order=1, mode="nearest")


def _build_boundary_coverage_and_junction_masks(
    shape: tuple[int, int],
    ribbons: Sequence[ContourRibbon],
    arcs: Sequence[BoundaryArc],
) -> tuple[np.ndarray, np.ndarray]:
    """Build masks of (1) reliable opposed-boundary interior coverage and (2) reflex-notch crossing cores.

    Critically leaves a ~3.5 px open collar at ribbon endpoints so subpixel ridges can overlap
    where a thick stroke tapers/fades into an unresolved hairline, enabling continuous transitions.
    """
    h, w = shape
    explained = np.zeros((h, w), dtype=bool)
    junction_excl = np.zeros((h, w), dtype=bool)

    for r in ribbons:
        n = len(r.spine_pts)
        if n < 2:
            continue
        for k in range(n):
            px, py = float(r.spine_pts[k, 0]), float(r.spine_pts[k, 1])
            hw = max(float(r.wl[k]), float(r.wr[k]))
            # Stamp interior disk covering the observed ribbon width cleanly
            rad = int(math.ceil(max(1.5, hw + 1.15)))
            x0, x1 = max(0, int(px) - rad), min(w, int(px) + rad + 1)
            y0, y1 = max(0, int(py) - rad), min(h, int(py) + rad + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            explained[y0:y1, x0:x1] |= d2 <= (hw + 1.15) ** 2

    # Reflex notches (concave corners) mark crossing cores: suppress ridges right inside crossing blobs
    for arc in arcs:
        if len(arc.pts) < 2:
            continue
        for kind, pt in ((arc.start_corner_kind, arc.pts[0]), (arc.end_corner_kind, arc.pts[-1])):
            if kind == "concave":
                px, py = float(pt[0]), float(pt[1])
                rad = 5
                x0, x1 = max(0, int(px) - rad), min(w, int(px) + rad + 1)
                y0, y1 = max(0, int(py) - rad), min(h, int(py) + rad + 1)
                if x0 < x1 and y0 < y1:
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    junction_excl[y0:y1, x0:x1] |= ((xx - px) ** 2 + (yy - py) ** 2) <= 4.2**2

    return explained, junction_excl


def _measure_ridge_cross_section_width(
    alpha: np.ndarray,
    pt_xy: np.ndarray,
    n_left: np.ndarray,
    max_half_w: float,
) -> tuple[float, float, float, float]:
    """Estimate asymmetric ``(wl, wr, conf, width_std)`` from the 1D ink profile across a subpixel ridge."""
    s_grid = np.arange(-max_half_w - 1.2, max_half_w + 1.25, 0.25, dtype=np.float64)
    mid_idx = int(np.argmin(np.abs(s_grid)))
    probe_xy = pt_xy[None, :] + s_grid[:, None] * n_left[None, :]
    prof = _sample_alpha_bilinear(alpha, probe_xy)
    peak = float(max(prof[mid_idx], np.max(prof[max(0, mid_idx - 2) : min(len(prof), mid_idx + 3)])))
    if peak < 0.08:
        return 0.45, 0.45, 0.25, 0.55

    # Half-maximum threshold with gentle floor for faded iron-gall ink
    thr = max(0.08, 0.48 * peak)

    def _side_width(vals: np.ndarray, step: float) -> float:
        # Walk outward from ridge center until profile drops below half-max or rises again (neighbor stroke)
        prev = float(vals[0])
        for k in range(1, len(vals)):
            v = float(vals[k])
            if v <= thr:
                # Linear subpixel interpolation of exact crossing
                denom = max(prev - v, 1e-6)
                frac = np.clip((prev - thr) / denom, 0.0, 1.0)
                return float((k - 1 + frac) * step)
            # Local minimum rising into an adjacent parallel hairline: stop at valley!
            if k >= 2 and v > prev + 0.04 and prev < 0.72 * peak:
                return float((k - 1) * step)
            prev = v
        return float((len(vals) - 1) * step)

    step = float(s_grid[1] - s_grid[0])
    wl_hm = _side_width(prof[mid_idx:], step)
    wr_hm = _side_width(prof[mid_idx::-1], step)

    # For very faint/sub-pixel strokes (peak < 0.65), blend with integrated ink mass so faint strokes
    # do not look artificially wider due to Gaussian PSF spread.
    if peak < 0.70:
        mass_scale = max(0.55, min(1.0, peak / 0.70))
        wl = float(np.clip(wl_hm * (0.65 + 0.35 * mass_scale), 0.35, max_half_w))
        wr = float(np.clip(wr_hm * (0.65 + 0.35 * mass_scale), 0.35, max_half_w))
    else:
        wl = float(np.clip(wl_hm, 0.38, max_half_w))
        wr = float(np.clip(wr_hm, 0.38, max_half_w))

    # Confidence rises with peak contrast; width_std stays explicitly higher than opposed-boundary (~0.18 px)
    conf = float(np.clip(0.32 + 0.58 * peak, 0.25, 0.88))
    w_std = float(np.clip(0.28 + 0.38 * (1.0 - min(peak, 1.0)), 0.28, 0.65))
    return wl, wr, conf, w_std


def extract_subpixel_ridge_spans(
    alpha: np.ndarray,
    boundary_ribbons: Sequence[ContourRibbon],
    arcs: Sequence[BoundaryArc],
    cfg: HybridConfig,
    missing_regions: Sequence[MissingRegionSpec] | None = None,
) -> list[UnifiedEvidenceSpan]:
    """Extract Steger/Hessian subpixel intensity-ridge spans where opposed boundaries are unresolved.

    Contains ZERO morphological skeletonization. Uses multi-scale Gaussian Hessian eigendecomposition
    to localize exact subpixel ridge points, suppresses isotropic crossing blobs and resolved
    opposed-boundary interiors, estimates cross-sectional ``(wl, wr, width_std)``, and traces
    smooth directional chains stopping cleanly at junctions and torn rims.
    """
    h, w = alpha.shape
    a_f = np.asarray(alpha, dtype=np.float64)
    explained, junction_excl = _build_boundary_coverage_and_junction_masks((h, w), boundary_ribbons, arcs)

    # Multi-scale Steger subpixel ridge detection (vectorized)
    best_resp = np.zeros((h, w), dtype=np.float64)
    best_px = np.zeros((h, w), dtype=np.float64)
    best_py = np.zeros((h, w), dtype=np.float64)
    best_tx = np.zeros((h, w), dtype=np.float64)
    best_ty = np.zeros((h, w), dtype=np.float64)
    best_valid = np.zeros((h, w), dtype=bool)

    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float64)
    alpha_ok = (a_f >= cfg.ridge_min_alpha) & (~explained) & (~junction_excl)

    for sigma in cfg.ridge_sigmas:
        ix = gaussian_filter(a_f, sigma=sigma, order=(0, 1))
        iy = gaussian_filter(a_f, sigma=sigma, order=(1, 0))
        ixx = gaussian_filter(a_f, sigma=sigma, order=(0, 2))
        ixy = gaussian_filter(a_f, sigma=sigma, order=(1, 1))
        iyy = gaussian_filter(a_f, sigma=sigma, order=(2, 0))

        tr = ixx + iyy
        diff = ixx - iyy
        disc = np.sqrt(diff * diff + 4.0 * ixy * ixy)
        lam1 = 0.5 * (tr - disc)  # most negative eigenvalue (across-ridge curvature)
        lam2 = 0.5 * (tr + disc)  # along-ridge curvature

        # Principal eigenvector n = (nx, ny) for lam1 (normal across the ridge)
        # Solve (ixx - lam1) nx + ixy ny = 0
        nx_raw = -ixy
        ny_raw = ixx - lam1
        mag1 = np.hypot(nx_raw, ny_raw)
        # Fallback branch when (ixx - lam1) and ixy are tiny
        nx_alt = iyy - lam1
        ny_alt = -ixy
        mag2 = np.hypot(nx_alt, ny_alt)
        use_alt = mag2 > mag1
        nx_v = np.where(use_alt, nx_alt, nx_raw)
        ny_v = np.where(use_alt, ny_alt, ny_raw)
        n_mag = np.maximum(np.hypot(nx_v, ny_v), 1e-12)
        nx_v /= n_mag
        ny_v /= n_mag

        # Subpixel zero-crossing of directional derivative along normal n
        denom = np.where(np.abs(lam1) > 1e-8, lam1, -1e-8)
        t_off = -(nx_v * ix + ny_v * iy) / denom

        # Anisotropy guard: reject isotropic crossing blobs (both lam1 and lam2 strongly negative)
        aniso_ok = (lam2 >= -0.02) | (np.abs(lam1) >= cfg.ridge_anisotropy_ratio * np.abs(lam2))
        # Scale-normalized Steger response
        resp = -lam1 * (sigma**1.4)

        cand = (
            alpha_ok
            & (lam1 < -1e-4)
            & (resp >= cfg.ridge_min_response)
            & aniso_ok
            & (np.abs(t_off) <= cfg.ridge_subpixel_tol)
        )
        better = cand & (resp > best_resp)
        best_resp = np.where(better, resp, best_resp)
        best_px = np.where(better, xx_grid + t_off * nx_v, best_px)
        best_py = np.where(better, yy_grid + t_off * ny_v, best_py)
        # Tangent along ridge = (-ny, nx)
        best_tx = np.where(better, -ny_v, best_tx)
        best_ty = np.where(better, nx_v, best_ty)
        best_valid |= better

    ys, xs = np.nonzero(best_valid)
    if len(ys) < 3:
        return []

    raw_pts = np.column_stack([best_px[ys, xs], best_py[ys, xs]])
    raw_tans = np.column_stack([best_tx[ys, xs], best_ty[ys, xs]])
    raw_resp = best_resp[ys, xs]

    # Non-maximum spatial deduplication (0.85 px radius, highest Steger response wins)
    order = np.argsort(-raw_resp)
    tree_raw = cKDTree(raw_pts)
    suppressed = np.zeros(len(raw_pts), dtype=bool)
    keep_idx: list[int] = []
    for idx in order:
        if suppressed[idx]:
            continue
        keep_idx.append(int(idx))
        nbrs = tree_raw.query_ball_point(raw_pts[idx], r=0.85)
        for nb in nbrs:
            suppressed[nb] = True

    if len(keep_idx) < 3:
        return []

    pts = raw_pts[keep_idx]
    tans = raw_tans[keep_idx]
    resps = raw_resp[keep_idx]
    n_pts = len(pts)

    # Build sparse directional continuation graph (max degree 2 per point, strict tangent alignment)
    tree = cKDTree(pts)
    # For each point, find best forward (+tan) and best backward (-tan) neighbor
    fwd_best: list[tuple[int, float] | None] = [None] * n_pts
    bwd_best: list[tuple[int, float] | None] = [None] * n_pts

    for i in range(n_pts):
        nbrs = tree.query_ball_point(pts[i], r=cfg.ridge_link_max_px)
        ti = tans[i]
        pi = pts[i]
        bf_j, bf_sc = -1, 1e9
        bb_j, bb_sc = -1, 1e9
        for j in nbrs:
            if j == i:
                continue
            v = pts[j] - pi
            d = float(np.hypot(v[0], v[1]))
            if d < 0.5 or d > cfg.ridge_link_max_px:
                continue
            u = v / d
            # Tangent agreement (orientation-invariant)
            t_dot = abs(float(np.dot(ti, tans[j])))
            if t_dot < 0.72:
                continue
            # Alignment of chord with both tangents
            al_i = float(np.dot(u, ti))
            al_j = abs(float(np.dot(u, tans[j])))
            if abs(al_i) < 0.65 or al_j < 0.65:
                continue
            # Verify ink continuity at midpoint (prevent jumping across parallel hairlines!)
            mid = 0.5 * (pi + pts[j])
            a_mid = float(_sample_alpha_bilinear(a_f, mid[None, :])[0])
            if a_mid < max(0.08, 0.55 * cfg.ridge_min_alpha):
                continue
            # Score prefers close, highly collinear neighbors
            sc = d + 2.5 * (1.0 - t_dot) + 2.0 * (1.0 - min(abs(al_i), al_j))
            if al_i > 0:
                if sc < bf_sc:
                    bf_sc, bf_j = sc, int(j)
            else:
                if sc < bb_sc:
                    bb_sc, bb_j = sc, int(j)
        if bf_j >= 0:
            fwd_best[i] = (bf_j, bf_sc)
        if bb_j >= 0:
            bwd_best[i] = (bb_j, bb_sc)

    # Keep only mutual or cleanly reciprocal directional links, capping degree at 2 so crossings split cleanly
    cand_edges: list[tuple[float, int, int]] = []
    seen_e: set[tuple[int, int]] = set()
    for i in range(n_pts):
        for slot in (fwd_best[i], bwd_best[i]):
            if slot is None:
                continue
            j, sc = slot
            key = (min(i, j), max(i, j))
            if key in seen_e:
                continue
            # Check j also considers i in one of its two directional slots (or nearly reciprocal)
            j_refs = {x[0] for x in (fwd_best[j], bwd_best[j]) if x is not None}
            if i in j_refs:
                seen_e.add(key)
                cand_edges.append((sc, key[0], key[1]))

    cand_edges.sort(key=lambda x: x[0])
    G = nx.Graph()
    G.add_nodes_from(range(n_pts))
    deg = [0] * n_pts
    # Track directional sign of attached edges per node so we never attach two neighbors on the same side
    node_edge_dirs: list[list[np.ndarray]] = [[] for _ in range(n_pts)]
    for sc, u, v in cand_edges:
        if deg[u] >= 2 or deg[v] >= 2:
            continue
        vec = pts[v] - pts[u]
        nrm = max(float(np.hypot(vec[0], vec[1])), 1e-6)
        uv = vec / nrm
        # Ensure new edge leaves on the opposite side of any existing incident edge (no sharp U-hook!)
        if node_edge_dirs[u] and float(np.dot(node_edge_dirs[u][0], uv)) > 0.25:
            continue
        if node_edge_dirs[v] and float(np.dot(node_edge_dirs[v][0], -uv)) > 0.25:
            continue
        G.add_edge(u, v)
        deg[u] += 1
        deg[v] += 1
        node_edge_dirs[u].append(uv)
        node_edge_dirs[v].append(-uv)

    # Extract 1D chains (open paths and closed cycles)
    reg_polys = [
        (r.id, Polygon(r.polygon)) for r in (missing_regions or []) if len(r.polygon) >= 3
    ]

    def _check_torn(pt: np.ndarray) -> tuple[bool, str | None]:
        if not reg_polys:
            return False, None
        p_sh = Point(float(pt[0]), float(pt[1]))
        for rid, poly in reg_polys:
            if float(poly.distance(p_sh)) <= cfg.torn_rim_tol_px + 1.5:
                return True, rid
        return False, None

    spans: list[UnifiedEvidenceSpan] = []
    span_idx = 0
    for comp in nx.connected_components(G):
        if len(comp) < 4:
            continue
        sub = G.subgraph(comp)
        ends = [n for n in sub.nodes() if sub.degree(n) == 1]
        is_closed = len(ends) == 0
        if is_closed:
            start_n = min(comp)
            path_nodes = [start_n]
            nbrs = list(sub.neighbors(start_n))
            prev_n, curr_n = start_n, nbrs[0]
            while curr_n != start_n and len(path_nodes) <= len(comp) + 1:
                path_nodes.append(curr_n)
                nxt = [x for x in sub.neighbors(curr_n) if x != prev_n]
                if not nxt:
                    break
                prev_n, curr_n = curr_n, nxt[0]
        else:
            if len(ends) != 2:
                continue
            path_nodes = nx.shortest_path(sub, ends[0], ends[1])

        chain_pts = pts[path_nodes]
        L_chain = float(np.hypot(np.diff(chain_pts[:, 0]), np.diff(chain_pts[:, 1])).sum())
        if L_chain < cfg.ridge_min_chain_len_px:
            continue

        # Smooth resampling at 1.0 px spacing (light moving average keeps subpixel precision)
        if is_closed:
            ring = np.vstack([chain_pts, chain_pts[0]])
        else:
            ring = chain_pts
        seg_d = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
        s_cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        tot_s = float(s_cum[-1])
        n_res = max(4, int(round(tot_s / max(cfg.resample_step_px, 0.4))) + 1)
        s_u = np.linspace(0.0, tot_s, n_res, endpoint=not is_closed)
        r_pts = np.column_stack([np.interp(s_u, s_cum, ring[:, 0]), np.interp(s_u, s_cum, ring[:, 1])])
        if len(r_pts) < 4:
            continue
        if len(r_pts) >= 5 and not is_closed:
            sm = r_pts.copy()
            sm[1:-1] = 0.2 * r_pts[:-2] + 0.6 * r_pts[1:-1] + 0.2 * r_pts[2:]
            r_pts = sm

        # Compute oriented tangents and left normals along the ridge chain
        dxy = np.gradient(r_pts, axis=0)
        dm = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-6)
        t_u = dxy / dm[:, None]
        n_l = np.column_stack([-t_u[:, 1], t_u[:, 0]])

        k_len = len(r_pts)
        wl = np.zeros(k_len, dtype=np.float64)
        wr = np.zeros(k_len, dtype=np.float64)
        conf = np.zeros(k_len, dtype=np.float64)
        w_std = np.zeros(k_len, dtype=np.float64)
        for k in range(k_len):
            wl_k, wr_k, cf_k, ws_k = _measure_ridge_cross_section_width(
                a_f, r_pts[k], n_l[k], cfg.ridge_max_half_width_px
            )
            wl[k], wr[k], conf[k], w_std[k] = wl_k, wr_k, cf_k, ws_k

        # Lightly smooth width along the ridge chain to suppress paper-grain noise
        if k_len >= 5:
            ker = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
            wl = np.convolve(np.pad(wl, 2, mode="edge"), ker, mode="valid")
            wr = np.convolve(np.pad(wr, 2, mode="edge"), ker, mode="valid")

        l_pts = r_pts + n_l * wl[:, None]
        ri_pts = r_pts - n_l * wr[:, None]
        p_std = np.clip(0.24 + 0.28 * (1.0 - conf), 0.24, 0.55)

        st_torn, st_reg = (False, None) if is_closed else _check_torn(r_pts[0])
        en_torn, en_reg = (False, None) if is_closed else _check_torn(r_pts[-1])

        # Filter tiny isolated non-torn wisps (< 9 px) that are merely tapered terminal tips of resolved ribbons
        if (not is_closed) and (not st_torn) and (not en_torn) and L_chain < max(8.5, cfg.ridge_min_chain_len_px):
            # Keep only if it has substantial extent well outside explained mask
            n_far = 0
            for px_r, py_r in r_pts:
                xi, yi = int(np.clip(round(px_r), 0, w - 1)), int(np.clip(round(py_r), 0, h - 1))
                # Check 3px neighborhood of explained
                y0e, y1e = max(0, yi - 2), min(h, yi + 3)
                x0e, x1e = max(0, xi - 2), min(w, xi + 3)
                if not np.any(explained[y0e:y1e, x0e:x1e]):
                    n_far += 1
            if n_far < 5:
                continue

        sid = f"ridge_{span_idx:03d}"
        span_idx += 1
        spans.append(
            UnifiedEvidenceSpan(
                span_id=sid,
                spine_pts=r_pts,
                left_pts=l_pts,
                right_pts=ri_pts,
                wl=wl,
                wr=wr,
                boundary_weight=np.zeros(k_len, dtype=np.float64),
                confidence=conf,
                pos_std=p_std,
                width_std=w_std,
                closed=is_closed,
                start_is_torn_rim=st_torn,
                end_is_torn_rim=en_torn,
                start_torn_region=st_reg,
                end_torn_region=en_reg,
                source_ids=[sid],
            )
        )

    return spans


def _ribbons_to_unified_spans(ribbons: Sequence[ContourRibbon]) -> list[UnifiedEvidenceSpan]:
    out: list[UnifiedEvidenceSpan] = []
    for r in ribbons:
        k = len(r.spine_pts)
        conf = np.clip(r.confidence, 0.2, 1.0)
        p_std = np.clip(0.14 + 0.22 * (1.0 - conf), 0.14, 0.36)
        w_std = np.clip(0.16 + 0.20 * (1.0 - conf), 0.16, 0.36)
        out.append(
            UnifiedEvidenceSpan(
                span_id=r.ribbon_id,
                spine_pts=r.spine_pts.copy(),
                left_pts=r.left_pts.copy(),
                right_pts=r.right_pts.copy(),
                wl=r.wl.copy(),
                wr=r.wr.copy(),
                boundary_weight=np.ones(k, dtype=np.float64),
                confidence=conf.copy(),
                pos_std=p_std,
                width_std=w_std,
                closed=r.closed,
                start_is_torn_rim=r.start_is_torn_rim,
                end_is_torn_rim=r.end_is_torn_rim,
                start_torn_region=r.start_torn_region,
                end_torn_region=r.end_torn_region,
                source_ids=[r.ribbon_id],
            )
        )
    return out


def _span_end_kinematics(span: UnifiedEvidenceSpan, end: Literal["start", "end"]) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(point, outward_tangent, full_width, boundary_weight_at_end)``."""
    pts = span.spine_pts
    n = len(pts)
    win = min(6, max(1, n - 1))
    if end == "start":
        p = pts[0]
        v = pts[0] - pts[win]
        w = float(span.wl[0] + span.wr[0])
        bw = float(span.boundary_weight[0])
    else:
        p = pts[-1]
        v = pts[-1] - pts[n - 1 - win]
        w = float(span.wl[-1] + span.wr[-1])
        bw = float(span.boundary_weight[-1])
    nm = max(float(np.hypot(v[0], v[1])), 1e-6)
    return p, v / nm, w, bw


def _orient_unified_span(span: UnifiedEvidenceSpan, enter_end: Literal["start", "end"]) -> UnifiedEvidenceSpan:
    if enter_end == "start":
        return span
    return UnifiedEvidenceSpan(
        span_id=span.span_id,
        spine_pts=span.spine_pts[::-1].copy(),
        left_pts=span.right_pts[::-1].copy(),
        right_pts=span.left_pts[::-1].copy(),
        wl=span.wr[::-1].copy(),
        wr=span.wl[::-1].copy(),
        boundary_weight=span.boundary_weight[::-1].copy(),
        confidence=span.confidence[::-1].copy(),
        pos_std=span.pos_std[::-1].copy(),
        width_std=span.width_std[::-1].copy(),
        closed=span.closed,
        start_is_torn_rim=span.end_is_torn_rim,
        end_is_torn_rim=span.start_is_torn_rim,
        start_torn_region=span.end_torn_region,
        end_torn_region=span.start_torn_region,
        source_ids=list(reversed(span.source_ids)),
    )


def _weld_continuous_regime_transitions(
    spans: list[UnifiedEvidenceSpan],
    alpha: np.ndarray,
    cfg: HybridConfig,
) -> list[UnifiedEvidenceSpan]:
    """Weld collinear ``opposed_boundary <-> subpixel_ridge`` (and short ridge micro-fade) transitions
    into single continuous multi-regime spans BEFORE crossing resolution.

    Strictly refuses to weld across 3+-arm crossings (checks local endpoint neighborhood multiplicity)
    or torn-rim boundaries, so crossing ambiguity and rim stubs remain completely intact.
    """
    closed_spans = [s for s in spans if s.closed]
    open_spans = [s for s in spans if not s.closed]
    if len(open_spans) < 2:
        return spans

    # Collect all open endpoints to detect local crossing clusters (>=3 nearby ends -> DO NOT pre-weld!)
    end_records: list[tuple[int, Literal["start", "end"], np.ndarray, np.ndarray, float, float, bool]] = []
    for idx, s in enumerate(open_spans):
        for end in ("start", "end"):
            torn = s.start_is_torn_rim if end == "start" else s.end_is_torn_rim
            p, t_out, w, bw = _span_end_kinematics(s, end)  # type: ignore[arg-type]
            end_records.append((idx, end, p, t_out, w, bw, torn))  # type: ignore[arg-type]

    end_pts = np.array([r[2] for r in end_records], dtype=np.float64)
    tree = cKDTree(end_pts)

    # Identify candidate non-crossing regime-seam merges
    candidates: list[tuple[float, int, Literal["start", "end"], int, Literal["start", "end"]]] = []
    n_e = len(end_records)
    for a in range(n_e):
        ia, ea, pa, ta, wa, bwa, torna = end_records[a]
        if torna:
            continue
        # Search up to 26 px so a faint hairline ridge occluded under a broad stroke can find its opposite continuation
        near_a = tree.query_ball_point(pa, r=26.0)
        tight_a = [k for k in near_a if float(np.hypot(end_pts[k, 0] - pa[0], end_pts[k, 1] - pa[1])) <= 9.5]
        if len(tight_a) >= 3:
            continue
        for b in near_a:
            if b <= a:
                continue
            ib, eb, pb, tb, wb, bwb, tornb = end_records[b]
            if tornb or ia == ib:
                continue
            # Only pre-weld (boundary <-> ridge) transitions OR (ridge <-> ridge) fade/occluded-crossing gaps!
            is_regime_switch = (bwa > 0.5) != (bwb > 0.5)
            is_ridge_pair = (bwa < 0.5) and (bwb < 0.5)
            if not (is_regime_switch or is_ridge_pair):
                continue
            tight_b = tree.query_ball_point(pb, r=9.5)
            if len(tight_b) >= 3:
                continue

            v = pb - pa
            d = float(np.hypot(v[0], v[1]))
            # For ridge-to-ridge across solid intervening ink (a faint hairline crossing under a thick downstroke),
            # permit up to 24 px if strongly collinear and solidly inked across the crossing core!
            if is_regime_switch:
                if d > cfg.regime_seam_max_px:
                    continue
            else:
                if d > 24.0:
                    continue

            if d > 1.2:
                u = v / d
                al_a = float(np.dot(ta, u))
                al_b = float(np.dot(-tb, u))
                req_al = 0.84 if (is_ridge_pair and d > cfg.ridge_fade_gap_max_px) else 0.74
                if al_a < req_al or al_b < req_al:
                    continue
            else:
                al_a = al_b = 1.0
            dir_agree = float(np.dot(ta, -tb))
            req_dir = 0.82 if (is_ridge_pair and d > cfg.ridge_fade_gap_max_px) else 0.72
            if dir_agree < req_dir:
                continue

            # Check width compatibility
            if is_regime_switch and max(wa, wb) > 8.5:
                continue
            w_ratio = abs(math.log((wa + 0.6) / (wb + 0.6)))
            if w_ratio > 1.15:
                continue

            # Verify continuous ink along seam (and high solid-ink occlusion for wider ridge-under-bold bridge!)
            if d > 1.5:
                ts = np.linspace(0.15, 0.85, max(4, int(round(d))))
                probes = pa[None, :] + ts[:, None] * v[None, :]
                a_seam = _sample_alpha_bilinear(alpha, probes)
                if is_ridge_pair and d > cfg.ridge_fade_gap_max_px:
                    if float(np.mean(a_seam)) < 0.42 or float(np.min(a_seam)) < 0.12:
                        continue
                else:
                    if float(np.mean(a_seam)) < 0.11:
                        continue

            score = d * 0.25 + 3.0 * (1.0 - dir_agree) + 2.0 * (1.0 - min(al_a, al_b)) + 0.8 * w_ratio
            candidates.append((score, ia, ea, ib, eb))

    candidates.sort(key=lambda x: x[0])

    # Greedy 1-to-1 matching of non-crossing regime seams
    used_ends: set[tuple[int, str]] = set()
    seam_links: dict[tuple[int, str], tuple[int, str]] = {}
    for _, ia, ea, ib, eb in candidates:
        ka, kb = (ia, ea), (ib, eb)
        if ka in used_ends or kb in used_ends:
            continue
        used_ends.add(ka)
        used_ends.add(kb)
        seam_links[ka] = kb
        seam_links[kb] = ka

    # Assemble welded unified spans with smooth cosine-blended transition zones
    visited: set[int] = set()
    welded: list[UnifiedEvidenceSpan] = list(closed_spans)
    w_counter = 0

    def _concat_with_smooth_transition(chain_parts: list[UnifiedEvidenceSpan], is_closed: bool) -> UnifiedEvidenceSpan:
        nonlocal w_counter
        if len(chain_parts) == 1:
            return chain_parts[0]

        pts_l: list[np.ndarray] = []
        lp_l: list[np.ndarray] = []
        rp_l: list[np.ndarray] = []
        wl_l: list[np.ndarray] = []
        wr_l: list[np.ndarray] = []
        bw_l: list[np.ndarray] = []
        cf_l: list[np.ndarray] = []
        ps_l: list[np.ndarray] = []
        ws_l: list[np.ndarray] = []
        src_ids: list[str] = []

        for idx_p, sp in enumerate(chain_parts):
            src_ids.extend(sp.source_ids)
            if idx_p > 0:
                prev_sp = chain_parts[idx_p - 1]
                p0, p1 = prev_sp.spine_pts[-1], sp.spine_pts[0]
                d_gap = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                if d_gap > 1.2:
                    _, t0, _, _ = _span_end_kinematics(prev_sp, "end")
                    _, t1_out, _, _ = _span_end_kinematics(sp, "start")
                    n_b = max(3, min(10, int(round(d_gap)) + 1))
                    b_pts = _hermite_bridge_xy(p0, t0, p1, -t1_out, n_pts=n_b)
                    if len(b_pts) > 2:
                        bi = b_pts[1:-1]
                        frac = np.linspace(0.0, 1.0, len(b_pts))[1:-1]
                        # Smooth cosine interpolation across regime transition
                        c_f = 0.5 * (1.0 - np.cos(math.pi * frac))
                        b_wl = prev_sp.wl[-1] + (sp.wl[0] - prev_sp.wl[-1]) * c_f
                        b_wr = prev_sp.wr[-1] + (sp.wr[0] - prev_sp.wr[-1]) * c_f
                        b_bw = prev_sp.boundary_weight[-1] + (sp.boundary_weight[0] - prev_sp.boundary_weight[-1]) * c_f
                        b_cf = prev_sp.confidence[-1] + (sp.confidence[0] - prev_sp.confidence[-1]) * c_f
                        b_ps = prev_sp.pos_std[-1] + (sp.pos_std[0] - prev_sp.pos_std[-1]) * c_f
                        b_ws = prev_sp.width_std[-1] + (sp.width_std[0] - prev_sp.width_std[-1]) * c_f
                        # Compute left/right normals along bridge for smooth contour interpolation
                        bd = np.gradient(b_pts, axis=0)[1:-1]
                        bm = np.maximum(np.hypot(bd[:, 0], bd[:, 1]), 1e-6)
                        bn_l = np.column_stack([-bd[:, 1] / bm, bd[:, 0] / bm])
                        pts_l.append(bi)
                        lp_l.append(bi + bn_l * b_wl[:, None])
                        rp_l.append(bi - bn_l * b_wr[:, None])
                        wl_l.append(b_wl)
                        wr_l.append(b_wr)
                        bw_l.append(b_bw)
                        cf_l.append(b_cf)
                        ps_l.append(b_ps)
                        ws_l.append(b_ws)

            pts_l.append(sp.spine_pts)
            lp_l.append(sp.left_pts)
            rp_l.append(sp.right_pts)
            wl_l.append(sp.wl)
            wr_l.append(sp.wr)
            bw_l.append(sp.boundary_weight)
            cf_l.append(sp.confidence)
            ps_l.append(sp.pos_std)
            ws_l.append(sp.width_std)

        all_pts = np.vstack(pts_l)
        all_lp = np.vstack(lp_l)
        all_rp = np.vstack(rp_l)
        all_wl = np.concatenate(wl_l)
        all_wr = np.concatenate(wr_l)
        all_bw = np.concatenate(bw_l)
        all_cf = np.concatenate(cf_l)
        all_ps = np.concatenate(ps_l)
        all_ws = np.concatenate(ws_l)

        # Smooth boundary_weight over transition_blend_px so regime switches are genuinely continuous
        if len(all_bw) >= 7 and np.max(all_bw) > 0.7 and np.min(all_bw) < 0.3:
            half_k = max(2, int(round(cfg.transition_blend_px * 0.5)))
            xs_k = np.linspace(-1.0, 1.0, 2 * half_k + 1)
            ker = np.exp(-2.5 * xs_k * xs_k)
            ker /= ker.sum()
            all_bw = np.convolve(np.pad(all_bw, half_k, mode="edge"), ker, mode="valid")
            # Gently regularize widths across transition points
            trans_m = (all_bw > 0.10) & (all_bw < 0.90)
            if np.any(trans_m):
                sm_wl = np.convolve(np.pad(all_wl, half_k, mode="edge"), ker, mode="valid")
                sm_wr = np.convolve(np.pad(all_wr, half_k, mode="edge"), ker, mode="valid")
                all_wl = np.where(trans_m, sm_wl, all_wl)
                all_wr = np.where(trans_m, sm_wr, all_wr)

        sid = f"hyb_{w_counter:03d}"
        w_counter += 1
        return UnifiedEvidenceSpan(
            span_id=sid,
            spine_pts=all_pts,
            left_pts=all_lp,
            right_pts=all_rp,
            wl=all_wl,
            wr=all_wr,
            boundary_weight=np.clip(all_bw, 0.0, 1.0),
            confidence=all_cf,
            pos_std=all_ps,
            width_std=all_ws,
            closed=is_closed,
            start_is_torn_rim=chain_parts[0].start_is_torn_rim,
            end_is_torn_rim=chain_parts[-1].end_is_torn_rim,
            start_torn_region=chain_parts[0].start_torn_region,
            end_torn_region=chain_parts[-1].end_torn_region,
            source_ids=src_ids,
        )

    def _trace(start_i: int, enter_e: Literal["start", "end"], expect_closed: bool) -> None:
        parts: list[UnifiedEvidenceSpan] = []
        curr_i, curr_e = start_i, enter_e
        is_cl = False
        while True:
            if curr_i in visited:
                if curr_i == start_i and curr_e == enter_e:
                    is_cl = True
                break
            visited.add(curr_i)
            parts.append(_orient_unified_span(open_spans[curr_i], curr_e))
            exit_e: Literal["start", "end"] = "end" if curr_e == "start" else "start"
            if (curr_i, exit_e) not in seam_links:
                break
            nxt_i, nxt_e = seam_links[(curr_i, exit_e)]
            if nxt_i == start_i and nxt_e == enter_e:
                is_cl = True
                break
            curr_i, curr_e = nxt_i, nxt_e  # type: ignore[assignment]
        if parts:
            welded.append(_concat_with_smooth_transition(parts, is_cl or expect_closed))

    # Open chains first
    for i in range(len(open_spans)):
        if i in visited:
            continue
        if (i, "start") not in seam_links:
            _trace(i, "start", False)
        elif (i, "end") not in seam_links:
            _trace(i, "end", False)
    # Any remaining pure cycles
    for i in range(len(open_spans)):
        if i in visited:
            continue
        _trace(i, "start", True)

    return welded


def _classify_regime(bw: float) -> EvidenceRegime:
    if bw >= 0.70:
        return "opposed_boundary"
    if bw <= 0.25:
        return "subpixel_ridge"
    return "transition"


def _summarize_regime_segments(
    arc_u: np.ndarray,
    bw: np.ndarray,
    pos_std: np.ndarray,
    width_std: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compress per-sample regime weights into clean ``regime_segments`` and compact ``evidence_profile``."""
    n = len(arc_u)
    if n == 0:
        return [], []
    regimes = [_classify_regime(float(x)) for x in bw]
    segs: list[dict[str, Any]] = []
    cur_r = regimes[0]
    i0 = 0
    for i in range(1, n):
        if regimes[i] != cur_r:
            segs.append(
                {
                    "u_start": round(float(arc_u[i0]), 4),
                    "u_end": round(float(arc_u[i]), 4),
                    "regime": cur_r,
                    "mean_boundary_weight": round(float(np.mean(bw[i0 : i + 1])), 3),
                    "mean_pos_std": round(float(np.mean(pos_std[i0 : i + 1])), 3),
                    "mean_width_std": round(float(np.mean(width_std[i0 : i + 1])), 3),
                }
            )
            cur_r = regimes[i]
            i0 = i
    segs.append(
        {
            "u_start": round(float(arc_u[i0]), 4),
            "u_end": round(float(arc_u[-1]), 4),
            "regime": cur_r,
            "mean_boundary_weight": round(float(np.mean(bw[i0:])), 3),
            "mean_pos_std": round(float(np.mean(pos_std[i0:])), 3),
            "mean_width_std": round(float(np.mean(width_std[i0:])), 3),
        }
    )

    step = max(1, n // 48)
    idxs = sorted(set(list(range(0, n, step)) + [n - 1]))
    prof = [
        {
            "u": round(float(arc_u[k]), 4),
            "regime": regimes[k],
            "boundary_weight": round(float(bw[k]), 3),
            "pos_std": round(float(pos_std[k]), 3),
            "width_std": round(float(width_std[k]), 3),
        }
        for k in idxs
    ]
    return segs, prof


def _fit_joint_hybrid_stroke(
    pts: np.ndarray,
    l_obs: np.ndarray,
    r_obs: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    bw: np.ndarray,
    pos_std: np.ndarray,
    width_std: np.ndarray,
    cusp_idxs: list[int],
    *,
    closed: bool,
    tol_px: float,
) -> tuple[list[KnotSpec], list[WidthSample], list[dict[str, Any]], list[dict[str, Any]]]:
    """Jointly fit continuous piecewise-Hobby G2 centreline and asymmetric widths across both evidence regimes.

    - Opposed-boundary samples (``bw >= 0.5``) receive exact contour projection onto ``(l_obs, r_obs)``.
    - Subpixel-ridge samples (``bw < 0.5``) retain regularized cross-sectional intensity widths.
    - Transition samples blend smoothly with no width or tangent jump.
    """
    # Filter opposed-boundary observation points to only those where boundary evidence actually exists
    has_b = bw >= 0.45
    l_b = l_obs[has_b] if np.any(has_b) else np.empty((0, 2), dtype=np.float64)
    r_b = r_obs[has_b] if np.any(has_b) else np.empty((0, 2), dtype=np.float64)

    # First fit piecewise Hobby G2 knots preserving sharp cusps
    knots, wp_init = _fit_piecewise_hobby_with_cusps(
        pts, l_b, r_b, wl, wr, cusp_idxs, closed=closed, tol_px=tol_px
    )
    if len(knots) < 2:
        return knots, wp_init, [], []

    # Jointly re-evaluate asymmetric width along the fitted spline blending boundary projection & ridge profile
    segs = solve_hobby_spline(knots, closed=closed)
    if not segs:
        return knots, wp_init, [], []
    zs, tans, s_arc = sample_spine_uniform(segs, n_samples=max(24, min(140, len(pts))))
    tot_len = max(float(s_arc[-1]), 1e-6)
    u_vals = s_arc / tot_len
    sp_xy = np.column_stack([zs.real, zs.imag])

    # Map each fitted spine sample to nearest unified observation sample
    obs_tree = cKDTree(pts)
    _, nn_obs = obs_tree.query(sp_xy)
    bw_u = bw[nn_obs]
    ps_u = pos_std[nn_obs]
    ws_u = width_std[nn_obs]
    wl_u = wl[nn_obs].copy()
    wr_u = wr[nn_obs].copy()

    # Refine opposed-boundary width projection strictly where boundary_weight > 0.25
    if len(l_b) >= 2 and len(r_b) >= 2:
        t_l = cKDTree(l_b)
        t_r = cKDTree(r_b)
        n_l = np.column_stack([-tans.imag, tans.real])
        for k in range(len(sp_xy)):
            w_blend = float(bw_u[k])
            if w_blend <= 0.25:
                continue
            dl, il = t_l.query(sp_xy[k])
            dr, ir = t_r.query(sp_xy[k])
            vl = l_b[int(il)] - sp_xy[k]
            vr = r_b[int(ir)] - sp_xy[k]
            proj_l = abs(float(np.dot(vl, n_l[k])))
            proj_r = abs(float(np.dot(vr, -n_l[k])))
            if dl < max(wl_u[k] * 1.9 + 1.8, 3.0) and proj_l > 0.25:
                wl_u[k] = (1.0 - w_blend) * wl_u[k] + w_blend * float(min(proj_l, wl_u[k] * 1.6 + 1.0))
            if dr < max(wr_u[k] * 1.9 + 1.8, 3.0) and proj_r > 0.25:
                wr_u[k] = (1.0 - w_blend) * wr_u[k] + w_blend * float(min(proj_r, wr_u[k] * 1.6 + 1.0))

    # Confidence-weighted smoothing across transitions so pressure varies continuously
    if len(wl_u) >= 5:
        ker = np.array([0.12, 0.22, 0.32, 0.22, 0.12])
        wl_sm = np.convolve(np.pad(wl_u, 2, mode="edge"), ker, mode="valid")
        wr_sm = np.convolve(np.pad(wr_u, 2, mode="edge"), ker, mode="valid")
        # Stronger smoothing in ridge/transition zones, lighter on sharp opposed boundaries
        sm_alpha = np.clip(0.35 + 0.55 * (1.0 - bw_u), 0.35, 0.90)
        wl_u = (1.0 - sm_alpha) * wl_u + sm_alpha * wl_sm
        wr_u = (1.0 - sm_alpha) * wr_u + sm_alpha * wr_sm

    n_wp = max(5, min(28, int(round(tot_len / 12.0)) + 2))
    sample_idx = np.unique(np.linspace(0, len(u_vals) - 1, n_wp).round().astype(int))
    wp = [
        WidthSample(
            u=round(float(u_vals[k]), 4),
            wl=round(max(0.30, float(wl_u[k])), 3),
            wr=round(max(0.30, float(wr_u[k])), 3),
        )
        for k in sample_idx
    ]
    if wp[0].u > 0.0:
        wp[0].u = 0.0
    if wp[-1].u < 1.0:
        wp[-1].u = 1.0

    reg_segs, ev_prof = _summarize_regime_segments(u_vals, bw_u, ps_u, ws_u)
    return knots, wp, reg_segs, ev_prof


def recover_hybrid_from_alpha(
    alpha: np.ndarray,
    *,
    name: str = "recovered_hybrid",
    cfg: HybridConfig | None = None,
    missing_regions: Sequence[MissingRegionSpec] | None = None,
    ink_result: InkExtractionResult | None = None,
) -> HybridRecoveryResult:
    """Recover continuous variable-width strokes via the hybrid opposed-boundary + subpixel-ridge model."""
    cfg = cfg or HybridConfig()
    cf_cfg = cfg.to_contour_first_config()
    h, w = alpha.shape
    regions = list(missing_regions or [])

    # 1. Extract native-resolution subpixel contours & opposed-boundary ribbons
    raw_contours, img2bez_stats = _extract_raw_closed_contours(alpha, cf_cfg)
    arcs = _segment_contours_into_arcs(raw_contours, alpha, regions, cf_cfg)
    boundary_ribbons = _pair_opposed_boundary_arcs(arcs, alpha, regions, cf_cfg)

    # 2. Extract Steger subpixel intensity-ridge spans where opposed boundaries are unresolved
    ridge_spans = extract_subpixel_ridge_spans(alpha, boundary_ribbons, arcs, cfg, missing_regions=regions)

    # 3. Unify into one observation space and smoothly weld non-crossing regime transitions
    raw_unified = _ribbons_to_unified_spans(boundary_ribbons) + ridge_spans
    unified_spans = _weld_continuous_regime_transitions(raw_unified, alpha, cfg)

    # 4. Run explicit ambiguous-zone clustering & K-best global continuation across ALL unified spans
    closed_spans = [s for s in unified_spans if s.closed]
    open_spans = [s for s in unified_spans if not s.closed]
    span_map = {s.span_id: s for s in unified_spans}
    ribbon_views = [s.to_ribbon() for s in open_spans]
    ribbon_view_map = {r.ribbon_id: r for r in ribbon_views}

    arm_states = []
    for rv in ribbon_views:
        if len(rv.spine_pts) >= 2:
            arm_states.append(_measure_ribbon_end(rv, "start"))
            arm_states.append(_measure_ribbon_end(rv, "end"))
    arm_state_map = {e.arm_id: e for e in arm_states}

    ambiguous_zones: list[AmbiguousZone] = []
    z_counter = 0

    # Explicit torn-rim zones (never fused upstream!)
    for e in arm_states:
        if e.is_torn_rim:
            ew = float(e.wl + e.wr)
            ambiguous_zones.append(
                AmbiguousZone(
                    zone_id=f"z{z_counter:03d}",
                    kind="torn_boundary",
                    center=(round(float(e.point[0]), 2), round(float(e.point[1]), 2)),
                    radius=max(3.5, round(ew * 0.7, 2)),
                    ribbon_ends=[e.arm_id],
                    confidence=round(e.confidence, 3),
                    region_id=e.torn_region,
                    notes="Hybrid stroke end truncated at torn/masked boundary; held open upstream.",
                )
            )
            z_counter += 1

    # Cluster non-torn endpoints into crossing / grazing / cusp / faded zones
    non_torn = [e for e in arm_states if not e.is_torn_rim]
    G = nx.Graph()
    for idx in range(len(non_torn)):
        G.add_node(idx)
    for i in range(len(non_torn)):
        ei = non_torn[i]
        wi = float(ei.wl + ei.wr)
        for j in range(i + 1, len(non_torn)):
            ej = non_torn[j]
            wj = float(ej.wl + ej.wr)
            d = float(np.hypot(ei.point[0] - ej.point[0], ei.point[1] - ej.point[1]))
            if ei.ribbon.ribbon_id == ej.ribbon.ribbon_id:
                # Only link opposite ends of a wide grazing overlap core to unify the grazing crossing zone
                if ei.ribbon.length > max(24.0, 2.2 * max(wi, wj)):
                    continue
                if d > max(26.0, 2.2 * max(wi, wj)):
                    continue
            same_dir = float(np.dot(ei.tangent_in, ej.tangent_in)) > 0.72
            if same_dir and max(wi, wj) < 4.5 and d > max(5.5, 1.35 * (wi + wj)):
                continue
            max_r = max(7.5, min(26.0, 1.55 * max(wi, wj) + 2.5))
            if ei.ribbon.ribbon_id == ej.ribbon.ribbon_id:
                max_r = max(max_r, 2.2 * max(wi, wj))
            if d > max_r:
                continue
            probes = np.array([ei.point + f * (ej.point - ei.point) for f in (0.25, 0.50, 0.75)], dtype=np.float64)
            a_vals = _sample_alpha_bilinear(alpha, probes)
            if float(np.min(a_vals)) >= cfg.min_interior_alpha * 0.72 or d <= 5.5:
                G.add_edge(i, j)
            elif d <= 14.0 and (ei.confidence < 0.55 or ej.confidence < 0.55):
                if float(np.dot(ei.tangent_in, ej.tangent_out)) > 0.75:
                    G.add_edge(i, j)

    crossings: list[CrossingSpec] = []
    x_counter = 0
    arm_partner: dict[str, tuple[str, str, CrossingSpec | None]] = {}
    internal_core_spans: set[str] = set()

    for comp in nx.connected_components(G):
        c_ends = [non_torn[idx] for idx in sorted(comp)]
        if len(c_ends) == 1:
            e = c_ends[0]
            if e.confidence < cfg.faded_confidence_thresh:
                ambiguous_zones.append(
                    AmbiguousZone(
                        zone_id=f"z{z_counter:03d}",
                        kind="faded_ink",
                        center=(round(float(e.point[0]), 2), round(float(e.point[1]), 2)),
                        radius=4.5,
                        ribbon_ends=[e.arm_id],
                        confidence=round(e.confidence, 3),
                        notes="Low-confidence faded stroke end.",
                    )
                )
                z_counter += 1
            continue

        # Exclude short internal core spans trapped wholly inside one crossing/grazing cluster
        if len(c_ends) >= 4:
            span_end_counts: dict[str, int] = {}
            for e in c_ends:
                rid_e = e.ribbon.ribbon_id
                span_end_counts[rid_e] = span_end_counts.get(rid_e, 0) + 1
            trapped: set[str] = set()
            for rid, cnt in span_end_counts.items():
                if cnt >= 2:
                    r_obj = ribbon_view_map[rid]
                    w_med = float(np.median(r_obj.wl + r_obj.wr)) if len(r_obj.wl) else 2.0
                    if r_obj.length <= max(18.0, 2.2 * w_med):
                        trapped.add(rid)
            if trapped:
                filtered = [e for e in c_ends if e.ribbon.ribbon_id not in trapped]
                if len(filtered) >= 2:
                    internal_core_spans.update(trapped)
                    c_ends = filtered

        cx = float(np.mean([e.point[0] for e in c_ends]))
        cy = float(np.mean([e.point[1] for e in c_ends]))
        rad = max(4.0, max(float(np.hypot(e.point[0] - cx, e.point[1] - cy)) for e in c_ends) + 1.5)
        min_conf = min(e.confidence for e in c_ends)

        if len(c_ends) == 2:
            ea, eb = c_ends[0], c_ends[1]
            wa, wb = float(ea.wl + ea.wr), float(eb.wl + eb.wr)
            d_ab = float(np.hypot(ea.point[0] - eb.point[0], ea.point[1] - eb.point[1]))
            dot_in = float(np.clip(np.dot(ea.tangent_in, eb.tangent_in), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(np.clip(-dot_in, -1.0, 1.0)))
            w_rat = abs(math.log((wa + 0.5) / (wb + 0.5)))

            if d_ab <= max(7.5, 1.6 * max(wa, wb)) and turn_deg >= cfg.cusp_min_turn_deg and w_rat < 0.85:
                arm_partner[ea.arm_id] = (eb.arm_id, "cusp_corner", None)
                arm_partner[eb.arm_id] = (ea.arm_id, "cusp_corner", None)
                ambiguous_zones.append(
                    AmbiguousZone(
                        zone_id=f"z{z_counter:03d}",
                        kind="cusp",
                        center=(round(cx, 2), round(cy, 2)),
                        radius=round(rad, 2),
                        ribbon_ends=[ea.arm_id, eb.arm_id],
                        confidence=round(min_conf, 3),
                        notes=f"Legitimate sharp cusp retained as corner knot (turn={turn_deg:.1f}deg).",
                    )
                )
                z_counter += 1
                continue

            pair_c, _, _, _, _ = _global_ribbon_pair_cost(ea, eb, alpha)
            if pair_c < 2.6:
                arm_partner[ea.arm_id] = (eb.arm_id, "smooth_bridge", None)
                arm_partner[eb.arm_id] = (ea.arm_id, "smooth_bridge", None)
                if min_conf < cfg.faded_confidence_thresh:
                    ambiguous_zones.append(
                        AmbiguousZone(
                            zone_id=f"z{z_counter:03d}",
                            kind="faded_ink",
                            center=(round(cx, 2), round(cy, 2)),
                            radius=round(rad, 2),
                            ribbon_ends=[ea.arm_id, eb.arm_id],
                            confidence=round(min_conf, 3),
                            notes=f"Faded-ink bridge (cost={pair_c:.2f}).",
                        )
                    )
                    z_counter += 1
            continue

        # Multi-arm crossing / grazing contact: K-best pairing
        hyps, ent, ambiguous = _solve_zone_matchings(c_ends, alpha, cf_cfg)
        if not hyps:
            continue
        p0 = hyps[0].probability

        min_cross_deg = 90.0
        if hyps and len(hyps[0].pairs) >= 2:
            dirs = []
            for a_id, b_id in hyps[0].pairs:
                ea, eb = arm_state_map[a_id], arm_state_map[b_id]
                v = eb.point - ea.point
                nm = float(np.hypot(v[0], v[1]))
                dirs.append(v / nm if nm > 1e-4 else ea.tangent_in)
            for i in range(len(dirs)):
                for j in range(i + 1, len(dirs)):
                    ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(dirs[i], dirs[j]))))))
                    min_cross_deg = min(min_cross_deg, ang)

        is_grazing = min_cross_deg < cfg.grazing_angle_deg
        z_kind: Literal["crossing", "grazing_contact"] = "grazing_contact" if is_grazing else "crossing"
        x_kind = (
            "grazing_contact"
            if is_grazing
            else ("T_junction" if len(c_ends) == 3 else ("X_crossing" if len(c_ends) == 4 else "multi_crossing"))
        )
        x_arms = [
            CrossingArm(
                arm_id=e.arm_id,
                fragment_id=e.ribbon.ribbon_id,
                end=e.end,
                entry_point=(round(float(e.point[0]), 2), round(float(e.point[1]), 2)),
                tangent_deg=round(math.degrees(math.atan2(float(e.tangent_out[1]), float(e.tangent_out[0]))), 2),
                curvature=round(float(e.curvature_in), 5),
                width_px=round(float(e.wl + e.wr), 3),
            )
            for e in c_ends
        ]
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
                notes=f"Hybrid {x_kind} (H={ent:.2f}, p0={p0:.2f}, ambiguous={ambiguous}).",
            )
        )
        z_counter += 1

        if hyps:
            for a_id, b_id in hyps[0].pairs:
                arm_partner[a_id] = (b_id, "crossing_bridge", xspec)
                arm_partner[b_id] = (a_id, "crossing_bridge", xspec)

    # 5. Thread unified spans into continuous multi-regime latent strokes & fit jointly
    visited: set[str] = set(internal_core_spans)
    strokes: list[StrokeSpec] = []
    s_idx = 0
    total_samples = 0
    n_bound_s = 0
    n_trans_s = 0
    n_ridge_s = 0
    multi_regime_strokes = 0
    total_regime_switches = 0

    def _emit_hybrid_stroke(
        pts: np.ndarray,
        l_obs: np.ndarray,
        r_obs: np.ndarray,
        wl: np.ndarray,
        wr: np.ndarray,
        bw: np.ndarray,
        ps: np.ndarray,
        ws: np.ndarray,
        cusp_idxs: list[int],
        closed: bool,
        x_ids: list[str],
        src_span_ids: list[str],
        n_bridges: int,
        start_torn: bool,
        end_torn: bool,
        mean_conf: float,
    ) -> None:
        nonlocal s_idx, total_samples, n_bound_s, n_trans_s, n_ridge_s, multi_regime_strokes, total_regime_switches
        if len(pts) < 2:
            return
        L = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
        if L < cfg.min_stroke_length_px:
            return
        knots, wp, reg_segs, ev_prof = _fit_joint_hybrid_stroke(
            pts, l_obs, r_obs, wl, wr, bw, ps, ws, cusp_idxs, closed=closed, tol_px=cfg.knot_fit_tol_px
        )
        if len(knots) < 2:
            return

        # Tally evidence-regime fractions
        for b_v in bw:
            total_samples += 1
            r_lbl = _classify_regime(float(b_v))
            if r_lbl == "opposed_boundary":
                n_bound_s += 1
            elif r_lbl == "transition":
                n_trans_s += 1
            else:
                n_ridge_s += 1
        distinct_reg = {seg["regime"] for seg in reg_segs}
        switches = max(0, len(reg_segs) - 1)
        if len(distinct_reg) >= 2:
            multi_regime_strokes += 1
        total_regime_switches += switches

        sid = f"s{s_idx:03d}"
        s_idx += 1
        full_w = wl + wr
        # Retain observed boundary contours where boundary_weight >= 0.5
        has_b = bw >= 0.5
        l_sub = []
        r_sub = []
        if np.any(has_b):
            l_b_pts = l_obs[has_b]
            r_b_pts = r_obs[has_b]
            step_sub = max(1, len(l_b_pts) // 120)
            l_sub = [[round(float(x), 2), round(float(y), 2)] for x, y in l_b_pts[::step_sub]]
            r_sub = [[round(float(x), 2), round(float(y), 2)] for x, y in r_b_pts[::step_sub]]

        mean_bw = float(np.mean(bw))
        primary_regime = _classify_regime(mean_bw)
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
                "recovery_method": "hybrid",
                "primary_regime": primary_regime,
                "mean_boundary_weight": round(mean_bw, 3),
                "regime_switch_count": switches,
                "regime_segments": reg_segs,
                "evidence_profile": ev_prof,
                "mean_pos_std_px": round(float(np.mean(ps)), 3),
                "mean_width_std_px": round(float(np.mean(ws)), 3),
                "span_ids": src_span_ids,
                "crossing_ids": sorted(set(x_ids)),
                "inferred_bridge_count": n_bridges,
                "cusp_count": len(cusp_idxs),
                "mean_confidence": round(mean_conf, 3),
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

    for sp in closed_spans:
        visited.add(sp.span_id)
        _emit_hybrid_stroke(
            sp.spine_pts,
            sp.left_pts,
            sp.right_pts,
            sp.wl,
            sp.wr,
            sp.boundary_weight,
            sp.pos_std,
            sp.width_std,
            [],
            True,
            [],
            list(sp.source_ids),
            0,
            False,
            False,
            float(np.mean(sp.confidence)),
        )

    def _trace_span_chain(start_id: str, start_enter: Literal["start", "end"], expect_closed: bool) -> None:
        pts_p: list[np.ndarray] = []
        lp_p: list[np.ndarray] = []
        rp_p: list[np.ndarray] = []
        wl_p: list[np.ndarray] = []
        wr_p: list[np.ndarray] = []
        bw_p: list[np.ndarray] = []
        ps_p: list[np.ndarray] = []
        ws_p: list[np.ndarray] = []
        cusp_idxs: list[int] = []
        x_ids: list[str] = []
        src_ids: list[str] = []
        confs: list[float] = []
        n_bridges = 0
        running_len = 0

        curr_id, enter_e = start_id, start_enter
        is_closed = False
        first_torn = False
        last_torn = False

        while True:
            if curr_id in visited:
                if curr_id == start_id and enter_e == start_enter:
                    is_closed = True
                break
            visited.add(curr_id)
            sp = _orient_unified_span(span_map[curr_id], enter_e)
            src_ids.extend(sp.source_ids)
            if not pts_p:
                first_torn = sp.start_is_torn_rim
            last_torn = sp.end_is_torn_rim

            pts_p.append(sp.spine_pts)
            lp_p.append(sp.left_pts)
            rp_p.append(sp.right_pts)
            wl_p.append(sp.wl)
            wr_p.append(sp.wr)
            bw_p.append(sp.boundary_weight)
            ps_p.append(sp.pos_std)
            ws_p.append(sp.width_std)
            confs.append(float(np.mean(sp.confidence)))
            running_len += len(sp.spine_pts)

            exit_e: Literal["start", "end"] = "end" if enter_e == "start" else "start"
            exit_arm = f"{curr_id}:{exit_e}"
            if exit_arm not in arm_partner:
                break

            partner_arm, link_kind, xspec = arm_partner[exit_arm]
            if xspec is not None:
                x_ids.append(xspec.id)
            nxt_id, nxt_enter = partner_arm.split(":")
            assert nxt_enter in ("start", "end")

            if link_kind == "cusp_corner":
                ea = arm_state_map[exit_arm]
                eb = arm_state_map[partner_arm]
                apex = 0.5 * (ea.point + eb.point)
                pts_p.append(apex[None, :])
                lp_p.append(apex[None, :])
                rp_p.append(apex[None, :])
                wl_p.append(np.array([0.5 * (float(sp.wl[-1]) + eb.wr)]))
                wr_p.append(np.array([0.5 * (float(sp.wr[-1]) + eb.wl)]))
                bw_p.append(np.array([float(sp.boundary_weight[-1])]))
                ps_p.append(np.array([0.25]))
                ws_p.append(np.array([0.30]))
                cusp_idxs.append(running_len)
                running_len += 1
            else:
                n_bridges += 1
                ea = arm_state_map[exit_arm]
                eb = arm_state_map[partner_arm]
                sp_nxt = _orient_unified_span(span_map[nxt_id], nxt_enter)  # type: ignore[arg-type]
                b_pts = _hermite_bridge_xy(sp.spine_pts[-1], ea.tangent_in, sp_nxt.spine_pts[0], eb.tangent_out, n_pts=8)
                if len(b_pts) > 2:
                    bi = b_pts[1:-1]
                    frac = np.linspace(0.0, 1.0, len(b_pts))[1:-1]
                    c_f = 0.5 * (1.0 - np.cos(math.pi * frac))
                    b_wl = float(sp.wl[-1]) + (float(sp_nxt.wl[0]) - float(sp.wl[-1])) * c_f
                    b_wr = float(sp.wr[-1]) + (float(sp_nxt.wr[0]) - float(sp.wr[-1])) * c_f
                    b_bw = float(sp.boundary_weight[-1]) + (float(sp_nxt.boundary_weight[0]) - float(sp.boundary_weight[-1])) * c_f
                    # Crossing core has explicitly elevated positional/width uncertainty
                    b_ps = np.full(len(bi), 0.55, dtype=np.float64)
                    b_ws = np.full(len(bi), 0.50, dtype=np.float64)
                    pts_p.append(bi)
                    lp_p.append(bi)
                    rp_p.append(bi)
                    wl_p.append(b_wl)
                    wr_p.append(b_wr)
                    bw_p.append(b_bw)
                    ps_p.append(b_ps)
                    ws_p.append(b_ws)
                    running_len += len(bi)

            if nxt_id == start_id and nxt_enter == start_enter:
                is_closed = True
                break
            curr_id, enter_e = nxt_id, nxt_enter  # type: ignore[assignment]

        _emit_hybrid_stroke(
            np.vstack(pts_p),
            np.vstack(lp_p),
            np.vstack(rp_p),
            np.concatenate(wl_p),
            np.concatenate(wr_p),
            np.concatenate(bw_p),
            np.concatenate(ps_p),
            np.concatenate(ws_p),
            cusp_idxs,
            is_closed or expect_closed,
            x_ids,
            src_ids,
            n_bridges,
            first_torn,
            last_torn,
            float(np.mean(confs)) if confs else 1.0,
        )

    for sp in open_spans:
        if sp.span_id in visited:
            continue
        if f"{sp.span_id}:start" not in arm_partner:
            _trace_span_chain(sp.span_id, "start", False)
        elif f"{sp.span_id}:end" not in arm_partner:
            _trace_span_chain(sp.span_id, "end", False)
    for sp in open_spans:
        if sp.span_id in visited:
            continue
        _trace_span_chain(sp.span_id, "start", True)

    denom_s = max(total_samples, 1)
    regime_stats = {
        "boundary_ribbon_count": len(boundary_ribbons),
        "ridge_span_count": len(ridge_spans),
        "unified_span_count": len(unified_spans),
        "recovered_stroke_count": len(strokes),
        "multi_regime_stroke_count": multi_regime_strokes,
        "regime_switch_count": total_regime_switches,
        "opposed_boundary_fraction": round(n_bound_s / denom_s, 4),
        "transition_fraction": round(n_trans_s / denom_s, 4),
        "subpixel_ridge_fraction": round(n_ridge_s / denom_s, 4),
    }

    doc = DeplumeDocument(
        name=name,
        description="Recovered via deplume hybrid inverse pen-stroke model (opposed boundaries + subpixel ridges)",
        canvas=CanvasSpec(width=float(w), height=float(h)),
        pens=[PenSpec(id="recovered_var", kind="variable_width")],
        strokes=strokes,
        rules=[],
        crossings=crossings,
        missing_regions=regions,
        metadata={
            "recovery_method": "hybrid",
            "contour_frontend": cfg.frontend,
            "regime_stats": regime_stats,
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
    return HybridRecoveryResult(
        document=doc,
        ink=ink_result,
        arcs=arcs,
        boundary_ribbons=boundary_ribbons,
        ridge_spans=ridge_spans,
        unified_spans=unified_spans,
        ambiguous_zones=ambiguous_zones,
        regime_stats=regime_stats,
    )


def recover_hybrid_from_image(
    image_path: Path | str,
    *,
    name: str | None = None,
    cfg: HybridConfig | None = None,
    missing_regions: Sequence[MissingRegionSpec] | None = None,
) -> HybridRecoveryResult:
    """Load a raster image at native resolution, extract ink, and run hybrid inverse pen-stroke recovery."""
    cfg = cfg or HybridConfig()
    p = Path(image_path)
    gray = load_grayscale(p)
    ink = extract_ink_otsu(gray) if cfg.preprocess_mode == "otsu" else extract_ink_adaptive(gray)
    return recover_hybrid_from_alpha(
        ink.alpha,
        name=name or p.stem,
        cfg=cfg,
        missing_regions=missing_regions,
        ink_result=ink,
    )
