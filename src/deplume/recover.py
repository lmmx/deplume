"""Inverse stroke, variable-width, and multi-hypothesis crossing recovery.

Recovers editable Hobby G2 spines, continuous C2 width profiles, terminals,
and explicit crossing decompositions (preserving ranked alternative hypotheses
and uncertainty entropy where opaque crossings are genuinely ambiguous).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt, map_coordinates
from skimage.morphology import remove_small_objects, skeletonize

from .geometry import CubicSeg, solve_hobby_spline, wrap_pi
from .preprocess import (
    InkExtractionResult,
    extract_ink_adaptive,
    extract_ink_otsu,
    load_grayscale,
    run_img2bez_outline,
)
from .schema import (
    CanvasSpec,
    CrossingArm,
    CrossingHypothesis,
    CrossingSpec,
    DeplumeDocument,
    KnotSpec,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)


@dataclass
class RecoveryConfig:
    """Configuration and ablation switches for inverse stroke/crossing recovery."""

    supersample: int = 2
    preprocess_mode: Literal["adaptive", "otsu"] = "adaptive"
    frontend: Literal["raster", "img2bez"] = "raster"
    img2bez_bin: str | None = None
    min_component_area_px: float = 12.0
    spur_ratio: float = 1.65
    spur_min_px: float = 4.0
    cluster_junctions: bool = True
    cluster_ratio: float = 2.6
    h_bridge_ratio: float = 4.6
    max_cluster_bridge_px: float = 38.0
    arm_window_px: float = 18.0
    # Continuation cost weights
    w_tangent: float = 2.8
    w_cocirc: float = 2.2
    w_bend: float = 1.4
    w_curvature: float = 0.6
    w_width: float = 2.6
    use_width_cost: bool = True
    unpaired_penalty: float = 2.4
    softmax_temp: float = 0.85
    ambiguity_prob_thresh: float = 0.78
    ambiguity_gap_thresh: float = 0.35
    bridge_occluded_widths: bool = True
    min_stroke_length_px: float = 6.0
    knot_fit_tol_px: float = 1.35


@dataclass
class RawFragment:
    frag_id: str
    u_node: int
    v_node: int
    pts: np.ndarray  # (N, 2) float64 in original pixel coordinates (x, y)
    radii: np.ndarray  # (N,) half-width from EDT in px
    wl: np.ndarray  # (N,) left half-width in px
    wr: np.ndarray  # (N,) right half-width in px
    closed: bool = False

    @property
    def length(self) -> float:
        if len(self.pts) < 2:
            return 0.0
        return float(np.hypot(np.diff(self.pts[:, 0]), np.diff(self.pts[:, 1])).sum())


@dataclass
class RecoveryResult:
    document: DeplumeDocument
    ink: InkExtractionResult
    fragments: list[RawFragment] = field(default_factory=list)
    img2bez_stats: dict | None = None


def _raycast_asymmetric_widths(
    alpha: np.ndarray,
    pts_xy: np.ndarray,
    edt_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine left/right half-widths via sub-pixel normal ray-casting, bounded by EDT."""
    n = len(pts_xy)
    if n < 2:
        return edt_r.copy(), edt_r.copy()

    h, w = alpha.shape
    dx = np.gradient(pts_xy[:, 0])
    dy = np.gradient(pts_xy[:, 1])
    mag = np.maximum(np.hypot(dx, dy), 1e-8)
    # Left normal in image coords (x right, y down): N_L = (-dy, dx) / mag
    nx = -dy / mag
    ny = dx / mag

    wl = edt_r.copy()
    wr = edt_r.copy()
    for i in range(n):
        r0 = float(edt_r[i])
        max_d = max(2.2, min(r0 * 1.45 + 1.2, r0 + 5.0))
        steps = np.linspace(0.0, max_d, max(8, int(math.ceil(max_d * 3.0))))
        for sign, arr in ((1.0, wl), (-1.0, wr)):
            qx = pts_xy[i, 0] + sign * nx[i] * steps - 0.5
            qy = pts_xy[i, 1] + sign * ny[i] * steps - 0.5
            # map_coordinates expects (row=y, col=x) in 0-indexed array coordinates
            vals = map_coordinates(alpha, [qy, qx], order=1, mode="constant", cval=0.0)
            below = np.where(vals < 0.45)[0]
            if len(below) > 0:
                idx = int(below[0])
                if idx == 0:
                    dist = max(0.35, r0 * 0.5)
                else:
                    v0, v1 = float(vals[idx - 1]), float(vals[idx])
                    frac = (v0 - 0.45) / max(v0 - v1, 1e-6)
                    dist = float(steps[idx - 1] + np.clip(frac, 0.0, 1.0) * (steps[idx] - steps[idx - 1]))
                # Clamp softly near EDT to prevent crossing spikes
                arr[i] = float(np.clip(dist, max(0.35, r0 * 0.55), r0 * 1.35 + 0.6))
            else:
                arr[i] = max(0.35, r0)
    return wl, wr


def _extract_skeleton_graph(
    mask_ss: np.ndarray,
    edt_ss: np.ndarray,
    alpha_orig: np.ndarray,
    supersample: int,
) -> tuple[dict[int, tuple[float, float, float]], list[RawFragment]]:
    """Convert a 2D binary mask into an exact topological skeleton graph.

    Returns ``(nodes, fragments)`` where ``nodes[nid] = (x, y, radius_px)``.
    """
    skel = skeletonize(mask_ss)
    skel_i = skel.astype(np.int32)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)
    deg = convolve(skel_i, kernel, mode="constant", cval=0) * skel_i

    h, w = skel.shape
    node_map = np.full((h, w), -1, dtype=np.int32)
    nodes: dict[int, tuple[float, float, float]] = {}
    next_nid = 0

    def to_svg_xy(x_idx: float, y_idx: float) -> tuple[float, float]:
        return ((x_idx + 0.5) / supersample, (y_idx + 0.5) / supersample)

    # 1. Connected components of junction pixels (deg >= 3) -> single node each
    from scipy.ndimage import label as cc_label

    junc_lbl, n_junc = cc_label(deg >= 3, structure=np.ones((3, 3), dtype=int))
    for lbl in range(1, n_junc + 1):
        ys, xs = np.where(junc_lbl == lbl)
        rs = edt_ss[ys, xs]
        weights = np.maximum(rs, 0.5)
        cx_i = float(np.sum(xs * weights) / np.sum(weights))
        cy_i = float(np.sum(ys * weights) / np.sum(weights))
        cx, cy = to_svg_xy(cx_i, cy_i)
        r_px = float(np.max(rs)) / supersample
        node_map[ys, xs] = next_nid
        nodes[next_nid] = (cx, cy, r_px)
        next_nid += 1

    # 2. Endpoint pixels (deg == 1) -> single node each
    ep_ys, ep_xs = np.where(deg == 1)
    for y, x in zip(ep_ys, ep_xs):
        if node_map[y, x] >= 0:
            continue
        cx, cy = to_svg_xy(float(x), float(y))
        node_map[y, x] = next_nid
        nodes[next_nid] = (cx, cy, float(edt_ss[y, x]) / supersample)
        next_nid += 1

    # Helper to get 8-neighbors in skeleton
    nbr_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def skel_nbrs(y: int, x: int) -> list[tuple[int, int]]:
        out = []
        for dy, dx in nbr_offsets:
            ny, nx_ = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx_ < w and skel[ny, nx_]:
                out.append((ny, nx_))
        return out

    visited_edge_px = np.zeros((h, w), dtype=bool)
    fragments: list[RawFragment] = []
    frag_counter = 0

    def _finalize_frag(
        u_nid: int,
        v_nid: int,
        pix_chain: list[tuple[int, int]],
        closed: bool = False,
    ) -> None:
        nonlocal frag_counter
        pts = np.array([to_svg_xy(float(x), float(y)) for y, x in pix_chain], dtype=np.float64)
        rs = np.array([max(0.35, float(edt_ss[y, x]) / supersample) for y, x in pix_chain], dtype=np.float64)
        if not closed:
            # Snap exact endpoints to node centroids for clean topology
            pts[0] = [nodes[u_nid][0], nodes[u_nid][1]]
            pts[-1] = [nodes[v_nid][0], nodes[v_nid][1]]
        wl, wr = _raycast_asymmetric_widths(alpha_orig, pts, rs)
        fragments.append(
            RawFragment(
                frag_id=f"f{frag_counter:04d}",
                u_node=u_nid,
                v_node=v_nid,
                pts=pts,
                radii=rs,
                wl=wl,
                wr=wr,
                closed=closed,
            )
        )
        frag_counter += 1

    # 3. Trace all chains starting from node pixels into deg==2 pixels (and direct node-node links)
    direct_pairs: set[tuple[int, int]] = set()
    node_ys, node_xs = np.where(node_map >= 0)
    for sy, sx in zip(node_ys, node_xs):
        u_nid = int(node_map[sy, sx])
        for ny, nx_ in skel_nbrs(int(sy), int(sx)):
            n_lbl = int(node_map[ny, nx_])
            if n_lbl >= 0:
                if n_lbl != u_nid:
                    pair = (min(u_nid, n_lbl), max(u_nid, n_lbl))
                    if pair not in direct_pairs:
                        direct_pairs.add(pair)
                        _finalize_frag(u_nid, n_lbl, [(int(sy), int(sx)), (ny, nx_)], closed=False)
                continue
            if visited_edge_px[ny, nx_]:
                continue

            chain = [(int(sy), int(sx)), (ny, nx_)]
            visited_edge_px[ny, nx_] = True
            prev = (int(sy), int(sx))
            curr = (ny, nx_)
            end_nid = -1

            while True:
                nbrs = [p for p in skel_nbrs(curr[0], curr[1]) if p != prev]
                if not nbrs:
                    # Dead end (rare degenerate case)
                    end_nid = next_nid
                    cx_e, cy_e = to_svg_xy(float(curr[1]), float(curr[0]))
                    nodes[end_nid] = (cx_e, cy_e, float(edt_ss[curr[0], curr[1]]) / supersample)
                    next_nid += 1
                    break
                # Prefer hitting a node pixel if one is adjacent
                node_hits = [p for p in nbrs if node_map[p[0], p[1]] >= 0]
                if node_hits:
                    # Pick hit with different node if possible, unless self-loop has length >= 4
                    chosen = None
                    for p in node_hits:
                        if int(node_map[p[0], p[1]]) != u_nid:
                            chosen = p
                            break
                    if chosen is None and len(chain) >= 4:
                        chosen = node_hits[0]
                    if chosen is not None:
                        chain.append(chosen)
                        end_nid = int(node_map[chosen[0], chosen[1]])
                        break
                unvis = [p for p in nbrs if node_map[p[0], p[1]] < 0 and not visited_edge_px[p[0], p[1]]]
                if not unvis:
                    # Reached already-visited edge or closed back onto u_nid
                    if node_hits:
                        chain.append(node_hits[0])
                        end_nid = int(node_map[node_hits[0][0], node_hits[0][1]])
                    else:
                        end_nid = u_nid
                    break
                nxt = unvis[0]
                visited_edge_px[nxt[0], nxt[1]] = True
                chain.append(nxt)
                prev, curr = curr, nxt

            if end_nid >= 0 and len(chain) >= 2:
                _finalize_frag(u_nid, end_nid, chain, closed=False)

    # 4. Pure closed loops (all deg == 2, never touched a node pixel!)
    rem_ys, rem_xs = np.where((deg == 2) & (~visited_edge_px) & (node_map < 0))
    for sy, sx in zip(rem_ys, rem_xs):
        if visited_edge_px[sy, sx]:
            continue
        chain = [(int(sy), int(sx))]
        visited_edge_px[sy, sx] = True
        curr = (int(sy), int(sx))
        while True:
            nbrs = [
                p
                for p in skel_nbrs(curr[0], curr[1])
                if node_map[p[0], p[1]] < 0 and not visited_edge_px[p[0], p[1]]
            ]
            if not nbrs:
                break
            nxt = nbrs[0]
            visited_edge_px[nxt[0], nxt[1]] = True
            chain.append(nxt)
            curr = nxt
        if len(chain) >= 8:
            loop_nid = next_nid
            nodes[loop_nid] = (
                float(chain[0][1]) / supersample,
                float(chain[0][0]) / supersample,
                float(edt_ss[chain[0][0], chain[0][1]]) / supersample,
            )
            next_nid += 1
            _finalize_frag(loop_nid, loop_nid, chain, closed=True)

    return nodes, fragments


def _prune_spurs_and_contract(
    nodes: dict[int, tuple[float, float, float]],
    fragments: list[RawFragment],
    cfg: RecoveryConfig,
) -> tuple[dict[int, tuple[float, float, float]], list[RawFragment]]:
    """Remove salient-failed medial-axis spurs and contract degree-2 pass-through nodes."""
    frags = {f.frag_id: f for f in fragments}

    def node_inc() -> dict[int, list[str]]:
        inc: dict[int, list[str]] = {}
        for fid, f in frags.items():
            if f.closed:
                continue
            inc.setdefault(f.u_node, []).append(fid)
            inc.setdefault(f.v_node, []).append(fid)
        return inc

    # Iteratively prune short terminal spurs attached to degree>=3 junctions
    changed = True
    while changed:
        changed = False
        inc = node_inc()
        to_remove = []
        for fid, f in frags.items():
            if f.closed or f.u_node == f.v_node:
                continue
            du = len(inc.get(f.u_node, []))
            dv = len(inc.get(f.v_node, []))
            if (du == 1 and dv >= 3) or (dv == 1 and du >= 3):
                j_nid = f.v_node if dv >= 3 else f.u_node
                r_j = nodes[j_nid][2]
                if f.length <= max(cfg.spur_min_px, cfg.spur_ratio * r_j):
                    to_remove.append(fid)
        for fid in to_remove:
            frags.pop(fid, None)
            changed = True

        # Contract degree-2 nodes
        inc = node_inc()
        for nid, fids in list(inc.items()):
            if len(fids) != 2:
                continue
            f1_id, f2_id = fids[0], fids[1]
            if f1_id == f2_id or f1_id not in frags or f2_id not in frags:
                continue
            f1, f2 = frags[f1_id], frags[f2_id]
            if f1.u_node == f1.v_node or f2.u_node == f2.v_node:
                continue
            # Orient f1 so it ENDS at nid, and f2 so it STARTS at nid
            pts1, r1, wl1, wr1 = f1.pts, f1.radii, f1.wl, f1.wr
            u_new = f1.u_node
            if f1.u_node == nid:
                pts1, r1, wl1, wr1 = pts1[::-1], r1[::-1], wr1[::-1], wl1[::-1]
                u_new = f1.v_node
            pts2, r2, wl2, wr2 = f2.pts, f2.radii, f2.wl, f2.wr
            v_new = f2.v_node
            if f2.v_node == nid:
                pts2, r2, wl2, wr2 = pts2[::-1], r2[::-1], wr2[::-1], wl2[::-1]
                v_new = f2.u_node

            merged_pts = np.vstack([pts1, pts2[1:]])
            merged_r = np.concatenate([r1, r2[1:]])
            merged_wl = np.concatenate([wl1, wl2[1:]])
            merged_wr = np.concatenate([wr1, wr2[1:]])
            closed_flag = u_new == v_new
            frags.pop(f1_id)
            frags.pop(f2_id)
            frags[f1_id] = RawFragment(
                frag_id=f1_id,
                u_node=u_new,
                v_node=v_new,
                pts=merged_pts,
                radii=merged_r,
                wl=merged_wl,
                wr=merged_wr,
                closed=closed_flag,
            )
            changed = True
            break

    return nodes, list(frags.values())


@dataclass
class JunctionCluster:
    cluster_id: int
    node_ids: set[int]
    center: tuple[float, float]
    radius: float
    internal_frags: set[str]


def _cluster_junctions(
    nodes: dict[int, tuple[float, float, float]],
    fragments: list[RawFragment],
    cfg: RecoveryConfig,
) -> tuple[dict[int, JunctionCluster], dict[int, int]]:
    """Merge nearby junction forks (e.g. H-junctions at thick-thin crossings) into unified crossing clusters."""
    inc: dict[int, list[RawFragment]] = {}
    for f in fragments:
        if f.closed:
            continue
        inc.setdefault(f.u_node, []).append(f)
        if f.v_node != f.u_node:
            inc.setdefault(f.v_node, []).append(f)

    # Only nodes with degree >= 3 (or self-loop hubs) are crossing candidates
    junc_nodes = {nid for nid, flist in inc.items() if sum(2 if f.u_node == f.v_node == nid else 1 for f in flist) >= 3}

    G = nx.Graph()
    for nid in junc_nodes:
        G.add_node(nid)

    if cfg.cluster_junctions:
        for f in fragments:
            if f.closed or f.u_node == f.v_node:
                continue
            if f.u_node not in junc_nodes or f.v_node not in junc_nodes:
                continue
            ru = nodes[f.u_node][2]
            rv = nodes[f.v_node][2]
            rmax = max(ru, rv, float(np.max(f.radii)))
            elen = f.length

            # Criterion 1: standard inscribed-disc overlap bridge
            is_overlap_bridge = elen <= min(cfg.max_cluster_bridge_px, cfg.cluster_ratio * rmax)

            # Criterion 2: asymmetric thick-thin H-junction bridge (shallow crossing of hairline across thick sweep)
            other_rs = []
            for nid in (f.u_node, f.v_node):
                for of in inc.get(nid, []):
                    if of.frag_id != f.frag_id:
                        other_rs.append(float(np.median(of.radii)))
            min_other = min(other_rs) if other_rs else rmax
            is_h_bridge = (
                elen <= min(cfg.max_cluster_bridge_px, cfg.h_bridge_ratio * rmax)
                and rmax >= 1.65 * max(min_other, 0.5)
            )
            if is_overlap_bridge or is_h_bridge:
                G.add_edge(f.u_node, f.v_node, frag_id=f.frag_id)

    clusters: dict[int, JunctionCluster] = {}
    node_to_cluster: dict[int, int] = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        c_nodes = set(comp)
        xs = np.array([nodes[n][0] for n in c_nodes])
        ys = np.array([nodes[n][1] for n in c_nodes])
        rs = np.array([nodes[n][2] for n in c_nodes])
        w = np.maximum(rs, 0.5)
        cx = float(np.sum(xs * w) / np.sum(w))
        cy = float(np.sum(ys * w) / np.sum(w))
        # Core radius spans all constituent forks + maximal inscribed radius
        spread = float(np.max(np.hypot(xs - cx, ys - cy))) if len(c_nodes) > 1 else 0.0
        radius = max(float(np.max(rs)), spread + 0.5 * float(np.median(rs)))

        internal = set()
        for f in fragments:
            if not f.closed and f.u_node in c_nodes and f.v_node in c_nodes and f.u_node != f.v_node:
                if f.length <= cfg.max_cluster_bridge_px:
                    internal.add(f.frag_id)

        clusters[cid] = JunctionCluster(
            cluster_id=cid,
            node_ids=c_nodes,
            center=(cx, cy),
            radius=radius,
            internal_frags=internal,
        )
        for n in c_nodes:
            node_to_cluster[n] = cid

    return clusters, node_to_cluster


def _estimate_arm_state(
    frag: RawFragment,
    end: Literal["start", "end"],
    cluster: JunctionCluster,
    cfg: RecoveryConfig,
) -> tuple[CrossingArm, int]:
    """Measure unoccluded entry point, outward tangent, curvature, and width outside the opaque core."""
    pts = frag.pts if end == "start" else frag.pts[::-1]
    rs = frag.radii if end == "start" else frag.radii[::-1]
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])

    # Walk outside the crossing's opaque overlap core (at least until distance from cluster center > R*1.1)
    dists_c = np.hypot(pts[:, 0] - cluster.center[0], pts[:, 1] - cluster.center[1])
    clear_idx = int(np.argmax(dists_c >= cluster.radius * 1.12))
    if dists_c[clear_idx] < cluster.radius * 1.12:
        clear_idx = min(len(pts) - 1, max(1, int(0.35 * len(pts))))
    # Don't consume more than 45% of a short fragment
    max_start_idx = max(1, int(0.45 * (len(pts) - 1)))
    clear_idx = min(clear_idx, max_start_idx)

    s_start = float(s[clear_idx])
    s_end = min(tot, s_start + cfg.arm_window_px)
    win_mask = (s >= s_start) & (s <= max(s_end, s_start + 3.0))
    win_idx = np.where(win_mask)[0]
    if len(win_idx) < 3:
        win_idx = np.arange(clear_idx, min(len(pts), clear_idx + 5))

    w_pts = pts[win_idx]
    w_s = s[win_idx] - s[win_idx[0]]
    w_rs = rs[win_idx]

    # Measure unoccluded width cleanly (lower-median resists any residual junction thickening)
    width_px = float(2.0 * np.percentile(w_rs, 40))
    if len(w_s) >= 3 and float(w_s[-1]) > 1.5:
        slope = float(np.polyfit(w_s, 2.0 * w_rs, 1)[0])
    else:
        slope = 0.0

    # Fit smooth local tangent and curvature via quadratic polynomial in arc length
    if len(w_pts) >= 5 and float(w_s[-1]) > 3.0:
        px_coef = np.polyfit(w_s, w_pts[:, 0], 2)
        py_coef = np.polyfit(w_s, w_pts[:, 1], 2)
        tx, ty = float(px_coef[1]), float(py_coef[1])
        ax, ay = float(2.0 * px_coef[0]), float(2.0 * py_coef[0])
        sp = max(math.hypot(tx, ty), 1e-8)
        kappa = (tx * ay - ty * ax) / (sp**3)
    elif len(w_pts) >= 2:
        tx = float(w_pts[-1, 0] - w_pts[0, 0])
        ty = float(w_pts[-1, 1] - w_pts[0, 1])
        sp = max(math.hypot(tx, ty), 1e-8)
        kappa = 0.0
    else:
        tx, ty, sp, kappa = 1.0, 0.0, 1.0, 0.0

    tx /= sp
    ty /= sp
    tang_deg = math.degrees(math.atan2(ty, tx))
    entry = (float(pts[clear_idx, 0]), float(pts[clear_idx, 1]))
    arm = CrossingArm(
        arm_id=f"{frag.frag_id}:{end}",
        fragment_id=frag.frag_id,
        end=end,
        entry_point=(round(entry[0], 3), round(entry[1], 3)),
        tangent_deg=round(tang_deg, 2),
        curvature=round(float(np.clip(kappa, -0.25, 0.25)), 5),
        width_px=round(max(0.5, width_px), 3),
        width_slope=round(float(np.clip(slope, -1.0, 1.0)), 4),
    )
    return arm, clear_idx


def _pair_continuation_cost(
    a: CrossingArm,
    b: CrossingArm,
    cfg: RecoveryConfig,
) -> tuple[float, float, float, float, float]:
    """Compute physically grounded continuation cost between two outward-pointing arms.

    Returns ``(total, tangent_cost, collinearity_cost, curvature_cost, width_cost)``.
    """
    ta = math.radians(a.tangent_deg)
    tb = math.radians(b.tangent_deg)
    va = np.array([math.cos(ta), math.sin(ta)])
    vb = np.array([math.cos(tb), math.sin(tb)])

    # Smooth pass-through: incoming direction (-va) aligns with outgoing direction (+vb)
    dot_t = float(np.clip(np.dot(-va, vb), -1.0, 1.0))
    d_tan = math.acos(dot_t)
    tangent_cost = cfg.w_tangent * (d_tan**2)

    # Co-circularity + collinearity across the opaque crossing core (Yen & Finkel / Ernst)
    pa = np.array(a.entry_point)
    pb = np.array(b.entry_point)
    chord = pb - pa
    clen = float(np.linalg.norm(chord))
    if clen > 1.0:
        ang_c = math.atan2(chord[1], chord[0])
        ang_in = math.atan2(-va[1], -va[0])
        ang_out = math.atan2(vb[1], vb[0])
        alpha_a = wrap_pi(ang_c - ang_in)
        alpha_b = wrap_pi(ang_out - ang_c)
        cocirc_err = abs(wrap_pi(alpha_a - alpha_b))
        bend_err = 0.5 * (abs(alpha_a) + abs(alpha_b))
        col_cost = cfg.w_cocirc * (cocirc_err**2) + cfg.w_bend * (bend_err**2)
    else:
        col_cost = 0.0

    # Signed curvature continuity (signs oppose because arms point away from center)
    k_scale = max(clen, 12.0)
    dk = abs(a.curvature + b.curvature) * k_scale
    curv_cost = cfg.w_curvature * min(dk**2, 4.0)

    # Width / pressure continuity: critical for thick sweep crossing fine hairline!
    if cfg.use_width_cost:
        log_ratio = math.log((a.width_px + 0.4) / (b.width_px + 0.4))
        width_cost = cfg.w_width * (log_ratio**2)
    else:
        width_cost = 0.0

    total = tangent_cost + col_cost + curv_cost + width_cost
    return total, tangent_cost, col_cost, curv_cost, width_cost


def _enumerate_matchings(n: int) -> list[tuple[list[tuple[int, int]], list[int]]]:
    """Enumerate all valid partial and complete matchings of ``0..n-1`` (for n <= 8)."""
    results: list[tuple[list[tuple[int, int]], list[int]]] = []

    def backtrack(rem: list[int], pairs: list[tuple[int, int]], unpaired: list[int]) -> None:
        if not rem:
            results.append((list(pairs), list(unpaired)))
            return
        first = rem[0]
        rest = rem[1:]
        # Option 1: pair first with any remaining element
        for idx, partner in enumerate(rest):
            pairs.append((first, partner))
            backtrack(rest[:idx] + rest[idx + 1 :], pairs, unpaired)
            pairs.pop()
        # Option 2: leave first unpaired (T-junction / termination)
        unpaired.append(first)
        backtrack(rest, pairs, unpaired)
        unpaired.pop()

    backtrack(list(range(n)), [], [])
    return results


def _solve_crossing_hypotheses(
    cid: int,
    cluster: JunctionCluster,
    arms: list[CrossingArm],
    cfg: RecoveryConfig,
) -> CrossingSpec:
    """Solve ranked multi-hypothesis continuations and uncertainty entropy for one crossing."""
    k = len(arms)
    pair_costs: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    for i in range(k):
        for j in range(i + 1, k):
            pair_costs[(i, j)] = _pair_continuation_cost(arms[i], arms[j], cfg)

    hyps: list[CrossingHypothesis] = []
    if k <= 8:
        matchings = _enumerate_matchings(k)
    else:
        # Greedy minimum-weight matching + single-swap perturbations for high-degree clusters
        used: set[int] = set()
        greedy_pairs: list[tuple[int, int]] = []
        for (i, j), c in sorted(pair_costs.items(), key=lambda kv: kv[1][0]):
            if i not in used and j not in used and c[0] < 2.0 * cfg.unpaired_penalty:
                greedy_pairs.append((i, j))
                used.add(i)
                used.add(j)
        unp = [i for i in range(k) if i not in used]
        matchings = [(greedy_pairs, unp)]
        # Generate top alternative swaps among first 6 pairs
        for p_idx in range(min(len(greedy_pairs), 5)):
            for q_idx in range(p_idx + 1, min(len(greedy_pairs), 6)):
                a1, b1 = greedy_pairs[p_idx]
                a2, b2 = greedy_pairs[q_idx]
                base = [p for idx_, p in enumerate(greedy_pairs) if idx_ not in (p_idx, q_idx)]
                matchings.append((base + [(min(a1, a2), max(a1, a2)), (min(b1, b2), max(b1, b2))], unp))
                matchings.append((base + [(min(a1, b2), max(a1, b2)), (min(b1, a2), max(b1, a2))], unp))

    scored: list[tuple[float, float, float, float, float, list[tuple[int, int]], list[int]]] = []
    for pairs, unp in matchings:
        tot = len(unp) * cfg.unpaired_penalty
        tc = cc = kc = wc = 0.0
        for i, j in pairs:
            key = (min(i, j), max(i, j))
            c_tot, c_t, c_c, c_k, c_w = pair_costs[key]
            tot += c_tot
            tc += c_t
            cc += c_c
            kc += c_k
            wc += c_w
        scored.append((tot, tc, cc, kc, wc, pairs, unp))

    scored.sort(key=lambda x: x[0])
    top_scored = scored[:6]
    min_e = top_scored[0][0]
    raw_weights = [math.exp(-(s[0] - min_e) / max(cfg.softmax_temp, 0.1)) for s in top_scored]
    z_sum = sum(raw_weights)
    probs = [w / max(z_sum, 1e-12) for w in raw_weights]

    for rank, (s_item, prob) in enumerate(zip(top_scored[:4], probs[:4])):
        tot, tc, cc, kc, wc, pairs, unp = s_item
        if not unp and len(pairs) >= 2:
            label = "pass_through" if rank == 0 else f"alt_crossing_{rank}"
        elif len(unp) == 1 and len(pairs) == 1:
            label = "t_abutment"
        elif not pairs:
            label = "all_terminate"
        else:
            label = f"partial_match_{rank}"
        hyps.append(
            CrossingHypothesis(
                label=label,
                pairs=[(arms[i].arm_id, arms[j].arm_id) for i, j in pairs],
                unpaired=[arms[i].arm_id for i in unp],
                total_cost=round(tot, 4),
                tangent_cost=round(tc, 4),
                collinearity_cost=round(cc, 4),
                curvature_cost=round(kc, 4),
                width_cost=round(wc, 4),
                probability=round(prob, 4),
            )
        )

    # Normalized Shannon entropy over top candidates
    if len(probs) > 1:
        ent = -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(len(probs))
    else:
        ent = 0.0
    p0 = probs[0]
    p1 = probs[1] if len(probs) > 1 else 0.0
    ambiguous = bool(p0 < cfg.ambiguity_prob_thresh or (p0 - p1) < cfg.ambiguity_gap_thresh)

    if k == 3:
        kind: Literal["X_crossing", "T_junction", "Y_fork", "grazing_contact", "multi_crossing"] = (
            "T_junction" if hyps and len(hyps[0].pairs) == 1 else "Y_fork"
        )
    elif k == 4:
        # Check minimum angle between distinct paired tangents for grazing contact
        kind = "X_crossing"
        if hyps and len(hyps[0].pairs) == 2:
            id2arm = {a.arm_id: a for a in arms}
            a0 = id2arm[hyps[0].pairs[0][0]]
            a1 = id2arm[hyps[0].pairs[1][0]]
            ang_diff = abs(wrap_pi(math.radians(a0.tangent_deg - a1.tangent_deg)))
            ang_diff = min(ang_diff, math.pi - ang_diff)
            if math.degrees(ang_diff) < 22.0:
                kind = "grazing_contact"
    else:
        kind = "multi_crossing"

    return CrossingSpec(
        id=f"x{cid:03d}",
        center=(round(cluster.center[0], 2), round(cluster.center[1], 2)),
        radius=round(cluster.radius, 2),
        kind=kind,
        arms=arms,
        hypotheses=hyps,
        selected_hypothesis=0,
        entropy=round(float(ent), 4),
        ambiguous=ambiguous,
    )


def _hermite_bridge(
    p0: np.ndarray,
    t0: np.ndarray,
    p1: np.ndarray,
    t1: np.ndarray,
    n_pts: int = 10,
) -> np.ndarray:
    """Smooth cubic Hermite bridge connecting two unoccluded entry points across a crossing core."""
    chord = float(np.linalg.norm(p1 - p0))
    if chord < 1e-4:
        return np.vstack([p0, p1])
    h = min(chord * 0.36, 18.0)
    c0 = complex(p0[0], p0[1])
    c1 = complex(p0[0] + t0[0] * h, p0[1] + t0[1] * h)
    c2 = complex(p1[0] - t1[0] * h, p1[1] - t1[1] * h)
    c3 = complex(p1[0], p1[1])
    seg = CubicSeg(c0, c1, c2, c3)
    ts = np.linspace(0.0, 1.0, max(4, n_pts))
    zs = seg.points_vec(ts)
    return np.column_stack([zs.real, zs.imag])


def _rdp_indices(pts: np.ndarray, eps: float) -> list[int]:
    """Ramer-Douglas-Peucker simplification returning kept point indices."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    p0, p1 = pts[0], pts[-1]
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L < 1e-8:
        dists = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
    else:
        ux, uy = vec[0] / L, vec[1] / L
        rel = pts - p0
        dists = np.abs(rel[:, 0] * (-uy) + rel[:, 1] * ux)
    idx = int(np.argmax(dists))
    if float(dists[idx]) > eps and 0 < idx < n - 1:
        left = _rdp_indices(pts[: idx + 1], eps)
        right = _rdp_indices(pts[idx:], eps)
        return left[:-1] + [idx + r for r in right]
    return [0, n - 1]


def _fit_hobby_knots_to_polyline(
    pts: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    *,
    closed: bool = False,
    tol_px: float = 1.35,
) -> tuple[list[KnotSpec], list[WidthSample]]:
    """Fit compact Hobby G2 knots and a decoupled C2 continuous width profile to a recovered stroke."""
    # Remove duplicate consecutive points
    if len(pts) < 2:
        return [], []
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    keep = np.concatenate([[True], ds > 0.25])
    pts = pts[keep]
    wl = wl[keep]
    wr = wr[keep]
    if len(pts) < 2:
        return [], []

    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot < 1e-4:
        return [], []

    # Smooth raw pixel staircase gently before knot selection
    if len(pts) >= 7:
        from scipy.ndimage import gaussian_filter1d

        mode = "wrap" if closed else "nearest"
        pts_s = np.column_stack([gaussian_filter1d(pts[:, 0], 1.2, mode=mode), gaussian_filter1d(pts[:, 1], 1.2, mode=mode)])
        if not closed:
            pts_s[0] = pts[0]
            pts_s[-1] = pts[-1]
        wl_s = gaussian_filter1d(wl, 1.5, mode=mode)
        wr_s = gaussian_filter1d(wr, 1.5, mode=mode)
    else:
        pts_s, wl_s, wr_s = pts, wl, wr

    if closed:
        # Select 8..16 well-spaced knots around the closed loop (preserving extrema)
        n_k = int(np.clip(round(tot / 26.0), 6, 16))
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
        # Adaptive RDP seed + iterative Hobby error refinement
        eps = max(1.8, tol_px * 2.0)
        idx_list = _rdp_indices(pts_s, eps)
        # Ensure minimum knot density on long smooth arcs (so Hobby has >=3 knots on a C-curve)
        if len(idx_list) == 2 and tot > 25.0:
            idx_list = [0, len(pts_s) // 2, len(pts_s) - 1]

        # Refine any span whose Hobby spline deviates > tol_px
        for _ in range(5):
            if len(idx_list) >= 24:
                break
            cand_knots = [KnotSpec(x=float(pts_s[i, 0]), y=float(pts_s[i, 1])) for i in idx_list]
            segs = solve_hobby_spline(cand_knots, closed=False)
            if len(segs) != len(idx_list) - 1:
                break
            worst_err = 0.0
            worst_insert = -1
            for seg_i, seg in enumerate(segs):
                i0, i1 = idx_list[seg_i], idx_list[seg_i + 1]
                if i1 - i0 < 4:
                    continue
                sub = pts_s[i0 : i1 + 1]
                ts = np.linspace(0.0, 1.0, len(sub))
                fitted = seg.points_vec(ts)
                errs = np.hypot(sub[:, 0] - fitted.real, sub[:, 1] - fitted.imag)
                local_max_rel = int(np.argmax(errs))
                local_err = float(errs[local_max_rel])
                if local_err > worst_err:
                    worst_err = local_err
                    worst_insert = i0 + local_max_rel
            if worst_err <= tol_px or worst_insert <= 0 or worst_insert in idx_list:
                break
            idx_list = sorted(set(idx_list + [worst_insert]))

        knots = [
            KnotSpec(
                x=round(float(pts_s[i, 0]), 2),
                y=round(float(pts_s[i, 1]), 2),
                pressure=round(float(wl_s[i] + wr_s[i]), 3),
            )
            for i in idx_list
        ]

    # Decoupled compact C2 width profile along normalized arc length u in [0, 1]
    n_w = int(np.clip(round(tot / 22.0) + 1, 5, 64))
    u_w = np.linspace(0.0, 1.0, n_w)
    s_w = u_w * tot
    wl_w = np.maximum(0.35, np.interp(s_w, s, wl_s))
    wr_w = np.maximum(0.35, np.interp(s_w, s, wr_s))
    if closed:
        # Periodic continuity at u=0 and u=1
        avg_l = 0.5 * (wl_w[0] + wl_w[-1])
        avg_r = 0.5 * (wr_w[0] + wr_w[-1])
        wl_w[0] = wl_w[-1] = avg_l
        wr_w[0] = wr_w[-1] = avg_r

    width_profile = [
        WidthSample(u=round(float(u), 4), wl=round(float(l), 3), wr=round(float(r), 3))
        for u, l, r in zip(u_w, wl_w, wr_w)
    ]
    return knots, width_profile


def _infer_terminal(widths: np.ndarray, at_start: bool, stroke_length_px: float = 100.0) -> TerminalSpec:
    if len(widths) < 4:
        return TerminalSpec(kind="round")
    tip = float(widths[0] if at_start else widths[-1])
    inner = float(np.median(widths[: min(8, len(widths))] if at_start else widths[max(0, len(widths) - 8) :]))
    if tip < 1.3 or tip < 0.65 * inner:
        # Cap taper zone in physical pixels (~14 px) so ultra-long strokes never taper over >100 px
        taper_frac = min(0.06, 14.0 / max(stroke_length_px, 1.0))
        return TerminalSpec(kind="taper", tip_radius=max(0.28, tip * 0.45), taper_fraction=round(taper_frac, 4))
    return TerminalSpec(kind="round")


def thread_strokes_from_crossings(
    fragments: list[RawFragment],
    clusters: dict[int, JunctionCluster],
    node_to_cluster: dict[int, int],
    crossings: list[CrossingSpec],
    arm_clear_idx: dict[str, int],
    cfg: RecoveryConfig,
) -> list[StrokeSpec]:
    """Thread fragments into continuous StrokeSpecs according to each crossing's selected hypothesis."""
    internal_fids = set()
    for cl in clusters.values():
        internal_fids.update(cl.internal_frags)

    frag_map = {f.frag_id: f for f in fragments if f.frag_id not in internal_fids}

    # Build pairing lookup: arm_id -> (partner_arm_id, crossing_spec)
    arm_partner: dict[str, tuple[str, CrossingSpec]] = {}
    arm_lookup: dict[str, CrossingArm] = {}
    for x in crossings:
        for a in x.arms:
            arm_lookup[a.arm_id] = a
        if not x.hypotheses:
            continue
        h_idx = min(max(x.selected_hypothesis, 0), len(x.hypotheses) - 1)
        hyp = x.hypotheses[h_idx]
        for a_id, b_id in hyp.pairs:
            arm_partner[a_id] = (b_id, x)
            arm_partner[b_id] = (a_id, x)

    visited_frags: set[str] = set()
    strokes: list[StrokeSpec] = []
    stroke_idx = 0

    def _emit_stroke(
        pts: np.ndarray,
        wl: np.ndarray,
        wr: np.ndarray,
        closed: bool,
        crossing_ids: list[str],
    ) -> None:
        nonlocal stroke_idx
        if len(pts) < 2:
            return
        L = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
        if L < cfg.min_stroke_length_px:
            return
        knots, wp = _fit_hobby_knots_to_polyline(pts, wl, wr, closed=closed, tol_px=cfg.knot_fit_tol_px)
        if len(knots) < 2:
            return
        sid = f"s{stroke_idx:03d}"
        stroke_idx += 1
        full_w = wl + wr
        st = StrokeSpec(
            id=sid,
            group="recovered_loop" if closed else "recovered",
            pen_id="recovered_var",
            knots=knots,
            closed=closed,
            width_profile=wp,
            start_terminal=TerminalSpec(kind="round") if closed else _infer_terminal(full_w, at_start=True, stroke_length_px=L),
            end_terminal=TerminalSpec(kind="round") if closed else _infer_terminal(full_w, at_start=False, stroke_length_px=L),
            metadata={"crossing_ids": sorted(set(crossing_ids)), "arc_length_px": round(L, 2)},
        )
        strokes.append(st)
        for cid_str in set(crossing_ids):
            for x in crossings:
                if x.id == cid_str and sid not in x.stroke_ids:
                    x.stroke_ids.append(sid)

    # 1. Pure closed fragments first
    for f in frag_map.values():
        if f.closed:
            visited_frags.add(f.frag_id)
            _emit_stroke(f.pts, f.wl, f.wr, closed=True, crossing_ids=[])

    # Helper to orient fragment so we ENTER at `enter_end` and EXIT at `other_end`, trimmed at crossing cores
    def _fragment_slice(fid: str, enter_end: Literal["start", "end"]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = frag_map[fid]
        pts = f.pts if enter_end == "start" else f.pts[::-1]
        wl = f.wl if enter_end == "start" else f.wr[::-1]
        wr = f.wr if enter_end == "start" else f.wl[::-1]
        exit_end: Literal["start", "end"] = "end" if enter_end == "start" else "start"

        i0 = arm_clear_idx.get(f"{fid}:{enter_end}", 0) if f"{fid}:{enter_end}" in arm_partner else 0
        i1_trim = arm_clear_idx.get(f"{fid}:{exit_end}", 0) if f"{fid}:{exit_end}" in arm_partner else 0
        i1 = len(pts) - 1 - i1_trim
        if i1 <= i0:
            mid = len(pts) // 2
            return pts[mid : mid + 1], wl[mid : mid + 1], wr[mid : mid + 1]
        return pts[i0 : i1 + 1], wl[i0 : i1 + 1], wr[i0 : i1 + 1]

    def _trace_chain(start_fid: str, start_enter: Literal["start", "end"], expect_closed: bool) -> None:
        pts_parts: list[np.ndarray] = []
        wl_parts: list[np.ndarray] = []
        wr_parts: list[np.ndarray] = []
        x_ids: list[str] = []

        curr_fid = start_fid
        enter_end = start_enter
        is_closed = False

        while True:
            if curr_fid in visited_frags:
                if curr_fid == start_fid and enter_end == start_enter:
                    is_closed = True
                break
            visited_frags.add(curr_fid)
            p_sl, wl_sl, wr_sl = _fragment_slice(curr_fid, enter_end)
            pts_parts.append(p_sl)
            wl_parts.append(wl_sl)
            wr_parts.append(wr_sl)

            exit_end: Literal["start", "end"] = "end" if enter_end == "start" else "start"
            exit_arm_id = f"{curr_fid}:{exit_end}"
            if exit_arm_id not in arm_partner:
                break

            partner_arm_id, xspec = arm_partner[exit_arm_id]
            x_ids.append(xspec.id)
            next_fid, next_enter = partner_arm_id.split(":")
            assert next_enter in ("start", "end")

            # Bridge smoothly across the opaque crossing core with interpolated unoccluded widths!
            a_exit = arm_lookup[exit_arm_id]
            a_next = arm_lookup[partner_arm_id]
            p0 = p_sl[-1]
            # Next fragment's first point after trimming
            p1_sl, wl1_sl, wr1_sl = _fragment_slice(next_fid, next_enter)  # type: ignore[arg-type]
            p1 = p1_sl[0]
            t0_ang = math.radians(a_exit.tangent_deg)
            t1_ang = math.radians(a_next.tangent_deg)
            # Outward tangent from crossing = -incoming direction into crossing!
            t0_vec = np.array([-math.cos(t0_ang), -math.sin(t0_ang)])
            t1_vec = np.array([math.cos(t1_ang), math.sin(t1_ang)])
            bridge_pts = _hermite_bridge(p0, t0_vec, p1, t1_vec, n_pts=8)
            if len(bridge_pts) > 2:
                b_inner = bridge_pts[1:-1]
                frac = np.linspace(0.0, 1.0, len(bridge_pts))[1:-1]
                if cfg.bridge_occluded_widths:
                    wl0, wr0 = float(wl_sl[-1]), float(wr_sl[-1])
                    wl1, wr1 = float(wl1_sl[0]), float(wr1_sl[0])
                    b_wl = wl0 + (wl1 - wl0) * frac
                    b_wr = wr0 + (wr1 - wr0) * frac
                else:
                    # Ablated: let width balloon to crossing core radius
                    r_core = xspec.radius
                    b_wl = np.full(len(b_inner), r_core)
                    b_wr = np.full(len(b_inner), r_core)
                pts_parts.append(b_inner)
                wl_parts.append(b_wl)
                wr_parts.append(b_wr)

            if next_fid == start_fid and next_enter == start_enter:
                is_closed = True
                break
            curr_fid = next_fid
            enter_end = next_enter  # type: ignore[assignment]

        all_pts = np.vstack(pts_parts)
        all_wl = np.concatenate(wl_parts)
        all_wr = np.concatenate(wr_parts)
        _emit_stroke(all_pts, all_wl, all_wr, closed=is_closed or expect_closed, crossing_ids=x_ids)

    # 2. Trace all open strokes starting from unpaired/free fragment ends
    for fid in sorted(frag_map.keys()):
        if fid in visited_frags:
            continue
        start_paired = f"{fid}:start" in arm_partner
        end_paired = f"{fid}:end" in arm_partner
        if not start_paired:
            _trace_chain(fid, "start", expect_closed=False)
        elif not end_paired:
            _trace_chain(fid, "end", expect_closed=False)

    # 3. Remaining unvisited fragments form closed cycles through crossings (e.g. overlapping elliptical loops!)
    for fid in sorted(frag_map.keys()):
        if fid in visited_frags:
            continue
        _trace_chain(fid, "start", expect_closed=True)

    return strokes


def recover_from_alpha(
    alpha: np.ndarray,
    *,
    name: str = "recovered",
    cfg: RecoveryConfig | None = None,
    ink_result: InkExtractionResult | None = None,
) -> RecoveryResult:
    """Recover editable variable-width strokes and multi-hypothesis crossings from an ink alpha image."""
    cfg = cfg or RecoveryConfig()
    h, w = alpha.shape
    img2bez_stats: dict | None = None

    work_alpha = alpha
    if cfg.frontend == "img2bez":
        if not cfg.img2bez_bin:
            raise ValueError("frontend='img2bez' requires RecoveryConfig.img2bez_bin to be set.")
        outline = run_img2bez_outline(alpha, img2bez_bin=cfg.img2bez_bin, profile="clean", accuracy=0.5, grid=0)
        img2bez_stats = {
            "contours": outline.contours,
            "segments": outline.segments,
            "on_curve": outline.on_curve,
            "off_curve": outline.off_curve,
            "smooth_points": outline.smooth_points,
        }
        # Rasterize img2bez smooth outline cleanly at 1x -> replaces noisy raster outline!
        from .render import svg_to_alpha

        work_alpha = svg_to_alpha(outline.svg_text, width=w, height=h)

    if ink_result is None:
        ink_result = InkExtractionResult(
            alpha=work_alpha,
            mask=work_alpha >= 0.35,
            bg_estimate=np.ones_like(work_alpha),
            width=w,
            height=h,
            method="direct_alpha",
        )

    # 1. Supersample alpha for sub-pixel hairline survival
    ss = max(1, cfg.supersample)
    if ss > 1:
        im_a = Image.fromarray(np.clip(work_alpha * 255.0, 0, 255).astype(np.uint8), mode="L")
        im_ss = im_a.resize((w * ss, h * ss), Image.Resampling.BICUBIC)
        alpha_ss = np.asarray(im_ss, dtype=np.float64) / 255.0
    else:
        alpha_ss = work_alpha

    mask_ss = alpha_ss >= 0.32
    min_sz = max(4, int(round(cfg.min_component_area_px * (ss * ss))))
    if np.any(mask_ss):
        mask_ss = remove_small_objects(mask_ss, max_size=min_sz - 1)

    edt_ss = distance_transform_edt(mask_ss)
    nodes, raw_frags = _extract_skeleton_graph(mask_ss, edt_ss, work_alpha, supersample=ss)
    nodes, frags = _prune_spurs_and_contract(nodes, raw_frags, cfg)
    clusters, node_to_cluster = _cluster_junctions(nodes, frags, cfg)

    # Build crossing specs with ranked continuation hypotheses
    internal_fids = set()
    for cl in clusters.values():
        internal_fids.update(cl.internal_frags)

    crossings: list[CrossingSpec] = []
    arm_clear_idx: dict[str, int] = {}
    for cid, cl in sorted(clusters.items()):
        arms: list[CrossingArm] = []
        for f in frags:
            if f.closed or f.frag_id in internal_fids:
                continue
            if node_to_cluster.get(f.u_node) == cid:
                arm, c_idx = _estimate_arm_state(f, "start", cl, cfg)
                arms.append(arm)
                arm_clear_idx[arm.arm_id] = c_idx
            if node_to_cluster.get(f.v_node) == cid:
                arm, c_idx = _estimate_arm_state(f, "end", cl, cfg)
                arms.append(arm)
                arm_clear_idx[arm.arm_id] = c_idx
        if len(arms) >= 2:
            crossings.append(_solve_crossing_hypotheses(cid, cl, arms, cfg))

    strokes = thread_strokes_from_crossings(frags, clusters, node_to_cluster, crossings, arm_clear_idx, cfg)

    doc = DeplumeDocument(
        name=name,
        description=f"Recovered via deplume (frontend={cfg.frontend}, preprocess={cfg.preprocess_mode}, width_cost={cfg.use_width_cost}, cluster={cfg.cluster_junctions})",
        canvas=CanvasSpec(width=float(w), height=float(h)),
        pens=[PenSpec(id="recovered_var", kind="variable_width")],
        strokes=strokes,
        rules=[],
        crossings=crossings,
        metadata={
            "recovery_config": {
                "frontend": cfg.frontend,
                "preprocess_mode": cfg.preprocess_mode,
                "cluster_junctions": cfg.cluster_junctions,
                "use_width_cost": cfg.use_width_cost,
                "bridge_occluded_widths": cfg.bridge_occluded_widths,
            },
            "img2bez_stats": img2bez_stats,
            "raw_fragment_count": len(frags),
            "crossing_count": len(crossings),
            "ambiguous_crossing_count": sum(1 for x in crossings if x.ambiguous),
        },
    )
    return RecoveryResult(document=doc, ink=ink_result, fragments=frags, img2bez_stats=img2bez_stats)


def recover_from_image(
    image_path: Path | str,
    *,
    name: str | None = None,
    cfg: RecoveryConfig | None = None,
) -> RecoveryResult:
    """Load a raster image, extract ink, and recover strokes + crossings."""
    cfg = cfg or RecoveryConfig()
    p = Path(image_path)
    gray = load_grayscale(p)
    ink = extract_ink_otsu(gray) if cfg.preprocess_mode == "otsu" else extract_ink_adaptive(gray)
    return recover_from_alpha(ink.alpha, name=name or p.stem, cfg=cfg, ink_result=ink)
