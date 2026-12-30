"""Self-crossing continuous coil and planar-cycle oval detection for deplume IPM.

Extends inverse procedural modelling beyond isolated closed loops to recover:
1. Self-crossing continuous coils (trochoidal / cycloidal single-pen trajectories)
   via exact polyline self-intersection sub-loop decomposition.
2. Interwoven / overlapping elliptical loops and nested ovals embedded in dense
   crossing networks via planar arrangement polygonization and oval chaining.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from .geometry import fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline
from .schema import ContinuousCoilRule, DeplumeDocument, KnotSpec
from .stroke import expand_stroke


@dataclass
class CoilTurn:
    """One elementary elliptical turn recovered from a self-crossing stroke or planar cycle."""

    source_stroke_id: str
    cx: float
    cy: float
    rx: float
    ry: float
    angle_deg: float
    residual: float
    direction: int  # +1 or -1
    arc_start: float
    arc_end: float
    peak_width: float
    pressure_phase_deg: float
    kind: str = "self_crossing"  # "self_crossing" | "planar_cycle"


def _seg_intersect(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[float, float] | None:
    """Return parametric (t, u) in (0, 1)x(0, 1) if segments p0-p1 and q0-q1 intersect."""
    r = p1 - p0
    s = q1 - q0
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-10:
        return None
    qp = q0 - p0
    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t, u
    return None


def _signed_polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _angle_diff_pi(a_deg: float, b_deg: float) -> float:
    return float(abs((a_deg - b_deg + 90.0) % 180.0 - 90.0))


def detect_self_crossing_turns(
    doc: DeplumeDocument,
    *,
    max_residual: float = 0.28,
    min_rx: float = 5.0,
    min_ry: float = 3.0,
) -> list[CoilTurn]:
    """Extract elementary elliptical turns from self-intersections along open strokes."""
    pens = doc.pen_map()
    turns: list[CoilTurn] = []

    for st in doc.strokes:
        if st.closed:
            continue
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=17)
        if len(exp.spine_pts) < 20:
            continue
        tot_len = float(exp.arc_s[-1]) if len(exp.arc_s) else 0.0
        if tot_len < 30.0:
            continue

        # Resample spine at uniform ~3.0 px spacing for fast, exact self-intersection detection
        n_res = int(np.clip(round(tot_len / 3.0), 24, 600))
        s_grid = np.linspace(0.0, tot_len, n_res)
        x_r = np.interp(s_grid, exp.arc_s, exp.spine_pts.real)
        y_r = np.interp(s_grid, exp.arc_s, exp.spine_pts.imag)
        w_r = np.interp(s_grid, exp.arc_s, exp.half_widths_l + exp.half_widths_r)
        pts = np.column_stack([x_r, y_r])

        # Find all non-adjacent self-intersections (i, j) with j >= i + 6
        raw_hits: list[tuple[int, int, np.ndarray]] = []
        m = len(pts) - 1
        # Coarse bbox pruning per segment
        xmin = np.minimum(pts[:-1, 0], pts[1:, 0])
        xmax = np.maximum(pts[:-1, 0], pts[1:, 0])
        ymin = np.minimum(pts[:-1, 1], pts[1:, 1])
        ymax = np.maximum(pts[:-1, 1], pts[1:, 1])

        for i in range(m - 6):
            cand_j = np.where(
                (np.arange(m) >= i + 6)
                & (xmin <= xmax[i] + 1e-6)
                & (xmax >= xmin[i] - 1e-6)
                & (ymin <= ymax[i] + 1e-6)
                & (ymax >= ymin[i] - 1e-6)
            )[0]
            for j in cand_j:
                hit = _seg_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1])
                if hit is not None:
                    t, _ = hit
                    p_int = pts[i] + t * (pts[i + 1] - pts[i])
                    raw_hits.append((i, int(j), p_int))

        if not raw_hits:
            continue

        # Sort by loop span length (j - i) ascending to prefer elementary single turns over multi-turn wrappers
        raw_hits.sort(key=lambda h: h[1] - h[0])
        used_intervals: list[tuple[int, int]] = []

        for i, j, p_int in raw_hits:
            # Skip if this interval heavily overlaps an already extracted elementary turn
            overlap = False
            for ui, uj in used_intervals:
                inter = max(0, min(j, uj) - max(i, ui))
                if inter > 0.45 * min(j - i, uj - ui):
                    overlap = True
                    break
            if overlap:
                continue

            loop_pts = np.vstack([p_int[None, :], pts[i + 1 : j + 1]])
            if len(loop_pts) < 8:
                continue
            ef = fit_ellipse_pca(loop_pts)
            if ef["residual"] > max_residual or ef["rx"] < min_rx or ef["ry"] < min_ry:
                continue
            if ef["rx"] / max(ef["ry"], 1e-3) > 6.5:
                continue

            area = _signed_polygon_area(loop_pts)
            direction = 1 if area >= 0 else -1
            sub_w = w_r[i : j + 1]
            peak_k = int(np.argmax(sub_w))
            th = math.radians(ef["angle_deg"])
            ct, st_sin = math.cos(th), math.sin(th)
            dx = pts[i + peak_k, 0] - ef["cx"]
            dy = pts[i + peak_k, 1] - ef["cy"]
            u_p = (dx * ct + dy * st_sin) / max(ef["rx"], 1e-6)
            v_p = (-dx * st_sin + dy * ct) / max(ef["ry"], 1e-6)
            phase_deg = math.degrees(math.atan2(v_p, u_p))

            used_intervals.append((i, j))
            turns.append(
                CoilTurn(
                    source_stroke_id=st.id,
                    cx=ef["cx"],
                    cy=ef["cy"],
                    rx=ef["rx"],
                    ry=ef["ry"],
                    angle_deg=ef["angle_deg"],
                    residual=ef["residual"],
                    direction=direction,
                    arc_start=float(s_grid[i]),
                    arc_end=float(s_grid[j]),
                    peak_width=float(np.percentile(sub_w, 95)),
                    pressure_phase_deg=phase_deg,
                    kind="self_crossing",
                )
            )

    turns.sort(key=lambda t: (t.source_stroke_id, t.arc_start))
    return turns


def detect_planar_oval_cycles(
    doc: DeplumeDocument,
    *,
    max_residual: float = 0.25,
    min_rx: float = 8.0,
    max_rx: float = 280.0,
) -> list[CoilTurn]:
    """Extract elliptical minimal cycles from the planar crossing network of all spines.

    Captures interwoven ovals and continuous coil eyes even when strokes fragment
    at dense historical crossings.
    """
    pens = doc.pen_map()
    lines: list[LineString] = []
    all_pts_list: list[np.ndarray] = []
    all_w_list: list[np.ndarray] = []

    for st in doc.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=13)
        if len(exp.spine_pts) < 4:
            continue
        xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        if st.closed:
            xy = np.vstack([xy, xy[:1]])
        lines.append(LineString(xy))
        all_pts_list.append(xy[:-1] if st.closed else xy)
        all_w_list.append(exp.half_widths_l + exp.half_widths_r)

    if not lines:
        return []

    from scipy.spatial import cKDTree

    all_xy = np.vstack(all_pts_list)
    all_w = np.concatenate(all_w_list)
    tree = cKDTree(all_xy)

    try:
        noded = unary_union(lines)
        polys = list(polygonize(noded))
    except Exception:
        return []

    turns: list[CoilTurn] = []
    for idx, poly in enumerate(polys):
        if poly.is_empty or poly.area < 40.0:
            continue
        coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
        if len(coords) < 8:
            continue
        ef = fit_ellipse_pca(coords)
        if ef["residual"] > max_residual:
            continue
        if not (min_rx <= ef["rx"] <= max_rx) or ef["ry"] < 4.5:
            continue
        if ef["rx"] / max(ef["ry"], 1e-3) > 5.5:
            continue
        # Estimate stroke width along this cycle boundary
        _, nn = tree.query(coords)
        bw = all_w[nn]
        peak_k = int(np.argmax(bw))
        th = math.radians(ef["angle_deg"])
        ct, st_sin = math.cos(th), math.sin(th)
        dx = coords[peak_k, 0] - ef["cx"]
        dy = coords[peak_k, 1] - ef["cy"]
        u_p = (dx * ct + dy * st_sin) / max(ef["rx"], 1e-6)
        v_p = (-dx * st_sin + dy * ct) / max(ef["ry"], 1e-6)
        phase_deg = math.degrees(math.atan2(v_p, u_p))
        turns.append(
            CoilTurn(
                source_stroke_id=f"planar_cycle_{idx:03d}",
                cx=ef["cx"],
                cy=ef["cy"],
                rx=ef["rx"],
                ry=ef["ry"],
                angle_deg=ef["angle_deg"],
                residual=ef["residual"],
                direction=1 if _signed_polygon_area(coords) >= 0 else -1,
                arc_start=0.0,
                arc_end=float(poly.length),
                peak_width=float(np.percentile(bw, 92)),
                pressure_phase_deg=phase_deg,
                kind="planar_cycle",
            )
        )

    # Deduplicate near-identical centers/radii
    dedup: list[CoilTurn] = []
    for t in sorted(turns, key=lambda x: x.residual):
        if any(
            math.hypot(t.cx - k.cx, t.cy - k.cy) < 0.35 * min(t.rx, k.rx)
            and abs(t.rx - k.rx) < 0.35 * max(t.rx, k.rx)
            for k in dedup
        ):
            continue
        dedup.append(t)
    return dedup


def _fit_coil_rule_from_turns(
    seq: list[CoilTurn],
    rule_id: str,
    pen_id: str,
    hairline: float,
    max_w: float,
) -> ContinuousCoilRule | None:
    if len(seq) < 2:
        return None
    centers = np.array([[t.cx, t.cy] for t in seq], dtype=np.float64)
    ds = np.hypot(np.diff(centers[:, 0]), np.diff(centers[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot < 5.0:
        return None

    # Extend carrier slightly past first and last turn centers so coil spans cleanly
    n_ck = min(4, max(2, len(seq)))
    s_k = np.linspace(0.0, tot, n_ck)
    carrier_knots = [
        KnotSpec(
            x=round(float(np.interp(sk, s, centers[:, 0])), 2),
            y=round(float(np.interp(sk, s, centers[:, 1])), 2),
        )
        for sk in s_k
    ]
    c_segs = solve_hobby_spline(carrier_knots, closed=False)
    c_pts, c_tans, c_s = sample_spine_uniform(c_segs, n_samples=max(48, len(seq) * 12))
    c_tot = float(c_s[-1])

    rel_tilts = []
    for idx_t, t in enumerate(seq):
        frac = idx_t / max(len(seq) - 1, 1)
        tx = float(np.interp(frac * c_tot, c_s, c_tans.real))
        ty = float(np.interp(frac * c_tot, c_s, c_tans.imag))
        tang_deg = math.degrees(math.atan2(ty, tx))
        rel = ((t.angle_deg - tang_deg + 90.0) % 180.0) - 90.0
        rel_tilts.append(rel)

    ts_u = np.linspace(0.0, 1.0, len(seq))
    rx_fit = np.polyfit(ts_u, [t.rx for t in seq], 1)
    ry_fit = np.polyfit(ts_u, [t.ry for t in seq], 1)
    tilt_fit = np.polyfit(ts_u, rel_tilts, 1)

    rx_s = max(3.5, float(rx_fit[1]))
    rx_e = max(3.0, float(rx_fit[0] + rx_fit[1]))
    ry_s = max(2.5, float(ry_fit[1]))
    ry_e = max(2.0, float(ry_fit[0] + ry_fit[1]))
    tilt_s = float(tilt_fit[1])
    tilt_e = float(tilt_fit[0] + tilt_fit[1])

    peak_w = float(np.median([t.peak_width for t in seq]))
    pressure = float(np.clip((peak_w - hairline) / max(max_w - hairline, 1.0), 0.08, 1.25))
    phase_med = float(np.median([t.pressure_phase_deg for t in seq]))
    dir_vote = 1 if sum(t.direction for t in seq) >= 0 else -1

    return ContinuousCoilRule(
        id=rule_id,
        group="ipm_coils",
        pen_id=pen_id,
        carrier_knots=carrier_knots,
        turns=float(len(seq)),
        phase_start_deg=0.0,
        direction=dir_vote,
        spacing=1.0,
        start_u=0.0,
        end_u=1.0,
        rx_start=round(rx_s, 2),
        rx_end=round(rx_e, 2),
        ry_start=round(ry_s, 2),
        ry_end=round(ry_e, 2),
        tilt_deg=round(tilt_s, 2),
        tilt_end_deg=round(tilt_e, 2),
        follow_tangent=True,
        pressure=round(pressure, 3),
        pressure_phase_deg=round(phase_med, 1),
    )


def infer_continuous_coils(
    doc: DeplumeDocument,
    claimed: set[str],
    pen_id: str,
    hairline: float,
    max_w: float,
) -> tuple[list[ContinuousCoilRule], list[CoilTurn]]:
    """Infer ContinuousCoilRules from self-crossing strokes and overlapping planar oval cycles."""
    rules: list[ContinuousCoilRule] = []
    sc_turns = detect_self_crossing_turns(doc)

    # 1. Group self-crossing turns belonging to the SAME single continuous stroke
    by_stroke: dict[str, list[CoilTurn]] = {}
    for t in sc_turns:
        if t.source_stroke_id not in claimed:
            by_stroke.setdefault(t.source_stroke_id, []).append(t)

    for sid, tlist in by_stroke.items():
        if len(tlist) >= 2:
            # Ordered along stroke arc length!
            tlist.sort(key=lambda t: t.arc_start)
            rule = _fit_coil_rule_from_turns(tlist, f"ipm_coil_{len(rules):02d}", pen_id, hairline, max_w)
            if rule is not None:
                rules.append(rule)
                claimed.add(sid)

    # 2. Also detect overlapping chains of planar oval cycles (for fragmented historical coils!)
    planar_turns = detect_planar_oval_cycles(doc)
    # Exclude planar cycles already covered by an inferred self-crossing coil
    rem_planar = [
        pt
        for pt in planar_turns
        if not any(
            math.hypot(pt.cx - st_t.cx, pt.cy - st_t.cy) < 0.55 * max(pt.rx, st_t.rx)
            for tlist in by_stroke.values()
            if len(tlist) >= 2
            for st_t in tlist
        )
    ]

    if len(rem_planar) >= 3:
        n = len(rem_planar)
        adj: dict[int, list[tuple[float, int]]] = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                a, b = rem_planar[i], rem_planar[j]
                d = math.hypot(b.cx - a.cx, b.cy - a.cy)
                mean_r = 0.5 * (a.rx + b.rx)
                size_ratio = max(a.rx, b.rx) / max(min(a.rx, b.rx), 1e-4)
                ang_d = _angle_diff_pi(a.angle_deg, b.angle_deg)
                # Overlapping/touching coil progression
                if 0.35 * mean_r <= d <= 2.4 * mean_r and size_ratio <= 1.85 and ang_d <= 36.0:
                    sc = d / max(mean_r, 1.0) + 0.025 * ang_d + 0.7 * abs(math.log(size_ratio))
                    adj[i].append((sc, j))
                    adj[j].append((sc, i))
        for i in range(n):
            adj[i].sort(key=lambda x: x[0])

        used: set[int] = set()
        for _, i, j in sorted((sc, i, j) for i in range(n) for sc, j in adj[i] if i < j):
            if i in used or j in used:
                continue
            ch = [i, j]
            used.add(i)
            used.add(j)
            for at_front in (False, True):
                while True:
                    tip = ch[0] if at_front else ch[-1]
                    prev = ch[1] if (at_front and len(ch) >= 2) else (ch[-2] if (not at_front and len(ch) >= 2) else None)
                    best_nb = None
                    best_sc = 1e9
                    for sc, nb in adj[tip]:
                        if nb in used:
                            continue
                        if prev is not None:
                            v1 = np.array([rem_planar[tip].cx - rem_planar[prev].cx, rem_planar[tip].cy - rem_planar[prev].cy])
                            v2 = np.array([rem_planar[nb].cx - rem_planar[tip].cx, rem_planar[nb].cy - rem_planar[tip].cy])
                            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                            if n1 > 1e-4 and n2 > 1e-4:
                                cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                                if cos_t < 0.45:
                                    continue
                                sc += 2.0 * (1.0 - cos_t)
                        if sc < best_sc:
                            best_sc = sc
                            best_nb = nb
                    if best_nb is None:
                        break
                    used.add(best_nb)
                    if at_front:
                        ch.insert(0, best_nb)
                    else:
                        ch.append(best_nb)
            if len(ch) >= 3:
                seq = [rem_planar[k] for k in ch]
                rule = _fit_coil_rule_from_turns(seq, f"ipm_coil_{len(rules):02d}", pen_id, hairline, max_w)
                if rule is not None:
                    rules.append(rule)

    all_turns = sc_turns + rem_planar
    return rules, all_turns
