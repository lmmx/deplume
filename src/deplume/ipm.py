"""Inverse Procedural Modelling (IPM) of recurring geometric rules from recovered strokes.

Detects and parameterizes recurring ornamental penmanship motifs:
1. Elliptical loop trains along curved carrier spines -> ``LoopTrainRule``
2. Concentric / drifting oval whorls -> ``NestedWhorlRule``
3. Graded fans of sweeping tapering feather plumes -> ``FeatherFanRule``
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from .geometry import fit_ellipse_pca, sample_spine_uniform, solve_hobby_spline, wrap_pi
from .schema import (
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
    NestedWhorlRule,
    PenSpec,
    ProceduralRule,
    StrokeSpec,
)
from .stroke import expand_stroke


@dataclass
class DetectedLoop:
    stroke_id: str
    cx: float
    cy: float
    rx: float
    ry: float
    angle_deg: float
    residual: float
    peak_width: float
    min_width: float
    pressure_phase_deg: float


def _angle_diff_pi(a_deg: float, b_deg: float) -> float:
    """Acute unsigned orientation difference between two ellipse axes (modulo 180 deg)."""
    d = abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)
    return float(d)


def detect_elliptical_loops(doc: DeplumeDocument, *, max_residual: float = 0.24) -> list[DetectedLoop]:
    """Identify closed or near-closed elliptical loops among document strokes."""
    pens = doc.pen_map()
    loops: list[DetectedLoop] = []
    for st in doc.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=17)
        if len(exp.spine_pts) < 12:
            continue
        pts_xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        diag = float(np.hypot(np.ptp(pts_xy[:, 0]), np.ptp(pts_xy[:, 1])))
        if diag < 10.0:
            continue
        end_gap = float(np.linalg.norm(pts_xy[0] - pts_xy[-1]))
        is_loop = st.closed or (end_gap <= 0.22 * diag)
        if not is_loop:
            continue

        ef = fit_ellipse_pca(pts_xy)
        if ef["residual"] > max_residual:
            continue
        if ef["ry"] < 3.0 or ef["rx"] / max(ef["ry"], 1e-3) > 6.0:
            continue

        full_w = exp.half_widths_l + exp.half_widths_r
        peak_i = int(np.argmax(full_w))
        th = math.radians(ef["angle_deg"])
        ct, st_sin = math.cos(th), math.sin(th)
        dx = pts_xy[peak_i, 0] - ef["cx"]
        dy = pts_xy[peak_i, 1] - ef["cy"]
        u_p = (dx * ct + dy * st_sin) / max(ef["rx"], 1e-6)
        v_p = (-dx * st_sin + dy * ct) / max(ef["ry"], 1e-6)
        phase_deg = math.degrees(math.atan2(v_p, u_p))

        loops.append(
            DetectedLoop(
                stroke_id=st.id,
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
        )
    return loops


def _infer_nested_whorls(
    loops: list[DetectedLoop],
    claimed: set[str],
    pen_id: str,
    hairline: float,
    max_w: float,
) -> list[NestedWhorlRule]:
    """Cluster concentric / slightly drifting nested ellipses into NestedWhorlRules."""
    avail = [lp for lp in loops if lp.stroke_id not in claimed]
    avail.sort(key=lambda l: l.rx, reverse=True)
    rules: list[NestedWhorlRule] = []
    used: set[str] = set()

    for outer in avail:
        if outer.stroke_id in used:
            continue
        group = [outer]
        for cand in avail:
            if cand.stroke_id in used or cand.stroke_id == outer.stroke_id:
                continue
            dist = math.hypot(cand.cx - outer.cx, cand.cy - outer.cy)
            if dist <= 0.45 * outer.rx and _angle_diff_pi(cand.angle_deg, outer.angle_deg) <= 28.0:
                if 0.25 * outer.rx <= cand.rx <= 0.94 * group[-1].rx:
                    group.append(cand)
        if len(group) >= 3:
            group.sort(key=lambda l: l.rx, reverse=True)
            ratios = [group[i + 1].rx / max(group[i].rx, 1e-4) for i in range(len(group) - 1)]
            scale_step = float(np.clip(np.median(ratios), 0.55, 0.90))
            dx = float(np.mean(np.diff([g.cx for g in group])))
            dy = float(np.mean(np.diff([g.cy for g in group])))
            peak_w = float(np.max([g.peak_width for g in group]))
            pressure = float(np.clip((peak_w - hairline) / max(max_w - hairline, 1.0), 0.08, 1.25))
            rules.append(
                NestedWhorlRule(
                    id=f"ipm_whorl_{len(rules):02d}",
                    group="ipm_whorl",
                    pen_id=pen_id,
                    cx=round(outer.cx, 2),
                    cy=round(outer.cy, 2),
                    count=len(group),
                    rx_outer=round(outer.rx, 2),
                    ry_outer=round(outer.ry, 2),
                    scale_step=round(scale_step, 3),
                    drift_x=round(dx, 2),
                    drift_y=round(dy, 2),
                    rotation_deg=round(outer.angle_deg, 2),
                    pressure=round(pressure, 3),
                    pressure_angle_deg=round(outer.pressure_phase_deg, 1),
                )
            )
            for g in group:
                used.add(g.stroke_id)
                claimed.add(g.stroke_id)
    return rules


def _infer_loop_trains(
    loops: list[DetectedLoop],
    claimed: set[str],
    pen_id: str,
    hairline: float,
    max_w: float,
) -> list[LoopTrainRule]:
    """Cluster repeated elliptical loops along curved carrier trajectories into LoopTrainRules."""
    avail = [lp for lp in loops if lp.stroke_id not in claimed]
    if len(avail) < 3:
        return []

    # Build compatibility graph between neighboring ellipses
    n = len(avail)
    adj: dict[int, list[tuple[float, int]]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = avail[i], avail[j]
            d = math.hypot(b.cx - a.cx, b.cy - a.cy)
            mean_r = 0.5 * (a.rx + b.rx)
            size_ratio = max(a.rx, b.rx) / max(min(a.rx, b.rx), 1e-4)
            ang_d = _angle_diff_pi(a.angle_deg, b.angle_deg)
            if 0.35 * mean_r <= d <= 6.2 * mean_r and size_ratio <= 2.2 and ang_d <= 48.0:
                score = d / max(mean_r, 1.0) + 0.02 * ang_d + 0.6 * abs(math.log(size_ratio))
                adj[i].append((score, j))
                adj[j].append((score, i))
    for i in range(n):
        adj[i].sort(key=lambda x: x[0])

    # Extract smooth chains greedily
    used_idx: set[int] = set()
    chains: list[list[int]] = []

    def extend_chain(chain: list[int], at_front: bool) -> None:
        while True:
            tip = chain[0] if at_front else chain[-1]
            prev = chain[1] if (at_front and len(chain) >= 2) else (chain[-2] if (not at_front and len(chain) >= 2) else None)
            best_cand = None
            best_score = 1e9
            for sc, nbr in adj[tip]:
                if nbr in used_idx:
                    continue
                if prev is not None:
                    v_prev = np.array([avail[tip].cx - avail[prev].cx, avail[tip].cy - avail[prev].cy])
                    v_next = np.array([avail[nbr].cx - avail[tip].cx, avail[nbr].cy - avail[tip].cy])
                    n1 = float(np.linalg.norm(v_prev))
                    n2 = float(np.linalg.norm(v_next))
                    if n1 > 1e-4 and n2 > 1e-4:
                        cos_turn = float(np.clip(np.dot(v_prev, v_next) / (n1 * n2), -1.0, 1.0))
                        if cos_turn < 0.35:  # reject sharp U-turns
                            continue
                        sc += 2.0 * (1.0 - cos_turn)
                if sc < best_score:
                    best_score = sc
                    best_cand = nbr
            if best_cand is None:
                break
            used_idx.add(best_cand)
            if at_front:
                chain.insert(0, best_cand)
            else:
                chain.append(best_cand)

    # Seed from closest compatible pairs
    all_edges = sorted((sc, i, j) for i in range(n) for sc, j in adj[i] if i < j)
    for _, i, j in all_edges:
        if i in used_idx or j in used_idx:
            continue
        used_idx.add(i)
        used_idx.add(j)
        ch = [i, j]
        extend_chain(ch, at_front=False)
        extend_chain(ch, at_front=True)
        if len(ch) >= 3:
            chains.append(ch)
        else:
            used_idx.discard(i)
            used_idx.discard(j)

    rules: list[LoopTrainRule] = []
    for ch in chains:
        seq = [avail[idx] for idx in ch]
        # Orient chain from larger end to smaller end (consistent taper convention)
        if seq[0].rx < seq[-1].rx:
            seq = list(reversed(seq))

        centers = np.array([[l.cx, l.cy] for l in seq], dtype=np.float64)
        ds = np.hypot(np.diff(centers[:, 0]), np.diff(centers[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        tot = float(s[-1])
        if tot < 5.0:
            continue

        # Fit 3- or 4-knot smooth Hobby carrier curve through ellipse centers
        n_ck = 4 if len(seq) >= 6 else 3
        s_k = np.linspace(0.0, tot, n_ck)
        carrier_knots = [
            KnotSpec(
                x=round(float(np.interp(sk, s, centers[:, 0])), 2),
                y=round(float(np.interp(sk, s, centers[:, 1])), 2),
            )
            for sk in s_k
        ]
        # Estimate local tangent along carrier to compute relative tilt
        c_segs = solve_hobby_spline(carrier_knots, closed=False)
        c_pts, c_tans, c_s = sample_spine_uniform(c_segs, n_samples=max(64, len(seq) * 8))
        c_tot = float(c_s[-1])

        rel_tilts = []
        for idx_l, lp in enumerate(seq):
            frac = idx_l / max(len(seq) - 1, 1)
            tx = float(np.interp(frac * c_tot, c_s, c_tans.real))
            ty = float(np.interp(frac * c_tot, c_s, c_tans.imag))
            tang_deg = math.degrees(math.atan2(ty, tx))
            rel = ((lp.angle_deg - tang_deg + 90.0) % 180.0) - 90.0
            rel_tilts.append(rel)

        # Linear trend fits for rx, ry, tilt
        ts_u = np.linspace(0.0, 1.0, len(seq))
        rx_fit = np.polyfit(ts_u, [l.rx for l in seq], 1)
        ry_fit = np.polyfit(ts_u, [l.ry for l in seq], 1)
        tilt_fit = np.polyfit(ts_u, rel_tilts, 1)

        rx_start = max(3.0, float(rx_fit[1]))
        rx_end = max(2.5, float(rx_fit[0] + rx_fit[1]))
        ry_start = max(2.0, float(ry_fit[1]))
        ry_end = max(2.0, float(ry_fit[0] + ry_fit[1]))
        tilt_start = float(tilt_fit[1])
        tilt_end = float(tilt_fit[0] + tilt_fit[1])

        peak_w = float(np.median([l.peak_width for l in seq]))
        pressure = float(np.clip((peak_w - hairline) / max(max_w - hairline, 1.0), 0.08, 1.25))
        phase_med = float(np.median([l.pressure_phase_deg for l in seq]))

        rules.append(
            LoopTrainRule(
                id=f"ipm_loops_{len(rules):02d}",
                group="ipm_loops",
                pen_id=pen_id,
                carrier_knots=carrier_knots,
                loop_count=len(seq),
                spacing=1.0,
                start_u=0.0,
                end_u=1.0,
                rx_start=round(rx_start, 2),
                rx_end=round(rx_end, 2),
                ry_start=round(ry_start, 2),
                ry_end=round(ry_end, 2),
                tilt_deg=round(tilt_start, 2),
                tilt_end_deg=round(tilt_end, 2),
                follow_tangent=True,
                continuous_coil=False,
                pressure=round(pressure, 3),
                pressure_phase_deg=round(phase_med, 1),
            )
        )
        for lp in seq:
            claimed.add(lp.stroke_id)

    return rules


def _infer_feather_fans(
    doc: DeplumeDocument,
    claimed: set[str],
    pen_id: str,
    hairline: float,
    max_w: float,
) -> list[FeatherFanRule]:
    """Cluster open tapering sweeping strokes with graded roots/angles/lengths into FeatherFanRules."""
    pens = doc.pen_map()

    @dataclass
    class OpenFeat:
        stroke_id: str
        p0: np.ndarray
        p1: np.ndarray
        chord_len: float
        angle_deg: float
        arch: float
        peak_width: float
        peak_u: float

    feats: list[OpenFeat] = []
    for st in doc.strokes:
        if st.id in claimed or st.closed:
            continue
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=17)
        if len(exp.spine_pts) < 8:
            continue
        pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        chord = pts[-1] - pts[0]
        clen = float(np.linalg.norm(chord))
        if clen < 32.0:
            continue
        full_w = exp.half_widths_l + exp.half_widths_r
        peak_idx = int(np.argmax(full_w))
        peak_u = peak_idx / max(len(full_w) - 1, 1)
        # Canonical orientation: peak width sits in the first half (root -> tip)
        if peak_u > 0.55:
            pts = pts[::-1]
            full_w = full_w[::-1]
            peak_u = 1.0 - peak_u
            chord = pts[-1] - pts[0]

        ux, uy = chord[0] / clen, chord[1] / clen
        nx, ny = -uy, ux
        rel = pts - pts[0]
        signed_arch = rel[:, 0] * nx + rel[:, 1] * ny
        arch_idx = int(np.argmax(np.abs(signed_arch)))
        arch = float(signed_arch[arch_idx])
        feats.append(
            OpenFeat(
                stroke_id=st.id,
                p0=pts[0],
                p1=pts[-1],
                chord_len=clen,
                angle_deg=math.degrees(math.atan2(uy, ux)),
                arch=arch,
                peak_width=float(np.percentile(full_w, 95)),
                peak_u=peak_u,
            )
        )

    if len(feats) < 3:
        return []

    # Build neighbor graph on compatible roots, angles, and lengths
    n = len(feats)
    adj: dict[int, list[tuple[float, int]]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = feats[i], feats[j]
            d_root = float(np.linalg.norm(b.p0 - a.p0))
            mean_len = 0.5 * (a.chord_len + b.chord_len)
            ang_d = abs(math.degrees(wrap_pi(math.radians(b.angle_deg - a.angle_deg))))
            len_ratio = max(a.chord_len, b.chord_len) / max(min(a.chord_len, b.chord_len), 1.0)
            same_arch = (a.arch * b.arch >= 0) or (abs(a.arch) < 6.0 and abs(b.arch) < 6.0)
            if d_root <= 0.45 * mean_len and ang_d <= 28.0 and len_ratio <= 1.85 and same_arch:
                sc = d_root / max(mean_len, 1.0) + 0.03 * ang_d + 0.5 * abs(math.log(len_ratio))
                adj[i].append((sc, j))
                adj[j].append((sc, i))

    for i in range(n):
        adj[i].sort(key=lambda x: x[0])

    used: set[int] = set()
    rules: list[FeatherFanRule] = []
    all_edges = sorted((sc, i, j) for i in range(n) for sc, j in adj[i] if i < j)
    for _, i, j in all_edges:
        if i in used or j in used:
            continue
        ch = [i, j]
        used.add(i)
        used.add(j)
        for at_front in (False, True):
            while True:
                tip = ch[0] if at_front else ch[-1]
                nxt = next((nb for _, nb in adj[tip] if nb not in used), None)
                if nxt is None:
                    break
                used.add(nxt)
                if at_front:
                    ch.insert(0, nxt)
                else:
                    ch.append(nxt)
        if len(ch) < 3:
            for idx_u in ch:
                used.discard(idx_u)
            continue

        seq = [feats[idx_u] for idx_u in ch]
        roots = np.array([f.p0 for f in seq])
        ds = np.hypot(np.diff(roots[:, 0]), np.diff(roots[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        tot = float(s[-1])
        if tot < 4.0:
            continue
        n_ak = min(3, len(seq))
        s_k = np.linspace(0.0, tot, n_ak)
        anchor_knots = [
            KnotSpec(
                x=round(float(np.interp(sk, s, roots[:, 0])), 2),
                y=round(float(np.interp(sk, s, roots[:, 1])), 2),
            )
            for sk in s_k
        ]
        ts_u = np.linspace(0.0, 1.0, len(seq))
        len_fit = np.polyfit(ts_u, [f.chord_len for f in seq], 1)
        arch_fit = np.polyfit(ts_u, [f.arch for f in seq], 1)
        # Unwrap angles for clean linear fit
        angs_rad = np.unwrap([math.radians(f.angle_deg) for f in seq])
        ang_fit = np.polyfit(ts_u, np.degrees(angs_rad), 1)
        peak_w = float(np.median([f.peak_width for f in seq]))
        pressure = float(np.clip((peak_w - hairline) / max(max_w - hairline, 1.0), 0.1, 1.35))
        p_pos = float(np.clip(np.median([f.peak_u for f in seq]), 0.25, 0.72))

        rules.append(
            FeatherFanRule(
                id=f"ipm_fan_{len(rules):02d}",
                group="ipm_feathers",
                pen_id=pen_id,
                anchor_knots=anchor_knots,
                count=len(seq),
                spacing=1.0,
                length_start=round(max(15.0, float(len_fit[1])), 2),
                length_end=round(max(15.0, float(len_fit[0] + len_fit[1])), 2),
                angle_start_deg=round(float(ang_fit[1]), 2),
                angle_end_deg=round(float(ang_fit[0] + ang_fit[1]), 2),
                arch_start=round(float(arch_fit[1]), 2),
                arch_end=round(float(arch_fit[0] + arch_fit[1]), 2),
                pressure=round(pressure, 3),
                pressure_pos=round(p_pos, 3),
            )
        )
        for f in seq:
            claimed.add(f.stroke_id)

    return rules


def extract_procedural_rules(
    doc: DeplumeDocument,
    *,
    replace_claimed_strokes: bool = True,
    detect_coils: bool = True,
) -> DeplumeDocument:
    """Infer LoopTrainRule, ContinuousCoilRule, NestedWhorlRule, and FeatherFanRule structures.

    Returns a new editable DeplumeDocument with inferred procedural rules (and any
    unclaimed explicit strokes retained intact).
    """
    from .coils import infer_continuous_coils

    out = copy.deepcopy(doc)
    loops = detect_elliptical_loops(out)

    # Calibrate a pointed_flex synthesis pen matching the recovered document's width range
    pens = out.pen_map()
    all_ws = []
    for st in out.strokes:
        if st.width_profile:
            all_ws.extend(wp.wl + wp.wr for wp in st.width_profile)
        else:
            exp = expand_stroke(st, pens.get(st.pen_id, pens["default"]), samples_per_seg=9)
            if len(exp.half_widths_l):
                all_ws.extend((exp.half_widths_l + exp.half_widths_r).tolist())
    hairline = float(np.clip(np.percentile(all_ws, 10), 1.0, 3.0)) if all_ws else 1.5
    max_w = float(np.clip(np.percentile(all_ws, 98), hairline + 3.0, 26.0)) if all_ws else 14.0

    ipm_pen_id = "ipm_pointed_flex"
    if ipm_pen_id not in pens:
        out.pens.append(
            PenSpec(
                id=ipm_pen_id,
                kind="pointed_flex",
                hairline_width=round(hairline, 2),
                max_width=round(max_w, 2),
                nib_angle_deg=-52.0,
                directional_strength=0.35,
            )
        )

    claimed: set[str] = set()
    whorls = _infer_nested_whorls(loops, claimed, ipm_pen_id, hairline, max_w)
    trains = _infer_loop_trains(loops, claimed, ipm_pen_id, hairline, max_w)
    coils, coil_turns = (
        infer_continuous_coils(out, claimed, ipm_pen_id, hairline, max_w)
        if detect_coils
        else ([], [])
    )
    fans = _infer_feather_fans(out, claimed, ipm_pen_id, hairline, max_w)

    inferred_rules: list[ProceduralRule] = [*whorls, *trains, *coils, *fans]
    out.rules.extend(inferred_rules)
    if replace_claimed_strokes and claimed:
        out.strokes = [s for s in out.strokes if s.id not in claimed]

    # Combined oval catalog (closed loops + self-crossing turns + planar cycles) for motif priors
    all_oval_recs = [
        {
            "stroke_id": l.stroke_id,
            "kind": "closed_loop",
            "cx": round(l.cx, 2),
            "cy": round(l.cy, 2),
            "rx": round(l.rx, 2),
            "ry": round(l.ry, 2),
            "angle_deg": round(l.angle_deg, 1),
            "residual": round(l.residual, 3),
            "peak_width": round(l.peak_width, 2),
        }
        for l in loops
    ] + [
        {
            "stroke_id": t.source_stroke_id,
            "kind": t.kind,
            "cx": round(t.cx, 2),
            "cy": round(t.cy, 2),
            "rx": round(t.rx, 2),
            "ry": round(t.ry, 2),
            "angle_deg": round(t.angle_deg, 1),
            "residual": round(t.residual, 3),
            "peak_width": round(t.peak_width, 2),
        }
        for t in coil_turns
    ]

    out.metadata["ipm_summary"] = {
        "detected_loops": len(loops),
        "detected_self_crossing_turns": sum(1 for t in coil_turns if t.kind == "self_crossing"),
        "detected_planar_oval_cycles": sum(1 for t in coil_turns if t.kind == "planar_cycle"),
        "inferred_whorls": len(whorls),
        "inferred_loop_trains": len(trains),
        "inferred_continuous_coils": len(coils),
        "inferred_feather_fans": len(fans),
        "claimed_stroke_count": len(claimed),
        "remaining_explicit_strokes": len(out.strokes),
        "detected_loop_records": all_oval_recs,
    }
    return out
