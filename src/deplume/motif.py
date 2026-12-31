"""Separated ornamental motif priors: same-stroke turns vs. planar pockets vs. sheet-scale macro-arcs.

Fixes a core conflation in earlier inverse procedural modelling:
- **Same-stroke turns / loops** (closed elliptical loops & single-trajectory self-crossing coil turns)
  characterize actual coiled pen rhythm and loop scale.
- **Planar pockets** (background polygons enclosed between *distinct* intersecting strokes)
  are crossing-lattice cells, NOT pen loops; pooling them biases coil radius sharply downward.
- **Macro-arcs & sheet-scale ovals** (long surviving constant-curvature sweeps) characterize
  the large framing ovals and sweeping arcs that govern open corner continuations without
  assuming every gap contains a compact helical coil.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from .coils import detect_planar_oval_cycles, detect_self_crossing_turns
from .ipm import detect_elliptical_loops
from .schema import BoundaryStub, ContinuousCoilRule, DeplumeDocument, LoopTrainRule, MissingRegionSpec
from .stroke import expand_stroke


@dataclass
class SameStrokeTurnPrior:
    """Statistics measured strictly from single-trajectory loops and self-crossing coil turns."""

    count: int
    closed_loop_count: int
    self_crossing_turn_count: int
    median_rx: float
    median_ry: float
    median_aspect: float
    median_tilt_deg: float
    median_spacing: float
    has_coil_evidence: bool


@dataclass
class PlanarPocketStats:
    """Diagnostic statistics of background cells enclosed between distinct intersecting strokes."""

    count: int
    median_rx: float
    median_ry: float
    median_aspect: float


@dataclass
class MacroArcPrior:
    """Sheet-scale framing oval and long sweeping arc statistics from surviving trajectories."""

    count: int
    median_radius_px: float
    p75_radius_px: float
    median_arc_span_px: float
    max_arc_span_px: float
    dominant_tilt_deg: float
    sheet_scale_rx: float
    sheet_scale_ry: float


@dataclass
class SeparatedMotifPrior:
    """Unified container keeping same-stroke turns, planar pockets, and macro-arcs strictly separate."""

    same_stroke: SameStrokeTurnPrior
    planar_pockets: PlanarPocketStats
    macro_arcs: MacroArcPrior
    median_hairline_width: float
    median_peak_width: float
    canvas_width: float
    canvas_height: float

    # Backwards-compatible properties (explicitly backed by same-stroke + macro priors, NEVER planar pockets!)
    @property
    def median_rx(self) -> float:
        return self.same_stroke.median_rx if self.same_stroke.count >= 2 else self.macro_arcs.sheet_scale_rx * 0.55

    @property
    def median_ry(self) -> float:
        return self.same_stroke.median_ry if self.same_stroke.count >= 2 else self.macro_arcs.sheet_scale_ry * 0.55

    @property
    def median_aspect(self) -> float:
        return self.same_stroke.median_aspect if self.same_stroke.count >= 2 else max(
            1.2, self.macro_arcs.sheet_scale_rx / max(self.macro_arcs.sheet_scale_ry, 1.0)
        )

    @property
    def median_tilt_deg(self) -> float:
        return self.same_stroke.median_tilt_deg if self.same_stroke.count >= 2 else self.macro_arcs.dominant_tilt_deg

    @property
    def median_spacing(self) -> float:
        return self.same_stroke.median_spacing

    @property
    def oval_count(self) -> int:
        return self.same_stroke.count + self.macro_arcs.count

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "same_stroke_turns": asdict(self.same_stroke),
            "planar_pockets_excluded_from_coil_prior": asdict(self.planar_pockets),
            "macro_arcs": asdict(self.macro_arcs),
            "median_hairline_width": round(self.median_hairline_width, 3),
            "median_peak_width": round(self.median_peak_width, 3),
        }


def _fit_circle_radius(pts: np.ndarray) -> tuple[float, float]:
    """Algebraic Kasa circle fit returning ``(radius_px, normalized_rms)``."""
    if len(pts) < 5:
        return 1e5, 1.0
    mean = pts.mean(axis=0)
    q = pts - mean
    x, y = q[:, 0], q[:, 1]
    span = max(float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1])), 10.0)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = 0.5 * sol[0], 0.5 * sol[1]
        r2 = sol[2] + cx * cx + cy * cy
        if r2 > 9.0:
            rad = math.sqrt(float(r2))
            dists = np.hypot(x - cx, y - cy) - rad
            rms = float(math.sqrt(float(np.mean(dists * dists))))
            return rad, rms / span
    except np.linalg.LinAlgError:
        pass
    return 1e5, 1.0


def _extract_macro_arc_prior(doc: DeplumeDocument) -> MacroArcPrior:
    """Measure sheet-scale sweeping arc radii and oval spans from long surviving trajectories."""
    pens = doc.pen_map()
    cw, ch = float(doc.canvas.width), float(doc.canvas.height)
    min_dim = max(min(cw, ch), 64.0)
    min_arc_len = max(65.0, 0.08 * min_dim)

    radii: list[float] = []
    spans: list[float] = []
    tilts: list[float] = []
    rx_est: list[float] = []
    ry_est: list[float] = []

    for st in doc.strokes:
        if st.group == "lettering":
            continue
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen, samples_per_seg=15)
        if len(exp.spine_pts) < 12 or float(exp.arc_s[-1]) < min_arc_len:
            continue
        pts = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
        s = exp.arc_s
        tot = float(s[-1])
        # Compute smoothed signed curvature to split long multi-loop strokes into clean sweeping sub-arcs
        dxy = np.gradient(pts, axis=0)
        ds = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-5)
        ang = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        kappa = np.gradient(ang) / ds
        if len(kappa) >= 9:
            kern = np.ones(7, dtype=np.float64) / 7.0
            kappa_s = np.convolve(kappa, kern, mode="same")
        else:
            kappa_s = kappa

        # Partition into constant-curvature-sign runs of length >= min_arc_len
        signs = np.where(np.abs(kappa_s) < 0.0012, 0, np.sign(kappa_s).astype(int))
        # Propagate non-zero sign across tiny flat inflection transitions
        run_start = 0
        cur_sign = 0
        runs: list[tuple[int, int]] = []
        for i in range(len(signs)):
            si = int(signs[i])
            if si == 0:
                continue
            if cur_sign == 0:
                cur_sign = si
            elif si != cur_sign:
                if float(s[i] - s[run_start]) >= min_arc_len:
                    runs.append((run_start, i))
                run_start = i
                cur_sign = si
        if float(tot - s[run_start]) >= min_arc_len:
            runs.append((run_start, len(pts) - 1))

        for i0, i1 in runs:
            sub = pts[i0 : i1 + 1]
            sub_len = float(s[i1] - s[i0])
            if len(sub) < 8 or sub_len < min_arc_len:
                continue
            # Also split excessively long spirals (> 420 px) into overlapping sweeping segments
            n_chunks = max(1, int(math.ceil(sub_len / 320.0)))
            edges = np.linspace(0, len(sub) - 1, n_chunks + 1).astype(int)
            for c_i in range(n_chunks):
                chunk = sub[edges[c_i] : edges[c_i + 1] + 1]
                if len(chunk) < 6:
                    continue
                chord = float(np.hypot(chunk[-1, 0] - chunk[0, 0], chunk[-1, 1] - chunk[0, 1]))
                if chord < 38.0:
                    continue
                rad, norm_rms = _fit_circle_radius(chunk)
                if 28.0 <= rad <= max(cw, ch) * 0.95 and norm_rms < 0.18:
                    radii.append(rad)
                    spans.append(chord)
                    # Principal axis angle & semi-axes estimate from bounding PCA
                    q = chunk - chunk.mean(axis=0)
                    cov = np.cov(q.T)
                    evals, evecs = np.linalg.eigh(cov)
                    maj = evecs[:, 1]
                    tilts.append(math.degrees(math.atan2(float(maj[1]), float(maj[0]))))
                    proj_maj = q @ evecs[:, 1]
                    proj_min = q @ evecs[:, 0]
                    # For a half/quarter oval arc, major half-span approximates rx (or rad)
                    rx_est.append(max(rad * 0.85, 0.55 * float(proj_maj.max() - proj_maj.min())))
                    ry_est.append(max(rad * 0.45, 0.75 * float(proj_min.max() - proj_min.min())))

    if not radii:
        return MacroArcPrior(
            count=0,
            median_radius_px=round(0.22 * min_dim, 2),
            p75_radius_px=round(0.32 * min_dim, 2),
            median_arc_span_px=round(0.25 * min_dim, 2),
            max_arc_span_px=round(0.35 * min_dim, 2),
            dominant_tilt_deg=-12.0,
            sheet_scale_rx=round(0.20 * min_dim, 2),
            sheet_scale_ry=round(0.11 * min_dim, 2),
        )

    rad_arr = np.array(radii, dtype=np.float64)
    sp_arr = np.array(spans, dtype=np.float64)
    rx_arr = np.array(rx_est, dtype=np.float64)
    ry_arr = np.array(ry_est, dtype=np.float64)
    # Circular median tilt modulo 180 deg
    th2 = np.radians(2.0 * np.array(tilts, dtype=np.float64))
    dom_tilt = 0.5 * math.degrees(math.atan2(float(np.mean(np.sin(th2))), float(np.mean(np.cos(th2)))))

    return MacroArcPrior(
        count=len(radii),
        median_radius_px=round(float(np.median(rad_arr)), 2),
        p75_radius_px=round(float(np.percentile(rad_arr, 75)), 2),
        median_arc_span_px=round(float(np.median(sp_arr)), 2),
        max_arc_span_px=round(float(np.max(sp_arr)), 2),
        dominant_tilt_deg=round(dom_tilt, 2),
        sheet_scale_rx=round(float(np.clip(np.percentile(rx_arr, 70), 0.10 * min_dim, 0.42 * max(cw, ch))), 2),
        sheet_scale_ry=round(float(np.clip(np.percentile(ry_arr, 70), 0.06 * min_dim, 0.28 * max(cw, ch))), 2),
    )


def estimate_separated_motif_prior(doc: DeplumeDocument) -> SeparatedMotifPrior:
    """Estimate separated same-stroke turn, planar-pocket, and macro-arc priors strictly from surviving ink."""
    cw, ch = float(doc.canvas.width), float(doc.canvas.height)
    scale_ref = max(min(cw, ch), 64.0)

    # 1. Measure empirical stroke widths across surviving strokes
    pens = doc.pen_map()
    all_w: list[float] = []
    for st in doc.strokes:
        if st.width_profile:
            all_w.extend(wp.wl + wp.wr for wp in st.width_profile)
        else:
            exp = expand_stroke(st, pens.get(st.pen_id, pens["default"]), samples_per_seg=9)
            if len(exp.half_widths_l):
                all_w.extend((exp.half_widths_l + exp.half_widths_r).tolist())
    hair_w = float(np.clip(np.percentile(all_w, 12), 0.8, 4.0)) if all_w else 1.5
    peak_w = float(np.clip(np.percentile(all_w, 96), hair_w + 1.5, 28.0)) if all_w else 8.0

    # 2. Same-stroke turns ONLY (closed elliptical loops + single-stroke self-crossing turns!)
    closed_loops = detect_elliptical_loops(doc)
    sc_turns = detect_self_crossing_turns(doc)
    same_recs = [
        {"cx": l.cx, "cy": l.cy, "rx": l.rx, "ry": l.ry, "angle_deg": l.angle_deg}
        for l in closed_loops
    ] + [
        {"cx": t.cx, "cy": t.cy, "rx": t.rx, "ry": t.ry, "angle_deg": t.angle_deg}
        for t in sc_turns
    ]
    has_existing_coil_rule = any(isinstance(r, (LoopTrainRule, ContinuousCoilRule)) for r in doc.rules)

    if same_recs:
        rxs = np.array([r["rx"] for r in same_recs], dtype=np.float64)
        rys = np.array([r["ry"] for r in same_recs], dtype=np.float64)
        angs = np.array([r["angle_deg"] for r in same_recs], dtype=np.float64)
        centers = np.array([[r["cx"], r["cy"]] for r in same_recs], dtype=np.float64)
        if len(centers) >= 2:
            dmat = np.hypot(centers[:, 0:1] - centers[:, 0:1].T, centers[:, 1:2] - centers[:, 1:2].T)
            np.fill_diagonal(dmat, 1e9)
            med_sp = float(np.clip(np.median(np.min(dmat, axis=1)), 0.7 * float(np.median(rxs)), 3.5 * float(np.median(rxs))))
        else:
            med_sp = float(1.4 * np.median(rxs))
        same_prior = SameStrokeTurnPrior(
            count=len(same_recs),
            closed_loop_count=len(closed_loops),
            self_crossing_turn_count=len(sc_turns),
            median_rx=round(float(np.median(rxs)), 2),
            median_ry=round(float(np.median(rys)), 2),
            median_aspect=round(float(np.median(rxs / np.maximum(rys, 1.0))), 3),
            median_tilt_deg=round(float(np.median(angs)), 2),
            median_spacing=round(med_sp, 2),
            has_coil_evidence=bool(len(sc_turns) >= 2 or len(closed_loops) >= 3 or has_existing_coil_rule),
        )
    else:
        same_prior = SameStrokeTurnPrior(
            count=0,
            closed_loop_count=0,
            self_crossing_turn_count=0,
            median_rx=round(max(22.0, 0.08 * scale_ref), 2),
            median_ry=round(max(13.0, 0.045 * scale_ref), 2),
            median_aspect=1.75,
            median_tilt_deg=-15.0,
            median_spacing=round(max(30.0, 0.09 * scale_ref), 2),
            has_coil_evidence=bool(has_existing_coil_rule),
        )

    # 3. Planar pockets between DISTINCT intersecting strokes (kept strictly separate!)
    pockets = detect_planar_oval_cycles(doc)
    if pockets:
        p_rx = np.array([p.rx for p in pockets], dtype=np.float64)
        p_ry = np.array([p.ry for p in pockets], dtype=np.float64)
        pocket_stats = PlanarPocketStats(
            count=len(pockets),
            median_rx=round(float(np.median(p_rx)), 2),
            median_ry=round(float(np.median(p_ry)), 2),
            median_aspect=round(float(np.median(p_rx / np.maximum(p_ry, 1.0))), 3),
        )
    else:
        pocket_stats = PlanarPocketStats(count=0, median_rx=0.0, median_ry=0.0, median_aspect=1.0)

    # 4. Sheet-scale macro-arcs & long sweeping curves
    macro_prior = _extract_macro_arc_prior(doc)

    return SeparatedMotifPrior(
        same_stroke=same_prior,
        planar_pockets=pocket_stats,
        macro_arcs=macro_prior,
        median_hairline_width=round(hair_w, 3),
        median_peak_width=round(peak_w, 3),
        canvas_width=cw,
        canvas_height=ch,
    )


def recommend_oval_turn_depth(
    stub_a: BoundaryStub,
    stub_b: BoundaryStub,
    motif: SeparatedMotifPrior,
) -> tuple[float, str]:
    """Recommend oval-turn apex depth by distinguishing macro-oval sweeps from tight same-stroke turns.

    Returns ``(recommended_depth_px, scale_regime)`` where ``scale_regime`` is
    ``"macro_oval"`` or ``"same_stroke_turn"``.
    """
    dist = math.hypot(stub_b.point[0] - stub_a.point[0], stub_b.point[1] - stub_a.point[1])
    k_avg = 0.5 * (abs(stub_a.curvature) + abs(stub_b.curvature))
    r_local = 1.0 / max(k_avg, 1e-4)

    # If local stubs have broad curvature (large osculating radius) or wide chord separation,
    # use the sheet-scale macro-oval prior rather than compact same-stroke loop radius!
    is_macro = (
        r_local > max(75.0, 1.65 * motif.same_stroke.median_rx)
        or dist > max(90.0, 1.75 * motif.same_stroke.median_rx)
        or not motif.same_stroke.has_coil_evidence
    )
    if is_macro:
        target = max(0.68 * dist, min(motif.macro_arcs.sheet_scale_rx, 0.95 * r_local))
        return float(target), "macro_oval"
    target = max(0.55 * dist, 0.95 * motif.same_stroke.median_rx)
    return float(target), "same_stroke_turn"


def should_propose_coil_in_region(
    stubs: Sequence[BoundaryStub],
    region: MissingRegionSpec,
    motif: SeparatedMotifPrior,
    has_truncated_coil_rule: bool = False,
) -> tuple[bool, str]:
    """Decide whether a compact helical coil hypothesis is actually supported by surviving evidence.

    Prevents assuming every open tear or corner contains a multi-turn spring!
    """
    if has_truncated_coil_rule:
        return True, "truncated_surviving_rule"
    if region.kind == "hole":
        return False, "bounded_interior_hole"
    if not motif.same_stroke.has_coil_evidence:
        return False, "no_same_stroke_coil_evidence"
    if not stubs:
        return False, "no_boundary_stubs"

    # Check local curvature radii of entering stubs: if stubs are predominantly low-curvature
    # macro-sweeps (R > 110 px), they indicate sheet-scale macro-ovals rather than a compact coil.
    local_radii = [1.0 / max(abs(s.curvature), 1e-4) for s in stubs]
    med_r = float(np.median(local_radii))
    if med_r > max(125.0, 2.4 * motif.same_stroke.median_rx) and motif.same_stroke.self_crossing_turn_count < 4:
        return False, f"local_stubs_macro_sweep_R={med_r:.0f}px"
    return True, f"same_stroke_turns={motif.same_stroke.count}_medR={med_r:.0f}px"
