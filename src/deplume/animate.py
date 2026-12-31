"""Reusable procedural stroke animation exporter for Deplume documents.

Derives variable-width, arc-length-parameterized pen-drawing tracks directly from a
``DeplumeDocument`` and its expanded Frenet–Serret geometry — never from filled SVG
perimeter dashes. Each exported stroke preserves its exact ``z_order``, ``polarity``,
crossings, and curvature-aware cubic ``finished_d`` silhouette, paired with a
calligraphic timing curve modelled on the human handwriting two-thirds power law
(slowing cleanly through tight turns and heavy nib swells).

Format: ``deplume.animation.v1`` (``DocumentAnimationSpec``).
"""

from __future__ import annotations

import json
import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .procedural import materialize_strokes
from .schema import DeplumeDocument
from .stroke import _sample_spine_widths_and_derivs, cubics_to_svg_d, expand_stroke


class StrokeAnimationTrack(BaseModel):
    """Per-stroke progressive Frenet–Serret ribbon track and exact finished SVG path."""

    id: str
    group: str = "default"
    z_order: int = 0
    polarity: Literal["ink", "cutout"] = "ink"
    closed: bool = False
    fill_rule: Literal["nonzero", "evenodd"] = "nonzero"
    start_time_s: float = 0.0
    duration_s: float = 1.0
    arc_length_px: float = 0.0
    max_width_px: float = 0.0
    finished_d: str
    spine_d: str = ""
    n_samples: int
    lx: list[float]
    ly: list[float]
    rx: list[float]
    ry: list[float]
    cx: list[float]
    cy: list[float]
    t: list[float]
    # Optional intrinsic chord-angle representation (for 1-to-1 topology-preserving morphs)
    x0: float | None = None
    y0: float | None = None
    ch: list[float] | None = None
    ang: list[float] | None = None
    hl: list[float] | None = None
    hr: list[float] | None = None


class DocumentAnimationSpec(BaseModel):
    """Self-contained JSON-serializable animation specification for any Deplume document."""

    schema_version: Literal["deplume.animation.v1"] = "deplume.animation.v1"
    name: str = "untitled"
    view_box: list[float] = Field(min_length=4, max_length=4)
    total_duration_s: float
    strokes: list[StrokeAnimationTrack]


def compute_calligraphic_timing(
    s: np.ndarray,
    kappa: np.ndarray,
    widths: np.ndarray,
    *,
    curvature_scale: float = 1.6,
    pressure_weight: float = 0.35,
    endpoint_ease: float = 0.06,
) -> np.ndarray:
    """Compute strictly monotone normalized draw times ``t ∈ [0, 1]`` along arc length ``s``.

    Uses the human handwriting two-thirds power law ``v ∝ (1 + α |κ_norm|)^(-1/3)`` combined
    with nib-pressure drag ``(1 + γ w_norm)^(-1)`` and gentle cosine entry/exit easing so
    loops, tight crowns, and shaded downstrokes pace intentionally like a real pointed pen.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    n = len(s_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([0.0], dtype=np.float64)

    total_len = max(float(s_arr[-1] - s_arr[0]), 1e-9)
    u = np.clip((s_arr - s_arr[0]) / total_len, 0.0, 1.0)

    k_abs = np.abs(np.asarray(kappa, dtype=np.float64))
    k_ref = max(float(np.percentile(k_abs, 90)), 1e-3)
    k_norm = np.clip(k_abs / k_ref, 0.0, 6.0)
    speed_curv = np.power(1.0 + max(0.0, curvature_scale) * k_norm, -1.0 / 3.0)

    w_arr = np.maximum(0.0, np.asarray(widths, dtype=np.float64))
    w_ref = max(float(np.max(w_arr)), 1e-3)
    w_norm = np.clip(w_arr / w_ref, 0.0, 1.0)
    speed_press = 1.0 / (1.0 + max(0.0, pressure_weight) * w_norm)

    # Smooth cosine ramp on landing and lift (floored well above 0 so t stays crisp and lively)
    ease = np.ones(n, dtype=np.float64)
    ef = max(0.0, min(0.25, float(endpoint_ease)))
    if ef > 1e-6:
        lo = u < ef
        hi = u > (1.0 - ef)
        ease[lo] = 0.42 + 0.58 * 0.5 * (1.0 - np.cos(math.pi * (u[lo] / ef)))
        ease[hi] = 0.42 + 0.58 * 0.5 * (1.0 - np.cos(math.pi * ((1.0 - u[hi]) / ef)))

    speed = np.maximum(speed_curv * speed_press * ease, 0.08)
    ds = np.maximum(np.diff(s_arr), 1e-9)
    v_mid = 0.5 * (speed[:-1] + speed[1:])
    dt = ds / v_mid
    t = np.concatenate([[0.0], np.cumsum(dt)])
    t_end = float(t[-1])
    if t_end <= 1e-12:
        return u
    t = t / t_end
    t[0] = 0.0
    t[-1] = 1.0
    # Guarantee strict monotonicity for interpolation
    eps = 1e-6
    for i in range(1, n):
        if t[i] <= t[i - 1]:
            t[i] = min(1.0, t[i - 1] + eps)
    if t[-1] != 1.0:
        t = (t - t[0]) / max(float(t[-1] - t[0]), 1e-12)
        t[0] = 0.0
        t[-1] = 1.0
    return t


def _adaptive_sample_indices(
    s: np.ndarray,
    T: np.ndarray,
    widths: np.ndarray,
    max_samples: int,
) -> np.ndarray:
    """Select arclength stations weighted by distance, turning angle, and width change."""
    n = len(s)
    if n <= max_samples or max_samples < 4:
        return np.arange(n, dtype=int)

    ds = np.maximum(np.diff(s), 0.0)
    tot_s = max(float(ds.sum()), 1e-9)
    th = np.unwrap(np.arctan2(T.imag, T.real))
    dth = np.abs(np.diff(th))
    tot_th = max(float(dth.sum()), 1e-9)
    dw = np.abs(np.diff(widths))
    tot_w = max(float(dw.sum()), 1e-9)

    weight = 0.42 * (ds / tot_s) + 0.42 * (dth / tot_th) + 0.16 * (dw / tot_w)
    cum = np.concatenate([[0.0], np.cumsum(weight)])
    cum /= max(float(cum[-1]), 1e-9)

    targets = np.linspace(0.0, 1.0, max_samples)
    idx = np.searchsorted(cum, targets, side="left")
    idx = np.clip(idx, 0, n - 1)
    idx[0] = 0
    idx[-1] = n - 1
    uniq = np.unique(idx)
    if len(uniq) < 2:
        return np.array([0, n - 1], dtype=int)
    return uniq


def _round_list(arr: np.ndarray, decimals: int) -> list[float]:
    return [round(float(v), decimals) for v in arr]


def _polyline_d(cx: np.ndarray, cy: np.ndarray, decimals: int = 2) -> str:
    if len(cx) < 2:
        return ""
    fmt = f"{{:.{decimals}f}}"
    parts = [f"M{fmt.format(cx[0])} {fmt.format(cy[0])}"]
    parts.extend(f"L{fmt.format(x)} {fmt.format(y)}" for x, y in zip(cx[1:], cy[1:]))
    return " ".join(parts)


def _compute_tight_view_box(
    all_contours: list[list],
    all_spines: list[np.ndarray],
    canvas_w: float,
    canvas_h: float,
    pad_frac: float,
) -> list[float]:
    pts: list[complex] = []
    for contours in all_contours:
        for contour in contours:
            for seg in contour:
                pts.extend([seg.p0, seg.p1, seg.p2, seg.p3])
    for sp in all_spines:
        if len(sp):
            pts.extend(sp.tolist())
    if not pts:
        return [0.0, 0.0, round(float(canvas_w), 2), round(float(canvas_h), 2)]
    arr = np.asarray(pts, dtype=np.complex128)
    xmin, xmax = float(arr.real.min()), float(arr.real.max())
    ymin, ymax = float(arr.imag.min()), float(arr.imag.max())
    bw = max(1e-3, xmax - xmin)
    bh = max(1e-3, ymax - ymin)
    pad = max(bw, bh) * pad_frac
    return [
        round(xmin - pad, 2),
        round(ymin - pad, 2),
        round(bw + 2.0 * pad, 2),
        round(bh + 2.0 * pad, 2),
    ]


def export_document_animation(
    doc: DeplumeDocument,
    *,
    target_duration_s: float | None = None,
    lift_pause_range_s: tuple[float, float] = (0.08, 0.14),
    max_samples_per_stroke: int = 260,
    sampling: Literal["adaptive", "uniform"] = "adaptive",
    fixed_samples: int | None = None,
    pad_frac: float = 0.05,
    fixed_box: tuple[float, float, float, float] | None = None,
    include_intrinsic: bool = False,
    decimals: int = 2,
) -> DocumentAnimationSpec:
    """Export a ``DocumentAnimationSpec`` directly from a ``DeplumeDocument``.

    Args:
        doc: Source editable document (explicit strokes or procedural rules).
        target_duration_s: Optional total playback duration (in seconds) to normalize to.
        lift_pause_range_s: Min/max pen-lift pause (seconds) between consecutive strokes.
        max_samples_per_stroke: Cap for ``sampling="adaptive"``.
        sampling: ``"adaptive"`` (weighted by arc length, turning angle, and width change)
            or ``"uniform"`` (uniform normalized arc length ``u`` for morphing).
        fixed_samples: Station count when ``sampling="uniform"``.
        pad_frac: Tight bounding-box padding fraction when ``fixed_box`` is omitted.
        fixed_box: Explicit ``(vx, vy, vw, vh)`` viewBox matching static SVG output.
        include_intrinsic: Include ``x0, y0, ch, ang, hl, hr`` for intrinsic curvature morphs.
        decimals: Coordinate rounding precision for compact JSON payloads.
    """
    pens = doc.pen_map()
    strokes = materialize_strokes(doc)

    prepared = []
    all_contours = []
    all_spines = []

    for st in strokes:
        pen = pens.get(st.pen_id, pens["default"])
        _, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, _, _ = _sample_spine_widths_and_derivs(
            st, pen
        )
        exp = expand_stroke(st, pen)
        if not exp.contours or len(c_all) < 2:
            continue
        finished_d = cubics_to_svg_d(exp.contours, closed=True)
        if not finished_d:
            continue
        prepared.append((st, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, exp))
        all_contours.append(exp.contours)
        all_spines.append(c_all)

    if fixed_box is not None:
        view_box = [round(float(v), 2) for v in fixed_box]
    else:
        view_box = _compute_tight_view_box(
            all_contours, all_spines, doc.canvas.width, doc.canvas.height, pad_frac
        )

    if not prepared:
        return DocumentAnimationSpec(
            name=doc.name,
            view_box=view_box,
            total_duration_s=0.0,
            strokes=[],
        )

    # Compute raw sub-linear stroke durations and pen-lift pauses
    raw_durs: list[float] = []
    raw_pauses: list[float] = []
    p_lo, p_hi = float(lift_pause_range_s[0]), float(lift_pause_range_s[1])
    prev_end: complex | None = None

    for _, c_all, _, _, s_all, _, _, _ in prepared:
        arc_len = max(float(s_all[-1] - s_all[0]), 1.0)
        raw_durs.append(0.018 * (arc_len ** 0.62))
        if prev_end is None:
            raw_pauses.append(0.0)
        else:
            jump = abs(c_all[0] - prev_end)
            frac = min(1.0, jump / 420.0)
            raw_pauses.append(p_lo + (p_hi - p_lo) * frac)
        prev_end = complex(c_all[-1])

    raw_total = sum(raw_durs) + sum(raw_pauses)
    scale = (
        float(target_duration_s) / max(raw_total, 1e-6)
        if target_duration_s is not None and target_duration_s > 0.0
        else 1.0
    )

    tracks: list[StrokeAnimationTrack] = []
    cursor = 0.0

    for idx, (st, c_all, T_all, kappa_all, s_all, hl_safe, hr_safe, exp) in enumerate(prepared):
        cursor += raw_pauses[idx] * scale
        dur = raw_durs[idx] * scale

        N_L = 1j * T_all
        pts_l = c_all + N_L * hl_safe
        pts_r = c_all - N_L * hr_safe
        widths_tot = hl_safe + hr_safe
        t_full = compute_calligraphic_timing(s_all, kappa_all, widths_tot)

        if sampling == "uniform":
            m = int(fixed_samples or max_samples_per_stroke)
            m = max(2, m)
            s_norm = (s_all - s_all[0]) / max(float(s_all[-1] - s_all[0]), 1e-9)
            u_grid = np.linspace(0.0, 1.0, m)
            cx = np.interp(u_grid, s_norm, c_all.real)
            cy = np.interp(u_grid, s_norm, c_all.imag)
            lx = np.interp(u_grid, s_norm, pts_l.real)
            ly = np.interp(u_grid, s_norm, pts_l.imag)
            rx = np.interp(u_grid, s_norm, pts_r.real)
            ry = np.interp(u_grid, s_norm, pts_r.imag)
            hl_s = np.interp(u_grid, s_norm, hl_safe)
            hr_s = np.interp(u_grid, s_norm, hr_safe)
            t_s = np.interp(u_grid, s_norm, t_full)
            t_s[0] = 0.0
            t_s[-1] = 1.0
        else:
            pick = _adaptive_sample_indices(s_all, T_all, widths_tot, max_samples_per_stroke)
            cx = c_all.real[pick]
            cy = c_all.imag[pick]
            lx = pts_l.real[pick]
            ly = pts_l.imag[pick]
            rx = pts_r.real[pick]
            ry = pts_r.imag[pick]
            hl_s = hl_safe[pick]
            hr_s = hr_safe[pick]
            t_s = t_full[pick]
            t_s[0] = 0.0
            t_s[-1] = 1.0

        # Ensure strict timing precision after rounding
        t_list = _round_list(t_s, 4)
        t_list[0] = 0.0
        t_list[-1] = 1.0
        for i in range(1, len(t_list)):
            if t_list[i] <= t_list[i - 1]:
                t_list[i] = min(1.0, round(t_list[i - 1] + 0.0001, 4))

        finished_d = cubics_to_svg_d(exp.contours, closed=True)
        spine_d = _polyline_d(cx, cy, decimals=decimals)

        intrinsic_kwargs: dict[str, object] = {}
        if include_intrinsic:
            dx = np.diff(cx)
            dy = np.diff(cy)
            ch = np.hypot(dx, dy)
            ang = np.unwrap(np.arctan2(dy, dx))
            intrinsic_kwargs = {
                "x0": round(float(cx[0]), decimals),
                "y0": round(float(cy[0]), decimals),
                "ch": _round_list(ch, max(decimals, 3)),
                "ang": _round_list(ang, 4),
                "hl": _round_list(hl_s, max(decimals, 2)),
                "hr": _round_list(hr_s, max(decimals, 2)),
            }

        arc_len = float(s_all[-1] - s_all[0])
        track = StrokeAnimationTrack(
            id=st.id,
            group=st.group,
            z_order=int(st.z_order),
            polarity=st.polarity,
            closed=bool(st.closed),
            fill_rule="evenodd" if st.closed else "nonzero",
            start_time_s=round(cursor, 4),
            duration_s=round(dur, 4),
            arc_length_px=round(arc_len, 2),
            max_width_px=round(float(widths_tot.max()), 2),
            finished_d=finished_d,
            spine_d=spine_d,
            n_samples=len(cx),
            lx=_round_list(lx, decimals),
            ly=_round_list(ly, decimals),
            rx=_round_list(rx, decimals),
            ry=_round_list(ry, decimals),
            cx=_round_list(cx, decimals),
            cy=_round_list(cy, decimals),
            t=t_list,
            **intrinsic_kwargs,
        )
        tracks.append(track)
        cursor += dur

    return DocumentAnimationSpec(
        name=doc.name,
        view_box=view_box,
        total_duration_s=round(cursor, 4),
        strokes=tracks,
    )


def export_document_animation_json(doc: DeplumeDocument, **kwargs) -> str:
    """Serialize ``export_document_animation(doc, **kwargs)`` as compact JSON."""
    spec = export_document_animation(doc, **kwargs)
    return json.dumps(spec.model_dump(exclude_none=True), separators=(",", ":"))
