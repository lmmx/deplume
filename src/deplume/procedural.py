"""Forward procedural synthesis engine, parametric variation, and stroke/crossing editing.

Evaluates geometric rules (LoopTrainRule, FeatherFanRule, NestedWhorlRule, CrossHatchRule)
into concrete Hobby G2 StrokeSpecs, supports controlled family synthesis (varying loop_count,
spacing, rotation, pressure, sweep), and supports independent editing of individual strokes
and crossing hypothesis switching.
"""

from __future__ import annotations

import copy
import math
from typing import Sequence

import numpy as np

from .geometry import sample_spine_uniform, solve_hobby_spline
from .schema import (
    ContinuousCoilRule,
    CrossHatchRule,
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
    NestedWhorlRule,
    ProceduralRule,
    StrokeSpec,
    TerminalSpec,
)


def _rotate_knots(knots: Sequence[KnotSpec], angle_deg: float, cx: float, cy: float) -> list[KnotSpec]:
    if abs(angle_deg) < 1e-6:
        return [k.model_copy() for k in knots]
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    out: list[KnotSpec] = []
    for k in knots:
        dx, dy = k.x - cx, k.y - cy
        nk = k.model_copy()
        nk.x = cx + dx * ct - dy * st
        nk.y = cy + dx * st + dy * ct
        if nk.in_angle_deg is not None:
            nk.in_angle_deg += angle_deg
        if nk.out_angle_deg is not None:
            nk.out_angle_deg += angle_deg
        out.append(nk)
    return out


def _scale_carrier(knots: Sequence[KnotSpec], sweep_scale: float) -> list[KnotSpec]:
    if abs(sweep_scale - 1.0) < 1e-6 or len(knots) < 2:
        return [k.model_copy() for k in knots]
    x0, y0 = knots[0].x, knots[0].y
    out: list[KnotSpec] = []
    for k in knots:
        nk = k.model_copy()
        nk.x = x0 + (k.x - x0) * sweep_scale
        nk.y = y0 + (k.y - y0) * sweep_scale
        out.append(nk)
    return out


def _make_ellipse_knots(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    pressure: float,
    pressure_phase_deg: float,
    n_knots: int = 8,
) -> list[KnotSpec]:
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    ph0 = math.radians(pressure_phase_deg)
    knots: list[KnotSpec] = []
    for i in range(n_knots):
        a = (2.0 * math.pi * i) / n_knots
        u = rx * math.cos(a)
        v = ry * math.sin(a)
        x = cx + u * ct - v * st
        y = cy + u * st + v * ct
        # Smooth pointed-pen downstroke swell centered on pressure_phase_deg
        swell = max(0.0, math.cos(a - ph0)) ** 2.0
        p = 0.04 + pressure * swell
        knots.append(KnotSpec(x=round(x, 3), y=round(y, 3), pressure=round(p, 4)))
    return knots


def evaluate_loop_train(rule: LoopTrainRule) -> list[StrokeSpec]:
    """Synthesize either chained closed elliptical loops or a continuous cycloidal coil along a carrier."""
    carrier = _scale_carrier(rule.carrier_knots, rule.sweep_scale)
    if abs(rule.rotation_deg) > 1e-6 and carrier:
        cx_c = float(np.mean([k.x for k in carrier]))
        cy_c = float(np.mean([k.y for k in carrier]))
        carrier = _rotate_knots(carrier, rule.rotation_deg, cx_c, cy_c)

    segs = solve_hobby_spline(carrier, closed=False)
    if not segs:
        return []
    pts, tans, s_arc = sample_spine_uniform(segs, n_samples=max(120, rule.loop_count * 24))
    tot = float(s_arc[-1])
    if tot < 1e-5:
        return []

    n = rule.loop_count
    # Spacing scales the effective carrier span around its midpoint
    mid_u = 0.5 * (rule.start_u + rule.end_u)
    half_span = 0.5 * (rule.end_u - rule.start_u) * rule.spacing
    u_min = max(0.0, mid_u - half_span)
    u_max = min(1.0, mid_u + half_span)
    if u_max <= u_min + 1e-4:
        u_min, u_max = 0.05, 0.95

    tilt_end = rule.tilt_end_deg if rule.tilt_end_deg is not None else rule.tilt_deg

    if rule.continuous_coil:
        # Single continuous trochoidal pen trajectory looping smoothly along the carrier!
        pts_coil: list[KnotSpec] = []
        steps_per_loop = 8
        total_steps = n * steps_per_loop + 1
        for k in range(total_steps):
            frac = k / max(total_steps - 1, 1)
            u_c = u_min + (u_max - u_min) * frac
            s_q = u_c * tot
            cx = float(np.interp(s_q, s_arc, pts.real))
            cy = float(np.interp(s_q, s_arc, pts.imag))
            tx = float(np.interp(s_q, s_arc, tans.real))
            ty = float(np.interp(s_q, s_arc, tans.imag))
            tang_ang = math.degrees(math.atan2(ty, tx)) if rule.follow_tangent else 0.0
            tilt = rule.tilt_deg + (tilt_end - rule.tilt_deg) * frac
            ang = math.radians(tang_ang + tilt)
            ct, st = math.cos(ang), math.sin(ang)

            rx = (rule.rx_start + (rule.rx_end - rule.rx_start) * frac) * rule.sweep_scale
            ry = (rule.ry_start + (rule.ry_end - rule.ry_start) * frac) * rule.sweep_scale
            phase = 2.0 * math.pi * (k / steps_per_loop)
            lu = rx * math.cos(phase)
            lv = ry * math.sin(phase)
            x = cx + lu * ct - lv * st
            y = cy + lu * st + lv * ct
            ph0 = math.radians(rule.pressure_phase_deg)
            swell = max(0.0, math.cos(phase - ph0)) ** 2.0
            # Fade entry and exit cleanly
            env = math.sin(math.pi * min(max(frac, 0.0), 1.0)) ** 0.35
            p = 0.03 + rule.pressure * swell * env
            pts_coil.append(KnotSpec(x=round(x, 3), y=round(y, 3), pressure=round(p, 4)))

        return [
            StrokeSpec(
                id=f"{rule.id}_coil",
                group=rule.group,
                pen_id=rule.pen_id,
                knots=pts_coil,
                closed=False,
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.05),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.05),
                z_order=rule.z_order,
                rule_id=rule.id,
                rule_index=0,
            )
        ]

    us = np.linspace(u_min, u_max, n) if n > 1 else np.array([mid_u])
    strokes: list[StrokeSpec] = []
    for idx, u_val in enumerate(us):
        frac = idx / max(n - 1, 1)
        s_q = float(u_val) * tot
        cx = float(np.interp(s_q, s_arc, pts.real))
        cy = float(np.interp(s_q, s_arc, pts.imag))
        tx = float(np.interp(s_q, s_arc, tans.real))
        ty = float(np.interp(s_q, s_arc, tans.imag))
        tang_ang = math.degrees(math.atan2(ty, tx)) if rule.follow_tangent else 0.0
        tilt = rule.tilt_deg + (tilt_end - rule.tilt_deg) * frac
        rx = max(2.5, (rule.rx_start + (rule.rx_end - rule.rx_start) * frac) * rule.sweep_scale)
        ry = max(2.0, (rule.ry_start + (rule.ry_end - rule.ry_start) * frac) * rule.sweep_scale)
        knots = _make_ellipse_knots(
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            angle_deg=tang_ang + tilt,
            pressure=rule.pressure * (1.0 - 0.25 * frac),
            pressure_phase_deg=rule.pressure_phase_deg,
            n_knots=8,
        )
        strokes.append(
            StrokeSpec(
                id=f"{rule.id}_{idx:02d}",
                group=rule.group,
                pen_id=rule.pen_id,
                knots=knots,
                closed=True,
                z_order=rule.z_order,
                rule_id=rule.id,
                rule_index=idx,
                metadata={"ellipse": {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle_deg": tang_ang + tilt}},
            )
        )
    return strokes


def evaluate_feather_fan(rule: FeatherFanRule) -> list[StrokeSpec]:
    """Synthesize a graded fan of sweeping pressure-modulated feather plumes."""
    segs = solve_hobby_spline(rule.anchor_knots, closed=False)
    if not segs:
        return []
    pts, tans, s_arc = sample_spine_uniform(segs, n_samples=max(80, rule.count * 16))
    tot = float(s_arc[-1])
    n = rule.count
    mid_u = 0.5
    half_span = min(0.5, 0.48 * rule.spacing)
    us = np.linspace(max(0.0, mid_u - half_span), min(1.0, mid_u + half_span), n) if n > 1 else np.array([0.5])

    strokes: list[StrokeSpec] = []
    for idx, u_val in enumerate(us):
        frac = idx / max(n - 1, 1)
        s_q = float(u_val) * tot
        ax = float(np.interp(s_q, s_arc, pts.real))
        ay = float(np.interp(s_q, s_arc, pts.imag))
        length = (rule.length_start + (rule.length_end - rule.length_start) * frac) * rule.sweep_scale
        ang_deg = rule.angle_start_deg + (rule.angle_end_deg - rule.angle_start_deg) * frac + rule.rotation_deg
        arch = (rule.arch_start + (rule.arch_end - rule.arch_start) * frac) * rule.sweep_scale

        ang = math.radians(ang_deg)
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux  # perpendicular arch direction

        # 4-knot graceful S-arch feather with pressure swell at pressure_pos
        pp = float(np.clip(rule.pressure_pos, 0.2, 0.8))
        p_peak = rule.pressure * (0.75 + 0.35 * math.sin(math.pi * (0.15 + 0.7 * frac)))
        k0 = KnotSpec(x=ax, y=ay, pressure=0.05)
        k1 = KnotSpec(
            x=ax + ux * (length * pp * 0.72) + nx * (arch * 0.82),
            y=ay + uy * (length * pp * 0.72) + ny * (arch * 0.82),
            pressure=p_peak * 0.92,
        )
        k2 = KnotSpec(
            x=ax + ux * (length * (0.55 + 0.25 * pp)) + nx * (arch * 0.58),
            y=ay + uy * (length * (0.55 + 0.25 * pp)) + ny * (arch * 0.58),
            pressure=p_peak * 0.55,
        )
        k3 = KnotSpec(
            x=ax + ux * length + nx * (-arch * 0.14),
            y=ay + uy * length + ny * (-arch * 0.14),
            pressure=0.02,
        )
        strokes.append(
            StrokeSpec(
                id=f"{rule.id}_{idx:02d}",
                group=rule.group,
                pen_id=rule.pen_id,
                knots=[k0, k1, k2, k3],
                closed=False,
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.22),
                z_order=rule.z_order,
                rule_id=rule.id,
                rule_index=idx,
            )
        )
    return strokes


def evaluate_nested_whorl(rule: NestedWhorlRule) -> list[StrokeSpec]:
    """Synthesize concentric/drifting ovals or a continuous calligraphic spiral whorl."""
    if rule.continuous_spiral:
        n_turns = rule.count
        pts_per_turn = 8
        total = n_turns * pts_per_turn + 1
        th = math.radians(rule.rotation_deg)
        ct, st = math.cos(th), math.sin(th)
        ph0 = math.radians(rule.pressure_angle_deg)
        knots: list[KnotSpec] = []
        for k in range(total):
            turn_f = k / pts_per_turn
            scale = (rule.scale_step ** turn_f) * rule.sweep_scale
            cx = rule.cx + rule.drift_x * turn_f
            cy = rule.cy + rule.drift_y * turn_f
            a = 2.0 * math.pi * turn_f
            u = rule.rx_outer * scale * math.cos(a)
            v = rule.ry_outer * scale * math.sin(a)
            x = cx + u * ct - v * st
            y = cy + u * st + v * ct
            swell = max(0.0, math.cos(a - ph0)) ** 2.2
            p = 0.04 + rule.pressure * swell * (0.45 + 0.55 * (1.0 - turn_f / max(n_turns, 1)))
            knots.append(KnotSpec(x=round(x, 3), y=round(y, 3), pressure=round(p, 4)))
        return [
            StrokeSpec(
                id=f"{rule.id}_spiral",
                group=rule.group,
                pen_id=rule.pen_id,
                knots=knots,
                closed=False,
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.06),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.08),
                z_order=rule.z_order,
                rule_id=rule.id,
                rule_index=0,
            )
        ]

    strokes: list[StrokeSpec] = []
    for idx in range(rule.count):
        scale = (rule.scale_step ** idx) * rule.sweep_scale
        cx = rule.cx + rule.drift_x * idx
        cy = rule.cy + rule.drift_y * idx
        rx = max(4.0, rule.rx_outer * scale)
        ry = max(3.0, rule.ry_outer * scale)
        knots = _make_ellipse_knots(
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            angle_deg=rule.rotation_deg,
            pressure=rule.pressure * (0.92 ** idx),
            pressure_phase_deg=rule.pressure_angle_deg,
            n_knots=8,
        )
        strokes.append(
            StrokeSpec(
                id=f"{rule.id}_{idx:02d}",
                group=rule.group,
                pen_id=rule.pen_id,
                knots=knots,
                closed=True,
                z_order=rule.z_order,
                rule_id=rule.id,
                rule_index=idx,
                metadata={"ellipse": {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle_deg": rule.rotation_deg}},
            )
        )
    return strokes


def evaluate_cross_hatch(rule: CrossHatchRule) -> list[StrokeSpec]:
    """Synthesize two intersecting curved stroke families along a carrier."""
    segs = solve_hobby_spline(rule.carrier_knots, closed=False)
    if not segs:
        return []
    pts, tans, s_arc = sample_spine_uniform(segs, n_samples=120)
    tot = float(s_arc[-1])
    strokes: list[StrokeSpec] = []

    for fam_tag, count, ang_off in [("a", rule.count_a, rule.angle_a_deg), ("b", rule.count_b, rule.angle_b_deg)]:
        half_span = min(0.48, 0.45 * rule.spacing)
        us = np.linspace(0.5 - half_span, 0.5 + half_span, count) if count > 1 else np.array([0.5])
        for idx, u_val in enumerate(us):
            s_q = float(u_val) * tot
            cx = float(np.interp(s_q, s_arc, pts.real))
            cy = float(np.interp(s_q, s_arc, pts.imag))
            tx = float(np.interp(s_q, s_arc, tans.real))
            ty = float(np.interp(s_q, s_arc, tans.imag))
            ang = math.atan2(ty, tx) + math.radians(ang_off + rule.rotation_deg)
            ux, uy = math.cos(ang), math.sin(ang)
            nx, ny = -uy, ux
            half_L = 0.5 * rule.length * rule.sweep_scale
            arch = rule.arch * rule.sweep_scale
            k0 = KnotSpec(x=cx - ux * half_L, y=cy - uy * half_L, pressure=0.03)
            k1 = KnotSpec(x=cx + nx * arch, y=cy + ny * arch, pressure=rule.pressure)
            k2 = KnotSpec(x=cx + ux * half_L, y=cy + uy * half_L, pressure=0.03)
            strokes.append(
                StrokeSpec(
                    id=f"{rule.id}_{fam_tag}_{idx:02d}",
                    group=rule.group,
                    pen_id=rule.pen_id,
                    knots=[k0, k1, k2],
                    closed=False,
                    start_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
                    end_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
                    z_order=rule.z_order,
                    rule_id=rule.id,
                    rule_index=idx,
                )
            )
    return strokes


def evaluate_continuous_coil(rule: ContinuousCoilRule) -> list[StrokeSpec]:
    """Synthesize a single-pen self-crossing continuous trochoidal coil along a Hobby G2 carrier."""
    carrier = _scale_carrier(rule.carrier_knots, rule.sweep_scale)
    if abs(rule.rotation_deg) > 1e-6 and carrier:
        cx_c = float(np.mean([k.x for k in carrier]))
        cy_c = float(np.mean([k.y for k in carrier]))
        carrier = _rotate_knots(carrier, rule.rotation_deg, cx_c, cy_c)

    segs = solve_hobby_spline(carrier, closed=False)
    if not segs:
        return []
    n_turns = max(0.5, float(rule.turns))
    pts, tans, s_arc = sample_spine_uniform(segs, n_samples=max(120, int(math.ceil(n_turns * 24))))
    tot = float(s_arc[-1])
    if tot < 1e-5:
        return []

    mid_u = 0.5 * (rule.start_u + rule.end_u)
    half_span = 0.5 * (rule.end_u - rule.start_u) * rule.spacing
    u_min = max(0.0, mid_u - half_span)
    u_max = min(1.0, mid_u + half_span)
    if u_max <= u_min + 1e-4:
        u_min, u_max = 0.04, 0.96

    tilt_end = rule.tilt_end_deg if rule.tilt_end_deg is not None else rule.tilt_deg
    steps_per_turn = 8
    total_steps = max(5, int(round(n_turns * steps_per_turn)) + 1)
    ph_start = math.radians(rule.phase_start_deg)
    ph0 = math.radians(rule.pressure_phase_deg)
    dir_sign = float(rule.direction)

    knots: list[KnotSpec] = []
    for k in range(total_steps):
        frac = k / max(total_steps - 1, 1)
        u_c = u_min + (u_max - u_min) * frac
        s_q = u_c * tot
        cx = float(np.interp(s_q, s_arc, pts.real))
        cy = float(np.interp(s_q, s_arc, pts.imag))
        tx = float(np.interp(s_q, s_arc, tans.real))
        ty = float(np.interp(s_q, s_arc, tans.imag))
        tang_ang = math.degrees(math.atan2(ty, tx)) if rule.follow_tangent else 0.0
        tilt = rule.tilt_deg + (tilt_end - rule.tilt_deg) * frac
        ang = math.radians(tang_ang + tilt)
        ct, st_sin = math.cos(ang), math.sin(ang)

        rx = max(2.5, (rule.rx_start + (rule.rx_end - rule.rx_start) * frac) * rule.sweep_scale)
        ry = max(2.0, (rule.ry_start + (rule.ry_end - rule.ry_start) * frac) * rule.sweep_scale)
        phase = ph_start + dir_sign * 2.0 * math.pi * n_turns * frac
        lu = rx * math.cos(phase)
        lv = ry * math.sin(phase)
        x = cx + lu * ct - lv * st_sin
        y = cy + lu * st_sin + lv * ct

        swell = max(0.0, math.cos(phase - ph0)) ** 2.0
        env = math.sin(math.pi * min(max(frac, 0.0), 1.0)) ** 0.25
        p = 0.04 + rule.pressure * swell * (0.35 + 0.65 * env)
        knots.append(KnotSpec(x=round(x, 3), y=round(y, 3), pressure=round(p, 4)))

    return [
        StrokeSpec(
            id=f"{rule.id}_coil",
            group=rule.group,
            pen_id=rule.pen_id,
            knots=knots,
            closed=False,
            start_terminal=TerminalSpec(kind="taper", taper_fraction=0.05),
            end_terminal=TerminalSpec(kind="taper", taper_fraction=0.05),
            z_order=rule.z_order,
            rule_id=rule.id,
            rule_index=0,
        )
    ]


def evaluate_rule(rule: ProceduralRule) -> list[StrokeSpec]:
    if isinstance(rule, LoopTrainRule):
        return evaluate_loop_train(rule)
    if isinstance(rule, FeatherFanRule):
        return evaluate_feather_fan(rule)
    if isinstance(rule, NestedWhorlRule):
        return evaluate_nested_whorl(rule)
    if isinstance(rule, CrossHatchRule):
        return evaluate_cross_hatch(rule)
    if isinstance(rule, ContinuousCoilRule):
        return evaluate_continuous_coil(rule)
    raise TypeError(f"Unsupported rule type: {type(rule)}")


def materialize_strokes(doc: DeplumeDocument) -> list[StrokeSpec]:
    """Return explicit strokes + procedural rule strokes + selected completion strokes, sorted by z_order."""
    all_strokes: list[StrokeSpec] = list(doc.strokes)
    for rule in doc.rules:
        all_strokes.extend(evaluate_rule(rule))
    if doc.selected_completion is not None and 0 <= doc.selected_completion < len(doc.completion_hypotheses):
        hyp = doc.completion_hypotheses[doc.selected_completion]
        all_strokes.extend(hyp.strokes)
        for rule in hyp.rules:
            all_strokes.extend(evaluate_rule(rule))
    all_strokes.sort(key=lambda s: s.z_order)
    return all_strokes


def apply_variation(
    doc: DeplumeDocument,
    *,
    loop_count: int | None = None,
    loop_count_delta: int = 0,
    spacing: float | None = None,
    rotation_deg: float = 0.0,
    pressure_scale: float = 1.0,
    sweep_scale: float = 1.0,
    continuous_coil: bool | None = None,
    target_groups: Sequence[str] | None = None,
    respect_protected: bool = True,
    name_suffix: str = "variant",
) -> DeplumeDocument:
    """Create a coherent controlled parametric variant of a DeplumeDocument.

    When ``target_groups`` is provided or ``doc.protected_groups`` is non-empty
    (with ``respect_protected=True``), protected groups (such as adjacent lettering)
    remain bit-for-bit unchanged while target flourish rules/strokes vary cleanly.
    """
    out = copy.deepcopy(doc)
    out.name = f"{doc.name}_{name_suffix}"

    protected = set(out.protected_groups) if respect_protected else set()
    target_set = set(target_groups) if target_groups is not None else None

    def _is_editable(group: str) -> bool:
        if group in protected:
            return False
        if target_set is not None and group not in target_set:
            return False
        return True

    cx_all = out.canvas.width * 0.5
    cy_all = out.canvas.height * 0.5
    th = math.radians(rotation_deg)
    ct, st_sin = math.cos(th), math.sin(th)

    def _xform_pt(x: float, y: float, piv_x: float = cx_all, piv_y: float = cy_all) -> tuple[float, float]:
        dx = (x - piv_x) * sweep_scale
        dy = (y - piv_y) * sweep_scale
        return piv_x + dx * ct - dy * st_sin, piv_y + dx * st_sin + dy * ct

    def _xform_knots(knots: list[KnotSpec], piv_x: float = cx_all, piv_y: float = cy_all) -> None:
        if abs(rotation_deg) < 1e-6 and abs(sweep_scale - 1.0) < 1e-6:
            return
        for k in knots:
            k.x, k.y = _xform_pt(k.x, k.y, piv_x, piv_y)
            if k.in_angle_deg is not None:
                k.in_angle_deg += rotation_deg
            if k.out_angle_deg is not None:
                k.out_angle_deg += rotation_deg

    def _vary_rule_list(rules_list: list[ProceduralRule], local_pivot: bool = False) -> None:
        for rule in rules_list:
            if not _is_editable(rule.group):
                continue
            if isinstance(rule, LoopTrainRule):
                if loop_count is not None:
                    rule.loop_count = max(2, loop_count)
                elif loop_count_delta != 0:
                    rule.loop_count = max(2, rule.loop_count + loop_count_delta)
                if spacing is not None:
                    rule.spacing = max(0.25, rule.spacing * spacing)
                px = float(np.mean([k.x for k in rule.carrier_knots])) if (local_pivot and rule.carrier_knots) else cx_all
                py = float(np.mean([k.y for k in rule.carrier_knots])) if (local_pivot and rule.carrier_knots) else cy_all
                _xform_knots(rule.carrier_knots, px, py)
                if not rule.follow_tangent:
                    rule.tilt_deg += rotation_deg
                    if rule.tilt_end_deg is not None:
                        rule.tilt_end_deg += rotation_deg
                rule.rx_start *= sweep_scale
                rule.rx_end *= sweep_scale
                rule.ry_start *= sweep_scale
                rule.ry_end *= sweep_scale
                rule.pressure = max(0.02, rule.pressure * pressure_scale)
                if continuous_coil is not None:
                    rule.continuous_coil = continuous_coil
            elif isinstance(rule, ContinuousCoilRule):
                if loop_count is not None:
                    rule.turns = max(1.0, float(loop_count))
                elif loop_count_delta != 0:
                    rule.turns = max(1.0, rule.turns + float(loop_count_delta))
                if spacing is not None:
                    rule.spacing = max(0.25, rule.spacing * spacing)
                px = float(np.mean([k.x for k in rule.carrier_knots])) if (local_pivot and rule.carrier_knots) else cx_all
                py = float(np.mean([k.y for k in rule.carrier_knots])) if (local_pivot and rule.carrier_knots) else cy_all
                _xform_knots(rule.carrier_knots, px, py)
                if not rule.follow_tangent:
                    rule.tilt_deg += rotation_deg
                    if rule.tilt_end_deg is not None:
                        rule.tilt_end_deg += rotation_deg
                rule.rx_start *= sweep_scale
                rule.rx_end *= sweep_scale
                rule.ry_start *= sweep_scale
                rule.ry_end *= sweep_scale
                rule.pressure = max(0.02, rule.pressure * pressure_scale)
            elif isinstance(rule, FeatherFanRule):
                if loop_count_delta != 0:
                    rule.count = max(2, rule.count + loop_count_delta)
                if spacing is not None:
                    rule.spacing = max(0.3, rule.spacing * spacing)
                px = float(np.mean([k.x for k in rule.anchor_knots])) if (local_pivot and rule.anchor_knots) else cx_all
                py = float(np.mean([k.y for k in rule.anchor_knots])) if (local_pivot and rule.anchor_knots) else cy_all
                _xform_knots(rule.anchor_knots, px, py)
                rule.rotation_deg += rotation_deg
                rule.pressure = max(0.02, rule.pressure * pressure_scale)
                rule.sweep_scale = max(0.4, rule.sweep_scale * sweep_scale)
            elif isinstance(rule, NestedWhorlRule):
                if loop_count is not None:
                    rule.count = max(2, loop_count)
                elif loop_count_delta != 0:
                    rule.count = max(2, rule.count + (1 if loop_count_delta > 0 else -1))
                if spacing is not None:
                    rule.scale_step = float(np.clip(rule.scale_step ** (1.0 / max(spacing, 0.3)), 0.52, 0.90))
                if not local_pivot:
                    rule.cx, rule.cy = _xform_pt(rule.cx, rule.cy)
                dx_d = rule.drift_x * sweep_scale
                dy_d = rule.drift_y * sweep_scale
                rule.drift_x = dx_d * ct - dy_d * st_sin
                rule.drift_y = dx_d * st_sin + dy_d * ct
                rule.rotation_deg += rotation_deg
                rule.pressure = max(0.02, rule.pressure * pressure_scale)
                rule.sweep_scale = max(0.4, rule.sweep_scale * sweep_scale)
            elif isinstance(rule, CrossHatchRule):
                if spacing is not None:
                    rule.spacing = max(0.3, rule.spacing * spacing)
                _xform_knots(rule.carrier_knots)
                rule.pressure = max(0.02, rule.pressure * pressure_scale)
                rule.sweep_scale = max(0.4, rule.sweep_scale * sweep_scale)

    use_local_piv = target_set is not None or bool(protected)
    _vary_rule_list(out.rules, local_pivot=use_local_piv)

    def _vary_stroke_obj(st_obj: StrokeSpec, *, local_piv: bool) -> None:
        st_obj.width_scale = max(0.15, st_obj.width_scale * pressure_scale)
        if st_obj.intrinsic_spine is not None:
            from .intrinsic_eval import evaluate_intrinsic_spine_spec

            isp = st_obj.intrinsic_spine
            if local_piv:
                ev = evaluate_intrinsic_spine_spec(isp, n_samples=120)
                px = float(np.mean(ev["xy"][:, 0]))
                py = float(np.mean(ev["xy"][:, 1]))
                isp.x0, isp.y0 = _xform_pt(isp.x0, isp.y0, px, py)
            else:
                isp.x0, isp.y0 = _xform_pt(isp.x0, isp.y0)
            isp.scale = max(0.1, isp.scale * sweep_scale)
            isp.theta0_rad += math.radians(rotation_deg)
            if isp.kind == "compact_loop_train":
                old_n = max(1.0, float(isp.n_loops))
                new_n = old_n
                if loop_count is not None:
                    new_n = max(1.0, float(loop_count))
                elif loop_count_delta:
                    new_n = max(1.0, old_n + float(loop_count_delta))
                if abs(new_n - old_n) > 1e-6:
                    isp.length = float(isp.length) * (new_n / old_n)
                    isp.n_loops = new_n
            if st_obj.continuous_width is not None:
                st_obj.continuous_width.theta_shade_deg = (
                    (st_obj.continuous_width.theta_shade_deg + rotation_deg + 180.0) % 360.0
                ) - 180.0
        elif local_piv and st_obj.knots:
            px = float(np.mean([k.x for k in st_obj.knots]))
            py = float(np.mean([k.y for k in st_obj.knots]))
            _xform_knots(st_obj.knots, px, py)
        elif st_obj.knots:
            _xform_knots(st_obj.knots)

    for st_obj in out.strokes:
        if not _is_editable(st_obj.group):
            continue
        _vary_stroke_obj(st_obj, local_piv=use_local_piv)

    if out.selected_completion is not None and 0 <= out.selected_completion < len(out.completion_hypotheses):
        hyp = out.completion_hypotheses[out.selected_completion]
        _vary_rule_list(hyp.rules, local_pivot=True)
        for st_obj in hyp.strokes:
            if not _is_editable(st_obj.group):
                continue
            _vary_stroke_obj(st_obj, local_piv=True)

    return out


def edit_stroke(
    doc: DeplumeDocument,
    stroke_id: str,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    rotate_deg: float = 0.0,
    pressure_scale: float = 1.0,
    scale: float = 1.0,
    delete: bool = False,
) -> DeplumeDocument:
    """Independently edit or delete a single stroke by ID (both Hobby and first-class intrinsic strokes)."""
    out = copy.deepcopy(doc)
    idx = next((i for i, s in enumerate(out.strokes) if s.id == stroke_id), None)
    if idx is None:
        raise KeyError(f"Stroke '{stroke_id}' not found in document explicit strokes.")
    if delete:
        out.strokes.pop(idx)
        return out

    st = out.strokes[idx]
    if st.intrinsic_spine is not None:
        from .intrinsic_eval import evaluate_intrinsic_spine_spec

        isp = st.intrinsic_spine
        ev = evaluate_intrinsic_spine_spec(isp, n_samples=160)
        cx = float(np.mean(ev["xy"][:, 0]))
        cy = float(np.mean(ev["xy"][:, 1]))
        th = math.radians(rotate_deg)
        ct, st_sin = math.cos(th), math.sin(th)
        rx0, ry0 = (isp.x0 - cx) * scale, (isp.y0 - cy) * scale
        isp.x0 = cx + rx0 * ct - ry0 * st_sin + dx
        isp.y0 = cy + rx0 * st_sin + ry0 * ct + dy
        isp.theta0_rad += th
        isp.scale = max(0.05, isp.scale * scale)
        if st.continuous_width is not None:
            st.continuous_width.theta_shade_deg = ((st.continuous_width.theta_shade_deg + rotate_deg + 180.0) % 360.0) - 180.0
        st.width_scale = max(0.1, st.width_scale * pressure_scale)
        return out

    cx = float(np.mean([k.x for k in st.knots]))
    cy = float(np.mean([k.y for k in st.knots]))
    th = math.radians(rotate_deg)
    ct, st_sin = math.cos(th), math.sin(th)
    for k in st.knots:
        rx, ry = (k.x - cx) * scale, (k.y - cy) * scale
        k.x = cx + rx * ct - ry * st_sin + dx
        k.y = cy + rx * st_sin + ry * ct + dy
        k.pressure = max(0.0, k.pressure * pressure_scale)
        if k.in_angle_deg is not None:
            k.in_angle_deg += rotate_deg
        if k.out_angle_deg is not None:
            k.out_angle_deg += rotate_deg
    st.width_scale = max(0.1, st.width_scale * pressure_scale)
    return out
