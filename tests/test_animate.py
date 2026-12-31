"""Tests for the reusable Frenet–Serret procedural animation exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from deplume import (
    CanvasSpec,
    DeplumeDocument,
    DocumentAnimationSpec,
    KnotSpec,
    PenSpec,
    StrokeSpec,
    compute_calligraphic_timing,
    expand_document,
    export_document_animation,
    export_document_animation_json,
)
from deplume.stroke import cubics_to_svg_d

REPO = Path(__file__).resolve().parent.parent


def test_hero_cartouche_animation_order_timing_and_exact_silhouette() -> None:
    doc = DeplumeDocument.load(REPO / "corpus" / "transfer" / "transfer_v2_double_cartouche_whorls.deplume.json")
    anim = export_document_animation(doc, target_duration_s=3.3, max_samples_per_stroke=240, pad_frac=0.05)
    assert anim.schema_version == "deplume.animation.v1"
    assert [s.id for s in anim.strokes] == ["whorl_left", "whorl_right", "bridge_sweep"]
    assert abs(anim.total_duration_s - 3.3) < 0.02

    expanded = expand_document(doc)
    prev_end = 0.0
    for tr, exp in zip(anim.strokes, expanded):
        assert tr.start_time_s >= prev_end - 1e-6
        assert tr.duration_s > 0.0
        assert tr.n_samples >= 40
        assert tr.t[0] == 0.0 and tr.t[-1] == 1.0
        assert all(tr.t[i] > tr.t[i - 1] for i in range(1, len(tr.t)))
        assert tr.finished_d == cubics_to_svg_d(exp.contours, closed=True)
        prev_end = tr.start_time_s + tr.duration_s

    # JSON round-trip check
    raw = export_document_animation_json(doc, target_duration_s=3.3, max_samples_per_stroke=240, pad_frac=0.05)
    reloaded = DocumentAnimationSpec.model_validate(json.loads(raw))
    assert reloaded.model_dump() == anim.model_dump()


def test_calligraphic_timing_slows_in_tight_turns_and_heavy_swells() -> None:
    s = np.linspace(0.0, 400.0, 401)
    kappa = np.where((s >= 150.0) & (s <= 250.0), 0.12, 0.002)
    widths = np.full_like(s, 3.0)
    t = compute_calligraphic_timing(s, kappa, widths, endpoint_ease=0.0)
    assert t[0] == 0.0 and t[-1] == 1.0
    assert np.all(np.diff(t) > 0.0)
    dt_turn = t[240] - t[160]
    dt_straight = t[120] - t[40]
    assert dt_turn > dt_straight * 1.3

    # Heavy pressure swell should also slow the nib down relative to a hairline
    w_heavy = np.where((s >= 150.0) & (s <= 250.0), 16.0, 1.0)
    t_w = compute_calligraphic_timing(s, np.zeros_like(s), w_heavy, endpoint_ease=0.0)
    assert (t_w[240] - t_w[160]) > (t_w[120] - t_w[40]) * 1.2


def test_uniform_intrinsic_export_chord_angle_reconstruction() -> None:
    doc = DeplumeDocument.load(REPO / "corpus" / "transfer" / "transfer_v2_arched_botanical_loops_10.deplume.json")
    anim = export_document_animation(
        doc,
        sampling="uniform",
        fixed_samples=321,
        include_intrinsic=True,
        decimals=2,
    )
    tr = anim.strokes[0]
    assert tr.ch is not None and tr.ang is not None and tr.hl is not None and tr.hr is not None
    assert tr.x0 is not None and tr.y0 is not None
    assert len(tr.ch) == tr.n_samples - 1
    assert len(tr.ang) == tr.n_samples - 1

    xr = np.concatenate([[tr.x0], tr.x0 + np.cumsum(np.array(tr.ch) * np.cos(tr.ang))])
    yr = np.concatenate([[tr.y0], tr.y0 + np.cumsum(np.array(tr.ch) * np.sin(tr.ang))])
    err = np.hypot(xr - np.array(tr.cx), yr - np.array(tr.cy))
    assert float(err.max()) < 0.25


def test_closed_loop_and_cutout_z_order_preserved() -> None:
    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=1.0, max_width=12.0, nib_angle_deg=-45.0)
    loop = StrokeSpec(
        id="outer_loop",
        pen_id="default",
        closed=True,
        z_order=1,
        knots=[
            KnotSpec(x=100.0, y=50.0, pressure=0.6),
            KnotSpec(x=160.0, y=100.0, pressure=1.0),
            KnotSpec(x=100.0, y=150.0, pressure=0.5),
            KnotSpec(x=40.0, y=100.0, pressure=0.9),
        ],
    )
    cutout = StrokeSpec(
        id="slice_cutout",
        pen_id="default",
        polarity="cutout",
        z_order=2,
        knots=[
            KnotSpec(x=20.0, y=100.0, pressure=0.8),
            KnotSpec(x=100.0, y=95.0, pressure=0.8),
            KnotSpec(x=180.0, y=100.0, pressure=0.8),
        ],
    )
    doc = DeplumeDocument(
        name="loop_with_cutout",
        canvas=CanvasSpec(width=200.0, height=200.0, background="none", ink_color="#141316"),
        pens=[pen],
        strokes=[cutout, loop],
    )
    anim = export_document_animation(doc, max_samples_per_stroke=80)
    assert [s.id for s in anim.strokes] == ["outer_loop", "slice_cutout"]
    assert anim.strokes[0].closed is True and anim.strokes[0].fill_rule == "evenodd"
    assert anim.strokes[1].polarity == "cutout" and anim.strokes[1].z_order == 2
