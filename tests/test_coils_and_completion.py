"""Tests for self-crossing continuous coil IPM, blind missing-region completion, and protected lettering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deplume import (
    MissingRegionSpec,
    RecoveryConfig,
    apply_variation,
    build_specimen,
    complete_missing_regions,
    detect_planar_oval_cycles,
    detect_self_crossing_turns,
    evaluate_blind_completion_against_original,
    expand_document,
    extract_procedural_rules,
    mask_alpha_with_regions,
    recover_from_alpha,
    render_document_alpha,
)
from deplume.cli import main as cli_main


def test_self_crossing_continuous_coil_ipm() -> None:
    gt = build_specimen("self_crossing_continuous_coil")
    alpha = render_document_alpha(gt)
    rec = recover_from_alpha(alpha, name="rec_coil", cfg=RecoveryConfig()).document
    sc_turns = detect_self_crossing_turns(rec)
    pl_turns = detect_planar_oval_cycles(rec)
    assert len(sc_turns) + len(pl_turns) >= 4

    ipm = extract_procedural_rules(rec)
    coil_rules = [r for r in ipm.rules if r.kind == "continuous_coil"]
    assert len(coil_rules) >= 1
    assert coil_rules[0].turns >= 3.0


def test_blind_completion_on_masked_loop_train_beats_spline_baseline() -> None:
    gt = build_specimen("elliptical_loop_train")
    alpha = render_document_alpha(gt)
    # Mask out the right 3 loops of the train completely blind
    reg = MissingRegionSpec(
        id="masked_right",
        polygon=[(440.0, 50.0), (720.0, 50.0), (720.0, 210.0), (440.0, 210.0)],
        kind="synthetic_mask",
        description="Withheld right 3 loops of elliptical train",
    )
    masked_a, _ = mask_alpha_with_regions(alpha, [reg])
    rec = recover_from_alpha(masked_a, name="masked_lt").document
    ipm = extract_procedural_rules(rec)
    comp = complete_missing_regions(ipm, [reg])

    assert len(comp.completion_hypotheses) >= 4
    # Must preserve ambiguity (non-zero entropy across hypotheses)
    assert comp.metadata["completion_summary"]["hypothesis_entropy"] > 0.2

    scores = [
        evaluate_blind_completion_against_original(alpha, gt, comp, reg, idx)
        for idx in range(len(comp.completion_hypotheses))
    ]
    proc_scores = [s for s in scores if s["strategy"] in ("procedural_oval_loop", "procedural_coil_continuation")]
    spline_scores = [s for s in scores if s["strategy"] == "spline_extrapolation"]
    assert proc_scores and spline_scores
    # Procedural completion recovers loops inside the masked region while simple spline baseline recovers 0 loops
    best_proc = min(proc_scores, key=lambda s: s["loop_count_abs_err"])
    assert best_proc["pred_loops_in_mask"] >= 1
    assert best_proc["loop_count_abs_err"] < spline_scores[0]["loop_count_abs_err"]


def test_protected_lettering_zero_drift_under_flourish_editing() -> None:
    gt = build_specimen("thick_crosses_hairline")
    # Tag fine_hairline as protected lettering and thick_sweep as editable flourish
    gt.strokes[1].group = "lettering"
    gt.strokes[0].group = "flourish"
    gt.protected_groups = ["lettering"]

    before = {e.stroke_id: e for e in expand_document(gt)}
    varied = apply_variation(gt, sweep_scale=1.22, pressure_scale=1.45, rotation_deg=8.0)
    after = {e.stroke_id: e for e in expand_document(varied)}

    # Lettering must remain bit-for-bit identical (0.0 px drift)
    drift_letter = float(np.max(np.abs(before["fine_hairline"].spine_pts - after["fine_hairline"].spine_pts)))
    width_drift_letter = float(
        np.max(
            np.abs(
                (before["fine_hairline"].half_widths_l + before["fine_hairline"].half_widths_r)
                - (after["fine_hairline"].half_widths_l + after["fine_hairline"].half_widths_r)
            )
        )
    )
    disp_flourish = float(np.mean(np.abs(before["thick_sweep"].spine_pts - after["thick_sweep"].spine_pts)))
    assert drift_letter == 0.0
    assert width_drift_letter == 0.0
    assert disp_flourish > 5.0


def test_cli_complete_end_to_end(tmp_path: Path) -> None:
    spec_p = tmp_path / "th.deplume.json"
    png_p = tmp_path / "th.png"
    rec_p = tmp_path / "rec.deplume.json"
    reg_p = tmp_path / "regions.json"
    comp_p = tmp_path / "comp.deplume.json"
    rdir = tmp_path / "renders"

    assert cli_main(["specimen", "thick_crosses_hairline", "-o", str(spec_p)]) == 0
    assert cli_main(["render", str(spec_p), "-o", str(png_p)]) == 0
    assert cli_main(["recover", str(png_p), "-o", str(rec_p)]) == 0
    reg_p.write_text(
        json.dumps([{"id": "mask0", "polygon": [[210, 170], [290, 170], [290, 260], [210, 260]], "kind": "synthetic_mask"}])
    )
    assert cli_main(["complete", str(rec_p), "--regions", str(reg_p), "-o", str(comp_p), "--render-dir", str(rdir)]) == 0
    assert comp_p.exists()
    assert len(list(rdir.glob("*.svg"))) >= 4


def test_exterior_parallel_stroke_break_rejected_as_hole_stub() -> None:
    """Exterior stroke breaks running parallel outside a hole must NOT be extracted as hole stubs."""
    from deplume import CanvasSpec, DeplumeDocument, KnotSpec, PenSpec, StrokeSpec, extract_boundary_stubs

    doc = DeplumeDocument(
        name="ext_break",
        canvas=CanvasSpec(width=300.0, height=240.0),
        pens=[PenSpec(id="v", kind="variable_width")],
        strokes=[
            # Broken exterior horizontal stroke 16 px below the hole polygon (y=186 vs hole y in [80..170])
            StrokeSpec(
                id="ext_left",
                pen_id="v",
                knots=[KnotSpec(x=40.0, y=186.0, pressure=2.0), KnotSpec(x=140.0, y=186.0, pressure=2.0)],
            ),
            StrokeSpec(
                id="ext_right",
                pen_id="v",
                knots=[KnotSpec(x=152.0, y=186.0, pressure=2.0), KnotSpec(x=250.0, y=186.0, pressure=2.0)],
            ),
        ],
    )
    hole = MissingRegionSpec(
        id="h0",
        polygon=[(90.0, 80.0), (210.0, 80.0), (210.0, 170.0), (90.0, 170.0)],
        kind="hole",
    )
    stubs = extract_boundary_stubs(doc, [hole], boundary_margin_px=24.0)
    assert stubs == []


def test_boundary_kink_split_and_competing_hole_pairings() -> None:
    """Rim-crossing degree-2 corner must split into 2 stubs, recover 3/3 continuations at Top-1,
    and enumerate distinct competing pairings for kind='hole' (never forcing rank 0)."""
    from deplume import (
        CanvasSpec,
        DeplumeDocument,
        KnotSpec,
        PenSpec,
        StrokeSpec,
        TerminalSpec,
        WidthSample,
        summarize_top1_vs_oracle,
    )

    gt = DeplumeDocument(
        name="rim_cross_hole",
        canvas=CanvasSpec(width=420.0, height=340.0),
        pens=[PenSpec(id="var", kind="variable_width")],
        strokes=[
            StrokeSpec(
                id="cA",
                pen_id="var",
                knots=[
                    KnotSpec(x=35.0, y=108.0),
                    KnotSpec(x=140.0, y=125.0),
                    KnotSpec(x=215.0, y=132.0),
                    KnotSpec(x=290.0, y=122.0),
                    KnotSpec(x=385.0, y=95.0),
                ],
                width_profile=[WidthSample(u=0.0, wl=1.2, wr=1.2), WidthSample(u=1.0, wl=1.2, wr=1.2)],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="cB",
                pen_id="var",
                knots=[
                    KnotSpec(x=118.0, y=35.0),
                    KnotSpec(x=140.0, y=125.0),
                    KnotSpec(x=200.0, y=188.0),
                    KnotSpec(x=295.0, y=218.0),
                    KnotSpec(x=388.0, y=212.0),
                ],
                width_profile=[WidthSample(u=0.0, wl=2.4, wr=2.4), WidthSample(u=1.0, wl=2.4, wr=2.4)],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="cC",
                pen_id="var",
                knots=[
                    KnotSpec(x=285.0, y=40.0),
                    KnotSpec(x=242.0, y=118.0),
                    KnotSpec(x=198.0, y=186.0),
                    KnotSpec(x=136.0, y=245.0),
                    KnotSpec(x=52.0, y=296.0),
                ],
                width_profile=[WidthSample(u=0.0, wl=2.8, wr=2.8), WidthSample(u=1.0, wl=2.8, wr=2.8)],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )
    hole = MissingRegionSpec(
        id="syn_hole",
        polygon=[(139.0, 124.0), (262.0, 114.0), (274.0, 224.0), (144.0, 236.0)],
        kind="hole",
    )
    alpha = render_document_alpha(gt)
    masked_a, _ = mask_alpha_with_regions(alpha, [hole])
    rec = recover_from_alpha(masked_a, name="rec_rim", cfg=RecoveryConfig(supersample=2)).document
    comp = complete_missing_regions(rec, [hole], boundary_margin_px=18.0, max_alt_pairings=3)

    # 1. Must split the rim-crossing kink and recover all 6 stubs with 0 false positives
    assert len(comp.metadata["completion_summary"]["boundary_kink_splits"]) >= 1
    assert len(comp.boundary_stubs) == 6

    # 2. Must enumerate multiple DISTINCT pairings for kind="hole" (no rank-0 lock!)
    distinct_hole_pairings = {
        tuple(sorted(tuple(sorted(p)) for p in h.region_pairings.get("syn_hole", [])))
        for h in comp.completion_hypotheses
    }
    assert len(distinct_hole_pairings) >= 3

    # 3. Evaluate all hypotheses against exact vector GT: Top-1 must get 3/3 continuations & 0 crossing confusions
    scores = [
        evaluate_blind_completion_against_original(alpha, gt, comp, hole, i)
        for i in range(len(comp.completion_hypotheses))
    ]
    summ = summarize_top1_vs_oracle(scores)
    top1 = summ["top1"]
    assert top1["stub_precision"] == 1.0
    assert top1["stub_recall"] == 1.0
    assert top1["continuation_precision"] == 1.0
    assert top1["continuation_recall"] == 1.0
    assert top1["continuation_f1"] == 1.0
    assert top1["crossing_confusion_count"] == 0
    assert top1["missed_stroke_coverage"] < 0.15


def test_per_region_evaluator_penalizes_crossing_confusion() -> None:
    """Connecting two strokes that merely CROSS inside a hole must score 0.0 continuation F1
    and record crossing_confusion_count == 2 (not false 100% from whole-image connected components!)."""
    import copy

    gt = build_specimen("thick_crosses_hairline")
    hole = MissingRegionSpec(
        id="center_x_hole",
        polygon=[(210.0, 145.0), (310.0, 145.0), (310.0, 235.0), (210.0, 235.0)],
        kind="hole",
    )
    alpha = render_document_alpha(gt)
    masked_a, _ = mask_alpha_with_regions(alpha, [hole])
    rec = recover_from_alpha(masked_a, name="rec_x", cfg=RecoveryConfig(supersample=2)).document
    comp = complete_missing_regions(rec, [hole], boundary_margin_px=18.0, max_alt_pairings=3)

    # Top-1 should recover 2/2 true continuations cleanly
    top1_sc = evaluate_blind_completion_against_original(alpha, gt, comp, hole, 0)
    assert top1_sc["continuation_f1"] == 1.0
    assert top1_sc["crossing_confusion_count"] == 0

    # Deliberately construct a crossing-confused hypothesis by swapping the two pairs
    bad_doc = copy.deepcopy(comp)
    p0, p1 = bad_doc.completion_hypotheses[0].region_pairings["center_x_hole"][:2]
    swapped = [(p0[0], p1[0]), (p0[1], p1[1])]
    bad_doc.completion_hypotheses[0].pairings = swapped
    bad_doc.completion_hypotheses[0].region_pairings["center_x_hole"] = swapped
    bad_sc = evaluate_blind_completion_against_original(alpha, gt, bad_doc, hole, 0)
    assert bad_sc["continuation_precision"] == 0.0
    assert bad_sc["continuation_recall"] == 0.0
    assert bad_sc["continuation_f1"] == 0.0
    assert bad_sc["crossing_confusion_count"] == 2

