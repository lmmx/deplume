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
