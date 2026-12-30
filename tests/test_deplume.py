"""Comprehensive test suite for deplume geometry, synthesis, inverse recovery, IPM, and CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from deplume import (
    DeplumeDocument,
    KnotSpec,
    PenSpec,
    RecoveryConfig,
    StrokeSpec,
    TerminalSpec,
    apply_variation,
    build_specimen,
    document_to_svg,
    evaluate_recovery_against_gt,
    expand_document,
    extract_procedural_rules,
    fit_ellipse_pca,
    recover_from_alpha,
    render_document_alpha,
    solve_hobby_spline,
    verify_independent_editability,
)
from deplume.cli import main as cli_main


def test_hobby_open_semicircle_accuracy() -> None:
    R = 100.0
    knots = [
        KnotSpec(x=R, y=0.0),
        KnotSpec(x=0.0, y=R),
        KnotSpec(x=-R, y=0.0),
    ]
    segs = solve_hobby_spline(knots, closed=False)
    assert len(segs) == 2
    ts = np.linspace(0.0, 1.0, 65)
    max_err = max(float(np.max(np.abs(np.abs(s.points_vec(ts)) - R))) for s in segs)
    assert max_err < 0.08


def test_hobby_closed_cyclic_circle_accuracy() -> None:
    R = 80.0
    knots = [
        KnotSpec(x=R * math.cos(2 * math.pi * k / 6), y=R * math.sin(2 * math.pi * k / 6))
        for k in range(6)
    ]
    segs = solve_hobby_spline(knots, closed=True)
    assert len(segs) == 6
    ts = np.linspace(0.0, 1.0, 41)
    max_err = max(float(np.max(np.abs(np.abs(s.points_vec(ts)) - R))) for s in segs)
    assert max_err < 0.05


def test_ellipse_fit_accuracy() -> None:
    th = math.radians(32.0)
    a = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    u = 40.0 * np.cos(a)
    v = 18.0 * np.sin(a)
    x = 200.0 + u * math.cos(th) - v * math.sin(th)
    y = 150.0 + u * math.sin(th) + v * math.cos(th)
    ef = fit_ellipse_pca(np.column_stack([x, y]))
    assert abs(ef["cx"] - 200.0) < 0.5
    assert abs(ef["cy"] - 150.0) < 0.5
    assert abs(ef["rx"] - 40.0) < 0.5
    assert abs(ef["ry"] - 18.0) < 0.5
    assert ef["residual"] < 0.02


def test_document_json_roundtrip(tmp_path: Path) -> None:
    doc = build_specimen("ornamental_bird_flourish")
    p = tmp_path / "bird.deplume.json"
    doc.save(p)
    loaded = DeplumeDocument.load(p)
    assert loaded.name == doc.name
    assert len(loaded.strokes) == len(doc.strokes)
    assert len(loaded.rules) == len(doc.rules)
    svg = document_to_svg(loaded)
    assert "<svg" in svg and "<path" in svg


def test_thick_crosses_hairline_recovery_and_independent_editability() -> None:
    gt = build_specimen("thick_crosses_hairline")
    alpha = render_document_alpha(gt)
    res = recover_from_alpha(alpha, name="rec_thick_hair", cfg=RecoveryConfig())
    rec = res.document
    report = evaluate_recovery_against_gt(gt, rec, ref_alpha=alpha)

    assert report["silhouette"]["iou_05"] >= 0.82
    assert report["trajectory"]["gt_strokes"] == 2
    assert report["trajectory"]["recovered_strokes"] == 2
    assert report["trajectory"]["spine_chamfer_mean_px"] <= 2.2
    assert report["crossings"]["pairing_accuracy_top1"] == 1.0
    assert report["width_recovery"]["unoccluded_mae_px"] <= 1.5
    assert report["width_recovery"]["crossing_occluded_mae_px"] <= 2.5

    # Identify thick vs hairline recovered strokes and verify independent editability!
    exps = expand_document(rec)
    exps.sort(key=lambda e: float(np.max(e.half_widths_l + e.half_widths_r)))
    hair_id, thick_id = exps[0].stroke_id, exps[-1].stroke_id
    edit_res = verify_independent_editability(rec, thick_id=thick_id, hairline_id=hair_id)
    assert edit_res["independent_edit_passed"] is True
    assert edit_res["hairline_spine_drift_px"] == 0.0
    assert edit_res["hairline_width_drift_px"] == 0.0


def test_ablation_no_clustering_degrades_thick_thin_crossing() -> None:
    gt = build_specimen("thick_crosses_hairline")
    alpha = render_document_alpha(gt)
    full = recover_from_alpha(alpha, cfg=RecoveryConfig(cluster_junctions=True)).document
    naive = recover_from_alpha(alpha, cfg=RecoveryConfig(cluster_junctions=False)).document
    rep_full = evaluate_recovery_against_gt(gt, full, ref_alpha=alpha)
    rep_naive = evaluate_recovery_against_gt(gt, naive, ref_alpha=alpha)
    # Without junction clustering, H-junction forks fragment strokes or mis-pair crossings
    assert rep_full["crossings"]["pairing_accuracy_top1"] >= rep_naive["crossings"]["pairing_accuracy_top1"]
    assert rep_full["trajectory"]["fragmentation_ratio"] <= rep_naive["trajectory"]["fragmentation_ratio"]


def test_symmetric_crossing_preserves_hypotheses_and_entropy() -> None:
    gt = build_specimen("symmetric_ambiguous_crossing")
    alpha = render_document_alpha(gt)
    rec = recover_from_alpha(alpha, name="rec_sym").document
    assert len(rec.crossings) >= 1
    x0 = rec.crossings[0]
    assert len(x0.hypotheses) >= 2
    # Equal-width grazing crossing should retain real posterior uncertainty
    assert x0.entropy > 0.15


def test_elliptical_loop_train_recovery_and_ipm() -> None:
    gt = build_specimen("elliptical_loop_train")
    alpha = render_document_alpha(gt)
    rec = recover_from_alpha(alpha, name="rec_loops").document
    rep = evaluate_recovery_against_gt(gt, rec, ref_alpha=alpha)
    assert rep["loops"]["loop_survival_rate"] == 1.0

    ipm_doc = extract_procedural_rules(rec)
    lt_rules = [r for r in ipm_doc.rules if r.kind == "loop_train"]
    assert len(lt_rules) == 1
    assert lt_rules[0].loop_count == 8
    assert len(ipm_doc.strokes) == 0

    # Controlled variation on recovered IPM document changes loop count coherently
    var_doc = apply_variation(ipm_doc, loop_count=11, pressure_scale=1.35, rotation_deg=8.0)
    lt_var = [r for r in var_doc.rules if r.kind == "loop_train"]
    assert lt_var and lt_var[0].loop_count == 11


def test_feather_fan_recovery_and_ipm() -> None:
    gt = build_specimen("feather_plume_fan")
    alpha = render_document_alpha(gt)
    rec = recover_from_alpha(alpha, name="rec_fan").document
    ipm_doc = extract_procedural_rules(rec)
    assert any(r.kind == "feather_fan" for r in ipm_doc.rules)


def test_ornamental_bird_coherent_variation_and_recovery() -> None:
    gt = build_specimen("ornamental_bird_flourish")
    rot_doc = apply_variation(gt, rotation_deg=10.0, pressure_scale=1.2, loop_count=10)
    lt_rules = [r for r in rot_doc.rules if r.kind == "loop_train"]
    assert lt_rules and lt_rules[0].loop_count == 10
    # Verify rule carrier rotated around shared canvas center (not disconnected)
    orig_k0 = gt.rules[1].carrier_knots[0]
    rot_k0 = rot_doc.rules[1].carrier_knots[0]
    assert math.hypot(rot_k0.x - orig_k0.x, rot_k0.y - orig_k0.y) > 5.0

    alpha = render_document_alpha(gt)
    rec = recover_from_alpha(alpha, name="rec_bird").document
    rep = evaluate_recovery_against_gt(gt, rec, ref_alpha=alpha)
    assert rep["silhouette"]["iou_05"] >= 0.88
    assert rep["loops"]["loop_survival_rate"] == 1.0
    assert rep["crossings"]["pairing_accuracy_top1"] >= 0.85


def test_cli_end_to_end(tmp_path: Path) -> None:
    spec_p = tmp_path / "thick_hair.deplume.json"
    png_p = tmp_path / "thick_hair.png"
    rec_p = tmp_path / "recovered.deplume.json"
    var_p = tmp_path / "variant.deplume.json"

    assert cli_main(["specimen", "thick_crosses_hairline", "-o", str(spec_p)]) == 0
    assert cli_main(["render", str(spec_p), "-o", str(png_p)]) == 0
    assert cli_main(["recover", str(png_p), "-o", str(rec_p)]) == 0
    assert cli_main(["vary", str(spec_p), "--pressure", "1.3", "--rotation", "10", "-o", str(var_p)]) == 0
    assert rec_p.exists() and var_p.exists()
