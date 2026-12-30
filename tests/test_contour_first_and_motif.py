"""Tests for contour-first variable-width recovery, separated motif priors, editability, and oracle ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deplume import (
    BoundaryStub,
    CanvasSpec,
    ContourFirstConfig,
    DeplumeDocument,
    KnotSpec,
    MissingRegionSpec,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
    build_specimen,
    complete_missing_regions,
    edit_stroke,
    estimate_separated_motif_prior,
    evaluate_blind_completion_against_original,
    evaluate_recovery_against_gt,
    expand_document,
    mask_alpha_with_regions,
    recover_contour_first_from_alpha,
    render_document_alpha,
    render_opposed_contours_rgb,
    should_propose_coil_in_region,
    verify_independent_editability,
)
from deplume.cli import main as cli_main


def test_contour_first_synthetic_suite_topology_and_cusp() -> None:
    """Contour-first recovery must achieve exact stroke topology, 100% crossing pairing,
    0 missed/spurious strokes, and retain legitimate abrupt cusps."""
    for sname in (
        "continuous_crossing_curves",
        "broad_nib_asymmetric_crossing",
        "parallel_hairlines_crossing",
        "abrupt_cusp_and_crossing",
        "unequal_widths_grazing",
    ):
        gt = build_specimen(sname)
        alpha = render_document_alpha(gt)
        res = recover_contour_first_from_alpha(alpha, name=f"cf_{sname}", cfg=ContourFirstConfig())
        doc = res.document
        ev = evaluate_recovery_against_gt(gt, doc)

        assert ev["trajectory"]["missed_gt_strokes"] == 0, f"{sname}: missed strokes"
        assert ev["trajectory"]["spurious_rec_strokes"] == 0, f"{sname}: spurious strokes"
        assert ev["trajectory"]["intact_stroke_recall"] == 1.0, f"{sname}: intact recall"
        assert ev["crossings"]["pairing_accuracy_top1"] == 1.0, f"{sname}: crossing pairing"
        # Every recovered stroke must preserve observed opposed contour metadata
        assert all("left_contour" in s.metadata and "right_contour" in s.metadata for s in doc.strokes)

        if sname == "abrupt_cusp_and_crossing":
            # Legitimate V-cusp must be retained explicitly as point_type='corner'
            assert any(k.point_type == "corner" for s in doc.strokes for k in s.knots)
            assert any(z.kind == "cusp" for z in res.ambiguous_zones)


def test_contour_first_prevents_rim_crossing_boomerang_upstream() -> None:
    """At a crossing right on a torn hole rim, contour-first recovery must keep BOTH crossing
    strokes separate upstream (WITHOUT post-hoc split_boundary_kinks!) and recover 3/3 continuations."""
    gt = DeplumeDocument(
        name="rim_cross_upstream",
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
        id="syn_rim",
        polygon=[(139.0, 124.0), (262.0, 114.0), (274.0, 224.0), (144.0, 236.0)],
        kind="hole",
    )
    alpha = render_document_alpha(gt)
    masked_a, _ = mask_alpha_with_regions(alpha, [hole])
    res = recover_contour_first_from_alpha(masked_a, name="cf_rim", missing_regions=[hole])

    # Upstream representation must keep all 6 boundary-truncated strokes separate and flag torn_boundary zones!
    assert len(res.document.strokes) == 6
    assert sum(1 for z in res.ambiguous_zones if z.kind == "torn_boundary") >= 6

    # Complete with split_boundary_kinks=False (NO post-hoc kink splitting!)
    comp = complete_missing_regions(res.document, [hole], split_boundary_kinks=False, boundary_margin_px=18.0)
    top1 = evaluate_blind_completion_against_original(alpha, gt, comp, hole, 0)
    assert top1["stub_precision"] == 1.0
    assert top1["stub_recall"] == 1.0
    assert top1["continuation_precision"] == 1.0
    assert top1["continuation_recall"] == 1.0
    assert top1["continuation_f1"] == 1.0
    assert top1["crossing_confusion_count"] == 0
    assert top1["missed_stroke_coverage"] < 0.05


def test_contour_first_true_variable_width_editability() -> None:
    """Recovered contour-first strokes must be genuinely editable continuous variable-width curves."""
    gt = build_specimen("thick_crosses_hairline")
    alpha = render_document_alpha(gt)
    doc = recover_contour_first_from_alpha(alpha, name="cf_th").document
    assert len(doc.strokes) == 2

    # Identify thick vs hairline by median width
    ws = [(s.id, float(np.median([w.wl + w.wr for w in s.width_profile]))) for s in doc.strokes]
    ws.sort(key=lambda x: x[1])
    hair_id, thick_id = ws[0][0], ws[1][0]

    ed_check = verify_independent_editability(doc, thick_id=thick_id, hairline_id=hair_id)
    assert ed_check["independent_edit_passed"] is True
    assert ed_check["hairline_spine_drift_px"] == 0.0
    assert ed_check["hairline_width_drift_px"] == 0.0

    # Also verify direct width-profile scaling and opposed-contour rendering
    widened = edit_stroke(doc, thick_id, pressure_scale=1.6)
    e_before = {e.stroke_id: e for e in expand_document(doc)}
    e_after = {e.stroke_id: e for e in expand_document(widened)}
    w_before = float(np.mean(e_before[thick_id].half_widths_l + e_before[thick_id].half_widths_r))
    w_after = float(np.mean(e_after[thick_id].half_widths_l + e_after[thick_id].half_widths_r))
    assert w_after > w_before * 1.45

    rgb = render_opposed_contours_rgb(doc)
    assert rgb.shape == (int(gt.canvas.height), int(gt.canvas.width), 3)


def test_separated_motif_prior_distinguishes_pockets_from_turns() -> None:
    """Planar pockets between intersecting curves must NOT fabricate same-stroke coil evidence."""
    # Three intersecting open curves enclose a planar pocket triangle, but have ZERO same-stroke coils!
    doc = build_specimen("continuous_crossing_curves")
    prior = estimate_separated_motif_prior(doc)
    assert prior.same_stroke.count == 0
    assert prior.same_stroke.has_coil_evidence is False
    assert prior.macro_arcs.count >= 1

    tear = MissingRegionSpec(id="open_tear", polygon=[(0, 0), (100, 0), (100, 120), (0, 120)], kind="tear")
    propose, reason = should_propose_coil_in_region([], tear, prior)
    assert propose is False
    assert reason == "no_same_stroke_coil_evidence"

    # By contrast, an actual self-crossing coil specimen MUST show same-stroke coil evidence
    coil_doc = build_specimen("self_crossing_continuous_coil")
    from deplume import materialize_strokes

    mat_coil = coil_doc.model_copy(deep=True)
    mat_coil.strokes = materialize_strokes(coil_doc)
    mat_coil.rules = []
    prior_coil = estimate_separated_motif_prior(mat_coil)
    assert prior_coil.same_stroke.self_crossing_turn_count >= 3
    assert prior_coil.same_stroke.has_coil_evidence is True


def test_cli_recover_contour_first_and_oracle_stubs(tmp_path: Path) -> None:
    spec_p = tmp_path / "cc.deplume.json"
    png_p = tmp_path / "cc.png"
    cf_p = tmp_path / "cf.deplume.json"
    assert cli_main(["specimen", "thick_crosses_hairline", "-o", str(spec_p)]) == 0
    assert cli_main(["render", str(spec_p), "-o", str(png_p)]) == 0
    assert cli_main(["recover", str(png_p), "--method", "contour_first", "-o", str(cf_p)]) == 0
    loaded = DeplumeDocument.load(cf_p)
    assert loaded.metadata.get("recovery_method") == "contour_first"
    assert len(loaded.strokes) == 2

    # Verify oracle_stubs ablation path runs cleanly
    hole = MissingRegionSpec(id="h0", polygon=[(210, 145), (310, 145), (310, 235), (210, 235)], kind="hole")
    ostubs = [
        BoundaryStub(stub_id="o0", stroke_id="s0", end="end", point=(210.0, 190.0), tangent_deg=0.0, width_px=8.0, region_id="h0"),
        BoundaryStub(stub_id="o1", stroke_id="s1", end="start", point=(310.0, 190.0), tangent_deg=180.0, width_px=8.0, region_id="h0"),
    ]
    comp = complete_missing_regions(loaded, [hole], oracle_stubs=ostubs)
    assert comp.metadata["completion_summary"]["used_oracle_stubs"] is True
    assert comp.completion_hypotheses[0].region_pairings["h0"] == [("o0", "o1")]
