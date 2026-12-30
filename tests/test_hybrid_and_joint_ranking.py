"""Unit and integration tests for hybrid inverse pen-stroke recovery and joint continuation ranking."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import grey_erosion
from shapely.geometry import Polygon

from deplume import (
    BoundaryStub,
    DeplumeDocument,
    HybridConfig,
    MissingRegionSpec,
    build_specimen,
    complete_missing_regions,
    edit_stroke,
    estimate_nib_width_model,
    estimate_separated_motif_prior,
    evaluate_blind_completion_against_original,
    evaluate_recovery_against_gt,
    expand_document,
    extract_region_gt_topology_from_doc,
    mask_alpha_with_regions,
    recover_contour_first_from_alpha,
    recover_hybrid_from_alpha,
    render_document_alpha,
    render_hybrid_trajectories_rgb,
    score_joint_partition_interaction,
    score_pair_joint_trajectory,
    verify_independent_editability,
)
from deplume.cli import main as cli_main
from deplume.complete import _build_bridge_stroke, _stub_pair_endpoint_geometry


def test_hybrid_synthetic_suite_zero_false_merges_and_cusp_retention() -> None:
    """Hybrid inverse model recovers all 6 synthetic specimens with 0 false merges and retains cusps."""
    for name in (
        "continuous_crossing_curves",
        "broad_nib_asymmetric_crossing",
        "parallel_hairlines_crossing",
        "abrupt_cusp_and_crossing",
        "unequal_widths_grazing",
        "thick_crosses_hairline",
    ):
        gt = build_specimen(name)
        alpha = render_document_alpha(gt)
        res = recover_hybrid_from_alpha(alpha, name=name)
        ev = evaluate_recovery_against_gt(gt, res.document, ref_alpha=alpha)
        traj = ev["trajectory"]
        assert traj["recovered_strokes"] == traj["gt_strokes"], f"{name}: {traj}"
        assert traj["missed_gt_strokes"] == 0, f"{name}: {traj}"
        assert traj["spurious_rec_strokes"] == 0, f"{name}: {traj}"
        assert traj["false_merge_count"] == 0, f"{name}: {traj}"
        assert ev["crossings"]["pairing_accuracy_top1"] == 1.0, f"{name}: {ev['crossings']}"
        if name == "abrupt_cusp_and_crossing":
            cusps = sum(int(s.metadata.get("cusp_count", 0)) for s in res.document.strokes)
            assert cusps >= 1, "Hybrid model must preserve legitimate sharp V-cusp as corner knot"
            assert any(k.point_type == "corner" for s in res.document.strokes for k in s.knots)


def test_hybrid_continuous_regime_switch_and_faded_hairline_recovery() -> None:
    """When thin hairlines fade below contour_first's iso threshold, hybrid recovers both strokes
    continuously via subpixel intensity ridges with smooth boundary<->ridge transitions and 0 false merges."""
    gt = build_specimen("thick_crosses_hairline")
    a_full = render_document_alpha(gt)
    # Simulate aged iron-gall hairline fading: thin regions drop to alpha=0.32 (< iso_level=0.38)
    is_thin = grey_erosion(a_full, size=3) < 0.55
    a_faded = np.where(is_thin, a_full * 0.32, a_full)

    res_cf = recover_contour_first_from_alpha(a_faded, name="faded_cf")
    res_hy = recover_hybrid_from_alpha(a_faded, name="faded_hy")
    ev_cf = evaluate_recovery_against_gt(gt, res_cf.document, ref_alpha=a_full)
    ev_hy = evaluate_recovery_against_gt(gt, res_hy.document, ref_alpha=a_full)

    # Pure contour-first drops the faded hairline; hybrid recovers both strokes intact!
    assert ev_cf["trajectory"]["recovered_strokes"] == 1
    assert ev_hy["trajectory"]["recovered_strokes"] == 2
    assert ev_hy["trajectory"]["intact_stroke_recall"] == 1.0
    assert ev_hy["trajectory"]["false_merge_count"] == 0
    assert ev_hy["trajectory"]["spine_chamfer_mean_px"] < 2.0
    assert res_hy.regime_stats["multi_regime_stroke_count"] >= 1
    assert res_hy.regime_stats["regime_switch_count"] >= 1
    assert res_hy.regime_stats["opposed_boundary_fraction"] > 0.2
    assert res_hy.regime_stats["subpixel_ridge_fraction"] > 0.2

    # True independent editability on multi-regime recovered strokes (0.000 px partner drift)
    ws = sorted(
        [(s.id, float(np.median([w.wl + w.wr for w in s.width_profile]))) for s in res_hy.document.strokes],
        key=lambda x: x[1],
    )
    hair_id, thick_id = ws[0][0], ws[1][0]
    ver = verify_independent_editability(res_hy.document, thick_id=thick_id, hairline_id=hair_id)
    assert ver["independent_edit_passed"] is True
    assert ver["hairline_spine_drift_px"] == 0.0
    assert ver["hairline_width_drift_px"] == 0.0

    # Hybrid trajectory visualizer renders cleanly with regime-switch overlays
    rgb = render_hybrid_trajectories_rgb(res_hy.document)
    assert rgb.shape == (int(gt.canvas.height), int(gt.canvas.width), 3)


def test_hybrid_prevents_rim_crossing_collapse_upstream() -> None:
    """Hybrid model keeps boundary-truncated crossings separate upstream without post-hoc kink splitting."""
    gt = build_specimen("continuous_crossing_curves")
    a_full = render_document_alpha(gt)
    hole = MissingRegionSpec(
        id="syn_hole",
        polygon=[(185.0, 125.0), (320.0, 125.0), (320.0, 235.0), (185.0, 235.0)],
        kind="hole",
        description="Synthetic interior hole crossing 3 curves",
    )
    masked, _ = mask_alpha_with_regions(a_full, [hole])
    res_hy = recover_hybrid_from_alpha(masked, name="syn_hole_hy", missing_regions=[hole])
    comp = complete_missing_regions(res_hy.document, [hole], split_boundary_kinks=False, ranker="joint")
    sc = evaluate_blind_completion_against_original(a_full, gt, comp, hole, 0)
    assert sc["stub_recall"] >= 0.83
    assert sc["continuation_f1"] >= 0.80


def test_joint_ranking_rewards_constant_curvature_arc_and_penalizes_anticrossing_swap() -> None:
    """Joint whole-trajectory objective:
    1. Does not over-penalize a clean constant-curvature circular arc (MVC ≈ 0, cocirc ≈ 0).
    2. Penalizes hyperbolic anti-crossing ('kissing') swaps relative to clean transverse crossings.
    """
    gt = build_specimen("broad_nib_asymmetric_crossing")
    nib = estimate_nib_width_model(gt)
    assert nib.sample_count >= 20

    # Constant-curvature circular arc of radius 60 px entering/exiting right edge of a hole
    poly = Polygon([(60.0, 60.0), (180.0, 60.0), (180.0, 180.0), (60.0, 180.0)])
    reg = MissingRegionSpec(id="r_test", polygon=list(poly.exterior.coords)[:-1], kind="hole")
    motif = estimate_separated_motif_prior(gt)

    s_top = BoundaryStub(
        stub_id="s0", stroke_id="a", end="end", region_id="r_test",
        point=(180.0, 90.0), tangent_deg=145.0, curvature=-0.016, width_px=3.2, width_slope=0.0,
    )
    s_bot = BoundaryStub(
        stub_id="s1", stroke_id="b", end="end", region_id="r_test",
        point=(180.0, 155.0), tangent_deg=-145.0, curvature=0.016, width_px=3.2, width_slope=0.0,
    )
    info_arc = score_pair_joint_trajectory(
        s_top, s_bot, None, None, reg, poly, motif, nib, 260.0, 260.0,
        endpoint_geom_fn=_stub_pair_endpoint_geometry, build_bridge_fn=_build_bridge_stroke,
    )
    assert info_arc["is_monotone_arc"] is True
    assert info_arc["cost"] < 2.2, f"Clean constant-curvature arc over-penalized: {info_arc}"

    # Transverse crossing (vertical x horizontal) vs hyperbolic anti-crossing swap
    t = np.linspace(0.0, 1.0, 25)
    # Crossing pair
    p_v = np.column_stack([np.full_like(t, 120.0), 60.0 + 120.0 * t])
    p_h = np.column_stack([60.0 + 120.0 * t, np.full_like(t, 120.0)])
    pinfo_x = {
        (0, 1): {"bridge_pts": p_v, "bridge_kappas": np.zeros(len(t) - 1), "elastica": 0.01},
        (2, 3): {"bridge_pts": p_h, "bridge_kappas": np.zeros(len(t) - 1), "elastica": 0.01},
    }
    pen_cross = score_joint_partition_interaction([(0, 1), (2, 3)], pinfo_x)
    assert pen_cross == 0.0

    # Anti-crossing hyperbolic kissing pair (curving away from each other around (120, 120))
    ang1 = np.linspace(-math.pi / 4, math.pi / 4, 25)
    c1 = np.column_stack([120.0 - 46.0 + 40.0 * np.cos(ang1), 120.0 + 40.0 * np.sin(ang1)])
    ang2 = np.linspace(3 * math.pi / 4, 5 * math.pi / 4, 25)
    c2 = np.column_stack([120.0 + 46.0 + 40.0 * np.cos(ang2), 120.0 + 40.0 * np.sin(ang2)])
    pinfo_kiss = {
        (0, 2): {"bridge_pts": c1, "bridge_kappas": np.full(len(t) - 1, 0.025), "elastica": 0.9},
        (1, 3): {"bridge_pts": c2, "bridge_kappas": np.full(len(t) - 1, 0.025), "elastica": 0.9},
    }
    pen_kiss = score_joint_partition_interaction([(0, 2), (1, 3)], pinfo_kiss)
    assert pen_kiss > 0.35, f"Expected hyperbolic anti-crossing penalty, got {pen_kiss}"


def test_cli_hybrid_recover_and_joint_complete(tmp_path: Path) -> None:
    """CLI exposes --method hybrid on recover and --ranker joint on complete."""
    gt = build_specimen("thick_crosses_hairline")
    alpha = render_document_alpha(gt)
    img_p = tmp_path / "thick_hair.png"
    Image.fromarray(((1.0 - alpha) * 255).astype(np.uint8), mode="L").save(img_p)
    out_json = tmp_path / "hy.deplume.json"
    rc = cli_main(["recover", str(img_p), "-o", str(out_json), "--method", "hybrid"])
    assert rc == 0
    doc = DeplumeDocument.load(out_json)
    assert doc.metadata.get("recovery_method") == "hybrid"
    assert len(doc.strokes) == 2
