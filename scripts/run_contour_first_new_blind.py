#!/usr/bin/env python3
"""Part 2 (STRICTLY BLIND TWO-PHASE): New independent masked intact historical regions on Vive la plume (1605).

Five brand-new intact regions strictly disjoint from:
- earlier controls (ctrl_1, ctrl_2, ctrl_3),
- earlier blind holes (blind_new_1..5), AND
- the revealed lower-left corner tear & interior hole (ll_corner_tear, ll_interior_hole).

Two strictly enforced phases:
  --phase freeze  : Extracts ONLY masked surviving ink, runs skeleton_baseline, skeleton_native_ctrl,
                    and contour_first (isocontour + direct img2bez) blindly, saves & SHA-256 hashes
                    all predictions BEFORE uncovering withheld pixels.
  --phase uncover : Verifies frozen SHA-256 digests, uncovers withheld original ink, runs the
                    oracle_stub_ablation, scores Top-1 strictly separately from Best-of-K Oracle
                    with failure-stage attribution, and renders the 4-way visual contact sheet.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deplume import (
    BoundaryStub,
    ContourFirstConfig,
    DeplumeDocument,
    MissingRegionSpec,
    RecoveryConfig,
    complete_missing_regions,
    evaluate_blind_completion_against_original,
    extract_region_gt_topology_from_alpha,
    make_contact_sheet,
    mask_alpha_with_regions,
    recover_contour_first_from_alpha,
    recover_from_alpha,
    render_document_rgb,
    render_opposed_contours_rgb,
    summarize_top1_vs_oracle,
)
from deplume.preprocess import extract_ink_adaptive
from scripts.run_contour_first_synthetic_and_diag import DEFAULT_IMG2BEZ, _gt_dict_to_oracle_stubs, _scale_doc_coords
from scripts.run_vlp_blind_experiment import WORKING_WIDTH, load_drawing_working_alpha


def _save_jpeg(im: Image.Image, path: Path, quality: int = 91) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def get_fresh_disjoint_historical_regions() -> list[tuple[str, MissingRegionSpec, tuple[int, int, int, int]]]:
    """Five brand-new intact regions of 200614227 (1600x1029 working coords) strictly disjoint from all prior tests."""
    return [
        (
            "fresh_1_upper_left_arch",
            MissingRegionSpec(
                id="fresh_1_upper_left_arch",
                polygon=[(288.0, 138.0), (402.0, 138.0), (402.0, 245.0), (288.0, 245.0)],
                kind="hole",
                description="Upper-left bold crossing oval arches between ctrl_1 (x<=265) and blind_new_1 (x>=450).",
            ),
            (215, 70, 475, 315),
        ),
        (
            "fresh_2_mid_left_V_junction",
            MissingRegionSpec(
                id="fresh_2_mid_left_V_junction",
                polygon=[(422.0, 348.0), (534.0, 348.0), (534.0, 452.0), (422.0, 452.0)],
                kind="hole",
                description="Mid-left V-crossbar, vertical stem, and looping flourish crossings (untouched band).",
            ),
            (350, 275, 610, 525),
        ),
        (
            "fresh_3_center_LA_loops",
            MissingRegionSpec(
                id="fresh_3_center_LA_loops",
                polygon=[(838.0, 248.0), (952.0, 248.0), (952.0, 354.0), (838.0, 354.0)],
                kind="hole",
                description="Center multi-crossing oval loops between blind_new_4 (x<=800) and blind_new_2 (x>=1070).",
            ),
            (765, 175, 1025, 425),
        ),
        (
            "fresh_4_lower_mid_right_weave",
            MissingRegionSpec(
                id="fresh_4_lower_mid_right_weave",
                polygon=[(836.0, 556.0), (942.0, 556.0), (942.0, 660.0), (836.0, 660.0)],
                kind="hole",
                description="Lower-mid-right sweeping crossings between ctrl_2 (x<=820) and ctrl_3 (x>=950).",
            ),
            (760, 485, 1020, 735),
        ),
        (
            "fresh_5_mid_right_M_arch",
            MissingRegionSpec(
                id="fresh_5_mid_right_M_arch",
                polygon=[(1168.0, 458.0), (1282.0, 458.0), (1282.0, 562.0), (1168.0, 562.0)],
                kind="hole",
                description="Mid-right M-flourish variable-width sweeps below blind_new_2 (y<=295) and above ctrl_3 (y>=610).",
            ),
            (1095, 385, 1355, 635),
        ),
    ]


def _extract_native_2x_crop_alpha(
    raw_im: Image.Image,
    crop_box: tuple[int, int, int, int],
    w_work: int,
    h_work: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract high-resolution 2x-working crop directly from 6710x4314 native scan (same preprocessing)."""
    nat_w, nat_h = raw_im.size
    sx, sy = nat_w / w_work, nat_h / h_work
    cx0, cy0, cx1, cy1 = crop_box
    crop = raw_im.crop((int(round(cx0 * sx)), int(round(cy0 * sy)), int(round(cx1 * sx)), int(round(cy1 * sy))))
    tw, th = (cx1 - cx0) * 2, (cy1 - cy0) * 2
    crop_2x = crop.resize((tw, th), Image.Resampling.LANCZOS)
    rgb = np.asarray(crop_2x, dtype=np.uint8)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    ink = extract_ink_adaptive(
        gray,
        bg_window=61,
        noise_sigma_mult=3.8,
        min_floor=0.095,
        ink_saturation=0.52,
        binary_thresh=0.30,
    )
    return rgb, ink.alpha


def _diagnose_failure_stage(t1: dict, ora_t1: dict) -> str:
    """Attribute where any error enters the pipeline by comparing method Top-1 against Oracle-Stub Top-1."""
    if t1["continuation_f1"] >= 0.95 and t1["missed_stroke_coverage"] <= 0.10:
        return "none (clean_recovery)"
    if t1["stub_recall"] < 0.85 or t1["stub_precision"] < 0.80:
        if ora_t1["continuation_f1"] > t1["continuation_f1"] + 0.15:
            return "upstream_representation_or_stub_extraction"
        return "upstream_stubs+downstream_matching"
    if t1["crossing_confusion_count"] > 0:
        return "downstream_matching_crossing_confusion"
    if t1["continuation_f1"] < ora_t1["continuation_f1"] - 0.10:
        return "downstream_ranking_or_stub_tangent"
    return "unseen_interior_topology_or_cusp"


def run_freeze_phase(repo_root: Path, img2bez_bin: str) -> dict:
    """PHASE 1 (BLIND): Generate and cryptographically freeze predictions BEFORE uncovering withheld ink."""
    out_dir = repo_root / "data/contour_first"
    pred_dir = out_dir / "frozen_new_blind_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    raw_path = repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg"
    raw_im = Image.open(raw_path).convert("RGB")
    _, draw_alpha, W, H = load_drawing_working_alpha(raw_path, width=WORKING_WIDTH)

    manifest_regions: dict = {}
    file_hashes: dict[str, str] = {}

    for rid, reg, crop_box in get_fresh_disjoint_historical_regions():
        cx0, cy0, cx1, cy1 = crop_box
        sub_w_alpha = draw_alpha[cy0:cy1, cx0:cx1].copy()
        local_reg = MissingRegionSpec(
            id=rid,
            polygon=[(x - cx0, y - cy0) for x, y in reg.polygon],
            kind="hole",
            description=reg.description,
        )
        # STRICT BLIND MASKING: immediately zero out withheld ink BEFORE recovery!
        masked_w_a, _ = mask_alpha_with_regions(sub_w_alpha, [local_reg])

        # Native high-res (2x working = ~3200px sheet scale) masked input for native skeleton & contour-first!
        _, sub_2x_a = _extract_native_2x_crop_alpha(raw_im, crop_box, W, H)
        local_reg_2x = MissingRegionSpec(
            id=rid,
            polygon=[(x * 2.0, y * 2.0) for x, y in local_reg.polygon],
            kind="hole",
        )
        masked_2x_a, _ = mask_alpha_with_regions(sub_2x_a, [local_reg_2x])

        # Method 1: Current repaired raster-skeleton baseline (working grid ss=2, split_boundary_kinks=True)
        rec_sk_base = recover_from_alpha(masked_w_a, name=f"sk_base_{rid}", cfg=RecoveryConfig(supersample=2)).document
        comp_sk_base = complete_missing_regions(rec_sk_base, [local_reg], split_boundary_kinks=True, boundary_margin_px=18.0, max_alt_pairings=4)

        # Method 2: Native-resolution skeleton control (2x native scan, ss=1, mapped to common frame)
        rec_sk_nat_raw = recover_from_alpha(masked_2x_a, name=f"sk_nat_{rid}", cfg=RecoveryConfig(supersample=1, min_stroke_length_px=12.0)).document
        rec_sk_nat = _scale_doc_coords(rec_sk_nat_raw, 0.5, cx1 - cx0, cy1 - cy0)
        comp_sk_nat = complete_missing_regions(rec_sk_nat, [local_reg], split_boundary_kinks=True, boundary_margin_px=18.0, max_alt_pairings=4)

        # Method 3: Contour-first recovery at native 2x resolution (split_boundary_kinks=False -> pure upstream!)
        rec_cf_nat_raw = recover_contour_first_from_alpha(
            masked_2x_a,
            name=f"cf_nat_{rid}",
            cfg=ContourFirstConfig(frontend="isocontour", max_stroke_width_px=48.0, min_stroke_length_px=10.0),
            missing_regions=[local_reg_2x],
        ).document
        rec_cf_nat = _scale_doc_coords(rec_cf_nat_raw, 0.5, cx1 - cx0, cy1 - cy0)
        comp_cf_nat = complete_missing_regions(rec_cf_nat, [local_reg], split_boundary_kinks=False, boundary_margin_px=18.0, max_alt_pairings=4)

        # Method 3b: Contour-first (working-grid isocontour, split_boundary_kinks=False)
        rec_cf_w = recover_contour_first_from_alpha(
            masked_w_a,
            name=f"cf_work_{rid}",
            cfg=ContourFirstConfig(frontend="isocontour"),
            missing_regions=[local_reg],
        ).document
        comp_cf_w = complete_missing_regions(rec_cf_w, [local_reg], split_boundary_kinks=False, boundary_margin_px=18.0, max_alt_pairings=4)

        reg_files = {}
        for mname, doc in (
            ("skeleton_baseline", comp_sk_base),
            ("skeleton_native_ctrl", comp_sk_nat),
            ("contour_first_native", comp_cf_nat),
            ("contour_first_working", comp_cf_w),
        ):
            p = pred_dir / f"{rid}__{mname}.deplume.json"
            doc.save(p)
            rel = str(p.relative_to(repo_root))
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            file_hashes[rel] = sha
            reg_files[mname] = {
                "path": rel,
                "sha256": sha,
                "stub_count": len(doc.boundary_stubs),
                "hypothesis_count": len(doc.completion_hypotheses),
                "entropy": doc.metadata["completion_summary"]["per_region_ambiguity"][rid]["entropy"],
                "ambiguous_stubs": len(doc.metadata["completion_summary"]["per_region_ambiguity"][rid]["ambiguous_stubs"]),
            }

        manifest_regions[rid] = {
            "description": reg.description,
            "crop_box": list(crop_box),
            "polygon_working": reg.polygon,
            "methods": reg_files,
        }

    manifest = {
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "withheld_masks_uncovered": False,
        "regions": manifest_regions,
        "frozen_files_sha256": file_hashes,
    }
    (out_dir / "frozen_new_blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_uncover_phase(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    """PHASE 2 (UNCOVER): Verify SHA-256 freeze, uncover withheld ink, run oracle-stub ablation, score Top-1 vs Oracle."""
    out_dir = repo_root / "data/contour_first"
    assets_dir = repo_root / "journal/assets"
    manifest = json.loads((out_dir / "frozen_new_blind_manifest.json").read_text())

    # 1. Cryptographically verify every single frozen prediction file!
    for rel_path, expected_sha in manifest["frozen_files_sha256"].items():
        actual = hashlib.sha256((repo_root / rel_path).read_bytes()).hexdigest()
        if actual != expected_sha:
            raise RuntimeError(f"Frozen blind prediction modified! {rel_path}: {actual} != {expected_sha}")

    raw_path = repo_root / "data/raw/rijksmuseum_200614227_drawing_max.jpg"
    draw_rgb, draw_alpha, W, H = load_drawing_working_alpha(raw_path, width=WORKING_WIDTH)

    results_by_region: dict = {}
    panels: list[tuple[str, np.ndarray]] = []

    def _draw_poly(rgb: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
        im = Image.fromarray(rgb.copy())
        ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in poly], outline=(217, 119, 6), width=2)
        return np.asarray(im, dtype=np.uint8)

    for rid, reg, crop_box in get_fresh_disjoint_historical_regions():
        cx0, cy0, cx1, cy1 = crop_box
        sub_gt_a = draw_alpha[cy0:cy1, cx0:cx1].copy()
        sub_gt_rgb = draw_rgb[cy0:cy1, cx0:cx1].copy()
        local_reg = MissingRegionSpec(
            id=rid,
            polygon=[(x - cx0, y - cy0) for x, y in reg.polygon],
            kind="hole",
            description=reg.description,
        )
        # Extract shared local crossing-resolved GT topology strictly ONCE so all 4 methods share IDENTICAL GT!
        gt_topo = extract_region_gt_topology_from_alpha(sub_gt_a, local_reg)
        ora_stubs = _gt_dict_to_oracle_stubs(gt_topo, rid)

        # Load frozen predictions
        loaded_docs = {}
        for mname, minfo in manifest["regions"][rid]["methods"].items():
            loaded_docs[mname] = DeplumeDocument.load(repo_root / minfo["path"])

        # Method 4: Oracle-Boundary-Stub Ablation (feeding exact GT boundary stubs into identical matcher!)
        base_for_ora = copy.deepcopy(loaded_docs["contour_first_native"])
        base_for_ora.completion_hypotheses = []
        base_for_ora.boundary_stubs = []
        base_for_ora.selected_completion = None
        comp_oracle = complete_missing_regions(
            base_for_ora, [local_reg], split_boundary_kinks=False, oracle_stubs=ora_stubs, boundary_margin_px=18.0, max_alt_pairings=4
        )
        loaded_docs["oracle_stub_ablation"] = comp_oracle

        # Score ALL methods identically (Top-1 strictly separated from Best-of-K Oracle!)
        method_scores = {}
        for mname in ("skeleton_baseline", "skeleton_native_ctrl", "contour_first_native", "contour_first_working", "oracle_stub_ablation"):
            doc = loaded_docs[mname]
            scs = [
                evaluate_blind_completion_against_original(sub_gt_a, None, doc, local_reg, i, gt_region_truth=gt_topo)
                for i in range(len(doc.completion_hypotheses))
            ]
            method_scores[mname] = summarize_top1_vs_oracle(scs)

        # Failure-stage attribution relative to oracle-stub ablation
        ora_t1 = method_scores["oracle_stub_ablation"]["top1"]
        for mname in ("skeleton_baseline", "skeleton_native_ctrl", "contour_first_native", "contour_first_working"):
            method_scores[mname]["failure_stage"] = _diagnose_failure_stage(method_scores[mname]["top1"], ora_t1)

        results_by_region[rid] = {
            "description": reg.description,
            "gt_stub_count": len(gt_topo["gt_stubs"]),
            "gt_continuation_count": len(gt_topo["gt_continuations"]),
            "gt_crossing_count": len(gt_topo["gt_crossings"]),
            "methods": method_scores,
        }

        # Render 5-column row: Withheld GT | Skeleton Baseline Top-1 | Native Skeleton Top-1 | Contour-First Top-1 | CF Opposed Contours + Oracle
        def _t1_rgb(doc: DeplumeDocument, col: str) -> np.ndarray:
            dt = copy.deepcopy(doc)
            dt.selected_completion = 0
            return render_document_rgb(dt, show_missing_regions=True, completion_color=col)

        t_sb = method_scores["skeleton_baseline"]["top1"]
        t_sn = method_scores["skeleton_native_ctrl"]["top1"]
        t_cf = method_scores["contour_first_native"]["top1"]
        o_cf = method_scores["contour_first_native"]["oracle_best_of_k"]
        t_or = method_scores["oracle_stub_ablation"]["top1"]

        short = rid.replace("fresh_", "F")
        panels.extend([
            (f"{short}: Withheld GT ({len(gt_topo['gt_continuations'])} cont)", _draw_poly(sub_gt_rgb, local_reg.polygon)),
            (f"Skel Base T1: F1={t_sb['continuation_f1']:.2f} st={t_sb['stub_precision']:.2f}/{t_sb['stub_recall']:.2f} miss={t_sb['missed_stroke_coverage']:.0%}", _t1_rgb(loaded_docs["skeleton_baseline"], "#c2410c")),
            (f"Nat Skel T1: F1={t_sn['continuation_f1']:.2f} st={t_sn['stub_precision']:.2f}/{t_sn['stub_recall']:.2f} miss={t_sn['missed_stroke_coverage']:.0%}", _t1_rgb(loaded_docs["skeleton_native_ctrl"], "#d97706")),
            (f"CF Nat T1: F1={t_cf['continuation_f1']:.2f} (Orc={o_cf['continuation_f1']:.2f}) st={t_cf['stub_precision']:.2f}/{t_cf['stub_recall']:.2f}", _t1_rgb(loaded_docs["contour_first_native"], "#059669")),
            (f"Oracle Stubs T1: F1={t_or['continuation_f1']:.2f} miss={t_or['missed_stroke_coverage']:.0%}", _t1_rgb(loaded_docs["oracle_stub_ablation"], "#7c3aed")),
        ])

    # Compute aggregate summary across all 5 fresh blind regions (Top-1 vs Best-of-K Oracle!)
    agg: dict = {}
    for mname in ("skeleton_baseline", "skeleton_native_ctrl", "contour_first_native", "contour_first_working", "oracle_stub_ablation"):
        t1s = [results_by_region[r]["methods"][mname]["top1"] for r in results_by_region]
        orcs = [results_by_region[r]["methods"][mname]["oracle_best_of_k"] for r in results_by_region]
        agg[mname] = {
            "top1_mean_stub_precision": round(float(np.mean([x["stub_precision"] for x in t1s])), 4),
            "top1_mean_stub_recall": round(float(np.mean([x["stub_recall"] for x in t1s])), 4),
            "top1_mean_continuation_f1": round(float(np.mean([x["continuation_f1"] for x in t1s])), 4),
            "top1_total_crossing_confusions": int(sum(x["crossing_confusion_count"] for x in t1s)),
            "top1_mean_missed_coverage": round(float(np.mean([x["missed_stroke_coverage"] for x in t1s])), 4),
            "top1_mean_chamfer_px": round(float(np.nanmean([x["masked_spine_chamfer_px"] for x in t1s])), 3),
            "top1_mean_width_mae_px": round(float(np.nanmean([x["masked_width_mae_px"] for x in t1s])), 3),
            "oracle_best_of_k_mean_continuation_f1": round(float(np.mean([x["continuation_f1"] for x in orcs])), 4),
            "oracle_best_of_k_mean_missed_coverage": round(float(np.mean([x["missed_stroke_coverage"] for x in orcs])), 4),
        }

    sheet_p = assets_dir / "cf_04_new_blind_4way_historical.jpg"
    sheet = make_contact_sheet(
        panels,
        cols=5,
        title="FRESH BLIND 4-Way Comparison on 5 Untouched Historical Regions (Frozen Pre-Uncovering)",
        subtitle="Strict identical masks & GT. Top-1 (T1) reported separately from Best-of-K Oracle (Orc). Includes Oracle-Stub Ablation.",
        tile_w=320,
        tile_h=285,
    )
    _save_jpeg(sheet, sheet_p)

    report = {
        "frozen_manifest_sha256_verified": True,
        "frozen_utc": manifest["frozen_utc"],
        "aggregate_summary_5_fresh_regions": agg,
        "per_region_results": results_by_region,
    }
    (out_dir / "new_blind_4way_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        (copy_sheets_to / sheet_p.name).write_bytes(sheet_p.read_bytes())

    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["freeze", "uncover"], required=True)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--img2bez-bin", default=DEFAULT_IMG2BEZ)
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()

    if args.phase == "freeze":
        m = run_freeze_phase(args.repo_root, args.img2bez_bin)
        print("FROZEN NEW BLIND PREDICTIONS (withheld_masks_uncovered=False):")
        for rid, rv in m["regions"].items():
            print(f"  {rid}: " + " | ".join(f"{k}(st={v['stub_count']},H={v['entropy']:.2f})" for k, v in rv["methods"].items()))
    else:
        rep = run_uncover_phase(args.repo_root, copy_sheets_to=args.copy_sheets_to)
        print("=== AGGREGATE 4-WAY RESULTS ACROSS 5 FRESH BLIND REGIONS ===")
        for mname, av in rep["aggregate_summary_5_fresh_regions"].items():
            print(
                f"  {mname:22s}: Top1[stP/R={av['top1_mean_stub_precision']:.2f}/{av['top1_mean_stub_recall']:.2f} "
                f"F1={av['top1_mean_continuation_f1']:.3f} xC={av['top1_total_crossing_confusions']} "
                f"miss={av['top1_mean_missed_coverage']:.2f} ch={av['top1_mean_chamfer_px']:.2f} wMAE={av['top1_mean_width_mae_px']:.2f}] "
                f"| Oracle[F1={av['oracle_best_of_k_mean_continuation_f1']:.3f} miss={av['oracle_best_of_k_mean_missed_coverage']:.2f}]"
            )
        print("\n=== PER-REGION BREAKDOWN ===")
        for rid, rv in rep["per_region_results"].items():
            print(f"  {rid} (GT stubs={rv['gt_stub_count']}, cont={rv['gt_continuation_count']}, crossings={rv['gt_crossing_count']}):")
            for mname, mv in rv["methods"].items():
                t1, orc = mv["top1"], mv["oracle_best_of_k"]
                fs = mv.get("failure_stage", "-")
                print(
                    f"    {mname:22s}: T1(st={t1['matched_stub_count']}/{t1['gt_stub_count']} P={t1['stub_precision']:.2f}/R={t1['stub_recall']:.2f} "
                    f"cont={t1['correct_continuation_count']}/{t1['gt_continuation_count']} F1={t1['continuation_f1']:.2f} xC={t1['crossing_confusion_count']} "
                    f"miss={t1['missed_stroke_coverage']:.2f} ch={t1['masked_spine_chamfer_px']:.1f}) "
                    f"| Orc(R{orc['hypothesis_index']} F1={orc['continuation_f1']:.2f}) | stage={fs}"
                )
