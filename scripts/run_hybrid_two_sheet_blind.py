#!/usr/bin/env python3
"""Part 2 (STRICTLY BLIND TWO-PHASE, TWO-SHEET GENERALIZATION):
6 brand-new untouched historical regions across TWO public-domain 1605 pen drawings:
  - Jan van de Velde, Vive la plume (Rijksmuseum 200614227, 3 strictly disjoint regions)
  - Jan van de Velde, Alle goede gifte (Rijksmuseum 200614254, 3 completely unseen regions)

Full 2x2 factorial evaluation separating extraction from ranking:
  Extractors: {skeleton_native, contour_first_native, hybrid_native} (+ oracle_stubs during uncover)
  Rankers   : {v1, joint}

Two strictly enforced phases:
  --phase freeze  : Extracts ONLY masked surviving ink, runs all 6 non-oracle (extractor x ranker)
                    combinations blindly, saves & SHA-256 hashes all 36 frozen predictions BEFORE
                    uncovering any withheld mask.
  --phase uncover : Verifies frozen SHA-256 digests, uncovers withheld ink, adds oracle_stubs x {v1, joint},
                    scores Rank-1 strictly separate from Best-of-K Oracle (both pooled and per-sheet),
                    and renders contact sheets hy_03 (hybrid trajectories + regime switches + ambiguity)
                    and hy_04 (2x2 blind ablation across both historical sheets).
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deplume import (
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
    recover_hybrid_from_alpha,
    render_document_rgb,
    render_hybrid_trajectories_rgb,
    summarize_top1_vs_oracle,
)
from scripts.run_contour_first_new_blind import _diagnose_failure_stage, _extract_native_2x_crop_alpha
from scripts.run_contour_first_synthetic_and_diag import _gt_dict_to_oracle_stubs, _scale_doc_coords
from scripts.run_vlp_blind_experiment import WORKING_WIDTH, load_drawing_working_alpha


def _save_jpeg(im: Image.Image, path: Path, quality: int = 91) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _draw_poly(rgb: np.ndarray, poly: list[tuple[float, float]], col=(217, 119, 6)) -> np.ndarray:
    im = Image.fromarray(rgb.copy(), mode="RGB")
    dr = ImageDraw.Draw(im)
    pts = [(float(x), float(y)) for x, y in poly]
    for i in range(len(pts)):
        dr.line([pts[i], pts[(i + 1) % len(pts)]], fill=col, width=2)
    return np.asarray(im, dtype=np.uint8)


def get_two_sheet_blind_regions() -> list[dict]:
    """Six brand-new untouched blind regions across TWO 1605 drawings (strictly disjoint from all prior masks)."""
    return [
        # --- Sheet 1: Vive la plume (200614227) — 3 strictly disjoint regions ---
        {
            "id": "vlp_h1_right_E_weak_hairlines",
            "sheet": "vive_la_plume_200614227",
            "raw_rel": "data/raw/rijksmuseum_200614227_drawing_max.jpg",
            "region": MissingRegionSpec(
                id="vlp_h1_right_E_weak_hairlines",
                polygon=[(1370.0, 415.0), (1480.0, 415.0), (1480.0, 520.0), (1370.0, 520.0)],
                kind="hole",
                description="VLP far-right E-spiral weak hairlines & tight crossings (disjoint from blind_new_3/5 & fresh_5).",
            ),
            "crop_box": (1295, 340, 1555, 595),
        },
        {
            "id": "vlp_h2_mid_V_hairline_cusp",
            "sheet": "vive_la_plume_200614227",
            "raw_rel": "data/raw/rijksmuseum_200614227_drawing_max.jpg",
            "region": MissingRegionSpec(
                id="vlp_h2_mid_V_hairline_cusp",
                polygon=[(565.0, 360.0), (675.0, 360.0), (675.0, 465.0), (565.0, 465.0)],
                kind="hole",
                description="VLP mid-left delicate hairline loops, sharp serif reversal & oblique crossings.",
            ),
            "crop_box": (490, 285, 750, 540),
        },
        {
            "id": "vlp_h3_center_PL_dense_cross",
            "sheet": "vive_la_plume_200614227",
            "raw_rel": "data/raw/rijksmuseum_200614227_drawing_max.jpg",
            "region": MissingRegionSpec(
                id="vlp_h3_center_PL_dense_cross",
                polygon=[(970.0, 395.0), (1080.0, 395.0), (1080.0, 500.0), (970.0, 500.0)],
                kind="hole",
                description="VLP center-right dense variable-width crossings & loops (strictly disjoint band).",
            ),
            "crop_box": (895, 320, 1155, 575),
        },
        # --- Sheet 2: Alle goede gifte (200614254, CC0) — 3 completely unseen cross-specimen regions ---
        {
            "id": "agg_h4_top_bold_wave_weave",
            "sheet": "alle_goede_gifte_200614254",
            "raw_rel": "data/raw/rijksmuseum_200614254_alle_goede_gifte_max.jpg",
            "region": MissingRegionSpec(
                id="agg_h4_top_bold_wave_weave",
                polygon=[(805.0, 105.0), (915.0, 105.0), (915.0, 210.0), (805.0, 210.0)],
                kind="hole",
                description="Alle goede gifte top border: bold diagonal wave crossing delicate sub-pixel oval hairlines.",
            ),
            "crop_box": (730, 30, 990, 285),
        },
        {
            "id": "agg_h5_bottom_figure8_sweep",
            "sheet": "alle_goede_gifte_200614254",
            "raw_rel": "data/raw/rijksmuseum_200614254_alle_goede_gifte_max.jpg",
            "region": MissingRegionSpec(
                id="agg_h5_bottom_figure8_sweep",
                polygon=[(835.0, 765.0), (945.0, 765.0), (945.0, 870.0), (835.0, 870.0)],
                kind="hole",
                description="Alle goede gifte bottom border: broad-to-hairline figure-eight nested macro-oval weave.",
            ),
            "crop_box": (760, 690, 1020, 945),
        },
        {
            "id": "agg_h6_bottom_right_dense_loops",
            "sheet": "alle_goede_gifte_200614254",
            "raw_rel": "data/raw/rijksmuseum_200614254_alle_goede_gifte_max.jpg",
            "region": MissingRegionSpec(
                id="agg_h6_bottom_right_dense_loops",
                polygon=[(1255.0, 760.0), (1365.0, 760.0), (1365.0, 865.0), (1255.0, 865.0)],
                kind="hole",
                description="Alle goede gifte bottom-right: dense interlocking oval coils, weak hairlines & cusped reversals.",
            ),
            "crop_box": (1180, 685, 1440, 940),
        },
    ]


def _ensure_second_specimen_archival_jpeg(repo_root: Path) -> None:
    raw_p = repo_root / "data/raw/rijksmuseum_200614254_alle_goede_gifte_max.jpg"
    std_p = repo_root / "journal/assets/agg_200614254_alle_goede_gifte_std.jpg"
    if raw_p.exists() and not std_p.exists():
        im = Image.open(raw_p).convert("RGB")
        w0, h0 = im.size
        im_std = im.resize((1600, int(round(h0 * 1600 / w0))), Image.Resampling.LANCZOS)
        _save_jpeg(im_std, std_p, quality=88)


def run_freeze_phase(repo_root: Path) -> dict:
    """Phase 1 (STRICTLY BLIND): Freeze all 36 predictions across 6 regions x 3 extractors x 2 rankers."""
    _ensure_second_specimen_archival_jpeg(repo_root)
    out_dir = repo_root / "data/hybrid"
    preds_dir = out_dir / "frozen_two_sheet_blind_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # Cache loaded raw images & working dimensions per sheet
    sheet_cache: dict[str, tuple[Image.Image, int, int]] = {}
    manifest: dict = {
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "withheld_masks_uncovered": False,
        "regions": {},
        "frozen_files_sha256": {},
    }

    for entry in get_two_sheet_blind_regions():
        rid = entry["id"]
        sheet = entry["sheet"]
        reg: MissingRegionSpec = entry["region"]
        crop_box = entry["crop_box"]
        x0, y0, x1, y1 = crop_box
        cw, ch = float(x1 - x0), float(y1 - y0)

        if sheet not in sheet_cache:
            raw_p = repo_root / entry["raw_rel"]
            raw_im = Image.open(raw_p).convert("RGB")
            _, _, W, H = load_drawing_working_alpha(raw_p, width=WORKING_WIDTH)
            sheet_cache[sheet] = (raw_im, W, H)
        raw_im, W, H = sheet_cache[sheet]

        local_reg = reg.model_copy(update={"polygon": [(float(px - x0), float(py - y0)) for px, py in reg.polygon]})
        local_reg_2x = local_reg.model_copy(update={"polygon": [(px * 2.0, py * 2.0) for px, py in local_reg.polygon]})

        # STRICT BLINDNESS: immediately mask withheld interior pixels BEFORE any recovery runs!
        _, nat_alpha_raw = _extract_native_2x_crop_alpha(raw_im, crop_box, W, H)
        masked_nat_alpha, _ = mask_alpha_with_regions(nat_alpha_raw, [local_reg_2x])

        # Extract surviving trajectories ONCE per extractor (identical preprocessing!)
        doc_sn = _scale_doc_coords(
            recover_from_alpha(masked_nat_alpha, name=f"{rid}_sn", cfg=RecoveryConfig(supersample=1)).document,
            0.5, cw, ch,
        )
        doc_cf = _scale_doc_coords(
            recover_contour_first_from_alpha(masked_nat_alpha, name=f"{rid}_cf", missing_regions=[local_reg_2x]).document,
            0.5, cw, ch,
        )
        res_hy = recover_hybrid_from_alpha(masked_nat_alpha, name=f"{rid}_hy", missing_regions=[local_reg_2x])
        doc_hy = _scale_doc_coords(res_hy.document, 0.5, cw, ch)

        reg_methods: dict = {}
        for ext_name, base_doc, spl in [
            ("skeleton_native", doc_sn, True),
            ("contour_first", doc_cf, False),
            ("hybrid", doc_hy, False),
        ]:
            for rnk in ("v1", "joint"):
                mkey = f"{ext_name}__{rnk}"
                comp = complete_missing_regions(
                    base_doc,
                    [local_reg],
                    split_boundary_kinks=spl,
                    use_separated_motif_prior=True,
                    ranker=rnk,
                )
                p_out = preds_dir / f"{rid}__{mkey}.deplume.json"
                comp.save(p_out)
                sha = _sha256_file(p_out)
                rel = str(p_out.relative_to(repo_root))
                manifest["frozen_files_sha256"][rel] = sha
                cs = comp.metadata.get("completion_summary", {})
                reg_methods[mkey] = {
                    "path": rel,
                    "sha256": sha,
                    "stub_count": len(comp.boundary_stubs),
                    "hypothesis_count": len(comp.completion_hypotheses),
                    "entropy": cs.get("hypothesis_entropy", 0.0),
                    "ambiguous_stubs": len(cs.get("ambiguous_stubs", [])),
                }

        manifest["regions"][rid] = {
            "sheet": sheet,
            "description": reg.description,
            "crop_box": list(crop_box),
            "polygon_working": [list(p) for p in reg.polygon],
            "hybrid_regime_stats": res_hy.regime_stats,
            "methods": reg_methods,
        }

    (out_dir / "frozen_two_sheet_blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_uncover_phase(repo_root: Path, copy_sheets_to: Path | None = None) -> dict:
    """Phase 2 (POST-FREEZE UNCOVERING): Verify SHA-256 hashes, uncover GT, run oracle ablation & 2x2 scoring."""
    out_dir = repo_root / "data/hybrid"
    assets_dir = repo_root / "journal/assets"
    manifest_p = out_dir / "frozen_two_sheet_blind_manifest.json"
    manifest = json.loads(manifest_p.read_text())

    for rel_p, expected_sha in manifest["frozen_files_sha256"].items():
        actual = _sha256_file(repo_root / rel_p)
        if actual != expected_sha:
            raise RuntimeError(f"Frozen prediction SHA-256 mismatch for {rel_p}: {actual} != {expected_sha}")

    sheet_work_cache: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}
    results_by_region: dict = {}
    all_method_keys = [
        "skeleton_native__v1",
        "skeleton_native__joint",
        "contour_first__v1",
        "contour_first__joint",
        "hybrid__v1",
        "hybrid__joint",
        "oracle_stubs__v1",
        "oracle_stubs__joint",
    ]

    hy_traj_panels: list[tuple[str, np.ndarray]] = []
    ablation_panels: list[tuple[str, np.ndarray]] = []

    for entry in get_two_sheet_blind_regions():
        rid = entry["id"]
        sheet = entry["sheet"]
        reg: MissingRegionSpec = entry["region"]
        crop_box = entry["crop_box"]
        x0, y0, x1, y1 = crop_box

        if sheet not in sheet_work_cache:
            raw_p = repo_root / entry["raw_rel"]
            w_rgb, w_alpha, W, H = load_drawing_working_alpha(raw_p, width=WORKING_WIDTH)
            sheet_work_cache[sheet] = (w_rgb, w_alpha, W, H)
        w_rgb, w_alpha, W, H = sheet_work_cache[sheet]

        sub_gt_rgb = w_rgb[y0:y1, x0:x1]
        sub_gt_alpha = w_alpha[y0:y1, x0:x1]
        local_reg = reg.model_copy(update={"polygon": [(float(px - x0), float(py - y0)) for px, py in reg.polygon]})
        gt_topo = extract_region_gt_topology_from_alpha(sub_gt_alpha, local_reg)
        ora_stubs = _gt_dict_to_oracle_stubs(gt_topo, local_reg.id)

        loaded_docs: dict[str, DeplumeDocument] = {}
        method_scores: dict[str, dict] = {}
        for mkey, meta in manifest["regions"][rid]["methods"].items():
            doc_m = DeplumeDocument.load(repo_root / meta["path"])
            loaded_docs[mkey] = doc_m
            hyps = [
                evaluate_blind_completion_against_original(sub_gt_alpha, None, doc_m, local_reg, hi)
                for hi in range(len(doc_m.completion_hypotheses))
            ]
            method_scores[mkey] = summarize_top1_vs_oracle(hyps)

        # Oracle-stub ablation (same surviving native-skeleton exterior strokes, exact GT boundary stubs)
        base_for_ora = copy.deepcopy(loaded_docs["skeleton_native__v1"])
        base_for_ora.completion_hypotheses = []
        base_for_ora.boundary_stubs = []
        base_for_ora.selected_completion = None
        for rnk in ("v1", "joint"):
            comp_ora = complete_missing_regions(
                base_for_ora,
                [local_reg],
                split_boundary_kinks=False,
                oracle_stubs=ora_stubs,
                use_separated_motif_prior=True,
                ranker=rnk,
            )
            loaded_docs[f"oracle_stubs__{rnk}"] = comp_ora
            hyps_o = [
                evaluate_blind_completion_against_original(sub_gt_alpha, None, comp_ora, local_reg, hi)
                for hi in range(len(comp_ora.completion_hypotheses))
            ]
            method_scores[f"oracle_stubs__{rnk}"] = summarize_top1_vs_oracle(hyps_o)

        ora_j_t1 = method_scores["oracle_stubs__joint"]["top1"]
        for mkey in all_method_keys:
            if not mkey.startswith("oracle_"):
                method_scores[mkey]["failure_stage"] = _diagnose_failure_stage(method_scores[mkey]["top1"], ora_j_t1)

        results_by_region[rid] = {
            "sheet": sheet,
            "description": reg.description,
            "gt_stub_count": len(gt_topo["gt_stubs"]),
            "gt_continuation_count": len(gt_topo["gt_continuations"]),
            "gt_crossing_count": len(gt_topo["gt_crossings"]),
            "hybrid_regime_stats": manifest["regions"][rid]["hybrid_regime_stats"],
            "methods": method_scores,
        }

        def _t1_rgb(d: DeplumeDocument, col: str) -> np.ndarray:
            dt = copy.deepcopy(d)
            dt.selected_completion = 0
            return render_document_rgb(dt, show_missing_regions=True, completion_color=col)

        # Contact sheet hy_03: Continuous hybrid trajectories (identity-colored, faithful width, regime switches & ambiguity)
        doc_hy_j = copy.deepcopy(loaded_docs["hybrid__joint"])
        doc_hy_j.selected_completion = 0
        rs = manifest["regions"][rid]["hybrid_regime_stats"]
        short_id = rid.replace("vlp_", "VLP ").replace("agg_", "AGG ").replace("_", " ")
        hy_traj_panels.extend([
            (f"{short_id[:28]}: Source", _draw_poly(sub_gt_rgb, local_reg.polygon)),
            (
                f"Hybrid Cont. Trajectories (sw={rs['regime_switch_count']} R={rs['subpixel_ridge_fraction']:.0%})",
                render_hybrid_trajectories_rgb(doc_hy_j, completion_color="#0f766e"),
            ),
        ])

        # Contact sheet hy_04: 6-column 2x2 factorial comparison
        t_sv = method_scores["skeleton_native__v1"]["top1"]
        t_sj = method_scores["skeleton_native__joint"]["top1"]
        t_cj = method_scores["contour_first__joint"]["top1"]
        t_hj = method_scores["hybrid__joint"]["top1"]
        o_hj = method_scores["hybrid__joint"]["oracle_best_of_k"]
        t_oj = method_scores["oracle_stubs__joint"]["top1"]
        tag = rid.split("_")[0].upper() + " " + rid.split("_")[1].upper()
        ablation_panels.extend([
            (f"{tag}: GT ({len(gt_topo['gt_continuations'])}c/{len(gt_topo['gt_crossings'])}X)", _draw_poly(sub_gt_rgb, local_reg.polygon)),
            (f"NatSkel+v1: F1={t_sv['continuation_f1']:.2f} R={t_sv['stub_recall']:.2f}", _t1_rgb(loaded_docs["skeleton_native__v1"], "#c2410c")),
            (f"NatSkel+J: F1={t_sj['continuation_f1']:.2f} m={t_sj['missed_stroke_coverage']:.0%}", _t1_rgb(loaded_docs["skeleton_native__joint"], "#d97706")),
            (f"CF+J: F1={t_cj['continuation_f1']:.2f} R={t_cj['stub_recall']:.2f}", _t1_rgb(loaded_docs["contour_first__joint"], "#0284c7")),
            (f"Hyb+J: F1={t_hj['continuation_f1']:.2f} (O={o_hj['continuation_f1']:.2f}) R={t_hj['stub_recall']:.2f}", _t1_rgb(loaded_docs["hybrid__joint"], "#059669")),
            (f"Ora+J: F1={t_oj['continuation_f1']:.2f} m={t_oj['missed_stroke_coverage']:.0%}", _t1_rgb(loaded_docs["oracle_stubs__joint"], "#7c3aed")),
        ])

    def _agg(region_ids: list[str]) -> dict:
        out: dict = {}
        for mkey in all_method_keys:
            t1s = [results_by_region[r]["methods"][mkey]["top1"] for r in region_ids]
            orcs = [results_by_region[r]["methods"][mkey]["oracle_best_of_k"] for r in region_ids]
            out[mkey] = {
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
        return out

    all_rids = list(results_by_region.keys())
    vlp_rids = [r for r in all_rids if r.startswith("vlp_")]
    agg_rids = [r for r in all_rids if r.startswith("agg_")]

    p_s3 = assets_dir / "hy_03_hybrid_trajectories_two_sheets_regimes.jpg"
    s3 = make_contact_sheet(
        hy_traj_panels,
        cols=4,
        title="Hybrid Recovered Continuous Trajectories on Two 1605 Drawings (Vive la plume & Alle goede gifte)",
        subtitle="Faithful variable widths colored by stroke identity; white=opposed boundary, amber diamond=regime switch, magenta dash=subpixel ridge, dashed amber=ambiguous crossing.",
        tile_w=385,
        tile_h=285,
    )
    _save_jpeg(s3, p_s3)

    p_s4 = assets_dir / "hy_04_two_sheet_blind_2x2_ablation.jpg"
    s4 = make_contact_sheet(
        ablation_panels,
        cols=6,
        title="FRESH BLIND 2x2 Ablation on 6 Untouched Regions Across Two 1605 Drawings (Frozen Pre-Uncovering)",
        subtitle="Top 3 rows: Vive la plume (200614227). Bottom 3 rows: Alle goede gifte (200614254). Rank-1 F1 separated from Best-of-K Oracle (O).",
        tile_w=275,
        tile_h=255,
    )
    _save_jpeg(s4, p_s4)

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for p in (p_s3, p_s4):
            (copy_sheets_to / p.name).write_bytes(p.read_bytes())

    report = {
        "frozen_manifest_sha256_verified": True,
        "frozen_utc": manifest["frozen_utc"],
        "aggregate_all_6_regions": _agg(all_rids),
        "aggregate_vive_la_plume_3_regions": _agg(vlp_rids),
        "aggregate_alle_goede_gifte_3_regions": _agg(agg_rids),
        "per_region_results": results_by_region,
    }
    (out_dir / "two_sheet_blind_2x2_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["freeze", "uncover"], required=True)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--copy-sheets-to", type=Path, default=None)
    args = ap.parse_args()

    if args.phase == "freeze":
        m = run_freeze_phase(args.repo_root)
        print("FROZEN TWO-SHEET BLIND PREDICTIONS (withheld_masks_uncovered=False, 36 files):")
        for rid, rv in m["regions"].items():
            rs = rv["hybrid_regime_stats"]
            print(
                f"  {rid:32s} | hyb_sw={rs['regime_switch_count']:2d} R={rs['subpixel_ridge_fraction']:.0%} | "
                + " ".join(f"{k.split('__')[0][:3]}:{rv['methods'][k]['stub_count']}" for k in ("skeleton_native__joint", "contour_first__joint", "hybrid__joint"))
            )
    else:
        rep = run_uncover_phase(args.repo_root, copy_sheets_to=args.copy_sheets_to)
        for title, block in [
            ("ALL 6 FRESH BLIND REGIONS (TWO 1605 SHEETS)", rep["aggregate_all_6_regions"]),
            ("VIVE LA PLUME (3 FRESH REGIONS)", rep["aggregate_vive_la_plume_3_regions"]),
            ("ALLE GOEDE GIFTE 200614254 (3 UNSEEN REGIONS)", rep["aggregate_alle_goede_gifte_3_regions"]),
        ]:
            print(f"\n=== {title} ===")
            for mkey, v in block.items():
                print(
                    f"  {mkey:24s}: Top1[stP/R={v['top1_mean_stub_precision']:.2f}/{v['top1_mean_stub_recall']:.2f} "
                    f"F1={v['top1_mean_continuation_f1']:.3f} xC={v['top1_total_crossing_confusions']} "
                    f"miss={v['top1_mean_missed_coverage']:.2f} ch={v['top1_mean_chamfer_px']:.2f} "
                    f"wMAE={v['top1_mean_width_mae_px']:.2f}] | "
                    f"Oracle[F1={v['oracle_best_of_k_mean_continuation_f1']:.3f} miss={v['oracle_best_of_k_mean_missed_coverage']:.2f}]"
                )
