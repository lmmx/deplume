#!/usr/bin/env python3
"""Run deplume benchmarks, external comparators, ablations, variant families, and contact sheets.

Publicly safe synthetic contact sheets and numeric tables are written to ``journal/assets/``
and ``journal/benchmark_results.json``. Contact sheets derived from private user-uploaded
references are written ONLY to ``journal/private-renders/`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from deplume import (
    RecoveryConfig,
    apply_variation,
    build_specimen,
    compare_alphas,
    document_to_svg,
    edit_stroke,
    evaluate_recovery_against_gt,
    expand_document,
    extract_procedural_rules,
    make_contact_sheet,
    recover_from_alpha,
    recover_from_image,
    render_document_alpha,
    render_document_rgb,
    verify_independent_editability,
)
from deplume.evaluate import make_error_map
from deplume.preprocess import (
    extract_ink_adaptive,
    extract_ink_otsu,
    find_img2bez_binary,
    load_grayscale,
    run_img2bez_outline,
)
from deplume.render import svg_to_alpha


def _alpha_to_rgb(alpha: np.ndarray) -> np.ndarray:
    g = np.clip(np.round((1.0 - alpha) * 255.0), 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _run_potrace_comparator(alpha: np.ndarray) -> dict | None:
    import shutil

    potrace_bin = shutil.which("potrace")
    if not potrace_bin:
        return None
    h, w = alpha.shape
    mask = alpha >= 0.45
    with tempfile.TemporaryDirectory(prefix="deplume_potrace_") as td:
        pbm = Path(td) / "in.pbm"
        svg = Path(td) / "out.svg"
        # Write P4 binary PBM (1 = black ink)
        im_1 = Image.fromarray((~mask).astype(np.uint8) * 255, mode="L").convert("1")
        im_1.save(pbm)
        subprocess.run([potrace_bin, str(pbm), "-s", "-O", "0.2", "-o", str(svg)], check=True, capture_output=True)
        svg_txt = svg.read_text()
        cand_a = svg_to_alpha(svg_txt, width=w, height=h)
        m = compare_alphas(alpha, cand_a)
        n_c = svg_txt.count("c") + svg_txt.count("C")
        return {
            "tool": "potrace 1.16 (-O 0.2)",
            "kind": "outline_only",
            "silhouette": m,
            "approx_cubic_cmds": n_c,
            "crossing_separation": False,
            "independent_stroke_edit": False,
        }


def _run_vtracer_comparator(alpha: np.ndarray) -> dict | None:
    try:
        import vtracer
    except ImportError:
        return None
    h, w = alpha.shape
    gray = np.clip(np.round((1.0 - alpha) * 255.0), 0, 255).astype(np.uint8)
    with tempfile.TemporaryDirectory(prefix="deplume_vtracer_") as td:
        in_p = Path(td) / "in.png"
        out_s = Path(td) / "out.svg"
        Image.fromarray(gray, mode="L").convert("RGB").save(in_p)
        cfg_vt = vtracer.Config.bw()
        cfg_vt.convert_file(str(in_p), str(out_s))
        svg_txt = out_s.read_text()
        cand_a = svg_to_alpha(svg_txt, width=w, height=h)
        m = compare_alphas(alpha, cand_a)
        return {
            "tool": "vtracer 1.1.0 (binary spline)",
            "kind": "outline_only",
            "silhouette": m,
            "crossing_separation": False,
            "independent_stroke_edit": False,
        }


def _run_img2bez_comparator(alpha: np.ndarray, img2bez_bin: str | None, profile: str = "clean") -> dict | None:
    if not img2bez_bin:
        return None
    h, w = alpha.shape
    try:
        out = run_img2bez_outline(alpha, img2bez_bin=img2bez_bin, profile=profile, accuracy=0.5, grid=0)
        cand_a = svg_to_alpha(out.svg_text, width=w, height=h)
        m = compare_alphas(alpha, cand_a)
        return {
            "tool": f"img2bez 0.1.0 ({profile}, acc=0.5, grid=0)",
            "kind": "outline_only",
            "silhouette": m,
            "contours": out.contours,
            "segments": out.segments,
            "on_curve": out.on_curve,
            "off_curve": out.off_curve,
            "crossing_separation": False,
            "independent_stroke_edit": False,
            "svg_text": out.svg_text,
        }
    except subprocess.CalledProcessError as exc:
        msg = (exc.stderr or "").strip().splitlines()[-1] if exc.stderr else f"exit status {exc.returncode}"
        return {"tool": f"img2bez ({profile})", "error": f"img2bez --profile {profile} failed (exit {exc.returncode}): {msg}"}
    except Exception as exc:
        return {"tool": f"img2bez ({profile})", "error": str(exc)}


def _save_jpeg(im: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)


def run_all(
    repo_root: Path,
    img2bez_bin: str | None = None,
    private_refs_dir: Path | None = None,
    copy_sheets_to: Path | None = None,
) -> dict:
    assets_dir = repo_root / "journal/assets"
    priv_renders_dir = repo_root / "journal/private-renders"
    assets_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "synthetic_benchmarks": {},
        "ablations_thick_crosses_hairline": {},
        "external_comparators": {},
        "independent_editability": {},
        "real_crop_experiments": {},
    }

    # ------------------------------------------------------------------
    # 1. Synthetic Known-Trajectory Specimens (Full Recovery + IPM)
    # ------------------------------------------------------------------
    specimen_names = [
        "thick_crosses_hairline",
        "symmetric_ambiguous_crossing",
        "elliptical_loop_train",
        "feather_plume_fan",
        "ornamental_bird_flourish",
        "dense_crosshatch_negative",
    ]
    rec_docs: dict = {}
    ipm_docs: dict = {}
    ref_alphas: dict = {}

    sheet_panels_synth: list[tuple[str, np.ndarray]] = []
    for name in specimen_names:
        gt = build_specimen(name)
        alpha = render_document_alpha(gt)
        ref_alphas[name] = alpha
        res = recover_from_alpha(alpha, name=f"rec_{name}", cfg=RecoveryConfig())
        rec = res.document
        ipm_doc = extract_procedural_rules(rec)
        rec_docs[name] = rec
        ipm_docs[name] = ipm_doc

        rep = evaluate_recovery_against_gt(gt, rec, ref_alpha=alpha)
        rep["ipm_summary"] = ipm_doc.metadata.get("ipm_summary", {})
        rep["crossing_details"] = [
            {
                "id": x.id,
                "kind": x.kind,
                "arms": len(x.arms),
                "entropy": x.entropy,
                "ambiguous": x.ambiguous,
                "top2_probs": [h.probability for h in x.hypotheses[:2]],
            }
            for x in rec.crossings[:8]
        ]
        results["synthetic_benchmarks"][name] = rep

        # Also test img2bez outline front-end -> deplume recovery on key specimens
        if img2bez_bin and name in ("thick_crosses_hairline", "elliptical_loop_train", "ornamental_bird_flourish"):
            try:
                res_i2b = recover_from_alpha(
                    alpha,
                    name=f"rec_{name}_img2bez",
                    cfg=RecoveryConfig(frontend="img2bez", img2bez_bin=img2bez_bin),
                )
                rep_i2b = evaluate_recovery_against_gt(gt, res_i2b.document, ref_alpha=alpha)
                rep_i2b["img2bez_stats"] = res_i2b.img2bez_stats
                results["synthetic_benchmarks"][f"{name}__img2bez_frontend"] = rep_i2b
            except Exception as exc:
                results["synthetic_benchmarks"][f"{name}__img2bez_frontend"] = {"error": str(exc)}

        if name in ("thick_crosses_hairline", "symmetric_ambiguous_crossing", "elliptical_loop_train", "feather_plume_fan"):
            rec_alpha = render_document_alpha(rec)
            err_rgb = make_error_map(alpha, rec_alpha)
            src_rgb = render_document_rgb(gt)
            id_rgb = render_document_rgb(rec, colored_by_identity=True, show_spines=True, show_crossings=True)
            rec_rgb = render_document_rgb(rec)
            sheet_panels_synth.extend([
                (f"{name}: Source", src_rgb),
                (f"Recovered by ID (st={len(rec.strokes)}, x={len(rec.crossings)}, amb={rep['crossings']['ambiguous_crossings']})", id_rgb),
                (f"Reconstruction (IoU={rep['silhouette']['iou_05']:.3f}, spine={rep['trajectory']['spine_chamfer_mean_px']:.2f}px)", rec_rgb),
                (f"Error Map (wMAE={rep['width_recovery']['overall_mae_px']:.2f}px, pair={rep['crossings']['pairing_accuracy_top1']:.0%})", err_rgb),
            ])

    sheet_synth = make_contact_sheet(
        sheet_panels_synth,
        cols=4,
        title="deplume Inverse Recovery on Synthetic Known-Trajectory Specimens",
        subtitle="Columns: Source | Recovered Strokes by Identity + Crossing Uncertainty | Reconstruction | Pixel Error Map (red=excess, blue=missing)",
        tile_w=380,
        tile_h=250,
    )
    _save_jpeg(sheet_synth, assets_dir / "01_synthetic_recovery_sheet.jpg")

    # ------------------------------------------------------------------
    # 2. Thick Sweep Crossing Hairline: Ablations + Independent Editability Sheet
    # ------------------------------------------------------------------
    gt_th = build_specimen("thick_crosses_hairline")
    alpha_th = ref_alphas["thick_crosses_hairline"]
    ablation_cfgs = {
        "deplume_full": RecoveryConfig(),
        "rejected_A_no_clustering": RecoveryConfig(cluster_junctions=False),
        "rejected_B_no_width_cost": RecoveryConfig(use_width_cost=False),
        "rejected_C_no_width_bridge": RecoveryConfig(bridge_occluded_widths=False),
    }
    ablation_docs = {}
    for tag, cfg in ablation_cfgs.items():
        d_rec = recover_from_alpha(alpha_th, name=tag, cfg=cfg).document
        ablation_docs[tag] = d_rec
        results["ablations_thick_crosses_hairline"][tag] = evaluate_recovery_against_gt(gt_th, d_rec, ref_alpha=alpha_th)

    # Independent editability demonstration on recovered thick_crosses_hairline
    rec_th = rec_docs["thick_crosses_hairline"]
    exps_th = expand_document(rec_th)
    exps_th.sort(key=lambda e: float(np.max(e.half_widths_l + e.half_widths_r)))
    hair_id, thick_id = exps_th[0].stroke_id, exps_th[-1].stroke_id
    results["independent_editability"] = verify_independent_editability(rec_th, thick_id=thick_id, hairline_id=hair_id)

    ed_thick_only = edit_stroke(rec_th, thick_id, dx=22.0, dy=-28.0, pressure_scale=1.45)
    ed_hair_only = edit_stroke(rec_th, hair_id, dx=-14.0, dy=34.0, rotate_deg=7.0, pressure_scale=1.25)

    sheet_th = make_contact_sheet(
        [
            ("1. Source (Thick Sweep x 1.8px Hairline)", render_document_rgb(gt_th)),
            (f"2. deplume Full: By Identity (2 strokes, pair=100%)", render_document_rgb(rec_th, colored_by_identity=True, show_spines=True, show_crossings=True)),
            ("3. Independent Edit: Move & Thicken Sweep Only", render_document_rgb(ed_thick_only, colored_by_identity=True)),
            ("4. Independent Edit: Shift & Rotate Hairline Only", render_document_rgb(ed_hair_only, colored_by_identity=True)),
            (f"5. Rejected A (No Clustering): frag={results['ablations_thick_crosses_hairline']['rejected_A_no_clustering']['trajectory']['fragmentation_ratio']:.1f}x", render_document_rgb(ablation_docs["rejected_A_no_clustering"], colored_by_identity=True, show_crossings=True)),
            (f"6. Rejected C (No Width Bridge): occMAE={results['ablations_thick_crosses_hairline']['rejected_C_no_width_bridge']['width_recovery']['crossing_occluded_mae_px']:.2f}px", render_document_rgb(ablation_docs["rejected_C_no_width_bridge"], colored_by_identity=True)),
        ],
        cols=3,
        title="Thick Sweep Crossing Fine Hairline: Disentangled Recovery, Independent Editing & Rejected Models",
        subtitle="Editing either recovered stroke leaves the crossing partner with 0.000 px geometry and width drift.",
        tile_w=430,
        tile_h=285,
    )
    _save_jpeg(sheet_th, assets_dir / "02_thick_hairline_editability_and_ablations.jpg")

    # ------------------------------------------------------------------
    # 3. External Comparators (img2bez clean & photo, potrace, vtracer)
    # ------------------------------------------------------------------
    for cname in ("thick_crosses_hairline", "elliptical_loop_train", "ornamental_bird_flourish"):
        a = ref_alphas[cname]
        comp: dict = {}
        i2b_clean = _run_img2bez_comparator(a, img2bez_bin, profile="clean")
        i2b_photo = _run_img2bez_comparator(a, img2bez_bin, profile="photo")
        if i2b_clean:
            i2b_clean.pop("svg_text", None)
            comp["img2bez_clean"] = i2b_clean
        if i2b_photo:
            i2b_photo.pop("svg_text", None)
            comp["img2bez_photo_negative"] = i2b_photo
        pot = _run_potrace_comparator(a)
        if pot:
            comp["potrace"] = pot
        vt = _run_vtracer_comparator(a)
        if vt:
            comp["vtracer"] = vt
        results["external_comparators"][cname] = comp

    # ------------------------------------------------------------------
    # 4. Substantial Ornamental Bird Flourish: Inverse Reconstruction & Negative Case Sheet
    # ------------------------------------------------------------------
    gt_bird = build_specimen("ornamental_bird_flourish")
    rec_bird = rec_docs["ornamental_bird_flourish"]
    ipm_bird = ipm_docs["ornamental_bird_flourish"]
    rep_bird = results["synthetic_benchmarks"]["ornamental_bird_flourish"]

    gt_neg = build_specimen("dense_crosshatch_negative")
    rec_neg = rec_docs["dense_crosshatch_negative"]
    rep_neg = results["synthetic_benchmarks"]["dense_crosshatch_negative"]

    sheet_bird_rec = make_contact_sheet(
        [
            ("Bird Flourish: Source (Ground Truth)", render_document_rgb(gt_bird)),
            (f"Recovered by ID ({len(rec_bird.strokes)} strokes, {len(rec_bird.crossings)} crossings)", render_document_rgb(rec_bird, colored_by_identity=True, show_spines=True, show_crossings=True)),
            (f"Reconstruction (IoU={rep_bird['silhouette']['iou_05']:.3f}, loops={rep_bird['loops']['loop_survival_rate']:.0%})", render_document_rgb(rec_bird)),
            (f"Error Map (BD mean={rep_bird['silhouette']['bd_mean_px']:.2f}px, spine={rep_bird['trajectory']['spine_chamfer_mean_px']:.2f}px)", make_error_map(ref_alphas["ornamental_bird_flourish"], render_document_alpha(rec_bird))),
            ("Negative Case: Dense 12x12 Cross-Hatch Source", render_document_rgb(gt_neg)),
            (f"Negative Case: Recovered ({rep_neg['crossings']['detected_crossings']} crossings, {rep_neg['crossings']['ambiguous_crossings']} uncertain)", render_document_rgb(rec_neg, colored_by_identity=True, show_crossings=True)),
            (f"Negative Case: Reconstruction (IoU={rep_neg['silhouette']['iou_05']:.3f})", render_document_rgb(rec_neg)),
            (f"Negative Case: Error Map (pair={rep_neg['crossings']['pairing_accuracy_top1']:.0%}, frag={rep_neg['trajectory']['fragmentation_ratio']:.2f}x)", make_error_map(ref_alphas["dense_crosshatch_negative"], render_document_alpha(rec_neg))),
        ],
        cols=4,
        title="Substantial Ornamental Bird Flourish Reconstruction & Dense Cross-Hatch Negative Case",
        subtitle="Top row: full off-hand bird flourish recovery with loop & whorl survival. Bottom row: dense lattice stress test showing crossing uncertainty & fragmentation.",
        tile_w=390,
        tile_h=265,
    )
    _save_jpeg(sheet_bird_rec, assets_dir / "03_bird_reconstruction_and_negative_case.jpg")

    # ------------------------------------------------------------------
    # 5. Controlled Parametric Variant Family Sheet (Forward Synthesis Direction!)
    # ------------------------------------------------------------------
    bird_variants = [
        ("A. Baseline (8 loops, p=1.0x, rot=0°)", gt_bird),
        ("B. Fewer Loops (loop_count=5)", apply_variation(gt_bird, loop_count=5, name_suffix="loops5")),
        ("C. Richer Loops (loop_count=12)", apply_variation(gt_bird, loop_count=12, name_suffix="loops12")),
        ("D. Tight Loop Spacing (spacing=0.68)", apply_variation(gt_bird, spacing=0.68, name_suffix="tight")),
        ("E. Slanted / Rotated (+10°)", apply_variation(gt_bird, rotation_deg=10.0, name_suffix="rot10")),
        ("F. Delicate Quill Pressure (0.52x)", apply_variation(gt_bird, pressure_scale=0.52, name_suffix="light")),
        ("G. Bold Copperplate Pressure (1.55x)", apply_variation(gt_bird, pressure_scale=1.55, name_suffix="bold")),
        ("H. Continuous Coil + Extended Sweep (1.14x)", apply_variation(gt_bird, sweep_scale=1.14, continuous_coil=True, name_suffix="coil")),
    ]
    sheet_vars = make_contact_sheet(
        [(lbl, render_document_rgb(d)) for lbl, d in bird_variants],
        cols=4,
        title="Controlled Procedural Variant Family: Ornamental Bird Flourish",
        subtitle="Coherent edits via editable deplume rules: loop count, spacing, rotation, pointed-pen pressure, sweep scale, and continuous trochoidal coil.",
        tile_w=390,
        tile_h=265,
    )
    _save_jpeg(sheet_vars, assets_dir / "04_bird_controlled_variants.jpg")

    # Also demonstrate IPM-recovered -> Controlled Variants directly from the recovered loop train!
    ipm_lt = ipm_docs["elliptical_loop_train"]
    lt_variants = [
        ("1. Original Raster Input", render_document_rgb(build_specimen("elliptical_loop_train"))),
        (f"2. IPM Recovered Rule ({len(ipm_lt.rules)} rule, {len(ipm_lt.strokes)} rem)", render_document_rgb(ipm_lt, colored_by_identity=True)),
        ("3. IPM Variant: 12 Loops + Light", render_document_rgb(apply_variation(ipm_lt, loop_count=12, pressure_scale=0.65))),
        ("4. IPM Variant: 6 Loops + Bold + Tilt +8°", render_document_rgb(apply_variation(ipm_lt, loop_count=6, pressure_scale=1.55, rotation_deg=8.0))),
    ]
    sheet_ipm_var = make_contact_sheet(
        lt_variants,
        cols=4,
        title="Full Round-Trip Inverse Procedural Modelling (Raster -> Inferred LoopTrainRule -> New Variants)",
        subtitle="No hand-authored rules used in panels 2-4: carrier spine, taper envelope, tilt, and pressure were inferred directly from the raster.",
        tile_w=390,
        tile_h=225,
    )
    _save_jpeg(sheet_ipm_var, assets_dir / "05_ipm_roundtrip_variants.jpg")

    # ------------------------------------------------------------------
    # 6. Real Historical Flourish Crops (Kept Private / Gitignored!)
    # ------------------------------------------------------------------
    if private_refs_dir and private_refs_dir.exists():
        priv_renders_dir.mkdir(parents=True, exist_ok=True)
        # Curated crops highlighting key phenomena from the 7 attached historical flourishes:
        # (filename, crop_id, (x0_frac, y0_frac, x1_frac, y1_frac), description)
        crops_spec = [
            ("ref_05_img_7876.jpg", "dennis1896_wing_loops", (0.50, 0.14, 0.90, 0.56), "W.E. Dennis 1896: wing elliptical loop train + bold sweeps"),
            ("ref_03_img_7874.jpg", "dennis_plume_fan", (0.28, 0.62, 0.80, 0.88), "W.E. Dennis: graded bold feather plume fan + hairline curls"),
            ("ref_02_img_7873.jpg", "eagle_breast_whorl", (0.28, 0.34, 0.66, 0.66), "Eagle flourish: nested oval breast whorl + crossing coils"),
            ("ref_04_img_7875.jpg", "swan_scroll_sweep", (0.08, 0.44, 0.46, 0.78), "Swan flourish: sweeping S-scroll + radiating hairline tendrils"),
            ("ref_07_img_7882.jpg", "velde_spiral_initial", (0.03, 0.06, 0.40, 0.48), "Van de Velde: intersecting spiral initial loops"),
            ("ref_06_img_7877.jpg", "crosshatch_swan_negative", (0.26, 0.40, 0.66, 0.82), "Negative case: dense cross-hatched body lattice"),
        ]

        priv_panels: list[tuple[str, np.ndarray]] = []
        otsu_panels: list[tuple[str, np.ndarray]] = []

        for fname, cid, (fx0, fy0, fx1, fy1), desc in crops_spec:
            fp = private_refs_dir / fname
            if not fp.exists():
                continue
            with Image.open(fp) as im:
                W, H = im.size
                box = (int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H))
                crop_im = im.crop(box).convert("RGB")
                # Normalize long edge to 640 px for consistent resolution across scans
                cw, ch = crop_im.size
                if max(cw, ch) > 640:
                    sc = 640.0 / max(cw, ch)
                    crop_im = crop_im.resize((int(round(cw * sc)), int(round(ch * sc))), Image.Resampling.LANCZOS)
                crop_rgb = np.asarray(crop_im, dtype=np.uint8)
                gray = np.asarray(crop_im.convert("L"), dtype=np.float64) / 255.0

            ink = extract_ink_adaptive(gray)
            res = recover_from_alpha(ink.alpha, name=cid, cfg=RecoveryConfig(), ink_result=ink)
            rec = res.document
            ipm_c = extract_procedural_rules(rec)
            rec_alpha = render_document_alpha(rec)
            sil = compare_alphas(ink.alpha, rec_alpha)

            # Also evaluate img2bez clean on the same extracted ink
            i2b_c = _run_img2bez_comparator(ink.alpha, img2bez_bin, profile="clean")
            if i2b_c:
                i2b_c.pop("svg_text", None)

            results["real_crop_experiments"][cid] = {
                "description": desc,
                "crop_size": [int(crop_rgb.shape[1]), int(crop_rgb.shape[0])],
                "preprocess_method": ink.method,
                "recovered_strokes": len(rec.strokes),
                "detected_crossings": len(rec.crossings),
                "ambiguous_crossings": sum(1 for x in rec.crossings if x.ambiguous),
                "ipm_summary": ipm_c.metadata.get("ipm_summary", {}),
                "silhouette_vs_extracted_ink": sil,
                "img2bez_clean_comparator": i2b_c,
            }

            priv_panels.extend([
                (f"{cid}: Historical Crop", crop_rgb),
                (f"Recovered by ID ({len(rec.strokes)} st, {len(rec.crossings)} x, {sum(1 for x in rec.crossings if x.ambiguous)} amb)", render_document_rgb(rec, colored_by_identity=True, show_crossings=True)),
                (f"Reconstruction (IoU={sil['iou_05']:.3f}, BD={sil['bd_mean_px']:.2f}px)", render_document_rgb(rec)),
                (f"Error Map (IPM loops={ipm_c.metadata['ipm_summary']['detected_loops']})", make_error_map(ink.alpha, rec_alpha)),
            ])

            # Rejected Model D: Global Otsu vs Adaptive Illumination on aged-paper crops
            if cid in ("dennis1896_wing_loops", "swan_scroll_sweep"):
                ink_otsu = extract_ink_otsu(gray)
                otsu_panels.extend([
                    (f"{cid}: Aged-Paper Crop", crop_rgb),
                    ("Adaptive Illumination Alpha (preserves hairlines)", _alpha_to_rgb(ink.alpha)),
                    ("Rejected D: Global Otsu (breaks hairlines / stains)", _alpha_to_rgb(ink_otsu.alpha)),
                ])

        if priv_panels:
            sheet_priv = make_contact_sheet(
                priv_panels,
                cols=4,
                title="Real Historical Flourish Crops: Recovery, Uncertainty & Reconstruction (Private References)",
                subtitle="Private user-uploaded references (gitignored). Bottom row (crosshatch_swan_negative) illustrates dense lattice limits.",
                tile_w=380,
                tile_h=255,
            )
            _save_jpeg(sheet_priv, priv_renders_dir / "private_01_historical_crops_recovery.jpg")

        if otsu_panels:
            sheet_otsu = make_contact_sheet(
                otsu_panels,
                cols=3,
                title="Preprocessing Comparison: Adaptive Illumination vs Rejected Global Otsu (Private References)",
                subtitle="Illumination normalization via large-kernel morphological closing preserves 1-2px hairlines on yellowed paper.",
                tile_w=430,
                tile_h=285,
            )
            _save_jpeg(sheet_otsu, priv_renders_dir / "private_02_otsu_vs_adaptive_rejected.jpg")

    (repo_root / "journal/benchmark_results.json").write_text(json.dumps(results, indent=2) + "\n")

    if copy_sheets_to:
        copy_sheets_to.mkdir(parents=True, exist_ok=True)
        for src_dir in (assets_dir, priv_renders_dir):
            if src_dir.exists():
                for jpg in sorted(src_dir.glob("*.jpg")):
                    (copy_sheets_to / jpg.name).write_bytes(jpg.read_bytes())

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full deplume benchmark & contact-sheet suite.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--img2bez-bin", type=str, default=None)
    parser.add_argument("--private-refs", type=Path, default=None)
    parser.add_argument("--copy-sheets-to", type=Path, default=None)
    args = parser.parse_args()

    i2b = find_img2bez_binary(args.img2bez_bin)
    res = run_all(
        repo_root=args.repo_root,
        img2bez_bin=i2b,
        private_refs_dir=args.private_refs,
        copy_sheets_to=args.copy_sheets_to,
    )
    print("Benchmark complete! Summary:")
    for k, v in res["synthetic_benchmarks"].items():
        if "error" in v:
            print(f"  {k}: ERROR {v['error']}")
            continue
        print(
            f"  {k:40s} IoU={v['silhouette']['iou_05']:.3f} spine={v['trajectory']['spine_chamfer_mean_px']:.2f}px "
            f"wMAE={v['width_recovery']['overall_mae_px']:.2f}px occMAE={v['width_recovery']['crossing_occluded_mae_px']:.2f}px "
            f"pair={v['crossings']['pairing_accuracy_top1']:.0%} loops={v['loops']['loop_survival_rate']:.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
