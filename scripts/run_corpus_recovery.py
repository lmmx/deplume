"""Recover all annotated corpus motifs with Deplume and generate visual QC inspection sheets.

Preserves asymmetric half-widths (wl, wr), stroke identity, crossing uncertainty, and
direction ambiguity annotations. Automatically applies 2x bicubic upsampling (with exact
coordinate rescaling back to native 1x crop pixels) on low-resolution scans where hairline
widths fall near 1 px, so elliptical loops and whorls stay intact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from deplume import (
    DeplumeDocument,
    HybridConfig,
    compare_alphas,
    measure_stroke_kinematics,
    recover_hybrid_from_alpha,
    render_document_alpha,
    render_document_rgb,
)
from deplume.preprocess import extract_ink_adaptive, load_grayscale

ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = ROOT / "corpus" / "sources"
ANNOT_PATH = ROOT / "corpus" / "annotations" / "motifs.json"
REC_DIR = ROOT / "corpus" / "recoveries"


def _crop_and_extract(
    img_path: Path, bbox: list[int], pp_cfg: dict, upsample: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    with Image.open(img_path) as im:
        rgb_crop = np.asarray(im.convert("RGB").crop((x0, y0, x1, y1)), dtype=np.uint8)
    gray_crop = load_grayscale(img_path)[y0:y1, x0:x1]
    ink_1x = extract_ink_adaptive(
        gray_crop,
        bg_window=int(pp_cfg.get("bg_window", 35)),
        noise_sigma_mult=float(pp_cfg.get("noise_sigma_mult", 3.2)),
        min_floor=float(pp_cfg.get("min_floor", 0.065)),
    )
    if upsample <= 1:
        return rgb_crop, ink_1x.alpha, ink_1x.alpha

    h, w = gray_crop.shape
    g_u8 = np.clip(np.round(gray_crop * 255.0), 0, 255).astype(np.uint8)
    g_up = (
        np.asarray(Image.fromarray(g_u8).resize((w * upsample, h * upsample), Image.Resampling.BICUBIC), dtype=np.float64)
        / 255.0
    )
    ink_up = extract_ink_adaptive(
        g_up,
        bg_window=int(pp_cfg.get("bg_window", 35)) * upsample + 1,
        noise_sigma_mult=float(pp_cfg.get("noise_sigma_mult", 3.2)),
        min_floor=float(pp_cfg.get("min_floor", 0.065)),
    )
    return rgb_crop, ink_1x.alpha, ink_up.alpha


def _rescale_document(doc: DeplumeDocument, scale: float) -> DeplumeDocument:
    """Uniformly rescale a recovered DeplumeDocument back to native 1x crop coordinates."""
    if abs(scale - 1.0) < 1e-6:
        return doc
    out = doc.model_copy(deep=True)
    out.canvas.width = round(out.canvas.width * scale, 2)
    out.canvas.height = round(out.canvas.height * scale, 2)
    for st in out.strokes:
        for k in st.knots:
            k.x = round(k.x * scale, 3)
            k.y = round(k.y * scale, 3)
            if k.wl is not None:
                k.wl = round(k.wl * scale, 4)
            if k.wr is not None:
                k.wr = round(k.wr * scale, 4)
        for wp in st.width_profile:
            wp.wl = round(wp.wl * scale, 4)
            wp.wr = round(wp.wr * scale, 4)
        st.start_terminal.tip_radius = round(st.start_terminal.tip_radius * scale, 4)
        st.end_terminal.tip_radius = round(st.end_terminal.tip_radius * scale, 4)
    for x in out.crossings:
        x.center = (round(x.center[0] * scale, 3), round(x.center[1] * scale, 3))
        x.radius = round(x.radius * scale, 3)
        for arm in x.arms:
            arm.entry_point = (round(arm.entry_point[0] * scale, 3), round(arm.entry_point[1] * scale, 3))
            arm.width_px = round(arm.width_px * scale, 4)
            arm.curvature = round(arm.curvature / max(scale, 1e-6), 6)
    return out


def _annotate_direction_uncertainty(doc: DeplumeDocument) -> dict:
    pens = doc.pen_map()
    n_dir_amb = 0
    n_meas = 0
    for st in doc.strokes:
        pen = pens.get(st.pen_id, pens["default"])
        kin = measure_stroke_kinematics(st, pen, n_samples=96)
        if kin is None:
            continue
        n_meas += 1
        st.metadata = dict(st.metadata)
        st.metadata["direction_ambiguous"] = kin.direction_ambiguous
        st.metadata["direction_asymmetry_score"] = kin.direction_asymmetry_score
        st.metadata["length_px"] = kin.length_px
        st.metadata["asymmetry_abs_mean"] = kin.asymmetry_abs_mean
        if kin.direction_ambiguous:
            n_dir_amb += 1
    return {
        "measured_strokes": n_meas,
        "direction_ambiguous_strokes": n_dir_amb,
        "direction_ambiguous_fraction": round(n_dir_amb / max(n_meas, 1), 4),
    }


def _make_row_panel(rgb_crop: np.ndarray, alpha: np.ndarray, doc: DeplumeDocument, title: str, target_h: int = 260) -> Image.Image:
    h, w = alpha.shape
    scale = target_h / max(h, 1)
    tw = max(120, int(round(w * scale)))
    th = target_h

    orig_im = Image.fromarray(rgb_crop).resize((tw, th), Image.Resampling.LANCZOS)
    alpha_u8 = np.clip(np.round((1.0 - alpha) * 255.0), 0, 255).astype(np.uint8)
    alpha_im = Image.fromarray(np.stack([alpha_u8] * 3, axis=-1)).resize((tw, th), Image.Resampling.LANCZOS)

    rec_ink = render_document_rgb(doc, width=tw, height=th, background="#faf8f4")
    rec_dbg = render_document_rgb(
        doc,
        width=tw,
        height=th,
        colored_by_identity=True,
        show_spines=True,
        show_crossings=True,
        background="#ffffff",
    )

    pad = 8
    header = 26
    total_w = 4 * tw + 5 * pad
    total_h = th + header + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (242, 240, 235))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(25, 25, 30))

    panels = [orig_im, alpha_im, Image.fromarray(rec_ink), Image.fromarray(rec_dbg)]
    labels = ["Original Crop", "Ink Alpha", "Recovered Ink", "Identity + Crossings"]
    for idx, (pim, lab) in enumerate(zip(panels, labels)):
        x = pad + idx * (tw + pad)
        y = header + pad
        canvas.paste(pim, (x, y))
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(180, 175, 168), width=1)
        draw.rectangle([x, y, x + min(tw, 138), y + 16], fill=(255, 255, 255))
        draw.text((x + 4, y + 2), lab, fill=(40, 40, 45))
    return canvas


def _stack_rows(rows: list[Image.Image], out_path: Path) -> None:
    if not rows:
        return
    max_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + 8 * (len(rows) + 1)
    sheet = Image.new("RGB", (max_w + 16, total_h), (225, 223, 218))
    y = 8
    for r in rows:
        sheet.paste(r, (8, y))
        y += r.height + 8
    sheet.save(out_path, format="JPEG", quality=88, subsampling=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-lowres", action="store_true", help="Re-recover only low-resolution (<1000px source) motifs at 2x.")
    args = ap.parse_args()

    REC_DIR.mkdir(parents=True, exist_ok=True)
    src_manifest = json.loads((SOURCES_DIR / "manifest.json").read_text())
    src_map = {r["specimen_id"]: (SOURCES_DIR / r["filename"], int(r["width"])) for r in src_manifest["specimens"]}
    motifs_cfg = json.loads(ANNOT_PATH.read_text())["motifs"]

    summary_rows: list[dict] = []
    train_panels: list[Image.Image] = []
    heldout_panels: list[Image.Image] = []

    for m in motifs_cfg:
        mid = m["motif_id"]
        spec_id = m["specimen_id"]
        mkind = m["motif_kind"]
        split = m["split"]
        img_path, src_w = src_map[spec_id]
        upsample = 2 if src_w < 1000 else 1
        rec_path = REC_DIR / f"{mid}.deplume.json"

        rgb_crop, alpha_1x, alpha_rec = _crop_and_extract(img_path, m["bbox_xyxy"], m.get("preprocess", {}), upsample=upsample)

        if args.only_lowres and upsample == 1 and rec_path.exists():
            doc = DeplumeDocument.load(rec_path)
            metrics = doc.metadata["raster_fidelity"]
            dir_info = doc.metadata["direction_uncertainty"]
            chosen_method = doc.metadata.get("recovery_method", "hybrid")
        else:
            h_cfg = HybridConfig(
                iso_level=0.34 if upsample > 1 else 0.36,
                ridge_min_alpha=0.14 if upsample > 1 else 0.16,
                min_stroke_length_px=8.0 * upsample,
            )
            res_h = recover_hybrid_from_alpha(alpha_rec, name=mid, cfg=h_cfg)
            doc = _rescale_document(res_h.document, 1.0 / upsample)
            alpha_pred = render_document_alpha(doc, width=alpha_1x.shape[1], height=alpha_1x.shape[0])
            metrics = compare_alphas(alpha_1x, alpha_pred)
            chosen_method = f"hybrid_{upsample}x" if upsample > 1 else "hybrid"
            dir_info = _annotate_direction_uncertainty(doc)
            amb_x = sum(1 for x in doc.crossings if x.ambiguous)
            doc.description = f"Recovered {mkind} motif '{mid}' from {spec_id} ({split})"
            doc.metadata = dict(doc.metadata)
            doc.metadata.update(
                {
                    "corpus_motif_id": mid,
                    "specimen_id": spec_id,
                    "motif_kind": mkind,
                    "split": split,
                    "bbox_xyxy": m["bbox_xyxy"],
                    "recovery_method": chosen_method,
                    "upsample_factor": upsample,
                    "raster_fidelity": metrics,
                    "direction_uncertainty": dir_info,
                    "ambiguous_crossings": amb_x,
                    "total_crossings": len(doc.crossings),
                }
            )
            doc.save(rec_path)

        amb_x = sum(1 for x in doc.crossings if x.ambiguous)
        rec_summary = {
            "motif_id": mid,
            "specimen_id": spec_id,
            "motif_kind": mkind,
            "split": split,
            "crop_wh": [int(alpha_1x.shape[1]), int(alpha_1x.shape[0])],
            "recovery_method": chosen_method,
            "stroke_count": len(doc.strokes),
            "total_crossings": len(doc.crossings),
            "ambiguous_crossings": amb_x,
            "direction_ambiguous_fraction": dir_info["direction_ambiguous_fraction"],
            "iou_05": metrics["iou_05"],
            "soft_iou": metrics["soft_iou"],
            "bd_mean_px": metrics["bd_mean_px"],
        }
        summary_rows.append(rec_summary)
        print(
            f"[{split:8s}] {mid:28s} ({mkind:15s}) method={chosen_method:10s} "
            f"strokes={len(doc.strokes):3d} X={len(doc.crossings):2d}({amb_x:2d} amb) "
            f"sIoU={metrics['soft_iou']:.3f} IoU05={metrics['iou_05']:.3f} BD={metrics['bd_mean_px']:.2f}px",
            flush=True,
        )

        title = (
            f"{mid} [{mkind} | {split}]  method={chosen_method}  "
            f"strokes={len(doc.strokes)}  X={len(doc.crossings)} ({amb_x} amb)  "
            f"dir_amb={dir_info['direction_ambiguous_fraction']:.0%}  sIoU={metrics['soft_iou']:.3f}  BD={metrics['bd_mean_px']:.2f}px"
        )
        panel = _make_row_panel(rgb_crop, alpha_1x, doc, title)
        if split == "train":
            train_panels.append(panel)
        else:
            heldout_panels.append(panel)

    (REC_DIR / "recovery_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
    _stack_rows(train_panels[:6], REC_DIR / "qc_sheet_01_train_a.jpg")
    _stack_rows(train_panels[6:], REC_DIR / "qc_sheet_02_train_b.jpg")
    _stack_rows(heldout_panels, REC_DIR / "qc_sheet_03_heldout.jpg")
    print("Updated visual QC sheets in", REC_DIR, flush=True)


if __name__ == "__main__":
    main()
