"""Materialize isolated intact motif documents from corpus recoveries and render a visual QC sheet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from deplume import DeplumeDocument, render_document_rgb
from deplume.analysis import isolate_strokes_by_ids

ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = ROOT / "corpus" / "sources"
MOTIFS_PATH = ROOT / "corpus" / "annotations" / "motifs.json"
ISO_SPEC_PATH = ROOT / "corpus" / "annotations" / "isolated_motifs.json"
REC_DIR = ROOT / "corpus" / "recoveries"
ISO_DIR = ROOT / "corpus" / "isolated"


def _make_row(rgb_crop: np.ndarray, full_doc: DeplumeDocument, iso_doc: DeplumeDocument, title: str, target_h: int = 210) -> Image.Image:
    h, w = rgb_crop.shape[:2]
    scale = target_h / max(h, 1)
    tw = max(130, int(round(w * scale)))
    th = target_h

    orig_im = Image.fromarray(rgb_crop).resize((tw, th), Image.Resampling.LANCZOS)
    full_im = Image.fromarray(render_document_rgb(full_doc, width=tw, height=th, background="#faf8f4"))
    iso_ink = Image.fromarray(render_document_rgb(iso_doc, width=tw, height=th, background="#faf8f4"))
    iso_id = Image.fromarray(
        render_document_rgb(iso_doc, width=tw, height=th, colored_by_identity=True, show_spines=True, background="#ffffff")
    )

    pad = 8
    header = 24
    canvas = Image.new("RGB", (4 * tw + 5 * pad, th + header + 2 * pad), (242, 240, 235))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 5), title, fill=(22, 22, 28))
    labels = ["Original Crop", "Full Recovery", "Isolated Motif Ink", "Isolated Identity + Spines"]
    for idx, (pim, lab) in enumerate(zip([orig_im, full_im, iso_ink, iso_id], labels)):
        x = pad + idx * (tw + pad)
        y = header + pad
        canvas.paste(pim, (x, y))
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(175, 170, 162), width=1)
        draw.rectangle([x, y, x + min(tw, 168), y + 16], fill=(255, 255, 255))
        draw.text((x + 4, y + 2), lab, fill=(35, 35, 42))
    return canvas


def main() -> None:
    ISO_DIR.mkdir(parents=True, exist_ok=True)
    src_manifest = json.loads((SOURCES_DIR / "manifest.json").read_text())
    src_map = {r["specimen_id"]: SOURCES_DIR / r["filename"] for r in src_manifest["specimens"]}
    motifs_map = {m["motif_id"]: m for m in json.loads(MOTIFS_PATH.read_text())["motifs"]}
    iso_specs = json.loads(ISO_SPEC_PATH.read_text())["isolated_motifs"]

    rows_a: list[Image.Image] = []
    rows_b: list[Image.Image] = []

    for idx, spec in enumerate(iso_specs):
        mid = spec["motif_id"]
        src_rec_id = spec["source_recovery"]
        m_cfg = motifs_map[src_rec_id]
        x0, y0, x1, y1 = m_cfg["bbox_xyxy"]
        with Image.open(src_map[spec["specimen_id"]]) as im:
            rgb_crop = np.asarray(im.convert("RGB").crop((x0, y0, x1, y1)), dtype=np.uint8)

        full_doc = DeplumeDocument.load(REC_DIR / f"{src_rec_id}.deplume.json")
        iso_doc = isolate_strokes_by_ids(
            full_doc,
            spec["stroke_ids"],
            name=f"{mid}_isolated",
            description=spec["notes"],
        )
        iso_doc.metadata["motif_id"] = mid
        iso_doc.metadata["motif_kind"] = spec["motif_kind"]
        iso_doc.metadata["split"] = spec["split"]
        iso_doc.metadata["specimen_id"] = spec["specimen_id"]
        iso_doc.save(ISO_DIR / f"{mid}.deplume.json")

        title = (
            f"{mid} [{spec['motif_kind']} | {spec['split']}]  "
            f"isolated={len(iso_doc.strokes)}/{len(full_doc.strokes)} strokes  "
            f"X={len(iso_doc.crossings)}"
        )
        row = _make_row(rgb_crop, full_doc, iso_doc, title)
        if idx < 8:
            rows_a.append(row)
        else:
            rows_b.append(row)
        print(f"Isolated {mid:26s} [{spec['motif_kind']:12s}|{spec['split']:8s}] -> {len(iso_doc.strokes):2d}/{len(full_doc.strokes):3d} strokes")

    for rows, fname in [(rows_a, "isolated_motifs_qc_a.jpg"), (rows_b, "isolated_motifs_qc_b.jpg")]:
        max_w = max(r.width for r in rows)
        tot_h = sum(r.height for r in rows) + 8 * (len(rows) + 1)
        sheet = Image.new("RGB", (max_w + 16, tot_h), (225, 223, 218))
        y = 8
        for r in rows:
            sheet.paste(r, (8, y))
            y += r.height + 8
        sheet.save(ISO_DIR / fname, format="JPEG", quality=88, subsampling=0)
    print("Saved isolated motif QC sheets to", ISO_DIR)


if __name__ == "__main__":
    main()
