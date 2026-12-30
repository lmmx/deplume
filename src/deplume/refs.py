"""Standardized ingestion and format benchmarking for private flourish reference images.

User-uploaded historical penmanship specimens are stored locally in a gitignored
directory (e.g. ``journal/private-references/``) unless publication rights are
explicitly verified. This module converts heterogeneous inputs (JPEG, PNG,
mislabelled WebP/RGBA, etc.) into a uniform compact archival format and records
a privacy-safe metadata catalog (dimensions, tonal contrast, SHA-256, format
size/PSNR trade-offs).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


@dataclass
class FormatBenchmark:
    jpeg_q88_bytes: int
    jpeg_q88_psnr_db: float
    jpeg_q92_bytes: int
    jpeg_q92_psnr_db: float
    webp_q88_bytes: int
    webp_q88_psnr_db: float
    png_opt_bytes: int


@dataclass
class ReferenceRecord:
    ref_id: str
    source_name: str
    source_format: str
    source_bytes: int
    output_filename: str
    output_format: str
    output_bytes: int
    width: int
    height: int
    sha256_output: str
    ink_fraction_est: float
    bg_luma_median: float
    ink_contrast_p05_p95: float
    rights_status: str
    format_benchmark: FormatBenchmark


def _psnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 99.9
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _flatten_to_rgb(im: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return im.convert("RGB")


def _benchmark_formats(rgb: Image.Image) -> FormatBenchmark:
    ref_arr = np.asarray(rgb, dtype=np.uint8)

    def encode_and_score(fmt: str, **kwargs) -> tuple[int, float]:
        buf = io.BytesIO()
        rgb.save(buf, format=fmt, **kwargs)
        data = buf.getvalue()
        dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
        return len(data), round(_psnr_db(ref_arr, dec), 2)

    j88_b, j88_p = encode_and_score("JPEG", quality=88, subsampling=0, optimize=True, progressive=True)
    j92_b, j92_p = encode_and_score("JPEG", quality=92, subsampling=0, optimize=True, progressive=True)
    w88_b, w88_p = encode_and_score("WEBP", quality=88, method=6)
    buf_png = io.BytesIO()
    rgb.save(buf_png, format="PNG", optimize=True)
    png_b = len(buf_png.getvalue())

    return FormatBenchmark(
        jpeg_q88_bytes=j88_b,
        jpeg_q88_psnr_db=j88_p,
        jpeg_q92_bytes=j92_b,
        jpeg_q92_psnr_db=j92_p,
        webp_q88_bytes=w88_b,
        webp_q88_psnr_db=w88_p,
        png_opt_bytes=png_b,
    )


def ingest_reference_directory(
    source_dir: Path,
    dest_dir: Path,
    *,
    max_long_edge: int = 2048,
    jpeg_quality: int = 90,
    rights_status: str = "private_unverified",
) -> list[ReferenceRecord]:
    """Standardize all images in ``source_dir`` to compact 4:4:4 progressive JPEG in ``dest_dir``.

    Uses chroma subsampling ``0`` (4:4:4) at quality 90 so fine 1-2 px hairline strokes
    do not suffer chroma ringing or mosquito artifacts while keeping file sizes compact.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)

    records: list[ReferenceRecord] = []
    for idx, src in enumerate(files, start=1):
        with Image.open(src) as raw:
            src_fmt = raw.format or src.suffix.lstrip(".").upper()
            rgb = _flatten_to_rgb(raw)

        w, h = rgb.size
        long_edge = max(w, h)
        if long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
            w, h = rgb.size

        bench = _benchmark_formats(rgb)
        ref_id = f"ref_{idx:02d}_{src.stem.lower()}"
        out_name = f"{ref_id}.jpg"
        out_path = dest_dir / out_name
        rgb.save(
            out_path,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
            progressive=True,
        )

        out_bytes = out_path.read_bytes()
        sha = hashlib.sha256(out_bytes).hexdigest()

        gray = np.asarray(rgb.convert("L"), dtype=np.float64)
        p05, p50, p95 = np.percentile(gray, [5, 50, 95])
        # Rough ink estimate: pixels darker than median - 0.35*(p95 - p05)
        thresh = p50 - max(25.0, 0.35 * (p95 - p05))
        ink_frac = float(np.mean(gray < thresh))

        records.append(
            ReferenceRecord(
                ref_id=ref_id,
                source_name=src.name,
                source_format=src_fmt,
                source_bytes=src.stat().st_size,
                output_filename=out_name,
                output_format=f"JPEG(Q={jpeg_quality},4:4:4,progressive)",
                output_bytes=len(out_bytes),
                width=w,
                height=h,
                sha256_output=sha,
                ink_fraction_est=round(ink_frac, 4),
                bg_luma_median=round(float(p50), 1),
                ink_contrast_p05_p95=round(float(p95 - p05), 1),
                rights_status=rights_status,
                format_benchmark=bench,
            )
        )

    manifest = {
        "note": "Private reference catalog. Reference rasters are gitignored until publication rights are verified.",
        "standard": f"RGB progressive JPEG, quality={jpeg_quality}, subsampling=4:4:4, max_long_edge={max_long_edge}",
        "count": len(records),
        "records": [asdict(r) for r in records],
    }
    (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return records
