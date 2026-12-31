"""Ink extraction preprocessing and optional img2bez outline front-end integration.

Handles both clean synthetic renders and aged/yellowed historical paper scans
with uneven illumination, paper grain, and reverse-page bleed-through while
preserving 1-2 px calligraphic hairlines.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, grey_closing
from skimage.filters import threshold_otsu


@dataclass
class InkExtractionResult:
    alpha: np.ndarray  # float64 in [0, 1], 1 = ink, 0 = paper
    mask: np.ndarray  # bool foreground ink mask
    bg_estimate: np.ndarray
    width: int
    height: int
    method: str


def load_grayscale(image_path: Path | str) -> np.ndarray:
    """Load image as float64 luminance in [0, 1] (0 = black ink, 1 = white paper)."""
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            gray = bg.convert("L")
        else:
            gray = im.convert("L")
        return np.asarray(gray, dtype=np.float64) / 255.0


def extract_ink_adaptive(
    gray: np.ndarray,
    *,
    bg_window: int = 35,
    noise_sigma_mult: float = 3.2,
    min_floor: float = 0.065,
    ink_saturation: float = 0.55,
    binary_thresh: float = 0.28,
) -> InkExtractionResult:
    """Illumination-normalized soft ink extraction designed to preserve fine hairlines.

    Estimates smooth local paper luminance via large-kernel morphological closing
    (larger than the widest calligraphic swell) so dark ink never depresses the
    background estimate, then normalizes relative optical darkness.
    """
    h, w = gray.shape
    # Check if image is already clean near-white synthetic background
    p50, p95 = float(np.percentile(gray, 50)), float(np.percentile(gray, 95))
    bg_std_hi = float(np.std(gray[gray >= p50])) if np.any(gray >= p50) else 0.0

    if p50 > 0.94 and bg_std_hi < 0.025:
        # Clean synthetic / digital raster: direct inversion preserves exact sub-pixel AA!
        bg = np.full_like(gray, max(p95, 0.98))
        alpha = np.clip((bg - gray) / max(float(bg[0, 0]), 1e-6), 0.0, 1.0)
        mask = alpha >= 0.35
        return InkExtractionResult(alpha=alpha, mask=mask, bg_estimate=bg, width=w, height=h, method="clean_direct")

    # Historical / aged paper scan: rolling morphological closing estimates paper background
    k = max(15, min(bg_window, min(h, w) // 4))
    if k % 2 == 0:
        k += 1
    bg_raw = grey_closing(gray, size=(k, k))
    bg = gaussian_filter(bg_raw, sigma=max(2.0, k * 0.16))
    bg = np.maximum(bg, 0.15)

    darkness = np.clip((bg - gray) / bg, 0.0, 1.0)
    # Robust noise floor from non-ink pixels (bottom 70% of darkness)
    quiet = darkness[darkness < np.percentile(darkness, 75)]
    if len(quiet) > 10:
        med_q = float(np.median(quiet))
        mad = float(np.median(np.abs(quiet - med_q))) * 1.4826
    else:
        med_q, mad = 0.0, 0.01

    lo = max(min_floor, med_q + noise_sigma_mult * mad)
    hi = max(lo + 0.18, min(ink_saturation, float(np.percentile(darkness, 99.5)) * 0.85))
    alpha = np.clip((darkness - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    mask = alpha >= binary_thresh
    return InkExtractionResult(alpha=alpha, mask=mask, bg_estimate=bg, width=w, height=h, method="adaptive_illumination")


def extract_ink_otsu(gray: np.ndarray) -> InkExtractionResult:
    """Naive global Otsu thresholding (retained as a rejected baseline for historical scans)."""
    h, w = gray.shape
    t = float(threshold_otsu(gray))
    mask = gray < t
    alpha = np.where(mask, np.clip((t - gray) / max(t, 1e-4), 0.5, 1.0), 0.0)
    bg = np.full_like(gray, float(np.percentile(gray, 90)))
    return InkExtractionResult(alpha=alpha, mask=mask, bg_estimate=bg, width=w, height=h, method="global_otsu_rejected")


@dataclass
class Img2BezOutline:
    svg_text: str
    svg_d: str
    contours: int
    segments: int
    on_curve: int
    off_curve: int
    smooth_points: int
    profile: str
    accuracy: float
    dx: float
    font_scale: float


def _json_outline_to_svg_d(
    glyph_json: dict,
    dx: float,
    font_scale: float,
    y_offset: float,
    height: int,
) -> str:
    def tx(x: float, y: float) -> tuple[float, float]:
        return ((x - dx) / font_scale, height - (y - y_offset) / font_scale)

    parts: list[str] = []
    for contour in glyph_json["outline"]["contours"]:
        pts = contour["points"]
        if not pts:
            continue
        on_idx = next((i for i, p in enumerate(pts) if p.get("type") in ("line", "curve", "move")), None)
        if on_idx is None:
            continue
        ordered = pts[on_idx:] + pts[:on_idx]
        x0, y0 = tx(ordered[0]["x"], ordered[0]["y"])
        parts.append(f"M{x0:.3f} {y0:.3f}")
        i = 1
        n = len(ordered)
        while i <= n:
            p = ordered[i % n]
            ptype = p.get("type")
            if ptype == "line":
                x, y = tx(p["x"], p["y"])
                parts.append(f"L{x:.3f} {y:.3f}")
                i += 1
            elif ptype is None:
                c1 = p
                c2 = ordered[(i + 1) % n]
                ep = ordered[(i + 2) % n]
                x1, y1 = tx(c1["x"], c1["y"])
                x2, y2 = tx(c2["x"], c2["y"])
                xe, ye = tx(ep["x"], ep["y"])
                parts.append(f"C{x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f} {xe:.3f} {ye:.3f}")
                i += 3
            elif ptype == "curve":
                x, y = tx(p["x"], p["y"])
                parts.append(f"L{x:.3f} {y:.3f}")
                i += 1
            else:
                i += 1
        parts.append("Z")
    return " ".join(parts)


def find_img2bez_binary(explicit: str | Path | None = None) -> str | None:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return str(p)
        found = shutil.which(str(explicit))
        if found:
            return found
    found = shutil.which("img2bez")
    if found:
        return found
    return None


def run_img2bez_outline(
    alpha: np.ndarray,
    *,
    img2bez_bin: str | Path,
    profile: str = "clean",
    accuracy: float = 0.5,
    grid: int = 0,
    mode: str | None = None,
) -> Img2BezOutline:
    """Run img2bez on a continuous ink alpha array and return pixel-aligned vector outline."""
    h, w = alpha.shape
    gray_u8 = np.clip(np.round((1.0 - alpha) * 255.0), 0, 255).astype(np.uint8)

    with tempfile.TemporaryDirectory(prefix="deplume_img2bez_") as td:
        td_p = Path(td)
        in_png = td_p / "input.png"
        out_json = td_p / "out.json"
        Image.fromarray(gray_u8, mode="L").save(in_png)

        cmd = [
            str(img2bez_bin),
            "-i", str(in_png),
            "-o", str(out_json),
            "--format", "json",
            "-n", "flourish",
            "-u", "E000",
            "--target-height", str(h),
            "--y-offset", "0",
            "--profile", profile,
            "--accuracy", str(accuracy),
            "--grid", str(grid),
        ]
        if mode:
            cmd.extend(["--mode", mode])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m_dx = re.search(r"Render\s+dx=([+-]?[0-9.]+)\s+dy=([+-]?[0-9.]+)", proc.stderr)
        dx = float(m_dx.group(1)) if m_dx else 0.0
        font_scale = 1.0

        glyph_data = json.loads(out_json.read_text())
        d_str = _json_outline_to_svg_d(glyph_data, dx=dx, font_scale=font_scale, y_offset=0.0, height=h)
        contours = glyph_data["outline"]["contours"]
        n_contours = len(contours)
        n_on = sum(1 for c in contours for p in c["points"] if p.get("type") is not None)
        n_off = sum(1 for c in contours for p in c["points"] if p.get("type") is None)
        n_smooth = sum(1 for c in contours for p in c["points"] if p.get("smooth"))
        # Segments = number of on-curve points per closed contour
        n_segs = n_on

        svg_text = (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            f'  <path d="{d_str}" fill="#000000" fill-rule="nonzero"/>\n'
            f'</svg>\n'
        )
        return Img2BezOutline(
            svg_text=svg_text,
            svg_d=d_str,
            contours=n_contours,
            segments=n_segs,
            on_curve=n_on,
            off_curve=n_off,
            smooth_points=n_smooth,
            profile=profile,
            accuracy=accuracy,
            dx=dx,
            font_scale=font_scale,
        )


def _json_outline_to_cubic_contours(
    glyph_json: dict,
    dx: float,
    font_scale: float,
    y_offset: float,
    height: int,
) -> list[list[tuple[complex, complex, complex, complex, bool]]]:
    """Parse img2bez JSON contours directly into exact cubic Bezier segment tuples (p0, c1, c2, p3, is_line)."""

    def tx(x: float, y: float) -> complex:
        return complex((x - dx) / font_scale, height - (y - y_offset) / font_scale)

    contours_out: list[list[tuple[complex, complex, complex, complex, bool]]] = []
    for contour in glyph_json["outline"]["contours"]:
        pts = contour["points"]
        if not pts:
            continue
        on_idx = next((i for i, p in enumerate(pts) if p.get("type") in ("line", "curve", "move")), None)
        if on_idx is None:
            continue
        ordered = pts[on_idx:] + pts[:on_idx]
        cur = tx(ordered[0]["x"], ordered[0]["y"])
        segs: list[tuple[complex, complex, complex, complex, bool]] = []
        i = 1
        n = len(ordered)
        while i <= n:
            p = ordered[i % n]
            ptype = p.get("type")
            if ptype == "line":
                nxt = tx(p["x"], p["y"])
                segs.append((cur, cur + (nxt - cur) / 3.0, nxt - (nxt - cur) / 3.0, nxt, True))
                cur = nxt
                i += 1
            elif ptype is None:
                c1 = tx(p["x"], p["y"])
                c2_p = ordered[(i + 1) % n]
                ep_p = ordered[(i + 2) % n]
                c2 = tx(c2_p["x"], c2_p["y"])
                nxt = tx(ep_p["x"], ep_p["y"])
                segs.append((cur, c1, c2, nxt, False))
                cur = nxt
                i += 3
            elif ptype == "curve":
                nxt = tx(p["x"], p["y"])
                segs.append((cur, cur + (nxt - cur) / 3.0, nxt - (nxt - cur) / 3.0, nxt, True))
                cur = nxt
                i += 1
            else:
                i += 1
        if segs:
            contours_out.append(segs)
    return contours_out


def extract_img2bez_contours(
    alpha: np.ndarray,
    *,
    img2bez_bin: str | Path,
    profile: str = "clean",
    accuracy: float = 0.5,
    grid: int = 0,
    mode: str | None = None,
) -> tuple[list[list[tuple[complex, complex, complex, complex, bool]]], Img2BezOutline]:
    """Run img2bez and return exact vector cubic Bezier contours directly (no rasterization back to skeleton)."""
    h, w = alpha.shape
    gray_u8 = np.clip(np.round((1.0 - alpha) * 255.0), 0, 255).astype(np.uint8)

    with tempfile.TemporaryDirectory(prefix="deplume_img2bez_cf_") as td:
        td_p = Path(td)
        in_png = td_p / "input.png"
        out_json = td_p / "out.json"
        Image.fromarray(gray_u8, mode="L").save(in_png)

        cmd = [
            str(img2bez_bin),
            "-i", str(in_png),
            "-o", str(out_json),
            "--format", "json",
            "-n", "flourish",
            "-u", "E000",
            "--target-height", str(h),
            "--y-offset", "0",
            "--profile", profile,
            "--accuracy", str(accuracy),
            "--grid", str(grid),
        ]
        if mode:
            cmd.extend(["--mode", mode])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m_dx = re.search(r"Render\s+dx=([+-]?[0-9.]+)\s+dy=([+-]?[0-9.]+)", proc.stderr)
        dx = float(m_dx.group(1)) if m_dx else 0.0
        font_scale = 1.0

        glyph_data = json.loads(out_json.read_text())
        cubic_contours = _json_outline_to_cubic_contours(glyph_data, dx=dx, font_scale=font_scale, y_offset=0.0, height=h)
        d_str = _json_outline_to_svg_d(glyph_data, dx=dx, font_scale=font_scale, y_offset=0.0, height=h)
        contours = glyph_data["outline"]["contours"]
        n_contours = len(contours)
        n_on = sum(1 for c in contours for p in c["points"] if p.get("type") is not None)
        n_off = sum(1 for c in contours for p in c["points"] if p.get("type") is None)
        n_smooth = sum(1 for c in contours for p in c["points"] if p.get("smooth"))
        svg_text = (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            f'  <path d="{d_str}" fill="#000000" fill-rule="nonzero"/>\n'
            f'</svg>\n'
        )
        outline = Img2BezOutline(
            svg_text=svg_text,
            svg_d=d_str,
            contours=n_contours,
            segments=n_on,
            on_curve=n_on,
            off_curve=n_off,
            smooth_points=n_smooth,
            profile=profile,
            accuracy=accuracy,
            dx=dx,
            font_scale=font_scale,
        )
        return cubic_contours, outline

