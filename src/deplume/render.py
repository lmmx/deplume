"""SVG serialization, CairoSVG rasterization, identity/uncertainty overlays, and contact sheets."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Sequence

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .procedural import materialize_strokes
from .schema import DeplumeDocument
from .stroke import ExpandedStroke, cubics_to_svg_d, expand_stroke


IDENTITY_PALETTE = [
    "#d62728",  # crimson
    "#1f77b4",  # cobalt
    "#2ca02c",  # forest
    "#ff7f0e",  # amber
    "#9467bd",  # violet
    "#17becf",  # teal
    "#e377c2",  # rose
    "#bcbd22",  # olive
    "#8c564b",  # umber
    "#006d77",  # deep cyan
    "#bc4749",  # brick
    "#3a86ff",  # azure
]


def expand_document(doc: DeplumeDocument) -> list[ExpandedStroke]:
    """Materialize all procedural rules + explicit strokes and expand them to cubic contours."""
    pens = doc.pen_map()
    strokes = materialize_strokes(doc)
    out: list[ExpandedStroke] = []
    for st in strokes:
        pen = pens.get(st.pen_id, pens["default"])
        exp = expand_stroke(st, pen)
        if exp.contours:
            out.append(exp)
    return out


def document_to_svg(
    doc: DeplumeDocument,
    *,
    colored_by_identity: bool = False,
    show_spines: bool = False,
    show_crossings: bool = False,
    show_missing_regions: bool = False,
    completion_color: str | None = None,
    background: str | None = None,
    ink_color: str | None = None,
) -> str:
    """Render a DeplumeDocument to crisp standalone SVG."""
    w = doc.canvas.width
    h = doc.canvas.height
    bg = background if background is not None else doc.canvas.background
    ink = ink_color if ink_color is not None else doc.canvas.ink_color

    expanded = expand_document(doc)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.2f} {h:.2f}">',
    ]
    if bg and bg.lower() != "none":
        lines.append(f'  <rect width="100%" height="100%" fill="{bg}"/>')

    if show_missing_regions and doc.missing_regions:
        for reg in doc.missing_regions:
            if len(reg.polygon) >= 3:
                pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in reg.polygon)
                lines.append(
                    f'  <polygon points="{pts_str}" fill="#fef3c7" fill-opacity="0.45" '
                    f'stroke="#d97706" stroke-width="1.8" stroke-dasharray="6,4"/>'
                )

    for idx, exp in enumerate(expanded):
        d = cubics_to_svg_d(exp.contours, closed=True)
        if not d:
            continue
        if completion_color and exp.group == "inferred_completion":
            fill = completion_color
            opacity = "0.92"
        elif colored_by_identity:
            fill = IDENTITY_PALETTE[idx % len(IDENTITY_PALETTE)]
            opacity = "0.80"
        else:
            fill = ink
            opacity = "1.0"
        lines.append(
            f'  <path id="{exp.stroke_id}" data-group="{exp.group}" d="{d}" '
            f'fill="{fill}" fill-opacity="{opacity}" fill-rule="evenodd"/>'
        )
        if show_spines and exp.spine_segs:
            d_sp = cubics_to_svg_d([exp.spine_segs], closed=exp.closed)
            sp_col = "#111111" if colored_by_identity else "#e11d48"
            lines.append(
                f'  <path d="{d_sp}" fill="none" stroke="{sp_col}" stroke-width="0.9" stroke-opacity="0.75"/>'
            )

    if show_missing_regions and doc.boundary_stubs:
        for sb in doc.boundary_stubs:
            sx, sy = sb.point
            ang = math.radians(sb.tangent_deg)
            ex, ey = sx + 14.0 * math.cos(ang), sy + 14.0 * math.sin(ang)
            lines.append(f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.2" fill="#dc2626"/>')
            lines.append(f'  <line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#dc2626" stroke-width="1.4"/>')

    if show_crossings and doc.crossings:
        for x in doc.crossings:
            cx, cy = x.center
            r = max(5.0, min(x.radius * 1.15, 18.0))
            if x.ambiguous:
                stroke_c = "#d97706"  # amber warning for uncertain/ambiguous crossing
                dash = ' stroke-dasharray="3,2"'
                fill_c = "rgba(245,158,11,0.18)"
            else:
                stroke_c = "#059669"  # emerald for confident crossing
                dash = ""
                fill_c = "rgba(16,185,129,0.12)"
            lines.append(
                f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.6"{dash}/>'
            )
            if x.ambiguous:
                p0 = x.hypotheses[0].probability if x.hypotheses else 0.0
                lines.append(
                    f'  <text x="{cx + r + 2:.1f}" y="{cy + 3:.1f}" font-family="monospace" '
                    f'font-size="9" fill="#b45309">?H={x.entropy:.2f} p={p0:.2f}</text>'
                )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def svg_to_rgb(svg_source: str | Path, width: int, height: int, background: str = "#ffffff") -> np.ndarray:
    """Rasterize SVG string or file path via CairoSVG into an ``(H, W, 3)`` uint8 RGB array."""
    if isinstance(svg_source, Path) or (isinstance(svg_source, str) and not svg_source.lstrip().startswith("<")):
        png_bytes = cairosvg.svg2png(
            url=str(svg_source),
            output_width=width,
            output_height=height,
            background_color=background,
        )
    else:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_source.encode("utf-8"),
            output_width=width,
            output_height=height,
            background_color=background,
        )
    return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)


def svg_to_alpha(svg_source: str | Path, width: int, height: int) -> np.ndarray:
    """Rasterize black-on-white SVG to continuous ink alpha in ``[0, 1]``."""
    rgb = svg_to_rgb(svg_source, width=width, height=height, background="#ffffff")
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.clip((255.0 - gray) / 255.0, 0.0, 1.0)


def render_document_alpha(doc: DeplumeDocument, width: int | None = None, height: int | None = None) -> np.ndarray:
    w = int(round(width or doc.canvas.width))
    h = int(round(height or doc.canvas.height))
    svg = document_to_svg(doc, background="#ffffff", ink_color="#000000")
    return svg_to_alpha(svg, width=w, height=h)


def render_document_rgb(
    doc: DeplumeDocument,
    *,
    width: int | None = None,
    height: int | None = None,
    colored_by_identity: bool = False,
    show_spines: bool = False,
    show_crossings: bool = False,
    show_missing_regions: bool = False,
    completion_color: str | None = None,
    background: str | None = None,
) -> np.ndarray:
    w = int(round(width or doc.canvas.width))
    h = int(round(height or doc.canvas.height))
    svg = document_to_svg(
        doc,
        colored_by_identity=colored_by_identity,
        show_spines=show_spines,
        show_crossings=show_crossings,
        show_missing_regions=show_missing_regions,
        completion_color=completion_color,
        background=background,
    )
    return svg_to_rgb(svg, width=w, height=h, background=background or doc.canvas.background)


def make_contact_sheet(
    panels: Sequence[tuple[str, np.ndarray]],
    *,
    cols: int = 4,
    title: str = "",
    subtitle: str = "",
    tile_w: int = 420,
    tile_h: int = 310,
    pad: int = 16,
    bg_color: tuple[int, int, int] = (244, 242, 237),
) -> Image.Image:
    """Compose labeled RGB panels into a clean, publication-grade contact sheet."""
    n = len(panels)
    if n == 0:
        return Image.new("RGB", (400, 200), bg_color)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / cols))
    header_h = 56 if title else 16
    cap_h = 28

    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = header_h + pad + rows * (tile_h + cap_h + pad)
    canvas = Image.new("RGB", (sheet_w, sheet_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        font_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_cap = ImageFont.load_default()

    if title:
        draw.text((pad, 12), title, fill=(24, 24, 28), font=font_title)
        if subtitle:
            draw.text((pad, 36), subtitle, fill=(90, 90, 98), font=font_sub)

    for idx, (label, arr) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + cap_h + pad)

        # Card frame
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile_w + 1, y0 + tile_h + cap_h + 1], fill=(255, 255, 255), outline=(210, 206, 198))
        # Letterbox panel inside (tile_w, tile_h)
        im_p = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        pw, ph = im_p.size
        scale = min((tile_w - 8) / max(pw, 1), (tile_h - 8) / max(ph, 1))
        nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
        im_res = im_p.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = x0 + (tile_w - nw) // 2
        oy = y0 + (tile_h - nh) // 2
        canvas.paste(im_res, (ox, oy))
        draw.line([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h], fill=(228, 224, 216), width=1)
        draw.text((x0 + 8, y0 + tile_h + 7), label[:62], fill=(32, 32, 38), font=font_cap)

    return canvas
