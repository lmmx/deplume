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

    is_transparent_bg = not bg or bg.lower() == "none"
    has_cutouts = (not colored_by_identity) and any(exp.polarity == "cutout" for exp in expanded)
    use_svg_mask = has_cutouts and is_transparent_bg

    def _emit_ink_path(exp: ExpandedStroke, idx: int, ind: str) -> str | None:
        d = cubics_to_svg_d(exp.contours, closed=True)
        if not d:
            return None
        if completion_color and exp.group == "inferred_completion":
            fill = completion_color
            opacity = "0.92"
        elif colored_by_identity:
            fill = IDENTITY_PALETTE[idx % len(IDENTITY_PALETTE)]
            opacity = "0.80"
        elif exp.polarity == "cutout":
            fill = bg
            opacity = "1.0"
        else:
            fill = ink
            opacity = "1.0"
        fill_rule = "evenodd" if exp.closed else "nonzero"
        pol_attr = ' data-polarity="cutout"' if exp.polarity == "cutout" else ""
        return (
            f'{ind}<path id="{exp.stroke_id}" data-group="{exp.group}"{pol_attr} d="{d}" '
            f'fill="{fill}" fill-opacity="{opacity}" fill-rule="{fill_rule}"/>'
        )

    if use_svg_mask:
        import hashlib

        # Build z-ordered layers: each contiguous cutout run masks all ink rendered BEFORE it,
        # while subsequent ink layers remain unmasked above it (exact painter's z_order).
        sig_src = "|".join(f"{e.stroke_id}:{e.polarity}:{len(e.contours)}" for e in expanded)
        mask_prefix = f"deplume-cutout-{hashlib.sha1(sig_src.encode('utf-8')).hexdigest()[:8]}"
        defs_lines: list[str] = []
        body_lines: list[str] = []
        mask_idx = 0

        i = 0
        while i < len(expanded):
            if expanded[i].polarity == "cutout":
                cut_paths: list[str] = []
                while i < len(expanded) and expanded[i].polarity == "cutout":
                    exp = expanded[i]
                    d = cubics_to_svg_d(exp.contours, closed=True)
                    if d:
                        fill_rule = "evenodd" if exp.closed else "nonzero"
                        cut_paths.append(
                            f'      <path id="{exp.stroke_id}" data-group="{exp.group}" data-polarity="cutout" '
                            f'd="{d}" fill="#000000" fill-rule="{fill_rule}"/>'
                        )
                    i += 1
                if cut_paths and body_lines:
                    mid = f"{mask_prefix}-{mask_idx}"
                    mask_idx += 1
                    defs_lines.append(
                        f'    <mask id="{mid}" maskUnits="userSpaceOnUse" x="0" y="0" width="{w:.2f}" height="{h:.2f}">'
                    )
                    defs_lines.append('      <rect width="100%" height="100%" fill="#ffffff"/>')
                    defs_lines.extend(cut_paths)
                    defs_lines.append("    </mask>")
                    body_lines = (
                        [f'  <g mask="url(#{mid})">']
                        + [f"  {ln}" for ln in body_lines]
                        + ["  </g>"]
                    )
            else:
                el = _emit_ink_path(expanded[i], i, "  ")
                if el is not None:
                    body_lines.append(el)
                i += 1

        if defs_lines:
            lines.append("  <defs>")
            lines.extend(defs_lines)
            lines.append("  </defs>")
        lines.extend(body_lines)
    else:
        for idx, exp in enumerate(expanded):
            el = _emit_ink_path(exp, idx, "  ")
            if el is not None:
                lines.append(el)

    # Render debug spines unmasked so cutout masks never hide trajectory overlays
    if show_spines:
        sp_col = "#111111" if colored_by_identity else "#e11d48"
        for exp in expanded:
            if exp.spine_segs:
                d_sp = cubics_to_svg_d([exp.spine_segs], closed=exp.closed)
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
    raw_bg = background if background is not None else doc.canvas.background
    # CairoSVG ignores SVG <mask>; since RGB output composites onto an opaque surface,
    # resolve transparent ("none"/"") backgrounds to "#ffffff" so z-ordered cutouts rasterize accurately.
    eff_bg = "#ffffff" if (not raw_bg or raw_bg.lower() == "none") else raw_bg
    svg = document_to_svg(
        doc,
        colored_by_identity=colored_by_identity,
        show_spines=show_spines,
        show_crossings=show_crossings,
        show_missing_regions=show_missing_regions,
        completion_color=completion_color,
        background=eff_bg,
    )
    return svg_to_rgb(svg, width=w, height=h, background=eff_bg)


def render_opposed_contours_rgb(
    doc: DeplumeDocument,
    *,
    width: int | None = None,
    height: int | None = None,
    show_ambiguous_zones: bool = True,
    show_missing_regions: bool = True,
    left_color: str = "#0284c7",
    right_color: str = "#db2777",
) -> np.ndarray:
    """Render inferred stroke trajectories alongside their opposed left/right ink boundaries in distinct colors."""
    w = int(round(width or doc.canvas.width))
    h = int(round(height or doc.canvas.height))
    expanded = expand_document(doc)
    bg_eff = doc.canvas.background if (doc.canvas.background and doc.canvas.background.lower() != "none") else "#ffffff"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {doc.canvas.width:.2f} {doc.canvas.height:.2f}">',
        f'  <rect width="100%" height="100%" fill="{bg_eff}"/>',
    ]
    if show_missing_regions and doc.missing_regions:
        for reg in doc.missing_regions:
            pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in reg.polygon)
            lines.append(
                f'  <polygon points="{pts_str}" fill="#fef3c7" fill-opacity="0.45" stroke="#d97706" stroke-width="1.4" stroke-dasharray="5,3"/>'
            )

    for exp in expanded:
        d = cubics_to_svg_d(exp.contours, closed=True)
        if d:
            fill_rule = "evenodd" if exp.closed else "nonzero"
            fill = bg_eff if exp.polarity == "cutout" else "#94a3b8"
            op = "1.0" if exp.polarity == "cutout" else "0.22"
            lines.append(f'  <path d="{d}" fill="{fill}" fill-opacity="{op}" fill-rule="{fill_rule}"/>')

    stroke_meta = {s.id: s.metadata for s in doc.strokes}
    for idx, exp in enumerate(expanded):
        meta = stroke_meta.get(exp.stroke_id, {})
        l_pts = meta.get("left_contour")
        r_pts = meta.get("right_contour")
        if l_pts and len(l_pts) >= 2:
            d_l = "M" + " L".join(f"{p[0]:.2f},{p[1]:.2f}" for p in l_pts)
            lines.append(f'  <path d="{d_l}" fill="none" stroke="{left_color}" stroke-width="1.35" stroke-opacity="0.92"/>')
        elif len(exp.spine_pts) >= 2:
            pts_xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
            dxy = np.gradient(pts_xy, axis=0)
            mag = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-6)
            nx, ny = -dxy[:, 1] / mag, dxy[:, 0] / mag
            lp = np.column_stack([pts_xy[:, 0] + nx * exp.half_widths_l, pts_xy[:, 1] + ny * exp.half_widths_l])
            d_l = "M" + " L".join(f"{p[0]:.2f},{p[1]:.2f}" for p in lp[::2])
            lines.append(f'  <path d="{d_l}" fill="none" stroke="{left_color}" stroke-width="1.25" stroke-opacity="0.88"/>')

        if r_pts and len(r_pts) >= 2:
            d_r = "M" + " L".join(f"{p[0]:.2f},{p[1]:.2f}" for p in r_pts)
            lines.append(f'  <path d="{d_r}" fill="none" stroke="{right_color}" stroke-width="1.35" stroke-opacity="0.92"/>')
        elif len(exp.spine_pts) >= 2:
            pts_xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
            dxy = np.gradient(pts_xy, axis=0)
            mag = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-6)
            nx, ny = -dxy[:, 1] / mag, dxy[:, 0] / mag
            rp = np.column_stack([pts_xy[:, 0] - nx * exp.half_widths_r, pts_xy[:, 1] - ny * exp.half_widths_r])
            d_r = "M" + " L".join(f"{p[0]:.2f},{p[1]:.2f}" for p in rp[::2])
            lines.append(f'  <path d="{d_r}" fill="none" stroke="{right_color}" stroke-width="1.25" stroke-opacity="0.88"/>')

        if exp.spine_segs:
            sp_col = IDENTITY_PALETTE[idx % len(IDENTITY_PALETTE)]
            d_sp = cubics_to_svg_d([exp.spine_segs], closed=exp.closed)
            lines.append(f'  <path d="{d_sp}" fill="none" stroke="{sp_col}" stroke-width="1.75" stroke-opacity="0.95"/>')

    if show_ambiguous_zones:
        z_colors = {
            "crossing": "#059669",
            "grazing_contact": "#d97706",
            "torn_boundary": "#dc2626",
            "faded_ink": "#64748b",
            "cusp": "#7c3aed",
        }
        for z in doc.metadata.get("ambiguous_zones", []):
            cx, cy = z["center"]
            rad = max(4.0, min(float(z.get("radius", 6.0)), 14.0))
            col = z_colors.get(z.get("kind", "crossing"), "#d97706")
            dash = ' stroke-dasharray="3,2"' if z.get("kind") in ("grazing_contact", "faded_ink") else ""
            lines.append(
                f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rad:.2f}" fill="none" stroke="{col}" stroke-width="1.4"{dash}/>'
            )

    lines.append("</svg>\n")
    return svg_to_rgb("\n".join(lines), width=w, height=h, background=doc.canvas.background)


def render_hybrid_trajectories_rgb(
    doc: DeplumeDocument,
    *,
    width: int | None = None,
    height: int | None = None,
    show_regime_switches: bool = True,
    show_ambiguity: bool = True,
    show_missing_regions: bool = True,
    completion_color: str | None = None,
) -> np.ndarray:
    """Render recovered continuous variable-width strokes colored by identity with faithful widths,
    highlighting where the hybrid model switches evidence regimes (opposed boundary vs transition
    vs subpixel intensity ridge) and where competing crossing/completion interpretations remain.
    """
    w = int(round(width or doc.canvas.width))
    h = int(round(height or doc.canvas.height))
    expanded = expand_document(doc)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {doc.canvas.width:.2f} {doc.canvas.height:.2f}">',
        f'  <rect width="100%" height="100%" fill="{doc.canvas.background}"/>',
    ]
    if show_missing_regions and doc.missing_regions:
        for reg in doc.missing_regions:
            pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in reg.polygon)
            lines.append(
                f'  <polygon points="{pts_str}" fill="#fef3c7" fill-opacity="0.45" stroke="#d97706" stroke-width="1.4" stroke-dasharray="5,3"/>'
            )

    stroke_meta = {s.id: s.metadata for s in doc.strokes}
    # 1. Faithful variable-width filled trajectories colored by stroke identity
    bg_eff = doc.canvas.background if (doc.canvas.background and doc.canvas.background.lower() != "none") else "#ffffff"
    for idx, exp in enumerate(expanded):
        d = cubics_to_svg_d(exp.contours, closed=True)
        if not d:
            continue
        is_comp = exp.group.startswith("inferred_completion")
        if exp.polarity == "cutout":
            fill = bg_eff
            opacity = "1.0"
        else:
            fill = (completion_color or "#0f766e") if is_comp else IDENTITY_PALETTE[idx % len(IDENTITY_PALETTE)]
            opacity = "0.86" if not is_comp else "0.90"
        fill_rule = "evenodd" if exp.closed else "nonzero"
        lines.append(f'  <path d="{d}" fill="{fill}" fill-opacity="{opacity}" fill-rule="{fill_rule}"/>')

    # 2. Evidence-regime overlay directly along each continuous trajectory
    if show_regime_switches:
        for exp in expanded:
            meta = stroke_meta.get(exp.stroke_id, {})
            reg_segs = meta.get("regime_segments")
            if not reg_segs or len(exp.spine_pts) < 3:
                continue
            pts_xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
            tot = max(float(exp.arc_s[-1]), 1e-6)
            u_arr = exp.arc_s / tot

            for seg_i, rseg in enumerate(reg_segs):
                u0, u1 = float(rseg["u_start"]), float(rseg["u_end"])
                reg_kind = str(rseg["regime"])
                mask = (u_arr >= u0 - 1e-4) & (u_arr <= u1 + 1e-4)
                idxs = np.nonzero(mask)[0]
                if len(idxs) < 2:
                    continue
                sub = pts_xy[idxs]
                d_sub = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in sub[:: max(1, len(sub) // 60)])
                if reg_kind == "subpixel_ridge":
                    # Magenta dashed spine highlight for subpixel intensity-ridge evidence
                    lines.append(
                        f'  <path d="{d_sub}" fill="none" stroke="#e11d48" stroke-width="1.35" stroke-dasharray="3.5,2.5" stroke-opacity="0.95"/>'
                    )
                elif reg_kind == "transition":
                    # Amber solid highlight + switch marker for continuous boundary<->ridge transitions
                    lines.append(
                        f'  <path d="{d_sub}" fill="none" stroke="#f59e0b" stroke-width="2.1" stroke-opacity="0.95"/>'
                    )
                    mx, my = float(sub[len(sub) // 2, 0]), float(sub[len(sub) // 2, 1])
                    lines.append(
                        f'  <circle cx="{mx:.2f}" cy="{my:.2f}" r="3.4" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>'
                    )
                else:
                    # Subtle white center hairline marks opposed-boundary support without cluttering identity color
                    lines.append(
                        f'  <path d="{d_sub}" fill="none" stroke="#ffffff" stroke-width="0.65" stroke-opacity="0.72"/>'
                    )
                # Explicit switch diamond where consecutive segments change regime
                if seg_i > 0 and reg_kind != reg_segs[seg_i - 1]["regime"]:
                    sx, sy = float(sub[0, 0]), float(sub[0, 1])
                    lines.append(
                        f'  <rect x="{sx - 2.6:.2f}" y="{sy - 2.6:.2f}" width="5.2" height="5.2" '
                        f'transform="rotate(45 {sx:.2f} {sy:.2f})" fill="#fbbf24" stroke="#92400e" stroke-width="1.0"/>'
                    )

    # 3. Competing interpretations & explicit ambiguous zones (cusps, torn rims, ambiguous crossings)
    if show_ambiguity:
        for x in doc.crossings:
            cx, cy = x.center
            rad = max(5.0, min(x.radius, 13.0))
            if x.ambiguous:
                lines.append(
                    f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rad:.2f}" fill="#fef3c7" fill-opacity="0.32" '
                    f'stroke="#d97706" stroke-width="1.6" stroke-dasharray="3,2"/>'
                )
            else:
                lines.append(
                    f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{max(3.5, rad * 0.72):.2f}" fill="none" '
                    f'stroke="#059669" stroke-width="1.0" stroke-opacity="0.65"/>'
                )
        for z in doc.metadata.get("ambiguous_zones", []):
            zk = z.get("kind")
            cx, cy = z["center"]
            if zk == "cusp":
                lines.append(
                    f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="none" stroke="#7c3aed" stroke-width="1.6"/>'
                )
            elif zk == "torn_boundary":
                lines.append(
                    f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.6" fill="none" stroke="#dc2626" stroke-width="1.3"/>'
                )

    lines.append("</svg>\n")
    return svg_to_rgb("\n".join(lines), width=w, height=h, background=doc.canvas.background)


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
