---
hide:
  - navigation
description: "Frenet-Serret offset expansion, curvature-aware adaptive cubic SVG export, cutout mask layering, and debug overlays."
---

# Rendering &amp; SVG export

Deplume renders directly from its mathematical representation without flattening strokes into lossy raster intermediates.

## Analytic Frenet–Serret offset expansion

Given an intrinsic spine **r**(s) with unit tangent **T**, left normal **N**<sub>L</sub>, signed curvature κ, and continuous half-widths h(s) with derivative h′(s), `src/deplume/stroke.py` evaluates both ink boundaries and their exact analytic tangents:

- **Boundary curve**: **b**<sub>±</sub>(s) = **r**(s) ± h(s) **N**<sub>L</sub>
- **Exact offset tangent**: (1 ∓ κ h) **T** ± h′ **N**<sub>L</sub>

To avoid self-intersecting bow-ties inside very tight bends, Deplume applies smooth C<sup>2</sup> curvature-radius capping before fitting cubic Bézier contours.

## Verified curvature-aware SVG cubic export

`expand_stroke` fits adaptive cubic Bézier segments along the spine and both offset edges, subdividing wherever position, tangent, or curvature discrepancy exceeds tolerance. Verify export accuracy on any stroke with `verify_stroke_export_bounds(stroke, pen)`:

```python
from deplume import verify_stroke_export_bounds

bounds = verify_stroke_export_bounds(doc.strokes[0], doc.pens[0])
print(bounds["spine"])       # n_cubics, pos_max_px, pos_p95_px, tan_max_deg, kappa_p95_err
print(bounds["left_edge"])
print(bounds["right_edge"])
```

Across the chosen `dp` wing-plume monogram and equal-scale loop transfer sheets, verified worst-case spine and edge position errors remain below `0.1 px`.

## Layering &amp; transparent cutout masks

`document_to_svg(doc, ...)` sorts all expanded strokes by integer `z_order`:

- On **opaque backgrounds** (`canvas.background != "none"`), `"cutout"` strokes paint directly with the background color in painter's order.
- On **transparent backgrounds** (`canvas.background == "none"`), Deplume emits layered SVG `<mask>` groups so every cutout cleanly punches transparent negative space through lower ink layers without leaving opaque rectangles behind.

## Rendering functions &amp; overlays

| Function | Output | Notes |
| --- | --- | --- |
| `document_to_svg(doc, ...)` | SVG string | Supports `colored_by_identity`, `show_spines`, `show_crossings`, `show_missing_regions`, `completion_color` |
| `render_document_alpha(doc, ...)` | `float32` alpha array | Anti-aliased coverage raster via `cairosvg` (used in fitting and IoU evaluation) |
| `render_document_rgb(doc, ...)` | `uint8` RGB array | Full-color render with optional identity and uncertainty overlays |
| `render_hybrid_trajectories_rgb(...)` | `uint8` RGB array | Visualizes opposed-boundary vs. subpixel-ridge regime transitions |
| `render_opposed_contours_rgb(...)` | `uint8` RGB array | Visualizes paired bilateral ink boundaries |
| `make_contact_sheet(...)` | `PIL.Image` | Grids multiple renders cleanly for qualitative inspection |

## Procedural stroke animation (`deplume.animation.v1`)

`src/deplume/animate.py` exports any `DeplumeDocument` as a self-contained variable-width pen-drawing specification (`DocumentAnimationSpec`) derived directly from its expanded Frenet–Serret geometry—never from `stroke-dasharray` perimeter tracing on filled outlines:

```python
from deplume import DeplumeDocument, export_document_animation_json

doc = DeplumeDocument.load("corpus/transfer/transfer_v2_double_cartouche_whorls.deplume.json")
anim_json = export_document_animation_json(
    doc,
    target_duration_s=3.3,
    max_samples_per_stroke=240,
    pad_frac=0.05,
)
```

- Each `StrokeAnimationTrack` preserves `z_order`, `polarity`, `fill_rule`, exact progressive edges `(lx, ly, rx, ry)`, centreline `(cx, cy)`, and the exact curvature-aware cubic `finished_d` silhouette swapped in upon completion.
- `compute_calligraphic_timing` applies the human handwriting two-thirds power law (`v ∝ (1 + α|κ|)^(-1/3)`) plus nib-pressure drag so loops and tight turns pace intentionally.
- Passing `sampling="uniform"` with `include_intrinsic=True` adds chord-length and unwrapped chord-angle arrays (`ch`, `ang`, `hl`, `hr`) for topology-preserving intrinsic curvature morphs.
