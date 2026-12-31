# How it works

Most vectorizers trace the outer *silhouette* of ink. The result is crisp to look at, but brittle to edit: widening a nib swell, adding two loops, or bending a ribbon destroys the stroke rhythm. Deplume instead recovers the underlying **pen trajectory and pressure law**, stores them directly inside `.deplume.json`, and expands the outline analytically on demand.

## The five-stage pipeline

Step through the outer-wing loop train of the public-domain 1896 W. E. Dennis specimen. On stages 2 and 4, toggle **Overlay historical ink** to inspect how closely the recovered spine and fitted stroke register against the original scan.

Stage 1Historical ink Stage 2Centreline Stage 3Curvature &amp; width Stage 4Editable stroke Stage 5SVG variation

Overlay historical ink

## What is fitted versus what is generated

Deplume draws a crisp boundary between evidence recovered from pixels, mathematical parameters fitted to that evidence, and new curves synthesized from compact priors:

| Stage | Status | Source of truth | Examples in Deplume |
| --- | --- | --- | --- |
| **Raster ink &amp; contours** | Observed | Input pixels (public-domain scans or synthetic rasters) | Opposed ink boundaries, Steger/Hessian subpixel ridges, optical ink-mass profiles |
| **Centrelines &amp; crossings** | Recovered | Evidence-backed continuity &amp; width pairing | `recover_hybrid_from_image`, `recover_contour_first_from_image`, `CrossingSpec` hypotheses |
| **Curvature &amp; width laws** | Fitted | Least-squares fit to recovered ordered spine &amp; opposed ink mass | `IntrinsicSpineSpec` (`bspline_kappa`), `ContinuousWidthSpec` (`cyclic_nib`, `open_envelope`) |
| **Corpus style priors** | Summarized | Distribution across audited clean motifs (`corpus/profiles/`) | `StyleProfile` (`offhand_ornamental_v1`, `v2`): nib axis, swell exponent, loop waveform |
| **New shapes &amp; edits** | Generated | Analytic integration of compact parameters | `compact_loop_train`, `compact_whorl`, `apply_variation`, `edit_stroke`, missing-region completions |

## Controlled edits side-by-side

Because Deplume retains intrinsic geometry and grouping metadata inside every `.deplume.json`, edits act on the calligraphic construction rather than warping triangles or pixels.

Equal-scale loops (5 / 8 / 11) Direct stroke edit Protected-group edit

**5 loops** — shared physical scale

**8 loops** — baseline rhythm

**11 loops** — extended, same nib swell

```
# Physical loop pitch stays constant when changing loop_count:
length = base_length * (n_loops / base_n_loops)
doc = compact_loop_train_to_document(params, canvas, width_model=w_spec, pen=pen)
```

**Before** — `pressure_scale=1.0`, `rotate=0°`

**After** — `pressure_scale=1.28`, `rotate=−7°`

```
edited = edit_stroke(doc, "plume", dx=6.0, dy=-8.0, rotate_deg=-7.0, pressure_scale=1.28)
```

**Before** — 7 loops (editable) · protected

**After** — 10 loops, 1.35× shade · **0.000 px** drift on protected group

```
varied = apply_variation(doc, loop_count=10, pressure_scale=1.35, target_groups=["flourish"])
assert varied.strokes[0].model_dump() == doc.strokes[0].model_dump()  # exact invariance
```

## Negative-space cutouts &amp; layering

Calligraphic monograms and overlapping flourishes often need crisp white counters or interlacing gaps. Every `StrokeSpec` carries an integer `z_order` and `polarity: "ink" | "cutout"`. On solid backgrounds Deplume renders strokes strictly in `z_order` painter's order; on transparent SVG exports it automatically emits layered z-ordered `<mask>` groups so cutouts stay truly transparent against any backdrop.

Next: explore the full [Reference](<https://lmmx.github.io/deplume/pr-preview/pr-5/reference/index.md>) or read the [Research journal](<https://lmmx.github.io/deplume/pr-preview/pr-5/journal/index.md>) behind these design choices.
