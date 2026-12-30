# deplume

Inverse procedural modelling and synthesis of ornamental penmanship from variable-width strokes.

`deplume` recovers editable calligraphic construction — **Hobby $G^2$ spines**, **continuous $C^2$ variable width & pointed-pen models**, **terminals**, **multi-hypothesis crossings with preserved uncertainty**, and **recurring procedural geometric rules** (elliptical loop trains, feather plume fans, nested oval whorls, cross-hatch lattices) — and synthesizes coherent families of new variants by varying loop count, spacing, rotation, pressure, and sweep.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### CLI Usage

```bash
# List and export built-in known-trajectory specimens
deplume specimen --list
deplume specimen ornamental_bird_flourish -o bird.deplume.json --svg bird.svg

# Render to SVG or PNG (with optional stroke-identity & crossing-uncertainty overlays)
deplume render bird.deplume.json -o bird.png
deplume render bird.deplume.json -o bird_id.svg --by-identity --show-spines --show-crossings

# Recover editable strokes, crossings, and procedural rules from a raster image
deplume recover bird.png -o recovered.deplume.json --extract-rules \
  --svg recovered.svg --debug-svg recovered_debug.svg

# Optional img2bez outline front-end (when img2bez is installed)
deplume recover thick_hair.png -o recovered_i2b.deplume.json --frontend img2bez

# Independently edit a single recovered stroke (e.g. thick sweep crossing hairline)
deplume edit-stroke recovered.deplume.json --stroke s001 --dx 20 --dy -24 --pressure 1.4 -o edited.deplume.json

# Generate controlled parametric variants
deplume vary bird.deplume.json --loop-count 12 --pressure 1.35 --rotation 8 -o bird_var.deplume.json --svg bird_var.svg

# Evaluate recovery against known-trajectory ground truth (beyond silhouette overlap)
deplume evaluate bird.deplume.json recovered.deplume.json -o report.json

# Standardize private reference images to compact 4:4:4 progressive JPEG
deplume ingest-refs path/to/raw_refs -o journal/private-references
```

## Architecture

- [`src/deplume/schema.py`](src/deplume/schema.py) — Versioned editable `.deplume.json` (`deplume.v1`) Pydantic v2 schema ([format documentation](docs/format.md)).
- [`src/deplume/geometry.py`](src/deplume/geometry.py) — Exact John Hobby (1986) $G^2$ spline solver for both open chains and closed cyclic loops, pointed flexible steel-nib & broad-nib models, and rotated ellipse fitting.
- [`src/deplume/stroke.py`](src/deplume/stroke.py) — $C^2$ continuous asymmetric width expansion, inner-offset curvature cusp clamping, hairline taper / round / flat / integrated $G^1$ teardrop terminals.
- [`src/deplume/procedural.py`](src/deplume/procedural.py) — Forward procedural synthesis (`LoopTrainRule`, `FeatherFanRule`, `NestedWhorlRule`, `CrossHatchRule`), coherent parametric variation, and independent stroke editing.
- [`src/deplume/preprocess.py`](src/deplume/preprocess.py) — Illumination-normalized hairline-preserving ink extraction (plus `img2bez` Rust outline front-end adapter and rejected Otsu baseline).
- [`src/deplume/recover.py`](src/deplume/recover.py) — Supersampled medial-axis graph extraction, salience spur pruning, H-junction clustering, multi-hypothesis crossing solver (tangent + co-circularity + curvature + log-width continuity + Shannon entropy uncertainty), and occluded-core spine/width bridging.
- [`src/deplume/ipm.py`](src/deplume/ipm.py) — Inverse procedural rule inference for loop trains, nested whorls, and feather fans.
- [`src/deplume/evaluate.py`](src/deplume/evaluate.py) — Silhouette, matched spine Chamfer, unoccluded & crossing-occluded width MAE, crossing pairing accuracy, loop survival, and independent editability verification.
- [`src/deplume/render.py`](src/deplume/render.py) — SVG/PNG rendering, stroke-identity & uncertainty overlays, and contact sheets.

## Highlights & Evidence

See [`journal/2026-12-30-deplume-foundations-and-benchmarks.md`](journal/2026-12-30-deplume-foundations-and-benchmarks.md) for full benchmarks, external tool comparisons (`img2bez`, `StrokeStyles`, `LineDrawer`/`SketchKit`, `centerline-fonts`, `potrace`, `vtracer`), retained rejected models, negative cases, and visual contact sheets:

- **Thick sweep crossing fine hairline:** `IoU = 0.943`, `2/2` strokes recovered, `100%` crossing pairing, `0.28 px` occluded-crossing width MAE, and `0.000 px` partner drift under independent stroke editing.
- **Substantial ornamental bird flourish:** `IoU = 0.912`, `32/32` strokes, `0.68 px` mean spine error, `93%` crossing pairing, `100%` loop survival, and automatic IPM recovery of all 4 procedural rules (`1 LoopTrainRule`, `1 NestedWhorlRule`, `2 FeatherFanRules`).
- **Reproducible benchmarks:** `python scripts/run_benchmarks.py` regenerates all synthetic contact sheets and `journal/benchmark_results.json`.
