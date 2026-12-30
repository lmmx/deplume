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

# Generate controlled parametric variants (optionally targeting specific flourish groups while keeping protected lettering locked)
deplume vary bird.deplume.json --loop-count 12 --pressure 1.35 --rotation 8 -o bird_var.deplume.json --svg bird_var.svg
deplume vary completed.deplume.json --loop-count 5 --sweep-scale 1.2 --target-groups inferred_completion -o edited.deplume.json

# Blindly infer competing continuations into a missing region (torn corner / masked gap)
deplume complete damaged.deplume.json --mask-json missing_regions.json -o completed.deplume.json --svg completed.svg

# Evaluate recovery against known-trajectory ground truth (beyond silhouette overlap)
deplume evaluate bird.deplume.json recovered.deplume.json -o report.json

# Standardize private reference images to compact 4:4:4 progressive JPEG
deplume ingest-refs path/to/raw_refs -o journal/private-references
```

## Architecture

- [`src/deplume/schema.py`](src/deplume/schema.py) — Versioned editable `.deplume.json` (`deplume.v1`) Pydantic v2 schema ([format documentation](docs/format.md)), including `ContinuousCoilRule`, `MissingRegionSpec`, `CompletionHypothesis`, and `protected_groups`.
- [`src/deplume/geometry.py`](src/deplume/geometry.py) — Exact John Hobby (1986) $G^2$ spline solver for both open chains and closed cyclic loops, pointed flexible steel-nib & broad-nib models, and rotated ellipse fitting.
- [`src/deplume/stroke.py`](src/deplume/stroke.py) — $C^2$ continuous asymmetric width expansion, inner-offset curvature cusp clamping, hairline taper / round / flat / integrated $G^1$ teardrop terminals.
- [`src/deplume/procedural.py`](src/deplume/procedural.py) — Forward procedural synthesis (`LoopTrainRule`, `ContinuousCoilRule`, `FeatherFanRule`, `NestedWhorlRule`, `CrossHatchRule`), protected-group coherent parametric variation, and independent stroke editing.
- [`src/deplume/preprocess.py`](src/deplume/preprocess.py) — Illumination-normalized hairline-preserving ink extraction (plus `img2bez` Rust outline front-end adapter and rejected Otsu baseline).
- [`src/deplume/recover.py`](src/deplume/recover.py) — Supersampled medial-axis graph extraction, salience spur pruning, H-junction clustering, multi-hypothesis crossing solver (tangent + co-circularity + curvature + log-width continuity + Shannon entropy uncertainty), and occluded-core spine/width bridging.
- [`src/deplume/coils.py`](src/deplume/coils.py) — Self-crossing continuous-coil turn decomposition, planar arrangement oval cycle detection, and `ContinuousCoilRule` inference.
- [`src/deplume/ipm.py`](src/deplume/ipm.py) — Inverse procedural rule inference for loop trains, self-crossing continuous coils, nested whorls, and feather fans.
- [`src/deplume/complete.py`](src/deplume/complete.py) — Reusable ambiguity-preserving missing-region boundary stub extraction, multi-hypothesis continuation solver (procedural oval, continuous coil, alternate scroll, and spline baseline), and masked blind-control evaluator.
- [`src/deplume/evaluate.py`](src/deplume/evaluate.py) — Silhouette, matched spine Chamfer, unoccluded & crossing-occluded width MAE, crossing pairing accuracy, loop survival, and independent editability verification.
- [`src/deplume/render.py`](src/deplume/render.py) — SVG/PNG rendering, stroke-identity, missing-region & uncertainty overlays, and contact sheets.

## Highlights & Evidence

- **Foundations & Synthetic/Historical Benchmarks:** [`journal/2026-12-30-deplume-foundations-and-benchmarks.md`](journal/2026-12-30-deplume-foundations-and-benchmarks.md) — external tool comparisons (`img2bez`, `StrokeStyles`, `LineDrawer`/`SketchKit`, `centerline-fonts`, `potrace`, `vtracer`), retained rejected models, negative cases, and visual contact sheets:
  - **Thick sweep crossing fine hairline:** `IoU = 0.943`, `2/2` strokes recovered, `100%` crossing pairing, `0.28 px` occluded-crossing width MAE, and `0.000 px` partner drift under independent stroke editing.
  - **Substantial ornamental bird flourish:** `IoU = 0.912`, `32/32` strokes, `0.68 px` mean spine error, `93%` crossing pairing, `100%` loop survival, and automatic IPM recovery of all 4 procedural rules (`1 LoopTrainRule`, `1 NestedWhorlRule`, `2 FeatherFanRules`).
- **Real Historical Blind Reconstruction (*Vive la plume*, 1605):** [`journal/2026-12-30-vive-la-plume-blind-reconstruction.md`](journal/2026-12-30-vive-la-plume-blind-reconstruction.md) — blind missing-corner recovery on Jan van de Velde's 1605 Rijksmuseum pen drawing (`200614227`), frozen at commit `5b2c2b3` before consulting Simon Frisius's engraving (`200649474`):
  - **Surviving recovery & coil IPM:** `104` strokes (`35` protected lettering, `69` flourish), `218` crossings (`10` ambiguous), `7` self-crossing loop turns, `101` planar oval cycles, `11` inferred `ContinuousCoilRule`s.
  - **Blind-masking controls (4/4):** Procedural completion beat minimal-bending spline extrapolation on masked spine Chamfer in all 4 controls (up to `3.7×` lower Chamfer on a synthetic coil gap and `3/3` vs `1/3` loop recovery on the intact lower-right flourish).
  - **Unblinded comparison vs. engraving (`NCC = 0.948`, surviving `BD = 1.06 px`):** Interior-hole bridges achieved `8.14 px` Chamfer (`75%` topology) with pixel-accurate alignment of the bold `V` stem, while the open outer tear exposed honest falsification of the helical-coil hypothesis (`H2`) against the engraving's wide macro-ovals.
  - **Non-destructive editability:** Varying reconstructed loop count (`2–5`), spacing, pressure, and sweep produced `0.000000 px` spine and width drift across all 35 protected lettering strokes.
- **Interior-Hole Continuation Audit, Global-Trajectory Fix & New Independent Blind Tests:** [`journal/2026-12-30-interior-hole-continuation-audit-and-fix.md`](journal/2026-12-30-interior-hole-continuation-audit-and-fix.md) — pixel-level forensic audit of `ll_interior_hole` (`G1`–`G6` numbered stubs, adjudicated GT pairing diagram distinguishing crossings from connections), boundary-kink splitting (`split_strokes_at_boundary_kinks`), global-trajectory continuation ranking, per-region competing pairing enumeration, true per-region stub/continuation/coverage evaluation, and 6 new independent blind interior-hole benchmarks reporting Top-1 separately from Best-of-K Oracle.
- **Reproducible benchmarks:** `python scripts/run_benchmarks.py`, `python scripts/run_vlp_blind_experiment.py`, `python scripts/run_vlp_unblinded_comparison.py`, and `python scripts/run_vlp_hole_audit_and_blind_eval.py`.

