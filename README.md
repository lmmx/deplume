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

# Competing contour-first variable-width recovery (no skeletonization; preserves opposed contours & cusps)
deplume recover bird.png -o recovered_cf.deplume.json --method contour_first

# Optional direct img2bez cubic-outline front end (when img2bez is installed)
deplume recover thick_hair.png -o recovered_i2b.deplume.json --method contour_first --frontend img2bez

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
- [`src/deplume/preprocess.py`](src/deplume/preprocess.py) — Illumination-normalized hairline-preserving ink extraction (plus direct `img2bez` cubic-contour parser and rejected Otsu baseline).
- [`src/deplume/recover.py`](src/deplume/recover.py) — Supersampled medial-axis graph extraction, salience spur pruning, H-junction clustering, multi-hypothesis crossing solver (tangent + co-circularity + curvature + log-width continuity + Shannon entropy uncertainty), and occluded-core spine/width bridging.
- [`src/deplume/contour_first.py`](src/deplume/contour_first.py) — Competing contour-first variable-width recovery directly from opposed subpixel ink boundaries (or direct `img2bez` cubics) with zero skeletonization: reflex-notch/torn-rim segmentation, bilateral interior-verified pairing, explicit `AmbiguousZone` tracking, K-best global continuation, and piecewise Hobby $G^2$ fitting preserving sharp cusps.
- [`src/deplume/motif.py`](src/deplume/motif.py) — Separated motif priors distinguishing true same-stroke turns/coils from planar pockets between intersecting strokes, plus sheet-scale macro-arc extraction and coil-proposal gating.
- [`src/deplume/coils.py`](src/deplume/coils.py) — Self-crossing continuous-coil turn decomposition, planar arrangement oval cycle detection, and `ContinuousCoilRule` inference.
- [`src/deplume/ipm.py`](src/deplume/ipm.py) — Inverse procedural rule inference for loop trains, self-crossing continuous coils, nested whorls, and feather fans.
- [`src/deplume/complete.py`](src/deplume/complete.py) — Reusable ambiguity-preserving missing-region boundary stub extraction, multi-hypothesis continuation solver (procedural oval, macro-oval sweep, continuous coil, alternate scroll, and spline baseline), oracle-stub ablation support, and masked blind-control evaluator.
- [`src/deplume/evaluate.py`](src/deplume/evaluate.py) — Silhouette, matched spine Chamfer, curvature MAE, unoccluded/crossing-occluded/asymmetric width MAE, missed/spurious stroke counts, crossing pairing accuracy, loop survival, and independent editability verification.
- [`src/deplume/render.py`](src/deplume/render.py) — SVG/PNG rendering, opposed-contour overlays (`render_opposed_contours_rgb`), stroke-identity, missing-region & uncertainty overlays, and contact sheets.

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
- **Contour-First Recovery, Separated Motif Priors & 4-Way Fresh Blind Historical Ablation:** [`journal/2026-12-30-contour-first-recovery-and-ablation.md`](journal/2026-12-30-contour-first-recovery-and-ablation.md) — competing zero-skeletonization contour-first engine (`contour_first.py`), direct `img2bez` cubic contour front end, separated same-stroke vs. planar-pocket vs. macro-arc motif priors (`motif.py`, `-38%` Chamfer on diagnostic `ll_corner_tear`), upstream rim-crossing boomerang prevention (`6/6` stubs, `F1=1.00`, `0%` missed on `syn_rim_hole` and diagnostic `ll_interior_hole` with `split_boundary_kinks=False`), sharp cusp retention, true continuous editability (`0.000 px` partner drift), and a strictly frozen 5-region fresh blind 4-way historical ablation (`60b6bea`) revealing honest negative findings on degraded 1-pixel iron-gall hairlines (`stR = 0.84` vs `1.00` for native skeletonization) and downstream crossing-ranking headroom (`Top-1 0.65` vs `Oracle 0.92` on oracle stubs).
- **Reproducible benchmarks:** `python scripts/run_benchmarks.py`, `python scripts/run_vlp_blind_experiment.py`, `python scripts/run_vlp_unblinded_comparison.py`, `python scripts/run_vlp_hole_audit_and_blind_eval.py`, `python scripts/run_contour_first_synthetic_and_diag.py`, and `python scripts/run_contour_first_new_blind.py --phase {freeze,uncover}`.


