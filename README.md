# deplume

Inverse procedural modelling and synthesis of ornamental penmanship from variable-width strokes.

`deplume` recovers editable calligraphic construction — **first-class intrinsic signed-curvature spines (`IntrinsicSpineSpec`)** and **Hobby $G^2$ spines**, **continuous analytical variable-width models (`ContinuousWidthSpec`)** with exact Frenet–Serret offset derivatives and curvature-aware cubic SVG export, **cutout-polarity negative-space layering**, **terminals**, **multi-hypothesis crossings with preserved uncertainty**, and **recurring procedural geometric rules** (elliptical loop trains, feather plume fans, nested oval whorls, cross-hatch lattices) — and synthesizes coherent families of new variants calibrated against historical penmanship corpora.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### Runnable Public Examples

```bash
# End-to-end workflow: raster extraction -> intrinsic curvature & width fitting -> direct editing -> SVG/PNG re-render
python examples/end_to_end_intrinsic_workflow.py

# Synthesize a new first-class editable 10-loop arched garland from StyleProfile v2
python examples/generate_from_intrinsic_profile.py

# Synthesize a novel flourish constrained by StyleProfile v1
python examples/generate_from_style_profile.py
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

# Competing contour-first or hybrid (opposed-boundary + subpixel-ridge) variable-width recovery
deplume recover bird.png -o recovered_cf.deplume.json --method contour_first
deplume recover bird.png -o recovered_hy.deplume.json --method hybrid

# Optional direct img2bez cubic-outline front end (when img2bez is installed)
deplume recover thick_hair.png -o recovered_i2b.deplume.json --method contour_first --frontend img2bez

# Independently edit a single recovered stroke (both Hobby and first-class intrinsic strokes)
deplume edit-stroke recovered.deplume.json --stroke s001 --dx 20 --dy -24 --pressure 1.4 -o edited.deplume.json

# Generate controlled parametric variants (optionally targeting specific flourish groups while keeping protected lettering locked)
deplume vary bird.deplume.json --loop-count 12 --pressure 1.35 --rotation 8 -o bird_var.deplume.json --svg bird_var.svg
deplume vary completed.deplume.json --loop-count 5 --sweep-scale 1.2 --target-groups inferred_completion -o edited.deplume.json

# Blindly infer competing continuations into a missing region (joint whole-trajectory ranker)
deplume complete damaged.deplume.json --regions missing_regions.json --ranker joint -o completed.deplume.json

# Evaluate recovery against known-trajectory ground truth (beyond silhouette overlap)
deplume evaluate bird.deplume.json recovered.deplume.json -o report.json

# Standardize private reference images to compact 4:4:4 progressive JPEG (stored locally under gitignored journal/private-references/)
deplume ingest-refs path/to/raw_refs -o journal/private-references

# Validate a recovered or generated flourish against a versioned StyleProfile
deplume check-profile flourish.deplume.json --profile corpus/profiles/offhand_ornamental_v1.style.json

# Synthesize a brand-new editable flourish constrained by a fitted StyleProfile
deplume synthesize --profile corpus/profiles/offhand_ornamental_v1.style.json \
  --motif loop_train --carrier s_curve --count 9 -o novel.deplume.json --svg novel.svg
```

## Architecture

- [`src/deplume/schema.py`](src/deplume/schema.py) — Versioned editable `.deplume.json` (`deplume.v1`) Pydantic v2 schema ([format documentation](docs/format.md)), including first-class `IntrinsicSpineSpec`, `ContinuousWidthSpec`, stroke `polarity` (`"ink"` / `"cutout"`), `z_order`, `ContinuousCoilRule`, `MissingRegionSpec`, `CompletionHypothesis`, and `protected_groups`.
- [`src/deplume/intrinsic_eval.py`](src/deplume/intrinsic_eval.py) — Leaf evaluator integrating first-class `IntrinsicSpineSpec` (`bspline_kappa`, `compact_whorl`, `compact_loop_train` with wobble-free 2-peak wrapped von Mises waveform) and `ContinuousWidthSpec` directly on high-resolution grids with zero global resampling caps.
- [`src/deplume/intrinsic_curve.py`](src/deplume/intrinsic_curve.py) — Adaptive signed-curvature B-spline trajectory fitting (`fit_adaptive_curvature_curve`), curvature-space guide composer (`compose_intrinsic_curve_from_guides`), PSF-invariant optical ink-mass opposed-contour width measurement (`measure_opposed_ink_widths_along_spine`), decoupled width-profile fitting (`fit_width_profile_separately`), and ordered trajectory / loop-by-loop evaluation.
- [`src/deplume/intrinsic_families.py`](src/deplume/intrinsic_families.py) — Compact transferable intrinsic curvature families (`CompactWhorlCurvatureParams`, `CompactLoopTrainCurvatureParams`, `IntrinsicFanFieldParams`) and direct first-class document materializers.
- [`src/deplume/geometry.py`](src/deplume/geometry.py) — Exact John Hobby (1986) $G^2$ spline solver for both open chains and closed cyclic loops, pointed flexible steel-nib & broad-nib models, and rotated ellipse fitting.
- [`src/deplume/stroke.py`](src/deplume/stroke.py) — Analytic Frenet–Serret offset expansion, smooth $C^2$ curvature-radius capping, curvature-aware adaptive cubic SVG export with verified position/tangent/curvature error bounds (`verify_stroke_export_bounds`), and hairline taper / round / flat / integrated $G^1$ teardrop terminals.
- [`src/deplume/procedural.py`](src/deplume/procedural.py) — Forward procedural synthesis (`LoopTrainRule`, `ContinuousCoilRule`, `FeatherFanRule`, `NestedWhorlRule`, `CrossHatchRule`), protected-group coherent parametric variation (`apply_variation`), and independent stroke editing (`edit_stroke`) across both Hobby and first-class intrinsic strokes.
- [`src/deplume/analysis.py`](src/deplume/analysis.py) — Generic scale-normalized kinematic analysis ($\tilde{\kappa}$, $\tilde{\kappa}'$, MVC/Elastica energy, inflections, turning angles), direction-invariant nib-axis & two-factor motion-width coupling, curvature-asymmetry coupling, terminal taper, and motif-family geometric relations.
- [`src/deplume/style_profile.py`](src/deplume/style_profile.py) — Versioned `deplume.style_profile.v1` schema (`StyleProfile`), corpus profile fitting (`fit_style_profile`), loader, and constraint conformance checker (`check_profile_constraints`).
- [`src/deplume/synthesize.py`](src/deplume/synthesize.py) — Generic profile-constrained procedural synthesis & transfer operators (`generate_carrier_trajectory`, `constrain_carrier_curve`, `apply_profile_nib_dynamics`, `synthesize_*_from_profile`, `regenerate_motif_with_profile`, `fit_unconstrained_spline_baseline`).
- [`src/deplume/preprocess.py`](src/deplume/preprocess.py) — Illumination-normalized hairline-preserving ink extraction (plus direct `img2bez` cubic-contour parser and rejected Otsu baseline).
- [`src/deplume/recover.py`](src/deplume/recover.py) — Supersampled medial-axis graph extraction (preserved baseline), salience spur pruning, H-junction clustering, multi-hypothesis crossing solver, and occluded-core spine/width bridging.
- [`src/deplume/contour_first.py`](src/deplume/contour_first.py) — Competing contour-first variable-width recovery directly from opposed subpixel ink boundaries (or direct `img2bez` cubics) with zero skeletonization: reflex-notch/torn-rim segmentation, bilateral interior-verified pairing, explicit `AmbiguousZone` tracking, K-best global continuation, and piecewise Hobby $G^2$ fitting preserving sharp cusps.
- [`src/deplume/hybrid.py`](src/deplume/hybrid.py) — Hybrid inverse pen-stroke model unifying opposed-boundary and multi-scale Steger/Hessian subpixel intensity-ridge observations into single continuous variable-width trajectories with smooth regime transitions, uncertainty envelopes, and cusp preservation.
- [`src/deplume/ranking.py`](src/deplume/ranking.py) — Independent joint whole-trajectory continuation ranker (`ranker="joint"`): Minimum-Variation Curve energy, long surviving-arc osculating extrapolation, unsupervised nib-angle width model, nested macro-oval alignment, and joint crossing / anti-crossing partition constraints.
- [`src/deplume/motif.py`](src/deplume/motif.py) — Separated motif priors distinguishing true same-stroke turns/coils from planar pockets between intersecting strokes, plus sheet-scale macro-arc extraction and coil-proposal gating.
- [`src/deplume/coils.py`](src/deplume/coils.py) — Self-crossing continuous-coil turn decomposition, planar arrangement oval cycle detection, and `ContinuousCoilRule` inference.
- [`src/deplume/ipm.py`](src/deplume/ipm.py) — Inverse procedural rule inference for loop trains, self-crossing continuous coils, nested whorls, and feather fans.
- [`src/deplume/complete.py`](src/deplume/complete.py) — Reusable ambiguity-preserving missing-region boundary stub extraction, multi-hypothesis continuation solver (`ranker="v1"` or `"joint"`, procedural oval, macro-oval sweep, continuous coil, alternate scroll, and spline baseline), oracle-stub ablation support, and masked blind-control evaluator.
- [`src/deplume/evaluate.py`](src/deplume/evaluate.py) — Silhouette, matched spine Chamfer, curvature MAE, unoccluded/crossing-occluded/asymmetric width MAE, missed/spurious stroke & false-merge counts, crossing pairing accuracy, loop survival, and independent editability verification.
- [`src/deplume/render.py`](src/deplume/render.py) — SVG/PNG rendering (with layered z-ordered SVG `<mask>` cutout support for transparent exports), hybrid continuous-trajectory & regime-switch overlays (`render_hybrid_trajectories_rgb`), opposed-contour overlays (`render_opposed_contours_rgb`), stroke-identity, missing-region & uncertainty overlays, and contact sheets.

## Corpus, Candidate Branding & Research Journals

- **Calibrated Historical Corpus (`corpus/`)**: Standalone public-domain 19th-century penmanship specimens (`corpus/sources/`), isolated intact motifs (`corpus/isolated/`), intrinsic curvature & optical ink-mass calibrations (`corpus/fits/`), versioned style profiles (`corpus/profiles/offhand_ornamental_v1.style.json`, `offhand_ornamental_v2.style.json`), and equal-scale parametric transfer sheets (`corpus/transfer/`), strictly separated from the generic `src/deplume/` library.
- **Candidate Branding (`brand/`)**: Editable exploratory marks (including [`brand/wing_plume/`](brand/wing_plume/) and [`brand/README.md`](brand/README.md)) preserved strictly as unapproved candidate branding — library releases and docs are independent of final logo selection.
- **Foundations & Synthetic/Historical Benchmarks:** [`journal/2026-12-30-deplume-foundations-and-benchmarks.md`](journal/2026-12-30-deplume-foundations-and-benchmarks.md)
- **Real Historical Blind Reconstruction (*Vive la plume*, 1605):** [`journal/2026-12-30-vive-la-plume-blind-reconstruction.md`](journal/2026-12-30-vive-la-plume-blind-reconstruction.md)
- **Interior-Hole Continuation Audit & New Independent Blind Tests:** [`journal/2026-12-30-interior-hole-continuation-audit-and-fix.md`](journal/2026-12-30-interior-hole-continuation-audit-and-fix.md)
- **Contour-First Recovery & 4-Way Fresh Blind Historical Ablation:** [`journal/2026-12-30-contour-first-recovery-and-ablation.md`](journal/2026-12-30-contour-first-recovery-and-ablation.md)
- **Hybrid Inverse Pen-Stroke Model & Two-Sheet 2×2 Blind Ablation:** [`journal/2026-12-30-hybrid-pen-model-and-joint-ranking.md`](journal/2026-12-30-hybrid-pen-model-and-joint-ranking.md)
- **Reference Corpus, Intrinsic Curvature Calibration & First-Class Export Attribution:**
  - [`journal/2026-12-30-reference-corpus-and-style-profiles.md`](journal/2026-12-30-reference-corpus-and-style-profiles.md)
  - [`journal/2026-12-30-intrinsic-curvature-calibration-and-analytic-expansion.md`](journal/2026-12-30-intrinsic-curvature-calibration-and-analytic-expansion.md)
  - [`journal/2026-12-30-first-class-intrinsic-strokes-and-distortion-attribution.md`](journal/2026-12-30-first-class-intrinsic-strokes-and-distortion-attribution.md)




