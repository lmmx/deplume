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

# Competing contour-first or hybrid (opposed-boundary + subpixel-ridge) variable-width recovery
deplume recover bird.png -o recovered_cf.deplume.json --method contour_first
deplume recover bird.png -o recovered_hy.deplume.json --method hybrid

# Optional direct img2bez cubic-outline front end (when img2bez is installed)
deplume recover thick_hair.png -o recovered_i2b.deplume.json --method contour_first --frontend img2bez

# Independently edit a single recovered stroke (e.g. thick sweep crossing hairline)
deplume edit-stroke recovered.deplume.json --stroke s001 --dx 20 --dy -24 --pressure 1.4 -o edited.deplume.json

# Generate controlled parametric variants (optionally targeting specific flourish groups while keeping protected lettering locked)
deplume vary bird.deplume.json --loop-count 12 --pressure 1.35 --rotation 8 -o bird_var.deplume.json --svg bird_var.svg
deplume vary completed.deplume.json --loop-count 5 --sweep-scale 1.2 --target-groups inferred_completion -o edited.deplume.json

# Blindly infer competing continuations into a missing region (joint whole-trajectory ranker)
deplume complete damaged.deplume.json --regions missing_regions.json --ranker joint -o completed.deplume.json

# Evaluate recovery against known-trajectory ground truth (beyond silhouette overlap)
deplume evaluate bird.deplume.json recovered.deplume.json -o report.json

# Standardize private reference images to compact 4:4:4 progressive JPEG
deplume ingest-refs path/to/raw_refs -o journal/private-references

# Validate a recovered or generated flourish against a versioned StyleProfile
deplume check-profile flourish.deplume.json --profile corpus/profiles/offhand_ornamental_v1.style.json

# Synthesize a brand-new editable flourish constrained by a fitted StyleProfile
deplume synthesize --profile corpus/profiles/offhand_ornamental_v1.style.json \
  --motif loop_train --carrier s_curve --count 9 -o novel.deplume.json --svg novel.svg
```

## Architecture

- [`src/deplume/schema.py`](src/deplume/schema.py) — Versioned editable `.deplume.json` (`deplume.v1`) Pydantic v2 schema ([format documentation](docs/format.md)), including `ContinuousCoilRule`, `MissingRegionSpec`, `CompletionHypothesis`, and `protected_groups`.
- [`src/deplume/geometry.py`](src/deplume/geometry.py) — Exact John Hobby (1986) $G^2$ spline solver for both open chains and closed cyclic loops, pointed flexible steel-nib & broad-nib models, and rotated ellipse fitting.
- [`src/deplume/stroke.py`](src/deplume/stroke.py) — $C^2$ continuous asymmetric width expansion, inner-offset curvature cusp clamping, hairline taper / round / flat / integrated $G^1$ teardrop terminals.
- [`src/deplume/procedural.py`](src/deplume/procedural.py) — Forward procedural synthesis (`LoopTrainRule`, `ContinuousCoilRule`, `FeatherFanRule`, `NestedWhorlRule`, `CrossHatchRule`), protected-group coherent parametric variation, and independent stroke editing.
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
- [`src/deplume/render.py`](src/deplume/render.py) — SVG/PNG rendering, hybrid continuous-trajectory & regime-switch overlays (`render_hybrid_trajectories_rgb`), opposed-contour overlays (`render_opposed_contours_rgb`), stroke-identity, missing-region & uncertainty overlays, and contact sheets.

## Highlights & Evidence

- **Foundations & Synthetic/Historical Benchmarks:** [`journal/2026-12-30-deplume-foundations-and-benchmarks.md`](journal/2026-12-30-deplume-foundations-and-benchmarks.md) — external tool comparisons (`img2bez`, `StrokeStyles`, `LineDrawer`/`SketchKit`, `centerline-fonts`, `potrace`, `vtracer`), retained rejected models, negative cases, and visual contact sheets:
  - **Thick sweep crossing fine hairline:** `IoU = 0.943`, `2/2` strokes recovered, `100%` crossing pairing, `0.28 px` occluded-crossing width MAE, and `0.000 px` partner drift under independent stroke editing.
  - **Substantial ornamental bird flourish:** `IoU = 0.912`, `32/32` strokes, `0.68 px` mean spine error, `93%` crossing pairing, `100%` loop survival, and automatic IPM recovery of all 4 procedural rules (`1 LoopTrainRule`, `1 NestedWhorlRule`, `2 FeatherFanRules`).
- **Real Historical Blind Reconstruction (*Vive la plume*, 1605):** [`journal/2026-12-30-vive-la-plume-blind-reconstruction.md`](journal/2026-12-30-vive-la-plume-blind-reconstruction.md) — blind missing-corner recovery on Jan van de Velde's 1605 Rijksmuseum pen drawing (`200614227`), frozen at commit `5b2c2b3` before consulting Simon Frisius's engraving (`200649474`).
- **Interior-Hole Continuation Audit, Global-Trajectory Fix & New Independent Blind Tests:** [`journal/2026-12-30-interior-hole-continuation-audit-and-fix.md`](journal/2026-12-30-interior-hole-continuation-audit-and-fix.md) — forensic audit of `ll_interior_hole` (`G1`–`G6` adjudicated GT), boundary-kink splitting, global-trajectory ranking, per-region evaluation, and 6 blind interior-hole benchmarks.
- **Contour-First Recovery, Separated Motif Priors & 4-Way Fresh Blind Historical Ablation:** [`journal/2026-12-30-contour-first-recovery-and-ablation.md`](journal/2026-12-30-contour-first-recovery-and-ablation.md) — competing zero-skeletonization contour-first engine (`contour_first.py`), separated motif priors (`motif.py`, `-38%` Chamfer on diagnostic `ll_corner_tear`), upstream rim-crossing prevention, and strictly frozen 5-region fresh blind ablation (`60b6bea`).
- **Hybrid Inverse Pen-Stroke Model, Joint Whole-Trajectory Ranking & Two-Sheet 2×2 Blind Ablation:** [`journal/2026-12-30-hybrid-pen-model-and-joint-ranking.md`](journal/2026-12-30-hybrid-pen-model-and-joint-ranking.md) — unified opposed-boundary + Steger subpixel intensity-ridge latent trajectory model (`hybrid.py`, `7/7` synthetic including faded multi-regime hairline `1.12 px` Chamfer vs `20.6–21.1 px` failure, `0` false merges, `0.000 px` editability drift), independent joint whole-trajectory ranker (`ranking.py`, lifting diagnostic `F2` from Rank 4 to Rank 1), and a strictly frozen 36-prediction 2×2 blind ablation (`2caa27d`) across TWO 1605 master drawings (*Vive la plume* `200614227` + *Alle goede gifte* `200614254`): `ranker="joint"` improves Top-1 F1 across all extractors with `0` crossing confusions (`0.643 → 0.751` native skeleton, `0.538 → 0.621` hybrid, `0.734 → 0.807` oracle stubs), and `hybrid × joint` leads all non-oracle methods on unseen *Alle goede gifte* (`F1 = 0.909`, `stR = 0.97`, `2.29 px` Chamfer vs `0.867`/`3.85 px` native skeleton) while transparently documenting why degraded dense letter-curl tangles (`vlp_h1..h3`) justify preserving the skeleton baseline as default.
- **Historical Penmanship Reference Corpus, Quantitative Construction Constraints, Style Profiles & Cross-Shape Transfer:** [`journal/2026-12-30-reference-corpus-and-style-profiles.md`](journal/2026-12-30-reference-corpus-and-style-profiles.md) — standalone historical penmanship corpus (`corpus/sources/`), 18-motif recovery & visual QC audit (`corpus/recoveries/`), scale-normalized kinematic envelope ($\log(1+\tilde{\kappa}_{\mathrm{rms}})$ vs $\log(1+\tilde{\kappa}'_{\mathrm{rms}})$ $r = 0.90$), direction-invariant curvature-asymmetry coupling ($r = +0.133$, $n = 14{,}357$), versioned `deplume.style_profile.v1` profile (`corpus/profiles/offhand_ornamental_v1.style.json`), held-out motif validation vs unconstrained splines, cross-shape transfer across 6 novel non-bird geometries + 3×3 parametric matrix (`100%` profile conformance), and runnable example (`examples/generate_from_style_profile.py`).
- **Reproducible benchmarks & corpus scripts:** `python scripts/run_benchmarks.py`, `python scripts/run_vlp_blind_experiment.py`, `python scripts/run_vlp_unblinded_comparison.py`, `python scripts/run_vlp_hole_audit_and_blind_eval.py`, `python scripts/run_contour_first_synthetic_and_diag.py`, `python scripts/run_contour_first_new_blind.py --phase {freeze,uncover}`, `python scripts/run_hybrid_synthetic_and_diag.py`, `python scripts/run_hybrid_two_sheet_blind.py --phase {freeze,uncover}`, `python scripts/run_corpus_recovery.py`, `python scripts/run_corpus_analysis_and_validation.py`, `python scripts/run_transfer_synthesis.py`, and `python examples/generate_from_style_profile.py`.



