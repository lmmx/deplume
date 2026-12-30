# Historical Penmanship Reference Corpus, Quantitative Construction Constraints, Reusable Style Profiles & Cross-Shape Transfer

**Date:** 2026-12-30  
**Branch / Checkpoints:** `research/reference-corpus` continuing directly from hybrid inverse pen-stroke checkpoint `e6c7b2d`  
**Early reference-image commit:** `22e9f4c` (standalone historical source JPEGs stored bit-exact under `corpus/sources/`)

---

## 1. Objective & Architectural Separation

Continuing from `e6c7b2d`, this stage builds an empirical **ornamental penmanship reference corpus** strictly separated from the reusable `deplume` library:

- **`corpus/` (data & empirical outputs):** Standalone historical reference images (`corpus/sources/`), pre-registered motif ROI annotations & manual visual QC audit (`corpus/annotations/`), recovered variable-width `.deplume.json` trajectories & visual QC sheets (`corpus/recoveries/`), scale-normalized measurements & correlation diagnostics (`corpus/measurements/`), versioned machine-readable style profile & held-out validation outputs (`corpus/profiles/`), and transfer synthesis demonstrations (`corpus/synthesis/`).
- **`src/deplume/` (generic library operators — zero specimen-specific constants):**
  - [`src/deplume/analysis.py`](../src/deplume/analysis.py) — Scale-normalized stroke kinematics ($\tilde{\kappa}$, $\tilde{\kappa}'$, MVC & Elastica energies, inflections, turning angles), direction-invariant nib-axis & two-factor motion-width coupling, direction-invariant asymmetry-vs-curvature regression, terminal taper, multi-turn continuous spiral/coil segmentation, motif-family structural metrics (loop trains, nested whorls, feather fans), and crossing/transition statistics.
  - [`src/deplume/style_profile.py`](../src/deplume/style_profile.py) — Versioned Pydantic v2 `StyleProfile` (`schema_version = "deplume.style_profile.v1"`), `fit_style_profile(...)`, `load_style_profile(...)`, and `check_profile_constraints(...)`.
  - [`src/deplume/synthesize.py`](../src/deplume/synthesize.py) — Profile-constrained synthesis & transfer operators (`generate_carrier_trajectory`, `constrain_carrier_curve`, `apply_profile_nib_dynamics`, `synthesize_*_from_profile`, `regenerate_motif_with_profile`, `fit_unconstrained_spline_baseline`).
  - [`src/deplume/stroke.py`](../src/deplume/stroke.py) — Added fast `sample_stroke_spine_and_widths(...)` skipping contour fitting during analysis.
  - [`src/deplume/cli.py`](../src/deplume/cli.py) — Added `deplume check-profile` and `deplume synthesize` subcommands.

---

## 2. Standalone Reference Corpus & Pre-Registered Motif Split

Four historical off-hand ornamental penmanship images were committed verbatim under [`corpus/sources/`](../corpus/sources/manifest.json):

| Specimen ID | Standalone File | Dimensions | Attribution / Medium |
| :--- | :--- | :---: | :--- |
| `dennis_1896_swan_flourish` | `dennis_1896_swan_flourish_img7876.jpeg` | `2000 × 1379` | W. E. Dennis (`Dennis Scr`, dated 1896), aged cream paper with mild reverse print bleed-through |
| `dennis_bird_plume_fan` | `dennis_bird_plume_fan_img7874.jpeg` | `1083 × 849` | W. E. Dennis (`Dennis`), high-contrast white scan |
| `eagle_e_pluribus_unum` | `eagle_e_pluribus_unum_img7873.jpeg` | `736 × 499` | 19th-century American off-hand eagle with ribbon scroll |
| `swan_lattice_whorl` | `swan_lattice_whorl_img7877.jpeg` | `736 × 503` | 19th-century off-hand swan on cream ruled paper |

Rather than treating an entire bird as a single stroke, **18 representative motif regions** were pre-registered in [`corpus/annotations/motifs.json`](../corpus/annotations/motifs.json) across all six structural roles (**loop trains, nested whorls, feather fans, sweeps, terminals, and interconnections**), partitioned **before fitting** into **12 training motifs** and **6 held-out validation motifs** spanning all four specimens.

---

## 3. Trajectory Recovery & Visual QC Audit

Every motif was recovered using Deplume's hybrid opposed-boundary + subpixel-ridge engine (`recover_hybrid_from_alpha`), preserving asymmetric half-widths $(w_l(u), w_r(u))$, stroke identity, crossing uncertainty (`CrossingSpec.entropy` / `ambiguous`), and per-stroke direction ambiguity (`direction_ambiguous`, `direction_asymmetry_score`).

### Visual Inspection Findings & Iterative Correction (`corpus/annotations/qc_audit.json`)

Inspecting the first-pass QC contact sheets visually caught two critical failure modes before any measurements were used as evidence:

1. **Resolution-induced hairline fragmentation on `736 px` scans (`eagle_*`, `swan_*`):** At `1×` native resolution, thin `~1 px` elliptical loops fragmented into broken arcs (`sIoU = 0.520`, `BD = 0.92–1.50 px`). Applying generic `2×` bicubic upsampling before adaptive ink extraction and hybrid recovery (then rescaling recovered coordinates back by `0.5×` to exact native crop pixels) resolved intact trajectories across all 8 low-resolution motifs:
   - `eagle_loops_right_wing`: `sIoU 0.520 → 0.631`, `BD 0.92 → 0.70 px`
   - `eagle_whorl_breast` (held-out): `sIoU 0.520 → 0.615`, `BD 1.04 → 0.56 px`
   - `swan_whorl_breast`: `sIoU 0.557 → 0.677`, `BD 1.50 → 0.61 px` (faint ruled paper lines suppressed via `min_floor=0.12`)
   - `swan_fan_right_wing` (held-out): `sIoU 0.773 → 0.811`, `BD 0.70 → 0.53 px`
2. **Honest exclusion of dense cross-hatch ambiguity (`swan_interconn_neck_body`):** Even at `2×` (`sIoU = 0.593`), the dense diamond body cross-hatch produced `167` short fragments and `126` crossings (`20` ambiguous). Following visual QC, `swan_interconn_neck_body` was explicitly flagged **`excluded_ambiguous`** and excluded from clean trajectory evidence (leaving **12 QC-accepted training motifs** and **5 QC-accepted held-out motifs** spanning all 4 specimens).
3. **Continuous multi-turn breast spiral discovery:** Inspection of `d1896_whorl_breast` (`sIoU = 0.831`, `BD = 0.45 px`) revealed that W. E. Dennis executed the nested breast whorl as a single unbroken **`1632.3 px`, `902.6°` (2.5-revolution) spiral trajectory** (`s005`), motivating generic cumulative-turning-angle spiral segmentation in `analysis.py`.

![Visual QC Sheet 1 — Training Motifs A](../corpus/recoveries/qc_sheet_01_train_a.jpg)

![Visual QC Sheet 2 — Training Motifs B (2x Low-Res Corrected)](../corpus/recoveries/qc_sheet_02_train_b.jpg)

![Visual QC Sheet 3 — Held-Out Validation Motifs](../corpus/recoveries/qc_sheet_03_heldout.jpg)

---

## 4. Quantitative Construction Constraints & Coupled Motion–Width Laws

Measurements were extracted strictly from the **12 QC-accepted training motifs** (`463` strokes, `14,357` arc-length samples) and serialized into [`corpus/measurements/corpus_measurements.json`](../corpus/measurements/corpus_measurements.json) and the versioned profile [`corpus/profiles/offhand_ornamental_v1.style.json`](../corpus/profiles/offhand_ornamental_v1.style.json):

| Construction Principle | Measured Quantity (Train, `n=463` strokes / `14,357` samples) | Key Relationship / Uncertainty |
| :--- | :--- | :--- |
| **Permissible kinematic envelope** | $\tilde{\kappa}_{\mathrm{rms}}$ med `1.73` (`q10–q90`: `0.23–7.18`), $\log(1+E_{\mathrm{MVC}})$ med `2.43` (`0.00–4.53`) | **$\log(1+\tilde{\kappa}_{\mathrm{rms}})$ vs $\log(1+\tilde{\kappa}'_{\mathrm{rms}})$: $r = 0.90$ ($R^2 = 0.81$)**; 95% Mahalanobis envelope $M = 2.20$ cleanly bounds held-out strokes |
| **Direction-invariant asymmetric expansion** | $|a| = |w_L - w_R|/(w_L + w_R)$ med `0.114` (`q10–q90`: `0.044–0.237`) | **$a(u)$ vs signed $\tilde{\kappa}(u)$: slope $+0.0072$, $r = +0.133$** ($n = 14{,}357$, invariant under stroke reversal) — ink expands preferentially toward the concave inner side of bends |
| **Nib orientation & rotated-paper shading** | Global pooled unimodal axis `-82.0° ± 35.1°` (swell axis `+10.5°`, $\gamma = 2.2$), `q90` contrast `4.50×` (med `2.11×`) | Empirical width-vs-angle curve is **bimodal** (horizontal sweep swells near `0°..+15°` and steep plume swells near `±75°..85°`, minima at `-60°` and `+50°`), matching closely between Train and Held-out because off-hand penmen rotate the paper between horizontal and vertical motifs |
| **Terminal taper & pressure envelope** | Peak swell position $u_{\mathrm{peak}} = 0.47 \pm 0.30$, swell FWHM `0.59`, entry/exit tip ratios `0.38` / `0.43` | Smooth entry/exit hairline taper (`taper_fraction` `0.07–0.08` med, `0.37–0.47` `q90`) |
| **Loop trains (`n=3` train motifs)** | Eccentricity `0.759` (`aspect 2.07`), `pitch/rx = 1.77`, `growth_decay_step = 0.818` | **Pitch vs radius: $r = 0.74$ ($R^2 = 0.55$, slope `0.89`)**; peak width vs radius $r = 0.31$ |
| **Nested whorls (`n=2` train motifs)** | Eccentricity `0.843` (`aspect 1.96`), **`scale_step = 0.655 ± 0.013`**, `drift_mag/rx = 0.170`, `width_decay = 0.868` | Tight cross-specimen concentricity ratio (`0.643` in Dennis 1896 vs `0.666` in cream-paper swan) |
| **Feather fans (`n=3` train motifs)** | Divergence `8.59°/stroke`, `arch/length = 0.101`, `length_step = 1.15`, `peak_width_u = 0.27` | **Arch vs length $r = 0.42$**, **peak width vs length $r = 0.84$ ($R^2 = 0.71$)** |
| **Crossings (`n=101` train, `38` held-out)** | Train median crossing angle **`65.9°`** (`q10 = 41.7°`); held-out median **`73.8°`**; width contrast med `1.52×` (`q90 = 3.71×`) | Strong avoidance of shallow grazing crossings (`< 30°`) across both splits |

![Corpus Quantitative Constraints and Coupled Motion-Width Laws](../corpus/measurements/constraints_and_correlations.jpg)

---

## 5. Held-Out Motif Validation vs. Unconstrained Spline Fitting

Fitted **strictly on the 12 training motifs**, `offhand_ornamental_v1.style.json` was evaluated on all **5 QC-accepted held-out motifs** (`d1896_loops_wing_inner`, `dbird_fan_upper`, `dbird_sweeps_body`, `eagle_whorl_breast`, `swan_fan_right_wing`) by regenerating each motif from its minimal macro scaffold and comparing against an **unconstrained 4-knot uniform-width cubic spline baseline** (`fit_unconstrained_spline_baseline`):

| Held-Out Motif (`kind`) | Conformance (`Rec` / **`Profile`** / `Unconst`) | Dynamic Contrast (`Rec` / **`Profile`** / `Unconst`) | Nib-Axis $r$ (`Rec` / **`Profile`** / `Unconst`) | Free Params (**`Profile`** vs `Unconst`) |
| :--- | :---: | :---: | :---: | :---: |
| `d1896_loops_wing_inner` (`loop_train`) | `0.967` / **`1.000`** / `0.920` | `2.82×` / **`3.77×`** / `2.33×` | `0.22` / **`0.99`** / `0.00` | **`12`** vs `360` (`30×` smaller) |
| `dbird_fan_upper` (`feather_fan`) | `0.946` / **`1.000`** / `0.906` | `4.80×` / **`3.54×`** / `2.59×` | `0.15` / **`0.77`** / `0.00` | **`12`** vs `952` (`79×` smaller) |
| `dbird_sweeps_body` (`sweep`) | `0.963` / **`1.000`** / `0.888` | `4.01×` / **`5.45×`** / `3.01×` | `0.13` / **`0.59`** / `0.00` | **`594`** vs `1160` (`2.0×` smaller) |
| `eagle_whorl_breast` (`nested_whorl`) | `0.968` / **`1.000`** / `0.888` | `2.70×` / **`3.27×`** / `2.05×` | `0.06` / **`0.99`** / `0.00` | **`12`** vs `666` (`56×` smaller) |
| `swan_fan_right_wing` (`feather_fan`) | `1.000` / **`1.000`** / `0.906` | `6.07×` / **`3.36×`** / `4.58×` | `0.32` / **`0.50`** / `0.00` | **`12`** vs `614` (`51×` smaller) |
| **Mean across 5 held-out motifs** | `0.969` / **`1.000`** / `0.902` | — | `0.18` / **`0.77`** / `0.00` | **`128.4`** vs `750.4` (`5.8×` smaller) |

**Honest strengths & limitations exposed by visual comparison:**
- **Where the profile wins decisively:** On `eagle_whorl_breast`, unconstrained 4-knot splines (`666` params) completely collapse the multi-turn breast spiral while the `12`-parameter profile-constrained whorl recovers crisp concentric nested ovals with realistic hairline-to-shade contrast (`3.27×`). On `dbird_sweeps_body`, profile regeneration outperforms unconstrained splines in raster fidelity (`sIoU = 0.315` vs `0.294`), conformance (`1.000` vs `0.888`), and compactness (`594` vs `1160` params).
- **Honest pixel-overlap trade-off (`sIoU = 0.01–0.08` on 12-param procedural regenerations):** Regenerating an entire cropped motif from a single 12-parameter procedural rule cannot match pixel-by-pixel overlap against multi-layer background strokes (`unconstrained` traces every fragment in place with `360–952` parameters, achieving `sIoU = 0.21–0.52` at the cost of zero nib-axis coupling `r = 0.00` and collapsed spirals). In particular, `d1896_loops_wing_inner` and `dbird_fan_upper` contain overlapping secondary motif layers outside the single primary scaffold. Future work should support multi-rule decomposition within mixed crops and orientation-conditioned bimodal nib models (capturing paper-rotation regimes).

![Held-Out Validation Side-by-Side Comparison](../corpus/profiles/heldout_validation_comparison.jpg)

---

## 6. Cross-Shape Style Transfer Demonstration

To verify that `offhand_ornamental_v1.style.json` captures transferable construction principles — without retracing any bird or hand-placing arbitrary Hobby knots — [`scripts/run_transfer_synthesis.py`](../scripts/run_transfer_synthesis.py) generated **6 geometrically distinct, non-bird compositions** from clean parametric carriers (`s_curve`, `c_arch`, `crescent`, `wave`, `diagonal_flourish`, `spiral_arc`) plus a **3×3 parametric variation matrix** systematically varying `loop_count` (`5, 9, 13`), `sweep_scale` (`0.78, 1.00, 1.24`), and `rotation_deg` (`-24°, 0°, +24°`):

| Transfer Composition | Strokes | Profile Conformance | Passed | Recovered Nib Axis ($r$) | Dynamic Contrast |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `transfer_01_s_curve_ribbon` | `15` | **`1.000`** | `True` | `-84.0°` (`r = 0.69`) | `3.52×` |
| `transfer_02_arch_crest` | `13` | **`1.000`** | `True` | `-80.0°` (`r = 0.30`) | `4.76×` |
| `transfer_03_spiral_medallion` | `21` | **`1.000`** | `True` | `-84.0°` (`r = 0.75`) | `5.64×` |
| `transfer_04_wave_cadence` | `13` | **`1.000`** | `True` | `-84.5°` (`r = 0.84`) | `3.40×` |
| `transfer_05_botanical_spray` | `15` | **`1.000`** | `True` | `-88.5°` (`r = 0.63`) | `4.36×` |
| `transfer_06_spiral_scroll` | `13` | **`1.000`** | `True` | `-83.5°` (`r = 0.83`) | `3.93×` |
| **3×3 Parametric Variation Matrix (9 variants)** | `6–14` | **`1.000` mean** (`9/9 PASS`) | `True` | `nib_r = 0.78–0.88` | `3.1×–4.3×` |

![Cross-Shape Transfer — 6 Geometrically Distinct Shapes](../corpus/synthesis/transfer_novel_shapes_sheet.jpg)

![Parametric Transfer Matrix — Loop Count, Sweep Scale & Rotation](../corpus/synthesis/transfer_parametric_variation_sheet.jpg)

---

## 7. Reproducibility & Minimal Runnable Example

- **Full test suite (`pytest -v`):** **`32/32` passing** (including `tests/test_analysis_and_profiles.py` verifying scale/direction invariance, multi-turn continuous spiral segmentation, profile round-tripping, constraint checking, and synthetic transfer).
- **Minimal runnable example:**
  ```bash
  python examples/generate_from_style_profile.py \
      --profile corpus/profiles/offhand_ornamental_v1.style.json \
      --out-dir tmp/profile_example
  ```
  Generates an editable `.deplume.json` (`17` variable-width Hobby $G^2$ strokes), standalone `.svg` + identity overlay, and passes `check_profile_constraints` with `score = 1.000` (`nib_r = 0.71`, `contrast = 3.04×`, `100%` kinematic envelope inliers).
- **End-to-end corpus scripts:**
  1. `python scripts/run_corpus_recovery.py`
  2. `python scripts/run_corpus_analysis_and_validation.py`
  3. `python scripts/run_transfer_synthesis.py`
