# Historical Blind Reconstruction Experiment: Jan van de Velde's *Vive la plume* (1605)

**Date:** 2026-12-30  
**Target specimen:** Jan van de Velde (I), *Ontwerp van een schrijfvoorbeeld: Vive la plume* (1605), *Spieghel der schrijfkonste*  
**Frozen blind checkpoint:** commit `5b2c2b360f23d613ca5b6e7cd21dd8dcf2dd020d`  
**Protocol:** Blind geometric & inverse-procedural completion of the torn lower-left corner and adjacent paper hole using the 1605 pen drawing alone, cryptographically frozen and pushed **before** downloading or inspecting the 1605 engraving. No image-generation models and no manual tracing of the withheld region were used at any stage.

---

## 1. Provenance & Museum Imagery

Both primary sources are Public Domain (CC0 1.0 Universal) holdings of the Rijksmuseum, Amsterdam, retrieved at maximum native IIIF resolution (`full/max/0/default.jpg`). Multi-megabyte raw files are stored locally under gitignored `data/raw/`; standardized 2048px progressive 4:4:4 archival JPEGs are committed under `journal/assets/`, and full provenance + SHA-256 digests are recorded in [`data/vive_la_plume/provenance.json`](../data/vive_la_plume/provenance.json).

| Role | Persistent URI | Object / Plate Ref | Creator & Date | Native IIIF Resolution | SHA-256 (Raw Max JPEG) | Download Timestamp (UTC) |
| --- | --- | --- | --- | --- | --- | --- |
| Original pen drawing | `https://id.rijksmuseum.nl/200614227` | `RP-P-1896-A-19245-7(V)` | Jan van de Velde (I), 1605 | `6710 × 4314` (3.32 MB) | `9d28a75785d39f03a073930427590a996ad6786c39ee301e3bc2f40ff17a1233` | `2026-12-30T16:43:45Z` (Phase 1 — Blind) |
| Engraving after drawing | `https://id.rijksmuseum.nl/200649474` | Plate `20` (*Spieghel der schrijfkonste*) | Jan van de Velde (I) / Simon Frisius, 1605 | `4028 × 2856` (1.88 MB) | `eb35d2c4e4c867de2eee9d273501934c5019c419e7c3d95639cb7ffbfa1922b3` | `2026-12-30T16:59:22Z` (Phase 2 — After commit `5b2c2b3`) |

### Strict Blind Protocol Enforcement

1. **Phase 1 (Blind):** Downloaded only `200614227`, ran surviving-ink recovery, self-crossing continuous-coil IPM, 4 blind-masking controls on intact regions, and inferred 4 competing completion hypotheses for the two missing lower-left regions (`ll_corner_tear` and `ll_interior_hole`). Wrote `data/vive_la_plume/frozen_blind_predictions.deplume.json` (SHA-256 `4deec1849963884146f51b3d440557ee47e6c994eb3929c7a044f658e27ab203`), `data/vive_la_plume/frozen_blind_manifest.json`, and `data/vive_la_plume/frozen_renders/*.jpg`, then committed and pushed commit `5b2c2b360f23d613ca5b6e7cd21dd8dcf2dd020d` (`engraving_consulted: false`).
2. **Phase 2 (Unblinded):** Downloaded `200649474` after `5b2c2b3` was pushed, cryptographically verified that `frozen_blind_predictions.deplume.json` matched its frozen SHA-256 digest (`frozen_sha256_verified: true`), registered the engraving **strictly on surviving ink outside the missing regions**, and scored all 4 frozen hypotheses without modifying a single prediction.

---

## 2. Reusable `deplume` Extensions

Rather than crafting a one-off script for *Vive la plume*, all new capability was implemented as reusable modules in `src/deplume/`:

1. **Self-Crossing Continuous-Coil IPM (`src/deplume/coils.py`, `ContinuousCoilRule` in `src/deplume/schema.py`):**
   - `detect_self_crossing_turns` detects exact polyline self-intersections along a single continuous stroke and fits rotated ellipses to each interior self-crossing loop turn, overcoming the limitation of closed-loop-only IPM.
   - `detect_planar_oval_cycles` constructs the planar arrangement of all recovered spines via Shapely `unary_union` + `polygonize` and identifies elliptical cycles formed by interwoven multi-stroke flourishes (e.g., nested ovals and crossing figure-eight weaves).
   - `infer_continuous_coils` groups rhythmic loop turns into editable `ContinuousCoilRule` objects (`carrier_knots`, `turns`, `spacing`, `rx_start`/`rx_end`, `ry_start`/`ry_end`, `tilt_deg`, `pressure`, `sweep_scale`).
2. **Ambiguity-Preserving Blind Missing-Region Completion (`src/deplume/complete.py`, CLI `deplume complete`):**
   - `extract_boundary_stubs` detects every stroke terminating on a `MissingRegionSpec` polygon boundary and estimates outward tangent, local signed curvature, width, and width slope over a configurable lookback window.
   - `estimate_surviving_motif_stats` summarizes surviving loop eccentricity, major/minor radii, tilt, and spacing from intact strokes/rules.
   - `complete_missing_regions` solves exact minimum-cost stub pairings (Hungarian / minimum-weight matching with tangent alignment, co-circularity, curvature sign, width continuity, and motif-scale penalties) and emits **multiple competing `CompletionHypothesis` objects** with softmax posterior probabilities and normalized Shannon entropy (`H`):
     - **H1 (`procedural_oval_loop`):** Pairs stubs across interior gaps with Hobby $G^2$ bridges and bridges same-side corner stubs with surviving-aspect sweeping oval arcs; tapers open stubs smoothly along surviving curvature.
     - **H2 (`procedural_coil_continuation`):** Extends the surviving motif rhythm into open missing corners using an editable `ContinuousCoilRule` seeded from surviving stub tangents, widths, and motif radii.
     - **H3 (`alt_pairing` / returning scroll):** Forces an alternative second-best stub pairing (excluding the top pairing edge) and closes unpaired corner stubs with returning spiral scrolls.
     - **H4 (`spline_extrapolation` baseline):** Minimal-bending Hobby $G^2$ / cubic spline extrapolation with no procedural motif prior — retained explicitly as a quantitative benchmark.
   - `evaluate_blind_completion_against_original` scores any hypothesis strictly inside the withheld polygon on masked spine Chamfer (mean & p95), masked boundary distance (`BD`), masked IoU / soft-IoU, masked width MAE, loop count inside the mask, and continuation pairing topology accuracy.
3. **Protected-Group Non-Destructive Editing (`protected_groups` & `target_groups` in `src/deplume/procedural.py` and `deplume vary --target-groups`):**
   - Allows locking designated stroke groups (e.g., `["lettering"]`) so parametric edits to `loop_count`, `spacing`, `sweep_scale`, `rotation_deg`, or `pressure_scale` deform only targeted flourish groups with mathematically guaranteed `0.000000 px` drift on protected strokes.

---

## 3. Quantitative Blind-Masking Controls (Intact Regions of Drawing + Synthetic Coil)

Before touching the actual torn corner's engraving, we masked **three intact regions of the 1605 drawing** (mirror upper-left corner, lower-center interwoven oval loops, and lower-right flourish near the `Velde.` signature) plus **one synthetic self-crossing continuous coil**, ran `deplume`'s recovery + completion blindly on the masked ink, and scored procedural recovery against the simpler minimal-bending spline extrapolation baseline (`H4`).

![Blind Masking Controls](assets/vlp_01_blind_controls.jpg)

| Blind Control Region | Method | Spine Chamfer (px) | Mean BD (px) | Spine p95 (px) | Width MAE (px) | Loops (Pred / GT) | Topology Acc | Entropy `H` |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Control 1:** Upper-left intact corner (`9` stubs) | Best Procedural (`H2` coil) | **14.39** | **13.57** | **43.31** | 1.22 | 8 / 1 *(over-pred)* | 100% | 0.834 |
| | `H1` Procedural Oval | 16.67 | 18.35 | 85.28 | 1.32 | 0 / 1 | 100% | |
| | `H4` Spline Baseline | 16.72 | 19.26 | 85.56 | **1.14** | 0 / 1 | 100% | |
| **Control 2:** Lower-center oval weave (`17` stubs) | Best Procedural (`H2` coil) | **9.26** | **9.04** | **31.33** | 1.12 | **4 / 7** | 85.7% | 0.792 |
| | `H4` Spline Baseline | 10.80 | 11.53 | 38.08 | **1.05** | 0 / 7 | 85.7% | |
| **Control 3:** Lower-right flourish (`15` stubs) | Best Procedural (`H2` coil) | **11.28** | **10.85** | **44.11** | 0.80 | **3 / 3** | 100% | 0.969 |
| | `H4` Spline Baseline | 12.46 | 12.73 | 54.03 | **0.75** | 1 / 3 | 100% | |
| **Control 4:** Synthetic coil gap (right 2.5 turns) | Procedural (`H1`/`H2`) | **12.00** | **11.57** | **29.13** | 0.70 | 0 / 2* | — | 0.980 |
| | `H4` Spline Baseline | 43.97 | 83.18 | 186.86 | **0.18** | 0 / 2 | — | |

*\*In Control 4, only 1 stub crosses the vertical cut boundary, so pairing count is 0 and the procedural continuation stays tightly inside the coil envelope (`12.00 px` Chamfer vs `43.97 px` for spline extrapolation, a **3.7× geometric improvement**).*

### Control Takeaways (Including Honest Failure Modes)

- **Geometric error:** Procedural recovery beat minimal-bending spline extrapolation on masked spine Chamfer and mean boundary distance in **all 4 blind controls** (4/4).
- **Loop survival:** Procedural completion recovered `3/3` loops in Control 3 and `4/7` loops in Control 2 where spline extrapolation recovered only `1/3` and `0/7`.
- **Honest negative finding in Control 1:** In the open upper-left corner (`ctrl_1_upper_left_corner`), `H2` reduced geometric Chamfer from `16.72 px` to `14.39 px` **by over-predicting `8` small loops where the original had only `1` broad sweeping oval**. This control immediately warned us before unblinding that a compact helical coil can score artificially well on Chamfer inside a sparse open corner while misrepresenting a wide sweeping single loop — an exact precursor to what happened in the unblinded *Vive la plume* comparison below.

---

## 4. Surviving Recovery & Frozen Blind Predictions on *Vive la plume* (1605)

On the `1600 × 1029` working grid extracted from `200614227` (with the torn corner and interior paper hole masked out during recovery), `deplume` recovered:

- **104 surviving strokes**: `35` automatically grouped as protected `lettering` (`VIVE LA PLUME.` and `Velde.`) and `69` as `flourish`.
- **218 crossings**, of which `10` are explicitly flagged ambiguous (posterior entropy preserved).
- **Surviving silhouette fidelity:** `IoU = 0.593`, mean boundary distance `BD = 2.104 px` against adaptive-extracted iron-gall ink (noting hairline faintness and sepia paper bleed).
- **Continuous-coil IPM on surviving ink:** `2` closed simple loops, **`7` self-crossing continuous loop turns**, **`101` planar oval cycles** across the interwoven flourish, and **`11` inferred `ContinuousCoilRule`s**.
- **Boundary stubs around missing regions:** `15` surviving stroke ends (`7` around `ll_corner_tear`, `8` around `ll_interior_hole`).
- **Frozen hypothesis posterior (`H = 0.8715`, high genuine ambiguity):**
  - `H1` Procedural Oval-Loop Continuation: `p = 0.428` (`4` pairings, `7` open tapered sweeps)
  - `H2` Procedural Continuous-Coil Continuation: `p = 0.293` (`4` pairings + 3-turn editable coil in open corner)
  - `H4` Minimal-Bending Spline Extrapolation (Baseline): `p = 0.230` (`4` pairings + tangent-following fades)
  - `H3` Alternative Pairing & Returning Scroll: `p = 0.049` (alternate upper-left pairing `stub_006 ↔ stub_001` + returning corner scrolls)

![Frozen Blind Predictions](assets/vlp_02_frozen_blind_predictions.jpg)

---

## 5. Unblinded Comparison Against Engraving `200649474`

After committing and pushing commit `5b2c2b3`, we downloaded Simon Frisius's 1605 engraving (`https://id.rijksmuseum.nl/200649474`) and aligned it to the pen drawing **strictly via surviving ink outside the two missing regions** (multi-scale Powell affine optimization on Gaussian-blurred surviving ink).

### Surviving-Ink Registration & Engraving Transfer Baseline

- **Surviving ink NCC:** `0.9482`
- **Surviving drawing vs. aligned engraving discrepancy:** `BD mean = 1.057 px` (`p95 = 1.837 px`), `IoU = 0.603`.
- This `~1.06 px` baseline confirms remarkably faithful plate transfer between van de Velde's drawing and Frisius's copperplate, while also quantifying the systematic transfer differences: Frisius's burin cuts crisper, slightly heavier hairlines and regularizes pressure swells compared to van de Velde's iron-gall quill, and the bound printed plate introduces slight page curvature near the left gutter.

### Quantitative Scores of Frozen Hypotheses vs. Aligned Engraving

![Unblinded Comparison vs Engraving](assets/vlp_03_unblinded_comparison_vs_engraving.jpg)

#### A. Interior Paper Hole (`ll_interior_hole`, high-correspondence gap)

| Frozen Hypothesis | Frozen `p` | Spine Chamfer (px) | Mean BD (px) | Spine p95 (px) | Width MAE (px) | Topology Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **H1:** Procedural Oval-Loop | **0.428** | **8.14** | **9.73** | **44.02** | 2.73 | **75.0%** |
| **H2:** Procedural Continuous-Coil | 0.293 | **8.14** | **9.73** | **44.02** | 2.73 | **75.0%** |
| **H4:** Spline Baseline | 0.230 | **8.14** | **9.73** | **44.02** | 2.73 | **75.0%** |
| **H3:** Alt Pairing & Scroll | 0.049 | 11.49 | 11.46 | 50.59 | **2.72** | **75.0%** |

- **Visual & topological verdict:** Panel 8 (red frozen `H1` overlay on engraving) shows that the bold descending diagonal stem of the calligraphic `V` (`stub_003 ↔ stub_011`) and the crossing horizontal arcs (`stub_010 ↔ stub_014`, `stub_013 ↔ stub_008`) align cleanly across the interior hole. The residual `8.14 px` Chamfer comes primarily from two unpaired horizontal stubs (`stub_002`, `stub_007`) entering the right rim of the hole that continue across to join the left-side oval sweep in the engraving.

#### B. Torn Lower-Left Outer Corner (`ll_corner_tear`, open-ended extrapolation)

| Frozen Hypothesis | Frozen `p` | Spine Chamfer (px) | Mean BD (px) | Spine p95 (px) | Width MAE (px) | Loops (Pred / GT) | Topology Acc |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **H1:** Procedural Oval-Loop | **0.428** | 23.42 | 27.33 | 125.38 | 1.60 | 1 / 2 | 75.0% |
| **H2:** Procedural Continuous-Coil *(falsified visually)* | 0.293 | **15.19** | **11.13** | **80.43** | **1.49** | 3 / 2 | 75.0% |
| **H4:** Spline Baseline | 0.230 | 23.42 | 27.33 | 125.38 | 1.60 | 1 / 2 | 75.0% |
| **H3:** Alt Pairing & Scroll *(falsified visually)* | 0.049 | 25.37 | 20.21 | 84.67 | 1.62 | 4 / 2 | 75.0% |

### Honest Assessment: What Matched, What Failed, and Why Chamfer Alone Is Misleading

1. **What `H1` got right:** In Panel 8, `H1`'s frozen upper-to-mid-left sweeping arc (`stub_004 ↔ stub_006`) tracks the engraving's actual outer-left descending flourish arc remarkably closely across the upper two-thirds of the torn corner, and its top-ranked pairing topology (`75%`) beat `H3`'s alternative pairing inside the interior hole.
2. **Where `H1` and `H4` fell short (missed grand outer-corner closure):** In the engraving, van de Velde's composition closes the lower-left flourish with **two sweeping nested macro-ovals**: (a) the two mid-left horizontal arcs sweep far left to close a wide eye-loop near the left border, and (b) the bold descending `V` stem continues down-left past the oval and swings upward into a long outer hairline tail hugging the left margin. Because `H1` and `H4` tapered the unpaired lower stubs (`stub_009`, `stub_012`, `stub_005`) shortly inside the tear rather than extrapolating a full sheet-scale macro-oval closure, they left the far-left lower margin empty (`23.42 px` Chamfer, `p95 = 125.38 px`).
3. **Falsified hypothesis `H2` (why numeric Chamfer alone deceives!):** Numerically, `H2` achieved the lowest Chamfer (`15.19 px`) and lowest boundary distance (`11.13 px`) in `ll_corner_tear` — yet **visual comparison against Panel 7 falsifies `H2`'s 3-turn helical spring**. Frisius's engraving shows wide, open, sweeping nested ovals matching the upper-left corner's scale, *not* a compact 3-loop helical coil. `H2` won on Chamfer solely because putting ink loops into the empty lower-left corner shortened nearest-neighbor distances to the engraving's far-left sweep! This is a textbook validation of our project's core principle: **do not judge flourish reconstruction by distance/overlap numbers alone, and never collapse an ambiguous open corner into a single "certain" reconstruction.**
4. **Falsified hypothesis `H3`:** Although `H3`'s alternate upper-left pairing (`stub_006 ↔ stub_001`) reached slightly further left toward the engraving's outer margin, its tight returning scrolls (`4` small loops) over-curled and worsened interior-hole alignment (`11.49 px` vs `8.14 px`).

---

## 6. Non-Destructive Editability: Varying Reconstructed Loop Count & Sweep Without Deforming Lettering

To verify that the recovered representation is genuinely editable rather than a static trace, we locked `protected_groups = ["lettering"]` (all 35 recovered strokes of `VIVE LA PLUME.` and `Velde.`) and varied the reconstructed lower-left flourish (`target_groups = ["inferred_completion"]`) across loop count (`2`, `3`, `5`), spacing (`0.75`), sweep scale (`0.88×`, `1.24×`), and pressure scale (`1.40×`).

![Non-Destructive Flourish Editing with Protected Lettering](assets/vlp_04_editable_flourish_protected_lettering.jpg)

| Variant | Protected Lettering Strokes | Max Lettering Spine Drift (px) | Max Lettering Width Drift (px) | Zero Deformation Verified |
| --- | ---: | ---: | ---: | :---: |
| **A.** Baseline (`3` loops, `1.0×` sweep) | 35 | `0.000000` | `0.000000` | Pass |
| **B.** Loop Count (`5` loops, lettering locked) | 35 | `0.000000` | `0.000000` | Pass |
| **C.** Sweep & Pressure (`1.24×` sweep, `1.40×` pressure) | 35 | `0.000000` | `0.000000` | Pass |
| **D.** Compact (`2` loops, `0.75` spacing, `0.88×` sweep) | 35 | `0.000000` | `0.000000` | Pass |

Every edit cleanly regenerated the lower-left flourish's continuous loops, taper, and pressure modulation while leaving all 35 lettering strokes bit-for-bit invariant.

---

## 7. Limitations & Next Engineering Directions

1. **Macro-scale sheet symmetry vs. local coil priors:** In open corner tears where 5+ stubs enter an unbounded margin, local motif statistics (median oval radius `~30–60 px` from tight central weaves) underestimate the **sheet-scale outer frame ovals** (`200–350 px` span) that anchor Baroque writing-master title pages. Adding a **global symmetry & macro-oval prior** (inferring large outer framing ovals from the surviving upper-left / lower-right corners) is the single highest-leverage improvement for corner extrapolation.
2. **Distinguishing wide nested ovals from compact helical coils:** Both `ctrl_1` and the unblinded *Vive la plume* corner show that `H2` currently instantiates a compact multi-turn coil even when local stubs belong to broad sweeping ovals. Conditioning coil-vs-oval hypothesis selection on **local stub curvature radius** ($R = 1/|\kappa|$) rather than global median oval radius would prevent small coils from spawning on large-radius corner sweeps.
3. **Hairline continuity across faint iron-gall ink & paper grain:** Several very faint hairlines in `200614227` fragment into shorter strokes near the interior hole (`stub_002`, `stub_007`), leaving unpaired stubs that actually bridge across the hole in `200649474`. Multi-scale ridge-orientation tracking (Frangi / steerable filters) prior to medial-axis extraction would reduce fragmentation on weathered historical manuscripts.
4. **Automatic lettering vs. flourish separation:** Currently lettering strokes are partitioned by a spatial/stroke-density bounding predicate (`group="lettering"`). A learned or geometric classifier based on baseline alignment, x-height consistency, and local curvature regularity would generalize lettering protection to arbitrary title pages without bounding boxes.

---

## 8. Reproducibility

```bash
# Verify automated test suite (15 tests covering coils, blind completion, protected lettering, CLI)
pytest -v

# Re-run Phase 1 blind controls & predictions (do NOT overwrite frozen_blind_predictions.deplume.json if preserving freeze!)
python scripts/run_vlp_blind_experiment.py --repo-root .

# Re-run Phase 2 unblinded verification & comparison against engraving 200649474
python scripts/run_vlp_unblinded_comparison.py --repo-root .
```
