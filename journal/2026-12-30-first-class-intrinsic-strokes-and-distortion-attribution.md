# Research Journal — First-Class Intrinsic Strokes, Distortion Attribution & Original-Ink Calibration

**Date:** 2026-12-30  
**Branch:** `research/reference-corpus`  
**Preceding checkpoint:** `fd35f22`

---

## 1. Diagnosis & Attribution: Separating Three Independent Sources of Distortion

An audit of `fd35f22` identified two persistent visual defects:
1. **Wobbly turnarounds and transition kinks** in the transferred loop trains (`transfer_v2_parametric_matrix.png`, especially at `N=11`).
2. **A flattened D-shaped upper belly and heavy hairlines** on the lowest loop (`L1`) of Hero 2 (`d1896_loops_wing_outer`), compared to the sleek, tapered crescents and whisper-thin returns of the original Dennis 1896 specimen.

Holding the intrinsic trajectory and width model **fixed** (`N=11` loop train from `offhand_ornamental_v2.style.json`), Experiment 1 (`corpus/fits/diagnostic_attribution/exp1_direct_vs_hobby_attribution.png`) and Experiment 2 (`corpus/fits/diagnostic_attribution/exp2_first_class_export_verified.png`) cleanly isolated **three independent root causes**:

| Source of Distortion | Exact Quantitative Evidence (Before Fix) | Root Cause | Implemented Fix | Verified Result (After Fix) |
|---|---|---|---|---|
| **A. Lossy Export Conversion** (`compact_eval_to_document`) | On `N=11`: spine `pos_max = 5.22 px`, `tan_p95 = 14.43°`, `tan_max = 38.04°`; jagged sawtooth `κ(u)` spikes with spurious inflections; width `max_err = 1.94 px` | Converted intrinsic curves to point-only Hobby knots (stopping at `≤ 0.4 px` position only, discarding intrinsic tangents & curvature) and capped `width_profile` at 96 samples regardless of loop count | First-class `IntrinsicSpineSpec` + `ContinuousWidthSpec` on `StrokeSpec`; direct high-res integration + curvature-aware adaptive cubic SVG export (`_fit_curve_curvature_aware`) with verified bounds (`verify_stroke_export_bounds`) | On same `N=11`: spine `pos_max = 0.052 px`, `tan_max = 0.67°`; left/right edges `pos_max = 0.046 / 0.058 px`, `tan_max = 0.84°`; width error `0.000 px` |
| **B. Compact Waveform Oscillation** (4-harmonic Fourier-log) | Direct pre-export curvature profile had **3 peaks per loop cycle** (`c_3 = -1.71`), creating a spurious negative bump (`κ = -0.055 1/px`) flanked by two dead-flat `κ = 0` spots inside every diagonal bridge | Unconstrained 4-harmonic log-Fourier basis overfit a 3rd harmonic inside the transition bridge | Strictly 2-peak wrapped von Mises loop waveform (`eval_von_mises_loop_waveform`, `fit_von_mises_loop_train_to_spine`): two turnaround peaks + broad arch lobe + clean bridge baseline | **Strictly 2 peaks per cycle** (zero bridge bump); improved Hero 2 compact tangent MAE (`11.35°` vs. `11.87°`) with exact `8/8` loops and crossing order |
| **C. Hero 2 Spine Overshoot & Thickened Recovery Widths** | Earlier `K=64` fit overshot L1's upper ink edge by `~3.5 px` (creating the D-belly); fitting widths to the thickened raster recovery inflated `w_hair` to `2.04 px` and allowed `nib_exponent = 0.904 < 1` (sharp cliff into crescent) | Early stopping on global RMS masked local L1 overshoot; raster recovery widened hairlines ~2× and shifted crescent symmetry | Tightened signed-log curvature fit (`K=80`, `RMS=0.54 px`, `max=1.48 px`, `min_knot_sep=0.006`); added PSF-invariant optical ink-mass opposed contour measurement (`measure_opposed_ink_widths_along_spine`) directly on the original Dennis 1896 grayscale crop; enforced `min_nib_exponent >= 1.8` + `asym_swell_bias` | **Original-ink width fit `R² = 0.9685`**, `w_mae = 0.234 px`, `w_hair = 0.93 px`, `asym_swell_bias = +0.45`; 3.5× zoom confirms L1 D-belly completely gone with delicate hairlines and gradual crescent taper |

---

## 2. Library Architecture: First-Class Editable Intrinsic Stroke Geometry

All generic geometry, evaluation, opposed-contour measurement, editing, and curvature-aware export operators remain strictly inside `src/deplume/` (zero corpus-specific constants, verified by automated leakage test):

- **`src/deplume/schema.py`**: Added `IntrinsicSpineSpec` (`kind in {"bspline_kappa", "compact_whorl", "compact_loop_train"}`, supporting `wave_kind="von_mises"` and legacy `"fourier_log"`) and `ContinuousWidthSpec` (with `kappa_release_pow` and `asym_swell_bias`) as optional first-class fields on `StrokeSpec` while preserving 100% backward compatibility with legacy Hobby `knots` documents.
- **`src/deplume/intrinsic_eval.py`**: Leaf evaluator (`eval_von_mises_loop_waveform`, `evaluate_intrinsic_spine_spec`, `evaluate_continuous_width_spec`) that integrates all three intrinsic spine kinds at turn-proportional adaptive density and evaluates continuous asymmetric half-widths directly on the full spine grid with zero global 96-sample cap.
- **`src/deplume/stroke.py`**: Added curvature-aware adaptive cubic exporter `_fit_curve_curvature_aware` enforcing simultaneous bounds on position (`≤ 0.06 px`), tangent (`≤ 1.0°`), and relative curvature (`≤ 0.14`) with automatic pre-splitting at `48°` turning intervals, wired directly into `_sample_spine_widths_and_derivs` and `expand_stroke`, plus `verify_stroke_export_bounds(stroke, pen)` reporting exact max/p95 position, tangent, and curvature errors on spine, left edge, and right edge.
- **`src/deplume/procedural.py`**: Updated `edit_stroke` (adding `scale`) and `apply_variation` to transform first-class `intrinsic_spine` (`x0, y0, theta0_rad, scale`) and rotate `continuous_width.theta_shade_deg` directly without any Hobby conversion.
- **`src/deplume/intrinsic_curve.py`**: Added PSF-invariant optical ink-mass opposed contour measurement (`measure_opposed_ink_widths_along_spine`), upgraded `fit_width_profile_separately` to optimize directly against measured opposed ink contours (`wl_target`, `wr_target`, `valid_mask`, `min_nib_exponent`, `asym_swell_bias`), and made `intrinsic_curve_to_stroke_spec` / `intrinsic_curve_to_document` produce first-class intrinsic documents by default.
- **`src/deplume/intrinsic_families.py`**: Added `fit_von_mises_loop_train_to_spine` and first-class constructors `compact_whorl_to_document` and `compact_loop_train_to_document`.

---

## 3. Hero 2 (`d1896_loops_wing_outer`) Calibration Against Original Opposed Ink Contours

Visual inspection at 3.5× zoom (`corpus/fits/hero_calibration/hero_02c_3x_zoom_quality.png` and `corpus/fits/diagnostic_attribution/exp4c_hero2_exact_mass.png`) independently verifies the unweighted constant-width spine and the variable-width silhouette against the original Dennis 1896 crop (`corpus/sources/dennis_1896_swan_flourish_img7876.jpeg`):

- **Unweighted Spine (`K=80`, signed-log `k0=25.0`)**: `RMS = 0.54 px`, `max = 1.48 px`, `end_err = 0.03 px`, `Tan MAE = 1.75°`, `Δθ err = 0.00°`, exact `8/8` loops (`mean_loop_center_err = 0.53 px`, `mean_orient_err = 0.31°`, `mean_pitch_err = 0.46 px`, `mean_bridge_pos_rms = 0.41 px`).
- **Original Opposed Ink-Mass Width Fit (`n = 526` valid non-crossing samples)**:
  - `R² = 0.9685`, `w_mae = 0.234 px`, `wl_mae = 0.338 px`, `wr_mae = 0.323 px`.
  - `w_hair = 0.93 px` (vs. `2.04 px` previously from thickened recovery), `theta_shade_deg = -178.0°`, `nib_exponent = 5.94`, `asym_swell_bias = +0.45` (clean outward arch swell with crisp inner oval cavities).
- **Verified First-Class Curvature-Aware Export Bounds**:
  - Spine: `132 cubics`, `pos_max = 0.055 px`, `tan_max = 0.93°` (`p95 = 0.37°`).
  - Left edge: `139 cubics`, `pos_max = 0.063 px`, `tan_max = 1.23°` (`p95 = 0.46°`).
  - Right edge: `143 cubics`, `pos_max = 0.060 px`, `tan_max = 1.20°` (`p95 = 0.43°`).

---

## 4. Equal-Scale 5-, 8-, and 11-Loop Transfer & Editable Synthesis

With both export distortion and waveform oscillation eliminated, `corpus/profiles/offhand_ornamental_v2.style.json` was regenerated with the strictly 2-peak wrapped von Mises waveform and original-ink width calibration, and `scripts/run_v2_intrinsic_transfer.py` synthesized all transfer outputs as first-class editable intrinsic documents:

| Equal-Scale Transfer Variant | Canvas (1:1 Physical Scale) | Spine Export Bound (`pos_max` / `tan_max`) | Edge Export Bound (`pos_max`) | Exported Spine Cubics | Visual 3× Zoom Audit |
|---|---|---|---|---|---|
| **N = 5 (Straight Carrier)** | `355 × 205 px` | `0.0385 px` / `0.67°` | `0.0567 px` | `88` | Zero wobble, silky sweeping bridges & tapered crescents |
| **N = 8 (Arched Carrier)** | `502 × 270 px` | `0.0510 px` / `0.63°` | `0.0747 px` | `130` | Continuous arch flow, crescents track crest cleanly |
| **N = 11 (S-Curved Carrier)** | `709 × 211 px` | `0.0561 px` / `0.58°` | `0.0721 px` | `187` | Smooth S-inflection across all 11 loops, zero turn kinks |

Visual artifacts produced and inspected:
- `corpus/fits/diagnostic_attribution/exp1_direct_vs_hobby_attribution.png` — Holding model fixed: direct integration vs. legacy Hobby/96-sample export.
- `corpus/fits/diagnostic_attribution/exp2_first_class_export_verified.png` — First-class curvature-aware cubic export eliminating Hobby sawtooth and 96-sample width lag.
- `corpus/fits/diagnostic_attribution/exp4c_hero2_exact_mass.png` — Hero 2 optical ink-mass opposed contour calibration (3.5× zoom + opposed half-width plots).
- `corpus/fits/diagnostic_attribution/exp5_von_mises_vs_fourier_loop_waveform.png` — Strictly 2-peak wrapped von Mises vs. legacy 4-harmonic Fourier waveform (3× zooms).
- `corpus/fits/hero_calibration/hero_02c_3x_zoom_quality.png` — Hero 2 3.5× zoom: Original vs. Constant-Width Spine vs. Thickened Recovery vs. First-Class Original-Ink Silhouette.
- `corpus/transfer/transfer_v2_loops_5_8_11_equal_scale.png` — Equal per-loop physical scale comparison (N=5, 8, 11) with 3× magnified zooms and verified export bounds.
- `corpus/transfer/transfer_v2_new_shapes.png` & `corpus/transfer/transfer_v2_parametric_matrix.png` — Six non-bird transfer compositions and 3×3 parametric matrix (all first-class editable intrinsic strokes).
- `examples/generate_from_intrinsic_profile.py` — Minimal runnable example generating a first-class editable 10-loop arched garland (`examples/output/arched_garland_10.deplume.json` & `.svg`, verified `spine pos_max = 0.0557 px`, `tan_max = 0.66°`).

---

## 5. Verification & Tests

Full test suite (`.venv/bin/pytest -v`): **40/40 tests passing**, including:
- First-class `IntrinsicSpineSpec` + `ContinuousWidthSpec` JSON round-trip, `edit_stroke` (`dx, dy, rotate_deg, scale, pressure_scale`), SVG export (`fill-rule="nonzero"`), and strict `verify_stroke_export_bounds` assertions on `N=11`.
- Strictly 2-peak wrapped von Mises cycle check and exact `2π` per-loop turning invariance across `N=5, 8, 11` (zero cumulative heading drift).
- Optical ink-mass conservation test of `measure_opposed_ink_widths_along_spine` under `σ = 0.75 px` Gaussian PSF blur (`MAE < 0.35 px` + asymmetry preservation).
- Legacy Hobby documents, sharp cusps (`abrupt_cusp_and_crossing`), self-crossings, and zero corpus-token leakage into `src/deplume/`.
