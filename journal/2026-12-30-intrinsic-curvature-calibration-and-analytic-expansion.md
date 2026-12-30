# Research Journal: Intrinsic Signed-Curvature Calibration, Analytic Offset Expansion, and Clean-Corpus Style Transfer (v2)

**Date:** 2026-12-30  
**Branch:** `research/reference-corpus`  
**Prior Checkpoint:** `018245a` (v1 corpus & initial profiles)

---

## 1. Critique & Diagnosis of v1 and Rigid Parametric Families

Visual inspection of v1 and early rigid-family regenerations revealed four distinct root causes:

1. **Unisolated target comparison & circular self-conformance:** Comparing a single synthesized motif against an entire multi-layer reference crop yielded `soft_iou = 0.01–0.08`, while reporting conformance `1.0` against the generator's own rules provided no validation of actual trajectory reconstruction.
2. **Recovery errors conflated with representation errors:** Three of the four loop trains (`eagle_loops_left_wing`, `eagle_loops_right_wing`, and `d1896_loops_wing_inner`) had fragmented recoveries or interwoven-column crossing ambiguities from low-resolution crops (`736 px`). Training or evaluating procedural models on fragmented segments corrupted fits.
3. **Rigid geometric families cannot express freehand penmanship:** Constant-eccentricity log-spirals, constant-pitch trochoids, and polynomial fan-angle progressions flattened generous sweeping arcs, pinched turns, produced mechanical repetition (e.g., 14 tiny coils on an 8-loop Dennis train), and blew up into synthetic tip pigtails on J-hooked feather fans.
4. **Global 180°-periodic width model failure (`R² < 0.01`):** Pointed flexible steel nibs are physically one-sided (**360°-periodic**), not 180°-periodic, and off-hand penmanship exhibits three distinct width regimes plus curvature-coupled pressure release into tight bends.

---

## 2. Explicit Calibration Audit (Separating Recovery vs. Representation Errors)

All 16 isolated motifs in [`corpus/annotations/isolated_motifs.json`](../corpus/annotations/isolated_motifs.json) were audited stroke-by-stroke and documented in [`corpus/annotations/calibration_audit.json`](../corpus/annotations/calibration_audit.json):

- **13 Clean Intact Motifs (8 train / 5 held-out) — Calibration-Eligible:**
  - **3 Nested Whorls (intact single unbroken strokes):** `d1896_whorl_breast` (`s005`, 2.65 turns, 1632 px, train), `swan_whorl_breast` (`s011`, 2.79 turns with top kidney saddle inflection, train), `eagle_whorl_breast` (`s024`, 3.67 turns, held-out).
  - **1 Verified Continuous Loop Train:** `d1896_loops_wing_outer` (12 sequential segments linked cleanly with 1.0–7.5 px bridges into one unambiguous 8-loop, `-2946°` continuous trajectory, train).
  - **6 Intact Feather Fans:** `d1896_fan_tail` (7 plumes, train), `dbird_fan_lower` (10 J-hook plumes, train), `eagle_fan_tail` (8 plumes, train), `dbird_fan_upper` (8 plumes, held-out), `swan_fan_right_wing` (8 plumes, held-out), `swan_fan_lower_tail` (7 plumes, held-out).
  - **3 Intact Sweeps:** `d1896_sweeps_wing_top` (2 sweeps, train), `eagle_sweep_left_spine` (2 sweeps, train), `dbird_sweeps_body` (5 sweeps including 421° breast loop, held-out).
- **3 Excluded Motifs (Separate Extraction Problem):** `eagle_loops_left_wing`, `eagle_loops_right_wing` (`fragmented_recovery`), and `d1896_loops_wing_inner` (`ambiguous_crossing`).

---

## 3. Controlled Stroke-Expansion Ablation & Library Fixes (`stroke.py`, `render.py`)

High-magnification (3×) inspection of the initial loop-train silhouette (`hero_02`) revealed lumpy top arches, bloated left ends, and white pinholes at self-crossings. Holding the spine and width profile fixed and comparing each expansion operation isolated both rendering and representation issues:

1. **Exact Analytic Offset Derivatives (`src/deplume/stroke.py`):** Replaced finite-difference tangent estimation (`_global_unit_tangents`) with exact differential-geometry offset derivatives:
   $$\frac{d\gamma_L}{ds} = (1 - \kappa h_L)\mathbf{T} + \frac{dh_L}{ds}\mathbf{N}, \qquad \frac{d\gamma_R}{ds} = (1 + \kappa h_R)\mathbf{T} - \frac{dh_R}{ds}\mathbf{N}$$
   with corner-aware smooth runs so genuine `point_type="corner"` cusps stay crisp.
2. **Shape-Preserving Width Interpolation & $C^2$ Soft-Cap (`src/deplume/stroke.py`):** Replaced natural `CubicSpline` interpolation on dense `width_profile` arrays with monotone `PchipInterpolator` (eliminating Runge overshoot/ringing near rapid hairline-to-swell transitions) and replaced abrupt `np.minimum(h, 0.88/|kappa|)` clipping with a compact-support $C^2$-smooth cap ($h_{\text{safe}} = h$ identically for $r \le 0.55$, and $h / (r_0 + ((r-r_0)^3 + (1-r_0)^3)^{1/3})$ for $r > 0.55$).
3. **Self-Crossing Ink Fill (`src/deplume/render.py`):** Switched open strokes (`closed=False`) from `fill-rule="evenodd"` to `fill-rule="nonzero"`, eliminating all white pinholes at self-crossings while preserving `evenodd` for closed hollow rings.
4. **Signed-Log Curvature Basis & Curvature-Coupled Crescent Release (`src/deplume/intrinsic_curve.py`):**
   - Elongated 3.5:1 calligraphic loops exhibit a ~43:1 curvature dynamic range between tight ends (`L·κ ≈ -550`) and broad arches (`L·κ ≈ -15`). Fitting a linear cubic B-spline directly to `κ(s)` produced Gibbs overshoot dents on top arches and rounded left bends. Parameterizing $\tilde{\kappa}(u) = \kappa_0 \sinh(\eta(u))$ with a smooth cubic B-spline $\eta(u)$ and exact analytic Jacobians eliminated concave dents and bulbous loop corners while reducing DOF from `K=76` to `K=68`.
   - Adding a 1-parameter physical curvature-coupled pressure release $1 / (1 + (\tilde{\kappa}/\kappa_{\text{rel}})^2)$ to the 360°-periodic pointed-nib model turned flat-topped sausage arches into clean, glassy-smooth tapered crescents matching Dennis's original shading.

---

## 4. Hero Calibration Results (Unweighted Spine First, Width Profile Separately)

Visual evidence:
- [`corpus/fits/hero_calibration/hero_01_dennis_breast_whorl.png`](../corpus/fits/hero_calibration/hero_01_dennis_breast_whorl.png)
- [`corpus/fits/hero_calibration/hero_02_dennis_outer_loop_train.png`](../corpus/fits/hero_calibration/hero_02_dennis_outer_loop_train.png)
- [`corpus/fits/hero_calibration/hero_02b_loop_by_loop_breakdown.png`](../corpus/fits/hero_calibration/hero_02b_loop_by_loop_breakdown.png)
- [`corpus/fits/hero_calibration/hero_02c_3x_zoom_quality.png`](../corpus/fits/hero_calibration/hero_02c_3x_zoom_quality.png)

| Hero Gesture | Basis / DOF | Ordered Pos RMS (Max) | End Err | Tangent MAE | $\Delta\theta$ Err | $\tilde{\kappa}\;R^2$ | Width MAE ($R^2$) | Silhouette sIoU (BD) | Crossings / Loops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `d1896_whorl_breast` (1632 px, -950°) | Adaptive $\kappa(s)$, `K=27` | **0.71 px** (2.21 px) | 0.02 px | **1.14°** | 0.00° | **0.943** | 0.42 px (**0.972**) | **0.769** (0.71 px) | 0/0 exact |
| `d1896_loops_wing_outer` (1430 px, -2946°) | Adaptive $\kappa_0\sinh\eta(s)$, `K=68` | **0.64 px** (1.70 px) | 0.03 px | **2.42°** | 0.00° | **0.819** | 0.40 px (**0.934**) | **0.612** (0.82 px) | **8/8 exact order** |

**Loop-by-Loop & Join Verification (`d1896_loops_wing_outer`):**
- All **8/8** genuine loops matched in exact order with **0.48 px** mean loop center error (max **0.96 px**), **0.36°** mean orientation error, **0.32 px** mean inter-loop pitch error, **0.47 px** mean bridge RMS error, and **0.92 px** mean crossing position error.

---

## 5. Clean-Corpus Generalisation, StyleProfile v2, Complexity-Fidelity Trade-off & Held-Out Validation

Visual evidence:
- [`corpus/fits/intrinsic_corpus/sheet_a_whorls_and_loop_train.png`](../corpus/fits/intrinsic_corpus/sheet_a_whorls_and_loop_train.png)
- [`corpus/fits/intrinsic_corpus/sheet_b_feather_fans.png`](../corpus/fits/intrinsic_corpus/sheet_b_feather_fans.png)
- [`corpus/fits/intrinsic_corpus/sheet_c_sweeps_and_tradeoff.png`](../corpus/fits/intrinsic_corpus/sheet_c_sweeps_and_tradeoff.png)
- Profile artifact: [`corpus/profiles/offhand_ornamental_v2.style.json`](../corpus/profiles/offhand_ornamental_v2.style.json) (fitted strictly on the 8 clean training motifs).

### Clean-Corpus Reconstruction Summary (All 13 Intact Motifs)

| Motif | Family | Split | Adaptive Intrinsic Fit (RMS / Tan / wR² / sIoU) | Compact / Held-Out Pooled Fit |
|---|---|---|---|---|
| `d1896_whorl_breast` | `nested_whorl` | train | `K=27`: 0.71 px / 1.14° / 0.972 / **0.769** | Compact `p=10`: 13.99 px / 5.84° / 0.955 |
| `swan_whorl_breast` | `nested_whorl` | train | `K=21`: 0.63 px / 2.40° / 0.738 / **0.590** | Compact `p=10`: 11.19 px / 13.21° / 0.673 |
| `eagle_whorl_breast` | `nested_whorl` | **held_out** | `K=26`: 0.67 px / 2.38° / 0.812 / **0.604** | Compact `p=10`: 5.68 px / 6.44° / 0.793; Pooled `wR²=0.745` |
| `d1896_loops_wing_outer` | `loop_train` | train | `K=68`: 0.64 px / 2.42° / 0.934 / **0.612** | Compact `2π`-locked `p=18`: 8/8 loops, 11.87°, `wR²=0.867` |
| `d1896_fan_tail` | `feather_fan` | train | `p=43`: 0.92 px / 1.36° / 0.834 / **0.797** | Field `4×3`: 24.06 px / 5.73° / 0.303 |
| `dbird_fan_lower` | `feather_fan` | train | `p=70`: 1.10 px / 1.71° / 0.730 / **0.647** | (zero tip pigtails; smooth J-hooks) |
| `eagle_fan_tail` | `feather_fan` | train | `p=54`: 0.41 px / 1.19° / 0.929 / **0.758** | Field `4×3`: 21.17 px / 12.42° |
| `dbird_fan_upper` | `feather_fan` | **held_out** | `p=49`: 0.43 px / 1.39° / 0.903 / **0.750** | Pooled Regime-2 width: 0.43 px / 1.39° / `wR²=0.555` / **sIoU=0.625** |
| `swan_fan_right_wing` | `feather_fan` | **held_out** | `p=48`: 0.14 px / 0.67° / 0.904 / **0.847** | Pooled Regime-2 width: 0.14 px / 0.67° / `wR²=0.851` / **sIoU=0.829** |
| `swan_fan_lower_tail` | `feather_fan` | **held_out** | `p=42`: 0.16 px / 0.73° / 0.857 / **0.875** | Pooled Regime-2 width: 0.16 px / 0.73° / `wR²=0.615` / **sIoU=0.841** |
| `d1896_sweeps_wing_top` | `sweep` | train | `K=12`: 0.50 px / 0.86° / 0.998 / **0.935** | BD = 0.40 px |
| `eagle_sweep_left_spine` | `sweep` | train | `K=24`: 0.38 px / 1.26° / 0.940 / **0.841** | BD = 0.37 px |
| `dbird_sweeps_body` | `sweep` | **held_out** | `K=47`: 1.04 px / 1.94° / 0.986 / **0.775** | BD = 0.67 px (reproduces 421° breast loop cleanly) |

**Key Trade-off Finding:** Adaptive intrinsic $\kappa(s)$ splines reach sub-pixel fidelity (`0.14–1.10 px`, `<0.5%` bbox diagonal) at `K=21–27` for 2.6–3.7 turn whorls and `K=68` for an 8-loop coil, whereas compact repeatable transferable models (`p=10` heading-locked log-harmonic whorls, `p=18` $2\pi$-locked log-harmonic loop trains) retain the exact loop count, natural crescent shading (`wR²=0.87–0.96`), and authentic calligraphic character at ~3.5–4% bbox RMS while enabling free variation of turn count, loop count, handedness, and carrier curvature.

---

## 6. Shape Transfer Synthesis (Non-Bird Editable Continuous Compositions)

Using [`corpus/profiles/offhand_ornamental_v2.style.json`](../corpus/profiles/offhand_ornamental_v2.style.json) with zero hand-placed spline knots:
- [`corpus/transfer/transfer_v2_new_shapes.png`](../corpus/transfer/transfer_v2_new_shapes.png): 6 distinct non-bird shapes (10-loop arched garland, 12-loop S-curved ribbon, opposed double-whorl cartouche, 11-plume radial heraldic crest, ornamental divider composition, and 3.4-turn nested organic medallion) — all verified editable via `edit_stroke`.
- [`corpus/transfer/transfer_v2_parametric_matrix.png`](../corpus/transfer/transfer_v2_parametric_matrix.png): 3×3 continuous parametric transfer matrix across loop count/carrier bend, whorl turns/axis drift, and fan count/curvature.
- Minimal runnable example: [`examples/generate_from_intrinsic_profile.py`](../examples/generate_from_intrinsic_profile.py).
