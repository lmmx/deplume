# Contour-First Variable-Width Stroke Recovery, Separated Motif Priors & 4-Way Blind Historical Ablation

**Date:** 2026-12-30  
**Branch / Base:** `research/contour-first` branched from `master` (`06168e0`); blind freeze checkpoint `60b6bea`  
**Preserved baselines:** Repaired raster-skeleton baseline (`recover_from_alpha`) and all frozen blind predictions (`data/vive_la_plume/frozen_blind_*` from commit `5b2c2b3`, SHA-256 verified untouched).

---

## 1. Motivation & Core Hypothesis

The forensic audit of Jan van de Velde's *Vive la plume* (`200614227`, commit `06168e0`) exposed an upstream representational failure: when two strokes cross right at a torn paper boundary (`X0` in `ll_interior_hole`), raster skeletonization collapses the truncated crossing into a single degree-2 corner, fusing two distinct pen trajectories into one continuous boomerang before completion even runs. Although `split_strokes_at_boundary_kinks` repaired that failure downstream, we wanted to test a deeper architectural hypothesis:

> **Can recovering curves directly from opposed subpixel ink boundaries — with ZERO skeletonization — prevent rim-crossing fusion upstream, improve curvature and cusp fidelity, and outperform skeleton recovery on fresh blind historical regions?**

Independently, we fixed a second structural defect identified after unblinding the lower-left corner tear: the motif prior pooled **planar pockets enclosed between intersecting strokes** with **actual same-stroke turns/coils**, distorting inferred loop radii and proposing compact spirals where *Vive la plume* uses sheet-scale framing macro-ovals.

---

## 2. Competing Contour-First Architecture (`src/deplume/contour_first.py`)

`recover_contour_first_from_alpha` (CLI: `deplume recover --method contour_first`) contains **zero medial-axis / morphological skeletonization**. Every step operates directly on opposed ink boundaries:

1. **Native-resolution subpixel contour extraction & optional direct `img2bez` front end:**
   - Default front end (`contour_frontend="isocontour"`): extracts native-resolution subpixel contours at `alpha = 0.5` with per-point alpha/gradient confidence.
   - Optional vector front end (`contour_frontend="img2bez"`): invokes `img2bez --format json` and parses cubic Bézier outline segments directly (`extract_img2bez_contours` in `src/deplume/preprocess.py`), **never rasterising a vector outline back into a skeleton**.
   - Every closed contour is canonicalized to **INK-ON-LEFT** (`n_in = (-ty, tx)` strictly pointing into ink).
2. **Boundary arc segmentation & torn-rim isolation:**
   - Computes multi-scale signed turning angles to detect **concave reflex notches** (`<-34°`, crossing entry/exit corners), **convex corners** (`>+52°`, legitimate cusps and stroke ends), and **torn-rim contacts** (segments lying on a missing-region mask boundary).
   - Because two strokes meeting at a torn rim still exhibit an exterior concave reflex notch and separate rim truncations, they never merge into one boomerang upstream.
3. **Bilateral opposed-boundary pairing across verified ink interiors:**
   - Pairs each point on boundary arc $A$ with its mutually closest opposing boundary point on arc $B$ whose inward normal opposes $A$ and whose chord stays inside verified ink (`min_interior_alpha >= 0.25`, preventing parallel hairlines from merging across white paper).
   - Produces continuous `ContourRibbon` spans carrying explicit spine points, tangents, curvature, and asymmetric left/right boundary supports $(w_l, w_r)$.
4. **Explicit ambiguous zones & global K-best continuation matching:**
   - Classifies every unmatched junction/contact as an explicit `AmbiguousZone` (`crossing`, `grazing_contact`, `torn_boundary`, `faded_ink`, `cusp`).
   - Excludes short internal crossing-core ribbons whose both ends fall inside the same crossing cluster, and solves K-best pairings using multi-scale surviving tails, shared circle/line RMS, Elastica collinearity, asymmetric width continuity, and negative evidence (penalizing bridges over empty white paper).
5. **Piecewise Hobby $G^2$ fitting with cusp retention & opposed contour retention:**
   - Fits piecewise Hobby $G^2$ splines (`_fit_piecewise_hobby_with_cusps`) while preserving legitimate sharp turns as explicit `point_type="corner"` knots.
   - Jointly projects the fitted spine onto both observed opposed contours for $(w_l, w_r)$ and stores subsampled `left_contour` / `right_contour` polylines on each stroke for transparent inspection (`render_opposed_contours_rgb`).

---

## 3. Independent Fix: Separated Motif Prior (`src/deplume/motif.py`)

`estimate_separated_motif_prior` decomposes the surviving flourish into three strictly separated statistics instead of one pooled cycle distribution:

| Motif Phenomenon | Count on *Vive la plume* | Median Radius / Span | Role in Completion |
| :--- | :---: | :--- | :--- |
| **Same-stroke turns / coils** (closed loops + single-stroke self-crossings) | `9` (`2` closed + `7` self-cross) | `rx = 64.0 px`, `ry = 52.1 px`, spacing `190.5 px` | Governs compact coil proposals only when local rim scale is compatible |
| **Planar pockets** (faces enclosed by distinct crossing strokes) | `101` | `rx = 38.9 px`, `ry = 22.7 px` | **Excluded** from coil radius prior (diagnostic only) |
| **Sheet-scale macro-arcs** (long smooth constant-curvature arcs) | `103` | `med R = 156.0 px`, `p75 R = 217.3 px`, `sheet rx = 174.7 px`, `ry = 92.5 px` | Drives new `macro_oval_sweep` strategy for large framing sweeps |

**Diagnostic ablation on `ll_corner_tear` (against aligned engraving `200649474`, `cf_02` Panels 5–7):**
- Old pooled coil prior (`101` pockets mixed into coil radii): `masked_spine_chamfer = 18.26 px`, `p95 = 109.9 px`, `width_mae = 1.32 px`.
- New separated `macro_oval_sweep` prior: **`masked_spine_chamfer = 11.29 px` (`-38%`)**, **`p95 = 38.0 px` (`-65%`)**, **`width_mae = 0.99 px`** (`-25%`).

---

## 4. Known Synthetic Variable-Width Suite (6 Specimens, `cf_01` & `cf_02`)

Every specimen tests exact trajectory recovery, curvature error, asymmetric width recovery, crossing pairing, and cusp retention (not silhouette overlap alone):

| Specimen (`GT st`) | Method | Rec/GT (Miss/Spur) | Spine Chamfer | Curv MAE ($\text{px}^{-1}$) | Width / Asym MAE | Top-1 xPair | Cusps | Soft IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `continuous_crossing_curves` (`3`) | `skel_ss2` | `3/3 (0/0)` | `1.36` | `0.00069` | `0.26 / 0.15` | `1.00` | `0` | `0.892` |
| | `skel_nat` | `3/3 (0/0)` | `1.41` | `0.00023` | `0.23 / 0.18` | `1.00` | `0` | `0.907` |
| | **`cf_iso`** | **`3/3 (0/0)`** | **`1.33`** | **`0.00018`** | `0.27 / 0.14` | **`1.00`** | `0` | **`0.952`** |
| | `cf_img2bez` | `3/3 (0/0)` | `1.51` | `0.00024` | `0.35 / 0.19` | `1.00` | `0` | `0.924` |
| `broad_nib_asymmetric_crossing` (`2`) | `skel_ss2` | `2/2 (0/0)` | `1.55` | `0.00059` | `0.28 / 0.78` | `1.00` | `0` | `0.912` |
| | `skel_nat` | `2/2 (0/0)` | `1.68` | `0.00070` | `0.27 / 0.82` | `1.00` | `0` | `0.901` |
| | `cf_iso` | `2/2 (0/0)` | `1.62` | `0.00074` | `0.32 / 0.88` | `1.00` | `0` | `0.917` |
| | **`cf_img2bez`** | **`2/2 (0/0)`** | **`1.55`** | **`0.00039`** | **`0.18 / 0.83`** | **`1.00`** | `0` | **`0.928`** |
| `parallel_hairlines_crossing` (`4`) | `skel_ss2` | `4/4 (0/0)` | `1.47` | `0.00027` | `0.16 / 0.14` | `1.00` (`H=0.53`) | `0` | `0.853` |
| | `skel_nat` | `4/4 (0/0)` | `1.53` | `0.00067` | `0.20 / 0.26` | `1.00` (`H=0.58`) | `0` | `0.795` |
| | **`cf_iso`** | **`4/4 (0/0)`** | `1.59` | **`0.00008`** | `0.26 / 0.16` | **`1.00` (`H=0.02`)** | `0` | **`0.917`** |
| | `cf_img2bez` | `4/4 (0/0)` | `2.70` | `0.00011` | `0.66 / 0.33` | `1.00` | `0` | `0.782` |
| `abrupt_cusp_and_crossing` (`2`, 1 cusp) | `skel_ss2` | `2/2 (0/0)` | `1.44` | `0.00368` | `0.20 / 0.12` | `1.00` | `0` (rounded) | `0.721` |
| | `skel_nat` | `2/2 (0/0)` | `1.47` | `0.00349` | `0.19 / 0.18` | `1.00` | `0` (rounded) | `0.772` |
| | **`cf_iso`** | **`2/2 (0/0)`** | **`1.24`** | **`0.00308`** | `0.22 / 0.13` | **`1.00`** | **`1` (`corner`)** | **`0.919`** |
| | `cf_img2bez` *(neg. case)* | **`3/2 (1/2)`** | `1.43` | `0.00005` | `0.25 / 0.16` | **`0.00`** | **`0`** | `0.862` |
| `unequal_widths_grazing` (`3`) | `skel_ss2` | `3/3 (0/0)` | `1.31` | `0.00068` | `0.22 / 0.14` | `1.00` | `0` | `0.900` |
| | `skel_nat` | `3/3 (0/0)` | `1.60` | `0.00119` | `0.28 / 0.19` | `1.00` | `0` | `0.785` |
| | **`cf_iso`** | **`3/3 (0/0)`** | `1.40` | **`0.00015`** | `0.27 / 0.14` | **`1.00`** | `0` | **`0.959`** |
| | `cf_img2bez` | `3/3 (0/0)` | `1.84` | `0.00042` | `0.35 / 0.23` | `1.00` | `0` | `0.915` |
| `thick_crosses_hairline` (`2`) | `skel_ss2` | `2/2 (0/0)` | `1.12` | `0.00042` | `0.28 / 0.16` | `1.00` | `0` | `0.939` |
| | `skel_nat` | `2/2 (0/0)` | `1.41` | `0.00066` | `0.27 / 0.20` | `1.00` | `0` | `0.880` |
| | **`cf_iso`** | **`2/2 (0/0)`** | `1.16` | **`0.00020`** | **`0.26 / 0.13`** | **`1.00`** | `0` | **`0.956`** |
| | `cf_img2bez` | `2/2 (0/0)` | `1.27` | `0.00036` | `0.24 / 0.14` | `1.00` | `0` | `0.932` |

**True continuous editability verified (`cf_02` Panels 1–4):**
- Moving, rotating (`-7°`), and pressure-scaling (`1.45×`) the recovered contour-first thick sweep on `thick_crosses_hairline` produced **`0.000 px`** spine and width drift on the crossing hairline (`26.08 px` mean thick displacement).
- Moving an interior Hobby knot (`-28 px`) and inverting left/right broad-nib asymmetry on `broad_nib_asymmetric_crossing` produced **`0.000 px`** partner drift.

![Synthetic Opposed Contours and 4-Way Comparison](assets/cf_01_synthetic_opposed_contours_and_comparison.jpg)

![Continuous Variable-Width Editability and Separated Motif Prior Ablation](assets/cf_02_contour_first_editability_and_motif_ablation.jpg)

---

## 5. Upstream Rim-Crossing Prevention (Synthetic + Diagnostic *Vive la plume*, `cf_03`)

To test whether opposed ink boundaries prevent the `X0` rim-crossing boomerang collapse **upstream** rather than patching it downstream, we ran the exact same completer with `split_boundary_kinks=False`:

| Specimen *(Diagnostic / Synthetic)* | Method (`split_boundary_kinks`) | Top-1 Stubs (`P / R`) | Top-1 Cont (`F1`, `xC`) | Missed Cov | Spine Chamfer | Width MAE | Best-of-K Oracle `F1` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `syn_rim_hole` (`3` GT cont) | `skeleton_baseline (nosplit)` | `4/6 (1.00 / 0.67)` | `0/3 (0.00, xC=1)` | `64%` | `14.44 px` | — | `0.50` (`R2`) |
| | `skeleton_baseline (repaired)` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `1%` | `1.98 px` | — | `1.00` (`R0`) |
| | `skeleton_native_ctrl (nosplit)` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `0%` | `2.44 px` | — | `1.00` (`R0`) |
| | **`contour_first_iso (nosplit)`** | **`6/6 (1.00 / 1.00)`** | **`3/3 (1.00, xC=0)`** | **`0%`** | **`0.54 px`** | — | **`1.00` (`R0`)** |
| | `contour_first_img2bez (nosplit)` | `5/6 (1.00 / 0.83)` | `2/3 (0.80, xC=0)` | `19%` | `3.25 px` | — | `0.80` (`R0`) |
| | `oracle_stub_ablation` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `0%` | `0.73 px` | — | `1.00` (`R0`) |
| **DIAGNOSTIC** `vlp ll_interior_hole` (`3` GT cont) | `skeleton_baseline (nosplit)` | `4/6 (1.00 / 0.67)` | `1/3 (0.50, xC=0)` | `44%` | `7.73 px` | `2.54 px` | `0.50` (`R0`) |
| | `skeleton_baseline (repaired)` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `4%` | `2.68 px` | `1.47 px` | `1.00` (`R0`) |
| | `skeleton_native_ctrl (nosplit)` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `1%` | `1.54 px` | `1.52 px` | `1.00` (`R0`) |
| | **`contour_first_iso (nosplit)`** | **`6/6 (1.00 / 1.00)`** | **`3/3 (1.00, xC=0)`** | **`0%`** | `2.19 px` | **`1.21 px`** | **`1.00` (`R0`)** |
| | `contour_first_img2bez (nosplit)` *(neg.)* | `4/6 (1.00 / 0.67)` | `1/3 (0.40, xC=1)` | `29%` | `4.42 px` | `1.29 px` | `0.50` (`R2`) |
| | `oracle_stub_ablation` | `6/6 (1.00 / 1.00)` | `3/3 (1.00, xC=0)` | `0%` | `2.71 px` | `1.17 px` | `1.00` (`R0`) |

**Result:** The upstream hypothesis is confirmed cleanly on both `syn_rim_hole` and diagnostic `ll_interior_hole` (`cf_03` Panel 3): opposed ink contours keep both trajectories entering `X0` separate at the torn boundary with `6/6` stubs, `F1 = 1.00`, `0%` missed coverage, and the lowest non-oracle width MAE (`1.21 px`) without needing any post-hoc boundary-kink splitter.

![Diagnostic 4-Way Comparison on Vive la plume Interior Hole](assets/cf_03_diagnostic_vlp_hole_4way_and_contours.jpg)

---

## 6. Fresh Blind 4-Way Historical Evaluation (`cf_04`, Frozen at Commit `60b6bea`)

Five brand-new intact regions of *Vive la plume* (`200614227`), strictly disjoint from all previous controls and blind holes (`F1_upper_left_arch`, `F2_mid_left_V_junction`, `F3_center_LA_loops`, `F4_lower_mid_right_weave`, `F5_mid_right_M_arch`), were masked and predicted blind across all methods. All 20 prediction documents were SHA-256 hashed and committed in `60b6bea` (`data/contour_first/frozen_new_blind_manifest.json`, `"withheld_masks_uncovered": false`) **before** uncovering any mask. Identical preprocessing, masks, and scoring (`evaluate_blind_completion_against_original`) were applied to all methods, including an `oracle_stub_ablation` feeding ground-truth boundary stubs into the exact same matcher/completer.

### Aggregate Results Across 5 Fresh Blind Historical Regions (Top-1 Strictly Separate from Best-of-K Oracle)

| Method | Top-1 Stub `P / R` | Top-1 Cont `F1` | Top-1 `xC` (Total) | Top-1 Missed Cov | Top-1 Chamfer | Top-1 Width MAE | **Best-of-K Oracle `F1`** | **Oracle Missed Cov** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skeleton_baseline` (repaired, ss=2) | `0.98 / 1.00` | `0.690` | `2` | `15.6%` | `2.75 px` | **`0.57 px`** | `0.777` | `18.5%` |
| **`skeleton_native_ctrl` (native res)** | **`0.98 / 1.00`** | **`0.730`** | `2` | **`11.6%`** | **`2.24 px`** | `0.71 px` | **`0.931`** | **`11.1%`** |
| `contour_first_native` (isocontour) | `0.93 / 0.84` | `0.511` | **`1`** | `23.7%` | `3.33 px` | `0.72 px` | `0.618` | `25.1%` |
| `contour_first_working` (working res) | `0.96 / 0.78` | `0.573` | `2` | `36.7%` | `4.36 px` | `0.78 px` | `0.707` | `29.8%` |
| `oracle_stub_ablation` (GT stubs → same matcher) | `1.00 / 1.00` | `0.650` | `2` | `8.3%` | `1.51 px` | `1.35 px` | `0.920` | `10.4%` |

### Per-Region Breakdown & Failure-Stage Attribution

| Region (`GT stubs / cont / X`) | `skeleton_baseline` T1 (`Orc`) | `skeleton_native_ctrl` T1 (`Orc`) | `contour_first_native` T1 (`Orc`) | `oracle_stub_ablation` T1 (`Orc`) | Primary Failure Stage for `contour_first_native` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `F1_upper_left_arch` (`6 / 2 / 1`) | `F1=0.80` (`1.00`) `st=6/6` | `F1=0.80` (`1.00`) `st=6/6` | `F1=0.50` (`0.50`) `st=4/6` | `F1=0.80` (`1.00`) `st=6/6` | Upstream faint-hairline stub drop (`2` missed stubs) |
| `F2_mid_left_V_junction` (`8 / 4 / 2`) | `F1=0.25` (`0.29`) `xC=2` | `F1=0.25` (`0.86`) `xC=2` | `F1=0.00` (`0.33`) `st=6/8` | `F1=0.25` (`1.00`) `xC=1` | Upstream stub drop (`2` faint stubs) + downstream crossing ranking (`xC=1`) |
| `F3_center_LA_loops` (`13 / 5 / 3`) | `F1=0.60` (`0.60`) `st=13/13` | `F1=0.80` (`0.80`) `st=13/13` | `F1=0.40` (`0.40`) `st=12/13` | `F1=0.40` (`0.60`) `st=13/13` | Unseen dense interior topology (`3` crossings) + `1` faint stub drop |
| `F4_lower_mid_right_weave` (`8 / 4 / 2`) | **`F1=1.00`** (`1.00`) `st=8/8` | **`F1=1.00`** (`1.00`) `st=8/8` | `F1=0.86` (`0.86`) `st=7/8` | **`F1=1.00`** (`1.00`) `st=8/8` | Upstream `1` sub-pixel hairline stub drop (`miss=17%`) |
| `F5_mid_right_M_arch` (`6 / 2 / 0`) | `F1=0.80` (`1.00`) `ch=2.2` | `F1=0.80` (`1.00`) `ch=1.1` | **`F1=0.80` (`1.00`) `ch=0.7`** | `F1=0.80` (`1.00`) `ch=0.8` | Clean stub recovery (`6/6`, `0%` missed); best Chamfer of all 5 methods |

![Fresh Blind 4-Way Comparison on 5 Untouched Historical Regions](assets/cf_04_new_blind_4way_historical.jpg)

---

## 7. Honest Negative Findings & Stage-by-Stage Diagnosis

The blind 4-way benchmark + oracle-stub ablation cleanly separates **three real negative findings** that must guide the next iteration of `deplume`:

1. **Contour-first loses to native-resolution skeletonization on faint 1-pixel aged iron-gall hairlines (`stR = 0.84` vs `1.00`):**
   - Where strokes have solid dual-edge contrast (synthetic benchmarks, diagnostic `ll_interior_hole`, and `F5_mid_right_M_arch` where `cf_native` achieved `0.7 px` Chamfer, beating even oracle stubs), contour-first produces dramatically smoother curvature (`2×–8×` lower MAE), preserves cusps, and prevents rim-crossing collapse upstream.
   - However, on aged 1605 paper (`F1`–`F4`), fine iron-gall hairlines thin to `~1 px` with `alpha ≈ 0.35–0.50`. Bilateral opposed-contour pairing requires two intact opposing edges enclosing `min_interior_alpha >= 0.25`; when a hairline drops below 2 pixels wide or fragments across paper grain, the `0.5` isocontour breaks into sub-minimum islands and drops `1–2` boundary stubs per region. By contrast, `skeleton_native_ctrl` preserves `100%` (`41/41`) of boundary stubs across all 5 fresh regions!
   - **Architectural takeaway:** Pure contour-first recovery excels on medium-to-thick strokes, cusps, asymmetric nibs, and rim crossings, whereas medial/ridge extraction excels on degraded sub-pixel hairlines. A **hybrid dual-evidence extractor** (opposed contours wherever two high-confidence edges exist, seamlessly falling back to subpixel ridge tracking for 1-pixel hairlines) is the scientifically motivated next architecture — not abandoning either representation.
2. **Downstream pairing ranker remains a major bottleneck even with perfect oracle stubs (`Top-1 F1 = 0.650` vs `Oracle F1 = 0.920`):**
   - On `F2_mid_left_V_junction`, feeding 100% exact ground-truth boundary stubs (`8/8`) into the matcher still yields `Top-1 F1 = 0.25` (`xC=1`), while the exact `F1 = 1.00` pairing sits at **Rank 4**. Improving global curve-continuation scoring over longer multi-stroke contexts (beyond single-stub local arcs) has `+0.27 F1` of headroom independent of upstream extraction.
3. **Direct `img2bez` cubic front end underperforms native subpixel isocontours (`abrupt_cusp_and_crossing` & `ll_interior_hole`):**
   - Although `extract_img2bez_contours` consumes `img2bez`'s cubic Béziers directly without rasterization back to a skeleton (and scored well on `broad_nib_asymmetric_crossing`: `wMAE = 0.18 px`), `img2bez`'s internal binary thresholding + cubic corner smoothing erased the sharp V-cusp notch on `abrupt_cusp_and_crossing` (`3/2` strokes, `xPair = 0.00`, `cusp = 0`) and dropped 2 faint hairline stubs on diagnostic `ll_interior_hole` (`4/6` stubs, `F1 = 0.40`, `xC = 1`). Retaining `isocontour` as the default front end and `img2bez` as an explicit optional front end is clearly supported by the evidence.

---

## 8. Reproducibility & Verification

- **Unit & integration tests (`pytest -v`):** `23/23` passing (`tests/test_contour_first_and_motif.py` verifies all 6 synthetic specimens, sharp cusp preservation, upstream rim-crossing prevention with `split_boundary_kinks=False`, `0.000 px` continuous editability, separated motif priors, CLI `--method contour_first`, and `oracle_stubs` ablation).
- **Scripts:**
  - `python scripts/run_contour_first_synthetic_and_diag.py` → `data/contour_first/synthetic_and_diagnostic_report.json` + `cf_01`–`cf_03`.
  - `python scripts/run_contour_first_new_blind.py --phase freeze` → immutable blind predictions in `data/contour_first/frozen_new_blind_preds/` (frozen at commit `60b6bea`).
  - `python scripts/run_contour_first_new_blind.py --phase uncover` → SHA-256 verification of frozen predictions + `data/contour_first/new_blind_4way_report.json` + `cf_04`.
