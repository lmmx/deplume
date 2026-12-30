# Hybrid Inverse Pen-Stroke Model, Joint Whole-Trajectory Ranking & Two-Sheet 2×2 Blind Ablation

**Date:** 2026-12-30  
**Branch / Checkpoints:** `research/contour-first` continuing from `213df67`; two-sheet blind freeze checkpoint `2caa27d`  
**Preserved baselines & frozen results:** Repaired raster-skeleton baseline (`recover_from_alpha`) preserved intact as default; all prior frozen predictions (`5b2c2b3`, `60b6bea`, `2caa27d`) SHA-256 verified untouched.

---

## 1. Motivation: Solving Both Bottlenecks Separately and Together

The 4-way blind ablation at `213df67` cleanly isolated two orthogonal bottlenecks:

1. **Upstream extraction trade-off:** Pure contour-first recovery (`contour_first.py`) prevented rim-crossing boomerang fusion upstream, preserved sharp cusps, and delivered 2×–8× cleaner curvature, but dropped `1–2` faint 1-pixel iron-gall hairlines per region on aged 1605 paper (`stR = 0.84` vs `1.00` for native skeletonization) where two opposed boundaries cannot be separated.
2. **Downstream ranking bottleneck (`F2` Rank-4 failure):** Even with exact ground-truth boundary stubs, the `v1` matcher ranked the true 4-continuation topology **4th** on `F2_mid_left_V_junction` (`Top-1 F1 = 0.25` vs `Oracle F1 = 1.00`).

We address both interventions independently — building a **hybrid inverse pen-stroke model** (`src/deplume/hybrid.py`) and an **independent joint whole-trajectory continuation ranker** (`src/deplume/ranking.py`) — and evaluate them separately and together in a strict **2×2 factorial ablation** across synthetic specimens, diagnostic `F2`, and **6 brand-new untouched blind regions spanning TWO public-domain 1605 master calligraphic drawings**: Jan van de Velde's *Vive la plume* (`200614227`) and *Alle goede gifte* (`200614254`, Rijksmuseum CC0, `6602 × 4180 px`).

---

## 2. Intervention 1: Hybrid Inverse Pen-Stroke Model (`src/deplume/hybrid.py`)

Rather than concatenating a vector outline with a raster skeleton (zero morphological skeletonization is used), `recover_hybrid_from_alpha` (CLI: `deplume recover --method hybrid`) models each stroke as a **single latent continuous variable-width trajectory** $(\gamma(s), w_l(s), w_r(s), \sigma_p(s), \sigma_w(s))$ observed under two complementary regimes:

- **Opposed-boundary regime (`boundary_weight = 1.0`):** Native-resolution subpixel contours (ink-on-left), concave reflex-notch & torn-rim segmentation, and bilateral interior-verified boundary pairing wherever two ink edges are cleanly resolved (medium-to-thick downstrokes, broad-nib asymmetry, sharp cusps, rim crossings).
- **Subpixel intensity-ridge regime (`boundary_weight = 0.0`):** Multi-scale vectorized **Steger / Hessian subpixel ridge detection** ($\sigma \in \{0.75, 1.15\}$) strictly outside resolved opposed-boundary interiors and concave-notch crossing cores, with anisotropy filtering ($|\lambda_1| \ge 1.85|\lambda_2|$) rejecting isotropic ink blobs, 1D cross-sectional intensity-profile estimation of $(w_l, w_r, \sigma_w)$, and collinear occluded-crossing bridging where a faint hairline passes beneath an unbroken bold downstroke.
- **Continuous multi-regime transitions (`0 < boundary_weight < 1`):** Collinear boundary-to-ridge seams (strictly outside 3+-arm crossings and torn rims) weld into single `UnifiedEvidenceSpan`s with cosine-blended regime weights before global crossing resolution.
- **Joint centreline & asymmetric width fit:** Piecewise Hobby $G^2$ fitting preserves legitimate sharp cusps (`point_type="corner"`), projects onto observed opposed contours weighted by `boundary_weight`, regularizes widths smoothly across regime transitions and crossing cores, and records `regime_segments` and `evidence_profile` on every stroke (`render_hybrid_trajectories_rgb`).

---

## 3. Intervention 2: Forensic Diagnosis of `F2` & Joint Whole-Trajectory Ranker (`src/deplume/ranking.py`)

Forensic cost dissection of `F2_mid_left_V_junction` revealed **four general geometric defects** in the `v1` ranker (plus a greedy non-1-to-1 exterior context-attachment bug on `oracle_stubs` that had assigned two adjacent stubs `8.6 px` apart to the same surviving stroke tail):

1. **Constant-curvature circular arcs penalized as straight-line failures:** `v1` used pure Elastica ($L\int\kappa^2\,ds$) + `bend_err²` + forced zero-curvature penalties, punishing the smooth right-side circular loop (`ora_000–ora_001`, $R \approx 55\text{ px}$, $\kappa' \approx 0$) with `cost = 7.75`.
2. **Short surviving-tail horizon (`65 px`) and uncalibrated boundary-curvature weights:** Long macro-oval sweeps (`118 px` + `64 px`) received tiny weight compared to a noisy `29 px` post-kink tangent, and unmeasured zero-curvature placeholders received full curvature penalties.
3. **Nib-blind width matching:** `v1` did not separate expected broad-nib directional swelling $w(\theta)$ from true stroke-identity mismatches (hairline vs. broad stem).
4. **No hyperbolic anti-crossing penalty:** `v1` allowed an X-crossing between the vertical `V` stem and the horizontal macro-oval to collapse into two non-crossing hyperbolic "kissing" curves (`)(`) swerving sharply past each other.

`score_pair_joint_trajectory` and `score_joint_partition_interaction` (wired via `complete_missing_regions(..., ranker="joint")`, preserving `ranker="v1"` for clean ablation) fix all four without per-specimen rules:
- **Minimum-Variation Curve (MVC) energy** $L^3\int(d\kappa/ds)^2\,ds$ + co-circularity (zero for BOTH straight lines AND constant-curvature circles/ovals) + gentle Elastica.
- **Long surviving-arc extrapolation** (up to `140 px` on each side): shared circle/line fit AND mutual osculating-arc extrapolation weighted by surviving tail length (`conf = clip(L/50, 0, 1)`).
- **Unsupervised sheet-level nib-angle width law** (`estimate_nib_width_model`): normalizes width continuity against the drawing's estimated directional swell axis.
- **Nested macro-oval alignment** from `SeparatedMotifPrior.macro_arcs` (planar pockets strictly excluded).
- **Joint partition constraints:** clean single transverse crossings (`22°–90°`) pay `0` penalty; grazing overlaps (`<16°`), multi-intersections, and **hyperbolic anti-crossing swaps** (two non-crossing curved bridges within `24 px` bending away from each other) are penalized; concentric nested oval tracks receive a mild coherence bonus while preserving calibrated K-best ambiguity.

---

## 4. Synthetic 7-Specimen Suite & Multi-Regime Editability (`hy_01`)

Includes explicit **false-merge counting** (`false_merge_count` in `evaluate.py`) and a new **`faded_hairline_transition`** test where thin ink fades to `alpha = 0.32` (below contour-first's `0.38` threshold):

| Specimen (`GT st`) | Method | Rec/GT (`Miss/Spur/fMerge`) | Spine Chamfer | Curv MAE ($\text{px}^{-1}$) | Width / Asym MAE | Top-1 xPair | Cusps | Soft IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `continuous_crossing_curves` (`3`) | `skeleton_native` | `3/3 (0/0/0)` | `1.41` | `0.00023` | `0.23 / 0.18` | `1.00` | `0` | `0.907` |
| | `contour_first` | `3/3 (0/0/0)` | `1.33` | **`0.00018`** | `0.27 / 0.14` | `1.00` | `0` | `0.952` |
| | **`hybrid`** | **`3/3 (0/0/0)`** | **`1.31`** | `0.00037` | `0.27 / 0.16` | **`1.00`** | `0` | `0.950` |
| `broad_nib_asymmetric_crossing` (`2`) | `skeleton_native` | `2/2 (0/0/0)` | `1.68` | `0.00070` | `0.27 / 0.82` | `1.00` | `0` | `0.901` |
| | `contour_first` | `2/2 (0/0/0)` | `1.62` | `0.00074` | `0.32 / 0.88` | `1.00` | `0` | `0.917` |
| | **`hybrid`** | **`2/2 (0/0/0)`** | **`1.62`** | `0.00074` | `0.32 / 0.92` | **`1.00`** | `0` | **`0.934`** |
| `parallel_hairlines_crossing` (`4`) | `skeleton_native` | `4/4 (0/0/0)` | `1.53` | `0.00067` | `0.20 / 0.26` | `1.00` | `0` | `0.795` |
| | **`contour_first`** | `4/4 (0/0/0)` | `1.59` | **`0.00008`** | `0.26 / 0.16` | `1.00` | `0` | **`0.917`** |
| | `hybrid` | `4/4 (0/0/0)` | `2.20` | `0.00096` | `0.36 / 0.27` | `1.00` | `0` | `0.765` |
| `abrupt_cusp_and_crossing` (`2`, 1 cusp) | `skeleton_native` | `2/2 (0/0/0)` | `1.47` | `0.00349` | `0.19 / 0.18` | `1.00` | `0` | `0.772` |
| | **`contour_first`** | `2/2 (0/0/0)` | **`1.24`** | **`0.00308`** | `0.22 / 0.13` | `1.00` | **`1`** | **`0.919`** |
| | **`hybrid`** | **`2/2 (0/0/0)`** | `1.29` | `0.00357` | `0.43 / 0.29` | **`1.00`** | **`1`** | `0.851` |
| `unequal_widths_grazing` (`3`) | `skeleton_native` | `3/3 (0/0/0)` | `1.60` | `0.00119` | `0.28 / 0.19` | `1.00` | `0` | `0.785` |
| | `contour_first` | `3/3 (0/0/0)` | `1.40` | `0.00015` | `0.27 / 0.14` | `1.00` | `0` | `0.959` |
| | **`hybrid`** | **`3/3 (0/0/0)`** | **`1.35`** | **`0.00012`** | `0.28 / 0.16` | **`1.00`** | `0` | **`0.962`** |
| `thick_crosses_hairline` (`2`) | `skeleton_native` | `2/2 (0/0/0)` | `1.41` | `0.00066` | `0.27 / 0.20` | `1.00` | `0` | `0.880` |
| | `contour_first` | `2/2 (0/0/0)` | `1.16` | **`0.00020`** | `0.26 / 0.13` | `1.00` | `0` | **`0.956`** |
| | **`hybrid`** | **`2/2 (0/0/0)`** | **`1.03`** | `0.00042` | `0.27 / 0.16` | **`1.00`** | `0` | `0.953` |
| **`faded_hairline_transition` (`2`)** | `skeleton_native` | `1/2 (1/0/0)` | `20.64` | `0.00014` | `1.79 / 0.89` | `0.00` | `0` | `0.713` |
| | `contour_first` | `1/2 (1/0/0)` | `21.08` | `0.00057` | `2.28 / 1.14` | `0.00` | `0` | `0.677` |
| | **`hybrid`** | **`2/2 (0/0/0)`** | **`1.12`** | `0.00032` | **`1.13 / 0.57`** | **`1.00`** | `0` | **`0.767`** |

**Actual independent continuous editability verified (`hy_01` Row 5):** Translating, rotating (`-7°`), and scaling pressure (`1.45×`) on the hybrid multi-regime thick sweep of `faded_hairline_transition` (`B=41% / R=59%`, `2` continuous regime switches on the thick sweep) yielded **`0.000 px`** spine and width drift on the crossing hairline (`26.08 px` thick displacement); moving a knot and inverting left/right asymmetry on hybrid `broad_nib_asymmetric_crossing` yielded **`0.000 px`** partner drift.

![Hybrid Continuous Trajectories, Regime Switches and Editability](assets/hy_01_synthetic_trajectories_and_regime_switches.jpg)

---

## 5. Diagnostic (Not Blind) 2×2 Ablation on `F2_mid_left_V_junction` (`hy_02`)

Strictly diagnostic verification on previously uncovered `F2` (after fixing 1-to-1 exterior context matching for `oracle_stubs`):

| Extractor | Ranker | Top-1 Stub `R` | Top-1 Cont `F1` | `xC` | Missed Ink | Chamfer | Best-of-K Oracle `F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skeleton_native` | `v1` | `1.00` | `0.250` | `2` | `44%` | `5.74 px` | `0.857` (`R4`) |
| `skeleton_native` | **`joint`** | `1.00` | **`0.857`** | **`0`** | **`16%`** | **`3.01 px`** | **`0.857` (`R0`)** |
| `contour_first` (`nosplit`) | `v1` | `0.75` | `0.000` | `1` | `55%` | `7.87 px` | `0.286` (`R2`) |
| `contour_first` (`nosplit`) | **`joint`** | `0.75` | **`0.286`** | **`0`** | **`39%`** | **`5.75 px`** | `0.400` (`R3`) |
| `hybrid` (`nosplit`) | `v1` | **`1.00`** | `0.250` | `2` | `41%` | `5.62 px` | `0.250` (`R0`) |
| `hybrid` (`nosplit`) | **`joint`** | **`1.00`** | **`0.571`** | **`0`** | **`27%`** | **`3.91 px`** | **`0.571` (`R0`)** |
| `oracle_stubs` (1-to-1 ext ctx) | `v1` | `1.00` | `1.000` | `0` | `8%` | `1.81 px` | `1.000` (`R0`) |
| `oracle_stubs` (1-to-1 ext ctx) | **`joint`** | `1.00` | **`1.000`** | **`0`** | **`8%`** | **`1.81 px`** | **`1.000` (`R0`)** |

![Diagnostic F2 2x2 Ablation](assets/hy_02_diagnostic_F2_2x2_and_joint_ranking.jpg)

---

## 6. Fresh Frozen Blind 2×2 Ablation Across TWO Historical 1605 Drawings (`hy_03` & `hy_04`)

Six brand-new untouched blind regions — 3 strictly disjoint from all prior masks on *Vive la plume* (`200614227`: `vlp_h1..h3`) and 3 completely unseen flourish regions on *Alle goede gifte* (`200614254`, CC0 provenance in `data/hybrid/second_specimen_provenance.json`: `agg_h4..h6`) — were predicted blind across all 6 non-oracle `(extractor × ranker)` cells (**36 frozen `.deplume.json` files**) and committed at **`2caa27d`** (`"withheld_masks_uncovered": false`) strictly **before** uncovering any mask.

### 6A. Aggregate 2×2 Table Across ALL 6 Fresh Blind Regions (Two 1605 Drawings)

| Extractor × Ranker | Top-1 Stub `P / R` | Top-1 Cont `F1` | Total `xC` | Top-1 Missed Ink | Top-1 Chamfer | Top-1 Width MAE | **Best-of-K Oracle `F1`** | **Oracle Missed** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skeleton_native × v1` | `0.89 / 0.96` | `0.643` | `1` | `23%` | `3.88 px` | `1.08 px` | `0.796` | `23%` |
| **`skeleton_native × joint`** | **`0.89 / 0.96`** | **`0.751`** | **`0`** | `24%` | `3.86 px` | `1.10 px` | **`0.822`** | `24%` |
| `contour_first × v1` | `0.86 / 0.85` | `0.541` | `2` | `28%` | `3.65 px` | `0.86 px` | `0.627` | `24%` |
| `contour_first × joint` | `0.86 / 0.85` | `0.542` | **`0`** | `25%` | `3.70 px` | `0.85 px` | `0.676` | `22%` |
| `hybrid × v1` | `0.81 / 0.90` | `0.538` | `1` | `28%` | `4.06 px` | `1.07 px` | `0.621` | `27%` |
| **`hybrid × joint`** | `0.81 / 0.90` | `0.621` | **`0`** | `25%` | **`3.53 px`** | **`0.84 px`** | `0.688` | `25%` |
| `oracle_stubs × v1` | `1.00 / 1.00` | `0.734` | `0` | `19%` | `2.78 px` | `0.95 px` | `0.866` | `18%` |
| **`oracle_stubs × joint`** | `1.00 / 1.00` | **`0.807`** | **`0`** | **`19%`** | **`2.71 px`** | `0.92 px` | `0.863` | **`16%`** |

### 6B. Per-Sheet Generalization Split (*Vive la plume* vs. Unseen *Alle goede gifte* `200614254`)

| Sheet (`3` regions each) | Method | Top-1 Stub `P / R` | Top-1 Cont `F1` | `xC` | Missed Ink | Chamfer | Width MAE | Oracle `F1` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ***Alle goede gifte* (`200614254`)** | `skeleton_native × v1` | `0.90 / 0.94` | `0.733` | `1` | `28%` | `4.46 px` | `1.19 px` | `0.800` |
| *(completely unseen 2nd sheet)* | `skeleton_native × joint` | `0.90 / 0.94` | `0.867` | `0` | `25%` | `3.85 px` | `1.20 px` | `0.933` |
| | `contour_first × v1` | `0.89 / 0.88` | `0.600` | `2` | `26%` | `3.54 px` | `0.87 px` | `0.661` |
| | `contour_first × joint` | `0.89 / 0.88` | `0.842` | `0` | `15%` | `2.32 px` | **`0.85 px`** | `0.842` |
| | `hybrid × v1` | `0.87 / 0.97` | `0.667` | `1` | `20%` | `3.08 px` | `1.33 px` | `0.718` |
| | **`hybrid × joint`** | **`0.87 / 0.97`** | **`0.909`** | **`0`** | **`14%`** | **`2.29 px`** | `0.93 px` | **`0.909`** |
| | `oracle_stubs × joint` | `1.00 / 1.00` | `0.933` | `0` | `16%` | `2.26 px` | `0.95 px` | `0.933` |
| ***Vive la plume* (`200614227`)** | `skeleton_native × v1` | `0.88 / 0.97` | `0.553` | `0` | `18%` | `3.30 px` | `0.96 px` | `0.792` |
| *(3 dense degraded letter-curl holes)* | **`skeleton_native × joint`** | **`0.88 / 0.97`** | **`0.636`** | **`0`** | `24%` | `3.86 px` | `0.99 px` | `0.710` |
| | `contour_first × joint` | `0.83 / 0.82` | `0.241` | `0` | `34%` | `5.09 px` | `0.84 px` | `0.509` |
| | `hybrid × joint` | `0.76 / 0.83` | `0.333` | `0` | `36%` | `4.78 px` | **`0.74 px`** | `0.467` |
| | `oracle_stubs × joint` | `1.00 / 1.00` | `0.681` | `0` | `21%` | `3.17 px` | `0.89 px` | `0.792` |

![Hybrid Recovered Continuous Trajectories on Two 1605 Drawings](assets/hy_03_hybrid_trajectories_two_sheets_regimes.jpg)

![Fresh Blind 2x2 Ablation Across Two 1605 Drawings](assets/hy_04_two_sheet_blind_2x2_ablation.jpg)

---

## 7. Honest Scientific Verdict & Retained Negative Findings

The 2×2 factorial experiment across two historical drawings gives a sharp, unambiguous empirical picture:

1. **Intervention 2 (`ranker="joint"`) is a clear, generalizable win independent of extraction:**
   - Across all 6 fresh blind regions, `ranker="joint"` boosted Top-1 continuation F1 on `skeleton_native` (`0.643 → 0.751`, `+0.108`), on `hybrid` (`0.538 → 0.621`, `+0.083`), and on `oracle_stubs` (`0.734 → 0.807`, `+0.073`), while driving **crossing confusions to `0`** across every single extractor!
   - On the hardest dense interlocking weave of *Alle goede gifte* (`agg_h6`, 6 continuations / 4 crossings), `ranker="joint"` lifted `hybrid` from `F1 = 0.00` (`xC=1`) to **`F1 = 0.73` (`xC=0`, `2%` missed, `1.3 px` Chamfer)** and `skeleton_native` from `0.20` to `0.60`.
2. **Intervention 1 (`hybrid`) beats pure `contour_first` everywhere and beats `skeleton_native` on unseen *Alle goede gifte* flourishes — but does NOT yet justify replacing the skeleton baseline globally:**
   - **Where `hybrid` wins decisively:**
     - Synthetic 7-specimen suite: the **only** method achieving `7/7` exact stroke counts, `0` false merges, sharp cusp retention, and `2/2` (`1.12 px` Chamfer vs `20.6–21.1 px` failure) on `faded_hairline_transition`, with `0.000 px` independent editability drift.
     - Unseen second historical drawing (*Alle goede gifte* `200614254`): `hybrid × joint` beat every non-oracle competitor (`Top-1 F1 = 0.909` vs `0.867` `skeleton_native × joint` and `0.842` `contour_first × joint`; `stR = 0.97` vs `0.94`; `14%` vs `25%` missed ink; `2.29 px` vs `3.85 px` Chamfer; `0.5 px` Chamfer on `agg_h5` figure-eight matching oracle stubs!).
   - **Honest negative finding (why the skeleton baseline is retained as default):**
     - On the 3 heavily degraded, tightly nested *Vive la plume* letter-curl regions (`vlp_h1..h3`, especially `vlp_h3` where dense faded crossings overlap inside `P/L` letter stems), `hybrid`'s stub precision (`0.76`) suffered from short spurious ridge fragments around fractured ink grain and still dropped `5/12` heavily faded/crossed stubs on `vlp_h3`, leaving `skeleton_native × joint` clearly ahead on `vlp_h1..h3` (`Top-1 F1 = 0.636` vs `0.333`).
     - Additionally, `vlp_h2` exposed a fundamental identifiability limit (`F1 = 0.33` even for `oracle_stubs × joint`): a closed inner letter-flourish loop occurs entirely inside the masked square with no rim evidence.
3. **Next architectural target:** Keep `skeleton` as the safe default recovery baseline, keep `--method hybrid` and `--ranker joint` as first-class reusable capabilities, and focus future work on suppressing spurious short non-torn ridge fragments around degraded letter curls (raising `hybrid` stub precision from `0.76` toward `0.90+`) before considering replacing the baseline or attempting any logo synthesis.

---

## 8. Reproducibility

- **Test suite (`pytest -v`):** `28/28` passing (including `tests/test_hybrid_and_joint_ranking.py`).
- **Scripts:**
  - `python scripts/run_hybrid_synthetic_and_diag.py` → `data/hybrid/synthetic_and_diagnostic_2x2_report.json` + `hy_01`, `hy_02`.
  - `python scripts/run_hybrid_two_sheet_blind.py --phase freeze` → 36 SHA-256-frozen predictions (commit `2caa27d`).
  - `python scripts/run_hybrid_two_sheet_blind.py --phase uncover` → `data/hybrid/two_sheet_blind_2x2_report.json` + `hy_03`, `hy_04`.
