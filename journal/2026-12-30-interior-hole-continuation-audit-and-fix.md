# Forensic Audit & Fix: Interior-Hole Boundary-Stroke Continuations, Competing Pairing Enumeration, and Per-Region Evaluation

**Date:** 2026-12-30  
**Frozen blind baseline (untouched, SHA-256 verified):** commit `5b2c2b360f23d613ca5b6e7cd21dd8dcf2dd020d`  
**Diagnostic target:** `ll_interior_hole` in Jan van de Velde's *Vive la plume* (1605), drawing `200614227` vs. surviving-ink-aligned engraving `200649474`  
**New independent blind validation:** Five brand-new intact multi-crossing holes on `200614227` (strictly disjoint from all prior controls and the revealed lower-left corner) + one synthetic known-trajectory rim-crossing hole.

---

## 1. Why the Original `75%` Topology Score Masked a Real Continuation Failure

Visual inspection of the unblinded 1605 engraving (`200649474`) across `ll_interior_hole` revealed **three** distinct strokes traversing the interior hole, whereas the frozen `5b2c2b3` completion recovered only **one** (the bold diagonal `V` stem) — despite reporting `75%` topology accuracy.

A pixel-level audit exposed **four compounding software defects**:
1. **Whole-image connected-component evaluation bug (`complete.py`):** The prior `evaluate_blind_completion_against_original` checked `cc_label(gt_alpha >= 0.35)` across the *entire* page and did not filter `hyp.pairings` to `region.id`. Because interwoven flourishes form one giant connected component, strokes that merely *crossed* somewhere on the page — or exterior hairline breaks outside the hole — scored as "topologically connected". Re-scored honestly against the manually adjudicated per-region ground truth, frozen `5b2c2b3` actually achieved only **`1/3` continuations (`P=0.33`, `R=0.33`, `F1=0.33`)**, **`4/6` stubs (`P=0.50`, `R=0.67` with 4 exterior false positives)**, and **`48%` missed stroke coverage**.
2. **Boundary-truncated crossing collapse (`recover.py` + `complete.py`):** Two strokes (`G1`, West horizontal arc; `G2`, NW steep descending arc) cross right on the northwest hole rim `(257.5, 691.5)`. Masking removed both interior arms, turning a 4-arm X-crossing into a sharp `~104°` degree-2 corner that `_prune_spurs_and_contract` fused into a single boomerang stroke (`s066`). Because `extract_boundary_stubs` only checked open endpoints, **both `G1` and `G2` vanished**, stranding their partners `G4` (`stub_007`) and `G5` (`stub_002`).
3. **Permissive non-piercing stub extraction (`complete.py`):** A loose `26 px` margin combined with a weak probe check (`probe_dist_poly <= best_dist + 4`) accepted 4 endpoints from two tiny thresholding breaks on an *exterior* hairline running parallel `15–18 px` south of the hole (`stub_010`, `stub_014`, `stub_013`, `stub_008`).
4. **Forced rank-0 matching on interior holes (`complete.py:776`):** `use_rank = matching_rank if (r.kind != "hole" ...) else 0` suppressed all competing interior-hole pairings across every hypothesis, hiding genuine pairing ambiguity.
5. **Expansion-stage width shrinkage on ultra-long strokes (`recover.py`):** `width_profile` was capped at `18` samples regardless of length (`1` sample per `142 px` on `2409 px` stroke `s033`) and `taper_fraction = 0.06` tapered the last `144 px` of `s033`, shrinking `G3`'s measured stub width from `~4.2 px` down to `1.90 px`.

---

## 2. Complete Forensic Audit & Manually Adjudicated Ground Truth (`ll_interior_hole`)

Full structured audit data is recorded in [`data/vive_la_plume/interior_hole_audit_gt.json`](../data/vive_la_plume/interior_hole_audit_gt.json).

![Forensic Interior-Hole Audit and Adjudicated GT Diagram](assets/vlp_05_interior_hole_audit_gt.jpg)

### Numbered Boundary Stubs (`G1`–`G6`) & Stage-by-Stage Root-Cause Attribution

| GT Stub | Entry Point `(x, y)` | Inward Tangent | True Width | Frozen `5b2c2b3` Status | Root-Cause Stage(s) |
| :---: | :---: | ---: | ---: | --- | --- |
| **`G1`** | `(258.0, 691.5)` | `+10°` (E) | `~2.8 px` | **MISSED** | **Skeleton/graph contraction + stub extraction:** Fused with `G2` into boomerang stroke `s066` at rim crossing `X0`. |
| **`G2`** | `(259.5, 694.5)` | `+53°` (SE) | `~3.2 px` | **MISSED** | **Skeleton/graph contraction + stub extraction:** Fused with `G1` into `s066` at rim crossing `X0`. |
| **`G3`** | `(336.0, 681.5)` | `+122°` (SW) | `~4.2 px` | Recovered (`stub_003`, width `1.90 px`) | **Expansion:** `n_w <= 18` + `0.06` taper over `2409 px` shrank stub width. |
| **`G4`** | `(348.5, 689.5)` | `-168°` (WSW) | `~2.4 px` | Recovered (`stub_007`), **unpaired** | **Matching** (downstream of missing `G1`). |
| **`G5`** | `(381.0, 761.0)` | `-172°` (WNW) | `~3.5 px` | Recovered (`stub_002`), **unpaired** | **Matching** (downstream of missing `G2`). |
| **`G6`** | `(257.0, 786.0)` | `-48°` (NE) | `~3.6 px` | Recovered (`stub_011`), paired with `G3` | *(None — recovered cleanly)* |
| *FP × 4* | `y = 797..807` (`d=15..18 px`) | Parallel E/W | `0.7–2.9 px` | **4 FALSE POSITIVES** (`stub_008/010/013/014`) | **Thresholding** (2 faint exterior breaks) + **Stub extraction** (non-piercing parallel ray accepted). |

### Adjudicated Ground-Truth Topology: Connected Continuations vs. Crossings

- **Three true connected continuations:**
  - **`C_A` (`G1 ↔ G4`):** Upper horizontal arc sweeping gently across the northern rim.
  - **`C_B` (`G2 ↔ G5`):** Concave-up diagonal-to-horizontal sweeping curve across the hole center.
  - **`C_C` (`G3 ↔ G6`):** Bold shaded diagonal `V` stem descending SW across the hole.
- **Three crossings (strokes that CROSS, NOT connect):**
  - **`X0` `(257.5, 691.5)` (on NW boundary):** `C_A` crosses `C_B` right at the tear rim.
  - **`X1` `(328.0, 691.5)` (inside hole):** `C_A` crosses `C_C`.
  - **`X2` `(301.0, 736.0)` (inside hole):** `C_B` crosses `C_C`.

---

## 3. Reusable Algorithmic & Evaluation Fixes

All fixes were implemented generically in `src/deplume/` (zero specimen-specific tuning):

1. **Boundary-truncated crossing splitter (`split_strokes_at_boundary_kinks` in `src/deplume/complete.py`):** Detects sharp interior kinks (`deflection >= 42°`) within `12 px` of any missing region where **both** the forward incoming ray and backward outgoing ray pierce the missing polygon, trims back the rounded Hobby $G^2$ corner transition zone (`~9 px`), and projects both clean surviving arms to their crossing rim with uncontaminated tangents.
2. **Strict ray-piercing stub extraction (`extract_boundary_stubs_with_context`):** Requires the forward tangent ray or osculating arc to actually pierce the missing polygon, rejects exterior micro-breaks facing opposite-pointing endpoints outside the polygon, measures un-tapered surviving widths (`[5..36 px]`), and preserves crossing stubs whose tangents differ `>= 22°`.
3. **Global-trajectory continuation ranking (`_score_pair_global_trajectory` + `_matching_crossing_penalty`):** Ranks candidate pairings by constructing the actual Hobby $G^2$ bridge and scoring: (a) scale-invariant Elastica bending energy + inflection penalty, (b) shared circle/line RMS residual across both `65 px` surviving tails, (c) boundary curvature continuity, (d) width + width-slope continuity, (e) **negative-evidence containment** (penalizing bridges that detour across intact white paper), and (f) joint crossing-angle plausibility (allowing clean transversal crossings while penalizing near-tangent grazing overlaps).
4. **True K-best per-region pairing enumeration & explicit ambiguity tracking:** Removed the `r.kind != "hole"` rank-0 lock; every missing region now enumerates competing matchings independently, computes per-region entropy and marginal stub assignment probabilities, and records `ambiguous_stubs` and `region_pairings` explicitly.
5. **Expansion width & taper fix (`src/deplume/recover.py`):** Raised `width_profile` sample cap to `64` for long strokes and capped `taper_fraction` in physical pixels (`<= 14 px`).
6. **True per-region evaluation & Top-1 vs. Oracle separation (`evaluate_blind_completion_against_original`, `summarize_top1_vs_oracle`):** Replaces whole-image `cc_label` with either exact adjudicated truth, exact vector stroke slicing (`extract_region_gt_topology_from_doc`), or local crossing-resolved raster recovery (`extract_region_gt_topology_from_alpha`), measuring boundary-stub P/R/F1, true continuation P/R/F1, crossing-confusion errors (`xConf`), and missed stroke coverage — always reporting **Top-1** strictly separately from **Best-of-K Oracle**.

---

## 4. Diagnostic (Post-Unblinding) Before-vs-After Correction on `ll_interior_hole`

*Labeled explicitly as diagnostic (since engraving `200649474` was already consulted). All frozen `5b2c2b3` artifacts remain untouched and SHA-256 verified.*

![Diagnostic Interior-Hole Correction and Enumerated Alternatives](assets/vlp_06_interior_hole_diagnostic_correction.jpg)

| Method on `ll_interior_hole` (Adjudicated GT) | Stubs (P / R) | Continuations (P / R / F1) | Crossing Confusions | Missed Stroke Coverage | Spine Chamfer (px) | Width MAE (px) | Distinct Hole Pairings |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen `5b2c2b3` Top-1** *(re-scored honestly)* | `4/6` (`0.50 / 0.67`) | `1/3` (`0.33 / 0.33 / 0.33`) | `0` | `48.0%` | `8.11` | `2.75` | `1` *(locked)* |
| **Fixed `complete.py` Top-1** *(on frozen surviving strokes)* | **`6/6` (`1.00 / 1.00`)** | **`3/3` (`1.00 / 1.00 / 1.00`)** | **`0`** | **`1.0%`** | **`1.65`** | `1.75` | **`5`** |
| **Fixed Full E2E Top-1** *(updated `recover.py` + `complete.py`)* | **`6/6` (`1.00 / 1.00`)** | **`3/3` (`1.00 / 1.00 / 1.00`)** | **`0`** | **`4.0%`** | `2.68` | **`1.47`** | **`5`** |

- Competing enumerated hole hypotheses cleanly capture ambiguity (`H = 0.463`, `3` ambiguous stubs): Rank 0 (`p=0.751`, all 3 pairs), Rank 1 (`p=0.137`, drops `G2↔G5`, `F1=0.80`), Rank 2 (`p=0.072`, swaps `G2↔G6` + `G3↔G5` with `2` crossing confusions, `F1=0.33`), Rank 3 (`p=0.034`, `1` crossing confusion).
- Panel 6 shows the fixed Top-1 prediction overlaid directly on Simon Frisius's engraving: `1.65 px` Chamfer is within `~0.6 px` of the `1.06 px` surviving-ink drawing-to-engraving transfer residual.

---

## 5. New Independent Blind Interior-Hole Validation (Top-1 vs. Best-of-K Oracle)

To test generalization **without** data leakage from `ll_interior_hole`, we evaluated **five brand-new intact multi-crossing holes** on `200614227` (disjoint from all earlier controls and the lower-left corner) plus **one synthetic known-trajectory rim-crossing hole** (`B6_syn_rim`, where the mask slices directly across a crossing at `(140, 125)`). Full structured outputs are stored in [`data/vive_la_plume/interior_hole_audit_and_new_blind_report.json`](../data/vive_la_plume/interior_hole_audit_and_new_blind_report.json).

![New Independent Blind Interior Holes: Top-1 vs Oracle](assets/vlp_07_new_blind_interior_holes.jpg)

| New Blind Hole Region | Kink Splits | Ambig. Stubs | Stubs (P / R) | **Top-1** Cont (F1 / xC / Miss / Ch) | **Best-of-K Oracle** (Rank / F1 / Miss / Ch) | **Endpoint Spline** (F1 / Miss / Ch) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1` Upper-center crossings** | `0` | `0` | `1.00 / 1.00` | **`4/4` (`F1=1.00`, `xC=0`, `0%`, `1.3 px`)** | `R0` (`F1=1.00`, `0%`, `1.3 px`) | `F1=1.00`, `0%`, `1.3 px` |
| **`B2` Upper-right ovals** | `1` | `4` | `1.00 / 1.00` | **`3/3` (`F1=0.86`, `xC=0`, `3%`, `1.5 px`)** | `R5` (`F1=1.00`, `32%`, `5.7 px`)* | `F1=0.86`, `3%`, `1.5 px` |
| **`B3` Mid-right dense plume** | `1` | `9` | `0.75 / 1.00` | `2/4` (`F1=0.40`, `xC=0`, `0%`, `1.7 px`) | `R4` (`F1=0.60`, `0%`, `1.6 px`) | `F1=0.36`, `0%`, `1.7 px` |
| **`B4` Central dense weave** | `1` | `6` | `0.80 / 1.00` | **`3/4` (`F1=0.67`, `xC=0`, `5%`, `2.3 px`)** | `R1` (`F1=0.75`, `22%`, `3.6 px`) | `F1=0.22`, `56%`, `8.3 px` |
| **`B5` Lower-far-right (`Velde.`)** | `1` | `6` | `0.78 / 1.00` | `1/2` (`F1=0.40`, `xC=0`, `36%`, `5.3 px`) | `R4` (`F1=0.80`, `34%`, `4.1 px`) | `F1=0.00`, `39%`, `6.7 px` |
| **`B6` Synthetic rim crossing** | `1` | `0` | `1.00 / 1.00` | **`3/3` (`F1=1.00`, `xC=0`, `1%`, `2.0 px`)** | `R0` (`F1=1.00`, `1%`, `2.0 px`) | `F1=1.00`, `1%`, `2.0 px` |

*\*In `B2`, Top-1 visually recovered all curves cleanly (`miss=3%`, `ch=1.5 px`), including a tiny 4th grazing arc at the bottom-right corner that the local raster GT filtered out (`<6 px`), reducing Top-1 precision slightly while `R5` dropped a longer interior curve (`miss=32%`).*

### Key Takeaways & Honest Failure Cases

1. **Boundary-kink splitting generalizes:** `split_strokes_at_boundary_kinks` triggered cleanly on **4 of 5 brand-new historical holes** plus `B6` (achieving **`100%` stub recall across all 6 new blind tests** and `0` crossing-confusion errors at Top-1!).
2. **Global-trajectory ranking beats endpoint-only spline extrapolation on dense holes:** On `B4` (central dense weave), global-trajectory Top-1 achieved `F1=0.67`, `5%` missed coverage, and `2.3 px` Chamfer vs. `F1=0.22`, `56%` missed coverage, and `8.3 px` Chamfer for the endpoint-only spline baseline. On `B5`, Top-1 achieved `F1=0.40` vs. `0.00` for endpoint-only spline.
3. **Honest Failure Case #1 (`B5_lower_far_right`, sharp unseen letterform cusp):** The masked box hides the sharp lower point/reversal of the capital `V` in `Velde.`. Smooth Elastica + circle priors connect the smooth upper-left entry across to the lower-right exit instead of inventing a sharp hidden letterform cusp (`Top-1 F1=0.40`, `miss=36%` vs. `Oracle R4 F1=0.80`). Smooth continuation priors inherently struggle when an unseen sharp letterform corner sits completely inside the missing region.
4. **Honest Failure Case #2 (`B3_mid_right`, dense parallel stub crowding):** Where 4 parallel curves enter within `~15 px` at the bottom-right rim (`16` predicted vs `12` GT stubs, `amb=9`, `H=0.93`), `Top-1` achieved `0%` missed ink coverage (`ch=1.7 px`) visually, yet paired two adjacent crowded parallel stubs slightly differently from GT (`Top-1 F1=0.40` vs. `Oracle R4 F1=0.60`).

---

## 6. Reproducibility & Verification

```bash
# Run full 18-test suite (including rim-crossing split, competing hole enumeration, crossing-confusion rejection)
pytest -v

# Regenerate forensic audit, diagnostic correction, and new independent blind interior-hole benchmarks
python scripts/run_vlp_hole_audit_and_blind_eval.py --repo-root .
```
