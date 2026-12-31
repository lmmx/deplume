---
hide:
  - navigation
description: "Separating three sources of curve distortion and establishing first-class intrinsic strokes with verified SVG export bounds."
---

# First-class intrinsic strokes &amp; distortion attribution

Before changing any representation, we ran controlled ablations to separate three distinct mechanisms that were silently introducing subtle waviness and thickness drift into reconstructed loops:

1. **Lossy Hobby refitting:** Evaluating an intrinsic curvature curve, sampling points, and refitting a point-only Hobby G2 spline threw away exact curvature peaks inside tight crowns.
2. **Global sampling caps:** Capping dense multi-turn strokes at a fixed sample count aliased sharp curvature peaks and thin hairline returns as loop count grew.
3. **Fourier loop wobble:** Truncating a periodic curvature waveform to low-order Fourier harmonics introduced gentle ringing along the straighter return legs between loops.

<figure class="doc-figure">
  <img src="../assets/generated/journal/exp1_direct_vs_hobby.jpg" alt="Direct intrinsic curvature evaluation compared against Hobby spline refitting" width="1360" height="620">
  <figcaption>Controlled attribution isolating direct intrinsic curvature evaluation from intermediate Hobby G2 point-only refitting on the same trajectory and width profile.</figcaption>
</figure>

<figure class="doc-figure">
  <img src="../assets/generated/journal/exp5_von_mises_vs_fourier.jpg" alt="Comparison of 2-peak wrapped von Mises curvature waveform against Fourier series" width="1360" height="620">
  <figcaption>Comparing a truncated Fourier loop waveform against a 2-peak wrapped von Mises waveform: concentrating curvature into the two elliptical crowns removes ringing along straighter return legs.</figcaption>
</figure>

## Promoting intrinsic geometry to first class

Based on those ablations, Deplume promoted both curvature and width directly into the editable `.deplume.json` schema:

- `IntrinsicSpineSpec` (`bspline_kappa`, `compact_whorl`, `compact_loop_train` with `wave_kind="von_mises"`)
- `ContinuousWidthSpec` (`hairline`, `cyclic_nib`, `open_envelope`)
- Curvature-aware adaptive cubic SVG export verified by `verify_stroke_export_bounds`, keeping worst-case spine and offset-edge errors below `0.1 px` on the chosen `dp` wing-plume monogram and equal-scale loop sheets.

<figure class="doc-figure">
  <img src="../assets/generated/journal/transfer_loops_5_8_11.jpg" alt="Equal-scale 5, 8, and 11 loop trains transferred with constant physical proportions" width="1360" height="540">
  <figcaption>Equal-scale transfer sheet rendered from first-class <code>compact_loop_train</code> specs at 5, 8, and 11 loops. Changing loop count preserves physical pitch, crown curvature, and crescent swell without re-fitting.</figcaption>
</figure>

## Honest limitations

- Adaptive cubic SVG fitting produces more segments on very long multi-turn strokes (around 130–240 cubics on 8–12 loop trains) than a loose hand-drawn spline, trading modest file size for verified `< 0.1 px` position fidelity.
- First-class intrinsic editing currently focuses on pose (`dx`, `dy`, `rotate_deg`), pressure/width scaling, loop count, and carrier curvature; interactive browser handle dragging of individual curvature B-spline coefficients is not yet built.
- Full quantitative attribution and JSON reports: [`first-class-intrinsic-strokes-and-distortion-attribution`](https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-first-class-intrinsic-strokes-and-distortion-attribution.md) and [`transfer_v2_report.json`](https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_report.json).
