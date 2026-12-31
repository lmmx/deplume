---
hide:
  - navigation
description: "Calibrating intrinsic signed curvature and separated width regimes against a public-domain 19th-century penmanship corpus."
---

# Corpus calibration &amp; intrinsic signed curvature

To generate new penmanship that genuinely shares the proportions and pressure cadence of historical off-hand flourishing, Deplume separates **library code** (`src/deplume/`) from an empirical **reference corpus** (`corpus/`) containing four public-domain 19th-century specimens.

## What failed in the first iteration

Auditing our initial `v1` style profiles and rigid parametric generators revealed three concrete lessons:

1. **Rigid geometric templates cannot mimic a human wrist.** Constant-eccentricity logarithmic spirals, uniform-pitch trochoids, and polynomial fan-angle ramps flattened generous sweeping arcs and pinched tight turns.
2. **A single 180°-periodic width law is physically wrong.** A pointed flexible steel nib is *one-sided* (**360°-periodic**): moving down-left opens the tines into a lush swell, while returning up-right collapses to a hairline.
3. **Recovery flaws must be separated from representation flaws.** Low-resolution or fragmented crops corrupted fits unless clean, unbroken motifs were audited first.

## Auditing 13 clean motifs &amp; moving to signed curvature

Each isolated motif under `corpus/isolated/` was audited stroke by stroke, yielding 13 clean calibration-eligible motifs (8 train, 5 held-out) across nested whorls, loop trains, feather fans, and sweeping arcs.

Every spine was then fitted directly in **arclength-parameterized signed curvature** κ̃(u) = L · κ(uL), keeping trajectory geometry completely independent of ink width. Ink width was separated into three physical regimes in `corpus/profiles/offhand_ornamental_v2.style.json`:

- **`cyclic_nib`** — multi-turn whorls and loop trains with directional pointed-nib response and curvature-coupled pressure release.
- **`open_envelope`** — single sweeping plumes with asymmetric crescent buildup and tapered release.
- **`hairline`** — delicate connecting and return strokes.

<figure class="doc-figure">
  <img src="../assets/generated/journal/hero_01_dennis_whorl.jpg" alt="Calibration fit of the 1896 W. E. Dennis breast whorl" width="1360" height="620">
  <figcaption>Hero calibration 1: the unbroken 2.65-turn breast whorl from W. E. Dennis's 1896 swan flourish (<code>d1896_whorl_breast</code>), separating unweighted signed-curvature fitting from decoupled continuous width modelling.</figcaption>
</figure>

<figure class="doc-figure">
  <img src="../assets/generated/journal/hero_02_dennis_loops.jpg" alt="Calibration fit of the 1896 W. E. Dennis outer-wing loop train" width="1360" height="620">
  <figcaption>Hero calibration 2: the outer-wing 8-loop train (<code>d1896_loops_wing_outer</code>), showing progressive crescent swells and quiet hairline returns calibrated against optical ink-mass contours.</figcaption>
</figure>

## Honest limitations

- The audited clean corpus is intentionally small (four 19th-century sheets, 13 clean motifs). Only *one* loop train (`d1896_loops_wing_outer`) survived completely intact from the available scan resolutions, so loop-train style transfer currently generalizes from a single high-resolution exemplar rather than a diverse population of hands.
- Freehand flourishes from other eras (such as 17th-century Dutch broad-edge or chancery scripts) will require their own audited `.style.json` profiles rather than reusing `offhand_ornamental_v2`.
- Full data and validation reports: [`reference-corpus-and-style-profiles`](https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-reference-corpus-and-style-profiles.md) and [`intrinsic-curvature-calibration-and-analytic-expansion`](https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-intrinsic-curvature-calibration-and-analytic-expansion.md).
