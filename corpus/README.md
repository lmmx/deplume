# Ornamental Penmanship Reference Corpus

This directory stores historical penmanship reference images, motif annotations, recovered trajectories, quantitative kinematic/structural measurements, fitted style profiles, validation outputs, and transfer demonstrations.

It is intentionally kept **separate from the `deplume` library** (`src/deplume/`):
- `src/deplume/` contains only generic extraction, measurement, profile fitting, constraint checking, synthesis, and rendering operators with no specimen-specific constants or geometry.
- `corpus/` contains empirical data and derived style artifacts built from real historical specimens.

## Directory Layout

- `sources/` — Bit-exact standalone historical penmanship source images and `manifest.json`.
- `annotations/` — Motif region selections (`motifs.json`), train/held-out validation splits, and visual QC inspection records (`qc_audit.json`).
- `recoveries/` — Recovered `.deplume.json` trajectory documents per motif (preserving asymmetric widths, crossing ambiguity, direction uncertainty, and stroke identity) and visual QC sheets.
- `measurements/` — Scale-normalized kinematic, nib-dynamics, motif-geometry, and correlation/regression summaries extracted from QC-accepted recoveries.
- `profiles/` — Versioned machine-readable `deplume.style_profile.v1` JSON profiles fitted strictly on training motifs, plus held-out validation reports.
- `synthesis/` — Transfer demonstrations generating novel, geometrically distinct shapes constrained by a fitted profile, plus side-by-side comparison sheets.
