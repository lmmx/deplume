# Hybrid recovery &amp; blind historical completion

Calligraphic penmanship mixes two visually opposite regimes inside the same sweeping gesture: **wide shaded downstrokes**, whose geometry is cleanly defined by two parallel outer ink edges, and **whisper-thin hairlines**, sometimes only one pixel wide, where opposed edges collapse together.

## Moving beyond pure skeletonization

Early experiments relied on supersampled medial-axis skeletons (`src/deplume/recover.py`). Skeletons work well on uniform-width line art, but they bend toward asymmetric ink swells and fracture inside dense crossings.

Two subsequent architectures isolated those failure modes:

1. **Contour-first recovery (`src/deplume/contour_first.py`)** pairs opposed subpixel ink boundaries directly—never running a skeletonizer—and records ambiguous intersections as explicit `AmbiguousZone` objects rather than making silent cuts.
2. **Hybrid inverse pen-stroke model (`src/deplume/hybrid.py`)** unifies opposed-boundary ribbons (where ink is thick) with multi-scale Steger/Hessian subpixel intensity ridges (where ink narrows to a hairline), emitting one continuous variable-width trajectory with smooth regime transitions.

Hybrid inverse pen-stroke trajectories across two CC0 1.0 Rijksmuseum pen drawings from 1605: *Vive la plume* (`200614227`) and *Alle goede gifte* (`200614254`), showing continuous tracking across wide shaded ribbons and thin hairlines.

## Cryptographically frozen 1605 blind completion

To test whether recovered geometry could support plausible historical restoration without peeking, Deplume ran a strict two-phase protocol on Jan van de Velde's *Vive la plume* (1605):

- **Phase 1 (Blind):** Only the damaged original pen drawing ([Rijksmuseum 200614227](<https://id.rijksmuseum.nl/200614227>)) was downloaded. Competing continuations into the torn lower-left corner and interior paper hole were generated, hashed (SHA-256), committed, and pushed *before* looking at any engraving.
- **Phase 2 (Unblinded):** Simon Frisius's 1605 engraving ([Rijksmuseum 200649474](<https://id.rijksmuseum.nl/200649474>)) was downloaded after the blind commit and registered strictly on surviving ink outside the damaged regions.

Unblinded comparison against Simon Frisius's 1605 engraving after verifying the frozen prediction SHA-256 digest. Multiple hypotheses are preserved explicitly inside `completion_hypotheses`.

Controlled variation of the reconstructed flourish using `protected_groups=["lettering"]`: loop count and sweep change coherently while adjacent 1605 lettering stays invariant.

## Forensic audit &amp; honest limitations

A subsequent audit of the interior paper hole exposed an important blind spot: a high aggregate topology score masked a real continuation error where two surviving stubs were mis-paired inside a small hole. Fixing that required explicit per-region pairing enumeration and an independent **joint whole-trajectory ranker** (`src/deplume/ranking.py`).

**Known limitations:**

- Top-1 automated ranking still does not always pick the artist's exact continuation when multiple plausible ovals cross inside a hole; retaining ranked K-best hypotheses remains essential.
- Low-resolution or heavily bled scans can still break subpixel ridge continuity inside tightly packed cross-hatching.
- Full evidence, checksums, and preserved negative results: [`vive-la-plume-blind-reconstruction`](<https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-vive-la-plume-blind-reconstruction.md>), [`interior-hole-continuation-audit-and-fix`](<https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-interior-hole-continuation-audit-and-fix.md>), [`contour-first-recovery-and-ablation`](<https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-contour-first-recovery-and-ablation.md>), and [`hybrid-pen-model-and-joint-ranking`](<https://github.com/lmmx/deplume/blob/master/journal/2026-12-30-hybrid-pen-model-and-joint-ranking.md>).
