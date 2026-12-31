---
hide:
  - navigation
description: "Pen models, continuous analytical width regimes, optical ink-mass measurement, and calligraphic stroke terminals."
---

# Pens &amp; width models

Deplume separates *trajectory geometry* from *ink width* so curved spines never distort toward thick swells and nib shading can be edited independently.

## Pen models (`PenSpec`)

Three complementary calligraphic pen models are defined in `src/deplume/schema.py`:

| `kind` | Typical tradition | Key fields |
| --- | --- | --- |
| `pointed_flex` | Spencerian, Copperplate, off-hand flourishing | `hairline_width`, `max_width`, `nib_angle_deg` (SVG Y-down, e.g. `-52°`), `directional_strength` (`0..1`), `asymmetry` (`-0.45..0.45`) |
| `broad_nib` | Chancery, italic, broad-edge calligraphy | `vertical_width`, `contrast` (thin/thick ratio), `nib_angle_deg` |
| `variable_width` | Direct inverse recovery from scans | Reads left/right half-widths `(wl, wr)` directly from `width_profile` or knot `pressure` |

## Continuous width models (`ContinuousWidthSpec`)

First-class intrinsic strokes evaluate width analytically on the exact integration grid—with no global sample cap—using one of three physical regimes calibrated against historical corpora:

| `regime` | Physical role | Key parameters |
| --- | --- | --- |
| `hairline` | Delicate entry, return, and connecting hairlines | `w_hair` |
| `cyclic_nib` | Repeated multi-turn strokes (whorls, loop trains) under a one-sided pointed steel nib (360°-periodic, **not** 180°-periodic) | `w_hair`, `theta_shade_deg`, `nib_exponent`, `env_coeffs` (B-spline amplitude envelope), `kappa_release`, `kappa_release_pow`, `asym_base`, `asym_kappa_slope`, `asym_swell_bias` |
| `open_envelope` | Sweeping single plumes, feathers, and crescent shades | `w_hair`, `env_coeffs`, `u_peak`, `sig_l`, `sig_r`, `env_power`, `asym_swell_bias`, `dir_blend` |

Evaluate any `ContinuousWidthSpec` directly:

```python
from deplume import evaluate_continuous_width_spec, evaluate_intrinsic_spine_spec

ev = evaluate_intrinsic_spine_spec(stroke.intrinsic_spine, n_samples=400)
wl, wr = evaluate_continuous_width_spec(
    stroke.continuous_width,
    ev["u"],
    ev["theta"],
    ev["kappa_norm"],
    width_scale=stroke.width_scale,
)
```

## Optical ink-mass width measurement

When fitting a historical scan, thresholding edges introduces point-spread sensitivity on delicate hairlines. `measure_opposed_ink_widths_along_spine(xy, theta, alpha, u=..., max_half_width=...)` measures left and right ink extents directly from the continuous grayscale ink density along the spine normal, separating optical ink mass from the underlying spine curve before calling `fit_width_profile_separately(...)`.

## Terminals (`TerminalSpec`)

Both ends of an open stroke accept independent terminal styling via `start_terminal` and `end_terminal`:

- **`taper`**: pointed hairline entry or exit controlled by `taper_fraction` and `tip_radius`.
- **`round`**: semicircular cap matching local half-width.
- **`flat`**: crisp flat chisel termination.
- **`teardrop`**: integrated G1 tangent-blended elliptical bulb terminal.
