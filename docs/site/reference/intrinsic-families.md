---
hide:
  - navigation
description: "Intrinsic signed-curvature spine families, guide composition, fan fields, and editable procedural rules."
---

# Intrinsic families &amp; rules

Rather than parameterizing ornamental flourishes strictly by `(x, y)` control points, Deplume represents sweeping curves intrinsically by their **normalized signed curvature** κ̃(u) = L · κ(uL) integrated from an initial pose `(x0, y0, theta0_rad)` and arc length `length`.

## First-class spine families (`IntrinsicSpineSpec`)

Three `kind` variants live in `IntrinsicSpineSpec` and are evaluated directly by `src/deplume/intrinsic_eval.py`:

| `kind` | Description | Key parameters |
| --- | --- | --- |
| `bspline_kappa` | Adaptive cubic B-spline signed curvature (linear or signed-log `k0 * sinh(eta(u))` via `curvature_scale`) | `interior_knots`, `coeffs`, `degree`, `curvature_scale` |
| `compact_whorl` | Low-DOF nested oval whorl with harmonic eccentricity and optional inflection bias | `a0..a2`, `amp1`, `amp2`, harmonic phases, `turns` |
| `compact_loop_train` | 2π-mean-locked periodic loop waveform riding on a smooth polynomial carrier with progressive scaling | `n_loops`, `handedness`, `carrier_kappa`, `scale_poly`, `entry_frac`, `exit_frac`, `wave_kind` (`"von_mises"` or Fourier) |

### Why 2-peak wrapped von Mises waveforms?

Truncated Fourier series introduce ringing wobble along straighter return legs between loops. Selecting `wave_kind="von_mises"` places two crisp directional curvature peaks (`vm_c_r, vm_beta_r, vm_phi_r` and `vm_c_l, vm_beta_l, vm_phi_l`) plus an optional arch term over a flat baseline (`vm_base`), giving clean elliptical crowns and quiet hairline returns at any loop count.

### Composing a curve from sparse guide points

For freehand authoring without fitting a raster, `compose_intrinsic_curve_from_guides` solves a smooth signed-curvature B-spline passing near a sequence of `(x, y)` guides with optional entry/exit tangent angles:

```python
from deplume import compose_intrinsic_curve_from_guides, intrinsic_curve_to_spine_spec

curve = compose_intrinsic_curve_from_guides(
    [(46.0, 206.0), (128.0, 102.0), (264.0, 82.0), (384.0, 114.0), (470.0, 48.0)],
    theta0_deg=-60.0,
    theta1_deg=-46.0,
    n_coeffs=8,
    reg_d1=0.05,
    reg_d2=0.02,
)
spine_spec = intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=180)
```

## 2D intrinsic fan fields (`IntrinsicFanFieldParams`)

Graduated feather fans vary smoothly in launch position, angle, length, arch, and pressure along an anchor curve. `src/deplume/intrinsic_families.py` provides:

- `extract_oriented_fan_spines`: groups recovered strokes into an ordered fan sequence.
- `fit_intrinsic_fan_field`: fits smooth progression laws across the fan without introducing tip pigtails.
- `eval_intrinsic_fan_field` / `fan_field_to_document`: materializes the fan directly as first-class intrinsic strokes.

## Editable procedural rules (`rules`)

For Hobby G2 documents and inverse procedural rule extraction (`deplume recover --extract-rules`), five compact rule types live in `src/deplume/schema.py` and `src/deplume/procedural.py`:

| `kind` | Structure | Representative parameters |
| --- | --- | --- |
| `loop_train` | Repeated elliptical loops (or continuous coil) along a Hobby G2 carrier | `carrier_knots`, `loop_count`, `spacing`, `rx_start`/`rx_end`, `ry_start`/`ry_end`, `tilt_deg`, `pressure`, `sweep_scale` |
| `continuous_coil` | Single self-crossing continuous loop coil (`ContinuousCoilRule`) | `carrier_knots`, `turns`, `spacing`, `phase_start_deg`, `handedness`, `pressure`, `sweep_scale` |
| `feather_fan` | Graded family of sweeping plume strokes along an anchor | `anchor_knots`, `count`, `spacing`, `length_start`/`length_end`, `angle_start_deg`/`angle_end_deg`, `arch_start`/`arch_end` |
| `nested_whorl` | Concentric or drifting nested oval whorl / spiral | `cx`, `cy`, `count`, `rx_outer`, `ry_outer`, `scale_step`, `drift_x`, `drift_y`, `continuous_spiral` |
| `cross_hatch` | Two intersecting curved stroke families along a carrier | `carrier_knots`, `count_a`, `count_b`, `angle_a_deg`, `angle_b_deg`, `length`, `arch`, `spacing` |
