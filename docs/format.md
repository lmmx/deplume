# `deplume.v1` Editable Document Format

A `deplume` document (`.deplume.json`) is a compact, human-editable JSON representation of ornamental penmanship built from variable-width strokes, explicit crossing decompositions with uncertainty, and editable procedural rules.

## Top-Level Structure

```json
{
  "schema_version": "deplume.v1",
  "name": "ornamental_bird_flourish",
  "description": "...",
  "canvas": { "width": 960, "height": 640, "units": "px", "background": "#faf7f0", "ink_color": "#18161a" },
  "pens": [ ... ],
  "strokes": [ ... ],
  "rules": [ ... ],
  "crossings": [ ... ],
  "metadata": {}
}
```

## 1. Pen Models (`pens`)

Three complementary calligraphic pen models are supported:

- **`pointed_flex`** (Spencerian / Copperplate / off-hand flourishing):
  - `hairline_width`: minimum zero-pressure hairline thickness (px).
  - `max_width`: maximum full-pressure shade thickness (px).
  - `nib_angle_deg`: tine-alignment angle in SVG Y-down coordinates (e.g. `-52°` for classic Spencerian slant).
  - `directional_strength`: `[0, 1]` weight controlling how strongly downstroke alignment modulates tine spread (`0` = isotropic pressure, `1` = strict directional downstroke swell).
  - `asymmetry`: `[-0.45, 0.45]` left/right tine offset bias.
- **`broad_nib`** (chancery / italic calligraphy):
  - `vertical_width`, `contrast` (`thin/thick`), `nib_angle_deg`.
- **`variable_width`** (direct inverse recovery):
  - Stroke half-widths are read directly from `width_profile` (`wl`, `wr` in px) or knot `pressure`.

## 2. Spines, Continuous Width, Polarity, and Terminals (`strokes`)

Each `StrokeSpec` supports either **legacy Hobby $G^2$ spline geometry** or **first-class intrinsic signed-curvature geometry**:

- **Legacy Hobby $G^2$ spines (`knots`)**: compact John Hobby (1986) $G^2$ cubic spline knots `(x, y, pressure, wl, wr, point_type, in_angle_deg, out_angle_deg, tension_in, tension_out)` with optional decoupled `width_profile` (`{u, wl, wr}` samples interpolated via $C^2$ cubic splines).
- **First-class intrinsic spines (`intrinsic_spine`: `IntrinsicSpineSpec`)**: exact arclength-parameterized signed curvature $\tilde{\kappa}(u) = L \cdot \kappa(u L)$ integrated directly from `(x0, y0, theta0_rad, length, scale)` with zero lossy point-only Hobby refits:
  - `kind: "bspline_kappa"` — adaptive cubic B-spline signed curvature (linear or signed-log `k0 * sinh(eta(u))` via `curvature_scale`).
  - `kind: "compact_whorl"` — low-DOF nested oval whorl curvature family (`a0..a2`, harmonic eccentricity `amp1/amp2`, inflection bias).
  - `kind: "compact_loop_train"` — wobble-free, $2\pi$-mean-locked 2-peak wrapped von Mises (`wave_kind: "von_mises"`) or log-Fourier per-loop curvature waveform with smooth scale progression `scale_poly` and carrier curvature `carrier_kappa`.
- **First-class continuous width (`continuous_width`: `ContinuousWidthSpec`)**: analytical variable-width evaluation directly on the integration grid with zero global sample caps, supporting `regime: "hairline"`, `"cyclic_nib"` (pointed-nib directional shade with B-spline amplitude `env_coeffs` and curvature release), and `"open_envelope"` (asymmetric pressure crescent `u_peak, sig_l, sig_r, env_power, asym_swell_bias`).
- **Analytic offset expansion & curvature-aware SVG export**: exact Frenet–Serret offset tangents $(1 \mp \kappa h)\mathbf{T} \pm h'\mathbf{N}_L$, smooth $C^2$ curvature-radius capping, and adaptive curvature-aware cubic fitting (`verify_stroke_export_bounds`) verifying position, tangent, and curvature tolerances on the spine and both offset edges.
- **Layering & negative-space cutouts (`polarity`, `z_order`)**: `polarity: "ink" | "cutout"` and integer `z_order` allow non-destructive negative-space carving (rendered in painter's `z_order` on concrete backgrounds and via layered z-ordered SVG `<mask>` groups on transparent backgrounds).
- **Terminals (`start_terminal`, `end_terminal`)**: `"taper"` (`taper_fraction`, `tip_radius`), `"round"`, `"flat"`, or `"teardrop"` (integrated $G^1$ tangent-blended elliptical bulb).

## 3. Crossings & Uncertainty Preservation (`crossings`)

Opaque intersections recovered from rasters are first-class editable objects (`CrossingSpec`), never silently baked into arbitrary cuts:

```json
{
  "id": "x000",
  "center": [260.0, 180.0],
  "radius": 6.4,
  "kind": "grazing_contact",
  "arms": [
    { "arm_id": "f0000:end", "fragment_id": "f0000", "end": "end", "entry_point": [248.1, 174.2], "tangent_deg": -155.3, "curvature": 0.002, "width_px": 5.9 }
  ],
  "hypotheses": [
    { "label": "pass_through", "pairs": [["f0000:end", "f0003:start"], ["f0001:end", "f0002:start"]], "unpaired": [], "total_cost": 0.42, "tangent_cost": 0.21, "collinearity_cost": 0.18, "curvature_cost": 0.02, "width_cost": 0.01, "probability": 0.58 },
    { "label": "alt_crossing_1", "pairs": [["f0000:end", "f0002:start"], ["f0001:end", "f0003:start"]], "unpaired": [], "total_cost": 0.71, "probability": 0.41 }
  ],
  "selected_hypothesis": 0,
  "entropy": 0.49,
  "ambiguous": true
}
```

- `entropy` is the normalized Shannon entropy over the top candidate decompositions.
- `ambiguous: true` flags crossings where the posterior confidence is below threshold (`p0 < 0.78` or `p0 - p1 < 0.35`).
- Users can switch `selected_hypothesis` directly in JSON or via `deplume resolve-crossing`.

## 4. Procedural Rules (`rules`)

Editable generative rules express recurring calligraphic structures compactly and support controlled variant synthesis (`deplume vary`):

| `kind` | Description | Key Editable Parameters |
| --- | --- | --- |
| `loop_train` | Repeated elliptical loops (or continuous trochoidal coil) along a Hobby $G^2$ carrier spine | `carrier_knots`, `loop_count`, `spacing`, `rx_start`/`rx_end`, `ry_start`/`ry_end`, `tilt_deg`/`tilt_end_deg`, `follow_tangent`, `continuous_coil`, `pressure`, `pressure_phase_deg`, `sweep_scale`, `rotation_deg` |
| `continuous_coil` | Single-trajectory self-crossing continuous loop coil along a curved carrier (`ContinuousCoilRule`) | `carrier_knots`, `turns`, `spacing`, `rx_start`/`rx_end`, `ry_start`/`ry_end`, `tilt_deg`/`tilt_end_deg`, `phase_start_deg`, `handedness`, `pressure`, `pressure_phase_deg`, `sweep_scale`, `rotation_deg` |
| `feather_fan` | Graded family of sweeping pressure-modulated plume strokes along an anchor curve | `anchor_knots`, `count`, `spacing`, `length_start`/`length_end`, `angle_start_deg`/`angle_end_deg`, `arch_start`/`arch_end`, `pressure`, `pressure_pos`, `sweep_scale`, `rotation_deg` |
| `nested_whorl` | Concentric or drifting nested oval whorl / continuous spiral | `cx`, `cy`, `count`, `rx_outer`, `ry_outer`, `scale_step`, `drift_x`, `drift_y`, `rotation_deg`, `pressure`, `pressure_angle_deg`, `continuous_spiral` |
| `cross_hatch` | Two intersecting curved stroke families along a carrier | `carrier_knots`, `count_a`, `count_b`, `angle_a_deg`, `angle_b_deg`, `length`, `arch`, `pressure`, `spacing`, `rotation_deg` |

## 5. Missing Regions & Ambiguity-Preserving Completion Hypotheses

Documents recovered from damaged or partially masked specimens store damaged regions and competing continuations explicitly without collapsing ambiguity into a single fixed guess:

- `missing_regions`: list of `MissingRegionSpec` polygons (`id`, `label`, `polygon`, `kind` such as `"torn_corner"`, `"paper_hole"`, or `"synthetic_mask"`).
- `boundary_stubs`: list of `BoundaryStub` records detected where surviving strokes terminate on a missing-region boundary (`stub_id`, `stroke_id`, `end`, `point`, `tangent_deg`, `curvature`, `width_px`, `width_slope`, `region_id`, `group`).
- `completion_hypotheses`: ordered list of `CompletionHypothesis` objects (`id`, `label`, `strategy`, `probability`, `cost_total`, `cost_breakdown`, `pairings`, `unpaired_stubs`, `region_pairings`, `ambiguous_assignments`, `strokes`, `rules`, `inferred_loop_count`).
- `selected_completion`: optional integer index selecting which hypothesis is materialized alongside surviving ink during rendering or variation (`null` renders surviving ink only).

## 6. Protected Groups (`protected_groups`)

`protected_groups` lists stroke/rule group names (for example `["lettering"]`) that must remain invariant during parametric edits (`apply_variation` / `deplume vary`). Combined with `target_groups` (`--target-groups inferred_completion`), users can edit reconstructed flourish loop count, spacing, pressure, or sweep with `0.000 px` deformation of adjacent lettering.

## 7. Style Profiles (`deplume.style_profile.v1` / `v2`)

Reusable penmanship construction constraints are serialized separately from individual drawings as `.style.json` files (`StyleProfile` in `src/deplume/style_profile.py`, with calibrated corpus profiles under `corpus/profiles/offhand_ornamental_v1.style.json` and `offhand_ornamental_v2.style.json`):

- **`kinematics`**: Scale-normalized permissible trajectory bounds ($\tilde{\kappa}_{\mathrm{rms}}$, $\tilde{\kappa}'_{\mathrm{rms}}$, $\log(1+E_{\mathrm{MVC}})$, Elastica energy, turning angles, inflection rates, $\log \tilde{\kappa}$ vs $\log \tilde{\kappa}'$ regression, and 2D Mahalanobis 95% envelope).
- **`nib_dynamics` / `width_regimes`**: Three separated width regimes calibrated against optical ink-mass contours (`regime_1_cyclic_pointed_nib`, `regime_2_open_pressure_envelope`, `regime_3_hairline`), direction-invariant nib-axis angle $\theta_{\mathrm{nib}}$, swell exponent $\gamma$, pressure envelope shape, and curvature-asymmetry coupling.
- **`compact_families` (`v2`)**: Compact transferable intrinsic curvature & continuous-width priors (`whorl_curvature_prior`, `loop_train_curvature_prior` with wobble-free 2-peak wrapped von Mises waveform, and `feather_fan_field_prior`) plus v1 geometric family regressions (`loop_train`, `nested_whorl`, `feather_fan`, `crossings`).
