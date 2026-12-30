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

## 2. Spines, Continuous Width, and Terminals (`strokes`)

Each `StrokeSpec` stores:
- `knots`: compact John Hobby (1986) $G^2$ cubic spline knots `(x, y, pressure, wl, wr, point_type, in_angle_deg, out_angle_deg, tension_in, tension_out)`.
- `closed`: when `true`, solves Hobby's cyclic tridiagonal $G^2$ system directly for seamless closed loops (emitting outer + reversed inner contours).
- `width_profile`: optional decoupled list of `{u, wl, wr}` samples (`u ∈ [0, 1]`) interpolated via $C^2$ natural (or periodic) cubic splines so pressure swells are independent of spine geometry knots.
- `start_terminal`, `end_terminal`: `"taper"` (smooth pointed hairline entry/exit), `"round"`, `"flat"`, or `"teardrop"` (integrated $G^1$ tangent-blended elliptical bulb).
- Inner-offset curvature clamping automatically prevents self-intersecting bowties on tight loops where offset radius approaches radius of curvature $R = 1/|\kappa|$.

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

## 7. Style Profiles (`deplume.style_profile.v1`)

Reusable penmanship construction constraints are serialized separately from individual drawings as `.style.json` files (`StyleProfile` in `src/deplume/style_profile.py`):

- **`kinematics`**: Scale-normalized permissible trajectory bounds ($\tilde{\kappa}_{\mathrm{rms}}$, $\tilde{\kappa}'_{\mathrm{rms}}$, $\log(1+E_{\mathrm{MVC}})$, Elastica energy, turning angles, inflection rates, $\log \tilde{\kappa}$ vs $\log \tilde{\kappa}'$ regression, and 2D Mahalanobis 95% envelope).
- **`nib_dynamics`**: Direction-invariant nib-axis angle $\theta_{\mathrm{nib}}$ (with uncertainty), swell exponent $\gamma$, dynamic contrast ratio, pressure envelope shape (`peak_width_u`, `swell_fwhm_u`, `swell_skewness`), terminal tapers, two-factor motion-width law (direction + curvature), and direction-invariant asymmetry-vs-signed-curvature regression.
- **`loop_train`**, **`nested_whorl`**, **`feather_fan`**: Fitted procedural family parameter distributions (`UncertainParam` with mean, std, median, `q10`/`q90`, 95% CI, and sample count `n`) plus cross-parameter `CorrelatedLaw` regressions (`pitch_vs_rx`, `width_vs_rx`, `drift_vs_scale_step`, `arch_vs_length`, `width_vs_length`).
- **`crossings`**: Inter-stroke crossing angle distribution, crossing width contrast, and near-endpoint transition continuity.
