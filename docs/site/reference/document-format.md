---
hide:
  - navigation
description: "Specification of the editable deplume.v1 JSON document format, crossings, missing regions, protected groups, and style profiles."
---

# Document format (`deplume.v1`)

A Deplume document (`.deplume.json`) is a compact, human-editable Pydantic v2 JSON representation of ornamental penmanship. It stores pens, strokes (either legacy Hobby G2 knot chains or first-class intrinsic signed-curvature specifications), explicit crossing hypotheses, procedural rules, missing regions, and protected group lists.

## Top-level structure

```json
{
  "schema_version": "deplume.v1",
  "name": "ornamental_bird_flourish",
  "description": "...",
  "canvas": {
    "width": 960,
    "height": 640,
    "units": "px",
    "background": "#FAF7F0",
    "ink_color": "#141316"
  },
  "pens": [],
  "strokes": [],
  "rules": [],
  "crossings": [],
  "missing_regions": [],
  "boundary_stubs": [],
  "completion_hypotheses": [],
  "selected_completion": null,
  "protected_groups": [],
  "metadata": {}
}
```

Load, validate, and serialize documents directly in Python:

```python
from deplume import DeplumeDocument

doc = DeplumeDocument.load("examples/ornamental_bird_flourish.deplume.json")
json_text = doc.to_json(indent=2)
reloaded = DeplumeDocument.model_validate_json(json_text)
```

## Stroke geometry, polarity, and layering

Each `StrokeSpec` supports two spine representations (see [Intrinsic families](intrinsic-families.md)):

- **First-class intrinsic strokes** (`intrinsic_spine` + `continuous_width`): store signed curvature κ̃(u) and continuous analytical width parameters verbatim, avoiding lossy point-only spline refits.
- **Hobby G2 knot strokes** (`knots` + optional `width_profile`): store compact `(x, y, pressure, wl, wr, point_type, in_angle_deg, out_angle_deg, tension_in, tension_out)` knots solved by John Hobby's (1986) algorithm, with optional decoupled `{u, wl, wr}` width samples.

Every stroke also carries:

- `id` and `group`: used by `edit_stroke` and `apply_variation(..., target_groups=...)`.
- `pen_id`: references an entry in `pens`.
- `polarity`: `"ink"` (default) or `"cutout"` for non-destructive negative-space carving.
- `z_order`: integer layering order applied during painter's rendering and transparent SVG `<mask>` composition.
- `width_scale`: multiplicative stroke pressure/width scale adjusted directly by `edit_stroke` and `apply_variation`.
- `start_terminal` / `end_terminal`: `TerminalSpec` (`"taper"`, `"round"`, `"flat"`, or `"teardrop"`).

## Crossings &amp; preserved ambiguity (`crossings`)

Opaque ink intersections recovered from rasters are stored as first-class `CrossingSpec` objects instead of being silently baked into arbitrary cuts:

```json
{
  "id": "x000",
  "center": [260.0, 180.0],
  "radius": 6.4,
  "kind": "grazing_contact",
  "arms": [
    {
      "arm_id": "f0000:end",
      "fragment_id": "f0000",
      "end": "end",
      "entry_point": [248.1, 174.2],
      "tangent_deg": -155.3,
      "curvature": 0.002,
      "width_px": 5.9
    }
  ],
  "hypotheses": [
    {
      "label": "pass_through",
      "pairs": [["f0000:end", "f0003:start"], ["f0001:end", "f0002:start"]],
      "unpaired": [],
      "total_cost": 0.42,
      "probability": 0.58
    }
  ],
  "selected_hypothesis": 0,
  "entropy": 0.49,
  "ambiguous": true
}
```

- `entropy` is the normalized Shannon entropy over the candidate decompositions.
- `ambiguous: true` flags crossings below the posterior confidence threshold (`p0 < 0.78` or `p0 - p1 < 0.35`).
- Switch hypotheses in JSON or with `deplume resolve-crossing`.

## Missing regions &amp; completion hypotheses

Damaged or masked specimens store explicit regions and competing continuations:

- `missing_regions`: `MissingRegionSpec` polygons (`id`, `label`, `polygon`, `kind` such as `"torn_corner"`, `"paper_hole"`, or `"synthetic_mask"`).
- `boundary_stubs`: `BoundaryStub` records where surviving strokes meet a missing-region edge (`stub_id`, `stroke_id`, `end`, `point`, `tangent_deg`, `curvature`, `width_px`, `width_slope`, `region_id`, `group`).
- `completion_hypotheses`: ranked `CompletionHypothesis` entries (`id`, `label`, `strategy`, `probability`, `cost_total`, `cost_breakdown`, `pairings`, `unpaired_stubs`, `region_pairings`, `ambiguous_assignments`, `strokes`, `rules`, `inferred_loop_count`).
- `selected_completion`: optional integer index activating one hypothesis alongside surviving ink (`null` renders surviving ink only).

## Protected groups (`protected_groups`)

`protected_groups` names groups (such as `["lettering"]` or `["lettering_anchor"]`) that must remain invariant during parametric variations. Combined with `target_groups`, edits reshape flourishes while leaving adjacent lettering untouched.

## Style profiles (`.style.json`)

Corpus-calibrated penmanship priors are serialized separately from individual drawings (`StyleProfile` in `src/deplume/style_profile.py`). Published profiles live under `corpus/profiles/`:

- `offhand_ornamental_v1.style.json`: kinematic envelope, nib dynamics, and geometric family regressions.
- `offhand_ornamental_v2.style.json`: three separated optical ink-mass width regimes (`regime_1_cyclic_pointed_nib`, `regime_2_open_pressure_envelope`, `regime_3_hairline`) plus compact transferable intrinsic curvature priors (`whorl_curvature_prior`, `loop_train_curvature_prior` with 2-peak wrapped von Mises waveform, and `feather_fan_field_prior`).
