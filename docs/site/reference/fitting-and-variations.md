---
hide:
  - navigation
description: "Raster recovery architectures, curvature and width fitting, missing-region completion, controlled edits, and style transfer."
---

# Fitting, recovery &amp; variations

Deplume provides three selectable raster recovery architectures, decoupled curvature and width fitting, ambiguity-preserving missing-region completion, and direct editing operators that act on both Hobby G2 and first-class intrinsic strokes.

## Raster recovery architectures

Choose a recovery method via Python or `deplume recover --method ...`:

| Method | Entry point | How it works |
| --- | --- | --- |
| `hybrid` (default recommendation) | `recover_hybrid_from_image` / `recover_hybrid_from_alpha` | Unifies opposed-boundary ribbons (wide shades) with multi-scale Steger/Hessian subpixel intensity ridges (thin hairlines) into single continuous trajectories with smooth regime transitions. |
| `contour_first` | `recover_contour_first_from_image` / `recover_contour_first_from_alpha` | Zero-skeletonization bilateral pairing of opposed subpixel ink boundaries (or optional `img2bez` cubics), explicit `AmbiguousZone` tracking, and K-best continuation preserving sharp cusps. |
| `skeleton` (baseline) | `recover_from_image` / `recover_from_alpha` | Supersampled medial-axis graph extraction, salience spur pruning, H-junction clustering, and multi-hypothesis crossing pairing. |

## Curvature &amp; decoupled width fitting

After recovering an ordered trajectory (`OrderedSpine`), fit the spine and width independently:

1. **Spine fitting**: `fit_adaptive_curvature_curve(ordered_spine, ...)` adaptively inserts knots in signed-curvature space until position RMS, max position error, tangent MAE, and endpoint error meet tolerances.
2. **Width measurement**: `measure_opposed_ink_widths_along_spine(xy, theta, alpha, u=...)` samples optical ink-mass half-widths along normals of the fitted spine.
3. **Width fitting**: `fit_width_profile_separately(ordered_spine, ev, regime=..., wl_target=..., wr_target=...)` fits either `"cyclic_nib"`, `"open_envelope"`, or `"hairline"`, converted to schema via `separate_width_model_to_spec`.
4. **Compact family fitting**: `fit_compact_whorl_to_spine`, `fit_von_mises_loop_train_to_spine`, and `fit_intrinsic_fan_field` compress fitted curves into low-DOF transferable families.

## Missing-region completion (`complete_missing_regions`)

For torn corners or interior holes, `complete_missing_regions(doc, regions, boundary_margin_px=22.0, ranker="joint")` extracts surviving `BoundaryStub` records and ranks competing continuation hypotheses (`CompletionHypothesis`):

- **`ranker="joint"`** (default): scores whole trajectories via Minimum-Variation Curve energy, surviving-arc osculating extrapolation, unsupervised nib-angle width continuity, nested macro-oval alignment, and joint crossing / anti-crossing partition constraints.
- **`ranker="v1"`**: preserved baseline ranker for ablation and comparison.

All candidate hypotheses remain stored inside the document rather than silently discarding alternatives.

## Direct editing &amp; coherent variation

- **`edit_stroke(doc, stroke_id, dx=0.0, dy=0.0, rotate_deg=0.0, pressure_scale=1.0, delete=False)`** — edits or removes a single stroke cleanly across both Hobby and first-class intrinsic strokes.
- **`apply_variation(doc, loop_count=None, loop_count_delta=0, spacing=None, rotation_deg=0.0, pressure_scale=1.0, sweep_scale=1.0, continuous_coil=None, target_groups=None)`** — generates controlled document-wide or group-scoped variants while preserving every group listed in `doc.protected_groups` bit-for-bit.

## Profile-constrained synthesis &amp; validation

Load a calibrated `.style.json` profile (`load_style_profile`) to generate novel forms on arbitrary carriers (`s_curve`, `c_arch`, `spiral_arc`, `wave`, `diagonal_flourish`, `crescent`):

```python
from deplume import load_style_profile, check_profile_constraints

profile = load_style_profile("corpus/profiles/offhand_ornamental_v1.style.json")
report = check_profile_constraints(doc, profile, motif_kind="loop_train")
print(report.overall_score, report.passed)
```

For first-class intrinsic synthesis using `offhand_ornamental_v2.style.json`, see [`examples/generate_from_intrinsic_profile.py`](https://github.com/lmmx/deplume/blob/master/examples/generate_from_intrinsic_profile.py).
