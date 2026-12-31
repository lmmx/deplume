---
hide:
  - navigation
description: "Public Python API map and complete CLI command reference for deplume."
---

# Reference

All public symbols are re-exported from the top-level `deplume` package (`src/deplume/__init__.py`). This reference is organized by concept—from the editable document schema through pens, intrinsic curvature families, recovery and variation, and SVG rendering.

## Public Python API map

| Domain | Key public symbols | Module |
| --- | --- | --- |
| **Document schema** | `DeplumeDocument`, `CanvasSpec`, `PenSpec`, `StrokeSpec`, `KnotSpec`, `WidthSample`, `TerminalSpec`, `IntrinsicSpineSpec`, `ContinuousWidthSpec`, `CrossingSpec`, `MissingRegionSpec`, `CompletionHypothesis` | `schema.py` |
| **Intrinsic evaluation** | `evaluate_intrinsic_spine_spec`, `evaluate_continuous_width_spec`, `eval_von_mises_loop_waveform` | `intrinsic_eval.py` |
| **Curvature fitting &amp; width** | `compose_intrinsic_curve_from_guides`, `fit_adaptive_curvature_curve`, `measure_opposed_ink_widths_along_spine`, `fit_width_profile_separately`, `integrate_intrinsic_curve`, `intrinsic_curve_to_document`, `separate_width_model_to_spec`, `assemble_continuous_spine_from_doc` | `intrinsic_curve.py` |
| **Intrinsic families** | `CompactWhorlCurvatureParams`, `CompactLoopTrainCurvatureParams`, `IntrinsicFanFieldParams`, `compact_whorl_to_document`, `compact_loop_train_to_document`, `fan_field_to_document`, `fit_compact_whorl_to_spine`, `fit_von_mises_loop_train_to_spine`, `fit_intrinsic_fan_field` | `intrinsic_families.py` |
| **Hobby G2 &amp; rules** | `solve_hobby_spline`, `fit_ellipse_pca`, `LoopTrainRule`, `ContinuousCoilRule`, `FeatherFanRule`, `NestedWhorlRule`, `CrossHatchRule`, `materialize_strokes`, `edit_stroke`, `apply_variation` | `geometry.py`, `procedural.py` |
| **Recovery &amp; completion** | `recover_from_image`, `recover_from_alpha`, `recover_contour_first_from_image`, `recover_contour_first_from_alpha`, `recover_hybrid_from_image`, `recover_hybrid_from_alpha`, `extract_procedural_rules`, `complete_missing_regions` | `recover.py`, `contour_first.py`, `hybrid.py`, `ipm.py`, `complete.py` |
| **Style profiles &amp; synthesis** | `StyleProfile`, `fit_style_profile`, `load_style_profile`, `check_profile_constraints`, `generate_carrier_trajectory`, `synthesize_loop_train_from_profile`, `synthesize_nested_whorl_from_profile`, `synthesize_feather_fan_from_profile`, `synthesize_sweep_from_profile` | `style_profile.py`, `synthesize.py` |
| **Rendering &amp; export** | `expand_document`, `document_to_svg`, `render_document_alpha`, `render_document_rgb`, `render_hybrid_trajectories_rgb`, `render_opposed_contours_rgb`, `make_contact_sheet`, `verify_stroke_export_bounds`, `export_document_animation`, `export_document_animation_json`, `DocumentAnimationSpec`, `StrokeAnimationTrack`, `compute_calligraphic_timing` | `render.py`, `stroke.py`, `animate.py` |
| **Specimens &amp; evaluation** | `SPECIMEN_BUILDERS`, `build_specimen`, `evaluate_recovery_against_gt`, `verify_independent_editability` | `specimens.py`, `evaluate.py` |

## Command-line interface (`deplume`)

| Subcommand | Purpose | Key flags |
| --- | --- | --- |
| `render` | Export a `.deplume.json` to SVG or PNG | `-o`, `--by-identity`, `--show-spines`, `--show-crossings`, `--show-missing`, `--completion-color` |
| `recover` | Recover editable strokes, crossings, and optional rules from a raster | `--method {skeleton,contour_first,hybrid}`, `--frontend {raster,img2bez}`, `--preprocess {adaptive,otsu}`, `--extract-rules`, `--svg`, `--debug-svg` |
| `complete` | Infer ranked continuations into missing regions | `--regions`, `--ranker {v1,joint}`, `--margin`, `--render-dir` |
| `vary` | Generate a controlled parametric variant | `--loop-count`, `--loop-count-delta`, `--spacing`, `--rotation`, `--pressure`, `--sweep`, `--continuous-coil`, `--target-groups`, `--svg` |
| `edit-stroke` | Edit or delete one stroke by ID | `--stroke`, `--dx`, `--dy`, `--rotate`, `--pressure`, `--delete`, `--svg` |
| `resolve-crossing` | Select a continuation hypothesis on an ambiguous crossing | `--crossing`, `--hypothesis` |
| `evaluate` | Score recovery against known-trajectory ground truth | `gt_spec rec_spec`, `-o` |
| `specimen` | List or export built-in synthetic specimens | `--list`, `-o`, `--svg` |
| `check-profile` | Validate a document against a `.style.json` profile | `--profile`, `--motif-kind`, `-o` |
| `synthesize` | Generate a profile-constrained editable flourish | `--profile`, `--motif {loop_train,nested_whorl,feather_fan,sweep}`, `--carrier`, `--count`, `--span`, `--amplitude`, `--sweep`, `--rotation`, `--continuous`, `--svg` |
| `ingest-refs` | Standardize private local reference scans to compact progressive JPEG | `source_dir`, `-o`, `--max-edge`, `--quality` |

Use `deplume <subcommand> --help` for full option defaults and help strings.
