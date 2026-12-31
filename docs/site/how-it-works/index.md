---
description: "Visual trace from historical ink to recovered centreline, intrinsic curvature and continuous width, editable stroke, and SVG."
hide:
  - navigation
---

# How it works

Most vectorizers trace the outer *silhouette* of ink. The result is crisp to look at, but brittle to edit: widening a nib swell, adding two loops, or bending a ribbon destroys the stroke rhythm. Deplume instead recovers the underlying **pen trajectory and pressure law**, stores them directly inside `.deplume.json`, and expands the outline analytically on demand.

## The five-stage pipeline

Step through the outer-wing loop train of the public-domain 1896 W. E. Dennis specimen. On stages 2 and 4, toggle **Overlay historical ink** to inspect how closely the recovered spine and fitted stroke register against the original scan.

<div class="dp-pipeline">
  <div class="dp-stage-tabs" role="tablist" aria-label="Pipeline stages">
    <button type="button" role="tab" aria-selected="true"><span>Stage 1</span>Historical ink</button>
    <button type="button" role="tab" aria-selected="false"><span>Stage 2</span>Centreline</button>
    <button type="button" role="tab" aria-selected="false"><span>Stage 3</span>Curvature &amp; width</button>
    <button type="button" role="tab" aria-selected="false"><span>Stage 4</span>Editable stroke</button>
    <button type="button" role="tab" aria-selected="false"><span>Stage 5</span>SVG variation</button>
  </div>

  <div class="dp-pipeline-viewport">
    <div class="dp-stage-panel" data-ref-overlay="false" data-caption='<span class="dp-badge">Source</span><strong>Public-domain 1896 W. E. Dennis scan.</strong> Outer-wing 8-loop train cropped from <code>dennis_1896_swan_flourish_img7876.jpeg</code> at [1280, 340, 1650, 660]. No private references are used.'>
      <img src="../assets/generated/dennis_1896_crop.jpg" alt="1896 W. E. Dennis outer-wing 8-loop crop" width="740" height="640">
    </div>

    <div class="dp-stage-panel" hidden data-ref-overlay="true" data-caption='<span class="dp-badge dp-badge--fitted">Recovered</span><strong>Ordered unweighted centreline.</strong> Traced from the raster ink using Deplume&apos;s recovery pipeline and assembled into a single continuous ordered spine before any width fitting happens.'>
      <img class="dp-ref-underlay" src="../assets/generated/dennis_1896_crop.jpg" alt="" width="740" height="640">
      <img class="only-light" src="../assets/generated/pipeline_centreline_light.svg" alt="Recovered continuous unweighted centreline" width="740" height="640">
      <img class="only-dark" src="../assets/generated/pipeline_centreline_dark.svg" alt="Recovered continuous unweighted centreline" width="740" height="640">
    </div>

    <div class="dp-stage-panel is-wide" hidden data-ref-overlay="false" data-caption='<span class="dp-badge dp-badge--fitted">Fitted</span><strong>Signed curvature κ̃(u) and continuous half-widths w<sub>L</sub>(u), w<sub>R</sub>(u).</strong> Evaluated directly from <code>d1896_loops_wing_outer_intrinsic_fit.deplume.json</code>. Separating trajectory curvature from optical ink-mass width stops thick swells from pulling the spine off course.'>
      <img class="only-light" src="../assets/generated/pipeline_intrinsic_curves_light.svg" alt="Plot of intrinsic signed curvature and continuous left/right half-widths" width="760" height="320">
      <img class="only-dark" src="../assets/generated/pipeline_intrinsic_curves_dark.svg" alt="Plot of intrinsic signed curvature and continuous left/right half-widths" width="760" height="320">
    </div>

    <div class="dp-stage-panel" hidden data-ref-overlay="true" data-caption='<span class="dp-badge dp-badge--fitted">Fitted</span><strong>First-class editable stroke.</strong> Stored as exact <code>IntrinsicSpineSpec</code> + <code>ContinuousWidthSpec</code> in JSON and expanded through Frenet–Serret offsets into adaptive cubic SVG contours—never flattened back to lossy point-only splines.'>
      <img class="dp-ref-underlay" src="../assets/generated/dennis_1896_crop.jpg" alt="" width="740" height="640">
      <img class="only-light" src="../assets/generated/pipeline_fitted_light.svg" alt="Fitted first-class intrinsic variable-width stroke" width="740" height="640">
      <img class="only-dark" src="../assets/generated/pipeline_fitted_dark.svg" alt="Fitted first-class intrinsic variable-width stroke" width="740" height="640">
    </div>

    <div class="dp-stage-panel" hidden data-ref-overlay="false" data-caption='<span class="dp-badge dp-badge--generated">Generated</span><strong>Controlled edit &amp; SVG export.</strong> Mutating the compact loop-train model via <code>apply_variation(compact_doc, loop_count=10, pressure_scale=1.35, rotation_deg=-10.0)</code> produces a coherent 10-loop arched variant with the same crescent swells and hairline returns.'>
      <img class="only-light" src="../assets/generated/pipeline_edited_10loop_light.svg" alt="Edited 10-loop arched variant rendered to SVG" width="740" height="640">
      <img class="only-dark" src="../assets/generated/pipeline_edited_10loop_dark.svg" alt="Edited 10-loop arched variant rendered to SVG" width="740" height="640">
    </div>
  </div>

  <div class="dp-pipeline-footer">
    <p class="dp-pipeline-caption"></p>
    <button type="button" class="dp-btn" data-action="toggle-ref" aria-pressed="false">Overlay historical ink</button>
  </div>
</div>

## What is fitted versus what is generated

Deplume draws a crisp boundary between evidence recovered from pixels, mathematical parameters fitted to that evidence, and new curves synthesized from compact priors:

| Stage | Status | Source of truth | Examples in Deplume |
| --- | --- | --- | --- |
| **Raster ink &amp; contours** | Observed | Input pixels (public-domain scans or synthetic rasters) | Opposed ink boundaries, Steger/Hessian subpixel ridges, optical ink-mass profiles |
| **Centrelines &amp; crossings** | Recovered | Evidence-backed continuity &amp; width pairing | `recover_hybrid_from_image`, `recover_contour_first_from_image`, `CrossingSpec` hypotheses |
| **Curvature &amp; width laws** | Fitted | Least-squares fit to recovered ordered spine &amp; opposed ink mass | `IntrinsicSpineSpec` (`bspline_kappa`), `ContinuousWidthSpec` (`cyclic_nib`, `open_envelope`) |
| **Corpus style priors** | Summarized | Distribution across audited clean motifs (`corpus/profiles/`) | `StyleProfile` (`offhand_ornamental_v1`, `v2`): nib axis, swell exponent, loop waveform |
| **New shapes &amp; edits** | Generated | Analytic integration of compact parameters | `compact_loop_train`, `compact_whorl`, `apply_variation`, `edit_stroke`, missing-region completions |

## Controlled edits side-by-side

Because Deplume retains intrinsic geometry and grouping metadata inside every `.deplume.json`, edits act on the calligraphic construction rather than warping triangles or pixels.

<div class="dp-compare">
  <div class="dp-compare-tabs" role="tablist" aria-label="Controlled edit examples">
    <button type="button" role="tab" aria-selected="true">Equal-scale loops (5 / 8 / 11)</button>
    <button type="button" role="tab" aria-selected="false">Direct stroke edit</button>
    <button type="button" role="tab" aria-selected="false">Protected-group edit</button>
  </div>

  <div class="dp-compare-panel">
    <div class="dp-compare-grid dp-compare-grid--3">
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_loops_5_light.svg" alt="5-loop train at shared physical scale" width="680" height="220">
          <img class="only-dark" src="../assets/generated/edit_loops_5_dark.svg" alt="5-loop train at shared physical scale" width="680" height="220">
        </div>
        <figcaption><strong>5 loops</strong> — shared physical scale</figcaption>
      </figure>
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_loops_8_light.svg" alt="8-loop train at shared physical scale" width="680" height="220">
          <img class="only-dark" src="../assets/generated/edit_loops_8_dark.svg" alt="8-loop train at shared physical scale" width="680" height="220">
        </div>
        <figcaption><strong>8 loops</strong> — baseline rhythm</figcaption>
      </figure>
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_loops_11_light.svg" alt="11-loop train at shared physical scale" width="680" height="220">
          <img class="only-dark" src="../assets/generated/edit_loops_11_dark.svg" alt="11-loop train at shared physical scale" width="680" height="220">
        </div>
        <figcaption><strong>11 loops</strong> — extended, same nib swell</figcaption>
      </figure>
    </div>
    <pre class="dp-compare-code"><code># Physical loop pitch stays constant when changing loop_count:
length = base_length * (n_loops / base_n_loops)
doc = compact_loop_train_to_document(params, canvas, width_model=w_spec, pen=pen)</code></pre>
  </div>

  <div class="dp-compare-panel" hidden>
    <div class="dp-compare-grid dp-compare-grid--2">
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_direct_before_light.svg" alt="Original sweeping plume before edit" width="640" height="320">
          <img class="only-dark" src="../assets/generated/edit_direct_before_dark.svg" alt="Original sweeping plume before edit" width="640" height="320">
        </div>
        <figcaption><strong>Before</strong> — <code>pressure_scale=1.0</code>, <code>rotate=0°</code></figcaption>
      </figure>
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_direct_after_light.svg" alt="Edited sweeping plume after edit_stroke" width="640" height="320">
          <img class="only-dark" src="../assets/generated/edit_direct_after_dark.svg" alt="Edited sweeping plume after edit_stroke" width="640" height="320">
        </div>
        <figcaption><strong>After</strong> — <code>pressure_scale=1.28</code>, <code>rotate=−7°</code></figcaption>
      </figure>
    </div>
    <pre class="dp-compare-code"><code>edited = edit_stroke(doc, "plume", dx=6.0, dy=-8.0, rotate_deg=-7.0, pressure_scale=1.28)</code></pre>
  </div>

  <div class="dp-compare-panel" hidden>
    <div class="dp-compare-grid dp-compare-grid--2">
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_protected_before_light.svg" alt="7-loop flourish above protected anchor stroke" width="640" height="290">
          <img class="only-dark" src="../assets/generated/edit_protected_before_dark.svg" alt="7-loop flourish above protected anchor stroke" width="640" height="290">
        </div>
        <figcaption><strong>Before</strong> — 7 loops (<span class="dp-swatch dp-swatch--editable"></span>editable) · <span class="dp-swatch dp-swatch--protected"></span>protected</figcaption>
      </figure>
      <figure class="dp-compare-item">
        <div class="plate-box">
          <img class="only-light" src="../assets/generated/edit_protected_after_light.svg" alt="10-loop flourish with identical protected anchor stroke" width="640" height="290">
          <img class="only-dark" src="../assets/generated/edit_protected_after_dark.svg" alt="10-loop flourish with identical protected anchor stroke" width="640" height="290">
        </div>
        <figcaption><strong>After</strong> — 10 loops, 1.35× shade · <strong>0.000 px</strong> drift on protected group</figcaption>
      </figure>
    </div>
    <pre class="dp-compare-code"><code>varied = apply_variation(doc, loop_count=10, pressure_scale=1.35, target_groups=["flourish"])
assert varied.strokes[0].model_dump() == doc.strokes[0].model_dump()  # exact invariance</code></pre>
  </div>
</div>

## Negative-space cutouts &amp; layering

Calligraphic monograms and overlapping flourishes often need crisp white counters or interlacing gaps. Every `StrokeSpec` carries an integer `z_order` and `polarity: "ink" | "cutout"`. On solid backgrounds Deplume renders strokes strictly in `z_order` painter's order; on transparent SVG exports it automatically emits layered z-ordered `<mask>` groups so cutouts stay truly transparent against any backdrop.

Next: explore the full [Reference](../reference/index.md) or read the [Research journal](../journal/index.md) behind these design choices.
