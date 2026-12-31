---
description: "Exhibition plates of recovered historical flourishes, whorls, loops, fans, procedural compositions, and the dp wing-plume emblem."
hide:
  - navigation
  - toc
---

# Gallery

Every vector plate below is rendered directly from an editable `.deplume.json` specification using Deplume's public rendering API. Toggle **Reveal spines** to inspect the underlying signed-curvature centreline of each stroke, or filter by motif family.

Historical scans shown here are strictly public-domain works with explicit provenance; no private working references are included.

<div class="dp-gallery">

<div class="dp-gallery-controls">
  <div class="dp-filters" role="group" aria-label="Filter gallery plates">
    <button type="button" class="dp-filter-btn" data-filter="all" aria-pressed="true">All</button>
    <button type="button" class="dp-filter-btn" data-filter="historical" aria-pressed="false">Historical sources</button>
    <button type="button" class="dp-filter-btn" data-filter="whorl" aria-pressed="false">Whorls</button>
    <button type="button" class="dp-filter-btn" data-filter="loop" aria-pressed="false">Loops</button>
    <button type="button" class="dp-filter-btn" data-filter="fan" aria-pressed="false">Fans</button>
    <button type="button" class="dp-filter-btn" data-filter="composition" aria-pressed="false">Compositions &amp; emblem</button>
  </div>
  <div class="dp-studio-actions">
    <span data-gallery-count style="font-size:0.71rem;color:var(--md-default-fg-color--light);margin-right:0.35rem;">23 plates</span>
    <button type="button" class="dp-btn" data-action="gallery-spines" aria-pressed="false">Reveal spines</button>
  </div>
</div>

<div class="dp-gallery-grid">

  <!-- Compositions & Emblem -->
  <figure class="dp-plate" data-category="composition">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/comp_double_cartouche_light.svg" alt="Opposed double-whorl cartouche flourish" width="760" height="475">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/comp_double_cartouche_dark.svg" alt="Opposed double-whorl cartouche flourish" width="760" height="475">
      <img class="plate-spine only-light" src="../assets/generated/gallery/comp_double_cartouche_spine_light.svg" alt="" width="760" height="475">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/comp_double_cartouche_spine_dark.svg" alt="" width="760" height="475">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Opposed Double-Whorl Cartouche</strong><span class="dp-plate-kind">Composition</span></div>
      <span>Three first-class intrinsic strokes composed from the calibrated 1896 Dennis style profile.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_double_cartouche_whorls.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/scripts/run_v2_intrinsic_transfer.py">Generator script</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="composition">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/emblem_wing_plume_light.svg" alt="Deplume wing-plume dp monogram emblem" width="760" height="608">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/emblem_wing_plume_dark.svg" alt="Deplume wing-plume dp monogram emblem" width="760" height="608">
      <img class="plate-spine only-light" src="../assets/generated/gallery/emblem_wing_plume_spine_light.svg" alt="" width="760" height="608">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/emblem_wing_plume_spine_dark.svg" alt="" width="760" height="608">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>dp Wing-Plume Emblem</strong><span class="dp-plate-kind">Emblem</span></div>
      <span>Chosen Deplume mark: 8 first-class intrinsic strokes with smooth asymmetric crescent shading and verified export bounds (&lt; 0.085 px).</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/brand/wing_plume/specs/deplume_wing_plume.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/brand/wing_plume/diagnostics/wing_plume_calibration_report.json">Calibration report</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="composition">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/comp_divider_light.svg" alt="Ornamental flourish divider" width="760" height="422">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/comp_divider_dark.svg" alt="Ornamental flourish divider" width="760" height="422">
      <img class="plate-spine only-light" src="../assets/generated/gallery/comp_divider_spine_light.svg" alt="" width="760" height="422">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/comp_divider_spine_dark.svg" alt="" width="760" height="422">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Ornamental Flourish Divider</strong><span class="dp-plate-kind">Composition</span></div>
      <span>Symmetric three-stroke rule divider synthesized in curvature space from <code>offhand_ornamental_v2</code>.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_ornamental_flourish_divider.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/scripts/run_v2_intrinsic_transfer.py">Generator script</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="composition">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/comp_bird_specimen_light.svg" alt="Synthetic ornamental bird flourish specimen" width="760" height="507">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/comp_bird_specimen_dark.svg" alt="Synthetic ornamental bird flourish specimen" width="760" height="507">
      <img class="plate-spine only-light" src="../assets/generated/gallery/comp_bird_specimen_spine_light.svg" alt="" width="760" height="507">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/comp_bird_specimen_spine_dark.svg" alt="" width="760" height="507">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Ornamental Bird Specimen</strong><span class="dp-plate-kind">Procedural</span></div>
      <span>Built-in known-trajectory specimen combining a loop train, nested breast whorl, and sweeping plume fan.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/examples/ornamental_bird_flourish.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/src/deplume/specimens.py">Specimen builder</a>
      </div>
    </figcaption>
  </figure>

  <!-- Loops -->
  <figure class="dp-plate" data-category="loop">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/loops_dennis_outer_light.svg" alt="Reconstructed Dennis 1896 outer-wing 8-loop train" width="760" height="524">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/loops_dennis_outer_dark.svg" alt="Reconstructed Dennis 1896 outer-wing 8-loop train" width="760" height="524">
      <img class="plate-spine only-light" src="../assets/generated/gallery/loops_dennis_outer_spine_light.svg" alt="" width="760" height="524">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/loops_dennis_outer_spine_dark.svg" alt="" width="760" height="524">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Dennis 1896 Outer-Wing Train</strong><span class="dp-plate-kind">Recovered · Loops</span></div>
      <span>Adaptive signed-curvature fit calibrated against opposed optical ink-mass contours of the 1896 scan.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/hero_calibration/d1896_loops_wing_outer_intrinsic_fit.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_1896_swan_flourish_img7876.jpeg">1896 source</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="loop">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/loops_arched_10_light.svg" alt="10-loop arched botanical garland" width="760" height="475">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/loops_arched_10_dark.svg" alt="10-loop arched botanical garland" width="760" height="475">
      <img class="plate-spine only-light" src="../assets/generated/gallery/loops_arched_10_spine_light.svg" alt="" width="760" height="475">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/loops_arched_10_spine_dark.svg" alt="" width="760" height="475">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>10-Loop Arched Garland</strong><span class="dp-plate-kind">Synthesized · Loops</span></div>
      <span>Transferred 2-peak wrapped von Mises loop waveform bent smoothly over an upward arch carrier.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_arched_botanical_loops_10.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/examples/generate_from_intrinsic_profile.py">Runnable example</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="loop">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/loops_s_ribbon_12_light.svg" alt="12-loop S-curved ribbon" width="760" height="475">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/loops_s_ribbon_12_dark.svg" alt="12-loop S-curved ribbon" width="760" height="475">
      <img class="plate-spine only-light" src="../assets/generated/gallery/loops_s_ribbon_12_spine_light.svg" alt="" width="760" height="475">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/loops_s_ribbon_12_spine_dark.svg" alt="" width="760" height="475">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>12-Loop S-Curved Ribbon</strong><span class="dp-plate-kind">Synthesized · Loops</span></div>
      <span>Extended 12-loop train following an inflected S-curve carrier with continuous cyclic nib shade.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_s_curved_ribbon_loops_12.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/scripts/run_v2_intrinsic_transfer.py">Generator script</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="loop">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/loops_eq_5_light.svg" alt="5-loop equal-scale transfer train" width="760" height="422">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/loops_eq_5_dark.svg" alt="5-loop equal-scale transfer train" width="760" height="422">
      <img class="plate-spine only-light" src="../assets/generated/gallery/loops_eq_5_spine_light.svg" alt="" width="760" height="422">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/loops_eq_5_spine_dark.svg" alt="" width="760" height="422">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Equal-Scale 5-Loop Train</strong><span class="dp-plate-kind">Transfer · Loops</span></div>
      <span>Shortened to 5 loops while keeping physical loop geometry and nib rhythm constant.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_equal_scale_5loops.deplume.json">Editable spec</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="loop">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/loops_eq_11_light.svg" alt="11-loop equal-scale transfer train" width="760" height="422">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/loops_eq_11_dark.svg" alt="11-loop equal-scale transfer train" width="760" height="422">
      <img class="plate-spine only-light" src="../assets/generated/gallery/loops_eq_11_spine_light.svg" alt="" width="760" height="422">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/loops_eq_11_spine_dark.svg" alt="" width="760" height="422">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Equal-Scale 11-Loop Train</strong><span class="dp-plate-kind">Transfer · Loops</span></div>
      <span>Extended counterpart to the 5-loop train above, preserving crescent swell and hairline returns.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_equal_scale_11loops.deplume.json">Editable spec</a>
      </div>
    </figcaption>
  </figure>

  <!-- Whorls -->
  <figure class="dp-plate" data-category="whorl">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/whorl_dennis_1896_light.svg" alt="Dennis 1896 breast whorl intrinsic fit" width="760" height="563">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/whorl_dennis_1896_dark.svg" alt="Dennis 1896 breast whorl intrinsic fit" width="760" height="563">
      <img class="plate-spine only-light" src="../assets/generated/gallery/whorl_dennis_1896_spine_light.svg" alt="" width="760" height="563">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/whorl_dennis_1896_spine_dark.svg" alt="" width="760" height="563">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Dennis 1896 Breast Whorl</strong><span class="dp-plate-kind">Recovered · Whorl</span></div>
      <span>Unbroken 2.65-turn nested oval whorl (1,632 px arc) fitted with 27 signed-curvature B-spline coefficients.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/hero_calibration/d1896_whorl_breast_intrinsic_fit.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_1896_swan_flourish_img7876.jpeg">1896 source</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="whorl">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/whorl_swan_breast_light.svg" alt="Compact intrinsic fit of 19th-century swan breast whorl" width="760" height="563">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/whorl_swan_breast_dark.svg" alt="Compact intrinsic fit of 19th-century swan breast whorl" width="760" height="563">
      <img class="plate-spine only-light" src="../assets/generated/gallery/whorl_swan_breast_spine_light.svg" alt="" width="760" height="563">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/whorl_swan_breast_spine_dark.svg" alt="" width="760" height="563">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Swan Lattice Breast Whorl</strong><span class="dp-plate-kind">Recovered · Whorl</span></div>
      <span>Compact harmonic whorl fit (2.79 turns) capturing the subtle upper saddle inflection of the swan specimen.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/intrinsic_corpus/swan_whorl_breast_compact.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/swan_lattice_whorl_img7877.jpeg">Source scan</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="whorl">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/whorl_eagle_breast_light.svg" alt="Compact intrinsic fit of eagle breast whorl" width="760" height="563">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/whorl_eagle_breast_dark.svg" alt="Compact intrinsic fit of eagle breast whorl" width="760" height="563">
      <img class="plate-spine only-light" src="../assets/generated/gallery/whorl_eagle_breast_spine_light.svg" alt="" width="760" height="563">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/whorl_eagle_breast_spine_dark.svg" alt="" width="760" height="563">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Eagle Breast Whorl (Held-Out)</strong><span class="dp-plate-kind">Recovered · Whorl</span></div>
      <span>3.67-turn held-out validation whorl reconstructed from the 19th-century <em>E Pluribus Unum</em> specimen.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/intrinsic_corpus/eagle_whorl_breast_compact.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/eagle_e_pluribus_unum_img7873.jpeg">Source scan</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="whorl">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/whorl_kidney_medallion_light.svg" alt="Nested organic medallion whorl" width="760" height="507">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/whorl_kidney_medallion_dark.svg" alt="Nested organic medallion whorl" width="760" height="507">
      <img class="plate-spine only-light" src="../assets/generated/gallery/whorl_kidney_medallion_spine_light.svg" alt="" width="760" height="507">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/whorl_kidney_medallion_spine_dark.svg" alt="" width="760" height="507">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Kidney-Inflected Medallion</strong><span class="dp-plate-kind">Synthesized · Whorl</span></div>
      <span>3.4-turn continuous organic whorl synthesized from the compact harmonic curvature family.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_kidney_inflected_medallion_4t.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/scripts/run_v2_intrinsic_transfer.py">Generator script</a>
      </div>
    </figcaption>
  </figure>

  <!-- Fans -->
  <figure class="dp-plate" data-category="fan">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/fan_dbird_lower_light.svg" alt="Dennis bird lower feather plume fan field" width="760" height="524">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/fan_dbird_lower_dark.svg" alt="Dennis bird lower feather plume fan field" width="760" height="524">
      <img class="plate-spine only-light" src="../assets/generated/gallery/fan_dbird_lower_spine_light.svg" alt="" width="760" height="524">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/fan_dbird_lower_spine_dark.svg" alt="" width="760" height="524">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Dennis Bird Lower Plume Fan</strong><span class="dp-plate-kind">Recovered · Fan</span></div>
      <span>Graded curved feather fan fitted via Deplume's 2D intrinsic fan field (<code>IntrinsicFanFieldParams</code>).</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/intrinsic_corpus/dbird_fan_lower_fan_field.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_bird_plume_fan_img7874.jpeg">Source scan</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="fan">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/fan_dennis_tail_light.svg" alt="Dennis 1896 horizontal tail feather fan" width="760" height="524">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/fan_dennis_tail_dark.svg" alt="Dennis 1896 horizontal tail feather fan" width="760" height="524">
      <img class="plate-spine only-light" src="../assets/generated/gallery/fan_dennis_tail_spine_light.svg" alt="" width="760" height="524">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/fan_dennis_tail_spine_dark.svg" alt="" width="760" height="524">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Dennis 1896 Tail Feather Fan</strong><span class="dp-plate-kind">Recovered · Fan</span></div>
      <span>Horizontal graduated tail fan reconstructed cleanly without synthetic tip pigtails.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/intrinsic_corpus/d1896_fan_tail_fan_field.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_1896_swan_flourish_img7876.jpeg">1896 source</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="fan">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/fan_swan_wing_light.svg" alt="Swan lattice right wing plume fan" width="760" height="524">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/fan_swan_wing_dark.svg" alt="Swan lattice right wing plume fan" width="760" height="524">
      <img class="plate-spine only-light" src="../assets/generated/gallery/fan_swan_wing_spine_light.svg" alt="" width="760" height="524">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/fan_swan_wing_spine_dark.svg" alt="" width="760" height="524">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Swan Right-Wing Plume Fan</strong><span class="dp-plate-kind">Recovered · Fan</span></div>
      <span>Sweeping wing plumes recovered with asymmetric crescent shading across each stroke's arc.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/fits/intrinsic_corpus/swan_fan_right_wing_fan_field.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/swan_lattice_whorl_img7877.jpeg">Source scan</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="fan">
    <div class="dp-plate-stage">
      <img class="plate-ink only-light" src="../assets/generated/gallery/fan_heraldic_crest_light.svg" alt="11-plume radial heraldic crest fan" width="760" height="475">
      <img class="plate-ink only-dark" src="../assets/generated/gallery/fan_heraldic_crest_dark.svg" alt="11-plume radial heraldic crest fan" width="760" height="475">
      <img class="plate-spine only-light" src="../assets/generated/gallery/fan_heraldic_crest_spine_light.svg" alt="" width="760" height="475">
      <img class="plate-spine only-dark" src="../assets/generated/gallery/fan_heraldic_crest_spine_dark.svg" alt="" width="760" height="475">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Radial Heraldic Crest</strong><span class="dp-plate-kind">Synthesized · Fan</span></div>
      <span>11 newly composed plume strokes radiated from the calibrated 2D fan-field prior.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_radial_heraldic_crest_fan.deplume.json">Editable spec</a>
        <a href="https://github.com/lmmx/deplume/blob/master/scripts/run_v2_intrinsic_transfer.py">Generator script</a>
      </div>
    </figcaption>
  </figure>

  <!-- Public-domain historical sources -->
  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_dennis_1896_swan.jpg" alt="Public-domain 1896 W. E. Dennis swan flourish scan" width="1080" height="745">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Swan Flourish (1896)</strong><span class="dp-plate-kind">Public domain</span></div>
      <span>W. E. Dennis, signed "Dennis Scr" and dated 1896. Primary calibration source for loop trains and breast whorls.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_1896_swan_flourish_img7876.jpeg">Full scan</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/manifest.json">Corpus manifest</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_dennis_bird_fan.jpg" alt="Public-domain W. E. Dennis bird plume fan scan" width="1080" height="847">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Bird Plume Fan</strong><span class="dp-plate-kind">Public domain</span></div>
      <span>W. E. Dennis, signed "Dennis". Source for curved lower feather-plume fan calibration and hairlines.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/dennis_bird_plume_fan_img7874.jpeg">Full scan</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/manifest.json">Corpus manifest</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_eagle_ribbon.jpg" alt="Public-domain 19th-century eagle carrying E Pluribus Unum ribbon" width="736" height="499">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Eagle "E Pluribus Unum"</strong><span class="dp-plate-kind">Public domain</span></div>
      <span>19th-century American off-hand flourishing tradition. Held-out breast whorl and tail fan validation source.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/eagle_e_pluribus_unum_img7873.jpeg">Full scan</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/manifest.json">Corpus manifest</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_swan_lattice.jpg" alt="Public-domain 19th-century swan flourish with lattice whorl" width="736" height="503">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Swan Lattice Whorl</strong><span class="dp-plate-kind">Public domain</span></div>
      <span>19th-century off-hand flourishing specimen on cream ruled paper. Source for swan whorl and wing plume fan.</span>
      <div class="dp-plate-links">
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/swan_lattice_whorl_img7877.jpeg">Full scan</a>
        <a href="https://github.com/lmmx/deplume/blob/master/corpus/sources/manifest.json">Corpus manifest</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_vlp_1605_drawing.jpg" alt="Jan van de Velde Vive la plume original pen drawing 1605" width="1080" height="694">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Vive la plume (1605 drawing)</strong><span class="dp-plate-kind">Rijksmuseum CC0</span></div>
      <span>Jan van de Velde (I), <em>Spieghel der schrijfkonste</em>, RP-P-1896-A-19245-7(V). Used in blind completion tests.</span>
      <div class="dp-plate-links">
        <a href="https://id.rijksmuseum.nl/200614227">Rijksmuseum record</a>
        <a href="https://github.com/lmmx/deplume/blob/master/data/vive_la_plume/provenance.json">Provenance JSON</a>
      </div>
    </figcaption>
  </figure>

  <figure class="dp-plate" data-category="historical">
    <div class="dp-plate-stage is-photo">
      <img src="../assets/generated/gallery/src_vlp_1605_engraving.jpg" alt="Jan van de Velde and Simon Frisius Vive la plume engraving 1605" width="1080" height="766">
    </div>
    <figcaption>
      <div class="dp-plate-head"><strong>Vive la plume (1605 engraving)</strong><span class="dp-plate-kind">Rijksmuseum CC0</span></div>
      <span>Jan van de Velde (I) &amp; Simon Frisius, Plate 20. Strictly withheld until blind predictions were cryptographically frozen.</span>
      <div class="dp-plate-links">
        <a href="https://id.rijksmuseum.nl/200649474">Rijksmuseum record</a>
        <a href="../journal/hybrid-recovery-and-blind-completion/">Blind study</a>
      </div>
    </figcaption>
  </figure>

</div>
</div>
