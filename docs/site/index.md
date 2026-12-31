---
description: "Inverse procedural modelling and synthesis of ornamental penmanship from variable-width strokes."
hide:
  - navigation
  - toc
---
<div class="home-hero" markdown>

<div class="home-copy" markdown>

Ornamental Penmanship · Python Library
{ .home-kicker }

# deplume

Recover the hand behind the ink, then draw something new.
{ .home-tagline }

Turn historical flourishes into editable signed-curvature spines, continuous analytical nib widths, and crisp vector SVG—or compose coherent new curves calibrated to 19th-century penmanship.

[Get started](getting-started/index.md){ .start }
[Explore gallery](gallery/index.md)
{ .home-actions }

</div>

<figure class="home-art dp-hero-player" data-anim="assets/generated/hero_animation.json">
  <div class="dp-hero-stage">
    <img class="dp-hero-fallback only-light" src="assets/generated/hero_cartouche_light.svg" alt="Opposed double-whorl cartouche flourish synthesized in intrinsic curvature space by Deplume" width="960" height="480">
    <img class="dp-hero-fallback only-dark" src="assets/generated/hero_cartouche_dark.svg" alt="Opposed double-whorl cartouche flourish synthesized in intrinsic curvature space by Deplume" width="960" height="480">
  </div>
  <figcaption>Opposed double-whorl cartouche <span class="dp-hero-links">· <a href="https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_double_cartouche_whorls.deplume.json">editable spec</a> · <button type="button" class="dp-replay-btn" data-action="replay" aria-label="Replay cartouche drawing animation">↺ Replay</button></span></figcaption>
</figure>

</div>

## Shape a flourish in curvature space

Every combination below is generated directly by Deplume's 2-peak wrapped von Mises curvature integrator and continuous pointed-nib width model, calibrated against the public-domain 1896 W. E. Dennis corpus. Changing **Carrier** or **Shade** morphs the curve in place; changing **Loops** redraws the new topology stroke by stroke.

<div class="dp-studio" data-src="assets/generated/studio_data.json">
  <div class="dp-studio-stage">
    <img class="only-light" src="assets/generated/transfer_01_arched_garland_light.svg" alt="10-loop arched garland synthesized by Deplume" width="720" height="450">
    <img class="only-dark" src="assets/generated/transfer_01_arched_garland_dark.svg" alt="10-loop arched garland synthesized by Deplume" width="720" height="450">
  </div>
  <div class="dp-studio-bar">
    <div class="dp-control-groups">
      <div class="dp-control">
        <span class="dp-control-label">Carrier</span>
        <div class="dp-pills" data-group="carrier" role="group" aria-label="Carrier shape">
          <button type="button" data-value="arched" aria-pressed="true">Arched</button>
          <button type="button" data-value="s_ribbon" aria-pressed="false">S-ribbon</button>
          <button type="button" data-value="horizontal" aria-pressed="false">Level</button>
        </div>
      </div>
      <div class="dp-control">
        <span class="dp-control-label">Loops</span>
        <div class="dp-pills" data-group="loops" role="group" aria-label="Loop count">
          <button type="button" data-value="5" aria-pressed="false">5</button>
          <button type="button" data-value="8" aria-pressed="true">8</button>
          <button type="button" data-value="12" aria-pressed="false">12</button>
        </div>
      </div>
      <div class="dp-control">
        <span class="dp-control-label">Shade</span>
        <div class="dp-pills" data-group="pressure" role="group" aria-label="Nib pressure">
          <button type="button" data-value="0.60" aria-pressed="false">Hairline</button>
          <button type="button" data-value="1.00" aria-pressed="true">Classic</button>
          <button type="button" data-value="1.40" aria-pressed="false">Bold</button>
        </div>
      </div>
    </div>
    <div class="dp-studio-actions">
      <button type="button" class="dp-btn" data-action="redraw">Redraw</button>
      <button type="button" class="dp-btn" data-action="spine" aria-pressed="false">Show spine</button>
      <button type="button" class="dp-btn" data-action="spec" aria-pressed="false">Inspect spec</button>
      <button type="button" class="dp-btn" data-action="download">Download SVG</button>
    </div>
  </div>
  <div class="dp-studio-meta">
    <div class="dp-studio-metrics">
      <span>Generated from <code>offhand_ornamental_v2.style.json</code></span>
    </div>
    <span>First-class <code>IntrinsicSpineSpec</code> · exact Frenet–Serret offset contours</span>
  </div>
  <pre class="dp-studio-spec" hidden></pre>
</div>

## From historical ink to editable SVG

Each stage below traces the same outer-wing loop train from the public-domain 1896 W. E. Dennis specimen into an editable model and a controlled new variation. [See the interactive breakdown →](how-it-works/index.md)

<div class="pipeline-strip">
  <figure class="pipeline-plate">
    <a class="plate-frame is-photo" href="how-it-works/">
      <img src="assets/generated/dennis_1896_crop.jpg" alt="Public-domain 1896 W. E. Dennis outer-wing 8-loop penmanship crop" width="740" height="640">
    </a>
    <figcaption><strong>1. Historical ink</strong>1896 W. E. Dennis swan flourish scan, outer-wing loop train.</figcaption>
  </figure>
  <figure class="pipeline-plate">
    <a class="plate-frame" href="how-it-works/">
      <img class="only-light" src="assets/generated/pipeline_centreline_light.svg" alt="Recovered continuous unweighted centreline trajectory" width="740" height="640">
      <img class="only-dark" src="assets/generated/pipeline_centreline_dark.svg" alt="Recovered continuous unweighted centreline trajectory" width="740" height="640">
    </a>
    <figcaption><strong>2. Recovered centreline</strong>Ordered continuous spine traced from the raster ink.</figcaption>
  </figure>
  <figure class="pipeline-plate">
    <a class="plate-frame" href="how-it-works/">
      <img class="only-light" src="assets/generated/pipeline_fitted_light.svg" alt="Fitted intrinsic variable-width stroke" width="740" height="640">
      <img class="only-dark" src="assets/generated/pipeline_fitted_dark.svg" alt="Fitted intrinsic variable-width stroke" width="740" height="640">
    </a>
    <figcaption><strong>3. Editable intrinsic stroke</strong>Signed curvature plus continuous pointed-nib shade model.</figcaption>
  </figure>
  <figure class="pipeline-plate">
    <a class="plate-frame" href="how-it-works/">
      <img class="only-light" src="assets/generated/pipeline_edited_10loop_light.svg" alt="Edited 10-loop arched variant rendered to SVG" width="740" height="640">
      <img class="only-dark" src="assets/generated/pipeline_edited_10loop_dark.svg" alt="Edited 10-loop arched variant rendered to SVG" width="740" height="640">
    </a>
    <figcaption><strong>4. Controlled SVG edit</strong>Re-expressed as 10 arched loops with stronger swell.</figcaption>
  </figure>
</div>

## Selected plates

A small sampling of new non-bird shapes generated from the calibrated 1896 style profile. Every plate carries its own editable `.deplume.json` specification. [Browse the full gallery →](gallery/index.md)

<div class="exhibit-grid">
  <figure class="exhibit-card">
    <a class="plate-frame" href="gallery/">
      <img class="only-light" src="assets/generated/transfer_01_arched_garland_light.svg" alt="10-loop arched botanical garland" width="720" height="450">
      <img class="only-dark" src="assets/generated/transfer_01_arched_garland_dark.svg" alt="10-loop arched botanical garland" width="720" height="450">
    </a>
    <figcaption><strong>Arched garland</strong><span>10 loops · von Mises curvature</span></figcaption>
  </figure>
  <figure class="exhibit-card">
    <a class="plate-frame" href="gallery/">
      <img class="only-light" src="assets/generated/transfer_02_s_curved_ribbon_light.svg" alt="12-loop S-curved ribbon" width="720" height="450">
      <img class="only-dark" src="assets/generated/transfer_02_s_curved_ribbon_dark.svg" alt="12-loop S-curved ribbon" width="720" height="450">
    </a>
    <figcaption><strong>S-curved ribbon</strong><span>12 loops · inflected carrier</span></figcaption>
  </figure>
  <figure class="exhibit-card">
    <a class="plate-frame" href="gallery/">
      <img class="only-light" src="assets/generated/transfer_03_heraldic_crest_light.svg" alt="11-plume radial heraldic crest fan" width="720" height="450">
      <img class="only-dark" src="assets/generated/transfer_03_heraldic_crest_dark.svg" alt="11-plume radial heraldic crest fan" width="720" height="450">
    </a>
    <figcaption><strong>Radial heraldic crest</strong><span>11 plumes · 2D fan field</span></figcaption>
  </figure>
  <figure class="exhibit-card">
    <a class="plate-frame" href="gallery/">
      <img class="only-light" src="assets/generated/transfer_04_nested_medallion_light.svg" alt="Nested organic medallion whorl" width="720" height="450">
      <img class="only-dark" src="assets/generated/transfer_04_nested_medallion_dark.svg" alt="Nested organic medallion whorl" width="720" height="450">
    </a>
    <figcaption><strong>Nested medallion</strong><span>3.4 turns · harmonic whorl prior</span></figcaption>
  </figure>
</div>

## Where to go

<ul class="home-directory">
  <li><a href="getting-started/">Get started</a>Install Deplume, compose and mutate your first editable stroke, and run the bundled examples.</li>
  <li><a href="gallery/">Gallery</a>Inspect historical recoveries, whorls, loops, fans, procedural compositions, and the chosen <code>dp</code> wing-plume emblem.</li>
  <li><a href="how-it-works/">How it works</a>Step from historical ink through curvature fitting to SVG, and see what is fitted versus generated.</li>
  <li><a href="reference/">Reference</a>Complete guide to the Python API, <code>deplume.v1</code> format, pen and width models, intrinsic families, and export.</li>
  <li><a href="journal/">Research journal</a>Accessible accounts of the mathematical modelling, corpus calibration, provenance, and honest limitations.</li>
  <li><a href="https://github.com/lmmx/deplume">Source on GitHub</a>Browse the library, editable <code>.deplume.json</code> specs, public-domain corpus, and MIT licence.</li>
</ul>
