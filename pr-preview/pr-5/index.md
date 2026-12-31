Ornamental Penmanship · Python Library

# deplume

Recover the hand behind the ink, then draw something new.

Turn historical flourishes into editable signed-curvature spines, continuous analytical nib widths, and crisp vector SVG—or compose coherent new curves calibrated to 19th-century penmanship.

[Get started](<https://lmmx.github.io/deplume/pr-preview/pr-5/getting-started/index.md>) [Explore gallery](<https://lmmx.github.io/deplume/pr-preview/pr-5/gallery/index.md>)

Opposed double-whorl cartouche · [editable spec](<https://github.com/lmmx/deplume/blob/master/corpus/transfer/transfer_v2_double_cartouche_whorls.deplume.json>) · ↺ Replay

## Shape a flourish in curvature space

Every combination below is generated directly by Deplume's 2-peak wrapped von Mises curvature integrator and continuous pointed-nib width model, calibrated against the public-domain 1896 W. E. Dennis corpus. Changing **Carrier** or **Shade** morphs the curve in place; changing **Loops** redraws the new topology stroke by stroke.

Carrier

Arched S-ribbon Level

Loops

5 8 12

Shade

Hairline Classic Bold

Redraw Show spine Inspect spec Download SVG

Generated from `offhand_ornamental_v2.style.json`

First-class `IntrinsicSpineSpec` · exact Frenet–Serret offset contours

```
```

## From historical ink to editable SVG

Each stage below traces the same outer-wing loop train from the public-domain 1896 W. E. Dennis specimen into an editable model and a controlled new variation. [See the interactive breakdown →](<https://lmmx.github.io/deplume/pr-preview/pr-5/how-it-works/index.md>)

**1\. Historical ink**1896 W. E. Dennis swan flourish scan, outer-wing loop train.

**2\. Recovered centreline**Ordered continuous spine traced from the raster ink.

**3\. Editable intrinsic stroke**Signed curvature plus continuous pointed-nib shade model.

**4\. Controlled SVG edit**Re-expressed as 10 arched loops with stronger swell.

## Selected plates

A small sampling of new non-bird shapes generated from the calibrated 1896 style profile. Every plate carries its own editable `.deplume.json` specification. [Browse the full gallery →](<https://lmmx.github.io/deplume/pr-preview/pr-5/gallery/index.md>)

**Arched garland**10 loops · von Mises curvature

**S-curved ribbon**12 loops · inflected carrier

**Radial heraldic crest**11 plumes · 2D fan field

**Nested medallion**3.4 turns · harmonic whorl prior

## Where to go

- [Get started](<https://lmmx.github.io/deplume/pr-preview/pr-5/getting-started/index.md>)Install Deplume, compose and mutate your first editable stroke, and run the bundled examples.
- [Gallery](<https://lmmx.github.io/deplume/pr-preview/pr-5/gallery/index.md>)Inspect historical recoveries, whorls, loops, fans, procedural compositions, and the chosen `dp` wing-plume emblem.
- [How it works](<https://lmmx.github.io/deplume/pr-preview/pr-5/how-it-works/index.md>)Step from historical ink through curvature fitting to SVG, and see what is fitted versus generated.
- [Reference](<https://lmmx.github.io/deplume/pr-preview/pr-5/reference/index.md>)Complete guide to the Python API, `deplume.v1` format, pen and width models, intrinsic families, and export.
- [Research journal](<https://lmmx.github.io/deplume/pr-preview/pr-5/journal/index.md>)Accessible accounts of the mathematical modelling, corpus calibration, provenance, and honest limitations.
- [Source on GitHub](<https://github.com/lmmx/deplume>)Browse the library, editable `.deplume.json` specs, public-domain corpus, and MIT licence.
