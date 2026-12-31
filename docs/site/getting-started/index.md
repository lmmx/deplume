---
description: "Install deplume, compose and edit your first intrinsic calligraphic stroke, run bundled examples, and tour the CLI."
---

# Get started

Deplume requires Python 3.11 or newer. PNG rasterization uses `cairosvg`, which depends on the system `libcairo2` library; pure SVG export and JSON editing work in Python alone.

## Install

Clone the repository and install in editable mode with development extras:

```sh
git clone https://github.com/lmmx/deplume
cd deplume
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Debian or Ubuntu, if `libcairo2` is not already installed:

```sh
sudo apt-get install -y --no-install-recommends libcairo2
```

Verify your installation with the test suite:

```sh
pytest
```

## Your first editable stroke

This short script ([`examples/first_editable_stroke.py`](https://github.com/lmmx/deplume/blob/master/examples/first_editable_stroke.py)) composes a sweeping plume directly in signed-curvature space, gives it an asymmetric continuous ink envelope, edits its pose and pressure without re-fitting points, checks its SVG cubic export bounds, and writes both SVGs.

```python
from pathlib import Path

from deplume import (
    CanvasSpec,
    ContinuousWidthSpec,
    DeplumeDocument,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    compose_intrinsic_curve_from_guides,
    document_to_svg,
    edit_stroke,
    intrinsic_curve_to_spine_spec,
    verify_stroke_export_bounds,
)

out = Path("examples/output/first_stroke")
out.mkdir(parents=True, exist_ok=True)

pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.8, max_width=20.0, nib_angle_deg=-52.0)
curve = compose_intrinsic_curve_from_guides(
    [(46.0, 206.0), (128.0, 102.0), (264.0, 82.0), (384.0, 114.0), (470.0, 48.0)],
    theta0_deg=-60.0,
    theta1_deg=-46.0,
    n_coeffs=8,
    reg_d1=0.05,
    reg_d2=0.02,
)
stroke = StrokeSpec(
    id="plume",
    group="flourish",
    pen_id="default",
    intrinsic_spine=intrinsic_curve_to_spine_spec(curve, sample_density_per_turn=180),
    continuous_width=ContinuousWidthSpec(
        regime="open_envelope",
        w_hair=1.2,
        env_coeffs=[13.0],
        u_peak=0.38,
        sig_l=0.22,
        sig_r=0.25,
        env_power=1.8,
        asym_swell_bias=0.35,
        dir_blend=0.0,
    ),
    start_terminal=TerminalSpec(kind="taper", taper_fraction=0.10, tip_radius=0.2),
    end_terminal=TerminalSpec(kind="taper", taper_fraction=0.14, tip_radius=0.2),
)
doc = DeplumeDocument(
    name="first_editable_stroke",
    canvas=CanvasSpec(width=520.0, height=260.0, background="#FAF7F0", ink_color="#141316"),
    pens=[pen],
    strokes=[stroke],
)

edited = edit_stroke(doc, "plume", dx=6.0, dy=-8.0, rotate_deg=-7.0, pressure_scale=1.28)
bounds = verify_stroke_export_bounds(doc.strokes[0], pen)

(out / "first_stroke.deplume.json").write_text(doc.to_json(indent=2))
(out / "first_stroke.svg").write_text(document_to_svg(doc))
(out / "first_stroke_edited.svg").write_text(document_to_svg(edited))
print(f"spine max err = {bounds['spine']['pos_max_px']:.4f} px")
```

Run it with:

```sh
python examples/first_editable_stroke.py
```

<div class="plate-pair">
  <figure class="plate-card">
    <div class="plate-stage">
      <img class="only-light" src="../assets/generated/first_stroke_before_light.svg" alt="Initial sweeping plume rendered by first_editable_stroke.py" width="640" height="320">
      <img class="only-dark" src="../assets/generated/first_stroke_before_dark.svg" alt="Initial sweeping plume rendered by first_editable_stroke.py" width="640" height="320">
    </div>
    <figcaption><strong>Before edit</strong> — 8-coefficient signed-curvature spine with <code>open_envelope</code> shade, spine error 0.060 px, edge error 0.071 px.</figcaption>
  </figure>
  <figure class="plate-card">
    <div class="plate-stage">
      <img class="only-light" src="../assets/generated/first_stroke_after_light.svg" alt="Edited sweeping plume with rotation and stronger pressure swell" width="640" height="320">
      <img class="only-dark" src="../assets/generated/first_stroke_after_dark.svg" alt="Edited sweeping plume with rotation and stronger pressure swell" width="640" height="320">
    </div>
    <figcaption><strong>After <code>edit_stroke(...)</code></strong> — rotated −7°, translated (+6, −8) px, and scaled to 1.28× pressure with exact JSON round-trip.</figcaption>
  </figure>
</div>

## Run the bundled public examples

All four public examples run end-to-end in CI on every push and pull request:

```sh
# 1. Compose, edit, verify export bounds, and export a single intrinsic plume
python examples/first_editable_stroke.py

# 2. Extract from raster -> fit curvature & width -> edit -> SVG/PNG compare
python examples/end_to_end_intrinsic_workflow.py

# 3. Synthesize a first-class 10-loop arched garland from StyleProfile v2
python examples/generate_from_intrinsic_profile.py

# 4. Synthesize a novel flourish constrained by StyleProfile v1
python examples/generate_from_style_profile.py
```

Outputs are written under `examples/output/` (gitignored).

## Command-line quick tour

The `deplume` entry point exposes recovery, editing, variation, rendering, and profile synthesis without writing Python:

```sh
# List and export built-in synthetic specimens
deplume specimen --list
deplume specimen ornamental_bird_flourish -o bird.deplume.json --svg bird.svg

# Render to SVG or PNG (with optional diagnostic overlays)
deplume render bird.deplume.json -o bird.png
deplume render bird.deplume.json -o bird_spines.svg --by-identity --show-spines --show-crossings

# Recover editable strokes from a raster image (hybrid, contour_first, or skeleton baseline)
deplume recover bird.png -o recovered.deplume.json --method hybrid --svg recovered.svg

# Edit a single stroke or vary an entire document
deplume edit-stroke recovered.deplume.json --stroke s001 --dx 20 --dy -24 --pressure 1.4 -o edited.deplume.json
deplume vary bird.deplume.json --loop-count 12 --pressure 1.35 --rotation 8 -o bird_var.deplume.json --svg bird_var.svg

# Synthesize a new flourish constrained by a calibrated style profile
deplume synthesize --profile corpus/profiles/offhand_ornamental_v1.style.json \
  --motif loop_train --carrier s_curve --count 9 -o novel.deplume.json --svg novel.svg
```

See the [API & CLI reference](../reference/index.md) for every subcommand and option, or step through [How it works](../how-it-works/index.md) to see the underlying representation.
