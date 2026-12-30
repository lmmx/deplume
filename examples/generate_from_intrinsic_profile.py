"""Minimal runnable example: load StyleProfile v2 and synthesize an editable variable-width
calligraphic trajectory (10-loop curved flourish garland) using intrinsic curvature integration.

Usage:
    python examples/generate_from_intrinsic_profile.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from deplume import (
    CanvasSpec,
    CompactLoopTrainCurvatureParams,
    SeparateWidthModel,
    compact_eval_to_document,
    document_to_svg,
    edit_stroke,
    eval_compact_loop_train,
    eval_separate_width_model,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "examples" / "output"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prof = json.loads(PROFILE_PATH.read_text())

    lp_prior = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm_prior = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]

    # Synthesize a new 10-loop arched garland (never present in any reference specimen!)
    n_loops = 10
    params = CompactLoopTrainCurvatureParams(
        x0=80.0,
        y0=340.0,
        theta0=math.radians(-62.0),
        length=float(lp_prior["length"]) * (n_loops / float(lp_prior["n_loops"])),
        n_loops=float(n_loops),
        handedness=-1,
        phase_offset=float(lp_prior["phase_offset"]),
        wave_cos=list(lp_prior["wave_cos"]),
        wave_sin=list(lp_prior["wave_sin"]),
        bridge_offset=float(lp_prior["bridge_offset"]),
        scale_poly=[-0.25, -0.75, 0.0],
        carrier_kappa=[1.15, 0.0, 0.0],  # upward sweeping arch
        entry_frac=float(lp_prior["entry_frac"]),
        exit_frac=float(lp_prior["exit_frac"]),
    )
    ev = eval_compact_loop_train(params, n_samples=720)

    # Center neatly on canvas
    xy = ev["xy"]
    cx, cy = 0.5 * (xy[:, 0].min() + xy[:, 0].max()), 0.5 * (xy[:, 1].min() + xy[:, 1].max())
    scale = min(460.0 / max(float(np.ptp(xy[:, 0])), 1.0), 300.0 / max(float(np.ptp(xy[:, 1])), 1.0))
    ev["xy"] = (xy - [cx, cy]) * scale + [280.0, 190.0]

    # Apply separately parameterized pointed-nib crescent shading with curvature pressure release
    d_rot = -62.0 - math.degrees(float(lp_prior["theta0"]))
    wmod = SeparateWidthModel(
        regime="cyclic_nib",
        w_hair=1.4,
        theta_shade_deg=((float(wm_prior["theta_shade_deg"]) + d_rot + 180.0) % 360.0) - 180.0,
        nib_exponent=float(wm_prior["nib_exponent"]),
        env_coeffs=[5.2, 6.2, 6.0, 5.0, 3.4],
        asym_base=float(wm_prior["asym_base"]),
        asym_kappa_slope=float(wm_prior["asym_kappa_slope"]),
        kappa_release=float(wm_prior.get("kappa_release", 135.0)) * (n_loops / 8.0),
    )
    wl, wr = eval_separate_width_model(wmod, ev["u"], ev["theta"], ev["kappa_norm"])

    doc = compact_eval_to_document(
        ev,
        CanvasSpec(width=560, height=380, background="#FAF7F0", ink_color="#141414"),
        wl=wl,
        wr=wr,
        stroke_id="arched_garland_10",
        max_hobby_knots=100,
    )
    # Demonstrate direct editability of the synthesized continuous trajectory
    doc_edited = edit_stroke(doc, "arched_garland_10", dx=0.0, dy=0.0, pressure_scale=1.15)

    json_path = OUT_DIR / "arched_garland_10.deplume.json"
    svg_path = OUT_DIR / "arched_garland_10.svg"
    json_path.write_text(doc.to_json(indent=2))
    svg_path.write_text(document_to_svg(doc))
    print(f"Generated editable 10-loop arched garland ({len(doc.strokes[0].knots)} Hobby knots):")
    print(f"  JSON: {json_path}")
    print(f"  SVG:  {svg_path}")
    print(f"  Edited variant width_scale: {doc_edited.strokes[0].width_scale}")


if __name__ == "__main__":
    main()
