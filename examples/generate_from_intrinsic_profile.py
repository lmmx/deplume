"""Minimal runnable example: load StyleProfile v2 and synthesize a first-class editable
variable-width calligraphic trajectory (10-loop arched garland) using wobble-free 2-peak
von Mises intrinsic curvature integration and curvature-aware SVG cubic export.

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
    ContinuousWidthSpec,
    PenSpec,
    compact_loop_train_to_document,
    document_to_svg,
    edit_stroke,
    eval_compact_loop_train,
    verify_stroke_export_bounds,
)

REPO = Path(__file__).resolve().parent.parent
PROFILE_PATH = REPO / "corpus" / "profiles" / "offhand_ornamental_v2.style.json"
OUT_DIR = REPO / "examples" / "output"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prof = json.loads(PROFILE_PATH.read_text())

    lp = prof["compact_families"]["loop_train_curvature_prior"]["compact_waveform"]
    wm = prof["compact_families"]["loop_train_curvature_prior"]["width_model"]

    # Synthesize a new 10-loop arched garland (never present in any reference specimen!)
    n_loops = 10
    theta0_deg = 42.0
    carrier_kappa = [0.95, 0.0, 0.0]  # upward sweeping arch
    params = CompactLoopTrainCurvatureParams(
        x0=0.0,
        y0=0.0,
        theta0=math.radians(theta0_deg),
        length=float(lp["length"]) * (n_loops / float(lp["n_loops"])),
        n_loops=float(n_loops),
        handedness=-1,
        phase_offset=float(lp["phase_offset"]),
        wave_cos=list(lp.get("wave_cos", [])),
        wave_sin=list(lp.get("wave_sin", [])),
        bridge_offset=float(lp["bridge_offset"]),
        scale_poly=[-0.20, -0.55, 0.0],
        carrier_kappa=carrier_kappa,
        entry_frac=float(lp["entry_frac"]),
        exit_frac=float(lp["exit_frac"]),
        wave_kind=str(lp.get("wave_kind", "von_mises")),
        vm_base=float(lp.get("vm_base", 0.25)),
        vm_c_r=float(lp.get("vm_c_r", 3.4)),
        vm_beta_r=float(lp.get("vm_beta_r", 18.0)),
        vm_phi_r=float(lp.get("vm_phi_r", 0.0)),
        vm_c_l=float(lp.get("vm_c_l", 2.5)),
        vm_beta_l=float(lp.get("vm_beta_l", 15.5)),
        vm_phi_l=float(lp.get("vm_phi_l", 4.0)),
        vm_c_arch=float(lp.get("vm_c_arch", 0.0)),
        vm_beta_arch=float(lp.get("vm_beta_arch", 1.5)),
        vm_phi_arch=float(lp.get("vm_phi_arch", 0.8)),
    )

    # Frame cleanly on canvas at natural physical proportions
    ev0 = eval_compact_loop_train(params, n_samples=1200)
    xy0 = ev0["xy"]
    xmin, ymin = xy0.min(axis=0)
    xmax, ymax = xy0.max(axis=0)
    pad = 28.0
    params.x0 = float(-xmin + pad)
    params.y0 = float(-ymin + pad)
    W = int(math.ceil(xmax - xmin + 2.0 * pad))
    H = int(math.ceil(ymax - ymin + 2.0 * pad))

    # Align continuous pointed-nib crescent shading with the arched carrier midpoint
    d_rot = theta0_deg - math.degrees(float(lp["theta0"])) + math.degrees(0.5 * carrier_kappa[0])
    ang_shade = ((float(wm["theta_shade_deg"]) + d_rot + 180.0) % 360.0) - 180.0
    base_swell = float(np.median(wm["env_coeffs"][:4]))
    w_spec = ContinuousWidthSpec(
        regime="cyclic_nib",
        w_hair=round(float(wm["w_hair"]), 4),
        theta_shade_deg=round(ang_shade, 3),
        nib_exponent=round(float(np.clip(float(wm["nib_exponent"]), 3.0, 5.2)), 4),
        env_coeffs=[round(base_swell * t, 4) for t in (0.95, 1.08, 1.05, 0.92, 0.72)],
        asym_base=round(float(np.clip(float(wm.get("asym_base", -0.05)), -0.10, 0.10)), 5),
        asym_kappa_slope=round(float(wm.get("asym_kappa_slope", -0.002)), 6),
        asym_swell_bias=round(float(wm.get("asym_swell_bias", 0.35)), 5),
    )

    pen = PenSpec(id="default", kind="pointed_flex", hairline_width=0.35, max_width=16.0, nib_angle_deg=55.0)
    doc = compact_loop_train_to_document(
        params,
        CanvasSpec(width=W, height=H, background="#FAF7F0", ink_color="#141414"),
        width_model=w_spec,
        pen=pen,
        stroke_id="arched_garland_10",
    )
    bounds = verify_stroke_export_bounds(doc.strokes[0], pen)

    # Demonstrate direct editability of the first-class intrinsic stroke
    doc_edited = edit_stroke(doc, "arched_garland_10", dx=10.0, dy=-6.0, rotate_deg=5.0, pressure_scale=1.15)

    json_path = OUT_DIR / "arched_garland_10.deplume.json"
    svg_path = OUT_DIR / "arched_garland_10.svg"
    json_path.write_text(doc.to_json(indent=2))
    svg_path.write_text(document_to_svg(doc))
    print(f"Generated first-class editable 10-loop arched garland ({W}x{H}px, wave={params.wave_kind}):")
    print(f"  JSON: {json_path}")
    print(f"  SVG:  {svg_path}")
    print(f"  Export bounds (spine): pos_max={bounds['spine']['pos_max_px']}px, tan_max={bounds['spine']['tan_max_deg']}°")
    print(f"  Edited variant: width_scale={doc_edited.strokes[0].width_scale}, x0={doc_edited.strokes[0].intrinsic_spine.x0:.2f}")


if __name__ == "__main__":
    main()
