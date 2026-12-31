"""First editable stroke: compose a calligraphic plume in signed-curvature space,
edit its pose and pressure directly, verify SVG export bounds, and save outputs.

Usage:
    python examples/first_editable_stroke.py
"""

from __future__ import annotations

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

OUT_DIR = Path(__file__).resolve().parent / "output" / "first_stroke"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    roundtrip = DeplumeDocument.model_validate_json(edited.to_json())
    assert roundtrip.model_dump() == edited.model_dump()

    bounds = verify_stroke_export_bounds(doc.strokes[0], pen)
    (OUT_DIR / "first_stroke.deplume.json").write_text(doc.to_json(indent=2))
    (OUT_DIR / "first_stroke.svg").write_text(document_to_svg(doc))
    (OUT_DIR / "first_stroke_edited.svg").write_text(document_to_svg(edited))

    print(
        f"Saved {OUT_DIR / 'first_stroke.svg'} and {OUT_DIR / 'first_stroke_edited.svg'} "
        f"(spine pos max={bounds['spine']['pos_max_px']:.4f} px, "
        f"edge pos max={max(bounds['left_edge']['pos_max_px'], bounds['right_edge']['pos_max_px']):.4f} px)"
    )


if __name__ == "__main__":
    main()
