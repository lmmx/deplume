"""Minimal runnable example: load a fitted StyleProfile and synthesize a new editable flourish.

Usage:
    python examples/generate_from_style_profile.py \
        --profile corpus/profiles/offhand_ornamental_v1.style.json \
        --out-dir tmp/example_out

Produces:
    - An editable .deplume.json document containing Hobby G2 splines with coupled
      C2 asymmetric variable-width profiles and terminal tapers governed by the profile
    - A crisp standalone .svg render and stroke-identity overlay
    - A constraint-check report verifying conformance against the fitted profile
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deplume import (
    CanvasSpec,
    DeplumeDocument,
    build_profile_pen,
    check_profile_constraints,
    document_to_svg,
    generate_carrier_trajectory,
    load_style_profile,
    synthesize_feather_fan_from_profile,
    synthesize_loop_train_from_profile,
    synthesize_nested_whorl_from_profile,
    synthesize_sweep_from_profile,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a new editable flourish from a fitted StyleProfile.")
    ap.add_argument(
        "--profile",
        default="corpus/profiles/offhand_ornamental_v1.style.json",
        help="Path to a deplume.style_profile.v1 JSON file.",
    )
    ap.add_argument("--out-dir", default="tmp/profile_example", help="Output directory.")
    ap.add_argument("--loop-count", type=int, default=8, help="Number of loops along the carrier trajectory.")
    ap.add_argument("--sweep-scale", type=float, default=1.0, help="Global sweep scale multiplier.")
    ap.add_argument("--rotation-deg", type=float, default=-8.0, help="Overall composition rotation in degrees.")
    args = ap.parse_args()

    profile = load_style_profile(args.profile)
    pen = build_profile_pen(profile, scale_px=180.0)

    # 1. Generate a novel S-curve carrier (no hand-placed arbitrary knots or retraced bird)
    carrier = generate_carrier_trajectory(
        "s_curve",
        origin=(120.0, 290.0),
        span=540.0,
        amplitude=78.0,
        rotation_deg=args.rotation_deg,
        n_knots=5,
    )

    # 2. Synthesize complementary profile-constrained motifs on this new trajectory
    primary_sweep = synthesize_sweep_from_profile(carrier, profile, stroke_id="primary_sweep", pen_id=pen.id, emphasis=1.25)
    _, loop_strokes = synthesize_loop_train_from_profile(
        carrier,
        profile,
        rule_id="s_curve_loops",
        loop_count=args.loop_count,
        sweep_scale=args.sweep_scale,
        pen_id=pen.id,
        emphasis=0.95,
    )
    _, whorl_strokes = synthesize_nested_whorl_from_profile(
        center=(250.0, 270.0),
        rx_outer=74.0 * args.sweep_scale,
        profile=profile,
        rule_id="accent_whorl",
        count=3,
        rotation_deg=args.rotation_deg - 10.0,
        pen_id=pen.id,
        emphasis=1.05,
    )
    fan_anchor = generate_carrier_trajectory(
        "c_arch",
        origin=(540.0, 250.0),
        span=95.0,
        amplitude=20.0,
        rotation_deg=args.rotation_deg + 75.0,
        n_knots=3,
    )
    _, fan_strokes = synthesize_feather_fan_from_profile(
        fan_anchor,
        profile,
        rule_id="terminal_fan",
        count=5,
        base_length=155.0 * args.sweep_scale,
        base_angle_deg=args.rotation_deg - 12.0,
        pen_id=pen.id,
        emphasis=1.1,
    )

    doc = DeplumeDocument(
        name="profile_constrained_s_flourish",
        description=f"Novel S-curve ornamental flourish constrained by '{profile.name}'",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[primary_sweep, *whorl_strokes, *loop_strokes, *fan_strokes],
        metadata={"style_profile": profile.name, "style_profile_version": profile.version},
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "novel_flourish.deplume.json"
    svg_path = out_dir / "novel_flourish.svg"
    dbg_svg_path = out_dir / "novel_flourish_identity.svg"

    doc.save(json_path)
    svg_path.write_text(document_to_svg(doc))
    dbg_svg_path.write_text(document_to_svg(doc, colored_by_identity=True, show_spines=True))

    report = check_profile_constraints(doc, profile)
    print(f"Loaded profile: {profile.name} (nib_angle={profile.nib_dynamics.nib_angle_deg.median:.1f} deg)")
    print(f"Saved editable document: {json_path} ({len(doc.strokes)} strokes)")
    print(f"Saved SVG: {svg_path}")
    print(f"Constraint conformance: score={report.overall_score:.3f}, passed={report.passed}")
    for chk in report.checks:
        print(f"  - [{chk.status:4s}] {chk.name:34s}: observed={chk.observed:.4f} expected={chk.expected_range}")


if __name__ == "__main__":
    main()
