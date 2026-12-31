"""Demonstrate cross-shape transfer using the fitted StyleProfile without retracing reference drawings.

Generates geometrically distinct, brand-new ornamental penmanship compositions and a
systematic parametric variation matrix (varying loop count, sweep scale, and rotation)
governed solely by corpus/profiles/offhand_ornamental_v1.style.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from deplume import (
    CanvasSpec,
    DeplumeDocument,
    check_profile_constraints,
    document_to_svg,
    generate_carrier_trajectory,
    load_style_profile,
    measure_document_constraints,
    render_document_rgb,
    synthesize_feather_fan_from_profile,
    synthesize_loop_train_from_profile,
    synthesize_nested_whorl_from_profile,
    synthesize_sweep_from_profile,
    build_profile_pen,
)

ROOT = Path(__file__).resolve().parent.parent
PROF_PATH = ROOT / "corpus" / "profiles" / "offhand_ornamental_v1.style.json"
OUT_DIR = ROOT / "corpus" / "synthesis"


def _build_s_curve_ribbon(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=190.0)
    carrier = generate_carrier_trajectory("s_curve", origin=(110.0, 270.0), span=540.0, amplitude=84.0, rotation_deg=-6.0, n_knots=5)
    sweep = synthesize_sweep_from_profile(carrier, profile, stroke_id="s_ribbon_spine", pen_id=pen.id, emphasis=1.3)
    _, loops = synthesize_loop_train_from_profile(carrier, profile, rule_id="s_ribbon_loops", loop_count=9, pen_id=pen.id, emphasis=0.95)
    anchor_r = generate_carrier_trajectory("c_arch", origin=(560.0, 245.0), span=85.0, amplitude=18.0, rotation_deg=68.0, n_knots=3)
    _, fan = synthesize_feather_fan_from_profile(anchor_r, profile, rule_id="s_ribbon_fan", count=5, base_length=150.0, base_angle_deg=-18.0, pen_id=pen.id, emphasis=1.1)
    return DeplumeDocument(
        name="transfer_01_s_curve_ribbon",
        description="Novel S-curve ornamental ribbon combining profile-constrained sweep, loop train, and terminal plume fan.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[sweep, *loops, *fan],
    )


def _build_arch_crest(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=185.0)
    arch_main = generate_carrier_trajectory("c_arch", origin=(120.0, 355.0), span=560.0, amplitude=155.0, rotation_deg=0.0, n_knots=5)
    arch_inner = generate_carrier_trajectory("c_arch", origin=(175.0, 375.0), span=450.0, amplitude=110.0, rotation_deg=0.0, n_knots=5)
    sw1 = synthesize_sweep_from_profile(arch_main, profile, stroke_id="arch_outer_sweep", pen_id=pen.id, emphasis=1.35)
    sw2 = synthesize_sweep_from_profile(arch_inner, profile, stroke_id="arch_inner_sweep", pen_id=pen.id, emphasis=1.05)
    _, coil = synthesize_loop_train_from_profile(
        arch_main, profile, rule_id="arch_coil", loop_count=10, continuous_coil=True, pen_id=pen.id, emphasis=0.90
    )
    anchor_l = generate_carrier_trajectory("c_arch", origin=(165.0, 330.0), span=75.0, amplitude=15.0, rotation_deg=-40.0, n_knots=3)
    _, fan_l = synthesize_feather_fan_from_profile(
        anchor_l, profile, rule_id="arch_fan_l", count=5, base_length=135.0, base_angle_deg=-152.0, arch_sign=-1.0, pen_id=pen.id
    )
    anchor_r = generate_carrier_trajectory("c_arch", origin=(585.0, 330.0), span=75.0, amplitude=15.0, rotation_deg=40.0, n_knots=3)
    _, fan_r = synthesize_feather_fan_from_profile(
        anchor_r, profile, rule_id="arch_fan_r", count=5, base_length=135.0, base_angle_deg=-28.0, arch_sign=1.0, pen_id=pen.id
    )
    return DeplumeDocument(
        name="transfer_02_arch_crest",
        description="Novel symmetrical C-arch ornamental crest with continuous coil and opposing plume fans.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[sw1, sw2, *coil, *fan_l, *fan_r],
    )


def _build_spiral_medallion(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=175.0)
    _, whorl = synthesize_nested_whorl_from_profile((395.0, 235.0), 112.0, profile, rule_id="medallion_whorl", count=5, rotation_deg=-16.0, pen_id=pen.id, emphasis=1.25)
    crescent = generate_carrier_trajectory("crescent", origin=(215.0, 315.0), span=330.0, amplitude=95.0, rotation_deg=-15.0, n_knots=5)
    _, loops = synthesize_loop_train_from_profile(crescent, profile, rule_id="medallion_collar", loop_count=10, pen_id=pen.id, emphasis=0.88)
    anc_r = generate_carrier_trajectory("c_arch", origin=(490.0, 225.0), span=80.0, amplitude=16.0, rotation_deg=75.0, n_knots=3)
    _, fan_r = synthesize_feather_fan_from_profile(anc_r, profile, rule_id="medallion_spray_r", count=6, base_length=170.0, base_angle_deg=-8.0, pen_id=pen.id, emphasis=1.15)
    return DeplumeDocument(
        name="transfer_03_spiral_medallion",
        description="Novel medallion cartouche pairing a 5-ring nested whorl, crescent loop collar, and radiating fan.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[*whorl, *loops, *fan_r],
    )


def _build_wave_cadence(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=180.0)
    wave = generate_carrier_trajectory("wave", origin=(95.0, 265.0), span=620.0, amplitude=92.0, rotation_deg=-4.0, n_knots=6)
    sw = synthesize_sweep_from_profile(wave, profile, stroke_id="wave_spine", pen_id=pen.id, emphasis=1.2)
    _, loops = synthesize_loop_train_from_profile(wave, profile, rule_id="wave_loops", loop_count=12, pen_id=pen.id, emphasis=0.92)
    return DeplumeDocument(
        name="transfer_04_wave_cadence",
        description="Novel multi-inflection calligraphic wave cadence with 12 profile-constrained loops.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[sw, *loops],
    )


def _build_botanical_spray(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=185.0)
    diag = generate_carrier_trajectory("diagonal_flourish", origin=(150.0, 385.0), span=480.0, amplitude=62.0, rotation_deg=0.0, n_knots=5)
    stem = synthesize_sweep_from_profile(diag, profile, stroke_id="botanical_stem", pen_id=pen.id, emphasis=1.35)
    anc1 = generate_carrier_trajectory("c_arch", origin=(240.0, 325.0), span=135.0, amplitude=22.0, rotation_deg=-24.0, n_knots=3)
    _, fan1 = synthesize_feather_fan_from_profile(anc1, profile, rule_id="spray_upper", count=7, base_length=180.0, base_angle_deg=-52.0, arch_sign=1.0, pen_id=pen.id, emphasis=1.18)
    anc2 = generate_carrier_trajectory("c_arch", origin=(300.0, 330.0), span=135.0, amplitude=22.0, rotation_deg=-18.0, n_knots=3)
    _, fan2 = synthesize_feather_fan_from_profile(anc2, profile, rule_id="spray_lower", count=6, base_length=165.0, base_angle_deg=14.0, arch_sign=1.0, pen_id=pen.id, emphasis=1.12)
    _, whorl = synthesize_nested_whorl_from_profile((205.0, 365.0), 56.0, profile, rule_id="spray_base_whorl", count=3, rotation_deg=-24.0, continuous_spiral=True, pen_id=pen.id, emphasis=0.95)
    return DeplumeDocument(
        name="transfer_05_botanical_spray",
        description="Novel diagonal botanical plume spray combining paired counter-angled fans, stem sweep, and spiral base.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[stem, *whorl, *fan1, *fan2],
    )


def _build_spiral_arc_scroll(profile) -> DeplumeDocument:
    pen = build_profile_pen(profile, scale_px=175.0)
    sp = generate_carrier_trajectory("spiral_arc", origin=(460.0, 295.0), span=470.0, amplitude=125.0, rotation_deg=-15.0, n_knots=6)
    sw = synthesize_sweep_from_profile(sp, profile, stroke_id="scroll_sweep", pen_id=pen.id, emphasis=1.3)
    _, loops = synthesize_loop_train_from_profile(sp, profile, rule_id="scroll_loops", loop_count=8, pen_id=pen.id, emphasis=0.95)
    _, inner = synthesize_nested_whorl_from_profile((370.0, 260.0), 68.0, profile, rule_id="scroll_inner_whorl", count=4, rotation_deg=8.0, pen_id=pen.id, emphasis=1.05)
    return DeplumeDocument(
        name="transfer_06_spiral_scroll",
        description="Novel volute spiral scroll combining shrinking spiral carrier, tapered loop train, and nested center whorl.",
        canvas=CanvasSpec(width=820.0, height=520.0),
        pens=[pen],
        strokes=[sw, *inner, *loops],
    )


def _render_card(doc: DeplumeDocument, subtitle: str, *, w: int = 440, h: int = 280, show_id: bool = False) -> Image.Image:
    rgb = render_document_rgb(
        doc,
        width=w,
        height=h,
        colored_by_identity=show_id,
        show_spines=show_id,
        background="#faf8f4" if not show_id else "#ffffff",
    )
    pad = 8
    header = 34
    card = Image.new("RGB", (w + 2 * pad, h + header + 2 * pad), (242, 240, 235))
    draw = ImageDraw.Draw(card)
    draw.text((pad, 4), doc.name, fill=(20, 20, 26))
    draw.text((pad, 18), subtitle, fill=(75, 72, 68))
    card.paste(Image.fromarray(rgb), (pad, header + pad))
    draw.rectangle([pad, header + pad, pad + w - 1, header + pad + h - 1], outline=(175, 170, 162), width=1)
    return card


def _grid_cards(cards: list[Image.Image], cols: int, out_path: Path, title: str) -> None:
    if not cards:
        return
    cw = max(c.width for c in cards)
    ch = max(c.height for c in cards)
    rows = (len(cards) + cols - 1) // cols
    pad = 10
    top = 34
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, top + rows * ch + (rows + 1) * pad), (225, 223, 218))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 10), title, fill=(18, 18, 22))
    for i, card in enumerate(cards):
        r, c = divmod(i, cols)
        sheet.paste(card, (pad + c * (cw + pad), top + pad + r * (ch + pad)))
    sheet.save(out_path, format="JPEG", quality=90, subsampling=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profile = load_style_profile(PROF_PATH)

    builders = [
        _build_s_curve_ribbon,
        _build_arch_crest,
        _build_spiral_medallion,
        _build_wave_cadence,
        _build_botanical_spray,
        _build_spiral_arc_scroll,
    ]

    novel_records: list[dict] = []
    novel_cards: list[Image.Image] = []

    for fn in builders:
        doc = fn(profile)
        doc.save(OUT_DIR / f"{doc.name}.deplume.json")
        (OUT_DIR / f"{doc.name}.svg").write_text(document_to_svg(doc))
        rep = check_profile_constraints(doc, profile)
        meas = measure_document_constraints(doc)
        rec = {
            "name": doc.name,
            "description": doc.description,
            "stroke_count": len(doc.strokes),
            "conformance_score": rep.overall_score,
            "passed": rep.passed,
            "nib_angle_est_deg": meas["nib_coupling"]["nib_angle_deg"],
            "nib_r": meas["nib_coupling"]["width_vs_nib_angle"]["pearson_r"],
            "contrast_ratio": meas["nib_coupling"]["contrast_ratio"],
            "checks": [c.model_dump() for c in rep.checks],
        }
        novel_records.append(rec)
        sub = (
            f"strokes={len(doc.strokes)}  conf={rep.overall_score:.2f} ({'PASS' if rep.passed else 'WARN'})  "
            f"nib={rec['nib_angle_est_deg']:.0f}deg (r={rec['nib_r']:.2f})  contrast={rec['contrast_ratio']:.1f}x"
        )
        novel_cards.append(_render_card(doc, sub, w=450, h=285, show_id=False))
        print(f"[TRANSFER] {doc.name:30s} strokes={len(doc.strokes):2d} conf={rep.overall_score:.3f} passed={rep.passed} nib={rec['nib_angle_est_deg']:.1f}deg r={rec['nib_r']:.2f}")

    _grid_cards(
        novel_cards,
        cols=2,
        out_path=OUT_DIR / "transfer_novel_shapes_sheet.jpg",
        title=f"Style Transfer: 6 Geometrically Distinct Shapes Governed by {profile.name} (Zero Retracing / Zero Hand-Placed Knots)",
    )

    # Parametric variation matrix: vary loop_count, sweep_scale, and rotation while preserving profile constraints
    var_specs = [
        ("count=5, sweep=1.0, rot=0", 5, 1.0, 0.0),
        ("count=9, sweep=1.0, rot=0", 9, 1.0, 0.0),
        ("count=13, sweep=1.0, rot=0", 13, 1.0, 0.0),
        ("count=8, sweep=0.78, rot=0", 8, 0.78, 0.0),
        ("count=8, sweep=1.00, rot=0", 8, 1.00, 0.0),
        ("count=8, sweep=1.24, rot=0", 8, 1.24, 0.0),
        ("count=8, sweep=1.0, rot=-24", 8, 1.0, -24.0),
        ("count=8, sweep=1.0, rot=0", 8, 1.0, 0.0),
        ("count=8, sweep=1.0, rot=+24", 8, 1.0, 24.0),
    ]
    var_cards: list[Image.Image] = []
    var_records: list[dict] = []
    pen = build_profile_pen(profile, scale_px=175.0)
    for idx, (label, lc, sw, rot) in enumerate(var_specs):
        carrier = generate_carrier_trajectory("s_curve", origin=(110.0, 255.0), span=470.0 * sw, amplitude=74.0 * sw, rotation_deg=rot, n_knots=5)
        sp = synthesize_sweep_from_profile(carrier, profile, stroke_id=f"var_{idx}_sp", pen_id=pen.id, emphasis=1.2)
        _, lps = synthesize_loop_train_from_profile(carrier, profile, rule_id=f"var_{idx}_lp", loop_count=lc, sweep_scale=1.0, pen_id=pen.id, emphasis=0.95)
        doc = DeplumeDocument(
            name=f"var_{idx:02d} ({label})",
            canvas=CanvasSpec(width=760.0, height=500.0),
            pens=[pen],
            strokes=[sp, *lps],
        )
        rep = check_profile_constraints(doc, profile, motif_kind="loop_train")
        meas = measure_document_constraints(doc, motif_kind="loop_train")
        var_records.append(
            {
                "label": label,
                "loop_count": lc,
                "sweep_scale": sw,
                "rotation_deg": rot,
                "conformance_score": rep.overall_score,
                "passed": rep.passed,
                "nib_r": meas["nib_coupling"]["width_vs_nib_angle"]["pearson_r"],
                "contrast_ratio": meas["nib_coupling"]["contrast_ratio"],
            }
        )
        sub = f"conf={rep.overall_score:.2f} ({'PASS' if rep.passed else 'WARN'})  nib_r={meas['nib_coupling']['width_vs_nib_angle']['pearson_r']:.2f}  contrast={meas['nib_coupling']['contrast_ratio']:.1f}x"
        var_cards.append(_render_card(doc, sub, w=340, h=225, show_id=False))

    _grid_cards(
        var_cards,
        cols=3,
        out_path=OUT_DIR / "transfer_parametric_variation_sheet.jpg",
        title=f"Parametric Transfer Matrix: Varying Loop Count (row 1), Sweep Scale (row 2), and Rotation (row 3) under {profile.name}",
    )

    report = {
        "schema_version": "deplume.transfer_synthesis_report.v1",
        "profile_path": str(PROF_PATH.relative_to(ROOT)),
        "profile_name": profile.name,
        "novel_shapes": novel_records,
        "parametric_variations": var_records,
        "all_novel_passed": all(r["passed"] for r in novel_records),
        "mean_novel_conformance": round(float(np.mean([r["conformance_score"] for r in novel_records])), 4),
        "mean_variation_conformance": round(float(np.mean([r["conformance_score"] for r in var_records])), 4),
    }
    (OUT_DIR / "transfer_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nSaved transfer report & visual sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
