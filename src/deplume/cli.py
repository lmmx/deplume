"""Standalone command-line interface for deplume."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from .complete import complete_missing_regions
from .contour_first import ContourFirstConfig, recover_contour_first_from_image
from .evaluate import evaluate_recovery_against_gt
from .hybrid import HybridConfig, recover_hybrid_from_image
from .ipm import extract_procedural_rules
from .preprocess import find_img2bez_binary
from .procedural import apply_variation, edit_stroke
from .recover import RecoveryConfig, recover_from_image
from .refs import ingest_reference_directory
from .render import document_to_svg, render_document_rgb
from .schema import CanvasSpec, DeplumeDocument, MissingRegionSpec
from .specimens import SPECIMEN_BUILDERS, build_specimen
from .style_profile import check_profile_constraints, load_style_profile
from .synthesize import (
    build_profile_pen,
    generate_carrier_trajectory,
    synthesize_feather_fan_from_profile,
    synthesize_loop_train_from_profile,
    synthesize_nested_whorl_from_profile,
    synthesize_sweep_from_profile,
)


def _cmd_render(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    svg = document_to_svg(
        doc,
        colored_by_identity=args.by_identity,
        show_spines=args.show_spines,
        show_crossings=args.show_crossings,
        show_missing_regions=args.show_missing,
        completion_color=args.completion_color,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".svg":
        out.write_text(svg)
    else:
        rgb = render_document_rgb(
            doc,
            colored_by_identity=args.by_identity,
            show_spines=args.show_spines,
            show_crossings=args.show_crossings,
            show_missing_regions=args.show_missing,
            completion_color=args.completion_color,
        )
        Image.fromarray(rgb, mode="RGB").save(out)
    print(f"Rendered {doc.name} -> {out}")
    return 0


def _cmd_recover(args: argparse.Namespace) -> int:
    img2bez_bin = find_img2bez_binary(args.img2bez_bin) if args.frontend == "img2bez" else None
    if args.frontend == "img2bez" and not img2bez_bin:
        print("Error: --frontend img2bez requires img2bez binary on PATH or --img2bez-bin", file=sys.stderr)
        return 2

    if args.method == "hybrid":
        h_cfg = HybridConfig(
            frontend="img2bez" if args.frontend == "img2bez" else "isocontour",
            img2bez_bin=img2bez_bin,
            preprocess_mode=args.preprocess,
        )
        res = recover_hybrid_from_image(args.image, cfg=h_cfg)
    elif args.method == "contour_first":
        cf_cfg = ContourFirstConfig(
            frontend="img2bez" if args.frontend == "img2bez" else "isocontour",
            img2bez_bin=img2bez_bin,
            preprocess_mode=args.preprocess,
        )
        res = recover_contour_first_from_image(args.image, cfg=cf_cfg)
    else:
        cfg = RecoveryConfig(
            supersample=args.supersample,
            preprocess_mode=args.preprocess,
            frontend=args.frontend,
            img2bez_bin=img2bez_bin,
            cluster_junctions=not args.no_cluster,
            use_width_cost=not args.no_width_cost,
        )
        res = recover_from_image(args.image, cfg=cfg)
    doc = extract_procedural_rules(res.document) if args.extract_rules else res.document
    out = Path(args.output)
    doc.save(out)

    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(document_to_svg(doc))
    if args.debug_svg:
        Path(args.debug_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.debug_svg).write_text(
            document_to_svg(doc, colored_by_identity=True, show_spines=True, show_crossings=True)
        )

    amb = sum(1 for x in doc.crossings if x.ambiguous)
    print(
        f"Recovered {len(doc.strokes)} explicit strokes, {len(doc.rules)} procedural rules, "
        f"{len(doc.crossings)} crossings ({amb} ambiguous) -> {out}"
    )
    return 0


def _cmd_complete(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    reg_raw = json.loads(Path(args.regions).read_text())
    reg_list = reg_raw if isinstance(reg_raw, list) else reg_raw.get("missing_regions", [reg_raw])
    regions = [MissingRegionSpec.model_validate(r) for r in reg_list]
    completed = complete_missing_regions(doc, regions, boundary_margin_px=args.margin, ranker=args.ranker)
    out = Path(args.output)
    completed.save(out)
    if args.render_dir:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        for i, hyp in enumerate(completed.completion_hypotheses):
            tmp = completed.model_copy(deep=True)
            tmp.selected_completion = i
            (rdir / f"{hyp.id}.svg").write_text(
                document_to_svg(tmp, show_missing_regions=True, completion_color="#c2410c")
            )
    cs = completed.metadata.get("completion_summary", {})
    print(
        f"Completed {len(regions)} region(s): {cs.get('boundary_stub_count', 0)} stubs, "
        f"{len(completed.completion_hypotheses)} hypotheses (H={cs.get('hypothesis_entropy', 0.0):.3f}) -> {out}"
    )
    return 0


def _cmd_vary(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    t_groups = [g.strip() for g in args.target_groups.split(",") if g.strip()] if args.target_groups else None
    var = apply_variation(
        doc,
        loop_count=args.loop_count,
        loop_count_delta=args.loop_count_delta,
        spacing=args.spacing,
        rotation_deg=args.rotation,
        pressure_scale=args.pressure,
        sweep_scale=args.sweep,
        continuous_coil=args.continuous_coil,
        target_groups=t_groups,
        name_suffix=args.suffix,
    )
    out = Path(args.output)
    var.save(out)
    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(document_to_svg(var))
    print(f"Wrote variant {var.name} -> {out}")
    return 0


def _cmd_edit_stroke(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    edited = edit_stroke(
        doc,
        args.stroke,
        dx=args.dx,
        dy=args.dy,
        rotate_deg=args.rotate,
        pressure_scale=args.pressure,
        delete=args.delete,
    )
    out = Path(args.output)
    edited.save(out)
    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(document_to_svg(edited))
    print(f"Edited stroke '{args.stroke}' -> {out}")
    return 0


def _cmd_resolve_crossing(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    target = next((x for x in doc.crossings if x.id == args.crossing), None)
    if target is None:
        print(f"Error: crossing '{args.crossing}' not found.", file=sys.stderr)
        return 2
    if not (0 <= args.hypothesis < len(target.hypotheses)):
        print(f"Error: hypothesis index {args.hypothesis} out of range (0..{len(target.hypotheses)-1}).", file=sys.stderr)
        return 2
    target.selected_hypothesis = args.hypothesis
    target.ambiguous = False
    doc.save(args.output)
    print(f"Selected hypothesis {args.hypothesis} ({target.hypotheses[args.hypothesis].label}) on {args.crossing} -> {args.output}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    gt = DeplumeDocument.load(args.gt_spec)
    rec = DeplumeDocument.load(args.rec_spec)
    report = evaluate_recovery_against_gt(gt, rec)
    txt = json.dumps(report, indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(txt)
    print(txt)
    return 0


def _cmd_specimen(args: argparse.Namespace) -> int:
    if args.list:
        for name in sorted(SPECIMEN_BUILDERS):
            doc = build_specimen(name)
            print(f"{name:32s} {doc.description}")
        return 0
    doc = build_specimen(args.name)
    out = Path(args.output)
    doc.save(out)
    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(document_to_svg(doc))
    print(f"Wrote specimen '{args.name}' -> {out}")
    return 0


def _cmd_ingest_refs(args: argparse.Namespace) -> int:
    recs = ingest_reference_directory(
        Path(args.source_dir),
        Path(args.dest_dir),
        max_long_edge=args.max_edge,
        jpeg_quality=args.quality,
    )
    print(f"Standardized {len(recs)} reference images -> {args.dest_dir}")
    return 0


def _cmd_check_profile(args: argparse.Namespace) -> int:
    doc = DeplumeDocument.load(args.spec)
    profile = load_style_profile(args.profile)
    rep = check_profile_constraints(doc, profile, motif_kind=args.motif_kind)
    txt = rep.model_dump_json(indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(txt)
    print(txt)
    return 0 if rep.passed else 1


def _cmd_synthesize(args: argparse.Namespace) -> int:
    profile = load_style_profile(args.profile)
    pen = build_profile_pen(profile, scale_px=args.span * 0.35)
    carrier = generate_carrier_trajectory(
        args.carrier,
        origin=(120.0, 260.0),
        span=args.span,
        amplitude=args.amplitude,
        rotation_deg=args.rotation,
    )
    strokes = []
    if args.motif == "loop_train":
        _, sts = synthesize_loop_train_from_profile(
            carrier,
            profile,
            loop_count=args.count,
            sweep_scale=args.sweep,
            rotation_deg=0.0,
            continuous_coil=args.continuous,
            pen_id=pen.id,
        )
        strokes.extend(sts)
    elif args.motif == "nested_whorl":
        _, sts = synthesize_nested_whorl_from_profile(
            (360.0, 260.0),
            args.span * 0.25 * args.sweep,
            profile,
            count=args.count,
            rotation_deg=args.rotation,
            continuous_spiral=args.continuous,
            pen_id=pen.id,
        )
        strokes.extend(sts)
    elif args.motif == "feather_fan":
        anchor = generate_carrier_trajectory(
            "c_arch", origin=(180.0, 280.0), span=args.span * 0.28, amplitude=24.0, rotation_deg=args.rotation, n_knots=3
        )
        _, sts = synthesize_feather_fan_from_profile(
            anchor,
            profile,
            count=args.count,
            base_length=args.span * 0.42,
            base_angle_deg=args.rotation - 15.0,
            sweep_scale=args.sweep,
            pen_id=pen.id,
        )
        strokes.extend(sts)
    else:
        strokes.append(synthesize_sweep_from_profile(carrier, profile, pen_id=pen.id))

    doc = DeplumeDocument(
        name=f"{profile.name}_{args.motif}_{args.carrier}",
        description=f"Synthesized {args.motif} on {args.carrier} carrier from style profile '{profile.name}'",
        canvas=CanvasSpec(width=760.0, height=520.0),
        pens=[pen],
        strokes=strokes,
    )
    out = Path(args.output)
    doc.save(out)
    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(document_to_svg(doc))
    rep = check_profile_constraints(doc, profile, motif_kind=args.motif)
    print(f"Synthesized {len(strokes)} stroke(s) -> {out} (profile conformance={rep.overall_score:.3f}, passed={rep.passed})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="deplume",
        description="Inverse procedural modelling and synthesis of ornamental penmanship from variable-width strokes.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", help="Render a .deplume.json document to SVG or PNG.")
    p_ren.add_argument("spec", help="Input .deplume.json path.")
    p_ren.add_argument("-o", "--output", required=True, help="Output .svg or .png path.")
    p_ren.add_argument("--by-identity", action="store_true", help="Color each stroke by identity.")
    p_ren.add_argument("--show-spines", action="store_true", help="Overlay Hobby G2 spines.")
    p_ren.add_argument("--show-crossings", action="store_true", help="Overlay crossing uncertainty markers.")
    p_ren.add_argument("--show-missing", action="store_true", help="Overlay missing-region polygons and boundary stubs.")
    p_ren.add_argument("--completion-color", default=None, help="Distinct fill color for inferred completion strokes.")
    p_ren.set_defaults(func=_cmd_render)

    p_rec = sub.add_parser("recover", help="Recover variable-width strokes, crossings, and optional IPM rules from an image.")
    p_rec.add_argument("image", help="Input raster image.")
    p_rec.add_argument("-o", "--output", required=True, help="Output .deplume.json path.")
    p_rec.add_argument("--method", choices=["skeleton", "contour_first", "hybrid"], default="skeleton", help="Recovery architecture.")
    p_rec.add_argument("--frontend", choices=["raster", "img2bez"], default="raster")
    p_rec.add_argument("--img2bez-bin", default=None, help="Path to img2bez binary.")
    p_rec.add_argument("--preprocess", choices=["adaptive", "otsu"], default="adaptive")
    p_rec.add_argument("--supersample", type=int, default=2)
    p_rec.add_argument("--no-cluster", action="store_true", help="Disable junction clustering (ablation).")
    p_rec.add_argument("--no-width-cost", action="store_true", help="Disable width continuity in crossing pairing (ablation).")
    p_rec.add_argument("--extract-rules", action="store_true", help="Run inverse procedural rule extraction (IPM).")
    p_rec.add_argument("--svg", default=None, help="Optional reconstructed SVG output.")
    p_rec.add_argument("--debug-svg", default=None, help="Optional identity+crossing debug SVG output.")
    p_rec.set_defaults(func=_cmd_recover)

    p_cmp = sub.add_parser("complete", help="Infer ranked plausible continuations into missing/masked regions.")
    p_cmp.add_argument("spec", help="Recovered .deplume.json document.")
    p_cmp.add_argument("--regions", required=True, help="JSON file with MissingRegionSpec list.")
    p_cmp.add_argument("-o", "--output", required=True, help="Output completed .deplume.json path.")
    p_cmp.add_argument("--margin", type=float, default=22.0, help="Boundary stub proximity margin (px).")
    p_cmp.add_argument("--ranker", choices=["v1", "joint"], default="joint", help="Continuation ranking objective.")
    p_cmp.add_argument("--render-dir", default=None, help="Optional directory to write one SVG per completion hypothesis.")
    p_cmp.set_defaults(func=_cmd_complete)

    p_var = sub.add_parser("vary", help="Generate a controlled parametric variant of a .deplume.json document.")
    p_var.add_argument("spec", help="Input .deplume.json path.")
    p_var.add_argument("-o", "--output", required=True, help="Output variant .deplume.json path.")
    p_var.add_argument("--loop-count", type=int, default=None)
    p_var.add_argument("--loop-count-delta", type=int, default=0)
    p_var.add_argument("--spacing", type=float, default=None)
    p_var.add_argument("--rotation", type=float, default=0.0)
    p_var.add_argument("--pressure", type=float, default=1.0)
    p_var.add_argument("--sweep", type=float, default=1.0)
    p_var.add_argument("--continuous-coil", action="store_true", default=None)
    p_var.add_argument("--target-groups", default=None, help="Comma-separated editable groups (protects other groups like lettering).")
    p_var.add_argument("--suffix", default="variant")
    p_var.add_argument("--svg", default=None)
    p_var.set_defaults(func=_cmd_vary)

    p_ed = sub.add_parser("edit-stroke", help="Independently edit or delete a single stroke by ID.")
    p_ed.add_argument("spec", help="Input .deplume.json path.")
    p_ed.add_argument("--stroke", required=True, help="Stroke ID to edit.")
    p_ed.add_argument("--dx", type=float, default=0.0)
    p_ed.add_argument("--dy", type=float, default=0.0)
    p_ed.add_argument("--rotate", type=float, default=0.0)
    p_ed.add_argument("--pressure", type=float, default=1.0)
    p_ed.add_argument("--delete", action="store_true")
    p_ed.add_argument("-o", "--output", required=True)
    p_ed.add_argument("--svg", default=None)
    p_ed.set_defaults(func=_cmd_edit_stroke)

    p_rx = sub.add_parser("resolve-crossing", help="Select a specific continuation hypothesis on an ambiguous crossing.")
    p_rx.add_argument("spec", help="Input .deplume.json path.")
    p_rx.add_argument("--crossing", required=True, help="Crossing ID (e.g. x000).")
    p_rx.add_argument("--hypothesis", type=int, required=True, help="Hypothesis index (0..K-1).")
    p_rx.add_argument("-o", "--output", required=True)
    p_rx.set_defaults(func=_cmd_resolve_crossing)

    p_ev = sub.add_parser("evaluate", help="Evaluate a recovered .deplume.json against known-trajectory ground truth.")
    p_ev.add_argument("gt_spec", help="Ground-truth .deplume.json path.")
    p_ev.add_argument("rec_spec", help="Recovered .deplume.json path.")
    p_ev.add_argument("-o", "--output", default=None, help="Optional JSON report path.")
    p_ev.set_defaults(func=_cmd_evaluate)

    p_sp = sub.add_parser("specimen", help="Export a built-in synthetic known-trajectory specimen.")
    p_sp.add_argument("name", nargs="?", default=None, help="Specimen name.")
    p_sp.add_argument("-o", "--output", default="specimen.deplume.json")
    p_sp.add_argument("--svg", default=None)
    p_sp.add_argument("--list", action="store_true")
    p_sp.set_defaults(func=_cmd_specimen)

    p_ir = sub.add_parser("ingest-refs", help="Standardize private reference images to compact progressive 4:4:4 JPEG.")
    p_ir.add_argument("source_dir", help="Directory with raw reference images.")
    p_ir.add_argument("-o", "--dest-dir", required=True, help="Private output directory.")
    p_ir.add_argument("--max-edge", type=int, default=2048)
    p_ir.add_argument("--quality", type=int, default=90)
    p_ir.set_defaults(func=_cmd_ingest_refs)

    p_cp = sub.add_parser("check-profile", help="Validate a .deplume.json document against a fitted StyleProfile.")
    p_cp.add_argument("spec", help="Input .deplume.json path.")
    p_cp.add_argument("--profile", required=True, help="Input .style.json StyleProfile path.")
    p_cp.add_argument("--motif-kind", default=None)
    p_cp.add_argument("-o", "--output", default=None, help="Optional JSON report path.")
    p_cp.set_defaults(func=_cmd_check_profile)

    p_sy = sub.add_parser("synthesize", help="Synthesize a new profile-constrained editable trajectory.")
    p_sy.add_argument("--profile", required=True, help="Input .style.json StyleProfile path.")
    p_sy.add_argument("--motif", choices=["loop_train", "nested_whorl", "feather_fan", "sweep"], default="loop_train")
    p_sy.add_argument(
        "--carrier",
        choices=["s_curve", "c_arch", "spiral_arc", "wave", "diagonal_flourish", "crescent"],
        default="s_curve",
    )
    p_sy.add_argument("--count", type=int, default=8)
    p_sy.add_argument("--span", type=float, default=480.0)
    p_sy.add_argument("--amplitude", type=float, default=75.0)
    p_sy.add_argument("--sweep", type=float, default=1.0)
    p_sy.add_argument("--rotation", type=float, default=0.0)
    p_sy.add_argument("--continuous", action="store_true")
    p_sy.add_argument("-o", "--output", required=True, help="Output .deplume.json path.")
    p_sy.add_argument("--svg", default=None, help="Optional SVG output path.")
    p_sy.set_defaults(func=_cmd_synthesize)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
