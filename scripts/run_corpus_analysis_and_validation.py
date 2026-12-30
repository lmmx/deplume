"""Extract quantitative constraints, fit StyleProfile on training motifs, and validate on held-out motifs.

Reads visual QC verdicts from corpus/annotations/qc_audit.json so only QC-approved
recoveries enter constraint measurement and profile fitting. Generates:
- corpus/measurements/corpus_measurements.json
- corpus/measurements/constraints_and_correlations.jpg
- corpus/profiles/offhand_ornamental_v1.style.json
- corpus/profiles/heldout_validation_report.json
- corpus/profiles/heldout_validation_comparison.jpg
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from deplume import (
    DeplumeDocument,
    check_profile_constraints,
    compare_alphas,
    fit_style_profile,
    fit_unconstrained_spline_baseline,
    measure_document_constraints,
    regenerate_motif_with_profile,
    render_document_alpha,
    render_document_rgb,
    sample_stroke_kinematics,
)
from deplume.analysis import _safe_pearson
from deplume.preprocess import extract_ink_adaptive, load_grayscale
from deplume.procedural import materialize_strokes

ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = ROOT / "corpus" / "sources"
ANNOT_PATH = ROOT / "corpus" / "annotations" / "motifs.json"
QC_PATH = ROOT / "corpus" / "annotations" / "qc_audit.json"
REC_DIR = ROOT / "corpus" / "recoveries"
MEAS_DIR = ROOT / "corpus" / "measurements"
PROF_DIR = ROOT / "corpus" / "profiles"


def _crop_and_extract(img_path: Path, bbox: list[int], pp_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    with Image.open(img_path) as im:
        rgb_crop = np.asarray(im.convert("RGB").crop((x0, y0, x1, y1)), dtype=np.uint8)
    gray_crop = load_grayscale(img_path)[y0:y1, x0:x1]
    ink = extract_ink_adaptive(
        gray_crop,
        bg_window=int(pp_cfg.get("bg_window", 35)),
        noise_sigma_mult=float(pp_cfg.get("noise_sigma_mult", 3.2)),
        min_floor=float(pp_cfg.get("min_floor", 0.065)),
    )
    return rgb_crop, ink.alpha


def _count_doc_params(doc: DeplumeDocument) -> int:
    # Count free geometric + width degrees of freedom (excluding deterministically profile-derived widths)
    rules = doc.metadata.get("procedural_rules")
    if rules:
        # Each procedural rule uses ~12 macro parameters (carrier/anchor + count/scale/angle)
        return sum(12 for _ in rules)
    total = 0
    for st in doc.strokes:
        total += len(st.knots) * 2
        if not st.metadata.get("styled_by_profile"):
            total += len(st.width_profile) * 2
    return total


def _make_heldout_row(
    rgb_crop: np.ndarray,
    rec_doc: DeplumeDocument,
    prof_doc: DeplumeDocument,
    base_doc: DeplumeDocument,
    title: str,
    target_h: int = 260,
) -> Image.Image:
    h, w = rgb_crop.shape[:2]
    scale = target_h / max(h, 1)
    tw = max(140, int(round(w * scale)))
    th = target_h

    orig_im = Image.fromarray(rgb_crop).resize((tw, th), Image.Resampling.LANCZOS)
    rec_im = Image.fromarray(render_document_rgb(rec_doc, width=tw, height=th, background="#faf8f4"))
    prof_im = Image.fromarray(render_document_rgb(prof_doc, width=tw, height=th, background="#faf8f4"))
    base_im = Image.fromarray(render_document_rgb(base_doc, width=tw, height=th, background="#faf8f4"))

    pad = 8
    header = 28
    canvas = Image.new("RGB", (4 * tw + 5 * pad, th + header + 2 * pad), (242, 240, 235))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(22, 22, 28))

    labels = [
        "1. Original Reference",
        "2. Deplume Recovery",
        "3. Profile Regeneration",
        "4. Unconstrained Spline",
    ]
    for idx, (pim, lab) in enumerate(zip([orig_im, rec_im, prof_im, base_im], labels)):
        x = pad + idx * (tw + pad)
        y = header + pad
        canvas.paste(pim, (x, y))
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(175, 170, 162), width=1)
        draw.rectangle([x, y, x + min(tw, 162), y + 17], fill=(255, 255, 255))
        draw.text((x + 4, y + 2), lab, fill=(35, 35, 42))
    return canvas


def _plot_constraints_figure(train_docs, heldout_docs, profile, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=160)
    fig.patch.set_facecolor("#faf8f4")

    # Gather stroke-level and sample-level data for train and held-out
    def collect(docs_seq):
        k_rms, dk_rms = [], []
        thetas, w_rels, kappas, asyms = [], [], [], []
        cross_angs = []
        for _, doc, _ in docs_seq:
            pens = doc.pen_map()
            for st in materialize_strokes(doc):
                res = sample_stroke_kinematics(st, pens.get(st.pen_id, pens["default"]))
                if res is None:
                    continue
                kin, smp = res
                if kin.length_px < 12.0:
                    continue
                k_rms.append(math.log1p(kin.kappa_norm_rms))
                dk_rms.append(math.log1p(kin.dkappa_norm_rms))
                step = max(1, len(smp.u) // 24)
                w_base = max(float(np.percentile(smp.width_px, 15)), 0.4)
                thetas.append(smp.theta_rad[::step])
                w_rels.append(np.log1p(np.maximum(smp.width_px[::step] / w_base - 1.0, 0.0)))
                kappas.append(smp.kappa_norm[::step])
                asyms.append(smp.asymmetry[::step])
            mc = measure_document_constraints(doc)
            cross_angs.extend(mc["crossings_and_transitions"]["crossing_angles_deg"])
        return (
            np.asarray(k_rms),
            np.asarray(dk_rms),
            np.concatenate(thetas) if thetas else np.array([]),
            np.concatenate(w_rels) if w_rels else np.array([]),
            np.concatenate(kappas) if kappas else np.array([]),
            np.concatenate(asyms) if asyms else np.array([]),
            np.asarray(cross_angs),
        )

    tr_k, tr_dk, tr_th, tr_wr, tr_kn, tr_as, tr_xa = collect(train_docs)
    ho_k, ho_dk, ho_th, ho_wr, ho_kn, ho_as, ho_xa = collect(heldout_docs)

    # Panel A: Permissible kinematic envelope (log(1+kappa_rms) vs log(1+dkappa_rms))
    ax = axes[0, 0]
    ax.scatter(tr_k, tr_dk, s=16, alpha=0.45, color="#1f77b4", label=f"Train strokes (n={len(tr_k)})")
    ax.scatter(ho_k, ho_dk, s=22, alpha=0.65, color="#d95f02", marker="^", label=f"Held-out strokes (n={len(ho_k)})")
    # Draw fitted Mahalanobis q95 ellipse
    mu = np.array(profile.kinematics.joint_mean)
    inv_c = np.array(profile.kinematics.joint_cov_inv)
    cov = np.linalg.inv(inv_c)
    eigvals, eigvecs = np.linalg.eigh(cov)
    ang = np.linspace(0, 2 * math.pi, 160)
    r_m = profile.kinematics.mahalanobis_q95
    ell = (eigvecs @ (np.diag(np.sqrt(np.maximum(eigvals, 1e-6)) * r_m) @ np.vstack([np.cos(ang), np.sin(ang)]))).T + mu
    ax.plot(ell[:, 0], ell[:, 1], color="#111111", lw=2.0, ls="--", label=f"Fitted 95% envelope (M={r_m:.2f})")
    law = profile.kinematics.kappa_vs_dkappa_log
    xs_l = np.linspace(0.1, max(float(np.max(tr_k)) if len(tr_k) else 3.0, 3.0), 50)
    ax.plot(xs_l, law.slope * xs_l + law.intercept, color="#2ca02c", lw=1.8, label=f"Trend r={law.pearson_r:.2f}")
    ax.set_xlabel(r"$\log(1 + \tilde{\kappa}_{\mathrm{rms}})$ (scale-normalised curvature)")
    ax.set_ylabel(r"$\log(1 + \tilde{\kappa}'_{\mathrm{rms}})$ (curvature derivative)")
    ax.set_title("A. Permissible Pen Trajectory Kinematic Envelope")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Directional nib-axis width law (w/w_hair vs tangent orientation mod 180 deg)
    ax = axes[0, 1]
    bins = np.linspace(-90.0, 90.0, 19)
    centers = 0.5 * (bins[:-1] + bins[1:])
    th_deg = ((np.degrees(tr_th) + 90.0) % 180.0) - 90.0
    means, stds = [], []
    for i in range(len(bins) - 1):
        m = (th_deg >= bins[i]) & (th_deg < bins[i + 1])
        means.append(float(np.mean(tr_wr[m])) if np.any(m) else np.nan)
        stds.append(float(np.std(tr_wr[m]) / math.sqrt(max(int(np.sum(m)), 1))) if np.any(m) else 0.0)
    ax.errorbar(centers, means, yerr=stds, fmt="o-", color="#1f77b4", capsize=3, label="Train empirical mean ± SE")
    # Held-out binned curve
    th_ho = ((np.degrees(ho_th) + 90.0) % 180.0) - 90.0
    means_ho = [float(np.mean(ho_wr[(th_ho >= bins[i]) & (th_ho < bins[i + 1])])) if np.any((th_ho >= bins[i]) & (th_ho < bins[i + 1])) else np.nan for i in range(len(bins) - 1)]
    ax.plot(centers, means_ho, "^--", color="#d95f02", alpha=0.85, label="Held-out empirical mean")
    # Fitted nib curve
    grid_deg = np.linspace(-90.0, 90.0, 181)
    nd = profile.nib_dynamics
    pred_dir = nd.width_vs_nib_angle.intercept + nd.width_vs_nib_angle.slope * (
        np.abs(np.sin(np.radians(grid_deg - nd.nib_angle_deg.median))) ** nd.nib_exponent
    )
    ax.plot(
        grid_deg,
        pred_dir,
        color="#111111",
        lw=2.2,
        label=f"Fitted nib law (axis={nd.nib_angle_deg.median:.1f}°, r={nd.width_vs_nib_angle.pearson_r:.2f}, joint R²={nd.two_factor_width_law.r2_joint:.2f})",
    )
    ax.set_xlabel("Tangent orientation mod 180° (deg)")
    ax.set_ylabel(r"$\log(1 + \max(w/w_{\mathrm{hair}} - 1, 0))$")
    ax.set_title("B. Coupled Nib-Orientation & Motion-Width Law")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Direction-invariant asymmetric expansion vs signed curvature
    ax = axes[1, 0]
    k_c = np.clip(tr_kn, -15.0, 15.0)
    kbins = np.linspace(-12.0, 12.0, 17)
    kcent = 0.5 * (kbins[:-1] + kbins[1:])
    ameans, ases = [], []
    for i in range(len(kbins) - 1):
        m = (k_c >= kbins[i]) & (k_c < kbins[i + 1])
        ameans.append(float(np.mean(tr_as[m])) if np.sum(m) >= 5 else np.nan)
        ases.append(float(np.std(tr_as[m]) / math.sqrt(max(int(np.sum(m)), 1))) if np.sum(m) >= 5 else 0.0)
    ax.scatter(k_c[::6], tr_as[::6], s=7, alpha=0.14, color="#6b7280")
    ax.errorbar(kcent, ameans, yerr=ases, fmt="o-", color="#7c3aed", lw=1.8, capsize=3, label="Binned mean ± SE")
    alaw = nd.asymmetry_vs_signed_kappa
    ax.plot(kcent, alaw.slope * kcent + alaw.intercept, color="#111111", lw=2.0, ls="--", label=f"Linear fit (slope={alaw.slope:.4f}, r={alaw.pearson_r:.2f})")
    ax.axhline(0.0, color="#999999", lw=0.8)
    ax.axvline(0.0, color="#999999", lw=0.8)
    ax.set_xlabel(r"Signed scale-normalised curvature $\tilde{\kappa}(u)$")
    ax.set_ylabel(r"Asymmetry $(w_L - w_R)/(w_L + w_R)$")
    ax.set_title("C. Direction-Invariant Asymmetric Expansion vs Curvature")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel D: Crossing angle distribution (avoiding shallow grazing intersections)
    ax = axes[1, 1]
    if len(tr_xa) > 0:
        ax.hist(tr_xa, bins=np.linspace(0, 90, 19), alpha=0.65, color="#059669", density=True, label=f"Train crossings (n={len(tr_xa)}, med={np.median(tr_xa):.1f}°)")
    if len(ho_xa) > 0:
        ax.hist(ho_xa, bins=np.linspace(0, 90, 19), alpha=0.45, color="#d95f02", density=True, label=f"Held-out crossings (n={len(ho_xa)}, med={np.median(ho_xa):.1f}°)")
    ax.axvline(profile.crossings.crossing_angle_deg.median, color="#111111", lw=2.0, ls="--", label=f"Profile median = {profile.crossings.crossing_angle_deg.median:.1f}°")
    ax.set_xlabel("Acute crossing angle between distinct strokes (deg)")
    ax.set_ylabel("Density")
    ax.set_title("D. Inter-Stroke Crossing Angle Distribution")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.suptitle(f"Corpus Quantitative Constraints & Coupled Motion-Width Laws — {profile.name}", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, pil_kwargs={"quality": 90})
    plt.close(fig)


def main() -> None:
    MEAS_DIR.mkdir(parents=True, exist_ok=True)
    PROF_DIR.mkdir(parents=True, exist_ok=True)

    src_manifest = json.loads((SOURCES_DIR / "manifest.json").read_text())
    src_map = {r["specimen_id"]: SOURCES_DIR / r["filename"] for r in src_manifest["specimens"]}
    motifs_cfg = json.loads(ANNOT_PATH.read_text())["motifs"]
    qc_audit = json.loads(QC_PATH.read_text())["audits"]
    qc_map = {a["motif_id"]: a for a in qc_audit}

    per_motif_meas: dict[str, dict] = {}
    train_docs: list[tuple[str, DeplumeDocument, str]] = []
    heldout_docs: list[tuple[str, DeplumeDocument, str]] = []
    motif_cfg_map = {m["motif_id"]: m for m in motifs_cfg}

    for m in motifs_cfg:
        mid = m["motif_id"]
        mkind = m["motif_kind"]
        split = m["split"]
        qa = qc_map.get(mid, {"qc_status": "accepted"})
        if qa["qc_status"] == "excluded_ambiguous":
            print(f"[SKIP QC-excluded] {mid}: {qa.get('qc_notes', '')}")
            continue

        doc = DeplumeDocument.load(REC_DIR / f"{mid}.deplume.json")
        meas = measure_document_constraints(doc, motif_kind=mkind)
        meas["split"] = split
        meas["specimen_id"] = m["specimen_id"]
        meas["qc_status"] = qa["qc_status"]
        per_motif_meas[mid] = meas

        if split == "train":
            train_docs.append((mid, doc, mkind))
        else:
            heldout_docs.append((mid, doc, mkind))

    # Fit StyleProfile STRICTLY on QC-accepted training motifs
    profile = fit_style_profile(
        train_docs,
        name="offhand_ornamental_v1",
        version="1.0.0",
        description=(
            "Versioned style profile fitted strictly on QC-accepted training motifs across "
            "four 19th-century off-hand ornamental penmanship specimens (W. E. Dennis 1896 swan, "
            "W. E. Dennis bird plume fan, American E Pluribus Unum eagle, and cream-paper lattice swan)."
        ),
        provenance={
            "corpus_sources_manifest": "corpus/sources/manifest.json",
            "corpus_motifs_manifest": "corpus/annotations/motifs.json",
            "qc_audit": "corpus/annotations/qc_audit.json",
            "train_motif_ids": [t[0] for t in train_docs],
            "heldout_motif_ids": [h[0] for h in heldout_docs],
            "excluded_motif_ids": [a["motif_id"] for a in qc_audit if a["qc_status"] == "excluded_ambiguous"],
        },
    )
    prof_path = PROF_DIR / "offhand_ornamental_v1.style.json"
    profile.save(prof_path)
    print(f"\nSaved fitted StyleProfile -> {prof_path}")
    print(
        f"  Nib angle={profile.nib_dynamics.nib_angle_deg.median:.1f} deg "
        f"(r={profile.nib_dynamics.width_vs_nib_angle.pearson_r:.3f}, "
        f"R2_dir={profile.nib_dynamics.two_factor_width_law.r2_direction_only:.3f}, "
        f"R2_joint={profile.nib_dynamics.two_factor_width_law.r2_joint:.3f})"
    )
    print(
        f"  Asym-vs-kappa r={profile.nib_dynamics.asymmetry_vs_signed_kappa.pearson_r:.3f} "
        f"(slope={profile.nib_dynamics.asymmetry_vs_signed_kappa.slope:.5f}), "
        f"Contrast med={profile.nib_dynamics.contrast_ratio.median:.2f}x"
    )
    print(
        f"  Loop trains (n={profile.loop_train.sample_trains}): ecc={profile.loop_train.eccentricity.median:.3f}, "
        f"pitch/rx={profile.loop_train.pitch_over_rx.median:.3f}, tilt={profile.loop_train.relative_tilt_deg.median:.1f} deg"
    )
    print(
        f"  Nested whorls (n={profile.nested_whorl.sample_whorls}): ecc={profile.nested_whorl.eccentricity.median:.3f}, "
        f"scale_step={profile.nested_whorl.scale_step.median:.3f}, drift_mag/rx={profile.nested_whorl.drift_mag_over_rx.median:.3f}"
    )
    print(
        f"  Feather fans (n={profile.feather_fan.sample_fans}): div={profile.feather_fan.divergence_deg_per_stroke.median:.2f} deg, "
        f"arch/len={profile.feather_fan.arch_over_length.median:.3f}, arch-len r={profile.feather_fan.arch_vs_length.pearson_r:.3f}"
    )

    # Save full corpus measurements summary
    meas_out = {
        "schema_version": "deplume.corpus_measurements.v1",
        "train_motif_count": len(train_docs),
        "heldout_motif_count": len(heldout_docs),
        "profile_summary": {
            "nib_angle_deg": profile.nib_dynamics.nib_angle_deg.model_dump(),
            "contrast_ratio": profile.nib_dynamics.contrast_ratio.model_dump(),
            "two_factor_width_law": profile.nib_dynamics.two_factor_width_law.model_dump(),
            "asymmetry_vs_signed_kappa": profile.nib_dynamics.asymmetry_vs_signed_kappa.model_dump(),
            "kappa_vs_dkappa_log": profile.kinematics.kappa_vs_dkappa_log.model_dump(),
            "crossing_angle_deg": profile.crossings.crossing_angle_deg.model_dump(),
        },
        "motifs": per_motif_meas,
    }
    (MEAS_DIR / "corpus_measurements.json").write_text(json.dumps(meas_out, indent=2) + "\n")

    # Plot quantitative constraint relationships figure
    _plot_constraints_figure(train_docs, heldout_docs, profile, MEAS_DIR / "constraints_and_correlations.jpg")

    # Validate on held-out motifs: Profile-Constrained Regeneration vs Unconstrained Spline Baseline
    val_rows: list[dict] = []
    comp_panels: list[Image.Image] = []
    print("\n--- Held-Out Validation (Profile-Constrained vs Unconstrained Spline) ---")
    for mid, rec_doc, mkind in heldout_docs:
        m_cfg = motif_cfg_map[mid]
        rgb_crop, orig_alpha = _crop_and_extract(src_map[m_cfg["specimen_id"]], m_cfg["bbox_xyxy"], m_cfg.get("preprocess", {}))
        h, w = orig_alpha.shape

        prof_doc = regenerate_motif_with_profile(rec_doc, profile, motif_kind=mkind)
        base_doc = fit_unconstrained_spline_baseline(rec_doc, knots_per_stroke=4)

        prof_doc.save(PROF_DIR / f"heldout_{mid}_profile_regen.deplume.json")
        base_doc.save(PROF_DIR / f"heldout_{mid}_unconstrained.deplume.json")

        a_rec = render_document_alpha(rec_doc, width=w, height=h)
        a_prof = render_document_alpha(prof_doc, width=w, height=h)
        a_base = render_document_alpha(base_doc, width=w, height=h)

        m_rec_orig = compare_alphas(orig_alpha, a_rec)
        m_prof_orig = compare_alphas(orig_alpha, a_prof)
        m_base_orig = compare_alphas(orig_alpha, a_base)

        c_rec = check_profile_constraints(rec_doc, profile, motif_kind=mkind)
        c_prof = check_profile_constraints(prof_doc, profile, motif_kind=mkind)
        c_base = check_profile_constraints(base_doc, profile, motif_kind=mkind)

        meas_rec = measure_document_constraints(rec_doc, motif_kind=mkind)
        meas_prof = measure_document_constraints(prof_doc, motif_kind=mkind)
        meas_base = measure_document_constraints(base_doc, motif_kind=mkind)

        row = {
            "motif_id": mid,
            "specimen_id": m_cfg["specimen_id"],
            "motif_kind": mkind,
            "recovery_vs_orig": m_rec_orig,
            "profile_regen_vs_orig": m_prof_orig,
            "unconstrained_vs_orig": m_base_orig,
            "profile_conformance_rec": c_rec.overall_score,
            "profile_conformance_regen": c_prof.overall_score,
            "profile_conformance_unconstrained": c_base.overall_score,
            "nib_r_rec": meas_rec["nib_coupling"]["width_vs_nib_angle"]["pearson_r"],
            "nib_r_regen": meas_prof["nib_coupling"]["width_vs_nib_angle"]["pearson_r"],
            "nib_r_unconstrained": meas_base["nib_coupling"]["width_vs_nib_angle"]["pearson_r"],
            "contrast_rec": meas_rec["nib_coupling"]["contrast_ratio"],
            "contrast_regen": meas_prof["nib_coupling"]["contrast_ratio"],
            "contrast_unconstrained": meas_base["nib_coupling"]["contrast_ratio"],
            "param_count_rec": _count_doc_params(rec_doc),
            "param_count_regen": _count_doc_params(prof_doc),
            "param_count_unconstrained": _count_doc_params(base_doc),
        }
        val_rows.append(row)
        print(
            f"  {mid:26s} ({mkind:14s}) | "
            f"Conf: rec={c_rec.overall_score:.3f} prof={c_prof.overall_score:.3f} unconst={c_base.overall_score:.3f} | "
            f"Contrast: rec={row['contrast_rec']:.2f} prof={row['contrast_regen']:.2f} unconst={row['contrast_unconstrained']:.2f} | "
            f"sIoU: prof={m_prof_orig['soft_iou']:.3f} unconst={m_base_orig['soft_iou']:.3f} | "
            f"Params: prof={row['param_count_regen']} vs unconst={row['param_count_unconstrained']}"
        )

        title = (
            f"{mid} [{mkind}]  Conf: prof={c_prof.overall_score:.2f} vs unconst={c_base.overall_score:.2f}  "
            f"| Contrast: rec={row['contrast_rec']:.1f}x, prof={row['contrast_regen']:.1f}x, unconst={row['contrast_unconstrained']:.1f}x  "
            f"| Params: {row['param_count_regen']} vs {row['param_count_unconstrained']}"
        )
        comp_panels.append(_make_heldout_row(rgb_crop, rec_doc, prof_doc, base_doc, title))

    # Stack held-out comparison sheet
    if comp_panels:
        max_w = max(p.width for p in comp_panels)
        tot_h = sum(p.height for p in comp_panels) + 8 * (len(comp_panels) + 1)
        sheet = Image.new("RGB", (max_w + 16, tot_h), (225, 223, 218))
        y = 8
        for p in comp_panels:
            sheet.paste(p, (8, y))
            y += p.height + 8
        sheet.save(PROF_DIR / "heldout_validation_comparison.jpg", format="JPEG", quality=90, subsampling=0)

    agg = {
        "heldout_count": len(val_rows),
        "mean_conformance_rec": round(float(np.mean([r["profile_conformance_rec"] for r in val_rows])), 4),
        "mean_conformance_profile_regen": round(float(np.mean([r["profile_conformance_regen"] for r in val_rows])), 4),
        "mean_conformance_unconstrained": round(float(np.mean([r["profile_conformance_unconstrained"] for r in val_rows])), 4),
        "mean_contrast_err_profile_regen": round(float(np.mean([abs(r["contrast_regen"] - r["contrast_rec"]) for r in val_rows])), 4),
        "mean_contrast_err_unconstrained": round(float(np.mean([abs(r["contrast_unconstrained"] - r["contrast_rec"]) for r in val_rows])), 4),
        "mean_params_profile_regen": round(float(np.mean([r["param_count_regen"] for r in val_rows])), 1),
        "mean_params_unconstrained": round(float(np.mean([r["param_count_unconstrained"] for r in val_rows])), 1),
    }
    report = {"schema_version": "deplume.heldout_validation.v1", "aggregate": agg, "heldout_motifs": val_rows}
    (PROF_DIR / "heldout_validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nAggregate held-out validation:", json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
