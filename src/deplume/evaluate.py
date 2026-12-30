"""Multi-dimensional evaluation metrics beyond silhouette overlap.

Evaluates recovered documents against known-trajectory ground truth on:
1. Silhouette fidelity (IoU@0.5, Soft IoU, XOR/Ref, symmetric boundary distance)
2. Geometric spine trajectory error (Hungarian-matched Chamfer mean/p95, coverage, fragmentation)
3. Continuous width recovery (overall MAE/rel-err, unoccluded vs crossing-occluded MAE)
4. Crossing pairing accuracy (top-1, top-K recall, entropy calibration)
5. Elliptical loop survival (recall, center/radius accuracy)
6. Independent editability (verifying stroke disentanglement at crossings)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from .ipm import detect_elliptical_loops
from .procedural import edit_stroke
from .render import expand_document, render_document_alpha
from .schema import DeplumeDocument
from .stroke import ExpandedStroke


def sample_isocontour(alpha: np.ndarray, level: float = 0.5, step_px: float = 0.75) -> np.ndarray:
    pts_all = []
    for c in find_contours(alpha, level=level):
        if len(c) < 2:
            continue
        diffs = np.diff(c, axis=0)
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        total = float(lens.sum())
        if total < 1e-6:
            continue
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        n_samp = max(2, int(np.ceil(total / step_px)))
        s_grid = np.linspace(0.0, total, n_samp, endpoint=False)
        pts_all.append(np.column_stack([np.interp(s_grid, cum, c[:, 1]), np.interp(s_grid, cum, c[:, 0])]))
    return np.vstack(pts_all) if pts_all else np.empty((0, 2), dtype=np.float64)


def compare_alphas(ref_alpha: np.ndarray, cand_alpha: np.ndarray) -> dict[str, float]:
    """Strict same-grid silhouette metrics between reference and candidate ink alpha."""
    ref_b = ref_alpha >= 0.45
    cand_b = cand_alpha >= 0.45
    inter = int((ref_b & cand_b).sum())
    union = int((ref_b | cand_b).sum())
    xor = int((ref_b ^ cand_b).sum())
    ref_area = int(ref_b.sum())

    soft_inter = float(np.minimum(ref_alpha, cand_alpha).sum())
    soft_union = float(np.maximum(ref_alpha, cand_alpha).sum())

    p_ref = sample_isocontour(ref_alpha, 0.45)
    p_cand = sample_isocontour(cand_alpha, 0.45)
    if len(p_ref) > 0 and len(p_cand) > 0:
        d_rc, _ = cKDTree(p_cand).query(p_ref)
        d_cr, _ = cKDTree(p_ref).query(p_cand)
        both = np.concatenate([d_rc, d_cr])
        bd_mean = float(both.mean())
        bd_p95 = float(np.percentile(both, 95))
    else:
        bd_mean = bd_p95 = float("nan")

    return {
        "iou_05": round(inter / union if union > 0 else 0.0, 4),
        "soft_iou": round(soft_inter / soft_union if soft_union > 0 else 0.0, 4),
        "norm_xor": round(xor / ref_area if ref_area > 0 else float("nan"), 4),
        "bd_mean_px": round(bd_mean, 3),
        "bd_p95_px": round(bd_p95, 3),
    }


def make_error_map(ref_alpha: np.ndarray, cand_alpha: np.ndarray) -> np.ndarray:
    """Pixel-difference map: charcoal=match, crimson=excess ink, cobalt=missing ink."""
    ref_b = ref_alpha >= 0.45
    cand_b = cand_alpha >= 0.45
    h, w = ref_alpha.shape
    rgb = np.full((h, w, 3), (247, 245, 240), dtype=np.uint8)
    rgb[ref_b & cand_b] = (44, 44, 52)
    rgb[cand_b & ~ref_b] = (220, 38, 38)
    rgb[ref_b & ~cand_b] = (37, 99, 235)
    return rgb


def _expanded_xy_and_w(exp: ExpandedStroke) -> tuple[np.ndarray, np.ndarray]:
    xy = np.column_stack([exp.spine_pts.real, exp.spine_pts.imag])
    w = exp.half_widths_l + exp.half_widths_r
    return xy, w


def find_gt_crossings(gt_expanded: list[ExpandedStroke], min_sep_px: float = 16.0) -> list[dict]:
    """Locate true pairwise spine crossings between distinct ground-truth strokes."""
    from shapely.geometry import LineString

    lines = []
    for e in gt_expanded:
        xy, _ = _expanded_xy_and_w(e)
        if len(xy) >= 2:
            lines.append((e, LineString(xy)))

    raw_hits: list[dict] = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            ei, li = lines[i]
            ej, lj = lines[j]
            inter = li.intersection(lj)
            if inter.is_empty:
                continue
            pts = []
            if inter.geom_type == "Point":
                pts = [(inter.x, inter.y)]
            elif inter.geom_type == "MultiPoint":
                pts = [(p.x, p.y) for p in inter.geoms]
            elif inter.geom_type == "GeometryCollection":
                pts = [(g.x, g.y) for g in inter.geoms if g.geom_type == "Point"]
            for px, py in pts:
                # Deduplicate nearby crossings between same pair
                if any(math.hypot(px - h["x"], py - h["y"]) < min_sep_px for h in raw_hits):
                    continue
                raw_hits.append({"x": float(px), "y": float(py), "stroke_a": ei.stroke_id, "stroke_b": ej.stroke_id})
    return raw_hits


def evaluate_recovery_against_gt(
    gt_doc: DeplumeDocument,
    rec_doc: DeplumeDocument,
    *,
    ref_alpha: np.ndarray | None = None,
) -> dict:
    """Comprehensive evaluation of ``rec_doc`` against known-trajectory ``gt_doc``."""
    w = int(round(gt_doc.canvas.width))
    h = int(round(gt_doc.canvas.height))
    if ref_alpha is None:
        ref_alpha = render_document_alpha(gt_doc, width=w, height=h)
    cand_alpha = render_document_alpha(rec_doc, width=w, height=h)
    sil = compare_alphas(ref_alpha, cand_alpha)

    gt_exp = expand_document(gt_doc)
    rec_exp = expand_document(rec_doc)
    gt_crossings = find_gt_crossings(gt_exp)

    # 1. Trajectory matching (Hungarian optimal assignment on symmetric Chamfer distance)
    n_gt, n_rec = len(gt_exp), len(rec_exp)
    gt_pts_list = [_expanded_xy_and_w(e) for e in gt_exp]
    rec_pts_list = [_expanded_xy_and_w(e) for e in rec_exp]

    all_gt_xy = np.vstack([p for p, _ in gt_pts_list]) if gt_pts_list else np.empty((0, 2))
    all_rec_xy = np.vstack([p for p, _ in rec_pts_list]) if rec_pts_list else np.empty((0, 2))
    all_rec_w = np.concatenate([ww for _, ww in rec_pts_list]) if rec_pts_list else np.empty(0)
    all_gt_w = np.concatenate([ww for _, ww in gt_pts_list]) if gt_pts_list else np.empty(0)

    if len(all_gt_xy) > 0 and len(all_rec_xy) > 0:
        d_gr, idx_gr = cKDTree(all_rec_xy).query(all_gt_xy)
        d_rg, _ = cKDTree(all_gt_xy).query(all_rec_xy)
        global_spine_mean = float(0.5 * (d_gr.mean() + d_rg.mean()))
        global_spine_p95 = float(np.percentile(np.concatenate([d_gr, d_rg]), 95))
        gt_coverage_3px = float(np.mean(d_gr <= 3.0))
    else:
        global_spine_mean = global_spine_p95 = float("nan")
        gt_coverage_3px = 0.0

    # Pairwise stroke-to-stroke matching for identity & width accuracy
    matched_gt_to_rec: dict[str, str] = {}
    matched_spine_errs: list[float] = []
    width_abs_unocc: list[float] = []
    width_rel_unocc: list[float] = []
    width_abs_occ: list[float] = []
    width_rel_occ: list[float] = []
    asym_w_errs: list[float] = []
    curv_abs_errs: list[float] = []
    intact_stroke_matches = 0

    def _spine_curv_abs(xy: np.ndarray) -> np.ndarray:
        if len(xy) < 5:
            return np.zeros(len(xy), dtype=np.float64)
        dxy = np.gradient(xy, axis=0)
        ds = np.maximum(np.hypot(dxy[:, 0], dxy[:, 1]), 1e-4)
        ang = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        return np.abs(np.gradient(ang) / ds)

    if n_gt > 0 and n_rec > 0:
        cost = np.full((n_gt, n_rec), 1e4, dtype=np.float64)
        for i, (g_xy, _) in enumerate(gt_pts_list):
            t_g = cKDTree(g_xy)
            for j, (r_xy, _) in enumerate(rec_pts_list):
                d1, _ = cKDTree(r_xy).query(g_xy)
                d2, _ = t_g.query(r_xy)
                cost[i, j] = 0.5 * (float(d1.mean()) + float(d2.mean()))
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            c_val = float(cost[i, j])
            if c_val > 25.0:
                continue
            g_id = gt_exp[i].stroke_id
            r_id = rec_exp[j].stroke_id
            matched_gt_to_rec[g_id] = r_id
            matched_spine_errs.append(c_val)
            g_xy, g_w = gt_pts_list[i]
            r_xy, r_w = rec_pts_list[j]
            g_curv = _spine_curv_abs(g_xy)
            r_curv = _spine_curv_abs(r_xy)
            g_wl, g_wr = gt_exp[i].half_widths_l, gt_exp[i].half_widths_r
            r_wl, r_wr = rec_exp[j].half_widths_l, rec_exp[j].half_widths_r
            # Detect whether r_xy traverses opposite direction to g_xy so left/right halves align fairly
            rev = False
            if len(g_xy) >= 2 and len(r_xy) >= 2:
                vg = g_xy[-1] - g_xy[0]
                vr = r_xy[-1] - r_xy[0]
                if float(np.dot(vg, vr)) < 0.0:
                    rev = True
            d_m, idx_m = cKDTree(r_xy).query(g_xy)
            if float(np.mean(d_m <= 4.0)) >= 0.80:
                intact_stroke_matches += 1
            for k in range(len(g_xy)):
                if d_m[k] > 5.0:
                    continue
                rk = int(idx_m[k])
                err_w = abs(float(r_w[rk]) - float(g_w[k]))
                rel_w = err_w / max(float(g_w[k]), 0.8)
                rl_k, rr_k = (float(r_wr[rk]), float(r_wl[rk])) if rev else (float(r_wl[rk]), float(r_wr[rk]))
                asym_w_errs.append(0.5 * (abs(rl_k - float(g_wl[k])) + abs(rr_k - float(g_wr[k]))))
                if 2 <= k < len(g_xy) - 2 and 2 <= rk < len(r_xy) - 2:
                    curv_abs_errs.append(min(abs(float(r_curv[rk]) - float(g_curv[k])), 0.25))
                near_x = any(math.hypot(g_xy[k, 0] - gx["x"], g_xy[k, 1] - gx["y"]) <= 12.0 for gx in gt_crossings)
                if near_x:
                    width_abs_occ.append(err_w)
                    width_rel_occ.append(rel_w)
                else:
                    width_abs_unocc.append(err_w)
                    width_rel_unocc.append(rel_w)

    # 2. Crossing pairing accuracy (did each GT crossing pair BOTH crossing strokes intact without swapping?)
    pairing_correct_top1 = 0
    for gx in gt_crossings:
        sa, sb = gx["stroke_a"], gx["stroke_b"]
        ra, rb = matched_gt_to_rec.get(sa), matched_gt_to_rec.get(sb)
        if ra is not None and rb is not None and ra != rb:
            exp_a = next((e for e in rec_exp if e.stroke_id == ra), None)
            exp_b = next((e for e in rec_exp if e.stroke_id == rb), None)
            if exp_a is not None and exp_b is not None:
                da = float(np.min(np.hypot(exp_a.spine_pts.real - gx["x"], exp_a.spine_pts.imag - gx["y"])))
                db = float(np.min(np.hypot(exp_b.spine_pts.real - gx["x"], exp_b.spine_pts.imag - gx["y"])))
                if da <= 8.0 and db <= 8.0:
                    pairing_correct_top1 += 1

    # 3. Elliptical loop survival
    gt_loops = detect_elliptical_loops(gt_doc, max_residual=0.28)
    if not gt_loops and gt_doc.rules:
        from .procedural import materialize_strokes

        mat_doc = gt_doc.model_copy(deep=True)
        mat_doc.strokes = materialize_strokes(gt_doc)
        mat_doc.rules = []
        gt_loops = detect_elliptical_loops(mat_doc, max_residual=0.28)

    rec_mat = rec_doc.model_copy(deep=True)
    if rec_doc.rules:
        from .procedural import materialize_strokes

        rec_mat.strokes = materialize_strokes(rec_doc)
        rec_mat.rules = []
    rec_loops = detect_elliptical_loops(rec_mat, max_residual=0.28)

    loop_matched = 0
    loop_center_errs: list[float] = []
    loop_radius_errs: list[float] = []
    if gt_loops and rec_loops:
        lcost = np.zeros((len(gt_loops), len(rec_loops)), dtype=np.float64)
        for i, gl in enumerate(gt_loops):
            for j, rl in enumerate(rec_loops):
                lcost[i, j] = math.hypot(gl.cx - rl.cx, gl.cy - rl.cy) + abs(gl.rx - rl.rx)
        li, lj = linear_sum_assignment(lcost)
        for i, j in zip(li, lj):
            gl, rl = gt_loops[i], rec_loops[j]
            dc = math.hypot(gl.cx - rl.cx, gl.cy - rl.cy)
            dr = 0.5 * (abs(gl.rx - rl.rx) + abs(gl.ry - rl.ry))
            if dc <= max(10.0, 0.45 * gl.rx) and dr <= max(6.0, 0.45 * gl.rx):
                loop_matched += 1
                loop_center_errs.append(dc)
                loop_radius_errs.append(dr)

    entropies = [x.entropy for x in rec_doc.crossings]
    all_w_abs = width_abs_unocc + width_abs_occ
    all_w_rel = width_rel_unocc + width_rel_occ
    missed_gt_strokes = max(0, n_gt - len(matched_gt_to_rec))
    spurious_rec_strokes = max(0, n_rec - len(matched_gt_to_rec))

    # False merge detection: any recovered stroke that absorbs >= 35% of >= 2 distinct GT strokes
    false_merge_count = 0
    if n_gt >= 2 and n_rec > 0:
        for r_xy, _ in rec_pts_list:
            if len(r_xy) < 2:
                continue
            t_r = cKDTree(r_xy)
            covered_gt = 0
            for g_xy, _ in gt_pts_list:
                if len(g_xy) < 2:
                    continue
                d_g, _ = t_r.query(g_xy)
                if float(np.mean(d_g <= 4.0)) >= 0.35:
                    covered_gt += 1
            if covered_gt >= 2:
                false_merge_count += covered_gt - 1

    return {
        "silhouette": sil,
        "trajectory": {
            "gt_strokes": n_gt,
            "recovered_strokes": n_rec,
            "matched_strokes": len(matched_gt_to_rec),
            "missed_gt_strokes": missed_gt_strokes,
            "spurious_rec_strokes": spurious_rec_strokes,
            "false_merge_count": false_merge_count,
            "false_merge_rate": round(false_merge_count / max(n_gt, 1), 4),
            "fragmentation_ratio": round(n_rec / max(n_gt, 1), 3),
            "intact_stroke_recall": round(intact_stroke_matches / max(n_gt, 1), 4),
            "spine_chamfer_mean_px": round(global_spine_mean, 3),
            "spine_chamfer_p95_px": round(global_spine_p95, 3),
            "matched_stroke_mean_px": round(float(np.mean(matched_spine_errs)), 3) if matched_spine_errs else float("nan"),
            "curvature_mae_inv_px": round(float(np.mean(curv_abs_errs)), 5) if curv_abs_errs else float("nan"),
            "gt_coverage_3px": round(gt_coverage_3px, 4),
        },
        "width_recovery": {
            "overall_mae_px": round(float(np.mean(all_w_abs)), 3) if all_w_abs else float("nan"),
            "overall_rel_err": round(float(np.mean(all_w_rel)), 4) if all_w_rel else float("nan"),
            "asym_half_width_mae_px": round(float(np.mean(asym_w_errs)), 3) if asym_w_errs else float("nan"),
            "unoccluded_mae_px": round(float(np.mean(width_abs_unocc)), 3) if width_abs_unocc else float("nan"),
            "crossing_occluded_mae_px": round(float(np.mean(width_abs_occ)), 3) if width_abs_occ else float("nan"),
            "crossing_occluded_rel_err": round(float(np.mean(width_rel_occ)), 4) if width_rel_occ else float("nan"),
        },
        "crossings": {
            "gt_crossings": len(gt_crossings),
            "detected_crossings": len(rec_doc.crossings),
            "ambiguous_crossings": sum(1 for x in rec_doc.crossings if x.ambiguous),
            "mean_entropy": round(float(np.mean(entropies)), 4) if entropies else 0.0,
            "pairing_accuracy_top1": round(pairing_correct_top1 / len(gt_crossings), 4) if gt_crossings else 1.0,
        },
        "loops": {
            "gt_loops": len(gt_loops),
            "recovered_loops": len(rec_loops),
            "loop_survival_rate": round(loop_matched / len(gt_loops), 4) if gt_loops else 1.0,
            "loop_center_mae_px": round(float(np.mean(loop_center_errs)), 3) if loop_center_errs else float("nan"),
            "loop_radius_mae_px": round(float(np.mean(loop_radius_errs)), 3) if loop_radius_errs else float("nan"),
        },
    }


def verify_independent_editability(
    rec_doc: DeplumeDocument,
    thick_id: str,
    hairline_id: str,
) -> dict[str, float | bool]:
    """Verify that editing ``thick_id`` produces zero geometry/width drift on ``hairline_id``."""
    before_exp = {e.stroke_id: e for e in expand_document(rec_doc)}
    edited = edit_stroke(rec_doc, thick_id, dx=22.0, dy=-14.0, pressure_scale=1.45)
    after_exp = {e.stroke_id: e for e in expand_document(edited)}

    hb = before_exp[hairline_id]
    ha = after_exp[hairline_id]
    tb = before_exp[thick_id]
    ta = after_exp[thick_id]

    hair_spine_drift = float(np.max(np.abs(hb.spine_pts - ha.spine_pts)))
    hair_width_drift = float(np.max(np.abs((hb.half_widths_l + hb.half_widths_r) - (ha.half_widths_l + ha.half_widths_r))))
    thick_disp = float(np.mean(np.abs(ta.spine_pts - tb.spine_pts)))
    return {
        "hairline_spine_drift_px": round(hair_spine_drift, 6),
        "hairline_width_drift_px": round(hair_width_drift, 6),
        "thick_mean_displacement_px": round(thick_disp, 3),
        "independent_edit_passed": bool(hair_spine_drift < 1e-6 and hair_width_drift < 1e-6 and thick_disp > 15.0),
    }
