"""Versioned machine-readable style profile schema, fitting, loading, and constraint checking.

A ``StyleProfile`` (``schema_version = "deplume.style_profile.v1"``) encodes the
underlying construction principles of a penmanship corpus:
- Scale-normalized permissible trajectory envelope (curvature, curvature derivative,
  MVC energy, turning angle, inflection rate, and joint ``(kappa, dkappa)`` Mahalanobis bound)
- Coupled nib-kinematic width law (nib orientation, directional swell exponent,
  two-factor direction + curvature width regression, direction-invariant asymmetry vs curvature,
  pressure envelope shape, and terminal taper)
- Procedural family structural laws with quantified uncertainties and cross-parameter
  couplings (loop trains, nested whorls, feather fans)
- Crossing and inter-stroke transition constraints.

No specimen-specific constants or recovered coordinates are stored in the library.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from pydantic import BaseModel, Field

from .analysis import (
    StrokeKinematics,
    StrokeSamples,
    _safe_pearson,
    fit_nib_kinematic_coupling,
    measure_crossings_and_transitions,
    measure_feather_fan_metrics,
    measure_loop_train_metrics,
    measure_nested_whorl_metrics,
    sample_stroke_kinematics,
)
from .procedural import materialize_strokes
from .schema import DeplumeDocument


class UncertainParam(BaseModel):
    """Empirical distribution summary with 95% confidence interval on the mean."""

    mean: float
    std: float = 0.0
    median: float
    q10: float
    q90: float
    ci95_low: float
    ci95_high: float
    n: int = 0

    @classmethod
    def from_values(cls, vals: Sequence[float], default: float = 0.0) -> "UncertainParam":
        arr = np.asarray([v for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
        if len(arr) == 0:
            return cls(
                mean=default,
                std=0.0,
                median=default,
                q10=default,
                q90=default,
                ci95_low=default,
                ci95_high=default,
                n=0,
            )
        m = float(np.mean(arr))
        s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        se = s / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
        return cls(
            mean=round(m, 5),
            std=round(s, 5),
            median=round(float(np.median(arr)), 5),
            q10=round(float(np.percentile(arr, 10)), 5),
            q90=round(float(np.percentile(arr, 90)), 5),
            ci95_low=round(m - 1.96 * se, 5),
            ci95_high=round(m + 1.96 * se, 5),
            n=int(len(arr)),
        )


class CorrelatedLaw(BaseModel):
    """Fitted linear relationship ``y = slope * x + intercept`` with correlation and residual spread."""

    x_name: str
    y_name: str
    slope: float = 0.0
    intercept: float = 0.0
    pearson_r: float = 0.0
    r2: float = 0.0
    residual_std: float = 0.0
    n: int = 0

    def predict(self, x: float) -> float:
        return self.slope * x + self.intercept

    @classmethod
    def fit(cls, x_name: str, y_name: str, x: Sequence[float], y: Sequence[float]) -> "CorrelatedLaw":
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(xa) & np.isfinite(ya)
        r, sl, ic, rstd = _safe_pearson(xa[mask], ya[mask])
        return cls(
            x_name=x_name,
            y_name=y_name,
            slope=round(sl, 5),
            intercept=round(ic, 5),
            pearson_r=round(r, 4),
            r2=round(r * r, 4),
            residual_std=round(rstd, 5),
            n=int(np.sum(mask)),
        )


class TwoFactorWidthLaw(BaseModel):
    """Coupled motion-to-width law ``log1p(max(w/w_hair - 1, 0)) = intercept + coef_dir * |sin(theta - theta_nib)|^gamma + coef_log_kappa * log1p(|kappa_norm|)``."""

    intercept: float = 0.0
    coef_dir: float = 0.8
    coef_log_kappa: float = 0.0
    r2_direction_only: float = 0.0
    r2_joint: float = 0.0
    residual_std: float = 0.25

    def predict_width_ratio(self, theta_rad: float, kappa_norm: float, nib_angle_deg: float, nib_exponent: float) -> float:
        """Predict relative width ``w / w_hair >= 1.0`` from tangent angle and scale-normalized curvature."""
        dir_f = abs(math.sin(theta_rad - math.radians(nib_angle_deg))) ** nib_exponent
        log_k = math.log1p(abs(kappa_norm))
        pred_log = self.intercept + self.coef_dir * dir_f + self.coef_log_kappa * log_k
        pred_log = max(0.0, min(pred_log, 3.2))
        return 1.0 + math.expm1(pred_log)


class KinematicEnvelope(BaseModel):
    """Scale-normalized permissible trajectory constraints of a pen stroke."""

    kappa_norm_rms: UncertainParam
    kappa_norm_p90: UncertainParam
    kappa_norm_max: UncertainParam
    dkappa_norm_rms: UncertainParam
    log_mvc_energy: UncertainParam
    elastica_energy: UncertainParam
    total_turning_deg: UncertainParam
    inflections_per_stroke: UncertainParam
    chord_to_arc_ratio: UncertainParam
    kappa_vs_dkappa_log: CorrelatedLaw
    # Joint 2D Gaussian envelope in z = [log1p(kappa_norm_rms), log1p(dkappa_norm_rms)]
    joint_mean: tuple[float, float] = (1.5, 2.5)
    joint_cov_inv: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
    mahalanobis_q95: float = 3.0

    def mahalanobis_distance(self, kappa_rms: float, dkappa_rms: float) -> float:
        z = np.array([math.log1p(max(kappa_rms, 0.0)), math.log1p(max(dkappa_rms, 0.0))], dtype=np.float64)
        mu = np.array(self.joint_mean, dtype=np.float64)
        inv_c = np.array(self.joint_cov_inv, dtype=np.float64)
        d = z - mu
        val = float(d @ inv_c @ d)
        return math.sqrt(max(val, 0.0))


class NibDynamicsModel(BaseModel):
    """Coupled pen orientation, pressure envelope, asymmetric expansion, and terminal taper laws."""

    nib_angle_deg: UncertainParam
    swell_axis_deg: float
    nib_exponent: float = 1.5
    contrast_ratio: UncertainParam
    hairline_over_length: UncertainParam
    peak_width_u: UncertainParam
    swell_fwhm_u: UncertainParam
    swell_skewness: UncertainParam
    start_taper_fraction: UncertainParam
    end_taper_fraction: UncertainParam
    start_tip_ratio: UncertainParam
    end_tip_ratio: UncertainParam
    asymmetry_abs_mean: UncertainParam
    width_vs_nib_angle: CorrelatedLaw
    width_vs_abs_kappa: CorrelatedLaw
    width_vs_dkappa: CorrelatedLaw
    asymmetry_vs_signed_kappa: CorrelatedLaw
    two_factor_width_law: TwoFactorWidthLaw


class LoopTrainFamilyProfile(BaseModel):
    """Fitted construction laws for elliptical loop trains and continuous coils."""

    eccentricity: UncertainParam
    aspect_ratio: UncertainParam
    pitch_over_rx: UncertainParam
    overlap_ratio: UncertainParam
    relative_tilt_deg: UncertainParam
    center_drift_over_rx: UncertainParam
    growth_decay_step: UncertainParam
    pressure_phase_deg: UncertainParam
    pitch_vs_rx: CorrelatedLaw
    width_vs_rx: CorrelatedLaw
    sample_trains: int = 0


class NestedWhorlFamilyProfile(BaseModel):
    """Fitted construction laws for concentric or drifting oval whorls."""

    eccentricity: UncertainParam
    aspect_ratio: UncertainParam
    scale_step: UncertainParam
    drift_x_over_rx: UncertainParam
    drift_y_over_rx: UncertainParam
    drift_mag_over_rx: UncertainParam
    rotation_drift_deg: UncertainParam
    width_decay_step: UncertainParam
    pressure_phase_deg: UncertainParam
    drift_vs_scale_step: CorrelatedLaw
    sample_whorls: int = 0


class FeatherFanFamilyProfile(BaseModel):
    """Fitted construction laws for graded sweeping plume / feather fans."""

    divergence_deg_per_stroke: UncertainParam
    total_spread_deg: UncertainParam
    length_step_ratio: UncertainParam
    arch_over_length: UncertainParam
    anchor_spacing_over_length: UncertainParam
    peak_width_u: UncertainParam
    arch_vs_length: CorrelatedLaw
    width_vs_length: CorrelatedLaw
    sample_fans: int = 0


class CrossingAndTransitionProfile(BaseModel):
    """Fitted crossing angle, width contrast, and inter-stroke transition constraints."""

    crossing_angle_deg: UncertainParam
    crossing_width_contrast: UncertainParam
    crossing_angle_vs_contrast: CorrelatedLaw
    join_tangent_diff_deg: UncertainParam
    join_width_ratio: UncertainParam
    join_length_ratio: UncertainParam


class StyleProfile(BaseModel):
    """Versioned, machine-readable ornamental penmanship style profile."""

    schema_version: Literal["deplume.style_profile.v1"] = "deplume.style_profile.v1"
    name: str = "untitled_style"
    version: str = "1.0.0"
    description: str = ""
    provenance: dict[str, Any] = Field(default_factory=dict)
    kinematics: KinematicEnvelope
    nib_dynamics: NibDynamicsModel
    loop_train: LoopTrainFamilyProfile
    nested_whorl: NestedWhorlFamilyProfile
    feather_fan: FeatherFanFamilyProfile
    crossings: CrossingAndTransitionProfile

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent) + "\n"

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path | str) -> "StyleProfile":
        data = json.loads(Path(path).read_text())
        return cls.model_validate(data)


def load_style_profile(path: Path | str) -> StyleProfile:
    """Load a versioned ``StyleProfile`` from disk."""
    return StyleProfile.load(path)


def fit_style_profile(
    motif_docs: Sequence[tuple[str, DeplumeDocument, str]],
    *,
    name: str = "fitted_style_profile",
    version: str = "1.0.0",
    description: str = "",
    provenance: dict[str, Any] | None = None,
    min_stroke_len_px: float = 12.0,
) -> StyleProfile:
    """Fit a generic ``StyleProfile`` from a collection of ``(motif_id, doc, motif_kind)`` tuples.

    All parameters and cross-variable correlations are estimated purely from the supplied
    documents; no corpus-specific hardcoded constants are injected.
    """
    all_kins: list[StrokeKinematics] = []
    all_samples: list[StrokeSamples] = []
    per_doc_nib_angles: list[float] = []
    hairline_over_lens: list[float] = []

    lt_records: list[dict[str, Any]] = []
    wh_records: list[dict[str, Any]] = []
    ff_records: list[dict[str, Any]] = []

    cross_angles: list[float] = []
    cross_contrasts: list[float] = []
    join_tan_diffs: list[float] = []
    join_w_ratios: list[float] = []
    join_l_ratios: list[float] = []

    for motif_id, doc, motif_kind in motif_docs:
        pens = doc.pen_map()
        mat_strokes = materialize_strokes(doc)
        doc_samples: list[StrokeSamples] = []
        for st in mat_strokes:
            pen = pens.get(st.pen_id, pens["default"])
            res = sample_stroke_kinematics(st, pen)
            if res is None:
                continue
            kin, smp = res
            if kin.length_px < min_stroke_len_px:
                continue
            all_kins.append(kin)
            all_samples.append(smp)
            doc_samples.append(smp)
            hairline_over_lens.append(kin.width_p10_px / max(kin.length_px, 1.0))

        if doc_samples:
            dc = fit_nib_kinematic_coupling(doc_samples)
            if dc["width_vs_nib_angle"]["pearson_r"] > 0.05:
                per_doc_nib_angles.append(float(dc["nib_angle_deg"]))

        if motif_kind in ("loop_train", "continuous_coil", "mixed", None):
            lt_records.extend(measure_loop_train_metrics(doc))
        if motif_kind in ("nested_whorl", "mixed", None):
            wh_records.extend(measure_nested_whorl_metrics(doc))
        if motif_kind in ("feather_fan", "mixed", None):
            ff_records.extend(measure_feather_fan_metrics(doc))

        cx = measure_crossings_and_transitions(doc)
        cross_angles.extend(cx["crossing_angles_deg"])
        cross_contrasts.extend(cx["crossing_width_contrasts"])
        join_tan_diffs.extend(cx["join_tangent_diffs_deg"])
        join_w_ratios.extend(cx["join_width_ratios"])
        join_l_ratios.extend(cx["join_length_ratios"])

    # 1. Kinematic envelope & joint (log_kappa_rms, log_dkappa_rms) Mahalanobis bound
    k_rms_arr = np.array([k.kappa_norm_rms for k in all_kins], dtype=np.float64)
    dk_rms_arr = np.array([k.dkappa_norm_rms for k in all_kins], dtype=np.float64)
    z_mat = (
        np.column_stack([np.log1p(np.maximum(k_rms_arr, 0.0)), np.log1p(np.maximum(dk_rms_arr, 0.0))])
        if len(all_kins) >= 4
        else np.array([[1.2, 2.2], [1.6, 2.6], [1.4, 2.4], [1.8, 2.8]])
    )
    mu_z = np.mean(z_mat, axis=0)
    cov_z = np.cov(z_mat.T) + np.eye(2) * 0.04
    inv_cov = np.linalg.inv(cov_z)
    diffs = z_mat - mu_z
    mdists = np.sqrt(np.maximum(np.sum((diffs @ inv_cov) * diffs, axis=1), 0.0))
    m_q95 = float(np.percentile(mdists, 95)) if len(mdists) >= 4 else 3.0

    kin_env = KinematicEnvelope(
        kappa_norm_rms=UncertainParam.from_values([k.kappa_norm_rms for k in all_kins], default=2.5),
        kappa_norm_p90=UncertainParam.from_values([k.kappa_norm_p90 for k in all_kins], default=4.5),
        kappa_norm_max=UncertainParam.from_values([k.kappa_norm_max for k in all_kins], default=7.0),
        dkappa_norm_rms=UncertainParam.from_values([k.dkappa_norm_rms for k in all_kins], default=12.0),
        log_mvc_energy=UncertainParam.from_values([k.log_mvc_energy for k in all_kins], default=2.2),
        elastica_energy=UncertainParam.from_values([k.elastica_energy for k in all_kins], default=10.0),
        total_turning_deg=UncertainParam.from_values([k.total_turning_deg for k in all_kins], default=140.0),
        inflections_per_stroke=UncertainParam.from_values([float(k.inflection_count) for k in all_kins], default=1.0),
        chord_to_arc_ratio=UncertainParam.from_values([k.chord_to_arc_ratio for k in all_kins], default=0.7),
        kappa_vs_dkappa_log=CorrelatedLaw.fit(
            "log1p_kappa_norm_rms",
            "log1p_dkappa_norm_rms",
            np.log1p(np.maximum(k_rms_arr, 0.0)),
            np.log1p(np.maximum(dk_rms_arr, 0.0)),
        ),
        joint_mean=(round(float(mu_z[0]), 5), round(float(mu_z[1]), 5)),
        joint_cov_inv=(
            (round(float(inv_cov[0, 0]), 5), round(float(inv_cov[0, 1]), 5)),
            (round(float(inv_cov[1, 0]), 5), round(float(inv_cov[1, 1]), 5)),
        ),
        mahalanobis_q95=round(max(m_q95, 2.2), 4),
    )

    # 2. Pooled nib-kinematic coupling (direction-invariant!)
    pooled = fit_nib_kinematic_coupling(all_samples)
    # Circular average / uncertainty of per-document nib angles modulo 180 deg around pooled angle
    ref_ang = float(pooled["nib_angle_deg"])
    unwrapped_angles = [
        ref_ang + (((a - ref_ang + 90.0) % 180.0) - 90.0) for a in per_doc_nib_angles
    ] or [ref_ang]

    open_kins = [k for k in all_kins if not k.closed]
    nib_model = NibDynamicsModel(
        nib_angle_deg=UncertainParam.from_values(unwrapped_angles, default=ref_ang),
        swell_axis_deg=float(pooled.get("swell_axis_deg", 45.0)),
        nib_exponent=float(pooled["nib_exponent"]),
        contrast_ratio=UncertainParam.from_values([k.width_contrast_ratio for k in all_kins], default=3.0),
        hairline_over_length=UncertainParam.from_values(hairline_over_lens, default=0.012),
        peak_width_u=UncertainParam.from_values([k.peak_width_u for k in open_kins], default=0.45),
        swell_fwhm_u=UncertainParam.from_values([k.swell_fwhm_u for k in open_kins], default=0.38),
        swell_skewness=UncertainParam.from_values([k.swell_skewness for k in open_kins], default=-0.05),
        start_taper_fraction=UncertainParam.from_values([k.start_taper_fraction for k in open_kins], default=0.14),
        end_taper_fraction=UncertainParam.from_values([k.end_taper_fraction for k in open_kins], default=0.18),
        start_tip_ratio=UncertainParam.from_values([k.start_tip_ratio for k in open_kins], default=0.35),
        end_tip_ratio=UncertainParam.from_values([k.end_tip_ratio for k in open_kins], default=0.32),
        asymmetry_abs_mean=UncertainParam.from_values([k.asymmetry_abs_mean for k in all_kins], default=0.08),
        width_vs_nib_angle=CorrelatedLaw(
            x_name="sin_theta_minus_nib_pow_gamma",
            y_name="log1p_width_ratio_excess",
            slope=pooled["width_vs_nib_angle"]["slope"],
            intercept=pooled["width_vs_nib_angle"]["intercept"],
            pearson_r=pooled["width_vs_nib_angle"]["pearson_r"],
            r2=pooled["width_vs_nib_angle"]["r2"],
            residual_std=pooled["width_vs_nib_angle"]["residual_std"],
            n=pooled["sample_count"],
        ),
        width_vs_abs_kappa=CorrelatedLaw(
            x_name="log1p_abs_kappa_norm",
            y_name="log1p_width_ratio_excess",
            slope=pooled["width_vs_abs_kappa"]["slope"],
            intercept=pooled["width_vs_abs_kappa"]["intercept"],
            pearson_r=pooled["width_vs_abs_kappa"]["pearson_r"],
            r2=pooled["width_vs_abs_kappa"]["r2"],
            residual_std=pooled["width_vs_abs_kappa"]["residual_std"],
            n=pooled["sample_count"],
        ),
        width_vs_dkappa=CorrelatedLaw(
            x_name="log1p_abs_dkappa_norm",
            y_name="log1p_width_ratio_excess",
            slope=pooled["width_vs_dkappa"]["slope"],
            intercept=pooled["width_vs_dkappa"]["intercept"],
            pearson_r=pooled["width_vs_dkappa"]["pearson_r"],
            r2=pooled["width_vs_dkappa"]["r2"],
            residual_std=pooled["width_vs_dkappa"]["residual_std"],
            n=pooled["sample_count"],
        ),
        asymmetry_vs_signed_kappa=CorrelatedLaw(
            x_name="signed_kappa_norm",
            y_name="width_asymmetry_l_minus_r",
            slope=pooled["asymmetry_vs_signed_kappa"]["slope"],
            intercept=pooled["asymmetry_vs_signed_kappa"]["intercept"],
            pearson_r=pooled["asymmetry_vs_signed_kappa"]["pearson_r"],
            r2=pooled["asymmetry_vs_signed_kappa"]["r2"],
            residual_std=pooled["asymmetry_vs_signed_kappa"]["residual_std"],
            n=pooled["sample_count"],
        ),
        two_factor_width_law=TwoFactorWidthLaw(**pooled["two_factor_width_law"]),
    )

    # 3. Loop train family profile
    lt_rx_pair, lt_pitch_pair = [], []
    lt_rx_w, lt_w_pair = [], []
    for r in lt_records:
        rxs = r.get("rx_samples", [])
        pts = r.get("pitch_samples", [])
        ws = r.get("width_samples", [])
        if len(rxs) >= 2 and len(pts) == len(rxs) - 1:
            for k_i in range(len(pts)):
                lt_rx_pair.append(0.5 * (rxs[k_i] + rxs[k_i + 1]))
                lt_pitch_pair.append(pts[k_i])
        if len(rxs) == len(ws) and len(ws) >= 2:
            lt_rx_w.extend(rxs)
            lt_w_pair.extend(ws)

    raw_tilts = [float(r["relative_tilt_deg_mean"]) for r in lt_records]
    if raw_tilts:
        t2 = np.radians(2.0 * np.asarray(raw_tilts, dtype=np.float64))
        t_ref = 0.5 * math.degrees(math.atan2(float(np.mean(np.sin(t2))), float(np.mean(np.cos(t2)))))
        unwrapped_tilts = [t_ref + (((t - t_ref + 90.0) % 180.0) - 90.0) for t in raw_tilts]
    else:
        unwrapped_tilts = []

    loop_prof = LoopTrainFamilyProfile(
        eccentricity=UncertainParam.from_values([r["eccentricity_mean"] for r in lt_records], default=0.78),
        aspect_ratio=UncertainParam.from_values([r["aspect_ratio_mean"] for r in lt_records], default=1.65),
        pitch_over_rx=UncertainParam.from_values([r["pitch_over_rx"] for r in lt_records], default=0.85),
        overlap_ratio=UncertainParam.from_values([r["overlap_ratio"] for r in lt_records], default=0.55),
        relative_tilt_deg=UncertainParam.from_values(unwrapped_tilts, default=-55.0),
        center_drift_over_rx=UncertainParam.from_values([r["center_drift_over_rx"] for r in lt_records], default=0.08),
        growth_decay_step=UncertainParam.from_values([r["growth_decay_step"] for r in lt_records], default=0.92),
        pressure_phase_deg=UncertainParam.from_values([r["pressure_phase_deg"] for r in lt_records], default=110.0),
        pitch_vs_rx=CorrelatedLaw.fit("mean_loop_rx_px", "pitch_px", lt_rx_pair, lt_pitch_pair),
        width_vs_rx=CorrelatedLaw.fit("loop_rx_px", "loop_peak_width_px", lt_rx_w, lt_w_pair),
        sample_trains=len(lt_records),
    )

    # 4. Nested whorl family profile
    whorl_prof = NestedWhorlFamilyProfile(
        eccentricity=UncertainParam.from_values([r["eccentricity_mean"] for r in wh_records], default=0.78),
        aspect_ratio=UncertainParam.from_values([r["aspect_ratio_mean"] for r in wh_records], default=1.65),
        scale_step=UncertainParam.from_values([r["scale_step"] for r in wh_records], default=0.76),
        drift_x_over_rx=UncertainParam.from_values([r["drift_x_over_rx"] for r in wh_records], default=0.05),
        drift_y_over_rx=UncertainParam.from_values([r["drift_y_over_rx"] for r in wh_records], default=-0.03),
        drift_mag_over_rx=UncertainParam.from_values([r["drift_mag_over_rx"] for r in wh_records], default=0.08),
        rotation_drift_deg=UncertainParam.from_values([r["rotation_drift_deg"] for r in wh_records], default=0.0),
        width_decay_step=UncertainParam.from_values([r["width_decay_step"] for r in wh_records], default=0.88),
        pressure_phase_deg=UncertainParam.from_values([r["pressure_phase_deg"] for r in wh_records], default=100.0),
        drift_vs_scale_step=CorrelatedLaw.fit(
            "scale_step",
            "drift_mag_over_rx",
            [r["scale_step"] for r in wh_records],
            [r["drift_mag_over_rx"] for r in wh_records],
        ),
        sample_whorls=len(wh_records),
    )

    # 5. Feather fan family profile
    ff_lens, ff_arches, ff_widths = [], [], []
    for r in ff_records:
        ff_lens.extend(r.get("length_samples", []))
        ff_arches.extend(r.get("arch_samples", []))
        ff_widths.extend(r.get("width_samples", []))

    fan_prof = FeatherFanFamilyProfile(
        divergence_deg_per_stroke=UncertainParam.from_values([r["divergence_deg_per_stroke"] for r in ff_records], default=6.0),
        total_spread_deg=UncertainParam.from_values([r["total_spread_deg"] for r in ff_records], default=35.0),
        length_step_ratio=UncertainParam.from_values([r["length_step_ratio_median"] for r in ff_records], default=1.08),
        arch_over_length=UncertainParam.from_values([r["arch_over_length_mean"] for r in ff_records], default=0.18),
        anchor_spacing_over_length=UncertainParam.from_values(
            [r["anchor_spacing_over_length"] for r in ff_records], default=0.12
        ),
        peak_width_u=UncertainParam.from_values([r["peak_width_u_mean"] for r in ff_records], default=0.38),
        arch_vs_length=CorrelatedLaw.fit("feather_length_px", "feather_arch_px", ff_lens, ff_arches),
        width_vs_length=CorrelatedLaw.fit("feather_length_px", "feather_peak_width_px", ff_lens, ff_widths),
        sample_fans=len(ff_records),
    )

    # 6. Crossings & transitions profile
    cross_prof = CrossingAndTransitionProfile(
        crossing_angle_deg=UncertainParam.from_values(cross_angles, default=55.0),
        crossing_width_contrast=UncertainParam.from_values(cross_contrasts, default=1.8),
        crossing_angle_vs_contrast=CorrelatedLaw.fit(
            "crossing_angle_deg", "crossing_width_contrast", cross_angles, cross_contrasts
        ),
        join_tangent_diff_deg=UncertainParam.from_values(join_tan_diffs, default=18.0),
        join_width_ratio=UncertainParam.from_values(join_w_ratios, default=1.35),
        join_length_ratio=UncertainParam.from_values(join_l_ratios, default=1.5),
    )

    prov = dict(provenance or {})
    prov.setdefault("fit_motif_ids", [m[0] for m in motif_docs])
    prov.setdefault("fit_stroke_count", len(all_kins))
    prov.setdefault("fit_sample_count", pooled["sample_count"])

    return StyleProfile(
        name=name,
        version=version,
        description=description,
        provenance=prov,
        kinematics=kin_env,
        nib_dynamics=nib_model,
        loop_train=loop_prof,
        nested_whorl=whorl_prof,
        feather_fan=fan_prof,
        crossings=cross_prof,
    )


class ConstraintCheckItem(BaseModel):
    name: str
    status: Literal["pass", "warn", "fail"]
    observed: float
    expected_range: tuple[float, float]
    score: float = Field(..., ge=0.0, le=1.0)
    detail: str = ""


class ConstraintCheckReport(BaseModel):
    profile_name: str
    document_name: str
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    stroke_count: int
    checks: list[ConstraintCheckItem] = Field(default_factory=list)


def _range_check(
    name: str,
    obs: float,
    lo: float,
    hi: float,
    *,
    soft_margin: float | None = None,
    detail: str = "",
) -> ConstraintCheckItem:
    span = max(hi - lo, 1e-4)
    margin = soft_margin if soft_margin is not None else 0.35 * span
    if lo <= obs <= hi:
        return ConstraintCheckItem(name=name, status="pass", observed=round(obs, 4), expected_range=(round(lo, 4), round(hi, 4)), score=1.0, detail=detail)
    dist = (lo - obs) if obs < lo else (obs - hi)
    score = max(0.0, 1.0 - dist / max(margin * 2.5, 1e-4))
    status: Literal["pass", "warn", "fail"] = "warn" if dist <= margin else "fail"
    return ConstraintCheckItem(
        name=name,
        status=status,
        observed=round(obs, 4),
        expected_range=(round(lo, 4), round(hi, 4)),
        score=round(score, 4),
        detail=detail,
    )


def check_profile_constraints(
    doc: DeplumeDocument,
    profile: StyleProfile,
    *,
    motif_kind: str | None = None,
) -> ConstraintCheckReport:
    """Validate whether a generated or recovered ``DeplumeDocument`` obeys ``profile``'s construction laws."""
    pens = doc.pen_map()
    mat_strokes = materialize_strokes(doc)
    kins: list[StrokeKinematics] = []
    samples: list[StrokeSamples] = []
    for st in mat_strokes:
        pen = pens.get(st.pen_id, pens["default"])
        res = sample_stroke_kinematics(st, pen)
        if res is None:
            continue
        kin, smp = res
        if kin.length_px >= 10.0:
            kins.append(kin)
            samples.append(smp)

    if not kins:
        return ConstraintCheckReport(
            profile_name=profile.name,
            document_name=doc.name,
            overall_score=0.0,
            passed=False,
            stroke_count=0,
            checks=[],
        )

    checks: list[ConstraintCheckItem] = []
    # 1. Kinematic Mahalanobis envelope compliance
    mdists = [profile.kinematics.mahalanobis_distance(k.kappa_norm_rms, k.dkappa_norm_rms) for k in kins]
    in_env_frac = float(np.mean([1.0 if d <= profile.kinematics.mahalanobis_q95 * 1.15 else 0.0 for d in mdists]))
    checks.append(
        _range_check(
            "kinematic_envelope_inlier_rate",
            in_env_frac,
            0.70,
            1.0,
            soft_margin=0.20,
            detail=f"median Mahalanobis={np.median(mdists):.2f} vs q95={profile.kinematics.mahalanobis_q95:.2f}",
        )
    )

    # 2. Scale-normalized MVC smoothness energy
    med_mvc = float(np.median([k.log_mvc_energy for k in kins]))
    checks.append(
        _range_check(
            "log_mvc_energy",
            med_mvc,
            max(0.0, profile.kinematics.log_mvc_energy.q10 - 0.5),
            profile.kinematics.log_mvc_energy.q90 + 0.5,
            detail="scale-normalized curvature-derivative smoothness",
        )
    )

    # 3. Nib directional width coupling alignment with profile's nib angle
    nib_rad = math.radians(profile.nib_dynamics.nib_angle_deg.median)
    gamma = profile.nib_dynamics.nib_exponent
    th_all = np.concatenate([s.theta_rad for s in samples])
    w_rel = np.concatenate(
        [np.log1p(np.maximum(s.width_px / max(float(np.percentile(s.width_px, 15)), 0.4) - 1.0, 0.0)) for s in samples]
    )
    dir_feat = np.abs(np.sin(th_all - nib_rad)) ** gamma
    r_nib, _, _, _ = _safe_pearson(dir_feat, w_rel)
    target_r = max(0.15, profile.nib_dynamics.width_vs_nib_angle.pearson_r * 0.6)
    checks.append(
        _range_check(
            "nib_directional_width_coupling_r",
            r_nib,
            target_r,
            1.0,
            soft_margin=0.20,
            detail=f"correlation with profile nib axis {profile.nib_dynamics.nib_angle_deg.median:.1f} deg",
        )
    )

    # 4. Width contrast ratio
    med_contrast = float(np.median([k.width_contrast_ratio for k in kins]))
    checks.append(
        _range_check(
            "width_contrast_ratio",
            med_contrast,
            max(1.2, profile.nib_dynamics.contrast_ratio.q10 * 0.8),
            profile.nib_dynamics.contrast_ratio.q90 * 1.35,
            detail="p95/p10 dynamic width contrast",
        )
    )

    # 5. Terminal taper on open strokes
    open_kins = [k for k in kins if not k.closed]
    if open_kins:
        med_tip = float(np.median([0.5 * (k.start_tip_ratio + k.end_tip_ratio) for k in open_kins]))
        checks.append(
            _range_check(
                "terminal_tip_ratio",
                med_tip,
                0.05,
                min(0.85, max(profile.nib_dynamics.start_tip_ratio.q90, profile.nib_dynamics.end_tip_ratio.q90) + 0.18),
                detail="entry/exit taper relative to peak width",
            )
        )

    # 6. Motif-specific geometric checks if applicable
    if motif_kind in ("loop_train", "continuous_coil") or any(r.kind == "loop_train" for r in doc.rules):
        lts = measure_loop_train_metrics(doc)
        if lts:
            lt = lts[0]
            checks.append(
                _range_check(
                    "loop_train_eccentricity",
                    float(lt["eccentricity_mean"]),
                    max(0.2, profile.loop_train.eccentricity.q10 - 0.12),
                    min(0.98, profile.loop_train.eccentricity.q90 + 0.12),
                )
            )
            checks.append(
                _range_check(
                    "loop_train_pitch_over_rx",
                    float(lt["pitch_over_rx"]),
                    max(0.25, profile.loop_train.pitch_over_rx.q10 * 0.75),
                    profile.loop_train.pitch_over_rx.q90 * 1.35,
                )
            )

    if motif_kind == "nested_whorl" or any(r.kind == "nested_whorl" for r in doc.rules):
        whs = measure_nested_whorl_metrics(doc)
        if whs:
            wh = whs[0]
            checks.append(
                _range_check(
                    "nested_whorl_scale_step",
                    float(wh["scale_step"]),
                    max(0.45, profile.nested_whorl.scale_step.q10 - 0.10),
                    min(0.95, profile.nested_whorl.scale_step.q90 + 0.10),
                )
            )

    if motif_kind == "feather_fan" or any(r.kind == "feather_fan" for r in doc.rules):
        ffs = measure_feather_fan_metrics(doc)
        if ffs:
            ff = ffs[0]
            checks.append(
                _range_check(
                    "feather_fan_arch_over_length",
                    float(ff["arch_over_length_mean"]),
                    max(0.03, profile.feather_fan.arch_over_length.q10 * 0.65),
                    profile.feather_fan.arch_over_length.q90 * 1.45,
                )
            )

    overall = float(np.mean([c.score for c in checks])) if checks else 0.0
    n_fail = sum(1 for c in checks if c.status == "fail")
    return ConstraintCheckReport(
        profile_name=profile.name,
        document_name=doc.name,
        overall_score=round(overall, 4),
        passed=(overall >= 0.72 and n_fail == 0),
        stroke_count=len(kins),
        checks=checks,
    )
