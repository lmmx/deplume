"""Versioned editable document schema for deplume (.deplume.json, v1).

Represents ornamental penmanship via:
- reusable pen models (pointed flexible steel nib, broad nib, direct variable-width),
- Hobby G2 open and closed cubic spines with decoupled continuous C2 width profiles,
- integrated terminals (hairline taper, round, flat, G1 teardrop),
- explicit crossings with multi-hypothesis continuations and uncertainty scores,
- and editable procedural rules (loop trains, feather fans, nested whorls, cross-hatch).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


class CanvasSpec(BaseModel):
    width: float = 800.0
    height: float = 600.0
    units: str = "px"
    background: str = "#faf8f4"
    ink_color: str = "#161519"


class PenSpec(BaseModel):
    """Parametric nib/width model for rendering variable-width strokes."""

    id: str = "default"
    kind: Literal["pointed_flex", "broad_nib", "variable_width"] = "pointed_flex"
    # Pointed flexible nib (Spencerian / off-hand flourishing)
    hairline_width: float = 1.4
    max_width: float = 15.0
    nib_angle_deg: float = -55.0
    directional_strength: float = 0.55
    asymmetry: float = 0.0
    # Broad nib (italic / chancery)
    vertical_width: float = 12.0
    contrast: float = 0.25


class KnotSpec(BaseModel):
    x: float
    y: float
    pressure: float = 0.35
    wl: float | None = None
    wr: float | None = None
    point_type: Literal["smooth", "corner", "line"] = "smooth"
    in_angle_deg: float | None = None
    out_angle_deg: float | None = None
    tension_in: float = 1.0
    tension_out: float = 1.0


class WidthSample(BaseModel):
    """Decoupled continuous half-width sample at normalized arc length u in [0, 1]."""

    u: float = Field(..., ge=0.0, le=1.0)
    wl: float = Field(..., ge=0.0)
    wr: float = Field(..., ge=0.0)


class TerminalSpec(BaseModel):
    kind: Literal["taper", "round", "flat", "teardrop"] = "taper"
    tip_radius: float = 0.35
    taper_fraction: float = 0.08
    # Teardrop / ball terminal parameters
    cx: float = 0.0
    cy: float = 0.0
    rx: float = 10.0
    ry: float = 10.0
    angle_deg: float = 0.0
    phi_l_deg: float | None = None
    phi_r_deg: float | None = None
    neck_t_l: float = 0.42
    neck_t_r: float = 0.42
    bulb_t_l: float = 0.42
    bulb_t_r: float = 0.42


class IntrinsicSpineSpec(BaseModel):
    """First-class editable intrinsic signed-curvature-vs-arclength stroke spine.

    Preserves exact curvature, tangent evolution, and arclength parameterization all the way
    through editing and curvature-aware SVG/raster export without lossy point-only Hobby refits.
    """

    kind: Literal["bspline_kappa", "compact_whorl", "compact_loop_train"] = "bspline_kappa"
    x0: float = 0.0
    y0: float = 0.0
    theta0_rad: float = 0.0
    length: float = 200.0
    scale: float = 1.0
    sample_density_per_turn: int = 160

    # --- bspline_kappa fields ---
    degree: int = 3
    curvature_scale: float | None = None  # None = linear kappa; >0 = k0 * sinh(eta)
    interior_knots: list[float] = Field(default_factory=list)
    coeffs: list[float] = Field(default_factory=list)

    # --- compact_whorl fields ---
    handedness: int = -1
    a0: float = 1.8
    a1: float = 1.2
    a2: float = 0.0
    amp1_0: float = 0.0
    amp1_1: float = 0.0
    phi1: float = 0.0
    amp2_0: float = 0.45
    amp2_1: float = 0.0
    phi2: float = 0.0
    omega2: float = 0.0
    inf_bias: float = 0.0
    u_inf: float = 0.15

    # --- compact_loop_train fields ---
    n_loops: float = 8.0
    phase_offset: float = 0.0
    wave_kind: Literal["von_mises", "fourier_log"] = "von_mises"
    # Wobble-free 2-peak wrapped von Mises per-loop waveform (exact 2*pi normalized)
    vm_base: float = 0.04
    vm_c_r: float = 1.0
    vm_beta_r: float = 8.0
    vm_phi_r: float = 0.0
    vm_c_l: float = 1.0
    vm_beta_l: float = 8.0
    vm_phi_l: float = 3.14159265
    vm_c_arch: float = 0.12
    vm_beta_arch: float = 1.8
    vm_phi_arch: float = 1.5707963
    # Legacy fourier_log waveform coefficients
    wave_cos: list[float] = Field(default_factory=list)
    wave_sin: list[float] = Field(default_factory=list)
    bridge_offset: float = 0.0
    # Smooth progression across the loop sequence
    scale_poly: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    carrier_kappa: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    entry_frac: float = 0.25
    exit_frac: float = 0.25


class ContinuousWidthSpec(BaseModel):
    """First-class continuous analytic variable-width specification evaluated directly along u.

    Eliminates coarse global width-sample caps (such as 96-sample resampling on multi-loop strokes).
    """

    regime: Literal["cyclic_nib", "open_envelope", "hairline"] = "cyclic_nib"
    w_hair: float = 1.2
    theta_shade_deg: float = 0.0
    nib_exponent: float = 2.4
    env_coeffs: list[float] = Field(default_factory=lambda: [6.0])
    kappa_release: float = 0.0
    kappa_release_pow: float = 2.0
    asym_base: float = 0.0
    asym_kappa_slope: float = 0.0
    # Asymmetric swell bias in [-0.45, 0.45]: shifts swell outward (+) or inward (-) relative to spine
    asym_swell_bias: float = 0.0
    # Open pressure envelope extras
    u_peak: float = 0.42
    sig_l: float = 0.24
    sig_r: float = 0.26
    env_power: float = 1.8
    dir_blend: float = 0.35


class StrokeSpec(BaseModel):
    id: str
    group: str = "default"
    pen_id: str = "default"
    knots: list[KnotSpec] = Field(default_factory=list)
    closed: bool = False
    width_profile: list[WidthSample] = Field(default_factory=list)
    intrinsic_spine: IntrinsicSpineSpec | None = None
    continuous_width: ContinuousWidthSpec | None = None
    start_terminal: TerminalSpec = Field(default_factory=TerminalSpec)
    end_terminal: TerminalSpec = Field(default_factory=TerminalSpec)
    width_scale: float = 1.0
    polarity: Literal["ink", "cutout"] = "ink"
    z_order: int = 0
    rule_id: str | None = None
    rule_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CrossingArm(BaseModel):
    arm_id: str
    fragment_id: str
    end: Literal["start", "end"]
    entry_point: tuple[float, float]
    tangent_deg: float  # pointing OUTWARD away from crossing center
    curvature: float = 0.0
    width_px: float = 2.0
    width_slope: float = 0.0


class CrossingHypothesis(BaseModel):
    """One candidate continuation decomposition across an opaque crossing."""

    label: str
    pairs: list[tuple[str, str]]
    unpaired: list[str] = Field(default_factory=list)
    total_cost: float
    tangent_cost: float = 0.0
    collinearity_cost: float = 0.0
    curvature_cost: float = 0.0
    width_cost: float = 0.0
    probability: float = Field(..., ge=0.0, le=1.0)


class CrossingSpec(BaseModel):
    """Explicit crossing / junction record preserving decomposition uncertainty."""

    id: str
    center: tuple[float, float]
    radius: float
    kind: Literal["X_crossing", "T_junction", "Y_fork", "grazing_contact", "multi_crossing"] = "X_crossing"
    arms: list[CrossingArm]
    hypotheses: list[CrossingHypothesis]
    selected_hypothesis: int = 0
    entropy: float = 0.0
    ambiguous: bool = False
    stroke_ids: list[str] = Field(default_factory=list)


class LoopTrainRule(BaseModel):
    """Repeated elliptical loops transported along a smooth carrier spine."""

    id: str
    kind: Literal["loop_train"] = "loop_train"
    group: str = "loops"
    pen_id: str = "default"
    carrier_knots: list[KnotSpec]
    loop_count: int = Field(8, ge=1, le=200)
    spacing: float = Field(1.0, gt=0.0)  # multiplier on carrier span [0..1]
    start_u: float = 0.04
    end_u: float = 0.96
    rx_start: float = 26.0
    rx_end: float = 10.0
    ry_start: float = 14.0
    ry_end: float = 5.5
    tilt_deg: float = -35.0
    tilt_end_deg: float | None = None
    follow_tangent: bool = True
    continuous_coil: bool = False
    pressure: float = 0.55
    pressure_phase_deg: float = 120.0
    sweep_scale: float = 1.0
    rotation_deg: float = 0.0
    z_order: int = 0


class FeatherFanRule(BaseModel):
    """Graded family of sweeping pressure-modulated plume/feather strokes."""

    id: str
    kind: Literal["feather_fan"] = "feather_fan"
    group: str = "feathers"
    pen_id: str = "default"
    anchor_knots: list[KnotSpec]
    count: int = Field(7, ge=1, le=100)
    spacing: float = Field(1.0, gt=0.0)
    length_start: float = 120.0
    length_end: float = 220.0
    angle_start_deg: float = -22.0
    angle_end_deg: float = 14.0
    arch_start: float = 34.0
    arch_end: float = 52.0
    pressure: float = 0.75
    pressure_pos: float = 0.42
    sweep_scale: float = 1.0
    rotation_deg: float = 0.0
    z_order: int = 0


class NestedWhorlRule(BaseModel):
    """Concentric or drifting oval whorl / calligraphic spiral (e.g. bird breast)."""

    id: str
    kind: Literal["nested_whorl"] = "nested_whorl"
    group: str = "whorl"
    pen_id: str = "default"
    cx: float
    cy: float
    count: int = Field(4, ge=1, le=40)
    rx_outer: float = 95.0
    ry_outer: float = 58.0
    scale_step: float = 0.76
    drift_x: float = 8.0
    drift_y: float = -4.0
    rotation_deg: float = -12.0
    pressure: float = 0.72
    pressure_angle_deg: float = 105.0
    continuous_spiral: bool = False
    sweep_scale: float = 1.0
    z_order: int = 0


class CrossHatchRule(BaseModel):
    """Two intersecting curved families of fine tapering strokes (feather lattice)."""

    id: str
    kind: Literal["cross_hatch"] = "cross_hatch"
    group: str = "hatch"
    pen_id: str = "default"
    carrier_knots: list[KnotSpec]
    count_a: int = Field(10, ge=1, le=100)
    count_b: int = Field(10, ge=1, le=100)
    angle_a_deg: float = 48.0
    angle_b_deg: float = -48.0
    length: float = 46.0
    arch: float = 8.0
    pressure: float = 0.12
    spacing: float = 1.0
    rotation_deg: float = 0.0
    sweep_scale: float = 1.0
    z_order: int = 0


class ContinuousCoilRule(BaseModel):
    """Single-pen self-crossing continuous coil / trochoidal ribbon along a carrier spine."""

    id: str
    kind: Literal["continuous_coil"] = "continuous_coil"
    group: str = "coil"
    pen_id: str = "default"
    carrier_knots: list[KnotSpec]
    turns: float = Field(4.0, ge=0.5, le=120.0)
    phase_start_deg: float = 0.0
    direction: Literal[1, -1] = 1
    spacing: float = Field(1.0, gt=0.0)
    start_u: float = 0.04
    end_u: float = 0.96
    rx_start: float = 28.0
    rx_end: float = 16.0
    ry_start: float = 18.0
    ry_end: float = 10.0
    tilt_deg: float = -25.0
    tilt_end_deg: float | None = None
    follow_tangent: bool = True
    pressure: float = 0.55
    pressure_phase_deg: float = 110.0
    sweep_scale: float = 1.0
    rotation_deg: float = 0.0
    z_order: int = 0


ProceduralRule = Annotated[
    Union[LoopTrainRule, FeatherFanRule, NestedWhorlRule, CrossHatchRule, ContinuousCoilRule],
    Field(discriminator="kind"),
]


class MissingRegionSpec(BaseModel):
    """Polygon delineating a physically missing, damaged, or synthetically masked area."""

    id: str
    polygon: list[tuple[float, float]]
    kind: Literal["tear", "hole", "synthetic_mask"] = "tear"
    description: str = ""


class BoundaryStub(BaseModel):
    """Surviving stroke endpoint truncated at a missing-region boundary."""

    stub_id: str
    stroke_id: str
    end: Literal["start", "end"]
    point: tuple[float, float]
    tangent_deg: float  # pointing INTO the missing region
    curvature: float = 0.0
    width_px: float = 2.0
    width_slope: float = 0.0
    region_id: str = "missing_0"
    group: str = "recovered"


class CompletionHypothesis(BaseModel):
    """One ranked plausible continuation into a missing region (preserving ambiguity)."""

    id: str
    label: str
    strategy: Literal[
        "spline_extrapolation",
        "procedural_oval_loop",
        "macro_oval_sweep",
        "procedural_coil_continuation",
        "scroll_closure",
        "alt_pairing",
    ]
    description: str = ""
    pairings: list[tuple[str, str]] = Field(default_factory=list)
    unpaired_stubs: list[str] = Field(default_factory=list)
    region_pairings: dict[str, list[tuple[str, str]]] = Field(default_factory=dict)
    ambiguous_assignments: list[dict[str, Any]] = Field(default_factory=list)
    strokes: list[StrokeSpec] = Field(default_factory=list)
    rules: list[ProceduralRule] = Field(default_factory=list)
    cost_total: float = 0.0
    cost_breakdown: dict[str, float] = Field(default_factory=dict)
    probability: float = Field(0.0, ge=0.0, le=1.0)
    inferred_loop_count: int = 0


class DeplumeDocument(BaseModel):
    schema_version: Literal["deplume.v1"] = "deplume.v1"
    name: str = "untitled"
    description: str = ""
    canvas: CanvasSpec = Field(default_factory=CanvasSpec)
    pens: list[PenSpec] = Field(default_factory=lambda: [PenSpec()])
    strokes: list[StrokeSpec] = Field(default_factory=list)
    rules: list[ProceduralRule] = Field(default_factory=list)
    crossings: list[CrossingSpec] = Field(default_factory=list)
    missing_regions: list[MissingRegionSpec] = Field(default_factory=list)
    boundary_stubs: list[BoundaryStub] = Field(default_factory=list)
    completion_hypotheses: list[CompletionHypothesis] = Field(default_factory=list)
    selected_completion: int | None = None
    protected_groups: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def pen_map(self) -> dict[str, PenSpec]:
        m = {p.id: p for p in self.pens}
        if "default" not in m:
            m["default"] = PenSpec()
        return m

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent) + "\n"

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path | str) -> "DeplumeDocument":
        data = json.loads(Path(path).read_text())
        return cls.model_validate(data)
