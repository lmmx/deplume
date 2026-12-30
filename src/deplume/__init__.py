"""deplume: inverse procedural modelling and synthesis of ornamental penmanship."""

from .coils import CoilTurn, detect_planar_oval_cycles, detect_self_crossing_turns, infer_continuous_coils
from .complete import (
    complete_missing_regions,
    estimate_surviving_motif_stats,
    evaluate_blind_completion_against_original,
    extract_boundary_stubs,
    mask_alpha_with_regions,
)
from .evaluate import compare_alphas, evaluate_recovery_against_gt, verify_independent_editability
from .geometry import CubicSeg, fit_ellipse_pca, solve_hobby_spline
from .ipm import detect_elliptical_loops, extract_procedural_rules
from .procedural import apply_variation, edit_stroke, materialize_strokes
from .recover import RecoveryConfig, RecoveryResult, recover_from_alpha, recover_from_image
from .render import document_to_svg, expand_document, make_contact_sheet, render_document_alpha, render_document_rgb
from .schema import (
    BoundaryStub,
    CanvasSpec,
    CompletionHypothesis,
    ContinuousCoilRule,
    CrossHatchRule,
    CrossingArm,
    CrossingHypothesis,
    CrossingSpec,
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
    MissingRegionSpec,
    NestedWhorlRule,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)
from .specimens import SPECIMEN_BUILDERS, build_specimen

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BoundaryStub",
    "CanvasSpec",
    "CoilTurn",
    "CompletionHypothesis",
    "ContinuousCoilRule",
    "CrossHatchRule",
    "CrossingArm",
    "CrossingHypothesis",
    "CrossingSpec",
    "CubicSeg",
    "DeplumeDocument",
    "FeatherFanRule",
    "KnotSpec",
    "LoopTrainRule",
    "MissingRegionSpec",
    "NestedWhorlRule",
    "PenSpec",
    "RecoveryConfig",
    "RecoveryResult",
    "SPECIMEN_BUILDERS",
    "StrokeSpec",
    "TerminalSpec",
    "WidthSample",
    "apply_variation",
    "build_specimen",
    "compare_alphas",
    "complete_missing_regions",
    "detect_elliptical_loops",
    "detect_planar_oval_cycles",
    "detect_self_crossing_turns",
    "document_to_svg",
    "edit_stroke",
    "estimate_surviving_motif_stats",
    "evaluate_blind_completion_against_original",
    "evaluate_recovery_against_gt",
    "expand_document",
    "extract_boundary_stubs",
    "extract_procedural_rules",
    "fit_ellipse_pca",
    "infer_continuous_coils",
    "make_contact_sheet",
    "mask_alpha_with_regions",
    "materialize_strokes",
    "recover_from_alpha",
    "recover_from_image",
    "render_document_alpha",
    "render_document_rgb",
    "solve_hobby_spline",
    "verify_independent_editability",
]
