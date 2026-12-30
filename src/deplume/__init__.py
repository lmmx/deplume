"""deplume: inverse procedural modelling and synthesis of ornamental penmanship."""

from .evaluate import compare_alphas, evaluate_recovery_against_gt, verify_independent_editability
from .geometry import CubicSeg, fit_ellipse_pca, solve_hobby_spline
from .ipm import detect_elliptical_loops, extract_procedural_rules
from .procedural import apply_variation, edit_stroke, materialize_strokes
from .recover import RecoveryConfig, RecoveryResult, recover_from_alpha, recover_from_image
from .render import document_to_svg, expand_document, make_contact_sheet, render_document_alpha, render_document_rgb
from .schema import (
    CanvasSpec,
    CrossHatchRule,
    CrossingArm,
    CrossingHypothesis,
    CrossingSpec,
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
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
    "CanvasSpec",
    "CrossHatchRule",
    "CrossingArm",
    "CrossingHypothesis",
    "CrossingSpec",
    "CubicSeg",
    "DeplumeDocument",
    "FeatherFanRule",
    "KnotSpec",
    "LoopTrainRule",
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
    "detect_elliptical_loops",
    "document_to_svg",
    "edit_stroke",
    "evaluate_recovery_against_gt",
    "expand_document",
    "extract_procedural_rules",
    "fit_ellipse_pca",
    "make_contact_sheet",
    "materialize_strokes",
    "recover_from_alpha",
    "recover_from_image",
    "render_document_alpha",
    "render_document_rgb",
    "solve_hobby_spline",
    "verify_independent_editability",
]
