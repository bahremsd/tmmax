"""Layer 4: design of coatings."""

import importlib

_MODULES = {
    "equivalent": (
        "EquivalentLayer",
        "HerpinResult",
        "equivalent_layer",
        "herpin_triplet",
        "qw_edges",
        "qw_stopband_halfwidth",
    ),
    "family": (
        "DesignFamily",
        "bare_substrate",
        "eliminate_one",
        "family_from_steps",
        "family_summary",
        "gradual_evolution",
        "pareto_front",
        "select_design",
    ),
    "io": ("load_design", "save_design", "write_report"),
    "library": (
        "DesignSpec",
        "beam_splitter_start",
        "chirped_mirror",
        "double_chirped_mirror",
        "edge_filter",
        "fabry_perot",
        "gti",
        "macneille_polarizer",
        "quarter_half_quarter",
        "quarter_wave_mirror",
        "single_layer_ar",
        "v_coat",
    ),
    "merits": ("Penalty", "merit", "merit_loss", "merit_per_target", "residual_vector", "target_residuals"),
    "needle": (
        "NeedleMap",
        "NeedleResult",
        "NeedleStep",
        "add_candidates",
        "best_needle",
        "needle_map",
        "needle_optimize",
        "needle_step",
    ),
    "notation": (
        "FormulaLayers",
        "formula_to_layers",
        "formula_to_stack",
        "parse_formula",
        "quarter_waves",
        "qwot_to_thickness",
        "stack_to_formula",
    ),
    "problems": ("PROBLEMS", "ProblemDef"),
    "optimize": ("MultistartResult", "apply_result", "consistency_curve", "multistart", "random_starts", "refine"),
    "reoptimize": ("reoptimize_remaining",),
    "report": ("DesignReport", "LayerTable", "design_report", "format_report", "layer_table"),
    "robust": ("MeritStats", "RobustResult", "expected_merit", "robust_merit", "robust_refine"),
    "rugate": (
        "FourierResult",
        "apodization",
        "discretize_profile",
        "fourier_synthesis",
        "index_to_fraction",
        "index_variables",
        "optical_to_physical",
        "quintic_step",
        "rugate_profile",
    ),
    "targets": (
        "Target",
        "TargetSet",
        "TargetSpec",
        "compile_targets",
        "custom_target",
        "evaluate_targets",
        "spectral_target",
        "target_from_points",
    ),
    "topology": (
        "Design",
        "can_insert",
        "check_design",
        "compact",
        "design_from_lists",
        "design_from_stack",
        "grow",
        "insert_layer",
        "merge_adjacent",
        "n_layers",
        "pad",
        "remove_thin",
        "reverse",
        "to_lists",
        "total_optical_thickness",
        "total_thickness",
    ),
}
_LAZY = {name: module for module, names in _MODULES.items() for name in names}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY})
