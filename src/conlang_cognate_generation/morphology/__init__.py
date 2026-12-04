"""Inflectional paradigms, analogical leveling, citation shifts, and morphological innovations."""

from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
    apply_reduplication,
    fuse_word_form_boundaries,
)
from conlang_cognate_generation.morphology.paradigms import (
    ADJECTIVE_CELL_SPECS,
    FUNCTION_CELL_SPECS,
    NOUN_CELL_SPECS,
    VERB_CELL_SPECS,
    ParadigmAffixSpec,
    ParadigmEvolutionResult,
    ParadigmTemplate,
    ParadigmTemplateSet,
    apply_analogical_leveling,
    apply_citation_cell_shift,
    build_paradigm_templates,
    inflect_stem,
    initialize_paradigms,
    leveling_resistance_multiplier,
)

__all__ = [
    "ADJECTIVE_CELL_SPECS",
    "FUNCTION_CELL_SPECS",
    "NOUN_CELL_SPECS",
    "VERB_CELL_SPECS",
    "ParadigmAffixSpec",
    "ParadigmEvolutionResult",
    "ParadigmTemplate",
    "ParadigmTemplateSet",
    "apply_analogical_leveling",
    "apply_boundary_fusion",
    "apply_citation_cell_shift",
    "apply_clade_affixation",
    "apply_reduplication",
    "build_paradigm_templates",
    "fuse_word_form_boundaries",
    "inflect_stem",
    "initialize_paradigms",
    "leveling_resistance_multiplier",
]
