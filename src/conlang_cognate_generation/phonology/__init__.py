"""Phonological representations, syllabification, inventory sampling, prosody/tone, and sound-change rules."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    ALL_CHAO_TONES,
    BASE_PHONEMES,
    BIPA_INVENTORY,
    CHAO_DIGITS,
    CHAO_DIGIT_SET,
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURE_WEIGHTS,
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    STANDARD_NATURAL_CLASSES,
    FeatureTuple,
    FeatureValue,
    FeatureVector,
    ToneLevel,
    apply_feature_delta,
    canonicalize_bipa_token,
    chao_tone_distance,
    default_chao_realization_table,
    feature_distance,
    feature_vector_distance,
    format_chao_tone,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
    is_valid_bipa_token,
    lookup_by_features,
    matches_feature_bundle,
    members_of_feature_bundle,
    members_of_natural_class,
    natural_classes_for_symbol,
    nearest_bipa_segment,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
    token_distance,
    validate_bipa_token,
)

if TYPE_CHECKING:
    from conlang_cognate_generation.phonology.inventory import (
        PhonemeInventory,
        compute_functional_load,
        sample_proto_inventory,
    )
    from conlang_cognate_generation.phonology.prosody import (
        DEFAULT_STAGE1_CHAO,
        DEFAULT_STAGE1_TARGETS,
        DEFAULT_STAGE2_CHAO,
        DEFAULT_STAGE2_TARGETS,
        TonogenesisResult,
        adjust_boundaries_for_kept_indices,
        apply_coda_tonogenesis,
        apply_coda_tonogenesis_to_form,
        apply_onset_registrogenesis,
        apply_onset_registrogenesis_to_form,
        apply_tone_contour_drift,
        build_stage1_tone_map,
        build_stage2_tone_map,
        chao_to_targets,
        initialize_system_wide_tones,
        resolve_floating_tones_on_deletion,
    )
    from conlang_cognate_generation.phonology.rules import (
        ExecutableSoundRule,
        RuleOperation,
        SyllablePosition,
        apply_rule_to_form,
        compile_phoneme_classes_file,
        compile_rule_dsl_projection,
        sample_family_rule_propensities,
        sample_next_sound_rule,
        to_chronological_rule_truth,
    )
    from conlang_cognate_generation.phonology.syllable import (
        DEFAULT_MEDIAL_GLIDES,
        DEFAULT_MEDIAL_LIQUIDS,
        StressSystem,
        SyllabificationGrammar,
        SyllableRole,
        slot_syllable_map,
        sonority_rank,
        syllabify_word,
    )

# Lazy submodule re-exports (PEP 562) avoid circular imports while `schemas` loads `phonology.features`.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # syllable.py
    "DEFAULT_MEDIAL_GLIDES": ("conlang_cognate_generation.phonology.syllable", "DEFAULT_MEDIAL_GLIDES"),
    "DEFAULT_MEDIAL_LIQUIDS": ("conlang_cognate_generation.phonology.syllable", "DEFAULT_MEDIAL_LIQUIDS"),
    "StressSystem": ("conlang_cognate_generation.phonology.syllable", "StressSystem"),
    "SyllabificationGrammar": ("conlang_cognate_generation.phonology.syllable", "SyllabificationGrammar"),
    "SyllableRole": ("conlang_cognate_generation.phonology.syllable", "SyllableRole"),
    "slot_syllable_map": ("conlang_cognate_generation.phonology.syllable", "slot_syllable_map"),
    "sonority_rank": ("conlang_cognate_generation.phonology.syllable", "sonority_rank"),
    "syllabify_word": ("conlang_cognate_generation.phonology.syllable", "syllabify_word"),
    # inventory.py
    "PhonemeInventory": ("conlang_cognate_generation.phonology.inventory", "PhonemeInventory"),
    "compute_functional_load": ("conlang_cognate_generation.phonology.inventory", "compute_functional_load"),
    "sample_proto_inventory": ("conlang_cognate_generation.phonology.inventory", "sample_proto_inventory"),
    # prosody.py
    "DEFAULT_STAGE1_CHAO": ("conlang_cognate_generation.phonology.prosody", "DEFAULT_STAGE1_CHAO"),
    "DEFAULT_STAGE1_TARGETS": ("conlang_cognate_generation.phonology.prosody", "DEFAULT_STAGE1_TARGETS"),
    "DEFAULT_STAGE2_CHAO": ("conlang_cognate_generation.phonology.prosody", "DEFAULT_STAGE2_CHAO"),
    "DEFAULT_STAGE2_TARGETS": ("conlang_cognate_generation.phonology.prosody", "DEFAULT_STAGE2_TARGETS"),
    "TonogenesisResult": ("conlang_cognate_generation.phonology.prosody", "TonogenesisResult"),
    "adjust_boundaries_for_kept_indices": (
        "conlang_cognate_generation.phonology.prosody",
        "adjust_boundaries_for_kept_indices",
    ),
    "apply_coda_tonogenesis": ("conlang_cognate_generation.phonology.prosody", "apply_coda_tonogenesis"),
    "apply_coda_tonogenesis_to_form": (
        "conlang_cognate_generation.phonology.prosody",
        "apply_coda_tonogenesis_to_form",
    ),
    "apply_onset_registrogenesis": (
        "conlang_cognate_generation.phonology.prosody",
        "apply_onset_registrogenesis",
    ),
    "apply_onset_registrogenesis_to_form": (
        "conlang_cognate_generation.phonology.prosody",
        "apply_onset_registrogenesis_to_form",
    ),
    "apply_tone_contour_drift": ("conlang_cognate_generation.phonology.prosody", "apply_tone_contour_drift"),
    "build_stage1_tone_map": ("conlang_cognate_generation.phonology.prosody", "build_stage1_tone_map"),
    "build_stage2_tone_map": ("conlang_cognate_generation.phonology.prosody", "build_stage2_tone_map"),
    "chao_to_targets": ("conlang_cognate_generation.phonology.prosody", "chao_to_targets"),
    "initialize_system_wide_tones": (
        "conlang_cognate_generation.phonology.prosody",
        "initialize_system_wide_tones",
    ),
    "resolve_floating_tones_on_deletion": (
        "conlang_cognate_generation.phonology.prosody",
        "resolve_floating_tones_on_deletion",
    ),
    # rules.py
    "ExecutableSoundRule": ("conlang_cognate_generation.phonology.rules", "ExecutableSoundRule"),
    "RuleOperation": ("conlang_cognate_generation.phonology.rules", "RuleOperation"),
    "SyllablePosition": ("conlang_cognate_generation.phonology.rules", "SyllablePosition"),
    "apply_rule_to_form": ("conlang_cognate_generation.phonology.rules", "apply_rule_to_form"),
    "compile_phoneme_classes_file": (
        "conlang_cognate_generation.phonology.rules",
        "compile_phoneme_classes_file",
    ),
    "compile_rule_dsl_projection": (
        "conlang_cognate_generation.phonology.rules",
        "compile_rule_dsl_projection",
    ),
    "sample_family_rule_propensities": (
        "conlang_cognate_generation.phonology.rules",
        "sample_family_rule_propensities",
    ),
    "sample_next_sound_rule": ("conlang_cognate_generation.phonology.rules", "sample_next_sound_rule"),
    "to_chronological_rule_truth": (
        "conlang_cognate_generation.phonology.rules",
        "to_chronological_rule_truth",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ALL_BIPA_SEGMENTS",
    "ALL_CHAO_TONES",
    "BASE_PHONEMES",
    "BIPA_INVENTORY",
    "CHAO_DIGITS",
    "CHAO_DIGIT_SET",
    "DEFAULT_MEDIAL_GLIDES",
    "DEFAULT_MEDIAL_LIQUIDS",
    "DEFAULT_STAGE1_CHAO",
    "DEFAULT_STAGE1_TARGETS",
    "DEFAULT_STAGE2_CHAO",
    "DEFAULT_STAGE2_TARGETS",
    "FEATURE_INDEX",
    "FEATURE_NAMES",
    "FEATURE_WEIGHTS",
    "MORPHOLOGICAL_BOUNDARY_TOKENS",
    "STANDARD_NATURAL_CLASSES",
    "ExecutableSoundRule",
    "FeatureTuple",
    "FeatureValue",
    "FeatureVector",
    "PhonemeInventory",
    "RuleOperation",
    "StressSystem",
    "SyllabificationGrammar",
    "SyllablePosition",
    "SyllableRole",
    "ToneLevel",
    "TonogenesisResult",
    "adjust_boundaries_for_kept_indices",
    "apply_coda_tonogenesis",
    "apply_coda_tonogenesis_to_form",
    "apply_feature_delta",
    "apply_onset_registrogenesis",
    "apply_onset_registrogenesis_to_form",
    "apply_rule_to_form",
    "apply_tone_contour_drift",
    "build_stage1_tone_map",
    "build_stage2_tone_map",
    "canonicalize_bipa_token",
    "chao_to_targets",
    "chao_tone_distance",
    "compile_phoneme_classes_file",
    "compile_rule_dsl_projection",
    "compute_functional_load",
    "default_chao_realization_table",
    "feature_distance",
    "feature_vector_distance",
    "format_chao_tone",
    "get_feature_vector",
    "initialize_system_wide_tones",
    "is_boundary_token",
    "is_chao_tone_token",
    "is_known_bipa_segment",
    "is_valid_bipa_token",
    "lookup_by_features",
    "matches_feature_bundle",
    "members_of_feature_bundle",
    "members_of_natural_class",
    "natural_classes_for_symbol",
    "nearest_bipa_segment",
    "normalize_tone_targets",
    "parse_chao_tone",
    "realize_tone_autosegment",
    "resolve_floating_tones_on_deletion",
    "sample_family_rule_propensities",
    "sample_next_sound_rule",
    "sample_proto_inventory",
    "slot_syllable_map",
    "sonority_rank",
    "syllabify_word",
    "to_chronological_rule_truth",
    "token_distance",
    "validate_bipa_token",
]
