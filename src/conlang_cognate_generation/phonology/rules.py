"""Executable 8-family feature/BIPA sound-change engine, Diachronica cascade sampler, and `$CLASS_ID` compiler.

Supports:
- Pure deterministic rule application (``apply_rule_to_form``) usable both during
  forward simulation AND by the Identifiability Oracle's Open-Inventory Counterfactual
  Replay on arbitrary BIPA symbols in ``Sigma_cand``.
- All 8 ``RuleFamily`` categories and all structural sound-change mechanisms:
  1-to-1 substitution (``SUB``), deletion (``DEL`` + Goldsmith ``REDOCK``),
  epenthesis (``INS``), 2-to-1 coalescence (``COAL``), 1-to-2 breaking/diphthongization
  (``SPLIT``), metathesis (``META``), compensatory lengthening (``COMP_LEN`` + ``DEL``),
  progressive/regressive vowel harmony (``SUB``), and coda/onset tonogenesis &
  registrogenesis (``TRANSPHON``).
- Empirical Dirichlet family propensities, *Index Diachronica* exposure-normalized
  transition sampling, Martinet push-chains (``Y -> Z`` ordered before ``X -> Y``),
  Wedel functional-load merger damping, and hard PHOIBLE inventory homeostasis.
- Family-wide unscoped ``PhonemeClassFile`` (``phoneme-classes-v1``) compilation with
  valid ``$CLASS_ID`` / ``{a, b}`` DSL projections (zero ``!`` negation, zero ``__``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
import math
import re
from typing import Final, Literal

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    BIPA_INVENTORY,
    EXOTIC_SYNTHESIS_BANNED_TARGETS,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    FeatureValue,
    FeatureVector,
    ToneLevel,
    apply_feature_delta,
    canonicalize_bipa_token,
    chao_tone_distance,
    feature_vector_distance,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_disallowed_exotic_synthesis,
    is_known_bipa_segment,
    matches_feature_bundle,
    members_of_feature_bundle,
    nearest_bipa_segment,
    normalize_tone_targets,
    realize_tone_autosegment,
)
from conlang_cognate_generation.phonology.inventory import (
    PhonemeInventory,
    compute_functional_load,
    compute_functional_load_from_words,
)
from conlang_cognate_generation.phonology.phonotactics import (
    LARYNGEAL_SYMBOLS,
    DonorEnvelope,
    LexiconClusterTension,
    measure_lexicon_cluster_tension,
)
from conlang_cognate_generation.phonology.prosody import (
    _overt_affix_morph_ids,
    adjust_boundaries_for_kept_indices,
    apply_coda_tonogenesis_to_form,
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis_to_form,
    build_registrogenesis_onset_mapping,
    build_registrogenesis_tone_split_maps,
    build_stage1_tone_map,
    build_stage2_tone_map,
    chao_to_targets,
    is_checked_syllable,
    is_equipollent_syllable_tone_system,
    is_overt_nonlexicalized_affix_morph,
    is_reduced_minor_presyllable,
    reconcile_checked_tones_on_form,
    resolve_floating_tones_on_deletion,
    resolve_redocked_tone_category,
    snap_tone_to_active_inventory,
)
from conlang_cognate_generation.phonology.syllable import (
    StressSystem,
    SyllabificationGrammar,
    _domain_spans,
    _is_licit_coda_cluster,
    _is_licit_onset_cluster,
    absorb_fused_vowelless_toned_coda_remnants,
    find_phonotactic_violations,
    slot_syllable_map,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, NaturalClassTransitionEntry
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    PresetName,
    RuleFamily,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    ChronologicalRuleTruth,
    PhonemeClassDefinition,
    PhonemeClassFile,
    PhonemeEntrySpec,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)

SyllablePosition = Literal[
    "any",
    "onset",
    "nucleus",
    "coda",
    "word_initial",
    "word_final",
    "intervocalic",
    "stressed",
    "unstressed",
]

_ORDERED_RULE_FAMILIES: Final[tuple[RuleFamily, ...]] = tuple(RuleFamily)
_CLASS_ID_REF_RE: Final[re.Pattern[str]] = re.compile(r"\$([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)")

# Pre-indexed feature bundle -> canonical standard natural class name for clean DSL projections.
_BUNDLE_TO_CLASS_ID: Final[dict[tuple[tuple[str, FeatureValue], ...], str]] = {
    tuple(sorted(bundle.items())): cls_id
    for cls_id, bundle in STANDARD_NATURAL_CLASSES.items()
}

# Precomputed vowel/consonant BIPA pools for constrained nearest-neighbor fallback.
_ALL_CONSONANTS: Final[tuple[str, ...]] = tuple(
    sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "-"
)
_ALL_VOWELS: Final[tuple[str, ...]] = tuple(
    sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "+"
)

# Morph head priority for 2-to-1 coalescence across affix boundaries.
_MORPH_HEAD_PRIORITY: Final[dict[MorphRole, int]] = {
    MorphRole.ROOT: 3,
    MorphRole.COMPOUND_STEM: 2,
    MorphRole.INFIX: 1,
    MorphRole.PREFIX: 0,
    MorphRole.SUFFIX: 0,
    MorphRole.REDUPLICANT: 0,
}

_AFFIX_MORPH_ROLES: Final[frozenset[MorphRole]] = frozenset(
    {MorphRole.PREFIX, MorphRole.SUFFIX, MorphRole.INFIX}
)

_VOWEL_DELTA_FEATURES: Final[frozenset[str]] = frozenset(
    {"high", "low", "back", "round", "tense", "long", "nasal"}
)

# Canonical palatalization predicates: non-low front vowels & velar-only dorsal stops/obstruents.
_NONLOW_FRONT_VOWEL_PRED: Final[dict[str, FeatureValue]] = {
    "syllabic": "+",
    "back": "-",
    "low": "-",
}
_VELAR_TARGET_PRED: Final[dict[str, FeatureValue]] = {
    "syllabic": "-",
    "dorsal": "+",
    "back": "+",
    "high": "+",
}

# Directional phonetic-plausibility denylist (asymmetric: k > h is allowed, h > k is banned).
_FORBIDDEN_DIRECTED_TRANSITIONS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("h", "k"),
        ("h", "ŋ"),
        ("h", "c"),
        ("h", "g"),
        ("h", "w"),
        ("h", "q"),
        ("h", "ɕ"),
        ("ɦ", "k"),
        ("ɦ", "ŋ"),
        ("ɦ", "c"),
        ("ɦ", "g"),
        ("ɦ", "w"),
        ("ɦ", "q"),
        ("ɦ", "ɕ"),
        ("d", "c"),
        ("dʰ", "x"),
        ("d̤", "x"),
        ("ŋ", "w"),
        ("kː", "h"),
    }
)

_PLAIN_VOICELESS_ORAL_STOPS: Final[frozenset[str]] = frozenset(
    {"p", "t", "t̪", "ʈ", "c", "k", "q"}
)
_CORONAL_ORAL_STOPS: Final[frozenset[str]] = frozenset({"t", "t̪", "ʈ", "d", "d̪", "ɖ"})
_VOICELESS_CORONAL_ORAL_STOPS: Final[frozenset[str]] = frozenset({"t", "t̪", "ʈ"})
_DORSAL_ORAL_STOPS: Final[frozenset[str]] = frozenset({"k", "q", "c", "g", "ɢ", "ɟ"})
_VOICELESS_DORSAL_ORAL_STOPS: Final[frozenset[str]] = frozenset({"k", "q", "c"})
_LABIAL_STOP_OR_F: Final[frozenset[str]] = frozenset({"p", "b", "f"})
_SHORT_LOW_VOWELS: Final[frozenset[str]] = frozenset({"a", "æ", "ɑ", "ɐ"})
_VOICED_SIBILANTS: Final[frozenset[str]] = frozenset({"z", "ʒ", "ʐ", "ʑ"})
_VOICELESS_SIBILANTS: Final[frozenset[str]] = frozenset({"s", "ʃ", "ʂ", "ɕ"})
_NON_PERIPHERAL_LONG_VOWELS: Final[frozenset[str]] = frozenset(
    {"yː", "øː", "eː", "oː", "ɛː", "ɔː", "œː", "ɨː", "ʉː", "ɯː", "ɤː", "ɘː", "ɵː", "əː", "æː"}
)
SINOSPHERE_ALLOWED_CODAS: Final[frozenset[str]] = frozenset(
    {"m", "n", "ŋ", "p", "t", "k", "ʔ", "j", "w"}
)
_INTERVOCALIC_CONSONANT_DELETE_WHITELIST: Final[frozenset[str]] = frozenset(
    {"h", "ɦ", "ʔ", "j", "w", "ð", "ɣ", "β", "ɸ", "ɾ", "l"}
)
_VOICED_NONSIBILANT_SPIRANTS: Final[frozenset[str]] = frozenset({"β", "ð", "ɣ"})
_WORD_INITIAL_CONSONANT_DELETE_WHITELIST: Final[frozenset[str]] = frozenset(
    {"h", "ɦ", "ʔ", "j", "w", "ɸ"}
)
_CORE_CORONAL_NASALS: Final[frozenset[str]] = frozenset({"n", "n̪", "ɳ"})
_PALATAL_VELAR_NASALS: Final[frozenset[str]] = frozenset({"ɲ", "ŋ"})
_VOICELESS_LIQUIDS: Final[frozenset[str]] = frozenset({"l̥", "r̥"})
_VOICED_LIQUIDS: Final[frozenset[str]] = frozenset({"l", "r", "ɾ"})
_HIGH_FRONT_UNROUNDED_VOWELS: Final[frozenset[str]] = frozenset({"i", "iː", "ɪ"})
_FRONT_ROUNDED_VOWELS: Final[frozenset[str]] = frozenset({"y", "yː", "ø", "øː", "œ", "œː"})
_BACK_ROUNDED_VOWELS: Final[frozenset[str]] = frozenset({"u", "uː", "ʊ", "o", "oː"})
_LABIAL_OBSTRUENTS_EXT: Final[frozenset[str]] = frozenset(
    {"p", "pʰ", "b", "bʰ", "b̤", "f", "v", "β", "ɸ"}
)
_ALL_LABIAL_CONSONANTS_WITH_M: Final[frozenset[str]] = (
    _LABIAL_OBSTRUENTS_EXT | frozenset({"m", "ɱ", "ᵐp", "ᵐb", "pʼ", "ɓ"})
)
_EXOTIC_MODIFIED_LARYNGEALS: Final[frozenset[str]] = frozenset(
    {"ʔʷ", "ʔː", "ʔʲ", "ʔʰ", "ʔˠ", "ʔˤ", "hʷ", "hː", "hʲ", "ɦː", "ɦʷ", "ɦʲ"}
)
_FER_SUPPORTED_FEATURES: Final[frozenset[str]] = frozenset(FEATURE_NAMES) - frozenset(
    {"vibrant", "breathy", "creaky", "airstream"}
)
_CORE_LABIAL_CONSONANTS: Final[frozenset[str]] = frozenset({"p", "b", "f", "v", "m"})
_LABIAL_OBSTRUENTS: Final[frozenset[str]] = frozenset({"p", "pʰ", "b", "f", "v", "β", "ɸ"})
_PLAIN_SINGLETON_NASALS: Final[frozenset[str]] = frozenset(
    {"m", "ɱ", "n", "n̪", "ɳ", "ɲ", "ŋ", "ɴ"}
)
_CORONAL_STOPS_FOR_LIQUID_LIFT: Final[frozenset[str]] = frozenset(
    {"t", "d", "t̪", "d̪", "ʈ", "ɖ"}
)
_WHITELISTED_CROSS_PLACE_STOPS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("kʷ", "p"),
        ("gʷ", "b"),
        ("kʷʰ", "pʰ"),
        ("kʷʼ", "pʼ"),
        ("q", "k"),
        ("ɢ", "g"),
        ("qʰ", "kʰ"),
        ("qʼ", "kʼ"),
        ("q", "ʔ"),
        ("c", "tʃ"),
        ("ɟ", "dʒ"),
        ("c", "k"),
        ("ɟ", "g"),
        ("ʈ", "t"),
        ("ɖ", "d"),
        ("t̪", "t"),
        ("d̪", "d"),
        ("ʈʰ", "tʰ"),
        ("t̪ʰ", "tʰ"),
    }
)
_ALL_VOWELS_NONLOW: Final[tuple[str, ...]] = tuple(
    v for v in _ALL_VOWELS if BIPA_INVENTORY[v]["low"] != "+"
)
_ALL_VOWELS_NO_BACK_LOW: Final[tuple[str, ...]] = tuple(
    v for v in _ALL_VOWELS if not (BIPA_INVENTORY[v]["low"] == "+" and BIPA_INVENTORY[v]["back"] == "+")
)


class RuleOperation(StrEnum):
    """Exact mechanical operation executed by an ``ExecutableSoundRule``."""

    SUBSTITUTE = "substitute"
    DELETE = "delete"
    EPENTHESIS = "epenthesis"
    COALESCE = "coalesce"
    SPLIT = "split"
    METATHESIS = "metathesis"
    COMPENSATORY_LENGTHENING = "compensatory_lengthening"
    VOWEL_HARMONY = "vowel_harmony"
    TONOGENESIS_CODA = "tonogenesis_coda"
    REGISTROGENESIS_ONSET = "registrogenesis_onset"


@dataclass(frozen=True, slots=True)
class ExecutableSoundRule:
    """Pure, deterministic sound-change rule supporting simulation and counterfactual replay."""

    rule_id: str
    rule_family: RuleFamily
    operation: RuleOperation
    target_predicate: dict[str, FeatureValue]
    feature_delta: dict[str, FeatureValue] = field(default_factory=dict)
    left_context_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    right_context_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    left_context_predicates: tuple[dict[str, str], ...] = ()
    right_context_predicates: tuple[dict[str, str], ...] = ()
    syllable_position: SyllablePosition = "any"
    target_symbols: tuple[str, ...] = ()
    explicit_mapping: dict[str, str] = field(default_factory=dict)
    second_target_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    second_target_symbols: tuple[str, ...] = ()
    insert_symbol: str | None = None
    insert_side: Literal["before", "after"] = "after"
    split_outputs: tuple[str, str] | None = None
    harmony_feature: Literal["back", "round", "tense"] | None = None
    harmony_direction: Literal["progressive", "regressive"] = "progressive"
    aspirate_devoiced: bool = False
    allow_nearest_fallback: bool = True
    respect_compound_boundary: bool = True
    enforce_hard_pronounceability: bool = True
    min_domain_slots_after: int = 1
    min_domain_syllables_before: int = 1
    max_domain_slots_before: int | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.strip():
            raise ValueError("rule_id must be non-empty")
        if self.min_domain_slots_after < 1:
            raise ValueError("min_domain_slots_after must be >= 1")
        if self.min_domain_syllables_before < 1:
            raise ValueError("min_domain_syllables_before must be >= 1")
        if self.max_domain_slots_before is not None and self.max_domain_slots_before < 1:
            raise ValueError("max_domain_slots_before must be >= 1")
        for pred_name, pred in (
            ("target_predicate", self.target_predicate),
            ("feature_delta", self.feature_delta),
            ("left_context_predicate", self.left_context_predicate),
            ("right_context_predicate", self.right_context_predicate),
            ("second_target_predicate", self.second_target_predicate),
        ):
            for feat, val in pred.items():
                if feat not in FEATURE_NAMES:
                    raise ValueError(f"Unknown feature {feat!r} in {pred_name}")
                if val not in ("+", "-", "0"):
                    raise ValueError(f"Invalid ternary feature value {val!r} for {feat!r}")
        for seq_name, seq_preds in (
            ("left_context_predicates", self.left_context_predicates),
            ("right_context_predicates", self.right_context_predicates),
        ):
            for slot_pred in seq_preds:
                for feat, val in slot_pred.items():
                    if feat == "_stressed":
                        if val not in ("+", "-"):
                            raise ValueError(f"Invalid _stressed value {val!r} in {seq_name}")
                    elif feat == "_boundary":
                        if val != "#":
                            raise ValueError(f"Invalid _boundary value {val!r} in {seq_name}")
                    elif feat not in FEATURE_NAMES:
                        raise ValueError(f"Unknown feature {feat!r} in {seq_name}")
                    elif val not in ("+", "-", "0"):
                        raise ValueError(f"Invalid ternary feature value {val!r} for {feat!r} in {seq_name}")
        if self.target_symbols:
            object.__setattr__(
                self,
                "target_symbols",
                tuple(_fast_canon(s) for s in self.target_symbols),
            )
        if self.second_target_symbols:
            object.__setattr__(
                self,
                "second_target_symbols",
                tuple(_fast_canon(s) for s in self.second_target_symbols),
            )
        if self.explicit_mapping:
            object.__setattr__(
                self,
                "explicit_mapping",
                {
                    _fast_canon(k): _fast_canon(v)
                    for k, v in self.explicit_mapping.items()
                },
            )
        if self.insert_symbol is not None:
            object.__setattr__(self, "insert_symbol", _fast_canon(self.insert_symbol))
        if self.split_outputs is not None:
            object.__setattr__(
                self,
                "split_outputs",
                (
                    _fast_canon(self.split_outputs[0]),
                    _fast_canon(self.split_outputs[1]),
                ),
            )


# ---------------------------------------------------------------------------
# Internal Helpers: Prosodic Domains, Context Checking & Feature Resolution
# ---------------------------------------------------------------------------


def _compound_cuts(form: WordForm, respect_compound_boundary: bool) -> set[int]:
    """Return slot indices immediately followed by an opaque ``+`` compound boundary."""
    if not respect_compound_boundary or not form.boundaries:
        return set()
    return {b.after_slot_index for b in form.boundaries if b.symbol == "+"}


def _domain_bounds_for_index(idx: int, n_slots: int, cuts: set[int]) -> tuple[int, int]:
    """Return inclusive-start, exclusive-end ``(start, end)`` of prosodic word containing ``idx``."""
    if not cuts:
        return 0, n_slots
    sorted_cuts = sorted(cuts)
    start = 0
    for c in sorted_cuts:
        if c < idx:
            start = c + 1
        else:
            break
    end = n_slots
    for c in sorted_cuts:
        if c >= idx:
            end = c + 1
            break
    return start, end


def _fast_fv(symbol: str) -> FeatureVector:
    fv = BIPA_INVENTORY.get(symbol)
    return fv if fv is not None else get_feature_vector(symbol)


def _fast_canon(symbol: str) -> str:
    return symbol if symbol in BIPA_INVENTORY else canonicalize_bipa_token(symbol)


def _fast_matches(symbol: str, bundle: Mapping[str, FeatureValue]) -> bool:
    return _fast_fv(symbol).matches(bundle)


def _matches_target(
    symbol: str,
    predicate: Mapping[str, FeatureValue],
    explicit_symbols: tuple[str, ...],
) -> bool:
    canon = _fast_canon(symbol)
    if explicit_symbols and canon not in explicit_symbols:
        return False
    if predicate and not _fast_fv(canon).matches(predicate):
        return False
    return True


def _prosodic_domain_ids(form: WordForm) -> tuple[int, ...]:
    """Return 0-based `+`-delimited prosodic-word domain index for each slot in ``form``."""
    if not form.boundaries:
        return (0,) * len(form.slots)
    compound_cuts = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
    if not compound_cuts:
        return (0,) * len(form.slots)
    dom_ids: list[int] = []
    cur = 0
    for idx in range(len(form.slots)):
        dom_ids.append(cur)
        if idx in compound_cuts:
            cur += 1
    return tuple(dom_ids)


def _rule_needs_syllable_map(rule: ExecutableSoundRule) -> bool:
    if rule.operation is RuleOperation.DELETE:
        return True
    if rule.syllable_position in _SYL_POS_NEEDS_MAP:
        return True
    for pred in rule.left_context_predicates:
        if "_stressed" in pred:
            return True
    for pred in rule.right_context_predicates:
        if "_stressed" in pred:
            return True
    return False


def _matches_multislot_item(
    slot: SegSlot,
    pred: Mapping[str, str],
    syl_map: Mapping[str, tuple[object, str]],
) -> bool:
    for feat, val in pred.items():
        if feat == "_boundary":
            return False
        if feat == "_stressed":
            syl_entry = syl_map.get(slot.slot_id)
            if syl_entry is None:
                return False
            is_st = bool(getattr(syl_entry[0], "stressed", False))
            if is_st != (val == "+"):
                return False
        else:
            if _fast_fv(slot.symbol)[feat] != val:
                return False
    return True


def _domain_hard_stats(
    symbols: Sequence[str],
    morph_ids: Sequence[str] | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(n_vowels, onset_run, coda_run, max_medial_run, n_dbl_lar, n_gem_c)``.

    Iter-7 SP2: Adjacent identical consonants (``C_i - C_i``) or laryngeals (``h - h``)
    across a morpheme boundary (``morph_ids[i] != morph_ids[i + 1]``) are normal
    heteromorphemic syllable contacts, NOT illegal tautomorphemic geminates or double
    laryngeals.
    """
    n = len(symbols)
    if n == 0:
        return 0, 0, 0, 0, 0, 0
    is_v = [_fast_fv(s)["syllabic"] == "+" for s in symbols]
    n_vowels = sum(1 for v in is_v if v)
    n_dbl_lar = 0
    n_gem_c = 0
    for i in range(n - 1):
        a, b = symbols[i], symbols[i + 1]
        same_morph = morph_ids is None or morph_ids[i] == morph_ids[i + 1]
        if same_morph:
            if a in LARYNGEAL_SYMBOLS and b in LARYNGEAL_SYMBOLS:
                n_dbl_lar += 1
            if a == b and not is_v[i]:
                n_gem_c += 1
    if n_vowels == 0:
        return 0, n, n, n, n_dbl_lar, n_gem_c
    first_v = is_v.index(True)
    last_v = n - 1 - is_v[::-1].index(True)
    onset_run = first_v
    coda_run = (n - 1) - last_v
    max_med = 0
    run = 0
    for i in range(first_v + 1, last_v):
        if not is_v[i]:
            run += 1
            if run > max_med:
                max_med = run
        else:
            run = 0
    return n_vowels, onset_run, coda_run, max_med, n_dbl_lar, n_gem_c


def _domain_vvv_and_zero_c_stats(symbols: Sequence[str]) -> tuple[int, int, int]:
    """Return ``(n_vowels, n_consonants, n_vvv_windows)`` for a single prosodic domain."""
    n = len(symbols)
    if n == 0:
        return 0, 0, 0
    is_v = [_fast_fv(s)["syllabic"] == "+" for s in symbols]
    n_v = sum(1 for v in is_v if v)
    n_c = n - n_v
    n_vvv = 0
    for i in range(n - 2):
        if is_v[i] and is_v[i + 1] and is_v[i + 2]:
            n_vvv += 1
    return n_v, n_c, n_vvv


def _creates_new_vvv_or_zero_c_polysyllable(
    prev_dom_symbols: Sequence[str],
    cand_dom_symbols: Sequence[str],
) -> tuple[bool, bool]:
    """Return ``(creates_new_vvv, creates_zero_c_polysyllable)`` for one `+`-delimited domain."""
    _pv, pc, p_vvv = _domain_vvv_and_zero_c_stats(prev_dom_symbols)
    cv, cc, c_vvv = _domain_vvv_and_zero_c_stats(cand_dom_symbols)
    new_vvv = c_vvv > p_vvv
    new_zero_c = cv >= 2 and cc == 0 and pc >= 1
    return new_vvv, new_zero_c


def _count_monomorphemic_vvv_runs(form: WordForm) -> int:
    """Count monomorphemic ``VVV+`` runs (3+ consecutive vowels inside one morph with no boundary)."""
    slots = form.slots
    if len(slots) < 3:
        return 0
    b_after = {b.after_slot_index for b in form.boundaries}
    runs = 0
    v_run = 0
    prev_mid: str | None = None
    for i, sl in enumerate(slots):
        if _fast_fv(sl.symbol)["syllabic"] == "+":
            if v_run > 0 and sl.morph_id == prev_mid and (i - 1) not in b_after:
                v_run += 1
            else:
                v_run = 1
                prev_mid = sl.morph_id
            if v_run == 3:
                runs += 1
        else:
            v_run = 0
            prev_mid = None
    return runs


def _creates_monomorphemic_vvv(form_in: WordForm, form_out: WordForm) -> bool:
    """Return True iff ``form_out`` introduces a new monomorphemic ``VVV+`` run absent in ``form_in``."""
    return _count_monomorphemic_vvv_runs(form_out) > _count_monomorphemic_vvv_runs(form_in)


def _violates_hard_pronounceability(
    prev_dom_symbols: Sequence[str],
    cand_dom_symbols: Sequence[str],
    grammar: SyllabificationGrammar,
    *,
    prev_morph_ids: Sequence[str] | None = None,
    cand_morph_ids: Sequence[str] | None = None,
) -> bool:
    """Categorical Layer-3 hard-pronounceability validator (evaluated at proposal/acceptance time).

    Flags a transition ONLY if it produces:
    1. 0 vowels in the prosodic domain,
    2. a consonant run strictly worsening past ``max + 1`` (onset, coda, or medial),
    3. newly created tautomorphemic adjacent double laryngeals (``hʔ, ʔh, hh, ʔʔ``), or
    4. newly created tautomorphemic adjacent identical consonant geminate (antigemination).

    Heteromorphemic ``C_i - C_i`` or ``h - h`` across a morpheme boundary is NOT flagged.
    """
    pv, p_ons, p_cod, p_med, p_lar, p_gem = _domain_hard_stats(prev_dom_symbols, prev_morph_ids)
    cv, c_ons, c_cod, c_med, c_lar, c_gem = _domain_hard_stats(cand_dom_symbols, cand_morph_ids)
    if pv >= 1 and cv == 0:
        return True
    if c_lar > p_lar:
        return True
    if c_gem > p_gem:
        return True
    if c_ons > grammar.max_onset + 1 and c_ons > p_ons:
        return True
    if c_cod > grammar.max_coda + 1 and c_cod > p_cod:
        return True
    if c_ons >= 3 and c_ons > grammar.max_onset and c_ons > p_ons:
        if not any(sym in ("s", "z", "ʃ", "ʒ") for sym in cand_dom_symbols[:c_ons]):
            return True
    if c_cod >= 3 and c_cod > grammar.max_coda and c_cod > p_cod:
        if not any(
            sym in ("s", "z", "ʃ", "ʒ")
            for sym in cand_dom_symbols[len(cand_dom_symbols) - c_cod :]
        ):
            return True
    max_med_cap = grammar.max_onset + grammar.max_coda + 1
    if c_med > max_med_cap and c_med > p_med:
        return True
    return False


def _form_transition_violates_hard_pronounceability(
    form_in: WordForm,
    form_out: WordForm,
    grammar: SyllabificationGrammar,
    *,
    operation: RuleOperation,
) -> bool:
    """Proposal-time hard-pronounceability check over each `+`-delimited prosodic domain.

    Evaluated at candidate-proposal and areal/linkage acceptance time rather than via
    silent per-form skips during ``apply_rule_to_form``, guaranteeing 100% Neogrammarian
    execution parity with ``ForwardRuleEngine`` while preserving heteromorphemic contacts
    (e.g. ``t iː m e h - h a d``).
    """
    if operation not in (
        RuleOperation.SUBSTITUTE,
        RuleOperation.DELETE,
        RuleOperation.EPENTHESIS,
        RuleOperation.METATHESIS,
    ):
        return False
    in_dom_ids = _prosodic_domain_ids(form_in)
    out_dom_ids = _prosodic_domain_ids(form_out)
    in_by_dom: dict[int, tuple[list[str], list[str]]] = {}
    for idx, sl in enumerate(form_in.slots):
        syms, mids = in_by_dom.setdefault(in_dom_ids[idx], ([], []))
        syms.append(_fast_canon(sl.symbol))
        mids.append(sl.morph_id)
    out_by_dom: dict[int, tuple[list[str], list[str]]] = {}
    for idx, sl in enumerate(form_out.slots):
        syms, mids = out_by_dom.setdefault(out_dom_ids[idx], ([], []))
        syms.append(_fast_canon(sl.symbol))
        mids.append(sl.morph_id)

    for d_key, (prev_syms, prev_mids) in in_by_dom.items():
        cand_syms, cand_mids = out_by_dom.get(d_key, ([], []))
        if operation is RuleOperation.SUBSTITUTE:
            pv, _, _, _, p_lar, _ = _domain_hard_stats(prev_syms, prev_mids)
            cv, _, _, _, c_lar, _ = _domain_hard_stats(cand_syms, cand_mids)
            if c_lar > p_lar:
                return True
            # Devocalization (V > C): check full hard-pronounceability on the reduced-vowel domain.
            if cv < pv and _violates_hard_pronounceability(
                prev_syms,
                cand_syms,
                grammar,
                prev_morph_ids=prev_mids,
                cand_morph_ids=cand_mids,
            ):
                return True
        else:
            if _violates_hard_pronounceability(
                prev_syms,
                cand_syms,
                grammar,
                prev_morph_ids=prev_mids,
                cand_morph_ids=cand_mids,
            ):
                return True
    return False


def _rule_may_produce_new_laryngeal(rule: ExecutableSoundRule) -> bool:
    """Return True iff a SUBSTITUTE rule may map a non-laryngeal segment to ``LARYNGEAL_SYMBOLS``."""
    if rule.operation is not RuleOperation.SUBSTITUTE:
        return False
    if not rule.explicit_mapping:
        return True
    return any(
        _fast_canon(src) not in LARYNGEAL_SYMBOLS
        and _fast_canon(dst) in LARYNGEAL_SYMBOLS
        for src, dst in rule.explicit_mapping.items()
    )


def _form_transition_violates_narrow_phonotactic_guards(
    form_in: WordForm,
    form_out: WordForm,
    rule: ExecutableSoundRule,
    grammar: SyllabificationGrammar,
    *,
    stress_system: StressSystem = "penultimate",
) -> str | None:
    """Narrow O(syllables) structural guards for ``METATHESIS`` and debuccalizing ``SUBSTITUTE`` (Iter-13 3.2).

    - ``RuleOperation.METATHESIS``: rejects newly created/modified tautosyllabic multi-consonant
      onsets violating ``_is_licit_onset_cluster`` (rising SSP; word-initial ``s+stop`` exempt)
      and tautosyllabic multi-consonant codas violating ``_is_licit_coda_cluster`` (falling SSP).
    - ``RuleOperation.SUBSTITUTE`` mapping a non-laryngeal consonant to ``LARYNGEAL_SYMBOLS``:
      rejects when the resulting laryngeal sits as a non-first member of a tautosyllabic
      multi-consonant onset cluster (catching ``#pr > #pʔ`` at step 1 while preserving
      coda/intervocalic/singleton-onset debuccalization and ``#hr/#hl/#hw``).
    - Deliberately leaves ``DELETE`` and ``EPENTHESIS`` untouched so syncope clusters survive.
    """
    if not rule.enforce_hard_pronounceability or not form_out.slots:
        return None

    op = rule.operation
    if op is RuleOperation.METATHESIS:
        moved_ids = {
            s_out.slot_id
            for s_in, s_out in zip(form_in.slots, form_out.slots)
            if s_in.slot_id != s_out.slot_id
        }
        if not moved_ids:
            return None
        syl_out = (
            form_out
            if form_out.syllables
            else syllabify_word(form_out, grammar=grammar, stress_system=stress_system)
        )
        slot_by_id = {s.slot_id: s for s in syl_out.slots}
        dom_start_sids = {
            syl_out.slots[start].slot_id
            for start, _ in _domain_spans(syl_out, grammar)
            if start < len(syl_out.slots)
        }
        for syl in syl_out.syllables:
            pre_ids = syl.onset_slot_ids + syl.medial_slot_ids
            if len(pre_ids) >= 2 and any(sid in moved_ids for sid in pre_ids):
                pre_slots = [slot_by_id[sid] for sid in pre_ids]
                is_dom_init = pre_ids[0] in dom_start_sids
                if not _is_licit_onset_cluster(
                    pre_slots, grammar, allow_s_appendix=is_dom_init
                ):
                    return "metathesis_illicit_onset_cluster"
            coda_ids = syl.coda_slot_ids
            if len(coda_ids) >= 2 and any(sid in moved_ids for sid in coda_ids):
                coda_slots = [slot_by_id[sid] for sid in coda_ids]
                if not _is_licit_coda_cluster(coda_slots, grammar):
                    return "metathesis_illicit_coda_cluster"
        return None

    if op is RuleOperation.SUBSTITUTE and _rule_may_produce_new_laryngeal(rule):
        new_laryngeal_ids = {
            s_out.slot_id
            for s_in, s_out in zip(form_in.slots, form_out.slots)
            if s_in.symbol != s_out.symbol
            and _fast_canon(s_in.symbol) not in LARYNGEAL_SYMBOLS
            and _fast_canon(s_out.symbol) in LARYNGEAL_SYMBOLS
        }
        if not new_laryngeal_ids:
            return None
        syl_out = syllabify_word(form_out, grammar=grammar, stress_system=stress_system)
        for syl in syl_out.syllables:
            pre_ids = syl.onset_slot_ids + syl.medial_slot_ids
            if len(pre_ids) >= 2 and any(sid in new_laryngeal_ids for sid in pre_ids[1:]):
                return "substitute_laryngeal_in_onset_cluster"
        return None

    return None


def _matches_context_and_position(
    form: WordForm,
    idx: int,
    rule: ExecutableSoundRule,
    syl_map: Mapping[str, tuple[object, str]],
    cuts: set[int],
    *,
    span_len: int = 1,
) -> bool:
    """Verify single-slot & multi-slot left/right predicates and ``syllable_position``."""
    n = len(form.slots)
    start, end = _domain_bounds_for_index(idx, n, cuts)
    if idx + span_len > end:
        return False
    slot = form.slots[idx]
    left_slot = form.slots[idx - 1] if idx > start else None
    right_idx = idx + span_len
    right_slot = form.slots[right_idx] if right_idx < end else None

    if rule.left_context_predicate:
        if left_slot is None or not _fast_matches(left_slot.symbol, rule.left_context_predicate):
            return False

    if rule.right_context_predicate:
        if right_slot is None or not _fast_matches(right_slot.symbol, rule.right_context_predicate):
            return False

    if rule.left_context_predicates:
        l_preds = rule.left_context_predicates
        n_l = len(l_preds)
        for d in range(n_l):
            pred = l_preds[n_l - 1 - d]
            pos_l = idx - 1 - d
            if pred.get("_boundary") == "#":
                if pos_l != start - 1:
                    return False
            else:
                if pos_l < start or pos_l >= end:
                    return False
                if not _matches_multislot_item(form.slots[pos_l], pred, syl_map):
                    return False

    if rule.right_context_predicates:
        r_preds = rule.right_context_predicates
        for d, pred in enumerate(r_preds):
            pos_r = right_idx + d
            if pred.get("_boundary") == "#":
                if pos_r != end:
                    return False
            else:
                if pos_r < start or pos_r >= end:
                    return False
                if not _matches_multislot_item(form.slots[pos_r], pred, syl_map):
                    return False

    pos = rule.syllable_position
    if pos == "any":
        return True
    if pos == "word_initial":
        return idx == start
    if pos == "word_final":
        return (idx + span_len) == end
    if pos == "intervocalic":
        return (
            left_slot is not None
            and right_slot is not None
            and _fast_fv(left_slot.symbol)["syllabic"] == "+"
            and _fast_fv(right_slot.symbol)["syllabic"] == "+"
        )

    syl_entry = syl_map.get(slot.slot_id)
    if syl_entry is None:
        return False
    syl_obj, role = syl_entry
    if pos in ("onset", "nucleus", "coda"):
        return role == pos
    if pos == "stressed":
        return bool(getattr(syl_obj, "stressed", False))
    if pos == "unstressed":
        return not bool(getattr(syl_obj, "stressed", False))
    return False


_CONSONANT_NASAL_LARYNGEAL_BLOCKLIST: Final[frozenset[str]] = frozenset(
    {"ʔ", "h", "ɦ", "ħ", "ʕ", "ʜ", "ʢ", "ʡ"}
)
_VOICED_TO_VOICELESS_NASAL: Final[dict[str, str]] = {
    "m": "m̥",
    "n": "n̥",
    "ɳ": "ɳ̥",
    "ɲ": "ɲ̊",
    "ŋ": "ŋ̊",
}


def _normalize_consonant_nasal_delta(
    delta: Mapping[str, FeatureValue],
) -> dict[str, FeatureValue]:
    """Normalize any consonant ``nasal:'+'`` assimilation delta to full nasal-stop features (SP-A1).

    Prevents incomplete priors (e.g. ``{nasal+, sonorant+, strident0}`` or bare ``{nasal+}``)
    from turning voiceless obstruents into voiceless nasals (``t > n̥``) or prenasalized
    affricates (``tɕ > ⁿtɕ``). Preserves explicit ``voice:'-'`` only when requested by a
    voiceless-nasal trigger (still validated by ``is_articulatory_step_plausible``).
    """
    out: dict[str, FeatureValue] = dict(delta)
    if out.get("nasal") != "+" or out.get("syllabic") == "+":
        return out
    out["nasal"] = "+"
    out["sonorant"] = "+"
    out["continuant"] = "-"
    out["delayed_release"] = "0"
    out["strident"] = "0"
    out["lateral"] = "-"
    if out.get("voice") != "-":
        out["voice"] = "+"
    return out


def _resolve_consonant_nasal_target(
    canon: str,
    delta: Mapping[str, FeatureValue],
) -> str | None:
    """Resolve a place-preserving nasal stop for oral consonant ``canon`` under ``nasal:'+'`` (SP-A1).

    Place mapping:
    - postalveolar / alveolo-palatal / palatal (``ʃ, ʒ, tʃ, dʒ, ɕ, ʑ, tɕ, dʑ, c, ɟ, ç, ʝ, j, ʎ``) -> ``ɲ``
    - plain alveolar / dental coronal (``t, d, s, z, ts, dz, θ, ð, l, r, ɾ``) -> ``n``
    - true retroflex (``ʈ, ɖ, ʂ, ʐ, ɽ, ɭ, ɻ``) -> ``ɳ``
    - labial (``p, b, ɸ, β, f, v, pf, w``) -> ``m``
    - velar / dorsal (``k, g, x, ɣ``) -> ``ŋ``
    - uvular (``q, ɢ, χ, ʁ``) -> ``ɴ`` (fallback ``ŋ`` if ``ɴ`` disallowed; never ``ɳ``)
    - laryngeals / pharyngeals (``ʔ, h, ɦ, ħ, ʕ``) -> ``None`` (invalid targets)
    """
    fv_s = _fast_fv(canon)
    if fv_s["syllabic"] != "-" or fv_s["nasal"] == "+":
        return None
    if (
        canon in _CONSONANT_NASAL_LARYNGEAL_BLOCKLIST
        or (fv_s["consonantal"] == "-" and fv_s["sonorant"] == "-")
        or fv_s["pharyngeal"] == "+"
    ):
        return None

    norm = _normalize_consonant_nasal_delta(delta)
    base: str | None = None
    if fv_s["coronal"] == "+":
        if fv_s["anterior"] == "+":
            base = "n"
        elif fv_s["distributed"] == "-":
            base = "ɳ"
        else:
            base = "ɲ"
    elif fv_s["labial"] == "+":
        base = "m"
    elif fv_s["dorsal"] == "+":
        if fv_s["high"] == "+" and fv_s["back"] == "-":
            base = "ɲ"
        elif fv_s["high"] == "-" and fv_s["back"] == "+":
            base = (
                "ɴ"
                if ("ɴ" in BIPA_INVENTORY and not is_disallowed_exotic_synthesis(canon, "ɴ"))
                else "ŋ"
            )
        else:
            base = "ŋ"
    if base is None:
        return None

    if norm.get("voice") == "-":
        vless = _VOICED_TO_VOICELESS_NASAL.get(base)
        if vless is None or vless not in BIPA_INVENTORY:
            return None
        target = vless
    else:
        target = base

    if (fv_s["long"] == "+" and norm.get("long") != "-") or norm.get("long") == "+":
        long_cand = f"{target}ː"
        if long_cand in BIPA_INVENTORY and not is_disallowed_exotic_synthesis(canon, long_cand):
            target = long_cand

    if target == canon or is_disallowed_exotic_synthesis(canon, target):
        return None
    return target


def _resolve_substitute_symbol(symbol: str, rule: ExecutableSoundRule) -> str | None:
    """Deterministically resolve the target BIPA symbol for 1-to-1 substitution.

    Strict ``explicit_mapping`` authority: whenever ``rule.explicit_mapping`` is non-empty,
    ONLY symbols present in ``rule.explicit_mapping`` are transformed (out-of-map symbols
    return ``canon`` unchanged and NEVER fall through to ``apply_feature_delta``).
    """
    canon = _fast_canon(symbol)
    if rule.explicit_mapping:
        return rule.explicit_mapping.get(canon, canon)
    if not rule.feature_delta:
        return None
    fv = _fast_fv(canon)
    eff_delta = rule.feature_delta
    if (
        fv["syllabic"] == "-"
        and eff_delta.get("nasal") == "+"
        and eff_delta.get("syllabic") != "+"
    ):
        if fv["nasal"] != "+" and all(pf not in eff_delta for pf in _MAJOR_PLACE_FEATURES):
            return _resolve_consonant_nasal_target(canon, eff_delta)
        eff_delta = _normalize_consonant_nasal_delta(eff_delta)
    exact = apply_feature_delta(canon, eff_delta, allow_nearest_fallback=False)
    if exact is not None:
        return exact
    if not rule.allow_nearest_fallback:
        return None
    updated = fv.with_updates(eff_delta)
    # Constrain nearest fallback to preserve syllabic polarity unless syllabic was changed.
    pool = _ALL_VOWELS if updated["syllabic"] == "+" else _ALL_CONSONANTS
    return nearest_bipa_segment(updated, candidates=pool)


def _fresh_slot_id(base: str, used: set[str]) -> str:
    candidate = base
    k = 1
    while candidate in used:
        candidate = f"{base}_{k}"
        k += 1
    used.add(candidate)
    return candidate


def _choose_head_morph_id(form: WordForm, left_slot: SegSlot, right_slot: SegSlot) -> str:
    if left_slot.morph_id == right_slot.morph_id:
        return left_slot.morph_id
    role_by_id = {m.morph_id: m.role for m in form.morphs}
    p_left = _MORPH_HEAD_PRIORITY.get(role_by_id.get(left_slot.morph_id, MorphRole.SUFFIX), 0)
    p_right = _MORPH_HEAD_PRIORITY.get(role_by_id.get(right_slot.morph_id, MorphRole.SUFFIX), 0)
    return right_slot.morph_id if p_right > p_left else left_slot.morph_id


def _rebuild_boundaries_from_slot_mapping(
    boundaries: Sequence[BoundarySlot],
    old_to_new_indices: Mapping[int, Sequence[int]],
    new_len: int,
    *,
    new_slots: Sequence[SegSlot] | None = None,
) -> tuple[BoundarySlot, ...]:
    """Re-anchor surviving boundaries given a mapping from each old slot index to new slot index(es).

    Prioritizes opaque ``+`` over transparent ``-`` on collision and updates
    ``left_morph_id`` / ``right_morph_id`` from ``new_slots`` when supplied.
    """
    if not boundaries or new_len <= 1:
        return ()
    grouped: dict[int, list[BoundarySlot]] = {}
    for b in sorted(boundaries, key=lambda x: x.after_slot_index):
        left_new: list[int] = []
        right_new: list[int] = []
        for old_i, new_is in old_to_new_indices.items():
            if old_i <= b.after_slot_index:
                left_new.extend(new_is)
            else:
                right_new.extend(new_is)
        # Drop boundary if left or right side became empty or if a coalesced slot spans both sides.
        if not left_new or not right_new:
            continue
        max_left = max(left_new)
        min_right = min(right_new)
        if max_left >= min_right:
            continue
        if 0 <= max_left < new_len - 1:
            grouped.setdefault(max_left, []).append(b)

    rebuilt: list[BoundarySlot] = []
    for max_left in sorted(grouped):
        colliding = grouped[max_left]
        chosen = next((b for b in colliding if b.symbol == "+"), colliding[0])
        if new_slots is not None:
            left_mid = new_slots[max_left].morph_id
            right_mid = new_slots[max_left + 1].morph_id
        else:
            left_mid = colliding[0].left_morph_id
            right_mid = colliding[-1].right_morph_id
        if left_mid == right_mid:
            continue
        rebuilt.append(
            chosen.model_copy(
                update={
                    "after_slot_index": max_left,
                    "left_morph_id": left_mid,
                    "right_morph_id": right_mid,
                }
            )
        )
    return tuple(rebuilt)


def _is_omnisyllabic_tone_system(
    inventory: PhonemeInventory | None,
    tone_map: Mapping[str, str],
    base_tones: Sequence[ToneAuto],
) -> bool:
    """Return True iff every non-reduced lexical syllable carries an overt tone contour (Iter-7 SP1)."""
    eff_map = (
        inventory.tone_realization_map
        if (inventory is not None and inventory.tone_realization_map)
        else tone_map
    )
    if inventory is not None:
        if not inventory.is_tonal:
            return False
        return is_equipollent_syllable_tone_system(inventory.tone_domain, eff_map)
    if eff_map:
        overt_count = sum(1 for v in eff_map.values() if str(v).strip())
        return overt_count >= 2
    if not base_tones:
        return False
    return any(t.surface_chao is not None and len(t.surface_chao) >= 2 for t in base_tones)


def _select_default_active_tone(
    eff_tmap: Mapping[str, str],
    checked_cats: set[str],
    max_t: int,
    *,
    is_checked: bool = False,
) -> tuple[str, str]:
    """Select a valid default active ``(category, surface_chao)`` from ``eff_tmap``."""
    snapped = snap_tone_to_active_inventory(
        None,
        is_checked_syllable=is_checked,
        tone_realization_map=eff_tmap,
        checked_tone_categories=tuple(sorted(checked_cats)) if checked_cats else None,
    )
    if snapped is not None:
        return snapped
    fallback_chao = "³" if max_t == 1 else "³³"
    return "A", fallback_chao


def _tone_mutation_edges(
    before_tones: Sequence[ToneAuto],
    after_tones: Sequence[ToneAuto],
    *,
    slots: Sequence[SegSlot],
    branch_id: str,
    event_id: str,
    source_form_id: str,
    target_form_id: str,
    edge_counter_start: int = 0,
    note_prefix: str = "post-rule tone reconciliation",
) -> tuple[DerivationEdge, ...]:
    """Emit deterministic ``DerivationEdge``s for every docked tone mutation between two tone tuples."""
    before_by_nuc = {
        t.docked_nucleus_slot_id: t
        for t in before_tones
        if t.docked_nucleus_slot_id is not None
    }
    after_by_nuc = {
        t.docked_nucleus_slot_id: t
        for t in after_tones
        if t.docked_nucleus_slot_id is not None
    }
    edges: list[DerivationEdge] = []
    e_idx = edge_counter_start
    for s in slots:
        sid = s.slot_id
        old_t = before_by_nuc.get(sid)
        new_t = after_by_nuc.get(sid)
        if old_t is None and new_t is not None:
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_e{e_idx:04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.INS,
                    source_form_id=source_form_id,
                    target_form_id=target_form_id,
                    target_slot_ids=(sid,),
                    target_tone_ids=(new_t.tone_id,),
                    note=f"{note_prefix}: assigned {new_t.tone_category} ({new_t.surface_chao})",
                )
            )
            e_idx += 1
        elif old_t is not None and new_t is None:
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_e{e_idx:04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.DEL,
                    source_form_id=source_form_id,
                    target_form_id=target_form_id,
                    source_slot_ids=(sid,),
                    source_tone_ids=(old_t.tone_id,),
                    target_tone_ids=(),
                    note=f"{note_prefix}: neutralised ({old_t.surface_chao})",
                )
            )
            e_idx += 1
        elif old_t is not None and new_t is not None and old_t != new_t:
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_e{e_idx:04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.SUB,
                    source_form_id=source_form_id,
                    target_form_id=target_form_id,
                    source_slot_ids=(sid,),
                    target_slot_ids=(sid,),
                    source_tone_ids=(old_t.tone_id,),
                    target_tone_ids=(new_t.tone_id,),
                    note=f"{note_prefix}: {old_t.surface_chao} > {new_t.surface_chao}",
                )
            )
            e_idx += 1
    return tuple(edges)


def _reconcile_post_rule_tones(
    updated: WordForm,
    *,
    tmap: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    inventory: PhonemeInventory | None,
    emit_edges: bool = False,
    branch_id: str = "branch",
    event_id: str = "ev_reconcile",
    source_form_id: str | None = None,
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
) -> tuple[WordForm, tuple[DerivationEdge, ...]]:
    """Apply entering-tone redistribution and closed-inventory tone reconciliation after a rule."""
    if not updated.tones or not updated.syllables:
        return updated, ()
    eff_tmap: Mapping[str, str] = (
        inventory.tone_realization_map
        if (inventory is not None and inventory.is_tonal and inventory.tone_realization_map)
        else tmap
    )
    if not eff_tmap:
        return updated, ()
    has_checked_cat = any(
        k in ("D", "D1", "D2", "DL", "DS", "D1L", "D1S", "D2L", "D2S")
        for k in eff_tmap
    )
    if inventory is None and not has_checked_cat:
        return updated, ()
    reconciled = reconcile_checked_tones_on_form(
        updated,
        tone_realization_map=eff_tmap,
        checked_tone_categories=(
            inventory.checked_tone_categories if inventory is not None else None
        ),
        checked_opening_map=(
            inventory.checked_opening_map if inventory is not None else None
        ),
        tone_domain=(inventory.tone_domain if inventory is not None else None),
        max_targets=int(prosody_cfg.max_targets_per_tbu),
    )
    if emit_edges and reconciled.tones != updated.tones:
        rec_edges = _tone_mutation_edges(
            updated.tones,
            reconciled.tones,
            slots=reconciled.slots,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=source_form_id or updated.form_id,
            target_form_id=target_form_id or reconciled.form_id,
            edge_counter_start=edge_counter_start,
            note_prefix="checked-tone reconciliation",
        )
        return reconciled, rec_edges
    return reconciled, ()


def _dock_tones_on_new_nuclei(
    form: WordForm,
    new_vowel_slot_ids: set[str],
    *,
    base_tones: Sequence[ToneAuto],
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
    inventory: PhonemeInventory | None = None,
    emit_edges: bool = False,
    branch_id: str = "branch",
    event_id: str = "ev_dock",
    source_form_id: str | None = None,
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
) -> tuple[WordForm, tuple[DerivationEdge, ...]]:
    """Domain-aware docking of a default lexical tone ONLY on newly created vowel nuclei.

    Never overwrites or stamps pre-existing untoned syllables (fixing S2):
    - Docks a valid active tone from ``tone_realization_map`` whenever
      ``ToneDomain.OMNISYLLABIC_CONTOUR`` is active (including newly inserted vowels
      before internal ``+`` compound boundaries and epenthetic ``ə`` nuclei, never
      leaving a toneless root/stem syllable).
    - Respects ``AffixTonePolicy.TONELESS`` for affix morphs when ``inventory`` is supplied.
    - Runs ``apply_intraword_tone_constraints`` when ``inventory`` is provided and tonal,
      emitting lossless ``DerivationEdge``s whenever ``emit_edges=True`` (SP-A3).
    """
    if not new_vowel_slot_ids:
        return form, ()

    src_fid = source_form_id or form.form_id
    tgt_fid = target_form_id or form.form_id
    e_idx = edge_counter_start
    out_edges: list[DerivationEdge] = []

    eff_tmap: Mapping[str, str] = (
        inventory.tone_realization_map if (inventory is not None and inventory.tone_realization_map) else tone_map
    )
    if not _is_omnisyllabic_tone_system(inventory, eff_tmap, base_tones):
        if inventory is not None and inventory.is_tonal:
            constrained, c_edges = apply_intraword_tone_constraints(
                form,
                inventory,
                prosody_cfg,
                grammar=grammar,
                emit_edges=emit_edges,
                branch_id=branch_id,
                event_id=event_id,
                source_form_id=src_fid,
                target_form_id=tgt_fid,
                edge_counter_start=e_idx,
            )
            return constrained, c_edges
        return form, ()

    if not form.syllables:
        return form, ()

    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in form.slots}
    overt_affix_mids: frozenset[str] = _overt_affix_morph_ids(form)
    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in form.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in form.tones}

    checked_cats = set(inventory.checked_tone_categories) if inventory is not None else set()
    max_t = int(prosody_cfg.max_targets_per_tbu)
    skip_toneless_affixes = bool(
        inventory is not None and inventory.affix_tone_policy is AffixTonePolicy.TONELESS
    )

    added_tones: dict[str, ToneAuto] = {}
    for syl in form.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        if nuc_id not in new_vowel_slot_ids or nuc_id in existing_by_nuc:
            continue
        if skip_toneless_affixes and slot_by_id[nuc_id].morph_id in overt_affix_mids:
            continue
        syl_checked = is_checked_syllable(syl, slot_by_id)
        cat, chao = _select_default_active_tone(
            eff_tmap, checked_cats, max_t, is_checked=syl_checked
        )
        targets = chao_to_targets(chao, max_targets=max_t)
        tid = f"t_{nuc_id}"
        suffix = 1
        while tid in used_tone_ids:
            tid = f"t_{nuc_id}_{suffix}"
            suffix += 1
        used_tone_ids.add(tid)
        added_tones[nuc_id] = ToneAuto(
            tone_id=tid,
            targets=targets,
            docked_nucleus_slot_id=nuc_id,
            surface_chao=chao,
            tone_category=cat,
        )

    updated = form
    if added_tones:
        merged_by_nuc = {**existing_by_nuc, **added_tones}
        unattached = [t for t in form.tones if t.docked_nucleus_slot_id is None]
        ordered = [merged_by_nuc[s.slot_id] for s in form.slots if s.slot_id in merged_by_nuc]
        ordered.extend(unattached)
        updated = form.model_copy(update={"tones": tuple(ordered)})
        updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
        if emit_edges:
            for s in updated.slots:
                if s.slot_id in added_tones:
                    nt = added_tones[s.slot_id]
                    out_edges.append(
                        DerivationEdge(
                            edge_id=f"{event_id}_e{e_idx:04d}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.INS,
                            source_form_id=src_fid,
                            target_form_id=tgt_fid,
                            target_slot_ids=(s.slot_id,),
                            target_tone_ids=(nt.tone_id,),
                            note=f"new nucleus default tone {nt.tone_category} ({nt.surface_chao})",
                        )
                    )
                    e_idx += 1

    if inventory is not None and inventory.is_tonal:
        updated, c_edges = apply_intraword_tone_constraints(
            updated,
            inventory,
            prosody_cfg,
            grammar=grammar,
            emit_edges=emit_edges,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=src_fid,
            target_form_id=tgt_fid,
            edge_counter_start=e_idx,
        )
        if emit_edges and c_edges:
            out_edges.extend(c_edges)
            e_idx += len(c_edges)
    return updated, tuple(out_edges)


def resolve_vowel_harmony_target(
    symbol: str,
    harmony_feature: Literal["back", "round", "tense"],
    trigger_val: FeatureValue,
    *,
    allow_nearest_fallback: bool = True,
) -> str | None:
    """Resolve one vowel harmony target with typological restraint (shared across executors).

    - Under ``[back]`` harmony: allows ``a <-> æ`` palatal fronting while NEVER shifting
      central ``back='0'`` ``/a/`` to back ``/ɑ/`` (preventing 3-way ``{æ, a, ɑ}`` splits).
    - Under ``[round]`` harmony: NEVER rounds low ``[+low]`` vowels (preventing ``a > ɒ``).
    """
    canon = _fast_canon(symbol)
    old_fv = _fast_fv(canon)
    if old_fv["syllabic"] != "+":
        return None
    if old_fv[harmony_feature] == trigger_val:
        return None

    if harmony_feature == "back":
        if old_fv["low"] == "+":
            if old_fv["back"] == "0":
                if trigger_val == "+":
                    # Never split central /a/ into /ɑ/ under [+back] harmony.
                    return None
                # Allow a -> æ (and aː -> æː) under [-back] harmony (æ has back='-', tense='-').
                out = apply_feature_delta(canon, {"back": "-", "tense": "-"}, allow_nearest_fallback=False)
                if out is None:
                    out = apply_feature_delta(canon, {"back": "-"}, allow_nearest_fallback=False)
                return out if (out is not None and out != canon) else None
            if old_fv["back"] == "-" and trigger_val == "+":
                # Return æ -> a (and æː -> aː) instead of creating /ɑ/.
                out = apply_feature_delta(canon, {"back": "0", "tense": "0"}, allow_nearest_fallback=False)
                if out is None:
                    out = apply_feature_delta(canon, {"back": "0"}, allow_nearest_fallback=False)
                return out if (out is not None and out != canon) else None

    if harmony_feature == "round":
        if old_fv["low"] == "+":
            # Never round low /a, aː, æ, ɑ/ into /ɒ, ɒː/.
            return None

    target_sym = apply_feature_delta(
        canon,
        {harmony_feature: trigger_val},
        allow_nearest_fallback=False,
    )
    if target_sym is None and allow_nearest_fallback:
        fv_target = old_fv.with_updates({harmony_feature: trigger_val})
        if harmony_feature == "round":
            pool = _ALL_VOWELS_NONLOW
        elif harmony_feature == "back" and old_fv["low"] == "+":
            pool = _ALL_VOWELS_NO_BACK_LOW
        else:
            pool = _ALL_VOWELS
        target_sym = nearest_bipa_segment(fv_target, candidates=pool)
    if target_sym is None or target_sym == canon:
        return None
    if harmony_feature == "round" and _fast_fv(target_sym)["low"] == "+":
        return None
    if (
        harmony_feature == "back"
        and old_fv["low"] == "+"
        and old_fv["back"] != "+"
        and _fast_fv(target_sym)["back"] == "+"
    ):
        return None
    return target_sym


def vowel_harmony_trigger_pole(rule: ExecutableSoundRule) -> FeatureValue | None:
    """Return the unique trigger pole (``'+'`` or ``'-'``) for a unidirectional ``VOWEL_HARMONY`` rule.

    Returns ``None`` ONLY for legacy bidirectional ``VOWEL_HARMONY`` rules (which lack a
    feature_delta / directional trigger predicate and have bidirectional or empty explicit_mapping).
    """
    h_feat = rule.harmony_feature or "back"
    fd_val = rule.feature_delta.get(h_feat)
    if fd_val in ("+", "-"):
        return fd_val
    ctx_pred = (
        rule.left_context_predicate
        if rule.harmony_direction == "progressive"
        else rule.right_context_predicate
    )
    ctx_val = ctx_pred.get(h_feat) if ctx_pred else None
    if ctx_val in ("+", "-"):
        return ctx_val
    if rule.explicit_mapping:
        out_poles: set[FeatureValue] = set()
        for k, v in rule.explicit_mapping.items():
            ck = _fast_canon(k)
            cv = _fast_canon(v)
            if ck == cv or not is_known_bipa_segment(cv):
                continue
            pv = _fast_fv(cv)[h_feat]
            if pv in ("+", "-"):
                out_poles.add(pv)
        if len(out_poles) == 1:
            return next(iter(out_poles))
    return None


def apply_vowel_harmony_to_symbols(
    symbols: Sequence[str],
    rule: ExecutableSoundRule,
    cuts: set[int] | frozenset[int] = frozenset(),
) -> list[tuple[int, str]]:
    """Execute ``VOWEL_HARMONY`` on a linear symbol sequence, returning ``[(slot_idx, new_sym), ...]``.

    - For **unidirectional** rules (``vowel_harmony_trigger_pole(rule) in ('+', '-')``):
      uses iterative progressive/regressive vowel-tier scanning with **transparent neutral
      vowels** (vowels that are neither triggers nor active harmonic targets), matching
      ``cognate_reconstruction.rules.forward_engine.ForwardRuleEngine._apply_vowel_harmony``
      1-to-1 across ``/u-a-i/``, ``/i-a-u/``, ``moram-ri -> møram-ri``, and cascading ``u-o-i -> y-ø-i``.
    - For **legacy bidirectional** rules (``pole is None``): preserves root-controlled
      bidirectional assimilation for backward compatibility.
    """
    n_slots = len(symbols)
    if n_slots < 2:
        return []
    h_feat = rule.harmony_feature or "back"
    pole = vowel_harmony_trigger_pole(rule)
    progressive = rule.harmony_direction == "progressive"
    cut_sorted = sorted(c for c in cuts if 0 <= c < n_slots - 1)
    domain_starts = [0] + [c + 1 for c in cut_sorted]
    domain_ends = [c + 1 for c in cut_sorted] + [n_slots]
    edits: list[tuple[int, str]] = []

    if pole is not None:
        cur_syms = [_fast_canon(s) for s in symbols]
        exp_map = (
            {_fast_canon(k): _fast_canon(v) for k, v in rule.explicit_mapping.items()}
            if rule.explicit_mapping
            else {}
        )
        t_pred = rule.target_predicate
        allow_fb = rule.allow_nearest_fallback

        def _resolve_target(sym: str) -> str | None:
            if exp_map:
                out = exp_map.get(sym)
                return out if (out is not None and out != sym) else None
            if t_pred and not _fast_matches(sym, t_pred):
                return None
            if _fast_fv(sym)[h_feat] == pole:
                return None
            out = resolve_vowel_harmony_target(sym, h_feat, pole, allow_nearest_fallback=allow_fb)
            return out if (out is not None and out != sym) else None

        def _is_trigger(sym: str) -> bool:
            return _fast_fv(sym)[h_feat] == pole

        for d_start, d_end in zip(domain_starts, domain_ends, strict=True):
            vowel_indices = [
                i for i in range(d_start, d_end) if _fast_fv(cur_syms[i])["syllabic"] == "+"
            ]
            if len(vowel_indices) < 2:
                continue
            pos_order = (
                range(1, len(vowel_indices))
                if progressive
                else range(len(vowel_indices) - 2, -1, -1)
            )
            for pos in pos_order:
                curr_idx = vowel_indices[pos]
                curr_sym = cur_syms[curr_idx]
                new_sym = _resolve_target(curr_sym)
                if new_sym is None or new_sym == curr_sym:
                    continue
                scan_order = (
                    range(pos - 1, -1, -1)
                    if progressive
                    else range(pos + 1, len(vowel_indices))
                )
                for s_pos in scan_order:
                    scan_sym = cur_syms[vowel_indices[s_pos]]
                    if _is_trigger(scan_sym):
                        cur_syms[curr_idx] = new_sym
                        edits.append((curr_idx, new_sym))
                        break
                    if _resolve_target(scan_sym) is not None:
                        # Opaque non-trigger alternating vowel blocks harmony.
                        break
                    # Neutral vowel (neither trigger nor active target): transparent!
        edits.sort(key=lambda item: item[0])
        return edits

    # Legacy bidirectional root-controlled path.
    for d_start, d_end in zip(domain_starts, domain_ends, strict=True):
        vowel_indices = [
            i for i in range(d_start, d_end) if _fast_fv(symbols[i])["syllabic"] == "+"
        ]
        if len(vowel_indices) < 2:
            continue
        trigger_idx = vowel_indices[0] if progressive else vowel_indices[-1]
        trigger_val = _fast_fv(symbols[trigger_idx])[h_feat]
        if trigger_val not in ("+", "-"):
            continue
        for v_idx in vowel_indices:
            if v_idx == trigger_idx:
                continue
            sym = symbols[v_idx]
            if rule.target_predicate and not _fast_matches(sym, rule.target_predicate):
                continue
            if _fast_fv(sym)[h_feat] == trigger_val:
                continue
            target_sym = resolve_vowel_harmony_target(
                sym,
                h_feat,
                trigger_val,
                allow_nearest_fallback=rule.allow_nearest_fallback,
            )
            if target_sym is None or target_sym == sym:
                continue
            edits.append((v_idx, target_sym))
    edits.sort(key=lambda item: item[0])
    return edits


def _derive_default_split_outputs(
    symbol: str,
    rule: ExecutableSoundRule | None = None,
) -> tuple[str, str] | None:
    """Derive deterministic 1-to-2 breaking outputs for a ``SPLIT`` target symbol."""
    canon = _fast_canon(symbol)
    if not is_known_bipa_segment(canon):
        return None
    fv = _fast_fv(canon)
    if fv["syllabic"] == "+":
        short_v = apply_feature_delta(canon, {"long": "-"}, allow_nearest_fallback=True) or canon
        if fv["back"] == "-":
            return ("i", short_v) if short_v != "i" else ("i", "e")
        if fv["back"] == "+":
            return ("u", short_v) if short_v != "u" else ("u", "o")
        return (short_v, "ə")
    if rule is not None and rule.insert_symbol is not None:
        base_c = _resolve_substitute_symbol(canon, rule) or canon
        return (base_c, rule.insert_symbol)
    return None


# ---------------------------------------------------------------------------
# Pure Deterministic Rule Execution (`apply_rule_to_form`)
# ---------------------------------------------------------------------------


_DEFAULT_RULE_GRAMMAR: Final[SyllabificationGrammar] = SyllabificationGrammar()
_DEFAULT_RULE_PROSODY_CFG: Final[ProsodyToneConfig] = ProsodyToneConfig()
_SYL_POS_NEEDS_MAP: Final[frozenset[str]] = frozenset(
    {"onset", "nucleus", "coda", "stressed", "unstressed"}
)
_OPS_NEED_USED_SLOTS: Final[frozenset[RuleOperation]] = frozenset(
    {RuleOperation.EPENTHESIS, RuleOperation.COALESCE, RuleOperation.SPLIT}
)


_RULES_OBJ_NEW = object.__new__
_RULES_OBJ_SETATTR = object.__setattr__


def _clone_slot_symbol_rules(slot: SegSlot, new_sym: str) -> SegSlot:
    """Fast immutable clone of a validated ``SegSlot`` updating only ``symbol``."""
    m = _RULES_OBJ_NEW(SegSlot)
    d = slot.__dict__.copy()
    d["symbol"] = new_sym
    _RULES_OBJ_SETATTR(m, "__dict__", d)
    _RULES_OBJ_SETATTR(m, "__pydantic_fields_set__", slot.__pydantic_fields_set__)
    _RULES_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _RULES_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _clone_form_rules(
    form: WordForm,
    *,
    form_id: str,
    slots: tuple[SegSlot, ...],
    tones: tuple[ToneAuto, ...] | None = None,
) -> WordForm:
    """Fast immutable clone of a validated ``WordForm`` updating ``form_id``, ``slots``, and optional ``tones``."""
    m = _RULES_OBJ_NEW(WordForm)
    d = form.__dict__.copy()
    fset = form.__pydantic_fields_set__
    d["form_id"] = form_id
    d["slots"] = slots
    if tones is not None:
        d["tones"] = tones
        if "tones" not in fset or "form_id" not in fset or "slots" not in fset:
            fset = fset | {"form_id", "slots", "tones"}
    elif "form_id" not in fset or "slots" not in fset:
        fset = fset | {"form_id", "slots"}
    _RULES_OBJ_SETATTR(m, "__dict__", d)
    _RULES_OBJ_SETATTR(m, "__pydantic_fields_set__", fset)
    _RULES_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _RULES_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def apply_rule_to_form(
    form: WordForm,
    rule: ExecutableSoundRule,
    *,
    grammar: SyllabificationGrammar | None = None,
    prosody_cfg: ProsodyToneConfig | None = None,
    tone_map: dict[str, str] | None = None,
    inventory: PhonemeInventory | None = None,
    skip_exception: bool = False,
    branch_id: str = "branch",
    event_id: str | None = None,
    target_form_id: str | None = None,
    _skip_pre_syllabify: bool = False,
    _skip_post_syllabify: bool = False,
    _emit_edges: bool = True,
    _delete_site_stats_out: dict[str, int] | None = None,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply ``rule`` deterministically to ``form`` without global state.

    Returns ``(updated_form, derivation_edges, changed)``.
    Safe for both forward simulation and Identifiability Oracle Open-Inventory
    Counterfactual Replay on arbitrary canonical BIPA segments in ``Sigma_cand``.
    """
    if skip_exception:
        return form, (), False

    gram = grammar if grammar is not None else _DEFAULT_RULE_GRAMMAR
    p_cfg = prosody_cfg if prosody_cfg is not None else _DEFAULT_RULE_PROSODY_CFG
    ev_id = event_id or f"ev_{rule.rule_id}"
    tgt_form_id = target_form_id or form.form_id

    # Always operate on up-to-date derived syllables (unless dry-run already validated them).
    base_form = (
        form
        if (_skip_pre_syllabify and form.syllables)
        else syllabify_word(form, grammar=gram, stress_system=p_cfg.stress_system)
    )
    tmap = tone_map if tone_map is not None else {}

    # Fast no-op short-circuit before allocating slots/cuts/syl_map when no slot can match.
    op_fast = rule.operation
    if op_fast is RuleOperation.SUBSTITUTE and rule.explicit_mapping:
        emap_fast = rule.explicit_mapping
        if not any(
            (s.symbol in emap_fast or s.symbol not in BIPA_INVENTORY)
            for s in base_form.slots
        ):
            return base_form, (), False
    elif (
        op_fast in (RuleOperation.DELETE, RuleOperation.EPENTHESIS, RuleOperation.SPLIT)
        and rule.target_symbols
    ):
        ts_fast = rule.target_symbols
        if not any(
            (s.symbol in ts_fast or s.symbol not in BIPA_INVENTORY)
            for s in base_form.slots
        ):
            return base_form, (), False

    # --- Dispatch Tonogenesis / Registrogenesis directly to prosody engine ---
    if rule.operation is RuleOperation.TONOGENESIS_CODA:
        effective_tmap = dict(tmap) if tmap else dict(build_stage1_tone_map(p_cfg))
        eff_reg_coda = (
            inventory.tone_regime
            if (inventory is not None and inventory.tone_regime is not ToneRegime.ATONAL)
            else (
                ToneRegime.SIMPLE
                if (
                    "H" in effective_tmap
                    and "A" not in effective_tmap
                    and "B" not in effective_tmap
                    and "C" not in effective_tmap
                )
                else ToneRegime.COMPLEX
            )
        )
        return apply_coda_tonogenesis_to_form(
            base_form,
            tone_map=effective_tmap,
            prosody_cfg=p_cfg,
            grammar=gram,
            target_regime=eff_reg_coda,
            inventory=inventory,
            branch_id=branch_id,
            event_id=ev_id,
            target_form_id=tgt_form_id,
            emit_edges=_emit_edges,
        )

    if rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
        if tmap:
            effective_tmap = dict(tmap)
        else:
            base_cats = list(dict.fromkeys(
                (t.tone_category[:-1] if (t.tone_category and len(t.tone_category) >= 2 and t.tone_category[-1] in ("1", "2")) else (t.tone_category or "A"))
                for t in base_form.tones
            )) or ["A"]
            effective_tmap = dict(build_stage2_tone_map(base_cats, p_cfg))
        eff_reg = (
            inventory.tone_regime
            if (inventory is not None and inventory.tone_regime is not ToneRegime.ATONAL)
            else ToneRegime.COMPLEX
        )
        return apply_onset_registrogenesis_to_form(
            base_form,
            tone_map=effective_tmap,
            prosody_cfg=p_cfg,
            grammar=gram,
            aspirate_devoiced=rule.aspirate_devoiced,
            target_regime=eff_reg,
            inventory=inventory,
            branch_id=branch_id,
            event_id=ev_id,
            target_form_id=tgt_form_id,
            emit_edges=_emit_edges,
        )

    slots = list(base_form.slots)
    n_slots = len(slots)
    cuts = _compound_cuts(base_form, rule.respect_compound_boundary)
    syl_map = (
        slot_syllable_map(base_form) if _rule_needs_syllable_map(rule) else {}
    )
    used_slot_ids = (
        {s.slot_id for s in slots} if rule.operation in _OPS_NEED_USED_SLOTS else set()
    )
    edges: list[DerivationEdge] = []
    edge_idx = 0

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{ev_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    # --- 1. SUBSTITUTE (1-to-1) ---
    if rule.operation is RuleOperation.SUBSTITUTE:
        new_slots: list[SegSlot] | None = None
        dom_ids: list[int] | None = None
        domain_vowels: dict[int, int] | None = None
        devocalized_ids: set[str] | None = None
        vocalized_ids: set[str] | None = None
        emap_sub = rule.explicit_mapping
        tpred_sub = rule.target_predicate
        tsym_sub = rule.target_symbols
        changed = False
        for idx, slot in enumerate(slots):
            sym_s = slot.symbol
            if emap_sub and sym_s not in emap_sub and sym_s in BIPA_INVENTORY:
                continue
            if not _matches_target(sym_s, tpred_sub, tsym_sub):
                continue
            if not _matches_context_and_position(base_form, idx, rule, syl_map, cuts):
                continue
            new_sym = emap_sub.get(sym_s) if (emap_sub and sym_s in emap_sub) else _resolve_substitute_symbol(sym_s, rule)
            if new_sym is None or new_sym == sym_s:
                continue
            old_is_v = _fast_fv(slot.symbol)["syllabic"] == "+"
            new_is_v = _fast_fv(new_sym)["syllabic"] == "+"
            # Never devocalize the sole remaining vowel nucleus of any `+`-delimited prosodic-word domain.
            # (Iter-7 SP2: hard pronounceability is evaluated strictly at candidate-proposal / areal-acceptance
            # time, never via silent per-form skips inside apply_rule_to_form.)
            if old_is_v != new_is_v:
                if dom_ids is None:
                    dom_ids = _prosodic_domain_ids(base_form)
                    domain_vowels = {}
                    for i_d, s_d in enumerate(slots):
                        d_k = dom_ids[i_d]
                        domain_vowels[d_k] = domain_vowels.get(d_k, 0) + (
                            1 if _fast_fv(s_d.symbol)["syllabic"] == "+" else 0
                        )
                assert domain_vowels is not None
                dom = dom_ids[idx]
                if old_is_v:
                    if domain_vowels.get(dom, 0) <= 1:
                        continue
                    domain_vowels[dom] = domain_vowels.get(dom, 0) - 1
                    if devocalized_ids is None:
                        devocalized_ids = set()
                    devocalized_ids.add(slot.slot_id)
                else:
                    domain_vowels[dom] = domain_vowels.get(dom, 0) + 1
                    if vocalized_ids is None:
                        vocalized_ids = set()
                    vocalized_ids.add(slot.slot_id)
            if new_slots is None:
                new_slots = list(slots)
            new_slots[idx] = _clone_slot_symbol_rules(slot, new_sym)
            changed = True
            if _emit_edges:
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.SUB,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(slot.slot_id,),
                        target_slot_ids=(slot.slot_id,),
                        note=f"{slot.symbol} > {new_sym}",
                    )
                )
        if not changed:
            return base_form, (), False
        assert new_slots is not None
        new_tones = base_form.tones
        if devocalized_ids and base_form.tones and any(
            t.docked_nucleus_slot_id in devocalized_ids for t in base_form.tones
        ):
            new_tones, redock_edges = resolve_floating_tones_on_deletion(
                slots_before=slots,
                surviving_slots=new_slots,
                deleted_slot_ids=devocalized_ids,
                existing_tones=base_form.tones,
                prosody_cfg=p_cfg,
                tone_map=tmap,
                boundaries_before=base_form.boundaries,
                morphs_before=base_form.morphs,
                prev_syllables=base_form.syllables,
                lexical_stress_slot_id=base_form.lexical_stress_slot_id,
                lexical_stress_syllable_index=base_form.lexical_stress_syllable_index,
                respect_compound_boundary=True,
                inventory=inventory,
                grammar=gram,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
                emit_edges=_emit_edges,
            )
            if _emit_edges and redock_edges:
                edges.extend(redock_edges)
                edge_idx += len(redock_edges)
        updated = _clone_form_rules(
            base_form, form_id=tgt_form_id, slots=tuple(new_slots), tones=new_tones
        )
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
            if vocalized_ids and (base_form.tones or (inventory is not None and inventory.is_tonal)):
                updated, dock_edges = _dock_tones_on_new_nuclei(
                    updated,
                    vocalized_ids,
                    base_tones=base_form.tones,
                    tone_map=tmap,
                    prosody_cfg=p_cfg,
                    grammar=gram,
                    inventory=inventory,
                    emit_edges=_emit_edges,
                    branch_id=branch_id,
                    event_id=ev_id,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    edge_counter_start=edge_idx,
                )
                if _emit_edges and dock_edges:
                    edges.extend(dock_edges)
                    edge_idx += len(dock_edges)
            updated, rec_edges = _reconcile_post_rule_tones(
                updated,
                tmap=tmap,
                prosody_cfg=p_cfg,
                inventory=inventory,
                emit_edges=_emit_edges,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            if _emit_edges and rec_edges:
                edges.extend(rec_edges)
                edge_idx += len(rec_edges)
            updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 2. VOWEL_HARMONY (unidirectional transparent-neutral or legacy bidirectional) ---
    if rule.operation is RuleOperation.VOWEL_HARMONY:
        h_feat = rule.harmony_feature or "back"
        edits = apply_vowel_harmony_to_symbols(
            [s.symbol for s in slots],
            rule,
            cuts=cuts,
        )
        if not edits:
            return base_form, (), False
        new_slots = list(slots)
        pole_lbl = vowel_harmony_trigger_pole(rule)
        for v_idx, target_sym in edits:
            slot = slots[v_idx]
            new_slots[v_idx] = _clone_slot_symbol_rules(slot, target_sym)
            if _emit_edges:
                trig_val_lbl = pole_lbl if pole_lbl is not None else _fast_fv(target_sym)[h_feat]
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.SUB,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(slot.slot_id,),
                        target_slot_ids=(slot.slot_id,),
                        note=f"vowel harmony [{trig_val_lbl}{h_feat}]: {slot.symbol} > {target_sym}",
                    )
                )
        updated = _clone_form_rules(base_form, form_id=tgt_form_id, slots=tuple(new_slots))
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
            updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 3. DELETE (1-to-0 + Goldsmith REDOCK if a toned vowel is deleted) ---
    if rule.operation is RuleOperation.DELETE:
        dom_ids = _prosodic_domain_ids(base_form)
        live_domain_slots: dict[int, int] = {}
        domain_vowels: dict[int, int] = {}
        slot_idx_by_id: dict[str, int] = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            live_domain_slots[d] = live_domain_slots.get(d, 0) + 1
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
            slot_idx_by_id[s.slot_id] = i

        domain_syllables_before: dict[int, int] = {}
        if base_form.syllables:
            for syl in base_form.syllables:
                anchor_ids = syl.nucleus_slot_ids or syl.onset_slot_ids or syl.coda_slot_ids
                for sid in anchor_ids:
                    s_idx = slot_idx_by_id.get(sid)
                    if s_idx is not None:
                        d_syl = dom_ids[s_idx]
                        domain_syllables_before[d_syl] = domain_syllables_before.get(d_syl, 0) + 1
                        break
        for d_key, v_cnt in domain_vowels.items():
            if d_key not in domain_syllables_before:
                domain_syllables_before[d_key] = v_cnt

        min_slots_after = max(1, int(rule.min_domain_slots_after))
        min_syls_before = max(1, int(rule.min_domain_syllables_before))
        deleted_ids: set[str] = set()
        deleted_vowels_in_dom: dict[int, int] = {}

        for idx, slot in enumerate(slots):
            if not _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols):
                continue
            if not _matches_context_and_position(base_form, idx, rule, syl_map, cuts):
                continue
            if _delete_site_stats_out is not None:
                _delete_site_stats_out["raw_matched_sites"] = (
                    _delete_site_stats_out.get("raw_matched_sites", 0) + 1
                )
            is_vowel = _fast_fv(slot.symbol)["syllabic"] == "+"
            dom = dom_ids[idx]
            if domain_syllables_before.get(dom, 0) < min_syls_before:
                if _delete_site_stats_out is not None:
                    _delete_site_stats_out["hidden_blocked_sites"] = (
                        _delete_site_stats_out.get("hidden_blocked_sites", 0) + 1
                    )
                    _delete_site_stats_out["blocked_min_syls"] = (
                        _delete_site_stats_out.get("blocked_min_syls", 0) + 1
                    )
                continue
            # Single-site vowel deletion guard (B1): delete at most 1 vowel per prosodic word domain
            # on EVERY vowel-target DELETE rule, preventing simultaneous multi-vowel collapse.
            if is_vowel and deleted_vowels_in_dom.get(dom, 0) >= 1:
                if _delete_site_stats_out is not None:
                    _delete_site_stats_out["hidden_blocked_sites"] = (
                        _delete_site_stats_out.get("hidden_blocked_sites", 0) + 1
                    )
                    _delete_site_stats_out["blocked_b1_multi_vowel"] = (
                        _delete_site_stats_out.get("blocked_b1_multi_vowel", 0) + 1
                    )
                continue
            # Protect the primary stressed vowel of multi-syllable stressed words unless the rule
            # explicitly targets @stressed or word-final apocope.
            if (
                is_vowel
                and domain_vowels.get(dom, 0) >= 2
                and rule.syllable_position not in ("stressed", "word_final")
            ):
                syl_entry = syl_map.get(slot.slot_id)
                if syl_entry is not None and getattr(syl_entry[0], "stressed", False):
                    if _delete_site_stats_out is not None:
                        _delete_site_stats_out["hidden_blocked_sites"] = (
                            _delete_site_stats_out.get("hidden_blocked_sites", 0) + 1
                        )
                        _delete_site_stats_out["blocked_stressed_vowel"] = (
                            _delete_site_stats_out.get("blocked_stressed_vowel", 0) + 1
                        )
                    continue
            # Never delete below min_domain_slots_after (at least 1) or delete sole vowel of any `+`-delimited domain.
            if live_domain_slots.get(dom, 0) - 1 < min_slots_after:
                if _delete_site_stats_out is not None:
                    _delete_site_stats_out["hidden_blocked_sites"] = (
                        _delete_site_stats_out.get("hidden_blocked_sites", 0) + 1
                    )
                    _delete_site_stats_out["blocked_min_slots"] = (
                        _delete_site_stats_out.get("blocked_min_slots", 0) + 1
                    )
                continue
            if is_vowel and domain_vowels.get(dom, 0) <= 1:
                if _delete_site_stats_out is not None:
                    _delete_site_stats_out["hidden_blocked_sites"] = (
                        _delete_site_stats_out.get("hidden_blocked_sites", 0) + 1
                    )
                    _delete_site_stats_out["blocked_sole_vowel"] = (
                        _delete_site_stats_out.get("blocked_sole_vowel", 0) + 1
                    )
                continue
            if _delete_site_stats_out is not None:
                _delete_site_stats_out["matched_sites"] = (
                    _delete_site_stats_out.get("matched_sites", 0) + 1
                )
            deleted_ids.add(slot.slot_id)
            live_domain_slots[dom] -= 1
            if is_vowel:
                domain_vowels[dom] -= 1
                deleted_vowels_in_dom[dom] = deleted_vowels_in_dom.get(dom, 0) + 1
            if _emit_edges:
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.DEL,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(slot.slot_id,),
                        target_slot_ids=(),
                        note=f"{slot.symbol} > Ø",
                    )
                )

        if not deleted_ids:
            return base_form, (), False

        kept_slots = tuple(s for s in slots if s.slot_id not in deleted_ids)
        kept_old_indices = [i for i, s in enumerate(slots) if s.slot_id not in deleted_ids]
        new_boundaries = adjust_boundaries_for_kept_indices(
            base_form.boundaries, kept_old_indices, kept_slots=kept_slots
        )

        new_tones, redock_edges = resolve_floating_tones_on_deletion(
            slots_before=slots,
            surviving_slots=kept_slots,
            deleted_slot_ids=deleted_ids,
            existing_tones=base_form.tones,
            prosody_cfg=p_cfg,
            tone_map=tmap,
            boundaries_before=base_form.boundaries,
            morphs_before=base_form.morphs,
            prev_syllables=base_form.syllables,
            lexical_stress_slot_id=base_form.lexical_stress_slot_id,
            lexical_stress_syllable_index=base_form.lexical_stress_syllable_index,
            respect_compound_boundary=True,
            inventory=inventory,
            grammar=gram,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
            emit_edges=_emit_edges,
        )
        if _emit_edges and redock_edges:
            edges.extend(redock_edges)
            edge_idx += len(redock_edges)

        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": kept_slots,
                "boundaries": new_boundaries,
                "tones": new_tones,
            }
        )
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
            updated, rec_edges = _reconcile_post_rule_tones(
                updated,
                tmap=tmap,
                prosody_cfg=p_cfg,
                inventory=inventory,
                emit_edges=_emit_edges,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            if _emit_edges and rec_edges:
                edges.extend(rec_edges)
                edge_idx += len(rec_edges)
            updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 4. EPENTHESIS (0-to-1) ---
    if rule.operation is RuleOperation.EPENTHESIS:
        if rule.insert_symbol is None:
            return base_form, (), False
        ins_sym = rule.insert_symbol
        dom_ids = _prosodic_domain_ids(base_form)
        live_domain_slots = {}
        for i in range(n_slots):
            d = dom_ids[i]
            live_domain_slots[d] = live_domain_slots.get(d, 0) + 1
        max_slots_before = rule.max_domain_slots_before
        new_slots_list: list[SegSlot] = []
        old_to_new: dict[int, list[int]] = {}
        inserted_vowel_ids: set[str] = set()
        ins_is_vowel = _fast_fv(ins_sym)["syllabic"] == "+"
        changed = False

        for idx, slot in enumerate(slots):
            dom = dom_ids[idx]
            within_cap = (
                max_slots_before is None
                or live_domain_slots.get(dom, 0) <= max_slots_before
            )
            matched = (
                within_cap
                and _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols)
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts)
            )
            if matched and rule.insert_side == "before":
                ins_id = _fresh_slot_id(f"{slot.slot_id}_ins", used_slot_ids)
                ins_slot = SegSlot(
                    slot_id=ins_id,
                    symbol=ins_sym,
                    morph_id=slot.morph_id,
                    origin_etymon_id=slot.origin_etymon_id,
                    is_borrowed=slot.is_borrowed,
                )
                ins_pos = len(new_slots_list)
                new_slots_list.append(ins_slot)
                orig_pos = len(new_slots_list)
                new_slots_list.append(slot)
                old_to_new[idx] = [ins_pos, orig_pos]
                live_domain_slots[dom] = live_domain_slots.get(dom, 0) + 1
                if ins_is_vowel:
                    inserted_vowel_ids.add(ins_id)
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.INS,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(),
                        target_slot_ids=(ins_id,),
                        note=f"Ø > {ins_sym} before {slot.symbol}",
                    )
                )
            elif matched and rule.insert_side == "after":
                orig_pos = len(new_slots_list)
                new_slots_list.append(slot)
                ins_id = _fresh_slot_id(f"{slot.slot_id}_ins", used_slot_ids)
                ins_slot = SegSlot(
                    slot_id=ins_id,
                    symbol=ins_sym,
                    morph_id=slot.morph_id,
                    origin_etymon_id=slot.origin_etymon_id,
                    is_borrowed=slot.is_borrowed,
                )
                ins_pos = len(new_slots_list)
                new_slots_list.append(ins_slot)
                old_to_new[idx] = [orig_pos, ins_pos]
                live_domain_slots[dom] = live_domain_slots.get(dom, 0) + 1
                if ins_is_vowel:
                    inserted_vowel_ids.add(ins_id)
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.INS,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(),
                        target_slot_ids=(ins_id,),
                        note=f"Ø > {ins_sym} after {slot.symbol}",
                    )
                )
            else:
                old_to_new[idx] = [len(new_slots_list)]
                new_slots_list.append(slot)

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        # Domain-aware tone docking ONLY on newly epenthesized vowel nuclei (S2 & Iter-2 C4).
        if inserted_vowel_ids and (
            base_form.tones or tmap or (inventory is not None and inventory.is_tonal)
        ):
            updated, dock_edges = _dock_tones_on_new_nuclei(
                updated,
                inserted_vowel_ids,
                base_tones=base_form.tones,
                tone_map=tmap,
                prosody_cfg=p_cfg,
                grammar=gram,
                inventory=inventory,
                emit_edges=_emit_edges,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            if _emit_edges and dock_edges:
                edges.extend(dock_edges)
                edge_idx += len(dock_edges)
        updated, rec_edges = _reconcile_post_rule_tones(
            updated,
            tmap=tmap,
            prosody_cfg=p_cfg,
            inventory=inventory,
            emit_edges=_emit_edges,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        if _emit_edges and rec_edges:
            edges.extend(rec_edges)
            edge_idx += len(rec_edges)
        updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 5. COALESCE (2-to-1) ---
    if rule.operation is RuleOperation.COALESCE:
        new_slots_list = []
        old_to_new = {}
        dom_ids = _prosodic_domain_ids(base_form)
        live_domain_slots = {}
        domain_vowels = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            live_domain_slots[d] = live_domain_slots.get(d, 0) + 1
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
        min_slots_after = max(1, int(rule.min_domain_slots_after))
        coalesced_pairs: list[tuple[int, str, str, SegSlot, bool]] = []
        changed = False
        idx = 0

        while idx < n_slots:
            if (
                idx + 1 < n_slots
                and idx not in cuts
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts, span_len=2)
            ):
                s_left = slots[idx]
                s_right = slots[idx + 1]
                pair_key_plus = f"{s_left.symbol}+{s_right.symbol}"
                pair_key_space = f"{s_left.symbol} {s_right.symbol}"
                coal_sym: str | None = None
                if rule.explicit_mapping:
                    coal_sym = rule.explicit_mapping.get(pair_key_plus)
                    if coal_sym is None:
                        coal_sym = rule.explicit_mapping.get(pair_key_space)
                    if coal_sym is None and not any(
                        ("+" in k or " " in k) for k in rule.explicit_mapping
                    ):
                        coal_sym = rule.explicit_mapping.get(s_left.symbol)
                else:
                    coal_sym = _resolve_substitute_symbol(s_left.symbol, rule)
                    if coal_sym is None and rule.insert_symbol is not None:
                        coal_sym = rule.insert_symbol

                if coal_sym is not None:
                    left_is_v = _fast_fv(s_left.symbol)["syllabic"] == "+"
                    right_is_v = _fast_fv(s_right.symbol)["syllabic"] == "+"
                    coal_is_v = _fast_fv(coal_sym)["syllabic"] == "+"
                    removed_v = (1 if left_is_v else 0) + (1 if right_is_v else 0)
                    added_v = 1 if coal_is_v else 0
                    d_left = dom_ids[idx]
                    d_right = dom_ids[idx + 1]
                    if d_left == d_right:
                        dom_v_before = domain_vowels.get(d_left, 0)
                        slots_after = live_domain_slots.get(d_left, 0) - 1
                        dom_ok = (
                            slots_after >= min_slots_after
                            and (
                                (dom_v_before - removed_v + added_v >= 1)
                                if dom_v_before >= 1
                                else (removed_v == 0)
                            )
                        )
                    else:
                        dom_v_before = domain_vowels.get(d_left, 0) + domain_vowels.get(d_right, 0)
                        slots_after = live_domain_slots.get(d_left, 0) + live_domain_slots.get(d_right, 0) - 1
                        dom_ok = (
                            slots_after >= min_slots_after
                            and (
                                (dom_v_before - removed_v + added_v >= 1)
                                if dom_v_before >= 1
                                else (removed_v == 0)
                            )
                        )
                    if dom_ok:
                        if d_left == d_right:
                            live_domain_slots[d_left] = slots_after
                            domain_vowels[d_left] = domain_vowels.get(d_left, 0) - removed_v + added_v
                        else:
                            live_domain_slots[d_left] = slots_after
                            live_domain_slots[d_right] = 0
                            domain_vowels[d_left] = (
                                domain_vowels.get(d_left, 0)
                                + domain_vowels.get(d_right, 0)
                                - removed_v
                                + added_v
                            )
                            domain_vowels[d_right] = 0
                        owner_morph = _choose_head_morph_id(base_form, s_left, s_right)
                        new_id = _fresh_slot_id(f"{s_left.slot_id}_coal", used_slot_ids)
                        new_slot = SegSlot(
                            slot_id=new_id,
                            symbol=coal_sym,
                            morph_id=owner_morph,
                            origin_etymon_id=s_left.origin_etymon_id or s_right.origin_etymon_id,
                            is_borrowed=s_left.is_borrowed and s_right.is_borrowed,
                        )
                        pos = len(new_slots_list)
                        new_slots_list.append(new_slot)
                        old_to_new[idx] = [pos]
                        old_to_new[idx + 1] = [pos]
                        coalesced_pairs.append((idx, s_left.slot_id, s_right.slot_id, new_slot, coal_is_v))
                        changed = True
                        edges.append(
                            DerivationEdge(
                                edge_id=next_edge_id(),
                                branch_id=branch_id,
                                event_id=ev_id,
                                tag=EdgeTag.COAL,
                                source_form_id=form.form_id,
                                target_form_id=tgt_form_id,
                                source_slot_ids=(s_left.slot_id, s_right.slot_id),
                                target_slot_ids=(new_id,),
                                note=f"{s_left.symbol} + {s_right.symbol} > {coal_sym}",
                            )
                        )
                        idx += 2
                        continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slots[idx])
            idx += 1

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )

        # Resolve tones on coalesced slots:
        # - V+V -> V: merge both vowels' tone targets in temporal order and emit REDOCK.
        # - V+C -> C: never dock a tone onto a consonant; float via resolve_floating_tones_on_deletion.
        max_t = p_cfg.max_targets_per_tbu
        working_tones_by_slot: dict[str, ToneAuto] = {
            t.docked_nucleus_slot_id: t
            for t in base_form.tones
            if t.docked_nucleus_slot_id is not None
        }
        unattached_tones = [t for t in base_form.tones if t.docked_nucleus_slot_id is None]
        ref_slots_before = list(slots)
        consonant_coal_deleted_ids: set[str] = set()

        for pair_idx, left_id, right_id, new_slot, coal_is_v in coalesced_pairs:
            t_left = working_tones_by_slot.pop(left_id, None)
            t_right = working_tones_by_slot.pop(right_id, None)
            if coal_is_v:
                ref_slots_before[pair_idx] = new_slot
                if t_left is not None and t_right is not None:
                    norm_targets = normalize_tone_targets(
                        t_left.targets + t_right.targets,
                        max_targets=max_t,
                    )
                    seq_key = "".join(norm_targets)
                    if (
                        seq_key in tmap
                        and is_chao_tone_token(tmap[seq_key])
                        and len(tmap[seq_key]) <= max_t
                        and (max_t == 1 or len(tmap[seq_key]) >= 2)
                    ):
                        new_chao = tmap[seq_key]
                    else:
                        new_chao = realize_tone_autosegment(norm_targets, max_targets=max_t)
                        if max_t >= 2 and len(new_chao) == 1:
                            new_chao = new_chao + new_chao
                    contour_changed = (
                        norm_targets != t_left.targets or new_chao != t_left.surface_chao
                    )
                    left_cat = (
                        t_left.tone_category
                        if (
                            t_left.tone_category
                            and not t_left.tone_category.upper().startswith("REDOCKED")
                        )
                        else None
                    )
                    if contour_changed or left_cat is None or (tmap and left_cat not in tmap):
                        new_cat = resolve_redocked_tone_category(
                            new_chao,
                            t_left.surface_chao,
                            tmap,
                            fallback_category=left_cat,
                        )
                    else:
                        new_cat = left_cat
                    if tmap and new_cat in tmap and is_chao_tone_token(tmap[new_cat]):
                        new_chao = tmap[new_cat]
                        if max_t >= 2 and len(new_chao) == 1:
                            new_chao = new_chao + new_chao
                        norm_targets = chao_to_targets(new_chao, max_targets=max_t)
                    working_tones_by_slot[new_slot.slot_id] = t_left.model_copy(
                        update={
                            "docked_nucleus_slot_id": new_slot.slot_id,
                            "targets": norm_targets,
                            "surface_chao": new_chao,
                            "tone_category": new_cat,
                        }
                    )
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=ev_id,
                            tag=EdgeTag.REDOCK,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(right_id,),
                            target_slot_ids=(new_slot.slot_id,),
                            source_tone_ids=(t_right.tone_id,),
                            target_tone_ids=(t_left.tone_id,),
                            note=f"coalesced tone merge {t_left.tone_id} + {t_right.tone_id} -> {new_chao}",
                        )
                    )
                elif t_left is not None:
                    working_tones_by_slot[new_slot.slot_id] = t_left.model_copy(
                        update={"docked_nucleus_slot_id": new_slot.slot_id}
                    )
                elif t_right is not None:
                    working_tones_by_slot[new_slot.slot_id] = t_right.model_copy(
                        update={"docked_nucleus_slot_id": new_slot.slot_id}
                    )
            else:
                if t_left is not None:
                    working_tones_by_slot[left_id] = t_left
                    consonant_coal_deleted_ids.add(left_id)
                if t_right is not None:
                    working_tones_by_slot[right_id] = t_right
                    consonant_coal_deleted_ids.add(right_id)

        new_lex_stress_sid = base_form.lexical_stress_slot_id
        if new_lex_stress_sid is not None:
            for _, left_id, right_id, new_slot, coal_is_v in coalesced_pairs:
                if new_lex_stress_sid in (left_id, right_id):
                    new_lex_stress_sid = new_slot.slot_id if coal_is_v else None
                    break

        if consonant_coal_deleted_ids:
            final_tones, redock_edges = resolve_floating_tones_on_deletion(
                slots_before=ref_slots_before,
                surviving_slots=new_slots_list,
                deleted_slot_ids=consonant_coal_deleted_ids,
                existing_tones=list(working_tones_by_slot.values()) + unattached_tones,
                prosody_cfg=p_cfg,
                tone_map=tmap,
                boundaries_before=base_form.boundaries,
                morphs_before=base_form.morphs,
                prev_syllables=base_form.syllables,
                lexical_stress_slot_id=new_lex_stress_sid,
                lexical_stress_syllable_index=base_form.lexical_stress_syllable_index,
                respect_compound_boundary=True,
                inventory=inventory,
                grammar=gram,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
                emit_edges=_emit_edges,
            )
            if _emit_edges and redock_edges:
                edges.extend(redock_edges)
                edge_idx += len(redock_edges)
        else:
            final_tones = tuple(
                [working_tones_by_slot[s.slot_id] for s in new_slots_list if s.slot_id in working_tones_by_slot]
                + unattached_tones
            )

        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
                "tones": final_tones,
                "lexical_stress_slot_id": new_lex_stress_sid,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        updated, rec_edges = _reconcile_post_rule_tones(
            updated,
            tmap=tmap,
            prosody_cfg=p_cfg,
            inventory=inventory,
            emit_edges=_emit_edges,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        if _emit_edges and rec_edges:
            edges.extend(rec_edges)
            edge_idx += len(rec_edges)
        updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 6. SPLIT (1-to-2 breaking / diphthongization) ---
    if rule.operation is RuleOperation.SPLIT:
        new_slots_list = []
        old_to_new = {}
        tone_rebind: dict[str, str] = {}
        split_new_vowel_ids: set[str] = set()
        changed = False

        for idx, slot in enumerate(slots):
            if (
                _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols)
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts)
            ):
                out_pair: tuple[str, str] | None = rule.split_outputs
                if out_pair is None:
                    out_pair = _derive_default_split_outputs(slot.symbol, rule)

                if out_pair is not None:
                    id1 = _fresh_slot_id(f"{slot.slot_id}_a", used_slot_ids)
                    id2 = _fresh_slot_id(f"{slot.slot_id}_b", used_slot_ids)
                    s1 = SegSlot(
                        slot_id=id1,
                        symbol=out_pair[0],
                        morph_id=slot.morph_id,
                        origin_etymon_id=slot.origin_etymon_id,
                        is_borrowed=slot.is_borrowed,
                    )
                    s2 = SegSlot(
                        slot_id=id2,
                        symbol=out_pair[1],
                        morph_id=slot.morph_id,
                        origin_etymon_id=slot.origin_etymon_id,
                        is_borrowed=slot.is_borrowed,
                    )
                    p1 = len(new_slots_list)
                    new_slots_list.append(s1)
                    p2 = len(new_slots_list)
                    new_slots_list.append(s2)
                    old_to_new[idx] = [p1, p2]
                    old_is_v = _fast_fv(slot.symbol)["syllabic"] == "+"
                    v1 = _fast_fv(out_pair[0])["syllabic"] == "+"
                    v2 = _fast_fv(out_pair[1])["syllabic"] == "+"
                    # Keep any docked tone on the primary syllabic output; track newly created vowels.
                    if v1:
                        tone_rebind[slot.slot_id] = id1
                        if v2:
                            split_new_vowel_ids.add(id2)
                        if not old_is_v:
                            split_new_vowel_ids.add(id1)
                    elif v2:
                        tone_rebind[slot.slot_id] = id2
                        if not old_is_v:
                            split_new_vowel_ids.add(id2)
                    else:
                        tone_rebind[slot.slot_id] = id1
                    changed = True
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=ev_id,
                            tag=EdgeTag.SPLIT,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(slot.slot_id,),
                            target_slot_ids=(id1, id2),
                            note=f"{slot.symbol} > {out_pair[0]} {out_pair[1]}",
                        )
                    )
                    continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slot)

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        new_tones_list = tuple(
            t.model_copy(update={"docked_nucleus_slot_id": tone_rebind[t.docked_nucleus_slot_id]})
            if t.docked_nucleus_slot_id in tone_rebind
            else t
            for t in base_form.tones
        )
        new_lex_stress_sid_sp = (
            tone_rebind.get(base_form.lexical_stress_slot_id, base_form.lexical_stress_slot_id)
            if base_form.lexical_stress_slot_id is not None
            else None
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
                "tones": new_tones_list,
                "lexical_stress_slot_id": new_lex_stress_sid_sp,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        if split_new_vowel_ids and (base_form.tones or (inventory is not None and inventory.is_tonal)):
            updated, dock_edges = _dock_tones_on_new_nuclei(
                updated,
                split_new_vowel_ids,
                base_tones=base_form.tones,
                tone_map=tmap,
                prosody_cfg=p_cfg,
                grammar=gram,
                inventory=inventory,
                emit_edges=_emit_edges,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            if _emit_edges and dock_edges:
                edges.extend(dock_edges)
                edge_idx += len(dock_edges)
        updated, rec_edges = _reconcile_post_rule_tones(
            updated,
            tmap=tmap,
            prosody_cfg=p_cfg,
            inventory=inventory,
            emit_edges=_emit_edges,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        if _emit_edges and rec_edges:
            edges.extend(rec_edges)
            edge_idx += len(rec_edges)
        updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 7. METATHESIS (2-to-2 across fused stems, blocked at all overt boundaries) ---
    if rule.operation is RuleOperation.METATHESIS:
        overt_boundaries = {b.after_slot_index for b in base_form.boundaries}
        new_slots = list(slots)
        changed = False
        idx = 0
        while idx + 1 < n_slots:
            if (
                idx not in cuts
                and idx not in overt_boundaries
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts, span_len=2)
            ):
                s_a = slots[idx]
                s_b = slots[idx + 1]
                if s_a.morph_id == s_b.morph_id:
                    new_slots[idx] = s_b
                    new_slots[idx + 1] = s_a
                else:
                    # Preserve positional morph ownership across a fused boundary so
                    # morpheme slices stay contiguous and outer BoundarySlots remain valid.
                    new_slots[idx] = s_b.model_copy(update={"morph_id": s_a.morph_id})
                    new_slots[idx + 1] = s_a.model_copy(update={"morph_id": s_b.morph_id})
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.META,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(s_a.slot_id, s_b.slot_id),
                        target_slot_ids=(s_b.slot_id, s_a.slot_id),
                        note=f"metathesis {s_a.symbol} {s_b.symbol} > {s_b.symbol} {s_a.symbol}",
                    )
                )
                idx += 2
                continue
            idx += 1

        if not changed:
            return base_form, (), False
        updated = base_form.model_copy(update={"form_id": tgt_form_id, "slots": tuple(new_slots)})
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        updated, rec_edges = _reconcile_post_rule_tones(
            updated,
            tmap=tmap,
            prosody_cfg=p_cfg,
            inventory=inventory,
            emit_edges=_emit_edges,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        if _emit_edges and rec_edges:
            edges.extend(rec_edges)
            edge_idx += len(rec_edges)
        updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    # --- 8. COMPENSATORY_LENGTHENING (V C > Vː Ø, emitting COMP_LEN + DEL) ---
    if rule.operation is RuleOperation.COMPENSATORY_LENGTHENING:
        dom_ids = _prosodic_domain_ids(base_form)
        live_domain_slots = {}
        domain_vowels: dict[int, int] = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            live_domain_slots[d] = live_domain_slots.get(d, 0) + 1
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
        min_slots_after = max(1, int(rule.min_domain_slots_after))
        new_slots_list = []
        old_to_new = {}
        changed = False
        idx = 0

        while idx < n_slots:
            if (
                idx + 1 < n_slots
                and idx not in cuts
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
            ):
                dom = dom_ids[idx]
                v_slot = slots[idx]
                c_slot = slots[idx + 1]
                # Ensure C is in coda (or word-final / pre-consonantal) if syllable_position asks for coda.
                c_ok = live_domain_slots.get(dom, 0) - 1 >= min_slots_after
                if c_ok and rule.syllable_position != "any":
                    c_ok = _matches_context_and_position(base_form, idx + 1, rule, syl_map, cuts)
                elif c_ok:
                    # Default compensatory lengthening triggers on coda C (final or followed by C).
                    _, d_end = _domain_bounds_for_index(idx + 1, n_slots, cuts)
                    c_ok = (idx + 2 == d_end) or (
                        idx + 2 < d_end and get_feature_vector(slots[idx + 2].symbol)["syllabic"] == "-"
                    )

                if c_ok:
                    delta = rule.feature_delta or {"long": "+"}
                    v_long = apply_feature_delta(v_slot.symbol, delta, allow_nearest_fallback=False)
                    if v_long is None and rule.allow_nearest_fallback:
                        fv_v = get_feature_vector(v_slot.symbol).with_updates(delta)
                        v_long = nearest_bipa_segment(fv_v, candidates=_ALL_VOWELS)
                    if v_long is not None:
                        v_is_v = _fast_fv(v_slot.symbol)["syllabic"] == "+"
                        c_is_v = _fast_fv(c_slot.symbol)["syllabic"] == "+"
                        out_is_v = _fast_fv(v_long)["syllabic"] == "+"
                        removed_v = (1 if v_is_v else 0) + (1 if c_is_v else 0)
                        added_v = 1 if out_is_v else 0
                        dom_v_before = domain_vowels.get(dom, 0)
                        dom_v_ok = (
                            (dom_v_before - removed_v + added_v >= 1)
                            if dom_v_before >= 1
                            else (added_v >= 1 or removed_v == 0)
                        )
                        if dom_v_ok:
                            pos = len(new_slots_list)
                            new_v_slot = v_slot.model_copy(update={"symbol": v_long})
                            new_slots_list.append(new_v_slot)
                            old_to_new[idx] = [pos]
                            old_to_new[idx + 1] = []
                            live_domain_slots[dom] -= 1
                            domain_vowels[dom] = dom_v_before - removed_v + added_v
                            changed = True
                            edges.append(
                                DerivationEdge(
                                    edge_id=next_edge_id(),
                                    branch_id=branch_id,
                                    event_id=ev_id,
                                    tag=EdgeTag.COMP_LEN,
                                    source_form_id=form.form_id,
                                    target_form_id=tgt_form_id,
                                    source_slot_ids=(v_slot.slot_id, c_slot.slot_id),
                                    target_slot_ids=(new_v_slot.slot_id,),
                                    note=f"{v_slot.symbol} {c_slot.symbol} > {v_long}",
                                )
                            )
                            edges.append(
                                DerivationEdge(
                                    edge_id=next_edge_id(),
                                    branch_id=branch_id,
                                    event_id=ev_id,
                                    tag=EdgeTag.DEL,
                                    source_form_id=form.form_id,
                                    target_form_id=tgt_form_id,
                                    source_slot_ids=(c_slot.slot_id,),
                                    target_slot_ids=(),
                                    note=f"coda {c_slot.symbol} lost with compensatory lengthening",
                                )
                            )
                            idx += 2
                            continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slots[idx])
            idx += 1

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        updated, rec_edges = _reconcile_post_rule_tones(
            updated,
            tmap=tmap,
            prosody_cfg=p_cfg,
            inventory=inventory,
            emit_edges=_emit_edges,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        if _emit_edges and rec_edges:
            edges.extend(rec_edges)
            edge_idx += len(rec_edges)
        updated = absorb_fused_vowelless_toned_coda_remnants(updated)
        return updated, tuple(edges), True

    raise ValueError(f"Unsupported RuleOperation: {rule.operation!r}")


# ---------------------------------------------------------------------------
# Family Dirichlet Propensities & Empirical Cascade Sampler
# ---------------------------------------------------------------------------


def sample_family_rule_propensities(
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
) -> dict[RuleFamily, float]:
    """Draw a per-family 8-dimensional rule-family propensity vector from ``Dirichlet(scale * alpha_0)``."""
    base_alpha = config.phonology.rule_family_alpha or priors.diachronica.dirichlet_rule_family.alpha_0
    scale = float(config.phonology.dirichlet_concentration)

    alpha_vec = np.array(
        [max(1e-3, scale * float(base_alpha.get(fam, 1.0))) for fam in _ORDERED_RULE_FAMILIES],
        dtype=float,
    )
    drawn = rng.dirichlet(alpha_vec)
    return {fam: float(prob) for fam, prob in zip(_ORDERED_RULE_FAMILIES, drawn, strict=True)}


def drift_clade_rule_propensities(
    parent_propensities: Mapping[RuleFamily, float],
    branch_duration_ky: float,
    kappa_base: float,
    rng: np.random.Generator,
) -> dict[RuleFamily, float]:
    """Apply clade-level Dirichlet drift to inherited rule-family propensities on deep splits.

    When ``branch_duration_ky >= 0.8`` and ``kappa_base > 0``, draws
    ``theta_child ~ Dirichlet(kappa_inh * theta_parent)`` with
    ``kappa_inh = kappa_base / max(0.5, branch_duration_ky)``. On shorter splits or
    zero ``kappa_base``, returns a normalized copy of ``parent_propensities``.
    """
    n_fams = len(_ORDERED_RULE_FAMILIES)
    raw = np.array(
        [max(0.0, float(parent_propensities.get(fam, 1.0 / n_fams))) for fam in _ORDERED_RULE_FAMILIES],
        dtype=float,
    )
    total = float(raw.sum())
    norm = raw / total if total > 0.0 else np.full(n_fams, 1.0 / n_fams, dtype=float)
    if float(kappa_base) <= 0.0 or float(branch_duration_ky) < 0.8:
        return {fam: float(prob) for fam, prob in zip(_ORDERED_RULE_FAMILIES, norm, strict=True)}
    kappa_inh = float(kappa_base) / max(0.5, float(branch_duration_ky))
    alpha_vec = np.maximum(1e-3, kappa_inh * norm)
    drawn = rng.dirichlet(alpha_vec)
    return {fam: float(prob) for fam, prob in zip(_ORDERED_RULE_FAMILIES, drawn, strict=True)}


def major_manner_class(symbol: str) -> str:
    """Return one of the 7 disjoint major manner classes for ``symbol``.

    Classes: ``'vowel'``, ``'nasal'``, ``'glide'``, ``'liquid'``, ``'affricate'``,
    ``'fricative'``, ``'stop'``. Multi-symbol class substitution rules must never mix
    distinct major manner classes.
    """
    fv = _fast_fv(_fast_canon(symbol))
    if fv["syllabic"] == "+":
        return "vowel"
    if fv["sonorant"] == "+":
        if fv["nasal"] == "+":
            return "nasal"
        if fv["consonantal"] == "-":
            return "glide"
        return "liquid"
    if fv["continuant"] == "+":
        return "fricative"
    if fv["delayed_release"] == "+":
        return "affricate"
    return "stop"


_MANNER_PRIORITY_ORDER: Final[dict[str, int]] = {
    "stop": 0,
    "fricative": 1,
    "affricate": 2,
    "nasal": 3,
    "liquid": 4,
    "glide": 5,
    "vowel": 6,
}


def _is_pure_secondary_articulation_map(
    pairs: Sequence[tuple[str, str]],
) -> bool:
    """Return True iff every ``(src, dst)`` preserves exact manner/voicing and only alters secondary ``ʲ``/``ʷ``."""
    if not pairs:
        return False
    for s, d in pairs:
        sc = _fast_canon(s)
        dc = _fast_canon(d)
        if not (is_known_bipa_segment(sc) and is_known_bipa_segment(dc)):
            return False
        if major_manner_class(sc) != major_manner_class(dc):
            return False
        fv_s = _fast_fv(sc)
        fv_d = _fast_fv(dc)
        if any(
            fv_s[f] != fv_d[f]
            for f in (
                "syllabic",
                "consonantal",
                "sonorant",
                "continuant",
                "delayed_release",
                "strident",
                "nasal",
                "lateral",
                "vibrant",
                "voice",
                "spread_glottis",
                "airstream",
                "long",
            )
        ):
            return False
        if not (
            ("ʲ" in dc) != ("ʲ" in sc)
            or ("ʷ" in dc) != ("ʷ" in sc)
        ):
            return False
    return True


def _partition_mapping_to_single_manner(
    mapping: Mapping[str, str],
    *,
    preferred_manner: str | None = None,
) -> dict[str, str]:
    """Partition/filter a substitution mapping so all source keys share ONE major manner class."""
    if not mapping:
        return {}
    groups: dict[str, dict[str, str]] = {}
    for src, dst in mapping.items():
        if src == dst:
            continue
        m = major_manner_class(src)
        groups.setdefault(m, {})[src] = dst
    if len(groups) <= 1:
        return dict(next(iter(groups.values()))) if groups else {}
    if preferred_manner is not None and preferred_manner in groups:
        return dict(groups[preferred_manner])
    best_manner = min(
        groups.keys(),
        key=lambda m: (-len(groups[m]), -len(set(groups[m].values())), _MANNER_PRIORITY_ORDER.get(m, 9), m),
    )
    return dict(groups[best_manner])


def _classify_transition_family(src: str, dst: str) -> RuleFamily:
    """Classify a canonical BIPA transition ``src -> dst`` into one of the 8 ``RuleFamily`` kinds."""
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+":
        return RuleFamily.VOWEL_SHIFT
    if fv_s["syllabic"] == "-" and fv_d["syllabic"] == "-":
        # Velar <-> uvular height retraction/fronting (k>q, g>ɢ, x>χ vs q>k, ɢ>g, χ>x)
        # must NEVER be mislabeled PALATALIZATION or LENITION.
        if (
            fv_s["dorsal"] == "+"
            and fv_d["dorsal"] == "+"
            and fv_s["back"] == "+"
            and fv_d["back"] == "+"
            and fv_s["high"] != fv_d["high"]
            and fv_s["continuant"] == fv_d["continuant"]
            and fv_s["voice"] == fv_d["voice"]
        ):
            return RuleFamily.FORTITION if fv_s["high"] == "+" else RuleFamily.MERGER_SPLIT
        # Palatalization: gains palatal/postalveolar/high-front secondary articulation.
        # Guard dorsal fronting so non-palatal shifts like ŋ > n, w > v/b, and kʷ > p are
        # classified as assimilation / fortition rather than palatalization (#286 RCA.6).
        # Iter-6 B1.2: Never classify retroflexion (coronal='+', anterior='-', distributed='-';
        # e.g. s > ʂ, l > ɭ, t > ʈ, n > ɳ) as PALATALIZATION!
        dst_is_retroflex = (
            fv_d["coronal"] == "+" and fv_d["anterior"] == "-" and fv_d["distributed"] == "-"
        )
        if not dst_is_retroflex and (
            (fv_s["back"] != "-" and fv_d["back"] == "-" and fv_d["high"] == "+")
            or (fv_s["anterior"] == "+" and fv_d["anterior"] == "-")
            or (
                fv_s["dorsal"] == "+"
                and fv_s["back"] == "+"
                and (
                    (fv_d["dorsal"] == "+" and fv_d["back"] in ("-", "0") and fv_d["high"] == "+")
                    or (fv_d["coronal"] == "+" and fv_d["anterior"] == "-")
                )
            )
            or (fv_s["delayed_release"] == "-" and fv_d["delayed_release"] == "+" and fv_d["anterior"] == "-")
        ):
            return RuleFamily.PALATALIZATION
        # Hardening fortition (stop/affricate hardening, fricative affrication s->ts,
        # devoicing b->p, glottal->oral h->x, sonorant->obstruent, gemination) MUST be
        # classified BEFORE spread_glottis: + -> - so h->x and s->ts are FORTITION, not LENITION!
        if (
            (fv_s["continuant"] == "+" and fv_d["continuant"] == "-")
            or (fv_s["continuant"] == "+" and fv_d["delayed_release"] == "+")
            or (fv_s["consonantal"] == "-" and fv_d["consonantal"] == "+")
            or (fv_s["sonorant"] == "+" and fv_d["sonorant"] == "-")
            or (fv_s["voice"] == "+" and fv_d["voice"] == "-" and not (fv_s["continuant"] == "-" and fv_d["continuant"] == "+"))
            or (fv_s["long"] == "-" and fv_d["long"] == "+")
        ):
            return RuleFamily.FORTITION
        # Lenition: voicing, spirantization, debuccalization, sonorization, degemination, deaspiration
        if (
            (fv_s["voice"] == "-" and fv_d["voice"] == "+")
            or (fv_s["continuant"] == "-" and fv_d["continuant"] == "+")
            or (fv_s["sonorant"] == "-" and fv_d["sonorant"] == "+")
            or (fv_s["long"] == "+" and fv_d["long"] == "-")
            or (fv_s["consonantal"] == "+" and fv_d["consonantal"] == "-")
            or (fv_s["spread_glottis"] == "+" and fv_d["spread_glottis"] == "-")
        ):
            return RuleFamily.LENITION
        # Remaining fortition: aspiration, stop->affricate
        if (
            (fv_s["spread_glottis"] == "-" and fv_d["spread_glottis"] == "+")
            or (fv_s["delayed_release"] == "-" and fv_d["delayed_release"] == "+")
        ):
            return RuleFamily.FORTITION
        return RuleFamily.ASSIMILATION
    return RuleFamily.MERGER_SPLIT


def classify_rule_family_from_mapping(rule: ExecutableSoundRule) -> RuleFamily:
    """Accurately classify ``rule.rule_family`` from its actual ``explicit_mapping`` transitions."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not rule.explicit_mapping:
        return rule.rule_family
    pairs = [
        (_fast_canon(k), _fast_canon(v))
        for k, v in rule.explicit_mapping.items()
        if _fast_canon(k) != _fast_canon(v)
        and is_known_bipa_segment(_fast_canon(k))
        and is_known_bipa_segment(_fast_canon(v))
    ]
    if not pairs:
        return rule.rule_family

    lp = rule.left_context_predicate
    rp = rule.right_context_predicate
    lps = rule.left_context_predicates
    rps = rule.right_context_predicates

    # Contextual assimilation: nasalization next to nasal, nasal place assimilation,
    # or regressive obstruent voicing assimilation.
    if all(_fast_fv(s)["nasal"] == "-" and _fast_fv(d)["nasal"] == "+" for s, d in pairs):
        if _pred_has_nasal_context(lp, rp, lps, rps):
            return RuleFamily.ASSIMILATION
    if all(_fast_fv(s)["syllabic"] == "-" and _fast_fv(s)["nasal"] == "+" and _fast_fv(d)["nasal"] == "+" for s, d in pairs):
        if any(_has_homorganic_consonant_context(d, lp, rp, lps, rps) for _, d in pairs):
            return RuleFamily.ASSIMILATION
    for ctx_p in (rp, lp):
        if ctx_p and ctx_p.get("syllabic") == "-" and ctx_p.get("voice") in ("+", "-"):
            tgt_v = ctx_p["voice"]
            if all(
                _fast_fv(s)["syllabic"] == "-"
                and _fast_fv(d)["syllabic"] == "-"
                and _fast_fv(s)["continuant"] == _fast_fv(d)["continuant"]
                and _fast_fv(d)["voice"] == tgt_v
                and _fast_fv(s)["voice"] != tgt_v
                for s, d in pairs
            ):
                return RuleFamily.ASSIMILATION
    if (
        all(
            _fast_fv(s)["dorsal"] == "+"
            and _fast_fv(d)["dorsal"] == "+"
            and _fast_fv(s)["high"] == "+"
            and _fast_fv(d)["high"] == "-"
            for s, d in pairs
        )
        and (_pred_is_back_or_low_vowel(rp) or (bool(rps) and _pred_is_back_or_low_vowel(rps[0])))
    ):
        return RuleFamily.ASSIMILATION

    # Keep intentional MERGER_SPLIT only for true conditioned allophonic splits or mergers
    # when transitions don't contradict the family (e.g., never mislabel devoicing as lenition).
    counts: dict[RuleFamily, int] = {}
    for s, d in pairs:
        fam = _classify_transition_family(s, d)
        counts[fam] = counts.get(fam, 0) + 1
    top_fam = max(counts.items(), key=lambda kv: (kv[1], -_ORDERED_RULE_FAMILIES.index(kv[0])))[0]
    if rule.rule_family is RuleFamily.MERGER_SPLIT and top_fam in (
        RuleFamily.VOWEL_SHIFT,
        RuleFamily.FORTITION,
        RuleFamily.LENITION,
    ):
        # Preserve MERGER_SPLIT only when explicitly describing a split or merger; otherwise use accurate phonetic family.
        if rule.description and ("split" in rule.description.lower() or "merger" in rule.description.lower()):
            return RuleFamily.MERGER_SPLIT
    return top_fam


def _feature_delta_between(src: str, dst: str) -> dict[str, FeatureValue]:
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    return {
        name: fv_d[name]
        for name in FEATURE_NAMES
        if fv_s[name] != fv_d[name]
    }


def _minimal_predicate_for_symbol(symbol: str) -> dict[str, FeatureValue]:
    """Return a concise natural feature predicate identifying ``symbol``."""
    fv = _fast_fv(symbol)
    if fv["syllabic"] == "+":
        keys = ("syllabic", "high", "low", "back", "round", "tense", "long", "nasal")
    else:
        keys = (
            "syllabic",
            "consonantal",
            "sonorant",
            "continuant",
            "delayed_release",
            "nasal",
            "lateral",
            "voice",
            "spread_glottis",
            "constricted_glottis",
            "labial",
            "coronal",
            "anterior",
            "dorsal",
            "high",
            "back",
            "round",
            "long",
        )
    return {k: fv[k] for k in keys if fv[k] != "0" or k in ("syllabic", "back", "high", "low")}


def _template_to_context(
    template: str,
) -> tuple[dict[str, FeatureValue], dict[str, FeatureValue], SyllablePosition]:
    """Convert an Index Diachronica conditioning template into ``(left_pred, right_pred, syl_pos)``."""
    if template == "V_V":
        return ({"syllabic": "+"}, {"syllabic": "+"}, "intervocalic")
    if template == "_#":
        return ({}, {}, "word_final")
    if template == "#_":
        return ({}, {}, "word_initial")
    if template == "_[+front]":
        return ({}, dict(_NONLOW_FRONT_VOWEL_PRED), "any")
    if template == "_[+back]":
        return ({}, {"syllabic": "+", "back": "+"}, "any")
    if template == "_N":
        return ({}, {"syllabic": "-", "nasal": "+"}, "any")
    if template == "_C":
        return ({}, {"syllabic": "-"}, "any")
    if template == "_V":
        return ({}, {"syllabic": "+"}, "any")
    if template == "C_":
        return ({"syllabic": "-"}, {}, "any")
    if template == "V_":
        return ({"syllabic": "+"}, {}, "any")
    if template == "coda":
        return ({}, {}, "coda")
    if template == "onset":
        return ({}, {}, "onset")
    if template == "stressed":
        return ({}, {}, "stressed")
    if template == "unstressed":
        return ({}, {}, "unstressed")
    return ({}, {}, "any")


# Specificity-ordered natural classes for runtime Empirical Feature-Lift & series push-chains.
_LIFT_CLASS_ORDER: Final[tuple[str, ...]] = (
    "VOICELESS_STOP",
    "VOICED_STOP",
    "ASPIRATED",
    "EJECTIVE",
    "IMPLOSIVE",
    "CLICK",
    "AFFRICATE",
    "SIBILANT",
    "FRICATIVE",
    "NASAL",
    "LIQUID",
    "GLIDE",
    "LARYNGEAL",
    "STOP",
    "VOICELESS_OBSTRUENT",
    "VOICED_OBSTRUENT",
    "DORSAL",
    "LABIAL",
    "CORONAL",
    "NASAL_VOWEL",
    "LONG_VOWEL",
    "HIGH_VOWEL",
    "MID_VOWEL",
    "LOW_VOWEL",
    "FRONT_VOWEL",
    "BACK_VOWEL",
    "CENTRAL_VOWEL",
    "ROUND_VOWEL",
    "VOWEL",
)

_MAJOR_PLACE_FEATURES: Final[tuple[str, ...]] = ("labial", "coronal", "dorsal", "pharyngeal")
_POSTALVEOLAR_AFFRICATES: Final[frozenset[str]] = frozenset({"tʃ", "dʒ", "tɕ", "dʑ"})
_WEAK_LARYNGEAL_GLIDES: Final[frozenset[str]] = frozenset({"h", "ʔ", "ɦ", "j", "w", "ɥ", "ɰ"})

# Canonical phonological series used for feature-economy asymmetric gap detection.
_SYMMETRY_SERIES: Final[tuple[frozenset[str], ...]] = (
    frozenset({"p", "t", "k"}),
    frozenset({"b", "d", "g"}),
    frozenset({"pʰ", "tʰ", "kʰ"}),
    frozenset({"pʼ", "tʼ", "kʼ"}),
    frozenset({"f", "s", "x"}),
    frozenset({"ɸ", "θ", "x"}),
    frozenset({"v", "z", "ɣ"}),
    frozenset({"β", "ð", "ɣ"}),
    frozenset({"m", "n", "ŋ"}),
    frozenset({"ts", "tʃ"}),
    frozenset({"dz", "dʒ"}),
    frozenset({"i", "u"}),
    frozenset({"e", "o"}),
    frozenset({"iː", "uː"}),
    frozenset({"eː", "oː"}),
)

_NCT_BY_FAMILY_CACHE: dict[tuple[object, ...], dict[RuleFamily, tuple[NaturalClassTransitionEntry, ...]]] = {}


def _nct_entry_signature(entry: NaturalClassTransitionEntry) -> tuple[object, ...]:
    """Return a deterministic hashable content signature for cache keying without ``id()``."""
    return (
        entry.rule_family.value,
        entry.source_class_id,
        entry.operation,
        tuple(sorted(entry.feature_delta.items())),
        entry.left_class_id,
        entry.right_class_id,
        entry.syllable_position,
        entry.weight,
    )


def _natural_class_transitions_by_family(
    priors: BundledPriors,
) -> dict[RuleFamily, tuple[NaturalClassTransitionEntry, ...]]:
    """Return cached ``RuleFamily -> tuple[NaturalClassTransitionEntry, ...]`` index."""
    nct = priors.diachronica.natural_class_transitions
    if nct:
        key: tuple[object, ...] = (
            len(nct),
            _nct_entry_signature(nct[0]),
            _nct_entry_signature(nct[len(nct) // 2]),
            _nct_entry_signature(nct[-1]),
        )
    else:
        key = (0,)
    cached = _NCT_BY_FAMILY_CACHE.get(key)
    if cached is not None:
        return cached
    grouped: dict[RuleFamily, list[NaturalClassTransitionEntry]] = {fam: [] for fam in _ORDERED_RULE_FAMILIES}
    for entry in nct:
        grouped[entry.rule_family].append(entry)
    result = {fam: tuple(items) for fam, items in grouped.items()}
    if len(_NCT_BY_FAMILY_CACHE) > 8:
        _NCT_BY_FAMILY_CACHE.clear()
    _NCT_BY_FAMILY_CACHE[key] = result
    return result


def _compute_uniqueness_point_tails(
    unique_words: Sequence[tuple[str, ...]],
) -> dict[tuple[str, ...], int]:
    """Compute post-uniqueness-point redundant tail ``r_UP(w) = max(0, L(w) - u(w))`` via prefix trie."""
    if not unique_words:
        return {}
    root: dict[str, list[object]] = {}
    for w in unique_words:
        node = root
        for sym in w:
            entry = node.get(sym)
            if entry is None:
                child: dict[str, list[object]] = {}
                node[sym] = [1, child]
                node = child
            else:
                entry[0] = int(entry[0]) + 1
                node = entry[1]  # type: ignore[assignment]

    tails: dict[tuple[str, ...], int] = {}
    for w in unique_words:
        length = len(w)
        u_w = length + 1
        node = root
        for idx, sym in enumerate(w, start=1):
            entry = node[sym]
            if int(entry[0]) == 1:
                u_w = idx
                break
            node = entry[1]  # type: ignore[assignment]
        tails[w] = max(0, length - u_w)
    return tails


def _compute_deletion_info_multiplier(
    homophony_collisions: int,
    affected_forms: int,
    mean_r_up: float,
    wedel_k: float,
) -> float:
    """Compute information-theoretic deletion weight ``W_info(r)`` from UP tail & homophony collisions."""
    k_del = 2.5 * max(0.0, float(wedel_k))
    n_aff = max(1, int(affected_forms))
    c_hom = max(0, int(homophony_collisions))
    hom_factor = math.exp(-k_del * (c_hom / n_aff) * math.sqrt(n_aff))
    up_factor = 0.60 + 0.40 * math.tanh(max(0.0, float(mean_r_up)) / 1.5)
    return hom_factor * up_factor


def _sigma_long(mean_word_len: float, target_len: float = 5.0, tau_len: float = 0.75) -> float:
    """Smooth logistic length-excess signal centered at ``target_len``."""
    z = max(-20.0, min(20.0, (float(mean_word_len) - float(target_len)) / float(tau_len)))
    return 1.0 / (1.0 + math.exp(-z))


def _deletion_epenthesis_family_multiplier(mean_word_len: float, target_len: float = 5.0) -> float:
    """Smooth family propensity multiplier ``m_DE(L_bar)`` clipped to ``[0.55, 2.50]``."""
    raw = math.exp(0.50 * (float(mean_word_len) - float(target_len)))
    return max(0.55, min(2.50, raw))


def _deletion_epenthesis_submechanism_weights(
    mean_word_len: float,
    target_len: float = 5.0,
) -> dict[str, float]:
    """Return unnormalized ``(delete, comp_len, coalesce, epenthesis)`` mixture weights."""
    sig = _sigma_long(mean_word_len, target_len=target_len)
    return {
        "delete": 0.68 * (0.20 + 1.60 * sig),
        "comp_len": 0.12 * (0.40 + 1.00 * sig),
        "coalesce": 0.10 * (0.40 + 1.20 * sig),
        "epenthesis": 0.20 * (1.80 - 1.50 * sig),
    }


def _calibrate_delete_minimality_gates(
    target_predicate: Mapping[str, FeatureValue],
    target_symbols: tuple[str, ...],
    syllable_position: SyllablePosition,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Return calibrated ``(min_domain_slots_after, min_domain_syllables_before)`` for a DELETE rule.

    Iter-5 RCB: Always returns ``(1, 1)`` so consonant deletions apply uniformly to 3-slot ``CVC``
    monosyllables (``mak -> ma``, ``ten -> te``) and vowel deletions rely on explicit DSL syllable
    anchors (``$VOWEL $CONSONANT _ #``, ``ˈV C _ C V``) with 100% ``ForwardRuleEngine`` parity.
    """
    _ = (target_predicate, target_symbols, syllable_position, rng)
    return (1, 1)


def _compute_series_gap_segments(live_segments: Iterable[str]) -> frozenset[str]:
    """Return missing segments from near-complete canonical series for feature-economy boosting."""
    live_set = set(live_segments)
    gaps: set[str] = set()
    for series in _SYMMETRY_SERIES:
        missing = series - live_set
        if len(missing) == 1 and len(series & live_set) >= max(1, len(series) - 1):
            gaps.update(missing)
    return frozenset(gaps)


def _state_conditioning_multiplier(
    rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    *,
    live_c: Sequence[str] | None = None,
    live_v: Sequence[str] | None = None,
    gap_segments: frozenset[str] | None = None,
    has_palatal_no_affricate: bool | None = None,
) -> float:
    """Compute Layer-2 live phonological & prosodic state-conditioning multiplier ``Phi_state(r; S_t)``."""
    mult = 1.0
    stress = config.prosody_tone.stress_system

    # 1. Prosodic-Stress Gate
    if stress == "none":
        if rule.syllable_position in ("stressed", "unstressed"):
            return 0.0
        if rule.syllable_position in ("word_final", "coda"):
            mult *= 1.4
    else:
        if rule.syllable_position == "unstressed" and (
            rule.operation is RuleOperation.DELETE
            or rule.rule_family
            in (RuleFamily.VOWEL_SHIFT, RuleFamily.DELETION_EPENTHESIS, RuleFamily.LENITION)
        ):
            mult *= 2.0
        elif rule.syllable_position == "stressed" and (
            rule.operation is RuleOperation.SPLIT
            or rule.feature_delta.get("long") == "+"
            or rule.rule_family is RuleFamily.VOWEL_SHIFT
        ):
            mult *= 1.8

    # 2. Palatalization -> Affrication Boost (2.0x)
    if has_palatal_no_affricate is None:
        c_set = set(live_c) if live_c is not None else inventory.consonant_set
        has_palatal_no_affricate = (
            any(("ʲ" in sym or sym in ("c", "ɟ")) for sym in c_set)
            and not bool(c_set & _POSTALVEOLAR_AFFRICATES)
        )
    if has_palatal_no_affricate:
        produces_affricate = (
            rule.feature_delta.get("delayed_release") == "+"
            or any(dst in _POSTALVEOLAR_AFFRICATES for dst in rule.explicit_mapping.values())
        )
        if rule.rule_family is RuleFamily.PALATALIZATION or produces_affricate:
            mult *= 2.0

    # 3. Feature-Economy Series-Gap Boost (1.5x)
    if rule.operation is RuleOperation.SUBSTITUTE:
        if gap_segments is None:
            if live_c is not None and live_v is not None:
                live_all: Iterable[str] = (*live_c, *live_v)
            else:
                live_all = inventory.all_segments
            gap_segments = _compute_series_gap_segments(live_all)
        if gap_segments and any(dst in gap_segments for dst in rule.explicit_mapping.values()):
            mult *= 1.5

    return mult


_ASPIRATED_NON_SIBILANT_FRICATIVES: Final[frozenset[str]] = frozenset(
    {"xʰ", "ɣʰ", "fʰ", "θʰ", "ɸʰ", "βʰ", "vʰ", "ðʰ", "çʰ", "χʰ", "ʁʰ", "ħʰ", "ʕʰ"}
)
_SAME_PLACE_LIFT_CLASSES: Final[frozenset[str]] = frozenset({"DORSAL", "CORONAL", "LABIAL"})


def _major_place_signature(sym: str) -> tuple[FeatureValue, ...]:
    fv = _fast_fv(sym)
    return tuple(fv[pf] for pf in _MAJOR_PLACE_FEATURES)


def _is_oral_plosive(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["sonorant"] == "-"
        and fv["continuant"] == "-"
        and fv["delayed_release"] == "-"
        and fv["nasal"] == "-"
        and fv["airstream"] != "-"
    )


def _is_voiceless_pulmonic_oral_stop(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["sonorant"] == "-"
        and fv["continuant"] == "-"
        and fv["delayed_release"] == "-"
        and fv["nasal"] == "-"
        and fv["voice"] == "-"
        and fv["constricted_glottis"] == "-"
        and fv["airstream"] == "0"
    )


def _is_doubly_articulated_labiovelar(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["labial"] == "+"
        and fv["dorsal"] == "+"
        and fv["round"] == "-"
    )


def _is_plain_velar(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["dorsal"] == "+"
        and fv["back"] == "+"
        and fv["high"] == "+"
        and fv["continuant"] == "-"
        and fv["labial"] != "+"
        and fv["round"] != "+"
        and fv["delayed_release"] != "+"
    )


def _vowel_height_tier(sym: str) -> str:
    fv = _fast_fv(sym)
    if fv["high"] == "+":
        return "high"
    if fv["low"] == "+":
        return "low"
    return "mid"


def _is_lushootseed_denasalization_rule(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` is a rare Lushootseed-style ``N > voiced oral stop`` rule (e.g. ``m,n > b,d``)."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not rule.explicit_mapping:
        return False
    for src, dst in rule.explicit_mapping.items():
        fv_s = _fast_fv(src)
        fv_d = _fast_fv(dst)
        if fv_s["syllabic"] != "-" or fv_s["nasal"] != "+":
            return False
        if not (
            fv_d["syllabic"] == "-"
            and fv_d["consonantal"] == "+"
            and fv_d["sonorant"] == "-"
            and fv_d["continuant"] == "-"
            and fv_d["delayed_release"] == "-"
            and fv_d["nasal"] == "-"
            and fv_d["voice"] == "+"
            and fv_d["spread_glottis"] == "-"
            and fv_d["constricted_glottis"] == "-"
            and fv_d["airstream"] == "0"
        ):
            return False
        if _major_place_signature(src) != _major_place_signature(dst):
            return False
    return True


def _is_supralaryngeal_fricative_or_affricate(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["sonorant"] == "-"
        and (fv["continuant"] == "+" or fv["delayed_release"] == "+")
    )


def _is_short_modal_vowel(sym: str) -> bool:
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "+"
        and fv["consonantal"] == "-"
        and fv["long"] == "-"
        and fv["nasal"] == "-"
        and fv["breathy"] == "-"
        and fv["creaky"] == "-"
    )


def _is_geminate_consonant(sym: str) -> bool:
    fv = _fast_fv(sym)
    return fv["syllabic"] == "-" and fv["consonantal"] == "+" and fv["long"] == "+"


def _singleton_counterpart_for_geminate(sym: str) -> str | None:
    canon = _fast_canon(sym)
    base = apply_feature_delta(canon, {"long": "-"}, allow_nearest_fallback=False, allow_exotic_synthesis=True)
    if base is not None and base != canon:
        return base
    stripped = canon.replace("ː", "")
    if stripped != canon and is_known_bipa_segment(stripped):
        return _fast_canon(stripped)
    return None


def _rule_creates_word_initial_geminate(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` creates geminate consonants in unconditional or word-initial position."""
    if rule.operation is not RuleOperation.SUBSTITUTE:
        return False
    creates_gem = False
    if rule.explicit_mapping:
        for src, dst in rule.explicit_mapping.items():
            if src == dst or not (is_known_bipa_segment(src) and is_known_bipa_segment(dst)):
                continue
            fv_s = _fast_fv(src)
            fv_d = _fast_fv(dst)
            if fv_s["syllabic"] == "-" and fv_s["long"] == "-" and _is_geminate_consonant(dst):
                creates_gem = True
                break
    elif rule.feature_delta.get("long") == "+" and rule.target_predicate.get("syllabic") == "-":
        creates_gem = True
    if not creates_gem:
        return False
    pos = rule.syllable_position
    has_left_seg_ctx = bool(rule.left_context_predicate) or any(
        p.get("_boundary") != "#" for p in rule.left_context_predicates
    )
    if pos == "word_initial":
        return True
    if rule.left_context_predicates and rule.left_context_predicates[-1].get("_boundary") == "#":
        return True
    if pos in ("any", "onset") and not has_left_seg_ctx:
        return True
    return False


def _canonicalize_segment_counts(
    counts: Mapping[str, int] | None,
) -> dict[str, int] | None:
    if counts is None:
        return None
    out: dict[str, int] = {}
    for raw_s, cnt in counts.items():
        if is_boundary_token(raw_s) or is_chao_tone_token(raw_s) or not is_known_bipa_segment(raw_s):
            continue
        cs = _fast_canon(raw_s)
        out[cs] = out.get(cs, 0) + int(cnt)
    return out


def _has_group_support(
    segs: set[str],
    counts: Mapping[str, int] | None,
    group: Iterable[str],
    *,
    min_core_count: int = 2,
) -> bool:
    """Return True iff ``segs`` retains ``>= 1`` core token (count >= 2 when ``counts`` given) in ``group``."""
    if counts is not None:
        return any(counts.get(s, 0) >= min_core_count for s in group)
    return any(s in segs for s in group)


def _collect_typology_tail_tag_weights(
    c_set: set[str],
    v_set: set[str],
    counts: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Return mapping ``tag -> WALS-calibrated soft multiplier`` for all active Tier-(b) tail properties."""
    tags: dict[str, float] = {}

    # 1. Labial hierarchy (Iroquoian no-labials 0.1 < Celtic/Arabic no-labial-obs 0.25 < Japonic no-{p,b,f} 0.6).
    if not _has_group_support(c_set, counts, _ALL_LABIAL_CONSONANTS_WITH_M):
        tags["no_labial_consonants"] = 0.10
    elif not _has_group_support(c_set, counts, _LABIAL_OBSTRUENTS_EXT):
        tags["no_labial_obstruents"] = 0.25
    elif not _has_group_support(c_set, counts, _LABIAL_STOP_OR_F):
        tags["no_plain_labial_stop_or_f"] = 0.60

    # 2. Dorsal oral stops (Tahitian k>ʔ 0.2; only voiceless dorsal lost 0.5).
    if not _has_group_support(c_set, counts, _DORSAL_ORAL_STOPS):
        tags["no_dorsal_oral_stops"] = 0.20
    elif not _has_group_support(c_set, counts, _VOICELESS_DORSAL_ORAL_STOPS):
        tags["no_voiceless_dorsal_stop"] = 0.50

    # 3. Coronal oral stops (Hawaiian t>k 0.1; only voiceless coronal lost 0.3).
    if not _has_group_support(c_set, counts, _CORONAL_ORAL_STOPS):
        tags["no_coronal_oral_stops"] = 0.10
    elif not _has_group_support(c_set, counts, _VOICELESS_CORONAL_ORAL_STOPS):
        tags["no_voiceless_coronal_stop"] = 0.30

    # 4. Supralaryngeal fricatives / affricates (Polynesian s>h 0.3).
    supralar_frics = {c for c in c_set if _is_supralaryngeal_fricative_or_affricate(c)}
    if not _has_group_support(c_set, counts, supralar_frics):
        tags["no_supralaryngeal_fricative_affricate"] = 0.30

    # 5. Short low vowel ({a, æ, ɑ, ɐ}; 0.2).
    if not _has_group_support(v_set, counts, _SHORT_LOW_VOWELS):
        tags["no_short_low_vowel"] = 0.20

    # 6. High front unrounded vowel ({i, iː, ɪ}):
    #    - 0.15 when front rounded {y, ø, œ} present without /i/ ("front_rounded_without_i"),
    #    - 0.35 even when {y, ø, œ} are absent ("no_high_front_unrounded_vowel"; #286 RCD.4b).
    if not _has_group_support(v_set, counts, _HIGH_FRONT_UNROUNDED_VOWELS):
        if v_set & _FRONT_ROUNDED_VOWELS:
            tags["front_rounded_without_i"] = 0.15
        else:
            tags["no_high_front_unrounded_vowel"] = 0.35

    # 7. Back rounded vowel ({u, uː, ʊ, o, oː}; 0.3).
    if not _has_group_support(v_set, counts, _BACK_ROUNDED_VOWELS):
        tags["no_back_rounded_vowel"] = 0.30

    # 8. Mid vowel in a >= 5-vowel system (0.4).
    n_active_v = (
        sum(1 for v in v_set if counts.get(v, 0) >= 1)
        if counts is not None
        else len(v_set)
    )
    if n_active_v >= 5:
        mid_vs = {
            v for v in v_set if _fast_fv(v)["high"] == "-" and _fast_fv(v)["low"] == "-"
        }
        if not _has_group_support(v_set, counts, mid_vs):
            tags["no_mid_vowel_in_5v_system"] = 0.40

    # 9. Implicational gaps (0.2 each): ɲ/ŋ⊃n, l̥/r̥⊃l/r, z⊃s, ɮ/ɬʼ⊃ɬ.
    if (c_set & _PALATAL_VELAR_NASALS) and not _has_group_support(
        c_set, counts, _CORE_CORONAL_NASALS
    ):
        tags["nasal_implication_without_n"] = 0.20
    if (c_set & _VOICELESS_LIQUIDS) and not _has_group_support(
        c_set, counts, _VOICED_LIQUIDS
    ):
        tags["voiceless_liquid_without_voiced"] = 0.20
    if (c_set & _VOICED_SIBILANTS) and not _has_group_support(
        c_set, counts, _VOICELESS_SIBILANTS
    ):
        tags["voiced_sibilant_without_voiceless"] = 0.20
    if ("ɮ" in c_set or "ɬʼ" in c_set) and not _has_group_support(
        c_set, counts, ("ɬ",)
    ):
        tags["lateral_fricative_without_voiceless"] = 0.20

    # 10. Small consonant inventory (7 <= n_c <= 9): 0.5^(10 - n_c).
    n_c = len(c_set)
    if 7 <= n_c <= 9:
        tags[f"small_consonant_inventory_{n_c}"] = 0.5 ** (10 - n_c)

    return tags


def score_typology_tail(
    post_segments: Iterable[str],
    pre_segments: Iterable[str] | None = None,
    *,
    post_counts: Mapping[str, int] | None = None,
    pre_counts: Mapping[str, int] | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Compute WALS-calibrated Tier-(b) soft tail multiplier and newly created tail tags (`#277 Q1(b)`).

    - Returns ``(mult, new_tags)`` where ``mult`` is the product of per-tag soft priors for every
      Tier-(b) typological tail property **newly created** relative to ``pre_segments``.
    - When ``post_counts`` and ``pre_counts`` are supplied, a property counts as lost when its
      support drops from ``>= 2`` core tokens to ``< 2`` core tokens.
    - Enforces the per-node cap: if ``pre_segments`` already carries ``>= 2`` tail tags and this
      step would create a new tail tag, returns ``(0.0, new_tags)`` (soft-to-hard cap).
    - When ``pre_segments is None``, returns all active tail tags on ``post_segments`` with their
      combined multiplier.
    """
    post_set = {
        _fast_canon(s)
        for s in post_segments
        if not is_boundary_token(s) and not is_chao_tone_token(s) and is_known_bipa_segment(s)
    }
    post_c = {s for s in post_set if _fast_fv(s)["syllabic"] == "-"}
    post_v = {s for s in post_set if _fast_fv(s)["syllabic"] == "+"}
    post_cnt = _canonicalize_segment_counts(post_counts)
    post_tags = _collect_typology_tail_tag_weights(post_c, post_v, post_cnt)

    if pre_segments is None:
        if not post_tags:
            return 1.0, ()
        mult = 1.0
        for w in post_tags.values():
            mult *= w
        return mult, tuple(sorted(post_tags.keys()))

    pre_set = {
        _fast_canon(s)
        for s in pre_segments
        if not is_boundary_token(s) and not is_chao_tone_token(s) and is_known_bipa_segment(s)
    }
    pre_c = {s for s in pre_set if _fast_fv(s)["syllabic"] == "-"}
    pre_v = {s for s in pre_set if _fast_fv(s)["syllabic"] == "+"}
    pre_cnt = _canonicalize_segment_counts(pre_counts)
    pre_tags = _collect_typology_tail_tag_weights(pre_c, pre_v, pre_cnt)

    new_tags = tuple(sorted(t for t in post_tags if t not in pre_tags))
    if not new_tags:
        return 1.0, ()
    # Per-node cap (#277 Q1(b)): if pre_set already carries >= 2 tail tags, block adding another.
    if len(pre_tags) >= 2:
        return 0.0, new_tags
    mult = 1.0
    for t in new_tags:
        mult *= post_tags[t]
    return mult, new_tags


def validate_post_rule_inventory_floors(
    post_segments: Iterable[str],
    pre_segments: Iterable[str] | None = None,
    *,
    rule: ExecutableSoundRule | None = None,
    post_counts: Mapping[str, int] | None = None,
    pre_counts: Mapping[str, int] | None = None,
    strict_tail: bool = False,
) -> tuple[bool, str]:
    """Validate Tier-(a) minimal non-degeneracy hard floors (`#277 Q1(a)` + `#278`).

    - By default (``strict_tail=False``), enforces ONLY minimal viable non-degeneracy so natural
      typological tail developments (Celtic/Japonic ``p``-loss, Tahitian ``k > ʔ``, Hawaiian
      ``t > k``, Polynesian ``s > h``, shifted vowel triangles) remain reachable via
      ``score_typology_tail`` soft priors:
      1. ``>= 2`` oral stops across ``>= 2`` distinct places (any phonation),
      2. ``labiovelar ⊃ velar`` (``kp/gb/ŋm`` require plain velar ``k/g/ŋ``),
      3. ``>= 1`` coronal consonant of any manner,
      4. ``>= 1`` plain singleton nasal,
      5. ``>= 3`` short modal vowels spanning ``>= 2`` heights,
      6. ``>= 1`` unrounded vowel,
      7. No newly created orphan geminates, no unconditional/``#Cː`` geminates, and no
         newly created orphan non-peripheral long vowels from unconditioned rules.
    - When ``strict_tail=True`` (used on Martinet ``_push`` escapes and recipient-side areal /
      linkage copies so copies/escapes never introduce tail gaps), ALSO treats Tier-(b)
      typological tail gaps from ``score_typology_tail`` (and plain voiceless stop span) as hard.

    Returns ``(True, "ok")`` when all floors pass, or ``(False, reason_code)`` on violation.
    """
    post_set = {
        _fast_canon(s)
        for s in post_segments
        if not is_boundary_token(s) and not is_chao_tone_token(s) and is_known_bipa_segment(s)
    }
    post_c = {s for s in post_set if _fast_fv(s)["syllabic"] == "-"}
    post_v = {s for s in post_set if _fast_fv(s)["syllabic"] == "+"}

    if pre_segments is not None:
        pre_set: set[str] | None = {
            _fast_canon(s)
            for s in pre_segments
            if not is_boundary_token(s) and not is_chao_tone_token(s) and is_known_bipa_segment(s)
        }
        pre_c = {s for s in pre_set if _fast_fv(s)["syllabic"] == "-"}
        pre_v = {s for s in pre_set if _fast_fv(s)["syllabic"] == "+"}
    else:
        pre_set = None
        pre_c = set()
        pre_v = set()

    # 1. Tier-(a): >= 2 oral stops across >= 2 distinct major places (any phonation; grandfathered).
    # Iter-18 SP-18.6a: When BOTH post_counts and pre_counts are present, filter BOTH post and pre
    # symmetrically to core-attested consonants (count >= 2) so 1-token marginal loan/diffusion relics
    # cannot mask total loss of core oral stops while preventing grandfather over-blocking.
    if post_counts is not None and pre_counts is not None:
        post_cnt: dict[str, int] = {}
        for raw_k, raw_v in post_counts.items():
            if not is_boundary_token(raw_k) and not is_chao_tone_token(raw_k) and is_known_bipa_segment(raw_k):
                ck = _fast_canon(raw_k)
                post_cnt[ck] = post_cnt.get(ck, 0) + int(raw_v)
        pre_cnt: dict[str, int] = {}
        for raw_k, raw_v in pre_counts.items():
            if not is_boundary_token(raw_k) and not is_chao_tone_token(raw_k) and is_known_bipa_segment(raw_k):
                ck = _fast_canon(raw_k)
                pre_cnt[ck] = pre_cnt.get(ck, 0) + int(raw_v)
        plos_post_c = {c for c in post_c if post_cnt.get(c, 0) >= 2}
        plos_pre_c = {c for c in pre_c if pre_cnt.get(c, 0) >= 2}
    else:
        plos_post_c = post_c
        plos_pre_c = pre_c

    post_plos = [c for c in plos_post_c if _is_oral_plosive(c) and not _is_doubly_articulated_labiovelar(c)]
    post_plos_places = {_major_place_signature(c) for c in post_plos}
    if len(post_plos) < 2 or len(post_plos_places) < 2:
        if pre_set is None:
            return False, "oral_stop_place_floor"
        pre_plos = [c for c in plos_pre_c if _is_oral_plosive(c) and not _is_doubly_articulated_labiovelar(c)]
        pre_plos_places = {_major_place_signature(c) for c in pre_plos}
        if (
            (len(pre_plos) >= 2 and len(pre_plos_places) >= 2)
            or len(post_plos) < len(pre_plos)
            or len(post_plos_places) < len(pre_plos_places)
        ):
            return False, "oral_stop_place_floor"

    # 2. Doubly-articulated labiovelars (kp/gb/ŋm) require plain velars (k/g/ŋ) to survive.
    if any(_is_doubly_articulated_labiovelar(c) for c in post_c):
        if not any(_is_plain_velar(c) for c in post_c):
            return False, "labiovelar_without_plain_velar"

    # 3. >= 1 coronal consonant of any manner.
    if not any(_fast_fv(c)["coronal"] == "+" for c in post_c):
        if pre_set is None or any(_fast_fv(c)["coronal"] == "+" for c in pre_c):
            return False, "coronal_consonant_floor"

    # 4. >= 1 plain singleton nasal ({m, ɱ, n, n̪, ɳ, ɲ, ŋ, ɴ}; prenasalized stops & geminates excluded).
    if not (post_c & _PLAIN_SINGLETON_NASALS):
        if pre_set is None or bool(pre_c & _PLAIN_SINGLETON_NASALS):
            return False, "plain_singleton_nasal_floor"

    # 5. >= 3 short modal vowels (+syllabic, -consonantal, -long, modal) spanning >= 2 heights
    #    (>= 1 [+high] and >= 1 [-high]).
    post_short_modal = [v for v in post_v if _is_short_modal_vowel(v)]
    if len(post_short_modal) < 3:
        if pre_set is None:
            return False, "short_modal_vowel_floor"
        pre_short_modal = [v for v in pre_v if _is_short_modal_vowel(v)]
        if len(pre_short_modal) >= 3 or len(post_short_modal) < len(pre_short_modal):
            return False, "short_modal_vowel_floor"

    post_has_high = any(_fast_fv(v)["high"] == "+" for v in post_short_modal)
    post_has_nonhigh = any(_fast_fv(v)["high"] == "-" for v in post_short_modal)
    if not (post_has_high and post_has_nonhigh):
        if pre_set is None:
            return False, "vowel_height_floor"
        pre_short_modal = [v for v in pre_v if _is_short_modal_vowel(v)]
        pre_has_high = any(_fast_fv(v)["high"] == "+" for v in pre_short_modal)
        pre_has_nonhigh = any(_fast_fv(v)["high"] == "-" for v in pre_short_modal)
        if (pre_has_high and not post_has_high) or (pre_has_nonhigh and not post_has_nonhigh):
            return False, "vowel_height_floor"

    # 6. >= 1 unrounded vowel.
    if not any(_fast_fv(v)["round"] == "-" for v in post_v):
        if pre_set is None or any(_fast_fv(v)["round"] == "-" for v in pre_v):
            return False, "unrounded_vowel_floor"

    # 7. Zero newly created orphan geminates (Cː without singleton C) + no unconditional #Cː-.
    for c in sorted(post_c):
        if not _is_geminate_consonant(c):
            continue
        sing = _singleton_counterpart_for_geminate(c)
        if sing is not None and sing not in post_c:
            already_orphan = pre_set is not None and (c in pre_c) and (sing not in pre_c)
            if not already_orphan:
                return False, f"orphan_geminate:{c}"

    if rule is not None and _rule_creates_word_initial_geminate(rule):
        return False, "word_initial_geminate_creation"

    # 8. Non-peripheral long vowels (yː, øː, eː, oː, ...) cannot be created as orphans
    #    without their short counterpart by unconditioned rules.
    is_uncond_rule = (
        rule is None
        or (
            rule.operation is RuleOperation.SUBSTITUTE
            and not rule.left_context_predicate
            and not rule.right_context_predicate
            and not rule.left_context_predicates
            and not rule.right_context_predicates
            and rule.syllable_position == "any"
        )
    )
    if is_uncond_rule:
        for lv in sorted(post_v & _NON_PERIPHERAL_LONG_VOWELS):
            short_v = apply_feature_delta(lv, {"long": "-"}, allow_nearest_fallback=False, allow_exotic_synthesis=True)
            if short_v is not None and short_v not in post_v:
                already_orphan_v = pre_set is not None and (lv in pre_v) and (short_v not in pre_v)
                if not already_orphan_v:
                    return False, f"orphan_long_vowel:{lv}"

    # 9. Strict tail mode (Martinet escapes & areal/linkage copies): treat Tier-(b) items as hard!
    if strict_tail:
        post_plain = [c for c in post_c if c in _PLAIN_VOICELESS_ORAL_STOPS]
        post_plain_places = {_major_place_signature(c) for c in post_plain}
        if len(post_plain) < 2 or len(post_plain_places) < 2:
            if pre_set is None:
                return False, "plain_voiceless_stop_floor"
            pre_plain = [c for c in pre_c if c in _PLAIN_VOICELESS_ORAL_STOPS]
            pre_plain_places = {_major_place_signature(c) for c in pre_plain}
            if (
                (len(pre_plain) >= 2 and len(pre_plain_places) >= 2)
                or len(post_plain) < len(pre_plain)
                or len(post_plain_places) < len(pre_plain_places)
            ):
                return False, "plain_voiceless_stop_floor"
        _tail_mult, new_tail_tags = score_typology_tail(
            post_set,
            pre_set,
            post_counts=post_counts,
            pre_counts=pre_counts,
        )
        if new_tail_tags:
            return False, f"tail:{new_tail_tags[0]}"

    return True, "ok"


def rule_causes_slot_trajectory_cycle(
    affected_transitions: Iterable[tuple[str, str, str]],
    slot_recent_history: Mapping[str, Sequence[str]],
    threshold: float = 0.30,
) -> bool:
    """Return True iff ``>= threshold`` of affected slots revisit a symbol in ``slot_recent_history``.

    Each item in ``affected_transitions`` is ``(slot_id, old_sym, new_sym)``.
    Blocks short-horizon slot loops such as ``#k -> #kʰ -> #ɣ -> #g -> #k`` within a
    root-path window of ``<= 4`` rules / ``<= 2.0 ky`` while tolerating long-horizon returns.
    """
    if not slot_recent_history:
        return False
    total = 0
    revisits = 0
    for slot_id, old_sym, new_sym in affected_transitions:
        old_c = _fast_canon(old_sym)
        new_c = _fast_canon(new_sym)
        if old_c == new_c:
            continue
        total += 1
        hist = slot_recent_history.get(slot_id)
        if not hist:
            continue
        if any(_fast_canon(prev_s) == new_c for prev_s in hist):
            revisits += 1
    if total == 0:
        return False
    return (float(revisits) / float(total)) >= (float(threshold) - 1e-12)


def _passes_structural_inventory_floors(
    pre_c: Iterable[str],
    pre_v: Iterable[str],
    post_c: Iterable[str],
    post_v: Iterable[str],
    *,
    rule: ExecutableSoundRule | None = None,
) -> bool:
    """Enforce universal phonological structural floors (a)-(d) on post-rule inventories."""
    pre_c_set = {_fast_canon(s) for s in pre_c}
    pre_v_set = {_fast_canon(s) for s in pre_v}
    post_c_set = {_fast_canon(s) for s in post_c}
    post_v_set = {_fast_canon(s) for s in post_v}

    # (a1) >= 2 oral plosives across >= 2 major places.
    pre_plos = [c for c in pre_c_set if _is_oral_plosive(c)]
    post_plos = [c for c in post_c_set if _is_oral_plosive(c)]
    pre_places = {_major_place_signature(c) for c in pre_plos}
    post_places = {_major_place_signature(c) for c in post_plos}
    if len(post_plos) < 2 or len(post_places) < 2:
        if (
            (len(pre_plos) >= 2 and len(pre_places) >= 2)
            or len(post_plos) < len(pre_plos)
            or len(post_places) < len(pre_places)
        ):
            return False

    # (a2) >= 1 voiceless pulmonic oral stop (plain or aspirated).
    pre_vl = [c for c in pre_plos if _is_voiceless_pulmonic_oral_stop(c)]
    post_vl = [c for c in post_plos if _is_voiceless_pulmonic_oral_stop(c)]
    if len(post_vl) < 1 and (len(pre_vl) >= 1 or len(post_vl) < len(pre_vl)):
        return False

    # (b) Doubly-articulated labiovelars (kp/gb/ŋm) present ONLY if plain velars (k/g/ŋ) survive.
    if any(_is_doubly_articulated_labiovelar(c) for c in post_c_set):
        if not any(_is_plain_velar(c) for c in post_c_set):
            return False

    # (c1) >= 1 coronal consonant.
    pre_has_cor = any(_fast_fv(c)["coronal"] == "+" for c in pre_c_set)
    post_has_cor = any(_fast_fv(c)["coronal"] == "+" for c in post_c_set)
    if pre_has_cor and not post_has_cor:
        return False

    # (c2) If pre-rule had nasals, >= 1 nasal survives (rare Lushootseed N > voiced stop exception).
    pre_has_nas = any(_fast_fv(c)["nasal"] == "+" for c in pre_c_set)
    post_has_nas = any(_fast_fv(c)["nasal"] == "+" for c in post_c_set)
    if pre_has_nas and not post_has_nas:
        if rule is None or not _is_lushootseed_denasalization_rule(rule):
            return False

    # (d1) Vowel space retains >= 2 distinct height levels (Kabardian /ə, a/ allowed; all-low banned).
    pre_heights = {_vowel_height_tier(v) for v in pre_v_set}
    post_heights = {_vowel_height_tier(v) for v in post_v_set}
    if len(post_heights) < 2 and (len(pre_heights) >= 2 or len(post_heights) < len(pre_heights)):
        return False

    # (d2) Vowel space retains >= 1 unrounded vowel (round == "-").
    pre_has_unround = any(_fast_fv(v)["round"] == "-" for v in pre_v_set)
    post_has_unround = any(_fast_fv(v)["round"] == "-" for v in post_v_set)
    if pre_has_unround and not post_has_unround:
        return False

    return True


def _pred_has_nasal_context(
    left_pred: Mapping[str, FeatureValue] | None,
    right_pred: Mapping[str, FeatureValue] | None,
    left_preds: Sequence[Mapping[str, str]] = (),
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    if left_pred and left_pred.get("nasal") == "+":
        return True
    if right_pred and right_pred.get("nasal") == "+":
        return True
    if left_preds and left_preds[-1].get("nasal") == "+":
        return True
    if right_preds and right_preds[0].get("nasal") == "+":
        return True
    return False


def _pred_is_front_vowel(pred: Mapping[str, str] | None) -> bool:
    return bool(pred) and pred.get("syllabic") == "+" and pred.get("back") == "-"


def _pred_is_front_or_palatal_trigger(pred: Mapping[str, str] | None) -> bool:
    if not pred:
        return False
    if pred.get("syllabic") == "+" and pred.get("back") == "-":
        return True
    # Palatal glide j / ɥ trigger (consonantal='-', sonorant='+', back='-')
    if (
        pred.get("syllabic") == "-"
        and pred.get("sonorant") == "+"
        and pred.get("back") == "-"
        and pred.get("consonantal") == "-"
    ):
        return True
    return False


def _pred_is_back_or_low_vowel(pred: Mapping[str, str] | None) -> bool:
    if not pred or pred.get("syllabic") != "+":
        return False
    return pred.get("back") == "+" or pred.get("low") == "+"


def _pred_is_vowel_any(pred: Mapping[str, str] | None) -> bool:
    return bool(pred) and pred.get("syllabic") == "+"


def _is_word_final_or_coda_ctx(
    syl_pos: SyllablePosition,
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    return syl_pos in ("word_final", "coda") or (
        bool(right_preds) and right_preds[0].get("_boundary") == "#"
    )


def _is_word_initial_ctx(
    syl_pos: SyllablePosition,
    left_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    return syl_pos == "word_initial" or (
        bool(left_preds) and left_preds[-1].get("_boundary") == "#"
    )


def _is_intervocalic_ctx(
    syl_pos: SyllablePosition,
    left_pred: Mapping[str, FeatureValue] | None = None,
    right_pred: Mapping[str, FeatureValue] | None = None,
    left_preds: Sequence[Mapping[str, str]] = (),
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    if syl_pos == "intervocalic":
        return True
    left_v = _pred_is_vowel_any(left_pred) or (bool(left_preds) and _pred_is_vowel_any(left_preds[-1]))
    right_v = _pred_is_vowel_any(right_pred) or (bool(right_preds) and _pred_is_vowel_any(right_preds[0]))
    return left_v and right_v


def _is_post_vocalic_open_ctx(
    syl_pos: SyllablePosition,
    left_pred: Mapping[str, FeatureValue] | None = None,
    right_pred: Mapping[str, FeatureValue] | None = None,
    left_preds: Sequence[Mapping[str, str]] = (),
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    left_v = _pred_is_vowel_any(left_pred) or (bool(left_preds) and _pred_is_vowel_any(left_preds[-1]))
    return left_v and syl_pos == "any" and not right_pred and not right_preds


def _is_pre_nasal_ctx(
    right_pred: Mapping[str, FeatureValue] | None = None,
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    if right_pred and right_pred.get("syllabic") == "-" and right_pred.get("nasal") == "+":
        return True
    if right_preds and right_preds[0].get("syllabic") == "-" and right_preds[0].get("nasal") == "+":
        return True
    return False


def _has_closed_syllable_right_ctx(
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    return (
        len(right_preds) >= 2
        and right_preds[0].get("syllabic") == "-"
        and right_preds[1].get("syllabic") == "-"
    )


def _has_homorganic_consonant_context(
    dst_sym: str,
    left_pred: Mapping[str, FeatureValue] | None = None,
    right_pred: Mapping[str, FeatureValue] | None = None,
    left_preds: Sequence[Mapping[str, str]] = (),
    right_preds: Sequence[Mapping[str, str]] = (),
) -> bool:
    fv_d = _fast_fv(dst_sym)
    dst_place_feats = [pf for pf in _MAJOR_PLACE_FEATURES if fv_d[pf] == "+"]
    if not dst_place_feats:
        return False
    dst_is_velar_uvular = fv_d["dorsal"] == "+" and fv_d["back"] == "+"
    dst_is_palatal_dorsal = fv_d["dorsal"] == "+" and fv_d["back"] == "-"
    ctx_preds: list[Mapping[str, str]] = []
    if left_pred:
        ctx_preds.append(left_pred)
    if right_pred:
        ctx_preds.append(right_pred)
    if left_preds:
        ctx_preds.append(left_preds[-1])
    if right_preds:
        ctx_preds.append(right_preds[0])
    for cp in ctx_preds:
        if cp.get("syllabic") == "+" or cp.get("_boundary") == "#":
            continue
        for pf in dst_place_feats:
            if cp.get(pf) != "+":
                continue
            if pf == "dorsal":
                if dst_is_velar_uvular and cp.get("back") == "-":
                    continue
                if dst_is_palatal_dorsal and cp.get("back") == "+":
                    continue
            return True
    return False


def _is_palatal_or_palatalized_consonant(sym: str) -> bool:
    """Return True iff ``sym`` is a consonantal palatal, alveolopalatal, or palatalized segment.

    Covers ``ɲ, c, ɟ, ʎ, ç, ʝ, tɕ, dʑ, ɕ, ʑ, Cʲ`` (and length/phonation variants) while
    excluding glides ``j/ɥ`` (``consonantal == '-'``) and plain coronals/velars ``n, ŋ, ɳ``.
    """
    fv = _fast_fv(sym)
    if fv["syllabic"] != "-" or fv["consonantal"] != "+":
        return False
    return (
        "ʲ" in sym
        or (fv["dorsal"] == "+" and fv["back"] == "-" and fv["high"] == "+")
    )


def _is_palatalization_jump(src: str, dst: str) -> bool:
    """Return True iff ``src -> dst`` is a non-palatal velar/coronal palatalization jump."""
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    if fv_s["syllabic"] != "-" or fv_d["syllabic"] != "-":
        return False
    # Already-palatal / palatalized inputs (c, ɟ, tʲ, dʲ, kʲ, gʲ) may affricate unconditioned.
    src_already_palatal = (
        "ʲ" in src
        or src in ("c", "ɟ", "ɲ", "ç", "ʝ", "ʎ")
        or (fv_s["dorsal"] == "+" and fv_s["back"] in ("-", "0") and fv_s["high"] == "+")
    )
    if src_already_palatal:
        return False
    # Velar/coronal -> palatalized Cʲ, postalveolar/alveolopalatal affricate/fricative, palatal stop/sonorant, or glide j.
    if "ʲ" in dst:
        return True
    if dst in ("tʃ", "tʃʰ", "dʒ", "tɕ", "tɕʰ", "dʑ", "ʃ", "ʒ", "ɕ", "ʑ", "c", "cʰ", "ɟ", "ç", "ʝ", "ɲ", "ʎ", "j"):
        if fv_s["dorsal"] == "+" or fv_s["coronal"] == "+":
            # Keep already-postalveolar shifts (e.g. ʃ>ʒ, tʃ>ʃ) out of palatalization trigger requirement.
            if src not in ("tʃ", "tʃʰ", "dʒ", "tɕ", "tɕʰ", "dʑ", "ʃ", "ʒ", "ɕ", "ʑ", "ɲ", "ʎ", "j"):
                return True
    return False


def _is_phonetically_absurd_transition(
    src: str,
    dst: str,
    *,
    left_pred: Mapping[str, FeatureValue] | None = None,
    right_pred: Mapping[str, FeatureValue] | None = None,
    left_preds: Sequence[Mapping[str, str]] = (),
    right_preds: Sequence[Mapping[str, str]] = (),
    syl_pos: SyllablePosition = "any",
    inventory_segments: Iterable[str] | None = None,
) -> bool:
    """Directional phonetic denylist rejecting impossible or wildly unmotivated transitions."""
    s_can = _fast_canon(src)
    d_can = _fast_canon(dst)
    if s_can == d_can:
        return False

    # 1. Explicit directional ban pairs (h -> k/ŋ/c/g/w/q/ɕ, ŋ -> w, kː -> h, d -> c, dʰ -> x; k -> h allowed).
    if (s_can, d_can) in _FORBIDDEN_DIRECTED_TRANSITIONS:
        return True

    fv_s = _fast_fv(s_can)
    fv_d = _fast_fv(d_can)

    # 1b. Non-pulmonic click synthesis from pulmonic input is always absurd.
    if fv_d["airstream"] == "-" and fv_s["airstream"] != "-":
        return True

    # 2. Aspirated non-sibilant fricatives (xʰ, ɣʰ, fʰ, θʰ, ...); inherited sʰ remains valid as non-lifted segment.
    if d_can in _ASPIRATED_NON_SIBILANT_FRICATIVES or (
        fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "+"
        and fv_d["strident"] != "+"
        and fv_d["spread_glottis"] == "+"
    ):
        return True

    # 3. [+nasal] -> [+trill] (m->ʙ, n->r, ŋ->ʀ) and $NASAL -> voiceless stop.
    if fv_s["syllabic"] == "-" and fv_s["nasal"] == "+":
        if fv_d["vibrant"] == "+":
            return True
        if fv_d["sonorant"] == "-" and fv_d["continuant"] == "-" and fv_d["voice"] == "-":
            return True

    # 4. Oral -> [+nasal] without adjacent [+nasal] context.
    if fv_s["nasal"] == "-" and fv_d["nasal"] == "+":
        if not _pred_has_nasal_context(left_pred, right_pred, left_preds, right_preds):
            return True

    # 5. Sibilant -> stop (s->t, ʃ->ʈ, z->d) unconditioned or before front vowels.
    if (
        fv_s["syllabic"] == "-"
        and fv_s["continuant"] == "+"
        and fv_s["strident"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "-"
        and fv_d["delayed_release"] == "-"
    ):
        is_uncond = (
            not left_pred
            and not right_pred
            and not left_preds
            and not right_preds
            and syl_pos == "any"
        )
        before_front = _pred_is_front_vowel(right_pred) or (
            bool(right_preds) and _pred_is_front_vowel(right_preds[0])
        )
        if is_uncond or before_front:
            return True

    # 6. Single-rule 2-step vowel height jumps ([+low] <-> [+high], e.g. aː -> i, i -> a).
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+":
        if (fv_s["low"] == "+" and fv_d["high"] == "+") or (fv_s["high"] == "+" and fv_d["low"] == "+"):
            return True

    # 7. Word-final / coda directional bans (_# / @coda):
    #    - Obstruent voicing ([-sonorant, -voice] > [+voice], e.g. k>g/_#, t>d/_#, s>z/_#)
    #    - Fricative-to-stop hardening ([+continuant, -sonorant] > [-continuant], e.g. s>t/_#, {s,v,x,z}>{t,p,k}/_#)
    #    - k > j / _#
    if _is_word_final_or_coda_ctx(syl_pos, right_preds):
        if (
            fv_s["syllabic"] == "-"
            and fv_s["sonorant"] == "-"
            and fv_s["voice"] == "-"
            and fv_d["sonorant"] == "-"
            and fv_d["voice"] == "+"
        ):
            return True
        if (
            fv_s["syllabic"] == "-"
            and fv_s["sonorant"] == "-"
            and fv_s["continuant"] == "+"
            and fv_d["sonorant"] == "-"
            and fv_d["continuant"] == "-"
        ):
            return True
        if s_can == "k" and d_can == "j":
            return True

    # 8. Intervocalic (V_V), post-vocalic open (V_), & pre-nasal (_ $NASAL) devoicing bans
    #    (plus V_V voiced-stop -> voiceless-geminate fortition {b,g} > {pː,kː} / V_V).
    is_iv = _is_intervocalic_ctx(syl_pos, left_pred, right_pred, left_preds, right_preds)
    is_pv_open = _is_post_vocalic_open_ctx(syl_pos, left_pred, right_pred, left_preds, right_preds)
    is_prenasal = _is_pre_nasal_ctx(right_pred, right_preds)
    if is_iv or is_pv_open or is_prenasal:
        if fv_s["syllabic"] == "-" and fv_d["syllabic"] == "-" and fv_s["voice"] == "+" and fv_d["voice"] == "-":
            return True

    # 9. Cross-major-place oral stop jumps (ban p>t, b>d, k>p, g>b, {b,p,pʰ}>{d,t,tʰ}, b>t/_$BACK_VOWEL)
    #    whitelisting only attested labiovelar/uvular/palatal/retroflex/dental shifts + Hawaiian t>k when /k/ absent.
    if _is_oral_plosive(s_can) and _is_oral_plosive(d_can):
        if _major_place_signature(s_can) != _major_place_signature(d_can):
            if (s_can, d_can) not in _WHITELISTED_CROSS_PLACE_STOPS:
                is_hawaiian_tk = (
                    (s_can, d_can) in (("t", "k"), ("tʰ", "kʰ"))
                    and inventory_segments is not None
                    and "k" not in {_fast_canon(x) for x in inventory_segments}
                )
                if not is_hawaiian_tk and not _has_homorganic_consonant_context(
                    d_can, left_pred, right_pred, left_preds, right_preds
                ):
                    return True

    # 10. Context-specific point jumps:
    #     - w > gʷ allowed ONLY word-initially (# _); ban unconditioned / non-initial w > gʷ.
    if s_can == "w" and d_can == "gʷ":
        if not _is_word_initial_ctx(syl_pos, left_preds):
            return True

    #     - t > h (t̪/ʈ > h) allowed ONLY in lenition contexts (V_V, _#, @coda); NEVER / _{e,i} or #_ or unconditioned.
    if s_can in ("t", "t̪", "ʈ") and d_can == "h":
        if not (is_iv or _is_word_final_or_coda_ctx(syl_pos, right_preds)):
            return True

    return False


def _normalize_ctx_preds(
    ctx: Mapping[str, str] | Sequence[Mapping[str, str]] | None,
) -> tuple[dict[str, FeatureValue], tuple[dict[str, str], ...]]:
    """Normalize a single feature dict or multi-slot context sequence for ``is_articulatory_step_plausible``."""
    if not ctx:
        return {}, ()
    if isinstance(ctx, Mapping):
        single = {
            k: v  # type: ignore[misc]
            for k, v in ctx.items()
            if k in FEATURE_NAMES and v in ("+", "-", "0")
        }
        if "_boundary" in ctx or "_stressed" in ctx:
            return single, (dict(ctx),)
        return single, ()
    seq = tuple(dict(p) for p in ctx if p)
    return {}, seq


def _pred_specifies_vowel_quality(pred: Mapping[str, str] | None) -> bool:
    if not pred or pred.get("syllabic") != "+":
        return False
    return any(
        pred.get(k) in ("+", "-")
        for k in ("back", "front", "high", "low", "round", "tense")
    )


def _pred_has_round_or_labial(pred: Mapping[str, str] | None) -> bool:
    if not pred:
        return False
    return pred.get("round") == "+" or pred.get("labial") == "+"


def _pred_has_round_or_back(pred: Mapping[str, str] | None) -> bool:
    if not pred:
        return False
    return pred.get("round") == "+" or pred.get("back") == "+"


def _pred_is_glide(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` targets non-syllabic glides (``$GLIDE`` / ``j, w, ɥ, ɰ``)."""
    if not pred:
        return False
    return (
        pred.get("syllabic") == "-"
        and pred.get("consonantal") == "-"
        and pred.get("sonorant") == "+"
    )


def _pred_is_round_vowel_or_glide(pred: Mapping[str, str] | None) -> bool:
    if not pred or pred.get("round") != "+":
        return False
    if pred.get("syllabic") == "+":
        return True
    return pred.get("syllabic") == "-" and pred.get("consonantal") == "-" and pred.get("sonorant") == "+"


def _tighten_vowel_rounding_context_predicates(
    left_p: dict[str, FeatureValue],
    right_p: dict[str, FeatureValue],
    *,
    is_vowel_rounding: bool,
) -> tuple[dict[str, FeatureValue], dict[str, FeatureValue]]:
    """Require ``[+round]`` on glide triggers and ``[+labial]``/``[+round]`` on generic consonant
    triggers when constructing an assimilatory vowel-rounding rule (Iter-9 Fix 3).
    """
    if not is_vowel_rounding:
        return left_p, right_p
    out_l = dict(left_p)
    out_r = dict(right_p)
    if _pred_is_glide(out_l) and out_l.get("round") != "+":
        out_l["round"] = "+"
    if _pred_is_glide(out_r) and out_r.get("round") != "+":
        out_r["round"] = "+"
    if _pred_is_generic_consonant(out_l) and not _pred_has_round_or_labial(out_r):
        out_l["labial"] = "+"
    if _pred_is_generic_consonant(out_r) and not _pred_has_round_or_labial(out_l):
        out_r["labial"] = "+"
    return out_l, out_r


def _is_valid_vowel_rounding_non_syllabic_context(
    adj_left: Mapping[str, str],
    adj_right: Mapping[str, str],
    lps: Sequence[Mapping[str, str]] = (),
    rps: Sequence[Mapping[str, str]] = (),
    *,
    is_low_nasal_backing: bool = False,
) -> bool:
    """Validate that vowel rounding (``round: '-' -> '+'``) conditioned on a non-syllabic
    trigger has an actual ``[+round]`` glide (``w, ɥ``), ``[+round]``/``[+labial]`` consonant,
    or ``[+round]``/``[+back]`` vowel trigger (Iter-9 Fix 3).
    """
    left_is_nonsyl = bool(adj_left) and adj_left.get("syllabic") != "+" and adj_left.get("_boundary") != "#"
    right_is_nonsyl = bool(adj_right) and adj_right.get("syllabic") != "+" and adj_right.get("_boundary") != "#"
    if not (left_is_nonsyl or right_is_nonsyl):
        return True
    if is_low_nasal_backing:
        return True
    for ctx_p in (adj_left, adj_right):
        if not ctx_p or ctx_p.get("_boundary") == "#":
            continue
        if _pred_is_glide(ctx_p):
            if ctx_p.get("round") == "+":
                return True
        elif ctx_p.get("syllabic") == "+":
            if ctx_p.get("round") == "+" or ctx_p.get("back") == "+":
                return True
        else:
            if _pred_has_round_or_labial(ctx_p):
                return True
    # Also permit multi-slot rounding umlaut across an intervening consonant (e.g. `_ C u` / `u C _`).
    for seq_p in (*lps, *rps):
        if seq_p.get("syllabic") == "+" and seq_p.get("round") == "+":
            return True
    return False


def _pred_is_noncoronal_nonpalatal_nasal(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` is a bilabial/velar/generic nasal (excluding coronal ``n`` & palatal ``ɲ``)."""
    if not pred or pred.get("nasal") != "+":
        return False
    if pred.get("coronal") == "+" or pred.get("back") == "-":
        return False
    return True


_CORONAL_RHOTIC_SEGMENTS: Final[frozenset[str]] = frozenset(
    {"r", "ɾ", "r̥", "ɾ̥", "ɹ", "ɻ", "ɽ"}
)
_BILABIAL_FRICATIVES: Final[frozenset[str]] = frozenset({"ɸ", "β"})
_LABIODENTAL_FRICATIVES: Final[frozenset[str]] = frozenset({"f", "v"})


def _is_coronal_rhotic(sym: str) -> bool:
    """Return True for coronal trills, taps/flaps, and rhotic approximants (``r, ɾ, r̥, ɾ̥, ɹ, ɻ, ɽ``, etc.)."""
    if sym in _CORONAL_RHOTIC_SEGMENTS:
        return True
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["sonorant"] == "+"
        and fv["consonantal"] == "+"
        and fv["coronal"] == "+"
        and fv["nasal"] == "-"
        and fv["lateral"] != "+"
    )


def _pred_is_nasal_consonant(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` targets a non-syllabic nasal consonant (``[+nasal, -syllabic]``)."""
    if not pred or pred.get("_boundary") == "#":
        return False
    return pred.get("nasal") == "+" and pred.get("syllabic") != "+"


def _pred_is_rhotic_consonant(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` explicitly identifies a rhotic consonant (trill, tap/flap, or rhotic approximant)."""
    if not pred or pred.get("syllabic") == "+" or pred.get("_boundary") == "#":
        return False
    if pred.get("vibrant") in ("+", "-") and pred.get("labial") != "+":
        return True
    return (
        pred.get("syllabic") == "-"
        and pred.get("consonantal") == "+"
        and pred.get("sonorant") == "+"
        and pred.get("nasal") == "-"
        and pred.get("lateral") == "-"
        and pred.get("labial") != "+"
    )


def _pred_is_retroflex_consonant(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` explicitly identifies a retroflex consonant."""
    if not pred or pred.get("syllabic") == "+" or pred.get("_boundary") == "#":
        return False
    return (
        pred.get("coronal") == "+"
        and pred.get("anterior") == "-"
        and pred.get("distributed") == "-"
    )


def _pred_is_rhotic_or_retroflex_consonant(pred: Mapping[str, str] | None) -> bool:
    return _pred_is_rhotic_consonant(pred) or _pred_is_retroflex_consonant(pred)


def _pred_is_ruki_left_trigger(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` is a classic RUKI left trigger (rhotic, ``[+high, +syllabic]``, or ``[+dorsal]``)."""
    if not pred or pred.get("_boundary") == "#":
        return False
    if pred.get("syllabic") == "+" and pred.get("high") == "+":
        return True
    if _pred_is_rhotic_consonant(pred):
        return True
    if pred.get("syllabic") != "+" and pred.get("dorsal") == "+":
        return True
    return False


def _is_voiced_rhotic(sym: str) -> bool:
    fv = _fast_fv(sym)
    if not (
        fv["syllabic"] == "-"
        and fv["sonorant"] == "+"
        and fv["consonantal"] == "+"
        and fv["nasal"] == "-"
        and fv["lateral"] != "+"
        and fv["voice"] == "+"
    ):
        return False
    return fv["coronal"] == "+" or fv["vibrant"] in ("+", "-")


def _is_rhotic_trill_or_tap(sym: str) -> bool:
    """Return True for trills (r, ʀ, ʙ) and rhotic taps/flaps (ɾ, ɽ), excluding laterals (l) & approximants (ɹ)."""
    fv = _fast_fv(sym)
    return (
        fv["syllabic"] == "-"
        and fv["sonorant"] == "+"
        and fv["consonantal"] == "+"
        and fv["lateral"] != "+"
        and fv["vibrant"] in ("+", "-")
    )


def _pred_is_voiced_consonant(pred: Mapping[str, str] | None) -> bool:
    if not pred:
        return False
    return pred.get("syllabic") == "-" and pred.get("voice") == "+"


def _pred_is_voiceless_consonant(pred: Mapping[str, str] | None) -> bool:
    if not pred or pred.get("syllabic") != "-":
        return False
    if pred.get("voice") == "-":
        return True
    return pred.get("spread_glottis") == "+" and pred.get("voice") != "+"


def _pred_is_voiced_or_nasal_consonant(pred: Mapping[str, str] | None) -> bool:
    if not pred or pred.get("syllabic") != "-":
        return False
    if pred.get("voice") == "-":
        return False
    return pred.get("voice") == "+" or pred.get("nasal") == "+"


def _pred_is_consonant_context(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` is a non-boundary consonant context predicate."""
    return bool(pred) and pred.get("syllabic") == "-" and pred.get("_boundary") != "#"


def _tighten_consonant_voicing_context_predicates(
    left_p: dict[str, FeatureValue],
    right_p: dict[str, FeatureValue],
    *,
    voice_delta: Literal["+", "-"],
) -> tuple[dict[str, FeatureValue], dict[str, FeatureValue]]:
    """Tighten bare / voice-unspecified adjacent consonant contexts on consonant voicing/devoicing rules.

    - Consonant voicing (``voice_delta == "+"``): bare consonant context ``{"syllabic": "-"}``
      (or any non-nasal consonant predicate lacking explicit ``"voice"``) tightens by adding
      ``"voice": "+"`` (e.g. ``{"syllabic": "-", "voice": "+"}`` -> ``[-syllabic, +voice]``),
      preventing anti-assimilatory voicing adjacent to voiceless obstruents (``k - k > g - k``).
    - Consonant devoicing (``voice_delta == "-"``): bare consonant context ``{"syllabic": "-"}``
      (or any non-sonorant/non-nasal consonant predicate lacking explicit ``"voice"``/``"spread_glottis"``)
      tightens by adding ``"voice": "-"`` (e.g. ``{"syllabic": "-", "voice": "-"}`` -> ``[-syllabic, -voice]``),
      preventing anti-assimilatory devoicing adjacent to voiced sonorants/glides (``d w > t w``).
    - Leaves non-consonant contexts (``V _ V``, ``_ #``, ``@coda``, ``# _``) untouched.
    """
    out_l = dict(left_p)
    out_r = dict(right_p)
    for pred in (out_l, out_r):
        if not pred or pred.get("syllabic") != "-":
            continue
        if "voice" in pred:
            continue
        if voice_delta == "+":
            if pred.get("nasal") != "+":
                pred["voice"] = "+"
        else:
            if (
                pred.get("nasal") != "+"
                and pred.get("sonorant") != "+"
                and pred.get("spread_glottis") != "+"
            ):
                pred["voice"] = "-"
    return out_l, out_r


def _is_valid_consonant_voicing_context(
    adj_left: Mapping[str, str],
    adj_right: Mapping[str, str],
) -> bool:
    """Validate adjacent consonant triggers for consonant voicing (``voice: '-' -> '+'``).

    Every adjacent consonant context (left or right) MUST require voicing (``[+voice]``
    or non-voiceless ``[+nasal]``); bare ``$CONSONANT`` (``{"syllabic": "-"}``) and
    explicit ``[-voice]`` consonant triggers are rejected as anti-assimilatory.
    """
    for ctx in (adj_left, adj_right):
        if _pred_is_consonant_context(ctx) and not _pred_is_voiced_or_nasal_consonant(ctx):
            return False
    return True


def _is_valid_consonant_devoicing_context(
    adj_left: Mapping[str, str],
    adj_right: Mapping[str, str],
) -> bool:
    """Validate adjacent consonant triggers for consonant devoicing (``voice: '+' -> '-'``).

    Every adjacent consonant context (left or right) MUST require voicelessness (``[-voice]``
    or non-voiced ``[+spread_glottis]``); bare ``$CONSONANT`` (``{"syllabic": "-"}``) and
    anti-assimilatory ``[+voice]`` / nasal / sonorant consonant triggers are rejected.
    Word-final (``_ #``), coda (``@coda``), word-initial (``# _``), and unconditioned devoicing
    carry no adjacent consonant predicate and remain completely untouched.
    """
    for ctx in (adj_left, adj_right):
        if _pred_is_consonant_context(ctx) and not _pred_is_voiceless_consonant(ctx):
            return False
    return True


def _pred_is_generic_consonant(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` is a bare generic ``$CONSONANT`` context without place/manner triggers."""
    if not pred or pred.get("syllabic") != "-":
        return False
    return all(k in ("syllabic", "consonantal") for k in pred)


def _pred_is_place_specific_consonant(pred: Mapping[str, str] | None) -> bool:
    """Return True iff ``pred`` specifies a place-bearing or nasal consonant trigger."""
    if not pred or pred.get("syllabic") != "-":
        return False
    return any(
        pred.get(k) in ("+", "-")
        for k in ("labial", "round", "coronal", "anterior", "dorsal", "pharyngeal", "back", "high", "low", "nasal")
    )


def _is_anti_assimilatory_before_front_vowel(
    src: str,
    dst: str,
    *,
    is_iv: bool = False,
) -> bool:
    """Return True iff consonant ``src > dst`` before a front vowel is anti-assimilatory (`#277 Q2`).

    Uses an anti-assimilation blacklist (rather than a narrow palatalization whitelist) so genuine
    Finnish ``t > s / _ i`` assibilation, ``dʒ > ʒ / _ i`` deaffrication, and ``V _ i`` lenition
    remain allowed, while hard-banning:
    - devoicing (``dʒ > tʃ``, ``g > ts``) and non-intervocalic voicing (``f > v / _ front``),
    - debuccalization to laryngeals (``ʂ > h``, ``s > h``, ``k > ʔ``),
    - labialization (``k > kʷ``),
    - depalatalization (``ɲ > n``, ``ʎ > l``, ``ʃ > s``, ``ʒ > z``, ``tʃ > ts``, ``kʲ > k``),
    - backing (``k > q``, ``t > ʈ``, ``s > ʂ``), and
    - obstruent fortition (``[+continuant] > [-continuant]``).
    """
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    if fv_s["syllabic"] != "-" or fv_d["syllabic"] != "-":
        return False
    # 1. Ban devoicing everywhere before front vowel; ban voicing unless intervocalic V _ i.
    if fv_s["voice"] == "+" and fv_d["voice"] == "-":
        return True
    if fv_s["voice"] == "-" and fv_d["voice"] == "+" and not is_iv:
        return True
    # 2. Ban debuccalization to laryngeals (ʂ>h, s>h, k>ʔ / _ front) and labialization.
    if dst in ("h", "ɦ", "ʔ"):
        return True
    if "ʷ" in dst and "ʷ" not in src:
        return True
    # 3. Ban depalatalization (ʃ>s, ʒ>z, tʃ>ts, dʒ>dz, ʂ>s, ɕ>s, ɲ>n, ʎ>l, kʲ>k,
    #    and palatal glide j/ɥ > coronal rhotic before front vowels: Iter-19 SP-19.4a).
    if fv_s["coronal"] == "+" and fv_s["anterior"] == "-" and fv_d["anterior"] == "+":
        return True
    if src in ("j", "ɥ") and _is_coronal_rhotic(dst):
        return True
    if src in ("ɲ", "ʎ", "c", "cʰ", "ɟ", "ç", "ʝ") and dst in (
        "n", "n̪", "ɳ", "l", "l̪", "ɭ", "t", "t̪", "ʈ", "d", "d̪", "ɖ", "s", "z", "k", "g", "x", "ɣ", "ŋ"
    ):
        return True
    if "ʲ" in src and "ʲ" not in dst and dst not in (
        "c", "cʰ", "ɟ", "ɲ", "ʎ", "ç", "ʝ", "tʃ", "tʃʰ", "dʒ", "tɕ", "tɕʰ", "dʑ",
        "ts", "tsʰ", "dz", "ʃ", "ʒ", "ɕ", "ʑ", "s", "z", "j",
    ):
        return True
    # 4. Ban backing (k>q, t>ʈ, s>ʂ, front/coronal -> back velar/uvular) and retroflexion
    #    before a FOLLOWING front vowel (`_ [-back]`; preceding RUKI `s > ʂ / i _` is unaffected).
    if fv_s["back"] != "+" and fv_d["back"] == "+" and "ʲ" not in dst:
        return True
    if fv_s["dorsal"] == "+" and fv_s["high"] == "+" and fv_d["dorsal"] == "+" and fv_d["high"] == "-":
        return True
    src_is_retroflex = (
        fv_s["coronal"] == "+" and fv_s["anterior"] == "-" and fv_s["distributed"] == "-"
    )
    dst_is_retroflex = (
        fv_d["coronal"] == "+" and fv_d["anterior"] == "-" and fv_d["distributed"] == "-"
    )
    if not src_is_retroflex and dst_is_retroflex:
        return True
    # 5. Ban obstruent fortition ([+continuant] > [-continuant]) before front vowel.
    if (
        fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "-"
    ):
        return True
    # 6. Ban non-palatal stop spirantization ({p, k} > {ɸ, f, x, ɣ}) specifically conditioned
    #    on `_ $FRONT_VOWEL` (outside intervocalic V _ i lenition), while keeping coronal
    #    assibilation (t > ts / s / tʃ / ʃ) and palatal spirantization (k > ç) legal (#286 RCA.5).
    if (
        not is_iv
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "+"
        and fv_d["coronal"] != "+"
        and fv_d["back"] != "-"
        and "ʲ" not in dst
    ):
        return True
    # 7. Iter-16 SP-16.4 (4b): Ban coronal sibilant fricative -> non-strident dental/coronal
    #    ({s, z} > {θ, ð}) specifically conditioned on `_ $FRONT_VOWEL` outside intervocalic
    #    `V _ V`, while preserving Castilian affricate `ts/dz > θ/ð`, unconditioned ceceo `s > θ`,
    #    and intervocalic `V _ i` lenition.
    if (
        not is_iv
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "+"
        and fv_s["coronal"] == "+"
        and fv_s["strident"] == "+"
        and fv_d["coronal"] == "+"
        and fv_d["strident"] != "+"
    ):
        return True
    return False


def is_articulatory_step_plausible(
    src: str,
    dst: str,
    *,
    left_ctx: Mapping[str, str] | Sequence[Mapping[str, str]] | None = None,
    right_ctx: Mapping[str, str] | Sequence[Mapping[str, str]] | None = None,
    syllable_pos: SyllablePosition = "any",
    stress_cond: str | None = None,
    operation: RuleOperation | str = RuleOperation.SUBSTITUTE,
    inventory_segments: Iterable[str] | None = None,
    allow_series_breathy: bool = False,
) -> bool:
    """Universal Iteration-3 articulatory pathway validator enforced on every ``(src, dst)`` pair.

    Enforced across Diachronica draws, template shifts, lifted class shifts, recipient areal
    adaptations, and Martinet ``_push`` escapes.
    """
    s_can = _fast_canon(src)
    d_can = _fast_canon(dst)
    if s_can == d_can:
        return True
    if not (is_known_bipa_segment(s_can) and is_known_bipa_segment(d_can)):
        return False

    op_val = operation if isinstance(operation, RuleOperation) else RuleOperation(str(operation).lower())
    lp, lps = _normalize_ctx_preds(left_ctx)
    rp, rps = _normalize_ctx_preds(right_ctx)

    # Effective stress condition combining syllable_pos and explicit stress_cond.
    eff_pos: SyllablePosition = syllable_pos
    if eff_pos == "any" and stress_cond in ("stressed", "unstressed"):
        eff_pos = stress_cond  # type: ignore[assignment]
    is_stressed = eff_pos == "stressed" or stress_cond == "stressed"
    is_unstressed = eff_pos == "unstressed" or stress_cond == "unstressed"

    if is_disallowed_exotic_synthesis(s_can, d_can):
        return False
    # Hard-ban synthesizing exotic modified laryngeals (ʔʷ, ʔː, hː, ɦː) or long schwa əː (B2.3).
    if d_can in _EXOTIC_MODIFIED_LARYNGEALS or d_can == "əː":
        return False
    if _is_phonetically_absurd_transition(
        s_can,
        d_can,
        left_pred=lp,
        right_pred=rp,
        left_preds=lps,
        right_preds=rps,
        syl_pos=eff_pos,
        inventory_segments=inventory_segments,
    ):
        return False

    fv_s = _fast_fv(s_can)
    fv_d = _fast_fv(d_can)

    adj_left: Mapping[str, str] = lps[-1] if lps else lp
    adj_right: Mapping[str, str] = rps[0] if rps else rp
    is_uncond = (
        not lp
        and not rp
        and not lps
        and not rps
        and eff_pos == "any"
        and stress_cond is None
    )
    is_post_nasal = bool(adj_left and adj_left.get("nasal") == "+")
    is_word_initial = _is_word_initial_ctx(eff_pos, lps)
    is_wf_or_coda = _is_word_final_or_coda_ctx(eff_pos, rps)
    is_iv = _is_intervocalic_ctx(eff_pos, lp, rp, lps, rps)
    is_post_voc = _pred_is_vowel_any(adj_left)
    is_front_trigger = _pred_is_front_or_palatal_trigger(adj_right) or _pred_is_front_or_palatal_trigger(adj_left)
    is_round_or_labial_trigger = _pred_has_round_or_labial(adj_right) or _pred_has_round_or_labial(adj_left)

    # 0a. Hard-ban 1-step ejective -> voiced continuant (kʼʲ > ɣʲ, kʼ > ɣ, tsʼ > z; 2-dim jump; #277 Q2).
    #     Allow glottalic-theory plain ejective -> voiced stop (kʼ > g, kʼ > ɠ) at low weight!
    if (
        fv_s["syllabic"] == "-"
        and fv_s["airstream"] == "+"
        and fv_s["voice"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["voice"] == "+"
    ):
        if fv_d["continuant"] == "+" or fv_d["delayed_release"] != fv_s["delayed_release"]:
            return False

    # 0b. Front-vowel (`_ $FRONT_VOWEL`) anti-assimilation blacklist (#277 Q2 / B2.1):
    #     - Vowels: ban adding [+round] (unless trigger is round), backing, and lowering.
    #     - Consonants: ban devoicing, non-IV voicing, depalatalization, debuccalization, backing, fortition
    #       (keeping Finnish ti>si assibilation, dʒ>ʒ deaffrication, and V_i lenition legal!).
    if _pred_is_front_vowel(adj_right):
        if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+":
            if adj_right.get("round") != "+" and fv_s["round"] != "+" and fv_d["round"] == "+":
                return False
            h_s, b_s = _vowel_space_coords(s_can)
            h_d, b_d = _vowel_space_coords(d_can)
            if b_d > b_s or (fv_s["back"] != "+" and fv_d["back"] == "+"):
                return False
            if h_d < h_s or (fv_s["low"] == "-" and fv_d["low"] == "+"):
                return False
        elif fv_s["syllabic"] == "-" and fv_d["syllabic"] == "-":
            if _is_anti_assimilatory_before_front_vowel(s_can, d_can, is_iv=is_iv):
                return False

    # 0c. Vowel context directionality (#277 Q2 / B2.2):
    #     - `# _` vowels: ban backness/rounding flips (allowing height raising/reduction like #e > #i).
    #     - Ban abrupt single-step ə > u without a round/labial trigger.
    #     - Ban front<->back or round<->unround polarity flips on generic `_ $CONSONANT` / `$CONSONANT _`.
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+":
        if is_word_initial and (fv_s["back"] != fv_d["back"] or fv_s["round"] != fv_d["round"]):
            return False
        if s_can in ("ə", "əː") and d_can in ("u", "uː") and not is_round_or_labial_trigger:
            return False
        if fv_s["back"] != fv_d["back"] or fv_s["round"] != fv_d["round"]:
            generic_c_ctx = _pred_is_generic_consonant(adj_right) or _pred_is_generic_consonant(adj_left)
            has_specific_trigger = (
                _pred_is_place_specific_consonant(adj_right)
                or _pred_is_place_specific_consonant(adj_left)
                or _pred_specifies_vowel_quality(adj_right)
                or _pred_specifies_vowel_quality(adj_left)
                or any(_pred_specifies_vowel_quality(p) for p in rps)
                or any(_pred_specifies_vowel_quality(p) for p in lps)
            )
            if generic_c_ctx and not has_specific_trigger:
                return False

    # 0d. Intervocalic (`V _ V`) fortition & `+spread_glottis` / `+breathy` ban (B2.2):
    #     - Ban ALL obstruent fortition ([+continuant] > [-continuant], e.g. ɸ > pʰ / V_V)
    #     - Ban laryngeal -> oral fortition (h > x / V_V, ɦ > ɣ / V_V, ʔ > k / V_V)
    #     - Ban +spread_glottis / +breathy creation ({b,d,g} > {bʰ,dʰ,gʰ} / V_V)
    if is_iv and fv_s["syllabic"] == "-" and fv_d["syllabic"] == "-":
        if (
            fv_s["sonorant"] == "-"
            and fv_s["continuant"] == "+"
            and fv_d["sonorant"] == "-"
            and fv_d["continuant"] == "-"
        ):
            return False
        if fv_s["consonantal"] == "-" and fv_s["sonorant"] == "-" and fv_d["consonantal"] == "+":
            return False
        if fv_d["consonantal"] == "+" and (
            (fv_s["spread_glottis"] != "+" and fv_d["spread_glottis"] == "+")
            or (fv_s["breathy"] != "+" and fv_d["breathy"] == "+")
        ):
            return False

    # 0e. Iter-16 SP-16.3: Block coda and preconsonantal stop/affricate post-aspiration
    #     (`t > tʰ / _ $CONSONANT`, `t > tʰ / _ #`), keeping `# _`, `@onset`, `@stressed`,
    #     unconditioned series shifts, `_ V`, `_ h`, `# t r > # tʰ r`, and `COALESCE t + h > tʰ` legal.
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_d["continuant"] == "-"
        and fv_s["spread_glottis"] != "+"
        and fv_d["spread_glottis"] == "+"
    ):
        if is_wf_or_coda:
            return False
        if bool(adj_right) and adj_right.get("syllabic") == "-":
            right_is_sg = adj_right.get("spread_glottis") == "+"
            is_onset_sonorant_cluster = (
                (is_word_initial or eff_pos == "onset")
                and adj_right.get("sonorant") == "+"
            )
            if not (right_is_sg or is_onset_sonorant_cluster):
                return False

    # 1. Ban sibilant stopping / affrication (s > t/ts, ʃ > ʈ/tʃ, z > d/dz) EVERYWHERE except post-nasal (N _).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "+"
        and fv_s["coronal"] == "+"
        and fv_s["strident"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "-"
    ):
        if not is_post_nasal:
            return False

    # 2. Ban word-initial fricative-to-stop hardening ({f, s, x, ɸ, ʃ, χ, ...} > {p, t, k, ...} / # _).
    if (
        is_word_initial
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "-"
        and fv_d["delayed_release"] == "-"
    ):
        return False

    # 3. Ban spontaneous +lateral synthesis on stops/fricatives/nasals (single-slot t>tɬ, s>ɬ, z>ɮ, sʼ>ɬʼ, ʈ>l, n>l).
    #    Keep 2-slot COALESCE (s + l > ɬ) legal; restrict single-slot lateralization to r/ɾ/d > l
    #    (with d > l allowed ONLY in lenition/intervocalic/coda environments).
    if op_val is not RuleOperation.COALESCE and fv_s["lateral"] != "+" and fv_d["lateral"] == "+":
        if s_can not in ("r", "ɾ", "ɽ", "ɹ", "ɻ", "d", "d̪", "ɖ") or d_can not in ("l", "ɭ", "ʎ", "ɺ"):
            return False
        if s_can in ("d", "d̪", "ɖ") and not (is_iv or is_wf_or_coda or is_post_voc):
            return False

    # 4. Dorsal -> coronal sibilant/affricate (k>ts/tʃ/s/ʃ, g>dz/dʒ/z/ʒ, x>ʃ, ɣ>ʒ):
    #    STRICTLY requires a front/palatal trigger (already-palatal c>tʃ, ɟ>dʒ remain exempt).
    src_already_palatal = (
        "ʲ" in s_can
        or s_can in ("c", "ɟ", "ɲ", "ç", "ʝ", "ʎ")
        or (fv_s["dorsal"] == "+" and fv_s["back"] in ("-", "0") and fv_s["high"] == "+")
    )
    if (
        fv_s["syllabic"] == "-"
        and fv_s["dorsal"] == "+"
        and not src_already_palatal
        and fv_d["coronal"] == "+"
        and (fv_d["strident"] == "+" or fv_d["delayed_release"] == "+")
    ):
        if not is_front_trigger:
            return False

    # 4b. Iter-16 SP-16.2: Non-palatalized labial obstruent -> coronal strident/affricate/[-anterior]
    #     obstruent (e.g. `p > ʃ / _ #`) STRICTLY requires a FOLLOWING front/palatal trigger
    #     (`_pred_is_front_or_palatal_trigger(adj_right)`, never a left trigger). Keeps Tswana/Romanian
    #     `p > tʃ / _ i`, palatalized `pʲ > tʃ / ʃ`, `COALESCE p + j > tʃ / ʃ`, coda `-p > -t`, `pt > tt`,
    #     and `f > θ` untouched.
    if (
        op_val is not RuleOperation.COALESCE
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["labial"] == "+"
        and fv_s["coronal"] != "+"
        and "ʲ" not in s_can
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["coronal"] == "+"
        and fv_d["labial"] != "+"
        and (
            fv_d["strident"] == "+"
            or fv_d["delayed_release"] == "+"
            or fv_d["anterior"] == "-"
        )
    ):
        if not _pred_is_front_or_palatal_trigger(adj_right):
            return False

    # Also enforce front/palatal trigger on all palatalization jumps
    # (exempting voiced velar/palatal spirant or liquid vocalization ɣ/ʝ/l > j in lenition/coda V_V or @coda).
    is_voiced_spirant_j_vocalization = (
        s_can in ("ɣ", "ʝ", "l", "l̪", "ɭ") and d_can == "j" and (is_iv or is_wf_or_coda)
    )
    if _is_palatalization_jump(s_can, d_can) and not is_front_trigger and not is_voiced_spirant_j_vocalization:
        return False

    # 5. Consonant -> glide (j, w, ɥ, ɰ) pathway validator:
    if (
        fv_s["syllabic"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "-"
        and fv_d["sonorant"] == "+"
    ):
        # Never create geminate/long glides (-wː, -jː, #ww-, #jj-).
        if fv_d["long"] == "+":
            return False
        # Hard-ban laryngeal -> glide (h>j, ʔ>j, h>w, ʔ>w) and voiceless obstruent -> glide
        # (f>j, s>j, p>w, k>j, ...), exempting labialized xʷ/χʷ > w in lenition/coda.
        if fv_s["consonantal"] == "-" and fv_s["sonorant"] == "-":
            return False
        if fv_s["sonorant"] == "-" and fv_s["voice"] == "-":
            is_labvel_spir_vocalization = (
                fv_s["continuant"] == "+"
                and fv_s["dorsal"] == "+"
                and fv_s["round"] == "+"
                and d_can == "w"
                and (is_iv or is_wf_or_coda)
            )
            if not is_labvel_spir_vocalization:
                return False
        # Voiced oral stop/fricative -> glide (b/β/v > w, g/ɣ/ɟ/ʝ > j) ONLY in lenition/coda (V_V or @coda),
        # NEVER unconditioned or word-initially, and place-compatible!
        if fv_s["sonorant"] == "-" and fv_s["voice"] == "+":
            if not (is_iv or is_wf_or_coda):
                return False
            if d_can in ("w", "ɥ") and not (fv_s["labial"] == "+" or fv_s["round"] == "+"):
                return False
            if d_can in ("j", "ɰ") and not (fv_s["dorsal"] == "+" or (fv_s["coronal"] == "+" and fv_s["anterior"] == "-")):
                return False
        # Liquid vocalization (l > j/w) allowed ONLY in lenition/coda (except ʎ > j yeísmo).
        if fv_s["sonorant"] == "+" and fv_s["consonantal"] == "+":
            if not (s_can == "ʎ" and d_can == "j"):
                if not (is_iv or is_wf_or_coda):
                    return False

    # 6. Non-labialized dorsal -> labial (gʰ>f, kʰ>f, g>v, k>f):
    #    Only labialized kʷ/gʷ/gʷʰ or θ>f or dorsal fricative x/ɣ > f/v / _ [+round] can yield labials.
    if (
        fv_s["syllabic"] == "-"
        and fv_s["dorsal"] == "+"
        and fv_s["labial"] != "+"
        and fv_s["round"] != "+"
        and fv_d["labial"] == "+"
    ):
        is_round_dorsal_fric = (
            fv_s["continuant"] == "+"
            and fv_d["continuant"] == "+"
            and is_round_or_labial_trigger
        )
        if not is_round_dorsal_fric:
            return False

    # 7. Glide constraints (#277 Q2 / B2.3):
    #    - Hard-ban w > ʔ, j > ʔ, w > h, and non-initial j > h (allowing Greek #j > #h at low weight).
    #    - Restrict glide -> obstruent fortition strictly to `# _`, `V _ V` for `w > v/β` and
    #      `j > ʝ/dʒ` (Italian maggiore, low weight), and post-labial `C[+labial] _` for `j > dʒ/ʝ/ʒ/tʃ`;
    #      hard-ban coda `-j > -dʒ` / `-w > -v` and unconditioned `sylpos="any"` `j > dʒ`.
    if (
        fv_s["syllabic"] == "-"
        and fv_s["consonantal"] == "-"
        and fv_s["sonorant"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
    ):
        if fv_d["consonantal"] == "-":
            # Only word-initial j > h (#j > #h, Greek *y- > h-) is allowed; ban w>ʔ, j>ʔ, w>h, non-init j>h.
            if not (s_can == "j" and d_can == "h" and is_word_initial):
                return False
        else:
            if is_wf_or_coda:
                return False
            is_wv_intervoc = is_iv and s_can == "w" and d_can in ("v", "β") and not is_front_trigger
            is_j_intervoc = is_iv and s_can == "j" and d_can in ("ʝ", "dʒ")
            is_post_labial_j = (
                s_can == "j"
                and d_can in ("dʒ", "ʝ", "ʒ", "tʃ")
                and bool(adj_left and adj_left.get("syllabic") == "-" and adj_left.get("labial") == "+")
            )
            if not (is_word_initial or is_wv_intervoc or is_j_intervoc or is_post_labial_j):
                return False

    # 7b. Sonorant devoicing ({l, r, m, n, ...} > {l̥, r̥, m̥, n̥, ...}) strictly requires an adjacent
    #     [-voice] / [+spread_glottis] consonant trigger OR word-final pausal `_ #` (#277 Q2 / B2.3).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "+"
        and fv_s["voice"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "+"
        and fv_d["voice"] == "-"
    ):
        has_voiceless_or_asp_ctx = any(
            bool(ctx)
            and ctx.get("syllabic") == "-"
            and (ctx.get("voice") == "-" or ctx.get("spread_glottis") == "+")
            for ctx in (adj_left, adj_right)
        )
        is_pausal_wf = eff_pos == "word_final" or (bool(rps) and rps[0].get("_boundary") == "#")
        if not (has_voiceless_or_asp_ctx or is_pausal_wf):
            return False

    # 7c. Single-place voiced-stop breathy/aspirated genesis (b > bʰ, d > dʰ, g > gʰ, b > b̤)
    #     banned unless inventory already possesses >= 1 aspirated/breathy stop OR rule is a
    #     whole-series (>= 2 distinct places) Armenian-style shift (`allow_series_breathy=True`; #277 Q2).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["voice"] == "+"
        and (
            (fv_s["spread_glottis"] != "+" and fv_d["spread_glottis"] == "+")
            or (fv_s["breathy"] != "+" and fv_d["breathy"] == "+")
        )
    ):
        if not allow_series_breathy:
            has_existing_asp_or_breathy_stop = inventory_segments is not None and any(
                is_known_bipa_segment(x)
                and _is_oral_plosive(_fast_canon(x))
                and (
                    _fast_fv(_fast_canon(x))["spread_glottis"] == "+"
                    or _fast_fv(_fast_canon(x))["breathy"] == "+"
                )
                for x in inventory_segments
            )
            if not has_existing_asp_or_breathy_stop:
                return False

    # 7d. Iter-11 SP-A1: Reject oral-consonant -> voiceless nasal ([-nasal] -> [+nasal, -voice],
    #     e.g. t > n̥, ts > n̥, tʃ > ɳ̥) unless the conditioning trigger is explicitly a voiceless nasal
    #     ([+nasal, -voice]). Existing nasal devoicing ([+nasal, +voice] -> [+nasal, -voice],
    #     e.g. m > m̥ / _ #) stays 100% legal! Also reject laryngeal/pharyngeal -> oral nasal stop.
    if (
        fv_s["syllabic"] == "-"
        and fv_s["nasal"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_d["nasal"] == "+"
    ):
        if (
            s_can in _CONSONANT_NASAL_LARYNGEAL_BLOCKLIST
            or (fv_s["consonantal"] == "-" and fv_s["sonorant"] == "-")
            or fv_s["pharyngeal"] == "+"
        ):
            return False
        if fv_d["voice"] == "-":
            has_voiceless_nasal_trigger = any(
                bool(ctx)
                and ctx.get("syllabic") == "-"
                and ctx.get("nasal") == "+"
                and ctx.get("voice") == "-"
                for ctx in (adj_left, adj_right)
            )
            if not has_voiceless_nasal_trigger:
                return False

    # 8. Spontaneous ejection (C[-cg] > Cʼ) & implosive-to-ejective devoicing (ɓ > pʼ, ɗ > tʼ).
    if fv_d["airstream"] == "+" and fv_d["voice"] == "-":
        if not (fv_s["airstream"] == "+" and fv_s["voice"] == "-"):
            return False

    # 9. Consonant & obstruent voicing pathway validator (Iter-10 Bug 2):
    #    - Any adjacent consonant trigger (left OR right) on consonant voicing MUST be [+voice]
    #      or non-voiceless [+nasal]; ban bare `$CONSONANT` (`k > g / _ $CONSONANT`) and
    #      anti-assimilatory `[-voice]` consonant triggers on either side.
    #    - Ban vowel-quality-conditioned obstruent voicing ({f,s,θ}>{v,z,ð}/_$FRONT_VOWEL),
    #      prevocalic-only voicing, and unconditioned single-stop voicing without voiced stops.
    if (
        fv_s["syllabic"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_s["voice"] == "-"
        and fv_d["voice"] == "+"
    ):
        if not _is_valid_consonant_voicing_context(adj_left, adj_right):
            return False
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["voice"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["voice"] == "+"
    ):
        is_verner = bool(adj_left and adj_left.get("_stressed") == "-")
        has_valid_voice_trigger = (
            is_iv
            or is_post_nasal
            or is_verner
            or _pred_is_voiced_or_nasal_consonant(adj_left)
            or _pred_is_voiced_or_nasal_consonant(adj_right)
        )
        if not has_valid_voice_trigger:
            if is_stressed and not (adj_left or adj_right):
                return False
            if _pred_specifies_vowel_quality(adj_right) or _pred_specifies_vowel_quality(adj_left):
                return False
            if (adj_right and adj_right.get("syllabic") == "+" and not adj_left):
                return False
            if is_uncond and _is_oral_plosive(s_can) and _is_oral_plosive(d_can) and fv_s["airstream"] != "+":
                if inventory_segments is None or not any(
                    _is_oral_plosive(x) and _fast_fv(x)["voice"] == "+"
                    for x in inventory_segments
                    if is_known_bipa_segment(x)
                ):
                    return False

    # 10. Spontaneous unconditioned single-vowel lengthening (o > oː, y > yː without stress/coda/compensatory).
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "+"
        and fv_s["long"] == "-"
        and fv_d["syllabic"] == "+"
        and fv_d["long"] == "+"
        and is_uncond
    ):
        return False

    # 11. Spontaneous unrounded -> rounded vowel under @unstressed without labial/round trigger (e > o / @unstressed).
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "+"
        and fv_s["round"] == "-"
        and fv_d["syllabic"] == "+"
        and fv_d["round"] == "+"
        and is_unstressed
        and not is_round_or_labial_trigger
    ):
        return False

    # 11b. Iter-6 B1.3: Ban [+back] vowel fronting to marked front rounded [-back, +round]
    #      (y, ø, œ, ʏ) when conditioned SOLELY on @unstressed (e.g. ɔ > y / @unstressed),
    #      keeping unconditioned u > y, @stressed u > y, and umlaut/harmony fronting 100% open.
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "+"
        and fv_d["syllabic"] == "+"
        and fv_s["back"] == "+"
        and fv_d["back"] == "-"
        and fv_d["round"] == "+"
        and is_unstressed
        and not (lp or rp or lps or rps)
    ):
        return False

    # 11c. Iter-7 SP4.1: Ban long-vowel fronting (`back: '+'/'0' -> '-'`, e.g. {aː, ɯː} > {æː, iː})
    #      when `@unstressed` is the SOLE conditioning context AND output remains `+long`;
    #      triggered umlaut/harmony (`_ C i`, `_ i`) and shortening reductions (`aː > æ / ə`) stay open!
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "+"
        and fv_d["syllabic"] == "+"
        and fv_s["back"] != "-"
        and fv_d["back"] == "-"
        and fv_d["long"] == "+"
        and is_unstressed
        and not (lp or rp or lps or rps)
    ):
        return False

    # 11d. Iter-11 SP-A2 + Iter-16 SP-16.4 (4a): Ban consonant fortition (`[-syllabic, +sonorant] -> [-sonorant]`,
    #      `[-syllabic, +continuant] -> [-continuant]`, and strident genesis `[-strident] -> [+strident]`,
    #      e.g. `r > d`, `j > dʒ`, `ð > d`, `β > b`, `β > v`) when `@unstressed` is the SOLE conditioning
    #      environment (no left/right segmental trigger and no word/syllable edge `#` / `@onset` / `@coda`).
    #      Keep Verner `s > z` / `θ > ð`, triggered fortition (`N _`), unconditioned/`#_`/`@stressed` `β > v`,
    #      and coda/final devoicing 100% legal!
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "-"
        and fv_d["syllabic"] == "-"
        and (
            (fv_s["sonorant"] == "+" and fv_d["sonorant"] == "-")
            or (fv_s["continuant"] == "+" and fv_d["continuant"] == "-")
            or (fv_s["strident"] != "+" and fv_d["strident"] == "+")
        )
        and eff_pos == "unstressed"
        and not (lp or rp or lps or rps)
    ):
        return False

    # 11e. Iter-18 SP-18.5a + Iter-19 SP-19.3b: Block stressed schwa reduction (`V(≠ə) > ə / @stressed`)
    #      and bare `@stressed` low/peripheral centralization (`a > ɘ/ɤ/ʌ/ɜ`, `ɑ̃ > ɤ̃`, `e > ɘ`, `o > ɘ`),
    #      keeping `@unstressed` reduction `V > ə`, `@stressed` fortition `ə > a/e/ʌ`, `ɛ > e`,
    #      `ʊ > ʌ`, `ɯ > ɤ`, `ɨ > ɘ`, `a > e`, `a > o`, unconditioned lax `ɪ/ʊ > ə`, and
    #      conditioned `a > ɨ / _ N` open.
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+" and is_stressed:
        if s_can not in ("ə", "əː") and d_can in ("ə", "əː"):
            return False
        if (
            not (lp or rp or lps or rps)
            and fv_d["high"] == "-"
            and fv_d["low"] == "-"
            and fv_d["round"] == "-"
            and fv_d["back"] != "-"
            and (
                fv_s["low"] == "+"
                or (
                    fv_d["back"] == "0"
                    and (fv_s["back"] == "-" or fv_s["round"] == "+")
                )
            )
        ):
            return False

    # 11f. Iter-19 SP-19.2b: Ban bare `@stressed` plain non-aspirated oral stop lenition /
    #      spirantization (`k > x`, `g > ɣ`, `b > β`, `d > ɾ`, `ɢ > ɣ`), keeping `t > tʰ`,
    #      `t > ts`, `kʰ > x`, `ts > s`, `r > d`, `ð > d`, and `V _ V` lenition open.
    if (
        op_val is RuleOperation.SUBSTITUTE
        and eff_pos == "stressed"
        and not (lp or rp or lps or rps)
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["delayed_release"] != "+"
        and fv_s["spread_glottis"] != "+"
        and fv_d["syllabic"] == "-"
        and (
            fv_d["sonorant"] == "+"
            or (fv_d["continuant"] == "+" and fv_d["delayed_release"] != "+")
        )
    ):
        return False

    # 12. Ban w > b/p before front vowels (and non-initial w > b/p), w > β/v before front, and #ŋ > ʎ/l.
    if s_can == "w" and d_can in ("b", "p"):
        if is_front_trigger or not is_word_initial:
            return False
    if s_can == "w" and d_can in ("β", "v") and is_front_trigger:
        return False
    if s_can == "ŋ" and fv_d["lateral"] == "+":
        return False

    # --- Iteration-5 RCA: Single-Step Articulatory Axis Discipline & Trigger-Feature Coherence (#286) ---
    # 13. Vowel simultaneous `back: '-' -> '+'` AND `round: '-' -> '+'` (i > u, e > o) banned without
    #     an adjacent [+round] or [+back] trigger; strictly tests `src_back == '-'` so central low
    #     /a, aː/ (`back == '0'`) rounding to o / ɔ / ɒ / ɔː stays 100% legal (#286 RCA.1).
    if (
        fv_s["syllabic"] == "+"
        and fv_d["syllabic"] == "+"
        and fv_s["back"] == "-"
        and fv_d["back"] == "+"
        and fv_s["round"] == "-"
        and fv_d["round"] == "+"
    ):
        if not (_pred_has_round_or_back(adj_left) or _pred_has_round_or_back(adj_right)):
            return False

    # 13b. Iter-9 Fix 3: Assimilatory vowel rounding (`round: '-' -> '+'` on `[+syllabic]`)
    #      conditioned on a non-syllabic context trigger requires `[+round]` on glide triggers
    #      (`w, ɥ`, never unrounded `$GLIDE` or `j`!) and `[+round]` or `[+labial]` on consonant
    #      triggers (keeping rounded vowels / `_ C u` umlaut and low-vowel `a > õ / _ N` legal).
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "+"
        and fv_d["syllabic"] == "+"
        and fv_s["round"] == "-"
        and fv_d["round"] == "+"
    ):
        is_low_nasal_backing = (
            fv_s["low"] == "+"
            and fv_s["nasal"] == "-"
            and fv_d["nasal"] == "+"
            and (
                (bool(adj_left) and adj_left.get("nasal") == "+")
                or (bool(adj_right) and adj_right.get("nasal") == "+")
            )
        )
        if not _is_valid_vowel_rounding_non_syllabic_context(
            adj_left,
            adj_right,
            lps,
            rps,
            is_low_nasal_backing=is_low_nasal_backing,
        ):
            return False

    # 14. Vowel fronting (`back: '+'/'0' -> '-'`) conditioned on bilabial/velar/generic [+nasal]
    #     is banned, while coronal fronting before {n, t, s, l} and palatal ɲ stays legal (#286 RCA.2).
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+" and fv_s["back"] != "-" and fv_d["back"] == "-":
        left_front_or_cor = _pred_is_front_or_palatal_trigger(adj_left) or (
            bool(adj_left) and adj_left.get("coronal") == "+"
        )
        right_front_or_cor = _pred_is_front_or_palatal_trigger(adj_right) or (
            bool(adj_right) and adj_right.get("coronal") == "+"
        )
        if _pred_is_noncoronal_nonpalatal_nasal(adj_right) and not left_front_or_cor:
            return False
        if _pred_is_noncoronal_nonpalatal_nasal(adj_left) and not right_front_or_cor:
            return False

    # 15. Deaffrication / prenasalization-loss voicing & manner preservation (#286 RCA.3 / RCA.6):
    #     - Voiced affricates (dʒ, dz, ...) cannot deaffricate AND devoice in 1 step (dʒ > ʃ banned)
    #       without an explicit devoicing trigger; dʒ > ʒ, dz > z, and unconditioned ʒ > ʃ / z > s stay legal!
    #     - Prenasalized stops (ⁿd, ᵐb, ᵑg) losing prenasalization cannot spirantize in 1 step (ⁿd > s banned)
    #       nor devoice without a devoicing trigger; ⁿd > d / n stay legal!
    has_devoicing_trigger = (
        is_wf_or_coda
        or (bool(adj_left) and adj_left.get("syllabic") == "-" and adj_left.get("voice") == "-")
        or (bool(adj_right) and adj_right.get("syllabic") == "-" and adj_right.get("voice") == "-")
    )
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["delayed_release"] == "+"
        and fv_s["voice"] == "+"
        and fv_d["syllabic"] == "-"
        and (fv_d["continuant"] == "+" or fv_d["delayed_release"] != "+")
        and fv_d["voice"] == "-"
    ):
        if not has_devoicing_trigger:
            return False
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["nasal"] == "+"
        and fv_s["continuant"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_d["nasal"] == "-"
    ):
        if fv_d["continuant"] == "+":
            return False
        if fv_s["voice"] == "+" and fv_d["voice"] == "-" and not has_devoicing_trigger:
            return False

    # 16. Rhotacism (> r / ɾ / ɹ / ɻ / ɽ) single-step voicing & position discipline (#286 RCA.3):
    #     - Ban 1-step voiceless sibilant -> voiced rhotic (s > r, s > ɹ) unconditioned, #_, V_V,
    #       @unstressed, or _[-voice], keeping optional coda sandhi s > r / _ [+voice C] legal!
    #     - Require medial/coda/pre-voiced-C context (never #_, unconditioned, or _[-voice]) on z > r!
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["strident"] == "+"
        and _is_voiced_rhotic(d_can)
    ):
        right_is_vless_c = bool(adj_right) and adj_right.get("syllabic") == "-" and adj_right.get("voice") == "-"
        if fv_s["voice"] == "-":
            if is_word_initial or right_is_vless_c or not _pred_is_voiced_consonant(adj_right):
                return False
        else:
            if is_word_initial or right_is_vless_c:
                return False
            if not (is_iv or is_post_voc or is_wf_or_coda or _pred_is_voiced_consonant(adj_right)):
                return False

    # 16b. Iter-16 SP-16.4 (Q5a): Voiceless coronal oral plosive rhotacism (`t, tʰ > ɾ/r`) requires
    #      medial/post-vocalic/coda/pre-voiced-C lenition context (American English V_V flapping),
    #      banning `# _`, bare `@onset`, unconditioned, and pre-voiceless-C; voiced `d > ɾ/r` stays
    #      open everywhere (Austronesian `*d > r`).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["delayed_release"] != "+"
        and fv_s["voice"] == "-"
        and fv_s["coronal"] == "+"
        and _is_voiced_rhotic(d_can)
    ):
        right_is_vless_c = (
            bool(adj_right)
            and adj_right.get("syllabic") == "-"
            and adj_right.get("voice") == "-"
        )
        if is_word_initial or right_is_vless_c:
            return False
        if not (is_iv or is_post_voc or is_wf_or_coda or _pred_is_voiced_consonant(adj_right)):
            return False

    # 16c. Iter-19 SP-19.1: Ban 1-step non-COALESCE obstruent -> voiceless coronal rhotic
    #      (`t > r̥`, `t > ɾ̥`, `s > r̥`, `h > r̥`); voiceless rhotics arise from `r` devoicing (#7b)
    #      or `hr`/`sr` COALESCE, keeping `r > r̥`, `l > l̥`, `t > ɾ` (post-vocalic), `d > r`,
    #      and `s > r / _ [+voice C]` open.
    if (
        op_val is not RuleOperation.COALESCE
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_d["voice"] == "-"
        and _is_coronal_rhotic(d_can)
    ):
        return False

    # 16d. Iter-19 SP-19.1: Ban non-intervocalic right-vowel-quality coronal oral stop ->
    #      voiced rhotic (`d > r / _ {e, i}` with empty left context), while keeping unconditioned
    #      `d > r/ɾ`, `V _ V`, `V _`, `_ #`, `@coda`, and `# _` (Austronesian/Umbrian tail) open.
    if (
        op_val is not RuleOperation.COALESCE
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["delayed_release"] != "+"
        and fv_s["coronal"] == "+"
        and _is_voiced_rhotic(d_can)
        and not adj_left
        and _pred_specifies_vowel_quality(adj_right)
        and not is_iv
    ):
        return False

    # 17. Nasal -> oral obstruent fricative/affricate & trill/tap -> labiovelar glide bans
    #     (#286 RCA.4 + Iter-19 SP-19.4b):
    #     - Ban 1-step nasal -> oral fricative (ŋ > ɣ, n > z), keeping Irish lenition m > v/β/β̃/ṽ / V_V
    #       (at low weight), m > w / V_V, ŋ > g, ŋ > n, and V N > Ṽ COALESCE legal!
    #     - Ban 1-step non-COALESCE nasal -> oral affricate (n > dz, m > bv, ŋ > dʒ, n > dʒ),
    #       preserving attested palatal/palatalized hardening (nʲ/ɲ > dʒ/dʑ), nʲ > dʲ, n > d,
    #       and prenasalized stops (sonorant='-')!
    #     - Ban trill/tap (r, ɾ, ɽ, ʀ, ʙ) -> labiovelar glide (w, ɥ), keeping lateral l > w and
    #       approximant ɹ > ʋ / w legal!
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "+"
        and fv_s["nasal"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "+"
        and fv_d["nasal"] == "-"
    ):
        is_irish_m_lenition = s_can == "m" and d_can in ("v", "β", "β̃", "ṽ") and is_iv
        if not is_irish_m_lenition:
            return False
    if (
        op_val is not RuleOperation.COALESCE
        and fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "+"
        and fv_s["nasal"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["nasal"] == "-"
        and fv_d["delayed_release"] == "+"
        and not (
            _is_palatal_or_palatalized_consonant(s_can)
            and fv_d["coronal"] == "+"
            and fv_d["anterior"] == "-"
        )
    ):
        return False
    if (
        _is_rhotic_trill_or_tap(s_can)
        and fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "-"
        and fv_d["sonorant"] == "+"
        and fv_d["round"] == "+"
    ):
        return False

    # 18. Ban 1-step stop -> secondary-palatalized fricative (p / pʰ > ɸʲ, k > xʲ; #286 RCA.5).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and "ʲ" not in s_can
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "+"
        and "ʲ" in d_can
    ):
        return False

    # 19. Generalized nasal-to-nasal place change filter (Iter-13 3.3, generalizing #286 RCA.6 & SP4.3):
    #     - Palatal / palatalized nasal target (ɲ, nʲ, mʲ) requires a front/palatal trigger or
    #       homorganic palatal consonant (never bare `_ #`, `@coda`, or `$CONSONANT`).
    #     - Unmarked coronal fronting of non-labial nasals (`ŋ > n`, `ɲ > n`, `ɴ > n`, `ɳ > n`),
    #       same-major-place non-palatal shifts (`n > ɳ`, `nʲ > n`, `mʲ > m`), and labialized-velar
    #       labialization (`ŋʷ > m`) stay legal in unconditioned/initial/prevocalic/coda environments,
    #       while STILL rejecting bare `$CONSONANT` or non-homorganic consonant triggers.
    #     - All other nasal major-place shifts (`m > n`, `m > ŋ`, `n > ŋ`, `n > m`, `n > ɴ`, `ŋ > m`,
    #       `ɲ > ŋ`, ...) require word-final/coda neutralization (`is_wf_or_coda`) OR a homorganic
    #       consonant trigger (blocking `n > ŋ / $CONSONANT _`, `#m > #n`, and palatal-triggered `n > ŋ`).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "+"
        and fv_s["nasal"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "+"
        and fv_d["nasal"] == "+"
        and any(
            fv_s[f] != fv_d[f]
            for f in ("labial", "coronal", "anterior", "dorsal", "back")
        )
    ):
        has_homorganic_cons = _has_homorganic_consonant_context(d_can, lp, rp, lps, rps)
        has_any_cons_ctx = any(
            bool(cp) and cp.get("syllabic") == "-"
            for cp in (adj_left, adj_right)
        )
        if _is_palatal_or_palatalized_consonant(d_can):
            if not (is_front_trigger or has_homorganic_cons):
                return False
        else:
            is_coronal_unmarked_fronting = (
                fv_s["labial"] != "+"
                and fv_d["coronal"] == "+"
                and fv_d["anterior"] == "+"
            )
            same_major_place = all(fv_s[pf] == fv_d[pf] for pf in _MAJOR_PLACE_FEATURES)
            is_labialized_to_labial = fv_s["round"] == "+" and fv_d["labial"] == "+"
            if (
                is_coronal_unmarked_fronting
                or same_major_place
                or is_labialized_to_labial
            ):
                has_rhotic_retro_ctx_19 = d_can == "ɳ" and (
                    _pred_is_rhotic_or_retroflex_consonant(adj_left)
                    or _pred_is_rhotic_or_retroflex_consonant(adj_right)
                )
                if has_any_cons_ctx and not (has_homorganic_cons or has_rhotic_retro_ctx_19):
                    return False
                if is_coronal_unmarked_fronting:
                    # Iter-18 SP-18.1a(i): Prosodic stress never drives nasal place fronting.
                    if is_stressed or is_unstressed:
                        return False
                    # Iter-18 SP-18.1a(ii): Source-specific vowel-quality discipline.
                    if fv_s["dorsal"] == "+" and fv_s["back"] == "+":
                        # Dorsal sources (ŋ, ɴ): reject any adjacent vowel predicate specifying
                        # vowel quality unless it is explicitly a front/palatal trigger (back == "-").
                        for v_ctx in (adj_left, adj_right):
                            if (
                                bool(v_ctx)
                                and v_ctx.get("syllabic") == "+"
                                and _pred_specifies_vowel_quality(v_ctx)
                                and not _pred_is_front_or_palatal_trigger(v_ctx)
                            ):
                                return False
                    elif s_can == "ɲ" or (fv_s["dorsal"] == "+" and fv_s["back"] == "-"):
                        # Palatal ɲ > n: allow Slavic-type depalatalization next to back or
                        # unspecified vowels, rejecting ONLY when an adjacent vowel (left OR right)
                        # is explicitly front (back == "-").
                        for v_ctx in (adj_left, adj_right):
                            if (
                                bool(v_ctx)
                                and v_ctx.get("syllabic") == "+"
                                and v_ctx.get("back") == "-"
                            ):
                                return False
            elif not (is_wf_or_coda or has_homorganic_cons):
                return False

    # 19b. Iter-7 SP4.3: Block spontaneous consonant -> palatal/alveolopalatal/palatalized
    #      (ɲ, c, ɟ, ʎ, ç, ʝ, tɕ, dʑ, ɕ, ʑ, Cʲ) when conditioned SOLELY on word-final `_ #`
    #      with zero front-vowel/glide trigger (keeping `_ i #`, `i _ #`, and already-palatal
    #      inputs like `ɟ > c / _ #` open!).
    is_solely_word_final = (
        (eff_pos == "word_final" and not lp and not rp and not lps and not rps)
        or (
            eff_pos in ("any", "word_final")
            and not lp
            and not lps
            and not rp
            and bool(rps)
            and all(p.get("_boundary") == "#" for p in rps)
        )
    )
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "-"
        and not _is_palatal_or_palatalized_consonant(s_can)
        and _is_palatal_or_palatalized_consonant(d_can)
        and is_solely_word_final
        and not is_front_trigger
    ):
        return False

    # 20. Consonant labialization ([-round] > [+round], e.g. k > kʷ, consonantal='+') in SUBSTITUTE
    #     requires an adjacent [+round] vowel/glide trigger (never generic _ $CONSONANT) and cannot apply
    #     before a [+round] glide (`_ w` would create `Cʷ w`; COALESCE `k w > kʷ` stays legal; #286 RCA.6).
    #     (Excludes glide vocalization l/ɹ/β/v/m > w, where output has consonantal='-'.)
    if (
        op_val is RuleOperation.SUBSTITUTE
        and fv_s["syllabic"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_s["round"] != "+"
        and fv_d["round"] == "+"
    ):
        if not (_pred_is_round_vowel_or_glide(adj_left) or _pred_is_round_vowel_or_glide(adj_right)):
            return False
        if (
            adj_right
            and adj_right.get("syllabic") == "-"
            and adj_right.get("consonantal") == "-"
            and adj_right.get("round") == "+"
        ):
            return False

    # 21. Consonant devoicing trigger discipline (Iter-10 Bug 2 + #286 RCA.6):
    #     - Any adjacent consonant trigger (left OR right) on consonant devoicing MUST be [-voice]
    #       (or non-voiced [+spread_glottis]); ban bare `$CONSONANT` (`d > t / _ $CONSONANT`) and
    #       anti-assimilatory `[+voice]` consonant triggers on either side.
    #     - Prevocalic/postvocalic obstruent devoicing ban (b > p / _ $VOWEL or $VOWEL _ banned),
    #       while keeping #_ initial devoicing (#b > p), _#/coda final devoicing, _[-voice] assimilation,
    #       and unconditioned global devoicing completely untouched.
    if (
        fv_s["syllabic"] == "-"
        and fv_d["syllabic"] == "-"
        and fv_s["voice"] == "+"
        and fv_d["voice"] == "-"
    ):
        if not _is_valid_consonant_devoicing_context(adj_left, adj_right):
            return False
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["voice"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["voice"] == "-"
    ):
        has_explicit_devoicing_env = (
            is_word_initial
            or is_wf_or_coda
            or _pred_is_voiceless_consonant(adj_left)
            or _pred_is_voiceless_consonant(adj_right)
        )
        if (_pred_is_vowel_any(adj_left) or _pred_is_vowel_any(adj_right)) and not has_explicit_devoicing_env:
            return False

    # 21b. Iter-16 SP-16.4 (4c): Seam between #7b and #21 — voiced consonantal sonorant
    #      ({r, ɾ, l, m, n, ...}, excluding glides j/w which have consonantal='-') -> voiceless
    #      obstruent requires an adjacent voiceless/aspirated consonant OR word-final/coda
    #      neutralization (`is_wf_or_coda`), exempting lateral-to-lateral (Welsh `#l > #ɬ`, `l > ɬ`).
    if (
        fv_s["syllabic"] == "-"
        and fv_s["consonantal"] == "+"
        and fv_s["sonorant"] == "+"
        and fv_s["voice"] == "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["voice"] == "-"
        and not (fv_s["lateral"] == "+" and fv_d["lateral"] == "+")
    ):
        has_voiceless_or_asp_ctx = any(
            bool(ctx)
            and ctx.get("syllabic") == "-"
            and (ctx.get("voice") == "-" or ctx.get("spread_glottis") == "+")
            for ctx in (adj_left, adj_right)
        )
        if not (has_voiceless_or_asp_ctx or is_wf_or_coda):
            return False

    # 22. Iter-14 SP-3.1: Ban 1-step non-coronal oral stop (p, pʰ, b, k, kʰ, g, q, ...) ->
    #     coronal rhotic (r, ɾ, r̥, ɾ̥, ɹ, ɻ, ɽ, ...); coronal rhotacism (t/d > ɾ/r) stays legal.
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["coronal"] != "+"
        and _is_coronal_rhotic(d_can)
    ):
        return False

    # 23. Iter-14 SP-3.3: Ban pre-nasal (`_ $NASAL`) oral-stop affrication without a front/palatal
    #     trigger, while keeping post-nasal (`$NASAL _`, High German Kampf/Pflanze/Minze), `# _`,
    #     `@stressed`, `_ {i, e, j}`, and unconditioned affrication 100% legal!
    if (
        fv_s["syllabic"] == "-"
        and fv_s["sonorant"] == "-"
        and fv_s["continuant"] == "-"
        and fv_s["delayed_release"] != "+"
        and fv_s["nasal"] != "+"
        and fv_d["syllabic"] == "-"
        and fv_d["sonorant"] == "-"
        and fv_d["delayed_release"] == "+"
    ):
        if _pred_is_nasal_consonant(adj_right) and not is_front_trigger:
            return False

    # 24. Iter-14 SP-3.4: Ban bilabial <-> labiodental fricative shifts ({ɸ, β} <-> {f, v}) when
    #     an adjacent [+nasal, -syllabic] consonant (either side) is the ONLY conditioning trigger.
    if (
        (s_can in _BILABIAL_FRICATIVES and d_can in _LABIODENTAL_FRICATIVES)
        or (s_can in _LABIODENTAL_FRICATIVES and d_can in _BILABIAL_FRICATIVES)
    ):
        left_is_nasal_c = _pred_is_nasal_consonant(adj_left)
        right_is_nasal_c = _pred_is_nasal_consonant(adj_right)
        if left_is_nasal_c or right_is_nasal_c:
            has_other_left = bool(adj_left) and not left_is_nasal_c
            has_other_right = bool(adj_right) and not right_is_nasal_c
            has_multi_slot_other = (
                len(lps) > (1 if left_is_nasal_c else 0)
                or len(rps) > (1 if right_is_nasal_c else 0)
            )
            has_prosodic_pos = eff_pos != "any" or stress_cond is not None
            if not (has_other_left or has_other_right or has_multi_slot_other or has_prosodic_pos):
                return False

    # 25. Iter-18 SP-18.1b: Spontaneous retroflex genesis guard (`SUBSTITUTE` only) + 2-step `ʒ > ɻ` ban.
    if s_can == "ʒ" and d_can == "ɻ":
        return False
    src_is_retro = (
        fv_s["syllabic"] == "-"
        and fv_s["coronal"] == "+"
        and fv_s["anterior"] == "-"
        and fv_s["distributed"] == "-"
    )
    dst_is_retro = (
        fv_d["syllabic"] == "-"
        and fv_d["coronal"] == "+"
        and fv_d["anterior"] == "-"
        and fv_d["distributed"] == "-"
    )
    if op_val is RuleOperation.SUBSTITUTE and dst_is_retro and not src_is_retro:
        is_rhotic_to_retro_rhotic = s_can in ("r", "ɾ", "ɹ", "r̥", "ɾ̥") and d_can in ("ɻ", "ɽ")
        is_same_manner_postalveolar_retraction = (
            fv_s["coronal"] == "+"
            and fv_s["anterior"] == "-"
            and fv_s["sonorant"] == fv_d["sonorant"]
            and fv_s["continuant"] == fv_d["continuant"]
            and fv_s["delayed_release"] == fv_d["delayed_release"]
        )
        if not (is_rhotic_to_retro_rhotic or is_same_manner_postalveolar_retraction):
            has_rhotic_or_retro_ctx = (
                _pred_is_rhotic_or_retroflex_consonant(adj_left)
                or _pred_is_rhotic_or_retroflex_consonant(adj_right)
            )
            has_ruki_ctx = (
                s_can in ("s", "z")
                and d_can in ("ʂ", "ʐ")
                and _pred_is_ruki_left_trigger(adj_left)
            )
            if not (has_rhotic_or_retro_ctx or has_ruki_ctx):
                has_other_retro_in_inv = inventory_segments is not None and any(
                    is_known_bipa_segment(x)
                    and (x_can := _fast_canon(x)) != d_can
                    and _fast_fv(x_can)["syllabic"] == "-"
                    and _fast_fv(x_can)["coronal"] == "+"
                    and _fast_fv(x_can)["anterior"] == "-"
                    and _fast_fv(x_can)["distributed"] == "-"
                    for x in inventory_segments
                )
                if not has_other_retro_in_inv:
                    return False
                if s_can == "n" and d_can == "ɳ" and is_wf_or_coda:
                    return False

    return True


def _is_interconsonantal_vowel_anaptyxis(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` inserts a vowel between two consonants (``Ø > V / C _ C``)."""
    if rule.operation is not RuleOperation.EPENTHESIS or rule.insert_symbol is None:
        return False
    if _fast_fv(rule.insert_symbol)["syllabic"] != "+":
        return False
    target_is_c = rule.target_predicate.get("syllabic") == "-" or (
        bool(rule.target_symbols) and all(_fast_fv(s)["syllabic"] == "-" for s in rule.target_symbols)
    )
    left_is_c = (
        rule.left_context_predicate.get("syllabic") == "-"
        or (bool(rule.left_context_predicates) and rule.left_context_predicates[-1].get("syllabic") == "-")
    )
    right_is_c = (
        rule.right_context_predicate.get("syllabic") == "-"
        or (bool(rule.right_context_predicates) and rule.right_context_predicates[0].get("syllabic") == "-")
    )
    if rule.insert_side == "after":
        return target_is_c and right_is_c
    return target_is_c and left_is_c


def _is_word_final_vowel_apocope(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` deletes a word-final vowel (``V > Ø / ... _ #``)."""
    if rule.operation is not RuleOperation.DELETE:
        return False
    is_v_del = rule.target_predicate.get("syllabic") == "+" or (
        bool(rule.target_symbols) and any(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
    )
    if not is_v_del:
        return False
    if rule.syllable_position == "word_final":
        return True
    if rule.right_context_predicate and rule.right_context_predicate.get("_boundary") == "#":
        return True
    if rule.right_context_predicates and rule.right_context_predicates[0].get("_boundary") == "#":
        return True
    return False


def _is_word_final_vowel_paragoge(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` inserts a vowel word-finally (``Ø > V / C _ #`` or ``_ #``)."""
    if rule.operation is not RuleOperation.EPENTHESIS or rule.insert_symbol is None:
        return False
    if _fast_fv(rule.insert_symbol)["syllabic"] != "+":
        return False
    if rule.insert_side != "after":
        return False
    if rule.syllable_position == "word_final":
        return True
    if rule.right_context_predicates and rule.right_context_predicates[-1].get("_boundary") == "#":
        return True
    return False


def _syncope_prosodic_env_signature(rule: ExecutableSoundRule) -> tuple[object, ...] | None:
    """Return a canonical prosodic environment key for vowel syncope/apocope DELETE rules."""
    if rule.operation is not RuleOperation.DELETE:
        return None
    is_v_del = rule.target_predicate.get("syllabic") == "+" or (
        bool(rule.target_symbols) and any(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
    )
    if not is_v_del:
        return None
    if not (
        rule.left_context_predicates
        or rule.right_context_predicates
        or rule.syllable_position in ("unstressed", "word_final")
    ):
        return None
    return (
        rule.syllable_position,
        tuple(tuple(sorted(p.items())) for p in rule.left_context_predicates),
        tuple(tuple(sorted(p.items())) for p in rule.right_context_predicates),
        tuple(sorted(rule.left_context_predicate.items())),
        tuple(sorted(rule.right_context_predicate.items())),
    )


def _compute_vowel_harmony_mapping(
    rule: ExecutableSoundRule,
    vowels: Iterable[str],
    *,
    pole: FeatureValue | None = None,
) -> dict[str, str]:
    """Compute realized vowel transitions for a ``VOWEL_HARMONY`` rule over ``vowels``."""
    h_feat = rule.harmony_feature or "back"
    v_list = sorted({_fast_canon(v) for v in vowels if is_known_bipa_segment(v) and _fast_fv(v)["syllabic"] == "+"})
    eff_pole = pole if pole in ("+", "-") else vowel_harmony_trigger_pole(rule)
    if eff_pole in ("+", "-"):
        present_pols: set[FeatureValue] = {eff_pole}
    else:
        present_pols = {
            _fast_fv(v)[h_feat] for v in v_list if _fast_fv(v)[h_feat] in ("+", "-")
        }
    if not present_pols:
        return {}
    mapping: dict[str, str] = {}
    for v in v_list:
        if rule.target_predicate and not _fast_matches(v, rule.target_predicate):
            continue
        for pol in sorted(present_pols):
            out = resolve_vowel_harmony_target(
                v,
                h_feat,
                pol,  # type: ignore[arg-type]
                allow_nearest_fallback=rule.allow_nearest_fallback,
            )
            if out is not None and out != v and v not in mapping:
                mapping[v] = out
    return mapping


def _rule_plausibility_and_context_multiplier(
    rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    *,
    config: SimulationConfig | None = None,
) -> float:
    """Return ``0.0`` for phonetically absurd / context-disharmonious rules, or damping multiplier."""
    if rule.operation is RuleOperation.VOWEL_HARMONY:
        return 0.10 if inventory.tone_regime is ToneRegime.COMPLEX else 1.0

    # Hard-ban word-final vowel paragoge in TONAL_SINOSPHERE or ToneRegime.COMPLEX,
    # AND hard-ban inter-consonantal vowel anaptyxis (Ø > V / C _ C) in TONAL_SINOSPHERE.
    if rule.operation is RuleOperation.EPENTHESIS:
        if _is_word_final_vowel_paragoge(rule):
            if inventory.tone_regime is ToneRegime.COMPLEX or (
                config is not None and config.preset is PresetName.TONAL_SINOSPHERE
            ):
                return 0.0
        if (
            config is not None
            and config.preset is PresetName.TONAL_SINOSPHERE
            and _is_interconsonantal_vowel_anaptyxis(rule)
        ):
            return 0.0
        return 1.0

    # Require [-long] on unstressed syncope / apocope vowel DELETE targets (no eː > Ø syncope!),
    # AND enforce B1.1 consonant DELETE target whitelist in V _ V and # _ (hard-ban $CONSONANT > Ø).
    if rule.operation is RuleOperation.DELETE:
        is_v_del = rule.target_predicate.get("syllabic") == "+" or (
            bool(rule.target_symbols) and any(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
        )
        if is_v_del and (
            rule.syllable_position in ("unstressed", "word_final")
            or bool(rule.left_context_predicates)
            or bool(rule.right_context_predicates)
        ):
            if rule.target_symbols:
                if any(_fast_fv(s)["long"] == "+" for s in rule.target_symbols if _fast_fv(s)["syllabic"] == "+"):
                    return 0.0
            elif rule.target_predicate.get("long") != "-":
                if any(_fast_fv(v)["long"] == "+" for v in inventory.all_active_vowels):
                    return 0.0
        is_c_del = (
            rule.target_predicate.get("syllabic") == "-"
            or (not rule.target_predicate and not rule.target_symbols)
            or (bool(rule.target_symbols) and any(_fast_fv(s)["syllabic"] == "-" for s in rule.target_symbols))
        )
        if is_c_del:
            is_iv_del = _is_intervocalic_ctx(
                rule.syllable_position,
                rule.left_context_predicate,
                rule.right_context_predicate,
                rule.left_context_predicates,
                rule.right_context_predicates,
            )
            is_init_del = _is_word_initial_ctx(
                rule.syllable_position,
                rule.left_context_predicates,
            )
            # Iter-5 RCB.2: Ban generic post-consonantal onset deletion `$CONSONANT > Ø / $CONSONANT _`
            # (which deletes syllable-2 onset C2 across C1.C2); keep medial C _ C, final C _ #, and
            # specific narrow targets like `$LIQUID > Ø / $NASAL _` legal.
            adj_l_del = (
                rule.left_context_predicates[-1]
                if rule.left_context_predicates
                else rule.left_context_predicate
            )
            adj_r_del = (
                rule.right_context_predicates[0]
                if rule.right_context_predicates
                else rule.right_context_predicate
            )
            if (
                rule.syllable_position == "any"
                and _pred_is_generic_consonant(adj_l_del)
                and not adj_r_del
                and not rule.target_symbols
                and (not rule.target_predicate or rule.target_predicate == {"syllabic": "-"})
            ):
                return 0.0
            # #277 Q2 B1.1: `# _` whitelist applies ONLY to `# _ V` / bare `# _`;
            # allow onset cluster reduction `# _ C` (kn>n, ps>s) for any C since it cannot create VVV.
            is_init_cluster_reduction = is_init_del and bool(adj_r_del) and adj_r_del.get("syllabic") == "-"
            if is_iv_del or (is_init_del and not is_init_cluster_reduction):
                wl = (
                    _INTERVOCALIC_CONSONANT_DELETE_WHITELIST
                    if is_iv_del
                    else _WORD_INITIAL_CONSONANT_DELETE_WHITELIST
                )

                def _valid_weak_del_set(tgts: Sequence[str]) -> bool:
                    if not tgts:
                        return False
                    t_set = set(tgts)
                    if not t_set.issubset(wl):
                        return False
                    if is_iv_del and t_set.issubset(_VOICED_NONSIBILANT_SPIRANTS) and len(t_set) <= 3:
                        # Spanish-style {β, ð, ɣ} > Ø / V_V allowed (#277 Q2).
                        return True
                    if len(t_set) > 2:
                        return False
                    if len(t_set) == 2:
                        all_laryngeal = t_set.issubset({"h", "ɦ", "ʔ"})
                        if not all_laryngeal and len({major_manner_class(s) for s in t_set}) > 1:
                            return False
                    return True

                if rule.target_symbols:
                    c_tgts = [
                        _fast_canon(s)
                        for s in rule.target_symbols
                        if is_known_bipa_segment(s) and _fast_fv(s)["syllabic"] == "-"
                    ]
                    if not _valid_weak_del_set(c_tgts):
                        return 0.0
                else:
                    # Hard-ban blanket $CONSONANT > Ø ({'syllabic': '-'}), empty {}, and broad
                    # non-weak classes in V_V / #_V; only LARYNGEAL, GLIDE, or exact whitelist preds pass.
                    t_pred = rule.target_predicate
                    if not t_pred or t_pred == {"syllabic": "-"}:
                        return 0.0
                    is_weak_class_pred = t_pred in (
                        STANDARD_NATURAL_CLASSES["LARYNGEAL"],
                        STANDARD_NATURAL_CLASSES["GLIDE"],
                    )
                    live_matched = [
                        c for c in inventory.all_active_consonants if _fast_matches(c, t_pred)
                    ]
                    if not is_weak_class_pred:
                        global_matched = members_of_feature_bundle(t_pred, inventory=None)
                        if not global_matched or not set(global_matched).issubset(wl):
                            return 0.0
                    if not _valid_weak_del_set(live_matched):
                        return 0.0
        return 1.0

    if rule.operation is not RuleOperation.SUBSTITUTE:
        return 1.0

    lp = rule.left_context_predicate
    rp = rule.right_context_predicate
    lps = rule.left_context_predicates
    rps = rule.right_context_predicates
    pos = rule.syllable_position

    pairs: list[tuple[str, str]] = [
        (_fast_canon(k), _fast_canon(v))
        for k, v in rule.explicit_mapping.items()
        if _fast_canon(k) != _fast_canon(v)
    ]
    if not pairs and rule.target_symbols and rule.feature_delta:
        for sym in rule.target_symbols:
            out = _resolve_substitute_symbol(sym, rule)
            if out is not None and out != sym:
                pairs.append((sym, out))

    inv_segs = inventory.active_segment_set

    # 0. Strict Same-Major-Manner Class Invariance on multi-symbol SUBSTITUTE rules:
    #    never mix stops/affricates/fricatives/nasals/liquids/glides/vowels in one rule
    #    (exempting pure manner-preserving secondary articulation like {k, g, ŋ} > {kʲ, gʲ, ŋʲ} / _ {e, i}).
    if len(pairs) >= 2 and not _is_pure_secondary_articulation_map(pairs):
        src_manners = {major_manner_class(s) for s, _ in pairs if is_known_bipa_segment(s)}
        if len(src_manners) > 1:
            return 0.0

    # 1. Universal Iteration-3/4 articulatory pathway validator on every realized transition.
    #    Whole-series (>= 2 distinct places) voiced-stop breathy genesis ({b,d,g}>{bʰ,dʰ,gʰ}) is allowed
    #    outside V_V (#277 Q2); single-place breathy genesis remains banned unless aspirated/breathy stops exist.
    breathy_series_places = {
        _major_place_signature(s)
        for s, d in pairs
        if _fast_fv(s)["syllabic"] == "-"
        and _fast_fv(s)["sonorant"] == "-"
        and _fast_fv(s)["continuant"] == "-"
        and _fast_fv(s)["voice"] == "+"
        and (
            (_fast_fv(s)["spread_glottis"] != "+" and _fast_fv(d)["spread_glottis"] == "+")
            or (_fast_fv(s)["breathy"] != "+" and _fast_fv(d)["breathy"] == "+")
        )
    }
    allow_series_breathy = len(breathy_series_places) >= 2
    eff_left_ctx = lps if lps else (lp if lp else None)
    eff_right_ctx = rps if rps else (rp if rp else None)
    for src, dst in pairs:
        if not is_articulatory_step_plausible(
            src,
            dst,
            left_ctx=eff_left_ctx,
            right_ctx=eff_right_ctx,
            syllable_pos=pos,
            operation=rule.operation,
            inventory_segments=inv_segs,
            allow_series_breathy=allow_series_breathy,
        ):
            return 0.0

    if not pairs and rule.feature_delta.get("nasal") == "+":
        if not _pred_has_nasal_context(lp, rp, lps, rps):
            return 0.0
    if (
        not pairs
        and rule.target_predicate.get("syllabic") == "+"
        and rule.feature_delta.get("round") == "+"
    ):
        adj_l_vr = lps[-1] if lps else lp
        adj_r_vr = rps[0] if rps else rp
        is_low_nasal_vr = (
            rule.target_predicate.get("low") == "+"
            and rule.feature_delta.get("nasal") == "+"
            and (
                (bool(adj_l_vr) and adj_l_vr.get("nasal") == "+")
                or (bool(adj_r_vr) and adj_r_vr.get("nasal") == "+")
            )
        )
        if not _is_valid_vowel_rounding_non_syllabic_context(
            adj_l_vr, adj_r_vr, lps, rps, is_low_nasal_backing=is_low_nasal_vr
        ):
            return 0.0
    if (
        not pairs
        and rule.target_predicate.get("syllabic") != "+"
        and rule.feature_delta.get("voice") in ("+", "-")
    ):
        adj_l_vc = lps[-1] if lps else lp
        adj_r_vc = rps[0] if rps else rp
        if rule.feature_delta["voice"] == "+":
            if not _is_valid_consonant_voicing_context(adj_l_vc, adj_r_vc):
                return 0.0
            if (
                pos == "stressed"
                and not (adj_l_vc or adj_r_vc)
                and rule.target_predicate.get("sonorant") != "+"
            ):
                return 0.0
        elif not _is_valid_consonant_devoicing_context(adj_l_vc, adj_r_vc):
            return 0.0
    if (
        not pairs
        and rule.target_predicate.get("syllabic") != "+"
        and rule.feature_delta.get("delayed_release") == "+"
        and rule.target_predicate.get("continuant") != "+"
        and rule.target_predicate.get("sonorant") != "+"
        and rule.target_predicate.get("nasal") != "+"
    ):
        adj_l_aff = lps[-1] if lps else lp
        adj_r_aff = rps[0] if rps else rp
        has_front_aff = _pred_is_front_or_palatal_trigger(adj_r_aff) or _pred_is_front_or_palatal_trigger(adj_l_aff)
        if _pred_is_nasal_consonant(adj_r_aff) and not has_front_aff:
            return 0.0
    if (
        not pairs
        and rule.target_predicate.get("syllabic") != "+"
        and (
            rule.feature_delta.get("strident") in ("+", "-")
            or rule.feature_delta.get("sonorant") == "+"
            or rule.feature_delta.get("coronal") == "+"
            or rule.feature_delta.get("vibrant") in ("+", "-")
        )
    ):
        for sym in inventory.all_active_consonants:
            if not _fast_matches(sym, rule.target_predicate):
                continue
            out_c = _resolve_substitute_symbol(sym, rule)
            if out_c is not None and out_c != sym:
                if not is_articulatory_step_plausible(
                    sym,
                    out_c,
                    left_ctx=eff_left_ctx,
                    right_ctx=eff_right_ctx,
                    syllable_pos=pos,
                    operation=rule.operation,
                    inventory_segments=inv_segs,
                    allow_series_breathy=allow_series_breathy,
                ):
                    return 0.0
    if (
        not pairs
        and rule.target_predicate.get("nasal") == "+"
        and rule.feature_delta.get("nasal") != "-"
        and any(
            f in rule.feature_delta
            for f in ("labial", "coronal", "anterior", "dorsal", "back")
        )
    ):
        for sym in inventory.all_active_consonants:
            if not _fast_matches(sym, rule.target_predicate):
                continue
            out_n = _resolve_substitute_symbol(sym, rule)
            if out_n is not None and out_n != sym:
                if not is_articulatory_step_plausible(
                    sym,
                    out_n,
                    left_ctx=eff_left_ctx,
                    right_ctx=eff_right_ctx,
                    syllable_pos=pos,
                    operation=rule.operation,
                    inventory_segments=inv_segs,
                    allow_series_breathy=allow_series_breathy,
                ):
                    return 0.0

    # 1b. Block multi-segment $SONORANT -> [-sonorant] obstruentization sweeps
    #     (keep single-segment #j > dʒ / #w > gʷ fortition and rare Lushootseed N > voiced stop legal).
    son_to_obs_pairs = [
        (s, d)
        for s, d in pairs
        if _fast_fv(s)["syllabic"] == "-"
        and _fast_fv(s)["sonorant"] == "+"
        and _fast_fv(d)["sonorant"] == "-"
    ]
    if len(son_to_obs_pairs) >= 2 and not _is_lushootseed_denasalization_rule(rule):
        return 0.0
    if (
        not pairs
        and rule.target_predicate.get("sonorant") == "+"
        and rule.feature_delta.get("sonorant") == "-"
        and not _is_lushootseed_denasalization_rule(rule)
    ):
        return 0.0

    # 1c. Ban open-syllable or unconditioned @stressed vowel shortening (Vː > V / @stressed),
    #     while keeping closed-syllable shortening (Vː > V / _ C C) legal.
    is_vowel_shortening = (
        (rule.feature_delta.get("long") == "-" and rule.target_predicate.get("syllabic") == "+")
        or any(
            _fast_fv(s)["syllabic"] == "+"
            and _fast_fv(s)["long"] == "+"
            and _fast_fv(d)["syllabic"] == "+"
            and _fast_fv(d)["long"] == "-"
            for s, d in pairs
        )
    )
    if is_vowel_shortening and pos == "stressed" and not _has_closed_syllable_right_ctx(rps):
        return 0.0

    # 1d. Palatalization trigger requirement: non-palatal velar/coronal palatalization
    #     (k>tʃ, g>dʒ/j, t>tʃ, s>ʃ, C>Cʲ) REQUIRES a front/palatal trigger (never _V, V_, unconditioned, or _$BACK_VOWEL).
    is_iv_r = _is_intervocalic_ctx(pos, lp, rp, lps, rps)
    is_wf_coda_r = _is_word_final_or_coda_ctx(pos, rps)
    if any(
        _is_palatalization_jump(s, d)
        and not (s in ("ɣ", "ʝ", "l", "l̪", "ɭ") and d == "j" and (is_iv_r or is_wf_coda_r))
        for s, d in pairs
    ):
        has_front_trigger = (
            _pred_is_front_or_palatal_trigger(rp)
            or (bool(rps) and _pred_is_front_or_palatal_trigger(rps[0]))
            or _pred_is_front_or_palatal_trigger(lp)
            or (bool(lps) and _pred_is_front_or_palatal_trigger(lps[-1]))
        )
        if not has_front_trigger:
            return 0.0

    # 1e. Restrict post-consonantal stop spirantization (p>f / C_) to post-continuant/liquid/glide contexts
    #     (NEVER post-nasal mp>mf or unrestricted generic C_).
    has_stop_spirantization = any(
        _fast_fv(s)["syllabic"] == "-"
        and _fast_fv(s)["sonorant"] == "-"
        and _fast_fv(s)["continuant"] == "-"
        and _fast_fv(d)["syllabic"] == "-"
        and _fast_fv(d)["sonorant"] == "-"
        and _fast_fv(d)["continuant"] == "+"
        for s, d in pairs
    )
    if has_stop_spirantization:
        left_ctx = lps[-1] if lps else lp
        if left_ctx and left_ctx.get("syllabic") == "-" and left_ctx.get("_boundary") != "#":
            if left_ctx.get("nasal") == "+":
                return 0.0
            is_continuant_or_liquid_glide = (
                left_ctx.get("continuant") == "+"
                or left_ctx.get("lateral") == "+"
                or left_ctx.get("vibrant") == "+"
                or (left_ctx.get("consonantal") == "-" and left_ctx.get("sonorant") == "+")
                or (left_ctx.get("sonorant") == "+" and left_ctx.get("nasal") == "-")
            )
            if not is_continuant_or_liquid_glide:
                return 0.0

    # 2. Context-harmony hard bans:
    # (a) Forbid palatalization/fronting conditioned by _ $BACK_VOWEL or _ $LOW_VOWEL,
    #     AND forbid _ $BACK_VOWEL affrication (t>ts/_$BACK_VOWEL) or devoicing (d>t/_$BACK_VOWEL)
    #     while keeping high-vowel affrication (t>ts/_[+high]) legal!
    right_back_or_low = _pred_is_back_or_low_vowel(rp) or (
        bool(rps) and _pred_is_back_or_low_vowel(rps[0])
    )
    right_explicit_back = (bool(rp) and rp.get("syllabic") == "+" and rp.get("back") == "+") or (
        bool(rps) and rps[0].get("syllabic") == "+" and rps[0].get("back") == "+"
    )
    if right_back_or_low:
        is_pal_or_front = rule.rule_family is RuleFamily.PALATALIZATION or any(
            (
                (_fast_fv(s)["syllabic"] == "-" and not (
                    _fast_fv(d)["coronal"] == "+"
                    and _fast_fv(d)["anterior"] == "-"
                    and _fast_fv(d)["distributed"] == "-"
                ) and (
                    (_fast_fv(s)["back"] != "-" and _fast_fv(d)["back"] == "-" and _fast_fv(d)["high"] == "+")
                    or (_fast_fv(s)["anterior"] == "+" and _fast_fv(d)["anterior"] == "-")
                    or (
                        _fast_fv(s)["dorsal"] == "+"
                        and _fast_fv(s)["back"] == "+"
                        and (
                            (
                                _fast_fv(d)["dorsal"] == "+"
                                and _fast_fv(d)["back"] in ("-", "0")
                                and _fast_fv(d)["high"] == "+"
                            )
                            or _fast_fv(d)["coronal"] == "+"
                        )
                    )
                ))
                or (_fast_fv(s)["syllabic"] == "+" and _fast_fv(s)["back"] != "-" and _fast_fv(d)["back"] == "-")
            )
            for s, d in pairs
        )
        if is_pal_or_front:
            return 0.0
    if right_explicit_back:
        for s, d in pairs:
            fv_s = _fast_fv(s)
            fv_d = _fast_fv(d)
            if fv_s["syllabic"] != "-" or fv_d["syllabic"] != "-":
                continue
            # Ban coronal/stop affrication before explicit $BACK_VOWEL (t>ts/_$BACK_VOWEL)
            if fv_s["delayed_release"] == "-" and fv_d["delayed_release"] == "+":
                return 0.0
            # Ban obstruent devoicing before explicit $BACK_VOWEL (d>t/_$BACK_VOWEL)
            if fv_s["sonorant"] == "-" and fv_s["voice"] == "+" and fv_d["voice"] == "-":
                return 0.0

    # (b) Forbid aspiration conditioned by pre-obstruent coda (_ C[-son] or coda).
    is_aspiration = rule.feature_delta.get("spread_glottis") == "+" or (
        bool(pairs)
        and all(
            _fast_fv(s)["syllabic"] == "-"
            and _fast_fv(s)["spread_glottis"] == "-"
            and _fast_fv(d)["spread_glottis"] == "+"
            for s, d in pairs
        )
    )
    if is_aspiration:
        right_is_obs = (
            (rp.get("syllabic") == "-" and rp.get("sonorant") == "-")
            or (bool(rps) and rps[0].get("syllabic") == "-" and rps[0].get("sonorant") == "-")
        )
        if right_is_obs or pos == "coda":
            return 0.0

    # (c) Forbid unstressed vowel peripheralization (ə -> e / @unstressed), unstressed lengthening,
    #     and `@unstressed`-only predicate consonant fortition (Iter-11 SP-A2).
    if pos == "unstressed":
        if (
            not pairs
            and not (lp or rp or lps or rps)
            and rule.target_predicate.get("syllabic") != "+"
            and (
                rule.feature_delta.get("sonorant") == "-"
                or rule.feature_delta.get("continuant") == "-"
            )
        ):
            return 0.0
        if rule.feature_delta.get("long") == "+" or any(
            _fast_fv(s)["syllabic"] == "+"
            and _fast_fv(s)["long"] == "-"
            and _fast_fv(d)["long"] == "+"
            for s, d in pairs
        ):
            return 0.0
        for s, d in pairs:
            fv_s = _fast_fv(s)
            fv_d = _fast_fv(d)
            if (
                fv_s["syllabic"] == "+"
                and fv_d["syllabic"] == "+"
                and fv_s["back"] == "0"
                and fv_s["low"] == "-"
                and (fv_d["back"] in ("-", "+") or fv_d["low"] == "+")
            ):
                return 0.0

    # 3. Soft plausibility damping multipliers:
    mult = 1.0
    if _is_lushootseed_denasalization_rule(rule):
        mult *= 0.04
    if any(s == "w" and d == "gʷ" for s, d in pairs):
        mult *= 0.20
    # Low-weight rare pathways approved by #277 Q2:
    # - glottalic-theory ejective -> voiced stop (kʼ > g, kʼ > ɠ)
    # - Greek word-initial j > h (#j > #h) & Italian intervocalic j > ʝ/dʒ (V_V)
    if any(
        _fast_fv(s)["airstream"] == "+"
        and _fast_fv(s)["voice"] == "-"
        and _fast_fv(d)["sonorant"] == "-"
        and _fast_fv(d)["voice"] == "+"
        for s, d in pairs
    ):
        mult *= 0.20
    if any(s == "j" and d == "h" for s, d in pairs):
        mult *= 0.20
    if is_iv_r and any(s == "j" and d in ("ʝ", "dʒ") for s, d in pairs):
        mult *= 0.20
    # Low-weight rare pathways approved by #286 RCA.3 & RCA.4:
    # - Irish intervocalic lenition m > v/β/β̃/ṽ / V_V
    # - Sanskrit sandhi coda rhotacism s > r / _ [+voice C]
    if is_iv_r and any(s == "m" and d in ("v", "β", "β̃", "ṽ") for s, d in pairs):
        mult *= 0.20
    if any(
        _fast_fv(s)["syllabic"] == "-"
        and _fast_fv(s)["sonorant"] == "-"
        and _fast_fv(s)["strident"] == "+"
        and _fast_fv(s)["voice"] == "-"
        and _is_voiced_rhotic(d)
        for s, d in pairs
    ):
        mult *= 0.20

    # Damp word-initial-only lenition (# _) and @stressed-onset lenition/voicing by x0.08.
    is_lenition_or_voicing = rule.rule_family is RuleFamily.LENITION or (
        bool(pairs)
        and all(_fast_fv(s)["syllabic"] == "-" for s, _ in pairs)
        and any(
            (_fast_fv(s)["voice"] == "-" and _fast_fv(d)["voice"] == "+")
            or (_fast_fv(s)["continuant"] == "-" and _fast_fv(d)["continuant"] == "+")
            or (_fast_fv(s)["sonorant"] == "-" and _fast_fv(d)["sonorant"] == "+")
            or (_fast_fv(s)["consonantal"] == "+" and _fast_fv(d)["consonantal"] == "-")
            or (_fast_fv(s)["spread_glottis"] == "+" and _fast_fv(d)["spread_glottis"] == "-")
            for s, d in pairs
        )
    )
    if is_lenition_or_voicing and (
        pos in ("word_initial", "stressed")
        or (bool(lps) and lps == ({"_boundary": "#"},) and not rp and not rps)
    ):
        mult *= 0.08

    # Iter-6 B1.2: Soft 0.02x penalty against pairing pure laryngeal neutralization
    # (de-aspiration / de-glottalization with no place/manner/voice change, e.g. tʰ > t)
    # with `_ [-back]` (outside intervocalic V_V).
    adj_r_pl = rps[0] if rps else rp
    if (
        pairs
        and not is_iv_r
        and _pred_is_front_vowel(adj_r_pl)
        and all(_is_pure_laryngeal_neutralization_pair(s, d) for s, d in pairs)
    ):
        mult *= 0.02

    # Iter-6 B2(i): Soft 0.25x weight (NO hard ban!) on unconditioned simultaneous 3-axis
    # corner-to-corner vowel-quality inversions (height AND front<->back AND rounding all flip
    # with no conditioning context, e.g. unconditioned u > e, o > i).
    is_uncond_r = not lp and not rp and not lps and not rps and pos == "any"
    if is_uncond_r and pairs and any(
        _fast_fv(s)["syllabic"] == "+"
        and _fast_fv(d)["syllabic"] == "+"
        and _vowel_height_tier(s) != _vowel_height_tier(d)
        and _fast_fv(s)["back"] in ("+", "-")
        and _fast_fv(d)["back"] in ("+", "-")
        and _fast_fv(s)["back"] != _fast_fv(d)["back"]
        and _fast_fv(s)["round"] != _fast_fv(d)["round"]
        for s, d in pairs
    ):
        mult *= 0.25

    return mult


def _is_pure_laryngeal_neutralization_pair(src: str, dst: str) -> bool:
    """Return True iff ``src > dst`` is pure de-aspiration or de-glottalization with no place/manner/voice change."""
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    if fv_s["syllabic"] != "-" or fv_d["syllabic"] != "-":
        return False
    is_deasp = fv_s["spread_glottis"] == "+" and fv_d["spread_glottis"] == "-"
    is_deglot = fv_s["constricted_glottis"] == "+" and fv_d["constricted_glottis"] == "-"
    if not (is_deasp or is_deglot):
        return False
    if _major_place_signature(src) != _major_place_signature(dst):
        return False
    for feat in (
        "consonantal",
        "sonorant",
        "continuant",
        "delayed_release",
        "nasal",
        "lateral",
        "voice",
        "anterior",
        "distributed",
        "round",
    ):
        if fv_s[feat] != fv_d[feat]:
            return False
    return True


def _tighten_target_symbols(
    target_predicate: Mapping[str, FeatureValue],
    explicit_mapping: Mapping[str, str],
    live_segments: Sequence[str],
) -> tuple[str, ...]:
    """Return exact sorted target_symbols whenever ``explicit_mapping`` is a strict subset of live class members."""
    if not explicit_mapping:
        return ()
    map_keys = {_fast_canon(k) for k in explicit_mapping}
    live_class = {_fast_canon(s) for s in live_segments if _fast_matches(s, target_predicate)}
    if not live_class or not live_class.issubset(map_keys):
        return tuple(sorted(map_keys))
    return ()


def _anti_ping_pong_multiplier(
    rule: ExecutableSoundRule,
    recent_rules: Sequence[ExecutableSoundRule],
    *,
    window: int = 8,
) -> float:
    """Damp (x0.05) rules that directly reverse a transition within the last ``window`` branch rules.

    Legitimate syncope -> anaptyxis cluster repairs are explicitly excluded from damping.
    """
    if not recent_rules:
        return 1.0
    tail = tuple(recent_rules)[-window:]
    if not tail:
        return 1.0

    if rule.operation is RuleOperation.SUBSTITUTE:
        recent_sub_pairs: set[tuple[str, str]] = set()
        for prev in tail:
            if prev.operation is not RuleOperation.SUBSTITUTE:
                continue
            if prev.explicit_mapping:
                for k, v in prev.explicit_mapping.items():
                    if k != v:
                        recent_sub_pairs.add((_fast_canon(k), _fast_canon(v)))
            elif prev.target_symbols and prev.feature_delta:
                for sym in prev.target_symbols:
                    out = _resolve_substitute_symbol(sym, prev)
                    if out is not None and out != sym:
                        recent_sub_pairs.add((_fast_canon(sym), _fast_canon(out)))
        if not recent_sub_pairs:
            return 1.0
        cand_pairs: list[tuple[str, str]] = []
        if rule.explicit_mapping:
            cand_pairs = [(_fast_canon(k), _fast_canon(v)) for k, v in rule.explicit_mapping.items() if k != v]
        elif rule.target_symbols and rule.feature_delta:
            for sym in rule.target_symbols:
                out = _resolve_substitute_symbol(sym, rule)
                if out is not None and out != sym:
                    cand_pairs.append((_fast_canon(sym), _fast_canon(out)))
        if any((dst, src) in recent_sub_pairs for src, dst in cand_pairs):
            return 0.05
        return 1.0

    if rule.operation is RuleOperation.DELETE:
        recent_ins = {
            _fast_canon(prev.insert_symbol)
            for prev in tail
            if prev.operation is RuleOperation.EPENTHESIS and prev.insert_symbol is not None
        }
        if recent_ins and rule.target_symbols:
            if any(_fast_canon(s) in recent_ins for s in rule.target_symbols):
                return 0.05
        return 1.0

    if rule.operation is RuleOperation.EPENTHESIS and rule.insert_symbol is not None:
        ins_sym = _fast_canon(rule.insert_symbol)
        # Never damp legitimate vowel anaptyxis repairing a CC cluster (syncope -> anaptyxis).
        is_vowel_anaptyxis = (
            _fast_fv(ins_sym)["syllabic"] == "+"
            and rule.target_predicate.get("syllabic") == "-"
            and rule.right_context_predicate.get("syllabic") == "-"
        )
        if is_vowel_anaptyxis:
            return 1.0
        recent_single_del = {
            _fast_canon(s)
            for prev in tail
            if prev.operation is RuleOperation.DELETE and len(prev.target_symbols) == 1
            for s in prev.target_symbols
        }
        if ins_sym in recent_single_del:
            return 0.05

    return 1.0


_SERIES_DELTA_CACHE: dict[tuple[str, tuple[tuple[str, FeatureValue], ...], bool], str | None] = {}


def _is_standard_typological_lift_target(
    src: str,
    dst: str,
    live_set: frozenset[str] | set[str],
) -> bool:
    """Require novel class-lifted outputs (outside ``live_set``) to belong to standard natural series."""
    if is_disallowed_exotic_synthesis(src, dst):
        return False
    if _is_doubly_articulated_labiovelar(dst) and not _is_doubly_articulated_labiovelar(src):
        return False
    if dst in live_set:
        return True
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    # Disallow synthesizing rare exotic outliers via class lifting unless source already carries that feature.
    if fv_d["syllabic"] == "-":
        if fv_d["pharyngeal"] == "+" and fv_s["pharyngeal"] != "+":
            return False
        if (fv_d["breathy"] == "+" and fv_s["breathy"] != "+") or (
            fv_d["creaky"] == "+" and fv_s["creaky"] != "+"
        ):
            return False
        # Do not synthesize exotic uvular/pharyngeal/bilabial trills or velar laterals.
        if dst in ("ʙ", "ʀ", "ʟ", "ʜ", "ʢ", "ʡ", "ʕ", "ħ"):
            return False
        # Do not synthesize prenasalized/aspirated fricatives or exotic complex double-modified stops
        # when the base didn't already carry the secondary modification.
        if fv_d["sonorant"] == "-" and fv_d["continuant"] == "+":
            if fv_d["spread_glottis"] == "+" or fv_d["nasal"] == "+":
                return False
    return True


def _resolve_series_delta_mapping(
    members: Sequence[str],
    delta: Mapping[str, FeatureValue],
    *,
    allow_place_preserving_fallback: bool = True,
) -> dict[str, str]:
    """Apply ``delta`` to live class ``members``, keeping only clean same-syllabic shifts."""
    if not delta or not members:
        return {}
    delta_key = tuple(sorted(delta.items()))
    preserves_major_place = all(feat not in delta for feat in _MAJOR_PLACE_FEATURES)
    is_liquid_rhotic_delta = delta.get("lateral") == "+" or delta.get("vibrant") == "+"
    mapping: dict[str, str] = {}
    for sym in members:
        ckey = (sym, delta_key, allow_place_preserving_fallback)
        if ckey in _SERIES_DELTA_CACHE:
            out = _SERIES_DELTA_CACHE[ckey]
        else:
            fv_s = _fast_fv(sym)
            src_syl = fv_s["syllabic"]
            # (a) Skip sym immediately if it already satisfies every feature in delta.
            if all(fv_s[k] == v for k, v in delta.items()):
                out = None
            # (c) Exclude +syllabic segments from consonant-manner rules unless delta targets vowel features.
            elif src_syl == "+" and not any(k in _VOWEL_DELTA_FEATURES for k in delta):
                out = None
            # (d) Stop -> lateral/rhotic shifts may ONLY apply to coronal stops (never b>ʙ, g>ʀ, g>ʟ).
            elif is_liquid_rhotic_delta and _is_oral_plosive(sym) and sym not in _CORONAL_STOPS_FOR_LIQUID_LIFT:
                out = None
            # (e) Iter-11 SP-A1: Consonant nasal-assimilation delta normalization & place preservation.
            elif (
                src_syl == "-"
                and delta.get("nasal") == "+"
                and delta.get("syllabic") != "+"
                and fv_s["nasal"] != "+"
                and preserves_major_place
            ):
                out = _resolve_consonant_nasal_target(sym, delta)
            else:
                eff_series_delta = (
                    _normalize_consonant_nasal_delta(delta)
                    if (src_syl == "-" and delta.get("nasal") == "+" and delta.get("syllabic") != "+")
                    else delta
                )
                out = apply_feature_delta(sym, eff_series_delta, allow_nearest_fallback=False)
                if out is None and allow_place_preserving_fallback and preserves_major_place:
                    target_fv = fv_s.with_updates(eff_series_delta)
                    pool = _ALL_VOWELS if src_syl == "+" else _ALL_CONSONANTS
                    best_sym: str | None = None
                    best_dist = 0.055
                    for cand in pool:
                        if cand == sym:
                            continue
                        if is_disallowed_exotic_synthesis(sym, cand):
                            continue
                        fv_c = BIPA_INVENTORY[cand]
                        # (b) Require fallback candidate to strictly match delta (no bogus a>æ / p>pː / ʔ>ʔː).
                        if not fv_c.matches(eff_series_delta):
                            continue
                        if any(fv_c[pf] != fv_s[pf] for pf in _MAJOR_PLACE_FEATURES):
                            continue
                        # (b2) Iter-19 SP-19.3a: Pure [±tense] vowel fallback must preserve vowel
                        #      quality (high/low/back/round), blocking a>ɘ, ɑ>ɤ, ɑ̃>ɤ̃, æ>e, ɒ>ɔ
                        #      while leaving {high:+}, {round:+}, and {long:+} fallbacks untouched.
                        if (
                            src_syl == "+"
                            and "tense" in eff_series_delta
                            and set(eff_series_delta) <= {"tense", "long", "nasal"}
                            and any(
                                fv_c[k] != fv_s[k]
                                for k in ("high", "low", "back", "round")
                            )
                        ):
                            continue
                        d = feature_vector_distance(target_fv, fv_c)
                        if d < best_dist or (d == best_dist and best_sym is not None and cand < best_sym):
                            best_dist = d
                            best_sym = cand
                    out = best_sym
                if out in _EXOTIC_MODIFIED_LARYNGEALS:
                    # Map debuccalized kʷ/kː -> ʔ or h when consistent with delta, else skip (B2.3).
                    cand_lar = "ʔ" if _fast_fv(out)["continuant"] == "-" else "h"
                    out = cand_lar if (sym != cand_lar and _fast_fv(cand_lar).matches(eff_series_delta)) else None
                elif out == "əː":
                    # Never synthesize long schwa əː: unstressed reduction yields short ə (if matching delta);
                    # lengthening skips ə.
                    if eff_series_delta.get("long") == "+":
                        out = None
                    else:
                        out = "ə" if (sym != "ə" and _fast_fv("ə").matches(eff_series_delta)) else None
                if out is not None and (
                    out == sym
                    or _fast_fv(out)["syllabic"] != src_syl
                    or is_disallowed_exotic_synthesis(sym, out)
                ):
                    out = None
            _SERIES_DELTA_CACHE[ckey] = out
        if out is not None:
            mapping[sym] = out
    return mapping


def _lift_transition_to_natural_class(
    src: str,
    dst: str,
    live_segments: Sequence[str],
) -> tuple[str, dict[str, FeatureValue], dict[str, str]] | None:
    """Promote a single transition ``src -> dst`` to the tightest natural class shifting >= 2 live segments.

    Guards:
    - Never synthesizes clicks/implosives/ejectives from pulmonic inputs or exotic outliers
      (``{ʙ, ʀ, ʟ, sʰ, zʰ, ⁿs, ⁿz, ᵐf, ᵑx}``).
    - Stop -> lateral/rhotic shifts (``d > l``, ``d > r/ɾ``) lift ONLY across coronal stops
      ``{t, d, t̪, d̪, ʈ, ɖ}`` (never ``b > ʙ``, ``g > ʀ``, ``g > ʟ``).
    - Blocks multi-segment ``$SONORANT -> [-sonorant]`` obstruentization sweeps.
    - A place-changing ``feature_delta`` lifts ONLY along the same source major-place series.
    """
    live_set = frozenset(_fast_canon(s) for s in live_segments)
    if is_disallowed_exotic_synthesis(src, dst):
        return None
    if _is_phonetically_absurd_transition(src, dst, inventory_segments=live_set):
        return None
    full_delta = _feature_delta_between(src, dst)
    if not full_delta:
        return None
    # Also test a stripped manner-only delta when secondary place/stridency co-varies (e.g. p > f -> continuant=+).
    candidate_deltas: list[dict[str, FeatureValue]] = [full_delta]
    stripped_delta = {
        k: v
        for k, v in full_delta.items()
        if k not in ("labiodental", "strident", "distributed")
    }
    if stripped_delta and stripped_delta != full_delta:
        candidate_deltas.append(stripped_delta)

    src_fv = _fast_fv(src)
    dst_fv = _fast_fv(dst)
    src_is_cons = src_fv["syllabic"] == "-"
    src_manner = major_manner_class(src)
    # Block multi-segment sonorant -> obstruent lifts (single-segment #j>dʒ / #w>gʷ stays single!).
    if src_is_cons and src_fv["sonorant"] == "+" and dst_fv["sonorant"] == "-":
        return None

    is_stop_to_liquid_rhotic = _is_oral_plosive(src) and (
        dst_fv["lateral"] == "+"
        or dst_fv["vibrant"] == "+"
        or dst in ("l", "ɭ", "ʎ", "r", "ɾ", "ɹ", "ɻ")
    )
    if is_stop_to_liquid_rhotic and src not in _CORONAL_STOPS_FOR_LIQUID_LIFT:
        return None

    # Pre-check plausibility of the seed (src, dst) pair under a canonical conditioning context
    # matching its natural trigger (intervocalic for d>l / lenition / vocalization, front vowel for palatalization).
    def _lift_pair_plausible(m_s: str, m_d: str) -> bool:
        if _is_palatalization_jump(m_s, m_d) or (
            _fast_fv(m_s)["dorsal"] == "+"
            and _fast_fv(m_d)["coronal"] == "+"
            and (_fast_fv(m_d)["strident"] == "+" or _fast_fv(m_d)["delayed_release"] == "+")
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                right_ctx=_NONLOW_FRONT_VOWEL_PRED,
                inventory_segments=live_set,
            )
        if _fast_fv(m_s)["syllabic"] == "+" and _fast_fv(m_s)["long"] == "-" and _fast_fv(m_d)["long"] == "+":
            return is_articulatory_step_plausible(
                m_s, m_d, syllable_pos="stressed", inventory_segments=live_set
            )
        if (
            (_fast_fv(m_s)["syllabic"] == "-" and _fast_fv(m_s)["voice"] == "-" and _fast_fv(m_d)["voice"] == "+")
            or (_fast_fv(m_d)["lateral"] == "+" and m_s in ("d", "d̪", "ɖ"))
            or (_fast_fv(m_d)["syllabic"] == "-" and _fast_fv(m_d)["consonantal"] == "-" and _fast_fv(m_d)["sonorant"] == "+")
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                left_ctx={"syllabic": "+"},
                right_ctx={"syllabic": "+"},
                syllable_pos="intervocalic",
                inventory_segments=live_set,
            )
        if (
            _fast_fv(m_s)["syllabic"] == "-"
            and _fast_fv(m_s)["sonorant"] == "+"
            and _fast_fv(m_s)["voice"] == "+"
            and _fast_fv(m_d)["sonorant"] == "+"
            and _fast_fv(m_d)["voice"] == "-"
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                left_ctx={"syllabic": "-", "voice": "-"},
                inventory_segments=live_set,
            )
        if (
            _fast_fv(m_s)["syllabic"] == "-"
            and _fast_fv(m_s)["consonantal"] == "-"
            and _fast_fv(m_s)["sonorant"] == "+"
            and _fast_fv(m_d)["sonorant"] == "-"
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                syllable_pos="word_initial",
                inventory_segments=live_set,
            )
        if (
            _fast_fv(m_s)["syllabic"] == "-"
            and _fast_fv(m_s)["sonorant"] == "+"
            and _fast_fv(m_s)["nasal"] == "+"
            and _fast_fv(m_s)["labial"] == "+"
            and _fast_fv(m_d)["nasal"] == "+"
            and _fast_fv(m_d)["labial"] != "+"
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                syllable_pos="word_final",
                inventory_segments=live_set,
            )
        if (
            _fast_fv(m_s)["syllabic"] == "-"
            and _fast_fv(m_d)["consonantal"] == "+"
            and _fast_fv(m_s)["round"] != "+"
            and _fast_fv(m_d)["round"] == "+"
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                right_ctx={"syllabic": "+", "round": "+"},
                inventory_segments=live_set,
            )
        if (
            _fast_fv(m_s)["syllabic"] == "-"
            and _fast_fv(m_s)["sonorant"] == "-"
            and _fast_fv(m_s)["strident"] == "+"
            and _fast_fv(m_s)["voice"] == "+"
            and _is_voiced_rhotic(m_d)
        ):
            return is_articulatory_step_plausible(
                m_s,
                m_d,
                left_ctx={"syllabic": "+"},
                right_ctx={"syllabic": "+"},
                syllable_pos="intervocalic",
                inventory_segments=live_set,
            )
        return is_articulatory_step_plausible(
            m_s, m_d, inventory_segments=live_set, allow_series_breathy=True
        )

    if not _lift_pair_plausible(src, dst):
        return None

    is_place_changing = src_is_cons and any(pf in full_delta for pf in _MAJOR_PLACE_FEATURES)
    src_place_sig = _major_place_signature(src)
    src_is_velar = src_is_cons and src_fv["dorsal"] == "+" and src_fv["back"] == "+" and src_fv["high"] == "+"

    for cls_id in _LIFT_CLASS_ORDER:
        if is_place_changing and cls_id not in _SAME_PLACE_LIFT_CLASSES:
            continue
        bundle = STANDARD_NATURAL_CLASSES[cls_id]
        if not src_fv.matches(bundle):
            continue
        # Strict same-major-manner invariance: never mix stops, affricates, fricatives, nasals, liquids, glides, vowels!
        live_members = [
            s for s in live_segments if _fast_matches(s, bundle) and major_manner_class(s) == src_manner
        ]
        if is_stop_to_liquid_rhotic:
            live_members = [s for s in live_members if s in _CORONAL_STOPS_FOR_LIQUID_LIFT]
        if is_place_changing:
            live_members = [
                s
                for s in live_members
                if _major_place_signature(s) == src_place_sig
                and (not src_is_velar or (_fast_fv(s)["back"] == "+" and _fast_fv(s)["high"] == "+"))
            ]
        if len(live_members) < 2:
            continue
        for delta in candidate_deltas:
            if src_is_cons and any(pf in delta for pf in _MAJOR_PLACE_FEATURES) and cls_id not in _SAME_PLACE_LIFT_CLASSES:
                continue
            shifted = _resolve_series_delta_mapping(live_members, delta)
            shifted = {
                m_src: m_dst
                for m_src, m_dst in shifted.items()
                if _is_standard_typological_lift_target(m_src, m_dst, live_set)
                and _lift_pair_plausible(m_src, m_dst)
            }
            if len(shifted) < 2 or src not in shifted:
                continue
            # Require at least 2 distinct output segments so series lifts stay parallel rather than collapsing to 1 segment.
            if len(set(shifted.values())) < 2:
                continue
            return cls_id, dict(delta), shifted
    return None


def _sample_conditioning_template(
    family: RuleFamily,
    priors: BundledPriors,
    rng: np.random.Generator,
    *,
    force_conditioned: bool = False,
    allow_stress_templates: bool = True,
) -> str:
    """Sample a conditioning template from ``priors.diachronica.conditioning_template_by_family``."""
    fam_templates = priors.diachronica.conditioning_template_by_family.get(family.value, {})
    supported = {
        "unconditioned",
        "V_V",
        "_#",
        "#_",
        "_[+front]",
        "_[+back]",
        "_N",
        "_C",
        "_V",
        "C_",
        "V_",
        "coda",
        "onset",
        "stressed",
        "unstressed",
    }
    items: list[tuple[str, float]] = []
    for tmpl, prob in sorted(fam_templates.items()):
        if tmpl not in supported:
            continue
        if force_conditioned and tmpl == "unconditioned":
            continue
        if not allow_stress_templates and tmpl in ("stressed", "unstressed"):
            continue
        items.append((tmpl, float(prob)))
    if not items:
        return "V_V" if force_conditioned else "unconditioned"
    weights = np.array([w for _, w in items], dtype=float)
    probs = weights / weights.sum()
    return items[int(rng.choice(len(items), p=probs))][0]


def _is_labialized_consonant(sym: str) -> bool:
    fv = _fast_fv(sym)
    return fv["syllabic"] == "-" and fv["consonantal"] == "+" and fv["round"] == "+"


def _is_w_glide(sym: str) -> bool:
    return _fast_canon(sym) in ("w", "wː", "w̥", "w̤", "w̰")


def _form_labialized_before_w_count(form: WordForm) -> int:
    slots = form.slots
    if len(slots) < 2:
        return 0
    cuts = _compound_cuts(form, True)
    cnt = 0
    for i in range(len(slots) - 1):
        if i in cuts:
            continue
        if _is_labialized_consonant(slots[i].symbol) and _is_w_glide(slots[i + 1].symbol):
            cnt += 1
    return cnt


def _rule_creates_labialized_before_w(prev_form: WordForm, new_form: WordForm) -> bool:
    return _form_labialized_before_w_count(new_form) > _form_labialized_before_w_count(prev_form)


def _vowel_delete_empties_root_morph(prev_form: WordForm, new_form: WordForm) -> bool:
    """Return True iff vowel DELETE strips any ROOT or COMPOUND_STEM morph from >=1 vowel to 0 (#286 RCD.3)."""
    root_morph_ids = {
        m.morph_id
        for m in prev_form.morphs
        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
    }
    if not root_morph_ids:
        return False
    pre_v: dict[str, int] = {}
    for sl in prev_form.slots:
        if sl.morph_id in root_morph_ids and _fast_fv(sl.symbol)["syllabic"] == "+":
            pre_v[sl.morph_id] = pre_v.get(sl.morph_id, 0) + 1
    if not pre_v:
        return False
    post_v: dict[str, int] = {}
    for sl in new_form.slots:
        if sl.morph_id in pre_v and _fast_fv(sl.symbol)["syllabic"] == "+":
            post_v[sl.morph_id] = post_v.get(sl.morph_id, 0) + 1
    return any(post_v.get(mid, 0) == 0 for mid in pre_v)


def _evaluate_candidate_homeostasis_and_info(
    rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    *,
    pre_c: frozenset[str] | None = None,
    pre_v: frozenset[str] | None = None,
    pre_counts: Mapping[str, int] | None = None,
    pre_unique_count: int | None = None,
    up_tails: Mapping[tuple[str, ...], int] | None = None,
    slot_recent_history: Mapping[str, Sequence[str]] | None = None,
    cycle_threshold: float = 0.30,
    rejection_histogram: dict[str, int] | None = None,
    strict_tail: bool = False,
    candidate_forms: Sequence[WordForm] | None = None,
) -> tuple[bool, int, int, int, float]:
    """Simulate ``rule`` on ``forms`` to verify homeostasis, floors, cycle detector, and compute ``W_info(r)``.

    Optional ``candidate_forms`` (e.g. live paradigm cells) are additionally checked for candidate-level
    ``DELETE`` zero-hidden-skip parity, per-root-morph ``>= 1`` vowel preservation, VVV+/0-C, Sinosphere
    coda safety, ``Cʷ w`` prevention, and ``SPLIT`` cluster arity without perturbing core-citation stats.

    Returns ``(passes_homeostasis, affected_forms, new_c_count, new_v_count, info_weight)``.
    """
    p_cfg = config.phonology
    min_c = p_cfg.homeostasis_min_consonants
    hard_min_c = int(min_c) if strict_tail else min(int(min_c), 7)
    min_v = p_cfg.homeostasis_min_vowels
    max_inv = p_cfg.homeostasis_max_inventory

    def _reject(reason: str, aff: int, nc: int, nv: int) -> tuple[bool, int, int, int, float]:
        if rejection_histogram is not None:
            rejection_histogram[reason] = rejection_histogram.get(reason, 0) + 1
        return False, aff, nc, nv, 0.0

    # Iter-18 SP-18.3: Belt-and-braces guard — under final stress, never allow word-final vowel
    # apocope without explicit @unstressed (or target `_stressed == "-"`).
    if (
        config.prosody_tone.stress_system == "final"
        and _is_word_final_vowel_apocope(rule)
        and rule.syllable_position != "unstressed"
        and rule.target_predicate.get("_stressed") != "-"
    ):
        return _reject(
            "final_stress_apocope_requires_unstressed",
            0,
            len(inventory.consonants),
            len(inventory.vowels),
        )

    if not forms and not candidate_forms:
        cur_c = len(inventory.consonants)
        cur_v = len(inventory.vowels)
        if rule.operation is RuleOperation.DELETE:
            is_v = rule.target_predicate.get("syllabic") == "+"
            if is_v and cur_v <= min_v:
                return _reject("min_vowels", 0, cur_c, cur_v)
            if not is_v and cur_c <= hard_min_c:
                return _reject("min_consonants", 0, cur_c, cur_v)
        return True, 1, cur_c, cur_v, 1.0

    if pre_c is None or pre_v is None or pre_counts is None:
        p_c: set[str] = set()
        p_v: set[str] = set()
        p_cnt: dict[str, int] = {}
        for f in (forms or candidate_forms or ()):
            for s in f.slots:
                sym = _fast_canon(s.symbol)
                p_cnt[sym] = p_cnt.get(sym, 0) + 1
                if _fast_fv(sym)["syllabic"] == "+":
                    p_v.add(sym)
                else:
                    p_c.add(sym)
        pre_c_set = pre_c if pre_c is not None else frozenset(p_c)
        pre_v_set = pre_v if pre_v is not None else frozenset(p_v)
        pre_counts_eff: Mapping[str, int] = pre_counts if pre_counts is not None else p_cnt
    else:
        pre_c_set = pre_c
        pre_v_set = pre_v
        pre_counts_eff = pre_counts

    track_info = rule.operation in (
        RuleOperation.DELETE,
        RuleOperation.COALESCE,
        RuleOperation.COMPENSATORY_LENGTHENING,
    )
    track_cycles = bool(slot_recent_history)
    affected_transitions: list[tuple[str, str, str]] = []
    post_surfaces: set[tuple[str, ...]] = set()
    affected_tails: list[int] = []
    pre_surfaces_for_fallback: set[tuple[str, ...]] | None = (
        set() if (track_info and pre_unique_count is None) else None
    )

    affected = 0
    post_c: set[str] = set()
    post_v: set[str] = set()
    post_counts: dict[str, int] = {}
    tmap = inventory.copy_tone_map()
    is_del_rule = rule.operation is RuleOperation.DELETE
    check_sino_apocope_coda = (
        config.preset is PresetName.TONAL_SINOSPHERE
        and _is_word_final_vowel_apocope(rule)
    )
    check_sino_sub_coda = (
        config.preset is PresetName.TONAL_SINOSPHERE
        and rule.operation is RuleOperation.SUBSTITUTE
    )
    if (
        check_sino_sub_coda
        and rule.syllable_position == "any"
        and not rule.right_context_predicate
        and not rule.right_context_predicates
        and not _is_word_initial_ctx(rule.syllable_position, rule.left_context_predicates)
        and not (
            rule.left_context_predicate and rule.left_context_predicate.get("_boundary") == "#"
        )
    ):
        for sym_sc in inventory.consonants:
            c_sc = _fast_canon(sym_sc)
            if c_sc not in SINOSPHERE_ALLOWED_CODAS:
                continue
            if not _matches_target(c_sc, rule.target_predicate, rule.target_symbols):
                continue
            out_sc = _resolve_substitute_symbol(c_sc, rule)
            if (
                out_sc is not None
                and out_sc != c_sc
                and _fast_fv(out_sc)["syllabic"] == "-"
                and out_sc not in SINOSPHERE_ALLOWED_CODAS
            ):
                return _reject(
                    "sinosphere_illegal_substitute_coda",
                    affected,
                    len(inventory.consonants),
                    len(inventory.vowels),
                )
    check_sub_lab_w = rule.operation is RuleOperation.SUBSTITUTE and (
        rule.feature_delta.get("round") == "+"
        or any(_is_labialized_consonant(v) for v in rule.explicit_mapping.values() if is_known_bipa_segment(v))
    )
    check_cons_del_vvv = (
        is_del_rule
        and (
            rule.target_predicate.get("syllabic") == "-"
            or (not rule.target_predicate and not rule.target_symbols)
            or (
                bool(rule.target_symbols)
                and any(_fast_fv(s)["syllabic"] == "-" for s in rule.target_symbols)
            )
        )
    )
    is_vowel_del_rule = is_del_rule and (
        rule.target_predicate.get("syllabic") == "+"
        or (
            bool(rule.target_symbols)
            and any(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
        )
    )
    unguarded_del_rule = rule
    del_site_stats: dict[str, int] = {
        "raw_matched_sites": 0,
        "hidden_blocked_sites": 0,
        "blocked_min_syls": 0,
        "blocked_b1_multi_vowel": 0,
        "blocked_stressed_vowel": 0,
        "blocked_min_slots": 0,
        "blocked_sole_vowel": 0,
        "matched_sites": 0,
        "blocked_sites": 0,
    }
    check_split_cluster_arity = (
        rule.operation is RuleOperation.SPLIT
        and rule.split_outputs is not None
        and all(_fast_fv(sym)["syllabic"] == "-" for sym in rule.split_outputs)
    )
    check_hard_pronounce = bool(
        rule.enforce_hard_pronounceability
        and (
            rule.operation in (RuleOperation.DELETE, RuleOperation.EPENTHESIS, RuleOperation.METATHESIS)
            or (
                rule.operation is RuleOperation.SUBSTITUTE
                and (
                    not rule.explicit_mapping
                    or any(v in LARYNGEAL_SYMBOLS for v in rule.explicit_mapping.values())
                    or rule.feature_delta.get("syllabic") == "-"
                    or any(
                        _fast_fv(s)["syllabic"] == "+" and _fast_fv(d)["syllabic"] == "-"
                        for s, d in rule.explicit_mapping.items()
                    )
                )
            )
        )
    )
    check_split_mono_vvv = (
        rule.operation is RuleOperation.SPLIT
        and (
            (
                rule.split_outputs is not None
                and sum(1 for sym in rule.split_outputs if _fast_fv(sym)["syllabic"] == "+") >= 2
            )
            or (
                rule.split_outputs is None
                and (
                    rule.target_predicate.get("syllabic") == "+"
                    or any(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
                )
            )
        )
    )
    check_initial_geminate = (
        not grammar.allow_initial_geminates
        and (
            rule.operation in (RuleOperation.DELETE, RuleOperation.METATHESIS, RuleOperation.COALESCE)
            or (
                rule.operation is RuleOperation.SUBSTITUTE
                and (
                    rule.feature_delta.get("long") == "+"
                    or any(
                        _fast_fv(v)["syllabic"] == "-" and _fast_fv(v)["long"] == "+"
                        for v in rule.explicit_mapping.values()
                    )
                )
            )
            or (
                rule.operation is RuleOperation.EPENTHESIS
                and rule.insert_symbol is not None
                and _fast_fv(rule.insert_symbol)["syllabic"] == "-"
                and _fast_fv(rule.insert_symbol)["long"] == "+"
            )
        )
    )

    def _check_form_structural_guards(form_in: WordForm, form_out: WordForm) -> str | None:
        if check_initial_geminate and form_out.slots:
            out_cuts = _compound_cuts(form_out, True)
            out_starts = [0] + [c + 1 for c in sorted(out_cuts) if c + 1 < len(form_out.slots)]
            has_out_ig = any(
                _fast_fv(form_out.slots[i].symbol)["syllabic"] == "-"
                and _fast_fv(form_out.slots[i].symbol)["long"] == "+"
                for i in out_starts
            )
            if has_out_ig:
                in_cuts = _compound_cuts(form_in, True)
                in_starts = [0] + [c + 1 for c in sorted(in_cuts) if c + 1 < len(form_in.slots)]
                has_in_ig = any(
                    _fast_fv(form_in.slots[i].symbol)["syllabic"] == "-"
                    and _fast_fv(form_in.slots[i].symbol)["long"] == "+"
                    for i in in_starts
                )
                if not has_in_ig:
                    return "initial_geminate_disallowed"
        if check_split_cluster_arity:
            check_g = SyllabificationGrammar(
                max_onset=grammar.max_onset,
                max_coda=grammar.max_coda,
                sonority_sequencing=False,
            )
            if find_phonotactic_violations(form_out.slots, form_out.boundaries, check_g):
                return "split_cluster_arity"
        if check_split_mono_vvv and _creates_monomorphemic_vvv(form_in, form_out):
            return "split_creates_monomorphemic_vvv"
        if check_hard_pronounce and _form_transition_violates_hard_pronounceability(
            form_in, form_out, grammar, operation=rule.operation
        ):
            if is_del_rule:
                return "delete_site_block_rate_exceeded"
            return "hard_pronounceability_violation"
        narrow_phono_err = _form_transition_violates_narrow_phonotactic_guards(
            form_in,
            form_out,
            rule,
            grammar,
            stress_system=config.prosody_tone.stress_system,
        )
        if narrow_phono_err is not None:
            return narrow_phono_err
        if check_sub_lab_w and _rule_creates_labialized_before_w(form_in, form_out):
            return "substitute_creates_labialized_before_w"
        if is_vowel_del_rule and _vowel_delete_empties_root_morph(form_in, form_out):
            return "delete_empties_root_morph_vowels"
        if rule.operation in (RuleOperation.COALESCE, RuleOperation.COMPENSATORY_LENGTHENING):
            in_dids = _prosodic_domain_ids(form_in)
            out_dids = _prosodic_domain_ids(form_out)
            in_dom_v: dict[int, int] = {}
            for s_i, sl in enumerate(form_in.slots):
                d_k = in_dids[s_i]
                in_dom_v[d_k] = in_dom_v.get(d_k, 0) + (
                    1 if _fast_fv(sl.symbol)["syllabic"] == "+" else 0
                )
            out_dom_v: dict[int, int] = {}
            for s_i, sl in enumerate(form_out.slots):
                d_k = out_dids[s_i]
                out_dom_v[d_k] = out_dom_v.get(d_k, 0) + (
                    1 if _fast_fv(sl.symbol)["syllabic"] == "+" else 0
                )
            for d_k, v_before in in_dom_v.items():
                if v_before >= 1 and out_dom_v.get(d_k, 0) < 1:
                    return "coalesce_empties_domain_vowels"
        if check_sino_sub_coda and form_out.slots:
            old_by_id_sc = {s.slot_id: _fast_canon(s.symbol) for s in form_in.slots}
            changed_ids_sc = {
                ns.slot_id
                for ns in form_out.slots
                if old_by_id_sc.get(ns.slot_id) != _fast_canon(ns.symbol)
            }
            if changed_ids_sc:
                syl_new_sc = syllabify_word(
                    form_out, grammar=grammar, stress_system=config.prosody_tone.stress_system
                )
                smap_sc = slot_syllable_map(syl_new_sc)
                for ns in syl_new_sc.slots:
                    if ns.slot_id not in changed_ids_sc:
                        continue
                    ns_sym = _fast_canon(ns.symbol)
                    if _fast_fv(ns_sym)["syllabic"] != "-":
                        continue
                    entry_sc = smap_sc.get(ns.slot_id)
                    if entry_sc is not None and entry_sc[1] == "coda" and ns_sym not in SINOSPHERE_ALLOWED_CODAS:
                        return "sinosphere_illegal_substitute_coda"
        if check_sino_apocope_coda and form_out.slots:
            dom_cuts = _compound_cuts(form_out, True)
            dom_end_indices = sorted(dom_cuts) + [len(form_out.slots) - 1]
            for end_i in dom_end_indices:
                if 0 <= end_i < len(form_out.slots):
                    end_sym = _fast_canon(form_out.slots[end_i].symbol)
                    if _fast_fv(end_sym)["syllabic"] == "-" and end_sym not in SINOSPHERE_ALLOWED_CODAS:
                        return "sinosphere_illegal_apocope_coda"
        return None

    def _check_form_cons_del_vvv(form_in: WordForm, raw_new_form: WordForm) -> str | None:
        old_dom_ids = _prosodic_domain_ids(form_in)
        new_dom_ids = _prosodic_domain_ids(raw_new_form)
        old_by_dom: dict[int, list[str]] = {}
        for s_i, sl in enumerate(form_in.slots):
            old_by_dom.setdefault(old_dom_ids[s_i], []).append(_fast_canon(sl.symbol))
        new_by_dom: dict[int, list[str]] = {}
        for s_i, sl in enumerate(raw_new_form.slots):
            new_by_dom.setdefault(new_dom_ids[s_i], []).append(_fast_canon(sl.symbol))
        for d_k, prev_d_syms in old_by_dom.items():
            cand_d_syms = new_by_dom.get(d_k, [])
            new_vvv, new_zero_c = _creates_new_vvv_or_zero_c_polysyllable(
                prev_d_syms, cand_d_syms
            )
            if new_vvv:
                return "delete_creates_vvv"
            if new_zero_c:
                return "delete_creates_zero_c_polysyllable"
        return None

    seen_form_ids: set[str] = set()
    for form in forms:
        seen_form_ids.add(form.form_id)
        new_form, _, changed = apply_rule_to_form(
            form,
            rule,
            grammar=grammar,
            prosody_cfg=config.prosody_tone,
            tone_map=tmap,
            _skip_pre_syllabify=bool(form.syllables),
            _skip_post_syllabify=True,
            _emit_edges=False,
            _delete_site_stats_out=(del_site_stats if is_del_rule else None),
        )
        if changed:
            if check_cons_del_vvv:
                vvv_err = _check_form_cons_del_vvv(form, new_form)
                if vvv_err is not None:
                    return _reject(vvv_err, affected, len(inventory.consonants), len(inventory.vowels))
            affected += 1
            guard_err = _check_form_structural_guards(form, new_form)
            if guard_err is not None:
                return _reject(guard_err, affected, len(inventory.consonants), len(inventory.vowels))
            if track_cycles:
                old_by_id = {s.slot_id: s.symbol for s in form.slots}
                for ns in new_form.slots:
                    old_s = old_by_id.get(ns.slot_id)
                    if old_s is not None and old_s != ns.symbol:
                        affected_transitions.append((ns.slot_id, old_s, ns.symbol))
        if track_info:
            if pre_surfaces_for_fallback is not None:
                pre_tup = tuple(_fast_canon(s.symbol) for s in form.slots)
                pre_surfaces_for_fallback.add(pre_tup)
            elif changed and up_tails is not None:
                pre_tup = tuple(_fast_canon(s.symbol) for s in form.slots)
            else:
                pre_tup = ()
            if changed and up_tails is not None:
                affected_tails.append(up_tails.get(pre_tup, 0))
            post_surfaces.add(tuple(_fast_canon(s.symbol) for s in new_form.slots))
        for slot in new_form.slots:
            sym = _fast_canon(slot.symbol)
            post_counts[sym] = post_counts.get(sym, 0) + 1
            if _fast_fv(sym)["syllabic"] == "+":
                post_v.add(sym)
            else:
                post_c.add(sym)

    # Check additional candidate_forms (e.g. live paradigm cells) strictly for parity & structural safety
    # without perturbing core-citation homeostasis counts or uniqueness-point statistics.
    if candidate_forms:
        for extra_form in candidate_forms:
            if extra_form.form_id in seen_form_ids:
                continue
            seen_form_ids.add(extra_form.form_id)
            extra_new, _, extra_changed = apply_rule_to_form(
                extra_form,
                rule,
                grammar=grammar,
                prosody_cfg=config.prosody_tone,
                tone_map=tmap,
                _skip_pre_syllabify=bool(extra_form.syllables),
                _skip_post_syllabify=True,
                _emit_edges=False,
                _delete_site_stats_out=(del_site_stats if is_del_rule else None),
            )
            if extra_changed:
                if check_cons_del_vvv:
                    vvv_err = _check_form_cons_del_vvv(extra_form, extra_new)
                    if vvv_err is not None:
                        return _reject(vvv_err, affected, len(inventory.consonants), len(inventory.vowels))
                guard_err = _check_form_structural_guards(extra_form, extra_new)
                if guard_err is not None:
                    return _reject(guard_err, affected, len(inventory.consonants), len(inventory.vowels))

    # Iter-5 RCB Zero-Tolerance Hidden-Guard Parity Check on ALL DELETE rules (0% silent-skip tolerance):
    # if ANY environment-matched site across forms U candidate_forms was silently skipped by ANY hidden
    # guard (min_slots_after, min_syls_before, B1 single-vowel, stressed-vowel, sole-vowel, or hard
    # pronounceability), reject candidate so ForwardRuleEngine achieves 100% replay parity!
    if is_del_rule:
        if del_site_stats.get("blocked_sites", 0) > 0:
            return _reject(
                "delete_site_block_rate_exceeded",
                affected,
                len(inventory.consonants),
                len(inventory.vowels),
            )
        if del_site_stats.get("hidden_blocked_sites", 0) > 0:
            b_str = del_site_stats.get("blocked_stressed_vowel", 0)
            b_tot = del_site_stats["hidden_blocked_sites"]
            if b_str > 0 and b_str == b_tot:
                reason_del = "delete_hidden_blocked_stressed"
            elif is_vowel_del_rule and (
                del_site_stats.get("blocked_sole_vowel", 0) > 0
                or del_site_stats.get("blocked_min_syls", 0) > 0
                or del_site_stats.get("blocked_min_slots", 0) > 0
            ):
                reason_del = "delete_hidden_blocked_minimality"
            else:
                reason_del = "delete_hidden_guard_blocked"
            return _reject(
                reason_del,
                affected,
                len(inventory.consonants),
                len(inventory.vowels),
            )

    if not forms:
        return True, affected, len(inventory.consonants), len(inventory.vowels), 1.0

    unattested_c = inventory.consonant_set - pre_c_set
    unattested_v = inventory.vowel_set - pre_v_set
    eff_c_set = post_c | unattested_c
    eff_v_set = post_v | unattested_v
    eff_c = len(eff_c_set)
    eff_v = len(eff_v_set)
    eff_tot = eff_c + eff_v

    if (eff_c < hard_min_c and eff_c < len(inventory.consonants)) or (
        len(post_c) < len(pre_c_set) and len(post_c) < hard_min_c
    ):
        return _reject("min_consonants", affected, eff_c, eff_v)
    if (eff_v < min_v and eff_v < len(inventory.vowels)) or (
        len(post_v) < len(pre_v_set) and len(post_v) < min_v
    ):
        return _reject("min_vowels", affected, eff_c, eff_v)
    if eff_tot > max_inv and eff_tot > inventory.size:
        return _reject("max_inventory", affected, eff_c, eff_v)

    # Cap new out-of-inventory vowel qualities introduced by a single VOWEL_HARMONY rule to <= 2.
    if rule.operation is RuleOperation.VOWEL_HARMONY:
        novel_harm_v = post_v - pre_v_set - inventory.vowel_set
        if len(novel_harm_v) > 2:
            return _reject("harmony_novel_vowel_cap", affected, eff_c, eff_v)

    # Slot-trajectory cycle detector (#241 C2).
    if track_cycles and slot_recent_history is not None and affected_transitions:
        if rule_causes_slot_trajectory_cycle(
            affected_transitions, slot_recent_history, threshold=cycle_threshold
        ):
            return _reject("slot_trajectory_cycle", affected, eff_c, eff_v)

    # Tier-(a) minimal non-degeneracy hard floors on BOTH live attested AND effective inventory
    # (or strict Tier-(a)+(b) when strict_tail=True for Martinet escapes & areal copies).
    ok_live, reason_live = validate_post_rule_inventory_floors(
        post_c | post_v,
        pre_c_set | pre_v_set,
        rule=rule,
        post_counts=post_counts,
        pre_counts=pre_counts_eff,
        strict_tail=strict_tail,
    )
    if not ok_live:
        return _reject(f"floor_live:{reason_live}", affected, eff_c, eff_v)
    ok_eff, reason_eff = validate_post_rule_inventory_floors(
        eff_c_set | eff_v_set,
        inventory.consonant_set | inventory.vowel_set,
        rule=rule,
        strict_tail=strict_tail,
    )
    if not ok_eff:
        return _reject(f"floor_eff:{reason_eff}", affected, eff_c, eff_v)

    info_w = 1.0
    if not strict_tail:
        # Tier-(b) WALS-calibrated soft tail priors on LIVE lexicon with >= 2 pre-tag cap (#277 Q1(b)).
        tail_mult, tail_tags = score_typology_tail(
            post_c | post_v,
            pre_c_set | pre_v_set,
            post_counts=post_counts,
            pre_counts=pre_counts_eff,
        )
        if tail_mult <= 0.0:
            return _reject(
                f"tail_cap:{tail_tags[0] if tail_tags else 'cap'}",
                affected,
                eff_c,
                eff_v,
            )
        info_w *= tail_mult
    if track_info and affected > 0:
        n_pre_unique = (
            pre_unique_count
            if pre_unique_count is not None
            else len(pre_surfaces_for_fallback or ())
        )
        c_hom = max(0, n_pre_unique - len(post_surfaces))
        mean_r_up = (
            float(sum(affected_tails)) / len(affected_tails)
            if affected_tails
            else 0.0
        )
        info_w *= _compute_deletion_info_multiplier(
            c_hom,
            affected,
            mean_r_up,
            float(p_cfg.wedel_functional_load_strength),
        )

    return True, affected, eff_c, eff_v, info_w


def _check_homeostasis_and_activity(
    rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    *,
    pre_c: frozenset[str] | None = None,
    pre_v: frozenset[str] | None = None,
    pre_counts: Mapping[str, int] | None = None,
    slot_recent_history: Mapping[str, Sequence[str]] | None = None,
    cycle_threshold: float = 0.30,
    rejection_histogram: dict[str, int] | None = None,
    strict_tail: bool = False,
    candidate_forms: Sequence[WordForm] | None = None,
) -> tuple[bool, int, int, int]:
    """Simulate ``rule`` on ``forms`` to verify PHOIBLE homeostasis, floors, and count affected forms.

    Returns ``(passes_homeostasis, affected_forms, new_c_count, new_v_count)``.
    """
    ok, affected, eff_c, eff_v, _ = _evaluate_candidate_homeostasis_and_info(
        rule,
        inventory,
        forms,
        config,
        grammar,
        pre_c=pre_c,
        pre_v=pre_v,
        pre_counts=pre_counts,
        slot_recent_history=slot_recent_history,
        cycle_threshold=cycle_threshold,
        rejection_histogram=rejection_histogram,
        strict_tail=strict_tail,
        candidate_forms=candidate_forms,
    )
    return ok, affected, eff_c, eff_v


def _build_candidates_for_family(
    family: RuleFamily,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
    rule_id_prefix: str,
    *,
    need_c_expansion: bool,
    need_v_expansion: bool,
    near_max_inv: bool,
    mean_word_len: float,
    granularity: Literal["all", "natural_class", "single"] = "all",
    de_submechanism: Literal["all", "delete", "comp_len", "coalesce", "epenthesis"] = "all",
    unique_words: Sequence[tuple[str, ...]] | None = None,
    live_c_pre: Sequence[str] | None = None,
    live_v_pre: Sequence[str] | None = None,
    gap_segments: frozenset[str] | None = None,
    has_palatal_no_affricate: bool | None = None,
    tension: LexiconClusterTension | None = None,
    recent_rules: Sequence[ExecutableSoundRule] = (),
    grammar: SyllabificationGrammar | None = None,
) -> list[tuple[ExecutableSoundRule, float]]:
    """Build weighted candidate ``ExecutableSoundRule``s for ``family``."""
    candidates: list[tuple[ExecutableSoundRule, float]] = []
    if live_c_pre is not None and live_v_pre is not None:
        live_c = list(live_c_pre)
        live_v = list(live_v_pre)
    else:
        attested = {_fast_canon(s.symbol) for f in forms for s in f.slots} if forms else inventory.segment_set
        live_c = sorted(inventory.consonant_set & attested) or list(inventory.consonants)
        live_v = sorted(inventory.vowel_set & attested) or list(inventory.vowels)
    live_all = live_c + live_v
    transitions = priors.diachronica.segment_transitions
    nct_by_fam = _natural_class_transitions_by_family(priors)
    wedel_k = float(config.phonology.wedel_functional_load_strength)
    stress_sys = config.prosody_tone.stress_system
    allow_stress_tmpls = stress_sys != "none"
    cand_seq = 0

    def next_rid() -> str:
        nonlocal cand_seq
        rid = f"{rule_id_prefix}_c{cand_seq:03d}"
        cand_seq += 1
        return rid

    # Cache functional-load queries within this sampling step using pre-extracted unique word tuples.
    u_words: Sequence[tuple[str, ...]] = (
        unique_words
        if unique_words is not None
        else list(dict.fromkeys(tuple(_fast_canon(s.symbol) for s in f.slots) for f in forms))
    )
    fl_cache: dict[tuple[str, str], float] = {}

    if gap_segments is None:
        gap_segments = _compute_series_gap_segments(live_all)
    if has_palatal_no_affricate is None:
        c_set = set(live_c)
        has_palatal_no_affricate = (
            any(("ʲ" in sym or sym in ("c", "ɟ")) for sym in c_set)
            and not bool(c_set & _POSTALVEOLAR_AFFRICATES)
        )

    def merger_weight_multiplier(src: str, dst: str, is_conditioned: bool) -> float:
        if dst not in inventory.segment_set:
            if near_max_inv:
                return 0.15
            if need_c_expansion or need_v_expansion:
                return 1.6
            # PHOIBLE upper-quantile homeostasis (B2): smoothly damp novel segments above median.
            return 0.90 * math.exp(-0.18 * max(0, inventory.size - 23))
        pair_key = (src, dst) if src <= dst else (dst, src)
        if pair_key not in fl_cache:
            fl_cache[pair_key] = compute_functional_load_from_words(pair_key, u_words)
        fl = fl_cache[pair_key]
        if is_conditioned:
            return math.exp(-wedel_k * 2.2 * fl)
        if need_c_expansion and _fast_fv(src)["syllabic"] == "-":
            return 0.0
        if need_v_expansion and _fast_fv(src)["syllabic"] == "+":
            return 0.0
        # Gently soften unconditioned merger suppression when inventory exceeds 25 segments.
        excess_merge = max(0, inventory.size - 25)
        eff_uncond_k = 4.0 / (1.0 + 0.11 * excess_merge)
        merge_boost = min(1.35, 1.0 + 0.035 * excess_merge)
        return merge_boost * math.exp(-wedel_k * eff_uncond_k * fl)

    def series_merger_multiplier(mapping: Mapping[str, str], is_conditioned: bool) -> float:
        """Geometric mean Wedel merger multiplier across all shifted pairs in a class rule,
        with smooth upper-quantile restraint on conditioned splits adding > 2 novel segments."""
        if not mapping:
            return 0.0
        log_sum = 0.0
        count = 0
        for s_src, s_dst in mapping.items():
            m = merger_weight_multiplier(s_src, s_dst, is_conditioned)
            if m <= 0.0:
                return 0.0
            log_sum += math.log(m)
            count += 1
        base_mult = math.exp(log_sum / max(1, count))
        if is_conditioned:
            n_novel = len(set(mapping.values()) - inventory.segment_set)
            if n_novel > 2:
                base_mult *= math.exp(-0.34 * (n_novel - 2))
        return base_mult

    prior_syncope_envs: set[tuple[object, ...]] = set()
    for prev_r in recent_rules:
        sig = _syncope_prosodic_env_signature(prev_r)
        if sig is not None:
            prior_syncope_envs.add(sig)

    def append_cand(rule: ExecutableSoundRule, raw_weight: float) -> None:
        if raw_weight <= 0.0:
            return
        sync_sig = _syncope_prosodic_env_signature(rule)
        if sync_sig is not None and sync_sig in prior_syncope_envs:
            return
        plaus_mult = _rule_plausibility_and_context_multiplier(rule, inventory, config=config)
        if plaus_mult <= 0.0:
            return
        state_mult = _state_conditioning_multiplier(
            rule,
            inventory,
            forms,
            config,
            live_c=live_c,
            live_v=live_v,
            gap_segments=gap_segments,
            has_palatal_no_affricate=has_palatal_no_affricate,
        )
        if state_mult <= 0.0:
            return
        ping_pong_mult = _anti_ping_pong_multiplier(rule, recent_rules)
        candidates.append((rule, raw_weight * plaus_mult * state_mult * ping_pong_mult))

    # --- Decommissioned Family: PROSODY_TONOGENESIS (handled by unified prosody CTMC) ---
    if family is RuleFamily.PROSODY_TONOGENESIS:
        family = RuleFamily.VOWEL_SHIFT

    # --- Special Family: DELETION_EPENTHESIS (Two-stage stratified sub-mechanisms) ---
    if family is RuleFamily.DELETION_EPENTHESIS:
        want_comp_len = de_submechanism in ("all", "comp_len")
        want_coal = de_submechanism in ("all", "coalesce")
        want_ep = de_submechanism in ("all", "epenthesis")
        want_del = de_submechanism in ("all", "delete")

        # 1. Compensatory lengthening V C > Vː Ø (min_domain_slots_after=1; sole-vowel invariant preserves nucleus).
        if want_comp_len and not near_max_inv:
            coda_triggers = [c for c in ("h", "ʔ", "s", "n", "r", "l") if c in live_c]
            short_vs_cl = [v for v in live_v if _fast_fv(v)["long"] == "-"]
            cl_map = _resolve_series_delta_mapping(short_vs_cl, {"long": "+"})
            cl_mult = series_merger_multiplier(cl_map, True) if cl_map else 1.0
            if coda_triggers and cl_mult > 0.0:
                for trig in coda_triggers:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.COMPENSATORY_LENGTHENING,
                            target_predicate={"syllabic": "+", "long": "-"},
                            feature_delta={"long": "+"},
                            second_target_predicate=_minimal_predicate_for_symbol(trig),
                            second_target_symbols=(trig,),
                            syllable_position="coda",
                            min_domain_slots_after=1,
                            description=f"Compensatory lengthening before lost coda {trig}",
                        ),
                        (2.0 if need_v_expansion else 1.2) * cl_mult,
                    )

        # 2. Coalescence (2-to-1 contraction: V + N > Ṽ, V + V > Vː; min_domain_slots_after=1 with sole-vowel guard).
        if want_coal and not near_max_inv:
            nasal_live = [c for c in live_c if _fast_fv(c)["nasal"] == "+"]
            if nasal_live:
                oral_vs_coal = [v for v in live_v if _fast_fv(v)["nasal"] == "-"]
                vn_map = _resolve_series_delta_mapping(oral_vs_coal, {"nasal": "+"})
                vn_mult = series_merger_multiplier(vn_map, True) if vn_map else 1.0
                if vn_mult > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.COALESCE,
                            target_predicate={"syllabic": "+", "nasal": "-"},
                            feature_delta={"nasal": "+"},
                            second_target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
                            right_context_predicate={"syllabic": "-"},
                            allow_nearest_fallback=False,
                            min_domain_slots_after=1,
                            description="Pre-consonantal vowel-nasal coalescence V N > Ṽ / _ C",
                        ),
                        1.4 * vn_mult,
                    )
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.COALESCE,
                            target_predicate={"syllabic": "+", "nasal": "-"},
                            feature_delta={"nasal": "+"},
                            second_target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
                            syllable_position="word_final",
                            allow_nearest_fallback=False,
                            min_domain_slots_after=1,
                            description="Word-final vowel-nasal coalescence V N > Ṽ / _ #",
                        ),
                        1.2 * vn_mult,
                    )
            # Feature-blending hiatus vowel coalescence (a+i/i+a > eː/e, a+u/u+a > oː/o, V_i+V_i > V_iː/V_i)
            # plus prevocalic glide formation (i > j / _ $VOWEL, u > w / _ $VOWEL).
            live_v_set_coal = set(live_v)
            inv_has_long_v = any(_fast_fv(v)["long"] == "+" for v in inventory.vowels)
            e_out = "eː" if inv_has_long_v else "e"
            o_out = "oː" if inv_has_long_v else "o"
            for v1, v2, v_out, desc_hi in (
                ("a", "i", e_out, f"Hiatus vowel coalescence a + i > {e_out}"),
                ("i", "a", e_out, f"Hiatus vowel coalescence i + a > {e_out}"),
                ("a", "u", o_out, f"Hiatus vowel coalescence a + u > {o_out}"),
                ("u", "a", o_out, f"Hiatus vowel coalescence u + a > {o_out}"),
            ):
                if v1 in live_v_set_coal and v2 in live_v_set_coal and is_known_bipa_segment(v_out):
                    m_hi = merger_weight_multiplier(v1, v_out, True)
                    if m_hi > 0.0:
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.COALESCE,
                                target_predicate=_minimal_predicate_for_symbol(v1),
                                target_symbols=(v1,),
                                second_target_predicate=_minimal_predicate_for_symbol(v2),
                                second_target_symbols=(v2,),
                                explicit_mapping={f"{v1}+{v2}": v_out},
                                allow_nearest_fallback=False,
                                min_domain_slots_after=1,
                                description=desc_hi,
                            ),
                            0.65 * m_hi,
                        )
            short_vs_hiatus = [v for v in live_v if _fast_fv(v)["long"] == "-"]
            for sv_h in short_vs_hiatus:
                sv_out = (
                    apply_feature_delta(sv_h, {"long": "+"}, allow_nearest_fallback=False)
                    if inv_has_long_v
                    else sv_h
                )
                if sv_out is None:
                    sv_out = sv_h
                m_eq = merger_weight_multiplier(sv_h, sv_out, True) if sv_out != sv_h else 1.0
                if m_eq > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.COALESCE,
                            target_predicate=_minimal_predicate_for_symbol(sv_h),
                            target_symbols=(sv_h,),
                            second_target_predicate=_minimal_predicate_for_symbol(sv_h),
                            second_target_symbols=(sv_h,),
                            explicit_mapping={f"{sv_h}+{sv_h}": sv_out},
                            allow_nearest_fallback=False,
                            min_domain_slots_after=1,
                            description=f"Identical hiatus vowel contraction {sv_h} + {sv_h} > {sv_out}",
                        ),
                        0.40 * m_eq,
                    )
            for hi_v, glide_out in (("i", "j"), ("u", "w")):
                if hi_v in live_v_set_coal:
                    m_gl = merger_weight_multiplier(hi_v, glide_out, True)
                    if m_gl > 0.0:
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.SUBSTITUTE,
                                target_predicate=_minimal_predicate_for_symbol(hi_v),
                                target_symbols=(hi_v,),
                                explicit_mapping={hi_v: glide_out},
                                right_context_predicate={"syllabic": "+"},
                                allow_nearest_fallback=False,
                                description=f"Prevocalic glide formation {hi_v} > {glide_out} / _ $VOWEL",
                            ),
                            0.55 * m_gl,
                        )

        # 3. Epenthesis (filtered strictly to vowels, glides/laryngeals in #_V / V_V, and homorganic excrescent stops).
        if want_ep:
            allowed_ep_vowels = frozenset({"ə", "i", "u", "e", "a", "ɨ", "o"})
            allowed_ep_glides_lars = frozenset({"j", "w", "ʔ", "h"})
            anap_mult = tension.anaptyxis_cand_mult if tension is not None else 1.0

            ep_v_pool = [
                (canonicalize_bipa_token(sym), float(info.get("prob", 0.05)))
                for sym, info in sorted(priors.diachronica.epenthesis_segments.items())
                if is_known_bipa_segment(sym)
                and canonicalize_bipa_token(sym) in allowed_ep_vowels
                and (canonicalize_bipa_token(sym) in live_v or canonicalize_bipa_token(sym) in ("ə", "i", "u", "a"))
            ]
            if not ep_v_pool:
                ep_v_pool = [(v, 1.0) for v in live_v if v in allowed_ep_vowels] or [("ə", 1.0)]
            ep_vw = np.array([w for _, w in ep_v_pool], dtype=float)
            ep_vp = ep_vw / ep_vw.sum()
            for _ in range(2):
                ins_v = ep_v_pool[int(rng.choice(len(ep_v_pool), p=ep_vp))][0]
                if config.preset is not PresetName.TONAL_SINOSPHERE:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.EPENTHESIS,
                            target_predicate={"syllabic": "-"},
                            right_context_predicate={"syllabic": "-"},
                            insert_symbol=ins_v,
                            insert_side="after",
                            max_domain_slots_before=None,
                            description=f"Anaptyctic vowel {ins_v} breaking CC cluster",
                        ),
                        1.5 * anap_mult,
                    )
                if not (
                    config.preset is PresetName.TONAL_SINOSPHERE
                    or inventory.tone_regime is ToneRegime.COMPLEX
                ):
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.EPENTHESIS,
                            target_predicate={"syllabic": "-"},
                            syllable_position="word_final",
                            insert_symbol=ins_v,
                            insert_side="after",
                            max_domain_slots_before=None,
                            description=f"Paragogic vowel {ins_v} repairing word-final coda",
                        ),
                        1.1 if mean_word_len < float(config.phonology.target_word_length_segments) else 0.65,
                    )

            # Glides and laryngeals strictly in hiatus (V _ V) or word-initial prothesis (# _ V).
            ep_gl_pool = [
                (canonicalize_bipa_token(sym), float(info.get("prob", 0.05)))
                for sym, info in sorted(priors.diachronica.epenthesis_segments.items())
                if is_known_bipa_segment(sym)
                and canonicalize_bipa_token(sym) in allowed_ep_glides_lars
            ]
            if ep_gl_pool:
                ep_gw = np.array([w for _, w in ep_gl_pool], dtype=float)
                ep_gp = ep_gw / ep_gw.sum()
                ins_gl = ep_gl_pool[int(rng.choice(len(ep_gl_pool), p=ep_gp))][0]
                append_cand(
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.DELETION_EPENTHESIS,
                        operation=RuleOperation.EPENTHESIS,
                        target_predicate={"syllabic": "+"},
                        right_context_predicate={"syllabic": "+"},
                        insert_symbol=ins_gl,
                        insert_side="after",
                        max_domain_slots_before=None,
                        description=f"Hiatus-breaking epenthesis of {ins_gl}",
                    ),
                    0.95,
                )
                append_cand(
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.DELETION_EPENTHESIS,
                        operation=RuleOperation.EPENTHESIS,
                        target_predicate={"syllabic": "+"},
                        syllable_position="word_initial",
                        insert_symbol=ins_gl,
                        insert_side="before",
                        max_domain_slots_before=None,
                        description=f"Word-initial prothetic {ins_gl} before vowel",
                    ),
                    0.70 if mean_word_len < float(config.phonology.target_word_length_segments) else 0.35,
                )

            # Homorganic excrescent stops ONLY in exact nasal + coronal/labial fricative clusters.
            live_c_set_ep = set(live_c)
            for nas_sym, exc_stop, fric_pred, desc_txt in (
                ("m", "b", {"syllabic": "-", "sonorant": "-", "continuant": "+"}, "Excrescent b in m _ fricative"),
                ("n", "t", {"syllabic": "-", "sonorant": "-", "continuant": "+", "coronal": "+", "strident": "+"}, "Excrescent t in n _ sibilant"),
                ("ŋ", "k", {"syllabic": "-", "sonorant": "-", "continuant": "+", "coronal": "+", "strident": "+"}, "Excrescent k in ŋ _ sibilant"),
            ):
                if nas_sym in live_c_set_ep and exc_stop in live_c_set_ep:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.EPENTHESIS,
                            target_predicate=_minimal_predicate_for_symbol(nas_sym),
                            target_symbols=(nas_sym,),
                            right_context_predicate=dict(fric_pred),
                            insert_symbol=exc_stop,
                            insert_side="after",
                            max_domain_slots_before=None,
                            description=desc_txt,
                        ),
                        0.30,
                    )

        # 4. Conditioned deletion (single-site syncope, apocope, coda/cluster reduction).
        if want_del:
            include_class_del = granularity in ("all", "natural_class")
            include_single_del = granularity in ("all", "single")
            simpl_mult = tension.simplification_cand_mult if tension is not None else 1.0

            if include_class_del:
                # 4a. Compiled Diachronica natural-class deletion priors
                for entry in nct_by_fam.get(RuleFamily.DELETION_EPENTHESIS, ()):
                    if entry.operation != "delete":
                        continue
                    cls_id = entry.source_class_id
                    bundle = STANDARD_NATURAL_CLASSES[cls_id]
                    live_members = [s for s in live_all if _fast_matches(s, bundle)]
                    if len(live_members) < 2:
                        continue
                    is_v_cls = bundle.get("syllabic") == "+"
                    if is_v_cls and need_v_expansion:
                        continue
                    if not is_v_cls and need_c_expansion:
                        continue
                    left_p = dict(STANDARD_NATURAL_CLASSES[entry.left_class_id]) if entry.left_class_id else {}
                    right_p = dict(STANDARD_NATURAL_CLASSES[entry.right_class_id]) if entry.right_class_id else {}
                    syl_pos: SyllablePosition = entry.syllable_position
                    # Skip unconditioned broad-class deletions (except LARYNGEAL).
                    if syl_pos == "any" and not left_p and not right_p and cls_id != "LARYNGEAL":
                        continue
                    # Protect word-initial onsets: only allow initial deletion with a cluster context.
                    if syl_pos == "word_initial" and not right_p:
                        continue
                    min_slots, min_syls = _calibrate_delete_minimality_gates(bundle, (), syl_pos, rng)
                    l_multi: tuple[dict[str, str], ...] = ()
                    r_multi: tuple[dict[str, str], ...] = ()
                    # Upgrade ALL compiled natural-class vowel deletions (incl. syl_pos="any" C_C)
                    # to single-site stress-anchored, edge-anchored, or apocope templates (B1 + Iter-5 RCB).
                    # Minimality gates stay (1, 1) because the DSL environment itself encodes the syllable anchor!
                    # Iter-18 SP-18.3: Keep "unstressed" whenever allow_stress_tmpls is True (incl. final stress).
                    apocope_syl_pos: SyllablePosition = (
                        "unstressed" if allow_stress_tmpls else "word_final"
                    )
                    if is_v_cls:
                        if syl_pos == "word_final":
                            l_multi = ({"syllabic": "+"}, {"syllabic": "-"})
                            r_multi = ({"_boundary": "#"},)
                            left_p = {}
                            right_p = {}
                            syl_pos = apocope_syl_pos
                        elif allow_stress_tmpls:
                            syl_pos = "unstressed"
                            if float(rng.random()) < 0.60:
                                l_multi = ({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"})
                                r_multi = ({"syllabic": "-"}, {"syllabic": "+"})
                            else:
                                l_multi = ({"syllabic": "+"}, {"syllabic": "-"})
                                r_multi = ({"syllabic": "-"}, {"syllabic": "+", "_stressed": "+"})
                            left_p = {}
                            right_p = {}
                        else:
                            if syl_pos == "unstressed":
                                continue
                            syl_pos = "any"
                            if float(rng.random()) < 0.50:
                                l_multi = (
                                    {"_boundary": "#"},
                                    {"syllabic": "-"},
                                    {"syllabic": "+"},
                                    {"syllabic": "-"},
                                )
                                r_multi = ({"syllabic": "-"}, {"syllabic": "+"})
                            else:
                                l_multi = ({"syllabic": "+"}, {"syllabic": "-"})
                                r_multi = ({"syllabic": "-"}, {"syllabic": "+"}, {"_boundary": "#"})
                            left_p = {}
                            right_p = {}
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.DELETE,
                            target_predicate=(
                                {**dict(bundle), "long": "-"} if is_v_cls else dict(bundle)
                            ),
                            left_context_predicate=left_p,
                            right_context_predicate=right_p,
                            left_context_predicates=l_multi,
                            right_context_predicates=r_multi,
                            syllable_position=syl_pos,
                            min_domain_slots_after=min_slots,
                            min_domain_syllables_before=min_syls,
                            description=f"Natural-class deletion ${cls_id} > Ø ({syl_pos})",
                        ),
                        max(1e-4, float(entry.weight)) * 12.0,
                    )

                # 4b. Single-site syncope & apocope templates (never blind $VOWEL > Ø / unstressed, always [-long]!)
                if not need_v_expansion:
                    short_v_pred: dict[str, FeatureValue] = {"syllabic": "+", "long": "-"}
                    short_high_v_pred: dict[str, FeatureValue] = {"syllabic": "+", "high": "+", "long": "-"}
                    apocope_pos_4b: SyllablePosition = (
                        "unstressed" if allow_stress_tmpls else "word_final"
                    )
                    if allow_stress_tmpls:
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(short_v_pred),
                                left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
                                right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
                                syllable_position="unstressed",
                                min_domain_slots_after=1,
                                min_domain_syllables_before=1,
                                description="Post-tonic single-site syncope ([-long] V > Ø / ˈV C _ C V)",
                            ),
                            0.24,
                        )
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(short_v_pred),
                                left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
                                right_context_predicates=({"syllabic": "-"}, {"syllabic": "+", "_stressed": "+"}),
                                syllable_position="unstressed",
                                min_domain_slots_after=1,
                                min_domain_syllables_before=1,
                                description="Pre-tonic single-site syncope ([-long] V > Ø / V C _ C ˈV)",
                            ),
                            0.18,
                        )
                        if len([v for v in live_v if _fast_matches(v, short_high_v_pred)]) >= 2:
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.DELETION_EPENTHESIS,
                                    operation=RuleOperation.DELETE,
                                    target_predicate=dict(short_high_v_pred),
                                    left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
                                    right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
                                    syllable_position="unstressed",
                                    min_domain_slots_after=1,
                                    min_domain_syllables_before=1,
                                    description="Post-tonic high-vowel syncope ([-long] $HIGH_VOWEL > Ø / ˈV C _ C V)",
                                ),
                                0.28,
                            )
                    else:
                        # Edge-anchored single-site medial syncope when stress_system == "none".
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(short_v_pred),
                                left_context_predicates=({"_boundary": "#"}, {"syllabic": "-"}, {"syllabic": "+"}, {"syllabic": "-"}),
                                right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
                                syllable_position="any",
                                min_domain_slots_after=1,
                                min_domain_syllables_before=1,
                                description="Edge-anchored medial syncope ([-long] V > Ø / # C V C _ C V)",
                            ),
                            0.18,
                        )
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(short_v_pred),
                                left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
                                right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}, {"_boundary": "#"}),
                                syllable_position="any",
                                min_domain_slots_after=1,
                                min_domain_syllables_before=1,
                                description="Penultimate medial syncope ([-long] V > Ø / V C _ C V #)",
                            ),
                            0.18,
                        )
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.DELETE,
                            target_predicate=dict(short_v_pred),
                            left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
                            right_context_predicates=({"_boundary": "#"},),
                            syllable_position=apocope_pos_4b,
                            min_domain_slots_after=1,
                            min_domain_syllables_before=1,
                            description=(
                                "Word-final unstressed vowel apocope ([-long] V > Ø / V C _ @unstressed #)"
                                if apocope_pos_4b == "unstressed"
                                else "Word-final vowel apocope ([-long] V > Ø / V C _ #)"
                            ),
                        ),
                        0.30,
                    )

                if not need_c_expansion:
                    for cls_id, pos_choice, base_w in (
                        ("LARYNGEAL", "coda", 0.36),
                        ("GLIDE", "coda", 0.24),
                        ("VOICELESS_STOP", "word_final", 0.26),
                        ("FRICATIVE", "word_final", 0.24),
                        ("NASAL", "word_final", 0.24),
                    ):
                        bundle = STANDARD_NATURAL_CLASSES[cls_id]
                        if len([c for c in live_c if _fast_matches(c, bundle)]) < 2:
                            continue
                        pos_val: SyllablePosition = pos_choice  # type: ignore[assignment]
                        min_slots, min_syls = _calibrate_delete_minimality_gates(bundle, (), pos_val, rng)
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(bundle),
                                syllable_position=pos_val,
                                min_domain_slots_after=min_slots,
                                min_domain_syllables_before=min_syls,
                                description=f"Class coda/final loss ${cls_id} > Ø ({pos_val})",
                            ),
                            base_w,
                        )
                    # Targeted medial CCC simplification (C > Ø / C _ C) boosted by cluster tension.
                    min_slots_cl, min_syls_cl = _calibrate_delete_minimality_gates(
                        STANDARD_NATURAL_CLASSES["CONSONANT"], (), "any", rng
                    )
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.DELETE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["CONSONANT"]),
                            left_context_predicate={"syllabic": "-"},
                            right_context_predicate={"syllabic": "-"},
                            min_domain_slots_after=min_slots_cl,
                            min_domain_syllables_before=min_syls_cl,
                            description="Medial cluster simplification ($CONSONANT > Ø / C _ C)",
                        ),
                        0.34 * simpl_mult,
                    )
                    # Iter-5 RCB.2: Pre-consonantal post-vocalic coda C1 deletion ($VOWEL _ $OBSTRUENT / $CONSONANT)
                    # replacing generic post-consonantal onset deletion ($CONSONANT > Ø / C _).
                    # Drops unreleased coda C1 (g e n . t u -> g e . t u, m o p . k e -> m o . k e)
                    # without touching word-initial #tw-/#pl- onsets and with 100% ForwardRuleEngine parity!
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.DELETE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["CONSONANT"]),
                            left_context_predicate={"syllabic": "+"},
                            right_context_predicate={"syllabic": "-", "sonorant": "-"},
                            min_domain_slots_after=min_slots_cl,
                            min_domain_syllables_before=min_syls_cl,
                            description="Pre-obstruent coda cluster reduction ($CONSONANT > Ø / $VOWEL _ $OBSTRUENT)",
                        ),
                        0.24 * min(2.5, simpl_mult),
                    )
                    if grammar is None or grammar.max_onset <= 1:
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=dict(STANDARD_NATURAL_CLASSES["CONSONANT"]),
                                left_context_predicate={"syllabic": "+"},
                                right_context_predicate={"syllabic": "-"},
                                min_domain_slots_after=min_slots_cl,
                                min_domain_syllables_before=min_syls_cl,
                                description="Pre-consonantal coda cluster reduction ($CONSONANT > Ø / $VOWEL _ $CONSONANT)",
                            ),
                            0.18 * min(2.5, simpl_mult),
                        )

            if include_single_del:
                del_probs = priors.diachronica.deletion_segments
                if not need_c_expansion:
                    for seg in live_c:
                        d_entry = del_probs.get(seg)
                        w = float(d_entry["prob"]) if d_entry is not None else 0.005
                        pos_c: SyllablePosition = "word_final" if rng.random() < 0.65 else "coda"
                        pred_c = _minimal_predicate_for_symbol(seg)
                        min_slots, min_syls = _calibrate_delete_minimality_gates(pred_c, (seg,), pos_c, rng)
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=pred_c,
                                target_symbols=(seg,),
                                syllable_position=pos_c,
                                min_domain_slots_after=min_slots,
                                min_domain_syllables_before=min_syls,
                                description=f"Loss of {seg} in {pos_c} position",
                            ),
                            w * 8.0,
                        )
                        # B1.1: Organic weak-segment intervocalic & word-initial consonant deletion
                        # strictly within the whitelists (low weight for {ɾ, l} per #271 B1.1).
                        if seg in _INTERVOCALIC_CONSONANT_DELETE_WHITELIST:
                            iv_w = w * (1.8 if seg in ("ɾ", "l") else 4.5)
                            ms_iv, msy_iv = _calibrate_delete_minimality_gates(
                                pred_c, (seg,), "intervocalic", rng
                            )
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.DELETION_EPENTHESIS,
                                    operation=RuleOperation.DELETE,
                                    target_predicate=pred_c,
                                    target_symbols=(seg,),
                                    left_context_predicate={"syllabic": "+"},
                                    right_context_predicate={"syllabic": "+"},
                                    syllable_position="intervocalic",
                                    min_domain_slots_after=ms_iv,
                                    min_domain_syllables_before=msy_iv,
                                    description=f"Intervocalic loss of weak {seg}",
                                ),
                                iv_w,
                            )
                        if seg in _WORD_INITIAL_CONSONANT_DELETE_WHITELIST:
                            ms_wi, msy_wi = _calibrate_delete_minimality_gates(
                                pred_c, (seg,), "word_initial", rng
                            )
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.DELETION_EPENTHESIS,
                                    operation=RuleOperation.DELETE,
                                    target_predicate=pred_c,
                                    target_symbols=(seg,),
                                    syllable_position="word_initial",
                                    min_domain_slots_after=ms_wi,
                                    min_domain_syllables_before=msy_wi,
                                    description=f"Word-initial loss of weak {seg}",
                                ),
                                w * 3.0,
                            )
                if not need_v_expansion:
                    apocope_pos_sg: SyllablePosition = (
                        "unstressed" if allow_stress_tmpls else "word_final"
                    )
                    for v_seg in live_v:
                        # Require [-long] on unstressed syncope/apocope vowel deletion targets (no eː > Ø!).
                        if _fast_fv(v_seg)["long"] == "+":
                            continue
                        d_entry = del_probs.get(v_seg)
                        w = float(d_entry["prob"]) if d_entry is not None else 0.004
                        use_syncope = allow_stress_tmpls and float(rng.random()) < 0.60
                        pred_v = _minimal_predicate_for_symbol(v_seg)
                        if use_syncope:
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.DELETION_EPENTHESIS,
                                    operation=RuleOperation.DELETE,
                                    target_predicate=pred_v,
                                    target_symbols=(v_seg,),
                                    left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
                                    right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
                                    syllable_position="unstressed",
                                    min_domain_slots_after=1,
                                    min_domain_syllables_before=1,
                                    description=f"Post-tonic syncope of {v_seg}",
                                ),
                                w * 4.0,
                            )
                        else:
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.DELETION_EPENTHESIS,
                                    operation=RuleOperation.DELETE,
                                    target_predicate=pred_v,
                                    target_symbols=(v_seg,),
                                    left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
                                    right_context_predicates=({"_boundary": "#"},),
                                    syllable_position=apocope_pos_sg,
                                    min_domain_slots_after=1,
                                    min_domain_syllables_before=1,
                                    description=f"Word-final apocope of {v_seg}",
                                ),
                                w * 4.5,
                            )

        return candidates

    include_natural_class = granularity in ("all", "natural_class")
    include_single = granularity in ("all", "single")

    def _needs_front_trigger_pair(s_sym: str, d_sym: str) -> bool:
        if _is_palatalization_jump(s_sym, d_sym):
            return True
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        if (
            fv_s["syllabic"] == "-"
            and fv_s["dorsal"] == "+"
            and not (
                "ʲ" in s_sym
                or s_sym in ("c", "ɟ", "ɲ", "ç", "ʝ", "ʎ")
                or (fv_s["back"] in ("-", "0") and fv_s["high"] == "+")
            )
            and fv_d["coronal"] == "+"
            and (fv_d["strident"] == "+" or fv_d["delayed_release"] == "+")
        ):
            return True
        return False

    def _needs_lenition_ctx_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        if s_sym in ("d", "d̪", "ɖ") and fv_d["lateral"] == "+":
            return True
        if (
            fv_s["syllabic"] == "-"
            and fv_d["syllabic"] == "-"
            and fv_d["consonantal"] == "-"
            and fv_d["sonorant"] == "+"
            and not (s_sym == "ʎ" and d_sym == "j")
        ):
            return True
        return False

    def _is_obstruent_voicing_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "-"
            and fv_s["sonorant"] == "-"
            and fv_s["voice"] == "-"
            and fv_d["sonorant"] == "-"
            and fv_d["voice"] == "+"
        )

    def _is_consonant_voicing_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "-"
            and fv_d["syllabic"] == "-"
            and fv_s["voice"] == "-"
            and fv_d["voice"] == "+"
        )

    def _is_consonant_devoicing_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "-"
            and fv_d["syllabic"] == "-"
            and fv_s["voice"] == "+"
            and fv_d["voice"] == "-"
        )

    def _is_sonorant_devoicing_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "-"
            and fv_s["sonorant"] == "+"
            and fv_s["voice"] == "+"
            and fv_d["syllabic"] == "-"
            and fv_d["sonorant"] == "+"
            and fv_d["voice"] == "-"
        )

    def _is_glide_fortition_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "-"
            and fv_s["consonantal"] == "-"
            and fv_s["sonorant"] == "+"
            and fv_d["syllabic"] == "-"
            and fv_d["sonorant"] == "-"
            and fv_d["consonantal"] == "+"
        )

    def _is_vowel_lengthening_pair(s_sym: str, d_sym: str) -> bool:
        fv_s = _fast_fv(s_sym)
        fv_d = _fast_fv(d_sym)
        return (
            fv_s["syllabic"] == "+"
            and fv_s["long"] == "-"
            and fv_d["syllabic"] == "+"
            and fv_d["long"] == "+"
        )

    # --- Natural-Class Prior Candidates (`priors.diachronica.natural_class_transitions`) ---
    if include_natural_class:
        for entry in nct_by_fam.get(family, ()):
            if entry.operation != "substitute" or not entry.feature_delta:
                continue
            cls_id = entry.source_class_id
            bundle = (
                dict(_VELAR_TARGET_PRED)
                if (cls_id == "DORSAL" and family is RuleFamily.PALATALIZATION)
                else dict(STANDARD_NATURAL_CLASSES[cls_id])
            )
            live_members = [s for s in live_all if _fast_matches(s, bundle)]
            if len(live_members) < 2:
                continue
            # Strict Same-Major-Manner Class Invariance: partition live_members by major_manner_class.
            by_manner: dict[str, list[str]] = {}
            for s_mem in live_members:
                by_manner.setdefault(major_manner_class(s_mem), []).append(s_mem)
            was_cross_manner = len(by_manner) > 1
            for _manner_grp, part_members in sorted(by_manner.items()):
                if len(part_members) < 2:
                    continue
                shifted_raw = _resolve_series_delta_mapping(part_members, entry.feature_delta)
                if len(shifted_raw) < 2:
                    continue
                left_p = (
                    dict(_NONLOW_FRONT_VOWEL_PRED)
                    if entry.left_class_id == "FRONT_VOWEL"
                    else (dict(STANDARD_NATURAL_CLASSES[entry.left_class_id]) if entry.left_class_id else {})
                )
                right_p = (
                    dict(_NONLOW_FRONT_VOWEL_PRED)
                    if entry.right_class_id == "FRONT_VOWEL"
                    else (dict(STANDARD_NATURAL_CLASSES[entry.right_class_id]) if entry.right_class_id else {})
                )
                syl_pos_nct: SyllablePosition = entry.syllable_position
                if not allow_stress_tmpls and syl_pos_nct in ("stressed", "unstressed"):
                    continue
                is_cond_nct = bool(left_p or right_p or syl_pos_nct != "any")
                is_v_shift = bundle.get("syllabic") == "+"
                force_cond_nct = (need_c_expansion and not is_v_shift) or (need_v_expansion and is_v_shift)
                has_c_voi_nct = any(_is_consonant_voicing_pair(sk, dv) for sk, dv in shifted_raw.items())
                has_c_dev_nct = any(_is_consonant_devoicing_pair(sk, dv) for sk, dv in shifted_raw.items())
                if has_c_voi_nct and not has_c_dev_nct:
                    left_p, right_p = _tighten_consonant_voicing_context_predicates(
                        left_p, right_p, voice_delta="+"
                    )
                elif has_c_dev_nct and not has_c_voi_nct:
                    left_p, right_p = _tighten_consonant_voicing_context_predicates(
                        left_p, right_p, voice_delta="-"
                    )
                if any(_needs_front_trigger_pair(sk, dv) for sk, dv in shifted_raw.items()):
                    if not (_pred_is_front_or_palatal_trigger(left_p) or _pred_is_front_or_palatal_trigger(right_p)):
                        left_p, right_p, syl_pos_nct = _template_to_context("_[+front]")
                        is_cond_nct = True
                elif any(_needs_lenition_ctx_pair(sk, dv) for sk, dv in shifted_raw.items()):
                    if not (
                        _is_intervocalic_ctx(syl_pos_nct, left_p, right_p)
                        or _is_word_final_or_coda_ctx(syl_pos_nct)
                    ):
                        left_p, right_p, syl_pos_nct = _template_to_context("V_V")
                        is_cond_nct = True
                elif any(_is_obstruent_voicing_pair(sk, dv) for sk, dv in shifted_raw.items()):
                    if not (
                        _is_intervocalic_ctx(syl_pos_nct, left_p, right_p)
                        or _pred_is_voiced_or_nasal_consonant(left_p)
                        or _pred_is_voiced_or_nasal_consonant(right_p)
                    ):
                        left_p, right_p, syl_pos_nct = _template_to_context("V_V")
                        is_cond_nct = True
                elif any(_is_vowel_lengthening_pair(sk, dv) for sk, dv in shifted_raw.items()):
                    if not is_cond_nct or syl_pos_nct == "unstressed":
                        syl_pos_nct = "stressed" if allow_stress_tmpls else "word_final"
                        left_p, right_p = {}, {}
                        is_cond_nct = True
                elif any(
                    _fast_fv(sk)["syllabic"] == "-"
                    and _fast_fv(dv)["consonantal"] == "+"
                    and _fast_fv(sk)["round"] != "+"
                    and _fast_fv(dv)["round"] == "+"
                    for sk, dv in shifted_raw.items()
                ):
                    if not (_pred_is_round_vowel_or_glide(left_p) or _pred_is_round_vowel_or_glide(right_p)):
                        left_p, right_p, syl_pos_nct = {}, {"syllabic": "+", "round": "+"}, "any"
                        is_cond_nct = True
                elif force_cond_nct and not is_cond_nct:
                    tmpl_nct = _sample_conditioning_template(
                        family,
                        priors,
                        rng,
                        force_conditioned=True,
                        allow_stress_templates=allow_stress_tmpls,
                    )
                    left_p, right_p, syl_pos_nct = _template_to_context(tmpl_nct)
                    is_cond_nct = bool(left_p or right_p or syl_pos_nct != "any")

                if has_c_voi_nct and not has_c_dev_nct:
                    left_p, right_p = _tighten_consonant_voicing_context_predicates(
                        left_p, right_p, voice_delta="+"
                    )
                elif has_c_dev_nct and not has_c_voi_nct:
                    left_p, right_p = _tighten_consonant_voicing_context_predicates(
                        left_p, right_p, voice_delta="-"
                    )

                has_vowel_round_nct = any(
                    _fast_fv(sk)["syllabic"] == "+"
                    and _fast_fv(dv)["syllabic"] == "+"
                    and _fast_fv(sk)["round"] != "+"
                    and _fast_fv(dv)["round"] == "+"
                    for sk, dv in shifted_raw.items()
                )
                if has_vowel_round_nct:
                    left_p, right_p = _tighten_vowel_rounding_context_predicates(
                        left_p, right_p, is_vowel_rounding=True
                    )

                shifted = {
                    sk: dv
                    for sk, dv in shifted_raw.items()
                    if is_articulatory_step_plausible(
                        sk,
                        dv,
                        left_ctx=left_p or None,
                        right_ctx=right_p or None,
                        syllable_pos=syl_pos_nct,
                        inventory_segments=inventory.active_segment_set,
                    )
                }
                if len(shifted) < 2:
                    continue
                # Avoid degenerate all-to-1 collapses unless backed by explicit sample_pairs.
                if len(set(shifted.values())) < 2 and not entry.sample_pairs:
                    continue
                s_mult = series_merger_multiplier(shifted, is_cond_nct)
                if s_mult <= 0.0:
                    continue
                # Strict RC1(a) pruning parity: whenever manner-partitioned or any member pruned,
                # emit explicit target_symbols so explicit_mapping & dsl_projection project {a, b} > {c, d},
                # and regenerate DSL/family/description so all metadata stays synchronized (#286 RCA).
                was_pruned = was_cross_manner or (set(shifted) != set(live_members))
                eff_target_syms = (
                    tuple(sorted(shifted))
                    if was_pruned
                    else _tighten_target_symbols(bundle, shifted, live_all)
                )
                cand_nct = ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=family,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(bundle),
                    feature_delta=dict(entry.feature_delta),
                    left_context_predicate=left_p,
                    right_context_predicate=right_p,
                    syllable_position=syl_pos_nct,
                    target_symbols=eff_target_syms,
                    explicit_mapping=shifted,
                    allow_nearest_fallback=False,
                    description="",
                )
                cand_nct, _, _ = regenerate_rule_dsl_and_description(
                    cand_nct,
                    inventory_segments=inventory.all_active_segments,
                    syllable_grammar=grammar,
                )
                append_cand(cand_nct, max(1e-4, float(entry.weight)) * 18.0 * s_mult)

    # --- Empirical Diachronica Segment Transitions (Single-Phoneme AND Runtime Empirical Feature-Lift) ---
    pool_segs = (
        live_v
        if family is RuleFamily.VOWEL_SHIFT
        else (live_all if family is RuleFamily.MERGER_SPLIT else live_c)
    )
    empirical_pairs: list[tuple[str, str, float]] = []
    for src in pool_segs:
        seg_trans = transitions.get(src, {})
        src_syl = _fast_fv(src)["syllabic"]
        for dst, entry in seg_trans.items():
            if dst == src or dst not in BIPA_INVENTORY:
                continue
            if BIPA_INVENTORY[dst]["syllabic"] != src_syl:
                continue
            trans_fam = _classify_transition_family(src, dst)
            if family not in (trans_fam, RuleFamily.MERGER_SPLIT):
                if not (
                    family is RuleFamily.ASSIMILATION
                    and trans_fam in (RuleFamily.LENITION, RuleFamily.FORTITION, RuleFamily.ASSIMILATION)
                ):
                    continue
            empirical_pairs.append((src, dst, max(1e-4, float(entry.exposure_normalized_weight))))

    if include_single:
        for src, dst, raw_w in empirical_pairs:
            force_cond = (
                (need_c_expansion and _fast_fv(src)["syllabic"] == "-")
                or (need_v_expansion and _fast_fv(src)["syllabic"] == "+")
                or (family is RuleFamily.MERGER_SPLIT and dst not in inventory.segment_set)
            )
            if _needs_front_trigger_pair(src, dst):
                tmpl = "_[+front]"
            elif _is_glide_fortition_pair(src, dst):
                if src == "w" and dst in ("v", "β") and float(rng.random()) < 0.35:
                    tmpl = "V_V"
                else:
                    tmpl = "#_"
            elif src in ("t", "t̪", "ʈ") and dst == "h":
                tmpl = "V_V" if float(rng.random()) < 0.70 else "_#"
            elif _needs_lenition_ctx_pair(src, dst):
                tmpl = "V_V" if float(rng.random()) < 0.75 else "_#"
            elif _is_vowel_lengthening_pair(src, dst):
                tmpl = "stressed" if allow_stress_tmpls else "_#"
            elif _is_sonorant_devoicing_pair(src, dst):
                tmpl = "C_"
            elif (
                _fast_fv(src)["syllabic"] == "-"
                and _fast_fv(src)["sonorant"] == "+"
                and _fast_fv(src)["nasal"] == "+"
                and _fast_fv(src)["labial"] == "+"
                and _fast_fv(dst)["nasal"] == "+"
                and _fast_fv(dst)["labial"] != "+"
            ):
                tmpl = "_#" if float(rng.random()) < 0.70 else "coda"
            elif (
                _fast_fv(src)["syllabic"] == "-"
                and _fast_fv(src)["sonorant"] == "-"
                and _fast_fv(src)["strident"] == "+"
                and _fast_fv(src)["voice"] == "+"
                and _is_voiced_rhotic(dst)
            ):
                tmpl = "V_V" if float(rng.random()) < 0.75 else "_#"
            elif (
                _fast_fv(src)["syllabic"] == "-"
                and _fast_fv(dst)["consonantal"] == "+"
                and _fast_fv(src)["round"] != "+"
                and _fast_fv(dst)["round"] == "+"
            ):
                tmpl = "_[+back]"
            else:
                tmpl = _sample_conditioning_template(
                    family,
                    priors,
                    rng,
                    force_conditioned=force_cond,
                    allow_stress_templates=allow_stress_tmpls,
                )
                if _is_obstruent_voicing_pair(src, dst) and tmpl in (
                    "_[+front]",
                    "_[+back]",
                    "_V",
                    "unconditioned",
                    "_#",
                ):
                    tmpl = "V_V"
                if (
                    _fast_fv(src)["syllabic"] == "-"
                    and _fast_fv(src)["sonorant"] == "-"
                    and _fast_fv(src)["voice"] == "+"
                    and _fast_fv(dst)["sonorant"] == "-"
                    and _fast_fv(dst)["voice"] == "-"
                    and tmpl in ("_V", "V_", "V_V", "_[+front]", "_[+back]")
                ):
                    tmpl = "_#" if force_cond else "unconditioned"
                if _is_pure_laryngeal_neutralization_pair(src, dst) and tmpl == "_[+front]":
                    tmpl = "_#" if force_cond else ("V_V" if float(rng.random()) < 0.35 else "unconditioned")
                if _fast_fv(src)["syllabic"] == "+" and tmpl in ("_C", "C_", "#_"):
                    if allow_stress_tmpls and float(rng.random()) < 0.55:
                        tmpl = "stressed" if float(rng.random()) < 0.50 else "unstressed"
                    else:
                        tmpl = "_#" if force_cond else "unconditioned"
            left_p, right_p, syl_pos = _template_to_context(tmpl)
            if (
                _fast_fv(src)["syllabic"] == "-"
                and _fast_fv(dst)["consonantal"] == "+"
                and _fast_fv(src)["round"] != "+"
                and _fast_fv(dst)["round"] == "+"
            ):
                left_p, right_p, syl_pos = {}, {"syllabic": "+", "round": "+"}, "any"
            if _is_sonorant_devoicing_pair(src, dst):
                if float(rng.random()) < 0.50:
                    left_p, right_p, syl_pos = {"syllabic": "-", "voice": "-"}, {}, "any"
                else:
                    left_p, right_p, syl_pos = {}, {"syllabic": "-", "voice": "-"}, "any"
            elif (
                src == "j"
                and dst in ("dʒ", "ʝ")
                and (grammar is None or grammar.max_onset >= 2)
                and float(rng.random()) < 0.20
            ):
                left_p, right_p, syl_pos = {"syllabic": "-", "labial": "+"}, {}, "any"
            # Post-consonantal stop spirantization must be post-continuant/liquid/glide (never post-nasal),
            # AND pre-/post-consonantal consonant voicing/devoicing tightens bare `$CONSONANT` triggers
            # to `[+voice, -syllabic]` / `[-voice, -syllabic]` (B2.2 + Iter-10 Bug 2).
            raw_left_s, raw_right_s = dict(left_p), dict(right_p)
            if tmpl == "C_":
                is_spir_s = (
                    _fast_fv(src)["syllabic"] == "-"
                    and _fast_fv(src)["sonorant"] == "-"
                    and _fast_fv(src)["continuant"] == "-"
                    and _fast_fv(dst)["sonorant"] == "-"
                    and _fast_fv(dst)["continuant"] == "+"
                )
                is_voi_s = _is_obstruent_voicing_pair(src, dst)
                if is_spir_s and is_voi_s:
                    left_p = {"syllabic": "-", "continuant": "+", "voice": "+"}
                elif is_spir_s:
                    left_p = {"syllabic": "-", "continuant": "+"}
                elif is_voi_s:
                    left_p = {"syllabic": "-", "voice": "+"}
            if _is_consonant_voicing_pair(src, dst):
                left_p, right_p = _tighten_consonant_voicing_context_predicates(
                    left_p, right_p, voice_delta="+"
                )
            elif _is_consonant_devoicing_pair(src, dst):
                left_p, right_p = _tighten_consonant_voicing_context_predicates(
                    left_p, right_p, voice_delta="-"
                )
            if (
                _fast_fv(src)["syllabic"] == "+"
                and _fast_fv(dst)["syllabic"] == "+"
                and _fast_fv(src)["round"] != "+"
                and _fast_fv(dst)["round"] == "+"
            ):
                left_p, right_p = _tighten_vowel_rounding_context_predicates(
                    left_p, right_p, is_vowel_rounding=True
                )
            if not is_articulatory_step_plausible(
                src,
                dst,
                left_ctx=left_p or None,
                right_ctx=right_p or None,
                syllable_pos=syl_pos,
                inventory_segments=inventory.active_segment_set,
            ):
                continue
            is_cond = bool(left_p or right_p or syl_pos != "any")

            mult = merger_weight_multiplier(src, dst, is_cond)
            if mult <= 0.0:
                continue

            cand_single = ExecutableSoundRule(
                rule_id=next_rid(),
                rule_family=family,
                operation=RuleOperation.SUBSTITUTE,
                target_predicate=_minimal_predicate_for_symbol(src),
                feature_delta=_feature_delta_between(src, dst),
                left_context_predicate=left_p,
                right_context_predicate=right_p,
                syllable_position=syl_pos,
                target_symbols=(src,),
                explicit_mapping={src: dst},
                description="",
            )
            if left_p != raw_left_s or right_p != raw_right_s:
                cand_single, _, _ = regenerate_rule_dsl_and_description(
                    cand_single,
                    inventory_segments=inventory.all_active_segments,
                    syllable_grammar=grammar,
                )
            else:
                eff_fam_s = classify_rule_family_from_mapping(cand_single)
                cand_single = replace(
                    cand_single,
                    rule_family=eff_fam_s,
                    description=f"{eff_fam_s.value}: {src} > {dst} ({tmpl})",
                )
            append_cand(cand_single, raw_w * mult)

    if include_natural_class and empirical_pairs:
        # Runtime Empirical Feature-Lift on a weighted sample of empirical transitions (fast & diverse).
        if len(empirical_pairs) > 24:
            pair_w = np.array([w for _, _, w in empirical_pairs], dtype=float)
            pair_p = pair_w / pair_w.sum()
            lift_indices = rng.choice(len(empirical_pairs), size=24, replace=False, p=pair_p)
            lift_source_pairs = [empirical_pairs[int(i)] for i in lift_indices]
        else:
            lift_source_pairs = empirical_pairs

        seen_lifted: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        for src, dst, raw_w in lift_source_pairs:
            lifted = _lift_transition_to_natural_class(src, dst, live_all)
            if lifted is None:
                continue
            cls_id, lift_delta, lift_map_raw = lifted
            # Strict single-major-manner guard on lifted maps.
            lift_map_raw = _partition_mapping_to_single_manner(
                lift_map_raw,
                preferred_manner=major_manner_class(src),
            )
            if len(lift_map_raw) < 2:
                continue

            src_is_v = _fast_fv(src)["syllabic"] == "+"
            force_cond = (
                (need_c_expansion and not src_is_v)
                or (need_v_expansion and src_is_v)
                or (family is RuleFamily.MERGER_SPLIT and any(d not in inventory.segment_set for d in lift_map_raw.values()))
            )
            if any(_needs_front_trigger_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                tmpl = "_[+front]"
            elif any(_is_glide_fortition_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                tmpl = "#_"
            elif any(_needs_lenition_ctx_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                tmpl = "V_V"
            elif any(_is_vowel_lengthening_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                tmpl = "stressed" if allow_stress_tmpls else "_#"
            elif any(_is_sonorant_devoicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                tmpl = "C_"
            elif any(
                _fast_fv(s_k)["syllabic"] == "-"
                and _fast_fv(d_v)["consonantal"] == "+"
                and _fast_fv(s_k)["round"] != "+"
                and _fast_fv(d_v)["round"] == "+"
                for s_k, d_v in lift_map_raw.items()
            ):
                tmpl = "_[+back]"
            else:
                tmpl = _sample_conditioning_template(
                    family,
                    priors,
                    rng,
                    force_conditioned=force_cond,
                    allow_stress_templates=allow_stress_tmpls,
                )
                if any(_is_obstruent_voicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()) and tmpl in (
                    "_[+front]",
                    "_[+back]",
                    "_V",
                    "unconditioned",
                    "_#",
                ):
                    tmpl = "V_V"
                if any(
                    _fast_fv(s_k)["syllabic"] == "-"
                    and _fast_fv(s_k)["sonorant"] == "-"
                    and _fast_fv(s_k)["voice"] == "+"
                    and _fast_fv(d_v)["sonorant"] == "-"
                    and _fast_fv(d_v)["voice"] == "-"
                    for s_k, d_v in lift_map_raw.items()
                ) and tmpl in ("_V", "V_", "V_V", "_[+front]", "_[+back]"):
                    tmpl = "_#" if force_cond else "unconditioned"
                if (
                    tmpl == "_[+front]"
                    and all(_is_pure_laryngeal_neutralization_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items())
                ):
                    tmpl = "_#" if force_cond else ("V_V" if float(rng.random()) < 0.35 else "unconditioned")
                if src_is_v and tmpl in ("_C", "C_", "#_"):
                    if allow_stress_tmpls and float(rng.random()) < 0.55:
                        tmpl = "stressed" if float(rng.random()) < 0.50 else "unstressed"
                    else:
                        tmpl = "_#" if force_cond else "unconditioned"
            left_p, right_p, syl_pos = _template_to_context(tmpl)
            if any(
                _fast_fv(s_k)["syllabic"] == "-"
                and _fast_fv(d_v)["consonantal"] == "+"
                and _fast_fv(s_k)["round"] != "+"
                and _fast_fv(d_v)["round"] == "+"
                for s_k, d_v in lift_map_raw.items()
            ):
                left_p, right_p, syl_pos = {}, {"syllabic": "+", "round": "+"}, "any"
            if any(_is_sonorant_devoicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items()):
                left_p, right_p, syl_pos = {"syllabic": "-", "voice": "-"}, {}, "any"
            elif tmpl == "C_":
                is_spir_l = any(
                    _fast_fv(s_k)["syllabic"] == "-"
                    and _fast_fv(s_k)["sonorant"] == "-"
                    and _fast_fv(s_k)["continuant"] == "-"
                    and _fast_fv(d_v)["sonorant"] == "-"
                    and _fast_fv(d_v)["continuant"] == "+"
                    for s_k, d_v in lift_map_raw.items()
                )
                is_voi_l = any(_is_obstruent_voicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items())
                if is_spir_l and is_voi_l:
                    left_p = {"syllabic": "-", "continuant": "+", "voice": "+"}
                elif is_spir_l:
                    left_p = {"syllabic": "-", "continuant": "+"}
                elif is_voi_l:
                    left_p = {"syllabic": "-", "voice": "+"}
            has_c_voi_l = any(_is_consonant_voicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items())
            has_c_dev_l = any(_is_consonant_devoicing_pair(s_k, d_v) for s_k, d_v in lift_map_raw.items())
            if has_c_voi_l and not has_c_dev_l:
                left_p, right_p = _tighten_consonant_voicing_context_predicates(
                    left_p, right_p, voice_delta="+"
                )
            elif has_c_dev_l and not has_c_voi_l:
                left_p, right_p = _tighten_consonant_voicing_context_predicates(
                    left_p, right_p, voice_delta="-"
                )
            if any(
                _fast_fv(s_k)["syllabic"] == "+"
                and _fast_fv(d_v)["syllabic"] == "+"
                and _fast_fv(s_k)["round"] != "+"
                and _fast_fv(d_v)["round"] == "+"
                for s_k, d_v in lift_map_raw.items()
            ):
                left_p, right_p = _tighten_vowel_rounding_context_predicates(
                    left_p, right_p, is_vowel_rounding=True
                )
            lift_map = {
                s_k: d_v
                for s_k, d_v in lift_map_raw.items()
                if is_articulatory_step_plausible(
                    s_k,
                    d_v,
                    left_ctx=left_p or None,
                    right_ctx=right_p or None,
                    syllable_pos=syl_pos,
                    inventory_segments=inventory.active_segment_set,
                )
            }
            if len(lift_map) < 2 or len(set(lift_map.values())) < 2:
                continue
            dedup_key = (cls_id, tuple(sorted(lift_map.items())))
            if dedup_key in seen_lifted:
                continue
            seen_lifted.add(dedup_key)

            is_cond = bool(left_p or right_p or syl_pos != "any")
            s_mult = series_merger_multiplier(lift_map, is_cond)
            if s_mult <= 0.0:
                continue
            lift_pred = (
                dict(_VELAR_TARGET_PRED)
                if (
                    cls_id == "DORSAL"
                    and all(
                        _fast_fv(k)["back"] == "+" and _fast_fv(k)["high"] == "+"
                        for k in lift_map
                    )
                )
                else dict(STANDARD_NATURAL_CLASSES[cls_id])
            )
            live_pred_members = {s for s in live_all if _fast_matches(s, lift_pred)}
            was_pruned_l = set(lift_map) != live_pred_members
            eff_target_syms_l = (
                tuple(sorted(lift_map))
                if was_pruned_l
                else _tighten_target_symbols(lift_pred, lift_map, live_all)
            )
            cand_lift = ExecutableSoundRule(
                rule_id=next_rid(),
                rule_family=family,
                operation=RuleOperation.SUBSTITUTE,
                target_predicate=lift_pred,
                feature_delta=lift_delta,
                left_context_predicate=left_p,
                right_context_predicate=right_p,
                syllable_position=syl_pos,
                target_symbols=eff_target_syms_l,
                explicit_mapping=lift_map,
                allow_nearest_fallback=False,
                description="",
            )
            cand_lift, _, _ = regenerate_rule_dsl_and_description(
                cand_lift,
                inventory_segments=inventory.all_active_segments,
                syllable_grammar=grammar,
            )
            append_cand(cand_lift, raw_w * s_mult * 1.4)

    # --- Feature-Algebraic & Structural Rules per Family ---
    if family is RuleFamily.LENITION and include_natural_class:
        vless_stops = [c for c in live_c if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICELESS_STOP"])]
        if len(vless_stops) >= 2:
            voicing_map = _resolve_series_delta_mapping(vless_stops, {"voice": "+"})
            if len(voicing_map) >= 2:
                s_mult_v = series_merger_multiplier(voicing_map, True)
                if s_mult_v > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.LENITION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
                            feature_delta={"voice": "+"},
                            left_context_predicate={"syllabic": "+"},
                            right_context_predicate={"syllabic": "+"},
                            syllable_position="intervocalic",
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["VOICELESS_STOP"], voicing_map, live_all
                            ),
                            explicit_mapping=voicing_map,
                            allow_nearest_fallback=False,
                            description="Intervocalic voicing of voiceless stops",
                        ),
                        (0.35 if need_c_expansion else 0.18) * s_mult_v,
                    )
        # Verner's Law: post-unstressed-vowel voicing (partitioned by major manner class: stops vs fricatives).
        if allow_stress_tmpls:
            vless_fric_pred: dict[str, FeatureValue] = {
                "syllabic": "-",
                "sonorant": "-",
                "continuant": "+",
                "voice": "-",
            }
            for vn_label, vn_pred in (
                ("voiceless stops", dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"])),
                ("voiceless fricatives", vless_fric_pred),
            ):
                vn_members = [c for c in live_c if _fast_matches(c, vn_pred)]
                verner_map = _resolve_series_delta_mapping(vn_members, {"voice": "+"})
                if len(verner_map) >= 2:
                    s_mult_vn = series_merger_multiplier(verner_map, True)
                    if s_mult_vn > 0.0:
                        append_cand(
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.LENITION,
                                operation=RuleOperation.SUBSTITUTE,
                                target_predicate=dict(vn_pred),
                                feature_delta={"voice": "+"},
                                left_context_predicates=({"syllabic": "+", "_stressed": "-"},),
                                right_context_predicates=({"syllabic": "+"},),
                                syllable_position="any",
                                target_symbols=_tighten_target_symbols(vn_pred, verner_map, live_all),
                                explicit_mapping=verner_map,
                                allow_nearest_fallback=False,
                                description=f"Verner-style post-unstressed voicing of {vn_label}",
                            ),
                            (0.28 if stress_sys == "lexical" else 0.14) * s_mult_vn,
                        )
        voiced_stops = [c for c in live_c if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICED_STOP"])]
        if len(voiced_stops) >= 2:
            spir_map = _resolve_series_delta_mapping(
                voiced_stops, {"continuant": "+", "delayed_release": "0"}
            )
            if len(spir_map) >= 2:
                s_mult_sp = series_merger_multiplier(spir_map, True)
                if s_mult_sp > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.LENITION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"]),
                            feature_delta={"continuant": "+", "delayed_release": "0"},
                            left_context_predicate={"syllabic": "+"},
                            right_context_predicate={"syllabic": "+"},
                            syllable_position="intervocalic",
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["VOICED_STOP"], spir_map, live_all
                            ),
                            explicit_mapping=spir_map,
                            allow_nearest_fallback=False,
                            description="Intervocalic spirantization of voiced stops",
                        ),
                        (0.30 if need_c_expansion else 0.16) * s_mult_sp,
                    )

    elif family is RuleFamily.PALATALIZATION and include_natural_class:
        velar_pred = dict(_VELAR_TARGET_PRED)
        velar_live = [c for c in live_c if _fast_matches(c, velar_pred)]
        dorsal_map = _resolve_series_delta_mapping(velar_live, {"back": "0"})
        if len(dorsal_map) >= 2:
            s_mult_d = series_merger_multiplier(dorsal_map, True)
            if s_mult_d > 0.0:
                append_cand(
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.PALATALIZATION,
                        operation=RuleOperation.SUBSTITUTE,
                        target_predicate=velar_pred,
                        feature_delta={"back": "0"},
                        right_context_predicate=dict(_NONLOW_FRONT_VOWEL_PRED),
                        target_symbols=_tighten_target_symbols(velar_pred, dorsal_map, live_all),
                        explicit_mapping=dorsal_map,
                        allow_nearest_fallback=False,
                        description="Velar palatalization before non-low front vowels",
                    ),
                    0.35 * s_mult_d,
                )
        if has_palatal_no_affricate:
            pal_stops = [c for c in live_c if c in ("tʲ", "dʲ", "kʲ", "gʲ", "c", "ɟ")]
            aff_map: dict[str, str] = {}
            for ps in pal_stops:
                fv_ps = _fast_fv(ps)
                aff_map[ps] = "dʒ" if fv_ps["voice"] == "+" else "tʃ"
            if len(aff_map) >= 2:
                s_mult_a = series_merger_multiplier(aff_map, False)
                if s_mult_a > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.PALATALIZATION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["STOP"]),
                            feature_delta={"delayed_release": "+", "strident": "+", "anterior": "-", "distributed": "+"},
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["STOP"], aff_map, live_all
                            ),
                            explicit_mapping=aff_map,
                            allow_nearest_fallback=False,
                            description="Palatalized stop affrication to postalveolar affricates",
                        ),
                        0.40 * s_mult_a,
                    )
        append_cand(
            ExecutableSoundRule(
                rule_id=next_rid(),
                rule_family=RuleFamily.PALATALIZATION,
                operation=RuleOperation.COALESCE,
                target_predicate={"syllabic": "-", "coronal": "+", "anterior": "+"},
                feature_delta={"high": "+", "back": "-"},
                second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"},
                second_target_symbols=("j",),
                min_domain_slots_after=1,
                description="Coronal + j palatal coalescence",
            ),
            0.25,
        )

    elif family is RuleFamily.ASSIMILATION and include_natural_class:
        np_mult = tension.nasal_place_cand_mult if tension is not None else 1.0
        va_mult = tension.voicing_assim_cand_mult if tension is not None else 1.0
        live_c_set_as = set(live_c)
        # Targeted nasal place assimilation before homorganic obstruents:
        #   n/ŋ > m / _ [+labial, -sonorant, -syllabic]
        #   n/m > ŋ / _ [+back, +dorsal, -sonorant, -syllabic]  (excludes palatals c/ɟ/ç/j/ɲ/ʎ & w)
        #   m/ŋ > n / _ [+coronal, -sonorant, -syllabic]
        for dst_nas, src_cands, trig_cls, desc_np in (
            ("m", ("n", "ŋ"), "LABIAL", "Regressive labial nasal place assimilation"),
            ("ŋ", ("n", "m"), "DORSAL", "Regressive velar nasal place assimilation"),
            ("n", ("m", "ŋ"), "CORONAL", "Regressive coronal nasal place assimilation"),
        ):
            if dst_nas not in live_c_set_as and not (dst_nas == "ŋ" and np_mult > 1.0):
                continue
            live_srcs = tuple(s for s in src_cands if s in live_c_set_as)
            if not live_srcs:
                continue
            trig_bundle = dict(STANDARD_NATURAL_CLASSES[trig_cls])
            trig_bundle["syllabic"] = "-"
            trig_bundle["sonorant"] = "-"
            if trig_cls == "DORSAL":
                trig_bundle["back"] = "+"
            if not any(_fast_matches(c, trig_bundle) for c in live_c):
                continue
            np_map = {s: dst_nas for s in live_srcs}
            np_base = 0.90 if np_mult > 1.0 else 0.32
            append_cand(
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
                    target_symbols=live_srcs,
                    explicit_mapping=np_map,
                    right_context_predicate=dict(trig_bundle),
                    allow_nearest_fallback=False,
                    description=desc_np,
                ),
                np_base * np_mult,
            )

        # Targeted regressive obstruent voicing assimilation (strictly single-manner: stops vs fricatives).
        vd_obs = [c for c in live_c if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"])]
        vl_obs = [c for c in live_c if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICELESS_OBSTRUENT"])]
        if vd_obs and vl_obs:
            va_base = 0.90 if va_mult > 1.0 else 0.32
            vd_fric_pred: dict[str, FeatureValue] = {"syllabic": "-", "sonorant": "-", "continuant": "+", "voice": "+"}
            vl_fric_pred: dict[str, FeatureValue] = {"syllabic": "-", "sonorant": "-", "continuant": "+", "voice": "-"}
            for grp_lbl, grp_pred in (
                ("stop", dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"])),
                ("fricative", vd_fric_pred),
            ):
                grp_members = [c for c in live_c if _fast_matches(c, grp_pred)]
                devoice_map = _resolve_series_delta_mapping(grp_members, {"voice": "-"})
                if devoice_map:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.ASSIMILATION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(grp_pred),
                            feature_delta={"voice": "-"},
                            right_context_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_OBSTRUENT"]),
                            target_symbols=_tighten_target_symbols(grp_pred, devoice_map, live_all),
                            explicit_mapping=devoice_map,
                            allow_nearest_fallback=False,
                            description=f"Regressive {grp_lbl} devoicing before voiceless obstruents",
                        ),
                        va_base * va_mult,
                    )
            for grp_lbl, grp_pred in (
                ("stop", dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"])),
                ("fricative", vl_fric_pred),
            ):
                grp_members = [c for c in live_c if _fast_matches(c, grp_pred)]
                voice_map = _resolve_series_delta_mapping(grp_members, {"voice": "+"})
                if voice_map:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.ASSIMILATION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(grp_pred),
                            feature_delta={"voice": "+"},
                            right_context_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"]),
                            target_symbols=_tighten_target_symbols(grp_pred, voice_map, live_all),
                            explicit_mapping=voice_map,
                            allow_nearest_fallback=False,
                            description=f"Regressive {grp_lbl} voicing before voiced obstruents",
                        ),
                        0.80 * va_base * va_mult,
                    )

        # Unidirectional Vowel Harmony (RC3.1): spreads ONE pole (`[-back]`, `[+back]`, or `[+round]`)
        # with explicit directional trigger vowels and transparent neutral `/a/`.
        h_feat: Literal["back", "round", "tense"] = "back" if rng.random() < 0.65 else "round"
        h_dir: Literal["progressive", "regressive"] = "progressive" if rng.random() < 0.7 else "regressive"
        pole_order: tuple[FeatureValue, ...] = (
            ("-", "+") if (h_feat == "back" and rng.random() < 0.65)
            else (("+", "-") if h_feat == "back" else ("+",))
        )
        # Prefer predicates that keep low /a/ neutral so transparent vowel-tier skipping is clean.
        h_pred_candidates: tuple[dict[str, FeatureValue], ...] = (
            ({"syllabic": "+", "high": "+"}, {"syllabic": "+", "low": "-"})
            if h_feat == "round"
            else (
                {"syllabic": "+", "low": "-"},
                {"syllabic": "+", "round": "+"},
                {"syllabic": "+", "high": "+"},
            )
        )
        inv_v_set = inventory.vowel_set
        chosen_h_pred: dict[str, FeatureValue] | None = None
        chosen_h_pole: FeatureValue | None = None
        chosen_h_map: dict[str, str] = {}
        for cand_pole in pole_order:
            has_live_trigger = any(_fast_fv(v)[h_feat] == cand_pole for v in live_v)
            if not has_live_trigger:
                continue
            for cand_hp in h_pred_candidates:
                probe_vh = ExecutableSoundRule(
                    rule_id="R_VH_PROBE",
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.VOWEL_HARMONY,
                    target_predicate=dict(cand_hp),
                    feature_delta={h_feat: cand_pole},
                    harmony_feature=h_feat,
                    harmony_direction=h_dir,
                )
                h_map = _compute_vowel_harmony_mapping(probe_vh, live_v, pole=cand_pole)
                if not h_map:
                    continue
                novel_h = set(h_map.values()) - inv_v_set
                if len(novel_h) <= 2:
                    chosen_h_pred = dict(cand_hp)
                    chosen_h_pole = cand_pole
                    chosen_h_map = h_map
                    break
            if chosen_h_pred is not None:
                break
        if chosen_h_pred is not None and chosen_h_pole is not None and chosen_h_map:
            trig_pred: dict[str, FeatureValue] = {"syllabic": "+", h_feat: chosen_h_pole}
            append_cand(
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.VOWEL_HARMONY,
                    target_predicate=chosen_h_pred,
                    feature_delta={h_feat: chosen_h_pole},
                    left_context_predicate=dict(trig_pred) if h_dir == "progressive" else {},
                    right_context_predicate=dict(trig_pred) if h_dir == "regressive" else {},
                    explicit_mapping=chosen_h_map,
                    harmony_feature=h_feat,
                    harmony_direction=h_dir,
                    description=f"{h_dir.capitalize()} [{chosen_h_pole}{h_feat}] vowel harmony",
                ),
                0.30,
            )
        oral_v = [v for v in live_v if _fast_fv(v)["nasal"] == "-"]
        nas_map = _resolve_series_delta_mapping(oral_v, {"nasal": "+"})
        if len(nas_map) >= 2:
            s_mult_n = series_merger_multiplier(nas_map, True)
            if s_mult_n > 0.0:
                append_cand(
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.ASSIMILATION,
                        operation=RuleOperation.SUBSTITUTE,
                        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOWEL"]),
                        feature_delta={"nasal": "+"},
                        right_context_predicate={"syllabic": "-", "nasal": "+"},
                        target_symbols=_tighten_target_symbols(
                            STANDARD_NATURAL_CLASSES["VOWEL"], nas_map, live_all
                        ),
                        explicit_mapping=nas_map,
                        allow_nearest_fallback=False,
                        description="Regressive vowel nasalization before nasal consonant",
                    ),
                    (0.35 if need_v_expansion else 0.18) * s_mult_n,
                )
        append_cand(
            ExecutableSoundRule(
                rule_id=next_rid(),
                rule_family=RuleFamily.ASSIMILATION,
                operation=RuleOperation.METATHESIS,
                target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
                second_target_predicate={"syllabic": "-", "sonorant": "+", "consonantal": "+", "nasal": "-"},
                left_context_predicate={"syllabic": "+"},
                description="Post-vocalic stop-liquid adjacent metathesis",
            ),
            0.12,
        )

    elif family is RuleFamily.VOWEL_SHIFT:
        if include_natural_class:
            back_nonlow = [v for v in live_v if _fast_fv(v)["back"] == "+" and _fast_fv(v)["low"] == "-"]
            front_map = _resolve_series_delta_mapping(back_nonlow, {"back": "-"})
            if len(front_map) >= 2:
                s_mult_f = series_merger_multiplier(front_map, True)
                if s_mult_f > 0.0:
                    # Place-specific fronting trigger (palatal glide or front vowel umlaut, NEVER generic _ $CONSONANT; B2.2).
                    if "j" in live_c:
                        front_r_pred: dict[str, FeatureValue] = {
                            "syllabic": "-",
                            "consonantal": "-",
                            "sonorant": "+",
                            "back": "-",
                        }
                        front_desc = "Back-vowel fronting before palatal glide"
                    else:
                        front_r_pred = dict(_NONLOW_FRONT_VOWEL_PRED)
                        front_desc = "Back-vowel umlaut fronting before front vowels"
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["BACK_VOWEL"]),
                            feature_delta={"back": "-"},
                            right_context_predicate=front_r_pred,
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["BACK_VOWEL"], front_map, live_all
                            ),
                            explicit_mapping=front_map,
                            allow_nearest_fallback=False,
                            description=front_desc,
                        ),
                        (0.24 if need_v_expansion else 0.12) * s_mult_f,
                    )
            short_vs_nc = [v for v in live_v if _fast_fv(v)["long"] == "-"]
            long_map = _resolve_series_delta_mapping(short_vs_nc, {"long": "+"})
            if len(long_map) >= 2 and not near_max_inv:
                s_mult_l = series_merger_multiplier(long_map, True)
                if s_mult_l > 0.0:
                    len_pos: SyllablePosition = "stressed" if allow_stress_tmpls else "word_final"
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOWEL"]),
                            feature_delta={"long": "+"},
                            syllable_position=len_pos,
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["VOWEL"], long_map, live_all
                            ),
                            explicit_mapping=long_map,
                            allow_nearest_fallback=False,
                            description=f"Conditioned natural-class vowel lengthening ({len_pos})",
                        ),
                        (0.35 if need_v_expansion else 0.14) * s_mult_l,
                    )
            mid_vs = [v for v in live_v if _fast_matches(v, STANDARD_NATURAL_CLASSES["MID_VOWEL"])]
            raise_map = _resolve_series_delta_mapping(mid_vs, {"high": "+"})
            if len(raise_map) >= 2:
                s_mult_r = series_merger_multiplier(raise_map, True)
                if s_mult_r > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["MID_VOWEL"]),
                            feature_delta={"high": "+"},
                            syllable_position="unstressed" if allow_stress_tmpls else "word_final",
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["MID_VOWEL"], raise_map, live_all
                            ),
                            explicit_mapping=raise_map,
                            allow_nearest_fallback=False,
                            description="Conditioned mid-vowel raising ($MID_VOWEL > [+high])",
                        ),
                        0.22 * s_mult_r,
                    )
        if include_single:
            long_vs = [v for v in live_v if _fast_fv(v)["long"] == "+"]
            if long_vs and allow_stress_tmpls:
                lv = long_vs[int(rng.integers(0, len(long_vs)))]
                lv_split = _derive_default_split_outputs(lv)
                if lv_split is not None:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SPLIT,
                            target_predicate=_minimal_predicate_for_symbol(lv),
                            target_symbols=(lv,),
                            split_outputs=lv_split,
                            syllable_position="stressed",
                            description=f"Stressed diphthongization/breaking of {lv} > {lv_split[0]} {lv_split[1]}",
                        ),
                        0.22,
                    )
            if need_v_expansion:
                short_vs = [v for v in live_v if _fast_fv(v)["long"] == "-"]
                if short_vs:
                    sv = short_vs[int(rng.integers(0, len(short_vs)))]
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=_minimal_predicate_for_symbol(sv),
                            feature_delta={"long": "+"},
                            target_symbols=(sv,),
                            syllable_position="stressed" if allow_stress_tmpls else "word_final",
                            description=f"Conditioned lengthening of {sv}",
                        ),
                        0.45,
                    )

    elif family is RuleFamily.FORTITION and include_natural_class:
        vless_stops = [c for c in live_c if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICELESS_STOP"])]
        asp_map = _resolve_series_delta_mapping(vless_stops, {"spread_glottis": "+"})
        if len(asp_map) >= 2:
            s_mult_asp = series_merger_multiplier(asp_map, True)
            if s_mult_asp > 0.0:
                append_cand(
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.FORTITION,
                        operation=RuleOperation.SUBSTITUTE,
                        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
                        feature_delta={"spread_glottis": "+"},
                        syllable_position="word_initial",
                        target_symbols=_tighten_target_symbols(
                            STANDARD_NATURAL_CLASSES["VOICELESS_STOP"], asp_map, live_all
                        ),
                        explicit_mapping=asp_map,
                        allow_nearest_fallback=False,
                        description="Word-initial aspiration of voiceless stops",
                    ),
                    (0.35 if need_c_expansion else 0.16) * s_mult_asp,
                )
        # Word-initial glide fortition (#j > dʒ, #w > gʷ) replaces the unattested #FRICATIVE > STOP template.
        live_c_fort_set = set(live_c)
        for g_src, g_dst in (("j", "dʒ"), ("w", "gʷ")):
            if g_src in live_c_fort_set:
                m_gf = merger_weight_multiplier(g_src, g_dst, True)
                if m_gf > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.FORTITION,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=_minimal_predicate_for_symbol(g_src),
                            feature_delta=_feature_delta_between(g_src, g_dst),
                            syllable_position="word_initial",
                            target_symbols=(g_src,),
                            explicit_mapping={g_src: g_dst},
                            allow_nearest_fallback=False,
                            description=f"Word-initial glide fortition {g_src} > {g_dst} / # _",
                        ),
                        0.12 * m_gf,
                    )

    elif family is RuleFamily.MERGER_SPLIT:
        if include_natural_class and not near_max_inv:
            # Conditioned natural-class allophonic splits (novel series creation).
            plain_vless_stops = [
                c
                for c in live_c
                if _fast_matches(c, STANDARD_NATURAL_CLASSES["VOICELESS_STOP"])
                and _fast_fv(c)["spread_glottis"] == "-"
            ]
            asp_split_map = {
                k: v
                for k, v in _resolve_series_delta_mapping(plain_vless_stops, {"spread_glottis": "+"}).items()
                if v not in inventory.segment_set
            }
            if len(asp_split_map) >= 2:
                s_mult_as = series_merger_multiplier(asp_split_map, True)
                if s_mult_as > 0.0:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.MERGER_SPLIT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
                            feature_delta={"spread_glottis": "+"},
                            syllable_position="word_initial",
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["VOICELESS_STOP"], asp_split_map, live_all
                            ),
                            explicit_mapping=asp_split_map,
                            allow_nearest_fallback=False,
                            description="Conditioned series split $VOICELESS_STOP > [+spread_glottis] / # _",
                        ),
                        0.35 * s_mult_as,
                    )
            short_vs_sp = [v for v in live_v if _fast_fv(v)["long"] == "-"]
            long_split_map = {
                k: v
                for k, v in _resolve_series_delta_mapping(short_vs_sp, {"long": "+"}).items()
                if v not in inventory.segment_set
            }
            if len(long_split_map) >= 2:
                s_mult_ls = series_merger_multiplier(long_split_map, True)
                if s_mult_ls > 0.0:
                    sp_pos: SyllablePosition = "stressed" if allow_stress_tmpls else "word_final"
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.MERGER_SPLIT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOWEL"]),
                            feature_delta={"long": "+"},
                            syllable_position=sp_pos,
                            target_symbols=_tighten_target_symbols(
                                STANDARD_NATURAL_CLASSES["VOWEL"], long_split_map, live_all
                            ),
                            explicit_mapping=long_split_map,
                            allow_nearest_fallback=False,
                            description=f"Conditioned vowel length split $VOWEL > $LONG_VOWEL ({sp_pos})",
                        ),
                        0.30 * s_mult_ls,
                    )
        if include_single:
            for seg in live_c[:6]:
                fv = _fast_fv(seg)
                if fv["sonorant"] == "-" and fv["continuant"] == "-" and fv["spread_glottis"] == "-":
                    asp = apply_feature_delta(seg, {"spread_glottis": "+"}, allow_nearest_fallback=False)
                    if asp is not None and asp not in inventory.segment_set:
                        m_sp = merger_weight_multiplier(seg, asp, True)
                        if m_sp > 0.0:
                            append_cand(
                                ExecutableSoundRule(
                                    rule_id=next_rid(),
                                    rule_family=RuleFamily.MERGER_SPLIT,
                                    operation=RuleOperation.SUBSTITUTE,
                                    target_predicate=_minimal_predicate_for_symbol(seg),
                                    feature_delta={"spread_glottis": "+"},
                                    target_symbols=(seg,),
                                    explicit_mapping={seg: asp},
                                    syllable_position="word_initial",
                                    description=f"Conditioned split {seg} > {asp} / #_",
                                ),
                                0.35 * m_sp,
                            )
            eff_gram_ms = (
                grammar
                if grammar is not None
                else SyllabificationGrammar(
                    max_onset=(
                        config.phonology.initial_max_onset
                        if config.phonology.initial_max_onset is not None
                        else 2
                    ),
                    max_coda=(
                        config.phonology.initial_max_coda
                        if config.phonology.initial_max_coda is not None
                        else 1
                    ),
                )
            )
            mod_c = [c for c in live_c if _fast_fv(c)["round"] == "+" and c not in ("w", "ɥ")]
            if mod_c and eff_gram_ms.max_onset >= 2:
                mc = mod_c[0]
                base_c = apply_feature_delta(mc, {"round": "-"}, allow_nearest_fallback=False)
                if base_c is not None:
                    append_cand(
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.MERGER_SPLIT,
                            operation=RuleOperation.SPLIT,
                            target_predicate=_minimal_predicate_for_symbol(mc),
                            target_symbols=(mc,),
                            syllable_position="onset",
                            split_outputs=(base_c, "w"),
                            description=f"Labialized consonant breaking {mc} > {base_c} w / @onset",
                        ),
                        0.25,
                    )

    return candidates


_SONORANT_L_PUSH_ESCAPES: Final[frozenset[str]] = frozenset({"ɾ", "j", "w", "ʎ", "ɭ"})


def _vowel_space_coords(symbol: str) -> tuple[float, float]:
    """Return coarse ``(height, backness)`` coordinates for vowel push-chain geometry.

    Height: low ``0.0`` (``æ`` ``0.5``), open-mid ``1.0`` (``ə`` ``1.5``),
    close-mid ``2.0``, near-high ``2.5``, high ``3.0``.
    Backness: front ``-1.0``, central ``0.0``, back ``+1.0``.
    """
    c = _fast_canon(symbol)
    fv = _fast_fv(c)
    if fv["high"] == "+":
        height = 3.0 if fv["tense"] == "+" else 2.5
    elif fv["low"] == "+":
        height = 0.5 if c in ("æ", "æː") else 0.0
    else:
        if c in ("ə", "əː", "ɐ", "ɐː"):
            height = 1.5
        else:
            height = 2.0 if fv["tense"] == "+" else 1.0
    if fv["back"] == "-":
        backness = -1.0
    elif fv["back"] == "+":
        backness = 1.0
    else:
        backness = 0.0
    return height, backness


def _is_valid_vowel_push_escape(
    src_a: str,
    dst_b: str,
    esc_c: str,
    *,
    has_round_trigger: bool = False,
) -> bool:
    """Return True iff vowel escape ``dst_b > esc_c`` is a valid 1-step non-crossing push escape (`B2.4`)."""
    fv_a = _fast_fv(src_a)
    fv_b = _fast_fv(dst_b)
    fv_c = _fast_fv(esc_c)
    if not (fv_a["syllabic"] == "+" and fv_b["syllabic"] == "+" and fv_c["syllabic"] == "+"):
        return False
    # Hard-ban unconditioned unrounded -> rounded vowel push escape (e.g. i > y without round trigger).
    if not has_round_trigger and fv_b["round"] == "-" and fv_c["round"] == "+":
        return False
    # Ban simultaneous backness + rounding flip in one push step.
    if fv_b["back"] != fv_c["back"] and fv_b["round"] != fv_c["round"]:
        return False
    h_a, b_a = _vowel_space_coords(src_a)
    h_b, b_b = _vowel_space_coords(dst_b)
    h_c, b_c = _vowel_space_coords(esc_c)
    if abs(h_c - h_b) > 1.5:
        return False
    dh_in = h_b - h_a
    db_in = b_b - b_a
    dh_esc = h_c - h_b
    db_esc = b_c - b_b
    # Never allow escape to reverse direction along height or backness (e.g. e>i pushing i>ɛ banned!).
    if dh_in != 0.0 and dh_esc != 0.0 and dh_in * dh_esc < 0.0:
        return False
    if db_in != 0.0 and db_esc != 0.0 and db_in * db_esc < 0.0:
        return False
    if (dh_in * dh_esc + db_in * db_esc) < 0.0:
        return False
    return True


def _is_valid_martinet_consonant_push_escape(src_a: str, dst_b: str, esc_c: str) -> bool:
    """Hard 1-dimension cap + Grimm-safe feature non-reversal on consonant Martinet push escapes (`#277 Q2 / B2.4 / Iter-6 B1.1`).

    - Counts changed major dimensions in ``{voice, continuant, spread_glottis, constricted_glottis,
      affrication, strident (non-affricating), major_place}``, treating canonical 1-step aspirate
      spirantization (``pʰ > f, kʰ > x``), homorganic stop->fricative spirantization (``p > f/ɸ``),
      homorganic affrication (``p > pf, t > ts``), and homophonation fricative debuccalization
      (``f/x > h, ɣ > ɦ``) as 1 step. Requires ``<= 1`` changed dimension.
    - Forbids cross-articulator ``LAB <-> COR`` and ``LAB <-> DOR`` jumps (e.g. ``p > ts, p > t, p > k``)
      while keeping lingual ``COR <-> DOR`` 1-dim shifts (e.g. Hawaiian ``t > k`` after ``k > ʔ``) allowed.
    - Feature non-reversal: ``dst_b > esc_c`` MUST NOT reverse any specific major feature changed
      by ``src_a > dst_b`` (kills ``g>ɣ ... ɣ>kʰ``, ``b>p ... p>v``, ``g>ɣ ... ɣ>k`` while keeping
      Grimm's Law ``bʰ > b > p > f``!).
    """
    fv_a = _fast_fv(src_a)
    fv_b = _fast_fv(dst_b)
    fv_c = _fast_fv(esc_c)
    if not (fv_a["syllabic"] == "-" and fv_b["syllabic"] == "-" and fv_c["syllabic"] == "-"):
        return False

    place_b = _major_place_signature(dst_b)
    place_c = _major_place_signature(esc_c)

    # Iter-6 B1.1: Forbid LAB <-> COR and LAB <-> DOR cross-articulator jumps in unconditioned
    # push escapes (kills p > ts, p > t, p > k, t > p, k > p while keeping lingual t > k allowed!).
    _lab_sig = ("+", "-", "-", "-")
    _lingual_sigs = (("-", "+", "-", "-"), ("-", "-", "+", "-"))
    if (place_b == _lab_sig and place_c in _lingual_sigs) or (
        place_c == _lab_sig and place_b in _lingual_sigs
    ):
        return False

    # Iter-7 SP4.2: When COR <-> DOR (or any cross-articulator jump) is considered on the
    # Martinet push-escape path, forbid jumping into a marked retroflex (e.g. ŋ > ɳ),
    # while keeping Hawaiian t > k and same-articulator retroflexion t > ʈ untouched!
    if (
        place_b != place_c
        and fv_c["coronal"] == "+"
        and fv_c["anterior"] == "-"
        and fv_c["distributed"] == "-"
    ):
        return False

    is_aspirate_spirantization = (
        fv_b["continuant"] == "-"
        and fv_b["spread_glottis"] == "+"
        and fv_c["continuant"] == "+"
        and fv_b["voice"] == fv_c["voice"]
        and place_b == place_c
        and fv_b["constricted_glottis"] == fv_c["constricted_glottis"]
    )
    is_homophonation_debuccalization = (
        fv_b["continuant"] == "+"
        and esc_c in ("h", "ɦ")
        and fv_b["voice"] == fv_c["voice"]
        and fv_b["constricted_glottis"] == fv_c["constricted_glottis"]
    )

    if is_aspirate_spirantization or is_homophonation_debuccalization:
        changed_dims = 1
    else:
        changed_dims = 0
        for feat in ("voice", "continuant", "spread_glottis", "constricted_glottis"):
            if fv_b[feat] != fv_c[feat]:
                changed_dims += 1
        is_stop_fric_change = fv_b["continuant"] != fv_c["continuant"]
        is_affrication_change = (
            fv_b["continuant"] == "-"
            and fv_c["continuant"] == "-"
            and fv_b["delayed_release"] != fv_c["delayed_release"]
        )
        if is_affrication_change:
            changed_dims += 1
        elif not is_stop_fric_change and fv_b["strident"] != fv_c["strident"]:
            changed_dims += 1
        if place_b != place_c:
            changed_dims += 1
    if changed_dims > 1:
        return False

    # Grimm-safe feature non-reversal: B > C must NOT reverse a specific feature that A > B changed.
    for feat in ("voice", "continuant", "spread_glottis", "constricted_glottis"):
        if fv_a[feat] != fv_b[feat] and fv_b[feat] != fv_c[feat] and fv_c[feat] == fv_a[feat]:
            # Exempt p > pʰ pushed by pʰ > f (aspirate spirantization: f cannot carry +spread_glottis).
            if feat == "spread_glottis" and is_aspirate_spirantization:
                continue
            # Exempt f/x/ɣ debuccalization to h/ɦ (intrinsic +spread_glottis on glottal fricative).
            if feat == "spread_glottis" and is_homophonation_debuccalization:
                continue
            return False

    # Also block lenition (spirantization/voicing) pushing directly into fortition/aspiration.
    if fv_a["continuant"] == "-" and fv_b["continuant"] == "+":
        if fv_c["continuant"] == "-" or (fv_b["spread_glottis"] == "-" and fv_c["spread_glottis"] == "+" and esc_c not in ("h", "ɦ")):
            return False

    return True


def _passes_martinet_push_frequency_guard(
    incoming_rule: ExecutableSoundRule,
    forms: Sequence[WordForm],
    grammar: SyllabificationGrammar,
    prosody_cfg: ProsodyToneConfig,
    inventory: PhonemeInventory,
) -> bool:
    """Pre-RNG frequency-ratio guard for Martinet push chains (`#271 B2.4`).

    Returns ``False`` (skipping ``_build_martinet_push_chain_escape`` with 0 RNG draws so ``A > B``
    runs cleanly as a plain merger) when:
    - ``affected_concepts(A > B) <= 2``, OR
    - ``affected_slots(A > B) < 0.25 * total_slots(B)`` across the live lexicon.
    """
    if incoming_rule.operation is not RuleOperation.SUBSTITUTE or not forms:
        return True
    in_map: dict[str, str]
    if incoming_rule.explicit_mapping:
        in_map = {
            _fast_canon(k): _fast_canon(v)
            for k, v in incoming_rule.explicit_mapping.items()
            if _fast_canon(k) != _fast_canon(v)
        }
    elif incoming_rule.feature_delta:
        in_map = {}
        for sym in inventory.all_active_segments:
            if not _matches_target(sym, incoming_rule.target_predicate, incoming_rule.target_symbols):
                continue
            out = _resolve_substitute_symbol(sym, incoming_rule)
            if out is not None and out != sym:
                in_map[sym] = out
    else:
        return False
    colliding_dsts = {dst for src, dst in in_map.items() if dst != src and dst in inventory.segment_set}
    if not colliding_dsts:
        return False

    tmap = inventory.copy_tone_map()
    affected_concepts: set[str] = set()
    affected_forms = 0
    affected_slots = 0
    dst_slots = 0
    all_concept_ids: set[str] = set()
    for f in forms:
        all_concept_ids.add(f.concept_id)
        for sl in f.slots:
            if _fast_canon(sl.symbol) in colliding_dsts:
                dst_slots += 1
        nf, _, ch = apply_rule_to_form(
            f,
            incoming_rule,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            tone_map=tmap,
            _skip_pre_syllabify=bool(f.syllables),
            _skip_post_syllabify=True,
        )
        if ch:
            affected_forms += 1
            affected_concepts.add(f.concept_id)
            for old_s, new_s in zip(f.slots, nf.slots, strict=True):
                if old_s.symbol != new_s.symbol:
                    affected_slots += 1
    eff_concepts = len(affected_concepts) if len(all_concept_ids) > 1 else affected_forms
    if eff_concepts <= 2:
        return False
    if dst_slots > 0 and float(affected_slots) < 0.25 * float(dst_slots):
        return False
    return True


def _is_valid_sonorant_push_escape(dst_b: str, esc_c: str) -> bool:
    """Block sonorant push-escapes into obstruents/laryngeals/lateral fricatives (e.g. l>h, l>ɬ)."""
    fv_b = _fast_fv(dst_b)
    fv_c = _fast_fv(esc_c)
    if fv_b["syllabic"] == "-" and fv_b["sonorant"] == "+":
        if esc_c in ("h", "ɦ", "ʔ", "ɬ", "ɮ") or fv_c["sonorant"] == "-":
            return False
        if dst_b in ("l", "l̪", "ɭ", "ʎ") and esc_c not in _SONORANT_L_PUSH_ESCAPES:
            return False
    return True


def _build_high_vowel_diphthong_push_escape(
    src_a: str,
    dst_b: str,
    incoming_rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    rule_id: str,
) -> ExecutableSoundRule | None:
    """Propose a non-crossing ``SPLIT`` diphthongization escape for a high vowel pushed from below."""
    fv_b = _fast_fv(dst_b)
    if fv_b["syllabic"] != "+" or fv_b["high"] != "+":
        return None
    h_a, _ = _vowel_space_coords(src_a)
    h_b, _ = _vowel_space_coords(dst_b)
    if h_b <= h_a:
        return None
    inv_v = inventory.vowel_set
    if fv_b["back"] == "-":
        if fv_b["round"] == "+":
            out_pair = ("ø", "j") if "ø" in inv_v else ("e", "j")
        else:
            out_pair = ("e", "j") if "e" in inv_v else ("ə", "j")
    elif fv_b["back"] == "+" and fv_b["round"] == "+":
        out_pair = ("o", "w") if "o" in inv_v else ("ə", "w")
    else:
        out_pair = ("ə", "j")
    if not (is_known_bipa_segment(out_pair[0]) and is_known_bipa_segment(out_pair[1])):
        return None
    return ExecutableSoundRule(
        rule_id=rule_id,
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SPLIT,
        target_predicate=_minimal_predicate_for_symbol(dst_b),
        left_context_predicate=dict(incoming_rule.left_context_predicate),
        right_context_predicate=dict(incoming_rule.right_context_predicate),
        syllable_position=incoming_rule.syllable_position,
        target_symbols=(dst_b,),
        split_outputs=out_pair,
        allow_nearest_fallback=False,
        description=f"Martinet high-vowel diphthongization escape {dst_b} > {out_pair[0]} {out_pair[1]} (preceding {src_a} > {dst_b})",
    )


def _build_martinet_push_chain_escape(
    incoming_rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    priors: BundledPriors,
    rng: np.random.Generator,
    rule_id: str,
) -> ExecutableSoundRule | None:
    """Propose an escape rule ``Y -> Z`` (singleton OR multi-segment series) preceding ``X -> Y``.

    Enforces ``is_articulatory_step_plausible``, non-crossing vowel push geometry (diphthongizing
    pushed high vowels or merging instead of leapfrogging), and sonorant escape guards (blocking
    ``l > h`` and ``l > ɬ``).
    """
    if incoming_rule.operation is not RuleOperation.SUBSTITUTE:
        return None

    in_map: dict[str, str]
    if incoming_rule.explicit_mapping:
        in_map = dict(incoming_rule.explicit_mapping)
    elif incoming_rule.feature_delta:
        in_map = {}
        for sym in inventory.all_segments:
            if not _matches_target(sym, incoming_rule.target_predicate, incoming_rule.target_symbols):
                continue
            out = _resolve_substitute_symbol(sym, incoming_rule)
            if out is not None and out != sym:
                in_map[sym] = out
    else:
        return None

    if not in_map:
        return None

    eff_left_in = incoming_rule.left_context_predicates or incoming_rule.left_context_predicate or None
    eff_right_in = incoming_rule.right_context_predicates or incoming_rule.right_context_predicate or None
    adj_l_in = (
        incoming_rule.left_context_predicates[-1]
        if incoming_rule.left_context_predicates
        else incoming_rule.left_context_predicate
    )
    adj_r_in = (
        incoming_rule.right_context_predicates[0]
        if incoming_rule.right_context_predicates
        else incoming_rule.right_context_predicate
    )
    push_has_round_trigger = _pred_has_round_or_labial(adj_l_in) or _pred_has_round_or_labial(adj_r_in)

    # --- Case 1: Singleton Martinet Push-Chain (X -> Y preceded by Y -> Z) ---
    if len(in_map) == 1:
        src, dst = next(iter(in_map.items()))
        if dst not in inventory.segment_set:
            return None

        seg_trans = priors.diachronica.segment_transitions.get(dst, {})
        same_syllabic = _fast_fv(dst)["syllabic"]
        escapes: list[tuple[str, float]] = []
        for cand_z, entry in seg_trans.items():
            if cand_z in (src, dst) or not is_known_bipa_segment(cand_z):
                continue
            if _fast_fv(cand_z)["syllabic"] != same_syllabic:
                continue
            if same_syllabic == "+" and not _is_valid_vowel_push_escape(
                src, dst, cand_z, has_round_trigger=push_has_round_trigger
            ):
                continue
            if same_syllabic == "-" and not _is_valid_martinet_consonant_push_escape(src, dst, cand_z):
                continue
            if not _is_valid_sonorant_push_escape(dst, cand_z):
                continue
            if not is_articulatory_step_plausible(
                dst,
                cand_z,
                left_ctx=eff_left_in,
                right_ctx=eff_right_in,
                syllable_pos=incoming_rule.syllable_position,
                inventory_segments=inventory.active_segment_set,
            ):
                continue
            novel_bonus = 3.5 if cand_z not in inventory.segment_set else 0.4
            escapes.append((cand_z, max(1e-4, float(entry.exposure_normalized_weight)) * novel_bonus))

        chosen_z: str | None = None
        if escapes:
            weights = np.array([w for _, w in escapes], dtype=float)
            probs = weights / weights.sum()
            chosen_z = escapes[int(rng.choice(len(escapes), p=probs))][0]
        else:
            pushed = apply_feature_delta(dst, incoming_rule.feature_delta, allow_nearest_fallback=False)
            if (
                pushed is not None
                and pushed not in (src, dst)
                and (
                    same_syllabic != "+"
                    or _is_valid_vowel_push_escape(
                        src, dst, pushed, has_round_trigger=push_has_round_trigger
                    )
                )
                and (
                    same_syllabic != "-"
                    or _is_valid_martinet_consonant_push_escape(src, dst, pushed)
                )
                and _is_valid_sonorant_push_escape(dst, pushed)
                and is_articulatory_step_plausible(
                    dst,
                    pushed,
                    left_ctx=eff_left_in,
                    right_ctx=eff_right_in,
                    syllable_pos=incoming_rule.syllable_position,
                    inventory_segments=inventory.active_segment_set,
                )
            ):
                chosen_z = pushed

        if chosen_z is None:
            # High vowels pushed from below may diphthongize via SPLIT instead of leapfrogging.
            if same_syllabic == "+":
                diph_rule = _build_high_vowel_diphthong_push_escape(
                    src, dst, incoming_rule, inventory, rule_id
                )
                if diph_rule is not None and _rule_plausibility_and_context_multiplier(diph_rule, inventory) > 0.0:
                    return diph_rule
            return None

        esc_single = ExecutableSoundRule(
            rule_id=rule_id,
            rule_family=incoming_rule.rule_family,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=_minimal_predicate_for_symbol(dst),
            feature_delta=_feature_delta_between(dst, chosen_z),
            left_context_predicate=dict(incoming_rule.left_context_predicate),
            right_context_predicate=dict(incoming_rule.right_context_predicate),
            syllable_position=incoming_rule.syllable_position,
            target_symbols=(dst,),
            explicit_mapping={dst: chosen_z},
            allow_nearest_fallback=False,
            description=f"Martinet push-chain escape {dst} > {chosen_z} (preceding {src} > {dst})",
        )
        esc_fam = classify_rule_family_from_mapping(esc_single)
        esc_single = replace(esc_single, rule_family=esc_fam)
        if _rule_plausibility_and_context_multiplier(esc_single, inventory) <= 0.0:
            return None
        return esc_single

    # --- Case 2: Concerted Multi-Segment Series Push-Chain (C_1 -> C_2 preceded by C_2 -> C_3) ---
    dst_to_src: dict[str, str] = {}
    for s_in, d_in in in_map.items():
        if d_in != s_in and d_in in inventory.segment_set and d_in not in dst_to_src:
            dst_to_src[d_in] = s_in
    colliding_dsts = sorted(dst_to_src.keys())
    if len(colliding_dsts) < 2:
        return None

    in_srcs = set(in_map.keys())
    same_syllabic = _fast_fv(colliding_dsts[0])["syllabic"]
    colliding_dsts = [y for y in colliding_dsts if _fast_fv(y)["syllabic"] == same_syllabic]
    # Enforce single major manner class on Case-2 colliding targets.
    by_m_col: dict[str, list[str]] = {}
    for y in colliding_dsts:
        by_m_col.setdefault(major_manner_class(y), []).append(y)
    if len(by_m_col) > 1:
        best_m = max(by_m_col.keys(), key=lambda m: len(by_m_col[m]))
        colliding_dsts = by_m_col[best_m]
    if len(colliding_dsts) < 2:
        return None

    # Find the tightest natural class covering >= 2 colliding destinations.
    esc_cls_id: str | None = None
    for cls_id in _LIFT_CLASS_ORDER:
        bundle = STANDARD_NATURAL_CLASSES[cls_id]
        covered = [y for y in colliding_dsts if _fast_matches(y, bundle)]
        if len(covered) >= 2 and len(covered) == len(colliding_dsts):
            esc_cls_id = cls_id
            break
    if esc_cls_id is None:
        for cls_id in _LIFT_CLASS_ORDER:
            bundle = STANDARD_NATURAL_CLASSES[cls_id]
            covered = [y for y in colliding_dsts if _fast_matches(y, bundle)]
            if len(covered) >= 2:
                esc_cls_id = cls_id
                colliding_dsts = covered
                break
    if esc_cls_id is None:
        return None

    # Gather candidate escape feature deltas from natural-class priors, empirical transitions, & chain pushes.
    candidate_deltas: list[tuple[dict[str, FeatureValue], float]] = []
    nct_by_fam = _natural_class_transitions_by_family(priors)
    for fam_entries in nct_by_fam.values():
        for nct_entry in fam_entries:
            if (
                nct_entry.operation == "substitute"
                and nct_entry.source_class_id == esc_cls_id
                and nct_entry.feature_delta
            ):
                candidate_deltas.append((dict(nct_entry.feature_delta), float(nct_entry.weight) * 10.0))

    anchor_y = colliding_dsts[0]
    for cand_z, t_entry in priors.diachronica.segment_transitions.get(anchor_y, {}).items():
        if cand_z in in_srcs or cand_z in colliding_dsts or not is_known_bipa_segment(cand_z):
            continue
        if _fast_fv(cand_z)["syllabic"] != same_syllabic:
            continue
        d_emp = _feature_delta_between(anchor_y, cand_z)
        if d_emp:
            candidate_deltas.append((d_emp, max(1e-4, float(t_entry.exposure_normalized_weight))))

    # Canonical phonetic chain pushes (consonants: spirantization/aspiration; vowels: height/length shift).
    fallback_deltas: tuple[dict[str, FeatureValue], ...] = (
        (
            {"high": "+"},
            {"long": "+"},
            {"back": "-"},
            dict(incoming_rule.feature_delta),
        )
        if same_syllabic == "+"
        else (
            {"continuant": "+", "delayed_release": "0"},
            {"spread_glottis": "+"},
            dict(incoming_rule.feature_delta),
        )
    )
    for fallback_delta in fallback_deltas:
        if fallback_delta:
            candidate_deltas.append((fallback_delta, 0.25))

    scored_escapes: list[tuple[dict[str, FeatureValue], dict[str, str], float]] = []
    seen_maps: set[tuple[tuple[str, str], ...]] = set()
    for delta, base_w in candidate_deltas:
        esc_map = _resolve_series_delta_mapping(colliding_dsts, delta)
        # Filter out escapes that loop back into C_1 sources, cross vowel trajectories,
        # exceed 1-dim consonant push cap, violate sonorant escape guards, or fail is_articulatory_step_plausible.
        esc_map = {
            y: z
            for y, z in esc_map.items()
            if z not in in_srcs
            and z not in colliding_dsts
            and _is_standard_typological_lift_target(y, z, inventory.active_segment_set)
            and (
                same_syllabic != "+"
                or _is_valid_vowel_push_escape(
                    dst_to_src[y], y, z, has_round_trigger=push_has_round_trigger
                )
            )
            and (
                same_syllabic != "-"
                or _is_valid_martinet_consonant_push_escape(dst_to_src[y], y, z)
            )
            and _is_valid_sonorant_push_escape(y, z)
            and is_articulatory_step_plausible(
                y,
                z,
                left_ctx=eff_left_in,
                right_ctx=eff_right_in,
                syllable_pos=incoming_rule.syllable_position,
                inventory_segments=inventory.active_segment_set,
            )
            and not (_is_doubly_articulated_labiovelar(z) and not _is_doubly_articulated_labiovelar(y))
        }
        if len(esc_map) < 2 or len(set(esc_map.values())) < 2:
            continue
        m_key = tuple(sorted(esc_map.items()))
        if m_key in seen_maps:
            continue
        seen_maps.add(m_key)
        novel_frac = sum(1 for z in esc_map.values() if z not in inventory.segment_set) / len(esc_map)
        score = max(1e-4, base_w) * (0.5 + 3.0 * novel_frac) * (len(esc_map) / len(colliding_dsts))
        scored_escapes.append((delta, esc_map, score))

    if not scored_escapes:
        return None

    w_esc = np.array([s for _, _, s in scored_escapes], dtype=float)
    p_esc = w_esc / w_esc.sum()
    chosen_delta, chosen_map, _ = scored_escapes[int(rng.choice(len(scored_escapes), p=p_esc))]
    preview = ", ".join(f"{k}>{v}" for k, v in list(chosen_map.items())[:4])

    esc_series = ExecutableSoundRule(
        rule_id=rule_id,
        rule_family=incoming_rule.rule_family,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES[esc_cls_id]),
        feature_delta=dict(chosen_delta),
        left_context_predicate=dict(incoming_rule.left_context_predicate),
        right_context_predicate=dict(incoming_rule.right_context_predicate),
        syllable_position=incoming_rule.syllable_position,
        target_symbols=tuple(sorted(chosen_map)),
        explicit_mapping=chosen_map,
        allow_nearest_fallback=False,
        description=f"Martinet series push-chain escape ({preview})",
    )
    esc_series = replace(esc_series, rule_family=classify_rule_family_from_mapping(esc_series))
    if _rule_plausibility_and_context_multiplier(esc_series, inventory) <= 0.0:
        return None
    return esc_series


def _is_stressed_general_vowel_lengthening(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` is a general ``@stressed`` vowel lengthening rule (`B5.1`)."""
    if rule.operation is not RuleOperation.SUBSTITUTE or rule.syllable_position != "stressed":
        return False
    if rule.explicit_mapping:
        pairs = [
            (_fast_canon(k), _fast_canon(v))
            for k, v in rule.explicit_mapping.items()
            if _fast_canon(k) != _fast_canon(v)
        ]
        if len(pairs) >= 2 and all(
            _fast_fv(s)["syllabic"] == "+" and _fast_fv(s)["long"] == "-" and _fast_fv(d)["long"] == "+"
            for s, d in pairs
        ):
            return True
    return (
        rule.feature_delta.get("long") == "+"
        and rule.target_predicate.get("syllabic") == "+"
        and (not rule.target_symbols or len(rule.target_symbols) >= 2)
    )


def sample_next_sound_rule(
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    family_propensities: Mapping[RuleFamily, float],
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
    *,
    prev_rule_family: RuleFamily | None = None,
    rule_index: int = 0,
    branch_id: str = "branch",
    grammar: SyllabificationGrammar | None = None,
    donor_envelope: DonorEnvelope | None = None,
    executed_rules: Sequence[ExecutableSoundRule] = (),
    slot_recent_history: Mapping[str, Sequence[str]] | None = None,
    cycle_threshold: float = 0.30,
    max_attempts: int = 40,
    rejection_histogram: dict[str, int] | None = None,
    had_prosody_shift_since_lengthening: bool = False,
    candidate_forms: Sequence[WordForm] | None = None,
) -> tuple[ExecutableSoundRule, ...]:
    """Sample the next 1 sound-change rule (or 2 ordered push-chain rules ``(Y->Z, X->Y)``).

    Integrates:
    - Per-family Dirichlet propensities + *Index Diachronica* cascade step-ordering matrix,
    - Layer-2 live state-conditioned physics (stress gate, palatalization->affrication, feature-economy gaps),
    - ~45%/55% concerted natural-class vs. single-phoneme granularity (compiled priors + runtime feature-lift),
    - Uniqueness-point redundant-tail weighting & stratified logistic length homeostasis around ``L_target``,
    - Wedel functional-load merger damping, hard PHOIBLE inventory homeostasis, and
    - Singleton and series-level Martinet push-chain triggering at ``config.phonology.chain_shift_probability``.
    """
    gram = grammar if grammar is not None else SyllabificationGrammar()
    p_cfg = config.phonology
    min_c = p_cfg.homeostasis_min_consonants
    min_v = p_cfg.homeostasis_min_vowels
    max_inv = p_cfg.homeostasis_max_inventory
    target_len = float(p_cfg.target_word_length_segments)
    p_natural_class = float(p_cfg.natural_class_rule_probability)

    need_c_expansion = len(inventory.consonants) <= min_c + 2
    need_v_expansion = len(inventory.vowels) <= min_v + 1
    near_max_inv = inventory.size >= max_inv - 2
    mean_word_len = (
        float(np.mean([len(f.slots) for f in forms]))
        if forms
        else target_len
    )

    # 1. Compute rule-family distribution blending Dirichlet theta_fam & Markov cascade transition matrix.
    cstm = priors.diachronica.cascade_step_transition_matrix
    if prev_rule_family is None:
        markov_row = cstm.get("initial_family_probs", {})
    else:
        markov_row = cstm.get("transitions", {}).get(prev_rule_family.value, {})

    # Live-lexicon cluster-tension repair hazard boost (same-branch + daughter inheritance).
    tension = measure_lexicon_cluster_tension(
        forms,
        gram,
        baseline_het_nc_rate=(
            donor_envelope.heterorganic_nc_rate if donor_envelope is not None else 0.25
        ),
        baseline_voice_clash_rate=(
            donor_envelope.voicing_clash_rate if donor_envelope is not None else 0.15
        ),
    )

    de_length_mult = _deletion_epenthesis_family_multiplier(mean_word_len, target_len=target_len)
    fam_weights: list[float] = []
    for fam in _ORDERED_RULE_FAMILIES:
        theta_f = max(1e-4, float(family_propensities.get(fam, 0.125)))
        markov_f = max(1e-4, float(markov_row.get(fam.value, 0.125)))
        w = 0.60 * theta_f + 0.40 * markov_f
        if fam is RuleFamily.PROSODY_TONOGENESIS:
            # Decommissioned from rule cascade: unified prosody CTMC governs all tone transitions.
            w = 0.0
        elif fam is RuleFamily.DELETION_EPENTHESIS:
            w *= de_length_mult * tension.de_repair_family_mult
        elif fam is RuleFamily.ASSIMILATION:
            w *= tension.assimilation_family_mult
        if fam in (RuleFamily.PALATALIZATION, RuleFamily.MERGER_SPLIT, RuleFamily.FORTITION) and need_c_expansion:
            w *= 1.8
        if fam in (RuleFamily.VOWEL_SHIFT, RuleFamily.ASSIMILATION) and need_v_expansion:
            w *= 1.8
        fam_weights.append(w)

    fam_arr = np.array(fam_weights, dtype=float)
    if fam_arr.sum() <= 0.0:
        fam_arr = np.array(
            [0.0 if f is RuleFamily.PROSODY_TONOGENESIS else 1.0 for f in _ORDERED_RULE_FAMILIES],
            dtype=float,
        )
    fam_probs = fam_arr / fam_arr.sum()

    # Precompute attested consonants, vowels, counts, unique surfaces, UP tails, and structural state once per step.
    # Iter-11 SP-A4: Keep pre_counts, unique_words, up_tails, and primary pre_c/pre_v strictly over
    # primary `forms` (for lexical homeostasis statistics), while building `live_c`, `live_v`, and
    # `active_segs_for_dsl_t` over `forms ∪ candidate_forms` so segments attested exclusively in
    # synonyms (`citation_forms[1:]`) or non-citation paradigm cells are ALWAYS included in rule compilation!
    pre_c_set: set[str] = set()
    pre_v_set: set[str] = set()
    pre_counts: dict[str, int] = {}
    unique_words_dict: dict[tuple[str, ...], None] = {}
    for f in forms:
        w_syms: list[str] = []
        for s in f.slots:
            sym = _fast_canon(s.symbol)
            w_syms.append(sym)
            pre_counts[sym] = pre_counts.get(sym, 0) + 1
            if _fast_fv(sym)["syllabic"] == "+":
                pre_v_set.add(sym)
            else:
                pre_c_set.add(sym)
        unique_words_dict[tuple(w_syms)] = None

    all_attested_c_set: set[str] = set(pre_c_set)
    all_attested_v_set: set[str] = set(pre_v_set)
    if candidate_forms is not None:
        for f_cand in candidate_forms:
            for s_cand in f_cand.slots:
                sym_cand = _fast_canon(s_cand.symbol)
                if _fast_fv(sym_cand)["syllabic"] == "+":
                    all_attested_v_set.add(sym_cand)
                else:
                    all_attested_c_set.add(sym_cand)

    pre_c_frozen = frozenset(pre_c_set)
    pre_v_frozen = frozenset(pre_v_set)
    all_attested_c_frozen = frozenset(all_attested_c_set)
    all_attested_v_frozen = frozenset(all_attested_v_set)
    unique_words = list(unique_words_dict.keys())
    pre_unique_count = len(unique_words)
    up_tails = _compute_uniqueness_point_tails(unique_words)
    all_active_c_set = frozenset(inventory.all_active_consonants)
    all_active_v_set = frozenset(inventory.all_active_vowels)
    live_c = sorted(all_active_c_set & all_attested_c_frozen) or list(inventory.all_active_consonants)
    live_v = sorted(all_active_v_set & all_attested_v_frozen) or list(inventory.all_active_vowels)
    gap_segments = _compute_series_gap_segments((*live_c, *live_v))
    live_c_set = set(live_c)
    has_palatal_no_affricate = (
        any(("ʲ" in sym or sym in ("c", "ɟ")) for sym in live_c_set)
        and not bool(live_c_set & _POSTALVEOLAR_AFFRICATES)
    )

    # B5.1 + #277 Q2 + Iter-11 SP-A4: Precompute same-branch executed rule signatures over full attested union.
    active_segs_for_dsl_t = tuple(
        sorted(inventory.active_segment_set | all_attested_c_frozen | all_attested_v_frozen)
    )
    prior_dsl_last_idx: dict[tuple[RuleOperation, str], int] = {}
    last_anaptyxis_idx = -1
    branch_had_stressed_lengthening = False
    for idx_ex, prev_r in enumerate(executed_rules):
        p_dsl_inv, _ = compile_rule_dsl_projection(
            prev_r, inventory_segments=active_segs_for_dsl_t, syllable_grammar=gram
        )
        p_dsl_raw, _ = compile_rule_dsl_projection(prev_r, syllable_grammar=gram)
        prior_dsl_last_idx[(prev_r.operation, p_dsl_inv)] = idx_ex
        prior_dsl_last_idx[(prev_r.operation, p_dsl_raw)] = idx_ex
        if _is_interconsonantal_vowel_anaptyxis(prev_r):
            last_anaptyxis_idx = idx_ex
        if _is_stressed_general_vowel_lengthening(prev_r):
            branch_had_stressed_lengthening = True

    def _branch_duplicate_weight_or_reject(cand_r: ExecutableSoundRule) -> tuple[float, str | None]:
        """Return ``(weight_mult, reject_reason)`` for B5.1 + #277 Q2 same-branch duplicate gating."""
        if (
            branch_had_stressed_lengthening
            and not had_prosody_shift_since_lengthening
            and _is_stressed_general_vowel_lengthening(cand_r)
        ):
            return 0.0, "duplicate_branch_stressed_lengthening"

        if last_anaptyxis_idx >= 0 and _is_interconsonantal_vowel_anaptyxis(cand_r):
            # Only allow re-applied anaptyxis at x0.3 if an intervening DELETE/METATHESIS/SPLIT
            # could have created new CC clusters; otherwise hard-reject.
            had_cluster_creator = any(
                r_mid.operation in (RuleOperation.DELETE, RuleOperation.METATHESIS, RuleOperation.SPLIT)
                for r_mid in executed_rules[last_anaptyxis_idx + 1 :]
            )
            if not had_cluster_creator:
                return 0.0, "duplicate_branch_anaptyxis"
            return 0.30, None

        c_dsl_inv, _ = compile_rule_dsl_projection(
            cand_r, inventory_segments=active_segs_for_dsl_t, syllable_grammar=gram
        )
        c_dsl_raw, _ = compile_rule_dsl_projection(cand_r, syllable_grammar=gram)
        prev_idx = max(
            prior_dsl_last_idx.get((cand_r.operation, c_dsl_inv), -1),
            prior_dsl_last_idx.get((cand_r.operation, c_dsl_raw), -1),
        )
        if prev_idx >= 0:
            # Iter-6 B2(iii): Exact duplicate dsl_projection on the same branch gets soft 0.25x
            # weight when > 0 forms are affected (so recurrent lenition after loans/coinages
            # stays possible), and 0.0x rejection in _screen_pool if 0 forms are affected.
            return 0.25, None
        return 1.0, None

    def _screen_pool(
        pool_cands: list[tuple[ExecutableSoundRule, float]],
        max_screen: int = 6,
    ) -> tuple[list[tuple[ExecutableSoundRule, float]], list[tuple[ExecutableSoundRule, float]]]:
        if not pool_cands:
            return [], []
        # Apply B5.1 same-branch duplicate/redundancy filter BEFORE screen subsampling so we never waste tries.
        dedup_cands: list[tuple[ExecutableSoundRule, float]] = []
        for cand_r, cand_w in pool_cands:
            dup_mult, dup_reason = _branch_duplicate_weight_or_reject(cand_r)
            if dup_mult <= 0.0:
                if rejection_histogram is not None and dup_reason is not None:
                    rejection_histogram[dup_reason] = rejection_histogram.get(dup_reason, 0) + 1
                continue
            dedup_cands.append((cand_r, cand_w * dup_mult))
        if not dedup_cands:
            return [], []

        if len(dedup_cands) > max_screen:
            w_all = np.array([max(1e-6, w) for _, w in dedup_cands], dtype=float)
            p_all = w_all / w_all.sum()
            pick_idx = rng.choice(len(dedup_cands), size=max_screen, replace=False, p=p_all)
            screened = [dedup_cands[int(i)] for i in pick_idx]
        else:
            screened = dedup_cands

        v_active: list[tuple[ExecutableSoundRule, float]] = []
        v_any: list[tuple[ExecutableSoundRule, float]] = []
        for cand_rule, cand_w in screened:
            probe_hist: dict[str, int] = {}
            ok, affected, _, _, info_w = _evaluate_candidate_homeostasis_and_info(
                cand_rule,
                inventory,
                forms,
                config,
                gram,
                pre_c=pre_c_frozen,
                pre_v=pre_v_frozen,
                pre_counts=pre_counts,
                pre_unique_count=pre_unique_count,
                up_tails=up_tails,
                slot_recent_history=slot_recent_history,
                cycle_threshold=cycle_threshold,
                rejection_histogram=probe_hist,
                candidate_forms=candidate_forms,
            )
            if (
                not ok
                and config.preset is PresetName.TONAL_SINOSPHERE
                and cand_rule.operation is RuleOperation.SUBSTITUTE
                and cand_rule.syllable_position == "any"
                and "sinosphere_illegal_substitute_coda" in probe_hist
            ):
                # B2.3 Sinosphere Coda Re-Scoping: try re-scoping to syllable_position="onset"
                # (Cantonese-style p > f / _ @onset) BEFORE rejecting!
                rescoped = replace(
                    cand_rule,
                    syllable_position="onset",
                )
                rescoped, _, _ = regenerate_rule_dsl_and_description(
                    rescoped,
                    inventory_segments=active_segs_for_dsl_t,
                    syllable_grammar=gram,
                )
                dup_m_re, _ = _branch_duplicate_weight_or_reject(rescoped)
                if (
                    dup_m_re > 0.0
                    and _rule_plausibility_and_context_multiplier(rescoped, inventory, config=config) > 0.0
                ):
                    ok_re, aff_re, _, _, info_w_re = _evaluate_candidate_homeostasis_and_info(
                        rescoped,
                        inventory,
                        forms,
                        config,
                        gram,
                        pre_c=pre_c_frozen,
                        pre_v=pre_v_frozen,
                        pre_counts=pre_counts,
                        pre_unique_count=pre_unique_count,
                        up_tails=up_tails,
                        slot_recent_history=slot_recent_history,
                        cycle_threshold=cycle_threshold,
                        rejection_histogram=rejection_histogram,
                        candidate_forms=candidate_forms,
                    )
                    if ok_re:
                        eff_w_re = max(1e-6, cand_w * dup_m_re * info_w_re)
                        if aff_re > 0:
                            v_active.append((rescoped, eff_w_re))
                            v_any.append((rescoped, eff_w_re))
                        elif not forms:
                            v_any.append((rescoped, eff_w_re))
                        elif rejection_histogram is not None:
                            rejection_histogram["zero_affected_forms"] = (
                                rejection_histogram.get("zero_affected_forms", 0) + 1
                            )
                        continue
            # Iter-5 RCB: Try trivial DSL environment narrowing on DELETE candidates before rejecting!
            if not ok and cand_rule.operation is RuleOperation.DELETE:
                narrowed: ExecutableSoundRule | None = None
                if (
                    "delete_hidden_blocked_stressed" in probe_hist
                    and config.prosody_tone.stress_system != "none"
                    and cand_rule.syllable_position == "any"
                ):
                    narrowed = replace(cand_rule, syllable_position="unstressed")
                elif (
                    "delete_hidden_blocked_minimality" in probe_hist
                    and cand_rule.syllable_position == "word_final"
                    and not cand_rule.left_context_predicates
                ):
                    ap_pos: SyllablePosition = (
                        "unstressed"
                        if config.prosody_tone.stress_system != "none"
                        else "word_final"
                    )
                    narrowed = replace(
                        cand_rule,
                        left_context_predicate={},
                        right_context_predicate={},
                        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
                        right_context_predicates=({"_boundary": "#"},),
                        syllable_position=ap_pos,
                        min_domain_slots_after=1,
                        min_domain_syllables_before=1,
                    )
                if narrowed is not None:
                    narrowed, _, _ = regenerate_rule_dsl_and_description(
                        narrowed,
                        inventory_segments=active_segs_for_dsl_t,
                        syllable_grammar=gram,
                    )
                    dup_m_nr, _ = _branch_duplicate_weight_or_reject(narrowed)
                    if (
                        dup_m_nr > 0.0
                        and _rule_plausibility_and_context_multiplier(narrowed, inventory, config=config) > 0.0
                    ):
                        ok_nr, aff_nr, _, _, info_w_nr = _evaluate_candidate_homeostasis_and_info(
                            narrowed,
                            inventory,
                            forms,
                            config,
                            gram,
                            pre_c=pre_c_frozen,
                            pre_v=pre_v_frozen,
                            pre_counts=pre_counts,
                            pre_unique_count=pre_unique_count,
                            up_tails=up_tails,
                            slot_recent_history=slot_recent_history,
                            cycle_threshold=cycle_threshold,
                            rejection_histogram=rejection_histogram,
                            candidate_forms=candidate_forms,
                        )
                        if ok_nr:
                            eff_w_nr = max(1e-6, cand_w * dup_m_nr * info_w_nr)
                            if aff_nr > 0:
                                v_active.append((narrowed, eff_w_nr))
                                v_any.append((narrowed, eff_w_nr))
                            elif not forms:
                                v_any.append((narrowed, eff_w_nr))
                            elif rejection_histogram is not None:
                                rejection_histogram["zero_affected_forms"] = (
                                    rejection_histogram.get("zero_affected_forms", 0) + 1
                                )
                            continue
            if not ok:
                if rejection_histogram is not None:
                    for rk, rv in probe_hist.items():
                        rejection_histogram[rk] = rejection_histogram.get(rk, 0) + rv
                continue
            if forms and affected <= 0:
                if rejection_histogram is not None:
                    rejection_histogram["zero_affected_forms"] = (
                        rejection_histogram.get("zero_affected_forms", 0) + 1
                    )
                continue
            eff_w = max(1e-6, cand_w * info_w)
            v_any.append((cand_rule, eff_w))
            if affected > 0:
                v_active.append((cand_rule, eff_w))
        return v_active, v_any

    # Bounded resample budget (X3, default up to max_attempts=40) returning () gracefully
    # if no candidate satisfies homeostasis, structural floors, directional bans, & cycle detector.
    active_families: tuple[RuleFamily, ...] = tuple(
        f for f in _ORDERED_RULE_FAMILIES if f is not RuleFamily.PROSODY_TONOGENESIS
    )
    tried_families: set[RuleFamily] = set()
    exhausted_empty_families: set[RuleFamily] = set()
    rule_id_base = f"R_{branch_id}_{rule_index:04d}"
    attempt_budget = max(1, int(max_attempts))

    for attempt in range(attempt_budget):
        if len(exhausted_empty_families) >= len(active_families):
            break
        if attempt < 3:
            chosen_fam = _ORDERED_RULE_FAMILIES[int(rng.choice(len(_ORDERED_RULE_FAMILIES), p=fam_probs))]
        elif len(tried_families) < len(active_families):
            remaining = [f for f in active_families if f not in tried_families]
            chosen_fam = remaining[0]
        else:
            viable = [f for f in active_families if f not in exhausted_empty_families]
            if not viable:
                break
            chosen_fam = viable[attempt % len(viable)]
        tried_families.add(chosen_fam)

        valid_active: list[tuple[ExecutableSoundRule, float]] = []
        valid_any: list[tuple[ExecutableSoundRule, float]] = []
        raw_total = 0

        if chosen_fam is RuleFamily.DELETION_EPENTHESIS:
            # Two-stage stratified sub-mechanism draw driven by sigma_long(mean_word_len) + live cluster tension.
            sub_weights = _deletion_epenthesis_submechanism_weights(mean_word_len, target_len=target_len)
            if tension.is_elevated:
                sub_weights["epenthesis"] *= min(2.5, tension.anaptyxis_cand_mult)
                sub_weights["delete"] *= min(2.0, tension.simplification_cand_mult)
            sub_names: list[Literal["delete", "comp_len", "coalesce", "epenthesis"]] = [
                "delete",
                "comp_len",
                "coalesce",
                "epenthesis",
            ]
            sw_arr = np.array([max(1e-6, sub_weights[n]) for n in sub_names], dtype=float)
            sw_probs = sw_arr / sw_arr.sum()
            sub_order_idx = rng.choice(len(sub_names), size=len(sub_names), replace=False, p=sw_probs)

            for sub_idx in sub_order_idx:
                sub_mech = sub_names[int(sub_idx)]
                if sub_mech == "delete":
                    want_cls = bool(rng.random() < p_natural_class)
                    gran_order: tuple[Literal["natural_class", "single"], ...] = (
                        ("natural_class", "single") if want_cls else ("single", "natural_class")
                    )
                    for g_mode in gran_order:
                        sub_cands = _build_candidates_for_family(
                            chosen_fam,
                            inventory,
                            forms,
                            config,
                            priors,
                            rng,
                            f"{rule_id_base}_{attempt}_{sub_mech}_{g_mode}",
                            need_c_expansion=need_c_expansion,
                            need_v_expansion=need_v_expansion,
                            near_max_inv=near_max_inv,
                            mean_word_len=mean_word_len,
                            granularity=g_mode,
                            de_submechanism="delete",
                            unique_words=unique_words,
                            live_c_pre=live_c,
                            live_v_pre=live_v,
                            gap_segments=gap_segments,
                            has_palatal_no_affricate=has_palatal_no_affricate,
                            tension=tension,
                            recent_rules=executed_rules,
                            grammar=grammar,
                        )
                        raw_total += len(sub_cands)
                        va, vany = _screen_pool(sub_cands, max_screen=6)
                        if va:
                            valid_active = va
                            break
                        valid_any.extend(vany)
                else:
                    sub_cands = _build_candidates_for_family(
                        chosen_fam,
                        inventory,
                        forms,
                        config,
                        priors,
                        rng,
                        f"{rule_id_base}_{attempt}_{sub_mech}",
                        need_c_expansion=need_c_expansion,
                        need_v_expansion=need_v_expansion,
                        near_max_inv=near_max_inv,
                        mean_word_len=mean_word_len,
                        granularity="all",
                        de_submechanism=sub_mech,
                        unique_words=unique_words,
                        live_c_pre=live_c,
                        live_v_pre=live_v,
                        gap_segments=gap_segments,
                        has_palatal_no_affricate=has_palatal_no_affricate,
                        tension=tension,
                        recent_rules=executed_rules,
                        grammar=grammar,
                    )
                    raw_total += len(sub_cands)
                    va, vany = _screen_pool(sub_cands, max_screen=4)
                    if va:
                        valid_active = va
                    else:
                        valid_any.extend(vany)
                if valid_active:
                    break
        else:
            # Two-stage granularity draw targeting config.phonology.natural_class_rule_probability (45%/55%).
            want_cls = bool(rng.random() < p_natural_class)
            gran_order = ("natural_class", "single") if want_cls else ("single", "natural_class")
            for g_mode in gran_order:
                raw_cands = _build_candidates_for_family(
                    chosen_fam,
                    inventory,
                    forms,
                    config,
                    priors,
                    rng,
                    f"{rule_id_base}_{attempt}_{g_mode}",
                    need_c_expansion=need_c_expansion,
                    need_v_expansion=need_v_expansion,
                    near_max_inv=near_max_inv,
                    mean_word_len=mean_word_len,
                    granularity=g_mode,
                    unique_words=unique_words,
                    live_c_pre=live_c,
                    live_v_pre=live_v,
                    gap_segments=gap_segments,
                    has_palatal_no_affricate=has_palatal_no_affricate,
                    tension=tension,
                    recent_rules=executed_rules,
                    grammar=grammar,
                )
                raw_total += len(raw_cands)
                va, vany = _screen_pool(raw_cands, max_screen=6)
                if va:
                    valid_active = va
                    break
                valid_any.extend(vany)

        if raw_total == 0:
            exhausted_empty_families.add(chosen_fam)
        chosen_pool = valid_active if valid_active else valid_any
        if not chosen_pool:
            continue

        w_valid = np.array([max(1e-6, w) for _, w in chosen_pool], dtype=float)
        p_valid = w_valid / w_valid.sum()
        selected_rule = chosen_pool[int(rng.choice(len(chosen_pool), p=p_valid))][0]
        # Give clean deterministic rule_id, preserving all form-local minimality & length gates.
        selected_rule = ExecutableSoundRule(
            rule_id=rule_id_base,
            rule_family=selected_rule.rule_family,
            operation=selected_rule.operation,
            target_predicate=dict(selected_rule.target_predicate),
            feature_delta=dict(selected_rule.feature_delta),
            left_context_predicate=dict(selected_rule.left_context_predicate),
            right_context_predicate=dict(selected_rule.right_context_predicate),
            left_context_predicates=tuple(dict(p) for p in selected_rule.left_context_predicates),
            right_context_predicates=tuple(dict(p) for p in selected_rule.right_context_predicates),
            syllable_position=selected_rule.syllable_position,
            target_symbols=selected_rule.target_symbols,
            explicit_mapping=dict(selected_rule.explicit_mapping),
            second_target_predicate=dict(selected_rule.second_target_predicate),
            second_target_symbols=selected_rule.second_target_symbols,
            insert_symbol=selected_rule.insert_symbol,
            insert_side=selected_rule.insert_side,
            split_outputs=selected_rule.split_outputs,
            harmony_feature=selected_rule.harmony_feature,
            harmony_direction=selected_rule.harmony_direction,
            aspirate_devoiced=selected_rule.aspirate_devoiced,
            allow_nearest_fallback=selected_rule.allow_nearest_fallback,
            respect_compound_boundary=selected_rule.respect_compound_boundary,
            enforce_hard_pronounceability=selected_rule.enforce_hard_pronounceability,
            min_domain_slots_after=selected_rule.min_domain_slots_after,
            min_domain_syllables_before=selected_rule.min_domain_syllables_before,
            max_domain_slots_before=selected_rule.max_domain_slots_before,
            description=selected_rule.description,
        )

        # Check for Martinet push-chain (Y -> Z ordered BEFORE X -> Y, singleton or series).
        # B2.4 Pre-RNG Frequency-Ratio Guard: skip push-chain completely (0 RNG draws) if A>B affects
        # <= 2 concepts OR < 25% of B's slots, letting A>B run cleanly as a plain merger!
        if (
            _passes_martinet_push_frequency_guard(
                selected_rule, forms, gram, config.prosody_tone, inventory
            )
            and float(rng.random()) < float(p_cfg.chain_shift_probability)
        ):
            escape_rule = _build_martinet_push_chain_escape(
                selected_rule,
                inventory,
                priors,
                rng,
                rule_id=f"{rule_id_base}_push",
            )
            if escape_rule is not None:
                dup_m_esc, _ = _branch_duplicate_weight_or_reject(escape_rule)
                if dup_m_esc <= 0.0:
                    escape_rule = None
            if escape_rule is not None:
                # #277 Q1(a): Martinet escapes treat Tier-(b) tail items as hard (`strict_tail=True`).
                ok_esc, esc_affected, _, _ = _check_homeostasis_and_activity(
                    escape_rule,
                    inventory,
                    forms,
                    config,
                    gram,
                    pre_c=pre_c_frozen,
                    pre_v=pre_v_frozen,
                    pre_counts=pre_counts,
                    slot_recent_history=slot_recent_history,
                    cycle_threshold=cycle_threshold,
                    rejection_histogram=rejection_histogram,
                    strict_tail=True,
                    candidate_forms=candidate_forms,
                )
                if ok_esc and esc_affected > 0:
                    # Verify sequential cascade escape_rule -> selected_rule preserves homeostasis & floors.
                    if forms:
                        tmap_esc = inventory.copy_tone_map()
                        post_esc_forms = [
                            apply_rule_to_form(
                                f,
                                escape_rule,
                                grammar=gram,
                                prosody_cfg=config.prosody_tone,
                                tone_map=tmap_esc,
                                _skip_pre_syllabify=bool(f.syllables),
                                _skip_post_syllabify=True,
                            )[0]
                            for f in forms
                        ]
                        post_c_esc: set[str] = set()
                        post_v_esc: set[str] = set()
                        post_cnt_esc: dict[str, int] = {}
                        for pf in post_esc_forms:
                            for s in pf.slots:
                                sym = _fast_canon(s.symbol)
                                post_cnt_esc[sym] = post_cnt_esc.get(sym, 0) + 1
                                if _fast_fv(sym)["syllabic"] == "+":
                                    post_v_esc.add(sym)
                                else:
                                    post_c_esc.add(sym)
                        unatt_c = inventory.consonant_set - pre_c_frozen
                        unatt_v = inventory.vowel_set - pre_v_frozen
                        marg_c_set = set(inventory.marginal_consonants)
                        marg_v_set = set(inventory.marginal_vowels)
                        post_esc_inv = PhonemeInventory(
                            consonants=tuple(sorted((post_c_esc - marg_c_set) | unatt_c)),
                            vowels=tuple(sorted((post_v_esc - marg_v_set) | unatt_v)),
                            marginal_consonants=inventory.marginal_consonants,
                            marginal_vowels=inventory.marginal_vowels,
                            is_tonal=inventory.is_tonal,
                            tone_categories=inventory.tone_categories,
                            tone_realization_map=inventory.copy_tone_map(),
                            tone_regime=inventory.tone_regime,
                            tone_domain=inventory.tone_domain,
                            affix_tone_policy=inventory.affix_tone_policy,
                            sandhi_regime=inventory.sandhi_regime,
                            checked_tone_categories=inventory.checked_tone_categories,
                            checked_opening_map=dict(inventory.checked_opening_map),
                        )
                        post_esc_cand_forms = (
                            [
                                apply_rule_to_form(
                                    cf,
                                    escape_rule,
                                    grammar=gram,
                                    prosody_cfg=config.prosody_tone,
                                    tone_map=tmap_esc,
                                    _skip_pre_syllabify=bool(cf.syllables),
                                    _skip_post_syllabify=True,
                                )[0]
                                for cf in candidate_forms
                            ]
                            if candidate_forms
                            else None
                        )
                        ok_seq, _, _, _ = _check_homeostasis_and_activity(
                            selected_rule,
                            post_esc_inv,
                            post_esc_forms,
                            config,
                            gram,
                            pre_c=frozenset(post_c_esc),
                            pre_v=frozenset(post_v_esc),
                            pre_counts=post_cnt_esc,
                            slot_recent_history=slot_recent_history,
                            cycle_threshold=cycle_threshold,
                            rejection_histogram=rejection_histogram,
                            candidate_forms=post_esc_cand_forms,
                        )
                    else:
                        ok_seq = True
                    if ok_seq:
                        return (escape_rule, selected_rule)

        return (selected_rule,)

    # Resample budget exhausted cleanly without any passing rule (X3 graceful no-rule fallback).
    if rejection_histogram is not None:
        rejection_histogram["budget_exhausted"] = rejection_histogram.get("budget_exhausted", 0) + 1
    return ()


def _consonant_delete_violates_vvv_or_zero_c_on_words(
    rule: ExecutableSoundRule,
    lexical_words: Sequence[tuple[str, ...]],
) -> bool:
    """Dry-run consonant ``DELETE`` rule on word tuples; True iff it creates ``VVV+`` or 0-C polysyllables."""
    if rule.operation is not RuleOperation.DELETE or not lexical_words:
        return False
    is_c_del = (
        rule.target_predicate.get("syllabic") == "-"
        or (not rule.target_predicate and not rule.target_symbols)
        or (bool(rule.target_symbols) and any(_fast_fv(s)["syllabic"] == "-" for s in rule.target_symbols))
    )
    if not is_c_del:
        return False
    min_slots_after = max(1, int(rule.min_domain_slots_after))
    min_syls_before = max(1, int(rule.min_domain_syllables_before))
    for raw_w in lexical_words:
        domains: list[list[str]] = [[]]
        for tok in raw_w:
            if tok == "+":
                domains.append([])
                continue
            if is_boundary_token(tok) or is_chao_tone_token(tok):
                continue
            if is_known_bipa_segment(tok):
                domains[-1].append(_fast_canon(tok))
        for dom in domains:
            n = len(dom)
            if n == 0:
                continue
            n_v_before = sum(1 for s in dom if _fast_fv(s)["syllabic"] == "+")
            if n_v_before < min_syls_before:
                continue
            kept: list[str] = []
            live_n = n
            for i, sym in enumerate(dom):
                matched = _matches_target(sym, rule.target_predicate, rule.target_symbols)
                if matched and _fast_fv(sym)["syllabic"] == "-":
                    pos = rule.syllable_position
                    if pos == "word_initial" and i != 0:
                        matched = False
                    elif pos == "word_final" and i != n - 1:
                        matched = False
                    elif pos == "intervocalic" and not (
                        0 < i < n - 1
                        and _fast_fv(dom[i - 1])["syllabic"] == "+"
                        and _fast_fv(dom[i + 1])["syllabic"] == "+"
                    ):
                        matched = False
                    elif pos == "coda" and not (
                        i == n - 1 or (i + 1 < n and _fast_fv(dom[i + 1])["syllabic"] == "-")
                    ):
                        matched = False
                    if matched and rule.left_context_predicate:
                        if i == 0 or not _fast_matches(dom[i - 1], rule.left_context_predicate):
                            matched = False
                    if matched and rule.right_context_predicate:
                        if i + 1 >= n or not _fast_matches(dom[i + 1], rule.right_context_predicate):
                            matched = False
                    if matched and live_n - 1 >= min_slots_after:
                        live_n -= 1
                        continue
                kept.append(sym)
            if len(kept) < n:
                new_vvv, new_zero_c = _creates_new_vvv_or_zero_c_polysyllable(dom, kept)
                if new_vvv or new_zero_c:
                    return True
    return False


def _sinosphere_substitute_introduces_illegal_coda_on_words(
    rule: ExecutableSoundRule,
    lexical_words: Sequence[tuple[str, ...]],
) -> bool:
    """Return True iff ``SUBSTITUTE`` rule maps any coda consonant outside ``SINOSPHERE_ALLOWED_CODAS``."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not lexical_words:
        return False
    if rule.syllable_position in ("onset", "word_initial", "intervocalic", "nucleus"):
        return False
    for raw_w in lexical_words:
        domains: list[list[str]] = [[]]
        for tok in raw_w:
            if tok == "+":
                domains.append([])
                continue
            if is_boundary_token(tok) or is_chao_tone_token(tok):
                continue
            if is_known_bipa_segment(tok):
                domains[-1].append(_fast_canon(tok))
        for dom in domains:
            n = len(dom)
            for i, sym in enumerate(dom):
                if _fast_fv(sym)["syllabic"] != "-":
                    continue
                is_coda_pos = (i == n - 1) or (
                    i > 0 and _fast_fv(dom[i - 1])["syllabic"] == "+" and i + 1 < n and _fast_fv(dom[i + 1])["syllabic"] == "-"
                )
                if not is_coda_pos:
                    continue
                if not _matches_target(sym, rule.target_predicate, rule.target_symbols):
                    continue
                if rule.left_context_predicate and (i == 0 or not _fast_matches(dom[i - 1], rule.left_context_predicate)):
                    continue
                if rule.right_context_predicate and (i + 1 >= n or not _fast_matches(dom[i + 1], rule.right_context_predicate)):
                    continue
                out = _resolve_substitute_symbol(sym, rule)
                if out is not None and out != sym and _fast_fv(out)["syllabic"] == "-" and out not in SINOSPHERE_ALLOWED_CODAS:
                    return True
    return False


def _substitute_creates_labialized_before_w_on_words(
    rule: ExecutableSoundRule,
    lexical_words: Sequence[tuple[str, ...]],
) -> bool:
    """Return True iff ``SUBSTITUTE`` rule creates a new adjacent ``Cʷ w`` pair on ``lexical_words``."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not lexical_words:
        return False
    for raw_w in lexical_words:
        domains: list[list[str]] = [[]]
        for tok in raw_w:
            if tok == "+":
                domains.append([])
                continue
            if is_boundary_token(tok) or is_chao_tone_token(tok):
                continue
            if is_known_bipa_segment(tok):
                domains[-1].append(_fast_canon(tok))
        for dom in domains:
            n = len(dom)
            if n < 2:
                continue
            pre_cnt = sum(
                1 for i in range(n - 1) if _is_labialized_consonant(dom[i]) and _is_w_glide(dom[i + 1])
            )
            post_dom = list(dom)
            for i, sym in enumerate(dom):
                if not _matches_target(sym, rule.target_predicate, rule.target_symbols):
                    continue
                if rule.left_context_predicate and (i == 0 or not _fast_matches(dom[i - 1], rule.left_context_predicate)):
                    continue
                if rule.right_context_predicate and (i + 1 >= n or not _fast_matches(dom[i + 1], rule.right_context_predicate)):
                    continue
                out = _resolve_substitute_symbol(sym, rule)
                if out is not None and out != sym:
                    post_dom[i] = _fast_canon(out)
            post_cnt = sum(
                1 for i in range(n - 1) if _is_labialized_consonant(post_dom[i]) and _is_w_glide(post_dom[i + 1])
            )
            if post_cnt > pre_cnt:
                return True
    return False


def _delete_has_hidden_guard_skip_on_words(
    rule: ExecutableSoundRule,
    lexical_words: Sequence[tuple[str, ...]],
) -> bool:
    """Return True iff ``DELETE`` rule triggers a hidden minimality/sole-vowel/B1 skip on ``lexical_words``."""
    if rule.operation is not RuleOperation.DELETE or not lexical_words:
        return False
    min_slots_after = max(1, int(rule.min_domain_slots_after))
    min_syls_before = max(1, int(rule.min_domain_syllables_before))
    for raw_w in lexical_words:
        domains: list[list[str]] = [[]]
        for tok in raw_w:
            if tok == "+":
                domains.append([])
                continue
            if is_boundary_token(tok) or is_chao_tone_token(tok):
                continue
            if is_known_bipa_segment(tok):
                domains[-1].append(_fast_canon(tok))
        for dom in domains:
            n = len(dom)
            if n == 0:
                continue
            dom_v = sum(1 for s in dom if _fast_fv(s)["syllabic"] == "+")
            live_n = n
            live_v = dom_v
            del_v = 0
            for i, sym in enumerate(dom):
                if not _matches_target(sym, rule.target_predicate, rule.target_symbols):
                    continue
                pos = rule.syllable_position
                if pos == "word_initial" and i != 0:
                    continue
                if pos == "word_final" and i != n - 1:
                    continue
                if pos == "intervocalic" and not (
                    0 < i < n - 1
                    and _fast_fv(dom[i - 1])["syllabic"] == "+"
                    and _fast_fv(dom[i + 1])["syllabic"] == "+"
                ):
                    continue
                if pos == "coda" and not (
                    i == n - 1 or (i + 1 < n and _fast_fv(dom[i + 1])["syllabic"] == "-")
                ):
                    continue
                if rule.left_context_predicate and (i == 0 or not _fast_matches(dom[i - 1], rule.left_context_predicate)):
                    continue
                if rule.right_context_predicate and (i + 1 >= n or not _fast_matches(dom[i + 1], rule.right_context_predicate)):
                    continue
                # Check multi-slot contexts (ignoring stress marks since raw tuples carry no stress).
                if rule.left_context_predicates:
                    ok_l = True
                    n_l = len(rule.left_context_predicates)
                    for d in range(n_l):
                        pred = rule.left_context_predicates[n_l - 1 - d]
                        pos_l = i - 1 - d
                        if pred.get("_boundary") == "#":
                            if pos_l != -1:
                                ok_l = False
                                break
                        else:
                            if pos_l < 0 or pos_l >= n:
                                ok_l = False
                                break
                            feat_p = {k: v for k, v in pred.items() if k in FEATURE_NAMES}
                            if feat_p and not _fast_matches(dom[pos_l], feat_p):
                                ok_l = False
                                break
                    if not ok_l:
                        continue
                if rule.right_context_predicates:
                    ok_r = True
                    for d, pred in enumerate(rule.right_context_predicates):
                        pos_r = i + 1 + d
                        if pred.get("_boundary") == "#":
                            if pos_r != n:
                                ok_r = False
                                break
                        else:
                            if pos_r < 0 or pos_r >= n:
                                ok_r = False
                                break
                            feat_p = {k: v for k, v in pred.items() if k in FEATURE_NAMES}
                            if feat_p and not _fast_matches(dom[pos_r], feat_p):
                                ok_r = False
                                break
                    if not ok_r:
                        continue
                is_v = _fast_fv(sym)["syllabic"] == "+"
                if dom_v < min_syls_before:
                    return True
                if is_v and del_v >= 1:
                    return True
                if live_n - 1 < min_slots_after:
                    return True
                if is_v and live_v <= 1:
                    return True
                live_n -= 1
                if is_v:
                    live_v -= 1
                    del_v += 1
    return False


def adapt_rule_for_recipient_branch(
    rule: ExecutableSoundRule,
    recipient_inventory: PhonemeInventory,
    config: SimulationConfig,
    *,
    new_rule_id: str,
    lexical_words: Sequence[tuple[str, ...]] = (),
    recipient_forms: Sequence[WordForm] = (),
    candidate_forms: Sequence[WordForm] | None = None,
    syllable_grammar: SyllabificationGrammar | None = None,
) -> ExecutableSoundRule | None:
    """Adapt a regular segmental ``ExecutableSoundRule`` for a recipient branch.

    Used by both *Sprachbund* areal sound-change diffusion (#6) and post-split
    dialect-continuum linkage (#7):
    - Rejects tone-CTMC rules (``TONOGENESIS_CODA``, ``REGISTROGENESIS_ONSET``).
    - Verifies ``rule`` matches ``>= 1`` live segment in the recipient's complete
      live attested union (``core ∪ marginal ∪ live forms/words``).
    - Recomputes ``explicit_mapping`` over the complete live attested segment union
      for natural-class / feature-delta ``SUBSTITUTE`` rules so all matching recipient
      segments (including marginal phonemes) participate cleanly.
    - Enforces PHOIBLE upper-quantile homeostasis and unconditioned deletion/merger
      floors strictly on native-core ``recipient_inventory.size``.
    """
    op = rule.operation
    if op in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET):
        return None

    # Iter-8 SP-Bug4: Build complete live attested segment union (core U marginal U live forms/words).
    live_seg_set: set[str] = set(recipient_inventory.active_segment_set)
    for wf_ad in recipient_forms:
        for sl_ad in wf_ad.slots:
            sym_ad = _fast_canon(sl_ad.symbol)
            if is_known_bipa_segment(sym_ad):
                live_seg_set.add(sym_ad)
    if candidate_forms:
        for wf_ad in candidate_forms:
            for sl_ad in wf_ad.slots:
                sym_ad = _fast_canon(sl_ad.symbol)
                if is_known_bipa_segment(sym_ad):
                    live_seg_set.add(sym_ad)
    for w_ad in lexical_words:
        for raw_ad in w_ad:
            sym_ad = _fast_canon(raw_ad)
            if is_known_bipa_segment(sym_ad):
                live_seg_set.add(sym_ad)

    active_segs = tuple(sorted(live_seg_set))
    if not active_segs:
        return None
    active_set = frozenset(active_segs)
    eff_gram_ad = syllable_grammar if syllable_grammar is not None else SyllabificationGrammar()

    p_cfg = config.phonology
    min_c = int(p_cfg.homeostasis_min_consonants)
    min_v = int(p_cfg.homeostasis_min_vowels)
    max_inv = int(p_cfg.homeostasis_max_inventory)

    # 1. Match live targets against recipient's complete active (core + marginal + attested) segments.
    if op is RuleOperation.VOWEL_HARMONY:
        active_vowels = tuple(s for s in active_segs if _fast_fv(s)["syllabic"] == "+")
        if len(active_vowels) < 2:
            return None
        matching_targets = tuple(
            v
            for v in active_vowels
            if (not rule.target_predicate or _fast_matches(v, rule.target_predicate))
        )
        if not matching_targets:
            return None
        if lexical_words:
            target_set = set(matching_targets)
            has_harmony_word = False
            for w in lexical_words:
                v_cnt = 0
                has_t = False
                for raw in w:
                    sym = _fast_canon(raw)
                    if _fast_fv(sym)["syllabic"] == "+":
                        v_cnt += 1
                        if sym in target_set:
                            has_t = True
                if v_cnt >= 2 and has_t:
                    has_harmony_word = True
                    break
            if not has_harmony_word:
                return None
    else:
        matching_targets = tuple(
            sym
            for sym in active_segs
            if _matches_target(sym, rule.target_predicate, rule.target_symbols)
        )
        if not matching_targets:
            return None

        matching_second: tuple[str, ...] = ()
        needs_second = op in (
            RuleOperation.COALESCE,
            RuleOperation.METATHESIS,
            RuleOperation.COMPENSATORY_LENGTHENING,
        )
        if needs_second:
            matching_second = tuple(
                sym
                for sym in active_segs
                if _matches_target(sym, rule.second_target_predicate, rule.second_target_symbols)
            )
            if not matching_second:
                return None

        if op is RuleOperation.EPENTHESIS and rule.insert_symbol is None:
            return None

        if lexical_words:
            t1_set = set(matching_targets)
            if needs_second:
                t2_set = set(matching_second)
                matched_word = any(
                    len(w) >= 2
                    and any(_fast_canon(s) in t1_set for s in w)
                    and any(_fast_canon(s) in t2_set for s in w)
                    for w in lexical_words
                )
            else:
                matched_word = any(
                    any(_fast_canon(s) in t1_set for s in w) for w in lexical_words
                )
            if not matched_word:
                return None

    # 2. Recompute explicit_mapping for SUBSTITUTE over recipient_inventory.all_active_segments.
    new_explicit: dict[str, str] | None = None
    new_target_symbols: tuple[str, ...] = rule.target_symbols
    produced_outputs: set[str] = set()
    if op is RuleOperation.SUBSTITUTE:
        recomputed: dict[str, str] = {}
        if not rule.target_symbols and rule.feature_delta:
            # True natural-class feature-delta rule: extend across recipient's matching class members
            # while honoring existing explicit_mapping entries and filtering phonetic absurdities.
            delta_map = _resolve_series_delta_mapping(matching_targets, rule.feature_delta)
            for sym in matching_targets:
                out_sym = rule.explicit_mapping.get(sym) if sym in rule.explicit_mapping else delta_map.get(sym)
                if out_sym is not None and out_sym != sym:
                    recomputed[sym] = out_sym
        else:
            for sym in matching_targets:
                out_sym = _resolve_substitute_symbol(sym, rule)
                if out_sym is not None and out_sym != sym:
                    recomputed[sym] = out_sym
        # Strict Same-Major-Manner Class Invariance + universal is_articulatory_step_plausible filter
        # (exempting pure manner-preserving secondary articulation such as {k, g, ŋ} > {kʲ, gʲ, ŋʲ}).
        if not _is_pure_secondary_articulation_map(list(recomputed.items())):
            donor_src_sample = next(iter(rule.explicit_mapping), None) or (
                rule.target_symbols[0] if rule.target_symbols else None
            )
            pref_manner = major_manner_class(donor_src_sample) if donor_src_sample and is_known_bipa_segment(donor_src_sample) else None
            recomputed = _partition_mapping_to_single_manner(recomputed, preferred_manner=pref_manner)
        eff_l_ad = rule.left_context_predicates or rule.left_context_predicate or None
        eff_r_ad = rule.right_context_predicates or rule.right_context_predicate or None
        recomputed = {
            s_k: d_v
            for s_k, d_v in recomputed.items()
            if is_articulatory_step_plausible(
                s_k,
                d_v,
                left_ctx=eff_l_ad,
                right_ctx=eff_r_ad,
                syllable_pos=rule.syllable_position,
                inventory_segments=active_set,
            )
        }
        if not recomputed:
            return None
        new_explicit = recomputed
        produced_outputs = set(recomputed.values())
        was_pruned_ad = set(recomputed) != set(matching_targets)
        if was_pruned_ad or rule.target_symbols:
            new_target_symbols = tuple(sorted(recomputed))
        else:
            new_target_symbols = _tighten_target_symbols(rule.target_predicate, recomputed, active_segs)
    elif op is RuleOperation.EPENTHESIS:
        assert rule.insert_symbol is not None
        produced_outputs = {rule.insert_symbol}
    elif op is RuleOperation.SPLIT:
        if rule.split_outputs is None:
            return None
        produced_outputs = set(rule.split_outputs)
    elif op is RuleOperation.COALESCE:
        if rule.explicit_mapping:
            produced_outputs = set(rule.explicit_mapping.values())
        elif rule.insert_symbol is not None:
            produced_outputs = {rule.insert_symbol}
        elif rule.feature_delta:
            for sym in matching_targets:
                out_sym = _resolve_substitute_symbol(sym, rule)
                if out_sym is not None:
                    produced_outputs.add(out_sym)
    elif op is RuleOperation.COMPENSATORY_LENGTHENING:
        for sym in matching_targets:
            out_sym = _resolve_substitute_symbol(sym, rule)
            if out_sym is not None:
                produced_outputs.add(out_sym)
    elif op is RuleOperation.VOWEL_HARMONY and rule.harmony_feature is not None:
        vh_pole = vowel_harmony_trigger_pole(rule)
        if vh_pole is not None:
            if not any(
                _fast_fv(v)[rule.harmony_feature] == vh_pole
                for v in active_segs
                if _fast_fv(v)["syllabic"] == "+"
            ):
                return None
        h_map_recip = _compute_vowel_harmony_mapping(rule, matching_targets, pole=vh_pole)
        if not h_map_recip:
            return None
        produced_outputs = set(h_map_recip.values())
        if len(produced_outputs - recipient_inventory.vowel_set) > 2:
            return None
        new_explicit = h_map_recip
    elif op is RuleOperation.DELETE:
        # Iter-18 SP-18.3: Under recipient final stress, never adopt unguarded word-final vowel apocope.
        if (
            config.prosody_tone.stress_system == "final"
            and _is_word_final_vowel_apocope(rule)
            and rule.syllable_position != "unstressed"
            and rule.target_predicate.get("_stressed") != "-"
        ):
            return None
        # TONAL_SINOSPHERE apocope coda canon guard during areal/linkage adaptation.
        if (
            config.preset is PresetName.TONAL_SINOSPHERE
            and _is_word_final_vowel_apocope(rule)
            and lexical_words
        ):
            t_set_del = set(matching_targets)
            for w in lexical_words:
                if len(w) >= 2 and _fast_canon(w[-1]) in t_set_del:
                    stranded = _fast_canon(w[-2])
                    if (
                        is_known_bipa_segment(stranded)
                        and _fast_fv(stranded)["syllabic"] == "-"
                        and stranded not in SINOSPHERE_ALLOWED_CODAS
                    ):
                        return None

        # B1.2 + Iter-5 RCB: Candidate-level VVV+, 0-C, zero-hidden-skip & root-morph vowel guard
        # on recipient lexicon (forms U candidate_forms, or lexical_words fallback).
        if _consonant_delete_violates_vvv_or_zero_c_on_words(rule, lexical_words):
            return None
        if recipient_forms or candidate_forms:
            ok_rf_del, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(
                rule,
                recipient_inventory,
                recipient_forms,
                config,
                eff_gram_ad,
                strict_tail=True,
                candidate_forms=candidate_forms,
            )
            if not ok_rf_del:
                return None
        elif _delete_has_hidden_guard_skip_on_words(rule, lexical_words):
            return None

    # 3. Enforce PHOIBLE upper-quantile homeostasis, lower floors, & strict Tier-(a)+(b) floors (#277 Q1(a)).
    novel_outputs = produced_outputs - recipient_inventory.segment_set
    n_novel = len(novel_outputs)
    if n_novel > 0:
        if recipient_inventory.size + n_novel > max_inv - 2:
            return None
        if recipient_inventory.size >= 33 and n_novel > 2:
            return None

    is_unconditioned = (
        not rule.left_context_predicate
        and not rule.right_context_predicate
        and not rule.left_context_predicates
        and not rule.right_context_predicates
        and rule.syllable_position == "any"
    )
    adapted_candidate = replace(
        rule,
        rule_id=new_rule_id,
        target_predicate=dict(rule.target_predicate),
        feature_delta=dict(rule.feature_delta),
        left_context_predicate=dict(rule.left_context_predicate),
        right_context_predicate=dict(rule.right_context_predicate),
        left_context_predicates=tuple(dict(p) for p in rule.left_context_predicates),
        right_context_predicates=tuple(dict(p) for p in rule.right_context_predicates),
        target_symbols=new_target_symbols,
        explicit_mapping=(dict(new_explicit) if new_explicit is not None else dict(rule.explicit_mapping)),
        second_target_predicate=dict(rule.second_target_predicate),
        enforce_hard_pronounceability=rule.enforce_hard_pronounceability,
    )
    # B2.3 Sinosphere coda re-scoping on recipient SUBSTITUTE rules before rejection.
    if (
        config.preset is PresetName.TONAL_SINOSPHERE
        and op is RuleOperation.SUBSTITUTE
        and lexical_words
        and _sinosphere_substitute_introduces_illegal_coda_on_words(adapted_candidate, lexical_words)
    ):
        if adapted_candidate.syllable_position == "any":
            adapted_candidate = replace(adapted_candidate, syllable_position="onset")
            is_unconditioned = False
        else:
            return None
    if (
        op is RuleOperation.SUBSTITUTE
        and (
            adapted_candidate.feature_delta.get("round") == "+"
            or any(
                _is_labialized_consonant(v)
                for v in adapted_candidate.explicit_mapping.values()
                if is_known_bipa_segment(v)
            )
        )
    ):
        if _substitute_creates_labialized_before_w_on_words(adapted_candidate, lexical_words):
            return None
        if recipient_forms or candidate_forms:
            tmap_ad = recipient_inventory.copy_tone_map()
            gram_ad = SyllabificationGrammar()
            for rf in (*(recipient_forms or ()), *(candidate_forms or ())):
                nf_ad, _, ch_ad = apply_rule_to_form(
                    rf,
                    adapted_candidate,
                    grammar=gram_ad,
                    prosody_cfg=config.prosody_tone,
                    tone_map=tmap_ad,
                    _skip_pre_syllabify=bool(rf.syllables),
                    _skip_post_syllabify=True,
                )
                if ch_ad and _rule_creates_labialized_before_w(rf, nf_ad):
                    return None
    if _rule_plausibility_and_context_multiplier(adapted_candidate, recipient_inventory, config=config) <= 0.0:
        return None

    # Iter-7 SP2 & SP3: Proposal/areal-acceptance checks on recipient_forms U candidate_forms
    # for hard pronounceability (tautomorphemic only; heteromorphemic C_i - C_i stays legal!)
    # and vowel-breaking SPLIT monomorphemic VVV+ prevention.
    is_vowel_breaking_split_ad = (
        op is RuleOperation.SPLIT
        and (
            (
                adapted_candidate.split_outputs is not None
                and sum(1 for sym in adapted_candidate.split_outputs if _fast_fv(sym)["syllabic"] == "+") >= 2
            )
            or (
                adapted_candidate.split_outputs is None
                and (
                    adapted_candidate.target_predicate.get("syllabic") == "+"
                    or any(_fast_fv(s)["syllabic"] == "+" for s in adapted_candidate.target_symbols)
                )
            )
        )
    )
    needs_hp_check_ad = bool(
        adapted_candidate.enforce_hard_pronounceability
        and (
            op in (RuleOperation.DELETE, RuleOperation.EPENTHESIS, RuleOperation.METATHESIS)
            or (
                op is RuleOperation.SUBSTITUTE
                and (
                    not adapted_candidate.explicit_mapping
                    or any(v in LARYNGEAL_SYMBOLS for v in adapted_candidate.explicit_mapping.values())
                    or adapted_candidate.feature_delta.get("syllabic") == "-"
                    or any(
                        _fast_fv(s)["syllabic"] == "+" and _fast_fv(d)["syllabic"] == "-"
                        for s, d in adapted_candidate.explicit_mapping.items()
                    )
                )
            )
        )
    )
    if (is_vowel_breaking_split_ad or needs_hp_check_ad) and (recipient_forms or candidate_forms):
        tmap_hp = recipient_inventory.copy_tone_map()
        gram_hp = syllable_grammar if syllable_grammar is not None else SyllabificationGrammar()
        seen_hp_ids: set[str] = set()
        for rf in (*(recipient_forms or ()), *(candidate_forms or ())):
            if rf.form_id in seen_hp_ids:
                continue
            seen_hp_ids.add(rf.form_id)
            nf_hp, _, ch_hp = apply_rule_to_form(
                rf,
                adapted_candidate,
                grammar=gram_hp,
                prosody_cfg=config.prosody_tone,
                tone_map=tmap_hp,
                _skip_pre_syllabify=bool(rf.syllables),
                _skip_post_syllabify=True,
                _emit_edges=False,
            )
            if not ch_hp:
                continue
            if is_vowel_breaking_split_ad and _creates_monomorphemic_vvv(rf, nf_hp):
                return None
            if needs_hp_check_ad and _form_transition_violates_hard_pronounceability(
                rf, nf_hp, gram_hp, operation=op
            ):
                return None
            if needs_hp_check_ad and _form_transition_violates_narrow_phonotactic_guards(
                rf,
                nf_hp,
                adapted_candidate,
                gram_hp,
                stress_system=config.prosody_tone.stress_system,
            ) is not None:
                return None
    elif is_vowel_breaking_split_ad and lexical_words:
        t_set_sp = set(matching_targets)
        for w in lexical_words:
            for w_i, raw_sym in enumerate(w):
                if _fast_canon(raw_sym) in t_set_sp:
                    left_v = w_i > 0 and _fast_fv(_fast_canon(w[w_i - 1]))["syllabic"] == "+"
                    right_v = w_i + 1 < len(w) and _fast_fv(_fast_canon(w[w_i + 1]))["syllabic"] == "+"
                    if left_v or right_v:
                        return None

    pre_c = recipient_inventory.consonant_set
    pre_v = recipient_inventory.vowel_set
    if op is RuleOperation.DELETE and is_unconditioned:
        del_c_set = {s for s in matching_targets if s in pre_c}
        del_v_set = {s for s in matching_targets if s in pre_v}
        post_c = pre_c - del_c_set
        post_v = pre_v - del_v_set
        if (del_c_set and len(post_c) < min_c) or (del_v_set and len(post_v) < min_v):
            return None
        ok_fl, _ = validate_post_rule_inventory_floors(
            post_c | post_v, pre_c | pre_v, rule=adapted_candidate, strict_tail=True
        )
        if not ok_fl:
            return None
    elif op is RuleOperation.SUBSTITUTE and is_unconditioned and new_explicit is not None:
        core_explicit = {
            src: dst
            for src, dst in new_explicit.items()
            if src in recipient_inventory.segment_set
        }
        post_c = (pre_c - set(core_explicit)) | {
            dst for dst in core_explicit.values() if _fast_fv(dst)["syllabic"] == "-"
        }
        post_v = (pre_v - set(core_explicit)) | {
            dst for dst in core_explicit.values() if _fast_fv(dst)["syllabic"] == "+"
        }
        if len(post_c) < min_c or len(post_v) < min_v:
            return None
        ok_fl, _ = validate_post_rule_inventory_floors(
            post_c | post_v, pre_c | pre_v, rule=adapted_candidate, strict_tail=True
        )
        if not ok_fl:
            return None
    else:
        post_c = pre_c | {s for s in produced_outputs if _fast_fv(s)["syllabic"] == "-"}
        post_v = pre_v | {s for s in produced_outputs if _fast_fv(s)["syllabic"] == "+"}
        ok_fl, _ = validate_post_rule_inventory_floors(
            post_c | post_v, pre_c | pre_v, rule=adapted_candidate, strict_tail=True
        )
        if not ok_fl:
            return None

    # Also verify non-empty target intersection with active_set for safety.
    if op is RuleOperation.SUBSTITUTE and new_explicit is not None:
        if not (set(new_explicit) & active_set):
            return None

    # Re-sync description and DSL projection against recipient's complete live segment union.
    adapted_synced, _, _ = regenerate_rule_dsl_and_description(
        adapted_candidate,
        inventory_segments=active_segs,
        syllable_grammar=syllable_grammar,
    )
    return adapted_synced


def build_identical_vowel_coalesce_rule(
    forms: Sequence[WordForm],
    *,
    branch_id: str,
    rule_index: int,
    step_order: int = 0,
    time_from_root_ky: float = 0.0,
    inventory_segments: Iterable[str] = (),
    min_forms: int = 2,
    rule_id: str | None = None,
    syllable_grammar: SyllabificationGrammar | None = None,
) -> ExecutableSoundRule | None:
    """Build an explicit logged ``COALESCE`` rule (e.g. ``i i > iː``) when ``>= min_forms`` forms
    contain adjacent identical vowels within a ``+``-delimited prosodic domain (`#286 RCD.4c`).

    Returns ``None`` if no vowel has at least ``min_forms`` distinct forms with adjacent identical
    occurrences. The returned rule has ``min_domain_slots_after=1`` and a clean literal DSL
    projection (e.g. ``i i > iː``) so ``ForwardRuleEngine`` replays it with 100% parity.
    """
    _ = time_from_root_ky
    if not forms or min_forms < 1:
        return None

    pair_form_counts: dict[str, int] = {}
    for form in forms:
        slots = form.slots
        if len(slots) < 2:
            continue
        cuts = _compound_cuts(form, True)
        seen_in_form: set[str] = set()
        for i in range(len(slots) - 1):
            if i in cuts:
                continue
            s1 = _fast_canon(slots[i].symbol)
            s2 = _fast_canon(slots[i + 1].symbol)
            if s1 != s2:
                continue
            if is_known_bipa_segment(s1) and _fast_fv(s1)["syllabic"] == "+":
                seen_in_form.add(s1)
        for v_sym in seen_in_form:
            pair_form_counts[v_sym] = pair_form_counts.get(v_sym, 0) + 1

    qualifying = [(v, cnt) for v, cnt in pair_form_counts.items() if cnt >= min_forms]
    if not qualifying:
        return None
    # Deterministic tie-breaking: highest form count, then lexicographically smallest vowel symbol.
    v_target = min(qualifying, key=lambda kv: (-kv[1], kv[0]))[0]

    inv_set = {
        _fast_canon(s)
        for s in inventory_segments
        if not is_boundary_token(s) and not is_chao_tone_token(s) and is_known_bipa_segment(s)
    }
    inv_has_long_v = any(
        _fast_fv(s)["syllabic"] == "+" and _fast_fv(s)["long"] == "+" for s in inv_set
    )

    if _fast_fv(v_target)["long"] == "+":
        v_out = v_target
    else:
        long_cand = apply_feature_delta(v_target, {"long": "+"}, allow_nearest_fallback=False)
        if (
            long_cand is not None
            and long_cand != "əː"
            and is_known_bipa_segment(long_cand)
            and (
                long_cand in inv_set
                or inv_has_long_v
                or v_target in ("a", "e", "i", "o", "u")
            )
        ):
            v_out = long_cand
        else:
            v_out = v_target

    rid = rule_id or f"R_{branch_id}_{rule_index:04d}_coal_{step_order:04d}"
    v_pred = _minimal_predicate_for_symbol(v_target)
    cand_rule = ExecutableSoundRule(
        rule_id=rid,
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COALESCE,
        target_predicate=dict(v_pred),
        target_symbols=(v_target,),
        second_target_predicate=dict(v_pred),
        second_target_symbols=(v_target,),
        explicit_mapping={f"{v_target}+{v_target}": v_out},
        allow_nearest_fallback=False,
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
        description=f"Identical hiatus vowel coalescence: {v_target} {v_target} > {v_out}",
    )
    synced, _, _ = regenerate_rule_dsl_and_description(
        cand_rule,
        inventory_segments=(inv_set | {v_target, v_out}) if inv_set else None,
        syllable_grammar=syllable_grammar,
    )
    # Iter-8 SP-Bug2: Reject 0-hit companion _coal rules right at proposal time.
    if not any(
        apply_rule_to_form(f, synced, grammar=syllable_grammar, _emit_edges=False)[2]
        for f in forms
    ):
        return None
    return synced


# ---------------------------------------------------------------------------
# `$CLASS_ID` / `{a, b}` DSL Projection & `PhonemeClassFile` Compiler (`B8`)
# ---------------------------------------------------------------------------


def _sanitize_class_id(raw: str) -> str:
    """Sanitize a string into a strict `_CLASS_ID_RE`-compliant identifier (zero ``__``)."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.upper())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return "CLS_SEG"
    if not cleaned[0].isalpha():
        cleaned = f"CLS_{cleaned}"
    return cleaned


def _synthetic_class_id_for_predicate(predicate: Mapping[str, FeatureValue]) -> str:
    """Return the deterministic sanitized synthetic ``CLS_*`` ID for a custom feature bundle."""
    key = tuple(sorted(predicate.items()))
    parts = [f"{'POS' if v == '+' else ('NEG' if v == '-' else 'ZERO')}_{k}" for k, v in key]
    return _sanitize_class_id("CLS_" + "_".join(parts[:3]))


def _predicate_to_dsl_atom(
    predicate: Mapping[str, FeatureValue],
    explicit_symbols: tuple[str, ...] = (),
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Compile a target/context predicate into a valid DSL atom (single symbol, `{a, b}`, or `$CLASS_ID`).

    Guarantees strictly zero ``!`` negation and zero ``__`` in class IDs.
    """
    if explicit_symbols:
        unique = tuple(sorted(dict.fromkeys(canonicalize_bipa_token(s) for s in explicit_symbols)))
        if len(unique) == 1:
            return unique[0], ()
        return "{" + ", ".join(unique) + "}", ()

    if not predicate:
        return "", ()

    key = tuple(sorted(predicate.items()))
    std_cls = _BUNDLE_TO_CLASS_ID.get(key)
    if std_cls is not None:
        return f"${std_cls}", (std_cls,)

    # Export non-low front vowel palatalization triggers as explicit {e, i, ...} disjunction
    # whenever inventory_segments is provided so ForwardRuleEngine replays them identically.
    if predicate == _NONLOW_FRONT_VOWEL_PRED and inventory_segments is not None:
        matched_nlf = members_of_feature_bundle(predicate, inventory=inventory_segments)
        if matched_nlf:
            if len(matched_nlf) == 1:
                return matched_nlf[0], ()
            return "{" + ", ".join(matched_nlf) + "}", ()

    # B2.2 (FAM_02 C2.5 fix): NEVER collapse multi-feature consonant sub-predicates (like
    # {"syllabic": "-", "continuant": "+"} or {"syllabic": "-", "continuant": "+", "voice": "+"})
    # to a lossy superclass like $CONSONANT! Project exact feature brackets [+continuant, -syllabic]
    # whenever all features are supported by ForwardRuleEngine (single-segment predicates still emit
    # the exact literal symbol).
    if predicate.get("syllabic") == "-":
        global_matched_c = members_of_feature_bundle(predicate, inventory=None)
        if len(global_matched_c) == 1:
            return global_matched_c[0], ()
        if len(predicate) <= 6 and all(feat in _FER_SUPPORTED_FEATURES for feat in predicate):
            bracket = "[" + ", ".join(f"{val}{feat}" for feat, val in sorted(predicate.items())) + "]"
            return bracket, ()
        matched_c = members_of_feature_bundle(predicate, inventory=inventory_segments)
        if 1 <= len(matched_c) <= 12:
            if len(matched_c) == 1:
                return matched_c[0], ()
            return "{" + ", ".join(matched_c) + "}", ()
        cid = _synthetic_class_id_for_predicate(predicate)
        return f"${cid}", (cid,)

    matched = members_of_feature_bundle(predicate, inventory=inventory_segments)
    if 1 <= len(matched) <= 6:
        if len(matched) == 1:
            return matched[0], ()
        return "{" + ", ".join(matched) + "}", ()

    # Multi-feature vowel sub-predicates not matching a standard class exactly (e.g. [-long, +syllabic]):
    # emit exact feature brackets instead of silently dropping features to $VOWEL!
    if predicate.get("syllabic") == "+":
        if len(predicate) <= 6 and all(feat in _FER_SUPPORTED_FEATURES for feat in predicate):
            bracket = "[" + ", ".join(f"{val}{feat}" for feat, val in sorted(predicate.items())) + "]"
            return bracket, ()

    # Fallback: clean synthetic class ID with single underscores only (preserves CLS_* for non-syllabic bundles).
    cid = _synthetic_class_id_for_predicate(predicate)
    return f"${cid}", (cid,)


def _multislot_pred_to_dsl_atom(
    pred: Mapping[str, str],
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    if pred.get("_boundary") == "#":
        return "#", ()
    stress_val = pred.get("_stressed")
    feat_only: dict[str, FeatureValue] = {
        k: v  # type: ignore[misc]
        for k, v in pred.items()
        if k not in ("_stressed", "_boundary")
    }
    base_atom, refs = _predicate_to_dsl_atom(feat_only, inventory_segments=inventory_segments)
    if stress_val in ("+", "-"):
        tag = "@stressed" if stress_val == "+" else "@unstressed"
        if base_atom:
            if base_atom.endswith("]") and "[" in base_atom:
                atom = f"{base_atom[:-1]}, {tag}]"
            else:
                atom = f"{base_atom}[{tag}]"
        else:
            atom = tag
        return atom, refs
    return base_atom, refs


def _format_syllable_position_anchor(
    anchor: Literal["onset", "coda"],
    syllable_grammar: SyllabificationGrammar | None = None,
) -> str:
    """Format ``@onset`` / ``@coda`` with optional non-default onset-splitting grammar overrides.

    When ``syllable_grammar`` is ``None`` or matches the universal default
    (``max_onset=2, allow_medial_glide=True, medial_glide_only=False, sonority_sequencing=True``),
    returns plain ``@onset`` / ``@coda`` unchanged. Otherwise emits ONLY the non-default
    parameter(s), e.g. ``@coda[max_onset=1]`` or ``@onset[max_onset=1,allow_medial_glide=false]``,
    making every exported ``dsl_projection`` 100% self-contained for stateless ``ForwardRuleEngine``.
    """
    if syllable_grammar is None:
        return f"@{anchor}"
    params: list[str] = []
    if syllable_grammar.max_onset != 2:
        params.append(f"max_onset={syllable_grammar.max_onset}")
    if not syllable_grammar.allow_medial_glide:
        params.append("allow_medial_glide=false")
    if syllable_grammar.medial_glide_only:
        params.append("medial_glide_only=true")
    if not syllable_grammar.sonority_sequencing:
        params.append("sonority_sequencing=false")
    if not params:
        return f"@{anchor}"
    return f"@{anchor}[{','.join(params)}]"


def _resolve_tonogenesis_coda_dsl_tone(
    tgt_syms: Sequence[str],
    *,
    tone_map: Mapping[str, str] | None = None,
) -> str:
    """Resolve the surface Chao tone token emitted on ``TONOGENESIS_CODA: ... & TONE:=<val>``."""
    if tone_map:
        cleaned = {
            str(k): str(v).strip()
            for k, v in tone_map.items()
            if str(v).strip()
        }
        if "H" in cleaned and "A" not in cleaned and "B" not in cleaned and "C" not in cleaned:
            return cleaned["H"]
        tgt_set = set(tgt_syms)
        if tgt_set and tgt_set <= {"h", "ɦ"} and "C" in cleaned:
            return cleaned["C"]
        if "B" in cleaned:
            return cleaned["B"]
        if "C" in cleaned:
            return cleaned["C"]
        if "H" in cleaned:
            return cleaned["H"]
        if cleaned:
            return cleaned[sorted(cleaned)[0]]
    return "⁵⁵"


def _dsl_environment_parts(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
    *,
    syllable_grammar: SyllabificationGrammar | None = None,
) -> tuple[str, str, list[str]]:
    """Build ``(left_str, right_str, referenced_class_ids)`` for rule environments.

    Emits multi-slot ``L _ R``, outer ``#`` anchors, and space-separated ``@stressed``,
    ``@unstressed``, ``@onset[...]``, and ``@coda[...]`` modifiers compatible with downstream DSL parsing.
    """
    refs: list[str] = []
    left_tokens: list[str] = []
    right_tokens: list[str] = []

    if rule.left_context_predicates:
        for slot_pred in rule.left_context_predicates:
            atom, slot_refs = _multislot_pred_to_dsl_atom(
                slot_pred, inventory_segments=inventory_segments
            )
            if atom:
                left_tokens.append(atom)
                refs.extend(slot_refs)
    elif rule.left_context_predicate:
        l_atom, l_refs = _predicate_to_dsl_atom(
            rule.left_context_predicate, inventory_segments=inventory_segments
        )
        if l_atom:
            left_tokens.append(l_atom)
            refs.extend(l_refs)

    if rule.right_context_predicates:
        for slot_pred in rule.right_context_predicates:
            atom, slot_refs = _multislot_pred_to_dsl_atom(
                slot_pred, inventory_segments=inventory_segments
            )
            if atom:
                right_tokens.append(atom)
                refs.extend(slot_refs)
    elif rule.right_context_predicate:
        r_atom, r_refs = _predicate_to_dsl_atom(
            rule.right_context_predicate, inventory_segments=inventory_segments
        )
        if r_atom:
            right_tokens.append(r_atom)
            refs.extend(r_refs)

    pos = rule.syllable_position
    if pos == "word_initial" and (not left_tokens or left_tokens[0] != "#"):
        left_tokens.insert(0, "#")
    elif pos == "word_final" and (not right_tokens or right_tokens[-1] != "#"):
        right_tokens.append("#")
    elif pos == "intervocalic":
        if not left_tokens:
            left_tokens.append("$VOWEL")
            refs.append("VOWEL")
        if not right_tokens:
            right_tokens.append("$VOWEL")
            refs.append("VOWEL")
    elif pos == "coda":
        coda_tok = _format_syllable_position_anchor("coda", syllable_grammar)
        if right_tokens and right_tokens[-1] == "#":
            right_tokens.insert(-1, coda_tok)
        else:
            right_tokens.append(coda_tok)
    elif pos == "onset":
        onset_tok = _format_syllable_position_anchor("onset", syllable_grammar)
        if right_tokens and right_tokens[-1] == "#":
            right_tokens.insert(-1, onset_tok)
        else:
            right_tokens.append(onset_tok)
    elif pos == "stressed":
        if right_tokens and right_tokens[-1] == "#":
            right_tokens.insert(-1, "@stressed")
        else:
            right_tokens.append("@stressed")
    elif pos == "unstressed":
        if right_tokens and right_tokens[-1] == "#":
            right_tokens.insert(-1, "@unstressed")
        else:
            right_tokens.append("@unstressed")

    return " ".join(left_tokens), " ".join(right_tokens), refs


def _format_dsl_environment(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
    *,
    syllable_grammar: SyllabificationGrammar | None = None,
) -> tuple[str, list[str]]:
    """Build optional `` / LEFT _ RIGHT`` suffix and collect any referenced class IDs."""
    left_str, right_str, refs = _dsl_environment_parts(
        rule, inventory_segments=inventory_segments, syllable_grammar=syllable_grammar
    )
    if not left_str and not right_str:
        return "", refs
    left_part = f"{left_str} " if left_str else ""
    right_part = f" {right_str}" if right_str else ""
    return f" / {left_part}_{right_part}", refs


def compile_rule_dsl_projection(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
    *,
    syllable_grammar: SyllabificationGrammar | None = None,
    tone_map: Mapping[str, str] | None = None,
    affix_tone_policy: AffixTonePolicy | str | None = None,
    pre_tone_map: Mapping[str, str] | None = None,
    pre_checked_tone_categories: Sequence[str] | None = None,
    pre_tone_regime: ToneRegime | None = None,
    post_tone_regime: ToneRegime | None = None,
    post_tone_domain: ToneDomain | None = None,
    max_targets_per_tbu: int = 3,
) -> tuple[str, tuple[str, ...]]:
    """Compile an ``ExecutableSoundRule`` into ``(dsl_projection, referenced_class_ids)``."""
    refs: list[str] = []
    env_str, env_refs = _format_dsl_environment(
        rule, inventory_segments=inventory_segments, syllable_grammar=syllable_grammar
    )
    eff_affix_policy_str = (
        affix_tone_policy.value
        if isinstance(affix_tone_policy, AffixTonePolicy)
        else (str(affix_tone_policy).strip().lower() if affix_tone_policy is not None else None)
    )
    affix_tone_clause = (
        " & AFFIX_TONE:=toneless" if eff_affix_policy_str == "toneless" else ""
    )

    if rule.operation is RuleOperation.TONOGENESIS_CODA:
        if rule.target_symbols:
            tgt_syms = tuple(
                dict.fromkeys(canonicalize_bipa_token(s) for s in rule.target_symbols)
            )
        elif inventory_segments is not None:
            inv_canon = {canonicalize_bipa_token(s) for s in inventory_segments}
            present_laryng = tuple(s for s in ("ʔ", "h", "ɦ") if s in inv_canon)
            tgt_syms = present_laryng if present_laryng else ("ʔ", "h")
        else:
            tgt_syms = ("ʔ", "h")
        lhs_t = "{" + ", ".join(tgt_syms) + "}"
        if env_str:
            tono_env_str = env_str
            tono_refs = tuple(dict.fromkeys(env_refs))
        else:
            coda_tok = _format_syllable_position_anchor("coda", syllable_grammar)
            tono_env_str = f" / _ {coda_tok}"
            tono_refs = ()
        emitted_tone = _resolve_tonogenesis_coda_dsl_tone(tgt_syms, tone_map=tone_map)
        return (
            f"TONOGENESIS_CODA: {lhs_t} > Ø{tono_env_str} & TONE:={emitted_tone}{affix_tone_clause}",
            tono_refs,
        )

    if rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
        reg_map: dict[str, str] = {}
        if rule.explicit_mapping:
            reg_map = {
                canonicalize_bipa_token(k): canonicalize_bipa_token(v)
                for k, v in rule.explicit_mapping.items()
                if canonicalize_bipa_token(k) != canonicalize_bipa_token(v)
            }
            if inventory_segments is not None:
                extra_reg = build_registrogenesis_onset_mapping(
                    inventory_segments,
                    aspirate_devoiced=rule.aspirate_devoiced,
                )
                for k, v in extra_reg.items():
                    reg_map.setdefault(k, v)
        elif inventory_segments is not None:
            reg_map = build_registrogenesis_onset_mapping(
                inventory_segments,
                aspirate_devoiced=rule.aspirate_devoiced,
            )
        onset_tok = _format_syllable_position_anchor("onset", syllable_grammar)
        split_clause = ""
        if pre_tone_map is not None and tone_map:
            split_h, split_l = build_registrogenesis_tone_split_maps(
                pre_tone_map=pre_tone_map,
                post_tone_map=tone_map,
                pre_checked_tone_categories=pre_checked_tone_categories,
                pre_tone_regime=pre_tone_regime,
                post_tone_regime=post_tone_regime,
                post_tone_domain=post_tone_domain,
                max_targets=max_targets_per_tbu,
            )
            if split_h or split_l:
                h_body = ",".join(f"{k}>{split_h[k]}" for k in sorted(split_h))
                l_body = ",".join(f"{k}>{split_l[k]}" for k in sorted(split_l))
                split_clause = f" & TONE_SPLIT_H:={{{h_body}}} & TONE_SPLIT_L:={{{l_body}}}"
        if reg_map:
            lhs_keys_r = sorted(reg_map.keys())
            rhs_vals_r = [reg_map[k] for k in lhs_keys_r]
            lhs_r = "{" + ", ".join(lhs_keys_r) + "}"
            rhs_r = "{" + ", ".join(rhs_vals_r) + "}"
            return (
                f"REGISTROGENESIS_ONSET: {lhs_r} > {rhs_r} / _ {onset_tok} & REGISTER:=L{split_clause}{affix_tone_clause}",
                (),
            )
        return (
            f"REGISTROGENESIS_ONSET: $VOICED_OBSTRUENT > $VOICELESS_OBSTRUENT / _ {onset_tok} & REGISTER:=L{split_clause}{affix_tone_clause}",
            ("VOICED_OBSTRUENT", "VOICELESS_OBSTRUENT"),
        )

    if rule.operation is RuleOperation.DELETE:
        lhs, lhs_refs = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        if not lhs:
            lhs = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(lhs_refs)
        refs.extend(env_refs)
        return f"{lhs} > Ø{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.EPENTHESIS:
        ins = rule.insert_symbol or "ə"
        anchor, anchor_refs = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        left_str, right_str, ep_env_refs = _dsl_environment_parts(
            rule, inventory_segments=inventory_segments, syllable_grammar=syllable_grammar
        )
        if anchor:
            refs.extend(anchor_refs)
            if rule.insert_side == "before":
                right_str = f"{anchor} {right_str}" if right_str else anchor
            else:
                left_str = f"{left_str} {anchor}" if left_str else anchor
        refs.extend(ep_env_refs)
        if not left_str and not right_str:
            ep_env_str = ""
        else:
            left_part = f"{left_str} " if left_str else ""
            right_part = f" {right_str}" if right_str else ""
            ep_env_str = f" / {left_part}_{right_part}"
        return f"Ø > {ins}{ep_env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.COALESCE:
        pair_items = [
            (k, v) for k, v in rule.explicit_mapping.items() if ("+" in k or " " in k)
        ]
        if len(pair_items) == 1 and (
            (rule.target_symbols and rule.second_target_symbols)
            or (not rule.target_predicate and not rule.second_target_predicate)
        ):
            k_pair, out_sym = pair_items[0]
            if "+" in k_pair:
                k_left, k_right = k_pair.split("+", 1)
            else:
                k_left, k_right = k_pair.split(None, 1)
            refs.extend(env_refs)
            return f"{canonicalize_bipa_token(k_left)} {canonicalize_bipa_token(k_right)} > {canonicalize_bipa_token(out_sym)}{env_str}", tuple(
                dict.fromkeys(refs)
            )
        lhs1, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs2, r2 = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        if not lhs1:
            lhs1 = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(r1)
        if not lhs2:
            lhs2 = "$GLIDE"
            refs.append("GLIDE")
        else:
            refs.extend(r2)
        if rule.explicit_mapping:
            outs = tuple(sorted(dict.fromkeys(rule.explicit_mapping.values())))
            rhs = outs[0] if len(outs) == 1 else "{" + ", ".join(outs) + "}"
        elif rule.insert_symbol is not None:
            rhs = rule.insert_symbol
        elif rule.feature_delta:
            delta_str = ",".join(f"{val}{feat}" for feat, val in sorted(rule.feature_delta.items()))
            rhs = f"\\1[{delta_str}]"
        else:
            rhs_pred = dict(rule.target_predicate)
            rhs_pred.update(rule.feature_delta)
            rhs, rr = _predicate_to_dsl_atom(rhs_pred, inventory_segments=inventory_segments)
            if not rhs:
                rhs = "$CONSONANT"
                refs.append("CONSONANT")
            else:
                refs.extend(rr)
        refs.extend(env_refs)
        return f"{lhs1} {lhs2} > {rhs}{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.SPLIT:
        lhs, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        if not lhs:
            lhs = "$VOWEL"
            refs.append("VOWEL")
        else:
            refs.extend(r1)
        refs.extend(env_refs)
        if rule.split_outputs is not None:
            rhs = f"{rule.split_outputs[0]} {rule.split_outputs[1]}"
        elif rule.explicit_mapping:
            first_out = next(iter(rule.explicit_mapping.values()))
            if "+" in first_out:
                p0, p1 = first_out.split("+", 1)
                rhs = f"{canonicalize_bipa_token(p0)} {canonicalize_bipa_token(p1)}"
            elif " " in first_out:
                parts = first_out.split()
                rhs = " ".join(canonicalize_bipa_token(p) for p in parts)
            else:
                rhs = canonicalize_bipa_token(first_out)
        elif len(rule.target_symbols) == 1:
            derived = _derive_default_split_outputs(rule.target_symbols[0], rule)
            if derived is not None:
                rhs = f"{derived[0]} {derived[1]}"
            else:
                rhs = "$VOWEL $VOWEL"
                refs.append("VOWEL")
        else:
            rhs = "$VOWEL $VOWEL"
            refs.append("VOWEL")
        return f"{lhs} > {rhs}{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.METATHESIS:
        lhs1, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs2, r2 = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        refs.extend(r1)
        refs.extend(r2)
        refs.extend(env_refs)
        a1 = lhs1 or "$STOP"
        a2 = lhs2 or "$LIQUID"
        if a1 == "$STOP":
            refs.append("STOP")
        if a2 == "$LIQUID":
            refs.append("LIQUID")
        return f"{a1} {a2} > \\2 \\1{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.COMPENSATORY_LENGTHENING:
        lhs_v, rv = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs_c, rc = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        if not lhs_v:
            lhs_v = "$VOWEL"
            refs.append("VOWEL")
        else:
            refs.extend(rv)
        if not lhs_c:
            lhs_c = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(rc)
        refs.extend(env_refs)
        return f"{lhs_v} {lhs_c} > \\1[+long]{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.VOWEL_HARMONY:
        pole = vowel_harmony_trigger_pole(rule)
        h_feat = rule.harmony_feature or "back"
        harm_map: dict[str, str] = {}
        if rule.explicit_mapping:
            harm_map = {
                canonicalize_bipa_token(k): canonicalize_bipa_token(v)
                for k, v in rule.explicit_mapping.items()
                if canonicalize_bipa_token(k) != canonicalize_bipa_token(v)
            }
        elif inventory_segments is not None:
            harm_map = _compute_vowel_harmony_mapping(rule, inventory_segments, pole=pole)

        if pole is not None:
            # Unidirectional Iter-3 VOWEL_HARMONY: emit explicit trigger vowel set & OPERATION prefix (RC3.1).
            trigger_pool: set[str] = set()
            if inventory_segments is not None:
                for seg in inventory_segments:
                    if is_known_bipa_segment(seg):
                        c_seg = canonicalize_bipa_token(seg)
                        if _fast_fv(c_seg)["syllabic"] == "+" and _fast_fv(c_seg)[h_feat] == pole:
                            trigger_pool.add(c_seg)
            for out_v in harm_map.values():
                if (
                    is_known_bipa_segment(out_v)
                    and _fast_fv(out_v)["syllabic"] == "+"
                    and _fast_fv(out_v)[h_feat] == pole
                ):
                    trigger_pool.add(out_v)
            if trigger_pool:
                triggers = sorted(trigger_pool)
                trig_atom = "{" + ", ".join(triggers) + "}"
                trig_refs: tuple[str, ...] = ()
            else:
                if h_feat == "back" and pole == "-":
                    trig_atom, trig_refs = "$FRONT_VOWEL", ("FRONT_VOWEL",)
                elif h_feat == "back" and pole == "+":
                    trig_atom, trig_refs = "$BACK_VOWEL", ("BACK_VOWEL",)
                elif h_feat == "round" and pole == "+":
                    trig_atom, trig_refs = "$ROUND_VOWEL", ("ROUND_VOWEL",)
                else:
                    trig_atom, trig_refs = "$VOWEL", ("VOWEL",)
            env_u = f" / {trig_atom} _" if rule.harmony_direction == "progressive" else f" / _ {trig_atom}"
            if harm_map:
                lhs_keys = sorted(harm_map.keys())
                rhs_vals = [harm_map[k] for k in lhs_keys]
                lhs_h = "{" + ", ".join(lhs_keys) + "}"
                rhs_h = "{" + ", ".join(rhs_vals) + "}"
                return f"VOWEL_HARMONY: {lhs_h} > {rhs_h}{env_u}", trig_refs
            return f"VOWEL_HARMONY: $VOWEL > $VOWEL{env_u}", tuple(dict.fromkeys(("VOWEL", *trig_refs)))

        # Legacy bidirectional VOWEL_HARMONY fallback.
        env_h = " / $VOWEL _" if rule.harmony_direction == "progressive" else " / _ $VOWEL"
        if harm_map:
            lhs_keys = sorted(harm_map.keys())
            rhs_vals = [harm_map[k] for k in lhs_keys]
            if len(lhs_keys) == 1:
                lhs_h = lhs_keys[0]
                rhs_h = rhs_vals[0]
            elif len(set(rhs_vals)) == 1:
                lhs_h = "{" + ", ".join(lhs_keys) + "}"
                rhs_h = rhs_vals[0]
            else:
                lhs_h = "{" + ", ".join(lhs_keys) + "}"
                rhs_h = "{" + ", ".join(rhs_vals) + "}"
            return f"{lhs_h} > {rhs_h}{env_h}", ("VOWEL",)
        return f"$VOWEL > $VOWEL{env_h}", ("VOWEL",)

    # Default: SUBSTITUTE
    if rule.explicit_mapping:
        canon_map = {
            canonicalize_bipa_token(k): canonicalize_bipa_token(v)
            for k, v in rule.explicit_mapping.items()
        }
        if rule.target_symbols:
            t_set = {canonicalize_bipa_token(s) for s in rule.target_symbols}
            filtered_keys = sorted(k for k in canon_map if k in t_set)
            lhs_keys = filtered_keys if filtered_keys else sorted(canon_map.keys())
        else:
            lhs_keys = sorted(canon_map.keys())
        rhs_vals = [canon_map[k] for k in lhs_keys]
        if len(lhs_keys) == 1:
            lhs = lhs_keys[0]
            rhs = rhs_vals[0]
            lhs_refs: tuple[str, ...] = ()
        elif len(set(rhs_vals)) == 1:
            # Many-to-one collapse: allow class LHS if exact match, single symbol on RHS.
            eff_target_syms = rule.target_symbols
            if not eff_target_syms and inventory_segments is not None and rule.target_predicate:
                live_pred_members = set(
                    members_of_feature_bundle(rule.target_predicate, inventory=inventory_segments)
                )
                if live_pred_members and not live_pred_members.issubset(set(lhs_keys)):
                    eff_target_syms = tuple(lhs_keys)
            lhs, lhs_refs = _predicate_to_dsl_atom(
                rule.target_predicate, eff_target_syms, inventory_segments=inventory_segments
            )
            if not lhs:
                lhs = "{" + ", ".join(lhs_keys) + "}"
                lhs_refs = ()
            rhs = rhs_vals[0]
        else:
            # Positional braced set_map: exact 1-to-1 alignment preserving duplicate RHS targets
            # (e.g. {b, p, pʰ, ʈ} > {d, t, tʰ, t}, {eː, oː} > {ɛː, ɔː}; X1 FRE parity).
            lhs = "{" + ", ".join(lhs_keys) + "}"
            rhs = "{" + ", ".join(rhs_vals) + "}"
            std_pred_cid = (
                _BUNDLE_TO_CLASS_ID.get(tuple(sorted(rule.target_predicate.items())))
                if (not rule.target_symbols and rule.target_predicate)
                else None
            )
            lhs_refs = (std_pred_cid,) if std_pred_cid is not None else ()
        refs.extend(lhs_refs)
    else:
        lhs, lhs_refs = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        if not lhs:
            lhs = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(lhs_refs)
        rhs_pred = dict(rule.target_predicate)
        rhs_pred.update(rule.feature_delta)
        rhs, rhs_refs = _predicate_to_dsl_atom(rhs_pred, inventory_segments=inventory_segments)
        if not rhs:
            rhs = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(rhs_refs)
    refs.extend(env_refs)
    dsl = f"{lhs} > {rhs}{env_str}"
    assert "!" not in dsl
    return dsl, tuple(dict.fromkeys(refs))


def regenerate_rule_dsl_and_description(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
    *,
    syllable_grammar: SyllabificationGrammar | None = None,
    tone_map: Mapping[str, str] | None = None,
    affix_tone_policy: AffixTonePolicy | str | None = None,
    pre_tone_map: Mapping[str, str] | None = None,
    pre_checked_tone_categories: Sequence[str] | None = None,
    pre_tone_regime: ToneRegime | None = None,
    post_tone_regime: ToneRegime | None = None,
    post_tone_domain: ToneDomain | None = None,
    max_targets_per_tbu: int = 3,
) -> tuple[ExecutableSoundRule, str, tuple[str, ...]]:
    """Re-compile ``dsl_projection`` and synchronize ``rule.rule_family`` & ``rule.description``.

    Used by ``adapt_rule_for_recipient_branch`` and available to callers after filtering
    ``explicit_mapping`` to a recipient inventory so descriptions never cite absent donor segments
    and ``rule_family`` accurately reflects the actual transition mapping.
    Returns ``(updated_rule, dsl_projection, referenced_class_ids)``.
    """
    synced_fam = classify_rule_family_from_mapping(rule)
    dsl, refs = compile_rule_dsl_projection(
        rule,
        inventory_segments=inventory_segments,
        syllable_grammar=syllable_grammar,
        tone_map=tone_map,
        affix_tone_policy=affix_tone_policy,
        pre_tone_map=pre_tone_map,
        pre_checked_tone_categories=pre_checked_tone_categories,
        pre_tone_regime=pre_tone_regime,
        post_tone_regime=post_tone_regime,
        post_tone_domain=post_tone_domain,
        max_targets_per_tbu=max_targets_per_tbu,
    )
    if rule.operation is RuleOperation.VOWEL_HARMONY:
        h_feat = rule.harmony_feature or "back"
        pole = vowel_harmony_trigger_pole(rule)
        feat_lbl = f"{pole}{h_feat}" if pole in ("+", "-") else h_feat
        new_desc = f"{rule.harmony_direction.capitalize()} [{feat_lbl}] vowel harmony ({dsl})"
    elif rule.operation is RuleOperation.SUBSTITUTE:
        new_desc = f"{synced_fam.value}: {dsl}"
    else:
        new_desc = f"{synced_fam.value} {rule.operation.value}: {dsl}"
    updated = replace(rule, rule_family=synced_fam, description=new_desc)
    return updated, dsl, refs


def to_chronological_rule_truth(
    rule: ExecutableSoundRule,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    affected_form_count: int = 0,
    caused_merger: bool = False,
    caused_split: bool = False,
    caused_tonogenesis: bool | None = None,
    inventory_segments: Iterable[str] | None = None,
    syllable_grammar: SyllabificationGrammar | None = None,
    tone_map: Mapping[str, str] | None = None,
    affix_tone_policy: AffixTonePolicy | str | None = None,
    pre_tone_map: Mapping[str, str] | None = None,
    pre_checked_tone_categories: Sequence[str] | None = None,
    pre_tone_regime: ToneRegime | None = None,
    post_tone_regime: ToneRegime | None = None,
    post_tone_domain: ToneDomain | None = None,
    max_targets_per_tbu: int = 3,
    areal_source_branch_id: str | None = None,
    areal_source_rule_id: str | None = None,
    linkage_group_id: str | None = None,
    linkage_origin_branch_id: str | None = None,
) -> ChronologicalRuleTruth:
    """Convert an ``ExecutableSoundRule`` into a validated ``ChronologicalRuleTruth`` sidecar record."""
    eff_explicit = dict(rule.explicit_mapping)
    if (
        rule.operation is RuleOperation.REGISTROGENESIS_ONSET
        and inventory_segments is not None
    ):
        extra_reg = build_registrogenesis_onset_mapping(
            inventory_segments,
            aspirate_devoiced=rule.aspirate_devoiced,
        )
        for k_reg, v_reg in extra_reg.items():
            eff_explicit.setdefault(k_reg, v_reg)
    eff_target_symbols = (
        tuple(eff_explicit.keys())
        if (
            rule.operation is RuleOperation.REGISTROGENESIS_ONSET
            and not rule.target_symbols
            and eff_explicit
        )
        else rule.target_symbols
    )
    rule_for_dsl = (
        replace(rule, explicit_mapping=eff_explicit)
        if eff_explicit != rule.explicit_mapping
        else rule
    )
    dsl, ref_classes = compile_rule_dsl_projection(
        rule_for_dsl,
        inventory_segments=inventory_segments,
        syllable_grammar=syllable_grammar,
        tone_map=tone_map,
        affix_tone_policy=affix_tone_policy,
        pre_tone_map=pre_tone_map,
        pre_checked_tone_categories=pre_checked_tone_categories,
        pre_tone_regime=pre_tone_regime,
        post_tone_regime=post_tone_regime,
        post_tone_domain=post_tone_domain,
        max_targets_per_tbu=max_targets_per_tbu,
    )
    is_tono = (
        caused_tonogenesis
        if caused_tonogenesis is not None
        else rule.operation in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET)
    )
    return ChronologicalRuleTruth(
        rule_id=rule.rule_id,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=time_from_root_ky,
        rule_family=rule.rule_family,
        operation=rule.operation.value,
        target_predicate=dict(rule.target_predicate),
        feature_delta=dict(rule.feature_delta),
        left_context_predicate=dict(rule.left_context_predicate),
        right_context_predicate=dict(rule.right_context_predicate),
        left_context_predicates=tuple(dict(p) for p in rule.left_context_predicates),
        right_context_predicates=tuple(dict(p) for p in rule.right_context_predicates),
        syllable_position=rule.syllable_position,
        target_symbols=eff_target_symbols,
        explicit_mapping=eff_explicit,
        second_target_predicate=dict(rule.second_target_predicate),
        second_target_symbols=rule.second_target_symbols,
        insert_symbol=rule.insert_symbol,
        insert_side=rule.insert_side,
        split_outputs=rule.split_outputs,
        harmony_feature=rule.harmony_feature,
        harmony_direction=rule.harmony_direction,
        aspirate_devoiced=rule.aspirate_devoiced,
        allow_nearest_fallback=rule.allow_nearest_fallback,
        respect_compound_boundary=rule.respect_compound_boundary,
        enforce_hard_pronounceability=rule.enforce_hard_pronounceability,
        min_domain_slots_after=rule.min_domain_slots_after,
        min_domain_syllables_before=rule.min_domain_syllables_before,
        max_domain_slots_before=rule.max_domain_slots_before,
        description=rule.description,
        dsl_projection=dsl,
        referenced_class_ids=ref_classes,
        affected_form_count=affected_form_count,
        caused_merger=caused_merger,
        caused_split=caused_split,
        caused_tonogenesis=is_tono,
        areal_source_branch_id=areal_source_branch_id,
        areal_source_rule_id=areal_source_rule_id,
        linkage_group_id=linkage_group_id,
        linkage_origin_branch_id=linkage_origin_branch_id,
    )


def to_executable_sound_rule(truth: ChronologicalRuleTruth) -> ExecutableSoundRule:
    """Losslessly reconstruct an ``ExecutableSoundRule`` from ``ChronologicalRuleTruth`` (v1.1)."""
    return ExecutableSoundRule(
        rule_id=truth.rule_id,
        rule_family=truth.rule_family,
        operation=RuleOperation(truth.operation),
        target_predicate=dict(truth.target_predicate),
        feature_delta=dict(truth.feature_delta),
        left_context_predicate=dict(truth.left_context_predicate),
        right_context_predicate=dict(truth.right_context_predicate),
        left_context_predicates=tuple(dict(p) for p in truth.left_context_predicates),
        right_context_predicates=tuple(dict(p) for p in truth.right_context_predicates),
        syllable_position=truth.syllable_position,
        target_symbols=tuple(truth.target_symbols),
        explicit_mapping=dict(truth.explicit_mapping),
        second_target_predicate=dict(truth.second_target_predicate),
        second_target_symbols=tuple(truth.second_target_symbols),
        insert_symbol=truth.insert_symbol,
        insert_side=truth.insert_side,
        split_outputs=truth.split_outputs,
        harmony_feature=truth.harmony_feature,
        harmony_direction=truth.harmony_direction,
        aspirate_devoiced=truth.aspirate_devoiced,
        allow_nearest_fallback=truth.allow_nearest_fallback,
        respect_compound_boundary=truth.respect_compound_boundary,
        enforce_hard_pronounceability=truth.enforce_hard_pronounceability,
        min_domain_slots_after=truth.min_domain_slots_after,
        min_domain_syllables_before=truth.min_domain_syllables_before,
        max_domain_slots_before=truth.max_domain_slots_before,
        description=truth.description,
    )


def compile_phoneme_classes_file(
    family_id: str,
    rules: Sequence[ExecutableSoundRule | ChronologicalRuleTruth],
    inventories: Sequence[PhonemeInventory | Iterable[str]],
) -> PhonemeClassFile:
    """Compile one unscoped family-wide ``PhonemeClassFile`` (``phoneme-classes-v1``) solving ``B8``.

    - Takes the family-wide union of all canonical BIPA segments (core + marginal) across ``inventories``.
    - Emits **exactly one unscoped (``scope_node_ids=()``) ``PhonemeClassDefinition``
      per ``class_id``** with strictly valid class IDs (zero ``__``, zero leading ``$``)
      and non-empty canonical BIPA ``members``.
    """
    family_segments: set[str] = set()
    for inv in inventories:
        segs: Iterable[str] = inv.all_active_segments if isinstance(inv, PhonemeInventory) else inv
        for raw in segs:
            if is_boundary_token(raw) or is_chao_tone_token(raw):
                continue
            canon = canonicalize_bipa_token(raw)
            if is_known_bipa_segment(canon):
                family_segments.add(canon)

    referenced_ids: set[str] = set()
    custom_bundles: dict[str, dict[str, FeatureValue]] = {}

    def _register_custom_predicate(pred: Mapping[str, FeatureValue]) -> None:
        if not pred:
            return
        synth_cid = _synthetic_class_id_for_predicate(pred)
        if synth_cid not in STANDARD_NATURAL_CLASSES and synth_cid not in custom_bundles:
            custom_bundles[synth_cid] = dict(pred)
        for seg_scope in (family_segments, None):
            _, atom_refs = _predicate_to_dsl_atom(pred, inventory_segments=seg_scope)
            for raw_cid in atom_refs:
                san_cid = _sanitize_class_id(raw_cid)
                if san_cid not in STANDARD_NATURAL_CLASSES and san_cid not in custom_bundles:
                    custom_bundles[san_cid] = dict(pred)

    for item in rules:
        if isinstance(item, ChronologicalRuleTruth):
            referenced_ids.update(item.referenced_class_ids)
            for match in _CLASS_ID_REF_RE.finditer(item.dsl_projection):
                referenced_ids.add(match.group(1))
            rhs_pred: dict[str, FeatureValue] = dict(item.target_predicate)
            rhs_pred.update(item.feature_delta)
            for pred in (
                item.target_predicate,
                item.left_context_predicate,
                item.right_context_predicate,
                rhs_pred,
                *(
                    {k: v for k, v in p.items() if k not in ("_stressed", "_boundary")}
                    for p in (*item.left_context_predicates, *item.right_context_predicates)
                ),
            ):
                _register_custom_predicate(pred)
        else:
            dsl, refs = compile_rule_dsl_projection(item, inventory_segments=family_segments)
            referenced_ids.update(refs)
            for match in _CLASS_ID_REF_RE.finditer(dsl):
                referenced_ids.add(match.group(1))
            for sym in item.target_symbols + item.second_target_symbols:
                if is_known_bipa_segment(sym):
                    family_segments.add(sym)
            for k, v in item.explicit_mapping.items():
                if is_known_bipa_segment(k):
                    family_segments.add(k)
                if is_known_bipa_segment(v):
                    family_segments.add(v)
            if item.insert_symbol and is_known_bipa_segment(item.insert_symbol):
                family_segments.add(item.insert_symbol)
            if item.split_outputs:
                for sp in item.split_outputs:
                    if is_known_bipa_segment(sp):
                        family_segments.add(sp)
            # Capture predicate bundles for every custom/synthetic class ID (including second target & derived RHS).
            rhs_pred_exec: dict[str, FeatureValue] = dict(item.target_predicate)
            rhs_pred_exec.update(item.feature_delta)
            for pred in (
                item.target_predicate,
                item.second_target_predicate,
                item.left_context_predicate,
                item.right_context_predicate,
                rhs_pred_exec,
                *(
                    {k: v for k, v in p.items() if k not in ("_stressed", "_boundary")}
                    for p in (*item.left_context_predicates, *item.right_context_predicates)
                ),
            ):
                _register_custom_predicate(pred)

    # Always include core baseline natural classes that have members in the family union.
    core_classes = ("VOWEL", "CONSONANT", "STOP", "FRICATIVE", "NASAL", "SONORANT", "OBSTRUENT")
    for core_cid in core_classes:
        if members_of_feature_bundle(STANDARD_NATURAL_CLASSES[core_cid], inventory=family_segments):
            referenced_ids.add(core_cid)

    definitions: list[PhonemeClassDefinition] = []
    # Deduplicate AFTER _sanitize_class_id so colliding raw IDs never produce duplicate class_id entries.
    sanitized_ids = sorted({_sanitize_class_id(raw_cid) for raw_cid in referenced_ids})
    for cid in sanitized_ids:
        bundle = STANDARD_NATURAL_CLASSES.get(cid) or custom_bundles.get(cid)
        if bundle is not None:
            members = members_of_feature_bundle(bundle, inventory=family_segments)
            if not members:
                # Fallback to global BIPA closure so every referenced $CLASS_ID is guaranteed non-empty.
                members = members_of_feature_bundle(bundle, inventory=None)
            feat_labels = tuple(f"{val}{feat}" for feat, val in sorted(bundle.items()))
        else:
            members = tuple(sorted(family_segments)) or ("a",)
            feat_labels = ()

        definitions.append(
            PhonemeClassDefinition(
                class_id=cid,
                features=feat_labels,
                members=members,
                scope_node_ids=(),
                description=f"Family-wide union natural class ${cid}",
            )
        )

    phoneme_entries: list[PhonemeEntrySpec] = []
    for seg in sorted(family_segments):
        fv = get_feature_vector(seg)
        seg_feat_labels = tuple(
            f"{val}{feat}"
            for feat, val in sorted(fv.as_dict().items())
            if val != "0"
        )
        phoneme_entries.append(
            PhonemeEntrySpec(
                token=seg,
                classes=(),
                features=seg_feat_labels,
                scope_node_ids=(),
            )
        )

    return PhonemeClassFile(
        family_id=family_id,
        classes=tuple(definitions),
        phonemes=tuple(phoneme_entries),
    )


def compile_leaf_only_phoneme_classes_file(
    family_id: str,
    leaf_forms_or_tokens: Sequence[WordForm] | Iterable[str],
    *,
    leaf_paradigms: Sequence[object] = (),
    include_paradigms: bool = False,
    class_ids: Sequence[str] | None = None,
) -> PhonemeClassFile:
    """Compile a strictly zero-leakage ``PhonemeClassFile`` from solver-visible leaf tokens ONLY.

    Guarantees:
    - Zero internal or vanished proto-phonemes (e.g. ``*q`` merged/deleted before leaves).
    - Zero unattested inventory phonemes or latent-pool phonemes.
    - Zero hidden branch-rule custom predicates.
    - Zero internal ``scope_node_ids`` (every class and phoneme entry is unscoped ``()``).
    - Every emitted token appears verbatim in the solver-visible leaf surface tokens.
    """
    observed_tokens: set[str] = set()
    for item in leaf_forms_or_tokens:
        if isinstance(item, WordForm):
            observed_tokens.update(item.serialize_tokens())
        elif isinstance(item, str):
            observed_tokens.add(item)
        else:
            raise TypeError(
                f"compile_leaf_only_phoneme_classes_file expects WordForm or str, got {type(item).__name__}"
            )

    if include_paradigms:
        for paradigm in leaf_paradigms:
            cells = getattr(paradigm, "cells", ())
            for cell in cells:
                cell_form = getattr(cell, "form", None)
                if isinstance(cell_form, WordForm):
                    observed_tokens.update(cell_form.serialize_tokens())

    attested_leaf_segments: set[str] = set()
    for raw in observed_tokens:
        if is_boundary_token(raw) or is_chao_tone_token(raw):
            continue
        stripped = raw.lstrip("ˈˌ")
        if not stripped or is_boundary_token(stripped) or is_chao_tone_token(stripped):
            continue
        canon = canonicalize_bipa_token(stripped)
        if canon == stripped and is_known_bipa_segment(canon):
            attested_leaf_segments.add(canon)

    selected_class_ids = sorted(
        {
            _sanitize_class_id(cid)
            for cid in (class_ids if class_ids is not None else STANDARD_NATURAL_CLASSES.keys())
            if _sanitize_class_id(cid) in STANDARD_NATURAL_CLASSES
        }
    )

    definitions: list[PhonemeClassDefinition] = []
    for cid in selected_class_ids:
        bundle = STANDARD_NATURAL_CLASSES[cid]
        members = members_of_feature_bundle(bundle, inventory=attested_leaf_segments)
        if not members:
            # Never fall back to global BIPA closure in leaf-only mode!
            continue
        feat_labels = tuple(f"{val}{feat}" for feat, val in sorted(bundle.items()))
        definitions.append(
            PhonemeClassDefinition(
                class_id=cid,
                features=feat_labels,
                members=members,
                scope_node_ids=(),
                description=f"Leaf-attested natural class ${cid}",
            )
        )

    phoneme_entries: list[PhonemeEntrySpec] = []
    for seg in sorted(attested_leaf_segments):
        fv = get_feature_vector(seg)
        seg_feat_labels = tuple(
            f"{val}{feat}"
            for feat, val in sorted(fv.as_dict().items())
            if val != "0"
        )
        phoneme_entries.append(
            PhonemeEntrySpec(
                token=seg,
                classes=(),
                features=seg_feat_labels,
                scope_node_ids=(),
            )
        )

    return PhonemeClassFile(
        family_id=family_id,
        classes=tuple(definitions),
        phonemes=tuple(phoneme_entries),
    )


__all__ = [
    "ExecutableSoundRule",
    "RuleOperation",
    "SINOSPHERE_ALLOWED_CODAS",
    "SyllablePosition",
    "adapt_rule_for_recipient_branch",
    "apply_rule_to_form",
    "apply_vowel_harmony_to_symbols",
    "build_identical_vowel_coalesce_rule",
    "classify_rule_family_from_mapping",
    "compile_leaf_only_phoneme_classes_file",
    "compile_phoneme_classes_file",
    "compile_rule_dsl_projection",
    "drift_clade_rule_propensities",
    "is_articulatory_step_plausible",
    "major_manner_class",
    "regenerate_rule_dsl_and_description",
    "resolve_vowel_harmony_target",
    "rule_causes_slot_trajectory_cycle",
    "sample_family_rule_propensities",
    "sample_next_sound_rule",
    "score_typology_tail",
    "to_chronological_rule_truth",
    "to_executable_sound_rule",
    "validate_post_rule_inventory_floors",
    "vowel_harmony_trigger_pole",
]
