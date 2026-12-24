"""Multi-level v1 Identifiability Oracle (`identifiability-oracle-v1`).

Implements:
- **Level 0 (`Level0LexicalAssessment`)**: exact Fitch parsimony on binary and
  polytomy trees over observed leaf cognacy (`resolve_cognate_assignment`), plus
  latent-pool parallel semantic-shift homoplasy detection.
- **Level I (`LevelIFormReplayResult`, `LevelISlotReplayResult`)**: open-inventory
  counterfactual replay over ``Sigma_cand(u)`` conditional on the true regular
  cascade ``F_reg``, across all 6 ``(EvaluationRegime, EvaluationView)`` pairs,
  including zero-segmental-reflex slots ``Z_seg(w_u)`` (coda-loss tonogenesis,
  lost-trigger secondary splits), unmerged-shift vs. pan-clade merger separation
  in ``BOUNDARY_STRIPPED_RELABEL``, binary-root peripheral affix cladistic ties,
  and ledger-projected conditioning separability.
- **Level II (`LevelIIReferenceResult`)**: zero-`lingpy` progressive phylogenetic
  MSA weighted by ``token_distance``, unit-cost two-pass Sankoff parsimony,
  Leave-One-Word-Out (LOO) empirical CTMC Felsenstein two-pass pruning posterior,
  Hoenigswald split-free score, directional naturalness log-likelihood ratio
  from *Index Diachronica*, B-cubed F1, noise/loan ablation delta NED, and
  pure-Python two-sided exact binomial tie calibration.
- **Paradigm Recoverability Comparison (`ParadigmRecoverabilityComparison`)**:
  stem-slot counterfactual fiber intersection and combined LOO-CTMC log-likelihood
  across multi-cell inflectional paradigms (e.g. Sturtevant's Paradox).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import itertools
import json
import math
from typing import Any, Literal

import numpy as np

from conlang_cognate_generation.export.cldf_writer import (
    _sanitize_cldf_id,
    resolve_cognate_assignment,
    validate_cldf_segment_token,
)
from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    ALL_CHAO_TONES,
    BIPA_INVENTORY,
    STANDARD_NATURAL_CLASSES,
    FeatureVector,
    apply_feature_delta,
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    nearest_bipa_segment,
    token_distance,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import LARYNGEAL_SYMBOLS
from conlang_cognate_generation.phonology.prosody import (
    DEFAULT_STAGE2_CHAO,
    apply_coda_tonogenesis_to_form,
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis_to_form,
    apply_tonoexodus_to_form,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    resolve_vowel_harmony_target,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    StressSystem,
    sonority_rank,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    EvaluationRegime,
    EvaluationView,
    SandhiRegime,
    TargetValidity,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    ChronologicalRuleTruth,
    ConceptNodeOracleRecord,
    EventsTruthFile,
    IdentifiabilityFailureMode,
    IdentifiabilityOracleFile,
    Level0LexicalAssessment,
    LevelIFormReplayResult,
    LevelIIReferenceResult,
    LevelISlotReplayResult,
    ParadigmRecoverabilityComparison,
    ParadigmTableTruth,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    SimulationEventTruth,
    ViewSliceSummary,
    ViewValidityRecord,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    InflectionalParadigm,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)
from conlang_cognate_generation.tree.phylo import PhyloEdge, SimulatedPhylogeny

_ALL_REGIMES: tuple[EvaluationRegime, ...] = (
    EvaluationRegime.BLIND_SUBTREE_ONLY,
    EvaluationRegime.BLIND_WITH_OUTGROUPS,
    EvaluationRegime.ORACLE_COGNACY,
)
_ALL_VIEWS: tuple[EvaluationView, ...] = (
    EvaluationView.RAW_TOKENS,
    EvaluationView.SEGMENTAL_ONLY,
    EvaluationView.BOUNDARY_STRIPPED_RELABEL,
)
_ALL_SUBSETS: tuple[Literal["all_concepts", "fully_cognate_at_node"], ...] = (
    "all_concepts",
    "fully_cognate_at_node",
)

_GAP_TOKEN: str = "\x00GAP"
_MISSING_LEAF_TOKEN: str = "\x00MISS"
_MSA_GAP_COST: float = 0.65
_MAX_JOINT_Z_CANDIDATES: int = 8


# ---------------------------------------------------------------------------
# Public Directional Naturalness Helper
# ---------------------------------------------------------------------------


def score_directional_naturalness(
    src_symbol: str,
    dst_symbol: str,
    priors: BundledPriors,
) -> float:
    """Return Laplace-smoothed log-likelihood ratio for shift ``*src_symbol > dst_symbol``.

    Uses *Index Diachronica* ``raw_count`` transition counts in
    ``priors.diachronica.segment_transitions`` so natural directional shifts
    (e.g. ``*p > f``) score strictly positive while unnatural reverse shifts
    (e.g. ``*f > p``) score strictly negative.
    """
    if src_symbol == dst_symbol:
        return 0.0
    if is_boundary_token(src_symbol) or is_boundary_token(dst_symbol):
        return 0.0
    if is_chao_tone_token(src_symbol) or is_chao_tone_token(dst_symbol):
        return 0.0
    src = src_symbol if src_symbol in BIPA_INVENTORY else canonicalize_bipa_token(src_symbol)
    dst = dst_symbol if dst_symbol in BIPA_INVENTORY else canonicalize_bipa_token(dst_symbol)
    if src == dst:
        return 0.0
    transitions = priors.diachronica.segment_transitions
    fwd_entry = transitions.get(src, {}).get(dst)
    rev_entry = transitions.get(dst, {}).get(src)
    fwd_count = float(fwd_entry.raw_count) if fwd_entry is not None else 0.0
    rev_count = float(rev_entry.raw_count) if rev_entry is not None else 0.0
    alpha = 0.5
    return float(math.log((fwd_count + alpha) / (rev_count + alpha)))


# ---------------------------------------------------------------------------
# View Projections, Fast Feature Helpers, and Template Reconstruction
# ---------------------------------------------------------------------------


_CHAO_TONE_SET: frozenset[str] = frozenset(ALL_CHAO_TONES)
_CHAO_TARGETS_CACHE: dict[tuple[str, int], tuple[str, ...]] = {}
_SUBST_RESOLVE_CACHE: dict[tuple[str, tuple[tuple[str, str], ...], bool], str | None] = {}
_HARMONY_TARGET_CACHE: dict[tuple[str, str, str, bool], str | None] = {}
_ALL_VOWELS_ORACLE: tuple[str, ...] = tuple(
    sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "+"
)


_OBJ_NEW = object.__new__
_OBJ_SETATTR = object.__setattr__


def _clone_slot_symbol(slot: SegSlot, symbol: str) -> SegSlot:
    """Fast zero-copy Pydantic v2 clone replacing only an already-validated BIPA ``symbol``."""
    m = _OBJ_NEW(SegSlot)
    d = slot.__dict__.copy()
    d["symbol"] = symbol
    _OBJ_SETATTR(m, "__dict__", d)
    _OBJ_SETATTR(m, "__pydantic_fields_set__", slot.__pydantic_fields_set__.copy())
    _OBJ_SETATTR(m, "__pydantic_extra__", None)
    _OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _clone_form(
    form: WordForm,
    *,
    slots: tuple[SegSlot, ...] | None = None,
    tones: tuple[ToneAuto, ...] | None = None,
    syllables: tuple[Any, ...] | None = None,
) -> WordForm:
    """Fast zero-copy Pydantic v2 clone of an already-validated ``WordForm``."""
    m = _OBJ_NEW(WordForm)
    d = form.__dict__.copy()
    fset = form.__pydantic_fields_set__.copy()
    if slots is not None:
        d["slots"] = slots
        fset.add("slots")
    if tones is not None:
        d["tones"] = tones
        fset.add("tones")
    if syllables is not None:
        d["syllables"] = syllables
        fset.add("syllables")
    _OBJ_SETATTR(m, "__dict__", d)
    _OBJ_SETATTR(m, "__pydantic_fields_set__", fset)
    _OBJ_SETATTR(m, "__pydantic_extra__", None)
    _OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _fast_fv(symbol: str) -> FeatureVector:
    fv = BIPA_INVENTORY.get(symbol)
    return fv if fv is not None else get_feature_vector(symbol)


def _fast_canon(symbol: str) -> str:
    if is_boundary_token(symbol) or (symbol in _CHAO_TONE_SET):
        return symbol
    return symbol if symbol in BIPA_INVENTORY else canonicalize_bipa_token(symbol)


def _project_tokens(tokens: Sequence[str], view: EvaluationView) -> tuple[str, ...]:
    """Project a CLDF token sequence onto an evaluator-matched ``EvaluationView``."""
    if view is EvaluationView.RAW_TOKENS:
        return tokens if isinstance(tokens, tuple) else tuple(tokens)
    if view is EvaluationView.SEGMENTAL_ONLY:
        return tuple(tok for tok in tokens if tok not in _CHAO_TONE_SET)
    # EvaluationView.BOUNDARY_STRIPPED_RELABEL
    return tuple(tok for tok in tokens if not is_boundary_token(tok))


def _root_morph(form: WordForm) -> Morph:
    for morph in form.morphs:
        if morph.role is MorphRole.ROOT:
            return morph
    return form.morphs[0]


def _pick_node_tone_map(
    node_id: str,
    node_inventories: Mapping[str, PhonemeInventory],
    proto_lexicons: ProtoLexiconTruthFile,
) -> dict[str, str]:
    inv = node_inventories.get(node_id)
    if inv is not None and inv.tone_realization_map:
        return dict(inv.tone_realization_map)
    raw = proto_lexicons.node_tone_realizations.get(node_id)
    if raw:
        return dict(raw)
    return {}


def _reconstruct_template_word_form(
    proto_form: ProtoFormTruth,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
) -> WordForm:
    """Reconstruct a syllabified ``WordForm`` from ``ProtoFormTruth`` preserving slices and tones."""
    chao_to_cat: dict[str, str] = {}
    for cat, chao in sorted(tone_map.items()):
        chao_to_cat.setdefault(chao, cat)

    # Map 1-based token positions to owning MorphemeSliceTruth.
    slice_by_1b_idx: dict[int, tuple[str, str, MorphRole]] = {}
    morphs_list: list[Morph] = []
    seen_morphs: set[str] = set()
    for sl in proto_form.morpheme_slices:
        if sl.morph_id not in seen_morphs:
            seen_morphs.add(sl.morph_id)
            morphs_list.append(
                Morph(
                    morph_id=sl.morph_id,
                    etymon_id=sl.etymon_id,
                    role=sl.role,
                    is_borrowed=False,
                )
            )
        for idx_1b in range(sl.start_index, sl.end_index + 1):
            slice_by_1b_idx[idx_1b] = (sl.morph_id, sl.etymon_id, sl.role)

    slots: list[SegSlot] = []
    pending_boundaries: list[tuple[int, str]] = []
    # (dock_idx, chao, owner_morph_id)
    pending_tones: list[tuple[int | None, str, str | None]] = []
    last_vowel_slot_idx: int | None = None
    last_any_slot_idx: int | None = None
    last_vowel_by_morph: dict[str, int] = {}
    last_slot_by_morph: dict[str, int] = {}
    # Track tone tokens that precede the first vowel of their owner morph (rare edge case).
    leading_tones_by_morph: dict[str | None, list[int]] = defaultdict(list)

    for idx_1b, raw_tok in enumerate(proto_form.tokens, start=1):
        if is_boundary_token(raw_tok):
            if slots:
                pending_boundaries.append((len(slots) - 1, raw_tok))
            continue
        if is_chao_tone_token(raw_tok):
            owner_info = slice_by_1b_idx.get(idx_1b)
            owner_mid = owner_info[0] if owner_info is not None else None
            dock_idx: int | None = None
            if owner_mid is not None:
                dock_idx = last_vowel_by_morph.get(owner_mid)
            if dock_idx is None and owner_mid is None:
                dock_idx = last_vowel_slot_idx
            if dock_idx is None:
                leading_tones_by_morph[owner_mid].append(len(pending_tones))
            pending_tones.append((dock_idx, raw_tok, owner_mid))
            continue

        canon = _fast_canon(raw_tok)
        morph_id, etymon_id, _ = slice_by_1b_idx[idx_1b]
        slot_idx = len(slots)
        slots.append(
            SegSlot(
                slot_id=f"S{slot_idx}",
                symbol=canon,
                morph_id=morph_id,
                origin_etymon_id=etymon_id,
                is_borrowed=False,
            )
        )
        last_any_slot_idx = slot_idx
        last_slot_by_morph[morph_id] = slot_idx
        if _fast_fv(canon)["syllabic"] == "+":
            last_vowel_slot_idx = slot_idx
            last_vowel_by_morph[morph_id] = slot_idx
            for key_m in (morph_id, None):
                if leading_tones_by_morph.get(key_m):
                    for pt_i in leading_tones_by_morph[key_m]:
                        _, t_chao, t_mid = pending_tones[pt_i]
                        pending_tones[pt_i] = (slot_idx, t_chao, t_mid)
                    leading_tones_by_morph[key_m].clear()

    if not slots:
        raise ValueError(f"ProtoFormTruth {proto_form.form_id!r} has no segmental tokens")

    # Resolve any remaining undocked tones (e.g. morph with no vowel) cleanly within owner morph.
    for pt_i, (dock_idx, t_chao, t_mid) in enumerate(pending_tones):
        if dock_idx is None:
            fallback = (
                last_vowel_by_morph.get(t_mid) if t_mid is not None else None
            )
            if fallback is None and t_mid is not None:
                fallback = last_slot_by_morph.get(t_mid)
            if fallback is None:
                fallback = last_vowel_slot_idx if last_vowel_slot_idx is not None else 0
            pending_tones[pt_i] = (fallback, t_chao, t_mid)

    boundaries: list[BoundarySlot] = []
    seen_after: set[int] = set()
    for b_idx, (after_idx, b_sym) in enumerate(pending_boundaries):
        if 0 <= after_idx < len(slots) - 1 and after_idx not in seen_after:
            seen_after.add(after_idx)
            boundaries.append(
                BoundarySlot(
                    boundary_id=f"B{b_idx}",
                    symbol="+" if b_sym == "+" else "-",
                    after_slot_index=after_idx,
                    left_morph_id=slots[after_idx].morph_id,
                    right_morph_id=slots[after_idx + 1].morph_id,
                )
            )

    tones: list[ToneAuto] = []
    docked_seen: set[str] = set()
    for t_idx, (dock_idx, chao, _) in enumerate(pending_tones):
        if dock_idx is None:
            dock_idx = 0
        dock_sid = slots[dock_idx].slot_id
        if dock_sid in docked_seen:
            continue
        docked_seen.add(dock_sid)
        cat = chao_to_cat.get(chao)
        tones.append(
            ToneAuto(
                tone_id=f"T{t_idx}",
                targets=chao_to_targets(chao, max_targets=prosody_cfg.max_targets_per_tbu),
                docked_nucleus_slot_id=dock_sid,
                surface_chao=chao,
                tone_category=cat,
            )
        )

    wf = WordForm(
        form_id=proto_form.form_id,
        variety_id=proto_form.node_id,
        concept_id=proto_form.concept_id,
        cell_id=proto_form.cell_id,
        slots=tuple(slots),
        boundaries=tuple(boundaries),
        morphs=tuple(morphs_list),
        tones=tuple(tones),
        syllables=(),
        etymon_id=proto_form.etymon_id,
        is_loan=False,
        has_noise=False,
        lexical_stress_syllable_index=proto_form.stressed_syllable_index,
    )
    syl_wf = syllabify_word(wf, grammar=grammar, stress_system=prosody_cfg.stress_system)
    if (
        prosody_cfg.stress_system == "lexical"
        and proto_form.stressed_syllable_index is not None
        and 0 <= proto_form.stressed_syllable_index < len(syl_wf.syllables)
        and syl_wf.syllables[proto_form.stressed_syllable_index].nucleus_slot_ids
    ):
        dock_sid = syl_wf.syllables[proto_form.stressed_syllable_index].nucleus_slot_ids[0]
        syl_wf = syllabify_word(
            syl_wf.model_copy(
                update={
                    "lexical_stress_slot_id": dock_sid,
                    "lexical_stress_syllable_index": proto_form.stressed_syllable_index,
                }
            ),
            grammar=grammar,
            stress_system=prosody_cfg.stress_system,
        )
    return syl_wf


# ---------------------------------------------------------------------------
# Compiled Branch Cascade Engine with O(1) Pre-Check & Memoization
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    rule: ExecutableSoundRule
    target_set: frozenset[str] | None
    second_target_set: frozenset[str] | None
    uses_syllable_pos: bool
    preserves_syllabicity: bool
    event_details: Mapping[str, str | int | float | bool | None] | None = None


@dataclass(frozen=True, slots=True)
class _ToneDriftStep:
    step_order: int
    details: Mapping[str, str | int | float | bool | None]


@dataclass(frozen=True, slots=True)
class _ToneLossStep:
    step_order: int
    details: Mapping[str, str | int | float | bool | None]


@dataclass(frozen=True, slots=True)
class _ProsodyShiftStep:
    step_order: int
    details: Mapping[str, str | int | float | bool | None]


def _extract_grammar_int(
    details: Mapping[str, Any] | None,
    key: str,
) -> int | None:
    if details is None:
        return None
    val = details.get(key)
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def _apply_grammar_limits_from_mapping(
    grammar: SyllabificationGrammar,
    mapping: Mapping[str, Any] | None,
) -> SyllabificationGrammar:
    if not mapping:
        return grammar
    new_onset = _extract_grammar_int(mapping, "max_onset")
    new_coda = _extract_grammar_int(mapping, "max_coda")
    raw_ig = mapping.get("allow_initial_geminates")
    new_ig = raw_ig if isinstance(raw_ig, bool) else None
    raw_mg = mapping.get("allow_medial_glide")
    new_mg = raw_mg if isinstance(raw_mg, bool) else None
    if (
        (new_onset is None or new_onset == grammar.max_onset)
        and (new_coda is None or new_coda == grammar.max_coda)
        and (new_ig is None or new_ig == grammar.allow_initial_geminates)
        and (new_mg is None or new_mg == grammar.allow_medial_glide)
    ):
        return grammar
    return grammar.with_limits(
        max_onset=new_onset,
        max_coda=new_coda,
        allow_initial_geminates=new_ig,
        allow_medial_glide=new_mg,
    )


def _compile_rule(
    rule: ExecutableSoundRule,
    *,
    family_segments: frozenset[str] | None = None,
    event_details: Mapping[str, str | int | float | bool | None] | None = None,
) -> _CompiledRule:
    op = rule.operation
    target_set: frozenset[str] | None = None
    second_set: frozenset[str] | None = None

    if op in (
        RuleOperation.SUBSTITUTE,
        RuleOperation.DELETE,
        RuleOperation.EPENTHESIS,
        RuleOperation.SPLIT,
        RuleOperation.COALESCE,
        RuleOperation.METATHESIS,
        RuleOperation.COMPENSATORY_LENGTHENING,
    ):
        if rule.target_symbols:
            t_set = frozenset(_fast_canon(s) for s in rule.target_symbols)
            if rule.target_predicate:
                t_set = frozenset(
                    sym for sym in t_set if _fast_fv(sym).matches(rule.target_predicate)
                )
            target_set = t_set
        elif rule.target_predicate:
            target_set = frozenset(
                sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym].matches(rule.target_predicate)
            )

    if op in (
        RuleOperation.COALESCE,
        RuleOperation.METATHESIS,
        RuleOperation.COMPENSATORY_LENGTHENING,
    ):
        if rule.second_target_symbols:
            s2_set = frozenset(_fast_canon(s) for s in rule.second_target_symbols)
            if rule.second_target_predicate:
                s2_set = frozenset(
                    sym for sym in s2_set if _fast_fv(sym).matches(rule.second_target_predicate)
                )
            second_set = s2_set
        elif rule.second_target_predicate:
            second_set = frozenset(
                sym
                for sym in ALL_BIPA_SEGMENTS
                if BIPA_INVENTORY[sym].matches(rule.second_target_predicate)
            )

    # Pre-resolve SUBSTITUTE targets over the active family segment union (not all 700 BIPA segments!)
    # so apply_rule_to_form avoids scanning ALL_BIPA_SEGMENTS in nearest_bipa_segment during replay.
    # Never expand or overwrite rule.explicit_mapping when it is already non-empty (strict authority).
    effective_rule = rule
    if op is RuleOperation.SUBSTITUTE and rule.feature_delta and not rule.explicit_mapping:
        if family_segments is not None:
            pool: Iterable[str] = (
                (target_set & family_segments) if target_set is not None else family_segments
            )
        else:
            pool = target_set if target_set is not None else ALL_BIPA_SEGMENTS
        resolved_map = dict(rule.explicit_mapping)
        from conlang_cognate_generation.phonology.rules import _resolve_substitute_symbol

        delta_key = tuple(sorted(rule.feature_delta.items()))
        allow_fb = bool(rule.allow_nearest_fallback)
        for sym in pool:
            if sym not in resolved_map:
                ckey = (sym, delta_key, allow_fb)
                if ckey in _SUBST_RESOLVE_CACHE:
                    out_sym = _SUBST_RESOLVE_CACHE[ckey]
                else:
                    out_sym = _resolve_substitute_symbol(sym, rule)
                    _SUBST_RESOLVE_CACHE[ckey] = out_sym
                if out_sym is not None:
                    resolved_map[sym] = out_sym
        if resolved_map != rule.explicit_mapping:
            effective_rule = ExecutableSoundRule(
                rule_id=rule.rule_id,
                rule_family=rule.rule_family,
                operation=rule.operation,
                target_predicate=dict(rule.target_predicate),
                feature_delta=dict(rule.feature_delta),
                left_context_predicate=dict(rule.left_context_predicate),
                right_context_predicate=dict(rule.right_context_predicate),
                left_context_predicates=rule.left_context_predicates,
                right_context_predicates=rule.right_context_predicates,
                syllable_position=rule.syllable_position,
                target_symbols=rule.target_symbols,
                explicit_mapping=resolved_map,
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
                min_domain_slots_after=rule.min_domain_slots_after,
                min_domain_syllables_before=rule.min_domain_syllables_before,
                max_domain_slots_before=rule.max_domain_slots_before,
                enforce_hard_pronounceability=rule.enforce_hard_pronounceability,
                description=rule.description,
            )

    uses_syl = (
        op is RuleOperation.DELETE
        or effective_rule.syllable_position
        in (
            "onset",
            "nucleus",
            "coda",
            "stressed",
            "unstressed",
        )
        or any(
            "_stressed" in pred
            for pred in (
                *effective_rule.left_context_predicates,
                *effective_rule.right_context_predicates,
            )
        )
    )
    preserves_syl = (
        op is RuleOperation.SUBSTITUTE
        and bool(effective_rule.explicit_mapping)
        and all(
            _fast_fv(src)["syllabic"] == _fast_fv(dst)["syllabic"]
            for src, dst in effective_rule.explicit_mapping.items()
        )
    )
    return _CompiledRule(
        rule=effective_rule,
        target_set=target_set,
        second_target_set=second_set,
        uses_syllable_pos=uses_syl,
        preserves_syllabicity=preserves_syl,
        event_details=event_details,
    )


def _fast_apply_substitute(
    form: WordForm,
    compiled: _CompiledRule,
    grammar: SyllabificationGrammar,
) -> tuple[WordForm, bool]:
    """Zero-DerivationEdge fast-path for 1-to-1 ``SUBSTITUTE`` rules.

    Returns ``(updated_form, needs_resyllabify)`` mathematically identical to ``apply_rule_to_form``.
    """
    rule = compiled.rule
    slots = form.slots
    n = len(slots)
    cuts: tuple[int, ...] = (
        tuple(sorted(b.after_slot_index for b in form.boundaries if b.symbol == "+"))
        if (rule.respect_compound_boundary and form.boundaries)
        else ()
    )
    t_set = compiled.target_set
    t_pred = rule.target_predicate
    exp_map = rule.explicit_mapping
    l_pred = rule.left_context_predicate
    r_pred = rule.right_context_predicate
    pos = rule.syllable_position
    syl_roles: dict[str, tuple[str, bool]] | None = None
    if compiled.uses_syllable_pos:
        syl_roles = {}
        for syl in form.syllables:
            st = bool(syl.stressed)
            for sid in syl.onset_slot_ids:
                syl_roles[sid] = ("onset", st)
            for sid in syl.medial_slot_ids:
                syl_roles[sid] = ("medial", st)
            for sid in syl.nucleus_slot_ids:
                syl_roles[sid] = ("nucleus", st)
            for sid in syl.coda_slot_ids:
                syl_roles[sid] = ("coda", st)

    changed = False
    need_resyl = False
    new_slots: list[SegSlot] | None = None
    dom_surviving_vowels: dict[tuple[int, int], int] = {}
    resolve_fn = None

    for idx, slot in enumerate(slots):
        sym = slot.symbol
        if t_set is not None and sym not in t_set:
            continue
        if t_pred and sym not in BIPA_INVENTORY and not _fast_fv(sym).matches(t_pred):
            continue
        if syl_roles is not None:
            sinfo = syl_roles.get(slot.slot_id)
            if sinfo is None:
                continue
            if pos in ("onset", "nucleus", "coda"):
                if sinfo[0] != pos:
                    continue
            elif pos == "stressed":
                if not sinfo[1]:
                    continue
            elif pos == "unstressed":
                if sinfo[1]:
                    continue
            else:
                continue
        new_sym = exp_map.get(sym)
        if new_sym is None:
            if exp_map:
                continue
            if resolve_fn is None:
                from conlang_cognate_generation.phonology.rules import _resolve_substitute_symbol
                resolve_fn = _resolve_substitute_symbol
            new_sym = resolve_fn(sym, rule)
        if new_sym is None or new_sym == sym:
            continue

        if cuts:
            start = 0
            end = n
            for c in cuts:
                if c < idx:
                    start = c + 1
                else:
                    end = c + 1
                    break
        else:
            start, end = 0, n

        if pos == "word_initial" and idx != start:
            continue
        if pos == "word_final" and idx != end - 1:
            continue
        left_sym = slots[idx - 1].symbol if idx > start else None
        right_sym = slots[idx + 1].symbol if idx + 1 < end else None
        if pos == "intervocalic":
            if (
                left_sym is None
                or right_sym is None
                or _fast_fv(left_sym)["syllabic"] != "+"
                or _fast_fv(right_sym)["syllabic"] != "+"
            ):
                continue
        if l_pred and (left_sym is None or not _fast_fv(left_sym).matches(l_pred)):
            continue
        if r_pred and (right_sym is None or not _fast_fv(right_sym).matches(r_pred)):
            continue
        if (
            rule.enforce_hard_pronounceability
            and new_sym in LARYNGEAL_SYMBOLS
            and sym not in LARYNGEAL_SYMBOLS
            and (
                (
                    idx > 0
                    and (new_slots[idx - 1].symbol if new_slots is not None else slots[idx - 1].symbol)
                    in LARYNGEAL_SYMBOLS
                )
                or (idx + 1 < n and slots[idx + 1].symbol in LARYNGEAL_SYMBOLS)
            )
        ):
            continue

        old_fv = _fast_fv(sym)
        new_fv = _fast_fv(new_sym)
        old_v = old_fv["syllabic"] == "+"
        new_v = new_fv["syllabic"] == "+"
        if old_v and not new_v:
            dkey = (start, end)
            sv = dom_surviving_vowels.get(dkey, -1)
            if sv < 0:
                sv = sum(1 for s in slots[start:end] if _fast_fv(s.symbol)["syllabic"] == "+")
            if sv <= 1:
                continue
            dom_surviving_vowels[dkey] = sv - 1
        elif not old_v and new_v:
            dkey = (start, end)
            if dkey in dom_surviving_vowels:
                dom_surviving_vowels[dkey] += 1

        if old_v != new_v or old_fv["long"] != new_fv["long"]:
            need_resyl = True
        elif not old_v and (
            sonority_rank(sym) != sonority_rank(new_sym)
            or grammar.is_medial_segment(sym) != grammar.is_medial_segment(new_sym)
        ):
            if (
                (idx > 0 and _fast_fv(slots[idx - 1].symbol)["syllabic"] != "+")
                or (idx + 1 < n and _fast_fv(slots[idx + 1].symbol)["syllabic"] != "+")
            ):
                need_resyl = True
        if new_slots is None:
            new_slots = list(slots)
        new_slots[idx] = _clone_slot_symbol(slot, new_sym)
        changed = True

    if not changed:
        return form, False
    assert new_slots is not None
    return _clone_form(form, slots=tuple(new_slots)), need_resyl


def _fast_apply_vowel_harmony(
    form: WordForm,
    compiled: _CompiledRule,
) -> tuple[WordForm, bool]:
    """Zero-DerivationEdge cached fast-path for ``VOWEL_HARMONY`` synced 1-to-1 with ``rules.py``."""
    from conlang_cognate_generation.phonology import rules as _rules_mod

    rule = compiled.rule
    slots = form.slots
    n = len(slots)
    cuts: frozenset[int] = (
        frozenset(b.after_slot_index for b in form.boundaries if b.symbol == "+")
        if (rule.respect_compound_boundary and form.boundaries)
        else frozenset()
    )

    apply_vh_fn = getattr(_rules_mod, "apply_vowel_harmony_to_symbols", None)
    if apply_vh_fn is not None:
        edits = apply_vh_fn([s.symbol for s in slots], rule, cuts=cuts)
        if not edits:
            return form, False
        new_slots = list(slots)
        need_resyl = False
        for v_idx, target_sym in edits:
            old_sym = slots[v_idx].symbol
            if _fast_fv(old_sym)["long"] != _fast_fv(target_sym)["long"]:
                need_resyl = True
            new_slots[v_idx] = _clone_slot_symbol(slots[v_idx], target_sym)
        return _clone_form(form, slots=tuple(new_slots)), need_resyl

    # Exact unidirectional + transparent-neutral fallback (matches rules.py & ForwardRuleEngine).
    h_feat = rule.harmony_feature or "back"
    sorted_cuts = sorted(cuts)
    domain_starts = [0] + [c + 1 for c in sorted_cuts if c + 1 < n]
    domain_ends = [c + 1 for c in sorted_cuts if c + 1 < n] + [n]
    t_pred = rule.target_predicate
    t_syms = frozenset(rule.target_symbols) if rule.target_symbols else None
    exp_map = rule.explicit_mapping
    allow_fb = bool(rule.allow_nearest_fallback)
    progressive = rule.harmony_direction == "progressive"
    trig_pred = rule.left_context_predicate if progressive else rule.right_context_predicate
    explicit_pole: str | None = None
    if trig_pred and trig_pred.get(h_feat) in ("+", "-"):
        explicit_pole = str(trig_pred[h_feat])
    elif rule.feature_delta.get(h_feat) in ("+", "-"):
        explicit_pole = str(rule.feature_delta[h_feat])

    changed = False
    need_resyl = False
    new_slots = None

    for d_start, d_end in zip(domain_starts, domain_ends, strict=True):
        vowel_indices = [
            i for i in range(d_start, d_end) if _fast_fv(slots[i].symbol)["syllabic"] == "+"
        ]
        if len(vowel_indices) < 2:
            continue
        ordered = vowel_indices if progressive else list(reversed(vowel_indices))
        active_pole: str | None = None
        for v_idx in ordered:
            slot = slots[v_idx]
            sym = slot.symbol
            old_fv = _fast_fv(sym)
            is_target_candidate = (
                (not t_pred or old_fv.matches(t_pred))
                and (t_syms is None or sym in t_syms)
                and (not exp_map or (sym in exp_map and exp_map[sym] != sym))
            )
            if active_pole is None:
                val = old_fv[h_feat]
                if explicit_pole is not None:
                    if val == explicit_pole and not is_target_candidate:
                        active_pole = explicit_pole
                elif val in ("+", "-"):
                    active_pole = val
                continue
            if not is_target_candidate:
                # Transparent neutral vowel (e.g. /a/ in /u-a-i/) passes active_pole unchanged.
                continue
            if old_fv[h_feat] == active_pole:
                continue
            if exp_map:
                target_sym = exp_map.get(sym)
            else:
                hkey = (sym, h_feat, active_pole, allow_fb)
                if hkey in _HARMONY_TARGET_CACHE:
                    target_sym = _HARMONY_TARGET_CACHE[hkey]
                else:
                    target_sym = resolve_vowel_harmony_target(
                        sym,
                        h_feat,
                        active_pole,
                        allow_nearest_fallback=allow_fb,
                    )
                    _HARMONY_TARGET_CACHE[hkey] = target_sym
            if target_sym is None or target_sym == sym:
                continue
            if old_fv["long"] != _fast_fv(target_sym)["long"]:
                need_resyl = True
            if new_slots is None:
                new_slots = list(slots)
            new_slots[v_idx] = _clone_slot_symbol(slot, target_sym)
            changed = True

    if not changed:
        return form, False
    assert new_slots is not None
    return _clone_form(form, slots=tuple(new_slots)), need_resyl


def _cached_chao_targets(chao: str, max_targets: int) -> tuple[str, ...]:
    key = (chao, max_targets)
    res = _CHAO_TARGETS_CACHE.get(key)
    if res is None:
        res = chao_to_targets(chao, max_targets=max_targets)
        _CHAO_TARGETS_CACHE[key] = res
    return res


def _decode_event_tone_inventory(
    base_inv: PhonemeInventory | None,
    details: Mapping[str, str | int | float | bool | None] | None,
    fallback_inv: PhonemeInventory | None,
) -> PhonemeInventory | None:
    """Reconstruct exact post-event tonal ``PhonemeInventory`` from ``SimulationEventTruth.details``."""
    anchor = fallback_inv if fallback_inv is not None else base_inv
    if details is None:
        return anchor
    raw_map_json = details.get("tone_map_json")
    raw_regime = details.get("tone_regime")
    if raw_map_json is None and raw_regime is None:
        return anchor

    cons = anchor.consonants if anchor is not None else ("p", "t", "k")
    vows = anchor.vowels if anchor is not None else ("a", "i", "u")
    marg_c = anchor.marginal_consonants if anchor is not None else ()
    marg_v = anchor.marginal_vowels if anchor is not None else ()

    regime = (
        ToneRegime(str(raw_regime))
        if isinstance(raw_regime, str) and raw_regime
        else (anchor.tone_regime if anchor is not None else ToneRegime.COMPLEX)
    )
    if regime is ToneRegime.ATONAL:
        return PhonemeInventory(
            consonants=cons,
            vowels=vows,
            is_tonal=False,
            tone_categories=(),
            tone_realization_map={},
            tone_regime=ToneRegime.ATONAL,
            tone_domain=ToneDomain.NONE,
            affix_tone_policy=AffixTonePolicy.TONELESS,
            sandhi_regime=SandhiRegime.NONE,
            checked_tone_categories=(),
            checked_opening_map={},
            marginal_consonants=marg_c,
            marginal_vowels=marg_v,
        )

    tmap: dict[str, str] = {}
    if isinstance(raw_map_json, str) and raw_map_json:
        loaded = json.loads(raw_map_json)
        if isinstance(loaded, dict):
            tmap = {str(k): str(v) for k, v in loaded.items()}
    elif anchor is not None:
        tmap = dict(anchor.tone_realization_map)

    raw_cats = details.get("tone_categories")
    if isinstance(raw_cats, str) and raw_cats:
        cats = tuple(c for c in raw_cats.split(",") if c)
    else:
        cats = tuple(tmap.keys()) if tmap else (anchor.tone_categories if anchor is not None else ())

    raw_domain = details.get("tone_domain")
    domain = (
        ToneDomain(str(raw_domain))
        if isinstance(raw_domain, str) and raw_domain
        else (anchor.tone_domain if anchor is not None else ToneDomain.OMNISYLLABIC_CONTOUR)
    )
    raw_policy = details.get("affix_tone_policy")
    policy = (
        AffixTonePolicy(str(raw_policy))
        if isinstance(raw_policy, str) and raw_policy
        else (anchor.affix_tone_policy if anchor is not None else AffixTonePolicy.TONELESS)
    )
    raw_sandhi = details.get("sandhi_regime")
    sandhi = (
        SandhiRegime(str(raw_sandhi))
        if isinstance(raw_sandhi, str) and raw_sandhi
        else (anchor.sandhi_regime if anchor is not None else SandhiRegime.NONE)
    )
    raw_checked = details.get("checked_tone_categories")
    checked_cats = (
        tuple(c for c in raw_checked.split(",") if c)
        if isinstance(raw_checked, str) and raw_checked
        else ()
    )
    raw_open = details.get("checked_opening_map_json")
    checked_open: dict[str, str] = {}
    if isinstance(raw_open, str) and raw_open:
        loaded_o = json.loads(raw_open)
        if isinstance(loaded_o, dict):
            checked_open = {str(k): str(v) for k, v in loaded_o.items()}

    return PhonemeInventory(
        consonants=cons,
        vowels=vows,
        is_tonal=True,
        tone_categories=cats,
        tone_realization_map=tmap,
        tone_regime=regime,
        tone_domain=domain,
        affix_tone_policy=policy,
        sandhi_regime=sandhi,
        checked_tone_categories=checked_cats,
        checked_opening_map=checked_open,
        marginal_consonants=marg_c,
        marginal_vowels=marg_v,
    )


def _rule_may_apply(form: WordForm, compiled: _CompiledRule) -> bool:
    op = compiled.rule.operation
    if op in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET):
        return True
    slots = form.slots
    if op is RuleOperation.VOWEL_HARMONY:
        v_count = 0
        for s in slots:
            fv = BIPA_INVENTORY.get(s.symbol)
            if (fv if fv is not None else get_feature_vector(s.symbol))["syllabic"] == "+":
                v_count += 1
                if v_count >= 2:
                    return True
        return False

    if op in (
        RuleOperation.COALESCE,
        RuleOperation.METATHESIS,
        RuleOperation.COMPENSATORY_LENGTHENING,
    ):
        if len(slots) < 2:
            return False
        if compiled.target_set is not None:
            if not any(
                (s.symbol in compiled.target_set) or (s.symbol not in BIPA_INVENTORY)
                for s in slots
            ):
                return False
        if compiled.second_target_set is not None:
            if not any(
                (s.symbol in compiled.second_target_set) or (s.symbol not in BIPA_INVENTORY)
                for s in slots
            ):
                return False
        return True

    if compiled.target_set is not None:
        return any(
            (s.symbol in compiled.target_set) or (s.symbol not in BIPA_INVENTORY)
            for s in slots
        )
    return True


def _fast_serialize_tokens(form: WordForm) -> tuple[str, ...]:
    """O(N) fast token serialization identical to ``WordForm.serialize_tokens()``."""
    if not form.boundaries and not form.tones:
        return tuple(s.symbol for s in form.slots)
    return form.serialize_tokens()


def _apply_tone_drift_to_form(
    form: WordForm,
    drift: _ToneDriftStep,
    *,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
    post_inventory: PhonemeInventory | None = None,
) -> WordForm:
    if not form.tones:
        return form
    details = drift.details
    demoted = bool(details.get("demoted_to_simple", False))
    max_t = 1 if demoted else prosody_cfg.max_targets_per_tbu
    new_tones: list[ToneAuto] = []
    changed = False

    raw_map_json = details.get("tone_map_json")
    if isinstance(raw_map_json, str) and raw_map_json:
        loaded = json.loads(raw_map_json)
        tmap = {str(k): str(v) for k, v in loaded.items()} if isinstance(loaded, dict) else {}
        merged_from = details.get("merged_from")
        merged_into = details.get("merged_into")
        src_cat = str(merged_from) if merged_from is not None else None
        dst_cat = str(merged_into) if merged_into is not None else None
        for t in form.tones:
            cat = t.tone_category
            new_cat = dst_cat if (src_cat is not None and cat == src_cat) else cat
            if new_cat is not None and new_cat in tmap:
                new_chao = tmap[new_cat]
                new_targets = _cached_chao_targets(new_chao, max_t)
                if new_cat != cat or t.surface_chao != new_chao or t.targets != new_targets:
                    changed = True
                    new_tones.append(
                        ToneAuto.model_construct(
                            tone_id=t.tone_id,
                            targets=new_targets,  # type: ignore[arg-type]
                            docked_nucleus_slot_id=t.docked_nucleus_slot_id,
                            surface_chao=new_chao,
                            tone_category=new_cat,
                        )
                    )
                    continue
            new_tones.append(t)
    elif "merged_from" in details and "merged_into" in details:
        src_cat = str(details["merged_from"])
        if not any(t.tone_category == src_cat for t in form.tones):
            return form
        dst_cat = str(details["merged_into"])
        dst_chao = str(details.get("surface_chao") or "³³")
        dst_targets = _cached_chao_targets(dst_chao, max_t)
        for t in form.tones:
            if t.tone_category == src_cat:
                changed = True
                new_tones.append(
                    ToneAuto.model_construct(
                        tone_id=t.tone_id,
                        targets=dst_targets,  # type: ignore[arg-type]
                        docked_nucleus_slot_id=t.docked_nucleus_slot_id,
                        surface_chao=dst_chao,
                        tone_category=dst_cat,
                    )
                )
            else:
                new_tones.append(t)
    elif details.get("kind") == "flip_flop":
        cat_a = str(details.get("cat_a", ""))
        cat_b = str(details.get("cat_b", ""))
        if not any(t.tone_category == cat_a or t.tone_category == cat_b for t in form.tones):
            return form
        new_a = str(details.get("new_a", ""))
        new_b = str(details.get("new_b", ""))
        valid_a = new_a in _CHAO_TONE_SET
        valid_b = new_b in _CHAO_TONE_SET
        t_a = _cached_chao_targets(new_a, max_t) if valid_a else ()
        t_b = _cached_chao_targets(new_b, max_t) if valid_b else ()
        for t in form.tones:
            if t.tone_category == cat_a and valid_a:
                changed = True
                new_tones.append(
                    ToneAuto.model_construct(
                        tone_id=t.tone_id,
                        targets=t_a,  # type: ignore[arg-type]
                        docked_nucleus_slot_id=t.docked_nucleus_slot_id,
                        surface_chao=new_a,
                        tone_category=t.tone_category,
                    )
                )
            elif t.tone_category == cat_b and valid_b:
                changed = True
                new_tones.append(
                    ToneAuto.model_construct(
                        tone_id=t.tone_id,
                        targets=t_b,  # type: ignore[arg-type]
                        docked_nucleus_slot_id=t.docked_nucleus_slot_id,
                        surface_chao=new_b,
                        tone_category=t.tone_category,
                    )
                )
            else:
                new_tones.append(t)
    elif details.get("kind") == "contour_shift":
        cat = str(details.get("category", ""))
        new_chao = str(details.get("new_chao", ""))
        if new_chao not in _CHAO_TONE_SET or not any(t.tone_category == cat for t in form.tones):
            return form
        new_targets = _cached_chao_targets(new_chao, max_t)
        for t in form.tones:
            if t.tone_category == cat:
                changed = True
                new_tones.append(
                    ToneAuto.model_construct(
                        tone_id=t.tone_id,
                        targets=new_targets,  # type: ignore[arg-type]
                        docked_nucleus_slot_id=t.docked_nucleus_slot_id,
                        surface_chao=new_chao,
                        tone_category=t.tone_category,
                    )
                )
            else:
                new_tones.append(t)
    else:
        return form

    if not changed and not demoted:
        return form
    updated = _clone_form(form, tones=tuple(new_tones)) if changed else form
    if not updated.syllables:
        updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
    if post_inventory is not None and post_inventory.is_tonal:
        updated, _ = apply_intraword_tone_constraints(
            updated, post_inventory, prosody_cfg, grammar=grammar, emit_edges=False
        )
    return updated


class _CascadeEngine:
    """Tree topology index + fast memoized regular sound-change cascade replayer."""

    def __init__(
        self,
        *,
        phylogeny: SimulatedPhylogeny,
        prosody_cfg: ProsodyToneConfig,
        executable_rules_by_branch: Mapping[str, Sequence[ExecutableSoundRule]],
        node_inventories: Mapping[str, PhonemeInventory],
        proto_lexicons: ProtoLexiconTruthFile,
        events: EventsTruthFile,
        initial_grammar: SyllabificationGrammar | None = None,
    ) -> None:
        self.phylogeny = phylogeny
        self.prosody_cfg = prosody_cfg
        base_grammar = initial_grammar if initial_grammar is not None else SyllabificationGrammar()
        root_id = phylogeny.root_id
        root_stress = proto_lexicons.node_stress_systems.get(root_id) or prosody_cfg.stress_system
        root_grammar = _apply_grammar_limits_from_mapping(
            base_grammar,
            proto_lexicons.node_syllable_grammars.get(root_id),
        )
        self.grammar = root_grammar
        self.node_inventories = dict(node_inventories)

        self.node_map = {n.node_id: n for n in phylogeny.nodes}
        self.incoming_edge = {e.child_id: e for e in phylogeny.edges}
        self.edge_by_id = {e.branch_id: e for e in phylogeny.edges}
        self.outgoing_edges: dict[str, tuple[PhyloEdge, ...]] = {
            n.node_id: tuple(self.incoming_edge[c] for c in n.children_ids)
            for n in phylogeny.nodes
        }

        self.desc_leaves: dict[str, tuple[str, ...]] = {}
        for n in phylogeny.nodes:
            self.desc_leaves[n.node_id] = phylogeny.descendant_leaves(n.node_id)

        self.ancestors_set: dict[str, frozenset[str]] = {}
        self.ancestors_list: dict[str, tuple[str, ...]] = {}
        for n in phylogeny.nodes:
            anc = phylogeny.ancestors(n.node_id)
            self.ancestors_list[n.node_id] = anc
            self.ancestors_set[n.node_id] = frozenset(anc)

        # Precompile branch rules, tone maps, tone_drift, tone_loss, and prosody_shift events.
        rule_step_by_id: dict[tuple[str, str], int] = {}
        rule_details_by_id: dict[tuple[str, str], Mapping[str, str | int | float | bool | None]] = {}
        drift_by_branch: dict[str, list[_ToneDriftStep]] = defaultdict(list)
        loss_by_branch: dict[str, list[_ToneLossStep]] = defaultdict(list)
        prosody_by_branch: dict[str, list[_ProsodyShiftStep]] = defaultdict(list)
        for ev in events.events:
            if ev.rule_id is not None and ev.event_kind in ("sound_change", "tonogenesis"):
                rule_step_by_id[(ev.branch_id, ev.rule_id)] = ev.step_order
                rule_details_by_id[(ev.branch_id, ev.rule_id)] = ev.details
            if ev.event_kind == "tone_drift":
                drift_by_branch[ev.branch_id].append(
                    _ToneDriftStep(step_order=ev.step_order, details=ev.details)
                )
            elif ev.event_kind == "tone_loss":
                loss_by_branch[ev.branch_id].append(
                    _ToneLossStep(step_order=ev.step_order, details=ev.details)
                )
            elif ev.event_kind == "prosody_shift":
                prosody_by_branch[ev.branch_id].append(
                    _ProsodyShiftStep(step_order=ev.step_order, details=ev.details)
                )

        # Propagate per-node effective stress system AND SyllabificationGrammar in preorder
        # (honoring both tonoexodus stress reanalysis and standalone prosody_shift events).
        self.node_stress_systems: dict[str, str] = {root_id: root_stress}
        self.node_grammars: dict[str, SyllabificationGrammar] = {root_id: root_grammar}
        for edge in phylogeny.preorder_edges():
            cur_s = self.node_stress_systems.get(edge.parent_id, root_stress)
            cur_g = self.node_grammars.get(edge.parent_id, root_grammar)
            chron_prosody: list[tuple[int, int, _ToneLossStep | _ProsodyShiftStep]] = []
            for l_idx, tl in enumerate(loss_by_branch.get(edge.branch_id, ())):
                chron_prosody.append((tl.step_order, 200000 + l_idx, tl))
            for p_idx, ps in enumerate(prosody_by_branch.get(edge.branch_id, ())):
                chron_prosody.append((ps.step_order, 250000 + p_idx, ps))
            chron_prosody.sort(key=lambda item: (item[0], item[1]))
            stress_updated = False
            grammar_updated = False
            for _, _, p_step in chron_prosody:
                re_s = p_step.details.get("reanalyzed_stress_system")
                if isinstance(re_s, str) and re_s:
                    cur_s = re_s
                    stress_updated = True
                if isinstance(p_step, _ProsodyShiftStep):
                    next_g = _apply_grammar_limits_from_mapping(cur_g, p_step.details)
                    if next_g != cur_g:
                        cur_g = next_g
                        grammar_updated = True
            if not stress_updated and edge.child_id in proto_lexicons.node_stress_systems:
                cur_s = proto_lexicons.node_stress_systems[edge.child_id]
            if not grammar_updated and edge.child_id in proto_lexicons.node_syllable_grammars:
                cur_g = _apply_grammar_limits_from_mapping(
                    cur_g, proto_lexicons.node_syllable_grammars[edge.child_id]
                )
            self.node_stress_systems[edge.child_id] = cur_s
            self.node_grammars[edge.child_id] = cur_g

        self.branch_steps: dict[
            str,
            tuple[
                tuple[int, int, _CompiledRule | _ToneDriftStep | _ToneLossStep | _ProsodyShiftStep],
                ...,
            ],
        ] = {}
        self.branch_tone_maps: dict[str, dict[str, str]] = {}
        self.branch_trigger_sets: dict[str, frozenset[str] | None] = {}
        self.branch_seg_mutators: dict[str, frozenset[str] | None] = {}

        # Gather family-wide active BIPA segments (including marginal loan phonemes) once for fast rule compilation.
        fam_segs: set[str] = set()
        for inv in node_inventories.values():
            fam_segs.update(inv.consonants)
            fam_segs.update(inv.vowels)
            fam_segs.update(inv.marginal_segments)
        for segs in proto_lexicons.node_inventories.values():
            for raw_s in segs:
                if not is_boundary_token(raw_s) and not is_chao_tone_token(raw_s):
                    fam_segs.add(_fast_canon(raw_s))
        for segs in proto_lexicons.node_marginal_inventories.values():
            for raw_s in segs:
                if not is_boundary_token(raw_s) and not is_chao_tone_token(raw_s):
                    fam_segs.add(_fast_canon(raw_s))
        family_segments_frozen = frozenset(fam_segs) if fam_segs else None

        for edge in phylogeny.edges:
            bid = edge.branch_id
            raw_rules = executable_rules_by_branch.get(bid)
            if raw_rules is None:
                raw_rules = executable_rules_by_branch.get(edge.child_id, ())

            steps: list[
                tuple[int, int, _CompiledRule | _ToneDriftStep | _ToneLossStep | _ProsodyShiftStep]
            ] = []
            for idx, rule in enumerate(raw_rules):
                step_ord = rule_step_by_id.get((bid, rule.rule_id), idx)
                ev_det = rule_details_by_id.get((bid, rule.rule_id))
                steps.append(
                    (
                        step_ord,
                        idx,
                        _compile_rule(
                            rule,
                            family_segments=family_segments_frozen,
                            event_details=ev_det,
                        ),
                    )
                )
            for d_idx, drift in enumerate(drift_by_branch.get(bid, ())):
                steps.append((drift.step_order, 100000 + d_idx, drift))
            for l_idx, tloss in enumerate(loss_by_branch.get(bid, ())):
                steps.append((tloss.step_order, 200000 + l_idx, tloss))
            for p_idx, pshift in enumerate(prosody_by_branch.get(bid, ())):
                steps.append((pshift.step_order, 250000 + p_idx, pshift))
            steps.sort(key=lambda item: (item[0], item[1]))
            self.branch_steps[bid] = tuple(steps)
            self.branch_tone_maps[bid] = _pick_node_tone_map(
                edge.child_id, node_inventories, proto_lexicons
            )

            # 1. Exact whole-branch skip trigger set (None if prosody/tone-drift/tone-loss/harmony can fire).
            trig_union: set[str] | None = set()
            # 2. Exact segmental mutator set (every segment NOT in seg_mut is guaranteed never
            #    altered or deleted on this branch, even when tonogenesis/tone-drift/tone-loss/prosody_shift is present!).
            seg_mut: set[str] | None = set()
            for _, _, st in steps:
                if isinstance(st, (_ToneDriftStep, _ToneLossStep, _ProsodyShiftStep)):
                    trig_union = None
                    continue
                op = st.rule.operation
                if op is RuleOperation.TONOGENESIS_CODA:
                    trig_union = None
                    if seg_mut is not None:
                        seg_mut.update(("ʔ", "h", "ɦ"))
                    continue
                if op is RuleOperation.REGISTROGENESIS_ONSET:
                    trig_union = None
                    if seg_mut is not None:
                        seg_mut.update(
                            sym
                            for sym in ALL_BIPA_SEGMENTS
                            if BIPA_INVENTORY[sym]["sonorant"] == "-" and BIPA_INVENTORY[sym]["voice"] == "+"
                        )
                        if st.rule.explicit_mapping:
                            seg_mut.update(st.rule.explicit_mapping.keys())
                    continue
                if op is RuleOperation.VOWEL_HARMONY:
                    trig_union = None
                    if seg_mut is not None:
                        seg_mut.update(
                            sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "+"
                        )
                    continue
                if st.target_set is None or (
                    op
                    in (
                        RuleOperation.COALESCE,
                        RuleOperation.METATHESIS,
                        RuleOperation.COMPENSATORY_LENGTHENING,
                    )
                    and st.second_target_set is None
                ):
                    trig_union = None
                    seg_mut = None
                    break
                if trig_union is not None:
                    trig_union.update(st.target_set)
                    if st.second_target_set is not None:
                        trig_union.update(st.second_target_set)
                if seg_mut is not None:
                    seg_mut.update(st.target_set)
                    if st.second_target_set is not None:
                        seg_mut.update(st.second_target_set)
            self.branch_trigger_sets[bid] = (
                frozenset(trig_union) if trig_union is not None else None
            )
            self.branch_seg_mutators[bid] = (
                frozenset(seg_mut) if seg_mut is not None else None
            )

        # Precompute subtree segmental mutator set per node for exact O(1) counterfactual pruning.
        self.subtree_trigger_sets: dict[str, frozenset[str] | None] = {}
        for n in phylogeny.nodes:
            nid = n.node_id
            sub_u: set[str] | None = set()
            for bid in self.descendant_branches(nid):
                bt = self.branch_seg_mutators.get(bid)
                if bt is None:
                    sub_u = None
                    break
                assert sub_u is not None
                sub_u.update(bt)
            self.subtree_trigger_sets[nid] = frozenset(sub_u) if sub_u is not None else None

        self._branch_cache: dict[tuple[object, ...], WordForm] = {}
        self._decoded_tone_inv_cache: dict[tuple[str, int, int], PhonemeInventory | None] = {}
        self._path_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        self._path_mutators_cache: dict[tuple[str, str], frozenset[str] | None] = {}
        self._sankoff_cache: dict[
            tuple[str, tuple[tuple[str, tuple[str, ...]], ...]],
            tuple[dict[str, str], dict[str, frozenset[str]]],
        ] = {}
        self._subtree_nodes_cache: dict[str, tuple[str, ...]] = {}

    def is_ancestor(self, anc: str, desc: str) -> bool:
        return anc in self.ancestors_set[desc]

    def lca(self, node_a: str, node_b: str) -> str:
        if node_a == node_b:
            return node_a
        if self.is_ancestor(node_a, node_b):
            return node_a
        if self.is_ancestor(node_b, node_a):
            return node_b
        anc_a = self.ancestors_set[node_a]
        for anc in self.ancestors_list[node_b]:
            if anc in anc_a:
                return anc
        return self.phylogeny.root_id

    def path_branches(self, start_node: str, end_node: str) -> tuple[str, ...]:
        key = (start_node, end_node)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached
        if start_node == end_node:
            self._path_cache[key] = ()
            return ()
        rev_edges: list[str] = []
        curr = end_node
        while curr != start_node:
            edge = self.incoming_edge.get(curr)
            if edge is None:
                raise ValueError(f"{start_node!r} is not an ancestor of {end_node!r}")
            rev_edges.append(edge.branch_id)
            curr = edge.parent_id
        path = tuple(reversed(rev_edges))
        self._path_cache[key] = path
        return path

    def path_seg_mutators(self, start_node: str, end_node: str) -> frozenset[str] | None:
        """Exact set of BIPA segments that ANY rule on ``start_node -> end_node`` can alter or delete."""
        key = (start_node, end_node)
        if key in self._path_mutators_cache:
            return self._path_mutators_cache[key]
        acc: set[str] = set()
        for bid in self.path_branches(start_node, end_node):
            bm = self.branch_seg_mutators.get(bid)
            if bm is None:
                self._path_mutators_cache[key] = None
                return None
            acc.update(bm)
        res = frozenset(acc)
        self._path_mutators_cache[key] = res
        return res

    def descendant_branches(self, node_id: str) -> set[str]:
        branches: set[str] = set()
        stack = [node_id]
        while stack:
            curr = stack.pop()
            for edge in self.outgoing_edges[curr]:
                branches.add(edge.branch_id)
                stack.append(edge.child_id)
        return branches

    def replay_branch(self, branch_id: str, form: WordForm) -> WordForm:
        steps = self.branch_steps.get(branch_id)
        if not steps:
            return form

        trig = self.branch_trigger_sets[branch_id]
        if trig is not None:
            if not any((s.symbol in trig) or (s.symbol not in BIPA_INVENTORY) for s in form.slots):
                return form

        edge = self.edge_by_id.get(branch_id)
        parent_inv = self.node_inventories.get(edge.parent_id) if edge is not None else None
        child_inv = self.node_inventories.get(edge.child_id) if edge is not None else None
        start_stress = (
            self.node_stress_systems.get(edge.parent_id, self.prosody_cfg.stress_system)
            if edge is not None
            else self.prosody_cfg.stress_system
        )
        eff_grammar = (
            self.node_grammars.get(edge.parent_id, self.grammar)
            if edge is not None
            else self.grammar
        )
        branch_is_tonal = bool(
            form.tones
            or (parent_inv is not None and parent_inv.is_tonal)
            or (child_inv is not None and child_inv.is_tonal)
        )
        cache_key = (
            branch_id,
            tuple((s.slot_id, s.symbol, s.morph_id) for s in form.slots),
            tuple((m.morph_id, m.role) for m in form.morphs) if branch_is_tonal else (),
            tuple((b.symbol, b.after_slot_index) for b in form.boundaries) if form.boundaries else (),
            (
                tuple((t.docked_nucleus_slot_id, t.surface_chao, t.tone_category) for t in form.tones)
                if form.tones
                else ()
            ),
            tuple(
                (len(syl.onset_slot_ids), len(syl.coda_slot_ids), syl.stressed)
                for syl in form.syllables
            ),
            (eff_grammar.max_onset, eff_grammar.max_coda),
        )
        cached = self._branch_cache.get(cache_key)
        if cached is not None:
            return cached

        # O(1) fast-path check if nothing can apply on this branch.
        any_may = False
        for _, _, step in steps:
            if isinstance(step, _ToneDriftStep):
                if form.tones:
                    any_may = True
                    break
            elif isinstance(step, _ToneLossStep):
                re_s = step.details.get("reanalyzed_stress_system")
                stress_changes = isinstance(re_s, str) and bool(re_s) and re_s != start_stress
                if form.tones or stress_changes:
                    any_may = True
                    break
            elif isinstance(step, _ProsodyShiftStep):
                re_s = step.details.get("reanalyzed_stress_system")
                stress_changes = isinstance(re_s, str) and bool(re_s) and re_s != start_stress
                next_g = _apply_grammar_limits_from_mapping(eff_grammar, step.details)
                grammar_changes = (
                    next_g.max_onset != eff_grammar.max_onset
                    or next_g.max_coda != eff_grammar.max_coda
                )
                if stress_changes or grammar_changes:
                    any_may = True
                    break
            elif _rule_may_apply(form, step):
                any_may = True
                break
        if not any_may:
            self._branch_cache[cache_key] = form
            return form

        active_inv: PhonemeInventory | None = parent_inv
        eff_prosody_cfg = (
            self.prosody_cfg
            if start_stress == self.prosody_cfg.stress_system
            else self.prosody_cfg.model_copy(update={"stress_system": start_stress})
        )
        tmap = (
            dict(active_inv.tone_realization_map)
            if (active_inv is not None and active_inv.tone_realization_map)
            else self.branch_tone_maps[branch_id]
        )

        curr = form
        syls_dirty = False
        n_steps = len(steps)
        for idx, (_, _, step) in enumerate(steps):
            if isinstance(step, _ProsodyShiftStep):
                re_s = step.details.get("reanalyzed_stress_system")
                if isinstance(re_s, str) and re_s and re_s != eff_prosody_cfg.stress_system:
                    eff_prosody_cfg = eff_prosody_cfg.model_copy(update={"stress_system": re_s})
                eff_grammar = _apply_grammar_limits_from_mapping(eff_grammar, step.details)
                curr = syllabify_word(
                    curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                )
                syls_dirty = False
                continue

            if isinstance(step, _ToneLossStep):
                re_s = step.details.get("reanalyzed_stress_system")
                if isinstance(re_s, str) and re_s and re_s != eff_prosody_cfg.stress_system:
                    eff_prosody_cfg = eff_prosody_cfg.model_copy(update={"stress_system": re_s})
                curr, _, _ = apply_tonoexodus_to_form(
                    curr,
                    stress_system=eff_prosody_cfg.stress_system,
                    grammar=eff_grammar,
                    branch_id=branch_id,
                )
                syls_dirty = False
                if active_inv is not None:
                    active_inv = active_inv.with_tonal_state(
                        is_tonal=False,
                        tone_categories=(),
                        tone_realization_map={},
                        tone_regime=ToneRegime.ATONAL,
                        tone_domain=ToneDomain.NONE,
                        affix_tone_policy=AffixTonePolicy.TONELESS,
                        sandhi_regime=SandhiRegime.NONE,
                        checked_tone_categories=(),
                        checked_opening_map={},
                    )
                tmap = {}
                continue

            if isinstance(step, _ToneDriftStep):
                if syls_dirty:
                    curr = syllabify_word(
                        curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                    )
                    syls_dirty = False
                inv_ckey = (branch_id, idx, id(active_inv))
                if inv_ckey in self._decoded_tone_inv_cache:
                    post_inv = self._decoded_tone_inv_cache[inv_ckey]
                else:
                    post_inv = _decode_event_tone_inventory(active_inv, step.details, child_inv)
                    self._decoded_tone_inv_cache[inv_ckey] = post_inv
                curr = _apply_tone_drift_to_form(
                    curr,
                    step,
                    prosody_cfg=eff_prosody_cfg,
                    grammar=eff_grammar,
                    post_inventory=post_inv,
                )
                if post_inv is not None:
                    active_inv = post_inv
                    tmap = dict(post_inv.tone_realization_map)
                continue

            if not _rule_may_apply(curr, step):
                continue

            if step.rule.operation is RuleOperation.TONOGENESIS_CODA:
                if syls_dirty:
                    curr = syllabify_word(
                        curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                    )
                    syls_dirty = False
                inv_ckey = (branch_id, idx, id(active_inv))
                if inv_ckey in self._decoded_tone_inv_cache:
                    post_inv = self._decoded_tone_inv_cache[inv_ckey]
                else:
                    post_inv = _decode_event_tone_inventory(active_inv, step.event_details, child_inv)
                    self._decoded_tone_inv_cache[inv_ckey] = post_inv
                eff_tmap = (
                    dict(post_inv.tone_realization_map)
                    if (post_inv is not None and post_inv.tone_realization_map)
                    else self.branch_tone_maps[branch_id]
                )
                eff_reg = (
                    post_inv.tone_regime
                    if (post_inv is not None and post_inv.tone_regime is not ToneRegime.ATONAL)
                    else ToneRegime.COMPLEX
                )
                curr, _, _ = apply_coda_tonogenesis_to_form(
                    curr,
                    tone_map=eff_tmap,
                    prosody_cfg=eff_prosody_cfg,
                    grammar=eff_grammar,
                    target_regime=eff_reg,
                    tone_domain=(post_inv.tone_domain if post_inv is not None else None),
                    affix_tone_policy=(post_inv.affix_tone_policy if post_inv is not None else None),
                    sandhi_regime=(post_inv.sandhi_regime if post_inv is not None else None),
                    inventory=post_inv,
                    branch_id=branch_id,
                )
                syls_dirty = False
                if post_inv is not None:
                    active_inv = post_inv
                    tmap = eff_tmap
                continue

            if step.rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
                if syls_dirty:
                    curr = syllabify_word(
                        curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                    )
                    syls_dirty = False
                inv_ckey = (branch_id, idx, id(active_inv))
                if inv_ckey in self._decoded_tone_inv_cache:
                    post_inv = self._decoded_tone_inv_cache[inv_ckey]
                else:
                    post_inv = _decode_event_tone_inventory(active_inv, step.event_details, child_inv)
                    self._decoded_tone_inv_cache[inv_ckey] = post_inv
                eff_tmap = (
                    dict(post_inv.tone_realization_map)
                    if (post_inv is not None and post_inv.tone_realization_map)
                    else self.branch_tone_maps[branch_id]
                )
                eff_reg = (
                    post_inv.tone_regime
                    if (post_inv is not None and post_inv.tone_regime is not ToneRegime.ATONAL)
                    else ToneRegime.COMPLEX
                )
                curr, _, _ = apply_onset_registrogenesis_to_form(
                    curr,
                    tone_map=eff_tmap,
                    prosody_cfg=eff_prosody_cfg,
                    grammar=eff_grammar,
                    aspirate_devoiced=bool(step.rule.aspirate_devoiced),
                    target_regime=eff_reg,
                    tone_domain=(post_inv.tone_domain if post_inv is not None else None),
                    affix_tone_policy=(post_inv.affix_tone_policy if post_inv is not None else None),
                    sandhi_regime=(post_inv.sandhi_regime if post_inv is not None else None),
                    inventory=post_inv,
                    branch_id=branch_id,
                    emit_edges=False,
                    _already_syllabified=bool(curr.syllables),
                )
                syls_dirty = False
                if post_inv is not None:
                    active_inv = post_inv
                    tmap = eff_tmap
                continue

            is_tonal_now = active_inv is not None and active_inv.is_tonal
            if step.rule.operation is RuleOperation.VOWEL_HARMONY:
                new_curr, need_resyl = _fast_apply_vowel_harmony(curr, step)
                changed_step = new_curr is not curr
                curr = new_curr
                if need_resyl or (changed_step and is_tonal_now and (syls_dirty or not curr.syllables)):
                    curr = syllabify_word(
                        curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                    )
                    syls_dirty = False
                if changed_step and is_tonal_now and active_inv is not None:
                    curr, _ = apply_intraword_tone_constraints(
                        curr, active_inv, eff_prosody_cfg, grammar=eff_grammar, emit_edges=False
                    )
                    syls_dirty = False
                continue

            if (
                step.rule.operation is RuleOperation.SUBSTITUTE
                and not step.rule.left_context_predicates
                and not step.rule.right_context_predicates
                and step.preserves_syllabicity
            ):
                if step.uses_syllable_pos and (syls_dirty or not curr.syllables):
                    curr = syllabify_word(
                        curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                    )
                    syls_dirty = False
                new_curr, need_resyl = _fast_apply_substitute(curr, step, eff_grammar)
                changed_step = new_curr is not curr
                curr = new_curr
                if need_resyl:
                    if is_tonal_now:
                        curr = syllabify_word(
                            curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
                        )
                        syls_dirty = False
                    else:
                        syls_dirty = True
                if changed_step and is_tonal_now and active_inv is not None:
                    from conlang_cognate_generation.phonology import prosody as _prosody_mod

                    reconcile_fn = getattr(_prosody_mod, "reconcile_checked_tones_on_form", None)
                    if reconcile_fn is not None and curr.tones:
                        if syls_dirty or not curr.syllables:
                            curr = syllabify_word(
                                curr,
                                grammar=eff_grammar,
                                stress_system=eff_prosody_cfg.stress_system,
                            )
                            syls_dirty = False
                        curr = reconcile_fn(
                            curr,
                            tone_realization_map=active_inv.tone_realization_map,
                            checked_tone_categories=active_inv.checked_tone_categories,
                            checked_opening_map=active_inv.checked_opening_map,
                            tone_domain=active_inv.tone_domain,
                            max_targets=eff_prosody_cfg.max_targets_per_tbu,
                        )
                    curr, _ = apply_intraword_tone_constraints(
                        curr, active_inv, eff_prosody_cfg, grammar=eff_grammar, emit_edges=False
                    )
                    syls_dirty = False
                continue

            # Check if post-syllabification can be skipped safely (never skip when tonal constraints apply).
            skip_post = False
            if (not is_tonal_now) and step.rule.operation in (
                RuleOperation.SUBSTITUTE,
                RuleOperation.VOWEL_HARMONY,
            ):
                if idx + 1 < n_steps:
                    need_syl = any(
                        isinstance(nxt[2], _CompiledRule)
                        and (
                            nxt[2].uses_syllable_pos
                            or nxt[2].rule.operation
                            in (
                                RuleOperation.TONOGENESIS_CODA,
                                RuleOperation.REGISTROGENESIS_ONSET,
                                RuleOperation.DELETE,
                                RuleOperation.EPENTHESIS,
                                RuleOperation.COALESCE,
                                RuleOperation.SPLIT,
                                RuleOperation.METATHESIS,
                                RuleOperation.COMPENSATORY_LENGTHENING,
                            )
                        )
                        for nxt in steps[idx + 1 :]
                    )
                    skip_post = not need_syl

            curr, _, changed_step = apply_rule_to_form(
                curr,
                step.rule,
                grammar=eff_grammar,
                prosody_cfg=eff_prosody_cfg,
                tone_map=tmap,
                inventory=active_inv,
                branch_id=branch_id,
                _skip_pre_syllabify=(bool(curr.syllables) and not syls_dirty),
                _skip_post_syllabify=skip_post,
            )
            if changed_step and is_tonal_now and active_inv is not None:
                from conlang_cognate_generation.phonology import prosody as _prosody_mod

                reconcile_fn = getattr(_prosody_mod, "reconcile_checked_tones_on_form", None)
                if reconcile_fn is not None and curr.tones:
                    if not curr.syllables:
                        curr = syllabify_word(
                            curr,
                            grammar=eff_grammar,
                            stress_system=eff_prosody_cfg.stress_system,
                        )
                    curr = reconcile_fn(
                        curr,
                        tone_realization_map=active_inv.tone_realization_map,
                        checked_tone_categories=active_inv.checked_tone_categories,
                        checked_opening_map=active_inv.checked_opening_map,
                        tone_domain=active_inv.tone_domain,
                        max_targets=eff_prosody_cfg.max_targets_per_tbu,
                    )
                curr, _ = apply_intraword_tone_constraints(
                    curr, active_inv, eff_prosody_cfg, grammar=eff_grammar, emit_edges=False
                )
                syls_dirty = False
            elif skip_post and changed_step:
                syls_dirty = True
            elif not skip_post:
                syls_dirty = False

        if syls_dirty or not curr.syllables:
            curr = syllabify_word(
                curr, grammar=eff_grammar, stress_system=eff_prosody_cfg.stress_system
            )

        self._branch_cache[cache_key] = curr
        return curr

    def replay_path(self, start_node: str, end_node: str, form: WordForm) -> WordForm:
        curr = form
        for bid in self.path_branches(start_node, end_node):
            curr = self.replay_branch(bid, curr)
        return curr


# ---------------------------------------------------------------------------
# Level 0: Exact Fitch Parsimony (Binary + Polytomy) & Pool Homoplasy
# ---------------------------------------------------------------------------


def _fitch_parsimony_node(
    node_id: str,
    concept_id: str,
    leaf_etymons: Mapping[str, frozenset[str]],
    engine: _CascadeEngine,
    *,
    use_outgroups: bool,
) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    """Exact unit-cost Fitch/Sankoff parsimony at ``node_id`` (arbitrary out-degree).

    When ``use_outgroups=True``, runs exact two-pass Sankoff over the full tree
    so outgroup leaves inform internal nodes cleanly.
    """
    root = engine.phylogeny.root_id if use_outgroups else node_id

    # Bottom-up DP: costs[v] maps state -> min subtree mutations (missing leaves cost 0 for all).
    all_states: set[str] = set()
    relevant_leaves = (
        engine.phylogeny.leaf_ids if use_outgroups else engine.desc_leaves[node_id]
    )
    for lid in relevant_leaves:
        all_states.update(leaf_etymons.get(lid, ()))

    if not all_states:
        return frozenset(), {}

    state_list = sorted(all_states)
    down_cost: dict[str, dict[str, int]] = {}
    down_min: dict[str, int] = {}

    def _bottom_up(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            obs = leaf_etymons.get(vid, frozenset())
            if not obs:
                down_cost[vid] = {s: 0 for s in state_list}
                down_min[vid] = 0
            else:
                down_cost[vid] = {s: (0 if s in obs else 10**6) for s in state_list}
                down_min[vid] = 0
            return

        for cid in node.children_ids:
            _bottom_up(cid)

        costs: dict[str, int] = {}
        best = 10**9
        for s in state_list:
            c_sum = 0
            for cid in node.children_ids:
                c_min = down_min[cid]
                stay_cost = down_cost[cid][s]
                c_sum += stay_cost if stay_cost <= c_min + 1 else c_min + 1
            costs[s] = c_sum
            if c_sum < best:
                best = c_sum
        down_cost[vid] = costs
        down_min[vid] = best

    _bottom_up(root)

    if not use_outgroups or node_id == root:
        opt = frozenset(s for s, c in down_cost[node_id].items() if c == down_min[node_id])
        return opt, down_cost

    # Top-down pass from root down to node_id.
    up_cost: dict[str, dict[str, int]] = {root: {s: 0 for s in state_list}}

    def _top_down(vid: str) -> None:
        if vid == node_id:
            return
        node = engine.node_map[vid]
        if node.is_leaf:
            return
        for cid in node.children_ids:
            if cid != node_id and not engine.is_ancestor(cid, node_id):
                continue
            # Compute outside cost at parent vid excluding cid.
            excl_cost: dict[str, int] = {}
            for s_p in state_list:
                total_p = up_cost[vid][s_p]
                for sib in node.children_ids:
                    if sib == cid:
                        continue
                    sib_min = down_min[sib]
                    stay = down_cost[sib][s_p]
                    total_p += stay if stay <= sib_min + 1 else sib_min + 1
                excl_cost[s_p] = total_p

            best_excl = min(excl_cost.values())
            c_up: dict[str, int] = {}
            for s_c in state_list:
                stay_p = excl_cost[s_c]
                c_up[s_c] = min(stay_p, best_excl + 1)
            up_cost[cid] = c_up
            _top_down(cid)

    _top_down(root)

    combined = {s: down_cost[node_id][s] + up_cost[node_id][s] for s in state_list}
    best_total = min(combined.values())
    opt = frozenset(s for s, c in combined.items() if c == best_total)
    return opt, combined


def _compute_level_0(
    *,
    node_id: str,
    concept_id: str,
    proto_form: ProtoFormTruth,
    leaf_forms_by_leaf_concept: Mapping[tuple[str, str], Sequence[WordForm]],
    loan_cognacy_mode: object,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None,
    events_by_concept: Mapping[str, Sequence[SimulationEventTruth]],
    engine: _CascadeEngine,
) -> tuple[
    Level0LexicalAssessment,
    dict[str, frozenset[str]],
    dict[str, list[WordForm]],
    frozenset[str],
    frozenset[str],
    dict[str, list[WordForm]],
    frozenset[str],
    bool,
]:
    """Compute Level 0 assessment + blind and oracle leaf cognacy indices for ``(node_id, concept_id)``."""
    true_etymon_cldf = _sanitize_cldf_id(proto_form.etymon_id)
    leaf_etymons: dict[str, frozenset[str]] = {}
    cognate_forms_by_leaf: dict[str, list[WordForm]] = {}
    oracle_leaf_etymons: dict[str, frozenset[str]] = {}
    oracle_cognate_forms_by_leaf: dict[str, list[WordForm]] = {}

    for lid in engine.phylogeny.leaf_ids:
        forms = leaf_forms_by_leaf_concept.get((lid, concept_id), ())
        etys: set[str] = set()
        cog_forms: list[WordForm] = []
        o_etys: set[str] = set()
        o_cog_forms: list[WordForm] = []
        for form in forms:
            rm = _root_morph(form)
            cog_id, _ = resolve_cognate_assignment(
                form,
                rm,
                loan_cognacy_mode=loan_cognacy_mode,  # type: ignore[arg-type]
                cognate_overrides=cognate_overrides,
            )
            etys.add(cog_id)
            # Blind cognacy matches STRICTLY via exported CLDF cognateset key (no ground-truth leakage).
            if cog_id == true_etymon_cldf:
                cog_forms.append(form)

            # Oracle cognacy uses true vertical inheritance (excluding horizontal loans & lumping errors).
            if form.is_loan or rm.is_borrowed:
                gold_cog = f"LOAN::{form.loan_event_id or form.form_id}"
            else:
                gold_cog = _sanitize_cldf_id(rm.etymon_id)
            o_etys.add(gold_cog)
            if (not form.is_loan) and (not rm.is_borrowed) and (
                rm.etymon_id == proto_form.etymon_id or gold_cog == true_etymon_cldf
            ):
                o_cog_forms.append(form)
        if etys:
            leaf_etymons[lid] = frozenset(etys)
        if cog_forms:
            cognate_forms_by_leaf[lid] = cog_forms
        if o_etys:
            oracle_leaf_etymons[lid] = frozenset(o_etys)
        if o_cog_forms:
            oracle_cognate_forms_by_leaf[lid] = o_cog_forms

    subtree_opt, _ = _fitch_parsimony_node(
        node_id,
        concept_id,
        leaf_etymons,
        engine,
        use_outgroups=False,
    )
    outgroup_opt, _ = _fitch_parsimony_node(
        node_id,
        concept_id,
        leaf_etymons,
        engine,
        use_outgroups=True,
    )
    if oracle_leaf_etymons == leaf_etymons:
        oracle_opt = outgroup_opt
    else:
        oracle_opt, _ = _fitch_parsimony_node(
            node_id,
            concept_id,
            oracle_leaf_etymons,
            engine,
            use_outgroups=True,
        )

    num_comp = len(subtree_opt)
    in_opt = true_etymon_cldf in subtree_opt
    etymon_identifiable = (num_comp == 1) and in_opt
    tie_prob = (1.0 / num_comp) if (in_opt and num_comp > 0) else 0.0

    desc_leaves = engine.desc_leaves[node_id]
    n_desc = len(desc_leaves)
    n_cog_desc = sum(1 for lid in desc_leaves if lid in cognate_forms_by_leaf)
    cognate_leaf_fraction = (n_cog_desc / n_desc) if n_desc > 0 else 0.0

    node = engine.node_map[node_id]
    fully_cognate = True
    for child_id in node.children_ids:
        child_leaves = engine.desc_leaves[child_id]
        if not any(lid in cognate_forms_by_leaf for lid in child_leaves):
            fully_cognate = False
            break

    oracle_fully_cognate = True
    for child_id in node.children_ids:
        child_leaves = engine.desc_leaves[child_id]
        if not any(lid in oracle_cognate_forms_by_leaf for lid in child_leaves):
            oracle_fully_cognate = False
            break

    # Parallel semantic shift homoplasy check.
    desc_branches = engine.descendant_branches(node_id)
    branch_child = {e.branch_id: e.child_id for e in engine.phylogeny.edges}
    pool_shift_nodes: dict[str, list[str]] = defaultdict(list)

    for ev in events_by_concept.get(concept_id, ()):
        if ev.event_kind != "semantic_shift":
            continue
        if ev.branch_id not in desc_branches:
            continue
        if ev.details.get("mechanism") != "pool_shift":
            continue
        pool_ety = ev.details.get("proto_pool_etymon_id")
        if isinstance(pool_ety, str) and pool_ety:
            c_node = branch_child.get(ev.branch_id)
            if c_node is not None:
                pool_shift_nodes[pool_ety].append(c_node)

    homoplasy = False
    for nodes_list in pool_shift_nodes.values():
        if len(nodes_list) < 2:
            continue
        for i, n1 in enumerate(nodes_list):
            for n2 in nodes_list[i + 1 :]:
                if n1 != n2 and not engine.is_ancestor(n1, n2) and not engine.is_ancestor(n2, n1):
                    homoplasy = True
                    break
            if homoplasy:
                break
        if homoplasy:
            break

    if not homoplasy:
        # Also detect independent descendant clades sharing a shifted POOL_* / ETY_POOL_* etymon
        # (excluding horizontal loans so loan transmission is not mislabeled as parallel shift).
        pool_etymon_clades: dict[str, set[str]] = defaultdict(set)
        for child_id in node.children_ids:
            for lid in engine.desc_leaves[child_id]:
                for form in leaf_forms_by_leaf_concept.get((lid, concept_id), ()):
                    if form.is_loan:
                        continue
                    ety = form.etymon_id
                    if ety != proto_form.etymon_id and (
                        ety.startswith("POOL_") or ety.startswith("ETY_POOL_")
                    ):
                        pool_etymon_clades[ety].add(child_id)
        if any(len(clades) >= 2 for clades in pool_etymon_clades.values()):
            homoplasy = True

    assessment = Level0LexicalAssessment(
        etymon_identifiable=etymon_identifiable,
        num_competing_etymons=num_comp,
        etymon_tie_probability=tie_prob,
        parallel_semantic_shift_homoplasy=homoplasy,
        fully_cognate_across_children=fully_cognate,
        cognate_leaf_fraction=cognate_leaf_fraction,
    )
    return (
        assessment,
        leaf_etymons,
        cognate_forms_by_leaf,
        subtree_opt,
        outgroup_opt,
        oracle_cognate_forms_by_leaf,
        oracle_opt,
        oracle_fully_cognate,
    )


# ---------------------------------------------------------------------------
# Level I: Open-Inventory Counterfactual Replay & Zero-Reflex Trigger Check
# ---------------------------------------------------------------------------


def _slot_orig_indices(form: WordForm) -> set[int]:
    """Return original 0-based slot indices surviving in ``form`` via ``S<idx>[_...]`` IDs."""
    out: set[int] = set()
    for s in form.slots:
        head = s.slot_id.split("_", 1)[0]
        if head.startswith("S") and head[1:].isdigit():
            out.add(int(head[1:]))
    return out


def _slot_reflex_for_orig(form: WordForm, orig_idx: int) -> tuple[str, ...]:
    prefix = f"S{orig_idx}"
    return tuple(
        s.symbol
        for s in form.slots
        if s.slot_id == prefix or s.slot_id.startswith(prefix + "_")
    )


def _omit_slot_from_form(
    form: WordForm,
    omit_idx: int,
    *,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
) -> WordForm | None:
    """Create a counterfactual ``WordForm`` omitting segmental slot ``omit_idx`` (if valid)."""
    if len(form.slots) <= 1:
        return None
    kept_slots = tuple(s for i, s in enumerate(form.slots) if i != omit_idx)
    kept_ids = {s.slot_id for s in kept_slots}
    kept_morph_ids = {s.morph_id for s in kept_slots}
    kept_morphs = tuple(m for m in form.morphs if m.morph_id in kept_morph_ids)

    kept_old_indices = [i for i in range(len(form.slots)) if i != omit_idx]
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old_indices)}
    new_boundaries: list[BoundarySlot] = []
    seen_after: set[int] = set()
    for b in sorted(form.boundaries, key=lambda x: x.after_slot_index):
        left_count = sum(1 for old_i in kept_old_indices if old_i <= b.after_slot_index)
        right_count = len(kept_slots) - left_count
        if left_count == 0 or right_count == 0:
            continue
        new_after = left_count - 1
        if 0 <= new_after < len(kept_slots) - 1 and new_after not in seen_after:
            seen_after.add(new_after)
            new_boundaries.append(
                b.model_copy(
                    update={
                        "after_slot_index": new_after,
                        "left_morph_id": kept_slots[new_after].morph_id,
                        "right_morph_id": kept_slots[new_after + 1].morph_id,
                    }
                )
            )

    new_tones = tuple(
        t for t in form.tones if t.docked_nucleus_slot_id is None or t.docked_nucleus_slot_id in kept_ids
    )
    updated = form.model_copy(
        update={
            "slots": kept_slots,
            "morphs": kept_morphs,
            "boundaries": tuple(new_boundaries),
            "tones": new_tones,
            "syllables": (),
        }
    )
    return syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)


def _substitute_slot_in_form(
    form: WordForm,
    slot_idx: int,
    new_symbol: str,
    *,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
) -> WordForm:
    old_slot = form.slots[slot_idx]
    old_fv = _fast_fv(old_slot.symbol)
    new_fv = _fast_fv(new_symbol)
    new_slots = list(form.slots)
    new_slots[slot_idx] = _clone_slot_symbol(old_slot, new_symbol)

    # Fast-path: _syllabify_domain depends on vowels solely via (syllabic, long) and on
    # non-nucleus consonants solely via cluster (sonority_rank, is_medial_segment).
    has_adj_c = (
        (slot_idx > 0 and _fast_fv(form.slots[slot_idx - 1].symbol)["syllabic"] != "+")
        or (slot_idx + 1 < len(form.slots) and _fast_fv(form.slots[slot_idx + 1].symbol)["syllabic"] != "+")
    )
    sonority_or_medial_changed = (
        old_fv["syllabic"] != "+"
        and (
            sonority_rank(old_slot.symbol) != sonority_rank(new_symbol)
            or grammar.is_medial_segment(old_slot.symbol) != grammar.is_medial_segment(new_symbol)
        )
    )
    can_keep_syls = (
        bool(form.syllables)
        and old_fv["syllabic"] == new_fv["syllabic"]
        and old_fv["long"] == new_fv["long"]
        and not (has_adj_c and sonority_or_medial_changed)
    )
    if can_keep_syls:
        return _clone_form(form, slots=tuple(new_slots))
    updated = _clone_form(form, slots=tuple(new_slots), syllables=())
    return syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)


def _substitute_tone_in_form(
    form: WordForm,
    tone_idx: int,
    new_chao: str,
    *,
    chao_to_cat: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
) -> WordForm:
    old_t = form.tones[tone_idx]
    new_cat = chao_to_cat.get(new_chao, old_t.tone_category)
    new_targets = chao_to_targets(new_chao, max_targets=prosody_cfg.max_targets_per_tbu)
    new_tones = list(form.tones)
    new_tones[tone_idx] = old_t.model_copy(
        update={
            "surface_chao": new_chao,
            "tone_category": new_cat,
            "targets": new_targets,
        }
    )
    updated = form.model_copy(update={"tones": tuple(new_tones)})
    if updated.syllables:
        return updated
    return syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)


def _build_candidate_form_tokens(
    template_form: WordForm,
    slot_replacements: Mapping[int, str | None],
    tone_replacements: Mapping[int, str],
    *,
    grammar: SyllabificationGrammar | None = None,
    stress_system: StressSystem = "penultimate",
) -> tuple[str, ...] | None:
    """Serialize a counterfactual ``WordForm`` into valid CLDF tokens (omitting ``None`` slots)."""
    # Build modified form cleanly and serialize so Chao tone placement matches CLDF exact order.
    kept_map: dict[int, str] = {}
    new_slots: list[SegSlot] = []
    for idx, s in enumerate(template_form.slots):
        rep = slot_replacements.get(idx, s.symbol)
        if rep is None:
            continue
        kept_map[idx] = s.slot_id
        new_slots.append(s.model_copy(update={"symbol": rep}) if rep != s.symbol else s)
    if not new_slots:
        return None
    kept_ids = set(kept_map.values())
    kept_morph_ids = {s.morph_id for s in new_slots}
    new_morphs = tuple(m for m in template_form.morphs if m.morph_id in kept_morph_ids)

    kept_old_indices = sorted(kept_map)
    new_boundaries: list[BoundarySlot] = []
    seen_after: set[int] = set()
    for b in sorted(template_form.boundaries, key=lambda x: x.after_slot_index):
        left_count = sum(1 for old_i in kept_old_indices if old_i <= b.after_slot_index)
        right_count = len(new_slots) - left_count
        if left_count == 0 or right_count == 0:
            continue
        new_after = left_count - 1
        if 0 <= new_after < len(new_slots) - 1 and new_after not in seen_after:
            seen_after.add(new_after)
            new_boundaries.append(
                b.model_copy(
                    update={
                        "after_slot_index": new_after,
                        "left_morph_id": new_slots[new_after].morph_id,
                        "right_morph_id": new_slots[new_after + 1].morph_id,
                    }
                )
            )

    new_tones: list[ToneAuto] = []
    for t_idx, t in enumerate(template_form.tones):
        if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id not in kept_ids:
            continue
        if t_idx in tone_replacements:
            new_tones.append(t.model_copy(update={"surface_chao": tone_replacements[t_idx]}))
        else:
            new_tones.append(t)

    cand_form = template_form.model_copy(
        update={
            "slots": tuple(new_slots),
            "morphs": new_morphs,
            "boundaries": tuple(new_boundaries),
            "tones": tuple(new_tones),
            "syllables": (),
        }
    )
    cand_form = syllabify_word(
        cand_form,
        grammar=grammar,
        stress_system=stress_system,
    )
    toks = cand_form.serialize_tokens()
    if not toks:
        return None
    try:
        return tuple(validate_cldf_segment_token(tok) for tok in toks)
    except ValueError:
        return None


def _check_binary_root_affix_tie(
    *,
    node_id: str,
    proto_form: ProtoFormTruth,
    cognate_forms_by_leaf: Mapping[str, Sequence[WordForm]],
    engine: _CascadeEngine,
    regime: EvaluationRegime,
    view: EvaluationView,
) -> tuple[bool, tuple[tuple[str, ...], ...]]:
    """Detect binary-node peripheral ``-``-bounded affix cladistic ties."""
    node = engine.node_map[node_id]
    if len(node.children_ids) != 2:
        return False, ()
    c1, c2 = node.children_ids

    def _peripheral_affixes(form: WordForm) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return (prefix_tokens_incl_dash, suffix_tokens_incl_dash) for peripheral ``-`` affixes."""
        toks = form.serialize_tokens()
        pref: tuple[str, ...] = ()
        suff: tuple[str, ...] = ()
        morph_roles = {m.morph_id: m.role for m in form.morphs}
        slices = form.compute_morpheme_slices()
        if len(slices) >= 2:
            first_mid, f_s, f_e, _ = slices[0]
            if morph_roles.get(first_mid) is MorphRole.PREFIX and f_e < len(toks) and toks[f_e] == "-":
                pref = toks[f_s - 1 : f_e + 1]
            last_mid, l_s, l_e, _ = slices[-1]
            if morph_roles.get(last_mid) is MorphRole.SUFFIX and l_s >= 2 and toks[l_s - 2] == "-":
                suff = toks[l_s - 2 : l_e]
        return pref, suff

    def _clade_affix_summary(
        leaf_ids: Sequence[str],
    ) -> tuple[bool, bool, bool, bool, bool, list[tuple[str, ...]], list[tuple[str, ...]]]:
        """Return (has_cog, all_have_pref, none_have_pref, all_have_suff, none_have_suff, prefs, suffs)."""
        n_cog_leaves = 0
        n_pref_leaves = 0
        n_suff_leaves = 0
        prefs: list[tuple[str, ...]] = []
        suffs: list[tuple[str, ...]] = []
        for lid in leaf_ids:
            forms = cognate_forms_by_leaf.get(lid, ())
            if not forms:
                continue
            n_cog_leaves += 1
            leaf_has_pref = False
            leaf_has_suff = False
            for f in forms:
                p_tok, s_tok = _peripheral_affixes(f)
                if p_tok:
                    leaf_has_pref = True
                    prefs.append(p_tok)
                if s_tok:
                    leaf_has_suff = True
                    suffs.append(s_tok)
            if leaf_has_pref:
                n_pref_leaves += 1
            if leaf_has_suff:
                n_suff_leaves += 1
        has_cog = n_cog_leaves > 0
        all_have_pref = has_cog and (n_pref_leaves == n_cog_leaves)
        none_have_pref = has_cog and (n_pref_leaves == 0)
        all_have_suff = has_cog and (n_suff_leaves == n_cog_leaves)
        none_have_suff = has_cog and (n_suff_leaves == 0)
        return has_cog, all_have_pref, none_have_pref, all_have_suff, none_have_suff, prefs, suffs

    h1, all_p1, no_p1, all_s1, no_s1, prefs1, suffs1 = _clade_affix_summary(engine.desc_leaves[c1])
    h2, all_p2, no_p2, all_s2, no_s2, prefs2, suffs2 = _clade_affix_summary(engine.desc_leaves[c2])
    if not (h1 and h2):
        return False, ()

    # In outgroup-aware regimes, inspect outgroup polarity separately for prefix and suffix.
    outgroup_resolves_prefix = False
    outgroup_resolves_suffix = False
    if regime is not EvaluationRegime.BLIND_SUBTREE_ONLY and node_id != engine.phylogeny.root_id:
        desc_set = set(engine.desc_leaves[node_id])
        out_leaves = [lid for lid in engine.phylogeny.leaf_ids if lid not in desc_set]
        o_has, o_all_p, o_no_p, o_all_s, o_no_s, _, _ = _clade_affix_summary(out_leaves)
        if o_has:
            # Outgroups break a prefix/suffix tie only when consistent (all affixed or all bare on that side).
            outgroup_resolves_prefix = o_all_p or o_no_p
            outgroup_resolves_suffix = o_all_s or o_no_s

    proto_toks = proto_form.tokens
    # Inspect morpheme_slices roles/positions explicitly so opposite-side affixes never strip the root.
    first_slice = proto_form.morpheme_slices[0] if len(proto_form.morpheme_slices) >= 2 else None
    last_slice = proto_form.morpheme_slices[-1] if len(proto_form.morpheme_slices) >= 2 else None
    proto_has_prefix = (
        first_slice is not None
        and first_slice.role is MorphRole.PREFIX
        and first_slice.end_index < len(proto_toks)
        and proto_toks[first_slice.end_index] == "-"
    )
    proto_has_suffix = (
        last_slice is not None
        and last_slice.role is MorphRole.SUFFIX
        and last_slice.start_index >= 2
        and proto_toks[last_slice.start_index - 2] == "-"
    )
    alternatives: list[tuple[str, ...]] = []

    # Case A: one clade consistently has a peripheral prefix and the sister clade has no prefix.
    if (all_p1 and no_p2) or (all_p2 and no_p1):
        if not outgroup_resolves_prefix:
            if proto_has_prefix:
                assert first_slice is not None
                bare_cand = proto_toks[first_slice.end_index + 1 :]
                if bare_cand:
                    alternatives.append(bare_cand)
            else:
                aff_tok = (prefs1 or prefs2)[0]
                alternatives.append(aff_tok + proto_toks)

    # Case B: one clade consistently has a peripheral suffix and the sister clade has no suffix.
    if (all_s1 and no_s2) or (all_s2 and no_s1):
        if not outgroup_resolves_suffix:
            if proto_has_suffix:
                assert last_slice is not None
                bare_cand = proto_toks[: last_slice.start_index - 2]
                if bare_cand:
                    alternatives.append(bare_cand)
            else:
                aff_tok = (suffs1 or suffs2)[0]
                alternatives.append(proto_toks + aff_tok)

    # Validate alternatives.
    valid_alts: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = {proto_toks}
    for alt in alternatives:
        if not alt:
            continue
        proj_alt = _project_tokens(alt, view)
        if not proj_alt:
            continue
        try:
            clean = tuple(validate_cldf_segment_token(t) for t in alt)
        except ValueError:
            continue
        if clean not in seen:
            seen.add(clean)
            valid_alts.append(clean)

    return bool(valid_alts), tuple(valid_alts)


def _check_ledger_separability(
    *,
    slot_idx: int,
    slot_symbol: str,
    fiber_candidates: Sequence[str],
    zero_reflex_trigger_count: int,
    descendant_branches: set[str],
    branch_rules_list: Sequence[ChronologicalRuleTruth],
    node_forms_tokens: Sequence[tuple[str, ...]],
    sigma_u: frozenset[str] = frozenset(),
) -> tuple[bool | None, bool | None, bool]:
    """Compute ``(split_ledger_separable, natural_predicate_separable, complementary_grouping_ambiguity)``."""
    if zero_reflex_trigger_count > 0:
        return False, False, False

    non_gap_fiber = [c for c in fiber_candidates if c != "Ø"]
    if len(non_gap_fiber) <= 1:
        return True, True, False

    # Inspect descendant ledger rules targeting slot_symbol or fiber candidates.
    fiber_set = set(non_gap_fiber)
    relevant_rules = [
        r
        for r in branch_rules_list
        if r.branch_id in descendant_branches
        and (
            (not r.target_predicate or _fast_fv(slot_symbol).matches(r.target_predicate))
            or any(
                not r.target_predicate or _fast_fv(c).matches(r.target_predicate)
                for c in fiber_set
            )
        )
    ]

    natural_sep: bool | None = True
    conditioned_rules: list[ChronologicalRuleTruth] = []
    for r in relevant_rules:
        if r.left_context_predicate or r.right_context_predicate or r.syllable_position != "any":
            conditioned_rules.append(r)
        if not r.target_predicate and "{" in r.dsl_projection:
            natural_sep = False

    # Check genuine complementary distribution relative to a conditioned rule's environment
    # (instead of sparse exact token bigrams that falsely flag unconditioned mergers).
    complementary = False
    if conditioned_rules:
        def _matches_cond_env(
            segs: Sequence[str],
            pos_i: int,
            rule_t: ChronologicalRuleTruth,
        ) -> bool:
            n_s = len(segs)
            left_s = segs[pos_i - 1] if pos_i > 0 else None
            right_s = segs[pos_i + 1] if pos_i + 1 < n_s else None
            spos = rule_t.syllable_position
            if spos == "word_initial" and pos_i != 0:
                return False
            if spos == "word_final" and pos_i != n_s - 1:
                return False
            if spos == "intervocalic" and (
                left_s is None
                or right_s is None
                or _fast_fv(left_s)["syllabic"] != "+"
                or _fast_fv(right_s)["syllabic"] != "+"
            ):
                return False
            if rule_t.left_context_predicate and (
                left_s is None or not _fast_fv(left_s).matches(rule_t.left_context_predicate)
            ):
                return False
            if rule_t.right_context_predicate and (
                right_s is None or not _fast_fv(right_s).matches(rule_t.right_context_predicate)
            ):
                return False
            return True

        seg_words = [
            [t for t in toks if not is_boundary_token(t) and not is_chao_tone_token(t)]
            for toks in node_forms_tokens
        ]
        for cr in conditioned_rules:
            env_flags: dict[str, set[bool]] = defaultdict(set)
            for segs in seg_words:
                for pos_i, sym in enumerate(segs):
                    if sym in fiber_set:
                        env_flags[sym].add(_matches_cond_env(segs, pos_i, cr))
            true_flags = env_flags.get(slot_symbol, set())
            if len(true_flags) == 1:
                for other in non_gap_fiber:
                    if other == slot_symbol:
                        continue
                    other_flags = env_flags.get(other, set())
                    if len(other_flags) == 1 and true_flags != other_flags:
                        complementary = True
                        break
            if complementary:
                break

    sigma_u_with_true = sigma_u | {slot_symbol}
    in_sigma_u = [c for c in non_gap_fiber if c in sigma_u_with_true]
    split_sep = (not complementary) and (len(in_sigma_u) <= 1)
    return split_sep, natural_sep, complementary


def _build_nonboundary_to_slot_map(
    proto_form: ProtoFormTruth,
    template_form: WordForm,
) -> list[tuple[Literal["seg", "tone"], int]]:
    """Map each non-boundary token of ``proto_form.tokens`` to ``('seg', slot_idx)`` or ``('tone', tone_idx)``."""
    mapping: list[tuple[Literal["seg", "tone"], int]] = []
    seg_cursor = 0
    tone_cursor = 0
    for tok in proto_form.tokens:
        if is_boundary_token(tok):
            continue
        if is_chao_tone_token(tok):
            if tone_cursor < len(template_form.tones):
                mapping.append(("tone", tone_cursor))
                tone_cursor += 1
        else:
            if seg_cursor < len(template_form.slots):
                mapping.append(("seg", seg_cursor))
                seg_cursor += 1
    return mapping


def _compute_level_i_for_cognacy(
    *,
    regimes_to_eval: Sequence[EvaluationRegime],
    node_id: str,
    concept_id: str,
    proto_form: ProtoFormTruth,
    template_form: WordForm,
    level_0: Level0LexicalAssessment,
    fitch_opt_by_regime: Mapping[EvaluationRegime, frozenset[str]],
    cognate_forms_by_leaf: Mapping[str, Sequence[WordForm]],
    proto_by_node_concept: Mapping[tuple[str, str], ProtoFormTruth],
    template_by_node_concept: Mapping[tuple[str, str], WordForm],
    sigma_u: frozenset[str],
    sigma_u_tones: frozenset[str],
    cand_consonants_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    cand_vowels_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    cand_tones_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    node_tone_map: Mapping[str, str],
    node_inventories: Mapping[str, PhonemeInventory],
    proto_lexicons: ProtoLexiconTruthFile,
    node_forms_tokens: Sequence[tuple[str, ...]],
    branch_rules_list: Sequence[ChronologicalRuleTruth],
    events_by_concept: Mapping[str, Sequence[SimulationEventTruth]],
    engine: _CascadeEngine,
    config: SimulationConfig,
) -> dict[tuple[EvaluationRegime, EvaluationView], tuple[LevelIFormReplayResult, ViewValidityRecord]]:
    """Run Level I counterfactual replay for one cognacy view across ``regimes_to_eval``."""
    desc_leaves = engine.desc_leaves[node_id]
    desc_leaf_set = set(desc_leaves)
    desc_cognate_leaves = [lid for lid in desc_leaves if lid in cognate_forms_by_leaf]
    outgroup_cognate_leaves = [
        lid
        for lid in engine.phylogeny.leaf_ids
        if lid not in desc_leaf_set and lid in cognate_forms_by_leaf
    ]
    desc_branches = engine.descendant_branches(node_id)
    k_max = int(config.oracle.k_max_alternatives)
    max_z_subset = int(config.oracle.max_zero_reflex_subset)
    true_etymon_cldf = _sanitize_cldf_id(proto_form.etymon_id)

    chao_to_cat: dict[str, str] = {}
    for cat, chao in sorted(node_tone_map.items()):
        chao_to_cat.setdefault(chao, cat)

    node_stress = engine.node_stress_systems.get(node_id, config.prosody_tone.stress_system)
    node_grammar = engine.node_grammars.get(node_id, engine.grammar)
    node_prosody_cfg = (
        config.prosody_tone
        if node_stress == config.prosody_tone.stress_system
        else config.prosody_tone.model_copy(update={"stress_system": node_stress})
    )

    # 1. Baseline regular replay on all descendant cognate leaves (once!).
    true_leaf_forms: dict[str, WordForm] = {}
    true_leaf_tokens: dict[str, tuple[str, ...]] = {}
    surviving_orig_by_leaf: dict[str, set[int]] = {}
    any_noise_mismatch = False
    all_noise_mismatch = bool(desc_cognate_leaves)
    all_cryptic_loans = bool(desc_cognate_leaves)

    for lid in desc_cognate_leaves:
        rf = engine.replay_path(node_id, lid, template_form)
        true_leaf_forms[lid] = rf
        rtoks = rf.serialize_tokens()
        true_leaf_tokens[lid] = rtoks
        surviving_orig_by_leaf[lid] = _slot_orig_indices(rf)

        obs_forms = cognate_forms_by_leaf[lid]
        if not all(f.is_loan for f in obs_forms):
            all_cryptic_loans = False
        matches_any_obs = any(f.serialize_tokens() == rtoks for f in obs_forms)
        if matches_any_obs:
            all_noise_mismatch = False
        else:
            if any(f.has_noise for f in obs_forms):
                any_noise_mismatch = True
            else:
                all_noise_mismatch = False

    # Check noise events on descendant branches for this concept if all mismatch.
    if not any_noise_mismatch and all_noise_mismatch:
        for ev in events_by_concept.get(concept_id, ()):
            if ev.event_kind == "noise" and ev.branch_id in desc_branches:
                any_noise_mismatch = True
                break

    # Identify zero-segmental-reflex slots Z_seg(w_u).
    n_seg_slots = len(template_form.slots)
    z_seg_indices: list[int] = []
    if desc_cognate_leaves:
        for s_idx in range(n_seg_slots):
            if all(s_idx not in surviving_orig_by_leaf[lid] for lid in desc_cognate_leaves):
                z_seg_indices.append(s_idx)

    # 2. Detect lost-trigger secondary splits: does removing/altering z in Z_seg change surviving slot j?
    triggered_by: dict[int, set[int]] = defaultdict(set)  # surviving_j -> set of z
    triggers_of: dict[int, set[int]] = defaultdict(set)  # z -> set of surviving_j

    if desc_cognate_leaves and z_seg_indices:
        full_cons = cand_consonants_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]
        full_vows = cand_vowels_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]

        for z_idx in z_seg_indices:
            z_sym = template_form.slots[z_idx].symbol
            z_is_v = _fast_fv(z_sym)["syllabic"] == "+"
            alt_forms: list[WordForm] = []
            omitted = _omit_slot_from_form(
                template_form,
                z_idx,
                prosody_cfg=node_prosody_cfg,
                grammar=node_grammar,
            )
            if omitted is not None:
                alt_forms.append(omitted)

            probe_pool = full_vows if z_is_v else full_cons
            probes = [p for p in ("a", "u", "t", "n", "k") if p in probe_pool and p != z_sym]
            for p in probe_pool:
                if p != z_sym and p not in probes:
                    probes.append(p)
                if len(probes) >= 3:
                    break
            for p in probes[:3]:
                alt_forms.append(
                    _substitute_slot_in_form(
                        template_form,
                        z_idx,
                        p,
                        prosody_cfg=node_prosody_cfg,
                        grammar=node_grammar,
                    )
                )

            for alt_f in alt_forms:
                for lid in desc_cognate_leaves:
                    rf_alt = engine.replay_path(node_id, lid, alt_f)
                    rf_true = true_leaf_forms[lid]
                    for j_idx in range(n_seg_slots):
                        if j_idx in z_seg_indices:
                            continue
                        if _slot_reflex_for_orig(rf_alt, j_idx) != _slot_reflex_for_orig(rf_true, j_idx):
                            triggered_by[j_idx].add(z_idx)
                            triggers_of[z_idx].add(j_idx)

    # 3. Precompute valid outgroup ancestors usable for outgroup-aware filtering.
    usable_outgroups: list[tuple[str, str, WordForm, tuple[str, ...]]] = []
    if node_id != engine.phylogeny.root_id and outgroup_cognate_leaves:
        for l_out in outgroup_cognate_leaves:
            anc = engine.lca(node_id, l_out)
            a_proto = proto_by_node_concept.get((anc, concept_id))
            a_tmpl = template_by_node_concept.get((anc, concept_id))
            if a_proto is None or a_tmpl is None:
                continue
            if _sanitize_cldf_id(a_proto.etymon_id) != true_etymon_cldf:
                continue
            chain_ok = True
            curr = node_id
            while curr != anc:
                p_cur = proto_by_node_concept.get((curr, concept_id))
                if p_cur is None or _sanitize_cldf_id(p_cur.etymon_id) != true_etymon_cldf:
                    chain_ok = False
                    break
                edge = engine.incoming_edge[curr]
                curr = edge.parent_id
            if not chain_ok:
                continue
            a_to_u = engine.replay_path(anc, node_id, a_tmpl).serialize_tokens()
            if a_to_u != proto_form.tokens:
                continue
            a_to_out = engine.replay_path(anc, l_out, a_tmpl).serialize_tokens()
            usable_outgroups.append((anc, l_out, a_tmpl, a_to_out))

    # Helper to test if candidate WordForm at node_id is consistent with usable outgroups for a given view.
    # Tests single-slot segmental substitutions, single-slot omissions ('Ø'), single-slot tone
    # substitutions, and joint (j, z) edits at anc = LCA(node_id, l_out) (B11).
    outgroup_by_anc: dict[str, list[tuple[str, WordForm, tuple[str, ...]]]] | None = None
    outgroup_reachable: dict[tuple[str, EvaluationView], set[tuple[str, ...]]] = {}

    def _ensure_outgroup_reachable() -> None:
        nonlocal outgroup_by_anc
        if outgroup_by_anc is not None:
            return
        by_anc: dict[str, list[tuple[str, WordForm, tuple[str, ...]]]] = defaultdict(list)
        for anc, l_out, a_tmpl, a_to_out in usable_outgroups:
            by_anc[anc].append((l_out, a_tmpl, a_to_out))
        outgroup_by_anc = by_anc

        all_cons = cand_consonants_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]
        all_vows = cand_vowels_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]
        all_tones = cand_tones_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]

        for anc, group in by_anc.items():
            a_tmpl = group[0][1]
            anc_stress = engine.node_stress_systems.get(anc, config.prosody_tone.stress_system)
            anc_grammar = engine.node_grammars.get(anc, engine.grammar)
            anc_prosody_cfg = (
                config.prosody_tone
                if anc_stress == config.prosody_tone.stress_system
                else config.prosody_tone.model_copy(update={"stress_system": anc_stress})
            )
            anc_tmap = _pick_node_tone_map(anc, node_inventories, proto_lexicons)
            anc_chao_to_cat: dict[str, str] = {}
            for cat, chao in sorted(anc_tmap.items()):
                anc_chao_to_cat.setdefault(chao, cat)

            out_allowed: list[frozenset[str] | None] = []
            for l_out, _, a_to_out in group:
                pm = engine.path_seg_mutators(anc, l_out)
                out_allowed.append((pm | frozenset(a_to_out)) if pm is not None else None)
            out_proj_by_view = {
                v: [_project_tokens(a_to_out, v) for _, _, a_to_out in group]
                for v in _ALL_VIEWS
            }
            for v in _ALL_VIEWS:
                outgroup_reachable[(anc, v)] = set()

            def _record_anc_candidate(a_cand: WordForm) -> None:
                alive_views = list(_ALL_VIEWS)
                for g_i, (l_out, _, _) in enumerate(group):
                    out_raw = _fast_serialize_tokens(engine.replay_path(anc, l_out, a_cand))
                    alive_views = [
                        v
                        for v in alive_views
                        if _project_tokens(out_raw, v) == out_proj_by_view[v][g_i]
                    ]
                    if not alive_views:
                        return
                u_raw = _fast_serialize_tokens(engine.replay_path(anc, node_id, a_cand))
                for v in alive_views:
                    outgroup_reachable[(anc, v)].add(_project_tokens(u_raw, v))

            # Unmodified a_tmpl is always a valid witness for all views.
            base_u = _fast_serialize_tokens(engine.replay_path(anc, node_id, a_tmpl))
            for v in _ALL_VIEWS:
                outgroup_reachable[(anc, v)].add(_project_tokens(base_u, v))

            # (a) Single-slot segmental substitutions on a_tmpl.slots.
            for a_idx, a_slot in enumerate(a_tmpl.slots):
                pool = all_vows if _fast_fv(a_slot.symbol)["syllabic"] == "+" else all_cons
                for c_sym in pool:
                    if c_sym == a_slot.symbol:
                        continue
                    if any(oa is not None and c_sym not in oa for oa in out_allowed):
                        continue
                    a_cand = _substitute_slot_in_form(
                        a_tmpl,
                        a_idx,
                        c_sym,
                        prosody_cfg=anc_prosody_cfg,
                        grammar=anc_grammar,
                    )
                    _record_anc_candidate(a_cand)

            # (b) Single-slot omissions ('Ø') on a_tmpl.slots (for pan-clade deletions).
            for a_idx in range(len(a_tmpl.slots)):
                a_omit = _omit_slot_from_form(
                    a_tmpl,
                    a_idx,
                    prosody_cfg=anc_prosody_cfg,
                    grammar=anc_grammar,
                )
                if a_omit is not None:
                    _record_anc_candidate(a_omit)

            # (c) Single-slot tone substitutions on a_tmpl.tones (for pan-clade tone mergers).
            for t_idx, tone in enumerate(a_tmpl.tones):
                if tone.surface_chao is None:
                    continue
                for t_chao in all_tones:
                    if t_chao == tone.surface_chao:
                        continue
                    a_tcand = _substitute_tone_in_form(
                        a_tmpl,
                        t_idx,
                        t_chao,
                        chao_to_cat=anc_chao_to_cat,
                        prosody_cfg=anc_prosody_cfg,
                        grammar=anc_grammar,
                    )
                    _record_anc_candidate(a_tcand)

            # (d) Joint (a_j, a_z) edits at anc when lost-trigger secondary splits occur.
            if triggered_by and max_z_subset >= 1:
                a_out_surv = [
                    _slot_orig_indices(engine.replay_path(anc, l_out, a_tmpl))
                    for l_out, _, _ in group
                ]
                a_z_indices = [
                    a_i
                    for a_i in range(len(a_tmpl.slots))
                    if all(a_i not in surv for surv in a_out_surv)
                ]
                if a_z_indices:
                    a_true_u = engine.replay_path(anc, node_id, a_tmpl)
                    a_true_outs = [engine.replay_path(anc, l_out, a_tmpl) for l_out, _, _ in group]
                    a_trig_by: dict[int, set[int]] = defaultdict(set)
                    for az in a_z_indices:
                        az_omit = _omit_slot_from_form(
                            a_tmpl,
                            az,
                            prosody_cfg=anc_prosody_cfg,
                            grammar=anc_grammar,
                        )
                        if az_omit is None:
                            continue
                        alt_u = engine.replay_path(anc, node_id, az_omit)
                        alt_outs = [engine.replay_path(anc, l_out, az_omit) for l_out, _, _ in group]
                        for aj in range(len(a_tmpl.slots)):
                            if aj in a_z_indices:
                                continue
                            if _slot_reflex_for_orig(alt_u, aj) != _slot_reflex_for_orig(a_true_u, aj) or any(
                                _slot_reflex_for_orig(ao, aj) != _slot_reflex_for_orig(to, aj)
                                for ao, to in zip(alt_outs, a_true_outs, strict=True)
                            ):
                                a_trig_by[aj].add(az)
                    a_trig_z = sorted({z for zs in a_trig_by.values() for z in zs})[:max_z_subset]
                    for aj, az_set in sorted(a_trig_by.items()):
                        aj_sym = a_tmpl.slots[aj].symbol
                        aj_pool = all_vows if _fast_fv(aj_sym)["syllabic"] == "+" else all_cons
                        aj_cands = [
                            c
                            for c in aj_pool
                            if c != aj_sym and not any(oa is not None and c not in oa for oa in out_allowed)
                        ]
                        for az in sorted(az_set):
                            if az not in a_trig_z:
                                continue
                            az_sym = a_tmpl.slots[az].symbol
                            az_pool = all_vows if _fast_fv(az_sym)["syllabic"] == "+" else all_cons
                            az_cands: list[str | None] = [None] + [
                                c for c in az_pool if c != az_sym
                            ][:_MAX_JOINT_Z_CANDIDATES]
                            for az_rep in az_cands:
                                for aj_rep in aj_cands:
                                    wf1 = _substitute_slot_in_form(
                                        a_tmpl,
                                        aj,
                                        aj_rep,
                                        prosody_cfg=anc_prosody_cfg,
                                        grammar=anc_grammar,
                                    )
                                    if az_rep is None:
                                        a_jcand = _omit_slot_from_form(
                                            wf1,
                                            az,
                                            prosody_cfg=anc_prosody_cfg,
                                            grammar=anc_grammar,
                                        )
                                        if a_jcand is None:
                                            continue
                                    else:
                                        a_jcand = _substitute_slot_in_form(
                                            wf1,
                                            az,
                                            az_rep,
                                            prosody_cfg=anc_prosody_cfg,
                                            grammar=anc_grammar,
                                        )
                                    _record_anc_candidate(a_jcand)

    def _is_outgroup_consistent(cand_wf: WordForm, view: EvaluationView) -> bool:
        if not usable_outgroups:
            return True
        cand_raw = cand_wf.serialize_tokens()
        if cand_raw == proto_form.tokens:
            return True
        _ensure_outgroup_reachable()
        assert outgroup_by_anc is not None
        cand_proj = _project_tokens(cand_raw, view)
        return all(cand_proj in outgroup_reachable[(anc, view)] for anc in outgroup_by_anc)

    # 4. Run single-slot counterfactuals ONCE over the union Sigma_cand(BLIND_WITH_OUTGROUPS),
    # recording leaf outputs so every (regime, view) filters in O(1)!
    all_cons_union = cand_consonants_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]
    all_vows_union = cand_vowels_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]
    all_tones_union = cand_tones_by_regime[EvaluationRegime.BLIND_WITH_OUTGROUPS]

    seg_counterfactuals: list[
        tuple[int, str, WordForm, dict[str, tuple[str, ...]]]
    ] = []
    allowed_cands_inter: set[str] | None = None
    if desc_cognate_leaves:
        leaf_mut_lens: dict[str, int] = {}
        for lid in desc_cognate_leaves:
            pm = engine.path_seg_mutators(node_id, lid)
            if pm is None:
                leaf_mut_lens[lid] = 10000
            else:
                leaf_mut_lens[lid] = len(pm)
                leaf_allowed = set(pm) | set(true_leaf_tokens[lid])
                if allowed_cands_inter is None:
                    allowed_cands_inter = leaf_allowed
                else:
                    allowed_cands_inter &= leaf_allowed
        ordered_cog_leaves = sorted(desc_cognate_leaves, key=lambda lid: (leaf_mut_lens[lid], lid))

        true_leaf_seg = {
            lid: _project_tokens(toks, EvaluationView.SEGMENTAL_ONLY)
            for lid, toks in true_leaf_tokens.items()
        }
        true_leaf_bs = {
            lid: _project_tokens(toks, EvaluationView.BOUNDARY_STRIPPED_RELABEL)
            for lid, toks in true_leaf_tokens.items()
        }
        for s_idx, slot in enumerate(template_form.slots):
            is_v = _fast_fv(slot.symbol)["syllabic"] == "+"
            pool = all_vows_union if is_v else all_cons_union
            cands = list(dict.fromkeys([slot.symbol] + list(pool)))
            for c_sym in cands:
                if c_sym == slot.symbol:
                    c_wf = template_form
                    leaf_outs = true_leaf_tokens
                    seg_counterfactuals.append((s_idx, c_sym, c_wf, leaf_outs))
                    continue
                if allowed_cands_inter is not None and c_sym not in allowed_cands_inter:
                    continue
                c_wf = _substitute_slot_in_form(
                    template_form,
                    s_idx,
                    c_sym,
                    prosody_cfg=node_prosody_cfg,
                    grammar=node_grammar,
                )
                leaf_outs = {}
                possible_any_view = True
                for lid in ordered_cog_leaves:
                    out_toks = _fast_serialize_tokens(engine.replay_path(node_id, lid, c_wf))
                    leaf_outs[lid] = out_toks
                    if (
                        out_toks != true_leaf_tokens[lid]
                        and _project_tokens(out_toks, EvaluationView.SEGMENTAL_ONLY) != true_leaf_seg[lid]
                        and _project_tokens(out_toks, EvaluationView.BOUNDARY_STRIPPED_RELABEL) != true_leaf_bs[lid]
                    ):
                        possible_any_view = False
                        break
                if possible_any_view:
                    seg_counterfactuals.append((s_idx, c_sym, c_wf, leaf_outs))

            if s_idx in z_seg_indices:
                omitted_wf = _omit_slot_from_form(
                    template_form,
                    s_idx,
                    prosody_cfg=node_prosody_cfg,
                    grammar=node_grammar,
                )
                if omitted_wf is not None:
                    leaf_outs = {
                        lid: engine.replay_path(node_id, lid, omitted_wf).serialize_tokens()
                        for lid in desc_cognate_leaves
                    }
                    seg_counterfactuals.append((s_idx, "Ø", omitted_wf, leaf_outs))

    tone_counterfactuals: list[
        tuple[int, str, WordForm, dict[str, tuple[str, ...]]]
    ] = []
    if desc_cognate_leaves and template_form.tones:
        for t_idx, tone in enumerate(template_form.tones):
            if tone.surface_chao is None:
                continue
            t_cands = list(dict.fromkeys([tone.surface_chao] + list(all_tones_union)))
            for t_chao in t_cands:
                if t_chao == tone.surface_chao:
                    c_wf = template_form
                    leaf_outs = true_leaf_tokens
                    tone_counterfactuals.append((t_idx, t_chao, c_wf, leaf_outs))
                else:
                    c_wf = _substitute_tone_in_form(
                        template_form,
                        t_idx,
                        t_chao,
                        chao_to_cat=chao_to_cat,
                        prosody_cfg=node_prosody_cfg,
                        grammar=node_grammar,
                    )
                    leaf_outs = {}
                    possible_tone_view = True
                    for lid in desc_cognate_leaves:
                        out_toks = engine.replay_path(node_id, lid, c_wf).serialize_tokens()
                        leaf_outs[lid] = out_toks
                        if (
                            out_toks != true_leaf_tokens[lid]
                            and _project_tokens(out_toks, EvaluationView.BOUNDARY_STRIPPED_RELABEL)
                            != true_leaf_bs[lid]
                        ):
                            possible_tone_view = False
                            break
                    if possible_tone_view:
                        tone_counterfactuals.append((t_idx, t_chao, c_wf, leaf_outs))

    # 5. Joint counterfactuals for lost-trigger secondary splits (j, z) and multi-slot Z_seg subsets (S23).
    joint_counterfactuals: list[
        tuple[dict[int, str | None], WordForm, dict[str, tuple[str, ...]]]
    ] = []
    if desc_cognate_leaves and triggered_by and max_z_subset >= 1:
        # Filter z_seg_indices by triggered_by BEFORE truncating to max_zero_reflex_subset!
        triggered_z_list = sorted({z for zset in triggered_by.values() for z in zset})
        z_subset_list = triggered_z_list[:max_z_subset]
        for j_idx, trig_z_set in sorted(triggered_by.items()):
            j_sym = template_form.slots[j_idx].symbol
            j_pool = all_vows_union if _fast_fv(j_sym)["syllabic"] == "+" else all_cons_union
            j_cands = [
                c
                for c in j_pool
                if c != j_sym and (allowed_cands_inter is None or c in allowed_cands_inter)
            ]
            active_z_for_j = [z for z in sorted(trig_z_set) if z in z_subset_list]
            for z_idx in active_z_for_j:
                z_sym = template_form.slots[z_idx].symbol
                z_pool = all_vows_union if _fast_fv(z_sym)["syllabic"] == "+" else all_cons_union
                other_z = [c for c in z_pool if c != z_sym]
                # Keep full pool for typical inventories (<= 16), otherwise cap cleanly.
                z_cap = max(_MAX_JOINT_Z_CANDIDATES, 16)
                z_cands: list[str | None] = [None] + other_z[:z_cap]
                for z_rep in z_cands:
                    for j_rep in j_cands:
                        wf1 = _substitute_slot_in_form(
                            template_form,
                            j_idx,
                            j_rep,
                            prosody_cfg=node_prosody_cfg,
                            grammar=node_grammar,
                        )
                        if z_rep is None:
                            wf_joint = _omit_slot_from_form(
                                wf1,
                                z_idx,
                                prosody_cfg=node_prosody_cfg,
                                grammar=node_grammar,
                            )
                            if wf_joint is None:
                                continue
                        else:
                            wf_joint = _substitute_slot_in_form(
                                wf1,
                                z_idx,
                                z_rep,
                                prosody_cfg=node_prosody_cfg,
                                grammar=node_grammar,
                            )
                        leaf_outs = {
                            lid: _fast_serialize_tokens(engine.replay_path(node_id, lid, wf_joint))
                            for lid in desc_cognate_leaves
                        }
                        joint_counterfactuals.append(({j_idx: j_rep, z_idx: z_rep}, wf_joint, leaf_outs))

            # Multi-slot Z_seg omissions up to max_z_subset when multiple triggers affected j_idx.
            if len(active_z_for_j) >= 2:
                for r_len in range(2, min(len(active_z_for_j), max_z_subset) + 1):
                    for z_combo in itertools.combinations(active_z_for_j, r_len):
                        for j_rep in j_cands:
                            wf_cur: WordForm | None = _substitute_slot_in_form(
                                template_form,
                                j_idx,
                                j_rep,
                                prosody_cfg=node_prosody_cfg,
                                grammar=node_grammar,
                            )
                            for z_rem in sorted(z_combo, reverse=True):
                                if wf_cur is None:
                                    break
                                wf_cur = _omit_slot_from_form(
                                    wf_cur,
                                    z_rem,
                                    prosody_cfg=node_prosody_cfg,
                                    grammar=node_grammar,
                                )
                            if wf_cur is None:
                                continue
                            reps_dict: dict[int, str | None] = {j_idx: j_rep}
                            for z_rem in z_combo:
                                reps_dict[z_rem] = None
                            leaf_outs = {
                                lid: _fast_serialize_tokens(engine.replay_path(node_id, lid, wf_cur))
                                for lid in desc_cognate_leaves
                            }
                            joint_counterfactuals.append((reps_dict, wf_cur, leaf_outs))

    # Precompute non-boundary token map for slot_results indexing.
    nb_map = _build_nonboundary_to_slot_map(proto_form, template_form)

    # 6. Evaluate each requested (regime, view) slice!
    results: dict[tuple[EvaluationRegime, EvaluationView], tuple[LevelIFormReplayResult, ViewValidityRecord]] = {}

    for regime in regimes_to_eval:
        use_outgroups = regime is not EvaluationRegime.BLIND_SUBTREE_ONLY
        cons_reg = frozenset(cand_consonants_by_regime[regime])
        vows_reg = frozenset(cand_vowels_by_regime[regime])
        tones_reg = frozenset(cand_tones_by_regime[regime])
        sigma_reg = cons_reg | vows_reg

        active_fitch_opt = fitch_opt_by_regime[regime]
        num_comp_regime = len(active_fitch_opt)
        in_opt_regime = true_etymon_cldf in active_fitch_opt
        etymon_tied_regime = not (num_comp_regime == 1 and in_opt_regime)
        etymon_homoplasy_regime = (
            level_0.parallel_semantic_shift_homoplasy
            if regime is EvaluationRegime.BLIND_SUBTREE_ONLY
            else (level_0.parallel_semantic_shift_homoplasy and etymon_tied_regime)
        )

        for view in _ALL_VIEWS:
            cand_inv_size = len(sigma_reg) + (
                len(tones_reg)
                if (view is not EvaluationView.SEGMENTAL_ONLY and tones_reg)
                else 0
            )
            cand_inv_size = max(1, cand_inv_size)

            # Check binary-root peripheral affix tie for this (regime, view).
            has_affix_tie, affix_tie_alts = _check_binary_root_affix_tie(
                node_id=node_id,
                proto_form=proto_form,
                cognate_forms_by_leaf=cognate_forms_by_leaf,
                engine=engine,
                regime=regime,
                view=view,
            )

            # Handle unattested cognate subtree.
            if not desc_cognate_leaves:
                slot_res_list: list[LevelISlotReplayResult] = []
                slot_out_idx = 0
                for kind, idx in nb_map:
                    if kind == "tone" and view is EvaluationView.SEGMENTAL_ONLY:
                        continue
                    tok = (
                        template_form.slots[idx].symbol
                        if kind == "seg"
                        else (template_form.tones[idx].surface_chao or "³³")
                    )
                    slot_res_list.append(
                        LevelISlotReplayResult(
                            slot_index=slot_out_idx,
                            true_token=tok,
                            fiber_size=1,
                            fiber_candidates=(tok,),
                            zero_reflex_trigger_count=0,
                            failure_mode=IdentifiabilityFailureMode.UNATTESTED_COGNATE,
                        )
                    )
                    slot_out_idx += 1

                unattested_alts: list[tuple[str, ...]] = []
                seen_ua: set[tuple[str, ...]] = {proto_form.tokens}
                for lid in desc_leaves:
                    for lf in cognate_forms_by_leaf.get(lid, ()):
                        lt = lf.serialize_tokens()
                        if lt not in seen_ua and len(unattested_alts) < k_max:
                            seen_ua.add(lt)
                            unattested_alts.append(lt)

                form_res = LevelIFormReplayResult(
                    view=view,
                    regime=regime,
                    candidate_inventory_size=cand_inv_size,
                    exact_fiber_size=max(2, len(unattested_alts) + 1),
                    consistent_tie_upper_bound=0.0,
                    bayes_tie_expectation=0.0,
                    slot_results=tuple(slot_res_list),
                    dominant_failure_modes=(IdentifiabilityFailureMode.UNATTESTED_COGNATE,),
                    recommended_validity=TargetValidity.UNDERDETERMINED,
                    validity_note="No descendant cognate leaves attest this etymon in subtree.",
                )
                val_rec = ViewValidityRecord(
                    regime=regime,
                    view=view,
                    validity=TargetValidity.UNDERDETERMINED,
                    note="UNATTESTED_COGNATE: no descendant cognate leaves attest this proto-form.",
                    tie_alternatives=tuple(unattested_alts[:k_max]),
                )
                results[(regime, view)] = (form_res, val_rec)
                continue

            # Filter precomputed counterfactuals for this (regime, view).
            target_proj_by_leaf = {
                lid: _project_tokens(true_leaf_tokens[lid], view)
                for lid in desc_cognate_leaves
            }

            seg_fiber: dict[int, list[str]] = defaultdict(list)
            seg_alt_forms: dict[int, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)

            for s_idx, c_sym, c_wf, leaf_outs in seg_counterfactuals:
                true_sym = template_form.slots[s_idx].symbol
                if c_sym != true_sym and c_sym != "Ø" and c_sym not in sigma_reg:
                    continue
                if all(_project_tokens(leaf_outs[lid], view) == target_proj_by_leaf[lid] for lid in desc_cognate_leaves):
                    if use_outgroups and not _is_outgroup_consistent(c_wf, view):
                        continue
                    if c_sym not in seg_fiber[s_idx]:
                        seg_fiber[s_idx].append(c_sym)
                    if c_sym != true_sym:
                        rep = None if c_sym == "Ø" else c_sym
                        alt_toks = _build_candidate_form_tokens(
                            template_form,
                            {s_idx: rep},
                            {},
                            grammar=node_grammar,
                            stress_system=node_prosody_cfg.stress_system,
                        )
                        if alt_toks is not None and alt_toks != proto_form.tokens:
                            seg_alt_forms[s_idx].append((c_sym, alt_toks))

            tone_fiber: dict[int, list[str]] = defaultdict(list)
            tone_alt_forms: dict[int, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
            if view is not EvaluationView.SEGMENTAL_ONLY:
                for t_idx, t_chao, c_wf, leaf_outs in tone_counterfactuals:
                    true_chao = template_form.tones[t_idx].surface_chao
                    if t_chao != true_chao and t_chao not in tones_reg:
                        continue
                    if all(_project_tokens(leaf_outs[lid], view) == target_proj_by_leaf[lid] for lid in desc_cognate_leaves):
                        if use_outgroups and not _is_outgroup_consistent(c_wf, view):
                            continue
                        if t_chao not in tone_fiber[t_idx]:
                            tone_fiber[t_idx].append(t_chao)
                        if t_chao != true_chao:
                            alt_toks = _build_candidate_form_tokens(
                                template_form,
                                {},
                                {t_idx: t_chao},
                                grammar=node_grammar,
                                stress_system=node_prosody_cfg.stress_system,
                            )
                            if alt_toks is not None and alt_toks != proto_form.tokens:
                                tone_alt_forms[t_idx].append((t_chao, alt_toks))

            # Filter joint counterfactuals for lost-trigger secondary splits.
            joint_matches: list[tuple[dict[int, str | None], tuple[str, ...]]] = []
            joint_slot_cands: dict[int, set[str]] = defaultdict(set)
            for reps, wf_joint, leaf_outs in joint_counterfactuals:
                if any(rep is not None and rep not in sigma_reg for rep in reps.values()):
                    continue
                if all(_project_tokens(leaf_outs[lid], view) == target_proj_by_leaf[lid] for lid in desc_cognate_leaves):
                    if use_outgroups and not _is_outgroup_consistent(wf_joint, view):
                        continue
                    alt_toks = _build_candidate_form_tokens(
                        template_form,
                        reps,
                        {},
                        grammar=node_grammar,
                        stress_system=node_prosody_cfg.stress_system,
                    )
                    if alt_toks is not None and alt_toks != proto_form.tokens:
                        joint_matches.append((reps, alt_toks))
                        for idx_k, rep_v in reps.items():
                            joint_slot_cands[idx_k].add("Ø" if rep_v is None else rep_v)

            # Assemble slot_results & classify slot-level failure modes.
            slot_results: list[LevelISlotReplayResult] = []
            form_failure_modes: list[IdentifiabilityFailureMode] = []
            all_tie_alternatives: list[tuple[str, ...]] = []
            seen_alts: set[tuple[str, ...]] = {proto_form.tokens}

            slot_out_idx = 0
            joint_slots = set(joint_slot_cands.keys())
            non_joint_prod = 1
            relabel_injective_on_sigma_u = True

            for kind, idx in nb_map:
                if kind == "tone":
                    if view is EvaluationView.SEGMENTAL_ONLY:
                        continue
                    true_chao = template_form.tones[idx].surface_chao or "³³"
                    cands = tone_fiber.get(idx) or [true_chao]
                    if true_chao not in cands:
                        cands = [true_chao] + list(cands)
                    cands_sorted = tuple([true_chao] + sorted(c for c in cands if c != true_chao))
                    f_size = len(cands_sorted)
                    non_joint_prod = min(10**6, non_joint_prod * f_size)
                    sigma_u_tones_with_true = sigma_u_tones | {true_chao}
                    tone_cands_in_sigma_u = [c for c in cands_sorted if c in sigma_u_tones_with_true]
                    if f_size >= 2:
                        if len(tone_cands_in_sigma_u) >= 2:
                            f_mode = IdentifiabilityFailureMode.PAN_CLADE_MERGER
                            relabel_injective_on_sigma_u = False
                        else:
                            # Bijective/unmerged tone contour shift: relabel-identifiable in BOUNDARY_STRIPPED_RELABEL (S27).
                            f_mode = IdentifiabilityFailureMode.IDENTIFIABLE_UP_TO_RELABEL
                        if f_mode not in form_failure_modes:
                            form_failure_modes.append(f_mode)
                        for _, alt_toks in tone_alt_forms.get(idx, ()):
                            if alt_toks not in seen_alts:
                                seen_alts.add(alt_toks)
                                all_tie_alternatives.append(alt_toks)
                    else:
                        f_mode = IdentifiabilityFailureMode.IDENTIFIABLE

                    slot_results.append(
                        LevelISlotReplayResult(
                            slot_index=slot_out_idx,
                            true_token=true_chao,
                            fiber_size=f_size,
                            fiber_candidates=cands_sorted,
                            zero_reflex_trigger_count=0,
                            failure_mode=f_mode,
                            split_ledger_separable=(len(tone_cands_in_sigma_u) <= 1),
                            natural_predicate_separable=True,
                            complementary_grouping_ambiguity=False,
                        )
                    )
                    slot_out_idx += 1
                    continue

                # Segmental slot
                true_sym = template_form.slots[idx].symbol
                base_cands = seg_fiber.get(idx) or [true_sym]
                merged_cands = set(base_cands) | joint_slot_cands.get(idx, set())
                merged_cands.add(true_sym)
                cands_sorted = tuple([true_sym] + sorted(c for c in merged_cands if c != true_sym))
                f_size = len(cands_sorted)
                if idx not in joint_slots:
                    non_joint_prod = min(10**6, non_joint_prod * f_size)

                z_trig_count = len(triggered_by.get(idx, ())) + len(triggers_of.get(idx, ()))
                split_sep, nat_sep, comp_ambig = _check_ledger_separability(
                    slot_idx=idx,
                    slot_symbol=true_sym,
                    fiber_candidates=cands_sorted,
                    zero_reflex_trigger_count=z_trig_count,
                    descendant_branches=desc_branches,
                    branch_rules_list=branch_rules_list,
                    node_forms_tokens=node_forms_tokens,
                    sigma_u=sigma_u,
                )

                sigma_u_with_true = sigma_u | {true_sym}
                cands_in_sigma_u = [c for c in cands_sorted if c in sigma_u_with_true]
                if "Ø" in cands_sorted:
                    relabel_injective_on_sigma_u = False
                    if z_trig_count > 0:
                        f_mode = IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST
                    else:
                        f_mode = IdentifiabilityFailureMode.PAN_CLADE_DELETION
                elif z_trig_count > 0 and f_size >= 2:
                    relabel_injective_on_sigma_u = False
                    f_mode = IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST
                elif f_size >= 2:
                    if comp_ambig:
                        relabel_injective_on_sigma_u = False
                        f_mode = IdentifiabilityFailureMode.COMPLEMENTARY_GROUPING_AMBIGUITY
                    elif len(cands_in_sigma_u) >= 2:
                        relabel_injective_on_sigma_u = False
                        f_mode = IdentifiabilityFailureMode.PAN_CLADE_MERGER
                    else:
                        f_mode = IdentifiabilityFailureMode.IDENTIFIABLE_UP_TO_RELABEL
                else:
                    f_mode = IdentifiabilityFailureMode.IDENTIFIABLE

                if f_mode is not IdentifiabilityFailureMode.IDENTIFIABLE and f_mode not in form_failure_modes:
                    form_failure_modes.append(f_mode)

                for _, alt_toks in seg_alt_forms.get(idx, ()):
                    if alt_toks not in seen_alts:
                        seen_alts.add(alt_toks)
                        all_tie_alternatives.append(alt_toks)

                slot_results.append(
                    LevelISlotReplayResult(
                        slot_index=slot_out_idx,
                        true_token=true_sym,
                        fiber_size=f_size,
                        fiber_candidates=cands_sorted,
                        zero_reflex_trigger_count=z_trig_count,
                        failure_mode=f_mode,
                        split_ledger_separable=split_sep,
                        natural_predicate_separable=nat_sep,
                        complementary_grouping_ambiguity=comp_ambig,
                    )
                )
                slot_out_idx += 1

            # Count ONLY distinct jointly valid counterfactual assignments on joint_slots (S23),
            # never invalid Cartesian products like (u, Ø) on *kuti > kyt!
            if joint_slots:
                ordered_js = sorted(joint_slots)
                true_assign = tuple(template_form.slots[i].symbol for i in ordered_js)
                valid_joint_assigns: set[tuple[str, ...]] = {true_assign}
                for pos_k, s_i in enumerate(ordered_js):
                    for c_sym in seg_fiber.get(s_i, ()):
                        tup = list(true_assign)
                        tup[pos_k] = c_sym
                        valid_joint_assigns.add(tuple(tup))
                for reps, alt_toks in joint_matches:
                    if alt_toks not in seen_alts:
                        seen_alts.add(alt_toks)
                        all_tie_alternatives.append(alt_toks)
                    tup_j = tuple(
                        ("Ø" if reps[i] is None else reps[i])
                        if i in reps
                        else template_form.slots[i].symbol
                        for i in ordered_js
                    )
                    valid_joint_assigns.add(tup_j)
                exact_fiber_prod = min(10**6, non_joint_prod * len(valid_joint_assigns))
            else:
                exact_fiber_prod = non_joint_prod

            # Incorporate binary-root peripheral affix cladistic ties.
            if has_affix_tie:
                exact_fiber_prod = min(10**6, max(2, exact_fiber_prod * (1 + len(affix_tie_alts))))
                relabel_injective_on_sigma_u = False
                if IdentifiabilityFailureMode.COMPLEMENTARY_GROUPING_AMBIGUITY not in form_failure_modes:
                    if not form_failure_modes:
                        form_failure_modes.append(IdentifiabilityFailureMode.COMPLEMENTARY_GROUPING_AMBIGUITY)
                for alt_toks in affix_tie_alts:
                    if alt_toks not in seen_alts:
                        seen_alts.add(alt_toks)
                        all_tie_alternatives.append(alt_toks)

            # Incorporate noise / cryptic loan / Level 0 etymon tie flags.
            if all_noise_mismatch and any_noise_mismatch:
                relabel_injective_on_sigma_u = False
                if IdentifiabilityFailureMode.NOISE_CORRUPTION not in form_failure_modes:
                    form_failure_modes.append(IdentifiabilityFailureMode.NOISE_CORRUPTION)
            if all_cryptic_loans:
                relabel_injective_on_sigma_u = False
                if IdentifiabilityFailureMode.CRYPTIC_LOAN_MASKING not in form_failure_modes:
                    form_failure_modes.append(IdentifiabilityFailureMode.CRYPTIC_LOAN_MASKING)
            if etymon_tied_regime:
                relabel_injective_on_sigma_u = False
                if IdentifiabilityFailureMode.LEXICAL_ETYMON_TIE not in form_failure_modes:
                    form_failure_modes.append(IdentifiabilityFailureMode.LEXICAL_ETYMON_TIE)
                # Reflect competing etymons in exact_fiber_size (S23)!
                if in_opt_regime and num_comp_regime >= 2:
                    exact_fiber_prod = min(10**6, exact_fiber_prod * num_comp_regime)
                else:
                    exact_fiber_prod = min(10**6, max(2, exact_fiber_prod * max(2, num_comp_regime + 1)))
            if etymon_homoplasy_regime:
                relabel_injective_on_sigma_u = False
                if IdentifiabilityFailureMode.PARALLEL_SEMANTIC_SHIFT_HOMOPLASY not in form_failure_modes:
                    form_failure_modes.append(IdentifiabilityFailureMode.PARALLEL_SEMANTIC_SHIFT_HOMOPLASY)

            # Ensure tie_alternatives has observed competing leaf tokens if lexical etymon tie had no phon alternatives.
            if etymon_tied_regime and not all_tie_alternatives:
                for lid in desc_leaves:
                    for lf in cognate_forms_by_leaf.get(lid, ()):
                        lt = lf.serialize_tokens()
                        if lt not in seen_alts:
                            seen_alts.add(lt)
                            all_tie_alternatives.append(lt)
                            break

            # Determine recommended_validity and dominant_failure_modes.
            if not form_failure_modes:
                form_failure_modes = [IdentifiabilityFailureMode.IDENTIFIABLE]

            is_only_relabel = (
                form_failure_modes == [IdentifiabilityFailureMode.IDENTIFIABLE_UP_TO_RELABEL]
                and relabel_injective_on_sigma_u
                and not has_affix_tie
                and not etymon_tied_regime
                and not etymon_homoplasy_regime
                and not (all_noise_mismatch and any_noise_mismatch)
                and not all_cryptic_loans
            )

            if form_failure_modes == [IdentifiabilityFailureMode.IDENTIFIABLE]:
                rec_validity = TargetValidity.VALIDATED
                note = None
            elif is_only_relabel and view is EvaluationView.BOUNDARY_STRIPPED_RELABEL:
                rec_validity = TargetValidity.VALIDATED
                note = "Identifiable up to injective relabeling on proto-inventory under boundary-stripped view."
            else:
                rec_validity = TargetValidity.UNDERDETERMINED
                note = "Underdetermined due to: " + ", ".join(m.value for m in form_failure_modes)

            def _alt_sort_key(alt: tuple[str, ...]) -> tuple[int, str]:
                return (abs(len(alt) - len(proto_form.tokens)), " ".join(alt))

            sorted_alts = tuple(sorted(all_tie_alternatives, key=_alt_sort_key)[:k_max])
            if rec_validity is TargetValidity.VALIDATED:
                sorted_alts = ()

            if etymon_tied_regime and not in_opt_regime:
                bayes_exp = 0.0
                upper_bound = 0.0
            else:
                bayes_exp = 1.0 / float(exact_fiber_prod)
                upper_bound = min(1.0, float(k_max) / float(exact_fiber_prod))
                if etymon_tied_regime and num_comp_regime >= 2:
                    upper_bound = min(upper_bound, 1.0 / float(num_comp_regime))
                if rec_validity is TargetValidity.VALIDATED:
                    upper_bound = 1.0

            form_res = LevelIFormReplayResult(
                view=view,
                regime=regime,
                candidate_inventory_size=cand_inv_size,
                exact_fiber_size=exact_fiber_prod,
                consistent_tie_upper_bound=upper_bound,
                bayes_tie_expectation=bayes_exp,
                slot_results=tuple(slot_results),
                dominant_failure_modes=tuple(form_failure_modes),
                recommended_validity=rec_validity,
                validity_note=note,
            )
            val_rec = ViewValidityRecord(
                regime=regime,
                view=view,
                validity=rec_validity,
                note=note,
                tie_alternatives=sorted_alts,
            )
            results[(regime, view)] = (form_res, val_rec)

    return results


def _compute_level_i_for_node_concept(
    *,
    node_id: str,
    concept_id: str,
    proto_form: ProtoFormTruth,
    template_form: WordForm,
    level_0: Level0LexicalAssessment,
    subtree_fitch_opt: frozenset[str],
    outgroup_fitch_opt: frozenset[str],
    oracle_fitch_opt: frozenset[str],
    cognate_forms_by_leaf: Mapping[str, Sequence[WordForm]],
    oracle_cognate_forms_by_leaf: Mapping[str, Sequence[WordForm]],
    proto_by_node_concept: Mapping[tuple[str, str], ProtoFormTruth],
    template_by_node_concept: Mapping[tuple[str, str], WordForm],
    sigma_u: frozenset[str],
    sigma_u_tones: frozenset[str],
    cand_consonants_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    cand_vowels_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    cand_tones_by_regime: Mapping[EvaluationRegime, tuple[str, ...]],
    node_tone_map: Mapping[str, str],
    node_inventories: Mapping[str, PhonemeInventory],
    proto_lexicons: ProtoLexiconTruthFile,
    node_forms_tokens: Sequence[tuple[str, ...]],
    branch_rules_list: Sequence[ChronologicalRuleTruth],
    events_by_concept: Mapping[str, Sequence[SimulationEventTruth]],
    engine: _CascadeEngine,
    config: SimulationConfig,
) -> dict[tuple[EvaluationRegime, EvaluationView], tuple[LevelIFormReplayResult, ViewValidityRecord]]:
    """Run Level I counterfactual replay across all 9 ``(EvaluationRegime, EvaluationView)`` slices."""
    blind_regimes = (
        EvaluationRegime.BLIND_SUBTREE_ONLY,
        EvaluationRegime.BLIND_WITH_OUTGROUPS,
    )
    results = _compute_level_i_for_cognacy(
        regimes_to_eval=blind_regimes,
        node_id=node_id,
        concept_id=concept_id,
        proto_form=proto_form,
        template_form=template_form,
        level_0=level_0,
        fitch_opt_by_regime={
            EvaluationRegime.BLIND_SUBTREE_ONLY: subtree_fitch_opt,
            EvaluationRegime.BLIND_WITH_OUTGROUPS: outgroup_fitch_opt,
        },
        cognate_forms_by_leaf=cognate_forms_by_leaf,
        proto_by_node_concept=proto_by_node_concept,
        template_by_node_concept=template_by_node_concept,
        sigma_u=sigma_u,
        sigma_u_tones=sigma_u_tones,
        cand_consonants_by_regime=cand_consonants_by_regime,
        cand_vowels_by_regime=cand_vowels_by_regime,
        cand_tones_by_regime=cand_tones_by_regime,
        node_tone_map=node_tone_map,
        node_inventories=node_inventories,
        proto_lexicons=proto_lexicons,
        node_forms_tokens=node_forms_tokens,
        branch_rules_list=branch_rules_list,
        events_by_concept=events_by_concept,
        engine=engine,
        config=config,
    )

    # Reuse BLIND_WITH_OUTGROUPS in O(1) when oracle cognacy & Fitch optima are identical!
    if oracle_cognate_forms_by_leaf == cognate_forms_by_leaf and oracle_fitch_opt == outgroup_fitch_opt:
        for view in _ALL_VIEWS:
            base_l1, base_val = results[(EvaluationRegime.BLIND_WITH_OUTGROUPS, view)]
            results[(EvaluationRegime.ORACLE_COGNACY, view)] = (
                base_l1.model_copy(update={"regime": EvaluationRegime.ORACLE_COGNACY}),
                base_val.model_copy(update={"regime": EvaluationRegime.ORACLE_COGNACY}),
            )
    else:
        oracle_res = _compute_level_i_for_cognacy(
            regimes_to_eval=(EvaluationRegime.ORACLE_COGNACY,),
            node_id=node_id,
            concept_id=concept_id,
            proto_form=proto_form,
            template_form=template_form,
            level_0=level_0,
            fitch_opt_by_regime={EvaluationRegime.ORACLE_COGNACY: oracle_fitch_opt},
            cognate_forms_by_leaf=oracle_cognate_forms_by_leaf,
            proto_by_node_concept=proto_by_node_concept,
            template_by_node_concept=template_by_node_concept,
            sigma_u=sigma_u,
            sigma_u_tones=sigma_u_tones,
            cand_consonants_by_regime=cand_consonants_by_regime,
            cand_vowels_by_regime=cand_vowels_by_regime,
            cand_tones_by_regime=cand_tones_by_regime,
            node_tone_map=node_tone_map,
            node_inventories=node_inventories,
            proto_lexicons=proto_lexicons,
            node_forms_tokens=node_forms_tokens,
            branch_rules_list=branch_rules_list,
            events_by_concept=events_by_concept,
            engine=engine,
            config=config,
        )
        results.update(oracle_res)

    return results


# ---------------------------------------------------------------------------
# Level II: Zero-LingPy Progressive MSA, Sankoff, LOO-CTMC, Hoenigswald, B-Cubed
# ---------------------------------------------------------------------------


def _cached_token_distance(
    tok_a: str,
    tok_b: str,
    cache: dict[tuple[str, str], float],
) -> float:
    if tok_a == tok_b:
        return 0.0
    if tok_a == _GAP_TOKEN or tok_b == _GAP_TOKEN:
        return _MSA_GAP_COST
    key = (tok_a, tok_b) if tok_a <= tok_b else (tok_b, tok_a)
    d = cache.get(key)
    if d is None:
        d = float(token_distance(tok_a, tok_b))
        cache[key] = d
    return d


def _progressive_msa_along_tree(
    root_node: str,
    leaf_seqs: Mapping[str, Sequence[tuple[str, ...]]],
    engine: _CascadeEngine,
    dist_cache: dict[tuple[str, str], float],
) -> tuple[list[dict[str, tuple[str, ...]]], int]:
    """Phylogeny-guided progressive MSA returning per-column ``{leaf_id: tuple_of_tokens}``.

    Handles leaf synonymy cleanly by aligning each leaf's multiple cognate forms
    internally first, then merging profiles bottom-up along ``engine.phylogeny``.
    """
    # Build per-node aligned rows: {node_id: (row_labels, rows)} where row_labels has leaf_id.
    def _build(vid: str) -> tuple[list[str], list[list[str]]]:
        node = engine.node_map[vid]
        if node.is_leaf:
            forms = leaf_seqs.get(vid, ())
            if not forms:
                return [], []
            if len(forms) == 1:
                return [vid], [list(forms[0])]
            # Align synonyms at same leaf.
            rows = [list(forms[0])]
            prof = [Counter({tok: 1}) for tok in forms[0]]
            for extra in forms[1:]:
                prof_e = [Counter({tok: 1}) for tok in extra]
                # Align rows + [extra] via pairwise DP against consensus.
                rows = _align_row_blocks(rows, [list(extra)], prof, prof_e, dist_cache)
                prof = _rows_to_profile(rows)
            return [vid] * len(rows), rows

        child_blocks: list[tuple[list[str], list[list[str]]]] = []
        for cid in node.children_ids:
            lbls, rws = _build(cid)
            if rws:
                child_blocks.append((lbls, rws))
        if not child_blocks:
            return [], []
        if len(child_blocks) == 1:
            return child_blocks[0]

        lbls, rows = child_blocks[0]
        for nxt_lbls, nxt_rows in child_blocks[1:]:
            p1 = _rows_to_profile(rows)
            p2 = _rows_to_profile(nxt_rows)
            rows = _align_row_blocks(rows, nxt_rows, p1, p2, dist_cache)
            lbls = lbls + nxt_lbls
        return lbls, rows

    labels, aligned_rows = _build(root_node)
    if not aligned_rows:
        return [], 0
    n_cols = len(aligned_rows[0])
    cols: list[dict[str, tuple[str, ...]]] = []
    for col_i in range(n_cols):
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for lbl, row in zip(labels, aligned_rows, strict=True):
            by_leaf[lbl].append(row[col_i])
        cols.append({lid: tuple(dict.fromkeys(vals)) for lid, vals in by_leaf.items()})
    return cols, n_cols


def _rows_to_profile(rows: Sequence[Sequence[str]]) -> list[Counter[str]]:
    if not rows:
        return []
    n_cols = len(rows[0])
    return [Counter(row[c] for row in rows) for c in range(n_cols)]


def _align_row_blocks(
    rows_a: list[list[str]],
    rows_b: list[list[str]],
    prof_a: list[Counter[str]],
    prof_b: list[Counter[str]],
    dist_cache: dict[tuple[str, str], float],
) -> list[list[str]]:
    """Align two MSA row blocks via profile-profile Needleman-Wunsch DP."""
    la = len(prof_a)
    lb = len(prof_b)
    n_a = len(rows_a)
    n_b = len(rows_b)
    if la == 0:
        return [[_GAP_TOKEN] * lb for _ in range(n_a)] + [list(r) for r in rows_b]
    if lb == 0:
        return [list(r) for r in rows_a] + [[_GAP_TOKEN] * la for _ in range(n_b)]

    inv_n_ab = 1.0 / float(n_a * n_b)
    gap_a_costs = [
        sum(cnt * _MSA_GAP_COST for tok, cnt in ca.items() if tok != _GAP_TOKEN) / float(n_a)
        for ca in prof_a
    ]
    gap_b_costs = [
        sum(cnt * _MSA_GAP_COST for tok, cnt in cb.items() if tok != _GAP_TOKEN) / float(n_b)
        for cb in prof_b
    ]

    dp = np.zeros((la + 1, lb + 1), dtype=np.float64)
    bp = np.zeros((la + 1, lb + 1), dtype=np.int8)
    for i in range(1, la + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_a_costs[i - 1]
        bp[i, 0] = 1
    for j in range(1, lb + 1):
        dp[0, j] = dp[0, j - 1] + gap_b_costs[j - 1]
        bp[0, j] = 2

    for i in range(1, la + 1):
        ca = prof_a[i - 1]
        ga = gap_a_costs[i - 1]
        for j in range(1, lb + 1):
            cb = prof_b[j - 1]
            sub = 0.0
            for t1, c1 in ca.items():
                for t2, c2 in cb.items():
                    if t1 != t2:
                        sub += c1 * c2 * _cached_token_distance(t1, t2, dist_cache)
            c_diag = dp[i - 1, j - 1] + sub * inv_n_ab
            c_up = dp[i - 1, j] + ga
            c_left = dp[i, j - 1] + gap_b_costs[j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                dp[i, j] = c_diag
                bp[i, j] = 0
            elif c_up <= c_left:
                dp[i, j] = c_up
                bp[i, j] = 1
            else:
                dp[i, j] = c_left
                bp[i, j] = 2

    ops: list[int] = []
    i, j = la, lb
    while i > 0 or j > 0:
        move = int(bp[i, j])
        if i > 0 and j > 0 and move == 0:
            ops.append(0)
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            ops.append(1)
            i -= 1
        else:
            ops.append(2)
            j -= 1
    ops.reverse()

    out_a: list[list[str]] = [[] for _ in range(n_a)]
    out_b: list[list[str]] = [[] for _ in range(n_b)]
    ia = 0
    ib = 0
    for op in ops:
        if op == 0:
            for r in range(n_a):
                out_a[r].append(rows_a[r][ia])
            for r in range(n_b):
                out_b[r].append(rows_b[r][ib])
            ia += 1
            ib += 1
        elif op == 1:
            for r in range(n_a):
                out_a[r].append(rows_a[r][ia])
            for r in range(n_b):
                out_b[r].append(_GAP_TOKEN)
            ia += 1
        else:
            for r in range(n_a):
                out_a[r].append(_GAP_TOKEN)
            for r in range(n_b):
                out_b[r].append(rows_b[r][ib])
            ib += 1
    return out_a + out_b


def _normalized_edit_distance(a: Sequence[str], b: Sequence[str]) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    denom = max(la, lb, 1)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return float(prev[lb]) / float(denom)


def _sankoff_column_all_nodes(
    col_obs: Mapping[str, tuple[str, ...]],
    root_node: str,
    engine: _CascadeEngine,
) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    """Run exact two-pass unit-cost Sankoff parsimony on one MSA column, returning MAP state & tie sets."""
    # O(1) exact shortcut when every observed leaf shares the same single token:
    # that token achieves cost 0 at every node while every other state has cost >= 1.
    obs_tokens: set[str] = set()
    for toks in col_obs.values():
        obs_tokens.update(toks)
    if len(obs_tokens) <= 1:
        only = next(iter(obs_tokens), _GAP_TOKEN)
        nodes_in_sub = _subtree_node_ids(root_node, engine)
        return {nid: only for nid in nodes_in_sub}, {nid: frozenset({only}) for nid in nodes_in_sub}

    skey = (root_node, tuple(sorted(col_obs.items())))
    cached = engine._sankoff_cache.get(skey)
    if cached is not None:
        return cached

    alphabet = sorted(obs_tokens | {_GAP_TOKEN})
    idx_of = {s: i for i, s in enumerate(alphabet)}
    k = len(alphabet)
    big = 10**6

    # Leaf frequency tie-breaker (deterministic).
    freq = Counter(tok for toks in col_obs.values() for tok in toks)

    down: dict[str, np.ndarray] = {}
    down_min: dict[str, int] = {}

    def _bu(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            arr = np.full(k, big, dtype=np.int64)
            obs = col_obs.get(vid)
            if not obs:
                arr[:] = 0
            else:
                for tok in obs:
                    arr[idx_of[tok]] = 0
            down[vid] = arr
            down_min[vid] = 0
            return
        for cid in node.children_ids:
            _bu(cid)
        arr = np.zeros(k, dtype=np.int64)
        for cid in node.children_ids:
            c_arr = down[cid]
            c_m = down_min[cid] + 1
            arr += np.minimum(c_arr, c_m)
        down[vid] = arr
        down_min[vid] = int(arr.min())

    _bu(root_node)

    up: dict[str, np.ndarray] = {root_node: np.zeros(k, dtype=np.int64)}

    def _td(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            return
        for cid in node.children_ids:
            excl = up[vid].copy()
            for sib in node.children_ids:
                if sib == cid:
                    continue
                excl += np.minimum(down[sib], down_min[sib] + 1)
            best_excl = int(excl.min()) + 1
            up[cid] = np.minimum(excl, best_excl)
            _td(cid)

    _td(root_node)

    map_state: dict[str, str] = {}
    opt_sets: dict[str, frozenset[str]] = {}
    for vid, d_arr in down.items():
        tot = d_arr + up[vid]
        m_val = int(tot.min())
        best_indices = [i for i in range(k) if int(tot[i]) == m_val]
        opt_sets[vid] = frozenset(alphabet[i] for i in best_indices)
        # Deterministic tie-breaker: prefer non-gap, higher leaf frequency, then lexicographic.
        chosen_i = min(
            best_indices,
            key=lambda i: (1 if alphabet[i] == _GAP_TOKEN else 0, -freq[alphabet[i]], alphabet[i]),
        )
        map_state[vid] = alphabet[chosen_i]
    res = (map_state, opt_sets)
    engine._sankoff_cache[skey] = res
    return res


def _subtree_node_ids(root_node: str, engine: _CascadeEngine) -> tuple[str, ...]:
    cached = engine._subtree_nodes_cache.get(root_node)
    if cached is not None:
        return cached
    out: list[str] = []
    stack = [root_node]
    while stack:
        curr = stack.pop()
        out.append(curr)
        stack.extend(engine.node_map[curr].children_ids)
    res = tuple(out)
    engine._subtree_nodes_cache[root_node] = res
    return res


def _sankoff_reconstruct_form(
    *,
    node_id: str,
    cols: Sequence[Mapping[str, tuple[str, ...]]],
    regime: EvaluationRegime,
    engine: _CascadeEngine,
) -> tuple[str, ...]:
    root = engine.phylogeny.root_id if regime is not EvaluationRegime.BLIND_SUBTREE_ONLY else node_id
    pred: list[str] = []
    for col_obs in cols:
        map_state, _ = _sankoff_column_all_nodes(col_obs, root, engine)
        tok = map_state.get(node_id, _GAP_TOKEN)
        if tok != _GAP_TOKEN:
            pred.append(tok)
    return tuple(pred)


def _build_ctmc_generator(
    *,
    states: Sequence[str],
    loo_counts: Mapping[str, Counter[str]],
    dist_cache: dict[tuple[str, str], float],
) -> np.ndarray:
    """Build empirical CTMC rate generator ``Q`` over ``states`` once per concept."""
    k = len(states)
    if k == 1:
        return np.zeros((1, 1), dtype=np.float64)
    m_mat = np.zeros((k, k), dtype=np.float64)
    for i, s_from in enumerate(states):
        row_counts = loo_counts.get(s_from)
        row_sum = 0.0
        for j, s_to in enumerate(states):
            obs_c = float(row_counts.get(s_to, 0)) if row_counts is not None else 0.0
            if i == j:
                prior_c = 2.0
            else:
                d = _cached_token_distance(s_from, s_to, dist_cache)
                prior_c = 0.02 + 0.25 * math.exp(-3.0 * d)
            val = obs_c + prior_c
            m_mat[i, j] = val
            row_sum += val
        m_mat[i, :] /= max(row_sum, 1e-12)

    q_mat = m_mat.copy()
    np.fill_diagonal(q_mat, 0.0)
    np.fill_diagonal(q_mat, -q_mat.sum(axis=1))
    return q_mat


def _exponentiate_ctmc(
    q_mat: np.ndarray,
    *,
    mean_duration_ky: float,
    duration_ky: float,
) -> np.ndarray:
    """Integrate ``exp(Q * scale_t)`` via scaling-and-squaring."""
    k = q_mat.shape[0]
    if k == 1:
        return np.ones((1, 1), dtype=np.float64)
    scale_t = max(1e-4, duration_ky) / max(1e-4, mean_duration_ky)
    max_exit = float(np.max(-np.diag(q_mat))) * scale_t
    n_squarings = 4
    while (max_exit / (1 << n_squarings)) > 0.1 and n_squarings < 12:
        n_squarings += 1
    dt_step = scale_t / float(1 << n_squarings)
    p_mat = np.eye(k, dtype=np.float64) + q_mat * dt_step
    p_mat = np.clip(p_mat, 0.0, 1.0)
    p_mat /= p_mat.sum(axis=1, keepdims=True)
    for _ in range(n_squarings):
        p_mat = p_mat @ p_mat
    p_mat = np.clip(p_mat, 0.0, 1.0)
    p_mat /= p_mat.sum(axis=1, keepdims=True)
    return p_mat


def _ctmc_transition_matrix(
    *,
    states: Sequence[str],
    loo_counts: Mapping[str, Counter[str]],
    mean_duration_ky: float,
    duration_ky: float,
    dist_cache: dict[tuple[str, str], float],
) -> np.ndarray:
    """Build pure-NumPy continuous-time Markov transition matrix ``P(duration_ky)`` over ``states``."""
    q_mat = _build_ctmc_generator(states=states, loo_counts=loo_counts, dist_cache=dist_cache)
    return _exponentiate_ctmc(q_mat, mean_duration_ky=mean_duration_ky, duration_ky=duration_ky)


def _felsenstein_column_posterior(
    *,
    node_id: str,
    col_obs: Mapping[str, tuple[str, ...]],
    states: Sequence[str],
    pi_0: np.ndarray,
    branch_mats: Mapping[str, np.ndarray],
    use_outgroups: bool,
    engine: _CascadeEngine,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact two-pass Felsenstein pruning returning ``(posterior_at_node, likelihood_at_node)``."""
    k = len(states)
    idx_of = {s: i for i, s in enumerate(states)}
    root = engine.phylogeny.root_id if use_outgroups else node_id

    l_up: dict[str, np.ndarray] = {}

    def _bu(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            obs = col_obs.get(vid)
            if not obs:
                vec = np.ones(k, dtype=np.float64)
            else:
                vec = np.zeros(k, dtype=np.float64)
                for tok in obs:
                    if tok in idx_of:
                        vec[idx_of[tok]] = 1.0
                if vec.sum() == 0.0:
                    vec[:] = 1e-12
            l_up[vid] = vec
            return

        vec = np.ones(k, dtype=np.float64)
        for edge in engine.outgoing_edges[vid]:
            _bu(edge.child_id)
            p_mat = branch_mats[edge.branch_id]
            child_msg = p_mat @ l_up[edge.child_id]
            vec *= child_msg
        mx = float(vec.max())
        if mx > 0.0:
            vec /= mx
        l_up[vid] = vec

    _bu(root)

    if not use_outgroups or node_id == root:
        lik = l_up[node_id]
        post = pi_0 * lik
        s = float(post.sum())
        post = post / s if s > 0.0 else (np.ones(k, dtype=np.float64) / float(k))
        return post, lik

    l_down: dict[str, np.ndarray] = {root: pi_0.copy()}

    def _td(vid: str) -> None:
        if vid == node_id:
            return
        node = engine.node_map[vid]
        if node.is_leaf:
            return
        out_edges = engine.outgoing_edges[vid]
        child_msgs = {
            e.child_id: branch_mats[e.branch_id] @ l_up[e.child_id]
            for e in out_edges
        }
        for e in out_edges:
            cid = e.child_id
            if cid != node_id and not engine.is_ancestor(cid, node_id):
                continue
            excl = l_down[vid].copy()
            for other_e in out_edges:
                if other_e.child_id != cid:
                    excl *= child_msgs[other_e.child_id]
            down_msg = branch_mats[e.branch_id].T @ excl
            mx = float(down_msg.max())
            if mx > 0.0:
                down_msg /= mx
            l_down[cid] = down_msg
            _td(cid)

    _td(root)

    # Combined posterior at node_id: L_down * L_up; likelihood excluding prior can be approximated
    # via L_up * (L_down normalized against pi_0) for paradigm combination.
    post = l_down[node_id] * l_up[node_id]
    s = float(post.sum())
    post = post / s if s > 0.0 else (np.ones(k, dtype=np.float64) / float(k))
    return post, l_up[node_id]


def _felsenstein_column_all_nodes(
    *,
    col_obs: Mapping[str, tuple[str, ...]],
    states: Sequence[str],
    pi_0: np.ndarray,
    branch_mats: Mapping[str, np.ndarray],
    engine: _CascadeEngine,
) -> dict[str, np.ndarray]:
    """Single two-pass Felsenstein pruning from root returning exact posteriors for ALL internal nodes."""
    k = len(states)
    idx_of = {s: i for i, s in enumerate(states)}
    root = engine.phylogeny.root_id

    l_up: dict[str, np.ndarray] = {}

    def _bu(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            obs = col_obs.get(vid)
            if not obs:
                vec = np.ones(k, dtype=np.float64)
            else:
                vec = np.zeros(k, dtype=np.float64)
                for tok in obs:
                    if tok in idx_of:
                        vec[idx_of[tok]] = 1.0
                if vec.sum() == 0.0:
                    vec[:] = 1e-12
            l_up[vid] = vec
            return

        vec = np.ones(k, dtype=np.float64)
        for edge in engine.outgoing_edges[vid]:
            _bu(edge.child_id)
            child_msg = branch_mats[edge.branch_id] @ l_up[edge.child_id]
            vec *= child_msg
        mx = float(vec.max())
        if mx > 0.0:
            vec /= mx
        l_up[vid] = vec

    _bu(root)

    l_down: dict[str, np.ndarray] = {root: pi_0.copy()}

    def _td(vid: str) -> None:
        node = engine.node_map[vid]
        if node.is_leaf:
            return
        out_edges = engine.outgoing_edges[vid]
        child_msgs = {
            e.child_id: branch_mats[e.branch_id] @ l_up[e.child_id]
            for e in out_edges
        }
        for e in out_edges:
            cid = e.child_id
            if engine.node_map[cid].is_leaf:
                continue
            excl = l_down[vid].copy()
            for other_e in out_edges:
                if other_e.child_id != cid:
                    excl *= child_msgs[other_e.child_id]
            down_msg = branch_mats[e.branch_id].T @ excl
            mx = float(down_msg.max())
            if mx > 0.0:
                down_msg /= mx
            l_down[cid] = down_msg
            _td(cid)

    _td(root)

    posts: dict[str, np.ndarray] = {}
    uniform = np.ones(k, dtype=np.float64) / float(k)
    for vid, ld in l_down.items():
        post = ld * l_up[vid]
        s = float(post.sum())
        posts[vid] = (post / s) if s > 0.0 else uniform
    return posts


def _align_truth_posterior(
    true_tokens: Sequence[str],
    col_posteriors: Sequence[Mapping[str, float]],
    vocab_floor: float = 1e-4,
) -> float:
    """Compute exact DP-aligned word-level posterior ``P(true_tokens | leaves)`` over MSA columns."""
    m = len(true_tokens)
    n = len(col_posteriors)
    if m == 0 and n == 0:
        return 1.0
    if n == 0:
        return float(vocab_floor ** m)

    # Maximize sum of log posteriors aligning true_tokens (length m) to n MSA columns.
    neg_inf = -1e18
    dp = np.full((m + 1, n + 1), neg_inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        dp[i, 0] = dp[i - 1, 0] + math.log(vocab_floor)
    for j in range(1, n + 1):
        p_gap = max(vocab_floor, float(col_posteriors[j - 1].get(_GAP_TOKEN, vocab_floor)))
        dp[0, j] = dp[0, j - 1] + math.log(p_gap)

    for i in range(1, m + 1):
        tok = true_tokens[i - 1]
        for j in range(1, n + 1):
            p_match = max(vocab_floor, float(col_posteriors[j - 1].get(tok, vocab_floor)))
            p_gap = max(vocab_floor, float(col_posteriors[j - 1].get(_GAP_TOKEN, vocab_floor)))
            dp[i, j] = max(
                dp[i - 1, j - 1] + math.log(p_match),
                dp[i, j - 1] + math.log(p_gap),
                dp[i - 1, j] + math.log(vocab_floor),
            )
    return float(min(1.0, max(0.0, math.exp(dp[m, n]))))


def _align_word_to_word(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
    dist_cache: dict[tuple[str, str], float],
) -> list[tuple[str | None, str | None]]:
    la, lb = len(seq_a), len(seq_b)
    dp = np.zeros((la + 1, lb + 1), dtype=np.float64)
    bp = np.zeros((la + 1, lb + 1), dtype=np.int8)
    for i in range(1, la + 1):
        dp[i, 0] = dp[i - 1, 0] + _MSA_GAP_COST
        bp[i, 0] = 1
    for j in range(1, lb + 1):
        dp[0, j] = dp[0, j - 1] + _MSA_GAP_COST
        bp[0, j] = 2
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c0 = dp[i - 1, j - 1] + _cached_token_distance(seq_a[i - 1], seq_b[j - 1], dist_cache)
            c1 = dp[i - 1, j] + _MSA_GAP_COST
            c2 = dp[i, j - 1] + _MSA_GAP_COST
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = c0
                bp[i, j] = 0
            elif c1 <= c2:
                dp[i, j] = c1
                bp[i, j] = 1
            else:
                dp[i, j] = c2
                bp[i, j] = 2
    pairs: list[tuple[str | None, str | None]] = []
    i, j = la, lb
    while i > 0 or j > 0:
        move = int(bp[i, j])
        if i > 0 and j > 0 and move == 0:
            pairs.append((seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            pairs.append((seq_a[i - 1], None))
            i -= 1
        else:
            pairs.append((None, seq_b[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def _compute_bcubed_f1(
    *,
    concept_id: str,
    obs_leaves: Sequence[str],
    leaf_forms_by_leaf_concept: Mapping[tuple[str, str], Sequence[WordForm]],
    loan_cognacy_mode: object,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None,
) -> float:
    """Compute B-cubed F1 comparing CLDF observed cognate clustering vs. true origin clustering."""
    items: list[tuple[str, str]] = []  # (pred_cluster, gold_cluster)
    for lid in obs_leaves:
        for form in leaf_forms_by_leaf_concept.get((lid, concept_id), ()):
            rm = _root_morph(form)
            pred_cog, _ = resolve_cognate_assignment(
                form,
                rm,
                loan_cognacy_mode=loan_cognacy_mode,  # type: ignore[arg-type]
                cognate_overrides=cognate_overrides,
            )
            if form.is_loan:
                gold_cog = f"LOAN::{form.loan_event_id or form.form_id}"
            else:
                gold_cog = _sanitize_cldf_id(rm.etymon_id)
            items.append((pred_cog, gold_cog))

    n = len(items)
    if n == 0:
        return 1.0

    pred_groups: dict[str, set[int]] = defaultdict(set)
    gold_groups: dict[str, set[int]] = defaultdict(set)
    for idx, (pc, gc) in enumerate(items):
        pred_groups[pc].add(idx)
        gold_groups[gc].add(idx)

    p_sum = 0.0
    r_sum = 0.0
    for idx, (pc, gc) in enumerate(items):
        p_set = pred_groups[pc]
        g_set = gold_groups[gc]
        inter = len(p_set & g_set)
        p_sum += float(inter) / float(len(p_set))
        r_sum += float(inter) / float(len(g_set))
    p_mean = p_sum / float(n)
    r_mean = r_sum / float(n)
    if p_mean + r_mean <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, 2.0 * p_mean * r_mean / (p_mean + r_mean))))


def _compute_level_ii_all(
    *,
    records_keys: Sequence[tuple[str, str]],
    proto_by_node_concept: Mapping[tuple[str, str], ProtoFormTruth],
    leaf_forms_by_leaf_concept: Mapping[tuple[str, str], Sequence[WordForm]],
    noise_free_by_leaf_concept: Mapping[tuple[str, str], Sequence[WordForm]] | None,
    loan_free_by_leaf_concept: Mapping[tuple[str, str], Sequence[WordForm]] | None,
    cognate_by_nc_leaf: Mapping[tuple[str, str], Mapping[str, list[WordForm]]],
    oracle_cognate_by_nc_leaf: Mapping[tuple[str, str], Mapping[str, list[WordForm]]],
    engine: _CascadeEngine,
    config: SimulationConfig,
    priors: BundledPriors,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None,
) -> tuple[
    dict[tuple[str, str, EvaluationRegime, EvaluationView], LevelIIReferenceResult],
    dict[tuple[str, str, EvaluationRegime, EvaluationView], list[dict[str, float]]],
    dict[
        tuple[bool, EvaluationView],
        tuple[dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]],
    ],
    float,
]:
    """Compute all Level II metrics across all ``(node_id, concept_id, regime, view)`` slices."""
    dist_cache: dict[tuple[str, str], float] = {}
    mean_dur = float(np.mean([e.duration_ky for e in engine.phylogeny.edges])) if engine.phylogeny.edges else 1.0
    loan_mode = config.borrowing.loan_cognacy_mode

    unique_concepts = sorted({cid for _, cid in records_keys})
    unique_nodes = sorted({nid for nid, _ in records_keys})

    level_ii_results: dict[tuple[str, str, EvaluationRegime, EvaluationView], LevelIIReferenceResult] = {}
    col_post_cache: dict[tuple[str, str, EvaluationRegime, EvaluationView], list[dict[str, float]]] = {}
    msa_memo: dict[
        tuple[str, tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]],
        tuple[list[dict[str, tuple[str, ...]]], int],
    ] = {}
    w2w_memo: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[str | None, str | None]]] = {}
    nat_memo: dict[tuple[str, str], float] = {}
    bcubed_memo: dict[tuple[str, tuple[str, ...]], float] = {}
    form_toks_memo: dict[int, tuple[str, ...]] = {}

    def _get_form_toks(form: WordForm) -> tuple[str, ...]:
        fid = id(form)
        cached = form_toks_memo.get(fid)
        if cached is None:
            cached = form.serialize_tokens()
            form_toks_memo[fid] = cached
        return cached

    def _cached_msa(
        msa_root: str,
        leaf_seqs: Mapping[str, tuple[tuple[str, ...], ...]],
    ) -> tuple[list[dict[str, tuple[str, ...]]], int]:
        mkey = (msa_root, tuple(sorted(leaf_seqs.items())))
        cached = msa_memo.get(mkey)
        if cached is None:
            cached = _progressive_msa_along_tree(msa_root, leaf_seqs, engine, dist_cache)
            msa_memo[mkey] = cached
        return cached

    def _cached_w2w(
        a: Sequence[str],
        b: Sequence[str],
    ) -> list[tuple[str | None, str | None]]:
        ta = tuple(a)
        tb = tuple(b)
        wkey = (ta, tb)
        cached = w2w_memo.get(wkey)
        if cached is None:
            cached = _align_word_to_word(ta, tb, dist_cache)
            w2w_memo[wkey] = cached
        return cached

    # Detect whether any form has tones or morphological boundaries for exact O(1) view reuse.
    has_any_tone = False
    has_any_boundary = False
    for pf in proto_by_node_concept.values():
        for tok in pf.tokens:
            if not has_any_tone and is_chao_tone_token(tok):
                has_any_tone = True
            if not has_any_boundary and is_boundary_token(tok):
                has_any_boundary = True
        if has_any_tone and has_any_boundary:
            break
    if not (has_any_tone and has_any_boundary):
        for flist in leaf_forms_by_leaf_concept.values():
            for f in flist:
                for tok in _get_form_toks(f):
                    if not has_any_tone and is_chao_tone_token(tok):
                        has_any_tone = True
                    if not has_any_boundary and is_boundary_token(tok):
                        has_any_boundary = True
                if has_any_tone and has_any_boundary:
                    break
            if has_any_tone and has_any_boundary:
                break

    # Pre-group largest cognate set per concept once for blind and oracle cognacy.
    best_ety_blind_by_concept: dict[str, dict[str, list[WordForm]]] = {}
    best_ety_oracle_by_concept: dict[str, dict[str, list[WordForm]]] = {}
    for cid in unique_concepts:
        blind_groups: dict[str, dict[str, list[WordForm]]] = defaultdict(lambda: defaultdict(list))
        oracle_groups: dict[str, dict[str, list[WordForm]]] = defaultdict(lambda: defaultdict(list))
        for lid in engine.phylogeny.leaf_ids:
            for form in leaf_forms_by_leaf_concept.get((lid, cid), ()):
                rm = _root_morph(form)
                cog_id, _ = resolve_cognate_assignment(
                    form,
                    rm,
                    loan_cognacy_mode=loan_mode,
                    cognate_overrides=cognate_overrides,
                )
                blind_groups[cog_id][lid].append(form)
                if form.is_loan or rm.is_borrowed:
                    gold_cog = f"LOAN::{form.loan_event_id or form.form_id}"
                else:
                    gold_cog = _sanitize_cldf_id(rm.etymon_id)
                oracle_groups[gold_cog][lid].append(form)
        if blind_groups:
            best_b = max(blind_groups, key=lambda ek: (len(blind_groups[ek]), ek))
            best_ety_blind_by_concept[cid] = blind_groups[best_b]
        if oracle_groups:
            best_o = max(oracle_groups, key=lambda ek: (len(oracle_groups[ek]), ek))
            best_ety_oracle_by_concept[cid] = oracle_groups[best_o]

    oracle_best_matches_blind = best_ety_oracle_by_concept == best_ety_blind_by_concept
    oracle_cog_matches_blind = oracle_cognate_by_nc_leaf == cognate_by_nc_leaf

    def _build_loo_for_groups(
        best_by_concept: Mapping[str, Mapping[str, list[WordForm]]],
    ) -> dict[
        EvaluationView,
        tuple[dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]],
    ]:
        out_loo: dict[
            EvaluationView,
            tuple[dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]],
        ] = {}
        for view in _ALL_VIEWS:
            if view is EvaluationView.SEGMENTAL_ONLY and not has_any_tone:
                out_loo[view] = out_loo[EvaluationView.RAW_TOKENS]
                continue
            if view is EvaluationView.BOUNDARY_STRIPPED_RELABEL and not has_any_boundary:
                out_loo[view] = out_loo[EvaluationView.RAW_TOKENS]
                continue
            v_total_trans: dict[str, Counter[str]] = defaultdict(Counter)
            v_total_freq: Counter[str] = Counter()
            v_concept_trans: dict[str, dict[str, Counter[str]]] = {}
            v_concept_freq: dict[str, Counter[str]] = {}
            for cid in unique_concepts:
                c_trans: dict[str, Counter[str]] = defaultdict(Counter)
                c_freq: Counter[str] = Counter()
                best_map = best_by_concept.get(cid)
                if best_map:
                    attested_leaf_set = set(best_map.keys())
                    # Only count transitions on edges whose child subtree has at least one attested leaf
                    # (prevents phantom self-transitions on unattested subtrees).
                    active_edges = [
                        edge
                        for edge in engine.phylogeny.edges
                        if any(lid in attested_leaf_set for lid in engine.desc_leaves[edge.child_id])
                    ]
                    best_leaves = {
                        lid: tuple(_project_tokens(_get_form_toks(f), view) for f in fs)
                        for lid, fs in best_map.items()
                    }
                    cols, _ = _cached_msa(engine.phylogeny.root_id, best_leaves)
                    for col_obs in cols:
                        map_state, _ = _sankoff_column_all_nodes(
                            col_obs, engine.phylogeny.root_id, engine
                        )
                        for edge in active_edges:
                            s_p = map_state.get(edge.parent_id)
                            s_c = map_state.get(edge.child_id)
                            if s_p is not None and s_c is not None:
                                c_trans[s_p][s_c] += 1
                                v_total_trans[s_p][s_c] += 1
                        root_s = map_state.get(engine.phylogeny.root_id)
                        if root_s is not None:
                            c_freq[root_s] += 1
                            v_total_freq[root_s] += 1
                v_concept_trans[cid] = c_trans
                v_concept_freq[cid] = c_freq
            v_loo_trans_by_cid: dict[str, dict[str, Counter[str]]] = {}
            v_loo_freq_by_cid: dict[str, Counter[str]] = {}
            for cid in unique_concepts:
                c_tr = v_concept_trans[cid]
                l_cnts: dict[str, Counter[str]] = {}
                for s_from, cnts in v_total_trans.items():
                    sub_c = c_tr.get(s_from)
                    if sub_c:
                        rem = cnts - sub_c
                        if rem:
                            l_cnts[s_from] = rem
                    else:
                        l_cnts[s_from] = cnts
                v_loo_trans_by_cid[cid] = l_cnts
                v_loo_freq_by_cid[cid] = v_total_freq - v_concept_freq[cid]
            out_loo[view] = (v_loo_trans_by_cid, v_loo_freq_by_cid)
        return out_loo

    blind_loo_by_view = _build_loo_for_groups(best_ety_blind_by_concept)
    oracle_loo_by_view = (
        blind_loo_by_view
        if oracle_best_matches_blind
        else _build_loo_for_groups(best_ety_oracle_by_concept)
    )
    loo_by_oracle_view: dict[
        tuple[bool, EvaluationView],
        tuple[dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]],
    ] = {}
    for v in _ALL_VIEWS:
        loo_by_oracle_view[(False, v)] = blind_loo_by_view[v]
        loo_by_oracle_view[(True, v)] = oracle_loo_by_view[v]

    # Pre-cache descendant branch sets and descendant leaf sets per internal node.
    desc_branch_edges: dict[str, list[PhyloEdge]] = {
        nid: [e for e in engine.phylogeny.edges if e.branch_id in engine.descendant_branches(nid)]
        for nid in unique_nodes
    }
    desc_leaf_sets: dict[str, frozenset[str]] = {
        nid: frozenset(engine.desc_leaves[nid]) for nid in unique_nodes
    }

    def _compute_ablation_delta(
        *,
        base_ned: float,
        orig_seqs: Mapping[str, tuple[tuple[str, ...], ...]],
        nid: str,
        cid: str,
        true_etymon: str,
        true_proj: tuple[str, ...],
        obs_leaves: Sequence[str],
        ablated_by_lc: Mapping[tuple[str, str], Sequence[WordForm]] | None,
        regime: EvaluationRegime,
        view: EvaluationView,
        use_outgroups: bool,
        use_overrides: bool,
    ) -> float | None:
        if ablated_by_lc is None:
            return None
        abl_seqs = _cognate_seqs_for_ablation(
            nid=nid,
            cid=cid,
            true_etymon=true_etymon,
            obs_leaves=obs_leaves,
            by_lc=ablated_by_lc,
            loan_mode=loan_mode,
            cognate_overrides=cognate_overrides if use_overrides else None,
            regime=regime,
            view=view,
            get_toks=_get_form_toks,
        )
        if abl_seqs == orig_seqs:
            return 0.0
        if not abl_seqs:
            return base_ned - 1.0
        abl_root = engine.phylogeny.root_id if use_outgroups else nid
        abl_cols, _ = _cached_msa(abl_root, abl_seqs)
        abl_pred = _sankoff_reconstruct_form(
            node_id=nid, cols=abl_cols, regime=regime, engine=engine
        )
        return base_ned - _normalized_edit_distance(abl_pred, true_proj)

    for regime in _ALL_REGIMES:
        use_outgroups = regime is not EvaluationRegime.BLIND_SUBTREE_ONLY
        is_oracle = regime is EvaluationRegime.ORACLE_COGNACY
        active_cog_table = oracle_cognate_by_nc_leaf if is_oracle else cognate_by_nc_leaf

        for view in _ALL_VIEWS:
            # Exact O(1) view reuse when a view projection is a no-op across the entire family!
            if view is EvaluationView.SEGMENTAL_ONLY and not has_any_tone:
                for nid, cid in records_keys:
                    base_res = level_ii_results[(nid, cid, regime, EvaluationView.RAW_TOKENS)]
                    level_ii_results[(nid, cid, regime, view)] = base_res.model_copy(update={"view": view})
                    col_post_cache[(nid, cid, regime, view)] = col_post_cache[(nid, cid, regime, EvaluationView.RAW_TOKENS)]
                continue
            if view is EvaluationView.BOUNDARY_STRIPPED_RELABEL and not has_any_boundary:
                for nid, cid in records_keys:
                    base_res = level_ii_results[(nid, cid, regime, EvaluationView.RAW_TOKENS)]
                    level_ii_results[(nid, cid, regime, view)] = base_res.model_copy(update={"view": view})
                    col_post_cache[(nid, cid, regime, view)] = col_post_cache[(nid, cid, regime, EvaluationView.RAW_TOKENS)]
                continue

            # Exact O(1) ORACLE_COGNACY reuse when cognacy and LOO counts are identical to BLIND_WITH_OUTGROUPS!
            if is_oracle and oracle_cog_matches_blind and oracle_best_matches_blind:
                for nid, cid in records_keys:
                    base_o = level_ii_results[(nid, cid, EvaluationRegime.BLIND_WITH_OUTGROUPS, view)]
                    # Recompute ablations only if noise_free/loan_free could differ under oracle vs blind;
                    # when there are no loans/overrides on the family, they match identically.
                    if noise_free_by_leaf_concept is None and loan_free_by_leaf_concept is None:
                        level_ii_results[(nid, cid, regime, view)] = base_o.model_copy(
                            update={"regime": regime, "bcubed_f1": 1.0}
                        )
                        col_post_cache[(nid, cid, regime, view)] = col_post_cache[
                            (nid, cid, EvaluationRegime.BLIND_WITH_OUTGROUPS, view)
                        ]
                        continue
                    proto_form = proto_by_node_concept[(nid, cid)]
                    true_proj = _project_tokens(proto_form.tokens, view)
                    obs_leaves = engine.phylogeny.leaf_ids
                    cog_map = active_cog_table[(nid, cid)]
                    orig_seqs = {
                        lid: tuple(_project_tokens(_get_form_toks(f), view) for f in cog_map[lid])
                        for lid in obs_leaves
                        if lid in cog_map
                    }
                    n_delta = _compute_ablation_delta(
                        base_ned=base_o.sankoff_ned,
                        orig_seqs=orig_seqs,
                        nid=nid,
                        cid=cid,
                        true_etymon=proto_form.etymon_id,
                        true_proj=true_proj,
                        obs_leaves=obs_leaves,
                        ablated_by_lc=noise_free_by_leaf_concept,
                        regime=regime,
                        view=view,
                        use_outgroups=True,
                        use_overrides=False,
                    )
                    l_delta = _compute_ablation_delta(
                        base_ned=base_o.sankoff_ned,
                        orig_seqs=orig_seqs,
                        nid=nid,
                        cid=cid,
                        true_etymon=proto_form.etymon_id,
                        true_proj=true_proj,
                        obs_leaves=obs_leaves,
                        ablated_by_lc=loan_free_by_leaf_concept,
                        regime=regime,
                        view=view,
                        use_outgroups=True,
                        use_overrides=False,
                    )
                    level_ii_results[(nid, cid, regime, view)] = base_o.model_copy(
                        update={
                            "regime": regime,
                            "bcubed_f1": 1.0,
                            "noise_ablation_delta_ned": n_delta,
                            "loan_ablation_delta_ned": l_delta,
                        }
                    )
                    col_post_cache[(nid, cid, regime, view)] = col_post_cache[
                        (nid, cid, EvaluationRegime.BLIND_WITH_OUTGROUPS, view)
                    ]
                continue

            loo_trans_by_cid, loo_freq_by_cid = loo_by_oracle_view[(is_oracle, view)]
            nc_msa_cache: dict[tuple[str, str], tuple[list[dict[str, tuple[str, ...]]], list[str]]] = {}

            for nid, cid in records_keys:
                cog_map = active_cog_table[(nid, cid)]
                obs_leaves = engine.phylogeny.leaf_ids if use_outgroups else engine.desc_leaves[nid]
                leaf_seqs = {
                    lid: tuple(_project_tokens(_get_form_toks(f), view) for f in cog_map[lid])
                    for lid in obs_leaves
                    if lid in cog_map
                }
                msa_root = engine.phylogeny.root_id if use_outgroups else nid
                cols, _ = _cached_msa(msa_root, leaf_seqs)
                active_leaves = [lid for lid in obs_leaves if lid in leaf_seqs]
                nc_msa_cache[(nid, cid)] = (cols, active_leaves)

            q_mat_memo: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
            exp_memo: dict[tuple[str, tuple[str, ...], float], np.ndarray] = {}
            fels_all_memo: dict[
                tuple[str, tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]],
                dict[str, np.ndarray],
            ] = {}

            # Build Hoenigswald correspondence ambiguity index per node_id across concepts,
            # keyed over FIXED obs_leaves with _MISSING_LEAF_TOKEN sentinel for absent leaves (S25).
            hoenigswald_corr_protos: dict[str, dict[tuple[tuple[str, ...], ...], set[str]]] = defaultdict(
                lambda: defaultdict(set)
            )
            aligned_true_cols_by_nc: dict[tuple[str, str], list[tuple[str, tuple[tuple[str, ...], ...]]]] = {}
            for nid, cid in records_keys:
                proto_form = proto_by_node_concept[(nid, cid)]
                true_proj = _project_tokens(proto_form.tokens, view)
                cols, active_leaves = nc_msa_cache[(nid, cid)]
                if not cols or not active_leaves:
                    continue
                obs_leaves = engine.phylogeny.leaf_ids if use_outgroups else engine.desc_leaves[nid]
                active_set = set(active_leaves)
                consensus = [
                    Counter(t for toks in col.values() for t in toks).most_common(1)[0][0]
                    for col in cols
                ]
                pairs = _cached_w2w(true_proj, consensus)
                col_idx = 0
                nc_pairs: list[tuple[str, tuple[tuple[str, ...], ...]]] = []
                for p_tok, c_tok in pairs:
                    if c_tok is not None:
                        if p_tok is not None and col_idx < len(cols):
                            corr_vec = tuple(
                                cols[col_idx].get(lid, (_GAP_TOKEN,))
                                if lid in active_set
                                else (_MISSING_LEAF_TOKEN,)
                                for lid in obs_leaves
                            )
                            hoenigswald_corr_protos[nid][corr_vec].add(p_tok)
                            nc_pairs.append((p_tok, corr_vec))
                        col_idx += 1
                aligned_true_cols_by_nc[(nid, cid)] = nc_pairs

            # 2. Evaluate each (node_id, concept_id).
            for nid, cid in records_keys:
                # Root node has no outgroups: BLIND_WITH_OUTGROUPS == BLIND_SUBTREE_ONLY!
                if regime is EvaluationRegime.BLIND_WITH_OUTGROUPS and nid == engine.phylogeny.root_id:
                    base_root = level_ii_results[(nid, cid, EvaluationRegime.BLIND_SUBTREE_ONLY, view)]
                    level_ii_results[(nid, cid, regime, view)] = base_root.model_copy(update={"regime": regime})
                    col_post_cache[(nid, cid, regime, view)] = col_post_cache[
                        (nid, cid, EvaluationRegime.BLIND_SUBTREE_ONLY, view)
                    ]
                    continue

                proto_form = proto_by_node_concept[(nid, cid)]
                true_proj = _project_tokens(proto_form.tokens, view)
                cols, active_leaves = nc_msa_cache[(nid, cid)]
                obs_leaves = engine.phylogeny.leaf_ids if use_outgroups else engine.desc_leaves[nid]

                if not cols or not active_leaves:
                    if is_oracle:
                        bc_f1 = 1.0
                    else:
                        bkey = (cid, tuple(obs_leaves))
                        bc_f1 = bcubed_memo.get(bkey)
                        if bc_f1 is None:
                            bc_f1 = _compute_bcubed_f1(
                                concept_id=cid,
                                obs_leaves=obs_leaves,
                                leaf_forms_by_leaf_concept=leaf_forms_by_leaf_concept,
                                loan_cognacy_mode=loan_mode,
                                cognate_overrides=cognate_overrides,
                            )
                            bcubed_memo[bkey] = bc_f1
                    # Still evaluate noise/loan ablations when primary cognates were erased (S27)!
                    noise_delta = _compute_ablation_delta(
                        base_ned=1.0,
                        orig_seqs={},
                        nid=nid,
                        cid=cid,
                        true_etymon=proto_form.etymon_id,
                        true_proj=true_proj,
                        obs_leaves=obs_leaves,
                        ablated_by_lc=noise_free_by_leaf_concept,
                        regime=regime,
                        view=view,
                        use_outgroups=use_outgroups,
                        use_overrides=False,
                    )
                    loan_delta = _compute_ablation_delta(
                        base_ned=1.0,
                        orig_seqs={},
                        nid=nid,
                        cid=cid,
                        true_etymon=proto_form.etymon_id,
                        true_proj=true_proj,
                        obs_leaves=obs_leaves,
                        ablated_by_lc=loan_free_by_leaf_concept,
                        regime=regime,
                        view=view,
                        use_outgroups=use_outgroups,
                        use_overrides=(not is_oracle),
                    )
                    level_ii_results[(nid, cid, regime, view)] = LevelIIReferenceResult(
                        view=view,
                        regime=regime,
                        sankoff_exact_match=False,
                        sankoff_ned=1.0,
                        sankoff_predicted_tokens=(),
                        loo_ctmc_exact_match=False,
                        loo_ctmc_ned=1.0,
                        loo_ctmc_posterior_of_truth=0.0,
                        loo_ctmc_map_tokens=(),
                        hoenigswald_split_free_score=0.0,
                        directional_naturalness_score=0.0,
                        bcubed_f1=bc_f1,
                        noise_ablation_delta_ned=noise_delta,
                        loan_ablation_delta_ned=loan_delta,
                    )
                    col_post_cache[(nid, cid, regime, view)] = []
                    continue

                # 2a. Sankoff parsimony
                sankoff_pred = _sankoff_reconstruct_form(
                    node_id=nid, cols=cols, regime=regime, engine=engine
                )
                sankoff_exact = sankoff_pred == true_proj
                sankoff_ned = _normalized_edit_distance(sankoff_pred, true_proj)

                # 2b. LOO empirical CTMC Felsenstein pruning (B7: strictly blind observed state space,
                # NEVER unioning unseen true_proj tokens into col_states_union!)
                loo_counts = loo_trans_by_cid[cid]
                loo_freq = loo_freq_by_cid[cid]

                col_states_union = sorted(
                    {tok for col in cols for toks in col.values() for tok in toks}
                    | {_GAP_TOKEN}
                )
                k_states = len(col_states_union)
                pi_0 = np.array(
                    [float(loo_freq.get(s, 0)) + 0.5 for s in col_states_union],
                    dtype=np.float64,
                )
                pi_0 /= float(pi_0.sum())

                relevant_edges = (
                    engine.phylogeny.edges
                    if use_outgroups
                    else desc_branch_edges[nid]
                )
                q_key = (cid, tuple(col_states_union))
                q_mat = q_mat_memo.get(q_key)
                if q_mat is None:
                    q_mat = _build_ctmc_generator(
                        states=col_states_union,
                        loo_counts=loo_counts,
                        dist_cache=dist_cache,
                    )
                    q_mat_memo[q_key] = q_mat
                branch_mats: dict[str, np.ndarray] = {}
                for e in relevant_edges:
                    d_key = round(float(e.duration_ky), 6)
                    e_key = (cid, q_key[1], d_key)
                    mat = exp_memo.get(e_key)
                    if mat is None:
                        mat = _exponentiate_ctmc(
                            q_mat,
                            mean_duration_ky=mean_dur,
                            duration_ky=e.duration_ky,
                        )
                        exp_memo[e_key] = mat
                    branch_mats[e.branch_id] = mat

                map_tokens: list[str] = []
                col_posts_dicts: list[dict[str, float]] = []
                states_tuple = q_key[1]
                for col_obs in cols:
                    if use_outgroups:
                        fkey = (cid, states_tuple, tuple(sorted(col_obs.items())))
                        all_posts = fels_all_memo.get(fkey)
                        if all_posts is None:
                            all_posts = _felsenstein_column_all_nodes(
                                col_obs=col_obs,
                                states=col_states_union,
                                pi_0=pi_0,
                                branch_mats=branch_mats,
                                engine=engine,
                            )
                            fels_all_memo[fkey] = all_posts
                        post = all_posts[nid]
                    else:
                        post, _ = _felsenstein_column_posterior(
                            node_id=nid,
                            col_obs=col_obs,
                            states=col_states_union,
                            pi_0=pi_0,
                            branch_mats=branch_mats,
                            use_outgroups=False,
                            engine=engine,
                        )
                    p_dict = {col_states_union[i]: float(post[i]) for i in range(k_states)}
                    col_posts_dicts.append(p_dict)
                    best_i = int(np.argmax(post))
                    best_tok = col_states_union[best_i]
                    if best_tok != _GAP_TOKEN:
                        map_tokens.append(best_tok)

                loo_map = tuple(map_tokens)
                loo_exact = loo_map == true_proj
                loo_ned = _normalized_edit_distance(loo_map, true_proj)
                loo_post_truth = _align_truth_posterior(true_proj, col_posts_dicts)
                col_post_cache[(nid, cid, regime, view)] = col_posts_dicts

                # 2c. Hoenigswald split-free score
                nc_pairs = aligned_true_cols_by_nc.get((nid, cid), ())
                if nc_pairs:
                    h_scores = [
                        1.0 / float(max(1, len(hoenigswald_corr_protos[nid][corr_vec])))
                        for _, corr_vec in nc_pairs
                    ]
                    hoenigswald_score = float(sum(h_scores) / float(len(h_scores)))
                else:
                    hoenigswald_score = 1.0

                # 2d. Directional naturalness score (*proto_at_nid > descendant_leaf only, S25!)
                nat_scores: list[float] = []
                cog_map = active_cog_table[(nid, cid)]
                nid_desc_set = desc_leaf_sets[nid]
                for lid in active_leaves:
                    if lid not in nid_desc_set:
                        continue
                    for lf in cog_map.get(lid, ()):
                        lf_proj = _project_tokens(_get_form_toks(lf), view)
                        for p_tok, l_tok in _cached_w2w(true_proj, lf_proj):
                            if p_tok is not None and l_tok is not None and p_tok != l_tok:
                                nkey = (p_tok, l_tok)
                                nval = nat_memo.get(nkey)
                                if nval is None:
                                    nval = score_directional_naturalness(p_tok, l_tok, priors)
                                    nat_memo[nkey] = nval
                                nat_scores.append(nval)
                dir_nat = float(sum(nat_scores) / float(len(nat_scores))) if nat_scores else 0.0

                # 2e. B-cubed F1 (1.0 in ORACLE_COGNACY; view-invariant cached in BLIND_*)
                if is_oracle:
                    bc_f1 = 1.0
                else:
                    bkey = (cid, tuple(obs_leaves))
                    bc_f1 = bcubed_memo.get(bkey)
                    if bc_f1 is None:
                        bc_f1 = _compute_bcubed_f1(
                            concept_id=cid,
                            obs_leaves=obs_leaves,
                            leaf_forms_by_leaf_concept=leaf_forms_by_leaf_concept,
                            loan_cognacy_mode=loan_mode,
                            cognate_overrides=cognate_overrides,
                        )
                        bcubed_memo[bkey] = bc_f1

                # 2f. Ablations (noise-free passes cognate_overrides=None per S27!)
                orig_seqs: dict[str, tuple[tuple[str, ...], ...]] = {}
                if noise_free_by_leaf_concept is not None or loan_free_by_leaf_concept is not None:
                    orig_seqs = {
                        lid: tuple(_project_tokens(_get_form_toks(f), view) for f in cog_map[lid])
                        for lid in obs_leaves
                        if lid in cog_map
                    }

                noise_delta = _compute_ablation_delta(
                    base_ned=sankoff_ned,
                    orig_seqs=orig_seqs,
                    nid=nid,
                    cid=cid,
                    true_etymon=proto_form.etymon_id,
                    true_proj=true_proj,
                    obs_leaves=obs_leaves,
                    ablated_by_lc=noise_free_by_leaf_concept,
                    regime=regime,
                    view=view,
                    use_outgroups=use_outgroups,
                    use_overrides=False,
                )
                loan_delta = _compute_ablation_delta(
                    base_ned=sankoff_ned,
                    orig_seqs=orig_seqs,
                    nid=nid,
                    cid=cid,
                    true_etymon=proto_form.etymon_id,
                    true_proj=true_proj,
                    obs_leaves=obs_leaves,
                    ablated_by_lc=loan_free_by_leaf_concept,
                    regime=regime,
                    view=view,
                    use_outgroups=use_outgroups,
                    use_overrides=(not is_oracle),
                )

                level_ii_results[(nid, cid, regime, view)] = LevelIIReferenceResult(
                    view=view,
                    regime=regime,
                    sankoff_exact_match=sankoff_exact,
                    sankoff_ned=sankoff_ned,
                    sankoff_predicted_tokens=sankoff_pred,
                    loo_ctmc_exact_match=loo_exact,
                    loo_ctmc_ned=loo_ned,
                    loo_ctmc_posterior_of_truth=loo_post_truth,
                    loo_ctmc_map_tokens=loo_map,
                    hoenigswald_split_free_score=min(1.0, max(0.0, hoenigswald_score)),
                    directional_naturalness_score=dir_nat,
                    bcubed_f1=bc_f1,
                    noise_ablation_delta_ned=noise_delta,
                    loan_ablation_delta_ned=loan_delta,
                )

    return level_ii_results, col_post_cache, loo_by_oracle_view, mean_dur


def _cognate_seqs_for_ablation(
    *,
    nid: str,
    cid: str,
    true_etymon: str,
    obs_leaves: Sequence[str],
    by_lc: Mapping[tuple[str, str], Sequence[WordForm]],
    loan_mode: object,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None,
    regime: EvaluationRegime,
    view: EvaluationView,
    get_toks: object = None,
) -> dict[str, tuple[tuple[str, ...], ...]]:
    true_cldf = _sanitize_cldf_id(true_etymon)
    is_oracle = regime is EvaluationRegime.ORACLE_COGNACY
    out: dict[str, tuple[tuple[str, ...], ...]] = {}
    for lid in obs_leaves:
        matched: list[tuple[str, ...]] = []
        for form in by_lc.get((lid, cid), ()):
            rm = _root_morph(form)
            if is_oracle:
                is_match = (
                    (not form.is_loan)
                    and (not rm.is_borrowed)
                    and (rm.etymon_id == true_etymon or _sanitize_cldf_id(rm.etymon_id) == true_cldf)
                )
            else:
                cog_id, _ = resolve_cognate_assignment(
                    form,
                    rm,
                    loan_cognacy_mode=loan_mode,  # type: ignore[arg-type]
                    cognate_overrides=cognate_overrides,
                )
                is_match = cog_id == true_cldf
            if is_match:
                toks = get_toks(form) if callable(get_toks) else form.serialize_tokens()
                matched.append(_project_tokens(toks, view))
        if matched:
            out[lid] = tuple(matched)
    return out


# ---------------------------------------------------------------------------
# Paradigm Recoverability Comparison (Sturtevant's Paradox, Oblique Evidence)
# ---------------------------------------------------------------------------


def _stem_slot_indices(form: WordForm) -> list[int]:
    stem_mids = {
        m.morph_id
        for m in form.morphs
        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT)
    }
    if not stem_mids:
        stem_mids = {form.morphs[0].morph_id}
    return [i for i, s in enumerate(form.slots) if s.morph_id in stem_mids]


def _affix_morph_signature(form: WordForm) -> tuple[tuple[MorphRole, str], ...]:
    """Return ordered ``(role, etymon_id)`` signature of inflectional/derivational affixes."""
    return tuple(
        (m.role, m.etymon_id)
        for m in form.morphs
        if m.role in (MorphRole.PREFIX, MorphRole.SUFFIX)
    )


def _compute_paradigm_comparison(
    *,
    node_id: str,
    concept_id: str,
    node_paradigm: InflectionalParadigm,
    leaf_paradigms_by_lc: Mapping[tuple[str, str], InflectionalParadigm],
    sigma_cand: frozenset[str],
    engine: _CascadeEngine,
    config: SimulationConfig,
    regime: EvaluationRegime,
    view: EvaluationView,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    loo_counts: Mapping[str, Counter[str]] | None = None,
    loo_freq: Counter[str] | None = None,
    mean_dur: float = 1.0,
    citation_level_i: LevelIFormReplayResult | None = None,
    dist_cache: dict[tuple[str, str], float] | None = None,
    events_by_concept: Mapping[str, Sequence[SimulationEventTruth]] | None = None,
) -> ParadigmRecoverabilityComparison | None:
    """Intersect stem-slot counterfactual fibers & run genuine LOO-CTMC Felsenstein pruning across paradigm cells."""
    if len(node_paradigm.cells) < 2:
        return None

    d_cache = dist_cache if dist_cache is not None else {}
    node_stress = engine.node_stress_systems.get(node_id, config.prosody_tone.stress_system)
    node_grammar = engine.node_grammars.get(node_id, engine.grammar)
    node_prosody_cfg = (
        config.prosody_tone
        if node_stress == config.prosody_tone.stress_system
        else config.prosody_tone.model_copy(update={"stress_system": node_stress})
    )
    cit_cell = next(
        (c for c in node_paradigm.cells if c.cell_id == node_paradigm.citation_cell_id),
        node_paradigm.cells[0],
    )
    cit_form = (
        cit_cell.form
        if cit_cell.form.syllables
        else syllabify_word(
            cit_cell.form,
            grammar=node_grammar,
            stress_system=node_prosody_cfg.stress_system,
        )
    )
    cit_stem_indices = _stem_slot_indices(cit_form)
    if not cit_stem_indices:
        return None

    true_stem_syms = [cit_form.slots[i].symbol for i in cit_stem_indices]
    use_outgroups = regime is not EvaluationRegime.BLIND_SUBTREE_ONLY
    is_oracle = regime is EvaluationRegime.ORACLE_COGNACY
    desc_leaves = engine.desc_leaves[node_id]
    desc_leaf_set = set(desc_leaves)
    obs_leaves = engine.phylogeny.leaf_ids if use_outgroups else desc_leaves
    true_etymon_cldf = _sanitize_cldf_id(node_paradigm.stem_etymon_id)
    loan_mode = config.borrowing.loan_cognacy_mode

    def _is_cognate_leaf_paradigm(l_par: InflectionalParadigm, l_form: WordForm) -> bool:
        rm = _root_morph(l_form)
        if is_oracle:
            return (
                (not l_form.is_loan)
                and (not rm.is_borrowed)
                and (
                    _sanitize_cldf_id(l_par.stem_etymon_id) == true_etymon_cldf
                    or _sanitize_cldf_id(rm.etymon_id) == true_etymon_cldf
                )
            )
        cog_id, _ = resolve_cognate_assignment(
            l_form,
            rm,
            loan_cognacy_mode=loan_mode,
            cognate_overrides=cognate_overrides,
        )
        return cog_id == true_etymon_cldf

    # Reuse already-computed Level I citation stem-slot fibers (retaining 'Ø' for stem-final deletion, S26!).
    citation_slot_fibers: dict[int, set[str]] = {}
    intersected_slot_fibers: dict[int, set[str]] = {}
    reused_citation_fibers = False
    if citation_level_i is not None:
        seg_slot_results = [
            sr for sr in citation_level_i.slot_results if not is_chao_tone_token(sr.true_token)
        ]
        if (
            len(seg_slot_results) == len(cit_form.slots)
            and all(
                seg_slot_results[s_i].true_token == cit_form.slots[s_i].symbol
                for s_i in cit_stem_indices
            )
        ):
            for j_pos, s_i in enumerate(cit_stem_indices):
                cands = {
                    tok
                    for tok in seg_slot_results[s_i].fiber_candidates
                    if not is_chao_tone_token(tok) and not is_boundary_token(tok)
                }
                cands.add(true_stem_syms[j_pos])
                citation_slot_fibers[j_pos] = set(cands)
                intersected_slot_fibers[j_pos] = set(cands)
            reused_citation_fibers = True

    ordered_cells = [cit_cell] + [c for c in node_paradigm.cells if c.cell_id != cit_cell.cell_id]
    sorted_sigma_v = [s for s in sorted(sigma_cand) if _fast_fv(s)["syllabic"] == "+"]
    sorted_sigma_c = [s for s in sorted(sigma_cand) if _fast_fv(s)["syllabic"] != "+"]

    # Collect aligned stem MSA columns per observed cell for genuine LOO-CTMC Felsenstein pruning.
    msa_root = engine.phylogeny.root_id if use_outgroups else node_id
    cit_aligned_cols: dict[int, dict[str, tuple[str, ...]]] = {}
    all_cell_aligned_cols: list[dict[int, dict[str, tuple[str, ...]]]] = []
    any_observed_leaf_paradigm = False

    # Precompute non-regular form IDs on descendant branches of node_id so analogically
    # leveled / class-migrated / class-split / noisy oblique cells are never asserted as
    # exact regular phonological cascade targets.
    desc_branch_set = engine.descendant_branches(node_id)
    non_reg_form_ids: set[str] = set()
    if events_by_concept is not None:
        for ev in events_by_concept.get(concept_id, ()):
            if ev.branch_id not in desc_branch_set:
                continue
            if ev.event_kind == "noise":
                non_reg_form_ids.update(ev.affected_form_ids)
            elif ev.event_kind == "morphology":
                op_name = str(ev.details.get("operation", ""))
                if op_name in (
                    "analogical_leveling",
                    "paradigm_class_split",
                    "citation_cell_shift",
                    "paradigm_feature_loss",
                    "clade_affixation",
                    "reduplication",
                    "boundary_fusion",
                ):
                    non_reg_form_ids.update(ev.affected_form_ids)

    def _align_cell_leaf_stems(
        leaf_seqs: Mapping[str, tuple[tuple[str, ...], ...]],
    ) -> dict[int, dict[str, tuple[str, ...]]] | None:
        if not leaf_seqs:
            return None
        cell_cols, _ = _progressive_msa_along_tree(msa_root, leaf_seqs, engine, d_cache)
        if not cell_cols:
            return None
        consensus = [
            Counter(t for toks in col.values() for t in toks).most_common(1)[0][0]
            for col in cell_cols
        ]
        pairs = _align_word_to_word(true_stem_syms, consensus, d_cache)
        aligned_for_cell: dict[int, dict[str, tuple[str, ...]]] = {}
        s_cur = 0
        c_cur = 0
        gap_col = {lid: (_GAP_TOKEN,) for lid in leaf_seqs}
        for p_tok, c_tok in pairs:
            if p_tok is not None and c_tok is not None:
                if s_cur < len(cit_stem_indices) and c_cur < len(cell_cols):
                    aligned_for_cell[s_cur] = cell_cols[c_cur]
                s_cur += 1
                c_cur += 1
            elif p_tok is not None:
                if s_cur < len(cit_stem_indices):
                    aligned_for_cell[s_cur] = gap_col
                s_cur += 1
            else:
                c_cur += 1
        return aligned_for_cell or None

    for cell in ordered_cells:
        is_cit_cell = cell.cell_id == node_paradigm.citation_cell_id
        cell_form = (
            cell.form
            if cell.form.syllables
            else syllabify_word(
                cell.form,
                grammar=node_grammar,
                stress_system=node_prosody_cfg.stress_system,
            )
        )
        c_stem_indices = _stem_slot_indices(cell_form)
        if len(c_stem_indices) != len(cit_stem_indices):
            continue

        node_affix_sig = _affix_morph_signature(cell_form)
        needs_fiber_replay = (is_cit_cell and not reused_citation_fibers) or (
            not is_cit_cell
            and any(len(intersected_slot_fibers.get(j_p, ())) > 1 for j_p in range(len(cit_stem_indices)))
        )

        # Gather ONLY genuinely observed cognate leaf paradigms (NEVER synthesize fake reflexes!).
        cog_desc_for_cell: list[tuple[str, tuple[str, ...] | None, WordForm]] = []
        cell_stem_leaf_seqs: dict[str, tuple[tuple[str, ...], ...]] = {}
        for lid in obs_leaves:
            l_par = leaf_paradigms_by_lc.get((lid, concept_id))
            if l_par is None:
                continue
            l_cell = next((lc for lc in l_par.cells if lc.cell_id == cell.cell_id), None)
            if l_cell is None:
                continue
            if not _is_cognate_leaf_paradigm(l_par, l_cell.form):
                continue
            any_observed_leaf_paradigm = True
            l_stem_idxs = _stem_slot_indices(l_cell.form)
            l_stem_toks = _project_tokens(
                tuple(l_cell.form.slots[i].symbol for i in l_stem_idxs),
                view,
            )
            if l_stem_toks:
                cell_stem_leaf_seqs[lid] = (l_stem_toks,)
            if lid in desc_leaf_set:
                if not needs_fiber_replay:
                    cog_desc_for_cell.append((lid, None, l_cell.form))
                else:
                    # Guard counterfactual exact replay: only assert engine.replay_path(u, lid, cell_form)
                    # on cells whose stem+affix evolved purely via the regular phonological cascade.
                    if l_cell.form.has_noise or l_cell.form.form_id in non_reg_form_ids:
                        continue
                    if _affix_morph_signature(l_cell.form) != node_affix_sig:
                        continue
                    if (not is_cit_cell) and l_par.class_id != node_paradigm.class_id:
                        continue
                    target_toks = _project_tokens(
                        engine.replay_path(node_id, lid, cell_form).serialize_tokens(), view
                    )
                    obs_cell_toks = _project_tokens(l_cell.form.serialize_tokens(), view)
                    if target_toks != obs_cell_toks:
                        continue
                    cog_desc_for_cell.append((lid, target_toks, l_cell.form))

        if not cog_desc_for_cell and not cell_stem_leaf_seqs:
            continue

        # 1. Exact stem-slot fiber narrowing on descendant cognate leaves (including 'Ø' omission!).
        if cog_desc_for_cell and needs_fiber_replay:
            cell_allowed_inter: set[str] | None = None
            surv_orig_cell: list[set[int]] = []
            for lid, target_toks, _ in cog_desc_for_cell:
                if target_toks is None:
                    continue
                pm = engine.path_seg_mutators(node_id, lid)
                if pm is not None:
                    la = set(pm) | set(target_toks)
                    cell_allowed_inter = la if cell_allowed_inter is None else (cell_allowed_inter & la)
                if is_cit_cell and not reused_citation_fibers:
                    surv_orig_cell.append(_slot_orig_indices(engine.replay_path(node_id, lid, cell_form)))

            for j_pos, slot_idx in enumerate(c_stem_indices):
                cell_sym = cell_form.slots[slot_idx].symbol
                if cell_sym != true_stem_syms[j_pos]:
                    continue

                is_v = _fast_fv(cell_sym)["syllabic"] == "+"
                base_pool = sorted_sigma_v if is_v else sorted_sigma_c
                pool = base_pool if cell_sym in base_pool else [cell_sym] + base_pool

                if is_cit_cell:
                    if reused_citation_fibers:
                        test_pool: list[str] = []
                    else:
                        test_pool = list(pool)
                        if surv_orig_cell and all(slot_idx not in s_set for s_set in surv_orig_cell):
                            test_pool.append("Ø")
                else:
                    cur_inter = intersected_slot_fibers.get(j_pos)
                    if cur_inter is not None and len(cur_inter) <= 1:
                        test_pool = []
                    elif cur_inter is not None:
                        test_pool = sorted(cur_inter)
                    else:
                        test_pool = list(pool)

                if test_pool:
                    cell_fiber: set[str] = {cell_sym}
                    for cand_sym in test_pool:
                        if cand_sym == cell_sym:
                            continue
                        if cand_sym == "Ø":
                            cand_wf = _omit_slot_from_form(
                                cell_form,
                                slot_idx,
                                prosody_cfg=node_prosody_cfg,
                                grammar=node_grammar,
                            )
                            if cand_wf is None:
                                continue
                        else:
                            if cell_allowed_inter is not None and cand_sym not in cell_allowed_inter:
                                continue
                            cand_wf = _substitute_slot_in_form(
                                cell_form,
                                slot_idx,
                                cand_sym,
                                prosody_cfg=node_prosody_cfg,
                                grammar=node_grammar,
                            )
                        if all(
                            _project_tokens(_fast_serialize_tokens(engine.replay_path(node_id, lid, cand_wf)), view)
                            == target_toks
                            for lid, target_toks, _ in cog_desc_for_cell
                        ):
                            cell_fiber.add(cand_sym)

                    if is_cit_cell:
                        citation_slot_fibers[j_pos] = set(cell_fiber)
                    if j_pos not in intersected_slot_fibers:
                        intersected_slot_fibers[j_pos] = set(cell_fiber)
                    else:
                        intersected_slot_fibers[j_pos] &= cell_fiber

        # 2. Align observed leaf stems for this cell via phylogenetic MSA for LOO-CTMC Felsenstein pruning.
        aligned_for_cell = _align_cell_leaf_stems(cell_stem_leaf_seqs)
        if aligned_for_cell:
            if is_cit_cell:
                cit_aligned_cols = aligned_for_cell
            all_cell_aligned_cols.append(aligned_for_cell)

    # 2b. Gather aligned cognate stem columns from shared daughter-innovated cells
    # (cells innovated below node_id that appear in >= 2 cognate descendant leaves of node_id).
    node_cell_id_set = {c.cell_id for c in node_paradigm.cells}
    innovated_cell_leaf_seqs: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {}
    for lid in obs_leaves:
        l_par = leaf_paradigms_by_lc.get((lid, concept_id))
        if l_par is None:
            continue
        for l_cell in l_par.cells:
            if l_cell.cell_id in node_cell_id_set:
                continue
            if not _is_cognate_leaf_paradigm(l_par, l_cell.form):
                continue
            l_stem_idxs = _stem_slot_indices(l_cell.form)
            l_stem_toks = _project_tokens(
                tuple(l_cell.form.slots[i].symbol for i in l_stem_idxs),
                view,
            )
            if l_stem_toks:
                innovated_cell_leaf_seqs.setdefault(l_cell.cell_id, {})[lid] = (l_stem_toks,)

    for innov_cid in sorted(innovated_cell_leaf_seqs):
        innov_seqs = innovated_cell_leaf_seqs[innov_cid]
        if sum(1 for lid in innov_seqs if lid in desc_leaf_set) < 2:
            continue
        any_observed_leaf_paradigm = True
        aligned_innov = _align_cell_leaf_stems(innov_seqs)
        if aligned_innov:
            all_cell_aligned_cols.append(aligned_innov)

    if not citation_slot_fibers or not any_observed_leaf_paradigm:
        return None

    cit_fiber_size = 1
    with_par_fiber_size = 1
    for j_pos in range(len(cit_stem_indices)):
        c_fib = citation_slot_fibers.get(j_pos, {true_stem_syms[j_pos]})
        i_fib = intersected_slot_fibers.get(j_pos, c_fib)
        if not i_fib:
            i_fib = {true_stem_syms[j_pos]}
        cit_fiber_size = min(10**6, cit_fiber_size * len(c_fib))
        with_par_fiber_size = min(10**6, with_par_fiber_size * len(i_fib))

    # 3. Genuine LOO-CTMC Felsenstein pruning over stem columns (citation-only vs. multi-cell).
    eff_loo_counts = loo_counts if loo_counts is not None else {}
    eff_loo_freq = loo_freq if loo_freq is not None else Counter()
    vocab_floor = 1e-4
    relevant_edges = (
        engine.phylogeny.edges
        if use_outgroups
        else [e for e in engine.phylogeny.edges if e.branch_id in engine.descendant_branches(node_id)]
    )

    def _build_felsenstein_params(
        states_list: list[str],
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
        pi_vec = np.array(
            [float(eff_loo_freq.get(s, 0)) + 0.5 for s in states_list],
            dtype=np.float64,
        )
        pi_vec /= float(pi_vec.sum())
        q_mat = _build_ctmc_generator(
            states=states_list,
            loo_counts=eff_loo_counts,
            dist_cache=d_cache,
        )
        b_mats: dict[str, np.ndarray] = {}
        exp_local: dict[float, np.ndarray] = {}
        for e in relevant_edges:
            dk = round(float(e.duration_ky), 6)
            m = exp_local.get(dk)
            if m is None:
                m = _exponentiate_ctmc(q_mat, mean_duration_ky=mean_dur, duration_ky=e.duration_ky)
                exp_local[dk] = m
            b_mats[e.branch_id] = m
        return pi_vec, b_mats, {s: i for i, s in enumerate(states_list)}

    # Citation-only stem LOO-CTMC posterior (strictly blind state space from citation cell observations).
    if cit_aligned_cols:
        cit_states = sorted(
            {tok for col in cit_aligned_cols.values() for toks in col.values() for tok in toks}
            | {_GAP_TOKEN}
        )
        pi_cit, bm_cit, idx_cit = _build_felsenstein_params(cit_states)
        cit_post_prod = 1.0
        for j_pos in range(len(cit_stem_indices)):
            col_obs = cit_aligned_cols.get(j_pos)
            if not col_obs:
                cit_post_prod *= vocab_floor
                continue
            post_j, _ = _felsenstein_column_posterior(
                node_id=node_id,
                col_obs=col_obs,
                states=cit_states,
                pi_0=pi_cit,
                branch_mats=bm_cit,
                use_outgroups=use_outgroups,
                engine=engine,
            )
            true_s = true_stem_syms[j_pos]
            p_true = float(post_j[idx_cit[true_s]]) if true_s in idx_cit else vocab_floor
            cit_post_prod *= max(vocab_floor, p_true)
        cit_post = float(min(1.0, max(0.0, cit_post_prod)))
    else:
        cit_post = float(vocab_floor ** len(cit_stem_indices))

    # Multi-cell paradigm stem LOO-CTMC posterior (strictly blind state space across observed cells).
    if all_cell_aligned_cols:
        par_states = sorted(
            {
                tok
                for cmap in all_cell_aligned_cols
                for col in cmap.values()
                for toks in col.values()
                for tok in toks
            }
            | {_GAP_TOKEN}
        )
        pi_par, bm_par, idx_par = _build_felsenstein_params(par_states)
        log_pi_par = np.log(np.maximum(pi_par, 1e-15))
        par_post_prod = 1.0
        for j_pos in range(len(cit_stem_indices)):
            cell_liks: list[np.ndarray] = []
            for cmap in all_cell_aligned_cols:
                col_obs = cmap.get(j_pos)
                if not col_obs:
                    continue
                post_c, _ = _felsenstein_column_posterior(
                    node_id=node_id,
                    col_obs=col_obs,
                    states=par_states,
                    pi_0=pi_par,
                    branch_mats=bm_par,
                    use_outgroups=use_outgroups,
                    engine=engine,
                )
                lik_eff = np.maximum(post_c, 1e-15) / np.maximum(pi_par, 1e-12)
                cell_liks.append(lik_eff)
            if not cell_liks:
                par_post_prod *= vocab_floor
                continue
            # Combine per-cell Felsenstein likelihood ratios with 1/sqrt(C) tempering for within-leaf cell correlation.
            w_cell = 1.0 / math.sqrt(float(len(cell_liks)))
            log_comb = log_pi_par.copy()
            for lik_eff in cell_liks:
                log_comb += w_cell * np.log(np.maximum(lik_eff, 1e-15))
            log_comb -= float(log_comb.max())
            comb_post = np.exp(log_comb)
            comb_sum = float(comb_post.sum())
            if comb_sum > 0.0:
                comb_post /= comb_sum
            true_s = true_stem_syms[j_pos]
            p_true = float(comb_post[idx_par[true_s]]) if true_s in idx_par else vocab_floor
            par_post_prod *= max(vocab_floor, p_true)
        with_par_post = float(min(1.0, max(0.0, par_post_prod)))
    else:
        with_par_post = cit_post

    return ParadigmRecoverabilityComparison(
        citation_only_fiber_size=cit_fiber_size,
        with_paradigms_fiber_size=with_par_fiber_size,
        citation_only_loo_ctmc_posterior=cit_post,
        with_paradigms_loo_ctmc_posterior=with_par_post,
        paradigm_resolves_ambiguity=(with_par_fiber_size < cit_fiber_size),
    )


# ---------------------------------------------------------------------------
# Pure-Python Exact Binomial Calibration & ViewSliceSummary Aggregation
# ---------------------------------------------------------------------------


def _two_sided_binomial_pvalue(k: int, n: int, p0: float) -> float:
    """Exact two-sided binomial test p-value in pure Python (zero ``scipy``)."""
    if n <= 0:
        return 1.0
    if p0 <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p0 >= 1.0:
        return 1.0 if k == n else 0.0

    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    log_fact_n = math.lgamma(n + 1)

    def _pmf(j: int) -> float:
        log_c = log_fact_n - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        return math.exp(log_c + j * log_p + (n - j) * log_q)

    pmf_k = _pmf(k)
    tol = pmf_k * (1.0 + 1e-9)
    pval = sum(_pmf(j) for j in range(n + 1) if _pmf(j) <= tol)
    return float(min(1.0, max(0.0, pval)))


_EXCLUDED_TIE_CALIBRATION_MODES: frozenset[IdentifiabilityFailureMode] = frozenset(
    {
        IdentifiabilityFailureMode.UNATTESTED_COGNATE,
        IdentifiabilityFailureMode.LEXICAL_ETYMON_TIE,
        IdentifiabilityFailureMode.PARALLEL_SEMANTIC_SHIFT_HOMOPLASY,
        IdentifiabilityFailureMode.NOISE_CORRUPTION,
        IdentifiabilityFailureMode.CRYPTIC_LOAN_MASKING,
        IdentifiabilityFailureMode.IDENTIFIABLE_UP_TO_RELABEL,
        IdentifiabilityFailureMode.PAN_CLADE_DELETION,
        IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST,
    }
)


def _is_fiber_consistent_prediction(
    l1: LevelIFormReplayResult,
    l2: LevelIIReferenceResult,
) -> bool:
    """Return True iff LOO-CTMC MAP prediction lies within the tied Level-I fiber."""
    if l2.loo_ctmc_exact_match:
        return True
    pred_nb = tuple(t for t in l2.loo_ctmc_map_tokens if not is_boundary_token(t))
    if len(pred_nb) != len(l1.slot_results):
        return False
    return all(tok in sr.fiber_candidates for tok, sr in zip(pred_nb, l1.slot_results, strict=True))


def _build_summaries(
    records: Sequence[ConceptNodeOracleRecord],
    *,
    compute_level_ii: bool,
    l0_identifiable_by_nc_regime: Mapping[tuple[str, str, EvaluationRegime], bool] | None = None,
    fully_cognate_by_nc_regime: Mapping[tuple[str, str, EvaluationRegime], bool] | None = None,
) -> tuple[ViewSliceSummary, ...]:
    summaries: list[ViewSliceSummary] = []

    for regime in _ALL_REGIMES:
        for view in _ALL_VIEWS:
            for subset in _ALL_SUBSETS:
                if subset == "all_concepts":
                    sub_recs = list(records)
                else:
                    if fully_cognate_by_nc_regime is not None:
                        sub_recs = [
                            r
                            for r in records
                            if fully_cognate_by_nc_regime.get(
                                (r.node_id, r.concept_id, regime),
                                r.level_0.fully_cognate_across_children,
                            )
                        ]
                    else:
                        sub_recs = [
                            r for r in records if r.level_0.fully_cognate_across_children
                        ]

                n_eval = len(sub_recs)
                if n_eval == 0:
                    summaries.append(
                        ViewSliceSummary(
                            regime=regime,
                            view=view,
                            subset=subset,
                            num_evaluated=0,
                            level_0_etymon_identifiable_rate=0.0,
                            level_i_exact_identifiable_rate=0.0,
                            level_i_up_to_relabel_rate=0.0,
                            level_i_consistent_tie_upper_bound=0.0,
                            level_i_bayes_tie_expectation=0.0,
                            level_ii_sankoff_exact_rate=0.0,
                            level_ii_sankoff_mean_ned=0.0,
                            level_ii_loo_ctmc_exact_rate=0.0,
                            level_ii_loo_ctmc_mean_ned=0.0,
                            level_ii_hoenigswald_mean=None,
                            level_ii_directional_naturalness_mean=None,
                            level_ii_bcubed_f1=None,
                            paradigm_gain_exact_rate=None,
                            failure_mode_counts={},
                            binomial_tie_calibration_pvalue=None,
                        )
                    )
                    continue

                if l0_identifiable_by_nc_regime is not None:
                    l0_rate = sum(
                        1
                        for r in sub_recs
                        if l0_identifiable_by_nc_regime.get(
                            (r.node_id, r.concept_id, regime),
                            r.level_0.etymon_identifiable,
                        )
                    ) / float(n_eval)
                else:
                    l0_rate = sum(1 for r in sub_recs if r.level_0.etymon_identifiable) / float(n_eval)

                lvl1_list = [
                    next(x for x in r.level_i_by_view if x.regime is regime and x.view is view)
                    for r in sub_recs
                ]
                exact_id_rate = (
                    sum(
                        1
                        for x in lvl1_list
                        if x.exact_fiber_size == 1
                        and x.recommended_validity is TargetValidity.VALIDATED
                    )
                    / float(n_eval)
                )
                relabel_rate = (
                    sum(
                        1
                        for x in lvl1_list
                        if x.recommended_validity is TargetValidity.VALIDATED
                        or x.dominant_failure_modes
                        == (IdentifiabilityFailureMode.IDENTIFIABLE_UP_TO_RELABEL,)
                    )
                    / float(n_eval)
                )
                upper_mean = sum(x.consistent_tie_upper_bound for x in lvl1_list) / float(n_eval)
                bayes_mean = sum(x.bayes_tie_expectation for x in lvl1_list) / float(n_eval)

                fm_counts: dict[IdentifiabilityFailureMode, int] = defaultdict(int)
                for x in lvl1_list:
                    for fm in x.dominant_failure_modes:
                        fm_counts[fm] += 1

                if compute_level_ii:
                    lvl2_list = [
                        next(x for x in r.level_ii_by_view if x.regime is regime and x.view is view)
                        for r in sub_recs
                    ]
                    sankoff_exact_rate = (
                        sum(1 for x in lvl2_list if x.sankoff_exact_match) / float(n_eval)
                    )
                    sankoff_mean_ned = sum(x.sankoff_ned for x in lvl2_list) / float(n_eval)
                    loo_exact_rate = (
                        sum(1 for x in lvl2_list if x.loo_ctmc_exact_match) / float(n_eval)
                    )
                    loo_mean_ned = sum(x.loo_ctmc_ned for x in lvl2_list) / float(n_eval)

                    hoen_vals = [
                        x.hoenigswald_split_free_score
                        for x in lvl2_list
                        if x.hoenigswald_split_free_score is not None
                    ]
                    hoen_mean = sum(hoen_vals) / float(len(hoen_vals)) if hoen_vals else None

                    nat_vals = [
                        x.directional_naturalness_score
                        for x in lvl2_list
                        if x.directional_naturalness_score is not None
                    ]
                    nat_mean = sum(nat_vals) / float(len(nat_vals)) if nat_vals else None

                    bc_vals = [x.bcubed_f1 for x in lvl2_list if x.bcubed_f1 is not None]
                    bc_mean = sum(bc_vals) / float(len(bc_vals)) if bc_vals else None

                    # Evaluate exact two-sided binomial calibration strictly on genuine symmetric
                    # Level-I fiber ties where LOO-CTMC lands inside the tied fiber (excluding
                    # UNATTESTED_COGNATE, LEXICAL_ETYMON_TIE, unmerged relabels, deletions, & noise).
                    candidate_ties = [
                        (r.node_id, l1, l2)
                        for r, l1, l2 in zip(sub_recs, lvl1_list, lvl2_list, strict=True)
                        if l1.exact_fiber_size >= 2
                        and l1.recommended_validity is TargetValidity.UNDERDETERMINED
                        and l1.bayes_tie_expectation > 0.0
                        and not any(fm in _EXCLUDED_TIE_CALIBRATION_MODES for fm in l1.dominant_failure_modes)
                        and _is_fiber_consistent_prediction(l1, l2)
                    ]
                    # Check symmetry across competing fiber candidates per (node_id, tied_fiber_signature):
                    # include ties whose competing fiber group has >= 2 distinct true tokens attested
                    # (symmetric merger), or all fiber-consistent genuine merger ties if none reach >=2.
                    fiber_true_tokens: dict[tuple[str, tuple[frozenset[str], ...]], set[tuple[str, ...]]] = defaultdict(set)
                    for nid_r, l1, _ in candidate_ties:
                        tied_sig = tuple(
                            frozenset(sr.fiber_candidates) for sr in l1.slot_results if sr.fiber_size >= 2
                        )
                        true_sig = tuple(sr.true_token for sr in l1.slot_results if sr.fiber_size >= 2)
                        if tied_sig:
                            fiber_true_tokens[(nid_r, tied_sig)].add(true_sig)
                    symmetric_ties = [
                        (l1, l2)
                        for nid_r, l1, l2 in candidate_ties
                        if len(
                            fiber_true_tokens.get(
                                (
                                    nid_r,
                                    tuple(
                                        frozenset(sr.fiber_candidates)
                                        for sr in l1.slot_results
                                        if sr.fiber_size >= 2
                                    ),
                                ),
                                (),
                            )
                        )
                        >= 2
                    ]
                    if symmetric_ties:
                        k_obs = sum(1 for _, l2 in symmetric_ties if l2.loo_ctmc_exact_match)
                        p0 = sum(l1.bayes_tie_expectation for l1, _ in symmetric_ties) / float(
                            len(symmetric_ties)
                        )
                        pval = _two_sided_binomial_pvalue(k_obs, len(symmetric_ties), p0)
                    else:
                        pval = None
                else:
                    sankoff_exact_rate = 0.0
                    sankoff_mean_ned = 0.0
                    loo_exact_rate = 0.0
                    loo_mean_ned = 0.0
                    hoen_mean = None
                    nat_mean = None
                    bc_mean = None
                    pval = None

                par_comps = [r.paradigm_comparison for r in sub_recs if r.paradigm_comparison is not None]
                if par_comps:
                    cit_exact = sum(
                        1 for p in par_comps if p.citation_only_fiber_size == 1
                    ) / float(len(par_comps))
                    par_exact = sum(
                        1 for p in par_comps if p.with_paradigms_fiber_size == 1
                    ) / float(len(par_comps))
                    paradigm_gain = par_exact - cit_exact
                else:
                    paradigm_gain = None

                summaries.append(
                    ViewSliceSummary(
                        regime=regime,
                        view=view,
                        subset=subset,
                        num_evaluated=n_eval,
                        level_0_etymon_identifiable_rate=min(1.0, max(0.0, l0_rate)),
                        level_i_exact_identifiable_rate=min(1.0, max(0.0, exact_id_rate)),
                        level_i_up_to_relabel_rate=min(1.0, max(0.0, relabel_rate)),
                        level_i_consistent_tie_upper_bound=min(1.0, max(0.0, upper_mean)),
                        level_i_bayes_tie_expectation=min(1.0, max(0.0, bayes_mean)),
                        level_ii_sankoff_exact_rate=min(1.0, max(0.0, sankoff_exact_rate)),
                        level_ii_sankoff_mean_ned=min(1.0, max(0.0, sankoff_mean_ned)),
                        level_ii_loo_ctmc_exact_rate=min(1.0, max(0.0, loo_exact_rate)),
                        level_ii_loo_ctmc_mean_ned=min(1.0, max(0.0, loo_mean_ned)),
                        level_ii_hoenigswald_mean=hoen_mean,
                        level_ii_directional_naturalness_mean=nat_mean,
                        level_ii_bcubed_f1=bc_mean,
                        paradigm_gain_exact_rate=paradigm_gain,
                        failure_mode_counts=dict(fm_counts),
                        binomial_tie_calibration_pvalue=pval,
                    )
                )

    return tuple(summaries)


# ---------------------------------------------------------------------------
# Main Public Oracle Entrypoint
# ---------------------------------------------------------------------------


def compute_identifiability_oracle(
    *,
    config: SimulationConfig,
    phylogeny: SimulatedPhylogeny,
    leaf_forms: Sequence[WordForm],
    proto_lexicons: ProtoLexiconTruthFile,
    branch_rules: BranchRulesTruthFile,
    events: EventsTruthFile,
    paradigms: ParadigmTableTruth,
    executable_rules_by_branch: Mapping[str, Sequence[ExecutableSoundRule]],
    node_inventories: Mapping[str, PhonemeInventory],
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    noise_free_leaf_forms: Sequence[WordForm] | None = None,
    loan_free_leaf_forms: Sequence[WordForm] | None = None,
    priors: BundledPriors | None = None,
) -> tuple[IdentifiabilityOracleFile, ProtoLexiconTruthFile]:
    """Compute the full multi-level ``v1`` Identifiability Oracle and populate ``validity_by_view``."""
    resolved_priors = priors if priors is not None else load_bundled_priors()
    init_grammar = SyllabificationGrammar(
        max_onset=(
            config.phonology.initial_max_onset
            if config.phonology.initial_max_onset is not None
            else 2
        ),
        max_coda=(
            config.phonology.initial_max_coda
            if config.phonology.initial_max_coda is not None
            else 2
        ),
    )
    engine = _CascadeEngine(
        phylogeny=phylogeny,
        prosody_cfg=config.prosody_tone,
        executable_rules_by_branch=executable_rules_by_branch,
        node_inventories=node_inventories,
        proto_lexicons=proto_lexicons,
        events=events,
        initial_grammar=init_grammar,
    )

    def _index_forms(forms: Sequence[WordForm]) -> dict[tuple[str, str], list[WordForm]]:
        by_lc: dict[tuple[str, str], list[WordForm]] = defaultdict(list)
        for f in forms:
            by_lc[(f.variety_id, f.concept_id)].append(f)
        return by_lc

    leaf_by_lc = _index_forms(leaf_forms)
    noise_free_by_lc = _index_forms(noise_free_leaf_forms) if noise_free_leaf_forms is not None else None
    loan_free_by_lc = _index_forms(loan_free_leaf_forms) if loan_free_leaf_forms is not None else None

    events_by_concept: dict[str, list[SimulationEventTruth]] = defaultdict(list)
    for ev in events.events:
        for cid in ev.affected_concept_ids:
            events_by_concept[cid].append(ev)
        ev_cid = ev.details.get("concept_id")
        if isinstance(ev_cid, str) and ev_cid and ev_cid not in ev.affected_concept_ids:
            events_by_concept[ev_cid].append(ev)

    node_paradigms_by_nc: dict[tuple[str, str], InflectionalParadigm] = {}
    leaf_paradigms_by_lc: dict[tuple[str, str], InflectionalParadigm] = {}
    leaf_id_set = set(phylogeny.leaf_ids)
    for par in paradigms.paradigms:
        if par.variety_id in leaf_id_set:
            leaf_paradigms_by_lc[(par.variety_id, par.concept_id)] = par
        else:
            node_paradigms_by_nc[(par.variety_id, par.concept_id)] = par

    proto_by_nc: dict[tuple[str, str], ProtoFormTruth] = {}
    template_by_nc: dict[tuple[str, str], WordForm] = {}
    forms_tokens_by_node: dict[str, list[tuple[str, ...]]] = defaultdict(list)

    for pf in proto_lexicons.proto_forms:
        key = (pf.node_id, pf.concept_id)
        forms_tokens_by_node[pf.node_id].append(pf.tokens)
        if key not in proto_by_nc:
            proto_by_nc[key] = pf
            tmap = _pick_node_tone_map(pf.node_id, node_inventories, proto_lexicons)
            node_stress = engine.node_stress_systems.get(
                pf.node_id, config.prosody_tone.stress_system
            )
            node_grammar = engine.node_grammars.get(pf.node_id, engine.grammar)
            node_prosody_cfg = (
                config.prosody_tone
                if node_stress == config.prosody_tone.stress_system
                else config.prosody_tone.model_copy(update={"stress_system": node_stress})
            )
            template_by_nc[key] = _reconstruct_template_word_form(
                pf,
                tone_map=tmap,
                prosody_cfg=node_prosody_cfg,
                grammar=node_grammar,
            )

    leaf_cons: dict[str, set[str]] = defaultdict(set)
    leaf_vows: dict[str, set[str]] = defaultdict(set)
    leaf_tones: dict[str, set[str]] = defaultdict(set)

    for lid in phylogeny.leaf_ids:
        inv = node_inventories.get(lid)
        if inv is not None:
            leaf_cons[lid].update(inv.all_active_consonants)
            leaf_vows[lid].update(inv.all_active_vowels)
            leaf_tones[lid].update(inv.tone_realization_map.values())
        for raw_seg in proto_lexicons.node_marginal_inventories.get(lid, ()):
            if is_boundary_token(raw_seg) or is_chao_tone_token(raw_seg):
                continue
            sym = _fast_canon(raw_seg)
            if _fast_fv(sym)["syllabic"] == "+":
                leaf_vows[lid].add(sym)
            else:
                leaf_cons[lid].add(sym)
    for form in leaf_forms:
        lid = form.variety_id
        for s in form.slots:
            sym = _fast_canon(s.symbol)
            if _fast_fv(sym)["syllabic"] == "+":
                leaf_vows[lid].add(sym)
            else:
                leaf_cons[lid].add(sym)
        for t in form.tones:
            if t.surface_chao is not None:
                leaf_tones[lid].add(t.surface_chao)

    all_leaf_cons = set().union(*leaf_cons.values()) if leaf_cons else set()
    all_leaf_vows = set().union(*leaf_vows.values()) if leaf_vows else set()
    all_leaf_tones = set().union(*leaf_tones.values()) if leaf_tones else set()

    sigma_u_by_node: dict[str, frozenset[str]] = {}
    sigma_u_tones_by_node: dict[str, frozenset[str]] = {}
    cand_cons_by_nr: dict[tuple[str, EvaluationRegime], tuple[str, ...]] = {}
    cand_vows_by_nr: dict[tuple[str, EvaluationRegime], tuple[str, ...]] = {}
    cand_tones_by_nr: dict[tuple[str, EvaluationRegime], tuple[str, ...]] = {}

    for nid in phylogeny.internal_node_ids:
        inv = node_inventories.get(nid)
        u_cons: set[str] = set()
        u_vows: set[str] = set()
        u_tones: set[str] = set()
        if inv is not None:
            u_cons.update(inv.all_active_consonants)
            u_vows.update(inv.all_active_vowels)
            u_tones.update(inv.tone_realization_map.values())
        for raw_seg in proto_lexicons.node_inventories.get(nid, ()):
            if is_boundary_token(raw_seg) or is_chao_tone_token(raw_seg):
                continue
            sym = _fast_canon(raw_seg)
            if _fast_fv(sym)["syllabic"] == "+":
                u_vows.add(sym)
            else:
                u_cons.add(sym)
        for raw_seg in proto_lexicons.node_marginal_inventories.get(nid, ()):
            if is_boundary_token(raw_seg) or is_chao_tone_token(raw_seg):
                continue
            sym = _fast_canon(raw_seg)
            if _fast_fv(sym)["syllabic"] == "+":
                u_vows.add(sym)
            else:
                u_cons.add(sym)
        u_tones.update(proto_lexicons.node_tone_realizations.get(nid, {}).values())

        for toks in forms_tokens_by_node.get(nid, ()):
            for tok in toks:
                if is_boundary_token(tok):
                    continue
                if is_chao_tone_token(tok):
                    u_tones.add(tok)
                else:
                    sym = _fast_canon(tok)
                    if _fast_fv(sym)["syllabic"] == "+":
                        u_vows.add(sym)
                    else:
                        u_cons.add(sym)

        sigma_u_by_node[nid] = frozenset(u_cons | u_vows)
        sigma_u_tones_by_node[nid] = frozenset(u_tones)

        sub_cons = set(u_cons)
        sub_vows = set(u_vows)
        sub_tones = set(u_tones)
        for lid in engine.desc_leaves[nid]:
            sub_cons.update(leaf_cons[lid])
            sub_vows.update(leaf_vows[lid])
            sub_tones.update(leaf_tones[lid])
        cand_cons_by_nr[(nid, EvaluationRegime.BLIND_SUBTREE_ONLY)] = tuple(sorted(sub_cons))
        cand_vows_by_nr[(nid, EvaluationRegime.BLIND_SUBTREE_ONLY)] = tuple(sorted(sub_vows))
        cand_tones_by_nr[(nid, EvaluationRegime.BLIND_SUBTREE_ONLY)] = tuple(sorted(sub_tones))

        full_cons_t = tuple(sorted(u_cons | all_leaf_cons))
        full_vows_t = tuple(sorted(u_vows | all_leaf_vows))
        full_tones_t = tuple(sorted(u_tones | all_leaf_tones))
        cand_cons_by_nr[(nid, EvaluationRegime.BLIND_WITH_OUTGROUPS)] = full_cons_t
        cand_vows_by_nr[(nid, EvaluationRegime.BLIND_WITH_OUTGROUPS)] = full_vows_t
        cand_tones_by_nr[(nid, EvaluationRegime.BLIND_WITH_OUTGROUPS)] = full_tones_t
        cand_cons_by_nr[(nid, EvaluationRegime.ORACLE_COGNACY)] = full_cons_t
        cand_vows_by_nr[(nid, EvaluationRegime.ORACLE_COGNACY)] = full_vows_t
        cand_tones_by_nr[(nid, EvaluationRegime.ORACLE_COGNACY)] = full_tones_t

    records_keys = sorted(proto_by_nc.keys())

    # 1. Level 0 and Level I for every (node_id, concept_id).
    level_0_map: dict[tuple[str, str], Level0LexicalAssessment] = {}
    cognate_by_nc_leaf: dict[tuple[str, str], dict[str, list[WordForm]]] = {}
    oracle_cognate_by_nc_leaf: dict[tuple[str, str], dict[str, list[WordForm]]] = {}
    l0_identifiable_by_nc_regime: dict[tuple[str, str, EvaluationRegime], bool] = {}
    fully_cognate_by_nc_regime: dict[tuple[str, str, EvaluationRegime], bool] = {}
    level_i_map: dict[
        tuple[str, str],
        dict[tuple[EvaluationRegime, EvaluationView], tuple[LevelIFormReplayResult, ViewValidityRecord]],
    ] = {}

    for key in records_keys:
        nid, cid = key
        pf = proto_by_nc[key]
        tmpl = template_by_nc[key]
        (
            l0,
            _,
            cog_forms_by_leaf,
            subtree_opt,
            outgroup_opt,
            oracle_cog_forms_by_leaf,
            oracle_opt,
            oracle_fully_cog,
        ) = _compute_level_0(
            node_id=nid,
            concept_id=cid,
            proto_form=pf,
            leaf_forms_by_leaf_concept=leaf_by_lc,
            loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
            cognate_overrides=cognate_overrides,
            events_by_concept=events_by_concept,
            engine=engine,
        )
        level_0_map[key] = l0
        cognate_by_nc_leaf[key] = cog_forms_by_leaf
        oracle_cognate_by_nc_leaf[key] = oracle_cog_forms_by_leaf

        true_etymon_cldf = _sanitize_cldf_id(pf.etymon_id)
        l0_identifiable_by_nc_regime[(nid, cid, EvaluationRegime.BLIND_SUBTREE_ONLY)] = l0.etymon_identifiable
        l0_identifiable_by_nc_regime[(nid, cid, EvaluationRegime.BLIND_WITH_OUTGROUPS)] = (
            len(outgroup_opt) == 1 and true_etymon_cldf in outgroup_opt
        )
        l0_identifiable_by_nc_regime[(nid, cid, EvaluationRegime.ORACLE_COGNACY)] = (
            len(oracle_opt) == 1 and true_etymon_cldf in oracle_opt
        )
        fully_cognate_by_nc_regime[(nid, cid, EvaluationRegime.BLIND_SUBTREE_ONLY)] = (
            l0.fully_cognate_across_children
        )
        fully_cognate_by_nc_regime[(nid, cid, EvaluationRegime.BLIND_WITH_OUTGROUPS)] = (
            l0.fully_cognate_across_children
        )
        fully_cognate_by_nc_regime[(nid, cid, EvaluationRegime.ORACLE_COGNACY)] = oracle_fully_cog

        tmap = _pick_node_tone_map(nid, node_inventories, proto_lexicons)
        level_i_map[key] = _compute_level_i_for_node_concept(
            node_id=nid,
            concept_id=cid,
            proto_form=pf,
            template_form=tmpl,
            level_0=l0,
            subtree_fitch_opt=subtree_opt,
            outgroup_fitch_opt=outgroup_opt,
            oracle_fitch_opt=oracle_opt,
            cognate_forms_by_leaf=cog_forms_by_leaf,
            oracle_cognate_forms_by_leaf=oracle_cog_forms_by_leaf,
            proto_by_node_concept=proto_by_nc,
            template_by_node_concept=template_by_nc,
            sigma_u=sigma_u_by_node[nid],
            sigma_u_tones=sigma_u_tones_by_node[nid],
            cand_consonants_by_regime={
                r: cand_cons_by_nr[(nid, r)] for r in _ALL_REGIMES
            },
            cand_vowels_by_regime={
                r: cand_vows_by_nr[(nid, r)] for r in _ALL_REGIMES
            },
            cand_tones_by_regime={
                r: cand_tones_by_nr[(nid, r)] for r in _ALL_REGIMES
            },
            node_tone_map=tmap,
            node_inventories=node_inventories,
            proto_lexicons=proto_lexicons,
            node_forms_tokens=forms_tokens_by_node.get(nid, ()),
            branch_rules_list=branch_rules.rules,
            events_by_concept=events_by_concept,
            engine=engine,
            config=config,
        )

    # 2. Level II (if enabled).
    level_ii_results: dict[tuple[str, str, EvaluationRegime, EvaluationView], LevelIIReferenceResult] = {}
    loo_by_oracle_view: dict[
        tuple[bool, EvaluationView],
        tuple[dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]],
    ] = {}
    mean_dur = float(np.mean([e.duration_ky for e in engine.phylogeny.edges])) if engine.phylogeny.edges else 1.0
    if config.oracle.compute_level_ii and records_keys:
        level_ii_results, _, loo_by_oracle_view, mean_dur = _compute_level_ii_all(
            records_keys=records_keys,
            proto_by_node_concept=proto_by_nc,
            leaf_forms_by_leaf_concept=leaf_by_lc,
            noise_free_by_leaf_concept=noise_free_by_lc,
            loan_free_by_leaf_concept=loan_free_by_lc,
            cognate_by_nc_leaf=cognate_by_nc_leaf,
            oracle_cognate_by_nc_leaf=oracle_cognate_by_nc_leaf,
            engine=engine,
            config=config,
            priors=resolved_priors,
            cognate_overrides=cognate_overrides,
        )

    # 3. Assemble ConceptNodeOracleRecord entries (including optional ParadigmRecoverabilityComparison).
    oracle_records: list[ConceptNodeOracleRecord] = []
    adapter_reg = config.oracle.default_adapter_regime
    adapter_view = config.oracle.default_adapter_view
    par_dist_cache: dict[tuple[str, str], float] = {}
    adapter_is_oracle = adapter_reg is EvaluationRegime.ORACLE_COGNACY
    adapter_loo_pair = loo_by_oracle_view.get((adapter_is_oracle, adapter_view))

    for key in records_keys:
        nid, cid = key
        l1_dict = level_i_map[key]
        l1_tuple = tuple(l1_dict[(r, v)][0] for r in _ALL_REGIMES for v in _ALL_VIEWS)
        l2_tuple = (
            tuple(level_ii_results[(nid, cid, r, v)] for r in _ALL_REGIMES for v in _ALL_VIEWS)
            if config.oracle.compute_level_ii
            else ()
        )

        par_comp: ParadigmRecoverabilityComparison | None = None
        if config.oracle.compute_paradigm_comparison and key in node_paradigms_by_nc:
            sigma_cand = frozenset(
                cand_cons_by_nr[(nid, adapter_reg)] + cand_vows_by_nr[(nid, adapter_reg)]
            )
            c_loo_counts = adapter_loo_pair[0].get(cid) if adapter_loo_pair is not None else None
            c_loo_freq = adapter_loo_pair[1].get(cid) if adapter_loo_pair is not None else None
            par_comp = _compute_paradigm_comparison(
                node_id=nid,
                concept_id=cid,
                node_paradigm=node_paradigms_by_nc[key],
                leaf_paradigms_by_lc=leaf_paradigms_by_lc,
                sigma_cand=sigma_cand,
                engine=engine,
                config=config,
                regime=adapter_reg,
                view=adapter_view,
                cognate_overrides=cognate_overrides,
                loo_counts=c_loo_counts,
                loo_freq=c_loo_freq,
                mean_dur=mean_dur,
                citation_level_i=l1_dict[(adapter_reg, adapter_view)][0],
                dist_cache=par_dist_cache,
                events_by_concept=events_by_concept,
            )

        oracle_records.append(
            ConceptNodeOracleRecord(
                node_id=nid,
                concept_id=cid,
                level_0=level_0_map[key],
                level_i_by_view=l1_tuple,
                level_ii_by_view=l2_tuple,
                paradigm_comparison=par_comp,
            )
        )

    # 4. Populate validity_by_view on EVERY ProtoFormTruth in proto_lexicons (all 9 slices).
    updated_proto_forms: list[ProtoFormTruth] = []
    for pf in proto_lexicons.proto_forms:
        l1_dict = level_i_map[(pf.node_id, pf.concept_id)]
        validity_tuple = tuple(l1_dict[(r, v)][1] for r in _ALL_REGIMES for v in _ALL_VIEWS)
        updated_proto_forms.append(pf.model_copy(update={"validity_by_view": validity_tuple}))

    updated_proto_lexicons = proto_lexicons.model_copy(
        update={"proto_forms": tuple(updated_proto_forms)}
    )

    # 5. Aggregate all 18 ViewSliceSummary entries (3 regimes * 3 views * 2 subsets).
    summaries = _build_summaries(
        oracle_records,
        compute_level_ii=bool(config.oracle.compute_level_ii),
        l0_identifiable_by_nc_regime=l0_identifiable_by_nc_regime,
        fully_cognate_by_nc_regime=fully_cognate_by_nc_regime,
    )

    oracle_file = IdentifiabilityOracleFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        k_max_alternatives=int(config.oracle.k_max_alternatives),
        summaries=summaries,
        records=tuple(oracle_records),
    )
    return oracle_file, updated_proto_lexicons


__all__ = [
    "compute_identifiability_oracle",
    "score_directional_naturalness",
]
