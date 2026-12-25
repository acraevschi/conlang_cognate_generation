"""Chronological time-sliced simulation engine and bundle exporter for SynthPhylo.

Orchestrates all Wave C1 subsystems under strict Common-Random-Numbers (CRN)
isolation via ``SeedHierarchy``:

- **Track A (Vertical Spine):** Pure vertical evolution (``tree``, ``geography``,
  ``phonology``, ``proto_lexicon``, ``sound_change``, ``prosody``, ``morphology``,
  ``lexical_replacement``) producing a deterministic chronological vertical event
  schedule that is 100% bit-for-bit invariant to toggling ``noise.level``, and
  invariant to toggling ``borrowing.enabled`` whenever both
  ``prosody_tone.areal_tone_coupling_strength == 0.0`` and
  ``borrowing.shared_turnover_coupling == 0.0``.
- **Track B (ContacTrees Borrowing, Noise-Free):** Global time-sliced chronological
  replay combining Track A's vertical events with contemporaneous spatial borrowing
  across active lineages ``A(t) \\ {recipient}`` (producing exact noise-free
  counterfactual leaf forms for Level II noise ablation).
- **Track C (Realized Simulation):** Replays Track A + borrowing (if enabled) with
  calibrated micro-noise (lexical-diffusion rule skips, sporadic branch mutations,
  leaf transcription slips, and cognate lumping errors) strictly from ``"noise"``
  streams, plus a loan-free counterfactual pass when borrowing is enabled for exact
  Level II loan ablation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import inspect
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

_logger = logging.getLogger(__name__)

from conlang_cognate_generation.export.cldf_writer import (
    BlindExportMaps,
    BlindSolverCLDFExportResult,
    CLDFExportResult,
    ZeroLeakageAuditReport,
    build_blind_export_maps,
    build_blind_solver_export_maps,
    verify_zero_leakage_bundle,
    write_blind_solver_cldf,
    write_cldf_wordlist,
)
from conlang_cognate_generation.export.sidecar_writer import (
    SidecarExportResult,
    build_proto_form_truth,
    write_blind_truth_sidecars,
    write_sidecar_bundle,
)
from conlang_cognate_generation.export.validator import (
    BundleValidationReport,
    validate_bundle,
)
from conlang_cognate_generation.export.workbench_adapter import (
    WorkbenchPayloadResult,
    write_workbench_payload,
)
from conlang_cognate_generation.lexicon.borrowing import (
    compute_expected_borrowing_rates_per_ky,
    sample_branch_borrowing_baseline,
    simulate_time_slice_borrowing,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    initialize_proto_lexicon,
    sanitize_id_fragment,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
    apply_sporadic_branch_mutation,
    should_skip_lexeme_diffusion,
    should_skip_rule_diffusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    _build_compound_stem_form,
    _build_derived_core_stem_form,
    _build_tone_derived_core_stem_form,
    _clone_form_for_concept,
    _extract_stem_only_form,
    _resolve_active_modal_citation_cell,
    build_pool_shift_replacement_forms,
    trigger_lexical_replacement,
)
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
    apply_reduplication,
)
from conlang_cognate_generation.morphology.paradigms import (
    NOUN_FEATURE_CATALOG,
    VERB_FEATURE_CATALOG,
    ParadigmTemplateSet,
    _extract_stem_form_from_paradigm,
    _inflect_single_cell_spec,
    adapt_paradigm_templates_to_inventory,
    apply_analogical_leveling,
    apply_citation_cell_shift,
    apply_paradigm_feature_evolution,
    evolve_paradigm_templates_by_rule,
    inflect_stem,
    initialize_paradigms,
    repair_form_phonotactic_violations,
    synchronize_lexicon_paradigms_to_templates,
)
from conlang_cognate_generation.oracle import compute_identifiability_oracle
from conlang_cognate_generation.phonology.features import (
    BIPA_INVENTORY,
    canonicalize_bipa_token,
    get_feature_vector,
)
from conlang_cognate_generation.phonology.inventory import (
    PhonemeInventory,
    sample_proto_inventory,
)
from conlang_cognate_generation.phonology import prosody as _prosody_mod
from conlang_cognate_generation.phonology.prosody import (
    apply_coda_tonogenesis,
    apply_coda_tonogenesis_to_form,
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis,
    apply_onset_registrogenesis_to_form,
    apply_tone_contour_drift,
    apply_tone_merger,
    apply_tonoexodus,
    apply_tonoexodus_to_form,
    build_stage1_tone_map,
    build_stage2_tone_map,
    build_tone_constraint_config,
    chao_to_targets,
    collect_attested_tone_categories,
    compute_lexical_tone_preconditions,
    compute_prosody_ctmc_hazards,
    evaluate_syllable_grammar_drift,
    sample_standalone_stress_shift,
    select_coda_tonogenesis_target_regime,
)
from conlang_cognate_generation.phonology.phonotactics import (
    LARYNGEAL_SYMBOLS,
    SINOSPHERE_ALLOWED_CODAS,
    DonorEnvelope,
    has_marked_cluster_output,
    select_donor_envelope,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _check_homeostasis_and_activity,
    _creates_monomorphemic_vvv,
    _form_transition_violates_hard_pronounceability,
    _form_transition_violates_narrow_phonotactic_guards,
    _tone_mutation_edges,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    compile_rule_dsl_projection,
    drift_clade_rule_propensities,
    sample_family_rule_propensities,
    sample_next_sound_rule,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import (
    StressSystem,
    SyllabificationGrammar,
    find_phonotactic_violations,
    sonority_rank,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    EvaluationRegime,
    EvaluationView,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    ChronologicalRuleTruth,
    DerivationTracesTruthFile,
    EventsTruthFile,
    IdentifiabilityOracleFile,
    ParadigmTableTruth,
    PhonemeClassFile,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    RuleExtensionRecord,
    RuleExtensionsTruthFile,
    SimulationEventTruth,
    TypologyTailEventRecord,
    TypologyTailEventsTruthFile,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    ToneLevelVal,
    WordForm,
)
from conlang_cognate_generation.tree.geography import (
    SimulatedGeography,
    simulate_geography,
)
from conlang_cognate_generation.tree.phylo import (
    PhyloEdge,
    SimulatedPhylogeny,
    simulate_phylogeny,
)

_CLDF_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_TIME_EPS = 1e-9
_MAX_RULES_PER_BRANCH = 28
_MAX_MORPH_EVENTS_PER_BRANCH = 8
_MIN_AREAL_CONTACT_WEIGHT = 0.18
_SLOT_HISTORY_MAX_RULES = 4
_SLOT_HISTORY_WINDOW_KY = 2.0
_GLOBAL_SLICE_DT_KY = 0.4


def _collect_all_live_forms(core_lexicon: Mapping[str, LexemeEntry]) -> list[WordForm]:
    """Return every live citation form (primary + synonyms) and non-citation paradigm cell."""
    forms: list[WordForm] = []
    for entry in core_lexicon.values():
        forms.extend(entry.citation_forms)
        if entry.paradigm is not None:
            cit_cid = entry.paradigm.citation_cell_id
            for cell in entry.paradigm.cells:
                if cell.cell_id != cit_cid:
                    forms.append(cell.form)
    return forms


def _grammar_lowering_is_violation_free(
    core_lexicon: Mapping[str, LexemeEntry],
    cand_grammar: SyllabificationGrammar,
) -> bool:
    """Return True iff 0 forms/paradigm cells in ``core_lexicon`` violate ``cand_grammar``."""
    for form in _collect_all_live_forms(core_lexicon):
        if find_phonotactic_violations(form.slots, form.boundaries, cand_grammar):
            return False
        syl_f = syllabify_word(form, grammar=cand_grammar)
        for syl in syl_f.syllables:
            if len(syl.onset_slot_ids) > cand_grammar.max_onset:
                return False
            if len(syl.coda_slot_ids) > cand_grammar.max_coda:
                return False
    return True


def _compute_heavy_syllable_fraction(
    core_lexicon: Mapping[str, LexemeEntry],
    grammar: SyllabificationGrammar,
) -> float:
    """Return fraction of heavy syllables (coda >= 1 or +long nucleus) across core U paradigm cells."""
    total_syls = 0
    heavy_syls = 0
    for form in _collect_all_live_forms(core_lexicon):
        syl_f = form if form.syllables else syllabify_word(form, grammar=grammar)
        slot_by_id = {s.slot_id: s for s in syl_f.slots}
        for syl in syl_f.syllables:
            total_syls += 1
            if syl.coda_slot_ids:
                heavy_syls += 1
                continue
            if any(
                sid in slot_by_id and _fast_fv(slot_by_id[sid].symbol)["long"] == "+"
                for sid in syl.nucleus_slot_ids
            ):
                heavy_syls += 1
    if total_syls <= 0:
        return 0.0
    return heavy_syls / float(total_syls)


def _call_build_registrogenesis_mapping(
    consonants: Sequence[str],
    aspirate_devoiced: bool,
) -> dict[str, str]:
    """Delegate to ``prosody.build_registrogenesis_onset_mapping`` when available."""
    fn = getattr(_prosody_mod, "build_registrogenesis_onset_mapping", None)
    if fn is not None:
        return dict(fn(consonants, aspirate_devoiced=aspirate_devoiced))
    return {}


def _call_reconcile_checked_tones(
    form: WordForm,
    inventory: PhonemeInventory | None,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
) -> WordForm:
    """Reconcile checked ``D*`` tones after segmental rules when Slice-A helper is available."""
    if inventory is None or not inventory.is_tonal or not form.tones:
        return form
    fn = getattr(_prosody_mod, "reconcile_checked_tones_on_form", None)
    if fn is None:
        return form
    if not form.syllables:
        form = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    return fn(
        form,
        tone_realization_map=inventory.tone_realization_map,
        checked_tone_categories=inventory.checked_tone_categories,
        checked_opening_map=inventory.checked_opening_map,
        tone_domain=inventory.tone_domain,
        max_targets=prosody_cfg.max_targets_per_tbu,
    )


def _is_detached_escape_subrule(rule: ExecutableSoundRule) -> bool:
    """Return True if ``rule`` is a Martinet push/drag escape sub-rule that must not diffuse detached."""
    rid_low = rule.rule_id.lower()
    desc_low = rule.description.lower()
    return (
        rid_low.endswith("_push")
        or rid_low.endswith("_drag")
        or "push-chain escape" in desc_low
        or "drag-chain escape" in desc_low
    )


def _call_phono_floor_validator(
    post_segments: set[str],
    pre_segments: set[str] | None = None,
    *,
    rule: ExecutableSoundRule | None = None,
    post_counts: Mapping[str, int] | None = None,
    pre_counts: Mapping[str, int] | None = None,
    strict_tail: bool = False,
) -> tuple[bool, str]:
    """Delegate to ``phonology.rules.validate_post_rule_inventory_floors`` when available."""
    import conlang_cognate_generation.phonology.rules as _rules_mod

    fn = getattr(_rules_mod, "validate_post_rule_inventory_floors", None)
    if fn is not None:
        sig_params = inspect.signature(fn).parameters
        kwargs: dict[str, Any] = {"rule": rule}
        if "post_counts" in sig_params and post_counts is not None:
            kwargs["post_counts"] = post_counts
        if "pre_counts" in sig_params and pre_counts is not None:
            kwargs["pre_counts"] = pre_counts
        if "strict_tail" in sig_params:
            kwargs["strict_tail"] = strict_tail
        return tuple(fn(post_segments, pre_segments, **kwargs))  # type: ignore[return-value]
    return True, ""


def _call_score_typology_tail(
    post_segments: set[str],
    pre_segments: set[str] | None = None,
    *,
    post_counts: Mapping[str, int] | None = None,
    pre_counts: Mapping[str, int] | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Delegate to ``phonology.rules.score_typology_tail`` when available."""
    import conlang_cognate_generation.phonology.rules as _rules_mod

    fn = getattr(_rules_mod, "score_typology_tail", None)
    if fn is None:
        return 1.0, ()
    sig_params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "post_counts" in sig_params and post_counts is not None:
        kwargs["post_counts"] = post_counts
    if "pre_counts" in sig_params and pre_counts is not None:
        kwargs["pre_counts"] = pre_counts
    res = fn(post_segments, pre_segments, **kwargs)
    return float(res[0]), tuple(str(t) for t in res[1])


def _call_build_identical_vowel_coalesce_rule(
    forms: Sequence[WordForm],
    *,
    branch_id: str,
    rule_index: int,
    step_order: int = 0,
    time_from_root_ky: float = 0.0,
    inventory_segments: Iterable[str] = (),
    min_forms: int = 2,
    syllable_grammar: SyllabificationGrammar | None = None,
) -> ExecutableSoundRule | None:
    """Delegate to ``phonology.rules.build_identical_vowel_coalesce_rule`` when available (RCD.4c)."""
    import conlang_cognate_generation.phonology.rules as _rules_mod

    fn = getattr(_rules_mod, "build_identical_vowel_coalesce_rule", None)
    if fn is None:
        return None
    sig_params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {
        "branch_id": branch_id,
        "rule_index": rule_index,
        "step_order": step_order,
        "time_from_root_ky": time_from_root_ky,
        "inventory_segments": inventory_segments,
    }
    if "min_forms" in sig_params:
        kwargs["min_forms"] = min_forms
    if "syllable_grammar" in sig_params:
        kwargs["syllable_grammar"] = syllable_grammar
    return fn(forms, **kwargs)


def _count_forms_with_identical_vv_in_domain(
    lexicon: Mapping[str, LexemeEntry],
) -> int:
    """Count live forms containing adjacent identical vowels within one ``+``-delimited domain."""
    cnt = 0
    for form in _collect_all_live_forms(lexicon):
        plus_after = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
        slots = form.slots
        found = False
        for i in range(len(slots) - 1):
            if i in plus_after:
                continue
            s_a = slots[i].symbol
            s_b = slots[i + 1].symbol
            if s_a == s_b and _fast_fv(s_a)["syllabic"] == "+":
                found = True
                break
        if found:
            cnt += 1
    return cnt


def _delete_empties_any_root_morph_vowels(
    pre_core: Mapping[str, LexemeEntry],
    post_core: Mapping[str, LexemeEntry],
) -> bool:
    """Return True if any ``ROOT`` / ``COMPOUND_STEM`` morph lost its sole vowel (candidate-only RCD.3)."""
    def _form_emptied_root(pre_f: WordForm, post_f: WordForm) -> bool:
        pre_root_v: dict[str, int] = {}
        pre_root_mids = {
            m.morph_id
            for m in pre_f.morphs
            if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        }
        if not pre_root_mids:
            return False
        for sl in pre_f.slots:
            if sl.morph_id in pre_root_mids and _fast_fv(sl.symbol)["syllabic"] == "+":
                pre_root_v[sl.morph_id] = pre_root_v.get(sl.morph_id, 0) + 1
        if not pre_root_v:
            return False
        post_root_v: dict[str, int] = {}
        for sl in post_f.slots:
            if sl.morph_id in pre_root_v and _fast_fv(sl.symbol)["syllabic"] == "+":
                post_root_v[sl.morph_id] = post_root_v.get(sl.morph_id, 0) + 1
        return any(post_root_v.get(mid, 0) == 0 for mid, pre_cnt in pre_root_v.items() if pre_cnt >= 1)

    for cid, pre_ent in pre_core.items():
        post_ent = post_core.get(cid)
        if post_ent is None:
            continue
        for pre_f, post_f in zip(pre_ent.citation_forms, post_ent.citation_forms):
            if _form_emptied_root(pre_f, post_f):
                return True
        if pre_ent.paradigm is not None and post_ent.paradigm is not None:
            post_by_cid = {c.cell_id: c.form for c in post_ent.paradigm.cells}
            for pre_c in pre_ent.paradigm.cells:
                post_cf = post_by_cid.get(pre_c.cell_id)
                if post_cf is not None and _form_emptied_root(pre_c.form, post_cf):
                    return True
    return False


def _collect_core_and_cell_segment_counts(
    core_lexicon: Mapping[str, LexemeEntry],
    *,
    exclude_fieldwork: bool = True,
) -> Counter[str]:
    """Count distinct core lexemes attesting each segment across citation forms and live cells."""
    counts: Counter[str] = Counter()
    for entry in core_lexicon.values():
        entry_syms: set[str] = set()
        for form in entry.citation_forms:
            if exclude_fieldwork and _is_fieldwork_or_legacy_noise(form):
                continue
            for slot in form.slots:
                sym = (
                    slot.symbol
                    if slot.symbol in BIPA_INVENTORY
                    else canonicalize_bipa_token(slot.symbol)
                )
                entry_syms.add(sym)
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                if exclude_fieldwork and _is_fieldwork_or_legacy_noise(cell.form):
                    continue
                for slot in cell.form.slots:
                    sym = (
                        slot.symbol
                        if slot.symbol in BIPA_INVENTORY
                        else canonicalize_bipa_token(slot.symbol)
                    )
                    entry_syms.add(sym)
        for sym in entry_syms:
            counts[sym] += 1
    return counts


def _rule_family_shannon_entropy(rules: Sequence[ExecutableSoundRule]) -> float:
    """Return Shannon entropy (bits) of ``RuleFamily`` counts across ``rules``."""
    if not rules:
        return 0.0
    counts = Counter(r.rule_family.value for r in rules)
    total = float(len(rules))
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0.0:
            ent -= p * math.log2(p)
    return round(ent, 6)


def _compute_unrecovered_root_phonemes(
    root_core: Mapping[str, LexemeEntry],
    leaf_core_by_id: Mapping[str, Mapping[str, LexemeEntry]],
) -> tuple[str, ...]:
    """Family-level recoverability check (#277 Q3.2): report N00 phonemes (>=3 core tokens)
    that are universally deleted across all cognate leaf forms or lack any surviving distinct
    reflex pattern across the leaves (diagnostic report only, never a regeneration trigger).
    """
    n00_token_counts: Counter[str] = Counter()
    n00_slots_by_seg: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for cid, entry in root_core.items():
        f0 = entry.citation_forms[0]
        for sl in f0.slots:
            sym = canonicalize_bipa_token(sl.symbol)
            n00_token_counts[sym] += 1
            n00_slots_by_seg[sym].append((cid, f0.etymon_id, sl.slot_id))

    candidate_segs = sorted(seg for seg, cnt in n00_token_counts.items() if cnt >= 3)
    if not candidate_segs or not leaf_core_by_id:
        return ()

    # Build per-leaf surviving modal reflex profiles across cognate forms by etymon/slot position.
    leaf_ids = sorted(leaf_core_by_id)
    surviving_profile: dict[str, tuple[str, ...]] = {}
    for seg in candidate_segs:
        per_leaf_reflexes: list[str] = []
        any_surviving_token = False
        for lid in leaf_ids:
            l_lex = leaf_core_by_id[lid]
            reflex_counts: Counter[str] = Counter()
            for cid, root_ety, _sid in n00_slots_by_seg[seg]:
                l_ent = l_lex.get(cid)
                if l_ent is None:
                    continue
                lf = l_ent.citation_forms[0]
                if lf.etymon_id != root_ety or lf.is_loan:
                    continue
                for lsl in lf.slots:
                    if lsl.origin_etymon_id == root_ety or lsl.origin_etymon_id is None:
                        reflex_counts[canonicalize_bipa_token(lsl.symbol)] += 1
            if reflex_counts:
                # Prefer retaining self if attested, else most frequent reflex in cognate forms.
                if seg in reflex_counts:
                    per_leaf_reflexes.append(seg)
                else:
                    per_leaf_reflexes.append(reflex_counts.most_common(1)[0][0])
                any_surviving_token = True
            else:
                per_leaf_reflexes.append("Ø")
        surviving_profile[seg] = tuple(per_leaf_reflexes) if any_surviving_token else ()

    unrecovered = [seg for seg in candidate_segs if not surviving_profile[seg]]
    return tuple(sorted(unrecovered))


def _call_phono_cycle_detector(
    affected_transitions: Sequence[tuple[str, str, str]],
    slot_recent_history: Mapping[str, Sequence[str]],
    *,
    threshold: float = 0.30,
) -> bool:
    """Delegate to ``phonology.rules.rule_causes_slot_trajectory_cycle`` when available."""
    if not affected_transitions or not slot_recent_history:
        return False
    import conlang_cognate_generation.phonology.rules as _rules_mod

    fn = getattr(_rules_mod, "rule_causes_slot_trajectory_cycle", None)
    if fn is not None:
        return bool(fn(affected_transitions, slot_recent_history, threshold=threshold))
    return False


def _call_phono_regenerate_rule(
    rule: ExecutableSoundRule,
    *,
    inventory_segments: Iterable[str] | None = None,
    syllable_grammar: SyllabificationGrammar | None = None,
    tone_map: Mapping[str, str] | None = None,
) -> ExecutableSoundRule:
    """Delegate to ``phonology.rules.regenerate_rule_dsl_and_description`` when available."""
    import conlang_cognate_generation.phonology.rules as _rules_mod

    fn = getattr(_rules_mod, "regenerate_rule_dsl_and_description", None)
    if fn is not None:
        sig_params = inspect.signature(fn).parameters
        kwargs: dict[str, Any] = {"inventory_segments": inventory_segments}
        if "syllable_grammar" in sig_params:
            kwargs["syllable_grammar"] = syllable_grammar
        if "tone_map" in sig_params:
            kwargs["tone_map"] = tone_map
        res = fn(rule, **kwargs)
        if isinstance(res, tuple) and res and isinstance(res[0], ExecutableSoundRule):
            return res[0]
        if isinstance(res, ExecutableSoundRule):
            return res
    return rule


def _collect_live_active_segments(
    core_lexicon: Mapping[str, LexemeEntry],
    inventory: PhonemeInventory,
    *,
    exclude_fieldwork: bool = True,
) -> set[str]:
    """Return complete live attested segment union (``core ∪ marginal ∪ core_lexicon ∪ live paradigm cells``)."""
    return set(inventory.active_segment_set) | _collect_core_and_cell_segments(
        core_lexicon, exclude_fieldwork=exclude_fieldwork
    )


def _collect_core_and_cell_segments(
    core_lexicon: Mapping[str, LexemeEntry],
    *,
    exclude_fieldwork: bool = True,
) -> set[str]:
    """Collect all attested segments across ``core_lexicon`` citation forms and live paradigm cells."""
    segs: set[str] = set()
    for entry in core_lexicon.values():
        for form in entry.citation_forms:
            if exclude_fieldwork and _is_fieldwork_or_legacy_noise(form):
                continue
            for slot in form.slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                segs.add(sym)
        if entry.paradigm is not None:
            cit_cid = entry.paradigm.citation_cell_id
            for cell in entry.paradigm.cells:
                if cell.cell_id == cit_cid:
                    continue
                if exclude_fieldwork and _is_fieldwork_or_legacy_noise(cell.form):
                    continue
                for slot in cell.form.slots:
                    sym = (
                        slot.symbol
                        if slot.symbol in BIPA_INVENTORY
                        else canonicalize_bipa_token(slot.symbol)
                    )
                    segs.add(sym)
    return segs


def _build_exported_node_inventory(
    working_inv: PhonemeInventory,
    core_lexicon: Mapping[str, LexemeEntry],
    *,
    k_thresh: int = 3,
    had_phonological_mutation: bool = True,
    parent_exported_core: Collection[str] | None = None,
) -> PhonemeInventory:
    """Build exported ``node_inventories`` (core) vs ``node_marginal_inventories`` strictly from
    ``core_lexicon ∪ live paradigm cells`` (excluding ``"fieldwork"`` tokens).

    Classification:
    - ``count == 0`` (pool-only): omitted completely from exported inventories (0 phantoms).
    - Already-marginal loan phoneme: promoted to core iff ``lexeme_count >= k_thresh``, else marginal.
    - Loan-only phoneme (0 native slots): core iff ``lexeme_count >= max(2, k_thresh)``, else marginal.
    - Native phoneme: ``lexeme_count >= 2`` -> core; ``lexeme_count == 1`` -> marginal
      (except preserved in core on 0-mutation branches when inherited from ``parent_exported_core``).
    """
    lexeme_counts: Counter[str] = Counter()
    native_lexeme_counts: Counter[str] = Counter()

    for entry in core_lexicon.values():
        entry_all_syms: set[str] = set()
        entry_native_syms: set[str] = set()
        for form in entry.citation_forms:
            if _is_fieldwork_or_legacy_noise(form):
                continue
            for slot in form.slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                entry_all_syms.add(sym)
                if not slot.is_borrowed and not form.is_loan:
                    entry_native_syms.add(sym)
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                if _is_fieldwork_or_legacy_noise(cell.form):
                    continue
                for slot in cell.form.slots:
                    sym = (
                        slot.symbol
                        if slot.symbol in BIPA_INVENTORY
                        else canonicalize_bipa_token(slot.symbol)
                    )
                    entry_all_syms.add(sym)
                    if not slot.is_borrowed and not cell.form.is_loan:
                        entry_native_syms.add(sym)
        for sym in entry_all_syms:
            lexeme_counts[sym] += 1
        for sym in entry_native_syms:
            native_lexeme_counts[sym] += 1

    prev_marg_set = working_inv.marginal_segment_set
    parent_core_set = set(parent_exported_core) if parent_exported_core is not None else set()

    core_cons: set[str] = set()
    core_vows: set[str] = set()
    marg_cons: set[str] = set()
    marg_vows: set[str] = set()

    for sym, cnt in lexeme_counts.items():
        if cnt <= 0:
            continue
        is_v = _fast_fv(sym)["syllabic"] == "+"
        is_loan_only = native_lexeme_counts.get(sym, 0) == 0
        if sym in prev_marg_set:
            to_core = cnt >= int(k_thresh)
        elif is_loan_only:
            to_core = cnt >= max(2, int(k_thresh))
        elif not had_phonological_mutation and parent_exported_core is not None:
            # 0-mutation branch: preserve parent core/marginal partition so pure lexical
            # replacement (e.g. pool_shift) neither drops parent core phonemes nor spuriously
            # promotes a parent marginal phoneme into core.
            to_core = sym in parent_core_set
        elif cnt >= 2:
            to_core = True
        else:
            to_core = False

        if to_core:
            (core_vows if is_v else core_cons).add(sym)
        else:
            (marg_vows if is_v else marg_cons).add(sym)

    if not core_cons:
        if marg_cons:
            core_cons.update(marg_cons)
            marg_cons.clear()
        else:
            core_cons.update(working_inv.consonants)
    if not core_vows:
        if marg_vows:
            core_vows.update(marg_vows)
            marg_vows.clear()
        else:
            core_vows.update(working_inv.vowels)

    if not working_inv.is_tonal:
        return PhonemeInventory(
            consonants=tuple(sorted(core_cons)),
            vowels=tuple(sorted(core_vows)),
            is_tonal=False,
            tone_categories=(),
            tone_realization_map={},
            tone_regime=ToneRegime.ATONAL,
            tone_domain=ToneDomain.NONE,
            affix_tone_policy=working_inv.affix_tone_policy,
            sandhi_regime=SandhiRegime.NONE,
            checked_tone_categories=(),
            checked_opening_map={},
            marginal_consonants=tuple(sorted(marg_cons - core_cons)),
            marginal_vowels=tuple(sorted(marg_vows - core_vows)),
        )
    return PhonemeInventory(
        consonants=tuple(sorted(core_cons)),
        vowels=tuple(sorted(core_vows)),
        is_tonal=True,
        tone_categories=working_inv.tone_categories,
        tone_realization_map=dict(working_inv.tone_realization_map),
        tone_regime=working_inv.tone_regime,
        tone_domain=working_inv.tone_domain,
        affix_tone_policy=working_inv.affix_tone_policy,
        sandhi_regime=working_inv.sandhi_regime,
        checked_tone_categories=working_inv.checked_tone_categories,
        checked_opening_map=dict(working_inv.checked_opening_map),
        marginal_consonants=tuple(sorted(marg_cons - core_cons)),
        marginal_vowels=tuple(sorted(marg_vows - core_vows)),
    )


def _prune_slot_recent_history(
    slot_history: Mapping[str, Sequence[tuple[float, str]]],
    t_now_ky: float,
) -> dict[str, tuple[str, ...]]:
    """Return per-slot recent symbol history within the ``<= 2.0 ky`` / ``<= 4`` rules window."""
    pruned: dict[str, tuple[str, ...]] = {}
    for sid, entries in slot_history.items():
        recent = [
            sym
            for t_h, sym in entries
            if (float(t_now_ky) - float(t_h)) <= _SLOT_HISTORY_WINDOW_KY + 1e-9
        ][-_SLOT_HISTORY_MAX_RULES:]
        if recent:
            pruned[sid] = tuple(recent)
    return pruned


def _extract_slot_transitions_between_lexicons(
    old_lex: Mapping[str, LexemeEntry],
    new_lex: Mapping[str, LexemeEntry],
    edges: Sequence[DerivationEdge] | None = None,
) -> list[tuple[str, str, str]]:
    """Extract ``(slot_id, old_sym, new_sym)`` transitions for cycle checking across core + cells."""
    transitions: list[tuple[str, str, str]] = []
    for cid, old_ent in old_lex.items():
        new_ent = new_lex.get(cid)
        if new_ent is None:
            continue
        pairs: list[tuple[WordForm, WordForm]] = list(
            zip(old_ent.citation_forms, new_ent.citation_forms, strict=False)
        )
        if old_ent.paradigm is not None and new_ent.paradigm is not None:
            old_cells = {c.cell_id: c.form for c in old_ent.paradigm.cells}
            for nc in new_ent.paradigm.cells:
                if nc.cell_id != new_ent.paradigm.citation_cell_id and nc.cell_id in old_cells:
                    pairs.append((old_cells[nc.cell_id], nc.form))
        for old_f, new_f in pairs:
            old_map = {s.slot_id: _strip_stress_marker(s.symbol) for s in old_f.slots}
            new_map = {s.slot_id: _strip_stress_marker(s.symbol) for s in new_f.slots}
            for sid, n_sym in new_map.items():
                o_sym = old_map.get(sid)
                if o_sym is not None and o_sym != n_sym:
                    transitions.append((sid, o_sym, n_sym))
    if edges:
        old_sym_by_sid: dict[str, str] = {}
        new_sym_by_sid: dict[str, str] = {}
        for ent in old_lex.values():
            for f in ent.citation_forms:
                for s in f.slots:
                    old_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
            if ent.paradigm is not None:
                for c in ent.paradigm.cells:
                    for s in c.form.slots:
                        old_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
        for ent in new_lex.values():
            for f in ent.citation_forms:
                for s in f.slots:
                    new_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
            if ent.paradigm is not None:
                for c in ent.paradigm.cells:
                    for s in c.form.slots:
                        new_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
        seen_t = set(transitions)
        for e in edges:
            if not e.source_slot_ids or not e.target_slot_ids:
                continue
            for src_sid in e.source_slot_ids:
                o_sym = old_sym_by_sid.get(src_sid)
                if o_sym is None:
                    continue
                for tgt_sid in e.target_slot_ids:
                    n_sym = new_sym_by_sid.get(tgt_sid)
                    if n_sym is not None and n_sym != o_sym:
                        triple = (src_sid, o_sym, n_sym)
                        if triple not in seen_t:
                            seen_t.add(triple)
                            transitions.append(triple)
    return transitions


def _update_slot_recent_history(
    slot_history: dict[str, list[tuple[float, str]]],
    old_lex: Mapping[str, LexemeEntry],
    new_lex: Mapping[str, LexemeEntry],
    edges: Sequence[DerivationEdge],
    t_ev_ky: float,
) -> None:
    """Update per-slot root-path recent symbol history preserving lineage across SPLIT/COALESCE/etc."""
    old_sym_by_sid: dict[str, str] = {}
    new_sym_by_sid: dict[str, str] = {}
    for ent in old_lex.values():
        for f in ent.citation_forms:
            for s in f.slots:
                old_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
        if ent.paradigm is not None:
            for c in ent.paradigm.cells:
                for s in c.form.slots:
                    old_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
    for ent in new_lex.values():
        for f in ent.citation_forms:
            for s in f.slots:
                new_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)
        if ent.paradigm is not None:
            for c in ent.paradigm.cells:
                for s in c.form.slots:
                    new_sym_by_sid[s.slot_id] = _strip_stress_marker(s.symbol)

    # 1. Propagate lineage history through edges where slot IDs split/coalesce/rename.
    for e in edges:
        if not e.source_slot_ids or not e.target_slot_ids:
            continue
        merged_parent_hist: list[tuple[float, str]] = []
        for src_sid in e.source_slot_ids:
            if src_sid in slot_history:
                merged_parent_hist.extend(slot_history[src_sid])
            o_sym = old_sym_by_sid.get(src_sid)
            if o_sym is not None:
                merged_parent_hist.append((float(t_ev_ky), o_sym))
        if not merged_parent_hist:
            continue
        for tgt_sid in e.target_slot_ids:
            n_sym = new_sym_by_sid.get(tgt_sid)
            if n_sym is None:
                continue
            cur = slot_history.setdefault(tgt_sid, [])
            if tgt_sid not in e.source_slot_ids:
                cur.extend(merged_parent_hist)
            else:
                o_sym = old_sym_by_sid.get(tgt_sid)
                if o_sym is not None and o_sym != n_sym:
                    cur.append((float(t_ev_ky), o_sym))
            # Prune window to <= 2.0 ky and <= 4 most recent transitions.
            slot_history[tgt_sid] = [
                item
                for item in cur
                if (float(t_ev_ky) - float(item[0])) <= _SLOT_HISTORY_WINDOW_KY + 1e-9
            ][-_SLOT_HISTORY_MAX_RULES:]

    # 2. Catch any same-slot_id symbol change even when record_edges=False.
    for sid, n_sym in new_sym_by_sid.items():
        o_sym = old_sym_by_sid.get(sid)
        if o_sym is not None and o_sym != n_sym:
            cur = slot_history.setdefault(sid, [])
            if not cur or cur[-1] != (float(t_ev_ky), o_sym):
                cur.append((float(t_ev_ky), o_sym))
            slot_history[sid] = [
                item
                for item in cur
                if (float(t_ev_ky) - float(item[0])) <= _SLOT_HISTORY_WINDOW_KY + 1e-9
            ][-_SLOT_HISTORY_MAX_RULES:]


def _reindex_chronological_step_orders(
    events: Sequence[SimulationEventTruth],
    rule_truths: Sequence[ChronologicalRuleTruth],
    rule_extensions: Sequence[RuleExtensionRecord],
) -> tuple[
    tuple[SimulationEventTruth, ...],
    tuple[ChronologicalRuleTruth, ...],
    tuple[RuleExtensionRecord, ...],
]:
    """Re-index per-branch ``step_order`` in strict chronological ``(time_from_root_ky, tie)`` order.

    Preserves exact relative causal execution order of all sound rules and prosody events
    while eliminating every ``step_order`` vs ``time_from_root_ky`` inversion across vertical
    rules, borrowing, replacement, and noise events.
    """
    def _event_kind_priority(ev: SimulationEventTruth) -> int:
        if ev.event_kind in ("prosody_shift", "sound_change", "tonogenesis", "tone_drift", "tone_loss"):
            return 0
        if ev.event_kind == "noise" and ev.details.get("noise_channel") == "lexical_diffusion_exception":
            return 1
        if ev.event_kind in ("morphology", "semantic_shift", "borrowing"):
            return 2
        return 3

    by_branch: dict[str, list[tuple[int, SimulationEventTruth]]] = defaultdict(list)
    for orig_idx, ev in enumerate(events):
        by_branch[ev.branch_id].append((orig_idx, ev))

    reindexed_events: list[SimulationEventTruth] = []
    rule_step_map: dict[tuple[str, str], int] = {}
    rule_time_map: dict[tuple[str, str], float] = {}
    rule_aff_count_map: dict[tuple[str, str], int] = {}

    for bid in sorted(by_branch):
        items = by_branch[bid]
        items.sort(
            key=lambda pair: (
                float(pair[1].time_from_root_ky),
                int(pair[1].step_order),
                _event_kind_priority(pair[1]),
                pair[0],
                pair[1].event_id,
            )
        )
        # Assign CRN-invariant dense step_order to vertical spine events (excluding
        # borrowing & noise) so toggling borrowing or noise never shifts vertical
        # rule step_orders, while keeping step_order strictly non-decreasing with
        # time_from_root_ky across ALL events in chronological export order.
        def _is_non_advancing_event(ev_item: SimulationEventTruth) -> bool:
            if ev_item.event_kind in ("noise", "borrowing"):
                return True
            if ev_item.event_kind == "prosody_shift" and ev_item.details.get("reason") in (
                "syllable_grammar_drift",
                "areal_syllable_grammar_convergence",
            ):
                return True
            return False

        last_vert_idx = -1
        for i_ev, (_, ev) in enumerate(items):
            if not _is_non_advancing_event(ev):
                last_vert_idx = i_ev

        next_step = 0
        current_step = 0
        for i_ev, (_, ev) in enumerate(items):
            if not _is_non_advancing_event(ev):
                new_step = next_step
                current_step = new_step
                next_step += 1
            elif i_ev > last_vert_idx:
                new_step = next_step
                current_step = new_step
                next_step += 1
            else:
                # Mid-branch borrowing / lexical-diffusion noise / replay-blockable grammar drift
                # shares the current vertical step_order so subsequent vertical rules stay 100%
                # CRN-invariant and step_order stays monotonically non-decreasing with time_from_root_ky.
                new_step = current_step
            upd_ev = (
                ev
                if ev.step_order == new_step
                else ev.model_copy(update={"step_order": new_step})
            )
            reindexed_events.append(upd_ev)
            if ev.rule_id is not None and ev.event_kind in ("sound_change", "tonogenesis"):
                rule_step_map[(bid, ev.rule_id)] = new_step
                rule_time_map[(bid, ev.rule_id)] = float(ev.time_from_root_ky)
                raw_aff = ev.details.get("affected_form_count")
                rule_aff_count_map[(bid, ev.rule_id)] = (
                    int(raw_aff)
                    if isinstance(raw_aff, int) and not isinstance(raw_aff, bool)
                    else len(ev.affected_form_ids)
                )

    reindexed_rules: list[ChronologicalRuleTruth] = []
    for rt in rule_truths:
        key = (rt.branch_id, rt.rule_id)
        new_step = rule_step_map.get(key, rt.step_order)
        new_t = rule_time_map.get(key, rt.time_from_root_ky)
        new_aff = rule_aff_count_map.get(key, rt.affected_form_count)
        if (
            new_step != rt.step_order
            or abs(new_t - rt.time_from_root_ky) > 1e-12
            or new_aff != rt.affected_form_count
        ):
            reindexed_rules.append(
                rt.model_copy(
                    update={
                        "step_order": new_step,
                        "time_from_root_ky": new_t,
                        "affected_form_count": new_aff,
                    }
                )
            )
        else:
            reindexed_rules.append(rt)

    reindexed_exts: list[RuleExtensionRecord] = []
    for rext in rule_extensions:
        key = (rext.branch_id, rext.rule_id)
        new_step = rule_step_map.get(key, rext.step_order)
        if new_step != rext.step_order:
            reindexed_exts.append(rext.model_copy(update={"step_order": new_step}))
        else:
            reindexed_exts.append(rext)

    reindexed_events.sort(
        key=lambda e: (e.time_from_root_ky, e.branch_id, e.step_order, e.event_id)
    )
    reindexed_rules.sort(
        key=lambda r: (r.time_from_root_ky, r.branch_id, r.step_order, r.rule_id)
    )
    reindexed_exts.sort(key=lambda r: (r.branch_id, r.step_order, r.rule_id))
    return tuple(reindexed_events), tuple(reindexed_rules), tuple(reindexed_exts)


@dataclass(frozen=True)
class SimulationBundleData:
    """In-memory bundle containing all simulated forms, truth ledgers, rules, and oracle."""

    config: SimulationConfig
    phylogeny: SimulatedPhylogeny
    geography: SimulatedGeography
    concept_glosses: dict[str, str]
    leaf_forms: tuple[WordForm, ...]
    leaf_paradigms: tuple[InflectionalParadigm, ...]
    cognate_overrides: dict[tuple[str, str], tuple[str, bool]]
    proto_lexicons: ProtoLexiconTruthFile
    branch_rules: BranchRulesTruthFile
    events: EventsTruthFile
    derivation_traces: DerivationTracesTruthFile
    paradigms: ParadigmTableTruth
    phoneme_classes: PhonemeClassFile
    oracle: IdentifiabilityOracleFile | None
    executable_rules_by_branch: dict[str, tuple[ExecutableSoundRule, ...]]
    node_forms_by_node: dict[str, dict[str, tuple[WordForm, ...]]]
    node_paradigms_by_node: dict[str, dict[str, InflectionalParadigm]]
    node_inventories: dict[str, PhonemeInventory]
    rule_extensions: RuleExtensionsTruthFile | None = None
    typology_tail_events: TypologyTailEventsTruthFile | None = None


@dataclass(frozen=True)
class ExportedBundleResult:
    """Paths and validation summary for an exported SynthPhylo bundle directory."""

    bundle_root: Path
    cldf_result: CLDFExportResult
    sidecar_result: SidecarExportResult
    workbench_result: WorkbenchPayloadResult | None
    validation_report: BundleValidationReport
    blind_leaf_bundle: bool = False
    blind_cldf_result: BlindSolverCLDFExportResult | None = None
    zero_leakage_report: ZeroLeakageAuditReport | None = None


# ---------------------------------------------------------------------------
# Internal Vertical Schedule Records (CRN-invariant Track A -> Track B/C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RecordedVerticalAction:
    """One chronologically stamped vertical operation recorded on Track A."""

    time_ky: float
    step_order: int
    kind: Literal[
        "sound_rule",
        "tone_drift",
        "tone_loss",
        "prosody_shift",
        "clade_affixation",
        "reduplication",
        "boundary_fusion",
        "analogical_leveling",
        "citation_shift",
        "paradigm_feature_shift",
        "lexical_replacement",
    ]
    rule: ExecutableSoundRule | None = None
    tone_map_snapshot: dict[str, str] | None = None
    post_inventory: PhonemeInventory | None = None
    # For tone drift / merger / loss / prosody shift replay:
    tone_drift_details: dict[str, str | int | float | bool | None] | None = None
    tone_loss_details: dict[str, str | int | float | bool | None] | None = None
    prosody_shift_details: dict[str, str | int | float | bool | None] | None = None
    active_stress_system: str | None = None
    # For morphology replay:
    morph_subkey: str | None = None
    morph_dt_eff: float = 0.0
    morph_mean_length: float | None = None
    affix_role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX] | None = None
    affix_segments: tuple[str, ...] | None = None
    affix_target_concept_ids: tuple[str, ...] | None = None
    affix_tone_category: str | None = None
    affix_event_details: dict[str, str | int | float | bool | None] | None = None
    # For diachronic paradigm feature evolution & CRN-isolated morphology replay:
    paradigm_post_templates: ParadigmTemplateSet | None = None
    paradigm_shift_events: tuple[SimulationEventTruth, ...] = ()
    morph_min_cells: int = 0
    analogical_contagion_leveled_cids: frozenset[str] | None = None
    analogical_contagion_migrated_cids: frozenset[str] | None = None
    citation_shift_pos: PartOfSpeech | None = None
    citation_shift_cell_id: str | None = None
    citation_shift_concept_ids: tuple[str, ...] | None = None
    # For lexical replacement replay (exact Track-A replaced core entries):
    replaced_entries: dict[str, LexemeEntry] | None = None
    replacement_pre_etymon_ids: dict[str, str] | None = None
    replacement_edges: tuple[DerivationEdge, ...] = ()
    replacement_events: tuple[SimulationEventTruth, ...] = ()
    # Metadata for sound-rule truth recording:
    rule_truth: ChronologicalRuleTruth | None = None
    rule_event_details: dict[str, str | int | float | bool | None] | None = None


@dataclass
class _TrackABranchRecord:
    """Pre-computed CRN-invariant vertical evolution schedule for one branch."""

    edge: PhyloEdge
    actions: tuple[_RecordedVerticalAction, ...]
    executable_rules: tuple[ExecutableSoundRule, ...]
    rule_truths: tuple[ChronologicalRuleTruth, ...]
    end_inventory: PhonemeInventory
    end_core_lexicon: dict[str, LexemeEntry]
    end_latent_pool: dict[str, LexemeEntry]
    edges: tuple[DerivationEdge, ...]
    events: tuple[SimulationEventTruth, ...]
    end_stress_system: str = "none"
    end_grammar: SyllabificationGrammar = field(default_factory=SyllabificationGrammar)
    rule_extensions: tuple[RuleExtensionRecord, ...] = ()
    tail_events: tuple[TypologyTailEventRecord, ...] = ()
    rejection_reasons: dict[str, int] = field(default_factory=dict)


@dataclass
class _ActiveBranchState:
    """Mutable live lineage state advanced along the global chronological time grid."""

    edge: PhyloEdge
    core_lexicon: dict[str, LexemeEntry]
    inventory: PhonemeInventory
    templates: ParadigmTemplateSet
    prosody_cfg: ProsodyToneConfig
    grammar: SyllabificationGrammar
    action_cursor: int = 0
    step_cursor: int = 0
    borrowed_concepts: set[str] = field(default_factory=set)
    same_branch_borrowed_concepts: set[str] = field(default_factory=set)
    lineage_loan_history: dict[str, set[str]] = field(default_factory=dict)
    concept_loan_counts: dict[str, int] = field(default_factory=dict)
    promoted_core_segments: set[str] = field(default_factory=set)
    had_phonological_mutation: bool = False
    active_citation_cell_by_pos: dict[PartOfSpeech, str] = field(default_factory=dict)
    latent_pool: dict[str, LexemeEntry] = field(default_factory=dict)


def _nativize_segments_to_active_inventory(
    segments: Sequence[str],
    inventory: PhonemeInventory,
    *,
    allowed_codas: Collection[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
) -> tuple[str, ...]:
    """Deterministically nativize any OOV segment outside ``inventory.active_segment_set`` (zero RNG)."""
    active_set = inventory.active_segment_set
    if all(canonicalize_bipa_token(s) in active_set for s in segments):
        return tuple(segments)
    from conlang_cognate_generation.phonology.features import feature_distance

    inv_cons = tuple(sorted(inventory.consonants))
    inv_vows = tuple(sorted(inventory.vowels))
    inv_all = tuple(sorted(active_set))
    coda_pool = (
        tuple(c for c in inv_cons if c in allowed_codas)
        if allowed_codas is not None
        else ()
    )
    out: list[str] = []
    n_seg = len(segments)
    for idx, sym in enumerate(segments):
        c = canonicalize_bipa_token(sym)
        if c in active_set:
            out.append(sym)
            continue
        is_v = _fast_fv(c)["syllabic"] == "+"
        is_coda_pos = (not is_v) and idx == n_seg - 1 and n_seg >= 2
        if is_coda_pos and coda_pool:
            pool = coda_pool
        else:
            pool = (
                inv_vows
                if (is_v and inv_vows)
                else (inv_cons if (not is_v and inv_cons) else inv_all)
            )
        if (
            (not is_v)
            and idx == 0
            and grammar is not None
            and not grammar.allow_initial_geminates
        ):
            non_gem = tuple(cand for cand in pool if _fast_fv(cand)["long"] != "+")
            if non_gem:
                pool = non_gem
        out.append(min(pool, key=lambda cand: (feature_distance(c, cand), cand)))
    return tuple(out)


def _nativize_entry_oov_to_active_inventory(
    entry: LexemeEntry,
    inventory: PhonemeInventory,
    *,
    allowed_codas: Collection[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: Any = None,
) -> LexemeEntry:
    """Replace any slot symbol outside ``inventory.active_segment_set`` with its nearest attested phoneme."""
    active_set = inventory.active_segment_set
    bipa_contains = BIPA_INVENTORY.__contains__

    def _form_has_oov(form: WordForm) -> bool:
        for s in form.slots:
            sym = s.symbol
            tok = sym if bipa_contains(sym) else canonicalize_bipa_token(sym)
            if tok not in active_set:
                return True
        return False

    has_any = any(_form_has_oov(f) for f in entry.citation_forms) or (
        entry.paradigm is not None and any(_form_has_oov(c.form) for c in entry.paradigm.cells)
    )
    if not has_any:
        return entry

    from conlang_cognate_generation.phonology.features import feature_distance

    inv_cons = tuple(sorted(inventory.consonants))
    inv_vows = tuple(sorted(inventory.vowels))
    inv_all = tuple(sorted(active_set))
    coda_pool = (
        tuple(c for c in inv_cons if c in allowed_codas)
        if allowed_codas is not None
        else ()
    )

    def _nearest(sym: str, *, is_coda: bool = False, is_initial: bool = False) -> str:
        c = canonicalize_bipa_token(sym)
        if c in active_set:
            return sym
        is_v = _fast_fv(c)["syllabic"] == "+"
        if (not is_v) and is_coda and coda_pool:
            pool = coda_pool
        else:
            pool = (
                inv_vows
                if (is_v and inv_vows)
                else (inv_cons if (not is_v and inv_cons) else inv_all)
            )
        if (
            (not is_v)
            and is_initial
            and grammar is not None
            and not grammar.allow_initial_geminates
        ):
            non_gem = tuple(cand for cand in pool if _fast_fv(cand)["long"] != "+")
            if non_gem:
                pool = non_gem
        return min(pool, key=lambda cand: (feature_distance(c, cand), cand))

    def _fix_form(form: WordForm) -> WordForm:
        if not _form_has_oov(form):
            return form
        coda_sids: set[str] = set()
        if coda_pool:
            syl_f = form if form.syllables else syllabify_word(form, grammar=grammar)
            for syl in syl_f.syllables:
                coda_sids.update(syl.coda_slot_ids)
        new_slots = tuple(
            s.model_copy(
                update={
                    "symbol": _nearest(
                        s.symbol,
                        is_coda=(s.slot_id in coda_sids),
                        is_initial=(idx_s == 0),
                    )
                }
            )
            for idx_s, s in enumerate(form.slots)
        )
        fixed = form.model_copy(update={"slots": new_slots, "syllables": ()})
        if syllabify_fn is not None:
            fixed = syllabify_fn(fixed)
        elif grammar is not None:
            fixed = syllabify_word(fixed, grammar=grammar)
        return fixed

    new_cits = tuple(_fix_form(f) for f in entry.citation_forms)
    new_par = entry.paradigm
    if new_par is not None:
        new_cells = tuple(
            c.model_copy(update={"form": _fix_form(c.form)}) for c in new_par.cells
        )
        new_par = new_par.model_copy(update={"cells": new_cells})
    return entry.model_copy(update={"citation_forms": new_cits, "paradigm": new_par})


def _attested_core_segments_split(
    lexicon: Mapping[str, LexemeEntry],
    inventory: PhonemeInventory,
    *,
    exclude_all_noise: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(attested_consonants, attested_vowels)`` currently attested in ``lexicon`` (core + live paradigm cells).

    Deterministic (0 RNG draws) so sporadic mutations, cls_archaic metaphony, and paradigm
    feature evolution never resurrect unattested pool/extinct segments. When ``exclude_all_noise``
    is True (default), prefers segments attested on clean (``not form.has_noise``) forms so
    lexical-diffusion or sporadic survivors on noisy words never leak into clean words'
    paradigm metaphony or phonotactic repair (preserving B1 CRN invariance), falling back to
    all non-fieldwork forms if no clean segment of a class remains.
    """
    bipa_contains = BIPA_INVENTORY.__contains__
    inv_c = inventory.consonants
    inv_v = inventory.vowels

    def _scan_remaining(skip_all_noise: bool) -> set[str]:
        remaining = set(inv_c) | set(inv_v)
        discard = remaining.discard
        for ent in lexicon.values():
            for cf in ent.citation_forms:
                if skip_all_noise:
                    if cf.has_noise:
                        continue
                elif cf.noise_channels and "fieldwork" in cf.noise_channels:
                    continue
                for sl in cf.slots:
                    sym = sl.symbol
                    discard(sym if bipa_contains(sym) else canonicalize_bipa_token(sym))
                if not remaining:
                    return remaining
            par = ent.paradigm
            if par is not None:
                for pc in par.cells:
                    pf = pc.form
                    if skip_all_noise:
                        if pf.has_noise:
                            continue
                    elif pf.noise_channels and "fieldwork" in pf.noise_channels:
                        continue
                    for sl in pf.slots:
                        sym = sl.symbol
                        discard(sym if bipa_contains(sym) else canonicalize_bipa_token(sym))
                    if not remaining:
                        return remaining
        return remaining

    rem = _scan_remaining(exclude_all_noise)
    if not rem:
        return inv_c, inv_v
    att_c = tuple(c for c in inv_c if c not in rem)
    att_v = tuple(v for v in inv_v if v not in rem)
    if exclude_all_noise and (not att_c or not att_v):
        rem_fb = _scan_remaining(False)
        if not att_c:
            att_c = tuple(c for c in inv_c if c not in rem_fb)
        if not att_v:
            att_v = tuple(v for v in inv_v if v not in rem_fb)
    return (att_c or inv_c), (att_v or inv_v)


def _replay_live_lexical_replacement_event(
    *,
    cid_r: str,
    ta_entry: LexemeEntry,
    ev_r: SimulationEventTruth,
    ev_edges: Sequence[DerivationEdge],
    pre_ety: str | None,
    st: _ActiveBranchState,
    bid: str,
    config: SimulationConfig,
    priors: BundledPriors,
    branch_syllabify: Any,
) -> tuple[LexemeEntry, SimulationEventTruth, tuple[DerivationEdge, ...]] | None:
    """Replay one Track-A ``lexical_replacement`` event against LIVE Track-B/C ``st.core_lexicon``.

    Iter-6 A1.1: Rebuilds source-referencing mechanisms (``compound``, ``core_colex_shift``
    across colexification / derivation / tone_derivation / compound_derivation) directly from
    live Track-C source entries (preserving morph/affix templates, bare-stem compounding,
    stress, tones, and live synonym retention) while updating event details and derivation
    edges to match Track C's realized surface. Uses only isolated deterministic child RNGs
    if fallback draws are ever needed so downstream Track-C RNG streams have 0 drift.
    """
    mech = str(ev_r.details.get("mechanism") or "")
    # Iter-17 SP-17.2b: Always pop Track A's promoted source_pool_id from Track C's live
    # latent_pool — including when same_branch_borrowed_concepts returns early below — so
    # Track C's st.latent_pool keys remain 100% synchronized with Track A's latent_pool.
    source_pool_id_raw = ev_r.details.get("source_pool_id")
    popped_pool_entry: LexemeEntry | None = None
    if mech == "pool_shift" and isinstance(source_pool_id_raw, str) and source_pool_id_raw:
        popped_pool_entry = st.latent_pool.pop(source_pool_id_raw, None)

    if cid_r in st.same_branch_borrowed_concepts:
        return None

    live_entry = st.core_lexicon.get(cid_r)
    live_old = live_entry.citation_forms[0] if live_entry is not None else None
    target_pos = live_entry.pos if live_entry is not None else ta_entry.pos
    variety_id = st.edge.child_id
    safe_vid = sanitize_id_fragment(variety_id)
    safe_cid = sanitize_id_fragment(cid_r)
    safe_bid = sanitize_id_fragment(bid)

    retained_syn = len(ta_entry.citation_forms) > 1 or bool(ev_r.details.get("retained_synonym"))

    def _attach_live_synonyms(primary_new: WordForm) -> tuple[WordForm, ...]:
        if not retained_syn or live_entry is None:
            return (primary_new,)
        live_syns: list[WordForm] = [primary_new]
        seen_orig_fids = {primary_new.form_id}
        used_new_fids = {primary_new.form_id}
        seen_toks = {primary_new.serialize_tokens()}
        cap = max(2, len(ta_entry.citation_forms))
        for lf in live_entry.citation_forms:
            if len(live_syns) >= cap:
                break
            if lf.form_id in seen_orig_fids or lf.serialize_tokens() in seen_toks:
                continue
            syn_idx = len(live_syns)
            syn_fid = validate_safe_identifier(
                f"F_{safe_vid}_{safe_cid}_syn{syn_idx}", field_name="form_id"
            )
            while syn_fid in used_new_fids:
                syn_idx += 1
                syn_fid = validate_safe_identifier(
                    f"F_{safe_vid}_{safe_cid}_syn{syn_idx}", field_name="form_id"
                )
            lf_v = (
                lf
                if (lf.variety_id == variety_id and lf.form_id == syn_fid)
                else lf.model_copy(update={"variety_id": variety_id, "form_id": syn_fid})
            )
            live_syns.append(lf_v)
            seen_orig_fids.add(lf.form_id)
            used_new_fids.add(syn_fid)
            seen_toks.add(lf_v.serialize_tokens())
        return tuple(live_syns)

    eff_tone_map = st.inventory.tone_realization_map or None
    t_targets = _build_tone_targets_map(
        st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
    )
    eff_domain = st.inventory.tone_domain
    eff_policy = st.inventory.affix_tone_policy
    eff_checked = tuple(st.inventory.checked_tone_categories)
    use_paradigms = st.templates is not None and ta_entry.paradigm is not None

    def _get_attested_cv() -> tuple[tuple[str, ...], tuple[str, ...]]:
        return _attested_core_segments_split(st.core_lexicon, st.inventory)

    def _finalize_entry(
        primary_form: WordForm,
        paradigm_obj: InflectionalParadigm | None,
    ) -> tuple[LexemeEntry, tuple[DerivationEdge, ...]]:
        base_ent = live_entry if live_entry is not None else ta_entry
        ent_out = base_ent.model_copy(
            update={
                "citation_forms": _attach_live_synonyms(primary_form),
                "paradigm": paradigm_obj,
            }
        )
        tc_edges: list[DerivationEdge] = []
        if st.inventory.is_tonal:
            ent_out = _apply_intraword_constraints_to_entry(
                ent_out,
                st.inventory,
                st.prosody_cfg,
                st.grammar,
                emit_edges=True,
                branch_id=bid,
                event_id=ev_r.event_id,
                edge_counter_start=0,
                edges_out=tc_edges,
            )
        return ent_out, tuple(tc_edges)

    if mech == "pool_shift" and popped_pool_entry is not None:
        assert isinstance(source_pool_id_raw, str)
        _, att_v = _get_attested_cv()
        src_pool_form = popped_pool_entry.citation_forms[0]
        proto_pool_etymon_id = src_pool_form.etymon_id
        new_primary_ps, new_paradigm_ps = build_pool_shift_replacement_forms(
            popped_pool_entry,
            target_concept_id=cid_r,
            target_pos=target_pos,
            variety_id=variety_id,
            step_order=ev_r.step_order,
            core_lexicon=st.core_lexicon,
            vowels=att_v,
            paradigm_templates=(st.templates if use_paradigms else None),
            affix_tone_policy=eff_policy,
            tone_realization_map=eff_tone_map,
            tone_targets_map=t_targets,
            checked_tone_categories=eff_checked,
            tone_domain=eff_domain,
            grammar=st.grammar,
            syllabify_fn=branch_syllabify,
            active_citation_cell_by_pos=st.active_citation_cell_by_pos or None,
        )
        ta_primary_fid = ta_entry.citation_forms[0].form_id
        if new_primary_ps.form_id != ta_primary_fid:
            new_primary_ps = new_primary_ps.model_copy(update={"form_id": ta_primary_fid})
            if new_paradigm_ps is not None:
                new_paradigm_ps = new_paradigm_ps.model_copy(
                    update={
                        "cells": tuple(
                            cell.model_copy(update={"form": new_primary_ps})
                            if cell.cell_id == new_paradigm_ps.citation_cell_id
                            else cell
                            for cell in new_paradigm_ps.cells
                        )
                    }
                )
        rebuilt_entry_ps, ps_tc_edges = _finalize_entry(new_primary_ps, new_paradigm_ps)
        final_primary_ps = rebuilt_entry_ps.citation_forms[0]
        upd_det_ps = dict(ev_r.details)
        if live_old is not None:
            upd_det_ps["old_etymon_id"] = live_old.etymon_id
        upd_det_ps["proto_pool_etymon_id"] = proto_pool_etymon_id
        upd_det_ps["retained_synonym"] = len(rebuilt_entry_ps.citation_forms) > 1
        upd_ev_ps = ev_r.model_copy(
            update={
                "affected_form_ids": (final_primary_ps.form_id,),
                "details": upd_det_ps,
            }
        )
        ps_eid = next(
            (e.edge_id for e in ev_edges if e.tag is EdgeTag.SEM_SHIFT),
            f"E_{safe_bid}_{ev_r.step_order}_SEMSHIFT_{safe_cid}",
        )
        rebuilt_edges_ps = (
            DerivationEdge(
                edge_id=ps_eid,
                branch_id=bid,
                event_id=ev_r.event_id,
                tag=EdgeTag.SEM_SHIFT,
                source_form_id=src_pool_form.form_id,
                target_form_id=final_primary_ps.form_id,
                source_slot_ids=tuple(s.slot_id for s in src_pool_form.slots),
                target_slot_ids=tuple(s.slot_id for s in final_primary_ps.slots),
                note=f"pool_shift:{source_pool_id_raw}->{cid_r}:etymon={proto_pool_etymon_id}",
            ),
        )
        return rebuilt_entry_ps, upd_ev_ps, rebuilt_edges_ps + ps_tc_edges

    if mech == "compound":
        left_cid = ev_r.details.get("left_source_concept_id")
        right_cid = ev_r.details.get("right_source_concept_id")
        if not isinstance(left_cid, str) or not isinstance(right_cid, str):
            return None
        # Iter-17 SP-17.2b: Resolve core components from st.core_lexicon AND POOL_* components
        # from Track C's live st.latent_pool so pool-component compounds never import Track-A-only segments.
        left_is_pool = left_cid.startswith("POOL_")
        right_is_pool = right_cid.startswith("POOL_")
        live_left = (
            st.latent_pool.get(left_cid)
            if left_is_pool
            else st.core_lexicon.get(left_cid)
        )
        live_right = (
            st.latent_pool.get(right_cid)
            if right_is_pool
            else st.core_lexicon.get(right_cid)
        )
        if not left_is_pool and live_left is None:
            return None
        if not right_is_pool and live_right is None:
            return None
        if live_left is not None and live_right is not None:
            _, att_v = _get_attested_cv()
            live_left_form = live_left.citation_forms[0]
            live_right_form = live_right.citation_forms[0]
            cmpd_etymon = str(
                ev_r.details.get("new_etymon_id") or ta_entry.citation_forms[0].etymon_id
            )
            cmpd_stem_fid = f"F_{safe_vid}_{safe_cid}_cmpd{ev_r.step_order}"
            cmpd_stem, l_src, l_tgt, r_src, r_tgt = _build_compound_stem_form(
                live_left_form,
                live_right_form,
                new_form_id=cmpd_stem_fid,
                variety_id=variety_id,
                concept_id=cid_r,
                compound_etymon_id=cmpd_etymon,
                left_paradigm=live_left.paradigm,
                right_paradigm=live_right.paradigm,
                grammar=st.grammar,
                available_vowels=att_v,
                tone_realization_map=eff_tone_map,
                tone_targets_map=t_targets,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
                syllabify_fn=branch_syllabify if not use_paradigms else None,
            )
            new_paradigm: InflectionalParadigm | None = None
            if use_paradigms:
                new_paradigm = inflect_stem(
                    cmpd_stem,
                    st.templates.for_pos(target_pos),
                    variety_id=variety_id,
                    concept_id=cid_r,
                    form_id_prefix=cmpd_stem_fid,
                    available_vowels=att_v,
                    affix_tone_policy=eff_policy,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=t_targets,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    grammar=st.grammar,
                    syllabify_fn=branch_syllabify,
                )
                new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
                    st.core_lexicon,
                    target_pos,
                    new_paradigm,
                    active_citation_cell_by_pos=st.active_citation_cell_by_pos or None,
                )
                morph_roles = {m.morph_id: m.role for m in new_primary_form.morphs}
                stem_tgt_sids = tuple(
                    s.slot_id
                    for s in new_primary_form.slots
                    if morph_roles.get(s.morph_id) not in (MorphRole.PREFIX, MorphRole.SUFFIX)
                )
                l_edge_tgt = stem_tgt_sids[: len(l_tgt)]
                r_edge_tgt = stem_tgt_sids[len(l_tgt) : len(l_tgt) + len(r_tgt)]
            else:
                new_primary_form = cmpd_stem
                l_edge_tgt = l_tgt
                r_edge_tgt = r_tgt

            rebuilt_entry, cmpd_tc_edges = _finalize_entry(new_primary_form, new_paradigm)
            final_primary = rebuilt_entry.citation_forms[0]
            cmpd_morph_etymons = {m.etymon_id for m in cmpd_stem.morphs}
            logged_left_etymon = (
                live_left_form.etymon_id
                if live_left_form.etymon_id in cmpd_morph_etymons
                else cmpd_stem.morphs[0].etymon_id
            )
            logged_right_etymon = (
                live_right_form.etymon_id
                if live_right_form.etymon_id in cmpd_morph_etymons
                else cmpd_stem.morphs[-1].etymon_id
            )

            upd_det = dict(ev_r.details)
            if live_old is not None:
                upd_det["old_etymon_id"] = live_old.etymon_id
            upd_det["left_etymon_id"] = logged_left_etymon
            upd_det["right_etymon_id"] = logged_right_etymon
            upd_det["retained_synonym"] = len(rebuilt_entry.citation_forms) > 1
            upd_ev = ev_r.model_copy(
                update={
                    "affected_form_ids": (final_primary.form_id,),
                    "details": upd_det,
                }
            )

            left_eid = next(
                (e.edge_id for e in ev_edges if (e.note or "").startswith("compound_left:")),
                f"E_{safe_bid}_{ev_r.step_order}_COMPOUND_L_{safe_cid}",
            )
            right_eid = next(
                (e.edge_id for e in ev_edges if (e.note or "").startswith("compound_right:")),
                f"E_{safe_bid}_{ev_r.step_order}_COMPOUND_R_{safe_cid}",
            )
            rebuilt_edges = (
                DerivationEdge(
                    edge_id=left_eid,
                    branch_id=bid,
                    event_id=ev_r.event_id,
                    tag=EdgeTag.COMPOUND,
                    source_form_id=live_left_form.form_id,
                    target_form_id=final_primary.form_id,
                    source_slot_ids=l_src,
                    target_slot_ids=l_edge_tgt,
                    note=f"compound_left:{left_cid}:{logged_left_etymon}",
                ),
                DerivationEdge(
                    edge_id=right_eid,
                    branch_id=bid,
                    event_id=ev_r.event_id,
                    tag=EdgeTag.COMPOUND,
                    source_form_id=live_right_form.form_id,
                    target_form_id=final_primary.form_id,
                    source_slot_ids=r_src,
                    target_slot_ids=r_edge_tgt,
                    note=f"compound_right:{right_cid}:{logged_right_etymon}",
                ),
            )
            return rebuilt_entry, upd_ev, rebuilt_edges + cmpd_tc_edges

    if mech == "core_colex_shift":
        src_cid = ev_r.details.get("source_core_concept_id")
        src_ety = ev_r.details.get("source_etymon_id")
        if not isinstance(src_cid, str):
            return None
        if src_cid in st.borrowed_concepts:
            return None
        live_src = st.core_lexicon.get(src_cid)
        if live_src is None:
            return None
        live_src_form = live_src.citation_forms[0]
        if live_src_form.is_loan or (
            isinstance(src_ety, str) and live_src_form.etymon_id != src_ety
        ):
            return None

        submode = str(ev_r.details.get("colex_mode") or "colexification")
        att_c, att_v = _get_attested_cv()
        src_stem = _extract_stem_only_form(
            live_src_form,
            new_form_id=f"F_{safe_vid}_{safe_cid}_cstem{ev_r.step_order}",
            variety_id=variety_id,
            concept_id=cid_r,
            paradigm=live_src.paradigm,
        )
        stem_fid = f"F_{safe_vid}_{safe_cid}_colex{ev_r.step_order}"
        digest = hashlib.sha256(
            f"{config.seed}|trackc_lexrep|{bid}|{ev_r.event_id}".encode("utf-8")
        ).digest()
        local_rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))

        adopted_stem: WordForm
        if submode == "colexification":
            adopted_stem = _clone_form_for_concept(
                src_stem,
                new_form_id=stem_fid,
                variety_id=variety_id,
                concept_id=cid_r,
                syllabify_fn=branch_syllabify if not use_paradigms else None,
            )
        elif submode == "compound_derivation":
            partner_cid = ev_r.details.get("partner_source_concept_id")
            if not isinstance(partner_cid, str) or partner_cid not in st.core_lexicon:
                return None
            live_partner = st.core_lexicon[partner_cid]
            deriv_etymon_id = str(
                ev_r.details.get("derivational_etymon_id")
                or f"ETY_CMPD_{safe_bid}_{ev_r.step_order}_{safe_cid}"
            )
            adopted_stem, _, _, _, _ = _build_compound_stem_form(
                live_src_form,
                live_partner.citation_forms[0],
                new_form_id=stem_fid,
                variety_id=variety_id,
                concept_id=cid_r,
                compound_etymon_id=deriv_etymon_id,
                left_paradigm=live_src.paradigm,
                right_paradigm=live_partner.paradigm,
                grammar=st.grammar,
                available_vowels=att_v,
                tone_realization_map=eff_tone_map,
                tone_targets_map=t_targets,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
                syllabify_fn=branch_syllabify if not use_paradigms else None,
            )
        elif submode == "tone_derivation":
            cloned_td = _clone_form_for_concept(
                src_stem,
                new_form_id=stem_fid,
                variety_id=variety_id,
                concept_id=cid_r,
                syllabify_fn=None,
            )
            desired_tcat = ev_r.details.get("derived_tone_category")
            checked_set_td = set(eff_checked)
            smooth_indices_td = [
                idx
                for idx, t in enumerate(cloned_td.tones)
                if t.tone_category is None
                or (t.tone_category not in checked_set_td and not t.tone_category.upper().startswith("D"))
            ]
            if (
                isinstance(desired_tcat, str)
                and eff_tone_map is not None
                and desired_tcat in eff_tone_map
                and smooth_indices_td
                and cloned_td.tones[smooth_indices_td[-1]].tone_category != desired_tcat
            ):
                pick_idx = smooth_indices_td[-1]
                new_chao = eff_tone_map[desired_tcat]
                new_tgts = (
                    t_targets[desired_tcat]
                    if desired_tcat in t_targets
                    else chao_to_targets(new_chao)
                )
                new_tones_td = list(cloned_td.tones)
                new_tones_td[pick_idx] = cloned_td.tones[pick_idx].model_copy(
                    update={
                        "tone_category": desired_tcat,
                        "surface_chao": new_chao,
                        "targets": new_tgts,
                    }
                )
                adopted_stem = cloned_td.model_copy(update={"tones": tuple(new_tones_td), "syllables": ()})
                if not use_paradigms:
                    adopted_stem = branch_syllabify(adopted_stem)
            else:
                adopted_stem, _ = _build_tone_derived_core_stem_form(
                    src_stem,
                    new_form_id=stem_fid,
                    variety_id=variety_id,
                    concept_id=cid_r,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=t_targets,
                    checked_tone_categories=eff_checked,
                    rng=local_rng,
                    syllabify_fn=branch_syllabify if not use_paradigms else None,
                )
        else:
            # submode == "derivation": preserve Track A's derivational suffix morph template on live Track C stem.
            ta_f0 = ta_entry.citation_forms[0]
            deriv_ety_raw = ev_r.details.get("derivational_etymon_id")
            deriv_m_ta = next(
                (
                    m
                    for m in ta_f0.morphs
                    if (isinstance(deriv_ety_raw, str) and m.etymon_id == deriv_ety_raw)
                    or m.morph_id.endswith("_deriv")
                ),
                None,
            )
            if deriv_m_ta is not None:
                ta_d_slots = [s for s in ta_f0.slots if s.morph_id == deriv_m_ta.morph_id]
                if ta_d_slots:
                    cloned_d = _clone_form_for_concept(
                        src_stem,
                        new_form_id=stem_fid,
                        variety_id=variety_id,
                        concept_id=cid_r,
                        syllabify_fn=None,
                    )
                    safe_sfid = sanitize_id_fragment(stem_fid)
                    d_mid = f"M_{safe_sfid}_deriv"
                    d_morph = deriv_m_ta.model_copy(update={"morph_id": d_mid})
                    d_slot_map: dict[str, str] = {}
                    d_slots: list[SegSlot] = []
                    nat_d_syms = _nativize_segments_to_active_inventory(
                        tuple(ds.symbol for ds in ta_d_slots),
                        st.inventory,
                        allowed_codas=(
                            SINOSPHERE_ALLOWED_CODAS
                            if config.preset is PresetName.TONAL_SINOSPHERE
                            else None
                        ),
                        grammar=st.grammar,
                    )
                    for d_i, (ds, nat_sym) in enumerate(zip(ta_d_slots, nat_d_syms, strict=True)):
                        nsid = f"S_{safe_sfid}_d{d_i}"
                        d_slot_map[ds.slot_id] = nsid
                        d_slots.append(
                            ds.model_copy(
                                update={"slot_id": nsid, "morph_id": d_mid, "symbol": nat_sym}
                            )
                        )
                    join_b = BoundarySlot(
                        boundary_id=f"B_{safe_sfid}_deriv",
                        symbol="-",
                        after_slot_index=len(cloned_d.slots) - 1,
                        left_morph_id=cloned_d.slots[-1].morph_id,
                        right_morph_id=d_mid,
                    )
                    all_t_d = list(cloned_d.tones)
                    for d_ti, t_ta in enumerate(ta_f0.tones):
                        if (
                            t_ta.docked_nucleus_slot_id is not None
                            and t_ta.docked_nucleus_slot_id in d_slot_map
                        ):
                            all_t_d.append(
                                t_ta.model_copy(
                                    update={
                                        "tone_id": f"T_{safe_sfid}_deriv{d_ti}",
                                        "docked_nucleus_slot_id": d_slot_map[t_ta.docked_nucleus_slot_id],
                                    }
                                )
                            )
                    adopted_stem = WordForm(
                        form_id=validate_safe_identifier(stem_fid, field_name="form_id"),
                        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
                        concept_id=validate_safe_identifier(cid_r, field_name="concept_id"),
                        cell_id="citation",
                        slots=cloned_d.slots + tuple(d_slots),
                        boundaries=cloned_d.boundaries + (join_b,),
                        morphs=cloned_d.morphs + (d_morph,),
                        tones=tuple(all_t_d),
                        syllables=(),
                        etymon_id=cloned_d.etymon_id,
                        is_loan=cloned_d.is_loan,
                        loan_event_id=cloned_d.loan_event_id,
                        has_noise=cloned_d.has_noise,
                        noise_channels=cloned_d.noise_channels,
                        lexical_stress_slot_id=cloned_d.lexical_stress_slot_id,
                        lexical_stress_syllable_index=cloned_d.lexical_stress_syllable_index,
                    )
                    if find_phonotactic_violations(adopted_stem.slots, adopted_stem.boundaries, st.grammar):
                        adopted_stem = repair_form_phonotactic_violations(
                            adopted_stem,
                            st.grammar,
                            available_vowels=att_v,
                            tone_realization_map=eff_tone_map,
                            tone_targets_map=t_targets,
                            checked_tone_categories=eff_checked,
                            tone_domain=eff_domain,
                            syllabify_fn=branch_syllabify if not use_paradigms else None,
                        )
                    elif not use_paradigms:
                        adopted_stem = branch_syllabify(adopted_stem)
                else:
                    deriv_m_ta = None
            if deriv_m_ta is None:
                deriv_etymon_id = str(
                    deriv_ety_raw or f"ETY_DERIV_{safe_bid}_{ev_r.step_order}_{safe_cid}"
                )
                adopted_stem = _build_derived_core_stem_form(
                    src_stem,
                    new_form_id=stem_fid,
                    variety_id=variety_id,
                    concept_id=cid_r,
                    deriv_etymon_id=deriv_etymon_id,
                    consonants=att_c,
                    vowels=att_v,
                    rng=local_rng,
                    phonotactic=priors.phonotactic,
                    affix_tone_policy=eff_policy,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=t_targets,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    grammar=st.grammar,
                    syllabify_fn=branch_syllabify if not use_paradigms else None,
                )

        new_par_c: InflectionalParadigm | None = None
        if use_paradigms:
            new_par_c = inflect_stem(
                adopted_stem,
                st.templates.for_pos(target_pos),
                variety_id=variety_id,
                concept_id=cid_r,
                form_id_prefix=stem_fid,
                available_vowels=att_v,
                affix_tone_policy=eff_policy,
                tone_realization_map=eff_tone_map,
                tone_targets_map=t_targets,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
                grammar=st.grammar,
                syllabify_fn=branch_syllabify,
            )
            new_par_c, new_prim_c = _resolve_active_modal_citation_cell(
                st.core_lexicon,
                target_pos,
                new_par_c,
                active_citation_cell_by_pos=st.active_citation_cell_by_pos or None,
            )
        else:
            if find_phonotactic_violations(adopted_stem.slots, adopted_stem.boundaries, st.grammar):
                adopted_stem = repair_form_phonotactic_violations(
                    adopted_stem,
                    st.grammar,
                    available_vowels=att_v,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=t_targets,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    syllabify_fn=branch_syllabify,
                )
            new_prim_c = adopted_stem

        rebuilt_entry, colex_tc_edges = _finalize_entry(new_prim_c, new_par_c)
        final_prim_c = rebuilt_entry.citation_forms[0]
        upd_det_c = dict(ev_r.details)
        if live_old is not None:
            upd_det_c["old_etymon_id"] = live_old.etymon_id
        upd_det_c["source_etymon_id"] = src_stem.etymon_id
        upd_det_c["retained_synonym"] = len(rebuilt_entry.citation_forms) > 1
        upd_ev_c = ev_r.model_copy(
            update={
                "affected_form_ids": (final_prim_c.form_id,),
                "details": upd_det_c,
            }
        )
        colex_eid = (
            ev_edges[0].edge_id
            if ev_edges
            else f"E_{safe_bid}_{ev_r.step_order}_COLEX_{safe_cid}"
        )
        rebuilt_edges_c = (
            DerivationEdge(
                edge_id=colex_eid,
                branch_id=bid,
                event_id=ev_r.event_id,
                tag=EdgeTag.SEM_SHIFT,
                source_form_id=live_src_form.form_id,
                target_form_id=final_prim_c.form_id,
                source_slot_ids=tuple(s.slot_id for s in src_stem.slots),
                target_slot_ids=tuple(s.slot_id for s in final_prim_c.slots),
                note=f"core_colex_shift:from={src_cid}:mode={submode}",
            ),
        )
        return rebuilt_entry, upd_ev_c, rebuilt_edges_c + colex_tc_edges

    # Non-core-source replacement (coinage / legacy pool fallback when root_pool is absent):
    # defensively nativize any Track-A-only OOV segments outside st.inventory.active_segment_set
    # and ALWAYS retain LIVE Track-C synonyms when synonymy fired.
    safe_ta_entry = _nativize_entry_oov_to_active_inventory(
        ta_entry,
        st.inventory,
        allowed_codas=(
            SINOSPHERE_ALLOWED_CODAS
            if config.preset is PresetName.TONAL_SINOSPHERE
            else None
        ),
        grammar=st.grammar,
        syllabify_fn=branch_syllabify,
    )
    rebuilt_entry, noncore_tc_edges = _finalize_entry(
        safe_ta_entry.citation_forms[0], safe_ta_entry.paradigm
    )
    is_diverged = (
        live_old is not None
        and (
            cid_r in st.borrowed_concepts
            or (pre_ety is not None and live_old.etymon_id != pre_ety)
        )
    )
    if is_diverged and live_old is not None:
        upd_det_o = dict(ev_r.details)
        upd_det_o["old_etymon_id"] = live_old.etymon_id
        upd_det_o["retained_synonym"] = len(rebuilt_entry.citation_forms) > 1
        upd_ev_o = ev_r.model_copy(update={"details": upd_det_o})
        upd_edges_o = tuple(
            (
                edge_r.model_copy(
                    update={
                        "source_form_id": live_old.form_id,
                        "source_slot_ids": tuple(s.slot_id for s in live_old.slots),
                    }
                )
                if edge_r.tag in (EdgeTag.SEM_SHIFT, EdgeTag.COMPOUND)
                else edge_r
            )
            for edge_r in ev_edges
        )
        return rebuilt_entry, upd_ev_o, upd_edges_o + noncore_tc_edges

    if bool(ev_r.details.get("retained_synonym")) != (len(rebuilt_entry.citation_forms) > 1):
        upd_det_s = dict(ev_r.details)
        upd_det_s["retained_synonym"] = len(rebuilt_entry.citation_forms) > 1
        return rebuilt_entry, ev_r.model_copy(update={"details": upd_det_s}), tuple(ev_edges) + noncore_tc_edges

    return rebuilt_entry, ev_r, tuple(ev_edges) + noncore_tc_edges


# ---------------------------------------------------------------------------
# Fast Utility Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8192)
def _cldf_frag(raw: str) -> str:
    cleaned = raw.replace("->", "_to_")
    cleaned = _CLDF_SAFE_RE.sub("_", cleaned).strip("_")
    if not cleaned:
        return "X"
    if not cleaned[0].isalnum():
        cleaned = "X_" + cleaned
    return cleaned


def _fast_fv(symbol: str) -> Any:
    fv = BIPA_INVENTORY.get(symbol)
    return fv if fv is not None else get_feature_vector(symbol)


def _rule_could_apply(rule: ExecutableSoundRule, form: WordForm) -> bool:
    """O(1) pre-filter rejecting guaranteed no-op rule applications before full execution."""
    op = rule.operation
    if op in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET):
        return True
    if op is RuleOperation.VOWEL_HARMONY:
        v_cnt = 0
        for s in form.slots:
            if _fast_fv(s.symbol)["syllabic"] == "+":
                v_cnt += 1
                if v_cnt >= 2:
                    return True
        return False

    t_syms = rule.target_symbols
    t_pred = rule.target_predicate
    if t_syms and t_pred:
        sym_set = set(t_syms)
        if not any(s.symbol in sym_set and _fast_fv(s.symbol).matches(t_pred) for s in form.slots):
            return False
    elif t_syms:
        sym_set = set(t_syms)
        if not any(s.symbol in sym_set for s in form.slots):
            return False
    elif t_pred:
        if not any(_fast_fv(s.symbol).matches(t_pred) for s in form.slots):
            return False

    if op in (
        RuleOperation.COALESCE,
        RuleOperation.METATHESIS,
        RuleOperation.COMPENSATORY_LENGTHENING,
    ):
        if len(form.slots) < 2:
            return False
        s2_syms = rule.second_target_symbols
        s2_pred = rule.second_target_predicate
        if s2_syms and s2_pred:
            s2_set = set(s2_syms)
            if not any(s.symbol in s2_set and _fast_fv(s.symbol).matches(s2_pred) for s in form.slots):
                return False
        elif s2_syms:
            s2_set = set(s2_syms)
            if not any(s.symbol in s2_set for s in form.slots):
                return False
        elif s2_pred:
            if not any(_fast_fv(s.symbol).matches(s2_pred) for s in form.slots):
                return False
    return True


_SIM_OBJ_NEW = object.__new__
_SIM_OBJ_SETATTR = object.__setattr__


def _fast_copy_model(obj: Any, **updates: Any) -> Any:
    """Fast immutable clone of a validated frozen ``SynthPhyloModel`` updating named fields."""
    m = _SIM_OBJ_NEW(type(obj))
    d = obj.__dict__.copy()
    d.update(updates)
    _SIM_OBJ_SETATTR(m, "__dict__", d)
    fset = obj.__pydantic_fields_set__
    _SIM_OBJ_SETATTR(
        m,
        "__pydantic_fields_set__",
        fset if updates.keys() <= fset else (fset | updates.keys()),
    )
    _SIM_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _SIM_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _retag_word_form(
    form: WordForm,
    *,
    variety_id: str,
    form_id: str,
) -> WordForm:
    """Clone ``form`` onto a new ``(variety_id, form_id)`` preserving slots/morphs/tones/syllables."""
    return _fast_copy_model(
        form,
        form_id=_cldf_frag(form_id),
        variety_id=_cldf_frag(variety_id),
    )


def _clone_lexeme_for_variety(
    entry: LexemeEntry,
    *,
    variety_id: str,
) -> LexemeEntry:
    """Clone a parent node's ``LexemeEntry`` cleanly onto ``variety_id`` at speciation."""
    vid = _cldf_frag(variety_id)
    cid = _cldf_frag(entry.concept_id)

    if entry.paradigm is not None:
        par = entry.paradigm
        new_cells: list[ParadigmCell] = []
        cit_form: WordForm | None = None
        for cell in par.cells:
            cell_fid = f"F_{vid}_{cid}_{_cldf_frag(cell.cell_id)}"
            cform = _fast_copy_model(cell.form, form_id=cell_fid, variety_id=vid)
            new_cells.append(_fast_copy_model(cell, form=cform))
            if cell.cell_id == par.citation_cell_id:
                cit_form = cform
        new_par = _fast_copy_model(
            par,
            paradigm_id=f"PAR_{vid}_{cid}",
            variety_id=vid,
            cells=tuple(new_cells),
        )
        assert cit_form is not None
        extra_syns = tuple(
            _fast_copy_model(f, form_id=f"F_{vid}_{cid}_syn{idx}", variety_id=vid)
            for idx, f in enumerate(entry.citation_forms[1:], start=1)
        )
        return _fast_copy_model(
            entry,
            citation_forms=(cit_form,) + extra_syns,
            paradigm=new_par,
        )

    new_cits = tuple(
        _fast_copy_model(f, form_id=f"F_{vid}_{cid}_{idx}", variety_id=vid)
        for idx, f in enumerate(entry.citation_forms)
    )
    return _fast_copy_model(entry, citation_forms=new_cits)


def _clone_lexicon_for_variety(
    lexicon: Mapping[str, LexemeEntry],
    *,
    variety_id: str,
) -> dict[str, LexemeEntry]:
    return {
        cid: _clone_lexeme_for_variety(entry, variety_id=variety_id)
        for cid, entry in lexicon.items()
    }


def _ensure_unique_form_ids_for_variety(
    lexicon: Mapping[str, LexemeEntry],
    *,
    variety_id: str,
) -> dict[str, LexemeEntry]:
    """Guarantee every citation and paradigm form_id at a finalized node is CLDF-safe and unique."""
    vid = _cldf_frag(variety_id)
    seen: set[str] = set()
    out: dict[str, LexemeEntry] = {}

    def _mint(base: str) -> str:
        cand = _cldf_frag(base)
        if cand not in seen:
            seen.add(cand)
            return cand
        k = 1
        while f"{cand}_{k}" in seen:
            k += 1
        final = f"{cand}_{k}"
        seen.add(final)
        return final

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        c_frag = _cldf_frag(cid)
        if entry.paradigm is not None:
            par = entry.paradigm
            new_cells: list[ParadigmCell] = []
            cells_changed = False
            cit_form: WordForm | None = None
            for cell in par.cells:
                fid = _mint(f"F_{vid}_{c_frag}_{_cldf_frag(cell.cell_id)}")
                if cell.form.form_id == fid and cell.form.variety_id == vid:
                    cform = cell.form
                    new_cells.append(cell)
                else:
                    cform = _fast_copy_model(cell.form, form_id=fid, variety_id=vid)
                    new_cells.append(_fast_copy_model(cell, form=cform))
                    cells_changed = True
                if cell.cell_id == par.citation_cell_id:
                    cit_form = cform
            assert cit_form is not None
            exp_pid = _cldf_frag(f"PAR_{vid}_{c_frag}")
            if not cells_changed and par.paradigm_id == exp_pid and par.variety_id == vid:
                new_par = par
            else:
                new_par = _fast_copy_model(
                    par,
                    paradigm_id=exp_pid,
                    variety_id=vid,
                    cells=tuple(new_cells),
                )
            extra_syns: list[WordForm] = []
            syns_changed = False
            for idx, syn in enumerate(entry.citation_forms[1:], start=1):
                sfid = _mint(f"F_{vid}_{c_frag}_syn{idx}")
                if syn.form_id == sfid and syn.variety_id == vid:
                    extra_syns.append(syn)
                else:
                    extra_syns.append(_fast_copy_model(syn, form_id=sfid, variety_id=vid))
                    syns_changed = True
            if (
                new_par is par
                and not syns_changed
                and entry.citation_forms[0] is cit_form
            ):
                out[cid] = entry
            else:
                out[cid] = _fast_copy_model(
                    entry,
                    citation_forms=(cit_form,) + tuple(extra_syns),
                    paradigm=new_par,
                )
        else:
            new_cits: list[WordForm] = []
            cits_changed = False
            for idx, form in enumerate(entry.citation_forms):
                fid = _mint(f"F_{vid}_{c_frag}_{idx}")
                if form.form_id == fid and form.variety_id == vid:
                    new_cits.append(form)
                else:
                    new_cits.append(_fast_copy_model(form, form_id=fid, variety_id=vid))
                    cits_changed = True
            out[cid] = entry if not cits_changed else _fast_copy_model(entry, citation_forms=tuple(new_cits))
    return out


def _mean_lexicon_segment_length(lexicon: Mapping[str, LexemeEntry]) -> float:
    """Return mean skeletal segment length across primary citation forms."""
    if not lexicon:
        return 0.0
    return sum(len(entry.citation_forms[0].slots) for entry in lexicon.values()) / float(len(lexicon))


def _is_fieldwork_or_legacy_noise(form: WordForm) -> bool:
    """Return True iff ``form`` carries fieldwork transcription noise or legacy untyped ``has_noise``."""
    return bool(form.has_fieldwork_noise or (form.has_noise and not form.noise_channels))


def _templates_have_oov_segments(
    templates: ParadigmTemplateSet,
    inv_segments: Collection[str],
) -> bool:
    """Return True iff any paradigm affix segment is missing from ``inv_segments``."""
    for pos in templates.templates:
        for tmpl in templates.classes_for_pos(pos):
            for cell in tmpl.cells:
                if any(canonicalize_bipa_token(s) not in inv_segments for s in cell.segments):
                    return True
                if cell.post_vowel_segments and any(
                    canonicalize_bipa_token(s) not in inv_segments
                    for s in cell.post_vowel_segments
                ):
                    return True
    return False


def _is_onset_obstruent_devoicing_rule(rule: ExecutableSoundRule) -> bool:
    """Return True iff ``rule`` devoices voiced obstruent onsets (candidate for registrogenesis)."""
    if rule.operation is not RuleOperation.SUBSTITUTE:
        return False
    if rule.syllable_position not in ("any", "onset", "word_initial"):
        return False
    if rule.feature_delta.get("voice") == "-":
        tp = rule.target_predicate
        if tp.get("voice") == "+" and tp.get("syllabic") != "+":
            return True
        if rule.target_symbols and any(
            _fast_fv(s)["syllabic"] == "-"
            and _fast_fv(s)["sonorant"] == "-"
            and _fast_fv(s)["voice"] == "+"
            for s in rule.target_symbols
        ):
            return True
    if rule.explicit_mapping:
        devoiced_pairs = 0
        for src, dst in rule.explicit_mapping.items():
            fv_s = _fast_fv(src)
            fv_d = _fast_fv(dst)
            if (
                fv_s["syllabic"] == "-"
                and fv_s["sonorant"] == "-"
                and fv_s["voice"] == "+"
                and fv_d["voice"] == "-"
            ):
                devoiced_pairs += 1
        if devoiced_pairs >= 2:
            return True
    return False


def _lexicon_has_voiced_obstruent_onset(
    lexicon: Mapping[str, LexemeEntry],
    grammar: SyllabificationGrammar,
) -> bool:
    """Return True iff at least one citation form in ``lexicon`` contains a voiced obstruent onset."""
    for entry in lexicon.values():
        f = entry.citation_forms[0]
        if f.syllables:
            slot_by_id = {s.slot_id: s for s in f.slots}
            for syl in f.syllables:
                for oid in syl.onset_slot_ids:
                    sl = slot_by_id.get(oid)
                    if sl is not None:
                        fv = _fast_fv(sl.symbol)
                        if fv["syllabic"] == "-" and fv["sonorant"] == "-" and fv["voice"] == "+":
                            return True
        elif f.slots:
            for sl in f.slots:
                fv0 = _fast_fv(sl.symbol)
                if fv0["syllabic"] == "+":
                    break
                if fv0["sonorant"] == "-" and fv0["voice"] == "+":
                    return True
    _ = grammar
    return False


def _nativize_lexicon_oov_segments(
    lexicon: Mapping[str, LexemeEntry],
    inventory: PhonemeInventory,
    *,
    allowed_codas: Collection[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
) -> dict[str, LexemeEntry]:
    """Replace any out-of-inventory segment in ``lexicon`` with its nearest live same-syllabicity phoneme."""
    from conlang_cognate_generation.phonology.features import feature_distance

    inv_set = inventory.segment_set
    inv_cons = tuple(sorted(inventory.consonants))
    inv_vows = tuple(sorted(inventory.vowels))
    inv_all = tuple(sorted(inv_set))
    coda_pool = (
        tuple(c for c in inv_cons if c in allowed_codas)
        if allowed_codas is not None
        else ()
    )

    def _nearest(sym: str, *, is_coda: bool = False, is_initial: bool = False) -> str:
        c = canonicalize_bipa_token(sym)
        if c in inv_set:
            if not (
                is_initial
                and grammar is not None
                and not grammar.allow_initial_geminates
                and _fast_fv(c)["syllabic"] == "-"
                and _fast_fv(c)["long"] == "+"
            ):
                return c
        is_v = _fast_fv(c)["syllabic"] == "+"
        if (not is_v) and is_coda and coda_pool:
            pool = coda_pool
        else:
            pool = inv_vows if (is_v and inv_vows) else (inv_cons if (not is_v and inv_cons) else inv_all)
        if (
            (not is_v)
            and is_initial
            and grammar is not None
            and not grammar.allow_initial_geminates
        ):
            non_gem_pool = tuple(cand for cand in pool if _fast_fv(cand)["long"] != "+")
            if non_gem_pool:
                pool = non_gem_pool
        return min(pool, key=lambda cand: (feature_distance(c, cand), cand))

    def _fix_form(form: WordForm) -> WordForm:
        has_oov = any(canonicalize_bipa_token(s.symbol) not in inv_set for s in form.slots)
        has_bad_ig = (
            grammar is not None
            and not grammar.allow_initial_geminates
            and bool(form.slots)
            and _fast_fv(form.slots[0].symbol)["syllabic"] == "-"
            and _fast_fv(form.slots[0].symbol)["long"] == "+"
        )
        if not has_oov and not has_bad_ig:
            return form
        coda_sids: set[str] = set()
        if coda_pool:
            syl_f = form if form.syllables else syllabify_word(form, grammar=grammar)
            for syl in syl_f.syllables:
                coda_sids.update(syl.coda_slot_ids)
        new_slots = tuple(
            s.model_copy(
                update={
                    "symbol": _nearest(
                        s.symbol,
                        is_coda=(s.slot_id in coda_sids),
                        is_initial=(idx_s == 0),
                    )
                }
            )
            for idx_s, s in enumerate(form.slots)
        )
        return form.model_copy(update={"slots": new_slots})

    out: dict[str, LexemeEntry] = {}
    for cid, entry in lexicon.items():
        new_cits = tuple(_fix_form(f) for f in entry.citation_forms)
        new_par = entry.paradigm
        if new_par is not None:
            new_cells = tuple(c.model_copy(update={"form": _fix_form(c.form)}) for c in new_par.cells)
            new_par = new_par.model_copy(update={"cells": new_cells})
        out[cid] = entry.model_copy(update={"citation_forms": new_cits, "paradigm": new_par})
    return out


def _refresh_inventory_from_lexicon(
    prev_inventory: PhonemeInventory,
    core_lexicon: Mapping[str, LexemeEntry],
    latent_pool: Mapping[str, LexemeEntry] | None = None,
    *,
    preserve_prev_segments: bool = False,
    exclude_noisy_forms: bool = True,
    is_tonal: bool | None = None,
    tone_categories: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_regime: ToneRegime | None = None,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    sandhi_regime: SandhiRegime | None = None,
    checked_tone_categories: Sequence[str] | None = None,
    checked_opening_map: Mapping[str, str] | None = None,
) -> PhonemeInventory:
    """Update attested consonant/vowel sets while preserving all 6 v0.2 tonal metadata fields.

    When ``preserve_prev_segments=True`` (e.g. branches with zero phonological mutations or
    pure tonal events), previous inventory segments are retained so non-phonological lexical
    replacements never cause phantom phoneme drops (S7). When ``exclude_noisy_forms=True``,
    ONLY fieldwork transcription slips (``"fieldwork" in form.noise_channels`` or legacy
    untyped ``has_noise=True`` with empty ``noise_channels``) are excluded so fieldwork typos
    never pollute ``node_inventories``, while living ``"diffusion"`` and ``"sporadic"`` forms
    stay properly accounted for.
    """
    cons: set[str] = set(prev_inventory.consonants) if preserve_prev_segments else set()
    vows: set[str] = set(prev_inventory.vowels) if preserve_prev_segments else set()
    marginal_only = prev_inventory.marginal_segment_set - prev_inventory.segment_set
    for entry in core_lexicon.values():
        for form in entry.citation_forms:
            if exclude_noisy_forms and _is_fieldwork_or_legacy_noise(form):
                continue
            for slot in form.slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                if sym in marginal_only:
                    continue
                if _fast_fv(sym)["syllabic"] == "+":
                    vows.add(sym)
                else:
                    cons.add(sym)
        if entry.paradigm is not None:
            cit_cid = entry.paradigm.citation_cell_id
            for cell in entry.paradigm.cells:
                if cell.cell_id == cit_cid:
                    continue
                if exclude_noisy_forms and _is_fieldwork_or_legacy_noise(cell.form):
                    continue
                for slot in cell.form.slots:
                    sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                    if sym in marginal_only:
                        continue
                    if _fast_fv(sym)["syllabic"] == "+":
                        vows.add(sym)
                    else:
                        cons.add(sym)
    if latent_pool is not None:
        for entry in latent_pool.values():
            pool_form = entry.citation_forms[0]
            if exclude_noisy_forms and _is_fieldwork_or_legacy_noise(pool_form):
                continue
            for slot in pool_form.slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                if sym in marginal_only:
                    continue
                if _fast_fv(sym)["syllabic"] == "+":
                    vows.add(sym)
                else:
                    cons.add(sym)
            if entry.paradigm is not None:
                for cell in entry.paradigm.cells:
                    if exclude_noisy_forms and _is_fieldwork_or_legacy_noise(cell.form):
                        continue
                    for slot in cell.form.slots:
                        sym = (
                            slot.symbol
                            if slot.symbol in BIPA_INVENTORY
                            else canonicalize_bipa_token(slot.symbol)
                        )
                        if sym in marginal_only:
                            continue
                        if _fast_fv(sym)["syllabic"] == "+":
                            vows.add(sym)
                        else:
                            cons.add(sym)
    if not cons:
        cons = set(prev_inventory.consonants)
    if not vows:
        vows = set(prev_inventory.vowels)

    eff_tonal = prev_inventory.is_tonal if is_tonal is None else bool(is_tonal)
    if not eff_tonal:
        return PhonemeInventory(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=False,
            tone_categories=(),
            tone_realization_map={},
            tone_regime=ToneRegime.ATONAL,
            tone_domain=ToneDomain.NONE,
            affix_tone_policy=(
                affix_tone_policy if affix_tone_policy is not None else AffixTonePolicy.TONELESS
            ),
            sandhi_regime=SandhiRegime.NONE,
            checked_tone_categories=(),
            checked_opening_map={},
            marginal_consonants=prev_inventory.marginal_consonants,
            marginal_vowels=prev_inventory.marginal_vowels,
        )
    return PhonemeInventory(
        consonants=tuple(sorted(cons)),
        vowels=tuple(sorted(vows)),
        is_tonal=True,
        tone_categories=(
            prev_inventory.tone_categories if tone_categories is None else tuple(tone_categories)
        ),
        tone_realization_map=(
            dict(prev_inventory.tone_realization_map)
            if tone_realization_map is None
            else dict(tone_realization_map)
        ),
        tone_regime=prev_inventory.tone_regime if tone_regime is None else tone_regime,
        tone_domain=prev_inventory.tone_domain if tone_domain is None else tone_domain,
        affix_tone_policy=(
            prev_inventory.affix_tone_policy if affix_tone_policy is None else affix_tone_policy
        ),
        sandhi_regime=prev_inventory.sandhi_regime if sandhi_regime is None else sandhi_regime,
        checked_tone_categories=(
            prev_inventory.checked_tone_categories
            if checked_tone_categories is None
            else tuple(checked_tone_categories)
        ),
        checked_opening_map=(
            dict(prev_inventory.checked_opening_map)
            if checked_opening_map is None
            else dict(checked_opening_map)
        ),
        marginal_consonants=prev_inventory.marginal_consonants,
        marginal_vowels=prev_inventory.marginal_vowels,
    )


def _compute_kept_marginal_segments(
    *,
    prev_core: set[str] | frozenset[str],
    prev_marginal: set[str] | frozenset[str],
    live_syms: set[str] | frozenset[str],
    c_trans: Collection[tuple[str, str]] = (),
    promoted_core: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Compute post-step marginal segments without demoting core phonemes on marginal->core mergers (Iter-14 SP-1).

    - Any segment already in ``prev_core`` is never demoted into marginal by a ``marginal -> core``
      merger (e.g. ``ts > s`` when ``s`` is inherited core).
    - Any segment fed by a native core segment (``core_fed``) is promoted to core even if it was
      previously marginal (``core -> marginal`` merger).
    """
    core_fed = {dst for src, dst in c_trans if src in prev_core}
    kept_marginal = (
        ((set(prev_marginal) & set(live_syms)) - core_fed)
        | (
            {dst for src, dst in c_trans if src in prev_marginal and dst in live_syms}
            - (set(prev_core) | core_fed)
        )
    )
    return kept_marginal - set(promoted_core)


def _encode_tone_inventory_details(
    inv: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig | None = None,
) -> dict[str, str | int | float | bool | None]:
    """Serialize tonal metadata into flat scalar event details for lossless Oracle & FRE replay."""
    eff_pcfg = prosody_cfg if prosody_cfg is not None else ProsodyToneConfig()
    return {
        "tone_regime": inv.tone_regime.value,
        "tone_domain": inv.tone_domain.value,
        "affix_tone_policy": inv.affix_tone_policy.value,
        "sandhi_regime": inv.sandhi_regime.value,
        "tone_categories": ",".join(inv.tone_categories) if inv.tone_categories else None,
        "tone_map_json": (
            json.dumps(dict(inv.tone_realization_map), sort_keys=True, ensure_ascii=False)
            if inv.tone_realization_map
            else None
        ),
        "checked_tone_categories": (
            ",".join(inv.checked_tone_categories) if inv.checked_tone_categories else None
        ),
        "checked_opening_map_json": (
            json.dumps(dict(inv.checked_opening_map), sort_keys=True, ensure_ascii=False)
            if inv.checked_opening_map
            else None
        ),
        "tone_constraint_config_json": json.dumps(
            build_tone_constraint_config(inv, eff_pcfg),
            sort_keys=True,
            ensure_ascii=False,
        ),
    }


def _apply_intraword_constraints_to_entry(
    entry: LexemeEntry,
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
    *,
    emit_edges: bool = False,
    branch_id: str = "branch",
    event_id: str = "ev_sandhi",
    edge_counter_start: int = 0,
    edges_out: list[DerivationEdge] | None = None,
) -> LexemeEntry:
    """Apply deterministic 4-pass intra-word tone constraints across all forms in ``entry``."""
    if not inventory.is_tonal:
        return entry
    should_emit = bool(emit_edges and edges_out is not None)
    e_idx = edge_counter_start
    changed = False
    if entry.paradigm is not None:
        par = entry.paradigm
        new_cells: list[ParadigmCell] = []
        new_cit_form: WordForm | None = None
        for cell in par.cells:
            cf, c_edges = apply_intraword_tone_constraints(
                cell.form,
                inventory,
                prosody_cfg,
                grammar=grammar,
                emit_edges=should_emit,
                branch_id=branch_id,
                event_id=event_id,
                source_form_id=cell.form.form_id,
                target_form_id=cell.form.form_id,
                edge_counter_start=e_idx,
            )
            if should_emit and c_edges and edges_out is not None:
                edges_out.extend(c_edges)
                e_idx += len(c_edges)
            if cf is not cell.form:
                changed = True
                new_cells.append(cell.model_copy(update={"form": cf}))
            else:
                new_cells.append(cell)
            if cell.cell_id == par.citation_cell_id:
                new_cit_form = cf
        assert new_cit_form is not None
        new_syns: list[WordForm] = []
        for syn in entry.citation_forms[1:]:
            sf, s_edges = apply_intraword_tone_constraints(
                syn,
                inventory,
                prosody_cfg,
                grammar=grammar,
                emit_edges=should_emit,
                branch_id=branch_id,
                event_id=event_id,
                source_form_id=syn.form_id,
                target_form_id=syn.form_id,
                edge_counter_start=e_idx,
            )
            if should_emit and s_edges and edges_out is not None:
                edges_out.extend(s_edges)
                e_idx += len(s_edges)
            if sf is not syn:
                changed = True
            new_syns.append(sf)
        if not changed:
            return entry
        return entry.model_copy(
            update={
                "citation_forms": (new_cit_form,) + tuple(new_syns),
                "paradigm": par.model_copy(update={"cells": tuple(new_cells)}),
            }
        )
    new_cits: list[WordForm] = []
    for f in entry.citation_forms:
        nf, f_edges = apply_intraword_tone_constraints(
            f,
            inventory,
            prosody_cfg,
            grammar=grammar,
            emit_edges=should_emit,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=f.form_id,
            target_form_id=f.form_id,
            edge_counter_start=e_idx,
        )
        if should_emit and f_edges and edges_out is not None:
            edges_out.extend(f_edges)
            e_idx += len(f_edges)
        if nf is not f:
            changed = True
        new_cits.append(nf)
    if not changed:
        return entry
    return entry.model_copy(update={"citation_forms": tuple(new_cits)})


def _apply_intraword_constraints_to_lexicon_subset(
    lexicon: dict[str, LexemeEntry],
    concept_ids: Sequence[str],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar,
    *,
    emit_edges: bool = False,
    branch_id: str = "branch",
    event_id: str = "ev_sandhi",
    events: Sequence[SimulationEventTruth] = (),
    edges_out: list[DerivationEdge] | None = None,
) -> dict[str, LexemeEntry]:
    """Apply deterministic intra-word tone constraints to specified concepts in ``lexicon``."""
    if not inventory.is_tonal or not concept_ids:
        return lexicon
    should_emit = bool(emit_edges and edges_out is not None)
    ev_id_by_cid: dict[str, str] = {}
    default_ev_id = events[0].event_id if events else event_id
    for ev_item in events:
        for cid_item in ev_item.affected_concept_ids:
            ev_id_by_cid.setdefault(cid_item, ev_item.event_id)
    counters_by_ev: dict[str, int] = {}
    out = dict(lexicon)
    for cid in concept_ids:
        if cid in out:
            cid_ev_id = ev_id_by_cid.get(cid, default_ev_id)
            cur_start = counters_by_ev.get(cid_ev_id, 0)
            before_n = len(edges_out) if edges_out is not None else 0
            out[cid] = _apply_intraword_constraints_to_entry(
                out[cid],
                inventory,
                prosody_cfg,
                grammar,
                emit_edges=should_emit,
                branch_id=branch_id,
                event_id=cid_ev_id,
                edge_counter_start=cur_start,
                edges_out=edges_out,
            )
            if should_emit and edges_out is not None:
                added_n = len(edges_out) - before_n
                counters_by_ev[cid_ev_id] = cur_start + added_n
    return out


_SUBST_RESOLVE_CACHE: dict[tuple[str, tuple[tuple[str, str], ...], bool], str | None] = {}


def _build_tone_targets_map(
    tone_realization_map: Mapping[str, str] | None,
    max_targets: int,
) -> dict[str, tuple[ToneLevelVal, ...]] | None:
    """Convert a Chao realization map into autosegmental H/M/L targets per category."""
    if not tone_realization_map:
        return None
    return {
        cat: chao_to_targets(chao, max_targets=max_targets)
        for cat, chao in tone_realization_map.items()
    }


def _has_adjacent_consonants(slots: Sequence[SegSlot]) -> bool:
    """Return True if ``slots`` contains any adjacent non-syllabic (CC) cluster."""
    prev_c = False
    for slot in slots:
        is_c = _fast_fv(slot.symbol)["syllabic"] != "+"
        if is_c and prev_c:
            return True
        prev_c = is_c
    return False


_SIM_OBJ_NEW = object.__new__
_SIM_OBJ_SETATTR = object.__setattr__


def _clone_slot_symbol_sim(slot: SegSlot, symbol: str) -> SegSlot:
    m = _SIM_OBJ_NEW(SegSlot)
    d = slot.__dict__.copy()
    d["symbol"] = symbol
    _SIM_OBJ_SETATTR(m, "__dict__", d)
    _SIM_OBJ_SETATTR(m, "__pydantic_fields_set__", slot.__pydantic_fields_set__.copy())
    _SIM_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _SIM_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _clone_form_sim(
    form: WordForm,
    *,
    slots: tuple[SegSlot, ...] | None = None,
    tones: tuple[ToneAuto, ...] | None = None,
    syllables: tuple[Any, ...] | None = None,
) -> WordForm:
    m = _SIM_OBJ_NEW(WordForm)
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
    _SIM_OBJ_SETATTR(m, "__dict__", d)
    _SIM_OBJ_SETATTR(m, "__pydantic_fields_set__", fset)
    _SIM_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _SIM_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _fast_apply_substitute_sim(
    form: WordForm,
    rule: ExecutableSoundRule,
    *,
    branch_id: str,
    event_id: str,
    record_edges: bool,
    grammar: SyllabificationGrammar,
    stress_system: Any,
    edge_offset: int = 0,
) -> tuple[WordForm, list[DerivationEdge], bool]:
    """Fast 1-to-1 SUBSTITUTE path matching ``apply_rule_to_form`` identically."""
    slots = form.slots
    n = len(slots)
    cuts: tuple[int, ...] = (
        tuple(sorted(b.after_slot_index for b in form.boundaries if b.symbol == "+"))
        if (rule.respect_compound_boundary and form.boundaries)
        else ()
    )
    exp_map = rule.explicit_mapping
    t_syms = set(rule.target_symbols) if rule.target_symbols else None
    t_pred = rule.target_predicate
    l_pred = rule.left_context_predicate
    r_pred = rule.right_context_predicate
    pos = rule.syllable_position

    changed = False
    need_resyl = False
    need_cc_resyl = False
    new_slots: list[SegSlot] | None = None
    edges: list[DerivationEdge] = []
    dom_surviving_vowels: dict[tuple[int, int], int] = {}

    for idx, slot in enumerate(slots):
        sym = slot.symbol
        new_sym = exp_map.get(sym)
        if new_sym is None or new_sym == sym:
            continue
        if t_syms is not None and sym not in t_syms:
            continue
        if t_pred and not _fast_fv(sym).matches(t_pred):
            continue
        dom_start = 0
        dom_end = n - 1
        if cuts:
            for c in cuts:
                if c < idx:
                    dom_start = c + 1
                else:
                    dom_end = c
                    break
        left_sym = slots[idx - 1].symbol if idx > dom_start else None
        right_sym = slots[idx + 1].symbol if idx < dom_end else None

        if pos is not None:
            if pos == "word_initial" and idx != dom_start:
                continue
            if pos == "word_final" and idx != dom_end:
                continue
            if pos == "intervocalic" and (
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

        old_fv = _fast_fv(sym)
        new_fv = _fast_fv(new_sym)
        old_v = old_fv["syllabic"] == "+"
        new_v = new_fv["syllabic"] == "+"
        if old_v and not new_v:
            dkey = (dom_start, dom_end)
            sv = dom_surviving_vowels.get(dkey, -1)
            if sv < 0:
                sv = sum(
                    1
                    for s in slots[dom_start : dom_end + 1]
                    if _fast_fv(s.symbol)["syllabic"] == "+"
                )
            if sv <= 1:
                continue
            dom_surviving_vowels[dkey] = sv - 1
        elif not old_v and new_v:
            dkey = (dom_start, dom_end)
            if dkey in dom_surviving_vowels:
                dom_surviving_vowels[dkey] += 1

        if old_v != new_v or old_fv["long"] != new_fv["long"]:
            need_resyl = True
        elif sonority_rank(sym) != sonority_rank(new_sym) or grammar.is_medial_segment(sym) != grammar.is_medial_segment(new_sym):
            need_cc_resyl = True
        if new_slots is None:
            new_slots = list(slots)
        new_slots[idx] = _clone_slot_symbol_sim(slot, new_sym)
        changed = True
        if record_edges:
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_e{edge_offset + len(edges):04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.SUB,
                    source_form_id=form.form_id,
                    target_form_id=form.form_id,
                    source_slot_ids=(slot.slot_id,),
                    target_slot_ids=(slot.slot_id,),
                    note=f"{rule.rule_id}:{sym}>{new_sym}",
                )
            )

    if not changed:
        return form, edges, False
    assert new_slots is not None
    out_form = _clone_form_sim(form, slots=tuple(new_slots))
    if need_resyl or not out_form.syllables or (need_cc_resyl and _has_adjacent_consonants(new_slots)):
        out_form = syllabify_word(out_form, grammar=grammar, stress_system=stress_system)
    return out_form, edges, True


def _precompile_substitute_rule_for_lexicon(
    rule: ExecutableSoundRule,
    lexicon: Mapping[str, LexemeEntry],
) -> ExecutableSoundRule:
    """Pre-resolve ``feature_delta`` mappings once for attested segments in ``lexicon``."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not rule.feature_delta or rule.explicit_mapping:
        return rule
    from conlang_cognate_generation.phonology.rules import _resolve_substitute_symbol

    attested: set[str] = set()
    for entry in lexicon.values():
        for form in entry.citation_forms:
            for slot in form.slots:
                attested.add(slot.symbol)
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                for slot in cell.form.slots:
                    attested.add(slot.symbol)

    resolved_map = dict(rule.explicit_mapping)
    t_syms = set(rule.target_symbols) if rule.target_symbols else None
    t_pred = rule.target_predicate
    delta_key = tuple(sorted(rule.feature_delta.items()))
    allow_fb = bool(rule.allow_nearest_fallback)
    changed = False
    for sym in attested:
        if sym in resolved_map:
            continue
        if t_syms is not None and sym not in t_syms:
            continue
        if t_pred and not _fast_fv(sym).matches(t_pred):
            continue
        ckey = (sym, delta_key, allow_fb)
        if ckey in _SUBST_RESOLVE_CACHE:
            out_sym = _SUBST_RESOLVE_CACHE[ckey]
        else:
            out_sym = _resolve_substitute_symbol(sym, rule)
            _SUBST_RESOLVE_CACHE[ckey] = out_sym
        if out_sym is not None:
            resolved_map[sym] = out_sym
            changed = True
    if not changed:
        return rule
    return ExecutableSoundRule(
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


def _strip_stress_marker(sym: str) -> str:
    return sym.lstrip("ˈˌ")


def _extract_form_rule_extension_triples(
    cid: str,
    rule: ExecutableSoundRule,
    old_form: WordForm,
    new_form: WordForm,
    edges: Sequence[DerivationEdge],
) -> list[tuple[str, str, str]]:
    """Extract exact ``(concept_id, before_seg, after_seg)`` triples from one citation-form firing."""
    triples: list[tuple[str, str, str]] = []
    op = rule.operation
    old_by_id = {s.slot_id: _strip_stress_marker(s.symbol) for s in old_form.slots}
    new_by_id = {s.slot_id: _strip_stress_marker(s.symbol) for s in new_form.slots}

    if op in (
        RuleOperation.SUBSTITUTE,
        RuleOperation.VOWEL_HARMONY,
        RuleOperation.REGISTROGENESIS_ONSET,
    ):
        if len(old_form.slots) == len(new_form.slots):
            for s_old, s_new in zip(old_form.slots, new_form.slots, strict=True):
                b_sym = _strip_stress_marker(s_old.symbol)
                a_sym = _strip_stress_marker(s_new.symbol)
                if b_sym != a_sym:
                    triples.append((cid, b_sym, a_sym))
            return triples
    elif op is RuleOperation.DELETE:
        for s_old in old_form.slots:
            if s_old.slot_id not in new_by_id:
                triples.append((cid, _strip_stress_marker(s_old.symbol), "Ø"))
        return triples
    elif op is RuleOperation.EPENTHESIS:
        for s_new in new_form.slots:
            if s_new.slot_id not in old_by_id:
                triples.append((cid, "Ø", _strip_stress_marker(s_new.symbol)))
        return triples
    elif op is RuleOperation.TONOGENESIS_CODA:
        for s_old in old_form.slots:
            if s_old.slot_id not in new_by_id:
                triples.append((cid, _strip_stress_marker(s_old.symbol), "Ø"))
        return triples

    # Edge-driven extraction for METATHESIS, SPLIT, COALESCE, COMPENSATORY_LENGTHENING,
    # and fallback if lengths differed.
    # Iter-11 CR-B2: Record all source_slot_ids consumed by COMP_LEN / COAL edges and skip any
    # redundant DEL / SUB sub-edges covering those same source slots (and skip pure tone edges).
    consumed_compound_src_slots: set[str] = set()
    for edge in edges:
        if edge.tag in (EdgeTag.COMP_LEN, EdgeTag.COAL) and len(edge.source_slot_ids) >= 2:
            consumed_compound_src_slots.update(edge.source_slot_ids)

    for edge in edges:
        if edge.source_tone_ids or edge.target_tone_ids:
            continue
        if edge.tag is EdgeTag.META and len(edge.source_slot_ids) >= 2:
            a = old_by_id.get(edge.source_slot_ids[0])
            b = old_by_id.get(edge.source_slot_ids[1])
            if a and b:
                triples.append((cid, f"{a} {b}", f"{b} {a}"))
        elif edge.tag is EdgeTag.SPLIT and edge.source_slot_ids and len(edge.target_slot_ids) >= 2:
            src = old_by_id.get(edge.source_slot_ids[0])
            t1 = new_by_id.get(edge.target_slot_ids[0])
            t2 = new_by_id.get(edge.target_slot_ids[1])
            if src and t1 and t2:
                triples.append((cid, src, f"{t1} {t2}"))
        elif edge.tag is EdgeTag.COAL and len(edge.source_slot_ids) >= 2 and edge.target_slot_ids:
            s1 = old_by_id.get(edge.source_slot_ids[0])
            s2 = old_by_id.get(edge.source_slot_ids[1])
            dst = new_by_id.get(edge.target_slot_ids[0])
            if s1 and s2 and dst:
                triples.append((cid, f"{s1} {s2}", dst))
        elif edge.tag is EdgeTag.COMP_LEN and len(edge.source_slot_ids) >= 2 and edge.target_slot_ids:
            sv = old_by_id.get(edge.source_slot_ids[0])
            sc = old_by_id.get(edge.source_slot_ids[1])
            dst = new_by_id.get(edge.target_slot_ids[0])
            if sv and sc and dst:
                triples.append((cid, f"{sv} {sc}", dst))
        elif edge.tag is EdgeTag.SUB and edge.source_slot_ids and edge.target_slot_ids:
            if any(sid in consumed_compound_src_slots for sid in edge.source_slot_ids):
                continue
            src = old_by_id.get(edge.source_slot_ids[0])
            dst = new_by_id.get(edge.target_slot_ids[0])
            if src and dst and src != dst:
                triples.append((cid, src, dst))
        elif edge.tag is EdgeTag.DEL and edge.source_slot_ids:
            if any(sid in consumed_compound_src_slots for sid in edge.source_slot_ids):
                continue
            src = old_by_id.get(edge.source_slot_ids[0])
            if src:
                triples.append((cid, src, "Ø"))
        elif edge.tag is EdgeTag.INS and edge.target_slot_ids:
            dst = new_by_id.get(edge.target_slot_ids[0])
            if dst:
                triples.append((cid, "Ø", dst))
    return triples


def _apply_rule_to_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    rule: ExecutableSoundRule,
    *,
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    tone_map: dict[str, str],
    branch_id: str,
    event_id: str,
    active_inventory: PhonemeInventory | None = None,
    post_tone_inventory: PhonemeInventory | None = None,
    prosody_cfg_override: ProsodyToneConfig | None = None,
    concept_profiles: Mapping[str, ConceptProfile] | None = None,
    diffusion_rng: np.random.Generator | None = None,
    diffusion_master_seed: int | None = None,
    diffusion_rate_scale: float = 1.0,
    evolve_paradigms: bool = True,
    record_edges: bool = True,
    extension_triples_out: list[tuple[str, str, str]] | None = None,
    extension_cids_out: list[str] | None = None,
    citation_extension_triples_out: list[tuple[str, str, str]] | None = None,
    citation_extension_cids_out: list[str] | None = None,
) -> tuple[
    dict[str, LexemeEntry],
    list[DerivationEdge],
    list[DerivationEdge],
    list[str],
    list[str],
    list[str],
    set[tuple[str, str]],
]:
    """Apply ``rule`` to every entry in ``lexicon``, optionally injecting diffusion skips.

    Returns ``(updated_lexicon, rule_edges, noise_edges, affected_cids, affected_fids,
    skipped_cids, symbol_transitions)``.
    """
    rule = _precompile_substitute_rule_for_lexicon(rule, lexicon)
    eff_prosody_cfg = prosody_cfg_override if prosody_cfg_override is not None else config.prosody_tone
    # Safe post-syllabify skip for 1-to-1 SUBSTITUTE rules whose outputs preserve syllabicity and vowel length.
    can_skip_post_syl = False
    preserves_syllabicity = False
    preserves_sonority_and_medial = False
    if rule.operation is RuleOperation.SUBSTITUTE and rule.explicit_mapping:
        preserves_syllabicity = all(
            _fast_fv(src)["syllabic"] == _fast_fv(dst)["syllabic"]
            for src, dst in rule.explicit_mapping.items()
        )
        can_skip_post_syl = preserves_syllabicity and all(
            _fast_fv(src)["long"] == _fast_fv(dst)["long"]
            for src, dst in rule.explicit_mapping.items()
        )
        if can_skip_post_syl:
            preserves_sonority_and_medial = all(
                sonority_rank(src) == sonority_rank(dst)
                and grammar.is_medial_segment(src) == grammar.is_medial_segment(dst)
                for src, dst in rule.explicit_mapping.items()
            )
    updated: dict[str, LexemeEntry] = {}
    rule_edges: list[DerivationEdge] = []
    noise_edges: list[DerivationEdge] = []
    affected_cids: list[str] = []
    affected_fids: list[str] = []
    skipped_cids: list[str] = []
    transitions: set[tuple[str, str]] = set()
    rule_edge_idx = 0
    noise_edge_idx = 0
    safe_branch = _cldf_frag(branch_id)
    noise_cfg = config.noise
    diffusion_active = (
        (diffusion_master_seed is not None or diffusion_rng is not None)
        and noise_cfg.level is not NoiseLevel.STERILE
    )
    if diffusion_active and diffusion_rate_scale < 1.0:
        scaled_rate = max(0.0, float(noise_cfg.lexical_diffusion_exception_rate) * diffusion_rate_scale)
        eff_noise_cfg = noise_cfg.model_copy(update={"lexical_diffusion_exception_rate": scaled_rate})
    else:
        eff_noise_cfg = noise_cfg

    use_fast_subst = (
        rule.operation is RuleOperation.SUBSTITUTE
        and bool(rule.explicit_mapping)
        and not rule.left_context_predicates
        and not rule.right_context_predicates
        and rule.syllable_position not in ("onset", "nucleus", "coda", "stressed", "unstressed")
    )
    is_coda_tono = rule.operation is RuleOperation.TONOGENESIS_CODA
    is_onset_reg = rule.operation is RuleOperation.REGISTROGENESIS_ONSET
    is_tono_rule = is_coda_tono or is_onset_reg
    target_tone_inv = post_tone_inventory if post_tone_inventory is not None else active_inventory
    enforce_post_constraints = (
        not is_tono_rule and active_inventory is not None and active_inventory.is_tonal
    )

    def _compute_candidate(form: WordForm) -> tuple[WordForm, list[DerivationEdge], bool]:
        if not _rule_could_apply(rule, form):
            return form, [], False
        if is_coda_tono:
            eff_reg = (
                target_tone_inv.tone_regime
                if (target_tone_inv is not None and target_tone_inv.tone_regime is not ToneRegime.ATONAL)
                else ToneRegime.COMPLEX
            )
            return apply_coda_tonogenesis_to_form(
                form,
                tone_map=tone_map,
                prosody_cfg=eff_prosody_cfg,
                grammar=grammar,
                target_regime=eff_reg,
                tone_domain=(target_tone_inv.tone_domain if target_tone_inv is not None else None),
                affix_tone_policy=(
                    target_tone_inv.affix_tone_policy if target_tone_inv is not None else None
                ),
                sandhi_regime=(
                    target_tone_inv.sandhi_regime if target_tone_inv is not None else None
                ),
                inventory=target_tone_inv,
                branch_id=branch_id,
                event_id=event_id,
                edge_counter_start=rule_edge_idx,
                emit_edges=record_edges,
            )
        if is_onset_reg:
            eff_reg = (
                target_tone_inv.tone_regime
                if (target_tone_inv is not None and target_tone_inv.tone_regime is not ToneRegime.ATONAL)
                else ToneRegime.COMPLEX
            )
            return apply_onset_registrogenesis_to_form(
                form,
                tone_map=tone_map,
                prosody_cfg=eff_prosody_cfg,
                grammar=grammar,
                aspirate_devoiced=bool(rule.aspirate_devoiced),
                target_regime=eff_reg,
                tone_domain=(target_tone_inv.tone_domain if target_tone_inv is not None else None),
                affix_tone_policy=(
                    target_tone_inv.affix_tone_policy if target_tone_inv is not None else None
                ),
                sandhi_regime=(
                    target_tone_inv.sandhi_regime if target_tone_inv is not None else None
                ),
                inventory=target_tone_inv,
                branch_id=branch_id,
                event_id=event_id,
                edge_counter_start=rule_edge_idx,
                emit_edges=record_edges,
            )
        if use_fast_subst and preserves_syllabicity:
            return _fast_apply_substitute_sim(
                form,
                rule,
                branch_id=branch_id,
                event_id=event_id,
                record_edges=record_edges,
                grammar=grammar,
                stress_system=eff_prosody_cfg.stress_system,
                edge_offset=rule_edge_idx,
            )
        return apply_rule_to_form(
            form,
            rule,
            grammar=grammar,
            prosody_cfg=eff_prosody_cfg,
            tone_map=tone_map,
            inventory=active_inventory,
            branch_id=branch_id,
            event_id=event_id,
            _skip_pre_syllabify=bool(form.syllables),
            _skip_post_syllabify=(
                can_skip_post_syl
                and bool(form.syllables)
                and (preserves_sonority_and_medial or not _has_adjacent_consonants(form.slots))
            ),
            _emit_edges=record_edges,
        )

    seen_ext_triples: set[tuple[str, str, str]] = set()
    seen_cit_ext_triples: set[tuple[str, str, str]] = set()

    def _finalize_changed(
        orig_form: WordForm,
        cand_form: WordForm,
        edges: list[DerivationEdge],
        *,
        record_extension_cid: str | None = None,
        is_primary_citation: bool = False,
    ) -> WordForm:
        nonlocal rule_edge_idx
        new_form = cand_form
        all_form_edges: list[DerivationEdge] = list(edges)
        if enforce_post_constraints and active_inventory is not None:
            pre_rec_tones = new_form.tones
            new_form = _call_reconcile_checked_tones(
                new_form, active_inventory, eff_prosody_cfg, grammar
            )
            if record_edges and new_form.tones != pre_rec_tones:
                rec_edges = _tone_mutation_edges(
                    pre_rec_tones,
                    new_form.tones,
                    slots=new_form.slots,
                    branch_id=branch_id,
                    event_id=event_id,
                    source_form_id=orig_form.form_id,
                    target_form_id=new_form.form_id,
                    edge_counter_start=rule_edge_idx + len(all_form_edges),
                    note_prefix="checked-tone reconciliation",
                )
                all_form_edges.extend(rec_edges)
            new_form, c_edges = apply_intraword_tone_constraints(
                new_form,
                active_inventory,
                eff_prosody_cfg,
                grammar=grammar,
                emit_edges=record_edges,
                branch_id=branch_id,
                event_id=event_id,
                source_form_id=orig_form.form_id,
                target_form_id=new_form.form_id,
                edge_counter_start=rule_edge_idx + len(all_form_edges),
            )
            if record_edges and c_edges:
                all_form_edges.extend(c_edges)
        if len(orig_form.slots) == len(new_form.slots):
            for s_old, s_new in zip(orig_form.slots, new_form.slots, strict=True):
                if s_old.symbol != s_new.symbol:
                    transitions.add((s_old.symbol, s_new.symbol))
        need_any_ext = record_extension_cid is not None and (
            extension_triples_out is not None
            or (is_primary_citation and citation_extension_triples_out is not None)
        )
        if need_any_ext and record_extension_cid is not None:
            triples = _extract_form_rule_extension_triples(
                record_extension_cid, rule, orig_form, new_form, edges
            )
            if extension_triples_out is not None:
                fresh_triples = [t for t in triples if t not in seen_ext_triples]
                if fresh_triples:
                    seen_ext_triples.update(fresh_triples)
                    extension_triples_out.extend(fresh_triples)
                    if extension_cids_out is not None:
                        extension_cids_out.append(record_extension_cid)
            if is_primary_citation and citation_extension_triples_out is not None:
                fresh_cit = [t for t in triples if t not in seen_cit_ext_triples]
                if fresh_cit:
                    seen_cit_ext_triples.update(fresh_cit)
                    citation_extension_triples_out.extend(fresh_cit)
                    if citation_extension_cids_out is not None:
                        citation_extension_cids_out.append(record_extension_cid)
        if record_edges and all_form_edges:
            for edge in all_form_edges:
                rule_edges.append(
                    edge.model_copy(update={"edge_id": f"{event_id}_e{rule_edge_idx:04d}"})
                )
                rule_edge_idx += 1
        return new_form

    def _record_skip_edge(form: WordForm) -> WordForm:
        nonlocal noise_edge_idx
        skipped_form = form.with_noise_channel("diffusion")
        if record_edges:
            noise_edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{_cldf_frag(rule.rule_id)}_DIFF_{noise_edge_idx}",
                    branch_id=branch_id,
                    event_id=f"EVT_DIFF_{safe_branch}_{_cldf_frag(rule.rule_id)}",
                    tag=EdgeTag.NOISE,
                    source_form_id=form.form_id,
                    target_form_id=skipped_form.form_id,
                    source_slot_ids=tuple(s.slot_id for s in form.slots),
                    target_slot_ids=tuple(s.slot_id for s in skipped_form.slots),
                    note=f"lexical_diffusion_skip:{rule.rule_id}",
                )
            )
            noise_edge_idx += 1
        return skipped_form

    def _decide_lexeme_skip(
        cid: str,
        entry: LexemeEntry,
        gamma: float,
        cand_cit_form: WordForm | None,
    ) -> bool:
        if not diffusion_active or is_tono_rule:
            return False
        if diffusion_master_seed is not None:
            marked_out = (
                has_marked_cluster_output(cand_cit_form, grammar)
                if cand_cit_form is not None
                else False
            )
            return should_skip_lexeme_diffusion(
                eff_noise_cfg,
                gamma,
                master_seed=diffusion_master_seed,
                branch_id=branch_id,
                rule_id=rule.rule_id,
                lexeme_id=cid,
                rule_family=rule.rule_family,
                operation=rule.operation.value,
                is_latent=entry.is_latent,
                marked_cluster_output=marked_out,
            )
        if diffusion_rng is not None:
            return should_skip_rule_diffusion(eff_noise_cfg, gamma, diffusion_rng)
        return False

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        prof = concept_profiles.get(cid) if concept_profiles is not None else None
        gamma = prof.stability_gamma if prof is not None else 1.0
        entry_changed = False
        entry_skipped = False

        if evolve_paradigms and entry.paradigm is not None:
            par = entry.paradigm
            # Evaluate primary citation cell first so diffusion is decided ONCE per lexeme
            # across citation + all paradigm cells + synonyms (100% paradigm-coherent & CRN-safe).
            cit_cell = next(
                (c for c in par.cells if c.cell_id == par.citation_cell_id),
                par.cells[0],
            )
            cit_cand, cit_edges, cit_chg = _compute_candidate(cit_cell.form)

            # Check if any cell or synonym changes so we only skip if the rule actually targets the lexeme.
            cell_results: dict[str, tuple[WordForm, list[DerivationEdge], bool]] = {
                cit_cell.cell_id: (cit_cand, cit_edges, cit_chg)
            }
            any_target_chg = cit_chg
            for cell in par.cells:
                if cell.cell_id == cit_cell.cell_id:
                    continue
                cf, ce, cc = _compute_candidate(cell.form)
                cell_results[cell.cell_id] = (cf, ce, cc)
                if cc:
                    any_target_chg = True
            syn_results: list[tuple[WordForm, list[DerivationEdge], bool]] = []
            for syn in entry.citation_forms[1:]:
                sf, se, sc = _compute_candidate(syn)
                syn_results.append((sf, se, sc))
                if sc:
                    any_target_chg = True

            if any_target_chg and _decide_lexeme_skip(
                cid, entry, gamma, cit_cand if cit_chg else None
            ):
                entry_skipped = True
                skipped_cit = _record_skip_edge(cit_cell.form)
                new_cells = tuple(
                    cell.model_copy(update={"form": skipped_cit})
                    if cell.cell_id == par.citation_cell_id
                    else cell.model_copy(
                        update={"form": cell.form.with_noise_channel("diffusion")}
                    )
                    for cell in par.cells
                )
                updated[cid] = entry.model_copy(
                    update={
                        "citation_forms": (skipped_cit,) + tuple(
                            s.with_noise_channel("diffusion")
                            for s in entry.citation_forms[1:]
                        ),
                        "paradigm": par.model_copy(update={"cells": new_cells}),
                    }
                )
            elif any_target_chg:
                new_cells_list: list[ParadigmCell] = []
                new_cit_form: WordForm | None = None
                for cell in par.cells:
                    is_cit = cell.cell_id == par.citation_cell_id
                    cf, ce, cc = cell_results[cell.cell_id]
                    if cc:
                        cform = _finalize_changed(
                            cell.form,
                            cf,
                            ce,
                            record_extension_cid=cid,
                            is_primary_citation=is_cit,
                        )
                        new_cells_list.append(_fast_copy_model(cell, form=cform))
                        entry_changed = True
                        affected_fids.append(cform.form_id)
                        if is_cit:
                            new_cit_form = cform
                    else:
                        new_cells_list.append(cell)
                        if is_cit:
                            new_cit_form = cell.form
                assert new_cit_form is not None
                new_syns: list[WordForm] = []
                for syn, (sf, se, sc) in zip(entry.citation_forms[1:], syn_results, strict=True):
                    if sc:
                        sform = _finalize_changed(
                            syn, sf, se, record_extension_cid=cid, is_primary_citation=False
                        )
                        new_syns.append(sform)
                        entry_changed = True
                        affected_fids.append(sform.form_id)
                    else:
                        new_syns.append(syn)
                updated[cid] = _fast_copy_model(
                    entry,
                    citation_forms=(new_cit_form,) + tuple(new_syns),
                    paradigm=_fast_copy_model(par, cells=tuple(new_cells_list)),
                )
            else:
                updated[cid] = entry
        else:
            cit_results: list[tuple[WordForm, list[DerivationEdge], bool]] = [
                _compute_candidate(form) for form in entry.citation_forms
            ]
            any_target_chg = any(chg for _, _, chg in cit_results)
            primary_cand = cit_results[0][0] if (cit_results and cit_results[0][2]) else None

            if any_target_chg and _decide_lexeme_skip(cid, entry, gamma, primary_cand):
                entry_skipped = True
                skipped_primary = _record_skip_edge(entry.citation_forms[0])
                new_cits_t = (skipped_primary,) + entry.citation_forms[1:]
                new_par = entry.paradigm
                if new_par is not None:
                    new_par = new_par.model_copy(
                        update={
                            "cells": tuple(
                                cell.model_copy(update={"form": skipped_primary})
                                if cell.cell_id == new_par.citation_cell_id
                                else cell
                                for cell in new_par.cells
                            )
                        }
                    )
                updated[cid] = entry.model_copy(
                    update={"citation_forms": new_cits_t, "paradigm": new_par}
                )
            elif any_target_chg:
                new_cits: list[WordForm] = []
                for f_idx, (form, (cf, ce, cc)) in enumerate(
                    zip(entry.citation_forms, cit_results, strict=True)
                ):
                    if cc:
                        nform = _finalize_changed(
                            form,
                            cf,
                            ce,
                            record_extension_cid=cid,
                            is_primary_citation=(f_idx == 0),
                        )
                        new_cits.append(nform)
                        entry_changed = True
                        affected_fids.append(nform.form_id)
                    else:
                        new_cits.append(form)
                new_par = entry.paradigm
                if new_par is not None:
                    cit_form = new_cits[0]
                    new_par = _fast_copy_model(
                        new_par,
                        cells=tuple(
                            _fast_copy_model(cell, form=cit_form)
                            if cell.cell_id == new_par.citation_cell_id
                            else cell
                            for cell in new_par.cells
                        ),
                    )
                updated[cid] = _fast_copy_model(
                    entry, citation_forms=tuple(new_cits), paradigm=new_par
                )
            else:
                updated[cid] = entry

        if entry_changed:
            affected_cids.append(cid)
        if entry_skipped:
            skipped_cids.append(cid)

    return updated, rule_edges, noise_edges, affected_cids, affected_fids, skipped_cids, transitions


def _prune_t0_tone_categories(
    inv_in: PhonemeInventory,
    core_lex: Mapping[str, LexemeEntry],
    pool_lex: Mapping[str, LexemeEntry],
) -> tuple[tuple[str, ...], dict[str, str], tuple[str, ...], dict[str, str]]:
    """Prune 0-token unattested t=0 tone categories across core citations, paradigm cells, and pool.

    Preserves regime minimum (``>= 3`` for ``ToneRegime.COMPLEX``, ``>= 1`` for ``ToneRegime.SIMPLE``)
    and remaps any orphaned ``checked_opening_map`` targets to the first surviving smooth category.
    """
    keep_tone_cats = inv_in.tone_categories
    keep_tone_map = dict(inv_in.tone_realization_map)
    keep_checked_cats = inv_in.checked_tone_categories
    keep_checked_map = dict(inv_in.checked_opening_map)
    if not inv_in.is_tonal or not inv_in.tone_categories:
        return keep_tone_cats, keep_tone_map, keep_checked_cats, keep_checked_map

    t_cnt: Counter[str] = Counter()
    for lex in (core_lex, pool_lex):
        for ent in lex.values():
            for cf in ent.citation_forms:
                for tn in cf.tones:
                    if tn.tone_category is not None:
                        t_cnt[tn.tone_category] += 1
            if ent.paradigm is not None:
                for pc in ent.paradigm.cells:
                    for tn in pc.form.tones:
                        if tn.tone_category is not None:
                            t_cnt[tn.tone_category] += 1

    surviving_cats = tuple(c for c in inv_in.tone_categories if t_cnt[c] > 0)
    min_tone_cats = (
        3
        if inv_in.tone_regime is ToneRegime.COMPLEX
        else (1 if inv_in.tone_regime is ToneRegime.SIMPLE else 0)
    )
    if (
        len(surviving_cats) < len(inv_in.tone_categories)
        and len(surviving_cats) >= min_tone_cats
    ):
        surv_set = set(surviving_cats)
        keep_tone_cats = surviving_cats
        keep_tone_map = {
            k: v for k, v in inv_in.tone_realization_map.items() if k in surv_set
        }
        keep_checked_cats = tuple(
            c for c in inv_in.checked_tone_categories if c in surv_set
        )
        smooth_surv = [c for c in keep_tone_cats if c not in keep_checked_cats]
        fallback_smooth = smooth_surv[0] if smooth_surv else keep_tone_cats[0]
        keep_checked_map = {
            k: (v if (v in surv_set and v not in keep_checked_cats) else fallback_smooth)
            for k, v in inv_in.checked_opening_map.items()
            if k in surv_set
        }
        for chk_k in keep_checked_cats:
            if chk_k not in keep_checked_map:
                keep_checked_map[chk_k] = fallback_smooth
    return keep_tone_cats, keep_tone_map, keep_checked_cats, keep_checked_map


def _collect_attested_tone_categories(
    lexicon: Mapping[str, LexemeEntry],
) -> frozenset[str]:
    """Return all tone categories attested (``count >= 1``) in live ``lexicon`` forms."""
    attested: set[str] = set()
    for entry in lexicon.values():
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                for tone in cell.form.tones:
                    if tone.tone_category is not None:
                        attested.add(tone.tone_category)
            for syn in entry.citation_forms[1:]:
                for tone in syn.tones:
                    if tone.tone_category is not None:
                        attested.add(tone.tone_category)
        else:
            for form in entry.citation_forms:
                for tone in form.tones:
                    if tone.tone_category is not None:
                        attested.add(tone.tone_category)
    return frozenset(attested)


def _apply_tone_drift_map_to_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    *,
    tone_map: Mapping[str, str],
    merged_from: str | None,
    merged_into: str | None,
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    branch_id: str,
    event_id: str,
    post_inventory: PhonemeInventory | None = None,
    prosody_cfg_override: ProsodyToneConfig | None = None,
    demoted_to_simple: bool = False,
    record_edges: bool = True,
) -> tuple[dict[str, LexemeEntry], list[DerivationEdge], list[str], list[str]]:
    """Deterministically replay a Track-A tone contour drift or tone-box merger on any lexicon."""
    eff_prosody_cfg = prosody_cfg_override if prosody_cfg_override is not None else config.prosody_tone
    max_t = 1 if demoted_to_simple else eff_prosody_cfg.max_targets_per_tbu
    stress = eff_prosody_cfg.stress_system
    updated: dict[str, LexemeEntry] = {}
    edges: list[DerivationEdge] = []
    affected_cids: list[str] = []
    affected_fids: list[str] = []
    e_idx = 0

    def _update_form(form: WordForm) -> tuple[WordForm, bool]:
        nonlocal e_idx
        if not form.tones:
            return form, False
        changed = False
        new_tones: list[ToneAuto] = []
        for tone in form.tones:
            cat = tone.tone_category
            new_cat = merged_into if (merged_from is not None and cat == merged_from) else cat
            if new_cat is not None and new_cat in tone_map:
                new_chao = tone_map[new_cat]
                new_targets = chao_to_targets(new_chao, max_targets=max_t)
                if new_cat != cat or tone.surface_chao != new_chao or tone.targets != new_targets:
                    changed = True
                    new_tones.append(
                        tone.model_copy(
                            update={
                                "tone_category": new_cat,
                                "surface_chao": new_chao,
                                "targets": new_targets,
                            }
                        )
                    )
                    if record_edges:
                        edges.append(
                            DerivationEdge(
                                edge_id=f"{event_id}_e{e_idx:04d}",
                                branch_id=branch_id,
                                event_id=event_id,
                                tag=EdgeTag.SUB,
                                source_form_id=form.form_id,
                                target_form_id=form.form_id,
                                source_tone_ids=(tone.tone_id,),
                                target_tone_ids=(tone.tone_id,),
                                note=f"tone_drift:{cat}->{new_cat}({new_chao})",
                            )
                        )
                        e_idx += 1
                    continue
            new_tones.append(tone)
        if not changed and not demoted_to_simple:
            return form, False
        rebuilt = form.model_copy(update={"tones": tuple(new_tones)}) if changed else form
        if not rebuilt.syllables:
            rebuilt = syllabify_word(rebuilt, grammar=grammar, stress_system=stress)
        if post_inventory is not None and post_inventory.is_tonal:
            constrained, c_edges = apply_intraword_tone_constraints(
                rebuilt,
                post_inventory,
                eff_prosody_cfg,
                grammar=grammar,
                emit_edges=record_edges,
                branch_id=branch_id,
                event_id=event_id,
                source_form_id=form.form_id,
                target_form_id=rebuilt.form_id,
                edge_counter_start=e_idx,
            )
            if record_edges and c_edges:
                edges.extend(c_edges)
                e_idx += len(c_edges)
            if constrained.tones != form.tones:
                changed = True
            rebuilt = constrained
        return rebuilt, changed

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        ent_changed = False
        if entry.paradigm is not None:
            par = entry.paradigm
            new_cells: list[ParadigmCell] = []
            cit_form: WordForm | None = None
            for cell in par.cells:
                nform, chg = _update_form(cell.form)
                new_cells.append(cell.model_copy(update={"form": nform}) if chg else cell)
                if cell.cell_id == par.citation_cell_id:
                    cit_form = nform
                if chg:
                    ent_changed = True
                    affected_fids.append(nform.form_id)
            assert cit_form is not None
            new_syns: list[WordForm] = []
            for syn in entry.citation_forms[1:]:
                sform, chg = _update_form(syn)
                new_syns.append(sform)
                if chg:
                    ent_changed = True
                    affected_fids.append(sform.form_id)
            updated[cid] = (
                entry.model_copy(
                    update={
                        "citation_forms": (cit_form,) + tuple(new_syns),
                        "paradigm": par.model_copy(update={"cells": tuple(new_cells)}),
                    }
                )
                if ent_changed
                else entry
            )
        else:
            new_cits: list[WordForm] = []
            for f in entry.citation_forms:
                nf, chg = _update_form(f)
                new_cits.append(nf)
                if chg:
                    ent_changed = True
                    affected_fids.append(nf.form_id)
            updated[cid] = (
                entry.model_copy(update={"citation_forms": tuple(new_cits)})
                if ent_changed
                else entry
            )
        if ent_changed:
            affected_cids.append(cid)

    return updated, edges, affected_cids, affected_fids


def _apply_tonoexodus_to_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    *,
    stress_system: StressSystem,
    grammar: SyllabificationGrammar,
    branch_id: str,
    event_id: str,
    record_edges: bool = True,
) -> tuple[dict[str, LexemeEntry], list[DerivationEdge], list[str], list[str]]:
    """Deterministically strip all tones across ``lexicon`` (tonoexodus), emitting ``DEL`` edges."""
    updated: dict[str, LexemeEntry] = {}
    edges: list[DerivationEdge] = []
    affected_cids: list[str] = []
    affected_fids: list[str] = []
    e_idx = 0

    def _strip_form(form: WordForm) -> tuple[WordForm, bool]:
        nonlocal e_idx
        nf, f_edges, chg = apply_tonoexodus_to_form(
            form,
            stress_system=stress_system,
            grammar=grammar,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=e_idx,
        )
        if record_edges and f_edges:
            edges.extend(f_edges)
            e_idx += len(f_edges)
        return nf, chg

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        ent_changed = False
        if entry.paradigm is not None:
            par = entry.paradigm
            new_cells: list[ParadigmCell] = []
            cit_form: WordForm | None = None
            for cell in par.cells:
                nform, chg = _strip_form(cell.form)
                new_cells.append(cell.model_copy(update={"form": nform}))
                if cell.cell_id == par.citation_cell_id:
                    cit_form = nform
                if chg:
                    ent_changed = True
                    affected_fids.append(nform.form_id)
            assert cit_form is not None
            new_syns: list[WordForm] = []
            for syn in entry.citation_forms[1:]:
                sform, chg = _strip_form(syn)
                new_syns.append(sform)
                if chg:
                    ent_changed = True
                    affected_fids.append(sform.form_id)
            updated[cid] = entry.model_copy(
                update={
                    "citation_forms": (cit_form,) + tuple(new_syns),
                    "paradigm": par.model_copy(update={"cells": tuple(new_cells)}),
                }
            )
        else:
            new_cits: list[WordForm] = []
            for f in entry.citation_forms:
                nf, chg = _strip_form(f)
                new_cits.append(nf)
                if chg:
                    ent_changed = True
                    affected_fids.append(nf.form_id)
            updated[cid] = entry.model_copy(update={"citation_forms": tuple(new_cits)})
        if ent_changed:
            affected_cids.append(cid)

    return updated, edges, affected_cids, affected_fids


def _resyllabify_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    grammar: SyllabificationGrammar,
    stress_system: StressSystem,
) -> tuple[dict[str, LexemeEntry], list[str], list[str]]:
    """Re-syllabify all citation forms and paradigm cells under ``(grammar, stress_system)``."""
    updated: dict[str, LexemeEntry] = {}
    affected_cids: list[str] = []
    affected_fids: list[str] = []

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        ent_changed = False
        if entry.paradigm is not None:
            par = entry.paradigm
            new_cells: list[ParadigmCell] = []
            cit_form: WordForm | None = None
            for cell in par.cells:
                nf = syllabify_word(cell.form, grammar=grammar, stress_system=stress_system)
                if nf.syllables != cell.form.syllables:
                    ent_changed = True
                    affected_fids.append(nf.form_id)
                new_cells.append(cell.model_copy(update={"form": nf}))
                if cell.cell_id == par.citation_cell_id:
                    cit_form = nf
            assert cit_form is not None
            new_syns: list[WordForm] = []
            for syn in entry.citation_forms[1:]:
                sf = syllabify_word(syn, grammar=grammar, stress_system=stress_system)
                if sf.syllables != syn.syllables:
                    ent_changed = True
                    affected_fids.append(sf.form_id)
                new_syns.append(sf)
            updated[cid] = entry.model_copy(
                update={
                    "citation_forms": (cit_form,) + tuple(new_syns),
                    "paradigm": par.model_copy(update={"cells": tuple(new_cells)}),
                }
            )
        else:
            new_cits: list[WordForm] = []
            for f in entry.citation_forms:
                nf = syllabify_word(f, grammar=grammar, stress_system=stress_system)
                if nf.syllables != f.syllables:
                    ent_changed = True
                    affected_fids.append(nf.form_id)
                new_cits.append(nf)
            updated[cid] = entry.model_copy(update={"citation_forms": tuple(new_cits)})
        if ent_changed:
            affected_cids.append(cid)

    return updated, affected_cids, affected_fids


def _build_global_time_grid(phylogeny: SimulatedPhylogeny) -> tuple[float, ...]:
    """Construct sorted calendar time grid including every speciation time and uniform sub-slices."""
    total = float(phylogeny.total_depth_ky)
    n_slices = max(4, math.ceil(total / _GLOBAL_SLICE_DT_KY))
    exact_times = sorted(
        {0.0, total} | {float(node.time_from_root_ky) for node in phylogeny.nodes}
    )
    uniform_times = [
        float(v)
        for v in np.linspace(0.0, total, n_slices + 1)
        if all(abs(float(v) - t_u) > 1e-7 for t_u in exact_times)
    ]
    return tuple(sorted(exact_times + uniform_times))


def _apply_analogical_leveling_isolated(
    lexicon: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    *,
    seeds: SeedHierarchy,
    branch_id: str,
    morph_subkey: str,
    step_order: int,
    time_from_root_ky: float,
    leveling_rate_per_ky: float,
    dt_effective_ky: float,
    syllabify_fn: Any,
    templates: ParadigmTemplateSet | None = None,
    class_migration_rate_per_ky: float = 0.0,
    class_contagion_strength: float = 1.5,
    available_vowels: Sequence[str] = ("a", "i", "u"),
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None = None,
    cell_count_analogy_exponent: float = 0.0,
    e_i_coupling_strength: float = 0.0,
    include_compound_leveling: bool = True,
    contagion_leveled_cids: Collection[str] | None = None,
    contagion_migrated_cids: Collection[str] | None = None,
    record_truth: bool = True,
) -> tuple[
    dict[str, LexemeEntry],
    list[DerivationEdge],
    list[SimulationEventTruth],
    list[str],
    frozenset[str],
    frozenset[str],
]:
    """Apply multi-class ``apply_analogical_leveling`` with class contagion & productive migration."""
    rng_lvl = seeds.branch_generator("morphology", branch_id, subkey=morph_subkey)
    res = apply_analogical_leveling(
        lexicon,
        concept_profiles,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=time_from_root_ky,
        rng=rng_lvl,
        leveling_rate_per_ky=leveling_rate_per_ky,
        dt_effective_ky=dt_effective_ky,
        include_compound_leveling=include_compound_leveling,
        templates=templates,
        class_migration_rate_per_ky=class_migration_rate_per_ky,
        class_contagion_strength=class_contagion_strength,
        available_vowels=available_vowels,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        checked_tone_categories=checked_tone_categories,
        tone_domain=tone_domain,
        grammar=grammar,
        syllabify_fn=syllabify_fn,
        concept_rng_factory=lambda op_tag, cid: seeds.derive(
            "morphology", branch_id, morph_subkey, op_tag, cid
        ),
        cell_count_analogy_exponent=cell_count_analogy_exponent,
        e_i_coupling_strength=e_i_coupling_strength,
        contagion_leveled_cids=contagion_leveled_cids,
        contagion_migrated_cids=contagion_migrated_cids,
    )
    if not res.affected_concept_ids:
        return dict(lexicon), [], [], [], frozenset(), frozenset()
    return (
        dict(res.lexemes),
        list(res.edges) if record_truth else [],
        list(res.events) if record_truth else [],
        list(res.affected_concept_ids),
        frozenset(res.leveled_concept_ids),
        frozenset(res.migrated_concept_ids),
    )


def _replay_paradigm_feature_shift_on_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    *,
    prev_templates: ParadigmTemplateSet,
    post_templates: ParadigmTemplateSet,
    recorded_events: Sequence[SimulationEventTruth],
    branch_id: str,
    step_order: int,
    inventory: PhonemeInventory,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: Any,
    record_truth: bool = True,
) -> tuple[
    dict[str, LexemeEntry],
    list[DerivationEdge],
    list[SimulationEventTruth],
    list[str],
]:
    """Deterministically replay recorded Track-A ``paradigm_feature_shift`` events on live Track B/C lexicon.

    Preserves 100% CRN invariance across noise levels while seamlessly updating any
    lexemes borrowed earlier on the branch to the evolved paradigm cell set.
    """
    updated_lex: dict[str, LexemeEntry] = dict(lexicon)
    replayed_edges: list[DerivationEdge] = []
    replayed_events: list[SimulationEventTruth] = []
    affected_cids_all: list[str] = []
    affected_cid_set: set[str] = set()
    edge_counter = 0

    safe_branch = sanitize_id_fragment(branch_id)
    _, eff_vowels = _attested_core_segments_split(lexicon, inventory)
    eff_tone_map = inventory.tone_realization_map or None
    eff_policy = post_templates.affix_tone_policy
    if eff_policy is AffixTonePolicy.TONELESS and eff_tone_map:
        eff_policy = inventory.affix_tone_policy
    eff_checked = tuple(inventory.checked_tone_categories)

    def _record_cids(cids: Sequence[str]) -> None:
        for cid_val in cids:
            if cid_val not in affected_cid_set:
                affected_cid_set.add(cid_val)
                affected_cids_all.append(cid_val)

    for ev in recorded_events:
        op = str(ev.details.get("operation", ""))
        pos_raw = ev.details.get("pos")
        if not isinstance(pos_raw, str):
            continue
        pos = PartOfSpeech(pos_raw)
        if pos not in post_templates.templates:
            continue

        if op == "paradigm_feature_gain":
            added_raw = str(ev.details.get("added_cells", ""))
            added_cells = tuple(c for c in added_raw.split(",") if c)
            added_set = set(added_cells)
            if not added_set:
                continue
            axis = str(ev.details.get("feature_axis", ""))
            new_val = str(ev.details.get("new_value", ""))
            catalog = NOUN_FEATURE_CATALOG if pos is PartOfSpeech.NOUN else VERB_FEATURE_CATALOG
            canonical_cit_id = "nom_sg" if pos is PartOfSpeech.NOUN else "prs_3sg"
            was_one_cell_citation = (
                pos in prev_templates.templates
                and tuple(c.cell_id for c in prev_templates.for_pos(pos).cells) == ("citation",)
            )
            pos_affected_cids: list[str] = []
            pos_affected_fids: list[str] = []

            for cid in sorted(updated_lex):
                entry = updated_lex[cid]
                if entry.pos is not pos or entry.paradigm is None:
                    continue
                old_par = entry.paradigm
                old_cls_tmpl = (
                    prev_templates.for_pos_and_class(pos, old_par.class_id)
                    if pos in prev_templates.templates
                    else post_templates.for_pos_and_class(pos, old_par.class_id)
                )
                new_cls_tmpl = post_templates.for_pos_and_class(pos, old_par.class_id)
                stem_form = _extract_stem_form_from_paradigm(old_par, old_cls_tmpl)
                if stem_form is None:
                    continue

                old_cit_cell = next(
                    (c for c in old_par.cells if c.cell_id == old_par.citation_cell_id),
                    old_par.cells[0],
                )
                old_cit_form = old_cit_cell.form

                kept_cells: list[ParadigmCell] = []
                new_cit_cell_id = old_par.citation_cell_id
                if (
                    (was_one_cell_citation or (len(old_par.cells) == 1 and old_par.cells[0].cell_id == "citation"))
                    and len(old_par.cells) == 1
                    and old_par.cells[0].cell_id == "citation"
                ):
                    _, cit_feats, _ = catalog[canonical_cit_id]
                    retagged_form = old_cit_form.model_copy(update={"cell_id": canonical_cit_id})
                    kept_cells.append(
                        old_cit_cell.model_copy(
                            update={
                                "cell_id": canonical_cit_id,
                                "features": cit_feats,
                                "is_citation": True,
                                "form": retagged_form,
                            }
                        )
                    )
                    new_cit_cell_id = canonical_cit_id
                else:
                    kept_cells.extend(old_par.cells)

                existing_cids_in_par = {c.cell_id for c in kept_cells}
                gain_prefix = (
                    f"F_{sanitize_id_fragment(old_cit_form.variety_id)}_"
                    f"{sanitize_id_fragment(cid)}_fg{step_order}"
                )
                appended_any = False
                for cell_spec in new_cls_tmpl.cells:
                    if cell_spec.cell_id not in added_set or cell_spec.cell_id in existing_cids_in_par:
                        continue
                    new_cell = _inflect_single_cell_spec(
                        stem_form,
                        cell_spec,
                        target_variety=old_par.variety_id,
                        target_concept=cid,
                        base_prefix=gain_prefix,
                        available_vowels=eff_vowels,
                        eff_policy=eff_policy,
                        eff_tone_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        eff_checked=eff_checked,
                        tone_domain=inventory.tone_domain,
                        grammar=grammar,
                        syllabify_fn=syllabify_fn,
                    )
                    kept_cells.append(new_cell)
                    existing_cids_in_par.add(new_cell.cell_id)
                    pos_affected_fids.append(new_cell.form.form_id)
                    appended_any = True
                    if record_truth:
                        gram_ety_pfe = (
                            ev.details.get("grammaticalized_from_etymon_id")
                            if ev.details.get("grammaticalized") is True
                            else None
                        )
                        pfe_gram_suffix = (
                            f":gram_from={gram_ety_pfe}"
                            if isinstance(gram_ety_pfe, str) and gram_ety_pfe
                            else ""
                        )
                        replayed_edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                                branch_id=branch_id,
                                event_id=ev.event_id,
                                tag=EdgeTag.AFFIX,
                                source_form_id=old_cit_form.form_id,
                                target_form_id=new_cell.form.form_id,
                                source_slot_ids=tuple(s.slot_id for s in old_cit_form.slots),
                                target_slot_ids=tuple(s.slot_id for s in new_cell.form.slots),
                                note=(
                                    f"paradigm_feature_gain:{axis}:{new_val}:"
                                    f"{cell_spec.cell_id}:{cell_spec.etymon_id}{pfe_gram_suffix}"
                                ),
                            )
                        )
                    edge_counter += 1

                if appended_any:
                    new_par = old_par.model_copy(
                        update={
                            "citation_cell_id": new_cit_cell_id,
                            "cells": tuple(kept_cells),
                        }
                    )
                    cit_cell_now = next(
                        c for c in new_par.cells if c.cell_id == new_par.citation_cell_id
                    )
                    updated_lex[cid] = entry.model_copy(
                        update={
                            "paradigm": new_par,
                            "citation_forms": (cit_cell_now.form,) + entry.citation_forms[1:],
                        }
                    )
                    pos_affected_cids.append(cid)

            _record_cids(pos_affected_cids)
            if record_truth:
                replayed_events.append(
                    ev.model_copy(
                        update={
                            "affected_concept_ids": tuple(pos_affected_cids),
                            "affected_form_ids": tuple(pos_affected_fids),
                            "details": {
                                **ev.details,
                                "affected_count": len(pos_affected_cids),
                            },
                        }
                    )
                )

        elif op == "paradigm_feature_loss":
            removed_raw = str(ev.details.get("removed_cells", ""))
            removed_cells = tuple(c for c in removed_raw.split(",") if c)
            removed_set = set(removed_cells)
            if not removed_set:
                continue
            axis = str(ev.details.get("feature_axis", ""))
            new_val = str(ev.details.get("new_value", ""))
            pos_affected_cids = []
            pos_affected_fids = []
            cit_shifted_count = 0

            for cid in sorted(updated_lex):
                entry = updated_lex[cid]
                if entry.pos is not pos or entry.paradigm is None:
                    continue
                old_par = entry.paradigm
                if not any(c.cell_id in removed_set for c in old_par.cells):
                    continue
                old_cit_cell = next(
                    (c for c in old_par.cells if c.cell_id == old_par.citation_cell_id),
                    old_par.cells[0],
                )
                kept_cells_list = [c for c in old_par.cells if c.cell_id not in removed_set]
                if not kept_cells_list:
                    kept_cells_list = [old_cit_cell]

                cls_tmpl_now = post_templates.for_pos_and_class(pos, old_par.class_id)
                cit_was_dropped = old_par.citation_cell_id in removed_set or not any(
                    c.cell_id == old_par.citation_cell_id for c in kept_cells_list
                )
                if cit_was_dropped:
                    new_cit_id = (
                        cls_tmpl_now.citation_cell_id
                        if any(c.cell_id == cls_tmpl_now.citation_cell_id for c in kept_cells_list)
                        else kept_cells_list[0].cell_id
                    )
                    synced_cells = tuple(
                        c.model_copy(update={"is_citation": c.cell_id == new_cit_id})
                        for c in kept_cells_list
                    )
                    new_cit_cell = next(c for c in synced_cells if c.cell_id == new_cit_id)
                    new_par = old_par.model_copy(
                        update={"citation_cell_id": new_cit_id, "cells": synced_cells}
                    )
                    updated_lex[cid] = entry.model_copy(
                        update={
                            "paradigm": new_par,
                            "citation_forms": (new_cit_cell.form,) + entry.citation_forms[1:],
                        }
                    )
                    if new_cit_id != old_par.citation_cell_id and new_cit_cell.form.form_id != old_cit_cell.form.form_id:
                        pos_affected_fids.append(new_cit_cell.form.form_id)
                        if record_truth:
                            replayed_edges.append(
                                DerivationEdge(
                                    edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                                    branch_id=branch_id,
                                    event_id=ev.event_id,
                                    tag=EdgeTag.CITATION_SHIFT,
                                    source_form_id=old_cit_cell.form.form_id,
                                    target_form_id=new_cit_cell.form.form_id,
                                    source_slot_ids=tuple(s.slot_id for s in old_cit_cell.form.slots),
                                    target_slot_ids=tuple(s.slot_id for s in new_cit_cell.form.slots),
                                    note=(
                                        f"paradigm_feature_loss:{axis}:{new_val}:"
                                        f"citation_shift:{old_par.citation_cell_id}->{new_cit_id}"
                                    ),
                                )
                            )
                        edge_counter += 1
                        cit_shifted_count += 1
                else:
                    new_par = old_par.model_copy(update={"cells": tuple(kept_cells_list)})
                    updated_lex[cid] = entry.model_copy(update={"paradigm": new_par})
                pos_affected_cids.append(cid)

            _record_cids(pos_affected_cids)
            if record_truth:
                replayed_events.append(
                    ev.model_copy(
                        update={
                            "affected_concept_ids": tuple(pos_affected_cids),
                            "affected_form_ids": tuple(pos_affected_fids),
                            "details": {
                                **ev.details,
                                "citation_shifts_count": cit_shifted_count,
                                "affected_count": len(pos_affected_cids),
                            },
                        }
                    )
                )

        elif op == "paradigm_class_split":
            new_cls_id = str(ev.details.get("new_class_id", ""))
            condition = str(ev.details.get("condition", "stability_core"))
            if not new_cls_id:
                continue
            major_tpl = post_templates.for_pos(pos)
            new_tmpl = post_templates.for_pos_and_class(pos, new_cls_id)
            if new_tmpl.class_id != new_cls_id:
                continue
            pos_affected_cids = []
            pos_affected_fids = []

            for cid in ev.affected_concept_ids:
                entry = updated_lex.get(cid)
                if (
                    entry is None
                    or entry.pos is not pos
                    or entry.paradigm is None
                    or entry.paradigm.class_id != major_tpl.class_id
                ):
                    continue
                par = entry.paradigm
                stem_form = _extract_stem_form_from_paradigm(par, major_tpl)
                if stem_form is None:
                    continue
                prefix = (
                    f"F_{sanitize_id_fragment(stem_form.variety_id)}_"
                    f"{sanitize_id_fragment(cid)}_spl{step_order}"
                )
                reinflected = inflect_stem(
                    stem_form,
                    new_tmpl,
                    variety_id=stem_form.variety_id,
                    concept_id=cid,
                    form_id_prefix=prefix,
                    available_vowels=eff_vowels,
                    affix_tone_policy=eff_policy,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    tone_domain=inventory.tone_domain,
                    grammar=grammar,
                    syllabify_fn=syllabify_fn,
                )
                old_cells_by_id = {c.cell_id: c for c in par.cells}
                target_cit_id = (
                    par.citation_cell_id
                    if any(c.cell_id == par.citation_cell_id for c in reinflected.cells)
                    else reinflected.citation_cell_id
                )
                final_cells: list[ParadigmCell] = []
                note = f"paradigm_class_split:{pos.value}:cls_major->{new_cls_id}:{condition}"
                for new_c in reinflected.cells:
                    is_cit = new_c.cell_id == target_cit_id
                    old_c = old_cells_by_id.get(new_c.cell_id)
                    if (
                        old_c is not None
                        and old_c.form.serialize_tokens() == new_c.form.serialize_tokens()
                        and tuple((m.role, m.etymon_id) for m in old_c.form.morphs)
                        == tuple((m.role, m.etymon_id) for m in new_c.form.morphs)
                    ):
                        final_cells.append(old_c.model_copy(update={"is_citation": is_cit}))
                        continue
                    final_cells.append(new_c.model_copy(update={"is_citation": is_cit}))
                    pos_affected_fids.append(new_c.form.form_id)
                    src_f = (
                        old_c.form
                        if old_c is not None
                        else old_cells_by_id[par.citation_cell_id].form
                    )
                    if record_truth:
                        replayed_edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                                branch_id=branch_id,
                                event_id=ev.event_id,
                                tag=EdgeTag.ANALOGY,
                                source_form_id=src_f.form_id,
                                target_form_id=new_c.form.form_id,
                                source_slot_ids=tuple(s.slot_id for s in src_f.slots),
                                target_slot_ids=tuple(s.slot_id for s in new_c.form.slots),
                                note=note,
                            )
                        )
                    edge_counter += 1

                final_par = reinflected.model_copy(
                    update={
                        "class_id": new_cls_id,
                        "citation_cell_id": target_cit_id,
                        "cells": tuple(final_cells),
                    }
                )
                cit_cell = next(c for c in final_par.cells if c.cell_id == target_cit_id)
                updated_lex[cid] = entry.model_copy(
                    update={
                        "paradigm": final_par,
                        "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
                    }
                )
                pos_affected_cids.append(cid)

            _record_cids(pos_affected_cids)
            if record_truth and pos_affected_cids:
                replayed_events.append(
                    ev.model_copy(
                        update={
                            "affected_concept_ids": tuple(pos_affected_cids),
                            "affected_form_ids": tuple(pos_affected_fids),
                            "details": {
                                **ev.details,
                                "split_count": len(pos_affected_cids),
                            },
                        }
                    )
                )

    return updated_lex, replayed_edges, replayed_events, affected_cids_all


# ---------------------------------------------------------------------------
# Track A: Chronological Vertical Spine Simulation (Unified Prosody CTMC)
# ---------------------------------------------------------------------------


@dataclass
class _TrackABranchState:
    """Mutable live lineage state advanced chronologically along ``time_grid`` in Track A."""

    edge: PhyloEdge
    core_lexicon: dict[str, LexemeEntry]
    latent_pool: dict[str, LexemeEntry]
    inventory: PhonemeInventory
    templates: ParadigmTemplateSet
    prosody_cfg: ProsodyToneConfig
    grammar: SyllabificationGrammar
    branch_propensities: dict[RuleFamily, float]
    rng_areal_linkage: np.random.Generator
    scheduled: list[tuple[float, int, str, dict[str, Any]]]
    sched_cursor: int = 0
    actions: list[_RecordedVerticalAction] = field(default_factory=list)
    exec_rules: list[ExecutableSoundRule] = field(default_factory=list)
    rule_truths: list[ChronologicalRuleTruth] = field(default_factory=list)
    rule_extensions: list[RuleExtensionRecord] = field(default_factory=list)
    tail_events: list[TypologyTailEventRecord] = field(default_factory=list)
    all_edges: list[DerivationEdge] = field(default_factory=list)
    all_events: list[SimulationEventTruth] = field(default_factory=list)
    adopted_areal_rule_ids: set[str] = field(default_factory=set)
    prev_rule_family: RuleFamily | None = None
    rule_counter: int = 0
    step_order: int = 0
    morph_event_count: int = 0
    last_event_time_ky: float = 0.0
    had_phonological_mutation: bool = False
    had_prosody_shift_since_lengthening: bool = False
    tone_drift_history: dict[str, set[str]] = field(default_factory=dict)
    last_tone_flip_flop_pair: tuple[str, str] | None = None
    last_standalone_prosody_shift_ky: float | None = None
    last_standalone_prev_stress: str | None = None
    slot_recent_history: dict[str, list[tuple[float, str]]] = field(default_factory=dict)
    active_citation_cell_by_pos: dict[PartOfSpeech, str] = field(default_factory=dict)
    used_compound_pairs: set[tuple[str, str]] = field(default_factory=set)
    rejection_reasons: Counter[str] = field(default_factory=Counter)
    cached_precond_key: tuple[int, int, int, str] | None = None
    cached_precond: Any | None = None


def _compute_areal_tonal_neighbor_fraction(
    *,
    branch_id: str,
    t_ky: float,
    tonal_snapshot: Mapping[str, bool],
    geography: SimulatedGeography,
    config: SimulationConfig,
) -> tuple[float, bool]:
    """Compute proximity-weighted fraction of contemporaneous neighbors that are tonal."""
    if (
        not config.borrowing.enabled
        or float(config.prosody_tone.areal_tone_coupling_strength) <= 0.0
        or len(tonal_snapshot) < 2
    ):
        return 0.0, False
    weights = geography.donor_contact_weights(branch_id, t_ky)
    near_weights = [
        (other_bid, float(w))
        for other_bid, w in weights.items()
        if other_bid != branch_id and other_bid in tonal_snapshot and float(w) > 0.05
    ]
    if not near_weights:
        return 0.0, False
    w_sum = sum(w for _, w in near_weights)
    if w_sum <= 1e-12:
        return 0.0, False
    w_tonal = sum(w for other_bid, w in near_weights if tonal_snapshot[other_bid])
    return float(w_tonal / w_sum), True


def _run_track_a_vertical_spine(
    *,
    config: SimulationConfig,
    priors: BundledPriors,
    phylogeny: SimulatedPhylogeny,
    geography: SimulatedGeography,
    seeds: SeedHierarchy,
    grammar: SyllabificationGrammar,
    root_inventory: PhonemeInventory,
    family_propensities: Mapping[RuleFamily, float],
    root_core: dict[str, LexemeEntry],
    root_pool: dict[str, LexemeEntry],
    root_templates: ParadigmTemplateSet,
    concept_profiles: Mapping[str, ConceptProfile],
    time_grid: Sequence[float],
    family_rule_rate_per_ky: float | None = None,
    branch_b100: Mapping[str, float] | None = None,
    donor_envelope: DonorEnvelope | None = None,
) -> tuple[
    dict[str, _TrackABranchRecord],
    dict[str, dict[str, LexemeEntry]],
    dict[str, PhonemeInventory],
]:
    """Run global-chronological vertical evolution with prosody CTMC, stress/grammar drift, Sprachbund & linkage."""
    eff_family_rule_rate = (
        float(family_rule_rate_per_ky)
        if family_rule_rate_per_ky is not None
        else float(config.phonology.rule_rate_per_ky)
    )
    eff_branch_b100: Mapping[str, float] = branch_b100 if branch_b100 is not None else {}
    node_core: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_core}
    node_pool: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_pool}
    node_inv: dict[str, PhonemeInventory] = {phylogeny.root_id: root_inventory}
    node_templates: dict[str, ParadigmTemplateSet] = {phylogeny.root_id: root_templates}
    node_prosody_cfg: dict[str, ProsodyToneConfig] = {phylogeny.root_id: config.prosody_tone}
    node_grammar: dict[str, SyllabificationGrammar] = {phylogeny.root_id: grammar}
    node_stress: dict[str, str] = {phylogeny.root_id: config.prosody_tone.stress_system}
    node_propensities: dict[str, dict[RuleFamily, float]] = {
        phylogeny.root_id: dict(family_propensities)
    }
    node_slot_history: dict[str, dict[str, list[tuple[float, str]]]] = {phylogeny.root_id: {}}
    node_active_citation_cell: dict[str, dict[PartOfSpeech, str]] = {phylogeny.root_id: {}}
    node_used_compound_pairs: dict[str, set[tuple[str, str]]] = {phylogeny.root_id: set()}
    branch_records: dict[str, _TrackABranchRecord] = {}
    active: dict[str, _TrackABranchState] = {}
    # Rolling global history of executed segmental rules for Sprachbund areal diffusion:
    # (t_exec, donor_branch_id, donor_parent_id, executable_rule)
    recent_branch_rules: list[tuple[float, str, str, ExecutableSoundRule]] = []

    def _next_monotonic_time(st: _TrackABranchState, raw_t: float) -> float:
        clamped = min(float(st.edge.t_end_ky), max(float(st.edge.t_start_ky), float(raw_t)))
        t_out = max(float(st.last_event_time_ky), clamped)
        st.last_event_time_ky = t_out
        return t_out

    def _spawn_children(parent_id: str) -> None:
        parent_props = node_propensities[parent_id]
        for edge in phylogeny.outgoing_edges(parent_id):
            bid = edge.branch_id
            geo_b = geography.branch(bid)
            dt_phon = float(geo_b.effective_phon_length_ky)

            if edge.duration_ky >= 0.8 and float(config.phonology.clade_dirichlet_drift_kappa) > 0.0:
                rng_drift = seeds.branch_generator(
                    "phonology", bid, subkey="clade_propensity_drift"
                )
                branch_props = drift_clade_rule_propensities(
                    parent_props,
                    edge.duration_ky,
                    float(config.phonology.clade_dirichlet_drift_kappa),
                    rng_drift,
                )
            else:
                branch_props = dict(parent_props)
            node_propensities[edge.child_id] = branch_props

            rng_sc = seeds.branch_generator("sound_change", bid, subkey="rules")
            rng_morph_sched = seeds.branch_generator("morphology", bid, subkey="schedule")

            scheduled: list[tuple[float, int, str, dict[str, Any]]] = []
            seq_tie = 0

            # Sound-change rule slots (heterotachous family_rule_rate_per_ky, cap 28).
            # Anti-starvation: internal branches with effective_phon_length_ky >= 0.50 ky draw >= 1 attempt.
            lam_rules = max(0.0, eff_family_rule_rate * dt_phon)
            n_rules = (
                min(_MAX_RULES_PER_BRANCH, int(rng_sc.poisson(lam_rules)))
                if lam_rules > 0.0
                else 0
            )
            if not edge.is_terminal and dt_phon >= 0.50 and lam_rules > 0.0 and n_rules == 0:
                n_rules = 1
            if n_rules > 0:
                r_times = sorted(
                    float(x) for x in rng_sc.uniform(edge.t_start_ky, edge.t_end_ky, size=n_rules)
                )
                for rt in r_times:
                    scheduled.append((rt, seq_tie, "sound_rule", {}))
                    seq_tie += 1

            # Standalone diachronic stress-shift slots (v0.3 #3, dedicated CRN stream).
            ps_rate = float(config.prosody_tone.standalone_stress_shift_rate_per_ky)
            if ps_rate > 0.0 and dt_phon > 0.0:
                rng_ps_sched = seeds.branch_generator("prosody_shift", bid, subkey="schedule")
                n_ps = min(2, int(rng_ps_sched.poisson(max(0.0, ps_rate * dt_phon))))
                if n_ps > 0:
                    ps_times = sorted(
                        float(x)
                        for x in rng_ps_sched.uniform(edge.t_start_ky, edge.t_end_ky, size=n_ps)
                    )
                    for idx_ps, pst in enumerate(ps_times):
                        scheduled.append((pst, seq_tie, "prosody_shift", {"idx": idx_ps}))
                        seq_tie += 1

            # Morphological innovation slots scaled by effective phonological time dt_phon
            # (matching prosody & sound rules so 0.25x icelandic_isolate outgroups stay conservative!).
            m_cfg = config.morphology
            morph_specs: list[tuple[str, float, int]] = [
                ("clade_affixation", float(m_cfg.affix_innovation_rate_per_ky), 2),
                ("reduplication", float(m_cfg.reduplication_rate_per_ky), 2),
                ("boundary_fusion", float(m_cfg.boundary_fusion_rate_per_ky), 2),
                ("analogical_leveling", float(m_cfg.analogical_leveling_rate_per_ky), 2),
            ]
            if m_cfg.profile is not MorphologyProfile.ISOLATING:
                morph_specs.append(("citation_shift", float(m_cfg.citation_shift_rate_per_ky), 1))

            for m_kind, m_rate, m_cap in morph_specs:
                cnt = (
                    min(m_cap, int(rng_morph_sched.poisson(max(0.0, m_rate * dt_phon))))
                    if m_rate > 0.0 and dt_phon > 0.0
                    else 0
                )
                if cnt > 0:
                    m_times = sorted(
                        float(x)
                        for x in rng_morph_sched.uniform(edge.t_start_ky, edge.t_end_ky, size=cnt)
                    )
                    for idx_m, mt in enumerate(m_times):
                        scheduled.append((mt, seq_tie, m_kind, {"subkey": f"{m_kind}_{idx_m}"}))
                        seq_tie += 1

            # Diachronic paradigm feature evolution checkpoints scaled by dt_phon (v0.4, dedicated CRN subkeys).
            if (
                m_cfg.paradigm_evolution_enabled
                and (
                    m_cfg.profile is not MorphologyProfile.ISOLATING
                    or m_cfg.allow_isolating_grammaticalization
                )
                and edge.duration_ky > _TIME_EPS
                and dt_phon > _TIME_EPS
            ):
                n_pf = max(1, min(6, int(round(edge.duration_ky / 0.60))))
                dt_pf_cal = edge.duration_ky / float(n_pf)
                dt_pf_phon = dt_phon / float(n_pf)
                for pf_idx in range(n_pf):
                    t_pf = edge.t_start_ky + (pf_idx + 0.5) * dt_pf_cal
                    scheduled.append(
                        (
                            t_pf,
                            seq_tie,
                            "paradigm_feature_shift",
                            {"subkey": f"par_feat_{pf_idx}", "dt_feat": dt_pf_phon},
                        )
                    )
                    seq_tie += 1

            # Lexical replacement checkpoints aligned to global time grid sub-intervals.
            branch_cuts = (
                [edge.t_start_ky]
                + [
                    t
                    for t in time_grid
                    if (edge.t_start_ky + _TIME_EPS) < t < (edge.t_end_ky - _TIME_EPS)
                ]
                + [edge.t_end_ky]
            )
            for sub_idx in range(len(branch_cuts) - 1):
                t0, t1 = branch_cuts[sub_idx], branch_cuts[sub_idx + 1]
                dt_sub = t1 - t0
                if dt_sub > _TIME_EPS:
                    t_mid = 0.5 * (t0 + t1)
                    scheduled.append(
                        (
                            t_mid,
                            seq_tie,
                            "lexical_replacement",
                            {"sub_idx": sub_idx, "dt_sub": dt_sub, "t0": t0, "t1": t1},
                        )
                    )
                    seq_tie += 1

            scheduled.sort(key=lambda item: (item[0], item[1]))
            parent_hist = node_slot_history.get(parent_id, {})
            active[bid] = _TrackABranchState(
                edge=edge,
                core_lexicon=_clone_lexicon_for_variety(
                    node_core[parent_id], variety_id=edge.child_id
                ),
                latent_pool=_clone_lexicon_for_variety(
                    node_pool[parent_id], variety_id=edge.child_id
                ),
                inventory=node_inv[parent_id],
                templates=node_templates[parent_id],
                prosody_cfg=node_prosody_cfg[parent_id],
                grammar=node_grammar[parent_id],
                branch_propensities=branch_props,
                rng_areal_linkage=seeds.branch_generator("areal_linkage", bid),
                scheduled=scheduled,
                last_event_time_ky=float(edge.t_start_ky),
                slot_recent_history={
                    sid: list(hist) for sid, hist in parent_hist.items()
                },
                active_citation_cell_by_pos=dict(node_active_citation_cell.get(parent_id, {})),
                used_compound_pairs=set(node_used_compound_pairs.get(parent_id, set())),
            )

    def _validate_candidate_rule_on_branch(
        st: _TrackABranchState,
        rule: ExecutableSoundRule,
        t_ev: float,
        *,
        active_tone_map: dict[str, str],
        check_floors: bool = True,
        check_cycle: bool = True,
        check_observable: bool = True,
        strict_tail: bool = False,
    ) -> tuple[bool, str]:
        """Validate candidate rule (main, _push/drag escape, areal copy, linkage copy) on live state."""
        is_tono = rule.operation in (
            RuleOperation.TONOGENESIS_CODA,
            RuleOperation.REGISTROGENESIS_ONSET,
        )
        if is_tono:
            return True, ""
        dry_core, dry_edges, _, _, dry_aff_fids, _, _ = _apply_rule_to_lexicon(
            st.core_lexicon,
            rule,
            config=config,
            grammar=st.grammar,
            tone_map=active_tone_map,
            branch_id=st.edge.branch_id,
            event_id="EVT_DRY_CHECK",
            active_inventory=st.inventory,
            prosody_cfg_override=st.prosody_cfg,
            evolve_paradigms=True,
            record_edges=check_cycle,
        )
        if check_observable and not dry_aff_fids:
            st.rejection_reasons["hard:unobservable_zero_core_cell_slots"] += 1
            return False, "unobservable_zero_core_cell_slots"
        if (
            rule.operation is RuleOperation.DELETE
            and dry_aff_fids
            and _delete_empties_any_root_morph_vowels(st.core_lexicon, dry_core)
        ):
            st.rejection_reasons["hard:delete_empties_root_morph_vowels"] += 1
            return False, "delete_empties_root_morph_vowels"
        # Iter-7 SP2 & SP3: Proposal-time hard-pronounceability check (tautomorphemic only;
        # heteromorphemic C_i - C_i stays legal!) and vowel-breaking SPLIT monomorphemic VVV+ check.
        check_hp_branch = bool(
            dry_aff_fids
            and rule.enforce_hard_pronounceability
            and (
                rule.operation
                in (RuleOperation.DELETE, RuleOperation.EPENTHESIS, RuleOperation.METATHESIS)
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
        check_split_vvv_branch = bool(dry_aff_fids and rule.operation is RuleOperation.SPLIT)
        if check_hp_branch or check_split_vvv_branch:
            aff_fid_set = set(dry_aff_fids)
            for cid_h, post_ent_h in dry_core.items():
                pre_ent_h = st.core_lexicon.get(cid_h)
                if pre_ent_h is None:
                    continue
                pairs_h: list[tuple[WordForm, WordForm]] = [
                    (pf_h, qf_h)
                    for pf_h, qf_h in zip(pre_ent_h.citation_forms, post_ent_h.citation_forms)
                    if qf_h.form_id in aff_fid_set
                ]
                if pre_ent_h.paradigm is not None and post_ent_h.paradigm is not None:
                    post_cells_h = {c.cell_id: c.form for c in post_ent_h.paradigm.cells}
                    for pre_c_h in pre_ent_h.paradigm.cells:
                        post_cf_h = post_cells_h.get(pre_c_h.cell_id)
                        if post_cf_h is not None and post_cf_h.form_id in aff_fid_set:
                            pairs_h.append((pre_c_h.form, post_cf_h))
                for pre_f_h, post_f_h in pairs_h:
                    if check_split_vvv_branch and _creates_monomorphemic_vvv(pre_f_h, post_f_h):
                        st.rejection_reasons["hard:split_creates_monomorphemic_vvv"] += 1
                        return False, "split_creates_monomorphemic_vvv"
                    if check_hp_branch and _form_transition_violates_hard_pronounceability(
                        pre_f_h, post_f_h, st.grammar, operation=rule.operation
                    ):
                        st.rejection_reasons["hard:hard_pronounceability_violation"] += 1
                        return False, "hard_pronounceability_violation"
                    if check_hp_branch:
                        narrow_err_h = _form_transition_violates_narrow_phonotactic_guards(
                            pre_f_h,
                            post_f_h,
                            rule,
                            st.grammar,
                            stress_system=st.prosody_cfg.stress_system,
                        )
                        if narrow_err_h is not None:
                            st.rejection_reasons[f"hard:{narrow_err_h}"] += 1
                            return False, narrow_err_h
        if (
            rule.operation is RuleOperation.EPENTHESIS
            and rule.insert_symbol is not None
            and _fast_fv(rule.insert_symbol)["syllabic"] == "-"
            and dry_aff_fids
        ):
            # Reject consonant epenthesis (e.g. Ø > t / n _ s on word-final -ns#) if it creates
            # a new onset/coda cluster violation exceeding the branch's active syllable grammar.
            for cid_e, post_ent_e in dry_core.items():
                pre_ent_e = st.core_lexicon.get(cid_e)
                if pre_ent_e is None:
                    continue
                for pre_f_e, post_f_e in zip(pre_ent_e.citation_forms, post_ent_e.citation_forms):
                    if (
                        len(post_f_e.slots) > len(pre_f_e.slots)
                        and find_phonotactic_violations(post_f_e.slots, post_f_e.boundaries, st.grammar)
                        and not find_phonotactic_violations(pre_f_e.slots, pre_f_e.boundaries, st.grammar)
                    ):
                        st.rejection_reasons["hard:epenthesis_phonotactic_violation"] += 1
                        return False, "epenthesis_phonotactic_violation"
                if pre_ent_e.paradigm is not None and post_ent_e.paradigm is not None:
                    post_cells_e = {c.cell_id: c.form for c in post_ent_e.paradigm.cells}
                    for pre_c_e in pre_ent_e.paradigm.cells:
                        post_cf_e = post_cells_e.get(pre_c_e.cell_id)
                        if (
                            post_cf_e is not None
                            and len(post_cf_e.slots) > len(pre_c_e.form.slots)
                            and find_phonotactic_violations(post_cf_e.slots, post_cf_e.boundaries, st.grammar)
                            and not find_phonotactic_violations(pre_c_e.form.slots, pre_c_e.form.boundaries, st.grammar)
                        ):
                            st.rejection_reasons["hard:epenthesis_phonotactic_violation"] += 1
                            return False, "epenthesis_phonotactic_violation"
        if check_floors and dry_aff_fids:
            pre_core_counts = _collect_core_and_cell_segment_counts(st.core_lexicon)
            post_core_counts = _collect_core_and_cell_segment_counts(dry_core)
            ok_floor, floor_reason = _call_phono_floor_validator(
                set(post_core_counts),
                pre_segments=set(pre_core_counts),
                rule=rule,
                post_counts=post_core_counts,
                pre_counts=pre_core_counts,
                strict_tail=strict_tail,
            )
            if not ok_floor:
                tier_prefix = "soft_tail" if strict_tail else "hard"
                st.rejection_reasons[f"{tier_prefix}:floor:{floor_reason or 'failed'}"] += 1
                return False, f"floor:{floor_reason}"
        if check_cycle and dry_aff_fids and st.slot_recent_history:
            pruned_hist = _prune_slot_recent_history(st.slot_recent_history, t_ev)
            if pruned_hist:
                transitions = _extract_slot_transitions_between_lexicons(
                    st.core_lexicon, dry_core, dry_edges
                )
                if transitions and _call_phono_cycle_detector(transitions, pruned_hist):
                    st.rejection_reasons["hard:slot_trajectory_cycle"] += 1
                    return False, "slot_trajectory_cycle"
        return True, ""

    def _sync_branch_templates(st: _TrackABranchState) -> None:
        t_targets = _build_tone_targets_map(
            st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
        )
        st.templates = adapt_paradigm_templates_to_inventory(
            st.templates,
            st.inventory,
            tone_targets_map=t_targets,
        )

    def _execute_and_record_sound_rule(
        st: _TrackABranchState,
        rule: ExecutableSoundRule,
        t_ev: float,
        active_tone_map: dict[str, str],
        *,
        post_tone_inv: PhonemeInventory | None = None,
        extra_event_details: Mapping[str, str | int | float | bool | None] | None = None,
        areal_source_branch_id: str | None = None,
        areal_source_rule_id: str | None = None,
        linkage_group_id: str | None = None,
        linkage_origin_branch_id: str | None = None,
        allow_linkage_spread: bool = True,
        record_for_areal: bool = True,
        allow_identical_vv_coalesce: bool = True,
    ) -> bool:
        bid = st.edge.branch_id
        safe_bid = _cldf_frag(bid)
        pre_inv_snapshot = st.inventory
        pre_segments = st.inventory.segment_set
        pre_active_segments = _collect_live_active_segments(st.core_lexicon, st.inventory)
        ev_id = f"EVT_SC_{safe_bid}_{st.step_order:04d}"
        old_core_snapshot = st.core_lexicon
        is_tono_pre = rule.operation in (
            RuleOperation.TONOGENESIS_CODA,
            RuleOperation.REGISTROGENESIS_ONSET,
        )
        pre_vv_forms = (
            _count_forms_with_identical_vv_in_domain(old_core_snapshot)
            if (
                allow_identical_vv_coalesce
                and not is_tono_pre
                and rule.operation is not RuleOperation.COALESCE
            )
            else 0
        )

        ext_triples: list[tuple[str, str, str]] = []
        ext_cids: list[str] = []
        cit_ext_triples: list[tuple[str, str, str]] = []
        cit_ext_cids: list[str] = []
        new_core, c_edges, _, aff_cids, aff_fids, _, c_trans = _apply_rule_to_lexicon(
            st.core_lexicon,
            rule,
            config=config,
            grammar=st.grammar,
            tone_map=active_tone_map,
            branch_id=bid,
            event_id=ev_id,
            active_inventory=st.inventory,
            post_tone_inventory=post_tone_inv,
            prosody_cfg_override=st.prosody_cfg,
            evolve_paradigms=True,
            extension_triples_out=ext_triples,
            extension_cids_out=ext_cids,
            citation_extension_triples_out=cit_ext_triples,
            citation_extension_cids_out=cit_ext_cids,
        )
        is_tono_rule = rule.operation in (
            RuleOperation.TONOGENESIS_CODA,
            RuleOperation.REGISTROGENESIS_ONSET,
        )
        # Rule observability gate (#241 C5 / Iter-7 SP2): reject vacuous 0-hit rules in
        # core_lexicon + live paradigm cells so branch_rules.json never records 0-hit rules.
        if not aff_fids:
            if not is_tono_rule:
                st.rejection_reasons["unobservable_zero_core_cell_slots"] += 1
                _logger.info(
                    "SP2: Dropped 0-hit sound rule %s on branch %s in Track A",
                    rule.rule_id,
                    bid,
                )
                return False
            if post_tone_inv is None or (
                post_tone_inv.tone_realization_map == st.inventory.tone_realization_map
                and post_tone_inv.tone_regime == st.inventory.tone_regime
                and post_tone_inv.tone_domain == st.inventory.tone_domain
            ):
                st.rejection_reasons["unobservable_zero_core_cell_slots"] += 1
                _logger.info(
                    "SP2: Dropped 0-hit tonogenesis rule %s on branch %s in Track A",
                    rule.rule_id,
                    bid,
                )
                return False

        t_ev = _next_monotonic_time(st, t_ev)

        new_pool, _, _, _, pool_aff_fids, _, _ = _apply_rule_to_lexicon(
            st.latent_pool,
            rule,
            config=config,
            grammar=st.grammar,
            tone_map=active_tone_map,
            branch_id=bid,
            event_id=f"{ev_id}_pool",
            active_inventory=st.inventory,
            post_tone_inventory=post_tone_inv,
            prosody_cfg_override=st.prosody_cfg,
            evolve_paradigms=False,
            record_edges=False,
        )
        st.core_lexicon = new_core
        st.latent_pool = new_pool

        if not is_tono_rule and aff_fids:
            _update_slot_recent_history(
                st.slot_recent_history, old_core_snapshot, new_core, c_edges, t_ev
            )
            pre_c_cnts = _collect_core_and_cell_segment_counts(old_core_snapshot)
            post_c_cnts = _collect_core_and_cell_segment_counts(new_core)
            t_mult, t_tags = _call_score_typology_tail(
                set(post_c_cnts),
                set(pre_c_cnts),
                post_counts=post_c_cnts,
                pre_counts=pre_c_cnts,
            )
            if t_tags:
                desc_leaves = phylogeny.descendant_leaves(st.edge.child_id)
                chain_rids = tuple(r.rule_id for r in st.exec_rules) + (rule.rule_id,)
                pre_core_n = sum(1 for c in pre_c_cnts.values() if c >= 2)
                post_core_n = sum(1 for c in post_c_cnts.values() if c >= 2)
                for tag_name in t_tags:
                    st.tail_events.append(
                        TypologyTailEventRecord(
                            node_id=st.edge.child_id,
                            branch_id=bid,
                            leaf_ids=desc_leaves,
                            tag=tag_name,
                            rule_ids=chain_rids,
                            pre_count=pre_core_n,
                            post_count=post_core_n,
                            mult=round(min(1.0, max(0.0, t_mult)), 6),
                        )
                    )

        rule_mutated = bool(aff_fids) or bool(pool_aff_fids)
        if rule_mutated:
            st.had_phonological_mutation = True
        # Rebuild active working st.inventory strictly from core_lexicon U live paradigm cells U latent_pool
        # (NEVER silently corrupt st.latent_pool mid-branch with _nativize_lexicon_oov_segments!).
        if post_tone_inv is not None:
            st.inventory = _refresh_inventory_from_lexicon(
                st.inventory,
                st.core_lexicon,
                st.latent_pool,
                preserve_prev_segments=not rule_mutated,
                is_tonal=post_tone_inv.is_tonal,
                tone_categories=post_tone_inv.tone_categories,
                tone_realization_map=post_tone_inv.tone_realization_map,
                tone_regime=post_tone_inv.tone_regime,
                tone_domain=post_tone_inv.tone_domain,
                affix_tone_policy=post_tone_inv.affix_tone_policy,
                sandhi_regime=post_tone_inv.sandhi_regime,
                checked_tone_categories=post_tone_inv.checked_tone_categories,
                checked_opening_map=post_tone_inv.checked_opening_map,
            )
            st.templates = evolve_paradigm_templates_by_rule(
                st.templates,
                rule,
                inventory=st.inventory,
                grammar=st.grammar,
                prosody_cfg=st.prosody_cfg,
                tone_map=st.inventory.tone_realization_map or None,
                stress_system=st.prosody_cfg.stress_system,
                live_lexemes=st.core_lexicon,
            )
            _sync_branch_templates(st)
        else:
            st.inventory = _refresh_inventory_from_lexicon(
                st.inventory,
                st.core_lexicon,
                st.latent_pool,
                preserve_prev_segments=not rule_mutated,
            )
            st.templates = evolve_paradigm_templates_by_rule(
                st.templates,
                rule,
                inventory=st.inventory,
                grammar=st.grammar,
                prosody_cfg=st.prosody_cfg,
                tone_map=st.inventory.tone_realization_map or None,
                stress_system=st.prosody_cfg.stress_system,
                live_lexemes=st.core_lexicon,
            )
            if _templates_have_oov_segments(st.templates, st.inventory.segment_set):
                _sync_branch_templates(st)

        dsts = {dst for _, dst in c_trans}
        srcs = {src for src, _ in c_trans}
        lost_segments = pre_segments - st.inventory.segment_set
        caused_merger = (
            any(dst in pre_segments and dst not in srcs for dst in dsts)
            or (len(srcs) > len(dsts) and len(dsts) > 0)
            or (
                rule.operation
                in (
                    RuleOperation.COALESCE,
                    RuleOperation.DELETE,
                    RuleOperation.COMPENSATORY_LENGTHENING,
                )
                and bool(lost_segments)
                and bool(aff_cids)
            )
        )
        is_conditioned = bool(
            rule.left_context_predicate
            or rule.right_context_predicate
            or rule.left_context_predicates
            or rule.right_context_predicates
            or rule.syllable_position != "any"
        )
        caused_split = (
            is_conditioned and any(dst not in pre_segments for dst in dsts)
        ) or (rule.operation is RuleOperation.SPLIT and len(aff_cids) > 0)

        r_truth = to_chronological_rule_truth(
            rule,
            branch_id=bid,
            step_order=st.step_order,
            time_from_root_ky=t_ev,
            affected_form_count=len(aff_fids),
            caused_merger=caused_merger,
            caused_split=caused_split,
            caused_tonogenesis=is_tono_rule,
            inventory_segments=(
                pre_active_segments | _collect_live_active_segments(st.core_lexicon, st.inventory)
            ),
            syllable_grammar=st.grammar,
            tone_map=(active_tone_map if is_tono_rule else None),
            affix_tone_policy=(st.inventory.affix_tone_policy if is_tono_rule else None),
            pre_tone_map=(
                dict(pre_inv_snapshot.tone_realization_map)
                if rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                else None
            ),
            pre_checked_tone_categories=(
                pre_inv_snapshot.checked_tone_categories
                if rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                else None
            ),
            pre_tone_regime=(
                pre_inv_snapshot.tone_regime
                if rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                else None
            ),
            post_tone_regime=(
                st.inventory.tone_regime
                if rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                else None
            ),
            post_tone_domain=(
                st.inventory.tone_domain
                if rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                else None
            ),
            max_targets_per_tbu=int(st.prosody_cfg.max_targets_per_tbu),
            areal_source_branch_id=areal_source_branch_id,
            areal_source_rule_id=areal_source_rule_id,
            linkage_group_id=linkage_group_id,
            linkage_origin_branch_id=linkage_origin_branch_id,
        )

        ev_kind: Literal["sound_change", "tonogenesis"] = (
            "tonogenesis" if is_tono_rule else "sound_change"
        )
        ev_details: dict[str, str | int | float | bool | None] = {
            "operation": rule.operation.value,
            "rule_family": rule.rule_family.value,
            "dsl_projection": r_truth.dsl_projection,
            "caused_merger": caused_merger,
            "caused_split": caused_split,
            "affected_form_count": len(aff_fids),
        }
        if areal_source_branch_id is not None:
            ev_details["areal_source_branch_id"] = areal_source_branch_id
        if areal_source_rule_id is not None:
            ev_details["areal_source_rule_id"] = areal_source_rule_id
        if linkage_group_id is not None:
            ev_details["linkage_group_id"] = linkage_group_id
        if linkage_origin_branch_id is not None:
            ev_details["linkage_origin_branch_id"] = linkage_origin_branch_id
        if is_tono_rule:
            ev_details.update(_encode_tone_inventory_details(st.inventory, st.prosody_cfg))
        if extra_event_details:
            ev_details.update(extra_event_details)

        orig_rule_idx = len(st.rule_truths)
        orig_ev_idx = len(st.all_events)
        orig_act_idx = len(st.actions)

        st.all_edges.extend(c_edges)
        st.all_events.append(
            SimulationEventTruth(
                event_id=ev_id,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_ev,
                event_kind=ev_kind,
                rule_id=rule.rule_id,
                affected_concept_ids=tuple(aff_cids),
                affected_form_ids=tuple(aff_fids),
                details=ev_details,
            )
        )
        st.exec_rules.append(rule)
        if (
            rule.operation is RuleOperation.SUBSTITUTE
            and rule.syllable_position == "stressed"
            and rule.feature_delta.get("long") == "+"
        ):
            st.had_prosody_shift_since_lengthening = False
        st.rule_truths.append(r_truth)
        st.rule_extensions.append(
            RuleExtensionRecord(
                branch_id=bid,
                rule_id=rule.rule_id,
                step_order=st.step_order,
                operation=rule.operation.value,
                affected_concept_ids=tuple(dict.fromkeys(ext_cids)),
                extension_triples=tuple(ext_triples),
                citation_affected_concept_ids=tuple(sorted(set(cit_ext_cids))),
                citation_extension_triples=tuple(cit_ext_triples),
            )
        )
        st.actions.append(
            _RecordedVerticalAction(
                time_ky=t_ev,
                step_order=st.step_order,
                kind="sound_rule",
                rule=rule,
                tone_map_snapshot=dict(active_tone_map),
                post_inventory=st.inventory,
                active_stress_system=st.prosody_cfg.stress_system,
                rule_truth=r_truth,
                rule_event_details=ev_details,
            )
        )
        st.prev_rule_family = rule.rule_family
        st.rule_counter += 1
        st.step_order += 1

        if (
            record_for_areal
            and rule_mutated
            and aff_fids
            and not is_tono_rule
            and not _is_detached_escape_subrule(rule)
        ):
            recent_branch_rules.append((t_ev, bid, st.edge.parent_id, rule))

        # #3 Syllable-template grammar drift after coda deletion or vowel syncope.
        if (
            rule_mutated
            and float(config.phonology.syllable_drift_rate_per_ky) > 0.0
            and rule.operation in (RuleOperation.DELETE, RuleOperation.TONOGENESIS_CODA)
        ):
            targets_vowel = (
                rule.operation is RuleOperation.DELETE
                and (
                    rule.target_predicate.get("syllabic") == "+"
                    or (
                        bool(rule.target_symbols)
                        and all(_fast_fv(s)["syllabic"] == "+" for s in rule.target_symbols)
                    )
                )
            )
            is_coda_del = (rule.operation is RuleOperation.TONOGENESIS_CODA) or (
                rule.operation is RuleOperation.DELETE
                and not targets_vowel
                and rule.syllable_position in ("coda", "word_final", "any")
            )
            if is_coda_del or targets_vowel:
                old_g = st.grammar
                all_live_g = _collect_all_live_forms(st.core_lexicon)
                new_g = evaluate_syllable_grammar_drift(
                    all_live_g,
                    old_g,
                    recent_coda_deletion=is_coda_del,
                    recent_vowel_syncope=targets_vowel,
                )
                # Iter-3 RC4: never lower max_coda or max_onset if ANY form/paradigm cell violates new_g.
                if (new_g.max_coda < old_g.max_coda or new_g.max_onset < old_g.max_onset) and not _grammar_lowering_is_violation_free(
                    st.core_lexicon, new_g
                ):
                    new_g = old_g
                if (new_g.max_onset, new_g.max_coda) != (old_g.max_onset, old_g.max_coda):
                    st.grammar = new_g
                    st.core_lexicon, g_aff_cids, g_aff_fids = _resyllabify_lexicon(
                        st.core_lexicon, new_g, st.prosody_cfg.stress_system
                    )
                    st.latent_pool, _, _ = _resyllabify_lexicon(
                        st.latent_pool, new_g, st.prosody_cfg.stress_system
                    )
                    t_drift = _next_monotonic_time(
                        st, min(st.edge.t_end_ky - 1e-8, t_ev + 1e-7)
                    )
                    ps_ev_id = f"EVT_PROSODY_{safe_bid}_{st.step_order:04d}"
                    ps_details: dict[str, str | int | float | bool | None] = {
                        "reason": "syllable_grammar_drift",
                        "previous_stress_system": st.prosody_cfg.stress_system,
                        "reanalyzed_stress_system": st.prosody_cfg.stress_system,
                        "previous_max_onset": old_g.max_onset,
                        "max_onset": new_g.max_onset,
                        "previous_max_coda": old_g.max_coda,
                        "max_coda": new_g.max_coda,
                        "tone_constraint_config_json": json.dumps(
                            build_tone_constraint_config(st.inventory, st.prosody_cfg),
                            sort_keys=True,
                            ensure_ascii=False,
                        ),
                    }
                    st.all_events.append(
                        SimulationEventTruth(
                            event_id=ps_ev_id,
                            branch_id=bid,
                            step_order=st.step_order,
                            time_from_root_ky=t_drift,
                            event_kind="prosody_shift",
                            affected_concept_ids=tuple(g_aff_cids),
                            affected_form_ids=tuple(g_aff_fids),
                            details=ps_details,
                        )
                    )
                    st.actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_drift,
                            step_order=st.step_order,
                            kind="prosody_shift",
                            post_inventory=st.inventory,
                            active_stress_system=st.prosody_cfg.stress_system,
                            prosody_shift_details=ps_details,
                        )
                    )
                    st.step_order += 1

        # #7 Post-split dialect-continuum / wave-model linkage sharing across active sister branches.
        lnk_prob0 = float(config.phonology.linkage_sharing_prob)
        lnk_win = float(config.phonology.linkage_window_ky)
        lnk_rad = float(config.phonology.linkage_radius)
        t_split_p = float(st.edge.t_start_ky)
        if (
            allow_linkage_spread
            and rule_mutated
            and not is_tono_rule
            and lnk_prob0 > 0.0
            and lnk_win > 0.0
            and 0.0 < (t_ev - t_split_p) <= lnk_win
        ):
            my_island = geography.branch(bid).island_group_id
            l_grp = f"LNK_{safe_bid}_{_cldf_frag(rule.rule_id)}"
            shared_any = False
            for sib_bid in sorted(active):
                if sib_bid == bid:
                    continue
                sib_st = active[sib_bid]
                if sib_st.edge.parent_id != st.edge.parent_id:
                    continue
                if len(sib_st.exec_rules) >= _MAX_RULES_PER_BRANCH:
                    continue
                if geography.branch(sib_bid).island_group_id != my_island:
                    continue
                if t_ev < sib_st.edge.t_start_ky - _TIME_EPS or t_ev > sib_st.edge.t_end_ky + _TIME_EPS:
                    continue
                d_sib = geography.effective_distance(bid, sib_bid, t_ev)
                if d_sib > lnk_rad:
                    continue
                p_lnk = (
                    lnk_prob0
                    * math.exp(-(t_ev - t_split_p) / max(1e-6, lnk_win))
                    * math.exp(-d_sib / max(1e-6, lnk_rad))
                )
                if float(st.rng_areal_linkage.random()) >= p_lnk:
                    continue
                sib_forms = tuple(
                    entry.citation_forms[0] for entry in sib_st.core_lexicon.values()
                )
                sib_all_live_forms = tuple(_collect_all_live_forms(sib_st.core_lexicon))
                sib_words = tuple(
                    tuple(s.symbol for s in f.slots) for f in sib_all_live_forms
                )
                sib_rid = f"R_{_cldf_frag(sib_bid)}_{sib_st.rule_counter:04d}_lnk"
                sib_cfg = (
                    config
                    if sib_st.prosody_cfg == config.prosody_tone
                    else config.model_copy(update={"prosody_tone": sib_st.prosody_cfg})
                )
                adapt_sig_sib = inspect.signature(adapt_rule_for_recipient_branch).parameters
                adapt_kwargs_sib: dict[str, Any] = {}
                if "recipient_forms" in adapt_sig_sib:
                    adapt_kwargs_sib["recipient_forms"] = sib_forms
                if "candidate_forms" in adapt_sig_sib:
                    adapt_kwargs_sib["candidate_forms"] = sib_all_live_forms
                if "syllable_grammar" in adapt_sig_sib:
                    adapt_kwargs_sib["syllable_grammar"] = sib_st.grammar
                adapted = adapt_rule_for_recipient_branch(
                    rule,
                    sib_st.inventory,
                    sib_cfg,
                    new_rule_id=sib_rid,
                    lexical_words=sib_words,
                    **adapt_kwargs_sib,
                )
                if adapted is None:
                    continue
                adapted = _call_phono_regenerate_rule(
                    adapted,
                    inventory_segments=_collect_live_active_segments(
                        sib_st.core_lexicon, sib_st.inventory
                    ),
                    syllable_grammar=sib_st.grammar,
                )
                sib_forms = tuple(entry.citation_forms[0] for entry in sib_st.core_lexicon.values())
                check_h_kwargs_sib: dict[str, Any] = {}
                if "candidate_forms" in inspect.signature(_check_homeostasis_and_activity).parameters:
                    check_h_kwargs_sib["candidate_forms"] = sib_all_live_forms
                ok_h, aff_h, _, _ = _check_homeostasis_and_activity(
                    adapted,
                    sib_st.inventory,
                    sib_forms,
                    sib_cfg,
                    sib_st.grammar,
                    **check_h_kwargs_sib,
                )
                if not ok_h or aff_h <= 0:
                    continue
                t_lnk = min(sib_st.edge.t_end_ky - 1e-8, max(sib_st.edge.t_start_ky + 1e-8, t_ev))
                ok_guard, _ = _validate_candidate_rule_on_branch(
                    sib_st,
                    adapted,
                    t_lnk,
                    active_tone_map=sib_st.inventory.copy_tone_map(),
                    strict_tail=True,
                )
                if not ok_guard:
                    continue
                ran_lnk = _execute_and_record_sound_rule(
                    sib_st,
                    adapted,
                    t_lnk,
                    sib_st.inventory.copy_tone_map(),
                    linkage_group_id=l_grp,
                    linkage_origin_branch_id=bid,
                    allow_linkage_spread=False,
                    record_for_areal=False,
                )
                if ran_lnk:
                    shared_any = True

            if shared_any:
                st.rule_truths[orig_rule_idx] = st.rule_truths[orig_rule_idx].model_copy(
                    update={
                        "linkage_group_id": l_grp,
                        "linkage_origin_branch_id": bid,
                    }
                )
                orig_ev = st.all_events[orig_ev_idx]
                upd_ev_details = dict(orig_ev.details)
                upd_ev_details["linkage_group_id"] = l_grp
                upd_ev_details["linkage_origin_branch_id"] = bid
                st.all_events[orig_ev_idx] = orig_ev.model_copy(update={"details": upd_ev_details})
                st.actions[orig_act_idx] = replace(
                    st.actions[orig_act_idx],
                    rule_truth=st.rule_truths[orig_rule_idx],
                    rule_event_details=upd_ev_details,
                )

        # Iter-5 RCD.4c: Whenever an executed branch rule creates >= 2 forms containing adjacent
        # identical vowels (e.g. i i, e e), immediately execute and log an explicit COALESCE rule
        # (i i > iː / i) as the next chronological rule (100% Oracle & ForwardRuleEngine replayable).
        if (
            allow_identical_vv_coalesce
            and rule_mutated
            and not is_tono_rule
            and rule.operation is not RuleOperation.COALESCE
            and len(st.exec_rules) < _MAX_RULES_PER_BRANCH
        ):
            post_vv_forms = _count_forms_with_identical_vv_in_domain(st.core_lexicon)
            if post_vv_forms >= 2 and post_vv_forms > pre_vv_forms:
                t_coal = min(
                    st.edge.t_end_ky - 1e-8,
                    max(st.last_event_time_ky, t_ev + 1e-6),
                )
                coal_rule = _call_build_identical_vowel_coalesce_rule(
                    tuple(_collect_all_live_forms(st.core_lexicon)),
                    branch_id=safe_bid,
                    rule_index=st.rule_counter,
                    step_order=st.step_order,
                    time_from_root_ky=t_coal,
                    inventory_segments=_collect_live_active_segments(
                        st.core_lexicon, st.inventory
                    ),
                    min_forms=2,
                    syllable_grammar=st.grammar,
                )
                if coal_rule is not None:
                    ok_coal, _ = _validate_candidate_rule_on_branch(
                        st,
                        coal_rule,
                        t_coal,
                        active_tone_map=st.inventory.copy_tone_map(),
                        check_cycle=False,
                    )
                    if ok_coal:
                        _execute_and_record_sound_rule(
                            st,
                            coal_rule,
                            t_coal,
                            st.inventory.copy_tone_map(),
                            allow_linkage_spread=False,
                            record_for_areal=False,
                            allow_identical_vv_coalesce=False,
                        )
        return True

    def _execute_tone_loss(
        st: _TrackABranchState,
        t_ev: float,
        tx_res: Any,
    ) -> None:
        t_ev = _next_monotonic_time(st, t_ev)
        bid = st.edge.branch_id
        safe_bid = _cldf_frag(bid)
        ev_id = f"EVT_TLOSS_{safe_bid}_{st.step_order:04d}"
        reanalyzed = tx_res.details.get("reanalyzed_stress_system")
        new_stress = (
            str(reanalyzed)
            if isinstance(reanalyzed, str) and reanalyzed
            else st.prosody_cfg.stress_system
        )
        if new_stress != st.prosody_cfg.stress_system:
            st.prosody_cfg = st.prosody_cfg.model_copy(update={"stress_system": new_stress})

        st.core_lexicon, tl_edges, aff_cids, aff_fids = _apply_tonoexodus_to_lexicon(
            st.core_lexicon,
            stress_system=st.prosody_cfg.stress_system,
            grammar=st.grammar,
            branch_id=bid,
            event_id=ev_id,
            record_edges=True,
        )
        st.latent_pool, _, _, _ = _apply_tonoexodus_to_lexicon(
            st.latent_pool,
            stress_system=st.prosody_cfg.stress_system,
            grammar=st.grammar,
            branch_id=bid,
            event_id=f"{ev_id}_pool",
            record_edges=False,
        )
        st.inventory = _refresh_inventory_from_lexicon(
            st.inventory,
            st.core_lexicon,
            st.latent_pool,
            preserve_prev_segments=True,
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
        _sync_branch_templates(st)
        ev_details = dict(tx_res.details)
        ev_details.update(_encode_tone_inventory_details(st.inventory, st.prosody_cfg))
        ev_details["affected_form_count"] = len(aff_fids)
        st.all_edges.extend(tl_edges)
        st.all_events.append(
            SimulationEventTruth(
                event_id=ev_id,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_ev,
                event_kind="tone_loss",
                affected_concept_ids=tuple(aff_cids),
                affected_form_ids=tuple(aff_fids),
                details=ev_details,
            )
        )
        st.actions.append(
            _RecordedVerticalAction(
                time_ky=t_ev,
                step_order=st.step_order,
                kind="tone_loss",
                post_inventory=st.inventory,
                tone_loss_details=ev_details,
                active_stress_system=st.prosody_cfg.stress_system,
            )
        )
        st.step_order += 1

    def _is_tone_drift_reversal(st: _TrackABranchState, td_res: Any) -> bool:
        """Return True if ``td_res`` would reverse a prior contour drift / flip-flop on this branch."""
        det = getattr(td_res, "details", None) or {}
        if det.get("skipped"):
            return False
        kind = det.get("kind")
        if kind == "contour_shift":
            cat = str(det.get("category", ""))
            new_chao = str(det.get("new_chao", ""))
            return bool(cat and new_chao and new_chao in st.tone_drift_history.get(cat, set()))
        if kind == "flip_flop":
            cat_a = str(det.get("cat_a", ""))
            cat_b = str(det.get("cat_b", ""))
            new_a = str(det.get("new_a", ""))
            new_b = str(det.get("new_b", ""))
            pair = (min(cat_a, cat_b), max(cat_a, cat_b))
            if st.last_tone_flip_flop_pair is not None and pair == st.last_tone_flip_flop_pair:
                return True
            if cat_a and new_a and new_a in st.tone_drift_history.get(cat_a, set()):
                return True
            if cat_b and new_b and new_b in st.tone_drift_history.get(cat_b, set()):
                return True
        return False

    def _record_tone_drift_history(
        st: _TrackABranchState,
        td_res: Any,
        prev_tone_map: Mapping[str, str],
    ) -> None:
        det = getattr(td_res, "details", None) or {}
        kind = det.get("kind")
        if kind == "contour_shift":
            cat = str(det.get("category", ""))
            old_chao = str(det.get("old_chao", prev_tone_map.get(cat, "")))
            if cat and old_chao:
                st.tone_drift_history.setdefault(cat, set()).add(old_chao)
            st.last_tone_flip_flop_pair = None
        elif kind == "flip_flop":
            cat_a = str(det.get("cat_a", ""))
            cat_b = str(det.get("cat_b", ""))
            if cat_a and cat_a in prev_tone_map:
                st.tone_drift_history.setdefault(cat_a, set()).add(prev_tone_map[cat_a])
            if cat_b and cat_b in prev_tone_map:
                st.tone_drift_history.setdefault(cat_b, set()).add(prev_tone_map[cat_b])
            if cat_a and cat_b:
                st.last_tone_flip_flop_pair = (min(cat_a, cat_b), max(cat_a, cat_b))

    def _execute_tone_drift_or_merger(
        st: _TrackABranchState,
        t_ev: float,
        td_res: Any,
    ) -> None:
        if td_res.stage == "tonoexodus":
            _execute_tone_loss(st, t_ev, td_res)
            return
        if td_res.details.get("skipped"):
            return
        prev_tone_map = st.inventory.copy_tone_map()
        bid = st.edge.branch_id
        safe_bid = _cldf_frag(bid)
        ev_id = f"EVT_TDRIFT_{safe_bid}_{st.step_order:04d}"
        merged_from = td_res.details.get("merged_from")
        merged_into = td_res.details.get("merged_into")
        demoted = bool(td_res.details.get("demoted_to_simple", False))
        new_inv = td_res.inventory
        new_tmap = dict(new_inv.tone_realization_map)

        new_core_lexicon, td_edges, aff_cids, aff_fids = _apply_tone_drift_map_to_lexicon(
            st.core_lexicon,
            tone_map=new_tmap,
            merged_from=str(merged_from) if merged_from is not None else None,
            merged_into=str(merged_into) if merged_into is not None else None,
            config=config,
            grammar=st.grammar,
            branch_id=bid,
            event_id=ev_id,
            post_inventory=new_inv,
            prosody_cfg_override=st.prosody_cfg,
            demoted_to_simple=demoted,
            record_edges=True,
        )
        # Iter-10 Zero-Load tone_drift skip: never emit a vacuous 0-hit contour drift
        # or mutate tone_realization_map on Track A when 0 live core forms change!
        if td_res.stage == "contour_drift" and not aff_fids:
            return
        t_ev = _next_monotonic_time(st, t_ev)
        st.core_lexicon = new_core_lexicon
        st.latent_pool, _, _, _ = _apply_tone_drift_map_to_lexicon(
            st.latent_pool,
            tone_map=new_tmap,
            merged_from=str(merged_from) if merged_from is not None else None,
            merged_into=str(merged_into) if merged_into is not None else None,
            config=config,
            grammar=st.grammar,
            branch_id=bid,
            event_id=f"{ev_id}_pool",
            post_inventory=new_inv,
            prosody_cfg_override=st.prosody_cfg,
            demoted_to_simple=demoted,
            record_edges=False,
        )
        st.inventory = _refresh_inventory_from_lexicon(
            st.inventory,
            st.core_lexicon,
            st.latent_pool,
            preserve_prev_segments=True,
            is_tonal=new_inv.is_tonal,
            tone_categories=new_inv.tone_categories,
            tone_realization_map=new_tmap,
            tone_regime=new_inv.tone_regime,
            tone_domain=new_inv.tone_domain,
            affix_tone_policy=new_inv.affix_tone_policy,
            sandhi_regime=new_inv.sandhi_regime,
            checked_tone_categories=new_inv.checked_tone_categories,
            checked_opening_map=new_inv.checked_opening_map,
        )
        _record_tone_drift_history(st, td_res, prev_tone_map)
        _sync_branch_templates(st)
        ev_details = dict(td_res.details)
        ev_details.update(_encode_tone_inventory_details(st.inventory, st.prosody_cfg))
        st.all_edges.extend(td_edges)
        st.all_events.append(
            SimulationEventTruth(
                event_id=ev_id,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_ev,
                event_kind="tone_drift",
                affected_concept_ids=tuple(aff_cids),
                affected_form_ids=tuple(aff_fids),
                details=ev_details,
            )
        )
        st.actions.append(
            _RecordedVerticalAction(
                time_ky=t_ev,
                step_order=st.step_order,
                kind="tone_drift",
                tone_map_snapshot=new_tmap,
                post_inventory=st.inventory,
                tone_drift_details=ev_details,
                active_stress_system=st.prosody_cfg.stress_system,
            )
        )
        st.step_order += 1

    def _execute_scheduled_item(
        st: _TrackABranchState,
        t_ev: float,
        ev_type: str,
        payload: Mapping[str, Any],
    ) -> None:
        bid = st.edge.branch_id
        safe_bid = _cldf_frag(bid)
        geo_b = geography.branch(bid)
        dt_phon = float(geo_b.effective_phon_length_ky)
        eff_stress = st.prosody_cfg.stress_system

        def syllabify_fn(form: WordForm) -> WordForm:
            return syllabify_word(form, grammar=st.grammar, stress_system=eff_stress)

        if ev_type == "sound_rule":
            # Enforce hard per-branch rule cap including Martinet push-chain pairs (M1).
            remaining_slots = _MAX_RULES_PER_BRANCH - len(st.exec_rules)
            if remaining_slots <= 0:
                return
            core_forms_sample = tuple(entry.citation_forms[0] for entry in st.core_lexicon.values())
            branch_cfg = (
                config
                if st.prosody_cfg == config.prosody_tone
                else config.model_copy(update={"prosody_tone": st.prosody_cfg})
            )

            # #6 Sprachbund areal sound-change diffusion from contemporaneous non-sister neighbors.
            # Requires pairwise spatial contact >= 0.08 (blocks d=8.5 cross-ocean island-mainland leaks),
            # forbids detached _push/_drag escape sub-rules, validates recipient floors & slot cycles,
            # regenerates recipient DSL/description, and stamps actual diffusion time t_ev.
            areal_strength = float(config.phonology.areal_phon_coupling_strength)
            if areal_strength > 0.0 and recent_branch_rules:
                d_weights = geography.donor_contact_weights(bid, t_ev)
                areal_cands: list[tuple[str, ExecutableSoundRule, float]] = []
                for t_exec, donor_bid, donor_parent_id, donor_rule in recent_branch_rules:
                    dt_lag = t_ev - t_exec
                    if dt_lag <= 0.0 or dt_lag > 0.60:
                        continue
                    if donor_bid == bid or donor_parent_id == st.edge.parent_id:
                        continue
                    if donor_rule.rule_id in st.adopted_areal_rule_ids:
                        continue
                    if _is_detached_escape_subrule(donor_rule):
                        continue
                    w_spatial = float(geography.contact_weight(donor_bid, bid, t_ev))
                    if w_spatial < _MIN_AREAL_CONTACT_WEIGHT:
                        continue
                    w_d = float(d_weights.get(donor_bid, 0.0))
                    if w_d > 0.0:
                        # Iter-4 B5.2: Sharpen donor selection by w_spatial**3 while preserving
                        # geography.contact_weight, _MIN_AREAL_CONTACT_WEIGHT, and p_areal volume.
                        areal_cands.append((donor_bid, donor_rule, w_spatial ** 3))
                if areal_cands:
                    c_factor = geography.normalized_contact_factor(bid, t_ev)
                    max_w_spatial = max(
                        float(geography.contact_weight(dbid, bid, t_ev))
                        for dbid, _, _ in areal_cands
                    )
                    eff_areal_contact = max(c_factor, max_w_spatial)
                    if eff_areal_contact >= _MIN_AREAL_CONTACT_WEIGHT:
                        if areal_strength >= 0.50:
                            p_areal = min(
                                0.80,
                                0.72 * areal_strength * min(1.5, max(0.85, eff_areal_contact)),
                            )
                        else:
                            p_areal = min(0.45, 0.22 * areal_strength * eff_areal_contact)
                        if float(st.rng_areal_linkage.random()) < p_areal:
                            all_live_areal_pre = tuple(_collect_all_live_forms(st.core_lexicon))
                            core_words = tuple(
                                tuple(s.symbol for s in f.slots) for f in all_live_areal_pre
                            )
                            remaining_cands = list(areal_cands)
                            max_tries = min(5, len(remaining_cands))
                            for _ in range(max_tries):
                                w_arr = np.array([c[2] for c in remaining_cands], dtype=np.float64)
                                w_sum = float(w_arr.sum())
                                if w_sum <= 0.0:
                                    break
                                w_arr /= w_sum
                                pick_i = int(st.rng_areal_linkage.choice(len(remaining_cands), p=w_arr))
                                donor_bid, donor_rule, _ = remaining_cands.pop(pick_i)
                                adapted_id = f"R_{safe_bid}_{st.rule_counter:04d}_areal"
                                all_live_areal = tuple(_collect_all_live_forms(st.core_lexicon))
                                adapt_sig_areal = inspect.signature(adapt_rule_for_recipient_branch).parameters
                                adapt_kwargs_areal: dict[str, Any] = {}
                                if "recipient_forms" in adapt_sig_areal:
                                    adapt_kwargs_areal["recipient_forms"] = core_forms_sample
                                if "candidate_forms" in adapt_sig_areal:
                                    adapt_kwargs_areal["candidate_forms"] = all_live_areal
                                if "syllable_grammar" in adapt_sig_areal:
                                    adapt_kwargs_areal["syllable_grammar"] = st.grammar
                                adapted = adapt_rule_for_recipient_branch(
                                    donor_rule,
                                    st.inventory,
                                    branch_cfg,
                                    new_rule_id=adapted_id,
                                    lexical_words=core_words,
                                    **adapt_kwargs_areal,
                                )
                                if adapted is None:
                                    continue
                                adapted = _call_phono_regenerate_rule(
                                    adapted,
                                    inventory_segments=_collect_live_active_segments(
                                        st.core_lexicon, st.inventory
                                    ),
                                    syllable_grammar=st.grammar,
                                )
                                check_h_kwargs_areal: dict[str, Any] = {}
                                if "candidate_forms" in inspect.signature(_check_homeostasis_and_activity).parameters:
                                    check_h_kwargs_areal["candidate_forms"] = all_live_areal
                                ok_h, aff_h, _, _ = _check_homeostasis_and_activity(
                                    adapted,
                                    st.inventory,
                                    core_forms_sample,
                                    branch_cfg,
                                    st.grammar,
                                    **check_h_kwargs_areal,
                                )
                                if not ok_h or aff_h <= 0:
                                    continue
                                ok_guard, _ = _validate_candidate_rule_on_branch(
                                    st,
                                    adapted,
                                    t_ev,
                                    active_tone_map=st.inventory.copy_tone_map(),
                                    strict_tail=True,
                                )
                                if not ok_guard:
                                    continue
                                st.adopted_areal_rule_ids.add(donor_rule.rule_id)
                                ran_areal = _execute_and_record_sound_rule(
                                    st,
                                    adapted,
                                    t_ev,
                                    st.inventory.copy_tone_map(),
                                    areal_source_branch_id=donor_bid,
                                    areal_source_rule_id=donor_rule.rule_id,
                                    allow_linkage_spread=True,
                                    record_for_areal=False,
                                )
                                if ran_areal:
                                    return

            # Areal syllable-grammar convergence (max_coda / max_onset) under high-contact Sprachbund.
            if areal_strength >= 0.50 and len(active) >= 2:
                d_weights_g = geography.donor_contact_weights(bid, t_ev)
                nb_grams = [
                    (other_st.grammar, float(geography.contact_weight(other_bid, bid, t_ev)) ** 3)
                    for other_bid, other_st in active.items()
                    if other_bid != bid
                    and other_st.edge.parent_id != st.edge.parent_id
                    and float(geography.contact_weight(other_bid, bid, t_ev)) >= _MIN_AREAL_CONTACT_WEIGHT
                    and float(d_weights_g.get(other_bid, 0.0)) > 0.0
                    and (other_st.grammar.max_onset, other_st.grammar.max_coda)
                    != (st.grammar.max_onset, st.grammar.max_coda)
                ]
                if nb_grams and float(st.rng_areal_linkage.random()) < min(
                    0.25, 0.16 * areal_strength
                ):
                    w_tot_g = sum(w for _, w in nb_grams)
                    if w_tot_g > 0.0:
                        tgt_ons = int(
                            round(sum(g.max_onset * w for g, w in nb_grams) / w_tot_g)
                        )
                        tgt_cod = int(
                            round(sum(g.max_coda * w for g, w in nb_grams) / w_tot_g)
                        )
                        old_g = st.grammar
                        new_ons = old_g.max_onset + (
                            1 if tgt_ons > old_g.max_onset else (-1 if tgt_ons < old_g.max_onset else 0)
                        )
                        new_cod = old_g.max_coda + (
                            1 if tgt_cod > old_g.max_coda else (-1 if tgt_cod < old_g.max_coda else 0)
                        )
                        new_ons = max(1, min(3, new_ons))
                        new_cod = max(0, min(3, new_cod))
                        if (new_ons < old_g.max_onset or new_cod < old_g.max_coda) and st.core_lexicon:
                            cand_g = old_g.with_limits(max_onset=new_ons, max_coda=new_cod)
                            # Iter-3 RC4: require strictly 0 violations across core_lexicon U all live paradigm cells.
                            if not _grammar_lowering_is_violation_free(st.core_lexicon, cand_g):
                                if new_ons < old_g.max_onset:
                                    new_ons = old_g.max_onset
                                if new_cod < old_g.max_coda:
                                    new_cod = old_g.max_coda
                        if (new_ons, new_cod) != (old_g.max_onset, old_g.max_coda):
                            new_g = old_g.with_limits(max_onset=new_ons, max_coda=new_cod)
                            st.grammar = new_g
                            st.core_lexicon, g_aff_cids, g_aff_fids = _resyllabify_lexicon(
                                st.core_lexicon, new_g, st.prosody_cfg.stress_system
                            )
                            st.latent_pool, _, _ = _resyllabify_lexicon(
                                st.latent_pool, new_g, st.prosody_cfg.stress_system
                            )
                            t_ag = _next_monotonic_time(
                                st, max(st.edge.t_start_ky + 1e-8, t_ev)
                            )
                            ps_ev_id = f"EVT_PROSODY_{safe_bid}_{st.step_order:04d}"
                            ps_details_ag: dict[str, str | int | float | bool | None] = {
                                "reason": "areal_syllable_grammar_convergence",
                                "previous_stress_system": st.prosody_cfg.stress_system,
                                "reanalyzed_stress_system": st.prosody_cfg.stress_system,
                                "previous_max_onset": old_g.max_onset,
                                "max_onset": new_g.max_onset,
                                "previous_max_coda": old_g.max_coda,
                                "max_coda": new_g.max_coda,
                                "tone_constraint_config_json": json.dumps(
                                    build_tone_constraint_config(st.inventory, st.prosody_cfg),
                                    sort_keys=True,
                                    ensure_ascii=False,
                                ),
                            }
                            st.all_events.append(
                                SimulationEventTruth(
                                    event_id=ps_ev_id,
                                    branch_id=bid,
                                    step_order=st.step_order,
                                    time_from_root_ky=t_ag,
                                    event_kind="prosody_shift",
                                    affected_concept_ids=tuple(g_aff_cids),
                                    affected_form_ids=tuple(g_aff_fids),
                                    details=ps_details_ag,
                                )
                            )
                            st.actions.append(
                                _RecordedVerticalAction(
                                    time_ky=t_ag,
                                    step_order=st.step_order,
                                    kind="prosody_shift",
                                    post_inventory=st.inventory,
                                    active_stress_system=st.prosody_cfg.stress_system,
                                    prosody_shift_details=ps_details_ag,
                                )
                            )
                            st.step_order += 1

            pruned_slot_hist = _prune_slot_recent_history(st.slot_recent_history, t_ev)
            sample_params = inspect.signature(sample_next_sound_rule).parameters
            sample_extra_kwargs: dict[str, Any] = {}
            if "slot_recent_history" in sample_params:
                sample_extra_kwargs["slot_recent_history"] = pruned_slot_hist
            if "had_prosody_shift_since_lengthening" in sample_params:
                sample_extra_kwargs["had_prosody_shift_since_lengthening"] = (
                    st.had_prosody_shift_since_lengthening
                )
            if "candidate_forms" in sample_params:
                sample_extra_kwargs["candidate_forms"] = tuple(
                    _collect_all_live_forms(st.core_lexicon)
                )
            if "max_attempts" in sample_params:
                sample_extra_kwargs["max_attempts"] = 60

            # Bounded resample budget (X3 + Iter-3 internal-branch anti-starvation).
            max_retries = (
                8
                if (
                    not st.edge.is_terminal
                    and float(geo_b.effective_phon_length_ky) >= 0.45
                    and len(st.exec_rules) == 0
                )
                else 4
            )
            chosen_rules: list[ExecutableSoundRule] = []
            for retry_idx in range(max_retries):
                subkey_sc = (
                    f"rule_step_{st.rule_counter}"
                    if retry_idx == 0
                    else f"rule_step_{st.rule_counter}_retry_{retry_idx}"
                )
                rng_sc = seeds.branch_generator("sound_change", bid, subkey=subkey_sc)
                sampled_rules = sample_next_sound_rule(
                    st.inventory,
                    core_forms_sample,
                    st.branch_propensities,
                    branch_cfg,
                    priors,
                    rng_sc,
                    prev_rule_family=st.prev_rule_family,
                    rule_index=st.rule_counter,
                    branch_id=safe_bid,
                    grammar=st.grammar,
                    donor_envelope=donor_envelope,
                    executed_rules=tuple(st.exec_rules),
                    **sample_extra_kwargs,
                )
                cand_slice = list(sampled_rules[:remaining_slots])
                if not cand_slice:
                    continue
                valid_batch: list[ExecutableSoundRule] = []
                if len(cand_slice) >= 2 and _is_detached_escape_subrule(cand_slice[0]):
                    ok_esc, _ = _validate_candidate_rule_on_branch(
                        st,
                        cand_slice[0],
                        t_ev,
                        active_tone_map=st.inventory.copy_tone_map(),
                        strict_tail=True,
                    )
                    if ok_esc:
                        # Defer trigger-rule validation to post-escape state (r_idx_sub > 0).
                        valid_batch = list(cand_slice)
                    else:
                        for cand_r in cand_slice[1:]:
                            ok_g, _ = _validate_candidate_rule_on_branch(
                                st,
                                cand_r,
                                t_ev,
                                active_tone_map=st.inventory.copy_tone_map(),
                            )
                            if ok_g:
                                valid_batch.append(cand_r)
                else:
                    for cand_r in cand_slice:
                        ok_g, _ = _validate_candidate_rule_on_branch(
                            st,
                            cand_r,
                            t_ev,
                            active_tone_map=st.inventory.copy_tone_map(),
                        )
                        if ok_g:
                            valid_batch.append(cand_r)
                if valid_batch:
                    chosen_rules = valid_batch
                    break

            to_run = chosen_rules
            is_single_rule = len(to_run) == 1
            for r_idx_sub, rule in enumerate(to_run):
                t_sub = min(st.edge.t_end_ky - 1e-8, t_ev + r_idx_sub * 1e-6)
                # Re-validate 2nd rule of a push-chain pair against post-escape state (X4).
                if r_idx_sub > 0:
                    ok_sub, _ = _validate_candidate_rule_on_branch(
                        st,
                        rule,
                        t_sub,
                        active_tone_map=st.inventory.copy_tone_map(),
                    )
                    if not ok_sub:
                        continue
                # Tonal onset-devoicing -> registrogenesis coupling: upgrade onset obstruent
                # devoicing rules BEFORE execution so voiced onsets trigger a tone register split.
                if (
                    st.inventory.is_tonal
                    and st.inventory.tone_regime is not ToneRegime.ATONAL
                    and len(st.inventory.tone_categories) <= 4
                    and _is_onset_obstruent_devoicing_rule(rule)
                    and _lexicon_has_voiced_obstruent_onset(st.core_lexicon, st.grammar)
                ):
                    rng_reg = seeds.branch_generator(
                        "prosody", bid, subkey=f"devoicing_registrogenesis_{st.rule_counter}"
                    )
                    p_reg = 0.65 if config.preset is PresetName.TONAL_SINOSPHERE else 0.35
                    if float(rng_reg.random()) < p_reg:
                        asp_flag = rule.feature_delta.get("spread_glottis") == "+" or any(
                            _fast_fv(dst)["spread_glottis"] == "+"
                            for dst in rule.explicit_mapping.values()
                        )
                        if not asp_flag:
                            asp_flag = bool(rng_reg.random() < 0.30)
                        plan = apply_onset_registrogenesis(
                            (),
                            st.inventory,
                            st.prosody_cfg,
                            priors=priors,
                            rng=rng_reg,
                            grammar=st.grammar,
                            aspirate_devoiced=asp_flag,
                            target_regime=ToneRegime.COMPLEX,
                            branch_id=bid,
                        )
                        if len(plan.inventory.tone_categories) > len(st.inventory.tone_categories):
                            reg_exp_map = _call_build_registrogenesis_mapping(
                                sorted(_collect_live_active_segments(st.core_lexicon, st.inventory)),
                                asp_flag,
                            )
                            reg_rule = ExecutableSoundRule(
                                rule_id=f"R_{safe_bid}_{st.rule_counter:04d}_reg",
                                rule_family=RuleFamily.PROSODY_TONOGENESIS,
                                operation=RuleOperation.REGISTROGENESIS_ONSET,
                                target_predicate={
                                    "syllabic": "-",
                                    "sonorant": "-",
                                    "voice": "+",
                                },
                                feature_delta=(
                                    {"voice": "-", "spread_glottis": "+"}
                                    if asp_flag
                                    else {"voice": "-"}
                                ),
                                explicit_mapping=reg_exp_map,
                                syllable_position="onset",
                                aspirate_devoiced=asp_flag,
                                description="Onset-devoicing coupled registrogenesis register split",
                            )
                            _execute_and_record_sound_rule(
                                st,
                                reg_rule,
                                t_sub,
                                dict(plan.inventory.tone_realization_map),
                                post_tone_inv=plan.inventory,
                                extra_event_details={
                                    "stage": "devoicing_coupled_registrogenesis",
                                    "triggered_by_rule_id": rule.rule_id,
                                    "aspirate_devoiced": asp_flag,
                                },
                                allow_linkage_spread=False,
                                record_for_areal=False,
                            )
                            continue
                _execute_and_record_sound_rule(
                    st,
                    rule,
                    t_sub,
                    st.inventory.copy_tone_map(),
                    allow_linkage_spread=is_single_rule,
                    record_for_areal=not _is_detached_escape_subrule(rule),
                )

        elif ev_type == "prosody_shift":
            # Iter-5 RCD.3: Enforce minimum >= 0.5 ky cooldown between standalone prosody_shift
            # events on the same branch (prevents 0.099 ky stress bounces like FAM_02 Med #5).
            if (
                st.last_standalone_prosody_shift_ky is not None
                and (t_ev - st.last_standalone_prosody_shift_ky) < 0.5
            ):
                return
            idx_ps = int(payload["idx"])
            rng_ps = seeds.branch_generator("prosody_shift", bid, subkey=f"shift_{idx_ps}")
            old_s = st.prosody_cfg.stress_system
            new_s = sample_standalone_stress_shift(old_s, st.inventory, rng_ps)
            # Avoid immediate A -> B -> A stress bounce on the same branch when alternatives exist.
            if new_s is not None and new_s == st.last_standalone_prev_stress:
                for _ in range(4):
                    alt_b = sample_standalone_stress_shift(old_s, st.inventory, rng_ps)
                    if (
                        alt_b is not None
                        and alt_b != old_s
                        and alt_b != st.last_standalone_prev_stress
                    ):
                        new_s = alt_b
                        break
                else:
                    new_s = None
            # Iter-3 RC4: guard weight_sensitive stress shift on >= 5% heavy syllables
            # across core_lexicon U live paradigm cells (fixes FAM_03 H4!).
            if new_s == "weight_sensitive" and _compute_heavy_syllable_fraction(
                st.core_lexicon, st.grammar
            ) < 0.05:
                new_s = None
                for _ in range(4):
                    alt_s = sample_standalone_stress_shift(old_s, st.inventory, rng_ps)
                    if (
                        alt_s is not None
                        and alt_s != old_s
                        and alt_s != "weight_sensitive"
                        and alt_s != st.last_standalone_prev_stress
                    ):
                        new_s = alt_s
                        break
            if new_s is not None and new_s != old_s:
                t_ev = _next_monotonic_time(st, t_ev)
                st.prosody_cfg = st.prosody_cfg.model_copy(update={"stress_system": new_s})
                st.had_prosody_shift_since_lengthening = True
                st.last_standalone_prosody_shift_ky = t_ev
                st.last_standalone_prev_stress = old_s
                st.core_lexicon, ps_aff_cids, ps_aff_fids = _resyllabify_lexicon(
                    st.core_lexicon, st.grammar, new_s
                )
                st.latent_pool, _, _ = _resyllabify_lexicon(st.latent_pool, st.grammar, new_s)
                ev_id = f"EVT_PROSODY_{safe_bid}_{st.step_order:04d}"
                ps_details: dict[str, str | int | float | bool | None] = {
                    "reason": "standalone_stress_shift",
                    "previous_stress_system": old_s,
                    "reanalyzed_stress_system": new_s,
                    "previous_max_onset": st.grammar.max_onset,
                    "max_onset": st.grammar.max_onset,
                    "previous_max_coda": st.grammar.max_coda,
                    "max_coda": st.grammar.max_coda,
                    "tone_constraint_config_json": json.dumps(
                        build_tone_constraint_config(st.inventory, st.prosody_cfg),
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                }
                st.all_events.append(
                    SimulationEventTruth(
                        event_id=ev_id,
                        branch_id=bid,
                        step_order=st.step_order,
                        time_from_root_ky=t_ev,
                        event_kind="prosody_shift",
                        affected_concept_ids=tuple(ps_aff_cids),
                        affected_form_ids=tuple(ps_aff_fids),
                        details=ps_details,
                    )
                )
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="prosody_shift",
                        post_inventory=st.inventory,
                        active_stress_system=new_s,
                        prosody_shift_details=ps_details,
                    )
                )
                st.step_order += 1

        elif ev_type == "clade_affixation":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
            morph_mean_len = _mean_lexicon_segment_length(st.core_lexicon)
            t_targets = _build_tone_targets_map(
                st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
            )
            donor_lexemes = {
                **{k: v for k, v in st.core_lexicon.items() if v.pos is PartOfSpeech.FUNCTION},
                **st.latent_pool,
            }
            t_m_ev = max(st.last_event_time_ky, t_ev)
            is_iso_affix = (
                config.morphology.profile is MorphologyProfile.ISOLATING
                or config.preset is PresetName.TONAL_SINOSPHERE
            )
            res = apply_clade_affixation(
                st.core_lexicon,
                concept_profiles,
                st.inventory.consonants,
                st.inventory.vowels,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                rng=rng_m,
                priors=priors,
                tone_realization_map=st.inventory.tone_realization_map or None,
                tone_targets_map=t_targets,
                affix_tone_policy=st.inventory.affix_tone_policy,
                inventory=st.inventory,
                target_word_length_segments=float(config.phonology.target_word_length_segments),
                mean_length_override=morph_mean_len,
                syllabify_fn=syllabify_fn,
                grammaticalization_probability=float(
                    config.morphology.grammaticalization_probability
                ),
                donor_lexemes=donor_lexemes or None,
                grammar=st.grammar,
                is_isolating=is_iso_affix,
                allowed_codas=(
                    tuple(sorted(SINOSPHERE_ALLOWED_CODAS))
                    if config.preset is PresetName.TONAL_SINOSPHERE
                    else None
                ),
            )
            if res.affected_concept_ids:
                t_ev = _next_monotonic_time(st, t_m_ev)
                morph_tc_edges: list[DerivationEdge] = []
                st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                    dict(res.lexemes),
                    res.affected_concept_ids,
                    st.inventory,
                    st.prosody_cfg,
                    st.grammar,
                    emit_edges=True,
                    branch_id=bid,
                    events=res.events,
                    edges_out=morph_tc_edges,
                )
                st.all_edges.extend(res.edges)
                st.all_edges.extend(morph_tc_edges)
                st.all_events.extend(res.events)
                aff_ev_details = dict(res.events[0].details) if res.events else {}
                raw_role = aff_ev_details.get("role")
                chosen_aff_role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX] = (
                    MorphRole.PREFIX if raw_role == MorphRole.PREFIX.value else MorphRole.SUFFIX
                )
                raw_segs = aff_ev_details.get("affix_segments")
                chosen_aff_segs = (
                    tuple(str(raw_segs).split())
                    if isinstance(raw_segs, str) and raw_segs.strip()
                    else None
                )
                raw_aff_tcat = aff_ev_details.get("affix_tone_category")
                chosen_aff_tcat = (
                    str(raw_aff_tcat)
                    if isinstance(raw_aff_tcat, str) and raw_aff_tcat
                    else None
                )
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="clade_affixation",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        morph_mean_length=morph_mean_len,
                        affix_role=chosen_aff_role,
                        affix_segments=chosen_aff_segs,
                        affix_target_concept_ids=tuple(res.affected_concept_ids),
                        affix_tone_category=chosen_aff_tcat,
                        affix_event_details=aff_ev_details,
                    )
                )
                st.morph_event_count += len(res.events)
                st.step_order += 1

        elif ev_type == "reduplication":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
            morph_mean_len = _mean_lexicon_segment_length(st.core_lexicon)
            t_m_ev = max(st.last_event_time_ky, t_ev)
            is_iso_redup = (
                config.morphology.profile is MorphologyProfile.ISOLATING
                or config.preset is PresetName.TONAL_SINOSPHERE
            )
            res = apply_reduplication(
                st.core_lexicon,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                rng=rng_m,
                target_word_length_segments=float(config.phonology.target_word_length_segments),
                mean_length_override=morph_mean_len,
                grammar=st.grammar,
                syllabify_fn=syllabify_fn,
                is_isolating=is_iso_redup,
                allowed_codas=(
                    tuple(sorted(SINOSPHERE_ALLOWED_CODAS))
                    if config.preset is PresetName.TONAL_SINOSPHERE
                    else None
                ),
                tone_domain=st.inventory.tone_domain,
            )
            if res.affected_concept_ids:
                t_ev = _next_monotonic_time(st, t_m_ev)
                morph_tc_edges: list[DerivationEdge] = []
                st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                    dict(res.lexemes),
                    res.affected_concept_ids,
                    st.inventory,
                    st.prosody_cfg,
                    st.grammar,
                    emit_edges=True,
                    branch_id=bid,
                    events=res.events,
                    edges_out=morph_tc_edges,
                )
                st.all_edges.extend(res.edges)
                st.all_edges.extend(morph_tc_edges)
                st.all_events.extend(res.events)
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="reduplication",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        morph_mean_length=morph_mean_len,
                    )
                )
                st.morph_event_count += len(res.events)
                st.step_order += 1

        elif ev_type == "boundary_fusion":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
            morph_mean_len = _mean_lexicon_segment_length(st.core_lexicon)
            t_targets = _build_tone_targets_map(
                st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
            )
            t_m_ev = max(st.last_event_time_ky, t_ev)
            _, att_v_bf = _attested_core_segments_split(st.core_lexicon, st.inventory)
            res = apply_boundary_fusion(
                st.core_lexicon,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                rng=rng_m,
                fusion_probability=0.35,
                target_word_length_segments=float(config.phonology.target_word_length_segments),
                mean_length_override=morph_mean_len,
                available_vowels=att_v_bf,
                grammar=st.grammar,
                tone_realization_map=st.inventory.tone_realization_map or None,
                tone_targets_map=t_targets,
                tone_domain=st.inventory.tone_domain,
                checked_tone_categories=st.inventory.checked_tone_categories,
                inventory=st.inventory,
                syllabify_fn=syllabify_fn,
            )
            if res.affected_concept_ids:
                t_ev = _next_monotonic_time(st, t_m_ev)
                morph_tc_edges: list[DerivationEdge] = []
                st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                    dict(res.lexemes),
                    res.affected_concept_ids,
                    st.inventory,
                    st.prosody_cfg,
                    st.grammar,
                    emit_edges=True,
                    branch_id=bid,
                    events=res.events,
                    edges_out=morph_tc_edges,
                )
                st.all_edges.extend(res.edges)
                st.all_edges.extend(morph_tc_edges)
                st.all_events.extend(res.events)
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="boundary_fusion",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        morph_mean_length=morph_mean_len,
                    )
                )
                st.morph_event_count += len(res.events)
                st.step_order += 1

        elif ev_type == "analogical_leveling":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            dt_eff = max(0.25, dt_phon)
            t_targets = _build_tone_targets_map(
                st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
            )
            t_m_ev = max(st.last_event_time_ky, t_ev)
            _, att_v_lvl = _attested_core_segments_split(st.core_lexicon, st.inventory)
            new_core, lvl_edges, lvl_events, lvl_cids, lvl_leveled, lvl_migrated = _apply_analogical_leveling_isolated(
                st.core_lexicon,
                concept_profiles,
                seeds=seeds,
                branch_id=bid,
                morph_subkey=subkey,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                leveling_rate_per_ky=float(config.morphology.analogical_leveling_rate_per_ky),
                dt_effective_ky=dt_eff,
                syllabify_fn=syllabify_fn,
                templates=st.templates,
                class_migration_rate_per_ky=float(config.morphology.class_migration_rate_per_ky),
                class_contagion_strength=float(config.morphology.class_contagion_strength),
                available_vowels=att_v_lvl,
                tone_realization_map=st.inventory.tone_realization_map or None,
                tone_targets_map=t_targets,
                checked_tone_categories=st.inventory.checked_tone_categories,
                tone_domain=st.inventory.tone_domain,
                grammar=st.grammar,
                cell_count_analogy_exponent=float(config.morphology.cell_count_analogy_exponent),
                e_i_coupling_strength=float(config.morphology.e_i_coupling_strength),
                record_truth=True,
            )
            if lvl_cids:
                t_ev = _next_monotonic_time(st, t_m_ev)
                lvl_tc_edges: list[DerivationEdge] = []
                st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                    new_core,
                    lvl_cids,
                    st.inventory,
                    st.prosody_cfg,
                    st.grammar,
                    emit_edges=True,
                    branch_id=bid,
                    events=lvl_events,
                    edges_out=lvl_tc_edges,
                )
                st.all_edges.extend(lvl_edges)
                st.all_edges.extend(lvl_tc_edges)
                st.all_events.extend(lvl_events)
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="analogical_leveling",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        morph_dt_eff=dt_eff,
                        analogical_contagion_leveled_cids=lvl_leveled,
                        analogical_contagion_migrated_cids=lvl_migrated,
                    )
                )
                st.morph_event_count += len(lvl_events)
                st.step_order += 1

        elif ev_type == "citation_shift":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
            t_m_ev = max(st.last_event_time_ky, t_ev)
            res = apply_citation_cell_shift(
                st.core_lexicon,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                rng=rng_m,
                subset_fraction=0.45,
                syllabify_fn=syllabify_fn,
            )
            if res.affected_concept_ids:
                t_ev = _next_monotonic_time(st, t_m_ev)
                morph_tc_edges: list[DerivationEdge] = []
                st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                    dict(res.lexemes),
                    res.affected_concept_ids,
                    st.inventory,
                    st.prosody_cfg,
                    st.grammar,
                    emit_edges=True,
                    branch_id=bid,
                    events=res.events,
                    edges_out=morph_tc_edges,
                )
                st.all_edges.extend(res.edges)
                st.all_edges.extend(morph_tc_edges)
                st.all_events.extend(res.events)
                cs_ev_details = res.events[0].details if res.events else {}
                cs_pos_raw = cs_ev_details.get("pos")
                cs_cell_raw = cs_ev_details.get("to_cell_id")
                cs_pos_val = PartOfSpeech(cs_pos_raw) if isinstance(cs_pos_raw, str) else None
                cs_cell_val = (
                    str(cs_cell_raw) if isinstance(cs_cell_raw, str) and cs_cell_raw else None
                )
                if cs_pos_val is not None and cs_cell_val is not None:
                    st.active_citation_cell_by_pos[cs_pos_val] = cs_cell_val
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="citation_shift",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        citation_shift_pos=cs_pos_val,
                        citation_shift_cell_id=cs_cell_val,
                        citation_shift_concept_ids=tuple(res.affected_concept_ids),
                    )
                )
                st.morph_event_count += len(res.events)
                st.step_order += 1

        elif ev_type == "paradigm_feature_shift":
            if st.morph_event_count >= _MAX_MORPH_EVENTS_PER_BRANCH:
                return
            subkey = str(payload["subkey"])
            dt_feat = float(payload["dt_feat"])
            rng_pf = seeds.branch_generator("morphology", bid, subkey=subkey)
            t_targets = _build_tone_targets_map(
                st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
            )
            donor_lexemes = {**st.core_lexicon, **st.latent_pool}
            t_m_ev = max(st.last_event_time_ky, t_ev)
            att_c_pf, att_v_pf = _attested_core_segments_split(st.core_lexicon, st.inventory)
            res = apply_paradigm_feature_evolution(
                st.core_lexicon,
                st.templates,
                att_c_pf,
                att_v_pf,
                branch_id=bid,
                step_order=st.step_order,
                time_from_root_ky=t_m_ev,
                dt_effective_ky=dt_feat,
                morphology_config=config.morphology,
                rng=rng_pf,
                priors=priors,
                donor_lexemes=donor_lexemes,
                concept_profiles=concept_profiles,
                tone_realization_map=st.inventory.tone_realization_map or None,
                tone_targets_map=t_targets,
                checked_tone_categories=st.inventory.checked_tone_categories,
                tone_domain=st.inventory.tone_domain,
                inventory=st.inventory,
                grammar=st.grammar,
                syllabify_fn=syllabify_fn,
                active_citation_cell_by_pos=st.active_citation_cell_by_pos or None,
            )
            if res.templates != st.templates or res.events:
                if (
                    res.events
                    and st.morph_event_count + len(res.events) > _MAX_MORPH_EVENTS_PER_BRANCH
                ):
                    return
                t_ev = _next_monotonic_time(st, t_m_ev)
                st.templates = res.templates
                if any(e.paradigm is not None for e in st.latent_pool.values()):
                    st.latent_pool = synchronize_lexicon_paradigms_to_templates(
                        st.latent_pool,
                        st.templates,
                        available_vowels=att_v_pf,
                        tone_realization_map=st.inventory.tone_realization_map or None,
                        tone_targets_map=t_targets,
                        checked_tone_categories=st.inventory.checked_tone_categories,
                        inventory=st.inventory,
                        grammar=st.grammar,
                        syllabify_fn=syllabify_fn,
                    )
                if res.affected_concept_ids:
                    pfe_tc_edges: list[DerivationEdge] = []
                    st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                        dict(res.lexemes),
                        res.affected_concept_ids,
                        st.inventory,
                        st.prosody_cfg,
                        st.grammar,
                        emit_edges=True,
                        branch_id=bid,
                        events=res.events,
                        edges_out=pfe_tc_edges,
                    )
                else:
                    pfe_tc_edges = []
                    st.core_lexicon = dict(res.lexemes)
                st.all_edges.extend(res.edges)
                st.all_edges.extend(pfe_tc_edges)
                st.all_events.extend(res.events)
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=t_ev,
                        step_order=st.step_order,
                        kind="paradigm_feature_shift",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        morph_subkey=subkey,
                        morph_dt_eff=dt_feat,
                        paradigm_post_templates=st.templates,
                        paradigm_shift_events=res.events,
                    )
                )
                st.morph_event_count += max(1, len(res.events))
                st.step_order += 1

            # E-I coupled high-cell regularization pressure: large paradigms (>= 6 cells)
            # experience continuous stem-leveling & class-collapse pressure at each checkpoint.
            if (
                st.morph_event_count < _MAX_MORPH_EVENTS_PER_BRANCH
                and float(config.morphology.e_i_coupling_strength) > 0.0
                and float(config.morphology.cell_count_analogy_exponent) > 0.0
                and (
                    float(config.morphology.analogical_leveling_rate_per_ky) > 0.0
                    or float(config.morphology.class_migration_rate_per_ky) > 0.0
                )
            ):
                large_par_sub = {
                    cid_l: ent_l
                    for cid_l, ent_l in st.core_lexicon.items()
                    if ent_l.paradigm is not None and len(ent_l.paradigm.cells) >= 6
                }
                if large_par_sub:
                    ei_subkey = f"{subkey}_eireg"
                    t_ei_ev = max(st.last_event_time_ky, t_ev)
                    _, att_v_ei = _attested_core_segments_split(st.core_lexicon, st.inventory)
                    new_sub, ei_edges, ei_events, ei_cids, ei_leveled, ei_migrated = _apply_analogical_leveling_isolated(
                        large_par_sub,
                        concept_profiles,
                        seeds=seeds,
                        branch_id=bid,
                        morph_subkey=ei_subkey,
                        step_order=st.step_order,
                        time_from_root_ky=t_ei_ev,
                        leveling_rate_per_ky=float(config.morphology.analogical_leveling_rate_per_ky),
                        dt_effective_ky=dt_feat,
                        syllabify_fn=syllabify_fn,
                        templates=st.templates,
                        class_migration_rate_per_ky=float(
                            config.morphology.class_migration_rate_per_ky
                        ),
                        class_contagion_strength=float(
                            config.morphology.class_contagion_strength
                        ),
                        available_vowels=att_v_ei,
                        tone_realization_map=st.inventory.tone_realization_map or None,
                        tone_targets_map=t_targets,
                        checked_tone_categories=st.inventory.checked_tone_categories,
                        tone_domain=st.inventory.tone_domain,
                        grammar=st.grammar,
                        cell_count_analogy_exponent=float(
                            config.morphology.cell_count_analogy_exponent
                        ),
                        e_i_coupling_strength=float(config.morphology.e_i_coupling_strength),
                        include_compound_leveling=False,
                        record_truth=True,
                    )
                    if ei_cids:
                        t_ei_ev = _next_monotonic_time(st, t_ei_ev)
                        merged_core = dict(st.core_lexicon)
                        for cid_e in ei_cids:
                            merged_core[cid_e] = new_sub[cid_e]
                        ei_tc_edges: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            merged_core,
                            ei_cids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=True,
                            branch_id=bid,
                            events=ei_events,
                            edges_out=ei_tc_edges,
                        )
                        st.all_edges.extend(ei_edges)
                        st.all_edges.extend(ei_tc_edges)
                        st.all_events.extend(ei_events)
                        st.actions.append(
                            _RecordedVerticalAction(
                                time_ky=t_ei_ev,
                                step_order=st.step_order,
                                kind="analogical_leveling",
                                post_inventory=st.inventory,
                                active_stress_system=eff_stress,
                                morph_subkey=ei_subkey,
                                morph_dt_eff=dt_feat,
                                morph_min_cells=6,
                                analogical_contagion_leveled_cids=ei_leveled,
                                analogical_contagion_migrated_cids=ei_migrated,
                            )
                        )
                        st.morph_event_count += len(ei_events)
                        st.step_order += 1

        elif ev_type == "lexical_replacement":
            sub_idx = int(payload["sub_idx"])
            dt_sub = float(payload["dt_sub"])
            t0_sub = float(payload.get("t0", t_ev - 0.5 * dt_sub))
            t1_sub = float(payload.get("t1", t_ev + 0.5 * dt_sub))
            prev_act_t = max(
                st.last_event_time_ky,
                st.actions[-1].time_ky if st.actions else st.edge.t_start_ky,
            )
            next_sched_t = (
                st.scheduled[st.sched_cursor][0]
                if st.sched_cursor < len(st.scheduled)
                else st.edge.t_end_ky
            )
            lo_lr = max(t0_sub + 1e-4, st.edge.t_start_ky + 1e-4, prev_act_t + 1e-5)
            hi_lr = min(t1_sub - 1e-4, st.edge.t_end_ky - 1e-4, next_sched_t - 1e-5)
            if lo_lr >= hi_lr:
                t_fallback = max(st.last_event_time_ky, t_ev)
                lo_lr, hi_lr = t_fallback, t_fallback
            rng_lr = seeds.branch_generator("lexical_replacement", bid, subkey=f"slice_{sub_idx}")
            t_targets = _build_tone_targets_map(
                st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
            )
            loan_offset: dict[str, float] | None = None
            coupling = 0.0
            if config.borrowing.enabled and float(config.borrowing.shared_turnover_coupling) > 0.0:
                loan_offset = compute_expected_borrowing_rates_per_ky(
                    concept_ids=sorted(st.core_lexicon),
                    concept_profiles=concept_profiles,
                    geography=geography,
                    borrowing_config=config.borrowing,
                    branch_id=bid,
                    branch_baseline_b100=eff_branch_b100.get(bid, 0.0),
                    t_ky=t_ev,
                )
                coupling = float(config.borrowing.shared_turnover_coupling)
            pre_etymon_map = {
                cid_k: ent_k.citation_forms[0].etymon_id
                for cid_k, ent_k in st.core_lexicon.items()
            }
            lr_res = trigger_lexical_replacement(
                st.core_lexicon,
                st.latent_pool,
                concept_profiles,
                st.inventory.consonants,
                st.inventory.vowels,
                variety_id=st.edge.child_id,
                branch_id=bid,
                step_order_start=st.step_order,
                time_from_root_ky=max(st.last_event_time_ky, t_ev),
                dt_ky=dt_sub,
                r_lex_branch=float(geo_b.r_lex),
                lexicon_config=config.lexicon,
                rng=rng_lr,
                priors=priors,
                paradigm_templates=st.templates,
                tone_realization_map=st.inventory.tone_realization_map or None,
                tone_targets_map=t_targets,
                tone_domain=st.inventory.tone_domain,
                affix_tone_policy=st.inventory.affix_tone_policy,
                checked_tone_categories=st.inventory.checked_tone_categories,
                inventory=st.inventory,
                erosion_compounding_threshold_segments=float(
                    config.phonology.erosion_compounding_threshold_segments
                ),
                target_word_length_segments=float(config.phonology.target_word_length_segments),
                contact_borrowing_hazard_offset=loan_offset,
                shared_turnover_coupling=coupling,
                grammar=st.grammar,
                donor_envelope=donor_envelope,
                stress_system=eff_stress,
                syllabify_fn=syllabify_fn,
                t_lo_ky=lo_lr,
                t_hi_ky=hi_lr,
                jitter_seed=config.seed,
                active_citation_cell_by_pos=st.active_citation_cell_by_pos or None,
                used_compound_pairs=st.used_compound_pairs,
                preset=config.preset,
                is_isolating=(config.morphology.profile is MorphologyProfile.ISOLATING),
            )
            lr_tc_edges: list[DerivationEdge] = []
            st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                dict(lr_res.core_lexicon),
                lr_res.replaced_concept_ids,
                st.inventory,
                st.prosody_cfg,
                st.grammar,
                emit_edges=True,
                branch_id=bid,
                events=lr_res.events,
                edges_out=lr_tc_edges,
            )
            st.latent_pool = dict(lr_res.latent_pool)
            if lr_res.replaced_concept_ids:
                for ev_c in lr_res.events:
                    if ev_c.details.get("mechanism") == "compound":
                        l_src = ev_c.details.get("left_source_concept_id")
                        r_src = ev_c.details.get("right_source_concept_id")
                        if isinstance(l_src, str) and isinstance(r_src, str):
                            st.used_compound_pairs.add((min(l_src, r_src), max(l_src, r_src)))
                # Account for any surviving phoneme brought back into core_lexicon via pool_shift.
                st.inventory = _refresh_inventory_from_lexicon(
                    st.inventory,
                    st.core_lexicon,
                    st.latent_pool,
                    preserve_prev_segments=True,
                )
                replaced_map = {cid: st.core_lexicon[cid] for cid in lr_res.replaced_concept_ids}
                pre_ety_replaced = {
                    cid: pre_etymon_map[cid]
                    for cid in lr_res.replaced_concept_ids
                    if cid in pre_etymon_map
                }
                mono_lr_events: list[SimulationEventTruth] = []
                for ev_l in lr_res.events:
                    t_mono = _next_monotonic_time(st, ev_l.time_from_root_ky)
                    mono_lr_events.append(
                        ev_l
                        if abs(t_mono - ev_l.time_from_root_ky) <= 1e-12
                        else ev_l.model_copy(update={"time_from_root_ky": t_mono})
                    )
                lr_act_t = max(
                    (ev_l.time_from_root_ky for ev_l in mono_lr_events),
                    default=st.last_event_time_ky,
                )
                st.all_edges.extend(lr_res.edges)
                st.all_edges.extend(lr_tc_edges)
                st.all_events.extend(mono_lr_events)
                st.actions.append(
                    _RecordedVerticalAction(
                        time_ky=lr_act_t,
                        step_order=st.step_order,
                        kind="lexical_replacement",
                        post_inventory=st.inventory,
                        active_stress_system=eff_stress,
                        replaced_entries=replaced_map,
                        replacement_pre_etymon_ids=pre_ety_replaced,
                        replacement_edges=lr_res.edges,
                        replacement_events=tuple(mono_lr_events),
                    )
                )
                st.step_order += len(lr_res.replaced_concept_ids)

    def _execute_prosody_ctmc_channel(
        st: _TrackABranchState,
        channel: str,
        t_ev: float,
        preconditions: Any,
        rng_pros: np.random.Generator,
    ) -> None:
        bid = st.edge.branch_id
        safe_bid = _cldf_frag(bid)
        if channel == "coda_tonogenesis":
            target_reg = select_coda_tonogenesis_target_regime(preconditions, st.prosody_cfg)
            if target_reg is ToneRegime.SIMPLE:
                # Iter-18 SP-18.4: Privative ToneRegime.SIMPLE (H-only) coda tonogenesis triggers
                # strictly on live coda glottal stop `-ʔ`; skip if only `-h/-ɦ` codas exist.
                has_live_coda_glottal = False
                for wf_gl in _collect_all_live_forms(st.core_lexicon):
                    syl_wf = syllabify_word(
                        wf_gl,
                        grammar=st.grammar,
                        stress_system=st.prosody_cfg.stress_system,
                    )
                    s_by_id = {sl.slot_id: sl for sl in syl_wf.slots}
                    if any(
                        canonicalize_bipa_token(s_by_id[cid].symbol) == "ʔ"
                        for syl in syl_wf.syllables
                        for cid in syl.coda_slot_ids
                        if cid in s_by_id
                    ):
                        has_live_coda_glottal = True
                        break
                if not has_live_coda_glottal:
                    return
            plan = apply_coda_tonogenesis(
                (),
                st.inventory,
                st.prosody_cfg,
                priors=priors,
                rng=rng_pros,
                grammar=st.grammar,
                target_regime=target_reg,
                branch_id=bid,
            )
            rule = ExecutableSoundRule(
                rule_id=f"R_{safe_bid}_{st.rule_counter:04d}_tono",
                rule_family=RuleFamily.PROSODY_TONOGENESIS,
                operation=RuleOperation.TONOGENESIS_CODA,
                target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
                target_symbols=(("ʔ",) if target_reg is ToneRegime.SIMPLE else ()),
                syllable_position="coda",
                description=(
                    "Haudricourt coda glottal-stop tonogenesis (simple privative H)"
                    if target_reg is ToneRegime.SIMPLE
                    else "Haudricourt coda laryngeal tonogenesis"
                ),
            )
            _execute_and_record_sound_rule(
                st,
                rule,
                t_ev,
                dict(plan.inventory.tone_realization_map),
                post_tone_inv=plan.inventory,
                extra_event_details={"stage": "coda_tonogenesis"},
                allow_linkage_spread=False,
                record_for_areal=False,
            )
        elif channel in ("denovo_registrogenesis", "secondary_split"):
            asp = bool(rng_pros.random() < 0.35)
            target_reg = (
                ToneRegime.SIMPLE if channel == "denovo_registrogenesis" else ToneRegime.COMPLEX
            )
            plan = apply_onset_registrogenesis(
                (),
                st.inventory,
                st.prosody_cfg,
                priors=priors,
                rng=rng_pros,
                grammar=st.grammar,
                aspirate_devoiced=asp,
                target_regime=target_reg,
                branch_id=bid,
            )
            reg_exp_map2 = _call_build_registrogenesis_mapping(
                sorted(_collect_live_active_segments(st.core_lexicon, st.inventory)),
                asp,
            )
            rule = ExecutableSoundRule(
                rule_id=f"R_{safe_bid}_{st.rule_counter:04d}_reg",
                rule_family=RuleFamily.PROSODY_TONOGENESIS,
                operation=RuleOperation.REGISTROGENESIS_ONSET,
                target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
                feature_delta={"voice": "-", "spread_glottis": "+"} if asp else {"voice": "-"},
                explicit_mapping=reg_exp_map2,
                syllable_position="onset",
                aspirate_devoiced=asp,
                description=(
                    "De novo onset voicing registrogenesis"
                    if channel == "denovo_registrogenesis"
                    else "Gedney onset voicing register split"
                ),
            )
            _execute_and_record_sound_rule(
                st,
                rule,
                t_ev,
                dict(plan.inventory.tone_realization_map),
                post_tone_inv=plan.inventory,
                extra_event_details={"stage": channel, "aspirate_devoiced": asp},
                allow_linkage_spread=False,
                record_for_areal=False,
            )
        elif channel == "tone_drift":
            # Iter-5 RCD.3 + Iter-10: Prevent back-to-back EVT_TDRIFT reversals (e.g. H1: ⁵³ > ¹¹ > ⁵³)
            # and restrict contour drift strictly to tone categories attested (count >= 1) in st.core_lexicon.
            live_tone_cats = _collect_attested_tone_categories(st.core_lexicon)
            if live_tone_cats:
                chosen_td: Any | None = None
                for _td_try in range(6):
                    cand_td = apply_tone_contour_drift(
                        (),
                        st.inventory,
                        st.prosody_cfg,
                        priors=priors,
                        rng=rng_pros,
                        grammar=st.grammar,
                        merge_probability=0.0,
                        branch_id=bid,
                        attested_categories=live_tone_cats,
                    )
                    if cand_td.details.get("skipped"):
                        break
                    if not _is_tone_drift_reversal(st, cand_td):
                        chosen_td = cand_td
                        break
                if chosen_td is not None:
                    _execute_tone_drift_or_merger(st, t_ev, chosen_td)
        elif channel == "tone_merger":
            live_tone_cats_tm = _collect_attested_tone_categories(st.core_lexicon)
            tm_res = apply_tone_merger(
                (),
                st.inventory,
                st.prosody_cfg,
                rng=rng_pros,
                grammar=st.grammar,
                branch_id=bid,
                attested_categories=live_tone_cats_tm,
            )
            _execute_tone_drift_or_merger(st, t_ev, tm_res)
        elif channel in ("tonoexodus", "direct_tone_collapse"):
            tx_res = apply_tonoexodus(
                (),
                st.inventory,
                st.prosody_cfg,
                rng=rng_pros,
                grammar=st.grammar,
                assign_stress_if_none=True,
                branch_id=bid,
                reason=channel,
            )
            _execute_tone_loss(st, t_ev, tx_res)

    _spawn_children(phylogeny.root_id)

    for slice_idx in range(len(time_grid) - 1):
        t_start = float(time_grid[slice_idx])
        t_end = float(time_grid[slice_idx + 1])
        t_mid = 0.5 * (t_start + t_end)
        tonal_snapshot = {bid: st.inventory.is_tonal for bid, st in active.items()}

        # Per-branch CTMC state for global chronological advancement across all active branches.
        active_bids = sorted(active)
        ctmc_rngs: dict[str, np.random.Generator] = {}
        ctmc_rho: dict[str, tuple[float, bool]] = {}
        ctmc_t_cur: dict[str, float] = {}
        ctmc_slice_hi: dict[str, float] = {}
        ctmc_is_final: dict[str, bool] = {}
        ctmc_count: dict[str, int] = {}
        next_ctmc: dict[str, tuple[float, float] | None] = {}

        def _get_branch_precond(st_b: _TrackABranchState) -> Any:
            p_key = (
                st_b.step_order,
                st_b.grammar.max_onset,
                st_b.grammar.max_coda,
                st_b.prosody_cfg.stress_system,
            )
            if st_b.cached_precond_key == p_key and st_b.cached_precond is not None:
                return st_b.cached_precond
            lex_forms = [entry.citation_forms[0] for entry in st_b.core_lexicon.values()] + [
                entry.citation_forms[0] for entry in st_b.latent_pool.values()
            ]
            precond_val = compute_lexical_tone_preconditions(
                lex_forms, grammar=st_b.grammar, prosody_cfg=st_b.prosody_cfg
            )
            st_b.cached_precond_key = p_key
            st_b.cached_precond = precond_val
            return precond_val

        def _propose_next_ctmc(b_id: str) -> tuple[float, float] | None:
            if ctmc_count[b_id] >= 2 or ctmc_t_cur[b_id] >= ctmc_slice_hi[b_id] - _TIME_EPS:
                return None
            st_b = active[b_id]
            geo_b = geography.branch(b_id)
            rho_t, has_nb = ctmc_rho[b_id]
            precond = _get_branch_precond(st_b)
            hazards = compute_prosody_ctmc_hazards(
                st_b.inventory,
                precond,
                st_b.prosody_cfg,
                r_phon=float(geo_b.r_phon),
                tonal_neighbor_fraction=rho_t,
                has_neighbors=has_nb,
            )
            total_h = sum(hazards.values())
            if total_h <= 1e-12:
                return None
            dt_wait = float(ctmc_rngs[b_id].exponential(1.0 / total_h))
            t_cand = ctmc_t_cur[b_id] + dt_wait
            if t_cand >= ctmc_slice_hi[b_id] - _TIME_EPS:
                return None
            return (t_cand, total_h)

        for bid in active_bids:
            st = active[bid]
            ctmc_is_final[bid] = st.edge.t_end_ky <= t_end + _TIME_EPS
            ctmc_t_cur[bid] = max(t_start, float(st.edge.t_start_ky))
            ctmc_slice_hi[bid] = min(t_end, float(st.edge.t_end_ky))
            ctmc_rho[bid] = _compute_areal_tonal_neighbor_fraction(
                branch_id=bid,
                t_ky=t_mid,
                tonal_snapshot=tonal_snapshot,
                geography=geography,
                config=config,
            )
            ctmc_rngs[bid] = seeds.derive("prosody", bid, f"ctmc_slice_{slice_idx}")
            ctmc_count[bid] = 0
            next_ctmc[bid] = _propose_next_ctmc(bid)

        # Advance all active branches in strict global chronological timestamp order.
        while True:
            best_key: tuple[float, int, str, int] | None = None
            best_kind = ""
            best_bid = ""
            for bid in active_bids:
                st = active[bid]
                if st.sched_cursor < len(st.scheduled):
                    ev_t, seq_tie, _, _ = st.scheduled[st.sched_cursor]
                    if ctmc_is_final[bid] or ev_t < t_end - _TIME_EPS:
                        cand_key = (ev_t, 0, bid, seq_tie)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_kind = "sched"
                            best_bid = bid
                c_prop = next_ctmc[bid]
                if c_prop is not None:
                    t_cand = c_prop[0]
                    cand_key = (t_cand, 1, bid, 0)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_kind = "ctmc"
                        best_bid = bid

            if best_key is None:
                break

            st = active[best_bid]
            if best_kind == "sched":
                ev_t, _, ev_type, payload = st.scheduled[st.sched_cursor]
                st.sched_cursor += 1
                _execute_scheduled_item(st, ev_t, ev_type, payload)
            else:
                c_prop = next_ctmc[best_bid]
                assert c_prop is not None
                t_cand, prop_total_h = c_prop
                geo_b = geography.branch(best_bid)
                rho_t, has_nb = ctmc_rho[best_bid]
                rng_ctmc = ctmc_rngs[best_bid]
                precond_now = _get_branch_precond(st)
                hazards_now = compute_prosody_ctmc_hazards(
                    st.inventory,
                    precond_now,
                    st.prosody_cfg,
                    r_phon=float(geo_b.r_phon),
                    tonal_neighbor_fraction=rho_t,
                    has_neighbors=has_nb,
                )
                total_h_now = sum(hazards_now.values())
                if total_h_now > 1e-12 and float(rng_ctmc.random()) < min(
                    1.0, total_h_now / prop_total_h
                ):
                    channels = [ch for ch, h in hazards_now.items() if h > 0.0]
                    probs = np.array(
                        [hazards_now[ch] / total_h_now for ch in channels], dtype=float
                    )
                    chosen_ch = channels[int(rng_ctmc.choice(len(channels), p=probs))]
                    _execute_prosody_ctmc_channel(st, chosen_ch, t_cand, precond_now, rng_ctmc)
                    ctmc_count[best_bid] += 1
                ctmc_t_cur[best_bid] = t_cand
                next_ctmc[best_bid] = _propose_next_ctmc(best_bid)

        # Prune stale Sprachbund history beyond the 0.60 ky diffusion horizon.
        if recent_branch_rules:
            recent_branch_rules[:] = [
                rec for rec in recent_branch_rules if (t_end - rec[0]) <= 0.65
            ]

        # Finalize branches ending at t_end and spawn children.
        ending_bids = [
            bid for bid in sorted(active) if active[bid].edge.t_end_ky <= t_end + _TIME_EPS
        ]
        for bid in ending_bids:
            st = active.pop(bid)
            child_id = st.edge.child_id
            st.core_lexicon = _ensure_unique_form_ids_for_variety(
                st.core_lexicon, variety_id=child_id
            )
            pre_end_segs = st.inventory.segment_set
            # Rebuild working st.inventory from core_lexicon U live paradigm cells U latent_pool
            # without silently corrupting st.latent_pool via _nativize_lexicon_oov_segments!
            st.inventory = _refresh_inventory_from_lexicon(
                st.inventory,
                st.core_lexicon,
                st.latent_pool,
                preserve_prev_segments=not st.had_phonological_mutation,
            )
            if _templates_have_oov_segments(st.templates, st.inventory.segment_set):
                _sync_branch_templates(st)
            node_core[child_id] = st.core_lexicon
            node_pool[child_id] = st.latent_pool
            node_inv[child_id] = st.inventory
            node_templates[child_id] = st.templates
            node_prosody_cfg[child_id] = st.prosody_cfg
            node_grammar[child_id] = st.grammar
            node_stress[child_id] = st.prosody_cfg.stress_system
            node_slot_history[child_id] = {
                sid: list(hist) for sid, hist in st.slot_recent_history.items()
            }
            node_active_citation_cell[child_id] = dict(st.active_citation_cell_by_pos)
            node_used_compound_pairs[child_id] = set(st.used_compound_pairs)
            branch_records[bid] = _TrackABranchRecord(
                edge=st.edge,
                actions=tuple(st.actions),
                executable_rules=tuple(st.exec_rules),
                rule_truths=tuple(st.rule_truths),
                end_inventory=st.inventory,
                end_core_lexicon=st.core_lexicon,
                end_latent_pool=st.latent_pool,
                edges=tuple(st.all_edges),
                events=tuple(st.all_events),
                end_stress_system=st.prosody_cfg.stress_system,
                end_grammar=st.grammar,
                rule_extensions=tuple(st.rule_extensions),
                tail_events=tuple(st.tail_events),
                rejection_reasons=dict(st.rejection_reasons),
            )
            if not st.edge.is_terminal:
                _spawn_children(child_id)

    return branch_records, node_core, node_inv


# ---------------------------------------------------------------------------
# Chronological Global Time-Sliced Replay (Track B Borrowing & Track C Noise)
# ---------------------------------------------------------------------------


def _replay_chronological(
    *,
    config: SimulationConfig,
    priors: BundledPriors,
    phylogeny: SimulatedPhylogeny,
    geography: SimulatedGeography,
    seeds: SeedHierarchy,
    grammar: SyllabificationGrammar,
    root_inventory: PhonemeInventory,
    root_core: dict[str, LexemeEntry],
    root_templates: ParadigmTemplateSet,
    concept_profiles: Mapping[str, ConceptProfile],
    branch_records: Mapping[str, _TrackABranchRecord],
    time_grid: Sequence[float],
    enable_borrowing: bool,
    enable_noise: bool,
    root_pool: Mapping[str, LexemeEntry] | None = None,
    node_pool_out: dict[str, dict[str, LexemeEntry]] | None = None,
    family_rule_rate_per_ky: float | None = None,
    branch_b100: Mapping[str, float] | None = None,
    clean_node_inv: Mapping[str, PhonemeInventory] | None = None,
    clean_node_promoted_core: Mapping[str, set[str]] | None = None,
    slice_clean_inventories: Mapping[tuple[int, str], PhonemeInventory] | None = None,
    slice_clean_inventories_out: dict[tuple[int, str], PhonemeInventory] | None = None,
    record_truth: bool = True,
    rule_extensions_out: list[RuleExtensionRecord] | None = None,
    pre_fieldwork_node_core_out: dict[str, dict[str, LexemeEntry]] | None = None,
    realized_node_grammar_out: dict[str, SyllabificationGrammar] | None = None,
    node_promoted_core_out: dict[str, set[str]] | None = None,
    dropped_zero_hit_rules_out: dict[str, list[str]] | None = None,
    recompiled_rule_truths_out: dict[tuple[str, str], ChronologicalRuleTruth] | None = None,
) -> tuple[
    dict[str, dict[str, LexemeEntry]],
    dict[str, PhonemeInventory],
    list[DerivationEdge],
    list[SimulationEventTruth],
    dict[tuple[str, str], tuple[str, bool]],
]:
    """Advance active lineages chronologically across ``time_grid`` with optional borrowing/noise."""
    eff_family_rule_rate = (
        float(family_rule_rate_per_ky)
        if family_rule_rate_per_ky is not None
        else float(config.phonology.rule_rate_per_ky)
    )
    if branch_b100 is not None:
        eff_branch_b100: dict[str, float] = dict(branch_b100)
    elif enable_borrowing and config.borrowing.enabled:
        eff_branch_b100 = {
            edge.branch_id: sample_branch_borrowing_baseline(
                config.borrowing, seeds, branch_id=edge.branch_id
            )
            for edge in phylogeny.preorder_edges()
        }
    else:
        eff_branch_b100 = {}
    expected_rules_per_path = max(
        1.0, eff_family_rule_rate * float(config.tree.root_depth_ky) * 0.25
    )
    diffusion_rate_scale = min(1.0, 1.0 / expected_rules_per_path)

    node_core: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_core}
    node_pool_tc: dict[str, dict[str, LexemeEntry]] = {
        phylogeny.root_id: dict(root_pool) if root_pool is not None else {}
    }
    if node_pool_out is not None:
        node_pool_out[phylogeny.root_id] = node_pool_tc[phylogeny.root_id]
    if pre_fieldwork_node_core_out is not None:
        pre_fieldwork_node_core_out[phylogeny.root_id] = root_core
    if realized_node_grammar_out is not None:
        realized_node_grammar_out[phylogeny.root_id] = grammar
    node_inv: dict[str, PhonemeInventory] = {phylogeny.root_id: root_inventory}
    branch_last_event_time: dict[str, float] = {}
    node_templates: dict[str, ParadigmTemplateSet] = {phylogeny.root_id: root_templates}
    node_prosody_cfg: dict[str, ProsodyToneConfig] = {phylogeny.root_id: config.prosody_tone}
    node_grammar: dict[str, SyllabificationGrammar] = {phylogeny.root_id: grammar}
    node_promoted_core: dict[str, set[str]] = {phylogeny.root_id: set()}
    node_borrowed_concepts: dict[str, set[str]] = {phylogeny.root_id: set()}
    node_loan_history: dict[str, dict[str, set[str]]] = {phylogeny.root_id: {}}
    node_loan_counts: dict[str, dict[str, int]] = {phylogeny.root_id: {}}
    node_active_cit_by_pos: dict[str, dict[PartOfSpeech, str]] = {phylogeny.root_id: {}}
    all_edges: list[DerivationEdge] = []
    all_events: list[SimulationEventTruth] = []
    all_rule_extensions: list[RuleExtensionRecord] = []
    family_same_etymon_loan_counter: list[int] = [0]

    active: dict[str, _ActiveBranchState] = {}

    def _spawn_children(parent_id: str) -> None:
        parent_borrowed = node_borrowed_concepts.get(parent_id, set())
        parent_hist = node_loan_history.get(parent_id, {})
        parent_counts = node_loan_counts.get(parent_id, {})
        parent_cit_pos = node_active_cit_by_pos.get(parent_id, {})
        for child_edge in phylogeny.outgoing_edges(parent_id):
            bid = child_edge.branch_id
            active[bid] = _ActiveBranchState(
                edge=child_edge,
                core_lexicon=_clone_lexicon_for_variety(
                    node_core[parent_id], variety_id=child_edge.child_id
                ),
                latent_pool=_clone_lexicon_for_variety(
                    node_pool_tc[parent_id], variety_id=child_edge.child_id
                ),
                inventory=node_inv[parent_id],
                templates=node_templates[parent_id],
                prosody_cfg=node_prosody_cfg[parent_id],
                grammar=node_grammar[parent_id],
                action_cursor=0,
                step_cursor=1000,
                borrowed_concepts=set(parent_borrowed),
                same_branch_borrowed_concepts=set(),
                lineage_loan_history={c: set(etys) for c, etys in parent_hist.items()},
                concept_loan_counts=dict(parent_counts),
                promoted_core_segments=set(node_promoted_core.get(parent_id, set())),
                active_citation_cell_by_pos=dict(parent_cit_pos),
            )

    def _sync_replay_templates(st: _ActiveBranchState) -> None:
        t_targets = _build_tone_targets_map(
            st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
        )
        st.templates = adapt_paradigm_templates_to_inventory(
            st.templates,
            st.inventory,
            tone_targets_map=t_targets,
        )

    def _with_tonal_metadata_from(
        base_inv: PhonemeInventory,
        tone_src: PhonemeInventory | None,
        *,
        tone_map_override: Mapping[str, str] | None = None,
    ) -> PhonemeInventory:
        if tone_src is None:
            return base_inv
        return base_inv.with_tonal_state(
            is_tonal=tone_src.is_tonal,
            tone_categories=tone_src.tone_categories,
            tone_realization_map=(
                dict(tone_map_override)
                if tone_map_override is not None
                else dict(tone_src.tone_realization_map)
            ),
            tone_regime=tone_src.tone_regime,
            tone_domain=tone_src.tone_domain,
            affix_tone_policy=tone_src.affix_tone_policy,
            sandhi_regime=tone_src.sandhi_regime,
            checked_tone_categories=tone_src.checked_tone_categories,
            checked_opening_map=dict(tone_src.checked_opening_map),
        )

    def _recompute_replay_inventory(
        st: _ActiveBranchState,
        *,
        tone_source_inv: PhonemeInventory | None = None,
        c_trans: Collection[tuple[str, str]] = (),
        preserve_prev_segments: bool = False,
        exclude_fieldwork: bool = True,
        precomputed_live_syms: set[str] | None = None,
    ) -> PhonemeInventory:
        """Strictly derived Track-B/C inventory over live ``core_lexicon ∪ live paradigm cells``.

        Iter-8 SP-Bug2+5: Never copies Track-A ``act.post_inventory`` or ``rec.end_inventory``
        consonants/vowels, preventing dropped 0-hit Track-A rules from leaking ghost phonemes
        into Track C. Preserves live marginal / promoted-core partitions and copies ONLY tonal
        metadata from ``tone_source_inv`` when provided.
        """
        live_syms = (
            precomputed_live_syms
            if precomputed_live_syms is not None
            else _collect_core_and_cell_segments(
                st.core_lexicon, exclude_fieldwork=exclude_fieldwork
            )
        )
        if st.promoted_core_segments:
            st.promoted_core_segments = (st.promoted_core_segments & live_syms) | {
                dst
                for src, dst in c_trans
                if src in st.promoted_core_segments and dst in live_syms
            }
        prev_m_set = st.inventory.marginal_segment_set
        prev_core = set(st.inventory.consonants) | set(st.inventory.vowels)
        kept_marginal = _compute_kept_marginal_segments(
            prev_core=prev_core,
            prev_marginal=prev_m_set,
            live_syms=live_syms,
            c_trans=c_trans,
            promoted_core=st.promoted_core_segments,
        )

        cons: set[str] = set(st.inventory.consonants) if preserve_prev_segments else set()
        vows: set[str] = set(st.inventory.vowels) if preserve_prev_segments else set()
        for sym in live_syms:
            if sym in kept_marginal:
                continue
            if _fast_fv(sym)["syllabic"] == "+":
                vows.add(sym)
            else:
                cons.add(sym)
        for sym in st.promoted_core_segments & live_syms:
            if _fast_fv(sym)["syllabic"] == "+":
                vows.add(sym)
            else:
                cons.add(sym)

        core_all = cons | vows
        final_marginal = kept_marginal - core_all
        marg_cons = tuple(sorted(s for s in final_marginal if _fast_fv(s)["syllabic"] != "+"))
        marg_vows = tuple(sorted(s for s in final_marginal if _fast_fv(s)["syllabic"] == "+"))

        if not cons:
            cons = set(st.inventory.consonants)
        if not vows:
            vows = set(st.inventory.vowels)

        tone_meta = tone_source_inv if tone_source_inv is not None else st.inventory
        if not tone_meta.is_tonal:
            return PhonemeInventory(
                consonants=tuple(sorted(cons)),
                vowels=tuple(sorted(vows)),
                is_tonal=False,
                tone_categories=(),
                tone_realization_map={},
                tone_regime=ToneRegime.ATONAL,
                tone_domain=ToneDomain.NONE,
                affix_tone_policy=tone_meta.affix_tone_policy,
                sandhi_regime=SandhiRegime.NONE,
                checked_tone_categories=(),
                checked_opening_map={},
                marginal_consonants=marg_cons,
                marginal_vowels=marg_vows,
            )
        return PhonemeInventory(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=True,
            tone_categories=tone_meta.tone_categories,
            tone_realization_map=dict(tone_meta.tone_realization_map),
            tone_regime=tone_meta.tone_regime,
            tone_domain=tone_meta.tone_domain,
            affix_tone_policy=tone_meta.affix_tone_policy,
            sandhi_regime=tone_meta.sandhi_regime,
            checked_tone_categories=tone_meta.checked_tone_categories,
            checked_opening_map=dict(tone_meta.checked_opening_map),
            marginal_consonants=marg_cons,
            marginal_vowels=marg_vows,
        )

    _spawn_children(phylogeny.root_id)

    for slice_idx in range(len(time_grid) - 1):
        t_start = float(time_grid[slice_idx])
        t_end = float(time_grid[slice_idx + 1])

        # 1. Advance each active branch through Track-A vertical actions in [t_start, t_end].
        for bid in sorted(active):
            st = active[bid]
            rec = branch_records[bid]
            is_final_slice = st.edge.t_end_ky <= t_end + _TIME_EPS
            safe_bid = _cldf_frag(bid)
            if bid not in branch_last_event_time:
                branch_last_event_time[bid] = float(st.edge.t_start_ky)

            def _branch_syllabify(form: WordForm, _st: _ActiveBranchState = st) -> WordForm:
                return syllabify_word(
                    form, grammar=_st.grammar, stress_system=_st.prosody_cfg.stress_system
                )

            while st.action_cursor < len(rec.actions):
                act = rec.actions[st.action_cursor]
                if (not is_final_slice) and act.time_ky >= t_end - _TIME_EPS:
                    break
                st.action_cursor += 1
                prev_mt = branch_last_event_time.get(bid, float(st.edge.t_start_ky))
                if act.time_ky > prev_mt:
                    branch_last_event_time[bid] = float(act.time_ky)

                if (
                    act.kind != "prosody_shift"
                    and act.active_stress_system is not None
                    and act.active_stress_system != st.prosody_cfg.stress_system
                ):
                    st.prosody_cfg = st.prosody_cfg.model_copy(
                        update={"stress_system": act.active_stress_system}
                    )

                if act.kind == "sound_rule":
                    assert act.rule is not None
                    ev_id = f"EVT_SC_{safe_bid}_{act.step_order:04d}"
                    tmap = dict(act.tone_map_snapshot or st.inventory.tone_realization_map)
                    is_tono = act.rule.operation in (
                        RuleOperation.TONOGENESIS_CODA,
                        RuleOperation.REGISTROGENESIS_ONSET,
                    )
                    diff_seed = (
                        config.seed
                        if (enable_noise and config.noise.level is not NoiseLevel.STERILE)
                        else None
                    )
                    ext_triples_rep: list[tuple[str, str, str]] | None = [] if record_truth else None
                    ext_cids_rep: list[str] | None = [] if record_truth else None
                    cit_ext_triples_rep: list[tuple[str, str, str]] | None = (
                        [] if record_truth else None
                    )
                    cit_ext_cids_rep: list[str] | None = [] if record_truth else None
                    pre_rule_inv_tc = st.inventory
                    # Iter-8 SP-Bug4: Capture complete live pre-rule attested segment union
                    # (core U marginal U core_lexicon U live paradigm cells) BEFORE applying rule
                    # (only needed when record_truth=True for DSL recompilation).
                    pre_rule_live_segs = (
                        _collect_live_active_segments(st.core_lexicon, st.inventory)
                        if record_truth
                        else set()
                    )
                    pre_rule_pool_segs = (
                        _collect_core_and_cell_segments(st.latent_pool, exclude_fieldwork=True)
                        if (
                            record_truth
                            and st.latent_pool
                            and act.rule.explicit_mapping
                            and act.rule.operation is not RuleOperation.REGISTROGENESIS_ONSET
                        )
                        else set()
                    )
                    post_tone_only_inv = (
                        _with_tonal_metadata_from(st.inventory, act.post_inventory)
                        if (is_tono and act.post_inventory is not None)
                        else None
                    )
                    new_core, c_edges, n_edges, aff_cids, aff_fids, skip_cids, c_trans = (
                        _apply_rule_to_lexicon(
                            st.core_lexicon,
                            act.rule,
                            config=config,
                            grammar=st.grammar,
                            tone_map=tmap,
                            branch_id=bid,
                            event_id=ev_id,
                            active_inventory=st.inventory,
                            post_tone_inventory=post_tone_only_inv,
                            prosody_cfg_override=st.prosody_cfg,
                            concept_profiles=concept_profiles,
                            diffusion_master_seed=diff_seed,
                            diffusion_rate_scale=diffusion_rate_scale,
                            evolve_paradigms=True,
                            record_edges=record_truth,
                            extension_triples_out=ext_triples_rep,
                            extension_cids_out=ext_cids_rep,
                            citation_extension_triples_out=cit_ext_triples_rep,
                            citation_extension_cids_out=cit_ext_cids_rep,
                        )
                    )
                    # Iter-7 SP2: Drop vacuous 0-hit sound rules on Track-C replay so exported
                    # branch_rules.json / events.json / rule_extensions.json contain zero 0-hit rules.
                    if not is_tono and not aff_fids:
                        _logger.info(
                            "SP2: Dropped 0-hit sound rule %s on branch %s during Track-C replay",
                            act.rule.rule_id,
                            bid,
                        )
                        if dropped_zero_hit_rules_out is not None:
                            dropped_zero_hit_rules_out.setdefault(bid, []).append(act.rule.rule_id)
                        continue
                    # Iter-17 SP-17.2a: Evolve Track C's live latent_pool strictly AFTER the 0-hit
                    # drop gate using Track A's exact deterministic zero-RNG call (no diffusion seed,
                    # evolve_paradigms=False, record_edges=False).
                    if st.latent_pool:
                        st.latent_pool, _, _, _, _, _, _ = _apply_rule_to_lexicon(
                            st.latent_pool,
                            act.rule,
                            config=config,
                            grammar=st.grammar,
                            tone_map=tmap,
                            branch_id=bid,
                            event_id=f"{ev_id}_pool",
                            active_inventory=st.inventory,
                            post_tone_inventory=post_tone_only_inv,
                            prosody_cfg_override=st.prosody_cfg,
                            evolve_paradigms=False,
                            record_edges=False,
                        )
                    if (
                        record_truth
                        and ext_triples_rep is not None
                        and ext_cids_rep is not None
                        and cit_ext_triples_rep is not None
                        and cit_ext_cids_rep is not None
                    ):
                        all_rule_extensions.append(
                            RuleExtensionRecord(
                                branch_id=bid,
                                rule_id=act.rule.rule_id,
                                step_order=act.step_order,
                                operation=act.rule.operation.value,
                                affected_concept_ids=tuple(dict.fromkeys(ext_cids_rep)),
                                extension_triples=tuple(ext_triples_rep),
                                citation_affected_concept_ids=tuple(sorted(set(cit_ext_cids_rep))),
                                citation_extension_triples=tuple(cit_ext_triples_rep),
                            )
                        )
                    st.core_lexicon = new_core
                    rule_mutated = bool(aff_fids)
                    if rule_mutated:
                        st.had_phonological_mutation = True
                    post_live_syms = _collect_core_and_cell_segments(
                        st.core_lexicon, exclude_fieldwork=True
                    )
                    # Iter-8 SP-Bug2: Strictly derived Track-C inventory (zero Track-A post_inventory overwrites!).
                    st.inventory = _recompute_replay_inventory(
                        st,
                        tone_source_inv=(act.post_inventory if is_tono else None),
                        c_trans=c_trans,
                        preserve_prev_segments=not rule_mutated,
                        precomputed_live_syms=post_live_syms,
                    )
                    st.templates = evolve_paradigm_templates_by_rule(
                        st.templates,
                        act.rule,
                        inventory=st.inventory,
                        grammar=st.grammar,
                        prosody_cfg=st.prosody_cfg,
                        tone_map=st.inventory.tone_realization_map or None,
                        stress_system=st.prosody_cfg.stress_system,
                        live_lexemes=st.core_lexicon,
                    )
                    if is_tono or _templates_have_oov_segments(
                        st.templates, st.inventory.segment_set
                    ):
                        _sync_replay_templates(st)
                    if record_truth:
                        # Iter-8 SP-Bug1+3+4 + Iter-11 CR-B4: Recompile dsl_projection (including
                        # AFFIX_TONE:=toneless & TONE_SPLIT_H/L) against Track C's live state!
                        rule_dsl_segs = (
                            pre_rule_live_segs
                            | post_live_syms
                            | set(st.inventory.active_segment_set)
                        )
                        eff_rule_for_dsl = act.rule
                        eff_explicit_map: dict[str, str] | None = None
                        if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
                            reg_exp_tc = dict(act.rule.explicit_mapping)
                            for k_rg, v_rg in _call_build_registrogenesis_mapping(
                                sorted(rule_dsl_segs), bool(act.rule.aspirate_devoiced)
                            ).items():
                                reg_exp_tc.setdefault(k_rg, v_rg)
                            if reg_exp_tc != act.rule.explicit_mapping:
                                eff_explicit_map = reg_exp_tc
                                eff_rule_for_dsl = replace(act.rule, explicit_mapping=reg_exp_tc)
                        elif act.rule.explicit_mapping:
                            # Iter-17 SP-17.2c: Prune phantom explicit_mapping arms (e.g. tʲ > tʰʲ
                            # from an earlier rule dropped on Track C) against Track C's live
                            # core/paradigm segments U pre-rule latent_pool segments, splitting
                            # multi-segment COALESCE keys ("t+j" / "t j") across every token.
                            valid_lhs_segs = {
                                canonicalize_bipa_token(s)
                                for s in (rule_dsl_segs | pre_rule_pool_segs)
                            }

                            def _lhs_key_attested(raw_key: str) -> bool:
                                if "+" in raw_key:
                                    parts = [p.strip() for p in raw_key.split("+") if p.strip()]
                                elif " " in raw_key:
                                    parts = [p.strip() for p in raw_key.split() if p.strip()]
                                else:
                                    parts = [raw_key.strip()] if raw_key.strip() else []
                                return bool(parts) and all(
                                    canonicalize_bipa_token(p) in valid_lhs_segs for p in parts
                                )

                            filtered_map = {
                                k: v
                                for k, v in act.rule.explicit_mapping.items()
                                if _lhs_key_attested(k)
                            }
                            if 0 < len(filtered_map) < len(act.rule.explicit_mapping):
                                eff_explicit_map = filtered_map
                                new_target_syms = (
                                    tuple(
                                        s
                                        for s in act.rule.target_symbols
                                        if canonicalize_bipa_token(s) in valid_lhs_segs
                                    )
                                    if act.rule.target_symbols
                                    else act.rule.target_symbols
                                )
                                if act.rule.target_symbols and not new_target_syms:
                                    new_target_syms = act.rule.target_symbols
                                eff_rule_for_dsl = replace(
                                    act.rule,
                                    explicit_mapping=filtered_map,
                                    target_symbols=new_target_syms,
                                )
                        recomp_dsl, recomp_refs = compile_rule_dsl_projection(
                            eff_rule_for_dsl,
                            inventory_segments=rule_dsl_segs,
                            syllable_grammar=st.grammar,
                            tone_map=(tmap if is_tono else None),
                            affix_tone_policy=(st.inventory.affix_tone_policy if is_tono else None),
                            pre_tone_map=(
                                dict(pre_rule_inv_tc.tone_realization_map)
                                if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                else None
                            ),
                            pre_checked_tone_categories=(
                                pre_rule_inv_tc.checked_tone_categories
                                if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                else None
                            ),
                            pre_tone_regime=(
                                pre_rule_inv_tc.tone_regime
                                if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                else None
                            ),
                            post_tone_regime=(
                                st.inventory.tone_regime
                                if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                else None
                            ),
                            post_tone_domain=(
                                st.inventory.tone_domain
                                if act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                else None
                            ),
                            max_targets_per_tbu=int(st.prosody_cfg.max_targets_per_tbu),
                        )
                        if recompiled_rule_truths_out is not None and act.rule_truth is not None:
                            rt_upd: dict[str, Any] = {
                                "dsl_projection": recomp_dsl,
                                "referenced_class_ids": recomp_refs,
                                "affected_form_count": len(aff_fids),
                            }
                            if eff_explicit_map is not None:
                                rt_upd["explicit_mapping"] = eff_explicit_map
                                if (
                                    act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                    and not act.rule.target_symbols
                                ):
                                    rt_upd["target_symbols"] = tuple(eff_explicit_map.keys())
                                elif eff_rule_for_dsl.target_symbols != act.rule.target_symbols:
                                    rt_upd["target_symbols"] = eff_rule_for_dsl.target_symbols
                            elif (
                                act.rule.operation is RuleOperation.REGISTROGENESIS_ONSET
                                and not act.rule_truth.target_symbols
                                and eff_rule_for_dsl.explicit_mapping
                            ):
                                rt_upd["target_symbols"] = tuple(
                                    eff_rule_for_dsl.explicit_mapping.keys()
                                )
                            if (
                                act.rule_truth.dsl_projection
                                and act.rule_truth.description
                                and act.rule_truth.dsl_projection in act.rule_truth.description
                                and recomp_dsl != act.rule_truth.dsl_projection
                            ):
                                rt_upd["description"] = act.rule_truth.description.replace(
                                    act.rule_truth.dsl_projection, recomp_dsl
                                )
                            recompiled_rule_truths_out[(bid, act.rule.rule_id)] = (
                                act.rule_truth.model_copy(update=rt_upd)
                            )
                        all_edges.extend(c_edges)
                        ev_details = dict(act.rule_event_details or {})
                        ev_details["dsl_projection"] = recomp_dsl
                        ev_details["affected_form_count"] = len(aff_fids)
                        if is_tono:
                            ev_details.update(
                                _encode_tone_inventory_details(st.inventory, st.prosody_cfg)
                            )
                        all_events.append(
                            SimulationEventTruth(
                                event_id=ev_id,
                                branch_id=bid,
                                step_order=act.step_order,
                                time_from_root_ky=act.time_ky,
                                event_kind="tonogenesis" if is_tono else "sound_change",
                                rule_id=act.rule.rule_id,
                                affected_concept_ids=tuple(aff_cids),
                                affected_form_ids=tuple(aff_fids),
                                details=ev_details,
                            )
                        )
                        if n_edges:
                            all_edges.extend(n_edges)
                            all_events.append(
                                SimulationEventTruth(
                                    event_id=f"EVT_DIFF_{safe_bid}_{_cldf_frag(act.rule.rule_id)}",
                                    branch_id=bid,
                                    step_order=act.step_order,
                                    time_from_root_ky=act.time_ky,
                                    event_kind="noise",
                                    rule_id=act.rule.rule_id,
                                    affected_concept_ids=tuple(skip_cids),
                                    affected_form_ids=tuple(e.target_form_id for e in n_edges),
                                    details={
                                        "noise_channel": "lexical_diffusion_exception",
                                        "skipped_count": len(skip_cids),
                                    },
                                )
                            )

                elif act.kind == "tone_drift":
                    ev_id = f"EVT_TDRIFT_{safe_bid}_{act.step_order:04d}"
                    details = act.tone_drift_details or {}
                    merged_from = details.get("merged_from")
                    merged_into = details.get("merged_into")
                    demoted = bool(details.get("demoted_to_simple", False))
                    new_tmap = dict(act.tone_map_snapshot or {})
                    post_tone_td = (
                        _with_tonal_metadata_from(
                            st.inventory, act.post_inventory, tone_map_override=new_tmap
                        )
                        if act.post_inventory is not None
                        else None
                    )
                    st.core_lexicon, td_edges, aff_cids, aff_fids = _apply_tone_drift_map_to_lexicon(
                        st.core_lexicon,
                        tone_map=new_tmap,
                        merged_from=str(merged_from) if merged_from is not None else None,
                        merged_into=str(merged_into) if merged_into is not None else None,
                        config=config,
                        grammar=st.grammar,
                        branch_id=bid,
                        event_id=ev_id,
                        post_inventory=post_tone_td,
                        prosody_cfg_override=st.prosody_cfg,
                        demoted_to_simple=demoted,
                        record_edges=record_truth,
                    )
                    if st.latent_pool:
                        st.latent_pool, _, _, _ = _apply_tone_drift_map_to_lexicon(
                            st.latent_pool,
                            tone_map=new_tmap,
                            merged_from=str(merged_from) if merged_from is not None else None,
                            merged_into=str(merged_into) if merged_into is not None else None,
                            config=config,
                            grammar=st.grammar,
                            branch_id=bid,
                            event_id=f"{ev_id}_pool",
                            post_inventory=post_tone_td,
                            prosody_cfg_override=st.prosody_cfg,
                            demoted_to_simple=demoted,
                            record_edges=False,
                        )
                    if post_tone_td is not None:
                        st.inventory = post_tone_td
                        _sync_replay_templates(st)
                    is_vacuous_contour_drift = (
                        not aff_fids
                        and details.get("kind") in ("contour_shift", "flip_flop")
                    )
                    if record_truth and not is_vacuous_contour_drift:
                        all_edges.extend(td_edges)
                        td_ev_d = dict(details)
                        td_ev_d.update(_encode_tone_inventory_details(st.inventory, st.prosody_cfg))
                        all_events.append(
                            SimulationEventTruth(
                                event_id=ev_id,
                                branch_id=bid,
                                step_order=act.step_order,
                                time_from_root_ky=act.time_ky,
                                event_kind="tone_drift",
                                affected_concept_ids=tuple(aff_cids),
                                affected_form_ids=tuple(aff_fids),
                                details=td_ev_d,
                            )
                        )

                elif act.kind == "tone_loss":
                    ev_id = f"EVT_TLOSS_{safe_bid}_{act.step_order:04d}"
                    details = act.tone_loss_details or {}
                    st.core_lexicon, tl_edges, aff_cids, aff_fids = _apply_tonoexodus_to_lexicon(
                        st.core_lexicon,
                        stress_system=st.prosody_cfg.stress_system,
                        grammar=st.grammar,
                        branch_id=bid,
                        event_id=ev_id,
                        record_edges=record_truth,
                    )
                    if st.latent_pool:
                        st.latent_pool, _, _, _ = _apply_tonoexodus_to_lexicon(
                            st.latent_pool,
                            stress_system=st.prosody_cfg.stress_system,
                            grammar=st.grammar,
                            branch_id=bid,
                            event_id=f"{ev_id}_pool",
                            record_edges=False,
                        )
                    st.inventory = st.inventory.with_tonal_state(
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
                    _sync_replay_templates(st)
                    if record_truth:
                        all_edges.extend(tl_edges)
                        ev_d = dict(details)
                        ev_d.update(_encode_tone_inventory_details(st.inventory, st.prosody_cfg))
                        ev_d["affected_form_count"] = len(aff_fids)
                        all_events.append(
                            SimulationEventTruth(
                                event_id=ev_id,
                                branch_id=bid,
                                step_order=act.step_order,
                                time_from_root_ky=act.time_ky,
                                event_kind="tone_loss",
                                affected_concept_ids=tuple(aff_cids),
                                affected_form_ids=tuple(aff_fids),
                                details=ev_d,
                            )
                        )

                elif act.kind == "prosody_shift":
                    ev_id = f"EVT_PROSODY_{safe_bid}_{act.step_order:04d}"
                    raw_details = dict(act.prosody_shift_details or {})
                    old_g_rep = st.grammar
                    prev_max_onset = old_g_rep.max_onset
                    prev_max_coda = old_g_rep.max_coda
                    prev_stress = st.prosody_cfg.stress_system

                    new_onset = raw_details.get("max_onset")
                    new_coda = raw_details.get("max_coda")
                    has_int_onset = isinstance(new_onset, int) and not isinstance(new_onset, bool)
                    has_int_coda = isinstance(new_coda, int) and not isinstance(new_coda, bool)
                    # Only apply onset/coda limit updates that Track A actually changed in this event
                    # (never let a standalone_stress_shift piggyback a stale Track-A grammar limit).
                    track_a_changed_onset = has_int_onset and (
                        "previous_max_onset" not in raw_details
                        or new_onset != raw_details.get("previous_max_onset")
                    )
                    track_a_changed_coda = has_int_coda and (
                        "previous_max_coda" not in raw_details
                        or new_coda != raw_details.get("previous_max_coda")
                    )
                    cand_g_rep = old_g_rep
                    if track_a_changed_onset or track_a_changed_coda:
                        cand_g_rep = old_g_rep.with_limits(
                            max_onset=(new_onset if track_a_changed_onset else None),
                            max_coda=(new_coda if track_a_changed_coda else None),
                        )
                    # Iter-3 RC4: on Track-C replay with borrowing, never lower max_coda or
                    # max_onset if an earlier loan/form on this branch violates cand_g_rep.
                    if (
                        cand_g_rep.max_coda < prev_max_coda
                        or cand_g_rep.max_onset < prev_max_onset
                    ) and not _grammar_lowering_is_violation_free(st.core_lexicon, cand_g_rep):
                        cand_g_rep = old_g_rep

                    grammar_changed_rep = (
                        cand_g_rep.max_onset,
                        cand_g_rep.max_coda,
                    ) != (prev_max_onset, prev_max_coda)
                    if grammar_changed_rep:
                        st.grammar = cand_g_rep

                    re_s = raw_details.get("reanalyzed_stress_system")
                    if not (isinstance(re_s, str) and re_s):
                        re_s = act.active_stress_system
                    stress_changed_rep = bool(
                        isinstance(re_s, str) and re_s and re_s != prev_stress
                    )
                    if stress_changed_rep:
                        assert isinstance(re_s, str)
                        st.prosody_cfg = st.prosody_cfg.model_copy(
                            update={"stress_system": re_s}
                        )

                    # Iter-9 Fix 1: Resyllabify and emit EVT_PROSODY iff Track C's live grammar
                    # or stress system actually changed, rebuilding details strictly from Track C's
                    # pre/post state (never exporting Track A's stale values or 0-change phantoms).
                    if grammar_changed_rep or stress_changed_rep:
                        st.core_lexicon, aff_cids, aff_fids = _resyllabify_lexicon(
                            st.core_lexicon, st.grammar, st.prosody_cfg.stress_system
                        )
                        if st.latent_pool:
                            st.latent_pool, _, _ = _resyllabify_lexicon(
                                st.latent_pool, st.grammar, st.prosody_cfg.stress_system
                            )
                        if record_truth:
                            ev_details = dict(raw_details)
                            ev_details["previous_max_onset"] = prev_max_onset
                            ev_details["max_onset"] = st.grammar.max_onset
                            ev_details["previous_max_coda"] = prev_max_coda
                            ev_details["max_coda"] = st.grammar.max_coda
                            ev_details["previous_stress_system"] = prev_stress
                            ev_details["reanalyzed_stress_system"] = st.prosody_cfg.stress_system
                            ev_details["tone_constraint_config_json"] = json.dumps(
                                build_tone_constraint_config(st.inventory, st.prosody_cfg),
                                sort_keys=True,
                                ensure_ascii=False,
                            )
                            all_events.append(
                                SimulationEventTruth(
                                    event_id=ev_id,
                                    branch_id=bid,
                                    step_order=act.step_order,
                                    time_from_root_ky=act.time_ky,
                                    event_kind="prosody_shift",
                                    affected_concept_ids=tuple(aff_cids),
                                    affected_form_ids=tuple(aff_fids),
                                    details=ev_details,
                                )
                            )

                elif act.kind == "clade_affixation":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    aff_inv = st.inventory
                    t_targets = _build_tone_targets_map(
                        aff_inv.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
                    )
                    is_iso_affix_rep = (
                        config.morphology.profile is MorphologyProfile.ISOLATING
                        or config.preset is PresetName.TONAL_SINOSPHERE
                    )
                    aff_segs_rep = (
                        _nativize_segments_to_active_inventory(
                            act.affix_segments,
                            aff_inv,
                            allowed_codas=(
                                SINOSPHERE_ALLOWED_CODAS
                                if config.preset is PresetName.TONAL_SINOSPHERE
                                else None
                            ),
                            grammar=st.grammar,
                        )
                        if act.affix_segments is not None
                        else None
                    )
                    res = apply_clade_affixation(
                        st.core_lexicon,
                        concept_profiles,
                        aff_inv.consonants,
                        aff_inv.vowels,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        priors=priors,
                        role=act.affix_role,
                        affix_segments=aff_segs_rep,
                        target_concept_ids=act.affix_target_concept_ids,
                        tone_realization_map=aff_inv.tone_realization_map or None,
                        tone_targets_map=t_targets,
                        affix_tone_policy=aff_inv.affix_tone_policy,
                        inventory=aff_inv,
                        length_modulation=(act.affix_segments is None),
                        target_word_length_segments=float(
                            config.phonology.target_word_length_segments
                        ),
                        mean_length_override=act.morph_mean_length,
                        syllabify_fn=_branch_syllabify,
                        grammar=st.grammar,
                        is_isolating=is_iso_affix_rep,
                        affix_tone_category=act.affix_tone_category,
                        allowed_codas=(
                            tuple(sorted(SINOSPHERE_ALLOWED_CODAS))
                            if config.preset is PresetName.TONAL_SINOSPHERE
                            else None
                        ),
                    )
                    if res.affected_concept_ids:
                        aff_tc_edges_rep: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            dict(res.lexemes),
                            res.affected_concept_ids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=record_truth,
                            branch_id=bid,
                            events=res.events,
                            edges_out=aff_tc_edges_rep,
                        )
                        if record_truth:
                            saved_det = act.affix_event_details or {}
                            is_gram = bool(saved_det.get("grammaticalized", False))
                            gram_ety = saved_det.get("grammaticalized_from_etymon_id")
                            if is_gram and isinstance(gram_ety, str) and gram_ety:
                                suffix_note = f":gram_from={gram_ety}"
                                all_edges.extend(
                                    e.model_copy(
                                        update={
                                            "note": (
                                                e.note
                                                if (e.note and suffix_note in e.note)
                                                else f"{e.note or ''}{suffix_note}"
                                            )
                                        }
                                    )
                                    for e in res.edges
                                )
                            else:
                                all_edges.extend(res.edges)
                            all_edges.extend(aff_tc_edges_rep)
                            for ev_a in res.events:
                                if saved_det:
                                    merged_d = dict(ev_a.details)
                                    for k_g in (
                                        "scope_kind",
                                        "grammaticalized",
                                        "grammaticalized_from_etymon_id",
                                        "grammaticalized_from_concept_id",
                                        "grammaticalized_source_form",
                                        "boundary_symbol",
                                        "isolating_compound",
                                        "affix_tone_category",
                                    ):
                                        if k_g in saved_det:
                                            merged_d[k_g] = saved_det[k_g]
                                    all_events.append(ev_a.model_copy(update={"details": merged_d}))
                                else:
                                    all_events.append(ev_a)

                elif act.kind == "reduplication":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    is_iso_redup_rep = (
                        config.morphology.profile is MorphologyProfile.ISOLATING
                        or config.preset is PresetName.TONAL_SINOSPHERE
                    )
                    res = apply_reduplication(
                        st.core_lexicon,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        target_word_length_segments=float(
                            config.phonology.target_word_length_segments
                        ),
                        mean_length_override=act.morph_mean_length,
                        grammar=st.grammar,
                        syllabify_fn=_branch_syllabify,
                        is_isolating=is_iso_redup_rep,
                        allowed_codas=(
                            tuple(sorted(SINOSPHERE_ALLOWED_CODAS))
                            if config.preset is PresetName.TONAL_SINOSPHERE
                            else None
                        ),
                        tone_domain=st.inventory.tone_domain,
                    )
                    if res.affected_concept_ids:
                        morph_tc_edges_rep: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            dict(res.lexemes),
                            res.affected_concept_ids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=record_truth,
                            branch_id=bid,
                            events=res.events,
                            edges_out=morph_tc_edges_rep,
                        )
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_edges.extend(morph_tc_edges_rep)
                            all_events.extend(res.events)

                elif act.kind == "boundary_fusion":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    t_targets_bf = _build_tone_targets_map(
                        st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
                    )
                    _, att_v_bf_rep = _attested_core_segments_split(st.core_lexicon, st.inventory)
                    res = apply_boundary_fusion(
                        st.core_lexicon,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        fusion_probability=0.35,
                        target_word_length_segments=float(
                            config.phonology.target_word_length_segments
                        ),
                        mean_length_override=act.morph_mean_length,
                        available_vowels=att_v_bf_rep,
                        grammar=st.grammar,
                        tone_realization_map=st.inventory.tone_realization_map or None,
                        tone_targets_map=t_targets_bf,
                        tone_domain=st.inventory.tone_domain,
                        checked_tone_categories=st.inventory.checked_tone_categories,
                        inventory=st.inventory,
                        syllabify_fn=_branch_syllabify,
                    )
                    if res.affected_concept_ids:
                        morph_tc_edges_rep: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            dict(res.lexemes),
                            res.affected_concept_ids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=record_truth,
                            branch_id=bid,
                            events=res.events,
                            edges_out=morph_tc_edges_rep,
                        )
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_edges.extend(morph_tc_edges_rep)
                            all_events.extend(res.events)

                elif act.kind == "analogical_leveling":
                    assert act.morph_subkey is not None
                    t_targets = _build_tone_targets_map(
                        st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
                    )
                    lvl_input = (
                        {
                            cid_l: ent_l
                            for cid_l, ent_l in st.core_lexicon.items()
                            if ent_l.paradigm is not None
                            and len(ent_l.paradigm.cells) >= act.morph_min_cells
                        }
                        if act.morph_min_cells > 0
                        else st.core_lexicon
                    )
                    _, att_v_lvl_rep = _attested_core_segments_split(st.core_lexicon, st.inventory)
                    new_core, lvl_edges, lvl_events, lvl_cids, _, _ = _apply_analogical_leveling_isolated(
                        lvl_input,
                        concept_profiles,
                        seeds=seeds,
                        branch_id=bid,
                        morph_subkey=act.morph_subkey,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        leveling_rate_per_ky=float(config.morphology.analogical_leveling_rate_per_ky),
                        dt_effective_ky=act.morph_dt_eff,
                        syllabify_fn=_branch_syllabify,
                        templates=st.templates,
                        class_migration_rate_per_ky=float(
                            config.morphology.class_migration_rate_per_ky
                        ),
                        class_contagion_strength=float(
                            config.morphology.class_contagion_strength
                        ),
                        available_vowels=att_v_lvl_rep,
                        tone_realization_map=st.inventory.tone_realization_map or None,
                        tone_targets_map=t_targets,
                        checked_tone_categories=st.inventory.checked_tone_categories,
                        tone_domain=st.inventory.tone_domain,
                        grammar=st.grammar,
                        cell_count_analogy_exponent=float(
                            config.morphology.cell_count_analogy_exponent
                        ),
                        e_i_coupling_strength=float(config.morphology.e_i_coupling_strength),
                        include_compound_leveling=(act.morph_min_cells == 0),
                        contagion_leveled_cids=act.analogical_contagion_leveled_cids,
                        contagion_migrated_cids=act.analogical_contagion_migrated_cids,
                        record_truth=record_truth,
                    )
                    if lvl_cids:
                        if act.morph_min_cells > 0:
                            merged_lvl = dict(st.core_lexicon)
                            for cid_e in lvl_cids:
                                merged_lvl[cid_e] = new_core[cid_e]
                            lvl_target_lex = merged_lvl
                        else:
                            lvl_target_lex = new_core
                        lvl_tc_edges_rep: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            lvl_target_lex,
                            lvl_cids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=record_truth,
                            branch_id=bid,
                            events=lvl_events,
                            edges_out=lvl_tc_edges_rep,
                        )
                        if record_truth:
                            all_edges.extend(lvl_edges)
                            all_edges.extend(lvl_tc_edges_rep)
                            all_events.extend(lvl_events)

                elif act.kind == "citation_shift":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    res = apply_citation_cell_shift(
                        st.core_lexicon,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        target_pos=act.citation_shift_pos,
                        target_cell_id=act.citation_shift_cell_id,
                        target_concept_ids=act.citation_shift_concept_ids,
                        subset_fraction=0.45,
                        syllabify_fn=_branch_syllabify,
                    )
                    if res.affected_concept_ids:
                        if act.citation_shift_pos is not None and act.citation_shift_cell_id is not None:
                            st.active_citation_cell_by_pos[act.citation_shift_pos] = (
                                act.citation_shift_cell_id
                            )
                        cs_tc_edges_rep: list[DerivationEdge] = []
                        st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            dict(res.lexemes),
                            res.affected_concept_ids,
                            st.inventory,
                            st.prosody_cfg,
                            st.grammar,
                            emit_edges=record_truth,
                            branch_id=bid,
                            events=res.events,
                            edges_out=cs_tc_edges_rep,
                        )
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_edges.extend(cs_tc_edges_rep)
                            all_events.extend(res.events)

                elif act.kind == "paradigm_feature_shift":
                    if act.paradigm_post_templates is not None:
                        prev_tmpls = st.templates
                        st.templates = act.paradigm_post_templates
                        if _templates_have_oov_segments(st.templates, st.inventory.segment_set):
                            _sync_replay_templates(st)
                        pf_inv = st.inventory
                        t_targets = _build_tone_targets_map(
                            pf_inv.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
                        )
                        new_core, pfe_edges, pfe_events, pfe_cids = (
                            _replay_paradigm_feature_shift_on_lexicon(
                                st.core_lexicon,
                                prev_templates=prev_tmpls,
                                post_templates=st.templates,
                                recorded_events=act.paradigm_shift_events,
                                branch_id=bid,
                                step_order=act.step_order,
                                inventory=pf_inv,
                                tone_targets_map=t_targets,
                                grammar=st.grammar,
                                syllabify_fn=_branch_syllabify,
                                record_truth=record_truth,
                            )
                        )
                        if pfe_cids:
                            pfe_tc_edges_rep: list[DerivationEdge] = []
                            st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                                new_core,
                                pfe_cids,
                                st.inventory,
                                st.prosody_cfg,
                                st.grammar,
                                emit_edges=record_truth,
                                branch_id=bid,
                                events=pfe_events,
                                edges_out=pfe_tc_edges_rep,
                            )
                        else:
                            pfe_tc_edges_rep = []
                            st.core_lexicon = new_core
                        if record_truth:
                            all_edges.extend(pfe_edges)
                            all_edges.extend(pfe_tc_edges_rep)
                            all_events.extend(pfe_events)

                elif act.kind == "lexical_replacement":
                    if act.replaced_entries:
                        pre_ety_map = act.replacement_pre_etymon_ids or {}
                        edges_by_ev_id: dict[str, list[DerivationEdge]] = defaultdict(list)
                        for edge_r in act.replacement_edges:
                            edges_by_ev_id[edge_r.event_id].append(edge_r)

                        handled_cids: set[str] = set()
                        for ev_r in act.replacement_events:
                            target_cids = [
                                c for c in ev_r.affected_concept_ids if c in act.replaced_entries
                            ]
                            if not target_cids:
                                continue
                            cid_r = target_cids[0]
                            handled_cids.add(cid_r)
                            ta_entry = act.replaced_entries[cid_r]
                            replayed = _replay_live_lexical_replacement_event(
                                cid_r=cid_r,
                                ta_entry=ta_entry,
                                ev_r=ev_r,
                                ev_edges=edges_by_ev_id.get(ev_r.event_id, ()),
                                pre_ety=pre_ety_map.get(cid_r),
                                st=st,
                                bid=bid,
                                config=config,
                                priors=priors,
                                branch_syllabify=_branch_syllabify,
                            )
                            if replayed is None:
                                continue
                            rebuilt_entry, upd_ev, upd_edges = replayed
                            st.core_lexicon[cid_r] = rebuilt_entry
                            if not any(f.is_loan for f in rebuilt_entry.citation_forms):
                                st.borrowed_concepts.discard(cid_r)
                            if record_truth:
                                all_events.append(upd_ev)
                                all_edges.extend(upd_edges)

                        # Fallback for any replaced_entries not matched to an explicit event.
                        fb_tc_counter = 0
                        for cid_r, ta_entry in act.replaced_entries.items():
                            if cid_r in handled_cids or cid_r in st.same_branch_borrowed_concepts:
                                continue
                            fb_tc_edges: list[DerivationEdge] = []
                            st.core_lexicon[cid_r] = (
                                _apply_intraword_constraints_to_entry(
                                    ta_entry,
                                    st.inventory,
                                    st.prosody_cfg,
                                    st.grammar,
                                    emit_edges=record_truth,
                                    branch_id=bid,
                                    event_id=f"EVT_LEXREP_FB_{safe_bid}_{act.step_order:04d}",
                                    edge_counter_start=fb_tc_counter,
                                    edges_out=fb_tc_edges,
                                )
                                if st.inventory.is_tonal
                                else ta_entry
                            )
                            if record_truth and fb_tc_edges:
                                all_edges.extend(fb_tc_edges)
                                fb_tc_counter += len(fb_tc_edges)
                            if not any(f.is_loan for f in st.core_lexicon[cid_r].citation_forms):
                                st.borrowed_concepts.discard(cid_r)
                        st.inventory = _recompute_replay_inventory(
                            st, preserve_prev_segments=True
                        )

        # 2. Contemporaneous horizontal borrowing across active branches in [t_start, t_end].
        if enable_borrowing and config.borrowing.enabled and len(active) >= 2:
            if slice_clean_inventories_out is not None:
                for b, s in active.items():
                    slice_clean_inventories_out[(slice_idx, b)] = s.inventory
            snapshot = {bid: dict(st.core_lexicon) for bid, st in active.items()}
            borrowed_in_slice: dict[str, set[str]] = defaultdict(set)
            slice_min_t_by_bc: dict[tuple[str, str], float] = {}

            def _intersect_borrow_inv(
                live_inv: PhonemeInventory,
                clean_inv: PhonemeInventory | None,
            ) -> PhonemeInventory:
                if clean_inv is None:
                    return live_inv
                cons_i = tuple(c for c in live_inv.consonants if c in clean_inv.consonant_set)
                vows_i = tuple(v for v in live_inv.vowels if v in clean_inv.vowel_set)
                marg_c_i = tuple(
                    c for c in live_inv.marginal_consonants if c in clean_inv.all_active_consonants
                )
                marg_v_i = tuple(
                    v for v in live_inv.marginal_vowels if v in clean_inv.all_active_vowels
                )
                return PhonemeInventory(
                    consonants=cons_i or live_inv.consonants,
                    vowels=vows_i or live_inv.vowels,
                    is_tonal=live_inv.is_tonal,
                    tone_categories=live_inv.tone_categories,
                    tone_realization_map=dict(live_inv.tone_realization_map),
                    tone_regime=live_inv.tone_regime,
                    tone_domain=live_inv.tone_domain,
                    affix_tone_policy=live_inv.affix_tone_policy,
                    sandhi_regime=live_inv.sandhi_regime,
                    checked_tone_categories=live_inv.checked_tone_categories,
                    checked_opening_map=dict(live_inv.checked_opening_map),
                    marginal_consonants=marg_c_i,
                    marginal_vowels=marg_v_i,
                )

            peer_invs = {
                b: _intersect_borrow_inv(
                    s.inventory,
                    slice_clean_inventories.get((slice_idx, b))
                    if slice_clean_inventories is not None
                    else None,
                )
                for b, s in active.items()
            }
            peer_cons = {b: peer_invs[b].consonants for b in active}
            peer_vows = {b: peer_invs[b].vowels for b in active}
            peer_grams = {b: s.grammar for b, s in active.items()}
            peer_tmpls = {b: s.templates for b, s in active.items()}
            peer_syls = {
                b: (
                    lambda form, _g=s.grammar, _ss=s.prosody_cfg.stress_system: syllabify_word(
                        form, grammar=_g, stress_system=_ss
                    )
                )
                for b, s in active.items()
            }
            for bid in sorted(active):
                st = active[bid]
                borrow_inv_b = peer_invs[bid]
                rng_b = seeds.derive("borrowing", bid, f"slice_{slice_idx}")
                t_targets = _build_tone_targets_map(
                    st.inventory.tone_realization_map, st.prosody_cfg.max_targets_per_tbu
                )
                peer_steps = {b: s.step_cursor for b, s in active.items()}
                peer_loan_hist = {b: s.lineage_loan_history for b, s in active.items()}
                peer_loan_cnts = {b: s.concept_loan_counts for b, s in active.items()}

                b_res = simulate_time_slice_borrowing(
                    recipient_branch_id=bid,
                    recipient_variety_id=st.edge.child_id,
                    recipient_lexicon=st.core_lexicon,
                    contemporaneous_lexicons=snapshot,
                    concept_profiles=concept_profiles,
                    geography=geography,
                    borrowing_config=config.borrowing,
                    branch_baseline_b100=eff_branch_b100.get(bid, 0.0),
                    t_start_ky=t_start,
                    t_end_ky=t_end,
                    step_order_start=st.step_cursor,
                    recipient_consonants=borrow_inv_b.consonants,
                    recipient_vowels=borrow_inv_b.vowels,
                    rng=rng_b,
                    priors=priors,
                    recipient_paradigm_templates=st.templates,
                    recipient_tone_realization_map=st.inventory.tone_realization_map or None,
                    recipient_tone_targets_map=t_targets,
                    recipient_tone_domain=st.inventory.tone_domain,
                    recipient_affix_tone_policy=st.inventory.affix_tone_policy,
                    recipient_checked_tone_categories=st.inventory.checked_tone_categories,
                    keep_reduced_presyllables_toneless=bool(
                        st.prosody_cfg.keep_reduced_presyllables_toneless
                    ),
                    recipient_inventory=borrow_inv_b,
                    recipient_grammar=st.grammar,
                    peer_consonants_by_branch=peer_cons,
                    peer_vowels_by_branch=peer_vows,
                    peer_grammars_by_branch=peer_grams,
                    peer_paradigm_templates_by_branch=peer_tmpls,
                    peer_inventories_by_branch=peer_invs,
                    peer_syllabify_fns_by_branch=peer_syls,
                    peer_step_cursors=peer_steps,
                    min_t_by_branch=branch_last_event_time,
                    min_t_by_branch_concept=slice_min_t_by_bc,
                    lineage_loan_history_by_branch=peer_loan_hist,
                    concept_loan_counts_by_branch=peer_loan_cnts,
                    jitter_seed=config.seed,
                    skip_concepts=borrowed_in_slice[bid],
                    borrowed_in_slice_by_branch=borrowed_in_slice,
                    syllabify_fn=peer_syls[bid],
                    same_etymon_loan_counter=family_same_etymon_loan_counter,
                    max_same_etymon_loans_per_family=1,
                    preset=config.preset,
                    allowed_codas=(
                        SINOSPHERE_ALLOWED_CODAS
                        if config.preset is PresetName.TONAL_SINOSPHERE
                        else None
                    ),
                )
                if b_res.loan_records:
                    old_etys_before = {
                        lr.concept_id: st.core_lexicon[lr.concept_id].citation_forms[0].etymon_id
                        for lr in b_res.loan_records
                        if lr.concept_id in st.core_lexicon
                    }
                    loaned_cids = [lr.concept_id for lr in b_res.loan_records]
                    st.borrowed_concepts.update(loaned_cids)
                    st.same_branch_borrowed_concepts.update(loaned_cids)
                    borrowed_in_slice[bid].update(loaned_cids)
                    for lr in b_res.loan_records:
                        lcid = lr.concept_id
                        st.concept_loan_counts[lcid] = st.concept_loan_counts.get(lcid, 0) + 1
                        seen_set = st.lineage_loan_history.setdefault(lcid, set())
                        if lcid in old_etys_before:
                            seen_set.add(old_etys_before[lcid])
                        seen_set.add(lr.true_donor_etymon_id)
                        seen_set.add(lr.exported_cognateset_id)
                        if lcid in b_res.recipient_lexicon:
                            seen_set.add(b_res.recipient_lexicon[lcid].citation_forms[0].etymon_id)
                        if lr.donor_branch_id and lr.donor_branch_id in active:
                            d_seen = active[lr.donor_branch_id].lineage_loan_history.setdefault(
                                lcid, set()
                            )
                            d_seen.add(lr.true_donor_etymon_id)
                            d_seen.add(lr.exported_cognateset_id)
                    loan_tc_edges: list[DerivationEdge] = []
                    st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                        dict(b_res.recipient_lexicon),
                        loaned_cids,
                        st.inventory,
                        st.prosody_cfg,
                        st.grammar,
                        emit_edges=record_truth,
                        branch_id=bid,
                        events=b_res.events,
                        edges_out=loan_tc_edges,
                    )
                    for lcid in loaned_cids:
                        snapshot[bid][lcid] = st.core_lexicon[lcid]
                    imported_margs = [
                        seg
                        for lr in b_res.loan_records
                        for seg in lr.imported_marginal_segments
                    ]
                    if imported_margs:
                        st.inventory = st.inventory.with_marginal_segments(add=imported_margs)
                        peer_invs[bid] = peer_invs[bid].with_marginal_segments(add=imported_margs)
                    if record_truth:
                        all_edges.extend(b_res.edges)
                        all_edges.extend(loan_tc_edges)
                        all_events.extend(b_res.events)
                    st.step_cursor += len(b_res.loan_records)
                    for bev in b_res.events:
                        prev_bt = branch_last_event_time.get(bid, 0.0)
                        if bev.time_from_root_ky > prev_bt:
                            branch_last_event_time[bid] = float(bev.time_from_root_ky)
                        for bcid in bev.affected_concept_ids:
                            prev_t = slice_min_t_by_bc.get((bid, bcid))
                            if prev_t is None or bev.time_from_root_ky > prev_t:
                                slice_min_t_by_bc[(bid, bcid)] = bev.time_from_root_ky
                            d_bid = bev.details.get("donor_branch_id")
                            if isinstance(d_bid, str):
                                prev_dt = slice_min_t_by_bc.get((d_bid, bcid))
                                if prev_dt is None or bev.time_from_root_ky > prev_dt:
                                    slice_min_t_by_bc[(d_bid, bcid)] = bev.time_from_root_ky

                # Apply Wanderwoerter multi-hop relayed loans to active peer branches.
                if b_res.relayed_lexicon_updates:
                    for rel_bid, rel_entries in b_res.relayed_lexicon_updates.items():
                        if rel_bid not in active or not rel_entries:
                            continue
                        rel_st = active[rel_bid]
                        rel_cids = list(rel_entries.keys())
                        rel_old_etys = {
                            rcid: rel_st.core_lexicon[rcid].citation_forms[0].etymon_id
                            for rcid in rel_cids
                            if rcid in rel_st.core_lexicon
                        }
                        rel_st.borrowed_concepts.update(rel_cids)
                        rel_st.same_branch_borrowed_concepts.update(rel_cids)
                        borrowed_in_slice[rel_bid].update(rel_cids)
                        for rcid, rentry in rel_entries.items():
                            rel_st.core_lexicon[rcid] = rentry
                            rel_st.concept_loan_counts[rcid] = (
                                rel_st.concept_loan_counts.get(rcid, 0) + 1
                            )
                            r_seen = rel_st.lineage_loan_history.setdefault(rcid, set())
                            if rcid in rel_old_etys:
                                r_seen.add(rel_old_etys[rcid])
                            r_seen.add(rentry.citation_forms[0].etymon_id)
                        rel_bid_events = [
                            ev_rel
                            for ev_rel in b_res.relayed_events
                            if ev_rel.branch_id == rel_bid
                        ]
                        rel_tc_edges: list[DerivationEdge] = []
                        rel_st.core_lexicon = _apply_intraword_constraints_to_lexicon_subset(
                            rel_st.core_lexicon,
                            rel_cids,
                            rel_st.inventory,
                            rel_st.prosody_cfg,
                            rel_st.grammar,
                            emit_edges=record_truth,
                            branch_id=rel_bid,
                            events=rel_bid_events,
                            edges_out=rel_tc_edges,
                        )
                        if record_truth and rel_tc_edges:
                            all_edges.extend(rel_tc_edges)
                        for rcid in rel_cids:
                            snapshot[rel_bid][rcid] = rel_st.core_lexicon[rcid]
                if b_res.relayed_loan_records:
                    for rlr in b_res.relayed_loan_records:
                        rel_bid = rlr.recipient_branch_id
                        if rel_bid in active:
                            rel_st = active[rel_bid]
                            rel_st.step_cursor += 1
                            r_seen = rel_st.lineage_loan_history.setdefault(rlr.concept_id, set())
                            r_seen.add(rlr.true_donor_etymon_id)
                            r_seen.add(rlr.exported_cognateset_id)
                            if rlr.imported_marginal_segments:
                                rel_st.inventory = rel_st.inventory.with_marginal_segments(
                                    add=rlr.imported_marginal_segments
                                )
                                peer_invs[rel_bid] = peer_invs[rel_bid].with_marginal_segments(
                                    add=rlr.imported_marginal_segments
                                )
                if b_res.relayed_events:
                    for rev in b_res.relayed_events:
                        prev_rt = branch_last_event_time.get(rev.branch_id, 0.0)
                        if rev.time_from_root_ky > prev_rt:
                            branch_last_event_time[rev.branch_id] = float(rev.time_from_root_ky)
                        for rbcid in rev.affected_concept_ids:
                            prev_t = slice_min_t_by_bc.get((rev.branch_id, rbcid))
                            if prev_t is None or rev.time_from_root_ky > prev_t:
                                slice_min_t_by_bc[(rev.branch_id, rbcid)] = rev.time_from_root_ky
                            d_bid = rev.details.get("donor_branch_id")
                            if isinstance(d_bid, str):
                                prev_dt = slice_min_t_by_bc.get((d_bid, rbcid))
                                if prev_dt is None or rev.time_from_root_ky > prev_dt:
                                    slice_min_t_by_bc[(d_bid, rbcid)] = rev.time_from_root_ky
                    if record_truth:
                        all_edges.extend(b_res.relayed_edges)
                        all_events.extend(b_res.relayed_events)

        # 3. Finalize branches ending at t_end (applying sporadic & leaf noise if enabled).
        ending_bids = [
            bid for bid in sorted(active) if active[bid].edge.t_end_ky <= t_end + _TIME_EPS
        ]
        for bid in ending_bids:
            st = active.pop(bid)
            rec = branch_records[bid]
            child_id = st.edge.child_id

            def _end_syllabify(form: WordForm, _st: _ActiveBranchState = st) -> WordForm:
                return syllabify_word(
                    form, grammar=_st.grammar, stress_system=_st.prosody_cfg.stress_system
                )

            # Freeze systemic phoneme inventory + promote marginal loan phonemes at K-threshold
            # strictly BEFORE sporadic and leaf transcription noise (Iter-8 SP-Bug2+5: derived
            # purely from live Track-B/C core_lexicon U live paradigm cells; ZERO Track-A
            # rec.end_inventory / rec.end_latent_pool / clean_node_inv ghost-phoneme overwrites!).
            _ = (clean_node_inv, clean_node_promoted_core)
            base_end_inv = _recompute_replay_inventory(
                st,
                preserve_prev_segments=not st.had_phonological_mutation,
            )
            # Promote marginal loan phonemes attested in >= K clean core citation forms
            # and prune any marginal phoneme no longer attested in st.core_lexicon.
            if base_end_inv.marginal_segments:
                k_thresh = int(config.borrowing.marginal_phonologization_threshold)
                marg_set = base_end_inv.marginal_segment_set
                marg_counts: dict[str, int] = {m: 0 for m in marg_set}
                for entry in st.core_lexicon.values():
                    for wf in entry.citation_forms:
                        if _is_fieldwork_or_legacy_noise(wf):
                            continue
                        f_syms = {canonicalize_bipa_token(s.symbol) for s in wf.slots}
                        for m in f_syms & marg_set:
                            marg_counts[m] += 1
                promoted = tuple(
                    sorted(m for m, cnt in marg_counts.items() if cnt >= k_thresh)
                )
                dropped_unatt = tuple(
                    sorted(m for m, cnt in marg_counts.items() if cnt == 0)
                )
                if promoted or dropped_unatt:
                    base_end_inv = base_end_inv.with_marginal_segments(
                        remove=dropped_unatt,
                        promote_to_core=promoted,
                    )
                    st.promoted_core_segments.update(promoted)
            st.inventory = base_end_inv

            if _templates_have_oov_segments(st.templates, st.inventory.segment_set):
                _sync_replay_templates(st)

            if enable_noise and config.noise.level is not NoiseLevel.STERILE:
                rng_sp = seeds.branch_generator("noise", bid, subkey="sporadic")
                att_c_sp, att_v_sp = _attested_core_segments_split(
                    st.core_lexicon, st.inventory, exclude_all_noise=False
                )
                sp_res = apply_sporadic_branch_mutation(
                    st.core_lexicon,
                    config.noise,
                    branch_id=bid,
                    step_order=st.step_cursor,
                    time_from_root_ky=st.edge.t_end_ky,
                    rng=rng_sp,
                    inventory=att_c_sp + att_v_sp,
                    grammar=st.grammar,
                    syllabify_fn=_end_syllabify,
                    allowed_codas=(
                        SINOSPHERE_ALLOWED_CODAS
                        if config.preset is PresetName.TONAL_SINOSPHERE
                        else None
                    ),
                    checked_tone_categories=st.inventory.checked_tone_categories,
                )
                if sp_res.affected_concept_ids:
                    st.core_lexicon = dict(sp_res.lexemes)
                    if record_truth:
                        all_edges.extend(sp_res.edges)
                        all_events.extend(sp_res.events)
                    st.step_cursor += 1

            # Iter-3 RC5: Snapshot pre-fieldwork lexicon (including diffusion & sporadic survivors,
            # strictly BEFORE leaf fieldwork transcription noise) for exact inventory accounting.
            if pre_fieldwork_node_core_out is not None:
                pre_fieldwork_node_core_out[child_id] = dict(st.core_lexicon)

            # Iter-8 SP-Bug5: Refresh/prune leaf st.inventory strictly from live attested
            # core_lexicon U live paradigm cells (excluding latent_pool, matching exported
            # node_inventories U node_marginal_inventories 100%) immediately BEFORE fieldwork noise!
            if st.edge.is_terminal:
                parent_inv_leaf = node_inv.get(st.edge.parent_id)
                st.inventory = _build_exported_node_inventory(
                    st.inventory,
                    st.core_lexicon,
                    k_thresh=int(config.borrowing.marginal_phonologization_threshold),
                    had_phonological_mutation=st.had_phonological_mutation,
                    parent_exported_core=(
                        parent_inv_leaf.segment_set if parent_inv_leaf is not None else None
                    ),
                )

            if enable_noise and config.noise.level is not NoiseLevel.STERILE:
                ln_events_to_sync: list[SimulationEventTruth] = []
                ln_edges_to_sync: list[DerivationEdge] = []
                if st.edge.is_terminal:
                    rng_ln = seeds.branch_generator("noise", child_id, subkey="leaf_transcription")
                    ln_res = apply_leaf_transcription_noise(
                        st.core_lexicon,
                        config.noise,
                        branch_id=bid,
                        step_order=st.step_cursor,
                        time_from_root_ky=st.edge.t_end_ky,
                        rng=rng_ln,
                        inventory=st.inventory.all_active_segments,
                        respect_existing_noise=True,
                        syllabify_fn=_end_syllabify,
                        slip_non_citation_paradigm_cells=bool(config.morphology.export_paradigms),
                        allowed_codas=(
                            SINOSPHERE_ALLOWED_CODAS
                            if config.preset is PresetName.TONAL_SINOSPHERE
                            else None
                        ),
                        tone_domain=st.inventory.tone_domain,
                        tone_realization_map=st.inventory.tone_realization_map or None,
                        checked_tone_categories=st.inventory.checked_tone_categories,
                    )
                    if ln_res.affected_concept_ids:
                        st.core_lexicon = dict(ln_res.lexemes)
                        if record_truth:
                            ln_edges_to_sync = list(ln_res.edges)
                            ln_events_to_sync = list(ln_res.events)
                        st.step_cursor += 1
            else:
                ln_events_to_sync = []
                ln_edges_to_sync = []

            pre_finalize_lex = st.core_lexicon if (ln_events_to_sync or ln_edges_to_sync) else None
            st.core_lexicon = _ensure_unique_form_ids_for_variety(st.core_lexicon, variety_id=child_id)
            if pre_finalize_lex is not None:
                fid_remap: dict[str, str] = {}
                for cid_k, pre_ent in pre_finalize_lex.items():
                    post_ent = st.core_lexicon.get(cid_k)
                    if post_ent is None:
                        continue
                    for pre_f, post_f in zip(pre_ent.citation_forms, post_ent.citation_forms):
                        fid_remap[pre_f.form_id] = post_f.form_id
                    if pre_ent.paradigm is not None and post_ent.paradigm is not None:
                        for pre_c, post_c in zip(pre_ent.paradigm.cells, post_ent.paradigm.cells):
                            fid_remap[pre_c.form_id if hasattr(pre_c, "form_id") else pre_c.form.form_id] = post_c.form.form_id
                for ed in ln_edges_to_sync:
                    new_tgt = fid_remap.get(ed.target_form_id, ed.target_form_id)
                    all_edges.append(
                        ed if new_tgt == ed.target_form_id else ed.model_copy(update={"target_form_id": new_tgt})
                    )
                for ev in ln_events_to_sync:
                    mapped_fids = tuple(
                        dict.fromkeys(fid_remap.get(fid, fid) for fid in ev.affected_form_ids)
                    )
                    all_events.append(
                        ev if mapped_fids == ev.affected_form_ids else ev.model_copy(update={"affected_form_ids": mapped_fids})
                    )
            node_core[child_id] = st.core_lexicon
            node_pool_tc[child_id] = st.latent_pool
            if node_pool_out is not None:
                node_pool_out[child_id] = st.latent_pool
            node_inv[child_id] = st.inventory
            node_templates[child_id] = st.templates
            node_prosody_cfg[child_id] = st.prosody_cfg
            node_grammar[child_id] = st.grammar
            if realized_node_grammar_out is not None:
                realized_node_grammar_out[child_id] = st.grammar
            node_promoted_core[child_id] = set(st.promoted_core_segments)
            if node_promoted_core_out is not None:
                node_promoted_core_out[child_id] = set(st.promoted_core_segments)
            node_borrowed_concepts[child_id] = set(st.borrowed_concepts)
            node_loan_history[child_id] = {
                c: set(etys) for c, etys in st.lineage_loan_history.items()
            }
            node_loan_counts[child_id] = dict(st.concept_loan_counts)
            node_active_cit_by_pos[child_id] = dict(st.active_citation_cell_by_pos)

            if not st.edge.is_terminal:
                _spawn_children(child_id)

    # 4. Leaf-level cognate lumping noise (strictly from "noise" CRN stream).
    cognate_overrides: dict[tuple[str, str], tuple[str, bool]] = {}
    if (
        record_truth
        and enable_noise
        and config.noise.level is not NoiseLevel.STERILE
        and config.noise.cognate_lumping_error_rate > 0.0
    ):
        rng_lump = seeds.generator("noise", subkey="cognate_lumping")
        # Gather attested etymons per concept across leaves.
        etymons_by_concept: dict[str, list[str]] = {}
        for lid in phylogeny.leaf_ids:
            for cid, entry in sorted(node_core[lid].items()):
                for form in entry.citation_forms:
                    etymons_by_concept.setdefault(cid, [])
                    if form.etymon_id not in etymons_by_concept[cid]:
                        etymons_by_concept[cid].append(form.etymon_id)

        lumped_by_leaf: dict[str, tuple[list[str], list[str]]] = {}
        rate = float(config.noise.cognate_lumping_error_rate)
        for lid in phylogeny.leaf_ids:
            for cid, entry in sorted(node_core[lid].items()):
                alt_pool = etymons_by_concept.get(cid, [])
                for form in entry.citation_forms:
                    if float(rng_lump.random()) >= rate:
                        continue
                    root_morph = next(
                        (m for m in form.morphs if m.role is MorphRole.ROOT),
                        form.morphs[0],
                    )
                    others = [e for e in alt_pool if e != root_morph.etymon_id]
                    # Iter-3 RC6: Do not emit no-op cognate lumping errors when all leaves in a
                    # concept share a single cognate set (FAM_03 Medium #2).
                    if not others:
                        continue
                    chosen_etymon = others[int(rng_lump.integers(0, len(others)))]
                    cognate_overrides[(form.form_id, root_morph.morph_id)] = (
                        _cldf_frag(chosen_etymon),
                        False,
                    )
                    leaf_cids, leaf_fids = lumped_by_leaf.setdefault(lid, ([], []))
                    leaf_cids.append(cid)
                    leaf_fids.append(form.form_id)

        for lid in sorted(lumped_by_leaf):
            leaf_cids, leaf_fids = lumped_by_leaf[lid]
            inc_edge = phylogeny.incoming_edge(lid)
            leaf_branch_id = inc_edge.branch_id if inc_edge is not None else phylogeny.root_id
            all_events.append(
                SimulationEventTruth(
                    event_id=f"EVT_NOISE_COGNATE_LUMPING_{_cldf_frag(lid)}",
                    branch_id=leaf_branch_id,
                    step_order=9999,
                    time_from_root_ky=float(phylogeny.total_depth_ky),
                    event_kind="noise",
                    affected_concept_ids=tuple(dict.fromkeys(leaf_cids)),
                    affected_form_ids=tuple(leaf_fids),
                    details={
                        "noise_channel": "cognate_lumping_error",
                        "leaf_id": lid,
                        "affected_form_count": len(leaf_fids),
                    },
                )
            )

    if rule_extensions_out is not None:
        rule_extensions_out.extend(all_rule_extensions)
    return node_core, node_inv, all_edges, all_events, cognate_overrides


def _collect_leaf_forms(
    node_core: Mapping[str, Mapping[str, LexemeEntry]],
    phylogeny: SimulatedPhylogeny,
) -> tuple[WordForm, ...]:
    forms: list[WordForm] = []
    for lid in phylogeny.leaf_ids:
        for cid in sorted(node_core[lid]):
            forms.extend(node_core[lid][cid].citation_forms)
    return tuple(forms)


# ---------------------------------------------------------------------------
# Public Simulation & Export Entry Points
# ---------------------------------------------------------------------------


def simulate_family(
    config: SimulationConfig,
    *,
    priors: BundledPriors | None = None,
) -> SimulationBundleData:
    """Simulate a complete synthetic language family with truth ledgers and identifiability oracle."""
    resolved_priors = priors if priors is not None else load_bundled_priors(verify_sha256=True)
    seeds = SeedHierarchy(config.seed)
    donor_envelope: DonorEnvelope | None = None
    if config.preset is not PresetName.GOLDEN_FIXTURE:
        rng_env = seeds.generator("phonology", subkey="donor_envelope")
        donor_envelope = select_donor_envelope(
            config,
            resolved_priors.phonotactic,
            rng_env,
        )
    if donor_envelope is not None:
        base_g = donor_envelope.to_grammar().with_limits(
            max_onset=config.phonology.initial_max_onset,
            max_coda=config.phonology.initial_max_coda,
        )
        # Keep medial glide/liquid settings synchronized with Oracle _CascadeEngine's
        # node_syllable_grammars representation (max_onset, max_coda) for 100% replay parity.
        root_grammar = SyllabificationGrammar(
            max_onset=base_g.max_onset,
            max_coda=base_g.max_coda,
        )
    else:
        root_grammar = SyllabificationGrammar(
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
    grammar = root_grammar
    stress = config.prosody_tone.stress_system

    def syllabify_fn(form: WordForm) -> WordForm:
        return syllabify_word(form, grammar=grammar, stress_system=stress)

    # 1. Phylogeny & Geography ("tree", "geography").
    phylogeny = simulate_phylogeny(config.tree, seeds)
    geography = simulate_geography(
        phylogeny,
        config.geography_rate,
        seeds,
        borrowing_config=config.borrowing,
    )

    # 2. Root Inventory, Family Rule Rate & Per-Family Dirichlet Rule Propensities ("phonology").
    rng_inv = seeds.generator("phonology", subkey="root_inventory")
    root_inventory = sample_proto_inventory(
        config,
        resolved_priors,
        rng_inv,
        preset=config.preset,
        grammar=root_grammar,
    )
    # Iter-6 A2.2: Word-initial singleton geminates (#Cː) default False; grant a rare ~2.5% tail
    # license ONLY when max_onset >= 2 and root_inventory actually contains geminate consonants Cː.
    if root_grammar.max_onset >= 2 and any(
        _fast_fv(c)["long"] == "+" for c in root_inventory.consonants
    ):
        rng_ig = seeds.generator("phonology", subkey="initial_geminates_license")
        if float(rng_ig.random()) < 0.025:
            root_grammar = root_grammar.with_limits(allow_initial_geminates=True)
            grammar = root_grammar
    rng_prop = seeds.generator("phonology", subkey="rule_propensities")
    family_propensities = sample_family_rule_propensities(config, resolved_priors, rng_prop)
    base_rule_rate = float(config.phonology.rule_rate_per_ky)
    sigma_log = float(config.phonology.rule_rate_sigma_log)
    if sigma_log > 0.0 and base_rule_rate > 0.0:
        rng_rate = seeds.generator("phonology", subkey="family_rule_rate")
        family_rule_rate_per_ky = float(
            np.clip(
                rng_rate.lognormal(mean=math.log(base_rule_rate), sigma=sigma_log),
                1.5,
                7.5,
            )
        )
    else:
        family_rule_rate_per_ky = base_rule_rate

    # 3. Root Proto-Lexicon + 3x Latent Pool & Paradigms ("proto_lexicon", "morphology").
    rng_lex = seeds.generator("proto_lexicon", subkey="init")
    init_lex = initialize_proto_lexicon(
        config,
        resolved_priors,
        root_inventory.consonants,
        root_inventory.vowels,
        rng_lex,
        root_variety_id=phylogeny.root_id,
        inventory=root_inventory,
        grammar=root_grammar,
        donor_envelope=donor_envelope,
        syllabify_fn=syllabify_fn,
    )
    if init_lex.tone_realization_map and (
        not root_inventory.is_tonal
        or root_inventory.tone_realization_map != init_lex.tone_realization_map
    ):
        root_inventory = root_inventory.with_tonal_state(
            is_tonal=True,
            tone_categories=tuple(sorted(init_lex.tone_realization_map)),
            tone_realization_map=dict(init_lex.tone_realization_map),
            tone_regime=init_lex.tone_regime,
            tone_domain=init_lex.tone_domain,
            affix_tone_policy=init_lex.affix_tone_policy,
            sandhi_regime=init_lex.sandhi_regime,
            checked_tone_categories=init_lex.checked_tone_categories,
        )

    # Iter-6 A2.1: Strict N00 t=0 zero-zombie pruning across (core_lexicon U N00 live paradigm cells):
    # - Any segment with 0 occurrences in core_lexicon U live paradigm cells (`c_cnt[s] == 0`) is
    #   nativized inside N00's latent_pool to the nearest attested N00 segment (keeping full
    #   latent_pool cardinality — NEVER dropping pool lexemes) and pruned from root_inventory.
    sino_codas_t0 = (
        SINOSPHERE_ALLOWED_CODAS if config.preset is PresetName.TONAL_SINOSPHERE else None
    )

    def _prune_t0_inventory_and_pool(
        inv_in: PhonemeInventory,
        core_lex: Mapping[str, LexemeEntry],
        pool_lex: Mapping[str, LexemeEntry],
        *,
        prune_tones: bool = True,
    ) -> tuple[PhonemeInventory, dict[str, LexemeEntry], Counter[str]]:
        c_cnt: Counter[str] = Counter()
        for ent_c in core_lex.values():
            for cf_c in ent_c.citation_forms:
                for sl_c in cf_c.slots:
                    c_cnt[canonicalize_bipa_token(sl_c.symbol)] += 1
            if ent_c.paradigm is not None:
                for pc_c in ent_c.paradigm.cells:
                    if pc_c.cell_id != ent_c.paradigm.citation_cell_id:
                        for sl_c in pc_c.form.slots:
                            c_cnt[canonicalize_bipa_token(sl_c.symbol)] += 1
        p_cnt: Counter[str] = Counter()
        for ent_p in pool_lex.values():
            for cf_p in ent_p.citation_forms:
                for sl_p in cf_p.slots:
                    p_cnt[canonicalize_bipa_token(sl_p.symbol)] += 1
            if ent_p.paradigm is not None:
                for pc_p in ent_p.paradigm.cells:
                    if pc_p.cell_id != ent_p.paradigm.citation_cell_id:
                        for sl_p in pc_p.form.slots:
                            p_cnt[canonicalize_bipa_token(sl_p.symbol)] += 1
        keep_c = tuple(
            sorted(
                {
                    s
                    for s in set(inv_in.consonants) | {k for k in c_cnt if _fast_fv(k)["syllabic"] == "-"}
                    if c_cnt[s] > 0
                }
            )
        ) or inv_in.consonants
        keep_v = tuple(
            sorted(
                {
                    s
                    for s in set(inv_in.vowels) | {k for k in c_cnt if _fast_fv(k)["syllabic"] == "+"}
                    if c_cnt[s] > 0
                }
            )
        ) or inv_in.vowels

        if prune_tones:
            keep_tone_cats, keep_tone_map, keep_checked_cats, keep_checked_map = (
                _prune_t0_tone_categories(inv_in, core_lex, pool_lex)
            )
        else:
            keep_tone_cats = inv_in.tone_categories
            keep_tone_map = dict(inv_in.tone_realization_map)
            keep_checked_cats = inv_in.checked_tone_categories
            keep_checked_map = dict(inv_in.checked_opening_map)

        pruned_inv = PhonemeInventory(
            consonants=keep_c,
            vowels=keep_v,
            is_tonal=inv_in.is_tonal,
            tone_categories=keep_tone_cats,
            tone_realization_map=keep_tone_map,
            tone_regime=inv_in.tone_regime,
            tone_domain=inv_in.tone_domain,
            affix_tone_policy=inv_in.affix_tone_policy,
            sandhi_regime=inv_in.sandhi_regime,
            checked_tone_categories=keep_checked_cats,
            checked_opening_map=keep_checked_map,
        )
        dropped_from_pool = {
            s for s, cnt in p_cnt.items() if cnt > 0 and s not in pruned_inv.segment_set
        }
        pruned_pool = (
            _nativize_lexicon_oov_segments(
                pool_lex,
                pruned_inv,
                allowed_codas=sino_codas_t0,
                grammar=root_grammar,
            )
            if dropped_from_pool
            else dict(pool_lex)
        )
        return pruned_inv, pruned_pool, c_cnt

    root_inventory, init_pool_pruned, init_core_counts = _prune_t0_inventory_and_pool(
        root_inventory, init_lex.core_lexicon, init_lex.latent_pool, prune_tones=False
    )
    if init_pool_pruned is not init_lex.latent_pool:
        init_lex = init_lex.model_copy(update={"latent_pool": init_pool_pruned})

    par_cons_t0 = (
        tuple(c for c in root_inventory.consonants if init_core_counts[c] > 0)
        or root_inventory.consonants
    )
    par_vows_t0 = (
        tuple(v for v in root_inventory.vowels if init_core_counts[v] > 0)
        or root_inventory.vowels
    )
    rng_par = seeds.generator("morphology", subkey="root_paradigms")
    root_core, root_pool, root_templates = initialize_paradigms(
        init_lex,
        config.morphology,
        par_cons_t0,
        par_vows_t0,
        rng_par,
        priors=resolved_priors,
        inventory=root_inventory,
        grammar=root_grammar,
        syllabify_fn=syllabify_fn,
        citation_only_latent_pool=True,
    )
    if root_inventory.is_tonal:
        root_core = {
            cid: _apply_intraword_constraints_to_entry(
                ent, root_inventory, config.prosody_tone, grammar
            )
            for cid, ent in root_core.items()
        }
        root_pool = {
            pid: _apply_intraword_constraints_to_entry(
                ent, root_inventory, config.prosody_tone, grammar
            )
            for pid, ent in root_pool.items()
        }
    root_core = _ensure_unique_form_ids_for_variety(root_core, variety_id=phylogeny.root_id)
    root_inventory, root_pool, _ = _prune_t0_inventory_and_pool(
        root_inventory, root_core, root_pool
    )
    root_templates = adapt_paradigm_templates_to_inventory(
        root_templates,
        root_inventory,
        tone_targets_map=_build_tone_targets_map(
            root_inventory.tone_realization_map, config.prosody_tone.max_targets_per_tbu
        ),
    )
    concept_profiles = init_lex.concept_profiles_by_id()
    concept_glosses = dict(init_lex.debug_glosses)

    # Pre-sample branch borrowing baselines strictly from "borrowing" CRN stream.
    branch_b100: dict[str, float] = {}
    if config.borrowing.enabled:
        for edge in phylogeny.preorder_edges():
            branch_b100[edge.branch_id] = sample_branch_borrowing_baseline(
                config.borrowing, seeds, branch_id=edge.branch_id
            )

    # 4. Track A: Global-chronological vertical spine with prosody CTMC, stress/grammar drift, Sprachbund & linkage.
    time_grid = _build_global_time_grid(phylogeny)
    branch_records, track_a_node_core, track_a_node_inv = _run_track_a_vertical_spine(
        config=config,
        priors=resolved_priors,
        phylogeny=phylogeny,
        geography=geography,
        seeds=seeds,
        grammar=root_grammar,
        root_inventory=root_inventory,
        family_propensities=family_propensities,
        family_rule_rate_per_ky=family_rule_rate_per_ky,
        branch_b100=branch_b100,
        root_core=root_core,
        root_pool=root_pool,
        root_templates=root_templates,
        concept_profiles=concept_profiles,
        time_grid=time_grid,
        donor_envelope=donor_envelope,
    )
    track_a_node_stress: dict[str, str] = {phylogeny.root_id: config.prosody_tone.stress_system}
    track_a_node_grammar: dict[str, SyllabificationGrammar] = {phylogeny.root_id: root_grammar}
    for edge in phylogeny.preorder_edges():
        rec = branch_records[edge.branch_id]
        track_a_node_stress[edge.child_id] = rec.end_stress_system
        track_a_node_grammar[edge.child_id] = rec.end_grammar
    track_a_leaf_forms = _collect_leaf_forms(track_a_node_core, phylogeny)

    is_borrowing = bool(config.borrowing.enabled)
    is_noisy = config.noise.level is not NoiseLevel.STERILE

    # 5. Track B (Borrowing, noise-free) & Track C (Realized = Borrowing + Noise).
    noise_free_leaf_forms: tuple[WordForm, ...]
    loan_free_leaf_forms: tuple[WordForm, ...]
    clean_export_node_core: dict[str, dict[str, LexemeEntry]]
    clean_export_node_inv: dict[str, PhonemeInventory]
    pre_fieldwork_node_core: dict[str, dict[str, LexemeEntry]] = {}
    realized_node_grammar: dict[str, SyllabificationGrammar] = dict(track_a_node_grammar)
    dropped_zero_hit_rules: dict[str, list[str]] = {}
    recompiled_rule_truths: dict[tuple[str, str], ChronologicalRuleTruth] = {}

    if not is_borrowing and not is_noisy:
        realized_node_core = track_a_node_core
        realized_node_inv = track_a_node_inv
        clean_export_node_core = track_a_node_core
        clean_export_node_inv = track_a_node_inv
        pre_fieldwork_node_core = track_a_node_core
        realized_edges: list[DerivationEdge] = [
            e for edge in phylogeny.preorder_edges() for e in branch_records[edge.branch_id].edges
        ]
        realized_events: list[SimulationEventTruth] = [
            ev for edge in phylogeny.preorder_edges() for ev in branch_records[edge.branch_id].events
        ]
        realized_rule_extensions: list[RuleExtensionRecord] = [
            rext
            for edge in phylogeny.preorder_edges()
            for rext in branch_records[edge.branch_id].rule_extensions
        ]
        cognate_overrides: dict[tuple[str, str], tuple[str, bool]] = {}
        noise_free_leaf_forms = track_a_leaf_forms
        loan_free_leaf_forms = track_a_leaf_forms
    elif is_borrowing and not is_noisy:
        realized_rule_extensions = []
        (
            realized_node_core,
            realized_node_inv,
            realized_edges,
            realized_events,
            cognate_overrides,
        ) = _replay_chronological(
            config=config,
            priors=resolved_priors,
            phylogeny=phylogeny,
            geography=geography,
            seeds=seeds,
            grammar=root_grammar,
            root_inventory=root_inventory,
            root_core=root_core,
            root_pool=root_pool,
            root_templates=root_templates,
            concept_profiles=concept_profiles,
            branch_records=branch_records,
            time_grid=time_grid,
            family_rule_rate_per_ky=family_rule_rate_per_ky,
            branch_b100=branch_b100,
            enable_borrowing=True,
            enable_noise=False,
            rule_extensions_out=realized_rule_extensions,
            pre_fieldwork_node_core_out=pre_fieldwork_node_core,
            realized_node_grammar_out=realized_node_grammar,
            dropped_zero_hit_rules_out=dropped_zero_hit_rules,
            recompiled_rule_truths_out=recompiled_rule_truths,
        )
        clean_export_node_core = realized_node_core
        clean_export_node_inv = realized_node_inv
        noise_free_leaf_forms = _collect_leaf_forms(realized_node_core, phylogeny)
        loan_free_leaf_forms = track_a_leaf_forms
    elif not is_borrowing and is_noisy:
        realized_rule_extensions = []
        (
            realized_node_core,
            realized_node_inv,
            realized_edges,
            realized_events,
            cognate_overrides,
        ) = _replay_chronological(
            config=config,
            priors=resolved_priors,
            phylogeny=phylogeny,
            geography=geography,
            seeds=seeds,
            grammar=root_grammar,
            root_inventory=root_inventory,
            root_core=root_core,
            root_pool=root_pool,
            root_templates=root_templates,
            concept_profiles=concept_profiles,
            branch_records=branch_records,
            time_grid=time_grid,
            family_rule_rate_per_ky=family_rule_rate_per_ky,
            branch_b100=branch_b100,
            clean_node_inv=track_a_node_inv,
            enable_borrowing=False,
            enable_noise=True,
            rule_extensions_out=realized_rule_extensions,
            pre_fieldwork_node_core_out=pre_fieldwork_node_core,
            realized_node_grammar_out=realized_node_grammar,
            dropped_zero_hit_rules_out=dropped_zero_hit_rules,
            recompiled_rule_truths_out=recompiled_rule_truths,
        )
        clean_export_node_core = track_a_node_core
        clean_export_node_inv = track_a_node_inv
        noise_free_leaf_forms = track_a_leaf_forms
        loan_free_leaf_forms = _collect_leaf_forms(realized_node_core, phylogeny)
    else:
        # Both borrowing and noise enabled: run Track B (noise-free), Track C (realized),
        # and loan-free counterfactual (for Level II loan ablation).
        nf_node_promoted_core: dict[str, set[str]] = {}
        nf_slice_inventories: dict[tuple[int, str], PhonemeInventory] = {}
        nf_node_core, nf_node_inv, _, _, _ = _replay_chronological(
            config=config,
            priors=resolved_priors,
            phylogeny=phylogeny,
            geography=geography,
            seeds=seeds,
            grammar=root_grammar,
            root_inventory=root_inventory,
            root_core=root_core,
            root_pool=root_pool,
            root_templates=root_templates,
            concept_profiles=concept_profiles,
            branch_records=branch_records,
            time_grid=time_grid,
            family_rule_rate_per_ky=family_rule_rate_per_ky,
            branch_b100=branch_b100,
            enable_borrowing=True,
            enable_noise=False,
            record_truth=False,
            node_promoted_core_out=nf_node_promoted_core,
            slice_clean_inventories_out=nf_slice_inventories,
        )
        clean_export_node_core = nf_node_core
        clean_export_node_inv = nf_node_inv
        noise_free_leaf_forms = _collect_leaf_forms(nf_node_core, phylogeny)

        realized_rule_extensions = []
        (
            realized_node_core,
            realized_node_inv,
            realized_edges,
            realized_events,
            cognate_overrides,
        ) = _replay_chronological(
            config=config,
            priors=resolved_priors,
            phylogeny=phylogeny,
            geography=geography,
            seeds=seeds,
            grammar=root_grammar,
            root_inventory=root_inventory,
            root_core=root_core,
            root_pool=root_pool,
            root_templates=root_templates,
            concept_profiles=concept_profiles,
            branch_records=branch_records,
            time_grid=time_grid,
            family_rule_rate_per_ky=family_rule_rate_per_ky,
            branch_b100=branch_b100,
            clean_node_inv=nf_node_inv,
            clean_node_promoted_core=nf_node_promoted_core,
            slice_clean_inventories=nf_slice_inventories,
            enable_borrowing=True,
            enable_noise=True,
            record_truth=True,
            rule_extensions_out=realized_rule_extensions,
            pre_fieldwork_node_core_out=pre_fieldwork_node_core,
            realized_node_grammar_out=realized_node_grammar,
            dropped_zero_hit_rules_out=dropped_zero_hit_rules,
            recompiled_rule_truths_out=recompiled_rule_truths,
        )
        if config.oracle.enabled and config.oracle.compute_level_ii:
            lf_node_core, _, _, _, _ = _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=root_grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_pool=root_pool,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                family_rule_rate_per_ky=family_rule_rate_per_ky,
                branch_b100=branch_b100,
                enable_borrowing=False,
                enable_noise=True,
                record_truth=False,
            )
            loan_free_leaf_forms = _collect_leaf_forms(lf_node_core, phylogeny)
        else:
            loan_free_leaf_forms = track_a_leaf_forms

    # Iter-3 RC5: Compute exported node inventories strictly from pre-fieldwork realized
    # core_lexicon U live paradigm cells (INCLUDING "diffusion" and "sporadic" survivors,
    # excluding ONLY "fieldwork" slips!). count >= 2 -> core, count == 1 or loan-only -> marginal,
    # count == 0 omitted completely (0 phantom phonemes and 0 missing diffusion/sporadic segments!).
    k_thresh_export = int(config.borrowing.marginal_phonologization_threshold)
    borrowing_branches = {
        ev.branch_id for ev in realized_events if ev.event_kind == "borrowing"
    }
    exported_node_inv: dict[str, PhonemeInventory] = {}
    for node in phylogeny.preorder_nodes():
        nid = node.node_id
        inc_edge = phylogeny.incoming_edge(nid)
        if inc_edge is None:
            parent_core_segs = None
            had_mut = True
        else:
            parent_core_segs = exported_node_inv[inc_edge.parent_id].segment_set
            rec_b = branch_records[inc_edge.branch_id]
            had_mut = (
                bool(rec_b.executable_rules)
                or any(
                    ev.event_kind in ("tonogenesis", "tone_drift", "tone_loss", "morphology", "borrowing")
                    for ev in rec_b.events
                )
                or (inc_edge.branch_id in borrowing_branches)
            )
        inv_lex_for_node = pre_fieldwork_node_core.get(nid, clean_export_node_core[nid])
        exported_node_inv[nid] = _build_exported_node_inventory(
            realized_node_inv[nid],
            inv_lex_for_node,
            k_thresh=k_thresh_export,
            had_phonological_mutation=had_mut,
            parent_exported_core=parent_core_segs,
        )
    realized_node_inv = exported_node_inv

    # 6. Assemble node forms, paradigms, inventories, and truth sidecars.
    node_forms_by_node: dict[str, dict[str, tuple[WordForm, ...]]] = {}
    node_paradigms_by_node: dict[str, dict[str, InflectionalParadigm]] = {}
    all_paradigms: list[InflectionalParadigm] = []
    leaf_paradigms: list[InflectionalParadigm] = []
    leaf_id_set = set(phylogeny.leaf_ids)

    for node in phylogeny.preorder_nodes():
        nid = node.node_id
        cmap: dict[str, tuple[WordForm, ...]] = {}
        pmap: dict[str, InflectionalParadigm] = {}
        for cid in sorted(realized_node_core[nid]):
            entry = realized_node_core[nid][cid]
            cmap[cid] = entry.citation_forms
            if entry.paradigm is not None:
                pmap[cid] = entry.paradigm
                all_paradigms.append(entry.paradigm)
                if nid in leaf_id_set:
                    leaf_paradigms.append(entry.paradigm)
        node_forms_by_node[nid] = cmap
        node_paradigms_by_node[nid] = pmap

    leaf_forms = _collect_leaf_forms(realized_node_core, phylogeny)

    # Iter-7 SP2: Filter out any 0-hit vacuous sound rules dropped during Track-C replay
    # (and defensively any non-tonogenesis rule with realized affected_form_count == 0)
    # so branch_rules.json / events.json / rule_extensions.json stay 100% synced and 0-hit free!
    dropped_rule_keys: set[tuple[str, str]] = {
        (bid, rid)
        for bid, rids in dropped_zero_hit_rules.items()
        for rid in rids
    }
    for ev in realized_events:
        if ev.rule_id is not None and ev.event_kind == "sound_change":
            raw_aff = ev.details.get("affected_form_count")
            eff_aff = (
                int(raw_aff)
                if isinstance(raw_aff, int) and not isinstance(raw_aff, bool)
                else len(ev.affected_form_ids)
            )
            if eff_aff <= 0:
                dropped_rule_keys.add((ev.branch_id, ev.rule_id))
                if ev.rule_id not in dropped_zero_hit_rules.get(ev.branch_id, ()):
                    dropped_zero_hit_rules.setdefault(ev.branch_id, []).append(ev.rule_id)

    dropped_rule_ids: set[str] = {rid for _, rid in dropped_rule_keys}
    if dropped_rule_keys:
        realized_events = [
            ev
            for ev in realized_events
            if not (ev.rule_id is not None and (ev.branch_id, ev.rule_id) in dropped_rule_keys)
        ]
        realized_rule_extensions = [
            rext
            for rext in realized_rule_extensions
            if (rext.branch_id, rext.rule_id) not in dropped_rule_keys
        ]
        # Iter-8 SP-Bug2: Strip dangling areal_source_rule_id / areal_source_branch_id
        # from surviving EVT_SC events whose donor rule became 0-hit and was dropped in Track C.
        cleaned_events: list[SimulationEventTruth] = []
        for ev in realized_events:
            src_rid_ev = ev.details.get("areal_source_rule_id")
            if isinstance(src_rid_ev, str) and src_rid_ev in dropped_rule_ids:
                upd_d = dict(ev.details)
                upd_d.pop("areal_source_rule_id", None)
                upd_d.pop("areal_source_branch_id", None)
                cleaned_events.append(ev.model_copy(update={"details": upd_d}))
            else:
                cleaned_events.append(ev)
        realized_events = cleaned_events

    # Executable rules & family-wide phoneme classes.
    executable_rules_by_branch: dict[str, tuple[ExecutableSoundRule, ...]] = {
        edge.branch_id: tuple(
            r
            for r in branch_records[edge.branch_id].executable_rules
            if (edge.branch_id, r.rule_id) not in dropped_rule_keys
        )
        for edge in phylogeny.preorder_edges()
    }
    all_exec_rules: list[ExecutableSoundRule] = [
        rule
        for edge in phylogeny.preorder_edges()
        for rule in executable_rules_by_branch[edge.branch_id]
    ]
    all_rule_truths: list[ChronologicalRuleTruth] = []
    for edge in phylogeny.preorder_edges():
        bid_e = edge.branch_id
        for rt in branch_records[bid_e].rule_truths:
            if (bid_e, rt.rule_id) in dropped_rule_keys:
                continue
            rt_eff = recompiled_rule_truths.get((bid_e, rt.rule_id), rt)
            if (
                rt_eff.areal_source_rule_id is not None
                and rt_eff.areal_source_rule_id in dropped_rule_ids
            ):
                rt_eff = rt_eff.model_copy(
                    update={
                        "areal_source_rule_id": None,
                        "areal_source_branch_id": None,
                    }
                )
            all_rule_truths.append(rt_eff)

    # Iter-5 RCD.4a: Include every segmental token observed in leaf forms & leaf paradigms
    # (including leaf fieldwork slips) in truth/full_phoneme_classes.json so
    # leaf_phoneme_classes ⊆ full_phoneme_classes holds 100% of the time (while keeping
    # proto_lexicons.node_inventories strictly pre-fieldwork!).
    leaf_surface_segments: set[str] = set()
    for lf in leaf_forms:
        for sl in lf.slots:
            sym = sl.symbol.lstrip("ˈˌ")
            if sym:
                leaf_surface_segments.add(canonicalize_bipa_token(sym))
    for lp in leaf_paradigms:
        for pc in lp.cells:
            for sl in pc.form.slots:
                sym = sl.symbol.lstrip("ˈˌ")
                if sym:
                    leaf_surface_segments.add(canonicalize_bipa_token(sym))

    phoneme_classes = compile_phoneme_classes_file(
        config.family_id,
        all_exec_rules + all_rule_truths,
        [*realized_node_inv.values(), sorted(leaf_surface_segments)],
    )

    proto_forms_list: list[ProtoFormTruth] = []
    for nid in phylogeny.internal_node_ids:
        node_stress = track_a_node_stress.get(nid)
        for cid in sorted(node_forms_by_node[nid]):
            primary_form = node_forms_by_node[nid][cid][0]
            proto_forms_list.append(
                build_proto_form_truth(primary_form, stress_system=node_stress)
            )

    node_geo_truth = (
        geography.to_geography_truth()
        if config.geography_rate.expose_geography_in_truth
        else ()
    )
    proto_lexicons = ProtoLexiconTruthFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        root_node_id=phylogeny.root_id,
        newick=phylogeny.to_newick(),
        node_geographies=node_geo_truth,
        proto_forms=tuple(proto_forms_list),
        node_inventories={
            nid: realized_node_inv[nid].all_segments
            for nid in sorted(realized_node_inv)
        },
        node_tone_realizations={
            nid: dict(realized_node_inv[nid].tone_realization_map)
            for nid in sorted(realized_node_inv)
            if realized_node_inv[nid].tone_realization_map
        },
        node_attested_tone_categories={
            nid: collect_attested_tone_categories(
                pre_fieldwork_node_core.get(nid, clean_export_node_core[nid]),
                realized_node_inv[nid].tone_realization_map,
            )
            for nid in sorted(realized_node_inv)
            if realized_node_inv[nid].tone_realization_map
        },
        node_tone_regimes={
            nid: realized_node_inv[nid].tone_regime
            for nid in sorted(realized_node_inv)
        },
        node_tone_domains={
            nid: realized_node_inv[nid].tone_domain
            for nid in sorted(realized_node_inv)
        },
        node_stress_systems={
            nid: track_a_node_stress[nid]
            for nid in sorted(track_a_node_stress)
        },
        node_syllable_grammars={
            nid: {
                "max_onset": realized_node_grammar[nid].max_onset,
                "max_coda": realized_node_grammar[nid].max_coda,
                "allow_initial_geminates": realized_node_grammar[nid].allow_initial_geminates,
                **(
                    {"allow_medial_glide": True}
                    if realized_node_grammar[nid].allow_medial_glide
                    else {}
                ),
            }
            for nid in sorted(realized_node_grammar)
        },
        node_tone_constraint_configs={
            nid: build_tone_constraint_config(realized_node_inv[nid], config.prosody_tone)
            for nid in sorted(realized_node_inv)
        },
        node_marginal_inventories={
            nid: realized_node_inv[nid].marginal_segments
            for nid in sorted(realized_node_inv)
            if realized_node_inv[nid].marginal_segments
        },
    )

    sorted_events, sorted_rules, sorted_exts = _reindex_chronological_step_orders(
        realized_events,
        all_rule_truths,
        realized_rule_extensions,
    )
    branch_rules_file = BranchRulesTruthFile(
        family_id=config.family_id,
        rules=sorted_rules,
    )
    rule_extensions_file = RuleExtensionsTruthFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        rule_extensions=sorted_exts,
    )

    # Iter-4 #277 Q3 + Iter-8 SP-Bug2: Assemble truth/typology_tail_events.json (pruning any
    # dropped 0-hit rule IDs from tail-event rule_ids and dropping empty tail events so zero
    # dangling rule IDs exist anywhere in truth/).
    all_tail_events: list[TypologyTailEventRecord] = []
    branch_diags: dict[str, dict[str, Any]] = {}
    for edge in phylogeny.preorder_edges():
        rec_t = branch_records[edge.branch_id]
        for tev in rec_t.tail_events:
            if dropped_rule_ids:
                pruned_rids = tuple(rid for rid in tev.rule_ids if rid not in dropped_rule_ids)
                if not pruned_rids:
                    continue
                if pruned_rids != tev.rule_ids:
                    tev = tev.model_copy(update={"rule_ids": pruned_rids})
            all_tail_events.append(tev)
        hard_rej = sum(v for k, v in rec_t.rejection_reasons.items() if not k.startswith("soft_tail:"))
        soft_rej = sum(v for k, v in rec_t.rejection_reasons.items() if k.startswith("soft_tail:"))
        dropped_for_b = tuple(dropped_zero_hit_rules.get(edge.branch_id, ()))
        rej_hist_b = dict(sorted(rec_t.rejection_reasons.items()))
        if dropped_for_b:
            rej_hist_b["dropped_zero_hit_track_c"] = len(dropped_for_b)
        branch_diags[edge.branch_id] = {
            "num_rules": len(executable_rules_by_branch[edge.branch_id]),
            "rule_family_entropy": _rule_family_shannon_entropy(
                executable_rules_by_branch[edge.branch_id]
            ),
            "hard_rejections": int(hard_rej),
            "soft_rejections": int(soft_rej),
            "rejection_histogram": rej_hist_b,
            **(
                {"dropped_zero_hit_rules": list(dropped_for_b)}
                if dropped_for_b
                else {}
            ),
        }

    # Iter-5 RCD.4b: Compute leaf_tail_tags[leaf_id] strictly from each leaf's FINAL
    # post-branch inventory via score_typology_tail(final_leaf_set, None, post_counts=...)
    # so resolved mid-branch events never linger as stale leaf_tail_tags!
    leaf_tail_tags_map: dict[str, tuple[str, ...]] = {}
    leaf_core_for_recov: dict[str, Mapping[str, LexemeEntry]] = {}
    for lid in sorted(phylogeny.leaf_ids):
        l_core = pre_fieldwork_node_core.get(lid, clean_export_node_core[lid])
        leaf_core_for_recov[lid] = l_core
        l_counts = _collect_core_and_cell_segment_counts(l_core)
        _, final_leaf_tags = _call_score_typology_tail(
            set(l_counts),
            None,
            post_counts=l_counts,
        )
        if final_leaf_tags:
            leaf_tail_tags_map[lid] = final_leaf_tags

    unrecovered_n00 = _compute_unrecovered_root_phonemes(
        pre_fieldwork_node_core.get(phylogeny.root_id, clean_export_node_core[phylogeny.root_id]),
        leaf_core_for_recov,
    )
    typology_tail_events_file = TypologyTailEventsTruthFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        events=tuple(all_tail_events),
        leaf_tail_tags=leaf_tail_tags_map,
        unrecovered_root_phonemes=unrecovered_n00,
        branch_diagnostics=branch_diags,
    )
    events_file = EventsTruthFile(
        family_id=config.family_id,
        events=sorted_events,
    )
    derivation_traces_file = DerivationTracesTruthFile(
        family_id=config.family_id,
        edges=tuple(realized_edges),
    )
    paradigms_file = ParadigmTableTruth(
        family_id=config.family_id,
        morphology_profile=config.morphology.profile,
        paradigms=tuple(
            sorted(all_paradigms, key=lambda p: (p.variety_id, p.concept_id, p.paradigm_id))
        ),
    )

    # 7. Multi-level v1 Identifiability Oracle.
    oracle_file: IdentifiabilityOracleFile | None = None
    if config.oracle.enabled:
        oracle_file, proto_lexicons = compute_identifiability_oracle(
            config=config,
            phylogeny=phylogeny,
            leaf_forms=leaf_forms,
            proto_lexicons=proto_lexicons,
            branch_rules=branch_rules_file,
            events=events_file,
            paradigms=paradigms_file,
            executable_rules_by_branch=executable_rules_by_branch,
            node_inventories=realized_node_inv,
            cognate_overrides=cognate_overrides or None,
            noise_free_leaf_forms=noise_free_leaf_forms,
            loan_free_leaf_forms=loan_free_leaf_forms,
            priors=resolved_priors,
        )

    return SimulationBundleData(
        config=config,
        phylogeny=phylogeny,
        geography=geography,
        concept_glosses=concept_glosses,
        leaf_forms=leaf_forms,
        leaf_paradigms=tuple(
            sorted(leaf_paradigms, key=lambda p: (p.variety_id, p.concept_id, p.paradigm_id))
        ),
        cognate_overrides=cognate_overrides,
        proto_lexicons=proto_lexicons,
        branch_rules=branch_rules_file,
        events=events_file,
        derivation_traces=derivation_traces_file,
        paradigms=paradigms_file,
        phoneme_classes=phoneme_classes,
        oracle=oracle_file,
        executable_rules_by_branch=executable_rules_by_branch,
        node_forms_by_node=node_forms_by_node,
        node_paradigms_by_node=node_paradigms_by_node,
        node_inventories=realized_node_inv,
        rule_extensions=rule_extensions_file,
        typology_tail_events=typology_tail_events_file,
    )


def write_bundle_to_dir(
    bundle: SimulationBundleData,
    bundle_root: Path | str,
    *,
    emit_workbench_payload: bool | None = None,
    export_paradigms: bool | None = None,
    expose_loans_in_cldf: bool = False,
    debug_glosses: bool | None = None,
    export_schemas: bool = True,
    include_config_snapshot: bool = False,
    adapter_regime: EvaluationRegime | None = None,
    adapter_view: EvaluationView | None = None,
    compact_json: bool = False,
    created_utc: str | None = None,
    blind_leaf_bundle: bool = False,
    include_leaf_phoneme_classes: bool = True,
) -> ExportedBundleResult:
    """Write CLDF wordlist, sidecars, optional workbench payload, and run ``validate_bundle``.

    When ``blind_leaf_bundle=True``, writes the physically isolated two-directory
    zero-leakage layout (``<bundle_root>/solver_input/`` and ``<bundle_root>/truth/``)
    and verifies zero leakage statically via :func:`verify_zero_leakage_bundle`.
    """
    root_path = Path(bundle_root)
    root_path.mkdir(parents=True, exist_ok=True)

    use_wb = (
        bundle.config.emit_workbench_payload
        if emit_workbench_payload is None
        else bool(emit_workbench_payload)
    )
    use_paradigms = (
        bundle.config.morphology.export_paradigms
        if export_paradigms is None
        else bool(export_paradigms)
    )
    use_debug_glosses = (
        bundle.config.lexicon.debug_glosses
        if debug_glosses is None
        else bool(debug_glosses)
    )

    if blind_leaf_bundle:
        if use_debug_glosses or expose_loans_in_cldf:
            raise ValueError(
                "Cannot combine blind_leaf_bundle=True with debug_glosses=True or "
                "expose_loans_in_cldf=True (violates zero-leakage isolation)."
            )
        blind_solver_maps = build_blind_solver_export_maps(
            family_id=bundle.config.family_id,
            seed=bundle.config.seed,
            leaf_ids=bundle.phylogeny.leaf_ids,
            leaf_forms=bundle.leaf_forms,
            loan_cognacy_mode=bundle.config.borrowing.loan_cognacy_mode,
            leaf_paradigms=bundle.leaf_paradigms if use_paradigms else (),
            proto_lexicons=bundle.proto_lexicons,
            cognate_overrides=None,
        )
        blind_cldf_result = write_blind_solver_cldf(
            root_path,
            config=bundle.config,
            phylogeny=bundle.phylogeny,
            leaf_forms=bundle.leaf_forms,
            leaf_paradigms=bundle.leaf_paradigms,
            cognate_overrides=None,
            export_paradigms=use_paradigms,
            include_leaf_phoneme_classes=include_leaf_phoneme_classes,
            branch_lengths=bundle.geography.effective_branch_lengths("phon"),
            proto_lexicons=bundle.proto_lexicons,
            blind_maps=blind_solver_maps,
            compact_json=compact_json,
        )
        sidecar_result = write_blind_truth_sidecars(
            root_path,
            config=bundle.config,
            blind_cldf_result=blind_cldf_result,
            proto_lexicons=bundle.proto_lexicons,
            branch_rules=bundle.branch_rules,
            events=bundle.events,
            derivation_traces=bundle.derivation_traces,
            paradigms=bundle.paradigms,
            rule_extensions=bundle.rule_extensions,
            typology_tail_events=bundle.typology_tail_events,
            oracle=bundle.oracle,
            full_phoneme_classes=bundle.phoneme_classes,
            include_config_snapshot=include_config_snapshot,
            created_utc=created_utc,
            compact=compact_json,
        )
        cldf_compat = CLDFExportResult(
            bundle_root=root_path,
            cldf_dir=blind_cldf_result.solver_cldf_dir,
            metadata_path=blind_cldf_result.solver_metadata_path,
            cldf_files=blind_cldf_result.cldf_files,
            tree_path=blind_cldf_result.truth_tree_path,
            tree_dataset_scoped_path=blind_cldf_result.truth_tree_path,
            dataset_sha256=blind_cldf_result.dataset_sha256,
            num_languages=blind_cldf_result.num_languages,
            num_concepts=blind_cldf_result.num_concepts,
            num_forms=blind_cldf_result.num_forms,
            num_cognate_rows=blind_cldf_result.num_cognate_rows,
            num_paradigm_rows=blind_cldf_result.num_paradigm_rows,
            has_paradigms_table=blind_cldf_result.has_paradigms_table,
            blind_mode=True,
            blind_cognateset_map=dict(blind_cldf_result.blind_cognateset_map),
            blind_form_id_map=dict(blind_cldf_result.blind_form_id_map),
            blind_leaf_id_map=dict(blind_cldf_result.blind_leaf_id_map),
            leaf_stress_transcribed=dict(blind_cldf_result.leaf_stress_transcribed),
        )
        zero_leakage_report = verify_zero_leakage_bundle(root_path, raise_on_error=False)
        validation_report = validate_bundle(root_path)
        return ExportedBundleResult(
            bundle_root=root_path,
            cldf_result=cldf_compat,
            sidecar_result=sidecar_result,
            workbench_result=None,
            validation_report=validation_report,
            blind_leaf_bundle=True,
            blind_cldf_result=blind_cldf_result,
            zero_leakage_report=zero_leakage_report,
        )
    blind_mode = not (use_debug_glosses or expose_loans_in_cldf or include_config_snapshot)
    blind_maps: BlindExportMaps | None = (
        build_blind_export_maps(
            family_id=bundle.config.family_id,
            leaf_forms=bundle.leaf_forms,
            loan_cognacy_mode=bundle.config.borrowing.loan_cognacy_mode,
            leaf_paradigms=bundle.leaf_paradigms if use_paradigms else (),
            proto_lexicons=bundle.proto_lexicons,
            cognate_overrides=bundle.cognate_overrides or None,
        )
        if blind_mode
        else None
    )

    cldf_result = write_cldf_wordlist(
        root_path,
        config=bundle.config,
        phylogeny=bundle.phylogeny,
        leaf_forms=bundle.leaf_forms,
        concept_glosses=bundle.concept_glosses or None,
        leaf_paradigms=bundle.leaf_paradigms,
        cognate_overrides=bundle.cognate_overrides or None,
        blind_mode=blind_mode,
        debug_glosses=use_debug_glosses,
        expose_loans_in_cldf=expose_loans_in_cldf,
        export_paradigms=use_paradigms,
        branch_lengths=bundle.geography.effective_branch_lengths("phon"),
        proto_lexicons=bundle.proto_lexicons,
        blind_maps=blind_maps,
        compact_json=compact_json,
    )

    workbench_result: WorkbenchPayloadResult | None = None
    if use_wb:
        workbench_result = write_workbench_payload(
            root_path,
            config=bundle.config,
            phylogeny=bundle.phylogeny,
            leaf_forms=bundle.leaf_forms,
            proto_lexicons=bundle.proto_lexicons,
            concept_glosses=bundle.concept_glosses or None,
            cognate_overrides=bundle.cognate_overrides or None,
            blind_mode=blind_mode,
            debug_glosses=use_debug_glosses,
            expose_loans_in_cldf=expose_loans_in_cldf,
            include_config_snapshot=include_config_snapshot,
            adapter_regime=adapter_regime,
            adapter_view=adapter_view,
            branch_lengths=bundle.geography.effective_branch_lengths("phon"),
            blind_maps=blind_maps,
            leaf_stress_transcribed=cldf_result.leaf_stress_transcribed,
            compact=compact_json,
        )

    sidecar_result = write_sidecar_bundle(
        root_path,
        config=bundle.config,
        cldf_result=cldf_result,
        proto_lexicons=bundle.proto_lexicons,
        branch_rules=bundle.branch_rules,
        events=bundle.events,
        derivation_traces=bundle.derivation_traces,
        paradigms=bundle.paradigms,
        rule_extensions=bundle.rule_extensions,
        typology_tail_events=bundle.typology_tail_events,
        oracle=bundle.oracle,
        phoneme_classes=bundle.phoneme_classes,
        has_workbench_payload=(workbench_result is not None),
        export_schemas=export_schemas,
        blind_mode=blind_mode,
        include_config_snapshot=include_config_snapshot,
        created_utc=created_utc,
        compact=compact_json,
    )

    validation_report = validate_bundle(root_path)
    return ExportedBundleResult(
        bundle_root=root_path,
        cldf_result=cldf_result,
        sidecar_result=sidecar_result,
        workbench_result=workbench_result,
        validation_report=validation_report,
    )


def export_simulation_bundle(
    bundle: SimulationBundleData,
    output_dir: Path | str,
    **kwargs: Any,
) -> ExportedBundleResult:
    """Export ``bundle`` to ``Path(output_dir) / bundle.config.family_id`` and validate strictly."""
    bundle_root = Path(output_dir) / bundle.config.family_id
    result = write_bundle_to_dir(bundle, bundle_root, **kwargs)
    if not result.validation_report.ok:
        err_summary = "; ".join(result.validation_report.errors)
        raise ValueError(
            f"Exported SynthPhylo bundle at {bundle_root} failed validation: {err_summary}"
        )
    return result


__all__ = [
    "ExportedBundleResult",
    "SimulationBundleData",
    "export_simulation_bundle",
    "simulate_family",
    "write_bundle_to_dir",
]
