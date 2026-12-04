"""Chronological time-sliced simulation engine and bundle exporter for SynthPhylo.

Orchestrates all Wave C1 subsystems under strict Common-Random-Numbers (CRN)
isolation via ``SeedHierarchy``:

- **Track A (Vertical Spine):** Pure vertical evolution (``tree``, ``geography``,
  ``phonology``, ``proto_lexicon``, ``sound_change``, ``prosody``, ``morphology``,
  ``lexical_replacement``) producing a deterministic chronological vertical event
  schedule that is 100% bit-for-bit invariant to toggling ``borrowing.enabled`` or
  ``noise.level``.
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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from conlang_cognate_generation.export.cldf_writer import (
    BlindExportMaps,
    CLDFExportResult,
    build_blind_export_maps,
    write_cldf_wordlist,
)
from conlang_cognate_generation.export.sidecar_writer import (
    SidecarExportResult,
    build_proto_form_truth,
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
    sample_branch_borrowing_baseline,
    simulate_time_slice_borrowing,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
    apply_sporadic_branch_mutation,
    should_skip_rule_diffusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    trigger_lexical_replacement,
)
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
    apply_reduplication,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmTemplateSet,
    apply_analogical_leveling,
    apply_citation_cell_shift,
    initialize_paradigms,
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
from conlang_cognate_generation.phonology.prosody import (
    apply_tone_contour_drift,
    build_stage1_tone_map,
    build_stage2_tone_map,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    sample_family_rule_propensities,
    sample_next_sound_rule,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    sonority_rank,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    MorphologyProfile,
    NoiseLevel,
    RuleFamily,
)
from conlang_cognate_generation.schemas.config import SimulationConfig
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
    SimulationEventTruth,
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
_MAX_RULES_PER_BRANCH = 18
_GLOBAL_SLICE_DT_KY = 0.4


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


@dataclass(frozen=True)
class ExportedBundleResult:
    """Paths and validation summary for an exported SynthPhylo bundle directory."""

    bundle_root: Path
    cldf_result: CLDFExportResult
    sidecar_result: SidecarExportResult
    workbench_result: WorkbenchPayloadResult | None
    validation_report: BundleValidationReport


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
        "clade_affixation",
        "reduplication",
        "boundary_fusion",
        "analogical_leveling",
        "citation_shift",
        "lexical_replacement",
    ]
    rule: ExecutableSoundRule | None = None
    tone_map_snapshot: dict[str, str] | None = None
    post_inventory: PhonemeInventory | None = None
    # For tone drift replay:
    tone_drift_details: dict[str, str | int | float | bool | None] | None = None
    # For morphology replay:
    morph_subkey: str | None = None
    morph_dt_eff: float = 0.0
    # For lexical replacement replay (exact Track-A replaced core entries):
    replaced_entries: dict[str, LexemeEntry] | None = None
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


@dataclass
class _ActiveBranchState:
    """Mutable live lineage state advanced along the global chronological time grid."""

    edge: PhyloEdge
    core_lexicon: dict[str, LexemeEntry]
    inventory: PhonemeInventory
    templates: ParadigmTemplateSet
    action_cursor: int = 0
    step_cursor: int = 0


# ---------------------------------------------------------------------------
# Fast Utility Helpers
# ---------------------------------------------------------------------------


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


def _retag_word_form(
    form: WordForm,
    *,
    variety_id: str,
    form_id: str,
) -> WordForm:
    """Clone ``form`` onto a new ``(variety_id, form_id)`` preserving slots/morphs/tones/syllables."""
    return form.model_copy(
        update={
            "form_id": _cldf_frag(form_id),
            "variety_id": _cldf_frag(variety_id),
        }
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
            cform = _retag_word_form(cell.form, variety_id=vid, form_id=cell_fid)
            new_cells.append(cell.model_copy(update={"form": cform}))
            if cell.cell_id == par.citation_cell_id:
                cit_form = cform
        new_par = par.model_copy(
            update={
                "paradigm_id": f"PAR_{vid}_{cid}",
                "variety_id": vid,
                "cells": tuple(new_cells),
            }
        )
        assert cit_form is not None
        extra_syns = tuple(
            _retag_word_form(
                f,
                variety_id=vid,
                form_id=f"F_{vid}_{cid}_syn{idx}",
            )
            for idx, f in enumerate(entry.citation_forms[1:], start=1)
        )
        return entry.model_copy(
            update={
                "citation_forms": (cit_form,) + extra_syns,
                "paradigm": new_par,
            }
        )

    new_cits = tuple(
        _retag_word_form(
            f,
            variety_id=vid,
            form_id=f"F_{vid}_{cid}_{idx}",
        )
        for idx, f in enumerate(entry.citation_forms)
    )
    return entry.model_copy(update={"citation_forms": new_cits})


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
            cit_form: WordForm | None = None
            for cell in par.cells:
                fid = _mint(f"F_{vid}_{c_frag}_{_cldf_frag(cell.cell_id)}")
                cform = cell.form.model_copy(update={"form_id": fid, "variety_id": vid})
                new_cells.append(cell.model_copy(update={"form": cform}))
                if cell.cell_id == par.citation_cell_id:
                    cit_form = cform
            assert cit_form is not None
            new_par = par.model_copy(
                update={
                    "paradigm_id": _cldf_frag(f"PAR_{vid}_{c_frag}"),
                    "variety_id": vid,
                    "cells": tuple(new_cells),
                }
            )
            extra_syns: list[WordForm] = []
            for idx, syn in enumerate(entry.citation_forms[1:], start=1):
                sfid = _mint(f"F_{vid}_{c_frag}_syn{idx}")
                extra_syns.append(syn.model_copy(update={"form_id": sfid, "variety_id": vid}))
            out[cid] = entry.model_copy(
                update={
                    "citation_forms": (cit_form,) + tuple(extra_syns),
                    "paradigm": new_par,
                }
            )
        else:
            new_cits: list[WordForm] = []
            for idx, form in enumerate(entry.citation_forms):
                fid = _mint(f"F_{vid}_{c_frag}_{idx}")
                new_cits.append(form.model_copy(update={"form_id": fid, "variety_id": vid}))
            out[cid] = entry.model_copy(update={"citation_forms": tuple(new_cits)})
    return out


def _refresh_inventory_from_lexicon(
    prev_inventory: PhonemeInventory,
    core_lexicon: Mapping[str, LexemeEntry],
    latent_pool: Mapping[str, LexemeEntry] | None = None,
    *,
    is_tonal: bool | None = None,
    tone_categories: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
) -> PhonemeInventory:
    """Update attested consonant/vowel sets after a rule while preserving tonal metadata."""
    cons: set[str] = set()
    vows: set[str] = set()
    for entry in core_lexicon.values():
        for form in entry.citation_forms:
            for slot in form.slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                if _fast_fv(sym)["syllabic"] == "+":
                    vows.add(sym)
                else:
                    cons.add(sym)
        if entry.paradigm is not None:
            cit_cid = entry.paradigm.citation_cell_id
            for cell in entry.paradigm.cells:
                if cell.cell_id == cit_cid:
                    continue
                for slot in cell.form.slots:
                    sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                    if _fast_fv(sym)["syllabic"] == "+":
                        vows.add(sym)
                    else:
                        cons.add(sym)
    if latent_pool is not None:
        for entry in latent_pool.values():
            for slot in entry.citation_forms[0].slots:
                sym = slot.symbol if slot.symbol in BIPA_INVENTORY else canonicalize_bipa_token(slot.symbol)
                if _fast_fv(sym)["syllabic"] == "+":
                    vows.add(sym)
                else:
                    cons.add(sym)
    if not cons:
        cons = set(prev_inventory.consonants)
    if not vows:
        vows = set(prev_inventory.vowels)
    return PhonemeInventory(
        consonants=tuple(sorted(cons)),
        vowels=tuple(sorted(vows)),
        is_tonal=prev_inventory.is_tonal if is_tonal is None else is_tonal,
        tone_categories=(
            prev_inventory.tone_categories if tone_categories is None else tuple(tone_categories)
        ),
        tone_realization_map=(
            dict(prev_inventory.tone_realization_map)
            if tone_realization_map is None
            else dict(tone_realization_map)
        ),
    )


_SUBST_RESOLVE_CACHE: dict[tuple[str, tuple[tuple[str, str], ...], bool], str | None] = {}
_SIM_DEVOICE_CACHE: dict[tuple[str, bool], str | None] = {}
_SIM_CHAO_TARGETS_CACHE: dict[tuple[str, int], tuple[str, ...]] = {}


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


def _clone_slot_symbol_sim(slot: SegSlot, symbol: str) -> SegSlot:
    return SegSlot.model_construct(
        slot_id=slot.slot_id,
        symbol=symbol,
        morph_id=slot.morph_id,
        origin_etymon_id=slot.origin_etymon_id,
        is_borrowed=slot.is_borrowed,
        features=slot.features,
    )


def _clone_form_sim(
    form: WordForm,
    *,
    slots: tuple[SegSlot, ...] | None = None,
    tones: tuple[ToneAuto, ...] | None = None,
    syllables: tuple[Any, ...] | None = None,
) -> WordForm:
    return WordForm.model_construct(
        form_id=form.form_id,
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=form.slots if slots is None else slots,
        boundaries=form.boundaries,
        morphs=form.morphs,
        tones=form.tones if tones is None else tones,
        syllables=form.syllables if syllables is None else syllables,
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
    )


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


def _fast_apply_registrogenesis_sim(
    form: WordForm,
    *,
    aspirate_devoiced: bool,
    tone_map: Mapping[str, str],
    prosody_cfg: Any,
    grammar: SyllabificationGrammar,
    branch_id: str,
    event_id: str,
    record_edges: bool,
    edge_offset: int = 0,
) -> tuple[WordForm, list[DerivationEdge], bool]:
    """Fast onset-registrogenesis path avoiding redundant double ``syllabify_word`` calls."""
    from conlang_cognate_generation.phonology.features import apply_feature_delta
    from conlang_cognate_generation.phonology.prosody import DEFAULT_STAGE2_CHAO

    syllabified = (
        form
        if form.syllables
        else syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    )
    slot_by_id = {s.slot_id: s for s in syllabified.slots}
    existing_by_nuc = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids = {t.tone_id for t in syllabified.tones}
    max_t = prosody_cfg.max_targets_per_tbu

    updated_slot_symbols: dict[str, str] = {}
    new_tones: list[ToneAuto] = []
    edges: list[DerivationEdge] = []
    changed = False

    for syl in syllabified.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        existing = existing_by_nuc.get(nuc_id)
        base_cat = existing.tone_category if (existing is not None and existing.tone_category) else "A"
        clean_base = base_cat[:-1] if (len(base_cat) >= 2 and base_cat[-1] in ("1", "2")) else base_cat

        onset_slot = slot_by_id[syl.onset_slot_ids[0]] if syl.onset_slot_ids else None
        is_voiced_obstruent = False
        is_low_register = False
        if onset_slot is not None:
            fv = _fast_fv(onset_slot.symbol)
            if fv["sonorant"] == "-" and fv["voice"] == "+":
                is_voiced_obstruent = True
                is_low_register = True
            elif fv["sonorant"] == "+" and fv["voice"] == "+":
                is_low_register = True

        new_cat = f"{clean_base}{'2' if is_low_register else '1'}"
        chao = tone_map.get(new_cat)
        if chao is None:
            fallback = DEFAULT_STAGE2_CHAO.get(new_cat, "²¹" if is_low_register else "⁵⁵")
            chao = fallback[0] if max_t == 1 else fallback
        tkey = (chao, max_t)
        targets = _SIM_CHAO_TARGETS_CACHE.get(tkey)
        if targets is None:
            targets = chao_to_targets(chao, max_targets=max_t)
            _SIM_CHAO_TARGETS_CACHE[tkey] = targets

        if existing is not None:
            tone_id = existing.tone_id
        else:
            tone_id = f"t_{nuc_id}"
            suffix = 1
            while tone_id in used_tone_ids:
                tone_id = f"t_{nuc_id}_{suffix}"
                suffix += 1
            used_tone_ids.add(tone_id)
            changed = True

        if (
            existing is not None
            and existing.tone_category == new_cat
            and existing.surface_chao == chao
            and existing.targets == targets
        ):
            new_tones.append(existing)
        else:
            changed = True
            new_tones.append(
                ToneAuto.model_construct(
                    tone_id=tone_id,
                    targets=targets,  # type: ignore[arg-type]
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=chao,
                    tone_category=new_cat,
                )
            )

        if is_voiced_obstruent and onset_slot is not None:
            dkey = (onset_slot.symbol, aspirate_devoiced)
            if dkey in _SIM_DEVOICE_CACHE:
                devoiced = _SIM_DEVOICE_CACHE[dkey]
            else:
                delta: dict[str, Any] = {"voice": "-"}
                if aspirate_devoiced:
                    delta["spread_glottis"] = "+"
                devoiced = apply_feature_delta(onset_slot.symbol, delta, allow_nearest_fallback=False)
                if devoiced is None:
                    devoiced = apply_feature_delta(
                        onset_slot.symbol, {"voice": "-"}, allow_nearest_fallback=True
                    )
                _SIM_DEVOICE_CACHE[dkey] = devoiced
            if record_edges:
                edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_e{edge_offset + len(edges):04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.TRANSPHON,
                        source_form_id=form.form_id,
                        target_form_id=form.form_id,
                        source_slot_ids=(onset_slot.slot_id,),
                        target_slot_ids=(nuc_id,),
                        source_tone_ids=(existing.tone_id,) if existing is not None else (),
                        target_tone_ids=(tone_id,),
                        note=f"voiced onset {onset_slot.symbol} -> register {new_cat} ({chao})",
                    )
                )
            if devoiced is not None and devoiced != onset_slot.symbol:
                updated_slot_symbols[onset_slot.slot_id] = devoiced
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
                            source_slot_ids=(onset_slot.slot_id,),
                            target_slot_ids=(onset_slot.slot_id,),
                            note=f"onset devoicing {onset_slot.symbol} > {devoiced}",
                        )
                    )

    if not changed:
        return syllabified, edges, False
    new_slots = (
        tuple(
            _clone_slot_symbol_sim(s, updated_slot_symbols[s.slot_id])
            if s.slot_id in updated_slot_symbols
            else s
            for s in syllabified.slots
        )
        if updated_slot_symbols
        else syllabified.slots
    )
    updated = _clone_form_sim(syllabified, slots=new_slots, tones=tuple(new_tones))
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
    return updated, edges, True


def _precompile_substitute_rule_for_lexicon(
    rule: ExecutableSoundRule,
    lexicon: Mapping[str, LexemeEntry],
) -> ExecutableSoundRule:
    """Pre-resolve ``feature_delta`` mappings once for attested segments in ``lexicon``."""
    if rule.operation is not RuleOperation.SUBSTITUTE or not rule.feature_delta:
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
        description=rule.description,
    )


def _apply_rule_to_lexicon(
    lexicon: Mapping[str, LexemeEntry],
    rule: ExecutableSoundRule,
    *,
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    tone_map: dict[str, str],
    branch_id: str,
    event_id: str,
    concept_profiles: Mapping[str, ConceptProfile] | None = None,
    diffusion_rng: np.random.Generator | None = None,
    diffusion_rate_scale: float = 1.0,
    evolve_paradigms: bool = True,
    record_edges: bool = True,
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
    # Safe post-syllabify skip for 1-to-1 SUBSTITUTE rules whose outputs preserve syllabicity and vowel length.
    can_skip_post_syl = False
    preserves_sonority_and_medial = False
    if rule.operation is RuleOperation.SUBSTITUTE and rule.explicit_mapping:
        can_skip_post_syl = all(
            _fast_fv(src)["syllabic"] == _fast_fv(dst)["syllabic"]
            and _fast_fv(src)["long"] == _fast_fv(dst)["long"]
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
    if diffusion_rng is not None and diffusion_rate_scale < 1.0 and noise_cfg.level is not NoiseLevel.STERILE:
        scaled_rate = max(0.0, float(noise_cfg.lexical_diffusion_exception_rate) * diffusion_rate_scale)
        eff_noise_cfg = noise_cfg.model_copy(update={"lexical_diffusion_exception_rate": scaled_rate})
    else:
        eff_noise_cfg = noise_cfg

    use_fast_subst = (
        rule.operation is RuleOperation.SUBSTITUTE
        and bool(rule.explicit_mapping)
        and rule.syllable_position not in ("onset", "nucleus", "coda", "stressed", "unstressed")
    )
    use_fast_reg = rule.operation is RuleOperation.REGISTROGENESIS_ONSET
    is_tono_rule = rule.operation in (
        RuleOperation.TONOGENESIS_CODA,
        RuleOperation.REGISTROGENESIS_ONSET,
    )

    def _apply_one(
        form: WordForm,
        *,
        allow_skip: bool,
        gamma: float,
    ) -> tuple[WordForm, bool, bool]:
        nonlocal noise_edge_idx, rule_edge_idx
        if not _rule_could_apply(rule, form):
            return form, False, False
        if use_fast_subst:
            new_form, edges, changed = _fast_apply_substitute_sim(
                form,
                rule,
                branch_id=branch_id,
                event_id=event_id,
                record_edges=record_edges,
                grammar=grammar,
                stress_system=config.prosody_tone.stress_system,
                edge_offset=rule_edge_idx,
            )
        elif use_fast_reg:
            new_form, edges, changed = _fast_apply_registrogenesis_sim(
                form,
                aspirate_devoiced=bool(rule.aspirate_devoiced),
                tone_map=tone_map,
                prosody_cfg=config.prosody_tone,
                grammar=grammar,
                branch_id=branch_id,
                event_id=event_id,
                record_edges=record_edges,
                edge_offset=rule_edge_idx,
            )
        else:
            new_form, edges, changed = apply_rule_to_form(
                form,
                rule,
                grammar=grammar,
                prosody_cfg=config.prosody_tone,
                tone_map=tone_map,
                branch_id=branch_id,
                event_id=event_id,
                _skip_pre_syllabify=bool(form.syllables),
                _skip_post_syllabify=(
                    can_skip_post_syl
                    and bool(form.syllables)
                    and (preserves_sonority_and_medial or not _has_adjacent_consonants(form.slots))
                ),
            )
        if not changed:
            return form, False, False
        if (
            allow_skip
            and not is_tono_rule
            and diffusion_rng is not None
            and should_skip_rule_diffusion(eff_noise_cfg, gamma, diffusion_rng)
        ):
            skipped_form = form.model_copy(update={"has_noise": True})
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
            return skipped_form, False, True
        # Track 1-to-1 symbol transitions for merger/split detection.
        if len(form.slots) == len(new_form.slots):
            for s_old, s_new in zip(form.slots, new_form.slots, strict=True):
                if s_old.symbol != s_new.symbol:
                    transitions.add((s_old.symbol, s_new.symbol))
        if record_edges and edges:
            if use_fast_subst or use_fast_reg:
                rule_edges.extend(edges)
                rule_edge_idx += len(edges)
            else:
                for edge in edges:
                    rule_edges.append(
                        edge.model_copy(update={"edge_id": f"{event_id}_e{rule_edge_idx:04d}"})
                    )
                    rule_edge_idx += 1
        return new_form, True, False

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        prof = concept_profiles.get(cid) if concept_profiles is not None else None
        gamma = prof.stability_gamma if prof is not None else 1.0
        entry_changed = False
        entry_skipped = False

        if evolve_paradigms and entry.paradigm is not None:
            par = entry.paradigm
            new_cells: list[ParadigmCell] = []
            new_cit_form: WordForm | None = None
            for cell in par.cells:
                is_cit = cell.cell_id == par.citation_cell_id
                cform, chg, skp = _apply_one(cell.form, allow_skip=is_cit, gamma=gamma)
                new_cells.append(cell.model_copy(update={"form": cform}) if (chg or skp) else cell)
                if is_cit:
                    new_cit_form = cform
                if chg:
                    entry_changed = True
                    affected_fids.append(cform.form_id)
                if skp:
                    entry_skipped = True
            assert new_cit_form is not None
            new_syns: list[WordForm] = []
            for syn in entry.citation_forms[1:]:
                sform, chg, skp = _apply_one(syn, allow_skip=True, gamma=gamma)
                new_syns.append(sform)
                if chg:
                    entry_changed = True
                    affected_fids.append(sform.form_id)
                if skp:
                    entry_skipped = True
            if entry_changed or entry_skipped:
                updated[cid] = entry.model_copy(
                    update={
                        "citation_forms": (new_cit_form,) + tuple(new_syns),
                        "paradigm": par.model_copy(update={"cells": tuple(new_cells)}),
                    }
                )
            else:
                updated[cid] = entry
        else:
            new_cits: list[WordForm] = []
            for form in entry.citation_forms:
                nform, chg, skp = _apply_one(form, allow_skip=True, gamma=gamma)
                new_cits.append(nform)
                if chg:
                    entry_changed = True
                    affected_fids.append(nform.form_id)
                if skp:
                    entry_skipped = True
            if entry_changed or entry_skipped:
                new_par = entry.paradigm
                if new_par is not None:
                    cit_form = new_cits[0]
                    new_par = new_par.model_copy(
                        update={
                            "cells": tuple(
                                cell.model_copy(update={"form": cit_form})
                                if cell.cell_id == new_par.citation_cell_id
                                else cell
                                for cell in new_par.cells
                            )
                        }
                    )
                updated[cid] = entry.model_copy(
                    update={"citation_forms": tuple(new_cits), "paradigm": new_par}
                )
            else:
                updated[cid] = entry

        if entry_changed:
            affected_cids.append(cid)
        if entry_skipped:
            skipped_cids.append(cid)

    return updated, rule_edges, noise_edges, affected_cids, affected_fids, skipped_cids, transitions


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
    record_edges: bool = True,
) -> tuple[dict[str, LexemeEntry], list[DerivationEdge], list[str], list[str]]:
    """Deterministically replay a Track-A tone contour drift or tone-box merger on any lexicon."""
    max_t = config.prosody_tone.max_targets_per_tbu
    stress = config.prosody_tone.stress_system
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
        if not changed:
            return form, False
        rebuilt = form.model_copy(update={"tones": tuple(new_tones)})
        if rebuilt.syllables:
            return rebuilt, True
        return syllabify_word(rebuilt, grammar=grammar, stress_system=stress), True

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
    record_truth: bool = True,
) -> tuple[
    dict[str, LexemeEntry],
    list[DerivationEdge],
    list[SimulationEventTruth],
    list[str],
]:
    """Apply ``apply_analogical_leveling`` with per-concept CRN-isolated RNG streams."""
    updated = dict(lexicon)
    edges: list[DerivationEdge] = []
    affected_cids: list[str] = []
    affected_fids: list[str] = []

    simplex_stubs_by_etymon: dict[str, tuple[str, LexemeEntry]] = {}
    for s_cid in sorted(lexicon):
        s_entry = lexicon[s_cid]
        cit_form = s_entry.citation_forms[0]
        stem_morphs = [
            m for m in cit_form.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        ]
        if len(stem_morphs) == 1:
            simplex_stubs_by_etymon[cit_form.etymon_id] = (
                s_cid,
                s_entry.model_copy(update={"paradigm": None}),
            )

    safe_branch = _cldf_frag(branch_id)
    event_id = f"EVT_ANALOGY_{safe_branch}_{step_order}"
    agg_edge_idx = 0

    for cid in sorted(lexicon):
        entry = lexicon[cid]
        has_multi_cell = entry.paradigm is not None and len(entry.paradigm.cells) >= 2
        cit_morphs = entry.citation_forms[0].morphs
        is_compound = (
            len([m for m in cit_morphs if m.role in (MorphRole.COMPOUND_STEM, MorphRole.ROOT)]) >= 2
        )
        if not has_multi_cell and not is_compound:
            continue

        sub_lex: dict[str, LexemeEntry] = {cid: entry}
        if is_compound:
            for m in cit_morphs:
                if m.role in (MorphRole.COMPOUND_STEM, MorphRole.ROOT):
                    stub_pair = simplex_stubs_by_etymon.get(m.etymon_id)
                    if stub_pair is not None and stub_pair[0] != cid:
                        sub_lex[stub_pair[0]] = stub_pair[1]

        rng_c = seeds.derive("morphology", branch_id, morph_subkey, cid)
        res = apply_analogical_leveling(
            sub_lex,
            concept_profiles,
            branch_id=branch_id,
            step_order=step_order,
            time_from_root_ky=time_from_root_ky,
            rng=rng_c,
            leveling_rate_per_ky=leveling_rate_per_ky,
            dt_effective_ky=dt_effective_ky,
            syllabify_fn=syllabify_fn,
        )
        if res.affected_concept_ids:
            updated[cid] = res.lexemes[cid]
            affected_cids.append(cid)
            if record_truth:
                for edge in res.edges:
                    edges.append(
                        edge.model_copy(
                            update={"edge_id": f"E_{safe_branch}_{step_order}_ANALOGY_{agg_edge_idx}"}
                        )
                    )
                    agg_edge_idx += 1
                for ev in res.events:
                    event_id = ev.event_id
                    affected_fids.extend(ev.affected_form_ids)

    events: list[SimulationEventTruth] = []
    if record_truth and affected_cids:
        events.append(
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="morphology",
                affected_concept_ids=tuple(affected_cids),
                affected_form_ids=tuple(affected_fids),
                details={
                    "operation": "analogical_leveling",
                    "strategy": "auto",
                    "leveled_concept_count": len(affected_cids),
                    "leveled_form_count": len(affected_fids),
                },
            )
        )
    return updated, edges, events, affected_cids


# ---------------------------------------------------------------------------
# Track A: Pure Vertical Spine Simulation (100% CRN-Invariant)
# ---------------------------------------------------------------------------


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
) -> tuple[
    dict[str, _TrackABranchRecord],
    dict[str, dict[str, LexemeEntry]],
    dict[str, PhonemeInventory],
]:
    """Run pure vertical evolution (zero borrowing, zero noise) top-down on the phylogeny."""
    stress = config.prosody_tone.stress_system

    def syllabify_fn(form: WordForm) -> WordForm:
        return syllabify_word(form, grammar=grammar, stress_system=stress)

    node_core: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_core}
    node_pool: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_pool}
    node_inv: dict[str, PhonemeInventory] = {phylogeny.root_id: root_inventory}
    branch_records: dict[str, _TrackABranchRecord] = {}

    for edge in phylogeny.preorder_edges():
        bid = edge.branch_id
        geo_b = geography.branch(bid)
        dt_phon = float(geo_b.effective_phon_length_ky)
        dt_lex = float(geo_b.effective_lex_length_ky)

        cur_core = _clone_lexicon_for_variety(node_core[edge.parent_id], variety_id=edge.child_id)
        cur_pool = _clone_lexicon_for_variety(node_pool[edge.parent_id], variety_id=edge.child_id)
        cur_inv = node_inv[edge.parent_id]

        # Independent CRN streams for this branch.
        rng_sc = seeds.branch_generator("sound_change", bid, subkey="rules")
        rng_pros = seeds.branch_generator("prosody", bid, subkey="tone_events")
        rng_morph_sched = seeds.branch_generator("morphology", bid, subkey="schedule")

        # 1. Schedule chronological event timestamps on [t_start_ky, t_end_ky].
        scheduled: list[tuple[float, int, str, dict[str, Any]]] = []
        seq_tie = 0

        # Sound-change rule slots.
        lam_rules = max(0.0, float(config.phonology.rule_rate_per_ky) * dt_phon)
        n_rules = min(_MAX_RULES_PER_BRANCH, int(rng_sc.poisson(lam_rules))) if lam_rules > 0.0 else 0
        if n_rules > 0:
            r_times = sorted(float(x) for x in rng_sc.uniform(edge.t_start_ky, edge.t_end_ky, size=n_rules))
            for rt in r_times:
                scheduled.append((rt, seq_tie, "sound_rule", {}))
                seq_tie += 1

        # Explicit prosody / tonogenesis / registrogenesis / contour drift slots.
        depth_ratio = edge.duration_ky / max(float(config.tree.root_depth_ky), 1e-6)
        if config.prosody_tone.tonogenesis_probability > 0.0:
            p_tono = 1.0 - (1.0 - min(0.999, float(config.prosody_tone.tonogenesis_probability))) ** depth_ratio
            if float(rng_pros.random()) < p_tono:
                t_tono = float(rng_pros.uniform(edge.t_start_ky, edge.t_end_ky))
                scheduled.append((t_tono, seq_tie, "coda_tonogenesis", {}))
                seq_tie += 1

        if config.prosody_tone.registrogenesis_probability > 0.0:
            p_reg = 1.0 - (1.0 - min(0.999, float(config.prosody_tone.registrogenesis_probability))) ** depth_ratio
            if float(rng_pros.random()) < p_reg:
                t_reg = float(rng_pros.uniform(edge.t_start_ky, edge.t_end_ky))
                scheduled.append((t_reg, seq_tie, "onset_registrogenesis", {}))
                seq_tie += 1

        if config.prosody_tone.tone_contour_drift_rate > 0.0:
            n_drift = min(4, int(rng_pros.poisson(float(config.prosody_tone.tone_contour_drift_rate) * dt_phon)))
            for dt_t in sorted(float(x) for x in rng_pros.uniform(edge.t_start_ky, edge.t_end_ky, size=n_drift)):
                scheduled.append((dt_t, seq_tie, "tone_drift", {}))
                seq_tie += 1

        # Morphological innovation slots.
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
            cnt = min(m_cap, int(rng_morph_sched.poisson(max(0.0, m_rate * edge.duration_ky)))) if m_rate > 0.0 else 0
            if cnt > 0:
                m_times = sorted(float(x) for x in rng_morph_sched.uniform(edge.t_start_ky, edge.t_end_ky, size=cnt))
                for idx_m, mt in enumerate(m_times):
                    scheduled.append((mt, seq_tie, m_kind, {"subkey": f"{m_kind}_{idx_m}"}))
                    seq_tie += 1

        # Lexical replacement checkpoints aligned to global time grid sub-intervals on this branch.
        branch_cuts = [edge.t_start_ky] + [
            t for t in time_grid if (edge.t_start_ky + _TIME_EPS) < t < (edge.t_end_ky - _TIME_EPS)
        ] + [edge.t_end_ky]
        for sub_idx in range(len(branch_cuts) - 1):
            t0, t1 = branch_cuts[sub_idx], branch_cuts[sub_idx + 1]
            dt_sub = t1 - t0
            if dt_sub > _TIME_EPS:
                t_mid = 0.5 * (t0 + t1)
                scheduled.append(
                    (t_mid, seq_tie, "lexical_replacement", {"sub_idx": sub_idx, "dt_sub": dt_sub})
                )
                seq_tie += 1

        scheduled.sort(key=lambda item: (item[0], item[1]))

        # 2. Execute scheduled vertical events chronologically on this branch.
        actions: list[_RecordedVerticalAction] = []
        exec_rules: list[ExecutableSoundRule] = []
        rule_truths: list[ChronologicalRuleTruth] = []
        all_edges: list[DerivationEdge] = []
        all_events: list[SimulationEventTruth] = []

        prev_rule_family: RuleFamily | None = None
        rule_counter = 0
        step_order = 0
        safe_bid = _cldf_frag(bid)

        def _execute_and_record_sound_rule(
            rule: ExecutableSoundRule,
            t_ev: float,
            active_tone_map: dict[str, str],
            *,
            new_tone_cats: tuple[str, ...] | None = None,
            force_tonal: bool | None = None,
        ) -> None:
            nonlocal cur_core, cur_pool, cur_inv, step_order, rule_counter, prev_rule_family
            pre_segments = cur_inv.segment_set
            ev_id = f"EVT_SC_{safe_bid}_{step_order:04d}"

            new_core, c_edges, _, aff_cids, aff_fids, _, c_trans = _apply_rule_to_lexicon(
                cur_core,
                rule,
                config=config,
                grammar=grammar,
                tone_map=active_tone_map,
                branch_id=bid,
                event_id=ev_id,
                evolve_paradigms=True,
            )
            new_pool, _, _, _, _, _, _ = _apply_rule_to_lexicon(
                cur_pool,
                rule,
                config=config,
                grammar=grammar,
                tone_map=active_tone_map,
                branch_id=bid,
                event_id=f"{ev_id}_pool",
                evolve_paradigms=False,
            )
            cur_core = new_core
            cur_pool = new_pool

            is_tono_rule = rule.operation in (
                RuleOperation.TONOGENESIS_CODA,
                RuleOperation.REGISTROGENESIS_ONSET,
            )
            cur_inv = _refresh_inventory_from_lexicon(
                cur_inv,
                cur_core,
                cur_pool,
                is_tonal=(True if is_tono_rule else force_tonal),
                tone_categories=new_tone_cats,
                tone_realization_map=active_tone_map if (is_tono_rule or cur_inv.is_tonal) else cur_inv.tone_realization_map,
            )

            # Detect merger / split metadata for ChronologicalRuleTruth.
            dsts = {dst for _, dst in c_trans}
            srcs = {src for src, _ in c_trans}
            lost_segments = pre_segments - cur_inv.segment_set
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
                or rule.syllable_position != "any"
            )
            caused_split = (
                is_conditioned
                and any(dst not in pre_segments for dst in dsts)
            ) or (rule.operation is RuleOperation.SPLIT and len(aff_cids) > 0)

            r_truth = to_chronological_rule_truth(
                rule,
                branch_id=bid,
                step_order=step_order,
                time_from_root_ky=t_ev,
                affected_form_count=len(aff_fids),
                caused_merger=caused_merger,
                caused_split=caused_split,
                caused_tonogenesis=is_tono_rule,
                inventory_segments=pre_segments | cur_inv.segment_set,
            )

            ev_kind: Literal["sound_change", "tonogenesis"] = "tonogenesis" if is_tono_rule else "sound_change"
            ev_details: dict[str, str | int | float | bool | None] = {
                "operation": rule.operation.value,
                "rule_family": rule.rule_family.value,
                "dsl_projection": r_truth.dsl_projection,
                "caused_merger": caused_merger,
                "caused_split": caused_split,
                "affected_form_count": len(aff_fids),
            }
            all_edges.extend(c_edges)
            all_events.append(
                SimulationEventTruth(
                    event_id=ev_id,
                    branch_id=bid,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    event_kind=ev_kind,
                    rule_id=rule.rule_id,
                    affected_concept_ids=tuple(aff_cids),
                    affected_form_ids=tuple(aff_fids),
                    details=ev_details,
                )
            )
            exec_rules.append(rule)
            rule_truths.append(r_truth)
            actions.append(
                _RecordedVerticalAction(
                    time_ky=t_ev,
                    step_order=step_order,
                    kind="sound_rule",
                    rule=rule,
                    tone_map_snapshot=dict(active_tone_map),
                    post_inventory=cur_inv,
                    rule_truth=r_truth,
                    rule_event_details=ev_details,
                )
            )
            prev_rule_family = rule.rule_family
            rule_counter += 1
            step_order += 1

        for t_ev, _, ev_type, payload in scheduled:
            if ev_type == "sound_rule":
                core_forms_sample = tuple(entry.citation_forms[0] for entry in cur_core.values())
                sampled_rules = sample_next_sound_rule(
                    cur_inv,
                    core_forms_sample,
                    family_propensities,
                    config,
                    priors,
                    rng_sc,
                    prev_rule_family=prev_rule_family,
                    rule_index=rule_counter,
                    branch_id=safe_bid,
                    grammar=grammar,
                )
                for r_idx_sub, rule in enumerate(sampled_rules):
                    t_sub = min(edge.t_end_ky - 1e-8, t_ev + r_idx_sub * 1e-6)
                    if rule.operation is RuleOperation.TONOGENESIS_CODA:
                        tmap = dict(cur_inv.tone_realization_map)
                        for k_c, v_c in build_stage1_tone_map(config.prosody_tone, priors=priors, rng=rng_pros).items():
                            tmap.setdefault(k_c, v_c)
                        new_cats = tuple(dict.fromkeys(("A", "B", "C", "D") + cur_inv.tone_categories))
                        _execute_and_record_sound_rule(rule, t_sub, tmap, new_tone_cats=new_cats, force_tonal=True)
                    elif rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
                        base_cats = list(dict.fromkeys(
                            (c[:-1] if len(c) >= 2 and c[-1] in ("1", "2") else c)
                            for c in cur_inv.tone_categories
                        )) or ["A"]
                        split_map = build_stage2_tone_map(base_cats, config.prosody_tone, priors=priors, rng=rng_pros)
                        tmap = dict(cur_inv.tone_realization_map)
                        tmap.update(split_map)
                        _execute_and_record_sound_rule(
                            rule, t_sub, tmap, new_tone_cats=tuple(split_map.keys()), force_tonal=True
                        )
                    else:
                        _execute_and_record_sound_rule(rule, t_sub, cur_inv.copy_tone_map())

            elif ev_type == "coda_tonogenesis":
                if not cur_inv.is_tonal and cur_inv.has_laryngeal_codas:
                    tmap = dict(cur_inv.tone_realization_map)
                    for k_c, v_c in build_stage1_tone_map(config.prosody_tone, priors=priors, rng=rng_pros).items():
                        tmap.setdefault(k_c, v_c)
                    rule = ExecutableSoundRule(
                        rule_id=f"R_{safe_bid}_{rule_counter:04d}_tono",
                        rule_family=RuleFamily.PROSODY_TONOGENESIS,
                        operation=RuleOperation.TONOGENESIS_CODA,
                        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
                        syllable_position="coda",
                        description="Stage-1 Haudricourt coda laryngeal tonogenesis",
                    )
                    new_cats = tuple(dict.fromkeys(("A", "B", "C", "D") + cur_inv.tone_categories))
                    _execute_and_record_sound_rule(rule, t_ev, tmap, new_tone_cats=new_cats, force_tonal=True)

            elif ev_type == "onset_registrogenesis":
                if cur_inv.has_voiced_stops:
                    asp = bool(rng_pros.random() < 0.35)
                    base_cats = list(dict.fromkeys(
                        (c[:-1] if len(c) >= 2 and c[-1] in ("1", "2") else c)
                        for c in cur_inv.tone_categories
                    )) or ["A"]
                    split_map = build_stage2_tone_map(base_cats, config.prosody_tone, priors=priors, rng=rng_pros)
                    tmap = dict(cur_inv.tone_realization_map)
                    tmap.update(split_map)
                    rule = ExecutableSoundRule(
                        rule_id=f"R_{safe_bid}_{rule_counter:04d}_reg",
                        rule_family=RuleFamily.PROSODY_TONOGENESIS,
                        operation=RuleOperation.REGISTROGENESIS_ONSET,
                        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
                        feature_delta={"voice": "-", "spread_glottis": "+"} if asp else {"voice": "-"},
                        syllable_position="onset",
                        aspirate_devoiced=asp,
                        description="Stage-2 Gedney onset voicing register split",
                    )
                    _execute_and_record_sound_rule(
                        rule, t_ev, tmap, new_tone_cats=tuple(split_map.keys()), force_tonal=True
                    )

            elif ev_type == "tone_drift":
                if cur_inv.is_tonal and cur_inv.tone_categories:
                    ev_id = f"EVT_TDRIFT_{safe_bid}_{step_order:04d}"
                    sample_forms = tuple(e.citation_forms[0] for e in cur_core.values())
                    td_res = apply_tone_contour_drift(
                        sample_forms,
                        cur_inv,
                        config.prosody_tone,
                        priors=priors,
                        rng=rng_pros,
                        grammar=grammar,
                        branch_id=bid,
                        event_id=ev_id,
                    )
                    if not td_res.details.get("skipped"):
                        merged_from = td_res.details.get("merged_from")
                        merged_into = td_res.details.get("merged_into")
                        new_tmap = dict(td_res.inventory.tone_realization_map)
                        cur_core, td_edges, aff_cids, aff_fids = _apply_tone_drift_map_to_lexicon(
                            cur_core,
                            tone_map=new_tmap,
                            merged_from=str(merged_from) if merged_from is not None else None,
                            merged_into=str(merged_into) if merged_into is not None else None,
                            config=config,
                            grammar=grammar,
                            branch_id=bid,
                            event_id=ev_id,
                        )
                        cur_pool, _, _, _ = _apply_tone_drift_map_to_lexicon(
                            cur_pool,
                            tone_map=new_tmap,
                            merged_from=str(merged_from) if merged_from is not None else None,
                            merged_into=str(merged_into) if merged_into is not None else None,
                            config=config,
                            grammar=grammar,
                            branch_id=bid,
                            event_id=f"{ev_id}_pool",
                        )
                        cur_inv = cur_inv.with_tonal_state(
                            is_tonal=True,
                            tone_categories=td_res.inventory.tone_categories,
                            tone_realization_map=new_tmap,
                        )
                        all_edges.extend(td_edges)
                        all_events.append(
                            SimulationEventTruth(
                                event_id=ev_id,
                                branch_id=bid,
                                step_order=step_order,
                                time_from_root_ky=t_ev,
                                event_kind="tone_drift",
                                affected_concept_ids=tuple(aff_cids),
                                affected_form_ids=tuple(aff_fids),
                                details=dict(td_res.details),
                            )
                        )
                        actions.append(
                            _RecordedVerticalAction(
                                time_ky=t_ev,
                                step_order=step_order,
                                kind="tone_drift",
                                tone_map_snapshot=new_tmap,
                                post_inventory=cur_inv,
                                tone_drift_details=dict(td_res.details),
                            )
                        )
                        step_order += 1

            elif ev_type == "clade_affixation":
                subkey = str(payload["subkey"])
                rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
                t_targets = _build_tone_targets_map(
                    cur_inv.tone_realization_map, config.prosody_tone.max_targets_per_tbu
                )
                res = apply_clade_affixation(
                    cur_core,
                    concept_profiles,
                    cur_inv.consonants,
                    cur_inv.vowels,
                    branch_id=bid,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    rng=rng_m,
                    priors=priors,
                    tone_realization_map=cur_inv.tone_realization_map or None,
                    tone_targets_map=t_targets,
                    syllabify_fn=syllabify_fn,
                )
                if res.affected_concept_ids:
                    cur_core = dict(res.lexemes)
                    all_edges.extend(res.edges)
                    all_events.extend(res.events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="clade_affixation",
                            post_inventory=cur_inv,
                            morph_subkey=subkey,
                        )
                    )
                    step_order += 1

            elif ev_type == "reduplication":
                subkey = str(payload["subkey"])
                rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
                res = apply_reduplication(
                    cur_core,
                    branch_id=bid,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    rng=rng_m,
                    syllabify_fn=syllabify_fn,
                )
                if res.affected_concept_ids:
                    cur_core = dict(res.lexemes)
                    all_edges.extend(res.edges)
                    all_events.extend(res.events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="reduplication",
                            post_inventory=cur_inv,
                            morph_subkey=subkey,
                        )
                    )
                    step_order += 1

            elif ev_type == "boundary_fusion":
                subkey = str(payload["subkey"])
                rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
                res = apply_boundary_fusion(
                    cur_core,
                    branch_id=bid,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    rng=rng_m,
                    fusion_probability=0.35,
                    syllabify_fn=syllabify_fn,
                )
                if res.affected_concept_ids:
                    cur_core = dict(res.lexemes)
                    all_edges.extend(res.edges)
                    all_events.extend(res.events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="boundary_fusion",
                            post_inventory=cur_inv,
                            morph_subkey=subkey,
                        )
                    )
                    step_order += 1

            elif ev_type == "analogical_leveling":
                subkey = str(payload["subkey"])
                dt_eff = max(0.25, dt_phon)
                new_core, lvl_edges, lvl_events, lvl_cids = _apply_analogical_leveling_isolated(
                    cur_core,
                    concept_profiles,
                    seeds=seeds,
                    branch_id=bid,
                    morph_subkey=subkey,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    leveling_rate_per_ky=float(config.morphology.analogical_leveling_rate_per_ky),
                    dt_effective_ky=dt_eff,
                    syllabify_fn=syllabify_fn,
                    record_truth=True,
                )
                if lvl_cids:
                    cur_core = new_core
                    all_edges.extend(lvl_edges)
                    all_events.extend(lvl_events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="analogical_leveling",
                            post_inventory=cur_inv,
                            morph_subkey=subkey,
                            morph_dt_eff=dt_eff,
                        )
                    )
                    step_order += 1

            elif ev_type == "citation_shift":
                subkey = str(payload["subkey"])
                rng_m = seeds.branch_generator("morphology", bid, subkey=subkey)
                res = apply_citation_cell_shift(
                    cur_core,
                    branch_id=bid,
                    step_order=step_order,
                    time_from_root_ky=t_ev,
                    rng=rng_m,
                    subset_fraction=0.45,
                    syllabify_fn=syllabify_fn,
                )
                if res.affected_concept_ids:
                    cur_core = dict(res.lexemes)
                    all_edges.extend(res.edges)
                    all_events.extend(res.events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="citation_shift",
                            post_inventory=cur_inv,
                            morph_subkey=subkey,
                        )
                    )
                    step_order += 1

            elif ev_type == "lexical_replacement":
                sub_idx = int(payload["sub_idx"])
                dt_sub = float(payload["dt_sub"])
                rng_lr = seeds.branch_generator("lexical_replacement", bid, subkey=f"slice_{sub_idx}")
                t_targets = _build_tone_targets_map(
                    cur_inv.tone_realization_map, config.prosody_tone.max_targets_per_tbu
                )
                lr_res = trigger_lexical_replacement(
                    cur_core,
                    cur_pool,
                    concept_profiles,
                    cur_inv.consonants,
                    cur_inv.vowels,
                    variety_id=edge.child_id,
                    branch_id=bid,
                    step_order_start=step_order,
                    time_from_root_ky=t_ev,
                    dt_ky=dt_sub,
                    r_lex_branch=float(geo_b.r_lex),
                    lexicon_config=config.lexicon,
                    rng=rng_lr,
                    priors=priors,
                    paradigm_templates=root_templates,
                    tone_realization_map=cur_inv.tone_realization_map or None,
                    tone_targets_map=t_targets,
                    erosion_compounding_threshold_segments=float(
                        config.phonology.erosion_compounding_threshold_segments
                    ),
                    syllabify_fn=syllabify_fn,
                )
                cur_core = dict(lr_res.core_lexicon)
                cur_pool = dict(lr_res.latent_pool)
                if lr_res.replaced_concept_ids:
                    replaced_map = {cid: cur_core[cid] for cid in lr_res.replaced_concept_ids}
                    all_edges.extend(lr_res.edges)
                    all_events.extend(lr_res.events)
                    actions.append(
                        _RecordedVerticalAction(
                            time_ky=t_ev,
                            step_order=step_order,
                            kind="lexical_replacement",
                            post_inventory=cur_inv,
                            replaced_entries=replaced_map,
                            replacement_edges=lr_res.edges,
                            replacement_events=lr_res.events,
                        )
                    )
                    step_order += len(lr_res.replaced_concept_ids)

        cur_core = _ensure_unique_form_ids_for_variety(cur_core, variety_id=edge.child_id)
        node_core[edge.child_id] = cur_core
        node_pool[edge.child_id] = cur_pool
        node_inv[edge.child_id] = cur_inv
        branch_records[bid] = _TrackABranchRecord(
            edge=edge,
            actions=tuple(actions),
            executable_rules=tuple(exec_rules),
            rule_truths=tuple(rule_truths),
            end_inventory=cur_inv,
            end_core_lexicon=cur_core,
            end_latent_pool=cur_pool,
            edges=tuple(all_edges),
            events=tuple(all_events),
        )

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
    record_truth: bool = True,
) -> tuple[
    dict[str, dict[str, LexemeEntry]],
    dict[str, PhonemeInventory],
    list[DerivationEdge],
    list[SimulationEventTruth],
    dict[tuple[str, str], tuple[str, bool]],
]:
    """Advance active lineages chronologically across ``time_grid`` with optional borrowing/noise."""
    stress = config.prosody_tone.stress_system

    def syllabify_fn(form: WordForm) -> WordForm:
        return syllabify_word(form, grammar=grammar, stress_system=stress)

    # Always evolve paradigms consistently across realized and counterfactual passes so
    # inventory refresh (S21), affixation, fusion, and leaf noise remain bit-identical.
    # Counterfactual passes (record_truth=False) still skip DerivationEdge, event, and
    # cognate-lumping overhead.

    # Scale per-rule lexical diffusion skip rate by expected rules per root-to-leaf path so
    # cumulative affected leaf word fraction stays calibrated to NoiseConfig.leaf_word_noise_rate.
    expected_rules_per_path = max(
        1.0, float(config.phonology.rule_rate_per_ky) * float(config.tree.root_depth_ky) * 0.25
    )
    diffusion_rate_scale = min(1.0, 1.0 / expected_rules_per_path)

    node_core: dict[str, dict[str, LexemeEntry]] = {phylogeny.root_id: root_core}
    node_inv: dict[str, PhonemeInventory] = {phylogeny.root_id: root_inventory}
    all_edges: list[DerivationEdge] = []
    all_events: list[SimulationEventTruth] = []

    # Pre-sample branch borrowing baselines (strictly from "borrowing" CRN stream).
    branch_b100: dict[str, float] = {}
    if enable_borrowing and config.borrowing.enabled:
        for edge in phylogeny.preorder_edges():
            branch_b100[edge.branch_id] = sample_branch_borrowing_baseline(
                config.borrowing, seeds, branch_id=edge.branch_id
            )

    active: dict[str, _ActiveBranchState] = {}

    def _spawn_children(parent_id: str) -> None:
        for child_edge in phylogeny.outgoing_edges(parent_id):
            bid = child_edge.branch_id
            active[bid] = _ActiveBranchState(
                edge=child_edge,
                core_lexicon=_clone_lexicon_for_variety(
                    node_core[parent_id], variety_id=child_edge.child_id
                ),
                inventory=node_inv[parent_id],
                templates=root_templates,
                action_cursor=0,
                step_cursor=1000,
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

            while st.action_cursor < len(rec.actions):
                act = rec.actions[st.action_cursor]
                if (not is_final_slice) and act.time_ky >= t_end - _TIME_EPS:
                    break
                st.action_cursor += 1

                if act.kind == "sound_rule":
                    assert act.rule is not None
                    ev_id = f"EVT_SC_{safe_bid}_{act.step_order:04d}"
                    tmap = dict(act.tone_map_snapshot or st.inventory.tone_realization_map)
                    diff_rng = (
                        seeds.derive("noise", bid, "diffusion", act.rule.rule_id)
                        if (enable_noise and config.noise.level is not NoiseLevel.STERILE)
                        else None
                    )
                    new_core, c_edges, n_edges, aff_cids, aff_fids, skip_cids, _ = _apply_rule_to_lexicon(
                        st.core_lexicon,
                        act.rule,
                        config=config,
                        grammar=grammar,
                        tone_map=tmap,
                        branch_id=bid,
                        event_id=ev_id,
                        concept_profiles=concept_profiles,
                        diffusion_rng=diff_rng,
                        diffusion_rate_scale=diffusion_rate_scale,
                        evolve_paradigms=True,
                        record_edges=record_truth,
                    )
                    st.core_lexicon = new_core
                    if act.post_inventory is not None:
                        st.inventory = _refresh_inventory_from_lexicon(
                            st.inventory,
                            st.core_lexicon,
                            is_tonal=act.post_inventory.is_tonal,
                            tone_categories=act.post_inventory.tone_categories,
                            tone_realization_map=act.post_inventory.tone_realization_map,
                        )
                    if record_truth:
                        all_edges.extend(c_edges)
                        is_tono = act.rule.operation in (
                            RuleOperation.TONOGENESIS_CODA,
                            RuleOperation.REGISTROGENESIS_ONSET,
                        )
                        ev_details = dict(act.rule_event_details or {})
                        ev_details["affected_form_count"] = len(aff_fids)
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
                    new_tmap = dict(act.tone_map_snapshot or {})
                    st.core_lexicon, td_edges, aff_cids, aff_fids = _apply_tone_drift_map_to_lexicon(
                        st.core_lexicon,
                        tone_map=new_tmap,
                        merged_from=str(merged_from) if merged_from is not None else None,
                        merged_into=str(merged_into) if merged_into is not None else None,
                        config=config,
                        grammar=grammar,
                        branch_id=bid,
                        event_id=ev_id,
                        record_edges=record_truth,
                    )
                    if act.post_inventory is not None:
                        st.inventory = st.inventory.with_tonal_state(
                            is_tonal=True,
                            tone_categories=act.post_inventory.tone_categories,
                            tone_realization_map=new_tmap,
                        )
                    if record_truth:
                        all_edges.extend(td_edges)
                        all_events.append(
                            SimulationEventTruth(
                                event_id=ev_id,
                                branch_id=bid,
                                step_order=act.step_order,
                                time_from_root_ky=act.time_ky,
                                event_kind="tone_drift",
                                affected_concept_ids=tuple(aff_cids),
                                affected_form_ids=tuple(aff_fids),
                                details=dict(details),
                            )
                        )

                elif act.kind == "clade_affixation":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    aff_inv = act.post_inventory if act.post_inventory is not None else st.inventory
                    t_targets = _build_tone_targets_map(
                        aff_inv.tone_realization_map, config.prosody_tone.max_targets_per_tbu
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
                        tone_realization_map=aff_inv.tone_realization_map or None,
                        tone_targets_map=t_targets,
                        syllabify_fn=syllabify_fn,
                    )
                    if res.affected_concept_ids:
                        st.core_lexicon = dict(res.lexemes)
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_events.extend(res.events)

                elif act.kind == "reduplication":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    res = apply_reduplication(
                        st.core_lexicon,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        syllabify_fn=syllabify_fn,
                    )
                    if res.affected_concept_ids:
                        st.core_lexicon = dict(res.lexemes)
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_events.extend(res.events)

                elif act.kind == "boundary_fusion":
                    assert act.morph_subkey is not None
                    rng_m = seeds.branch_generator("morphology", bid, subkey=act.morph_subkey)
                    res = apply_boundary_fusion(
                        st.core_lexicon,
                        branch_id=bid,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        rng=rng_m,
                        fusion_probability=0.35,
                        syllabify_fn=syllabify_fn,
                    )
                    if res.affected_concept_ids:
                        st.core_lexicon = dict(res.lexemes)
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_events.extend(res.events)

                elif act.kind == "analogical_leveling":
                    assert act.morph_subkey is not None
                    new_core, lvl_edges, lvl_events, lvl_cids = _apply_analogical_leveling_isolated(
                        st.core_lexicon,
                        concept_profiles,
                        seeds=seeds,
                        branch_id=bid,
                        morph_subkey=act.morph_subkey,
                        step_order=act.step_order,
                        time_from_root_ky=act.time_ky,
                        leveling_rate_per_ky=float(config.morphology.analogical_leveling_rate_per_ky),
                        dt_effective_ky=act.morph_dt_eff,
                        syllabify_fn=syllabify_fn,
                        record_truth=record_truth,
                    )
                    if lvl_cids:
                        st.core_lexicon = new_core
                        if record_truth:
                            all_edges.extend(lvl_edges)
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
                        subset_fraction=0.45,
                        syllabify_fn=syllabify_fn,
                    )
                    if res.affected_concept_ids:
                        st.core_lexicon = dict(res.lexemes)
                        if record_truth:
                            all_edges.extend(res.edges)
                            all_events.extend(res.events)

                elif act.kind == "lexical_replacement":
                    if act.replaced_entries:
                        for cid_r, ent_r in act.replaced_entries.items():
                            st.core_lexicon[cid_r] = ent_r
                        if record_truth:
                            all_edges.extend(act.replacement_edges)
                            all_events.extend(act.replacement_events)

        # 2. Contemporaneous horizontal borrowing across active branches in [t_start, t_end].
        if enable_borrowing and config.borrowing.enabled and len(active) >= 2:
            snapshot = {bid: dict(st.core_lexicon) for bid, st in active.items()}
            for bid in sorted(active):
                st = active[bid]
                rng_b = seeds.derive("borrowing", bid, f"slice_{slice_idx}")
                t_targets = _build_tone_targets_map(
                    st.inventory.tone_realization_map, config.prosody_tone.max_targets_per_tbu
                )
                b_res = simulate_time_slice_borrowing(
                    recipient_branch_id=bid,
                    recipient_variety_id=st.edge.child_id,
                    recipient_lexicon=st.core_lexicon,
                    contemporaneous_lexicons=snapshot,
                    concept_profiles=concept_profiles,
                    geography=geography,
                    borrowing_config=config.borrowing,
                    branch_baseline_b100=branch_b100.get(bid, 0.0),
                    t_start_ky=t_start,
                    t_end_ky=t_end,
                    step_order_start=st.step_cursor,
                    recipient_consonants=st.inventory.consonants,
                    recipient_vowels=st.inventory.vowels,
                    rng=rng_b,
                    priors=priors,
                    recipient_paradigm_templates=st.templates,
                    recipient_tone_realization_map=st.inventory.tone_realization_map or None,
                    recipient_tone_targets_map=t_targets,
                    syllabify_fn=syllabify_fn,
                )
                if b_res.loan_records:
                    st.core_lexicon = dict(b_res.recipient_lexicon)
                    if record_truth:
                        all_edges.extend(b_res.edges)
                        all_events.extend(b_res.events)
                    st.step_cursor += len(b_res.loan_records)

        # 3. Finalize branches ending at t_end (applying sporadic & leaf noise if enabled).
        ending_bids = [
            bid for bid in sorted(active) if active[bid].edge.t_end_ky <= t_end + _TIME_EPS
        ]
        for bid in ending_bids:
            st = active.pop(bid)
            child_id = st.edge.child_id

            if enable_noise and config.noise.level is not NoiseLevel.STERILE:
                rng_sp = seeds.branch_generator("noise", bid, subkey="sporadic")
                sp_res = apply_sporadic_branch_mutation(
                    st.core_lexicon,
                    config.noise,
                    branch_id=bid,
                    step_order=st.step_cursor,
                    time_from_root_ky=st.edge.t_end_ky,
                    rng=rng_sp,
                    inventory=st.inventory.all_segments,
                    syllabify_fn=syllabify_fn,
                )
                if sp_res.affected_concept_ids:
                    st.core_lexicon = dict(sp_res.lexemes)
                    if record_truth:
                        all_edges.extend(sp_res.edges)
                        all_events.extend(sp_res.events)
                    st.step_cursor += 1

                if st.edge.is_terminal:
                    rng_ln = seeds.branch_generator("noise", child_id, subkey="leaf_transcription")
                    ln_res = apply_leaf_transcription_noise(
                        st.core_lexicon,
                        config.noise,
                        branch_id=bid,
                        step_order=st.step_cursor,
                        time_from_root_ky=st.edge.t_end_ky,
                        rng=rng_ln,
                        inventory=st.inventory.all_segments,
                        respect_existing_noise=True,
                        syllabify_fn=syllabify_fn,
                    )
                    if ln_res.affected_concept_ids:
                        st.core_lexicon = dict(ln_res.lexemes)
                        if record_truth:
                            all_edges.extend(ln_res.edges)
                            all_events.extend(ln_res.events)
                        st.step_cursor += 1

            st.core_lexicon = _ensure_unique_form_ids_for_variety(st.core_lexicon, variety_id=child_id)
            st.inventory = _refresh_inventory_from_lexicon(st.inventory, st.core_lexicon)
            node_core[child_id] = st.core_lexicon
            node_inv[child_id] = st.inventory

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

        lumped_cids: list[str] = []
        lumped_fids: list[str] = []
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
                    if others:
                        chosen_etymon = others[int(rng_lump.integers(0, len(others)))]
                    else:
                        chosen_etymon = f"ETY_LUMPERR_{_cldf_frag(form.form_id)}"
                    cognate_overrides[(form.form_id, root_morph.morph_id)] = (
                        _cldf_frag(chosen_etymon),
                        False,
                    )
                    lumped_cids.append(cid)
                    lumped_fids.append(form.form_id)

        if lumped_fids:
            all_events.append(
                SimulationEventTruth(
                    event_id="EVT_NOISE_COGNATE_LUMPING",
                    branch_id=(phylogeny.edges[0].branch_id if phylogeny.edges else phylogeny.root_id),
                    step_order=9999,
                    time_from_root_ky=float(phylogeny.total_depth_ky),
                    event_kind="noise",
                    affected_concept_ids=tuple(dict.fromkeys(lumped_cids)),
                    affected_form_ids=tuple(lumped_fids),
                    details={
                        "noise_channel": "cognate_lumping_error",
                        "affected_form_count": len(lumped_fids),
                    },
                )
            )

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
    grammar = SyllabificationGrammar()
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

    # 2. Root Inventory & Per-Family Dirichlet Rule Propensities ("phonology").
    rng_inv = seeds.generator("phonology", subkey="root_inventory")
    root_inventory = sample_proto_inventory(config, resolved_priors, rng_inv)
    rng_prop = seeds.generator("phonology", subkey="rule_propensities")
    family_propensities = sample_family_rule_propensities(config, resolved_priors, rng_prop)

    # 3. Root Proto-Lexicon + 3x Latent Pool & Paradigms ("proto_lexicon", "morphology").
    rng_lex = seeds.generator("proto_lexicon", subkey="init")
    init_lex = initialize_proto_lexicon(
        config,
        resolved_priors,
        root_inventory.consonants,
        root_inventory.vowels,
        rng_lex,
        root_variety_id=phylogeny.root_id,
        syllabify_fn=syllabify_fn,
    )
    if config.prosody_tone.initial_tonal and init_lex.tone_realization_map:
        root_inventory = root_inventory.with_tonal_state(
            is_tonal=True,
            tone_categories=tuple(sorted(init_lex.tone_realization_map)),
            tone_realization_map=dict(init_lex.tone_realization_map),
        )

    rng_par = seeds.generator("morphology", subkey="root_paradigms")
    root_core, root_pool_raw, root_templates = initialize_paradigms(
        init_lex,
        config.morphology,
        root_inventory.consonants,
        root_inventory.vowels,
        rng_par,
        priors=resolved_priors,
        syllabify_fn=syllabify_fn,
    )
    # Latent pool items evolve as citation stems and are inflected on promotion by replace_single_concept,
    # avoiding 30k+ unused ParadigmCell copies across tree branches while staying 100% CRN-identical.
    root_pool = {
        pid: entry.model_copy(update={"paradigm": None})
        for pid, entry in root_pool_raw.items()
    }
    root_core = _ensure_unique_form_ids_for_variety(root_core, variety_id=phylogeny.root_id)
    concept_profiles = init_lex.concept_profiles_by_id()
    concept_glosses = dict(init_lex.debug_glosses)

    # 4. Track A: CRN-invariant vertical spine.
    time_grid = _build_global_time_grid(phylogeny)
    branch_records, track_a_node_core, track_a_node_inv = _run_track_a_vertical_spine(
        config=config,
        priors=resolved_priors,
        phylogeny=phylogeny,
        geography=geography,
        seeds=seeds,
        grammar=grammar,
        root_inventory=root_inventory,
        family_propensities=family_propensities,
        root_core=root_core,
        root_pool=root_pool,
        root_templates=root_templates,
        concept_profiles=concept_profiles,
        time_grid=time_grid,
    )
    track_a_leaf_forms = _collect_leaf_forms(track_a_node_core, phylogeny)

    is_borrowing = bool(config.borrowing.enabled)
    is_noisy = config.noise.level is not NoiseLevel.STERILE

    # 5. Track B (Borrowing, noise-free) & Track C (Realized = Borrowing + Noise).
    noise_free_leaf_forms: tuple[WordForm, ...]
    loan_free_leaf_forms: tuple[WordForm, ...]

    if not is_borrowing and not is_noisy:
        realized_node_core = track_a_node_core
        realized_node_inv = track_a_node_inv
        realized_edges: list[DerivationEdge] = [
            e for edge in phylogeny.preorder_edges() for e in branch_records[edge.branch_id].edges
        ]
        realized_events: list[SimulationEventTruth] = [
            ev for edge in phylogeny.preorder_edges() for ev in branch_records[edge.branch_id].events
        ]
        cognate_overrides: dict[tuple[str, str], tuple[str, bool]] = {}
        noise_free_leaf_forms = track_a_leaf_forms
        loan_free_leaf_forms = track_a_leaf_forms
    elif is_borrowing and not is_noisy:
        realized_node_core, realized_node_inv, realized_edges, realized_events, cognate_overrides = (
            _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                enable_borrowing=True,
                enable_noise=False,
            )
        )
        noise_free_leaf_forms = _collect_leaf_forms(realized_node_core, phylogeny)
        loan_free_leaf_forms = track_a_leaf_forms
    elif not is_borrowing and is_noisy:
        realized_node_core, realized_node_inv, realized_edges, realized_events, cognate_overrides = (
            _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                enable_borrowing=False,
                enable_noise=True,
            )
        )
        noise_free_leaf_forms = track_a_leaf_forms
        loan_free_leaf_forms = _collect_leaf_forms(realized_node_core, phylogeny)
    else:
        # Both borrowing and noise enabled: run Track B (noise-free), Track C (realized),
        # and loan-free counterfactual (for Level II loan ablation).
        if config.oracle.enabled and config.oracle.compute_level_ii:
            nf_node_core, _, _, _, _ = _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                enable_borrowing=True,
                enable_noise=False,
                record_truth=False,
            )
            noise_free_leaf_forms = _collect_leaf_forms(nf_node_core, phylogeny)
        else:
            noise_free_leaf_forms = track_a_leaf_forms

        realized_node_core, realized_node_inv, realized_edges, realized_events, cognate_overrides = (
            _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                enable_borrowing=True,
                enable_noise=True,
                record_truth=True,
            )
        )
        if config.oracle.enabled and config.oracle.compute_level_ii:
            lf_node_core, _, _, _, _ = _replay_chronological(
                config=config,
                priors=resolved_priors,
                phylogeny=phylogeny,
                geography=geography,
                seeds=seeds,
                grammar=grammar,
                root_inventory=root_inventory,
                root_core=root_core,
                root_templates=root_templates,
                concept_profiles=concept_profiles,
                branch_records=branch_records,
                time_grid=time_grid,
                enable_borrowing=False,
                enable_noise=True,
                record_truth=False,
            )
            loan_free_leaf_forms = _collect_leaf_forms(lf_node_core, phylogeny)
        else:
            loan_free_leaf_forms = track_a_leaf_forms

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

    # Executable rules & family-wide phoneme classes.
    executable_rules_by_branch: dict[str, tuple[ExecutableSoundRule, ...]] = {
        edge.branch_id: branch_records[edge.branch_id].executable_rules
        for edge in phylogeny.preorder_edges()
    }
    all_exec_rules: list[ExecutableSoundRule] = [
        rule
        for edge in phylogeny.preorder_edges()
        for rule in executable_rules_by_branch[edge.branch_id]
    ]
    all_rule_truths: list[ChronologicalRuleTruth] = [
        rt
        for edge in phylogeny.preorder_edges()
        for rt in branch_records[edge.branch_id].rule_truths
    ]

    phoneme_classes = compile_phoneme_classes_file(
        config.family_id,
        all_exec_rules + all_rule_truths,
        list(realized_node_inv.values()),
    )

    proto_forms_list: list[ProtoFormTruth] = []
    for nid in phylogeny.internal_node_ids:
        for cid in sorted(node_forms_by_node[nid]):
            primary_form = node_forms_by_node[nid][cid][0]
            proto_forms_list.append(build_proto_form_truth(primary_form))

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
    )

    branch_rules_file = BranchRulesTruthFile(
        family_id=config.family_id,
        rules=tuple(
            sorted(all_rule_truths, key=lambda r: (r.time_from_root_ky, r.branch_id, r.step_order))
        ),
    )
    events_file = EventsTruthFile(
        family_id=config.family_id,
        events=tuple(
            sorted(realized_events, key=lambda e: (e.time_from_root_ky, e.branch_id, e.step_order, e.event_id))
        ),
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
    created_utc: str | None = None,
) -> ExportedBundleResult:
    """Write CLDF wordlist, sidecars, optional workbench payload, and run ``validate_bundle``."""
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
            blind_maps=blind_maps,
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
        oracle=bundle.oracle,
        phoneme_classes=bundle.phoneme_classes,
        has_workbench_payload=(workbench_result is not None),
        export_schemas=export_schemas,
        blind_mode=blind_mode,
        include_config_snapshot=include_config_snapshot,
        created_utc=created_utc,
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
