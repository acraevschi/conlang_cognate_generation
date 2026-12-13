"""Clade affixation, partial/full stem reduplication, and morphological boundary fusion.

Implements diachronic morphological innovations on ``WordForm``s and
``InflectionalParadigm``s:
- Clade-specific fossilized prefixes/suffixes (``EdgeTag.AFFIX``) over a semantic
  cluster or POS subset (producing authentic ``P3`` peripheral morpheme splits).
- Partial ``CV-`` and full stem reduplication (``EdgeTag.REDUP``, ``MorphRole.REDUPLICANT``).
- Morphological boundary fusion ``+ > Ø`` / ``- > Ø`` (``EdgeTag.FUSION``) removing
  ``BoundarySlot``s while keeping every ``SegSlot.morph_id`` intact so phonological
  rules apply directly across former boundaries and morpheme slices stay disjoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Literal

import numpy as np

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    generate_phonotactic_segments,
    sanitize_id_fragment,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmEvolutionResult,
    resolve_policy_affix_tone,
)
from conlang_cognate_generation.phonology.features import (
    get_feature_vector,
    is_chao_tone_token,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.prosody import chao_to_targets
from conlang_cognate_generation.phonology.syllable import syllabify_word
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    PartOfSpeech,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    ToneLevelVal,
    WordForm,
)


def accretion_length_throttle(
    mean_segment_length: float,
    *,
    midpoint: float = 5.3,
    scale: float = 0.70,
) -> float:
    """Return logistic accretion throttle ``g_acc(L_bar) = 1 / (1 + exp((L_bar - 5.3) / 0.70))``."""
    return 1.0 / (1.0 + math.exp((float(mean_segment_length) - midpoint) / scale))


def fusion_length_boosted_probability(
    base_probability: float,
    mean_segment_length: float,
    *,
    target_length: float = 5.0,
    scale: float = 0.75,
    max_probability: float = 0.80,
) -> float:
    """Boost boundary fusion probability when ``L_bar > target_length``."""
    base = float(base_probability)
    if base <= 0.0:
        return 0.0
    if mean_segment_length <= target_length:
        return base
    sigma_long = 1.0 / (1.0 + math.exp(-(float(mean_segment_length) - target_length) / scale))
    ceiling = max(max_probability, base)
    return min(ceiling, base + 0.25 * sigma_long)


def _lexicon_mean_segment_length(lexemes: Mapping[str, LexemeEntry]) -> float:
    if not lexemes:
        return 0.0
    return sum(len(ent.citation_forms[0].slots) for ent in lexemes.values()) / float(len(lexemes))


def _attach_affix_to_word_form(
    form: WordForm,
    affix_segments: Sequence[str],
    *,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX],
    affix_etymon_id: str,
    new_form_id: str,
    affix_gloss: str | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    affix_slot_tones: Mapping[int, tuple[tuple[ToneLevelVal, ...], str, str | None]] | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    checked_tone_categories: Sequence[str] = (),
    rng: np.random.Generator | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, tuple[str, ...]]:
    """Attach a ``-``-bounded prefix or suffix morph to ``form`` without clobbering existing morphs."""
    _ = rng
    if not affix_segments:
        return form, ()

    safe_fid = sanitize_id_fragment(new_form_id)
    existing_mids = {m.morph_id for m in form.morphs}
    affix_mid = f"M_{safe_fid}_aff"
    suffix_n = 0
    while affix_mid in existing_mids:
        suffix_n += 1
        affix_mid = f"M_{safe_fid}_aff_{suffix_n}"

    affix_morph = Morph(
        morph_id=affix_mid,
        etymon_id=affix_etymon_id,
        role=role,
        gloss=affix_gloss,
        is_borrowed=False,
    )

    existing_sids = {s.slot_id for s in form.slots}
    affix_slots: list[SegSlot] = []
    extra_tones: list[ToneAuto] = []
    existing_tids = {t.tone_id for t in form.tones}

    for idx, raw_seg in enumerate(affix_segments):
        sym = validate_bipa_token(raw_seg, allow_chao_tone=False)
        sid = f"S_{safe_fid}_aff_{idx}"
        while sid in existing_sids:
            sid = f"{sid}_x"
        existing_sids.add(sid)
        affix_slots.append(
            SegSlot(
                slot_id=sid,
                symbol=sym,
                morph_id=affix_mid,
                origin_etymon_id=affix_etymon_id,
                is_borrowed=False,
            )
        )
        if get_feature_vector(sym)["syllabic"] == "+":
            chosen_spec: tuple[tuple[ToneLevelVal, ...], str, str | None] | None = None
            if affix_slot_tones is not None:
                chosen_spec = affix_slot_tones.get(idx)
            elif affix_tone_policy is not None and tone_realization_map:
                t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                    affix_policy=affix_tone_policy,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    stem_form=form,
                    affix_role=role,
                    checked_tone_categories=checked_tone_categories,
                )
                if t_chao is not None and t_targets is not None:
                    chosen_spec = (t_targets, t_chao, t_cat)
            elif tone_realization_map:
                t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                    affix_policy=AffixTonePolicy.DEFAULT_LOW,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=checked_tone_categories,
                )
                if t_chao is not None and t_targets is not None:
                    chosen_spec = (t_targets, t_chao, t_cat)
            if chosen_spec is not None:
                targets, chao, cat = chosen_spec
                tid = f"T_{safe_fid}_aff_{idx}"
                while tid in existing_tids:
                    tid = f"{tid}_x"
                existing_tids.add(tid)
                extra_tones.append(
                    ToneAuto(
                        tone_id=tid,
                        targets=targets,
                        docked_nucleus_slot_id=sid,
                        surface_chao=chao,
                        tone_category=cat,
                    )
                )

    existing_bids = {b.boundary_id for b in form.boundaries}
    new_bid = f"B_{safe_fid}_aff"
    while new_bid in existing_bids:
        new_bid = f"{new_bid}_x"

    if role is MorphRole.PREFIX:
        shift = len(affix_slots)
        new_slots = tuple(affix_slots) + form.slots
        new_morphs = (affix_morph,) + form.morphs
        shifted_bounds = [
            b.model_copy(
                update={
                    "after_slot_index": b.after_slot_index + shift,
                    "left_morph_id": new_slots[b.after_slot_index + shift].morph_id,
                    "right_morph_id": new_slots[b.after_slot_index + shift + 1].morph_id,
                }
            )
            for b in form.boundaries
            if 0 <= b.after_slot_index + shift < len(new_slots) - 1
        ]
        new_bound = BoundarySlot(
            boundary_id=new_bid,
            symbol="-",
            after_slot_index=shift - 1,
            left_morph_id=new_slots[shift - 1].morph_id,
            right_morph_id=new_slots[shift].morph_id,
        )
        new_boundaries = tuple(sorted([new_bound] + shifted_bounds, key=lambda b: b.after_slot_index))
    else:
        new_slots = form.slots + tuple(affix_slots)
        new_morphs = form.morphs + (affix_morph,)
        kept_bounds = [
            b.model_copy(
                update={
                    "left_morph_id": new_slots[b.after_slot_index].morph_id,
                    "right_morph_id": new_slots[b.after_slot_index + 1].morph_id,
                }
            )
            for b in form.boundaries
            if 0 <= b.after_slot_index < len(new_slots) - 1
        ]
        new_bound = BoundarySlot(
            boundary_id=new_bid,
            symbol="-",
            after_slot_index=len(form.slots) - 1,
            left_morph_id=new_slots[len(form.slots) - 1].morph_id,
            right_morph_id=new_slots[len(form.slots)].morph_id,
        )
        new_boundaries = tuple(
            sorted(kept_bounds + [new_bound], key=lambda b: b.after_slot_index)
        )

    new_form = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=new_slots,
        boundaries=new_boundaries,
        morphs=new_morphs,
        tones=form.tones + tuple(extra_tones),
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
    )
    if syllabify_fn is not None:
        new_form = syllabify_fn(new_form)
    elif form.syllables:
        new_form = syllabify_word(new_form)
    return new_form, tuple(s.slot_id for s in affix_slots)


def apply_clade_affixation(
    lexemes: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    consonants: Sequence[str],
    vowels: Sequence[str],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX] | None = None,
    affix_segments: Sequence[str] | None = None,
    target_concept_ids: Sequence[str] | None = None,
    target_pos: PartOfSpeech | None = None,
    target_cluster_id: int | None = None,
    max_targets: int = 12,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    inventory: Any | None = None,
    length_modulation: bool = True,
    target_word_length_segments: float = 5.0,
    mean_length_override: float | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> ParadigmEvolutionResult:
    """Attach a clade-specific fossilized prefix or suffix across a semantic cluster or POS subset."""
    if not lexemes:
        return ParadigmEvolutionResult(lexemes={})

    # Upper-length accretion throttle above target_word_length_segments (live lexicon homeostasis).
    # Optional ``mean_length_override`` freezes the Track-A mean length during Track-C replay (M7).
    if length_modulation and target_concept_ids is None:
        mean_len = (
            float(mean_length_override)
            if mean_length_override is not None
            else _lexicon_mean_segment_length(lexemes)
        )
        if mean_len > target_word_length_segments:
            g_acc = accretion_length_throttle(mean_len)
            if float(rng.random()) >= g_acc:
                return ParadigmEvolutionResult(lexemes=dict(lexemes))

    chosen_role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX]
    if role is not None:
        chosen_role = role
    else:
        chosen_role = MorphRole.PREFIX if float(rng.random()) < 0.45 else MorphRole.SUFFIX

    if affix_segments is not None:
        segs = tuple(validate_bipa_token(s, allow_chao_tone=False) for s in affix_segments)
        if not segs:
            return ParadigmEvolutionResult(lexemes=dict(lexemes))
    else:
        skels = ("CV", "C", "V") if chosen_role is MorphRole.PREFIX else ("V", "CV", "VC")
        skel = skels[int(rng.integers(0, len(skels)))]
        segs = generate_phonotactic_segments(
            skel,
            consonants,
            vowels,
            rng,
            phonotactic=priors.phonotactic if priors is not None else None,
        )

    # Select target subset: explicit IDs > explicit cluster > explicit POS > auto cluster/POS.
    scope_kind = "explicit"
    selected: list[str]
    if target_concept_ids is not None:
        selected = [cid for cid in target_concept_ids if cid in lexemes]
    elif target_cluster_id is not None:
        scope_kind = f"cluster:{target_cluster_id}"
        selected = sorted(
            cid
            for cid in lexemes
            if (prof := concept_profiles.get(cid)) is not None
            and prof.semantic_cluster_id == target_cluster_id
        )
    elif target_pos is not None:
        scope_kind = f"pos:{target_pos.value}"
        pool_pos = sorted(cid for cid, ent in lexemes.items() if ent.pos is target_pos)
        if len(pool_pos) > max_targets:
            chosen_idx = rng.choice(len(pool_pos), size=max_targets, replace=False)
            selected = sorted(pool_pos[int(i)] for i in chosen_idx)
        else:
            selected = pool_pos
    else:
        # Prefer a non-empty semantic cluster with >= 2 lexemes; fall back to a POS subset.
        by_cluster: dict[int, list[str]] = {}
        for cid in sorted(lexemes):
            prof = concept_profiles.get(cid)
            if prof is not None and prof.semantic_cluster_id >= 0:
                by_cluster.setdefault(prof.semantic_cluster_id, []).append(cid)
        multi_clusters = [c for c, items in by_cluster.items() if len(items) >= 2]
        if multi_clusters and float(rng.random()) < 0.65:
            chosen_cluster = multi_clusters[int(rng.integers(0, len(multi_clusters)))]
            scope_kind = f"cluster:{chosen_cluster}"
            selected = by_cluster[chosen_cluster][:max_targets]
        else:
            pos_groups: dict[PartOfSpeech, list[str]] = {}
            for cid, ent in lexemes.items():
                pos_groups.setdefault(ent.pos, []).append(cid)
            avail_pos = sorted(pos_groups.keys(), key=lambda p: p.value)
            chosen_pos = avail_pos[int(rng.integers(0, len(avail_pos)))]
            scope_kind = f"pos:{chosen_pos.value}"
            pool_pos = sorted(pos_groups[chosen_pos])
            take = min(len(pool_pos), max(2, int(rng.integers(2, max(3, min(max_targets, len(pool_pos)) + 1)))))
            chosen_idx = rng.choice(len(pool_pos), size=take, replace=False)
            selected = sorted(pool_pos[int(i)] for i in chosen_idx)

    if not selected:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_AFFIX_{safe_branch}_{step_order}"
    affix_etymon_id = f"ETY_CLADE_AFFIX_{safe_branch}_{step_order}"

    # Resolve clade affix tone via AffixTonePolicy (eliminating uniform random affix contour sampling).
    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_checked = (
        tuple(getattr(inventory, "checked_tone_categories", ()) or ())
        if inventory is not None
        else ()
    )
    if affix_tone_policy is not None:
        eff_policy = affix_tone_policy
    elif inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    elif eff_tone_map:
        eff_policy = AffixTonePolicy.DEFAULT_LOW
    else:
        eff_policy = AffixTonePolicy.TONELESS

    affix_slot_tones: dict[int, tuple[tuple[ToneLevelVal, ...], str, str | None]] | None = {}
    if eff_tone_map:
        if eff_policy is AffixTonePolicy.TONELESS:
            affix_slot_tones = {}
        elif eff_policy is AffixTonePolicy.DEFAULT_LOW:
            t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                affix_policy=AffixTonePolicy.DEFAULT_LOW,
                tone_realization_map=eff_tone_map,
                tone_targets_map=tone_targets_map,
                checked_tone_categories=eff_checked,
            )
            if t_chao is not None and t_targets is not None:
                for seg_idx, sym in enumerate(segs):
                    if get_feature_vector(sym)["syllabic"] == "+":
                        affix_slot_tones[seg_idx] = (t_targets, t_chao, t_cat)
        else:
            # STEM_SPREAD and POLAR resolve per target form against adjacent stem edge.
            affix_slot_tones = None

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    edge_counter = 0

    for cid in selected:
        entry = lexemes[cid]
        if entry.paradigm is not None:
            new_cells: list[ParadigmCell] = []
            for cell in entry.paradigm.cells:
                new_fid = f"F_{sanitize_id_fragment(cell.form.variety_id)}_{sanitize_id_fragment(cid)}_{sanitize_id_fragment(cell.cell_id)}_aff{step_order}"
                new_form, added_sids = _attach_affix_to_word_form(
                    cell.form,
                    segs,
                    role=chosen_role,
                    affix_etymon_id=affix_etymon_id,
                    new_form_id=new_fid,
                    affix_gloss=f"clade_{chosen_role.value}",
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    affix_slot_tones=affix_slot_tones,
                    affix_tone_policy=eff_policy,
                    checked_tone_categories=eff_checked,
                    rng=None,
                    syllabify_fn=syllabify_fn,
                )
                new_cells.append(cell.model_copy(update={"form": new_form}))
                affected_forms.append(new_form.form_id)
                edges.append(
                    DerivationEdge(
                        edge_id=f"E_{safe_branch}_{step_order}_AFFIX_{edge_counter}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.AFFIX,
                        source_form_id=cell.form.form_id,
                        target_form_id=new_form.form_id,
                        source_slot_ids=tuple(s.slot_id for s in cell.form.slots),
                        target_slot_ids=tuple(s.slot_id for s in new_form.slots),
                        note=f"clade_{chosen_role.value}:{''.join(segs)}:added={','.join(added_sids)}",
                    )
                )
                edge_counter += 1

            new_par = entry.paradigm.model_copy(update={"cells": tuple(new_cells)})
            cit_cell = next(c for c in new_par.cells if c.cell_id == new_par.citation_cell_id)
            updated[cid] = entry.model_copy(
                update={
                    "paradigm": new_par,
                    "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
                }
            )
            affected_concepts.append(cid)
        else:
            old_form = entry.citation_forms[0]
            new_fid = f"F_{sanitize_id_fragment(old_form.variety_id)}_{sanitize_id_fragment(cid)}_aff{step_order}"
            new_form, added_sids = _attach_affix_to_word_form(
                old_form,
                segs,
                role=chosen_role,
                affix_etymon_id=affix_etymon_id,
                new_form_id=new_fid,
                affix_gloss=f"clade_{chosen_role.value}",
                tone_realization_map=eff_tone_map,
                tone_targets_map=tone_targets_map,
                affix_slot_tones=affix_slot_tones,
                affix_tone_policy=eff_policy,
                checked_tone_categories=eff_checked,
                rng=None,
                syllabify_fn=syllabify_fn,
            )
            updated[cid] = entry.model_copy(
                update={"citation_forms": (new_form,) + entry.citation_forms[1:]}
            )
            affected_concepts.append(cid)
            affected_forms.append(new_form.form_id)
            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_AFFIX_{edge_counter}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.AFFIX,
                    source_form_id=old_form.form_id,
                    target_form_id=new_form.form_id,
                    source_slot_ids=tuple(s.slot_id for s in old_form.slots),
                    target_slot_ids=tuple(s.slot_id for s in new_form.slots),
                    note=f"clade_{chosen_role.value}:{''.join(segs)}:added={','.join(added_sids)}",
                )
            )
            edge_counter += 1

    events = (
        SimulationEventTruth(
            event_id=event_id,
            branch_id=branch_id,
            step_order=step_order,
            time_from_root_ky=time_from_root_ky,
            event_kind="morphology",
            affected_concept_ids=tuple(affected_concepts),
            affected_form_ids=tuple(affected_forms),
            details={
                "operation": "clade_affixation",
                "role": chosen_role.value,
                "affix_etymon_id": affix_etymon_id,
                "affix_segments": " ".join(segs),
                "scope_kind": scope_kind,
                "affected_count": len(affected_concepts),
            },
        ),
    )
    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
    )


# ---------------------------------------------------------------------------
# Partial (CV-) and Full Stem Reduplication
# ---------------------------------------------------------------------------


def _extract_root_slots_for_reduplication(form: WordForm) -> tuple[Morph, tuple[SegSlot, ...]]:
    """Return the primary root ``Morph`` and its ordered ``SegSlot``s."""
    root_morph = next((m for m in form.morphs if m.role is MorphRole.ROOT), form.morphs[0])
    root_slots = tuple(s for s in form.slots if s.morph_id == root_morph.morph_id)
    if not root_slots:
        root_slots = form.slots
    return root_morph, root_slots


def _select_reduplicant_source_slots(
    root_slots: tuple[SegSlot, ...],
    mode: Literal["partial_cv", "full"],
) -> tuple[SegSlot, ...]:
    """Select either the initial ``C?V`` slice (partial) or the full root stem."""
    if mode == "full":
        return root_slots
    # Partial CV- reduplication: take up to the first vowel nucleus (inclusive).
    first_vowel_idx = next(
        (i for i, s in enumerate(root_slots) if get_feature_vector(s.symbol)["syllabic"] == "+"),
        None,
    )
    if first_vowel_idx is None:
        return root_slots[: min(2, len(root_slots))]
    # Include at most the initial onset consonant C1 + first vowel (C1V- template, avoiding C2V on CCV).
    if first_vowel_idx == 0:
        return (root_slots[0],)
    return (root_slots[0], root_slots[first_vowel_idx])


def _reduplicate_word_form(
    form: WordForm,
    *,
    mode: Literal["partial_cv", "full"],
    new_form_id: str,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, tuple[str, ...], tuple[str, ...]]:
    """Prepend a ``MorphRole.REDUPLICANT`` prefix copy of ``form``'s root stem."""
    root_morph, root_slots = _extract_root_slots_for_reduplication(form)
    src_slots = _select_reduplicant_source_slots(root_slots, mode)

    safe_fid = sanitize_id_fragment(new_form_id)
    existing_mids = {m.morph_id for m in form.morphs}
    redup_mid = f"M_{safe_fid}_redup"
    while redup_mid in existing_mids:
        redup_mid = f"{redup_mid}_x"

    redup_morph = Morph(
        morph_id=redup_mid,
        etymon_id=root_morph.etymon_id,
        role=MorphRole.REDUPLICANT,
        gloss=f"redup_{mode}",
        is_borrowed=root_morph.is_borrowed,
        donor_node_id=root_morph.donor_node_id,
    )

    tone_by_slot: dict[str, list[ToneAuto]] = {}
    for tone in form.tones:
        if tone.docked_nucleus_slot_id is not None:
            tone_by_slot.setdefault(tone.docked_nucleus_slot_id, []).append(tone)

    existing_sids = {s.slot_id for s in form.slots}
    existing_tids = {t.tone_id for t in form.tones}
    redup_slots: list[SegSlot] = []
    redup_tones: list[ToneAuto] = []

    for idx, src in enumerate(src_slots):
        new_sid = f"S_{safe_fid}_redup_{idx}"
        while new_sid in existing_sids:
            new_sid = f"{new_sid}_x"
        existing_sids.add(new_sid)
        redup_slots.append(
            SegSlot(
                slot_id=new_sid,
                symbol=src.symbol,
                morph_id=redup_mid,
                origin_etymon_id=src.origin_etymon_id or root_morph.etymon_id,
                is_borrowed=src.is_borrowed,
                features=src.features,
            )
        )
        for t_idx, src_tone in enumerate(tone_by_slot.get(src.slot_id, ())):
            new_tid = f"T_{safe_fid}_redup_{idx}_{t_idx}"
            while new_tid in existing_tids:
                new_tid = f"{new_tid}_x"
            existing_tids.add(new_tid)
            redup_tones.append(
                src_tone.model_copy(
                    update={
                        "tone_id": new_tid,
                        "docked_nucleus_slot_id": new_sid,
                    }
                )
            )

    shift = len(redup_slots)
    new_slots = tuple(redup_slots) + form.slots
    shifted_bounds = [
        b.model_copy(
            update={
                "after_slot_index": b.after_slot_index + shift,
                "left_morph_id": new_slots[b.after_slot_index + shift].morph_id,
                "right_morph_id": new_slots[b.after_slot_index + shift + 1].morph_id,
            }
        )
        for b in form.boundaries
        if 0 <= b.after_slot_index + shift < len(new_slots) - 1
    ]
    existing_bids = {b.boundary_id for b in form.boundaries}
    new_bid = f"B_{safe_fid}_redup"
    while new_bid in existing_bids:
        new_bid = f"{new_bid}_x"
    boundary_sym: Literal["+", "-"] = "+" if mode == "full" else "-"
    redup_bound = BoundarySlot(
        boundary_id=new_bid,
        symbol=boundary_sym,
        after_slot_index=shift - 1,
        left_morph_id=new_slots[shift - 1].morph_id,
        right_morph_id=new_slots[shift].morph_id,
    )

    rebuilt = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=new_slots,
        boundaries=tuple(sorted([redup_bound] + shifted_bounds, key=lambda b: b.after_slot_index)),
        morphs=(redup_morph,) + form.morphs,
        tones=tuple(redup_tones) + form.tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
    )
    if syllabify_fn is not None:
        rebuilt = syllabify_fn(rebuilt)
    elif form.syllables:
        rebuilt = syllabify_word(rebuilt)
    return (
        rebuilt,
        tuple(s.slot_id for s in src_slots),
        tuple(s.slot_id for s in redup_slots),
    )


def apply_reduplication(
    lexemes: Mapping[str, LexemeEntry],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    mode: Literal["partial_cv", "full", "auto"] = "auto",
    target_concept_ids: Sequence[str] | None = None,
    max_targets: int = 4,
    length_modulation: bool = True,
    target_word_length_segments: float = 5.0,
    mean_length_override: float | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> ParadigmEvolutionResult:
    """Apply partial (``CV-``) or full stem reduplication to selected lexemes."""
    if not lexemes:
        return ParadigmEvolutionResult(lexemes={})

    # Optional ``mean_length_override`` freezes the Track-A mean length during Track-C replay (M7).
    mean_len = (
        float(mean_length_override)
        if mean_length_override is not None
        else _lexicon_mean_segment_length(lexemes)
    )
    if length_modulation and target_concept_ids is None and mean_len > target_word_length_segments:
        g_acc = accretion_length_throttle(mean_len)
        if float(rng.random()) >= g_acc:
            return ParadigmEvolutionResult(lexemes=dict(lexemes))

    chosen_mode: Literal["partial_cv", "full"]
    if mode == "auto":
        chosen_mode = "partial_cv" if float(rng.random()) < 0.65 else "full"
    else:
        chosen_mode = mode

    if target_concept_ids is not None:
        selected = [cid for cid in target_concept_ids if cid in lexemes]
    else:
        # Avoid re-reduplicating forms that already have a reduplicant morph.
        eligible = sorted(
            cid
            for cid, ent in lexemes.items()
            if not any(m.role is MorphRole.REDUPLICANT for m in ent.citation_forms[0].morphs)
        )
        if length_modulation and mean_len > target_word_length_segments:
            short_eligible = [cid for cid in eligible if len(lexemes[cid].citation_forms[0].slots) <= 6]
            if short_eligible:
                eligible = short_eligible
        if not eligible:
            return ParadigmEvolutionResult(lexemes=dict(lexemes))
        k = min(len(eligible), max(1, int(rng.integers(1, max(2, min(max_targets, len(eligible)) + 1)))))
        idxs = rng.choice(len(eligible), size=k, replace=False)
        selected = sorted(eligible[int(i)] for i in idxs)

    if not selected:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_REDUP_{safe_branch}_{step_order}"

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    edge_counter = 0

    for cid in selected:
        entry = lexemes[cid]
        if entry.paradigm is not None:
            new_cells: list[ParadigmCell] = []
            for cell in entry.paradigm.cells:
                new_fid = f"F_{sanitize_id_fragment(cell.form.variety_id)}_{sanitize_id_fragment(cid)}_{sanitize_id_fragment(cell.cell_id)}_red{step_order}"
                new_form, src_sids, tgt_sids = _reduplicate_word_form(
                    cell.form,
                    mode=chosen_mode,
                    new_form_id=new_fid,
                    syllabify_fn=syllabify_fn,
                )
                new_cells.append(cell.model_copy(update={"form": new_form}))
                affected_forms.append(new_form.form_id)
                edges.append(
                    DerivationEdge(
                        edge_id=f"E_{safe_branch}_{step_order}_REDUP_{edge_counter}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.REDUP,
                        source_form_id=cell.form.form_id,
                        target_form_id=new_form.form_id,
                        source_slot_ids=src_sids,
                        target_slot_ids=tgt_sids,
                        note=f"reduplication:{chosen_mode}",
                    )
                )
                edge_counter += 1
            new_par = entry.paradigm.model_copy(update={"cells": tuple(new_cells)})
            cit_cell = next(c for c in new_par.cells if c.cell_id == new_par.citation_cell_id)
            updated[cid] = entry.model_copy(
                update={
                    "paradigm": new_par,
                    "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
                }
            )
            affected_concepts.append(cid)
        else:
            old_form = entry.citation_forms[0]
            new_fid = f"F_{sanitize_id_fragment(old_form.variety_id)}_{sanitize_id_fragment(cid)}_red{step_order}"
            new_form, src_sids, tgt_sids = _reduplicate_word_form(
                old_form,
                mode=chosen_mode,
                new_form_id=new_fid,
                syllabify_fn=syllabify_fn,
            )
            updated[cid] = entry.model_copy(
                update={"citation_forms": (new_form,) + entry.citation_forms[1:]}
            )
            affected_concepts.append(cid)
            affected_forms.append(new_form.form_id)
            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_REDUP_{edge_counter}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.REDUP,
                    source_form_id=old_form.form_id,
                    target_form_id=new_form.form_id,
                    source_slot_ids=src_sids,
                    target_slot_ids=tgt_sids,
                    note=f"reduplication:{chosen_mode}",
                )
            )
            edge_counter += 1

    events = (
        SimulationEventTruth(
            event_id=event_id,
            branch_id=branch_id,
            step_order=step_order,
            time_from_root_ky=time_from_root_ky,
            event_kind="morphology",
            affected_concept_ids=tuple(affected_concepts),
            affected_form_ids=tuple(affected_forms),
            details={
                "operation": "reduplication",
                "mode": chosen_mode,
                "affected_count": len(affected_concepts),
            },
        ),
    )
    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
    )


# ---------------------------------------------------------------------------
# Morphological Boundary Fusion (+ > Ø, - > Ø)
# ---------------------------------------------------------------------------


def fuse_word_form_boundaries(
    form: WordForm,
    *,
    boundary_symbol: Literal["+", "-", "any"] = "any",
    new_form_id: str,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, tuple[BoundarySlot, ...]]:
    """Remove matching ``BoundarySlot``s from ``form`` while keeping ``SegSlot.morph_id`` intact."""
    if not form.boundaries:
        return form, ()

    kept: list[BoundarySlot] = []
    removed: list[BoundarySlot] = []
    for b in form.boundaries:
        if boundary_symbol == "any" or b.symbol == boundary_symbol:
            removed.append(b)
        else:
            kept.append(b)

    if not removed:
        return form, ()

    aligned_kept = tuple(
        b.model_copy(
            update={
                "left_morph_id": form.slots[b.after_slot_index].morph_id,
                "right_morph_id": form.slots[b.after_slot_index + 1].morph_id,
            }
        )
        for b in kept
        if 0 <= b.after_slot_index < len(form.slots) - 1
    )

    fused = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=form.slots,
        boundaries=aligned_kept,
        morphs=form.morphs,
        tones=form.tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
    )
    if syllabify_fn is not None:
        fused = syllabify_fn(fused)
    elif form.syllables:
        fused = syllabify_word(fused)
    return fused, tuple(removed)


def apply_boundary_fusion(
    lexemes: Mapping[str, LexemeEntry],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    fusion_probability: float = 0.35,
    boundary_symbol: Literal["+", "-", "any"] = "any",
    target_concept_ids: Sequence[str] | None = None,
    length_modulation: bool = True,
    target_word_length_segments: float = 5.0,
    mean_length_override: float | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> ParadigmEvolutionResult:
    """Fuse ``+`` or ``-`` boundaries on fossilized forms while keeping ``SegSlot.morph_id`` intact.

    Removing the ``BoundarySlot`` allows subsequent phonological rules (such as
    intervocalic lenition) to apply directly across the former morphological seam,
    while ``WordForm.compute_morpheme_slices()`` continues to yield exact disjoint
    morpheme spans via ``SegSlot.morph_id``.
    """
    if not lexemes or fusion_probability <= 0.0:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    eff_fusion_prob = float(fusion_probability)
    # Optional ``mean_length_override`` freezes the Track-A mean length during Track-C replay (M7).
    if length_modulation and target_concept_ids is None:
        mean_len = (
            float(mean_length_override)
            if mean_length_override is not None
            else _lexicon_mean_segment_length(lexemes)
        )
        eff_fusion_prob = fusion_length_boosted_probability(
            eff_fusion_prob,
            mean_len,
            target_length=target_word_length_segments,
        )

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_FUSION_{safe_branch}_{step_order}"
    target_set = set(target_concept_ids) if target_concept_ids is not None else None

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    removed_symbols: set[str] = set()
    edge_counter = 0

    for cid in sorted(lexemes):
        if target_set is not None and cid not in target_set:
            continue
        entry = lexemes[cid]
        has_candidate_boundary = False
        if entry.paradigm is not None:
            has_candidate_boundary = any(
                any(boundary_symbol == "any" or b.symbol == boundary_symbol for b in c.form.boundaries)
                for c in entry.paradigm.cells
            )
        else:
            has_candidate_boundary = any(
                boundary_symbol == "any" or b.symbol == boundary_symbol
                for b in entry.citation_forms[0].boundaries
            )

        if not has_candidate_boundary:
            continue
        if target_set is None and float(rng.random()) >= eff_fusion_prob:
            continue

        if entry.paradigm is not None:
            new_cells: list[ParadigmCell] = []
            fused_any = False
            for cell in entry.paradigm.cells:
                new_fid = f"F_{sanitize_id_fragment(cell.form.variety_id)}_{sanitize_id_fragment(cid)}_{sanitize_id_fragment(cell.cell_id)}_fus{step_order}"
                fused_form, removed = fuse_word_form_boundaries(
                    cell.form,
                    boundary_symbol=boundary_symbol,
                    new_form_id=new_fid,
                    syllabify_fn=syllabify_fn,
                )
                if removed:
                    fused_any = True
                    for b in removed:
                        removed_symbols.add(b.symbol)
                    new_cells.append(cell.model_copy(update={"form": fused_form}))
                    affected_forms.append(fused_form.form_id)
                    edges.append(
                        DerivationEdge(
                            edge_id=f"E_{safe_branch}_{step_order}_FUSION_{edge_counter}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.FUSION,
                            source_form_id=cell.form.form_id,
                            target_form_id=fused_form.form_id,
                            source_slot_ids=tuple(s.slot_id for s in cell.form.slots),
                            target_slot_ids=tuple(s.slot_id for s in fused_form.slots),
                            note=f"fused_boundaries:{','.join(b.symbol for b in removed)}",
                        )
                    )
                    edge_counter += 1
                else:
                    new_cells.append(cell)
            if fused_any:
                new_par = entry.paradigm.model_copy(update={"cells": tuple(new_cells)})
                cit_cell = next(c for c in new_par.cells if c.cell_id == new_par.citation_cell_id)
                updated[cid] = entry.model_copy(
                    update={
                        "paradigm": new_par,
                        "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
                    }
                )
                affected_concepts.append(cid)
        else:
            old_form = entry.citation_forms[0]
            new_fid = f"F_{sanitize_id_fragment(old_form.variety_id)}_{sanitize_id_fragment(cid)}_fus{step_order}"
            fused_form, removed = fuse_word_form_boundaries(
                old_form,
                boundary_symbol=boundary_symbol,
                new_form_id=new_fid,
                syllabify_fn=syllabify_fn,
            )
            if removed:
                for b in removed:
                    removed_symbols.add(b.symbol)
                updated[cid] = entry.model_copy(
                    update={"citation_forms": (fused_form,) + entry.citation_forms[1:]}
                )
                affected_concepts.append(cid)
                affected_forms.append(fused_form.form_id)
                edges.append(
                    DerivationEdge(
                        edge_id=f"E_{safe_branch}_{step_order}_FUSION_{edge_counter}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.FUSION,
                        source_form_id=old_form.form_id,
                        target_form_id=fused_form.form_id,
                        source_slot_ids=tuple(s.slot_id for s in old_form.slots),
                        target_slot_ids=tuple(s.slot_id for s in fused_form.slots),
                        note=f"fused_boundaries:{','.join(b.symbol for b in removed)}",
                    )
                )
                edge_counter += 1

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="morphology",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "operation": "boundary_fusion",
                    "fused_symbols": ",".join(sorted(removed_symbols)),
                    "affected_count": len(affected_concepts),
                },
            ),
        )

    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
    )


__all__ = [
    "accretion_length_throttle",
    "apply_boundary_fusion",
    "apply_clade_affixation",
    "apply_reduplication",
    "fuse_word_form_boundaries",
    "fusion_length_boosted_probability",
]
