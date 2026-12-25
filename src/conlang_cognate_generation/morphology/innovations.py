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

from collections.abc import Collection, Mapping, Sequence
import math
from typing import Any, Literal

import numpy as np

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    _is_checked_coda_symbol,
    generate_phonotactic_segments,
    sanitize_id_fragment,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmEvolutionResult,
    _is_omnisyllabic_tonal_context,
    _pick_default_epenthetic_tone_spec,
    resolve_policy_affix_tone,
    resolve_seam_hiatus,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    get_feature_vector,
    is_chao_tone_token,
    parse_chao_tone,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import SINOSPHERE_ALLOWED_CODAS
from conlang_cognate_generation.phonology.prosody import (
    _overt_affix_morph_ids,
    chao_to_targets,
    collect_attested_tone_categories,
    is_equipollent_syllable_tone_system,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    _domain_spans_from_parts,
    _syllabify_domain,
    absorb_fused_vowelless_toned_coda_remnants,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    PartOfSpeech,
    ToneDomain,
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


_SEAM_EPENTHETIC_VOWELS: tuple[str, ...] = ("ə", "i", "u", "e", "a")


def _pick_seam_epenthetic_vowel(
    available_vowels: Sequence[str] | None,
    slots: Sequence[SegSlot],
) -> str:
    v_pool: list[str] = []
    if available_vowels:
        for v in available_vowels:
            cv = validate_bipa_token(v, allow_chao_tone=False)
            if get_feature_vector(cv)["syllabic"] == "+" and cv not in v_pool:
                v_pool.append(cv)
    if not v_pool:
        for s in slots:
            if get_feature_vector(s.symbol)["syllabic"] == "+" and s.symbol not in v_pool:
                v_pool.append(s.symbol)
    v_set = set(v_pool)
    for pref in _SEAM_EPENTHETIC_VOWELS:
        if pref in v_set:
            return pref
    return v_pool[0] if v_pool else "a"


def _repair_seam_violations_preserving_morphs(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    grammar: SyllabificationGrammar,
    *,
    available_vowels: Sequence[str] | None,
    form_id_fragment: str,
    prefer_morph_id: str | None = None,
    max_passes: int = 3,
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...]]:
    """Repair phonotactic violations across a morphological seam via minimal epenthesis.

    Keeps every ``SegSlot.morph_id`` span strictly contiguous and every ``BoundarySlot``
    synchronized so ``compute_morpheme_slices()`` remains 100% disjoint and valid.
    """
    cur_slots = list(slots)
    cur_bounds = list(sorted(boundaries, key=lambda b: b.after_slot_index))
    if not cur_slots:
        return tuple(cur_slots), tuple(cur_bounds)
    if not find_phonotactic_violations(cur_slots, cur_bounds, grammar):
        return tuple(cur_slots), tuple(cur_bounds)

    ep_v = _pick_seam_epenthetic_vowel(available_vowels, cur_slots)
    existing_sids = {s.slot_id for s in cur_slots}
    ep_seq = 0

    for _ in range(max_passes):
        violations = find_phonotactic_violations(cur_slots, cur_bounds, grammar)
        if not violations:
            break
        viol = violations[0]
        kind = str(viol["kind"])
        v_idx = tuple(int(i) for i in viol["slot_indices"])
        if not v_idx:
            break

        if kind == "initial_geminate":
            ins_pos = v_idx[0]
        elif kind == "onset_cluster":
            ins_pos = (v_idx[0] + 1) if len(v_idx) >= 2 else v_idx[0]
        elif kind == "coda_cluster":
            ins_pos = (v_idx[-1] + 1) if grammar.max_coda == 0 else (v_idx[-1] if len(v_idx) >= 2 else v_idx[-1] + 1)
        else:
            split_off = max(1, min(len(v_idx) - 1, grammar.max_coda if grammar.max_coda > 0 else 1))
            ins_pos = v_idx[split_off] if len(v_idx) >= 2 else (v_idx[0] + 1)

        ins_pos = max(0, min(len(cur_slots), ins_pos))
        # Choose an adjacent slot as morph owner so every morph_id remains strictly contiguous.
        left_s = cur_slots[ins_pos - 1] if ins_pos > 0 else None
        right_s = cur_slots[ins_pos] if ins_pos < len(cur_slots) else None
        if prefer_morph_id is not None and left_s is not None and left_s.morph_id == prefer_morph_id:
            anchor = left_s
            attach_to_left = True
        elif prefer_morph_id is not None and right_s is not None and right_s.morph_id == prefer_morph_id:
            anchor = right_s
            attach_to_left = False
        elif left_s is not None:
            anchor = left_s
            attach_to_left = True
        else:
            assert right_s is not None
            anchor = right_s
            attach_to_left = False

        while f"S_{form_id_fragment}_sep{ep_seq}" in existing_sids:
            ep_seq += 1
        sid = f"S_{form_id_fragment}_sep{ep_seq}"
        existing_sids.add(sid)
        ep_seq += 1
        ep_slot = SegSlot(
            slot_id=sid,
            symbol=ep_v,
            morph_id=anchor.morph_id,
            origin_etymon_id=anchor.origin_etymon_id,
            is_borrowed=anchor.is_borrowed,
        )
        cur_slots.insert(ins_pos, ep_slot)
        rebuilt_b: list[BoundarySlot] = []
        for b in cur_bounds:
            # If boundary was right between ins_pos - 1 and ins_pos:
            # - attach_to_left puts ep_slot on the left morph -> boundary shifts to ins_pos.
            # - attach_to_right puts ep_slot on the right morph -> boundary stays at ins_pos - 1.
            if b.after_slot_index > ins_pos - 1:
                new_after = b.after_slot_index + 1
            elif b.after_slot_index == ins_pos - 1 and attach_to_left:
                new_after = b.after_slot_index + 1
            else:
                new_after = b.after_slot_index
            if 0 <= new_after < len(cur_slots) - 1:
                rebuilt_b.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": cur_slots[new_after].morph_id,
                            "right_morph_id": cur_slots[new_after + 1].morph_id,
                        }
                    )
                )
        cur_bounds = rebuilt_b

    return tuple(cur_slots), tuple(cur_bounds)


def _dock_default_tones_on_inserted_vowels(
    slots: Sequence[SegSlot],
    tones: Sequence[ToneAuto],
    *,
    pre_slot_ids: set[str],
    form_id_fragment: str,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
) -> tuple[ToneAuto, ...]:
    """Dock a valid default active tone onto any epenthetic/separator vowel in omnisyllabic tonal forms."""
    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())

    pre_slots = [s for s in slots if s.slot_id in pre_slot_ids]
    if not _is_omnisyllabic_tonal_context(tones, pre_slots, eff_tone_map, eff_domain):
        return tuple(tones)

    docked_sids = {t.docked_nucleus_slot_id for t in tones if t.docked_nucleus_slot_id}
    new_v_slots = [
        s
        for s in slots
        if s.slot_id not in pre_slot_ids
        and s.slot_id not in docked_sids
        and get_feature_vector(s.symbol)["syllabic"] == "+"
    ]
    if not new_v_slots:
        return tuple(tones)

    t_spec = _pick_default_epenthetic_tone_spec(
        eff_tone_map,
        tone_targets_map=tone_targets_map,
        checked_tone_categories=eff_checked,
        existing_tones=tones,
    )
    if t_spec is None:
        return tuple(tones)

    tgts, chao, cat = t_spec
    out_tones = list(tones)
    used_tids = {t.tone_id for t in out_tones}
    for idx, v_slot in enumerate(new_v_slots):
        tid = f"T_{form_id_fragment}_sep_{idx}"
        while tid in used_tids:
            tid = f"{tid}_x"
        used_tids.add(tid)
        out_tones.append(
            ToneAuto(
                tone_id=tid,
                targets=tgts,
                docked_nucleus_slot_id=v_slot.slot_id,
                surface_chao=chao,
                tone_category=cat,
            )
        )
    slot_pos = {s.slot_id: idx for idx, s in enumerate(slots)}
    out_tones.sort(
        key=lambda t: (
            slot_pos.get(t.docked_nucleus_slot_id, len(slots))
            if t.docked_nucleus_slot_id is not None
            else len(slots) + 1
        )
    )
    return tuple(out_tones)


def _pick_declared_tone_spec_for_syllable(
    tone_realization_map: Mapping[str, str],
    *,
    is_checked: bool,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    existing_tones: Sequence[ToneAuto] = (),
) -> tuple[tuple[ToneLevelVal, ...], str, str] | None:
    """Deterministically pick a declared ``(targets, chao, category)`` matching checked vs smooth status."""
    valid_map = {
        cat: chao
        for cat, chao in sorted(tone_realization_map.items())
        if is_chao_tone_token(chao)
    }
    if not valid_map:
        return None
    checked_set = (set(checked_tone_categories) & set(valid_map)) | {
        c for c in valid_map if c.upper().startswith("D")
    }
    if is_checked and checked_set:
        pool = [(c, valid_map[c]) for c in sorted(checked_set)]
    else:
        smooth_pool = [(c, valid_map[c]) for c in sorted(valid_map) if c not in checked_set]
        pool = smooth_pool or [(c, valid_map[c]) for c in sorted(valid_map)]

    def _score(item: tuple[str, str]) -> tuple[int, float, str]:
        cat, chao = item
        lvls = parse_chao_tone(chao)
        spread = max(lvls) - min(lvls)
        mean_dist = abs((sum(lvls) / float(len(lvls))) - 3.0)
        return (spread, mean_dist, cat)

    best_cat, best_chao = min(pool, key=_score)
    tgts = (
        tone_targets_map[best_cat]
        if (tone_targets_map is not None and best_cat in tone_targets_map)
        else chao_to_targets(best_chao)
    )
    return tgts, best_chao, best_cat


def _dock_tones_on_fused_toneless_syllables(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    tones: Sequence[ToneAuto],
    *,
    form_id_fragment: str,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    morphs: Sequence[Morph] = (),
) -> tuple[tuple[ToneAuto, ...], tuple[str, ...]]:
    """Dock valid declared tones onto newly fused toneless syllables in equipollent systems (Iter-5 RCC.2 / Iter-14 SP-2c)."""
    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())

    if not is_equipollent_syllable_tone_system(eff_domain, eff_tone_map) or not eff_tone_map:
        return tuple(tones), ()

    tmp_form = WordForm.model_construct(
        form_id=f"F_{form_id_fragment}_ftchk",
        variety_id="N00",
        concept_id="C0",
        cell_id="citation",
        slots=tuple(slots),
        boundaries=tuple(boundaries),
        morphs=tuple(morphs),
        tones=tuple(tones),
        syllables=(),
        etymon_id="E0",
    )
    syl_form = (
        syllabify_word(tmp_form, grammar=grammar)
        if grammar is not None
        else syllabify_word(tmp_form)
    )
    slot_by_id = {s.slot_id: s for s in syl_form.slots}
    docked_sids = {t.docked_nucleus_slot_id for t in tones if t.docked_nucleus_slot_id}
    skip_overt_toneless = bool(
        morphs
        and inventory is not None
        and getattr(inventory, "affix_tone_policy", None) is AffixTonePolicy.TONELESS
    )
    overt_affix_mids = _overt_affix_morph_ids(syl_form) if skip_overt_toneless else frozenset()

    out_tones = list(tones)
    used_tids = {t.tone_id for t in out_tones}
    dock_notes: list[str] = []

    for syl_idx, syl in enumerate(syl_form.syllables):
        if not syl.nucleus_slot_ids:
            continue
        nuc_id = syl.nucleus_slot_ids[0]
        if nuc_id in docked_sids:
            continue
        if skip_overt_toneless and slot_by_id[nuc_id].morph_id in overt_affix_mids:
            continue
        has_coda = bool(syl.coda_slot_ids)
        is_checked = has_coda and _is_checked_coda_symbol(
            slot_by_id[syl.coda_slot_ids[-1]].symbol
        )
        t_spec = _pick_declared_tone_spec_for_syllable(
            eff_tone_map,
            is_checked=is_checked,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=eff_checked,
            existing_tones=out_tones,
        )
        if t_spec is None:
            continue
        tgts, chao, cat = t_spec
        tid = f"T_{form_id_fragment}_fus_{syl_idx}"
        while tid in used_tids:
            tid = f"{tid}_x"
        used_tids.add(tid)
        out_tones.append(
            ToneAuto(
                tone_id=tid,
                targets=tgts,
                docked_nucleus_slot_id=nuc_id,
                surface_chao=chao,
                tone_category=cat,
            )
        )
        docked_sids.add(nuc_id)
        dock_notes.append(f"fused_tone_dock:{cat}({chao})")

    if not dock_notes:
        return tuple(tones), ()

    slot_pos = {s.slot_id: idx for idx, s in enumerate(slots)}
    out_tones.sort(
        key=lambda t: (
            slot_pos.get(t.docked_nucleus_slot_id, len(slots))
            if t.docked_nucleus_slot_id is not None
            else len(slots) + 1
        )
    )
    return tuple(out_tones), tuple(dock_notes)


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
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    rng: np.random.Generator | None = None,
    available_vowels: Sequence[str] | None = None,
    available_consonants: Sequence[str] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    grammar: SyllabificationGrammar | None = None,
    boundary_symbol: Literal["-", "+"] = "-",
    morph_role: MorphRole | None = None,
) -> tuple[WordForm, tuple[str, ...]]:
    """Attach a ``-``-bounded (or isolating ``+``-bounded) prefix or suffix morph to ``form``."""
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

    eff_morph_role = morph_role if morph_role is not None else role
    affix_morph = Morph(
        morph_id=affix_mid,
        etymon_id=affix_etymon_id,
        role=eff_morph_role,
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
                    tone_domain=tone_domain,
                )
                if t_chao is not None and t_targets is not None:
                    chosen_spec = (t_targets, t_chao, t_cat)
            elif tone_realization_map:
                t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                    affix_policy=AffixTonePolicy.DEFAULT_LOW,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=checked_tone_categories,
                    tone_domain=tone_domain,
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
            symbol=boundary_symbol,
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
            symbol=boundary_symbol,
            after_slot_index=len(form.slots) - 1,
            left_morph_id=new_slots[len(form.slots) - 1].morph_id,
            right_morph_id=new_slots[len(form.slots)].morph_id,
        )
        new_boundaries = tuple(
            sorted(kept_bounds + [new_bound], key=lambda b: b.after_slot_index)
        )

    pre_seam_slot_ids = {s.slot_id for s in new_slots}
    if grammar is not None:
        before_viols = find_phonotactic_violations(form.slots, form.boundaries, grammar)
        after_viols = find_phonotactic_violations(new_slots, new_boundaries, grammar)
        if len(after_viols) > len(before_viols):
            new_slots, new_boundaries = _repair_seam_violations_preserving_morphs(
                new_slots,
                new_boundaries,
                grammar,
                available_vowels=available_vowels,
                form_id_fragment=safe_fid,
                prefer_morph_id=affix_mid,
            )

    new_tones = form.tones + tuple(extra_tones)
    if len(new_slots) > len(pre_seam_slot_ids):
        new_tones = _dock_default_tones_on_inserted_vowels(
            new_slots,
            new_tones,
            pre_slot_ids=pre_seam_slot_ids,
            form_id_fragment=safe_fid,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
        )
    new_stress_sid = form.lexical_stress_slot_id
    affix_seams = (
        {
            idx
            for idx in range(len(new_slots) - 1)
            if (new_slots[idx].morph_id == affix_mid) != (new_slots[idx + 1].morph_id == affix_mid)
        }
        if boundary_symbol == "-"
        else set()
    )
    if affix_seams:
        (
            new_slots,
            new_boundaries,
            new_morphs,
            new_tones,
            new_stress_sid,
            _,
        ) = resolve_seam_hiatus(
            new_slots,
            new_boundaries,
            new_morphs,
            new_tones,
            new_stress_sid,
            available_vowels=available_vowels,
            available_consonants=available_consonants,
            seam_indices=affix_seams,
        )

    # Iter-4 B4.3: 3-pass post-hiatus phonotactic seam repair across every clade-affixed form
    # (citation and all paradigm cells) so affixation + hiatus resolution NEVER leave #CC/coda violations.
    # Pass prefer_morph_id=None so stem-coda epenthesis attaches to the stem without mutating affix slots.
    if grammar is not None and find_phonotactic_violations(new_slots, new_boundaries, grammar):
        post_hiatus_sids = {s.slot_id for s in new_slots}
        new_slots, new_boundaries = _repair_seam_violations_preserving_morphs(
            new_slots,
            new_boundaries,
            grammar,
            available_vowels=available_vowels,
            form_id_fragment=f"{safe_fid}_post",
            prefer_morph_id=None,
            max_passes=3,
        )
        if len(new_slots) > len(post_hiatus_sids):
            new_tones = _dock_default_tones_on_inserted_vowels(
                new_slots,
                new_tones,
                pre_slot_ids=post_hiatus_sids,
                form_id_fragment=f"{safe_fid}_post",
                tone_realization_map=tone_realization_map,
                tone_targets_map=tone_targets_map,
                tone_domain=tone_domain,
                checked_tone_categories=checked_tone_categories,
            )

    new_form = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=new_slots,
        boundaries=new_boundaries,
        morphs=new_morphs,
        tones=new_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
        noise_channels=form.noise_channels,
        lexical_stress_slot_id=new_stress_sid,
        lexical_stress_syllable_index=form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        new_form = syllabify_fn(new_form)
    elif form.syllables:
        new_form = syllabify_word(new_form, grammar=grammar)
    return new_form, tuple(s.slot_id for s in new_slots if s.morph_id == affix_mid)


def _is_affix_skeleton_valid_for_grammar(
    skeleton: str,
    grammar: SyllabificationGrammar | None,
    *,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX],
) -> bool:
    """Return True iff an affix CV ``skeleton`` contains a vowel and respects ``grammar`` bounds."""
    _ = role
    if "V" not in skeleton:
        return False
    if grammar is None:
        return True
    if grammar.max_coda == 0 and not skeleton.endswith("V"):
        return False
    first_v = skeleton.find("V")
    if first_v > grammar.max_onset:
        return False
    return is_skeleton_licit_for_grammar(skeleton, grammar)


def _erode_donor_to_affix_segments(
    src_syms: Sequence[str],
    *,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX],
    available_consonants: frozenset[str],
    available_vowels: frozenset[str],
    grammar: SyllabificationGrammar | None = None,
) -> tuple[str, ...]:
    """Deterministically erode a lexical donor root into a 1-syllable peripheral affix (1..3 segs)."""
    if not src_syms:
        return ()

    canon_syms: list[str] = []
    tags: list[str] = []
    for raw in src_syms:
        sym = validate_bipa_token(raw, allow_chao_tone=False)
        canon_syms.append(sym)
        fv = get_feature_vector(sym)
        if fv["syllabic"] == "+" and sym in available_vowels:
            tags.append("V")
        elif fv["syllabic"] == "-" and sym in available_consonants:
            tags.append("C")
        else:
            tags.append("?")

    n = len(canon_syms)
    candidates: list[tuple[int, int, str, tuple[str, ...]]] = []
    for start in range(n):
        for length in (1, 2, 3):
            end = start + length
            if end > n:
                break
            sub_tags = tags[start:end]
            if "?" in sub_tags or sub_tags.count("V") != 1:
                continue
            pat = "".join(sub_tags)
            if not _is_affix_skeleton_valid_for_grammar(pat, grammar, role=role):
                continue
            candidates.append((start, end, pat, tuple(canon_syms[start:end])))

    if candidates:
        if role is MorphRole.PREFIX:
            pat_priority = {"CV": 0, "V": 1, "VC": 2, "CVC": 3, "CCV": 4, "VCC": 5}
            best = min(
                candidates,
                key=lambda item: (
                    0 if (item[0] == 0 and item[2] in {"CV", "V", "VC"}) else 1,
                    pat_priority.get(item[2], 6),
                    item[0],
                    len(item[3]),
                ),
            )
            return best[3]

        pat_priority_suf = {"CV": 0, "VC": 1, "V": 2, "CVC": 3, "CCV": 4, "VCC": 5}
        best = min(
            candidates,
            key=lambda item: (
                pat_priority_suf.get(item[2], 6),
                0 if item[1] == n else (1 if item[0] == 0 else 2),
                -item[0],
                len(item[3]),
            ),
        )
        return best[3]

    # Never erode to a bare consonant-only affix (prevents illegal #CC / CC# edge clusters).
    return ()


def _collect_live_coda_consonants(
    lexemes: Mapping[str, LexemeEntry],
    *,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> set[str]:
    """Return canonical consonant symbols currently attested in syllable codas across ``lexemes``."""
    live_codas: set[str] = set()
    eff_gram = grammar if grammar is not None else SyllabificationGrammar()
    for entry in lexemes.values():
        forms_to_scan: list[WordForm] = list(entry.citation_forms)
        if entry.paradigm is not None:
            forms_to_scan.extend(cell.form for cell in entry.paradigm.cells)
        for wf in forms_to_scan:
            if not wf.slots:
                continue
            syl_wf = (
                wf
                if wf.syllables
                else (
                    syllabify_fn(wf)
                    if syllabify_fn is not None
                    else syllabify_word(wf, grammar=eff_gram)
                )
            )
            slot_by_id = {sl.slot_id: sl for sl in syl_wf.slots}
            for syl in syl_wf.syllables:
                for cid in syl.coda_slot_ids:
                    c_slot = slot_by_id.get(cid)
                    if c_slot is not None:
                        sym = canonicalize_bipa_token(c_slot.symbol)
                        if get_feature_vector(sym)["syllabic"] == "-":
                            live_codas.add(sym)
    return live_codas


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
    grammaticalization_probability: float = 0.65,
    donor_lexemes: Mapping[str, LexemeEntry] | None = None,
    available_vowels: Sequence[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    is_isolating: bool = False,
    affix_tone_category: str | None = None,
    allowed_codas: Sequence[str] | None = None,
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

    grammaticalized = False
    gram_src_etymon_id: str | None = None
    gram_src_cid: str | None = None
    gram_src_form: str | None = None

    if affix_segments is not None:
        segs = tuple(validate_bipa_token(s, allow_chao_tone=False) for s in affix_segments)
        if not segs:
            return ParadigmEvolutionResult(lexemes=dict(lexemes))
    else:
        # Iter-18 SP-18.6b: Inspect live attested syllable codas across `lexemes` (citations ∪ cells)
        # intersected with `consonants` (and `allowed_codas` when set) so newly coined affixes never
        # resurrect extinct coda consonants (e.g., dead stop codas `-k`).
        avail_c_canon = {canonicalize_bipa_token(c) for c in consonants}
        live_coda_pool_set = (
            _collect_live_coda_consonants(lexemes, grammar=grammar, syllabify_fn=syllabify_fn)
            & avail_c_canon
        )
        if allowed_codas is not None:
            live_coda_pool_set &= {canonicalize_bipa_token(c) for c in allowed_codas}
        live_coda_pool = tuple(sorted(live_coda_pool_set))

        segs = ()
        if (
            donor_lexemes
            and float(grammaticalization_probability) > 0.0
            and float(rng.random()) < float(grammaticalization_probability)
        ):
            avail_c = frozenset(validate_bipa_token(c, allow_chao_tone=False) for c in consonants)
            avail_v = frozenset(validate_bipa_token(v, allow_chao_tone=False) for v in vowels)
            donor_keys = sorted(donor_lexemes)
            donor_weights: list[float] = []
            donor_extracts: list[tuple[tuple[str, ...], str, str]] = []
            for d_cid in donor_keys:
                d_entry = donor_lexemes[d_cid]
                d_root_morph, d_root_slots = _extract_root_slots_for_reduplication(
                    d_entry.citation_forms[0]
                )
                w = 1.0
                if d_entry.pos is PartOfSpeech.FUNCTION:
                    w *= 3.0
                if len(d_root_slots) <= 4:
                    w *= 2.0
                donor_weights.append(w)
                src_syms = tuple(
                    validate_bipa_token(s.symbol, allow_chao_tone=False) for s in d_root_slots
                )
                donor_extracts.append((src_syms, d_root_morph.etymon_id, d_entry.concept_id))

            probs = np.array(donor_weights, dtype=np.float64)
            probs /= float(np.sum(probs))
            picked_idx = int(rng.choice(len(donor_keys), p=probs))
            src_syms, src_etymon_id, src_cid = donor_extracts[picked_idx]
            eroded = _erode_donor_to_affix_segments(
                src_syms,
                role=chosen_role,
                available_consonants=avail_c,
                available_vowels=avail_v,
                grammar=grammar,
            )
            if (
                eroded
                and get_feature_vector(eroded[-1])["syllabic"] == "-"
                and canonicalize_bipa_token(eroded[-1]) not in live_coda_pool_set
            ):
                # Keep only live-attested (and allowed_codas-licensed) codas; trim extinct coda.
                trimmed = eroded[:-1]
                if trimmed and any(get_feature_vector(s)["syllabic"] == "+" for s in trimmed):
                    eroded = trimmed
                else:
                    eroded = ()
            if eroded:
                segs = eroded
                grammaticalized = True
                gram_src_etymon_id = src_etymon_id
                gram_src_cid = src_cid
                gram_src_form = "".join(src_syms)

        if not segs:
            allow_closed_affix = bool(live_coda_pool) and (grammar is None or grammar.max_coda >= 1)
            if is_isolating:
                raw_skels = ("CV", "CVC") if allow_closed_affix else ("CV",)
            else:
                if chosen_role is MorphRole.PREFIX or not allow_closed_affix:
                    raw_skels = ("CV", "V")
                else:
                    raw_skels = ("V", "CV", "VC")
            if grammar is not None:
                filtered_skels = tuple(
                    s
                    for s in raw_skels
                    if _is_affix_skeleton_valid_for_grammar(s, grammar, role=chosen_role)
                )
                if not filtered_skels:
                    filtered_skels = ("V",) if grammar.max_onset == 0 else ("CV", "V")
                skels = filtered_skels
            else:
                skels = raw_skels
            skel = skels[int(rng.integers(0, len(skels)))]
            segs = generate_phonotactic_segments(
                skel,
                consonants,
                vowels,
                rng,
                phonotactic=priors.phonotactic if priors is not None else None,
                grammar=grammar,
            )
            if (
                len(segs) >= 2
                and get_feature_vector(segs[-1])["syllabic"] == "-"
                and canonicalize_bipa_token(segs[-1]) not in live_coda_pool_set
            ):
                if live_coda_pool:
                    live_coda = live_coda_pool[int(rng.integers(0, len(live_coda_pool)))]
                    segs = (*segs[:-1], live_coda)
                else:
                    segs = segs[:-1]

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
    eff_domain: ToneDomain | None = (
        getattr(inventory, "tone_domain", None) if inventory is not None else None
    )
    if (
        eff_domain is ToneDomain.SYLLABLE_PRIVATIVE
        and eff_tone_map
        and not is_true_privative_zero_tone_system(eff_domain, eff_tone_map)
    ):
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
    if affix_tone_policy is not None:
        eff_policy = affix_tone_policy
    elif inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    elif eff_tone_map:
        eff_policy = AffixTonePolicy.DEFAULT_LOW
    else:
        eff_policy = AffixTonePolicy.TONELESS

    # Iter-5 RCC.2: In isolating / TONAL_SINOSPHERE systems, route clade_affixation as
    # tone-bearing `+` compounding (like Chinese 老-/阿-) carrying a valid declared tone
    # from node_tone_realizations (respecting checked D* vs smooth non-D*) rather than a
    # toneless hyphenated `-` affix!
    eff_boundary_sym: Literal["-", "+"] = "+" if is_isolating else "-"
    eff_morph_role: MorphRole = MorphRole.COMPOUND_STEM if is_isolating else chosen_role
    chosen_iso_tone_cat: str | None = None

    affix_slot_tones: dict[int, tuple[tuple[ToneLevelVal, ...], str, str | None]] | None = {}
    if eff_tone_map:
        if is_isolating:
            valid_tmap = {
                cat: chao
                for cat, chao in sorted(eff_tone_map.items())
                if is_chao_tone_token(chao)
            }
            if valid_tmap:
                checked_set = (set(eff_checked) & set(valid_tmap)) | {
                    c for c in valid_tmap if c.upper().startswith("D")
                }
                ends_checked = (
                    bool(segs)
                    and get_feature_vector(segs[-1])["syllabic"] == "-"
                    and _is_checked_coda_symbol(segs[-1])
                )
                if affix_tone_category is not None and affix_tone_category in valid_tmap:
                    chosen_iso_tone_cat = affix_tone_category
                else:
                    # Iter-18 SP-18.6b: Intersect tone_pool with live attested tone categories
                    # across `lexemes` (citations ∪ cells); use checked categories ONLY when
                    # the coined affix itself is checked AND that checked category is live-attested.
                    live_attested_tone_cats = (
                        set(collect_attested_tone_categories(lexemes)) & set(valid_tmap)
                    )
                    smooth_cats = sorted(c for c in valid_tmap if c not in checked_set)
                    live_checked = sorted(checked_set & live_attested_tone_cats)
                    live_smooth = sorted(c for c in smooth_cats if c in live_attested_tone_cats)
                    if ends_checked and live_checked:
                        tone_pool = live_checked
                    elif live_smooth:
                        tone_pool = live_smooth
                    elif live_attested_tone_cats:
                        tone_pool = smooth_cats or sorted(live_attested_tone_cats)
                    else:
                        tone_pool = smooth_cats or sorted(valid_tmap)
                    chosen_iso_tone_cat = tone_pool[int(rng.integers(0, len(tone_pool)))]
                iso_chao = valid_tmap[chosen_iso_tone_cat]
                iso_tgts = (
                    tone_targets_map[chosen_iso_tone_cat]
                    if (tone_targets_map is not None and chosen_iso_tone_cat in tone_targets_map)
                    else chao_to_targets(iso_chao)
                )
                for seg_idx, sym in enumerate(segs):
                    if get_feature_vector(sym)["syllabic"] == "+":
                        affix_slot_tones[seg_idx] = (iso_tgts, iso_chao, chosen_iso_tone_cat)
        elif eff_policy is AffixTonePolicy.TONELESS:
            affix_slot_tones = {}
        elif eff_policy is AffixTonePolicy.DEFAULT_LOW:
            t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                affix_policy=AffixTonePolicy.DEFAULT_LOW,
                tone_realization_map=eff_tone_map,
                tone_targets_map=tone_targets_map,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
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

    gram_note_suffix = f":gram_from={gram_src_etymon_id}" if grammaticalized and gram_src_etymon_id else ""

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
                    tone_domain=eff_domain,
                    checked_tone_categories=eff_checked,
                    rng=None,
                    available_vowels=vowels,
                    available_consonants=consonants,
                    syllabify_fn=syllabify_fn,
                    grammar=grammar,
                    boundary_symbol=eff_boundary_sym,
                    morph_role=eff_morph_role,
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
                        note=f"clade_{chosen_role.value}:{''.join(segs)}:added={','.join(added_sids)}{gram_note_suffix}",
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
                available_vowels=vowels,
                available_consonants=consonants,
                syllabify_fn=syllabify_fn,
                grammar=grammar,
                boundary_symbol=eff_boundary_sym,
                morph_role=eff_morph_role,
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
                    note=f"clade_{chosen_role.value}:{''.join(segs)}:added={','.join(added_sids)}{gram_note_suffix}",
                )
            )
            edge_counter += 1

    event_details: dict[str, str | int | float | bool | None] = {
        "operation": "clade_affixation",
        "role": chosen_role.value,
        "affix_etymon_id": affix_etymon_id,
        "affix_segments": " ".join(segs),
        "scope_kind": scope_kind,
        "affected_count": len(affected_concepts),
        "grammaticalized": grammaticalized,
        "boundary_symbol": eff_boundary_sym,
    }
    if is_isolating:
        event_details["isolating_compound"] = True
        if chosen_iso_tone_cat is not None:
            event_details["affix_tone_category"] = chosen_iso_tone_cat
    if grammaticalized:
        event_details["grammaticalized_from_etymon_id"] = gram_src_etymon_id
        event_details["grammaticalized_from_concept_id"] = gram_src_cid
        event_details["grammaticalized_source_form"] = gram_src_form

    events = (
        SimulationEventTruth(
            event_id=event_id,
            branch_id=branch_id,
            step_order=step_order,
            time_from_root_ky=time_from_root_ky,
            event_kind="morphology",
            affected_concept_ids=tuple(affected_concepts),
            affected_form_ids=tuple(affected_forms),
            details=event_details,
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


def _root_has_onset_consonant_and_vowel(form: WordForm) -> bool:
    """Return True iff ``form``'s primary root morph begins with a ``[-syllabic]`` onset consonant
    followed by a ``[+syllabic]`` nucleus (required for clean ``CV-`` partial reduplication).
    """
    _, root_slots = _extract_root_slots_for_reduplication(form)
    if len(root_slots) < 2:
        return False
    if get_feature_vector(root_slots[0].symbol)["syllabic"] != "-":
        return False
    return any(get_feature_vector(s.symbol)["syllabic"] == "+" for s in root_slots[1:])


def _insert_redup_slots_and_boundaries(
    form: WordForm,
    *,
    root_morph_id: str,
    redup_slots: Sequence[SegSlot],
    boundary_symbol: Literal["+", "-"],
    boundary_id: str,
    use_model_construct: bool = False,
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...], int]:
    """Insert ``redup_slots`` immediately before ``root_morph_id`` and shift boundaries."""
    root_slot_indices = [i for i, s in enumerate(form.slots) if s.morph_id == root_morph_id]
    insert_idx = root_slot_indices[0] if root_slot_indices else 0
    shift = len(redup_slots)
    new_slots = form.slots[:insert_idx] + tuple(redup_slots) + form.slots[insert_idx:]

    shifted_bounds: list[BoundarySlot] = []
    for b in form.boundaries:
        new_after = (
            b.after_slot_index
            if b.after_slot_index < insert_idx
            else b.after_slot_index + shift
        )
        if 0 <= new_after < len(new_slots) - 1:
            if use_model_construct:
                shifted_bounds.append(
                    BoundarySlot.model_construct(
                        boundary_id=b.boundary_id,
                        symbol=b.symbol,
                        after_slot_index=new_after,
                        left_morph_id=new_slots[new_after].morph_id,
                        right_morph_id=new_slots[new_after + 1].morph_id,
                    )
                )
            else:
                shifted_bounds.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": new_slots[new_after].morph_id,
                            "right_morph_id": new_slots[new_after + 1].morph_id,
                        }
                    )
                )

    redup_after = insert_idx + shift - 1
    if 0 <= redup_after < len(new_slots) - 1:
        if use_model_construct:
            redup_bound = BoundarySlot.model_construct(
                boundary_id=boundary_id,
                symbol=boundary_symbol,
                after_slot_index=redup_after,
                left_morph_id=new_slots[redup_after].morph_id,
                right_morph_id=new_slots[redup_after + 1].morph_id,
            )
        else:
            redup_bound = BoundarySlot(
                boundary_id=boundary_id,
                symbol=boundary_symbol,
                after_slot_index=redup_after,
                left_morph_id=new_slots[redup_after].morph_id,
                right_morph_id=new_slots[redup_after + 1].morph_id,
            )
        new_boundaries = tuple(
            sorted([redup_bound] + shifted_bounds, key=lambda b: b.after_slot_index)
        )
    else:
        new_boundaries = tuple(sorted(shifted_bounds, key=lambda b: b.after_slot_index))

    return new_slots, new_boundaries, insert_idx


def _build_redup_slots_boundaries(
    form: WordForm,
    *,
    mode: Literal["partial_cv", "full"],
    boundary_symbol: Literal["+", "-"],
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...]]:
    """Pure, zero-RNG helper returning the exact post-reduplication ``(slots, boundaries)``.

    Mirrors ``_reduplicate_word_form`` without constructing a ``WordForm`` or invoking
    ``syllabify_word``.
    """
    if not form.slots:
        return form.slots, form.boundaries
    root_morph, root_slots = _extract_root_slots_for_reduplication(form)
    src_slots = _select_reduplicant_source_slots(root_slots, mode)
    if not src_slots:
        return form.slots, form.boundaries

    existing_mids = {m.morph_id for m in form.morphs}
    redup_mid = "__probe_redup_m"
    while redup_mid in existing_mids:
        redup_mid = f"{redup_mid}_x"

    existing_sids = {s.slot_id for s in form.slots}
    redup_slots: list[SegSlot] = []
    for idx, src in enumerate(src_slots):
        new_sid = f"__probe_redup_s_{idx}"
        while new_sid in existing_sids:
            new_sid = f"{new_sid}_x"
        existing_sids.add(new_sid)
        redup_slots.append(
            SegSlot.model_construct(
                slot_id=new_sid,
                symbol=src.symbol,
                morph_id=redup_mid,
                origin_etymon_id=src.origin_etymon_id or root_morph.etymon_id,
                is_borrowed=src.is_borrowed,
                features=src.features,
            )
        )

    existing_bids = {b.boundary_id for b in form.boundaries}
    new_bid = "__probe_redup_b"
    while new_bid in existing_bids:
        new_bid = f"{new_bid}_x"

    new_slots, new_boundaries, _ = _insert_redup_slots_and_boundaries(
        form,
        root_morph_id=root_morph.morph_id,
        redup_slots=redup_slots,
        boundary_symbol=boundary_symbol,
        boundary_id=new_bid,
        use_model_construct=True,
    )
    return new_slots, new_boundaries


def _count_disallowed_coda_slots(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    grammar: SyllabificationGrammar,
    allowed_codas_canonical: frozenset[str],
) -> int:
    """Count coda slots whose canonical BIPA symbol lies outside ``allowed_codas_canonical``."""
    if not slots:
        return 0
    slot_by_id = {s.slot_id: s for s in slots}
    bad = 0
    for start, end in _domain_spans_from_parts(len(slots), boundaries, grammar):
        syls = _syllabify_domain(
            domain_slots=slots[start:end],
            grammar=grammar,
            stress_system="none",
            docked_tone_by_slot={},
            start_syllable_index=0,
        )
        for syl in syls:
            for c_sid in syl.coda_slot_ids:
                c_slot = slot_by_id.get(c_sid)
                if (
                    c_slot is not None
                    and canonicalize_bipa_token(c_slot.symbol) not in allowed_codas_canonical
                ):
                    bad += 1
    return bad


def _entry_eligible_for_reduplication(
    entry: LexemeEntry,
    *,
    mode: Literal["partial_cv", "full"],
    boundary_symbol: Literal["+", "-"],
    grammar: SyllabificationGrammar | None,
    allowed_codas: Collection[str] | None = None,
) -> bool:
    """Return True iff every surface form of ``entry`` can be reduplicated without introducing
    phonotactic cluster violations or unlicensed codas (zero RNG draws).
    """
    forms: tuple[WordForm, ...] = (
        tuple(cell.form for cell in entry.paradigm.cells)
        if entry.paradigm is not None
        else (entry.citation_forms[0],)
    )
    if mode == "partial_cv" and not all(
        _root_has_onset_consonant_and_vowel(f) for f in forms
    ):
        return False

    if grammar is None and allowed_codas is None:
        return True

    allowed_codas_canonical: frozenset[str] | None = (
        frozenset(canonicalize_bipa_token(c) for c in allowed_codas)
        if allowed_codas is not None
        else None
    )
    eff_coda_grammar = grammar if grammar is not None else SyllabificationGrammar()

    for f in forms:
        new_slots, new_boundaries = _build_redup_slots_boundaries(
            f,
            mode=mode,
            boundary_symbol=boundary_symbol,
        )
        if grammar is not None:
            before_viols = find_phonotactic_violations(f.slots, f.boundaries, grammar)
            after_viols = find_phonotactic_violations(new_slots, new_boundaries, grammar)
            if len(after_viols) > len(before_viols):
                return False
        if allowed_codas_canonical is not None:
            before_bad_codas = _count_disallowed_coda_slots(
                f.slots,
                f.boundaries,
                eff_coda_grammar,
                allowed_codas_canonical,
            )
            after_bad_codas = _count_disallowed_coda_slots(
                new_slots,
                new_boundaries,
                eff_coda_grammar,
                allowed_codas_canonical,
            )
            if after_bad_codas > before_bad_codas:
                return False

    return True


def _entry_eligible_for_partial_cv(entry: LexemeEntry) -> bool:
    """Return True iff every surface form of ``entry`` has a C-initial root eligible for ``partial_cv``."""
    return _entry_eligible_for_reduplication(
        entry,
        mode="partial_cv",
        boundary_symbol="-",
        grammar=None,
    )


def _reduplicate_word_form(
    form: WordForm,
    *,
    mode: Literal["partial_cv", "full"],
    new_form_id: str,
    syllabify_fn: SyllabifyFn | None = None,
    grammar: SyllabificationGrammar | None = None,
    boundary_symbol: Literal["+", "-"] | None = None,
    is_isolating: bool = False,
    tone_domain: ToneDomain | None = None,
) -> tuple[WordForm, tuple[str, ...], tuple[str, ...]]:
    """Attach a ``MorphRole.REDUPLICANT`` prefix copy immediately before ``form``'s root morph."""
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

    existing_bids = {b.boundary_id for b in form.boundaries}
    new_bid = f"B_{safe_fid}_redup"
    while new_bid in existing_bids:
        new_bid = f"{new_bid}_x"
    # Iter-9 Fix 4(a): Use `+` boundary whenever isolating or omnisyllabic_contour (or full reduplication).
    if boundary_symbol is not None:
        boundary_sym: Literal["+", "-"] = boundary_symbol
    elif mode == "full" or is_isolating or tone_domain is ToneDomain.OMNISYLLABIC_CONTOUR:
        boundary_sym = "+"
    else:
        boundary_sym = "-"

    # Iter-9 Fix 4(b): Insert prefixal reduplicant immediately before the ROOT morph
    # (not blindly at slot 0 outside an earlier prefix / isolating compound stem).
    new_slots, new_boundaries, insert_idx = _insert_redup_slots_and_boundaries(
        form,
        root_morph_id=root_morph.morph_id,
        redup_slots=redup_slots,
        boundary_symbol=boundary_sym,
        boundary_id=new_bid,
        use_model_construct=False,
    )

    root_m_pos = next(
        (i for i, m in enumerate(form.morphs) if m.morph_id == root_morph.morph_id),
        0,
    )
    new_morphs = form.morphs[:root_m_pos] + (redup_morph,) + form.morphs[root_m_pos:]

    prefix_sids = {s.slot_id for s in form.slots[:insert_idx]}
    pre_tones = tuple(t for t in form.tones if t.docked_nucleus_slot_id in prefix_sids)
    post_tones = tuple(t for t in form.tones if t.docked_nucleus_slot_id not in prefix_sids)
    new_tones = pre_tones + tuple(redup_tones) + post_tones

    # Iter-9 Fix 4(b): Shift lexical_stress_syllable_index by the number of syllables inserted
    # before the stressed syllable.
    new_lex_stress_idx = form.lexical_stress_syllable_index
    if new_lex_stress_idx is not None:
        if form.syllables:
            syls_before_insert = sum(
                1
                for syl in form.syllables
                if all(sid in prefix_sids for sid in syl.all_slot_ids())
            )
        else:
            syls_before_insert = sum(
                1
                for s in form.slots[:insert_idx]
                if get_feature_vector(s.symbol)["syllabic"] == "+"
            )
        redup_syl_count = sum(
            1 for s in redup_slots if get_feature_vector(s.symbol)["syllabic"] == "+"
        )
        if redup_syl_count == 0 and redup_slots:
            redup_syl_count = 1
        if new_lex_stress_idx >= syls_before_insert:
            new_lex_stress_idx = new_lex_stress_idx + redup_syl_count

    rebuilt = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=new_slots,
        boundaries=new_boundaries,
        morphs=new_morphs,
        tones=new_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
        noise_channels=form.noise_channels,
        lexical_stress_slot_id=form.lexical_stress_slot_id,
        lexical_stress_syllable_index=new_lex_stress_idx,
    )
    if syllabify_fn is not None:
        rebuilt = syllabify_fn(rebuilt)
    elif form.syllables:
        rebuilt = (
            syllabify_word(rebuilt, grammar=grammar)
            if grammar is not None
            else syllabify_word(rebuilt)
        )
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
    grammaticalization_probability: float = 0.65,
    donor_lexemes: Mapping[str, LexemeEntry] | None = None,
    available_vowels: Sequence[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    is_isolating: bool = False,
    affix_tone_category: str | None = None,
    allowed_codas: Collection[str] | None = None,
    tone_domain: ToneDomain | None = None,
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

    redup_boundary_sym: Literal["+", "-"] = (
        "+"
        if (
            chosen_mode == "full"
            or is_isolating
            or tone_domain is ToneDomain.OMNISYLLABIC_CONTOUR
        )
        else "-"
    )

    # Iter-9 Fix 4(c) + Iter-17b (`SP-Iter17b`): Require C-initial root morph for `partial_cv`
    # and reject candidates where inserting the reduplicant + boundary introduces phonotactic
    # cluster violations (e.g., `k i r k + k i r k - a q` creating coda_cluster `-rk` under
    # max_coda=1, or root-initial clusters exposed after `+`) or unlicensed codas.
    if target_concept_ids is not None:
        selected = [
            cid
            for cid in target_concept_ids
            if cid in lexemes
            and _entry_eligible_for_reduplication(
                lexemes[cid],
                mode=chosen_mode,
                boundary_symbol=redup_boundary_sym,
                grammar=grammar,
                allowed_codas=allowed_codas,
            )
        ]
    else:
        # Avoid re-reduplicating forms that already have a reduplicant morph.
        eligible = sorted(
            cid
            for cid, ent in lexemes.items()
            if not any(m.role is MorphRole.REDUPLICANT for m in ent.citation_forms[0].morphs)
            and _entry_eligible_for_reduplication(
                ent,
                mode=chosen_mode,
                boundary_symbol=redup_boundary_sym,
                grammar=grammar,
                allowed_codas=allowed_codas,
            )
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
                    grammar=grammar,
                    boundary_symbol=redup_boundary_sym,
                    is_isolating=is_isolating,
                    tone_domain=tone_domain,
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
                grammar=grammar,
                boundary_symbol=redup_boundary_sym,
                is_isolating=is_isolating,
                tone_domain=tone_domain,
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
                "boundary_symbol": redup_boundary_sym,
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


def _fuse_word_form_boundaries_with_notes(
    form: WordForm,
    *,
    boundary_symbol: Literal["+", "-", "any"] = "any",
    new_form_id: str,
    available_vowels: Sequence[str] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    grammar: SyllabificationGrammar | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
) -> tuple[WordForm, tuple[BoundarySlot, ...], tuple[str, ...]]:
    """Remove matching ``BoundarySlot``s, mark newly fused non-root morphs ``lexicalized=True``, and repair seams."""
    if not form.boundaries:
        return form, (), ()

    kept: list[BoundarySlot] = []
    removed: list[BoundarySlot] = []
    for b in form.boundaries:
        if boundary_symbol == "any" or b.symbol == boundary_symbol:
            removed.append(b)
        else:
            kept.append(b)

    if not removed:
        return form, (), ()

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

    fused_boundary_mids: set[str] = set()
    for b in removed:
        if 0 <= b.after_slot_index < len(form.slots) - 1:
            fused_boundary_mids.add(form.slots[b.after_slot_index].morph_id)
            fused_boundary_mids.add(form.slots[b.after_slot_index + 1].morph_id)
        else:
            fused_boundary_mids.add(b.left_morph_id)
            fused_boundary_mids.add(b.right_morph_id)

    # Mark every non-root morph whose separating boundary was fused as lexicalized=True
    # while keeping Morph.role 100% intact for downstream morpheme-boundary evaluators.
    updated_morphs: tuple[Morph, ...] = tuple(
        (
            m.model_copy(update={"lexicalized": True})
            if (m.morph_id in fused_boundary_mids and m.role is not MorphRole.ROOT)
            else m
        )
        for m in form.morphs
    )

    safe_fid = sanitize_id_fragment(new_form_id)
    fused_slots = form.slots
    fused_boundaries = aligned_kept
    pre_repair_slot_ids = {s.slot_id for s in fused_slots}
    if (
        grammar is not None
        and any(b.symbol == "+" for b in removed)
        and find_phonotactic_violations(fused_slots, fused_boundaries, grammar)
    ):
        fused_slots, fused_boundaries = _repair_seam_violations_preserving_morphs(
            fused_slots,
            fused_boundaries,
            grammar,
            available_vowels=available_vowels,
            form_id_fragment=safe_fid,
        )

    fused_tones = _dock_default_tones_on_inserted_vowels(
        fused_slots,
        form.tones,
        pre_slot_ids=pre_repair_slot_ids,
        form_id_fragment=safe_fid,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_domain=tone_domain,
        checked_tone_categories=checked_tone_categories,
        inventory=inventory,
    )

    remaining_b_pos = {b.after_slot_index for b in fused_boundaries}
    fused_seams = {
        idx
        for idx in range(len(fused_slots) - 1)
        if fused_slots[idx].morph_id != fused_slots[idx + 1].morph_id
        and idx not in remaining_b_pos
    }
    fused_stress_sid = form.lexical_stress_slot_id
    hiatus_notes: tuple[str, ...] = ()
    if fused_seams:
        avail_c_fuse = (
            tuple(getattr(inventory, "consonants", ()))
            if inventory is not None
            else None
        )
        (
            fused_slots,
            fused_boundaries,
            updated_morphs,
            fused_tones,
            fused_stress_sid,
            hiatus_notes,
        ) = resolve_seam_hiatus(
            fused_slots,
            fused_boundaries,
            updated_morphs,
            fused_tones,
            fused_stress_sid,
            available_vowels=available_vowels,
            available_consonants=avail_c_fuse,
            seam_indices=fused_seams,
        )
    if (
        grammar is not None
        and (bool(hiatus_notes) or any(b.symbol == "+" for b in removed))
        and find_phonotactic_violations(fused_slots, fused_boundaries, grammar)
    ):
        pre_post_sids = {s.slot_id for s in fused_slots}
        fused_slots, fused_boundaries = _repair_seam_violations_preserving_morphs(
            fused_slots,
            fused_boundaries,
            grammar,
            available_vowels=available_vowels,
            form_id_fragment=f"{safe_fid}_pf",
            max_passes=3,
        )
        if len(fused_slots) > len(pre_post_sids):
            fused_tones = _dock_default_tones_on_inserted_vowels(
                fused_slots,
                fused_tones,
                pre_slot_ids=pre_post_sids,
                form_id_fragment=f"{safe_fid}_pf",
                tone_realization_map=tone_realization_map,
                tone_targets_map=tone_targets_map,
                tone_domain=tone_domain,
                checked_tone_categories=checked_tone_categories,
                inventory=inventory,
            )

    # Iter-5 RCC.2: Across ALL presets with ToneDomain.OMNISYLLABIC_CONTOUR, whenever fusing
    # boundaries into a single phonological word, immediately dock a valid declared tone from
    # node_tone_realizations (respecting checked D* vs smooth non-D*) onto any newly fused
    # toneless non-ə/ɨ syllable inside the logged EVT_FUSION event!
    fused_tones, fusion_tone_notes = _dock_tones_on_fused_toneless_syllables(
        fused_slots,
        fused_boundaries,
        fused_tones,
        form_id_fragment=safe_fid,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_domain=tone_domain,
        checked_tone_categories=checked_tone_categories,
        inventory=inventory,
        grammar=grammar,
        morphs=updated_morphs,
    )
    if fusion_tone_notes:
        hiatus_notes = hiatus_notes + fusion_tone_notes

    fused = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=fused_slots,
        boundaries=fused_boundaries,
        morphs=updated_morphs,
        tones=fused_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
        noise_channels=form.noise_channels,
        lexical_stress_slot_id=fused_stress_sid,
        lexical_stress_syllable_index=form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        fused = syllabify_fn(fused)
    elif grammar is not None or form.syllables:
        fused = (
            syllabify_word(fused, grammar=grammar)
            if grammar is not None
            else syllabify_word(fused)
        )
    fused = absorb_fused_vowelless_toned_coda_remnants(fused)
    return fused, tuple(removed), hiatus_notes


def fuse_word_form_boundaries(
    form: WordForm,
    *,
    boundary_symbol: Literal["+", "-", "any"] = "any",
    new_form_id: str,
    available_vowels: Sequence[str] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    grammar: SyllabificationGrammar | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
) -> tuple[WordForm, tuple[BoundarySlot, ...]]:
    """Remove matching ``BoundarySlot``s from ``form`` while keeping ``SegSlot.morph_id`` intact.

    Marks newly fused non-root morphs ``lexicalized=True`` (keeping ``Morph.role`` intact),
    resolves identical ``V_i + V_i`` or ``VVV+`` seam hiatus deterministically, repairs
    newly exposed ``+`` compound cluster violations under ``grammar`` with default tone
    docking in omnisyllabic tonal systems, and resyllabifies under ``grammar``.
    """
    fused, removed, _ = _fuse_word_form_boundaries_with_notes(
        form,
        boundary_symbol=boundary_symbol,
        new_form_id=new_form_id,
        available_vowels=available_vowels,
        syllabify_fn=syllabify_fn,
        grammar=grammar,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_domain=tone_domain,
        checked_tone_categories=checked_tone_categories,
        inventory=inventory,
    )
    return fused, removed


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
    grammaticalization_probability: float = 0.65,
    donor_lexemes: Mapping[str, LexemeEntry] | None = None,
    available_vowels: Sequence[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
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
                fused_form, removed, h_notes = _fuse_word_form_boundaries_with_notes(
                    cell.form,
                    boundary_symbol=boundary_symbol,
                    new_form_id=new_fid,
                    available_vowels=available_vowels,
                    syllabify_fn=syllabify_fn,
                    grammar=grammar,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    tone_domain=tone_domain,
                    checked_tone_categories=checked_tone_categories,
                    inventory=inventory,
                )
                if removed:
                    fused_any = True
                    for b in removed:
                        removed_symbols.add(b.symbol)
                    new_cells.append(cell.model_copy(update={"form": fused_form}))
                    affected_forms.append(fused_form.form_id)
                    h_suffix = f";{';'.join(h_notes)}" if h_notes else ""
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
                            note=f"fused_boundaries:{','.join(b.symbol for b in removed)}{h_suffix}",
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
            fused_form, removed, h_notes = _fuse_word_form_boundaries_with_notes(
                old_form,
                boundary_symbol=boundary_symbol,
                new_form_id=new_fid,
                available_vowels=available_vowels,
                syllabify_fn=syllabify_fn,
                grammar=grammar,
                tone_realization_map=tone_realization_map,
                tone_targets_map=tone_targets_map,
                tone_domain=tone_domain,
                checked_tone_categories=checked_tone_categories,
                inventory=inventory,
            )
            if removed:
                for b in removed:
                    removed_symbols.add(b.symbol)
                updated[cid] = entry.model_copy(
                    update={"citation_forms": (fused_form,) + entry.citation_forms[1:]}
                )
                affected_concepts.append(cid)
                affected_forms.append(fused_form.form_id)
                h_suffix = f";{';'.join(h_notes)}" if h_notes else ""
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
                        note=f"fused_boundaries:{','.join(b.symbol for b in removed)}{h_suffix}",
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
