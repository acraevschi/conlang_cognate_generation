"""Calibrated micro-noise: lexical diffusion exceptions, sporadic mutations, and leaf fieldwork slips.

Supports all three presets in ``NoiseLevel``:
- ``STERILE``: strict ``0.0%`` noise (zero skips, zero sporadic mutations, zero slips).
- ``LIGHT_DEFAULT``: ~``2.5%`` affected leaf word forms across lexical diffusion,
  sporadic mutations, and fieldwork transcription slips.
- ``FIELDWORK_NOISY``: ~``8.0%`` affected leaf word forms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Final, Literal

import numpy as np

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    sanitize_id_fragment,
)
from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    STANDARD_NATURAL_CLASSES,
    canonicalize_bipa_token,
    feature_distance,
    format_chao_tone,
    get_feature_vector,
    is_known_bipa_segment,
    matches_feature_bundle,
    parse_chao_tone,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import LARYNGEAL_SYMBOLS
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import (
    NoiseLevel,
    NonEmptyStr,
    RuleFamily,
    SynthPhyloModel,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import NoiseConfig
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
from conlang_cognate_generation.schemas.word_state import (
    DerivationEdge,
    EdgeTag,
    LexemeEntry,
    ParadigmCell,
    ToneAuto,
    WordForm,
)

# Canonical Miller-Nicely perceptual confusion sets (place, voicing, manner/diacritic, vowels).
_MILLER_NICELY_NEIGHBORS: Final[dict[str, tuple[str, ...]]] = {
    # Voicing & place stop confusions
    "p": ("b", "t", "k", "pʰ", "f"),
    "b": ("p", "d", "g", "β", "v"),
    "t": ("d", "p", "k", "tʰ", "t̪"),
    "d": ("t", "b", "g", "d̪", "ɾ"),
    "k": ("g", "t", "p", "kʰ", "q"),
    "g": ("k", "d", "b", "ɣ", "ɢ"),
    "q": ("k", "ɢ", "qʰ", "χ"),
    "ʔ": ("h", "k", "t"),
    # Fricatives & sibilants (high place confusion in Miller-Nicely 1955)
    "f": ("θ", "v", "ɸ", "p", "s"),
    "v": ("ð", "f", "β", "b", "z"),
    "θ": ("f", "s", "ð", "t̪"),
    "ð": ("v", "z", "θ", "d̪"),
    "s": ("ʃ", "z", "θ", "ts", "sʰ"),
    "z": ("ʒ", "s", "ð", "dz"),
    "ʃ": ("s", "ɕ", "ʒ", "tʃ"),
    "ʒ": ("z", "ʑ", "ʃ", "dʒ"),
    "x": ("χ", "h", "ɣ", "k"),
    "ɣ": ("ʁ", "x", "g"),
    "h": ("x", "ɦ", "ʔ"),
    # Nasals & liquids
    "m": ("n", "ŋ", "b"),
    "n": ("m", "ɲ", "ŋ", "d", "l"),
    "ɲ": ("n", "ŋ", "j"),
    "ŋ": ("n", "m", "ɲ", "g"),
    "l": ("r", "ɾ", "ɭ", "n"),
    "r": ("ɾ", "l", "ɹ", "ʀ"),
    "ɾ": ("r", "d", "l"),
    # Glides (strictly non-syllabic perceptual neighbors; no cross-syllabic vowels)
    "w": ("ʋ", "β", "j"),
    "j": ("ʝ", "ɲ", "w"),
    # Vowels (height / tenseness / rounding / length diacritic slips)
    "i": ("ɪ", "e", "y", "iː"),
    "ɪ": ("i", "e", "ɛ"),
    "e": ("ɛ", "i", "ɪ", "eː", "ø"),
    "ɛ": ("e", "æ", "a", "ə"),
    "æ": ("ɛ", "a", "ɑ"),
    "a": ("ɑ", "ɐ", "ɛ", "aː", "a\u0303"),
    "ɑ": ("a", "ɒ", "ɔ", "ɑː"),
    "ɔ": ("o", "ɑ", "ʌ", "ɔː"),
    "o": ("ɔ", "u", "ʊ", "oː", "ø"),
    "ʊ": ("u", "o", "ɔ"),
    "u": ("ʊ", "o", "y", "ɯ", "uː"),
    "y": ("i", "u", "ø", "ʏ"),
    "ø": ("e", "o", "y", "œ"),
    "ə": ("ɐ", "ɛ", "ʌ", "ɨ"),
    "ɨ": ("i", "ɯ", "ə"),
    "ɯ": ("u", "ɨ", "ɤ"),
}

_LIQUID_BUNDLE = STANDARD_NATURAL_CLASSES["LIQUID"]


class NoiseApplicationResult(SynthPhyloModel):
    """Result bundle returned by sporadic branch mutation or leaf transcription noise."""

    lexemes: dict[NonEmptyStr, LexemeEntry]
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()


_REDUCTIVE_OPERATIONS: Final[frozenset[str]] = frozenset(
    {"delete", "coalesce", "compensatory_lengthening"}
)


def diffusion_uniform_for_lexeme(
    master_seed: int,
    branch_id: str,
    rule_id: str,
    lexeme_id: str,
) -> float:
    """Stateless SHA-256 uniform draw in ``[0, 1)`` for CRN-safe lexeme diffusion decisions."""
    key = f"{int(master_seed)}|diff|{branch_id}|{rule_id}|{lexeme_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def should_skip_lexeme_diffusion(
    noise_config: NoiseConfig,
    stability_gamma: float,
    *,
    master_seed: int,
    branch_id: str,
    rule_id: str,
    lexeme_id: str,
    rule_family: RuleFamily | str,
    operation: str,
    is_latent: bool = False,
    marked_cluster_output: bool = False,
    rate_scale: float = 1.0,
) -> bool:
    """CRN-safe, paradigm-coherent, Bybee-signed lexical diffusion exception decision.

    - Clamps non-core pool items to ``gamma_eff = 1.0`` and core items to ``max(0.45, gamma)``.
    - Reductive rules (``delete``, ``coalesce``, ``compensatory_lengthening``, ``LENITION``):
      skip *less* on high-frequency core words (low ``gamma_eff``) and *more* on low-frequency
      words or when the rule output produces a marked cluster.
    - Non-reductive rules (``FORTITION``, ``EPENTHESIS``, ``VOWEL_SHIFT``, ``PALATALIZATION``,
      ``MERGER_SPLIT``, ``ASSIMILATION``): skip *more* on high-frequency core words.
    - Uses a fixed constant normalizer (zero cross-word summation) and a stateless SHA-256
      uniform per ``(master_seed, branch_id, rule_id, lexeme_id)`` so Track A/B/C stay 100%
      CRN-invariant and all paradigm cells of one lexeme move coherently.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return False
    base = float(noise_config.lexical_diffusion_exception_rate) * float(rate_scale)
    if base <= 0.0:
        return False

    gamma_eff = 1.0 if is_latent else max(0.45, float(stability_gamma))
    fam_str = rule_family.value if isinstance(rule_family, RuleFamily) else str(rule_family)
    is_reductive = (operation in _REDUCTIVE_OPERATIONS) or (fam_str == RuleFamily.LENITION.value)

    if is_reductive:
        # Low gamma_eff (high frequency) -> smaller modulation -> fewer skips.
        raw_mod = math.sqrt(gamma_eff)
        modulation = min(1.65, max(0.60, raw_mod))
        if marked_cluster_output:
            modulation = min(2.2, modulation * 1.45)
        fixed_norm = 0.96
    else:
        # Low gamma_eff (high frequency) -> larger modulation -> more skips.
        raw_mod = 1.0 / math.sqrt(gamma_eff)
        modulation = min(1.65, max(0.60, raw_mod))
        fixed_norm = 0.94

    p_skip = min(0.50, max(0.0, base * modulation * fixed_norm))
    u = diffusion_uniform_for_lexeme(master_seed, branch_id, rule_id, lexeme_id)
    return u < p_skip


def should_skip_rule_diffusion(
    noise_config: NoiseConfig,
    stability_gamma: float,
    rng: np.random.Generator,
) -> bool:
    """Frequency/stability-modulated lexical diffusion rule-skip decision.

    Returns ``False`` deterministically under ``NoiseLevel.STERILE`` (or when
    ``lexical_diffusion_exception_rate == 0.0``). Under noisy presets, ultra-stable
    high-frequency items (low ``stability_gamma``) exhibit slightly higher exception
    probability, centered around ``noise_config.lexical_diffusion_exception_rate``.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return False
    base = float(noise_config.lexical_diffusion_exception_rate)
    if base <= 0.0:
        return False

    gamma = max(0.25, float(stability_gamma))
    # Bounded modulation centered near 1.0 at median gamma ~= 1.0.
    modulation = min(2.0, max(0.4, 1.0 / math.sqrt(gamma)))
    p_skip = min(0.5, base * modulation)
    return float(rng.random()) < p_skip


def perturb_chao_tone_slip(
    surface_chao: str,
    rng: np.random.Generator,
) -> str:
    """Perturb one superscript Chao pitch digit by ±1 (preserving valid 1–3 digit contours)."""
    levels = list(parse_chao_tone(surface_chao))
    idx = int(rng.integers(0, len(levels)))
    lvl = levels[idx]
    if lvl == 1:
        delta = 1
    elif lvl == 5:
        delta = -1
    else:
        delta = -1 if float(rng.random()) < 0.5 else 1
    levels[idx] = lvl + delta
    return format_chao_tone(levels)


def sample_miller_nicely_confusion(
    symbol: str,
    rng: np.random.Generator,
    *,
    inventory: Sequence[str] | None = None,
) -> str:
    """Sample a perceptually confusable canonical BIPA segment (place/voicing/vowel/diacritic slip)."""
    canon = validate_bipa_token(symbol, allow_chao_tone=False)
    fv = get_feature_vector(canon)
    is_vowel = fv["syllabic"] == "+"

    # 1. Start from Miller-Nicely curated perceptual neighbors of matching syllabicity.
    curated: list[str] = []
    for cand in _MILLER_NICELY_NEIGHBORS.get(canon, ()):
        c_norm = canonicalize_bipa_token(cand)
        if c_norm != canon and is_known_bipa_segment(c_norm):
            if (get_feature_vector(c_norm)["syllabic"] == "+") == is_vowel:
                curated.append(c_norm)

    # 2. If inventory is provided, prioritize inventory-internal close neighbors + diacritic slips.
    inv_neighbors: list[tuple[float, str]] = []
    if inventory is not None:
        clean_inv = sorted({canonicalize_bipa_token(s) for s in inventory if is_known_bipa_segment(s)})
        for cand in clean_inv:
            if cand == canon:
                continue
            if (get_feature_vector(cand)["syllabic"] == "+") != is_vowel:
                continue
            d = feature_distance(canon, cand)
            if d <= 0.25:
                inv_neighbors.append((d, cand))
        inv_neighbors.sort(key=lambda item: (item[0], item[1]))

    # Blend curated Miller-Nicely confusions (including subtle diacritic slips like a->aː, p->pʰ)
    # with close inventory neighbors.
    candidates: list[str] = []
    seen: set[str] = set()
    for _, cand in inv_neighbors[:4]:
        if cand not in seen:
            seen.add(cand)
            candidates.append(cand)
    for cand in curated:
        if cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    if not candidates:
        # Nearest same-class segment across the full BIPA closure.
        scored = [
            (feature_distance(canon, seg), seg)
            for seg in ALL_BIPA_SEGMENTS
            if seg != canon and (get_feature_vector(seg)["syllabic"] == "+") == is_vowel
        ]
        scored.sort(key=lambda item: (item[0], item[1]))
        candidates = [seg for _, seg in scored[:5]]

    # Weight exponentially toward smaller perceptual feature distance.
    dists = np.array([feature_distance(canon, c) for c in candidates], dtype=np.float64)
    weights = np.exp(-8.0 * dists)
    weights /= float(np.sum(weights))
    return candidates[int(rng.choice(len(candidates), p=weights))]


def _mutate_form_sporadically(
    form: WordForm,
    *,
    new_form_id: str,
    inventory: Sequence[str] | None,
    rng: np.random.Generator,
    kind: Literal["metathesis", "liquid_dissimilation", "auto"] = "auto",
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, str, tuple[str, ...], tuple[str, ...]] | None:
    """Apply either liquid dissimilation or adjacent stem metathesis to ``form``.

    When ``grammar`` is provided, rejects any candidate mutation that introduces
    ``find_phonotactic_violations``, adjacent double laryngeals, or identical adjacent
    consonants (preventing illegal collapses like ``b s e dz n -> b e s dz n``).
    """
    slots = list(form.slots)
    if len(slots) < 2:
        return None

    def _is_candidate_licit(cand_slots: Sequence[SegSlot]) -> bool:
        for i in range(len(cand_slots) - 1):
            a = cand_slots[i].symbol
            b = cand_slots[i + 1].symbol
            if a in LARYNGEAL_SYMBOLS and b in LARYNGEAL_SYMBOLS:
                return False
            if a == b and get_feature_vector(a)["syllabic"] == "-":
                return False
        if grammar is not None and find_phonotactic_violations(cand_slots, form.boundaries, grammar):
            return False
        return True

    # Check for liquid dissimilation (two identical liquids in the same word -> dissimilate second).
    liquid_positions = [
        idx for idx, s in enumerate(slots) if matches_feature_bundle(s.symbol, _LIQUID_BUNDLE)
    ]
    can_dissim = False
    dissim_idx = -1
    dissim_replacement = ""
    if len(liquid_positions) >= 2:
        by_sym: dict[str, list[int]] = {}
        for pos in liquid_positions:
            by_sym.setdefault(slots[pos].symbol, []).append(pos)
        repeated = [(sym, idxs) for sym, idxs in by_sym.items() if len(idxs) >= 2]
        if repeated:
            sym, idxs = repeated[0]
            alt_liquids = [
                cand
                for cand in (inventory if inventory is not None else ("l", "r", "ɾ"))
                if cand != sym
                and is_known_bipa_segment(cand)
                and matches_feature_bundle(cand, _LIQUID_BUNDLE)
            ]
            if not alt_liquids:
                alt_liquids = [cand for cand in ("l", "r", "ɾ") if cand != sym]
            for alt_liq in alt_liquids:
                cand_rep = canonicalize_bipa_token(alt_liq)
                trial = list(slots)
                trial[idxs[-1]] = slots[idxs[-1]].model_copy(update={"symbol": cand_rep})
                if _is_candidate_licit(trial):
                    can_dissim = True
                    dissim_idx = idxs[-1]
                    dissim_replacement = cand_rep
                    break

    chosen_kind: Literal["metathesis", "liquid_dissimilation"]
    if kind == "liquid_dissimilation":
        if not can_dissim:
            return None
        chosen_kind = "liquid_dissimilation"
    elif kind == "metathesis":
        chosen_kind = "metathesis"
    else:
        chosen_kind = "liquid_dissimilation" if can_dissim and float(rng.random()) < 0.75 else "metathesis"

    safe_fid = sanitize_id_fragment(new_form_id)

    if chosen_kind == "liquid_dissimilation":
        old_slot = slots[dissim_idx]
        new_sid = f"S_{safe_fid}_dissim_{dissim_idx}"
        new_slot = old_slot.model_copy(update={"slot_id": new_sid, "symbol": dissim_replacement})
        slots[dissim_idx] = new_slot
        new_tones = tuple(
            t.model_copy(update={"docked_nucleus_slot_id": new_sid})
            if t.docked_nucleus_slot_id == old_slot.slot_id
            else t
            for t in form.tones
        )
        new_lex_sid = (
            new_sid
            if form.lexical_stress_slot_id == old_slot.slot_id
            else form.lexical_stress_slot_id
        )
        mutated = WordForm(
            form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
            variety_id=form.variety_id,
            concept_id=form.concept_id,
            cell_id=form.cell_id,
            slots=tuple(slots),
            boundaries=form.boundaries,
            morphs=form.morphs,
            tones=new_tones,
            syllables=(),
            etymon_id=form.etymon_id,
            is_loan=form.is_loan,
            loan_event_id=form.loan_event_id,
            has_noise=True,
            lexical_stress_slot_id=new_lex_sid,
            lexical_stress_syllable_index=form.lexical_stress_syllable_index,
        )
        if syllabify_fn is not None:
            mutated = syllabify_fn(mutated)
        elif form.syllables:
            mutated = syllabify_word(mutated, grammar=grammar)
        return mutated, "liquid_dissimilation", (old_slot.slot_id,), (new_sid,)

    # Adjacent non-identical metathesis within a single morpheme (never crosses morph boundary).
    boundary_after = {b.after_slot_index for b in form.boundaries}
    swappable = [
        idx
        for idx in range(len(slots) - 1)
        if idx not in boundary_after
        and slots[idx].morph_id == slots[idx + 1].morph_id
        and slots[idx].symbol != slots[idx + 1].symbol
    ]
    if not swappable:
        return None

    perm = rng.permutation(len(swappable))
    chosen_pos: int | None = None
    for p_i in perm:
        cand_pos = swappable[int(p_i)]
        trial = list(slots)
        trial[cand_pos], trial[cand_pos + 1] = trial[cand_pos + 1], trial[cand_pos]
        if _is_candidate_licit(trial):
            chosen_pos = cand_pos
            break
    if chosen_pos is None:
        return None

    pos = chosen_pos
    s_left = slots[pos]
    s_right = slots[pos + 1]
    new_left_id = f"S_{safe_fid}_meta_{pos}"
    new_right_id = f"S_{safe_fid}_meta_{pos + 1}"
    # Swap symbols while preserving morph_id and remapping any docked tones cleanly.
    slots[pos] = s_right.model_copy(update={"slot_id": new_left_id})
    slots[pos + 1] = s_left.model_copy(update={"slot_id": new_right_id})
    remap = {s_right.slot_id: new_left_id, s_left.slot_id: new_right_id}
    new_tones = tuple(
        t.model_copy(update={"docked_nucleus_slot_id": remap.get(t.docked_nucleus_slot_id, t.docked_nucleus_slot_id)})
        if t.docked_nucleus_slot_id is not None
        else t
        for t in form.tones
    )
    new_lex_sid = (
        remap.get(form.lexical_stress_slot_id, form.lexical_stress_slot_id)
        if form.lexical_stress_slot_id is not None
        else None
    )
    mutated = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        slots=tuple(slots),
        boundaries=form.boundaries,
        morphs=form.morphs,
        tones=new_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=True,
        lexical_stress_slot_id=new_lex_sid,
        lexical_stress_syllable_index=form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        mutated = syllabify_fn(mutated)
    elif form.syllables:
        mutated = syllabify_word(mutated, grammar=grammar)
    return (
        mutated,
        "sporadic_metathesis",
        (s_left.slot_id, s_right.slot_id),
        (new_left_id, new_right_id),
    )


def apply_sporadic_branch_mutation(
    lexemes: Mapping[str, LexemeEntry],
    noise_config: NoiseConfig,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    inventory: Sequence[str] | None = None,
    mutation_rate: float | None = None,
    kind: Literal["metathesis", "liquid_dissimilation", "auto"] = "auto",
    target_concept_ids: Sequence[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> NoiseApplicationResult:
    """Apply rare sporadic branch mutations (metathesis / liquid dissimilation).

    Decoupled from ``leaf_word_noise_rate``: defaults to ``0.25 * lexical_diffusion_exception_rate``
    (or explicit ``mutation_rate`` / ``target_concept_ids``) whenever ``level != STERILE``.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return NoiseApplicationResult(lexemes=dict(lexemes))

    eff_rate = (
        float(mutation_rate)
        if mutation_rate is not None
        else min(0.25, 0.25 * float(noise_config.lexical_diffusion_exception_rate))
    )
    if eff_rate <= 0.0 and target_concept_ids is None:
        return NoiseApplicationResult(lexemes=dict(lexemes))

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_SPORADIC_{safe_branch}_{step_order}"
    target_set = set(target_concept_ids) if target_concept_ids is not None else None

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    kinds_applied: set[str] = set()
    edge_counter = 0

    for cid in sorted(lexemes):
        if target_set is not None and cid not in target_set:
            continue
        if target_set is None and float(rng.random()) >= eff_rate:
            continue

        entry = lexemes[cid]
        old_cit = entry.citation_forms[0]
        new_fid = f"F_{sanitize_id_fragment(old_cit.variety_id)}_{sanitize_id_fragment(cid)}_sp{step_order}"
        res = _mutate_form_sporadically(
            old_cit,
            new_form_id=new_fid,
            inventory=inventory,
            rng=rng,
            kind=kind,
            grammar=grammar,
            syllabify_fn=syllabify_fn,
        )
        if res is None:
            continue
        mutated_form, applied_kind, src_sids, tgt_sids = res
        kinds_applied.add(applied_kind)

        new_par = entry.paradigm
        if new_par is not None:
            new_cells: list[ParadigmCell] = []
            for c in new_par.cells:
                if c.cell_id == new_par.citation_cell_id:
                    new_cells.append(c.model_copy(update={"form": mutated_form}))
                else:
                    new_cells.append(c)
            new_par = new_par.model_copy(update={"cells": tuple(new_cells)})

        updated[cid] = entry.model_copy(
            update={
                "citation_forms": (mutated_form,) + entry.citation_forms[1:],
                "paradigm": new_par,
            }
        )
        affected_concepts.append(cid)
        affected_forms.append(mutated_form.form_id)
        edges.append(
            DerivationEdge(
                edge_id=f"E_{safe_branch}_{step_order}_NOISE_{edge_counter}",
                branch_id=branch_id,
                event_id=event_id,
                tag=EdgeTag.NOISE,
                source_form_id=old_cit.form_id,
                target_form_id=mutated_form.form_id,
                source_slot_ids=src_sids,
                target_slot_ids=tgt_sids,
                note=f"sporadic:{applied_kind}",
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
                event_kind="noise",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "noise_channel": "sporadic_branch_mutation",
                    "kinds": ",".join(sorted(kinds_applied)),
                    "affected_count": len(affected_concepts),
                },
            ),
        )

    return NoiseApplicationResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
        affected_form_ids=tuple(affected_forms),
    )


def _apply_transcription_slip_to_form(
    form: WordForm,
    *,
    new_form_id: str,
    inventory: Sequence[str] | None,
    rng: np.random.Generator,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Apply one fieldwork transcription slip (tone slip or Miller-Nicely segment confusion)."""
    safe_fid = sanitize_id_fragment(new_form_id)

    # 25% chance of a tone transcription slip when the form carries surface Chao tones.
    chao_tone_indices = [idx for idx, t in enumerate(form.tones) if t.surface_chao is not None]
    if chao_tone_indices and float(rng.random()) < 0.25:
        t_idx = chao_tone_indices[int(rng.integers(0, len(chao_tone_indices)))]
        old_tone = form.tones[t_idx]
        assert old_tone.surface_chao is not None
        new_chao = perturb_chao_tone_slip(old_tone.surface_chao, rng)
        new_tid = f"T_{safe_fid}_ns_{t_idx}"
        new_tones = list(form.tones)
        new_tones[t_idx] = old_tone.model_copy(update={"tone_id": new_tid, "surface_chao": new_chao})

        # Update DerivedSyllable.tone_id if syllables exist and no syllabify_fn will rebuild them.
        new_syls = tuple(
            syl.model_copy(update={"tone_id": new_tid}) if syl.tone_id == old_tone.tone_id else syl
            for syl in form.syllables
        )
        noisy_form = form.model_copy(
            update={
                "form_id": validate_safe_identifier(new_form_id, field_name="form_id"),
                "tones": tuple(new_tones),
                "syllables": () if syllabify_fn is not None else new_syls,
                "has_noise": True,
            }
        )
        if syllabify_fn is not None:
            noisy_form = syllabify_fn(noisy_form)
        return (
            noisy_form,
            f"tone_slip:{old_tone.surface_chao}->{new_chao}",
            (),
            (),
            (old_tone.tone_id,),
            (new_tid,),
        )

    # Segmental Miller-Nicely perceptual confusion (place / voicing / vowel / diacritic slip).
    slot_idx = int(rng.integers(0, len(form.slots)))
    old_slot = form.slots[slot_idx]
    confused_sym = sample_miller_nicely_confusion(old_slot.symbol, rng, inventory=inventory)
    new_sid = f"S_{safe_fid}_ns_{slot_idx}"

    new_slots = list(form.slots)
    new_slots[slot_idx] = old_slot.model_copy(update={"slot_id": new_sid, "symbol": confused_sym})
    new_tones = tuple(
        t.model_copy(update={"docked_nucleus_slot_id": new_sid})
        if t.docked_nucleus_slot_id == old_slot.slot_id
        else t
        for t in form.tones
    )

    new_lex_sid = (
        new_sid
        if form.lexical_stress_slot_id == old_slot.slot_id
        else form.lexical_stress_slot_id
    )
    noisy_form = form.model_copy(
        update={
            "form_id": validate_safe_identifier(new_form_id, field_name="form_id"),
            "slots": tuple(new_slots),
            "tones": new_tones,
            "syllables": (),
            "has_noise": True,
            "lexical_stress_slot_id": new_lex_sid,
        }
    )
    if syllabify_fn is not None:
        noisy_form = syllabify_fn(noisy_form)
    return (
        noisy_form,
        f"miller_nicely:{old_slot.symbol}->{confused_sym}",
        (old_slot.slot_id,),
        (new_sid,),
        (),
        (),
    )


def apply_leaf_transcription_noise(
    leaf_lexemes: Mapping[str, LexemeEntry],
    noise_config: NoiseConfig,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    inventory: Sequence[str] | None = None,
    respect_existing_noise: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
) -> NoiseApplicationResult:
    """Apply leaf-only fieldwork transcription noise calibrated to ``NoiseConfig``.

    Under ``NoiseLevel.STERILE`` (or ``transcription_slip_rate <= 0.0``), returns the input
    lexicon untouched with zero edges and zero events. Under ``LIGHT_DEFAULT`` (~``2.5%``)
    and ``FIELDWORK_NOISY`` (~``8.0%``), combines ``transcription_slip_rate`` and the total
    ``leaf_word_noise_rate`` budget without double-inflating canonical presets:
    - Scaling ``transcription_slip_rate`` down below the preset default reduces the effective
      leaf slip target proportionally (reaching ``0.0`` at ``transcription_slip_rate == 0.0``).
    - Raising ``transcription_slip_rate`` above ``leaf_word_noise_rate`` honors the higher
      ``transcription_slip_rate`` directly.
    - When ``respect_existing_noise=True``, existing noisy forms count toward the budget so
      total affected leaf words match the calibrated target.
    """
    slip_rate = float(noise_config.transcription_slip_rate)
    leaf_rate = float(noise_config.leaf_word_noise_rate)
    if noise_config.level is NoiseLevel.STERILE or slip_rate <= 0.0:
        return NoiseApplicationResult(lexemes=dict(leaf_lexemes))

    all_forms_count = sum(len(ent.citation_forms) for ent in leaf_lexemes.values())
    if all_forms_count == 0:
        return NoiseApplicationResult(lexemes=dict(leaf_lexemes))

    canonical_slip = float(NoiseConfig.for_level(noise_config.level).transcription_slip_rate)
    slip_scale = min(1.0, slip_rate / canonical_slip) if canonical_slip > 0.0 else 1.0
    effective_target = min(1.0, max(slip_rate, leaf_rate * slip_scale))

    if respect_existing_noise:
        already_noisy = sum(
            1 for ent in leaf_lexemes.values() for f in ent.citation_forms if f.has_noise
        )
        already_rate = already_noisy / float(all_forms_count)
        if already_rate >= effective_target:
            return NoiseApplicationResult(lexemes=dict(leaf_lexemes))
        p_slip = min(1.0, (effective_target - already_rate) / max(1e-9, 1.0 - already_rate))
    else:
        p_slip = effective_target

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_LEAFNOISE_{safe_branch}_{step_order}"

    updated: dict[str, LexemeEntry] = dict(leaf_lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    edge_counter = 0

    for cid in sorted(leaf_lexemes):
        entry = leaf_lexemes[cid]
        new_cit_forms: list[WordForm] = []
        changed_entry = False

        for f_idx, form in enumerate(entry.citation_forms):
            if respect_existing_noise and form.has_noise:
                new_cit_forms.append(form)
                continue
            if float(rng.random()) >= p_slip:
                new_cit_forms.append(form)
                continue

            new_fid = f"F_{sanitize_id_fragment(form.variety_id)}_{sanitize_id_fragment(cid)}_ln{step_order}_{f_idx}"
            noisy_form, slip_note, src_sids, tgt_sids, src_tids, tgt_tids = _apply_transcription_slip_to_form(
                form,
                new_form_id=new_fid,
                inventory=inventory,
                rng=rng,
                syllabify_fn=syllabify_fn,
            )
            new_cit_forms.append(noisy_form)
            changed_entry = True
            affected_forms.append(noisy_form.form_id)
            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_LEAFNOISE_{edge_counter}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.NOISE,
                    source_form_id=form.form_id,
                    target_form_id=noisy_form.form_id,
                    source_slot_ids=src_sids,
                    target_slot_ids=tgt_sids,
                    source_tone_ids=src_tids,
                    target_tone_ids=tgt_tids,
                    note=f"leaf_transcription:{slip_note}",
                )
            )
            edge_counter += 1

        if changed_entry:
            new_par = entry.paradigm
            if new_par is not None:
                primary_form = new_cit_forms[0]
                new_cells = tuple(
                    c.model_copy(update={"form": primary_form})
                    if c.cell_id == new_par.citation_cell_id
                    else c
                    for c in new_par.cells
                )
                new_par = new_par.model_copy(update={"cells": new_cells})
            updated[cid] = entry.model_copy(
                update={
                    "citation_forms": tuple(new_cit_forms),
                    "paradigm": new_par,
                }
            )
            affected_concepts.append(cid)

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="noise",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "noise_channel": "leaf_fieldwork_transcription",
                    "noise_level": noise_config.level.value,
                    "target_leaf_word_noise_rate": leaf_rate,
                    "transcription_slip_rate": slip_rate,
                    "effective_target_rate": effective_target,
                    "affected_form_count": len(affected_forms),
                },
            ),
        )

    return NoiseApplicationResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
        affected_form_ids=tuple(affected_forms),
    )


__all__ = [
    "NoiseApplicationResult",
    "apply_leaf_transcription_noise",
    "apply_sporadic_branch_mutation",
    "diffusion_uniform_for_lexeme",
    "perturb_chao_tone_slip",
    "sample_miller_nicely_confusion",
    "should_skip_lexeme_diffusion",
    "should_skip_rule_diffusion",
]
