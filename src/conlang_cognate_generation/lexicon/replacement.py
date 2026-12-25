"""Co-evolving latent-pool semantic shifts, compounding, fresh coinage, and synonymy.

Drives lexical replacement along each branch proportionally to:
``stability_gamma * base_replacement_rate_per_ky * r_lex_branch``.

Mechanisms:
1. **Latent-pool semantic shift** (``shift_prob_pool``, default ``0.65``): Promotes a
   co-evolved latent pool lexeme on the current branch weighted by matching ``pos_class``
   and ``priors.concept.cluster_adjacency`` (``EdgeTag.SEM_SHIFT``), retiring it on that
   branch while preserving sister branches' independent pool clones (naturally enabling
   rare parallel pool-shift homoplasies logged with ``proto_pool_etymon_id``).
2. **Compounding** (``shift_prob_compound``, default ``0.25``): Joins two active stems
   with a ``+`` ``BoundarySlot`` (``EdgeTag.COMPOUND``), preserving both component
   ``etymon_id``s in ``morphs`` for multi-morpheme partial cognates and automatically
   boosting when mean word segment length falls below ``erosion_compounding_threshold_segments``.
3. **Fresh coinage** (``shift_prob_coinage``, default ``0.10``): Generates a fresh
   phonotactically licit stem in the branch's current inventory and inflects it.
4. **Synonymy** (``synonymy_rate`` ~7%): Retains the displaced inherited lexeme alongside
   the replacement as a secondary synonym in ``LexemeEntry.citation_forms``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
import hashlib
import math
from typing import Any, Literal

import numpy as np
from pydantic import Field

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    build_stem_word_form,
    generate_phonotactic_segments,
    sample_cv_skeleton,
    sanitize_id_fragment,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmTemplateSet,
    inflect_stem,
    repair_form_phonotactic_violations,
    resolve_policy_affix_tone,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    get_feature_vector,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import (
    LARYNGEAL_SYMBOLS,
    SINOSPHERE_ALLOWED_CODAS,
    DonorEnvelope,
    PhonotacticSampler,
)
from conlang_cognate_generation.phonology.prosody import (
    chao_to_targets,
    is_chao_tone_token,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    DEFAULT_MEDIAL_GLIDES,
    SyllabificationGrammar,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, ConceptPriors, PhonotacticPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NonEmptyStr,
    PresetName,
    SynthPhyloModel,
    ToneDomain,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import LexiconConfig
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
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

ReplacementMechanism = Literal["pool_shift", "compound", "coinage"]


class LexicalReplacementResult(SynthPhyloModel):
    """Result bundle returned by ``trigger_lexical_replacement`` or ``replace_single_concept``."""

    core_lexicon: dict[NonEmptyStr, LexemeEntry]
    latent_pool: dict[NonEmptyStr, LexemeEntry]
    retired_pool_ids: tuple[NonEmptyStr, ...] = ()
    replaced_concept_ids: tuple[NonEmptyStr, ...] = ()
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    mean_segment_length: float = 0.0
    erosion_compounding_boosted: bool = False


def compute_mean_segment_length(lexemes: Mapping[str, LexemeEntry]) -> float:
    """Return mean segmental slot count across primary citation forms in ``lexemes``."""
    if not lexemes:
        return 0.0
    total = sum(len(entry.citation_forms[0].slots) for entry in lexemes.values())
    return total / float(len(lexemes))


def compute_effective_shift_probabilities(
    lexicon_config: LexiconConfig,
    mean_segment_length: float,
    *,
    erosion_compounding_threshold_segments: float = 2.8,
    target_word_length_segments: float = 5.0,
) -> tuple[float, float, float, bool]:
    """Return ``(p_pool, p_compound, p_coinage, boosted)`` with symmetric length homeostasis.

    - Below ``erosion_compounding_threshold_segments``, compounding probability increases
      automatically to counteract extreme monosyllabic erosion.
    - Above ``target_word_length_segments`` (default ``5.0``), compounding probability is
      damped smoothly via ``p_comp * exp(-0.65 * (mean_len - target_word_length_segments))``,
      shifting the saved probability mass into ``pool_shift``.
    """
    p_pool = float(lexicon_config.shift_prob_pool)
    p_comp = float(lexicon_config.shift_prob_compound)
    p_coin = float(lexicon_config.shift_prob_coinage)

    boosted = False
    if (
        p_comp > 0.0
        and mean_segment_length > 0.0
        and mean_segment_length < erosion_compounding_threshold_segments
    ):
        deficit = (erosion_compounding_threshold_segments - mean_segment_length) / max(
            erosion_compounding_threshold_segments, 1e-6
        )
        boost = min(0.50, 0.25 + 0.55 * deficit)
        new_comp = min(0.80, p_comp + boost)
        remainder_old = p_pool + p_coin
        remainder_new = max(0.0, 1.0 - new_comp)
        if remainder_old > 1e-12:
            scale = remainder_new / remainder_old
            p_pool *= scale
            p_coin *= scale
        else:
            p_pool = 0.0
            p_coin = 0.0
        p_comp = new_comp
        boosted = True
    elif p_comp > 0.0 and mean_segment_length > target_word_length_segments:
        new_comp = p_comp * math.exp(-0.65 * (mean_segment_length - target_word_length_segments))
        saved = p_comp - new_comp
        p_comp = new_comp
        p_pool += saved

    total = p_pool + p_comp + p_coin
    if total <= 0.0:
        return 0.0, 0.0, 1.0, boosted
    return p_pool / total, p_comp / total, p_coin / total, boosted


def compute_coupled_replacement_rate(
    base_rep_rate_per_ky: float,
    expected_borrowing_rate_per_ky: float,
    *,
    shared_turnover_coupling: float = 0.70,
    min_retention_fraction: float = 0.25,
) -> float:
    """Apply competing-risk shared turnover coupling between internal replacement and borrowing.

    Computes ``max(min_retention_fraction * lam_rep, lam_rep - kappa * lam_loan_exp)`` so
    high-contact branches do not double-stack internal turnover on top of heavy horizontal loans.
    """
    lam_rep = max(0.0, float(base_rep_rate_per_ky))
    lam_loan = max(0.0, float(expected_borrowing_rate_per_ky))
    kappa = min(1.0, max(0.0, float(shared_turnover_coupling)))
    if lam_rep <= 0.0 or lam_loan <= 0.0 or kappa <= 0.0:
        return lam_rep
    floor_rate = max(0.0, float(min_retention_fraction)) * lam_rep
    return max(floor_rate, lam_rep - kappa * lam_loan)


def _stem_slot_count(form: WordForm) -> int:
    """Return segmental slot count belonging to stem and lexicalized morphs."""
    stem_mids = {
        m.morph_id
        for m in form.morphs
        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT)
        or m.lexicalized
    }
    if not stem_mids:
        return len(form.slots)
    count = sum(1 for s in form.slots if s.morph_id in stem_mids)
    return count if count > 0 else len(form.slots)


def _deterministic_timestamp_jitter(
    jitter_seed: int | None,
    branch_id: str,
    event_id: str,
    t_lo_ky: float | None,
    t_hi_ky: float | None,
    fallback_t: float,
) -> float:
    """Stateless SHA-256 continuous timestamp jitter in ``(t_lo_ky, t_hi_ky)`` (0 main RNG draws)."""
    if (
        jitter_seed is None
        or t_lo_ky is None
        or t_hi_ky is None
        or float(t_hi_ky) <= float(t_lo_ky) + 1e-6
    ):
        return float(fallback_t)
    lo = float(t_lo_ky)
    hi = float(t_hi_ky)
    margin = min(1e-4, 0.01 * (hi - lo))
    eff_lo = lo + margin
    eff_hi = hi - margin
    if eff_hi <= eff_lo:
        return float(fallback_t)
    digest = hashlib.sha256(
        f"{int(jitter_seed)}|lexrep_time|{branch_id}|{event_id}".encode("utf-8")
    ).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return eff_lo + u * (eff_hi - eff_lo)


def _cluster_adjacency_weight(
    cluster_a: int,
    cluster_b: int,
    concept_priors: ConceptPriors | None,
) -> float:
    """Return semantic-cluster shift weight (> 0 for same or CLICS3-adjacent clusters)."""
    if cluster_a >= 0 and cluster_b >= 0 and cluster_a == cluster_b:
        return 6.0
    if concept_priors is None or cluster_a < 0 or cluster_b < 0:
        return 0.0
    a_key = str(cluster_a)
    b_key = str(cluster_b)
    adj_ab = float(concept_priors.cluster_adjacency.get(a_key, {}).get(b_key, 0.0))
    adj_ba = float(concept_priors.cluster_adjacency.get(b_key, {}).get(a_key, 0.0))
    adj = max(adj_ab, adj_ba)
    if adj > 0.0:
        return 1.0 + 12.0 * adj
    return 0.0


def _extract_stem_only_form(
    form: WordForm,
    *,
    new_form_id: str,
    variety_id: str,
    concept_id: str,
    syllabify_fn: SyllabifyFn | None = None,
    paradigm: InflectionalParadigm | None = None,
    strip_all_inflectional: bool = False,
) -> WordForm:
    """Strip active inflectional prefixes/suffixes, keeping root/compound/lexicalized morphs intact.

    When ``paradigm`` is provided for a multi-cell lexeme, also strips any single-cell-only
    inflectional affix morph (e.g. a fused ``prs_3sg``/``pst_3sg`` marker absent from the
    other cells of that paradigm) so ``core_colex_shift`` derivation never stacks tense/case
    markers (``-ne-ne-ne``), while still preserving genuine stem-level ``lexicalized=True`` morphs.
    When ``strip_all_inflectional=True`` (used during bare-stem compounding), strips EVERY
    ``ETY_AFFIX_*`` inflectional prefix/suffix (even if fused/lexicalized on a single cell) so
    compounds never absorb case/number affixes as roots or stack doubled endings (``-ri-ri``).
    """
    other_cell_etymons: set[str] = set()
    has_other_cells = False
    cit_cell_id = paradigm.citation_cell_id if paradigm is not None else form.cell_id
    if paradigm is not None:
        for cell in paradigm.cells:
            if cell.cell_id != cit_cell_id:
                has_other_cells = True
                for m in cell.form.morphs:
                    other_cell_etymons.add(m.etymon_id)

    def _is_single_cell_inflection(m: Morph) -> bool:
        if m.role not in (MorphRole.PREFIX, MorphRole.SUFFIX):
            return False
        if strip_all_inflectional and m.etymon_id.startswith("ETY_AFFIX_"):
            return True
        if not has_other_cells:
            return False
        return (
            (m.gloss == cit_cell_id or m.etymon_id.startswith("ETY_AFFIX_"))
            and m.etymon_id not in other_cell_etymons
        )

    stem_morphs = [
        m
        for m in form.morphs
        if (
            m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT)
            or (m.lexicalized and not _is_single_cell_inflection(m))
        )
    ]
    if strip_all_inflectional:
        non_affix = [m for m in stem_morphs if not m.etymon_id.startswith("ETY_AFFIX_")]
        if non_affix:
            stem_morphs = non_affix
    if not stem_morphs:
        stem_morphs = [
            m for m in form.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        ] or [form.morphs[0]]
    stem_mid_set = {m.morph_id for m in stem_morphs}

    kept_indices = [idx for idx, s in enumerate(form.slots) if s.morph_id in stem_mid_set]
    if not kept_indices:
        kept_indices = list(range(len(form.slots)))
        stem_morphs = list(form.morphs)
        stem_mid_set = {m.morph_id for m in stem_morphs}

    old_to_new_idx = {old_i: new_i for new_i, old_i in enumerate(kept_indices)}
    kept_slots = tuple(form.slots[i] for i in kept_indices)
    kept_slot_ids = {s.slot_id for s in kept_slots}
    kept_morph_ids = {s.morph_id for s in kept_slots}
    kept_morphs = tuple(m for m in stem_morphs if m.morph_id in kept_morph_ids) or tuple(stem_morphs)

    kept_boundaries: list[BoundarySlot] = []
    seen_after: set[int] = set()
    for b in sorted(form.boundaries, key=lambda item: item.after_slot_index):
        if (
            b.after_slot_index in old_to_new_idx
            and b.left_morph_id in stem_mid_set
            and b.right_morph_id in stem_mid_set
        ):
            new_after = old_to_new_idx[b.after_slot_index]
            if 0 <= new_after < len(kept_slots) - 1 and new_after not in seen_after:
                seen_after.add(new_after)
                kept_boundaries.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": kept_slots[new_after].morph_id,
                            "right_morph_id": kept_slots[new_after + 1].morph_id,
                        }
                    )
                )

    kept_tones = tuple(
        t for t in form.tones if t.docked_nucleus_slot_id is None or t.docked_nucleus_slot_id in kept_slot_ids
    )

    kept_stress_sid = (
        form.lexical_stress_slot_id
        if form.lexical_stress_slot_id is not None and form.lexical_stress_slot_id in kept_slot_ids
        else None
    )
    stem = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=kept_slots,
        boundaries=tuple(kept_boundaries),
        morphs=kept_morphs,
        tones=kept_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
        noise_channels=form.noise_channels,
        lexical_stress_slot_id=kept_stress_sid,
        lexical_stress_syllable_index=form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        stem = syllabify_fn(stem)
    return stem


def _clone_form_for_concept(
    form: WordForm,
    *,
    new_form_id: str,
    variety_id: str,
    concept_id: str,
    syllabify_fn: SyllabifyFn | None = None,
) -> WordForm:
    """Clone ``form`` onto a new ``(variety_id, concept_id, form_id)`` preserving etymon & structure."""
    safe_fid = sanitize_id_fragment(new_form_id)
    morph_map: dict[str, str] = {}
    new_morphs: list[Morph] = []
    for idx, m in enumerate(form.morphs):
        nmid = f"M_{safe_fid}_{idx}"
        morph_map[m.morph_id] = nmid
        new_morphs.append(m.model_copy(update={"morph_id": nmid}))

    slot_map: dict[str, str] = {}
    new_slots: list[SegSlot] = []
    for idx, s in enumerate(form.slots):
        nsid = f"S_{safe_fid}_{idx}"
        slot_map[s.slot_id] = nsid
        new_slots.append(
            s.model_copy(update={"slot_id": nsid, "morph_id": morph_map[s.morph_id]})
        )

    new_bounds = tuple(
        BoundarySlot(
            boundary_id=f"B_{safe_fid}_{idx}",
            symbol=b.symbol,
            after_slot_index=b.after_slot_index,
            left_morph_id=new_slots[b.after_slot_index].morph_id,
            right_morph_id=new_slots[b.after_slot_index + 1].morph_id,
        )
        for idx, b in enumerate(form.boundaries)
        if 0 <= b.after_slot_index < len(new_slots) - 1
    )
    new_tones = tuple(
        t.model_copy(
            update={
                "tone_id": f"T_{safe_fid}_{idx}",
                "docked_nucleus_slot_id": (
                    slot_map[t.docked_nucleus_slot_id]
                    if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id in slot_map
                    else None
                ),
            }
        )
        for idx, t in enumerate(form.tones)
    )

    remapped_stress_sid = (
        slot_map.get(form.lexical_stress_slot_id)
        if form.lexical_stress_slot_id is not None
        else None
    )
    cloned = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id=form.cell_id,
        slots=tuple(new_slots),
        boundaries=new_bounds,
        morphs=tuple(new_morphs),
        tones=new_tones,
        syllables=(),
        etymon_id=form.etymon_id,
        is_loan=form.is_loan,
        loan_event_id=form.loan_event_id,
        has_noise=form.has_noise,
        noise_channels=form.noise_channels,
        lexical_stress_slot_id=remapped_stress_sid,
        lexical_stress_syllable_index=form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        cloned = syllabify_fn(cloned)
    return cloned


def _build_compound_stem_form(
    left_form: WordForm,
    right_form: WordForm,
    *,
    new_form_id: str,
    variety_id: str,
    concept_id: str,
    compound_etymon_id: str,
    left_paradigm: InflectionalParadigm | None = None,
    right_paradigm: InflectionalParadigm | None = None,
    grammar: SyllabificationGrammar | None = None,
    available_vowels: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Join two bare stems with a ``+`` ``BoundarySlot`` preserving both component ``etymon_id``s."""
    left_stem = _extract_stem_only_form(
        left_form,
        new_form_id=f"{new_form_id}_Ltmp",
        variety_id=variety_id,
        concept_id=concept_id,
        paradigm=left_paradigm,
        strip_all_inflectional=True,
    )
    right_stem = _extract_stem_only_form(
        right_form,
        new_form_id=f"{new_form_id}_Rtmp",
        variety_id=variety_id,
        concept_id=concept_id,
        paradigm=right_paradigm,
        strip_all_inflectional=True,
    )

    safe_fid = sanitize_id_fragment(new_form_id)
    left_morph_map: dict[str, str] = {}
    right_morph_map: dict[str, str] = {}
    morphs: list[Morph] = []

    for idx, m in enumerate(left_stem.morphs):
        nmid = f"M_{safe_fid}_L{idx}"
        left_morph_map[m.morph_id] = nmid
        # Mark modifier component as COMPOUND_STEM while preserving its etymon_id.
        morphs.append(m.model_copy(update={"morph_id": nmid, "role": MorphRole.COMPOUND_STEM}))

    # Identify head morph in right_stem (prefer non-affix ROOT/COMPOUND_STEM, else last morph).
    right_head_idx = next(
        (
            i
            for i in range(len(right_stem.morphs) - 1, -1, -1)
            if right_stem.morphs[i].role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
            and not right_stem.morphs[i].etymon_id.startswith("ETY_AFFIX_")
        ),
        len(right_stem.morphs) - 1,
    )
    for idx, m in enumerate(right_stem.morphs):
        nmid = f"M_{safe_fid}_R{idx}"
        right_morph_map[m.morph_id] = nmid
        role = MorphRole.ROOT if idx == right_head_idx else MorphRole.COMPOUND_STEM
        morphs.append(m.model_copy(update={"morph_id": nmid, "role": role}))

    left_slot_map: dict[str, str] = {}
    right_slot_map: dict[str, str] = {}
    slots: list[SegSlot] = []

    for idx, s in enumerate(left_stem.slots):
        nsid = f"S_{safe_fid}_L{idx}"
        left_slot_map[s.slot_id] = nsid
        slots.append(
            s.model_copy(
                update={
                    "slot_id": nsid,
                    "morph_id": left_morph_map[s.morph_id],
                    "origin_etymon_id": s.origin_etymon_id or left_stem.etymon_id,
                }
            )
        )
    left_len = len(slots)

    for idx, s in enumerate(right_stem.slots):
        nsid = f"S_{safe_fid}_R{idx}"
        right_slot_map[s.slot_id] = nsid
        slots.append(
            s.model_copy(
                update={
                    "slot_id": nsid,
                    "morph_id": right_morph_map[s.morph_id],
                    "origin_etymon_id": s.origin_etymon_id or right_stem.etymon_id,
                }
            )
        )

    boundaries: list[BoundarySlot] = []
    for idx, b in enumerate(left_stem.boundaries):
        if 0 <= b.after_slot_index < len(slots) - 1:
            boundaries.append(
                BoundarySlot(
                    boundary_id=f"B_{safe_fid}_L{idx}",
                    symbol=b.symbol,
                    after_slot_index=b.after_slot_index,
                    left_morph_id=slots[b.after_slot_index].morph_id,
                    right_morph_id=slots[b.after_slot_index + 1].morph_id,
                )
            )

    join_boundary = BoundarySlot(
        boundary_id=f"B_{safe_fid}_plus",
        symbol="+",
        after_slot_index=left_len - 1,
        left_morph_id=slots[left_len - 1].morph_id,
        right_morph_id=slots[left_len].morph_id,
    )
    boundaries.append(join_boundary)

    for idx, b in enumerate(right_stem.boundaries):
        shifted_idx = b.after_slot_index + left_len
        if 0 <= shifted_idx < len(slots) - 1:
            boundaries.append(
                BoundarySlot(
                    boundary_id=f"B_{safe_fid}_R{idx}",
                    symbol=b.symbol,
                    after_slot_index=shifted_idx,
                    left_morph_id=slots[shifted_idx].morph_id,
                    right_morph_id=slots[shifted_idx + 1].morph_id,
                )
            )

    tones: list[ToneAuto] = []
    for idx, t in enumerate(left_stem.tones):
        docked = (
            left_slot_map[t.docked_nucleus_slot_id]
            if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id in left_slot_map
            else None
        )
        tones.append(t.model_copy(update={"tone_id": f"T_{safe_fid}_L{idx}", "docked_nucleus_slot_id": docked}))

    for idx, t in enumerate(right_stem.tones):
        docked = (
            right_slot_map[t.docked_nucleus_slot_id]
            if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id in right_slot_map
            else None
        )
        tones.append(t.model_copy(update={"tone_id": f"T_{safe_fid}_R{idx}", "docked_nucleus_slot_id": docked}))

    # Compounding is a native word-formation event: keep form.is_loan=False (loan_event_id=None)
    # while each constituent Morph and SegSlot strictly preserves its own is_borrowed provenance.
    cmpd_stress_sid = (
        right_slot_map.get(right_stem.lexical_stress_slot_id)
        if right_stem.lexical_stress_slot_id is not None
        else (
            left_slot_map.get(left_stem.lexical_stress_slot_id)
            if left_stem.lexical_stress_slot_id is not None
            else None
        )
    )
    cmpd_stress_idx = (
        right_stem.lexical_stress_syllable_index
        if right_stem.lexical_stress_slot_id is not None
        else left_stem.lexical_stress_syllable_index
    )
    compound_form = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=tuple(slots),
        boundaries=tuple(sorted(boundaries, key=lambda b: b.after_slot_index)),
        morphs=tuple(morphs),
        tones=tuple(tones),
        syllables=(),
        etymon_id=compound_etymon_id,
        is_loan=False,
        loan_event_id=None,
        has_noise=left_stem.has_noise or right_stem.has_noise,
        noise_channels=tuple(
            ch
            for ch in ("diffusion", "sporadic", "fieldwork")
            if ch in left_stem.noise_channels or ch in right_stem.noise_channels
        ),
        lexical_stress_slot_id=cmpd_stress_sid,
        lexical_stress_syllable_index=cmpd_stress_idx,
    )
    if grammar is not None and find_phonotactic_violations(
        compound_form.slots, compound_form.boundaries, grammar
    ):
        compound_form = repair_form_phonotactic_violations(
            compound_form,
            grammar,
            available_vowels=available_vowels,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=checked_tone_categories,
            tone_domain=tone_domain,
            syllabify_fn=syllabify_fn,
        )
    elif syllabify_fn is not None:
        compound_form = syllabify_fn(compound_form)

    left_src_ids = tuple(s.slot_id for s in left_stem.slots)
    left_tgt_ids = tuple(left_slot_map[s.slot_id] for s in left_stem.slots)
    right_src_ids = tuple(s.slot_id for s in right_stem.slots)
    right_tgt_ids = tuple(right_slot_map[s.slot_id] for s in right_stem.slots)
    return compound_form, left_src_ids, left_tgt_ids, right_src_ids, right_tgt_ids


def _primary_root_etymon_id(form: WordForm) -> str:
    """Return the primary ``MorphRole.ROOT`` etymon_id (falling back to ``form.etymon_id``)."""
    for m in form.morphs:
        if m.role is MorphRole.ROOT:
            return m.etymon_id
    return form.etymon_id


def _select_core_colex_candidate(
    target_concept_id: str,
    target_profile: ConceptProfile,
    old_entry: LexemeEntry,
    core_lexicon: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    concept_priors: ConceptPriors | None,
    rng: np.random.Generator,
) -> str | None:
    """Sample a CLICS3-adjacent active core concept with distinct root etymon for core-to-core shift."""
    old_form = old_entry.citation_forms[0]
    old_root_ety = _primary_root_etymon_id(old_form)

    cand_ids: list[str] = []
    cand_weights: list[float] = []
    for src_cid in sorted(core_lexicon):
        if src_cid == target_concept_id:
            continue
        src_entry = core_lexicon[src_cid]
        src_form = src_entry.citation_forms[0]
        if src_form.has_noise:
            continue
        if src_form.etymon_id == old_form.etymon_id:
            continue
        if _primary_root_etymon_id(src_form) == old_root_ety:
            continue
        src_prof = concept_profiles.get(src_cid)
        if src_prof is None:
            continue
        c_w = _cluster_adjacency_weight(
            target_profile.semantic_cluster_id,
            src_prof.semantic_cluster_id,
            concept_priors,
        )
        if c_w <= 0.0:
            continue
        pos_w = 4.0 if src_entry.pos is old_entry.pos else 1.0
        cand_ids.append(src_cid)
        cand_weights.append(pos_w * c_w)

    if not cand_ids:
        return None
    w = np.asarray(cand_weights, dtype=np.float64)
    w /= float(np.sum(w))
    return cand_ids[int(rng.choice(len(cand_ids), p=w))]


def _build_derived_core_stem_form(
    src_stem: WordForm,
    *,
    new_form_id: str,
    variety_id: str,
    concept_id: str,
    deriv_etymon_id: str,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    phonotactic: PhonotacticPriors | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> WordForm:
    """Attach a short ``-``-bounded derivational suffix (``CV``/``V``) onto ``src_stem``."""
    cloned = _clone_form_for_concept(
        src_stem,
        new_form_id=new_form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        syllabify_fn=None,
    )
    safe_fid = sanitize_id_fragment(new_form_id)
    stem_ends_in_c = (
        bool(cloned.slots) and get_feature_vector(cloned.slots[-1].symbol)["syllabic"] == "-"
    )
    deriv_mid = f"M_{safe_fid}_deriv"
    deriv_morph = Morph(
        morph_id=deriv_mid,
        etymon_id=deriv_etymon_id,
        role=MorphRole.SUFFIX,
        is_borrowed=False,
    )

    chosen_deriv_slots: tuple[SegSlot, ...] | None = None
    for attempt in range(8):
        if attempt < 6 and consonants and (not (stem_ends_in_c and grammar is not None and grammar.max_coda == 0)) and float(rng.random()) < 0.65:
            skel = "CV"
        else:
            skel = "V"
        aff_segs = generate_phonotactic_segments(
            skel,
            consonants,
            vowels,
            rng,
            phonotactic=phonotactic,
            grammar=grammar,
            sampler=sampler,
        )
        cand_slots = tuple(
            SegSlot(
                slot_id=f"S_{safe_fid}_d{idx}",
                symbol=validate_bipa_token(sym, allow_chao_tone=False),
                morph_id=deriv_mid,
                origin_etymon_id=deriv_etymon_id,
                is_borrowed=False,
            )
            for idx, sym in enumerate(aff_segs)
        )
        if grammar is None:
            chosen_deriv_slots = cand_slots
            break
        join_b = BoundarySlot(
            boundary_id=f"B_{safe_fid}_deriv",
            symbol="-",
            after_slot_index=len(cloned.slots) - 1,
            left_morph_id=cloned.slots[-1].morph_id,
            right_morph_id=deriv_mid,
        )
        if not find_phonotactic_violations(
            cloned.slots + cand_slots, cloned.boundaries + (join_b,), grammar
        ):
            chosen_deriv_slots = cand_slots
            break
    if chosen_deriv_slots is None:
        v_sym = validate_bipa_token(vowels[0] if vowels else "a", allow_chao_tone=False)
        chosen_deriv_slots = (
            SegSlot(
                slot_id=f"S_{safe_fid}_d0",
                symbol=v_sym,
                morph_id=deriv_mid,
                origin_etymon_id=deriv_etymon_id,
                is_borrowed=False,
            ),
        )
    deriv_slots = chosen_deriv_slots
    join_boundary = BoundarySlot(
        boundary_id=f"B_{safe_fid}_deriv",
        symbol="-",
        after_slot_index=len(cloned.slots) - 1,
        left_morph_id=cloned.slots[-1].morph_id,
        right_morph_id=deriv_mid,
    )

    all_tones = list(cloned.tones)
    if (
        tone_realization_map
        and affix_tone_policy is not None
        and affix_tone_policy is not AffixTonePolicy.TONELESS
    ):
        deriv_v = next(
            (s for s in deriv_slots if get_feature_vector(s.symbol)["syllabic"] == "+"),
            None,
        )
        if deriv_v is not None:
            tgts, chao, cat = resolve_policy_affix_tone(
                affix_policy=affix_tone_policy,
                tone_realization_map=tone_realization_map,
                tone_targets_map=tone_targets_map,
                stem_form=cloned,
                affix_role=MorphRole.SUFFIX,
                checked_tone_categories=checked_tone_categories,
                tone_domain=tone_domain,
            )
            if tgts is not None and chao is not None:
                all_tones.append(
                    ToneAuto(
                        tone_id=f"T_{safe_fid}_deriv",
                        targets=tgts,
                        docked_nucleus_slot_id=deriv_v.slot_id,
                        surface_chao=chao,
                        tone_category=cat,
                    )
                )

    derived = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=cloned.slots + deriv_slots,
        boundaries=cloned.boundaries + (join_boundary,),
        morphs=cloned.morphs + (deriv_morph,),
        tones=tuple(all_tones),
        syllables=(),
        etymon_id=cloned.etymon_id,
        is_loan=cloned.is_loan,
        loan_event_id=cloned.loan_event_id,
        has_noise=cloned.has_noise,
        noise_channels=cloned.noise_channels,
        lexical_stress_slot_id=cloned.lexical_stress_slot_id,
        lexical_stress_syllable_index=cloned.lexical_stress_syllable_index,
    )
    if grammar is not None and find_phonotactic_violations(
        derived.slots, derived.boundaries, grammar
    ):
        derived = repair_form_phonotactic_violations(
            derived,
            grammar,
            available_vowels=vowels,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=checked_tone_categories,
            tone_domain=tone_domain,
            syllabify_fn=syllabify_fn,
        )
    elif syllabify_fn is not None:
        derived = syllabify_fn(derived)
    return derived


def _build_tone_derived_core_stem_form(
    src_stem: WordForm,
    *,
    new_form_id: str,
    variety_id: str,
    concept_id: str,
    tone_realization_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    checked_tone_categories: Sequence[str],
    rng: np.random.Generator,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, bool]:
    """Derive a tonal stem by shifting one smooth-syllable tone category (Sinosphere tone-change)."""
    cloned = _clone_form_for_concept(
        src_stem,
        new_form_id=new_form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        syllabify_fn=None,
    )
    if not tone_realization_map or not cloned.tones:
        return (syllabify_fn(cloned) if syllabify_fn is not None else cloned), False

    checked_set = set(checked_tone_categories)
    smooth_cats = tuple(
        sorted(
            c
            for c, chao in tone_realization_map.items()
            if c not in checked_set and not c.upper().startswith("D") and is_chao_tone_token(chao)
        )
    )
    if len(smooth_cats) < 2:
        return (syllabify_fn(cloned) if syllabify_fn is not None else cloned), False

    smooth_indices = [
        idx
        for idx, t in enumerate(cloned.tones)
        if t.tone_category is None
        or (t.tone_category not in checked_set and not t.tone_category.upper().startswith("D"))
    ]
    if not smooth_indices:
        return (syllabify_fn(cloned) if syllabify_fn is not None else cloned), False

    pick_idx = smooth_indices[-1]
    cur_t = cloned.tones[pick_idx]
    alt_cats = [c for c in smooth_cats if c != cur_t.tone_category]
    if not alt_cats:
        return (syllabify_fn(cloned) if syllabify_fn is not None else cloned), False

    new_cat = alt_cats[int(rng.integers(0, len(alt_cats)))]
    new_chao = tone_realization_map[new_cat]
    new_tgts = (
        tone_targets_map[new_cat]
        if tone_targets_map is not None and new_cat in tone_targets_map
        else chao_to_targets(new_chao)
    )
    new_tones = list(cloned.tones)
    new_tones[pick_idx] = cur_t.model_copy(
        update={
            "tone_category": new_cat,
            "surface_chao": new_chao,
            "targets": new_tgts,
        }
    )
    derived = cloned.model_copy(update={"tones": tuple(new_tones), "syllables": ()})
    if syllabify_fn is not None:
        derived = syllabify_fn(derived)
    return derived, True


_LIVE_COINAGE_SAMPLER_CACHE: dict[tuple[Any, ...], PhonotacticSampler] = {}


def _collect_live_core_inventory_segments(
    core_lexicon: Mapping[str, LexemeEntry],
    consonants: Sequence[str],
    vowels: Sequence[str],
    *,
    inventory: Any | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(live_c, live_v)`` attested (count >= 1) in ``core_lexicon`` (incl. paradigms) AND ``inventory``.

    Deterministic and consumes **0 draws** from any RNG stream (Iter-5 RCC.1).
    Prevents fresh coinages from resurrecting extinct 0-count segments (e.g. ``ɔ``) or
    unattested segments (e.g. ``nʲ, oː``) while preserving rare living phonemes (``count >= 1``).
    """
    canon_c = tuple(dict.fromkeys(canonicalize_bipa_token(c) for c in consonants))
    canon_v = tuple(dict.fromkeys(canonicalize_bipa_token(v) for v in vowels))

    inv_allowed: set[str] | None = None
    if inventory is not None:
        raw_active = getattr(inventory, "all_active_segments", None)
        if raw_active is None:
            raw_active = getattr(inventory, "all_segments", None)
        if raw_active is not None:
            inv_allowed = {canonicalize_bipa_token(s) for s in raw_active}

    attested: set[str] = set()
    for entry in core_lexicon.values():
        for form in entry.citation_forms:
            if "fieldwork" in form.noise_channels:
                continue
            for slot in form.slots:
                attested.add(canonicalize_bipa_token(slot.symbol))
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                if "fieldwork" in cell.form.noise_channels:
                    continue
                for slot in cell.form.slots:
                    attested.add(canonicalize_bipa_token(slot.symbol))

    if attested:
        live_c = tuple(
            c for c in canon_c if c in attested and (inv_allowed is None or c in inv_allowed)
        )
        live_v = tuple(
            v for v in canon_v if v in attested and (inv_allowed is None or v in inv_allowed)
        )
    else:
        live_c = tuple(c for c in canon_c if inv_allowed is None or c in inv_allowed)
        live_v = tuple(v for v in canon_v if inv_allowed is None or v in inv_allowed)

    return (live_c or canon_c), (live_v or canon_v)


def _build_live_coinage_sampler(
    live_c: tuple[str, ...],
    live_v: tuple[str, ...],
    *,
    sampler: PhonotacticSampler | None,
    phonotactic: PhonotacticPriors | None,
    donor_envelope: DonorEnvelope | None,
    grammar: SyllabificationGrammar | None,
) -> PhonotacticSampler | None:
    """Deterministically build or filter a ``PhonotacticSampler`` strictly over ``(live_c, live_v)`` (0 RNG draws)."""
    eff_priors = (
        sampler.phonotactic_priors
        if (sampler is not None and sampler.phonotactic_priors is not None)
        else phonotactic
    )
    eff_donor = (
        sampler.donor
        if (sampler is not None and sampler.donor is not None)
        else donor_envelope
    )
    eff_gram = grammar if grammar is not None else (sampler.grammar if sampler is not None else None)

    if (
        sampler is not None
        and sampler.consonants == live_c
        and sampler.vowels == live_v
        and (eff_gram is None or sampler.grammar == eff_gram)
        and (eff_donor is None or sampler.donor == eff_donor)
    ):
        return sampler

    if sampler is None and eff_donor is None and eff_priors is None:
        return None

    g_key = (
        (
            eff_gram.max_onset,
            eff_gram.max_coda,
            eff_gram.allow_medial_glide,
            eff_gram.allow_medial_liquid,
            eff_gram.medial_glide_only,
            eff_gram.licensed_onset_classes,
            eff_gram.allow_initial_geminates,
        )
        if eff_gram is not None
        else None
    )
    donor_key = (
        (
            eff_donor.donor_id,
            eff_donor.max_onset,
            eff_donor.max_coda,
            eff_donor.licensed_onset_classes,
            eff_donor.licensed_coda_classes,
        )
        if eff_donor is not None
        else None
    )
    cache_key = (live_c, live_v, id(eff_priors), donor_key, g_key)
    cached = _LIVE_COINAGE_SAMPLER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if len(_LIVE_COINAGE_SAMPLER_CACHE) >= 64:
        _LIVE_COINAGE_SAMPLER_CACHE.clear()
    built = PhonotacticSampler(
        live_c,
        live_v,
        phonotactic_priors=eff_priors,
        donor_envelope=eff_donor,
        grammar=eff_gram,
    )
    _LIVE_COINAGE_SAMPLER_CACHE[cache_key] = built
    return built


def _has_vv_hiatus(segs: Sequence[str]) -> bool:
    """Return True iff ``segs`` contains two adjacent syllabic vowel tokens."""
    for i in range(len(segs) - 1):
        if (
            get_feature_vector(segs[i])["syllabic"] == "+"
            and get_feature_vector(segs[i + 1])["syllabic"] == "+"
        ):
            return True
    return False


def _sample_coinage_skeleton(
    phonotactic: PhonotacticPriors | None,
    rng: np.random.Generator,
    *,
    min_length: int,
    max_length: int,
    grammar: SyllabificationGrammar | None,
    sampler: PhonotacticSampler | None,
    prefer_no_vv: bool = True,
) -> str:
    """Sample a licit coinage CV skeleton preferring C-medial templates over ``VV``-hiatus templates."""
    if sampler is not None:
        gram = grammar if grammar is not None else sampler.grammar
        eff_max_len = min(max_length, 5) if getattr(sampler, "_strict_sinosphere_coda", False) else max_length
        has_glides = any(s in DEFAULT_MEDIAL_GLIDES for s in sampler.consonants)
        medial_glide_only = bool(getattr(sampler, "_medial_glide_only", False))

        def _sino_ok(sk: str) -> bool:
            return not (medial_glide_only and not has_glides and sk.startswith("CC"))

        if sampler.donor is not None and sampler.donor.cv_template_probs:
            eligible = [
                (sk, p)
                for sk, p in sampler.donor.cv_template_probs.items()
                if "V" in sk
                and "VVV" not in sk
                and min_length <= len(sk) <= eff_max_len
                and is_skeleton_licit_for_grammar(sk, gram)
                and _sino_ok(sk)
            ]
            if not eligible:
                eligible = [
                    (sk, p)
                    for sk, p in sampler.donor.cv_template_probs.items()
                    if "V" in sk
                    and "VVV" not in sk
                    and is_skeleton_licit_for_grammar(sk, gram)
                    and _sino_ok(sk)
                ]
            if prefer_no_vv and eligible:
                c_medial = [(sk, p) for sk, p in eligible if "VV" not in sk]
                if c_medial:
                    eligible = c_medial
            eligible = sampler._cap_consonantless_mass(eligible, max_cless_share=0.02)
            if eligible:
                eligible = sampler._clip_c_init_mass(eligible, min_c_init=0.60, max_c_init=0.95)
                probs = np.array([max(1e-8, p) for _, p in eligible], dtype=np.float64)
                probs /= float(np.sum(probs))
                return eligible[int(rng.choice(len(eligible), p=probs))][0]

    if phonotactic is not None and phonotactic.morpheme_cv_templates:
        eligible_t = [
            (t.skeleton, float(t.prob))
            for t in phonotactic.morpheme_cv_templates
            if "V" in t.skeleton
            and "VVV" not in t.skeleton
            and min_length <= len(t.skeleton) <= max_length
            and (grammar is None or is_skeleton_licit_for_grammar(t.skeleton, grammar))
        ]
        if prefer_no_vv and eligible_t:
            c_medial_t = [(sk, p) for sk, p in eligible_t if "VV" not in sk]
            if c_medial_t:
                eligible_t = c_medial_t
        if eligible_t:
            probs = np.array([max(1e-8, p) for _, p in eligible_t], dtype=np.float64)
            probs /= float(np.sum(probs))
            return eligible_t[int(rng.choice(len(eligible_t), p=probs))][0]

    return sample_cv_skeleton(
        phonotactic,
        rng,
        min_length=min_length,
        max_length=max_length,
        grammar=grammar,
        sampler=sampler,
    )


def _sample_coinage_segments_with_canon(
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    phonotactic: PhonotacticPriors | None,
    grammar: SyllabificationGrammar | None,
    sampler: PhonotacticSampler | None,
    inventory: Any | None,
    preset: PresetName | None,
) -> tuple[str, ...]:
    """Sample phonotactically licit coinage segments obeying Sinosphere canon, live inventory, & C-medial preference."""
    is_sino = preset is PresetName.TONAL_SINOSPHERE
    coda_only_avoid: set[str] = {"ŋ"}
    if is_sino:
        coda_only_avoid.add("ʔ")
    if inventory is not None:
        coda_only_avoid.update(getattr(inventory, "marginal_consonants", ()) or ())
        coda_only_avoid.update(getattr(inventory, "loan_only_segments", ()) or ())

    eff_c = tuple(dict.fromkeys(canonicalize_bipa_token(c) for c in consonants))
    eff_v = tuple(dict.fromkeys(canonicalize_bipa_token(v) for v in vowels))
    allowed_segs = set(eff_c) | set(eff_v)
    core_onsets = tuple(c for c in eff_c if c not in coda_only_avoid)
    sino_codas = tuple(c for c in eff_c if c in SINOSPHERE_ALLOWED_CODAS)
    sino_glides = tuple(c for c in eff_c if c in DEFAULT_MEDIAL_GLIDES)
    prefer_no_vv = bool(eff_c)

    def _is_valid_coinage(segs: tuple[str, ...], *, allow_vv: bool = False) -> bool:
        if not segs:
            return False
        if any(canonicalize_bipa_token(s) not in allowed_segs for s in segs):
            return False
        if not allow_vv and prefer_no_vv and _has_vv_hiatus(segs):
            return False
        if core_onsets and get_feature_vector(segs[0])["syllabic"] == "-" and segs[0] in coda_only_avoid:
            return False
        tmp = WordForm(
            form_id="F_COIN_CHK",
            variety_id="N00",
            concept_id="CONCEPT_000",
            slots=tuple(SegSlot(slot_id=f"S{i}", symbol=s, morph_id="M0") for i, s in enumerate(segs)),
            morphs=(Morph(morph_id="M0", etymon_id="ETY_CHK", role=MorphRole.ROOT),),
            etymon_id="ETY_CHK",
        )
        if grammar is not None and find_phonotactic_violations(tmp.slots, (), grammar):
            return False
        if is_sino:
            syl_wf = syllabify_word(tmp, grammar=grammar)
            if not (1 <= len(syl_wf.syllables) <= 2):
                return False
            slot_map = {s.slot_id: s.symbol for s in syl_wf.slots}
            for syl in syl_wf.syllables:
                on = [slot_map[sid] for sid in syl.onset_slot_ids]
                cd = [slot_map[sid] for sid in syl.coda_slot_ids]
                if len(on) > 2:
                    return False
                if len(on) == 2 and on[1] not in DEFAULT_MEDIAL_GLIDES:
                    return False
                if len(cd) > 1:
                    return False
                if any(c not in SINOSPHERE_ALLOWED_CODAS for c in cd):
                    return False
        return True

    max_len = 5 if is_sino else 6
    for attempt in range(32):
        allow_vv = attempt >= 24
        if is_sino and sampler is None:
            n_syl = 1 if float(rng.random()) < 0.45 else 2
            segs_list: list[str] = []
            for s_i in range(n_syl):
                onset_pool = core_onsets if (s_i == 0 and core_onsets) else eff_c
                if onset_pool:
                    c1 = onset_pool[int(rng.integers(0, len(onset_pool)))]
                    segs_list.append(c1)
                    if (
                        sino_glides
                        and (grammar is None or grammar.max_onset >= 2)
                        and c1 not in DEFAULT_MEDIAL_GLIDES
                        and float(rng.random()) < 0.22
                    ):
                        segs_list.append(sino_glides[int(rng.integers(0, len(sino_glides)))])
                segs_list.append(eff_v[int(rng.integers(0, len(eff_v)))])
                if (
                    sino_codas
                    and (grammar is None or grammar.max_coda >= 1)
                    and float(rng.random()) < 0.45
                ):
                    segs_list.append(sino_codas[int(rng.integers(0, len(sino_codas)))])
            cand = tuple(segs_list)
        else:
            skel = _sample_coinage_skeleton(
                phonotactic,
                rng,
                min_length=2,
                max_length=max_len,
                grammar=grammar,
                sampler=sampler,
                prefer_no_vv=(prefer_no_vv and not allow_vv),
            )
            cand = generate_phonotactic_segments(
                skel,
                eff_c,
                eff_v,
                rng,
                phonotactic=phonotactic,
                grammar=grammar,
                sampler=sampler,
            )
            if (
                core_onsets
                and cand
                and get_feature_vector(cand[0])["syllabic"] == "-"
                and cand[0] in coda_only_avoid
            ):
                cand = (core_onsets[int(rng.integers(0, len(core_onsets)))],) + cand[1:]
        if _is_valid_coinage(cand, allow_vv=allow_vv):
            return cand

    # Guaranteed valid fallback (strictly 1-syllable CV / CVC with core non-geminate onset & licensed coda).
    fb_onsets = core_onsets or eff_c
    if grammar is None or not grammar.allow_initial_geminates:
        non_gem_onsets = tuple(c for c in fb_onsets if get_feature_vector(c)["long"] != "+")
        if non_gem_onsets:
            fb_onsets = non_gem_onsets
    c_init = fb_onsets[int(rng.integers(0, len(fb_onsets)))]
    v_nuc = eff_v[int(rng.integers(0, len(eff_v)))]
    if sino_codas and is_sino and (grammar is None or grammar.max_coda >= 1) and float(rng.random()) < 0.50:
        return (c_init, v_nuc, sino_codas[int(rng.integers(0, len(sino_codas)))])
    return (c_init, v_nuc)


def _form_has_adjacent_laryngeals(form: WordForm) -> bool:
    """Return True iff ``form`` contains adjacent laryngeal segments (e.g. ``h h``, ``h ʔ``, ``ʔ ʔ``)."""
    syms = [canonicalize_bipa_token(s.symbol) for s in form.slots]
    return any(a in LARYNGEAL_SYMBOLS and b in LARYNGEAL_SYMBOLS for a, b in zip(syms, syms[1:]))


def _select_pool_candidate(
    target_profile: ConceptProfile,
    latent_pool: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    concept_priors: ConceptPriors | None,
    rng: np.random.Generator,
) -> tuple[str | None, bool]:
    """Select an available latent-pool item weighted by POS & CLICS3 cluster adjacency."""
    if not latent_pool:
        return None, True

    all_pool_ids = sorted(latent_pool)
    clean_pool_ids = [
        pid
        for pid in all_pool_ids
        if not _form_has_adjacent_laryngeals(latent_pool[pid].citation_forms[0])
    ]
    pool_ids = clean_pool_ids if clean_pool_ids else all_pool_ids
    primary_ids: list[str] = []
    primary_weights: list[float] = []
    fallback_weights: list[float] = []

    for pid in pool_ids:
        p_entry = latent_pool[pid]
        p_prof = concept_profiles.get(pid)
        pos_w = 4.0 if p_entry.pos is target_profile.pos else 0.25
        fallback_weights.append(pos_w)
        if p_prof is not None:
            c_w = _cluster_adjacency_weight(
                target_profile.semantic_cluster_id,
                p_prof.semantic_cluster_id,
                concept_priors,
            )
            if c_w > 0.0:
                primary_ids.append(pid)
                primary_weights.append(pos_w * c_w)

    if primary_ids:
        w = np.asarray(primary_weights, dtype=np.float64)
        w /= float(np.sum(w))
        return primary_ids[int(rng.choice(len(primary_ids), p=w))], False

    # Cluster exhausted on this branch (only flagged when target belongs to a semantic cluster >= 0):
    # fall back to any remaining pool item weighted by POS.
    fw = np.asarray(fallback_weights, dtype=np.float64)
    fw /= float(np.sum(fw))
    cluster_exhausted = target_profile.semantic_cluster_id >= 0
    return pool_ids[int(rng.choice(len(pool_ids), p=fw))], cluster_exhausted


def _resolve_active_modal_citation_cell(
    core_lexicon: Mapping[str, LexemeEntry],
    pos: PartOfSpeech,
    paradigm: InflectionalParadigm,
    *,
    active_citation_cell_by_pos: Mapping[PartOfSpeech, str] | None = None,
) -> tuple[InflectionalParadigm, WordForm]:
    """Adopt the branch's active modal ``citation_cell_id`` for ``pos`` if citation shift occurred."""
    available_ids = {c.cell_id for c in paradigm.cells}
    target_cit: str | None = None
    if active_citation_cell_by_pos is not None:
        cand = active_citation_cell_by_pos.get(pos)
        if cand is not None and cand in available_ids:
            target_cit = cand
    if target_cit is None:
        cit_counts: Counter[str] = Counter()
        for ent in core_lexicon.values():
            if ent.pos is pos and ent.paradigm is not None:
                cit_counts[ent.paradigm.citation_cell_id] += 1
        if cit_counts:
            modal_cell, modal_cnt = cit_counts.most_common(1)[0]
            default_cnt = cit_counts.get(paradigm.citation_cell_id, 0)
            if (
                modal_cell != paradigm.citation_cell_id
                and modal_cell in available_ids
                and modal_cnt > default_cnt
            ):
                target_cit = modal_cell

    if target_cit is None or target_cit == paradigm.citation_cell_id:
        cit_cell = next(c for c in paradigm.cells if c.cell_id == paradigm.citation_cell_id)
        return paradigm, cit_cell.form

    synced_cells = tuple(
        c.model_copy(update={"is_citation": c.cell_id == target_cit})
        for c in paradigm.cells
    )
    updated_par = paradigm.model_copy(
        update={
            "citation_cell_id": target_cit,
            "cells": synced_cells,
        }
    )
    cit_cell = next(c for c in updated_par.cells if c.cell_id == target_cit)
    return updated_par, cit_cell.form


def build_pool_shift_replacement_forms(
    pool_entry: LexemeEntry,
    *,
    target_concept_id: str,
    target_pos: PartOfSpeech,
    variety_id: str,
    step_order: int,
    core_lexicon: Mapping[str, LexemeEntry],
    vowels: Sequence[str],
    paradigm_templates: ParadigmTemplateSet | None = None,
    affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevel, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    active_citation_cell_by_pos: Mapping[PartOfSpeech, str] | None = None,
) -> tuple[WordForm, InflectionalParadigm | None]:
    """Deterministically build ``(new_primary_form, new_paradigm)`` for a ``pool_shift`` promotion (zero RNG).

    Shared by Track A (`replace_single_concept`) and Track B/C (`_replay_live_lexical_replacement_event`)
    so Track C promotes its own live co-evolved ``latent_pool`` entry identically to Track A.
    """
    src_pool_form = pool_entry.citation_forms[0]
    proto_pool_etymon_id = src_pool_form.etymon_id
    safe_vid = sanitize_id_fragment(variety_id)
    safe_cid = sanitize_id_fragment(target_concept_id)

    if pool_entry.paradigm is not None and pool_entry.pos is target_pos:
        # Preserve the co-evolved paradigm directly under the new concept_id,
        # repairing any max_onset/max_coda seam violations under the active grammar.
        cloned_cells: list[ParadigmCell] = []
        for cell in pool_entry.paradigm.cells:
            cfid = f"F_{safe_vid}_{safe_cid}_{sanitize_id_fragment(cell.cell_id)}_ps{step_order}"
            cform = _clone_form_for_concept(
                cell.form,
                new_form_id=cfid,
                variety_id=variety_id,
                concept_id=target_concept_id,
                syllabify_fn=syllabify_fn,
            )
            if grammar is not None and find_phonotactic_violations(
                cform.slots, cform.boundaries, grammar
            ):
                cform = repair_form_phonotactic_violations(
                    cform,
                    grammar,
                    available_vowels=vowels,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=checked_tone_categories,
                    tone_domain=tone_domain,
                    syllabify_fn=syllabify_fn,
                )
            cloned_cells.append(cell.model_copy(update={"form": cform}))
        new_paradigm = InflectionalParadigm(
            paradigm_id=validate_safe_identifier(
                f"PAR_{safe_vid}_{safe_cid}_ps{step_order}",
                field_name="paradigm_id",
            ),
            variety_id=variety_id,
            concept_id=target_concept_id,
            pos=target_pos,
            stem_etymon_id=proto_pool_etymon_id,
            citation_cell_id=pool_entry.paradigm.citation_cell_id,
            cells=tuple(cloned_cells),
        )
        new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
            core_lexicon,
            target_pos,
            new_paradigm,
            active_citation_cell_by_pos=active_citation_cell_by_pos,
        )
        return new_primary_form, new_paradigm

    if paradigm_templates is not None:
        stem_only = _extract_stem_only_form(
            src_pool_form,
            new_form_id=f"F_{safe_vid}_{safe_cid}_pstem{step_order}",
            variety_id=variety_id,
            concept_id=target_concept_id,
            paradigm=pool_entry.paradigm,
        )
        new_paradigm = inflect_stem(
            stem_only,
            paradigm_templates.for_pos(target_pos),
            variety_id=variety_id,
            concept_id=target_concept_id,
            form_id_prefix=f"F_{safe_vid}_{safe_cid}_ps{step_order}",
            available_vowels=vowels,
            affix_tone_policy=affix_tone_policy,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=checked_tone_categories,
            tone_domain=tone_domain,
            grammar=grammar,
            syllabify_fn=syllabify_fn,
        )
        new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
            core_lexicon,
            target_pos,
            new_paradigm,
            active_citation_cell_by_pos=active_citation_cell_by_pos,
        )
        return new_primary_form, new_paradigm

    new_primary_form = _clone_form_for_concept(
        src_pool_form,
        new_form_id=f"F_{safe_vid}_{safe_cid}_ps{step_order}",
        variety_id=variety_id,
        concept_id=target_concept_id,
        syllabify_fn=syllabify_fn,
    )
    if grammar is not None and find_phonotactic_violations(
        new_primary_form.slots, new_primary_form.boundaries, grammar
    ):
        new_primary_form = repair_form_phonotactic_violations(
            new_primary_form,
            grammar,
            available_vowels=vowels,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=checked_tone_categories,
            tone_domain=tone_domain,
            syllabify_fn=syllabify_fn,
        )
    return new_primary_form, None


def replace_single_concept(
    target_concept_id: str,
    core_lexicon: Mapping[str, LexemeEntry],
    latent_pool: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    consonants: Sequence[str],
    vowels: Sequence[str],
    *,
    variety_id: str,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    lexicon_config: LexiconConfig,
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
    paradigm_templates: ParadigmTemplateSet | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
    forced_mechanism: ReplacementMechanism | None = None,
    erosion_compounding_threshold_segments: float = 2.8,
    target_word_length_segments: float = 5.0,
    max_synonyms: int = 2,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    donor_envelope: DonorEnvelope | None = None,
    stress_system: str | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    t_lo_ky: float | None = None,
    t_hi_ky: float | None = None,
    jitter_seed: int | None = None,
    active_citation_cell_by_pos: Mapping[PartOfSpeech, str] | None = None,
    used_compound_pairs: Collection[tuple[str, str]] | None = None,
    preset: PresetName | None = None,
    is_isolating: bool = False,
) -> LexicalReplacementResult:
    """Replace one core concept via pool shift, compounding, or fresh coinage."""
    if target_concept_id not in core_lexicon:
        raise KeyError(f"Unknown core concept_id: {target_concept_id!r}")

    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)
    if (
        eff_domain is ToneDomain.SYLLABLE_PRIVATIVE
        and eff_tone_map
        and not is_true_privative_zero_tone_system(eff_domain, eff_tone_map)
    ):
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
    eff_policy = affix_tone_policy
    if eff_policy is None and inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", None)
    elif eff_policy is None and paradigm_templates is not None:
        eff_policy = getattr(paradigm_templates, "affix_tone_policy", None)
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())
    eff_isolating = (
        bool(is_isolating)
        or (preset is PresetName.TONAL_SINOSPHERE)
        or (
            paradigm_templates is not None
            and paradigm_templates.profile is MorphologyProfile.ISOLATING
        )
    )

    old_entry = core_lexicon[target_concept_id]
    target_prof = concept_profiles.get(
        target_concept_id,
        ConceptProfile(
            concept_id=target_concept_id,
            is_latent=False,
            pos=old_entry.pos,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=-1,
        ),
    )

    mean_len = compute_mean_segment_length(core_lexicon)
    p_pool, p_comp, p_coin, erosion_boosted = compute_effective_shift_probabilities(
        lexicon_config,
        mean_len,
        erosion_compounding_threshold_segments=erosion_compounding_threshold_segments,
        target_word_length_segments=target_word_length_segments,
    )

    if forced_mechanism is not None:
        mechanism: ReplacementMechanism = forced_mechanism
    else:
        r = float(rng.random())
        if r < p_pool:
            mechanism = "pool_shift"
        elif r < p_pool + p_comp:
            mechanism = "compound"
        else:
            mechanism = "coinage"

    safe_branch = sanitize_id_fragment(branch_id)
    safe_cid = sanitize_id_fragment(target_concept_id)
    event_id = f"EVT_LEXREP_{safe_branch}_{step_order}_{safe_cid}"

    new_core = dict(core_lexicon)
    new_pool = dict(latent_pool)
    retired_pool_ids: list[str] = []
    edges: list[DerivationEdge] = []
    pool_exhaustion = False
    core_colex_done = False

    new_paradigm: InflectionalParadigm | None = None
    new_primary_form: WordForm
    event_details: dict[str, str | int | float | bool | None] = {
        "concept_id": target_concept_id,
        "old_etymon_id": old_entry.citation_forms[0].etymon_id,
        "erosion_compounding_boosted": erosion_boosted,
    }

    # Diachronic core-to-core semantic shift / colexification (CLICS3-adjacent active core concepts).
    if (
        mechanism == "pool_shift"
        and float(lexicon_config.core_colex_shift_fraction) > 0.0
        and float(rng.random()) < float(lexicon_config.core_colex_shift_fraction)
    ):
        src_cid = _select_core_colex_candidate(
            target_concept_id,
            target_prof,
            old_entry,
            new_core,
            concept_profiles,
            priors.concept if priors is not None else None,
            rng,
        )
        if src_cid is not None:
            src_core_entry = new_core[src_cid]
            src_core_form = src_core_entry.citation_forms[0]
            src_stem = _extract_stem_only_form(
                src_core_form,
                new_form_id=f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_cstem{step_order}",
                variety_id=variety_id,
                concept_id=target_concept_id,
                paradigm=src_core_entry.paradigm,
            )
            use_colex = float(rng.random()) < 0.55
            submode = "colexification" if use_colex else "derivation"
            deriv_etymon_id: str | None = None
            partner_cid_used: str | None = None
            derived_tone_cat_used: str | None = None
            stem_fid = f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_colex{step_order}"

            if use_colex:
                adopted_stem = _clone_form_for_concept(
                    src_stem,
                    new_form_id=stem_fid,
                    variety_id=variety_id,
                    concept_id=target_concept_id,
                    syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                )
            elif eff_isolating:
                # Iter-3 RC2(c): In TONAL_SINOSPHERE / isolating profiles, NEVER attach a
                # hyphenated toneless suffix (`-tʃu`). Use tone-change derivation or `+`
                # compounding with a toned syllable instead.
                used_tone_deriv = False
                prefer_tone = bool(eff_tone_map) and float(rng.random()) < 0.55
                if prefer_tone:
                    adopted_stem, used_tone_deriv = _build_tone_derived_core_stem_form(
                        src_stem,
                        new_form_id=stem_fid,
                        variety_id=variety_id,
                        concept_id=target_concept_id,
                        tone_realization_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        checked_tone_categories=eff_checked,
                        rng=rng,
                        syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                    )
                    if used_tone_deriv:
                        submode = "tone_derivation"
                        if adopted_stem.tones:
                            derived_tone_cat_used = adopted_stem.tones[-1].tone_category
                if not used_tone_deriv:
                    partner_cands = [
                        (p_cid, p_ent)
                        for p_cid, p_ent in sorted(new_core.items())
                        if p_cid not in (target_concept_id, src_cid)
                        and not p_ent.citation_forms[0].has_noise
                        and p_ent.citation_forms[0].etymon_id != src_stem.etymon_id
                        and _stem_slot_count(p_ent.citation_forms[0]) <= 4
                    ]
                    if partner_cands:
                        p_cid, p_ent = partner_cands[int(rng.integers(0, len(partner_cands)))]
                        partner_cid_used = p_cid
                        deriv_etymon_id = f"ETY_CMPD_{safe_branch}_{step_order}_{safe_cid}"
                        adopted_stem, _, _, _, _ = _build_compound_stem_form(
                            src_core_form,
                            p_ent.citation_forms[0],
                            new_form_id=stem_fid,
                            variety_id=variety_id,
                            concept_id=target_concept_id,
                            compound_etymon_id=deriv_etymon_id,
                            left_paradigm=src_core_entry.paradigm,
                            right_paradigm=p_ent.paradigm,
                            grammar=grammar,
                            available_vowels=vowels,
                            tone_realization_map=eff_tone_map,
                            tone_targets_map=tone_targets_map,
                            checked_tone_categories=eff_checked,
                            tone_domain=eff_domain,
                            syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                        )
                        submode = "compound_derivation"
                    else:
                        adopted_stem, used_tone_deriv = _build_tone_derived_core_stem_form(
                            src_stem,
                            new_form_id=stem_fid,
                            variety_id=variety_id,
                            concept_id=target_concept_id,
                            tone_realization_map=eff_tone_map,
                            tone_targets_map=tone_targets_map,
                            checked_tone_categories=eff_checked,
                            rng=rng,
                            syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                        )
                        submode = "tone_derivation" if used_tone_deriv else "colexification"
                        if used_tone_deriv and adopted_stem.tones:
                            derived_tone_cat_used = adopted_stem.tones[-1].tone_category
            else:
                deriv_etymon_id = f"ETY_DERIV_{safe_branch}_{step_order}_{safe_cid}"
                adopted_stem = _build_derived_core_stem_form(
                    src_stem,
                    new_form_id=stem_fid,
                    variety_id=variety_id,
                    concept_id=target_concept_id,
                    deriv_etymon_id=deriv_etymon_id,
                    consonants=consonants,
                    vowels=vowels,
                    rng=rng,
                    phonotactic=priors.phonotactic if priors is not None else None,
                    affix_tone_policy=eff_policy,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    grammar=grammar,
                    sampler=sampler,
                    syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                )

            if paradigm_templates is not None:
                new_paradigm = inflect_stem(
                    adopted_stem,
                    paradigm_templates.for_pos(old_entry.pos),
                    variety_id=variety_id,
                    concept_id=target_concept_id,
                    form_id_prefix=stem_fid,
                    available_vowels=vowels,
                    affix_tone_policy=eff_policy,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    grammar=grammar,
                    syllabify_fn=syllabify_fn,
                )
                new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
                    new_core,
                    old_entry.pos,
                    new_paradigm,
                    active_citation_cell_by_pos=active_citation_cell_by_pos,
                )
            else:
                if grammar is not None and find_phonotactic_violations(
                    adopted_stem.slots, adopted_stem.boundaries, grammar
                ):
                    adopted_stem = repair_form_phonotactic_violations(
                        adopted_stem,
                        grammar,
                        available_vowels=vowels,
                        tone_realization_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        checked_tone_categories=eff_checked,
                        tone_domain=eff_domain,
                        syllabify_fn=syllabify_fn,
                    )
                new_primary_form = adopted_stem

            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_COLEX_{safe_cid}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.SEM_SHIFT,
                    source_form_id=src_core_form.form_id,
                    target_form_id=new_primary_form.form_id,
                    source_slot_ids=tuple(s.slot_id for s in src_stem.slots),
                    target_slot_ids=tuple(s.slot_id for s in new_primary_form.slots),
                    note=f"core_colex_shift:from={src_cid}:mode={submode}",
                )
            )
            event_details.update(
                {
                    "mechanism": "core_colex_shift",
                    "source_core_concept_id": src_cid,
                    "colex_mode": submode,
                    "source_etymon_id": src_stem.etymon_id,
                    "pool_exhaustion": False,
                }
            )
            if deriv_etymon_id is not None:
                event_details["derivational_etymon_id"] = deriv_etymon_id
            if partner_cid_used is not None:
                event_details["partner_source_concept_id"] = partner_cid_used
            if derived_tone_cat_used is not None:
                event_details["derived_tone_category"] = derived_tone_cat_used
            core_colex_done = True

    # If pool_shift requested (and core_colex_shift did not fire) but pool is empty, fall back cleanly.
    if mechanism == "pool_shift" and not core_colex_done and not new_pool:
        pool_exhaustion = True
        mechanism = "compound" if len(new_core) >= 2 and lexicon_config.shift_prob_compound > 0.0 else "coinage"

    if mechanism == "compound":
        # Prefer short (<= 6 stem slots) simplex stems to prevent >9-segment compound monsters.
        short_simplex: list[tuple[str, WordForm]] = []
        short_shallow: list[tuple[str, WordForm]] = []
        simplex_candidates: list[tuple[str, WordForm]] = []
        shallow_candidates: list[tuple[str, WordForm]] = []
        for cid_k, ent_k in sorted(new_core.items()):
            f0 = ent_k.citation_forms[0]
            n_stem_morphs = len(
                [m for m in f0.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)]
            )
            stem_len = _stem_slot_count(f0)
            if n_stem_morphs <= 1:
                simplex_candidates.append((cid_k, f0))
                if stem_len <= 6:
                    short_simplex.append((cid_k, f0))
            if n_stem_morphs <= 2:
                shallow_candidates.append((cid_k, f0))
                if stem_len <= 6:
                    short_shallow.append((cid_k, f0))

        if len(short_simplex) >= 2:
            stem_candidates = short_simplex
        elif len(short_shallow) >= 2:
            stem_candidates = short_shallow
        elif len(simplex_candidates) >= 2:
            stem_candidates = simplex_candidates
        else:
            stem_candidates = shallow_candidates

        if len(stem_candidates) < 2:
            for pid_k, ent_k in sorted(new_pool.items()):
                stem_candidates.append((pid_k, ent_k.citation_forms[0]))

        if len(stem_candidates) < 2:
            # Extreme fallback: single-word lexicon cannot form a 2-stem compound.
            mechanism = "coinage"
        else:
            used_pair_keys: set[tuple[str, str]] = (
                {
                    (min(str(a), str(b)), max(str(a), str(b)))
                    for a, b in used_compound_pairs
                }
                if used_compound_pairs is not None
                else set()
            )

            def _pair_is_unused(cid_x: str, cid_y: str) -> bool:
                return (min(cid_x, cid_y), max(cid_x, cid_y)) not in used_pair_keys

            start_idx = int(rng.integers(0, len(stem_candidates)))
            chosen_pair_info: tuple[str, WordForm, list[tuple[str, WordForm]]] | None = None
            chosen_fallback_info: tuple[str, WordForm, list[tuple[str, WordForm]]] | None = None
            for offset in range(len(stem_candidates)):
                idx_a = (start_idx + offset) % len(stem_candidates)
                cand_left_cid, cand_left_form = stem_candidates[idx_a]
                cand_left_len = _stem_slot_count(cand_left_form)
                cand_left_cnt = len(
                    [
                        m
                        for m in cand_left_form.morphs
                        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
                    ]
                )
                b_other = [
                    pair
                    for i, pair in enumerate(stem_candidates)
                    if i != idx_a
                    and _pair_is_unused(cand_left_cid, pair[0])
                    and pair[1].etymon_id != cand_left_form.etymon_id
                    and cand_left_len + _stem_slot_count(pair[1]) <= 9
                    and cand_left_cnt
                    + len(
                        [
                            m
                            for m in pair[1].morphs
                            if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
                        ]
                    )
                    <= 3
                ]
                if not b_other:
                    b_other = [
                        pair
                        for i, pair in enumerate(stem_candidates)
                        if i != idx_a
                        and _pair_is_unused(cand_left_cid, pair[0])
                        and cand_left_len + _stem_slot_count(pair[1]) <= 9
                    ]
                if b_other:
                    chosen_pair_info = (cand_left_cid, cand_left_form, b_other)
                    break
                if chosen_fallback_info is None:
                    fb_other = [
                        pair
                        for i, pair in enumerate(stem_candidates)
                        if i != idx_a and _pair_is_unused(cand_left_cid, pair[0])
                    ]
                    if fb_other:
                        chosen_fallback_info = (cand_left_cid, cand_left_form, fb_other)

            if chosen_pair_info is None and forced_mechanism is None:
                # Either > 9-segment monster or all candidate pairs already coined on this lineage.
                mechanism = "pool_shift" if new_pool else "coinage"
            else:
                if chosen_pair_info is not None:
                    left_cid, left_form, other_candidates = chosen_pair_info
                elif chosen_fallback_info is not None:
                    left_cid, left_form, other_candidates = chosen_fallback_info
                else:
                    left_cid, left_form = stem_candidates[start_idx]
                    other_candidates = [
                        pair for i, pair in enumerate(stem_candidates) if i != start_idx
                    ]

                right_cid, right_form = other_candidates[int(rng.integers(0, len(other_candidates)))]

                cmpd_etymon = f"ETY_CMPD_{safe_branch}_{step_order}_{safe_cid}"
                cmpd_stem_fid = f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_cmpd{step_order}"
                left_par = (
                    new_core[left_cid].paradigm
                    if left_cid in new_core
                    else (new_pool[left_cid].paradigm if left_cid in new_pool else None)
                )
                right_par = (
                    new_core[right_cid].paradigm
                    if right_cid in new_core
                    else (new_pool[right_cid].paradigm if right_cid in new_pool else None)
                )
                cmpd_stem, l_src, l_tgt, r_src, r_tgt = _build_compound_stem_form(
                    left_form,
                    right_form,
                    new_form_id=cmpd_stem_fid,
                    variety_id=variety_id,
                    concept_id=target_concept_id,
                    compound_etymon_id=cmpd_etymon,
                    left_paradigm=left_par,
                    right_paradigm=right_par,
                    grammar=grammar,
                    available_vowels=vowels,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    syllabify_fn=syllabify_fn if paradigm_templates is None else None,
                )

                if paradigm_templates is not None:
                    new_paradigm = inflect_stem(
                        cmpd_stem,
                        paradigm_templates.for_pos(old_entry.pos),
                        variety_id=variety_id,
                        concept_id=target_concept_id,
                        form_id_prefix=f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_cmpd{step_order}",
                        available_vowels=vowels,
                        affix_tone_policy=eff_policy,
                        tone_realization_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        checked_tone_categories=eff_checked,
                        tone_domain=eff_domain,
                        grammar=grammar,
                        syllabify_fn=syllabify_fn,
                    )
                    new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
                        new_core,
                        old_entry.pos,
                        new_paradigm,
                        active_citation_cell_by_pos=active_citation_cell_by_pos,
                    )
                    # Target slots on the inflected citation form corresponding to compound stems
                    # (skipping any inflectional PREFIX/SUFFIX slots cleanly).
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

                cmpd_morph_etymons = {m.etymon_id for m in cmpd_stem.morphs}
                logged_left_etymon = (
                    left_form.etymon_id
                    if left_form.etymon_id in cmpd_morph_etymons
                    else cmpd_stem.morphs[0].etymon_id
                )
                logged_right_etymon = (
                    right_form.etymon_id
                    if right_form.etymon_id in cmpd_morph_etymons
                    else cmpd_stem.morphs[-1].etymon_id
                )

                edges.append(
                    DerivationEdge(
                        edge_id=f"E_{safe_branch}_{step_order}_COMPOUND_L_{safe_cid}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.COMPOUND,
                        source_form_id=left_form.form_id,
                        target_form_id=new_primary_form.form_id,
                        source_slot_ids=l_src,
                        target_slot_ids=l_edge_tgt,
                        note=f"compound_left:{left_cid}:{logged_left_etymon}",
                    )
                )
                edges.append(
                    DerivationEdge(
                        edge_id=f"E_{safe_branch}_{step_order}_COMPOUND_R_{safe_cid}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.COMPOUND,
                        source_form_id=right_form.form_id,
                        target_form_id=new_primary_form.form_id,
                        source_slot_ids=r_src,
                        target_slot_ids=r_edge_tgt,
                        note=f"compound_right:{right_cid}:{logged_right_etymon}",
                    )
                )
                event_details.update(
                    {
                        "mechanism": "compound",
                        "left_source_concept_id": left_cid,
                        "right_source_concept_id": right_cid,
                        "left_etymon_id": logged_left_etymon,
                        "right_etymon_id": logged_right_etymon,
                        "new_etymon_id": cmpd_etymon,
                        "pool_exhaustion": pool_exhaustion,
                    }
                )

    if mechanism == "pool_shift" and not core_colex_done:
        pool_id, cluster_exhausted = _select_pool_candidate(
            target_prof,
            new_pool,
            concept_profiles,
            priors.concept if priors is not None else None,
            rng,
        )
        assert pool_id is not None
        pool_exhaustion = cluster_exhausted
        pool_entry = new_pool.pop(pool_id)
        retired_pool_ids.append(pool_id)
        src_pool_form = pool_entry.citation_forms[0]
        proto_pool_etymon_id = src_pool_form.etymon_id

        new_primary_form, new_paradigm = build_pool_shift_replacement_forms(
            pool_entry,
            target_concept_id=target_concept_id,
            target_pos=old_entry.pos,
            variety_id=variety_id,
            step_order=step_order,
            core_lexicon=new_core,
            vowels=vowels,
            paradigm_templates=paradigm_templates,
            affix_tone_policy=eff_policy,
            tone_realization_map=eff_tone_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=eff_checked,
            tone_domain=eff_domain,
            grammar=grammar,
            syllabify_fn=syllabify_fn,
            active_citation_cell_by_pos=active_citation_cell_by_pos,
        )

        edges.append(
            DerivationEdge(
                edge_id=f"E_{safe_branch}_{step_order}_SEMSHIFT_{safe_cid}",
                branch_id=branch_id,
                event_id=event_id,
                tag=EdgeTag.SEM_SHIFT,
                source_form_id=src_pool_form.form_id,
                target_form_id=new_primary_form.form_id,
                source_slot_ids=tuple(s.slot_id for s in src_pool_form.slots),
                target_slot_ids=tuple(s.slot_id for s in new_primary_form.slots),
                note=f"pool_shift:{pool_id}->{target_concept_id}:etymon={proto_pool_etymon_id}",
            )
        )
        event_details.update(
            {
                "mechanism": "pool_shift",
                "source_pool_id": pool_id,
                "proto_pool_etymon_id": proto_pool_etymon_id,
                "pool_exhaustion": pool_exhaustion,
            }
        )

    if mechanism == "coinage":
        coin_etymon = f"ETY_COIN_{safe_branch}_{step_order}_{safe_cid}"
        phonotactic = priors.phonotactic if priors is not None else None
        # Iter-5 RCC.1: Deterministically filter/build PhonotacticSampler (0 shared RNG draws)
        # strictly over segments currently attested (count >= 1) in core_lexicon (incl. paradigms)
        # AND in st.inventory so 0-count extinct / unattested phonemes can never be coined.
        live_c, live_v = _collect_live_core_inventory_segments(
            new_core, consonants, vowels, inventory=inventory
        )
        live_sampler = _build_live_coinage_sampler(
            live_c,
            live_v,
            sampler=sampler,
            phonotactic=phonotactic,
            donor_envelope=donor_envelope,
            grammar=grammar,
        )
        segs = _sample_coinage_segments_with_canon(
            live_c,
            live_v,
            rng,
            phonotactic=phonotactic,
            grammar=grammar,
            sampler=live_sampler,
            inventory=inventory,
            preset=preset,
        )
        # Always pass real grammar/syllabify_fn to build_stem_word_form so checked D* vs smooth
        # tone assignment uses the active SyllabificationGrammar (never open-syllable D2!).
        coin_syl_fn = (
            syllabify_fn
            if syllabify_fn is not None
            else (
                (lambda wf: syllabify_word(wf, grammar=grammar))
                if grammar is not None
                else None
            )
        )
        coin_stem = build_stem_word_form(
            form_id=f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_coin{step_order}",
            variety_id=variety_id,
            concept_id=target_concept_id,
            etymon_id=coin_etymon,
            segments=segs,
            rng=rng,
            tone_realization_map=eff_tone_map,
            tone_targets_map=tone_targets_map,
            tone_domain=eff_domain,
            checked_tone_categories=eff_checked,
            syllabify_fn=coin_syl_fn,
            grammar=grammar,
            stress_system=stress_system,
        )
        if paradigm_templates is not None:
            new_paradigm = inflect_stem(
                coin_stem,
                paradigm_templates.for_pos(old_entry.pos),
                variety_id=variety_id,
                concept_id=target_concept_id,
                form_id_prefix=f"F_{sanitize_id_fragment(variety_id)}_{safe_cid}_coin{step_order}",
                available_vowels=live_v,
                affix_tone_policy=eff_policy,
                tone_realization_map=eff_tone_map,
                tone_targets_map=tone_targets_map,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
                grammar=grammar,
                syllabify_fn=syllabify_fn,
            )
            new_paradigm, new_primary_form = _resolve_active_modal_citation_cell(
                new_core,
                old_entry.pos,
                new_paradigm,
                active_citation_cell_by_pos=active_citation_cell_by_pos,
            )
        else:
            if grammar is not None and find_phonotactic_violations(
                coin_stem.slots, coin_stem.boundaries, grammar
            ):
                coin_stem = repair_form_phonotactic_violations(
                    coin_stem,
                    grammar,
                    available_vowels=live_v,
                    tone_realization_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    tone_domain=eff_domain,
                    syllabify_fn=syllabify_fn,
                )
            new_primary_form = coin_stem

        edges.append(
            DerivationEdge(
                edge_id=f"E_{safe_branch}_{step_order}_COIN_{safe_cid}",
                branch_id=branch_id,
                event_id=event_id,
                tag=EdgeTag.SEM_SHIFT,
                source_form_id=old_entry.citation_forms[0].form_id,
                target_form_id=new_primary_form.form_id,
                source_slot_ids=(),
                target_slot_ids=tuple(s.slot_id for s in new_primary_form.slots),
                note=f"fresh_coinage:{coin_etymon}",
            )
        )
        event_details.update(
            {
                "mechanism": "coinage",
                "new_etymon_id": coin_etymon,
                "pool_exhaustion": pool_exhaustion,
            }
        )

    # Synonymy retention: retain displaced inherited lexeme alongside replacement with synonymy_rate.
    retain_synonym = (
        lexicon_config.synonymy_rate > 0.0
        and max_synonyms >= 2
        and float(rng.random()) < float(lexicon_config.synonymy_rate)
    )
    if retain_synonym:
        safe_vid = sanitize_id_fragment(variety_id)
        retained_forms_list: list[WordForm] = []
        seen_orig_fids: set[str] = {new_primary_form.form_id}
        used_new_fids: set[str] = {new_primary_form.form_id}
        seen_toks: set[tuple[str, ...]] = {new_primary_form.serialize_tokens()}
        for f in old_entry.citation_forms:
            if len(retained_forms_list) >= max_synonyms - 1:
                break
            if f.form_id in seen_orig_fids or f.serialize_tokens() in seen_toks:
                continue
            syn_idx = len(retained_forms_list) + 1
            syn_fid = validate_safe_identifier(
                f"F_{safe_vid}_{safe_cid}_syn{syn_idx}", field_name="form_id"
            )
            while syn_fid in used_new_fids:
                syn_idx += 1
                syn_fid = validate_safe_identifier(
                    f"F_{safe_vid}_{safe_cid}_syn{syn_idx}", field_name="form_id"
                )
            f_demoted = (
                f
                if (f.variety_id == variety_id and f.form_id == syn_fid)
                else f.model_copy(update={"variety_id": variety_id, "form_id": syn_fid})
            )
            retained_forms_list.append(f_demoted)
            seen_orig_fids.add(f.form_id)
            used_new_fids.add(syn_fid)
            seen_toks.add(f_demoted.serialize_tokens())
        citation_forms = (new_primary_form,) + tuple(retained_forms_list)
    else:
        citation_forms = (new_primary_form,)

    event_details["retained_synonym"] = len(citation_forms) > 1
    new_core[target_concept_id] = old_entry.model_copy(
        update={
            "citation_forms": citation_forms,
            "paradigm": new_paradigm,
        }
    )

    event_t_ky = _deterministic_timestamp_jitter(
        jitter_seed,
        branch_id,
        event_id,
        t_lo_ky,
        t_hi_ky,
        time_from_root_ky,
    )
    event = SimulationEventTruth(
        event_id=event_id,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=event_t_ky,
        event_kind="semantic_shift",
        affected_concept_ids=(target_concept_id,),
        affected_form_ids=(new_primary_form.form_id,),
        details=event_details,
    )

    return LexicalReplacementResult(
        core_lexicon=new_core,
        latent_pool=new_pool,
        retired_pool_ids=tuple(retired_pool_ids),
        replaced_concept_ids=(target_concept_id,),
        edges=tuple(edges),
        events=(event,),
        mean_segment_length=mean_len,
        erosion_compounding_boosted=erosion_boosted,
    )


def trigger_lexical_replacement(
    core_lexicon: Mapping[str, LexemeEntry],
    latent_pool: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    consonants: Sequence[str],
    vowels: Sequence[str],
    *,
    variety_id: str,
    branch_id: str,
    step_order_start: int,
    time_from_root_ky: float,
    dt_ky: float,
    r_lex_branch: float,
    lexicon_config: LexiconConfig,
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
    paradigm_templates: ParadigmTemplateSet | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
    erosion_compounding_threshold_segments: float = 2.8,
    target_word_length_segments: float = 5.0,
    effective_borrowing_rate_per_ky: float = 0.0,
    contact_borrowing_hazard_offset: Mapping[str, float] | float | None = None,
    shared_turnover_coupling: float = 0.70,
    max_synonyms: int = 2,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    donor_envelope: DonorEnvelope | None = None,
    stress_system: str | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    t_lo_ky: float | None = None,
    t_hi_ky: float | None = None,
    jitter_seed: int | None = None,
    active_citation_cell_by_pos: Mapping[PartOfSpeech, str] | None = None,
    used_compound_pairs: Collection[tuple[str, str]] | None = None,
    preset: PresetName | None = None,
    is_isolating: bool = False,
) -> LexicalReplacementResult:
    """Sweep core concepts on one branch/interval and trigger replacements by concept stability.

    When horizontal borrowing is active (via ``effective_borrowing_rate_per_ky`` or
    ``contact_borrowing_hazard_offset``), internal replacement hazard on each concept is
    coupled via ``compute_coupled_replacement_rate`` scaled by ``shared_turnover_coupling``
    and concept ``borrowability_b``.
    """
    current_core = dict(core_lexicon)
    current_pool = dict(latent_pool)
    mean_len = compute_mean_segment_length(current_core)
    _, _, _, boosted = compute_effective_shift_probabilities(
        lexicon_config,
        mean_len,
        erosion_compounding_threshold_segments=erosion_compounding_threshold_segments,
        target_word_length_segments=target_word_length_segments,
    )

    if dt_ky <= 0.0 or r_lex_branch <= 0.0 or lexicon_config.base_replacement_rate_per_ky <= 0.0:
        return LexicalReplacementResult(
            core_lexicon=current_core,
            latent_pool=current_pool,
            mean_segment_length=mean_len,
            erosion_compounding_boosted=boosted,
        )

    ordered_cids = sorted(current_core)
    raw_b_by_cid: dict[str, float] = {}
    for cid in ordered_cids:
        prof = concept_profiles.get(cid)
        raw_b_by_cid[cid] = float(prof.borrowability_b) if prof is not None else 0.25
    mean_b = sum(raw_b_by_cid.values()) / float(len(raw_b_by_cid)) if raw_b_by_cid else 1.0
    b_norm_denom = max(mean_b, 1e-6)

    scalar_loan_rate = max(0.0, float(effective_borrowing_rate_per_ky))
    if isinstance(contact_borrowing_hazard_offset, (int, float)):
        scalar_loan_rate = max(scalar_loan_rate, float(contact_borrowing_hazard_offset))
    per_concept_loan_map = (
        contact_borrowing_hazard_offset
        if isinstance(contact_borrowing_hazard_offset, Mapping)
        else None
    )

    retired: list[str] = []
    replaced: list[str] = []
    all_edges: list[DerivationEdge] = []
    all_events: list[SimulationEventTruth] = []
    live_used_pairs: set[tuple[str, str]] = (
        {(min(str(a), str(b)), max(str(a), str(b))) for a, b in used_compound_pairs}
        if used_compound_pairs is not None
        else set()
    )
    step_cursor = step_order_start

    for cid in ordered_cids:
        prof = concept_profiles.get(cid)
        gamma = prof.stability_gamma if prof is not None else 1.0
        base_rate = gamma * float(lexicon_config.base_replacement_rate_per_ky) * float(r_lex_branch)
        if per_concept_loan_map is not None:
            lam_loan_c = max(0.0, float(per_concept_loan_map.get(cid, 0.0)))
        elif scalar_loan_rate > 0.0:
            rel_b = raw_b_by_cid[cid] / b_norm_denom
            lam_loan_c = scalar_loan_rate * rel_b
        else:
            lam_loan_c = 0.0

        rate = compute_coupled_replacement_rate(
            base_rate,
            lam_loan_c,
            shared_turnover_coupling=shared_turnover_coupling,
        )
        p_replace = 1.0 - math.exp(-max(0.0, rate) * float(dt_ky))
        if float(rng.random()) >= p_replace:
            continue

        res = replace_single_concept(
            cid,
            current_core,
            current_pool,
            concept_profiles,
            consonants,
            vowels,
            variety_id=variety_id,
            branch_id=branch_id,
            step_order=step_cursor,
            time_from_root_ky=time_from_root_ky,
            lexicon_config=lexicon_config,
            rng=rng,
            priors=priors,
            paradigm_templates=paradigm_templates,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            affix_tone_policy=affix_tone_policy,
            checked_tone_categories=checked_tone_categories,
            inventory=inventory,
            erosion_compounding_threshold_segments=erosion_compounding_threshold_segments,
            target_word_length_segments=target_word_length_segments,
            max_synonyms=max_synonyms,
            grammar=grammar,
            sampler=sampler,
            donor_envelope=donor_envelope,
            stress_system=stress_system,
            syllabify_fn=syllabify_fn,
            t_lo_ky=t_lo_ky,
            t_hi_ky=t_hi_ky,
            jitter_seed=jitter_seed,
            active_citation_cell_by_pos=active_citation_cell_by_pos,
            used_compound_pairs=live_used_pairs,
            preset=preset,
            is_isolating=is_isolating,
        )
        current_core = dict(res.core_lexicon)
        current_pool = dict(res.latent_pool)
        retired.extend(res.retired_pool_ids)
        replaced.extend(res.replaced_concept_ids)
        all_edges.extend(res.edges)
        all_events.extend(res.events)
        for ev_c in res.events:
            if ev_c.details.get("mechanism") == "compound":
                l_src = ev_c.details.get("left_source_concept_id")
                r_src = ev_c.details.get("right_source_concept_id")
                if isinstance(l_src, str) and isinstance(r_src, str):
                    live_used_pairs.add((min(l_src, r_src), max(l_src, r_src)))
        boosted = boosted or res.erosion_compounding_boosted
        step_cursor += 1

    # Preserve exact causal execution order while guaranteeing monotonically non-decreasing
    # continuous timestamps across step_order within this slice (zero step_order/time inversions).
    if len(all_events) > 1:
        sorted_ts = sorted(ev.time_from_root_ky for ev in all_events)
        all_events = [
            ev.model_copy(update={"time_from_root_ky": t_val})
            for ev, t_val in zip(all_events, sorted_ts, strict=True)
        ]

    return LexicalReplacementResult(
        core_lexicon=current_core,
        latent_pool=current_pool,
        retired_pool_ids=tuple(retired),
        replaced_concept_ids=tuple(replaced),
        edges=tuple(all_edges),
        events=tuple(all_events),
        mean_segment_length=mean_len,
        erosion_compounding_boosted=boosted,
    )


__all__ = [
    "LexicalReplacementResult",
    "ReplacementMechanism",
    "build_pool_shift_replacement_forms",
    "compute_coupled_replacement_rate",
    "compute_effective_shift_probabilities",
    "compute_mean_segment_length",
    "replace_single_concept",
    "trigger_lexical_replacement",
]
