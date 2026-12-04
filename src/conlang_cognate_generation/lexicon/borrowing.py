"""Time-sliced ``ContacTrees`` horizontal borrowing and articulatory nativization.

Models contemporaneous lineage-to-lineage borrowing and external substrate loans:
- Baseline branch hazard ``b_100^(0) ~ LogNormal(mu=ln(1.5), sigma=1.0)`` loans per
  100 items per ky, modulated by ``geography.normalized_contact_factor(branch, t_ky)``
  and each concept's empirical WOLD ``borrowability_b``.
- Donors sampled strictly from contemporaneous active branches ``A(t) \\ {recipient}``
  proportional to ``geography.donor_contact_weights(recipient, t_ky)``.
- Out-of-inventory BIPA segments nativized via minimum weighted articulatory feature
  distance (``phonology.features``) within matching syllabicity class; donor internal
  morphs collapsed into a single borrowed root morph by default and re-inflected in
  the recipient's active paradigm template.
- Exported cognacy metadata assigned per ``LoanCognacyMode`` (``STRATIFIED``,
  ``ALWAYS_LUMPED``, ``ALWAYS_SEPARATE``, ``FLAGGED_DOUBT``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Final

import numpy as np
from pydantic import Field

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    generate_phonotactic_segments,
    sample_cv_skeleton,
    sanitize_id_fragment,
)
from conlang_cognate_generation.lexicon.replacement import _extract_stem_only_form
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmTemplateSet,
    inflect_stem,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    chao_tone_distance,
    feature_distance,
    get_feature_vector,
    is_chao_tone_token,
    nearest_bipa_segment,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.prosody import chao_to_targets
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    LoanCognacyMode,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    SynthPhyloModel,
    UnitFloat,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import BorrowingConfig
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    ToneLevelVal,
    WordForm,
)
from conlang_cognate_generation.tree.geography import SimulatedGeography

EXTERNAL_SUBSTRATE_NODE_ID: Final[str] = "EXTERNAL_SUBSTRATE"

# Typologically common extra BIPA segments used when generating external substrate words
# before recipient nativization.
_SUBSTRATE_EXTRA_CONSONANTS: Final[tuple[str, ...]] = (
    "p", "t", "k", "q", "b", "d", "g", "m", "n", "ŋ",
    "f", "θ", "s", "ʃ", "x", "h", "ts", "tʃ", "l", "r", "w", "j",
)
_SUBSTRATE_EXTRA_VOWELS: Final[tuple[str, ...]] = ("a", "e", "i", "o", "u", "y", "ə", "ɛ", "ɔ")


class LoanCognacyMetadata(SynthPhyloModel):
    """Ground-truth and CLDF-exported cognacy classification for one horizontal loan."""

    loan_event_id: NonEmptyStr
    recipient_branch_id: NonEmptyStr
    donor_branch_id: NonEmptyStr | None = None
    donor_node_id: NonEmptyStr
    concept_id: NonEmptyStr
    t_loan_ky: NonNegFloat
    total_depth_ky: PosFloat
    loan_age_fraction: UnitFloat
    is_cryptic: bool
    is_external_substrate: bool = False
    true_donor_etymon_id: NonEmptyStr
    exported_cognateset_id: NonEmptyStr
    doubt: bool = False
    loan_cognacy_mode: LoanCognacyMode
    nativized_segment_count: int = Field(default=0, ge=0)
    mean_nativization_distance: float = Field(default=0.0, ge=0.0)


class BorrowingResult(SynthPhyloModel):
    """Result bundle returned by borrowing execution over one event or time slice."""

    recipient_lexicon: dict[NonEmptyStr, LexemeEntry]
    loan_records: tuple[LoanCognacyMetadata, ...] = ()
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()


def sample_branch_borrowing_baseline(
    borrowing_config: BorrowingConfig,
    rng_or_seed: np.random.Generator | SeedHierarchy,
    *,
    branch_id: str | None = None,
) -> float:
    """Sample branch baseline hazard ``b_100^(0) ~ LogNormal(mu, sigma)`` (loans / 100 items / ky)."""
    if not borrowing_config.enabled:
        return 0.0
    if isinstance(rng_or_seed, SeedHierarchy):
        if branch_id is None:
            raise ValueError("branch_id is required when passing SeedHierarchy")
        rng = rng_or_seed.branch_generator("borrowing", branch_id=branch_id, subkey="baseline_hazard")
    else:
        rng = rng_or_seed
    return float(
        rng.lognormal(
            mean=float(borrowing_config.lognormal_mu),
            sigma=float(borrowing_config.lognormal_sigma),
        )
    )


def assign_loan_cognacy_metadata(
    *,
    loan_event_id: str,
    recipient_branch_id: str,
    donor_branch_id: str | None,
    donor_node_id: str,
    concept_id: str,
    t_loan_ky: float,
    total_depth_ky: float,
    true_donor_etymon_id: str,
    borrowing_config: BorrowingConfig,
    is_external_substrate: bool = False,
    nativized_segment_count: int = 0,
    mean_nativization_distance: float = 0.0,
) -> LoanCognacyMetadata:
    """Assign exported cognateset ID, cryptic flag, and doubt flag per ``LoanCognacyMode``."""
    age_frac = min(1.0, max(0.0, (float(total_depth_ky) - float(t_loan_ky)) / float(total_depth_ky)))
    mode = borrowing_config.loan_cognacy_mode
    safe_evt = sanitize_id_fragment(loan_event_id)
    separate_id = f"ETY_EXTLOAN_{safe_evt}" if is_external_substrate else f"ETY_LOAN_{safe_evt}"
    early_cryptic = (not is_external_substrate) and (
        age_frac >= float(borrowing_config.cryptic_loan_age_fraction)
    )

    if mode is LoanCognacyMode.STRATIFIED:
        if early_cryptic:
            exported_id = true_donor_etymon_id
            is_cryptic = True
            doubt = False
        else:
            exported_id = separate_id
            is_cryptic = False
            doubt = False
    elif mode is LoanCognacyMode.ALWAYS_LUMPED:
        if is_external_substrate:
            exported_id = separate_id
            is_cryptic = False
            doubt = False
        else:
            exported_id = true_donor_etymon_id
            is_cryptic = True
            doubt = False
    elif mode is LoanCognacyMode.ALWAYS_SEPARATE:
        exported_id = separate_id
        is_cryptic = False
        doubt = False
    else:
        # LoanCognacyMode.FLAGGED_DOUBT
        exported_id = separate_id if is_external_substrate else true_donor_etymon_id
        is_cryptic = early_cryptic
        doubt = True

    return LoanCognacyMetadata(
        loan_event_id=loan_event_id,
        recipient_branch_id=recipient_branch_id,
        donor_branch_id=donor_branch_id,
        donor_node_id=donor_node_id,
        concept_id=concept_id,
        t_loan_ky=float(t_loan_ky),
        total_depth_ky=float(total_depth_ky),
        loan_age_fraction=age_frac,
        is_cryptic=is_cryptic,
        is_external_substrate=is_external_substrate,
        true_donor_etymon_id=true_donor_etymon_id,
        exported_cognateset_id=exported_id,
        doubt=doubt,
        loan_cognacy_mode=mode,
        nativized_segment_count=nativized_segment_count,
        mean_nativization_distance=mean_nativization_distance,
    )


def nativize_segment(
    symbol: str,
    recipient_inventory: Sequence[str],
) -> tuple[str, float]:
    """Map an out-of-inventory BIPA segment to the closest segment in ``recipient_inventory``.

    Restricts candidates to matching syllabicity (consonant -> consonant, vowel -> vowel)
    whenever available, minimizing weighted articulatory feature distance via
    ``phonology.features.nearest_bipa_segment``.
    """
    canon_sym = validate_bipa_token(symbol, allow_chao_tone=False)
    clean_inv = tuple(dict.fromkeys(validate_bipa_token(s, allow_chao_tone=False) for s in recipient_inventory))
    if not clean_inv:
        raise ValueError("recipient_inventory must be non-empty")
    if canon_sym in clean_inv:
        return canon_sym, 0.0

    src_fv = get_feature_vector(canon_sym)
    is_vowel = src_fv["syllabic"] == "+"
    same_class = tuple(
        s for s in clean_inv if (get_feature_vector(s)["syllabic"] == "+") == is_vowel
    )
    pool = same_class if same_class else clean_inv
    mapped = nearest_bipa_segment(src_fv, candidates=pool)
    return mapped, float(feature_distance(canon_sym, mapped))


def _nativize_tone_for_recipient(
    donor_tone: ToneAuto | None,
    recipient_tone_realization_map: Mapping[str, str] | None,
    recipient_tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    *,
    tone_id: str,
    docked_slot_id: str,
) -> ToneAuto | None:
    """Adapt or assign a tone on a borrowed vowel nucleus to match recipient's tonal system."""
    if not recipient_tone_realization_map:
        return None
    cats = sorted(recipient_tone_realization_map)
    if donor_tone is not None and donor_tone.surface_chao is not None:
        best_cat = min(
            cats,
            key=lambda cat: (
                chao_tone_distance(donor_tone.surface_chao, recipient_tone_realization_map[cat]),
                cat,
            ),
        )
    else:
        # Unmarked default tone closest to mid level ³³.
        best_cat = min(
            cats,
            key=lambda cat: (chao_tone_distance("³³", recipient_tone_realization_map[cat]), cat),
        )
    chao = recipient_tone_realization_map[best_cat]
    targets: tuple[ToneLevelVal, ...] = (
        recipient_tone_targets_map[best_cat]
        if recipient_tone_targets_map is not None and best_cat in recipient_tone_targets_map
        else (chao_to_targets(chao) if is_chao_tone_token(chao) else ("M",))
    )
    return ToneAuto(
        tone_id=tone_id,
        targets=targets,
        docked_nucleus_slot_id=docked_slot_id,
        surface_chao=chao,
        tone_category=best_cat,
    )


def execute_borrowing_event(
    *,
    concept_id: str,
    donor_form: WordForm,
    recipient_entry: LexemeEntry,
    recipient_variety_id: str,
    recipient_branch_id: str,
    donor_branch_id: str | None,
    donor_node_id: str,
    recipient_consonants: Sequence[str],
    recipient_vowels: Sequence[str],
    t_loan_ky: float,
    total_depth_ky: float,
    step_order: int,
    borrowing_config: BorrowingConfig,
    is_external_substrate: bool = False,
    collapse_donor_morphs: bool = True,
    recipient_paradigm_templates: ParadigmTemplateSet | None = None,
    recipient_tone_realization_map: Mapping[str, str] | None = None,
    recipient_tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[LexemeEntry, LoanCognacyMetadata, DerivationEdge, SimulationEventTruth]:
    """Copy a donor citation stem, nativize out-of-inventory segments, and re-inflect in recipient."""
    safe_branch = sanitize_id_fragment(recipient_branch_id)
    safe_cid = sanitize_id_fragment(concept_id)
    loan_event_id = f"EVT_LOAN_{safe_branch}_{step_order}_{safe_cid}"

    donor_stem = _extract_stem_only_form(
        donor_form,
        new_form_id=f"F_TMP_{safe_branch}_{step_order}_{safe_cid}",
        variety_id=recipient_variety_id,
        concept_id=concept_id,
    )
    recipient_inv = tuple(dict.fromkeys(list(recipient_consonants) + list(recipient_vowels)))

    # Map segments & compute nativization statistics.
    mapped_symbols: list[str] = []
    nativized_count = 0
    distances: list[float] = []
    for slot in donor_stem.slots:
        if borrowing_config.nativize_segments:
            mapped, dist = nativize_segment(slot.symbol, recipient_inv)
            if mapped != canonicalize_bipa_token(slot.symbol):
                nativized_count += 1
                distances.append(dist)
            mapped_symbols.append(mapped)
        else:
            mapped_symbols.append(slot.symbol)

    mean_dist = float(sum(distances) / len(distances)) if distances else 0.0
    true_donor_etymon_id = donor_form.etymon_id

    metadata = assign_loan_cognacy_metadata(
        loan_event_id=loan_event_id,
        recipient_branch_id=recipient_branch_id,
        donor_branch_id=donor_branch_id,
        donor_node_id=donor_node_id,
        concept_id=concept_id,
        t_loan_ky=t_loan_ky,
        total_depth_ky=total_depth_ky,
        true_donor_etymon_id=true_donor_etymon_id,
        borrowing_config=borrowing_config,
        is_external_substrate=is_external_substrate,
        nativized_segment_count=nativized_count,
        mean_nativization_distance=mean_dist,
    )

    stem_fid = validate_safe_identifier(
        f"F_{sanitize_id_fragment(recipient_variety_id)}_{safe_cid}_loan{step_order}",
        field_name="form_id",
    )
    safe_fid = sanitize_id_fragment(stem_fid)

    # Index donor tones by source slot_id.
    donor_tone_by_slot: dict[str, ToneAuto] = {}
    for tone in donor_stem.tones:
        if tone.docked_nucleus_slot_id is not None and tone.docked_nucleus_slot_id not in donor_tone_by_slot:
            donor_tone_by_slot[tone.docked_nucleus_slot_id] = tone

    new_morphs: list[Morph] = []
    new_slots: list[SegSlot] = []
    new_boundaries: list[BoundarySlot] = []
    new_tones: list[ToneAuto] = []

    if collapse_donor_morphs:
        root_mid = f"M_{safe_fid}_loanroot"
        new_morphs.append(
            Morph(
                morph_id=root_mid,
                etymon_id=metadata.exported_cognateset_id,
                role=MorphRole.ROOT,
                is_borrowed=True,
                donor_node_id=donor_node_id,
            )
        )
        for idx, (src_slot, mapped_sym) in enumerate(zip(donor_stem.slots, mapped_symbols, strict=True)):
            sid = f"S_{safe_fid}_{idx}"
            new_slots.append(
                SegSlot(
                    slot_id=sid,
                    symbol=mapped_sym,
                    morph_id=root_mid,
                    origin_etymon_id=true_donor_etymon_id,
                    is_borrowed=True,
                )
            )
            if get_feature_vector(mapped_sym)["syllabic"] == "+":
                adapted_tone = _nativize_tone_for_recipient(
                    donor_tone_by_slot.get(src_slot.slot_id),
                    recipient_tone_realization_map,
                    recipient_tone_targets_map,
                    tone_id=f"T_{safe_fid}_{idx}",
                    docked_slot_id=sid,
                )
                if adapted_tone is not None:
                    new_tones.append(adapted_tone)
    else:
        is_separated = (
            is_external_substrate
            or borrowing_config.loan_cognacy_mode is LoanCognacyMode.ALWAYS_SEPARATE
            or (
                borrowing_config.loan_cognacy_mode is LoanCognacyMode.STRATIFIED
                and not metadata.is_cryptic
            )
        )
        primary_idx = next(
            (i for i, m in enumerate(donor_stem.morphs) if m.role is MorphRole.ROOT),
            len(donor_stem.morphs) - 1,
        )
        morph_map: dict[str, str] = {}
        for idx, m in enumerate(donor_stem.morphs):
            nmid = f"M_{safe_fid}_{idx}"
            morph_map[m.morph_id] = nmid
            if is_separated:
                morph_etymon = (
                    metadata.exported_cognateset_id
                    if idx == primary_idx
                    else f"{metadata.exported_cognateset_id}_M{idx}"
                )
            else:
                # Lumped / cryptic / flagged-doubt multi-morph loan: preserve each
                # donor constituent morph's own etymon_id cleanly.
                morph_etymon = m.etymon_id
            new_morphs.append(
                m.model_copy(
                    update={
                        "morph_id": nmid,
                        "etymon_id": morph_etymon,
                        "is_borrowed": True,
                        "donor_node_id": donor_node_id,
                    }
                )
            )
        for idx, (src_slot, mapped_sym) in enumerate(zip(donor_stem.slots, mapped_symbols, strict=True)):
            sid = f"S_{safe_fid}_{idx}"
            new_slots.append(
                SegSlot(
                    slot_id=sid,
                    symbol=mapped_sym,
                    morph_id=morph_map[src_slot.morph_id],
                    origin_etymon_id=src_slot.origin_etymon_id or true_donor_etymon_id,
                    is_borrowed=True,
                )
            )
            if get_feature_vector(mapped_sym)["syllabic"] == "+":
                adapted_tone = _nativize_tone_for_recipient(
                    donor_tone_by_slot.get(src_slot.slot_id),
                    recipient_tone_realization_map,
                    recipient_tone_targets_map,
                    tone_id=f"T_{safe_fid}_{idx}",
                    docked_slot_id=sid,
                )
                if adapted_tone is not None:
                    new_tones.append(adapted_tone)
        for idx, b in enumerate(donor_stem.boundaries):
            if 0 <= b.after_slot_index < len(new_slots) - 1:
                new_boundaries.append(
                    BoundarySlot(
                        boundary_id=f"B_{safe_fid}_{idx}",
                        symbol=b.symbol,
                        after_slot_index=b.after_slot_index,
                        left_morph_id=new_slots[b.after_slot_index].morph_id,
                        right_morph_id=new_slots[b.after_slot_index + 1].morph_id,
                    )
                )

    borrowed_stem = WordForm(
        form_id=stem_fid,
        variety_id=validate_safe_identifier(recipient_variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=tuple(new_slots),
        boundaries=tuple(new_boundaries),
        morphs=tuple(new_morphs),
        tones=tuple(new_tones),
        syllables=(),
        etymon_id=metadata.exported_cognateset_id,
        is_loan=True,
        loan_event_id=loan_event_id,
        has_noise=False,
    )

    new_paradigm: InflectionalParadigm | None = None
    if recipient_paradigm_templates is not None:
        new_paradigm = inflect_stem(
            borrowed_stem,
            recipient_paradigm_templates.for_pos(recipient_entry.pos),
            variety_id=recipient_variety_id,
            concept_id=concept_id,
            form_id_prefix=stem_fid,
            available_vowels=recipient_vowels,
            syllabify_fn=syllabify_fn,
        )
        cit_cell = next(c for c in new_paradigm.cells if c.cell_id == new_paradigm.citation_cell_id)
        final_form = cit_cell.form
    else:
        final_form = syllabify_fn(borrowed_stem) if syllabify_fn is not None else borrowed_stem

    updated_entry = recipient_entry.model_copy(
        update={
            "citation_forms": (final_form,),
            "paradigm": new_paradigm,
        }
    )

    edge = DerivationEdge(
        edge_id=f"E_{safe_branch}_{step_order}_LOAN_{safe_cid}",
        branch_id=recipient_branch_id,
        event_id=loan_event_id,
        tag=EdgeTag.LOAN,
        source_form_id=donor_form.form_id,
        target_form_id=final_form.form_id,
        source_slot_ids=tuple(s.slot_id for s in donor_stem.slots),
        target_slot_ids=tuple(s.slot_id for s in final_form.slots if s.is_borrowed),
        note=(
            f"loan:donor={donor_node_id}:mode={metadata.loan_cognacy_mode.value}:"
            f"cryptic={metadata.is_cryptic}:nativized={nativized_count}"
        ),
    )

    event = SimulationEventTruth(
        event_id=loan_event_id,
        branch_id=recipient_branch_id,
        step_order=step_order,
        time_from_root_ky=float(t_loan_ky),
        event_kind="borrowing",
        donor_node_id=donor_node_id,
        affected_concept_ids=(concept_id,),
        affected_form_ids=(final_form.form_id,),
        details={
            "donor_branch_id": donor_branch_id,
            "is_external_substrate": is_external_substrate,
            "loan_age_fraction": round(metadata.loan_age_fraction, 6),
            "is_cryptic": metadata.is_cryptic,
            "doubt": metadata.doubt,
            "loan_cognacy_mode": metadata.loan_cognacy_mode.value,
            "true_donor_etymon_id": true_donor_etymon_id,
            "exported_cognateset_id": metadata.exported_cognateset_id,
            "nativized_segment_count": nativized_count,
            "mean_nativization_distance": round(mean_dist, 6),
        },
    )

    return updated_entry, metadata, edge, event


def _build_external_substrate_form(
    *,
    concept_id: str,
    step_order: int,
    recipient_branch_id: str,
    recipient_consonants: Sequence[str],
    recipient_vowels: Sequence[str],
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
) -> WordForm:
    """Generate a synthetic external-substrate source form prior to recipient nativization."""
    sub_c = tuple(dict.fromkeys(list(recipient_consonants) + list(_SUBSTRATE_EXTRA_CONSONANTS)))
    sub_v = tuple(dict.fromkeys(list(recipient_vowels) + list(_SUBSTRATE_EXTRA_VOWELS)))
    phonotactic = priors.phonotactic if priors is not None else None
    skel = sample_cv_skeleton(phonotactic, rng, min_length=2, max_length=6)
    segs = generate_phonotactic_segments(skel, sub_c, sub_v, rng, phonotactic=phonotactic)

    safe_branch = sanitize_id_fragment(recipient_branch_id)
    safe_cid = sanitize_id_fragment(concept_id)
    sub_etymon = f"ETY_SUBSTRATE_{safe_branch}_{step_order}_{safe_cid}"
    fid = validate_safe_identifier(f"F_EXT_{safe_branch}_{step_order}_{safe_cid}", field_name="form_id")
    mid = f"M_{fid}_0"
    slots = tuple(
        SegSlot(
            slot_id=f"S_{fid}_{idx}",
            symbol=sym,
            morph_id=mid,
            origin_etymon_id=sub_etymon,
            is_borrowed=True,
        )
        for idx, sym in enumerate(segs)
    )
    return WordForm(
        form_id=fid,
        variety_id=EXTERNAL_SUBSTRATE_NODE_ID,
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=slots,
        boundaries=(),
        morphs=(
            Morph(
                morph_id=mid,
                etymon_id=sub_etymon,
                role=MorphRole.ROOT,
                is_borrowed=True,
                donor_node_id=EXTERNAL_SUBSTRATE_NODE_ID,
            ),
        ),
        tones=(),
        syllables=(),
        etymon_id=sub_etymon,
        is_loan=True,
    )


def simulate_time_slice_borrowing(
    *,
    recipient_branch_id: str,
    recipient_variety_id: str,
    recipient_lexicon: Mapping[str, LexemeEntry],
    contemporaneous_lexicons: Mapping[str, Mapping[str, LexemeEntry]],
    concept_profiles: Mapping[str, ConceptProfile],
    geography: SimulatedGeography,
    borrowing_config: BorrowingConfig,
    branch_baseline_b100: float,
    t_start_ky: float,
    t_end_ky: float,
    step_order_start: int,
    recipient_consonants: Sequence[str],
    recipient_vowels: Sequence[str],
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
    recipient_paradigm_templates: ParadigmTemplateSet | None = None,
    recipient_tone_realization_map: Mapping[str, str] | None = None,
    recipient_tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    collapse_donor_morphs: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
) -> BorrowingResult:
    """Simulate ``ContacTrees`` horizontal borrowing on ``recipient_branch_id`` across ``[t_start_ky, t_end_ky]``."""
    dt = float(t_end_ky) - float(t_start_ky)
    if not borrowing_config.enabled or dt <= 0.0:
        return BorrowingResult(recipient_lexicon=dict(recipient_lexicon))

    t_mid = 0.5 * (float(t_start_ky) + float(t_end_ky))
    total_depth = float(geography.phylogeny.total_depth_ky)

    # Strictly contemporaneous active branches A(t) \ {recipient}.
    active_ids = {edge.branch_id for edge in geography.phylogeny.active_branches_at(t_mid)}
    if recipient_branch_id not in active_ids:
        return BorrowingResult(recipient_lexicon=dict(recipient_lexicon))

    c_factor = geography.normalized_contact_factor(recipient_branch_id, t_mid)
    raw_donor_weights = geography.donor_contact_weights(recipient_branch_id, t_mid)
    donor_weights = {
        bid: float(w)
        for bid, w in raw_donor_weights.items()
        if bid != recipient_branch_id
        and bid in active_ids
        and bid in contemporaneous_lexicons
        and w > 0.0
    }
    donor_weight_sum = sum(donor_weights.values())
    donor_branches = sorted(donor_weights)
    donor_probs = (
        np.array([donor_weights[b] / donor_weight_sum for b in donor_branches], dtype=np.float64)
        if donor_weight_sum > 0.0
        else np.array([], dtype=np.float64)
    )

    branch_geo = geography.branch(recipient_branch_id)
    # Isolated island barriers suppress both tree-internal and external substrate contact;
    # mainland lineages retain external substrate contact even if tree peers jumped to islands.
    ext_contact_scale = min(0.05, c_factor) if branch_geo.is_island_barrier else 1.0

    # Normalize raw WOLD borrowability_b by its active core mean so mean hazard matches the
    # calibrated branch_baseline_b100 / external_substrate_rate_per_100_ky rates while
    # preserving exact relative borrowability ordering across concepts.
    ordered_cids = sorted(recipient_lexicon)
    raw_b_by_cid: dict[str, float] = {}
    for cid in ordered_cids:
        prof = concept_profiles.get(cid)
        raw_b_by_cid[cid] = float(prof.borrowability_b) if prof is not None else 0.25
    mean_b = sum(raw_b_by_cid.values()) / float(len(raw_b_by_cid)) if raw_b_by_cid else 1.0
    b_norm_denom = max(mean_b, 1e-6)

    updated_lexicon = dict(recipient_lexicon)
    loan_records: list[LoanCognacyMetadata] = []
    edges: list[DerivationEdge] = []
    events: list[SimulationEventTruth] = []
    step_cursor = step_order_start

    for cid in ordered_cids:
        b_concept = raw_b_by_cid[cid]
        if b_concept <= 0.0:
            continue
        rel_b = b_concept / b_norm_denom

        rate_internal = (
            (float(branch_baseline_b100) / 100.0) * c_factor * rel_b
            if donor_weight_sum > 1e-12
            else 0.0
        )
        rate_external = (
            (float(borrowing_config.external_substrate_rate_per_100_ky) / 100.0)
            * ext_contact_scale
            * rel_b
        )
        total_rate = rate_internal + rate_external
        if total_rate <= 0.0:
            continue

        p_loan = 1.0 - math.exp(-total_rate * dt)
        if float(rng.random()) >= p_loan:
            continue

        u_time = float(rng.random())
        use_internal = rate_internal > 0.0 and float(rng.random()) < (rate_internal / total_rate)

        if use_internal:
            donor_bid = donor_branches[int(rng.choice(len(donor_branches), p=donor_probs))]
            donor_lex = contemporaneous_lexicons[donor_bid]
            if cid not in donor_lex:
                continue
            donor_form = donor_lex[cid].citation_forms[0]
            donor_geo = geography.branch(donor_bid)
            donor_node_id = donor_geo.child_id
            is_ext = False
            lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky), float(donor_geo.t_start_ky))
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky), float(donor_geo.t_end_ky))
            t_loan = lo_t + u_time * max(0.0, hi_t - lo_t) if hi_t >= lo_t else t_mid
        else:
            donor_bid = None
            donor_node_id = EXTERNAL_SUBSTRATE_NODE_ID
            donor_form = _build_external_substrate_form(
                concept_id=cid,
                step_order=step_cursor,
                recipient_branch_id=recipient_branch_id,
                recipient_consonants=recipient_consonants,
                recipient_vowels=recipient_vowels,
                rng=rng,
                priors=priors,
            )
            is_ext = True
            lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky))
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky))
            t_loan = lo_t + u_time * max(0.0, hi_t - lo_t) if hi_t >= lo_t else t_mid

        new_entry, meta, edge, event = execute_borrowing_event(
            concept_id=cid,
            donor_form=donor_form,
            recipient_entry=updated_lexicon[cid],
            recipient_variety_id=recipient_variety_id,
            recipient_branch_id=recipient_branch_id,
            donor_branch_id=donor_bid,
            donor_node_id=donor_node_id,
            recipient_consonants=recipient_consonants,
            recipient_vowels=recipient_vowels,
            t_loan_ky=t_loan,
            total_depth_ky=total_depth,
            step_order=step_cursor,
            borrowing_config=borrowing_config,
            is_external_substrate=is_ext,
            collapse_donor_morphs=collapse_donor_morphs,
            recipient_paradigm_templates=recipient_paradigm_templates,
            recipient_tone_realization_map=recipient_tone_realization_map,
            recipient_tone_targets_map=recipient_tone_targets_map,
            syllabify_fn=syllabify_fn,
        )
        updated_lexicon[cid] = new_entry
        loan_records.append(meta)
        edges.append(edge)
        events.append(event)
        step_cursor += 1

    return BorrowingResult(
        recipient_lexicon=updated_lexicon,
        loan_records=tuple(loan_records),
        edges=tuple(edges),
        events=tuple(events),
    )


__all__ = [
    "EXTERNAL_SUBSTRATE_NODE_ID",
    "BorrowingResult",
    "LoanCognacyMetadata",
    "assign_loan_cognacy_metadata",
    "execute_borrowing_event",
    "nativize_segment",
    "sample_branch_borrowing_baseline",
    "simulate_time_slice_borrowing",
]
