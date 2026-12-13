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
from typing import Any, Final

import numpy as np
from pydantic import Field

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    _is_checked_coda_symbol,
    _is_reduced_minor_presyllable,
    _pick_high_tone_category,
    _resolve_single_level_tone,
    _resolve_targets_for_cat,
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
    parse_chao_tone,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.prosody import chao_to_targets
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    LoanCognacyMode,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    SynthPhyloModel,
    ToneDomain,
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
    recipient_tone_domain: ToneDomain | None = None,
    is_reduced_presyllable: bool = False,
    is_checked_syllable: bool = False,
    checked_tone_categories: Sequence[str] = (),
) -> ToneAuto | None:
    """Adapt or assign a tone on a borrowed vowel nucleus respecting recipient's ``ToneDomain``."""
    if not recipient_tone_realization_map or recipient_tone_domain is ToneDomain.NONE:
        return None
    if is_reduced_presyllable:
        return None
    all_cats = tuple(sorted(recipient_tone_realization_map))
    checked_set = set(checked_tone_categories) & set(all_cats)
    smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats
    checked_cats = tuple(sorted(checked_set))
    cats = checked_cats if (is_checked_syllable and checked_cats) else smooth_cats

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


def _donor_tone_peak_pitch(donor_tone: ToneAuto | None) -> float:
    if donor_tone is None:
        return -1.0
    if donor_tone.surface_chao is not None and is_chao_tone_token(donor_tone.surface_chao):
        lvls = parse_chao_tone(donor_tone.surface_chao)
        if lvls:
            return float(max(lvls))
    if "H" in donor_tone.targets:
        return 5.0
    if "M" in donor_tone.targets:
        return 3.0
    if "L" in donor_tone.targets:
        return 1.0
    return 0.0


def _nativize_stem_tones_for_recipient(
    *,
    base_stem: WordForm,
    donor_tone_by_new_slot: Mapping[str, ToneAuto | None],
    recipient_tone_realization_map: Mapping[str, str] | None,
    recipient_tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    recipient_tone_domain: ToneDomain,
    checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[ToneAuto, ...]:
    """Assign domain-aware recipient tones across a borrowed stem's vowel nuclei."""
    if not recipient_tone_realization_map or recipient_tone_domain is ToneDomain.NONE:
        return ()

    syl_base = syllabify_fn(base_stem) if syllabify_fn is not None else base_stem
    slot_by_id = {s.slot_id: s for s in base_stem.slots}
    # (nuc_slot_id, nuc_sym, is_checked, is_reduced, is_stressed)
    syl_infos: list[tuple[str, str, bool, bool, bool]] = []
    if syl_base.syllables:
        n_syls = len(syl_base.syllables)
        for s_pos, syl in enumerate(syl_base.syllables):
            nuc_id = syl.nucleus_slot_ids[0]
            nuc_sym = slot_by_id[nuc_id].symbol
            has_coda = len(syl.coda_slot_ids) > 0
            is_checked = has_coda and _is_checked_coda_symbol(
                slot_by_id[syl.coda_slot_ids[-1]].symbol
            )
            is_reduced = _is_reduced_minor_presyllable(
                syl_pos=s_pos,
                total_syls=n_syls,
                nuc_symbol=nuc_sym,
                has_coda=has_coda,
                is_stressed=syl.stressed,
                keep_reduced=keep_reduced_presyllables_toneless,
            )
            syl_infos.append((nuc_id, nuc_sym, is_checked, is_reduced, syl.stressed))
    else:
        v_indices = [
            i for i, s in enumerate(base_stem.slots) if get_feature_vector(s.symbol)["syllabic"] == "+"
        ]
        n_syls = len(v_indices)
        for s_pos, v_idx in enumerate(v_indices):
            nuc_slot = base_stem.slots[v_idx]
            next_v_idx = v_indices[s_pos + 1] if s_pos + 1 < n_syls else len(base_stem.slots)
            intervening_c = base_stem.slots[v_idx + 1 : next_v_idx]
            if s_pos == n_syls - 1:
                coda_slots = intervening_c
            elif len(intervening_c) >= 2:
                coda_slots = intervening_c[:-1]
            else:
                coda_slots = ()
            has_coda = len(coda_slots) > 0
            is_checked = has_coda and _is_checked_coda_symbol(coda_slots[-1].symbol)
            is_reduced = _is_reduced_minor_presyllable(
                syl_pos=s_pos,
                total_syls=n_syls,
                nuc_symbol=nuc_slot.symbol,
                has_coda=has_coda,
                is_stressed=False,
                keep_reduced=keep_reduced_presyllables_toneless,
            )
            syl_infos.append((nuc_slot.slot_id, nuc_slot.symbol, is_checked, is_reduced, False))

    if not syl_infos:
        return ()

    safe_fid = sanitize_id_fragment(base_stem.form_id)
    all_cats = tuple(sorted(recipient_tone_realization_map))
    checked_set = set(checked_tone_categories) & set(all_cats)
    smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats
    eligible = [i for i, info in enumerate(syl_infos) if not info[3]]

    if recipient_tone_domain is ToneDomain.WORD_CULMINATIVE:
        if not eligible:
            return ()
        h_cat = _pick_high_tone_category(smooth_cats, recipient_tone_realization_map)
        h_chao = recipient_tone_realization_map[h_cat]
        h_tgts = _resolve_targets_for_cat(
            h_cat, recipient_tone_realization_map, recipient_tone_targets_map
        )
        # Place at most one H peak on highest-pitch donor syllable, else stressed, else first eligible.
        scored = [
            (
                _donor_tone_peak_pitch(donor_tone_by_new_slot.get(syl_infos[i][0])),
                1 if syl_infos[i][4] else 0,
                -i,
                i,
            )
            for i in eligible
        ]
        chosen_i = max(scored)[3]
        return (
            ToneAuto(
                tone_id=f"T_{safe_fid}_0",
                targets=h_tgts,
                docked_nucleus_slot_id=syl_infos[chosen_i][0],
                surface_chao=h_chao,
                tone_category=h_cat,
            ),
        )

    if recipient_tone_domain is ToneDomain.WORD_MELODY:
        if not eligible:
            return ()
        first_donor = next(
            (
                donor_tone_by_new_slot.get(syl_infos[i][0])
                for i in eligible
                if donor_tone_by_new_slot.get(syl_infos[i][0]) is not None
            ),
            None,
        )
        adapted = _nativize_tone_for_recipient(
            first_donor,
            recipient_tone_realization_map,
            recipient_tone_targets_map,
            tone_id=f"T_{safe_fid}_0",
            docked_slot_id=syl_infos[eligible[0]][0],
            recipient_tone_domain=ToneDomain.WORD_MELODY,
            checked_tone_categories=checked_tone_categories,
        )
        if adapted is None:
            return ()
        if len(eligible) >= 2 and len(adapted.targets) >= 2:
            t0, c0, k0 = _resolve_single_level_tone(
                adapted.targets[0],
                smooth_cats,
                recipient_tone_realization_map,
                recipient_tone_targets_map,
            )
            t1, c1, k1 = _resolve_single_level_tone(
                adapted.targets[-1],
                smooth_cats,
                recipient_tone_realization_map,
                recipient_tone_targets_map,
            )
            return (
                ToneAuto(
                    tone_id=f"T_{safe_fid}_0",
                    targets=t0,
                    docked_nucleus_slot_id=syl_infos[eligible[0]][0],
                    surface_chao=c0,
                    tone_category=k0 or adapted.tone_category,
                ),
                ToneAuto(
                    tone_id=f"T_{safe_fid}_1",
                    targets=t1,
                    docked_nucleus_slot_id=syl_infos[eligible[1]][0],
                    surface_chao=c1,
                    tone_category=k1 or adapted.tone_category,
                ),
            )
        return (adapted,)

    if recipient_tone_domain is ToneDomain.SYLLABLE_PRIVATIVE:
        h_cat = _pick_high_tone_category(smooth_cats, recipient_tone_realization_map)
        h_chao = recipient_tone_realization_map[h_cat]
        h_tgts = _resolve_targets_for_cat(
            h_cat, recipient_tone_realization_map, recipient_tone_targets_map
        )
        donor_had_any_tone = any(
            donor_tone_by_new_slot.get(info[0]) is not None for info in syl_infos
        )
        stressed_elig = [i for i in eligible if syl_infos[i][4]]
        default_peak_idx = stressed_elig[0] if stressed_elig else (eligible[0] if eligible else -1)

        out_tones: list[ToneAuto] = []
        prev_had_h = False
        t_idx = 0
        for i, (nuc_id, _, _, is_reduced, _) in enumerate(syl_infos):
            if is_reduced:
                prev_had_h = False
                continue
            if prev_had_h:
                # Meeussen's Rule: H + H -> H + Ø
                prev_had_h = False
                continue
            d_tone = donor_tone_by_new_slot.get(nuc_id)
            assign_h = (
                _donor_tone_peak_pitch(d_tone) >= 4.0
                if donor_had_any_tone
                else (i == default_peak_idx)
            )
            if assign_h:
                out_tones.append(
                    ToneAuto(
                        tone_id=f"T_{safe_fid}_{t_idx}",
                        targets=h_tgts,
                        docked_nucleus_slot_id=nuc_id,
                        surface_chao=h_chao,
                        tone_category=h_cat,
                    )
                )
                t_idx += 1
                prev_had_h = True
            else:
                prev_had_h = False
        return tuple(out_tones)

    # ToneDomain.OMNISYLLABIC_CONTOUR
    out_tones = []
    for idx, (nuc_id, _, is_checked, is_reduced, _) in enumerate(syl_infos):
        adapted = _nativize_tone_for_recipient(
            donor_tone_by_new_slot.get(nuc_id),
            recipient_tone_realization_map,
            recipient_tone_targets_map,
            tone_id=f"T_{safe_fid}_{idx}",
            docked_slot_id=nuc_id,
            recipient_tone_domain=recipient_tone_domain,
            is_reduced_presyllable=is_reduced,
            is_checked_syllable=is_checked,
            checked_tone_categories=checked_tone_categories,
        )
        if adapted is not None:
            out_tones.append(adapted)
    return tuple(out_tones)


def compute_expected_borrowing_rates_per_ky(
    *,
    concept_ids: Sequence[str],
    concept_profiles: Mapping[str, ConceptProfile],
    geography: SimulatedGeography,
    borrowing_config: BorrowingConfig,
    branch_id: str,
    branch_baseline_b100: float,
    t_ky: float,
) -> dict[str, float]:
    """Return per-concept expected borrowing hazard (loans/ky) for shared turnover coupling."""
    ordered_cids = sorted(concept_ids)
    if not borrowing_config.enabled or not ordered_cids:
        return {cid: 0.0 for cid in ordered_cids}

    active_ids = {edge.branch_id for edge in geography.phylogeny.active_branches_at(t_ky)}
    if branch_id not in active_ids:
        return {cid: 0.0 for cid in ordered_cids}

    c_factor = geography.normalized_contact_factor(branch_id, t_ky)
    raw_donor_weights = geography.donor_contact_weights(branch_id, t_ky)
    donor_weight_sum = sum(
        float(w) for bid, w in raw_donor_weights.items() if bid != branch_id and bid in active_ids and w > 0.0
    )
    branch_geo = geography.branch(branch_id)
    ext_contact_scale = min(0.05, c_factor) if branch_geo.is_island_barrier else 1.0

    raw_b_by_cid = {
        cid: (float(prof.borrowability_b) if (prof := concept_profiles.get(cid)) is not None else 0.25)
        for cid in ordered_cids
    }
    mean_b = sum(raw_b_by_cid.values()) / float(len(raw_b_by_cid))
    b_norm_denom = max(mean_b, 1e-6)

    out: dict[str, float] = {}
    for cid in ordered_cids:
        b_concept = raw_b_by_cid[cid]
        if b_concept <= 0.0:
            out[cid] = 0.0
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
        out[cid] = max(0.0, rate_internal + rate_external)
    return out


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
    recipient_tone_domain: ToneDomain | None = None,
    recipient_affix_tone_policy: AffixTonePolicy | None = None,
    recipient_checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    recipient_inventory: Any | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[LexemeEntry, LoanCognacyMetadata, DerivationEdge, SimulationEventTruth]:
    """Copy a donor citation stem, nativize out-of-inventory segments, and re-inflect in recipient."""
    safe_branch = sanitize_id_fragment(recipient_branch_id)
    safe_cid = sanitize_id_fragment(concept_id)
    loan_event_id = f"EVT_LOAN_{safe_branch}_{step_order}_{safe_cid}"

    eff_tone_map = recipient_tone_realization_map
    if (
        eff_tone_map is None
        and recipient_inventory is not None
        and getattr(recipient_inventory, "is_tonal", False)
    ):
        eff_tone_map = getattr(recipient_inventory, "tone_realization_map", None) or None

    if not eff_tone_map:
        eff_domain = ToneDomain.NONE
    elif recipient_tone_domain is not None:
        eff_domain = recipient_tone_domain
    elif recipient_inventory is not None:
        inv_dom = getattr(recipient_inventory, "tone_domain", ToneDomain.NONE)
        eff_domain = inv_dom if inv_dom is not ToneDomain.NONE else ToneDomain.OMNISYLLABIC_CONTOUR
    else:
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR

    eff_affix_policy = recipient_affix_tone_policy
    if eff_affix_policy is None and recipient_inventory is not None:
        eff_affix_policy = getattr(
            recipient_inventory, "affix_tone_policy", AffixTonePolicy.TONELESS
        )
    elif eff_affix_policy is None and recipient_paradigm_templates is not None:
        eff_affix_policy = getattr(
            recipient_paradigm_templates, "affix_tone_policy", AffixTonePolicy.TONELESS
        )

    eff_checked = tuple(recipient_checked_tone_categories)
    if not eff_checked and recipient_inventory is not None:
        eff_checked = tuple(getattr(recipient_inventory, "checked_tone_categories", ()) or ())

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
    donor_tone_by_new_slot: dict[str, ToneAuto | None] = {}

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
                donor_tone_by_new_slot[sid] = donor_tone_by_slot.get(src_slot.slot_id)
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
                donor_tone_by_new_slot[sid] = donor_tone_by_slot.get(src_slot.slot_id)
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

    base_borrowed_stem = WordForm(
        form_id=stem_fid,
        variety_id=validate_safe_identifier(recipient_variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=tuple(new_slots),
        boundaries=tuple(new_boundaries),
        morphs=tuple(new_morphs),
        tones=(),
        syllables=(),
        etymon_id=metadata.exported_cognateset_id,
        is_loan=True,
        loan_event_id=loan_event_id,
        has_noise=False,
    )
    adapted_tones = _nativize_stem_tones_for_recipient(
        base_stem=base_borrowed_stem,
        donor_tone_by_new_slot=donor_tone_by_new_slot,
        recipient_tone_realization_map=eff_tone_map,
        recipient_tone_targets_map=recipient_tone_targets_map,
        recipient_tone_domain=eff_domain,
        checked_tone_categories=eff_checked,
        keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
        syllabify_fn=syllabify_fn,
    )
    borrowed_stem = base_borrowed_stem.model_copy(update={"tones": adapted_tones})

    new_paradigm: InflectionalParadigm | None = None
    if recipient_paradigm_templates is not None:
        new_paradigm = inflect_stem(
            borrowed_stem,
            recipient_paradigm_templates.for_pos(recipient_entry.pos),
            variety_id=recipient_variety_id,
            concept_id=concept_id,
            form_id_prefix=stem_fid,
            available_vowels=recipient_vowels,
            affix_tone_policy=eff_affix_policy,
            tone_realization_map=eff_tone_map,
            tone_targets_map=recipient_tone_targets_map,
            checked_tone_categories=eff_checked,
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
    recipient_tone_domain: ToneDomain | None = None,
    recipient_affix_tone_policy: AffixTonePolicy | None = None,
    recipient_checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    recipient_inventory: Any | None = None,
    collapse_donor_morphs: bool = True,
    min_t_by_branch: Mapping[str, float] | None = None,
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
            base_lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky), float(donor_geo.t_start_ky))
            rec_floor = (
                float(min_t_by_branch[recipient_branch_id]) + 1e-6
                if (min_t_by_branch is not None and recipient_branch_id in min_t_by_branch)
                else 0.0
            )
            donor_floor = (
                float(min_t_by_branch[donor_bid]) + 1e-6
                if (min_t_by_branch is not None and donor_bid in min_t_by_branch)
                else 0.0
            )
            lo_t = max(base_lo_t, rec_floor, donor_floor)
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky), float(donor_geo.t_end_ky))
            if hi_t >= lo_t:
                t_loan = lo_t + u_time * max(0.0, hi_t - lo_t)
            elif hi_t >= base_lo_t:
                t_loan = hi_t
            else:
                t_loan = t_mid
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
            base_lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky))
            rec_floor = (
                float(min_t_by_branch[recipient_branch_id]) + 1e-6
                if (min_t_by_branch is not None and recipient_branch_id in min_t_by_branch)
                else 0.0
            )
            lo_t = max(base_lo_t, rec_floor)
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky))
            if hi_t >= lo_t:
                t_loan = lo_t + u_time * max(0.0, hi_t - lo_t)
            elif hi_t >= base_lo_t:
                t_loan = hi_t
            else:
                t_loan = t_mid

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
            recipient_tone_domain=recipient_tone_domain,
            recipient_affix_tone_policy=recipient_affix_tone_policy,
            recipient_checked_tone_categories=recipient_checked_tone_categories,
            keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
            recipient_inventory=recipient_inventory,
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
    "compute_expected_borrowing_rates_per_ky",
    "execute_borrowing_event",
    "nativize_segment",
    "sample_branch_borrowing_baseline",
    "simulate_time_slice_borrowing",
]
