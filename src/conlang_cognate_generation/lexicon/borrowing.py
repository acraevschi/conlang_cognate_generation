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

from collections.abc import Collection, Mapping, Sequence
import hashlib
import math
from typing import Any, Final, Literal
import zlib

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
    resolve_seam_hiatus,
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
from conlang_cognate_generation.phonology import prosody as _prosody_mod
from conlang_cognate_generation.phonology.phonotactics import SINOSPHERE_ALLOWED_CODAS
from conlang_cognate_generation.phonology.prosody import (
    chao_to_targets,
    is_equipollent_syllable_tone_system,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    LoanCognacyMode,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    PresetName,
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
_EPENTHETIC_VOWEL_PREFERENCE: Final[tuple[str, ...]] = ("ə", "i", "u", "e", "a")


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
    phonotactic_repairs: int = Field(default=0, ge=0)
    repair_strategy: str = "none"
    imported_marginal_segments: tuple[NonEmptyStr, ...] = ()
    wanderwort_chain_id: NonEmptyStr | None = None
    wanderwort_hop: int = Field(default=0, ge=0)


class BorrowingResult(SynthPhyloModel):
    """Result bundle returned by borrowing execution over one event or time slice."""

    recipient_lexicon: dict[NonEmptyStr, LexemeEntry]
    loan_records: tuple[LoanCognacyMetadata, ...] = ()
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    relayed_lexicon_updates: dict[NonEmptyStr, dict[NonEmptyStr, LexemeEntry]] = Field(
        default_factory=dict
    )
    relayed_loan_records: tuple[LoanCognacyMetadata, ...] = ()
    relayed_edges: tuple[DerivationEdge, ...] = ()
    relayed_events: tuple[SimulationEventTruth, ...] = ()

    @property
    def all_loan_records(self) -> tuple[LoanCognacyMetadata, ...]:
        """Return primary recipient loans plus any multi-hop Wanderwort relay loans."""
        return self.loan_records + self.relayed_loan_records

    @property
    def all_edges(self) -> tuple[DerivationEdge, ...]:
        """Return primary recipient loan edges plus any multi-hop Wanderwort relay edges."""
        return self.edges + self.relayed_edges

    @property
    def all_events(self) -> tuple[SimulationEventTruth, ...]:
        """Return primary recipient loan events plus any multi-hop Wanderwort relay events."""
        return self.events + self.relayed_events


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
    phonotactic_repairs: int = 0,
    repair_strategy: str = "none",
    imported_marginal_segments: Sequence[str] = (),
    wanderwort_chain_id: str | None = None,
    wanderwort_hop: int = 0,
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
        phonotactic_repairs=int(phonotactic_repairs),
        repair_strategy=str(repair_strategy),
        imported_marginal_segments=tuple(imported_marginal_segments),
        wanderwort_chain_id=wanderwort_chain_id,
        wanderwort_hop=int(wanderwort_hop),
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


def _default_branch_repair_preference(branch_id: str) -> Literal["epenthesis", "deletion"]:
    """Deterministic per-branch repair preference: 75% epenthesis, 25% deletion."""
    bucket = zlib.crc32(branch_id.encode("utf-8")) % 100
    return "epenthesis" if bucket < 75 else "deletion"


def _safe_prestige_at(geography: SimulatedGeography, branch_id: str, t_ky: float) -> float:
    """Safely query ``geography.prestige_at(branch_id, t_ky)``, defaulting to ``0.0``."""
    prestige_fn = getattr(geography, "prestige_at", None)
    if prestige_fn is None:
        return 0.0
    try:
        return float(prestige_fn(branch_id, t_ky))
    except (KeyError, ValueError):
        return 0.0


def _segmental_ned(seq_a: Sequence[str], seq_b: Sequence[str]) -> float:
    """Return normalized Levenshtein edit distance in ``[0, 1]`` between two segment sequences."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 and m == 0:
        return 0.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m] / float(max(n, m, 1))


def _loan_jitter_uniform(jitter_seed: int, branch_id: str, event_key: str) -> float:
    """Stateless SHA-256 uniform in ``[0, 1)`` for continuous borrowing timestamp jitter."""
    digest = hashlib.sha256(
        f"{int(jitter_seed)}|loan_time|{branch_id}|{event_key}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _effective_recipient_contact_factor(
    geography: SimulatedGeography,
    recipient_branch_id: str,
    active_ids: Collection[str],
    t_ky: float,
) -> float:
    """Contact factor preserving normal intra-archipelago contact for sisters in one island_group."""
    c_factor = geography.normalized_contact_factor(recipient_branch_id, t_ky)
    branch_geo = geography.branch(recipient_branch_id)
    if not branch_geo.is_island_barrier or branch_geo.island_group_id is None:
        return c_factor
    same_island_peers = [
        bid
        for bid in active_ids
        if bid != recipient_branch_id
        and geography.branch(bid).island_group_id == branch_geo.island_group_id
    ]
    if not same_island_peers:
        return c_factor
    intra_w = sum(
        geography.contact_weight(peer_bid, recipient_branch_id, t_ky)
        for peer_bid in same_island_peers
    )
    intra_factor = min(1.0, intra_w / max(1.0, 0.5 * float(len(same_island_peers))))
    return max(c_factor, intra_factor)


_MIN_CONTACT_WEIGHT_FOR_CONTACT: Final[float] = 0.18
_SAME_ETYMON_MIN_NED: Final[float] = 0.45


def _pairwise_prestige_factor(
    donor_prestige: float,
    recipient_prestige: float,
    alpha_prestige: float,
) -> float:
    """Steep prestige directionality factor: ``exp(2.2 * (P_D - P_R))`` with ``0.15x`` upward damper."""
    if alpha_prestige <= 0.0:
        return 1.0
    diff = min(2.5, max(-2.5, float(donor_prestige) - float(recipient_prestige)))
    factor = math.exp(2.2 * diff)
    if donor_prestige < recipient_prestige:
        factor *= 0.15
    return factor


def _is_geographically_reachable_pair(
    geography: SimulatedGeography,
    donor_branch_id: str,
    recipient_branch_id: str,
    t_ky: float,
    *,
    min_contact_weight: float = _MIN_CONTACT_WEIGHT_FOR_CONTACT,
) -> tuple[bool, float]:
    """Require pairwise spatial contact weight >= 0.18 (blocks distant map-antipode contact)."""
    w_spatial = float(geography.contact_weight(donor_branch_id, recipient_branch_id, t_ky))
    if w_spatial < min_contact_weight:
        return False, w_spatial
    return True, w_spatial


def _prestige_recipient_hazard_multiplier(
    geography: SimulatedGeography,
    borrowing_config: BorrowingConfig,
    recipient_branch_id: str,
    donor_branch_ids: Sequence[str],
    t_ky: float,
) -> float:
    """Modulate recipient borrowing hazard by spatially-weighted steep prestige flow.

    Uses the exact same ``exp(2.2 * (P_D - P_R))`` + ``0.15x`` uphill damper as
    ``_pairwise_prestige_factor`` so high-prestige lineages with only lower-prestige neighbors
    are strongly damped rather than normalized away by ``donor_probs``.
    """
    alpha_p = float(borrowing_config.prestige_asymmetry_strength)
    if alpha_p <= 0.0 or not donor_branch_ids:
        return 1.0
    p_recip = _safe_prestige_at(geography, recipient_branch_id, t_ky)
    w_sum = 0.0
    weighted_pf = 0.0
    for dbid in donor_branch_ids:
        w_s = float(geography.contact_weight(dbid, recipient_branch_id, t_ky))
        if w_s <= 0.0:
            continue
        p_donor = _safe_prestige_at(geography, dbid, t_ky)
        w_sum += w_s
        weighted_pf += w_s * _pairwise_prestige_factor(p_donor, p_recip, alpha_p)
    if w_sum <= 1e-12:
        return 1.0
    mean_pf = weighted_pf / w_sum
    # Blend smoothly with alpha_p so small alpha_p stays gentle while standard alpha_p >= 0.5
    # drives steep high -> low prestige borrowing across all presets.
    eff_mult = mean_pf ** min(1.0, max(0.35, alpha_p))
    return min(3.2, max(0.08, eff_mult))


def _pick_epenthetic_vowel(recipient_vowels: Sequence[str]) -> str:
    """Pick default epenthetic vowel preferring ``(ə, i, u, e, a)`` from ``recipient_vowels``."""
    clean_v = tuple(
        dict.fromkeys(validate_bipa_token(v, allow_chao_tone=False) for v in recipient_vowels)
    )
    v_set = set(clean_v)
    for pref in _EPENTHETIC_VOWEL_PREFERENCE:
        if pref in v_set:
            return pref
    return clean_v[0] if clean_v else "a"


def _repair_collapsed_loan_seam_hiatus(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    collapsed_seam_indices: Collection[int],
    *,
    recipient_vowels: Sequence[str],
    recipient_consonants: Sequence[str] | None = None,
    donor_tone_by_slot: Mapping[str, ToneAuto | None] | None = None,
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...], dict[str, ToneAuto | None], tuple[str, ...]]:
    """Repair ``V_i + V_i`` and ``VVV+`` hiatus exposed by collapsing multi-morph donor stems."""
    valid_seams = sorted(
        {int(i) for i in collapsed_seam_indices if 0 <= int(i) < len(slots) - 1}
    )
    tone_map_out: dict[str, ToneAuto | None] = (
        dict(donor_tone_by_slot) if donor_tone_by_slot is not None else {}
    )
    if not valid_seams or len(slots) < 2:
        return tuple(slots), tuple(boundaries), tone_map_out, ()

    orig_morph_id = slots[0].morph_id
    orig_etymon = slots[0].origin_etymon_id or "ETY_LOAN"
    # Partition slots at collapsed seams into temporary distinct morph_ids so resolve_seam_hiatus
    # handles identical V_i+V_i contraction, VVV+ reduction, and double-laryngeal repair identically
    # to native compound fusion.
    seam_set = set(valid_seams)
    tmp_slots: list[SegSlot] = []
    tmp_morphs: list[Morph] = []
    part_idx = 0
    cur_mid = f"_CLM_{part_idx}"
    tmp_morphs.append(Morph(morph_id=cur_mid, etymon_id=orig_etymon, role=MorphRole.ROOT, is_borrowed=True))
    for idx, sl in enumerate(slots):
        tmp_slots.append(sl.model_copy(update={"morph_id": cur_mid}))
        if idx in seam_set and idx + 1 < len(slots):
            part_idx += 1
            cur_mid = f"_CLM_{part_idx}"
            tmp_morphs.append(
                Morph(morph_id=cur_mid, etymon_id=orig_etymon, role=MorphRole.ROOT, is_borrowed=True)
            )

    tmp_tones: list[ToneAuto] = []
    for t_i, sl in enumerate(tmp_slots):
        dt = tone_map_out.get(sl.slot_id)
        if dt is not None:
            tmp_tones.append(
                dt.model_copy(
                    update={
                        "tone_id": f"T_CL_{t_i}",
                        "docked_nucleus_slot_id": sl.slot_id,
                    }
                )
            )

    res_slots, res_bounds, _, res_tones, _, notes = resolve_seam_hiatus(
        tmp_slots,
        boundaries,
        tmp_morphs,
        tmp_tones,
        None,
        available_vowels=recipient_vowels,
        available_consonants=recipient_consonants,
        seam_indices=seam_set,
    )

    # Monomorphemic fallback for collapsed loans: if any VVV+ or identical V_i V_i run
    # still survives after resolve_seam_hiatus (e.g. two 1-vowel donor morphs with no glide/glottal
    # buffer in recipient_consonants), contract or elide cleanly since the collapsed stem is
    # a single monomorphemic root (always keeping >= 1 vowel).
    cur_s = list(res_slots)
    cur_b = list(res_bounds)
    cur_t = list(res_tones)
    all_notes = list(notes)
    avail_v_set = {
        canonicalize_bipa_token(v)
        for v in recipient_vowels
        if get_feature_vector(canonicalize_bipa_token(v))["syllabic"] == "+"
    }

    def _drop_vowel_mono(drop_i: int, keep_i: int) -> None:
        nonlocal cur_s, cur_b, cur_t
        dropped_sid = cur_s[drop_i].slot_id
        kept_sid = cur_s[keep_i].slot_id
        cur_s.pop(drop_i)
        docked = {
            t.docked_nucleus_slot_id
            for t in cur_t
            if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id != dropped_sid
        }
        nxt_t: list[ToneAuto] = []
        for t in cur_t:
            if t.docked_nucleus_slot_id == dropped_sid:
                if kept_sid not in docked:
                    nxt_t.append(t.model_copy(update={"docked_nucleus_slot_id": kept_sid}))
                    docked.add(kept_sid)
            else:
                nxt_t.append(t)
        cur_t = nxt_t
        rebuilt_b: list[BoundarySlot] = []
        for b in cur_b:
            na = b.after_slot_index if b.after_slot_index < drop_i - 1 else (
                drop_i - 1 if b.after_slot_index in (drop_i - 1, drop_i) else b.after_slot_index - 1
            )
            if 0 <= na < len(cur_s) - 1:
                rebuilt_b.append(b.model_copy(update={"after_slot_index": na}))
        cur_b = rebuilt_b

    for _ in range(4):
        is_v = [get_feature_vector(s.symbol)["syllabic"] == "+" for s in cur_s]
        if sum(is_v) < 2:
            break
        # Check same-base-quality adjacent vowels across surviving collapsed seam boundaries,
        # contracting even when one or both vowels are +long (Iter-7 SP3: iː+i -> iː, i+iː -> iː, iː+iː -> iː).
        did_step = False
        for i in range(len(cur_s) - 1):
            if (
                is_v[i]
                and is_v[i + 1]
                and cur_s[i].morph_id != cur_s[i + 1].morph_id
            ):
                v_left = canonicalize_bipa_token(cur_s[i].symbol)
                v_right = canonicalize_bipa_token(cur_s[i + 1].symbol)
                base_left = v_left.replace("ː", "")
                base_right = v_right.replace("ː", "")
                if base_left != base_right:
                    continue
                left_long = get_feature_vector(v_left)["long"] == "+"
                right_long = get_feature_vector(v_right)["long"] == "+"
                long_c = canonicalize_bipa_token(f"{base_left}ː")
                if left_long or right_long:
                    out_v = v_left if left_long else v_right
                    cur_s[i] = cur_s[i].model_copy(update={"symbol": out_v})
                    _drop_vowel_mono(i + 1, i)
                    all_notes.append(f"loan_hiatus_contract:{v_left}+{v_right}->{out_v}")
                elif long_c != v_left and long_c in avail_v_set:
                    cur_s[i] = cur_s[i].model_copy(update={"symbol": long_c})
                    _drop_vowel_mono(i + 1, i)
                    all_notes.append(f"loan_hiatus_contract:{v_left}+{v_right}->{long_c}")
                else:
                    _drop_vowel_mono(i + 1, i)
                    all_notes.append(f"loan_hiatus_elide_identical:{v_left}")
                did_step = True
                break
        if did_step:
            continue
        # Check any VVV+ run crossing a collapsed seam.
        idx = 0
        while idx < len(cur_s):
            if not is_v[idx]:
                idx += 1
                continue
            end = idx + 1
            while end < len(cur_s) and is_v[end]:
                end += 1
            if end - idx >= 3 and any(
                cur_s[k].morph_id != cur_s[k + 1].morph_id for k in range(idx, end - 1)
            ):
                seam_k = next(
                    k for k in range(idx, end - 1) if cur_s[k].morph_id != cur_s[k + 1].morph_id
                )
                drop_k = seam_k + 1
                dropped_sym = cur_s[drop_k].symbol
                _drop_vowel_mono(drop_k, seam_k)
                all_notes.append(f"loan_hiatus_elide_vvv:{dropped_sym}")
                did_step = True
                break
            idx = end
        if not did_step:
            break

    final_slots = tuple(s.model_copy(update={"morph_id": orig_morph_id}) for s in cur_s)
    final_bounds = tuple(
        b.model_copy(
            update={
                "left_morph_id": final_slots[b.after_slot_index].morph_id,
                "right_morph_id": final_slots[b.after_slot_index + 1].morph_id,
            }
        )
        for b in cur_b
        if 0 <= b.after_slot_index < len(final_slots) - 1
    )
    remapped_tones: dict[str, ToneAuto | None] = {}
    t_by_sid = {t.docked_nucleus_slot_id: t for t in cur_t if t.docked_nucleus_slot_id is not None}
    for sl in final_slots:
        if get_feature_vector(sl.symbol)["syllabic"] == "+":
            remapped_tones[sl.slot_id] = t_by_sid.get(sl.slot_id)
    return final_slots, final_bounds, remapped_tones, tuple(all_notes)


def repair_borrowed_stem_phonotactics(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    recipient_grammar: SyllabificationGrammar | None,
    recipient_vowels: Sequence[str],
    *,
    form_id_fragment: str,
    repair_mode: Literal["auto", "epenthesis", "deletion", "off"] = "auto",
    repair_preference: Literal["epenthesis", "deletion"] = "epenthesis",
    max_passes: int = 3,
    collapsed_seam_indices: Collection[int] | None = None,
    recipient_consonants: Sequence[str] | None = None,
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...], int, str]:
    """Repair illicit borrowed consonant clusters/codas and collapsed-seam hiatus against ``recipient_grammar``.

    Loops up to ``max_passes`` (default ``3``) using ``find_phonotactic_violations``:
    - Under ``"epenthesis"``, inserts a minimal recipient vowel (``ə > i > u > e > a``)
      inheriting the adjacent borrowed slot's ``morph_id`` and ``origin_etymon_id`` so
      ``compute_morpheme_slices()`` stays contiguous, shifting ``BoundarySlot`` indices cleanly.
    - Under ``"deletion"``, deletes an offending peripheral consonant slot while keeping
      ``>= 1`` slot in its owning ``morph_id`` and ``>= 1`` vowel in the stem (falling back
      to 1 epenthetic vowel if deletion would empty a morph).
    - When ``collapsed_seam_indices`` is provided, resolves identical ``V_i + V_i`` and
      ``VVV+`` hiatus exposed by collapsing multi-morph donor stems.
    """
    if repair_mode == "off" or not slots:
        return tuple(slots), tuple(boundaries), 0, "none"

    cur_slots = list(slots)
    cur_bounds = list(sorted(boundaries, key=lambda b: b.after_slot_index))
    hiatus_count = 0
    if collapsed_seam_indices:
        h_slots, h_bounds, _, h_notes = _repair_collapsed_loan_seam_hiatus(
            cur_slots,
            cur_bounds,
            collapsed_seam_indices,
            recipient_vowels=recipient_vowels,
            recipient_consonants=recipient_consonants,
        )
        cur_slots = list(h_slots)
        cur_bounds = list(h_bounds)
        hiatus_count = len(h_notes)

    if recipient_grammar is None:
        return (
            tuple(cur_slots),
            tuple(cur_bounds),
            hiatus_count,
            "seam_hiatus" if hiatus_count > 0 else "none",
        )

    eff_mode: Literal["epenthesis", "deletion"] = (
        repair_preference if repair_mode == "auto" else repair_mode
    )
    ep_vowel = _pick_epenthetic_vowel(recipient_vowels)
    recip_c_set = (
        {canonicalize_bipa_token(c) for c in recipient_consonants}
        if recipient_consonants
        else set()
    )
    ep_count = 0
    ep_id_seq = 0
    del_count = 0
    degem_count = 0
    existing_slot_ids = {s.slot_id for s in cur_slots}

    def _insert_epenthetic(insert_idx: int) -> None:
        nonlocal cur_bounds, ep_count, ep_id_seq
        clamped_idx = max(0, min(len(cur_slots), insert_idx))
        anchor = cur_slots[clamped_idx - 1] if clamped_idx > 0 else cur_slots[0]
        while f"S_{form_id_fragment}_ep{ep_id_seq}" in existing_slot_ids:
            ep_id_seq += 1
        ep_slot_id = f"S_{form_id_fragment}_ep{ep_id_seq}"
        existing_slot_ids.add(ep_slot_id)
        ep_id_seq += 1
        ep_slot = SegSlot(
            slot_id=ep_slot_id,
            symbol=ep_vowel,
            morph_id=anchor.morph_id,
            origin_etymon_id=anchor.origin_etymon_id,
            is_borrowed=True,
        )
        cur_slots.insert(clamped_idx, ep_slot)
        shifted: list[BoundarySlot] = []
        for b in cur_bounds:
            new_after = b.after_slot_index + 1 if b.after_slot_index >= clamped_idx - 1 else b.after_slot_index
            if 0 <= new_after < len(cur_slots) - 1:
                shifted.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": cur_slots[new_after].morph_id,
                            "right_morph_id": cur_slots[new_after + 1].morph_id,
                        }
                    )
                )
        cur_bounds = shifted
        ep_count += 1

    def _try_delete_slot(drop_idx: int) -> bool:
        nonlocal cur_bounds, del_count
        if len(cur_slots) < 2 or not (0 <= drop_idx < len(cur_slots)):
            return False
        target = cur_slots[drop_idx]
        if get_feature_vector(target.symbol)["syllabic"] == "+":
            return False
        morph_slot_count = sum(1 for s in cur_slots if s.morph_id == target.morph_id)
        if morph_slot_count < 2:
            return False
        remaining_vowels = sum(
            1
            for i, s in enumerate(cur_slots)
            if i != drop_idx and get_feature_vector(s.symbol)["syllabic"] == "+"
        )
        if remaining_vowels < 1:
            return False
        # Do not delete a consonant if doing so creates a VVV+ hiatus run.
        trial_v_run = 0
        for i_chk, s_chk in enumerate(cur_slots):
            if i_chk == drop_idx:
                continue
            if get_feature_vector(s_chk.symbol)["syllabic"] == "+":
                trial_v_run += 1
                if trial_v_run >= 3:
                    return False
            else:
                trial_v_run = 0

        cur_slots.pop(drop_idx)
        rebuilt: list[BoundarySlot] = []
        seen_pos: set[int] = set()
        for b in cur_bounds:
            if b.after_slot_index < drop_idx - 1:
                new_after = b.after_slot_index
            elif b.after_slot_index == drop_idx - 1:
                new_after = drop_idx - 1
            elif b.after_slot_index == drop_idx:
                new_after = drop_idx - 1
            else:
                new_after = b.after_slot_index - 1

            if 0 <= new_after < len(cur_slots) - 1 and new_after not in seen_pos:
                left_mid = cur_slots[new_after].morph_id
                right_mid = cur_slots[new_after + 1].morph_id
                if left_mid != right_mid:
                    seen_pos.add(new_after)
                    rebuilt.append(
                        b.model_copy(
                            update={
                                "after_slot_index": new_after,
                                "left_morph_id": left_mid,
                                "right_morph_id": right_mid,
                            }
                        )
                    )
        cur_bounds = rebuilt
        del_count += 1
        return True

    def _epenthesis_index(kind: str, v_indices: tuple[int, ...]) -> int:
        if kind == "initial_geminate":
            return v_indices[0]
        if kind == "onset_cluster":
            return (v_indices[0] + 1) if len(v_indices) >= 2 else v_indices[0]
        if kind == "medial_cluster":
            if len(v_indices) >= 2:
                split_off = max(
                    1,
                    min(
                        len(v_indices) - 1,
                        recipient_grammar.max_coda if recipient_grammar.max_coda > 0 else 1,
                    ),
                )
                return v_indices[split_off]
            return v_indices[0] + 1
        # coda_cluster
        if recipient_grammar.max_coda == 0:
            return v_indices[-1] + 1
        return v_indices[-1] if len(v_indices) >= 2 else (v_indices[-1] + 1)

    for _ in range(max(0, int(max_passes))):
        violations = find_phonotactic_violations(cur_slots, cur_bounds, recipient_grammar)
        if not violations:
            break
        viol = violations[0]
        kind = str(viol["kind"])
        v_indices = tuple(int(i) for i in viol["slot_indices"])
        if not v_indices:
            break

        if kind == "initial_geminate":
            g_idx = v_indices[0]
            degem = canonicalize_bipa_token(cur_slots[g_idx].symbol.replace("ː", ""))
            if (
                degem != cur_slots[g_idx].symbol
                and (not recip_c_set or degem in recip_c_set)
                and get_feature_vector(degem)["syllabic"] == "-"
                and get_feature_vector(degem)["long"] != "+"
            ):
                cur_slots[g_idx] = cur_slots[g_idx].model_copy(update={"symbol": degem})
                degem_count += 1
            else:
                _insert_epenthetic(g_idx)
            continue

        if eff_mode == "deletion":
            if kind == "onset_cluster":
                cand_order = [v_indices[0]] + [i for i in reversed(v_indices[1:])]
            elif kind == "coda_cluster":
                cand_order = [v_indices[-1]] + list(v_indices[:-1])
            else:
                cand_order = list(v_indices)
            deleted = False
            for c_idx in cand_order:
                if _try_delete_slot(c_idx):
                    deleted = True
                    break
            if not deleted:
                _insert_epenthetic(_epenthesis_index(kind, v_indices))
        else:
            _insert_epenthetic(_epenthesis_index(kind, v_indices))

    total_repairs = ep_count + del_count + degem_count + hiatus_count
    if total_repairs == 0:
        strategy = "none"
    else:
        parts: list[str] = []
        if ep_count > 0 and del_count == 0:
            parts.append("epenthesis")
        elif del_count > 0 and ep_count == 0:
            parts.append("deletion")
        elif ep_count > 0 and del_count > 0:
            parts.append("mixed")
        if degem_count > 0:
            parts.append("degemination")
        if hiatus_count > 0:
            parts.append("seam_hiatus")
        strategy = "+".join(parts) if parts else "none"
    return tuple(cur_slots), tuple(cur_bounds), total_repairs, strategy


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
    rng: np.random.Generator | None = None,
) -> ToneAuto | None:
    """Adapt or assign a valid declared tone on a borrowed nucleus respecting ``ToneDomain``.

    Always resolves to a declared category in ``recipient_tone_realization_map`` (respecting
    checked ``D*`` vs smooth non-``D*`` via ``prosody.snap_tone_to_active_inventory`` when
    available). In ``OMNISYLLABIC_CONTOUR``, never skips reduced/epenthetic syllables.
    """
    if not recipient_tone_realization_map or recipient_tone_domain is ToneDomain.NONE:
        return None
    if is_reduced_presyllable and not is_equipollent_syllable_tone_system(
        recipient_tone_domain, recipient_tone_realization_map
    ):
        return None

    valid_map = {
        cat: chao
        for cat, chao in recipient_tone_realization_map.items()
        if is_chao_tone_token(chao)
    }
    if not valid_map:
        return None

    all_cats = tuple(sorted(valid_map))
    checked_set = (set(checked_tone_categories) & set(all_cats)) | {
        c for c in all_cats if c.upper().startswith("D")
    }
    smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats
    checked_cats = tuple(sorted(checked_set))
    cats = checked_cats if (is_checked_syllable and checked_cats) else smooth_cats

    best_cat: str | None = None
    best_chao: str | None = None
    snap_fn = getattr(_prosody_mod, "snap_tone_to_active_inventory", None)

    if donor_tone is not None and (
        donor_tone.surface_chao is not None or donor_tone.tone_category is not None
    ):
        if snap_fn is not None:
            snapped = snap_fn(
                donor_tone.surface_chao or donor_tone.tone_category,
                is_checked_syllable=is_checked_syllable,
                tone_realization_map=valid_map,
                tone_domain=recipient_tone_domain,
                checked_tone_categories=tuple(checked_cats),
                preferred_category=donor_tone.tone_category,
            )
            if snapped is not None:
                best_cat, best_chao = snapped
        if best_cat is None:
            if donor_tone.surface_chao is not None and is_chao_tone_token(donor_tone.surface_chao):
                best_cat = min(
                    cats,
                    key=lambda cat: (
                        chao_tone_distance(donor_tone.surface_chao or "³³", valid_map[cat]),
                        cat,
                    ),
                )
            elif donor_tone.tone_category in cats:
                best_cat = donor_tone.tone_category
            else:
                best_cat = min(
                    cats,
                    key=lambda cat: (chao_tone_distance("³³", valid_map[cat]), cat),
                )
            best_chao = valid_map[best_cat]
    else:
        # Atonal / substrate donor or epenthetic vowel: assign a valid declared recipient tone.
        if rng is not None and len(cats) > 1:
            best_cat = cats[int(rng.integers(0, len(cats)))]
        else:
            best_cat = min(
                cats,
                key=lambda cat: (chao_tone_distance("³³", valid_map[cat]), cat),
            )
        best_chao = valid_map[best_cat]

    assert best_cat is not None and best_chao is not None
    targets: tuple[ToneLevelVal, ...] = (
        recipient_tone_targets_map[best_cat]
        if recipient_tone_targets_map is not None and best_cat in recipient_tone_targets_map
        else (chao_to_targets(best_chao) if is_chao_tone_token(best_chao) else ("M",))
    )
    return ToneAuto(
        tone_id=tone_id,
        targets=targets,
        docked_nucleus_slot_id=docked_slot_id,
        surface_chao=best_chao,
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


def _donor_tone_mean_pitch(donor_tone: ToneAuto | None) -> float:
    if donor_tone is None:
        return -1.0
    if donor_tone.surface_chao is not None and is_chao_tone_token(donor_tone.surface_chao):
        lvls = parse_chao_tone(donor_tone.surface_chao)
        if lvls:
            return sum(lvls) / float(len(lvls))
    if donor_tone.targets:
        vals = [5.0 if t == "H" else (3.0 if t == "M" else 1.0) for t in donor_tone.targets]
        return sum(vals) / float(len(vals))
    return 0.0


def _strip_redundant_borrowed_citation_suffix(
    borrowed_stem: WordForm,
    donor_stem: WordForm,
    recipient_template: Any,
) -> WordForm:
    """Strip a fused donor suffix identical to the recipient's productive citation suffix (B5.2).

    Prevents reduplicative inflectional doubling (e.g. fused donor ``laduk`` borrowed into a
    recipient whose productive ``nom_sg`` suffix is ``-uk`` -> reanalyzed as ``lad-uk`` instead
    of ``laduk-uk``) while preserving ``>= 2`` segments and ``>= 1`` vowel in the stem.
    """
    cit_spec = next(
        (c for c in recipient_template.cells if c.cell_id == recipient_template.citation_cell_id),
        None,
    )
    if cit_spec is None or cit_spec.role is not MorphRole.SUFFIX:
        return borrowed_stem
    has_fused_suffix = any(
        m.lexicalized and m.role is MorphRole.SUFFIX for m in donor_stem.morphs
    )
    stem_syms = tuple(canonicalize_bipa_token(s.symbol) for s in borrowed_stem.slots)
    strip_len = 0

    base_suf = (
        tuple(canonicalize_bipa_token(s) for s in cit_spec.segments)
        if cit_spec.segments
        else ()
    )
    pv_suf = (
        tuple(canonicalize_bipa_token(s) for s in cit_spec.post_vowel_segments)
        if cit_spec.post_vowel_segments
        else ()
    )

    if base_suf and (has_fused_suffix or len(base_suf) >= 2):
        k = len(base_suf)
        if len(stem_syms) > k and stem_syms[-k:] == base_suf:
            rem_slots = borrowed_stem.slots[:-k]
            if (
                len(rem_slots) >= 2
                and any(get_feature_vector(s.symbol)["syllabic"] == "+" for s in rem_slots)
                and (
                    not pv_suf
                    or pv_suf == base_suf
                    or get_feature_vector(rem_slots[-1].symbol)["syllabic"] == "-"
                )
            ):
                strip_len = k

    if strip_len == 0 and pv_suf and (has_fused_suffix or len(pv_suf) >= 2):
        k = len(pv_suf)
        if len(stem_syms) > k and stem_syms[-k:] == pv_suf:
            rem_slots = borrowed_stem.slots[:-k]
            if (
                len(rem_slots) >= 2
                and any(get_feature_vector(s.symbol)["syllabic"] == "+" for s in rem_slots)
                and get_feature_vector(rem_slots[-1].symbol)["syllabic"] == "+"
            ):
                strip_len = k

    if strip_len <= 0:
        return borrowed_stem

    kept_slots = borrowed_stem.slots[:-strip_len]
    kept_sids = {s.slot_id for s in kept_slots}
    kept_mids = {s.morph_id for s in kept_slots}
    kept_morphs = tuple(m for m in borrowed_stem.morphs if m.morph_id in kept_mids)
    kept_bounds = tuple(
        b.model_copy(
            update={
                "left_morph_id": kept_slots[b.after_slot_index].morph_id,
                "right_morph_id": kept_slots[b.after_slot_index + 1].morph_id,
            }
        )
        for b in borrowed_stem.boundaries
        if 0 <= b.after_slot_index < len(kept_slots) - 1
    )
    kept_tones = tuple(
        t
        for t in borrowed_stem.tones
        if t.docked_nucleus_slot_id is None or t.docked_nucleus_slot_id in kept_sids
    )
    kept_stress = (
        borrowed_stem.lexical_stress_slot_id
        if borrowed_stem.lexical_stress_slot_id in kept_sids
        else None
    )
    return borrowed_stem.model_copy(
        update={
            "slots": kept_slots,
            "boundaries": kept_bounds,
            "morphs": kept_morphs,
            "tones": kept_tones,
            "syllables": (),
            "lexical_stress_slot_id": kept_stress,
        }
    )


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
    grammar: SyllabificationGrammar | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[ToneAuto, ...]:
    """Assign domain-aware recipient tones across a borrowed stem's vowel nuclei."""
    if not recipient_tone_realization_map or recipient_tone_domain is ToneDomain.NONE:
        return ()

    if syllabify_fn is not None:
        syl_base = syllabify_fn(base_stem)
    elif grammar is not None:
        syl_base = syllabify_word(base_stem, grammar=grammar)
    else:
        syl_base = base_stem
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
            is_reduced = (
                False
                if is_equipollent_syllable_tone_system(
                    recipient_tone_domain, recipient_tone_realization_map
                )
                else _is_reduced_minor_presyllable(
                    syl_pos=s_pos,
                    total_syls=n_syls,
                    nuc_symbol=nuc_sym,
                    has_coda=has_coda,
                    is_stressed=syl.stressed,
                    keep_reduced=keep_reduced_presyllables_toneless,
                )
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
            is_reduced = (
                False
                if is_equipollent_syllable_tone_system(
                    recipient_tone_domain, recipient_tone_realization_map
                )
                else _is_reduced_minor_presyllable(
                    syl_pos=s_pos,
                    total_syls=n_syls,
                    nuc_symbol=nuc_slot.symbol,
                    has_coda=has_coda,
                    is_stressed=False,
                    keep_reduced=keep_reduced_presyllables_toneless,
                )
            )
            syl_infos.append((nuc_slot.slot_id, nuc_slot.symbol, is_checked, is_reduced, False))

    if not syl_infos:
        return ()

    safe_fid = sanitize_id_fragment(base_stem.form_id)
    all_cats = tuple(sorted(c for c in recipient_tone_realization_map if is_chao_tone_token(recipient_tone_realization_map[c])))
    if not all_cats:
        return ()
    checked_set = (set(checked_tone_categories) & set(all_cats)) | {
        c for c in all_cats if c.upper().startswith("D")
    }
    smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats
    eligible = [i for i, info in enumerate(syl_infos) if not info[3]] or list(range(len(syl_infos)))

    if recipient_tone_domain is ToneDomain.WORD_CULMINATIVE:
        h_cat = _pick_high_tone_category(smooth_cats, recipient_tone_realization_map)
        h_chao = recipient_tone_realization_map[h_cat]
        h_tgts = _resolve_targets_for_cat(
            h_cat, recipient_tone_realization_map, recipient_tone_targets_map
        )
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
        # Iter-3 RC2(b): Spread valid declared melody tones across ALL eligible syllables
        # (never leave trailing syllables untoned, and preserve multi-syllable donor tones!).
        donor_toned_count = sum(
            1 for i in eligible if donor_tone_by_new_slot.get(syl_infos[i][0]) is not None
        )
        if donor_toned_count >= 2:
            out_m: list[ToneAuto] = []
            for t_idx, i in enumerate(eligible):
                nuc_id, _, is_checked, _, _ = syl_infos[i]
                adapted_s = _nativize_tone_for_recipient(
                    donor_tone_by_new_slot.get(nuc_id),
                    recipient_tone_realization_map,
                    recipient_tone_targets_map,
                    tone_id=f"T_{safe_fid}_{t_idx}",
                    docked_slot_id=nuc_id,
                    recipient_tone_domain=ToneDomain.WORD_MELODY,
                    is_reduced_presyllable=False,
                    is_checked_syllable=is_checked,
                    checked_tone_categories=tuple(sorted(checked_set)),
                    rng=rng,
                )
                if adapted_s is not None:
                    out_m.append(adapted_s)
            if out_m:
                return tuple(out_m)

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
            is_checked_syllable=syl_infos[eligible[0]][2],
            checked_tone_categories=tuple(sorted(checked_set)),
            rng=rng,
        )
        if adapted is None:
            return ()
        if len(eligible) == 1:
            return (adapted,)

        # Spread adapted melody targets across EVERY eligible syllable using declared categories.
        out_tones_wm: list[ToneAuto] = []
        tgts_seq = adapted.targets if adapted.targets else ("M",)
        for pos_idx, syl_i in enumerate(eligible):
            nuc_id, _, is_checked, _, _ = syl_infos[syl_i]
            if len(tgts_seq) >= 2:
                tgt_lvl = tgts_seq[0] if pos_idx == 0 else tgts_seq[-1]
                t_val, c_val, k_val = _resolve_single_level_tone(
                    tgt_lvl,
                    smooth_cats,
                    recipient_tone_realization_map,
                    recipient_tone_targets_map,
                    tone_domain=ToneDomain.WORD_MELODY,
                )
            else:
                t_val, c_val, k_val = adapted.targets, adapted.surface_chao, adapted.tone_category
            if t_val is None or c_val is None:
                t_val, c_val, k_val = adapted.targets, adapted.surface_chao, adapted.tone_category
            if is_checked and checked_set:
                chk_t = _nativize_tone_for_recipient(
                    ToneAuto(
                        tone_id=f"T_tmp_{pos_idx}",
                        targets=t_val,
                        docked_nucleus_slot_id=nuc_id,
                        surface_chao=c_val,
                        tone_category=k_val,
                    ),
                    recipient_tone_realization_map,
                    recipient_tone_targets_map,
                    tone_id=f"T_{safe_fid}_{pos_idx}",
                    docked_slot_id=nuc_id,
                    recipient_tone_domain=ToneDomain.WORD_MELODY,
                    is_checked_syllable=True,
                    checked_tone_categories=tuple(sorted(checked_set)),
                    rng=rng,
                )
                if chk_t is not None:
                    out_tones_wm.append(chk_t)
                    continue
            out_tones_wm.append(
                ToneAuto(
                    tone_id=f"T_{safe_fid}_{pos_idx}",
                    targets=t_val,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=c_val,
                    tone_category=k_val or adapted.tone_category,
                )
            )
        return tuple(out_tones_wm)

    if is_true_privative_zero_tone_system(
        recipient_tone_domain, recipient_tone_realization_map
    ):
        h_cat = _pick_high_tone_category(smooth_cats, recipient_tone_realization_map)
        h_chao = recipient_tone_realization_map[h_cat]
        h_tgts = _resolve_targets_for_cat(
            h_cat, recipient_tone_realization_map, recipient_tone_targets_map
        )
        present_donor_tones = [
            donor_tone_by_new_slot[info[0]]
            for info in syl_infos
            if donor_tone_by_new_slot.get(info[0]) is not None
        ]
        # Iter-4 B5.3: Keep loans from atonal donors or exclusively-Low donors (mean Chao <= 2.5)
        # unaccented (tones = ()) instead of spuriously slapping H=⁵⁵ onto Low/toneless loans.
        if not present_donor_tones:
            return ()
        if all(_donor_tone_mean_pitch(dt) <= 2.5 for dt in present_donor_tones):
            return ()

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
            assign_h = _donor_tone_peak_pitch(d_tone) >= 4.0 and _donor_tone_mean_pitch(d_tone) > 2.5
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
        # If a tonal donor had >= 1 mid/high syllable (mean > 2.5, peak >= 3.0) and Meeussen/threshold
        # left 0 H, preserve peak prominence on the highest-pitch eligible non-Low syllable.
        if not out_tones and eligible:
            best_i = max(
                eligible,
                key=lambda i: (
                    _donor_tone_mean_pitch(donor_tone_by_new_slot.get(syl_infos[i][0])),
                    _donor_tone_peak_pitch(donor_tone_by_new_slot.get(syl_infos[i][0])),
                    -i,
                ),
            )
            best_dt = donor_tone_by_new_slot.get(syl_infos[best_i][0])
            if _donor_tone_mean_pitch(best_dt) > 2.5 and _donor_tone_peak_pitch(best_dt) >= 3.0:
                out_tones.append(
                    ToneAuto(
                        tone_id=f"T_{safe_fid}_0",
                        targets=h_tgts,
                        docked_nucleus_slot_id=syl_infos[best_i][0],
                        surface_chao=h_chao,
                        tone_category=h_cat,
                    )
                )
        return tuple(out_tones)

    # ToneDomain.OMNISYLLABIC_CONTOUR: EVERY syllable receives a valid declared tone.
    out_tones = []
    for idx, (nuc_id, _, is_checked, _, _) in enumerate(syl_infos):
        adapted = _nativize_tone_for_recipient(
            donor_tone_by_new_slot.get(nuc_id),
            recipient_tone_realization_map,
            recipient_tone_targets_map,
            tone_id=f"T_{safe_fid}_{idx}",
            docked_slot_id=nuc_id,
            recipient_tone_domain=recipient_tone_domain,
            is_reduced_presyllable=False,
            is_checked_syllable=is_checked,
            checked_tone_categories=tuple(sorted(checked_set)),
            rng=rng,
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

    c_factor = _effective_recipient_contact_factor(geography, branch_id, active_ids, t_ky)
    alpha_p = float(borrowing_config.prestige_asymmetry_strength)
    p_recip = _safe_prestige_at(geography, branch_id, t_ky)
    valid_donor_ids: list[str] = []
    donor_weight_sum = 0.0
    for bid in sorted(active_ids):
        if bid == branch_id:
            continue
        ok_geo, w_spatial = _is_geographically_reachable_pair(geography, bid, branch_id, t_ky)
        if not ok_geo:
            continue
        p_donor = _safe_prestige_at(geography, bid, t_ky)
        w_eff = w_spatial * _pairwise_prestige_factor(p_donor, p_recip, alpha_p)
        if w_eff > 0.0:
            valid_donor_ids.append(bid)
            donor_weight_sum += w_eff
    prestige_mult = _prestige_recipient_hazard_multiplier(
        geography, borrowing_config, branch_id, valid_donor_ids, t_ky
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
            (float(branch_baseline_b100) / 100.0) * c_factor * prestige_mult * rel_b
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


def _nativize_coda_consonant(
    symbol: str,
    allowed_codas: Collection[str],
    recipient_consonants: Sequence[str],
) -> tuple[str, float]:
    """Repair a coda consonant outside ``allowed_codas`` to the nearest licensed coda (Iter-5 RCC.3).

    For ``TONAL_SINOSPHERE`` (``{'m','n','ŋ','p','t','k','ʔ','j','w'}``):
    - Liquids (``-l, -r, -ɾ, -ɹ, ...``) -> ``-n`` (else nearest nasal/glide in ``legal_pool``).
    - Voiced stops -> homorganic voiceless stop (``-b -> -p``, ``-d -> -t``, ``-g -> -k``).
    - Fricatives / affricates -> homorganic voiceless stop or glide (``-f -> -p/-w``,
      ``-s/-ʃ/-θ -> -t/-j/-n``, ``-x/-h -> -k/-ʔ``).
    """
    canon = canonicalize_bipa_token(symbol)
    allowed_canon = tuple(sorted({canonicalize_bipa_token(c) for c in allowed_codas}))
    if not allowed_canon:
        return canon, 0.0
    allowed_set = set(allowed_canon)
    if canon in allowed_set:
        return canon, 0.0

    recip_c_set = {canonicalize_bipa_token(c) for c in recipient_consonants}
    legal_pool = tuple(c for c in allowed_canon if c in recip_c_set) or allowed_canon
    legal_set = set(legal_pool)

    fv = get_feature_vector(canon)

    def _pick_preferred(prefs: Sequence[str]) -> str | None:
        for pref in prefs:
            if pref in legal_set:
                return pref
        return None

    mapped: str | None = None
    is_liquid = (
        fv["lateral"] == "+"
        or fv["vibrant"] == "+"
        or (fv["sonorant"] == "+" and fv["consonantal"] == "+" and fv["nasal"] == "-")
    )
    if is_liquid:
        mapped = _pick_preferred(("n", "m", "ŋ", "j", "w"))
    elif fv["nasal"] == "+":
        if fv["labial"] == "+":
            mapped = _pick_preferred(("m", "n", "ŋ"))
        elif fv["dorsal"] == "+":
            mapped = _pick_preferred(("ŋ", "n", "m"))
        else:
            mapped = _pick_preferred(("n", "ŋ", "m"))
    elif fv["sonorant"] == "+" and fv["consonantal"] == "-":
        mapped = _pick_preferred(("w", "j", "ŋ", "n") if fv["round"] == "+" else ("j", "w", "n"))
    elif fv["sonorant"] == "-":
        is_stop = fv["continuant"] == "-" and fv["delayed_release"] == "-"
        if fv["labial"] == "+" or fv["labiodental"] == "+":
            mapped = _pick_preferred(("p", "m", "w") if is_stop else ("p", "w", "m"))
        elif fv["coronal"] == "+":
            mapped = _pick_preferred(("t", "n", "j") if is_stop else ("t", "n", "j", "k"))
        elif fv["dorsal"] == "+":
            mapped = _pick_preferred(("k", "ʔ", "ŋ") if is_stop else ("k", "ʔ", "ŋ", "t"))
        else:
            mapped = _pick_preferred(("ʔ", "k", "t", "n"))

    if mapped is None:
        mapped = nearest_bipa_segment(fv, candidates=legal_pool)
    return mapped, float(feature_distance(canon, mapped))


def _repair_borrowed_disallowed_codas(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    allowed_codas: Collection[str],
    recipient_consonants: Sequence[str],
    recipient_grammar: SyllabificationGrammar | None,
) -> tuple[tuple[SegSlot, ...], int, list[float]]:
    """Repair any coda consonant outside ``allowed_codas`` on a borrowed stem."""
    if not slots or not allowed_codas:
        return tuple(slots), 0, []
    allowed_set = {canonicalize_bipa_token(c) for c in allowed_codas}
    tmp_form = WordForm.model_construct(
        form_id="F_CODA_CHK",
        variety_id="N00",
        concept_id="C0",
        cell_id="citation",
        slots=tuple(slots),
        boundaries=tuple(boundaries),
        morphs=(),
        tones=(),
        syllables=(),
        etymon_id="E0",
    )
    syl_form = (
        syllabify_word(tmp_form, grammar=recipient_grammar)
        if recipient_grammar is not None
        else syllabify_word(tmp_form)
    )
    coda_sids: set[str] = set()
    for syl in syl_form.syllables:
        coda_sids.update(syl.coda_slot_ids)
    if not coda_sids:
        return tuple(slots), 0, []

    out_slots: list[SegSlot] = []
    repaired_n = 0
    dists: list[float] = []
    for sl in slots:
        canon = canonicalize_bipa_token(sl.symbol)
        if (
            sl.slot_id in coda_sids
            and get_feature_vector(canon)["syllabic"] == "-"
            and canon not in allowed_set
        ):
            mapped, dist = _nativize_coda_consonant(canon, allowed_set, recipient_consonants)
            out_slots.append(sl.model_copy(update={"symbol": mapped}))
            repaired_n += 1
            dists.append(dist)
        else:
            out_slots.append(sl)
    return tuple(out_slots), repaired_n, dists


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
    recipient_grammar: SyllabificationGrammar | None = None,
    donor_prestige: float = 0.0,
    recipient_prestige: float = 0.0,
    contact_factor: float = 1.0,
    repair_preference: Literal["epenthesis", "deletion"] = "epenthesis",
    rng: np.random.Generator | None = None,
    wanderwort_chain_id: str | None = None,
    wanderwort_hop: int = 0,
    stress_system: str | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    retain_inherited_as_synonym: bool = False,
    preset: PresetName | None = None,
    allowed_codas: Collection[str] | None = None,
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
    elif recipient_tone_domain is not None and recipient_tone_domain is not ToneDomain.NONE:
        eff_domain = recipient_tone_domain
    elif recipient_inventory is not None:
        inv_dom = getattr(recipient_inventory, "tone_domain", ToneDomain.NONE)
        eff_domain = inv_dom if inv_dom is not ToneDomain.NONE else ToneDomain.OMNISYLLABIC_CONTOUR
    else:
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
    if (
        eff_domain is ToneDomain.SYLLABLE_PRIVATIVE
        and not is_true_privative_zero_tone_system(eff_domain, eff_tone_map)
    ):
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
    recipient_inv = tuple(
        dict.fromkeys(
            validate_bipa_token(s, allow_chao_tone=False)
            for s in list(recipient_consonants) + list(recipient_vowels)
        )
    )
    recipient_inv_set = set(recipient_inv)

    # Map segments with prestige-gated marginal loan phoneme retention (consistent per foreign segment type).
    mapped_symbols: list[str] = []
    nativized_count = 0
    distances: list[float] = []
    imported_marginal_list: list[str] = []
    foreign_decisions: dict[str, tuple[str, float, bool]] = {}

    for slot in donor_stem.slots:
        if borrowing_config.nativize_segments:
            canon_sym = canonicalize_bipa_token(slot.symbol)
            if canon_sym in recipient_inv_set:
                mapped_symbols.append(canon_sym)
            else:
                if canon_sym not in foreign_decisions:
                    imported = False
                    if (
                        rng is not None
                        and not donor_form.has_noise
                        and float(borrowing_config.marginal_phoneme_import_prob) > 0.0
                    ):
                        prestige_diff = float(donor_prestige) - float(recipient_prestige)
                        prestige_sig = 2.0 / (1.0 + math.exp(-prestige_diff))
                        c_scale = min(1.5, max(0.25, float(contact_factor)))
                        p_imp = min(
                            0.75,
                            float(borrowing_config.marginal_phoneme_import_prob)
                            * prestige_sig
                            * c_scale,
                        )
                        if float(rng.random()) < p_imp:
                            imported = True
                    if imported:
                        foreign_decisions[canon_sym] = (canon_sym, 0.0, True)
                    else:
                        mapped_sym, dist = nativize_segment(canon_sym, recipient_inv)
                        foreign_decisions[canon_sym] = (mapped_sym, dist, False)

                mapped, dist, was_imported = foreign_decisions[canon_sym]
                mapped_symbols.append(mapped)
                if was_imported:
                    imported_marginal_list.append(canon_sym)
                elif mapped != canon_sym:
                    nativized_count += 1
                    distances.append(dist)
        else:
            mapped_symbols.append(slot.symbol)

    imported_marginal_segments = tuple(dict.fromkeys(imported_marginal_list))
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
        imported_marginal_segments=imported_marginal_segments,
        wanderwort_chain_id=wanderwort_chain_id,
        wanderwort_hop=wanderwort_hop,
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

    collapsed_seam_indices: set[int] = set()
    if collapse_donor_morphs:
        donor_b_pos = {b.after_slot_index for b in donor_stem.boundaries}
        for idx in range(len(donor_stem.slots) - 1):
            if (
                idx in donor_b_pos
                or donor_stem.slots[idx].morph_id != donor_stem.slots[idx + 1].morph_id
            ):
                collapsed_seam_indices.add(idx)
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

    collapsed_hiatus_repairs = 0
    if collapse_donor_morphs and collapsed_seam_indices and borrowing_config.phonotactic_repair_mode != "off":
        h_slots, h_bounds, donor_tone_by_new_slot, h_notes = _repair_collapsed_loan_seam_hiatus(
            new_slots,
            new_boundaries,
            collapsed_seam_indices,
            recipient_vowels=recipient_vowels,
            recipient_consonants=recipient_consonants,
            donor_tone_by_slot=donor_tone_by_new_slot,
        )
        new_slots = list(h_slots)
        new_boundaries = list(h_bounds)
        collapsed_hiatus_repairs = len(h_notes)

    repaired_slots, repaired_boundaries, repairs_count, repair_strategy = (
        repair_borrowed_stem_phonotactics(
            new_slots,
            new_boundaries,
            recipient_grammar,
            recipient_vowels,
            form_id_fragment=safe_fid,
            repair_mode=borrowing_config.phonotactic_repair_mode,
            repair_preference=repair_preference,
            recipient_consonants=recipient_consonants,
        )
    )
    if collapsed_hiatus_repairs > 0:
        repairs_count += collapsed_hiatus_repairs
        repair_strategy = (
            "seam_hiatus"
            if repair_strategy == "none"
            else f"{repair_strategy}+seam_hiatus"
        )
    # Iter-5 RCC.3: Enforce Sinosphere (or explicit) licensed coda repair BEFORE tone nativization
    # so repaired codas (e.g. -l/-r -> -n, fricatives -> stops) receive exact checked/smooth tones.
    eff_allowed_codas: frozenset[str] | None = (
        frozenset(canonicalize_bipa_token(c) for c in allowed_codas)
        if allowed_codas is not None
        else (SINOSPHERE_ALLOWED_CODAS if preset is PresetName.TONAL_SINOSPHERE else None)
    )
    if eff_allowed_codas is not None:
        repaired_slots, coda_repairs, coda_dists = _repair_borrowed_disallowed_codas(
            repaired_slots,
            repaired_boundaries,
            eff_allowed_codas,
            recipient_consonants,
            recipient_grammar,
        )
        if coda_repairs > 0:
            repairs_count += coda_repairs
            nativized_count += coda_repairs
            distances.extend(coda_dists)
            mean_dist = float(sum(distances) / len(distances)) if distances else 0.0
            repair_strategy = (
                "coda_nativization"
                if repair_strategy == "none"
                else f"{repair_strategy}+coda_nativization"
            )

    surviving_slot_ids = {s.slot_id for s in repaired_slots}
    donor_tone_by_new_slot = {
        sid: tone for sid, tone in donor_tone_by_new_slot.items() if sid in surviving_slot_ids
    }
    surviving_syms = {canonicalize_bipa_token(s.symbol) for s in repaired_slots}
    imported_marginal_segments = tuple(
        s for s in imported_marginal_segments if s in surviving_syms
    )
    if (
        repairs_count > 0
        or nativized_count != metadata.nativized_segment_count
        or imported_marginal_segments != metadata.imported_marginal_segments
    ):
        metadata = metadata.model_copy(
            update={
                "nativized_segment_count": nativized_count,
                "mean_nativization_distance": mean_dist,
                "phonotactic_repairs": repairs_count,
                "repair_strategy": repair_strategy,
                "imported_marginal_segments": imported_marginal_segments,
            }
        )

    loan_stress_sid: str | None = None
    loan_stress_idx: int | None = None
    if stress_system == "lexical":
        v_sids = [
            s.slot_id for s in repaired_slots if get_feature_vector(s.symbol)["syllabic"] == "+"
        ]
        if v_sids:
            pick_v = (
                int(rng.integers(0, len(v_sids)))
                if (rng is not None and len(v_sids) > 1)
                else 0
            )
            loan_stress_sid = v_sids[pick_v]
            loan_stress_idx = pick_v

    base_borrowed_stem = WordForm(
        form_id=stem_fid,
        variety_id=validate_safe_identifier(recipient_variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id="citation",
        slots=repaired_slots,
        boundaries=repaired_boundaries,
        morphs=tuple(new_morphs),
        tones=(),
        syllables=(),
        etymon_id=metadata.exported_cognateset_id,
        is_loan=True,
        loan_event_id=loan_event_id,
        has_noise=donor_form.has_noise,
        noise_channels=donor_form.noise_channels,
        lexical_stress_slot_id=loan_stress_sid,
        lexical_stress_syllable_index=loan_stress_idx,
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
        grammar=recipient_grammar,
        rng=rng,
    )
    borrowed_stem = base_borrowed_stem.model_copy(update={"tones": adapted_tones})

    new_paradigm: InflectionalParadigm | None = None
    if recipient_paradigm_templates is not None:
        recip_tmpl = recipient_paradigm_templates.for_pos(recipient_entry.pos)
        if not is_external_substrate:
            borrowed_stem = _strip_redundant_borrowed_citation_suffix(
                borrowed_stem, donor_stem, recip_tmpl
            )
        new_paradigm = inflect_stem(
            borrowed_stem,
            recip_tmpl,
            variety_id=recipient_variety_id,
            concept_id=concept_id,
            form_id_prefix=stem_fid,
            available_vowels=recipient_vowels,
            affix_tone_policy=eff_affix_policy,
            tone_realization_map=eff_tone_map,
            tone_targets_map=recipient_tone_targets_map,
            checked_tone_categories=eff_checked,
            tone_domain=eff_domain,
            grammar=recipient_grammar,
            syllabify_fn=syllabify_fn,
        )
        cit_cell = next(c for c in new_paradigm.cells if c.cell_id == new_paradigm.citation_cell_id)
        final_form = cit_cell.form
    else:
        final_form = syllabify_fn(borrowed_stem) if syllabify_fn is not None else borrowed_stem

    retained_syn = False
    if retain_inherited_as_synonym and recipient_entry.citation_forms:
        inherited_prev = recipient_entry.citation_forms[0]
        if (
            inherited_prev.form_id != final_form.form_id
            and inherited_prev.serialize_tokens() != final_form.serialize_tokens()
        ):
            syn_fid = validate_safe_identifier(
                f"F_{sanitize_id_fragment(recipient_variety_id)}_{safe_cid}_syn1",
                field_name="form_id",
            )
            if syn_fid == final_form.form_id:
                syn_fid = validate_safe_identifier(f"{syn_fid}_1", field_name="form_id")
            syn_form = (
                inherited_prev
                if (
                    inherited_prev.variety_id == recipient_variety_id
                    and inherited_prev.form_id == syn_fid
                )
                else inherited_prev.model_copy(
                    update={"variety_id": recipient_variety_id, "form_id": syn_fid}
                )
            )
            new_citation_forms = (final_form, syn_form)
            retained_syn = True
        else:
            new_citation_forms = (final_form,)
    else:
        new_citation_forms = (final_form,)

    updated_entry = recipient_entry.model_copy(
        update={
            "citation_forms": new_citation_forms,
            "paradigm": new_paradigm,
        }
    )

    note_parts = [
        f"loan:donor={donor_node_id}:mode={metadata.loan_cognacy_mode.value}:"
        f"cryptic={metadata.is_cryptic}:nativized={nativized_count}"
    ]
    if repairs_count > 0:
        note_parts.append(f"repaired={repairs_count}:{repair_strategy}")
    if imported_marginal_segments:
        note_parts.append(f"marginal={','.join(imported_marginal_segments)}")
    if wanderwort_chain_id is not None:
        note_parts.append(f"wanderwort={wanderwort_chain_id}:hop={int(wanderwort_hop)}")

    edge = DerivationEdge(
        edge_id=f"E_{safe_branch}_{step_order}_LOAN_{safe_cid}",
        branch_id=recipient_branch_id,
        event_id=loan_event_id,
        tag=EdgeTag.LOAN,
        source_form_id=donor_form.form_id,
        target_form_id=final_form.form_id,
        source_slot_ids=tuple(s.slot_id for s in donor_stem.slots),
        target_slot_ids=tuple(s.slot_id for s in final_form.slots if s.is_borrowed),
        note=":".join(note_parts),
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
            "phonotactic_repairs": repairs_count,
            "repair_strategy": repair_strategy,
            "imported_marginal_segments": (
                ",".join(imported_marginal_segments) if imported_marginal_segments else None
            ),
            "wanderwort_chain_id": wanderwort_chain_id,
            "wanderwort_hop": int(wanderwort_hop),
            "donor_prestige_at_loan": round(float(donor_prestige), 4),
            "recipient_prestige_at_loan": round(float(recipient_prestige), 4),
            "retained_synonym": retained_syn,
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
    grammar: SyllabificationGrammar | None = None,
    preset: PresetName | None = None,
) -> WordForm:
    """Generate a synthetic external-substrate source form carrying a genuine substrate signature.

    Guarantees ``>= 4`` segments or ``>= 1`` non-recipient substrate segment while staying
    strictly licit under ``grammar``. Under ``TONAL_SINOSPHERE``, softly prefers ``1-2``
    syllables without imposing a hard ``<= 2``-syllable cap (allowing occasional 3-syl loans).
    """
    recip_c_set = {canonicalize_bipa_token(c) for c in recipient_consonants}
    recip_v_set = {canonicalize_bipa_token(v) for v in recipient_vowels}
    recip_all = recip_c_set | recip_v_set
    foreign_c = tuple(c for c in _SUBSTRATE_EXTRA_CONSONANTS if canonicalize_bipa_token(c) not in recip_c_set)
    foreign_v = tuple(v for v in _SUBSTRATE_EXTRA_VOWELS if canonicalize_bipa_token(v) not in recip_v_set)
    sub_c = tuple(dict.fromkeys(list(recipient_consonants) + list(_SUBSTRATE_EXTRA_CONSONANTS)))
    sub_v = tuple(dict.fromkeys(list(recipient_vowels) + list(_SUBSTRATE_EXTRA_VOWELS)))
    phonotactic = priors.phonotactic if priors is not None else None
    sub_gram = grammar if grammar is not None else SyllabificationGrammar(max_onset=2, max_coda=2)
    is_sino = preset is PresetName.TONAL_SINOSPHERE
    if is_sino and float(rng.random()) < 0.80:
        min_l, max_l = 2, 5
    else:
        min_l, max_l = 4, 6
    skel = sample_cv_skeleton(phonotactic, rng, min_length=min_l, max_length=max_l, grammar=sub_gram)
    segs = list(
        generate_phonotactic_segments(
            skel, sub_c, sub_v, rng, phonotactic=phonotactic, grammar=sub_gram
        )
    )
    if len(segs) < (2 if is_sino else 4):
        segs = list(
            generate_phonotactic_segments(
                "CVC" if is_sino else "CVCV",
                sub_c,
                sub_v,
                rng,
                phonotactic=phonotactic,
                grammar=sub_gram,
            )
        )

    # Inject a phonotactically licit non-recipient substrate segment with high probability
    # (or deterministically if len < 4) so external loans carry an authentic substrate profile.
    has_foreign = any(canonicalize_bipa_token(s) not in recip_all for s in segs)
    if not has_foreign and (foreign_c or foreign_v) and (len(segs) < 4 or float(rng.random()) < 0.70):
        slot_order = list(range(len(segs)))
        for s_idx in slot_order:
            is_v = get_feature_vector(segs[s_idx])["syllabic"] == "+"
            pool_f = foreign_v if is_v else foreign_c
            if not pool_f:
                continue
            cand_sym = pool_f[int(rng.integers(0, len(pool_f)))]
            trial_segs = list(segs)
            trial_segs[s_idx] = cand_sym
            trial_slots = tuple(
                SegSlot(slot_id=f"ts{i}", symbol=sym, morph_id="tm0")
                for i, sym in enumerate(trial_segs)
            )
            if not find_phonotactic_violations(trial_slots, (), sub_gram):
                segs = trial_segs
                break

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
    recipient_grammar: SyllabificationGrammar | None = None,
    repair_preference: Literal["epenthesis", "deletion"] | None = None,
    peer_consonants_by_branch: Mapping[str, Sequence[str]] | None = None,
    peer_vowels_by_branch: Mapping[str, Sequence[str]] | None = None,
    peer_grammars_by_branch: Mapping[str, SyllabificationGrammar | None] | None = None,
    peer_paradigm_templates_by_branch: Mapping[str, ParadigmTemplateSet | None] | None = None,
    peer_inventories_by_branch: Mapping[str, Any | None] | None = None,
    peer_syllabify_fns_by_branch: Mapping[str, SyllabifyFn | None] | None = None,
    peer_step_cursors: Mapping[str, int] | None = None,
    collapse_donor_morphs: bool = True,
    min_t_by_branch: Mapping[str, float] | None = None,
    skip_concepts: Collection[str] | None = None,
    borrowed_in_slice_by_branch: Mapping[str, Collection[str]] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    lineage_loan_history_by_branch: Mapping[str, Mapping[str, Collection[str]]] | None = None,
    concept_loan_counts_by_branch: Mapping[str, Mapping[str, int]] | None = None,
    jitter_seed: int | None = None,
    min_t_by_branch_concept: Mapping[tuple[str, str], float] | None = None,
    same_etymon_loan_counter: list[int] | None = None,
    max_same_etymon_loans_per_family: int = 1,
    preset: PresetName | None = None,
    allowed_codas: Collection[str] | None = None,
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

    c_factor = _effective_recipient_contact_factor(geography, recipient_branch_id, active_ids, t_mid)
    alpha_prestige = float(borrowing_config.prestige_asymmetry_strength)
    recip_prestige = _safe_prestige_at(geography, recipient_branch_id, t_mid)
    donor_weights: dict[str, float] = {}
    for bid in sorted(active_ids):
        if bid == recipient_branch_id or bid not in contemporaneous_lexicons:
            continue
        ok_geo, w_spatial = _is_geographically_reachable_pair(
            geography, bid, recipient_branch_id, t_mid
        )
        if not ok_geo:
            continue
        p_donor = _safe_prestige_at(geography, bid, t_mid)
        w_eff = (w_spatial ** 3) * _pairwise_prestige_factor(p_donor, recip_prestige, alpha_prestige)
        if w_eff > 0.0:
            donor_weights[bid] = w_eff
    donor_weight_sum = sum(donor_weights.values())
    donor_branches = sorted(donor_weights)
    donor_probs = (
        np.array([donor_weights[b] / donor_weight_sum for b in donor_branches], dtype=np.float64)
        if donor_weight_sum > 0.0
        else np.array([], dtype=np.float64)
    )
    prestige_hazard_mult = _prestige_recipient_hazard_multiplier(
        geography, borrowing_config, recipient_branch_id, donor_branches, t_mid
    )
    shared_same_etymon_counter = (
        same_etymon_loan_counter if same_etymon_loan_counter is not None else [0]
    )

    branch_geo = geography.branch(recipient_branch_id)
    # Isolated island barriers suppress external substrate contact; intra-archipelago
    # contact among sisters sharing the same island_group is already captured by c_factor.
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
    relayed_lexicon_updates: dict[str, dict[str, LexemeEntry]] = {}
    relayed_loan_records: list[LoanCognacyMetadata] = []
    relayed_edges: list[DerivationEdge] = []
    relayed_events: list[SimulationEventTruth] = []
    vert_min_t: dict[str, float] = (
        {k: float(v) for k, v in min_t_by_branch.items()} if min_t_by_branch is not None else {}
    )
    live_min_t_bc: dict[tuple[str, str], float] = (
        {k: float(v) for k, v in min_t_by_branch_concept.items()}
        if min_t_by_branch_concept is not None
        else {}
    )
    live_peer_step: dict[str, int] = (
        {k: int(v) for k, v in peer_step_cursors.items()} if peer_step_cursors is not None else {}
    )
    eff_repair_pref: Literal["epenthesis", "deletion"] = (
        repair_preference
        if repair_preference is not None
        else _default_branch_repair_preference(recipient_branch_id)
    )
    recip_prestige = _safe_prestige_at(geography, recipient_branch_id, t_mid)
    step_cursor = step_order_start
    skip_set = set(skip_concepts) if skip_concepts is not None else set()
    borrowed_by_branch: dict[str, set[str]] = (
        {b: set(cs) for b, cs in borrowed_in_slice_by_branch.items()}
        if borrowed_in_slice_by_branch is not None
        else {}
    )
    # Per-lineage (concept_id -> seen etymon_ids) anti-ping-pong history & churn counts.
    loan_history_map: dict[str, dict[str, set[str]]] = (
        {
            b: {c: set(etys) for c, etys in cmap.items()}
            for b, cmap in lineage_loan_history_by_branch.items()
        }
        if lineage_loan_history_by_branch is not None
        else {}
    )
    loan_counts_map: dict[str, dict[str, int]] = (
        {b: dict(cmap) for b, cmap in concept_loan_counts_by_branch.items()}
        if concept_loan_counts_by_branch is not None
        else {}
    )
    safe_recip_branch = sanitize_id_fragment(recipient_branch_id)

    for cid in ordered_cids:
        if cid in skip_set:
            continue
        if loan_counts_map.get(recipient_branch_id, {}).get(cid, 0) >= 2:
            continue
        b_concept = raw_b_by_cid[cid]
        if b_concept <= 0.0:
            continue
        rel_b = b_concept / b_norm_denom

        rate_internal = (
            (float(branch_baseline_b100) / 100.0) * c_factor * prestige_hazard_mult * rel_b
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

        u_time_rng = float(rng.random())
        use_internal = rate_internal > 0.0 and float(rng.random()) < (rate_internal / total_rate)

        # Fixed-draw CRN child generators so donor segment composition or anti-ping-pong skips
        # never shift slice-level RNG draws for subsequent concepts (B1b).
        loan_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        relay_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))

        if jitter_seed is not None:
            u_time = _loan_jitter_uniform(
                jitter_seed,
                recipient_branch_id,
                f"EVT_LOAN_{safe_recip_branch}_{step_cursor}_{sanitize_id_fragment(cid)}",
            )
        else:
            u_time = u_time_rng

        if use_internal:
            first_idx = int(rng.choice(len(donor_branches), p=donor_probs))
            recip_form = updated_lexicon[cid].citation_forms[0]
            recip_seen_etys = loan_history_map.get(recipient_branch_id, {}).get(cid, set())

            # Order candidate donors starting with the primary CRN draw; if that donor fails
            # the self-cognate or anti-ping-pong guard, fall back to remaining eligible donors
            # weighted by donor_probs (using isolated loan_rng so slice RNG stays CRN-invariant).
            cand_indices: list[int] = [first_idx]
            if len(donor_branches) > 1:
                rem_idxs = [i for i in range(len(donor_branches)) if i != first_idx]
                rem_w = np.array([donor_probs[i] for i in rem_idxs], dtype=np.float64)
                rem_sum = float(rem_w.sum())
                if rem_sum > 0.0:
                    rem_w /= rem_sum
                    perm = loan_rng.choice(len(rem_idxs), size=len(rem_idxs), replace=False, p=rem_w)
                    cand_indices.extend(rem_idxs[int(p)] for p in perm)
                else:
                    cand_indices.extend(rem_idxs)

            chosen_donor_bid: str | None = None
            chosen_donor_form: WordForm | None = None
            is_same_etymon_doublet = False
            for d_idx in cand_indices:
                cand_bid = donor_branches[d_idx]
                cand_lex = contemporaneous_lexicons[cand_bid]
                if cid not in cand_lex:
                    continue
                cand_form = cand_lex[cid].citation_forms[0]
                cand_same_doublet = False

                # Anti-self-cognate guard: reject same-etymon internal borrowing unless seg_ned >= 0.40
                # AND cap same-etymon dialect/doublet loans at <= max_same_etymon_loans_per_family (default 1).
                if (
                    cand_form.variety_id != recip_form.variety_id
                    and cand_form.etymon_id == recip_form.etymon_id
                ):
                    if shared_same_etymon_counter[0] >= max_same_etymon_loans_per_family:
                        continue
                    seg_ned = _segmental_ned(
                        tuple(s.symbol for s in cand_form.slots),
                        tuple(s.symbol for s in recip_form.slots),
                    )
                    if seg_ned < _SAME_ETYMON_MIN_NED:
                        continue
                    cand_same_doublet = True

                # Anti-ping-pong guard: forbid boomerang re-borrowing of a root/stem etymon or
                # loan source already held/lent by this lineage for `cid` (excluding shared affixes).
                donor_id_tokens = {cand_form.etymon_id} | {
                    m.etymon_id
                    for m in cand_form.morphs
                    if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
                }
                if cand_form.loan_event_id is not None:
                    donor_id_tokens.add(cand_form.loan_event_id)
                if donor_id_tokens & recip_seen_etys:
                    continue

                chosen_donor_bid = cand_bid
                chosen_donor_form = cand_form
                is_same_etymon_doublet = cand_same_doublet
                break

            if chosen_donor_bid is None or chosen_donor_form is None:
                continue
            donor_bid = chosen_donor_bid
            donor_form = chosen_donor_form

            donor_geo = geography.branch(donor_bid)
            donor_node_id = donor_geo.child_id
            donor_prestige = _safe_prestige_at(geography, donor_bid, t_mid)
            is_ext = False
            base_lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky), float(donor_geo.t_start_ky))
            rec_vert_floor = (
                float(vert_min_t[recipient_branch_id]) + 1e-6
                if recipient_branch_id in vert_min_t
                else 0.0
            )
            donor_vert_floor = (
                float(vert_min_t[donor_bid]) + 1e-6 if donor_bid in vert_min_t else 0.0
            )
            rec_bc_floor = (
                float(live_min_t_bc[(recipient_branch_id, cid)]) + 1e-6
                if (recipient_branch_id, cid) in live_min_t_bc
                else 0.0
            )
            donor_bc_floor = (
                float(live_min_t_bc[(donor_bid, cid)]) + 1e-6
                if (donor_bid, cid) in live_min_t_bc
                else 0.0
            )
            lo_t = max(base_lo_t, rec_vert_floor, donor_vert_floor, rec_bc_floor, donor_bc_floor)
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky), float(donor_geo.t_end_ky))
            margin = min(1e-4, 0.01 * max(0.0, hi_t - lo_t))
            if hi_t > lo_t + 2.0 * margin:
                t_loan = (lo_t + margin) + u_time * (hi_t - lo_t - 2.0 * margin)
            elif hi_t >= lo_t:
                t_loan = lo_t + u_time * max(0.0, hi_t - lo_t)
            else:
                t_loan = hi_t
        else:
            is_same_etymon_doublet = False
            donor_bid = None
            donor_node_id = EXTERNAL_SUBSTRATE_NODE_ID
            donor_prestige = 0.0
            donor_form = _build_external_substrate_form(
                concept_id=cid,
                step_order=step_cursor,
                recipient_branch_id=recipient_branch_id,
                recipient_consonants=recipient_consonants,
                recipient_vowels=recipient_vowels,
                rng=loan_rng,
                priors=priors,
                grammar=recipient_grammar,
                preset=preset,
            )
            is_ext = True
            base_lo_t = max(float(t_start_ky), float(branch_geo.t_start_ky))
            rec_vert_floor = (
                float(vert_min_t[recipient_branch_id]) + 1e-6
                if recipient_branch_id in vert_min_t
                else 0.0
            )
            rec_bc_floor = (
                float(live_min_t_bc[(recipient_branch_id, cid)]) + 1e-6
                if (recipient_branch_id, cid) in live_min_t_bc
                else 0.0
            )
            lo_t = max(base_lo_t, rec_vert_floor, rec_bc_floor)
            hi_t = min(float(t_end_ky), float(branch_geo.t_end_ky))
            margin = min(1e-4, 0.01 * max(0.0, hi_t - lo_t))
            if hi_t > lo_t + 2.0 * margin:
                t_loan = (lo_t + margin) + u_time * (hi_t - lo_t - 2.0 * margin)
            elif hi_t >= lo_t:
                t_loan = lo_t + u_time * max(0.0, hi_t - lo_t)
            else:
                t_loan = hi_t

        recip_form_before = updated_lexicon[cid].citation_forms[0]
        prev_recip_etymon = recip_form_before.etymon_id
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
            recipient_grammar=recipient_grammar,
            donor_prestige=donor_prestige,
            recipient_prestige=recip_prestige,
            contact_factor=c_factor,
            repair_preference=eff_repair_pref,
            rng=loan_rng,
            syllabify_fn=syllabify_fn,
            retain_inherited_as_synonym=is_same_etymon_doublet,
            preset=preset,
            allowed_codas=allowed_codas,
        )
        # Iter-3 RC6: Post-nativization self-cognate & no-op guard (for same-etymon or
        # post-replacement re-borrowing across distinct real varieties).
        post_form = new_entry.citation_forms[0]
        donor_root_etys = {donor_form.etymon_id} | {
            m.etymon_id
            for m in donor_form.morphs
            if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        }
        recip_root_etys = {recip_form_before.etymon_id} | {
            m.etymon_id
            for m in recip_form_before.morphs
            if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        }
        shares_root_etymon = bool(donor_root_etys & recip_root_etys)
        if (
            not is_ext
            and donor_form.variety_id != recip_form_before.variety_id
            and (is_same_etymon_doublet or shares_root_etymon)
            and post_form.serialize_tokens() == recip_form_before.serialize_tokens()
        ):
            continue
        if is_same_etymon_doublet or (
            not is_ext
            and donor_form.variety_id != recip_form_before.variety_id
            and shares_root_etymon
        ):
            post_full_ned = _segmental_ned(
                tuple(s.symbol for s in post_form.slots),
                tuple(s.symbol for s in recip_form_before.slots),
            )
            post_stem_f = _extract_stem_only_form(
                post_form,
                new_form_id=f"F_PCHK_{safe_recip_branch}_{step_cursor}",
                variety_id=recipient_variety_id,
                concept_id=cid,
                paradigm=new_entry.paradigm,
            )
            prev_stem_f = _extract_stem_only_form(
                recip_form_before,
                new_form_id=f"F_BCHK_{safe_recip_branch}_{step_cursor}",
                variety_id=recipient_variety_id,
                concept_id=cid,
                paradigm=updated_lexicon[cid].paradigm,
            )
            post_stem_ned = _segmental_ned(
                tuple(s.symbol for s in post_stem_f.slots),
                tuple(s.symbol for s in prev_stem_f.slots),
            )
            if (
                post_full_ned < _SAME_ETYMON_MIN_NED
                or post_stem_ned < _SAME_ETYMON_MIN_NED
                or not bool(event.details.get("retained_synonym", False))
            ):
                continue

        updated_lexicon[cid] = new_entry
        vert_min_t[recipient_branch_id] = max(
            vert_min_t.get(recipient_branch_id, 0.0), float(t_loan)
        )
        if is_same_etymon_doublet:
            shared_same_etymon_counter[0] += 1
        borrowed_by_branch.setdefault(recipient_branch_id, set()).add(cid)
        tracked_loan_ids = {
            prev_recip_etymon,
            donor_form.etymon_id,
            new_entry.citation_forms[0].etymon_id,
            meta.loan_event_id,
        }
        if donor_form.loan_event_id is not None:
            tracked_loan_ids.add(donor_form.loan_event_id)
        loan_history_map.setdefault(recipient_branch_id, {}).setdefault(cid, set()).update(
            tracked_loan_ids
        )
        if donor_bid is not None:
            loan_history_map.setdefault(donor_bid, {}).setdefault(cid, set()).update(
                {
                    donor_form.etymon_id,
                    new_entry.citation_forms[0].etymon_id,
                    meta.loan_event_id,
                }
            )
        loan_counts_map.setdefault(recipient_branch_id, {})[cid] = (
            loan_counts_map.get(recipient_branch_id, {}).get(cid, 0) + 1
        )
        live_min_t_bc[(recipient_branch_id, cid)] = max(
            live_min_t_bc.get((recipient_branch_id, cid), 0.0), float(t_loan)
        )
        if donor_bid is not None:
            live_min_t_bc[(donor_bid, cid)] = max(
                live_min_t_bc.get((donor_bid, cid), 0.0), float(t_loan)
            )

        # Multi-hop Wanderwoerter relay cascade (up to 2 hops on borrowable internal or external-substrate loans).
        if (
            b_concept >= 0.20
            and float(borrowing_config.wanderwort_relay_prob) > 0.0
        ):
            visited_branches: set[str] = (
                {donor_bid, recipient_branch_id}
                if donor_bid is not None
                else {recipient_branch_id}
            )
            orig_donor_parent_id = (
                geography.branch(donor_bid).parent_id if donor_bid is not None else None
            )
            curr_donor_bid = recipient_branch_id
            curr_donor_node_id = recipient_variety_id
            curr_donor_entry = new_entry
            curr_t = float(t_loan)
            chain_id = f"WW_{sanitize_id_fragment(meta.loan_event_id)}"
            chain_etymons: set[str] = {
                donor_form.etymon_id,
                meta.true_donor_etymon_id,
                meta.exported_cognateset_id,
                meta.loan_event_id,
                chain_id,
            }
            if donor_form.loan_event_id is not None:
                chain_etymons.add(donor_form.loan_event_id)
            chain_etymons.update(
                m.etymon_id
                for m in donor_form.morphs
                if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
            )
            hops_fired = 0

            for hop in (1, 2):
                p_relay = min(
                    0.65,
                    float(borrowing_config.wanderwort_relay_prob) * (0.5 + float(b_concept)),
                )
                if float(relay_rng.random()) >= p_relay:
                    break

                curr_geo = geography.branch(curr_donor_bid)
                curr_p = _safe_prestige_at(geography, curr_donor_bid, curr_t)
                relay_cands: list[tuple[str, float, float, float, Any]] = []
                for next_recip in sorted(active_ids):
                    if next_recip in visited_branches:
                        continue
                    if cid in borrowed_by_branch.get(next_recip, ()):
                        continue
                    if loan_counts_map.get(next_recip, {}).get(cid, 0) >= 2:
                        continue
                    if next_recip not in contemporaneous_lexicons:
                        continue
                    if cid not in contemporaneous_lexicons[next_recip]:
                        continue
                    next_geo = geography.branch(next_recip)
                    # Strict geographic contact gate (>= 0.08) for Wanderwort hops (blocks cross-ocean jumps!).
                    ok_geo_next, w_spatial_next = _is_geographically_reachable_pair(
                        geography, curr_donor_bid, next_recip, curr_t
                    )
                    if not ok_geo_next:
                        continue

                    next_existing_form = relayed_lexicon_updates.get(next_recip, {}).get(
                        cid, contemporaneous_lexicons[next_recip][cid]
                    ).citation_forms[0]
                    curr_donor_form = curr_donor_entry.citation_forms[0]

                    # Wanderwort anti-boomerang: block relaying back into any lineage/clade that
                    # already holds or previously held this root/stem etymon_id / loan_source_id / chain_id.
                    next_held_ids = {next_existing_form.etymon_id} | {
                        m.etymon_id
                        for m in next_existing_form.morphs
                        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
                    }
                    if next_existing_form.loan_event_id is not None:
                        next_held_ids.add(next_existing_form.loan_event_id)
                    if next_held_ids & chain_etymons:
                        continue
                    next_hist = loan_history_map.get(next_recip, {}).get(cid, set())
                    if next_hist & chain_etymons:
                        continue
                    if (
                        orig_donor_parent_id is not None
                        and next_geo.parent_id == orig_donor_parent_id
                        and next_existing_form.etymon_id == donor_form.etymon_id
                    ):
                        continue
                    if (
                        curr_donor_form.variety_id != next_existing_form.variety_id
                        and curr_donor_form.etymon_id == next_existing_form.etymon_id
                    ):
                        if (
                            shared_same_etymon_counter[0] >= max_same_etymon_loans_per_family
                            or _segmental_ned(
                                tuple(s.symbol for s in curr_donor_form.slots),
                                tuple(s.symbol for s in next_existing_form.slots),
                            )
                            < _SAME_ETYMON_MIN_NED
                        ):
                            continue

                    next_p = _safe_prestige_at(geography, next_recip, curr_t)
                    # Keep Wanderwort relays flowing along prestige gradients (avoid upward
                    # low -> high prestige relay hops when prestige asymmetry is active).
                    if alpha_prestige > 0.0 and next_p > curr_p:
                        continue
                    w_next = (w_spatial_next ** 3) * _pairwise_prestige_factor(
                        curr_p, next_p, alpha_prestige
                    )
                    if w_next <= 0.0:
                        continue
                    lo_next = max(
                        curr_t + 1e-6,
                        float(t_start_ky),
                        float(next_geo.t_start_ky),
                        float(vert_min_t[next_recip]) + 1e-6 if next_recip in vert_min_t else 0.0,
                        float(vert_min_t[curr_donor_bid]) + 1e-6
                        if curr_donor_bid in vert_min_t
                        else 0.0,
                        float(live_min_t_bc[(next_recip, cid)]) + 1e-6
                        if (next_recip, cid) in live_min_t_bc
                        else 0.0,
                        float(live_min_t_bc[(curr_donor_bid, cid)]) + 1e-6
                        if (curr_donor_bid, cid) in live_min_t_bc
                        else 0.0,
                    )
                    hi_next = min(
                        float(t_end_ky), float(next_geo.t_end_ky), float(curr_geo.t_end_ky)
                    )
                    if lo_next > hi_next - 1e-7:
                        continue
                    relay_cands.append((next_recip, w_next, lo_next, hi_next, next_geo))

                if not relay_cands:
                    break

                w_arr = np.asarray([c[1] for c in relay_cands], dtype=np.float64)
                w_arr /= float(np.sum(w_arr))
                chosen_next, _, lo_next, hi_next, next_geo = relay_cands[
                    int(relay_rng.choice(len(relay_cands), p=w_arr))
                ]
                t_next = lo_next + float(relay_rng.random()) * max(0.0, hi_next - lo_next)

                next_inv = (
                    peer_inventories_by_branch.get(chosen_next)
                    if peer_inventories_by_branch is not None
                    else None
                )
                next_cons = (
                    peer_consonants_by_branch[chosen_next]
                    if (
                        peer_consonants_by_branch is not None
                        and chosen_next in peer_consonants_by_branch
                    )
                    else (
                        getattr(next_inv, "consonants", recipient_consonants)
                        if next_inv is not None
                        else recipient_consonants
                    )
                )
                next_vows = (
                    peer_vowels_by_branch[chosen_next]
                    if (peer_vowels_by_branch is not None and chosen_next in peer_vowels_by_branch)
                    else (
                        getattr(next_inv, "vowels", recipient_vowels)
                        if next_inv is not None
                        else recipient_vowels
                    )
                )
                next_gram = (
                    peer_grammars_by_branch.get(chosen_next)
                    if peer_grammars_by_branch is not None
                    else recipient_grammar
                )
                next_tmpls = (
                    peer_paradigm_templates_by_branch.get(chosen_next)
                    if peer_paradigm_templates_by_branch is not None
                    else None
                )
                next_syl = (
                    peer_syllabify_fns_by_branch.get(chosen_next)
                    if peer_syllabify_fns_by_branch is not None
                    else syllabify_fn
                )
                next_entry_before = relayed_lexicon_updates.get(chosen_next, {}).get(
                    cid, contemporaneous_lexicons[chosen_next][cid]
                )
                next_step = live_peer_step.get(
                    chosen_next, max(step_cursor + 1, step_order_start + 1000)
                )
                live_peer_step[chosen_next] = next_step + 1
                hop_rng = np.random.default_rng(int(relay_rng.integers(0, 2**63 - 1)))

                relay_is_same_ety = (
                    curr_donor_entry.citation_forms[0].etymon_id
                    == next_entry_before.citation_forms[0].etymon_id
                )
                relay_entry, relay_meta, relay_edge, relay_event = execute_borrowing_event(
                    concept_id=cid,
                    donor_form=curr_donor_entry.citation_forms[0],
                    recipient_entry=next_entry_before,
                    recipient_variety_id=next_geo.child_id,
                    recipient_branch_id=chosen_next,
                    donor_branch_id=curr_donor_bid,
                    donor_node_id=curr_donor_node_id,
                    recipient_consonants=next_cons,
                    recipient_vowels=next_vows,
                    t_loan_ky=t_next,
                    total_depth_ky=total_depth,
                    step_order=next_step,
                    borrowing_config=borrowing_config,
                    is_external_substrate=False,
                    collapse_donor_morphs=collapse_donor_morphs,
                    recipient_paradigm_templates=next_tmpls,
                    keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
                    recipient_inventory=next_inv,
                    recipient_grammar=next_gram,
                    donor_prestige=_safe_prestige_at(geography, curr_donor_bid, t_next),
                    recipient_prestige=_safe_prestige_at(geography, chosen_next, t_next),
                    contact_factor=geography.normalized_contact_factor(chosen_next, t_next),
                    repair_preference=_default_branch_repair_preference(chosen_next),
                    rng=hop_rng,
                    wanderwort_chain_id=chain_id,
                    wanderwort_hop=hop,
                    syllabify_fn=next_syl,
                    retain_inherited_as_synonym=relay_is_same_ety,
                    preset=preset,
                    allowed_codas=allowed_codas,
                )
                relay_before_f = next_entry_before.citation_forms[0]
                relay_after_f = relay_entry.citation_forms[0]
                if relay_after_f.serialize_tokens() == relay_before_f.serialize_tokens():
                    break
                if relay_is_same_ety:
                    r_post_ned = _segmental_ned(
                        tuple(s.symbol for s in relay_after_f.slots),
                        tuple(s.symbol for s in relay_before_f.slots),
                    )
                    if r_post_ned < _SAME_ETYMON_MIN_NED or not bool(
                        relay_event.details.get("retained_synonym", False)
                    ):
                        break
                    shared_same_etymon_counter[0] += 1

                vert_min_t[chosen_next] = max(vert_min_t.get(chosen_next, 0.0), float(t_next))
                relayed_lexicon_updates.setdefault(chosen_next, {})[cid] = relay_entry
                borrowed_by_branch.setdefault(chosen_next, set()).add(cid)
                loan_history_map.setdefault(chosen_next, {}).setdefault(cid, set()).update(
                    {
                        next_entry_before.citation_forms[0].etymon_id,
                        curr_donor_entry.citation_forms[0].etymon_id,
                        relay_entry.citation_forms[0].etymon_id,
                        relay_meta.loan_event_id,
                        chain_id,
                    }
                    | chain_etymons
                )
                chain_etymons.update(
                    {relay_entry.citation_forms[0].etymon_id, relay_meta.loan_event_id}
                )
                loan_counts_map.setdefault(chosen_next, {})[cid] = (
                    loan_counts_map.get(chosen_next, {}).get(cid, 0) + 1
                )
                relayed_loan_records.append(relay_meta)
                relayed_edges.append(relay_edge)
                relayed_events.append(relay_event)

                live_min_t_bc[(chosen_next, cid)] = max(
                    live_min_t_bc.get((chosen_next, cid), 0.0), float(t_next)
                )
                live_min_t_bc[(curr_donor_bid, cid)] = max(
                    live_min_t_bc.get((curr_donor_bid, cid), 0.0), float(t_next)
                )
                visited_branches.add(chosen_next)
                curr_donor_bid = chosen_next
                curr_donor_node_id = next_geo.child_id
                curr_donor_entry = relay_entry
                curr_t = float(t_next)
                hops_fired += 1

            if hops_fired > 0:
                meta = meta.model_copy(
                    update={"wanderwort_chain_id": chain_id, "wanderwort_hop": 0}
                )
                edge_note = (
                    f"{edge.note}:wanderwort={chain_id}:hop=0"
                    if edge.note
                    else f"wanderwort={chain_id}:hop=0"
                )
                edge = edge.model_copy(update={"note": edge_note})
                updated_details = dict(event.details)
                updated_details["wanderwort_chain_id"] = chain_id
                updated_details["wanderwort_hop"] = 0
                event = event.model_copy(update={"details": updated_details})

        loan_records.append(meta)
        edges.append(edge)
        events.append(event)
        step_cursor += 1

    return BorrowingResult(
        recipient_lexicon=updated_lexicon,
        loan_records=tuple(loan_records),
        edges=tuple(edges),
        events=tuple(events),
        relayed_lexicon_updates=relayed_lexicon_updates,
        relayed_loan_records=tuple(relayed_loan_records),
        relayed_edges=tuple(relayed_edges),
        relayed_events=tuple(relayed_events),
    )


__all__ = [
    "EXTERNAL_SUBSTRATE_NODE_ID",
    "BorrowingResult",
    "LoanCognacyMetadata",
    "assign_loan_cognacy_metadata",
    "compute_expected_borrowing_rates_per_ky",
    "execute_borrowing_event",
    "nativize_segment",
    "repair_borrowed_stem_phonotactics",
    "sample_branch_borrowing_baseline",
    "simulate_time_slice_borrowing",
]
