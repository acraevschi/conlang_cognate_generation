"""Unified tone/tonogenesis/tonoexodus CTMC, tone domains, deterministic sandhi, and Goldsmith REDOCK.

Implements:
- **Live lexical tone preconditions & CTMC hazards:** ``LexicalTonePreconditions``,
  ``compute_lexical_tone_preconditions``, and ``compute_prosody_ctmc_hazards`` gating
  de novo coda tonogenesis, de novo onset registrogenesis, secondary register splits,
  contour drift, tone-box mergers, and tonoexodus on actual lexicon syllable loads.
- **Domain-aware tone licensing & affix policies:** ``enforce_tone_domain_invariants``,
  ``resolve_affix_tone``, and ``classify_syllable_role`` supporting ``ToneDomain``
  (``NONE``, ``WORD_CULMINATIVE``, ``WORD_MELODY``, ``SYLLABLE_PRIVATIVE``,
  ``OMNISYLLABIC_CONTOUR``), ``AffixTonePolicy`` (``TONELESS``, ``STEM_SPREAD``,
  ``DEFAULT_LOW``, ``POLAR``), and toneless reduced ``Cə-`` minor presyllables.
- **100% deterministic intra-word tonal phonotactics:** ``apply_intraword_tone_constraints``
  enforcing (1) checked-syllable (``D``) licensing and Ru-sheng opening, (2) minor
  presyllable neutrality and affix tone resolution, (3) ``WORD_CULMINATIVE`` ``<= 1 H``
  guard, Meeussen's Rule, and directional right/left-dominant sandhi, and (4) durational
  contour-crowding simplification (``CVV > CVR > CVO > CV``).
- **Diachronic prosody operators with lossless Derivation DAG edges:**
  ``apply_coda_tonogenesis``, ``apply_onset_registrogenesis``, ``apply_tone_contour_drift``,
  ``apply_tone_merger``, ``apply_tonoexodus``, and bounded ``resolve_floating_tones_on_deletion``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Final, Literal

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ToneLevel,
    apply_feature_delta,
    canonicalize_bipa_token,
    chao_tone_distance,
    format_chao_tone,
    get_feature_vector,
    is_chao_tone_token,
    is_disallowed_exotic_synthesis,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.syllable import (
    StressSystem,
    SyllabificationGrammar,
    absorb_fused_vowelless_toned_coda_remnants,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    DerivedSyllable,
    EdgeTag,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)

# Canonical default H/M/L targets and Chao contours for 3-stage Haudricourt-Gedney categories.
DEFAULT_STAGE1_TARGETS: Final[dict[str, tuple[ToneLevel, ...]]] = {
    "A": ("M",),
    "B": ("M", "H"),
    "C": ("M", "L"),
    "D": ("H",),
}

DEFAULT_STAGE1_CHAO: Final[dict[str, str]] = {
    "A": "³³",
    "B": "³⁵",
    "C": "³¹",
    "D": "⁴⁴",
}

DEFAULT_STAGE2_TARGETS: Final[dict[str, tuple[ToneLevel, ...]]] = {
    "A1": ("H",),
    "A2": ("L", "M"),
    "B1": ("M", "H"),
    "B2": ("L", "H"),
    "C1": ("H", "L"),
    "C2": ("M", "L"),
    "D1": ("H",),
    "D2": ("L",),
    "E1": ("H", "M"),
    "E2": ("L",),
    "F1": ("H",),
    "F2": ("L", "H"),
    "G1": ("M",),
    "G2": ("L",),
    "K1": ("H", "L"),
    "K2": ("L", "M"),
    "H1": ("H",),
    "H2": ("M", "H"),
    "L1": ("M", "L"),
    "L2": ("L",),
    "R1": ("H",),
    "R2": ("L",),
}

DEFAULT_STAGE2_CHAO: Final[dict[str, str]] = {
    "A1": "⁵⁵",
    "A2": "²¹",
    "B1": "³⁵",
    "B2": "¹³",
    "C1": "⁵¹",
    "C2": "³¹",
    "D1": "⁴⁴",
    "D2": "²²",
    "E1": "⁵³",
    "E2": "¹¹",
    "F1": "⁴⁵",
    "F2": "²⁴",
    "G1": "³³",
    "G2": "¹²",
    "K1": "⁴²",
    "K2": "²³",
    "H1": "⁵⁵",
    "H2": "³⁵",
    "L1": "³¹",
    "L2": "²¹",
    "R1": "⁵⁵",
    "R2": "²¹",
}

_SINGLE_DIGIT_CHAO_TONES: Final[tuple[str, ...]] = ("⁵", "⁴", "³", "²", "¹")
_LARYNGEAL_CODA_SEGMENTS: Final[frozenset[str]] = frozenset({"ʔ", "h", "ɦ"})
_REDUCED_MINOR_VOWELS: Final[frozenset[str]] = frozenset({"ə", "ɨ"})
_AFFIX_MORPH_ROLES: Final[frozenset[MorphRole]] = frozenset(
    {MorphRole.PREFIX, MorphRole.SUFFIX, MorphRole.INFIX}
)
_STRESS_REANALYSIS_CHOICES: Final[tuple[Literal["penultimate", "initial", "final"], ...]] = (
    "penultimate",
    "initial",
    "final",
)
_STRESS_REANALYSIS_PROBS: Final[tuple[float, ...]] = (0.55, 0.30, 0.15)
_STANDALONE_STRESS_TRANSITIONS: Final[
    dict[StressSystem, tuple[tuple[StressSystem, ...], tuple[float, ...]]]
] = {
    "lexical": (("initial", "penultimate", "weight_sensitive", "final"), (0.35, 0.35, 0.20, 0.10)),
    "weight_sensitive": (("penultimate", "initial", "final"), (0.45, 0.35, 0.20)),
    "penultimate": (("initial", "final", "weight_sensitive"), (0.45, 0.30, 0.25)),
    "initial": (("penultimate", "weight_sensitive", "final"), (0.50, 0.30, 0.20)),
    "final": (("penultimate", "weight_sensitive", "initial"), (0.50, 0.30, 0.20)),
    "none": (("penultimate", "initial", "weight_sensitive", "final"), (0.40, 0.30, 0.20, 0.10)),
}


@dataclass(frozen=True, slots=True)
class LexicalTonePreconditions:
    """Live lexical phonological load metrics gating unified CTMC prosody transitions."""

    total_syllables: int
    f_lar_coda: float
    n_lar_stems: int
    g_coda: float
    f_vcd_ons: float
    n_vcd_stems: int
    g_ons: float
    mean_root_syllables: float
    h_near: float
    p_comp: float


@dataclass(frozen=True, slots=True)
class TonogenesisResult:
    """Outcome of a lexicon-wide tonogenesis, registrogenesis, drift, merger, or tonoexodus step."""

    stage: Literal[
        "coda_tonogenesis",
        "onset_registrogenesis",
        "contour_drift",
        "tone_merger",
        "tonoexodus",
    ]
    forms: tuple[WordForm, ...]
    inventory: PhonemeInventory
    edges: tuple[DerivationEdge, ...]
    affected_form_count: int
    details: dict[str, str | int | float | bool | None] = field(default_factory=dict)


def chao_to_targets(chao: str, *, max_targets: int = 3) -> tuple[ToneLevel, ...]:
    """Convert a superscript Chao pitch string (e.g. ``'³⁵'``, ``'²¹⁴'``) to H/M/L targets."""
    levels = parse_chao_tone(chao)
    raw: list[ToneLevel] = []
    for lvl in levels:
        if lvl >= 4:
            raw.append("H")
        elif lvl <= 2:
            raw.append("L")
        else:
            raw.append("M")
    return normalize_tone_targets(tuple(raw), max_targets=max_targets)


def _canonical_level_chao(level: int | ToneLevel, *, max_targets: int) -> str:
    """Format a level pitch as canonical 2-digit Chao ('⁵⁵', '³³', '¹¹') whenever max_targets >= 2."""
    if isinstance(level, str):
        lvl = {"H": 5, "M": 3, "L": 1}[level]
    else:
        lvl = int(level)
    return format_chao_tone((lvl,)) if max_targets == 1 else format_chao_tone((lvl, lvl))


def _ensure_canonical_chao(chao: str, *, max_targets: int) -> str:
    """Upgrade any 1-digit Chao token to canonical 2-digit level notation when max_targets >= 2."""
    if max_targets >= 2 and len(chao) == 1 and is_chao_tone_token(chao):
        return chao + chao
    return chao


def _targets_for_category(
    category: str,
    tone_map: Mapping[str, str],
    *,
    max_targets: int,
) -> tuple[ToneLevel, ...]:
    """Derive normalized H/M/L targets for ``category`` consistent with ``tone_map``."""
    if category in DEFAULT_STAGE1_TARGETS and category not in tone_map:
        return normalize_tone_targets(DEFAULT_STAGE1_TARGETS[category], max_targets=max_targets)
    if category in DEFAULT_STAGE2_TARGETS and category not in tone_map:
        return normalize_tone_targets(DEFAULT_STAGE2_TARGETS[category], max_targets=max_targets)
    chao = tone_map.get(category)
    if chao is not None and is_chao_tone_token(chao):
        return chao_to_targets(chao, max_targets=max_targets)
    if category in DEFAULT_STAGE1_TARGETS:
        return normalize_tone_targets(DEFAULT_STAGE1_TARGETS[category], max_targets=max_targets)
    if category in DEFAULT_STAGE2_TARGETS:
        return normalize_tone_targets(DEFAULT_STAGE2_TARGETS[category], max_targets=max_targets)
    return ("M",)


# ---------------------------------------------------------------------------
# Live Lexical Tone Preconditions & Unified CTMC Hazards
# ---------------------------------------------------------------------------


def compute_lexical_tone_preconditions(
    forms: Sequence[WordForm],
    grammar: SyllabificationGrammar | None = None,
    *,
    prosody_cfg: ProsodyToneConfig | None = None,
) -> LexicalTonePreconditions:
    """Compute live lexical laryngeal-coda, voiced-onset, and compression/homophony loads."""
    if not forms:
        return LexicalTonePreconditions(
            total_syllables=0,
            f_lar_coda=0.0,
            n_lar_stems=0,
            g_coda=0.0,
            f_vcd_ons=0.0,
            n_vcd_stems=0,
            g_ons=0.0,
            mean_root_syllables=0.0,
            h_near=0.0,
            p_comp=0.0,
        )

    stress_sys = prosody_cfg.stress_system if prosody_cfg is not None else "none"
    min_lar = prosody_cfg.min_laryngeal_coda_load if prosody_cfg is not None else 0.012
    min_vcd = prosody_cfg.min_voiced_obstruent_onset_load if prosody_cfg is not None else 0.03

    # Deduplicate multi-cell paradigms to one representative stem per lexeme when multiple cells exist.
    distinct_cells = {f.cell_id for f in forms}
    use_lexeme_key = len(distinct_cells) > 1

    total_syllables = 0
    lar_coda_syls = 0
    vcd_ons_syls = 0
    lar_stem_keys: set[object] = set()
    vcd_stem_keys: set[object] = set()
    root_syl_counts: list[int] = []

    unique_root_neutral_map: dict[tuple[str, ...], tuple[str, ...]] = {}

    for idx, form in enumerate(forms):
        syl_form = (
            form
            if form.syllables
            else syllabify_word(form, grammar=grammar, stress_system=stress_sys)
        )
        slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syl_form.slots}
        morph_role_by_id: dict[str, MorphRole] = {m.morph_id: m.role for m in syl_form.morphs}
        stem_key: object = (form.concept_id, form.etymon_id) if use_lexeme_key else (form.form_id, idx)

        form_has_lar = False
        form_has_vcd = False
        form_root_syls = 0
        coda_slot_ids_all: set[str] = set()
        onset_slot_ids_all: set[str] = set()

        for syl in syl_form.syllables:
            total_syllables += 1
            nuc_morph_id = slot_by_id[syl.nucleus_slot_ids[0]].morph_id
            if morph_role_by_id.get(nuc_morph_id) is MorphRole.ROOT:
                form_root_syls += 1

            if syl.coda_slot_ids:
                coda_slot_ids_all.update(syl.coda_slot_ids)
                final_coda_sym = canonicalize_bipa_token(slot_by_id[syl.coda_slot_ids[-1]].symbol)
                if final_coda_sym in _LARYNGEAL_CODA_SEGMENTS:
                    lar_coda_syls += 1
                    form_has_lar = True

            if syl.onset_slot_ids:
                onset_slot_ids_all.add(syl.onset_slot_ids[0])
                ons_sym = slot_by_id[syl.onset_slot_ids[0]].symbol
                ons_fv = get_feature_vector(ons_sym)
                if (
                    ons_fv["sonorant"] == "-"
                    and ons_fv["voice"] == "+"
                    and not _is_implosive_segment(ons_sym)
                ):
                    vcd_ons_syls += 1
                    form_has_vcd = True

        if form_root_syls == 0:
            form_root_syls = len(syl_form.syllables)
        root_syl_counts.append(form_root_syls)

        if form_has_lar:
            lar_stem_keys.add(stem_key)
        if form_has_vcd:
            vcd_stem_keys.add(stem_key)

        # Extract root slots for near-homophony (h_near) evaluation under laryngeal + voicing loss.
        root_slots = [
            s for s in syl_form.slots if morph_role_by_id.get(s.morph_id) is MorphRole.ROOT
        ]
        if not root_slots:
            root_slots = list(syl_form.slots)
        orig_root = tuple(canonicalize_bipa_token(s.symbol) for s in root_slots)
        if orig_root not in unique_root_neutral_map:
            neut: list[str] = []
            for s in root_slots:
                sym = canonicalize_bipa_token(s.symbol)
                if s.slot_id in coda_slot_ids_all and sym in _LARYNGEAL_CODA_SEGMENTS:
                    continue
                if s.slot_id in onset_slot_ids_all:
                    fv = get_feature_vector(sym)
                    if fv["sonorant"] == "-" and fv["voice"] == "+" and not _is_implosive_segment(sym):
                        dev = devoice_obstruent_for_registrogenesis(sym, aspirate_devoiced=False)
                        neut.append(dev if dev is not None else sym)
                        continue
                neut.append(sym)
            unique_root_neutral_map[orig_root] = tuple(neut)

    f_lar_coda = lar_coda_syls / total_syllables if total_syllables > 0 else 0.0
    f_vcd_ons = vcd_ons_syls / total_syllables if total_syllables > 0 else 0.0
    n_lar_stems = len(lar_stem_keys)
    n_vcd_stems = len(vcd_stem_keys)

    if f_lar_coda < min_lar or n_lar_stems < 2:
        g_coda = 0.0
    else:
        g_coda = float(min(2.0, max(0.0, (f_lar_coda - min_lar) / 0.045)))

    if f_vcd_ons < min_vcd or n_vcd_stems < 3:
        g_ons = 0.0
    else:
        g_ons = float(min(1.8, max(0.0, (f_vcd_ons - min_vcd) / 0.09)))

    mean_root_syllables = (
        float(sum(root_syl_counts) / len(root_syl_counts)) if root_syl_counts else 0.0
    )

    n_unique_roots = len(unique_root_neutral_map)
    if n_unique_roots >= 2:
        neut_counts = Counter(unique_root_neutral_map.values())
        collisions = sum(cnt - 1 for cnt in neut_counts.values() if cnt > 1)
        h_near = float(min(1.0, collisions / n_unique_roots))
    else:
        h_near = 0.0

    exponent = max(-60.0, min(60.0, (mean_root_syllables - 1.95) / 0.35))
    sigmoid = 1.0 / (1.0 + math.exp(exponent))
    p_comp = float(sigmoid * (0.60 + 1.40 * min(1.0, h_near / 0.08)))

    return LexicalTonePreconditions(
        total_syllables=total_syllables,
        f_lar_coda=float(f_lar_coda),
        n_lar_stems=n_lar_stems,
        g_coda=g_coda,
        f_vcd_ons=float(f_vcd_ons),
        n_vcd_stems=n_vcd_stems,
        g_ons=g_ons,
        mean_root_syllables=mean_root_syllables,
        h_near=h_near,
        p_comp=p_comp,
    )


def select_coda_tonogenesis_target_regime(
    preconditions: LexicalTonePreconditions,
    prosody_cfg: ProsodyToneConfig,
) -> ToneRegime:
    """Return ``COMPLEX`` if short-word compression is high and stress is ``'none'``, else ``SIMPLE``."""
    if preconditions.p_comp >= 0.42 and prosody_cfg.stress_system == "none":
        return ToneRegime.COMPLEX
    return ToneRegime.SIMPLE


def compute_prosody_ctmc_hazards(
    inventory: PhonemeInventory,
    preconditions: LexicalTonePreconditions,
    prosody_cfg: ProsodyToneConfig,
    *,
    r_phon: float = 1.0,
    tonal_neighbor_fraction: float = 0.0,
    has_neighbors: bool = False,
) -> dict[str, float]:
    """Compute instantaneous per-ky CTMC transition hazards for all 7 prosodic event channels."""
    hazards: dict[str, float] = {
        "coda_tonogenesis": 0.0,
        "denovo_registrogenesis": 0.0,
        "secondary_split": 0.0,
        "tone_drift": 0.0,
        "tone_merger": 0.0,
        "tonoexodus": 0.0,
        "direct_tone_collapse": 0.0,
    }

    rate = max(0.0, float(r_phon))
    if rate == 0.0:
        return hazards

    p_comp = preconditions.p_comp
    g_coda = preconditions.g_coda
    g_ons = preconditions.g_ons
    is_unstressed = prosody_cfg.stress_system == "none"
    m_stress = 1.35 if is_unstressed else 0.55

    if has_neighbors:
        rho_tonal = min(1.0, max(0.0, float(tonal_neighbor_fraction)))
        rho_atonal = 1.0 - rho_tonal
        alpha_areal = float(prosody_cfg.areal_tone_coupling_strength)
        m_contact_gain = 1.0 + alpha_areal * 0.8 * rho_tonal
        m_contact_loss = 1.0 + alpha_areal * 0.6 * rho_atonal
    else:
        m_contact_gain = 1.0
        m_contact_loss = 1.0

    regime = inventory.tone_regime if inventory.is_tonal else ToneRegime.ATONAL
    n_tones = len(inventory.tone_categories) or len(inventory.tone_realization_map)

    if regime is ToneRegime.ATONAL:
        # Calibrated de novo base multipliers matching live Lexibank phonotactic coda/onset densities
        # so atonal-root open families evolve de novo tone ~15-18% over 4 ky while keeping WALS 13A stationary.
        hazards["coda_tonogenesis"] = (
            4.0
            * float(prosody_cfg.base_coda_tonogenesis_rate_per_ky)
            * g_coda
            * (0.20 + 0.80 * p_comp)
            * m_stress
            * m_contact_gain
            * rate
        )
        hazards["denovo_registrogenesis"] = (
            1.6
            * float(prosody_cfg.base_denovo_registrogenesis_rate_per_ky)
            * g_ons
            * (0.15 + 0.85 * p_comp)
            * (1.0 if is_unstressed else 0.60)
            * m_contact_gain
            * rate
        )
    elif regime is ToneRegime.SIMPLE:
        # 0.8 * 0.075 == 0.060 per spec §3.2C for S1 -> S2 secondary split.
        s1_split_base = 0.8 * float(prosody_cfg.base_secondary_split_rate_per_ky)
        hazards["secondary_split"] = s1_split_base * g_ons * (0.35 + 0.65 * p_comp) * rate
        loss_comp = min(1.35, max(0.35, 1.35 - 0.65 * p_comp))
        hazards["tonoexodus"] = (
            float(prosody_cfg.base_tonoexodus_rate_per_ky)
            * loss_comp
            * m_contact_loss
            * rate
        )
    else:
        # ToneRegime.COMPLEX (S2)
        if n_tones <= 4:
            # 1.2 * 0.075 == 0.090 per spec §3.2C for S2 -> S2 Gedney register split.
            s2_split_base = 1.2 * float(prosody_cfg.base_secondary_split_rate_per_ky)
            hazards["secondary_split"] = s2_split_base * g_ons * rate
        elif n_tones <= 6:
            # Partial subset register split (e.g. A -> A1/A2 up to 6-8 categories) in Sinosphere/COMPLEX.
            s2_split_base = 0.6 * float(prosody_cfg.base_secondary_split_rate_per_ky)
            hazards["secondary_split"] = s2_split_base * g_ons * rate
        hazards["tone_drift"] = float(prosody_cfg.base_tone_drift_rate_per_ky) * rate
        if n_tones >= 3:
            hazards["tone_merger"] = (
                float(prosody_cfg.base_tone_merger_rate_per_ky) * ((n_tones - 1) / 3.0) * rate
            )
        collapse_comp = min(1.25, max(0.25, 1.25 - 0.65 * p_comp))
        hazards["direct_tone_collapse"] = (
            float(prosody_cfg.base_direct_tone_collapse_rate_per_ky)
            * collapse_comp
            * m_contact_loss
            * rate
        )

    return hazards


# ---------------------------------------------------------------------------
# Syllable Classification, Checked Licensing & Duration Helpers
# ---------------------------------------------------------------------------


def _group_syllables_by_compound_domain(form: WordForm) -> list[list[DerivedSyllable]]:
    """Partition ``form.syllables`` into ``+``-delimited prosodic-word domains."""
    if not form.syllables:
        return []
    slot_pos = {s.slot_id: idx for idx, s in enumerate(form.slots)}
    compound_cuts = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
    if not compound_cuts:
        return [list(form.syllables)]

    domain_of_pos: dict[int, int] = {}
    cur_dom = 0
    for idx in range(len(form.slots)):
        domain_of_pos[idx] = cur_dom
        if idx in compound_cuts:
            cur_dom += 1

    grouped: dict[int, list[DerivedSyllable]] = {}
    for syl in form.syllables:
        dom = domain_of_pos.get(slot_pos[syl.nucleus_slot_ids[0]], 0)
        grouped.setdefault(dom, []).append(syl)
    return [grouped[dom] for dom in sorted(grouped)]


def is_checked_syllable(
    syl: DerivedSyllable,
    slot_by_id: Mapping[str, SegSlot],
) -> bool:
    """Return True iff ``syl`` ends in an oral obstruent stop or glottal stop ``ʔ``."""
    if not syl.coda_slot_ids:
        return False
    last_sym = canonicalize_bipa_token(slot_by_id[syl.coda_slot_ids[-1]].symbol)
    if last_sym == "ʔ":
        return True
    fv = get_feature_vector(last_sym)
    return fv["sonorant"] == "-" and fv["continuant"] == "-"


def is_reduced_minor_presyllable(
    syl: DerivedSyllable,
    domain_len: int,
    syl_pos: int,
    slot_by_id: Mapping[str, SegSlot],
    prosody_cfg: ProsodyToneConfig,
) -> bool:
    """Return True iff ``syl`` is an unstressed open reduced minor ``Cə-`` presyllable."""
    if not prosody_cfg.keep_reduced_presyllables_toneless:
        return False
    if domain_len < 2 or syl_pos >= domain_len - 1:
        return False
    if syl.stressed or syl.coda_slot_ids:
        return False
    nuc_sym = canonicalize_bipa_token(slot_by_id[syl.nucleus_slot_ids[0]].symbol)
    if nuc_sym not in _REDUCED_MINOR_VOWELS:
        return False
    return get_feature_vector(nuc_sym)["long"] == "-"


def _overt_affix_morph_ids(form: WordForm) -> frozenset[str]:
    """Return ``morph_id``s of overt, non-lexicalized affixes separated by an overt ``'-'`` seam."""
    if not form.boundaries:
        return frozenset()
    left_mids_dash: set[str] = set()
    right_mids_dash: set[str] = set()
    any_touch_dash: set[str] = set()
    for b in form.boundaries:
        if b.symbol == "-":
            left_mids_dash.add(b.left_morph_id)
            right_mids_dash.add(b.right_morph_id)
            any_touch_dash.add(b.left_morph_id)
            any_touch_dash.add(b.right_morph_id)
    if not any_touch_dash:
        return frozenset()
    out: set[str] = set()
    for m in form.morphs:
        if m.lexicalized or m.role not in _AFFIX_MORPH_ROLES:
            continue
        if m.role is MorphRole.PREFIX:
            if m.morph_id in left_mids_dash:
                out.add(m.morph_id)
        elif m.role is MorphRole.SUFFIX:
            if m.morph_id in right_mids_dash:
                out.add(m.morph_id)
        elif m.morph_id in any_touch_dash:
            out.add(m.morph_id)
    return frozenset(out)


def is_overt_nonlexicalized_affix_morph(form: WordForm, morph_id: str) -> bool:
    """Return True iff ``morph_id`` is an overt, non-lexicalized affix separated by ``'-'``.

    Fused affixes (``morph.lexicalized=True``) and affixes lacking an overt stem-facing
    ``'-'`` ``BoundarySlot`` (``left_morph_id == morph_id`` for prefixes, ``right_morph_id ==
    morph_id`` for suffixes, either side for infixes) return ``False`` so they behave
    identically to stem morphemes across tonogenesis, registrogenesis, tone docking, and sandhi.
    Roots and ``MorphRole.COMPOUND_STEM`` always return ``False``.
    """
    return morph_id in _overt_affix_morph_ids(form)


def classify_syllable_role(
    form: WordForm,
    syl: DerivedSyllable,
    domain_len: int,
    syl_pos: int,
    prosody_cfg: ProsodyToneConfig,
) -> tuple[MorphRole, bool, bool, bool]:
    """Return ``(morph_role, is_affix_syllable, is_reduced_minor_presyllable, is_checked)``."""
    slot_by_id = {s.slot_id: s for s in form.slots}
    morph_role_by_id = {m.morph_id: m.role for m in form.morphs}
    nuc_slot = slot_by_id[syl.nucleus_slot_ids[0]]
    role = morph_role_by_id.get(nuc_slot.morph_id, MorphRole.ROOT)
    is_affix = is_overt_nonlexicalized_affix_morph(form, nuc_slot.morph_id)
    is_minor = is_reduced_minor_presyllable(syl, domain_len, syl_pos, slot_by_id, prosody_cfg)
    checked = is_checked_syllable(syl, slot_by_id)
    return role, is_affix, is_minor, checked


def local_max_targets_for_syllable(
    syl: DerivedSyllable,
    domain_len: int,
    syl_pos: int,
    slot_by_id: Mapping[str, SegSlot],
) -> int:
    """Durational contour-licensing ceiling (``CVV > CVR > CVO > CV``): 1, 2, or 3 targets."""
    if is_checked_syllable(syl, slot_by_id):
        return 1
    nuc_fv = get_feature_vector(slot_by_id[syl.nucleus_slot_ids[0]].symbol)
    if syl_pos == domain_len - 1 or syl.stressed or nuc_fv["long"] == "+":
        return 3
    return 2


# ---------------------------------------------------------------------------
# Deterministic Affix Tone Policy & Intra-Word Tonal Phonotactics (Zero RNG)
# ---------------------------------------------------------------------------


def _is_checked_tone_category_name(cat: str | None) -> bool:
    """Return True iff ``cat`` denotes a checked/entering tone category (``D``, ``D1``, ``D2``, ...)."""
    if not cat:
        return False
    return cat == "D" or (cat.startswith("D") and len(cat) >= 2 and cat[1:].isdigit())


def _allow_contour_on_checked(prosody_cfg: ProsodyToneConfig) -> bool:
    """Return True iff checked syllables are allowed to bear contour tones (Iter-13 1.3)."""
    return not bool(
        prosody_cfg.enforce_checked_syllable_licensing
        or prosody_cfg.enforce_contour_crowding_simplification
    )


def _derive_post_split_checked_metadata(
    tone_map: Mapping[str, str],
    inventory: PhonemeInventory | None,
    *,
    target_regime: ToneRegime | None = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Derive ``(checked_tone_categories, checked_opening_map)`` after a register split (Iter-13 1.2).

    Preserves unsplit checked categories (e.g. ``"D"`` surviving via ``preserved_map`` alongside
    split ``A1..C2``) and remaps their ``checked_opening_map`` target ``t`` cleanly to ``t``
    (if still in ``tone_map``), else ``f"{t}1"`` (if in ``tone_map``), else the first smooth
    category in ``tone_map``.
    """
    if target_regime is ToneRegime.SIMPLE or not tone_map:
        return (), {}
    inv_checked = (
        set(inventory.checked_tone_categories) if inventory is not None else set()
    )
    checked_cats = tuple(
        c for c in tone_map if c in inv_checked or _is_checked_tone_category_name(c)
    )
    if not checked_cats:
        return (), {}
    checked_set = set(checked_cats)
    smooth_cats = [c for c in tone_map if c not in checked_set]
    first_smooth = smooth_cats[0] if smooth_cats else next(iter(tone_map))
    inv_open_map = (
        inventory.checked_opening_map if inventory is not None else {}
    )
    checked_map: dict[str, str] = {}
    for chk_cat in checked_cats:
        if chk_cat == "D1":
            checked_map[chk_cat] = (
                "B1"
                if ("B1" in tone_map and "B1" not in checked_set)
                else (
                    "A1"
                    if ("A1" in tone_map and "A1" not in checked_set)
                    else first_smooth
                )
            )
        elif chk_cat == "D2":
            checked_map[chk_cat] = (
                "C2"
                if ("C2" in tone_map and "C2" not in checked_set)
                else (
                    "A2"
                    if ("A2" in tone_map and "A2" not in checked_set)
                    else first_smooth
                )
            )
        else:
            orig_t = inv_open_map.get(chk_cat)
            if orig_t and orig_t in tone_map and orig_t not in checked_set:
                checked_map[chk_cat] = orig_t
            elif (
                orig_t
                and f"{orig_t}1" in tone_map
                and f"{orig_t}1" not in checked_set
            ):
                checked_map[chk_cat] = f"{orig_t}1"
            elif chk_cat == "D" and "A" in tone_map and "A" not in checked_set:
                checked_map[chk_cat] = "A"
            elif chk_cat == "D" and "A1" in tone_map and "A1" not in checked_set:
                checked_map[chk_cat] = "A1"
            else:
                checked_map[chk_cat] = first_smooth
    return checked_cats, checked_map


def _mean_chao_pitch(chao: str) -> float:
    lvls = parse_chao_tone(chao)
    return sum(lvls) / float(len(lvls))


def _is_implosive_segment(symbol: str) -> bool:
    """Return True iff ``symbol`` is a voiced glottalic implosive (``ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ``, etc.)."""
    fv = get_feature_vector(symbol)
    return (
        fv["syllabic"] == "-"
        and fv["airstream"] == "+"
        and fv["voice"] == "+"
        and fv["constricted_glottis"] == "+"
    )


def devoice_obstruent_for_registrogenesis(
    symbol: str,
    *,
    aspirate_devoiced: bool = False,
) -> str | None:
    """Compute the exact onset-devoiced output for ``REGISTROGENESIS_ONSET``.

    - Implosives (``ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ``) pattern with Series 1 (high register) and
      return ``None`` (never devoiced to ejectives ``pʼ, tʼ, ...``).
    - Prenasalized voiced obstruents (``ᵐb, ⁿd, ᵑg``) NEVER aspirate (never ``ⁿd > ⁿtʰ``).
    - Stops & affricates aspirate when ``aspirate_devoiced=True``; fricatives (including
      retroflex ``ʐ > ʂ`` and velar ``ɣ > x``) devoice without aspiration.
    """
    canon = canonicalize_bipa_token(symbol)
    fv = get_feature_vector(canon)
    if fv["syllabic"] != "-" or fv["sonorant"] != "-" or fv["voice"] != "+":
        return None
    if _is_implosive_segment(canon):
        return None

    dev: str | None = None
    if fv["nasal"] == "+":
        # Prenasalized obstruent: devoice cleanly without synthesizing ⁿtʰ / ᵐpʰ / ᵑkʰ.
        dev = apply_feature_delta(canon, {"voice": "-"}, allow_nearest_fallback=False)
        if dev is None:
            dev = apply_feature_delta(canon, {"voice": "-", "nasal": "-"}, allow_nearest_fallback=False)
    elif aspirate_devoiced and fv["continuant"] == "-":
        dev = apply_feature_delta(
            canon, {"voice": "-", "spread_glottis": "+"}, allow_nearest_fallback=False
        )
        if dev is None:
            dev = apply_feature_delta(canon, {"voice": "-"}, allow_nearest_fallback=False)
    else:
        dev = apply_feature_delta(canon, {"voice": "-"}, allow_nearest_fallback=False)

    if dev is None:
        dev = apply_feature_delta(canon, {"voice": "-"}, allow_nearest_fallback=True)
    if dev is None or dev == canon:
        return None
    if is_disallowed_exotic_synthesis(canon, dev):
        return None
    fv_d = get_feature_vector(dev)
    if fv_d["airstream"] == "+" and fv_d["voice"] == "-":
        return None
    return dev


def build_registrogenesis_onset_mapping(
    consonants: Iterable[str],
    *,
    aspirate_devoiced: bool = False,
) -> dict[str, str]:
    """Return the deterministic sorted onset-devoicing map across active voiced obstruents."""
    mapping: dict[str, str] = {}
    for raw in sorted({canonicalize_bipa_token(c) for c in consonants}):
        if not raw or is_chao_tone_token(raw):
            continue
        try:
            dev = devoice_obstruent_for_registrogenesis(raw, aspirate_devoiced=aspirate_devoiced)
        except (KeyError, ValueError):
            continue
        if dev is not None and dev != raw:
            mapping[raw] = dev
    return mapping


_SYMBOLIC_TONE_CHAO_FALLBACK: Final[dict[str, str]] = {
    "H": "⁵⁵",
    "M": "³³",
    "L": "¹¹",
    "HL": "⁵¹",
    "LH": "¹⁵",
    "H1": "⁵⁵",
    "H2": "³⁵",
    "L1": "³¹",
    "L2": "²¹",
    "A": "³³",
    "B": "³⁵",
    "C": "³¹",
    "D": "⁴⁴",
    "D1": "⁴⁴",
    "D2": "²²",
}


def snap_tone_to_active_inventory(
    contour_or_cat: str | None,
    *,
    is_checked_syllable: bool = False,
    tone_realization_map: Mapping[str, str],
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] | None = None,
    preferred_category: str | None = None,
) -> tuple[str, str] | None:
    """Resolve any tone category or Chao contour strictly onto ``tone_realization_map``.

    Guarantees:
    - Returned ``(tone_category, surface_chao)`` ALWAYS satisfies
      ``tone_realization_map[tone_category] == surface_chao`` (or ``None`` when
      unaccented in a privative ``H/Ø`` system or when ``tone_realization_map`` is empty).
    - In checked-tone systems (``D``/``D1``/``D2`` alongside smooth ``A/B/C`` categories),
      checked syllables strictly select from checked ``D*`` categories and smooth syllables
      strictly select from non-``D*`` smooth categories.
    """
    if not tone_realization_map:
        return None
    valid_map: dict[str, str] = {
        cat: chao
        for cat, chao in tone_realization_map.items()
        if cat and not cat.upper().startswith("REDOCKED") and is_chao_tone_token(chao)
    }
    if not valid_map:
        return None

    # Privative H/Ø systems (e.g. {"H": "⁵⁵"}): low/unaccented syllables carry NO ToneSlot.
    is_privative_h = (
        (
            is_true_privative_zero_tone_system(tone_domain, valid_map)
            or tone_domain is ToneDomain.WORD_CULMINATIVE
        )
        and set(valid_map) == {"H"}
    )
    if is_privative_h:
        h_chao = valid_map["H"]
        if contour_or_cat is None:
            return None
        if contour_or_cat == "H" or contour_or_cat == h_chao:
            return ("H", h_chao)
        if is_chao_tone_token(contour_or_cat):
            return ("H", h_chao) if _mean_chao_pitch(contour_or_cat) >= 3.5 else None
        if contour_or_cat in ("H1", "H2"):
            return ("H", h_chao)
        return None

    if checked_tone_categories is not None:
        checked_set = {c for c in checked_tone_categories if c in valid_map}
    else:
        checked_set = {c for c in valid_map if _is_checked_tone_category_name(c)}

    smooth_keys = [c for c in valid_map if c not in checked_set]
    checked_keys = [c for c in valid_map if c in checked_set]
    has_partition = bool(checked_keys) and bool(smooth_keys)

    if has_partition:
        eligible_keys = checked_keys if is_checked_syllable else smooth_keys
    else:
        eligible_keys = list(valid_map)
    eligible_set = set(eligible_keys)

    # Exact eligible category match.
    if contour_or_cat is not None and contour_or_cat in eligible_set:
        return (contour_or_cat, valid_map[contour_or_cat])

    # Extract register suffix hint ('1' high vs '2' low) from category labels like 'D1', 'A2'.
    reg_hint: str | None = None
    if (
        contour_or_cat is not None
        and not is_chao_tone_token(contour_or_cat)
        and len(contour_or_cat) >= 2
        and contour_or_cat[-1] in ("1", "2")
    ):
        reg_hint = contour_or_cat[-1]

    # When redistributing an explicit checked category onto a smooth syllable with an explicit
    # preferred opening target (e.g. checked_opening_map['D'] == 'A'), honor it directly.
    if (
        contour_or_cat is not None
        and contour_or_cat in checked_set
        and not is_checked_syllable
        and preferred_category is not None
        and preferred_category in eligible_set
    ):
        return (preferred_category, valid_map[preferred_category])

    # Determine target Chao contour for perceptual nearest-category matching.
    if contour_or_cat is None:
        if preferred_category is not None and preferred_category in eligible_set:
            return (preferred_category, valid_map[preferred_category])
        if is_checked_syllable and checked_keys:
            for pref_c in ("D", "D1", "D2"):
                if pref_c in eligible_set:
                    return (pref_c, valid_map[pref_c])
            c0 = sorted(eligible_keys)[0]
            return (c0, valid_map[c0])
        for pref_s in ("A", "A1", "A2", "R1"):
            if pref_s in eligible_set:
                return (pref_s, valid_map[pref_s])
        target_chao = "³³"
    elif contour_or_cat in valid_map:
        target_chao = valid_map[contour_or_cat]
    elif is_chao_tone_token(contour_or_cat):
        exact_matches = [c for c in eligible_keys if valid_map[c] == contour_or_cat]
        if exact_matches:
            if preferred_category is not None and preferred_category in exact_matches:
                return (preferred_category, valid_map[preferred_category])
            if reg_hint is not None:
                reg_exact = [c for c in exact_matches if len(c) >= 2 and c[-1] == reg_hint]
                if reg_exact:
                    c0 = sorted(reg_exact)[0]
                    return (c0, valid_map[c0])
            c0 = sorted(exact_matches)[0]
            return (c0, valid_map[c0])
        target_chao = contour_or_cat
    else:
        target_chao = _SYMBOLIC_TONE_CHAO_FALLBACK.get(contour_or_cat, "³³")

    tgt_lvls = _chao_levels_2digit(target_chao) or (3, 3)
    scored: list[tuple[float, float, str]] = []
    for cat in eligible_keys:
        cand_chao = valid_map[cat]
        cand_lvls = _chao_levels_2digit(cand_chao) or (3, 3)
        dist_main = chao_tone_distance(target_chao, cand_chao)
        dist_ep = _chao_pitch_endpoint_distance(tgt_lvls, cand_lvls)
        reg_pen = 0.0
        if reg_hint is not None and any(len(c) >= 2 and c[-1] == reg_hint for c in eligible_keys):
            if not (len(cat) >= 2 and cat[-1] == reg_hint):
                reg_pen = 0.25
        pref_adj = -0.05 if (preferred_category is not None and cat == preferred_category) else 0.0
        scored.append((dist_main + reg_pen + pref_adj, dist_ep, cat))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    best_cat = scored[0][2]
    return (best_cat, valid_map[best_cat])


def reconcile_checked_tones_on_form(
    form: WordForm,
    *,
    tone_realization_map: Mapping[str, str],
    checked_tone_categories: Sequence[str] | None = None,
    checked_opening_map: Mapping[str, str] | None = None,
    tone_domain: ToneDomain | None = None,
    max_targets: int = 3,
) -> WordForm:
    """Enforce closed-inventory & checked-vs-smooth tone parity across all syllables of ``form``.

    Handles:
    - Entering-tone redistribution when coda loss/substitution opens a checked syllable
      (``D*`` -> nearest smooth ``A*/B*/C*`` in ``tone_realization_map``).
    - Checked-tone reassignment when apocope/syncope closes a smooth syllable with an
      oral/glottal stop coda (smooth -> nearest ``D*`` in ``tone_realization_map``).
    - Stripping undeclared low slots in ``SYLLABLE_PRIVATIVE`` ``{"H": "⁵⁵"}`` systems.
    """
    if not form.tones or not tone_realization_map or not form.syllables:
        return form
    valid_map = {
        k: v
        for k, v in tone_realization_map.items()
        if k and not k.upper().startswith("REDOCKED") and is_chao_tone_token(v)
    }
    if not valid_map:
        return form

    if checked_tone_categories is not None:
        checked_set = {c for c in checked_tone_categories if c in valid_map}
    else:
        checked_set = {c for c in valid_map if _is_checked_tone_category_name(c)}
    smooth_keys = [c for c in valid_map if c not in checked_set]
    has_partition = bool(checked_set) and bool(smooth_keys)

    slot_by_id = {s.slot_id: s for s in form.slots}
    checked_by_nuc: dict[str, bool] = {}
    for syl in form.syllables:
        if syl.nucleus_slot_ids:
            checked_by_nuc[syl.nucleus_slot_ids[0]] = is_checked_syllable(syl, slot_by_id)

    open_map = checked_opening_map or {}
    new_tones: list[ToneAuto] = []
    changed = False

    for tone in form.tones:
        nuc_id = tone.docked_nucleus_slot_id
        if nuc_id is None or nuc_id not in checked_by_nuc:
            new_tones.append(tone)
            continue
        syl_checked = checked_by_nuc[nuc_id]
        cat_ok = (
            tone.tone_category is not None
            and tone.tone_category in valid_map
            and tone.surface_chao == valid_map[tone.tone_category]
        )
        part_ok = (not has_partition) or (
            tone.tone_category is not None and ((tone.tone_category in checked_set) == syl_checked)
        )
        if cat_ok and part_ok:
            new_tones.append(tone)
            continue

        pref = (
            open_map.get(tone.tone_category)
            if (tone.tone_category in checked_set and not syl_checked)
            else None
        )
        query = (
            tone.tone_category
            if (tone.tone_category is not None and tone.tone_category in valid_map)
            else (tone.surface_chao or tone.tone_category)
        )
        snapped = snap_tone_to_active_inventory(
            query,
            is_checked_syllable=syl_checked,
            tone_realization_map=valid_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
            preferred_category=pref,
        )
        if snapped is None:
            changed = True
            continue
        new_cat, new_chao = snapped
        new_targets = chao_to_targets(new_chao, max_targets=max_targets)
        if (
            tone.tone_category != new_cat
            or tone.surface_chao != new_chao
            or tone.targets != new_targets
        ):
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
        else:
            new_tones.append(tone)

    if not changed:
        return form
    tone_id_by_nuc = {
        t.docked_nucleus_slot_id: t.tone_id
        for t in new_tones
        if t.docked_nucleus_slot_id is not None
    }
    updated_syls = tuple(
        syl.model_copy(
            update={
                "tone_id": (
                    tone_id_by_nuc.get(syl.nucleus_slot_ids[0])
                    if syl.nucleus_slot_ids
                    else None
                )
            }
        )
        for syl in form.syllables
    )
    return form.model_copy(update={"tones": tuple(new_tones), "syllables": updated_syls})


def _lowest_level_category_and_chao(
    inventory: PhonemeInventory,
    max_targets: int,
    *,
    is_checked: bool = False,
) -> tuple[str, str]:
    """Pick the lowest-pitch eligible declared category strictly from ``inventory.tone_realization_map``."""
    tmap = inventory.tone_realization_map
    checked_set = set(inventory.checked_tone_categories) | {
        c for c in tmap if _is_checked_tone_category_name(c)
    }
    smooth_keys = [c for c in tmap if c not in checked_set and is_chao_tone_token(tmap[c])]
    checked_keys = [c for c in tmap if c in checked_set and is_chao_tone_token(tmap[c])]
    has_part = bool(smooth_keys) and bool(checked_keys)
    pool_keys = checked_keys if (has_part and is_checked) else (smooth_keys if has_part else list(tmap))

    candidates: list[tuple[float, int, str, str]] = []
    for cat in pool_keys:
        chao = tmap.get(cat, "")
        if not is_chao_tone_token(chao) or len(chao) > max_targets:
            continue
        lvls = parse_chao_tone(chao)
        is_nonlevel = 0 if len(set(lvls)) == 1 else 1
        mean_pitch = sum(lvls) / len(lvls)
        candidates.append((mean_pitch + 0.5 * is_nonlevel, len(lvls), cat, chao))
    if not candidates:
        for cat in pool_keys:
            chao = tmap.get(cat, "")
            if is_chao_tone_token(chao):
                lvls = parse_chao_tone(chao)
                candidates.append((sum(lvls) / len(lvls), len(lvls), cat, chao))
    if candidates:
        candidates.sort()
        _, _, cat, chao = candidates[0]
        return cat, chao
    return "L", _canonical_level_chao("L", max_targets=max_targets)


def _match_level_category(
    inventory: PhonemeInventory,
    level: ToneLevel,
) -> str:
    """Find an inventory category matching ``level`` (``'H'``/``'M'``/``'L'``), else return ``level``."""
    if level in inventory.tone_realization_map:
        return level
    checked_set = set(inventory.checked_tone_categories)
    for cat, chao in inventory.tone_realization_map.items():
        if cat in checked_set or not is_chao_tone_token(chao):
            continue
        tgts = chao_to_targets(chao, max_targets=3)
        if tgts == (level,):
            return cat
    return level


def resolve_affix_tone(
    stem_form: WordForm,
    affix_role: MorphRole,
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    *,
    grammar: SyllabificationGrammar | None = None,
    is_checked: bool = False,
) -> tuple[str, str] | None:
    """Deterministically resolve ``(tone_category, surface_chao)`` for an affix attached to ``stem_form``.

    Returns ``None`` for atonal lineages, ``ToneDomain.WORD_CULMINATIVE``, and
    ``AffixTonePolicy.TONELESS``. Strictly returns entries from ``inventory.tone_realization_map``
    when declared (never fabricating raw out-of-inventory Chao literals). Never invokes RNG.
    """
    if (
        not inventory.is_tonal
        or inventory.tone_regime is ToneRegime.ATONAL
        or inventory.tone_domain is ToneDomain.NONE
        or inventory.tone_domain is ToneDomain.WORD_CULMINATIVE
    ):
        return None

    policy = inventory.affix_tone_policy
    if policy is AffixTonePolicy.TONELESS:
        return None

    syl_stem = (
        stem_form
        if stem_form.syllables
        else syllabify_word(stem_form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    )
    tone_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syl_stem.tones
        if t.docked_nucleus_slot_id is not None
    }
    slot_by_id = {s.slot_id: s for s in syl_stem.slots}
    overt_affix_mids = _overt_affix_morph_ids(syl_stem)

    root_toned: list[ToneAuto] = []
    any_toned: list[ToneAuto] = []
    for syl in syl_stem.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        tone = tone_by_nuc.get(nuc_id)
        if tone is None:
            continue
        any_toned.append(tone)
        if slot_by_id[nuc_id].morph_id not in overt_affix_mids:
            root_toned.append(tone)

    toned_seq = root_toned if root_toned else any_toned
    if not toned_seq:
        return None

    max_t = int(prosody_cfg.max_targets_per_tbu)
    if policy is AffixTonePolicy.DEFAULT_LOW:
        if inventory.tone_realization_map:
            if _is_privative_simple_system(inventory):
                return None
            return _lowest_level_category_and_chao(inventory, max_t, is_checked=is_checked)
        return _lowest_level_category_and_chao(inventory, max_t, is_checked=is_checked)

    adj_tone = toned_seq[0] if affix_role is MorphRole.PREFIX else toned_seq[-1]
    edge_target: ToneLevel = adj_tone.targets[0] if affix_role is MorphRole.PREFIX else adj_tone.targets[-1]
    desired_target: ToneLevel = (
        edge_target if policy is AffixTonePolicy.STEM_SPREAD else ("L" if edge_target == "H" else "H")
    )
    desired_chao = _canonical_level_chao(desired_target, max_targets=max_t)
    if inventory.tone_realization_map:
        return snap_tone_to_active_inventory(
            desired_chao,
            is_checked_syllable=is_checked,
            tone_realization_map=inventory.tone_realization_map,
            tone_domain=inventory.tone_domain,
            checked_tone_categories=inventory.checked_tone_categories,
        )
    cat = _match_level_category(inventory, desired_target)
    return cat, desired_chao


def _right_dominant_dissimilate(
    chao: str,
    levels: tuple[int, ...],
    inventory: PhonemeInventory,
    max_targets: int,
    *,
    is_checked: bool = False,
    min_chao_digits: int = 2,
    current_category: str | None = None,
) -> tuple[str | None, str]:
    """Deterministically dissimilate the left contour of an identical non-level pair.

    Strictly selects a distinct declared category from ``inventory.tone_realization_map``
    (respecting checked vs smooth licensing) so tone sandhi NEVER fabricates raw out-of-inventory
    Chao literals. If no distinct valid declared category exists, returns ``(current_category, chao)``
    unchanged.
    """
    tmap = inventory.tone_realization_map
    if not tmap:
        return current_category, chao

    checked_set = set(inventory.checked_tone_categories) | {
        c for c in tmap if _is_checked_tone_category_name(c)
    }
    smooth_keys = [c for c in tmap if c not in checked_set and is_chao_tone_token(tmap[c])]
    checked_keys = [c for c in tmap if c in checked_set and is_chao_tone_token(tmap[c])]
    has_part = bool(smooth_keys) and bool(checked_keys)
    pool_keys = checked_keys if (has_part and is_checked) else (smooth_keys if has_part else list(tmap))

    # Compute the idealized phonetic dissimilation target contour to rank declared categories.
    if is_checked:
        ideal_chao = _canonical_level_chao(levels[0], max_targets=max(max_targets, min_chao_digits))
    elif len(levels) == 3 and levels[1] < levels[0] and levels[1] < levels[2]:
        ideal_chao = "³⁵" if max_targets >= 2 else "⁵"
    elif levels[0] > levels[-1]:
        if levels[0] >= 5:
            ideal_chao = "⁵⁵" if max_targets >= 2 else "⁵"
        elif levels[0] == 3:
            ideal_chao = "³³" if max_targets >= 2 else "³"
        elif levels[0] <= 2:
            ideal_chao = "²⁴" if max_targets >= 2 else "³"
        else:
            ideal_chao = format_chao_tone((levels[0], levels[0])) if max_targets >= 2 else format_chao_tone((levels[0],))
    elif levels[0] < levels[-1]:
        if levels[0] <= 1:
            ideal_chao = "¹¹" if max_targets >= 2 else "¹"
        elif chao == "³⁵":
            ideal_chao = "³³" if max_targets >= 2 else "³"
        else:
            ideal_chao = format_chao_tone((levels[0], levels[0])) if max_targets >= 2 else format_chao_tone((levels[0],))
    else:
        ideal_chao = _canonical_level_chao(levels[0], max_targets=max(max_targets, min_chao_digits))

    slope = levels[-1] - levels[0]
    scored: list[tuple[int, int, float, str, str]] = []
    for cat in sorted(pool_keys):
        cand = tmap.get(cat, "")
        if not is_chao_tone_token(cand):
            continue
        if cand == chao or (current_category is not None and cat == current_category):
            continue
        c_lvls = parse_chao_tone(cand)
        fits_cap = 0 if (len(cand) <= max(max_targets, min_chao_digits) and len(chao_to_targets(cand, max_targets=3)) <= max_targets) else 1
        c_slope = c_lvls[-1] - c_lvls[0]
        is_level = len(set(c_lvls)) == 1
        opposite_slope = (slope > 0 and c_slope < 0) or (slope < 0 and c_slope > 0)
        shape_rank = 0 if (is_level or opposite_slope) else 1
        dist_ideal = chao_tone_distance(ideal_chao, cand)
        scored.append((fits_cap, shape_rank, dist_ideal, cat, cand))

    if scored:
        scored.sort()
        _, _, _, best_cat, best_chao = scored[0]
        return best_cat, best_chao

    # No distinct valid declared category exists in tone_realization_map -> leave unchanged.
    return current_category, chao


def is_true_privative_zero_tone_system(
    domain: ToneDomain | None,
    tone_map: Mapping[str, str] | None,
) -> bool:
    """Return True iff ``domain`` is ``SYLLABLE_PRIVATIVE`` with <= 1 non-empty overt tone contour.

    Iter-7 SP1 canonical guard: reserves zero-tone privative behavior (``H`` vs ``Ø``) strictly
    for genuine 1-overt-contour systems (e.g. ``{"H": "⁵⁵"}`` or ``{"H": "́", "L": ""}``), never
    equipollent 2-overt-contour systems such as ``{"H": "⁵⁵", "L": "¹¹"}``.
    """
    if domain is not ToneDomain.SYLLABLE_PRIVATIVE:
        return False
    return sum(1 for v in (tone_map or {}).values() if str(v).strip()) <= 1


def is_equipollent_syllable_tone_system(
    domain: ToneDomain | None,
    tone_map: Mapping[str, str] | None,
) -> bool:
    """Return True iff every non-reduced lexical syllable carries an overt declared tone contour.

    True for ``ToneDomain.OMNISYLLABIC_CONTOUR``, and defensively also when a caller passes
    ``ToneDomain.SYLLABLE_PRIVATIVE`` alongside ``>= 2`` overt non-empty contours.
    """
    if domain is ToneDomain.OMNISYLLABIC_CONTOUR:
        return True
    if domain is ToneDomain.SYLLABLE_PRIVATIVE:
        return not is_true_privative_zero_tone_system(domain, tone_map)
    return False


def _is_privative_simple_system(inventory: PhonemeInventory) -> bool:
    """Return True if ``inventory`` is a privative H/Ø system rather than equipollent H/L."""
    if inventory.tone_realization_map:
        overt_count = sum(1 for v in inventory.tone_realization_map.values() if str(v).strip())
        if overt_count > 1:
            return False
    if inventory.tone_domain is ToneDomain.WORD_CULMINATIVE:
        return True
    if is_true_privative_zero_tone_system(inventory.tone_domain, inventory.tone_realization_map):
        return True
    if len(inventory.tone_categories) <= 1:
        return True
    return False


def _is_high_for_meeussen(tone: ToneAuto, inventory: PhonemeInventory) -> bool:
    """Return True if ``tone`` counts as an ``H`` trigger for Meeussen's Rule."""
    if tone.targets == ("H",):
        return True
    if inventory.tone_regime is ToneRegime.SIMPLE and tone.targets and tone.targets[0] == "H":
        return True
    return False


def _allocate_tone_id(nuc_id: str, used_ids: set[str]) -> str:
    tid = f"t_{nuc_id}"
    suffix = 1
    while tid in used_ids:
        tid = f"t_{nuc_id}_{suffix}"
        suffix += 1
    used_ids.add(tid)
    return tid


def apply_intraword_tone_constraints(
    form: WordForm,
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    *,
    grammar: SyllabificationGrammar | None = None,
    emit_edges: bool = False,
    branch_id: str = "branch",
    event_id: str = "ev_sandhi",
    source_form_id: str | None = None,
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
    _already_syllabified: bool = False,
) -> tuple[WordForm, tuple[DerivationEdge, ...]]:
    """Pure, 100% deterministic, strictly idempotent 4-pass intra-word tonal phonotactics & sandhi resolver.

    Executes per ``+``-delimited prosodic-word domain (zero RNG calls):
    - Pass 1: Checked-syllable (``D``) licensing & Ru-sheng opening on stop-coda deletion.
    - Pass 2: Minor ``Cə-`` presyllable neutrality & ``AffixTonePolicy`` resolution.
    - Pass 3: Positional durational contour-crowding simplification (``CVV > CVR > CVO > CV``).
    - Pass 4: ``WORD_CULMINATIVE`` ``<= 1 H`` guard, Meeussen's Rule, & directional sandhi.
    """
    src_fid = source_form_id or form.form_id
    tgt_fid = target_form_id or form.form_id

    if (
        not inventory.is_tonal
        or inventory.tone_regime is ToneRegime.ATONAL
        or inventory.tone_domain is ToneDomain.NONE
    ):
        if not form.tones:
            return form, ()
        del_edges: list[DerivationEdge] = []
        if emit_edges:
            for offset, old_t in enumerate(form.tones):
                del_edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_e{edge_counter_start + offset:04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.DEL,
                        source_form_id=src_fid,
                        target_form_id=tgt_fid,
                        source_tone_ids=(old_t.tone_id,),
                        target_tone_ids=(),
                        note="tone stripped on atonal lineage",
                    )
                )
        cleared = form.model_copy(update={"tones": ()})
        cleared = syllabify_word(cleared, grammar=grammar, stress_system=prosody_cfg.stress_system)
        return cleared, tuple(del_edges)

    syllabified = (
        form
        if (_already_syllabified and form.syllables)
        else syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    )
    if not syllabified.syllables:
        return syllabified, ()

    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syllabified.slots}
    morph_role_by_id: dict[str, MorphRole] = {m.morph_id: m.role for m in syllabified.morphs}
    overt_affix_mids: frozenset[str] = _overt_affix_morph_ids(syllabified)
    max_t = int(prosody_cfg.max_targets_per_tbu)

    orig_tone_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    unattached_tones = [t for t in syllabified.tones if t.docked_nucleus_slot_id is None]
    tone_by_nuc: dict[str, ToneAuto] = dict(orig_tone_by_nuc)
    unattached_ids: set[str] = {t.tone_id for t in unattached_tones}

    tmap = inventory.tone_realization_map
    checked_cats = set(inventory.checked_tone_categories)
    if (
        not checked_cats
        and inventory.tone_regime is ToneRegime.COMPLEX
        and not inventory.checked_opening_map
        and len(tmap) >= 3
    ):
        checked_cats = {c for c in tmap if _is_checked_tone_category_name(c)}
    smooth_cats = [c for c in inventory.tone_categories if c not in checked_cats]
    if not smooth_cats:
        smooth_cats = [c for c in tmap if c not in checked_cats]
    has_checked_partition = bool(checked_cats & set(tmap)) and bool(
        [c for c in tmap if c not in checked_cats and is_chao_tone_token(tmap[c])]
    )
    fallback_smooth_cat = smooth_cats[0] if smooth_cats else (
        next(iter(tmap), "A")
    )

    domains = _group_syllables_by_compound_domain(syllabified)

    for dom_syls in domains:
        domain_len = len(dom_syls)
        dom_nucs = [syl.nucleus_slot_ids[0] for syl in dom_syls]

        # Run up to 3 bounded iterations per domain to guarantee exact mathematical idempotence
        # even under interacting AffixTonePolicy (STEM_SPREAD/POLAR) + directional Meeussen sandhi.
        for _fp_iter in range(3):
            dom_before = tuple(tone_by_nuc.get(nid) for nid in dom_nucs)

            # --- Pass 1: Closed-Inventory, Privative Hygiene, Checked (D) Licensing & Ru-Sheng Opening ---
            for syl in dom_syls:
                nuc_id = syl.nucleus_slot_ids[0]
                tone = tone_by_nuc.get(nuc_id)
                if tone is None:
                    continue
                checked = is_checked_syllable(syl, slot_by_id)

                if tmap:
                    # 1a. Strict privative H/Ø hygiene: strip accidental None / '¹¹' tones.
                    if _is_privative_simple_system(inventory) and set(tmap) == {"H"}:
                        snapped_p = snap_tone_to_active_inventory(
                            tone.tone_category if tone.tone_category in tmap else (tone.surface_chao or tone.tone_category),
                            is_checked_syllable=checked,
                            tone_realization_map=tmap,
                            tone_domain=inventory.tone_domain,
                            checked_tone_categories=inventory.checked_tone_categories,
                        )
                        if snapped_p is None:
                            tone_by_nuc.pop(nuc_id, None)
                            continue
                        p_cat, p_chao = snapped_p
                        p_tgts = chao_to_targets(p_chao, max_targets=max_t)
                        if tone.tone_category != p_cat or tone.surface_chao != p_chao or tone.targets != p_tgts:
                            tone = tone.model_copy(
                                update={"tone_category": p_cat, "surface_chao": p_chao, "targets": p_tgts}
                            )
                            tone_by_nuc[nuc_id] = tone
                        continue

                    # 1b. Checked-vs-smooth partition & closed-inventory enforcement.
                    cat_in_map = (
                        tone.tone_category is not None
                        and tone.tone_category in tmap
                        and tone.surface_chao == tmap[tone.tone_category]
                    )
                    part_ok = (
                        (not prosody_cfg.enforce_checked_syllable_licensing)
                        or (not has_checked_partition)
                        or (tone.tone_category is not None and ((tone.tone_category in checked_cats) == checked))
                    )
                    if not cat_in_map or not part_ok:
                        pref_open = (
                            inventory.checked_opening_map.get(tone.tone_category, fallback_smooth_cat)
                            if (tone.tone_category in checked_cats and not checked)
                            else None
                        )
                        query_tok = (
                            tone.tone_category
                            if (tone.tone_category is not None and tone.tone_category in tmap)
                            else (tone.surface_chao or tone.tone_category)
                        )
                        snapped_c = snap_tone_to_active_inventory(
                            query_tok,
                            is_checked_syllable=checked,
                            tone_realization_map=tmap,
                            tone_domain=inventory.tone_domain,
                            checked_tone_categories=inventory.checked_tone_categories,
                            preferred_category=pref_open,
                        )
                        if snapped_c is None:
                            tone_by_nuc.pop(nuc_id, None)
                            continue
                        s_cat, s_chao = snapped_c
                        s_tgts = chao_to_targets(s_chao, max_targets=max_t)
                        tone = tone.model_copy(
                            update={"tone_category": s_cat, "surface_chao": s_chao, "targets": s_tgts}
                        )
                        tone_by_nuc[nuc_id] = tone

                    # 1c. Checked contour cap: never fabricate raw Chao outside tmap; snap to declared
                    #     short/level eligible tone only if one exists in tmap.
                    if (
                        prosody_cfg.enforce_checked_syllable_licensing
                        and checked
                        and tone.surface_chao is not None
                    ):
                        lvls = parse_chao_tone(tone.surface_chao)
                        span = max(lvls) - min(lvls)
                        if len(lvls) > 2 or span > 1:
                            elig_chk = [
                                c
                                for c in (checked_cats & set(tmap) if has_checked_partition else set(tmap))
                                if is_chao_tone_token(tmap[c])
                                and len(parse_chao_tone(tmap[c])) <= 2
                                and (max(parse_chao_tone(tmap[c])) - min(parse_chao_tone(tmap[c]))) <= 1
                            ]
                            if elig_chk:
                                ideal_c = _canonical_level_chao(lvls[0], max_targets=max_t)
                                best_c = min(
                                    elig_chk,
                                    key=lambda c: (chao_tone_distance(ideal_c, tmap[c]), c),
                                )
                                best_chao = tmap[best_c]
                                tone = tone.model_copy(
                                    update={
                                        "tone_category": best_c,
                                        "surface_chao": best_chao,
                                        "targets": chao_to_targets(best_chao, max_targets=min(max_t, 1 if len(set(parse_chao_tone(best_chao))) == 1 else 2)),
                                    }
                                )
                                tone_by_nuc[nuc_id] = tone
                elif prosody_cfg.enforce_checked_syllable_licensing:
                    # Legacy empty tone_realization_map path.
                    if checked and tone.surface_chao is not None:
                        lvls = parse_chao_tone(tone.surface_chao)
                        span = max(lvls) - min(lvls)
                        if len(lvls) > 2 or span > 1 or (max_t >= 2 and len(lvls) == 1):
                            if len(lvls) == 3 and abs(lvls[0] - lvls[1]) <= 1:
                                capped_lvls: tuple[int, ...] = (lvls[0], lvls[1])
                            else:
                                capped_lvls = (
                                    (lvls[0],) if max_t == 1 else (lvls[0], lvls[0])
                                )
                            new_chao = format_chao_tone(capped_lvls)
                            new_targets = chao_to_targets(
                                new_chao,
                                max_targets=min(max_t, 1 if len(set(capped_lvls)) == 1 else len(capped_lvls)),
                            )
                            tone_by_nuc[nuc_id] = tone.model_copy(
                                update={"surface_chao": new_chao, "targets": new_targets}
                            )

            # --- Pass 2: Minor Presyllable & Affix Tone Resolution ---
            # In equipollent OMNISYLLABIC_CONTOUR systems (e.g. Sinosphere and 2-overt-contour H/L),
            # every root/stem syllable retains its lexical tone (never strip tones from epenthesized/reduced Cə).
            is_equipollent_sys = is_equipollent_syllable_tone_system(
                inventory.tone_domain, inventory.tone_realization_map
            )
            if (
                prosody_cfg.keep_reduced_presyllables_toneless
                and not is_equipollent_sys
            ):
                for syl_pos, syl in enumerate(dom_syls):
                    if is_reduced_minor_presyllable(syl, domain_len, syl_pos, slot_by_id, prosody_cfg):
                        tone_by_nuc.pop(syl.nucleus_slot_ids[0], None)

            eff_affix_policy = (
                AffixTonePolicy.TONELESS
                if inventory.tone_domain is ToneDomain.WORD_CULMINATIVE
                else inventory.affix_tone_policy
            )

            for syl_pos, syl in enumerate(dom_syls):
                nuc_id = syl.nucleus_slot_ids[0]
                mid = slot_by_id[nuc_id].morph_id
                if mid not in overt_affix_mids:
                    continue
                role = morph_role_by_id.get(mid, MorphRole.ROOT)
                if (
                    not is_equipollent_sys
                    and is_reduced_minor_presyllable(syl, domain_len, syl_pos, slot_by_id, prosody_cfg)
                ):
                    tone_by_nuc.pop(nuc_id, None)
                    continue

                if eff_affix_policy is AffixTonePolicy.TONELESS:
                    tone_by_nuc.pop(nuc_id, None)
                    continue

                # Locate adjacent toned root/stem syllable within the same prosodic-word domain.
                adj_tone: ToneAuto | None = None
                if role is MorphRole.PREFIX:
                    for j in range(syl_pos + 1, domain_len):
                        cand_nuc = dom_syls[j].nucleus_slot_ids[0]
                        cand_mid = slot_by_id[cand_nuc].morph_id
                        if cand_mid not in overt_affix_mids and cand_nuc in tone_by_nuc:
                            adj_tone = tone_by_nuc[cand_nuc]
                            break
                elif role is MorphRole.SUFFIX:
                    for j in range(syl_pos - 1, -1, -1):
                        cand_nuc = dom_syls[j].nucleus_slot_ids[0]
                        cand_mid = slot_by_id[cand_nuc].morph_id
                        if cand_mid not in overt_affix_mids and cand_nuc in tone_by_nuc:
                            adj_tone = tone_by_nuc[cand_nuc]
                            break
                else:
                    # INFIX: search nearest root syllable left, then right.
                    for offset in range(1, domain_len):
                        for j in (syl_pos - offset, syl_pos + offset):
                            if 0 <= j < domain_len:
                                cand_nuc = dom_syls[j].nucleus_slot_ids[0]
                                cand_mid = slot_by_id[cand_nuc].morph_id
                                if cand_mid not in overt_affix_mids and cand_nuc in tone_by_nuc:
                                    adj_tone = tone_by_nuc[cand_nuc]
                                    break
                        if adj_tone is not None:
                            break

                if adj_tone is None:
                    continue

                aff_checked = is_checked_syllable(syl, slot_by_id)
                if eff_affix_policy is AffixTonePolicy.DEFAULT_LOW:
                    if tmap and _is_privative_simple_system(inventory) and set(tmap) == {"H"}:
                        tone_by_nuc.pop(nuc_id, None)
                        continue
                    aff_cat, aff_chao = _lowest_level_category_and_chao(
                        inventory, max_t, is_checked=aff_checked
                    )
                    aff_targets = chao_to_targets(aff_chao, max_targets=max_t)
                else:
                    edge_tgt: ToneLevel = (
                        adj_tone.targets[0] if role is MorphRole.PREFIX else adj_tone.targets[-1]
                    )
                    if eff_affix_policy is AffixTonePolicy.STEM_SPREAD:
                        tgt_lvl = edge_tgt
                    else:
                        tgt_lvl = "L" if edge_tgt == "H" else "H"
                    desired_chao = _canonical_level_chao(tgt_lvl, max_targets=max_t)
                    if tmap:
                        snapped_aff = snap_tone_to_active_inventory(
                            desired_chao,
                            is_checked_syllable=aff_checked,
                            tone_realization_map=tmap,
                            tone_domain=inventory.tone_domain,
                            checked_tone_categories=inventory.checked_tone_categories,
                        )
                        if snapped_aff is None:
                            tone_by_nuc.pop(nuc_id, None)
                            continue
                        aff_cat, aff_chao = snapped_aff
                        aff_targets = chao_to_targets(aff_chao, max_targets=max_t)
                    else:
                        aff_chao = desired_chao
                        aff_cat = _match_level_category(inventory, tgt_lvl)
                        aff_targets = (tgt_lvl,)

                existing_aff = tone_by_nuc.get(nuc_id)
                if existing_aff is not None:
                    tone_by_nuc[nuc_id] = existing_aff.model_copy(
                        update={
                            "tone_category": aff_cat,
                            "surface_chao": aff_chao,
                            "targets": aff_targets,
                        }
                    )
                else:
                    active_ids = {t.tone_id for t in tone_by_nuc.values()} | unattached_ids
                    tid = _allocate_tone_id(nuc_id, active_ids)
                    tone_by_nuc[nuc_id] = ToneAuto(
                        tone_id=tid,
                        targets=aff_targets,
                        docked_nucleus_slot_id=nuc_id,
                        surface_chao=aff_chao,
                        tone_category=aff_cat,
                    )

            # --- Pass 3: Positional Contour-Crowding Simplification (Closed-Inventory Safe) ---
            if prosody_cfg.enforce_contour_crowding_simplification:
                for syl_pos, syl in enumerate(dom_syls):
                    nuc_id = syl.nucleus_slot_ids[0]
                    tone = tone_by_nuc.get(nuc_id)
                    if tone is None or tone.surface_chao is None:
                        continue
                    local_cap = local_max_targets_for_syllable(syl, domain_len, syl_pos, slot_by_id)
                    eff_cap = min(max_t, local_cap)
                    lvls = parse_chao_tone(tone.surface_chao)
                    syl_checked = is_checked_syllable(syl, slot_by_id)

                    if tmap:
                        needs_crowd_fix = (
                            (len(lvls) == 3 and eff_cap <= 2)
                            or (len(lvls) >= 2 and eff_cap == 1 and abs(lvls[0] - lvls[-1]) >= 2)
                        )
                        if needs_crowd_fix:
                            elig_pool = (
                                [c for c in checked_cats if c in tmap and is_chao_tone_token(tmap[c])]
                                if (has_checked_partition and syl_checked)
                                else (
                                    [c for c in tmap if c not in checked_cats and is_chao_tone_token(tmap[c])]
                                    if has_checked_partition
                                    else [c for c in tmap if is_chao_tone_token(tmap[c])]
                                )
                            )
                            ideal_lvls: tuple[int, ...] = (
                                lvls[:2]
                                if (len(lvls) == 3 and eff_cap == 2)
                                else ((lvls[0],) if max_t == 1 else (lvls[0], lvls[0]))
                            )
                            ideal_chao = format_chao_tone(ideal_lvls)
                            simpler_cands: list[tuple[float, str, str]] = []
                            for cand_cat in sorted(elig_pool):
                                cand_chao = tmap[cand_cat]
                                c_lvls = parse_chao_tone(cand_chao)
                                if eff_cap == 2 and len(c_lvls) > 2:
                                    continue
                                if eff_cap == 1 and (len(c_lvls) > 2 or (max(c_lvls) - min(c_lvls)) > 1):
                                    continue
                                simpler_cands.append((chao_tone_distance(ideal_chao, cand_chao), cand_cat, cand_chao))
                            if simpler_cands:
                                simpler_cands.sort()
                                _, new_cat, new_chao = simpler_cands[0]
                                tone_by_nuc[nuc_id] = tone.model_copy(
                                    update={
                                        "tone_category": new_cat,
                                        "surface_chao": new_chao,
                                        "targets": chao_to_targets(new_chao, max_targets=eff_cap),
                                    }
                                )
                    else:
                        if len(lvls) == 3 and eff_cap <= 2:
                            new_lvls: tuple[int, ...] = lvls[:2]
                            if eff_cap == 1 and abs(new_lvls[0] - new_lvls[-1]) >= 2:
                                new_lvls = (
                                    (new_lvls[0],) if max_t == 1 else (new_lvls[0], new_lvls[0])
                                )
                            new_chao = format_chao_tone(new_lvls)
                            tone_by_nuc[nuc_id] = tone.model_copy(
                                update={
                                    "surface_chao": new_chao,
                                    "targets": chao_to_targets(new_chao, max_targets=eff_cap),
                                }
                            )
                        elif len(lvls) >= 2 and eff_cap == 1 and abs(lvls[0] - lvls[-1]) >= 2:
                            new_chao = _canonical_level_chao(lvls[0], max_targets=max_t)
                            tone_by_nuc[nuc_id] = tone.model_copy(
                                update={
                                    "surface_chao": new_chao,
                                    "targets": chao_to_targets(new_chao, max_targets=1),
                                }
                            )
                        elif max_t >= 2 and len(lvls) == 1:
                            new_chao = format_chao_tone((lvls[0], lvls[0]))
                            tone_by_nuc[nuc_id] = tone.model_copy(
                                update={
                                    "surface_chao": new_chao,
                                    "targets": chao_to_targets(new_chao, max_targets=eff_cap),
                                }
                            )

            # --- Pass 4: OCP, Meeussen's Rule & Dissimilatory Tone Sandhi (Closed-Inventory) ---
            if prosody_cfg.enforce_ocp_and_sandhi:
                # 4a. WORD_CULMINATIVE <= 1 H peak guard.
                if inventory.tone_domain is ToneDomain.WORD_CULMINATIVE:
                    h_syls = [
                        syl
                        for syl in dom_syls
                        if syl.nucleus_slot_ids[0] in tone_by_nuc
                        and (
                            "H" in tone_by_nuc[syl.nucleus_slot_ids[0]].targets
                            or tone_by_nuc[syl.nucleus_slot_ids[0]].tone_category == "H"
                        )
                    ]
                    if len(h_syls) > 1:
                        keeper = next((s for s in h_syls if s.stressed), h_syls[0])
                        keeper_nuc = keeper.nucleus_slot_ids[0]
                        for s in h_syls:
                            snuc = s.nucleus_slot_ids[0]
                            if snuc != keeper_nuc:
                                tone_by_nuc.pop(snuc, None)

                # 4b. Parameterized SandhiRegime.
                sandhi = inventory.sandhi_regime
                if sandhi is SandhiRegime.MEEUSSEN_LEFT:
                    privative = _is_privative_simple_system(inventory)
                    for i in range(domain_len - 1):
                        n_l = dom_syls[i].nucleus_slot_ids[0]
                        n_r = dom_syls[i + 1].nucleus_slot_ids[0]
                        t_l = tone_by_nuc.get(n_l)
                        t_r = tone_by_nuc.get(n_r)
                        if (
                            t_l is not None
                            and t_r is not None
                            and _is_high_for_meeussen(t_l, inventory)
                            and _is_high_for_meeussen(t_r, inventory)
                        ):
                            if privative:
                                tone_by_nuc.pop(n_r, None)
                            else:
                                r_chk = is_checked_syllable(dom_syls[i + 1], slot_by_id)
                                low_cat, low_chao = _lowest_level_category_and_chao(
                                    inventory, max_t, is_checked=r_chk
                                )
                                tone_by_nuc[n_r] = t_r.model_copy(
                                    update={
                                        "tone_category": low_cat,
                                        "surface_chao": low_chao,
                                        "targets": chao_to_targets(low_chao, max_targets=max_t),
                                    }
                                )

                elif sandhi is SandhiRegime.MEEUSSEN_RIGHT:
                    privative = _is_privative_simple_system(inventory)
                    for i in range(domain_len - 2, -1, -1):
                        n_l = dom_syls[i].nucleus_slot_ids[0]
                        n_r = dom_syls[i + 1].nucleus_slot_ids[0]
                        t_l = tone_by_nuc.get(n_l)
                        t_r = tone_by_nuc.get(n_r)
                        if (
                            t_l is not None
                            and t_r is not None
                            and _is_high_for_meeussen(t_l, inventory)
                            and _is_high_for_meeussen(t_r, inventory)
                        ):
                            if privative:
                                tone_by_nuc.pop(n_l, None)
                            else:
                                l_chk = is_checked_syllable(dom_syls[i], slot_by_id)
                                low_cat, low_chao = _lowest_level_category_and_chao(
                                    inventory, max_t, is_checked=l_chk
                                )
                                tone_by_nuc[n_l] = t_l.model_copy(
                                    update={
                                        "tone_category": low_cat,
                                        "surface_chao": low_chao,
                                        "targets": chao_to_targets(low_chao, max_targets=max_t),
                                    }
                                )

                elif sandhi is SandhiRegime.RIGHT_DOMINANT:
                    for i in range(domain_len - 2, -1, -1):
                        n_l = dom_syls[i].nucleus_slot_ids[0]
                        n_r = dom_syls[i + 1].nucleus_slot_ids[0]
                        t_l = tone_by_nuc.get(n_l)
                        t_r = tone_by_nuc.get(n_r)
                        if (
                            t_l is None
                            or t_r is None
                            or t_l.surface_chao is None
                            or t_r.surface_chao is None
                        ):
                            continue
                        if t_l.surface_chao == t_r.surface_chao:
                            lvls = parse_chao_tone(t_l.surface_chao)
                            if len(set(lvls)) >= 2:
                                if prosody_cfg.enforce_contour_crowding_simplification:
                                    eff_cap_l = min(
                                        max_t,
                                        local_max_targets_for_syllable(
                                            dom_syls[i], domain_len, i, slot_by_id
                                        ),
                                    )
                                else:
                                    eff_cap_l = max_t
                                checked_l = (
                                    prosody_cfg.enforce_checked_syllable_licensing
                                    and is_checked_syllable(dom_syls[i], slot_by_id)
                                )
                                new_cat, new_chao = _right_dominant_dissimilate(
                                    t_l.surface_chao,
                                    lvls,
                                    inventory,
                                    eff_cap_l,
                                    is_checked=checked_l,
                                    min_chao_digits=(1 if max_t == 1 else 2),
                                    current_category=t_l.tone_category,
                                )
                                if new_cat != t_l.tone_category or new_chao != t_l.surface_chao:
                                    tone_by_nuc[n_l] = t_l.model_copy(
                                        update={
                                            "tone_category": new_cat,
                                            "surface_chao": new_chao,
                                            "targets": chao_to_targets(new_chao, max_targets=max_t),
                                        }
                                    )

                elif sandhi is SandhiRegime.LEFT_DOMINANT and domain_len >= 2:
                    # Anchor on the first toned root/stem syllable in the domain (skipping
                    # toneless prefixes, Cə- minor presyllables, and policy-derived prefixes so
                    # AffixTonePolicy never overwrites the lexical stem or oscillates under POLAR);
                    # fall back to the first toned syllable if no toned non-affix syllable exists.
                    head_idx: int | None = None
                    first_toned_idx: int | None = None
                    for cand_idx in range(domain_len):
                        n_cand = dom_syls[cand_idx].nucleus_slot_ids[0]
                        t_cand = tone_by_nuc.get(n_cand)
                        if t_cand is not None and t_cand.surface_chao is not None:
                            if first_toned_idx is None:
                                first_toned_idx = cand_idx
                            if slot_by_id[n_cand].morph_id not in overt_affix_mids:
                                head_idx = cand_idx
                                break
                    if head_idx is None:
                        head_idx = first_toned_idx
                    if head_idx is not None and head_idx + 1 < domain_len:
                        t_head = tone_by_nuc[dom_syls[head_idx].nucleus_slot_ids[0]]
                        assert t_head.surface_chao is not None
                        lvls_head = parse_chao_tone(t_head.surface_chao)
                        # Preserve head syllable's citation contour; extend terminal pitch onto
                        # dom_syls[head_idx + 1] strictly via declared categories in tmap (preferring
                        # declared level categories matching checked-vs-smooth), and neutralize
                        # dom_syls[head_idx + 2:] to the lowest declared category in tmap.
                        n_next = dom_syls[head_idx + 1].nucleus_slot_ids[0]
                        if n_next in tone_by_nuc:
                            ideal_ext = _canonical_level_chao(lvls_head[-1], max_targets=max_t)
                            t_next = tone_by_nuc[n_next]
                            next_chk = is_checked_syllable(dom_syls[head_idx + 1], slot_by_id)
                            if tmap:
                                elig_next = (
                                    [c for c in checked_cats if c in tmap and is_chao_tone_token(tmap[c])]
                                    if (has_checked_partition and next_chk)
                                    else (
                                        [c for c in tmap if c not in checked_cats and is_chao_tone_token(tmap[c])]
                                        if has_checked_partition
                                        else [c for c in tmap if is_chao_tone_token(tmap[c])]
                                    )
                                )
                                level_next = [
                                    c for c in elig_next if len(set(parse_chao_tone(tmap[c]))) == 1
                                ]
                                search_pool = level_next if level_next else elig_next
                                if search_pool:
                                    best_next = min(
                                        search_pool,
                                        key=lambda c: (chao_tone_distance(ideal_ext, tmap[c]), c),
                                    )
                                    ext_chao = tmap[best_next]
                                    tone_by_nuc[n_next] = t_next.model_copy(
                                        update={
                                            "tone_category": best_next,
                                            "surface_chao": ext_chao,
                                            "targets": chao_to_targets(ext_chao, max_targets=max_t),
                                        }
                                    )
                            else:
                                tone_by_nuc[n_next] = t_next.model_copy(
                                    update={
                                        "surface_chao": ideal_ext,
                                        "targets": chao_to_targets(ideal_ext, max_targets=1),
                                    }
                                )
                        for i in range(head_idx + 2, domain_len):
                            n_i = dom_syls[i].nucleus_slot_ids[0]
                            if n_i in tone_by_nuc:
                                t_i = tone_by_nuc[n_i]
                                i_chk = is_checked_syllable(dom_syls[i], slot_by_id)
                                if tmap:
                                    low_cat, low_chao = _lowest_level_category_and_chao(
                                        inventory, max_t, is_checked=i_chk
                                    )
                                    tone_by_nuc[n_i] = t_i.model_copy(
                                        update={
                                            "tone_category": low_cat,
                                            "surface_chao": low_chao,
                                            "targets": chao_to_targets(low_chao, max_targets=max_t),
                                        }
                                    )
                                else:
                                    low_neutral_chao = _canonical_level_chao("L", max_targets=max_t)
                                    tone_by_nuc[n_i] = t_i.model_copy(
                                        update={"surface_chao": low_neutral_chao, "targets": ("L",)}
                                    )

            dom_after = tuple(tone_by_nuc.get(nid) for nid in dom_nucs)
            if dom_after == dom_before:
                break

    # Assemble deterministic ordered tones and optional derivation edges.
    ordered_tones: list[ToneAuto] = []
    for s in syllabified.slots:
        if s.slot_id in tone_by_nuc:
            ordered_tones.append(tone_by_nuc[s.slot_id])
    ordered_tones.extend(unattached_tones)
    final_tones = tuple(ordered_tones)

    edges: list[DerivationEdge] = []
    if emit_edges:
        e_idx = edge_counter_start
        for s in syllabified.slots:
            sid = s.slot_id
            old_t = orig_tone_by_nuc.get(sid)
            new_t = tone_by_nuc.get(sid)
            if old_t is None and new_t is not None:
                edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_e{e_idx:04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.INS,
                        source_form_id=src_fid,
                        target_form_id=tgt_fid,
                        target_slot_ids=(sid,),
                        target_tone_ids=(new_t.tone_id,),
                        note=f"affix/domain tone assigned {new_t.tone_category} ({new_t.surface_chao})",
                    )
                )
                e_idx += 1
            elif old_t is not None and new_t is None:
                edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_e{e_idx:04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.DEL,
                        source_form_id=src_fid,
                        target_form_id=tgt_fid,
                        source_slot_ids=(sid,),
                        source_tone_ids=(old_t.tone_id,),
                        target_tone_ids=(),
                        note=f"tone neutralised/deleted ({old_t.surface_chao})",
                    )
                )
                e_idx += 1
            elif old_t is not None and new_t is not None and old_t != new_t:
                edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_e{e_idx:04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.SUB,
                        source_form_id=src_fid,
                        target_form_id=tgt_fid,
                        source_slot_ids=(sid,),
                        target_slot_ids=(sid,),
                        source_tone_ids=(old_t.tone_id,),
                        target_tone_ids=(new_t.tone_id,),
                        note=f"sandhi/constraint {old_t.surface_chao} > {new_t.surface_chao}",
                    )
                )
                e_idx += 1

    if final_tones == syllabified.tones:
        return absorb_fused_vowelless_toned_coda_remnants(syllabified), tuple(edges)

    updated = syllabified.model_copy(update={"tones": final_tones})
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
    updated = absorb_fused_vowelless_toned_coda_remnants(updated)
    return updated, tuple(edges)


def enforce_tone_domain_invariants(
    form: WordForm,
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    *,
    grammar: SyllabificationGrammar | None = None,
    rng: np.random.Generator | None = None,
) -> WordForm:
    """Enforce lineage ``ToneDomain`` licensing on ``form``, then apply intra-word constraints.

    Replaces unconditional Patch P3.4 stamping: respects ``NONE``, ``WORD_CULMINATIVE``,
    ``WORD_MELODY``, ``SYLLABLE_PRIVATIVE``, and ``OMNISYLLABIC_CONTOUR``, keeps reduced
    ``Cə-`` minor presyllables toneless, and delegates affix tones and sandhi to
    ``apply_intraword_tone_constraints``.
    """
    if (
        not inventory.is_tonal
        or inventory.tone_regime is ToneRegime.ATONAL
        or inventory.tone_domain is ToneDomain.NONE
    ):
        if not form.tones:
            return form
        cleared = form.model_copy(update={"tones": ()})
        return syllabify_word(cleared, grammar=grammar, stress_system=prosody_cfg.stress_system)

    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    if not syllabified.syllables:
        return syllabified

    slot_by_id = {s.slot_id: s for s in syllabified.slots}
    overt_affix_mids = _overt_affix_morph_ids(syllabified)
    tone_map = inventory.tone_realization_map
    max_t = int(prosody_cfg.max_targets_per_tbu)
    checked_cats = set(inventory.checked_tone_categories)

    tone_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    # Pick canonical default smooth category for OMNISYLLABIC_CONTOUR.
    default_smooth_cat = "A"
    if tone_map and default_smooth_cat not in tone_map:
        for cand in ("A", "A1", "A2", "R1", "H"):
            if cand in tone_map and cand not in checked_cats:
                default_smooth_cat = cand
                break
        else:
            smooth_only = [c for c in tone_map if c not in checked_cats]
            default_smooth_cat = smooth_only[0] if smooth_only else next(iter(tone_map))
    default_smooth_chao = _ensure_canonical_chao(
        tone_map.get(default_smooth_cat, _canonical_level_chao("M", max_targets=max_t)),
        max_targets=max_t,
    )
    default_checked_cat = inventory.checked_tone_categories[0] if inventory.checked_tone_categories else None

    equipollent_sys = is_equipollent_syllable_tone_system(inventory.tone_domain, tone_map)
    domains = _group_syllables_by_compound_domain(syllabified)
    for dom_syls in domains:
        domain_len = len(dom_syls)
        major_root_syls = [
            (pos, syl)
            for pos, syl in enumerate(dom_syls)
            if slot_by_id[syl.nucleus_slot_ids[0]].morph_id not in overt_affix_mids
            and (
                equipollent_sys
                or not is_reduced_minor_presyllable(syl, domain_len, pos, slot_by_id, prosody_cfg)
            )
        ]

        if equipollent_sys:
            for _pos, syl in major_root_syls:
                nuc_id = syl.nucleus_slot_ids[0]
                if nuc_id in tone_by_nuc:
                    continue
                if default_checked_cat is not None and is_checked_syllable(syl, slot_by_id):
                    cat = default_checked_cat
                    chao = _ensure_canonical_chao(
                        tone_map.get(cat, _canonical_level_chao(4, max_targets=max_t)),
                        max_targets=max_t,
                    )
                else:
                    cat = default_smooth_cat
                    chao = default_smooth_chao
                tid = _allocate_tone_id(nuc_id, used_tone_ids)
                tone_by_nuc[nuc_id] = ToneAuto(
                    tone_id=tid,
                    targets=chao_to_targets(chao, max_targets=max_t),
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=chao,
                    tone_category=cat,
                )

        elif inventory.tone_domain is ToneDomain.WORD_CULMINATIVE:
            has_peak = any(syl.nucleus_slot_ids[0] in tone_by_nuc for _, syl in major_root_syls)
            if not has_peak and major_root_syls and rng is not None:
                # ~25% of words remain lexically unaccented all-Ø.
                if float(rng.random()) < 0.75:
                    stressed_cands = [syl for _, syl in major_root_syls if syl.stressed]
                    if stressed_cands:
                        chosen = stressed_cands[0]
                    else:
                        chosen = major_root_syls[int(rng.integers(0, len(major_root_syls)))][1]
                    nuc_id = chosen.nucleus_slot_ids[0]
                    h_cat = "H" if "H" in tone_map else _match_level_category(inventory, "H")
                    h_chao = _ensure_canonical_chao(
                        tone_map.get(h_cat, _canonical_level_chao("H", max_targets=max_t)),
                        max_targets=max_t,
                    )
                    tid = _allocate_tone_id(nuc_id, used_tone_ids)
                    tone_by_nuc[nuc_id] = ToneAuto(
                        tone_id=tid,
                        targets=("H",),
                        docked_nucleus_slot_id=nuc_id,
                        surface_chao=h_chao,
                        tone_category=h_cat,
                    )

        elif inventory.tone_domain is ToneDomain.WORD_MELODY:
            has_melody = any(syl.nucleus_slot_ids[0] in tone_by_nuc for _, syl in major_root_syls)
            if not has_melody and major_root_syls:
                mel_cats = list(inventory.tone_categories) or list(tone_map.keys()) or ["H"]
                if rng is not None:
                    mel_cat = mel_cats[int(rng.integers(0, len(mel_cats)))]
                else:
                    mel_cat = mel_cats[0]
                mel_chao = _ensure_canonical_chao(
                    tone_map.get(mel_cat, _canonical_level_chao("H", max_targets=max_t)),
                    max_targets=max_t,
                )
                mel_targets = chao_to_targets(mel_chao, max_targets=max_t)
                if len(major_root_syls) >= 2 and len(mel_targets) == 2:
                    # Split HL -> H.L or LH -> L.H across first two major root syllables,
                    # strictly snapping each piece onto declared entries in tone_map.
                    for idx_m, tgt_m in enumerate(mel_targets):
                        syl_m = major_root_syls[idx_m][1]
                        nuc_m = syl_m.nucleus_slot_ids[0]
                        if tone_map:
                            snapped_m = snap_tone_to_active_inventory(
                                tgt_m,
                                is_checked_syllable=is_checked_syllable(syl_m, slot_by_id),
                                tone_realization_map=tone_map,
                                tone_domain=inventory.tone_domain,
                                checked_tone_categories=inventory.checked_tone_categories,
                            )
                            if snapped_m is None:
                                continue
                            cat_m, chao_m = snapped_m
                        else:
                            cat_m = mel_cat
                            chao_m = _canonical_level_chao(tgt_m, max_targets=max_t)
                        tid = _allocate_tone_id(nuc_m, used_tone_ids)
                        tone_by_nuc[nuc_m] = ToneAuto(
                            tone_id=tid,
                            targets=chao_to_targets(chao_m, max_targets=max_t),
                            docked_nucleus_slot_id=nuc_m,
                            surface_chao=chao_m,
                            tone_category=cat_m,
                        )
                else:
                    head_syl = next(
                        (syl for _, syl in major_root_syls if syl.stressed),
                        major_root_syls[0][1],
                    )
                    nuc_h = head_syl.nucleus_slot_ids[0]
                    tid = _allocate_tone_id(nuc_h, used_tone_ids)
                    tone_by_nuc[nuc_h] = ToneAuto(
                        tone_id=tid,
                        targets=mel_targets,
                        docked_nucleus_slot_id=nuc_h,
                        surface_chao=mel_chao,
                        tone_category=mel_cat,
                    )

        elif is_true_privative_zero_tone_system(inventory.tone_domain, tone_map):
            if rng is not None:
                h_cat = "H" if "H" in tone_map else _match_level_category(inventory, "H")
                h_chao = _ensure_canonical_chao(
                    tone_map.get(h_cat, _canonical_level_chao("H", max_targets=max_t)),
                    max_targets=max_t,
                )
                for _pos, syl in major_root_syls:
                    nuc_id = syl.nucleus_slot_ids[0]
                    if nuc_id in tone_by_nuc:
                        continue
                    if float(rng.random()) < 0.40:
                        tid = _allocate_tone_id(nuc_id, used_tone_ids)
                        tone_by_nuc[nuc_id] = ToneAuto(
                            tone_id=tid,
                            targets=("H",),
                            docked_nucleus_slot_id=nuc_id,
                            surface_chao=h_chao,
                            tone_category=h_cat,
                        )

    ordered_tones = [tone_by_nuc[s.slot_id] for s in syllabified.slots if s.slot_id in tone_by_nuc]
    updated = syllabified.model_copy(update={"tones": tuple(ordered_tones)})
    constrained, _ = apply_intraword_tone_constraints(
        updated, inventory, prosody_cfg, grammar=grammar, emit_edges=False
    )
    return constrained


# ---------------------------------------------------------------------------
# Boundary & Stage Tone Map Builders
# ---------------------------------------------------------------------------


def adjust_boundaries_for_kept_indices(
    boundaries: Sequence[BoundarySlot],
    kept_old_indices: Sequence[int],
    *,
    kept_slots: Sequence[SegSlot] | None = None,
) -> tuple[BoundarySlot, ...]:
    """Re-index ``BoundarySlot``s after removing slots, prioritizing opaque ``+`` on collision."""
    if not boundaries or len(kept_old_indices) <= 1:
        return ()

    n_new = len(kept_old_indices)
    grouped: dict[int, list[BoundarySlot]] = {}

    for b in sorted(boundaries, key=lambda item: item.after_slot_index):
        left_count = sum(1 for old_i in kept_old_indices if old_i <= b.after_slot_index)
        right_count = n_new - left_count
        if left_count == 0 or right_count == 0:
            continue
        new_after = left_count - 1
        if new_after >= n_new - 1:
            continue
        grouped.setdefault(new_after, []).append(b)

    new_boundaries: list[BoundarySlot] = []
    for new_after in sorted(grouped):
        colliding = grouped[new_after]
        chosen = next((b for b in colliding if b.symbol == "+"), colliding[0])
        if kept_slots is not None:
            left_mid = kept_slots[new_after].morph_id
            right_mid = kept_slots[new_after + 1].morph_id
        else:
            left_mid = colliding[0].left_morph_id
            right_mid = colliding[-1].right_morph_id
        if left_mid == right_mid:
            continue
        new_boundaries.append(
            chosen.model_copy(
                update={
                    "after_slot_index": new_after,
                    "left_morph_id": left_mid,
                    "right_morph_id": right_mid,
                }
            )
        )

    return tuple(new_boundaries)


def _sample_chao_for_role(
    role: Literal["level_mid", "rising", "falling", "high", "low"],
    priors: BundledPriors | None,
    rng: np.random.Generator | None,
    *,
    max_targets: int,
    exclude: set[str],
) -> str:
    """Pick a Chao contour calibrated to ``priors.tonogenesis.chao_tone_probs``."""
    if max_targets == 1:
        preferred_single: dict[str, tuple[str, ...]] = {
            "level_mid": ("³", "⁴", "²"),
            "rising": ("⁵", "⁴", "³"),
            "falling": ("¹", "²", "³"),
            "high": ("⁵", "⁴", "³"),
            "low": ("¹", "²", "³"),
        }
        pool_order = [c for c in preferred_single[role] if c not in exclude]
        if not pool_order:
            pool_order = [c for c in _SINGLE_DIGIT_CHAO_TONES if c not in exclude]
        if not pool_order:
            pool_order = list(preferred_single[role])
        if priors is not None and rng is not None:
            weights = np.array(
                [
                    max(
                        0.01,
                        float(
                            priors.tonogenesis.chao_tone_probs.get(
                                c,
                                priors.tonogenesis.chao_tone_probs.get(c + c, 0.02),
                            )
                        ),
                    )
                    for c in pool_order
                ],
                dtype=float,
            )
            probs = weights / weights.sum()
            return pool_order[int(rng.choice(len(pool_order), p=probs))]
        if rng is not None:
            return pool_order[int(rng.integers(0, len(pool_order)))]
        return pool_order[0]

    preferred: dict[str, tuple[str, ...]] = {
        "level_mid": ("³³", "²²", "⁴⁴"),
        "rising": ("³⁵", "²⁴", "¹³", "³⁴"),
        "falling": ("³¹", "⁵³", "²¹", "⁴²", "⁵¹"),
        "high": ("⁵⁵", "⁴⁴", "⁵³", "³⁵"),
        "low": ("²¹", "¹¹", "²²", "¹³", "³¹"),
    }
    pool_order = [c for c in preferred[role] if len(c) <= max_targets and c not in exclude]
    if priors is not None and rng is not None and pool_order:
        weights = np.array(
            [max(0.01, float(priors.tonogenesis.chao_tone_probs.get(c, 0.02))) for c in pool_order],
            dtype=float,
        )
        probs = weights / weights.sum()
        return pool_order[int(rng.choice(len(pool_order), p=probs))]
    if pool_order:
        return pool_order[0]
    for fallback in ("³³", "⁵⁵", "³¹", "³⁵", "²¹", "¹¹", "⁴⁴", "¹³", "⁵³", *_SINGLE_DIGIT_CHAO_TONES):
        if len(fallback) <= max_targets and fallback not in exclude:
            return fallback
    return "³³"


def build_stage1_tone_map(
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, str]:
    """Construct a Stage-1 Haudricourt tone realization map (A, B, C, D -> Chao)."""
    max_t = prosody_cfg.max_targets_per_tbu
    if priors is None or rng is None:
        if max_t == 1:
            return {"A": "³", "B": "⁵", "C": "¹", "D": "⁴"}
        return dict(DEFAULT_STAGE1_CHAO)

    used: set[str] = set()
    chao_a = "³" if max_t == 1 else "³³"
    used.add(chao_a)
    chao_b = _sample_chao_for_role("rising", priors, rng, max_targets=max_t, exclude=used)
    used.add(chao_b)
    chao_c = _sample_chao_for_role("falling", priors, rng, max_targets=max_t, exclude=used)
    used.add(chao_c)
    # Checked category D prefers a canonical 2-digit short level tone ("⁴⁴", "⁵⁵", "²²", "¹¹").
    checked_pool = ("⁴", "⁵", "³", "²", "¹") if max_t == 1 else ("⁴⁴", "⁵⁵", "²²", "¹¹", "³³")
    chao_d = next((c for c in checked_pool if len(c) <= max_t and c not in used), None)
    if chao_d is None:
        chao_d = checked_pool[0] if max_t >= 2 else _sample_chao_for_role("high", priors, rng, max_targets=max_t, exclude=used)
    return {"A": chao_a, "B": chao_b, "C": chao_c, "D": chao_d}


def build_stage2_tone_map(
    existing_categories: Sequence[str],
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, str]:
    """Construct a Stage-2 Gedney register-split tone realization map (X1 high / X2 low)."""
    max_t = prosody_cfg.max_targets_per_tbu
    base_cats = list(existing_categories) if existing_categories else ["A"]
    tone_map: dict[str, str] = {}
    used: set[str] = set()

    for cat in base_cats:
        c1 = f"{cat}1"
        c2 = f"{cat}2"
        is_checked_base = cat == "D"
        if priors is None or rng is None:
            v1 = DEFAULT_STAGE2_CHAO.get(c1, "⁵⁵" if max_t >= 2 else "⁵")
            v2 = DEFAULT_STAGE2_CHAO.get(c2, "²¹" if max_t >= 2 else "¹")
            if max_t == 1:
                v1 = v1[0]
                v2 = v2[0]
            tone_map[c1] = v1
            tone_map[c2] = v2
            used.update((v1, v2))
        else:
            default_v1 = DEFAULT_STAGE2_CHAO.get(c1)
            default_v2 = DEFAULT_STAGE2_CHAO.get(c2)
            if default_v1 is not None and max_t == 1:
                default_v1 = default_v1[0]
            if default_v2 is not None and max_t == 1:
                default_v2 = default_v2[0]

            if is_checked_base:
                hi_pool = ("⁴", "⁵") if max_t == 1 else ("⁴⁴", "⁵⁵", "³³")
                lo_pool = ("²", "¹") if max_t == 1 else ("²²", "¹¹", "³³")
                v1 = next(
                    (c for c in hi_pool if len(c) <= max_t and c not in used),
                    hi_pool[0] if max_t >= 2 else _sample_chao_for_role("high", priors, rng, max_targets=max_t, exclude=used),
                )
                used.add(v1)
                v2 = next(
                    (c for c in lo_pool if len(c) <= max_t and c not in used),
                    lo_pool[0] if max_t >= 2 else _sample_chao_for_role("low", priors, rng, max_targets=max_t, exclude=used),
                )
                used.add(v2)
            else:
                if (
                    default_v1 is not None
                    and len(default_v1) <= max_t
                    and default_v1 not in used
                    and rng.random() < 0.6
                ):
                    v1 = default_v1
                else:
                    v1 = _sample_chao_for_role("high", priors, rng, max_targets=max_t, exclude=used)
                used.add(v1)
                if (
                    default_v2 is not None
                    and len(default_v2) <= max_t
                    and default_v2 not in used
                    and rng.random() < 0.6
                ):
                    v2 = default_v2
                else:
                    v2 = _sample_chao_for_role("low", priors, rng, max_targets=max_t, exclude=used)
                used.add(v2)
            # Enforce Gedney Series-1 >= Series-2 pitch polarity on every split pair.
            if _mean_chao_pitch(v1) < _mean_chao_pitch(v2):
                v1, v2 = v2, v1
            tone_map[c1] = v1
            tone_map[c2] = v2

    # Enforce cross-pair H/L monotonicity when upgrading privative/simple H+L -> H1/H2/L1/L2:
    # H1 >= H2, L1 >= L2, H1 >= L1, and H2 >= L2 (prevents L1=⁵⁵ > H1=³⁵ inversions!).
    if {"H1", "H2", "L1", "L2"} <= set(tone_map):
        ranked = sorted(
            (tone_map["H1"], tone_map["H2"], tone_map["L1"], tone_map["L2"]),
            key=lambda c: (-_mean_chao_pitch(c), -parse_chao_tone(c)[0], c),
        )
        tone_map["H1"] = ranked[0]
        tone_map["H2"] = ranked[1]
        tone_map["L1"] = ranked[2]
        tone_map["L2"] = ranked[3]

    return tone_map


def initialize_system_wide_tones(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    default_category: str = "A",
) -> WordForm:
    """Legacy Patch P3.4 helper ensuring every syllable carries an explicit ``ToneAuto``."""
    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    active_default_cat = default_category
    if tone_map and active_default_cat not in tone_map:
        for cand in ("A", "A1", "A2", "R1"):
            if cand in tone_map:
                active_default_cat = cand
                break
        else:
            active_default_cat = next(iter(tone_map))

    default_chao = tone_map.get(active_default_cat)
    if default_chao is None:
        default_chao = "³" if prosody_cfg.max_targets_per_tbu == 1 else "³³"
    default_targets = _targets_for_category(
        active_default_cat,
        tone_map,
        max_targets=prosody_cfg.max_targets_per_tbu,
    )

    new_tones: list[ToneAuto] = []
    for syl in syllabified.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        existing = existing_by_nuc.get(nuc_id)
        if existing is not None:
            cat = existing.tone_category or active_default_cat
            if existing.surface_chao is not None:
                chao = existing.surface_chao
            else:
                chao = tone_map.get(cat, default_chao)
            targets = normalize_tone_targets(
                existing.targets,
                max_targets=prosody_cfg.max_targets_per_tbu,
            )
            new_tones.append(
                existing.model_copy(
                    update={
                        "tone_category": cat,
                        "targets": targets,
                        "surface_chao": chao,
                        "docked_nucleus_slot_id": nuc_id,
                    }
                )
            )
        else:
            tid = _allocate_tone_id(nuc_id, used_tone_ids)
            new_tones.append(
                ToneAuto(
                    tone_id=tid,
                    targets=default_targets,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=default_chao,
                    tone_category=active_default_cat,
                )
            )

    updated = syllabified.model_copy(update={"tones": tuple(new_tones)})
    return syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)


# ---------------------------------------------------------------------------
# Stage 1: Coda Laryngeal Tonogenesis (SIMPLE & COMPLEX, Lossless TRANSPHON)
# ---------------------------------------------------------------------------


def apply_coda_tonogenesis_to_form(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    target_regime: ToneRegime = ToneRegime.COMPLEX,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    sandhi_regime: SandhiRegime | None = None,
    inventory: PhonemeInventory | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tono_coda",
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
    emit_edges: bool = True,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply coda-driven tonogenesis to a single ``WordForm`` respecting ``ToneDomain`` & ``AffixTonePolicy``.

    - Supports both ``ToneRegime.COMPLEX`` (Haudricourt ``A/B/C/D`` on major root syllables)
      and ``ToneRegime.SIMPLE`` (privative ``H/Ø`` from laryngeal codas).
    - Skips reduced ``Cə-`` minor presyllables when ``keep_reduced_presyllables_toneless=True``
      and leaves grammatical affixes governed strictly by ``AffixTonePolicy`` (default ``TONELESS``).
    - Emits lossless ``EdgeTag.TRANSPHON`` edges for **every** nucleus that acquires or
      updates a tone, plus ``EdgeTag.DEL`` for every deleted laryngeal coda.
    """
    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syllabified.slots}
    morph_role_by_id: dict[str, MorphRole] = {m.morph_id: m.role for m in syllabified.morphs}
    old_index_by_id: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(syllabified.slots)}
    tgt_form_id = target_form_id or form.form_id

    eff_domain = tone_domain
    overt_coda_n = sum(1 for v in tone_map.values() if str(v).strip())
    if eff_domain is None:
        if inventory is not None and inventory.tone_domain is not ToneDomain.NONE:
            eff_domain = inventory.tone_domain
        elif target_regime is ToneRegime.SIMPLE:
            if prosody_cfg.stress_system != "none":
                eff_domain = ToneDomain.WORD_CULMINATIVE
            else:
                eff_domain = (
                    ToneDomain.OMNISYLLABIC_CONTOUR
                    if overt_coda_n >= 2
                    else ToneDomain.SYLLABLE_PRIVATIVE
                )
        else:
            eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
    if eff_domain is ToneDomain.SYLLABLE_PRIVATIVE and overt_coda_n >= 2:
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR

    eff_affix_policy = (
        affix_tone_policy
        if affix_tone_policy is not None
        else (
            prosody_cfg.affix_tone_policy
            if prosody_cfg.affix_tone_policy is not None
            else (
                inventory.affix_tone_policy
                if inventory is not None
                else AffixTonePolicy.TONELESS
            )
        )
    )
    eff_sandhi = (
        sandhi_regime
        if sandhi_regime is not None
        else (
            prosody_cfg.sandhi_regime
            if prosody_cfg.sandhi_regime is not None
            else (
                inventory.sandhi_regime
                if inventory is not None and inventory.sandhi_regime is not SandhiRegime.NONE
                else (
                    SandhiRegime.MEEUSSEN_LEFT
                    if target_regime is ToneRegime.SIMPLE
                    else SandhiRegime.RIGHT_DOMINANT
                )
            )
        )
    )

    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    deleted_slot_ids: set[str] = set()
    new_tones: list[ToneAuto] = []
    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start
    changed = False

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{event_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    equipollent_sys = is_equipollent_syllable_tone_system(eff_domain, tone_map)
    overt_affix_mids = _overt_affix_morph_ids(syllabified)
    domains = _group_syllables_by_compound_domain(syllabified)
    for dom_syls in domains:
        domain_len = len(dom_syls)
        for syl_pos, syl in enumerate(dom_syls):
            nuc_id = syl.nucleus_slot_ids[0]
            coda_slots = [slot_by_id[cid] for cid in syl.coda_slot_ids]
            is_affix = slot_by_id[nuc_id].morph_id in overt_affix_mids
            is_minor = (
                not equipollent_sys
                and is_reduced_minor_presyllable(syl, domain_len, syl_pos, slot_by_id, prosody_cfg)
            )

            # Inspect coda for laryngeal triggers ʔ or h, or checked oral obstruent stop.
            # Iter-18 SP-18.4: Privative ToneRegime.SIMPLE (H-only) Haudricourt coda tonogenesis
            # triggers STRICTLY on coda glottal stop `-ʔ`, skipping `-h/-ɦ` (continuing scan so
            # a preceding `ʔ` in a cluster still matches, preserving 100% ForwardRuleEngine parity).
            trigger_slot: SegSlot | None = None
            category = "A"
            for c_slot in reversed(coda_slots):
                sym = canonicalize_bipa_token(c_slot.symbol)
                if sym == "ʔ":
                    trigger_slot = c_slot
                    category = "B"
                    break
                if sym in ("h", "ɦ"):
                    if target_regime is ToneRegime.SIMPLE:
                        continue
                    trigger_slot = c_slot
                    category = "C"
                    break

            if trigger_slot is None and coda_slots:
                last_fv = get_feature_vector(coda_slots[-1].symbol)
                if last_fv["sonorant"] == "-" and last_fv["continuant"] == "-":
                    category = "D"

            can_delete_trigger = (
                trigger_slot is not None and (len(syllabified.slots) - len(deleted_slot_ids) > 1)
            )

            # Minor Cə- presyllables and grammatical affixes are NOT assigned independent lexical tones.
            if is_minor or is_affix:
                if can_delete_trigger and trigger_slot is not None:
                    deleted_slot_ids.add(trigger_slot.slot_id)
                    changed = True
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.DEL,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(trigger_slot.slot_id,),
                            target_slot_ids=(),
                            note=f"laryngeal coda {trigger_slot.symbol} lost on toneless/affix syllable",
                        )
                    )
                continue

            existing = existing_by_nuc.get(nuc_id)

            if target_regime is ToneRegime.SIMPLE:
                # Privative H/Ø: glottal/laryngeal coda -> H ('⁵⁵' when max_t >= 2), unmarked stays Ø.
                if trigger_slot is None:
                    continue
                simple_cat = "H" if "H" in tone_map else next(iter(tone_map), "H")
                simple_chao = _ensure_canonical_chao(
                    tone_map.get(simple_cat, _canonical_level_chao("H", max_targets=prosody_cfg.max_targets_per_tbu)),
                    max_targets=prosody_cfg.max_targets_per_tbu,
                )
                simple_targets = chao_to_targets(simple_chao, max_targets=1)
                tone_id = existing.tone_id if existing is not None else _allocate_tone_id(nuc_id, used_tone_ids)
                tone_auto = ToneAuto(
                    tone_id=tone_id,
                    targets=simple_targets,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=simple_chao,
                    tone_category=simple_cat,
                )
                new_tones.append(tone_auto)
                changed = True
                if can_delete_trigger:
                    deleted_slot_ids.add(trigger_slot.slot_id)
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.TRANSPHON,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(trigger_slot.slot_id,),
                            target_slot_ids=(nuc_id,),
                            source_tone_ids=(existing.tone_id,) if existing is not None else (),
                            target_tone_ids=(tone_id,),
                            note=f"coda {trigger_slot.symbol} -> simple tone {simple_cat} ({simple_chao})",
                        )
                    )
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.DEL,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(trigger_slot.slot_id,),
                            target_slot_ids=(),
                            note=f"laryngeal coda {trigger_slot.symbol} lost in simple tonogenesis",
                        )
                    )
                else:
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.TRANSPHON,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(nuc_id,),
                            target_slot_ids=(nuc_id,),
                            source_tone_ids=(existing.tone_id,) if existing is not None else (),
                            target_tone_ids=(tone_id,),
                            note=f"simple tone {simple_cat} ({simple_chao}) initialized",
                        )
                    )
                continue

            # COMPLEX Haudricourt A/B/C/D assignment on major lexical root syllable.
            chao = tone_map.get(category)
            if chao is None:
                chao = DEFAULT_STAGE1_CHAO.get(category, "³³")
                if prosody_cfg.max_targets_per_tbu == 1:
                    chao = chao[0]
            targets = _targets_for_category(
                category, tone_map, max_targets=prosody_cfg.max_targets_per_tbu
            )

            if existing is not None:
                tone_id = existing.tone_id
            else:
                tone_id = _allocate_tone_id(nuc_id, used_tone_ids)
                changed = True

            tone_auto = ToneAuto(
                tone_id=tone_id,
                targets=targets,
                docked_nucleus_slot_id=nuc_id,
                surface_chao=chao,
                tone_category=category,
            )
            new_tones.append(tone_auto)

            tone_mutated = (
                existing is None
                or existing.tone_category != category
                or existing.surface_chao != chao
            )
            if tone_mutated:
                changed = True

            if can_delete_trigger and trigger_slot is not None:
                deleted_slot_ids.add(trigger_slot.slot_id)
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.TRANSPHON,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(trigger_slot.slot_id,),
                        target_slot_ids=(nuc_id,),
                        source_tone_ids=(existing.tone_id,) if existing is not None else (),
                        target_tone_ids=(tone_id,),
                        note=f"coda {trigger_slot.symbol} -> tone {category} ({chao})",
                    )
                )
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.DEL,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(trigger_slot.slot_id,),
                        target_slot_ids=(),
                        note=f"laryngeal coda {trigger_slot.symbol} lost in tonogenesis",
                    )
                )
            elif tone_mutated:
                # Lossless DAG edge for EVERY nucleus acquiring/changing tone (unmarked A, checked D).
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.TRANSPHON,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(nuc_id,),
                        target_slot_ids=(nuc_id,),
                        source_tone_ids=(existing.tone_id,) if existing is not None else (),
                        target_tone_ids=(tone_id,),
                        note=f"nucleus tone initialized {category} ({chao})",
                    )
                )

    kept_slots = tuple(s for s in syllabified.slots if s.slot_id not in deleted_slot_ids)
    kept_old_indices = [old_index_by_id[s.slot_id] for s in kept_slots]
    new_boundaries = adjust_boundaries_for_kept_indices(
        syllabified.boundaries, kept_old_indices, kept_slots=kept_slots
    )

    updated = syllabified.model_copy(
        update={
            "form_id": tgt_form_id,
            "slots": kept_slots,
            "boundaries": new_boundaries,
            "tones": tuple(new_tones),
        }
    )
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)

    # Run deterministic intra-word tone constraints (resolving affix policy, culminativity, sandhi).
    default_simple_h = _canonical_level_chao("H", max_targets=prosody_cfg.max_targets_per_tbu)
    if inventory is not None:
        constraint_inv = inventory.with_tonal_state(
            is_tonal=True,
            tone_categories=tuple(tone_map.keys()) if tone_map else (("H",) if target_regime is ToneRegime.SIMPLE else ("A", "B", "C", "D")),
            tone_realization_map=dict(tone_map) if tone_map else ({"H": default_simple_h} if target_regime is ToneRegime.SIMPLE else dict(DEFAULT_STAGE1_CHAO)),
            tone_regime=target_regime,
            tone_domain=eff_domain,
            affix_tone_policy=eff_affix_policy,
            sandhi_regime=eff_sandhi,
            checked_tone_categories=("D",) if (target_regime is ToneRegime.COMPLEX and "D" in tone_map) else (),
            checked_opening_map={"D": "A"} if (target_regime is ToneRegime.COMPLEX and "D" in tone_map) else {},
        )
    else:
        cons_present = tuple(
            sorted(
                {
                    canonicalize_bipa_token(s.symbol)
                    for s in kept_slots
                    if get_feature_vector(s.symbol)["syllabic"] == "-"
                }
            )
        )
        vows_present = tuple(
            sorted(
                {
                    canonicalize_bipa_token(s.symbol)
                    for s in kept_slots
                    if get_feature_vector(s.symbol)["syllabic"] == "+"
                }
            )
        )
        constraint_inv = PhonemeInventory(
            consonants=cons_present,
            vowels=vows_present,
            is_tonal=True,
            tone_categories=tuple(tone_map.keys()) if tone_map else (("H",) if target_regime is ToneRegime.SIMPLE else ("A", "B", "C", "D")),
            tone_realization_map=dict(tone_map) if tone_map else ({"H": default_simple_h} if target_regime is ToneRegime.SIMPLE else dict(DEFAULT_STAGE1_CHAO)),
            tone_regime=target_regime,
            tone_domain=eff_domain,
            affix_tone_policy=eff_affix_policy,
            sandhi_regime=eff_sandhi,
            checked_tone_categories=("D",) if (target_regime is ToneRegime.COMPLEX and "D" in tone_map) else (),
            checked_opening_map={"D": "A"} if (target_regime is ToneRegime.COMPLEX and "D" in tone_map) else {},
        )

    constrained, constraint_edges = apply_intraword_tone_constraints(
        updated,
        constraint_inv,
        prosody_cfg,
        grammar=grammar,
        emit_edges=emit_edges,
        branch_id=branch_id,
        event_id=event_id,
        source_form_id=form.form_id,
        target_form_id=tgt_form_id,
        edge_counter_start=edge_idx,
        _already_syllabified=True,
    )
    if emit_edges and constraint_edges:
        edges.extend(constraint_edges)
        edge_idx += len(constraint_edges)
    if constrained.tones != updated.tones:
        changed = True
    return constrained, (tuple(edges) if emit_edges else ()), changed


def apply_coda_tonogenesis(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    target_regime: ToneRegime | None = None,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    sandhi_regime: SandhiRegime | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tono_coda",
) -> TonogenesisResult:
    """Apply Stage-1 coda-driven tonogenesis across an entire lexicon (``SIMPLE`` or ``COMPLEX``)."""
    eff_regime = target_regime if target_regime is not None else ToneRegime.COMPLEX

    if eff_regime is ToneRegime.SIMPLE:
        tone_map = {"H": _canonical_level_chao("H", max_targets=prosody_cfg.max_targets_per_tbu)}
        new_cats: tuple[str, ...] = ("H",)
        if tone_domain is not None and tone_domain is not ToneDomain.NONE:
            eff_domain = tone_domain
        elif prosody_cfg.initial_tone_domain is not None and prosody_cfg.initial_tone_domain is not ToneDomain.NONE:
            eff_domain = prosody_cfg.initial_tone_domain
        elif rng is not None:
            eff_domain = (
                ToneDomain.WORD_CULMINATIVE
                if float(rng.random()) < 0.55
                else ToneDomain.SYLLABLE_PRIVATIVE
            )
        else:
            eff_domain = (
                ToneDomain.WORD_CULMINATIVE
                if prosody_cfg.stress_system != "none"
                else ToneDomain.SYLLABLE_PRIVATIVE
            )
        if (
            eff_domain is ToneDomain.SYLLABLE_PRIVATIVE
            and sum(1 for v in tone_map.values() if str(v).strip()) >= 2
        ):
            eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
        eff_sandhi = (
            sandhi_regime
            if sandhi_regime is not None
            else (
                prosody_cfg.sandhi_regime
                if prosody_cfg.sandhi_regime is not None
                else SandhiRegime.MEEUSSEN_LEFT
            )
        )
        eff_affix_policy = (
            affix_tone_policy
            if affix_tone_policy is not None
            else (
                prosody_cfg.affix_tone_policy
                if prosody_cfg.affix_tone_policy is not None
                else inventory.affix_tone_policy
            )
        )
        checked_cats: tuple[str, ...] = ()
        checked_map: dict[str, str] = {}
    else:
        tone_map = dict(inventory.tone_realization_map)
        stage1_defaults = build_stage1_tone_map(prosody_cfg, priors=priors, rng=rng)
        for k, v in stage1_defaults.items():
            tone_map.setdefault(k, v)
        new_cats = tuple(dict.fromkeys(("A", "B", "C", "D") + inventory.tone_categories))
        eff_domain = (
            tone_domain
            if (tone_domain is not None and tone_domain is not ToneDomain.NONE)
            else ToneDomain.OMNISYLLABIC_CONTOUR
        )
        if sandhi_regime is not None:
            eff_sandhi = sandhi_regime
        elif prosody_cfg.sandhi_regime is not None:
            eff_sandhi = prosody_cfg.sandhi_regime
        elif rng is not None:
            sandhi_choices = (
                SandhiRegime.RIGHT_DOMINANT,
                SandhiRegime.LEFT_DOMINANT,
                SandhiRegime.NONE,
            )
            eff_sandhi = sandhi_choices[int(rng.choice(3, p=(0.65, 0.25, 0.10)))]
        else:
            eff_sandhi = SandhiRegime.RIGHT_DOMINANT
        eff_affix_policy = (
            affix_tone_policy
            if affix_tone_policy is not None
            else (
                prosody_cfg.affix_tone_policy
                if prosody_cfg.affix_tone_policy is not None
                else inventory.affix_tone_policy
            )
        )
        checked_cats = ("D",)
        checked_map = {"D": "A"}

    preview_inv = inventory.with_tonal_state(
        is_tonal=True,
        tone_categories=new_cats,
        tone_realization_map=tone_map,
        tone_regime=eff_regime,
        tone_domain=eff_domain,
        affix_tone_policy=eff_affix_policy,
        sandhi_regime=eff_sandhi,
        checked_tone_categories=checked_cats,
        checked_opening_map=checked_map,
    )

    out_forms: list[WordForm] = []
    all_edges: list[DerivationEdge] = []
    affected = 0
    edge_counter = 0

    for form in forms:
        new_form, edges, changed = apply_coda_tonogenesis_to_form(
            form,
            tone_map=tone_map,
            prosody_cfg=prosody_cfg,
            grammar=grammar,
            target_regime=eff_regime,
            tone_domain=eff_domain,
            affix_tone_policy=eff_affix_policy,
            sandhi_regime=eff_sandhi,
            inventory=preview_inv,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=edge_counter,
        )
        out_forms.append(new_form)
        all_edges.extend(edges)
        edge_counter += len(edges)
        if changed:
            affected += 1

    present_segs = {canonicalize_bipa_token(s.symbol) for f in out_forms for s in f.slots}
    to_remove = [sym for sym in ("ʔ", "h") if sym in inventory.consonant_set and sym not in present_segs]
    new_inv = preview_inv.with_updated_segments(remove=to_remove)
    return TonogenesisResult(
        stage="coda_tonogenesis",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(all_edges),
        affected_form_count=affected,
        details={
            "tone_categories": ",".join(new_cats),
            "tone_regime": eff_regime.value,
            "tone_domain": eff_domain.value,
            "affix_tone_policy": eff_affix_policy.value,
            "sandhi_regime": eff_sandhi.value,
            "removed_segments": ",".join(to_remove) if to_remove else None,
        },
    )


# ---------------------------------------------------------------------------
# Stage 2: Onset Registrogenesis / Secondary Register Split (Lossless TRANSPHON)
# ---------------------------------------------------------------------------


_PROS_OBJ_NEW = object.__new__
_PROS_OBJ_SETATTR = object.__setattr__


def _clone_slot_symbol_pros(slot: SegSlot, new_sym: str) -> SegSlot:
    m = _PROS_OBJ_NEW(SegSlot)
    d = slot.__dict__.copy()
    d["symbol"] = new_sym
    _PROS_OBJ_SETATTR(m, "__dict__", d)
    _PROS_OBJ_SETATTR(m, "__pydantic_fields_set__", slot.__pydantic_fields_set__.copy())
    _PROS_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _PROS_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _clone_form_pros(
    form: WordForm,
    *,
    form_id: str,
    slots: tuple[SegSlot, ...],
    tones: tuple[ToneAuto, ...],
) -> WordForm:
    m = _PROS_OBJ_NEW(WordForm)
    d = form.__dict__.copy()
    fset = form.__pydantic_fields_set__.copy()
    d["form_id"] = form_id
    d["slots"] = slots
    d["tones"] = tones
    fset.add("form_id")
    fset.add("slots")
    fset.add("tones")
    _PROS_OBJ_SETATTR(m, "__dict__", d)
    _PROS_OBJ_SETATTR(m, "__pydantic_fields_set__", fset)
    _PROS_OBJ_SETATTR(m, "__pydantic_extra__", None)
    _PROS_OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def apply_onset_registrogenesis_to_form(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    aspirate_devoiced: bool = False,
    sonorant_pattern: Literal["low", "high"] = "low",
    target_regime: ToneRegime = ToneRegime.COMPLEX,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    sandhi_regime: SandhiRegime | None = None,
    inventory: PhonemeInventory | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_reg_onset",
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
    emit_edges: bool = True,
    _already_syllabified: bool = False,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply onset voicing neutralization & register split to a single ``WordForm``.

    - Supports *de novo* ``SIMPLE`` 2-way register genesis (``H``/``L`` with ``max_targets=1``)
      and secondary register splits (``S1 -> S2`` and ``S2 -> S2`` Gedney ``X -> X1/X2``).
    - Respects ``ToneDomain``, ``AffixTonePolicy``, and ``keep_reduced_presyllables_toneless``.
    - Emits lossless ``EdgeTag.TRANSPHON`` for **every** nucleus whose tone is initialized or
      split, plus ``EdgeTag.SUB`` for every devoiced obstruent onset.
    """
    syllabified = (
        form
        if (_already_syllabified and form.syllables)
        else syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    )
    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syllabified.slots}
    morph_role_by_id: dict[str, MorphRole] = {m.morph_id: m.role for m in syllabified.morphs}
    tgt_form_id = target_form_id or form.form_id

    eff_domain = tone_domain
    overt_reg_n = sum(1 for v in tone_map.values() if str(v).strip())
    if eff_domain is None:
        if inventory is not None and inventory.tone_domain is not ToneDomain.NONE:
            eff_domain = inventory.tone_domain
        elif target_regime is ToneRegime.SIMPLE:
            eff_domain = (
                ToneDomain.OMNISYLLABIC_CONTOUR
                if overt_reg_n >= 2
                else ToneDomain.SYLLABLE_PRIVATIVE
            )
        else:
            eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
    if eff_domain is ToneDomain.SYLLABLE_PRIVATIVE and overt_reg_n >= 2:
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR

    eff_affix_policy = (
        affix_tone_policy
        if affix_tone_policy is not None
        else (
            prosody_cfg.affix_tone_policy
            if prosody_cfg.affix_tone_policy is not None
            else (
                inventory.affix_tone_policy
                if inventory is not None
                else AffixTonePolicy.TONELESS
            )
        )
    )
    eff_sandhi = (
        sandhi_regime
        if sandhi_regime is not None
        else (
            prosody_cfg.sandhi_regime
            if prosody_cfg.sandhi_regime is not None
            else (
                inventory.sandhi_regime
                if inventory is not None and inventory.sandhi_regime is not SandhiRegime.NONE
                else (
                    SandhiRegime.MEEUSSEN_LEFT
                    if target_regime is ToneRegime.SIMPLE
                    else SandhiRegime.RIGHT_DOMINANT
                )
            )
        )
    )

    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    updated_slot_symbols: dict[str, str] = {}
    new_tones: list[ToneAuto] = []
    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start
    changed = False

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{event_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    is_denovo_simple = target_regime is ToneRegime.SIMPLE
    eff_max_t = 1 if is_denovo_simple else int(prosody_cfg.max_targets_per_tbu)
    equipollent_sys = is_equipollent_syllable_tone_system(eff_domain, tone_map)
    overt_affix_mids = _overt_affix_morph_ids(syllabified)

    domains = _group_syllables_by_compound_domain(syllabified)
    for dom_syls in domains:
        domain_len = len(dom_syls)
        for syl_pos, syl in enumerate(dom_syls):
            nuc_id = syl.nucleus_slot_ids[0]
            existing = existing_by_nuc.get(nuc_id)
            is_affix = slot_by_id[nuc_id].morph_id in overt_affix_mids
            is_minor = (
                not equipollent_sys
                and is_reduced_minor_presyllable(syl, domain_len, syl_pos, slot_by_id, prosody_cfg)
            )

            onset_slots = [slot_by_id[sid] for sid in syl.onset_slot_ids]
            voiced_obstruent_slots: list[SegSlot] = []
            has_implosive_onset = False
            for o_slot in onset_slots:
                if _is_implosive_segment(o_slot.symbol):
                    # Gedney law: glottalized/implosive (*ʔ, *ɓ, *ɗ) pattern with Series 1
                    # (high register) and NEVER devoice to ejectives pʼ, tʼ + low register!
                    has_implosive_onset = True
                    continue
                o_fv = get_feature_vector(o_slot.symbol)
                if o_fv["sonorant"] == "-" and o_fv["voice"] == "+":
                    voiced_obstruent_slots.append(o_slot)

            is_voiced_obstruent = bool(voiced_obstruent_slots)
            is_low_register = False
            if voiced_obstruent_slots:
                is_low_register = True
            elif has_implosive_onset:
                is_low_register = False
            elif onset_slots:
                fv0 = get_feature_vector(onset_slots[0].symbol)
                if fv0["sonorant"] == "+" and fv0["voice"] == "+":
                    is_low_register = sonorant_pattern == "low"
                else:
                    is_low_register = False

            # Helper to devoice EVERY voiced obstruent in the syllable's onset (B4.2: #CC / .CC clusters!).
            def _devoice_all_onset_obstruents() -> None:
                nonlocal changed
                for v_slot in voiced_obstruent_slots:
                    devoiced = devoice_obstruent_for_registrogenesis(
                        v_slot.symbol, aspirate_devoiced=aspirate_devoiced
                    )
                    if devoiced is not None and devoiced != v_slot.symbol:
                        updated_slot_symbols[v_slot.slot_id] = devoiced
                        changed = True
                        if emit_edges:
                            edges.append(
                                DerivationEdge(
                                    edge_id=next_edge_id(),
                                    branch_id=branch_id,
                                    event_id=event_id,
                                    tag=EdgeTag.SUB,
                                    source_form_id=form.form_id,
                                    target_form_id=tgt_form_id,
                                    source_slot_ids=(v_slot.slot_id,),
                                    target_slot_ids=(v_slot.slot_id,),
                                    note=f"onset devoicing {v_slot.symbol} > {devoiced}",
                                )
                            )

            if is_minor or is_affix:
                if existing is not None:
                    new_tones.append(existing)
                if is_voiced_obstruent:
                    _devoice_all_onset_obstruents()
                continue

            if is_denovo_simple:
                # De novo onset registrogenesis enters SIMPLE (2-way H/L or privative H/Ø, max_targets=1).
                if (
                    eff_domain is ToneDomain.WORD_CULMINATIVE
                    or is_true_privative_zero_tone_system(eff_domain, tone_map)
                ) and "L" not in tone_map:
                    # Privative H/Ø: voiceless onset -> H ('⁵'), voiced/low -> Ø.
                    if is_low_register:
                        if is_voiced_obstruent:
                            _devoice_all_onset_obstruents()
                        continue
                    new_cat = "H"
                else:
                    new_cat = "L" if is_low_register else "H"
                cfg_max_t = int(prosody_cfg.max_targets_per_tbu)
                default_reg_chao = _canonical_level_chao("L" if is_low_register else "H", max_targets=cfg_max_t)
                chao = _ensure_canonical_chao(tone_map.get(new_cat, default_reg_chao), max_targets=cfg_max_t)
                if cfg_max_t == 1 and len(chao) > 1:
                    chao = chao[0]
                targets = chao_to_targets(chao, max_targets=1)
            else:
                # Secondary split (S1 -> S2 or S2 -> S2): split base category X into X1 / X2,
                # or preserve unsplit category when performing a subset split (5-7 -> <= 8 tones).
                syl_checked = is_checked_syllable(syl, slot_by_id)
                if existing is not None and existing.tone_category:
                    raw_cat = existing.tone_category
                    if raw_cat.upper().startswith("REDOCKED"):
                        base_cat = resolve_redocked_tone_category(
                            existing.surface_chao,
                            None,
                            tone_map,
                            fallback_category="A",
                        )
                    else:
                        base_cat = raw_cat
                elif (
                    "L1" in tone_map
                    or "L2" in tone_map
                    or (
                        inventory is not None
                        and (
                            is_true_privative_zero_tone_system(
                                inventory.tone_domain, inventory.tone_realization_map
                            )
                            or inventory.tone_regime is ToneRegime.SIMPLE
                        )
                    )
                ):
                    # Unmarked / tone_category=None syllable in a privative H/Ø or simple system
                    # explicitly defaults to base 'L' before splitting into L1/L2 (never undeclared M/'³³').
                    base_cat = "L"
                else:
                    base_cat = "D" if (syl_checked and ("D1" in tone_map or "D2" in tone_map)) else "A"
                clean_base = (
                    base_cat[:-1]
                    if (len(base_cat) >= 2 and base_cat[-1] in ("1", "2"))
                    else base_cat
                )
                reg_suffix = "2" if is_low_register else "1"
                cand_split_cat = f"{clean_base}{reg_suffix}"
                if cand_split_cat in tone_map:
                    new_cat = cand_split_cat
                    chao = _ensure_canonical_chao(tone_map[new_cat], max_targets=eff_max_t)
                elif (
                    existing is not None
                    and existing.tone_category in tone_map
                    and not existing.tone_category.upper().startswith("REDOCKED")
                ):
                    new_cat = existing.tone_category
                    chao = _ensure_canonical_chao(tone_map[new_cat], max_targets=eff_max_t)
                elif tone_map:
                    # Strictly snap onto declared tone_map (respecting checked vs smooth and register).
                    snapped_reg = snap_tone_to_active_inventory(
                        cand_split_cat if cand_split_cat in DEFAULT_STAGE2_CHAO else (existing.surface_chao if existing is not None else ("²¹" if is_low_register else "⁵⁵")),
                        is_checked_syllable=syl_checked,
                        tone_realization_map=tone_map,
                        tone_domain=eff_domain,
                    )
                    if snapped_reg is not None:
                        new_cat, chao = snapped_reg
                    else:
                        new_cat = next(iter(tone_map))
                        chao = tone_map[new_cat]
                else:
                    new_cat = cand_split_cat
                    fallback = DEFAULT_STAGE2_CHAO.get(new_cat, "²¹" if is_low_register else "⁵⁵")
                    chao = fallback[0] if eff_max_t == 1 else fallback
                    chao = _ensure_canonical_chao(chao, max_targets=eff_max_t)
                targets = _targets_for_category(new_cat, tone_map, max_targets=eff_max_t)

            if existing is not None:
                tone_id = existing.tone_id
            else:
                tone_id = _allocate_tone_id(nuc_id, used_tone_ids)
                changed = True

            new_tones.append(
                ToneAuto.model_construct(
                    tone_id=tone_id,
                    targets=targets,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=chao,
                    tone_category=new_cat,
                )
            )

            tone_mutated = (
                existing is None
                or existing.tone_category != new_cat
                or existing.surface_chao != chao
            )
            if tone_mutated:
                changed = True

            if is_voiced_obstruent and voiced_obstruent_slots:
                if emit_edges:
                    onset_label = " ".join(s.symbol for s in voiced_obstruent_slots)
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.TRANSPHON,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=tuple(s.slot_id for s in voiced_obstruent_slots),
                            target_slot_ids=(nuc_id,),
                            source_tone_ids=(existing.tone_id,) if existing is not None else (),
                            target_tone_ids=(tone_id,),
                            note=f"voiced onset {onset_label} -> register {new_cat} ({chao})",
                        )
                    )
                _devoice_all_onset_obstruents()
            elif tone_mutated and emit_edges:
                # Lossless DAG edge for EVERY nucleus whose tone is initialized or split.
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.TRANSPHON,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(nuc_id,),
                        target_slot_ids=(nuc_id,),
                        source_tone_ids=(existing.tone_id,) if existing is not None else (),
                        target_tone_ids=(tone_id,),
                        note=f"onset register split -> {new_cat} ({chao})",
                    )
                )

    if updated_slot_symbols:
        new_slots = tuple(
            _clone_slot_symbol_pros(s, updated_slot_symbols[s.slot_id])
            if s.slot_id in updated_slot_symbols
            else s
            for s in syllabified.slots
        )
    else:
        new_slots = syllabified.slots
    updated = _clone_form_pros(
        syllabified,
        form_id=tgt_form_id,
        slots=new_slots,
        tones=tuple(new_tones),
    )
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)

    # Run deterministic intra-word tone constraints.
    checked_cats_out, checked_map_out = _derive_post_split_checked_metadata(
        tone_map, inventory, target_regime=target_regime
    )

    if inventory is not None:
        if (
            inventory.is_tonal
            and inventory.tone_realization_map == tone_map
            and inventory.tone_regime is target_regime
            and inventory.tone_domain is eff_domain
            and inventory.affix_tone_policy is eff_affix_policy
            and inventory.sandhi_regime is eff_sandhi
            and inventory.checked_tone_categories == checked_cats_out
            and inventory.checked_opening_map == checked_map_out
        ):
            constraint_inv = inventory
        else:
            constraint_inv = inventory.with_tonal_state(
                is_tonal=True,
                tone_categories=tuple(tone_map.keys()),
                tone_realization_map=dict(tone_map),
                tone_regime=target_regime,
                tone_domain=eff_domain,
                affix_tone_policy=eff_affix_policy,
                sandhi_regime=eff_sandhi,
                checked_tone_categories=checked_cats_out,
                checked_opening_map=checked_map_out,
            )
    else:
        cons_present = tuple(
            sorted(
                {
                    canonicalize_bipa_token(s.symbol)
                    for s in new_slots
                    if get_feature_vector(s.symbol)["syllabic"] == "-"
                }
            )
        )
        vows_present = tuple(
            sorted(
                {
                    canonicalize_bipa_token(s.symbol)
                    for s in new_slots
                    if get_feature_vector(s.symbol)["syllabic"] == "+"
                }
            )
        )
        constraint_inv = PhonemeInventory(
            consonants=cons_present,
            vowels=vows_present,
            is_tonal=True,
            tone_categories=tuple(tone_map.keys()) if tone_map else ("A1", "A2"),
            tone_realization_map=dict(tone_map) if tone_map else {"A1": "⁵⁵", "A2": "²¹"},
            tone_regime=target_regime,
            tone_domain=eff_domain,
            affix_tone_policy=eff_affix_policy,
            sandhi_regime=eff_sandhi,
            checked_tone_categories=checked_cats_out,
            checked_opening_map=checked_map_out,
        )

    constrained, constraint_edges = apply_intraword_tone_constraints(
        updated,
        constraint_inv,
        prosody_cfg,
        grammar=grammar,
        emit_edges=emit_edges,
        branch_id=branch_id,
        event_id=event_id,
        source_form_id=form.form_id,
        target_form_id=tgt_form_id,
        edge_counter_start=edge_idx,
        _already_syllabified=True,
    )
    if constraint_edges:
        edges.extend(constraint_edges)
        edge_idx += len(constraint_edges)
    if constrained.tones != updated.tones:
        changed = True
    return constrained, tuple(edges), changed


def apply_onset_registrogenesis(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    aspirate_devoiced: bool = False,
    sonorant_pattern: Literal["low", "high"] = "low",
    target_regime: ToneRegime | None = None,
    tone_domain: ToneDomain | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    sandhi_regime: SandhiRegime | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_reg_onset",
) -> TonogenesisResult:
    """Apply onset voicing neutralization & register split across a lexicon.

    - From ``ATONAL`` (``S0``): initiates ``ToneRegime.SIMPLE`` (2-way ``H``/``L`` register,
      ``max_targets=1``) unless ``target_regime=ToneRegime.COMPLEX`` is explicitly requested.
    - From ``SIMPLE`` (``S1``): upgrades via secondary register split to ``ToneRegime.COMPLEX``
      (4 categories, ``OMNISYLLABIC_CONTOUR``).
    - From ``COMPLEX`` (``S2``): performs Gedney ``X -> X1/X2`` split (capped at ``<= 8`` tones).
    """
    is_denovo = (not inventory.is_tonal) or (inventory.tone_regime is ToneRegime.ATONAL)
    if target_regime is not None:
        eff_regime = target_regime
    elif is_denovo:
        eff_regime = ToneRegime.SIMPLE
    else:
        eff_regime = ToneRegime.COMPLEX

    if eff_regime is ToneRegime.SIMPLE:
        cfg_max_t = int(prosody_cfg.max_targets_per_tbu)
        tone_map: dict[str, str] = {
            "H": _canonical_level_chao("H", max_targets=cfg_max_t),
            "L": _canonical_level_chao("L", max_targets=cfg_max_t),
        }
        split_cats: tuple[str, ...] = ("H", "L")
        overt_reg_batch_n = sum(1 for v in tone_map.values() if str(v).strip())
        if tone_domain is not None and tone_domain is not ToneDomain.NONE:
            eff_domain = tone_domain
        elif prosody_cfg.initial_tone_domain is not None and prosody_cfg.initial_tone_domain is not ToneDomain.NONE:
            eff_domain = prosody_cfg.initial_tone_domain
        else:
            eff_domain = (
                ToneDomain.OMNISYLLABIC_CONTOUR
                if overt_reg_batch_n >= 2
                else ToneDomain.SYLLABLE_PRIVATIVE
            )
        if eff_domain is ToneDomain.SYLLABLE_PRIVATIVE and overt_reg_batch_n >= 2:
            eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR
        eff_sandhi = (
            sandhi_regime
            if sandhi_regime is not None
            else (
                prosody_cfg.sandhi_regime
                if prosody_cfg.sandhi_regime is not None
                else SandhiRegime.MEEUSSEN_LEFT
            )
        )
        eff_affix_policy = (
            affix_tone_policy
            if affix_tone_policy is not None
            else (
                prosody_cfg.affix_tone_policy
                if prosody_cfg.affix_tone_policy is not None
                else inventory.affix_tone_policy
            )
        )
        checked_cats: tuple[str, ...] = ()
        checked_map: dict[str, str] = {}
    else:
        base_cats: list[str] = []
        if inventory.tone_regime is ToneRegime.SIMPLE:
            # S1 -> S2 secondary split: ensure 2 base categories -> 4 split categories.
            if set(inventory.tone_categories) == {"H"}:
                base_cats = ["H", "L"]
            elif len(inventory.tone_categories) == 2 and all(
                len(c) >= 2 and c[-1] in ("1", "2") for c in inventory.tone_categories
            ):
                base_cats = ["H", "L"]
            else:
                for cat in inventory.tone_categories:
                    clean = cat[:-1] if (len(cat) >= 2 and cat[-1] in ("1", "2")) else cat
                    if clean not in base_cats:
                        base_cats.append(clean)
        else:
            existing_cats = list(inventory.tone_categories)
            # Support full split (<=4 -> <=8) AND subset split (5..7 -> <=8, e.g. A -> A1/A2).
            if len(existing_cats) <= 4:
                for cat in existing_cats:
                    clean = cat[:-1] if (len(cat) >= 2 and cat[-1] in ("1", "2")) else cat
                    if clean not in base_cats:
                        base_cats.append(clean)
                preserved_map: dict[str, str] = {}
            else:
                # Subset split: pick up to (8 - len(existing_cats)) unsplit categories to split into X1/X2.
                room = max(1, 8 - len(existing_cats))
                unsplit = [c for c in existing_cats if not (len(c) >= 2 and c[-1] in ("1", "2"))]
                to_split = unsplit[:room] if unsplit else existing_cats[:room]
                base_cats = [
                    (c[:-1] if (len(c) >= 2 and c[-1] in ("1", "2")) else c)
                    for c in to_split
                ]
                base_cats = list(dict.fromkeys(base_cats))
                split_src_set = set(to_split)
                preserved_map = {
                    c: _ensure_canonical_chao(
                        inventory.tone_realization_map.get(c, _canonical_level_chao("M", max_targets=prosody_cfg.max_targets_per_tbu)),
                        max_targets=prosody_cfg.max_targets_per_tbu,
                    )
                    for c in existing_cats
                    if c not in split_src_set
                }
        if not base_cats:
            base_cats = ["A"]
        # Cap at 4 base categories so split never exceeds 8 total categories.
        base_cats = base_cats[:4]

        split_map = build_stage2_tone_map(base_cats, prosody_cfg, priors=priors, rng=rng)
        tone_map = dict(split_map)
        if inventory.tone_regime is not ToneRegime.SIMPLE:
            for pk, pv in preserved_map.items():
                if pk not in tone_map and len(tone_map) < 8:
                    tone_map[pk] = pv
        split_cats = tuple(dict.fromkeys(k for k in tone_map))
        eff_domain = (
            tone_domain
            if (tone_domain is not None and tone_domain is not ToneDomain.NONE)
            else ToneDomain.OMNISYLLABIC_CONTOUR
        )
        if sandhi_regime is not None:
            eff_sandhi = sandhi_regime
        elif prosody_cfg.sandhi_regime is not None:
            eff_sandhi = prosody_cfg.sandhi_regime
        elif inventory.sandhi_regime in (SandhiRegime.RIGHT_DOMINANT, SandhiRegime.LEFT_DOMINANT):
            eff_sandhi = inventory.sandhi_regime
        elif rng is not None:
            sandhi_choices = (
                SandhiRegime.RIGHT_DOMINANT,
                SandhiRegime.LEFT_DOMINANT,
                SandhiRegime.NONE,
            )
            eff_sandhi = sandhi_choices[int(rng.choice(3, p=(0.65, 0.25, 0.10)))]
        else:
            eff_sandhi = SandhiRegime.RIGHT_DOMINANT
        eff_affix_policy = (
            affix_tone_policy
            if affix_tone_policy is not None
            else (
                prosody_cfg.affix_tone_policy
                if prosody_cfg.affix_tone_policy is not None
                else inventory.affix_tone_policy
            )
        )
        checked_cats, checked_map = _derive_post_split_checked_metadata(
            tone_map, inventory, target_regime=eff_regime
        )

    preview_inv = inventory.with_tonal_state(
        is_tonal=True,
        tone_categories=split_cats,
        tone_realization_map=tone_map,
        tone_regime=eff_regime,
        tone_domain=eff_domain,
        affix_tone_policy=eff_affix_policy,
        sandhi_regime=eff_sandhi,
        checked_tone_categories=checked_cats,
        checked_opening_map=checked_map,
    )

    out_forms: list[WordForm] = []
    all_edges: list[DerivationEdge] = []
    affected = 0
    edge_counter = 0

    for form in forms:
        new_form, edges, changed = apply_onset_registrogenesis_to_form(
            form,
            tone_map=tone_map,
            prosody_cfg=prosody_cfg,
            grammar=grammar,
            aspirate_devoiced=aspirate_devoiced,
            sonorant_pattern=sonorant_pattern,
            target_regime=eff_regime,
            tone_domain=eff_domain,
            affix_tone_policy=eff_affix_policy,
            sandhi_regime=eff_sandhi,
            inventory=preview_inv,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=edge_counter,
        )
        out_forms.append(new_form)
        all_edges.extend(edges)
        edge_counter += len(edges)
        if changed:
            affected += 1

    present_segs = {canonicalize_bipa_token(s.symbol) for f in out_forms for s in f.slots}
    added_segs = [s for s in present_segs if s not in inventory.segment_set]
    removed_segs = [
        c
        for c in inventory.consonants
        if c not in present_segs
        and get_feature_vector(c)["sonorant"] == "-"
        and get_feature_vector(c)["voice"] == "+"
        and not _is_implosive_segment(c)
    ]

    new_inv = preview_inv.with_updated_segments(add=added_segs, remove=removed_segs)
    return TonogenesisResult(
        stage="onset_registrogenesis",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(all_edges),
        affected_form_count=affected,
        details={
            "tone_categories": ",".join(split_cats),
            "tone_regime": eff_regime.value,
            "tone_domain": eff_domain.value,
            "affix_tone_policy": eff_affix_policy.value,
            "sandhi_regime": eff_sandhi.value,
            "aspirate_devoiced": aspirate_devoiced,
            "sonorant_pattern": sonorant_pattern,
        },
    )


# ---------------------------------------------------------------------------
# Stage 3: Contour Drift, Acoustically-Weighted Tone Merger & Tonoexodus
# ---------------------------------------------------------------------------


def apply_tonoexodus_to_form(
    form: WordForm,
    *,
    stress_system: StressSystem = "penultimate",
    grammar: SyllabificationGrammar | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tonoexodus",
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
    emit_edges: bool = True,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Strip all ``ToneAuto``s from ``form`` (tonoexodus), emitting ``EdgeTag.DEL`` per removed tone."""
    tgt_form_id = target_form_id or form.form_id
    if not form.tones:
        resyl = syllabify_word(
            form.model_copy(update={"form_id": tgt_form_id}),
            grammar=grammar,
            stress_system=stress_system,
        )
        return resyl, (), False

    edges: list[DerivationEdge] = []
    if emit_edges:
        for offset, old_tone in enumerate(form.tones):
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_e{edge_counter_start + offset:04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.DEL,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(
                        (old_tone.docked_nucleus_slot_id,)
                        if old_tone.docked_nucleus_slot_id is not None
                        else ()
                    ),
                    target_slot_ids=(),
                    source_tone_ids=(old_tone.tone_id,),
                    target_tone_ids=(),
                    note=f"tonoexodus: tone {old_tone.tone_category or ''} ({old_tone.surface_chao or ''}) lost".strip(),
                )
            )

    cleared = form.model_copy(update={"form_id": tgt_form_id, "tones": ()})
    cleared = syllabify_word(cleared, grammar=grammar, stress_system=stress_system)
    return cleared, tuple(edges), True


def apply_tonoexodus(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    assign_stress_if_none: bool = True,
    branch_id: str = "branch",
    event_id: str = "ev_tonoexodus",
    reason: str = "tonoexodus",
) -> TonogenesisResult:
    """Apply complete tone loss (``S1/S2 -> S0``) across a lexicon, emitting ``EdgeTag.DEL`` edges.

    Resets ``inventory`` to ``ToneRegime.ATONAL`` / ``ToneDomain.NONE`` and, when
    ``prosody_cfg.stress_system == 'none'`` and ``assign_stress_if_none=True``, optionally
    reanalyzes prosody into a predictable edge-aligned stress system (penultimate/initial/final).
    """
    new_stress: Literal["initial", "penultimate", "final", "weight_sensitive", "none"] = (
        prosody_cfg.stress_system
    )
    reanalyzed_stress: str | None = None
    if assign_stress_if_none and prosody_cfg.stress_system == "none":
        if rng is not None:
            new_stress = _STRESS_REANALYSIS_CHOICES[
                int(rng.choice(len(_STRESS_REANALYSIS_CHOICES), p=_STRESS_REANALYSIS_PROBS))
            ]
        else:
            new_stress = "penultimate"
        reanalyzed_stress = new_stress

    out_forms: list[WordForm] = []
    all_edges: list[DerivationEdge] = []
    affected = 0
    edge_counter = 0

    for form in forms:
        new_form, edges, changed = apply_tonoexodus_to_form(
            form,
            stress_system=new_stress,
            grammar=grammar,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=edge_counter,
        )
        out_forms.append(new_form)
        all_edges.extend(edges)
        edge_counter += len(edges)
        if changed:
            affected += 1

    new_inv = inventory.with_tonal_state(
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
    return TonogenesisResult(
        stage="tonoexodus",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(all_edges),
        affected_form_count=affected,
        details={
            "reason": reason,
            "previous_regime": inventory.tone_regime.value,
            "previous_tone_count": len(inventory.tone_categories),
            "reanalyzed_stress_system": reanalyzed_stress,
        },
    )


def apply_tone_merger(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tone_merger",
    attested_categories: Iterable[str] | None = None,
) -> TonogenesisResult:
    """Merge two acoustically close tone categories; demotes ``3 -> 2`` to ``SIMPLE`` and ``<=2`` to ``ATONAL``.

    When ``attested_categories`` is supplied, restricts candidate pairs strictly to attested
    categories (triggering ``tonoexodus`` when ``len(att_set) == 2`` and returning a skipped
    result when ``len(att_set) < 2``) so unattested 0-token categories never trigger phantom mergers.
    """
    if not inventory.is_tonal or not inventory.tone_categories:
        return TonogenesisResult(
            stage="tone_merger",
            forms=tuple(forms),
            inventory=inventory,
            edges=(),
            affected_form_count=0,
            details={"skipped": True},
        )

    cats = list(inventory.tone_categories)
    att_set: set[str] | None = None
    if attested_categories is not None:
        att_set = set(attested_categories) & set(cats)
        if len(att_set) < 2:
            return TonogenesisResult(
                stage="tone_merger",
                forms=tuple(forms),
                inventory=inventory,
                edges=(),
                affected_form_count=0,
                details={"skipped": True, "reason": "insufficient_attested_tone_categories"},
            )
        if len(att_set) == 2:
            return apply_tonoexodus(
                forms,
                inventory,
                prosody_cfg,
                rng=rng,
                grammar=grammar,
                branch_id=branch_id,
                event_id=event_id,
                reason="final_contrast_merger",
            )
    elif len(cats) <= 2:
        return apply_tonoexodus(
            forms,
            inventory,
            prosody_cfg,
            rng=rng,
            grammar=grammar,
            branch_id=branch_id,
            event_id=event_id,
            reason="final_contrast_merger",
        )

    local_rng = rng if rng is not None else np.random.default_rng(0)
    tone_map = inventory.copy_tone_map()
    max_t = int(prosody_cfg.max_targets_per_tbu)
    # Match apply_intraword_tone_constraints checked-category resolution so checked/smooth
    # partitioning never disagrees between merger selection and post-merge constraint enforcement.
    checked_set = set(inventory.checked_tone_categories) & set(cats)
    if (
        not checked_set
        and inventory.tone_regime is ToneRegime.COMPLEX
        and not inventory.checked_opening_map
        and len(tone_map) >= 3
    ):
        checked_set = {c for c in cats if _is_checked_tone_category_name(c)}
    smooth_cats_all = [
        c for c in cats if c not in checked_set and (att_set is None or c in att_set)
    ]
    enforce_checked_cap = bool(
        prosody_cfg.enforce_checked_syllable_licensing
        or prosody_cfg.enforce_contour_crowding_simplification
    )
    checked_compat_smooth: set[str] = set()
    for sc in smooth_cats_all:
        ch_sc = tone_map.get(sc, "³³" if max_t >= 2 else "³")
        if is_chao_tone_token(ch_sc):
            lvls_sc = parse_chao_tone(ch_sc)
            if len(lvls_sc) <= 2 and (max(lvls_sc) - min(lvls_sc)) <= 1:
                checked_compat_smooth.add(sc)
    has_checked_compat_smooth = bool(checked_compat_smooth)

    # Acoustically weighted pair selection (preferring close contours and smooth-smooth / checked-checked).
    # Iter-11 SP-A3(i):
    # - When len(checked_set) >= 2, strictly exclude mixed (checked, smooth) pairs at candidate-generation
    #   time so checked categories (e.g. D1, D2) merge among themselves rather than contradicting
    #   Pass-1 checked licensing by snapping stop-coda forms back to the surviving checked category.
    # - When len(checked_set) == 1, mixed (checked, smooth) mergers collapse checked_tone_categories -> ()
    #   and target checked-compatible (span <= 1) smooth categories when enforced so Pass 1c/Pass 3
    #   never silently rewrite merged stop-coda forms to a third tone category.
    pair_candidates: list[tuple[str, str]] = []
    pair_weights: list[float] = []
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            c_a, c_b = cats[i], cats[j]
            if att_set is not None and (c_a not in att_set or c_b not in att_set):
                continue
            same_checked = (c_a in checked_set) == (c_b in checked_set)
            if len(checked_set) >= 2 and not same_checked:
                continue
            if len(checked_set) == 1 and not same_checked and enforce_checked_cap:
                smooth_c = c_b if c_a in checked_set else c_a
                if has_checked_compat_smooth:
                    if smooth_c not in checked_compat_smooth:
                        continue
                elif len(smooth_cats_all) >= 2:
                    continue
            ch_a = tone_map.get(c_a, "³³" if max_t >= 2 else "³")
            ch_b = tone_map.get(c_b, "³³" if max_t >= 2 else "³")
            dist = chao_tone_distance(ch_a, ch_b)
            weight = (3.0 if same_checked else 1.0) / (0.15 + dist)
            pair_candidates.append((c_a, c_b))
            pair_weights.append(weight)

    if not pair_candidates:
        for i in range(len(cats)):
            for j in range(i + 1, len(cats)):
                c_a, c_b = cats[i], cats[j]
                if att_set is not None and (c_a not in att_set or c_b not in att_set):
                    continue
                ch_a = tone_map.get(c_a, "³³" if max_t >= 2 else "³")
                ch_b = tone_map.get(c_b, "³³" if max_t >= 2 else "³")
                dist = chao_tone_distance(ch_a, ch_b)
                same_checked = (c_a in checked_set) == (c_b in checked_set)
                weight = (3.0 if same_checked else 1.0) / (0.15 + dist)
                pair_candidates.append((c_a, c_b))
                pair_weights.append(weight)

    probs = np.array(pair_weights, dtype=float)
    probs /= probs.sum()
    chosen_a, chosen_b = pair_candidates[int(local_rng.choice(len(pair_candidates), p=probs))]
    # Prefer merging a checked category into a smooth one if mixed, else random direction.
    if (chosen_a in checked_set) != (chosen_b in checked_set):
        src_cat, dst_cat = (chosen_a, chosen_b) if chosen_a in checked_set else (chosen_b, chosen_a)
    elif float(local_rng.random()) < 0.5:
        src_cat, dst_cat = chosen_a, chosen_b
    else:
        src_cat, dst_cat = chosen_b, chosen_a

    dst_chao = tone_map.get(dst_cat, "³³" if max_t >= 2 else "³")
    remaining_cats = tuple(c for c in cats if c != src_cat)
    tone_map.pop(src_cat, None)

    demoted_to_simple = len(remaining_cats) == 2
    if demoted_to_simple:
        # Cleanly demote 3 -> 2 COMPLEX to SIMPLE with canonical level H/L contours (2-digit when max_t >= 2).
        c0, c1 = remaining_cats[0], remaining_cats[1]
        hi_c = _canonical_level_chao("H", max_targets=max_t)
        lo_c = _canonical_level_chao("L", max_targets=max_t)
        p0 = sum(parse_chao_tone(tone_map.get(c0, hi_c))) / len(parse_chao_tone(tone_map.get(c0, hi_c)))
        p1 = sum(parse_chao_tone(tone_map.get(c1, lo_c))) / len(parse_chao_tone(tone_map.get(c1, lo_c)))
        if p0 >= p1:
            tone_map = {c0: hi_c, c1: lo_c}
        else:
            tone_map = {c0: lo_c, c1: hi_c}
        dst_chao = tone_map[dst_cat]
        new_regime = ToneRegime.SIMPLE
        # Iter-6 A4: When demoting 3+ -> 2 overt non-empty surface contours (e.g. {"A":"⁵⁵","B":"¹¹"}),
        # do NOT switch to ToneDomain.SYLLABLE_PRIVATIVE (which treats non-H as Ø and spawns a phantom
        # 3-way ⁵⁵/¹¹/Ø contrast on newly coined roots and paradigm cells). Keep the equipollent contour domain!
        overt_contours = sum(1 for v in tone_map.values() if str(v).strip())
        if overt_contours >= 2:
            new_domain = (
                inventory.tone_domain
                if inventory.tone_domain not in (ToneDomain.NONE, ToneDomain.SYLLABLE_PRIVATIVE)
                else ToneDomain.OMNISYLLABIC_CONTOUR
            )
        else:
            new_domain = ToneDomain.SYLLABLE_PRIVATIVE
        new_sandhi = SandhiRegime.MEEUSSEN_LEFT
        new_checked_cats: tuple[str, ...] = ()
        new_checked_map: dict[str, str] = {}
        eff_max_t = 1
    else:
        new_regime = inventory.tone_regime
        new_domain = inventory.tone_domain
        new_sandhi = inventory.sandhi_regime
        new_checked_cats = tuple(c for c in inventory.checked_tone_categories if c != src_cat)
        smooth_rem = [c for c in remaining_cats if c not in new_checked_cats]
        fallback_smooth = smooth_rem[0] if smooth_rem else remaining_cats[0]
        new_checked_map = {
            k: (dst_cat if v == src_cat else v)
            for k, v in inventory.checked_opening_map.items()
            if k != src_cat
        }
        for k in new_checked_cats:
            if k not in new_checked_map or new_checked_map[k] not in remaining_cats:
                new_checked_map[k] = fallback_smooth
        eff_max_t = max_t

    dst_targets = chao_to_targets(dst_chao, max_targets=eff_max_t)
    new_inv = inventory.with_tonal_state(
        is_tonal=True,
        tone_categories=remaining_cats,
        tone_realization_map=tone_map,
        tone_regime=new_regime,
        tone_domain=new_domain,
        sandhi_regime=new_sandhi,
        checked_tone_categories=new_checked_cats,
        checked_opening_map=new_checked_map,
    )

    out_forms: list[WordForm] = []
    edges: list[DerivationEdge] = []
    affected = 0
    e_idx = 0

    for form in forms:
        form_changed = False
        new_tones: list[ToneAuto] = []
        for tone in form.tones:
            if tone.tone_category == src_cat:
                form_changed = True
                new_tones.append(
                    tone.model_copy(
                        update={
                            "tone_category": dst_cat,
                            "targets": dst_targets,
                            "surface_chao": dst_chao,
                        }
                    )
                )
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
                        note=f"tone-box merger {src_cat} > {dst_cat} ({dst_chao})",
                    )
                )
                e_idx += 1
            elif demoted_to_simple and tone.tone_category in tone_map:
                simp_chao = tone_map[tone.tone_category]
                simp_targets = chao_to_targets(simp_chao, max_targets=1)
                if tone.surface_chao != simp_chao or tone.targets != simp_targets:
                    form_changed = True
                    new_tones.append(
                        tone.model_copy(update={"surface_chao": simp_chao, "targets": simp_targets})
                    )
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
                            note=f"demotion to SIMPLE {tone.tone_category}: {tone.surface_chao} > {simp_chao}",
                        )
                    )
                    e_idx += 1
                else:
                    new_tones.append(tone)
            else:
                new_tones.append(tone)
        candidate = (
            syllabify_word(
                form.model_copy(update={"tones": tuple(new_tones)}),
                grammar=grammar,
                stress_system=prosody_cfg.stress_system,
            )
            if form_changed
            else form
        )
        constrained, c_edges = apply_intraword_tone_constraints(
            candidate,
            new_inv,
            prosody_cfg,
            grammar=grammar,
            emit_edges=True,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=form.form_id,
            target_form_id=form.form_id,
            edge_counter_start=e_idx,
        )
        if c_edges:
            edges.extend(c_edges)
            e_idx += len(c_edges)
        if src_cat in checked_set and not new_checked_cats:
            # SP-A3(i) invariant: when the sole checked category merges into a smooth category
            # (collapsing checked_tone_categories to ()), 0 stop-coda forms may snap back to an
            # extinct checked category during the post-merge constraint pass.
            assert all(t.tone_category != src_cat for t in constrained.tones), (
                f"SP-A3 violation: extinct checked tone {src_cat!r} snapped back after merger into {dst_cat!r}"
            )
        if form_changed or constrained.tones != form.tones:
            affected += 1
        out_forms.append(constrained)

    return TonogenesisResult(
        stage="tone_merger",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(edges),
        affected_form_count=affected,
        details={
            "merged_from": src_cat,
            "merged_into": dst_cat,
            "surface_chao": dst_chao,
            "demoted_to_simple": demoted_to_simple,
            "tone_regime": new_regime.value,
        },
    )


def apply_tone_contour_drift(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    merge_probability: float = 0.25,
    branch_id: str = "branch",
    event_id: str = "ev_tone_drift",
    attested_categories: Iterable[str] | None = None,
) -> TonogenesisResult:
    """Apply Stage-3 contour drift / flip-flop or tone-box merger on a tonal lineage.

    When ``attested_categories`` is supplied or ``forms`` is non-empty, contour drift / flip-flop
    restricts selection strictly to tone categories attested (``count >= 1``) in the live lexicon
    and skips emitting a vacuous 0-hit drift when no driftable category is attested or 0 forms change.
    """
    if not inventory.is_tonal or not inventory.tone_categories:
        return TonogenesisResult(
            stage="contour_drift",
            forms=tuple(forms),
            inventory=inventory,
            edges=(),
            affected_form_count=0,
            details={"skipped": True},
        )

    local_rng = rng if rng is not None else np.random.default_rng(0)
    cats = list(inventory.tone_categories)
    tone_map = inventory.copy_tone_map()
    max_t = int(prosody_cfg.max_targets_per_tbu)
    checked_set = set(inventory.checked_tone_categories)

    do_merge = len(cats) >= 3 and float(local_rng.random()) < merge_probability
    if do_merge:
        return apply_tone_merger(
            forms,
            inventory,
            prosody_cfg,
            rng=local_rng,
            grammar=grammar,
            branch_id=branch_id,
            event_id=event_id,
            attested_categories=attested_categories,
        )

    if attested_categories is not None:
        allowed_cats = frozenset(attested_categories)
        driftable_cats = [c for c in cats if c in allowed_cats]
    elif forms:
        allowed_cats = frozenset(
            t.tone_category
            for form in forms
            for t in form.tones
            if t.tone_category is not None
        )
        driftable_cats = [c for c in cats if c in allowed_cats]
    else:
        driftable_cats = list(cats)

    if not driftable_cats:
        return TonogenesisResult(
            stage="contour_drift",
            forms=tuple(forms),
            inventory=inventory,
            edges=(),
            affected_form_count=0,
            details={"skipped": True, "reason": "no_attested_tone_categories"},
        )

    details: dict[str, str | int | float | bool | None] = {}

    # Contour drift / flip-flop: restrict to attested categories and preserve checked D constraints.
    allow_checked_contour = _allow_contour_on_checked(prosody_cfg)
    smooth_cats = [c for c in driftable_cats if c not in checked_set]
    flip_pool = (
        smooth_cats
        if (not allow_checked_contour or len(smooth_cats) >= 2)
        else driftable_cats
    )
    if len(flip_pool) >= 2 and float(local_rng.random()) < 0.45:
        pair_idx = local_rng.choice(len(flip_pool), size=2, replace=False)
        cat_a, cat_b = flip_pool[int(pair_idx[0])], flip_pool[int(pair_idx[1])]
        chao_a = tone_map.get(cat_a, "⁵⁵" if max_t >= 2 else "⁵")
        chao_b = tone_map.get(cat_b, "²¹" if max_t >= 2 else "¹")
        if chao_a == chao_b:
            chao_b = _sample_chao_for_role(
                "falling", priors, local_rng, max_targets=max_t, exclude={chao_a}
            )
        tone_map[cat_a] = chao_b
        tone_map[cat_b] = chao_a
        mutated_cats = {cat_a, cat_b}
        details = {"kind": "flip_flop", "cat_a": cat_a, "cat_b": cat_b, "new_a": chao_b, "new_b": chao_a}
    else:
        target_cat = driftable_cats[int(local_rng.integers(0, len(driftable_cats)))]
        is_checked_cat = target_cat in checked_set
        old_chao = tone_map.get(target_cat, "³³" if max_t >= 2 else "³")
        used_chaos = set(tone_map.values())
        candidate_chaos: list[tuple[str, float]] = []

        if is_checked_cat:
            # Checked categories drift strictly among level tones when allow_contour_on_checked=False,
            # or short level / 1-step tones when contour tones on checked syllables are allowed.
            checked_pool = (
                ("⁵", "⁴", "³", "²", "¹")
                if max_t == 1
                else (
                    ("⁵⁵", "⁴⁴", "³³", "²²", "¹¹", "²¹", "⁴⁵", "³⁴")
                    if allow_checked_contour
                    else ("⁵⁵", "⁴⁴", "³³", "²²", "¹¹")
                )
            )
            for chao in checked_pool:
                if len(chao) <= max_t and chao not in used_chaos:
                    candidate_chaos.append((chao, 1.0))
        elif priors is not None:
            for chao, prob in sorted(priors.tonogenesis.chao_tone_probs.items()):
                if (
                    is_chao_tone_token(chao)
                    and len(chao) <= max_t
                    and (max_t == 1 or len(chao) >= 2)
                    and chao not in used_chaos
                ):
                    candidate_chaos.append((chao, float(prob)))

        if candidate_chaos:
            weights = np.array([w for _, w in candidate_chaos], dtype=float)
            probs = weights / weights.sum()
            new_chao = candidate_chaos[int(local_rng.choice(len(candidate_chaos), p=probs))][0]
        elif is_checked_cat and not allow_checked_contour:
            return TonogenesisResult(
                stage="contour_drift",
                forms=tuple(forms),
                inventory=inventory,
                edges=(),
                affected_form_count=0,
                details={"skipped": True, "reason": "no_level_checked_slot"},
            )
        elif max_t == 1:
            unused_single = [c for c in _SINGLE_DIGIT_CHAO_TONES if c not in used_chaos]
            if unused_single:
                new_chao = unused_single[int(local_rng.integers(0, len(unused_single)))]
            else:
                alt_single = [c for c in _SINGLE_DIGIT_CHAO_TONES if c != old_chao]
                new_chao = alt_single[int(local_rng.integers(0, len(alt_single)))]
        else:
            new_chao = _sample_chao_for_role(
                "rising", priors, local_rng, max_targets=max_t, exclude=used_chaos
            )
            if new_chao == old_chao:
                new_chao = "⁵¹" if old_chao != "⁵¹" else "³⁵"
        tone_map[target_cat] = new_chao
        mutated_cats = {target_cat}
        details = {"kind": "contour_shift", "category": target_cat, "old_chao": old_chao, "new_chao": new_chao}

    new_inv = inventory.with_tonal_state(
        is_tonal=True,
        tone_categories=tuple(cats),
        tone_realization_map=tone_map,
    )

    out_forms: list[WordForm] = []
    edges: list[DerivationEdge] = []
    affected = 0
    e_idx = 0

    for form in forms:
        form_changed = False
        new_tones: list[ToneAuto] = []
        for tone in form.tones:
            if tone.tone_category in mutated_cats:
                new_chao = tone_map[tone.tone_category]
                new_targets = chao_to_targets(new_chao, max_targets=max_t)
                if tone.surface_chao != new_chao or tone.targets != new_targets:
                    form_changed = True
                    new_tones.append(
                        tone.model_copy(update={"surface_chao": new_chao, "targets": new_targets})
                    )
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
                            note=f"contour drift {tone.tone_category}: {tone.surface_chao} > {new_chao}",
                        )
                    )
                    e_idx += 1
                    continue
            new_tones.append(tone)
        candidate = (
            syllabify_word(
                form.model_copy(update={"tones": tuple(new_tones)}),
                grammar=grammar,
                stress_system=prosody_cfg.stress_system,
            )
            if form_changed
            else form
        )
        constrained, c_edges = apply_intraword_tone_constraints(
            candidate,
            new_inv,
            prosody_cfg,
            grammar=grammar,
            emit_edges=True,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=form.form_id,
            target_form_id=form.form_id,
            edge_counter_start=e_idx,
        )
        if c_edges:
            edges.extend(c_edges)
            e_idx += len(c_edges)
        if form_changed or constrained.tones != form.tones:
            affected += 1
        out_forms.append(constrained)

    if forms and affected == 0:
        return TonogenesisResult(
            stage="contour_drift",
            forms=tuple(forms),
            inventory=inventory,
            edges=(),
            affected_form_count=0,
            details={"skipped": True, "reason": "zero_affected_forms"},
        )

    return TonogenesisResult(
        stage="contour_drift",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(edges),
        affected_form_count=affected,
        details=details,
    )


# ---------------------------------------------------------------------------
# Inter-Syllabic Goldsmith Tonal Stability (REDOCK) with Positional Cap
# ---------------------------------------------------------------------------


def _chao_levels_2digit(contour: str | None) -> tuple[int, ...] | None:
    """Parse a Chao contour into a >= 2-digit pitch tuple (duplicating 1-digit level tones)."""
    if not contour or not is_chao_tone_token(contour):
        return None
    lvls = parse_chao_tone(contour)
    if not lvls:
        return None
    if len(lvls) == 1:
        return (lvls[0], lvls[0])
    return lvls


def _chao_pitch_endpoint_distance(lvls_a: tuple[int, ...], lvls_b: tuple[int, ...]) -> float:
    """2-digit Chao pitch mean + start/end endpoint distance between two tone contours."""
    mean_a = sum(lvls_a) / float(len(lvls_a))
    mean_b = sum(lvls_b) / float(len(lvls_b))
    return abs(mean_a - mean_b) + 0.5 * (
        abs(lvls_a[0] - lvls_b[0]) + abs(lvls_a[-1] - lvls_b[-1])
    )


def resolve_redocked_tone_category(
    source_contour: str | None,
    host_contour: str | None,
    tone_realization_map: Mapping[str, str] | None,
    *,
    fallback_category: str | None = None,
) -> str:
    """Map any redocked tone immediately to the nearest active category in ``tone_realization_map``.

    Uses 2-digit Chao pitch mean + endpoint distance from ``source_contour`` (or ``host_contour``
    when ``source_contour`` is absent, using ``host_contour`` as a subtle tie-breaker when both
    are present). NEVER returns the literal pseudo-category ``"REDOCKED"``.
    """
    tmap = tone_realization_map or {}
    valid_items = [
        (cat, chao)
        for cat, chao in tmap.items()
        if cat and not cat.upper().startswith("REDOCKED")
    ]
    if not valid_items and tmap:
        valid_items = [(cat, chao) for cat, chao in tmap.items() if cat]

    if valid_items:
        src_lvls = _chao_levels_2digit(source_contour)
        host_lvls = _chao_levels_2digit(host_contour)
        primary_lvls = src_lvls if src_lvls is not None else host_lvls
        if primary_lvls is not None:
            scored: list[tuple[float, float, str]] = []
            for cat, chao in valid_items:
                cand_lvls = _chao_levels_2digit(chao)
                if cand_lvls is None:
                    continue
                d_primary = _chao_pitch_endpoint_distance(primary_lvls, cand_lvls)
                d_tie = (
                    _chao_pitch_endpoint_distance(host_lvls, cand_lvls)
                    if (src_lvls is not None and host_lvls is not None)
                    else 0.0
                )
                scored.append((d_primary, d_tie, cat))
            if scored:
                scored.sort(key=lambda item: (item[0], item[1], item[2]))
                return scored[0][2]
        # Deterministic active-map fallback if contours are non-Chao / missing.
        for pref in ("A", "A1", "A2", "R1", "H", "M"):
            if any(cat == pref for cat, _ in valid_items):
                return pref
        return sorted(cat for cat, _ in valid_items)[0]

    if fallback_category and not fallback_category.upper().startswith("REDOCKED"):
        return fallback_category
    # Derive a clean non-REDOCKED default category when tone_realization_map is empty.
    ref_lvls = _chao_levels_2digit(source_contour) or _chao_levels_2digit(host_contour)
    if ref_lvls is not None:
        if ref_lvls[0] > ref_lvls[-1]:
            return "C"
        if ref_lvls[0] < ref_lvls[-1]:
            return "B"
        mean_p = sum(ref_lvls) / float(len(ref_lvls))
        return "H" if mean_p >= 4.0 else ("L" if mean_p <= 2.0 else "A")
    return "A"


def resolve_floating_tones_on_deletion(
    slots_before: Sequence[SegSlot],
    surviving_slots: Sequence[SegSlot],
    deleted_slot_ids: set[str] | frozenset[str],
    existing_tones: Sequence[ToneAuto],
    *,
    prosody_cfg: ProsodyToneConfig,
    tone_map: Mapping[str, str] | None = None,
    boundaries_before: Sequence[BoundarySlot] = (),
    morphs_before: Sequence[Morph] = (),
    prev_syllables: Sequence[DerivedSyllable] = (),
    lexical_stress_slot_id: str | None = None,
    lexical_stress_syllable_index: int | None = None,
    respect_compound_boundary: bool = True,
    inventory: PhonemeInventory | None = None,
    grammar: SyllabificationGrammar | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_redock",
    source_form_id: str = "src",
    target_form_id: str = "tgt",
    edge_counter_start: int = 0,
    emit_edges: bool = True,
) -> tuple[tuple[ToneAuto, ...], tuple[DerivationEdge, ...]]:
    """Inter-syllabic Goldsmith Tonal Stability (``EdgeTag.REDOCK``) on TBU vowel deletion.

    Any ``ToneAuto`` whose ``docked_nucleus_slot_id`` was deleted becomes floating and
    redocks onto the adjacent surviving vowel nucleus within the same ``+``-delimited
    prosodic-word domain according to ``prosody_cfg.float_dock_direction``, capping merged
    targets by ``min(prosody_cfg.max_targets_per_tbu, local_max_targets)`` and running
    ``apply_intraword_tone_constraints`` when ``inventory`` is supplied.
    """
    if not existing_tones:
        return (), ()

    orig_pos: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(slots_before)}
    surviving_ids = {s.slot_id for s in surviving_slots}

    compound_cuts = (
        {b.after_slot_index for b in boundaries_before if b.symbol == "+"}
        if respect_compound_boundary
        else set()
    )
    domain_of_pos: dict[int, int] = {}
    cur_dom = 0
    for idx in range(len(slots_before)):
        domain_of_pos[idx] = cur_dom
        if idx in compound_cuts:
            cur_dom += 1

    surviving_vowels_by_domain: dict[int, list[tuple[int, str]]] = {}
    for s in surviving_slots:
        if s.slot_id in orig_pos and get_feature_vector(s.symbol)["syllabic"] == "+":
            pos = orig_pos[s.slot_id]
            dom = domain_of_pos.get(pos, 0)
            surviving_vowels_by_domain.setdefault(dom, []).append((pos, s.slot_id))
    for dom_hosts in surviving_vowels_by_domain.values():
        dom_hosts.sort(key=lambda item: item[0])

    kept_by_host: dict[str, ToneAuto] = {}
    unattached_kept: list[ToneAuto] = []
    floating: list[tuple[int, ToneAuto]] = []

    for tone in existing_tones:
        dock = tone.docked_nucleus_slot_id
        if dock is not None and dock in deleted_slot_ids:
            floating.append((orig_pos.get(dock, 0), tone))
        elif dock is not None and dock in surviving_ids:
            kept_by_host[dock] = tone
        elif dock is None:
            unattached_kept.append(tone)

    if not floating or not surviving_vowels_by_domain:
        ordered_kept = [kept_by_host[s.slot_id] for s in surviving_slots if s.slot_id in kept_by_host]
        return tuple(ordered_kept + unattached_kept), ()

    floating.sort(key=lambda item: item[0])
    max_t = int(prosody_cfg.max_targets_per_tbu)
    tmap: Mapping[str, str] = (
        inventory.tone_realization_map
        if (inventory is not None and inventory.tone_realization_map)
        else (tone_map or {})
    )
    eff_domain: ToneDomain | None = inventory.tone_domain if inventory is not None else None
    eff_checked_cats: Sequence[str] | None = (
        inventory.checked_tone_categories if inventory is not None else None
    )

    # Compute local positional target caps AND post-deletion checked-syllable status for surviving nuclei.
    local_cap_by_host: dict[str, int] = {}
    host_is_checked: dict[str, bool] = {}
    temp_form_for_constraints: WordForm | None = None
    if surviving_slots:
        kept_old_indices = [orig_pos[s.slot_id] for s in surviving_slots if s.slot_id in orig_pos]
        surv_bounds = adjust_boundaries_for_kept_indices(
            boundaries_before, kept_old_indices, kept_slots=surviving_slots
        )
        morph_by_id: dict[str, Morph] = {m.morph_id: m for m in morphs_before}
        morph_ids = tuple(dict.fromkeys(s.morph_id for s in surviving_slots))
        temp_morphs = tuple(
            morph_by_id[mid]
            if mid in morph_by_id
            else Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=MorphRole.ROOT)
            for mid in morph_ids
        )
        temp_base = WordForm(
            form_id=target_form_id,
            variety_id="V0",
            concept_id="C0",
            slots=tuple(surviving_slots),
            boundaries=surv_bounds,
            morphs=temp_morphs,
            tones=(),
            lexical_stress_slot_id=lexical_stress_slot_id,
            lexical_stress_syllable_index=lexical_stress_syllable_index,
            etymon_id="ETY_0",
        )
        if prev_syllables:
            temp_base = temp_base.model_copy(update={"syllables": tuple(prev_syllables)})
        temp_form_for_constraints = syllabify_word(
            temp_base,
            grammar=grammar,
            stress_system=prosody_cfg.stress_system,
        )
        surv_slot_by_id = {s.slot_id: s for s in temp_form_for_constraints.slots}
        for dom_syls in _group_syllables_by_compound_domain(temp_form_for_constraints):
            dlen = len(dom_syls)
            for spos, syl in enumerate(dom_syls):
                if syl.nucleus_slot_ids:
                    nid = syl.nucleus_slot_ids[0]
                    host_is_checked[nid] = is_checked_syllable(syl, surv_slot_by_id)
                    if prosody_cfg.enforce_contour_crowding_simplification:
                        local_cap_by_host[nid] = local_max_targets_for_syllable(
                            syl, dlen, spos, surv_slot_by_id
                        )
    if inventory is None and prosody_cfg.enforce_contour_crowding_simplification and surviving_slots:
        # Preserve legacy inventory=None non-final vs final cap when no tone_map is supplied.
        if not tmap:
            surv_by_id = {s.slot_id: s for s in surviving_slots}
            for _dom, dom_hosts in surviving_vowels_by_domain.items():
                dlen = len(dom_hosts)
                for h_idx, (_pos, sid) in enumerate(dom_hosts):
                    is_final = h_idx == dlen - 1
                    is_long = get_feature_vector(surv_by_id[sid].symbol)["long"] == "+"
                    local_cap_by_host[sid] = 3 if (is_final or is_long) else 2

    def realize_targets(targets: tuple[ToneLevel, ...], cap: int) -> str:
        seq_key = "".join(targets)
        if seq_key in tmap and is_chao_tone_token(tmap[seq_key]):
            cand = _ensure_canonical_chao(tmap[seq_key], max_targets=max_t)
            if len(cand) <= max_t and (cap > 1 or len(set(cand)) == 1):
                return cand
        if len(targets) == 1:
            return _canonical_level_chao(targets[0], max_targets=max_t)
        return _ensure_canonical_chao(
            realize_tone_autosegment(targets, max_targets=max(2 if max_t >= 2 else 1, cap)),
            max_targets=max_t,
        )

    assignments_by_host: dict[str, tuple[int, list[tuple[int, ToneAuto]]]] = {}
    for del_idx, fl_tone in floating:
        dom = domain_of_pos.get(del_idx, 0)
        dom_hosts = surviving_vowels_by_domain.get(dom, ())
        if not dom_hosts:
            continue
        left_hosts = [(pos, sid) for pos, sid in dom_hosts if pos < del_idx]
        right_hosts = [(pos, sid) for pos, sid in dom_hosts if pos > del_idx]

        chosen_host: tuple[int, str] | None = None
        if prosody_cfg.float_dock_direction == "left":
            if left_hosts:
                chosen_host = left_hosts[-1]
            elif right_hosts:
                chosen_host = right_hosts[0]
        else:
            if right_hosts:
                chosen_host = right_hosts[0]
            elif left_hosts:
                chosen_host = left_hosts[-1]

        if chosen_host is None:
            continue

        host_pos, host_slot_id = chosen_host
        if host_slot_id not in assignments_by_host:
            assignments_by_host[host_slot_id] = (host_pos, [])
        assignments_by_host[host_slot_id][1].append((del_idx, fl_tone))

    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start

    for host_slot_id, (host_pos, assigned_floats) in sorted(
        assignments_by_host.items(), key=lambda kv: kv[1][0]
    ):
        assigned_floats.sort(key=lambda item: item[0])
        left_floats = [(pos, fl) for pos, fl in assigned_floats if pos < host_pos]
        right_floats = [(pos, fl) for pos, fl in assigned_floats if pos > host_pos]
        existing_host_tone = kept_by_host.get(host_slot_id)

        combined: list[ToneLevel] = []
        for _, fl in left_floats:
            combined.extend(fl.targets)
        if existing_host_tone is not None:
            combined.extend(existing_host_tone.targets)
        for _, fl in right_floats:
            combined.extend(fl.targets)

        host_cap = min(max_t, local_cap_by_host.get(host_slot_id, max_t))
        host_checked = host_is_checked.get(host_slot_id, False)
        norm_targets = normalize_tone_targets(tuple(combined), max_targets=host_cap)
        new_chao = realize_targets(norm_targets, host_cap)

        if existing_host_tone is not None:
            host_cat = (
                existing_host_tone.tone_category
                if (
                    existing_host_tone.tone_category
                    and not existing_host_tone.tone_category.upper().startswith("REDOCKED")
                )
                else None
            )
            if tmap:
                snapped = snap_tone_to_active_inventory(
                    new_chao,
                    is_checked_syllable=host_checked,
                    tone_realization_map=tmap,
                    tone_domain=eff_domain,
                    checked_tone_categories=eff_checked_cats,
                    preferred_category=host_cat,
                )
                if snapped is None:
                    kept_by_host.pop(host_slot_id, None)
                    target_tone_id = existing_host_tone.tone_id
                else:
                    new_cat, new_chao = snapped
                    norm_targets = chao_to_targets(new_chao, max_targets=max_t)
                    kept_by_host[host_slot_id] = existing_host_tone.model_copy(
                        update={
                            "targets": norm_targets,
                            "surface_chao": new_chao,
                            "tone_category": new_cat,
                        }
                    )
                    target_tone_id = existing_host_tone.tone_id
            else:
                contour_changed = (
                    norm_targets != existing_host_tone.targets
                    or new_chao != existing_host_tone.surface_chao
                )
                if contour_changed or host_cat is None:
                    new_cat = resolve_redocked_tone_category(
                        new_chao,
                        existing_host_tone.surface_chao,
                        tmap,
                        fallback_category=host_cat,
                    )
                else:
                    new_cat = host_cat
                kept_by_host[host_slot_id] = existing_host_tone.model_copy(
                    update={
                        "targets": norm_targets,
                        "surface_chao": new_chao,
                        "tone_category": new_cat,
                    }
                )
                target_tone_id = existing_host_tone.tone_id
        else:
            primary_fl = assigned_floats[0][1]
            prim_cat = (
                primary_fl.tone_category
                if (
                    primary_fl.tone_category
                    and not primary_fl.tone_category.upper().startswith("REDOCKED")
                )
                else None
            )
            if tmap:
                query_fl = (
                    primary_fl.surface_chao
                    if (len(assigned_floats) == 1 and primary_fl.surface_chao is not None)
                    else new_chao
                )
                snapped = snap_tone_to_active_inventory(
                    query_fl,
                    is_checked_syllable=host_checked,
                    tone_realization_map=tmap,
                    tone_domain=eff_domain,
                    checked_tone_categories=eff_checked_cats,
                    preferred_category=prim_cat,
                )
                if snapped is None:
                    target_tone_id = primary_fl.tone_id
                else:
                    cat_out, chao_out = snapped
                    norm_targets = chao_to_targets(chao_out, max_targets=max_t)
                    kept_by_host[host_slot_id] = primary_fl.model_copy(
                        update={
                            "docked_nucleus_slot_id": host_slot_id,
                            "targets": norm_targets,
                            "surface_chao": chao_out,
                            "tone_category": cat_out,
                        }
                    )
                    target_tone_id = primary_fl.tone_id
            else:
                can_reuse_primary = (
                    len(assigned_floats) == 1
                    and primary_fl.surface_chao is not None
                    and len(primary_fl.surface_chao) <= max_t
                    and (
                        host_cap > 1
                        or len(set(parse_chao_tone(primary_fl.surface_chao))) == 1
                    )
                )
                if can_reuse_primary and primary_fl.surface_chao is not None:
                    chao_out = _ensure_canonical_chao(primary_fl.surface_chao, max_targets=max_t)
                    cat_out = prim_cat or resolve_redocked_tone_category(chao_out, None, tmap)
                else:
                    chao_out = new_chao
                    cat_out = resolve_redocked_tone_category(
                        new_chao,
                        primary_fl.surface_chao,
                        tmap,
                        fallback_category=prim_cat,
                    )
                kept_by_host[host_slot_id] = primary_fl.model_copy(
                    update={
                        "docked_nucleus_slot_id": host_slot_id,
                        "targets": norm_targets,
                        "surface_chao": chao_out,
                        "tone_category": cat_out,
                    }
                )
                target_tone_id = primary_fl.tone_id

        if emit_edges:
            for _, fl_tone in assigned_floats:
                edges.append(
                    DerivationEdge(
                        edge_id=f"{event_id}_r{edge_idx:04d}",
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.REDOCK,
                        source_form_id=source_form_id,
                        target_form_id=target_form_id,
                        source_slot_ids=(
                            (fl_tone.docked_nucleus_slot_id,)
                            if fl_tone.docked_nucleus_slot_id
                            else ()
                        ),
                        target_slot_ids=(host_slot_id,),
                        source_tone_ids=(fl_tone.tone_id,),
                        target_tone_ids=(target_tone_id,),
                        note=f"Goldsmith floating tone {fl_tone.tone_id} redocked {prosody_cfg.float_dock_direction} onto {host_slot_id}",
                    )
                )
                edge_idx += 1

    ordered_tones = [kept_by_host[s.slot_id] for s in surviving_slots if s.slot_id in kept_by_host]
    final_tones = tuple(ordered_tones + unattached_kept)

    if inventory is not None and temp_form_for_constraints is not None and final_tones:
        constrained_form, c_edges = apply_intraword_tone_constraints(
            temp_form_for_constraints.model_copy(update={"tones": final_tones}),
            inventory,
            prosody_cfg,
            grammar=grammar,
            emit_edges=emit_edges,
            branch_id=branch_id,
            event_id=event_id,
            source_form_id=source_form_id,
            target_form_id=target_form_id,
            edge_counter_start=edge_idx,
        )
        final_tones = constrained_form.tones
        if emit_edges and c_edges:
            edges.extend(c_edges)
            edge_idx += len(c_edges)

    return final_tones, tuple(edges)


def build_tone_constraint_config(
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
) -> dict[str, Any]:
    """Build the standardized 14-key JSON-serializable tone-constraint config dict (CR-B4 / SP-17.1c)."""
    tmap = dict(inventory.tone_realization_map) if inventory.is_tonal else {}
    checked_cats = list(inventory.checked_tone_categories) if inventory.is_tonal else []
    checked_open_map = (
        dict(sorted(inventory.checked_opening_map.items()))
        if inventory.is_tonal
        else {}
    )
    checked_chao_tones = sorted(
        {
            str(tmap[c]).strip()
            for c in checked_cats
            if c in tmap and str(tmap[c]).strip()
        }
    )
    checked_open_chao_map: dict[str, str] = {}
    if inventory.is_tonal and tmap:
        for chk_cat, open_cat in sorted(checked_open_map.items()):
            chk_chao = str(tmap.get(chk_cat, "")).strip()
            open_chao = str(tmap.get(open_cat, "")).strip()
            if chk_chao and open_chao:
                checked_open_chao_map[chk_chao] = open_chao
        checked_set_cfg = set(checked_cats)
        smooth_cats_cfg = [
            c for c in inventory.tone_categories
            if c not in checked_set_cfg and str(tmap.get(c, "")).strip()
        ]
        fallback_smooth_chao = str(tmap[smooth_cats_cfg[0]]).strip() if smooth_cats_cfg else ""
        if fallback_smooth_chao:
            for chk_cat in checked_cats:
                chk_chao = str(tmap.get(chk_cat, "")).strip()
                if chk_chao and chk_chao not in checked_open_chao_map:
                    checked_open_chao_map[chk_chao] = fallback_smooth_chao

    allow_contour_on_checked = _allow_contour_on_checked(prosody_cfg)
    minor_presyllable_neutral = bool(
        prosody_cfg.keep_reduced_presyllables_toneless
        and inventory.is_tonal
        and not is_equipollent_syllable_tone_system(inventory.tone_domain, tmap)
    )
    return {
        "float_dock_direction": str(prosody_cfg.float_dock_direction),
        "max_targets_per_tbu": int(prosody_cfg.max_targets_per_tbu),
        "affix_tone_policy": inventory.affix_tone_policy.value,
        "sandhi_regime": inventory.sandhi_regime.value if inventory.is_tonal else SandhiRegime.NONE.value,
        "allow_contour_on_checked": allow_contour_on_checked,
        "minor_presyllable_neutral": minor_presyllable_neutral,
        "checked_tone_categories": checked_cats,
        "checked_opening_map": checked_open_map,
        "checked_opening_chao_map": dict(sorted(checked_open_chao_map.items())),
        "checked_chao_tones": checked_chao_tones,
        "tone_regime": inventory.tone_regime.value,
        "tone_domain": inventory.tone_domain.value,
        "enforce_checked_syllable_licensing": bool(prosody_cfg.enforce_checked_syllable_licensing),
        "enforce_ocp_and_sandhi": bool(prosody_cfg.enforce_ocp_and_sandhi),
    }


def build_registrogenesis_tone_split_maps(
    *,
    pre_tone_map: Mapping[str, str],
    post_tone_map: Mapping[str, str],
    pre_checked_tone_categories: Sequence[str] | None = None,
    pre_tone_regime: ToneRegime | None = None,
    post_tone_regime: ToneRegime | None = None,
    post_tone_domain: ToneDomain | None = None,
    max_targets: int = 3,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build exact Chao-level ``(tone_split_H, tone_split_L)`` maps for ``REGISTROGENESIS_ONSET`` DSL (CR-B4).

    Matches ``apply_onset_registrogenesis_to_form`` 1-to-1:
    - ``tone_split_H`` maps each pre-split Chao tone (and ``Ø`` / optional ``Ø@checked``)
      to its post-split High-register (Series 1 / voiceless-or-implosive-onset) Chao tone.
    - ``tone_split_L`` maps each pre-split Chao tone (and ``Ø`` / optional ``Ø@checked``)
      to its post-split Low-register (Series 2 / voiced-onset) Chao tone.
    - When two pre-split categories share the same surface Chao value and one is a checked
      category, qualifies the checked entry as ``<chao>@checked``.
    """
    clean_pre = {str(k): str(v).strip() for k, v in pre_tone_map.items() if str(v).strip()}
    clean_post = {str(k): str(v).strip() for k, v in post_tone_map.items() if str(v).strip()}
    if not clean_post:
        return {}, {}

    split_h: dict[str, str] = {}
    split_l: dict[str, str] = {}

    is_denovo_simple = (
        post_tone_regime is ToneRegime.SIMPLE
        or (not clean_pre and set(clean_post) <= {"H", "L"})
    )
    if is_denovo_simple:
        h_chao = clean_post.get("H")
        l_chao = clean_post.get("L")
        if h_chao:
            split_h["Ø"] = _ensure_canonical_chao(h_chao, max_targets=max_targets) if max_targets >= 2 else h_chao
        if l_chao:
            split_l["Ø"] = _ensure_canonical_chao(l_chao, max_targets=max_targets) if max_targets >= 2 else l_chao
        elif h_chao:
            split_l["Ø"] = "Ø"
        return split_h, split_l

    eff_max_t = int(max_targets)

    def _resolve_target(
        base_cat: str,
        old_chao: str | None,
        *,
        is_low: bool,
        is_checked: bool,
    ) -> str:
        clean_base = (
            base_cat[:-1]
            if (len(base_cat) >= 2 and base_cat[-1] in ("1", "2"))
            else base_cat
        )
        cand = f"{clean_base}{'2' if is_low else '1'}"
        if cand in clean_post:
            return _ensure_canonical_chao(clean_post[cand], max_targets=eff_max_t)
        if base_cat in clean_post:
            return _ensure_canonical_chao(clean_post[base_cat], max_targets=eff_max_t)
        snapped = snap_tone_to_active_inventory(
            cand
            if cand in DEFAULT_STAGE2_CHAO
            else (old_chao if old_chao else ("²¹" if is_low else "⁵⁵")),
            is_checked_syllable=is_checked,
            tone_realization_map=clean_post,
            tone_domain=post_tone_domain,
        )
        if snapped is not None:
            return _ensure_canonical_chao(snapped[1], max_targets=eff_max_t)
        return _ensure_canonical_chao(next(iter(clean_post.values())), max_targets=eff_max_t)

    pre_checked = set(pre_checked_tone_categories or ()) | {
        c for c in clean_pre if _is_checked_tone_category_name(c)
    }
    chao_counts = Counter(clean_pre.values())

    for cat in sorted(clean_pre):
        old_chao = clean_pre[cat]
        is_chk = cat in pre_checked
        key = f"{old_chao}@checked" if (chao_counts[old_chao] > 1 and is_chk) else old_chao
        split_h[key] = _resolve_target(cat, old_chao, is_low=False, is_checked=is_chk)
        split_l[key] = _resolve_target(cat, old_chao, is_low=True, is_checked=is_chk)

    # Toneless syllables (Ø) — matches apply_onset_registrogenesis_to_form lines 3297-3312.
    if (
        "L1" in clean_post
        or "L2" in clean_post
        or pre_tone_regime is ToneRegime.SIMPLE
    ):
        default_smooth_base = "L"
    else:
        default_smooth_base = "A"
    split_h["Ø"] = _resolve_target(default_smooth_base, None, is_low=False, is_checked=False)
    split_l["Ø"] = _resolve_target(default_smooth_base, None, is_low=True, is_checked=False)
    if "D1" in clean_post or "D2" in clean_post:
        d_h = _resolve_target("D", None, is_low=False, is_checked=True)
        d_l = _resolve_target("D", None, is_low=True, is_checked=True)
        if d_h != split_h["Ø"] or d_l != split_l["Ø"]:
            split_h["Ø@checked"] = d_h
            split_l["Ø@checked"] = d_l

    return split_h, split_l


def sample_standalone_stress_shift(
    current_stress: StressSystem,
    inventory: PhonemeInventory,
    rng: np.random.Generator,
) -> StressSystem | None:
    """Sample a diachronic stress-system shift on atonal or ``ToneRegime.SIMPLE`` lineages."""
    if inventory.is_tonal and inventory.tone_regime is ToneRegime.COMPLEX:
        return None
    choices, probs = _STANDALONE_STRESS_TRANSITIONS.get(
        current_stress,
        _STANDALONE_STRESS_TRANSITIONS["none"],
    )
    return choices[int(rng.choice(len(choices), p=probs))]


def evaluate_syllable_grammar_drift(
    forms: Iterable[WordForm],
    current_grammar: SyllabificationGrammar,
    *,
    recent_coda_deletion: bool = False,
    recent_vowel_syncope: bool = False,
) -> SyllabificationGrammar:
    """Evolve ``SyllabificationGrammar`` onset/coda limits after coda deletion or vowel syncope."""
    form_list = tuple(forms)
    if not form_list:
        return current_grammar

    new_max_onset = current_grammar.max_onset
    new_max_coda = current_grammar.max_coda

    if recent_coda_deletion and current_grammar.max_coda >= 1:
        total_syls = 0
        closed_syls = 0
        complex_coda_syls = 0
        for form in form_list:
            syls = (
                form.syllables
                if form.syllables
                else syllabify_word(form, grammar=current_grammar).syllables
            )
            for syl in syls:
                total_syls += 1
                coda_len = len(syl.coda_slot_ids)
                if coda_len >= 1:
                    closed_syls += 1
                if coda_len >= 2:
                    complex_coda_syls += 1
        if total_syls > 0:
            if current_grammar.max_coda >= 2 and complex_coda_syls == 0:
                new_max_coda = 1
            elif current_grammar.max_coda == 1 and closed_syls == 0:
                new_max_coda = 0

    if recent_vowel_syncope:
        if current_grammar.max_coda == 0:
            # Apocope (V > Ø / V C _ #) or medial syncope (V > Ø / V C _ C V) in an open-syllable
            # language introduces single-consonant codas (CVC / VC.CV), expanding max_coda 0 -> 1.
            coda_trigger_forms = 0
            for form in form_list:
                vs = find_phonotactic_violations(form.slots, form.boundaries, current_grammar)
                if any(
                    (v["kind"] == "coda_cluster" and len(v["slot_indices"]) >= 1)
                    or (v["kind"] == "medial_cluster" and len(v["slot_indices"]) == 2)
                    for v in vs
                ):
                    coda_trigger_forms += 1
                    if coda_trigger_forms >= 2:
                        new_max_coda = 1
                        break

        probe_grammar = (
            current_grammar.with_limits(max_coda=new_max_coda)
            if new_max_coda != current_grammar.max_coda
            else current_grammar
        )
        if current_grammar.max_onset == 1:
            for form in form_list:
                if any(
                    v["kind"] in ("onset_cluster", "medial_cluster")
                    for v in find_phonotactic_violations(form.slots, form.boundaries, probe_grammar)
                ):
                    new_max_onset = 2
                    break

    if new_max_onset == current_grammar.max_onset and new_max_coda == current_grammar.max_coda:
        return current_grammar
    return current_grammar.with_limits(max_onset=new_max_onset, max_coda=new_max_coda)


def collect_attested_tone_categories(
    lexemes: Mapping[str, Any],
    declared_tone_map: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return tone categories actually attested across ``lexemes`` (citation forms ∪ paradigm cells).

    When ``declared_tone_map`` is supplied, categories present in ``declared_tone_map`` follow its
    declaration order, followed by any additional attested categories in sorted order.
    """
    attested: set[str] = set()
    for entry in lexemes.values():
        for wf in entry.citation_forms:
            for t in wf.tones:
                if t.tone_category:
                    attested.add(t.tone_category)
        if entry.paradigm is not None:
            for cell in entry.paradigm.cells:
                for t in cell.form.tones:
                    if t.tone_category:
                        attested.add(t.tone_category)
    if declared_tone_map:
        ordered = [c for c in declared_tone_map if c in attested]
        extras = sorted(c for c in attested if c not in declared_tone_map)
        return tuple(ordered + extras)
    return tuple(sorted(attested))


__all__ = [
    "DEFAULT_STAGE1_CHAO",
    "DEFAULT_STAGE1_TARGETS",
    "DEFAULT_STAGE2_CHAO",
    "DEFAULT_STAGE2_TARGETS",
    "LexicalTonePreconditions",
    "TonogenesisResult",
    "adjust_boundaries_for_kept_indices",
    "apply_coda_tonogenesis",
    "apply_coda_tonogenesis_to_form",
    "apply_intraword_tone_constraints",
    "apply_onset_registrogenesis",
    "apply_onset_registrogenesis_to_form",
    "apply_tone_contour_drift",
    "apply_tone_merger",
    "apply_tonoexodus",
    "apply_tonoexodus_to_form",
    "build_registrogenesis_onset_mapping",
    "build_registrogenesis_tone_split_maps",
    "build_stage1_tone_map",
    "build_stage2_tone_map",
    "build_tone_constraint_config",
    "chao_to_targets",
    "classify_syllable_role",
    "collect_attested_tone_categories",
    "compute_lexical_tone_preconditions",
    "compute_prosody_ctmc_hazards",
    "devoice_obstruent_for_registrogenesis",
    "enforce_tone_domain_invariants",
    "evaluate_syllable_grammar_drift",
    "initialize_system_wide_tones",
    "is_checked_syllable",
    "is_equipollent_syllable_tone_system",
    "is_overt_nonlexicalized_affix_morph",
    "is_reduced_minor_presyllable",
    "is_true_privative_zero_tone_system",
    "local_max_targets_for_syllable",
    "reconcile_checked_tones_on_form",
    "resolve_affix_tone",
    "resolve_floating_tones_on_deletion",
    "resolve_redocked_tone_category",
    "sample_standalone_stress_shift",
    "select_coda_tonogenesis_target_regime",
    "snap_tone_to_active_inventory",
]
