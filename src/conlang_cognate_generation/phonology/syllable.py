"""Deterministic derived syllabification (O/M/N/C), stress assignment, and tone linking.

Syllable structure in SynthPhylo is strictly derived from the linear skeletal slot
spine (``WordForm.slots``) and morphological boundaries (``WordForm.boundaries``):

- Unfused ``+`` compound boundaries partition the word into independent prosodic-word
  domains (never crossed by onset maximization or stress windows).
- Unfused ``-`` affix boundaries are transparent by default, allowing heterosyllabic
  onset maximization across ``-`` (e.g. ``k a t - a`` -> ``[k a] [t - a]``).
- Fused boundaries (removed from ``WordForm.boundaries``) resyllabify seamlessly.
- Every syllable deterministically receives ``onset_slot_ids``, ``medial_slot_ids``,
  ``nucleus_slot_ids``, ``coda_slot_ids``, ``heavy``, ``stressed``, and ``tone_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from conlang_cognate_generation.phonology.features import (
    BIPA_INVENTORY,
    FeatureVector,
    canonicalize_bipa_token,
    get_feature_vector,
)
from conlang_cognate_generation.schemas.word_state import (
    DerivedSyllable,
    SegSlot,
    WordForm,
)

StressSystem = Literal["initial", "penultimate", "final", "weight_sensitive", "none"]
SyllableRole = Literal["onset", "medial", "nucleus", "coda"]

DEFAULT_MEDIAL_GLIDES: Final[frozenset[str]] = frozenset({"j", "w", "ɥ", "ɰ"})
DEFAULT_MEDIAL_LIQUIDS: Final[frozenset[str]] = frozenset({"l", "r", "ɾ", "ɹ", "ɻ", "ʎ", "ɭ"})


@dataclass(frozen=True, slots=True)
class SyllabificationGrammar:
    """Declarative syllabification and prosodic-boundary visibility grammar."""

    max_onset: int = 2
    max_coda: int = 2
    allow_medial_glide: bool = True
    allow_medial_liquid: bool = False
    allowed_medial_symbols: frozenset[str] | None = None
    compound_boundary_opaque: bool = True
    affix_boundary_transparent: bool = True
    sonority_sequencing: bool = True
    allow_syllabic_sonorant_nucleus: bool = True

    def __post_init__(self) -> None:
        if self.max_onset < 0:
            raise ValueError(f"max_onset must be >= 0, got {self.max_onset}")
        if self.max_coda < 0:
            raise ValueError(f"max_coda must be >= 0, got {self.max_coda}")

    def medial_symbols(self) -> frozenset[str]:
        """Return the set of canonical BIPA symbols permitted in the medial (M) slot."""
        if self.allowed_medial_symbols is not None:
            return frozenset(canonicalize_bipa_token(s) for s in self.allowed_medial_symbols)
        allowed: set[str] = set()
        if self.allow_medial_glide:
            allowed.update(DEFAULT_MEDIAL_GLIDES)
        if self.allow_medial_liquid:
            allowed.update(DEFAULT_MEDIAL_LIQUIDS)
        return frozenset(allowed)

    def is_medial_segment(self, symbol: str) -> bool:
        """Return True iff ``symbol`` can occupy a syllable medial (M) slot."""
        canon = symbol if symbol in BIPA_INVENTORY else canonicalize_bipa_token(symbol)
        if self.allowed_medial_symbols is not None:
            return canon in self.medial_symbols()
        if self.allow_medial_glide and canon in DEFAULT_MEDIAL_GLIDES:
            return True
        if self.allow_medial_liquid and canon in DEFAULT_MEDIAL_LIQUIDS:
            return True
        fv = _fast_fv(canon)
        if self.allow_medial_glide and fv["syllabic"] == "-" and fv["consonantal"] == "-" and fv["sonorant"] == "+":
            return True
        if (
            self.allow_medial_liquid
            and fv["syllabic"] == "-"
            and fv["consonantal"] == "+"
            and fv["sonorant"] == "+"
            and fv["nasal"] == "-"
        ):
            return True
        return False


def _fast_fv(symbol: str) -> FeatureVector:
    fv = BIPA_INVENTORY.get(symbol)
    return fv if fv is not None else get_feature_vector(symbol)


def _compute_sonority_rank(fv: FeatureVector) -> int:
    if fv["syllabic"] == "+":
        return 7
    if fv["sonorant"] == "+":
        if fv["consonantal"] == "-":
            return 6  # glides
        if fv["nasal"] == "+":
            return 4  # nasals
        return 5  # liquids & approximants
    # Obstruents and laryngeals
    if fv["continuant"] == "+":
        return 3 if fv["voice"] == "+" else 2
    if fv["consonantal"] == "-":
        return 2  # glottal stop / laryngeal
    return 1 if fv["voice"] == "+" else 0


_SONORITY_CACHE: Final[dict[str, int]] = {
    sym: _compute_sonority_rank(fv) for sym, fv in BIPA_INVENTORY.items()
}


def sonority_rank(symbol: str) -> int:
    """Return an ordinal sonority rank (0 = voiceless stop .. 7 = vowel)."""
    cached = _SONORITY_CACHE.get(symbol)
    if cached is not None:
        return cached
    return _compute_sonority_rank(get_feature_vector(symbol))


def _is_licit_onset_cluster(
    cluster: list[SegSlot],
    grammar: SyllabificationGrammar,
    *,
    allow_s_appendix: bool = False,
) -> bool:
    """Check whether a consonant sequence can serve as a syllable's pre-nuclear O(+M)."""
    k = len(cluster)
    if k == 0:
        return True
    if k > grammar.max_onset:
        return False
    if k == 1:
        return True

    # Two or more segments: optionally allow trailing medial glide/liquid, or rising sonority.
    ranks = [sonority_rank(slot.symbol) for slot in cluster]
    if not grammar.sonority_sequencing:
        return True

    # Strictly rising sonority (e.g. stop/fricative + liquid/glide, or obstruent + nasal/glide).
    if all(ranks[i] < ranks[i + 1] for i in range(k - 1)):
        # Require at least a 2-step rise OR final medial segment when k == 2.
        if k == 2:
            if grammar.is_medial_segment(cluster[-1].symbol) and ranks[0] <= 5:
                return True
            return (ranks[1] - ranks[0]) >= 2
        return grammar.is_medial_segment(cluster[-1].symbol)

    # Word-initial sibilant + stop appendix (e.g. #st, #sp, #sk); intervocalic VsCV splits V.sCV -> Vs.CV.
    if allow_s_appendix:
        first_fv = get_feature_vector(cluster[0].symbol)
        if (
            first_fv["coronal"] == "+"
            and first_fv["strident"] == "+"
            and first_fv["continuant"] == "+"
            and first_fv["voice"] == "-"
        ):
            if k == 2 and ranks[1] <= 1:
                return True
            if k == 3 and ranks[1] <= 1 and ranks[2] >= 5:
                return True

    return False


def _split_onset_and_medial(
    pre_nuclear: list[SegSlot],
    grammar: SyllabificationGrammar,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Partition pre-nuclear slots into ``(onset_slot_ids, medial_slot_ids)``."""
    if len(pre_nuclear) <= 1:
        return (tuple(s.slot_id for s in pre_nuclear), ())

    # Peel trailing medial glide/liquid(s) while keeping at least one onset consonant.
    split_idx = len(pre_nuclear)
    while split_idx > 1 and grammar.is_medial_segment(pre_nuclear[split_idx - 1].symbol):
        # Avoid peeling if the preceding segment has equal or higher sonority (e.g. w + j -> keep j as medial).
        prev_rank = sonority_rank(pre_nuclear[split_idx - 2].symbol)
        curr_rank = sonority_rank(pre_nuclear[split_idx - 1].symbol)
        if prev_rank <= curr_rank:
            split_idx -= 1
            # Normally at most 1 medial slot unless glide follows liquid.
            if len(pre_nuclear) - split_idx >= 1 and curr_rank < 6:
                break
        else:
            break

    onset_ids = tuple(s.slot_id for s in pre_nuclear[:split_idx])
    medial_ids = tuple(s.slot_id for s in pre_nuclear[split_idx:])
    return onset_ids, medial_ids


def _pick_stressed_index(
    heavy_flags: list[bool],
    stress_system: StressSystem,
) -> int | None:
    """Choose the primary-stressed syllable index within one prosodic-word domain."""
    n = len(heavy_flags)
    if n == 0 or stress_system == "none":
        return None
    if n == 1:
        return 0
    if stress_system == "initial":
        return 0
    if stress_system == "final":
        return n - 1
    if stress_system == "penultimate":
        return max(0, n - 2)
    if stress_system == "weight_sensitive":
        # Classical quantity-sensitive rule:
        # - 2 syllables: final if heavy while penult is light, else penult (initial).
        # - 3+ syllables: penult if heavy, else antepenult (Latin-style).
        if n == 2:
            return 1 if (heavy_flags[1] and not heavy_flags[0]) else 0
        return (n - 2) if heavy_flags[n - 2] else (n - 3)
    raise ValueError(f"Unknown stress_system: {stress_system!r}")


def _domain_spans(
    form: WordForm,
    grammar: SyllabificationGrammar,
) -> list[tuple[int, int]]:
    """Split ``form.slots`` into half-open ``[start, end)`` prosodic-word domain spans."""
    n = len(form.slots)
    cut_points: list[int] = []
    for boundary in form.boundaries:
        if boundary.symbol == "+" and grammar.compound_boundary_opaque:
            cut_points.append(boundary.after_slot_index + 1)
        elif boundary.symbol == "-" and not grammar.affix_boundary_transparent:
            cut_points.append(boundary.after_slot_index + 1)

    spans: list[tuple[int, int]] = []
    start = 0
    for cut in sorted(set(cut_points)):
        if start < cut < n:
            spans.append((start, cut))
            start = cut
    if start < n:
        spans.append((start, n))
    return spans


def _syllabify_domain(
    domain_slots: list[SegSlot],
    grammar: SyllabificationGrammar,
    stress_system: StressSystem,
    docked_tone_by_slot: dict[str, str],
    start_syllable_index: int,
) -> list[DerivedSyllable]:
    """Syllabify one prosodic-word domain losslessly into ``DerivedSyllable``s."""
    # 1. Identify syllable nuclei (every +syllabic slot).
    nucleus_positions = [
        idx
        for idx, slot in enumerate(domain_slots)
        if _fast_fv(slot.symbol)["syllabic"] == "+"
    ]

    # Fallback when a domain has no vowel (e.g. consonantal clitic or extreme erosion).
    if not nucleus_positions:
        if grammar.allow_syllabic_sonorant_nucleus:
            best_idx = max(
                range(len(domain_slots)),
                key=lambda i: (sonority_rank(domain_slots[i].symbol), -i),
            )
            nucleus_positions = [best_idx]
        else:
            nucleus_positions = [len(domain_slots) // 2]

    num_syls = len(nucleus_positions)
    pre_nuclears: list[list[SegSlot]] = [[] for _ in range(num_syls)]
    codas: list[list[SegSlot]] = [[] for _ in range(num_syls)]

    # Leading consonants before the first nucleus attach to syllable 0's pre-nuclear span.
    first_nuc = nucleus_positions[0]
    pre_nuclears[0] = domain_slots[:first_nuc]

    # Partition each intervocalic consonant cluster using Maximal Onset Principle (MOP).
    for k in range(num_syls - 1):
        left_nuc = nucleus_positions[k]
        right_nuc = nucleus_positions[k + 1]
        cluster = domain_slots[left_nuc + 1 : right_nuc]
        m = len(cluster)
        if m == 0:
            continue

        # Maximize onset length <= min(m, grammar.max_onset) subject to licit onset & coda bounds.
        best_onset_len = 0
        max_try = min(m, grammar.max_onset)
        for cand_len in range(max_try, 0, -1):
            cand_onset = cluster[m - cand_len :]
            if _is_licit_onset_cluster(cand_onset, grammar):
                best_onset_len = cand_len
                break

        # If coda would exceed max_coda and max_onset > 0, still prefer a single onset consonant
        # (guaranteed licit whenever max_onset >= 1).
        if best_onset_len == 0 and grammar.max_onset >= 1 and m >= 1:
            best_onset_len = 1

        split_at = m - best_onset_len
        codas[k] = cluster[:split_at]
        pre_nuclears[k + 1] = cluster[split_at:]

    # Trailing consonants after the last nucleus attach to the last syllable's coda.
    last_nuc = nucleus_positions[-1]
    codas[-1] = domain_slots[last_nuc + 1 :]

    # Compute syllable weight (`heavy`) and stress.
    heavy_flags: list[bool] = []
    for k, nuc_pos in enumerate(nucleus_positions):
        nuc_fv = _fast_fv(domain_slots[nuc_pos].symbol)
        is_heavy = (len(codas[k]) >= 1) or (nuc_fv["long"] == "+")
        heavy_flags.append(is_heavy)

    stressed_idx = _pick_stressed_index(heavy_flags, stress_system)

    # Assemble DerivedSyllable records.
    syllables: list[DerivedSyllable] = []
    for k, nuc_pos in enumerate(nucleus_positions):
        onset_ids, medial_ids = _split_onset_and_medial(pre_nuclears[k], grammar)
        nuc_slot = domain_slots[nuc_pos]
        coda_ids = tuple(s.slot_id for s in codas[k])
        tone_id = docked_tone_by_slot.get(nuc_slot.slot_id)
        syllables.append(
            DerivedSyllable(
                syllable_index=start_syllable_index + k,
                onset_slot_ids=onset_ids,
                medial_slot_ids=medial_ids,
                nucleus_slot_ids=(nuc_slot.slot_id,),
                coda_slot_ids=coda_ids,
                stressed=(k == stressed_idx),
                tone_id=tone_id,
                heavy=heavy_flags[k],
            )
        )
    return syllables


def syllabify_word(
    form: WordForm,
    grammar: SyllabificationGrammar | None = None,
    stress_system: StressSystem = "penultimate",
) -> WordForm:
    """Deterministically recompute ``WordForm.syllables`` over ``form.slots`` and ``form.boundaries``.

    - Unfused ``+`` compound boundaries separate independent prosodic-word domains.
    - Unfused ``-`` affix boundaries allow heterosyllabic onset maximization across ``-``.
    - Links each syllable's ``tone_id`` to any ``ToneAuto`` docked on its nucleus slot.
    """
    gram = grammar if grammar is not None else SyllabificationGrammar()
    docked_tone_by_slot: dict[str, str] = {}
    for tone in form.tones:
        if tone.docked_nucleus_slot_id is not None and tone.docked_nucleus_slot_id not in docked_tone_by_slot:
            docked_tone_by_slot[tone.docked_nucleus_slot_id] = tone.tone_id

    derived: list[DerivedSyllable] = []
    for start, end in _domain_spans(form, gram):
        domain_slots = list(form.slots[start:end])
        domain_syls = _syllabify_domain(
            domain_slots=domain_slots,
            grammar=gram,
            stress_system=stress_system,
            docked_tone_by_slot=docked_tone_by_slot,
            start_syllable_index=len(derived),
        )
        derived.extend(domain_syls)

    return form.model_copy(update={"syllables": tuple(derived)})


def slot_syllable_map(
    form: WordForm,
) -> dict[str, tuple[DerivedSyllable, SyllableRole]]:
    """Map each ``slot_id`` in ``form`` to ``(DerivedSyllable, role)``."""
    mapping: dict[str, tuple[DerivedSyllable, SyllableRole]] = {}
    for syl in form.syllables:
        for sid in syl.onset_slot_ids:
            mapping[sid] = (syl, "onset")
        for sid in syl.medial_slot_ids:
            mapping[sid] = (syl, "medial")
        for sid in syl.nucleus_slot_ids:
            mapping[sid] = (syl, "nucleus")
        for sid in syl.coda_slot_ids:
            mapping[sid] = (syl, "coda")
    return mapping


__all__ = [
    "DEFAULT_MEDIAL_GLIDES",
    "DEFAULT_MEDIAL_LIQUIDS",
    "StressSystem",
    "SyllabificationGrammar",
    "SyllableRole",
    "slot_syllable_map",
    "sonority_rank",
    "syllabify_word",
]
