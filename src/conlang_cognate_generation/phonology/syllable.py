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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from conlang_cognate_generation.phonology.features import (
    BIPA_INVENTORY,
    FeatureVector,
    canonicalize_bipa_token,
    get_feature_vector,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivedSyllable,
    MorphRole,
    SegSlot,
    WordForm,
)

StressSystem = Literal["initial", "penultimate", "final", "weight_sensitive", "lexical", "none"]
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
    medial_glide_only: bool = False
    licensed_onset_classes: tuple[str, ...] = ()
    allow_initial_geminates: bool = False

    def __post_init__(self) -> None:
        if self.max_onset < 0:
            raise ValueError(f"max_onset must be >= 0, got {self.max_onset}")
        if self.max_coda < 0:
            raise ValueError(f"max_coda must be >= 0, got {self.max_coda}")

    def with_limits(
        self,
        *,
        max_onset: int | None = None,
        max_coda: int | None = None,
        allow_initial_geminates: bool | None = None,
        allow_medial_glide: bool | None = None,
    ) -> SyllabificationGrammar:
        """Return a copy of this grammar with updated ``max_onset`` / ``max_coda`` bounds."""
        return SyllabificationGrammar(
            max_onset=self.max_onset if max_onset is None else int(max_onset),
            max_coda=self.max_coda if max_coda is None else int(max_coda),
            allow_medial_glide=(
                self.allow_medial_glide
                if allow_medial_glide is None
                else bool(allow_medial_glide)
            ),
            allow_medial_liquid=self.allow_medial_liquid,
            allowed_medial_symbols=self.allowed_medial_symbols,
            compound_boundary_opaque=self.compound_boundary_opaque,
            affix_boundary_transparent=self.affix_boundary_transparent,
            sonority_sequencing=self.sonority_sequencing,
            allow_syllabic_sonorant_nucleus=self.allow_syllabic_sonorant_nucleus,
            medial_glide_only=self.medial_glide_only,
            licensed_onset_classes=self.licensed_onset_classes,
            allow_initial_geminates=(
                self.allow_initial_geminates
                if allow_initial_geminates is None
                else bool(allow_initial_geminates)
            ),
        )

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
        canon = symbol if (type(symbol) is str and symbol in BIPA_INVENTORY) else canonicalize_bipa_token(symbol)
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
_IS_SYLLABIC_CACHE: Final[dict[str, bool]] = {
    sym: (fv["syllabic"] == "+") for sym, fv in BIPA_INVENTORY.items()
}
_IS_LONG_CACHE: Final[dict[str, bool]] = {
    sym: (fv["long"] == "+") for sym, fv in BIPA_INVENTORY.items()
}


def sonority_rank(symbol: str) -> int:
    """Return an ordinal sonority rank (0 = voiceless stop .. 7 = vowel)."""
    cached = _SONORITY_CACHE.get(symbol)
    if cached is not None:
        return cached
    return _compute_sonority_rank(get_feature_vector(symbol))


def _is_licit_onset_cluster(
    cluster: Sequence[SegSlot],
    grammar: SyllabificationGrammar,
    *,
    allow_s_appendix: bool = False,
) -> bool:
    """Check whether a consonant sequence can serve as a syllable's pre-nuclear O(+M)."""
    k = len(cluster)
    if k == 0:
        return True
    # Strict medial_glide_only regime (e.g. Sinosphere CGV: pj, kw, lj; never pr/pl/km/pm/ks/st).
    strict_glide_only = grammar.medial_glide_only or (
        "medial_glide_only" in grammar.licensed_onset_classes
    )
    if strict_glide_only:
        if k == 2 and grammar.allow_medial_glide:
            s0 = cluster[0].symbol
            s1 = cluster[1].symbol
            r0 = sonority_rank(s0)
            r1 = sonority_rank(s1)
            if (
                r0 <= 5
                and r1 == 6
                and s0 not in ("h", "ʔ", "ɦ")
                and grammar.is_medial_segment(s1)
            ):
                return True
        return False

    # Allow 2-slot C + medial glide (CGV: pj, kw, lj) when allow_medial_glide is enabled,
    # even when max_onset == 1 (e.g. Sinosphere O + M syllable templates).
    if k == 2 and grammar.max_onset == 1 and grammar.allow_medial_glide:
        r0 = sonority_rank(cluster[0].symbol)
        r1 = sonority_rank(cluster[1].symbol)
        if r0 <= 5 and r1 == 6 and grammar.is_medial_segment(cluster[1].symbol):
            return True
    if k > grammar.max_onset:
        return False
    if k == 1:
        return True

    # Two or more segments: enforce licensed onset clusters & SSP.
    ranks = [sonority_rank(slot.symbol) for slot in cluster]
    if not grammar.sonority_sequencing:
        return True

    # Strictly rising sonority:
    # - For k == 2: license obstruent/sonorant + glide (ranks[1] == 6) OR obstruent + liquid
    #   (ranks[0] <= 3, ranks[1] == 5). Stop + nasal (.km-, .pm-) and stop + fricative (.ks-)
    #   remain heterosyllabic (C1.C2) unless explicitly licensed by grammar.licensed_onset_classes.
    if all(ranks[i] < ranks[i + 1] for i in range(k - 1)):
        if k == 2:
            c1_sym = cluster[0].symbol
            c2_sym = cluster[1].symbol
            if ranks[1] == 6 and ranks[0] <= 5 and grammar.is_medial_segment(c2_sym):
                return True
            if ranks[1] == 5 and ranks[0] <= 3 and c1_sym not in ("h", "ʔ", "ɦ"):
                return True
            if (
                ranks[1] == 4
                and ranks[0] <= 3
                and c1_sym not in ("h", "ʔ", "ɦ")
                and "obstruent_nasal" in grammar.licensed_onset_classes
            ):
                return True
            return False
        # k >= 3: require final medial glide/liquid and non-laryngeal obstruent-headed rise.
        return (
            ranks[0] <= 3
            and cluster[0].symbol not in ("h", "ʔ", "ɦ")
            and ranks[-1] >= 5
            and grammar.is_medial_segment(cluster[-1].symbol)
        )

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


def _is_licit_coda_cluster(
    cluster: Sequence[SegSlot],
    grammar: SyllabificationGrammar,
) -> bool:
    """Check whether a consonant sequence can serve as a syllable's coda."""
    k = len(cluster)
    if k == 0:
        return True
    if k > grammar.max_coda:
        return False
    if k == 1 or not grammar.sonority_sequencing:
        return True
    ranks = [sonority_rank(slot.symbol) for slot in cluster]
    return all(ranks[i] > ranks[i + 1] for i in range(k - 1))


def _split_onset_and_medial(
    pre_nuclear: Sequence[SegSlot],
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
    *,
    lexical_target_index: int | None = None,
) -> int | None:
    """Choose the primary-stressed syllable index within one prosodic-word domain."""
    n = len(heavy_flags)
    if n == 0 or stress_system == "none":
        return None
    if n == 1:
        return 0
    if stress_system == "lexical":
        if lexical_target_index is not None:
            return max(0, min(n - 1, int(lexical_target_index)))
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


def _domain_spans_from_parts(
    n_slots: int,
    boundaries: Sequence[BoundarySlot],
    grammar: SyllabificationGrammar,
) -> list[tuple[int, int]]:
    """Split ``[0, n_slots)`` into half-open ``[start, end)`` prosodic-word domain spans."""
    cut_points: list[int] = []
    for boundary in boundaries:
        if boundary.symbol == "+" and grammar.compound_boundary_opaque:
            cut_points.append(boundary.after_slot_index + 1)
        elif boundary.symbol == "-" and not grammar.affix_boundary_transparent:
            cut_points.append(boundary.after_slot_index + 1)

    spans: list[tuple[int, int]] = []
    start = 0
    for cut in sorted(set(cut_points)):
        if start < cut < n_slots:
            spans.append((start, cut))
            start = cut
    if start < n_slots:
        spans.append((start, n_slots))
    return spans


def _domain_spans(
    form: WordForm,
    grammar: SyllabificationGrammar,
) -> list[tuple[int, int]]:
    """Split ``form.slots`` into half-open ``[start, end)`` prosodic-word domain spans."""
    return _domain_spans_from_parts(len(form.slots), form.boundaries, grammar)


def _syllabify_domain(
    domain_slots: Sequence[SegSlot],
    grammar: SyllabificationGrammar,
    stress_system: StressSystem,
    docked_tone_by_slot: dict[str, str],
    start_syllable_index: int,
    *,
    lexical_stress_slot_id: str | None = None,
    lexical_stress_syllable_index: int | None = None,
    prev_stressed_slot_ids: frozenset[str] = frozenset(),
) -> list[DerivedSyllable]:
    """Syllabify one prosodic-word domain losslessly into ``DerivedSyllable``s."""
    # 1. Identify syllable nuclei (every +syllabic slot).
    is_syl_get = _IS_SYLLABIC_CACHE.get
    nucleus_positions: list[int] = []
    for idx, slot in enumerate(domain_slots):
        s_flag = is_syl_get(slot.symbol)
        if s_flag is None:
            s_flag = _fast_fv(slot.symbol)["syllabic"] == "+"
        if s_flag:
            nucleus_positions.append(idx)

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
    pre_nuclears: list[Sequence[SegSlot]] = [() for _ in range(num_syls)]
    codas: list[Sequence[SegSlot]] = [() for _ in range(num_syls)]

    # Leading consonants before the first nucleus attach to syllable 0's pre-nuclear span.
    first_nuc = nucleus_positions[0]
    pre_nuclears[0] = domain_slots[:first_nuc]

    # Partition each intervocalic consonant cluster using Maximal Onset Principle (MOP).
    max_onset = grammar.max_onset
    eff_max_onset = max_onset + (1 if (max_onset == 1 and grammar.allow_medial_glide) else 0)
    for k in range(num_syls - 1):
        left_nuc = nucleus_positions[k]
        right_nuc = nucleus_positions[k + 1]
        m = right_nuc - left_nuc - 1
        if m == 0:
            continue
        cluster = domain_slots[left_nuc + 1 : right_nuc]

        # Iter-6 A3.2: Morphosyllabic tone-boundary preservation (e.g. omnisyllabic_contour
        # after EVT_FUSION on `f j o n ³¹ + j u ³⁵`): when two distinct morphs carry distinct
        # docked syllable tones, never pull morph 1's coda consonant rightward across its tone
        # boundary into morph 2's onset (`f j o ³¹ n j u ³⁵`).
        if docked_tone_by_slot:
            left_nuc_slot = domain_slots[left_nuc]
            right_nuc_slot = domain_slots[right_nuc]
            if (
                left_nuc_slot.morph_id != right_nuc_slot.morph_id
                and left_nuc_slot.slot_id in docked_tone_by_slot
                and right_nuc_slot.slot_id in docked_tone_by_slot
            ):
                morph_break = 0
                while morph_break < m and cluster[morph_break].morph_id == left_nuc_slot.morph_id:
                    morph_break += 1
                left_part = cluster[:morph_break]
                right_part = cluster[morph_break:]
                if (
                    all(s.morph_id != left_nuc_slot.morph_id for s in right_part)
                    and len(left_part) <= grammar.max_coda
                    and len(right_part) >= 1
                    and (
                        len(right_part) == 1
                        or _is_licit_onset_cluster(right_part, grammar)
                    )
                ):
                    codas[k] = left_part
                    pre_nuclears[k + 1] = right_part
                    continue

        if m == 1:
            if max_onset >= 1:
                pre_nuclears[k + 1] = cluster
            else:
                codas[k] = cluster
            continue

        # Maximize onset length <= min(m, eff_max_onset) subject to licit onset & coda bounds.
        best_onset_len = 0
        max_try = m if m < eff_max_onset else eff_max_onset
        for cand_len in range(max_try, 0, -1):
            if cand_len == 1 or _is_licit_onset_cluster(cluster[m - cand_len :], grammar):
                best_onset_len = cand_len
                break

        # If coda would exceed max_coda and max_onset > 0, still prefer a single onset consonant
        # (guaranteed licit whenever max_onset >= 1).
        if best_onset_len == 0 and max_onset >= 1:
            best_onset_len = 1

        split_at = m - best_onset_len
        codas[k] = cluster[:split_at]
        pre_nuclears[k + 1] = cluster[split_at:]

    # Trailing consonants after the last nucleus attach to the last syllable's coda.
    last_nuc = nucleus_positions[-1]
    codas[-1] = domain_slots[last_nuc + 1 :]

    # Compute syllable weight (`heavy`) and stress.
    is_long_get = _IS_LONG_CACHE.get
    heavy_flags: list[bool] = []
    for k, nuc_pos in enumerate(nucleus_positions):
        if codas[k]:
            heavy_flags.append(True)
        else:
            l_flag = is_long_get(domain_slots[nuc_pos].symbol)
            if l_flag is None:
                l_flag = _fast_fv(domain_slots[nuc_pos].symbol)["long"] == "+"
            heavy_flags.append(l_flag)

    lexical_target_idx: int | None = None
    if stress_system == "lexical":
        if lexical_stress_slot_id is not None:
            for k, nuc_pos in enumerate(nucleus_positions):
                if domain_slots[nuc_pos].slot_id == lexical_stress_slot_id:
                    lexical_target_idx = k
                    break
        if lexical_target_idx is None and prev_stressed_slot_ids:
            for k, nuc_pos in enumerate(nucleus_positions):
                if domain_slots[nuc_pos].slot_id in prev_stressed_slot_ids:
                    lexical_target_idx = k
                    break
        if lexical_target_idx is None and lexical_stress_syllable_index is not None:
            # Surviving-adjacent fallback if the stressed vowel deleted.
            rel_idx = lexical_stress_syllable_index - start_syllable_index
            lexical_target_idx = max(0, min(num_syls - 1, rel_idx))

    stressed_idx = _pick_stressed_index(
        heavy_flags,
        stress_system,
        lexical_target_index=lexical_target_idx,
    )

    # Assemble DerivedSyllable records.
    syllables: list[DerivedSyllable] = []
    new_ds = _fast_derived_syllable
    tone_get = docked_tone_by_slot.get
    for k, nuc_pos in enumerate(nucleus_positions):
        pn = pre_nuclears[k]
        n_pn = len(pn)
        if n_pn == 0:
            onset_ids: tuple[str, ...] = ()
            medial_ids: tuple[str, ...] = ()
        elif n_pn == 1:
            onset_ids = (pn[0].slot_id,)
            medial_ids = ()
        else:
            onset_ids, medial_ids = _split_onset_and_medial(pn, grammar)
        nuc_slot = domain_slots[nuc_pos]
        coda = codas[k]
        n_coda = len(coda)
        if n_coda == 0:
            coda_ids: tuple[str, ...] = ()
        elif n_coda == 1:
            coda_ids = (coda[0].slot_id,)
        else:
            coda_ids = tuple(s.slot_id for s in coda)
        syllables.append(
            new_ds(
                start_syllable_index + k,
                onset_ids,
                medial_ids,
                (nuc_slot.slot_id,),
                coda_ids,
                k == stressed_idx,
                tone_get(nuc_slot.slot_id),
                heavy_flags[k],
            )
        )
    return syllables


_OBJ_NEW = object.__new__
_OBJ_SETATTR = object.__setattr__
_DERIVED_SYL_FIELDS_SET: set[str] = set(DerivedSyllable.model_fields.keys())


def _fast_derived_syllable(
    syllable_index: int,
    onset_slot_ids: tuple[str, ...],
    medial_slot_ids: tuple[str, ...],
    nucleus_slot_ids: tuple[str, ...],
    coda_slot_ids: tuple[str, ...],
    stressed: bool,
    tone_id: str | None,
    heavy: bool,
) -> DerivedSyllable:
    """Fast zero-overhead Pydantic v2 constructor for already-validated ``DerivedSyllable``."""
    m = _OBJ_NEW(DerivedSyllable)
    _OBJ_SETATTR(
        m,
        "__dict__",
        {
            "syllable_index": syllable_index,
            "onset_slot_ids": onset_slot_ids,
            "medial_slot_ids": medial_slot_ids,
            "nucleus_slot_ids": nucleus_slot_ids,
            "coda_slot_ids": coda_slot_ids,
            "stressed": stressed,
            "tone_id": tone_id,
            "heavy": heavy,
        },
    )
    _OBJ_SETATTR(m, "__pydantic_fields_set__", _DERIVED_SYL_FIELDS_SET)
    _OBJ_SETATTR(m, "__pydantic_extra__", None)
    _OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


def _fast_update_word_form_syllables(
    form: WordForm,
    derived_tuple: tuple[DerivedSyllable, ...],
    *,
    lexical_stress_slot_id: str | None = None,
    lexical_stress_syllable_index: int | None = None,
    update_lexical: bool = False,
) -> WordForm:
    """Return ``form`` with updated ``syllables`` (and optional lexical stress) via fast clone."""
    if not update_lexical:
        if form.syllables == derived_tuple:
            return form
        m = _OBJ_NEW(WordForm)
        d = form.__dict__.copy()
        d["syllables"] = derived_tuple
        _OBJ_SETATTR(m, "__dict__", d)
        fset = form.__pydantic_fields_set__
        _OBJ_SETATTR(
            m,
            "__pydantic_fields_set__",
            fset if "syllables" in fset else (fset | {"syllables"}),
        )
        _OBJ_SETATTR(m, "__pydantic_extra__", None)
        _OBJ_SETATTR(m, "__pydantic_private__", None)
        return m
    if (
        form.syllables == derived_tuple
        and form.lexical_stress_slot_id == lexical_stress_slot_id
        and form.lexical_stress_syllable_index == lexical_stress_syllable_index
    ):
        return form
    m = _OBJ_NEW(WordForm)
    d = form.__dict__.copy()
    d["syllables"] = derived_tuple
    d["lexical_stress_slot_id"] = lexical_stress_slot_id
    d["lexical_stress_syllable_index"] = lexical_stress_syllable_index
    _OBJ_SETATTR(m, "__dict__", d)
    fset = form.__pydantic_fields_set__.copy()
    fset.update(("syllables", "lexical_stress_slot_id", "lexical_stress_syllable_index"))
    _OBJ_SETATTR(m, "__pydantic_fields_set__", fset)
    _OBJ_SETATTR(m, "__pydantic_extra__", None)
    _OBJ_SETATTR(m, "__pydantic_private__", None)
    return m


_DEFAULT_SYLLABLE_GRAMMAR = SyllabificationGrammar()


def syllabify_word(
    form: WordForm,
    grammar: SyllabificationGrammar | None = None,
    stress_system: StressSystem = "penultimate",
) -> WordForm:
    """Deterministically recompute ``WordForm.syllables`` over ``form.slots`` and ``form.boundaries``.

    - Unfused ``+`` compound boundaries separate independent prosodic-word domains.
    - Unfused ``-`` affix boundaries allow heterosyllabic onset maximization across ``-``.
    - Links each syllable's ``tone_id`` to any ``ToneAuto`` docked on its nucleus slot.
    - In ``stress_system == "lexical"`` mode, preserves each word's stored stressed nucleus
      slot (shifting cleanly to an adjacent surviving syllable if the stressed vowel deletes).
    """
    gram = grammar if grammar is not None else _DEFAULT_SYLLABLE_GRAMMAR
    docked_tone_by_slot: dict[str, str] = {}
    if form.tones:
        for tone in form.tones:
            if tone.docked_nucleus_slot_id is not None and tone.docked_nucleus_slot_id not in docked_tone_by_slot:
                docked_tone_by_slot[tone.docked_nucleus_slot_id] = tone.tone_id

    prev_stressed_nucs: frozenset[str] = (
        frozenset(
            syl.nucleus_slot_ids[0]
            for syl in form.syllables
            if syl.stressed and syl.nucleus_slot_ids
        )
        if (stress_system == "lexical" and form.syllables)
        else frozenset()
    )

    if not form.boundaries:
        derived = _syllabify_domain(
            domain_slots=form.slots,
            grammar=gram,
            stress_system=stress_system,
            docked_tone_by_slot=docked_tone_by_slot,
            start_syllable_index=0,
            lexical_stress_slot_id=form.lexical_stress_slot_id,
            lexical_stress_syllable_index=form.lexical_stress_syllable_index,
            prev_stressed_slot_ids=prev_stressed_nucs,
        )
        derived_tuple = tuple(derived)
        if stress_system == "lexical":
            first_st = next((s for s in derived_tuple if s.stressed and s.nucleus_slot_ids), None)
            if first_st is not None:
                return _fast_update_word_form_syllables(
                    form,
                    derived_tuple,
                    lexical_stress_slot_id=first_st.nucleus_slot_ids[0],
                    lexical_stress_syllable_index=first_st.syllable_index,
                    update_lexical=True,
                )
        return _fast_update_word_form_syllables(form, derived_tuple)

    derived_all: list[DerivedSyllable] = []
    for start, end in _domain_spans(form, gram):
        domain_syls = _syllabify_domain(
            domain_slots=form.slots[start:end],
            grammar=gram,
            stress_system=stress_system,
            docked_tone_by_slot=docked_tone_by_slot,
            start_syllable_index=len(derived_all),
            lexical_stress_slot_id=form.lexical_stress_slot_id,
            lexical_stress_syllable_index=form.lexical_stress_syllable_index,
            prev_stressed_slot_ids=prev_stressed_nucs,
        )
        derived_all.extend(domain_syls)

    derived_all_tuple = tuple(derived_all)
    if stress_system == "lexical":
        first_st = next((s for s in derived_all_tuple if s.stressed and s.nucleus_slot_ids), None)
        if first_st is not None:
            return _fast_update_word_form_syllables(
                form,
                derived_all_tuple,
                lexical_stress_slot_id=first_st.nucleus_slot_ids[0],
                lexical_stress_syllable_index=first_st.syllable_index,
                update_lexical=True,
            )
    return _fast_update_word_form_syllables(form, derived_all_tuple)


def _is_final_stress_system(stress_system: str | StressSystem | None) -> bool:
    """Return True iff ``stress_system`` denotes word-final stress (rightmost compound head)."""
    if stress_system is None:
        return False
    return getattr(stress_system, "value", stress_system) == "final"


def primary_stressed_syllable_index(
    form: WordForm,
    stress_system: str | StressSystem | None = None,
) -> int | None:
    """Return the 0-based ``syllable_index`` of the primary stressed syllable in ``form``, or ``None``.

    For multi-domain ``+`` compounds, selects the rightmost stressed domain when
    ``stress_system == "final"`` (matching ``cldf_writer.apply_stress_mark_to_form_tokens``)
    and the leftmost stressed domain otherwise (default ``None`` preserves leftmost behavior).
    """
    syls = reversed(form.syllables) if _is_final_stress_system(stress_system) else form.syllables
    for syl in syls:
        if syl.stressed:
            return int(syl.syllable_index)
    return None


def primary_stressed_vowel_index(
    form: WordForm,
    stress_system: str | StressSystem | None = None,
) -> int | None:
    """Return the 0-based ordinal among syllabic vowel slots of the primary stressed nucleus, or ``None``.

    Invariant to hiatus (``VV`` = 2 syllables) vs. diphthong (``VV`` = 1 syllable) conventions.
    For multi-domain ``+`` compounds, selects the rightmost stressed domain when
    ``stress_system == "final"`` (matching ``cldf_writer.apply_stress_mark_to_form_tokens``)
    and the leftmost stressed domain otherwise (default ``None`` preserves leftmost behavior).
    """
    stressed_sid: str | None = None
    syls = reversed(form.syllables) if _is_final_stress_system(stress_system) else form.syllables
    for syl in syls:
        if syl.stressed and syl.nucleus_slot_ids:
            stressed_sid = syl.nucleus_slot_ids[0]
            break
    if stressed_sid is None:
        return None
    v_ord = 0
    for slot in form.slots:
        if _fast_fv(slot.symbol)["syllabic"] == "+":
            if slot.slot_id == stressed_sid:
                return v_ord
            v_ord += 1
    return None


def all_stressed_syllable_indices(form: WordForm) -> tuple[int, ...]:
    """Return all 0-based stressed ``syllable_index`` values on ``form``, sorted ascending."""
    return tuple(sorted(int(syl.syllable_index) for syl in form.syllables if syl.stressed))


def all_stressed_vowel_indices(form: WordForm) -> tuple[int, ...]:
    """Return all 0-based syllabic-vowel ordinals of stressed nuclei on ``form``, sorted ascending."""
    stressed_sids = {
        syl.nucleus_slot_ids[0]
        for syl in form.syllables
        if syl.stressed and syl.nucleus_slot_ids
    }
    if not stressed_sids:
        return ()
    indices: list[int] = []
    v_ord = 0
    for slot in form.slots:
        if _fast_fv(slot.symbol)["syllabic"] == "+":
            if slot.slot_id in stressed_sids:
                indices.append(v_ord)
            v_ord += 1
    return tuple(indices)


def absorb_fused_vowelless_toned_coda_remnants(form: WordForm) -> WordForm:
    """Absorb fused vowelless post-nuclear coda remnant morphs into their toned host morph (Iter-13 2.2).

    Prevents ``V T C`` serialization splits (e.g. ``k ʊ ⁴⁴ mʲ i ⁴⁴ n`` instead of
    ``k ʊ ⁴⁴ mʲ i n ⁴⁴``) when a fused suffix loses its vowel via apocope and survives
    solely as a coda consonant on a toned syllable. Absorbs a morph ``M_rem`` into
    ``M_host`` **only** when all 5 Opus #334 invariants hold:

    1. ``M_rem`` has no ``+syllabic`` slot left in ``form.slots``;
    2. There is no ``BoundarySlot`` in ``form.boundaries`` separating ``M_rem`` from ``M_host``;
    3. All of ``M_rem``'s slots lie in ``syl.coda_slot_ids`` of one syllable ``syl`` whose
       nucleus slot has ``morph_id == M_host``;
    4. That syllable ``syl`` carries a docked tone;
    5. All of ``M_rem``'s slots sit strictly to the RIGHT of ``syl``'s nucleus (prefixal onset
       remnants such as ``*s-`` remain separate).

    Non-tonal forms (Condition 4) and overt-boundary forms (Condition 2) are returned unchanged.
    """
    if not form.tones or len(form.morphs) < 2 or not form.syllables:
        return form

    docked_nucs = {
        t.docked_nucleus_slot_id
        for t in form.tones
        if t.docked_nucleus_slot_id is not None
    }
    if not docked_nucs and not any(syl.tone_id is not None for syl in form.syllables):
        return form

    slot_pos: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(form.slots)}
    morph_by_id = {m.morph_id: m for m in form.morphs}
    boundary_after: set[int] = {b.after_slot_index for b in form.boundaries}
    coda_syl_by_slot: dict[str, DerivedSyllable] = {}
    for syl in form.syllables:
        for sid in syl.coda_slot_ids:
            coda_syl_by_slot[sid] = syl

    slots_by_morph: dict[str, list[int]] = {}
    for idx, sl in enumerate(form.slots):
        slots_by_morph.setdefault(sl.morph_id, []).append(idx)

    # First collect candidate (rem_morph_id -> (host_morph_id, nuc_idx, max_rem_idx)).
    candidates: dict[str, tuple[str, int, int]] = {}
    for m in form.morphs:
        rem_indices = slots_by_morph.get(m.morph_id)
        if not rem_indices:
            continue
        # Condition 1: no +syllabic slot left in M_rem.
        if any(_fast_fv(form.slots[i].symbol)["syllabic"] == "+" for i in rem_indices):
            continue
        # Condition 3: every slot of M_rem lies in coda_slot_ids of ONE syllable syl.
        target_syl: DerivedSyllable | None = None
        all_same_coda_syl = True
        for i in rem_indices:
            csyl = coda_syl_by_slot.get(form.slots[i].slot_id)
            if csyl is None:
                all_same_coda_syl = False
                break
            if target_syl is None:
                target_syl = csyl
            elif csyl.syllable_index != target_syl.syllable_index:
                all_same_coda_syl = False
                break
        if not all_same_coda_syl or target_syl is None or not target_syl.nucleus_slot_ids:
            continue
        nuc_sid = target_syl.nucleus_slot_ids[0]
        nuc_idx = slot_pos[nuc_sid]
        host_morph_id = form.slots[nuc_idx].morph_id
        if host_morph_id == m.morph_id:
            continue
        # Never absorb a ROOT morph into an affix morph.
        host_morph = morph_by_id.get(host_morph_id)
        if (
            m.role is MorphRole.ROOT
            and host_morph is not None
            and host_morph.role not in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        ):
            continue
        # Condition 4: host syllable carries a docked tone.
        if target_syl.tone_id is None and nuc_sid not in docked_nucs:
            continue
        # Condition 5: strictly to the RIGHT of the host nucleus.
        min_rem = rem_indices[0]
        max_rem = rem_indices[-1]
        if min_rem <= nuc_idx:
            continue
        # Condition 2: no BoundarySlot separating host nucleus from M_rem's slots.
        if any(nuc_idx <= b_pos < max_rem for b_pos in boundary_after):
            continue
        candidates[m.morph_id] = (host_morph_id, nuc_idx, max_rem)

    if not candidates:
        return form

    # Contiguity guard: accept a candidate only if every slot strictly between nuc_idx and
    # max_rem will belong to host_morph_id after absorption (preventing discontinuous slices).
    remap: dict[str, str] = {mid: info[0] for mid, info in candidates.items()}
    changed_filter = True
    while changed_filter and remap:
        changed_filter = False
        for mid in list(remap):
            host_mid, nuc_idx, max_rem = candidates[mid]
            for k in range(nuc_idx, max_rem + 1):
                eff_k = remap.get(form.slots[k].morph_id, form.slots[k].morph_id)
                if eff_k != host_mid:
                    remap.pop(mid, None)
                    changed_filter = True
                    break

    if not remap:
        return form

    # Final full-form contiguity verification before mutating.
    seen_runs: set[str] = set()
    prev_mid: str | None = None
    for sl in form.slots:
        eff_mid = remap.get(sl.morph_id, sl.morph_id)
        if eff_mid != prev_mid:
            if eff_mid in seen_runs:
                return form
            seen_runs.add(eff_mid)
            prev_mid = eff_mid

    new_slots = tuple(
        sl.model_copy(update={"morph_id": remap[sl.morph_id]})
        if sl.morph_id in remap
        else sl
        for sl in form.slots
    )
    absorbed_mids = set(remap)
    new_morphs = tuple(m for m in form.morphs if m.morph_id not in absorbed_mids)
    if not new_morphs:
        return form
    new_boundaries = tuple(
        b.model_copy(
            update={
                "left_morph_id": new_slots[b.after_slot_index].morph_id,
                "right_morph_id": new_slots[b.after_slot_index + 1].morph_id,
            }
        )
        if (b.left_morph_id in absorbed_mids or b.right_morph_id in absorbed_mids)
        else b
        for b in form.boundaries
    )
    return form.model_copy(
        update={
            "slots": new_slots,
            "morphs": new_morphs,
            "boundaries": new_boundaries,
        }
    )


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


def is_skeleton_licit_for_grammar(
    skeleton: str,
    grammar: SyllabificationGrammar,
) -> bool:
    """Return True iff CV ``skeleton`` respects ``grammar`` onset, medial, and coda bounds."""
    if not skeleton or "V" not in skeleton or any(ch not in {"C", "V"} for ch in skeleton):
        return False
    # Ban 3+ consecutive vowel hiatus runs (VVV+) in root/coinage skeletons across all presets.
    if "VVV" in skeleton:
        return False
    max_ons = max(1, int(grammar.max_onset))
    max_cod = max(0, int(grammar.max_coda))

    first_v = skeleton.find("V")
    last_v = skeleton.rfind("V")
    if first_v > max_ons:
        return False
    if (len(skeleton) - 1 - last_v) > max_cod:
        return False

    med_limit = max_ons + max_cod
    run = 0
    for ch in skeleton[first_v + 1 : last_v]:
        if ch == "C":
            run += 1
            if run > med_limit:
                return False
        else:
            run = 0
    return True


def find_phonotactic_violations(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    grammar: SyllabificationGrammar,
) -> list[dict[str, Any]]:
    """Identify onset, medial, and coda cluster violations within each prosodic-word domain."""
    if not slots:
        return []

    violations: list[dict[str, Any]] = []
    med_limit = grammar.max_onset + grammar.max_coda
    eff_max_onset = grammar.max_onset + (
        1 if (grammar.max_onset == 1 and grammar.allow_medial_glide) else 0
    )
    eff_med_limit = eff_max_onset + grammar.max_coda

    for start, end in _domain_spans_from_parts(len(slots), boundaries, grammar):
        nuc_indices = [
            i for i in range(start, end) if _fast_fv(slots[i].symbol)["syllabic"] == "+"
        ]
        if not nuc_indices:
            run_indices = tuple(range(start, end))
            if (
                not grammar.allow_initial_geminates
                and run_indices
                and _fast_fv(slots[run_indices[0]].symbol)["syllabic"] == "-"
                and _fast_fv(slots[run_indices[0]].symbol)["long"] == "+"
            ):
                violations.append(
                    {
                        "kind": "initial_geminate",
                        "slot_indices": (run_indices[0],),
                        "excess_count": 1,
                    }
                )
            if len(run_indices) > grammar.max_onset:
                violations.append(
                    {
                        "kind": "onset_cluster",
                        "slot_indices": run_indices,
                        "excess_count": len(run_indices) - grammar.max_onset,
                    }
                )
            continue

        onset_indices = tuple(range(start, nuc_indices[0]))
        if onset_indices:
            if not grammar.allow_initial_geminates:
                first_fv = _fast_fv(slots[onset_indices[0]].symbol)
                if first_fv["syllabic"] == "-" and first_fv["long"] == "+":
                    violations.append(
                        {
                            "kind": "initial_geminate",
                            "slot_indices": (onset_indices[0],),
                            "excess_count": 1,
                        }
                    )
            onset_slots = [slots[i] for i in onset_indices]
            licit_cgv = (
                len(onset_slots) == 2
                and grammar.max_onset == 1
                and grammar.allow_medial_glide
                and _is_licit_onset_cluster(onset_slots, grammar, allow_s_appendix=True)
            )
            if not licit_cgv:
                len_excess = len(onset_slots) - grammar.max_onset
                sonority_bad = (
                    grammar.sonority_sequencing
                    and len(onset_slots) >= 2
                    and not _is_licit_onset_cluster(onset_slots, grammar, allow_s_appendix=True)
                )
                if len_excess > 0 or sonority_bad:
                    violations.append(
                        {
                            "kind": "onset_cluster",
                            "slot_indices": onset_indices,
                            "excess_count": max(1, len_excess),
                        }
                    )

        for idx in range(len(nuc_indices) - 1):
            med_indices = tuple(range(nuc_indices[idx] + 1, nuc_indices[idx + 1]))
            if not med_indices:
                continue
            med_slots = [slots[i] for i in med_indices]
            len_excess = len(med_slots) - med_limit
            has_licit_split = False
            if len(med_slots) <= eff_med_limit:
                max_k = min(len(med_slots), grammar.max_coda)
                min_k = max(0, len(med_slots) - eff_max_onset)
                for k in range(min_k, max_k + 1):
                    if _is_licit_coda_cluster(
                        med_slots[:k], grammar
                    ) and _is_licit_onset_cluster(
                        med_slots[k:], grammar, allow_s_appendix=False
                    ):
                        has_licit_split = True
                        break
            if not has_licit_split:
                violations.append(
                    {
                        "kind": "medial_cluster",
                        "slot_indices": med_indices,
                        "excess_count": max(1, len_excess),
                    }
                )

        coda_indices = tuple(range(nuc_indices[-1] + 1, end))
        if coda_indices:
            coda_slots = [slots[i] for i in coda_indices]
            len_excess = len(coda_slots) - grammar.max_coda
            sonority_bad = (
                grammar.sonority_sequencing
                and len(coda_slots) >= 2
                and not _is_licit_coda_cluster(coda_slots, grammar)
            )
            if len_excess > 0 or sonority_bad:
                violations.append(
                    {
                        "kind": "coda_cluster",
                        "slot_indices": coda_indices,
                        "excess_count": max(1, len_excess),
                    }
                )

    return violations


__all__ = [
    "DEFAULT_MEDIAL_GLIDES",
    "DEFAULT_MEDIAL_LIQUIDS",
    "StressSystem",
    "SyllabificationGrammar",
    "SyllableRole",
    "absorb_fused_vowelless_toned_coda_remnants",
    "all_stressed_syllable_indices",
    "all_stressed_vowel_indices",
    "find_phonotactic_violations",
    "is_skeleton_licit_for_grammar",
    "primary_stressed_syllable_index",
    "primary_stressed_vowel_index",
    "slot_syllable_map",
    "sonority_rank",
    "syllabify_word",
]
