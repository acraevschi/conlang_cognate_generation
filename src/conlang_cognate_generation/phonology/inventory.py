"""Empirical BDPROTO/PHOIBLE proto-inventory sampler and Wedel functional-load metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Final

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    BIPA_INVENTORY,
    apply_feature_delta,
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar
from conlang_cognate_generation.priors.loader import BundledPriors, InventoryQuantiles
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    PresetName,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.word_state import WordForm

# Universal near-core anchors that stabilize realistic typological inventories.
_CORE_UNIVERSAL_CONSONANTS: Final[tuple[str, ...]] = ("p", "t", "k", "m", "n", "s", "j", "w", "l")
_CORE_UNIVERSAL_VOWELS: Final[tuple[str, ...]] = ("i", "a", "u")
_MID_CARDINAL_VOWELS: Final[tuple[str, ...]] = ("e", "o")

# Default initial tonal categories when `initial_tonal=True`.
_DEFAULT_INITIAL_TONE_LABELS: Final[tuple[str, ...]] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "K",
)
_FALLBACK_LEVEL_CHAO_TONES: Final[tuple[str, ...]] = (
    "⁵",
    "⁴",
    "³",
    "²",
    "¹",
)
_FALLBACK_CHAO_CONTOURS: Final[tuple[str, ...]] = (
    "³³",
    "⁵⁵",
    "³¹",
    "³⁵",
    "²¹",
    "⁵³",
    "¹³",
    "²¹⁴",
    *_FALLBACK_LEVEL_CHAO_TONES,
)


# Empirical WALS 13A root regime prior and conditional PHOIBLE complex tone counts.
_WALS_13A_REGIMES: Final[tuple[ToneRegime, ...]] = (
    ToneRegime.ATONAL,
    ToneRegime.SIMPLE,
    ToneRegime.COMPLEX,
)
_WALS_13A_PROBS: Final[tuple[float, ...]] = (0.583, 0.250, 0.167)

_PHOIBLE_COMPLEX_COUNTS: Final[tuple[int, ...]] = (3, 4, 5, 6)
_PHOIBLE_COMPLEX_COUNT_PROBS: Final[tuple[float, ...]] = (0.45, 0.32, 0.15, 0.08)

_SIMPLE_DOMAIN_CHOICES: Final[tuple[ToneDomain, ...]] = (
    ToneDomain.WORD_CULMINATIVE,
    ToneDomain.WORD_MELODY,
    ToneDomain.SYLLABLE_PRIVATIVE,
)
_SIMPLE_DOMAIN_PROBS: Final[tuple[float, ...]] = (0.40, 0.25, 0.35)

_SIMPLE_AFFIX_POLICIES: Final[tuple[AffixTonePolicy, ...]] = (
    AffixTonePolicy.TONELESS,
    AffixTonePolicy.STEM_SPREAD,
    AffixTonePolicy.DEFAULT_LOW,
    AffixTonePolicy.POLAR,
)
_SIMPLE_AFFIX_POLICY_PROBS: Final[tuple[float, ...]] = (0.60, 0.18, 0.12, 0.10)

_COMPLEX_AFFIX_POLICIES: Final[tuple[AffixTonePolicy, ...]] = (
    AffixTonePolicy.TONELESS,
    AffixTonePolicy.DEFAULT_LOW,
    AffixTonePolicy.STEM_SPREAD,
    AffixTonePolicy.POLAR,
)
_COMPLEX_AFFIX_POLICY_PROBS: Final[tuple[float, ...]] = (0.70, 0.15, 0.10, 0.05)

_SIMPLE_SANDHI_CHOICES: Final[tuple[SandhiRegime, ...]] = (
    SandhiRegime.MEEUSSEN_LEFT,
    SandhiRegime.MEEUSSEN_RIGHT,
    SandhiRegime.NONE,
)
_SIMPLE_SANDHI_PROBS: Final[tuple[float, ...]] = (0.55, 0.25, 0.20)

_COMPLEX_SANDHI_CHOICES: Final[tuple[SandhiRegime, ...]] = (
    SandhiRegime.RIGHT_DOMINANT,
    SandhiRegime.LEFT_DOMINANT,
    SandhiRegime.NONE,
)
_COMPLEX_SANDHI_PROBS: Final[tuple[float, ...]] = (0.65, 0.25, 0.10)

_LEVEL_CHAO_2DIGIT: Final[tuple[str, ...]] = ("³³", "⁵⁵", "⁴⁴", "²²", "¹¹")
_CHECKED_PREFERRED_CHAO_2DIGIT: Final[tuple[str, ...]] = ("⁴⁴", "⁵⁵", "³³", "²²", "¹¹")
_CHECKED_PREFERRED_CHAO_1DIGIT: Final[tuple[str, ...]] = ("⁴", "⁵", "³", "²", "¹")
_SINOSPHERE_AFFRICATES: Final[tuple[str, ...]] = ("ts", "tɕ", "tʃ")
_SINOSPHERE_IMPLOSIVES: Final[frozenset[str]] = frozenset({"ɓ", "ɗ"})


def _validate_segments(
    segments: Iterable[str],
    *,
    expected_syllabic: str,
    label: str,
) -> list[str]:
    """Canonicalize BIPA tokens and enforce expected syllabicity (``'+'`` or ``'-'``)."""
    canon: list[str] = []
    for seg in segments:
        fv = BIPA_INVENTORY.get(seg)
        if fv is not None:
            tok = seg
        else:
            tok = validate_bipa_token(seg, allow_chao_tone=False)
            fv = get_feature_vector(tok)
        if fv["syllabic"] != expected_syllabic:
            raise ValueError(f"Expected {label} ({expected_syllabic}syllabic), got {tok!r}")
        canon.append(tok)
    return canon


@dataclass(frozen=True, slots=True)
class PhonemeInventory:
    """Immutable canonical BIPA phoneme inventory plus per-lineage tonal realization state."""

    consonants: tuple[str, ...]
    vowels: tuple[str, ...]
    is_tonal: bool = False
    tone_categories: tuple[str, ...] = ()
    tone_realization_map: dict[str, str] = field(default_factory=dict)
    tone_regime: ToneRegime = ToneRegime.ATONAL
    tone_domain: ToneDomain = ToneDomain.NONE
    affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS
    sandhi_regime: SandhiRegime = SandhiRegime.NONE
    checked_tone_categories: tuple[str, ...] = ()
    checked_opening_map: dict[str, str] = field(default_factory=dict)
    marginal_consonants: tuple[str, ...] = ()
    marginal_vowels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        canon_c = _validate_segments(self.consonants, expected_syllabic="-", label="consonant")
        canon_v = _validate_segments(self.vowels, expected_syllabic="+", label="vowel")
        core_c = tuple(sorted(dict.fromkeys(canon_c)))
        core_v = tuple(sorted(dict.fromkeys(canon_v)))
        core_c_set = frozenset(core_c)
        core_v_set = frozenset(core_v)

        canon_mc = _validate_segments(
            self.marginal_consonants,
            expected_syllabic="-",
            label="marginal consonant",
        )
        canon_mv = _validate_segments(
            self.marginal_vowels,
            expected_syllabic="+",
            label="marginal vowel",
        )
        marg_c = tuple(sorted({tok for tok in canon_mc if tok not in core_c_set}))
        marg_v = tuple(sorted({tok for tok in canon_mv if tok not in core_v_set}))

        norm_tone_map: dict[str, str] = {}
        for key, chao in self.tone_realization_map.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"tone_realization_map key must be non-empty str, got {key!r}")
            if not is_chao_tone_token(chao):
                raise ValueError(
                    f"tone_realization_map[{key!r}] must be a valid Chao tone token, got {chao!r}"
                )
            norm_tone_map[key] = chao

        norm_cats = tuple(dict.fromkeys(self.tone_categories))
        regime = (
            self.tone_regime
            if isinstance(self.tone_regime, ToneRegime)
            else ToneRegime(self.tone_regime)
        )
        domain = (
            self.tone_domain
            if isinstance(self.tone_domain, ToneDomain)
            else ToneDomain(self.tone_domain)
        )
        affix_policy = (
            self.affix_tone_policy
            if isinstance(self.affix_tone_policy, AffixTonePolicy)
            else AffixTonePolicy(self.affix_tone_policy)
        )
        sandhi = (
            self.sandhi_regime
            if isinstance(self.sandhi_regime, SandhiRegime)
            else SandhiRegime(self.sandhi_regime)
        )
        checked_cats = tuple(dict.fromkeys(self.checked_tone_categories))
        checked_map = dict(self.checked_opening_map)

        has_tone_defs = bool(norm_cats) or bool(norm_tone_map)
        effective_tonal = bool(self.is_tonal) or has_tone_defs or (regime is not ToneRegime.ATONAL)
        if effective_tonal:
            if regime is ToneRegime.ATONAL:
                n_cats = len(norm_cats) if norm_cats else len(norm_tone_map)
                max_chao_len = max((len(v) for v in norm_tone_map.values()), default=1)
                all_level = bool(norm_tone_map) and all(
                    len(set(v)) == 1 for v in norm_tone_map.values()
                )
                if n_cats <= 2 and (max_chao_len == 1 or all_level):
                    regime = ToneRegime.SIMPLE
                else:
                    regime = ToneRegime.COMPLEX
            overt_tone_count = sum(1 for v in norm_tone_map.values() if str(v).strip())
            if domain is ToneDomain.NONE:
                domain = (
                    ToneDomain.SYLLABLE_PRIVATIVE
                    if (regime is ToneRegime.SIMPLE and overt_tone_count <= 1)
                    else ToneDomain.OMNISYLLABIC_CONTOUR
                )
            elif domain is ToneDomain.SYLLABLE_PRIVATIVE and overt_tone_count >= 2:
                # Iter-7 SP1: Reserve SYLLABLE_PRIVATIVE strictly for genuine <=1 overt contour
                # H-vs-Ø systems; >=2 overt non-empty contours use equipollent syllable domain.
                domain = ToneDomain.OMNISYLLABIC_CONTOUR
        else:
            regime = ToneRegime.ATONAL
            domain = ToneDomain.NONE
            sandhi = SandhiRegime.NONE
            checked_cats = ()
            checked_map = {}

        object.__setattr__(self, "consonants", core_c)
        object.__setattr__(self, "vowels", core_v)
        object.__setattr__(self, "is_tonal", effective_tonal)
        object.__setattr__(self, "tone_categories", norm_cats)
        object.__setattr__(self, "tone_realization_map", norm_tone_map)
        object.__setattr__(self, "tone_regime", regime)
        object.__setattr__(self, "tone_domain", domain)
        object.__setattr__(self, "affix_tone_policy", affix_policy)
        object.__setattr__(self, "sandhi_regime", sandhi)
        object.__setattr__(self, "checked_tone_categories", checked_cats)
        object.__setattr__(self, "checked_opening_map", checked_map)
        object.__setattr__(self, "marginal_consonants", marg_c)
        object.__setattr__(self, "marginal_vowels", marg_v)

    @property
    def consonant_set(self) -> frozenset[str]:
        return frozenset(self.consonants)

    @property
    def vowel_set(self) -> frozenset[str]:
        return frozenset(self.vowels)

    @property
    def all_segments(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.consonants) | set(self.vowels)))

    @property
    def segment_set(self) -> frozenset[str]:
        return frozenset(self.consonants) | frozenset(self.vowels)

    @property
    def size(self) -> int:
        return len(self.consonants) + len(self.vowels)

    @property
    def marginal_segments(self) -> tuple[str, ...]:
        """Sorted canonical BIPA tokens in the marginal loan-phoneme stratum."""
        return tuple(sorted(set(self.marginal_consonants) | set(self.marginal_vowels)))

    @property
    def marginal_segment_set(self) -> frozenset[str]:
        """Frozen set of canonical BIPA tokens in the marginal loan-phoneme stratum."""
        return frozenset(self.marginal_consonants) | frozenset(self.marginal_vowels)

    @property
    def all_active_consonants(self) -> tuple[str, ...]:
        """Sorted native-core plus marginal loan consonants."""
        return tuple(sorted(set(self.consonants) | set(self.marginal_consonants)))

    @property
    def all_active_vowels(self) -> tuple[str, ...]:
        """Sorted native-core plus marginal loan vowels."""
        return tuple(sorted(set(self.vowels) | set(self.marginal_vowels)))

    @property
    def all_active_segments(self) -> tuple[str, ...]:
        """Sorted union of native-core and marginal loan segments."""
        return tuple(sorted(self.segment_set | self.marginal_segment_set))

    @property
    def active_segment_set(self) -> frozenset[str]:
        """Frozen set union of native-core and marginal loan segments."""
        return self.segment_set | self.marginal_segment_set

    @property
    def has_laryngeal_codas(self) -> bool:
        cset = self.consonant_set
        return "ʔ" in cset or "h" in cset

    @property
    def has_voiced_stops(self) -> bool:
        for c in self.consonants:
            fv = get_feature_vector(c)
            if fv["sonorant"] == "-" and fv["continuant"] == "-" and fv["voice"] == "+":
                return True
        return False

    def copy_tone_map(self) -> dict[str, str]:
        """Return a fresh mutable copy of ``tone_realization_map``."""
        return dict(self.tone_realization_map)

    def with_updated_segments(
        self,
        *,
        add: Iterable[str] = (),
        remove: Iterable[str] = (),
    ) -> PhonemeInventory:
        """Return a new ``PhonemeInventory`` adding/removing canonical BIPA core segments."""
        cons = set(self.consonants)
        vows = set(self.vowels)
        marg_c = set(self.marginal_consonants)
        marg_v = set(self.marginal_vowels)
        for seg in remove:
            canon = canonicalize_bipa_token(seg)
            cons.discard(canon)
            vows.discard(canon)
            marg_c.discard(canon)
            marg_v.discard(canon)
        for seg in add:
            tok = validate_bipa_token(seg, allow_chao_tone=False)
            fv = get_feature_vector(tok)
            if fv["syllabic"] == "+":
                vows.add(tok)
                marg_v.discard(tok)
            else:
                cons.add(tok)
                marg_c.discard(tok)
        return PhonemeInventory(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=self.is_tonal,
            tone_categories=self.tone_categories,
            tone_realization_map=dict(self.tone_realization_map),
            tone_regime=self.tone_regime,
            tone_domain=self.tone_domain,
            affix_tone_policy=self.affix_tone_policy,
            sandhi_regime=self.sandhi_regime,
            checked_tone_categories=self.checked_tone_categories,
            checked_opening_map=dict(self.checked_opening_map),
            marginal_consonants=tuple(sorted(marg_c)),
            marginal_vowels=tuple(sorted(marg_v)),
        )

    def with_marginal_segments(
        self,
        *,
        add: Iterable[str] = (),
        remove: Iterable[str] = (),
        promote_to_core: Iterable[str] = (),
    ) -> PhonemeInventory:
        """Return a new ``PhonemeInventory`` updating or promoting marginal loan phonemes."""
        cons = set(self.consonants)
        vows = set(self.vowels)
        marg_c = set(self.marginal_consonants)
        marg_v = set(self.marginal_vowels)

        for seg in remove:
            canon = canonicalize_bipa_token(seg)
            marg_c.discard(canon)
            marg_v.discard(canon)

        for seg in add:
            tok = validate_bipa_token(seg, allow_chao_tone=False)
            fv = get_feature_vector(tok)
            if fv["syllabic"] == "+":
                if tok not in vows:
                    marg_v.add(tok)
            elif tok not in cons:
                marg_c.add(tok)

        for seg in promote_to_core:
            tok = validate_bipa_token(seg, allow_chao_tone=False)
            fv = get_feature_vector(tok)
            if fv["syllabic"] == "+":
                vows.add(tok)
                marg_v.discard(tok)
            else:
                cons.add(tok)
                marg_c.discard(tok)

        return PhonemeInventory(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=self.is_tonal,
            tone_categories=self.tone_categories,
            tone_realization_map=dict(self.tone_realization_map),
            tone_regime=self.tone_regime,
            tone_domain=self.tone_domain,
            affix_tone_policy=self.affix_tone_policy,
            sandhi_regime=self.sandhi_regime,
            checked_tone_categories=self.checked_tone_categories,
            checked_opening_map=dict(self.checked_opening_map),
            marginal_consonants=tuple(sorted(marg_c)),
            marginal_vowels=tuple(sorted(marg_v)),
        )

    def with_tonal_state(
        self,
        *,
        is_tonal: bool,
        tone_categories: Sequence[str],
        tone_realization_map: Mapping[str, str],
        tone_regime: ToneRegime | None = None,
        tone_domain: ToneDomain | None = None,
        affix_tone_policy: AffixTonePolicy | None = None,
        sandhi_regime: SandhiRegime | None = None,
        checked_tone_categories: Sequence[str] | None = None,
        checked_opening_map: Mapping[str, str] | None = None,
    ) -> PhonemeInventory:
        """Return a new ``PhonemeInventory`` with updated tonal categories, regime & Chao realizations."""
        if not is_tonal:
            return PhonemeInventory(
                consonants=self.consonants,
                vowels=self.vowels,
                is_tonal=False,
                tone_categories=(),
                tone_realization_map={},
                tone_regime=ToneRegime.ATONAL,
                tone_domain=ToneDomain.NONE,
                affix_tone_policy=(
                    affix_tone_policy
                    if affix_tone_policy is not None
                    else AffixTonePolicy.TONELESS
                ),
                sandhi_regime=SandhiRegime.NONE,
                checked_tone_categories=(),
                checked_opening_map={},
                marginal_consonants=self.marginal_consonants,
                marginal_vowels=self.marginal_vowels,
            )
        return PhonemeInventory(
            consonants=self.consonants,
            vowels=self.vowels,
            is_tonal=True,
            tone_categories=tuple(tone_categories),
            tone_realization_map=dict(tone_realization_map),
            tone_regime=tone_regime if tone_regime is not None else self.tone_regime,
            tone_domain=tone_domain if tone_domain is not None else self.tone_domain,
            affix_tone_policy=(
                affix_tone_policy if affix_tone_policy is not None else self.affix_tone_policy
            ),
            sandhi_regime=sandhi_regime if sandhi_regime is not None else self.sandhi_regime,
            checked_tone_categories=(
                tuple(checked_tone_categories)
                if checked_tone_categories is not None
                else self.checked_tone_categories
            ),
            checked_opening_map=(
                dict(checked_opening_map)
                if checked_opening_map is not None
                else dict(self.checked_opening_map)
            ),
            marginal_consonants=self.marginal_consonants,
            marginal_vowels=self.marginal_vowels,
        )

    @classmethod
    def from_forms(
        cls,
        forms: Sequence[WordForm],
        *,
        is_tonal: bool | None = None,
        tone_categories: Sequence[str] | None = None,
        tone_realization_map: Mapping[str, str] | None = None,
        tone_regime: ToneRegime = ToneRegime.ATONAL,
        tone_domain: ToneDomain = ToneDomain.NONE,
        affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS,
        sandhi_regime: SandhiRegime = SandhiRegime.NONE,
        checked_tone_categories: Sequence[str] = (),
        checked_opening_map: Mapping[str, str] | None = None,
    ) -> PhonemeInventory:
        """Derive the live attested ``PhonemeInventory`` from a sequence of ``WordForm``s."""
        cons: set[str] = set()
        vows: set[str] = set()
        cats: list[str] = []
        inferred_map: dict[str, str] = dict(tone_realization_map or {})
        saw_tone = False

        for form in forms:
            for slot in form.slots:
                sym = slot.symbol
                fv = BIPA_INVENTORY.get(sym)
                if fv is None:
                    sym = canonicalize_bipa_token(sym)
                    if is_boundary_token(sym) or is_chao_tone_token(sym):
                        continue
                    fv = get_feature_vector(sym)
                if fv["syllabic"] == "+":
                    vows.add(sym)
                else:
                    cons.add(sym)
            for tone in form.tones:
                saw_tone = True
                if tone.tone_category is not None:
                    cats.append(tone.tone_category)
                    if tone.surface_chao is not None and tone.tone_category not in inferred_map:
                        inferred_map[tone.tone_category] = tone.surface_chao

        final_tonal = saw_tone if is_tonal is None else is_tonal
        final_cats = tuple(dict.fromkeys(tone_categories if tone_categories is not None else cats))
        return cls(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=final_tonal,
            tone_categories=final_cats if final_tonal else (),
            tone_realization_map=inferred_map if final_tonal else {},
            tone_regime=tone_regime if final_tonal else ToneRegime.ATONAL,
            tone_domain=tone_domain if final_tonal else ToneDomain.NONE,
            affix_tone_policy=affix_tone_policy,
            sandhi_regime=sandhi_regime if final_tonal else SandhiRegime.NONE,
            checked_tone_categories=tuple(checked_tone_categories) if final_tonal else (),
            checked_opening_map=dict(checked_opening_map or {}) if final_tonal else {},
        )


def _sample_from_quantiles(
    q: InventoryQuantiles,
    low: int,
    high: int,
    rng: np.random.Generator,
) -> int:
    """Sample an integer count via piecewise-linear inverse CDF over BDPROTO quantiles."""
    if low >= high:
        return low
    knots_p = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0], dtype=float)
    knots_v = np.array([q.min, q.p10, q.p25, q.p50, q.p75, q.p90, q.max], dtype=float)
    knots_v = np.maximum.accumulate(knots_v)

    # Rejection-sample up to 24 draws inside [low, high] to preserve empirical shape; else clamp.
    for _ in range(24):
        u = float(rng.random())
        val = float(np.interp(u, knots_p, knots_v))
        rounded = int(round(val))
        if low <= rounded <= high:
            return rounded

    # Fallback: truncate quantile distribution directly onto [low, high].
    u = float(rng.random())
    val = float(np.interp(u, knots_p, knots_v))
    return int(min(high, max(low, round(val))))


def _series_rate(priors: BundledPriors, series_key: str, default: float) -> float:
    """Blended BDPROTO (0.7) + PHOIBLE (0.3) series prevalence rate."""
    bd_entry = priors.inventory.bdproto.series_prevalence.get(series_key)
    ph_entry = priors.inventory.phoible.series_prevalence.get(series_key)
    if bd_entry is not None and ph_entry is not None:
        return float(0.7 * bd_entry.get("rate", default) + 0.3 * ph_entry.get("rate", default))
    if bd_entry is not None:
        return float(bd_entry.get("rate", default))
    if ph_entry is not None:
        return float(ph_entry.get("rate", default))
    return default


def _weighted_sample_without_replacement(
    candidates: Sequence[tuple[str, float]],
    k: int,
    rng: np.random.Generator,
) -> list[str]:
    """Deterministically sample up to ``k`` items without replacement proportional to weights."""
    if k <= 0 or not candidates:
        return []
    items = [sym for sym, w in candidates if w > 0.0]
    weights = np.array([w for _, w in candidates if w > 0.0], dtype=float)
    if len(items) <= k:
        return list(items)
    probs = weights / weights.sum()
    chosen_idx = rng.choice(len(items), size=k, replace=False, p=probs)
    return [items[int(i)] for i in chosen_idx]


def _sample_distinct_chao_contours(
    priors: BundledPriors,
    k_tones: int,
    *,
    max_t: int,
    rng: np.random.Generator,
    allow_3digit: bool,
) -> list[str]:
    """Sample ``k_tones`` distinct Chao contours from Lexibank/tonodb priors with typological constraints.

    - Prefers ``priors.phonotactic.positional_bipa_weights['tones']`` (falling back to
      ``priors.tonogenesis.chao_tone_probs``).
    - Guarantees at least one level tone (e.g., ``³³``, ``⁵⁵``, or 1-digit level when ``max_t == 1``).
    - Caps 3-digit complex contours at ``<= 1`` when ``allow_3digit=True`` (and ``0`` otherwise).
    """
    raw_weights: Mapping[str, float] = priors.phonotactic.positional_bipa_weights.get("tones", {})
    if not raw_weights:
        raw_weights = priors.tonogenesis.chao_tone_probs

    level_candidates: list[tuple[str, float]] = []
    contour_2_candidates: list[tuple[str, float]] = []
    contour_3_candidates: list[tuple[str, float]] = []

    for chao, prob in sorted(raw_weights.items()):
        if not is_chao_tone_token(chao) or len(chao) > max_t:
            continue
        # Never emit 1-digit Chao tokens when max_t >= 2 (canonical 2-digit level notation).
        if max_t >= 2 and len(chao) < 2:
            continue
        w = float(prob)
        if w <= 0.0:
            continue
        if len(set(chao)) == 1:
            level_candidates.append((chao, w))
        elif len(chao) == 2:
            contour_2_candidates.append((chao, w))
        elif len(chao) == 3 and allow_3digit:
            contour_3_candidates.append((chao, w))

    # Fallback level candidates if prior table lacks enough 1-digit levels for max_t == 1.
    if max_t == 1:
        present_1 = {c for c, _ in level_candidates}
        for tone in _FALLBACK_LEVEL_CHAO_TONES:
            if tone not in present_1:
                level_candidates.append((tone, 0.05))
    elif not level_candidates:
        level_candidates = [(c, 1.0) for c in _LEVEL_CHAO_2DIGIT]

    sampled: list[str] = []
    if k_tones <= 0:
        return sampled

    # 1. Guarantee at least one level tone (preferring 2-digit levels when max_t >= 2).
    preferred_levels = (
        [(c, w) for c, w in level_candidates if len(c) == 2]
        if max_t >= 2
        else list(level_candidates)
    )
    if not preferred_levels:
        preferred_levels = list(level_candidates)
    first_level = _weighted_sample_without_replacement(preferred_levels, 1, rng)
    sampled.extend(first_level)

    # 2. Sample remaining k_tones - 1 without replacement, allowing at most one 3-digit contour.
    remaining_needed = k_tones - len(sampled)
    if remaining_needed > 0:
        used_set = set(sampled)
        pool_all = [
            (c, w)
            for c, w in (level_candidates + contour_2_candidates + contour_3_candidates)
            if c not in used_set
        ]
        # Draw iteratively so at most one 3-digit contour can enter.
        three_digit_count = sum(1 for c in sampled if len(c) == 3)
        while len(sampled) < k_tones and pool_all:
            if three_digit_count >= 1:
                pool_all = [(c, w) for c, w in pool_all if len(c) < 3]
                if not pool_all:
                    break
            pick = _weighted_sample_without_replacement(pool_all, 1, rng)
            if not pick:
                break
            chosen = pick[0]
            sampled.append(chosen)
            used_set.add(chosen)
            if len(chosen) == 3:
                three_digit_count += 1
            pool_all = [(c, w) for c, w in pool_all if c != chosen]

    # 3. Deterministic fallback pool respecting max_t and <= 1 three-digit cap.
    three_digit_count = sum(1 for c in sampled if len(c) == 3)
    fallback_pool = (
        _FALLBACK_LEVEL_CHAO_TONES
        if max_t == 1
        else tuple(c for c in (*_FALLBACK_CHAO_CONTOURS, *_LEVEL_CHAO_2DIGIT) if len(c) >= 2)
    )
    for fallback in fallback_pool:
        if len(sampled) >= k_tones:
            break
        if fallback in sampled or len(fallback) > max_t:
            continue
        if len(fallback) == 3 and (not allow_3digit or three_digit_count >= 1):
            continue
        sampled.append(fallback)
        if len(fallback) == 3:
            three_digit_count += 1

    if len(sampled) < k_tones:
        raise ValueError(
            f"Cannot sample {k_tones} distinct Chao tones with max_targets_per_tbu={max_t}"
        )
    return sampled


def _is_ejective_segment(sym: str) -> bool:
    fv = get_feature_vector(sym)
    return fv["constricted_glottis"] == "+" and fv["airstream"] == "+" and fv["voice"] == "-"


def _is_geminate_stop(sym: str) -> bool:
    fv = get_feature_vector(sym)
    return (
        fv["syllabic"] == "-"
        and fv["long"] == "+"
        and fv["sonorant"] == "-"
        and fv["continuant"] == "-"
        and fv["delayed_release"] == "-"
    )


def _is_geminate_glide_or_lateral(sym: str) -> bool:
    fv = get_feature_vector(sym)
    return (
        fv["syllabic"] == "-"
        and fv["long"] == "+"
        and (
            fv["lateral"] == "+"
            or (fv["consonantal"] == "-" and fv["sonorant"] == "+")
        )
    )


def _classify_rare_secondary_series(sym: str) -> str | None:
    """Return a rare non-core secondary series tag for ``sym``, or ``None`` for core/common segments."""
    fv = get_feature_vector(sym)
    if fv["syllabic"] != "-":
        return None
    if fv["airstream"] == "-":
        return "click"
    if fv["airstream"] == "+" and fv["voice"] == "+":
        return "implosive"
    if fv["airstream"] == "+" and fv["voice"] == "-":
        return "ejective"
    if fv["coronal"] == "+" and fv["anterior"] == "-" and fv["distributed"] == "-":
        return "retroflex"
    if fv["creaky"] == "+":
        return "creaky"
    if fv["breathy"] == "+" and fv["consonantal"] == "+":
        return "breathy"
    if fv["pharyngeal"] == "+":
        return "pharyngeal"
    if fv["sonorant"] == "-" and fv["nasal"] == "+":
        return "prenasalized"
    if fv["sonorant"] == "+" and fv["voice"] == "-":
        return "voiceless_sonorant"
    if "ˠ" in sym:
        return "velarized"
    if "ʲ" in sym:
        return "palatalized"
    if fv["labial"] == "+" and fv["dorsal"] == "+" and fv["round"] == "-":
        return "labiovelar"
    return None


def _short_counterpart(sym: str) -> str | None:
    fv = get_feature_vector(sym)
    if fv["long"] != "+":
        return None
    return apply_feature_delta(sym, {"long": "-"}, allow_nearest_fallback=False)


def _long_counterpart(sym: str) -> str | None:
    fv = get_feature_vector(sym)
    if fv["long"] == "+":
        return None
    return apply_feature_delta(sym, {"long": "+"}, allow_nearest_fallback=False)


def _enforce_paired_length_segments(
    selected: set[str],
    protected: set[str],
    weights: Mapping[str, float],
    target_count: int,
    *,
    is_vowel: bool,
    exclude_ejectives: bool = False,
    active_rare_series: str | None = None,
    max_rare_count: int = 4,
) -> None:
    """Guarantee long vowels / geminate consonants occur only in coherent pairs (>= 2) with short counterparts.

    For consonants:
    - Avoids geminate glides/laterals (``jː, wː, lː, ...``) unless at least one geminate stop exists.
    - Respects the coherent ``N00`` rare secondary-series cap (``<= 1`` rare series, ``<= max_rare_count`` total).
    """
    expected_syl = "+" if is_vowel else "-"

    def _current_rare_info() -> tuple[set[str], int]:
        series_set: set[str] = set()
        cnt = 0
        for s in selected:
            tag = _classify_rare_secondary_series(s)
            if tag is not None:
                series_set.add(tag)
                cnt += 1
        return series_set, cnt

    def _is_allowed_short_filler(sym: str) -> bool:
        fv = BIPA_INVENTORY[sym]
        if fv["syllabic"] != expected_syl or fv["long"] == "+":
            return False
        if exclude_ejectives and _is_ejective_segment(sym):
            return False
        if not is_vowel:
            tag = _classify_rare_secondary_series(sym)
            if tag is not None:
                cur_series, cur_cnt = _current_rare_info()
                if cur_cnt >= max_rare_count:
                    return False
                allowed_tag = active_rare_series or (next(iter(cur_series)) if cur_series else None)
                if allowed_tag is not None and tag != allowed_tag:
                    return False
                if allowed_tag is None:
                    # Do not introduce a new rare exotic series via length-repair filler.
                    return False
        return True

    # 0. For consonants: drop geminate glides/laterals unless geminate stops exist.
    if not is_vowel and not any(_is_geminate_stop(s) for s in selected):
        for sym in list(selected):
            if _is_geminate_glide_or_lateral(sym):
                selected.discard(sym)
                short_c = _short_counterpart(sym)
                if short_c is not None and short_c not in selected and _is_allowed_short_filler(short_c):
                    selected.add(short_c)

    # 1. Remove any long segment whose short counterpart is missing from `selected`.
    for sym in list(selected):
        if get_feature_vector(sym)["long"] == "+":
            short_c = _short_counterpart(sym)
            if short_c is None or short_c not in selected:
                selected.discard(sym)
                if short_c is not None and short_c not in selected and _is_allowed_short_filler(short_c):
                    selected.add(short_c)

    # 2. Never leave a single orphan long vowel or geminate consonant (must be 0 or >= 2).
    long_segs = sorted(s for s in selected if get_feature_vector(s)["long"] == "+")
    if len(long_segs) == 1:
        orphan = long_segs[0]
        orphan_fv = get_feature_vector(orphan)
        has_gem_stop_now = (not is_vowel) and _is_geminate_stop(orphan)
        # Prefer pairing with a coherent counterpart from existing short segments if inventory has room.
        partner: str | None = None
        min_pair_size = 6 if is_vowel else 14
        if target_count >= min_pair_size:
            short_bases = [
                s
                for s in sorted(selected)
                if get_feature_vector(s)["long"] == "-"
                and _long_counterpart(s) is not None
                and _long_counterpart(s) not in selected
                and not (exclude_ejectives and _is_ejective_segment(s))
                and (
                    is_vowel
                    or has_gem_stop_now
                    or not _is_geminate_glide_or_lateral(_long_counterpart(s) or "")
                )
            ]
            # Sort candidates: prefer canonical vowel bases or same manner/voicing for consonants.
            if is_vowel:
                v_order = {"a": 0, "i": 1, "u": 2, "e": 3, "o": 4}
                short_bases.sort(key=lambda s: (v_order.get(s, 10), -weights.get(s + "ː", 0.0), s))
            else:
                def _c_pair_key(s: str) -> tuple[int, int, int, float, str]:
                    fv = get_feature_vector(s)
                    is_stop_pref = 0 if (
                        fv["sonorant"] == "-" and fv["continuant"] == "-" and fv["delayed_release"] == "-"
                    ) else 1
                    same_manner = 0 if (
                        fv["sonorant"] == orphan_fv["sonorant"]
                        and fv["continuant"] == orphan_fv["continuant"]
                        and fv["nasal"] == orphan_fv["nasal"]
                    ) else 1
                    same_voice = 0 if fv["voice"] == orphan_fv["voice"] else 1
                    return (same_manner, is_stop_pref, same_voice, -weights.get(s + "ː", 0.0), s)
                short_bases.sort(key=_c_pair_key)
            if short_bases:
                partner = _long_counterpart(short_bases[0])

        droppable_short = sorted(
            (
                s
                for s in selected
                if s not in protected
                and get_feature_vector(s)["long"] == "-"
                and _long_counterpart(s) not in selected
                and (partner is None or _long_counterpart(s) != partner)
            ),
            key=lambda s: (weights.get(s, 0.01), s),
        )
        if partner is not None and (len(selected) < target_count or droppable_short):
            if len(selected) >= target_count:
                selected.discard(droppable_short[0])
            selected.add(partner)
        else:
            selected.discard(orphan)

    # 3. Restore exact target_count using non-long segments only (never introducing a new orphan).
    if len(selected) < target_count:
        short_pool = [
            (sym, w)
            for sym, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
            if sym not in selected and sym in BIPA_INVENTORY and _is_allowed_short_filler(sym)
        ]
        for sym, _ in short_pool:
            if len(selected) >= target_count:
                break
            selected.add(sym)
        if len(selected) < target_count:
            for sym in ALL_BIPA_SEGMENTS:
                if len(selected) >= target_count:
                    break
                if sym not in selected and _is_allowed_short_filler(sym):
                    selected.add(sym)
    elif len(selected) > target_count:
        # Trim non-protected non-long segments first (so we don't break a long pair into 1 orphan).
        rem_short = sorted(
            (
                s
                for s in selected
                if s not in protected
                and get_feature_vector(s)["long"] == "-"
                and _long_counterpart(s) not in selected
            ),
            key=lambda s: (weights.get(s, 0.01), s),
        )
        for sym in rem_short:
            if len(selected) <= target_count:
                break
            selected.discard(sym)
        # If still over target_count, drop long segments in pairs or all remaining long segments.
        while len(selected) > target_count:
            cur_longs = sorted(
                (s for s in selected if get_feature_vector(s)["long"] == "+"),
                key=lambda s: (weights.get(s, 0.01), s),
            )
            if cur_longs and len(cur_longs) == 2 and len(selected) - 1 == target_count:
                # Dropping 1 of 2 would create an orphan; drop both and add 1 short filler if available.
                selected.discard(cur_longs[0])
                selected.discard(cur_longs[1])
                for sym, _ in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
                    if sym not in selected and sym in BIPA_INVENTORY and _is_allowed_short_filler(sym):
                        selected.add(sym)
                        break
                break
            if cur_longs:
                selected.discard(cur_longs[0])
            else:
                rem_any = sorted(selected, key=lambda s: (weights.get(s, 0.01), s))
                selected.discard(rem_any[0])


def sample_proto_inventory(
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
    *,
    preset: PresetName | None = None,
    grammar: SyllabificationGrammar | None = None,
) -> PhonemeInventory:
    """Sample a typologically realistic proto-inventory calibrated to BDPROTO + PHOIBLE priors.

    - Samples ``|C|`` and ``|V|`` within ``PhonologyConfig`` bounds weighted by
      ``priors.inventory.bdproto`` quantiles.
    - Selects universal core anchors + implicational series (voiced stops, aspirated stops,
      ejectives, uvulars, affricates, palatals, retroflexes, labiovelars, front rounded
      vowels, long vowels, nasal vowels) strictly from empirical priors without artificial
      segment boosting, adding long vowels and geminates only in coherent pairs (>= 2).
    - Honors ``preset`` (defaulting to ``config.preset``) and ``grammar`` for specialized
      typological canons (e.g., ``TONAL_SINOSPHERE`` affricate guarantee, ejective exclusion,
      low-weight ``ɓ/ɗ`` implosives, and checked-``D`` coda guard).
    - Initializes root tonal regime (WALS 13A ``prior`` or explicit ``atonal`` / ``simple`` /
      ``complex``), ``ToneDomain``, ``AffixTonePolicy``, ``SandhiRegime``, and canonical
      2-digit Chao realizations (for ``max_targets_per_tbu >= 2``).
    """
    eff_preset = preset if preset is not None else config.preset
    is_sinosphere = eff_preset is PresetName.TONAL_SINOSPHERE
    p_cfg = config.phonology
    t_cfg = config.prosody_tone
    bd = priors.inventory.bdproto

    target_c = _sample_from_quantiles(
        bd.consonant_count,
        p_cfg.consonant_inventory_min,
        p_cfg.consonant_inventory_max,
        rng,
    )
    target_v = _sample_from_quantiles(
        bd.vowel_count,
        p_cfg.vowel_inventory_min,
        p_cfg.vowel_inventory_max,
        rng,
    )

    c_weights: dict[str, float] = {}
    for k, v in priors.inventory.blended_anchor_weights.get("consonants", {}).items():
        if not is_known_bipa_segment(k) or get_feature_vector(k)["syllabic"] != "-":
            continue
        ck = canonicalize_bipa_token(k)
        if is_sinosphere and _is_ejective_segment(ck):
            continue
        w_val = float(v)
        if is_sinosphere and ck in _SINOSPHERE_IMPLOSIVES:
            w_val *= 0.35
        c_weights[ck] = w_val
    v_weights = {
        canonicalize_bipa_token(k): float(v)
        for k, v in priors.inventory.blended_anchor_weights.get("vowels", {}).items()
        if is_known_bipa_segment(k) and get_feature_vector(k)["syllabic"] == "+"
    }

    # --- 1. Consonants: Core universal anchors + implicational series ---
    protected_c: set[str] = {"p", "t", "k", "m", "n", "s"}
    selected_c: set[str] = set(_CORE_UNIVERSAL_CONSONANTS)
    # Also draw rhotic if typical
    if rng.random() < c_weights.get("r", 0.56):
        selected_c.add("r")

    # Laryngeal segments (h, ʔ) sampled strictly from empirical priors (no artificial boosting).
    if rng.random() < c_weights.get("h", 0.54):
        selected_c.add("h")
    if rng.random() < c_weights.get("ʔ", 0.46):
        selected_c.add("ʔ")

    # Voiced stops series (b, d, g) sampled strictly from empirical series prevalence.
    voiced_rate = _series_rate(priors, "voiced_stop", 0.58)
    has_voiced_stops = bool(rng.random() < voiced_rate)
    if has_voiced_stops:
        selected_c.update(("b", "d", "g"))
        if target_c >= 9:
            protected_c.add("d")

    # Track at most 1 coherent rare non-core secondary series at N00 (<= 4 marked segments total).
    active_rare_series: str | None = None
    max_rare_n00: Final[int] = 4

    # Velar nasal ŋ (implied by voiced stops / nasal series)
    if rng.random() < c_weights.get("ŋ", 0.57):
        selected_c.add("ŋ")

    # Aspirated stops (pʰ, tʰ, kʰ)
    asp_rate = _series_rate(priors, "aspirated_stop", 0.16)
    if target_c >= 16 and rng.random() < asp_rate:
        selected_c.update(("pʰ", "tʰ", "kʰ"))

    # Ejectives (pʼ, tʼ, kʼ) — implicational on voiceless stops (excluded in TONAL_SINOSPHERE)
    ej_rate = _series_rate(priors, "ejective", 0.15)
    if (
        not is_sinosphere
        and active_rare_series is None
        and target_c >= 18
        and rng.random() < ej_rate
    ):
        selected_c.update(("pʼ", "tʼ", "kʼ"))
        active_rare_series = "ejective"

    # Uvulars (q, χ; plus ɢ if voiced stops)
    uv_rate = _series_rate(priors, "uvular", 0.22)
    if target_c >= 16 and rng.random() < uv_rate:
        selected_c.update(("q", "χ"))
        if has_voiced_stops and rng.random() < 0.4:
            selected_c.add("ɢ")

    # Affricates (ts, tʃ, tɕ; plus dz, dʒ if voiced stops)
    aff_rate = max(c_weights.get("ts", 0.27), c_weights.get("tʃ", 0.29))
    if is_sinosphere:
        # Guarantee >= 1 sibilant/alveolopalatal affricate (ts / tɕ / tʃ) in TONAL_SINOSPHERE.
        sino_aff_w = np.array(
            [max(0.05, c_weights.get(a, 0.15)) for a in _SINOSPHERE_AFFRICATES],
            dtype=float,
        )
        sino_aff_w /= sino_aff_w.sum()
        primary_aff = _SINOSPHERE_AFFRICATES[int(rng.choice(len(_SINOSPHERE_AFFRICATES), p=sino_aff_w))]
        selected_c.add(primary_aff)
        protected_c.add(primary_aff)
        if target_c >= 16 and rng.random() < 0.55:
            other_affs = [a for a in _SINOSPHERE_AFFRICATES if a != primary_aff]
            selected_c.add(other_affs[int(rng.integers(0, len(other_affs)))])
        if has_voiced_stops and rng.random() < 0.40:
            selected_c.add("dz" if primary_aff == "ts" else ("dʑ" if primary_aff == "tɕ" else "dʒ"))
    elif target_c >= 15 and rng.random() < aff_rate:
        selected_c.update(("ts", "tʃ"))
        if has_voiced_stops and rng.random() < 0.45:
            selected_c.update(("dz", "dʒ"))

    # Palatals (ɲ, ʃ, c)
    pal_rate = _series_rate(priors, "palatal", 0.55)
    if target_c >= 15 and rng.random() < pal_rate:
        selected_c.update(("ɲ", "ʃ"))
        if rng.random() < 0.35:
            selected_c.add("c")

    # Labiovelars (kʷ; gʷ if voiced)
    if target_c >= 16 and rng.random() < c_weights.get("kʷ", 0.18):
        selected_c.add("kʷ")
        if has_voiced_stops and rng.random() < 0.45:
            selected_c.add("gʷ")

    # Retroflexes (ʈ, ɳ, ʂ) — mutually exclusive with other rare non-core secondary series at N00.
    ret_rate = _series_rate(priors, "retroflex", 0.21)
    if active_rare_series is None and target_c >= 20 and rng.random() < ret_rate:
        selected_c.update(("ʈ", "ɳ", "ʂ"))
        active_rare_series = "retroflex"

    # Fill or trim consonants to exact `target_c` without "kitchen-sink" mixed rare series.
    if len(selected_c) < target_c:
        rare_count = sum(1 for s in selected_c if _classify_rare_secondary_series(s) is not None)
        while len(selected_c) < target_c:
            needed = target_c - len(selected_c)
            has_gem_stop = any(_is_geminate_stop(s) for s in selected_c)
            pool: list[tuple[str, float]] = []
            for sym, w in sorted(c_weights.items()):
                if sym in selected_c or w <= 0.0:
                    continue
                if is_sinosphere and _is_ejective_segment(sym):
                    continue
                fv_cand = get_feature_vector(sym)
                if fv_cand["long"] == "+":
                    if _is_geminate_glide_or_lateral(sym) and not has_gem_stop:
                        continue
                    if needed < 2 or (_short_counterpart(sym) not in selected_c):
                        continue
                tag = _classify_rare_secondary_series(sym)
                if tag is not None:
                    if rare_count >= max_rare_n00:
                        continue
                    if active_rare_series is not None and tag != active_rare_series:
                        continue
                pool.append((sym, w))
            if not pool:
                break
            pick = _weighted_sample_without_replacement(pool, 1, rng)
            if not pick:
                break
            chosen = pick[0]
            selected_c.add(chosen)
            tag_chosen = _classify_rare_secondary_series(chosen)
            if tag_chosen is not None:
                if active_rare_series is None:
                    active_rare_series = tag_chosen
                rare_count += 1
        if len(selected_c) < target_c:
            extra_core = [
                sym
                for sym in ALL_BIPA_SEGMENTS
                if sym not in selected_c
                and BIPA_INVENTORY[sym]["syllabic"] == "-"
                and BIPA_INVENTORY[sym]["long"] != "+"
                and not (is_sinosphere and _is_ejective_segment(sym))
                and _classify_rare_secondary_series(sym) is None
            ]
            rng.shuffle(extra_core)
            selected_c.update(extra_core[: target_c - len(selected_c)])
        if len(selected_c) < target_c:
            extra_any = [
                sym
                for sym in ALL_BIPA_SEGMENTS
                if sym not in selected_c
                and BIPA_INVENTORY[sym]["syllabic"] == "-"
                and BIPA_INVENTORY[sym]["long"] != "+"
                and not (is_sinosphere and _is_ejective_segment(sym))
                and (
                    _classify_rare_secondary_series(sym) is None
                    or _classify_rare_secondary_series(sym) == active_rare_series
                )
            ]
            rng.shuffle(extra_any)
            selected_c.update(extra_any[: target_c - len(selected_c)])
    elif len(selected_c) > target_c:
        removable = [s for s in selected_c if s not in protected_c]
        removable.sort(key=lambda s: (c_weights.get(s, 0.01), s))
        to_drop = len(selected_c) - target_c
        for sym in removable[:to_drop]:
            selected_c.discard(sym)
        # If still over target_c (very small consonant_inventory_max), drop lowest-weight remaining.
        if len(selected_c) > target_c:
            rem_all = sorted(selected_c, key=lambda s: (c_weights.get(s, 0.01), s))
            for sym in rem_all[: len(selected_c) - target_c]:
                selected_c.discard(sym)

    _enforce_paired_length_segments(
        selected_c,
        protected_c,
        c_weights,
        target_c,
        is_vowel=False,
        exclude_ejectives=is_sinosphere,
        active_rare_series=active_rare_series,
        max_rare_count=max_rare_n00,
    )

    # Final N00 coherence anchors: core {p, t, k, m, n} (when target_c >= 5) and /d/ whenever /b, g/ exist.
    required_anchors: list[str] = []
    if target_c >= 5:
        required_anchors.extend(("p", "t", "k", "m", "n"))
    if "b" in selected_c and "g" in selected_c:
        required_anchors.append("d")
    anchor_guard = set(protected_c) | set(required_anchors) | {"b", "g"}
    for req_c in required_anchors:
        if req_c in selected_c:
            continue
        selected_c.add(req_c)
        if len(selected_c) > target_c:
            droppable = sorted(
                (
                    s
                    for s in selected_c
                    if s not in anchor_guard
                    and get_feature_vector(s)["long"] == "-"
                    and _long_counterpart(s) not in selected_c
                ),
                key=lambda s: (c_weights.get(s, 0.01), s),
            )
            if droppable:
                selected_c.discard(droppable[0])
            else:
                rem = sorted(
                    (s for s in selected_c if s not in set(required_anchors)),
                    key=lambda s: (c_weights.get(s, 0.01), s),
                )
                if rem:
                    selected_c.discard(rem[0])

    # --- 2. Vowels: Core universal triangle + mid vowels + implicational series ---
    protected_v: set[str] = set(_CORE_UNIVERSAL_VOWELS)
    selected_v: set[str] = set(_CORE_UNIVERSAL_VOWELS)
    if target_v >= 5:
        selected_v.update(_MID_CARDINAL_VOWELS)
        protected_v.update(_MID_CARDINAL_VOWELS)
    elif target_v == 4:
        selected_v.add("e" if rng.random() < 0.55 else "o")

    # Front rounded vowels (y, ø) — implicational on front unrounded i, e
    fr_rate = _series_rate(priors, "front_rounded_vowel", 0.11)
    if target_v >= 6 and rng.random() < fr_rate:
        selected_v.add("y")
        if "e" in selected_v and target_v >= 7:
            selected_v.add("ø")

    # Long vowels (aː, iː, uː, eː, oː) — implicational on corresponding short vowels, added only in pairs (>= 2).
    lv_rate = _series_rate(priors, "long_vowel", 0.41)
    if target_v >= 7 and (target_v - len(selected_v)) >= 2 and rng.random() < lv_rate:
        cand_longs = [
            canonicalize_bipa_token(base_v + "ː")
            for base_v in ("a", "i", "u", "e", "o")
            if base_v in selected_v and is_known_bipa_segment(canonicalize_bipa_token(base_v + "ː"))
        ]
        avail_slots = target_v - len(selected_v)
        if len(cand_longs) >= 2 and avail_slots >= 2:
            for long_v in cand_longs[:avail_slots]:
                selected_v.add(long_v)

    # Nasal vowels (ã, ĩ, ũ) — implicational on nasal consonants & oral vowels
    nv_rate = _series_rate(priors, "nasal_vowel", 0.15)
    if target_v >= 7 and rng.random() < nv_rate:
        for base_v in ("a", "i", "u"):
            nas_v = canonicalize_bipa_token(base_v + "\u0303")
            if base_v in selected_v and is_known_bipa_segment(nas_v) and len(selected_v) < target_v:
                selected_v.add(nas_v)

    # Fill or trim vowels to exact `target_v`.
    if len(selected_v) < target_v:
        needed = target_v - len(selected_v)
        has_long_already = any(get_feature_vector(v)["long"] == "+" for v in selected_v)
        pool = [
            (sym, w)
            for sym, w in sorted(v_weights.items())
            if sym not in selected_v
            and (
                get_feature_vector(sym)["long"] != "+"
                or (
                    (_short_counterpart(sym) in selected_v)
                    and (has_long_already or needed >= 2)
                )
            )
        ]
        selected_v.update(_weighted_sample_without_replacement(pool, needed, rng))
        if len(selected_v) < target_v:
            extra_v = [
                sym
                for sym in ALL_BIPA_SEGMENTS
                if sym not in selected_v
                and BIPA_INVENTORY[sym]["syllabic"] == "+"
                and BIPA_INVENTORY[sym]["long"] != "+"
            ]
            rng.shuffle(extra_v)
            selected_v.update(extra_v[: target_v - len(selected_v)])
    elif len(selected_v) > target_v:
        removable_v = [s for s in selected_v if s not in protected_v]
        removable_v.sort(key=lambda s: (v_weights.get(s, 0.01), s))
        for sym in removable_v[: len(selected_v) - target_v]:
            selected_v.discard(sym)
        if len(selected_v) > target_v:
            rem_all_v = sorted(selected_v, key=lambda s: (v_weights.get(s, 0.01), s))
            for sym in rem_all_v[: len(selected_v) - target_v]:
                selected_v.discard(sym)

    _enforce_paired_length_segments(
        selected_v,
        protected_v,
        v_weights,
        target_v,
        is_vowel=True,
    )

    # --- 3. Initial Tonal State (WALS 13A prior / explicit atonal, simple, complex) ---
    mode = t_cfg.initial_tone_mode
    if mode == "prior":
        tone_regime = _WALS_13A_REGIMES[int(rng.choice(len(_WALS_13A_REGIMES), p=_WALS_13A_PROBS))]
    elif mode == "simple":
        tone_regime = ToneRegime.SIMPLE
    elif mode == "complex":
        tone_regime = ToneRegime.COMPLEX
    else:
        tone_regime = ToneRegime.ATONAL

    is_tonal = tone_regime is not ToneRegime.ATONAL
    tone_domain = ToneDomain.NONE
    affix_tone_policy = AffixTonePolicy.TONELESS
    sandhi_regime = SandhiRegime.NONE
    tone_categories: tuple[str, ...] = ()
    tone_realization_map: dict[str, str] = {}
    checked_tone_categories: tuple[str, ...] = ()
    checked_opening_map: dict[str, str] = {}

    max_t = int(t_cfg.max_targets_per_tbu)
    explicit_count = (
        int(t_cfg.initial_tone_count)
        if (mode != "prior" and t_cfg.initial_tone_count is not None and t_cfg.initial_tone_count > 0)
        else None
    )

    if tone_regime is ToneRegime.SIMPLE:
        if t_cfg.initial_tone_domain is not None and t_cfg.initial_tone_domain is not ToneDomain.NONE:
            tone_domain = t_cfg.initial_tone_domain
        else:
            tone_domain = _SIMPLE_DOMAIN_CHOICES[
                int(rng.choice(len(_SIMPLE_DOMAIN_CHOICES), p=_SIMPLE_DOMAIN_PROBS))
            ]
        if t_cfg.affix_tone_policy is not None:
            affix_tone_policy = t_cfg.affix_tone_policy
        else:
            affix_tone_policy = _SIMPLE_AFFIX_POLICIES[
                int(rng.choice(len(_SIMPLE_AFFIX_POLICIES), p=_SIMPLE_AFFIX_POLICY_PROBS))
            ]
        if t_cfg.sandhi_regime is not None:
            sandhi_regime = t_cfg.sandhi_regime
        else:
            sandhi_regime = _SIMPLE_SANDHI_CHOICES[
                int(rng.choice(len(_SIMPLE_SANDHI_CHOICES), p=_SIMPLE_SANDHI_PROBS))
            ]

        high_chao = "⁵" if max_t == 1 else "⁵⁵"
        low_chao = "¹" if max_t == 1 else "¹¹"
        if explicit_count is not None:
            if explicit_count == 2:
                tone_categories = ("H", "L")
                tone_realization_map = {"H": high_chao, "L": low_chao}
            else:
                smooth_label_pool = tuple(
                    lbl for lbl in _DEFAULT_INITIAL_TONE_LABELS if not lbl.startswith("D")
                )
                labels = tuple(
                    smooth_label_pool[i]
                    if i < len(smooth_label_pool)
                    else f"T{i + 1}"
                    for i in range(explicit_count)
                )
                sampled_chaos = _sample_distinct_chao_contours(
                    priors, explicit_count, max_t=max_t, rng=rng, allow_3digit=False
                )
                tone_categories = labels
                tone_realization_map = {cat: sampled_chaos[idx] for idx, cat in enumerate(labels)}
        elif tone_domain is ToneDomain.WORD_MELODY:
            if max_t == 1:
                tone_categories = ("H", "L")
                tone_realization_map = {"H": "⁵", "L": "¹"}
            else:
                tone_categories = ("H", "L", "HL", "LH")
                tone_realization_map = {"H": "⁵⁵", "L": "²¹", "HL": "⁵¹", "LH": "¹⁵"}
        else:
            # Privative H/Ø (70%) or equipollent H/L (30%) for WORD_CULMINATIVE / syllable-tone.
            if float(rng.random()) < 0.70:
                tone_categories = ("H",)
                tone_realization_map = {"H": high_chao}
            else:
                tone_categories = ("H", "L")
                tone_realization_map = {"H": high_chao, "L": low_chao}
        # Iter-7 SP1: Whenever a syllable-tone system has >= 2 overt non-empty surface contours
        # (e.g. {"H": "⁵⁵", "L": "¹¹"}), assign equipollent OMNISYLLABIC_CONTOUR rather than
        # SYLLABLE_PRIVATIVE (reserved strictly for genuine <=1 overt-tone H-vs-Ø systems).
        if (
            tone_domain is ToneDomain.SYLLABLE_PRIVATIVE
            and sum(1 for v in tone_realization_map.values() if str(v).strip()) >= 2
        ):
            tone_domain = ToneDomain.OMNISYLLABIC_CONTOUR

    elif tone_regime is ToneRegime.COMPLEX:
        if t_cfg.initial_tone_domain is not None and t_cfg.initial_tone_domain is not ToneDomain.NONE:
            tone_domain = t_cfg.initial_tone_domain
        else:
            tone_domain = ToneDomain.OMNISYLLABIC_CONTOUR
        if t_cfg.affix_tone_policy is not None:
            affix_tone_policy = t_cfg.affix_tone_policy
        else:
            affix_tone_policy = _COMPLEX_AFFIX_POLICIES[
                int(rng.choice(len(_COMPLEX_AFFIX_POLICIES), p=_COMPLEX_AFFIX_POLICY_PROBS))
            ]
        if t_cfg.sandhi_regime is not None:
            sandhi_regime = t_cfg.sandhi_regime
        else:
            sandhi_regime = _COMPLEX_SANDHI_CHOICES[
                int(rng.choice(len(_COMPLEX_SANDHI_CHOICES), p=_COMPLEX_SANDHI_PROBS))
            ]

        if explicit_count is not None:
            k_tones = explicit_count
        else:
            k_tones = _PHOIBLE_COMPLEX_COUNTS[
                int(rng.choice(len(_PHOIBLE_COMPLEX_COUNTS), p=_PHOIBLE_COMPLEX_COUNT_PROBS))
            ]
            if max_t == 1:
                k_tones = min(k_tones, 5)

        sampled_chaos = _sample_distinct_chao_contours(
            priors,
            k_tones,
            max_t=max_t,
            rng=rng,
            allow_3digit=(k_tones >= 4 and max_t >= 3),
        )

        # If obstruent stops exist in the consonant inventory and grammar allows codas
        # (grammar is None or grammar.max_coda >= 1), permit checked category "D" with a
        # short/level 2-digit Chao tone (may share pitch numerals like '⁵⁵' with smooth
        # categories since the stop coda distinguishes them). Otherwise exclude "D" from
        # root category labels so open-syllable/non-checked inventories never emit a zombie "D".
        has_obstruent_stops = any(
            get_feature_vector(c)["sonorant"] == "-" and get_feature_vector(c)["continuant"] == "-"
            for c in selected_c
        )
        allows_codas = grammar is None or grammar.max_coda >= 1
        label_pool = (
            _DEFAULT_INITIAL_TONE_LABELS
            if (has_obstruent_stops and allows_codas)
            else tuple(lbl for lbl in _DEFAULT_INITIAL_TONE_LABELS if not lbl.startswith("D"))
        )
        labels = tuple(
            label_pool[i]
            if i < len(label_pool)
            else f"T{i + 1}"
            for i in range(k_tones)
        )
        tone_categories = labels
        tone_realization_map = {cat: sampled_chaos[idx] for idx, cat in enumerate(labels)}

        if has_obstruent_stops and allows_codas and "D" in tone_realization_map:
            cur_d = tone_realization_map["D"]
            needs_level_fix = (
                len(set(cur_d)) > 1
                or len(cur_d) > 2
                or (max_t >= 2 and len(cur_d) < 2)
            )
            if needs_level_fix:
                used_other = {v for k, v in tone_realization_map.items() if k != "D"}
                level_pool = (
                    _CHECKED_PREFERRED_CHAO_1DIGIT
                    if max_t == 1
                    else _CHECKED_PREFERRED_CHAO_2DIGIT
                )
                picked_d = next(
                    (cand for cand in level_pool if len(cand) <= max_t and cand not in used_other),
                    None,
                )
                if picked_d is None:
                    # Checked tones may share level pitch numerals with smooth tones (e.g. Cantonese ⁵⁵).
                    picked_d = next((cand for cand in level_pool if len(cand) <= max_t), level_pool[0])
                tone_realization_map["D"] = picked_d
            checked_tone_categories = ("D",)
            smooth_target = next((c for c in labels if c != "D"), "A")
            checked_opening_map = {"D": smooth_target}

    return PhonemeInventory(
        consonants=tuple(sorted(selected_c)),
        vowels=tuple(sorted(selected_v)),
        is_tonal=is_tonal,
        tone_categories=tone_categories,
        tone_realization_map=tone_realization_map,
        tone_regime=tone_regime,
        tone_domain=tone_domain,
        affix_tone_policy=affix_tone_policy,
        sandhi_regime=sandhi_regime,
        checked_tone_categories=checked_tone_categories,
        checked_opening_map=checked_opening_map,
    )


def compute_functional_load_from_words(
    pair: tuple[str, str],
    unique_words: Sequence[tuple[str, ...]],
) -> float:
    """Fast Wedel functional-load calculation over pre-extracted unique canonical segment tuples."""
    if not unique_words:
        return 0.0
    seg_a = pair[0] if pair[0] in BIPA_INVENTORY else canonicalize_bipa_token(pair[0])
    seg_b = pair[1] if pair[1] in BIPA_INVENTORY else canonicalize_bipa_token(pair[1])
    if seg_a == seg_b:
        return 0.0

    words_with_pair: list[tuple[str, ...]] = []
    count_a = 0
    count_b = 0
    words_a = 0
    words_b = 0
    env_a: set[tuple[str, str]] = set()
    env_b: set[tuple[str, str]] = set()

    for word in unique_words:
        has_a = False
        has_b = False
        n = len(word)
        for idx, sym in enumerate(word):
            if sym == seg_a:
                has_a = True
                count_a += 1
                left = word[idx - 1] if idx > 0 else "#"
                right = word[idx + 1] if idx + 1 < n else "#"
                env_a.add((left, right))
            elif sym == seg_b:
                has_b = True
                count_b += 1
                left = word[idx - 1] if idx > 0 else "#"
                right = word[idx + 1] if idx + 1 < n else "#"
                env_b.add((left, right))
        if has_a or has_b:
            words_with_pair.append(word)
            if has_a:
                words_a += 1
            if has_b:
                words_b += 1

    if count_a == 0 or count_b == 0:
        return 0.0

    sentinel = "\x00MERGED"
    neutral_counts: Counter[tuple[str, ...]] = Counter()
    for word in words_with_pair:
        neutral = tuple(sentinel if (s == seg_a or s == seg_b) else s for s in word)
        neutral_counts[neutral] += 1

    collisions = sum(cnt - 1 for cnt in neutral_counts.values() if cnt > 1)
    denom_pairs = max(1, min(words_a, words_b))
    exact_mp_load = min(1.0, collisions / denom_pairs)

    shared_envs = len(env_a & env_b)
    min_envs = max(1, min(len(env_a), len(env_b)))
    env_overlap = shared_envs / min_envs

    total_ab = count_a + count_b
    p_a = count_a / total_ab
    p_b = count_b / total_ab
    balance = 2.0 * math.sqrt(p_a * p_b)

    combined = 0.75 * exact_mp_load + 0.25 * (env_overlap * balance)
    return float(min(1.0, max(0.0, combined)))


def compute_functional_load(
    pair: tuple[str, str],
    forms: Sequence[WordForm],
) -> float:
    """Compute Wedel et al. (2013) normalized minimal-pair & near-minimal-pair contrast load.

    Returns a symmetric score in ``[0.0, 1.0]`` measuring how strongly merging ``pair[0]``
    and ``pair[1]`` would create homophony and collapse contrastive lexical environments in
    the live lexicon ``forms``.
    """
    if not forms:
        return 0.0
    unique_words: list[tuple[str, ...]] = list(
        dict.fromkeys(
            tuple(s.symbol if s.symbol in BIPA_INVENTORY else canonicalize_bipa_token(s.symbol) for s in form.slots)
            for form in forms
        )
    )
    return compute_functional_load_from_words(pair, unique_words)


__all__ = [
    "PhonemeInventory",
    "compute_functional_load",
    "sample_proto_inventory",
]
