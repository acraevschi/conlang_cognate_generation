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
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
    validate_bipa_token,
)
from conlang_cognate_generation.priors.loader import BundledPriors, InventoryQuantiles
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
    "A1",
    "A2",
    "B1",
    "B2",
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


@dataclass(frozen=True, slots=True)
class PhonemeInventory:
    """Immutable canonical BIPA phoneme inventory plus per-lineage tonal realization state."""

    consonants: tuple[str, ...]
    vowels: tuple[str, ...]
    is_tonal: bool = False
    tone_categories: tuple[str, ...] = ()
    tone_realization_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canon_c: list[str] = []
        for seg in self.consonants:
            fv = BIPA_INVENTORY.get(seg)
            if fv is not None:
                tok = seg
            else:
                tok = validate_bipa_token(seg, allow_chao_tone=False)
                fv = get_feature_vector(tok)
            if fv["syllabic"] != "-":
                raise ValueError(f"Expected consonant (-syllabic), got {tok!r}")
            canon_c.append(tok)

        canon_v: list[str] = []
        for seg in self.vowels:
            fv = BIPA_INVENTORY.get(seg)
            if fv is not None:
                tok = seg
            else:
                tok = validate_bipa_token(seg, allow_chao_tone=False)
                fv = get_feature_vector(tok)
            if fv["syllabic"] != "+":
                raise ValueError(f"Expected vowel (+syllabic), got {tok!r}")
            canon_v.append(tok)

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
        object.__setattr__(self, "consonants", tuple(sorted(dict.fromkeys(canon_c))))
        object.__setattr__(self, "vowels", tuple(sorted(dict.fromkeys(canon_v))))
        object.__setattr__(self, "tone_categories", norm_cats)
        object.__setattr__(self, "tone_realization_map", norm_tone_map)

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
        """Return a new ``PhonemeInventory`` adding/removing canonical BIPA segments."""
        cons = set(self.consonants)
        vows = set(self.vowels)
        for seg in remove:
            canon = canonicalize_bipa_token(seg)
            cons.discard(canon)
            vows.discard(canon)
        for seg in add:
            tok = validate_bipa_token(seg, allow_chao_tone=False)
            fv = get_feature_vector(tok)
            if fv["syllabic"] == "+":
                vows.add(tok)
            else:
                cons.add(tok)
        return PhonemeInventory(
            consonants=tuple(sorted(cons)),
            vowels=tuple(sorted(vows)),
            is_tonal=self.is_tonal,
            tone_categories=self.tone_categories,
            tone_realization_map=dict(self.tone_realization_map),
        )

    def with_tonal_state(
        self,
        *,
        is_tonal: bool,
        tone_categories: Sequence[str],
        tone_realization_map: Mapping[str, str],
    ) -> PhonemeInventory:
        """Return a new ``PhonemeInventory`` with updated tonal categories & Chao realizations."""
        return PhonemeInventory(
            consonants=self.consonants,
            vowels=self.vowels,
            is_tonal=is_tonal,
            tone_categories=tuple(tone_categories),
            tone_realization_map=dict(tone_realization_map),
        )

    @classmethod
    def from_forms(
        cls,
        forms: Sequence[WordForm],
        *,
        is_tonal: bool | None = None,
        tone_categories: Sequence[str] | None = None,
        tone_realization_map: Mapping[str, str] | None = None,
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
            tone_categories=final_cats,
            tone_realization_map=inferred_map,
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


def sample_proto_inventory(
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
) -> PhonemeInventory:
    """Sample a typologically realistic proto-inventory calibrated to BDPROTO + PHOIBLE priors.

    - Samples ``|C|`` and ``|V|`` within ``PhonologyConfig`` bounds weighted by
      ``priors.inventory.bdproto`` quantiles.
    - Selects universal core anchors + implicational series (voiced stops, aspirated stops,
      ejectives, uvulars, affricates, palatals, retroflexes, labiovelars, front rounded
      vowels, long vowels, nasal vowels, and laryngeal codas ``ʔ``/``h`` boosted when
      ``tonogenesis_probability > 0``) using ``blended_anchor_weights`` and
      ``series_prevalence``.
    - Initializes tonal categories & Chao realizations if ``config.prosody_tone.initial_tonal``.
    """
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

    c_weights = {
        canonicalize_bipa_token(k): float(v)
        for k, v in priors.inventory.blended_anchor_weights.get("consonants", {}).items()
        if is_known_bipa_segment(k) and get_feature_vector(k)["syllabic"] == "-"
    }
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

    # Laryngeal codas (ʔ, h) — strongly boosted when tonogenesis_probability > 0.
    tono_prob = float(t_cfg.tonogenesis_probability)
    reg_prob = float(t_cfg.registrogenesis_probability)
    if tono_prob >= 0.45:
        selected_c.update(("ʔ", "h"))
        protected_c.update(("ʔ", "h"))
    elif tono_prob > 0.0:
        p_h = min(0.95, c_weights.get("h", 0.54) + 0.65 * tono_prob)
        p_glot = min(0.95, c_weights.get("ʔ", 0.46) + 0.65 * tono_prob)
        if rng.random() < p_h:
            selected_c.add("h")
            protected_c.add("h")
        if rng.random() < p_glot:
            selected_c.add("ʔ")
            protected_c.add("ʔ")
    else:
        if rng.random() < c_weights.get("h", 0.54):
            selected_c.add("h")
        if rng.random() < c_weights.get("ʔ", 0.46):
            selected_c.add("ʔ")

    # Voiced stops series (b, d, g) — slightly boosted when tonogenesis/registrogenesis enabled.
    voiced_rate = min(0.95, _series_rate(priors, "voiced_stop", 0.58) + 0.35 * max(tono_prob, reg_prob))
    has_voiced_stops = bool(rng.random() < voiced_rate)
    if has_voiced_stops:
        selected_c.update(("b", "d", "g"))
        if tono_prob >= 0.45 or reg_prob >= 0.35:
            protected_c.update(("b", "d", "g"))

    # Velar nasal ŋ (implied by voiced stops / nasal series)
    if rng.random() < c_weights.get("ŋ", 0.57):
        selected_c.add("ŋ")

    # Aspirated stops (pʰ, tʰ, kʰ)
    asp_rate = _series_rate(priors, "aspirated_stop", 0.16)
    if target_c >= 16 and rng.random() < asp_rate:
        selected_c.update(("pʰ", "tʰ", "kʰ"))

    # Ejectives (pʼ, tʼ, kʼ) — implicational on voiceless stops
    ej_rate = _series_rate(priors, "ejective", 0.15)
    if target_c >= 18 and rng.random() < ej_rate:
        selected_c.update(("pʼ", "tʼ", "kʼ"))

    # Uvulars (q, χ; plus ɢ if voiced stops)
    uv_rate = _series_rate(priors, "uvular", 0.22)
    if target_c >= 16 and rng.random() < uv_rate:
        selected_c.update(("q", "χ"))
        if has_voiced_stops and rng.random() < 0.4:
            selected_c.add("ɢ")

    # Affricates (ts, tʃ; plus dz, dʒ if voiced stops)
    aff_rate = max(c_weights.get("ts", 0.27), c_weights.get("tʃ", 0.29))
    if target_c >= 15 and rng.random() < aff_rate:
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

    # Retroflexes (ʈ, ɳ, ʂ)
    ret_rate = _series_rate(priors, "retroflex", 0.21)
    if target_c >= 20 and rng.random() < ret_rate:
        selected_c.update(("ʈ", "ɳ", "ʂ"))

    # Fill or trim consonants to exact `target_c`.
    if len(selected_c) < target_c:
        needed = target_c - len(selected_c)
        pool = [(sym, w) for sym, w in sorted(c_weights.items()) if sym not in selected_c]
        selected_c.update(_weighted_sample_without_replacement(pool, needed, rng))
        if len(selected_c) < target_c:
            extra_pool = [
                sym
                for sym in ALL_BIPA_SEGMENTS
                if sym not in selected_c and BIPA_INVENTORY[sym]["syllabic"] == "-"
            ]
            rng.shuffle(extra_pool)
            selected_c.update(extra_pool[: target_c - len(selected_c)])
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

    # Long vowels (aː, iː, uː, eː, oː) — implicational on corresponding short vowels
    lv_rate = _series_rate(priors, "long_vowel", 0.41)
    if target_v >= 7 and rng.random() < lv_rate:
        for base_v in ("a", "i", "u", "e", "o"):
            long_v = canonicalize_bipa_token(base_v + "ː")
            if base_v in selected_v and is_known_bipa_segment(long_v) and len(selected_v) < target_v:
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
        pool = [(sym, w) for sym, w in sorted(v_weights.items()) if sym not in selected_v]
        selected_v.update(_weighted_sample_without_replacement(pool, needed, rng))
        if len(selected_v) < target_v:
            extra_v = [
                sym
                for sym in ALL_BIPA_SEGMENTS
                if sym not in selected_v and BIPA_INVENTORY[sym]["syllabic"] == "+"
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

    # --- 3. Initial Tonal State ---
    is_tonal = bool(t_cfg.initial_tonal)
    tone_categories: tuple[str, ...] = ()
    tone_realization_map: dict[str, str] = {}
    if is_tonal:
        k_tones = t_cfg.initial_tone_count
        labels = tuple(
            _DEFAULT_INITIAL_TONE_LABELS[i] if i < len(_DEFAULT_INITIAL_TONE_LABELS) else f"T{i + 1}"
            for i in range(k_tones)
        )
        chao_candidates = [
            (chao, float(prob))
            for chao, prob in sorted(priors.tonogenesis.chao_tone_probs.items())
            if is_chao_tone_token(chao) and len(chao) <= t_cfg.max_targets_per_tbu
        ]
        # Ensure distinct Chao contours for all initial tone categories.
        sampled_chaos = _weighted_sample_without_replacement(chao_candidates, k_tones, rng)
        if len(sampled_chaos) < k_tones and t_cfg.max_targets_per_tbu == 1:
            remaining_level = [
                (tone, 1.0)
                for tone in _FALLBACK_LEVEL_CHAO_TONES
                if tone not in sampled_chaos
            ]
            sampled_chaos.extend(
                _weighted_sample_without_replacement(
                    remaining_level, k_tones - len(sampled_chaos), rng
                )
            )
        for fallback in _FALLBACK_CHAO_CONTOURS:
            if len(sampled_chaos) >= k_tones:
                break
            if fallback not in sampled_chaos and len(fallback) <= t_cfg.max_targets_per_tbu:
                sampled_chaos.append(fallback)
        if len(sampled_chaos) < k_tones:
            raise ValueError(
                f"Cannot sample {k_tones} distinct Chao tones with max_targets_per_tbu={t_cfg.max_targets_per_tbu}"
            )
        tone_categories = labels
        tone_realization_map = {
            cat: sampled_chaos[idx] for idx, cat in enumerate(labels)
        }

    return PhonemeInventory(
        consonants=tuple(sorted(selected_c)),
        vowels=tuple(sorted(selected_v)),
        is_tonal=is_tonal,
        tone_categories=tone_categories,
        tone_realization_map=tone_realization_map,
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
