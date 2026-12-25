"""Root proto-lexicon & 3x latent semantic-shift pool initialization.

Samples core concepts (``CONCEPT_001``..``CONCEPT_{N}``) and latent pool items
(``POOL_0001``..``POOL_{M}``) from SynthPhylo's bundled empirical concept priors
(WOLD / Pagel / Holman / Tadmor / CLICS3) and generates phonotactically weighted
root stems enforcing strict surface non-homophony at ``t = 0``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
import math
import re
from typing import Any, Final

import numpy as np
from pydantic import Field

from conlang_cognate_generation.phonology.features import (
    ToneLevel,
    canonicalize_bipa_token,
    default_chao_realization_table,
    get_feature_vector,
    is_chao_tone_token,
    is_known_bipa_segment,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import (
    LARYNGEAL_SYMBOLS,
    SINOSPHERE_ALLOWED_CODAS,
    DonorEnvelope,
    PhonotacticSampler,
    is_coda_consonant_licensed,
)
from conlang_cognate_generation.phonology.prosody import (
    chao_to_targets,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import (
    BundledPriors,
    ConceptPriorEntry,
    ConceptPriors,
    PhonotacticPriors,
)
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NonEmptyStr,
    PartOfSpeech,
    PosFloat,
    PresetName,
    SandhiRegime,
    SynthPhyloModel,
    ToneDomain,
    ToneRegime,
    UnitFloat,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import (
    LexiconConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    ToneLevelVal,
    WordForm,
)

SyllabifyFn = Callable[[WordForm], WordForm]

_SAFE_FRAG_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_.-]+")

# Unstressed reduced vowels kept toneless (Ø) in non-final open minor presyllables (synced with B4.1).
_REDUCED_PRESYLLABLE_VOWELS: Final[frozenset[str]] = frozenset({"ə", "ɨ"})
# Core structural anchor segments ensured >= 2 tokens at N00 (B3.2).
_CORE_ANCHOR_SEGMENTS: Final[frozenset[str]] = frozenset({"p", "t", "k", "m", "n", "a", "i", "u"})
_LEVEL_CHAO_BY_TARGET: Final[dict[ToneLevelVal, str]] = {"H": "⁵", "M": "³", "L": "¹"}

# Canonical ordered initial tone prototypes (targets up to 3 H/M/L levels).
_CANONICAL_INITIAL_TONE_PROTOTYPES: Final[tuple[tuple[ToneLevelVal, ...], ...]] = (
    ("H",),
    ("L",),
    ("M",),
    ("H", "L"),
    ("L", "H"),
    ("H", "M"),
    ("M", "L"),
    ("M", "L", "H"),
)


def sanitize_id_fragment(raw: str) -> str:
    """Convert an arbitrary label (e.g. ``'N00->N01'``) into a safe identifier fragment."""
    cleaned = raw.replace("->", "_to_")
    cleaned = _SAFE_FRAG_RE.sub("_", cleaned).strip("_")
    if not cleaned:
        return "X"
    if not cleaned[0].isalnum():
        cleaned = "X_" + cleaned
    return cleaned


class ConceptProfile(SynthPhyloModel):
    """Blind-safe empirical concept metadata (debug glosses are stored separately)."""

    concept_id: NonEmptyStr
    is_latent: bool = False
    pos: PartOfSpeech
    stability_gamma: PosFloat
    borrowability_b: UnitFloat
    semantic_cluster_id: int = Field(ge=-1)
    source_wold_id: NonEmptyStr | None = None


class InitializedProtoLexicon(SynthPhyloModel):
    """Complete root proto-lexicon (core concepts + co-evolving latent pool) at ``t = 0``."""

    variety_id: NonEmptyStr = "N00"
    core_concepts: tuple[ConceptProfile, ...] = Field(min_length=1)
    pool_concepts: tuple[ConceptProfile, ...] = ()
    core_lexicon: dict[NonEmptyStr, LexemeEntry]
    latent_pool: dict[NonEmptyStr, LexemeEntry]
    debug_glosses: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    tone_realization_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    tone_targets_map: dict[NonEmptyStr, tuple[ToneLevelVal, ...]] = Field(default_factory=dict)
    tone_regime: ToneRegime = ToneRegime.ATONAL
    tone_domain: ToneDomain = ToneDomain.NONE
    affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS
    sandhi_regime: SandhiRegime = SandhiRegime.NONE
    checked_tone_categories: tuple[NonEmptyStr, ...] = ()

    def concept_profiles_by_id(self) -> dict[str, ConceptProfile]:
        """Return ``{concept_id: ConceptProfile}`` across core and latent pool items."""
        out: dict[str, ConceptProfile] = {}
        for prof in self.core_concepts:
            out[prof.concept_id] = prof
        for prof in self.pool_concepts:
            out[prof.concept_id] = prof
        return out

    def all_lexemes(self) -> dict[str, LexemeEntry]:
        """Return merged dictionary of core and latent-pool ``LexemeEntry`` objects."""
        merged = dict(self.core_lexicon)
        merged.update(self.latent_pool)
        return merged


def _build_initial_tone_inventory(
    prosody_config: ProsodyToneConfig,
) -> tuple[dict[str, str], dict[str, tuple[ToneLevelVal, ...]]]:
    """Construct deterministic initial tone categories ``T1..TK`` when ``initial_tonal=True``."""
    if not prosody_config.initial_tonal or prosody_config.initial_tone_count <= 0:
        return {}, {}

    base_table = default_chao_realization_table()
    max_t = int(prosody_config.max_targets_per_tbu)
    k = int(prosody_config.initial_tone_count)

    # Deduplicate normalized target sequences respecting max_targets_per_tbu.
    candidates: list[tuple[ToneLevelVal, ...]] = []
    seen_targets: set[tuple[ToneLevelVal, ...]] = set()
    extra_pool: tuple[tuple[ToneLevelVal, ...], ...] = _CANONICAL_INITIAL_TONE_PROTOTYPES + (
        ("L", "M"),
        ("M", "H"),
        ("H", "L", "H"),
        ("L", "H", "L"),
        ("L", "M", "H"),
        ("H", "M", "L"),
    )
    for proto in extra_pool:
        norm = normalize_tone_targets(proto, max_targets=max_t)
        if norm not in seen_targets:
            seen_targets.add(norm)
            candidates.append(norm)
        if len(candidates) >= k:
            break

    # If max_targets=1, restrict fallback Chao realizations strictly to level tones.
    fallback_level_chao: tuple[str, ...] = (
        ("⁵⁵", "¹¹", "³³", "⁴⁴", "²²")
        if max_t == 1
        else ("⁵⁵", "¹¹", "³³", "⁴⁴", "²²", "⁵³", "³¹", "¹³")
    )
    realization_map: dict[str, str] = {}
    targets_map: dict[str, tuple[ToneLevelVal, ...]] = {}
    used_chao: set[str] = set()

    for idx in range(k):
        cat = f"T{idx + 1}"
        if idx < len(candidates):
            targets = candidates[idx]
            chao = realize_tone_autosegment(targets, base_table, max_targets=max_t)
        else:
            chao = next(
                (c for c in fallback_level_chao if c not in used_chao),
                fallback_level_chao[idx % len(fallback_level_chao)],
            )
            targets = chao_to_targets(chao, max_targets=max_t)
        if chao in used_chao:
            chao = next((c for c in fallback_level_chao if c not in used_chao), chao)
            targets = chao_to_targets(chao, max_targets=max_t)
        used_chao.add(chao)
        realization_map[cat] = chao
        targets_map[cat] = targets

    return realization_map, targets_map


def _split_and_validate_inventory(
    consonants: Sequence[str],
    vowels: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Validate and canonicalize active consonant and vowel BIPA inventories."""
    clean_c: list[str] = []
    seen_c: set[str] = set()
    for sym in consonants:
        canon = validate_bipa_token(sym, allow_chao_tone=False)
        if not is_known_bipa_segment(canon):
            raise ValueError(f"Unknown BIPA consonant segment: {canon!r}")
        if get_feature_vector(canon)["syllabic"] == "+":
            raise ValueError(f"Segment {canon!r} is syllabic (+) and cannot be in consonants")
        if canon not in seen_c:
            seen_c.add(canon)
            clean_c.append(canon)

    clean_v: list[str] = []
    seen_v: set[str] = set()
    for sym in vowels:
        canon = validate_bipa_token(sym, allow_chao_tone=False)
        if not is_known_bipa_segment(canon):
            raise ValueError(f"Unknown BIPA vowel segment: {canon!r}")
        if get_feature_vector(canon)["syllabic"] != "+":
            raise ValueError(f"Segment {canon!r} is non-syllabic and cannot be in vowels")
        if canon not in seen_v:
            seen_v.add(canon)
            clean_v.append(canon)

    if not clean_c:
        raise ValueError("Root consonant inventory must be non-empty")
    if not clean_v:
        raise ValueError("Root vowel inventory must be non-empty")
    return tuple(clean_c), tuple(clean_v)


def _positional_segment_weights(
    segments: Sequence[str],
    *,
    is_vowel: bool,
    position: str,
    phonotactic: PhonotacticPriors | None,
) -> np.ndarray:
    """Intersect active inventory with ``priors.phonotactic.positional_bipa_weights``."""
    n = len(segments)
    if phonotactic is None:
        return np.full(n, 1.0 / n, dtype=np.float64)

    pos_map = phonotactic.positional_bipa_weights.get(position, {})
    class_key = "vowels" if is_vowel else "consonants"
    class_map = phonotactic.positional_bipa_weights.get(class_key, {})

    raw = np.empty(n, dtype=np.float64)
    # Smooth floor ensures rare inventory segments still appear with non-zero mass.
    floor = 0.0025
    for idx, sym in enumerate(segments):
        w_pos = float(pos_map.get(sym, 0.0))
        w_cls = float(class_map.get(sym, 0.0))
        if w_pos > 0.0 and w_cls > 0.0:
            raw[idx] = 0.65 * w_pos + 0.35 * w_cls
        elif w_cls > 0.0:
            raw[idx] = 0.50 * w_cls + floor
        elif w_pos > 0.0:
            raw[idx] = 0.50 * w_pos + floor
        else:
            raw[idx] = floor

    total = float(np.sum(raw))
    if total <= 0.0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    return raw / total


_SAMPLER_CACHE: dict[tuple[Any, ...], PhonotacticSampler] = {}


def _get_cached_phonotactic_sampler(
    clean_c: tuple[str, ...],
    clean_v: tuple[str, ...],
    phonotactic: PhonotacticPriors,
    grammar: SyllabificationGrammar | None,
) -> PhonotacticSampler:
    g_key = (
        (
            grammar.max_onset,
            grammar.max_coda,
            grammar.allow_medial_glide,
            grammar.allow_medial_liquid,
            grammar.allow_initial_geminates,
        )
        if grammar is not None
        else None
    )
    key = (clean_c, clean_v, id(phonotactic), g_key)
    cached = _SAMPLER_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_SAMPLER_CACHE) >= 24:
        _SAMPLER_CACHE.clear()
    sampler = PhonotacticSampler(
        clean_c,
        clean_v,
        phonotactic_priors=phonotactic,
        grammar=grammar,
    )
    _SAMPLER_CACHE[key] = sampler
    return sampler


def sample_cv_skeleton(
    phonotactic: PhonotacticPriors | None,
    rng: np.random.Generator,
    *,
    min_length: int = 2,
    max_length: int = 8,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
) -> str:
    """Sample a CV morpheme template containing at least one vowel nucleus.

    When ``sampler`` is supplied (with an empirical donor envelope), delegates to
    ``sampler.sample_skeleton``; otherwise samples from ``phonotactic.morpheme_cv_templates``.
    When ``grammar`` is provided, restricts candidate templates to skeletons
    satisfying ``is_skeleton_licit_for_grammar(skel, grammar)`` (falling back to
    ``"CV"`` / ``"CVCV"`` if all templates are filtered out).
    """
    if sampler is not None:
        return sampler.sample_skeleton(
            rng,
            min_length=min_length,
            max_length=max_length,
            grammar=grammar,
        )
    if phonotactic is None or not phonotactic.morpheme_cv_templates:
        fallback_pairs: tuple[tuple[str, float], ...] = (
            ("CV", 0.28),
            ("CVCV", 0.28),
            ("CVC", 0.22),
            ("CVCVC", 0.14),
            ("VCV", 0.08),
        )
        if grammar is not None:
            filtered = tuple(
                (skel, w)
                for skel, w in fallback_pairs
                if is_skeleton_licit_for_grammar(skel, grammar)
            )
            if not filtered:
                filtered = (("CV", 1.0),) if max_length < 4 else (("CV", 0.50), ("CVCV", 0.50))
        else:
            filtered = fallback_pairs
        weights = np.array([w for _, w in filtered], dtype=np.float64)
        weights /= float(np.sum(weights))
        idx = int(rng.choice(len(filtered), p=weights))
        return filtered[idx][0]

    eligible = [
        t
        for t in phonotactic.morpheme_cv_templates
        if "V" in t.skeleton
        and min_length <= len(t.skeleton) <= max_length
        and (grammar is None or is_skeleton_licit_for_grammar(t.skeleton, grammar))
    ]
    if not eligible:
        eligible = [
            t
            for t in phonotactic.morpheme_cv_templates
            if "V" in t.skeleton
            and (grammar is None or is_skeleton_licit_for_grammar(t.skeleton, grammar))
        ]
    if not eligible:
        open_fallback = ("CV",) if max_length < 4 else ("CV", "CVCV")
        return open_fallback[int(rng.integers(0, len(open_fallback)))]
    probs = np.array([float(t.prob) for t in eligible], dtype=np.float64)
    probs = probs / float(np.sum(probs))
    idx = int(rng.choice(len(eligible), p=probs))
    return eligible[idx].skeleton


def generate_phonotactic_segments(
    skeleton: str,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    phonotactic: PhonotacticPriors | None = None,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
) -> tuple[str, ...]:
    """Realize a CV skeleton as canonical BIPA tokens weighted by positional + Model C phonotactics."""
    if sampler is not None:
        return sampler.sample_segments(skeleton, rng, grammar=grammar)

    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)
    if (
        phonotactic is not None
        and getattr(phonotactic, "phonotactic_model", None)
        and len(skeleton) >= 2
        and all(ch in ("C", "V") for ch in skeleton)
    ):
        cached_sampler = _get_cached_phonotactic_sampler(clean_c, clean_v, phonotactic, grammar)
        return cached_sampler.sample_segments(skeleton, rng, grammar=grammar)

    c_weights = {
        pos: _positional_segment_weights(clean_c, is_vowel=False, position=pos, phonotactic=phonotactic)
        for pos in ("initial", "medial", "final")
    }
    v_weights = {
        pos: _positional_segment_weights(clean_v, is_vowel=True, position=pos, phonotactic=phonotactic)
        for pos in ("initial", "medial", "final")
    }

    n_chars = len(skeleton)
    out: list[str] = []
    for idx, kind in enumerate(skeleton):
        if idx == 0:
            pos = "initial"
        elif idx == n_chars - 1:
            pos = "final"
        else:
            pos = "medial"

        if kind == "C":
            if (
                idx == 0
                and (grammar is None or not grammar.allow_initial_geminates)
                and any(get_feature_vector(c)["long"] != "+" for c in clean_c)
            ):
                w_init = c_weights[pos].copy()
                for ci, c_sym in enumerate(clean_c):
                    if get_feature_vector(c_sym)["long"] == "+":
                        w_init[ci] = 0.0
                if float(w_init.sum()) > 0.0:
                    w_init /= float(w_init.sum())
                    sym = clean_c[int(rng.choice(len(clean_c), p=w_init))]
                else:
                    sym = clean_c[int(rng.choice(len(clean_c), p=c_weights[pos]))]
            else:
                sym = clean_c[int(rng.choice(len(clean_c), p=c_weights[pos]))]
            # Avoid identical adjacent consonant geminate sequences in root stems.
            if out and out[-1] == sym and len(clean_c) > 1:
                for _ in range(4):
                    alt = clean_c[int(rng.choice(len(clean_c), p=c_weights[pos]))]
                    if alt != sym:
                        sym = alt
                        break
            out.append(sym)
        elif kind == "V":
            sym = clean_v[int(rng.choice(len(clean_v), p=v_weights[pos]))]
            # Iter-7 SP3: Avoid monomorphemic same-base-quality vowel hiatus (V_i V_i, V_iː V_i, V_i V_iː)
            # whenever >= 2 distinct base vowel qualities exist in the inventory.
            if out and get_feature_vector(out[-1])["syllabic"] == "+":
                prev_base_v = out[-1].replace("ː", "")
                if sym.replace("ː", "") == prev_base_v and len({v.replace("ː", "") for v in clean_v}) >= 2:
                    alt_w = v_weights[pos].copy()
                    for vi, v_cand in enumerate(clean_v):
                        if v_cand.replace("ː", "") == prev_base_v:
                            alt_w[vi] = 0.0
                    if float(alt_w.sum()) > 0.0:
                        alt_w /= float(alt_w.sum())
                        sym = clean_v[int(rng.choice(len(clean_v), p=alt_w))]
            out.append(sym)
        else:
            raise ValueError(f"Unsupported CV skeleton symbol {kind!r} in {skeleton!r}")

    return tuple(out)


def _is_checked_coda_symbol(sym: str) -> bool:
    """Return True if ``sym`` is an obstruent stop or glottal stop licensing checked ``D`` tone."""
    fv = get_feature_vector(sym)
    return (fv["sonorant"] == "-" and fv["continuant"] == "-") or sym == "ʔ"


def _is_reduced_minor_presyllable(
    *,
    syl_pos: int,
    total_syls: int,
    nuc_symbol: str,
    has_coda: bool,
    is_stressed: bool,
    keep_reduced: bool,
) -> bool:
    """Return True for an unstressed, open, short reduced ``Cə-`` minor presyllable."""
    if not keep_reduced or total_syls < 2 or syl_pos >= total_syls - 1:
        return False
    if is_stressed or has_coda:
        return False
    if nuc_symbol not in _REDUCED_PRESYLLABLE_VOWELS:
        return False
    return get_feature_vector(nuc_symbol)["long"] == "-"


def _chao_mean_level(chao: str) -> float:
    if is_chao_tone_token(chao):
        lvls = parse_chao_tone(chao)
        if lvls:
            return sum(lvls) / float(len(lvls))
    return 3.0


def _pick_high_tone_category(
    smooth_cats: Sequence[str],
    tone_realization_map: Mapping[str, str],
) -> str:
    """Select the canonical High (``H``) category from ``smooth_cats``."""
    if "H" in smooth_cats:
        return "H"
    return max(
        smooth_cats,
        key=lambda cat: (_chao_mean_level(tone_realization_map[cat]), cat),
    )


def _resolve_targets_for_cat(
    cat: str,
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
) -> tuple[ToneLevelVal, ...]:
    chao = tone_realization_map[cat]
    if tone_targets_map is not None and cat in tone_targets_map:
        return tone_targets_map[cat]
    return chao_to_targets(chao) if is_chao_tone_token(chao) else ("M",)


def _is_privative_tone_system(
    smooth_cats: Sequence[str],
    tone_realization_map: Mapping[str, str],
    tone_domain: ToneDomain | None = None,
) -> bool:
    """Return True if the active tone system is privative/culminative (H vs Ø, <=1 overt contour)."""
    overt_count = sum(1 for v in tone_realization_map.values() if str(v).strip())
    if overt_count > 1:
        return False
    if is_true_privative_zero_tone_system(tone_domain, tone_realization_map):
        return True
    if tone_domain is ToneDomain.WORD_CULMINATIVE:
        return True
    if len(smooth_cats) == 1 and smooth_cats[0] == "H":
        return True
    return False


def _resolve_single_level_tone(
    level_target: ToneLevelVal,
    smooth_cats: Sequence[str],
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    *,
    tone_domain: ToneDomain | None = None,
) -> tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None]:
    """Resolve a declared category in ``smooth_cats`` for ``level_target``.

    - In privative/culminative systems (``H`` vs ``Ø``), returns ``(None, None, None)``
      for non-``H`` targets (never fabricating an undeclared ``tone_category=None`` low tone).
    - In non-privative systems, prefers an exact single-level category and otherwise snaps
      to the declared category in ``smooth_cats`` closest in mean Chao height (never
      fabricating an undeclared Chao token).
    """
    if _is_privative_tone_system(smooth_cats, tone_realization_map, tone_domain):
        if level_target != "H":
            return None, None, None
        h_cat = _pick_high_tone_category(smooth_cats, tone_realization_map)
        return (
            _resolve_targets_for_cat(h_cat, tone_realization_map, tone_targets_map),
            tone_realization_map[h_cat],
            h_cat,
        )

    for cat in smooth_cats:
        tgts = _resolve_targets_for_cat(cat, tone_realization_map, tone_targets_map)
        if tgts == (level_target,):
            return tgts, tone_realization_map[cat], cat

    if not smooth_cats:
        return None, None, None
    desired_pitch = {"H": 5.0, "M": 3.0, "L": 1.0}[level_target]
    best_cat = min(
        smooth_cats,
        key=lambda cat: (
            abs(_chao_mean_level(tone_realization_map[cat]) - desired_pitch),
            0 if len(set(parse_chao_tone(tone_realization_map[cat]))) <= 1 else 1
            if is_chao_tone_token(tone_realization_map[cat])
            else 1,
            cat,
        ),
    )
    return (
        _resolve_targets_for_cat(best_cat, tone_realization_map, tone_targets_map),
        tone_realization_map[best_cat],
        best_cat,
    )


def _resolve_root_tone_plan(
    prosody_config: ProsodyToneConfig,
    rng: np.random.Generator,
    *,
    inventory: Any | None = None,
) -> tuple[
    ToneRegime,
    ToneDomain,
    AffixTonePolicy,
    SandhiRegime,
    tuple[str, ...],
    dict[str, str],
    dict[str, tuple[ToneLevelVal, ...]],
]:
    """Resolve ``t = 0`` tonal regime, domain, affix policy, sandhi, and tone maps."""
    max_t = int(prosody_config.max_targets_per_tbu)

    if inventory is not None:
        inv_tonal = bool(getattr(inventory, "is_tonal", False))
        inv_map = dict(getattr(inventory, "tone_realization_map", {}) or {})
        if not inv_tonal or not inv_map:
            return (
                ToneRegime.ATONAL,
                ToneDomain.NONE,
                AffixTonePolicy.TONELESS,
                SandhiRegime.NONE,
                (),
                {},
                {},
            )
        inv_regime = getattr(inventory, "tone_regime", None)
        if inv_regime is None or inv_regime is ToneRegime.ATONAL:
            inv_regime = ToneRegime.SIMPLE if len(inv_map) <= 2 else ToneRegime.COMPLEX
        inv_domain = getattr(inventory, "tone_domain", None)
        if inv_domain is None or inv_domain is ToneDomain.NONE:
            inv_domain = (
                ToneDomain.WORD_CULMINATIVE
                if inv_regime is ToneRegime.SIMPLE
                else ToneDomain.OMNISYLLABIC_CONTOUR
            )
        inv_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
        inv_sandhi = getattr(inventory, "sandhi_regime", SandhiRegime.NONE)
        inv_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())
        inv_targets = {
            cat: (chao_to_targets(chao, max_targets=max_t) if is_chao_tone_token(chao) else ("M",))
            for cat, chao in inv_map.items()
        }
        return (
            inv_regime,
            inv_domain,
            inv_policy,
            inv_sandhi,
            inv_checked,
            inv_map,
            inv_targets,
        )

    mode = str(getattr(prosody_config, "initial_tone_mode", "atonal"))
    if mode == "prior":
        draw = float(rng.random())
        if draw < 0.583:
            regime = ToneRegime.ATONAL
        elif draw < 0.583 + 0.250:
            regime = ToneRegime.SIMPLE
        else:
            regime = ToneRegime.COMPLEX
    elif mode == "simple":
        regime = ToneRegime.SIMPLE
    elif mode == "complex":
        regime = ToneRegime.COMPLEX
    elif prosody_config.initial_tonal and (prosody_config.initial_tone_count or 0) > 0:
        regime = (
            ToneRegime.SIMPLE
            if int(prosody_config.initial_tone_count or 0) <= 2
            else ToneRegime.COMPLEX
        )
    else:
        regime = ToneRegime.ATONAL

    if regime is ToneRegime.ATONAL:
        return (
            ToneRegime.ATONAL,
            ToneDomain.NONE,
            AffixTonePolicy.TONELESS,
            SandhiRegime.NONE,
            (),
            {},
            {},
        )

    if regime is ToneRegime.SIMPLE:
        if prosody_config.initial_tone_domain is not None:
            domain = prosody_config.initial_tone_domain
        elif mode == "prior":
            doms = (
                ToneDomain.WORD_CULMINATIVE,
                ToneDomain.WORD_MELODY,
                ToneDomain.SYLLABLE_PRIVATIVE,
            )
            domain = doms[int(rng.choice(len(doms), p=(0.40, 0.25, 0.35)))]
        else:
            domain = ToneDomain.WORD_CULMINATIVE

        if prosody_config.affix_tone_policy is not None:
            policy = prosody_config.affix_tone_policy
        else:
            pols = (
                AffixTonePolicy.TONELESS,
                AffixTonePolicy.STEM_SPREAD,
                AffixTonePolicy.DEFAULT_LOW,
                AffixTonePolicy.POLAR,
            )
            policy = pols[int(rng.choice(len(pols), p=(0.60, 0.18, 0.12, 0.10)))]

        if prosody_config.sandhi_regime is not None:
            sandhi = prosody_config.sandhi_regime
        else:
            sands = (SandhiRegime.MEEUSSEN_LEFT, SandhiRegime.MEEUSSEN_RIGHT, SandhiRegime.NONE)
            sandhi = sands[int(rng.choice(len(sands), p=(0.55, 0.25, 0.20)))]

        if mode == "prior":
            if domain in (ToneDomain.WORD_CULMINATIVE, ToneDomain.SYLLABLE_PRIVATIVE):
                rmap: dict[str, str] = {"H": "⁵"}
                tmap: dict[str, tuple[ToneLevelVal, ...]] = {"H": ("H",)}
            else:
                rmap = {"H": "⁵⁵", "L": "²¹", "HL": "⁵¹", "LH": "¹⁵"}
                tmap = {"H": ("H",), "L": ("L",), "HL": ("H", "L"), "LH": ("L", "H")}
        else:
            rmap, tmap = _build_initial_tone_inventory(prosody_config)
        if (
            domain is ToneDomain.SYLLABLE_PRIVATIVE
            and not is_true_privative_zero_tone_system(domain, rmap)
        ):
            domain = ToneDomain.OMNISYLLABIC_CONTOUR
        return regime, domain, policy, sandhi, (), rmap, tmap

    # ToneRegime.COMPLEX
    domain = prosody_config.initial_tone_domain or ToneDomain.OMNISYLLABIC_CONTOUR
    if prosody_config.affix_tone_policy is not None:
        policy = prosody_config.affix_tone_policy
    else:
        pols = (
            AffixTonePolicy.TONELESS,
            AffixTonePolicy.DEFAULT_LOW,
            AffixTonePolicy.STEM_SPREAD,
            AffixTonePolicy.POLAR,
        )
        policy = pols[int(rng.choice(len(pols), p=(0.70, 0.15, 0.10, 0.05)))]

    if prosody_config.sandhi_regime is not None:
        sandhi = prosody_config.sandhi_regime
    else:
        sands = (SandhiRegime.RIGHT_DOMINANT, SandhiRegime.LEFT_DOMINANT, SandhiRegime.NONE)
        sandhi = sands[int(rng.choice(len(sands), p=(0.65, 0.25, 0.10)))]

    if mode == "prior":
        count_choices = (3, 4, 5, 6)
        k_tones = count_choices[int(rng.choice(len(count_choices), p=(0.45, 0.32, 0.15, 0.08)))]
        eff_cfg = prosody_config.model_copy(
            update={
                "initial_tone_mode": "complex",
                "initial_tonal": True,
                "initial_tone_count": k_tones,
            }
        )
        rmap, tmap = _build_initial_tone_inventory(eff_cfg)
    else:
        rmap, tmap = _build_initial_tone_inventory(prosody_config)
    return regime, domain, policy, sandhi, (), rmap, tmap


def build_stem_word_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    segments: Sequence[str],
    rng: np.random.Generator,
    cell_id: str = "citation",
    morph_role: MorphRole = MorphRole.ROOT,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    stress_system: str | None = None,
) -> WordForm:
    """Build a valid single-morpheme ``WordForm`` with domain-aware initial ``ToneAuto``s."""
    morph_id = f"M_{sanitize_id_fragment(form_id)}_0"
    slots: list[SegSlot] = []

    for idx, raw_sym in enumerate(segments):
        sym = validate_bipa_token(raw_sym, allow_chao_tone=False)
        slot_id = f"S_{sanitize_id_fragment(form_id)}_{idx}"
        slots.append(
            SegSlot(
                slot_id=slot_id,
                symbol=sym,
                morph_id=morph_id,
                origin_etymon_id=etymon_id,
                is_borrowed=False,
            )
        )

    lex_stress_slot_id: str | None = None
    lex_stress_syl_idx: int | None = None
    if stress_system == "lexical":
        vowel_slot_ids = [
            s.slot_id for s in slots if get_feature_vector(s.symbol)["syllabic"] == "+"
        ]
        if vowel_slot_ids:
            pick_v = 0 if len(vowel_slot_ids) == 1 else int(rng.integers(0, len(vowel_slot_ids)))
            lex_stress_slot_id = vowel_slot_ids[pick_v]
            lex_stress_syl_idx = pick_v

    eff_tone_map: Mapping[str, str] | None = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None

    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())

    if not eff_tone_map:
        eff_domain = ToneDomain.NONE
    elif tone_domain is not None and tone_domain is not ToneDomain.NONE:
        eff_domain = tone_domain
    elif inventory is not None:
        inv_dom = getattr(inventory, "tone_domain", ToneDomain.NONE)
        eff_domain = (
            inv_dom
            if inv_dom is not ToneDomain.NONE
            else (ToneDomain.WORD_CULMINATIVE if len(eff_tone_map) <= 2 else ToneDomain.OMNISYLLABIC_CONTOUR)
        )
    else:
        eff_domain = (
            ToneDomain.WORD_CULMINATIVE if len(eff_tone_map) <= 2 else ToneDomain.OMNISYLLABIC_CONTOUR
        )
    if (
        eff_domain is ToneDomain.SYLLABLE_PRIVATIVE
        and not is_true_privative_zero_tone_system(eff_domain, eff_tone_map)
    ):
        eff_domain = ToneDomain.OMNISYLLABIC_CONTOUR

    base_form = WordForm(
        form_id=validate_safe_identifier(form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id=cell_id,
        slots=tuple(slots),
        boundaries=(),
        morphs=(
            Morph(
                morph_id=morph_id,
                etymon_id=etymon_id,
                role=morph_role,
            ),
        ),
        tones=(),
        syllables=(),
        etymon_id=etymon_id,
        lexical_stress_slot_id=lex_stress_slot_id,
        lexical_stress_syllable_index=lex_stress_syl_idx,
    )

    if syllabify_fn is not None:
        syl_base = syllabify_fn(base_form)
    elif grammar is not None:
        syl_base = syllabify_word(
            base_form,
            grammar=grammar,
            stress_system=(stress_system or "none"),  # type: ignore[arg-type]
        )
    else:
        syl_base = base_form
    if eff_domain is ToneDomain.NONE or not eff_tone_map:
        return syl_base

    slot_by_id = {s.slot_id: s for s in slots}
    # Extract per-syllable metadata: (nucleus_slot_id, nucleus_symbol, is_checked, is_reduced, is_stressed).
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
            i for i, s in enumerate(slots) if get_feature_vector(s.symbol)["syllabic"] == "+"
        ]
        n_syls = len(v_indices)
        for s_pos, v_idx in enumerate(v_indices):
            nuc_slot = slots[v_idx]
            next_v_idx = v_indices[s_pos + 1] if s_pos + 1 < n_syls else len(slots)
            intervening_c = slots[v_idx + 1 : next_v_idx]
            if s_pos == n_syls - 1:
                coda_slots = intervening_c
            elif len(intervening_c) >= 2:
                coda_slots = intervening_c[:-1]
            else:
                coda_slots = []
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
        return syl_base

    tone_cats = tuple(sorted(eff_tone_map))
    checked_set = (set(eff_checked) | {c for c in tone_cats if c.startswith("D")}) & set(tone_cats)
    smooth_cats = tuple(c for c in tone_cats if c not in checked_set) or tone_cats
    checked_cats = tuple(sorted(checked_set))
    safe_fid = sanitize_id_fragment(form_id)
    tones: list[ToneAuto] = []

    def _emit_tone(
        t_idx: int,
        nuc_id: str,
        targets: tuple[ToneLevelVal, ...],
        chao: str,
        cat: str | None,
    ) -> None:
        tones.append(
            ToneAuto(
                tone_id=f"T_{safe_fid}_{t_idx}",
                targets=targets,
                docked_nucleus_slot_id=nuc_id,
                surface_chao=chao,
                tone_category=cat,
            )
        )

    eligible_indices = [i for i, info in enumerate(syl_infos) if not info[3]]
    if not eligible_indices:
        eligible_indices = list(range(len(syl_infos)))

    if eff_domain is ToneDomain.WORD_CULMINATIVE:
        # ~25% unaccented all-Ø words; otherwise <=1 privative H peak per word.
        if float(rng.random()) >= 0.25:
            h_cat = _pick_high_tone_category(smooth_cats, eff_tone_map)
            stressed_elig = [i for i in eligible_indices if syl_infos[i][4]]
            chosen_syl = (
                stressed_elig[0]
                if stressed_elig
                else eligible_indices[int(rng.integers(0, len(eligible_indices)))]
            )
            chao = eff_tone_map[h_cat]
            tgts = _resolve_targets_for_cat(h_cat, eff_tone_map, tone_targets_map)
            _emit_tone(0, syl_infos[chosen_syl][0], tgts, chao, h_cat)

    elif eff_domain is ToneDomain.WORD_MELODY:
        cat = smooth_cats[int(rng.integers(0, len(smooth_cats)))]
        chao = eff_tone_map[cat]
        tgts = _resolve_targets_for_cat(cat, eff_tone_map, tone_targets_map)
        if len(eligible_indices) >= 2 and len(tgts) >= 2:
            t0, c0, k0 = _resolve_single_level_tone(
                tgts[0], smooth_cats, eff_tone_map, tone_targets_map, tone_domain=eff_domain
            )
            t1, c1, k1 = _resolve_single_level_tone(
                tgts[-1], smooth_cats, eff_tone_map, tone_targets_map, tone_domain=eff_domain
            )
            for m_pos, syl_i in enumerate(eligible_indices):
                use_t, use_c, use_k = (t0, c0, k0) if m_pos == 0 else (t1, c1, k1)
                if use_t is not None and use_c is not None:
                    _emit_tone(m_pos, syl_infos[syl_i][0], use_t, use_c, use_k or cat)
                else:
                    _emit_tone(m_pos, syl_infos[syl_i][0], tgts, chao, cat)
        else:
            for m_pos, syl_i in enumerate(eligible_indices):
                _emit_tone(m_pos, syl_infos[syl_i][0], tgts, chao, cat)

    elif is_true_privative_zero_tone_system(eff_domain, eff_tone_map):
        h_cat = _pick_high_tone_category(smooth_cats, eff_tone_map)
        h_chao = eff_tone_map[h_cat]
        h_tgts = _resolve_targets_for_cat(h_cat, eff_tone_map, tone_targets_map)
        prev_had_h = False
        tone_idx = 0
        for nuc_id, _, _, is_reduced, _ in syl_infos:
            if is_reduced:
                prev_had_h = False
                continue
            if prev_had_h:
                # Meeussen's Rule: H + H -> H + Ø
                prev_had_h = False
                continue
            if float(rng.random()) < 0.40:
                _emit_tone(tone_idx, nuc_id, h_tgts, h_chao, h_cat)
                tone_idx += 1
                prev_had_h = True
            else:
                prev_had_h = False

    else:
        # ToneDomain.OMNISYLLABIC_CONTOUR: every syllable carries a declared tone
        # (never leaving reduced vowels toneless; strictly checked D* <=> checked coda).
        prev_cat: str | None = None
        tone_idx = 0
        for nuc_id, _, is_checked, _, _ in syl_infos:
            if is_checked and checked_cats:
                cand_cats = checked_cats
            else:
                cand_cats = smooth_cats
            if len(cand_cats) >= 2 and prev_cat in cand_cats:
                weights = np.array(
                    [0.35 if c == prev_cat else 1.0 for c in cand_cats], dtype=np.float64
                )
                weights /= float(np.sum(weights))
                cat = cand_cats[int(rng.choice(len(cand_cats), p=weights))]
            else:
                cat = cand_cats[int(rng.integers(0, len(cand_cats)))]
            chao = eff_tone_map[cat]
            tgts = _resolve_targets_for_cat(cat, eff_tone_map, tone_targets_map)
            _emit_tone(tone_idx, nuc_id, tgts, chao, cat)
            tone_idx += 1
            prev_cat = cat

    form = base_form.model_copy(update={"tones": tuple(tones)})
    if syllabify_fn is not None:
        return syllabify_fn(form)
    if grammar is not None:
        return syllabify_word(
            form,
            grammar=grammar,
            stress_system=(stress_system or "none"),  # type: ignore[arg-type]
        )
    return form


def sample_concept_profiles(
    lexicon_config: LexiconConfig,
    concept_priors: ConceptPriors,
    rng: np.random.Generator,
) -> tuple[tuple[ConceptProfile, ...], tuple[ConceptProfile, ...], dict[str, str]]:
    """Sample ``N_core`` core concepts and ``M * N_core`` latent pool profiles.

    Debug glosses are returned separately and only populated when
    ``lexicon_config.debug_glosses`` is ``True``.
    """
    n_core = int(lexicon_config.num_core_concepts)
    n_pool = int(lexicon_config.latent_pool_multiplier) * n_core

    all_entries = list(concept_priors.concepts)
    core_candidates = [c for c in all_entries if c.core_list]
    non_core_candidates = [c for c in all_entries if not c.core_list]

    prefer_stable_small = (
        n_core < 50
        and bool(getattr(lexicon_config, "prefer_stable_core_for_small_lexicons", True))
    )

    def _select_pos_stratified_stable_window(
        pool_items: Sequence[ConceptPriorEntry],
        window_size: int,
    ) -> tuple[list[ConceptPriorEntry], list[ConceptPriorEntry]]:
        sorted_all = sorted(
            pool_items,
            key=lambda c: (float(c.stability_gamma), c.wold_id or "", c.gloss),
        )
        if window_size >= len(sorted_all):
            return sorted_all, []
        by_pos: dict[PartOfSpeech, list[ConceptPriorEntry]] = {}
        for item in sorted_all:
            by_pos.setdefault(item.pos_class, []).append(item)
        n_tot = len(sorted_all)
        sel: list[ConceptPriorEntry] = []
        ovf: list[ConceptPriorEntry] = []
        for pos in sorted(by_pos.keys(), key=lambda p: p.value):
            items = by_pos[pos]
            q = min(len(items), max(1, int(round(window_size * (len(items) / float(n_tot))))))
            sel.extend(items[:q])
            ovf.extend(items[q:])
        if len(sel) < window_size and ovf:
            ovf.sort(key=lambda c: (float(c.stability_gamma), c.wold_id or "", c.gloss))
            need = window_size - len(sel)
            sel.extend(ovf[:need])
            ovf = ovf[need:]
        elif len(sel) > window_size:
            sel.sort(key=lambda c: (float(c.stability_gamma), c.wold_id or "", c.gloss))
            ovf.extend(sel[window_size:])
            sel = sel[:window_size]
        sel.sort(key=lambda c: (float(c.stability_gamma), c.wold_id or "", c.gloss))
        return sel, ovf

    # Sample core concepts without replacement from core_list first.
    if n_core <= len(core_candidates):
        if prefer_stable_small:
            top_k = min(len(core_candidates), max(n_core + 15, int(round(n_core * 1.6))))
            stable_window, overflow_core = _select_pos_stratified_stable_window(
                core_candidates, top_k
            )
            inv_sqrt_gamma = np.array(
                [1.0 / math.sqrt(max(0.10, float(c.stability_gamma))) for c in stable_window],
                dtype=np.float64,
            )
            inv_sqrt_gamma /= float(np.sum(inv_sqrt_gamma))
            chosen_idx_arr = rng.choice(
                len(stable_window), size=n_core, replace=False, p=inv_sqrt_gamma
            )
            chosen_idx_set = {int(i) for i in chosen_idx_arr}
            chosen_core_raw = [stable_window[int(i)] for i in chosen_idx_arr]
            unused_core = [
                c for i, c in enumerate(stable_window) if i not in chosen_idx_set
            ] + overflow_core
        else:
            perm = rng.permutation(len(core_candidates))
            chosen_core_raw = [core_candidates[int(i)] for i in perm[:n_core]]
            unused_core = [core_candidates[int(i)] for i in perm[n_core:]]
    else:
        chosen_core_raw = list(core_candidates)
        unused_core = []
        extra_needed = n_core - len(chosen_core_raw)
        if extra_needed <= len(non_core_candidates):
            if prefer_stable_small:
                top_nc = min(
                    len(non_core_candidates), max(extra_needed + 15, int(round(extra_needed * 1.6)))
                )
                nc_window, nc_overflow = _select_pos_stratified_stable_window(
                    non_core_candidates, top_nc
                )
                inv_sqrt_nc = np.array(
                    [1.0 / math.sqrt(max(0.10, float(c.stability_gamma))) for c in nc_window],
                    dtype=np.float64,
                )
                inv_sqrt_nc /= float(np.sum(inv_sqrt_nc))
                chosen_nc_idx = rng.choice(
                    len(nc_window), size=extra_needed, replace=False, p=inv_sqrt_nc
                )
                chosen_nc_set = {int(i) for i in chosen_nc_idx}
                chosen_core_raw.extend(nc_window[int(i)] for i in chosen_nc_idx)
                non_core_candidates = [
                    c for i, c in enumerate(nc_window) if i not in chosen_nc_set
                ] + nc_overflow
            else:
                perm_nc = rng.permutation(len(non_core_candidates))
                chosen_core_raw.extend(non_core_candidates[int(i)] for i in perm_nc[:extra_needed])
                non_core_candidates = [non_core_candidates[int(i)] for i in perm_nc[extra_needed:]]
        else:
            chosen_core_raw.extend(non_core_candidates)
            non_core_candidates = []
            while len(chosen_core_raw) < n_core:
                idx = int(rng.integers(0, len(all_entries)))
                chosen_core_raw.append(all_entries[idx])

    # Ensure at least one NOUN and one VERB exist in core concepts when available,
    # never displacing the sole representative of an already-required POS.
    required_pos = (PartOfSpeech.NOUN, PartOfSpeech.VERB)
    remaining_for_pool: list[ConceptPriorEntry] = unused_core + non_core_candidates
    for req_pos in required_pos:
        if any(c.pos_class is req_pos for c in chosen_core_raw):
            continue
        replacement_idx = next(
            (i for i, c in enumerate(remaining_for_pool) if c.pos_class is req_pos),
            None,
        )
        if replacement_idx is None:
            continue
        pos_counts: dict[PartOfSpeech, int] = {}
        for item in chosen_core_raw:
            pos_counts[item.pos_class] = pos_counts.get(item.pos_class, 0) + 1
        victim_idx = next(
            (
                idx
                for idx in range(len(chosen_core_raw) - 1, -1, -1)
                if chosen_core_raw[idx].pos_class not in required_pos
                or pos_counts[chosen_core_raw[idx].pos_class] > 1
            ),
            len(chosen_core_raw) - 1,
        )
        displaced = chosen_core_raw[victim_idx]
        chosen_core_raw[victim_idx] = remaining_for_pool.pop(replacement_idx)
        remaining_for_pool.append(displaced)

    # Sample latent pool items, prioritizing clusters shared with or adjacent to core concepts
    # so co-evolving pool shifts have rich semantic neighborhoods.
    core_clusters = {c.semantic_cluster_id for c in chosen_core_raw if c.semantic_cluster_id >= 0}
    adjacent_clusters: set[int] = set()
    for cid in core_clusters:
        for neighbor_str in concept_priors.cluster_adjacency.get(str(cid), ()):
            try:
                adjacent_clusters.add(int(neighbor_str))
            except ValueError:
                continue

    def _pool_priority_weight(entry: ConceptPriorEntry) -> float:
        if entry.semantic_cluster_id in core_clusters:
            return 4.0
        if entry.semantic_cluster_id in adjacent_clusters:
            return 2.0
        return 1.0

    chosen_pool_raw: list[ConceptPriorEntry] = []
    if remaining_for_pool:
        weights = np.array([_pool_priority_weight(e) for e in remaining_for_pool], dtype=np.float64)
        weights /= float(np.sum(weights))
        if n_pool <= len(remaining_for_pool):
            chosen_indices = rng.choice(len(remaining_for_pool), size=n_pool, replace=False, p=weights)
            chosen_pool_raw = [remaining_for_pool[int(i)] for i in chosen_indices]
        else:
            perm_rem = rng.permutation(len(remaining_for_pool))
            chosen_pool_raw = [remaining_for_pool[int(i)] for i in perm_rem]

    if len(chosen_pool_raw) < n_pool:
        deficit = n_pool - len(chosen_pool_raw)
        all_weights = np.array([_pool_priority_weight(e) for e in all_entries], dtype=np.float64)
        all_weights /= float(np.sum(all_weights))
        extra_indices = rng.choice(len(all_entries), size=deficit, replace=True, p=all_weights)
        chosen_pool_raw.extend(all_entries[int(i)] for i in extra_indices)

    core_profiles: list[ConceptProfile] = []
    pool_profiles: list[ConceptProfile] = []
    debug_glosses: dict[str, str] = {}

    for idx, entry in enumerate(chosen_core_raw, start=1):
        cid = f"CONCEPT_{idx:03d}"
        core_profiles.append(
            ConceptProfile(
                concept_id=cid,
                is_latent=False,
                pos=entry.pos_class,
                stability_gamma=float(entry.stability_gamma),
                borrowability_b=float(entry.borrowability_b),
                semantic_cluster_id=int(entry.semantic_cluster_id),
                source_wold_id=entry.wold_id,
            )
        )
        if lexicon_config.debug_glosses:
            debug_glosses[cid] = entry.gloss

    for idx, entry in enumerate(chosen_pool_raw, start=1):
        pid = f"POOL_{idx:04d}"
        pool_profiles.append(
            ConceptProfile(
                concept_id=pid,
                is_latent=True,
                pos=entry.pos_class,
                stability_gamma=float(entry.stability_gamma),
                borrowability_b=float(entry.borrowability_b),
                semantic_cluster_id=int(entry.semantic_cluster_id),
                source_wold_id=entry.wold_id,
            )
        )
        if lexicon_config.debug_glosses:
            debug_glosses[pid] = entry.gloss

    return tuple(core_profiles), tuple(pool_profiles), debug_glosses


def generate_unique_root_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    consonants: Sequence[str],
    vowels: Sequence[str],
    seen_surfaces: set[tuple[str, ...]],
    rng: np.random.Generator,
    phonotactic: PhonotacticPriors | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    inventory: Any | None = None,
    min_skeleton_length: int = 2,
    max_skeleton_length: int = 8,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    stress_system: str | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    max_attempts: int = 96,
) -> WordForm:
    """Generate a phonotactically weighted stem guaranteed non-homophonous with ``seen_surfaces``."""
    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)

    for attempt in range(max_attempts):
        if attempt < 48:
            skeleton = sample_cv_skeleton(
                phonotactic,
                rng,
                min_length=min_skeleton_length,
                max_length=max_skeleton_length,
                grammar=grammar,
                sampler=sampler,
            )
        elif attempt < 72:
            skeleton = sample_cv_skeleton(
                phonotactic,
                rng,
                min_length=max(4, min_skeleton_length),
                max_length=max(8, max_skeleton_length),
                grammar=grammar,
                sampler=sampler,
            )
        else:
            # Progressive length escalation guarantees termination even on tiny inventories.
            extra_syls = 3 + ((attempt - 72) // 8)
            skeleton = "CV" * extra_syls

        segs = generate_phonotactic_segments(
            skeleton,
            clean_c,
            clean_v,
            rng,
            phonotactic=phonotactic,
            grammar=grammar,
            sampler=sampler,
        )
        form = build_stem_word_form(
            form_id=form_id,
            variety_id=variety_id,
            concept_id=concept_id,
            etymon_id=etymon_id,
            segments=segs,
            rng=rng,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
            keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
            inventory=inventory,
            syllabify_fn=syllabify_fn,
            stress_system=stress_system,
        )
        surface = form.serialize_tokens()
        if surface not in seen_surfaces:
            seen_surfaces.add(surface)
            return form

    # Deterministic fallback escalation guarantees zero collisions.
    length = 8
    while True:
        skeleton = "CV" * (length // 2)
        segs = generate_phonotactic_segments(
            skeleton,
            clean_c,
            clean_v,
            rng,
            phonotactic=None,
            grammar=grammar,
            sampler=sampler,
        )
        form = build_stem_word_form(
            form_id=form_id,
            variety_id=variety_id,
            concept_id=concept_id,
            etymon_id=etymon_id,
            segments=segs,
            rng=rng,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
            keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
            inventory=inventory,
            syllabify_fn=syllabify_fn,
            stress_system=stress_system,
        )
        surface = form.serialize_tokens()
        if surface not in seen_surfaces:
            seen_surfaces.add(surface)
            return form
        length += 2


def ensure_inventory_coverage(
    core_lexicon: dict[str, LexemeEntry],
    latent_pool: dict[str, LexemeEntry],
    consonants: Sequence[str],
    vowels: Sequence[str],
    seen_surfaces: set[tuple[str, ...]],
    *,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    rng: np.random.Generator | None = None,
    stress_system: str | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    tone_domain: ToneDomain | None = None,
    checked_tone_categories: Sequence[str] = (),
    keep_reduced_presyllables_toneless: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
    anchors_only: bool = False,
    min_anchor_count: int = 2,
    allowed_codas: Collection[str] | None = None,
    shuffle_rng: np.random.Generator | None = None,
) -> tuple[str, ...]:
    """Seed required root inventory segments across randomized concept indices without front-loading.

    - When ``anchors_only=True`` (used by ``initialize_proto_lexicon`` under Iter-4 B3.2),
      ONLY ensures core structural anchor segments (``{p, t, k, m, n, a, i, u}`` intersected
      with ``(consonants, vowels)``) reach ``>= min_anchor_count`` (default 2) tokens in
      ``core_lexicon`` at randomly shuffled concept indices, strictly obeying onset/geminate
      and coda licensing (zero ``#Cː-`` word-initial geminates, zero unlicensed codas).
      Non-anchor secondary phonemes are left organic (never stuffed into ``CONCEPT_001..010``!).
    - When ``anchors_only=False`` (direct legacy callers), ensures every legally placeable
      segment appears ``>= 1`` time using the same randomized concept ordering and strict
      onset/geminate/coda licensing.
    Returns the tuple of segments that were seeded.
    """
    core_counts: Counter[str] = Counter()
    for ent in core_lexicon.values():
        for slot in ent.citation_forms[0].slots:
            core_counts[slot.symbol] += 1

    total_counts: Counter[str] = Counter(core_counts)
    for ent in latent_pool.values():
        for slot in ent.citation_forms[0].slots:
            total_counts[slot.symbol] += 1

    target_min_count = max(1, int(min_anchor_count)) if anchors_only else 1
    if anchors_only:
        missing_core: list[str] = [
            c for c in consonants if c in _CORE_ANCHOR_SEGMENTS and core_counts[c] < target_min_count
        ] + [
            v for v in vowels if v in _CORE_ANCHOR_SEGMENTS and core_counts[v] < target_min_count
        ]
    else:
        missing_core = [c for c in consonants if core_counts[c] == 0] + [
            v for v in vowels if core_counts[v] == 0
        ]
    if not missing_core:
        return ()

    if shuffle_rng is not None:
        order_rng = shuffle_rng
    elif rng is not None:
        order_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
    else:
        order_rng = np.random.default_rng(0)

    seeded: list[str] = []
    pool_keys = sorted(latent_pool)
    core_keys = sorted(core_lexicon)
    touched_keys: set[str] = set()
    donor_coda_classes = (
        sampler.donor.licensed_coda_classes
        if (sampler is not None and sampler.donor is not None)
        else ()
    )
    sampler_c_index = {c: i for i, c in enumerate(sampler.consonants)} if sampler is not None else {}
    allowed_coda_set: frozenset[str] | None = (
        frozenset(canonicalize_bipa_token(c) for c in allowed_codas)
        if allowed_codas is not None
        else None
    )

    def _shuffled_keys(keys: list[str]) -> list[str]:
        if len(keys) <= 1:
            return list(keys)
        perm = order_rng.permutation(len(keys))
        return [keys[int(i)] for i in perm]

    def _is_singleton_c_slot(slots_seq: Sequence[SegSlot], idx: int) -> bool:
        n_s = len(slots_seq)
        left_c = idx > 0 and get_feature_vector(slots_seq[idx - 1].symbol)["syllabic"] == "-"
        right_c = idx + 1 < n_s and get_feature_vector(slots_seq[idx + 1].symbol)["syllabic"] == "-"
        return not left_c and not right_c

    def _codas_licit_for_form(form_cand: WordForm, *, respect_donor_coda: bool) -> bool:
        if allowed_coda_set is None and not (respect_donor_coda and donor_coda_classes):
            return True
        syl_f = form_cand if form_cand.syllables else syllabify_word(form_cand, grammar=grammar)
        slot_by_id = {s.slot_id: s.symbol for s in syl_f.slots}
        for syl in syl_f.syllables:
            for cid_s in syl.coda_slot_ids:
                csym = canonicalize_bipa_token(slot_by_id[cid_s])
                if allowed_coda_set is not None and csym not in allowed_coda_set:
                    return False
                if (
                    respect_donor_coda
                    and donor_coda_classes
                    and sampler is not None
                    and csym in sampler_c_index
                    and not is_coda_consonant_licensed(
                        sampler_c_index[csym], donor_coda_classes, sampler._props
                    )
                ):
                    return False
        return True

    def _creates_bad_vowel_run(slots_seq: Sequence[SegSlot], idx: int, new_v: str) -> bool:
        n_s = len(slots_seq)
        if idx > 0 and slots_seq[idx - 1].symbol == new_v:
            return True
        if idx + 1 < n_s and slots_seq[idx + 1].symbol == new_v:
            return True
        run = 1
        k = idx - 1
        while k >= 0 and get_feature_vector(slots_seq[k].symbol)["syllabic"] == "+":
            run += 1
            k -= 1
        k = idx + 1
        while k < n_s and get_feature_vector(slots_seq[k].symbol)["syllabic"] == "+":
            run += 1
            k += 1
        return run >= 3

    def _try_seed_in_lexicon(
        target_lex: dict[str, LexemeEntry],
        ordered_keys: list[str],
        seg: str,
        need_vowel: bool,
        *,
        active_counts: Counter[str],
        is_core_target: bool,
        require_count_ge_2: bool,
        singleton_c_only: bool = False,
        respect_donor_coda: bool = True,
    ) -> bool:
        # Randomize candidate concept indices (untouched entries first) so no CONCEPT_001..010 front-loading occurs.
        untouched = _shuffled_keys([k for k in ordered_keys if k not in touched_keys])
        touched = _shuffled_keys([k for k in ordered_keys if k in touched_keys])
        ordered = untouched + touched
        is_reduced_v = need_vowel and seg in _REDUCED_PRESYLLABLE_VOWELS
        is_laryngeal = (not need_vowel) and (seg in LARYNGEAL_SYMBOLS)
        is_long_c = (not need_vowel) and (get_feature_vector(seg)["long"] == "+")
        for key in ordered:
            entry = target_lex[key]
            form = entry.citation_forms[0]
            old_surface = form.serialize_tokens()
            n_slots = len(form.slots)
            # For reduced vowels on tonal stems, prefer final/last vowel slot to preserve tone licensing.
            slot_indices = list(range(n_slots - 1, -1, -1)) if is_reduced_v else list(range(n_slots))
            for s_idx in slot_indices:
                old_slot = form.slots[s_idx]
                old_sym = old_slot.symbol
                if old_sym == seg:
                    continue
                if (get_feature_vector(old_sym)["syllabic"] == "+") != need_vowel:
                    continue
                min_keep = (
                    target_min_count
                    if (anchors_only and old_sym in _CORE_ANCHOR_SEGMENTS)
                    else (2 if require_count_ge_2 else 1)
                )
                if active_counts[old_sym] <= min_keep:
                    continue
                if need_vowel:
                    if _creates_bad_vowel_run(form.slots, s_idx, seg):
                        continue
                else:
                    is_singleton = _is_singleton_c_slot(form.slots, s_idx)
                    if singleton_c_only and not is_singleton:
                        continue
                    # Long/geminate consonants (#kː-) are strictly intervocalic V_V only!
                    if is_long_c:
                        if s_idx == 0 or s_idx == n_slots - 1 or not is_singleton:
                            continue
                    # Never create adjacent identical consonants or laryngeal-consonant clusters (e.g. *ʔrama).
                    if (s_idx > 0 and form.slots[s_idx - 1].symbol == seg) or (
                        s_idx + 1 < n_slots and form.slots[s_idx + 1].symbol == seg
                    ):
                        continue
                    if is_laryngeal and (
                        (s_idx > 0 and form.slots[s_idx - 1].symbol in LARYNGEAL_SYMBOLS)
                        or (s_idx + 1 < n_slots and form.slots[s_idx + 1].symbol in LARYNGEAL_SYMBOLS)
                    ):
                        continue
                    if is_laryngeal and grammar is not None and not is_singleton:
                        continue
                    if (
                        respect_donor_coda
                        and donor_coda_classes
                        and s_idx == n_slots - 1
                        and sampler is not None
                        and seg in sampler_c_index
                        and not is_coda_consonant_licensed(
                            sampler_c_index[seg], donor_coda_classes, sampler._props
                        )
                    ):
                        continue

                new_slots = list(form.slots)
                new_slots[s_idx] = old_slot.model_copy(update={"symbol": seg})
                if grammar is not None and find_phonotactic_violations(new_slots, form.boundaries, grammar):
                    continue
                candidate = form.model_copy(update={"slots": tuple(new_slots), "syllables": ()})
                if syllabify_fn is not None:
                    candidate = syllabify_fn(candidate)
                if not _codas_licit_for_form(candidate, respect_donor_coda=respect_donor_coda):
                    continue
                new_surface = candidate.serialize_tokens()
                if new_surface in seen_surfaces:
                    continue

                seen_surfaces.discard(old_surface)
                seen_surfaces.add(new_surface)
                total_counts[old_sym] -= 1
                total_counts[seg] += 1
                if is_core_target:
                    core_counts[old_sym] -= 1
                    core_counts[seg] += 1
                target_lex[key] = entry.model_copy(
                    update={"citation_forms": (candidate,) + entry.citation_forms[1:]}
                )
                touched_keys.add(key)
                return True
        return False

    def _try_replace_with_licit_cv_stem(
        target_lex: dict[str, LexemeEntry],
        ordered_keys: list[str],
        seg: str,
        need_vowel: bool,
        *,
        active_counts: Counter[str],
        is_core_target: bool,
    ) -> bool:
        """Fallback: replace a randomly selected eligible entry with a guaranteed-licit CVCV stem."""
        if not consonants or not vowels:
            return False
        local_rng = order_rng
        untouched = _shuffled_keys([k for k in ordered_keys if k not in touched_keys])
        touched = _shuffled_keys([k for k in ordered_keys if k in touched_keys])
        ordered = untouched + touched
        safe_c_list = [
            c
            for c in consonants
            if c not in LARYNGEAL_SYMBOLS and get_feature_vector(c)["long"] == "-"
        ] or [c for c in consonants if c not in LARYNGEAL_SYMBOLS] or list(consonants)
        is_long_c = (not need_vowel) and (get_feature_vector(seg)["long"] == "+")
        for key in ordered:
            entry = target_lex[key]
            old_form = entry.citation_forms[0]
            old_c = Counter(s.symbol for s in old_form.slots)
            if any(
                active_counts[sym] - cnt
                < (
                    target_min_count
                    if (anchors_only and sym in _CORE_ANCHOR_SEGMENTS)
                    else 1
                )
                for sym, cnt in old_c.items()
            ):
                continue
            old_surface = old_form.serialize_tokens()
            for attempt in range(24):
                v0 = vowels[attempt % len(vowels)]
                v1 = vowels[(attempt // max(1, len(vowels))) % len(vowels)]
                c0 = safe_c_list[attempt % len(safe_c_list)]
                c1 = safe_c_list[(attempt + 1) % len(safe_c_list)]
                if need_vowel:
                    cand_segs: tuple[str, ...] = (c0, seg, c1, v1) if attempt < 16 else (c0, v0, c1, seg)
                elif is_long_c:
                    # Geminate consonants strictly intervocalic (never word-initial #Cː-!).
                    cand_segs = (c0, v0, seg, v1)
                else:
                    cand_segs = (seg, v0, c1, v1) if attempt < 16 else (c0, v0, seg, v1)
                candidate = build_stem_word_form(
                    form_id=old_form.form_id,
                    variety_id=old_form.variety_id,
                    concept_id=old_form.concept_id,
                    etymon_id=old_form.etymon_id,
                    segments=cand_segs,
                    rng=local_rng,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    tone_domain=tone_domain,
                    checked_tone_categories=checked_tone_categories,
                    keep_reduced_presyllables_toneless=keep_reduced_presyllables_toneless,
                    syllabify_fn=syllabify_fn,
                    stress_system=stress_system,
                )
                if grammar is not None and find_phonotactic_violations(
                    candidate.slots, candidate.boundaries, grammar
                ):
                    continue
                if not _codas_licit_for_form(candidate, respect_donor_coda=True):
                    continue
                new_surface = candidate.serialize_tokens()
                if new_surface in seen_surfaces:
                    continue
                seen_surfaces.discard(old_surface)
                seen_surfaces.add(new_surface)
                new_c = Counter(s.symbol for s in candidate.slots)
                total_counts.subtract(old_c)
                total_counts.update(new_c)
                if is_core_target:
                    core_counts.subtract(old_c)
                    core_counts.update(new_c)
                target_lex[key] = entry.model_copy(
                    update={"citation_forms": (candidate,) + entry.citation_forms[1:]}
                )
                touched_keys.add(key)
                return True
        return False

    # Seed required target segments across randomized concept indices.
    for seg in missing_core:
        need_vowel = get_feature_vector(seg)["syllabic"] == "+"
        placed_any = False
        while core_counts[seg] < target_min_count:
            placed = False
            if core_keys:
                if not need_vowel:
                    placed = _try_seed_in_lexicon(
                        core_lexicon,
                        core_keys,
                        seg,
                        need_vowel,
                        active_counts=core_counts,
                        is_core_target=True,
                        require_count_ge_2=True,
                        singleton_c_only=True,
                    )
                if not placed:
                    placed = _try_seed_in_lexicon(
                        core_lexicon,
                        core_keys,
                        seg,
                        need_vowel,
                        active_counts=core_counts,
                        is_core_target=True,
                        require_count_ge_2=True,
                    )
                if not placed:
                    placed = _try_replace_with_licit_cv_stem(
                        core_lexicon,
                        core_keys,
                        seg,
                        need_vowel,
                        active_counts=core_counts,
                        is_core_target=True,
                    )
                if not placed and allowed_coda_set is None:
                    placed = _try_seed_in_lexicon(
                        core_lexicon,
                        core_keys,
                        seg,
                        need_vowel,
                        active_counts=core_counts,
                        is_core_target=True,
                        require_count_ge_2=True,
                        respect_donor_coda=False,
                    )
            if not placed and (not anchors_only) and pool_keys and total_counts[seg] == 0:
                if not need_vowel:
                    placed = _try_seed_in_lexicon(
                        latent_pool,
                        pool_keys,
                        seg,
                        need_vowel,
                        active_counts=total_counts,
                        is_core_target=False,
                        require_count_ge_2=True,
                        singleton_c_only=True,
                    )
                if not placed:
                    placed = _try_seed_in_lexicon(
                        latent_pool,
                        pool_keys,
                        seg,
                        need_vowel,
                        active_counts=total_counts,
                        is_core_target=False,
                        require_count_ge_2=True,
                    )
                if not placed:
                    placed = _try_replace_with_licit_cv_stem(
                        latent_pool,
                        pool_keys,
                        seg,
                        need_vowel,
                        active_counts=total_counts,
                        is_core_target=False,
                    )
            if placed:
                placed_any = True
            else:
                break
        if placed_any:
            seeded.append(seg)

    return tuple(seeded)


def _clics3_pair_weight(
    prof_a: ConceptProfile,
    prof_b: ConceptProfile,
    concept_priors: ConceptPriors | None,
) -> float:
    """Return CLICS3 semantic-network weight (> 0 for same or adjacent clusters)."""
    ca = int(prof_a.semantic_cluster_id)
    cb = int(prof_b.semantic_cluster_id)
    if ca < 0 or cb < 0:
        return 0.0
    if ca == cb:
        return 6.0
    if concept_priors is None:
        return 0.0
    a_key = str(ca)
    b_key = str(cb)
    adj_ab = float(concept_priors.cluster_adjacency.get(a_key, {}).get(b_key, 0.0))
    adj_ba = float(concept_priors.cluster_adjacency.get(b_key, {}).get(a_key, 0.0))
    adj = max(adj_ab, adj_ba)
    return (1.0 + 12.0 * adj) if adj > 0.0 else 0.0


def _can_safely_replace_form(
    old_form: WordForm,
    new_form: WordForm,
    seg_counts: Counter[str],
) -> bool:
    """Return True iff replacing ``old_form`` with ``new_form`` keeps every segment attested (>= 1)."""
    old_c = Counter(s.symbol for s in old_form.slots)
    new_c = Counter(s.symbol for s in new_form.slots)
    for sym, removed in old_c.items():
        if seg_counts[sym] - removed + new_c.get(sym, 0) <= 0:
            return False
    return True


def _clone_root_form_for_target(
    base_form: WordForm,
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    syllabify_fn: SyllabifyFn | None = None,
) -> WordForm:
    """Clone ``base_form`` onto ``concept_id`` with distinct IDs while sharing ``etymon_id``."""
    safe_fid = sanitize_id_fragment(form_id)
    morph_map: dict[str, str] = {}
    new_morphs: list[Morph] = []
    for idx, m in enumerate(base_form.morphs):
        nmid = f"M_{safe_fid}_{idx}"
        morph_map[m.morph_id] = nmid
        new_morphs.append(m.model_copy(update={"morph_id": nmid}))

    slot_map: dict[str, str] = {}
    new_slots: list[SegSlot] = []
    for idx, s in enumerate(base_form.slots):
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
        for idx, b in enumerate(base_form.boundaries)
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
        for idx, t in enumerate(base_form.tones)
    )

    remapped_stress_sid = (
        slot_map.get(base_form.lexical_stress_slot_id)
        if base_form.lexical_stress_slot_id is not None
        else None
    )
    cloned = WordForm(
        form_id=validate_safe_identifier(form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(concept_id, field_name="concept_id"),
        cell_id=base_form.cell_id,
        slots=tuple(new_slots),
        boundaries=new_bounds,
        morphs=tuple(new_morphs),
        tones=new_tones,
        syllables=(),
        etymon_id=base_form.etymon_id,
        is_loan=base_form.is_loan,
        loan_event_id=base_form.loan_event_id,
        has_noise=base_form.has_noise,
        noise_channels=base_form.noise_channels,
        lexical_stress_slot_id=remapped_stress_sid,
        lexical_stress_syllable_index=base_form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        cloned = syllabify_fn(cloned)
    return cloned


def _build_t0_derived_form(
    base_form: WordForm,
    *,
    form_id: str,
    variety_id: str,
    target_concept_id: str,
    affix_role: MorphRole,
    affix_segments: Sequence[str],
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]],
    tone_domain: ToneDomain,
    affix_tone_policy: AffixTonePolicy,
    checked_tone_categories: Sequence[str],
    available_vowels: Sequence[str] | None = None,
    available_consonants: Sequence[str] | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> WordForm:
    """Construct a ``t = 0`` derived stem sharing ``base_form``'s root ``etymon_id`` + ``-`` affix."""
    cloned_base = _clone_root_form_for_target(
        base_form,
        form_id=form_id,
        variety_id=variety_id,
        concept_id=target_concept_id,
        syllabify_fn=None,
    )
    safe_fid = sanitize_id_fragment(form_id)
    safe_cid = sanitize_id_fragment(target_concept_id)
    deriv_etymon_id = f"ETY_DERIV_ROOT_{safe_cid}"
    deriv_mid = f"M_{safe_fid}_deriv"
    deriv_morph = Morph(
        morph_id=deriv_mid,
        etymon_id=deriv_etymon_id,
        role=affix_role,
    )
    deriv_slots = tuple(
        SegSlot(
            slot_id=f"S_{safe_fid}_d{idx}",
            symbol=validate_bipa_token(sym, allow_chao_tone=False),
            morph_id=deriv_mid,
            origin_etymon_id=deriv_etymon_id,
            is_borrowed=False,
        )
        for idx, sym in enumerate(affix_segments)
    )

    if affix_role is MorphRole.PREFIX:
        all_morphs = (deriv_morph,) + cloned_base.morphs
        all_slots = deriv_slots + cloned_base.slots
        shift = len(deriv_slots)
        seam_idx = shift - 1
        all_boundaries = [
            BoundarySlot(
                boundary_id=f"B_{safe_fid}_deriv",
                symbol="-",
                after_slot_index=seam_idx,
                left_morph_id=deriv_mid,
                right_morph_id=cloned_base.slots[0].morph_id,
            )
        ]
        for b in cloned_base.boundaries:
            new_after = b.after_slot_index + shift
            if 0 <= new_after < len(all_slots) - 1:
                all_boundaries.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": all_slots[new_after].morph_id,
                            "right_morph_id": all_slots[new_after + 1].morph_id,
                        }
                    )
                )
    else:
        all_morphs = cloned_base.morphs + (deriv_morph,)
        all_slots = cloned_base.slots + deriv_slots
        seam_idx = len(cloned_base.slots) - 1
        all_boundaries = list(cloned_base.boundaries)
        all_boundaries.append(
            BoundarySlot(
                boundary_id=f"B_{safe_fid}_deriv",
                symbol="-",
                after_slot_index=seam_idx,
                left_morph_id=cloned_base.slots[-1].morph_id,
                right_morph_id=deriv_mid,
            )
        )

    all_tones: list[ToneAuto] = list(cloned_base.tones)
    if (
        tone_realization_map
        and tone_domain
        not in (ToneDomain.NONE, ToneDomain.WORD_CULMINATIVE, ToneDomain.WORD_MELODY)
        and affix_tone_policy is not AffixTonePolicy.TONELESS
    ):
        deriv_vowel = next(
            (s for s in deriv_slots if get_feature_vector(s.symbol)["syllabic"] == "+"),
            None,
        )
        if deriv_vowel is not None:
            all_cats = tuple(sorted(tone_realization_map))
            checked_set = (
                set(checked_tone_categories) | {c for c in all_cats if c.startswith("D")}
            ) & set(all_cats)
            smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats
            is_privative = _is_privative_tone_system(
                smooth_cats, tone_realization_map, tone_domain
            )
            tgts: tuple[ToneLevelVal, ...] | None = None
            chao: str | None = None
            cat: str | None = None
            if is_privative:
                # Privative SYLLABLE_PRIVATIVE (H vs Ø): unaccented derivational affixes emit ZERO
                # ToneAuto (never tone_category=None / '¹¹').
                if affix_tone_policy is AffixTonePolicy.DEFAULT_LOW:
                    tgts, chao, cat = None, None, None
                else:
                    edge_is_h = False
                    if cloned_base.tones:
                        edge_tone = (
                            cloned_base.tones[0]
                            if affix_role is MorphRole.PREFIX
                            else cloned_base.tones[-1]
                        )
                        edge_is_h = bool(
                            edge_tone.targets
                            and (
                                edge_tone.targets[0]
                                if affix_role is MorphRole.PREFIX
                                else edge_tone.targets[-1]
                            )
                            == "H"
                        )
                    want_h = (
                        (not edge_is_h)
                        if affix_tone_policy is AffixTonePolicy.POLAR
                        else edge_is_h
                    )
                    if want_h:
                        tgts, chao, cat = _resolve_single_level_tone(
                            "H",
                            smooth_cats,
                            tone_realization_map,
                            tone_targets_map,
                            tone_domain=tone_domain,
                        )
            elif affix_tone_policy is AffixTonePolicy.DEFAULT_LOW:
                tgts, chao, cat = _resolve_single_level_tone(
                    "L",
                    smooth_cats,
                    tone_realization_map,
                    tone_targets_map,
                    tone_domain=tone_domain,
                )
            else:
                # STEM_SPREAD / POLAR fallback: pick low/high relative to adjacent root tone
                root_lvl: ToneLevelVal = "L"
                if cloned_base.tones:
                    edge_tone = (
                        cloned_base.tones[0] if affix_role is MorphRole.PREFIX else cloned_base.tones[-1]
                    )
                    if edge_tone.targets:
                        root_lvl = (
                            edge_tone.targets[0]
                            if affix_role is MorphRole.PREFIX
                            else edge_tone.targets[-1]
                        )
                want_lvl: ToneLevelVal = (
                    ("L" if root_lvl == "H" else "H")
                    if affix_tone_policy is AffixTonePolicy.POLAR
                    else root_lvl
                )
                tgts, chao, cat = _resolve_single_level_tone(
                    want_lvl,
                    smooth_cats,
                    tone_realization_map,
                    tone_targets_map,
                    tone_domain=tone_domain,
                )
            if tgts is not None and chao is not None and cat is not None:
                all_tones.append(
                    ToneAuto(
                        tone_id=f"T_{safe_fid}_deriv",
                        targets=tgts,
                        docked_nucleus_slot_id=deriv_vowel.slot_id,
                        surface_chao=chao,
                        tone_category=cat,
                    )
                )

    from conlang_cognate_generation.morphology.paradigms import resolve_seam_hiatus

    res_slots, res_bounds, res_morphs, res_tones, res_stress_sid, _ = resolve_seam_hiatus(
        all_slots,
        sorted(all_boundaries, key=lambda b: b.after_slot_index),
        all_morphs,
        all_tones,
        cloned_base.lexical_stress_slot_id,
        available_vowels=available_vowels,
        available_consonants=available_consonants,
        seam_indices={seam_idx},
    )

    derived = WordForm(
        form_id=validate_safe_identifier(form_id, field_name="form_id"),
        variety_id=validate_safe_identifier(variety_id, field_name="variety_id"),
        concept_id=validate_safe_identifier(target_concept_id, field_name="concept_id"),
        cell_id=cloned_base.cell_id,
        slots=res_slots,
        boundaries=res_bounds,
        morphs=res_morphs,
        tones=res_tones,
        syllables=(),
        etymon_id=cloned_base.etymon_id,
        is_loan=False,
        loan_event_id=None,
        has_noise=False,
        lexical_stress_slot_id=res_stress_sid,
        lexical_stress_syllable_index=cloned_base.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        derived = syllabify_fn(derived)
    return derived


def _apply_initial_clics3_links(
    *,
    config: SimulationConfig,
    priors: BundledPriors,
    core_profiles: Sequence[ConceptProfile],
    core_lexicon: dict[str, LexemeEntry],
    latent_pool: dict[str, LexemeEntry],
    clean_c: Sequence[str],
    clean_v: Sequence[str],
    seen_surfaces: set[tuple[str, ...]],
    root_variety_id: str,
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]],
    tone_domain: ToneDomain,
    affix_tone_policy: AffixTonePolicy,
    checked_tone_categories: Sequence[str],
    rng: np.random.Generator,
    grammar: SyllabificationGrammar | None = None,
    sampler: PhonotacticSampler | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[int, int]:
    """Apply ``t = 0`` CLICS3 cross-concept derivation and colexification on ``core_lexicon``.

    Strictly preserves 100% root-inventory segment attestation across ``core_lexicon ∪ latent_pool``,
    guarantees 100% distinct surfaces for derived pairs, and skips ``-``-affix derivation on
    ``MorphologyProfile.ISOLATING``.
    """
    is_isolating = config.morphology.profile is MorphologyProfile.ISOLATING
    deriv_rate = 0.0 if is_isolating else float(config.lexicon.initial_derivation_rate)
    colex_rate = float(config.lexicon.initial_colexification_rate)
    if deriv_rate <= 0.0 and colex_rate <= 0.0:
        return 0, 0

    seg_counts: Counter[str] = Counter()
    for ent in core_lexicon.values():
        for slot in ent.citation_forms[0].slots:
            seg_counts[slot.symbol] += 1

    prof_by_cid = {p.concept_id: p for p in core_profiles}
    clustered_cids = [p.concept_id for p in core_profiles if p.semantic_cluster_id >= 0]
    if len(clustered_cids) < 2:
        return 0, 0

    order_indices = rng.permutation(len(clustered_cids))
    shuffled_cids = [clustered_cids[int(i)] for i in order_indices]
    used_cids: set[str] = set()

    # 1. t = 0 transparent derivation (100% distinct surfaces, shared root etymon_id).
    deriv_done = 0
    target_n_deriv = int(round(len(core_profiles) * deriv_rate)) if deriv_rate > 0.0 else 0
    if target_n_deriv > 0:
        raw_aff_skels = ("CV", "V", "VC")
        if grammar is not None and grammar.max_coda == 0:
            aff_skels: tuple[str, ...] = ("CV", "V")
        elif grammar is not None:
            aff_skels = tuple(
                s for s in raw_aff_skels if is_skeleton_licit_for_grammar(s, grammar)
            ) or ("CV", "V")
        else:
            aff_skels = raw_aff_skels

        for target_cid in shuffled_cids:
            if deriv_done >= target_n_deriv:
                break
            if target_cid in used_cids:
                continue
            t_prof = prof_by_cid[target_cid]
            cand_bases: list[str] = []
            cand_weights: list[float] = []
            for base_cid in clustered_cids:
                if base_cid == target_cid or base_cid in used_cids:
                    continue
                b_prof = prof_by_cid[base_cid]
                cw = _clics3_pair_weight(t_prof, b_prof, priors.concept)
                if cw > 0.0:
                    pos_w = 2.0 if b_prof.pos is t_prof.pos else 1.0
                    cand_bases.append(base_cid)
                    cand_weights.append(pos_w * cw)
            if not cand_bases:
                continue

            w_arr = np.asarray(cand_weights, dtype=np.float64)
            w_arr /= float(np.sum(w_arr))
            base_cid = cand_bases[int(rng.choice(len(cand_bases), p=w_arr))]
            base_form = core_lexicon[base_cid].citation_forms[0]
            old_entry = core_lexicon[target_cid]
            old_form = old_entry.citation_forms[0]
            old_surface = old_form.serialize_tokens()

            aff_role = MorphRole.SUFFIX if float(rng.random()) < 0.75 else MorphRole.PREFIX
            placed_form: WordForm | None = None
            base_edge_is_v = bool(base_form.slots) and (
                get_feature_vector(
                    base_form.slots[0].symbol if aff_role is MorphRole.PREFIX else base_form.slots[-1].symbol
                )["syllabic"]
                == "+"
            )
            c_initial_skels = tuple(s for s in aff_skels if s.startswith("C")) if aff_role is MorphRole.SUFFIX else tuple(s for s in aff_skels if s.endswith("C"))
            for attempt_d in range(16):
                eff_skels_d = (
                    c_initial_skels
                    if (base_edge_is_v and c_initial_skels and attempt_d < 10)
                    else aff_skels
                )
                skel = eff_skels_d[int(rng.integers(0, len(eff_skels_d)))]
                segs = generate_phonotactic_segments(
                    skel,
                    clean_c,
                    clean_v,
                    rng,
                    phonotactic=priors.phonotactic,
                    grammar=grammar,
                    sampler=sampler,
                )
                cand_form = _build_t0_derived_form(
                    base_form,
                    form_id=old_form.form_id,
                    variety_id=root_variety_id,
                    target_concept_id=target_cid,
                    affix_role=aff_role,
                    affix_segments=segs,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    tone_domain=tone_domain,
                    affix_tone_policy=affix_tone_policy,
                    checked_tone_categories=checked_tone_categories,
                    available_vowels=clean_v,
                    available_consonants=clean_c,
                    syllabify_fn=syllabify_fn,
                )
                # Reject any residual VVV triphthong, identical V_i V_i hiatus, or monomorphemic
                # same-base-quality V_i(ː) V_i(ː) hiatus (e.g. oː o) at N00.
                v_run = 0
                has_bad_hiatus = False
                prev_sym_h: str | None = None
                prev_mid_h: str | None = None
                for sl_h in cand_form.slots:
                    if get_feature_vector(sl_h.symbol)["syllabic"] == "+":
                        v_run += 1
                        if v_run >= 3 or (
                            prev_sym_h is not None
                            and (
                                prev_sym_h == sl_h.symbol
                                or (
                                    prev_mid_h == sl_h.morph_id
                                    and prev_sym_h.replace("ː", "") == sl_h.symbol.replace("ː", "")
                                )
                            )
                        ):
                            has_bad_hiatus = True
                            break
                        prev_sym_h = sl_h.symbol
                        prev_mid_h = sl_h.morph_id
                    else:
                        v_run = 0
                        prev_sym_h = None
                        prev_mid_h = None
                if has_bad_hiatus:
                    continue
                if grammar is not None and find_phonotactic_violations(
                    cand_form.slots, cand_form.boundaries, grammar
                ):
                    continue
                new_surface = cand_form.serialize_tokens()
                if new_surface in seen_surfaces:
                    continue
                if not _can_safely_replace_form(old_form, cand_form, seg_counts):
                    continue
                placed_form = cand_form
                break

            if placed_form is not None:
                seen_surfaces.discard(old_surface)
                seen_surfaces.add(placed_form.serialize_tokens())
                seg_counts.subtract(Counter(s.symbol for s in old_form.slots))
                seg_counts.update(Counter(s.symbol for s in placed_form.slots))
                core_lexicon[target_cid] = old_entry.model_copy(
                    update={"citation_forms": (placed_form,) + old_entry.citation_forms[1:]}
                )
                used_cids.add(base_cid)
                used_cids.add(target_cid)
                deriv_done += 1

    # 2. t = 0 synchronic colexification (disjoint from derived pairs, preserves 100% coverage).
    colex_done = 0
    target_n_colex = int(round(len(core_profiles) * colex_rate)) if colex_rate > 0.0 else 0
    if target_n_colex > 0:
        for target_cid in shuffled_cids:
            if colex_done >= target_n_colex:
                break
            if target_cid in used_cids:
                continue
            t_prof = prof_by_cid[target_cid]
            cand_bases = []
            cand_weights = []
            for base_cid in clustered_cids:
                if base_cid == target_cid or base_cid in used_cids:
                    continue
                b_prof = prof_by_cid[base_cid]
                cw = _clics3_pair_weight(t_prof, b_prof, priors.concept)
                if cw > 0.0:
                    pos_w = 2.5 if b_prof.pos is t_prof.pos else 1.0
                    cand_bases.append(base_cid)
                    cand_weights.append(pos_w * cw)
            if not cand_bases:
                continue

            w_arr = np.asarray(cand_weights, dtype=np.float64)
            w_arr /= float(np.sum(w_arr))
            base_cid = cand_bases[int(rng.choice(len(cand_bases), p=w_arr))]
            base_form = core_lexicon[base_cid].citation_forms[0]
            old_entry = core_lexicon[target_cid]
            old_form = old_entry.citation_forms[0]
            cloned_form = _clone_root_form_for_target(
                base_form,
                form_id=old_form.form_id,
                variety_id=root_variety_id,
                concept_id=target_cid,
                syllabify_fn=syllabify_fn,
            )
            if not _can_safely_replace_form(old_form, cloned_form, seg_counts):
                continue

            seen_surfaces.discard(old_form.serialize_tokens())
            seg_counts.subtract(Counter(s.symbol for s in old_form.slots))
            seg_counts.update(Counter(s.symbol for s in cloned_form.slots))
            core_lexicon[target_cid] = old_entry.model_copy(
                update={"citation_forms": (cloned_form,) + old_entry.citation_forms[1:]}
            )
            used_cids.add(base_cid)
            used_cids.add(target_cid)
            colex_done += 1

    return deriv_done, colex_done


def initialize_proto_lexicon(
    config: SimulationConfig,
    priors: BundledPriors,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    root_variety_id: str = "N00",
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    donor_envelope: DonorEnvelope | None = None,
    sampler: PhonotacticSampler | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> InitializedProtoLexicon:
    """Initialize the root proto-lexicon (``N_core`` + ``latent_pool_multiplier * N_core``).

    Enforces strict surface non-homophony (except intentional ``t = 0`` colexified pairs
    when ``initial_colexification_rate > 0``) and 100% root-inventory attestation across
    ``core_lexicon ∪ latent_pool`` at ``t = 0``, initializes domain-aware tones, respects
    optional root ``SyllabificationGrammar``, and stores debug glosses separately.
    """
    validate_safe_identifier(root_variety_id, field_name="root_variety_id")
    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)

    eff_sampler = sampler
    if (
        eff_sampler is None
        and config.preset is not PresetName.GOLDEN_FIXTURE
        and getattr(priors.phonotactic, "phonotactic_model", None)
    ):
        eff_sampler = PhonotacticSampler(
            clean_c,
            clean_v,
            phonotactic_priors=priors.phonotactic,
            donor_envelope=donor_envelope,
            grammar=grammar,
        )
    eff_stress = config.prosody_tone.stress_system

    core_profiles, pool_profiles, debug_glosses = sample_concept_profiles(
        config.lexicon,
        priors.concept,
        rng,
    )
    (
        tone_regime,
        tone_domain,
        affix_tone_policy,
        sandhi_regime,
        checked_tone_categories,
        tone_realization_map,
        tone_targets_map,
    ) = _resolve_root_tone_plan(
        config.prosody_tone,
        rng,
        inventory=inventory,
    )
    keep_reduced = bool(getattr(config.prosody_tone, "keep_reduced_presyllables_toneless", True))

    seen_surfaces: set[tuple[str, ...]] = set()
    core_lexicon: dict[str, LexemeEntry] = {}
    latent_pool: dict[str, LexemeEntry] = {}

    for idx, prof in enumerate(core_profiles, start=1):
        etymon_id = f"ETY_ROOT_{idx:03d}"
        form_id = f"F_{root_variety_id}_{prof.concept_id}_0"
        form = generate_unique_root_form(
            form_id=form_id,
            variety_id=root_variety_id,
            concept_id=prof.concept_id,
            etymon_id=etymon_id,
            consonants=clean_c,
            vowels=clean_v,
            seen_surfaces=seen_surfaces,
            rng=rng,
            phonotactic=priors.phonotactic,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
            keep_reduced_presyllables_toneless=keep_reduced,
            grammar=grammar,
            sampler=eff_sampler,
            stress_system=eff_stress,
            syllabify_fn=syllabify_fn,
        )
        core_lexicon[prof.concept_id] = LexemeEntry(
            concept_id=prof.concept_id,
            pos=prof.pos,
            is_latent=False,
            citation_forms=(form,),
            paradigm=None,
        )

    for idx, prof in enumerate(pool_profiles, start=1):
        etymon_id = f"ETY_POOL_{idx:04d}"
        form_id = f"F_{root_variety_id}_{prof.concept_id}_0"
        form = generate_unique_root_form(
            form_id=form_id,
            variety_id=root_variety_id,
            concept_id=prof.concept_id,
            etymon_id=etymon_id,
            consonants=clean_c,
            vowels=clean_v,
            seen_surfaces=seen_surfaces,
            rng=rng,
            phonotactic=priors.phonotactic,
            tone_realization_map=tone_realization_map,
            tone_targets_map=tone_targets_map,
            tone_domain=tone_domain,
            checked_tone_categories=checked_tone_categories,
            keep_reduced_presyllables_toneless=keep_reduced,
            grammar=grammar,
            sampler=eff_sampler,
            stress_system=eff_stress,
            syllabify_fn=syllabify_fn,
        )
        latent_pool[prof.concept_id] = LexemeEntry(
            concept_id=prof.concept_id,
            pos=prof.pos,
            is_latent=True,
            citation_forms=(form,),
            paradigm=None,
        )

    # Iter-4 B3.2: Ensure only core structural anchors ({p,t,k,m,n,a,i,u}) reach >= 2 tokens in
    # core_lexicon at randomly shuffled concept indices (dedicated substream, 0 CONCEPT_001..010
    # front-loading, strict onset/geminate/coda licensing). Non-anchor secondary phonemes are
    # left organic and pruned across (core_lexicon U latent_pool) at t = 0.
    anchor_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
    ensure_inventory_coverage(
        core_lexicon,
        latent_pool,
        clean_c,
        clean_v,
        seen_surfaces,
        grammar=grammar,
        sampler=eff_sampler,
        rng=anchor_rng,
        stress_system=eff_stress,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_domain=tone_domain,
        checked_tone_categories=checked_tone_categories,
        keep_reduced_presyllables_toneless=keep_reduced,
        syllabify_fn=syllabify_fn,
        anchors_only=True,
        min_anchor_count=2,
        allowed_codas=(
            SINOSPHERE_ALLOWED_CODAS if config.preset is PresetName.TONAL_SINOSPHERE else None
        ),
        shuffle_rng=anchor_rng,
    )

    # Apply optional t = 0 CLICS3 cross-concept derivation and colexification links.
    _apply_initial_clics3_links(
        config=config,
        priors=priors,
        core_profiles=core_profiles,
        core_lexicon=core_lexicon,
        latent_pool=latent_pool,
        clean_c=clean_c,
        clean_v=clean_v,
        seen_surfaces=seen_surfaces,
        root_variety_id=root_variety_id,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_domain=tone_domain,
        affix_tone_policy=affix_tone_policy,
        checked_tone_categories=checked_tone_categories,
        rng=rng,
        grammar=grammar,
        sampler=eff_sampler,
        syllabify_fn=syllabify_fn,
    )

    return InitializedProtoLexicon(
        variety_id=root_variety_id,
        core_concepts=core_profiles,
        pool_concepts=pool_profiles,
        core_lexicon=core_lexicon,
        latent_pool=latent_pool,
        debug_glosses=debug_glosses,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        tone_regime=tone_regime,
        tone_domain=tone_domain,
        affix_tone_policy=affix_tone_policy,
        sandhi_regime=sandhi_regime,
        checked_tone_categories=checked_tone_categories,
    )


__all__ = [
    "ConceptProfile",
    "InitializedProtoLexicon",
    "SyllabifyFn",
    "build_stem_word_form",
    "ensure_inventory_coverage",
    "generate_phonotactic_segments",
    "generate_unique_root_form",
    "initialize_proto_lexicon",
    "sample_concept_profiles",
    "sample_cv_skeleton",
    "sanitize_id_fragment",
]
