"""Root proto-lexicon & 3x latent semantic-shift pool initialization.

Samples core concepts (``CONCEPT_001``..``CONCEPT_{N}``) and latent pool items
(``POOL_0001``..``POOL_{M}``) from SynthPhylo's bundled empirical concept priors
(WOLD / Pagel / Holman / Tadmor / CLICS3) and generates phonotactically weighted
root stems enforcing strict surface non-homophony at ``t = 0``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import re
from typing import Final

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
    realize_tone_autosegment,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.prosody import chao_to_targets
from conlang_cognate_generation.priors.loader import (
    BundledPriors,
    ConceptPriorEntry,
    ConceptPriors,
    PhonotacticPriors,
)
from conlang_cognate_generation.schemas.common import (
    NonEmptyStr,
    PartOfSpeech,
    PosFloat,
    SynthPhyloModel,
    UnitFloat,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import (
    LexiconConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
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


def sample_cv_skeleton(
    phonotactic: PhonotacticPriors | None,
    rng: np.random.Generator,
    *,
    min_length: int = 2,
    max_length: int = 7,
) -> str:
    """Sample a CV morpheme template containing at least one vowel nucleus."""
    if phonotactic is None or not phonotactic.morpheme_cv_templates:
        fallback = ("CV", "CVCV", "CVC", "CVCVC", "VCV")
        weights = np.array([0.28, 0.28, 0.22, 0.14, 0.08], dtype=np.float64)
        idx = int(rng.choice(len(fallback), p=weights))
        return fallback[idx]

    eligible = [
        t
        for t in phonotactic.morpheme_cv_templates
        if "V" in t.skeleton and min_length <= len(t.skeleton) <= max_length
    ]
    if not eligible:
        eligible = [t for t in phonotactic.morpheme_cv_templates if "V" in t.skeleton]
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
) -> tuple[str, ...]:
    """Realize a CV skeleton as canonical BIPA tokens weighted by positional phonotactics."""
    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)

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
            out.append(sym)
        else:
            raise ValueError(f"Unsupported CV skeleton symbol {kind!r} in {skeleton!r}")

    return tuple(out)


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
    syllabify_fn: SyllabifyFn | None = None,
) -> WordForm:
    """Build a valid single-morpheme ``WordForm`` with optional initial ``ToneAuto``s."""
    morph_id = f"M_{sanitize_id_fragment(form_id)}_0"
    slots: list[SegSlot] = []
    tones: list[ToneAuto] = []

    tone_cats = tuple(sorted(tone_realization_map)) if tone_realization_map else ()
    tone_idx = 0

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
        if tone_cats and get_feature_vector(sym)["syllabic"] == "+":
            cat = tone_cats[int(rng.integers(0, len(tone_cats)))]
            chao = tone_realization_map[cat]  # type: ignore[index]
            targets: tuple[ToneLevelVal, ...] = (
                tone_targets_map[cat]
                if tone_targets_map is not None and cat in tone_targets_map
                else (chao_to_targets(chao) if is_chao_tone_token(chao) else ("M",))
            )
            tones.append(
                ToneAuto(
                    tone_id=f"T_{sanitize_id_fragment(form_id)}_{tone_idx}",
                    targets=targets,
                    docked_nucleus_slot_id=slot_id,
                    surface_chao=chao,
                    tone_category=cat,
                )
            )
            tone_idx += 1

    form = WordForm(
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
        tones=tuple(tones),
        syllables=(),
        etymon_id=etymon_id,
    )
    if syllabify_fn is not None:
        return syllabify_fn(form)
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

    # Sample core concepts without replacement from core_list first.
    if n_core <= len(core_candidates):
        perm = rng.permutation(len(core_candidates))
        chosen_core_raw = [core_candidates[int(i)] for i in perm[:n_core]]
        unused_core = [core_candidates[int(i)] for i in perm[n_core:]]
    else:
        chosen_core_raw = list(core_candidates)
        unused_core = []
        extra_needed = n_core - len(chosen_core_raw)
        if extra_needed <= len(non_core_candidates):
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
    syllabify_fn: SyllabifyFn | None = None,
    max_attempts: int = 96,
) -> WordForm:
    """Generate a phonotactically weighted stem guaranteed non-homophonous with ``seen_surfaces``."""
    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)

    for attempt in range(max_attempts):
        if attempt < 48:
            skeleton = sample_cv_skeleton(phonotactic, rng, min_length=2, max_length=6)
        elif attempt < 72:
            skeleton = sample_cv_skeleton(phonotactic, rng, min_length=4, max_length=7)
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
            syllabify_fn=syllabify_fn,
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
            syllabify_fn=syllabify_fn,
        )
        surface = form.serialize_tokens()
        if surface not in seen_surfaces:
            seen_surfaces.add(surface)
            return form
        length += 2


def initialize_proto_lexicon(
    config: SimulationConfig,
    priors: BundledPriors,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    root_variety_id: str = "N00",
    syllabify_fn: SyllabifyFn | None = None,
) -> InitializedProtoLexicon:
    """Initialize the root proto-lexicon (``N_core`` + ``latent_pool_multiplier * N_core``).

    Enforces strict surface non-homophony at ``t = 0`` across all core and latent
    pool stems, initializes tones when ``config.prosody_tone.initial_tonal=True``,
    and stores debug glosses separately (populated only when ``debug_glosses=True``).
    """
    validate_safe_identifier(root_variety_id, field_name="root_variety_id")
    clean_c, clean_v = _split_and_validate_inventory(consonants, vowels)

    core_profiles, pool_profiles, debug_glosses = sample_concept_profiles(
        config.lexicon,
        priors.concept,
        rng,
    )
    tone_realization_map, tone_targets_map = _build_initial_tone_inventory(config.prosody_tone)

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
            syllabify_fn=syllabify_fn,
        )
        latent_pool[prof.concept_id] = LexemeEntry(
            concept_id=prof.concept_id,
            pos=prof.pos,
            is_latent=True,
            citation_forms=(form,),
            paradigm=None,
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
    )


__all__ = [
    "ConceptProfile",
    "InitializedProtoLexicon",
    "SyllabifyFn",
    "build_stem_word_form",
    "generate_phonotactic_segments",
    "generate_unique_root_form",
    "initialize_proto_lexicon",
    "sample_concept_profiles",
    "sample_cv_skeleton",
    "sanitize_id_fragment",
]
