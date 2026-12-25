"""Calibrated micro-noise: lexical diffusion exceptions, sporadic mutations, and leaf fieldwork slips.

Supports all three presets in ``NoiseLevel``:
- ``STERILE``: strict ``0.0%`` noise (zero skips, zero sporadic mutations, zero slips).
- ``LIGHT_DEFAULT``: ~``2.5%`` affected leaf word forms across lexical diffusion,
  sporadic mutations, and fieldwork transcription slips.
- ``FIELDWORK_NOISY``: ~``8.0%`` affected leaf word forms.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
import hashlib
import math
from typing import Any, Final, Literal

import numpy as np

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    SyllabifyFn,
    sanitize_id_fragment,
)
from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    canonicalize_bipa_token,
    chao_tone_distance,
    feature_distance,
    format_chao_tone,
    get_feature_vector,
    is_chao_tone_token,
    is_known_bipa_segment,
    matches_feature_bundle,
    parse_chao_tone,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import LARYNGEAL_SYMBOLS
from conlang_cognate_generation.phonology.prosody import (
    chao_to_targets,
    is_checked_syllable,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    DEFAULT_MEDIAL_GLIDES,
    SyllabificationGrammar,
    find_phonotactic_violations,
    sonority_rank,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import (
    NoiseLevel,
    NonEmptyStr,
    RuleFamily,
    SynthPhyloModel,
    ToneDomain,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import NoiseConfig
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
from conlang_cognate_generation.schemas.word_state import (
    DerivationEdge,
    EdgeTag,
    LexemeEntry,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    ToneLevelVal,
    WordForm,
)

# Canonical Miller-Nicely perceptual confusion sets (same-manner + classic 1-feature pairs, adjacent place).
_MILLER_NICELY_NEIGHBORS: Final[dict[str, tuple[str, ...]]] = {
    # Voicing & adjacent-place stop confusions
    "p": ("b", "t", "pʰ", "ɸ"),
    "b": ("p", "d", "β"),
    "t": ("d", "p", "k", "tʰ", "t̪", "ts", "ɾ"),
    "d": ("t", "b", "g", "d̪", "dz", "ð", "ɾ"),
    "k": ("g", "t", "kʰ", "q", "c"),
    "g": ("k", "d", "ɣ", "ɢ", "ɟ"),
    "q": ("k", "ɢ", "qʰ", "ʔ"),
    "ʔ": ("q", "k"),
    # Fricatives & sibilants (same-manner adjacent-place + classic stop/affricate pairs)
    "f": ("θ", "v", "ɸ", "s"),
    "v": ("ð", "f", "β", "z"),
    "ɸ": ("f", "β", "p"),
    "β": ("v", "ɸ", "b", "w"),
    "θ": ("f", "s", "ð"),
    "ð": ("v", "z", "θ", "d"),
    "s": ("ʃ", "z", "θ", "ts", "h"),
    "z": ("ʒ", "s", "ð", "dz"),
    "ʃ": ("s", "ɕ", "ʒ", "tʃ"),
    "ʒ": ("z", "ʑ", "ʃ", "dʒ"),
    "x": ("χ", "h", "ɣ"),
    "ɣ": ("ʁ", "x", "g"),
    "h": ("x", "ɦ", "χ"),
    # Nasals (same-manner adjacent place only)
    "m": ("n",),
    "n": ("m", "ɲ", "ŋ"),
    "ɲ": ("n", "ŋ"),
    "ŋ": ("n", "ɲ"),
    # Liquids (same-manner + classic ɾ<->d/r)
    "l": ("r", "ɾ", "ɭ"),
    "r": ("ɾ", "l", "ɹ", "ʀ"),
    "ɾ": ("r", "d", "l"),
    # Glides (adjacent-place only; strictly bans w <-> j)
    "w": ("ʋ", "β"),
    "j": ("ʝ",),
    # Vowels (strictly 1-step adjacent height/low-zone/centralization, length, or nasality slips)
    "i": ("ɪ", "e", "ɨ", "iː", "i\u0303"),
    "ɪ": ("i", "e", "ɪː"),
    "e": ("ɛ", "i", "ɪ", "ə", "eː", "e\u0303"),
    "ɛ": ("e", "æ", "ə", "ɛː"),
    "æ": ("a", "ɛ", "ɐ", "æː"),
    "a": ("ɑ", "æ", "ɐ", "aː", "a\u0303"),
    "ɑ": ("a", "ɒ", "ɑː"),
    "ɔ": ("o", "ɒ", "ɔː"),
    "o": ("ɔ", "u", "ʊ", "oː", "o\u0303"),
    "ʊ": ("u", "o", "ʊː"),
    "u": ("ʊ", "o", "uː", "u\u0303"),
    "y": ("ʏ", "ø", "yː"),
    "ø": ("œ", "y", "øː"),
    "ə": ("ɐ", "e", "ɛ", "ɘ", "ɜ"),
    "ɨ": ("i", "ɨː"),
    "ɯ": ("ɤ", "ɯː"),
}

_CLASSIC_FIELDWORK_MANNER_PAIRS: Final[frozenset[frozenset[str]]] = frozenset(
    {
        frozenset({"b", "β"}),
        frozenset({"d", "ð"}),
        frozenset({"g", "ɣ"}),
        frozenset({"p", "ɸ"}),
        frozenset({"ɾ", "d"}),
        frozenset({"ɾ", "r"}),
        frozenset({"l", "r"}),
        frozenset({"l", "ɾ"}),
        frozenset({"s", "ts"}),
        frozenset({"z", "dz"}),
        frozenset({"ʃ", "tʃ"}),
        frozenset({"ʒ", "dʒ"}),
        frozenset({"t", "ts"}),
        frozenset({"d", "dz"}),
        frozenset({"w", "ʋ"}),
        frozenset({"w", "β"}),
        frozenset({"j", "ʝ"}),
        frozenset({"s", "h"}),
    }
)


_CONSONANT_MAJOR_PLACE_FEATURES: Final[tuple[str, ...]] = (
    "labial",
    "labiodental",
    "coronal",
    "anterior",
    "distributed",
    "dorsal",
    "pharyngeal",
)
_CONSONANT_PLACE_FEATURES: Final[tuple[str, ...]] = (
    "labial",
    "labiodental",
    "coronal",
    "anterior",
    "distributed",
    "dorsal",
    "pharyngeal",
    "high",
    "low",
    "back",
    "round",
)
_CONSONANT_MANNER_FEATURES: Final[tuple[str, ...]] = (
    "continuant",
    "delayed_release",
    "sonorant",
    "nasal",
    "lateral",
    "vibrant",
    "strident",
)
_VOWEL_QUALITY_FEATURES: Final[tuple[str, ...]] = (
    "high",
    "low",
    "back",
    "round",
    "tense",
)


def _is_secondary_palatalized(sym: str) -> bool:
    """Return True iff consonant ``sym`` carries secondary palatalization (``ʲ``)."""
    if "ʲ" in sym:
        return True
    fv = get_feature_vector(sym)
    return (
        fv["syllabic"] == "-"
        and fv["dorsal"] != "+"
        and (fv["labial"] == "+" or fv["coronal"] == "+")
        and fv["high"] == "+"
        and fv["back"] == "-"
    )


def _is_secondary_labialized(sym: str) -> bool:
    """Return True iff consonant ``sym`` carries secondary labialization (``ʷ``)."""
    if "ʷ" in sym:
        return True
    fv = get_feature_vector(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "+"
        and fv["round"] == "+"
    )


def _is_voiceless_glide(sym: str) -> bool:
    """Return True iff ``sym`` is a voiceless glide (e.g. ``j̊``, ``w̥``)."""
    fv = get_feature_vector(sym)
    return (
        fv["syllabic"] == "-"
        and fv["consonantal"] == "-"
        and fv["sonorant"] == "+"
        and fv["voice"] == "-"
    )


def _major_manner_class(sym: str) -> str:
    """Return the coarse major manner class for fieldwork confusion hygiene."""
    fv = get_feature_vector(sym)
    if fv["syllabic"] == "+":
        return "vowel"
    if fv["sonorant"] == "+":
        if fv["nasal"] == "+":
            return "nasal"
        if fv["consonantal"] == "+":
            return "liquid"
        return "glide"
    if fv["continuant"] == "+":
        return "fricative"
    return "stop"


def _consonant_place_rank(sym: str) -> float:
    """Return front-to-back articulator zone rank for consonant place-adjacency gating.

    Scale:
    - ``0.0``: labial (``p, b, f, v, ɸ, β, m, w, ʋ``)
    - ``1.0``: anterior coronal (``t, d, s, z, θ, ð, n, l, r, ɾ, ts, dz``)
    - ``1.5``: non-anterior coronal (``ʃ, ʒ, tʃ, dʒ, ʈ, ɖ, ʂ, ʐ, ɳ, ɭ``)
    - ``2.0``: palatal (``c, ɟ, ç, ʝ, ɕ, ʑ, ɲ, ʎ, j``)
    - ``2.5``: velar (``k, g, x, ɣ, ŋ, ɰ, kʷ, gʷ``)
    - ``3.0``: uvular (``q, ɢ, χ, ʁ, ɴ, ʀ``)
    - ``4.0``: pharyngeal / glottal (``ʔ, h, ɦ, ħ, ʕ``)
    """
    fv = get_feature_vector(sym)
    # Labial glide w/ʋ is labial (0.0), never palatal/velar (blocks w <-> j).
    if fv["labial"] == "+" and (fv["dorsal"] != "+" or fv["consonantal"] == "-"):
        return 0.0
    if fv["coronal"] == "+":
        return 1.0 if fv["anterior"] == "+" else 1.5
    if fv["dorsal"] == "+":
        if fv["back"] == "-":
            return 2.0
        if fv["high"] == "+":
            return 2.5
        return 3.0
    return 4.0


def _is_valid_consonant_slip(canon: str, cand: str) -> bool:
    """Require strictly single-dimension consonant confusion (at most 1 phonetic axis changed).

    Permits changing AT MOST ONE of:
    - voicing (``voice``),
    - aspiration (``spread_glottis``),
    - airstream / glottalic state (``constricted_glottis``),
    - consonant length (``long``),
    - adjacent place (``abs(rank_a - rank_b) <= 1.5``, blocking labial <-> palatal/velar/uvular),
    - permitted 1-step manner pair (``_CLASSIC_FIELDWORK_MANNER_PAIRS``).

    Explicitly bans multi-axis jumps such as ``tʃ -> d`` (voicing+manner+place),
    ``ɮ -> ɬʼ`` (voicing+airstream), ``m -> nː`` (place+length), and ``t -> tʃʰ`` (place+manner+asp).
    """
    if canon == cand:
        return False
    fv_a = get_feature_vector(canon)
    fv_b = get_feature_vector(cand)
    if fv_a["syllabic"] != "-" or fv_b["syllabic"] != "-":
        return False

    voicing_diff = fv_a["voice"] != fv_b["voice"]
    asp_diff = fv_a["spread_glottis"] != fv_b["spread_glottis"]
    airstream_diff = (
        fv_a["constricted_glottis"] != fv_b["constricted_glottis"]
        or fv_a["airstream"] != fv_b["airstream"]
        or fv_a["breathy"] != fv_b["breathy"]
        or fv_a["creaky"] != fv_b["creaky"]
    )
    length_diff = fv_a["long"] != fv_b["long"]
    sec_pal_diff = _is_secondary_palatalized(canon) != _is_secondary_palatalized(cand)
    sec_lab_diff = _is_secondary_labialized(canon) != _is_secondary_labialized(cand)
    major_place_diff = any(fv_a[k] != fv_b[k] for k in _CONSONANT_MAJOR_PLACE_FEATURES)
    if not major_place_diff:
        # Dorsal height distinction (velar k/kʲ vs uvular q) is always a major-place change.
        if fv_a["dorsal"] == "+" and fv_b["dorsal"] == "+" and fv_a["high"] != fv_b["high"]:
            major_place_diff = True
        elif not sec_pal_diff and not sec_lab_diff:
            # Remaining pure dorsal place shifts (k <-> c, ŋ <-> ɲ, k <-> q).
            major_place_diff = any(
                fv_a[k] != fv_b[k] for k in ("high", "low", "back", "round")
            )
    place_diff = major_place_diff
    manner_diff = any(fv_a[k] != fv_b[k] for k in _CONSONANT_MANNER_FEATURES)

    pair = frozenset((canon, cand))
    is_classic = pair in _CLASSIC_FIELDWORK_MANNER_PAIRS
    if is_classic:
        return True

    manner_a = _major_manner_class(canon)
    manner_b = _major_manner_class(cand)
    if manner_a != manner_b:
        return False

    # Strictly 1 phonetic dimension changed!
    # Iter-5 RCD.4a: changing major place requires matching [±palatalized/labialized], and
    # changing secondary articulation requires keeping the exact same major place
    # (forbids p -> tʲ, k -> tʲ, pʲ -> t, ŋ -> nʲ, kʷ -> t).
    changed_dims = (
        int(voicing_diff)
        + int(asp_diff)
        + int(airstream_diff)
        + int(length_diff)
        + int(major_place_diff)
        + int(sec_pal_diff)
        + int(sec_lab_diff)
        + int(manner_diff)
    )
    if changed_dims != 1:
        return False

    rank_a = _consonant_place_rank(canon)
    rank_b = _consonant_place_rank(cand)
    if place_diff:
        # Never confuse labial <-> palatal/velar/uvular/laryngeal (blocks w <-> j, p <-> k, m <-> ŋ).
        if abs(rank_a - rank_b) > 1.5 + 1e-9:
            return False
        if (rank_a == 0.0 and rank_b >= 2.0) or (rank_b == 0.0 and rank_a >= 2.0):
            return False
        if manner_a == "glide" and abs(rank_a - rank_b) > 1.0 + 1e-9:
            return False

    if feature_distance(canon, cand) > 0.36:
        return False
    return True

_LIQUID_BUNDLE = STANDARD_NATURAL_CLASSES["LIQUID"]
_SONORANT_C_BUNDLE = {"syllabic": "-", "sonorant": "+"}
_NASAL_BUNDLE = STANDARD_NATURAL_CLASSES["NASAL"]
_SIBILANT_BUNDLE = STANDARD_NATURAL_CLASSES["SIBILANT"]
_ORAL_STOP_BUNDLE = {"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-"}
_OOV_VOWEL_VARIANT_FEATURES: Final[frozenset[str]] = frozenset(
    {"high", "low", "tense", "long", "back"}
)
_OOV_CONSONANT_VARIANT_FEATURES: Final[frozenset[str]] = frozenset(
    {"spread_glottis", "distributed", "anterior", "vibrant", "long", "continuant"}
)


def _vowel_height_rank(fv: Mapping[str, str]) -> float:
    """Return continuous IPA vowel height rank from open (1.0) to close (4.0)."""
    if fv["high"] == "+":
        return 4.0 if fv["tense"] == "+" else 3.5
    if fv["low"] == "+":
        return 1.5 if fv["tense"] == "-" else 1.0
    if fv["tense"] == "+":
        return 3.0
    if fv["tense"] == "0":
        return 2.5
    return 2.0


def _vowel_back_rank(fv: Mapping[str, str]) -> int:
    """Return vowel backness rank: front (-1), central (0), back (+1)."""
    return {"-": -1, "0": 0, "+": 1}.get(fv["back"], 0)


def _is_valid_vowel_slip(canon: str, cand: str) -> bool:
    """Require strictly 1-step single-dimension vowel slip: AT MOST ONE of {1-step quality, length, nasality}.

    Explicitly bans:
    - multi-axis edits (quality + length like ``e -> aː`` / ``u -> oː``, quality + nasality ``o -> ũ``),
    - skipping mid vowels (``i -> ɛ``, ``iː -> ɛː``, ``u -> ɔ``),
    - multi-axis low/mid jumps (``a -> e``, ``a -> o``, ``a -> ø``, ``æ -> ɘ``, ``a -> ɛ``),
    - rounding flips or front <-> back jumps.
    """
    if canon == cand:
        return False
    fv = get_feature_vector(canon)
    cv = get_feature_vector(cand)
    if fv["syllabic"] != "+" or cv["syllabic"] != "+":
        return False
    if fv["breathy"] != cv["breathy"] or fv["creaky"] != cv["creaky"]:
        return False

    length_diff = fv["long"] != cv["long"]
    nasal_diff = fv["nasal"] != cv["nasal"]
    quality_diff = any(fv[k] != cv[k] for k in _VOWEL_QUALITY_FEATURES)
    if (int(length_diff) + int(nasal_diff) + int(quality_diff)) != 1:
        return False
    if not quality_diff:
        return True

    # Preserve rounding strictly across all quality slips.
    if fv["round"] != cv["round"]:
        return False

    ha = _vowel_height_rank(fv)
    hb = _vowel_height_rank(cv)
    ba = _vowel_back_rank(fv)
    bb = _vowel_back_rank(cv)
    dh = abs(ha - hb)
    db = abs(ba - bb)

    # Central open 'a' (low=+, back=0, tense=0): strictly low-zone slips ({ɑ, æ, ɐ}).
    a_open_central = fv["low"] == "+" and ba == 0 and fv["tense"] == "0"
    b_open_central = cv["low"] == "+" and bb == 0 and cv["tense"] == "0"
    if a_open_central or b_open_central:
        return fv["low"] == "+" and cv["low"] == "+" and db <= 1 and dh <= 0.5

    # 1 adjacent height step at identical backness and rounding (bans iː -> ɛː, u -> ɔ, etc.).
    if db == 0 and 0.0 < dh <= 1.0:
        return True

    # Low-zone front/back adjacency at identical rounding (æ <-> ɐ, etc.).
    if fv["low"] == "+" and cv["low"] == "+" and db == 1 and dh <= 0.5:
        return True

    # Mild centralization to/from mid-central schwa ə (e/ɛ/ɤ/ʌ <-> ə).
    if (ha == 2.5 and ba == 0) or (hb == 2.5 and bb == 0):
        if db == 1 and dh <= 0.5:
            return True

    # High vowel centralization at identical tenseness and rounding (i <-> ɨ, y <-> ʉ).
    if fv["high"] == "+" and cv["high"] == "+" and fv["tense"] == cv["tense"] and db == 1:
        if (ba == -1 and bb == 0) or (ba == 0 and bb == -1):
            return True

    return False


def _is_allowed_oov_transcriptional_variant(canon: str, cand: str) -> bool:
    """Allow OOV transcriptional variants only for 1-feature height/tense/length or subtle diacritics."""
    fv = get_feature_vector(canon)
    cv = get_feature_vector(cand)
    if fv["syllabic"] != cv["syllabic"]:
        return False
    diffs = {k for k in FEATURE_NAMES if fv[k] != cv[k]}
    if not diffs:
        return False
    if fv["syllabic"] == "+":
        if not _is_valid_vowel_slip(canon, cand):
            return False
        if fv["round"] != cv["round"]:
            return False
        if not (diffs <= _OOV_VOWEL_VARIANT_FEATURES):
            return False
        # Allow 1-feature tense/length/height shift (or simultaneous high/low=1 step)
        return len(diffs) <= 1 or diffs == {"high", "low"} or diffs == {"low", "back"} or diffs == {"tense", "low"}
    # Consonants: strictly 1 subtle sub-phonemic/diacritic feature (e.g. w/ʋ, t/t̪, p/pʰ, r/ɾ)
    return len(diffs) == 1 and bool(diffs <= _OOV_CONSONANT_VARIANT_FEATURES)


class NoiseApplicationResult(SynthPhyloModel):
    """Result bundle returned by sporadic branch mutation or leaf transcription noise."""

    lexemes: dict[NonEmptyStr, LexemeEntry]
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()


_REDUCTIVE_OPERATIONS: Final[frozenset[str]] = frozenset(
    {"delete", "coalesce", "compensatory_lengthening"}
)


def diffusion_uniform_for_lexeme(
    master_seed: int,
    branch_id: str,
    rule_id: str,
    lexeme_id: str,
) -> float:
    """Stateless SHA-256 uniform draw in ``[0, 1)`` for CRN-safe lexeme diffusion decisions."""
    key = f"{int(master_seed)}|diff|{branch_id}|{rule_id}|{lexeme_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def should_skip_lexeme_diffusion(
    noise_config: NoiseConfig,
    stability_gamma: float,
    *,
    master_seed: int,
    branch_id: str,
    rule_id: str,
    lexeme_id: str,
    rule_family: RuleFamily | str,
    operation: str,
    is_latent: bool = False,
    marked_cluster_output: bool = False,
    rate_scale: float = 1.0,
) -> bool:
    """CRN-safe, paradigm-coherent, Bybee-signed lexical diffusion exception decision.

    - Clamps non-core pool items to ``gamma_eff = 1.0`` and core items to ``max(0.45, gamma)``.
    - Reductive rules (``delete``, ``coalesce``, ``compensatory_lengthening``, ``LENITION``):
      skip *less* on high-frequency core words (low ``gamma_eff``) and *more* on low-frequency
      words or when the rule output produces a marked cluster.
    - Non-reductive rules (``FORTITION``, ``EPENTHESIS``, ``VOWEL_SHIFT``, ``PALATALIZATION``,
      ``MERGER_SPLIT``, ``ASSIMILATION``): skip *more* on high-frequency core words.
    - Uses a fixed constant normalizer (zero cross-word summation) and a stateless SHA-256
      uniform per ``(master_seed, branch_id, rule_id, lexeme_id)`` so Track A/B/C stay 100%
      CRN-invariant and all paradigm cells of one lexeme move coherently.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return False
    base = float(noise_config.lexical_diffusion_exception_rate) * float(rate_scale)
    if base <= 0.0:
        return False

    gamma_eff = 1.0 if is_latent else max(0.45, float(stability_gamma))
    fam_str = rule_family.value if isinstance(rule_family, RuleFamily) else str(rule_family)
    is_reductive = (operation in _REDUCTIVE_OPERATIONS) or (fam_str == RuleFamily.LENITION.value)

    if is_reductive:
        # Low gamma_eff (high frequency) -> smaller modulation -> fewer skips.
        raw_mod = math.sqrt(gamma_eff)
        modulation = min(1.65, max(0.60, raw_mod))
        if marked_cluster_output:
            modulation = min(2.2, modulation * 1.45)
        fixed_norm = 0.96
    else:
        # Low gamma_eff (high frequency) -> larger modulation -> more skips.
        raw_mod = 1.0 / math.sqrt(gamma_eff)
        modulation = min(1.65, max(0.60, raw_mod))
        fixed_norm = 0.94

    p_skip = min(0.50, max(0.0, base * modulation * fixed_norm))
    u = diffusion_uniform_for_lexeme(master_seed, branch_id, rule_id, lexeme_id)
    return u < p_skip


def should_skip_rule_diffusion(
    noise_config: NoiseConfig,
    stability_gamma: float,
    rng: np.random.Generator,
) -> bool:
    """Frequency/stability-modulated lexical diffusion rule-skip decision.

    Returns ``False`` deterministically under ``NoiseLevel.STERILE`` (or when
    ``lexical_diffusion_exception_rate == 0.0``). Under noisy presets, ultra-stable
    high-frequency items (low ``stability_gamma``) exhibit slightly higher exception
    probability, centered around ``noise_config.lexical_diffusion_exception_rate``.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return False
    base = float(noise_config.lexical_diffusion_exception_rate)
    if base <= 0.0:
        return False

    gamma = max(0.25, float(stability_gamma))
    # Bounded modulation centered near 1.0 at median gamma ~= 1.0.
    modulation = min(2.0, max(0.4, 1.0 / math.sqrt(gamma)))
    p_skip = min(0.5, base * modulation)
    return float(rng.random()) < p_skip


def _select_closed_inventory_tone_slip(
    old_tone: ToneAuto,
    tone_realization_map: Mapping[str, str],
    rng: np.random.Generator,
    *,
    checked_tone_categories: Collection[str] = (),
) -> tuple[str, str, tuple[ToneLevelVal, ...]] | None:
    """Swap strictly to an existing adjacent tone category in ``tone_realization_map`` (Iter-5 RCD.1).

    Matches checked (``D*``) vs smooth (non-``D*``) status; returns ``None`` if fewer than 2
    compatible categories with distinct surface Chao realizations exist.
    """
    valid_map = {
        cat: chao
        for cat, chao in tone_realization_map.items()
        if is_chao_tone_token(chao)
    }
    if len(valid_map) < 2:
        return None

    checked_set = (set(checked_tone_categories) & set(valid_map)) | {
        c for c in valid_map if c.upper().startswith("D")
    }
    old_cat = old_tone.tone_category
    old_chao = old_tone.surface_chao
    if old_cat is not None and old_cat in valid_map:
        is_checked = old_cat in checked_set
    elif old_chao is not None:
        matched_cats = [c for c, ch in valid_map.items() if ch == old_chao]
        is_checked = bool(matched_cats) and all(c in checked_set for c in matched_cats)
    else:
        is_checked = False

    compatible = sorted(checked_set) if is_checked else sorted(
        c for c in valid_map if c not in checked_set
    )
    if len(compatible) < 2:
        return None

    alt_cats = [
        c
        for c in compatible
        if c != old_cat and (old_chao is None or valid_map[c] != old_chao)
    ]
    if not alt_cats:
        return None

    if old_chao is not None and is_chao_tone_token(old_chao):
        dists = np.array(
            [float(chao_tone_distance(old_chao, valid_map[c])) for c in alt_cats],
            dtype=np.float64,
        )
        weights = np.exp(-3.0 * dists)
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            probs = weights / w_sum
            chosen_cat = alt_cats[int(rng.choice(len(alt_cats), p=probs))]
        else:
            chosen_cat = alt_cats[int(rng.integers(0, len(alt_cats)))]
    else:
        chosen_cat = alt_cats[int(rng.integers(0, len(alt_cats)))]

    new_chao = valid_map[chosen_cat]
    return chosen_cat, new_chao, chao_to_targets(new_chao)


def perturb_chao_tone_slip(
    surface_chao: str,
    rng: np.random.Generator,
) -> str:
    """Perturb one superscript Chao pitch digit by ±1 (preserving valid 1–3 digit contours)."""
    levels = list(parse_chao_tone(surface_chao))
    idx = int(rng.integers(0, len(levels)))
    lvl = levels[idx]
    if lvl == 1:
        delta = 1
    elif lvl == 5:
        delta = -1
    else:
        delta = -1 if float(rng.random()) < 0.5 else 1
    levels[idx] = lvl + delta
    return format_chao_tone(levels)


def _valid_in_inventory_miller_nicely_neighbors(
    symbol: str,
    inventory: Sequence[str],
    *,
    allowed_targets: Collection[str] | None = None,
) -> list[str]:
    """Return strictly single-dimension in-inventory Miller-Nicely neighbors for ``symbol``."""
    canon = validate_bipa_token(symbol, allow_chao_tone=False)
    is_vowel = get_feature_vector(canon)["syllabic"] == "+"
    allowed_set = (
        {canonicalize_bipa_token(s) for s in allowed_targets if is_known_bipa_segment(s)}
        if allowed_targets is not None
        else None
    )

    def _valid_pair(cand: str) -> bool:
        if cand == canon or not is_known_bipa_segment(cand):
            return False
        if allowed_set is not None and cand not in allowed_set:
            return False
        if (get_feature_vector(cand)["syllabic"] == "+") != is_vowel:
            return False
        return _is_valid_vowel_slip(canon, cand) if is_vowel else _is_valid_consonant_slip(canon, cand)

    clean_inv = sorted({canonicalize_bipa_token(s) for s in inventory if is_known_bipa_segment(s)})
    clean_inv_set = set(clean_inv)
    curated = [
        canonicalize_bipa_token(c)
        for c in _MILLER_NICELY_NEIGHBORS.get(canon, ())
        if canonicalize_bipa_token(c) in clean_inv_set and _valid_pair(canonicalize_bipa_token(c))
    ]
    inv_scored = [
        (feature_distance(canon, cand), cand)
        for cand in clean_inv
        if _valid_pair(cand)
    ]
    inv_scored.sort(key=lambda item: (item[0], item[1]))

    out: list[str] = []
    seen: set[str] = set()
    for cand in curated:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    for _, cand in inv_scored[:4]:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def sample_miller_nicely_confusion(
    symbol: str,
    rng: np.random.Generator,
    *,
    inventory: Sequence[str] | None = None,
    noise_level: NoiseLevel | None = None,
    allowed_targets: Collection[str] | None = None,
    strict_in_inventory: bool = False,
) -> str:
    """Sample a strictly single-dimension perceptually confusable canonical BIPA segment.

    Restricts segmental fieldwork slips strictly to **in-inventory** single-dimension targets
    whenever ``inventory`` is supplied (and obeys ``allowed_targets`` e.g. licensed codas in
    ``TONAL_SINOSPHERE``). When ``strict_in_inventory=True`` (used by leaf fieldwork
    transcription), NEVER escapes outside ``inventory`` — returns ``canon`` unchanged if zero
    valid in-inventory single-dimension neighbors exist.
    """
    _ = noise_level
    canon = validate_bipa_token(symbol, allow_chao_tone=False)
    fv = get_feature_vector(canon)
    is_vowel = fv["syllabic"] == "+"
    allowed_set = (
        {canonicalize_bipa_token(s) for s in allowed_targets if is_known_bipa_segment(s)}
        if allowed_targets is not None
        else None
    )

    def _valid_pair(cand: str) -> bool:
        if cand == canon or not is_known_bipa_segment(cand):
            return False
        if allowed_set is not None and cand not in allowed_set:
            return False
        if (get_feature_vector(cand)["syllabic"] == "+") != is_vowel:
            return False
        if is_vowel:
            return _is_valid_vowel_slip(canon, cand)
        return _is_valid_consonant_slip(canon, cand)

    curated: list[str] = []
    for cand in _MILLER_NICELY_NEIGHBORS.get(canon, ()):
        c_norm = canonicalize_bipa_token(cand)
        if _valid_pair(c_norm):
            curated.append(c_norm)

    candidates: list[str] = []
    if inventory is not None:
        # Iter-3 RC5 / Iter-8 SP-Bug5: Strictly in-inventory single-dimension targets.
        candidates = _valid_in_inventory_miller_nicely_neighbors(
            canon, inventory, allowed_targets=allowed_targets
        )
        if not candidates:
            if strict_in_inventory:
                return canon
            # Standalone fallback when caller passes a single isolated symbol with 0 in-inventory neighbors.
            candidates = list(dict.fromkeys(curated))
    else:
        candidates = list(dict.fromkeys(curated))

    if not candidates:
        oov_scored = [
            (feature_distance(canon, seg), seg)
            for seg in ALL_BIPA_SEGMENTS
            if _valid_pair(seg) and _is_allowed_oov_transcriptional_variant(canon, seg)
        ]
        oov_scored.sort(key=lambda item: (item[0], item[1]))
        if oov_scored:
            candidates = [seg for _, seg in oov_scored[:5]]
        else:
            scored = [
                (feature_distance(canon, seg), seg)
                for seg in ALL_BIPA_SEGMENTS
                if _valid_pair(seg)
            ]
            scored.sort(key=lambda item: (item[0], item[1]))
            if scored:
                candidates = [seg for _, seg in scored[:5]]
            else:
                return canon

    # Weight exponentially toward smaller perceptual feature distance (slightly preferring in-inventory).
    dists = np.array([feature_distance(canon, c) for c in candidates], dtype=np.float64)
    weights = np.exp(-8.0 * dists)
    if inventory is not None:
        inv_set_w = {canonicalize_bipa_token(s) for s in inventory if is_known_bipa_segment(s)}
        if inv_set_w:
            inv_bonus = np.array(
                [1.0 if c in inv_set_w else 0.45 for c in candidates], dtype=np.float64
            )
            weights *= inv_bonus
    weights /= float(np.sum(weights))
    return candidates[int(rng.choice(len(candidates), p=weights))]


def _stem_slot_indices(form: WordForm) -> list[int]:
    """Return indices of slots belonging to stem/lexicalized morphs (fallback: all slots)."""
    stem_mids = {
        m.morph_id
        for m in form.morphs
        if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT)
        or m.lexicalized
    }
    idxs = [i for i, s in enumerate(form.slots) if s.morph_id in stem_mids]
    return idxs if idxs else list(range(len(form.slots)))


def _count_hiatus_pairs(slots_seq: Sequence[SegSlot]) -> int:
    return sum(
        1
        for i in range(len(slots_seq) - 1)
        if get_feature_vector(slots_seq[i].symbol)["syllabic"] == "+"
        and get_feature_vector(slots_seq[i + 1].symbol)["syllabic"] == "+"
    )


def _is_checked_coda_segment(sym: str) -> bool:
    """Return True iff ``sym`` is a checked-coda segment (glottal stop ``ʔ`` or ``[-son, -cont]``)."""
    canon = canonicalize_bipa_token(sym)
    if canon == "ʔ":
        return True
    fv = get_feature_vector(canon)
    return fv["syllabic"] == "-" and fv["sonorant"] == "-" and fv["continuant"] == "-"


def _tonal_syllable_profile(
    slots: Sequence[SegSlot],
    boundaries: Sequence[Any],
    grammar: SyllabificationGrammar | None,
    allowed_codas: Collection[str] | None,
) -> tuple[tuple[bool, ...], int]:
    """Return ``(checked_profile, n_bad_codas)`` for ``slots`` syllabified under ``grammar``."""
    tmp_form = WordForm.model_construct(
        form_id="F_TONAL_CHK",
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
        syllabify_word(tmp_form, grammar=grammar)
        if grammar is not None
        else syllabify_word(tmp_form)
    )
    by_id = {s.slot_id: s for s in syl_form.slots}
    checked_profile = tuple(is_checked_syllable(syl, by_id) for syl in syl_form.syllables)
    n_bad_codas = 0
    if allowed_codas is not None:
        allowed_set = {canonicalize_bipa_token(c) for c in allowed_codas}
        for syl in syl_form.syllables:
            for sid in syl.coda_slot_ids:
                sym = canonicalize_bipa_token(by_id[sid].symbol)
                if get_feature_vector(sym)["syllabic"] == "-" and sym not in allowed_set:
                    n_bad_codas += 1
    return checked_profile, n_bad_codas


def _breaks_tonal_syllable_licensing(
    orig_slots: Sequence[SegSlot],
    cand_slots: Sequence[SegSlot],
    boundaries: Sequence[Any],
    grammar: SyllabificationGrammar | None,
    *,
    allowed_codas: Collection[str] | None,
    checked_active: bool,
) -> bool:
    """Return True if ``cand_slots`` introduces illicit codas or alters checked-syllable licensing."""
    if allowed_codas is None and not checked_active:
        return False
    orig_checked, orig_bad_codas = _tonal_syllable_profile(
        orig_slots, boundaries, grammar, allowed_codas
    )
    cand_checked, cand_bad_codas = _tonal_syllable_profile(
        cand_slots, boundaries, grammar, allowed_codas
    )
    if cand_bad_codas > orig_bad_codas:
        return True
    if checked_active and cand_checked != orig_checked:
        return True
    return False


def _has_metathesis_phonotactic_violation(
    cand_slots: Sequence[SegSlot],
    boundaries: Sequence[Any],
    grammar: SyllabificationGrammar | None,
) -> bool:
    """Return True if a metathesis output violates ``grammar``, onset licensing, or puts voiceless glides in onset (RCD.2)."""
    if grammar is not None and find_phonotactic_violations(cand_slots, boundaries, grammar):
        return True
    tmp_form = WordForm.model_construct(
        form_id="F_META_CHK",
        variety_id="N00",
        concept_id="C0",
        cell_id="citation",
        slots=tuple(cand_slots),
        boundaries=tuple(boundaries),
        morphs=(),
        tones=(),
        syllables=(),
        etymon_id="E0",
    )
    syl_form = (
        syllabify_word(tmp_form, grammar=grammar)
        if grammar is not None
        else syllabify_word(tmp_form)
    )
    slot_by_id = {s.slot_id: s.symbol for s in syl_form.slots}

    for syl in syl_form.syllables:
        pre_ids = syl.onset_slot_ids + syl.medial_slot_ids
        pre_syms = [slot_by_id[sid] for sid in pre_ids]
        coda_syms = [slot_by_id[sid] for sid in syl.coda_slot_ids]

        # Ban voiceless glides (j̊, w̥, ...) in syllable onset / medial position.
        if any(_is_voiceless_glide(sym) for sym in pre_syms):
            return True

        if grammar is not None:
            strict_glide_only = grammar.medial_glide_only or (
                "medial_glide_only" in grammar.licensed_onset_classes
            )
            if len(pre_syms) > grammar.max_onset:
                # Permit CGV (len 2 under max_onset == 1) ONLY when glide medials are explicitly
                # licensed on the grammar AND C2 is a voiced canonical medial glide (DEFAULT_MEDIAL_GLIDES).
                glide_licensed = strict_glide_only or (
                    "obstruent_glide" in grammar.licensed_onset_classes
                )
                if not (
                    len(pre_syms) == 2
                    and grammar.max_onset == 1
                    and grammar.allow_medial_glide
                    and glide_licensed
                    and pre_syms[1] in DEFAULT_MEDIAL_GLIDES
                    and pre_syms[0] not in DEFAULT_MEDIAL_GLIDES
                    and pre_syms[0] not in LARYNGEAL_SYMBOLS
                    and sonority_rank(pre_syms[0]) <= 5
                ):
                    return True
            if len(coda_syms) > grammar.max_coda:
                return True

            if len(pre_syms) == 2:
                if strict_glide_only:
                    if (
                        pre_syms[1] not in DEFAULT_MEDIAL_GLIDES
                        or pre_syms[0] in DEFAULT_MEDIAL_GLIDES
                        or pre_syms[0] in LARYNGEAL_SYMBOLS
                    ):
                        return True
                elif grammar.licensed_onset_classes:
                    r1 = sonority_rank(pre_syms[1])
                    if (
                        r1 == 6
                        and "obstruent_glide" not in grammar.licensed_onset_classes
                        and "medial_glide_only" not in grammar.licensed_onset_classes
                        and "other_rising_cc" not in grammar.licensed_onset_classes
                    ):
                        return True
                    if (
                        r1 == 5
                        and "obstruent_liquid" not in grammar.licensed_onset_classes
                        and "other_rising_cc" not in grammar.licensed_onset_classes
                    ):
                        return True

            if grammar.sonority_sequencing and len(coda_syms) >= 2:
                c_ranks = [sonority_rank(s) for s in coda_syms]
                if not all(c_ranks[i] > c_ranks[i + 1] for i in range(len(c_ranks) - 1)):
                    return True

    return False


def _apply_stem_mutation_to_form(
    form: WordForm,
    *,
    new_form_id: str,
    op_desc: tuple[str, int, str, str],
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    allowed_codas: Collection[str] | None = None,
    checked_tone_categories: Collection[str] = (),
) -> tuple[WordForm, tuple[str, ...], tuple[str, ...]] | None:
    """Apply a stem-relative sporadic mutation descriptor cleanly to a paradigm cell form."""
    op_type, rel_idx, exp_sym_a, arg_b = op_desc
    stem_idxs = _stem_slot_indices(form)
    slots = list(form.slots)
    checked_active = bool(checked_tone_categories) and bool(form.tones)
    safe_fid = sanitize_id_fragment(new_form_id)
    merged_channels = tuple(
        ch for ch in ("diffusion", "sporadic", "fieldwork")
        if ch == "sporadic" or ch in form.noise_channels
    )

    if op_type == "sub":
        if rel_idx < 0 or rel_idx >= len(stem_idxs):
            return None
        abs_idx = stem_idxs[rel_idx]
        old_slot = slots[abs_idx]
        if old_slot.symbol != exp_sym_a:
            return None
        new_sid = f"S_{safe_fid}_sp_{abs_idx}"
        slots[abs_idx] = old_slot.model_copy(update={"slot_id": new_sid, "symbol": arg_b})
        if grammar is not None and find_phonotactic_violations(slots, form.boundaries, grammar):
            return None
        if _breaks_tonal_syllable_licensing(
            form.slots,
            slots,
            form.boundaries,
            grammar,
            allowed_codas=allowed_codas,
            checked_active=checked_active,
        ):
            return None
        new_tones = tuple(
            t.model_copy(update={"docked_nucleus_slot_id": new_sid})
            if t.docked_nucleus_slot_id == old_slot.slot_id
            else t
            for t in form.tones
        )
        new_lex_sid = (
            new_sid
            if form.lexical_stress_slot_id == old_slot.slot_id
            else form.lexical_stress_slot_id
        )
        mutated = WordForm(
            form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
            variety_id=form.variety_id,
            concept_id=form.concept_id,
            cell_id=form.cell_id,
            slots=tuple(slots),
            boundaries=form.boundaries,
            morphs=form.morphs,
            tones=new_tones,
            syllables=(),
            etymon_id=form.etymon_id,
            is_loan=form.is_loan,
            loan_event_id=form.loan_event_id,
            has_noise=True,
            noise_channels=merged_channels,
            lexical_stress_slot_id=new_lex_sid,
            lexical_stress_syllable_index=form.lexical_stress_syllable_index,
        )
        if syllabify_fn is not None:
            mutated = syllabify_fn(mutated)
        elif form.syllables:
            mutated = syllabify_word(mutated, grammar=grammar)
        return mutated, (old_slot.slot_id,), (new_sid,)

    if op_type == "swap":
        if rel_idx < 0 or rel_idx + 1 >= len(stem_idxs):
            return None
        pos = stem_idxs[rel_idx]
        pos2 = stem_idxs[rel_idx + 1]
        if pos2 != pos + 1:
            return None
        s_left = slots[pos]
        s_right = slots[pos + 1]
        if s_left.symbol != exp_sym_a or s_right.symbol != arg_b or s_left.morph_id != s_right.morph_id:
            return None
        new_left_id = f"S_{safe_fid}_meta_{pos}"
        new_right_id = f"S_{safe_fid}_meta_{pos + 1}"
        slots[pos] = s_right.model_copy(update={"slot_id": new_left_id})
        slots[pos + 1] = s_left.model_copy(update={"slot_id": new_right_id})
        if _has_metathesis_phonotactic_violation(slots, form.boundaries, grammar):
            return None
        if _breaks_tonal_syllable_licensing(
            form.slots,
            slots,
            form.boundaries,
            grammar,
            allowed_codas=allowed_codas,
            checked_active=checked_active,
        ):
            return None
        remap = {s_right.slot_id: new_left_id, s_left.slot_id: new_right_id}
        new_tones = tuple(
            t.model_copy(
                update={
                    "docked_nucleus_slot_id": remap.get(
                        t.docked_nucleus_slot_id, t.docked_nucleus_slot_id
                    )
                }
            )
            if t.docked_nucleus_slot_id is not None
            else t
            for t in form.tones
        )
        new_lex_sid = (
            remap.get(form.lexical_stress_slot_id, form.lexical_stress_slot_id)
            if form.lexical_stress_slot_id is not None
            else None
        )
        mutated = WordForm(
            form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
            variety_id=form.variety_id,
            concept_id=form.concept_id,
            cell_id=form.cell_id,
            slots=tuple(slots),
            boundaries=form.boundaries,
            morphs=form.morphs,
            tones=new_tones,
            syllables=(),
            etymon_id=form.etymon_id,
            is_loan=form.is_loan,
            loan_event_id=form.loan_event_id,
            has_noise=True,
            noise_channels=merged_channels,
            lexical_stress_slot_id=new_lex_sid,
            lexical_stress_syllable_index=form.lexical_stress_syllable_index,
        )
        if syllabify_fn is not None:
            mutated = syllabify_fn(mutated)
        elif form.syllables:
            mutated = syllabify_word(mutated, grammar=grammar)
        return mutated, (s_left.slot_id, s_right.slot_id), (new_left_id, new_right_id)

    return None


def _mutate_form_sporadically(
    form: WordForm,
    *,
    new_form_id: str,
    inventory: Sequence[str] | None,
    rng: np.random.Generator,
    kind: Literal["metathesis", "liquid_dissimilation", "auto"] = "auto",
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    allowed_codas: Collection[str] | None = None,
    checked_tone_categories: Collection[str] = (),
) -> tuple[WordForm, str, tuple[str, ...], tuple[str, ...], tuple[str, int, str, str]] | None:
    """Apply sporadic stem dissimilation, distant assimilation, or non-hiatus CC/liquid metathesis.

    Restricts mutations to stem morphs, bans hiatus-creating ``CV <-> VC`` swaps, and
    returns a stem-relative mutation descriptor so all paradigm cells stay 100% coherent.
    """
    slots = list(form.slots)
    if len(slots) < 2:
        return None
    stem_idxs = _stem_slot_indices(form)
    if len(stem_idxs) < 2:
        return None
    stem_idx_set = set(stem_idxs)
    abs_to_rel = {abs_i: rel_i for rel_i, abs_i in enumerate(stem_idxs)}
    orig_hiatus = _count_hiatus_pairs(slots)
    checked_active = bool(checked_tone_categories) and bool(form.tones)
    clean_inv = tuple(
        sorted({canonicalize_bipa_token(s) for s in inventory if is_known_bipa_segment(s)})
    ) if inventory is not None else ()

    def _adds_marked_dissim_feature(src_sym: str, dst_sym: str) -> bool:
        """Forbid ADDING +long, +round/ʷ, +spread_glottis, +constricted_glottis, or palatalization in dissimilation."""
        fv_s = get_feature_vector(src_sym)
        fv_d = get_feature_vector(dst_sym)
        if fv_s["long"] != "+" and fv_d["long"] == "+":
            return True
        if (fv_s["round"] != "+" and fv_d["round"] == "+") or ("ʷ" in dst_sym and "ʷ" not in src_sym):
            return True
        if fv_s["spread_glottis"] != "+" and fv_d["spread_glottis"] == "+":
            return True
        if fv_s["constricted_glottis"] != "+" and fv_d["constricted_glottis"] == "+":
            return True
        if "ʲ" in dst_sym and "ʲ" not in src_sym:
            return True
        if fv_s["back"] != "-" and fv_d["back"] == "-" and fv_d["high"] == "+":
            return True
        return False

    def _is_candidate_licit(cand_slots: Sequence[SegSlot]) -> bool:
        if (
            cand_slots
            and (grammar is None or not grammar.allow_initial_geminates)
            and get_feature_vector(cand_slots[0].symbol)["syllabic"] == "-"
            and get_feature_vector(cand_slots[0].symbol)["long"] == "+"
        ):
            return False
        for i in range(len(cand_slots) - 1):
            a = cand_slots[i].symbol
            b = cand_slots[i + 1].symbol
            if a in LARYNGEAL_SYMBOLS and b in LARYNGEAL_SYMBOLS:
                return False
            if a == b and get_feature_vector(a)["syllabic"] == "-":
                return False
        if _count_hiatus_pairs(cand_slots) > orig_hiatus:
            return False
        if grammar is not None and find_phonotactic_violations(cand_slots, form.boundaries, grammar):
            return False
        if _breaks_tonal_syllable_licensing(
            slots,
            cand_slots,
            form.boundaries,
            grammar,
            allowed_codas=allowed_codas,
            checked_active=checked_active,
        ):
            return False
        return True

    # Candidate 1: Liquid dissimilation (two identical liquids in stem -> dissimilate second).
    liq_cand: tuple[int, str, str] | None = None
    liquid_positions = [
        idx for idx in stem_idxs if matches_feature_bundle(slots[idx].symbol, _LIQUID_BUNDLE)
    ]
    if len(liquid_positions) >= 2:
        by_sym: dict[str, list[int]] = {}
        for pos in liquid_positions:
            by_sym.setdefault(slots[pos].symbol, []).append(pos)
        repeated = [(sym, idxs) for sym, idxs in by_sym.items() if len(idxs) >= 2]
        if repeated:
            sym, idxs = repeated[0]
            alt_liquids = [
                cand
                for cand in (clean_inv if clean_inv else ("l", "r", "ɾ"))
                if cand != sym
                and matches_feature_bundle(cand, _LIQUID_BUNDLE)
                and not _adds_marked_dissim_feature(sym, cand)
            ]
            if not alt_liquids and not clean_inv:
                alt_liquids = [
                    cand
                    for cand in ("l", "r", "ɾ")
                    if cand != sym and not _adds_marked_dissim_feature(sym, cand)
                ]
            for alt_liq in alt_liquids:
                cand_rep = canonicalize_bipa_token(alt_liq)
                trial = list(slots)
                trial[idxs[-1]] = slots[idxs[-1]].model_copy(update={"symbol": cand_rep})
                if _is_candidate_licit(trial):
                    liq_cand = (idxs[-1], sym, cand_rep)
                    break

    # Candidate 2: Distant consonant dissimilation (repeated nasal / stop / sibilant in stem).
    # Iter-6 A2.3: Forbid ADDING +long, +round/ʷ, +spread_glottis, +constricted_glottis, or
    # palatalization onto a segment that lacked that feature; keep reductive dissimilation
    # (Cː..Cː > C..Cː, Cʰ..Cʰ > C..Cʰ, kʷ..kʷ > k..kʷ) and major-place/manner shifts legal.
    dist_dissim_cands: list[tuple[int, str, str]] = []
    if clean_inv:
        for bundle in (_NASAL_BUNDLE, _SIBILANT_BUNDLE, _ORAL_STOP_BUNDLE):
            c_positions = [
                idx for idx in stem_idxs if matches_feature_bundle(slots[idx].symbol, bundle)
            ]
            if len(c_positions) >= 2:
                by_c: dict[str, list[int]] = {}
                for pos in c_positions:
                    by_c.setdefault(slots[pos].symbol, []).append(pos)
                for sym, idxs in by_c.items():
                    if len(idxs) < 2:
                        continue
                    alts = [
                        cand
                        for cand in clean_inv
                        if cand != sym
                        and matches_feature_bundle(cand, bundle)
                        and feature_distance(sym, cand) <= 0.28
                        and not _adds_marked_dissim_feature(sym, cand)
                    ]
                    alts.sort(key=lambda c: (feature_distance(sym, c), c))
                    for alt in alts:
                        matched_pos = False
                        for pos_cand in (idxs[-1], idxs[0]):
                            trial = list(slots)
                            trial[pos_cand] = slots[pos_cand].model_copy(update={"symbol": alt})
                            if _is_candidate_licit(trial):
                                dist_dissim_cands.append((pos_cand, sym, alt))
                                matched_pos = True
                                break
                        if matched_pos:
                            break

    # Candidate 3: Distant consonant assimilation (non-adjacent same-manner consonants harmonize).
    # Forbid spontaneous `long: - -> +` gemination unless assimilating to an already +long trigger.
    dist_assim_cands: list[tuple[int, str, str]] = []
    for bundle in (_NASAL_BUNDLE, _SIBILANT_BUNDLE, _ORAL_STOP_BUNDLE):
        c_positions = [
            idx for idx in stem_idxs if matches_feature_bundle(slots[idx].symbol, bundle)
        ]
        if len(c_positions) >= 2:
            for p_i in range(len(c_positions) - 1):
                i_a = c_positions[p_i]
                i_b = c_positions[p_i + 1]
                if i_b <= i_a + 1:
                    continue
                sym_a = slots[i_a].symbol
                sym_b = slots[i_b].symbol
                if sym_a == sym_b:
                    continue
                if feature_distance(sym_a, sym_b) <= 0.28:
                    # Regressive assimilation: assimilate first to second (or second to first).
                    for target_idx, src_sym, dst_sym, trig_sym in (
                        (i_a, sym_a, sym_b, sym_b),
                        (i_b, sym_b, sym_a, sym_a),
                    ):
                        if clean_inv and dst_sym not in clean_inv:
                            continue
                        if (
                            get_feature_vector(src_sym)["long"] != "+"
                            and get_feature_vector(dst_sym)["long"] == "+"
                            and get_feature_vector(trig_sym)["long"] != "+"
                        ):
                            continue
                        trial = list(slots)
                        trial[target_idx] = slots[target_idx].model_copy(update={"symbol": dst_sym})
                        if _is_candidate_licit(trial):
                            dist_assim_cands.append((target_idx, src_sym, dst_sym))
                            break

    # Candidate 4: Non-hiatus CC or liquid/sonorant metathesis within a single stem morph.
    boundary_after = {b.after_slot_index for b in form.boundaries}
    tier1_meta_positions: list[int] = []
    tier2_meta_positions: list[int] = []
    for idx in stem_idxs:
        if (idx + 1) not in stem_idx_set:
            continue
        if idx in boundary_after or slots[idx].morph_id != slots[idx + 1].morph_id:
            continue
        sym_l = slots[idx].symbol
        sym_r = slots[idx + 1].symbol
        if sym_l == sym_r:
            continue
        trial = list(slots)
        trial[idx], trial[idx + 1] = trial[idx + 1], trial[idx]
        if not _is_candidate_licit(trial):
            continue
        if _has_metathesis_phonotactic_violation(trial, form.boundaries, grammar):
            continue
        fv_l = get_feature_vector(sym_l)
        fv_r = get_feature_vector(sym_r)
        is_cc = fv_l["syllabic"] == "-" and fv_r["syllabic"] == "-"
        has_liq_or_son = (
            matches_feature_bundle(sym_l, _LIQUID_BUNDLE)
            or matches_feature_bundle(sym_r, _LIQUID_BUNDLE)
            or (
                (fv_l["syllabic"] == "+" or fv_r["syllabic"] == "+")
                and (
                    matches_feature_bundle(sym_l, _SONORANT_C_BUNDLE)
                    or matches_feature_bundle(sym_r, _SONORANT_C_BUNDLE)
                )
            )
        )
        if is_cc or has_liq_or_son:
            tier1_meta_positions.append(idx)
        else:
            tier2_meta_positions.append(idx)

    chosen_op: tuple[str, tuple[str, int, str, str]] | None = None
    if kind == "liquid_dissimilation":
        if liq_cand is None:
            return None
        abs_i, old_s, new_s = liq_cand
        chosen_op = ("liquid_dissimilation", ("sub", abs_to_rel[abs_i], old_s, new_s))
    elif kind == "metathesis":
        pool_meta = tier1_meta_positions if tier1_meta_positions else tier2_meta_positions
        if not pool_meta:
            return None
        pos = pool_meta[int(rng.integers(0, len(pool_meta)))]
        chosen_op = (
            "sporadic_metathesis",
            ("swap", abs_to_rel[pos], slots[pos].symbol, slots[pos + 1].symbol),
        )
    else:
        options: list[tuple[float, str, tuple[str, int, str, str]]] = []
        if liq_cand is not None:
            abs_i, old_s, new_s = liq_cand
            options.append((3.0, "liquid_dissimilation", ("sub", abs_to_rel[abs_i], old_s, new_s)))
        if dist_dissim_cands:
            abs_i, old_s, new_s = dist_dissim_cands[int(rng.integers(0, len(dist_dissim_cands)))]
            options.append((1.6, "distant_dissimilation", ("sub", abs_to_rel[abs_i], old_s, new_s)))
        if dist_assim_cands:
            abs_i, old_s, new_s = dist_assim_cands[int(rng.integers(0, len(dist_assim_cands)))]
            options.append((1.6, "distant_assimilation", ("sub", abs_to_rel[abs_i], old_s, new_s)))
        if tier1_meta_positions:
            pos = tier1_meta_positions[int(rng.integers(0, len(tier1_meta_positions)))]
            options.append(
                (
                    1.2,
                    "sporadic_metathesis",
                    ("swap", abs_to_rel[pos], slots[pos].symbol, slots[pos + 1].symbol),
                )
            )
        if not options:
            return None
        w_arr = np.array([opt[0] for opt in options], dtype=np.float64)
        w_arr /= float(np.sum(w_arr))
        pick = options[int(rng.choice(len(options), p=w_arr))]
        chosen_op = (pick[1], pick[2])

    applied_kind, op_desc = chosen_op
    applied = _apply_stem_mutation_to_form(
        form,
        new_form_id=new_form_id,
        op_desc=op_desc,
        grammar=grammar,
        syllabify_fn=syllabify_fn,
        allowed_codas=allowed_codas,
        checked_tone_categories=checked_tone_categories,
    )
    if applied is None:
        return None
    mutated, src_sids, tgt_sids = applied
    return mutated, applied_kind, src_sids, tgt_sids, op_desc


def apply_sporadic_branch_mutation(
    lexemes: Mapping[str, LexemeEntry],
    noise_config: NoiseConfig,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    inventory: Sequence[str] | None = None,
    mutation_rate: float | None = None,
    kind: Literal["metathesis", "liquid_dissimilation", "auto"] = "auto",
    target_concept_ids: Sequence[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    allowed_codas: Collection[str] | None = None,
    checked_tone_categories: Collection[str] = (),
) -> NoiseApplicationResult:
    """Apply rare sporadic branch mutations (metathesis / liquid dissimilation).

    Decoupled from ``leaf_word_noise_rate``: defaults to ``0.25 * lexical_diffusion_exception_rate``
    (or explicit ``mutation_rate`` / ``target_concept_ids``) whenever ``level != STERILE``.
    """
    if noise_config.level is NoiseLevel.STERILE:
        return NoiseApplicationResult(lexemes=dict(lexemes))

    eff_rate = (
        float(mutation_rate)
        if mutation_rate is not None
        else min(0.25, 0.25 * float(noise_config.lexical_diffusion_exception_rate))
    )
    if eff_rate <= 0.0 and target_concept_ids is None:
        return NoiseApplicationResult(lexemes=dict(lexemes))

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_SPORADIC_{safe_branch}_{step_order}"
    target_set = set(target_concept_ids) if target_concept_ids is not None else None

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    kinds_applied: set[str] = set()
    edge_counter = 0

    for cid in sorted(lexemes):
        if target_set is not None and cid not in target_set:
            continue
        if target_set is None and float(rng.random()) >= eff_rate:
            continue

        entry = lexemes[cid]
        old_cit = entry.citation_forms[0]
        new_fid = f"F_{sanitize_id_fragment(old_cit.variety_id)}_{sanitize_id_fragment(cid)}_sp{step_order}"
        res = _mutate_form_sporadically(
            old_cit,
            new_form_id=new_fid,
            inventory=inventory,
            rng=rng,
            kind=kind,
            grammar=grammar,
            syllabify_fn=syllabify_fn,
            allowed_codas=allowed_codas,
            checked_tone_categories=checked_tone_categories,
        )
        if res is None:
            continue
        mutated_form, applied_kind, src_sids, tgt_sids, op_desc = res
        kinds_applied.add(applied_kind)

        new_par = entry.paradigm
        if new_par is not None:
            new_cells: list[ParadigmCell] = []
            for c in new_par.cells:
                if c.cell_id == new_par.citation_cell_id:
                    new_cells.append(c.model_copy(update={"form": mutated_form}))
                else:
                    cell_fid = (
                        f"F_{sanitize_id_fragment(c.form.variety_id)}_"
                        f"{sanitize_id_fragment(cid)}_{sanitize_id_fragment(c.cell_id)}_sp{step_order}"
                    )
                    cell_mut = _apply_stem_mutation_to_form(
                        c.form,
                        new_form_id=cell_fid,
                        op_desc=op_desc,
                        grammar=grammar,
                        syllabify_fn=syllabify_fn,
                        allowed_codas=allowed_codas,
                        checked_tone_categories=checked_tone_categories,
                    )
                    if cell_mut is not None:
                        c_form_mut, c_src, c_tgt = cell_mut
                        new_cells.append(c.model_copy(update={"form": c_form_mut}))
                        edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_NOISE_{edge_counter}",
                                branch_id=branch_id,
                                event_id=event_id,
                                tag=EdgeTag.NOISE,
                                source_form_id=c.form.form_id,
                                target_form_id=c_form_mut.form_id,
                                source_slot_ids=c_src,
                                target_slot_ids=c_tgt,
                                note=f"sporadic:{applied_kind}:cell={c.cell_id}",
                            )
                        )
                        edge_counter += 1
                    else:
                        new_cells.append(c)
            new_par = new_par.model_copy(update={"cells": tuple(new_cells)})

        updated[cid] = entry.model_copy(
            update={
                "citation_forms": (mutated_form,) + entry.citation_forms[1:],
                "paradigm": new_par,
            }
        )
        affected_concepts.append(cid)
        affected_forms.append(mutated_form.form_id)
        edges.append(
            DerivationEdge(
                edge_id=f"E_{safe_branch}_{step_order}_NOISE_{edge_counter}",
                branch_id=branch_id,
                event_id=event_id,
                tag=EdgeTag.NOISE,
                source_form_id=old_cit.form_id,
                target_form_id=mutated_form.form_id,
                source_slot_ids=src_sids,
                target_slot_ids=tgt_sids,
                note=f"sporadic:{applied_kind}",
            )
        )
        edge_counter += 1

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="noise",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "noise_channel": "sporadic_branch_mutation",
                    "kinds": ",".join(sorted(kinds_applied)),
                    "affected_count": len(affected_concepts),
                },
            ),
        )

    return NoiseApplicationResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
        affected_form_ids=tuple(affected_forms),
    )


def _coda_slot_ids_for_form(
    form: WordForm,
    *,
    syllabify_fn: SyllabifyFn | None = None,
) -> set[str]:
    """Return slot IDs standing in syllable coda position."""
    if form.syllables:
        syl_form = form
    elif syllabify_fn is not None:
        syl_form = syllabify_fn(form)
    else:
        syl_form = syllabify_word(form)
    out: set[str] = set()
    for syl in syl_form.syllables:
        out.update(syl.coda_slot_ids)
    return out


def _apply_transcription_slip_to_form(
    form: WordForm,
    *,
    new_form_id: str,
    inventory: Sequence[str] | None,
    rng: np.random.Generator,
    noise_level: NoiseLevel | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    allowed_codas: Collection[str] | None = None,
    segment_counts: Mapping[str, int] | None = None,
    tone_domain: ToneDomain | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    checked_tone_categories: Collection[str] = (),
) -> tuple[WordForm, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    """Apply one fieldwork transcription slip (closed-inventory tone slip or single-dim in-inventory Miller-Nicely)."""
    safe_fid = sanitize_id_fragment(new_form_id)
    merged_channels = tuple(
        ch for ch in ("diffusion", "sporadic", "fieldwork")
        if ch == "fieldwork" or ch in form.noise_channels
    )

    # Privative H-only systems (e.g. SYLLABLE_PRIVATIVE {"H": "⁵⁵"}) do not have contour tones;
    # suppress Chao contour pitch-slips (⁵⁵ -> ⁴⁵) and apply segmental slips instead (Iter-4 B5.3 / Iter-7 SP1).
    is_privative_tone = (
        is_true_privative_zero_tone_system(tone_domain, tone_realization_map)
        or tone_domain is ToneDomain.WORD_CULMINATIVE
        or (
            tone_realization_map is not None
            and sum(1 for v in tone_realization_map.values() if str(v).strip()) <= 1
        )
    )

    # Iter-5 RCD.1: Closed-inventory tonal fieldwork slips. Swap strictly to an existing adjacent
    # tone category in tone_realization_map (matching checked D* vs smooth non-D*; skip if < 2
    # compatible categories exist so fieldwork noise NEVER injects an undeclared OOV tone!).
    chao_tone_indices = [idx for idx, t in enumerate(form.tones) if t.surface_chao is not None]
    if (
        not is_privative_tone
        and chao_tone_indices
        and tone_realization_map
        and float(rng.random()) < 0.25
    ):
        t_idx = chao_tone_indices[int(rng.integers(0, len(chao_tone_indices)))]
        old_tone = form.tones[t_idx]
        assert old_tone.surface_chao is not None
        closed_slip = _select_closed_inventory_tone_slip(
            old_tone,
            tone_realization_map,
            rng,
            checked_tone_categories=checked_tone_categories,
        )
        if closed_slip is not None:
            new_cat, new_chao, new_targets = closed_slip
            new_tid = f"T_{safe_fid}_ns_{t_idx}"
            new_tones = list(form.tones)
            new_tones[t_idx] = old_tone.model_copy(
                update={
                    "tone_id": new_tid,
                    "tone_category": new_cat,
                    "surface_chao": new_chao,
                    "targets": new_targets,
                }
            )

            # Update DerivedSyllable.tone_id if syllables exist and no syllabify_fn will rebuild them.
            new_syls = tuple(
                syl.model_copy(update={"tone_id": new_tid}) if syl.tone_id == old_tone.tone_id else syl
                for syl in form.syllables
            )
            noisy_form = form.model_copy(
                update={
                    "form_id": validate_safe_identifier(new_form_id, field_name="form_id"),
                    "tones": tuple(new_tones),
                    "syllables": () if syllabify_fn is not None else new_syls,
                    "has_noise": True,
                    "noise_channels": merged_channels,
                }
            )
            if syllabify_fn is not None:
                noisy_form = syllabify_fn(noisy_form)
            return (
                noisy_form,
                f"tone_slip:{old_tone.surface_chao}->{new_chao}",
                (),
                (),
                (old_tone.tone_id,),
                (new_tid,),
            )

    # Segmental Miller-Nicely perceptual confusion: strictly single-dimension, in-inventory,
    # and licensed in coda position when allowed_codas or checked-tone licensing is active.
    checked_active = bool(checked_tone_categories) and bool(form.tones)
    coda_sids = (
        _coda_slot_ids_for_form(form, syllabify_fn=syllabify_fn)
        if (allowed_codas is not None or checked_active)
        else set()
    )
    eligible_slots: list[tuple[int, Collection[str] | None, list[str]]] = []
    if inventory is not None:
        for idx, sl in enumerate(form.slots):
            is_coda_c = (
                sl.slot_id in coda_sids
                and get_feature_vector(sl.symbol)["syllabic"] == "-"
            )
            slot_allowed = allowed_codas if is_coda_c else None
            neigh = _valid_in_inventory_miller_nicely_neighbors(
                sl.symbol, inventory, allowed_targets=slot_allowed
            )
            if checked_active and is_coda_c and neigh:
                orig_is_checked = _is_checked_coda_segment(sl.symbol)
                neigh = [
                    cand for cand in neigh if _is_checked_coda_segment(cand) == orig_is_checked
                ]
            if neigh:
                eligible_slots.append((idx, slot_allowed, neigh))

    if eligible_slots:
        if segment_counts is not None:
            non_hapax = [
                item
                for item in eligible_slots
                if segment_counts.get(canonicalize_bipa_token(form.slots[item[0]].symbol), 2) >= 2
            ]
            pool_slots = non_hapax or eligible_slots
        else:
            pool_slots = eligible_slots
        slot_idx, _slot_allowed, neigh = pool_slots[int(rng.integers(0, len(pool_slots)))]
        old_slot = form.slots[slot_idx]
        confused_sym = neigh[int(rng.integers(0, len(neigh)))]
    elif inventory is not None:
        # Iter-8 SP-Bug5: Strictly in-inventory leaf fieldwork slips ONLY — disable all OOV
        # `_is_allowed_oov_transcriptional_variant` / curated escapes when inventory is supplied.
        return None
    else:
        slot_idx = int(rng.integers(0, len(form.slots)))
        old_slot = form.slots[slot_idx]
        is_coda_c = (
            old_slot.slot_id in coda_sids
            and get_feature_vector(old_slot.symbol)["syllabic"] == "-"
        )
        confused_sym = sample_miller_nicely_confusion(
            old_slot.symbol,
            rng,
            inventory=None,
            noise_level=noise_level,
            allowed_targets=(allowed_codas if is_coda_c else None),
        )
        if confused_sym == old_slot.symbol:
            return None
        if (
            checked_active
            and is_coda_c
            and _is_checked_coda_segment(confused_sym)
            != _is_checked_coda_segment(old_slot.symbol)
        ):
            return None
    new_sid = f"S_{safe_fid}_ns_{slot_idx}"

    new_slots = list(form.slots)
    new_slots[slot_idx] = old_slot.model_copy(update={"slot_id": new_sid, "symbol": confused_sym})
    new_tones = tuple(
        t.model_copy(update={"docked_nucleus_slot_id": new_sid})
        if t.docked_nucleus_slot_id == old_slot.slot_id
        else t
        for t in form.tones
    )

    new_lex_sid = (
        new_sid
        if form.lexical_stress_slot_id == old_slot.slot_id
        else form.lexical_stress_slot_id
    )
    noisy_form = form.model_copy(
        update={
            "form_id": validate_safe_identifier(new_form_id, field_name="form_id"),
            "slots": tuple(new_slots),
            "tones": new_tones,
            "syllables": (),
            "has_noise": True,
            "noise_channels": merged_channels,
            "lexical_stress_slot_id": new_lex_sid,
        }
    )
    if syllabify_fn is not None:
        noisy_form = syllabify_fn(noisy_form)
    return (
        noisy_form,
        f"miller_nicely:{old_slot.symbol}->{confused_sym}",
        (old_slot.slot_id,),
        (new_sid,),
        (),
        (),
    )


def apply_leaf_transcription_noise(
    leaf_lexemes: Mapping[str, LexemeEntry],
    noise_config: NoiseConfig,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    inventory: Sequence[str] | None = None,
    respect_existing_noise: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
    slip_non_citation_paradigm_cells: bool = False,
    allowed_codas: Collection[str] | None = None,
    tone_domain: ToneDomain | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    checked_tone_categories: Collection[str] = (),
) -> NoiseApplicationResult:
    """Apply leaf-only fieldwork transcription noise calibrated to ``transcription_slip_rate``.

    Under ``NoiseLevel.STERILE`` (or ``transcription_slip_rate <= 0.0``), returns the input
    lexicon untouched with zero edges and zero events. Counts ONLY existing ``"fieldwork"``
    transcription slips toward ``transcription_slip_rate`` (never starved by historical
    ``"diffusion"`` or ``"sporadic"`` flags!), guaranteeing every leaf gets its calibrated
    fieldwork slip rate (~1.0% ``light_default``, ~3.5% ``fieldwork_noisy``).

    Maintains the strict invariant ``citation_forms[0] ≡ paradigm.cells[citation_cell_id]``
    whenever a citation form receives a slip. When ``slip_non_citation_paradigm_cells=True``
    (e.g. ``config.morphology.export_paradigms``), also applies independent fieldwork slips
    at ``transcription_slip_rate`` to non-citation paradigm cells.
    """
    slip_rate = float(noise_config.transcription_slip_rate)
    leaf_rate = float(noise_config.leaf_word_noise_rate)
    if noise_config.level is NoiseLevel.STERILE or slip_rate <= 0.0:
        return NoiseApplicationResult(lexemes=dict(leaf_lexemes))

    all_forms_count = sum(len(ent.citation_forms) for ent in leaf_lexemes.values())
    if all_forms_count == 0:
        return NoiseApplicationResult(lexemes=dict(leaf_lexemes))

    effective_target = min(1.0, slip_rate)

    if respect_existing_noise:
        already_fieldwork = sum(
            1
            for ent in leaf_lexemes.values()
            for f in ent.citation_forms
            if "fieldwork" in f.noise_channels
        )
        already_rate = already_fieldwork / float(all_forms_count)
        if already_rate >= effective_target and not slip_non_citation_paradigm_cells:
            return NoiseApplicationResult(lexemes=dict(leaf_lexemes))
        p_slip = (
            0.0
            if already_rate >= effective_target
            else min(1.0, (effective_target - already_rate) / max(1e-9, 1.0 - already_rate))
        )
    else:
        p_slip = effective_target

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_LEAFNOISE_{safe_branch}_{step_order}"

    # Pre-count leaf segment attestations so fieldwork slips avoid erasing sole hapax segments.
    leaf_seg_counts: Counter[str] = Counter()
    for ent_c in leaf_lexemes.values():
        for cf_c in ent_c.citation_forms:
            for sl_c in cf_c.slots:
                leaf_seg_counts[canonicalize_bipa_token(sl_c.symbol)] += 1
        if ent_c.paradigm is not None:
            for pc_c in ent_c.paradigm.cells:
                if pc_c.cell_id != ent_c.paradigm.citation_cell_id:
                    for sl_c in pc_c.form.slots:
                        leaf_seg_counts[canonicalize_bipa_token(sl_c.symbol)] += 1

    updated: dict[str, LexemeEntry] = dict(leaf_lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    edge_counter = 0

    for cid in sorted(leaf_lexemes):
        entry = leaf_lexemes[cid]
        new_cit_forms: list[WordForm] = []
        changed_citation = False
        changed_non_cit_cell = False

        for f_idx, form in enumerate(entry.citation_forms):
            if respect_existing_noise and "fieldwork" in form.noise_channels:
                new_cit_forms.append(form)
                continue
            if p_slip <= 0.0 or float(rng.random()) >= p_slip:
                new_cit_forms.append(form)
                continue

            new_fid = f"F_{sanitize_id_fragment(form.variety_id)}_{sanitize_id_fragment(cid)}_ln{step_order}_{f_idx}"
            slip_res = _apply_transcription_slip_to_form(
                form,
                new_form_id=new_fid,
                inventory=inventory,
                rng=rng,
                noise_level=noise_config.level,
                syllabify_fn=syllabify_fn,
                allowed_codas=allowed_codas,
                segment_counts=leaf_seg_counts,
                tone_domain=tone_domain,
                tone_realization_map=tone_realization_map,
                checked_tone_categories=checked_tone_categories,
            )
            if slip_res is None:
                new_cit_forms.append(form)
                continue
            noisy_form, slip_note, src_sids, tgt_sids, src_tids, tgt_tids = slip_res
            new_cit_forms.append(noisy_form)
            changed_citation = True
            affected_forms.append(noisy_form.form_id)
            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_LEAFNOISE_{edge_counter}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.NOISE,
                    source_form_id=form.form_id,
                    target_form_id=noisy_form.form_id,
                    source_slot_ids=src_sids,
                    target_slot_ids=tgt_sids,
                    source_tone_ids=src_tids,
                    target_tone_ids=tgt_tids,
                    note=f"leaf_transcription:{slip_note}",
                )
            )
            edge_counter += 1

        new_par = entry.paradigm
        if new_par is not None:
            primary_form = new_cit_forms[0]
            rebuilt_cells: list[ParadigmCell] = []
            for c in new_par.cells:
                if c.cell_id == new_par.citation_cell_id:
                    if changed_citation:
                        synced_cit = (
                            primary_form
                            if primary_form.cell_id == c.cell_id
                            else primary_form.model_copy(update={"cell_id": c.cell_id})
                        )
                        if primary_form.cell_id != c.cell_id:
                            new_cit_forms[0] = synced_cit
                        rebuilt_cells.append(c.model_copy(update={"form": synced_cit}))
                    else:
                        rebuilt_cells.append(c)
                elif slip_non_citation_paradigm_cells:
                    if respect_existing_noise and "fieldwork" in c.form.noise_channels:
                        rebuilt_cells.append(c)
                    elif float(rng.random()) < effective_target:
                        cell_fid = (
                            f"F_{sanitize_id_fragment(c.form.variety_id)}_"
                            f"{sanitize_id_fragment(cid)}_{sanitize_id_fragment(c.cell_id)}_ln{step_order}"
                        )
                        cell_slip_res = _apply_transcription_slip_to_form(
                            c.form,
                            new_form_id=cell_fid,
                            inventory=inventory,
                            rng=rng,
                            noise_level=noise_config.level,
                            syllabify_fn=syllabify_fn,
                            allowed_codas=allowed_codas,
                            segment_counts=leaf_seg_counts,
                            tone_domain=tone_domain,
                            tone_realization_map=tone_realization_map,
                            checked_tone_categories=checked_tone_categories,
                        )
                        if cell_slip_res is None:
                            rebuilt_cells.append(c)
                            continue
                        (
                            noisy_cell_form,
                            cell_slip_note,
                            c_src_sids,
                            c_tgt_sids,
                            c_src_tids,
                            c_tgt_tids,
                        ) = cell_slip_res
                        rebuilt_cells.append(c.model_copy(update={"form": noisy_cell_form}))
                        changed_non_cit_cell = True
                        affected_forms.append(noisy_cell_form.form_id)
                        edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_LEAFNOISE_{edge_counter}",
                                branch_id=branch_id,
                                event_id=event_id,
                                tag=EdgeTag.NOISE,
                                source_form_id=c.form.form_id,
                                target_form_id=noisy_cell_form.form_id,
                                source_slot_ids=c_src_sids,
                                target_slot_ids=c_tgt_sids,
                                source_tone_ids=c_src_tids,
                                target_tone_ids=c_tgt_tids,
                                note=f"leaf_transcription:cell={c.cell_id}:{cell_slip_note}",
                            )
                        )
                        edge_counter += 1
                    else:
                        rebuilt_cells.append(c)
                else:
                    rebuilt_cells.append(c)
            if changed_citation or changed_non_cit_cell:
                new_par = new_par.model_copy(update={"cells": tuple(rebuilt_cells)})

        if changed_citation or changed_non_cit_cell:
            updated[cid] = entry.model_copy(
                update={
                    "citation_forms": tuple(new_cit_forms),
                    "paradigm": new_par,
                }
            )
            affected_concepts.append(cid)

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="noise",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "noise_channel": "leaf_fieldwork_transcription",
                    "noise_level": noise_config.level.value,
                    "target_leaf_word_noise_rate": leaf_rate,
                    "transcription_slip_rate": slip_rate,
                    "effective_target_rate": effective_target,
                    "affected_form_count": len(affected_forms),
                },
            ),
        )

    return NoiseApplicationResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
        affected_form_ids=tuple(affected_forms),
    )


__all__ = [
    "NoiseApplicationResult",
    "apply_leaf_transcription_noise",
    "apply_sporadic_branch_mutation",
    "diffusion_uniform_for_lexeme",
    "perturb_chao_tone_slip",
    "sample_miller_nicely_confusion",
    "should_skip_lexeme_diffusion",
    "should_skip_rule_diffusion",
]
