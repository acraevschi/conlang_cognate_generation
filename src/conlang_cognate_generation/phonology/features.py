"""Compositional feature-injective BIPA phoneme and Chao tone substrate.

Provides:
- Canonical Unicode NFC + deterministic combining/spacing-modifier ordering
  (``canonicalize_bipa_token``) and strict CLDF/DSL hygiene validation.
- A 28-feature ternary (``+``, ``-``, ``0``) articulatory system covering
  ~119 base consonants, vowels, glides, affricates, clicks, and implosives
  expanded with compositional modifiers (aspiration, labialization,
  palatalization, velarization, pharyngealization, ejectives, prenasalization,
  length, nasalization, breathy/creaky phonation, voiceless sonorants) into
  a guaranteed 100% feature-injective BIPA closure (~700+ segments).
- Standalone superscript Chao tone tokens (1–3 digits from ``¹²³⁴⁵``) and
  ``H``/``M``/``L`` autosegmental utilities with per-lineage realization tables.
- Weighted articulatory/perceptual distance and natural-class feature-bundle
  matching across built-in standard phonological classes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal
import unicodedata

FeatureValue = Literal["+", "-", "0"]
ToneLevel = Literal["H", "M", "L"]

FEATURE_NAMES: Final[tuple[str, ...]] = (
    "syllabic",
    "consonantal",
    "sonorant",
    "continuant",
    "delayed_release",
    "nasal",
    "lateral",
    "strident",
    "vibrant",
    "voice",
    "spread_glottis",
    "constricted_glottis",
    "breathy",
    "creaky",
    "airstream",
    "long",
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
    "tense",
)

assert len(FEATURE_NAMES) == 28

FEATURE_INDEX: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(FEATURE_NAMES)
}

FEATURE_WEIGHTS: Final[dict[str, float]] = {
    "syllabic": 2.5,
    "consonantal": 2.0,
    "sonorant": 2.0,
    "continuant": 1.4,
    "delayed_release": 1.1,
    "nasal": 1.4,
    "lateral": 1.2,
    "strident": 0.9,
    "vibrant": 1.1,
    "voice": 1.2,
    "spread_glottis": 0.9,
    "constricted_glottis": 1.0,
    "breathy": 0.8,
    "creaky": 0.8,
    "airstream": 1.5,
    "long": 0.6,
    "labial": 1.5,
    "labiodental": 0.7,
    "coronal": 1.5,
    "anterior": 0.8,
    "distributed": 0.7,
    "dorsal": 1.5,
    "pharyngeal": 1.2,
    "high": 1.1,
    "low": 1.1,
    "back": 1.1,
    "round": 0.9,
    "tense": 0.6,
}

_TOTAL_FEATURE_WEIGHT: Final[float] = sum(FEATURE_WEIGHTS.values())

# Forbidden characters for BIPA phoneme tokens (matching cognate-reconstruction DSL + CLDF hygiene).
MORPHOLOGICAL_BOUNDARY_TOKENS: Final[frozenset[str]] = frozenset({"+", "-"})
DSL_RESERVED_CHARS: Final[frozenset[str]] = frozenset(">_#{},$!")
FORBIDDEN_TOKEN_CHARS: Final[frozenset[str]] = (
    DSL_RESERVED_CHARS | frozenset("/Ø∅<>?+-")
)
FORBIDDEN_EXACT_TOKENS: Final[frozenset[str]] = frozenset({"", "Ø", "∅", "<?>", "+", "-"})

# Superscript Chao tone digits (1..5).
CHAO_DIGITS: Final[str] = "¹²³⁴⁵"
CHAO_DIGIT_SET: Final[frozenset[str]] = frozenset(CHAO_DIGITS)
_ALL_CHAO_TONES_TUPLE: Final[tuple[str, ...]] = (
    tuple(CHAO_DIGITS)
    + tuple(d1 + d2 for d1 in CHAO_DIGITS for d2 in CHAO_DIGITS)
    + tuple(d1 + d2 + d3 for d1 in CHAO_DIGITS for d2 in CHAO_DIGITS for d3 in CHAO_DIGITS)
)
_ALL_CHAO_TONES_SET: Final[frozenset[str]] = frozenset(_ALL_CHAO_TONES_TUPLE)
_CHAO_TO_INT: Final[dict[str, int]] = {
    "¹": 1,
    "²": 2,
    "³": 3,
    "⁴": 4,
    "⁵": 5,
}
_INT_TO_CHAO: Final[dict[int, str]] = {v: k for k, v in _CHAO_TO_INT.items()}

# Canonical ordering for combining diacritics and post-base spacing modifiers.
_COMBINING_ORDER: Final[dict[str, int]] = {
    "\u032a": 10,  # COMBINING BRIDGE BELOW (dental ̪)
    "\u0325": 20,  # COMBINING RING BELOW (voiceless ̥)
    "\u030a": 21,  # COMBINING RING ABOVE (voiceless on descenders ̊)
    "\u0324": 30,  # COMBINING DIAERESIS BELOW (breathy ̤)
    "\u0330": 31,  # COMBINING TILDE BELOW (creaky ̰)
    "\u0303": 40,  # COMBINING TILDE (nasalized ̃)
}
_POST_MODIFIER_ORDER: Final[dict[str, int]] = {
    "ʼ": 10,  # ejective
    "ʰ": 20,  # aspiration
    "ʷ": 30,  # labialization
    "ʲ": 40,  # palatalization
    "ˠ": 50,  # velarization
    "ˤ": 60,  # pharyngealization
    "ː": 70,  # length
}
_POST_MODIFIER_SET: Final[frozenset[str]] = frozenset(_POST_MODIFIER_ORDER)
_PRENASAL_PREFIXES: Final[frozenset[str]] = frozenset({"ᵐ", "ⁿ", "ᵑ"})

# Tie-bar forms normalized to tie-bar-free canonical BIPA digraphs.
_TIE_BAR_CANONICAL_DIGRAPHS: Final[frozenset[str]] = frozenset(
    {
        "pf",
        "bv",
        "ts",
        "dz",
        "tʃ",
        "dʒ",
        "tʂ",
        "dʐ",
        "tɕ",
        "dʑ",
        "tɬ",
        "dɮ",
        "kp",
        "gb",
        "ŋm",
    }
)

# Descender sonorants that conventionally take ring-above (U+030A) for voicelessness.
_RING_ABOVE_BASES: Final[frozenset[str]] = frozenset({"ɲ", "ŋ", "j", "g", "ɟ"})

# Default template for all 28 features (most features default to "-" or "0").
_NEUTRAL_FEATURES: Final[dict[str, FeatureValue]] = {
    "syllabic": "-",
    "consonantal": "+",
    "sonorant": "-",
    "continuant": "-",
    "delayed_release": "0",
    "nasal": "-",
    "lateral": "-",
    "strident": "0",
    "vibrant": "0",
    "voice": "-",
    "spread_glottis": "-",
    "constricted_glottis": "-",
    "breathy": "-",
    "creaky": "-",
    "airstream": "0",
    "long": "-",
    "labial": "-",
    "labiodental": "0",
    "coronal": "-",
    "anterior": "0",
    "distributed": "0",
    "dorsal": "-",
    "pharyngeal": "-",
    "high": "0",
    "low": "0",
    "back": "0",
    "round": "-",
    "tense": "0",
}


FeatureTuple = tuple[FeatureValue, ...]


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Immutable 28-feature ternary articulatory vector."""

    values: FeatureTuple

    def __post_init__(self) -> None:
        if len(self.values) != len(FEATURE_NAMES):
            raise ValueError(
                f"FeatureVector requires {len(FEATURE_NAMES)} values, got {len(self.values)}"
            )

    def __getitem__(
        self, feature: str, _idx: dict[str, int] = FEATURE_INDEX
    ) -> FeatureValue:
        return self.values[_idx[feature]]

    def get(
        self, feature: str, _idx: dict[str, int] = FEATURE_INDEX
    ) -> FeatureValue:
        return self.values[_idx[feature]]

    def as_dict(self) -> dict[str, FeatureValue]:
        return {name: self.values[idx] for idx, name in enumerate(FEATURE_NAMES)}

    def with_updates(self, updates: Mapping[str, FeatureValue]) -> FeatureVector:
        vals = list(self.values)
        for key, val in updates.items():
            if key not in FEATURE_INDEX:
                raise KeyError(f"Unknown phonological feature: {key!r}")
            if val not in ("+", "-", "0"):
                raise ValueError(f"Invalid ternary feature value {val!r} for {key!r}")
            vals[FEATURE_INDEX[key]] = val
        return FeatureVector(tuple(vals))

    def matches(
        self,
        bundle: Mapping[str, FeatureValue],
        _idx: dict[str, int] = FEATURE_INDEX,
    ) -> bool:
        vals = self.values
        for key, expected in bundle.items():
            if vals[_idx[key]] != expected:
                return False
        return True

    def active_feature_labels(self) -> tuple[str, ...]:
        """Return signed feature descriptors like ``('+syllabic', '-back')`` for non-zero features."""
        return tuple(
            f"{val}{name}"
            for name, val in zip(FEATURE_NAMES, self.values, strict=True)
            if val != "0"
        )


def _make_fv(**overrides: FeatureValue) -> FeatureVector:
    merged = dict(_NEUTRAL_FEATURES)
    for k, v in overrides.items():
        if k not in FEATURE_INDEX:
            raise KeyError(f"Unknown feature {k!r}")
        merged[k] = v
    return FeatureVector(tuple(merged[name] for name in FEATURE_NAMES))


def is_boundary_token(token: str) -> bool:
    """Return True iff ``token`` is a CLDF morphological boundary token (``+`` or ``-``)."""
    return token in MORPHOLOGICAL_BOUNDARY_TOKENS


def is_chao_tone_token(token: str) -> bool:
    """Return True iff ``token`` is a standalone 1–3 digit superscript Chao tone token."""
    return token in _ALL_CHAO_TONES_SET


_CHAO_PARSED_MAP: Final[dict[str, tuple[int, ...]]] = {
    tok: tuple(_CHAO_TO_INT[ch] for ch in tok) for tok in _ALL_CHAO_TONES_TUPLE
}


def parse_chao_tone(token: str) -> tuple[int, ...]:
    """Parse a standalone superscript Chao tone token into integer levels (1..5)."""
    parsed = _CHAO_PARSED_MAP.get(token)
    if parsed is None:
        raise ValueError(
            f"Invalid Chao tone token {token!r}: expected 1–3 superscript digits from {CHAO_DIGITS!r}"
        )
    return parsed


def format_chao_tone(levels: Sequence[int]) -> str:
    """Format 1–3 pitch levels (1..5) into a standalone superscript Chao tone token."""
    if not (1 <= len(levels) <= 3):
        raise ValueError(f"Chao tone requires 1–3 levels, got {len(levels)}")
    chars: list[str] = []
    for lvl in levels:
        if isinstance(lvl, bool) or not isinstance(lvl, int) or lvl not in _INT_TO_CHAO:
            raise ValueError(f"Chao pitch level must be an int in 1..5, got {lvl!r}")
        chars.append(_INT_TO_CHAO[lvl])
    return "".join(chars)


def _generate_all_chao_tones() -> tuple[str, ...]:
    tones: list[str] = []
    for d1 in CHAO_DIGITS:
        tones.append(d1)
    for d1 in CHAO_DIGITS:
        for d2 in CHAO_DIGITS:
            tones.append(d1 + d2)
    for d1 in CHAO_DIGITS:
        for d2 in CHAO_DIGITS:
            for d3 in CHAO_DIGITS:
                tones.append(d1 + d2 + d3)
    return tuple(tones)


ALL_CHAO_TONES: Final[tuple[str, ...]] = _ALL_CHAO_TONES_TUPLE


def chao_tone_distance(tone_a: str, tone_b: str) -> float:
    """Normalized perceptual pitch-contour distance in ``[0.0, 1.0]`` between two Chao tones."""
    la = parse_chao_tone(tone_a)
    lb = parse_chao_tone(tone_b)
    if la == lb:
        return 0.0

    def _sample_three(levels: tuple[int, ...]) -> tuple[float, float, float]:
        if len(levels) == 1:
            v = float(levels[0])
            return (v, v, v)
        if len(levels) == 2:
            return (float(levels[0]), 0.5 * (levels[0] + levels[1]), float(levels[1]))
        return (float(levels[0]), float(levels[1]), float(levels[2]))

    sa = _sample_three(la)
    sb = _sample_three(lb)
    # Height difference across onset, midpoint, offset (max diff per point is 4.0).
    height_diff = sum(abs(x - y) for x, y in zip(sa, sb, strict=True)) / 12.0
    # Slope / contour shape difference (max slope diff is 8.0 across onset->offset).
    slope_a = sa[2] - sa[0]
    slope_b = sb[2] - sb[0]
    slope_diff = abs(slope_a - slope_b) / 8.0
    # Turning point curvature difference for 3-point contours.
    curv_a = (sa[1] - 0.5 * (sa[0] + sa[2]))
    curv_b = (sb[1] - 0.5 * (sb[0] + sb[2]))
    curv_diff = abs(curv_a - curv_b) / 8.0
    return min(1.0, 0.65 * height_diff + 0.25 * slope_diff + 0.10 * curv_diff)


def normalize_tone_targets(
    targets: Sequence[ToneLevel],
    *,
    max_targets: int = 3,
    collapse_adjacent: bool = True,
) -> tuple[ToneLevel, ...]:
    """Normalize an ``H``/``M``/``L`` tone autosegment sequence under a language's TBU cap."""
    if not (1 <= max_targets <= 3):
        raise ValueError(f"max_targets must be in 1..3, got {max_targets}")
    if not targets:
        raise ValueError("Tone autosegment sequence must be non-empty")
    validated: list[ToneLevel] = []
    for item in targets:
        if item not in ("H", "M", "L"):
            raise ValueError(f"Invalid tone autosegment level {item!r}; expected 'H', 'M', or 'L'")
        if collapse_adjacent and validated and validated[-1] == item:
            continue
        validated.append(item)
    if len(validated) > max_targets:
        if max_targets == 1:
            validated = [validated[0]]
        elif max_targets == 2:
            # Preserve contour endpoints (onset and offset) when simplifying 3+ targets to 2.
            validated = [validated[0], validated[-1]]
        else:
            validated = [validated[0], validated[len(validated) // 2], validated[-1]]
        if collapse_adjacent:
            deduped: list[ToneLevel] = []
            for item in validated:
                if not deduped or deduped[-1] != item:
                    deduped.append(item)
            validated = deduped
    return tuple(validated)


def default_chao_realization_table() -> dict[tuple[ToneLevel, ...], str]:
    """Return a canonical baseline mapping from H/M/L autosegments to Chao tone contours."""
    return {
        ("H",): "⁵⁵",
        ("M",): "³³",
        ("L",): "¹¹",
        ("H", "L"): "⁵¹",
        ("H", "M"): "⁵³",
        ("M", "H"): "³⁵",
        ("M", "L"): "³¹",
        ("L", "H"): "¹⁵",
        ("L", "M"): "¹³",
        ("M", "L", "H"): "²¹⁴",
        ("H", "L", "H"): "⁴¹⁴",
        ("L", "H", "L"): "²⁴²",
        ("L", "M", "L"): "¹³¹",
        ("M", "H", "M"): "³⁵³",
        ("H", "M", "H"): "⁵³⁵",
        ("L", "M", "H"): "¹³⁵",
        ("H", "M", "L"): "⁵³¹",
    }


def realize_tone_autosegment(
    targets: Sequence[ToneLevel],
    realization_table: Mapping[tuple[ToneLevel, ...], str] | None = None,
    *,
    max_targets: int = 3,
) -> str:
    """Realize an ``H``/``M``/``L`` autosegment sequence as a standalone Chao tone token."""
    norm = normalize_tone_targets(targets, max_targets=max_targets)
    table = realization_table if realization_table is not None else default_chao_realization_table()
    if norm in table:
        chao = table[norm]
        if not is_chao_tone_token(chao):
            raise ValueError(f"Realization table produced invalid Chao tone {chao!r}")
        if len(chao) > max_targets:
            return chao[0] if max_targets == 1 else chao[:max_targets]
        return chao
    level_map: dict[ToneLevel, int] = {"L": 1, "M": 3, "H": 5}
    if len(norm) == 1:
        lvl = level_map[norm[0]]
        return format_chao_tone((lvl,)) if max_targets == 1 else format_chao_tone((lvl, lvl))
    return format_chao_tone(tuple(level_map[t] for t in norm))


def _canonicalize_combining_cluster(cluster: str) -> str:
    """Sort combining marks within a base-letter cluster into deterministic canonical order."""
    nfd = unicodedata.normalize("NFD", cluster)
    if not nfd:
        return ""
    base = nfd[0]
    marks = list(nfd[1:])
    # Normalize voiceless ring placement for descender sonorants.
    if base in _RING_ABOVE_BASES:
        marks = ["\u030a" if m == "\u0325" else m for m in marks]
    elif base in {"m", "n", "ɳ", "l", "ɭ", "ʎ", "r", "ɾ", "w"}:
        marks = ["\u0325" if m == "\u030a" else m for m in marks]
    # Deduplicate while sorting by explicit linguistic order, then Unicode CCC, then codepoint.
    unique_marks = list(dict.fromkeys(marks))
    unique_marks.sort(
        key=lambda ch: (
            _COMBINING_ORDER.get(ch, 100),
            unicodedata.combining(ch),
            ord(ch),
        )
    )
    return unicodedata.normalize("NFC", base + "".join(unique_marks))


_KNOWN_CANONICAL_SEGMENTS: frozenset[str] = frozenset()


def canonicalize_bipa_token(token: str) -> str:
    """Canonicalize a BIPA segment or Chao tone token to NFC + deterministic modifier order.

    Does not silently repair invalid tokens (call ``validate_bipa_token`` to enforce
    CLDF/DSL hygiene). Normalizes tie-bar affricates/coarticulations (``t͡s`` -> ``ts``),
    orders combining diacritics deterministically, orders post-base spacing modifiers
    (``ʼ ʰ ʷ ʲ ˠ ˤ ː``), and returns Unicode NFC.
    """
    if type(token) is str and token in _KNOWN_CANONICAL_SEGMENTS:
        return token
    if not isinstance(token, str):
        raise TypeError(f"token must be str, got {type(token).__name__}")
    if not token:
        return ""
    if is_chao_tone_token(token):
        return token

    nfc = unicodedata.normalize("NFC", token)
    # Separate optional prenasal prefix.
    prefix = ""
    rest = nfc
    if rest and rest[0] in _PRENASAL_PREFIXES:
        prefix = rest[0]
        rest = rest[1:]

    # Separate trailing spacing modifiers (ʼ ʰ ʷ ʲ ˠ ˤ ː).
    post_mods: list[str] = []
    while rest and rest[-1] in _POST_MODIFIER_SET:
        post_mods.append(rest[-1])
        rest = rest[:-1]
    post_mods = sorted(dict.fromkeys(post_mods), key=lambda ch: _POST_MODIFIER_ORDER[ch])

    # Normalize canonical tie-bar affricates/double articulations (e.g. t͡s -> ts, d͡z̤ -> dz̤, k͡p -> kp).
    if "\u0361" in rest:
        stripped_tie = rest.replace("\u0361", "")
        nfd_no_tie = unicodedata.normalize("NFD", stripped_tie)
        base_letters = "".join(ch for ch in nfd_no_tie if unicodedata.combining(ch) == 0)
        if base_letters in _TIE_BAR_CANONICAL_DIGRAPHS:
            rest = stripped_tie

    # Split remaining base into base-letter + combining-mark clusters and canonicalize each.
    clusters: list[str] = []
    for ch in rest:
        if unicodedata.combining(ch) != 0:
            if clusters:
                clusters[-1] += ch
            else:
                clusters.append(ch)
        else:
            clusters.append(ch)

    canonical_base = "".join(_canonicalize_combining_cluster(c) for c in clusters)
    return unicodedata.normalize("NFC", prefix + canonical_base + "".join(post_mods))


def validate_bipa_token(token: str, *, allow_chao_tone: bool = False) -> str:
    """Validate and canonicalize a BIPA token, raising ``ValueError`` on hygiene violations."""
    if type(token) is str and token in _KNOWN_CANONICAL_SEGMENTS:
        return token
    if not isinstance(token, str):
        raise TypeError(f"BIPA token must be str, got {type(token).__name__}")
    if not token:
        raise ValueError("BIPA token must be non-empty")
    if any(ch.isspace() for ch in token):
        raise ValueError(f"BIPA token {token!r} must not contain whitespace")
    if token in FORBIDDEN_EXACT_TOKENS:
        raise ValueError(f"BIPA token {token!r} is forbidden (boundary, gap, or unknown marker)")

    has_chao = any(ch in CHAO_DIGIT_SET for ch in token)
    if has_chao:
        if is_chao_tone_token(token):
            if allow_chao_tone:
                return token
            raise ValueError(
                f"Token {token!r} is a standalone Chao tone token, not a segmental BIPA phoneme"
            )
        raise ValueError(
            f"BIPA token {token!r} mixes segmental characters with Chao tone digits; "
            "Chao tones must be emitted as standalone tokens"
        )

    bad = sorted({ch for ch in token if ch in FORBIDDEN_TOKEN_CHARS})
    if bad:
        raise ValueError(
            f"BIPA token {token!r} contains forbidden/DSL reserved character(s) {bad}"
        )

    return canonicalize_bipa_token(token)


def is_valid_bipa_token(token: str, *, allow_chao_tone: bool = False) -> bool:
    """Return True iff ``token`` passes strict BIPA hygiene validation."""
    try:
        validate_bipa_token(token, allow_chao_tone=allow_chao_tone)
        return True
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Base Phoneme Inventory (~119 base segments across consonants, clicks,
# implosives, affricates, liquids, glides, and all 28 cardinal/IPA vowels)
# ---------------------------------------------------------------------------

def _build_base_phonemes() -> dict[str, FeatureVector]:
    base: dict[str, FeatureVector] = {}

    def add(sym: str, **kw: FeatureValue) -> None:
        canon = canonicalize_bipa_token(sym)
        if canon in base:
            raise AssertionError(f"Duplicate base phoneme definition: {canon!r}")
        base[canon] = _make_fv(**kw)

    # ---- Plosives (17) ----
    # Bilabial
    add("p", delayed_release="-", strident="-", voice="-", labial="+", labiodental="-")
    add("b", delayed_release="-", strident="-", voice="+", labial="+", labiodental="-")
    # Dental
    add("t̪", delayed_release="-", strident="-", voice="-", coronal="+", anterior="+", distributed="+")
    add("d̪", delayed_release="-", strident="-", voice="+", coronal="+", anterior="+", distributed="+")
    # Alveolar
    add("t", delayed_release="-", strident="-", voice="-", coronal="+", anterior="+", distributed="-")
    add("d", delayed_release="-", strident="-", voice="+", coronal="+", anterior="+", distributed="-")
    # Retroflex
    add("ʈ", delayed_release="-", strident="-", voice="-", coronal="+", anterior="-", distributed="-")
    add("ɖ", delayed_release="-", strident="-", voice="+", coronal="+", anterior="-", distributed="-")
    # Palatal
    add("c", delayed_release="-", strident="-", voice="-", dorsal="+", high="+", low="-", back="-")
    add("ɟ", delayed_release="-", strident="-", voice="+", dorsal="+", high="+", low="-", back="-")
    # Velar
    add("k", delayed_release="-", strident="-", voice="-", dorsal="+", high="+", low="-", back="+")
    add("g", delayed_release="-", strident="-", voice="+", dorsal="+", high="+", low="-", back="+")
    # Labiovelar
    add("kp", delayed_release="-", strident="-", voice="-", labial="+", labiodental="-", dorsal="+", high="+", low="-", back="+")
    add("gb", delayed_release="-", strident="-", voice="+", labial="+", labiodental="-", dorsal="+", high="+", low="-", back="+")
    # Uvular
    add("q", delayed_release="-", strident="-", voice="-", dorsal="+", high="-", low="-", back="+")
    add("ɢ", delayed_release="-", strident="-", voice="+", dorsal="+", high="-", low="-", back="+")
    # Glottal
    add("ʔ", consonantal="-", delayed_release="-", strident="-", voice="-", constricted_glottis="+")

    # ---- Implosives (6) ----
    add("ɓ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", labial="+", labiodental="-")
    add("ɗ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", coronal="+", anterior="+", distributed="-")
    add("ᶑ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", coronal="+", anterior="-", distributed="-")
    add("ʄ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", dorsal="+", high="+", low="-", back="-")
    add("ɠ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", dorsal="+", high="+", low="-", back="+")
    add("ʛ", delayed_release="-", strident="-", voice="+", constricted_glottis="+", airstream="+", dorsal="+", high="-", low="-", back="+")

    # ---- Clicks (5) ----
    add("ʘ", delayed_release="-", strident="-", voice="-", airstream="-", labial="+", labiodental="-")
    add("ǀ", delayed_release="-", strident="-", voice="-", airstream="-", coronal="+", anterior="+", distributed="+")
    add("ǃ", delayed_release="-", strident="-", voice="-", airstream="-", coronal="+", anterior="-", distributed="-")
    add("ǂ", delayed_release="-", strident="-", voice="-", airstream="-", dorsal="+", high="+", low="-", back="-")
    add("ǁ", delayed_release="-", strident="-", voice="-", airstream="-", lateral="+", coronal="+", anterior="+", distributed="-")

    # ---- Nasals (8) ----
    add("m", sonorant="+", nasal="+", voice="+", labial="+", labiodental="-")
    add("ɱ", sonorant="+", nasal="+", voice="+", labial="+", labiodental="+")
    add("n", sonorant="+", nasal="+", voice="+", coronal="+", anterior="+", distributed="-")
    add("ɳ", sonorant="+", nasal="+", voice="+", coronal="+", anterior="-", distributed="-")
    add("ɲ", sonorant="+", nasal="+", voice="+", dorsal="+", high="+", low="-", back="-")
    add("ŋ", sonorant="+", nasal="+", voice="+", dorsal="+", high="+", low="-", back="+")
    add("ŋm", sonorant="+", nasal="+", voice="+", labial="+", labiodental="-", dorsal="+", high="+", low="-", back="+")
    add("ɴ", sonorant="+", nasal="+", voice="+", dorsal="+", high="-", low="-", back="+")

    # ---- Fricatives (26, including lateral fricatives) ----
    # Bilabial & Labiodental
    add("ɸ", continuant="+", strident="-", voice="-", labial="+", labiodental="-")
    add("β", continuant="+", strident="-", voice="+", labial="+", labiodental="-")
    add("f", continuant="+", strident="+", voice="-", labial="+", labiodental="+")
    add("v", continuant="+", strident="+", voice="+", labial="+", labiodental="+")
    # Dental
    add("θ", continuant="+", strident="-", voice="-", coronal="+", anterior="+", distributed="+")
    add("ð", continuant="+", strident="-", voice="+", coronal="+", anterior="+", distributed="+")
    # Alveolar
    add("s", continuant="+", strident="+", voice="-", coronal="+", anterior="+", distributed="-")
    add("z", continuant="+", strident="+", voice="+", coronal="+", anterior="+", distributed="-")
    # Lateral alveolar fricatives
    add("ɬ", continuant="+", lateral="+", strident="-", voice="-", coronal="+", anterior="+", distributed="-")
    add("ɮ", continuant="+", lateral="+", strident="-", voice="+", coronal="+", anterior="+", distributed="-")
    # Postalveolar
    add("ʃ", continuant="+", strident="+", voice="-", coronal="+", anterior="-", distributed="+")
    add("ʒ", continuant="+", strident="+", voice="+", coronal="+", anterior="-", distributed="+")
    # Retroflex
    add("ʂ", continuant="+", strident="+", voice="-", coronal="+", anterior="-", distributed="-")
    add("ʐ", continuant="+", strident="+", voice="+", coronal="+", anterior="-", distributed="-")
    # Alveolopalatal
    add("ɕ", continuant="+", strident="+", voice="-", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", low="-", back="-")
    add("ʑ", continuant="+", strident="+", voice="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", low="-", back="-")
    # Palatal
    add("ç", continuant="+", strident="-", voice="-", dorsal="+", high="+", low="-", back="-")
    add("ʝ", continuant="+", strident="-", voice="+", dorsal="+", high="+", low="-", back="-")
    # Velar
    add("x", continuant="+", strident="-", voice="-", dorsal="+", high="+", low="-", back="+")
    add("ɣ", continuant="+", strident="-", voice="+", dorsal="+", high="+", low="-", back="+")
    # Uvular
    add("χ", continuant="+", strident="-", voice="-", dorsal="+", high="-", low="-", back="+")
    add("ʁ", continuant="+", strident="-", voice="+", dorsal="+", high="-", low="-", back="+")
    # Pharyngeal
    add("ħ", continuant="+", strident="-", voice="-", pharyngeal="+")
    add("ʕ", continuant="+", strident="-", voice="+", pharyngeal="+")
    # Glottal
    add("h", consonantal="-", continuant="+", strident="-", voice="-", spread_glottis="+")
    add("ɦ", consonantal="-", continuant="+", strident="-", voice="+", spread_glottis="+", breathy="+")

    # ---- Affricates (12) ----
    add("pf", delayed_release="+", strident="+", voice="-", labial="+", labiodental="+")
    add("bv", delayed_release="+", strident="+", voice="+", labial="+", labiodental="+")
    add("ts", delayed_release="+", strident="+", voice="-", coronal="+", anterior="+", distributed="-")
    add("dz", delayed_release="+", strident="+", voice="+", coronal="+", anterior="+", distributed="-")
    add("tʃ", delayed_release="+", strident="+", voice="-", coronal="+", anterior="-", distributed="+")
    add("dʒ", delayed_release="+", strident="+", voice="+", coronal="+", anterior="-", distributed="+")
    add("tʂ", delayed_release="+", strident="+", voice="-", coronal="+", anterior="-", distributed="-")
    add("dʐ", delayed_release="+", strident="+", voice="+", coronal="+", anterior="-", distributed="-")
    add("tɕ", delayed_release="+", strident="+", voice="-", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", low="-", back="-")
    add("dʑ", delayed_release="+", strident="+", voice="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", low="-", back="-")
    add("tɬ", delayed_release="+", lateral="+", strident="-", voice="-", coronal="+", anterior="+", distributed="-")
    add("dɮ", delayed_release="+", lateral="+", strident="-", voice="+", coronal="+", anterior="+", distributed="-")

    # ---- Liquids (10) ----
    add("r", sonorant="+", continuant="+", vibrant="+", voice="+", coronal="+", anterior="+", distributed="-")
    add("ʀ", sonorant="+", continuant="+", vibrant="+", voice="+", dorsal="+", high="-", low="-", back="+")
    add("ʙ", sonorant="+", continuant="+", vibrant="+", voice="+", labial="+", labiodental="-")
    add("ɾ", sonorant="+", continuant="-", vibrant="-", voice="+", coronal="+", anterior="+", distributed="-")
    add("ɽ", sonorant="+", continuant="-", vibrant="-", voice="+", coronal="+", anterior="-", distributed="-")
    add("ɺ", sonorant="+", continuant="-", lateral="+", vibrant="-", voice="+", coronal="+", anterior="+", distributed="-")
    add("l", sonorant="+", continuant="+", lateral="+", voice="+", coronal="+", anterior="+", distributed="-")
    add("ɭ", sonorant="+", continuant="+", lateral="+", voice="+", coronal="+", anterior="-", distributed="-")
    add("ʎ", sonorant="+", continuant="+", lateral="+", voice="+", dorsal="+", high="+", low="-", back="-")
    add("ʟ", sonorant="+", continuant="+", lateral="+", voice="+", dorsal="+", high="+", low="-", back="+")

    # ---- Approximants & Glides (7) ----
    add("ʋ", sonorant="+", continuant="+", voice="+", labial="+", labiodental="+")
    add("ɹ", sonorant="+", continuant="+", voice="+", coronal="+", anterior="+", distributed="-")
    add("ɻ", sonorant="+", continuant="+", voice="+", coronal="+", anterior="-", distributed="-")
    add("j", consonantal="-", sonorant="+", continuant="+", voice="+", dorsal="+", high="+", low="-", back="-", round="-")
    add("ɥ", consonantal="-", sonorant="+", continuant="+", voice="+", labial="+", labiodental="-", dorsal="+", high="+", low="-", back="-", round="+")
    add("ɰ", consonantal="-", sonorant="+", continuant="+", voice="+", dorsal="+", high="+", low="-", back="+", round="-")
    add("w", consonantal="-", sonorant="+", continuant="+", voice="+", labial="+", labiodental="-", dorsal="+", high="+", low="-", back="+", round="+")

    # ---- Vowels (28 cardinal & near-cardinal IPA vowels) ----
    def add_v(
        sym: str,
        *,
        high: FeatureValue,
        low: FeatureValue,
        back: FeatureValue,
        round_: FeatureValue,
        tense: FeatureValue,
    ) -> None:
        add(
            sym,
            syllabic="+",
            consonantal="-",
            sonorant="+",
            continuant="+",
            voice="+",
            dorsal="+",
            high=high,
            low=low,
            back=back,
            round=round_,
            tense=tense,
        )

    # High tense
    add_v("i", high="+", low="-", back="-", round_="-", tense="+")
    add_v("y", high="+", low="-", back="-", round_="+", tense="+")
    add_v("ɨ", high="+", low="-", back="0", round_="-", tense="+")
    add_v("ʉ", high="+", low="-", back="0", round_="+", tense="+")
    add_v("ɯ", high="+", low="-", back="+", round_="-", tense="+")
    add_v("u", high="+", low="-", back="+", round_="+", tense="+")
    # Near-high lax
    add_v("ɪ", high="+", low="-", back="-", round_="-", tense="-")
    add_v("ʏ", high="+", low="-", back="-", round_="+", tense="-")
    add_v("ʊ", high="+", low="-", back="+", round_="+", tense="-")
    # Mid-high tense
    add_v("e", high="-", low="-", back="-", round_="-", tense="+")
    add_v("ø", high="-", low="-", back="-", round_="+", tense="+")
    add_v("ɘ", high="-", low="-", back="0", round_="-", tense="+")
    add_v("ɵ", high="-", low="-", back="0", round_="+", tense="+")
    add_v("ɤ", high="-", low="-", back="+", round_="-", tense="+")
    add_v("o", high="-", low="-", back="+", round_="+", tense="+")
    # Mid neutral
    add_v("ə", high="-", low="-", back="0", round_="-", tense="0")
    # Mid-low lax
    add_v("ɛ", high="-", low="-", back="-", round_="-", tense="-")
    add_v("œ", high="-", low="-", back="-", round_="+", tense="-")
    add_v("ɜ", high="-", low="-", back="0", round_="-", tense="-")
    add_v("ɞ", high="-", low="-", back="0", round_="+", tense="-")
    add_v("ʌ", high="-", low="-", back="+", round_="-", tense="-")
    add_v("ɔ", high="-", low="-", back="+", round_="+", tense="-")
    # Near-low lax
    add_v("æ", high="-", low="+", back="-", round_="-", tense="-")
    add_v("ɐ", high="-", low="+", back="0", round_="-", tense="-")
    # Low
    add_v("a", high="-", low="+", back="0", round_="-", tense="0")
    add_v("ɶ", high="-", low="+", back="-", round_="+", tense="0")
    add_v("ɑ", high="-", low="+", back="+", round_="-", tense="0")
    add_v("ɒ", high="-", low="+", back="+", round_="+", tense="0")

    return base


def _prenasal_prefix_for(fv: FeatureVector) -> str:
    if fv["labial"] == "+":
        return "ᵐ"
    if fv["dorsal"] == "+" and fv["coronal"] != "+":
        return "ᵑ"
    return "ⁿ"


def _build_compositional_inventory(
    base_phonemes: Mapping[str, FeatureVector],
) -> tuple[dict[str, FeatureVector], dict[FeatureTuple, str]]:
    """Expand base phonemes with compositional modifiers and assert 100% injectivity."""
    inventory: dict[str, FeatureVector] = dict(base_phonemes)

    def register(symbol: str, fv: FeatureVector) -> None:
        canon = canonicalize_bipa_token(symbol)
        validate_bipa_token(canon, allow_chao_tone=False)
        existing = inventory.get(canon)
        if existing is not None:
            if existing != fv:
                raise AssertionError(
                    f"Conflicting feature vectors for canonical symbol {canon!r}"
                )
            return
        inventory[canon] = fv

    # 1. Aspirated consonants (ʰ): stops, affricates, clicks, selected fricatives/nasals
    aspiratable_bases = (
        "p", "b", "t̪", "d̪", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "q", "ɢ", "kp", "gb",
        "pf", "ts", "dz", "tʃ", "dʒ", "tʂ", "dʐ", "tɕ", "dʑ", "tɬ",
        "s", "ʃ", "ʂ", "ɕ", "x",
        "ʘ", "ǀ", "ǃ", "ǂ", "ǁ",
    )
    for sym in aspiratable_bases:
        fv = base_phonemes[sym]
        register(sym + "ʰ", fv.with_updates({"spread_glottis": "+"}))

    # 2. Ejective consonants (ʼ): voiceless stops, affricates, voiceless fricatives
    ejective_bases = (
        "p", "t̪", "t", "ʈ", "c", "k", "q",
        "pf", "ts", "tʃ", "tʂ", "tɕ", "tɬ",
        "f", "s", "ɬ", "ʃ", "ʂ", "ɕ", "x", "χ",
    )
    for sym in ejective_bases:
        fv = base_phonemes[sym]
        register(sym + "ʼ", fv.with_updates({"constricted_glottis": "+", "airstream": "+"}))

    # 3. Labialized consonants (ʷ)
    labializable_bases = (
        "p", "b", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "q", "ɢ", "kp", "gb", "ʔ",
        "ɓ", "ɗ", "ɠ",
        "m", "n", "ɲ", "ŋ", "ɴ",
        "ɸ", "β", "f", "v", "s", "z", "ɬ", "ʃ", "ʒ", "ʂ", "ʐ", "ɕ", "ʑ", "x", "ɣ", "χ", "ʁ", "ħ", "ʕ", "h",
        "ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tɬ",
        "r", "ɾ", "l",
        "ʘ", "ǀ", "ǃ", "ǂ", "ǁ",
    )
    for sym in labializable_bases:
        fv = base_phonemes[sym]
        register(sym + "ʷ", fv.with_updates({"round": "+"}))

    # 4. Palatalized consonants (ʲ): non-palatal, non-alveolopalatal consonants
    palatalizable_non_dorsal = (
        "p", "b", "t̪", "d̪", "t", "d", "ʈ", "ɖ",
        "m", "n", "ɳ",
        "ɸ", "β", "f", "v", "θ", "ð", "s", "z", "ɬ", "ɮ", "ʃ", "ʒ",
        "ts", "dz", "tʃ", "dʒ",
        "r", "ɾ", "l", "ɭ",
    )
    for sym in palatalizable_non_dorsal:
        fv = base_phonemes[sym]
        register(sym + "ʲ", fv.with_updates({"high": "+", "back": "-"}))

    # Fronted/palatalized back dorsals (back='0' keeps them distinct from true palatals back='-')
    palatalizable_back_dorsal = ("k", "g", "ŋ", "x", "ɣ", "q", "ɢ", "χ", "ʁ", "kp", "gb")
    for sym in palatalizable_back_dorsal:
        fv = base_phonemes[sym]
        register(sym + "ʲ", fv.with_updates({"back": "0"}))

    # 5. Velarized consonants (ˠ): labials and coronals (non-dorsal bases so back='+' is injective)
    velarizable_bases = (
        "p", "b", "m", "f", "v",
        "t", "d", "n", "s", "z", "l", "r", "ɾ", "ts", "dz",
    )
    for sym in velarizable_bases:
        fv = base_phonemes[sym]
        register(sym + "ˠ", fv.with_updates({"high": "+", "back": "+"}))

    # 6. Pharyngealized / emphatic consonants (ˤ)
    pharyngealizable_bases = (
        "p", "b", "m", "f",
        "t", "d", "t̪", "d̪", "n", "s", "z", "θ", "ð", "ʃ", "l", "r", "ts", "dz",
        "k", "g", "q", "x", "ɣ",
    )
    for sym in pharyngealizable_bases:
        fv = base_phonemes[sym]
        register(sym + "ˤ", fv.with_updates({"pharyngeal": "+"}))

    # 7. Prenasalized obstruents (ᵐ / ⁿ / ᵑ)
    prenasal_bases = (
        "p", "b", "t̪", "d̪", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "q", "ɢ", "kp", "gb",
        "pf", "bv", "ts", "dz", "tʃ", "dʒ", "tʂ", "dʐ", "tɕ", "dʑ", "tɬ", "dɮ",
        "f", "v", "s", "z", "ʃ", "ʒ",
    )
    for sym in prenasal_bases:
        fv = base_phonemes[sym]
        prefix = _prenasal_prefix_for(fv)
        register(prefix + sym, fv.with_updates({"nasal": "+"}))

    # 8. Voiceless sonorants (m̥ n̥ ɲ̊ ŋ̊ l̥ r̥ ɾ̥ w̥ j̊ etc.)
    voiceless_sonorant_bases = ("m", "n", "ɳ", "ɲ", "ŋ", "l", "ɭ", "ʎ", "r", "ɾ", "w", "j")
    for sym in voiceless_sonorant_bases:
        fv = base_phonemes[sym]
        ring = "\u030a" if sym in _RING_ABOVE_BASES else "\u0325"
        register(sym + ring, fv.with_updates({"voice": "-"}))

    # 9. Breathy (̤) & Creaky (̰) consonants and sonorants
    phonation_cons_bases = (
        "b", "d", "ɖ", "ɟ", "g", "dz", "dʒ",
        "m", "n", "ɲ", "ŋ", "l", "r", "w", "j",
    )
    for sym in phonation_cons_bases:
        fv = base_phonemes[sym]
        register(sym + "\u0324", fv.with_updates({"breathy": "+"}))
        register(sym + "\u0330", fv.with_updates({"creaky": "+"}))

    # 10. Vowel modifiers: long (ː), nasalized (̃), breathy (̤), creaky (̰), plus combinations
    vowel_syms = [s for s, fv in base_phonemes.items() if fv["syllabic"] == "+"]
    for v in vowel_syms:
        fv = base_phonemes[v]
        register(v + "ː", fv.with_updates({"long": "+"}))
        register(v + "\u0303", fv.with_updates({"nasal": "+"}))
        register(v + "\u0303ː", fv.with_updates({"nasal": "+", "long": "+"}))
        register(v + "\u0324", fv.with_updates({"breathy": "+"}))
        register(v + "\u0324ː", fv.with_updates({"breathy": "+", "long": "+"}))
        register(v + "\u0330", fv.with_updates({"creaky": "+"}))
        register(v + "\u0330ː", fv.with_updates({"creaky": "+", "long": "+"}))
        register(v + "\u0324\u0303", fv.with_updates({"breathy": "+", "nasal": "+"}))
        register(v + "\u0330\u0303", fv.with_updates({"creaky": "+", "nasal": "+"}))

    # 11. Geminate / long consonants (ː)
    geminable_bases = (
        "p", "b", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "q", "ʔ",
        "m", "n", "ɲ", "ŋ",
        "f", "v", "θ", "ð", "s", "z", "ɬ", "ʃ", "ʒ", "ɕ", "ʑ", "x", "ɣ", "χ", "ħ", "h",
        "ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ",
        "r", "l", "ʎ", "j", "w",
    )
    for sym in geminable_bases:
        fv = base_phonemes[sym]
        register(sym + "ː", fv.with_updates({"long": "+"}))

    # 12. Common typological double-modifier consonant combinations
    # Labialized + aspirated / ejective (kʷʰ, kʷʼ, qʷʰ, qʷʼ, tʷʰ, pʷʰ, etc.)
    for sym in ("p", "t", "k", "q", "ts", "tʃ", "tɕ"):
        fv = base_phonemes[sym]
        register(sym + "ʰʷ", fv.with_updates({"spread_glottis": "+", "round": "+"}))
        register(sym + "ʼʷ", fv.with_updates({"constricted_glottis": "+", "airstream": "+", "round": "+"}))
    # Palatalized + aspirated / ejective
    for sym in ("p", "t", "ts", "tʃ"):
        fv = base_phonemes[sym]
        register(sym + "ʰʲ", fv.with_updates({"spread_glottis": "+", "high": "+", "back": "-"}))
        register(sym + "ʼʲ", fv.with_updates({"constricted_glottis": "+", "airstream": "+", "high": "+", "back": "-"}))
    for sym in ("k", "q"):
        fv = base_phonemes[sym]
        register(sym + "ʰʲ", fv.with_updates({"spread_glottis": "+", "back": "0"}))
        register(sym + "ʼʲ", fv.with_updates({"constricted_glottis": "+", "airstream": "+", "back": "0"}))
    # Prenasalized + labialized / palatalized / aspirated
    for sym in ("b", "d", "g", "dz", "dʒ"):
        fv = base_phonemes[sym]
        pref = _prenasal_prefix_for(fv)
        register(pref + sym + "ʷ", fv.with_updates({"nasal": "+", "round": "+"}))
        if sym in ("b", "d", "dz", "dʒ"):
            register(pref + sym + "ʲ", fv.with_updates({"nasal": "+", "high": "+", "back": "-"}))
        else:
            register(pref + sym + "ʲ", fv.with_updates({"nasal": "+", "back": "0"}))
    for sym in ("p", "t", "k", "ts", "tʃ"):
        fv = base_phonemes[sym]
        pref = _prenasal_prefix_for(fv)
        register(pref + sym + "ʰ", fv.with_updates({"nasal": "+", "spread_glottis": "+"}))
    # Pharyngealized + long (Arabic-style emphatic geminates) & aspirated + long
    for sym in ("t", "d", "s", "z", "l", "r"):
        fv = base_phonemes[sym]
        register(sym + "ˤː", fv.with_updates({"pharyngeal": "+", "long": "+"}))
    for sym in ("p", "t", "k", "ts", "tʃ"):
        fv = base_phonemes[sym]
        register(sym + "ʰː", fv.with_updates({"spread_glottis": "+", "long": "+"}))

    # Enforce 100% mathematical injectivity: distinct canonical symbols => distinct 28-feature tuples!
    reverse_map: dict[FeatureTuple, str] = {}
    collisions: list[tuple[str, str]] = []
    for sym, fv in inventory.items():
        if fv.values in reverse_map:
            collisions.append((reverse_map[fv.values], sym))
        else:
            reverse_map[fv.values] = sym
    if collisions:
        raise AssertionError(
            f"Feature vector injectivity violation ({len(collisions)} collisions): {collisions[:10]}"
        )

    return inventory, reverse_map


BASE_PHONEMES: Final[dict[str, FeatureVector]] = _build_base_phonemes()
BIPA_INVENTORY, _FEATURE_TO_BIPA = _build_compositional_inventory(BASE_PHONEMES)
ALL_BIPA_SEGMENTS: Final[tuple[str, ...]] = tuple(sorted(BIPA_INVENTORY))
_KNOWN_CANONICAL_SEGMENTS = frozenset(BIPA_INVENTORY)


def is_known_bipa_segment(symbol: str) -> bool:
    """Return True iff ``symbol`` (after canonicalization) is in the compositional BIPA closure."""
    if type(symbol) is str and symbol in BIPA_INVENTORY:
        return True
    try:
        canon = canonicalize_bipa_token(symbol)
    except TypeError:
        return False
    return canon in BIPA_INVENTORY


def get_feature_vector(symbol: str) -> FeatureVector:
    """Return the 28-feature ``FeatureVector`` for a canonical BIPA segment."""
    if type(symbol) is str:
        fv = BIPA_INVENTORY.get(symbol)
        if fv is not None:
            return fv
    canon = validate_bipa_token(symbol, allow_chao_tone=False)
    fv = BIPA_INVENTORY.get(canon)
    if fv is None:
        raise KeyError(f"Segment {canon!r} is not in the compositional BIPA inventory")
    return fv


def lookup_by_features(fv: FeatureVector) -> str | None:
    """O(1) exact inverse lookup from a 28-feature vector to its unique canonical BIPA symbol."""
    return _FEATURE_TO_BIPA.get(fv.values)


def feature_vector_distance(fv_a: FeatureVector, fv_b: FeatureVector) -> float:
    """Weighted articulatory/perceptual distance in ``[0.0, 1.0]`` between two feature vectors."""
    if fv_a.values == fv_b.values:
        return 0.0
    total = 0.0
    for name, a, b in zip(FEATURE_NAMES, fv_a.values, fv_b.values, strict=True):
        if a == b:
            continue
        w = FEATURE_WEIGHTS[name]
        if a == "0" or b == "0":
            total += 0.5 * w
        else:
            total += w
    return total / _TOTAL_FEATURE_WEIGHT


def feature_distance(sym_a: str, sym_b: str) -> float:
    """Weighted articulatory/perceptual distance in ``[0.0, 1.0]`` between two BIPA segments."""
    return feature_vector_distance(get_feature_vector(sym_a), get_feature_vector(sym_b))


def token_distance(tok_a: str, tok_b: str) -> float:
    """Normalized distance in ``[0.0, 1.0]`` supporting both BIPA segments and Chao tones."""
    if tok_a == tok_b:
        return 0.0
    a_tone = is_chao_tone_token(tok_a)
    b_tone = is_chao_tone_token(tok_b)
    if a_tone and b_tone:
        return chao_tone_distance(tok_a, tok_b)
    if a_tone != b_tone:
        return 1.0
    if is_boundary_token(tok_a) or is_boundary_token(tok_b):
        return 1.0
    return feature_distance(tok_a, tok_b)


def nearest_bipa_segment(
    target: FeatureVector,
    candidates: Iterable[str] | None = None,
) -> str:
    """Return the canonical BIPA segment in ``candidates`` (or full closure) closest to ``target``."""
    exact = lookup_by_features(target)
    if candidates is None and exact is not None:
        return exact
    pool = ALL_BIPA_SEGMENTS if candidates is None else tuple(
        sorted({canonicalize_bipa_token(c) for c in candidates})
    )
    if not pool:
        raise ValueError("candidates must be non-empty")
    if exact is not None and exact in pool:
        return exact
    best_sym = pool[0]
    best_dist = feature_vector_distance(target, get_feature_vector(best_sym))
    for sym in pool[1:]:
        d = feature_vector_distance(target, get_feature_vector(sym))
        if d < best_dist or (d == best_dist and sym < best_sym):
            best_dist = d
            best_sym = sym
    return best_sym


EXOTIC_SYNTHESIS_BANNED_TARGETS: Final[frozenset[str]] = frozenset(
    {
        "ʙ",
        "ʀ",
        "ʟ",
        "sʰ",
        "zʰ",
        "ʃʰ",
        "ʒʰ",
        "ɕʰ",
        "ʑʰ",
        "ʂʰ",
        "ʐʰ",
        "ɬʰ",
        "ɮʰ",
        "ⁿs",
        "ⁿz",
        "ᵐf",
        "ᵐv",
        "ⁿʃ",
        "ⁿʒ",
        "ᵑx",
        "ᵑɣ",
    }
)


_EXOTIC_SYNTH_CACHE: dict[tuple[str, str], bool] = {}


def is_disallowed_exotic_synthesis(src_symbol: str, dst_symbol: str) -> bool:
    """Return True iff synthesizing ``dst_symbol`` from ``src_symbol`` via generic delta/lift is barred.

    Does NOT ban inherited inventory segments (only de novo synthesis via feature deltas or
    natural-class lifting):
    - Never synthesize clicks (``airstream == '-'``), implosives, or ejectives
      (``airstream == '+'``) from pulmonic (``airstream == '0'``) inputs.
    - Never synthesize exotic trills/velar laterals (``ʙ, ʀ, ʟ``), aspirated fricatives
      (``sʰ, zʰ, ...``), or prenasalized fricatives (``ⁿs, ⁿz, ᵐf, ᵑx, ...``).
    """
    cache_key = (src_symbol, dst_symbol)
    cached = _EXOTIC_SYNTH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    res = _is_disallowed_exotic_synthesis_uncached(src_symbol, dst_symbol)
    if len(_EXOTIC_SYNTH_CACHE) < 32768:
        _EXOTIC_SYNTH_CACHE[cache_key] = res
    return res


def _is_disallowed_exotic_synthesis_uncached(src_symbol: str, dst_symbol: str) -> bool:
    src_can = src_symbol if (type(src_symbol) is str and src_symbol in BIPA_INVENTORY) else canonicalize_bipa_token(src_symbol)
    dst_can = dst_symbol if (type(dst_symbol) is str and dst_symbol in BIPA_INVENTORY) else canonicalize_bipa_token(dst_symbol)
    if src_can == dst_can:
        return False
    if dst_can in EXOTIC_SYNTHESIS_BANNED_TARGETS:
        return True
    fv_s = BIPA_INVENTORY.get(src_can)
    fv_d = BIPA_INVENTORY.get(dst_can)
    if fv_s is None or fv_d is None:
        return False
    # 1. Non-pulmonic airstream guard (clicks / implosives / ejectives) unless source already carries it.
    if fv_d["airstream"] == "-" and fv_s["airstream"] != "-":
        return True
    if fv_d["airstream"] == "+" and fv_s["airstream"] != "+":
        return True
    # 1b. Never convert implosives (+airstream, +voice) into ejectives (+airstream, -voice)
    #     or vice versa (implosive devoicing/loss must yield plain pulmonic stops b/p, d/t, g/k).
    if fv_s["airstream"] == "+" and fv_d["airstream"] == "+" and fv_s["voice"] != fv_d["voice"]:
        return True
    if (
        fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_d["constricted_glottis"] == "+"
        and fv_s["constricted_glottis"] != "+"
    ):
        return True
    # 2. Explicit exotic synthesis denylist + aspirated/prenasalized fricatives & prenasalized aspirates.
    if dst_can in EXOTIC_SYNTHESIS_BANNED_TARGETS:
        return True
    if (
        fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["continuant"] == "+"
    ):
        if fv_d["spread_glottis"] == "+" and fv_s["spread_glottis"] != "+":
            return True
        if fv_d["nasal"] == "+" and fv_s["nasal"] != "+":
            return True
    if (
        fv_d["syllabic"] == "-"
        and fv_d["consonantal"] == "+"
        and fv_d["sonorant"] == "-"
        and fv_d["nasal"] == "+"
        and fv_d["spread_glottis"] == "+"
        and not (fv_s["nasal"] == "+" and fv_s["spread_glottis"] == "+")
    ):
        return True
    return False


def apply_feature_delta(
    symbol: str,
    delta: Mapping[str, FeatureValue],
    *,
    allow_nearest_fallback: bool = False,
    target_inventory: Iterable[str] | None = None,
    allow_exotic_synthesis: bool = False,
) -> str | None:
    """Apply a feature-change bundle to ``symbol`` and return the resulting canonical BIPA symbol.

    Guards against synthesizing non-pulmonics (clicks, implosives, ejectives) from pulmonic
    inputs and exotic outliers (``{ʙ, ʀ, ʟ, sʰ, zʰ, ⁿs, ⁿz, ᵐf, ᵑx}``, aspirated/prenasalized
    fricatives) unless ``allow_exotic_synthesis=True``.
    """
    fv = get_feature_vector(symbol)
    updated = fv.with_updates(delta)
    exact = lookup_by_features(updated)
    if exact is not None:
        if not allow_exotic_synthesis and is_disallowed_exotic_synthesis(symbol, exact):
            return None
        if target_inventory is None:
            return exact
        inv_set = {canonicalize_bipa_token(s) for s in target_inventory}
        if exact in inv_set:
            return exact
    if allow_nearest_fallback:
        if allow_exotic_synthesis:
            return nearest_bipa_segment(updated, candidates=target_inventory)
        base_pool = ALL_BIPA_SEGMENTS if target_inventory is None else tuple(
            sorted({canonicalize_bipa_token(c) for c in target_inventory})
        )
        safe_pool = tuple(
            c for c in base_pool if not is_disallowed_exotic_synthesis(symbol, c)
        )
        if not safe_pool:
            return None
        return nearest_bipa_segment(updated, candidates=safe_pool)
    return None


# ---------------------------------------------------------------------------
# Standard Natural Classes & Feature-Bundle Matching
# ---------------------------------------------------------------------------

STANDARD_NATURAL_CLASSES: Final[dict[str, dict[str, FeatureValue]]] = {
    # Core 19 required classes
    "STOP": {"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-"},
    "FRICATIVE": {"syllabic": "-", "sonorant": "-", "continuant": "+"},
    "AFFRICATE": {"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "+"},
    "NASAL": {"syllabic": "-", "sonorant": "+", "nasal": "+"},
    "LIQUID": {"syllabic": "-", "consonantal": "+", "sonorant": "+", "nasal": "-"},
    "GLIDE": {"syllabic": "-", "consonantal": "-", "sonorant": "+"},
    "VOWEL": {"syllabic": "+"},
    "FRONT_VOWEL": {"syllabic": "+", "back": "-"},
    "BACK_VOWEL": {"syllabic": "+", "back": "+"},
    "HIGH_VOWEL": {"syllabic": "+", "high": "+"},
    "LOW_VOWEL": {"syllabic": "+", "low": "+"},
    "ROUND_VOWEL": {"syllabic": "+", "round": "+"},
    "LABIAL": {"labial": "+"},
    "CORONAL": {"coronal": "+"},
    "DORSAL": {"syllabic": "-", "dorsal": "+"},
    "LARYNGEAL": {"syllabic": "-", "consonantal": "-", "sonorant": "-"},
    "VOICED_OBSTRUENT": {"syllabic": "-", "sonorant": "-", "voice": "+"},
    "VOICELESS_OBSTRUENT": {"syllabic": "-", "sonorant": "-", "voice": "-"},
    "SONORANT": {"sonorant": "+"},
    # Useful auxiliary natural classes for sound-change rules & DSL projections
    "CONSONANT": {"syllabic": "-"},
    "OBSTRUENT": {"syllabic": "-", "sonorant": "-"},
    "VOICED_STOP": {"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-", "voice": "+"},
    "VOICELESS_STOP": {"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-", "voice": "-"},
    "SIBILANT": {"syllabic": "-", "sonorant": "-", "coronal": "+", "strident": "+"},
    "MID_VOWEL": {"syllabic": "+", "high": "-", "low": "-"},
    "CENTRAL_VOWEL": {"syllabic": "+", "back": "0"},
    "LONG_VOWEL": {"syllabic": "+", "long": "+"},
    "NASAL_VOWEL": {"syllabic": "+", "nasal": "+"},
    "ASPIRATED": {"spread_glottis": "+", "consonantal": "+"},
    "EJECTIVE": {"constricted_glottis": "+", "airstream": "+", "voice": "-"},
    "IMPLOSIVE": {"constricted_glottis": "+", "airstream": "+", "voice": "+"},
    "CLICK": {"airstream": "-"},
}


def matches_feature_bundle(symbol: str, bundle: Mapping[str, FeatureValue]) -> bool:
    """Return True iff canonical BIPA ``symbol`` matches all feature constraints in ``bundle``."""
    return get_feature_vector(symbol).matches(bundle)


def members_of_feature_bundle(
    bundle: Mapping[str, FeatureValue],
    inventory: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return sorted canonical BIPA segments matching ``bundle`` within ``inventory`` (or full closure)."""
    pool = ALL_BIPA_SEGMENTS if inventory is None else sorted(
        {canonicalize_bipa_token(s) for s in inventory if not is_chao_tone_token(s) and not is_boundary_token(s)}
    )
    return tuple(sym for sym in pool if sym in BIPA_INVENTORY and BIPA_INVENTORY[sym].matches(bundle))


def members_of_natural_class(
    class_name: str,
    inventory: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return sorted canonical BIPA segments belonging to a standard natural class."""
    bundle = STANDARD_NATURAL_CLASSES.get(class_name)
    if bundle is None:
        raise KeyError(f"Unknown standard natural class {class_name!r}")
    return members_of_feature_bundle(bundle, inventory=inventory)


def natural_classes_for_symbol(
    symbol: str,
    *,
    class_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return sorted standard natural class IDs matched by ``symbol``."""
    fv = get_feature_vector(symbol)
    names = STANDARD_NATURAL_CLASSES.keys() if class_names is None else class_names
    return tuple(sorted(name for name in names if fv.matches(STANDARD_NATURAL_CLASSES[name])))


__all__ = [
    "ALL_BIPA_SEGMENTS",
    "ALL_CHAO_TONES",
    "BASE_PHONEMES",
    "BIPA_INVENTORY",
    "CHAO_DIGITS",
    "CHAO_DIGIT_SET",
    "DSL_RESERVED_CHARS",
    "EXOTIC_SYNTHESIS_BANNED_TARGETS",
    "FEATURE_INDEX",
    "FEATURE_NAMES",
    "FEATURE_WEIGHTS",
    "FORBIDDEN_EXACT_TOKENS",
    "FORBIDDEN_TOKEN_CHARS",
    "MORPHOLOGICAL_BOUNDARY_TOKENS",
    "STANDARD_NATURAL_CLASSES",
    "FeatureTuple",
    "FeatureValue",
    "FeatureVector",
    "ToneLevel",
    "apply_feature_delta",
    "canonicalize_bipa_token",
    "chao_tone_distance",
    "default_chao_realization_table",
    "feature_distance",
    "feature_vector_distance",
    "format_chao_tone",
    "get_feature_vector",
    "is_boundary_token",
    "is_chao_tone_token",
    "is_disallowed_exotic_synthesis",
    "is_known_bipa_segment",
    "is_valid_bipa_token",
    "lookup_by_features",
    "matches_feature_bundle",
    "members_of_feature_bundle",
    "members_of_natural_class",
    "natural_classes_for_symbol",
    "nearest_bipa_segment",
    "normalize_tone_targets",
    "parse_chao_tone",
    "realize_tone_autosegment",
    "token_distance",
    "validate_bipa_token",
]
