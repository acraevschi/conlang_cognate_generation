"""Shared strict frozen Pydantic v2 base model, scalar aliases, and domain enums."""

from __future__ import annotations

from enum import StrEnum
import re
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PosFloat = Annotated[float, Field(gt=0.0)]
NonNegInt = Annotated[int, Field(ge=0)]
PosInt = Annotated[int, Field(gt=0)]

MORPHOLOGICAL_BOUNDARY_TOKENS: Final[frozenset[str]] = frozenset({"+", "-"})

MANIFEST_SCHEMA_VERSION: Final[str] = "synthphylo-manifest-v1"
BLIND_INPUT_SCHEMA_VERSION: Final[str] = "synthphylo-blind-input-v1"
TRUTH_SCHEMA_VERSION_V1: Final[str] = "synthphylo-truth-v1"
TRUTH_SCHEMA_VERSION: Final[str] = "synthphylo-truth-v1.1"
ORACLE_SCHEMA_VERSION: Final[str] = "identifiability-oracle-v1"
PHONEME_CLASSES_SCHEMA_VERSION: Final[str] = "phoneme-classes-v1"

SAFE_IDENTIFIER_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def validate_safe_identifier(value: str, *, field_name: str = "identifier") -> str:
    """Ensure an unprefixed ID contains no whitespace, slashes, colons, or path separators."""
    if not SAFE_IDENTIFIER_RE.match(value):
        raise ValueError(
            f"{field_name} {value!r} must match {SAFE_IDENTIFIER_RE.pattern!r} "
            "(alphanumeric start, only ASCII letters/digits/._-, no colons or slashes)"
        )
    return value


class SynthPhyloModel(BaseModel):
    """Immutable, strict, closed Pydantic v2 base model for all SynthPhylo schemas."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )


class PresetName(StrEnum):
    """Built-in typological and benchmark simulation presets."""

    OPEN = "open"
    STANDARD = "standard"
    ICELANDIC_ISOLATE = "icelandic_isolate"
    TONAL_SINOSPHERE = "tonal_sinosphere"
    FUSIONAL_PARADIGMATIC = "fusional_paradigmatic"
    HIGH_CONTACT_SPRACHBUND = "high_contact_sprachbund"
    GOLDEN_FIXTURE = "golden_fixture"


class ToneRegime(StrEnum):
    """Three-state lineage tonal complexity regime (WALS 13A aligned)."""

    ATONAL = "atonal"
    SIMPLE = "simple"
    COMPLEX = "complex"


class ToneDomain(StrEnum):
    """Prosodic domain governing which syllables carry lexical tone."""

    NONE = "none"
    WORD_CULMINATIVE = "word_culminative"
    WORD_MELODY = "word_melody"
    SYLLABLE_PRIVATIVE = "syllable_privative"
    OMNISYLLABIC_CONTOUR = "omnisyllabic_contour"


class AffixTonePolicy(StrEnum):
    """Policy governing surface tone assignment on grammatical affixes."""

    TONELESS = "toneless"
    STEM_SPREAD = "stem_spread"
    DEFAULT_LOW = "default_low"
    POLAR = "polar"


class SandhiRegime(StrEnum):
    """Deterministic intra-word OCP and directional contour sandhi regime."""

    NONE = "none"
    MEEUSSEN_LEFT = "meeussen_left"
    MEEUSSEN_RIGHT = "meeussen_right"
    RIGHT_DOMINANT = "right_dominant"
    LEFT_DOMINANT = "left_dominant"


class EventKind(StrEnum):
    """Chronological simulation event-ledger categories."""

    SOUND_CHANGE = "sound_change"
    TONOGENESIS = "tonogenesis"
    TONE_DRIFT = "tone_drift"
    TONE_LOSS = "tone_loss"
    MORPHOLOGY = "morphology"
    SEMANTIC_SHIFT = "semantic_shift"
    BORROWING = "borrowing"
    NOISE = "noise"


class MorphologyProfile(StrEnum):
    """Morphological typology controlling paradigm cell counts and fusion dynamics."""

    ISOLATING = "isolating"
    AGGLUTINATIVE = "agglutinative"
    FUSIONAL = "fusional"


class LoanCognacyMode(StrEnum):
    """How horizontal loans are coded in CLDF `CognateTable.Cognateset_ID`."""

    STRATIFIED = "stratified"
    ALWAYS_SEPARATE = "always_separate"
    ALWAYS_LUMPED = "always_lumped"
    FLAGGED_DOUBT = "flagged_doubt"


class NoiseLevel(StrEnum):
    """Leaf/diffusion micro-noise intensity preset."""

    STERILE = "sterile"
    LIGHT_DEFAULT = "light_default"
    FIELDWORK_NOISY = "fieldwork_noisy"


class EvaluationView(StrEnum):
    """Evaluator-matched token projection views published by the identifiability oracle."""

    RAW_TOKENS = "raw_tokens"
    SEGMENTAL_ONLY = "segmental_only"
    BOUNDARY_STRIPPED_RELABEL = "boundary_stripped_relabel"


class EvaluationRegime(StrEnum):
    """Scope of observed descendant/outgroup data exposed to a blind reconstructor."""

    BLIND_SUBTREE_ONLY = "blind_observed__subtree_only"
    BLIND_WITH_OUTGROUPS = "blind_observed__with_outgroups"
    ORACLE_COGNACY = "oracle_cognacy"


class TargetValidity(StrEnum):
    """Target binding validity matching downstream `cognate_reconstruction.schemas.historical`."""

    VALIDATED = "validated_target"
    PROVISIONAL_PROXY = "provisional_proxy"
    UNDERDETERMINED = "underdetermined"


class GoldEvidenceKind(StrEnum):
    """Provenance kind for gold historical forms (verbatim match with downstream)."""

    ATTESTED = "attested"
    RECONSTRUCTED = "reconstructed"
    SYNTHETIC = "synthetic"


class RuleFamily(StrEnum):
    """Eight feature-algebraic diachronic rule families for Dirichlet family propensities."""

    LENITION = "lenition"
    FORTITION = "fortition"
    PALATALIZATION = "palatalization"
    ASSIMILATION = "assimilation"
    VOWEL_SHIFT = "vowel_shift"
    DELETION_EPENTHESIS = "deletion_epenthesis"
    MERGER_SPLIT = "merger_split"
    PROSODY_TONOGENESIS = "prosody_tonogenesis"


class PartOfSpeech(StrEnum):
    """Lexical part-of-speech classes governing paradigm attachment and replacement stability."""

    NOUN = "noun"
    VERB = "verb"
    ADJECTIVE = "adjective"
    FUNCTION = "function"


__all__ = [
    "BLIND_INPUT_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "MORPHOLOGICAL_BOUNDARY_TOKENS",
    "ORACLE_SCHEMA_VERSION",
    "PHONEME_CLASSES_SCHEMA_VERSION",
    "SAFE_IDENTIFIER_RE",
    "TRUTH_SCHEMA_VERSION",
    "TRUTH_SCHEMA_VERSION_V1",
    "AffixTonePolicy",
    "EvaluationRegime",
    "EvaluationView",
    "EventKind",
    "GoldEvidenceKind",
    "LoanCognacyMode",
    "MorphologyProfile",
    "NoiseLevel",
    "NonEmptyStr",
    "NonNegFloat",
    "NonNegInt",
    "PartOfSpeech",
    "PosFloat",
    "PosInt",
    "PresetName",
    "RuleFamily",
    "SandhiRegime",
    "SynthPhyloModel",
    "TargetValidity",
    "ToneDomain",
    "ToneRegime",
    "UnitFloat",
    "validate_safe_identifier",
]
