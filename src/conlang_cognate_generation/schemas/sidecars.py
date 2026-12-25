"""Versioned sidecar schemas: manifest, truth, identifiability oracle, phoneme classes, and JSON Schema export."""

from __future__ import annotations

from enum import StrEnum
import json
from pathlib import Path
import re
from typing import Any, Final, Literal
import unicodedata

from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.phonology.features import (
    FEATURE_NAMES,
    is_boundary_token,
    validate_bipa_token,
)
from conlang_cognate_generation.schemas.common import (
    BLIND_INPUT_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    ORACLE_SCHEMA_VERSION,
    PHONEME_CLASSES_SCHEMA_VERSION,
    TRUTH_SCHEMA_VERSION,
    EvaluationRegime,
    EvaluationView,
    GoldEvidenceKind,
    MorphologyProfile,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosFloat,
    PosInt,
    PresetName,
    RuleFamily,
    SynthPhyloModel,
    TargetValidity,
    ToneDomain,
    ToneRegime,
    UnitFloat,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.word_state import (
    DerivationEdge,
    InflectionalParadigm,
    MorphRole,
)

# ---------------------------------------------------------------------------
# 1. phoneme-classes-v1 (verbatim contract with cognate-reconstruction PhonemeClassFileSpec)
# ---------------------------------------------------------------------------

_CLASS_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Za-z]|_[A-Za-z0-9])[A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$"
)
_FORBIDDEN_MEMBER_CHARS: Final[frozenset[str]] = frozenset(">/_#{},$!")
_GAP_MEMBER_TOKENS: Final[frozenset[str]] = frozenset({"Ø", "∅"})


def _validate_class_id(raw: str) -> str:
    if raw.startswith("$"):
        stripped = raw.lstrip("$")
        suggestion = stripped or "CLASS_ID"
        raise ValueError(
            f"class_id {raw!r} must not include a leading '$'; define class_id "
            f"as {suggestion!r} and reference it as '${suggestion}'"
        )
    if not _CLASS_ID_RE.match(raw):
        raise ValueError(
            f"invalid class_id {raw!r}: must start with an ASCII letter or '_<alnum>' "
            "and use only single internal underscores between alphanumeric characters"
        )
    return raw


def _validate_member_token(raw: str) -> str:
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"phoneme class member token {raw!r} must not contain whitespace")
    if raw in _GAP_MEMBER_TOKENS:
        raise ValueError(
            f"phoneme class member token {raw!r} is a gap marker and cannot belong to a phoneme class"
        )
    bad = sorted({ch for ch in raw if ch in _FORBIDDEN_MEMBER_CHARS})
    if bad:
        raise ValueError(
            f"phoneme class member token {raw!r} contains DSL reserved character(s) {bad}"
        )
    return raw


class PhonemeClassDefinition(SynthPhyloModel):
    """Named phonological class expanded deterministically for `$CLASS_ID`."""

    class_id: NonEmptyStr
    features: tuple[NonEmptyStr, ...] = ()
    members: tuple[NonEmptyStr, ...] = Field(min_length=1)
    scope_node_ids: tuple[NonEmptyStr, ...] = ()
    description: NonEmptyStr | None = None

    @field_validator("class_id", mode="after")
    @classmethod
    def _check_class_id(cls, value: str) -> str:
        return _validate_class_id(value)

    @field_validator("members", mode="after")
    @classmethod
    def _canonicalize_members(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = [_validate_member_token(token) for token in value]
        return tuple(sorted(dict.fromkeys(validated)))

    @field_validator("features", mode="after")
    @classmethod
    def _deduplicate_features(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value))

    @field_validator("scope_node_ids", mode="after")
    @classmethod
    def _canonicalize_scope_node_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(dict.fromkeys(value)))


class PhonemeEntrySpec(SynthPhyloModel):
    """Phoneme-first entry matching `cognate-reconstruction`'s `PhonemeEntrySpec` verbatim."""

    token: NonEmptyStr
    classes: tuple[NonEmptyStr, ...] = ()
    features: tuple[NonEmptyStr, ...] = ()
    scope_node_ids: tuple[NonEmptyStr, ...] = ()

    @field_validator("token", mode="after")
    @classmethod
    def _check_token(cls, value: str) -> str:
        return _validate_member_token(value)

    @field_validator("classes", mode="after")
    @classmethod
    def _check_classes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = [_validate_class_id(cid) for cid in value]
        return tuple(dict.fromkeys(validated))

    @field_validator("features", mode="after")
    @classmethod
    def _deduplicate_features(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value))

    @field_validator("scope_node_ids", mode="after")
    @classmethod
    def _canonicalize_scope_node_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(dict.fromkeys(value)))


class PhonemeClassFile(SynthPhyloModel):
    """Serialized `phoneme-classes-v1` file matching `PhonemeClassFileSpec` verbatim."""

    schema_version: Literal["phoneme-classes-v1"] = PHONEME_CLASSES_SCHEMA_VERSION
    family_id: NonEmptyStr | None = None
    classes: tuple[PhonemeClassDefinition, ...] = ()
    phonemes: tuple[PhonemeEntrySpec, ...] = ()

    @model_validator(mode="after")
    def _check_unique_and_non_conflicting_scopes(self) -> PhonemeClassFile:
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for defn in self.classes:
            key = (defn.class_id, defn.scope_node_ids)
            if key in seen:
                raise ValueError(
                    f"duplicate phoneme class definition for class_id={defn.class_id!r} "
                    f"with scope_node_ids={list(defn.scope_node_ids)}"
                )
            seen.add(key)

        # Validate the fully merged resolved_classes() (including self.phonemes entries)
        # to prevent downstream PhonemeClassRegistry parent-node conflicts when scopes overlap.
        by_class_id: dict[str, list[PhonemeClassDefinition]] = {}
        for defn in self.resolved_classes():
            by_class_id.setdefault(defn.class_id, []).append(defn)

        for class_id, group in by_class_id.items():
            if len(group) <= 1:
                continue
            for idx, first in enumerate(group):
                for second in group[idx + 1 :]:
                    overlaps = (
                        not first.scope_node_ids
                        or not second.scope_node_ids
                        or bool(set(first.scope_node_ids) & set(second.scope_node_ids))
                    )
                    if overlaps and first.members != second.members:
                        raise ValueError(
                            f"conflicting phoneme class definitions for class_id={class_id!r} "
                            "with overlapping scope_node_ids"
                        )
        return self

    def resolved_classes(self) -> tuple[PhonemeClassDefinition, ...]:
        """Merge explicit `classes` with any `phonemes` entries deterministically."""
        grouped_members: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        grouped_features: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        grouped_descriptions: dict[tuple[str, tuple[str, ...]], str | None] = {}

        for defn in self.classes:
            key = (defn.class_id, defn.scope_node_ids)
            grouped_members[key] = list(defn.members)
            grouped_features[key] = list(defn.features)
            grouped_descriptions[key] = defn.description

        for entry in self.phonemes:
            for class_id in entry.classes:
                key = (class_id, entry.scope_node_ids)
                grouped_members.setdefault(key, []).append(entry.token)
                grouped_features.setdefault(key, []).extend(entry.features)
                grouped_descriptions.setdefault(key, None)

        resolved: list[PhonemeClassDefinition] = []
        for class_id, scope_node_ids in sorted(grouped_members):
            resolved.append(
                PhonemeClassDefinition(
                    class_id=class_id,
                    features=tuple(dict.fromkeys(grouped_features[(class_id, scope_node_ids)])),
                    members=tuple(sorted(dict.fromkeys(grouped_members[(class_id, scope_node_ids)]))),
                    scope_node_ids=scope_node_ids,
                    description=grouped_descriptions[(class_id, scope_node_ids)],
                )
            )
        return tuple(resolved)


# ---------------------------------------------------------------------------
# 2. synthphylo-manifest-v1 (`generation_manifest.json`, zero latent-flag leakage)
# ---------------------------------------------------------------------------

class GenerationManifest(SynthPhyloModel):
    """Blind-safe bundle provenance manifest (`generation_manifest.json`).

    Strictly omits latent ground-truth flags (true loan counts, noise settings,
    hidden coordinates, tonogenesis triggers, proto-inventory stats, or rate
    asymmetries) so blind reconstructors can read this file without contamination.
    """

    schema_version: Literal["synthphylo-manifest-v1"] = MANIFEST_SCHEMA_VERSION
    generator_name: Literal["conlang-cognate-generation"] = "conlang-cognate-generation"
    generator_version: NonEmptyStr
    git_sha: str | None = None
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    created_utc: NonEmptyStr
    seed: NonNegInt
    preset: PresetName
    code_license: Literal["Apache-2.0"] = "Apache-2.0"
    priors_license: Literal["CC-BY-NC-SA-4.0"] = "CC-BY-NC-SA-4.0"
    prior_table_sha256: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    held_out_datasets: tuple[NonEmptyStr, ...] = ()
    cldf_files: tuple[NonEmptyStr, ...] = Field(min_length=1)
    has_paradigms_table: bool = False
    has_phoneme_classes: bool = True
    has_workbench_payload: bool = False
    truth_dir: NonEmptyStr | None = "truth"
    oracle_file: NonEmptyStr | None = "identifiability_oracle.json"
    num_leaves: int = Field(ge=2)
    num_concepts: PosInt
    num_forms: PosInt
    blind_mode: bool = True
    dataset_sha256: NonEmptyStr | None = None
    bundle_sha256: NonEmptyStr | None = None
    config_snapshot: SimulationConfig | None = None

    @field_validator("family_id", "dataset_id", mode="after")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        return validate_safe_identifier(value)

    @model_validator(mode="after")
    def _check_dataset_matches_family(self) -> GenerationManifest:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"dataset_id ({self.dataset_id!r}) must equal family_id ({self.family_id!r}) "
                "for deterministic downstream CLDF ID prefixing"
            )
        if self.blind_mode and self.config_snapshot is not None:
            raise ValueError(
                "GenerationManifest cannot carry config_snapshot when blind_mode=True "
                "(config_snapshot exposes latent simulation parameters); set blind_mode=False "
                "to include a config snapshot."
            )
        return self


class BlindSolverManifest(SynthPhyloModel):
    """Zero-leakage solver-facing manifest (`solver_input/blind_manifest.json`).

    Strictly omits ``seed``, ``preset``, ``tree``, ``oracle``, ``config_snapshot``,
    and all simulator metadata.
    """

    schema_version: Literal["synthphylo-blind-input-v1"] = BLIND_INPUT_SCHEMA_VERSION
    dataset_id: NonEmptyStr
    taxon_count: int = Field(ge=2)
    concept_count: PosInt
    form_count: PosInt
    include_paradigms: bool = False
    has_leaf_phoneme_classes: bool = False
    cldf_sha256: NonEmptyStr

    @field_validator("dataset_id", mode="after")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        return validate_safe_identifier(value, field_name="dataset_id")


# ---------------------------------------------------------------------------
# 3. synthphylo-truth-v1.1 (`truth/` sidecar schemas; v1 backward-compatible)
# ---------------------------------------------------------------------------

class MorphemeSliceTruth(SynthPhyloModel):
    """1-based inclusive morpheme slice covering all non-boundary tokens including tones."""

    morph_id: NonEmptyStr
    etymon_id: NonEmptyStr
    role: MorphRole = MorphRole.ROOT
    start_index: PosInt
    end_index: PosInt
    tokens: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_span(self) -> MorphemeSliceTruth:
        if self.end_index < self.start_index:
            raise ValueError(
                f"MorphemeSliceTruth end_index ({self.end_index}) < start_index ({self.start_index})"
            )
        expected_len = self.end_index - self.start_index + 1
        if len(self.tokens) != expected_len:
            raise ValueError(
                f"MorphemeSliceTruth tokens length ({len(self.tokens)}) != span length ({expected_len})"
            )
        return self


class ViewValidityRecord(SynthPhyloModel):
    """Target validity keyed by ``(regime, view)`` with up to ``K_max`` tie alternatives."""

    regime: EvaluationRegime
    view: EvaluationView
    validity: TargetValidity
    note: NonEmptyStr | None = None
    tie_alternatives: tuple[tuple[NonEmptyStr, ...], ...] = ()

    @field_validator("tie_alternatives", mode="after")
    @classmethod
    def _validate_tie_alternatives(
        cls,
        value: tuple[tuple[str, ...], ...],
    ) -> tuple[tuple[str, ...], ...]:
        for alt_idx, alt in enumerate(value):
            if not alt:
                raise ValueError(
                    f"ViewValidityRecord.tie_alternatives[{alt_idx}] must contain at least one non-boundary token"
                )
            has_non_boundary = False
            for tok in alt:
                nfc = unicodedata.normalize("NFC", tok)
                if nfc != tok:
                    raise ValueError(
                        f"ViewValidityRecord.tie_alternatives[{alt_idx}] token {tok!r} is not Unicode NFC-normalized"
                    )
                if tok in {"null", "None", "<?>"}:
                    raise ValueError(
                        f"ViewValidityRecord.tie_alternatives[{alt_idx}] contains forbidden literal {tok!r}"
                    )
                if is_boundary_token(tok):
                    continue
                validate_bipa_token(tok, allow_chao_tone=True)
                has_non_boundary = True
            if not has_non_boundary:
                raise ValueError(
                    f"ViewValidityRecord.tie_alternatives[{alt_idx}] must contain at least one non-boundary token"
                )
        return value


class ProtoFormTruth(SynthPhyloModel):
    """Ground-truth proto-form at an internal tree node with tone-inclusive morpheme slices."""

    form_id: NonEmptyStr
    node_id: NonEmptyStr
    concept_id: NonEmptyStr
    cell_id: NonEmptyStr = "citation"
    tokens: tuple[NonEmptyStr, ...] = Field(min_length=1)
    morpheme_slices: tuple[MorphemeSliceTruth, ...] = Field(min_length=1)
    etymon_id: NonEmptyStr
    gold_evidence_kind: GoldEvidenceKind = GoldEvidenceKind.SYNTHETIC
    validity_by_view: tuple[ViewValidityRecord, ...] = ()
    stressed_syllable_index: NonNegInt | None = None
    stressed_vowel_index: NonNegInt | None = None
    stressed_syllable_indices: tuple[NonNegInt, ...] = ()
    stressed_vowel_indices: tuple[NonNegInt, ...] = ()

    @field_validator("form_id", "node_id", "concept_id", mode="after")
    @classmethod
    def _validate_unprefixed(cls, value: str) -> str:
        return validate_safe_identifier(value)

    @model_validator(mode="after")
    def _validate_slices_and_views(self) -> ProtoFormTruth:
        n_tokens = len(self.tokens)
        covered: set[int] = set()
        seen_morph_ids: set[str] = set()
        prev_end = 0
        for sl in self.morpheme_slices:
            if sl.morph_id in seen_morph_ids:
                raise ValueError(
                    f"ProtoFormTruth.morpheme_slices contains duplicate morph_id {sl.morph_id!r}"
                )
            seen_morph_ids.add(sl.morph_id)
            if sl.start_index <= prev_end:
                raise ValueError(
                    "ProtoFormTruth.morpheme_slices must be strictly ordered and disjoint"
                )
            if sl.end_index > n_tokens:
                raise ValueError(
                    f"Morpheme slice {sl.start_index}:{sl.end_index} exceeds token length {n_tokens}"
                )
            slice_tokens = self.tokens[sl.start_index - 1 : sl.end_index]
            if slice_tokens != sl.tokens:
                raise ValueError(
                    f"Morpheme slice tokens {sl.tokens!r} do not match form tokens {slice_tokens!r}"
                )
            for idx in range(sl.start_index, sl.end_index + 1):
                if is_boundary_token(self.tokens[idx - 1]):
                    raise ValueError(
                        f"Morpheme slice cannot include boundary token {self.tokens[idx - 1]!r} at index {idx}"
                    )
                covered.add(idx)
            prev_end = sl.end_index

        expected_non_boundary = {
            idx
            for idx, tok in enumerate(self.tokens, start=1)
            if not is_boundary_token(tok)
        }
        if covered != expected_non_boundary:
            missing = sorted(expected_non_boundary - covered)
            raise ValueError(
                f"ProtoFormTruth.morpheme_slices must cover every non-boundary token "
                f"(including standalone Chao tones); uncovered 1-based indices: {missing}"
            )

        seen_views: set[tuple[EvaluationRegime, EvaluationView]] = set()
        for rec in self.validity_by_view:
            key = (rec.regime, rec.view)
            if key in seen_views:
                raise ValueError(
                    f"Duplicate validity_by_view entry for regime={rec.regime.value!r}, view={rec.view.value!r}"
                )
            seen_views.add(key)

        if self.stressed_syllable_indices:
            if any(
                a >= b
                for a, b in zip(self.stressed_syllable_indices, self.stressed_syllable_indices[1:])
            ):
                raise ValueError(
                    "ProtoFormTruth.stressed_syllable_indices must be strictly sorted ascending"
                )
            if (
                self.stressed_syllable_index is not None
                and self.stressed_syllable_index not in self.stressed_syllable_indices
            ):
                raise ValueError(
                    f"ProtoFormTruth.stressed_syllable_index {self.stressed_syllable_index} "
                    f"must belong to stressed_syllable_indices {self.stressed_syllable_indices}"
                )
        if self.stressed_vowel_indices:
            if any(
                a >= b
                for a, b in zip(self.stressed_vowel_indices, self.stressed_vowel_indices[1:])
            ):
                raise ValueError(
                    "ProtoFormTruth.stressed_vowel_indices must be strictly sorted ascending"
                )
            if (
                self.stressed_vowel_index is not None
                and self.stressed_vowel_index not in self.stressed_vowel_indices
            ):
                raise ValueError(
                    f"ProtoFormTruth.stressed_vowel_index {self.stressed_vowel_index} "
                    f"must belong to stressed_vowel_indices {self.stressed_vowel_indices}"
                )

        return self


class NodeGeographyTruth(SynthPhyloModel):
    """Internal-only 2D OU coordinates, isolation score, and realized clock multiplier."""

    node_id: NonEmptyStr
    time_from_root_ky: NonNegFloat
    x: float
    y: float
    isolation_score: float
    branch_rate_multiplier: PosFloat
    island_jump: bool = False
    prestige_score: float = 0.0


class ChronologicalRuleTruth(SynthPhyloModel):
    """One chronological sound-change rule with full 10-op fields and `$CLASS_ID`/`{a,b}` DSL projection."""

    rule_id: NonEmptyStr
    branch_id: NonEmptyStr
    step_order: NonNegInt
    time_from_root_ky: NonNegFloat
    rule_family: RuleFamily
    operation: Literal[
        "substitute",
        "delete",
        "epenthesis",
        "coalesce",
        "split",
        "metathesis",
        "compensatory_lengthening",
        "vowel_harmony",
        "tonogenesis_coda",
        "registrogenesis_onset",
    ] = "substitute"
    target_predicate: dict[NonEmptyStr, Literal["+", "-", "0"]]
    feature_delta: dict[NonEmptyStr, Literal["+", "-", "0"]]
    left_context_predicate: dict[NonEmptyStr, Literal["+", "-", "0"]] = Field(default_factory=dict)
    right_context_predicate: dict[NonEmptyStr, Literal["+", "-", "0"]] = Field(default_factory=dict)
    left_context_predicates: tuple[dict[NonEmptyStr, NonEmptyStr], ...] = ()
    right_context_predicates: tuple[dict[NonEmptyStr, NonEmptyStr], ...] = ()
    syllable_position: Literal[
        "any",
        "onset",
        "nucleus",
        "coda",
        "word_initial",
        "word_final",
        "intervocalic",
        "stressed",
        "unstressed",
    ] = "any"
    target_symbols: tuple[NonEmptyStr, ...] = ()
    explicit_mapping: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    second_target_predicate: dict[NonEmptyStr, Literal["+", "-", "0"]] = Field(default_factory=dict)
    second_target_symbols: tuple[NonEmptyStr, ...] = ()
    insert_symbol: NonEmptyStr | None = None
    insert_side: Literal["before", "after"] = "after"
    split_outputs: tuple[NonEmptyStr, NonEmptyStr] | None = None
    harmony_feature: Literal["back", "round", "tense"] | None = None
    harmony_direction: Literal["progressive", "regressive"] = "progressive"
    aspirate_devoiced: bool = False
    allow_nearest_fallback: bool = True
    respect_compound_boundary: bool = True
    enforce_hard_pronounceability: bool = True
    min_domain_slots_after: PosInt = 1
    min_domain_syllables_before: PosInt = 1
    max_domain_slots_before: PosInt | None = None
    description: str | None = None
    dsl_projection: NonEmptyStr
    referenced_class_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_count: NonNegInt = 0
    caused_merger: bool = False
    caused_split: bool = False
    caused_tonogenesis: bool = False
    areal_source_branch_id: NonEmptyStr | None = None
    areal_source_rule_id: NonEmptyStr | None = None
    linkage_group_id: NonEmptyStr | None = None
    linkage_origin_branch_id: NonEmptyStr | None = None

    @field_validator(
        "target_predicate",
        "feature_delta",
        "left_context_predicate",
        "right_context_predicate",
        "second_target_predicate",
        mode="after",
    )
    @classmethod
    def _validate_feature_keys(
        cls,
        value: dict[str, Literal["+", "-", "0"]],
    ) -> dict[str, Literal["+", "-", "0"]]:
        unknown = set(value) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown feature key(s) in ChronologicalRuleTruth: {sorted(unknown)}")
        return value

    @field_validator("left_context_predicates", "right_context_predicates", mode="after")
    @classmethod
    def _validate_multi_slot_predicates(
        cls,
        value: tuple[dict[str, str], ...],
    ) -> tuple[dict[str, str], ...]:
        allowed_keys = set(FEATURE_NAMES) | {"_stressed", "_boundary"}
        for slot_pred in value:
            unknown = set(slot_pred) - allowed_keys
            if unknown:
                raise ValueError(
                    f"Unknown feature/anchor key(s) in multi-slot context predicate: {sorted(unknown)}"
                )
            for k, v in slot_pred.items():
                if k == "_stressed":
                    if v not in ("+", "-"):
                        raise ValueError(f"_stressed anchor value must be '+' or '-', got {v!r}")
                elif k == "_boundary":
                    if v != "#":
                        raise ValueError(f"_boundary anchor value must be '#', got {v!r}")
                elif v not in ("+", "-", "0"):
                    raise ValueError(f"Invalid ternary feature value {v!r} for {k!r}")
        return value


class SimulationEventTruth(SynthPhyloModel):
    """Chronological event-ledger record enabling deterministic counterfactual replay and ablation."""

    event_id: NonEmptyStr
    branch_id: NonEmptyStr
    step_order: NonNegInt
    time_from_root_ky: NonNegFloat
    event_kind: Literal[
        "sound_change",
        "tonogenesis",
        "tone_drift",
        "tone_loss",
        "prosody_shift",
        "morphology",
        "semantic_shift",
        "borrowing",
        "noise",
    ]
    rule_id: NonEmptyStr | None = None
    donor_node_id: NonEmptyStr | None = None
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ProtoLexiconTruthFile(SynthPhyloModel):
    """Serialized `truth/proto_lexicons.json`.

    Notes on inventory and tone sidecar semantics:
    - ``node_inventories`` captures core pre-fieldwork segments attested at ``count >= 2`` across
      ``core_lexicon ∪ paradigm cells`` (whereas ``leaf_phoneme_classes`` is citation-only).
    - ``node_tone_realizations`` preserves the node's full active + latent etymological tone
      category table for event-driven ``ForwardRuleEngine`` replay parity, while
      ``node_attested_tone_categories`` explicitly records the subset of categories surface-attested
      at that node across ``core_lexicon ∪ paradigm cells``.
    """

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    root_node_id: NonEmptyStr
    newick: NonEmptyStr
    node_geographies: tuple[NodeGeographyTruth, ...] = ()
    proto_forms: tuple[ProtoFormTruth, ...] = ()
    node_inventories: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    node_tone_realizations: dict[NonEmptyStr, dict[NonEmptyStr, NonEmptyStr]] = Field(
        default_factory=dict
    )
    node_attested_tone_categories: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    node_tone_regimes: dict[NonEmptyStr, ToneRegime] = Field(default_factory=dict)
    node_tone_domains: dict[NonEmptyStr, ToneDomain] = Field(default_factory=dict)
    node_stress_systems: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    leaf_stress_transcribed: dict[NonEmptyStr, bool] = Field(default_factory=dict)
    node_syllable_grammars: dict[NonEmptyStr, dict[NonEmptyStr, bool | int]] = Field(
        default_factory=dict
    )
    node_tone_constraint_configs: dict[NonEmptyStr, dict[NonEmptyStr, Any]] = Field(
        default_factory=dict
    )
    node_marginal_inventories: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    blind_leaf_id_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    blind_cognateset_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    blind_form_id_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_dataset_matches_family(self) -> ProtoLexiconTruthFile:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"ProtoLexiconTruthFile dataset_id ({self.dataset_id!r}) must equal family_id ({self.family_id!r})"
            )
        return self


class BranchRulesTruthFile(SynthPhyloModel):
    """Serialized `truth/branch_rules.json`."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    rules: tuple[ChronologicalRuleTruth, ...] = ()


class EventsTruthFile(SynthPhyloModel):
    """Serialized `truth/events.json`."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    events: tuple[SimulationEventTruth, ...] = ()


class DerivationTracesTruthFile(SynthPhyloModel):
    """Serialized `truth/derivation_traces.json`."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    edges: tuple[DerivationEdge, ...] = ()


class ParadigmTableTruth(SynthPhyloModel):
    """Serialized `truth/paradigms.json`."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    morphology_profile: MorphologyProfile
    paradigms: tuple[InflectionalParadigm, ...] = ()


class RuleExtensionRecord(SynthPhyloModel):
    """Exact non-skipped extension triples for one ``(branch_id, rule_id)``."""

    branch_id: NonEmptyStr
    rule_id: NonEmptyStr
    step_order: NonNegInt
    operation: NonEmptyStr
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    extension_triples: tuple[tuple[NonEmptyStr, NonEmptyStr, NonEmptyStr], ...] = ()
    citation_affected_concept_ids: tuple[NonEmptyStr, ...] | None = None
    citation_extension_triples: tuple[tuple[NonEmptyStr, NonEmptyStr, NonEmptyStr], ...] | None = None


class RuleExtensionsTruthFile(SynthPhyloModel):
    """Serialized `truth/rule_extensions.json` (Contract 2 with ``cognate-reconstruction``)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    rule_extensions: tuple[RuleExtensionRecord, ...] = ()

    @model_validator(mode="after")
    def _check_dataset_matches_family(self) -> RuleExtensionsTruthFile:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"RuleExtensionsTruthFile dataset_id ({self.dataset_id!r}) must equal "
                f"family_id ({self.family_id!r})"
            )
        return self


class TypologyTailEventRecord(SynthPhyloModel):
    """One documented typological tail-tag transition (e.g. Celtic p-loss, Tahitian k>ʔ)."""

    node_id: NonEmptyStr
    branch_id: NonEmptyStr
    leaf_ids: tuple[NonEmptyStr, ...] = ()
    tag: NonEmptyStr
    rule_ids: tuple[NonEmptyStr, ...] = ()
    pre_count: NonNegInt = 0
    post_count: NonNegInt = 0
    mult: float = Field(default=1.0, ge=0.0, le=1.0)


class TypologyTailEventsTruthFile(SynthPhyloModel):
    """Serialized `truth/typology_tail_events.json` (Iter-4 anti-vanilla-ization telemetry)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"] = TRUTH_SCHEMA_VERSION
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    events: tuple[TypologyTailEventRecord, ...] = ()
    leaf_tail_tags: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    unrecovered_root_phonemes: tuple[NonEmptyStr, ...] = ()
    branch_diagnostics: dict[NonEmptyStr, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_dataset_matches_family(self) -> TypologyTailEventsTruthFile:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"TypologyTailEventsTruthFile dataset_id ({self.dataset_id!r}) must equal "
                f"family_id ({self.family_id!r})"
            )
        return self


# ---------------------------------------------------------------------------
# 4. identifiability-oracle-v1 (`identifiability_oracle.json`)
# ---------------------------------------------------------------------------

class IdentifiabilityFailureMode(StrEnum):
    """Fine-grained theoretical identifiability and ambiguity classifications."""

    IDENTIFIABLE = "identifiable"
    IDENTIFIABLE_UP_TO_RELABEL = "identifiable_up_to_relabel"
    PAN_CLADE_MERGER = "pan_clade_merger"
    PAN_CLADE_DELETION = "pan_clade_deletion"
    SECONDARY_SPLIT_TRIGGER_LOST = "secondary_split_trigger_lost"
    COMPLEMENTARY_GROUPING_AMBIGUITY = "complementary_grouping_ambiguity"
    LEXICAL_ETYMON_TIE = "lexical_etymon_tie"
    PARALLEL_SEMANTIC_SHIFT_HOMOPLASY = "parallel_semantic_shift_homoplasy"
    CRYPTIC_LOAN_MASKING = "cryptic_loan_masking"
    NOISE_CORRUPTION = "noise_corruption"
    UNATTESTED_COGNATE = "unattested_cognate"


class Level0LexicalAssessment(SynthPhyloModel):
    """Level 0 (onomasiological): concept-to-etymon identifiability and latent-pool homoplasy."""

    etymon_identifiable: bool
    num_competing_etymons: NonNegInt
    etymon_tie_probability: UnitFloat
    parallel_semantic_shift_homoplasy: bool = False
    fully_cognate_across_children: bool
    cognate_leaf_fraction: UnitFloat


class LevelISlotReplayResult(SynthPhyloModel):
    """Level I slot-level open-inventory counterfactual replay & ledger split check (Patch P1)."""

    slot_index: NonNegInt
    true_token: NonEmptyStr
    fiber_size: PosInt
    fiber_candidates: tuple[NonEmptyStr, ...] = Field(min_length=1)
    zero_reflex_trigger_count: NonNegInt = 0
    failure_mode: IdentifiabilityFailureMode = IdentifiabilityFailureMode.IDENTIFIABLE
    split_ledger_separable: bool | None = None
    natural_predicate_separable: bool | None = None
    complementary_grouping_ambiguity: bool = False

    @model_validator(mode="after")
    def _validate_true_in_candidates(self) -> LevelISlotReplayResult:
        if self.true_token not in self.fiber_candidates:
            raise ValueError(
                f"LevelISlotReplayResult true_token {self.true_token!r} must be in fiber_candidates"
            )
        return self


class LevelIFormReplayResult(SynthPhyloModel):
    """Level I form-level identifiability conditional on the true regular cascade being known."""

    view: EvaluationView
    regime: EvaluationRegime
    candidate_inventory_size: PosInt
    exact_fiber_size: PosInt
    consistent_tie_upper_bound: UnitFloat
    bayes_tie_expectation: UnitFloat
    slot_results: tuple[LevelISlotReplayResult, ...] = ()
    dominant_failure_modes: tuple[IdentifiabilityFailureMode, ...] = ()
    recommended_validity: TargetValidity
    validity_note: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_unique_slot_indices(self) -> LevelIFormReplayResult:
        slot_indices = [s.slot_index for s in self.slot_results]
        if len(slot_indices) != len(set(slot_indices)):
            raise ValueError("LevelIFormReplayResult.slot_results must have unique slot_index values")
        return self


class LevelIIReferenceResult(SynthPhyloModel):
    """Level II reference reconstructor ceilings: Sankoff, LOO-CTMC posterior, Hoenigswald, naturalness."""

    view: EvaluationView
    regime: EvaluationRegime
    sankoff_exact_match: bool
    sankoff_ned: UnitFloat
    sankoff_predicted_tokens: tuple[NonEmptyStr, ...] = ()
    loo_ctmc_exact_match: bool
    loo_ctmc_ned: UnitFloat
    loo_ctmc_posterior_of_truth: UnitFloat
    loo_ctmc_map_tokens: tuple[NonEmptyStr, ...] = ()
    hoenigswald_split_free_score: UnitFloat | None = None
    directional_naturalness_score: float | None = None
    bcubed_f1: UnitFloat | None = None
    noise_ablation_delta_ned: float | None = None
    loan_ablation_delta_ned: float | None = None


class ParadigmRecoverabilityComparison(SynthPhyloModel):
    """Contrast between citation-only vs. paradigm-assisted proto-form recoverability."""

    citation_only_fiber_size: PosInt
    with_paradigms_fiber_size: PosInt
    citation_only_loo_ctmc_posterior: UnitFloat
    with_paradigms_loo_ctmc_posterior: UnitFloat
    paradigm_resolves_ambiguity: bool


class ConceptNodeOracleRecord(SynthPhyloModel):
    """Complete multi-level oracle assessment for one ``(node_id, concept_id)`` pair."""

    node_id: NonEmptyStr
    concept_id: NonEmptyStr
    level_0: Level0LexicalAssessment
    level_i_by_view: tuple[LevelIFormReplayResult, ...] = ()
    level_ii_by_view: tuple[LevelIIReferenceResult, ...] = ()
    paradigm_comparison: ParadigmRecoverabilityComparison | None = None

    @model_validator(mode="after")
    def _validate_unique_views(self) -> ConceptNodeOracleRecord:
        seen_l1: set[tuple[EvaluationRegime, EvaluationView]] = set()
        for rec in self.level_i_by_view:
            key = (rec.regime, rec.view)
            if key in seen_l1:
                raise ValueError(
                    f"Duplicate level_i_by_view entry for regime={rec.regime.value!r}, view={rec.view.value!r}"
                )
            seen_l1.add(key)
        seen_l2: set[tuple[EvaluationRegime, EvaluationView]] = set()
        for rec in self.level_ii_by_view:
            key = (rec.regime, rec.view)
            if key in seen_l2:
                raise ValueError(
                    f"Duplicate level_ii_by_view entry for regime={rec.regime.value!r}, view={rec.view.value!r}"
                )
            seen_l2.add(key)
        return self


class ViewSliceSummary(SynthPhyloModel):
    """Aggregated oracle metrics for one ``(regime, view, subset)`` slice."""

    regime: EvaluationRegime
    view: EvaluationView
    subset: Literal["all_concepts", "fully_cognate_at_node"]
    num_evaluated: NonNegInt
    level_0_etymon_identifiable_rate: UnitFloat
    level_i_exact_identifiable_rate: UnitFloat
    level_i_up_to_relabel_rate: UnitFloat
    level_i_consistent_tie_upper_bound: UnitFloat
    level_i_bayes_tie_expectation: UnitFloat
    level_ii_sankoff_exact_rate: UnitFloat
    level_ii_sankoff_mean_ned: UnitFloat
    level_ii_loo_ctmc_exact_rate: UnitFloat
    level_ii_loo_ctmc_mean_ned: UnitFloat
    level_ii_hoenigswald_mean: UnitFloat | None = None
    level_ii_directional_naturalness_mean: float | None = None
    level_ii_bcubed_f1: UnitFloat | None = None
    paradigm_gain_exact_rate: float | None = None
    failure_mode_counts: dict[IdentifiabilityFailureMode, NonNegInt] = Field(default_factory=dict)
    binomial_tie_calibration_pvalue: UnitFloat | None = None


class IdentifiabilityOracleFile(SynthPhyloModel):
    """Serialized `identifiability_oracle.json` (`identifiability-oracle-v1`)."""

    schema_version: Literal["identifiability-oracle-v1"] = ORACLE_SCHEMA_VERSION
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    level_i_scope_note: NonEmptyStr = (
        "Level I measures proto-form identifiability conditional on the true regular cascade "
        "being known; joint (proto, laws) non-identifiability is measured by Level II reference "
        "reconstructors (Sankoff, LOO-CTMC posterior, Hoenigswald, and directional naturalness)."
    )
    k_max_alternatives: PosInt = 4
    summaries: tuple[ViewSliceSummary, ...] = ()
    records: tuple[ConceptNodeOracleRecord, ...] = ()

    @field_validator("family_id", "dataset_id", mode="after")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        return validate_safe_identifier(value)

    @model_validator(mode="after")
    def _check_dataset_matches_family(self) -> IdentifiabilityOracleFile:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"IdentifiabilityOracleFile dataset_id ({self.dataset_id!r}) must equal family_id ({self.family_id!r})"
            )
        return self


# ---------------------------------------------------------------------------
# 5. Deterministic JSON Schema Exporter
# ---------------------------------------------------------------------------

EXPORTABLE_SCHEMA_MODELS: Final[dict[str, type[SynthPhyloModel]]] = {
    "blind_solver_manifest": BlindSolverManifest,
    "simulation_config": SimulationConfig,
    "generation_manifest": GenerationManifest,
    "proto_lexicon_truth": ProtoLexiconTruthFile,
    "branch_rules_truth": BranchRulesTruthFile,
    "events_truth": EventsTruthFile,
    "derivation_traces_truth": DerivationTracesTruthFile,
    "paradigm_table_truth": ParadigmTableTruth,
    "rule_extensions_truth": RuleExtensionsTruthFile,
    "typology_tail_events_truth": TypologyTailEventsTruthFile,
    "identifiability_oracle": IdentifiabilityOracleFile,
    "phoneme_classes": PhonemeClassFile,
}


def export_json_schemas(output_dir: Path | str) -> dict[str, Path]:
    """Write deterministic JSON Schema files for all versioned SynthPhylo models."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, model_cls in sorted(EXPORTABLE_SCHEMA_MODELS.items()):
        schema = model_cls.model_json_schema()
        path = out_root / f"{name}.schema.json"
        path.write_text(
            json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written[name] = path
    return written


__all__ = [
    "EXPORTABLE_SCHEMA_MODELS",
    "BlindSolverManifest",
    "BranchRulesTruthFile",
    "ChronologicalRuleTruth",
    "ConceptNodeOracleRecord",
    "DerivationTracesTruthFile",
    "EventsTruthFile",
    "GenerationManifest",
    "IdentifiabilityFailureMode",
    "IdentifiabilityOracleFile",
    "Level0LexicalAssessment",
    "LevelIFormReplayResult",
    "LevelIIReferenceResult",
    "LevelISlotReplayResult",
    "MorphemeSliceTruth",
    "NodeGeographyTruth",
    "ParadigmRecoverabilityComparison",
    "ParadigmTableTruth",
    "PhonemeClassDefinition",
    "PhonemeClassFile",
    "PhonemeEntrySpec",
    "ProtoFormTruth",
    "ProtoLexiconTruthFile",
    "RuleExtensionRecord",
    "RuleExtensionsTruthFile",
    "SimulationEventTruth",
    "TypologyTailEventRecord",
    "TypologyTailEventsTruthFile",
    "ViewSliceSummary",
    "ViewValidityRecord",
    "export_json_schemas",
]
