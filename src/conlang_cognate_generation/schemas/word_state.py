"""Orthogonal Annotation-Graph word, paradigm, lexicon, and derivation-DAG schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.phonology.features import (
    FEATURE_NAMES,
    get_feature_vector,
    is_chao_tone_token,
    validate_bipa_token,
)
from conlang_cognate_generation.schemas.common import (
    NonEmptyStr,
    PartOfSpeech,
    SynthPhyloModel,
    validate_safe_identifier,
)

FeatureVal = Literal["+", "-", "0"]
ToneLevelVal = Literal["H", "M", "L"]
NoiseChannel = Literal["diffusion", "sporadic", "fieldwork"]
_CANONICAL_NOISE_CHANNEL_ORDER: tuple[NoiseChannel, ...] = (
    "diffusion",
    "sporadic",
    "fieldwork",
)


class MorphRole(StrEnum):
    """Structural role of a morpheme inside a word form."""

    ROOT = "root"
    PREFIX = "prefix"
    SUFFIX = "suffix"
    INFIX = "infix"
    REDUPLICANT = "reduplicant"
    COMPOUND_STEM = "compound_stem"


class EdgeTag(StrEnum):
    """All vertical derivation-DAG edge tags linking parent and child forms/slots."""

    COPY = "COPY"
    SUB = "SUB"
    DEL = "DEL"
    INS = "INS"
    COAL = "COAL"
    SPLIT = "SPLIT"
    META = "META"
    TRANSPHON = "TRANSPHON"
    COMP_LEN = "COMP_LEN"
    REDOCK = "REDOCK"
    FUSION = "FUSION"
    AFFIX = "AFFIX"
    COMPOUND = "COMPOUND"
    REDUP = "REDUP"
    ANALOGY = "ANALOGY"
    CITATION_SHIFT = "CITATION_SHIFT"
    SEM_SHIFT = "SEM_SHIFT"
    LOAN = "LOAN"
    NOISE = "NOISE"


class SegSlot(SynthPhyloModel):
    """One linear skeletal segmental slot in the Orthogonal Annotation-Graph word spine."""

    slot_id: NonEmptyStr
    symbol: NonEmptyStr
    morph_id: NonEmptyStr
    origin_etymon_id: NonEmptyStr | None = None
    is_borrowed: bool = False
    features: dict[NonEmptyStr, FeatureVal] | None = None

    @field_validator("symbol", mode="after")
    @classmethod
    def _validate_symbol(cls, value: str) -> str:
        return validate_bipa_token(value, allow_chao_tone=False)

    @field_validator("features", mode="after")
    @classmethod
    def _validate_features(
        cls,
        value: dict[str, FeatureVal] | None,
    ) -> dict[str, FeatureVal] | None:
        if value is None:
            return None
        unknown = set(value) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown feature key(s) in SegSlot.features: {sorted(unknown)}")
        return value


class BoundarySlot(SynthPhyloModel):
    """First-class morphological boundary (`+` or `-`) anchored after a skeletal slot."""

    boundary_id: NonEmptyStr
    symbol: Literal["+", "-"]
    after_slot_index: int = Field(
        ge=0,
        description="0-based index into WordForm.slots immediately preceding this boundary.",
    )
    left_morph_id: NonEmptyStr
    right_morph_id: NonEmptyStr


class Morph(SynthPhyloModel):
    """Morpheme-level metadata linked by `morph_id` to `SegSlot`s and `BoundarySlot`s."""

    morph_id: NonEmptyStr
    etymon_id: NonEmptyStr
    role: MorphRole = MorphRole.ROOT
    gloss: NonEmptyStr | None = None
    is_borrowed: bool = False
    donor_node_id: NonEmptyStr | None = None
    lexicalized: bool = False


class ToneAuto(SynthPhyloModel):
    """Autosegmental H/M/L tone sequence docked to a nucleus slot with Chao realization."""

    tone_id: NonEmptyStr
    targets: tuple[ToneLevelVal, ...] = Field(min_length=1, max_length=3)
    docked_nucleus_slot_id: NonEmptyStr | None = None
    surface_chao: NonEmptyStr | None = None
    tone_category: NonEmptyStr | None = None

    @field_validator("surface_chao", mode="after")
    @classmethod
    def _validate_surface_chao(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not is_chao_tone_token(value):
            raise ValueError(
                f"ToneAuto.surface_chao must be a 1–3 digit standalone superscript Chao token, got {value!r}"
            )
        return value


class DerivedSyllable(SynthPhyloModel):
    """Deterministic syllabic parse (`O/M/N/C`) recomputed after every phonological or fusion step."""

    syllable_index: int = Field(ge=0)
    onset_slot_ids: tuple[NonEmptyStr, ...] = ()
    medial_slot_ids: tuple[NonEmptyStr, ...] = ()
    nucleus_slot_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    coda_slot_ids: tuple[NonEmptyStr, ...] = ()
    stressed: bool = False
    tone_id: NonEmptyStr | None = None
    heavy: bool = False

    def all_slot_ids(self) -> tuple[str, ...]:
        """Return ordered slot IDs belonging to this syllable."""
        return (
            self.onset_slot_ids
            + self.medial_slot_ids
            + self.nucleus_slot_ids
            + self.coda_slot_ids
        )


class WordForm(SynthPhyloModel):
    """Complete orthogonal annotation-graph representation of one word form at a tree node."""

    form_id: NonEmptyStr
    variety_id: NonEmptyStr
    concept_id: NonEmptyStr
    cell_id: NonEmptyStr = "citation"
    slots: tuple[SegSlot, ...] = Field(min_length=1)
    boundaries: tuple[BoundarySlot, ...] = ()
    morphs: tuple[Morph, ...] = Field(min_length=1)
    tones: tuple[ToneAuto, ...] = ()
    syllables: tuple[DerivedSyllable, ...] = ()
    etymon_id: NonEmptyStr
    is_loan: bool = False
    loan_event_id: NonEmptyStr | None = None
    has_noise: bool = False
    noise_channels: tuple[NoiseChannel, ...] = ()
    lexical_stress_slot_id: NonEmptyStr | None = None
    lexical_stress_syllable_index: int | None = Field(default=None, ge=0)

    def with_noise_channel(self, channel: NoiseChannel) -> WordForm:
        """Return a copy of this form tagged with ``channel`` and ``has_noise=True``."""
        merged = tuple(
            ch for ch in _CANONICAL_NOISE_CHANNEL_ORDER if ch == channel or ch in self.noise_channels
        )
        return self.model_copy(update={"has_noise": True, "noise_channels": merged})

    @property
    def has_fieldwork_noise(self) -> bool:
        """Return True iff this form carries a leaf fieldwork transcription slip."""
        return "fieldwork" in self.noise_channels

    @field_validator("form_id", "variety_id", "concept_id", mode="after")
    @classmethod
    def _validate_unprefixed_ids(cls, value: str) -> str:
        return validate_safe_identifier(value)

    @model_validator(mode="after")
    def _validate_graph_consistency(self) -> WordForm:
        if self.noise_channels:
            canonical_channels = tuple(
                ch for ch in _CANONICAL_NOISE_CHANNEL_ORDER if ch in self.noise_channels
            )
            if canonical_channels != self.noise_channels:
                object.__setattr__(self, "noise_channels", canonical_channels)
            if not self.has_noise:
                object.__setattr__(self, "has_noise", True)

        slot_ids = [s.slot_id for s in self.slots]
        if len(slot_ids) != len(set(slot_ids)):
            raise ValueError("WordForm.slots must have unique slot_id values")
        slot_id_set = set(slot_ids)

        morph_ids = [m.morph_id for m in self.morphs]
        if len(morph_ids) != len(set(morph_ids)):
            raise ValueError("WordForm.morphs must have unique morph_id values")
        morph_id_set = set(morph_ids)

        for slot in self.slots:
            if slot.morph_id not in morph_id_set:
                raise ValueError(
                    f"SegSlot {slot.slot_id!r} references unknown morph_id {slot.morph_id!r}"
                )

        boundary_ids = [b.boundary_id for b in self.boundaries]
        if len(boundary_ids) != len(set(boundary_ids)):
            raise ValueError("WordForm.boundaries must have unique boundary_id values")

        boundary_positions: set[int] = set()
        for boundary in self.boundaries:
            if boundary.after_slot_index >= len(self.slots) - 1:
                raise ValueError(
                    f"BoundarySlot {boundary.boundary_id!r} after_slot_index={boundary.after_slot_index} "
                    f"must be strictly less than len(slots) - 1 ({len(self.slots) - 1})"
                )
            if boundary.after_slot_index in boundary_positions:
                raise ValueError(
                    f"Duplicate BoundarySlot at after_slot_index={boundary.after_slot_index}"
                )
            boundary_positions.add(boundary.after_slot_index)
            if boundary.left_morph_id not in morph_id_set or boundary.right_morph_id not in morph_id_set:
                raise ValueError(
                    f"BoundarySlot {boundary.boundary_id!r} references unknown morph_id"
                )
            left_slot_morph = self.slots[boundary.after_slot_index].morph_id
            right_slot_morph = self.slots[boundary.after_slot_index + 1].morph_id
            if boundary.left_morph_id != left_slot_morph:
                raise ValueError(
                    f"BoundarySlot {boundary.boundary_id!r} left_morph_id {boundary.left_morph_id!r} "
                    f"does not match slot[{boundary.after_slot_index}].morph_id {left_slot_morph!r}"
                )
            if boundary.right_morph_id != right_slot_morph:
                raise ValueError(
                    f"BoundarySlot {boundary.boundary_id!r} right_morph_id {boundary.right_morph_id!r} "
                    f"does not match slot[{boundary.after_slot_index + 1}].morph_id {right_slot_morph!r}"
                )

        tone_ids = [t.tone_id for t in self.tones]
        if len(tone_ids) != len(set(tone_ids)):
            raise ValueError("WordForm.tones must have unique tone_id values")
        tone_id_set = set(tone_ids)

        for tone in self.tones:
            if tone.docked_nucleus_slot_id is not None and tone.docked_nucleus_slot_id not in slot_id_set:
                raise ValueError(
                    f"ToneAuto {tone.tone_id!r} docked on unknown slot_id {tone.docked_nucleus_slot_id!r}"
                )

        seen_syl_indices: set[int] = set()
        seen_syl_slots: set[str] = set()
        seen_syl_tones: set[str] = set()
        for syl in self.syllables:
            if syl.syllable_index in seen_syl_indices:
                raise ValueError(
                    f"WordForm.syllables contains duplicate syllable_index={syl.syllable_index}"
                )
            seen_syl_indices.add(syl.syllable_index)
            for sid in syl.all_slot_ids():
                if sid not in slot_id_set:
                    raise ValueError(
                        f"DerivedSyllable {syl.syllable_index} references unknown slot_id {sid!r}"
                    )
                if sid in seen_syl_slots:
                    raise ValueError(
                        f"WordForm.syllables assigns slot_id {sid!r} to more than one syllable position"
                    )
                seen_syl_slots.add(sid)
            if syl.tone_id is not None:
                if syl.tone_id not in tone_id_set:
                    raise ValueError(
                        f"DerivedSyllable {syl.syllable_index} references unknown tone_id {syl.tone_id!r}"
                    )
                if syl.tone_id in seen_syl_tones:
                    raise ValueError(
                        f"WordForm.syllables assigns duplicate tone_id {syl.tone_id!r} across syllables"
                    )
                seen_syl_tones.add(syl.tone_id)

        return self

    def serialize_tokens_with_owners(self) -> tuple[tuple[str, str | None], ...]:
        """Serialize linear CLDF tokens paired with owning ``morph_id`` (``None`` for boundaries).

        Standalone Chao tone tokens are emitted immediately after the final slot of their
        syllable (or after their docked nucleus slot when ``syllables`` is empty) and inherit
        the ``morph_id`` of their docked nucleus slot so tone tokens are always included in
        disjoint morpheme slices.
        """
        slot_pos: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(self.slots)}
        slot_morph: dict[str, str] = {s.slot_id: s.morph_id for s in self.slots}
        tone_by_id: dict[str, ToneAuto] = {t.tone_id: t for t in self.tones}
        boundary_after: dict[int, str] = {b.after_slot_index: b.symbol for b in self.boundaries}

        # Map slot index -> list of (chao_token, owner_morph_id) emitted right after that slot.
        tones_after_slot: dict[int, list[tuple[str, str]]] = {}
        emitted_tone_ids: set[str] = set()
        syl_by_slot: dict[str, DerivedSyllable] = {}
        toned_morph_ids: set[str] = set()
        if len(self.morphs) > 1 and len(self.tones) > 1:
            for t_chk in self.tones:
                if t_chk.docked_nucleus_slot_id is not None and t_chk.surface_chao is not None:
                    toned_morph_ids.add(slot_morph[t_chk.docked_nucleus_slot_id])
        for syl in self.syllables:
            for sid in syl.all_slot_ids():
                syl_by_slot[sid] = syl

        def _post_coda_emit_idx(nuc_id: str, syl: DerivedSyllable | None) -> int:
            owner_morph = slot_morph[nuc_id]
            nuc_pos = slot_pos[nuc_id]
            if syl is not None:
                same_morph_indices = [
                    slot_pos[sid]
                    for sid in syl.all_slot_ids()
                    if slot_morph[sid] == owner_morph
                ]
                # Never emit a tone past a morpheme boundary or across another morpheme's slots.
                bounded_indices = [
                    pos
                    for pos in same_morph_indices
                    if pos >= nuc_pos
                    and all(
                        k not in boundary_after and self.slots[k + 1].morph_id == owner_morph
                        for k in range(nuc_pos, pos)
                    )
                ]
                if bounded_indices:
                    emit_idx = max(bounded_indices)
                elif same_morph_indices:
                    emit_idx = max(same_morph_indices)
                else:
                    emit_idx = nuc_pos
                # Iter-6 A3.2: Across a fused morphosyllabic tone boundary (no explicit boundary
                # token and the adjacent following morph also carries a docked syllable tone, e.g.
                # `f j o n ³¹ j u ³⁵`), keep morph 1's tone after morph 1's trailing coda consonant
                # rather than splitting morph 1's contiguous span (`f j o ³¹ n | j u ³⁵`).
                if len(toned_morph_ids) > 1:
                    n_slots = len(self.slots)
                    run_end = emit_idx
                    while (
                        run_end + 1 < n_slots
                        and run_end not in boundary_after
                        and self.slots[run_end + 1].morph_id == owner_morph
                        and get_feature_vector(self.slots[run_end + 1].symbol)["syllabic"] != "+"
                    ):
                        run_end += 1
                    if (
                        run_end > emit_idx
                        and run_end not in boundary_after
                        and run_end + 1 < n_slots
                        and self.slots[run_end + 1].morph_id != owner_morph
                        and self.slots[run_end + 1].morph_id in toned_morph_ids
                        and get_feature_vector(self.slots[run_end + 1].symbol)["syllabic"] != "+"
                    ):
                        emit_idx = run_end
                return emit_idx

            # Fallback when `self.syllables` is empty (e.g. directly after redocking):
            # emit post-coda after tautomorphic coda consonants within the same morph/domain.
            n_slots = len(self.slots)
            run_end = nuc_pos
            while (
                run_end + 1 < n_slots
                and run_end not in boundary_after
                and self.slots[run_end + 1].morph_id == owner_morph
                and get_feature_vector(self.slots[run_end + 1].symbol)["syllabic"] != "+"
            ):
                run_end += 1
            n_following_c = run_end - nuc_pos
            if n_following_c == 0:
                return nuc_pos
            # Check if a vowel immediately follows within the same morph and without a boundary.
            next_is_same_domain_vowel = (
                run_end + 1 < n_slots
                and run_end not in boundary_after
                and self.slots[run_end + 1].morph_id == owner_morph
                and get_feature_vector(self.slots[run_end + 1].symbol)["syllabic"] == "+"
            )
            if not next_is_same_domain_vowel:
                return run_end
            # Medial cluster before another vowel: reserve final consonant as next syllable's onset.
            if n_following_c >= 2:
                return run_end - 1
            return nuc_pos

        for syl in self.syllables:
            if syl.tone_id is None or syl.tone_id in emitted_tone_ids:
                continue
            tone = tone_by_id.get(syl.tone_id)
            if tone is None or tone.surface_chao is None:
                continue
            nuc_id = tone.docked_nucleus_slot_id or syl.nucleus_slot_ids[0]
            owner_morph = slot_morph[nuc_id]
            emit_idx = _post_coda_emit_idx(nuc_id, syl)
            tones_after_slot.setdefault(emit_idx, []).append((tone.surface_chao, owner_morph))
            emitted_tone_ids.add(tone.tone_id)

        for tone in self.tones:
            if tone.tone_id in emitted_tone_ids or tone.surface_chao is None:
                continue
            if tone.docked_nucleus_slot_id is None:
                continue
            nuc_id = tone.docked_nucleus_slot_id
            owner_morph = slot_morph[nuc_id]
            emit_idx = _post_coda_emit_idx(nuc_id, syl_by_slot.get(nuc_id))
            tones_after_slot.setdefault(emit_idx, []).append((tone.surface_chao, owner_morph))
            emitted_tone_ids.add(tone.tone_id)

        result: list[tuple[str, str | None]] = []
        for idx, slot in enumerate(self.slots):
            result.append((slot.symbol, slot.morph_id))
            for chao_tok, owner_morph in tones_after_slot.get(idx, ()):
                result.append((chao_tok, owner_morph))
            if idx in boundary_after:
                result.append((boundary_after[idx], None))
        return tuple(result)

    def serialize_tokens(self) -> tuple[str, ...]:
        """Return the exact linear CLDF ``Segments`` token sequence for this form."""
        return tuple(tok for tok, _ in self.serialize_tokens_with_owners())

    def compute_morpheme_slices(self) -> tuple[tuple[str, int, int, tuple[str, ...]], ...]:
        """Return 1-based inclusive ``(morph_id, start, end, tokens)`` covering all non-boundary tokens."""
        annotated = self.serialize_tokens_with_owners()
        slices: list[tuple[str, int, int, tuple[str, ...]]] = []
        current_morph: str | None = None
        start_idx = 0
        current_tokens: list[str] = []

        for one_based_idx, (tok, owner) in enumerate(annotated, start=1):
            if owner is None:
                if current_morph is not None:
                    slices.append((current_morph, start_idx, one_based_idx - 1, tuple(current_tokens)))
                    current_morph = None
                    current_tokens = []
                continue
            if current_morph is None:
                current_morph = owner
                start_idx = one_based_idx
                current_tokens = [tok]
            elif owner == current_morph:
                current_tokens.append(tok)
            else:
                slices.append((current_morph, start_idx, one_based_idx - 1, tuple(current_tokens)))
                current_morph = owner
                start_idx = one_based_idx
                current_tokens = [tok]

        if current_morph is not None:
            slices.append((current_morph, start_idx, len(annotated), tuple(current_tokens)))

        seen_morphs: set[str] = set()
        for morph_id, _start, _end, _toks in slices:
            if morph_id in seen_morphs:
                raise ValueError(
                    f"WordForm {self.form_id!r} produced discontinuous morpheme slices for morph_id {morph_id!r}"
                )
            seen_morphs.add(morph_id)

        return tuple(slices)


class ParadigmCell(SynthPhyloModel):
    """One inflected cell inside a noun or verb paradigm."""

    cell_id: NonEmptyStr
    features: tuple[NonEmptyStr, ...] = ()
    is_citation: bool = False
    form: WordForm


class InflectionalParadigm(SynthPhyloModel):
    """1–16 cell inflectional paradigm tracking stem allomorphy, leveling, and citation shifts."""

    paradigm_id: NonEmptyStr
    variety_id: NonEmptyStr
    concept_id: NonEmptyStr
    pos: PartOfSpeech
    class_id: NonEmptyStr = "default"
    stem_etymon_id: NonEmptyStr
    citation_cell_id: NonEmptyStr
    cells: tuple[ParadigmCell, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def _validate_cells(self) -> InflectionalParadigm:
        cell_ids = [c.cell_id for c in self.cells]
        if len(cell_ids) != len(set(cell_ids)):
            raise ValueError("InflectionalParadigm.cells must have unique cell_id values")
        if self.citation_cell_id not in cell_ids:
            raise ValueError(
                f"citation_cell_id {self.citation_cell_id!r} not found in paradigm cells {cell_ids}"
            )
        for cell in self.cells:
            if cell.form.variety_id != self.variety_id:
                raise ValueError(
                    f"Paradigm cell {cell.cell_id!r} form variety_id {cell.form.variety_id!r} "
                    f"does not match paradigm variety_id {self.variety_id!r}"
                )
            if cell.form.concept_id != self.concept_id:
                raise ValueError(
                    f"Paradigm cell {cell.cell_id!r} form concept_id {cell.form.concept_id!r} "
                    f"does not match paradigm concept_id {self.concept_id!r}"
                )
        return self


class LexemeEntry(SynthPhyloModel):
    """Node-level lexical entry for a core or latent-pool concept."""

    concept_id: NonEmptyStr
    pos: PartOfSpeech
    is_latent: bool = False
    citation_forms: tuple[WordForm, ...] = Field(min_length=1)
    paradigm: InflectionalParadigm | None = None

    @field_validator("concept_id", mode="after")
    @classmethod
    def _validate_concept_id(cls, value: str) -> str:
        return validate_safe_identifier(value, field_name="concept_id")

    @model_validator(mode="after")
    def _validate_lexeme_consistency(self) -> LexemeEntry:
        for form in self.citation_forms:
            if form.concept_id != self.concept_id:
                raise ValueError(
                    f"LexemeEntry citation form {form.form_id!r} concept_id {form.concept_id!r} "
                    f"does not match LexemeEntry concept_id {self.concept_id!r}"
                )
        if self.paradigm is not None:
            if self.paradigm.concept_id != self.concept_id:
                raise ValueError(
                    f"LexemeEntry paradigm concept_id {self.paradigm.concept_id!r} "
                    f"does not match LexemeEntry concept_id {self.concept_id!r}"
                )
            if self.paradigm.pos is not self.pos:
                raise ValueError(
                    f"LexemeEntry paradigm pos {self.paradigm.pos.value!r} "
                    f"does not match LexemeEntry pos {self.pos.value!r}"
                )
        return self


class DerivationEdge(SynthPhyloModel):
    """Directed multi-tier position-derivation edge recording exact slot/tone ancestry."""

    edge_id: NonEmptyStr
    branch_id: NonEmptyStr
    event_id: NonEmptyStr
    tag: EdgeTag
    source_form_id: NonEmptyStr
    target_form_id: NonEmptyStr
    source_slot_ids: tuple[NonEmptyStr, ...] = ()
    target_slot_ids: tuple[NonEmptyStr, ...] = ()
    source_tone_ids: tuple[NonEmptyStr, ...] = ()
    target_tone_ids: tuple[NonEmptyStr, ...] = ()
    note: NonEmptyStr | None = None


__all__ = [
    "BoundarySlot",
    "DerivationEdge",
    "DerivedSyllable",
    "EdgeTag",
    "InflectionalParadigm",
    "LexemeEntry",
    "Morph",
    "MorphRole",
    "NoiseChannel",
    "ParadigmCell",
    "SegSlot",
    "ToneAuto",
    "WordForm",
]
