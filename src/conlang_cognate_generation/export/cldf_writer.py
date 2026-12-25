"""Standard CLDF Wordlist writer (`cldf/Wordlist-metadata.json` + CSVs + Newick files).

Emits a 100% ``pycldf``-validated CLDF Wordlist obeying SynthPhylo's blind-evaluation
and downstream ``cognate-reconstruction`` interchange invariants:

- Single ``cldf/Wordlist-metadata.json`` metadata descriptor.
- ``LanguageTable`` (``languages.csv``) with opaque ``ID``/``Name``, empty
  ``Glottocode`` and ``Macroarea``, and **NO** ``Latitude``/``Longitude`` columns
  (Lyle Campbell blind-geography rule).
- ``ParameterTable`` (``parameters.csv``) with opaque ``CONCEPT_001``.. names in
  blind mode (or debug glosses when ``debug_glosses=True``) and **NO**
  ``Concepticon_ID`` column in blind mode so downstream IDs stay ``{family_id}:{param}``.
- ``FormTable`` (``forms.csv``) with NFC-normalized ``Form`` and space-separated
  ``Segments`` (preserving ``+``/``-`` boundaries and standalone superscript Chao tones),
  boolean ``Loan`` (``False`` in blind mode unless ``expose_loans_in_cldf=True``), and
  **NO** inline ``Cognateset_ID`` column.
- ``CognateTable`` (``cognates.csv``) with ``Segment_Slice`` carrying exact
  ``propertyUrl: "http://cldf.clld.org/v1.0/terms.rdf#segmentSlice"`` (1-based
  inclusive ``start:end`` indices covering every non-boundary token including
  standalone Chao tone tokens, never selecting ``+``/``-``), plus boolean ``Doubt``.
- ``trees.csv`` (``ID``, ``Name``, ``Description``, ``Newick``) plus standalone
  ``tree.nwk`` and ``tree_dataset_scoped.nwk`` at the bundle root.
- Optional ``paradigms.csv`` registered cleanly in ``Wordlist-metadata.json`` when
  ``export_paradigms=True``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final
import unicodedata

import pycldf

from conlang_cognate_generation.phonology.features import (
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    validate_bipa_token,
)
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    LoanCognacyMode,
    PresetName,
    SynthPhyloModel,
)
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.word_state import (
    InflectionalParadigm,
    Morph,
    MorphRole,
    ParadigmCell,
    WordForm,
)
from conlang_cognate_generation.tree.phylo import SimulatedPhylogeny

if TYPE_CHECKING:
    from conlang_cognate_generation.schemas.sidecars import (
        BlindSolverManifest,
        PhonemeClassFile,
        ProtoLexiconTruthFile,
    )

SEGMENT_SLICE_PROPERTY_URL: Final[str] = "http://cldf.clld.org/v1.0/terms.rdf#segmentSlice"
_CLDF_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")
_FORBIDDEN_GAP_LITERALS: Final[frozenset[str]] = frozenset({"", "Ø", "∅", "null", "None", "<?>"})


@dataclass(frozen=True)
class BlindExportMaps:
    """Deterministic opaque ID remappings shared across blind-mode exporters.

    - ``raw_to_blind_cognateset`` / ``blind_to_raw_cognateset`` map canonical
      internal cognateset keys (e.g. ``ETY_001``, ``ETY_LOAN_...``, ``ETY_POOL_...``)
      bijectively to opaque ``COG_0001``, ``COG_0002``, ... ordered by SHA-256
      digest of ``f"{family_id}:cog:{raw_id}"`` so numeric rank order cannot leak
      origin class.
    - ``raw_to_blind_form_id`` / ``blind_to_raw_form_id`` map internal leaf
      ``form_id``s bijectively to opaque ``F_{variety_id}_{concept_id}_{idx:02d}``
      (eliminating ``_loan*``, ``_ln*``, ``_acc_sg``, ``_coin*`` provenance leaks).
    """

    raw_to_blind_cognateset: dict[str, str]
    blind_to_raw_cognateset: dict[str, str]
    raw_to_blind_form_id: dict[str, str]
    blind_to_raw_form_id: dict[str, str]
    raw_to_blind_leaf: dict[str, str] = field(default_factory=dict)
    blind_to_raw_leaf: dict[str, str] = field(default_factory=dict)
    raw_to_blind_cell: dict[str, str] = field(default_factory=dict)
    blind_to_raw_cell: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CLDFExportResult:
    """Summary of a completed CLDF Wordlist and Newick tree export."""

    bundle_root: Path
    cldf_dir: Path
    metadata_path: Path
    cldf_files: tuple[str, ...]
    tree_path: Path
    tree_dataset_scoped_path: Path
    dataset_sha256: str
    num_languages: int
    num_concepts: int
    num_forms: int
    num_cognate_rows: int
    num_paradigm_rows: int
    has_paradigms_table: bool
    blind_mode: bool = True
    blind_cognateset_map: dict[str, str] = field(default_factory=dict)
    blind_form_id_map: dict[str, str] = field(default_factory=dict)
    blind_leaf_id_map: dict[str, str] = field(default_factory=dict)
    leaf_stress_transcribed: dict[str, bool] = field(default_factory=dict)


class ZeroLeakageAuditReport(SynthPhyloModel):
    """Static audit report produced by :func:`verify_zero_leakage_bundle`."""

    bundle_root: str
    solver_input_dir: str
    ok: bool
    errors: tuple[str, ...] = ()
    checked_files: tuple[str, ...] = ()
    taxon_count: int = 0
    concept_count: int = 0
    form_count: int = 0
    has_leaf_phoneme_classes: bool = False
    include_paradigms: bool = False


@dataclass(frozen=True)
class BlindSolverCLDFExportResult:
    """Summary of a physically isolated blind solver input + held-out CLDF truth export."""

    bundle_root: Path
    solver_input_dir: Path
    solver_cldf_dir: Path
    solver_metadata_path: Path
    blind_manifest_path: Path
    blind_manifest: BlindSolverManifest
    leaf_phoneme_classes_path: Path | None
    truth_dir: Path
    truth_cldf_dir: Path
    truth_tree_path: Path
    cldf_files: tuple[str, ...]
    dataset_sha256: str
    num_languages: int
    num_concepts: int
    num_forms: int
    num_cognate_rows: int
    num_paradigm_rows: int
    has_paradigms_table: bool
    blind_leaf_id_map: dict[str, str] = field(default_factory=dict)
    blind_cognateset_map: dict[str, str] = field(default_factory=dict)
    blind_form_id_map: dict[str, str] = field(default_factory=dict)
    blind_cell_id_map: dict[str, str] = field(default_factory=dict)
    leaf_stress_transcribed: dict[str, bool] = field(default_factory=dict)


def _sanitize_cldf_id(raw: str) -> str:
    """Convert an arbitrary safe identifier into a CLDF ``[A-Za-z0-9_-]+`` ID."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    if not cleaned or not _CLDF_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Cannot form valid CLDF ID from {raw!r}")
    return cleaned


def _validate_cldf_id(value: str, *, field_name: str) -> str:
    if not _CLDF_ID_RE.fullmatch(value):
        raise ValueError(
            f"CLDF {field_name} {value!r} must match {_CLDF_ID_RE.pattern!r} "
            "(ASCII letters, digits, '_' or '-')"
        )
    return value


def validate_cldf_segment_token(token: str) -> str:
    """Validate and NFC-normalize a single CLDF ``Segments`` token."""
    if not isinstance(token, str):
        raise ValueError(f"CLDF segment token must be str, got {type(token).__name__}")
    nfc = unicodedata.normalize("NFC", token)
    if nfc != token:
        raise ValueError(f"CLDF segment token {token!r} is not Unicode NFC-normalized")
    if nfc in _FORBIDDEN_GAP_LITERALS:
        raise ValueError(f"Forbidden gap/null literal {nfc!r} in CLDF Segments")
    if "/" in nfc:
        raise ValueError(f"Forbidden slash notation {nfc!r} in CLDF Segments")
    if any(ch.isspace() for ch in nfc):
        raise ValueError(f"Segment token {nfc!r} must not contain whitespace")
    if is_boundary_token(nfc):
        return nfc
    if nfc and nfc[0] in ("ˈ", "ˌ") and len(nfc) > 1:
        bare = nfc[1:]
        validate_bipa_token(bare, allow_chao_tone=False)
        if get_feature_vector(bare)["syllabic"] != "+":
            raise ValueError(
                f"Stress marker {nfc[0]!r} may only prefix a syllabic vowel token, got {nfc!r}"
            )
        return nfc
    validate_bipa_token(nfc, allow_chao_tone=True)
    return nfc


def resolve_leaf_stress_transcription_map(
    config: SimulationConfig,
    leaf_ids: Sequence[str],
    node_stress_systems: Mapping[str, str] | None = None,
) -> dict[str, bool]:
    """Deterministically draw per-leaf fieldwork ``ˈ`` transcription flags on an export-only RNG stream.

    Keys are raw leaf IDs (matching ``ProtoLexiconTruthFile.node_stress_systems``).
    Uses a dedicated ``("export", "leaf_stress_transcription:<raw_leaf_id>")`` stream so
    Track A/B/C simulation RNG and CRN invariance are 100% unaffected.
    """
    prob = float(config.phonology.leaf_stress_transcription_probability)
    seeds = SeedHierarchy(config.seed)
    result: dict[str, bool] = {}
    for raw_lid in leaf_ids:
        stress_sys = node_stress_systems.get(raw_lid, "none") if node_stress_systems else "none"
        if stress_sys == "none" or prob <= 0.0:
            result[raw_lid] = False
        elif prob >= 1.0:
            result[raw_lid] = True
        else:
            rng = seeds.generator("export", subkey=f"leaf_stress_transcription:{raw_lid}")
            result[raw_lid] = bool(rng.random() < prob)
    return result


def apply_stress_mark_to_form_tokens(
    form: WordForm,
    *,
    transcribe_stress: bool,
    stress_system: str | None = None,
) -> tuple[str, ...]:
    """Prepend Unicode ``ˈ`` (primary) / ``ˌ`` (secondary) onto stressed vowel nuclei when enabled.

    Across ``+``-delimited compound domains, assigns primary ``ˈ`` ONLY to the head domain
    (rightmost under ``stress_system == "final"``, leftmost otherwise) and secondary ``ˌ``
    to non-head stressed compound domains. Preserves exact 1-to-1 token length and boundary
    positions so ``Segment_Slice`` spans stay 100% identical to bare segmental tokenization.
    """
    raw_tokens = form.serialize_tokens()
    if not transcribe_stress or not form.syllables:
        return raw_tokens
    stressed_nucleus_sids = {
        syl.nucleus_slot_ids[0]
        for syl in form.syllables
        if syl.stressed and syl.nucleus_slot_ids
    }
    if not stressed_nucleus_sids:
        return raw_tokens

    # Map each slot to its '+'-delimited compound prosodic domain index.
    slot_domain: dict[str, int] = {}
    stressed_in_order: list[tuple[int, str]] = []
    cur_domain = 0
    slot_cursor = 0
    n_slots = len(form.slots)
    for tok in raw_tokens:
        if tok == "+":
            cur_domain += 1
            continue
        if is_boundary_token(tok) or is_chao_tone_token(tok):
            continue
        if slot_cursor < n_slots:
            slot = form.slots[slot_cursor]
            slot_cursor += 1
            slot_domain[slot.slot_id] = cur_domain
            if (
                slot.slot_id in stressed_nucleus_sids
                and get_feature_vector(tok.lstrip("ˈˌ"))["syllabic"] == "+"
            ):
                stressed_in_order.append((cur_domain, slot.slot_id))

    if not stressed_in_order:
        return raw_tokens

    is_final_head = stress_system == "final"
    primary_sid = stressed_in_order[-1][1] if is_final_head else stressed_in_order[0][1]

    marked: list[str] = []
    slot_cursor = 0
    for tok in raw_tokens:
        if is_boundary_token(tok) or is_chao_tone_token(tok):
            marked.append(tok)
            continue
        if slot_cursor < n_slots:
            slot = form.slots[slot_cursor]
            slot_cursor += 1
            if (
                slot.slot_id in stressed_nucleus_sids
                and not tok.startswith(("ˈ", "ˌ"))
                and get_feature_vector(tok.lstrip("ˈˌ"))["syllabic"] == "+"
            ):
                mark = "ˈ" if slot.slot_id == primary_sid else "ˌ"
                marked.append(unicodedata.normalize("NFC", f"{mark}{tok}"))
                continue
        marked.append(tok)
    return tuple(marked)


def format_surface_form(tokens: Sequence[str]) -> str:
    """Build the NFC-normalized joined orthographic ``Form`` string from linear tokens."""
    surface = "".join(tok for tok in tokens if not is_boundary_token(tok))
    if not surface:
        raise ValueError("Cannot format Form from boundary-only tokens")
    return unicodedata.normalize("NFC", surface)


def resolve_cognate_assignment(
    form: WordForm,
    morph: Morph,
    *,
    loan_cognacy_mode: LoanCognacyMode,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
) -> tuple[str, bool]:
    """Resolve ``(cognateset_id, doubt)`` for one morpheme slice of ``form``.

    Shared by both ``cldf_writer`` and ``workbench_adapter`` so CLDF
    ``CognateTable`` rows and ``WorkbenchPayload`` ``CognateMembership``s stay
    100% synchronized.
    """
    if cognate_overrides is not None and (form.form_id, morph.morph_id) in cognate_overrides:
        etymon_id, doubt = cognate_overrides[(form.form_id, morph.morph_id)]
        return _validate_cldf_id(etymon_id, field_name="Cognateset_ID"), bool(doubt)

    is_borrowed = bool(morph.is_borrowed)
    base_etymon = _sanitize_cldf_id(morph.etymon_id)

    if is_borrowed and loan_cognacy_mode is LoanCognacyMode.FLAGGED_DOUBT:
        return base_etymon, True
    if is_borrowed and loan_cognacy_mode is LoanCognacyMode.ALWAYS_SEPARATE:
        if base_etymon.startswith(("ETY_LOAN_", "ETY_EXTLOAN_")):
            return base_etymon, False
        loan_tag = _sanitize_cldf_id(form.loan_event_id or form.form_id)
        return f"{base_etymon}__LOAN_{loan_tag}", False
    # STRATIFIED and ALWAYS_LUMPED use the morph's recorded etymon_id directly
    # (stratification assigns distinct vs. shared etymons at borrowing time).
    return base_etymon, False


def _select_paradigm_stem_morph(form: WordForm, stem_etymon_id: str) -> Morph:
    """Return the stem morph of a paradigm cell form for cognacy resolution."""
    for morph in form.morphs:
        if morph.role is MorphRole.ROOT and morph.etymon_id == stem_etymon_id:
            return morph
    for morph in form.morphs:
        if morph.role is MorphRole.ROOT:
            return morph
    for morph in form.morphs:
        if morph.etymon_id == stem_etymon_id:
            return morph
    return form.morphs[0]


def resolve_paradigm_stem_cognateset(
    paradigm: InflectionalParadigm,
    cell: ParadigmCell,
    *,
    loan_cognacy_mode: LoanCognacyMode,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
) -> str:
    """Resolve the canonical cognateset key for a paradigm cell's stem morph.

    Keeps ``paradigms.csv`` ``Etymon_ID`` 100% synchronized with ``cognates.csv``
    across ``ALWAYS_SEPARATE``, ``STRATIFIED``, and ``cognate_overrides``.
    """
    stem_morph = _select_paradigm_stem_morph(cell.form, paradigm.stem_etymon_id)
    if cognate_overrides is not None and (cell.form.form_id, stem_morph.morph_id) in cognate_overrides:
        etymon_id, _ = cognate_overrides[(cell.form.form_id, stem_morph.morph_id)]
        return _validate_cldf_id(etymon_id, field_name="Etymon_ID")

    cit_cell = next((c for c in paradigm.cells if c.cell_id == paradigm.citation_cell_id), None)
    if cit_cell is not None and cognate_overrides is not None:
        cit_stem = _select_paradigm_stem_morph(cit_cell.form, paradigm.stem_etymon_id)
        if (cit_cell.form.form_id, cit_stem.morph_id) in cognate_overrides:
            etymon_id, _ = cognate_overrides[(cit_cell.form.form_id, cit_stem.morph_id)]
            return _validate_cldf_id(etymon_id, field_name="Etymon_ID")

    target_form = cell.form
    if (
        stem_morph.is_borrowed
        and target_form.loan_event_id is None
        and cit_cell is not None
        and cit_cell.form.loan_event_id is not None
    ):
        target_form = target_form.model_copy(update={"loan_event_id": cit_cell.form.loan_event_id})

    cognateset_id, _ = resolve_cognate_assignment(
        target_form,
        stem_morph,
        loan_cognacy_mode=loan_cognacy_mode,
        cognate_overrides=cognate_overrides,
    )
    return cognateset_id


def build_blind_export_maps(
    *,
    family_id: str,
    leaf_forms: Sequence[WordForm],
    loan_cognacy_mode: LoanCognacyMode,
    leaf_paradigms: Sequence[InflectionalParadigm] = (),
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
) -> BlindExportMaps:
    """Build deterministic SHA-256-ordered opaque ``COG_NNNN`` and ``F_*`` maps for blind export.

    Covers all distinct raw cognateset keys across ``leaf_forms``, ``leaf_paradigms``,
    and ``proto_lexicons.proto_forms`` so ``cldf/cognates.csv``, ``cldf/paradigms.csv``,
    and ``workbench/<family_id>.payload.json`` (both observed leaves and historical
    targets) share 100% identical opaque ``COG_NNNN`` IDs.
    """
    raw_cog_keys: set[str] = set()
    for form in leaf_forms:
        for morph in form.morphs:
            cog_key, _ = resolve_cognate_assignment(
                form,
                morph,
                loan_cognacy_mode=loan_cognacy_mode,
                cognate_overrides=cognate_overrides,
            )
            raw_cog_keys.add(cog_key)

    for paradigm in leaf_paradigms:
        for cell in paradigm.cells:
            par_cog = resolve_paradigm_stem_cognateset(
                paradigm,
                cell,
                loan_cognacy_mode=loan_cognacy_mode,
                cognate_overrides=cognate_overrides,
            )
            raw_cog_keys.add(par_cog)

    if proto_lexicons is not None:
        for pf in proto_lexicons.proto_forms:
            raw_cog_keys.add(_sanitize_cldf_id(pf.etymon_id))
            for sl in pf.morpheme_slices:
                raw_cog_keys.add(_sanitize_cldf_id(sl.etymon_id))

    ordered_cogs = sorted(
        raw_cog_keys,
        key=lambda raw_id: (
            hashlib.sha256(f"{family_id}:cog:{raw_id}".encode("utf-8")).hexdigest(),
            raw_id,
        ),
    )
    raw_to_blind_cog: dict[str, str] = {}
    blind_to_raw_cog: dict[str, str] = {}
    for idx, raw_id in enumerate(ordered_cogs, start=1):
        blind_id = f"COG_{idx:04d}"
        raw_to_blind_cog[raw_id] = blind_id
        blind_to_raw_cog[blind_id] = raw_id

    # Map every leaf form_id to opaque F_{variety_id}_{concept_id}_{idx:02d}.
    # Iter-3 RC5: Always place the active paradigm citation cell (`is_citation=True`) /
    # primary citation form at `_01`, with retained synonyms strictly at `_02+`.
    primary_cit_fids: set[str] = {
        cell.form.form_id
        for p in leaf_paradigms
        for cell in p.cells
        if cell.is_citation or cell.cell_id == p.citation_cell_id
    }
    forms_by_pair: dict[tuple[str, str], list[WordForm]] = {}
    for form in leaf_forms:
        forms_by_pair.setdefault((form.variety_id, form.concept_id), []).append(form)

    raw_to_blind_form: dict[str, str] = {}
    blind_to_raw_form: dict[str, str] = {}
    for variety_id, concept_id in sorted(forms_by_pair):
        grp_forms = forms_by_pair[(variety_id, concept_id)]
        has_par_cit = any(f.form_id in primary_cit_fids for f in grp_forms)
        first_non_syn_fid = next(
            (f.form_id for f in grp_forms if "_syn" not in f.form_id),
            grp_forms[0].form_id,
        )
        group = sorted(
            grp_forms,
            key=lambda f: (
                0
                if (
                    f.form_id in primary_cit_fids
                    or (not has_par_cit and f.form_id == first_non_syn_fid)
                )
                else 1,
                1 if "_syn" in f.form_id else 0,
                hashlib.sha256(f"{family_id}:form:{f.form_id}".encode("utf-8")).hexdigest(),
                f.form_id,
            ),
        )
        for idx, form in enumerate(group, start=1):
            blind_fid = _validate_cldf_id(
                f"F_{variety_id}_{concept_id}_{idx:02d}",
                field_name="FormTable.ID",
            )
            if form.form_id in raw_to_blind_form:
                raise ValueError(f"Duplicate leaf form_id {form.form_id!r}")
            raw_to_blind_form[form.form_id] = blind_fid
            blind_to_raw_form[blind_fid] = form.form_id

    return BlindExportMaps(
        raw_to_blind_cognateset=raw_to_blind_cog,
        blind_to_raw_cognateset=blind_to_raw_cog,
        raw_to_blind_form_id=raw_to_blind_form,
        blind_to_raw_form_id=blind_to_raw_form,
    )


def compute_cldf_dataset_sha256(cldf_dir: Path | str) -> str:
    """Compute a deterministic SHA-256 digest over all regular files in ``cldf_dir``."""
    root = Path(cldf_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CLDF directory does not exist: {root}")
    entries: list[str] = []
    for path in sorted(p for p in root.iterdir() if p.is_file()):
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{path.name}:{file_digest}")
    if not entries:
        raise ValueError(f"CLDF directory contains no files: {root}")
    payload = ("\n".join(entries) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_and_extract_slices(
    form: WordForm,
    *,
    transcribe_stress: bool = False,
    stress_system: str | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[str, int, int, tuple[str, ...]], ...]]:
    """Serialize tokens and enforce strict disjoint complete morpheme-slice invariants."""
    raw_tokens = apply_stress_mark_to_form_tokens(
        form,
        transcribe_stress=transcribe_stress,
        stress_system=stress_system,
    )
    tokens = tuple(validate_cldf_segment_token(tok) for tok in raw_tokens)
    raw_slices = form.compute_morpheme_slices()
    if not raw_slices:
        raise ValueError(f"Form {form.form_id!r} produced zero morpheme slices")

    covered: set[int] = set()
    seen_morph_ids: set[str] = set()
    prev_end = 0
    resolved_slices: list[tuple[str, int, int, tuple[str, ...]]] = []
    for morph_id, start, end, orig_slice_tokens in raw_slices:
        if morph_id in seen_morph_ids:
            raise ValueError(
                f"Form {form.form_id!r} splits morph {morph_id!r} across multiple discontinuous slices"
            )
        seen_morph_ids.add(morph_id)
        if start < 1 or end < start or end > len(tokens):
            raise ValueError(
                f"Form {form.form_id!r} morph {morph_id!r} has out-of-range slice {start}:{end} "
                f"for {len(tokens)} tokens"
            )
        if start <= prev_end:
            raise ValueError(
                f"Form {form.form_id!r} has overlapping or unsorted morpheme slices "
                f"(prev_end={prev_end}, start={start})"
            )
        span_tokens = tokens[start - 1 : end]
        bare_span = tuple(t.lstrip("ˈˌ") for t in span_tokens)
        if bare_span != orig_slice_tokens:
            raise ValueError(
                f"Form {form.form_id!r} slice tokens {orig_slice_tokens!r} do not match "
                f"serialized tokens {span_tokens!r}"
            )
        for one_based_idx in range(start, end + 1):
            tok = tokens[one_based_idx - 1]
            if is_boundary_token(tok):
                raise ValueError(
                    f"Form {form.form_id!r} morph {morph_id!r} slice {start}:{end} "
                    f"illegally includes boundary token {tok!r} at index {one_based_idx}"
                )
            covered.add(one_based_idx)
        prev_end = end
        resolved_slices.append((morph_id, start, end, span_tokens))

    expected_non_boundary = {
        idx for idx, tok in enumerate(tokens, start=1) if not is_boundary_token(tok)
    }
    if not expected_non_boundary:
        raise ValueError(f"Form {form.form_id!r} has no non-boundary tokens")
    if covered != expected_non_boundary:
        missing = sorted(expected_non_boundary - covered)
        raise ValueError(
            f"Form {form.form_id!r} morpheme slices do not cover all non-boundary tokens "
            f"(missing 1-based indices: {missing})"
        )
    return tokens, tuple(resolved_slices)


def write_cldf_wordlist(
    bundle_root: Path | str,
    *,
    config: SimulationConfig,
    phylogeny: SimulatedPhylogeny,
    leaf_forms: Sequence[WordForm],
    concept_glosses: Mapping[str, str] | None = None,
    leaf_paradigms: Sequence[InflectionalParadigm] = (),
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    blind_mode: bool = True,
    debug_glosses: bool | None = None,
    expose_loans_in_cldf: bool = False,
    export_paradigms: bool | None = None,
    branch_lengths: Mapping[str, float] | None = None,
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    blind_maps: BlindExportMaps | None = None,
    leaf_stress_transcribed: Mapping[str, bool] | None = None,
    compact_json: bool = False,
) -> CLDFExportResult:
    """Write a complete ``pycldf``-valid CLDF Wordlist and Newick files under ``bundle_root``.

    Parameters
    ----------
    bundle_root:
        Target family directory (typically ``<out>/<family_id>``). CLDF files are
        written to ``<bundle_root>/cldf/`` and Newick trees to ``<bundle_root>/tree.nwk``
        and ``<bundle_root>/tree_dataset_scoped.nwk``.
    config:
        Simulation configuration providing ``family_id``, morphology/lexicon/borrowing
        export flags, and preset metadata.
    phylogeny:
        Simulated phylogeny whose leaves populate ``LanguageTable`` and whose rooted
        Newick populates ``trees.csv`` and ``tree*.nwk``.
    leaf_forms:
        Observed leaf ``WordForm`` records (only leaf varieties are allowed in CLDF).
    concept_glosses:
        Optional mapping ``concept_id -> gloss`` emitted only when ``debug_glosses=True``.
    leaf_paradigms:
        Optional observed leaf ``InflectionalParadigm`` records exported into
        ``cldf/paradigms.csv`` when ``export_paradigms=True``.
    cognate_overrides:
        Optional mapping ``(form_id, morph_id) -> (cognateset_id, doubt)`` overriding
        default etymon/doubt resolution (e.g. for stratified loans or lumping noise).
    blind_mode:
        When ``True`` (default), enforces blind-safe opaque naming and omits
        ``Concepticon_ID`` and geographic coordinates.
    debug_glosses:
        Override ``config.lexicon.debug_glosses`` for ``ParameterTable.Name``.
    expose_loans_in_cldf:
        When ``True``, populates ``FormTable.Loan`` with each form's true ``is_loan``;
        when ``False`` (default blind mode), emits ``False`` for all rows.
    export_paradigms:
        Override ``config.morphology.export_paradigms`` for emitting ``paradigms.csv``.
    branch_lengths:
        Optional branch-length mapping (e.g. clock-scaled lengths) exported as a
        secondary tree row in ``trees.csv``.
    """
    root_path = Path(bundle_root)
    cldf_dir = root_path / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)

    # Ensure strictly one *-metadata.json file exists in cldf/.
    for stale_meta in cldf_dir.glob("*-metadata.json"):
        stale_meta.unlink()

    use_debug_glosses = (
        config.lexicon.debug_glosses if debug_glosses is None else bool(debug_glosses)
    )
    use_export_paradigms = (
        config.morphology.export_paradigms
        if export_paradigms is None
        else bool(export_paradigms)
    )
    effective_blind_mode = bool(blind_mode) and not (use_debug_glosses or expose_loans_in_cldf)

    leaf_id_set = set(phylogeny.leaf_ids)
    sorted_forms = sorted(
        leaf_forms,
        key=lambda f: (f.variety_id, f.concept_id, f.form_id),
    )
    if not sorted_forms:
        raise ValueError("leaf_forms must contain at least one observed leaf WordForm")

    seen_form_ids: set[str] = set()
    concept_ids_set: set[str] = set()
    for form in sorted_forms:
        if form.variety_id not in leaf_id_set:
            raise ValueError(
                f"Form {form.form_id!r} has variety_id={form.variety_id!r}, which is not "
                f"an observed leaf in phylogeny.leaf_ids {phylogeny.leaf_ids}"
            )
        _validate_cldf_id(form.form_id, field_name="FormTable.ID")
        _validate_cldf_id(form.variety_id, field_name="Language_ID")
        _validate_cldf_id(form.concept_id, field_name="Parameter_ID")
        if form.form_id in seen_form_ids:
            raise ValueError(f"Duplicate leaf form_id {form.form_id!r}")
        seen_form_ids.add(form.form_id)
        concept_ids_set.add(form.concept_id)

    sorted_paradigms: list[InflectionalParadigm] = []
    if use_export_paradigms:
        for paradigm in sorted(
            leaf_paradigms,
            key=lambda p: (p.variety_id, p.concept_id, p.paradigm_id),
        ):
            if paradigm.variety_id not in leaf_id_set:
                raise ValueError(
                    f"Paradigm {paradigm.paradigm_id!r} has non-leaf variety_id "
                    f"{paradigm.variety_id!r}; internal paradigms must stay in truth/paradigms.json"
                )
            _validate_cldf_id(paradigm.variety_id, field_name="Language_ID")
            _validate_cldf_id(paradigm.concept_id, field_name="Parameter_ID")
            concept_ids_set.add(paradigm.concept_id)
            sorted_paradigms.append(paradigm)

    # Initialize pycldf Wordlist schema.
    dataset = pycldf.Wordlist.in_dir(cldf_dir)
    dataset.properties["dc:identifier"] = config.family_id
    dataset.properties["dc:title"] = f"SynthPhylo synthetic wordlist ({config.family_id})"

    # 1. LanguageTable (NO Latitude/Longitude per Lyle Campbell blind-geography rule).
    dataset.add_component("LanguageTable")
    dataset.remove_columns("LanguageTable", "Latitude", "Longitude", "ISO639P3code")

    # 2. ParameterTable (NEVER emit Concepticon_ID in blind mode).
    dataset.add_component("ParameterTable")
    dataset.remove_columns("ParameterTable", "Description", "ColumnSpec")

    # 3. FormTable (Loan boolean; NEVER emit Cognateset_ID on FormTable).
    dataset.add_columns(
        "FormTable",
        {"name": "Loan", "datatype": "boolean"},
    )

    # 4. CognateTable (Segment_Slice with exact CLDF segmentSlice propertyUrl + Doubt boolean).
    dataset.add_component("CognateTable")
    dataset.add_columns(
        "CognateTable",
        {"name": "Doubt", "datatype": "boolean"},
    )
    seg_slice_col = dataset["CognateTable", "Segment_Slice"]
    if str(seg_slice_col.propertyUrl) != SEGMENT_SLICE_PROPERTY_URL:
        raise RuntimeError(
            f"Unexpected CognateTable.Segment_Slice propertyUrl: {seg_slice_col.propertyUrl}"
        )

    # 5. trees.csv (custom CSVW table so explicit internal node labels validate cleanly).
    dataset.add_table(
        "trees.csv",
        {"name": "ID", "datatype": "string", "required": True},
        {"name": "Name", "datatype": "string", "required": True},
        {"name": "Description", "datatype": "string", "required": False},
        {"name": "Newick", "datatype": "string", "required": True},
        primaryKey="ID",
    )

    # 6. Optional paradigms.csv registered cleanly with foreign keys.
    if use_export_paradigms:
        dataset.add_table(
            "paradigms.csv",
            {"name": "ID", "datatype": "string", "required": True},
            {"name": "Language_ID", "datatype": "string", "required": True},
            {"name": "Parameter_ID", "datatype": "string", "required": True},
            {"name": "Cell_ID", "datatype": "string", "required": True},
            {"name": "Is_Citation", "datatype": "boolean", "required": True},
            {"name": "Form", "datatype": "string", "required": True},
            {"name": "Segments", "datatype": "string", "separator": " ", "required": True},
            {"name": "Etymon_ID", "datatype": "string", "required": True},
            primaryKey="ID",
        )
        dataset.add_foreign_key("paradigms.csv", "Language_ID", "languages.csv", "ID")
        dataset.add_foreign_key("paradigms.csv", "Parameter_ID", "parameters.csv", "ID")

    # Populate rows deterministically.
    language_rows = [
        {
            "ID": _validate_cldf_id(lang_id, field_name="LanguageTable.ID"),
            "Name": lang_id,
            "Macroarea": "",
            "Glottocode": "",
        }
        for lang_id in phylogeny.leaf_ids
    ]

    sorted_concept_ids = sorted(concept_ids_set)
    parameter_rows = [
        {
            "ID": cid,
            "Name": (
                unicodedata.normalize("NFC", concept_glosses[cid])
                if (use_debug_glosses and concept_glosses is not None and cid in concept_glosses)
                else cid
            ),
        }
        for cid in sorted_concept_ids
    ]

    active_blind_maps: BlindExportMaps | None = None
    if effective_blind_mode:
        active_blind_maps = (
            blind_maps
            if blind_maps is not None
            else build_blind_export_maps(
                family_id=config.family_id,
                leaf_forms=sorted_forms,
                loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                leaf_paradigms=sorted_paradigms,
                proto_lexicons=proto_lexicons,
                cognate_overrides=cognate_overrides,
            )
        )
        sorted_forms = sorted(
            sorted_forms,
            key=lambda f: (
                f.variety_id,
                f.concept_id,
                active_blind_maps.raw_to_blind_form_id[f.form_id],
            ),
        )

    node_stress_systems = (
        proto_lexicons.node_stress_systems if proto_lexicons is not None else {}
    )
    resolved_stress_map = (
        dict(leaf_stress_transcribed)
        if leaf_stress_transcribed is not None
        else resolve_leaf_stress_transcription_map(
            config,
            phylogeny.leaf_ids,
            node_stress_systems or None,
        )
    )

    form_rows: list[dict[str, object]] = []
    cognate_rows: list[dict[str, object]] = []
    seen_cog_ids: set[str] = set()

    for form in sorted_forms:
        tokens, slices = _validate_and_extract_slices(
            form,
            transcribe_stress=bool(resolved_stress_map.get(form.variety_id, False)),
            stress_system=node_stress_systems.get(
                form.variety_id, config.prosody_tone.stress_system
            ),
        )
        surface = format_surface_form(tokens)
        morph_by_id = {m.morph_id: m for m in form.morphs}
        exported_form_id = (
            active_blind_maps.raw_to_blind_form_id[form.form_id]
            if active_blind_maps is not None
            else form.form_id
        )

        form_rows.append(
            {
                "ID": exported_form_id,
                "Language_ID": form.variety_id,
                "Parameter_ID": form.concept_id,
                "Form": surface,
                "Segments": list(tokens),
                "Loan": bool(form.is_loan) if expose_loans_in_cldf else False,
                "Comment": "",
                "Source": [],
            }
        )

        for slice_idx, (morph_id, start, end, _slice_tokens) in enumerate(slices, start=1):
            morph = morph_by_id[morph_id]
            raw_cognateset_id, doubt = resolve_cognate_assignment(
                form,
                morph,
                loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                cognate_overrides=cognate_overrides,
            )
            exported_cogset_id = (
                active_blind_maps.raw_to_blind_cognateset[raw_cognateset_id]
                if active_blind_maps is not None
                else raw_cognateset_id
            )
            cog_id = f"COG_{exported_form_id}_{slice_idx:02d}"
            _validate_cldf_id(cog_id, field_name="CognateTable.ID")
            if cog_id in seen_cog_ids:
                raise ValueError(f"Duplicate CognateTable ID {cog_id!r}")
            seen_cog_ids.add(cog_id)

            cognate_rows.append(
                {
                    "ID": cog_id,
                    "Form_ID": exported_form_id,
                    "Cognateset_ID": exported_cogset_id,
                    "Segment_Slice": [f"{start}:{end}"],
                    "Alignment": [],
                    "Doubt": doubt,
                    "Source": [],
                }
            )

    bare_newick = phylogeny.to_newick()
    scoped_newick = phylogeny.to_newick(dataset_prefix=config.family_id)
    tree_rows: list[dict[str, object]] = [
        {
            "ID": "T01",
            "Name": config.family_id,
            "Description": "Simulated rooted phylogeny with explicit internal node IDs (calendar ky)",
            "Newick": bare_newick,
        }
    ]
    if branch_lengths is not None and not effective_blind_mode:
        effective_newick = phylogeny.to_newick(branch_lengths=branch_lengths)
        tree_rows.append(
            {
                "ID": "T02",
                "Name": f"{config.family_id}_effective",
                "Description": "Simulated rooted phylogeny with clock-scaled branch lengths",
                "Newick": effective_newick,
            }
        )

    paradigm_rows: list[dict[str, object]] = []
    if use_export_paradigms:
        seen_par_ids: set[str] = set()
        for paradigm in sorted_paradigms:
            par_transcribe = bool(resolved_stress_map.get(paradigm.variety_id, False))
            par_stress_sys = node_stress_systems.get(
                paradigm.variety_id, config.prosody_tone.stress_system
            )
            for cell_idx, cell in enumerate(paradigm.cells, start=1):
                cell_tokens = tuple(
                    validate_cldf_segment_token(tok)
                    for tok in apply_stress_mark_to_form_tokens(
                        cell.form,
                        transcribe_stress=par_transcribe,
                        stress_system=par_stress_sys,
                    )
                )
                cell_surface = format_surface_form(cell_tokens)
                par_row_id = _sanitize_cldf_id(
                    f"P_{paradigm.variety_id}_{paradigm.concept_id}_{cell.cell_id}"
                )
                if par_row_id in seen_par_ids:
                    par_row_id = _sanitize_cldf_id(
                        f"P_{paradigm.variety_id}_{paradigm.concept_id}_{cell.cell_id}_{cell_idx:02d}"
                    )
                if par_row_id in seen_par_ids:
                    raise ValueError(f"Duplicate paradigms.csv ID {par_row_id!r}")
                seen_par_ids.add(par_row_id)
                raw_par_etymon = resolve_paradigm_stem_cognateset(
                    paradigm,
                    cell,
                    loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                    cognate_overrides=cognate_overrides,
                )
                exported_par_etymon = (
                    active_blind_maps.raw_to_blind_cognateset[raw_par_etymon]
                    if active_blind_maps is not None
                    else raw_par_etymon
                )
                paradigm_rows.append(
                    {
                        "ID": par_row_id,
                        "Language_ID": paradigm.variety_id,
                        "Parameter_ID": paradigm.concept_id,
                        "Cell_ID": cell.cell_id,
                        "Is_Citation": bool(cell.is_citation),
                        "Form": cell_surface,
                        "Segments": list(cell_tokens),
                        "Etymon_ID": exported_par_etymon,
                    }
                )

    tables_payload: dict[str, list[dict[str, object]]] = {
        "LanguageTable": language_rows,
        "ParameterTable": parameter_rows,
        "FormTable": form_rows,
        "CognateTable": cognate_rows,
        "trees.csv": tree_rows,
    }
    if use_export_paradigms:
        tables_payload["paradigms.csv"] = paradigm_rows

    dataset.write(**tables_payload)

    # Write standalone Newick files at bundle root.
    tree_path = root_path / "tree.nwk"
    tree_scoped_path = root_path / "tree_dataset_scoped.nwk"
    tree_path.write_text(bare_newick + "\n", encoding="utf-8")
    tree_scoped_path.write_text(scoped_newick + "\n", encoding="utf-8")

    metadata_path = cldf_dir / "Wordlist-metadata.json"
    if compact_json and metadata_path.is_file():
        meta_obj = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_path.write_text(
            json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    cldf_files = tuple(sorted(p.name for p in cldf_dir.iterdir() if p.is_file()))
    dataset_sha = compute_cldf_dataset_sha256(cldf_dir)

    return CLDFExportResult(
        bundle_root=root_path,
        cldf_dir=cldf_dir,
        metadata_path=metadata_path,
        cldf_files=cldf_files,
        tree_path=tree_path,
        tree_dataset_scoped_path=tree_scoped_path,
        dataset_sha256=dataset_sha,
        num_languages=len(language_rows),
        num_concepts=len(parameter_rows),
        num_forms=len(form_rows),
        num_cognate_rows=len(cognate_rows),
        num_paradigm_rows=len(paradigm_rows),
        has_paradigms_table=use_export_paradigms,
        blind_mode=effective_blind_mode,
        blind_cognateset_map=(
            dict(active_blind_maps.blind_to_raw_cognateset)
            if active_blind_maps is not None
            else {}
        ),
        blind_form_id_map=(
            dict(active_blind_maps.blind_to_raw_form_id)
            if active_blind_maps is not None
            else {}
        ),
        leaf_stress_transcribed=resolved_stress_map,
    )


# ---------------------------------------------------------------------------
# Physical Zero-Leakage Isolation (`--blind-leaf-bundle`)
# ---------------------------------------------------------------------------

_ALLOWED_SOLVER_CLDF_FILES: Final[frozenset[str]] = frozenset(
    {
        "Wordlist-metadata.json",
        "languages.csv",
        "parameters.csv",
        "forms.csv",
        "paradigms.csv",
    }
)
_FORBIDDEN_SOLVER_PATH_KEYWORDS: Final[tuple[str, ...]] = (
    "oracle",
    "truth",
    "workbench",
    "generation_manifest",
    "full_phoneme_classes",
)
_FORBIDDEN_SOLVER_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".nwk", ".newick", ".tre", ".tree"}
)
_FORBIDDEN_SOLVER_TEXT_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("outgroup label (OUT#)", re.compile(r"(?<![A-Za-z0-9])OUT\d+(?![A-Za-z0-9])")),
    ("internal node label (N#)", re.compile(r"(?<![A-Za-z0-9])N\d+(?![A-Za-z0-9])")),
    ("superroot label", re.compile(r"(?<![A-Za-z0-9])N_SUPERROOT(?![A-Za-z0-9])")),
    ("etymon prefix (ETY_)", re.compile(r"ETY_")),
    ("cognateset prefix (COG_)", re.compile(r"COG_")),
    ("latent pool prefix (POOL_)", re.compile(r"POOL_")),
    ("loan provenance tag (_loan)", re.compile(r"_loan", re.IGNORECASE)),
    ("coinage provenance tag (_coin)", re.compile(r"_coin", re.IGNORECASE)),
    ("lumping provenance tag (_lump)", re.compile(r"_lump", re.IGNORECASE)),
)
_SPECIFIC_PRESET_TOKENS: Final[tuple[str, ...]] = tuple(
    p.value
    for p in PresetName
    if p.value not in {"open", "standard"}
)
_ALL_PRESET_TOKENS: Final[tuple[str, ...]] = tuple(p.value for p in PresetName)
_BLIND_LEAF_ID_RE: Final[re.Pattern[str]] = re.compile(r"^L\d+$")
_BLIND_CONCEPT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^CONCEPT_\d+$")


def build_blind_leaf_permutation(
    *,
    family_id: str,
    seed: int,
    leaf_ids: Sequence[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Deterministically permute ALL true leaf IDs (including any ``OUT01``) to ``L01..LM``."""
    unique_leaves = list(dict.fromkeys(leaf_ids))
    if len(unique_leaves) < 2:
        raise ValueError(f"Expected >= 2 unique leaf IDs, got {len(unique_leaves)}")
    ordered = sorted(
        unique_leaves,
        key=lambda lid: (
            hashlib.sha256(f"{family_id}:{seed}:blind_leaf:{lid}".encode("utf-8")).hexdigest(),
            lid,
        ),
    )
    width = max(2, len(str(len(ordered))))
    raw_to_blind: dict[str, str] = {}
    blind_to_raw: dict[str, str] = {}
    for idx, raw_lid in enumerate(ordered, start=1):
        blind_lid = f"L{idx:0{width}d}"
        raw_to_blind[raw_lid] = blind_lid
        blind_to_raw[blind_lid] = raw_lid
    return raw_to_blind, blind_to_raw


def build_blind_solver_export_maps(
    *,
    family_id: str,
    seed: int,
    leaf_ids: Sequence[str],
    leaf_forms: Sequence[WordForm],
    loan_cognacy_mode: LoanCognacyMode,
    leaf_paradigms: Sequence[InflectionalParadigm] = (),
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
) -> BlindExportMaps:
    """Build deterministic shuffled leaf, opaque form, opaque cell, and cognateset maps."""
    raw_to_blind_leaf, blind_to_raw_leaf = build_blind_leaf_permutation(
        family_id=family_id,
        seed=seed,
        leaf_ids=leaf_ids,
    )

    raw_cog_keys: set[str] = set()
    for form in leaf_forms:
        for morph in form.morphs:
            cog_key, _ = resolve_cognate_assignment(
                form,
                morph,
                loan_cognacy_mode=loan_cognacy_mode,
                cognate_overrides=cognate_overrides,
            )
            raw_cog_keys.add(cog_key)
    for paradigm in leaf_paradigms:
        for cell in paradigm.cells:
            raw_cog_keys.add(
                resolve_paradigm_stem_cognateset(
                    paradigm,
                    cell,
                    loan_cognacy_mode=loan_cognacy_mode,
                    cognate_overrides=cognate_overrides,
                )
            )
    if proto_lexicons is not None:
        for pf in proto_lexicons.proto_forms:
            raw_cog_keys.add(_sanitize_cldf_id(pf.etymon_id))
            for sl in pf.morpheme_slices:
                raw_cog_keys.add(_sanitize_cldf_id(sl.etymon_id))

    ordered_cogs = sorted(
        raw_cog_keys,
        key=lambda raw_id: (
            hashlib.sha256(f"{family_id}:{seed}:cog:{raw_id}".encode("utf-8")).hexdigest(),
            raw_id,
        ),
    )
    raw_to_blind_cog: dict[str, str] = {}
    blind_to_raw_cog: dict[str, str] = {}
    for idx, raw_id in enumerate(ordered_cogs, start=1):
        blind_id = f"COG_{idx:04d}"
        raw_to_blind_cog[raw_id] = blind_id
        blind_to_raw_cog[blind_id] = raw_id

    # Map every leaf form_id using the SHUFFLED solver leaf ID so neither DFS order nor OUT01 leaks.
    # Iter-3 RC5: Always place the active paradigm citation cell (`is_citation=True`) /
    # primary citation form at `_01`, with retained synonyms strictly at `_02+`.
    primary_cit_fids: set[str] = {
        cell.form.form_id
        for p in leaf_paradigms
        for cell in p.cells
        if cell.is_citation or cell.cell_id == p.citation_cell_id
    }
    forms_by_pair: dict[tuple[str, str], list[WordForm]] = {}
    for form in leaf_forms:
        blind_lid = raw_to_blind_leaf[form.variety_id]
        forms_by_pair.setdefault((blind_lid, form.concept_id), []).append(form)

    raw_to_blind_form: dict[str, str] = {}
    blind_to_raw_form: dict[str, str] = {}
    for blind_lid, concept_id in sorted(forms_by_pair):
        grp_forms = forms_by_pair[(blind_lid, concept_id)]
        has_par_cit = any(f.form_id in primary_cit_fids for f in grp_forms)
        first_non_syn_fid = next(
            (f.form_id for f in grp_forms if "_syn" not in f.form_id),
            grp_forms[0].form_id,
        )
        group = sorted(
            grp_forms,
            key=lambda f: (
                0
                if (
                    f.form_id in primary_cit_fids
                    or (not has_par_cit and f.form_id == first_non_syn_fid)
                )
                else 1,
                1 if "_syn" in f.form_id else 0,
                hashlib.sha256(f"{family_id}:{seed}:form:{f.form_id}".encode("utf-8")).hexdigest(),
                f.form_id,
            ),
        )
        for idx, form in enumerate(group, start=1):
            blind_fid = _validate_cldf_id(
                f"F_{blind_lid}_{concept_id}_{idx:02d}",
                field_name="FormTable.ID",
            )
            if form.form_id in raw_to_blind_form:
                raise ValueError(f"Duplicate leaf form_id {form.form_id!r}")
            raw_to_blind_form[form.form_id] = blind_fid
            blind_to_raw_form[blind_fid] = form.form_id

    # Map paradigm cell_ids deterministically to opaque CELL_01..CELL_K.
    raw_cell_ids = sorted(
        {cell.cell_id for p in leaf_paradigms for cell in p.cells},
        key=lambda cid: (
            hashlib.sha256(f"{family_id}:{seed}:cell:{cid}".encode("utf-8")).hexdigest(),
            cid,
        ),
    )
    cell_width = max(2, len(str(max(1, len(raw_cell_ids)))))
    raw_to_blind_cell: dict[str, str] = {}
    blind_to_raw_cell: dict[str, str] = {}
    for idx, raw_cid in enumerate(raw_cell_ids, start=1):
        blind_cid = f"CELL_{idx:0{cell_width}d}"
        raw_to_blind_cell[raw_cid] = blind_cid
        blind_to_raw_cell[blind_cid] = raw_cid

    return BlindExportMaps(
        raw_to_blind_cognateset=raw_to_blind_cog,
        blind_to_raw_cognateset=blind_to_raw_cog,
        raw_to_blind_form_id=raw_to_blind_form,
        blind_to_raw_form_id=blind_to_raw_form,
        raw_to_blind_leaf=raw_to_blind_leaf,
        blind_to_raw_leaf=blind_to_raw_leaf,
        raw_to_blind_cell=raw_to_blind_cell,
        blind_to_raw_cell=blind_to_raw_cell,
    )


def _write_csv_table(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_blind_solver_cldf(
    bundle_root: Path | str,
    *,
    config: SimulationConfig,
    phylogeny: SimulatedPhylogeny,
    leaf_forms: Sequence[WordForm],
    leaf_paradigms: Sequence[InflectionalParadigm] = (),
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    export_paradigms: bool | None = None,
    include_leaf_phoneme_classes: bool = True,
    branch_lengths: Mapping[str, float] | None = None,
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    blind_maps: BlindExportMaps | None = None,
    leaf_stress_transcribed: Mapping[str, bool] | None = None,
    compact_json: bool = False,
) -> BlindSolverCLDFExportResult:
    """Write physically isolated ``solver_input/`` (zero-leakage) and ``truth/cldf_truth/`` tables."""
    from conlang_cognate_generation.phonology.rules import compile_leaf_only_phoneme_classes_file
    from conlang_cognate_generation.schemas.sidecars import BlindSolverManifest

    root_path = Path(bundle_root)
    solver_input_dir = root_path / "solver_input"
    solver_cldf_dir = solver_input_dir / "cldf"
    truth_dir = root_path / "truth"
    truth_cldf_dir = truth_dir / "cldf_truth"

    solver_cldf_dir.mkdir(parents=True, exist_ok=True)
    truth_cldf_dir.mkdir(parents=True, exist_ok=True)

    for stale_meta in solver_cldf_dir.glob("*-metadata.json"):
        stale_meta.unlink()

    use_export_paradigms = (
        config.morphology.export_paradigms
        if export_paradigms is None
        else bool(export_paradigms)
    )

    leaf_id_set = set(phylogeny.leaf_ids)
    if not leaf_forms:
        raise ValueError("leaf_forms must contain at least one observed leaf WordForm")

    seen_form_ids: set[str] = set()
    concept_ids_set: set[str] = set()
    for form in leaf_forms:
        if form.variety_id not in leaf_id_set:
            raise ValueError(
                f"Form {form.form_id!r} has variety_id={form.variety_id!r}, which is not "
                f"an observed leaf in phylogeny.leaf_ids {phylogeny.leaf_ids}"
            )
        _validate_cldf_id(form.concept_id, field_name="Parameter_ID")
        if form.form_id in seen_form_ids:
            raise ValueError(f"Duplicate leaf form_id {form.form_id!r}")
        seen_form_ids.add(form.form_id)
        concept_ids_set.add(form.concept_id)

    sorted_paradigms: list[InflectionalParadigm] = []
    if use_export_paradigms:
        for paradigm in sorted(
            leaf_paradigms,
            key=lambda p: (p.variety_id, p.concept_id, p.paradigm_id),
        ):
            if paradigm.variety_id not in leaf_id_set:
                raise ValueError(
                    f"Paradigm {paradigm.paradigm_id!r} has non-leaf variety_id "
                    f"{paradigm.variety_id!r}"
                )
            _validate_cldf_id(paradigm.concept_id, field_name="Parameter_ID")
            concept_ids_set.add(paradigm.concept_id)
            sorted_paradigms.append(paradigm)

    # truth/cldf_truth/cognates.csv and paradigms_etymons.csv must ALWAYS contain 100% clean
    # ground-truth cognacy without fieldwork cognate-lumping overrides.
    _ = cognate_overrides
    active_maps = (
        blind_maps
        if blind_maps is not None and blind_maps.raw_to_blind_leaf
        else build_blind_solver_export_maps(
            family_id=config.family_id,
            seed=config.seed,
            leaf_ids=phylogeny.leaf_ids,
            leaf_forms=leaf_forms,
            loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
            leaf_paradigms=sorted_paradigms,
            proto_lexicons=proto_lexicons,
            cognate_overrides=None,
        )
    )

    # 1. Initialize sanitized pycldf Wordlist under solver_input/cldf/
    dataset = pycldf.Wordlist.in_dir(solver_cldf_dir)
    dataset.properties["dc:identifier"] = config.family_id
    dataset.properties["dc:title"] = "Blind lexical wordlist"

    dataset.add_component("LanguageTable")
    dataset.remove_columns(
        "LanguageTable",
        "Latitude",
        "Longitude",
        "ISO639P3code",
        "Glottocode",
        "Macroarea",
    )

    dataset.add_component("ParameterTable")
    dataset.remove_columns("ParameterTable", "Description", "ColumnSpec")

    dataset.remove_columns("FormTable", "Comment", "Source")

    if use_export_paradigms:
        dataset.add_table(
            "paradigms.csv",
            {"name": "ID", "datatype": "string", "required": True},
            {"name": "Language_ID", "datatype": "string", "required": True},
            {"name": "Parameter_ID", "datatype": "string", "required": True},
            {"name": "Cell_ID", "datatype": "string", "required": True},
            {"name": "Is_Citation", "datatype": "boolean", "required": True},
            {"name": "Form", "datatype": "string", "required": True},
            {"name": "Segments", "datatype": "string", "separator": " ", "required": True},
            primaryKey="ID",
        )
        dataset.add_foreign_key("paradigms.csv", "Language_ID", "languages.csv", "ID")
        dataset.add_foreign_key("paradigms.csv", "Parameter_ID", "parameters.csv", "ID")

    # 2. Populate solver_input tables strictly ordered by shuffled blind IDs.
    shuffled_leaf_ids = sorted(active_maps.blind_to_raw_leaf.keys())
    language_rows = [
        {"ID": blind_lid, "Name": blind_lid}
        for blind_lid in shuffled_leaf_ids
    ]

    sorted_concept_ids = sorted(concept_ids_set)
    parameter_rows = [
        {"ID": cid, "Name": cid}
        for cid in sorted_concept_ids
    ]

    sorted_forms = sorted(
        leaf_forms,
        key=lambda f: (
            active_maps.raw_to_blind_leaf[f.variety_id],
            f.concept_id,
            active_maps.raw_to_blind_form_id[f.form_id],
        ),
    )

    node_stress_systems_b = (
        proto_lexicons.node_stress_systems if proto_lexicons is not None else {}
    )
    resolved_stress_map = (
        dict(leaf_stress_transcribed)
        if leaf_stress_transcribed is not None
        else resolve_leaf_stress_transcription_map(
            config,
            phylogeny.leaf_ids,
            node_stress_systems_b or None,
        )
    )

    solver_form_rows: list[dict[str, object]] = []
    truth_cognate_rows: list[dict[str, object]] = []
    truth_loan_rows: list[dict[str, object]] = []
    seen_cog_ids: set[str] = set()

    for form in sorted_forms:
        tokens, slices = _validate_and_extract_slices(
            form,
            transcribe_stress=bool(resolved_stress_map.get(form.variety_id, False)),
            stress_system=node_stress_systems_b.get(
                form.variety_id, config.prosody_tone.stress_system
            ),
        )
        surface = format_surface_form(tokens)
        morph_by_id = {m.morph_id: m for m in form.morphs}
        blind_lid = active_maps.raw_to_blind_leaf[form.variety_id]
        blind_fid = active_maps.raw_to_blind_form_id[form.form_id]

        solver_form_rows.append(
            {
                "ID": blind_fid,
                "Language_ID": blind_lid,
                "Parameter_ID": form.concept_id,
                "Form": surface,
                "Segments": list(tokens),
            }
        )

        truth_loan_rows.append(
            {
                "Form_ID": blind_fid,
                "Raw_Form_ID": form.form_id,
                "Language_ID": blind_lid,
                "Raw_Language_ID": form.variety_id,
                "Parameter_ID": form.concept_id,
                "Loan": "true" if form.is_loan else "false",
                "Loan_Event_ID": form.loan_event_id or "",
                "Has_Noise": "true" if form.has_noise else "false",
                "Noise_Channels": ",".join(form.noise_channels),
                "Segments": " ".join(tokens),
            }
        )

        for slice_idx, (morph_id, start, end, _slice_tokens) in enumerate(slices, start=1):
            morph = morph_by_id[morph_id]
            raw_cognateset_id, doubt = resolve_cognate_assignment(
                form,
                morph,
                loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                cognate_overrides=None,
            )
            exported_cogset_id = active_maps.raw_to_blind_cognateset[raw_cognateset_id]
            cog_id = f"COG_{blind_fid}_{slice_idx:02d}"
            _validate_cldf_id(cog_id, field_name="CognateTable.ID")
            if cog_id in seen_cog_ids:
                raise ValueError(f"Duplicate truth cognate ID {cog_id!r}")
            seen_cog_ids.add(cog_id)

            truth_cognate_rows.append(
                {
                    "ID": cog_id,
                    "Form_ID": blind_fid,
                    "Raw_Form_ID": form.form_id,
                    "Cognateset_ID": exported_cogset_id,
                    "Raw_Etymon_ID": morph.etymon_id,
                    "Segment_Slice": f"{start}:{end}",
                    "Doubt": "true" if doubt else "false",
                }
            )

    solver_paradigm_rows: list[dict[str, object]] = []
    truth_paradigm_rows: list[dict[str, object]] = []
    if use_export_paradigms:
        seen_par_ids: set[str] = set()
        blind_sorted_paradigms = sorted(
            sorted_paradigms,
            key=lambda p: (
                active_maps.raw_to_blind_leaf[p.variety_id],
                p.concept_id,
                p.paradigm_id,
            ),
        )
        for paradigm in blind_sorted_paradigms:
            blind_lid = active_maps.raw_to_blind_leaf[paradigm.variety_id]
            par_transcribe = bool(resolved_stress_map.get(paradigm.variety_id, False))
            par_stress_sys_b = node_stress_systems_b.get(
                paradigm.variety_id, config.prosody_tone.stress_system
            )
            ordered_cells = sorted(
                paradigm.cells,
                key=lambda c: active_maps.raw_to_blind_cell[c.cell_id],
            )
            for cell_idx, cell in enumerate(ordered_cells, start=1):
                cell_tokens = tuple(
                    validate_cldf_segment_token(tok)
                    for tok in apply_stress_mark_to_form_tokens(
                        cell.form,
                        transcribe_stress=par_transcribe,
                        stress_system=par_stress_sys_b,
                    )
                )
                cell_surface = format_surface_form(cell_tokens)
                opaque_cell_id = active_maps.raw_to_blind_cell[cell.cell_id]
                par_row_id = _sanitize_cldf_id(
                    f"P_{blind_lid}_{paradigm.concept_id}_{opaque_cell_id}"
                )
                if par_row_id in seen_par_ids:
                    par_row_id = _sanitize_cldf_id(
                        f"P_{blind_lid}_{paradigm.concept_id}_{opaque_cell_id}_{cell_idx:02d}"
                    )
                if par_row_id in seen_par_ids:
                    raise ValueError(f"Duplicate blind paradigms.csv ID {par_row_id!r}")
                seen_par_ids.add(par_row_id)

                raw_par_etymon = resolve_paradigm_stem_cognateset(
                    paradigm,
                    cell,
                    loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                    cognate_overrides=None,
                )
                exported_par_etymon = active_maps.raw_to_blind_cognateset[raw_par_etymon]

                solver_paradigm_rows.append(
                    {
                        "ID": par_row_id,
                        "Language_ID": blind_lid,
                        "Parameter_ID": paradigm.concept_id,
                        "Cell_ID": opaque_cell_id,
                        "Is_Citation": bool(cell.is_citation),
                        "Form": cell_surface,
                        "Segments": list(cell_tokens),
                    }
                )
                truth_paradigm_rows.append(
                    {
                        "ID": par_row_id,
                        "Language_ID": blind_lid,
                        "Raw_Language_ID": paradigm.variety_id,
                        "Parameter_ID": paradigm.concept_id,
                        "Cell_ID": opaque_cell_id,
                        "Raw_Cell_ID": cell.cell_id,
                        "Is_Citation": "true" if cell.is_citation else "false",
                        "Etymon_ID": exported_par_etymon,
                        "Raw_Etymon_ID": paradigm.stem_etymon_id,
                    }
                )

    tables_payload: dict[str, list[dict[str, object]]] = {
        "LanguageTable": language_rows,
        "ParameterTable": parameter_rows,
        "FormTable": solver_form_rows,
    }
    if use_export_paradigms:
        tables_payload["paradigms.csv"] = solver_paradigm_rows

    dataset.write(**tables_payload)

    # 3. Write optional leaf_phoneme_classes.json strictly from solver-visible leaf tokens.
    leaf_pc_path: Path | None = None
    if include_leaf_phoneme_classes:
        solver_visible_tokens: list[str] = []
        for row in solver_form_rows:
            segs_list = row.get("Segments")
            if isinstance(segs_list, list):
                solver_visible_tokens.extend(str(t) for t in segs_list)
        if use_export_paradigms:
            for row in solver_paradigm_rows:
                segs_list = row.get("Segments")
                if isinstance(segs_list, list):
                    solver_visible_tokens.extend(str(t) for t in segs_list)
        leaf_pc: PhonemeClassFile = compile_leaf_only_phoneme_classes_file(
            config.family_id,
            solver_visible_tokens,
            include_paradigms=False,
        )
        leaf_pc.resolved_classes()
        leaf_pc_path = solver_input_dir / "leaf_phoneme_classes.json"
        pc_payload = leaf_pc.model_dump(mode="json")
        pc_text = (
            json.dumps(pc_payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
            if compact_json
            else json.dumps(pc_payload, indent=2, sort_keys=True, ensure_ascii=False)
        )
        leaf_pc_path.write_text(pc_text + "\n", encoding="utf-8")

    # 4. Write solver_input/blind_manifest.json (`synthphylo-blind-input-v1`).
    cldf_sha = compute_cldf_dataset_sha256(solver_cldf_dir)
    blind_manifest = BlindSolverManifest(
        dataset_id=config.family_id,
        taxon_count=len(language_rows),
        concept_count=len(parameter_rows),
        form_count=len(solver_form_rows),
        include_paradigms=use_export_paradigms,
        has_leaf_phoneme_classes=(leaf_pc_path is not None),
        cldf_sha256=cldf_sha,
    )
    blind_manifest_path = solver_input_dir / "blind_manifest.json"
    bm_payload = blind_manifest.model_dump(mode="json")
    bm_text = (
        json.dumps(bm_payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        if compact_json
        else json.dumps(bm_payload, indent=2, sort_keys=True, ensure_ascii=False)
    )
    blind_manifest_path.write_text(bm_text + "\n", encoding="utf-8")

    # 5. Write held-out truth/tree.nwk and truth/cldf_truth/*.csv.
    bare_newick = phylogeny.to_newick()
    truth_tree_path = truth_dir / "tree.nwk"
    truth_tree_path.write_text(bare_newick + "\n", encoding="utf-8")

    truth_tree_rows: list[dict[str, object]] = [
        {
            "ID": "T01",
            "Name": config.family_id,
            "Description": "Simulated rooted phylogeny with explicit internal node IDs (calendar ky)",
            "Newick": bare_newick,
        }
    ]
    if branch_lengths is not None:
        truth_tree_rows.append(
            {
                "ID": "T02",
                "Name": f"{config.family_id}_effective",
                "Description": "Simulated rooted phylogeny with clock-scaled branch lengths",
                "Newick": phylogeny.to_newick(branch_lengths=branch_lengths),
            }
        )

    _write_csv_table(
        truth_cldf_dir / "trees.csv",
        ("ID", "Name", "Description", "Newick"),
        truth_tree_rows,
    )
    _write_csv_table(
        truth_cldf_dir / "cognates.csv",
        ("ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"),
        truth_cognate_rows,
    )
    _write_csv_table(
        truth_cldf_dir / "forms_loans.csv",
        (
            "Form_ID",
            "Raw_Form_ID",
            "Language_ID",
            "Raw_Language_ID",
            "Parameter_ID",
            "Loan",
            "Loan_Event_ID",
            "Has_Noise",
            "Noise_Channels",
            "Segments",
        ),
        truth_loan_rows,
    )
    _write_csv_table(
        truth_cldf_dir / "paradigms_etymons.csv",
        (
            "ID",
            "Language_ID",
            "Raw_Language_ID",
            "Parameter_ID",
            "Cell_ID",
            "Raw_Cell_ID",
            "Is_Citation",
            "Etymon_ID",
            "Raw_Etymon_ID",
        ),
        truth_paradigm_rows,
    )

    solver_metadata_path = solver_cldf_dir / "Wordlist-metadata.json"
    cldf_files = tuple(sorted(p.name for p in solver_cldf_dir.iterdir() if p.is_file()))

    return BlindSolverCLDFExportResult(
        bundle_root=root_path,
        solver_input_dir=solver_input_dir,
        solver_cldf_dir=solver_cldf_dir,
        solver_metadata_path=solver_metadata_path,
        blind_manifest_path=blind_manifest_path,
        blind_manifest=blind_manifest,
        leaf_phoneme_classes_path=leaf_pc_path,
        truth_dir=truth_dir,
        truth_cldf_dir=truth_cldf_dir,
        truth_tree_path=truth_tree_path,
        cldf_files=cldf_files,
        dataset_sha256=cldf_sha,
        num_languages=len(language_rows),
        num_concepts=len(parameter_rows),
        num_forms=len(solver_form_rows),
        num_cognate_rows=len(truth_cognate_rows),
        num_paradigm_rows=len(solver_paradigm_rows),
        has_paradigms_table=use_export_paradigms,
        blind_leaf_id_map=dict(active_maps.blind_to_raw_leaf),
        blind_cognateset_map=dict(active_maps.blind_to_raw_cognateset),
        blind_form_id_map=dict(active_maps.blind_to_raw_form_id),
        blind_cell_id_map=dict(active_maps.blind_to_raw_cell),
        leaf_stress_transcribed=resolved_stress_map,
    )


def verify_zero_leakage_bundle(
    bundle_root: Path | str,
    *,
    raise_on_error: bool = True,
) -> ZeroLeakageAuditReport:
    """Audit ``<bundle_root>/solver_input/`` statically for all 5 leakage vectors.

    Accepts either ``<bundle_root>`` (containing ``solver_input/``) or
    ``<bundle_root>/solver_input`` directly.
    """
    from conlang_cognate_generation.schemas.sidecars import (
        BlindSolverManifest,
        PhonemeClassFile,
    )

    requested = Path(bundle_root).expanduser().resolve()
    if (requested / "solver_input").is_dir():
        root_dir = requested
        solver_dir = requested / "solver_input"
    elif requested.name == "solver_input" and requested.is_dir():
        root_dir = requested.parent
        solver_dir = requested
    else:
        msg = f"Zero-leakage blind bundle missing solver_input/ directory at {requested}"
        if raise_on_error:
            raise ValueError(msg)
        return ZeroLeakageAuditReport(
            bundle_root=str(requested),
            solver_input_dir=str(requested / "solver_input"),
            ok=False,
            errors=(msg,),
        )

    errors: list[str] = []
    checked_files: list[str] = []

    # 1. Inspect every file under solver_input/ for forbidden artifacts/extensions/keywords.
    all_files = sorted(p for p in solver_dir.rglob("*") if p.is_file())
    for file_path in all_files:
        rel = file_path.relative_to(solver_dir).as_posix()
        checked_files.append(rel)
        rel_lower = rel.lower()
        if file_path.suffix.lower() in _FORBIDDEN_SOLVER_EXTENSIONS:
            errors.append(f"Forbidden tree file under solver_input/: {rel}")
        for kw in _FORBIDDEN_SOLVER_PATH_KEYWORDS:
            if kw in rel_lower:
                errors.append(f"Forbidden truth/oracle/workbench artifact under solver_input/: {rel}")
        if rel.startswith("cldf/"):
            fname = file_path.name
            if fname not in _ALLOWED_SOLVER_CLDF_FILES:
                errors.append(f"Unexpected file under solver_input/cldf/: {rel}")
        elif rel not in {"blind_manifest.json", "leaf_phoneme_classes.json"}:
            errors.append(f"Unexpected file under solver_input/: {rel}")

    # 2. Validate blind_manifest.json strictly (`synthphylo-blind-input-v1`, extra='forbid').
    manifest_path = solver_dir / "blind_manifest.json"
    manifest: BlindSolverManifest | None = None
    if not manifest_path.is_file():
        errors.append("Missing solver_input/blind_manifest.json")
    else:
        try:
            manifest = BlindSolverManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            errors.append(f"Invalid solver_input/blind_manifest.json: {exc}")

    # 3. Validate CLDF directory, metadata, columns, and SHA-256.
    cldf_dir = solver_dir / "cldf"
    meta_path = cldf_dir / "Wordlist-metadata.json"
    observed_tokens: set[str] = set()
    taxon_ids: set[str] = set()
    concept_ids: set[str] = set()
    form_count = 0

    if not meta_path.is_file():
        errors.append("Missing solver_input/cldf/Wordlist-metadata.json")
    else:
        try:
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            title = str(meta_obj.get("dc:title") or "").lower()
            for preset_tok in _ALL_PRESET_TOKENS:
                if re.search(rf"\b{re.escape(preset_tok)}\b", title):
                    errors.append(
                        f"Wordlist-metadata.json dc:title leaks preset name {preset_tok!r}: {title!r}"
                    )
            table_urls = {
                str(tbl.get("url") or "")
                for tbl in meta_obj.get("tables", ())
                if isinstance(tbl, dict)
            }
            for forbidden_tbl in ("trees.csv", "cognates.csv", "forms_loans.csv", "paradigms_etymons.csv"):
                if forbidden_tbl in table_urls:
                    errors.append(f"Wordlist-metadata.json references forbidden table {forbidden_tbl!r}")
        except Exception as exc:
            errors.append(f"Invalid Wordlist-metadata.json JSON: {exc}")

        try:
            actual_sha = compute_cldf_dataset_sha256(cldf_dir)
            if manifest is not None and actual_sha != manifest.cldf_sha256:
                errors.append(
                    f"solver_input/cldf SHA-256 mismatch: manifest={manifest.cldf_sha256}, actual={actual_sha}"
                )
        except Exception as exc:
            errors.append(f"Could not hash solver_input/cldf: {exc}")

        try:
            ds = pycldf.Dataset.from_metadata(meta_path)
            if not ds.validate():
                errors.append("solver_input/cldf failed pycldf Dataset.validate()")

            # Inspect physical first-row CSV headers directly (pycldf.validate() only warns on extra CSV columns)
            def _physical_csv_header(csv_name: str) -> set[str]:
                csv_path = cldf_dir / csv_name
                if not csv_path.is_file():
                    return set()
                with csv_path.open("r", encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle), [])
                return {h.strip() for h in header if h and h.strip()}

            # Check forbidden & undeclared columns on LanguageTable, ParameterTable, FormTable, paradigms.csv
            lang_cols = {c.name for c in ds["LanguageTable"].tableSchema.columns}
            raw_lang_cols = _physical_csv_header("languages.csv")
            bad_lang_cols = sorted(
                (lang_cols | raw_lang_cols)
                & {"Latitude", "Longitude", "ISO639P3code", "Glottocode", "Macroarea"}
            )
            if bad_lang_cols:
                errors.append(f"solver_input/cldf/languages.csv contains forbidden columns: {bad_lang_cols}")
            extra_lang_cols = sorted(raw_lang_cols - lang_cols)
            if extra_lang_cols:
                errors.append(f"solver_input/cldf/languages.csv contains undeclared raw CSV columns: {extra_lang_cols}")
            for row in ds["LanguageTable"]:
                lid = str(row.get("ID") or "").strip()
                taxon_ids.add(lid)
                if not _BLIND_LEAF_ID_RE.fullmatch(lid):
                    errors.append(f"Non-opaque LanguageTable ID in solver_input: {lid!r}")

            param_cols = {c.name for c in ds["ParameterTable"].tableSchema.columns}
            raw_param_cols = _physical_csv_header("parameters.csv")
            bad_param_cols = sorted(
                (param_cols | raw_param_cols) & {"Concepticon_ID", "Concepticon_Gloss"}
            )
            if bad_param_cols:
                errors.append(f"solver_input/cldf/parameters.csv contains forbidden columns: {bad_param_cols}")
            extra_param_cols = sorted(raw_param_cols - param_cols)
            if extra_param_cols:
                errors.append(f"solver_input/cldf/parameters.csv contains undeclared raw CSV columns: {extra_param_cols}")
            for row in ds["ParameterTable"]:
                pid = str(row.get("ID") or "").strip()
                pname = str(row.get("Name") or "").strip()
                concept_ids.add(pid)
                if not _BLIND_CONCEPT_ID_RE.fullmatch(pid):
                    errors.append(f"Non-opaque ParameterTable ID in solver_input: {pid!r}")
                if pname != pid:
                    errors.append(
                        f"ParameterTable Name leaks gloss for {pid!r}: got Name={pname!r}"
                    )

            form_cols = {c.name for c in ds["FormTable"].tableSchema.columns}
            raw_form_cols = _physical_csv_header("forms.csv")
            bad_form_cols = sorted(
                (form_cols | raw_form_cols)
                & {"Cognateset_ID", "Loan", "Borrowing", "Partial_Cognacy", "Cognacy", "Etymon_ID"}
            )
            if bad_form_cols:
                errors.append(f"solver_input/cldf/forms.csv contains forbidden columns: {bad_form_cols}")
            extra_form_cols = sorted(raw_form_cols - form_cols)
            if extra_form_cols:
                errors.append(f"solver_input/cldf/forms.csv contains undeclared raw CSV columns: {extra_form_cols}")
            for row in ds["FormTable"]:
                form_count += 1
                segs = row.get("Segments") or ()
                if isinstance(segs, str):
                    segs = segs.split()
                for tok in segs:
                    tok_nfc = unicodedata.normalize("NFC", str(tok))
                    observed_tokens.add(tok_nfc)
                    observed_tokens.add(tok_nfc.lstrip("ˈˌ"))

            par_csv_exists = (cldf_dir / "paradigms.csv").is_file()
            try:
                par_table = ds["paradigms.csv"]
            except KeyError:
                par_table = None
            if manifest is not None and not manifest.include_paradigms and (par_csv_exists or par_table is not None):
                errors.append(
                    "blind_manifest.json sets include_paradigms=False but paradigms.csv exists under solver_input/cldf/"
                )
            if par_table is not None:
                par_cols = {c.name for c in par_table.tableSchema.columns}
                raw_par_cols = _physical_csv_header("paradigms.csv")
                bad_par_cols = sorted(
                    (par_cols | raw_par_cols) & {"Etymon_ID", "Cognateset_ID", "Loan", "Borrowing"}
                )
                if bad_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains forbidden columns: {bad_par_cols}"
                    )
                extra_par_cols = sorted(raw_par_cols - par_cols)
                if extra_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains undeclared raw CSV columns: {extra_par_cols}"
                    )
                for row in par_table:
                    segs = row.get("Segments") or ()
                    if isinstance(segs, str):
                        segs = segs.split()
                    for tok in segs:
                        tok_nfc = unicodedata.normalize("NFC", str(tok))
                        observed_tokens.add(tok_nfc)
                        observed_tokens.add(tok_nfc.lstrip("ˈˌ"))
            elif par_csv_exists:
                raw_par_cols = _physical_csv_header("paradigms.csv")
                bad_par_cols = sorted(
                    raw_par_cols & {"Etymon_ID", "Cognateset_ID", "Loan", "Borrowing"}
                )
                if bad_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains forbidden columns: {bad_par_cols}"
                    )
                errors.append("solver_input/cldf/paradigms.csv exists on disk without Wordlist-metadata.json declaration")
            elif manifest is not None and manifest.include_paradigms:
                errors.append("blind_manifest.json sets include_paradigms=True but paradigms.csv is missing")
        except Exception as exc:
            errors.append(f"Could not inspect solver_input/cldf via pycldf: {exc}")

    # 4. Scan EVERY text file under solver_input/ for leaked identifiers and preset names.
    for file_path in all_files:
        rel = file_path.relative_to(solver_dir).as_posix()
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"Non-UTF8 binary file under solver_input/: {rel}")
            continue
        for label, pattern in _FORBIDDEN_SOLVER_TEXT_PATTERNS:
            match = pattern.search(text)
            if match is not None:
                errors.append(
                    f"Leaked {label} ({match.group(0)!r}) in solver_input/{rel}"
                )
        text_low = text.lower()
        for preset_tok in _SPECIFIC_PRESET_TOKENS:
            if preset_tok in text_low:
                errors.append(f"Leaked preset name {preset_tok!r} in solver_input/{rel}")

    # 5. Verify strict leaf-token containment and empty scope_node_ids in leaf_phoneme_classes.json.
    leaf_pc_path = solver_dir / "leaf_phoneme_classes.json"
    has_leaf_pc = leaf_pc_path.is_file()
    if has_leaf_pc:
        try:
            pc_file = PhonemeClassFile.model_validate_json(
                leaf_pc_path.read_text(encoding="utf-8")
            )
            class_members = {
                unicodedata.normalize("NFC", seg)
                for cls in pc_file.resolved_classes()
                for seg in cls.members
            }
            phoneme_members = {
                unicodedata.normalize("NFC", entry.token)
                for entry in pc_file.phonemes
            }
            leaked_segs = sorted((class_members | phoneme_members) - observed_tokens)
            if leaked_segs:
                errors.append(
                    f"leaf_phoneme_classes.json leaks non-leaf/unattested phonemes: {leaked_segs}"
                )
            scope_ids = sorted(
                {
                    nid
                    for item in (*pc_file.classes, *pc_file.phonemes)
                    for nid in item.scope_node_ids
                }
            )
            if scope_ids:
                errors.append(
                    f"leaf_phoneme_classes.json contains non-empty scope_node_ids: {scope_ids}"
                )
        except Exception as exc:
            errors.append(f"Invalid solver_input/leaf_phoneme_classes.json: {exc}")
    elif manifest is not None and manifest.has_leaf_phoneme_classes:
        errors.append(
            "blind_manifest.json sets has_leaf_phoneme_classes=True but leaf_phoneme_classes.json is missing"
        )

    report = ZeroLeakageAuditReport(
        bundle_root=str(root_dir),
        solver_input_dir=str(solver_dir),
        ok=(len(errors) == 0),
        errors=tuple(errors),
        checked_files=tuple(checked_files),
        taxon_count=len(taxon_ids),
        concept_count=len(concept_ids),
        form_count=form_count,
        has_leaf_phoneme_classes=has_leaf_pc,
        include_paradigms=bool(manifest.include_paradigms) if manifest is not None else False,
    )
    if raise_on_error and not report.ok:
        raise ValueError(
            f"Zero-leakage audit failed for {solver_dir}: " + "; ".join(report.errors)
        )
    return report


__all__ = [
    "SEGMENT_SLICE_PROPERTY_URL",
    "BlindExportMaps",
    "BlindSolverCLDFExportResult",
    "CLDFExportResult",
    "ZeroLeakageAuditReport",
    "build_blind_export_maps",
    "build_blind_leaf_permutation",
    "build_blind_solver_export_maps",
    "compute_cldf_dataset_sha256",
    "format_surface_form",
    "resolve_cognate_assignment",
    "resolve_paradigm_stem_cognateset",
    "validate_cldf_segment_token",
    "verify_zero_leakage_bundle",
    "write_blind_solver_cldf",
    "write_cldf_wordlist",
]
