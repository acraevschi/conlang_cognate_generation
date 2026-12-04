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
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final
import unicodedata

import pycldf

from conlang_cognate_generation.phonology.features import (
    is_boundary_token,
    validate_bipa_token,
)
from conlang_cognate_generation.schemas.common import LoanCognacyMode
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
    from conlang_cognate_generation.schemas.sidecars import ProtoLexiconTruthFile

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
    validate_bipa_token(nfc, allow_chao_tone=True)
    return nfc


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
    forms_by_pair: dict[tuple[str, str], list[WordForm]] = {}
    for form in leaf_forms:
        forms_by_pair.setdefault((form.variety_id, form.concept_id), []).append(form)

    raw_to_blind_form: dict[str, str] = {}
    blind_to_raw_form: dict[str, str] = {}
    for variety_id, concept_id in sorted(forms_by_pair):
        group = sorted(
            forms_by_pair[(variety_id, concept_id)],
            key=lambda f: (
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
) -> tuple[tuple[str, ...], tuple[tuple[str, int, int, tuple[str, ...]], ...]]:
    """Serialize tokens and enforce strict disjoint complete morpheme-slice invariants."""
    tokens = tuple(validate_cldf_segment_token(tok) for tok in form.serialize_tokens())
    slices = form.compute_morpheme_slices()
    if not slices:
        raise ValueError(f"Form {form.form_id!r} produced zero morpheme slices")

    covered: set[int] = set()
    seen_morph_ids: set[str] = set()
    prev_end = 0
    for morph_id, start, end, slice_tokens in slices:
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
        if tokens[start - 1 : end] != slice_tokens:
            raise ValueError(
                f"Form {form.form_id!r} slice tokens {slice_tokens!r} do not match "
                f"serialized tokens {tokens[start - 1 : end]!r}"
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
    return tokens, slices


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

    form_rows: list[dict[str, object]] = []
    cognate_rows: list[dict[str, object]] = []
    seen_cog_ids: set[str] = set()

    for form in sorted_forms:
        tokens, slices = _validate_and_extract_slices(form)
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
            for cell_idx, cell in enumerate(paradigm.cells, start=1):
                cell_tokens = tuple(
                    validate_cldf_segment_token(tok) for tok in cell.form.serialize_tokens()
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
    )


__all__ = [
    "SEGMENT_SLICE_PROPERTY_URL",
    "BlindExportMaps",
    "CLDFExportResult",
    "build_blind_export_maps",
    "compute_cldf_dataset_sha256",
    "format_surface_form",
    "resolve_cognate_assignment",
    "resolve_paradigm_stem_cognateset",
    "validate_cldf_segment_token",
    "write_cldf_wordlist",
]
