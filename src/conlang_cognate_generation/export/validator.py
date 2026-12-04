"""Programmatic end-to-end validator for exported SynthPhylo dataset bundles."""

from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path
import re
from typing import Final
import unicodedata

import newick
import pycldf

from conlang_cognate_generation.export.cldf_writer import (
    SEGMENT_SLICE_PROPERTY_URL,
    compute_cldf_dataset_sha256,
    validate_cldf_segment_token,
)
from conlang_cognate_generation.phonology.features import (
    is_boundary_token,
    is_chao_tone_token,
)
from conlang_cognate_generation.schemas.common import NonNegInt, SynthPhyloModel
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    DerivationTracesTruthFile,
    EventsTruthFile,
    GenerationManifest,
    IdentifiabilityOracleFile,
    ParadigmTableTruth,
    PhonemeClassFile,
    ProtoLexiconTruthFile,
)

_SLICE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)(?::(\d+))?$")
_OPAQUE_CONCEPT_RE: Final[re.Pattern[str]] = re.compile(r"^CONCEPT_[0-9]+$")
_OPAQUE_COG_RE: Final[re.Pattern[str]] = re.compile(r"^COG_[0-9]+$")
_FORBIDDEN_BLIND_FORM_ID_SUBSTRINGS: Final[tuple[str, ...]] = (
    "_loan",
    "_coin",
    "_ln",
    "_lump",
)


def _is_truthy_loan(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "t"}


def _contains_forbidden_blind_form_substring(form_id: str) -> str | None:
    lower = form_id.lower()
    for sub in _FORBIDDEN_BLIND_FORM_ID_SUBSTRINGS:
        if sub in lower:
            return sub
    return None


def _expected_contiguous_1based_slices(segment_indices: list[int]) -> list[str]:
    if not segment_indices:
        return []
    sorted_idx = sorted(segment_indices)
    runs: list[str] = []
    start = sorted_idx[0]
    prev = sorted_idx[0]
    for idx in sorted_idx[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            runs.append(f"{start + 1}:{prev + 1}")
            start = idx
            prev = idx
    runs.append(f"{start + 1}:{prev + 1}")
    return runs

_TRUTH_SCHEMA_MAP: Final[dict[str, type[SynthPhyloModel]]] = {
    "proto_lexicons.json": ProtoLexiconTruthFile,
    "branch_rules.json": BranchRulesTruthFile,
    "events.json": EventsTruthFile,
    "derivation_traces.json": DerivationTracesTruthFile,
    "paradigms.json": ParadigmTableTruth,
}


class BundleValidationReport(SynthPhyloModel):
    """Structured validation result returned by :func:`validate_bundle`."""

    bundle_dir: str
    family_id: str | None = None
    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    checked_files: tuple[str, ...] = ()
    dataset_sha256_expected: str | None = None
    dataset_sha256_actual: str | None = None
    num_languages: NonNegInt = 0
    num_concepts: NonNegInt = 0
    num_forms: NonNegInt = 0
    num_cognate_rows: NonNegInt = 0


class _ListLogHandler(logging.Handler):
    """Captures pycldf validation log messages without mutating global logging state."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _table_column_names(dataset: pycldf.Dataset, table_name: str) -> set[str]:
    try:
        table = dataset[table_name]
    except KeyError:
        return set()
    return {c.name for c in table.tableSchema.columns if c.name}


def _column_property_url(dataset: pycldf.Dataset, table_name: str, column_name: str) -> str | None:
    try:
        table = dataset[table_name]
    except KeyError:
        return None
    for col in table.tableSchema.columns:
        if col.name == column_name or col.header == column_name:
            return str(col.propertyUrl) if col.propertyUrl else None
    return None


def _as_token_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        return value.split() if value.strip() else []
    return []


def _unquote_newick_label(label: str) -> str:
    if len(label) >= 2 and label[0] == "'" and label[-1] == "'":
        return label[1:-1].replace("''", "'")
    return label


def _parse_single_newick_leaves(nwk_text: str) -> set[str]:
    trees = newick.loads(nwk_text.strip())
    if len(trees) != 1:
        raise ValueError(f"Expected exactly 1 Newick tree, found {len(trees)}")
    leaves = [_unquote_newick_label(node.name) for node in trees[0].get_leaves() if node.name]
    if len(leaves) != len(trees[0].get_leaves()):
        raise ValueError("Newick tree contains an unlabeled leaf")
    if len(leaves) != len(set(leaves)):
        raise ValueError("Newick tree contains duplicate leaf labels")
    return set(leaves)


def validate_bundle(
    bundle_dir: Path | str,
    *,
    strict_dir_name: bool = False,
    require_truth: bool = True,
) -> BundleValidationReport:
    """Validate an exported SynthPhylo dataset bundle programmatically.

    Checks performed:
    (a) ``generation_manifest.json`` schema & ``bundle_dir.name == manifest.family_id`` (Patch P2c).
    (b) ``pycldf.Dataset.from_metadata(...).validate()`` on ``cldf/Wordlist-metadata.json``,
        blind-geography/blind-concepticon rules, single metadata JSON, Newick parsing, and
        optional ``paradigms.csv`` hygiene.
    (c) NFC normalization, zero forbidden chars/slashes/gaps, and disjoint complete
        non-boundary ``Segment_Slice`` coverage (including standalone Chao tone tokens).
    (d) ``dataset_sha256`` integrity over sorted ``cldf/`` files.
    (e) Strict Pydantic validation of ``generation_manifest.json``, ``phoneme_classes.json``,
        ``identifiability_oracle.json``, all ``truth/*.json`` files, and optional
        ``workbench/<family_id>.payload.json`` anti-leakage checks.
    """
    root = Path(bundle_dir).expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    checked_files: list[str] = []

    if not root.is_dir():
        return BundleValidationReport(
            bundle_dir=str(root),
            ok=False,
            errors=(f"Bundle directory does not exist: {root}",),
        )

    # ------------------------------------------------------------------
    # (a) Validate generation_manifest.json & directory-name convention
    # ------------------------------------------------------------------
    manifest: GenerationManifest | None = None
    manifest_path = root / "generation_manifest.json"
    if not manifest_path.is_file():
        errors.append(f"Missing required manifest file: {manifest_path}")
    else:
        checked_files.append("generation_manifest.json")
        try:
            manifest = GenerationManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            errors.append(f"Invalid generation_manifest.json: {exc}")

    family_id = manifest.family_id if manifest is not None else None
    is_blind = bool(manifest.blind_mode) if manifest is not None else False
    if manifest is not None and is_blind and manifest.config_snapshot is not None:
        errors.append("generation_manifest.json exposes config_snapshot while blind_mode=True")
    if manifest is not None and root.name != manifest.family_id:
        msg = (
            f"Bundle directory name {root.name!r} does not match manifest.family_id "
            f"{manifest.family_id!r}; downstream cldf.py derives dataset_id from the directory name."
        )
        if strict_dir_name:
            errors.append(msg)
        else:
            warnings.append(msg)

    # ------------------------------------------------------------------
    # (b) & (c) Validate CLDF Wordlist, hygiene, and Segment_Slice coverage
    # ------------------------------------------------------------------
    cldf_dir = root / "cldf"
    num_languages = 0
    num_concepts = 0
    num_forms = 0
    num_cognate_rows = 0
    attested_tokens: set[str] = set()
    dataset_sha_actual: str | None = None
    dataset_sha_expected: str | None = (
        (manifest.dataset_sha256 or manifest.bundle_sha256) if manifest is not None else None
    )

    if not cldf_dir.is_dir():
        errors.append(f"Missing required CLDF directory: {cldf_dir}")
    else:
        meta_candidates = sorted(cldf_dir.glob("*-metadata.json"))
        if len(meta_candidates) != 1:
            errors.append(
                f"Expected exactly 1 *-metadata.json file in {cldf_dir}, "
                f"found {[p.name for p in meta_candidates]}"
            )
        else:
            meta_path = meta_candidates[0]
            checked_files.append(f"cldf/{meta_path.name}")
            if meta_path.name != "Wordlist-metadata.json":
                warnings.append(
                    f"Expected metadata file named 'Wordlist-metadata.json', found {meta_path.name!r}"
                )

            try:
                dataset = pycldf.Dataset.from_metadata(meta_path)
            except Exception as exc:
                errors.append(f"Failed to load CLDF dataset from {meta_path}: {exc}")
                dataset = None

            if dataset is not None:
                capture_logger = logging.getLogger(f"synthphylo.validator.{id(errors)}")
                capture_logger.setLevel(logging.WARNING)
                capture_logger.propagate = False
                handler = _ListLogHandler()
                capture_logger.addHandler(handler)
                try:
                    pycldf_valid = bool(dataset.validate(log=capture_logger))
                except Exception as exc:
                    pycldf_valid = False
                    errors.append(f"pycldf.Dataset.validate() raised: {exc}")
                finally:
                    capture_logger.removeHandler(handler)

                if not pycldf_valid:
                    if handler.messages:
                        for msg in handler.messages:
                            errors.append(f"pycldf validation error: {msg}")
                    else:
                        errors.append("pycldf.Dataset.validate() returned False")
                elif handler.messages:
                    for msg in handler.messages:
                        warnings.append(f"pycldf validation warning: {msg}")

                # Blind-evaluation & downstream schema contract checks.
                lang_cols = _table_column_names(dataset, "LanguageTable")
                for forbidden_geo in ("Latitude", "Longitude"):
                    if forbidden_geo in lang_cols:
                        errors.append(
                            f"LanguageTable illegally exposes {forbidden_geo!r} "
                            "(violates Lyle Campbell blind-geography rule)"
                        )

                form_cols = _table_column_names(dataset, "FormTable")
                has_cognate_table = False
                try:
                    _ = dataset["CognateTable"]
                    has_cognate_table = True
                except KeyError:
                    errors.append("CLDF dataset is missing required CognateTable")

                if has_cognate_table and "Cognateset_ID" in form_cols:
                    errors.append(
                        "FormTable must not expose Cognateset_ID when CognateTable is present"
                    )

                if has_cognate_table:
                    prop_url = _column_property_url(dataset, "CognateTable", "Segment_Slice")
                    if prop_url != SEGMENT_SLICE_PROPERTY_URL:
                        errors.append(
                            f"CognateTable.Segment_Slice propertyUrl must be "
                            f"{SEGMENT_SLICE_PROPERTY_URL!r}, got {prop_url!r}"
                        )

                param_cols = _table_column_names(dataset, "ParameterTable")
                if manifest is not None and manifest.blind_mode and "Concepticon_ID" in param_cols:
                    errors.append(
                        "ParameterTable must not expose Concepticon_ID in blind_mode=True"
                    )

                # Read LanguageTable.
                lang_ids: set[str] = set()
                try:
                    for row in dataset["LanguageTable"]:
                        lid = str(row.get("ID") or "").strip()
                        if lid:
                            lang_ids.add(lid)
                        if manifest is not None and manifest.blind_mode:
                            if str(row.get("Glottocode") or "").strip():
                                errors.append(
                                    f"LanguageTable row {lid!r} has non-empty Glottocode in blind mode"
                                )
                            if str(row.get("Macroarea") or "").strip():
                                errors.append(
                                    f"LanguageTable row {lid!r} has non-empty Macroarea in blind mode"
                                )
                    num_languages = len(lang_ids)
                    checked_files.append("cldf/languages.csv")
                except Exception as exc:
                    errors.append(f"Failed reading LanguageTable: {exc}")

                # Read ParameterTable.
                try:
                    param_ids: set[str] = set()
                    for row_idx, row in enumerate(dataset["ParameterTable"], start=2):
                        pid = str(row.get("ID") or "").strip()
                        pname = str(row.get("Name") or "").strip()
                        if pid:
                            param_ids.add(pid)
                        if is_blind and not _OPAQUE_CONCEPT_RE.fullmatch(pname):
                            errors.append(
                                f"ParameterTable row {row_idx} ({pid!r}) has non-opaque Name "
                                f"{pname!r} in blind_mode=True (expected ^CONCEPT_[0-9]+$)"
                            )
                    num_concepts = len(param_ids)
                    checked_files.append("cldf/parameters.csv")
                except Exception as exc:
                    errors.append(f"Failed reading ParameterTable: {exc}")

                # Read FormTable & validate NFC + token hygiene + blind opacity.
                form_segments: dict[str, list[str]] = {}
                try:
                    for row_idx, row in enumerate(dataset["FormTable"], start=2):
                        fid = str(row.get("ID") or "").strip()
                        if is_blind:
                            if _is_truthy_loan(row.get("Loan")):
                                errors.append(
                                    f"FormTable row {row_idx} ({fid!r}) sets Loan=True in blind_mode=True"
                                )
                            bad_sub = _contains_forbidden_blind_form_substring(fid)
                            if bad_sub is not None:
                                errors.append(
                                    f"FormTable row {row_idx} ID {fid!r} leaks provenance substring "
                                    f"{bad_sub!r} in blind_mode=True"
                                )
                        raw_form = str(row.get("Form") or "")
                        if not raw_form:
                            errors.append(f"FormTable row {row_idx} ({fid!r}) has empty Form")
                        elif unicodedata.normalize("NFC", raw_form) != raw_form:
                            errors.append(f"FormTable row {row_idx} ({fid!r}) Form is not NFC-normalized")

                        segs = _as_token_list(row.get("Segments"))
                        if not segs:
                            errors.append(f"FormTable row {row_idx} ({fid!r}) has empty Segments")
                            continue

                        has_non_boundary = False
                        for tok_idx, tok in enumerate(segs, start=1):
                            try:
                                validate_cldf_segment_token(tok)
                            except ValueError as exc:
                                errors.append(
                                    f"FormTable row {row_idx} ({fid!r}) token #{tok_idx}: {exc}"
                                )
                            if not is_boundary_token(tok):
                                has_non_boundary = True
                                attested_tokens.add(tok)
                        if not has_non_boundary:
                            errors.append(
                                f"FormTable row {row_idx} ({fid!r}) contains only boundary tokens"
                            )
                        form_segments[fid] = segs
                    num_forms = len(form_segments)
                    checked_files.append("cldf/forms.csv")
                except Exception as exc:
                    errors.append(f"Failed reading FormTable: {exc}")

                # Read CognateTable & verify disjoint complete Segment_Slice coverage.
                if has_cognate_table:
                    slices_by_form: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
                    try:
                        for row_idx, row in enumerate(dataset["CognateTable"], start=2):
                            num_cognate_rows += 1
                            cid = str(row.get("ID") or f"row-{row_idx}").strip()
                            fid = str(row.get("Form_ID") or "").strip()
                            cogset_id = str(row.get("Cognateset_ID") or "").strip()
                            if is_blind and not _OPAQUE_COG_RE.fullmatch(cogset_id):
                                errors.append(
                                    f"CognateTable row {row_idx} ({cid!r}) has non-opaque "
                                    f"Cognateset_ID {cogset_id!r} in blind_mode=True "
                                    "(expected ^COG_[0-9]+$)"
                                )
                            raw_slices = _as_token_list(row.get("Segment_Slice"))
                            if not raw_slices:
                                errors.append(
                                    f"CognateTable row {row_idx} ({cid!r}) has empty Segment_Slice"
                                )
                                continue
                            slices_by_form[fid].append((cid, cogset_id, raw_slices))
                        checked_files.append("cldf/cognates.csv")
                    except Exception as exc:
                        errors.append(f"Failed reading CognateTable: {exc}")

                    for fid, segs in form_segments.items():
                        form_cog_rows = slices_by_form.get(fid)
                        if not form_cog_rows:
                            errors.append(f"Form {fid!r} has zero CognateTable rows")
                            continue
                        covered: set[int] = set()
                        ordered_row_spans: list[tuple[int, int, str, str, list[int]]] = []
                        for cid, cogset_id, raw_slices in form_cog_rows:
                            row_indices: list[int] = []
                            for spec in raw_slices:
                                match = _SLICE_RE.fullmatch(spec)
                                if match is None:
                                    errors.append(
                                        f"CognateTable {cid!r} has malformed Segment_Slice {spec!r}"
                                    )
                                    continue
                                start = int(match.group(1))
                                end = int(match.group(2) or start)
                                if start < 1 or end < start or end > len(segs):
                                    errors.append(
                                        f"CognateTable {cid!r} Segment_Slice {spec!r} out of range "
                                        f"for form {fid!r} (len={len(segs)})"
                                    )
                                    continue
                                for pos in range(start, end + 1):
                                    if is_boundary_token(segs[pos - 1]):
                                        errors.append(
                                            f"CognateTable {cid!r} Segment_Slice {spec!r} includes "
                                            f"boundary token {segs[pos - 1]!r} at 1-based index {pos}"
                                        )
                                    if pos in covered:
                                        errors.append(
                                            f"Form {fid!r} has overlapping Segment_Slice at "
                                            f"1-based index {pos} (CognateTable {cid!r})"
                                        )
                                    covered.add(pos)
                                    row_indices.append(pos)
                            if not row_indices:
                                errors.append(
                                    f"CognateTable {cid!r} covers zero segment positions"
                                )
                            else:
                                sorted_pos = sorted(row_indices)
                                if sorted_pos != list(range(sorted_pos[0], sorted_pos[-1] + 1)):
                                    errors.append(
                                        f"CognateTable {cid!r} has discontinuous Segment_Slice "
                                        f"positions {sorted_pos} on form {fid!r}"
                                    )
                                if all(is_chao_tone_token(segs[p - 1]) for p in sorted_pos):
                                    errors.append(
                                        f"CognateTable {cid!r} on form {fid!r} is a tone-only "
                                        f"shattered morph slice at positions {sorted_pos}"
                                    )
                                ordered_row_spans.append(
                                    (sorted_pos[0], sorted_pos[-1], cid, cogset_id, sorted_pos)
                                )

                        ordered_row_spans.sort(key=lambda item: item[0])
                        seen_cogsets_in_form: dict[str, tuple[int, int]] = {}
                        for span_idx, (s_pos, e_pos, cid, cogset_id, _pos) in enumerate(ordered_row_spans):
                            if cogset_id in seen_cogsets_in_form:
                                prev_span_idx, prev_end_pos = seen_cogsets_in_form[cogset_id]
                                if span_idx - prev_span_idx > 1:
                                    between_tokens = segs[prev_end_pos : s_pos - 1]
                                    has_boundary = any(is_boundary_token(t) for t in between_tokens)
                                    if not has_boundary:
                                        errors.append(
                                            f"Form {fid!r} splits Cognateset_ID {cogset_id!r} "
                                            f"discontinuously across non-adjacent slices without "
                                            f"morphological boundaries (row {cid!r})"
                                        )
                            seen_cogsets_in_form[cogset_id] = (span_idx, e_pos)

                        expected_non_boundary = {
                            idx for idx, tok in enumerate(segs, start=1) if not is_boundary_token(tok)
                        }
                        if covered != expected_non_boundary:
                            missing = sorted(expected_non_boundary - covered)
                            extra = sorted(covered - expected_non_boundary)
                            errors.append(
                                f"Form {fid!r} Segment_Slice coverage mismatch "
                                f"(missing={missing}, extra={extra})"
                            )

                # Validate trees.csv if present.
                try:
                    tree_table = dataset["trees.csv"]
                except KeyError:
                    tree_table = None
                if tree_table is not None:
                    checked_files.append("cldf/trees.csv")
                    for row_idx, row in enumerate(tree_table, start=2):
                        nwk = str(row.get("Newick") or "").strip()
                        try:
                            nwk_leaves = _parse_single_newick_leaves(nwk)
                            if lang_ids and nwk_leaves != lang_ids:
                                errors.append(
                                    f"trees.csv row {row_idx} leaves {sorted(nwk_leaves)} != "
                                    f"LanguageTable IDs {sorted(lang_ids)}"
                                )
                        except Exception as exc:
                            errors.append(f"trees.csv row {row_idx} invalid Newick: {exc}")

                # Validate optional paradigms.csv.
                try:
                    par_table = dataset["paradigms.csv"]
                except KeyError:
                    par_table = None
                if manifest is not None and manifest.has_paradigms_table and par_table is None:
                    errors.append("Manifest declares has_paradigms_table=True but paradigms.csv is missing")
                if par_table is not None:
                    checked_files.append("cldf/paradigms.csv")
                    for row_idx, row in enumerate(par_table, start=2):
                        pid = str(row.get("ID") or f"row-{row_idx}").strip()
                        raw_par_form = str(row.get("Form") or "")
                        if not raw_par_form:
                            errors.append(f"paradigms.csv row {row_idx} ({pid!r}) has empty Form")
                        elif unicodedata.normalize("NFC", raw_par_form) != raw_par_form:
                            errors.append(
                                f"paradigms.csv row {row_idx} ({pid!r}) Form is not NFC-normalized"
                            )
                        par_etymon = str(row.get("Etymon_ID") or "").strip()
                        if is_blind and not _OPAQUE_COG_RE.fullmatch(par_etymon):
                            errors.append(
                                f"paradigms.csv row {row_idx} ({pid!r}) has non-opaque "
                                f"Etymon_ID {par_etymon!r} in blind_mode=True "
                                "(expected ^COG_[0-9]+$)"
                            )
                        segs = _as_token_list(row.get("Segments"))
                        if not segs:
                            errors.append(f"paradigms.csv row {row_idx} ({pid!r}) has empty Segments")
                        for tok_idx, tok in enumerate(segs, start=1):
                            try:
                                validate_cldf_segment_token(tok)
                            except ValueError as exc:
                                errors.append(
                                    f"paradigms.csv row {row_idx} ({pid!r}) token #{tok_idx}: {exc}"
                                )

                # Validate required standalone tree.nwk and tree_dataset_scoped.nwk.
                bare_tree_path = root / "tree.nwk"
                if not bare_tree_path.is_file():
                    errors.append(f"Missing required Newick file: {bare_tree_path}")
                else:
                    checked_files.append("tree.nwk")
                    try:
                        bare_leaves = _parse_single_newick_leaves(
                            bare_tree_path.read_text(encoding="utf-8").strip()
                        )
                        if lang_ids and bare_leaves != lang_ids:
                            errors.append(
                                f"tree.nwk leaves {sorted(bare_leaves)} != LanguageTable IDs {sorted(lang_ids)}"
                            )
                    except Exception as exc:
                        errors.append(f"Invalid tree.nwk: {exc}")

                scoped_tree_path = root / "tree_dataset_scoped.nwk"
                if not scoped_tree_path.is_file():
                    errors.append(f"Missing required dataset-scoped Newick file: {scoped_tree_path}")
                else:
                    checked_files.append("tree_dataset_scoped.nwk")
                    try:
                        scoped_leaves = _parse_single_newick_leaves(
                            scoped_tree_path.read_text(encoding="utf-8").strip()
                        )
                        if family_id is not None and lang_ids:
                            expected_scoped = {f"{family_id}:{lid}" for lid in lang_ids}
                            if scoped_leaves != expected_scoped:
                                errors.append(
                                    f"tree_dataset_scoped.nwk leaves {sorted(scoped_leaves)} != "
                                    f"expected {sorted(expected_scoped)}"
                                )
                    except Exception as exc:
                        errors.append(f"Invalid tree_dataset_scoped.nwk: {exc}")

        # ------------------------------------------------------------------
        # (d) dataset_sha256 integrity
        # ------------------------------------------------------------------
        try:
            dataset_sha_actual = compute_cldf_dataset_sha256(cldf_dir)
        except Exception as exc:
            errors.append(f"Failed to compute CLDF dataset_sha256: {exc}")

        actual_cldf_files = tuple(sorted(p.name for p in cldf_dir.iterdir() if p.is_file()))
        if manifest is not None:
            if actual_cldf_files != manifest.cldf_files:
                errors.append(
                    f"cldf/ file list {actual_cldf_files} does not match "
                    f"manifest.cldf_files {manifest.cldf_files}"
                )
            if dataset_sha_expected is None:
                warnings.append("Manifest has neither dataset_sha256 nor bundle_sha256 set")
            elif dataset_sha_actual is not None and dataset_sha_actual != dataset_sha_expected:
                errors.append(
                    f"CLDF dataset_sha256 mismatch: expected {dataset_sha_expected}, "
                    f"computed {dataset_sha_actual}"
                )

    # ------------------------------------------------------------------
    # (e) Pydantic validation of phoneme_classes, oracle, truth/*.json, workbench
    # ------------------------------------------------------------------
    pc_path = root / "phoneme_classes.json"
    if pc_path.is_file():
        checked_files.append("phoneme_classes.json")
        try:
            pc_file = PhonemeClassFile.model_validate_json(pc_path.read_text(encoding="utf-8"))
            if family_id is not None and pc_file.family_id != family_id:
                errors.append(
                    f"phoneme_classes.json family_id ({pc_file.family_id!r}) != "
                    f"manifest.family_id ({family_id!r})"
                )
            resolved = pc_file.resolved_classes()
            for defn in resolved:
                if f"${defn.class_id}" in attested_tokens:
                    errors.append(
                        f"Phoneme class '${defn.class_id}' collides with attested token in FormTable"
                    )
        except Exception as exc:
            errors.append(f"Invalid phoneme_classes.json: {exc}")
    elif manifest is not None and manifest.has_phoneme_classes:
        errors.append("Manifest declares has_phoneme_classes=True but phoneme_classes.json is missing")

    oracle_rel = manifest.oracle_file if manifest is not None else "identifiability_oracle.json"
    if oracle_rel is not None:
        oracle_path = root / oracle_rel
        if oracle_path.is_file():
            checked_files.append(oracle_rel)
            try:
                oracle_obj = IdentifiabilityOracleFile.model_validate_json(
                    oracle_path.read_text(encoding="utf-8")
                )
                if family_id is not None and oracle_obj.family_id != family_id:
                    errors.append(
                        f"{oracle_rel} family_id ({oracle_obj.family_id!r}) != "
                        f"manifest.family_id ({family_id!r})"
                    )
            except Exception as exc:
                errors.append(f"Invalid {oracle_rel}: {exc}")
        elif manifest is not None and manifest.oracle_file is not None:
            errors.append(f"Manifest declares oracle_file={oracle_rel!r} but file is missing")

    truth_rel = manifest.truth_dir if manifest is not None else "truth"
    if truth_rel is None:
        if require_truth:
            errors.append("require_truth=True but manifest.truth_dir is null")
    else:
        truth_dir = root / truth_rel
        if truth_dir.is_dir():
            for filename, model_cls in _TRUTH_SCHEMA_MAP.items():
                fpath = truth_dir / filename
                rel_name = f"{truth_rel}/{filename}"
                if not fpath.is_file():
                    errors.append(f"Missing required truth sidecar: {rel_name}")
                    continue
                checked_files.append(rel_name)
                try:
                    parsed = model_cls.model_validate_json(fpath.read_text(encoding="utf-8"))
                    parsed_fam = getattr(parsed, "family_id", None)
                    if family_id is not None and parsed_fam != family_id:
                        errors.append(
                            f"{rel_name} family_id ({parsed_fam!r}) != manifest.family_id ({family_id!r})"
                        )
                    if isinstance(parsed, ProtoLexiconTruthFile):
                        for pf in parsed.proto_forms:
                            for sl in pf.morpheme_slices:
                                if all(is_chao_tone_token(tok) for tok in sl.tokens):
                                    errors.append(
                                        f"{rel_name} ProtoFormTruth {pf.form_id!r} morph "
                                        f"{sl.morph_id!r} is a tone-only shattered slice"
                                    )
                except Exception as exc:
                    errors.append(f"Invalid {rel_name}: {exc}")
        elif require_truth:
            errors.append(f"Required truth directory {truth_rel!r} is missing")

    # Optional workbench payload anti-leakage & structure check (zero downstream imports).
    if family_id is not None:
        wb_rel = f"workbench/{family_id}.payload.json"
        wb_path = root / wb_rel
        if wb_path.is_file():
            checked_files.append(wb_rel)
            try:
                wb_data = json.loads(wb_path.read_text(encoding="utf-8"))
                for req_key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
                    if req_key not in wb_data:
                        errors.append(f"{wb_rel} missing required key {req_key!r}")
                lex_vids = {lex["variety_id"] for lex in wb_data.get("lexicons", ())}
                for lex in wb_data.get("lexicons", ()):
                    for form in lex.get("forms", ()):
                        for beam_key in ("beam_rank", "beam_log_score", "prior_probability"):
                            if form.get(beam_key) is not None:
                                errors.append(
                                    f"{wb_rel} observed leaf form {form.get('form_id')!r} "
                                    f"illegally sets {beam_key}={form.get(beam_key)!r}"
                                )
                        src_fid = str(
                            (form.get("provenance") or {}).get("source_form_id")
                            or form.get("form_id")
                            or ""
                        )
                        if is_blind:
                            bad_sub = _contains_forbidden_blind_form_substring(src_fid)
                            if bad_sub is not None:
                                errors.append(
                                    f"{wb_rel} observed leaf form {src_fid!r} leaks provenance "
                                    f"substring {bad_sub!r} in blind_mode=True"
                                )
                        for mem in form.get("cognate_memberships", ()):
                            prov = mem.get("provenance") or {}
                            src_cog = str(prov.get("source_cognateset_id") or "")
                            if is_blind and not _OPAQUE_COG_RE.fullmatch(src_cog):
                                errors.append(
                                    f"{wb_rel} leaf membership {mem.get('membership_id')!r} has "
                                    f"non-opaque source_cognateset_id {src_cog!r} in blind_mode=True"
                                )
                            seg_idx = mem.get("segment_indices") or []
                            src_slice = prov.get("source_segment_slice") or []
                            if seg_idx and src_slice != _expected_contiguous_1based_slices(seg_idx):
                                errors.append(
                                    f"{wb_rel} leaf membership {mem.get('membership_id')!r} "
                                    f"source_segment_slice {src_slice!r} disagrees with "
                                    f"segment_indices {seg_idx!r}"
                                )
                for binding in wb_data.get("historical_form_bindings", ()):
                    if binding.get("source_variety_id") in lex_vids:
                        errors.append(
                            f"{wb_rel} leaks historical source_variety_id "
                            f"{binding.get('source_variety_id')!r} in lexicons"
                        )
                    if binding.get("node_id") in lex_vids:
                        errors.append(
                            f"{wb_rel} historical node_id {binding.get('node_id')!r} "
                            "collides with leaf lexicon variety_id"
                        )
                    for form in binding.get("forms", ()):
                        for mem in form.get("cognate_memberships", ()):
                            prov = mem.get("provenance") or {}
                            src_cog = str(prov.get("source_cognateset_id") or "")
                            if is_blind and not _OPAQUE_COG_RE.fullmatch(src_cog):
                                errors.append(
                                    f"{wb_rel} historical membership {mem.get('membership_id')!r} "
                                    f"has non-opaque source_cognateset_id {src_cog!r} in blind_mode=True"
                                )
                            seg_idx = mem.get("segment_indices") or []
                            src_slice = prov.get("source_segment_slice") or []
                            if seg_idx and src_slice != _expected_contiguous_1based_slices(seg_idx):
                                errors.append(
                                    f"{wb_rel} historical membership {mem.get('membership_id')!r} "
                                    f"source_segment_slice {src_slice!r} disagrees with "
                                    f"segment_indices {seg_idx!r}"
                                )
            except Exception as exc:
                errors.append(f"Invalid {wb_rel}: {exc}")
        elif manifest is not None and manifest.has_workbench_payload:
            errors.append(f"Manifest declares has_workbench_payload=True but {wb_rel} is missing")

    return BundleValidationReport(
        bundle_dir=str(root),
        family_id=family_id,
        ok=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
        checked_files=tuple(sorted(dict.fromkeys(checked_files))),
        dataset_sha256_expected=dataset_sha_expected,
        dataset_sha256_actual=dataset_sha_actual,
        num_languages=num_languages,
        num_concepts=num_concepts,
        num_forms=num_forms,
        num_cognate_rows=num_cognate_rows,
    )


__all__ = [
    "BundleValidationReport",
    "validate_bundle",
]
