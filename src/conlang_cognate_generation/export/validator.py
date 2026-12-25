"""Programmatic end-to-end validator for exported SynthPhylo dataset bundles."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
import csv
from dataclasses import replace as dc_replace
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
    ZeroLeakageAuditReport,
    compute_cldf_dataset_sha256,
    validate_cldf_segment_token,
    verify_zero_leakage_bundle,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
)
from conlang_cognate_generation.phonology.phonotactics import SINOSPHERE_ALLOWED_CODAS
from conlang_cognate_generation.phonology.prosody import (
    _overt_affix_morph_ids,
    is_checked_syllable,
    is_equipollent_syllable_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    Morph,
    MorphRole,
    SegSlot,
    WordForm,
)
from conlang_cognate_generation.schemas.common import (
    GoldEvidenceKind,
    NonNegInt,
    SynthPhyloModel,
    TargetValidity,
)
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    DerivationTracesTruthFile,
    EventsTruthFile,
    GenerationManifest,
    IdentifiabilityOracleFile,
    ParadigmTableTruth,
    PhonemeClassFile,
    ProtoLexiconTruthFile,
    RuleExtensionsTruthFile,
    SimulationEventTruth,
    TypologyTailEventsTruthFile,
)

_SLICE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)(?::(\d+))?$")
_OPAQUE_CONCEPT_RE: Final[re.Pattern[str]] = re.compile(r"^CONCEPT_[0-9]+$")
_OPAQUE_COG_RE: Final[re.Pattern[str]] = re.compile(r"^COG_[0-9]+$")
_CLASS_ID_REF_RE: Final[re.Pattern[str]] = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_FORBIDDEN_BLIND_FORM_ID_SUBSTRINGS: Final[tuple[str, ...]] = (
    "_loan",
    "_coin",
    "_ln",
    "_lump",
)
_WORKBENCH_ALLOWED_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "lexicons",
        "concepts",
        "newick",
        "historical_form_bindings",
        "tree_method",
        "random_seed",
    }
)
_WORKBENCH_VALID_TREE_METHODS: Final[frozenset[str]] = frozenset({"neighbor", "upgma"})
_WORKBENCH_VALID_ROLES: Final[frozenset[str]] = frozenset({"anchor", "target"})
_WORKBENCH_VALID_GOLD_EVIDENCE_KINDS: Final[frozenset[str]] = frozenset(
    e.value for e in GoldEvidenceKind
)
_WORKBENCH_VALID_TARGET_VALIDITIES: Final[frozenset[str]] = frozenset(
    e.value for e in TargetValidity
)
_WORKBENCH_VALID_MEM_SCOPES: Final[frozenset[str]] = frozenset({"whole_form", "segment_slice"})
_WORKBENCH_VALID_MEM_INTERPRETATIONS: Final[frozenset[str]] = frozenset(
    {"asserted", "alternative_analysis", "partial_cognate"}
)
_WORKBENCH_VALID_SLICE_UNITS: Final[frozenset[str]] = frozenset({"segment", "morpheme"})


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


def _parse_single_newick_nodes(nwk_text: str) -> tuple[set[str], set[str]]:
    trees = newick.loads(nwk_text.strip())
    if len(trees) != 1:
        raise ValueError(f"Expected exactly 1 Newick tree, found {len(trees)}")
    root = trees[0]
    leaves = [_unquote_newick_label(node.name) for node in root.get_leaves() if node.name]
    if len(leaves) != len(root.get_leaves()):
        raise ValueError("Newick tree contains an unlabeled leaf")
    if len(leaves) != len(set(leaves)):
        raise ValueError("Newick tree contains duplicate leaf labels")

    internals: list[str] = []
    for node in root.walk():
        if node.descendants and node.name:
            internals.append(_unquote_newick_label(node.name))
    if len(internals) != len(set(internals)):
        raise ValueError("Newick tree contains duplicate internal node labels")
    return set(leaves), set(internals)


def _parse_single_newick_leaves(nwk_text: str) -> set[str]:
    leaves, _ = _parse_single_newick_nodes(nwk_text)
    return leaves


def _validate_wb_membership(
    *,
    wb_rel: str,
    context_label: str,
    family_id: str | None,
    mem: object,
    segs: list[str],
    is_blind: bool,
    seen_membership_ids: set[str],
    observed_src_cogs: set[str],
    errors: list[str],
) -> None:
    if not isinstance(mem, dict):
        errors.append(f"{wb_rel} {context_label} membership must be a JSON object")
        return

    mid = mem.get("membership_id")
    if not isinstance(mid, str) or not mid.strip():
        errors.append(f"{wb_rel} {context_label} membership missing non-empty membership_id")
        mid_label = "<missing>"
    else:
        mid_label = mid
        if mid in seen_membership_ids:
            errors.append(f"{wb_rel} duplicate membership_id {mid!r}")
        seen_membership_ids.add(mid)

    scope = mem.get("scope")
    interpretation = mem.get("interpretation")
    slice_unit = mem.get("slice_unit")
    seg_idx = mem.get("segment_indices")

    if scope not in _WORKBENCH_VALID_MEM_SCOPES:
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} has invalid scope {scope!r}"
        )
    if interpretation not in _WORKBENCH_VALID_MEM_INTERPRETATIONS:
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} has invalid "
            f"interpretation {interpretation!r}"
        )

    prov = mem.get("provenance")
    if not isinstance(prov, dict):
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} missing provenance object"
        )
        prov = {}

    src_cog = str(prov.get("source_cognateset_id") or "").strip()
    if not src_cog:
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} missing source_cognateset_id"
        )
    else:
        observed_src_cogs.add(src_cog)
        if is_blind and not _OPAQUE_COG_RE.fullmatch(src_cog):
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has "
                f"non-opaque source_cognateset_id {src_cog!r} in blind_mode=True"
            )
        if family_id is not None:
            expected_cog_id = f"{family_id}:{src_cog}"
            actual_cog_id = mem.get("cognate_set_id")
            if actual_cog_id != expected_cog_id:
                errors.append(
                    f"{wb_rel} {context_label} membership {mid_label!r} cognate_set_id "
                    f"{actual_cog_id!r} != expected {expected_cog_id!r}"
                )

    if not isinstance(seg_idx, list):
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} segment_indices must be a list"
        )
        return

    valid_ints = all(isinstance(i, int) and not isinstance(i, bool) for i in seg_idx)
    if not valid_ints:
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} segment_indices must contain only ints"
        )
        return

    if len(set(seg_idx)) != len(seg_idx):
        errors.append(
            f"{wb_rel} {context_label} membership {mid_label!r} has duplicate segment_indices {seg_idx!r}"
        )

    if scope == "segment_slice":
        if interpretation != "partial_cognate":
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has scope='segment_slice' "
                f"but interpretation={interpretation!r} (expected 'partial_cognate')"
            )
        if slice_unit not in _WORKBENCH_VALID_SLICE_UNITS:
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has invalid slice_unit {slice_unit!r}"
            )
        if not seg_idx:
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has scope='segment_slice' "
                "with empty segment_indices"
            )
        else:
            for idx in seg_idx:
                if idx < 0 or idx >= len(segs):
                    errors.append(
                        f"{wb_rel} {context_label} membership {mid_label!r} index {idx} "
                        f"out of bounds for segments length {len(segs)}"
                    )
                elif is_boundary_token(segs[idx]):
                    errors.append(
                        f"{wb_rel} {context_label} membership {mid_label!r} index {idx} "
                        f"points to boundary token {segs[idx]!r}"
                    )
            src_slice = prov.get("source_segment_slice") or []
            if src_slice != _expected_contiguous_1based_slices(seg_idx):
                errors.append(
                    f"{wb_rel} {context_label} membership {mid_label!r} "
                    f"source_segment_slice {src_slice!r} disagrees with "
                    f"segment_indices {seg_idx!r}"
                )
    elif scope == "whole_form":
        if seg_idx:
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has scope='whole_form' "
                f"with non-empty segment_indices {seg_idx!r}"
            )
        if slice_unit is not None:
            errors.append(
                f"{wb_rel} {context_label} membership {mid_label!r} has scope='whole_form' "
                f"with non-null slice_unit {slice_unit!r}"
            )


def _tokens_to_minimal_slots_and_boundaries(
    tokens: Sequence[str],
) -> tuple[tuple[SegSlot, ...], tuple[BoundarySlot, ...]]:
    """Build minimal segmental ``SegSlot``s and ``BoundarySlot``s from serialized tokens."""
    slots: list[SegSlot] = []
    bounds: list[BoundarySlot] = []
    m_idx = 0
    for tok in tokens:
        tok_nfc = unicodedata.normalize("NFC", tok)
        if is_boundary_token(tok_nfc):
            if slots:
                bounds.append(
                    BoundarySlot(
                        boundary_id=f"BV_{len(bounds)}",
                        symbol="+" if tok_nfc == "+" else "-",
                        after_slot_index=len(slots) - 1,
                        left_morph_id=f"MV_{m_idx}",
                        right_morph_id=f"MV_{m_idx + 1}",
                    )
                )
                m_idx += 1
            continue
        stripped = tok_nfc.lstrip("ˈˌ")
        if not stripped or is_chao_tone_token(stripped):
            continue
        canon = canonicalize_bipa_token(stripped) if is_known_bipa_segment(stripped) else stripped
        slots.append(SegSlot(slot_id=f"SV_{len(slots)}", symbol=canon, morph_id=f"MV_{m_idx}"))
    valid_bounds = tuple(
        b.model_copy(
            update={
                "left_morph_id": slots[b.after_slot_index].morph_id,
                "right_morph_id": slots[b.after_slot_index + 1].morph_id,
            }
        )
        for b in bounds
        if 0 <= b.after_slot_index < len(slots) - 1
    )
    return tuple(slots), valid_bounds


def _validate_iter3_truth_invariants(
    *,
    proto_lex_truth: ProtoLexiconTruthFile | None,
    paradigms_truth: ParadigmTableTruth | None,
    events_truth: EventsTruthFile | None,
    traces_truth: DerivationTracesTruthFile | None,
    leaf_form_rows: Sequence[tuple[str, str, list[str], bool, bool]],
    errors: list[str],
    is_golden_fixture: bool = False,
    paradigm_csv_rows: Sequence[tuple[str, str, list[str]]] = (),
    branch_rules_truth: BranchRulesTruthFile | None = None,
    tail_events_truth: TypologyTailEventsTruthFile | None = None,
    allowed_codas: Collection[str] | None = None,
    cldf_leaf_rows: Sequence[tuple[str, str, str, list[str]]] = (),
) -> None:
    """Validate Iter-3 phonological, tonal, inventory, and phonotactic truth invariants.

    Asserts:
    (a) 0 surface Chao tones outside ``node_tone_realizations`` (exempting logged
        ``"fieldwork"`` tone slips).
    (b) 0 missing or phantom non-fieldwork segments relative to
        ``node_inventories U node_marginal_inventories`` (for full simulated bundles).
    (c) 0 ``max_onset`` / ``max_coda`` phonotactic violations on clean non-noise truth
        forms and paradigm cells (when ``node_syllable_grammars`` is populated).
    """
    if proto_lex_truth is None:
        return

    # Collect fieldwork form IDs and pre-fieldwork replaced segment sources from truth sidecars.
    fw_form_ids: set[str] = set()
    fw_replaced_src_by_node: dict[str, set[str]] = defaultdict(set)
    blind_to_raw_fid = dict(proto_lex_truth.blind_form_id_map)
    raw_to_blind_fid = {raw: blind for blind, raw in blind_to_raw_fid.items()}

    def _mark_fw(fid: str) -> None:
        fw_form_ids.add(fid)
        if fid in blind_to_raw_fid:
            fw_form_ids.add(blind_to_raw_fid[fid])
        if fid in raw_to_blind_fid:
            fw_form_ids.add(raw_to_blind_fid[fid])

    if events_truth is not None:
        for ev in events_truth.events:
            if (
                ev.event_kind == "noise"
                and ev.details.get("noise_channel") == "leaf_fieldwork_transcription"
            ):
                for afid in ev.affected_form_ids:
                    _mark_fw(afid)

    if traces_truth is not None:
        for edge in traces_truth.edges:
            if edge.note and edge.note.startswith("leaf_transcription:"):
                _mark_fw(edge.target_form_id)
                if "miller_nicely:" in edge.note:
                    tail = edge.note.split("miller_nicely:", 1)[1]
                    if "->" in tail:
                        src_s = tail.split("->", 1)[0].strip()
                        if src_s and is_known_bipa_segment(src_s):
                            nid_edge = edge.branch_id.split("->")[-1]
                            fw_replaced_src_by_node[nid_edge].add(canonicalize_bipa_token(src_s))

    if paradigms_truth is not None:
        for par in paradigms_truth.paradigms:
            for cell in par.cells:
                cf = cell.form
                if "fieldwork" in cf.noise_channels or cf.has_fieldwork_noise:
                    _mark_fw(cf.form_id)

    for nid, fid, _toks, is_fw, _has_any_noise in leaf_form_rows:
        if is_fw:
            _mark_fw(fid)

    # ------------------------------------------------------------------
    # (a) Closed-inventory tone invariant (0 undeclared surface tones)
    # ------------------------------------------------------------------
    check_tones = bool(proto_lex_truth.node_tone_realizations or proto_lex_truth.node_tone_regimes)
    if check_tones:
        allowed_tones_by_node: dict[str, set[str]] = {
            nid: {unicodedata.normalize("NFC", ch) for ch in tmap.values()}
            for nid, tmap in proto_lex_truth.node_tone_realizations.items()
        }
        tone_checked_nodes: set[str] = set(proto_lex_truth.node_tone_realizations.keys()) | set(
            proto_lex_truth.node_tone_regimes.keys()
        )
        undeclared_tone_hits: list[str] = []

        for pf in proto_lex_truth.proto_forms:
            if pf.node_id not in tone_checked_nodes:
                continue
            allowed_t = allowed_tones_by_node.get(pf.node_id, set())
            for tok in pf.tokens:
                tok_n = unicodedata.normalize("NFC", tok)
                if is_chao_tone_token(tok_n) and tok_n not in allowed_t:
                    undeclared_tone_hits.append(f"{pf.node_id}/{pf.form_id}:{tok_n}")

        if paradigms_truth is not None:
            for par in paradigms_truth.paradigms:
                if par.variety_id not in tone_checked_nodes:
                    continue
                allowed_t = allowed_tones_by_node.get(par.variety_id, set())
                for cell in par.cells:
                    cf = cell.form
                    if cf.form_id in fw_form_ids or "fieldwork" in cf.noise_channels:
                        continue
                    for t in cf.tones:
                        if t.surface_chao is not None:
                            ch_n = unicodedata.normalize("NFC", t.surface_chao)
                            if ch_n not in allowed_t:
                                undeclared_tone_hits.append(
                                    f"{par.variety_id}/{cf.form_id}:{ch_n}"
                                )

        for nid, fid, toks, is_fw, _ in leaf_form_rows:
            if is_fw or fid in fw_form_ids or nid not in tone_checked_nodes:
                continue
            allowed_t = allowed_tones_by_node.get(nid, set())
            for tok in toks:
                tok_n = unicodedata.normalize("NFC", tok)
                if is_chao_tone_token(tok_n) and tok_n not in allowed_t:
                    undeclared_tone_hits.append(f"{nid}/{fid}:{tok_n}")

        if undeclared_tone_hits:
            errors.append(
                f"Found {len(undeclared_tone_hits)} undeclared surface Chao tone(s) outside "
                f"node_tone_realizations: {undeclared_tone_hits[:8]}"
            )

        # Iter-7 SP1 invariant: ToneDomain.SYLLABLE_PRIVATIVE is reserved strictly for <=1 overt
        # non-empty contour (genuine H-vs-Ø privative systems); >=2 overt contours must use an
        # equipollent domain (never syllable_privative).
        for nid, dom in sorted(proto_lex_truth.node_tone_domains.items()):
            if str(dom) == "syllable_privative":
                tmap_node = proto_lex_truth.node_tone_realizations.get(nid, {})
                overt_node = sum(1 for v in tmap_node.values() if str(v).strip())
                if overt_node >= 2:
                    errors.append(
                        f"Node {nid} declares tone_domain='syllable_privative' with {overt_node} "
                        f"overt contours ({tmap_node}); >=2 overt contours must use an equipollent domain."
                    )

    # ------------------------------------------------------------------
    # (b) Exact pre-fieldwork inventory accounting (0 missing / 0 phantom)
    # ------------------------------------------------------------------
    if (
        not is_golden_fixture
        and len(proto_lex_truth.node_inventories) >= 2
        and bool(proto_lex_truth.node_tone_regimes)
    ):
        attested_clean_by_node: dict[str, set[str]] = defaultdict(set)
        attested_all_by_node: dict[str, set[str]] = defaultdict(set)
        leaf_nodes_seen: set[str] = set()
        nodes_with_fw: set[str] = set()

        for pf in proto_lex_truth.proto_forms:
            for tok in pf.tokens:
                s_tok = unicodedata.normalize("NFC", tok).lstrip("ˈˌ")
                if not s_tok or is_boundary_token(s_tok) or is_chao_tone_token(s_tok):
                    continue
                c_tok = canonicalize_bipa_token(s_tok) if is_known_bipa_segment(s_tok) else s_tok
                attested_clean_by_node[pf.node_id].add(c_tok)
                attested_all_by_node[pf.node_id].add(c_tok)

        if paradigms_truth is not None:
            for par in paradigms_truth.paradigms:
                for cell in par.cells:
                    cf = cell.form
                    is_fw_cell = cf.form_id in fw_form_ids or "fieldwork" in cf.noise_channels
                    if is_fw_cell:
                        nodes_with_fw.add(par.variety_id)
                    for sl in cf.slots:
                        s_tok = unicodedata.normalize("NFC", sl.symbol).lstrip("ˈˌ")
                        if not s_tok or is_boundary_token(s_tok) or is_chao_tone_token(s_tok):
                            continue
                        c_tok = canonicalize_bipa_token(s_tok) if is_known_bipa_segment(s_tok) else s_tok
                        attested_all_by_node[par.variety_id].add(c_tok)
                        if not is_fw_cell:
                            attested_clean_by_node[par.variety_id].add(c_tok)

        for nid, fid, toks, is_fw, _ in leaf_form_rows:
            leaf_nodes_seen.add(nid)
            is_fw_row = is_fw or fid in fw_form_ids
            if is_fw_row:
                nodes_with_fw.add(nid)
            for tok in toks:
                s_tok = unicodedata.normalize("NFC", tok).lstrip("ˈˌ")
                if not s_tok or is_boundary_token(s_tok) or is_chao_tone_token(s_tok):
                    continue
                c_tok = canonicalize_bipa_token(s_tok) if is_known_bipa_segment(s_tok) else s_tok
                attested_all_by_node[nid].add(c_tok)
                if not is_fw_row:
                    attested_clean_by_node[nid].add(c_tok)

        for p_nid, _p_rid, p_toks in paradigm_csv_rows:
            leaf_nodes_seen.add(p_nid)
            for tok in p_toks:
                s_tok = unicodedata.normalize("NFC", tok).lstrip("ˈˌ")
                if not s_tok or is_boundary_token(s_tok) or is_chao_tone_token(s_tok):
                    continue
                c_tok = canonicalize_bipa_token(s_tok) if is_known_bipa_segment(s_tok) else s_tok
                attested_all_by_node[p_nid].add(c_tok)

        has_any_retained_synonym = bool(
            events_truth is not None
            and any(bool(ev.details.get("retained_synonym")) for ev in events_truth.events)
        )
        is_compact_traces = traces_truth is None or not traces_truth.edges

        for nid in sorted(proto_lex_truth.node_inventories):
            if nid not in attested_all_by_node:
                continue
            declared = {
                canonicalize_bipa_token(s) if is_known_bipa_segment(s) else s
                for s in proto_lex_truth.node_inventories[nid]
            } | {
                canonicalize_bipa_token(s) if is_known_bipa_segment(s) else s
                for s in proto_lex_truth.node_marginal_inventories.get(nid, ())
            }
            missing = sorted(attested_clean_by_node.get(nid, set()) - declared)
            if missing:
                errors.append(
                    f"Node {nid!r} has non-fieldwork attested segment(s) missing from "
                    f"node_inventories U node_marginal_inventories: {missing}"
                )
            # Iter-8 SP-Bug5: Strict in-inventory leaf segments across forms.csv,
            # paradigms.json, and paradigms.csv (including all fieldwork slips!).
            oov_surface = sorted(attested_all_by_node.get(nid, set()) - declared)
            if oov_surface:
                errors.append(
                    f"Node {nid!r} has exported surface segment(s) outside "
                    f"node_inventories U node_marginal_inventories: {oov_surface}"
                )
            extra_expl = fw_replaced_src_by_node.get(nid, set())
            phantom = sorted(declared - attested_all_by_node.get(nid, set()) - extra_expl)
            if phantom:
                is_leaf_n = nid in leaf_nodes_seen
                if is_leaf_n and not (nid in nodes_with_fw and is_compact_traces):
                    errors.append(
                        f"Leaf node {nid!r} declares phantom segment(s) absent from all "
                        f"non-fieldwork forms & paradigm cells: {phantom}"
                    )
                elif (not is_leaf_n) and not has_any_retained_synonym:
                    errors.append(
                        f"Internal node {nid!r} declares phantom segment(s) absent from all "
                        f"proto forms & paradigm cells: {phantom}"
                    )

    # ------------------------------------------------------------------
    # (c) Zero max_onset / max_coda violations on clean truth forms/cells
    # ------------------------------------------------------------------
    gram_by_node: dict[str, SyllabificationGrammar] = {}
    if proto_lex_truth.node_syllable_grammars:
        for nid, gmap in proto_lex_truth.node_syllable_grammars.items():
            if "max_onset" in gmap and "max_coda" in gmap:
                gram_by_node[nid] = SyllabificationGrammar(
                    max_onset=int(gmap["max_onset"]),
                    max_coda=int(gmap["max_coda"]),
                    allow_medial_glide=bool(gmap.get("allow_medial_glide", True)),
                    allow_initial_geminates=bool(gmap.get("allow_initial_geminates", False)),
                    sonority_sequencing=False,
                )

        phono_viols: list[str] = []

        def _check_clean_slots(
            nid_chk: str,
            fid_chk: str,
            slots_chk: Sequence[SegSlot],
            bounds_chk: Sequence[BoundarySlot],
        ) -> None:
            gram_n = gram_by_node.get(nid_chk)
            if gram_n is None or not slots_chk:
                return
            viols = find_phonotactic_violations(slots_chk, bounds_chk, gram_n)
            if viols:
                phono_viols.append(f"{nid_chk}/{fid_chk}:{viols[0]['kind']}")

        for pf in proto_lex_truth.proto_forms:
            if pf.node_id in gram_by_node:
                s_pf, b_pf = _tokens_to_minimal_slots_and_boundaries(pf.tokens)
                _check_clean_slots(pf.node_id, pf.form_id, s_pf, b_pf)

        if paradigms_truth is not None:
            for par in paradigms_truth.paradigms:
                if par.variety_id not in gram_by_node:
                    continue
                for cell in par.cells:
                    cf = cell.form
                    if cf.has_noise or cf.form_id in fw_form_ids:
                        continue
                    _check_clean_slots(par.variety_id, cf.form_id, cf.slots, cf.boundaries)

        for nid, fid, toks, is_fw, has_any_noise in leaf_form_rows:
            if is_fw or has_any_noise or fid in fw_form_ids or nid not in gram_by_node:
                continue
            s_lf, b_lf = _tokens_to_minimal_slots_and_boundaries(toks)
            _check_clean_slots(nid, fid, s_lf, b_lf)

        if phono_viols:
            errors.append(
                f"Found {len(phono_viols)} clean truth form/cell phonotactic violation(s) "
                f"against node_syllable_grammars: {phono_viols[:8]}"
            )

    # ------------------------------------------------------------------
    # (c2) Iter-14 SP-2e: Equipollent syllable tone completeness check
    # ------------------------------------------------------------------
    if not is_golden_fixture and check_tones and paradigms_truth is not None:
        equipollent_toneless_hits: list[str] = []
        for par in paradigms_truth.paradigms:
            nid = par.variety_id
            dom_n = proto_lex_truth.node_tone_domains.get(nid)
            tmap_n = proto_lex_truth.node_tone_realizations.get(nid, {})
            if not tmap_n or not is_equipollent_syllable_tone_system(dom_n, tmap_n):
                continue
            cfg_n = proto_lex_truth.node_tone_constraint_configs.get(nid) or {}
            affix_pol_n = str(cfg_n.get("affix_tone_policy", "toneless")).strip().lower()
            allow_toneless_overt_affix = affix_pol_n == "toneless"
            gram_n = gram_by_node.get(nid)
            for cell in par.cells:
                cf = cell.form
                if (
                    cf.form_id in fw_form_ids
                    or "fieldwork" in cf.noise_channels
                    or cf.has_fieldwork_noise
                ):
                    continue
                syl_cf = cf if cf.syllables else syllabify_word(cf, grammar=gram_n)
                if not syl_cf.syllables:
                    continue
                slot_by_id = {s.slot_id: s for s in syl_cf.slots}
                docked_nucs = {
                    t.docked_nucleus_slot_id
                    for t in syl_cf.tones
                    if t.docked_nucleus_slot_id is not None and t.surface_chao is not None
                }
                overt_affix_mids = (
                    _overt_affix_morph_ids(syl_cf) if allow_toneless_overt_affix else frozenset()
                )
                for syl in syl_cf.syllables:
                    if not syl.nucleus_slot_ids:
                        continue
                    nuc_id = syl.nucleus_slot_ids[0]
                    if nuc_id in docked_nucs:
                        continue
                    nuc_slot = slot_by_id.get(nuc_id)
                    if (
                        allow_toneless_overt_affix
                        and nuc_slot is not None
                        and nuc_slot.morph_id in overt_affix_mids
                    ):
                        continue
                    nuc_lbl = nuc_slot.symbol if nuc_slot is not None else nuc_id
                    equipollent_toneless_hits.append(
                        f"{nid}/{cf.form_id}:syl{syl.syllable_index}({nuc_lbl})"
                    )
        if equipollent_toneless_hits:
            errors.append(
                f"Found {len(equipollent_toneless_hits)} toneless non-exempt syllable(s) in "
                f"equipollent tonal paradigms_truth: {equipollent_toneless_hits[:8]}"
            )

    # ------------------------------------------------------------------
    # (c3) Iter-15 SP-Iter15: Checked-tone syllable licensing & coda whitelist
    # ------------------------------------------------------------------
    if not is_golden_fixture:
        allowed_codas_set: frozenset[str] | None = (
            frozenset(canonicalize_bipa_token(c) for c in allowed_codas)
            if allowed_codas is not None
            else None
        )
        exclusive_checked_by_node: dict[str, set[str]] = {}
        exclusive_smooth_by_node: dict[str, set[str]] = {}
        if check_tones:
            for nid_t, tmap_t in proto_lex_truth.node_tone_realizations.items():
                if not tmap_t:
                    continue
                cfg_t = proto_lex_truth.node_tone_constraint_configs.get(nid_t) or {}
                checked_cats_t = {
                    str(c) for c in (cfg_t.get("checked_tone_categories") or ())
                }
                if not checked_cats_t:
                    continue
                smooth_cats_t = {
                    str(c) for c in tmap_t if str(c) not in checked_cats_t
                }
                if not smooth_cats_t:
                    continue
                checked_chao_t = {
                    unicodedata.normalize("NFC", str(ch))
                    for ch in (cfg_t.get("checked_chao_tones") or ())
                    if is_chao_tone_token(unicodedata.normalize("NFC", str(ch)))
                } | {
                    unicodedata.normalize("NFC", str(tmap_t[c]))
                    for c in checked_cats_t
                    if c in tmap_t
                    and is_chao_tone_token(unicodedata.normalize("NFC", str(tmap_t[c])))
                }
                smooth_chao_t = {
                    unicodedata.normalize("NFC", str(tmap_t[c]))
                    for c in smooth_cats_t
                    if c in tmap_t
                    and is_chao_tone_token(unicodedata.normalize("NFC", str(tmap_t[c])))
                }
                excl_chk = checked_chao_t - smooth_chao_t
                excl_sm = smooth_chao_t - checked_chao_t
                if excl_chk or excl_sm:
                    exclusive_checked_by_node[nid_t] = excl_chk
                    exclusive_smooth_by_node[nid_t] = excl_sm

        if exclusive_checked_by_node or exclusive_smooth_by_node or allowed_codas_set is not None:
            checked_tone_viols: list[str] = []
            illicit_coda_viols: list[str] = []
            seen_c3_rows: set[tuple[str, str, tuple[str, ...]]] = set()

            def _scan_leaf_tokens_c3(
                nid_c3: str,
                fid_display: str,
                raw_fid_key: str,
                toks_c3: Sequence[str],
            ) -> None:
                row_key = (nid_c3, raw_fid_key, tuple(toks_c3))
                if row_key in seen_c3_rows:
                    return
                seen_c3_rows.add(row_key)
                excl_chk = exclusive_checked_by_node.get(nid_c3)
                excl_sm = exclusive_smooth_by_node.get(nid_c3)
                if excl_chk is None and excl_sm is None and allowed_codas_set is None:
                    return
                for k_idx, tok_raw in enumerate(toks_c3):
                    tok_n = unicodedata.normalize("NFC", tok_raw)
                    if not is_chao_tone_token(tok_n) or k_idx == 0:
                        continue
                    prev_raw = unicodedata.normalize("NFC", toks_c3[k_idx - 1]).lstrip("ˈˌ")
                    if not prev_raw or is_boundary_token(prev_raw) or is_chao_tone_token(prev_raw):
                        continue
                    prev_sym = (
                        canonicalize_bipa_token(prev_raw)
                        if is_known_bipa_segment(prev_raw)
                        else prev_raw
                    )
                    if not is_known_bipa_segment(prev_sym):
                        continue
                    fv_prev = get_feature_vector(prev_sym)
                    is_coda_c = fv_prev["syllabic"] == "-"
                    is_chk_syl = is_coda_c and (
                        prev_sym == "ʔ"
                        or (fv_prev["sonorant"] == "-" and fv_prev["continuant"] == "-")
                    )
                    if excl_chk is not None and not is_chk_syl and tok_n in excl_chk:
                        checked_tone_viols.append(
                            f"{nid_c3}/{fid_display}:smooth({prev_sym})+checked_tone({tok_n})"
                        )
                    elif excl_sm is not None and is_chk_syl and tok_n in excl_sm:
                        checked_tone_viols.append(
                            f"{nid_c3}/{fid_display}:checked({prev_sym})+smooth_tone({tok_n})"
                        )
                    if (
                        allowed_codas_set is not None
                        and is_coda_c
                        and prev_sym not in allowed_codas_set
                    ):
                        illicit_coda_viols.append(f"{nid_c3}/{fid_display}:coda({prev_sym})")

            for nid_c3, disp_fid_c3, raw_fid_c3, toks_c3 in cldf_leaf_rows:
                _scan_leaf_tokens_c3(nid_c3, disp_fid_c3, raw_fid_c3, toks_c3)
            for nid_c3, fid_c3, toks_c3, _is_fw_c3, _has_n_c3 in leaf_form_rows:
                _scan_leaf_tokens_c3(nid_c3, fid_c3, fid_c3, toks_c3)

            if paradigms_truth is not None:
                for par in paradigms_truth.paradigms:
                    nid_p = par.variety_id
                    excl_chk = exclusive_checked_by_node.get(nid_p)
                    excl_sm = exclusive_smooth_by_node.get(nid_p)
                    if excl_chk is None and excl_sm is None and allowed_codas_set is None:
                        continue
                    gram_p = gram_by_node.get(nid_p)
                    gram_p_son = (
                        dc_replace(gram_p, sonority_sequencing=True)
                        if gram_p is not None
                        else None
                    )
                    for cell in par.cells:
                        cf = cell.form
                        syl_cf = cf if cf.syllables else syllabify_word(cf, grammar=gram_p_son)
                        if not syl_cf.syllables:
                            continue
                        slot_by_id_p = {s.slot_id: s for s in syl_cf.slots}
                        tone_by_tid_p = {
                            t.tone_id: t for t in syl_cf.tones if t.surface_chao is not None
                        }
                        tone_by_nuc_p = {
                            t.docked_nucleus_slot_id: t
                            for t in syl_cf.tones
                            if t.docked_nucleus_slot_id is not None and t.surface_chao is not None
                        }
                        for syl in syl_cf.syllables:
                            is_chk_syl = is_checked_syllable(syl, slot_by_id_p)
                            t_obj = (
                                tone_by_tid_p.get(syl.tone_id)
                                if syl.tone_id is not None
                                else None
                            )
                            if t_obj is None and syl.nucleus_slot_ids:
                                t_obj = tone_by_nuc_p.get(syl.nucleus_slot_ids[0])
                            if t_obj is not None and t_obj.surface_chao is not None:
                                ch_n = unicodedata.normalize("NFC", t_obj.surface_chao)
                                if excl_chk is not None and not is_chk_syl and ch_n in excl_chk:
                                    checked_tone_viols.append(
                                        f"paradigm:{nid_p}/{cf.form_id}:syl{syl.syllable_index}:"
                                        f"smooth+checked_tone({ch_n})"
                                    )
                                elif excl_sm is not None and is_chk_syl and ch_n in excl_sm:
                                    checked_tone_viols.append(
                                        f"paradigm:{nid_p}/{cf.form_id}:syl{syl.syllable_index}:"
                                        f"checked+smooth_tone({ch_n})"
                                    )
                            if allowed_codas_set is not None:
                                for c_sid in syl.coda_slot_ids:
                                    c_slot = slot_by_id_p.get(c_sid)
                                    if c_slot is None:
                                        continue
                                    c_sym = canonicalize_bipa_token(c_slot.symbol)
                                    if (
                                        is_known_bipa_segment(c_sym)
                                        and get_feature_vector(c_sym)["syllabic"] == "-"
                                        and c_sym not in allowed_codas_set
                                    ):
                                        illicit_coda_viols.append(
                                            f"paradigm:{nid_p}/{cf.form_id}:syl{syl.syllable_index}:"
                                            f"coda({c_sym})"
                                        )

            if checked_tone_viols:
                errors.append(
                    f"Found {len(checked_tone_viols)} checked-tone syllable licensing "
                    f"violation(s): {checked_tone_viols[:8]}"
                )
            if illicit_coda_viols:
                errors.append(
                    f"Found {len(illicit_coda_viols)} illicit coda consonant(s) outside "
                    f"allowed_codas: {illicit_coda_viols[:8]}"
                )

    # ------------------------------------------------------------------
    # (d) Iter-8 SP-Bug2: Zero dangling areal_source_rule_id or tail-event rule_ids
    # ------------------------------------------------------------------
    if branch_rules_truth is not None:
        known_rule_ids = {r.rule_id for r in branch_rules_truth.rules}
        dangling_areal = [
            f"{r.rule_id}->{r.areal_source_rule_id}"
            for r in branch_rules_truth.rules
            if r.areal_source_rule_id is not None and r.areal_source_rule_id not in known_rule_ids
        ]
        if dangling_areal:
            errors.append(
                f"truth/branch_rules.json has dangling areal_source_rule_id reference(s) "
                f"not present in branch_rules.json: {dangling_areal[:8]}"
            )
        if tail_events_truth is not None:
            dangling_tail = [
                f"{tev.branch_id}:{tev.tag}:{rid}"
                for tev in tail_events_truth.events
                for rid in tev.rule_ids
                if rid not in known_rule_ids
            ]
            if dangling_tail:
                errors.append(
                    f"truth/typology_tail_events.json references dropped/unknown rule_id(s) "
                    f"not present in branch_rules.json: {dangling_tail[:8]}"
                )

    # ------------------------------------------------------------------
    # (e) Iter-11 SP-A3: Zero duplicate edge_ids & EVT_TDRIFT / tonal edge-trace consistency
    # ------------------------------------------------------------------
    if traces_truth is not None and traces_truth.edges:
        edge_id_counts = Counter(e.edge_id for e in traces_truth.edges)
        dup_edge_ids = sorted(eid for eid, cnt in edge_id_counts.items() if cnt > 1)
        if dup_edge_ids:
            errors.append(
                f"truth/derivation_traces.json contains {len(dup_edge_ids)} duplicate edge_id(s): "
                f"{dup_edge_ids[:8]}"
            )

        if events_truth is not None and not is_golden_fixture:
            midbranch_fid_tag_re = re.compile(
                r"_(?:cmpdlvl|colex|cmpd|coin|loan|cstem|pstem|spl|aff|red|fus|lvl|ps|cs|sp)\d+"
                r"|_sync(?=_|$)"
            )
            tdrift_note_chao_re = re.compile(r"^tone_drift:[^()]+->[^()]+\(([^()]+)\)$")

            def _fid_matches_concept(fid_s: str, cid_s: str) -> bool:
                return f"_{cid_s}_" in fid_s or fid_s.endswith(f"_{cid_s}")

            edges_by_ev_and_form: dict[tuple[str, str], list[DerivationEdge]] = defaultdict(list)
            tone_edges_by_branch_form: dict[tuple[str, str], list[DerivationEdge]] = defaultdict(list)
            tone_edges_by_branch_tone_id: dict[tuple[str, str], list[DerivationEdge]] = defaultdict(list)
            for edge in traces_truth.edges:
                edges_by_ev_and_form[(edge.event_id, edge.target_form_id)].append(edge)
                if (
                    edge.source_tone_ids
                    or edge.target_tone_ids
                    or edge.tag.value in ("TRANSPHON", "REDOCK")
                ):
                    tone_edges_by_branch_form[(edge.branch_id, edge.target_form_id)].append(edge)
                    for tid_e in (*edge.source_tone_ids, *edge.target_tone_ids):
                        tone_edges_by_branch_tone_id[(edge.branch_id, tid_e)].append(edge)

            clean_tones_by_node_form: dict[tuple[str, str], tuple[str, ...]] = {}
            for pf in proto_lex_truth.proto_forms:
                pf_tones = tuple(
                    unicodedata.normalize("NFC", tok)
                    for tok in pf.tokens
                    if is_chao_tone_token(unicodedata.normalize("NFC", tok))
                )
                clean_tones_by_node_form[(pf.node_id, pf.form_id)] = pf_tones
            for nid_lf, fid_lf, toks_lf, is_fw_lf, _ in leaf_form_rows:
                if is_fw_lf or fid_lf in fw_form_ids:
                    continue
                lf_tones = tuple(
                    unicodedata.normalize("NFC", tok)
                    for tok in toks_lf
                    if is_chao_tone_token(unicodedata.normalize("NFC", tok))
                )
                clean_tones_by_node_form[(nid_lf, fid_lf)] = lf_tones
                raw_fid_lf = blind_to_raw_fid.get(fid_lf)
                if raw_fid_lf:
                    clean_tones_by_node_form[(nid_lf, raw_fid_lf)] = lf_tones

            # Index final paradigm cells (citation + oblique) by form_id, tone_id, and slot_id
            # so pre-canonicalization mid-branch form_ids (`_cmpd*`, `_ps*`, `_loan*`, `_colex*`,
            # `_coin*`, `_aff*`, `_cs*`, etc.) resolve unambiguously to their exact final form.
            paradigm_form_by_node_tone_id: dict[
                tuple[str, str], tuple[str, bool, tuple[str, ...]]
            ] = {}
            paradigm_form_by_node_slot_id: dict[
                tuple[str, str], tuple[str, bool, tuple[str, ...]]
            ] = {}
            if paradigms_truth is not None:
                for par in paradigms_truth.paradigms:
                    nid_p = par.variety_id
                    for cell in par.cells:
                        cf = cell.form
                        is_fw_cf = (
                            cf.form_id in fw_form_ids
                            or "fieldwork" in cf.noise_channels
                            or cf.has_fieldwork_noise
                        )
                        cf_tones = tuple(
                            unicodedata.normalize("NFC", t.surface_chao)
                            for t in cf.tones
                            if t.surface_chao is not None
                            and is_chao_tone_token(unicodedata.normalize("NFC", t.surface_chao))
                        )
                        if not is_fw_cf and (nid_p, cf.form_id) not in clean_tones_by_node_form:
                            clean_tones_by_node_form[(nid_p, cf.form_id)] = cf_tones
                        entry_meta = (cf.form_id, is_fw_cf, cf_tones)
                        for t_cf in cf.tones:
                            paradigm_form_by_node_tone_id[(nid_p, t_cf.tone_id)] = entry_meta
                        for s_cf in cf.slots:
                            paradigm_form_by_node_slot_id[(nid_p, s_cf.slot_id)] = entry_meta

            branch_events_ordered: dict[str, list[SimulationEventTruth]] = defaultdict(list)
            for ev in events_truth.events:
                branch_events_ordered[ev.branch_id].append(ev)
            for b_evs in branch_events_ordered.values():
                b_evs.sort(key=lambda e: (e.step_order, e.time_from_root_ky, e.event_id))

            tdrift_missing_edges: list[str] = []
            tdrift_checked_partition_viols: list[str] = []
            tdrift_unexplained_contradictions: list[str] = []

            for bid_ev, b_evs in branch_events_ordered.items():
                child_nid = bid_ev.split("->")[-1] if "->" in bid_ev else ""
                for ev_pos, ev in enumerate(b_evs):
                    if ev.event_kind != "tone_drift":
                        continue
                    for afid in ev.affected_form_ids:
                        if not edges_by_ev_and_form.get((ev.event_id, afid)):
                            tdrift_missing_edges.append(f"{ev.event_id}:{afid}")

                    m_from = ev.details.get("merged_from")
                    m_into = ev.details.get("merged_into")
                    m_chao = ev.details.get("surface_chao")
                    if not (isinstance(m_from, str) and isinstance(m_into, str)):
                        continue

                    raw_rem_chk = ev.details.get("checked_tone_categories")
                    rem_chk_set = (
                        {c.strip() for c in str(raw_rem_chk).split(",") if c.strip()}
                        if isinstance(raw_rem_chk, str) and raw_rem_chk.strip()
                        else set()
                    )
                    m_from_is_chk = m_from == "D" or (
                        m_from.startswith("D") and len(m_from) >= 2 and m_from[1:].isdigit()
                    )
                    m_into_is_chk = m_into in rem_chk_set or (
                        m_into == "D"
                        or (m_into.startswith("D") and len(m_into) >= 2 and m_into[1:].isdigit())
                    )
                    if m_from_is_chk and not m_into_is_chk and rem_chk_set:
                        tdrift_checked_partition_viols.append(
                            f"{ev.event_id}:{m_from}->{m_into}(remaining_checked={sorted(rem_chk_set)})"
                        )

                    if not (isinstance(m_chao, str) and m_chao.strip() and child_nid):
                        continue
                    m_chao_n = unicodedata.normalize("NFC", m_chao.strip())
                    downstream_evs = b_evs[ev_pos + 1 :]
                    downstream_ev_ids = {de.event_id for de in downstream_evs}
                    downstream_replaced_cids: set[str] = set()
                    downstream_mutated_fids: set[str] = set()
                    for de in downstream_evs:
                        if de.event_kind in (
                            "semantic_shift",
                            "borrowing",
                            "tone_loss",
                            "tone_drift",
                            "tonogenesis",
                            "morphology",
                        ):
                            downstream_mutated_fids.update(de.affected_form_ids)
                            if de.event_kind != "tone_drift":
                                downstream_replaced_cids.update(de.affected_concept_ids)
                    for afid in ev.affected_form_ids:
                        ev_edges_f = edges_by_ev_and_form.get((ev.event_id, afid), ())
                        ev_tone_ids = tuple(
                            dict.fromkeys(
                                tid_ef
                                for e_ef in ev_edges_f
                                for tid_ef in (*e_ef.target_tone_ids, *e_ef.source_tone_ids)
                            )
                        )
                        ev_slot_ids = tuple(
                            dict.fromkeys(
                                sid_ef
                                for e_ef in ev_edges_f
                                for sid_ef in (*e_ef.target_slot_ids, *e_ef.source_slot_ids)
                            )
                        )

                        # Resolve final clean tones at child_nid cleanly across pre-canonicalization
                        # mid-branch form_ids (`_cmpd*`, `_ps*`, `_loan*`, `_colex*`, `_coin*`, etc.)
                        # and retained synonyms (`_syn*`).
                        resolved_fid: str = afid
                        final_tones: tuple[str, ...] | None = None
                        resolved_is_fw = False

                        # Priority 1: Exact tone_id / slot_id identity match in paradigms_truth.
                        matched_meta: tuple[str, bool, tuple[str, ...]] | None = None
                        for tid_ef in ev_tone_ids:
                            matched_meta = paradigm_form_by_node_tone_id.get((child_nid, tid_ef))
                            if matched_meta is not None:
                                break
                        if matched_meta is None:
                            for sid_ef in ev_slot_ids:
                                matched_meta = paradigm_form_by_node_slot_id.get((child_nid, sid_ef))
                                if matched_meta is not None:
                                    break
                        if matched_meta is not None:
                            resolved_fid, resolved_is_fw, final_tones = matched_meta
                        else:
                            # Priority 2: Direct form_id lookup (unreplaced forms & `_syn*`).
                            if afid in fw_form_ids:
                                resolved_is_fw = True
                            else:
                                final_tones = clean_tones_by_node_form.get((child_nid, afid))

                            # Priority 3: Pre-canonicalization mid-branch form_id strip fallback
                            # (only for non-synonym primary/cell forms without downstream replacement).
                            if (
                                not resolved_is_fw
                                and final_tones is None
                                and "_syn" not in afid
                                and not any(
                                    _fid_matches_concept(afid, cid_rep)
                                    for cid_rep in downstream_replaced_cids
                                )
                            ):
                                stripped_fid = midbranch_fid_tag_re.sub("", afid)
                                if stripped_fid != afid:
                                    for cand_fid in (
                                        stripped_fid,
                                        f"{stripped_fid}_0",
                                        f"{stripped_fid}_citation",
                                    ):
                                        if cand_fid in fw_form_ids:
                                            resolved_is_fw = True
                                            break
                                        cand_tones = clean_tones_by_node_form.get(
                                            (child_nid, cand_fid)
                                        )
                                        if cand_tones is not None:
                                            resolved_fid = cand_fid
                                            final_tones = cand_tones
                                            break

                        if resolved_is_fw or final_tones is None:
                            continue
                        # Derive per-form expected surface Chao tone(s) from the form's own
                        # logged tone_drift edge notes (e.g. `tone_drift:B->B(¹¹)` when a
                        # COMPLEX->SIMPLE merger simultaneously re-realizes non-merged category B
                        # alongside `merged_from->merged_into`), falling back to `m_chao_n`.
                        logged_edge_chaos: set[str] = set()
                        for e_ef in ev_edges_f:
                            if e_ef.note:
                                m_td = tdrift_note_chao_re.match(e_ef.note.strip())
                                if m_td is not None:
                                    logged_edge_chaos.add(
                                        unicodedata.normalize("NFC", m_td.group(1).strip())
                                    )
                        had_self_constraint_edge = any(
                            e.note and ("sandhi/constraint" in e.note or "neutralised" in e.note)
                            for e in ev_edges_f
                        )
                        if logged_edge_chaos:
                            expected_chaos = logged_edge_chaos
                        elif had_self_constraint_edge:
                            continue
                        else:
                            expected_chaos = {m_chao_n}
                        missing_chaos = sorted(c for c in expected_chaos if c not in final_tones)
                        if not missing_chaos:
                            continue
                        if afid in downstream_mutated_fids or resolved_fid in downstream_mutated_fids:
                            continue
                        if any(
                            _fid_matches_concept(afid, cid_rep)
                            or _fid_matches_concept(resolved_fid, cid_rep)
                            for cid_rep in downstream_replaced_cids
                        ):
                            continue
                        had_downstream_tone_edge = any(
                            e.event_id in downstream_ev_ids
                            for e in tone_edges_by_branch_form.get((bid_ev, afid), ())
                        ) or (
                            resolved_fid != afid
                            and any(
                                e.event_id in downstream_ev_ids
                                for e in tone_edges_by_branch_form.get((bid_ev, resolved_fid), ())
                            )
                        ) or any(
                            e.event_id in downstream_ev_ids
                            for tid_ef in ev_tone_ids
                            for e in tone_edges_by_branch_tone_id.get((bid_ev, tid_ef), ())
                        )
                        if not had_self_constraint_edge and not had_downstream_tone_edge:
                            tdrift_unexplained_contradictions.append(
                                f"{ev.event_id}:{afid}(expected={','.join(missing_chaos)},final={final_tones})"
                            )

            if tdrift_missing_edges:
                errors.append(
                    f"Found {len(tdrift_missing_edges)} EVT_TDRIFT affected form(s) with zero "
                    f"derivation edges: {tdrift_missing_edges[:8]}"
                )
            if tdrift_checked_partition_viols:
                errors.append(
                    f"Found {len(tdrift_checked_partition_viols)} illegal mixed checked->smooth "
                    f"EVT_TDRIFT merger(s) leaving active checked categories: "
                    f"{tdrift_checked_partition_viols[:8]}"
                )
            if tdrift_unexplained_contradictions:
                errors.append(
                    f"Found {len(tdrift_unexplained_contradictions)} EVT_TDRIFT affected form(s) "
                    f"contradicting logged merged_into/surface_chao without a logged constraint or "
                    f"downstream tone edge: {tdrift_unexplained_contradictions[:8]}"
                )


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

    # Support physically isolated `--blind-leaf-bundle` directories (`solver_input/` + `truth/`).
    if (root / "solver_input").is_dir() and not (root / "cldf").is_dir():
        audit = verify_zero_leakage_bundle(root, raise_on_error=False)
        errors.extend(audit.errors)
        checked_files.extend(f"solver_input/{p}" for p in audit.checked_files)
        family_id: str | None = None
        dataset_sha_expected: str | None = None
        dataset_sha_actual: str | None = None
        num_cognate_rows = 0

        bm_path = root / "solver_input" / "blind_manifest.json"
        if bm_path.is_file():
            try:
                bm_obj = json.loads(bm_path.read_text(encoding="utf-8"))
                family_id = str(bm_obj.get("dataset_id") or "") or None
                dataset_sha_expected = str(bm_obj.get("cldf_sha256") or "") or None
            except Exception as exc:
                errors.append(f"Could not parse solver_input/blind_manifest.json: {exc}")
        if (root / "solver_input" / "cldf").is_dir():
            try:
                dataset_sha_actual = compute_cldf_dataset_sha256(root / "solver_input" / "cldf")
            except Exception as exc:
                errors.append(f"Could not hash solver_input/cldf: {exc}")

        # Check (a): every solver_input/cldf/forms.csv stripped segment (excluding boundaries & Chao tones)
        # must be present in solver_input/leaf_phoneme_classes.json.
        solver_forms_csv = root / "solver_input" / "cldf" / "forms.csv"
        solver_leaf_pc_path = root / "solver_input" / "leaf_phoneme_classes.json"
        if solver_forms_csv.is_file() and solver_leaf_pc_path.is_file():
            try:
                leaf_pc_obj = PhonemeClassFile.model_validate_json(
                    solver_leaf_pc_path.read_text(encoding="utf-8")
                )
                declared_leaf_tokens = {
                    unicodedata.normalize("NFC", entry.token) for entry in leaf_pc_obj.phonemes
                } | {
                    unicodedata.normalize("NFC", seg)
                    for cls in leaf_pc_obj.resolved_classes()
                    for seg in cls.members
                }
                missing_leaf_segs: set[str] = set()
                with solver_forms_csv.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        raw_segs = str(row.get("Segments") or "").split()
                        for tok in raw_segs:
                            tok_nfc = unicodedata.normalize("NFC", tok)
                            stripped = tok_nfc.lstrip("ˈˌ")
                            if not stripped or is_boundary_token(stripped) or is_chao_tone_token(stripped):
                                continue
                            if stripped not in declared_leaf_tokens:
                                missing_leaf_segs.add(stripped)
                if missing_leaf_segs:
                    errors.append(
                        "solver_input/leaf_phoneme_classes.json is missing stripped segment(s) "
                        f"observed in solver_input/cldf/forms.csv: {sorted(missing_leaf_segs)}"
                    )
            except Exception as exc:
                errors.append(
                    f"Failed checking solver_input/cldf/forms.csv against leaf_phoneme_classes.json: {exc}"
                )

        truth_dir = root / "truth"
        blind_events_obj: EventsTruthFile | None = None
        blind_paradigms_obj: ParadigmTableTruth | None = None
        blind_traces_obj: DerivationTracesTruthFile | None = None
        blind_proto_obj: ProtoLexiconTruthFile | None = None
        blind_rules_obj: BranchRulesTruthFile | None = None
        blind_tail_obj: TypologyTailEventsTruthFile | None = None
        blind_is_golden = False
        blind_preset = ""
        if require_truth:
            if not truth_dir.is_dir():
                errors.append(f"Missing required truth/ directory in blind leaf bundle: {truth_dir}")
            else:
                gen_manifest_path = truth_dir / "generation_manifest.json"
                if gen_manifest_path.is_file():
                    checked_files.append("truth/generation_manifest.json")
                    try:
                        gm = GenerationManifest.model_validate_json(
                            gen_manifest_path.read_text(encoding="utf-8")
                        )
                        blind_preset = str(getattr(gm.preset, "value", gm.preset))
                        blind_is_golden = blind_preset == "golden_fixture"
                        if family_id is not None and gm.family_id != family_id:
                            errors.append(
                                f"truth/generation_manifest.json family_id {gm.family_id!r} != "
                                f"blind_manifest dataset_id {family_id!r}"
                            )
                        family_id = gm.family_id
                    except Exception as exc:
                        errors.append(f"Invalid truth/generation_manifest.json: {exc}")
                else:
                    errors.append("Missing truth/generation_manifest.json")

                tree_path = truth_dir / "tree.nwk"
                if tree_path.is_file():
                    checked_files.append("truth/tree.nwk")
                    try:
                        _parse_single_newick_nodes(tree_path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        errors.append(f"Invalid truth/tree.nwk: {exc}")
                else:
                    errors.append("Missing truth/tree.nwk")

                for fname, model_cls in _TRUTH_SCHEMA_MAP.items():
                    fpath = truth_dir / fname
                    if not fpath.is_file():
                        errors.append(f"Missing required truth file: truth/{fname}")
                        continue
                    checked_files.append(f"truth/{fname}")
                    try:
                        parsed_truth = model_cls.model_validate_json(fpath.read_text(encoding="utf-8"))
                        if isinstance(parsed_truth, EventsTruthFile):
                            blind_events_obj = parsed_truth
                        elif isinstance(parsed_truth, ParadigmTableTruth):
                            blind_paradigms_obj = parsed_truth
                        elif isinstance(parsed_truth, DerivationTracesTruthFile):
                            blind_traces_obj = parsed_truth
                        elif isinstance(parsed_truth, ProtoLexiconTruthFile):
                            blind_proto_obj = parsed_truth
                        elif isinstance(parsed_truth, BranchRulesTruthFile):
                            blind_rules_obj = parsed_truth
                    except Exception as exc:
                        errors.append(f"Invalid truth/{fname}: {exc}")

                rext_path = truth_dir / "rule_extensions.json"
                if rext_path.is_file():
                    checked_files.append("truth/rule_extensions.json")
                    try:
                        rext_obj = RuleExtensionsTruthFile.model_validate_json(
                            rext_path.read_text(encoding="utf-8")
                        )
                        if family_id is not None and rext_obj.family_id != family_id:
                            errors.append(
                                f"truth/rule_extensions.json family_id ({rext_obj.family_id!r}) != "
                                f"manifest family_id ({family_id!r})"
                            )
                    except Exception as exc:
                        errors.append(f"Invalid truth/rule_extensions.json: {exc}")

                tail_path = truth_dir / "typology_tail_events.json"
                if tail_path.is_file():
                    checked_files.append("truth/typology_tail_events.json")
                    try:
                        tail_obj = TypologyTailEventsTruthFile.model_validate_json(
                            tail_path.read_text(encoding="utf-8")
                        )
                        blind_tail_obj = tail_obj
                        if family_id is not None and tail_obj.family_id != family_id:
                            errors.append(
                                f"truth/typology_tail_events.json family_id ({tail_obj.family_id!r}) != "
                                f"manifest family_id ({family_id!r})"
                            )
                    except Exception as exc:
                        errors.append(f"Invalid truth/typology_tail_events.json: {exc}")

                full_pc_path = truth_dir / "full_phoneme_classes.json"
                if full_pc_path.is_file():
                    checked_files.append("truth/full_phoneme_classes.json")
                    try:
                        pc = PhonemeClassFile.model_validate_json(
                            full_pc_path.read_text(encoding="utf-8")
                        )
                        pc.resolved_classes()
                    except Exception as exc:
                        errors.append(f"Invalid truth/full_phoneme_classes.json: {exc}")

                oracle_path = truth_dir / "identifiability_oracle.json"
                if oracle_path.is_file():
                    checked_files.append("truth/identifiability_oracle.json")
                    try:
                        IdentifiabilityOracleFile.model_validate_json(
                            oracle_path.read_text(encoding="utf-8")
                        )
                    except Exception as exc:
                        errors.append(f"Invalid truth/identifiability_oracle.json: {exc}")

                cldf_truth_dir = truth_dir / "cldf_truth"
                for cname in ("trees.csv", "cognates.csv", "forms_loans.csv", "paradigms_etymons.csv"):
                    cpath = cldf_truth_dir / cname
                    if not cpath.is_file():
                        errors.append(f"Missing truth/cldf_truth/{cname}")
                    else:
                        checked_files.append(f"truth/cldf_truth/{cname}")
                        if cname == "cognates.csv":
                            lines = [ln for ln in cpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
                            num_cognate_rows = max(0, len(lines) - 1)

                # Check (b): every fieldwork transcription noise event in truth/events.json
                # must correspond to a has_noise leaf form.
                if blind_events_obj is not None:
                    fw_events = [
                        ev
                        for ev in blind_events_obj.events
                        if ev.event_kind == "noise"
                        and ev.details.get("noise_channel") == "leaf_fieldwork_transcription"
                    ]
                    if fw_events:
                        known_leaf_has_noise: dict[str, bool] = {}
                        known_leaf_fids: set[str] = set()
                        forms_loans_path = cldf_truth_dir / "forms_loans.csv"
                        if forms_loans_path.is_file():
                            with forms_loans_path.open("r", encoding="utf-8", newline="") as fh:
                                reader = csv.DictReader(fh)
                                has_noise_col = bool(
                                    reader.fieldnames and "Has_Noise" in reader.fieldnames
                                )
                                for row in reader:
                                    rfid = str(row.get("Raw_Form_ID") or "").strip()
                                    if rfid:
                                        known_leaf_fids.add(rfid)
                                        if has_noise_col:
                                            known_leaf_has_noise[rfid] = _is_truthy_loan(
                                                row.get("Has_Noise")
                                            )
                        if blind_proto_obj is not None:
                            known_leaf_fids.update(blind_proto_obj.blind_form_id_map.keys())
                            known_leaf_fids.update(blind_proto_obj.blind_form_id_map.values())
                        if blind_paradigms_obj is not None:
                            for par in blind_paradigms_obj.paradigms:
                                for cell in par.cells:
                                    cf = cell.form
                                    known_leaf_fids.add(cf.form_id)
                                    if cf.form_id in known_leaf_has_noise:
                                        known_leaf_has_noise[cf.form_id] = (
                                            known_leaf_has_noise[cf.form_id] and bool(cf.has_noise)
                                        )
                                    else:
                                        known_leaf_has_noise[cf.form_id] = bool(cf.has_noise)
                        noise_edge_targets = (
                            {
                                (e.event_id, e.target_form_id)
                                for e in blind_traces_obj.edges
                                if e.tag.value == "NOISE"
                            }
                            if blind_traces_obj is not None
                            else set()
                        )
                        is_compact_events = (
                            not any(e.affected_form_ids for e in blind_events_obj.events)
                            and (blind_traces_obj is None or not blind_traces_obj.edges)
                        )
                        for ev in fw_events:
                            if not ev.affected_form_ids:
                                if not is_compact_events:
                                    errors.append(
                                        f"Fieldwork noise event {ev.event_id!r} in truth/events.json "
                                        "lists zero affected_form_ids"
                                    )
                                continue
                            for afid in ev.affected_form_ids:
                                if known_leaf_fids and afid not in known_leaf_fids:
                                    errors.append(
                                        f"Fieldwork noise event {ev.event_id!r} references "
                                        f"unknown non-leaf form_id {afid!r}"
                                    )
                                elif afid in known_leaf_has_noise:
                                    if not known_leaf_has_noise[afid]:
                                        errors.append(
                                            f"Fieldwork noise event {ev.event_id!r} targets leaf "
                                            f"form {afid!r} with has_noise=False"
                                        )
                                elif blind_traces_obj is not None and (ev.event_id, afid) not in noise_edge_targets:
                                    errors.append(
                                        f"Fieldwork noise event {ev.event_id!r} targets form {afid!r} "
                                        "without matching NOISE derivation edge"
                                    )

                # Iter-3 invariants (a) closed tones, (b) pre-fieldwork inventory exactness,
                # (c) clean truth form/cell max_onset/max_coda compliance, and (c3) checked-tone
                # syllable licensing & Sinosphere coda whitelist.
                blind_leaf_rows: list[tuple[str, str, list[str], bool, bool]] = []
                fl_blind_to_raw_leaf: dict[str, str] = {}
                fl_path = cldf_truth_dir / "forms_loans.csv"
                if fl_path.is_file():
                    with fl_path.open("r", encoding="utf-8", newline="") as fh:
                        for row in csv.DictReader(fh):
                            blind_lid_r = str(row.get("Language_ID") or "").strip()
                            raw_lid = str(row.get("Raw_Language_ID") or "").strip()
                            raw_fid = str(row.get("Raw_Form_ID") or "").strip()
                            toks_r = str(row.get("Segments") or "").split()
                            n_ch = tuple(
                                c.strip()
                                for c in str(row.get("Noise_Channels") or "").split(",")
                                if c.strip()
                            )
                            has_n = _is_truthy_loan(row.get("Has_Noise"))
                            is_fw_row = ("fieldwork" in n_ch) or (has_n and not n_ch)
                            if blind_lid_r and raw_lid:
                                fl_blind_to_raw_leaf[blind_lid_r] = raw_lid
                            if raw_lid and raw_fid:
                                blind_leaf_rows.append((raw_lid, raw_fid, toks_r, is_fw_row, has_n))
                blind_to_truth_leaf: dict[str, str] = {}
                blind_leaf_map_file = truth_dir / "blind_leaf_id_map.json"
                if blind_leaf_map_file.is_file():
                    try:
                        raw_blm = json.loads(blind_leaf_map_file.read_text(encoding="utf-8"))
                        if isinstance(raw_blm, dict):
                            blind_to_truth_leaf.update(
                                {str(k): str(v) for k, v in raw_blm.items()}
                            )
                    except Exception:
                        pass
                if blind_proto_obj is not None and blind_proto_obj.blind_leaf_id_map:
                    blind_to_truth_leaf.update(blind_proto_obj.blind_leaf_id_map)
                for b_lid_k, r_lid_v in fl_blind_to_raw_leaf.items():
                    blind_to_truth_leaf.setdefault(b_lid_k, r_lid_v)
                solver_cldf_leaf_rows: list[tuple[str, str, str, list[str]]] = []
                if solver_forms_csv.is_file():
                    b2r_fid = (
                        blind_proto_obj.blind_form_id_map
                        if blind_proto_obj is not None
                        else {}
                    )
                    with solver_forms_csv.open("r", encoding="utf-8", newline="") as fh:
                        for srow in csv.DictReader(fh):
                            s_lid = str(srow.get("Language_ID") or "").strip()
                            s_fid = str(srow.get("ID") or "").strip()
                            s_toks = str(srow.get("Segments") or "").split()
                            if s_lid and s_fid and s_toks:
                                truth_lid = blind_to_truth_leaf.get(s_lid, s_lid)
                                raw_fid_s = b2r_fid.get(s_fid, s_fid)
                                solver_cldf_leaf_rows.append(
                                    (truth_lid, s_fid, raw_fid_s, s_toks)
                                )
                blind_par_csv_rows: list[tuple[str, str, list[str]]] = []
                solver_par_csv = root / "solver_input" / "cldf" / "paradigms.csv"
                truth_par_ety = cldf_truth_dir / "paradigms_etymons.csv"
                if solver_par_csv.is_file():
                    raw_lid_by_pid: dict[str, str] = {}
                    if truth_par_ety.is_file():
                        with truth_par_ety.open("r", encoding="utf-8", newline="") as fh:
                            for erow in csv.DictReader(fh):
                                pid_e = str(erow.get("ID") or "").strip()
                                rlid_e = str(erow.get("Raw_Language_ID") or "").strip()
                                if pid_e and rlid_e:
                                    raw_lid_by_pid[pid_e] = rlid_e
                    with solver_par_csv.open("r", encoding="utf-8", newline="") as fh:
                        for prow in csv.DictReader(fh):
                            pid_p = str(prow.get("ID") or "").strip()
                            raw_lid_p = raw_lid_by_pid.get(
                                pid_p, str(prow.get("Language_ID") or "").strip()
                            )
                            toks_p = str(prow.get("Segments") or "").split()
                            if raw_lid_p and pid_p and toks_p:
                                blind_par_csv_rows.append((raw_lid_p, pid_p, toks_p))
                _validate_iter3_truth_invariants(
                    proto_lex_truth=blind_proto_obj,
                    paradigms_truth=blind_paradigms_obj,
                    events_truth=blind_events_obj,
                    traces_truth=blind_traces_obj,
                    leaf_form_rows=blind_leaf_rows,
                    errors=errors,
                    is_golden_fixture=blind_is_golden,
                    paradigm_csv_rows=blind_par_csv_rows,
                    branch_rules_truth=blind_rules_obj,
                    tail_events_truth=blind_tail_obj,
                    allowed_codas=(
                        SINOSPHERE_ALLOWED_CODAS if blind_preset == "tonal_sinosphere" else None
                    ),
                    cldf_leaf_rows=solver_cldf_leaf_rows,
                )

        if family_id is not None and root.name != family_id:
            msg = f"Bundle directory name {root.name!r} does not match dataset_id {family_id!r}."
            if strict_dir_name:
                errors.append(msg)
            else:
                warnings.append(msg)

        return BundleValidationReport(
            bundle_dir=str(root),
            family_id=family_id,
            ok=(len(errors) == 0),
            errors=tuple(errors),
            warnings=tuple(warnings),
            checked_files=tuple(sorted(dict.fromkeys(checked_files))),
            dataset_sha256_expected=dataset_sha_expected,
            dataset_sha256_actual=dataset_sha_actual,
            num_languages=audit.taxon_count,
            num_concepts=audit.concept_count,
            num_forms=audit.form_count,
            num_cognate_rows=num_cognate_rows,
        )

    # ------------------------------------------------------------------
    # (a) Validate generation_manifest.json & directory-name convention
    # ------------------------------------------------------------------
    manifest: GenerationManifest | None = None
    manifest_path = root / "generation_manifest.json"
    if not manifest_path.is_file():
        if require_truth:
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
    is_blind = bool(manifest.blind_mode) if manifest is not None else (not require_truth)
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
    cldf_form_ids: set[str] = set()
    cldf_cognateset_ids: set[str] = set()
    paradigm_etymon_ids: set[str] = set()
    scoped_leaves: set[str] | None = None
    scoped_internal_nodes: set[str] | None = None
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
                if family_id is None:
                    dc_id = str(dataset.properties.get("dc:identifier") or "").strip()
                    family_id = dc_id or root.name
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
                form_lang_ids: dict[str, str] = {}
                try:
                    for row_idx, row in enumerate(dataset["FormTable"], start=2):
                        fid = str(row.get("ID") or "").strip()
                        lid_row = str(row.get("Language_ID") or "").strip()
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
                        if fid:
                            cldf_form_ids.add(fid)
                            if lid_row:
                                form_lang_ids[fid] = lid_row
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
                            if cogset_id:
                                cldf_cognateset_ids.add(cogset_id)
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
                std_par_csv_rows: list[tuple[str, str, list[str]]] = []
                if par_table is not None:
                    checked_files.append("cldf/paradigms.csv")
                    for row_idx, row in enumerate(par_table, start=2):
                        pid = str(row.get("ID") or f"row-{row_idx}").strip()
                        par_lid = str(row.get("Language_ID") or "").strip()
                        raw_par_form = str(row.get("Form") or "")
                        if not raw_par_form:
                            errors.append(f"paradigms.csv row {row_idx} ({pid!r}) has empty Form")
                        elif unicodedata.normalize("NFC", raw_par_form) != raw_par_form:
                            errors.append(
                                f"paradigms.csv row {row_idx} ({pid!r}) Form is not NFC-normalized"
                            )
                        par_etymon = str(row.get("Etymon_ID") or "").strip()
                        if par_etymon:
                            paradigm_etymon_ids.add(par_etymon)
                        if is_blind and not _OPAQUE_COG_RE.fullmatch(par_etymon):
                            errors.append(
                                f"paradigms.csv row {row_idx} ({pid!r}) has non-opaque "
                                f"Etymon_ID {par_etymon!r} in blind_mode=True "
                                "(expected ^COG_[0-9]+$)"
                            )
                        segs = _as_token_list(row.get("Segments"))
                        if not segs:
                            errors.append(f"paradigms.csv row {row_idx} ({pid!r}) has empty Segments")
                        else:
                            if par_lid:
                                std_par_csv_rows.append((par_lid, pid, segs))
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
                        scoped_leaves, scoped_internal_nodes = _parse_single_newick_nodes(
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
    resolved_pc_class_ids: set[str] | None = None
    scoped_all_nodes: set[str] | None = (
        (scoped_leaves | scoped_internal_nodes)
        if (scoped_leaves is not None and scoped_internal_nodes is not None)
        else None
    )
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
            resolved_pc_class_ids = {defn.class_id for defn in resolved}
            for defn in resolved:
                if f"${defn.class_id}" in attested_tokens:
                    errors.append(
                        f"Phoneme class '${defn.class_id}' collides with attested token in FormTable"
                    )
                if scoped_all_nodes is not None and defn.scope_node_ids:
                    for scope_nid in defn.scope_node_ids:
                        if scope_nid not in scoped_all_nodes:
                            errors.append(
                                f"Phoneme class '${defn.class_id}' scope_node_id {scope_nid!r} "
                                "is not a scoped node in tree_dataset_scoped.nwk"
                            )
        except Exception as exc:
            errors.append(f"Invalid phoneme_classes.json: {exc}")
    elif manifest is not None and manifest.has_phoneme_classes and require_truth:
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
        elif require_truth and manifest is not None and manifest.oracle_file is not None:
            errors.append(f"Manifest declares oracle_file={oracle_rel!r} but file is missing")

    proto_lex_truth: ProtoLexiconTruthFile | None = None
    branch_rules_truth: BranchRulesTruthFile | None = None
    events_truth: EventsTruthFile | None = None
    paradigms_truth: ParadigmTableTruth | None = None
    traces_truth: DerivationTracesTruthFile | None = None
    tail_events_truth: TypologyTailEventsTruthFile | None = None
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
                        proto_lex_truth = parsed
                        for pf in parsed.proto_forms:
                            for sl in pf.morpheme_slices:
                                if all(is_chao_tone_token(tok) for tok in sl.tokens):
                                    errors.append(
                                        f"{rel_name} ProtoFormTruth {pf.form_id!r} morph "
                                        f"{sl.morph_id!r} is a tone-only shattered slice"
                                    )
                    elif isinstance(parsed, BranchRulesTruthFile):
                        branch_rules_truth = parsed
                    elif isinstance(parsed, EventsTruthFile):
                        events_truth = parsed
                    elif isinstance(parsed, ParadigmTableTruth):
                        paradigms_truth = parsed
                    elif isinstance(parsed, DerivationTracesTruthFile):
                        traces_truth = parsed
                except Exception as exc:
                    errors.append(f"Invalid {rel_name}: {exc}")
            rext_path = truth_dir / "rule_extensions.json"
            if rext_path.is_file():
                rel_rext = f"{truth_rel}/rule_extensions.json"
                checked_files.append(rel_rext)
                try:
                    rext_parsed = RuleExtensionsTruthFile.model_validate_json(
                        rext_path.read_text(encoding="utf-8")
                    )
                    if family_id is not None and rext_parsed.family_id != family_id:
                        errors.append(
                            f"{rel_rext} family_id ({rext_parsed.family_id!r}) != "
                            f"manifest.family_id ({family_id!r})"
                        )
                except Exception as exc:
                    errors.append(f"Invalid {rel_rext}: {exc}")
            tail_path = truth_dir / "typology_tail_events.json"
            if tail_path.is_file():
                rel_tail = f"{truth_rel}/typology_tail_events.json"
                checked_files.append(rel_tail)
                try:
                    tail_parsed = TypologyTailEventsTruthFile.model_validate_json(
                        tail_path.read_text(encoding="utf-8")
                    )
                    tail_events_truth = tail_parsed
                    if family_id is not None and tail_parsed.family_id != family_id:
                        errors.append(
                            f"{rel_tail} family_id ({tail_parsed.family_id!r}) != "
                            f"manifest.family_id ({family_id!r})"
                        )
                except Exception as exc:
                    errors.append(f"Invalid {rel_tail}: {exc}")
        elif require_truth:
            errors.append(f"Required truth directory {truth_rel!r} is missing")

    # Cross-check fieldwork noise events in standard layout truth/events.json against leaf forms.
    if events_truth is not None:
        std_fw_events = [
            ev
            for ev in events_truth.events
            if ev.event_kind == "noise"
            and ev.details.get("noise_channel") == "leaf_fieldwork_transcription"
        ]
        if std_fw_events:
            std_par_noise: dict[str, bool] = {}
            std_known_fids: set[str] = set(cldf_form_ids)
            if proto_lex_truth is not None:
                std_known_fids.update(proto_lex_truth.blind_form_id_map.keys())
                std_known_fids.update(proto_lex_truth.blind_form_id_map.values())
            if paradigms_truth is not None:
                for par in paradigms_truth.paradigms:
                    for cell in par.cells:
                        std_known_fids.add(cell.form.form_id)
                        std_par_noise[cell.form.form_id] = bool(cell.form.has_noise)
            std_noise_edges = (
                {
                    (e.event_id, e.target_form_id)
                    for e in traces_truth.edges
                    if e.tag.value == "NOISE"
                }
                if traces_truth is not None
                else set()
            )
            std_is_compact_events = (
                not any(e.affected_form_ids for e in events_truth.events)
                and (traces_truth is None or not traces_truth.edges)
            )
            for ev in std_fw_events:
                if not ev.affected_form_ids:
                    if not std_is_compact_events:
                        errors.append(
                            f"{truth_rel}/events.json fieldwork noise event {ev.event_id!r} "
                            "lists zero affected_form_ids"
                        )
                    continue
                for afid in ev.affected_form_ids:
                    if std_known_fids and afid not in std_known_fids:
                        errors.append(
                            f"{truth_rel}/events.json fieldwork noise event {ev.event_id!r} "
                            f"references unknown leaf form_id {afid!r}"
                        )
                    elif afid in std_par_noise and not std_par_noise[afid]:
                        errors.append(
                            f"{truth_rel}/events.json fieldwork noise event {ev.event_id!r} "
                            f"targets paradigm leaf form {afid!r} with has_noise=False"
                        )
                    elif traces_truth is not None and (ev.event_id, afid) not in std_noise_edges:
                        errors.append(
                            f"{truth_rel}/events.json fieldwork noise event {ev.event_id!r} "
                            f"targets form {afid!r} without matching NOISE derivation edge"
                        )

    # Cross-check branch_rules.json class references against phoneme_classes.json.
    if branch_rules_truth is not None and resolved_pc_class_ids is not None:
        for rule in branch_rules_truth.rules:
            refs = set(rule.referenced_class_ids) | {
                match.group(1) for match in _CLASS_ID_REF_RE.finditer(rule.dsl_projection)
            }
            for cid in sorted(refs):
                if cid not in resolved_pc_class_ids:
                    errors.append(
                        f"{truth_rel}/branch_rules.json rule {rule.rule_id!r} references "
                        f"undefined phoneme class '${cid}' not in phoneme_classes.json"
                    )

    # Optional workbench payload anti-leakage & strict WorkbenchPayload contract check.
    wb_leaf_src_form_ids: set[str] = set()
    wb_all_src_cog_ids: set[str] = set()
    wb_candidates: list[Path] = []
    if family_id is not None:
        preferred_wb = root / "workbench" / f"{family_id}.payload.json"
        if preferred_wb.is_file():
            wb_candidates.append(preferred_wb)
    if not wb_candidates and manifest is None and (root / "workbench").is_dir():
        wb_candidates.extend(sorted((root / "workbench").glob("*.payload.json")))

    if wb_candidates:
        for wb_path in wb_candidates:
            wb_rel = f"workbench/{wb_path.name}"
            checked_files.append(wb_rel)
            try:
                wb_data = json.loads(wb_path.read_text(encoding="utf-8"))
                if not isinstance(wb_data, dict):
                    errors.append(f"{wb_rel} must decode to a JSON object")
                    continue

                for req_key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
                    if req_key not in wb_data:
                        errors.append(f"{wb_rel} missing required key {req_key!r}")
                extra_keys = sorted(set(wb_data) - _WORKBENCH_ALLOWED_TOP_LEVEL_KEYS)
                if extra_keys:
                    errors.append(
                        f"{wb_rel} contains disallowed top-level key(s) {extra_keys} "
                        "(WorkbenchPayload enforces extra='forbid')"
                    )
                if "tree_method" in wb_data and wb_data["tree_method"] not in _WORKBENCH_VALID_TREE_METHODS:
                    errors.append(
                        f"{wb_rel} has invalid tree_method {wb_data['tree_method']!r}"
                    )
                if "random_seed" in wb_data and (
                    not isinstance(wb_data["random_seed"], int)
                    or isinstance(wb_data["random_seed"], bool)
                ):
                    errors.append(
                        f"{wb_rel} has non-integer random_seed {wb_data['random_seed']!r}"
                    )

                lexicons_raw = wb_data.get("lexicons")
                if not isinstance(lexicons_raw, list):
                    errors.append(f"{wb_rel} 'lexicons' must be a list")
                    lexicons_raw = []
                elif len(lexicons_raw) < 2:
                    errors.append(
                        f"{wb_rel} requires at least 2 lexicons, got {len(lexicons_raw)}"
                    )

                lex_vids: set[str] = set()
                seen_form_ids: set[str] = set()
                seen_membership_ids: set[str] = set()
                leaf_form_concepts: list[tuple[object, object]] = []

                for lex in lexicons_raw:
                    if not isinstance(lex, dict):
                        errors.append(f"{wb_rel} lexicon entry must be an object")
                        continue
                    vid = lex.get("variety_id")
                    if not isinstance(vid, str) or not vid.strip():
                        errors.append(f"{wb_rel} lexicon missing non-empty variety_id")
                        continue
                    if vid in lex_vids:
                        errors.append(f"{wb_rel} duplicate lexicon variety_id {vid!r}")
                    lex_vids.add(vid)

                    forms_raw = lex.get("forms")
                    if not isinstance(forms_raw, list):
                        errors.append(f"{wb_rel} lexicon {vid!r} 'forms' must be a list")
                        continue
                    for form in forms_raw:
                        if not isinstance(form, dict):
                            errors.append(f"{wb_rel} leaf form in {vid!r} must be an object")
                            continue
                        fid = form.get("form_id")
                        if not isinstance(fid, str) or not fid.strip():
                            errors.append(f"{wb_rel} leaf form in {vid!r} missing non-empty form_id")
                        else:
                            if fid in seen_form_ids:
                                errors.append(f"{wb_rel} duplicate form_id {fid!r}")
                            seen_form_ids.add(fid)
                        if form.get("variety_id") != vid:
                            errors.append(
                                f"{wb_rel} leaf form {fid!r} variety_id {form.get('variety_id')!r} "
                                f"!= lexicon variety_id {vid!r}"
                            )
                        leaf_form_concepts.append((fid, form.get("concept_id")))
                        for beam_key in ("beam_rank", "beam_log_score", "prior_probability"):
                            if form.get(beam_key) is not None:
                                errors.append(
                                    f"{wb_rel} observed leaf form {fid!r} "
                                    f"illegally sets {beam_key}={form.get(beam_key)!r}"
                                )
                        src_fid = str(
                            (form.get("provenance") or {}).get("source_form_id")
                            or fid
                            or ""
                        )
                        if src_fid:
                            wb_leaf_src_form_ids.add(src_fid)
                        if is_blind:
                            bad_sub = _contains_forbidden_blind_form_substring(src_fid)
                            if bad_sub is not None:
                                errors.append(
                                    f"{wb_rel} observed leaf form {src_fid!r} leaks provenance "
                                    f"substring {bad_sub!r} in blind_mode=True"
                                )
                        segs_raw = form.get("segments")
                        if not isinstance(segs_raw, list) or not segs_raw:
                            errors.append(f"{wb_rel} leaf form {fid!r} has empty/invalid segments")
                            segs_list: list[str] = []
                        else:
                            segs_list = [str(t) for t in segs_raw]
                            if not any(not is_boundary_token(t) for t in segs_list):
                                errors.append(
                                    f"{wb_rel} leaf form {fid!r} contains only boundary tokens"
                                )
                            for tok in segs_list:
                                try:
                                    validate_cldf_segment_token(tok)
                                except ValueError as exc:
                                    errors.append(f"{wb_rel} leaf form {fid!r} token error: {exc}")
                        for mem in form.get("cognate_memberships", ()):
                            _validate_wb_membership(
                                wb_rel=wb_rel,
                                context_label="leaf",
                                family_id=family_id,
                                mem=mem,
                                segs=segs_list,
                                is_blind=is_blind,
                                seen_membership_ids=seen_membership_ids,
                                observed_src_cogs=wb_all_src_cog_ids,
                                errors=errors,
                            )

                concepts_raw = wb_data.get("concepts")
                if not isinstance(concepts_raw, list):
                    errors.append(f"{wb_rel} 'concepts' must be a list")
                else:
                    seen_concept_ids: set[str] = set()
                    for concept in concepts_raw:
                        if not isinstance(concept, dict):
                            errors.append(f"{wb_rel} concept entry must be an object")
                            continue
                        cid = concept.get("concept_id")
                        if not isinstance(cid, str) or not cid.strip():
                            errors.append(f"{wb_rel} concept missing non-empty concept_id")
                            continue
                        if cid in seen_concept_ids:
                            errors.append(f"{wb_rel} duplicate concept_id {cid!r}")
                        seen_concept_ids.add(cid)
                    for form_fid, form_cid in leaf_form_concepts:
                        if not isinstance(form_cid, str) or not form_cid.strip():
                            errors.append(
                                f"{wb_rel} leaf form {form_fid!r} missing non-empty concept_id"
                            )
                        elif form_cid not in seen_concept_ids:
                            errors.append(
                                f"{wb_rel} leaf form {form_fid!r} references concept_id "
                                f"{form_cid!r} not present in concepts"
                            )

                wb_nwk = wb_data.get("newick")
                wb_leaves: set[str] | None = None
                wb_internal_nodes: set[str] | None = None
                if not isinstance(wb_nwk, str) or not wb_nwk.strip():
                    errors.append(f"{wb_rel} 'newick' must be a non-empty string")
                else:
                    try:
                        wb_leaves, wb_internal_nodes = _parse_single_newick_nodes(wb_nwk)
                        if lex_vids and wb_leaves != lex_vids:
                            errors.append(
                                f"{wb_rel} newick leaves {sorted(wb_leaves)} != "
                                f"lexicons variety_ids {sorted(lex_vids)}"
                            )
                        if scoped_leaves is not None and wb_leaves != scoped_leaves:
                            errors.append(
                                f"{wb_rel} newick leaves {sorted(wb_leaves)} != "
                                f"tree_dataset_scoped.nwk leaves {sorted(scoped_leaves)}"
                            )
                    except Exception as exc:
                        errors.append(f"{wb_rel} invalid newick: {exc}")

                bindings_raw = wb_data.get("historical_form_bindings")
                if not isinstance(bindings_raw, list):
                    errors.append(f"{wb_rel} 'historical_form_bindings' must be a list")
                    bindings_raw = []
                seen_src_vids: set[str] = set()
                for binding in bindings_raw:
                    if not isinstance(binding, dict):
                        errors.append(f"{wb_rel} historical binding entry must be an object")
                        continue
                    b_node_id = binding.get("node_id")
                    b_src_vid = binding.get("source_variety_id")
                    if not isinstance(b_src_vid, str) or not b_src_vid.strip():
                        errors.append(f"{wb_rel} historical binding missing source_variety_id")
                    else:
                        if b_src_vid in seen_src_vids:
                            errors.append(
                                f"{wb_rel} duplicate historical source_variety_id {b_src_vid!r}"
                            )
                        seen_src_vids.add(b_src_vid)
                        if b_src_vid in lex_vids:
                            errors.append(
                                f"{wb_rel} leaks historical source_variety_id "
                                f"{b_src_vid!r} in lexicons"
                            )
                    if not isinstance(b_node_id, str) or not b_node_id.strip():
                        errors.append(f"{wb_rel} historical binding missing node_id")
                    else:
                        if b_node_id in lex_vids:
                            errors.append(
                                f"{wb_rel} historical node_id {b_node_id!r} "
                                "collides with leaf lexicon variety_id"
                            )
                        if wb_internal_nodes is not None and b_node_id not in wb_internal_nodes:
                            errors.append(
                                f"{wb_rel} historical node_id {b_node_id!r} is not an "
                                f"internal node in workbench newick {sorted(wb_internal_nodes)}"
                            )
                    b_role = binding.get("role")
                    if b_role not in _WORKBENCH_VALID_ROLES:
                        errors.append(
                            f"{wb_rel} historical binding {b_src_vid!r} has invalid role {b_role!r}"
                        )
                    b_gek = binding.get("gold_evidence_kind")
                    if b_gek is not None and b_gek not in _WORKBENCH_VALID_GOLD_EVIDENCE_KINDS:
                        errors.append(
                            f"{wb_rel} historical binding {b_src_vid!r} has invalid "
                            f"gold_evidence_kind {b_gek!r}"
                        )
                    b_tv = binding.get("target_validity")
                    if b_tv is not None and b_tv not in _WORKBENCH_VALID_TARGET_VALIDITIES:
                        errors.append(
                            f"{wb_rel} historical binding {b_src_vid!r} has invalid "
                            f"target_validity {b_tv!r}"
                        )
                    b_forms = binding.get("forms")
                    if not isinstance(b_forms, list) or not b_forms:
                        errors.append(
                            f"{wb_rel} historical binding {b_src_vid!r} must contain at least one form"
                        )
                        continue
                    for form in b_forms:
                        if not isinstance(form, dict):
                            errors.append(
                                f"{wb_rel} historical form in {b_src_vid!r} must be an object"
                            )
                            continue
                        fid = form.get("form_id")
                        if not isinstance(fid, str) or not fid.strip():
                            errors.append(
                                f"{wb_rel} historical form in {b_src_vid!r} missing non-empty form_id"
                            )
                        else:
                            if fid in seen_form_ids:
                                errors.append(f"{wb_rel} duplicate form_id {fid!r}")
                            seen_form_ids.add(fid)
                        if form.get("variety_id") != b_node_id:
                            errors.append(
                                f"{wb_rel} historical form {fid!r} variety_id "
                                f"{form.get('variety_id')!r} != binding node_id {b_node_id!r}"
                            )
                        segs_raw = form.get("segments")
                        if not isinstance(segs_raw, list) or not segs_raw:
                            errors.append(
                                f"{wb_rel} historical form {fid!r} has empty/invalid segments"
                            )
                            segs_list = []
                        else:
                            segs_list = [str(t) for t in segs_raw]
                            if not any(not is_boundary_token(t) for t in segs_list):
                                errors.append(
                                    f"{wb_rel} historical form {fid!r} contains only boundary tokens"
                                )
                            for tok in segs_list:
                                try:
                                    validate_cldf_segment_token(tok)
                                except ValueError as exc:
                                    errors.append(
                                        f"{wb_rel} historical form {fid!r} token error: {exc}"
                                    )
                        for mem in form.get("cognate_memberships", ()):
                            _validate_wb_membership(
                                wb_rel=wb_rel,
                                context_label="historical",
                                family_id=family_id,
                                mem=mem,
                                segs=segs_list,
                                is_blind=is_blind,
                                seen_membership_ids=seen_membership_ids,
                                observed_src_cogs=wb_all_src_cog_ids,
                                errors=errors,
                            )
            except Exception as exc:
                errors.append(f"Invalid {wb_rel}: {exc}")
    elif manifest is not None and manifest.has_workbench_payload and family_id is not None:
        errors.append(
            f"Manifest declares has_workbench_payload=True but workbench/{family_id}.payload.json is missing"
        )

    # Cross-check blind reverse maps in truth/proto_lexicons.json cover all blind IDs in CLDF & workbench.
    if is_blind and proto_lex_truth is not None:
        form_map_keys = set(proto_lex_truth.blind_form_id_map.keys())
        cog_map_keys = set(proto_lex_truth.blind_cognateset_map.keys())
        missing_cldf_forms = sorted(cldf_form_ids - form_map_keys)
        if missing_cldf_forms:
            errors.append(
                f"{truth_rel}/proto_lexicons.json blind_form_id_map missing CLDF FormTable ID(s): "
                f"{missing_cldf_forms[:5]}"
            )
        missing_wb_forms = sorted(wb_leaf_src_form_ids - form_map_keys)
        if missing_wb_forms:
            errors.append(
                f"{truth_rel}/proto_lexicons.json blind_form_id_map missing workbench leaf form ID(s): "
                f"{missing_wb_forms[:5]}"
            )
        missing_cldf_cogs = sorted(cldf_cognateset_ids - cog_map_keys)
        if missing_cldf_cogs:
            errors.append(
                f"{truth_rel}/proto_lexicons.json blind_cognateset_map missing CLDF Cognateset_ID(s): "
                f"{missing_cldf_cogs[:5]}"
            )
        missing_par_cogs = sorted(paradigm_etymon_ids - cog_map_keys)
        if missing_par_cogs:
            errors.append(
                f"{truth_rel}/proto_lexicons.json blind_cognateset_map missing paradigms.csv Etymon_ID(s): "
                f"{missing_par_cogs[:5]}"
            )
        missing_wb_cogs = sorted(wb_all_src_cog_ids - cog_map_keys)
        if missing_wb_cogs:
            errors.append(
                f"{truth_rel}/proto_lexicons.json blind_cognateset_map missing workbench cognateset ID(s): "
                f"{missing_wb_cogs[:5]}"
            )

    # Iter-3 invariants (a) closed tones, (b) pre-fieldwork inventory exactness,
    # and (c) clean truth form/cell max_onset/max_coda compliance (standard layout).
    if proto_lex_truth is not None:
        std_par_meta: dict[str, tuple[bool, bool]] = {}
        if paradigms_truth is not None:
            for par in paradigms_truth.paradigms:
                for cell in par.cells:
                    cf = cell.form
                    is_fw_c = ("fieldwork" in cf.noise_channels) or cf.has_fieldwork_noise or (
                        cf.has_noise and not cf.noise_channels
                    )
                    std_par_meta[cf.form_id] = (is_fw_c, bool(cf.has_noise))
        std_blind_to_truth_leaf: dict[str, str] = {}
        std_blm_file = root / truth_rel / "blind_leaf_id_map.json"
        if std_blm_file.is_file():
            try:
                raw_std_blm = json.loads(std_blm_file.read_text(encoding="utf-8"))
                if isinstance(raw_std_blm, dict):
                    std_blind_to_truth_leaf.update(
                        {str(k): str(v) for k, v in raw_std_blm.items()}
                    )
            except Exception:
                pass
        if proto_lex_truth.blind_leaf_id_map:
            std_blind_to_truth_leaf.update(proto_lex_truth.blind_leaf_id_map)
        std_leaf_rows: list[tuple[str, str, list[str], bool, bool]] = []
        if "form_segments" in locals() and "form_lang_ids" in locals():
            for fid_s, segs_s in form_segments.items():
                lid_s = form_lang_ids.get(fid_s, "")
                raw_lid_s = std_blind_to_truth_leaf.get(lid_s, lid_s)
                raw_fid_s = proto_lex_truth.blind_form_id_map.get(fid_s, fid_s)
                is_fw_s, has_n_s = std_par_meta.get(raw_fid_s, (False, False))
                if raw_lid_s and raw_fid_s:
                    std_leaf_rows.append((raw_lid_s, raw_fid_s, segs_s, is_fw_s, has_n_s))
        std_preset = (
            str(getattr(manifest.preset, "value", manifest.preset))
            if manifest is not None
            else ""
        )
        _validate_iter3_truth_invariants(
            proto_lex_truth=proto_lex_truth,
            paradigms_truth=paradigms_truth,
            events_truth=events_truth,
            traces_truth=traces_truth,
            leaf_form_rows=std_leaf_rows,
            errors=errors,
            is_golden_fixture=(std_preset == "golden_fixture"),
            paradigm_csv_rows=std_par_csv_rows if "std_par_csv_rows" in locals() else (),
            branch_rules_truth=branch_rules_truth,
            tail_events_truth=tail_events_truth,
            allowed_codas=(
                SINOSPHERE_ALLOWED_CODAS if std_preset == "tonal_sinosphere" else None
            ),
        )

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
    "ZeroLeakageAuditReport",
    "validate_bundle",
    "verify_zero_leakage_bundle",
]
