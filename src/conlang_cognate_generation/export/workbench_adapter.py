"""Zero-dependency ``WorkbenchPayload`` JSON adapter (``--emit-workbench-payload``).

Emits ``<out>/<family_id>/workbench/<family_id>.payload.json`` conforming strictly
to downstream ``cognate_reconstruction.schemas.ingestion.WorkbenchPayload``
(``ConfigDict(strict=True, extra="forbid")``) **without importing**
``cognate_reconstruction`` or ``lingpy``.

Key interchange invariants enforced:
- Dataset-prefixed leaf ``LanguageLexicon`` IDs (``f"{family_id}:{lang_id}"``)
  and concept IDs (``f"{family_id}:{concept_id}"``; no ``Concepticon_ID`` in blind mode).
- Observed leaves omit ``beam_rank``, ``beam_log_score``, and ``prior_probability``
  (implicitly ``None`` downstream so leaf synonyms are never pruned).
- ``SEGMENT_SLICE`` ``cognate_memberships`` (``cognate_set_id=None``,
  ``scope="segment_slice"``, ``interpretation="partial_cognate"``,
  ``slice_unit="segment"``, 0-based ``segment_indices`` covering every non-boundary
  token including standalone Chao tone tokens).
- Dataset-scoped rooted Newick tree matching ``tree_dataset_scoped.nwk``.
- ``historical_form_bindings`` splitting ``TargetValidity.VALIDATED``
  (``source_variety_id=f"synthetic:{family_id}:{node_id}"``) vs.
  ``TargetValidity.UNDERDETERMINED``
  (``source_variety_id=f"synthetic:{family_id}:{node_id}:underdetermined"``,
  listing up to ``K_max`` tie alternatives as distinct ``form_id``s sharing
  ``concept_id``) under ``(default_adapter_regime, default_adapter_view)``
  with ``gold_evidence_kind="synthetic"`` and ``role="target"``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

import newick
import pycldf

from conlang_cognate_generation.export.cldf_writer import (
    BlindExportMaps,
    _sanitize_cldf_id,
    _validate_cldf_id,
    apply_stress_mark_to_form_tokens,
    build_blind_export_maps,
    resolve_cognate_assignment,
    resolve_leaf_stress_transcription_map,
    validate_cldf_segment_token,
)
from conlang_cognate_generation.phonology.features import is_boundary_token
from conlang_cognate_generation.schemas.common import (
    EvaluationRegime,
    EvaluationView,
    GoldEvidenceKind,
    TargetValidity,
)
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    GenerationManifest,
    IdentifiabilityOracleFile,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    ViewValidityRecord,
)
from conlang_cognate_generation.schemas.word_state import WordForm
from conlang_cognate_generation.tree.phylo import SimulatedPhylogeny

_SLICE_RE = re.compile(r"^(\d+)(?::(\d+))?$")


@dataclass(frozen=True)
class WorkbenchPayloadResult:
    """Summary of a serialized ``WorkbenchPayload`` JSON artifact."""

    payload_path: Path
    family_id: str
    regime: EvaluationRegime
    view: EvaluationView
    num_lexicons: int
    num_concepts: int
    num_leaf_forms: int
    num_historical_bindings: int
    num_validated_forms: int
    num_underdetermined_forms: int


def _non_boundary_runs(tokens: Sequence[str]) -> list[list[int]]:
    """Return 0-based contiguous non-boundary index runs separated by ``+``/``-``."""
    runs: list[list[int]] = []
    current: list[int] = []
    for idx, tok in enumerate(tokens):
        if is_boundary_token(tok):
            if current:
                runs.append(current)
                current = []
        else:
            current.append(idx)
    if current:
        runs.append(current)
    return runs


def _indices_to_contiguous_1based_slices(segment_indices: Sequence[int]) -> list[str]:
    """Convert 0-based token indices into contiguous 1-based inclusive ``start:end`` runs."""
    if not segment_indices:
        raise ValueError("segment_indices must be non-empty")
    sorted_indices = sorted(segment_indices)
    runs: list[str] = []
    run_start = sorted_indices[0]
    run_prev = sorted_indices[0]
    for idx in sorted_indices[1:]:
        if idx == run_prev + 1:
            run_prev = idx
        else:
            runs.append(f"{run_start + 1}:{run_prev + 1}")
            run_start = idx
            run_prev = idx
    runs.append(f"{run_start + 1}:{run_prev + 1}")
    return runs


def _make_membership_dict(
    *,
    family_id: str,
    membership_id: str,
    source_membership_id: str,
    raw_cognateset_id: str,
    segment_indices: Sequence[int],
    source_row: int,
    doubt: bool | None,
    source_reference: str,
) -> dict[str, Any]:
    indices = sorted(segment_indices)
    slice_runs = _indices_to_contiguous_1based_slices(indices)
    return {
        "membership_id": membership_id,
        "cognate_set_id": f"{family_id}:{raw_cognateset_id}",
        "scope": "segment_slice",
        "interpretation": "partial_cognate",
        "segment_indices": indices,
        "slice_unit": "segment",
        "provenance": {
            "dataset_id": family_id,
            "source_table": "CognateTable",
            "source_row": int(source_row),
            "source_membership_id": source_membership_id,
            "source_cognateset_id": raw_cognateset_id,
            "source_segment_slice": slice_runs,
            "source_slice_unit": "segment",
            "alignment": [],
            "sources": [],
            "cognate_detection_method": None,
            "alignment_method": None,
            "alignment_source": None,
            "doubt": doubt,
            "comment": None,
            "source_reference": source_reference,
            "compatibility_rule_ids": [],
        },
    }


def _select_view_validity(
    proto_form: ProtoFormTruth,
    *,
    regime: EvaluationRegime,
    view: EvaluationView,
) -> ViewValidityRecord | None:
    if not proto_form.validity_by_view:
        return None
    for rec in proto_form.validity_by_view:
        if rec.regime == regime and rec.view == view:
            return rec
    available = sorted(
        (rec.regime.value, rec.view.value) for rec in proto_form.validity_by_view
    )
    req_regime = regime.value if isinstance(regime, EvaluationRegime) else str(regime)
    req_view = view.value if isinstance(view, EvaluationView) else str(view)
    raise ValueError(
        f"ProtoFormTruth {proto_form.form_id!r} (node_id={proto_form.node_id!r}, "
        f"concept_id={proto_form.concept_id!r}) has no validity_by_view entry for "
        f"(regime={req_regime!r}, view={req_view!r}); available (regime, view) pairs: {available}"
    )


def _map_proto_etymon_id(
    raw_etymon_id: str,
    cognateset_map: Mapping[str, str] | None,
) -> str:
    sanitized = _sanitize_cldf_id(raw_etymon_id)
    if cognateset_map is None:
        return sanitized
    return cognateset_map[sanitized]


def _partition_indices_proportionally(
    all_non_boundary: Sequence[int],
    weights: Sequence[int],
) -> list[list[int]]:
    """Partition ``all_non_boundary`` into ``len(weights)`` non-empty slices proportionally.

    Uses deterministic largest-remainder (Hamilton) apportionment guaranteeing at least
    1 token per slice when ``len(all_non_boundary) >= len(weights)``.
    """
    n_slices = len(weights)
    total_tokens = len(all_non_boundary)
    if n_slices == 0:
        raise ValueError("weights must be non-empty")
    if total_tokens < n_slices:
        raise ValueError(
            f"Cannot partition {total_tokens} non-boundary tokens across {n_slices} slices"
        )
    if n_slices == 1:
        return [list(all_non_boundary)]

    total_weight = sum(max(1, int(w)) for w in weights)
    remaining = total_tokens - n_slices
    exact = [remaining * max(1, int(w)) / total_weight for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    leftover = remaining - sum(floors)
    order = sorted(range(n_slices), key=lambda i: (-(exact[i] - floors[i]), i))
    bonus = set(order[:leftover])
    counts = [1 + floors[i] + (1 if i in bonus else 0) for i in range(n_slices)]

    chunks: list[list[int]] = []
    cursor = 0
    for count in counts:
        chunks.append(list(all_non_boundary[cursor : cursor + count]))
        cursor += count
    return chunks


def _build_proto_lexical_form_dict(
    *,
    family_id: str,
    node_id: str,
    proto_form: ProtoFormTruth,
    form_id_suffix: str,
    tokens: tuple[str, ...],
    is_primary_truth: bool,
    source_row: int,
    cognateset_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    validated_tokens = [validate_cldf_segment_token(tok) for tok in tokens]
    scoped_node_id = f"{family_id}:{node_id}"
    raw_form_id = f"{proto_form.form_id}{form_id_suffix}"
    scoped_form_id = f"{family_id}:{raw_form_id}"
    scoped_concept_id = f"{family_id}:{proto_form.concept_id}"

    runs = _non_boundary_runs(validated_tokens)
    all_non_boundary = [idx for run in runs for idx in run]
    if not all_non_boundary:
        raise ValueError(
            f"Proto form {raw_form_id!r} contains zero non-boundary tokens: {validated_tokens!r}"
        )

    memberships: list[dict[str, Any]] = []
    cognate_set_id: str | None = None

    if is_primary_truth:
        for slice_idx, sl in enumerate(proto_form.morpheme_slices, start=1):
            src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
            memberships.append(
                _make_membership_dict(
                    family_id=family_id,
                    membership_id=f"{family_id}:proto-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=_map_proto_etymon_id(sl.etymon_id, cognateset_map),
                    segment_indices=list(range(sl.start_index - 1, sl.end_index)),
                    source_row=source_row,
                    doubt=False,
                    source_reference="truth/proto_lexicons.json",
                )
            )
    else:
        exact_ranges = [
            list(range(sl.start_index - 1, sl.end_index)) for sl in proto_form.morpheme_slices
        ]
        exact_aligned = (
            len(validated_tokens) == len(proto_form.tokens)
            and all(
                0 <= idx < len(validated_tokens) and not is_boundary_token(validated_tokens[idx])
                for rng in exact_ranges
                for idx in rng
            )
            and {idx for rng in exact_ranges for idx in rng} == set(all_non_boundary)
        )
        if exact_aligned:
            for slice_idx, (rng, sl) in enumerate(
                zip(exact_ranges, proto_form.morpheme_slices, strict=True), start=1
            ):
                src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                memberships.append(
                    _make_membership_dict(
                        family_id=family_id,
                        membership_id=f"{family_id}:proto-membership:{src_mid}",
                        source_membership_id=src_mid,
                        raw_cognateset_id=_map_proto_etymon_id(sl.etymon_id, cognateset_map),
                        segment_indices=rng,
                        source_row=source_row,
                        doubt=False,
                        source_reference="truth/proto_lexicons.json",
                    )
                )
        elif len(runs) == len(proto_form.morpheme_slices):
            for slice_idx, (run, sl) in enumerate(
                zip(runs, proto_form.morpheme_slices, strict=True), start=1
            ):
                src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                memberships.append(
                    _make_membership_dict(
                        family_id=family_id,
                        membership_id=f"{family_id}:proto-membership:{src_mid}",
                        source_membership_id=src_mid,
                        raw_cognateset_id=_map_proto_etymon_id(sl.etymon_id, cognateset_map),
                        segment_indices=run,
                        source_row=source_row,
                        doubt=False,
                        source_reference="truth/proto_lexicons.json",
                    )
                )
        elif len(all_non_boundary) >= len(proto_form.morpheme_slices):
            weights = [len(sl.tokens) for sl in proto_form.morpheme_slices]
            chunks = _partition_indices_proportionally(all_non_boundary, weights)
            for slice_idx, (chunk, sl) in enumerate(
                zip(chunks, proto_form.morpheme_slices, strict=True), start=1
            ):
                src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                memberships.append(
                    _make_membership_dict(
                        family_id=family_id,
                        membership_id=f"{family_id}:proto-membership:{src_mid}",
                        source_membership_id=src_mid,
                        raw_cognateset_id=_map_proto_etymon_id(sl.etymon_id, cognateset_map),
                        segment_indices=chunk,
                        source_row=source_row,
                        doubt=False,
                        source_reference="truth/proto_lexicons.json",
                    )
                )
        else:
            src_mid = f"PROTO_{raw_form_id}_01"
            memberships.append(
                _make_membership_dict(
                    family_id=family_id,
                    membership_id=f"{family_id}:proto-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=_map_proto_etymon_id(proto_form.etymon_id, cognateset_map),
                    segment_indices=all_non_boundary,
                    source_row=source_row,
                    doubt=False,
                    source_reference="truth/proto_lexicons.json",
                )
            )

    # Intentionally omit beam_rank / beam_log_score / prior_probability (None).
    return {
        "form_id": scoped_form_id,
        "variety_id": scoped_node_id,
        "concept_id": scoped_concept_id,
        "segments": validated_tokens,
        "cognate_set_id": cognate_set_id,
        "cognate_memberships": memberships,
        "analysis": None,
        "morphological_boundary_tokens": ["+", "-"],
        "provenance": {
            "dataset_id": family_id,
            "source_form_id": raw_form_id,
            "source_language_id": node_id,
            "source_glottocode": None,
            "tree_glottocode": None,
            "source_row": int(source_row),
            "segment_source": "Segments",
            "source_segments": [],
            "source_reference": "truth/proto_lexicons.json",
            "compatibility_rule_ids": [],
        },
    }


def _validity_source_variety_id(
    family_id: str,
    node_id: str,
    validity: TargetValidity,
) -> str:
    if validity is TargetValidity.VALIDATED:
        return f"synthetic:{family_id}:{node_id}"
    if validity is TargetValidity.UNDERDETERMINED:
        return f"synthetic:{family_id}:{node_id}:underdetermined"
    return f"synthetic:{family_id}:{node_id}:provisional_proxy"


def _validity_note(
    *,
    validity: TargetValidity,
    regime: EvaluationRegime,
    view: EvaluationView,
    k_max: int,
    extra_notes: Sequence[str],
) -> str:
    base = (
        f"SynthPhylo synthetic gold target classified under regime={regime.value!r}, "
        f"view={view.value!r} (validity={validity.value!r})."
    )
    if validity is TargetValidity.UNDERDETERMINED:
        base += (
            f" Lists up to K_max={k_max} tie alternatives as distinct form_ids sharing concept_id; "
            "note that downstream any-alternative scoring ignores cross-word consistency, so exact "
            "accuracy on this binding is bounded by consistent_tie_upper_bound rather than "
            "bayes_tie_expectation."
        )
    unique_extra = list(dict.fromkeys(n.strip() for n in extra_notes if n and n.strip()))
    if unique_extra:
        base += " Notes: " + "; ".join(unique_extra[:5])
    return base


def _build_historical_form_bindings(
    *,
    family_id: str,
    internal_node_ids: Sequence[str],
    proto_lexicons: ProtoLexiconTruthFile | None,
    regime: EvaluationRegime,
    view: EvaluationView,
    k_max: int,
    raw_to_blind_cog: Mapping[str, str] | None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Build deterministic ``HistoricalFormBinding`` dicts grouped by ``(node_id, TargetValidity)``."""
    historical_bindings: list[dict[str, Any]] = []
    num_validated_forms = 0
    num_underdetermined_forms = 0
    internal_id_set = set(internal_node_ids)

    if proto_lexicons is None or not proto_lexicons.proto_forms:
        return historical_bindings, num_validated_forms, num_underdetermined_forms

    grouped: dict[
        tuple[str, TargetValidity], list[tuple[ProtoFormTruth, ViewValidityRecord | None]]
    ] = {}
    for proto_form in sorted(
        proto_lexicons.proto_forms,
        key=lambda pf: (pf.node_id, pf.concept_id, pf.form_id),
    ):
        if proto_form.node_id not in internal_id_set:
            raise ValueError(
                f"ProtoFormTruth {proto_form.form_id!r} references node_id={proto_form.node_id!r}, "
                f"which is not an internal node in internal_node_ids {tuple(internal_node_ids)}"
            )
        rec = _select_view_validity(proto_form, regime=regime, view=view)
        validity = rec.validity if rec is not None else TargetValidity.VALIDATED
        grouped.setdefault((proto_form.node_id, validity), []).append((proto_form, rec))

    validity_order = (
        TargetValidity.VALIDATED,
        TargetValidity.PROVISIONAL_PROXY,
        TargetValidity.UNDERDETERMINED,
    )
    proto_row_num = 1
    for raw_node_id in internal_node_ids:
        for validity in validity_order:
            items = grouped.get((raw_node_id, validity))
            if not items:
                continue

            binding_forms: list[dict[str, Any]] = []
            extra_notes: list[str] = []

            for proto_form, rec in items:
                if rec is not None and rec.note is not None:
                    extra_notes.append(rec.note)

                if validity is TargetValidity.UNDERDETERMINED:
                    candidate_seqs: list[tuple[str, ...]] = [proto_form.tokens]
                    seen_seqs: set[tuple[str, ...]] = {proto_form.tokens}
                    if rec is not None:
                        for alt in rec.tie_alternatives:
                            alt_tuple = tuple(alt)
                            if alt_tuple not in seen_seqs and len(candidate_seqs) < k_max:
                                seen_seqs.add(alt_tuple)
                                candidate_seqs.append(alt_tuple)

                    for alt_idx, seq in enumerate(candidate_seqs):
                        suffix = "" if alt_idx == 0 else f"__alt{alt_idx}"
                        binding_forms.append(
                            _build_proto_lexical_form_dict(
                                family_id=family_id,
                                node_id=raw_node_id,
                                proto_form=proto_form,
                                form_id_suffix=suffix,
                                tokens=seq,
                                is_primary_truth=(alt_idx == 0),
                                source_row=proto_row_num,
                                cognateset_map=raw_to_blind_cog,
                            )
                        )
                        proto_row_num += 1
                        num_underdetermined_forms += 1
                else:
                    binding_forms.append(
                        _build_proto_lexical_form_dict(
                            family_id=family_id,
                            node_id=raw_node_id,
                            proto_form=proto_form,
                            form_id_suffix="",
                            tokens=proto_form.tokens,
                            is_primary_truth=True,
                            source_row=proto_row_num,
                            cognateset_map=raw_to_blind_cog,
                        )
                    )
                    proto_row_num += 1
                    if validity is TargetValidity.VALIDATED:
                        num_validated_forms += 1

            historical_bindings.append(
                {
                    "node_id": f"{family_id}:{raw_node_id}",
                    "role": "target",
                    "source_variety_id": _validity_source_variety_id(
                        family_id, raw_node_id, validity
                    ),
                    "source_declared_historical": True,
                    "forms": binding_forms,
                    "lineage_relations": [],
                    "source_reference": "truth/proto_lexicons.json",
                    "gold_evidence_kind": GoldEvidenceKind.SYNTHETIC.value,
                    "target_validity": validity.value,
                    "target_validity_note": _validity_note(
                        validity=validity,
                        regime=regime,
                        view=view,
                        k_max=k_max,
                        extra_notes=extra_notes,
                    ),
                }
            )

    return historical_bindings, num_validated_forms, num_underdetermined_forms


def build_workbench_payload_dict(
    *,
    config: SimulationConfig,
    phylogeny: SimulatedPhylogeny,
    leaf_forms: Sequence[WordForm],
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    concept_glosses: Mapping[str, str] | None = None,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    blind_mode: bool = True,
    debug_glosses: bool | None = None,
    expose_loans_in_cldf: bool = False,
    include_config_snapshot: bool = False,
    adapter_regime: EvaluationRegime | None = None,
    adapter_view: EvaluationView | None = None,
    branch_lengths: Mapping[str, float] | None = None,
    blind_maps: BlindExportMaps | None = None,
    leaf_stress_transcribed: Mapping[str, bool] | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Build a strict ``WorkbenchPayload``-compatible JSON dict without importing downstream code.

    Returns ``(payload_dict, num_validated_forms, num_underdetermined_forms)``.
    """
    family_id = config.family_id
    regime = EvaluationRegime(
        adapter_regime if adapter_regime is not None else config.oracle.default_adapter_regime
    )
    view = EvaluationView(
        adapter_view if adapter_view is not None else config.oracle.default_adapter_view
    )
    k_max = int(config.oracle.k_max_alternatives)
    use_debug_glosses = (
        config.lexicon.debug_glosses if debug_glosses is None else bool(debug_glosses)
    )
    effective_blind_mode = bool(blind_mode) and not (
        use_debug_glosses or bool(expose_loans_in_cldf) or bool(include_config_snapshot)
    )

    leaf_id_set = set(phylogeny.leaf_ids)

    sorted_forms = sorted(
        leaf_forms,
        key=lambda f: (f.variety_id, f.concept_id, f.form_id),
    )
    if not sorted_forms:
        raise ValueError("leaf_forms must contain at least one observed leaf WordForm")

    seen_form_ids: set[str] = set()
    for form in sorted_forms:
        if form.variety_id not in leaf_id_set:
            raise ValueError(
                f"Leaf form {form.form_id!r} references non-leaf variety_id {form.variety_id!r}"
            )
        _validate_cldf_id(form.form_id, field_name="FormTable.ID")
        _validate_cldf_id(form.variety_id, field_name="Language_ID")
        _validate_cldf_id(form.concept_id, field_name="Parameter_ID")
        if form.form_id in seen_form_ids:
            raise ValueError(f"Duplicate leaf form_id {form.form_id!r}")
        seen_form_ids.add(form.form_id)

    active_blind_maps: BlindExportMaps | None = None
    if effective_blind_mode:
        active_blind_maps = (
            blind_maps
            if blind_maps is not None
            else build_blind_export_maps(
                family_id=family_id,
                leaf_forms=sorted_forms,
                loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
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
    raw_to_blind_cog = (
        active_blind_maps.raw_to_blind_cognateset if active_blind_maps is not None else None
    )

    node_stress_systems_wb = (
        proto_lexicons.node_stress_systems if proto_lexicons is not None else {}
    )
    resolved_stress_map = (
        dict(leaf_stress_transcribed)
        if leaf_stress_transcribed is not None
        else resolve_leaf_stress_transcription_map(
            config,
            phylogeny.leaf_ids,
            node_stress_systems_wb or None,
        )
    )

    forms_by_lang: dict[str, list[dict[str, Any]]] = {lid: [] for lid in phylogeny.leaf_ids}
    concept_ids_set: set[str] = set()

    cog_row_num = 2
    for form_row_num, form in enumerate(sorted_forms, start=2):
        tokens = tuple(
            validate_cldf_segment_token(tok)
            for tok in apply_stress_mark_to_form_tokens(
                form,
                transcribe_stress=bool(resolved_stress_map.get(form.variety_id, False)),
                stress_system=node_stress_systems_wb.get(
                    form.variety_id, config.prosody_tone.stress_system
                ),
            )
        )
        slices = form.compute_morpheme_slices()
        morph_by_id = {m.morph_id: m for m in form.morphs}
        exported_form_id = (
            active_blind_maps.raw_to_blind_form_id[form.form_id]
            if active_blind_maps is not None
            else form.form_id
        )

        memberships: list[dict[str, Any]] = []
        for slice_idx, (morph_id, start, end, _slice_tokens) in enumerate(slices, start=1):
            morph = morph_by_id[morph_id]
            raw_cognateset_id, doubt = resolve_cognate_assignment(
                form,
                morph,
                loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
                cognate_overrides=cognate_overrides,
            )
            exported_cogset_id = (
                raw_to_blind_cog[raw_cognateset_id]
                if raw_to_blind_cog is not None
                else raw_cognateset_id
            )
            src_mid = f"COG_{exported_form_id}_{slice_idx:02d}"
            memberships.append(
                _make_membership_dict(
                    family_id=family_id,
                    membership_id=f"{family_id}:cognate-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=exported_cogset_id,
                    segment_indices=list(range(start - 1, end)),
                    source_row=cog_row_num,
                    doubt=doubt,
                    source_reference="cldf/Wordlist-metadata.json",
                )
            )
            cog_row_num += 1

        concept_ids_set.add(form.concept_id)
        # Observed leaves MUST omit beam_rank / beam_log_score / prior_probability (None).
        forms_by_lang[form.variety_id].append(
            {
                "form_id": f"{family_id}:{exported_form_id}",
                "variety_id": f"{family_id}:{form.variety_id}",
                "concept_id": f"{family_id}:{form.concept_id}",
                "segments": list(tokens),
                "cognate_set_id": None,
                "cognate_memberships": memberships,
                "analysis": None,
                "morphological_boundary_tokens": ["+", "-"],
                "provenance": {
                    "dataset_id": family_id,
                    "source_form_id": exported_form_id,
                    "source_language_id": form.variety_id,
                    "source_glottocode": None,
                    "tree_glottocode": None,
                    "source_row": form_row_num,
                    "segment_source": "Segments",
                    "source_segments": [],
                    "source_reference": "cldf/Wordlist-metadata.json",
                    "compatibility_rule_ids": [],
                },
            }
        )

    lexicons: list[dict[str, Any]] = []
    for lang_id in phylogeny.leaf_ids:
        lang_forms = forms_by_lang[lang_id]
        if not lang_forms:
            continue
        lexicons.append(
            {
                "variety_id": f"{family_id}:{lang_id}",
                "name": lang_id,
                "forms": lang_forms,
                "dataset_id": family_id,
                "source_language_id": lang_id,
                "source_glottocode": None,
                "tree_glottocode": None,
                "compatibility_rule_ids": [],
                "family": family_id,
                "is_historical": False,
            }
        )

    if len(lexicons) < 2:
        raise ValueError(
            f"WorkbenchPayload requires at least 2 populated leaf lexicons, got {len(lexicons)}"
        )

    concepts: list[dict[str, Any]] = [
        {
            "concept_id": f"{family_id}:{cid}",
            "gloss": (
                unicodedata.normalize("NFC", concept_glosses[cid])
                if (use_debug_glosses and concept_glosses is not None and cid in concept_glosses)
                else cid
            ),
            "concepticon_id": None,
            "aliases": [],
            "semantic_field": None,
        }
        for cid in sorted(concept_ids_set)
    ]

    scoped_newick = phylogeny.to_newick(
        dataset_prefix=family_id,
        branch_lengths=None if effective_blind_mode else branch_lengths,
    )

    historical_bindings, num_validated_forms, num_underdetermined_forms = (
        _build_historical_form_bindings(
            family_id=family_id,
            internal_node_ids=phylogeny.internal_node_ids,
            proto_lexicons=proto_lexicons,
            regime=regime,
            view=view,
            k_max=k_max,
            raw_to_blind_cog=raw_to_blind_cog,
        )
    )

    payload: dict[str, Any] = {
        "lexicons": lexicons,
        "concepts": concepts,
        "newick": scoped_newick,
        "historical_form_bindings": historical_bindings,
        "tree_method": "neighbor",
        "random_seed": int(config.seed),
    }
    return payload, num_validated_forms, num_underdetermined_forms


def _serialize_payload_json(payload: Mapping[str, Any], *, compact: bool = False) -> str:
    if compact:
        return json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False) + "\n"
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_workbench_payload(
    bundle_root: Path | str,
    *,
    config: SimulationConfig,
    phylogeny: SimulatedPhylogeny,
    leaf_forms: Sequence[WordForm],
    proto_lexicons: ProtoLexiconTruthFile | None = None,
    concept_glosses: Mapping[str, str] | None = None,
    cognate_overrides: Mapping[tuple[str, str], tuple[str, bool]] | None = None,
    blind_mode: bool = True,
    debug_glosses: bool | None = None,
    expose_loans_in_cldf: bool = False,
    include_config_snapshot: bool = False,
    adapter_regime: EvaluationRegime | None = None,
    adapter_view: EvaluationView | None = None,
    branch_lengths: Mapping[str, float] | None = None,
    blind_maps: BlindExportMaps | None = None,
    leaf_stress_transcribed: Mapping[str, bool] | None = None,
    compact: bool = False,
) -> WorkbenchPayloadResult:
    """Write ``<bundle_root>/workbench/<family_id>.payload.json`` with zero downstream imports."""
    regime = EvaluationRegime(
        adapter_regime if adapter_regime is not None else config.oracle.default_adapter_regime
    )
    view = EvaluationView(
        adapter_view if adapter_view is not None else config.oracle.default_adapter_view
    )

    payload, num_validated, num_underdetermined = build_workbench_payload_dict(
        config=config,
        phylogeny=phylogeny,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_lexicons,
        concept_glosses=concept_glosses,
        cognate_overrides=cognate_overrides,
        blind_mode=blind_mode,
        debug_glosses=debug_glosses,
        expose_loans_in_cldf=expose_loans_in_cldf,
        include_config_snapshot=include_config_snapshot,
        adapter_regime=regime,
        adapter_view=view,
        branch_lengths=branch_lengths,
        blind_maps=blind_maps,
        leaf_stress_transcribed=leaf_stress_transcribed,
    )

    root_path = Path(bundle_root)
    wb_dir = root_path / "workbench"
    wb_dir.mkdir(parents=True, exist_ok=True)
    payload_path = wb_dir / f"{config.family_id}.payload.json"
    payload_path.write_text(
        _serialize_payload_json(payload, compact=compact),
        encoding="utf-8",
    )

    num_leaf_forms = sum(len(lex["forms"]) for lex in payload["lexicons"])
    return WorkbenchPayloadResult(
        payload_path=payload_path,
        family_id=config.family_id,
        regime=regime,
        view=view,
        num_lexicons=len(payload["lexicons"]),
        num_concepts=len(payload["concepts"]),
        num_leaf_forms=num_leaf_forms,
        num_historical_bindings=len(payload["historical_form_bindings"]),
        num_validated_forms=num_validated,
        num_underdetermined_forms=num_underdetermined,
    )


def _unquote_newick_label(label: str) -> str:
    if len(label) >= 2 and label[0] == "'" and label[-1] == "'":
        return label[1:-1].replace("''", "'")
    return label


def _strip_family_prefix(label: str, family_id: str) -> str:
    unquoted = _unquote_newick_label(label)
    prefix = f"{family_id}:"
    if unquoted.startswith(prefix):
        return unquoted[len(prefix) :]
    return unquoted


def _serialize_scoped_newick(node: newick.Node, family_id: str, *, is_root: bool = True) -> str:
    raw_name = _unquote_newick_label(node.name or "")
    if not raw_name:
        raise ValueError("Newick node is missing a label")
    prefix = f"{family_id}:"
    scoped_name = raw_name if raw_name.startswith(prefix) else f"{prefix}{raw_name}"
    label = f"'{scoped_name}'"
    if node.descendants:
        children = ",".join(
            _serialize_scoped_newick(child, family_id, is_root=False)
            for child in node.descendants
        )
        body = f"({children}){label}"
    else:
        body = label
    if not is_root and node._length is not None:
        return f"{body}:{node._length}"
    return body


def _extract_internal_node_ids_preorder(tree: newick.Node, family_id: str) -> tuple[str, ...]:
    ordered: list[str] = []

    def _walk(node: newick.Node) -> None:
        if node.descendants:
            if not node.name:
                raise ValueError("Newick internal node is missing a label")
            ordered.append(_strip_family_prefix(node.name, family_id))
            for child in node.descendants:
                _walk(child)

    _walk(tree)
    return tuple(ordered)


def _as_token_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        return value.split() if value.strip() else []
    return []


def _parse_optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"true", "1", "yes", "t"}:
        return True
    if text in {"false", "0", "no", "f"}:
        return False
    raise ValueError(f"Cannot parse boolean value {value!r}")


def _is_truthy_loan(value: object) -> bool:
    return _parse_optional_bool(value) is True


def _parse_segment_slice_to_0based(raw_slices: Sequence[str], num_tokens: int) -> list[int]:
    indices: list[int] = []
    for spec in raw_slices:
        match = _SLICE_RE.fullmatch(spec)
        if match is None:
            raise ValueError(f"Malformed CLDF Segment_Slice entry {spec!r}")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start or end > num_tokens:
            raise ValueError(
                f"CLDF Segment_Slice {spec!r} out of bounds for form of length {num_tokens}"
            )
        indices.extend(range(start - 1, end))
    if not indices:
        raise ValueError("CLDF Segment_Slice resolved to zero segment indices")
    return sorted(dict.fromkeys(indices))


def export_workbench_from_bundle(
    bundle_root: Path | str,
    *,
    output_path: Path | str | None = None,
    regime: EvaluationRegime = EvaluationRegime.BLIND_SUBTREE_ONLY,
    view: EvaluationView = EvaluationView.RAW_TOKENS,
    include_targets: bool = True,
    exclude_flagged_loans: bool = False,
    compact: bool = False,
) -> WorkbenchPayloadResult:
    """Export a ``WorkbenchPayload`` JSON directly from an existing on-disk SynthPhylo bundle.

    Reads ``cldf/``, ``tree_dataset_scoped.nwk`` (or ``tree.nwk`` / ``cldf/trees.csv``),
    optional ``generation_manifest.json``, optional ``truth/proto_lexicons.json``, and
    optional ``identifiability_oracle.json`` without re-running simulation.
    """
    root_path = Path(bundle_root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Bundle directory does not exist: {root_path}")
    regime = EvaluationRegime(regime)
    view = EvaluationView(view)

    cldf_dir = root_path / "cldf"
    if not cldf_dir.is_dir():
        raise FileNotFoundError(f"Missing required CLDF directory: {cldf_dir}")

    meta_candidates = sorted(cldf_dir.glob("*-metadata.json"))
    if len(meta_candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 *-metadata.json file in {cldf_dir}, found {[p.name for p in meta_candidates]}"
        )
    dataset = pycldf.Dataset.from_metadata(meta_candidates[0])

    manifest: GenerationManifest | None = None
    manifest_path = root_path / "generation_manifest.json"
    if manifest_path.is_file():
        manifest = GenerationManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )

    proto_lexicons: ProtoLexiconTruthFile | None = None
    truth_rel = manifest.truth_dir if manifest is not None else "truth"
    if include_targets and truth_rel is not None:
        proto_path = root_path / truth_rel / "proto_lexicons.json"
        if proto_path.is_file():
            proto_lexicons = ProtoLexiconTruthFile.model_validate_json(
                proto_path.read_text(encoding="utf-8")
            )

    oracle: IdentifiabilityOracleFile | None = None
    oracle_rel = manifest.oracle_file if manifest is not None else "identifiability_oracle.json"
    if oracle_rel is not None:
        oracle_path = root_path / oracle_rel
        if oracle_path.is_file():
            oracle = IdentifiabilityOracleFile.model_validate_json(
                oracle_path.read_text(encoding="utf-8")
            )

    dc_identifier = str(dataset.properties.get("dc:identifier") or "").strip()
    family_id = (
        manifest.family_id
        if manifest is not None
        else (
            proto_lexicons.family_id
            if proto_lexicons is not None
            else (dc_identifier or root_path.name)
        )
    )
    random_seed = int(manifest.seed) if manifest is not None else 0
    is_blind = (
        bool(manifest.blind_mode)
        if manifest is not None
        else (bool(proto_lexicons.blind_cognateset_map) if proto_lexicons is not None else True)
    )
    if oracle is not None:
        k_max = int(oracle.k_max_alternatives)
    elif manifest is not None and manifest.config_snapshot is not None:
        k_max = int(manifest.config_snapshot.oracle.k_max_alternatives)
    else:
        k_max = 4

    # Read LanguageTable preserving deterministic leaf order.
    leaf_order: list[str] = []
    for row in dataset["LanguageTable"]:
        lid = _validate_cldf_id(str(row.get("ID") or "").strip(), field_name="LanguageTable.ID")
        if lid not in leaf_order:
            leaf_order.append(lid)
    leaf_id_set = set(leaf_order)

    # Read ParameterTable gloss map.
    param_glosses: dict[str, str] = {}
    for row in dataset["ParameterTable"]:
        pid = _validate_cldf_id(str(row.get("ID") or "").strip(), field_name="ParameterTable.ID")
        pname = str(row.get("Name") or "").strip() or pid
        param_glosses[pid] = unicodedata.normalize("NFC", pname)

    # Read CognateTable grouped by Form_ID preserving exact source row numbers.
    cognates_by_form: dict[str, list[tuple[int, str, str, list[str], bool | None]]] = {}
    try:
        cog_table = dataset["CognateTable"]
    except KeyError:
        cog_table = None
    if cog_table is not None:
        for cog_row_num, row in enumerate(cog_table, start=2):
            src_mid = str(row.get("ID") or "").strip()
            fid = str(row.get("Form_ID") or "").strip()
            cogset_id = str(row.get("Cognateset_ID") or "").strip()
            raw_slices = _as_token_list(row.get("Segment_Slice"))
            doubt = _parse_optional_bool(row.get("Doubt"))
            cognates_by_form.setdefault(fid, []).append(
                (cog_row_num, src_mid, cogset_id, raw_slices, doubt)
            )

    # Read FormTable and assemble leaf lexicons.
    forms_by_lang: dict[str, list[dict[str, Any]]] = {lid: [] for lid in leaf_order}
    pre_filter_counts: dict[str, int] = {lid: 0 for lid in leaf_order}
    concept_ids_set: set[str] = set()
    seen_form_ids: set[str] = set()

    for form_row_num, row in enumerate(dataset["FormTable"], start=2):
        fid = _validate_cldf_id(str(row.get("ID") or "").strip(), field_name="FormTable.ID")
        lang_id = _validate_cldf_id(
            str(row.get("Language_ID") or "").strip(), field_name="Language_ID"
        )
        concept_id = _validate_cldf_id(
            str(row.get("Parameter_ID") or "").strip(), field_name="Parameter_ID"
        )
        if lang_id not in leaf_id_set:
            raise ValueError(
                f"FormTable row {form_row_num} ({fid!r}) references unknown Language_ID {lang_id!r}"
            )
        if fid in seen_form_ids:
            raise ValueError(f"Duplicate FormTable.ID {fid!r}")
        seen_form_ids.add(fid)
        pre_filter_counts[lang_id] += 1

        if exclude_flagged_loans and _is_truthy_loan(row.get("Loan")):
            continue

        raw_tokens = _as_token_list(row.get("Segments"))
        if not raw_tokens:
            raise ValueError(f"FormTable row {form_row_num} ({fid!r}) has empty Segments")
        tokens = [validate_cldf_segment_token(tok) for tok in raw_tokens]

        memberships: list[dict[str, Any]] = []
        for cog_row_num, src_mid, cogset_id, raw_slices, doubt in cognates_by_form.get(fid, ()):
            seg_indices = _parse_segment_slice_to_0based(raw_slices, len(tokens))
            memberships.append(
                _make_membership_dict(
                    family_id=family_id,
                    membership_id=f"{family_id}:cognate-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=cogset_id,
                    segment_indices=seg_indices,
                    source_row=cog_row_num,
                    doubt=doubt,
                    source_reference="cldf/Wordlist-metadata.json",
                )
            )

        concept_ids_set.add(concept_id)
        forms_by_lang[lang_id].append(
            {
                "form_id": f"{family_id}:{fid}",
                "variety_id": f"{family_id}:{lang_id}",
                "concept_id": f"{family_id}:{concept_id}",
                "segments": tokens,
                "cognate_set_id": None,
                "cognate_memberships": memberships,
                "analysis": None,
                "morphological_boundary_tokens": ["+", "-"],
                "provenance": {
                    "dataset_id": family_id,
                    "source_form_id": fid,
                    "source_language_id": lang_id,
                    "source_glottocode": None,
                    "tree_glottocode": None,
                    "source_row": form_row_num,
                    "segment_source": "Segments",
                    "source_segments": [],
                    "source_reference": "cldf/Wordlist-metadata.json",
                    "compatibility_rule_ids": [],
                },
            }
        )

    if exclude_flagged_loans:
        emptied_varieties = [
            lid
            for lid in leaf_order
            if pre_filter_counts[lid] >= 1 and not forms_by_lang[lid]
        ]
        if emptied_varieties:
            raise ValueError(
                "Excluding flagged loans emptied variety(ies) that had forms before filtering: "
                f"{emptied_varieties!r}; refusing to emit a WorkbenchPayload whose lexicons "
                "disagree with newick leaves and historical_form_bindings."
            )

    lexicons: list[dict[str, Any]] = []
    for lang_id in leaf_order:
        lang_forms = forms_by_lang[lang_id]
        if not lang_forms:
            continue
        lexicons.append(
            {
                "variety_id": f"{family_id}:{lang_id}",
                "name": lang_id,
                "forms": lang_forms,
                "dataset_id": family_id,
                "source_language_id": lang_id,
                "source_glottocode": None,
                "tree_glottocode": None,
                "compatibility_rule_ids": [],
                "family": family_id,
                "is_historical": False,
            }
        )

    if len(lexicons) < 2:
        raise ValueError(
            f"WorkbenchPayload requires at least 2 populated leaf lexicons, got {len(lexicons)}"
        )

    concepts: list[dict[str, Any]] = [
        {
            "concept_id": f"{family_id}:{cid}",
            "gloss": param_glosses.get(cid, cid),
            "concepticon_id": None,
            "aliases": [],
            "semantic_field": None,
        }
        for cid in sorted(concept_ids_set)
    ]

    # Resolve dataset-scoped Newick matching write_workbench_payload semantics:
    # in non-blind mode, prefer T02 (effective branch lengths) from cldf/trees.csv if present.
    t02_newick: str | None = None
    t01_newick: str | None = None
    try:
        tree_table = dataset["trees.csv"]
    except KeyError:
        tree_table = None
    if tree_table is not None:
        for row in tree_table:
            tid = str(row.get("ID") or "").strip()
            nwk_str = str(row.get("Newick") or "").strip()
            if not nwk_str:
                continue
            if tid == "T02":
                t02_newick = nwk_str
            elif tid == "T01" or t01_newick is None:
                t01_newick = nwk_str

    scoped_tree_path = root_path / "tree_dataset_scoped.nwk"
    bare_tree_path = root_path / "tree.nwk"
    if not is_blind and t02_newick is not None:
        parsed_trees = newick.loads(t02_newick)
        if len(parsed_trees) != 1:
            raise ValueError(f"Expected 1 Newick tree in cldf/trees.csv T02, got {len(parsed_trees)}")
        parsed_tree = parsed_trees[0]
        scoped_newick = _serialize_scoped_newick(parsed_tree, family_id) + ";"
    elif scoped_tree_path.is_file():
        scoped_newick = scoped_tree_path.read_text(encoding="utf-8").strip()
        parsed_trees = newick.loads(scoped_newick)
        if len(parsed_trees) != 1:
            raise ValueError(
                f"Expected 1 Newick tree in {scoped_tree_path}, got {len(parsed_trees)}"
            )
        parsed_tree = parsed_trees[0]
    elif bare_tree_path.is_file():
        bare_text = bare_tree_path.read_text(encoding="utf-8").strip()
        parsed_trees = newick.loads(bare_text)
        if len(parsed_trees) != 1:
            raise ValueError(f"Expected 1 Newick tree in {bare_tree_path}, got {len(parsed_trees)}")
        parsed_tree = parsed_trees[0]
        scoped_newick = _serialize_scoped_newick(parsed_tree, family_id) + ";"
    elif t01_newick is not None:
        parsed_trees = newick.loads(t01_newick)
        if len(parsed_trees) != 1:
            raise ValueError(f"Expected 1 Newick tree in cldf/trees.csv T01, got {len(parsed_trees)}")
        parsed_tree = parsed_trees[0]
        scoped_newick = _serialize_scoped_newick(parsed_tree, family_id) + ";"
    else:
        raise FileNotFoundError(
            f"Bundle at {root_path} has neither tree_dataset_scoped.nwk, tree.nwk, nor cldf/trees.csv"
        )

    internal_node_ids = _extract_internal_node_ids_preorder(parsed_tree, family_id)
    raw_to_blind_cog: dict[str, str] | None = None
    if is_blind and proto_lexicons is not None and proto_lexicons.blind_cognateset_map:
        raw_to_blind_cog = {
            raw: blind for blind, raw in proto_lexicons.blind_cognateset_map.items()
        }

    historical_bindings, num_validated, num_underdetermined = (
        _build_historical_form_bindings(
            family_id=family_id,
            internal_node_ids=internal_node_ids,
            proto_lexicons=proto_lexicons if include_targets else None,
            regime=regime,
            view=view,
            k_max=k_max,
            raw_to_blind_cog=raw_to_blind_cog,
        )
    )

    payload: dict[str, Any] = {
        "lexicons": lexicons,
        "concepts": concepts,
        "newick": scoped_newick,
        "historical_form_bindings": historical_bindings,
        "tree_method": "neighbor",
        "random_seed": random_seed,
    }

    if output_path is None:
        payload_path = root_path / "workbench" / f"{family_id}.payload.json"
    else:
        payload_path = Path(output_path)
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_text(
        _serialize_payload_json(payload, compact=compact),
        encoding="utf-8",
    )

    num_leaf_forms = sum(len(lex["forms"]) for lex in lexicons)
    return WorkbenchPayloadResult(
        payload_path=payload_path,
        family_id=family_id,
        regime=regime,
        view=view,
        num_lexicons=len(lexicons),
        num_concepts=len(concepts),
        num_leaf_forms=num_leaf_forms,
        num_historical_bindings=len(historical_bindings),
        num_validated_forms=num_validated,
        num_underdetermined_forms=num_underdetermined,
    )


__all__ = [
    "WorkbenchPayloadResult",
    "build_workbench_payload_dict",
    "export_workbench_from_bundle",
    "write_workbench_payload",
]
