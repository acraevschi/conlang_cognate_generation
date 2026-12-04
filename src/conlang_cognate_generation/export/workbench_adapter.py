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
from pathlib import Path
from typing import Any
import unicodedata

from conlang_cognate_generation.export.cldf_writer import (
    BlindExportMaps,
    _sanitize_cldf_id,
    build_blind_export_maps,
    resolve_cognate_assignment,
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
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    ViewValidityRecord,
)
from conlang_cognate_generation.schemas.word_state import WordForm
from conlang_cognate_generation.tree.phylo import SimulatedPhylogeny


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
    for rec in proto_form.validity_by_view:
        if rec.regime is regime and rec.view is view:
            return rec
    return None


def _map_proto_etymon_id(
    raw_etymon_id: str,
    cognateset_map: Mapping[str, str] | None,
) -> str:
    sanitized = _sanitize_cldf_id(raw_etymon_id)
    if cognateset_map is None:
        return sanitized
    return cognateset_map[sanitized]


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
        runs = _non_boundary_runs(validated_tokens)
        if len(runs) == len(proto_form.morpheme_slices):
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
                        doubt=None,
                        source_reference="truth/proto_lexicons.json",
                    )
                )
        elif runs:
            all_non_boundary = [idx for run in runs for idx in run]
            src_mid = f"PROTO_{raw_form_id}_01"
            memberships.append(
                _make_membership_dict(
                    family_id=family_id,
                    membership_id=f"{family_id}:proto-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=_map_proto_etymon_id(proto_form.etymon_id, cognateset_map),
                    segment_indices=all_non_boundary,
                    source_row=source_row,
                    doubt=None,
                    source_reference="truth/proto_lexicons.json",
                )
            )
        else:
            cognate_set_id = f"{family_id}:{_map_proto_etymon_id(proto_form.etymon_id, cognateset_map)}"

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
    adapter_regime: EvaluationRegime | None = None,
    adapter_view: EvaluationView | None = None,
    branch_lengths: Mapping[str, float] | None = None,
    blind_maps: BlindExportMaps | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Build a strict ``WorkbenchPayload``-compatible JSON dict without importing downstream code.

    Returns ``(payload_dict, num_validated_forms, num_underdetermined_forms)``.
    """
    family_id = config.family_id
    regime = adapter_regime or config.oracle.default_adapter_regime
    view = adapter_view or config.oracle.default_adapter_view
    k_max = int(config.oracle.k_max_alternatives)
    use_debug_glosses = (
        config.lexicon.debug_glosses if debug_glosses is None else bool(debug_glosses)
    )
    effective_blind_mode = bool(blind_mode) and not use_debug_glosses

    leaf_id_set = set(phylogeny.leaf_ids)
    internal_id_set = set(phylogeny.internal_node_ids)

    sorted_forms = sorted(
        leaf_forms,
        key=lambda f: (f.variety_id, f.concept_id, f.form_id),
    )
    if not sorted_forms:
        raise ValueError("leaf_forms must contain at least one observed leaf WordForm")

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

    forms_by_lang: dict[str, list[dict[str, Any]]] = {lid: [] for lid in phylogeny.leaf_ids}
    concept_ids_set: set[str] = set()

    cog_row_num = 2
    for form_row_num, form in enumerate(sorted_forms, start=2):
        if form.variety_id not in leaf_id_set:
            raise ValueError(
                f"Leaf form {form.form_id!r} references non-leaf variety_id {form.variety_id!r}"
            )
        tokens = tuple(validate_cldf_segment_token(tok) for tok in form.serialize_tokens())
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

    # Build HistoricalFormBinding entries grouped by (node_id, TargetValidity).
    historical_bindings: list[dict[str, Any]] = []
    num_validated_forms = 0
    num_underdetermined_forms = 0

    if proto_lexicons is not None and proto_lexicons.proto_forms:
        grouped: dict[tuple[str, TargetValidity], list[tuple[ProtoFormTruth, ViewValidityRecord | None]]] = {}
        for proto_form in sorted(
            proto_lexicons.proto_forms,
            key=lambda pf: (pf.node_id, pf.concept_id, pf.form_id),
        ):
            if proto_form.node_id not in internal_id_set:
                raise ValueError(
                    f"ProtoFormTruth {proto_form.form_id!r} references node_id={proto_form.node_id!r}, "
                    f"which is not an internal node in phylogeny.internal_node_ids {phylogeny.internal_node_ids}"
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
        for raw_node_id in phylogeny.internal_node_ids:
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
                        # Deduplicate true form + up to K_max tie alternatives.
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

    payload: dict[str, Any] = {
        "lexicons": lexicons,
        "concepts": concepts,
        "newick": scoped_newick,
        "historical_form_bindings": historical_bindings,
        "tree_method": "neighbor",
        "random_seed": int(config.seed),
    }
    return payload, num_validated_forms, num_underdetermined_forms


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
    adapter_regime: EvaluationRegime | None = None,
    adapter_view: EvaluationView | None = None,
    branch_lengths: Mapping[str, float] | None = None,
    blind_maps: BlindExportMaps | None = None,
) -> WorkbenchPayloadResult:
    """Write ``<bundle_root>/workbench/<family_id>.payload.json`` with zero downstream imports."""
    regime = adapter_regime or config.oracle.default_adapter_regime
    view = adapter_view or config.oracle.default_adapter_view

    payload, num_validated, num_underdetermined = build_workbench_payload_dict(
        config=config,
        phylogeny=phylogeny,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_lexicons,
        concept_glosses=concept_glosses,
        cognate_overrides=cognate_overrides,
        blind_mode=blind_mode,
        debug_glosses=debug_glosses,
        adapter_regime=regime,
        adapter_view=view,
        branch_lengths=branch_lengths,
        blind_maps=blind_maps,
    )

    root_path = Path(bundle_root)
    wb_dir = root_path / "workbench"
    wb_dir.mkdir(parents=True, exist_ok=True)
    payload_path = wb_dir / f"{config.family_id}.payload.json"
    payload_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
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


__all__ = [
    "WorkbenchPayloadResult",
    "build_workbench_payload_dict",
    "write_workbench_payload",
]
