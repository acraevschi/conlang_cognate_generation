"""Versioned sidecar bundle writer (`truth/`, oracle, phoneme classes, JSON schemas, manifest)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from conlang_cognate_generation import __version__
from conlang_cognate_generation.export.cldf_writer import (
    BlindSolverCLDFExportResult,
    CLDFExportResult,
    compute_cldf_dataset_sha256,
)
from conlang_cognate_generation.phonology.syllable import (
    StressSystem,
    all_stressed_syllable_indices,
    all_stressed_vowel_indices,
    primary_stressed_syllable_index,
    primary_stressed_vowel_index,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import GoldEvidenceKind, SynthPhyloModel
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    DerivationTracesTruthFile,
    EventsTruthFile,
    GenerationManifest,
    IdentifiabilityOracleFile,
    MorphemeSliceTruth,
    ParadigmTableTruth,
    PhonemeClassFile,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    RuleExtensionsTruthFile,
    TypologyTailEventsTruthFile,
    ViewValidityRecord,
    export_json_schemas,
)
from conlang_cognate_generation.schemas.word_state import WordForm

TRUTH_FILENAMES: tuple[str, ...] = (
    "proto_lexicons.json",
    "branch_rules.json",
    "events.json",
    "derivation_traces.json",
    "paradigms.json",
    "rule_extensions.json",
    "typology_tail_events.json",
)


@dataclass(frozen=True)
class SidecarExportResult:
    """Paths and validated manifest produced by :func:`write_sidecar_bundle`."""

    bundle_root: Path
    manifest_path: Path
    manifest: GenerationManifest
    truth_dir: Path
    truth_files: dict[str, Path]
    oracle_path: Path | None
    phoneme_classes_path: Path | None
    schema_files: dict[str, Path]


def _write_model_json(path: Path, model: SynthPhyloModel, *, compact: bool = False) -> Path:
    """Write a deterministic sorted-key UTF-8 JSON file for a Pydantic model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = model.model_dump(mode="json")
    if compact:
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    else:
        serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(serialized + "\n", encoding="utf-8")
    return path


def detect_git_sha(search_dir: Path | str | None = None) -> str | None:
    """Return the current 40-char git HEAD SHA if inside a git repository, else ``None``."""
    cwd = Path(search_dir) if search_dir is not None else Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if sha else None


def build_proto_form_truth(
    form: WordForm,
    *,
    validity_by_view: Sequence[ViewValidityRecord] = (),
    gold_evidence_kind: GoldEvidenceKind = GoldEvidenceKind.SYNTHETIC,
    stress_system: str | StressSystem | None = None,
) -> ProtoFormTruth:
    """Convert an internal-node ``WordForm`` into a validated ``ProtoFormTruth``.

    Computes tone-inclusive 1-based inclusive ``MorphemeSliceTruth`` entries from
    ``form.compute_morpheme_slices()`` (Patch P2e).
    """
    tokens = form.serialize_tokens()
    morph_by_id = {m.morph_id: m for m in form.morphs}
    slices = tuple(
        MorphemeSliceTruth(
            morph_id=morph_id,
            etymon_id=morph_by_id[morph_id].etymon_id,
            role=morph_by_id[morph_id].role,
            start_index=start,
            end_index=end,
            tokens=slice_tokens,
        )
        for morph_id, start, end, slice_tokens in form.compute_morpheme_slices()
    )
    return ProtoFormTruth(
        form_id=form.form_id,
        node_id=form.variety_id,
        concept_id=form.concept_id,
        cell_id=form.cell_id,
        tokens=tokens,
        morpheme_slices=slices,
        etymon_id=form.etymon_id,
        gold_evidence_kind=gold_evidence_kind,
        validity_by_view=tuple(validity_by_view),
        stressed_syllable_index=primary_stressed_syllable_index(
            form, stress_system=stress_system
        ),
        stressed_vowel_index=primary_stressed_vowel_index(
            form, stress_system=stress_system
        ),
        stressed_syllable_indices=all_stressed_syllable_indices(form),
        stressed_vowel_indices=all_stressed_vowel_indices(form),
    )


def write_sidecar_bundle(
    bundle_root: Path | str,
    *,
    config: SimulationConfig,
    cldf_result: CLDFExportResult,
    proto_lexicons: ProtoLexiconTruthFile,
    branch_rules: BranchRulesTruthFile,
    events: EventsTruthFile,
    derivation_traces: DerivationTracesTruthFile,
    paradigms: ParadigmTableTruth,
    rule_extensions: RuleExtensionsTruthFile | None = None,
    typology_tail_events: TypologyTailEventsTruthFile | None = None,
    oracle: IdentifiabilityOracleFile | None = None,
    phoneme_classes: PhonemeClassFile | None = None,
    has_workbench_payload: bool = False,
    export_schemas: bool = False,
    blind_mode: bool = True,
    include_config_snapshot: bool = False,
    created_utc: str | None = None,
    git_sha: str | None = None,
    auto_detect_git_sha: bool = True,
    prior_table_sha256: Mapping[str, str] | None = None,
    held_out_datasets: Sequence[str] | None = None,
    compact: bool = False,
) -> SidecarExportResult:
    """Write ``truth/``, oracle, phoneme classes, optional JSON schemas, and ``generation_manifest.json``."""
    root_path = Path(bundle_root)
    root_path.mkdir(parents=True, exist_ok=True)

    # Verify family_id coherence across truth artifacts.
    for label, artifact in (
        ("proto_lexicons", proto_lexicons),
        ("branch_rules", branch_rules),
        ("events", events),
        ("derivation_traces", derivation_traces),
        ("paradigms", paradigms),
    ):
        if artifact.family_id != config.family_id:
            raise ValueError(
                f"{label}.family_id ({artifact.family_id!r}) != config.family_id ({config.family_id!r})"
            )
    if oracle is not None and oracle.family_id != config.family_id:
        raise ValueError(
            f"oracle.family_id ({oracle.family_id!r}) != config.family_id ({config.family_id!r})"
        )
    if phoneme_classes is not None and phoneme_classes.family_id not in (None, config.family_id):
        raise ValueError(
            f"phoneme_classes.family_id ({phoneme_classes.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )

    # 1. Write truth/*.json (populating blind ID reverse maps & leaf stress transcription map)
    proto_lexicons_to_write = proto_lexicons
    if (
        cldf_result.blind_cognateset_map
        or cldf_result.blind_form_id_map
        or cldf_result.blind_leaf_id_map
        or cldf_result.leaf_stress_transcribed
    ):
        proto_updates: dict[str, object] = {}
        if not proto_lexicons.blind_cognateset_map and cldf_result.blind_cognateset_map:
            proto_updates["blind_cognateset_map"] = dict(cldf_result.blind_cognateset_map)
        if not proto_lexicons.blind_form_id_map and cldf_result.blind_form_id_map:
            proto_updates["blind_form_id_map"] = dict(cldf_result.blind_form_id_map)
        if not proto_lexicons.blind_leaf_id_map and cldf_result.blind_leaf_id_map:
            proto_updates["blind_leaf_id_map"] = dict(cldf_result.blind_leaf_id_map)
        if not proto_lexicons.leaf_stress_transcribed and cldf_result.leaf_stress_transcribed:
            proto_updates["leaf_stress_transcribed"] = dict(cldf_result.leaf_stress_transcribed)
        if proto_updates:
            proto_lexicons_to_write = ProtoLexiconTruthFile.model_validate(
                {**proto_lexicons.model_dump(mode="python"), **proto_updates}
            )

    resolved_rule_extensions = (
        rule_extensions
        if rule_extensions is not None
        else RuleExtensionsTruthFile(
            family_id=config.family_id,
            dataset_id=config.family_id,
            rule_extensions=(),
        )
    )
    if resolved_rule_extensions.family_id != config.family_id:
        raise ValueError(
            f"rule_extensions.family_id ({resolved_rule_extensions.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )

    truth_dir = root_path / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    resolved_tail_events = (
        typology_tail_events
        if typology_tail_events is not None
        else TypologyTailEventsTruthFile(
            family_id=config.family_id,
            dataset_id=config.family_id,
            events=(),
        )
    )
    if resolved_tail_events.family_id != config.family_id:
        raise ValueError(
            f"typology_tail_events.family_id ({resolved_tail_events.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )
    truth_models: dict[str, SynthPhyloModel] = {
        "proto_lexicons.json": proto_lexicons_to_write,
        "branch_rules.json": branch_rules,
        "events.json": events,
        "derivation_traces.json": derivation_traces,
        "paradigms.json": paradigms,
        "rule_extensions.json": resolved_rule_extensions,
        "typology_tail_events.json": resolved_tail_events,
    }
    truth_files: dict[str, Path] = {}
    for filename, model in truth_models.items():
        truth_files[filename] = _write_model_json(
            truth_dir / filename, model, compact=compact
        )

    # 2. Write identifiability_oracle.json (if supplied)
    oracle_path: Path | None = None
    if oracle is not None:
        oracle_path = _write_model_json(
            root_path / "identifiability_oracle.json", oracle, compact=compact
        )

    # 3. Write phoneme_classes.json (if supplied)
    phoneme_classes_path: Path | None = None
    if phoneme_classes is not None:
        # Validate resolution before writing.
        phoneme_classes.resolved_classes()
        phoneme_classes_path = _write_model_json(
            root_path / "phoneme_classes.json", phoneme_classes, compact=compact
        )

    # 4. Optional JSON Schema export
    schema_files: dict[str, Path] = {}
    if export_schemas:
        schema_files = export_json_schemas(root_path / "schemas")

    # 5. Gather prior hashes, held-out datasets, git SHA, and deterministic dataset_sha256.
    if prior_table_sha256 is None or held_out_datasets is None:
        bundled = load_bundled_priors(verify_sha256=True)
        resolved_prior_hashes = (
            dict(bundled.manifest.prior_table_sha256)
            if prior_table_sha256 is None
            else dict(prior_table_sha256)
        )
        resolved_held_out = (
            tuple(bundled.manifest.held_out_datasets)
            if held_out_datasets is None
            else tuple(held_out_datasets)
        )
    else:
        resolved_prior_hashes = dict(prior_table_sha256)
        resolved_held_out = tuple(held_out_datasets)

    resolved_git_sha = git_sha
    if resolved_git_sha is None and auto_detect_git_sha:
        resolved_git_sha = detect_git_sha()

    resolved_created_utc = (
        created_utc
        if created_utc is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    dataset_sha = compute_cldf_dataset_sha256(cldf_result.cldf_dir)

    effective_blind_mode = (
        bool(blind_mode)
        and bool(cldf_result.blind_mode)
        and not bool(include_config_snapshot)
    )
    manifest = GenerationManifest(
        generator_version=__version__,
        git_sha=resolved_git_sha,
        family_id=config.family_id,
        dataset_id=config.family_id,
        created_utc=resolved_created_utc,
        seed=config.seed,
        preset=config.preset,
        prior_table_sha256=resolved_prior_hashes,
        held_out_datasets=resolved_held_out,
        cldf_files=cldf_result.cldf_files,
        has_paradigms_table=cldf_result.has_paradigms_table,
        has_phoneme_classes=phoneme_classes_path is not None,
        has_workbench_payload=bool(has_workbench_payload),
        truth_dir="truth",
        oracle_file="identifiability_oracle.json" if oracle_path is not None else None,
        num_leaves=cldf_result.num_languages,
        num_concepts=cldf_result.num_concepts,
        num_forms=cldf_result.num_forms,
        blind_mode=effective_blind_mode,
        dataset_sha256=dataset_sha,
        bundle_sha256=dataset_sha,
        config_snapshot=config if include_config_snapshot else None,
    )
    manifest_path = _write_model_json(
        root_path / "generation_manifest.json", manifest, compact=compact
    )

    return SidecarExportResult(
        bundle_root=root_path,
        manifest_path=manifest_path,
        manifest=manifest,
        truth_dir=truth_dir,
        truth_files=truth_files,
        oracle_path=oracle_path,
        phoneme_classes_path=phoneme_classes_path,
        schema_files=schema_files,
    )


def write_blind_truth_sidecars(
    bundle_root: Path | str,
    *,
    config: SimulationConfig,
    blind_cldf_result: BlindSolverCLDFExportResult,
    proto_lexicons: ProtoLexiconTruthFile,
    branch_rules: BranchRulesTruthFile,
    events: EventsTruthFile,
    derivation_traces: DerivationTracesTruthFile,
    paradigms: ParadigmTableTruth,
    rule_extensions: RuleExtensionsTruthFile | None = None,
    typology_tail_events: TypologyTailEventsTruthFile | None = None,
    oracle: IdentifiabilityOracleFile | None = None,
    full_phoneme_classes: PhonemeClassFile | None = None,
    include_config_snapshot: bool = False,
    created_utc: str | None = None,
    git_sha: str | None = None,
    auto_detect_git_sha: bool = True,
    prior_table_sha256: Mapping[str, str] | None = None,
    held_out_datasets: Sequence[str] | None = None,
    compact: bool = False,
) -> SidecarExportResult:
    """Write ALL held-out ground-truth files strictly inside ``<bundle_root>/truth/``.

    Never writes any truth, manifest, tree, or oracle file into ``<bundle_root>/`` root
    or ``<bundle_root>/solver_input/``.
    """
    root_path = Path(bundle_root)
    truth_dir = root_path / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)

    for label, artifact in (
        ("proto_lexicons", proto_lexicons),
        ("branch_rules", branch_rules),
        ("events", events),
        ("derivation_traces", derivation_traces),
        ("paradigms", paradigms),
    ):
        if artifact.family_id != config.family_id:
            raise ValueError(
                f"{label}.family_id ({artifact.family_id!r}) != config.family_id ({config.family_id!r})"
            )
    if oracle is not None and oracle.family_id != config.family_id:
        raise ValueError(
            f"oracle.family_id ({oracle.family_id!r}) != config.family_id ({config.family_id!r})"
        )
    if full_phoneme_classes is not None and full_phoneme_classes.family_id not in (
        None,
        config.family_id,
    ):
        raise ValueError(
            f"full_phoneme_classes.family_id ({full_phoneme_classes.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )

    proto_updates: dict[str, object] = {}
    if blind_cldf_result.blind_leaf_id_map:
        proto_updates["blind_leaf_id_map"] = dict(blind_cldf_result.blind_leaf_id_map)
    if blind_cldf_result.blind_cognateset_map:
        proto_updates["blind_cognateset_map"] = dict(blind_cldf_result.blind_cognateset_map)
    if blind_cldf_result.blind_form_id_map:
        proto_updates["blind_form_id_map"] = dict(blind_cldf_result.blind_form_id_map)
    if not proto_lexicons.leaf_stress_transcribed and blind_cldf_result.leaf_stress_transcribed:
        proto_updates["leaf_stress_transcribed"] = dict(blind_cldf_result.leaf_stress_transcribed)
    proto_lexicons_to_write = (
        ProtoLexiconTruthFile.model_validate(
            {**proto_lexicons.model_dump(mode="python"), **proto_updates}
        )
        if proto_updates
        else proto_lexicons
    )

    resolved_rule_extensions = (
        rule_extensions
        if rule_extensions is not None
        else RuleExtensionsTruthFile(
            family_id=config.family_id,
            dataset_id=config.family_id,
            rule_extensions=(),
        )
    )
    if resolved_rule_extensions.family_id != config.family_id:
        raise ValueError(
            f"rule_extensions.family_id ({resolved_rule_extensions.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )

    resolved_tail_events_b = (
        typology_tail_events
        if typology_tail_events is not None
        else TypologyTailEventsTruthFile(
            family_id=config.family_id,
            dataset_id=config.family_id,
            events=(),
        )
    )
    if resolved_tail_events_b.family_id != config.family_id:
        raise ValueError(
            f"typology_tail_events.family_id ({resolved_tail_events_b.family_id!r}) != "
            f"config.family_id ({config.family_id!r})"
        )

    truth_models: dict[str, SynthPhyloModel] = {
        "proto_lexicons.json": proto_lexicons_to_write,
        "branch_rules.json": branch_rules,
        "events.json": events,
        "derivation_traces.json": derivation_traces,
        "paradigms.json": paradigms,
        "rule_extensions.json": resolved_rule_extensions,
        "typology_tail_events.json": resolved_tail_events_b,
    }
    truth_files: dict[str, Path] = {}
    for filename, model in truth_models.items():
        truth_files[filename] = _write_model_json(
            truth_dir / filename, model, compact=compact
        )

    oracle_path: Path | None = None
    if oracle is not None:
        oracle_path = _write_model_json(
            truth_dir / "identifiability_oracle.json", oracle, compact=compact
        )

    full_pc_path: Path | None = None
    if full_phoneme_classes is not None:
        full_phoneme_classes.resolved_classes()
        full_pc_path = _write_model_json(
            truth_dir / "full_phoneme_classes.json", full_phoneme_classes, compact=compact
        )

    if prior_table_sha256 is None or held_out_datasets is None:
        bundled = load_bundled_priors(verify_sha256=True)
        resolved_prior_hashes = (
            dict(bundled.manifest.prior_table_sha256)
            if prior_table_sha256 is None
            else dict(prior_table_sha256)
        )
        resolved_held_out = (
            tuple(bundled.manifest.held_out_datasets)
            if held_out_datasets is None
            else tuple(held_out_datasets)
        )
    else:
        resolved_prior_hashes = dict(prior_table_sha256)
        resolved_held_out = tuple(held_out_datasets)

    resolved_git_sha = git_sha
    if resolved_git_sha is None and auto_detect_git_sha:
        resolved_git_sha = detect_git_sha()

    resolved_created_utc = (
        created_utc
        if created_utc is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    manifest = GenerationManifest(
        generator_version=__version__,
        git_sha=resolved_git_sha,
        family_id=config.family_id,
        dataset_id=config.family_id,
        created_utc=resolved_created_utc,
        seed=config.seed,
        preset=config.preset,
        prior_table_sha256=resolved_prior_hashes,
        held_out_datasets=resolved_held_out,
        cldf_files=blind_cldf_result.cldf_files,
        has_paradigms_table=blind_cldf_result.has_paradigms_table,
        has_phoneme_classes=full_pc_path is not None,
        has_workbench_payload=False,
        truth_dir="truth",
        oracle_file="identifiability_oracle.json" if oracle_path is not None else None,
        num_leaves=blind_cldf_result.num_languages,
        num_concepts=blind_cldf_result.num_concepts,
        num_forms=blind_cldf_result.num_forms,
        blind_mode=not bool(include_config_snapshot),
        dataset_sha256=blind_cldf_result.dataset_sha256,
        bundle_sha256=blind_cldf_result.dataset_sha256,
        config_snapshot=config if include_config_snapshot else None,
    )
    manifest_path = _write_model_json(
        truth_dir / "generation_manifest.json", manifest, compact=compact
    )

    return SidecarExportResult(
        bundle_root=root_path,
        manifest_path=manifest_path,
        manifest=manifest,
        truth_dir=truth_dir,
        truth_files=truth_files,
        oracle_path=oracle_path,
        phoneme_classes_path=full_pc_path,
        schema_files={},
    )


__all__ = [
    "TRUTH_FILENAMES",
    "SidecarExportResult",
    "build_proto_form_truth",
    "detect_git_sha",
    "write_blind_truth_sidecars",
    "write_sidecar_bundle",
]
