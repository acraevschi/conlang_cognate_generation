"""Typed, SHA-256-verified, cached loader for SynthPhylo's bundled empirical priors."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
import hashlib
from importlib import resources
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.phonology.features import (
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
)
from conlang_cognate_generation.schemas.common import (
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PartOfSpeech,
    PosFloat,
    PosInt,
    RuleFamily,
    SynthPhyloModel,
    UnitFloat,
)

PRIOR_TABLE_FILENAMES: tuple[str, ...] = (
    "diachronica_priors.json",
    "inventory_priors.json",
    "phonotactic_priors.json",
    "concept_priors.json",
    "tonogenesis_priors.json",
)


class PriorFileDigest(SynthPhyloModel):
    """SHA-256 digest and byte size of one bundled prior JSON table."""

    sha256: NonEmptyStr
    bytes: PosInt


class PriorsManifest(SynthPhyloModel):
    """Manifest describing bundled empirical priors, holdouts, and SHA-256 digests."""

    schema_version: NonEmptyStr
    priors_license: NonEmptyStr
    held_out_datasets: tuple[NonEmptyStr, ...]
    held_out_diachronica_clades: tuple[NonEmptyStr, ...]
    sources: dict[NonEmptyStr, Any]
    total_bundle_bytes: PosInt
    bundle_sha256: NonEmptyStr
    prior_table_sha256: dict[NonEmptyStr, NonEmptyStr]
    files: dict[NonEmptyStr, PriorFileDigest]


class DirichletRuleFamilyPriors(SynthPhyloModel):
    """Fitted Dirichlet-Multinomial concentration vector over the 8 RuleFamily categories."""

    fit_method: NonEmptyStr
    macro_families_used: tuple[NonEmptyStr, ...]
    alpha_0: dict[RuleFamily, PosFloat]
    alpha_sum: PosFloat
    mean_probs: dict[RuleFamily, UnitFloat]
    empirical_rule_family_counts: dict[RuleFamily, NonNegInt]
    empirical_rule_family_probs: dict[RuleFamily, UnitFloat]


class SegmentExposureEntry(SynthPhyloModel):
    """Bound ancestor inventory exposure vs. realized sound-change counts per BIPA segment."""

    exposed_cascades: NonNegInt
    changed_cascades: NonNegInt
    changed_in_bound_inv: NonNegInt
    exposure_ratio: NonNegFloat | None = None
    anomaly_changed_gt_exposed: bool
    smoothed_mutability: UnitFloat

    @model_validator(mode="after")
    def _validate_exposure_invariant(self) -> SegmentExposureEntry:
        if self.changed_cascades > self.exposed_cascades:
            raise ValueError(
                f"SegmentExposureEntry changed_cascades ({self.changed_cascades}) "
                f"exceeds exposed_cascades ({self.exposed_cascades})"
            )
        if self.changed_in_bound_inv > self.exposed_cascades:
            raise ValueError(
                f"SegmentExposureEntry changed_in_bound_inv ({self.changed_in_bound_inv}) "
                f"exceeds exposed_cascades ({self.exposed_cascades})"
            )
        if self.exposure_ratio is not None and self.exposure_ratio > 1.0 + 1e-6:
            raise ValueError(
                f"SegmentExposureEntry exposure_ratio ({self.exposure_ratio}) exceeds 1.0"
            )
        return self


class SegmentTransitionEntry(SynthPhyloModel):
    """Smoothed and exposure-normalized transition statistics for ``from_bipa -> to_bipa``."""

    raw_count: PosFloat
    smoothed_prob: UnitFloat
    exposure_normalized_weight: NonNegFloat


class NaturalClassTransitionEntry(SynthPhyloModel):
    """Compiled cover-symbol or parallel-series natural-class sound-change transition."""

    rule_family: RuleFamily
    source_class_id: NonEmptyStr
    operation: Literal["substitute", "delete"]
    feature_delta: dict[NonEmptyStr, Literal["+", "-", "0"]] = Field(default_factory=dict)
    sample_pairs: tuple[tuple[NonEmptyStr, NonEmptyStr], ...] = ()
    conditioning_type: NonEmptyStr = "unconditioned"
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
    left_class_id: NonEmptyStr | None = None
    right_class_id: NonEmptyStr | None = None
    raw_count: PosFloat
    weight: PosFloat

    @field_validator("source_class_id", "left_class_id", "right_class_id", mode="after")
    @classmethod
    def _validate_class_id(cls, value: str | None) -> str | None:
        if value is not None and value not in STANDARD_NATURAL_CLASSES:
            raise ValueError(
                f"Unknown natural class {value!r}; expected a key in STANDARD_NATURAL_CLASSES"
            )
        return value

    @field_validator("feature_delta", mode="after")
    @classmethod
    def _validate_feature_delta(
        cls, value: dict[str, Literal["+", "-", "0"]]
    ) -> dict[str, Literal["+", "-", "0"]]:
        unknown = set(value) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown feature key(s) in NaturalClassTransitionEntry: {sorted(unknown)}")
        return value

    @model_validator(mode="after")
    def _validate_operation_feature_delta(self) -> NaturalClassTransitionEntry:
        if self.operation == "substitute" and not self.feature_delta:
            raise ValueError(
                "NaturalClassTransitionEntry with operation='substitute' requires non-empty feature_delta"
            )
        if self.operation == "delete" and self.feature_delta:
            raise ValueError(
                "NaturalClassTransitionEntry with operation='delete' requires empty feature_delta"
            )
        return self


class DiachronicaPriors(SynthPhyloModel):
    """Compiled empirical diachronic priors from Index Diachronica."""

    schema_version: NonEmptyStr
    source: NonEmptyStr
    counts: dict[NonEmptyStr, NonNegInt]
    dirichlet_rule_family: DirichletRuleFamilyPriors
    cascade_step_transition_matrix: dict[NonEmptyStr, Any]
    conditioning_kind_probs: dict[NonEmptyStr, UnitFloat]
    conditioning_kind_by_family: dict[NonEmptyStr, dict[NonEmptyStr, UnitFloat]]
    prose_side_condition_probs: dict[NonEmptyStr, UnitFloat]
    conditioning_template_probs: dict[NonEmptyStr, UnitFloat]
    conditioning_template_by_family: dict[NonEmptyStr, dict[NonEmptyStr, UnitFloat]]
    segment_exposure: dict[NonEmptyStr, SegmentExposureEntry]
    exposure_anomalies: tuple[dict[NonEmptyStr, Any], ...]
    segment_transitions: dict[NonEmptyStr, dict[NonEmptyStr, SegmentTransitionEntry]]
    natural_class_transitions: tuple[NaturalClassTransitionEntry, ...] = ()
    deletion_segments: dict[NonEmptyStr, dict[NonEmptyStr, NonNegFloat]]
    epenthesis_segments: dict[NonEmptyStr, dict[NonEmptyStr, NonNegFloat]]


class InventoryQuantiles(SynthPhyloModel):
    """Summary quantiles for phonological inventory sizes."""

    n: PosInt
    mean: NonNegFloat
    sd: NonNegFloat
    min: NonNegFloat
    p10: NonNegFloat
    p25: NonNegFloat
    p50: NonNegFloat
    p75: NonNegFloat
    p90: NonNegFloat
    max: NonNegFloat


class InventoryAnchor(SynthPhyloModel):
    """Canonical BIPA segment prevalence in BDPROTO or PHOIBLE inventories."""

    inventory_count: PosInt
    rate: UnitFloat


class InventorySourcePriors(SynthPhyloModel):
    """Compiled empirical inventory priors for one typological database."""

    inventory_count: PosInt
    total_size: InventoryQuantiles
    consonant_count: InventoryQuantiles
    vowel_count: InventoryQuantiles
    tone_count: InventoryQuantiles
    cv_ratio: InventoryQuantiles | None = None
    series_prevalence: dict[NonEmptyStr, dict[NonEmptyStr, NonNegFloat]]
    core_consonant_anchors: dict[NonEmptyStr, InventoryAnchor]
    core_vowel_anchors: dict[NonEmptyStr, InventoryAnchor]


class InventoryPriors(SynthPhyloModel):
    """BDPROTO + PHOIBLE 2.0 inventory size, series prevalence, and canonical BIPA anchors."""

    schema_version: NonEmptyStr
    sources: tuple[NonEmptyStr, ...]
    bdproto: InventorySourcePriors
    phoible: InventorySourcePriors
    blended_anchor_weights: dict[NonEmptyStr, dict[NonEmptyStr, UnitFloat]]


class CvTemplateWeight(SynthPhyloModel):
    """CV skeleton template and its empirical probability."""

    skeleton: NonEmptyStr
    prob: UnitFloat


class PhonotacticPriors(SynthPhyloModel):
    """Compiled Lexibank phonotactic, syllable, length, and synonymy priors."""

    schema_version: NonEmptyStr
    source: NonEmptyStr
    dataset_count: PosInt
    clean_segmented_forms: PosInt
    tone_form_rate: UnitFloat
    polymorphemic_form_rate: UnitFloat
    synonymy_rate: UnitFloat
    split_cognate_rate: UnitFloat
    cross_concept_cognate_rate: UnitFloat
    forms_per_cell_probs: dict[NonEmptyStr, UnitFloat]
    word_segment_length: dict[NonEmptyStr, Any]
    word_cv_length: dict[NonEmptyStr, Any]
    morpheme_count: dict[NonEmptyStr, Any]
    morpheme_cv_length: dict[NonEmptyStr, Any]
    word_cv_templates: tuple[CvTemplateWeight, ...]
    morpheme_cv_templates: tuple[CvTemplateWeight, ...]
    syllable_slot_weights: dict[NonEmptyStr, UnitFloat]
    positional_bipa_weights: dict[NonEmptyStr, dict[NonEmptyStr, UnitFloat]]
    phonotactic_model: dict[NonEmptyStr, Any] | None = None
    donor_envelopes: tuple[dict[NonEmptyStr, Any], ...] = ()
    lexibank_realism_baselines: dict[NonEmptyStr, Any] | None = None


class ConceptPriorEntry(SynthPhyloModel):
    """Single empirical concept prior combining WOLD, Lexibank cognacy turnover, and CLICS3."""

    wold_id: NonEmptyStr
    concepticon_id: str
    gloss: NonEmptyStr
    pos_class: PartOfSpeech
    core_list: bool
    stability_gamma: PosFloat
    borrowability_b: UnitFloat
    semantic_cluster_id: int = Field(ge=-1)


class ConceptPriors(SynthPhyloModel):
    """Concept replacement stability, borrowability, POS distributions, and CLICS3 cluster graph."""

    schema_version: NonEmptyStr
    sources: tuple[NonEmptyStr, ...]
    wold_concept_count: PosInt
    pos_class_distributions: dict[PartOfSpeech, dict[NonEmptyStr, NonNegFloat]]
    category_pair_family_weights: dict[NonEmptyStr, PosInt]
    clics3_clusters: tuple[dict[NonEmptyStr, Any], ...]
    cluster_adjacency: dict[NonEmptyStr, dict[NonEmptyStr, UnitFloat]]
    concepts: tuple[ConceptPriorEntry, ...]


class TonogenesisPriors(SynthPhyloModel):
    """Compiled tono_db empirical tonogenesis trigger-to-contour priors."""

    schema_version: NonEmptyStr
    source: NonEmptyStr
    event_count: PosInt
    holdout_clade_events_excluded: NonNegInt
    trigger_type_probs: dict[NonEmptyStr, UnitFloat]
    ordering_probs: dict[NonEmptyStr, UnitFloat]
    effect_on_pitch_probs: dict[NonEmptyStr, UnitFloat]
    height_probs: dict[NonEmptyStr, UnitFloat]
    contour_probs: dict[NonEmptyStr, UnitFloat]
    phonation_probs: dict[NonEmptyStr, UnitFloat]
    chao_tone_probs: dict[NonEmptyStr, UnitFloat]
    onset_trigger_to_register: tuple[dict[NonEmptyStr, Any], ...]
    coda_trigger_to_register: tuple[dict[NonEmptyStr, Any], ...]


class BundledPriors(SynthPhyloModel):
    """Complete typed, SHA-256-verified bundle of all compiled SynthPhylo empirical priors."""

    manifest: PriorsManifest
    diachronica: DiachronicaPriors
    inventory: InventoryPriors
    phonotactic: PhonotacticPriors
    concept: ConceptPriors
    tonogenesis: TonogenesisPriors


def _priors_dir() -> Any:
    return resources.files("conlang_cognate_generation.data.priors")


def _read_prior_bytes(filename: str) -> bytes:
    traversable = _priors_dir().joinpath(filename)
    return traversable.read_bytes()


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=4)
def load_bundled_priors(
    *,
    verify_sha256: bool = True,
    verify_checksums: bool | None = None,
) -> BundledPriors:
    """Load, optionally SHA-256-verify, and cache all bundled empirical prior tables."""
    do_verify = verify_sha256 if verify_checksums is None else bool(verify_checksums)
    manifest_bytes = _read_prior_bytes("priors_manifest.json")
    manifest = PriorsManifest.model_validate_json(manifest_bytes)

    if do_verify:
        expected_tables = set(PRIOR_TABLE_FILENAMES)
        if set(manifest.prior_table_sha256.keys()) != expected_tables:
            raise ValueError(
                "priors_manifest.json prior_table_sha256 keys do not match PRIOR_TABLE_FILENAMES: "
                f"got {sorted(manifest.prior_table_sha256)}, expected {sorted(expected_tables)}"
            )
        if set(manifest.files.keys()) != expected_tables:
            raise ValueError(
                "priors_manifest.json files keys do not match PRIOR_TABLE_FILENAMES: "
                f"got {sorted(manifest.files)}, expected {sorted(expected_tables)}"
            )

    raw_tables: dict[str, bytes] = {}
    for fname in PRIOR_TABLE_FILENAMES:
        raw = _read_prior_bytes(fname)
        if do_verify:
            expected = manifest.prior_table_sha256.get(fname)
            if expected is None:
                raise ValueError(f"priors_manifest.json is missing SHA-256 entry for {fname!r}")
            actual = _sha256_hex(raw)
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for bundled prior {fname!r}: "
                    f"expected {expected}, got {actual}"
                )
            file_rec = manifest.files[fname]
            if file_rec.sha256 != actual:
                raise ValueError(
                    f"priors_manifest.json files[{fname!r}].sha256 mismatch: "
                    f"expected {file_rec.sha256}, got {actual}"
                )
            if file_rec.bytes != len(raw):
                raise ValueError(
                    f"priors_manifest.json files[{fname!r}].bytes mismatch: "
                    f"expected {file_rec.bytes}, got {len(raw)}"
                )
        raw_tables[fname] = raw

    if do_verify:
        actual_total_bytes = sum(len(raw) for raw in raw_tables.values())
        if actual_total_bytes != manifest.total_bundle_bytes:
            raise ValueError(
                f"total_bundle_bytes mismatch in priors_manifest.json: "
                f"expected {manifest.total_bundle_bytes}, got {actual_total_bytes}"
            )
        bundle_hash_input = "|".join(
            f"{k}:{manifest.prior_table_sha256[k]}" for k in sorted(manifest.prior_table_sha256)
        )
        expected_bundle = _sha256_hex(bundle_hash_input.encode("utf-8"))
        if expected_bundle != manifest.bundle_sha256:
            raise ValueError(
                f"Bundle SHA-256 mismatch in priors_manifest.json: "
                f"expected {manifest.bundle_sha256}, got {expected_bundle}"
            )

    return BundledPriors(
        manifest=manifest,
        diachronica=DiachronicaPriors.model_validate_json(raw_tables["diachronica_priors.json"]),
        inventory=InventoryPriors.model_validate_json(raw_tables["inventory_priors.json"]),
        phonotactic=PhonotacticPriors.model_validate_json(raw_tables["phonotactic_priors.json"]),
        concept=ConceptPriors.model_validate_json(raw_tables["concept_priors.json"]),
        tonogenesis=TonogenesisPriors.model_validate_json(raw_tables["tonogenesis_priors.json"]),
    )


def get_prior_table_sha256() -> dict[str, str]:
    """Return ``{filename: sha256}`` for all bundled priors (matches ``GenerationManifest.prior_table_sha256``)."""
    priors = load_bundled_priors(verify_sha256=True)
    return dict(priors.manifest.prior_table_sha256)


def _parse_csv_holdout_arg(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated holdout CLI flag into deduplicated non-empty items."""
    if not raw or not raw.strip():
        return ()
    return tuple(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))


def _extracted_cache_matches_holdouts(
    extracted_dir: Path,
    *,
    holdout_datasets: Sequence[str] = (),
    holdout_clades: Sequence[str] = (),
) -> bool:
    """Return True iff cached extracted Lexibank/WOLD/CLICS3 JSONs match requested holdouts."""
    lex_path = extracted_dir / "lexibank_phonotactics.json"
    con_path = extracted_dir / "concept_and_colex_priors.json"
    if not lex_path.is_file() or not con_path.is_file():
        return False
    try:
        lex_raw = json.loads(lex_path.read_text(encoding="utf-8"))
        con_raw = json.loads(con_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    st = lex_raw.get("stats") or {}
    req_ds = sorted({d.strip() for d in holdout_datasets if d and d.strip()})
    req_clades = sorted({c.strip().lower() for c in holdout_clades if c and c.strip()})
    cached_ds = sorted({str(d).strip() for d in st.get("holdout_datasets", []) if str(d).strip()})
    cached_clades = sorted({str(c).strip().lower() for c in st.get("holdout_clades", []) if str(c).strip()})
    if cached_ds != req_ds or cached_clades != req_clades:
        return False
    if not req_ds and not req_clades:
        if int(st.get("filtered_holdout_clade_forms", 0)) > 0:
            return False
        if len(con_raw.get("wold_holdout_languages_excluded") or []) > 0:
            return False
        if int((con_raw.get("clics3_summary") or {}).get("wofam_holdout_excluded", 0)) > 0:
            return False
    return True


def rebuild_priors_cli_entry(argv: Sequence[str] | None = None) -> int:
    """CLI entry to rebuild (from local source cache) or verify bundled empirical priors."""
    parser = argparse.ArgumentParser(
        prog="synthphylo-rebuild-priors",
        description="Rebuild compiled empirical priors from .cache/ or verify bundled SHA-256 digests.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify bundled priors and SHA-256 checksums without recompiling from .cache/.",
    )
    parser.add_argument(
        "--holdout-clades",
        default="",
        help=(
            "Optional comma-separated real-language clades to exclude during rebuild "
            "(default: empty = full cross-linguistic coverage)."
        ),
    )
    parser.add_argument(
        "--holdout-datasets",
        default="",
        help=(
            "Optional comma-separated Lexibank dataset names to exclude during rebuild "
            "(default: empty = full cross-linguistic coverage)."
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_only:
        load_bundled_priors.cache_clear()
        priors = load_bundled_priors(verify_sha256=True)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "bundle_sha256": priors.manifest.bundle_sha256,
                    "files": list(priors.manifest.prior_table_sha256),
                },
                indent=2,
            )
        )
        return 0

    repo_root = Path(__file__).resolve().parents[3]
    extract_script = repo_root / "scripts" / "priors" / "extract_lexibank_and_open_priors.py"
    compile_script = repo_root / "scripts" / "priors" / "compile_all_priors.py"
    if not compile_script.exists():
        raise FileNotFoundError(
            f"Cannot rebuild priors: compiler script not found at {compile_script}. "
            "Pass --verify-only when running from a packaged wheel without raw source caches."
        )

    req_clades = _parse_csv_holdout_arg(args.holdout_clades)
    req_datasets = _parse_csv_holdout_arg(args.holdout_datasets)
    holdout_args: list[str] = []
    if req_clades:
        holdout_args.extend(["--holdout-clades", ",".join(req_clades)])
    if req_datasets:
        holdout_args.extend(["--holdout-datasets", ",".join(req_datasets)])

    needs_extract = bool(holdout_args) or not _extracted_cache_matches_holdouts(
        repo_root / ".cache" / "extracted_sources",
        holdout_datasets=req_datasets,
        holdout_clades=req_clades,
    )
    if needs_extract and extract_script.is_file():
        ext_proc = subprocess.run([sys.executable, str(extract_script), *holdout_args], check=False)
        if ext_proc.returncode != 0:
            return int(ext_proc.returncode)

    proc = subprocess.run([sys.executable, str(compile_script), *holdout_args], check=False)
    load_bundled_priors.cache_clear()
    if proc.returncode == 0:
        load_bundled_priors(verify_sha256=True)
    return int(proc.returncode)


__all__ = [
    "PRIOR_TABLE_FILENAMES",
    "BundledPriors",
    "ConceptPriorEntry",
    "ConceptPriors",
    "CvTemplateWeight",
    "DiachronicaPriors",
    "DirichletRuleFamilyPriors",
    "InventoryAnchor",
    "InventoryPriors",
    "InventoryQuantiles",
    "InventorySourcePriors",
    "NaturalClassTransitionEntry",
    "PhonotacticPriors",
    "PriorFileDigest",
    "PriorsManifest",
    "SegmentExposureEntry",
    "SegmentTransitionEntry",
    "TonogenesisPriors",
    "get_prior_table_sha256",
    "load_bundled_priors",
    "rebuild_priors_cli_entry",
]
