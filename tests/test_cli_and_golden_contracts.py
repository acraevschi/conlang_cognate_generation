"""End-to-end tests for the `synthphylo` CLI, 18-concept Golden Fixture, exports, and downstream contracts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest
import yaml

import conlang_cognate_generation as ccg
from conlang_cognate_generation.cli import main as cli_main
from conlang_cognate_generation.export import (
    TRUTH_FILENAMES,
    export_workbench_from_bundle,
    validate_bundle,
)
from conlang_cognate_generation.schemas import (
    EXPORTABLE_SCHEMA_MODELS,
    BranchRulesTruthFile,
    EdgeTag,
    EvaluationRegime,
    EvaluationView,
    GenerationManifest,
    IdentifiabilityFailureMode,
    IdentifiabilityOracleFile,
    PhonemeClassFile,
    ProtoLexiconTruthFile,
    TargetValidity,
    export_json_schemas,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli_subprocess(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "conlang_cognate_generation.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _find_oracle_record(
    oracle: IdentifiabilityOracleFile,
    node_id: str,
    concept_id: str,
) -> Any:
    for rec in oracle.records:
        if rec.node_id == node_id and rec.concept_id == concept_id:
            return rec
    raise AssertionError(f"Missing oracle record for ({node_id}, {concept_id})")


def _find_level_i(
    record: Any,
    *,
    regime: EvaluationRegime,
    view: EvaluationView,
) -> Any:
    for item in record.level_i_by_view:
        if item.regime is regime and item.view is view:
            return item
    raise AssertionError(f"Missing Level I result for regime={regime}, view={view}")


def _find_proto_form(
    proto_lexicons: ProtoLexiconTruthFile,
    node_id: str,
    concept_id: str,
) -> Any:
    for pf in proto_lexicons.proto_forms:
        if pf.node_id == node_id and pf.concept_id == concept_id:
            return pf
    raise AssertionError(f"Missing ProtoFormTruth for ({node_id}, {concept_id})")


# ---------------------------------------------------------------------------
# 1. Top-Level Exports, Repo JSON Schemas, and README / Dual-Licensing Checks
# ---------------------------------------------------------------------------


def test_top_level_package_exports_and_repo_schemas(tmp_path: Path) -> None:
    expected_exports = (
        "simulate_family",
        "export_simulation_bundle",
        "SimulationBundleData",
        "ExportedBundleResult",
        "build_golden_fixture_bundle",
        "write_golden_fixture",
        "validate_bundle",
        "BundleValidationReport",
        "compute_identifiability_oracle",
        "load_bundled_priors",
        "SimulationConfig",
        "SeedHierarchy",
        "WordForm",
        "GenerationManifest",
        "IdentifiabilityOracleFile",
        "PhonemeClassFile",
        "export_json_schemas",
        "__version__",
    )
    for name in expected_exports:
        assert hasattr(ccg, name), f"Top-level package missing export {name!r}"
        assert name in ccg.__all__, f"{name!r} missing from __all__"

    repo_schemas_dir = REPO_ROOT / "schemas"
    assert repo_schemas_dir.is_dir()
    fresh = export_json_schemas(tmp_path / "fresh_schemas")
    assert set(fresh) == set(EXPORTABLE_SCHEMA_MODELS)
    for name, fresh_path in fresh.items():
        repo_path = repo_schemas_dir / f"{name}.schema.json"
        assert repo_path.is_file(), f"Missing repo schema file: {repo_path}"
        assert repo_path.read_text(encoding="utf-8") == fresh_path.read_text(encoding="utf-8")

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required_mention in (
        "Apache-2.0",
        "CC BY-NC-SA 4.0",
        "Index Diachronica",
        "BDPROTO",
        "PHOIBLE 2.0",
        "CLTS",
        "Lexibank",
        "WOLD",
        "Concepticon",
        "CLICS",
        "tono_db",
        "synthphylo generate",
        "synthphylo golden-fixture",
        "synthphylo validate-bundle",
        "synthphylo build-priors",
        "synthphylo export-schemas",
    ):
        assert required_mention in readme_text, f"README.md missing mention of {required_mention!r}"


# ---------------------------------------------------------------------------
# 2. Curated 18-Concept Deterministic Golden Fixture: All 9 Edge Cases
# ---------------------------------------------------------------------------


def test_golden_fixture_determinism_speed_and_all_nine_edge_cases(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    bundle_a = ccg.build_golden_fixture_bundle(family_id="SYNTH_GOLDEN_001")
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Golden fixture build took too long: {elapsed:.2f}s"

    bundle_b = ccg.build_golden_fixture_bundle(family_id="SYNTH_GOLDEN_001")
    assert bundle_a.phylogeny.to_newick() == bundle_b.phylogeny.to_newick()
    assert bundle_a.proto_lexicons.model_dump(mode="json") == bundle_b.proto_lexicons.model_dump(mode="json")
    assert bundle_a.events.model_dump(mode="json") == bundle_b.events.model_dump(mode="json")
    assert bundle_a.oracle is not None and bundle_b.oracle is not None
    assert bundle_a.oracle.model_dump(mode="json") == bundle_b.oracle.model_dump(mode="json")

    # Exact 3-internal-node, 4-leaf, 18-concept structure.
    assert bundle_a.phylogeny.internal_node_ids == ("N00", "N01", "N02")
    assert bundle_a.phylogeny.leaf_ids == ("L01", "L02", "L03", "L04")
    assert bundle_a.phylogeny.to_newick(precision=1) == (
        "((L01:1.5,L02:1.5)N01:1.0,(L03:1.5,L04:1.5)N02:1.0)N00;"
    )
    assert len(bundle_a.concept_glosses) == 18
    assert sorted(bundle_a.concept_glosses) == [f"CONCEPT_{i:03d}" for i in range(1, 19)]

    # Export and validate bundle.
    exported = ccg.write_golden_fixture(
        tmp_path,
        family_id="SYNTH_GOLDEN_001",
        emit_workbench_payload=True,
        export_paradigms=True,
    )
    assert exported.bundle_root == tmp_path / "SYNTH_GOLDEN_001"
    assert exported.validation_report.ok is True
    assert exported.validation_report.errors == ()

    oracle = bundle_a.oracle
    proto_lex = bundle_a.proto_lexicons
    edges = bundle_a.derivation_traces.edges
    events = bundle_a.events.events
    forms_by_node = bundle_a.node_forms_by_node
    paradigms_by_node = bundle_a.node_paradigms_by_node

    # --- Edge Case 1: Conditioned split (*k > tʃ / _ $FRONT_VOWEL) + valid $CLASS_ID projection in phoneme_classes.json ---
    assert forms_by_node["N01"]["CONCEPT_001"][0].serialize_tokens() == ("tʃ", "i", "m", "a")
    assert forms_by_node["N02"]["CONCEPT_001"][0].serialize_tokens() == ("k", "i", "m", "a")
    assert forms_by_node["N01"]["CONCEPT_002"][0].serialize_tokens() == ("tʃ", "e", "l", "o")
    assert forms_by_node["N01"]["CONCEPT_003"][0].serialize_tokens() == ("k", "a", "n", "u")
    pal_rule = next(r for r in bundle_a.branch_rules.rules if r.rule_id == "R_WEST_PALATALIZE")
    assert pal_rule.dsl_projection == "k > tʃ / _ $FRONT_VOWEL"
    assert "FRONT_VOWEL" in pal_rule.referenced_class_ids
    len_rule = next(r for r in bundle_a.branch_rules.rules if r.rule_id == "R_EAST_LENITION_P")
    assert "$VOWEL" in len_rule.dsl_projection
    assert "VOWEL" in len_rule.referenced_class_ids
    pc_class_ids = {c.class_id for c in bundle_a.phoneme_classes.resolved_classes()}
    assert "VOWEL" in pc_class_ids
    assert "FRONT_VOWEL" in pc_class_ids

    # Verify blind CLDF opacity & reverse map in truth/proto_lexicons.json
    exported_proto = ProtoLexiconTruthFile.model_validate_json(
        (exported.bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    raw_to_blind_form = {raw: blind for blind, raw in exported_proto.blind_form_id_map.items()}
    with (exported.bundle_root / "cldf" / "forms.csv").open(encoding="utf-8") as fh:
        form_rows = list(csv.DictReader(fh))
    assert all(
        not any(leak in r["ID"].lower() for leak in ("_loan", "_ln", "_coin", "_lump", "_acc_sg"))
        for r in form_rows
    )
    with (exported.bundle_root / "cldf" / "trees.csv").open(encoding="utf-8") as fh:
        tree_rows = list(csv.DictReader(fh))
    assert [r["ID"] for r in tree_rows] == ["T01"]

    # --- Edge Case 2: Haudricourt coda-loss tonogenesis (*paʔ > pa⁵⁵, *pah > pa²¹, *pa > pa³³) ---
    assert forms_by_node["L01"]["CONCEPT_004"][0].serialize_tokens() == ("p", "a", "⁵⁵")
    assert forms_by_node["L02"]["CONCEPT_004"][0].serialize_tokens() == ("p", "a", "⁵⁵")
    assert forms_by_node["L01"]["CONCEPT_005"][0].serialize_tokens() == ("p", "a", "²¹")
    assert forms_by_node["L02"]["CONCEPT_005"][0].serialize_tokens() == ("p", "a", "²¹")
    assert forms_by_node["L01"]["CONCEPT_006"][0].serialize_tokens() == ("p", "a", "³³")
    assert forms_by_node["L02"]["CONCEPT_006"][0].serialize_tokens() == ("p", "a", "³³")
    # Tone-inclusive Segment_Slice in cldf/cognates.csv (1:3 covers p a ⁵⁵) + opaque COG_NNNN IDs.
    with (exported.bundle_root / "cldf" / "cognates.csv").open(encoding="utf-8") as fh:
        cog_rows = list(csv.DictReader(fh))
    assert all(r["Cognateset_ID"].startswith("COG_") for r in cog_rows)
    l01_c004_id = raw_to_blind_form[forms_by_node["L01"]["CONCEPT_004"][0].form_id]
    l01_c004_cogs = [r for r in cog_rows if r["Form_ID"] == l01_c004_id]
    assert len(l01_c004_cogs) == 1 and l01_c004_cogs[0]["Segment_Slice"] == "1:3"
    # RAW_TOKENS (VALIDATED) vs SEGMENTAL_ONLY (UNDERDETERMINED) divergence at N01!
    rec_n01_c004 = _find_oracle_record(oracle, "N01", "CONCEPT_004")
    li_raw_c004 = _find_level_i(
        rec_n01_c004, regime=EvaluationRegime.BLIND_SUBTREE_ONLY, view=EvaluationView.RAW_TOKENS
    )
    li_seg_c004 = _find_level_i(
        rec_n01_c004, regime=EvaluationRegime.BLIND_SUBTREE_ONLY, view=EvaluationView.SEGMENTAL_ONLY
    )
    assert li_raw_c004.recommended_validity is TargetValidity.VALIDATED
    assert li_seg_c004.recommended_validity is TargetValidity.UNDERDETERMINED

    # --- Edge Case 3: Binary-root peripheral - affix cladistic tie ---
    assert "-" in forms_by_node["N01"]["CONCEPT_007"][0].serialize_tokens()
    assert "-" not in forms_by_node["N02"]["CONCEPT_007"][0].serialize_tokens()
    assert "-" not in forms_by_node["N01"]["CONCEPT_008"][0].serialize_tokens()
    assert "-" in forms_by_node["N02"]["CONCEPT_008"][0].serialize_tokens()
    assert any(e.tag is EdgeTag.AFFIX for e in edges)

    # --- Edge Case 4: Compound + > Ø fusion feeding lenition (*ka+pata -> *kapata -> kabada) ---
    assert forms_by_node["N00"]["CONCEPT_009"][0].serialize_tokens() == ("k", "a", "+", "p", "a", "t", "a")
    l03_c009 = forms_by_node["L03"]["CONCEPT_009"][0]
    assert l03_c009.serialize_tokens() == ("k", "a", "b", "a", "d", "a")
    assert "+" not in l03_c009.serialize_tokens()
    l03_c009_slices = l03_c009.compute_morpheme_slices()
    assert len(l03_c009_slices) == 2
    assert (l03_c009_slices[0][1], l03_c009_slices[0][2]) == (1, 2)
    assert (l03_c009_slices[1][1], l03_c009_slices[1][2]) == (3, 6)
    l03_c009_cogs = [r for r in cog_rows if r["Form_ID"] == raw_to_blind_form[l03_c009.form_id]]
    assert [r["Segment_Slice"] for r in l03_c009_cogs] == ["1:2", "3:6"]
    assert any(e.tag is EdgeTag.FUSION for e in edges)
    # S29: CONCEPT_009 form-level etymon matches head stem ETY_009_B so Level 0 sees attested cognacy at N00/N01/N02!
    for nid in ("N00", "N01", "N02"):
        rec_c009 = _find_oracle_record(oracle, nid, "CONCEPT_009")
        assert rec_c009.level_0.etymon_identifiable is True
        assert rec_c009.level_0.cognate_leaf_fraction == 1.0

    # --- Edge Case 5: 4-cell paradigms (Sturtevant devoicing, leveling, citation shift) ---
    # (5a) Sturtevant's Paradox final devoicing (*rad > rat vs gen_sg *rad-a > rad-a)
    for lid in ("L01", "L02", "L03", "L04"):
        par_c10 = paradigms_by_node[lid]["CONCEPT_010"]
        assert len(par_c10.cells) == 4
        cells_c10 = {c.cell_id: c.form for c in par_c10.cells}
        assert "t" in cells_c10["nom_sg"].serialize_tokens()
        assert "d" in cells_c10["gen_sg"].serialize_tokens()
    rec_n00_c010 = _find_oracle_record(oracle, "N00", "CONCEPT_010")
    assert rec_n00_c010.paradigm_comparison is not None
    assert rec_n00_c010.paradigm_comparison.paradigm_resolves_ambiguity is True
    assert (
        rec_n00_c010.paradigm_comparison.with_paradigms_fiber_size
        < rec_n00_c010.paradigm_comparison.citation_only_fiber_size
    )

    # (5b) Analogical leveling (EdgeTag.ANALOGY) on low-stability CONCEPT_011 (L04), while CONCEPT_010 resists
    assert any(e.tag is EdgeTag.ANALOGY for e in edges)
    l04_c11_cells = {c.cell_id: c.form for c in paradigms_by_node["L04"]["CONCEPT_011"].cells}
    assert l04_c11_cells["gen_sg"].serialize_tokens() == ("n", "a", "p", "-", "a")

    # (5c) Romance-style citation-cell shift (EdgeTag.CITATION_SHIFT) on CONCEPT_012 (L03)
    assert any(e.tag is EdgeTag.CITATION_SHIFT for e in edges)
    assert paradigms_by_node["L03"]["CONCEPT_012"].citation_cell_id == "acc_sg"
    assert forms_by_node["L03"]["CONCEPT_012"][0].serialize_tokens() == ("m", "o", "n", "-", "m", "a")

    # --- Edge Case 6: Stratified cryptic (lumped) vs transparent (separated) loans between L02 & L03 ---
    loan_events = [e for e in events if e.event_kind == "borrowing"]
    assert len(loan_events) == 2
    assert any(e.tag is EdgeTag.LOAN for e in edges)
    early_loan = next(e for e in loan_events if "CONCEPT_013" in e.affected_concept_ids)
    late_loan = next(e for e in loan_events if "CONCEPT_014" in e.affected_concept_ids)
    assert early_loan.details["is_cryptic"] is True
    assert early_loan.details["exported_cognateset_id"] == early_loan.details["true_donor_etymon_id"]
    assert late_loan.details["is_cryptic"] is False
    assert late_loan.details["exported_cognateset_id"] != late_loan.details["true_donor_etymon_id"]
    # L02 early cryptic loan *buʔ subsequently underwent tonogenesis to bu⁵⁵!
    assert forms_by_node["L02"]["CONCEPT_013"][0].serialize_tokens() == ("b", "u", "⁵⁵")

    # --- Edge Case 7: 3x latent-pool replacement + parallel semantic shift homoplasy ---
    sem_events = [e for e in events if e.event_kind == "semantic_shift"]
    assert any(e.details.get("source_pool_id") == "POOL_0001" for e in sem_events)
    assert any(e.tag is EdgeTag.SEM_SHIFT for e in edges)
    rec_n00_c016 = _find_oracle_record(oracle, "N00", "CONCEPT_016")
    assert rec_n00_c016.level_0.parallel_semantic_shift_homoplasy is True

    # --- Edge Case 8: Pan-clade merger (*q, *k > k -> PAN_CLADE_MERGER, UNDERDETERMINED, tie_alternatives, :underdetermined binding) ---
    rec_n00_c017 = _find_oracle_record(oracle, "N00", "CONCEPT_017")
    li_raw_c017 = _find_level_i(
        rec_n00_c017, regime=EvaluationRegime.BLIND_SUBTREE_ONLY, view=EvaluationView.RAW_TOKENS
    )
    assert IdentifiabilityFailureMode.PAN_CLADE_MERGER in li_raw_c017.dominant_failure_modes
    assert li_raw_c017.recommended_validity is TargetValidity.UNDERDETERMINED
    pf_n00_c017 = _find_proto_form(proto_lex, "N00", "CONCEPT_017")
    vv_c017 = next(
        v
        for v in pf_n00_c017.validity_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert vv_c017.validity is TargetValidity.UNDERDETERMINED
    assert ("k", "a", "l", "a") in vv_c017.tie_alternatives

    wb_path = exported.bundle_root / "workbench" / "SYNTH_GOLDEN_001.payload.json"
    wb_payload = json.loads(wb_path.read_text(encoding="utf-8"))
    underdet_bindings = [
        b
        for b in wb_payload["historical_form_bindings"]
        if b["source_variety_id"] == "synthetic:SYNTH_GOLDEN_001:N00:underdetermined"
    ]
    assert len(underdet_bindings) == 1
    assert underdet_bindings[0]["target_validity"] == TargetValidity.UNDERDETERMINED.value
    assert any(
        f["concept_id"] == "SYNTH_GOLDEN_001:CONCEPT_017" for f in underdet_bindings[0]["forms"]
    )

    # --- Edge Case 9: light_default leaf transcription micro-noise (EdgeTag.NOISE, s -> h on L04 CONCEPT_018) ---
    assert forms_by_node["L04"]["CONCEPT_018"][0].has_noise is True
    assert forms_by_node["L04"]["CONCEPT_018"][0].serialize_tokens() == ("h", "u", "m", "a")
    assert any(e.tag is EdgeTag.NOISE for e in edges)
    assert any(e.event_kind == "noise" for e in events)


# ---------------------------------------------------------------------------
# 3. All 5 `synthphylo` CLI Subcommands (In-Process & Subprocess)
# ---------------------------------------------------------------------------


def test_cli_export_schemas_and_build_priors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # export-schemas (in-process)
    sch_dir = tmp_path / "cli_schemas"
    rc = cli_main(["export-schemas", "--output-dir", str(sch_dir), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == set(EXPORTABLE_SCHEMA_MODELS)
    for path_str in out.values():
        assert Path(path_str).is_file()

    # export-schemas (subprocess)
    sub_sch_dir = tmp_path / "sub_schemas"
    proc = _run_cli_subprocess(["export-schemas", "--output-dir", str(sub_sch_dir)])
    assert proc.returncode == 0, proc.stderr
    assert len(list(sub_sch_dir.glob("*.schema.json"))) == len(EXPORTABLE_SCHEMA_MODELS)

    # build-priors --verify-only (in-process)
    rc_bp = cli_main(["build-priors", "--verify-only"])
    assert rc_bp == 0
    bp_out = json.loads(capsys.readouterr().out)
    assert bp_out["status"] == "verified"
    assert bp_out["holdout_leaks"] == 0
    assert len(bp_out["prior_table_sha256"]) == 5

    # build-priors (subprocess default verify-only)
    proc_bp = _run_cli_subprocess(["build-priors"])
    assert proc_bp.returncode == 0, proc_bp.stderr
    assert json.loads(proc_bp.stdout)["status"] == "verified"

    # build-priors --rebuild with absent raw cache fails cleanly with actionable message
    missing_cache = tmp_path / "does_not_exist_cache"
    proc_reb = _run_cli_subprocess(["build-priors", "--rebuild", "--raw-cache-dir", str(missing_cache)])
    assert proc_reb.returncode != 0
    assert "raw" in proc_reb.stderr.lower() or "cache" in proc_reb.stderr.lower()


def test_cli_golden_fixture_and_validate_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # golden-fixture (in-process)
    rc = cli_main(
        [
            "golden-fixture",
            "--output-dir",
            str(tmp_path / "inproc"),
            "--family-id",
            "SYNTH_GOLDEN_001",
            "--emit-workbench-payload",
            "--export-paradigms",
            "--json",
        ]
    )
    assert rc == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["valid"] is True
    assert gen_out["has_workbench_payload"] is True
    assert gen_out["has_paradigms_table"] is True

    bundle_dir = Path(gen_out["bundle_root"])
    assert (bundle_dir / "workbench" / "SYNTH_GOLDEN_001.payload.json").is_file()
    assert (bundle_dir / "cldf" / "paradigms.csv").is_file()

    # validate-bundle --strict-warnings --json (in-process)
    rc_val = cli_main(["validate-bundle", str(bundle_dir), "--strict-warnings", "--json"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True
    assert val_out["warnings"] == []

    # validate-bundle fails under --strict-warnings if dir name mismatches family_id
    renamed = tmp_path / "WRONG_DIR_NAME"
    shutil.copytree(bundle_dir, renamed)
    rc_warn = cli_main(["validate-bundle", str(renamed), "--strict-warnings"])
    assert rc_warn == 1
    capsys.readouterr()

    # validate-bundle fails cleanly on missing directory
    rc_miss = cli_main(["validate-bundle", str(tmp_path / "no_such_bundle")])
    assert rc_miss == 1
    capsys.readouterr()

    # golden-fixture + validate-bundle via subprocess with --no-emit-workbench-payload --no-export-paradigms
    proc_gold = _run_cli_subprocess(
        [
            "golden-fixture",
            "--output-dir",
            str(tmp_path / "subproc"),
            "--family-id",
            "SYNTH_GOLDEN_MIN",
            "--no-emit-workbench-payload",
            "--no-export-paradigms",
        ]
    )
    assert proc_gold.returncode == 0, proc_gold.stderr
    sub_bundle = tmp_path / "subproc" / "SYNTH_GOLDEN_MIN"
    assert not (sub_bundle / "workbench").exists()
    assert not (sub_bundle / "cldf" / "paradigms.csv").exists()

    proc_val = _run_cli_subprocess(["validate-bundle", str(sub_bundle), "--strict-warnings"])
    assert proc_val.returncode == 0, proc_val.stderr


def test_cli_generate_subcommand_and_yaml_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # generate (in-process) with explicit flags
    rc = cli_main(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "gen_inproc"),
            "--family-id",
            "SYNTH_CLI_STD",
            "--seed",
            "77",
            "--preset",
            "standard",
            "--num-leaves",
            "5",
            "--num-concepts",
            "14",
            "--export-paradigms",
            "--emit-workbench-payload",
            "--loan-cognacy-mode",
            "stratified",
            "--noise-level",
            "sterile",
            "--include-config-snapshot",
            "--json",
        ]
    )
    assert rc == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["valid"] is True
    assert gen_out["num_languages"] == 5
    assert gen_out["num_concepts"] == 14
    assert gen_out["has_paradigms_table"] is True
    assert gen_out["has_workbench_payload"] is True

    bundle_dir = Path(gen_out["bundle_root"])
    manifest = GenerationManifest.model_validate_json(
        (bundle_dir / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.blind_mode is False
    assert manifest.config_snapshot is not None
    assert manifest.config_snapshot.noise.level.value == "sterile"

    # generate via YAML --config + CLI override (subprocess)
    cfg_yaml = tmp_path / "custom.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "family_id": "SYNTH_YAML_BASE",
                "seed": 19,
                "preset": "tonal_sinosphere",
                "tree": {"num_leaves": 4, "root_depth_ky": 2.5},
                "lexicon": {"num_core_concepts": 12, "latent_pool_multiplier": 2},
                "morphology": {
                    "profile": "isolating",
                    "noun_paradigm_cells": 1,
                    "verb_paradigm_cells": 1,
                    "export_paradigms": False,
                },
                "prosody_tone": {"tonogenesis_probability": 0.9, "stress_system": "none"},
            }
        ),
        encoding="utf-8",
    )
    proc = _run_cli_subprocess(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "gen_sub"),
            "--config",
            str(cfg_yaml),
            "--family-id",
            "SYNTH_YAML_OVR",
            "--emit-workbench-payload",
            "--debug-glosses",
            "--expose-loans-in-cldf",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    yaml_bundle = tmp_path / "gen_sub" / "SYNTH_YAML_OVR"
    assert validate_bundle(yaml_bundle, strict_dir_name=True).ok is True
    assert (yaml_bundle / "workbench" / "SYNTH_YAML_OVR.payload.json").is_file()


# ---------------------------------------------------------------------------
# 4. Cross-Repo Downstream `cognate_reconstruction` Ingestion Contract Tests
#    on BOTH `synthphylo golden-fixture` AND `synthphylo generate` Bundles
# ---------------------------------------------------------------------------


def _assert_downstream_bundle_contract(bundle_root: Path, family_id: str) -> None:
    cr_ingestion_cldf = pytest.importorskip("cognate_reconstruction.ingestion.cldf")
    cr_ingestion_service = pytest.importorskip("cognate_reconstruction.ingestion.service")
    cr_rules_parser = pytest.importorskip("cognate_reconstruction.rules.parser")
    cr_forward_engine = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    cr_schemas_ingestion = pytest.importorskip("cognate_reconstruction.schemas.ingestion")
    cr_schemas_pc = pytest.importorskip("cognate_reconstruction.schemas.phoneme_classes")
    cr_tree = pytest.importorskip("cognate_reconstruction.tree")

    # 1. load_cldf_dataset(bundle_root / "cldf" / "Wordlist-metadata.json")
    cldf_loaded = cr_ingestion_cldf.load_cldf_dataset(bundle_root / "cldf" / "Wordlist-metadata.json")
    assert cldf_loaded.dataset_id == family_id
    assert len(cldf_loaded.lexicons) >= 4
    assert cldf_loaded.num_forms > 0

    # 2. WorkbenchPayload.model_validate_json(...) passes strict=True, extra="forbid"
    payload_path = bundle_root / "workbench" / f"{family_id}.payload.json"
    payload = cr_schemas_ingestion.WorkbenchPayload.model_validate_json(
        payload_path.read_text(encoding="utf-8")
    )
    assert len(payload.lexicons) == len(cldf_loaded.lexicons)
    assert len(payload.historical_form_bindings) > 0

    # 3. ingest_payload(...) succeeds cleanly
    ingested = cr_ingestion_service.ingest_payload(payload)
    assert len(ingested.lexicons) == len(payload.lexicons)
    assert len(ingested.historical_form_bindings) == len(payload.historical_form_bindings)

    # 4. PhonemeClassRegistry loads phoneme_classes.json at EVERY internal node without ValueError
    pc_spec = cr_schemas_pc.load_phoneme_classes_file(bundle_root / "phoneme_classes.json")
    resolved_classes = pc_spec.resolved_classes()
    attested_glyphs = {
        tok for lex in ingested.lexicons for form in lex.forms for tok in form.segments
    }
    tree_root = cr_tree.parse_newick(ingested.tree.newick)
    node_ids = cr_tree.assign_node_ids(tree_root)
    internal_checked = 0
    parser_map: dict[str, list[str]] = {}

    def _walk(node: object) -> None:
        nonlocal internal_checked, parser_map
        if not node.is_leaf:  # type: ignore[attr-defined]
            nid = node_ids[id(node)]
            child_ids = [node_ids[id(child)] for child in node.children]  # type: ignore[attr-defined]
            registry = cr_schemas_pc.PhonemeClassRegistry(
                resolved_classes,
                node_id=nid,
                child_ids=child_ids,
            )
            registry.validate_against_glyphs(attested_glyphs)
            parser_map = registry.as_parser_map()
            internal_checked += 1
            for child in node.children:  # type: ignore[attr-defined]
                _walk(child)

    _walk(tree_root)
    assert internal_checked >= 1

    # 5. Valid $CLASS_ID parsing of truth/branch_rules.json dsl_projections
    branch_rules = BranchRulesTruthFile.model_validate_json(
        (bundle_root / "truth" / "branch_rules.json").read_text(encoding="utf-8")
    )
    parsed_count = 0
    for rule in branch_rules.rules:
        assert "!" not in rule.dsl_projection
        for ref_cid in rule.referenced_class_ids:
            assert ref_cid in parser_map, f"Referenced ${ref_cid} missing from phoneme_classes.json"
        # Concrete non-epenthesis, non-prosodic rules (including $CLASS_ID environments like
        # `k > tʃ / _ $FRONT_VOWEL`) must parse directly in downstream parse_rule(...,
        # phoneme_class_mode="file"), while B2.2 feature-bracket rules (`[-syllabic, +voice]`)
        # and CR-B3/CR-B4 prosodic/tonal rules (`@stressed`, `@coda`, `TONOGENESIS_CODA:`,
        # `REGISTROGENESIS_ONSET:`) must parse cleanly via ForwardRuleEngine (`parse_forward_rule`).
        lhs_rhs = rule.dsl_projection.split("/", 1)[0]
        if (
            "[" not in rule.dsl_projection
            and "@" not in rule.dsl_projection
            and "&" not in rule.dsl_projection
            and ":" not in lhs_rhs
            and "$" not in lhs_rhs
            and "{" not in lhs_rhs
            and not lhs_rhs.lstrip().startswith(("Ø", "∅"))
        ):
            parsed = cr_rules_parser.parse_rule(
                rule.dsl_projection,
                rule_id=rule.rule_id,
                phoneme_classes=parser_map,
                phoneme_class_mode="file",
            )
            assert parsed.rule_id == rule.rule_id
            parsed_count += 1
        elif "[" in rule.dsl_projection or "@" in rule.dsl_projection:
            parsed_fwd = cr_forward_engine.parse_forward_rule(
                rule.dsl_projection,
                rule_id=rule.rule_id,
                phoneme_classes=parser_map,
            )
            assert parsed_fwd.rule_id == rule.rule_id
            parsed_count += 1
    assert parsed_count >= 1


def test_downstream_contract_on_golden_fixture_and_generated_bundles(tmp_path: Path) -> None:
    pytest.importorskip("cognate_reconstruction")

    # (A) `synthphylo golden-fixture` bundle
    rc_gold = cli_main(
        [
            "golden-fixture",
            "--output-dir",
            str(tmp_path / "golden"),
            "--family-id",
            "SYNTH_GOLDEN_001",
            "--emit-workbench-payload",
            "--export-paradigms",
        ]
    )
    assert rc_gold == 0
    _assert_downstream_bundle_contract(
        tmp_path / "golden" / "SYNTH_GOLDEN_001",
        "SYNTH_GOLDEN_001",
    )

    # (B) `synthphylo generate` bundle
    rc_gen = cli_main(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "generated"),
            "--family-id",
            "SYNTH_GEN_CONTRACT",
            "--seed",
            "123",
            "--preset",
            "standard",
            "--num-leaves",
            "5",
            "--num-concepts",
            "16",
            "--emit-workbench-payload",
            "--export-paradigms",
        ]
    )
    assert rc_gen == 0
    _assert_downstream_bundle_contract(
        tmp_path / "generated" / "SYNTH_GEN_CONTRACT",
        "SYNTH_GEN_CONTRACT",
    )


def test_readme_downstream_quickstart_snippet_runs_live(tmp_path: Path) -> None:
    """S29: Execute the exact README.md downstream cognate_reconstruction snippet live."""
    cr_cldf = pytest.importorskip("cognate_reconstruction.ingestion.cldf")
    cr_service = pytest.importorskip("cognate_reconstruction.ingestion.service")
    cr_parser = pytest.importorskip("cognate_reconstruction.rules.parser")
    cr_ingestion = pytest.importorskip("cognate_reconstruction.schemas.ingestion")
    cr_pc = pytest.importorskip("cognate_reconstruction.schemas.phoneme_classes")

    exported = ccg.write_golden_fixture(tmp_path, family_id="SYNTH_GOLDEN_001")
    bundle_root = exported.bundle_root

    # 1. Load directly via CLDF Wordlist
    cldf_dataset = cr_cldf.load_cldf_dataset(bundle_root)
    assert cldf_dataset.dataset_id == "SYNTH_GOLDEN_001"

    # 2. Ingest the pre-built strict WorkbenchPayload
    payload = cr_ingestion.WorkbenchPayload.model_validate_json(
        (bundle_root / "workbench" / "SYNTH_GOLDEN_001.payload.json").read_text(encoding="utf-8")
    )
    ingested = cr_service.ingest_payload(payload)
    assert len(ingested.lexicons) == 4

    # 3. Load family-wide unscoped $CLASS_ID definitions and parse `k > tʃ / _ $FRONT_VOWEL`
    pc_spec = cr_pc.load_phoneme_classes_file(bundle_root / "phoneme_classes.json")
    registry = cr_pc.PhonemeClassRegistry(pc_spec.resolved_classes(), node_id="SYNTH_GOLDEN_001:N00")
    parser_map = registry.as_parser_map()
    assert "FRONT_VOWEL" in parser_map
    assert set(parser_map["FRONT_VOWEL"]) == {"e", "i"}
    parsed_rule = cr_parser.parse_rule(
        "k > tʃ / _ $FRONT_VOWEL",
        phoneme_classes=parser_map,
        phoneme_class_mode="file",
    )
    assert parsed_rule is not None


def test_cli_validation_and_clean_error_exit_codes(tmp_path: Path) -> None:
    """S28: Invalid CLI flags/configs return clean error messages & non-zero exit codes (no tracebacks)."""
    out_dir = str(tmp_path / "out")

    # Invalid overrides must re-run Pydantic validation (never silently bypass ge=10 / ge=2 / ge=0 / safe ID).
    bad_invocations = [
        (["generate", "--output-dir", out_dir, "--num-leaves", "4", "--num-concepts", "2"], 2),
        (["generate", "--output-dir", out_dir, "--seed", "-5"], 2),
        (["generate", "--output-dir", out_dir, "--num-leaves", "1"], 2),
        (["generate", "--output-dir", out_dir, "--family-id", "BAD/ID:1"], 2),
        (["generate", "--output-dir", out_dir, "--config", str(tmp_path / "missing.yaml")], 1),
    ]
    for argv, expected_rc in bad_invocations:
        proc = _run_cli_subprocess(argv)
        assert proc.returncode == expected_rc, f"argv={argv}: rc={proc.returncode}, stderr={proc.stderr}"
        assert "Traceback" not in proc.stderr, f"Raw traceback leaked for {argv}:\n{proc.stderr}"
        assert "synthphylo: error:" in proc.stderr

    # Malformed YAML config
    bad_yaml = tmp_path / "malformed.yaml"
    bad_yaml.write_text("family_id: [unclosed\n", encoding="utf-8")
    proc_bad_yaml = _run_cli_subprocess(["generate", "--output-dir", out_dir, "--config", str(bad_yaml)])
    assert proc_bad_yaml.returncode == 2
    assert "Traceback" not in proc_bad_yaml.stderr
    assert "synthphylo: error:" in proc_bad_yaml.stderr

    # Ambiguous --config + --preset rejected cleanly
    ok_yaml = tmp_path / "ok.yaml"
    ok_yaml.write_text(yaml.safe_dump({"family_id": "SYNTH_OK", "seed": 1}), encoding="utf-8")
    proc_ambig = _run_cli_subprocess(
        ["generate", "--output-dir", out_dir, "--config", str(ok_yaml), "--preset", "standard"]
    )
    assert proc_ambig.returncode == 2
    assert "Traceback" not in proc_ambig.stderr
    assert "Cannot combine --config and --preset" in proc_ambig.stderr

    # build-priors --rebuild and --verify-only are mutually exclusive; dead --lexibank-root removed
    proc_mutex = _run_cli_subprocess(["build-priors", "--rebuild", "--verify-only"])
    assert proc_mutex.returncode == 2
    assert "not allowed with argument" in proc_mutex.stderr

    proc_dead = _run_cli_subprocess(["build-priors", "--lexibank-root", "/tmp"])
    assert proc_dead.returncode == 2
    assert "unrecognized arguments" in proc_dead.stderr


def test_cli_generate_defaults_to_open_preset_and_respects_seed(tmp_path: Path) -> None:
    """`synthphylo generate` defaults to --preset open and samples Layer-1 traits from --seed."""
    rc_default = cli_main(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "open_default"),
            "--family-id",
            "SYNTH_OPEN_DEF_1",
            "--seed",
            "11",
            "--num-leaves",
            "4",
            "--num-concepts",
            "14",
        ]
    )
    assert rc_default == 0
    bundle_1 = tmp_path / "open_default" / "SYNTH_OPEN_DEF_1"
    report_1 = validate_bundle(bundle_1)
    assert report_1.ok, f"Open default bundle validation errors: {report_1.errors}"
    manifest_1 = GenerationManifest.model_validate_json(
        (bundle_1 / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_1.preset.value == "open"
    assert manifest_1.seed == 11

    rc_explicit = cli_main(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "open_explicit"),
            "--family-id",
            "SYNTH_OPEN_DEF_2",
            "--preset",
            "open",
            "--seed",
            "29",
            "--num-leaves",
            "4",
            "--num-concepts",
            "14",
        ]
    )
    assert rc_explicit == 0
    bundle_2 = tmp_path / "open_explicit" / "SYNTH_OPEN_DEF_2"
    report_2 = validate_bundle(bundle_2)
    assert report_2.ok, f"Open explicit bundle validation errors: {report_2.errors}"
    manifest_2 = GenerationManifest.model_validate_json(
        (bundle_2 / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_2.preset.value == "open"
    assert manifest_2.seed == 29
    # Different seeds in open mode sample distinct Layer-1 continuous parameter vectors & topologies.
    proto_1 = ProtoLexiconTruthFile.model_validate_json(
        (bundle_1 / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    proto_2 = ProtoLexiconTruthFile.model_validate_json(
        (bundle_2 / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert proto_1.node_inventories["N00"] != proto_2.node_inventories["N00"]
    assert proto_1.newick != proto_2.newick


def test_golden_fixture_compact_ci_and_phoneme_entries(tmp_path: Path) -> None:
    """`compact_ci=True` keeps all 18 concepts, all 9 (regime, view) slices, passes validate_bundle 100%, and stays < 360 KB."""
    rc = cli_main(
        [
            "golden-fixture",
            "--output-dir",
            str(tmp_path / "ci_gold"),
            "--family-id",
            "SYNTH_GOLDEN_001",
            "--compact-ci",
            "--json",
        ]
    )
    assert rc == 0
    bundle_root = tmp_path / "ci_gold" / "SYNTH_GOLDEN_001"
    report = validate_bundle(bundle_root, strict_dir_name=True)
    assert report.ok is True, f"compact_ci golden validation errors: {report.errors}"
    assert report.num_languages == 4
    assert report.num_concepts == 18

    # All 5 TRUTH_FILENAMES exist; paradigms.csv and schemas/ are omitted.
    for fname in TRUTH_FILENAMES:
        assert (bundle_root / "truth" / fname).is_file()
    assert not (bundle_root / "cldf" / "paradigms.csv").exists()
    assert not (bundle_root / "schemas").exists()
    traces = json.loads((bundle_root / "truth" / "derivation_traces.json").read_text(encoding="utf-8"))
    paradigms = json.loads((bundle_root / "truth" / "paradigms.json").read_text(encoding="utf-8"))
    assert traces["edges"] == []
    assert paradigms["paradigms"] == []

    # Summary-only oracle (records=()) while proto_lexicons.json retains all 9 (regime, view) entries.
    oracle_ci = IdentifiabilityOracleFile.model_validate_json(
        (bundle_root / "identifiability_oracle.json").read_text(encoding="utf-8")
    )
    assert oracle_ci.records == ()
    assert len(oracle_ci.summaries) >= 9

    proto_ci = ProtoLexiconTruthFile.model_validate_json(
        (bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    expected_pairs = {(r, v) for r in EvaluationRegime for v in EvaluationView}
    assert len(expected_pairs) == 9
    assert proto_ci.proto_forms
    for pf in proto_ci.proto_forms:
        assert {(vv.regime, vv.view) for vv in pf.validity_by_view} == expected_pairs

    # Total bundle size strictly < 360 KB.
    total_bytes = sum(p.stat().st_size for p in bundle_root.rglob("*") if p.is_file())
    assert total_bytes < 360 * 1024, f"compact_ci bundle too large: {total_bytes} bytes"

    # phoneme_classes.json has populated phonemes with classes=() and unpolluted resolved_classes().
    pc = PhonemeClassFile.model_validate_json(
        (bundle_root / "phoneme_classes.json").read_text(encoding="utf-8")
    )
    assert len(pc.phonemes) >= 15
    assert all(entry.classes == () and len(entry.features) >= 1 for entry in pc.phonemes)
    resolved_map = {c.class_id: c for c in pc.resolved_classes()}
    assert set(resolved_map["FRONT_VOWEL"].members) == {"e", "i"}
    assert resolved_map["FRONT_VOWEL"].features == ("+syllabic", "-back", "-low")

    # export_workbench_from_bundle matches workbench/SYNTH_GOLDEN_001.payload.json 100%
    # and succeeds across all 9 (regime, view) pairs out of the box!
    orig_wb = json.loads(
        (bundle_root / "workbench" / "SYNTH_GOLDEN_001.payload.json").read_text(encoding="utf-8")
    )
    re_path = tmp_path / "reexported_golden.payload.json"
    export_workbench_from_bundle(bundle_root, output_path=re_path)
    re_wb = json.loads(re_path.read_text(encoding="utf-8"))
    for key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
        assert re_wb[key] == orig_wb[key], f"Golden compact_ci parity mismatch on {key!r}"

    for regime in EvaluationRegime:
        for view in EvaluationView:
            out_pair = tmp_path / f"golden_{regime.value}_{view.value}.payload.json"
            res_pair = export_workbench_from_bundle(
                bundle_root,
                output_path=out_pair,
                regime=regime,
                view=view,
            )
            assert res_pair.regime is regime
            assert res_pair.view is view
            assert res_pair.num_underdetermined_forms > 0

    # Stripping ORACLE_COGNACY from validity_by_view causes export_workbench_from_bundle to fail loudly.
    stripped_dir = tmp_path / "ci_stripped" / "SYNTH_GOLDEN_001"
    shutil.copytree(bundle_root, stripped_dir)
    stripped_proto = proto_ci.model_copy(
        update={
            "proto_forms": tuple(
                pf.model_copy(
                    update={
                        "validity_by_view": tuple(
                            vv
                            for vv in pf.validity_by_view
                            if vv.regime is EvaluationRegime.BLIND_SUBTREE_ONLY
                        )
                    }
                )
                for pf in proto_ci.proto_forms
            )
        }
    )
    (stripped_dir / "truth" / "proto_lexicons.json").write_text(
        stripped_proto.model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_stripped:
        export_workbench_from_bundle(
            stripped_dir,
            output_path=tmp_path / "stripped_fail.payload.json",
            regime=EvaluationRegime.ORACLE_COGNACY,
            view=EvaluationView.RAW_TOKENS,
        )
    assert EvaluationRegime.ORACLE_COGNACY.value in str(exc_stripped.value)
    assert EvaluationRegime.BLIND_SUBTREE_ONLY.value in str(exc_stripped.value)


def test_cli_export_workbench_adapter_flags_and_allow_blind_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI supports generate --adapter-regime/--adapter-view, export-workbench, and --allow-blind-only."""
    # 1. generate with --adapter-regime & --adapter-view
    rc_gen = cli_main(
        [
            "generate",
            "--output-dir",
            str(tmp_path / "gen"),
            "--family-id",
            "SYNTH_ADAPTER_CLI",
            "--seed",
            "19",
            "--preset",
            "standard",
            "--num-leaves",
            "4",
            "--num-concepts",
            "12",
            "--emit-workbench-payload",
            "--adapter-regime",
            EvaluationRegime.BLIND_SUBTREE_ONLY.value,
            "--adapter-view",
            EvaluationView.SEGMENTAL_ONLY.value,
            "--json",
        ]
    )
    assert rc_gen == 0
    capsys.readouterr()
    bundle_root = tmp_path / "gen" / "SYNTH_ADAPTER_CLI"
    wb_gen = json.loads(
        (bundle_root / "workbench" / "SYNTH_ADAPTER_CLI.payload.json").read_text(encoding="utf-8")
    )
    assert wb_gen["historical_form_bindings"]
    assert all(
        "view='segmental_only'" in b["target_validity_note"]
        for b in wb_gen["historical_form_bindings"]
    )

    # 2. export-workbench subcommand matches generated payload & supports --no-include-targets
    out_same = tmp_path / "cli_wb_same.payload.json"
    rc_wb1 = cli_main(
        [
            "export-workbench",
            str(bundle_root),
            "--output",
            str(out_same),
            "--regime",
            EvaluationRegime.BLIND_SUBTREE_ONLY.value,
            "--view",
            EvaluationView.SEGMENTAL_ONLY.value,
            "--json",
        ]
    )
    assert rc_wb1 == 0
    wb_summary = json.loads(capsys.readouterr().out)
    assert wb_summary["command"] == "export-workbench"
    assert wb_summary["view"] == EvaluationView.SEGMENTAL_ONLY.value
    wb_cli = json.loads(out_same.read_text(encoding="utf-8"))
    for key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
        assert wb_cli[key] == wb_gen[key]

    out_blind_wb = tmp_path / "cli_wb_notargets.payload.json"
    rc_wb2 = cli_main(
        [
            "export-workbench",
            str(bundle_root),
            "--output",
            str(out_blind_wb),
            "--no-include-targets",
        ]
    )
    assert rc_wb2 == 0
    capsys.readouterr()
    assert json.loads(out_blind_wb.read_text(encoding="utf-8"))["historical_form_bindings"] == []

    # 3. validate-bundle --allow-blind-only
    blind_bundle = tmp_path / "blind_copy" / "SYNTH_ADAPTER_CLI"
    shutil.copytree(bundle_root, blind_bundle)
    shutil.rmtree(blind_bundle / "truth")
    (blind_bundle / "identifiability_oracle.json").unlink()
    shutil.copyfile(out_blind_wb, blind_bundle / "workbench" / "SYNTH_ADAPTER_CLI.payload.json")

    rc_fail = cli_main(["validate-bundle", str(blind_bundle)])
    assert rc_fail == 1
    capsys.readouterr()

    rc_pass = cli_main(["validate-bundle", str(blind_bundle), "--allow-blind-only", "--json"])
    assert rc_pass == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True


