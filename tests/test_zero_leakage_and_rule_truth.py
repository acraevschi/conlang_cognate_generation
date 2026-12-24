"""Tests for zero-leakage blind SynthPhylo bundles and full 10-op chronological rule truth."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pycldf
import pytest

from conlang_cognate_generation.cli import main as cli_main
from conlang_cognate_generation.engine import export_simulation_bundle, simulate_family
from conlang_cognate_generation.export import (
    compute_cldf_dataset_sha256,
    validate_bundle,
    verify_zero_leakage_bundle,
)
from conlang_cognate_generation.golden import build_golden_fixture_bundle, write_golden_fixture
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_leaf_only_phoneme_classes_file,
    compile_phoneme_classes_file,
    to_chronological_rule_truth,
    to_executable_sound_rule,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar
from conlang_cognate_generation.schemas import (
    BLIND_INPUT_SCHEMA_VERSION,
    TRUTH_SCHEMA_VERSION,
    BlindSolverManifest,
    BranchRulesTruthFile,
    ChronologicalRuleTruth,
    PhonemeClassFile,
    ProtoLexiconTruthFile,
    RuleFamily,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    Morph,
    MorphRole,
    SegSlot,
    WordForm,
)


def _make_word(form_id: str, segs: tuple[str, ...]) -> WordForm:
    slots = tuple(
        SegSlot(slot_id=f"s{i}", symbol=s, morph_id="m0", origin_etymon_id="ETY_001")
        for i, s in enumerate(segs)
    )
    morphs = (Morph(morph_id="m0", etymon_id="ETY_001", role=MorphRole.ROOT),)
    return WordForm(
        form_id=form_id,
        variety_id="L01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_001",
        slots=slots,
        morphs=morphs,
    )


def test_chronological_rule_truth_all_10_ops_roundtrip() -> None:
    """All 10 RuleOperations and all 17 newly serialized fields roundtrip losslessly via JSON."""
    all_10_rules = (
        ExecutableSoundRule(
            rule_id="R01_SUB",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "voice": "-"},
            feature_delta={"voice": "+"},
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
            target_symbols=("p", "t", "k"),
            explicit_mapping={"p": "b", "t": "d", "k": "ɡ"},
            allow_nearest_fallback=False,
            respect_compound_boundary=True,
            min_domain_slots_after=2,
            min_domain_syllables_before=2,
            max_domain_slots_before=8,
            description="Intervocalic voiceless stop voicing",
        ),
        ExecutableSoundRule(
            rule_id="R02_DEL",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={"syllabic": "+"},
            syllable_position="word_final",
            target_symbols=("a", "i", "u"),
            min_domain_slots_after=2,
            min_domain_syllables_before=2,
            respect_compound_boundary=False,
            description="Final vowel apocope",
        ),
        ExecutableSoundRule(
            rule_id="R03_EPEN",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.EPENTHESIS,
            target_predicate={"syllabic": "-", "sonorant": "-"},
            right_context_predicate={"syllabic": "-", "sonorant": "-"},
            insert_symbol="ə",
            insert_side="before",
            max_domain_slots_before=6,
            description="Cluster-breaking schwa epenthesis",
        ),
        ExecutableSoundRule(
            rule_id="R04_COAL",
            rule_family=RuleFamily.VOWEL_SHIFT,
            operation=RuleOperation.COALESCE,
            target_predicate={"syllabic": "+", "low": "+"},
            target_symbols=("a",),
            second_target_predicate={"syllabic": "+", "high": "+"},
            second_target_symbols=("i",),
            explicit_mapping={"a": "e"},
            feature_delta={"high": "-", "low": "-", "back": "-"},
            description="Monophthongization ai > e",
        ),
        ExecutableSoundRule(
            rule_id="R05_SPLIT",
            rule_family=RuleFamily.MERGER_SPLIT,
            operation=RuleOperation.SPLIT,
            target_predicate={"syllabic": "+", "long": "+"},
            target_symbols=("eː",),
            split_outputs=("i", "e"),
            syllable_position="stressed",
            description="Stressed mid-front diphthongization",
        ),
        ExecutableSoundRule(
            rule_id="R06_META",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.METATHESIS,
            target_predicate={"lateral": "+"},
            target_symbols=("l",),
            second_target_predicate={"syllabic": "+"},
            second_target_symbols=("a", "i"),
            description="Liquid-vowel metathesis",
        ),
        ExecutableSoundRule(
            rule_id="R07_COMPLEN",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.COMPENSATORY_LENGTHENING,
            target_predicate={"syllabic": "+"},
            second_target_predicate={"syllabic": "-", "sonorant": "-"},
            second_target_symbols=("s", "h"),
            feature_delta={"long": "+"},
            syllable_position="coda",
            description="Coda loss with compensatory vowel lengthening",
        ),
        ExecutableSoundRule(
            rule_id="R08_HARM",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.VOWEL_HARMONY,
            target_predicate={"syllabic": "+"},
            harmony_feature="back",
            harmony_direction="regressive",
            description="Regressive backness vowel harmony",
        ),
        ExecutableSoundRule(
            rule_id="R09_TONO",
            rule_family=RuleFamily.PROSODY_TONOGENESIS,
            operation=RuleOperation.TONOGENESIS_CODA,
            target_predicate={"consonantal": "-", "sonorant": "-", "syllabic": "-"},
            target_symbols=("ʔ", "h"),
            syllable_position="coda",
            description="Haudricourt coda laryngeal tonogenesis",
        ),
        ExecutableSoundRule(
            rule_id="R10_REGIS",
            rule_family=RuleFamily.PROSODY_TONOGENESIS,
            operation=RuleOperation.REGISTROGENESIS_ONSET,
            target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
            feature_delta={"voice": "-"},
            syllable_position="onset",
            aspirate_devoiced=True,
            description="Onset devoicing with breathy/aspirated registrogenesis",
        ),
    )
    assert {r.operation for r in all_10_rules} == set(RuleOperation)

    truths = tuple(
        to_chronological_rule_truth(
            rule,
            branch_id="N00->N01",
            step_order=idx,
            time_from_root_ky=0.2 * (idx + 1),
            affected_form_count=3,
        )
        for idx, rule in enumerate(all_10_rules)
    )
    rules_file = BranchRulesTruthFile(family_id="SYNTH_ROUNDTRIP_001", rules=truths)
    assert rules_file.schema_version == TRUTH_SCHEMA_VERSION == "synthphylo-truth-v1.1"

    # Full JSON roundtrip
    reloaded = BranchRulesTruthFile.model_validate_json(rules_file.model_dump_json())
    assert reloaded == rules_file

    grammar = SyllabificationGrammar()
    probe_forms = (
        _make_word("F1", ("p", "a", "t", "a")),
        _make_word("F2", ("p", "a", "i", "t")),
        _make_word("F3", ("p", "eː", "t", "a")),
        _make_word("F4", ("p", "l", "a", "t")),
        _make_word("F5", ("p", "a", "h", "t", "a")),
        _make_word("F6", ("p", "a", "t", "u")),
    )

    for orig_rule, truth_rec in zip(all_10_rules, reloaded.rules, strict=True):
        rebuilt = to_executable_sound_rule(truth_rec)
        assert rebuilt == orig_rule, f"Lossy roundtrip for {orig_rule.operation}"
        # Verify identical execution semantics across probe forms
        if orig_rule.operation not in (
            RuleOperation.TONOGENESIS_CODA,
            RuleOperation.REGISTROGENESIS_ONSET,
        ):
            for wf in probe_forms:
                out_orig, _, changed_orig = apply_rule_to_form(wf, orig_rule, grammar=grammar)
                out_rebuilt, _, changed_rebuilt = apply_rule_to_form(wf, rebuilt, grammar=grammar)
                assert changed_rebuilt == changed_orig
                assert out_rebuilt.serialize_tokens() == out_orig.serialize_tokens()

    # Verify backward compatibility with legacy synthphylo-truth-v1 JSON payloads
    legacy_json = json.dumps(
        {
            "schema_version": "synthphylo-truth-v1",
            "family_id": "LEGACY_FAM",
            "rules": [
                {
                    "rule_id": "R_OLD",
                    "branch_id": "N00->L01",
                    "step_order": 0,
                    "time_from_root_ky": 0.5,
                    "rule_family": "lenition",
                    "target_predicate": {"voice": "-"},
                    "feature_delta": {"voice": "+"},
                    "dsl_projection": "p > b",
                }
            ],
        }
    )
    legacy_loaded = BranchRulesTruthFile.model_validate_json(legacy_json)
    assert legacy_loaded.schema_version == "synthphylo-truth-v1"
    assert legacy_loaded.rules[0].operation == "substitute"
    assert legacy_loaded.rules[0].respect_compound_boundary is True


def test_leaf_only_phoneme_classes_excludes_vanished_proto_segments() -> None:
    """Leaf-only phoneme classes omit vanished proto-phonemes (e.g. *q) and internal scopes."""
    bundle = build_golden_fixture_bundle(family_id="SYNTH_GOLDEN_001")
    full_pc = compile_phoneme_classes_file(
        bundle.config.family_id,
        list(bundle.branch_rules.rules),
        list(bundle.node_inventories.values()),
    )
    leaf_pc = compile_leaf_only_phoneme_classes_file(
        bundle.config.family_id,
        bundle.leaf_forms,
        leaf_paradigms=bundle.leaf_paradigms,
        include_paradigms=False,
    )

    full_tokens = {e.token for e in full_pc.phonemes}
    leaf_tokens = {e.token for e in leaf_pc.phonemes}
    leaf_class_tokens = {
        tok for cls in leaf_pc.resolved_classes() for tok in cls.members
    }
    observed_leaf_surface = {
        tok for form in bundle.leaf_forms for tok in form.serialize_tokens()
    }

    # *q vanished everywhere before leaves in SYNTH_GOLDEN_001
    assert "q" in full_tokens
    assert "q" not in leaf_tokens
    assert "q" not in leaf_class_tokens
    assert leaf_tokens <= observed_leaf_surface
    assert leaf_class_tokens <= observed_leaf_surface
    assert all(cls.scope_node_ids == () for cls in leaf_pc.classes)
    assert all(entry.scope_node_ids == () for entry in leaf_pc.phonemes)


def test_zero_leakage_bundle_static_audit(tmp_path: Path) -> None:
    """Verify --blind-leaf-bundle physical isolation closes all 5 leakage vectors and catches tampering."""
    # 1. Golden fixture with vanished *q and paradigms exported in --blind-leaf-bundle mode
    gold_out = tmp_path / "gold"
    rc_gold = cli_main(
        [
            "golden-fixture",
            "--output-dir",
            str(gold_out),
            "--family-id",
            "SYNTH_BLIND_GOLD",
            "--export-paradigms",
            "--blind-leaf-bundle",
        ]
    )
    assert rc_gold == 0
    gold_root = gold_out / "SYNTH_BLIND_GOLD"
    assert sorted(p.name for p in gold_root.iterdir()) == ["solver_input", "truth"]

    audit_gold = verify_zero_leakage_bundle(gold_root)
    assert audit_gold.ok
    assert audit_gold.errors == ()
    assert audit_gold.has_leaf_phoneme_classes is True
    assert audit_gold.include_paradigms is True

    # Vanished proto-phoneme *q is in truth/full_phoneme_classes.json but NOT solver_input/leaf_phoneme_classes.json
    full_pc = PhonemeClassFile.model_validate_json(
        (gold_root / "truth" / "full_phoneme_classes.json").read_text(encoding="utf-8")
    )
    leaf_pc = PhonemeClassFile.model_validate_json(
        (gold_root / "solver_input" / "leaf_phoneme_classes.json").read_text(encoding="utf-8")
    )
    assert "q" in {p.token for p in full_pc.phonemes}
    assert "q" not in {p.token for p in leaf_pc.phonemes}
    assert "q" not in {m for c in leaf_pc.resolved_classes() for m in c.members}

    # 2. Simulated family WITH an outgroup (OUT01) and preset tonal_sinosphere
    cfg = SimulationConfig.from_preset("tonal_sinosphere", seed=77, family_id="SYNTH_BLIND_077")
    cfg = SimulationConfig.model_validate(
        {
            **cfg.model_dump(mode="python"),
            "tree": {**cfg.tree.model_dump(mode="python"), "num_leaves": 5, "include_outgroup": True},
            "lexicon": {**cfg.lexicon.model_dump(mode="python"), "num_core_concepts": 16},
            "morphology": {**cfg.morphology.model_dump(mode="python"), "export_paradigms": True},
        }
    )
    sim_bundle = simulate_family(cfg)
    exported = export_simulation_bundle(
        sim_bundle,
        tmp_path / "sim",
        blind_leaf_bundle=True,
        export_paradigms=True,
    )
    bundle_root = exported.bundle_root
    assert exported.blind_leaf_bundle is True
    assert exported.validation_report.ok is True
    assert exported.zero_leakage_report is not None and exported.zero_leakage_report.ok is True
    assert sorted(p.name for p in bundle_root.iterdir()) == ["solver_input", "truth"]

    # Check blind_manifest.json schema_version & zero simulator metadata
    bm_raw = json.loads((bundle_root / "solver_input" / "blind_manifest.json").read_text(encoding="utf-8"))
    bm = BlindSolverManifest.model_validate(bm_raw)
    assert bm.schema_version == BLIND_INPUT_SCHEMA_VERSION
    for forbidden_key in ("seed", "preset", "tree", "oracle", "config_snapshot"):
        assert forbidden_key not in bm_raw

    # Check OUT01 was shuffled into L01..LM and never appears anywhere in solver_input/
    proto_truth = ProtoLexiconTruthFile.model_validate_json(
        (bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert proto_truth.schema_version == "synthphylo-truth-v1.1"
    assert "OUT01" in set(proto_truth.blind_leaf_id_map.values())
    assert all(k.startswith("L") for k in proto_truth.blind_leaf_id_map.keys())
    assert len(proto_truth.blind_leaf_id_map) == len(sim_bundle.phylogeny.leaf_ids)
    for fpath in (bundle_root / "solver_input").rglob("*"):
        if fpath.is_file():
            txt = fpath.read_text(encoding="utf-8")
            assert "OUT01" not in txt
            assert "tonal_sinosphere" not in txt.lower()
            assert "ETY_" not in txt
            assert "COG_" not in txt
            assert "POOL_" not in txt

    # Verify CLDF tables under solver_input/cldf/ have forbidden columns stripped
    ds = pycldf.Dataset.from_metadata(bundle_root / "solver_input" / "cldf" / "Wordlist-metadata.json")
    assert ds.validate()
    assert {c.name for c in ds["LanguageTable"].tableSchema.columns} == {"ID", "Name"}
    assert {c.name for c in ds["ParameterTable"].tableSchema.columns} == {"ID", "Name"}
    assert {c.name for c in ds["FormTable"].tableSchema.columns} == {
        "ID",
        "Language_ID",
        "Parameter_ID",
        "Form",
        "Segments",
    }
    assert "Etymon_ID" not in {c.name for c in ds["paradigms.csv"].tableSchema.columns}

    # Verify validate_bundle accepts the blind leaf bundle cleanly
    val_rep = validate_bundle(bundle_root)
    assert val_rep.ok, val_rep.errors

    # 3. Negative tampering checks: every single one of the 5 leakage vectors must be caught!
    # Vector 1: leaked .nwk tree under solver_input/
    t1 = tmp_path / "tamper_tree"
    shutil.copytree(bundle_root, t1)
    (t1 / "solver_input" / "tree.nwk").write_text("(L01,L02)N00;\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden tree file"):
        verify_zero_leakage_bundle(t1)

    # Vector 2: leaked cognates.csv under solver_input/cldf/
    t2 = tmp_path / "tamper_cognates"
    shutil.copytree(bundle_root, t2)
    (t2 / "solver_input" / "cldf" / "cognates.csv").write_text("ID,Form_ID,Cognateset_ID\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected file under solver_input/cldf/"):
        verify_zero_leakage_bundle(t2)

    # Vector 3: leaked _loan tag in solver_input/cldf/forms.csv
    t3 = tmp_path / "tamper_loan"
    shutil.copytree(bundle_root, t3)
    forms_path = t3 / "solver_input" / "cldf" / "forms.csv"
    forms_path.write_text(
        forms_path.read_text(encoding="utf-8").replace("_01,", "_loan01,", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="loan provenance tag"):
        verify_zero_leakage_bundle(t3)

    # Vector 4: leaked preset name in Wordlist-metadata.json dc:title
    t4 = tmp_path / "tamper_preset"
    shutil.copytree(bundle_root, t4)
    meta_path = t4 / "solver_input" / "cldf" / "Wordlist-metadata.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["dc:title"] = "SynthPhylo tonal_sinosphere wordlist"
    meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="preset name"):
        verify_zero_leakage_bundle(t4)

    # Vector 5: leaked vanished proto-phoneme in leaf_phoneme_classes.json
    t5 = tmp_path / "tamper_phoneme"
    shutil.copytree(gold_root, t5)
    lpc_path = t5 / "solver_input" / "leaf_phoneme_classes.json"
    lpc_obj = json.loads(lpc_path.read_text(encoding="utf-8"))
    lpc_obj["phonemes"].append(
        {"token": "q", "classes": [], "features": ["+dorsal"], "scope_node_ids": []}
    )
    lpc_path.write_text(json.dumps(lpc_obj, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="leaks non-leaf/unattested phonemes"):
        verify_zero_leakage_bundle(t5)

    # Extra check: leaked seed in blind_manifest.json rejected by extra='forbid'
    t6 = tmp_path / "tamper_seed"
    shutil.copytree(bundle_root, t6)
    bm_path = t6 / "solver_input" / "blind_manifest.json"
    bm_bad = json.loads(bm_path.read_text(encoding="utf-8"))
    bm_bad["seed"] = 77
    bm_path.write_text(json.dumps(bm_bad, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid solver_input/blind_manifest.json"):
        verify_zero_leakage_bundle(t6)

    def _rehash_blind_manifest(root: Path) -> None:
        manifest_path = root / "solver_input" / "blind_manifest.json"
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        obj["cldf_sha256"] = compute_cldf_dataset_sha256(root / "solver_input" / "cldf")
        manifest_path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")

    # Vector 6a: raw physical CSV ',Loan' header injection into forms.csv (with updated SHA-256!)
    t7 = tmp_path / "tamper_raw_csv_loan_col"
    shutil.copytree(bundle_root, t7)
    t7_forms = t7 / "solver_input" / "cldf" / "forms.csv"
    t7_lines = t7_forms.read_text(encoding="utf-8").splitlines()
    t7_patched = [t7_lines[0] + ",Loan"] + [ln + ",false" for ln in t7_lines[1:]]
    t7_forms.write_text("\n".join(t7_patched) + "\n", encoding="utf-8")
    _rehash_blind_manifest(t7)
    with pytest.raises(ValueError, match=r"forms\.csv contains forbidden columns.*Loan"):
        verify_zero_leakage_bundle(t7)

    # Vector 6b: raw physical CSV ',Etymon_ID' header injection into paradigms.csv (with updated SHA-256!)
    t8 = tmp_path / "tamper_raw_csv_etymon_col"
    shutil.copytree(bundle_root, t8)
    t8_par = t8 / "solver_input" / "cldf" / "paradigms.csv"
    t8_lines = t8_par.read_text(encoding="utf-8").splitlines()
    t8_patched = [t8_lines[0] + ",Etymon_ID"] + [ln + ",E01" for ln in t8_lines[1:]]
    t8_par.write_text("\n".join(t8_patched) + "\n", encoding="utf-8")
    _rehash_blind_manifest(t8)
    with pytest.raises(ValueError, match=r"paradigms\.csv contains forbidden columns.*Etymon_ID"):
        verify_zero_leakage_bundle(t8)

    # Vector 7: underscore-embedded OUT01 and N01 IDs in forms.csv (with updated SHA-256!)
    t9 = tmp_path / "tamper_underscore_out01"
    shutil.copytree(bundle_root, t9)
    t9_forms = t9 / "solver_input" / "cldf" / "forms.csv"
    t9_lines = t9_forms.read_text(encoding="utf-8").splitlines()
    first_cols = t9_lines[1].split(",")
    first_cols[0] = "F_OUT01_CONCEPT_001_01"
    t9_lines[1] = ",".join(first_cols)
    t9_forms.write_text("\n".join(t9_lines) + "\n", encoding="utf-8")
    _rehash_blind_manifest(t9)
    with pytest.raises(ValueError, match=r"outgroup label \(OUT#\)"):
        verify_zero_leakage_bundle(t9)

    t10 = tmp_path / "tamper_underscore_n01"
    shutil.copytree(bundle_root, t10)
    t10_forms = t10 / "solver_input" / "cldf" / "forms.csv"
    t10_lines = t10_forms.read_text(encoding="utf-8").splitlines()
    first_cols = t10_lines[1].split(",")
    first_cols[0] = "F_N01_CONCEPT_001_01"
    t10_lines[1] = ",".join(first_cols)
    t10_forms.write_text("\n".join(t10_lines) + "\n", encoding="utf-8")
    _rehash_blind_manifest(t10)
    with pytest.raises(ValueError, match=r"internal node label \(N#\)"):
        verify_zero_leakage_bundle(t10)

    # Vector 8: unexpected paradigms.csv on disk when manifest has include_paradigms=False
    exported_nopar = export_simulation_bundle(
        sim_bundle,
        tmp_path / "sim_nopar",
        blind_leaf_bundle=True,
        export_paradigms=False,
    )
    t11 = tmp_path / "tamper_unexpected_paradigms"
    shutil.copytree(exported_nopar.bundle_root, t11)
    (t11 / "solver_input" / "cldf" / "paradigms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Form,Segments\n",
        encoding="utf-8",
    )
    _rehash_blind_manifest(t11)
    with pytest.raises(ValueError, match=r"include_paradigms=False but paradigms\.csv exists"):
        verify_zero_leakage_bundle(t11)


def test_cross_repo_blind_leaf_bundle_to_cognate_reconstruction_eval(tmp_path: Path) -> None:
    """Live cross-repo contract: export --blind-leaf-bundle -> solver_input + truth + synthphylo-eval-v2."""
    cr_synth = pytest.importorskip("cognate_reconstruction.ingestion.synthphylo")
    cr_eval = pytest.importorskip("cognate_reconstruction.evaluation.synthphylo_eval")

    cfg = SimulationConfig.from_preset("standard", seed=2026, family_id="SYNTH_E2E_BLIND")
    cfg = SimulationConfig.model_validate(
        {
            **cfg.model_dump(mode="python"),
            "tree": {**cfg.tree.model_dump(mode="python"), "num_leaves": 5, "include_outgroup": True},
            "lexicon": {**cfg.lexicon.model_dump(mode="python"), "num_core_concepts": 16},
            "morphology": {**cfg.morphology.model_dump(mode="python"), "export_paradigms": True},
        }
    )
    sim = simulate_family(cfg)
    exported = export_simulation_bundle(
        sim,
        tmp_path,
        blind_leaf_bundle=True,
        export_paradigms=True,
    )
    bundle_root = exported.bundle_root

    # 1. Solver reads ONLY solver_input/ (tested both with and without paradigms!)
    wl_no_par = cr_synth.load_synthphylo_solver_input(bundle_root, include_paradigms=False)
    wl_par = cr_synth.load_synthphylo_solver_input(bundle_root, include_paradigms=True)
    assert wl_no_par.dataset_id == "SYNTH_E2E_BLIND"
    assert len(wl_no_par.taxa) == len(sim.phylogeny.leaf_ids)
    assert len(wl_no_par.concept_ids) == 16
    assert wl_no_par.include_paradigms is False and wl_no_par.paradigms == ()
    assert wl_par.include_paradigms is True

    # 2. Evaluator loads held-out truth/ and scores an honest flat polytomy cleanly
    truth = cr_synth.load_synthphylo_truth_bundle(bundle_root)
    assert truth.family_id == "SYNTH_E2E_BLIND"
    assert truth.proto_lexicons.schema_version == "synthphylo-truth-v1.1"
    assert "OUT01" in set(truth.blind_leaf_id_map.values())

    star_newick = "(" + ",".join(wl_no_par.taxon_ids) + ")Root;"
    sub = cr_eval.SynthPhyloRunSubmission(
        dataset_id="SYNTH_E2E_BLIND",
        inferred_newick=star_newick,
    )
    report = cr_eval.evaluate_synthphylo_reconstruction(truth, sub)
    assert report.schema_version in ("synthphylo-eval-v2", "synthphylo-eval-v2.1")
    assert report.phylogeny.unrooted_splits.precision == pytest.approx(1.0)
    assert report.cognacy_morphology_orthography.orthography_false_emendation_rate == pytest.approx(0.0)

