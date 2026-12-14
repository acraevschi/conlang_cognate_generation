"""Core foundation tests for package skeleton, CRN RNG, BIPA/Chao phonology, and strict schemas."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest

from conlang_cognate_generation import __version__
from conlang_cognate_generation.cli import main as cli_main
from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    ALL_CHAO_TONES,
    BASE_PHONEMES,
    BIPA_INVENTORY,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    apply_feature_delta,
    canonicalize_bipa_token,
    chao_tone_distance,
    default_chao_realization_table,
    feature_distance,
    format_chao_tone,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_valid_bipa_token,
    lookup_by_features,
    matches_feature_bundle,
    members_of_natural_class,
    natural_classes_for_symbol,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
    token_distance,
    validate_bipa_token,
)
from conlang_cognate_generation.rng import CANONICAL_SUBSYSTEMS, SeedHierarchy, derive_sha256_words
from conlang_cognate_generation.schemas import (
    EXPORTABLE_SCHEMA_MODELS,
    MANIFEST_SCHEMA_VERSION,
    ORACLE_SCHEMA_VERSION,
    PHONEME_CLASSES_SCHEMA_VERSION,
    TRUTH_SCHEMA_VERSION,
    AffixTonePolicy,
    BorrowingConfig,
    BoundarySlot,
    BranchRulesTruthFile,
    ChronologicalRuleTruth,
    ConceptNodeOracleRecord,
    DerivationEdge,
    DerivationTracesTruthFile,
    DerivedSyllable,
    EdgeTag,
    EvaluationRegime,
    EvaluationView,
    EventKind,
    EventsTruthFile,
    GenerationManifest,
    GeographyRateConfig,
    GoldEvidenceKind,
    IdentifiabilityFailureMode,
    IdentifiabilityOracleFile,
    InflectionalParadigm,
    Level0LexicalAssessment,
    LevelIFormReplayResult,
    LevelIIReferenceResult,
    LevelISlotReplayResult,
    LexemeEntry,
    LexiconConfig,
    LoanCognacyMode,
    Morph,
    MorphemeSliceTruth,
    MorphologyConfig,
    MorphologyProfile,
    MorphRole,
    NodeGeographyTruth,
    NoiseConfig,
    NoiseLevel,
    ParadigmCell,
    ParadigmRecoverabilityComparison,
    ParadigmTableTruth,
    PartOfSpeech,
    PhonemeClassDefinition,
    PhonemeClassFile,
    PhonemeEntrySpec,
    PhonologyConfig,
    PresetName,
    ProsodyToneConfig,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    RuleFamily,
    SandhiRegime,
    SegSlot,
    SimulationConfig,
    SimulationEventTruth,
    TargetValidity,
    ToneAuto,
    ToneDomain,
    ToneRegime,
    TreeConfig,
    ViewSliceSummary,
    ViewValidityRecord,
    WordForm,
    export_json_schemas,
    sample_open_simulation_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "conlang_cognate_generation"


# ---------------------------------------------------------------------------
# 1. Package Skeleton, Dual Licensing & Guardrails
# ---------------------------------------------------------------------------


def test_package_version_and_cli_placeholder() -> None:
    assert __version__ == "0.4.0"
    assert cli_main([]) == 0


def test_dual_license_files_and_attributions() -> None:
    code_license = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in code_license

    data_license = (SRC_ROOT / "data" / "priors" / "LICENSE-DATA").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in data_license
    assert "CC BY-NC-SA 3.0" in data_license
    for expected_source in (
        "Index Diachronica",
        "Pogostick Man",
        "chridd",
        "BDPROTO",
        "PHOIBLE 2.0",
        "CLTS",
        "Lexibank",
        "WOLD",
        "Concepticon",
        "CLICS³",
        "tono_db",
        "bambooforest/tono_db",
    ):
        assert expected_source in data_license, f"Missing attribution for {expected_source}"


def test_no_forbidden_imports_in_src() -> None:
    forbidden = {"lingpy", "scipy", "cognate_reconstruction"}
    for py_file in SRC_ROOT.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden, f"Forbidden import {node.module} in {py_file}"


# ---------------------------------------------------------------------------
# 2. Deterministic CRN RNG Hierarchy
# ---------------------------------------------------------------------------


def test_seed_hierarchy_crn_isolation_and_order_independence() -> None:
    h1 = SeedHierarchy(master_seed=123456)
    h2 = SeedHierarchy(master_seed=123456)

    # Baseline draws without touching noise or borrowing.
    tree_a = h1.generator("tree").random(8)
    proto_a = h1.generator("proto_lexicon", subkey="root_init").integers(0, 10_000, size=8)
    sc_a = h1.branch_generator("sound_change", "N0->N1", subkey="rules").normal(size=8)

    # Perturb h2 with unrelated noise/borrowing draws in a different order first.
    _ = h2.generator("noise", branch_id="L01").random(500)
    _ = h2.generator("borrowing", branch_id="N0->N2", subkey="contact").exponential(size=200)
    _ = h2.derive("noise", "L02", "slip", "extra").random(100)

    sc_b = h2.branch_generator("sound_change", "N0->N1", subkey="rules").normal(size=8)
    proto_b = h2.generator("proto_lexicon", subkey="root_init").integers(0, 10_000, size=8)
    tree_b = h2.generator("tree").random(8)

    assert np.array_equal(tree_a, tree_b)
    assert np.array_equal(proto_a, proto_b)
    assert np.array_equal(sc_a, sc_b)

    # Verify PCG64 backing.
    assert isinstance(h1.generator("tree").bit_generator, np.random.PCG64)

    # Distinct seeds produce distinct streams.
    h3 = SeedHierarchy(master_seed=123457)
    assert not np.array_equal(tree_a, h3.generator("tree").random(8))

    # Distinct branches and subkeys never collide.
    assert derive_sha256_words("a_b", "c") != derive_sha256_words("a", "b_c")
    assert h1.child_seed("sound_change", "N0->N1") != h1.child_seed("sound_change", "N0->N2")
    assert {"tree", "proto_lexicon", "sound_change", "borrowing", "noise"} <= CANONICAL_SUBSYSTEMS


def test_seed_hierarchy_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        SeedHierarchy(-1)
    with pytest.raises(TypeError):
        SeedHierarchy(True)  # type: ignore[arg-type]
    h = SeedHierarchy(0)
    with pytest.raises(ValueError):
        h.generator("   ")


# ---------------------------------------------------------------------------
# 3. Compositional BIPA/Chao Phonology Substrate
# ---------------------------------------------------------------------------


def test_bipa_inventory_size_and_100_percent_injectivity() -> None:
    assert len(FEATURE_NAMES) == 28
    assert len(BASE_PHONEMES) >= 95
    assert len(BIPA_INVENTORY) >= 500
    assert len(ALL_BIPA_SEGMENTS) == len(BIPA_INVENTORY)

    # Verify exact bijection between canonical BIPA symbols and 28-feature tuples.
    seen_vectors: dict[tuple[str, ...], str] = {}
    for sym, fv in BIPA_INVENTORY.items():
        assert sym == canonicalize_bipa_token(sym)
        assert is_valid_bipa_token(sym)
        assert fv.values not in seen_vectors, f"Collision between {seen_vectors[fv.values]} and {sym}"
        seen_vectors[fv.values] = sym
        assert lookup_by_features(fv) == sym


def test_bipa_canonicalization_and_strict_hygiene_validation() -> None:
    # Deterministic combining mark order + NFC composition
    assert canonicalize_bipa_token("a\u0303\u0324") == canonicalize_bipa_token("a\u0324\u0303")
    assert canonicalize_bipa_token("ã\u0324") == canonicalize_bipa_token("a\u0324\u0303")
    # Deterministic spacing modifier order
    assert canonicalize_bipa_token("kʷʰ") == canonicalize_bipa_token("kʰʷ")
    assert get_feature_vector("kʷʰ") == get_feature_vector("kʰʷ")
    # Tie-bar normalization
    assert canonicalize_bipa_token("t\u0361s") == "ts"
    assert canonicalize_bipa_token("k\u0361p") == "kp"
    # Voiceless sonorant ring placement normalization
    assert canonicalize_bipa_token("ŋ\u0325") == "ŋ\u030a"
    assert canonicalize_bipa_token("m\u030a") == "m\u0325"

    # Strict validator rejects forbidden tokens & DSL reserved characters
    invalid_tokens = [
        "",
        " ",
        "p a",
        "a\tb",
        "a/b",
        "Ø",
        "∅",
        "<?>",
        "+",
        "-",
        "p>b",
        "a_b",
        "#a",
        "{p,t}",
        "p,t",
        "$STOP",
        "!a",
        "a⁵⁵",
        "⁵⁵a",
    ]
    for bad in invalid_tokens:
        assert not is_valid_bipa_token(bad), f"Expected {bad!r} to be rejected"
        with pytest.raises(ValueError):
            validate_bipa_token(bad)

    assert is_boundary_token("+")
    assert is_boundary_token("-")
    assert not is_boundary_token("p")


def test_chao_tones_and_autosegments() -> None:
    assert len(ALL_CHAO_TONES) == 5 + 25 + 125
    for tone in ("⁵", "⁵⁵", "³⁵", "³³", "²¹", "⁵¹", "²¹⁴"):
        assert is_chao_tone_token(tone)
        assert is_valid_bipa_token(tone, allow_chao_tone=True)
        assert not is_valid_bipa_token(tone, allow_chao_tone=False)
        levels = parse_chao_tone(tone)
        assert format_chao_tone(levels) == tone

    assert not is_chao_tone_token("")
    assert not is_chao_tone_token("⁵⁵⁵⁵")
    assert not is_chao_tone_token("55")

    assert chao_tone_distance("⁵⁵", "⁵⁵") == 0.0
    assert 0.0 < chao_tone_distance("⁵⁵", "⁴⁴") < chao_tone_distance("⁵⁵", "¹¹")
    assert chao_tone_distance("³⁵", "⁵¹") == pytest.approx(chao_tone_distance("⁵¹", "³⁵"))

    # Tone autosegment normalization & realization
    assert normalize_tone_targets(("H", "H", "L"), max_targets=3) == ("H", "L")
    assert normalize_tone_targets(("M", "L", "H"), max_targets=2) == ("M", "H")
    table = default_chao_realization_table()
    assert realize_tone_autosegment(("M", "L", "H"), table) == "²¹⁴"
    assert realize_tone_autosegment(("H",), table) == "⁵⁵"


def test_feature_distance_delta_and_natural_classes() -> None:
    assert feature_distance("p", "p") == 0.0
    assert feature_distance("p", "b") == pytest.approx(feature_distance("b", "p"))
    assert 0.0 < feature_distance("p", "b") < feature_distance("p", "k") < feature_distance("p", "a")
    assert token_distance("⁵⁵", "p") == 1.0
    assert token_distance("+", "p") == 1.0

    # Exact O(1) feature delta transitions
    assert apply_feature_delta("p", {"voice": "+"}) == "b"
    assert apply_feature_delta("k", {"round": "+"}) == "kʷ"
    assert apply_feature_delta("a", {"long": "+"}) == "aː"
    assert apply_feature_delta("a", {"nasal": "+"}) == canonicalize_bipa_token("ã")
    assert apply_feature_delta("m", {"voice": "-"}) == "m\u0325"

    required_classes = (
        "STOP",
        "FRICATIVE",
        "AFFRICATE",
        "NASAL",
        "LIQUID",
        "GLIDE",
        "VOWEL",
        "FRONT_VOWEL",
        "BACK_VOWEL",
        "HIGH_VOWEL",
        "LOW_VOWEL",
        "ROUND_VOWEL",
        "LABIAL",
        "CORONAL",
        "DORSAL",
        "LARYNGEAL",
        "VOICED_OBSTRUENT",
        "VOICELESS_OBSTRUENT",
        "SONORANT",
    )
    for cls_name in required_classes:
        assert cls_name in STANDARD_NATURAL_CLASSES
        assert len(members_of_natural_class(cls_name)) > 0

    assert matches_feature_bundle("p", STANDARD_NATURAL_CLASSES["STOP"])
    assert matches_feature_bundle("p", STANDARD_NATURAL_CLASSES["LABIAL"])
    assert matches_feature_bundle("p", STANDARD_NATURAL_CLASSES["VOICELESS_OBSTRUENT"])
    assert not matches_feature_bundle("p", STANDARD_NATURAL_CLASSES["SONORANT"])
    assert "FRONT_VOWEL" in natural_classes_for_symbol("i")
    assert "HIGH_VOWEL" in natural_classes_for_symbol("i")
    assert "LARYNGEAL" in natural_classes_for_symbol("ʔ")
    assert "LARYNGEAL" in natural_classes_for_symbol("h")
    assert "VOWEL" not in natural_classes_for_symbol("j")
    assert "GLIDE" in natural_classes_for_symbol("j")


# ---------------------------------------------------------------------------
# 4. Strict Frozen Pydantic v2 Config, Word State, and Sidecar Schemas
# ---------------------------------------------------------------------------


def test_simulation_config_presets_and_strict_immutability() -> None:
    for preset in PresetName:
        cfg = SimulationConfig.from_preset(preset)
        assert cfg.preset is preset
        assert cfg.lexicon.total_proto_lexemes == cfg.lexicon.num_core_concepts * (
            1 + cfg.lexicon.latent_pool_multiplier
        )
        # JSON round-trip
        reloaded = SimulationConfig.model_validate_json(cfg.model_dump_json())
        assert reloaded == cfg

    # Verify specific typological defaults
    std = SimulationConfig.from_preset("standard")
    assert std.borrowing.lognormal_mu == pytest.approx(math.log(1.5))
    assert std.borrowing.lognormal_sigma == pytest.approx(1.0)
    assert std.noise.level is NoiseLevel.LIGHT_DEFAULT
    assert std.noise.leaf_word_noise_rate == pytest.approx(0.025)
    assert std.morphology.noun_paradigm_cells == 4
    assert std.morphology.verb_paradigm_cells == 5

    sinosphere = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE)
    assert sinosphere.morphology.profile is MorphologyProfile.ISOLATING
    assert sinosphere.morphology.noun_paradigm_cells == 1

    fusional = SimulationConfig.from_preset(PresetName.FUSIONAL_PARADIGMATIC)
    assert fusional.morphology.noun_paradigm_cells == 6
    assert fusional.morphology.verb_paradigm_cells == 6
    assert fusional.morphology.export_paradigms is True

    # Frozen, extra="forbid", strict=True
    with pytest.raises(ValidationError):
        std.seed = 999  # type: ignore[misc]
    with pytest.raises(ValidationError):
        SimulationConfig(seed="42")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SimulationConfig(unknown_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        MorphologyConfig(profile=MorphologyProfile.ISOLATING, noun_paradigm_cells=4, verb_paradigm_cells=4)
    with pytest.raises(ValidationError):
        NoiseConfig(level=NoiseLevel.STERILE, leaf_word_noise_rate=0.01)
    with pytest.raises(ValidationError):
        LexiconConfig(shift_prob_pool=0.5, shift_prob_compound=0.5, shift_prob_coinage=0.5)


def test_word_form_annotation_graph_tonal_serialization_and_paradigms() -> None:
    # Heterosyllabic resyllabification: p a t + i -> syllables [p a ⁵⁵] [t i ²¹]
    form = WordForm(
        form_id="F_N0_C001",
        variety_id="N0",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="s0", symbol="p", morph_id="m_root"),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_root"),
            SegSlot(slot_id="s2", symbol="t", morph_id="m_root"),
            SegSlot(slot_id="s3", symbol="i", morph_id="m_sfx"),
        ),
        boundaries=(
            BoundarySlot(
                boundary_id="b0",
                symbol="+",
                after_slot_index=2,
                left_morph_id="m_root",
                right_morph_id="m_sfx",
            ),
        ),
        morphs=(
            Morph(morph_id="m_root", etymon_id="ETY_001", role=MorphRole.ROOT),
            Morph(morph_id="m_sfx", etymon_id="ETY_SFX_01", role=MorphRole.SUFFIX),
        ),
        tones=(
            ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A"),
            ToneAuto(tone_id="t1", targets=("M", "L"), docked_nucleus_slot_id="s3", surface_chao="²¹", tone_category="B"),
        ),
        syllables=(
            DerivedSyllable(
                syllable_index=0,
                onset_slot_ids=("s0",),
                nucleus_slot_ids=("s1",),
                stressed=True,
                tone_id="t0",
            ),
            DerivedSyllable(
                syllable_index=1,
                onset_slot_ids=("s2",),
                nucleus_slot_ids=("s3",),
                stressed=False,
                tone_id="t1",
            ),
        ),
        etymon_id="ETY_001",
    )

    tokens = form.serialize_tokens()
    assert tokens == ("p", "a", "⁵⁵", "t", "+", "i", "²¹")
    slices = form.compute_morpheme_slices()
    assert slices == (
        ("m_root", 1, 4, ("p", "a", "⁵⁵", "t")),
        ("m_sfx", 6, 7, ("i", "²¹")),
    )

    # Build InflectionalParadigm & LexemeEntry
    paradigm = InflectionalParadigm(
        paradigm_id="PAR_N0_C001",
        variety_id="N0",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        stem_etymon_id="ETY_001",
        citation_cell_id="NOM.SG",
        cells=(
            ParadigmCell(cell_id="NOM.SG", features=("NOM", "SG"), is_citation=True, form=form),
        ),
    )
    entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(form,),
        paradigm=paradigm,
    )
    assert LexemeEntry.model_validate_json(entry.model_dump_json()) == entry

    # All required derivation edge tags exist
    for required_tag in (
        "COPY",
        "SUB",
        "DEL",
        "INS",
        "COAL",
        "SPLIT",
        "META",
        "TRANSPHON",
        "COMP_LEN",
        "REDOCK",
        "FUSION",
        "AFFIX",
        "COMPOUND",
        "ANALOGY",
        "CITATION_SHIFT",
        "SEM_SHIFT",
        "LOAN",
        "NOISE",
    ):
        assert EdgeTag(required_tag) in EdgeTag

    edge = DerivationEdge(
        edge_id="E001",
        branch_id="N0->N1",
        event_id="EV001",
        tag=EdgeTag.REDOCK,
        source_form_id="F_N0_C001",
        target_form_id="F_N1_C001",
        source_tone_ids=("t1",),
        target_tone_ids=("t0",),
    )
    assert DerivationEdge.model_validate_json(edge.model_dump_json()) == edge


def test_sidecars_manifest_truth_oracle_phoneme_classes_and_schema_export(tmp_path: Path) -> None:
    # 1. Manifest: zero latent-flag leakage & dataset_id == family_id
    manifest = GenerationManifest(
        generator_version=__version__,
        family_id="SYNTH_TEST_001",
        dataset_id="SYNTH_TEST_001",
        created_utc="2026-12-04T19:00:00Z",
        seed=42,
        preset=PresetName.GOLDEN_FIXTURE,
        prior_table_sha256={"diachronica_transitions.json": "a" * 64},
        cldf_files=("Wordlist-metadata.json", "languages.csv", "parameters.csv", "forms.csv", "cognates.csv"),
        num_leaves=6,
        num_concepts=40,
        num_forms=240,
    )
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    manifest_keys = set(manifest.model_dump().keys())
    for leaky_key in ("borrowing_rate", "noise_level", "true_loan_count", "coordinates", "is_tonal"):
        assert leaky_key not in manifest_keys
    with pytest.raises(ValidationError):
        GenerationManifest(
            generator_version=__version__,
            family_id="FAM_A",
            dataset_id="FAM_B",
            created_utc="2026-12-04T19:00:00Z",
            seed=1,
            preset=PresetName.STANDARD,
            cldf_files=("forms.csv",),
            num_leaves=4,
            num_concepts=10,
            num_forms=40,
        )

    # 2. Truth: tone-inclusive morpheme_slices & per-(regime, view) validity_by_view
    proto_form = ProtoFormTruth(
        form_id="PF_N0_C001",
        node_id="N0",
        concept_id="CONCEPT_001",
        tokens=("p", "a", "⁵⁵", "+", "t", "i", "²¹"),
        morpheme_slices=(
            MorphemeSliceTruth(
                morph_id="m_root",
                etymon_id="ETY_001",
                start_index=1,
                end_index=3,
                tokens=("p", "a", "⁵⁵"),
            ),
            MorphemeSliceTruth(
                morph_id="m_sfx",
                etymon_id="ETY_002",
                role=MorphRole.SUFFIX,
                start_index=5,
                end_index=7,
                tokens=("t", "i", "²¹"),
            ),
        ),
        etymon_id="ETY_001",
        gold_evidence_kind=GoldEvidenceKind.SYNTHETIC,
        validity_by_view=(
            ViewValidityRecord(
                regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                view=EvaluationView.RAW_TOKENS,
                validity=TargetValidity.UNDERDETERMINED,
                tie_alternatives=(("p", "a", "⁵⁵", "+", "t", "i", "²¹"), ("p", "a", "³³", "+", "t", "i", "²¹")),
            ),
            ViewValidityRecord(
                regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                view=EvaluationView.SEGMENTAL_ONLY,
                validity=TargetValidity.VALIDATED,
            ),
        ),
    )
    assert ProtoFormTruth.model_validate_json(proto_form.model_dump_json()) == proto_form

    # Reject uncovered standalone tone token (Patch P2e)
    with pytest.raises(ValidationError):
        ProtoFormTruth(
            form_id="PF_BAD",
            node_id="N0",
            concept_id="CONCEPT_001",
            tokens=("p", "a", "⁵⁵"),
            morpheme_slices=(
                MorphemeSliceTruth(
                    morph_id="m_root",
                    etymon_id="ETY_001",
                    start_index=1,
                    end_index=2,
                    tokens=("p", "a"),
                ),
            ),
            etymon_id="ETY_001",
        )

    proto_file = ProtoLexiconTruthFile(
        family_id="SYNTH_TEST_001",
        dataset_id="SYNTH_TEST_001",
        root_node_id="N0",
        newick="(L1:1.0,L2:1.0)N0;",
        node_geographies=(
            NodeGeographyTruth(
                node_id="N0",
                time_from_root_ky=0.0,
                x=0.0,
                y=0.0,
                isolation_score=0.0,
                branch_rate_multiplier=1.0,
            ),
        ),
        proto_forms=(proto_form,),
    )
    assert proto_file.schema_version == TRUTH_SCHEMA_VERSION

    rules_file = BranchRulesTruthFile(
        family_id="SYNTH_TEST_001",
        rules=(
            ChronologicalRuleTruth(
                rule_id="R001",
                branch_id="N0->L1",
                step_order=0,
                time_from_root_ky=0.4,
                rule_family=RuleFamily.LENITION,
                target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "voice": "-"},
                feature_delta={"voice": "+"},
                dsl_projection="$VOICELESS_STOP > $VOICED_STOP / $VOWEL _ $VOWEL",
                referenced_class_ids=("VOICELESS_STOP", "VOICED_STOP", "VOWEL"),
                affected_form_count=12,
            ),
        ),
    )
    assert BranchRulesTruthFile.model_validate_json(rules_file.model_dump_json()) == rules_file

    events_file = EventsTruthFile(
        family_id="SYNTH_TEST_001",
        events=(
            SimulationEventTruth(
                event_id="EV001",
                branch_id="N0->L1",
                step_order=0,
                time_from_root_ky=0.4,
                event_kind="sound_change",
                rule_id="R001",
                affected_concept_ids=("CONCEPT_001",),
            ),
        ),
    )
    assert EventsTruthFile.model_validate_json(events_file.model_dump_json()) == events_file

    traces_file = DerivationTracesTruthFile(family_id="SYNTH_TEST_001", edges=())
    assert traces_file.schema_version == TRUTH_SCHEMA_VERSION

    paradigm_file = ParadigmTableTruth(
        family_id="SYNTH_TEST_001",
        morphology_profile=MorphologyProfile.FUSIONAL,
        paradigms=(),
    )
    assert paradigm_file.schema_version == TRUTH_SCHEMA_VERSION

    # 3. Oracle: Level 0 + Level I (P1) + Level II (P4) + Paradigm comparison
    oracle = IdentifiabilityOracleFile(
        family_id="SYNTH_TEST_001",
        dataset_id="SYNTH_TEST_001",
        summaries=(
            ViewSliceSummary(
                regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                view=EvaluationView.RAW_TOKENS,
                subset="all_concepts",
                num_evaluated=40,
                level_0_etymon_identifiable_rate=0.95,
                level_i_exact_identifiable_rate=0.80,
                level_i_up_to_relabel_rate=0.88,
                level_i_consistent_tie_upper_bound=0.86,
                level_i_bayes_tie_expectation=0.83,
                level_ii_sankoff_exact_rate=0.72,
                level_ii_sankoff_mean_ned=0.14,
                level_ii_loo_ctmc_exact_rate=0.79,
                level_ii_loo_ctmc_mean_ned=0.09,
                level_ii_hoenigswald_mean=0.84,
                level_ii_directional_naturalness_mean=1.42,
                level_ii_bcubed_f1=0.91,
                paradigm_gain_exact_rate=0.06,
                failure_mode_counts={
                    IdentifiabilityFailureMode.IDENTIFIABLE: 32,
                    IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST: 3,
                },
                binomial_tie_calibration_pvalue=0.41,
            ),
        ),
        records=(
            ConceptNodeOracleRecord(
                node_id="N0",
                concept_id="CONCEPT_001",
                level_0=Level0LexicalAssessment(
                    etymon_identifiable=True,
                    num_competing_etymons=1,
                    etymon_tie_probability=1.0,
                    fully_cognate_across_children=True,
                    cognate_leaf_fraction=1.0,
                ),
                level_i_by_view=(
                    LevelIFormReplayResult(
                        view=EvaluationView.RAW_TOKENS,
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        candidate_inventory_size=28,
                        exact_fiber_size=2,
                        consistent_tie_upper_bound=0.5,
                        bayes_tie_expectation=0.5,
                        slot_results=(
                            LevelISlotReplayResult(
                                slot_index=1,
                                true_token="u",
                                fiber_size=2,
                                fiber_candidates=("u", "y"),
                                zero_reflex_trigger_count=1,
                                failure_mode=IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST,
                                split_ledger_separable=False,
                                natural_predicate_separable=False,
                            ),
                        ),
                        dominant_failure_modes=(
                            IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST,
                        ),
                        recommended_validity=TargetValidity.UNDERDETERMINED,
                    ),
                ),
                level_ii_by_view=(
                    LevelIIReferenceResult(
                        view=EvaluationView.RAW_TOKENS,
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        sankoff_exact_match=False,
                        sankoff_ned=0.25,
                        sankoff_predicted_tokens=("k", "y", "t"),
                        loo_ctmc_exact_match=True,
                        loo_ctmc_ned=0.0,
                        loo_ctmc_posterior_of_truth=0.61,
                        loo_ctmc_map_tokens=("k", "u", "t", "i"),
                        hoenigswald_split_free_score=0.75,
                        directional_naturalness_score=0.95,
                    ),
                ),
                paradigm_comparison=ParadigmRecoverabilityComparison(
                    citation_only_fiber_size=2,
                    with_paradigms_fiber_size=1,
                    citation_only_loo_ctmc_posterior=0.52,
                    with_paradigms_loo_ctmc_posterior=0.94,
                    paradigm_resolves_ambiguity=True,
                ),
            ),
        ),
    )
    assert oracle.schema_version == ORACLE_SCHEMA_VERSION
    assert IdentifiabilityOracleFile.model_validate_json(oracle.model_dump_json()) == oracle

    # 4. phoneme-classes-v1 contract verification
    pc_file = PhonemeClassFile(
        family_id="SYNTH_TEST_001",
        classes=(
            PhonemeClassDefinition(
                class_id="VOICELESS_STOP",
                features=("-syllabic", "-sonorant", "-continuant", "-voice"),
                members=("k", "p", "t", "p"),  # deduplicated & sorted
            ),
        ),
        phonemes=(
            PhonemeEntrySpec(
                token="a",
                classes=("VOWEL",),
                features=("+syllabic", "+low"),
            ),
        ),
    )
    assert pc_file.schema_version == PHONEME_CLASSES_SCHEMA_VERSION
    assert pc_file.classes[0].members == ("k", "p", "t")
    resolved = pc_file.resolved_classes()
    assert [c.class_id for c in resolved] == ["VOICELESS_STOP", "VOWEL"]
    assert PhonemeClassFile.model_validate_json(pc_file.model_dump_json()) == pc_file

    # Reject leading '$', double '__', and conflicting overlapping scopes
    with pytest.raises(ValidationError):
        PhonemeClassDefinition(class_id="$STOP", members=("p",))
    with pytest.raises(ValidationError):
        PhonemeClassDefinition(class_id="BAD__ID", members=("p",))
    with pytest.raises(ValidationError):
        PhonemeClassFile(
            classes=(
                PhonemeClassDefinition(class_id="STOP", members=("p", "t")),
                PhonemeClassDefinition(class_id="STOP", members=("p", "k"), scope_node_ids=("N1",)),
            )
        )

    # 5. JSON Schema export
    written = export_json_schemas(tmp_path / "schemas")
    assert set(written) == set(EXPORTABLE_SCHEMA_MODELS)
    for name, path in written.items():
        assert path.exists()
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        assert "properties" in parsed, f"Schema {name} missing top-level properties"


def test_schema_remediation_regressions_b3_b12_s5_s22() -> None:
    # S5: allow_inf_nan=False rejects NaN and +/-Inf across float fields
    with pytest.raises(ValidationError):
        TreeConfig(birth_rate=float("inf"))
    with pytest.raises(ValidationError):
        GeographyRateConfig(mu_0=float("nan"))
    with pytest.raises(ValidationError):
        NodeGeographyTruth(
            node_id="N0",
            time_from_root_ky=0.0,
            x=float("nan"),
            y=float("inf"),
            isolation_score=0.0,
            branch_rate_multiplier=1.0,
        )

    # S22: ORACLE_COGNACY regime exists
    assert EvaluationRegime.ORACLE_COGNACY == "oracle_cognacy"

    # B12: max_targets_per_tbu == 1 caps initial_tone_count at 5
    ok_tone = ProsodyToneConfig(initial_tonal=True, initial_tone_count=5, max_targets_per_tbu=1)
    assert ok_tone.initial_tone_count == 5
    with pytest.raises(ValidationError):
        ProsodyToneConfig(initial_tonal=True, initial_tone_count=6, max_targets_per_tbu=1)

    # Secondary config bounds: empty rule_family_alpha, inventory/homeostasis cross-bounds, NoiseConfig defaults
    with pytest.raises(ValidationError):
        PhonologyConfig(rule_family_alpha={})
    with pytest.raises(ValidationError):
        PhonologyConfig(consonant_inventory_min=50, vowel_inventory_min=20, homeostasis_max_inventory=65)
    noisy = NoiseConfig(level=NoiseLevel.FIELDWORK_NOISY)
    assert noisy.leaf_word_noise_rate == pytest.approx(0.080)
    sterile = NoiseConfig(level=NoiseLevel.STERILE)
    assert sterile.leaf_word_noise_rate == 0.0

    # B3: Cross-morpheme syllable coda NEVER causes root tone to jump across '-' or shatter slices
    cross_form = WordForm(
        form_id="F_N0_C002",
        variety_id="N0",
        concept_id="CONCEPT_002",
        slots=(
            SegSlot(slot_id="s0", symbol="p", morph_id="m_root"),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_root"),
            SegSlot(slot_id="s2", symbol="t", morph_id="m_sfx"),
        ),
        boundaries=(
            BoundarySlot(
                boundary_id="b0",
                symbol="-",
                after_slot_index=1,
                left_morph_id="m_root",
                right_morph_id="m_sfx",
            ),
        ),
        morphs=(
            Morph(morph_id="m_root", etymon_id="ETY_002", role=MorphRole.ROOT),
            Morph(morph_id="m_sfx", etymon_id="ETY_SFX_02", role=MorphRole.SUFFIX),
        ),
        tones=(
            ToneAuto(
                tone_id="t0",
                targets=("H",),
                docked_nucleus_slot_id="s1",
                surface_chao="⁵⁵",
                tone_category="A",
            ),
        ),
        syllables=(
            DerivedSyllable(
                syllable_index=0,
                onset_slot_ids=("s0",),
                nucleus_slot_ids=("s1",),
                coda_slot_ids=("s2",),
                stressed=True,
                tone_id="t0",
                heavy=True,
            ),
        ),
        etymon_id="ETY_002",
    )
    assert cross_form.serialize_tokens() == ("p", "a", "⁵⁵", "-", "t")
    assert cross_form.compute_morpheme_slices() == (
        ("m_root", 1, 3, ("p", "a", "⁵⁵")),
        ("m_sfx", 5, 5, ("t",)),
    )

    # S5: WordForm rejects duplicate boundary_id, misaligned boundary morphs, overlapping syllable slots, duplicate syl.tone_id
    with pytest.raises(ValidationError):
        WordForm(
            form_id="F_BAD_B",
            variety_id="N0",
            concept_id="CONCEPT_002",
            slots=(
                SegSlot(slot_id="s0", symbol="p", morph_id="m_root"),
                SegSlot(slot_id="s1", symbol="a", morph_id="m_sfx"),
            ),
            boundaries=(
                BoundarySlot(
                    boundary_id="b0",
                    symbol="-",
                    after_slot_index=0,
                    left_morph_id="m_sfx",  # wrong: slot[0] is m_root
                    right_morph_id="m_sfx",
                ),
            ),
            morphs=(
                Morph(morph_id="m_root", etymon_id="ETY_002", role=MorphRole.ROOT),
                Morph(morph_id="m_sfx", etymon_id="ETY_SFX_02", role=MorphRole.SUFFIX),
            ),
            etymon_id="ETY_002",
        )
    with pytest.raises(ValidationError):
        WordForm(
            form_id="F_BAD_SYL",
            variety_id="N0",
            concept_id="CONCEPT_002",
            slots=(
                SegSlot(slot_id="s0", symbol="a", morph_id="m_root"),
                SegSlot(slot_id="s1", symbol="i", morph_id="m_root"),
            ),
            morphs=(Morph(morph_id="m_root", etymon_id="ETY_002", role=MorphRole.ROOT),),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s0", surface_chao="⁵⁵"),
            ),
            syllables=(
                DerivedSyllable(syllable_index=0, nucleus_slot_ids=("s0",), tone_id="t0"),
                DerivedSyllable(syllable_index=1, nucleus_slot_ids=("s1",), tone_id="t0"),
            ),
            etymon_id="ETY_002",
        )

    # B3: ProtoFormTruth rejects duplicate morph_id across slices
    with pytest.raises(ValidationError):
        ProtoFormTruth(
            form_id="PF_DUP_MORPH",
            node_id="N0",
            concept_id="CONCEPT_002",
            tokens=("p", "a", "-", "t", "⁵⁵"),
            morpheme_slices=(
                MorphemeSliceTruth(morph_id="m_root", etymon_id="ETY_002", start_index=1, end_index=2, tokens=("p", "a")),
                MorphemeSliceTruth(morph_id="m_sfx", etymon_id="ETY_SFX", role=MorphRole.SUFFIX, start_index=4, end_index=4, tokens=("t",)),
                MorphemeSliceTruth(morph_id="m_root", etymon_id="ETY_002", start_index=5, end_index=5, tokens=("⁵⁵",)),
            ),
            etymon_id="ETY_002",
        )

    # B2: ProtoLexiconTruthFile carries optional blind maps & checks dataset_id == family_id
    pf_truth = ProtoLexiconTruthFile(
        family_id="FAM_X",
        dataset_id="FAM_X",
        root_node_id="N0",
        newick="(L1:1.0,L2:1.0)N0;",
        blind_cognateset_map={"COG_0001": "ETY_LOAN_001"},
        blind_form_id_map={"F_L1_C001_0": "F_L1_C001_loan0"},
    )
    assert pf_truth.blind_cognateset_map == {"COG_0001": "ETY_LOAN_001"}
    with pytest.raises(ValidationError):
        ProtoLexiconTruthFile(family_id="FAM_X", dataset_id="FAM_Y", root_node_id="N0", newick="(L1:1,L2:1)N0;")

    # S5: GenerationManifest forbids config_snapshot when blind_mode=True
    cfg = SimulationConfig.from_preset(PresetName.STANDARD)
    with pytest.raises(ValidationError):
        GenerationManifest(
            generator_version=__version__,
            family_id="SYNTH_BLIND_001",
            dataset_id="SYNTH_BLIND_001",
            created_utc="2026-12-04T19:00:00Z",
            seed=42,
            preset=PresetName.STANDARD,
            cldf_files=("forms.csv",),
            num_leaves=4,
            num_concepts=10,
            num_forms=40,
            blind_mode=True,
            config_snapshot=cfg,
        )
    nonblind = GenerationManifest(
        generator_version=__version__,
        family_id="SYNTH_BLIND_001",
        dataset_id="SYNTH_BLIND_001",
        created_utc="2026-12-04T19:00:00Z",
        seed=42,
        preset=PresetName.STANDARD,
        cldf_files=("forms.csv",),
        num_leaves=4,
        num_concepts=10,
        num_forms=40,
        blind_mode=False,
        config_snapshot=cfg,
    )
    assert nonblind.config_snapshot == cfg

    # S5: PhonemeClassFile catches conflicting scopes introduced via self.phonemes
    with pytest.raises(ValidationError):
        PhonemeClassFile(
            classes=(PhonemeClassDefinition(class_id="STOP", members=("p", "t")),),
            phonemes=(PhonemeEntrySpec(token="k", classes=("STOP",), scope_node_ids=("N1",)),),
        )

    # rng.py: branch_generator explicitly rejects None branch_id at runtime
    with pytest.raises(ValueError):
        SeedHierarchy(0).branch_generator("sound_change", None)  # type: ignore[arg-type]


def test_v02_open_preset_and_dynamic_config_sampler() -> None:
    assert PresetName.OPEN == "open"
    cfg_a = SimulationConfig.from_preset("open", seed=123)
    cfg_b = sample_open_simulation_config(seed=123)
    assert cfg_a == cfg_b
    assert cfg_a.preset is PresetName.OPEN
    assert cfg_a.prosody_tone.initial_tone_mode == "prior"
    assert cfg_a.prosody_tone.initial_tonal is False
    assert cfg_a.phonology.rule_rate_per_ky == pytest.approx(3.5)
    assert cfg_a.phonology.rule_rate_sigma_log == pytest.approx(0.35)
    assert cfg_a.phonology.natural_class_rule_probability == pytest.approx(0.45)
    assert cfg_a.phonology.dirichlet_concentration == pytest.approx(0.5)
    assert cfg_a.phonology.clade_dirichlet_drift_kappa == pytest.approx(15.0)
    assert cfg_a.phonology.target_word_length_segments == pytest.approx(5.0)
    assert cfg_a.geography_rate.piecewise_rate_epoch_ky == pytest.approx(1.25)
    assert cfg_a.lexicon.prefer_stable_core_for_small_lexicons is True
    assert cfg_a.borrowing.shared_turnover_coupling == pytest.approx(0.70)
    assert SimulationConfig.model_validate_json(cfg_a.model_dump_json()) == cfg_a

    # Continuous Layer-1 sampling spans morphology, stress, and geography without hard locks
    profiles = set()
    stresses = set()
    radii = set()
    for s in range(1, 41):
        c = sample_open_simulation_config(seed=s)
        profiles.add(c.morphology.profile)
        stresses.add(c.prosody_tone.stress_system)
        radii.add(c.geography_rate.domain_radius)
    assert profiles == {
        MorphologyProfile.ISOLATING,
        MorphologyProfile.AGGLUTINATIVE,
        MorphologyProfile.FUSIONAL,
    }
    assert len(stresses) >= 4
    assert len(radii) >= 20


def test_v02_tone_enums_and_prosody_backward_compatibility(tmp_path: Path) -> None:
    assert {r.value for r in ToneRegime} == {"atonal", "simple", "complex"}
    assert {d.value for d in ToneDomain} == {
        "none",
        "word_culminative",
        "word_melody",
        "syllable_privative",
        "omnisyllabic_contour",
    }
    assert {p.value for p in AffixTonePolicy} == {"toneless", "stem_spread", "default_low", "polar"}
    assert {s.value for s in SandhiRegime} == {
        "none",
        "meeussen_left",
        "meeussen_right",
        "right_dominant",
        "left_dominant",
    }
    assert EventKind.TONE_LOSS == "tone_loss"

    # SimulationEventTruth accepts both EventKind.TONE_LOSS and literal "tone_loss"
    ev_enum = SimulationEventTruth(
        event_id="EV_TL_1",
        branch_id="N0->N1",
        step_order=1,
        time_from_root_ky=1.2,
        event_kind=EventKind.TONE_LOSS,
    )
    ev_str = SimulationEventTruth(
        event_id="EV_TL_1",
        branch_id="N0->N1",
        step_order=1,
        time_from_root_ky=1.2,
        event_kind="tone_loss",
    )
    assert ev_enum == ev_str
    assert SimulationEventTruth.model_validate_json(ev_enum.model_dump_json()) == ev_enum

    # ProtoLexiconTruthFile optional node_tone_regimes / node_tone_domains
    pf = ProtoLexiconTruthFile(
        family_id="FAM_TONE",
        dataset_id="FAM_TONE",
        root_node_id="N0",
        newick="(L1:1.0,L2:1.0)N0;",
        node_tone_regimes={"N0": ToneRegime.SIMPLE, "L1": ToneRegime.ATONAL},
        node_tone_domains={"N0": ToneDomain.WORD_CULMINATIVE, "L1": ToneDomain.NONE},
    )
    assert ProtoLexiconTruthFile.model_validate_json(pf.model_dump_json()) == pf

    # Bare ProsodyToneConfig() stays atonal by default with unified CTMC defaults
    bare = ProsodyToneConfig()
    assert bare.initial_tone_mode == "atonal"
    assert bare.initial_tonal is False
    assert bare.initial_tone_count == 0
    assert bare.base_coda_tonogenesis_rate_per_ky == pytest.approx(0.036)
    assert bare.base_denovo_registrogenesis_rate_per_ky == pytest.approx(0.014)
    assert bare.base_secondary_split_rate_per_ky == pytest.approx(0.075)
    assert bare.base_tone_drift_rate_per_ky == pytest.approx(0.20)
    assert bare.base_tone_merger_rate_per_ky == pytest.approx(0.095)
    assert bare.base_tonoexodus_rate_per_ky == pytest.approx(0.032)
    assert bare.base_direct_tone_collapse_rate_per_ky == pytest.approx(0.005)
    assert bare.enforce_ocp_and_sandhi is True
    assert bare.enforce_checked_syllable_licensing is True
    assert bare.enforce_contour_crowding_simplification is True
    assert bare.keep_reduced_presyllables_toneless is True

    # Legacy initial_tonal=True <-> initial_tone_mode sync + JSON round-trip
    legacy_simple = ProsodyToneConfig(initial_tonal=True, initial_tone_count=2)
    assert legacy_simple.initial_tone_mode == "simple"
    assert legacy_simple.initial_tonal is True
    assert ProsodyToneConfig.model_validate_json(legacy_simple.model_dump_json()) == legacy_simple

    legacy_complex = ProsodyToneConfig(initial_tonal=True, initial_tone_count=4)
    assert legacy_complex.initial_tone_mode == "complex"
    assert legacy_complex.initial_tonal is True
    assert ProsodyToneConfig.model_validate_json(legacy_complex.model_dump_json()) == legacy_complex

    mode_simple = ProsodyToneConfig(initial_tone_mode="simple")
    assert mode_simple.initial_tonal is True
    assert mode_simple.initial_tone_count == 2
    assert ProsodyToneConfig.model_validate_json(mode_simple.model_dump_json()) == mode_simple

    mode_complex = ProsodyToneConfig(initial_tone_mode="complex")
    assert mode_complex.initial_tonal is True
    assert mode_complex.initial_tone_count == 4
    assert ProsodyToneConfig.model_validate_json(mode_complex.model_dump_json()) == mode_complex

    # Legacy zero & scaled probability mapping without double-scaling on JSON round-trip
    zero_tone = ProsodyToneConfig(tonogenesis_probability=0.0, registrogenesis_probability=0.0)
    assert zero_tone.base_coda_tonogenesis_rate_per_ky == 0.0
    assert zero_tone.base_denovo_registrogenesis_rate_per_ky == 0.0
    assert zero_tone.base_secondary_split_rate_per_ky == 0.0
    assert ProsodyToneConfig.model_validate_json(zero_tone.model_dump_json()) == zero_tone

    raised_tone = ProsodyToneConfig(tonogenesis_probability=0.80)
    assert raised_tone.base_coda_tonogenesis_rate_per_ky == pytest.approx(0.144)
    assert ProsodyToneConfig.model_validate_json(raised_tone.model_dump_json()) == raised_tone

    explicit_override = ProsodyToneConfig(
        tonogenesis_probability=0.0, base_coda_tonogenesis_rate_per_ky=0.05
    )
    assert explicit_override.base_coda_tonogenesis_rate_per_ky == pytest.approx(0.05)

    # Contradictory explicit combinations raise ValidationError
    with pytest.raises(ValidationError):
        ProsodyToneConfig(initial_tone_mode="atonal", initial_tonal=True)
    with pytest.raises(ValidationError):
        ProsodyToneConfig(initial_tone_mode="complex", initial_tonal=False)

    # Committed JSON schemas stay synchronized with Pydantic models
    fresh = export_json_schemas(tmp_path / "fresh_schemas")
    for name, fresh_path in fresh.items():
        repo_schema_path = REPO_ROOT / "schemas" / f"{name}.schema.json"
        assert repo_schema_path.exists()
        assert json.loads(repo_schema_path.read_text(encoding="utf-8")) == json.loads(
            fresh_path.read_text(encoding="utf-8")
        )


def test_v02_remediation_b5_s10_m4_prosody_config_validation_and_scaling() -> None:
    """B5/S10/M4: live-quantile CTMC defaults, decoupled secondary split scaling, cross-field checks."""
    from conlang_cognate_generation.schemas.config import _PRESET_BUILDERS

    # B5: calibrated live-quantile tonogenesis precondition defaults
    bare = ProsodyToneConfig()
    assert bare.min_laryngeal_coda_load == pytest.approx(0.012)
    assert bare.min_voiced_obstruent_onset_load == pytest.approx(0.03)

    # M4: unreachable _preset_open removed from _PRESET_BUILDERS
    assert PresetName.OPEN not in _PRESET_BUILDERS

    # S10(a): decoupled base_secondary_split_rate_per_ky scaling on presets & direct overrides
    iso = SimulationConfig.from_preset(PresetName.ICELANDIC_ISOLATE)
    assert iso.prosody_tone.base_secondary_split_rate_per_ky == pytest.approx(0.015)
    assert SimulationConfig.model_validate_json(iso.model_dump_json()) == iso

    fus = SimulationConfig.from_preset(PresetName.FUSIONAL_PARADIGMATIC)
    assert fus.prosody_tone.base_secondary_split_rate_per_ky == pytest.approx(0.020)
    assert SimulationConfig.model_validate_json(fus.model_dump_json()) == fus

    scaled = ProsodyToneConfig(
        registrogenesis_probability=0.03,
        base_denovo_registrogenesis_rate_per_ky=0.002,
    )
    assert scaled.base_secondary_split_rate_per_ky == pytest.approx(0.015)
    assert ProsodyToneConfig.model_validate_json(scaled.model_dump_json()) == scaled

    # S10(b): strict cross-field validation of (initial_tone_mode, initial_tone_count, initial_tone_domain)
    invalid_combos = [
        {"initial_tone_mode": "simple", "initial_tone_count": 8},
        {"initial_tone_mode": "complex", "initial_tone_count": 2},
        {"initial_tone_mode": "atonal", "initial_tone_count": 2},
        {"initial_tone_mode": "prior", "initial_tone_count": 4},
        {"initial_tone_mode": "atonal", "initial_tone_domain": ToneDomain.WORD_CULMINATIVE},
        {"initial_tone_mode": "simple", "initial_tone_domain": ToneDomain.NONE},
        {"initial_tone_mode": "simple", "initial_tone_domain": ToneDomain.OMNISYLLABIC_CONTOUR},
        {"initial_tone_mode": "complex", "initial_tone_domain": ToneDomain.NONE},
        {"initial_tone_mode": "complex", "initial_tone_domain": ToneDomain.WORD_CULMINATIVE},
        {"initial_tone_mode": "complex", "initial_tone_domain": ToneDomain.SYLLABLE_PRIVATIVE},
    ]
    for kwargs in invalid_combos:
        with pytest.raises(ValidationError):
            ProsodyToneConfig(**kwargs)


def test_v03_schemas_config_validators_presets_and_schema_sync(tmp_path: Path) -> None:
    # 1. Default values of all v0.3 config fields
    geo = GeographyRateConfig()
    assert geo.prestige_drift_sigma == pytest.approx(0.45)

    phon = PhonologyConfig()
    assert phon.initial_max_onset is None
    assert phon.initial_max_coda is None
    assert phon.syllable_drift_rate_per_ky == pytest.approx(0.18)
    assert phon.areal_phon_coupling_strength == pytest.approx(0.35)
    assert phon.linkage_window_ky == pytest.approx(0.35)
    assert phon.linkage_radius == pytest.approx(2.5)
    assert phon.linkage_sharing_prob == pytest.approx(0.35)

    pros = ProsodyToneConfig()
    assert pros.standalone_stress_shift_rate_per_ky == pytest.approx(0.14)

    morph = MorphologyConfig()
    assert morph.num_inflectional_classes == 2
    assert morph.class_migration_rate_per_ky == pytest.approx(0.22)
    assert morph.class_contagion_strength == pytest.approx(1.5)
    assert morph.grammaticalization_probability == pytest.approx(0.65)

    lex = LexiconConfig()
    assert lex.initial_derivation_rate == pytest.approx(0.0)
    assert lex.initial_colexification_rate == pytest.approx(0.0)
    assert lex.core_colex_shift_fraction == pytest.approx(0.12)
    assert lex.shift_prob_pool + lex.shift_prob_compound + lex.shift_prob_coinage == pytest.approx(1.0)

    borr = BorrowingConfig()
    assert borr.phonotactic_repair_mode == "auto"
    assert borr.marginal_phoneme_import_prob == pytest.approx(0.18)
    assert borr.marginal_phonologization_threshold == 3
    assert borr.prestige_asymmetry_strength == pytest.approx(0.85)
    assert borr.wanderwort_relay_prob == pytest.approx(0.22)

    # 2. ISOLATING num_inflectional_classes coercion & validation
    iso_auto = MorphologyConfig(
        profile=MorphologyProfile.ISOLATING,
        noun_paradigm_cells=1,
        verb_paradigm_cells=1,
    )
    assert iso_auto.num_inflectional_classes == 1
    assert MorphologyConfig.model_validate_json(iso_auto.model_dump_json()) == iso_auto

    iso_explicit_1 = MorphologyConfig(
        profile=MorphologyProfile.ISOLATING,
        noun_paradigm_cells=1,
        verb_paradigm_cells=1,
        num_inflectional_classes=1,
    )
    assert iso_explicit_1.num_inflectional_classes == 1

    with pytest.raises(ValidationError):
        MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            num_inflectional_classes=2,
        )
    with pytest.raises(ValidationError):
        MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            num_inflectional_classes=3,
        )
    with pytest.raises(ValidationError):
        MorphologyConfig(num_inflectional_classes=4)
    with pytest.raises(ValidationError):
        PhonologyConfig(initial_max_onset=0)
    with pytest.raises(ValidationError):
        PhonologyConfig(initial_max_coda=4)
    with pytest.raises(ValidationError):
        BorrowingConfig(phonotactic_repair_mode="invalid")  # type: ignore[arg-type]

    # 3. Preset tuning & JSON round-trip across all 7 presets + 30 open seeds
    fus = SimulationConfig.from_preset(PresetName.FUSIONAL_PARADIGMATIC)
    assert fus.morphology.num_inflectional_classes == 3
    assert fus.morphology.class_contagion_strength == pytest.approx(2.0)
    assert fus.morphology.class_migration_rate_per_ky == pytest.approx(0.28)
    assert fus.lexicon.initial_derivation_rate == pytest.approx(0.05)

    sprachbund = SimulationConfig.from_preset(PresetName.HIGH_CONTACT_SPRACHBUND)
    assert sprachbund.phonology.areal_phon_coupling_strength == pytest.approx(0.75)
    assert sprachbund.borrowing.wanderwort_relay_prob == pytest.approx(0.35)
    assert sprachbund.borrowing.marginal_phoneme_import_prob == pytest.approx(0.28)
    assert sprachbund.borrowing.prestige_asymmetry_strength == pytest.approx(1.10)

    icelandic = SimulationConfig.from_preset(PresetName.ICELANDIC_ISOLATE)
    assert icelandic.phonology.linkage_sharing_prob == pytest.approx(0.15)
    assert icelandic.phonology.areal_phon_coupling_strength == pytest.approx(0.10)

    for preset in PresetName:
        cfg = SimulationConfig.from_preset(preset)
        assert SimulationConfig.model_validate_json(cfg.model_dump_json()) == cfg

    valid_syllable_pairs = {(1, 0), (1, 1), (2, 1), (2, 2)}
    seen_syllable_pairs: set[tuple[int, int]] = set()
    seen_classes: set[int] = set()
    for s in range(1, 31):
        cfg = sample_open_simulation_config(seed=s)
        assert SimulationConfig.model_validate_json(cfg.model_dump_json()) == cfg
        assert cfg.lexicon.initial_colexification_rate == pytest.approx(0.04)
        expected_deriv = 0.0 if cfg.morphology.profile is MorphologyProfile.ISOLATING else 0.06
        assert cfg.lexicon.initial_derivation_rate == pytest.approx(expected_deriv)
        assert 0.15 <= cfg.phonology.areal_phon_coupling_strength <= 0.65
        assert 0.20 <= cfg.phonology.linkage_sharing_prob <= 0.50
        pair = (cfg.phonology.initial_max_onset, cfg.phonology.initial_max_coda)
        assert pair in valid_syllable_pairs
        seen_syllable_pairs.add((int(pair[0]), int(pair[1])))
        if cfg.morphology.profile is MorphologyProfile.ISOLATING:
            assert cfg.morphology.num_inflectional_classes == 1
        else:
            assert cfg.morphology.num_inflectional_classes in (2, 3)
        seen_classes.add(cfg.morphology.num_inflectional_classes)
    assert len(seen_syllable_pairs) >= 3
    assert seen_classes == {1, 2, 3}

    # 4. word_state & sidecars v0.3 extensions
    form = WordForm(
        form_id="F_N0_C001",
        variety_id="N0",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="s0", symbol="p", morph_id="m_root"),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_root"),
        ),
        morphs=(Morph(morph_id="m_root", etymon_id="ETY_001", role=MorphRole.ROOT),),
        etymon_id="ETY_001",
    )
    paradigm_default = InflectionalParadigm(
        paradigm_id="PAR_1",
        variety_id="N0",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        stem_etymon_id="ETY_001",
        citation_cell_id="NOM.SG",
        cells=(ParadigmCell(cell_id="NOM.SG", is_citation=True, form=form),),
    )
    assert paradigm_default.class_id == "default"
    paradigm_archaic = InflectionalParadigm(
        paradigm_id="PAR_2",
        variety_id="N0",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        class_id="cls_archaic",
        stem_etymon_id="ETY_001",
        citation_cell_id="NOM.SG",
        cells=(ParadigmCell(cell_id="NOM.SG", is_citation=True, form=form),),
    )
    assert paradigm_archaic.class_id == "cls_archaic"
    assert InflectionalParadigm.model_validate_json(paradigm_archaic.model_dump_json()) == paradigm_archaic

    geo_truth = NodeGeographyTruth(
        node_id="N0",
        time_from_root_ky=0.0,
        x=0.1,
        y=-0.2,
        isolation_score=0.3,
        branch_rate_multiplier=1.0,
        prestige_score=1.25,
    )
    assert NodeGeographyTruth(
        node_id="N1",
        time_from_root_ky=1.0,
        x=0.0,
        y=0.0,
        isolation_score=0.0,
        branch_rate_multiplier=1.0,
    ).prestige_score == 0.0
    assert NodeGeographyTruth.model_validate_json(geo_truth.model_dump_json()) == geo_truth

    rule_truth = ChronologicalRuleTruth(
        rule_id="R_LINK_1",
        branch_id="N0->N2",
        step_order=0,
        time_from_root_ky=0.25,
        rule_family=RuleFamily.LENITION,
        target_predicate={"voice": "-"},
        feature_delta={"voice": "+"},
        dsl_projection="$STOP > [+voice]",
        areal_source_branch_id="N0->N1",
        areal_source_rule_id="R_SRC_1",
        linkage_group_id="LINK_N0",
        linkage_origin_branch_id="N0->N1",
    )
    assert ChronologicalRuleTruth.model_validate_json(rule_truth.model_dump_json()) == rule_truth

    prosody_ev = SimulationEventTruth(
        event_id="EV_PROS_1",
        branch_id="N0->N1",
        step_order=2,
        time_from_root_ky=0.9,
        event_kind="prosody_shift",
        details={"previous_stress_system": "penultimate", "reanalyzed_stress_system": "initial"},
    )
    assert SimulationEventTruth.model_validate_json(prosody_ev.model_dump_json()) == prosody_ev

    proto_truth = ProtoLexiconTruthFile(
        family_id="FAM_V03",
        dataset_id="FAM_V03",
        root_node_id="N0",
        newick="(L1:1.0,L2:1.0)N0;",
        node_geographies=(geo_truth,),
        node_stress_systems={"N0": "penultimate", "L1": "initial"},
        node_syllable_grammars={"N0": {"max_onset": 2, "max_coda": 1}},
        node_marginal_inventories={"L1": ("f", "θ")},
    )
    assert ProtoLexiconTruthFile.model_validate_json(proto_truth.model_dump_json()) == proto_truth

    # 5. Committed JSON schemas stay synchronized with Pydantic models
    fresh = export_json_schemas(tmp_path / "fresh_schemas")
    for name, fresh_path in fresh.items():
        repo_schema_path = REPO_ROOT / "schemas" / f"{name}.schema.json"
        assert repo_schema_path.exists()
        assert json.loads(repo_schema_path.read_text(encoding="utf-8")) == json.loads(
            fresh_path.read_text(encoding="utf-8")
        )


def test_v04_morphology_config_validators_and_open_sampler_ei_balance(tmp_path: Path) -> None:
    """v0.4 MorphologyConfig fields/validators, JSON round-trip, and E-I-balanced open draws."""
    # 1. Default values of all v0.4 MorphologyConfig fields
    default_morph = MorphologyConfig()
    assert default_morph.paradigm_evolution_enabled is True
    assert default_morph.allow_isolating_grammaticalization is False
    assert default_morph.feature_gain_rate_per_ky == pytest.approx(0.28)
    assert default_morph.feature_loss_rate_per_ky == pytest.approx(0.24)
    assert default_morph.max_paradigm_cells == 10
    assert default_morph.e_i_coupling_strength == pytest.approx(0.90)
    assert default_morph.cell_count_analogy_exponent == pytest.approx(1.15)
    assert MorphologyConfig.model_validate_json(default_morph.model_dump_json()) == default_morph

    # 2. Non-isolating profiles accept 2..12 cells up to max_paradigm_cells and round-trip JSON
    for profile in (MorphologyProfile.AGGLUTINATIVE, MorphologyProfile.FUSIONAL):
        for n_cells in (2, 4, 6, 8, 10, 12):
            cfg_m = MorphologyConfig(
                profile=profile,
                noun_paradigm_cells=n_cells,
                verb_paradigm_cells=n_cells,
                max_paradigm_cells=max(10, n_cells),
                e_i_coupling_strength=1.1,
                cell_count_analogy_exponent=1.25,
            )
            assert cfg_m.noun_paradigm_cells == n_cells
            assert cfg_m.verb_paradigm_cells == n_cells
            assert MorphologyConfig.model_validate_json(cfg_m.model_dump_json()) == cfg_m

        # Reject 1 cell or >12 cells on non-isolating profiles
        with pytest.raises(ValidationError):
            MorphologyConfig(profile=profile, noun_paradigm_cells=1, verb_paradigm_cells=4)
        with pytest.raises(ValidationError):
            MorphologyConfig(profile=profile, noun_paradigm_cells=4, verb_paradigm_cells=1)
        with pytest.raises(ValidationError):
            MorphologyConfig(
                profile=profile,
                noun_paradigm_cells=13,
                verb_paradigm_cells=4,
                max_paradigm_cells=16,
            )

        # Reject noun/verb cells exceeding max_paradigm_cells
        with pytest.raises(ValidationError):
            MorphologyConfig(
                profile=profile,
                noun_paradigm_cells=11,
                verb_paradigm_cells=6,
                max_paradigm_cells=10,
            )
        with pytest.raises(ValidationError):
            MorphologyConfig(
                profile=profile,
                noun_paradigm_cells=6,
                verb_paradigm_cells=9,
                max_paradigm_cells=8,
            )

    # 3. ISOLATING still rejects > 1 cell at t = 0 (even when allow_isolating_grammaticalization=True)
    iso_gram = MorphologyConfig(
        profile=MorphologyProfile.ISOLATING,
        noun_paradigm_cells=1,
        verb_paradigm_cells=1,
        allow_isolating_grammaticalization=True,
        max_paradigm_cells=6,
    )
    assert iso_gram.num_inflectional_classes == 1
    assert iso_gram.allow_isolating_grammaticalization is True
    assert MorphologyConfig.model_validate_json(iso_gram.model_dump_json()) == iso_gram

    with pytest.raises(ValidationError):
        MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=2,
            verb_paradigm_cells=1,
            allow_isolating_grammaticalization=True,
        )
    with pytest.raises(ValidationError):
        MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=3,
            allow_isolating_grammaticalization=True,
        )

    # 4. Preset overrides & SimulationConfig JSON round-trip
    golden = SimulationConfig.from_preset(PresetName.GOLDEN_FIXTURE)
    assert golden.morphology.paradigm_evolution_enabled is False
    assert SimulationConfig.model_validate_json(golden.model_dump_json()) == golden

    sinosphere = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE)
    assert sinosphere.morphology.paradigm_evolution_enabled is False
    assert sinosphere.morphology.allow_isolating_grammaticalization is False
    assert SimulationConfig.model_validate_json(sinosphere.model_dump_json()) == sinosphere

    # 5. sample_open_simulation_config v0.4 E-I-balanced initial cells & isolating grammaticalization
    iso_draws = 0
    agg_2cls_cells: list[int] = []
    agg_3cls_cells: list[int] = []
    fus_2cls_cells: list[int] = []
    fus_3cls_cells: list[int] = []

    for s in range(1, 61):
        cfg_open = sample_open_simulation_config(seed=s)
        m = cfg_open.morphology
        assert m.paradigm_evolution_enabled is True
        assert SimulationConfig.model_validate_json(cfg_open.model_dump_json()) == cfg_open
        if m.profile is MorphologyProfile.ISOLATING:
            iso_draws += 1
            assert m.noun_paradigm_cells == 1
            assert m.verb_paradigm_cells == 1
            assert m.num_inflectional_classes == 1
            assert m.allow_isolating_grammaticalization is True
            assert m.max_paradigm_cells in (4, 5, 6)
        elif m.profile is MorphologyProfile.AGGLUTINATIVE:
            assert m.allow_isolating_grammaticalization is False
            assert m.max_paradigm_cells in (8, 10, 12)
            assert m.noun_paradigm_cells <= m.max_paradigm_cells
            assert m.verb_paradigm_cells <= m.max_paradigm_cells
            if m.num_inflectional_classes == 2:
                assert 4 <= m.noun_paradigm_cells <= 8
                assert 4 <= m.verb_paradigm_cells <= 8
                agg_2cls_cells.extend((m.noun_paradigm_cells, m.verb_paradigm_cells))
            else:
                assert m.num_inflectional_classes == 3
                assert 4 <= m.noun_paradigm_cells <= 6
                assert 4 <= m.verb_paradigm_cells <= 6
                agg_3cls_cells.extend((m.noun_paradigm_cells, m.verb_paradigm_cells))
        else:
            assert m.profile is MorphologyProfile.FUSIONAL
            assert m.allow_isolating_grammaticalization is False
            assert m.max_paradigm_cells in (8, 10, 12)
            assert m.noun_paradigm_cells <= m.max_paradigm_cells
            assert m.verb_paradigm_cells <= m.max_paradigm_cells
            if m.num_inflectional_classes == 3:
                assert 3 <= m.noun_paradigm_cells <= 5
                assert 3 <= m.verb_paradigm_cells <= 5
                fus_3cls_cells.extend((m.noun_paradigm_cells, m.verb_paradigm_cells))
            else:
                assert m.num_inflectional_classes == 2
                assert 3 <= m.noun_paradigm_cells <= 6
                assert 3 <= m.verb_paradigm_cells <= 6
                fus_2cls_cells.extend((m.noun_paradigm_cells, m.verb_paradigm_cells))

    assert iso_draws >= 5
    assert agg_2cls_cells and fus_3cls_cells
    assert any(c >= 7 for c in agg_2cls_cells), "Expected agglutinative 2-class draws to sample 7-8 cells"
    assert (sum(agg_2cls_cells) / len(agg_2cls_cells)) > (sum(fus_3cls_cells) / len(fus_3cls_cells))

    # 6. Committed JSON schemas remain in sync with v0.4 models
    fresh = export_json_schemas(tmp_path / "v04_schemas")
    for name, fresh_path in fresh.items():
        repo_schema_path = REPO_ROOT / "schemas" / f"{name}.schema.json"
        assert repo_schema_path.exists()
        assert json.loads(repo_schema_path.read_text(encoding="utf-8")) == json.loads(
            fresh_path.read_text(encoding="utf-8")
        )


