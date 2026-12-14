"""Tests for bundled empirical priors, SHA-256 verification, full-coverage default, optional holdouts, and BIPA validity."""

from __future__ import annotations

import hashlib
from importlib import resources
import json
import math
from pathlib import Path
import time

from pydantic import ValidationError
import pytest

from conlang_cognate_generation.phonology.features import (
    BIPA_INVENTORY,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    canonicalize_bipa_token,
    is_chao_tone_token,
    is_known_bipa_segment,
    is_valid_bipa_token,
)
from conlang_cognate_generation.priors import (
    PRIOR_TABLE_FILENAMES,
    BundledPriors,
    SegmentExposureEntry,
    get_prior_table_sha256,
    load_bundled_priors,
    rebuild_priors_cli_entry,
)
from conlang_cognate_generation.priors.loader import NaturalClassTransitionEntry
from conlang_cognate_generation.schemas import GenerationManifest, PartOfSpeech, PresetName, RuleFamily

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SUMMARY_PATH = REPO_ROOT / ".cache" / "diachronica_extractions" / "audit_summary.json"


def _assert_canonical_bipa(token: str, *, expected_syllabic: str | None = None) -> None:
    assert token in BIPA_INVENTORY, f"Token {token!r} missing from 737-segment BIPA_INVENTORY"
    assert is_known_bipa_segment(token), f"Token {token!r} failed is_known_bipa_segment"
    assert is_valid_bipa_token(token, allow_chao_tone=False), f"Token {token!r} failed validate"
    assert token == canonicalize_bipa_token(token), f"Token {token!r} is not canonical"
    if expected_syllabic is not None:
        assert BIPA_INVENTORY[token]["syllabic"] == expected_syllabic, (
            f"Token {token!r} has syllabic={BIPA_INVENTORY[token]['syllabic']!r}, expected {expected_syllabic!r}"
        )


def test_fast_load_caching_and_size_budget() -> None:
    load_bundled_priors.cache_clear()
    t0 = time.perf_counter()
    priors = load_bundled_priors(verify_sha256=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(priors, BundledPriors)
    assert elapsed_ms < 50.0, f"Cold prior load took {elapsed_ms:.2f} ms (budget < 50 ms)"
    assert load_bundled_priors(verify_sha256=True) is priors
    assert priors.manifest.total_bundle_bytes < 4 * 1024 * 1024


def test_sha256_verification_and_manifest_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    sha_map = get_prior_table_sha256()
    assert set(sha_map.keys()) == set(PRIOR_TABLE_FILENAMES)

    priors_pkg = resources.files("conlang_cognate_generation.data.priors")
    assert (priors_pkg / "LICENSE-DATA").is_file()
    for fname, expected_digest in sha_map.items():
        actual_digest = hashlib.sha256((priors_pkg / fname).read_bytes()).hexdigest()
        assert actual_digest == expected_digest

    # GenerationManifest accepts the bundled prior SHA-256 map directly
    manifest = GenerationManifest(
        generator_version="0.1.0",
        family_id="TEST_FAM_001",
        dataset_id="TEST_FAM_001",
        created_utc="2026-12-04T00:00:00Z",
        seed=42,
        preset=PresetName.STANDARD,
        prior_table_sha256=sha_map,
        cldf_files=("cldf/forms.csv",),
        num_leaves=4,
        num_concepts=50,
        num_forms=200,
    )
    assert manifest.prior_table_sha256 == sha_map

    # Tampering detection when verify_sha256=True
    from conlang_cognate_generation.priors import loader as loader_mod

    orig_read = loader_mod._read_prior_bytes

    def _tampered_read(filename: str) -> bytes:
        raw = orig_read(filename)
        if filename == "tonogenesis_priors.json":
            return raw + b" "
        return raw

    load_bundled_priors.cache_clear()
    monkeypatch.setattr(loader_mod, "_read_prior_bytes", _tampered_read)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundled_priors(verify_sha256=True)
    load_bundled_priors.cache_clear()


def test_full_coverage_default_and_meta_appendix_exclusion() -> None:
    priors = load_bundled_priors()
    # Default bundled priors use full cross-linguistic coverage (0 held-out datasets / clades)
    assert priors.manifest.held_out_datasets == ()
    assert priors.manifest.held_out_diachronica_clades == ()

    macros = priors.diachronica.dirichlet_rule_family.macro_families_used
    assert len(macros) == 40
    assert "Indo-European" in macros
    # Duplicate non-family META_APPENDIX must ALWAYS remain excluded even with 0 holdouts
    for forbidden in ("META_APPENDIX", "Vowel Shifts", "Most-Wanted Sound Changes"):
        assert forbidden not in macros

    counts = priors.diachronica.counts
    assert counts["total_cascades_all"] == 714
    assert counts["meta_appendix_cascades_excluded"] == 20
    assert counts["holdout_cascades_excluded"] == 0
    assert counts["non_holdout_cascades"] == 694
    assert (
        counts["non_holdout_cascades"]
        + counts["meta_appendix_cascades_excluded"]
        + counts["holdout_cascades_excluded"]
        == counts["total_cascades_all"]
    )
    assert counts["total_rules_all"] == 9201
    assert counts["meta_appendix_rules_excluded"] == 131
    assert counts["holdout_rules_excluded"] == 0
    assert counts["non_holdout_rules"] == 9070
    assert (
        counts["non_holdout_rules"]
        + counts["meta_appendix_rules_excluded"]
        + counts["holdout_rules_excluded"]
        == counts["total_rules_all"]
    )
    assert counts["natural_class_rules_matched"] == 1955

    # Full cross-linguistic database counts across ALL 5 tables (with loan/doubt hygiene still active)
    assert priors.inventory.bdproto.inventory_count == 226
    assert priors.inventory.phoible.inventory_count == 3020
    assert priors.phonotactic.dataset_count == 146
    assert priors.phonotactic.clean_segmented_forms == 2_465_535
    assert "full cross-linguistic" in priors.phonotactic.source
    assert "0 holdout-clade forms excluded" in priors.phonotactic.source
    assert priors.tonogenesis.event_count == 258
    assert priors.tonogenesis.holdout_clade_events_excluded == 0
    assert "unknown" not in priors.tonogenesis.trigger_type_probs
    assert "Broad" not in priors.tonogenesis.ordering_probs

    # Concept priors use full WOLD (41 languages), full Lexibank turnover, and full CLICS3
    concept_sources_blob = " | ".join(priors.concept.sources)
    for forbidden_src in ("Pagel-2007", "Holman-2008", "Tadmor-2009"):
        assert forbidden_src not in concept_sources_blob
    assert "WOLD full cross-linguistic (41 languages" in concept_sources_blob
    assert "Lexibank full cross-linguistic cognacy turnover" in concept_sources_blob
    assert "CLICS3 full cross-linguistic" in concept_sources_blob

    # S3: Exposure-denominator monotonicity strictly holds for 100% of segments (changed <= exposed)
    assert priors.diachronica.counts["exposure_anomaly_count"] == 0
    assert len(priors.diachronica.exposure_anomalies) == 0
    for seg, entry in priors.diachronica.segment_exposure.items():
        assert entry.changed_cascades <= entry.exposed_cascades, f"Exposure violation on {seg!r}"
        assert entry.changed_in_bound_inv <= entry.exposed_cascades, f"Bound inv violation on {seg!r}"
        assert not entry.anomaly_changed_gt_exposed, f"Unexpected anomaly flag on {seg!r}"
        if entry.exposure_ratio is not None:
            assert 0.0 <= entry.exposure_ratio <= 1.0 + 1e-6

    with pytest.raises(ValidationError):
        SegmentExposureEntry(
            exposed_cascades=3,
            changed_cascades=4,
            changed_in_bound_inv=3,
            exposure_ratio=1.33333,
            anomaly_changed_gt_exposed=True,
            smoothed_mutability=0.4,
        )

    # Local extracted-source audit when running inside dev checkout
    extracted_dir = REPO_ROOT / ".cache" / "extracted_sources"
    if (extracted_dir / "lexibank_phonotactics.json").exists():
        lex_raw = json.loads((extracted_dir / "lexibank_phonotactics.json").read_text(encoding="utf-8"))
        assert lex_raw["stats"]["holdout_datasets"] == []
        assert lex_raw["stats"]["holdout_languages_excluded"] == 0
        assert lex_raw["stats"]["filtered_holdout_clade_forms"] == 0
        assert lex_raw["stats"]["datasets_fully_excluded_by_glottolog"] == 0
        # Data-hygiene filters MUST remain active even with 0 holdouts
        assert lex_raw["stats"]["filtered_loan_flag"] > 0
        assert lex_raw["stats"]["filtered_slash_or_unk"] > 0
    if (extracted_dir / "concept_and_colex_priors.json").exists():
        con_raw = json.loads((extracted_dir / "concept_and_colex_priors.json").read_text(encoding="utf-8"))
        assert con_raw["wold_non_holdout_languages"] == 41
        assert con_raw["wold_holdout_languages_excluded"] == []
        assert con_raw["clics3_summary"]["wofam_holdout_excluded"] == 0


def test_optional_holdout_flags_filter_requested_clades() -> None:
    """Verify optional --holdout-clades matchers still exclude requested clades cleanly."""
    import importlib.util
    from types import SimpleNamespace

    compile_path = REPO_ROOT / "scripts" / "priors" / "compile_all_priors.py"
    extract_path = REPO_ROOT / "scripts" / "priors" / "extract_lexibank_and_open_priors.py"
    if not compile_path.is_file() or not extract_path.is_file():
        pytest.skip("prior compiler/extractor scripts not shipped in wheel")

    spec_c = importlib.util.spec_from_file_location("_test_compile_all_priors", compile_path)
    assert spec_c is not None and spec_c.loader is not None
    comp_mod = importlib.util.module_from_spec(spec_c)
    import sys

    sys.modules["_test_compile_all_priors"] = comp_mod
    spec_c.loader.exec_module(comp_mod)

    spec_e = importlib.util.spec_from_file_location("_test_extract_priors", extract_path)
    assert spec_e is not None and spec_e.loader is not None
    ext_mod = importlib.util.module_from_spec(spec_e)
    sys.modules["_test_extract_priors"] = ext_mod
    spec_e.loader.exec_module(ext_mod)

    # 1. CLI parsers default to empty holdouts and accept --holdout-clades / --holdout-datasets
    c_default = comp_mod.build_arg_parser().parse_args([])
    assert c_default.holdout_clades == ""
    assert c_default.holdout_datasets == ""
    c_custom = comp_mod.build_arg_parser().parse_args(
        ["--holdout-clades", "Indo-European,Polynesian", "--holdout-datasets", "iecor,walworthpolynesian"]
    )
    assert comp_mod.parse_csv_arg(c_custom.holdout_clades) == ("Indo-European", "Polynesian")
    assert comp_mod.parse_csv_arg(c_custom.holdout_datasets) == ("iecor", "walworthpolynesian")

    e_default = ext_mod.build_arg_parser().parse_args([])
    assert e_default.holdout_clades == ""
    assert e_default.holdout_datasets == ""

    # 2. Empty holdout spec allows real clades (IE, Polynesian, Malayo-Polynesian) but ALWAYS flags META_APPENDIX
    empty_spec = comp_mod.build_clade_holdout_spec(())
    ie_casc = SimpleNamespace(
        macro_family="Indo-European",
        ancestor_stage="Latin",
        daughter_stage="French",
        subfamily_path=["Indo-European", "Romance"],
    )
    poly_casc = SimpleNamespace(
        macro_family="Austronesian",
        ancestor_stage="Proto-Polynesian",
        daughter_stage="Hawaiian",
        subfamily_path=["Austronesian", "Polynesian"],
    )
    mp_casc = SimpleNamespace(
        macro_family="Austronesian",
        ancestor_stage="Proto-Malayo-Polynesian",
        daughter_stage="Malay",
        subfamily_path=["Austronesian", "Malayo-Polynesian"],
    )
    meta_casc = SimpleNamespace(
        macro_family="META_APPENDIX",
        ancestor_stage="Vowel Shifts",
        daughter_stage="Great Vowel Shift (English)",
        subfamily_path=["Vowel Shifts", "Great Vowel Shift (English)"],
    )

    assert comp_mod._is_meta_appendix_cascade(meta_casc) is True
    assert comp_mod._is_meta_appendix_cascade(ie_casc) is False
    assert comp_mod._is_holdout_cascade(ie_casc, empty_spec) is False
    assert comp_mod._is_holdout_cascade(poly_casc, empty_spec) is False
    assert comp_mod._is_holdout_cascade(mp_casc, empty_spec) is False

    # 3. Legacy 5-clade holdout spec excludes IE & Polynesian while preserving Malayo-Polynesian!
    legacy_spec = comp_mod.build_clade_holdout_spec(comp_mod.LEGACY_HELD_OUT_DIACHRONICA_CLADES)
    assert comp_mod._is_holdout_cascade(ie_casc, legacy_spec) is True
    assert comp_mod._is_holdout_cascade(poly_casc, legacy_spec) is True
    assert comp_mod._is_holdout_cascade(mp_casc, legacy_spec) is False

    # 4. Extractor Glottolog ancestry check obeys empty vs. populated holdout spec
    mini_tree = {
        "ie00": ("", "Indo-European"),
        "rom0": ("ie00", "Romance"),
        "fren": ("rom0", "French"),
        "ural": ("", "Uralic"),
        "finn": ("ural", "Finnish"),
    }
    ext_empty = ext_mod.build_clade_holdout_spec(())
    ext_ie = ext_mod.build_clade_holdout_spec(("Indo-European",))
    assert ext_mod._is_holdout_language("fren", mini_tree, "French", holdout_spec=ext_empty) is False
    assert ext_mod._is_holdout_language("fren", mini_tree, "French", holdout_spec=ext_ie) is True
    assert ext_mod._is_holdout_language("finn", mini_tree, "Finnish", holdout_spec=ext_ie) is False

    # 5. CLI _verify_priors_holdouts enforces declared holdouts dynamically and always rejects META_APPENDIX
    from conlang_cognate_generation.cli import _verify_priors_holdouts

    priors = load_bundled_priors()
    assert _verify_priors_holdouts(priors) == []
    fake_with_ie_holdout = SimpleNamespace(
        manifest=SimpleNamespace(
            held_out_diachronica_clades=("Indo-European",),
            prior_table_sha256=priors.manifest.prior_table_sha256,
        ),
        diachronica=priors.diachronica,
    )
    leaks = _verify_priors_holdouts(fake_with_ie_holdout)
    assert any("Indo-European" in msg for msg in leaks)

    # 6. Stale extracted cache detection prevents resetting holdouts -> full coverage from reusing filtered caches
    import tempfile

    from conlang_cognate_generation.priors.loader import _extracted_cache_matches_holdouts

    with tempfile.TemporaryDirectory() as tmpd:
        tdir = Path(tmpd)
        assert _extracted_cache_matches_holdouts(tdir) is False
        (tdir / "lexibank_phonotactics.json").write_text(
            json.dumps(
                {
                    "stats": {
                        "holdout_datasets": ["iecor"],
                        "holdout_clades": ["Indo-European"],
                        "filtered_holdout_clade_forms": 123,
                    }
                }
            ),
            encoding="utf-8",
        )
        (tdir / "concept_and_colex_priors.json").write_text(
            json.dumps(
                {
                    "wold_holdout_languages_excluded": ["English"],
                    "clics3_summary": {"wofam_holdout_excluded": 5},
                }
            ),
            encoding="utf-8",
        )
        assert _extracted_cache_matches_holdouts(tdir) is False
        assert (
            _extracted_cache_matches_holdouts(
                tdir, holdout_datasets=("iecor",), holdout_clades=("Indo-European",)
            )
            is True
        )
        (tdir / "lexibank_phonotactics.json").write_text(
            json.dumps(
                {
                    "stats": {
                        "holdout_datasets": [],
                        "holdout_clades": [],
                        "filtered_holdout_clade_forms": 0,
                    }
                }
            ),
            encoding="utf-8",
        )
        (tdir / "concept_and_colex_priors.json").write_text(
            json.dumps(
                {
                    "wold_holdout_languages_excluded": [],
                    "clics3_summary": {"wofam_holdout_excluded": 0},
                }
            ),
            encoding="utf-8",
        )
        assert _extracted_cache_matches_holdouts(tdir) is True


def test_canonical_bipa_and_chao_tokens_across_all_priors() -> None:
    priors = load_bundled_priors()

    # 1. diachronica_priors.json
    for seg in priors.diachronica.segment_exposure:
        _assert_canonical_bipa(seg)
    for fm, targets in priors.diachronica.segment_transitions.items():
        _assert_canonical_bipa(fm)
        for tm in targets:
            _assert_canonical_bipa(tm)
            assert fm != tm
    for seg in priors.diachronica.deletion_segments:
        _assert_canonical_bipa(seg)
    for seg in priors.diachronica.epenthesis_segments:
        _assert_canonical_bipa(seg)

    # 2. inventory_priors.json
    for src in (priors.inventory.bdproto, priors.inventory.phoible):
        assert src.core_consonant_anchors
        assert src.core_vowel_anchors
        for seg in src.core_consonant_anchors:
            _assert_canonical_bipa(seg, expected_syllabic="-")
        for seg in src.core_vowel_anchors:
            _assert_canonical_bipa(seg, expected_syllabic="+")

    for seg in priors.inventory.blended_anchor_weights["consonants"]:
        _assert_canonical_bipa(seg, expected_syllabic="-")
    for seg in priors.inventory.blended_anchor_weights["vowels"]:
        _assert_canonical_bipa(seg, expected_syllabic="+")

    # 3. phonotactic_priors.json
    pos_w = priors.phonotactic.positional_bipa_weights
    for seg in pos_w["consonants"]:
        _assert_canonical_bipa(seg, expected_syllabic="-")
    for seg in pos_w["vowels"]:
        _assert_canonical_bipa(seg, expected_syllabic="+")
    for key in ("initial", "medial", "final"):
        assert pos_w[key]
        for seg in pos_w[key]:
            _assert_canonical_bipa(seg)
    assert pos_w["tones"]
    for tone in pos_w["tones"]:
        assert is_chao_tone_token(tone), f"Invalid Chao tone {tone!r} in phonotactic_priors"

    # 4. tonogenesis_priors.json
    for tone in priors.tonogenesis.chao_tone_probs:
        assert is_chao_tone_token(tone), f"Invalid Chao tone {tone!r} in tonogenesis_priors"


def test_empirical_distributions_and_structural_coherence() -> None:
    priors = load_bundled_priors()

    # Dirichlet-Multinomial alpha_0 & cascade step transition matrix
    dirich = priors.diachronica.dirichlet_rule_family
    assert set(dirich.alpha_0.keys()) == set(RuleFamily)
    assert all(val > 0.0 for val in dirich.alpha_0.values())
    assert math.isclose(sum(dirich.mean_probs.values()), 1.0, abs_tol=1e-4)

    trans_mat = priors.diachronica.cascade_step_transition_matrix["transitions"]
    assert set(trans_mat.keys()) == {rf.value for rf in RuleFamily}
    for row in trans_mat.values():
        assert set(row.keys()) == {rf.value for rf in RuleFamily}
        assert math.isclose(sum(row.values()), 1.0, abs_tol=1e-4)

    # Phonotactics rates, normalized CV templates (S4), & O/M/N/C weights
    assert math.isclose(priors.phonotactic.synonymy_rate, 0.06880, abs_tol=1e-4)
    assert math.isclose(priors.phonotactic.split_cognate_rate, 0.07150, abs_tol=1e-4)
    assert math.isclose(sum(t.prob for t in priors.phonotactic.word_cv_templates), 1.0, abs_tol=1e-5)
    assert math.isclose(sum(t.prob for t in priors.phonotactic.morpheme_cv_templates), 1.0, abs_tol=1e-5)
    assert "0" not in priors.phonotactic.word_cv_length["probs"]
    assert priors.phonotactic.word_cv_length["summary"]["min"] >= 1.0
    omnc = priors.phonotactic.syllable_slot_weights
    assert omnc["onset_rate"] > 0.85
    assert 0.15 < omnc["coda_rate"] < 0.35
    assert math.isclose(omnc["coda_rate"] + omnc["open_syllable_rate"], 1.0, abs_tol=1e-5)

    # Concept priors & CLICS3 cluster graph (including S2 exact 0.0 borrowability preservation)
    assert priors.concept.wold_concept_count == 1814
    assert len(priors.concept.concepts) == 1814
    assert set(priors.concept.pos_class_distributions.keys()) == set(PartOfSpeech)
    assert sum(int(v["count"]) for v in priors.concept.pos_class_distributions.values()) == 1814
    assert math.isclose(
        sum(float(v["proportion"]) for v in priors.concept.pos_class_distributions.values()),
        1.0,
        abs_tol=1e-4,
    )
    assert len(priors.concept.cluster_adjacency) >= 25
    for nbrs in priors.concept.cluster_adjacency.values():
        assert math.isclose(sum(nbrs.values()), 1.0, abs_tol=1e-3)
    zero_borrow_concepts = [c for c in priors.concept.concepts if c.borrowability_b == 0.0]
    assert len(zero_borrow_concepts) >= 90, (
        f"Expected >= 90 exact 0.0 borrowability concepts (S2), got {len(zero_borrow_concepts)}"
    )
    for c in priors.concept.concepts:
        assert c.stability_gamma > 0.0
        assert 0.0 <= c.borrowability_b <= 1.0
    assert math.isclose(
        sum(c.stability_gamma for c in priors.concept.concepts) / len(priors.concept.concepts),
        1.0,
        abs_tol=1e-3,
    )

    # CLI verify entry point
    assert rebuild_priors_cli_entry(["--verify-only"]) == 0


def test_manifest_byte_count_and_file_record_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    from conlang_cognate_generation.priors import loader as loader_mod

    orig_read = loader_mod._read_prior_bytes
    manifest_obj = json.loads(orig_read("priors_manifest.json").decode("utf-8"))
    manifest_obj["files"]["tonogenesis_priors.json"]["bytes"] += 1
    bad_manifest_bytes = json.dumps(manifest_obj).encode("utf-8")

    def _bad_bytes_read(filename: str) -> bytes:
        if filename == "priors_manifest.json":
            return bad_manifest_bytes
        return orig_read(filename)

    load_bundled_priors.cache_clear()
    monkeypatch.setattr(loader_mod, "_read_prior_bytes", _bad_bytes_read)
    with pytest.raises(ValueError, match="bytes mismatch"):
        load_bundled_priors(verify_sha256=True)
    load_bundled_priors.cache_clear()


def test_audit_summary_matches_compiled_priors_when_present() -> None:
    if not AUDIT_SUMMARY_PATH.exists():
        pytest.skip("audit_summary.json is a local cache artifact not shipped in wheel")
    audit = json.loads(AUDIT_SUMMARY_PATH.read_text(encoding="utf-8"))
    checks = audit["checks"]
    assert checks["check_1_bijection_41_shards_9201_rules_13244_rows"] is True
    assert checks["check_2_zero_llm_glyph_nfc_parity_mismatches"] == 0
    assert checks["check_3_programmatic_holdout_enforcement"] is True
    assert checks["check_4_empirical_compilation_complete"] is True
    assert checks["check_5_audit_summary_emitted"] is True

    sample = audit["stratified_50_item_sample"]
    assert len(sample) == 50
    sample_families = {item["extracted_annotation"]["rule_family"] for item in sample}
    assert sample_families == {rf.value for rf in RuleFamily}


def test_natural_class_transitions_and_compact_bundle_budget() -> None:
    load_bundled_priors.cache_clear()
    priors = load_bundled_priors(verify_checksums=True)
    assert priors.manifest.total_bundle_bytes < int(1.2 * 1024 * 1024)

    nc_list = priors.diachronica.natural_class_transitions
    assert len(nc_list) >= 100
    assert priors.diachronica.counts["natural_class_transition_count"] == len(nc_list)

    ops = {entry.operation for entry in nc_list}
    assert ops == {"substitute", "delete"}
    assert math.isclose(sum(entry.weight for entry in nc_list), 1.0, abs_tol=1e-3)

    valid_features = set(FEATURE_NAMES)
    for entry in nc_list:
        assert entry.source_class_id in STANDARD_NATURAL_CLASSES
        if entry.left_class_id is not None:
            assert entry.left_class_id in STANDARD_NATURAL_CLASSES
        if entry.right_class_id is not None:
            assert entry.right_class_id in STANDARD_NATURAL_CLASSES
        assert set(entry.feature_delta) <= valid_features
        assert entry.raw_count > 0.0
        assert entry.weight > 0.0
        for src, dst in entry.sample_pairs:
            _assert_canonical_bipa(src)
            _assert_canonical_bipa(dst)
            assert src != dst

    # Schema rejects invalid class IDs and unknown feature keys
    with pytest.raises(ValidationError):
        NaturalClassTransitionEntry(
            rule_family=RuleFamily.LENITION,
            source_class_id="NOT_A_REAL_CLASS",
            operation="delete",
            raw_count=1.0,
            weight=0.01,
        )
    with pytest.raises(ValidationError):
        NaturalClassTransitionEntry(
            rule_family=RuleFamily.LENITION,
            source_class_id="STOP",
            operation="substitute",
            feature_delta={"not_a_feature": "+"},
            raw_count=1.0,
            weight=0.01,
        )

    # S11: Zero empty feature_delta on substitute entries & zero non-empty feature_delta on delete entries
    assert sum(1 for e in nc_list if e.operation == "substitute" and not e.feature_delta) == 0
    assert sum(1 for e in nc_list if e.operation == "delete" and bool(e.feature_delta)) == 0
    with pytest.raises(ValidationError):
        NaturalClassTransitionEntry(
            rule_family=RuleFamily.LENITION,
            source_class_id="STOP",
            operation="substitute",
            feature_delta={},
            raw_count=1.0,
            weight=0.01,
        )
    with pytest.raises(ValidationError):
        NaturalClassTransitionEntry(
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            source_class_id="STOP",
            operation="delete",
            feature_delta={"voice": "+"},
            raw_count=1.0,
            weight=0.01,
        )

