"""Comprehensive tests for the chronological simulation engine and multi-level v1 Identifiability Oracle."""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from conlang_cognate_generation.engine import (
    ExportedBundleResult,
    SimulationBundleData,
    export_simulation_bundle,
    simulate_family,
    write_bundle_to_dir,
)
from conlang_cognate_generation.export.sidecar_writer import build_proto_form_truth
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.oracle import (
    compute_identifiability_oracle,
    score_directional_naturalness,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import syllabify_word
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    EvaluationRegime,
    EvaluationView,
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    TargetValidity,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    GeographyRateConfig,
    LexiconConfig,
    MorphologyConfig,
    NoiseConfig,
    OracleConfig,
    PhonologyConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.sidecars import (
    BranchRulesTruthFile,
    EventsTruthFile,
    IdentifiabilityFailureMode,
    ParadigmTableTruth,
    ProtoLexiconTruthFile,
    SimulationEventTruth,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    InflectionalParadigm,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    WordForm,
)
from conlang_cognate_generation.tree.phylo import PhyloEdge, PhyloNode, SimulatedPhylogeny


# ---------------------------------------------------------------------------
# Synthetic Miniature Fixture Builders for Oracle Theorems
# ---------------------------------------------------------------------------


def _make_four_leaf_phylogeny() -> SimulatedPhylogeny:
    """Deterministic 4-leaf symmetric binary tree: ((L01:1.5,L02:1.5)N01:1.0,(L03:1.5,L04:1.5)N02:1.0)N00;"""
    nodes = (
        PhyloNode(node_id="N00", parent_id=None, children_ids=("N01", "N02"), time_from_root_ky=0.0, is_leaf=False, is_root=True, depth=0),
        PhyloNode(node_id="N01", parent_id="N00", children_ids=("L01", "L02"), time_from_root_ky=1.0, is_leaf=False, is_root=False, depth=1),
        PhyloNode(node_id="L01", parent_id="N01", children_ids=(), time_from_root_ky=2.5, is_leaf=True, is_root=False, depth=2),
        PhyloNode(node_id="L02", parent_id="N01", children_ids=(), time_from_root_ky=2.5, is_leaf=True, is_root=False, depth=2),
        PhyloNode(node_id="N02", parent_id="N00", children_ids=("L03", "L04"), time_from_root_ky=1.0, is_leaf=False, is_root=False, depth=1),
        PhyloNode(node_id="L03", parent_id="N02", children_ids=(), time_from_root_ky=2.5, is_leaf=True, is_root=False, depth=2),
        PhyloNode(node_id="L04", parent_id="N02", children_ids=(), time_from_root_ky=2.5, is_leaf=True, is_root=False, depth=2),
    )
    edges = (
        PhyloEdge(branch_id="N00->N01", parent_id="N00", child_id="N01", t_start_ky=0.0, t_end_ky=1.0, duration_ky=1.0, is_terminal=False),
        PhyloEdge(branch_id="N01->L01", parent_id="N01", child_id="L01", t_start_ky=1.0, t_end_ky=2.5, duration_ky=1.5, is_terminal=True),
        PhyloEdge(branch_id="N01->L02", parent_id="N01", child_id="L02", t_start_ky=1.0, t_end_ky=2.5, duration_ky=1.5, is_terminal=True),
        PhyloEdge(branch_id="N00->N02", parent_id="N00", child_id="N02", t_start_ky=0.0, t_end_ky=1.0, duration_ky=1.0, is_terminal=False),
        PhyloEdge(branch_id="N02->L03", parent_id="N02", child_id="L03", t_start_ky=1.0, t_end_ky=2.5, duration_ky=1.5, is_terminal=True),
        PhyloEdge(branch_id="N02->L04", parent_id="N02", child_id="L04", t_start_ky=1.0, t_end_ky=2.5, duration_ky=1.5, is_terminal=True),
    )
    return SimulatedPhylogeny(
        root_id="N00",
        ingroup_root_id="N00",
        root_depth_ky=2.5,
        total_depth_ky=2.5,
        include_outgroup=False,
        nodes=nodes,
        edges=edges,
        ingroup_leaf_ids=("L01", "L02", "L03", "L04"),
        outgroup_leaf_ids=(),
        leaf_ids=("L01", "L02", "L03", "L04"),
        internal_node_ids=("N00", "N01", "N02"),
    )


def _make_word_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    segments: tuple[str, ...],
    cell_id: str = "citation",
    suffix_segments: tuple[str, ...] = (),
    suffix_etymon_id: str = "ETY_AFFIX_GEN",
) -> WordForm:
    root_mid = f"M_{form_id}_root"
    slots: list[SegSlot] = [
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=root_mid,
            origin_etymon_id=etymon_id,
        )
        for i, sym in enumerate(segments)
    ]
    morphs: list[Morph] = [Morph(morph_id=root_mid, etymon_id=etymon_id, role=MorphRole.ROOT)]
    boundaries: list[BoundarySlot] = []
    if suffix_segments:
        aff_mid = f"M_{form_id}_aff"
        morphs.append(Morph(morph_id=aff_mid, etymon_id=suffix_etymon_id, role=MorphRole.SUFFIX))
        boundaries.append(
            BoundarySlot(
                boundary_id=f"B_{form_id}_0",
                symbol="-",
                after_slot_index=len(slots) - 1,
                left_morph_id=root_mid,
                right_morph_id=aff_mid,
            )
        )
        for j, asym in enumerate(suffix_segments):
            slots.append(
                SegSlot(
                    slot_id=f"S_{form_id}_aff_{j}",
                    symbol=asym,
                    morph_id=aff_mid,
                    origin_etymon_id=suffix_etymon_id,
                )
            )
    form = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=tuple(slots),
        boundaries=tuple(boundaries),
        morphs=tuple(morphs),
        etymon_id=etymon_id,
    )
    return syllabify_word(form)


def _evolve_along_tree(
    phylo: SimulatedPhylogeny,
    root_forms: dict[str, WordForm],
    rules_by_branch: dict[str, tuple[ExecutableSoundRule, ...]],
    tone_maps_by_node: dict[str, dict[str, str]] | None = None,
    prosody_cfg: ProsodyToneConfig | None = None,
) -> tuple[dict[str, dict[str, WordForm]], list[WordForm]]:
    p_cfg = prosody_cfg or ProsodyToneConfig()
    node_forms: dict[str, dict[str, WordForm]] = {phylo.root_id: dict(root_forms)}
    for edge in phylo.preorder_edges():
        parent_map = node_forms[edge.parent_id]
        child_map: dict[str, WordForm] = {}
        tmap = (tone_maps_by_node or {}).get(edge.child_id, {})
        for cid, pform in parent_map.items():
            cur = pform.model_copy(
                update={
                    "form_id": f"F_{edge.child_id}_{cid}",
                    "variety_id": edge.child_id,
                }
            )
            for rule in rules_by_branch.get(edge.branch_id, ()):
                cur, _, _ = apply_rule_to_form(
                    cur,
                    rule,
                    prosody_cfg=p_cfg,
                    tone_map=dict(tmap),
                    branch_id=edge.branch_id,
                )
            child_map[cid] = cur
        node_forms[edge.child_id] = child_map
    leaf_forms = [
        node_forms[lid][cid]
        for lid in phylo.leaf_ids
        for cid in sorted(node_forms[lid])
    ]
    return node_forms, leaf_forms


# ---------------------------------------------------------------------------
# 1. Full Preset Simulation, Bundle Export, Validation & Performance Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset",
    [
        PresetName.STANDARD,
        PresetName.ICELANDIC_ISOLATE,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    ],
)
def test_presets_simulate_export_and_validate(tmp_path: Path, preset: PresetName) -> None:
    """All 5 major typological presets simulate, export, and pass strict validate_bundle."""
    cfg = SimulationConfig.from_preset(
        preset,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
        lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=2),
        emit_workbench_payload=(preset is PresetName.STANDARD),
    )
    bundle = simulate_family(cfg)
    assert isinstance(bundle, SimulationBundleData)
    assert bundle.oracle is not None
    assert len(bundle.oracle.summaries) == 18
    assert all(len(pf.validity_by_view) == 9 for pf in bundle.proto_lexicons.proto_forms)
    assert len(bundle.leaf_forms) >= 6 * 24

    res = export_simulation_bundle(bundle, tmp_path)
    assert isinstance(res, ExportedBundleResult)
    assert res.bundle_root == tmp_path / cfg.family_id
    assert res.validation_report.ok, f"Validation errors: {res.validation_report.errors}"

    if preset is PresetName.STANDARD:
        assert res.workbench_result is not None
        assert res.workbench_result.payload_path.is_file()
    if preset is PresetName.FUSIONAL_PARADIGMATIC:
        assert res.cldf_result.has_paradigms_table is True
        assert res.cldf_result.num_paradigm_rows > 0
        assert any(rec.paradigm_comparison is not None for rec in bundle.oracle.records)


def test_standard_12_leaf_100_concept_runtime_and_validity(tmp_path: Path) -> None:
    """Standard 12-leaf x 100-concept family including full oracle completes cleanly in <15s."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    t0 = time.perf_counter()
    bundle = simulate_family(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Standard 12x100 simulation + full oracle took {elapsed:.2f}s (limit 15.0s)"
    assert bundle.oracle is not None
    assert len(bundle.phylogeny.leaf_ids) == 12
    assert len(bundle.oracle.summaries) == 18
    for summary in bundle.oracle.summaries:
        assert summary.level_0_etymon_identifiable_rate + 1e-12 >= summary.level_i_exact_identifiable_rate

    exported = export_simulation_bundle(bundle, tmp_path)
    assert exported.validation_report.ok, f"Errors: {exported.validation_report.errors}"


def test_expose_geography_in_truth_toggle() -> None:
    """expose_geography_in_truth=False omits node_geographies while keeping simulation valid."""
    cfg_on = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_GEO_ON",
        tree=TreeConfig(num_leaves=5, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=15, latent_pool_multiplier=2),
        geography_rate=GeographyRateConfig(expose_geography_in_truth=True),
        oracle=OracleConfig(enabled=False),
    )
    cfg_off = cfg_on.model_copy(
        update={
            "family_id": "SYNTH_GEO_OFF",
            "geography_rate": cfg_on.geography_rate.model_copy(
                update={"expose_geography_in_truth": False}
            ),
        }
    )
    b_on = simulate_family(cfg_on)
    b_off = simulate_family(cfg_off)
    assert len(b_on.proto_lexicons.node_geographies) == len(b_on.phylogeny.nodes)
    assert b_off.proto_lexicons.node_geographies == ()


# ---------------------------------------------------------------------------
# 2. Byte-Identical Determinism & Strict CRN Isolation Tests
# ---------------------------------------------------------------------------


def test_byte_identical_seed_determinism(tmp_path: Path) -> None:
    """Identical seed + fixed created_utc produces byte-for-byte identical bundles."""
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_DET_001",
        seed=777,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=2),
        emit_workbench_payload=True,
    )
    b1 = simulate_family(cfg)
    b2 = simulate_family(cfg)

    r1 = write_bundle_to_dir(b1, tmp_path / "run1" / cfg.family_id, created_utc="2026-01-01T00:00:00Z")
    r2 = write_bundle_to_dir(b2, tmp_path / "run2" / cfg.family_id, created_utc="2026-01-01T00:00:00Z")
    assert r1.validation_report.ok
    assert r2.validation_report.ok
    assert r1.cldf_result.dataset_sha256 == r2.cldf_result.dataset_sha256

    rel_paths = [
        "generation_manifest.json",
        "phoneme_classes.json",
        "identifiability_oracle.json",
        "tree.nwk",
        "tree_dataset_scoped.nwk",
        "truth/proto_lexicons.json",
        "truth/branch_rules.json",
        "truth/events.json",
        "truth/derivation_traces.json",
        "truth/paradigms.json",
        f"workbench/{cfg.family_id}.payload.json",
    ]
    for rel in rel_paths:
        p1 = r1.bundle_root / rel
        p2 = r2.bundle_root / rel
        assert p1.read_bytes() == p2.read_bytes(), f"Non-deterministic bytes in {rel}"


def test_crn_invariance_toggling_noise_and_borrowing() -> None:
    """Toggling noise.level or borrowing.enabled NEVER perturbs tree/geo/proto/rules/morph/lexrep."""
    base_cfg = SimulationConfig(
        family_id="SYNTH_CRN_001",
        seed=12345,
        tree=TreeConfig(num_leaves=8, root_depth_ky=3.5),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=2),
        borrowing=BorrowingConfig(enabled=True),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    cfg_noisy = base_cfg.model_copy(
        update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)}
    )
    cfg_no_borrow = base_cfg.model_copy(
        update={"borrowing": base_cfg.borrowing.model_copy(update={"enabled": False})}
    )

    b_sterile = simulate_family(base_cfg)
    b_noisy = simulate_family(cfg_noisy)
    b_no_borrow = simulate_family(cfg_no_borrow)

    for other in (b_noisy, b_no_borrow):
        assert b_sterile.phylogeny == other.phylogeny
        assert b_sterile.geography.to_geography_truth() == other.geography.to_geography_truth()
        assert b_sterile.node_forms_by_node["N00"] == other.node_forms_by_node["N00"]
        assert b_sterile.executable_rules_by_branch == other.executable_rules_by_branch
        assert b_sterile.branch_rules == other.branch_rules

        vert_kinds = {"sound_change", "tonogenesis", "tone_drift", "morphology", "semantic_shift"}
        ev_base = [e.event_id for e in b_sterile.events.events if e.event_kind in vert_kinds]
        ev_other = [e.event_id for e in other.events.events if e.event_kind in vert_kinds]
        assert ev_base == ev_other

    # Verify noise toggle genuinely changes leaf noise counts.
    assert sum(1 for f in b_sterile.leaf_forms if f.has_noise) == 0
    assert sum(1 for f in b_noisy.leaf_forms if f.has_noise) > 0

    # Verify borrowing toggle genuinely eliminates loans when disabled.
    assert sum(1 for e in b_no_borrow.events.events if e.event_kind == "borrowing") == 0
    assert sum(1 for f in b_no_borrow.leaf_forms if f.is_loan) == 0


# ---------------------------------------------------------------------------
# 3. Targeted Multi-Level Identifiability Oracle Theorem Tests
# ---------------------------------------------------------------------------


def test_oracle_theorem_pan_clade_merger() -> None:
    """Theorem (a): Pan-clade merger *p > f (with both p, f in N00) -> PAN_CLADE_MERGER + tie_alternatives."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_MERGER_001",
        seed=1,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    root_forms = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "t", "a")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("f", "a", "k", "a")),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("t", "i", "m", "a")),
    }
    merger_rule_w = ExecutableSoundRule(
        rule_id="R_W_MERGER",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "voice": "-", "continuant": "-"},
        feature_delta={"continuant": "+", "labiodental": "+", "strident": "+"},
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
    )
    merger_rule_e = ExecutableSoundRule(
        rule_id="R_E_MERGER",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "voice": "-", "continuant": "-"},
        feature_delta={"continuant": "+", "labiodental": "+", "strident": "+"},
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
    )
    rules_by_branch = {
        "N00->N01": (merger_rule_w,),
        "N00->N02": (merger_rule_e,),
        "N01->L01": (),
        "N01->L02": (),
        "N02->L03": (),
        "N02->L04": (),
    }
    node_forms, leaf_forms = _evolve_along_tree(phylo, root_forms, rules_by_branch)
    node_inventories = {
        nid: PhonemeInventory.from_forms(list(fmap.values()))
        for nid, fmap in node_forms.items()
    }
    proto_forms = tuple(
        build_proto_form_truth(node_forms[nid][cid])
        for nid in phylo.internal_node_ids
        for cid in sorted(node_forms[nid])
    )
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=proto_forms,
        node_inventories={nid: inv.all_segments for nid, inv in node_inventories.items()},
    )
    branch_rules_file = BranchRulesTruthFile(
        family_id=cfg.family_id,
        rules=(
            to_chronological_rule_truth(merger_rule_w, branch_id="N00->N01", step_order=0, time_from_root_ky=0.5, caused_merger=True),
            to_chronological_rule_truth(merger_rule_e, branch_id="N00->N02", step_order=0, time_from_root_ky=0.5, caused_merger=True),
        ),
    )
    oracle_file, updated_proto = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=branch_rules_file,
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
    )

    rec = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    lvl1_raw = next(
        v for v in rec.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert lvl1_raw.exact_fiber_size >= 2
    assert lvl1_raw.recommended_validity is TargetValidity.UNDERDETERMINED
    assert IdentifiabilityFailureMode.PAN_CLADE_MERGER in lvl1_raw.dominant_failure_modes
    assert "f" in lvl1_raw.slot_results[0].fiber_candidates

    pf_c1 = next(p for p in updated_proto.proto_forms if p.node_id == "N00" and p.concept_id == "CONCEPT_001")
    vv_raw = next(
        v for v in pf_c1.validity_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert vv_raw.validity is TargetValidity.UNDERDETERMINED
    assert ("f", "a", "t", "a") in vv_raw.tie_alternatives


def test_oracle_theorem_lost_trigger_secondary_split() -> None:
    """Theorem (b): *kuti > kyt, *kuta > kut (umlaut + final apocope) -> SECONDARY_SPLIT_TRIGGER_LOST."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_UMLAUT_001",
        seed=2,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    root_forms = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("k", "u", "t", "i")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("k", "u", "t", "ɑ")),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("p", "ɑ", "m", "ɑ")),
    }
    # Regressive backness vowel harmony (u > y before front vowel i), then word-final vowel apocope!
    umlaut_w = ExecutableSoundRule(
        rule_id="R_W_UMLAUT",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "high": "+"},
        harmony_feature="back",
        harmony_direction="regressive",
    )
    apocope_w = ExecutableSoundRule(
        rule_id="R_W_APOCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        syllable_position="word_final",
    )
    umlaut_e = ExecutableSoundRule(
        rule_id="R_E_UMLAUT",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "high": "+"},
        harmony_feature="back",
        harmony_direction="regressive",
    )
    apocope_e = ExecutableSoundRule(
        rule_id="R_E_APOCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        syllable_position="word_final",
    )
    rules_by_branch = {
        "N00->N01": (umlaut_w, apocope_w),
        "N00->N02": (umlaut_e, apocope_e),
        "N01->L01": (),
        "N01->L02": (),
        "N02->L03": (),
        "N02->L04": (),
    }
    node_forms, leaf_forms = _evolve_along_tree(phylo, root_forms, rules_by_branch)
    # Sanity check: *kuti -> kyt and *kuta -> kut in all leaves!
    assert all(node_forms[lid]["CONCEPT_001"].serialize_tokens() == ("k", "y", "t") for lid in phylo.leaf_ids)
    assert all(node_forms[lid]["CONCEPT_002"].serialize_tokens() == ("k", "u", "t") for lid in phylo.leaf_ids)

    node_inventories = {
        nid: PhonemeInventory.from_forms(list(fmap.values()))
        for nid, fmap in node_forms.items()
    }
    proto_forms = tuple(
        build_proto_form_truth(node_forms[nid][cid])
        for nid in phylo.internal_node_ids
        for cid in sorted(node_forms[nid])
    )
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=proto_forms,
        node_inventories={nid: inv.all_segments for nid, inv in node_inventories.items()},
    )
    branch_rules_file = BranchRulesTruthFile(
        family_id=cfg.family_id,
        rules=(
            to_chronological_rule_truth(umlaut_w, branch_id="N00->N01", step_order=0, time_from_root_ky=0.3, caused_split=True),
            to_chronological_rule_truth(apocope_w, branch_id="N00->N01", step_order=1, time_from_root_ky=0.7),
            to_chronological_rule_truth(umlaut_e, branch_id="N00->N02", step_order=0, time_from_root_ky=0.3, caused_split=True),
            to_chronological_rule_truth(apocope_e, branch_id="N00->N02", step_order=1, time_from_root_ky=0.7),
        ),
    )
    oracle_file, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=branch_rules_file,
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
    )

    rec = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    lvl1_raw = next(
        v for v in rec.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert lvl1_raw.exact_fiber_size >= 2
    assert lvl1_raw.recommended_validity is TargetValidity.UNDERDETERMINED
    assert IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST in lvl1_raw.dominant_failure_modes
    assert any(sr.zero_reflex_trigger_count >= 1 for sr in lvl1_raw.slot_results)


def test_oracle_theorem_coda_tonogenesis_raw_vs_segmental_flip() -> None:
    """Theorem (c): *paʔ > pa⁵⁵, *pah > pa²¹, *pa > pa³³ -> VALIDATED in RAW_TOKENS, UNDERDETERMINED in SEGMENTAL_ONLY."""
    phylo = _make_four_leaf_phylogeny()
    p_cfg = ProsodyToneConfig(tonogenesis_probability=1.0, stress_system="none")
    cfg = SimulationConfig(
        family_id="SYNTH_TONO_001",
        seed=3,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        prosody_tone=p_cfg,
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    root_forms = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "ʔ")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("p", "a", "h")),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("p", "a")),
    }
    tono_w = ExecutableSoundRule(
        rule_id="R_W_TONO",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="coda",
    )
    tono_e = ExecutableSoundRule(
        rule_id="R_E_TONO",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="coda",
    )
    tone_map = {"A": "³³", "B": "⁵⁵", "C": "²¹", "D": "⁴⁴"}
    tone_maps_by_node = {nid: dict(tone_map) for nid in ("N01", "N02", "L01", "L02", "L03", "L04")}
    rules_by_branch = {
        "N00->N01": (tono_w,),
        "N00->N02": (tono_e,),
        "N01->L01": (),
        "N01->L02": (),
        "N02->L03": (),
        "N02->L04": (),
    }
    node_forms, leaf_forms = _evolve_along_tree(
        phylo, root_forms, rules_by_branch, tone_maps_by_node=tone_maps_by_node, prosody_cfg=p_cfg
    )
    assert all(node_forms[lid]["CONCEPT_001"].serialize_tokens() == ("p", "a", "⁵⁵") for lid in phylo.leaf_ids)
    assert all(node_forms[lid]["CONCEPT_002"].serialize_tokens() == ("p", "a", "²¹") for lid in phylo.leaf_ids)
    assert all(node_forms[lid]["CONCEPT_003"].serialize_tokens() == ("p", "a", "³³") for lid in phylo.leaf_ids)

    node_inventories = {}
    for nid, fmap in node_forms.items():
        if nid == "N00":
            node_inventories[nid] = PhonemeInventory.from_forms(list(fmap.values()), is_tonal=False)
        else:
            node_inventories[nid] = PhonemeInventory.from_forms(
                list(fmap.values()),
                is_tonal=True,
                tone_categories=("A", "B", "C", "D"),
                tone_realization_map=dict(tone_map),
            )
    proto_forms = tuple(
        build_proto_form_truth(node_forms[nid][cid])
        for nid in phylo.internal_node_ids
        for cid in sorted(node_forms[nid])
    )
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=proto_forms,
        node_inventories={nid: inv.all_segments for nid, inv in node_inventories.items()},
        node_tone_realizations={nid: dict(tone_map) for nid in ("N01", "N02", "L01", "L02", "L03", "L04")},
    )
    branch_rules_file = BranchRulesTruthFile(
        family_id=cfg.family_id,
        rules=(
            to_chronological_rule_truth(tono_w, branch_id="N00->N01", step_order=0, time_from_root_ky=0.5, caused_tonogenesis=True),
            to_chronological_rule_truth(tono_e, branch_id="N00->N02", step_order=0, time_from_root_ky=0.5, caused_tonogenesis=True),
        ),
    )
    oracle_file, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=branch_rules_file,
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
    )

    rec = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    raw_res = next(
        v for v in rec.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    seg_res = next(
        v for v in rec.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.SEGMENTAL_ONLY
    )
    assert raw_res.exact_fiber_size == 1
    assert raw_res.recommended_validity is TargetValidity.VALIDATED
    assert seg_res.exact_fiber_size >= 2
    assert seg_res.recommended_validity is TargetValidity.UNDERDETERMINED


def test_oracle_theorem_paradigm_resolves_final_devoicing() -> None:
    """Theorem (d): *rad > rat (citation) vs *rad-a > rada (oblique) -> paradigm_resolves_ambiguity == True."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_PAR_001",
        seed=4,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        morphology=MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=True),
    )
    # Citation forms (*rad, *rat, *dam) and oblique gen_sg forms (*rad-a, *rat-a, *dam-a).
    root_cit = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1_nom", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("r", "a", "d"), cell_id="nom_sg"),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2_nom", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("r", "a", "t"), cell_id="nom_sg"),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3_nom", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("d", "a", "m"), cell_id="nom_sg"),
    }
    root_obl = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1_gen", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("r", "a", "d"), cell_id="gen_sg", suffix_segments=("a",)),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2_gen", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("r", "a", "t"), cell_id="gen_sg", suffix_segments=("a",)),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3_gen", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("d", "a", "m"), cell_id="gen_sg", suffix_segments=("a",)),
    }
    devoice_w = ExecutableSoundRule(
        rule_id="R_W_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
    )
    devoice_e = ExecutableSoundRule(
        rule_id="R_E_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
    )
    rules_by_branch = {
        "N00->N01": (devoice_w,),
        "N00->N02": (devoice_e,),
        "N01->L01": (),
        "N01->L02": (),
        "N02->L03": (),
        "N02->L04": (),
    }
    node_cit, leaf_forms = _evolve_along_tree(phylo, root_cit, rules_by_branch)
    node_obl, _ = _evolve_along_tree(phylo, root_obl, rules_by_branch)

    # Confirm final devoicing neutralized citation *rad -> rat while oblique *rad-a stayed r a d - a.
    assert all(node_cit[lid]["CONCEPT_001"].serialize_tokens() == ("r", "a", "t") for lid in phylo.leaf_ids)
    assert all(node_obl[lid]["CONCEPT_001"].serialize_tokens() == ("r", "a", "d", "-", "a") for lid in phylo.leaf_ids)

    all_paradigms: list[InflectionalParadigm] = []
    for node in phylo.preorder_nodes():
        nid = node.node_id
        for cid in sorted(node_cit[nid]):
            f_cit = node_cit[nid][cid].model_copy(update={"form_id": f"F_{nid}_{cid}_nom", "cell_id": "nom_sg"})
            f_obl = node_obl[nid][cid].model_copy(update={"form_id": f"F_{nid}_{cid}_gen", "cell_id": "gen_sg"})
            all_paradigms.append(
                InflectionalParadigm(
                    paradigm_id=f"PAR_{nid}_{cid}",
                    variety_id=nid,
                    concept_id=cid,
                    pos=PartOfSpeech.NOUN,
                    stem_etymon_id=f_cit.etymon_id,
                    citation_cell_id="nom_sg",
                    cells=(
                        ParadigmCell(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, form=f_cit),
                        ParadigmCell(cell_id="gen_sg", features=("GEN", "SG"), is_citation=False, form=f_obl),
                    ),
                )
            )

    node_inventories = {
        nid: PhonemeInventory.from_forms(list(node_cit[nid].values()) + list(node_obl[nid].values()))
        for nid in node_cit
    }
    proto_forms = tuple(
        build_proto_form_truth(node_cit[nid][cid])
        for nid in phylo.internal_node_ids
        for cid in sorted(node_cit[nid])
    )
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=proto_forms,
        node_inventories={nid: inv.all_segments for nid, inv in node_inventories.items()},
    )
    branch_rules_file = BranchRulesTruthFile(
        family_id=cfg.family_id,
        rules=(
            to_chronological_rule_truth(devoice_w, branch_id="N00->N01", step_order=0, time_from_root_ky=0.5, caused_merger=True),
            to_chronological_rule_truth(devoice_e, branch_id="N00->N02", step_order=0, time_from_root_ky=0.5, caused_merger=True),
        ),
    )
    oracle_file, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=branch_rules_file,
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(
            family_id=cfg.family_id,
            morphology_profile=MorphologyProfile.AGGLUTINATIVE,
            paradigms=tuple(all_paradigms),
        ),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
    )

    rec = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    assert rec.paradigm_comparison is not None
    assert rec.paradigm_comparison.citation_only_fiber_size >= 2
    assert rec.paradigm_comparison.with_paradigms_fiber_size == 1
    assert rec.paradigm_comparison.paradigm_resolves_ambiguity is True
    assert (
        rec.paradigm_comparison.with_paradigms_loo_ctmc_posterior
        >= rec.paradigm_comparison.citation_only_loo_ctmc_posterior
    )


def test_oracle_theorem_directional_naturalness_asymmetry() -> None:
    """Theorem (e): Index Diachronica directional naturalness scores *p > f strictly above *f > p."""
    priors = load_bundled_priors(verify_sha256=True)
    score_pf = score_directional_naturalness("p", "f", priors)
    score_fp = score_directional_naturalness("f", "p", priors)
    assert score_pf > 0.0
    assert score_pf > score_fp

    # Also verify full oracle directional_naturalness_score reflects the same asymmetry.
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_NAT_001",
        seed=5,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )

    def _run_shift(src: str, dst: str) -> float:
        rforms = {
            "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=(src, "a", "t", "a")),
            "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("k", "a", "m", "a")),
        }
        rule = ExecutableSoundRule(
            rule_id=f"R_{src}_{dst}",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-"},
            target_symbols=(src,),
            explicit_mapping={src: dst},
        )
        rbb = {"N00->N01": (rule,), "N00->N02": (), "N01->L01": (), "N01->L02": (), "N02->L03": (), "N02->L04": ()}
        nforms, lforms = _evolve_along_tree(phylo, rforms, rbb)
        ninvs = {nid: PhonemeInventory.from_forms(list(fm.values())) for nid, fm in nforms.items()}
        pforms = tuple(build_proto_form_truth(nforms[nid][cid]) for nid in phylo.internal_node_ids for cid in sorted(nforms[nid]))
        pfile = ProtoLexiconTruthFile(
            family_id=cfg.family_id,
            dataset_id=cfg.family_id,
            root_node_id="N00",
            newick=phylo.to_newick(),
            proto_forms=pforms,
            node_inventories={nid: inv.all_segments for nid, inv in ninvs.items()},
        )
        ofile, _ = compute_identifiability_oracle(
            config=cfg,
            phylogeny=phylo,
            leaf_forms=lforms,
            proto_lexicons=pfile,
            branch_rules=BranchRulesTruthFile(family_id=cfg.family_id),
            events=EventsTruthFile(family_id=cfg.family_id),
            paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
            executable_rules_by_branch=rbb,
            node_inventories=ninvs,
            priors=priors,
        )
        rec = next(r for r in ofile.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
        lvl2 = next(
            v for v in rec.level_ii_by_view
            if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
        )
        assert lvl2.directional_naturalness_score is not None
        return lvl2.directional_naturalness_score

    assert _run_shift("p", "f") > _run_shift("f", "p")


def test_oracle_level0_etymon_tie_and_parallel_pool_homoplasy() -> None:
    """Level 0 catches binary-root etymon ties and parallel semantic-shift homoplasy."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_L0_001",
        seed=6,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
    )
    proto_c1 = _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_ROOT_001", segments=("p", "a", "t", "a"))
    proto_c2 = _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_ROOT_002", segments=("k", "a", "m", "a"))

    # CONCEPT_001: West keeps ETY_ROOT_001, East shifts to ETY_POOL_0001 -> binary root tie!
    # CONCEPT_002: BOTH West and East independently shift ETY_POOL_0002 -> parallel homoplasy!
    leaf_forms = [
        _make_word_form(form_id="F_L01_C1", variety_id="L01", concept_id="CONCEPT_001", etymon_id="ETY_ROOT_001", segments=("p", "a", "t", "a")),
        _make_word_form(form_id="F_L02_C1", variety_id="L02", concept_id="CONCEPT_001", etymon_id="ETY_ROOT_001", segments=("p", "a", "t", "a")),
        _make_word_form(form_id="F_L03_C1", variety_id="L03", concept_id="CONCEPT_001", etymon_id="ETY_POOL_0001", segments=("m", "u", "n", "a")),
        _make_word_form(form_id="F_L04_C1", variety_id="L04", concept_id="CONCEPT_001", etymon_id="ETY_POOL_0001", segments=("m", "u", "n", "a")),
        _make_word_form(form_id="F_L01_C2", variety_id="L01", concept_id="CONCEPT_002", etymon_id="ETY_POOL_0002", segments=("t", "o", "l", "a")),
        _make_word_form(form_id="F_L02_C2", variety_id="L02", concept_id="CONCEPT_002", etymon_id="ETY_POOL_0002", segments=("t", "o", "l", "a")),
        _make_word_form(form_id="F_L03_C2", variety_id="L03", concept_id="CONCEPT_002", etymon_id="ETY_POOL_0002", segments=("t", "o", "l", "a")),
        _make_word_form(form_id="F_L04_C2", variety_id="L04", concept_id="CONCEPT_002", etymon_id="ETY_POOL_0002", segments=("t", "o", "l", "a")),
    ]
    events = EventsTruthFile(
        family_id=cfg.family_id,
        events=(
            SimulationEventTruth(
                event_id="EVT_PS_W",
                branch_id="N00->N01",
                step_order=0,
                time_from_root_ky=0.5,
                event_kind="semantic_shift",
                affected_concept_ids=("CONCEPT_002",),
                affected_form_ids=("F_N01_C2",),
                details={"mechanism": "pool_shift", "proto_pool_etymon_id": "ETY_POOL_0002"},
            ),
            SimulationEventTruth(
                event_id="EVT_PS_E",
                branch_id="N00->N02",
                step_order=0,
                time_from_root_ky=0.6,
                event_kind="semantic_shift",
                affected_concept_ids=("CONCEPT_002",),
                affected_form_ids=("F_N02_C2",),
                details={"mechanism": "pool_shift", "proto_pool_etymon_id": "ETY_POOL_0002"},
            ),
        ),
    )
    inv = PhonemeInventory.from_forms([proto_c1, proto_c2] + leaf_forms)
    node_inventories = {n.node_id: inv for n in phylo.nodes}
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=(build_proto_form_truth(proto_c1), build_proto_form_truth(proto_c2)),
        node_inventories={n.node_id: inv.all_segments for n in phylo.nodes},
    )
    oracle_file, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=BranchRulesTruthFile(family_id=cfg.family_id),
        events=events,
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch={e.branch_id: () for e in phylo.edges},
        node_inventories=node_inventories,
    )

    rec1 = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    assert rec1.level_0.etymon_identifiable is False
    assert rec1.level_0.num_competing_etymons == 2
    assert rec1.level_0.etymon_tie_probability == pytest.approx(0.5)
    assert rec1.level_0.fully_cognate_across_children is False

    rec2 = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_002")
    assert rec2.level_0.parallel_semantic_shift_homoplasy is True


def test_export_simulation_bundle_raises_on_invalid_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """export_simulation_bundle raises ValueError if validate_bundle reports errors."""
    cfg = SimulationConfig(
        family_id="SYNTH_ERR_001",
        seed=9,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.0),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg)

    from conlang_cognate_generation.engine import simulator as sim_mod
    from conlang_cognate_generation.export.validator import BundleValidationReport

    monkeypatch.setattr(
        sim_mod,
        "validate_bundle",
        lambda root: BundleValidationReport(bundle_dir=str(root), ok=False, errors=("synthetic error",)),
    )
    with pytest.raises(ValueError, match="failed validation"):
        export_simulation_bundle(bundle, tmp_path)


# ---------------------------------------------------------------------------
# 4. Audit Remediation Regression Tests (B4–B11, S17–S27, Outgroups & Polytomies)
# ---------------------------------------------------------------------------


def test_golden_fixture_preset_validates_and_unique_edge_ids(tmp_path: Path) -> None:
    """B4/B6/S21: GOLDEN_FIXTURE (seed=20260401) passes validate_bundle with unique edge_ids and linked tones."""
    cfg = SimulationConfig.from_preset(PresetName.GOLDEN_FIXTURE, seed=20260401)
    bundle = simulate_family(cfg)
    assert bundle.oracle is not None
    assert len(bundle.oracle.summaries) == 18

    # B6: 100% unique DerivationEdge.edge_id across entire DerivationTracesTruthFile.
    edge_ids = [e.edge_id for e in bundle.derivation_traces.edges]
    assert len(edge_ids) > 0
    assert len(edge_ids) == len(set(edge_ids)), "Duplicate DerivationEdge.edge_id detected"

    # B4: Every tone docked on a vowel nucleus is linked via DerivedSyllable.tone_id.
    for form in bundle.leaf_forms:
        syl_tids = {s.tone_id for s in form.syllables if s.tone_id is not None}
        for tone in form.tones:
            assert tone.tone_id in syl_tids, f"Unlinked tone {tone.tone_id} on {form.form_id}"

    # S21: Every sound_change/tonogenesis event details['affected_form_count'] matches len(affected_form_ids).
    for ev in bundle.events.events:
        if "affected_form_count" in ev.details and ev.event_kind in ("sound_change", "tonogenesis"):
            assert ev.details["affected_form_count"] == len(ev.affected_form_ids)

    exported = export_simulation_bundle(bundle, tmp_path)
    assert exported.validation_report.ok, f"Errors: {exported.validation_report.errors}"


def test_record_truth_false_counterfactual_parity_on_sterile() -> None:
    """B5: _replay_chronological(record_truth=False) yields 100% identical leaf_forms to record_truth=True."""
    from conlang_cognate_generation.engine import simulator as sim_mod
    from conlang_cognate_generation.lexicon.initializer import initialize_proto_lexicon
    from conlang_cognate_generation.morphology.paradigms import initialize_paradigms
    from conlang_cognate_generation.phonology.inventory import sample_proto_inventory
    from conlang_cognate_generation.phonology.rules import sample_family_rule_propensities
    from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar
    from conlang_cognate_generation.rng import SeedHierarchy
    from conlang_cognate_generation.tree.geography import simulate_geography
    from conlang_cognate_generation.tree.phylo import simulate_phylogeny

    for preset in (PresetName.TONAL_SINOSPHERE, PresetName.FUSIONAL_PARADIGMATIC):
        cfg = SimulationConfig.from_preset(
            preset,
            seed=42,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
            lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=2),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        priors = load_bundled_priors(verify_sha256=True)
        seeds = SeedHierarchy(cfg.seed)
        gram = SyllabificationGrammar()
        stress = cfg.prosody_tone.stress_system

        def _syl(form: WordForm) -> WordForm:
            return syllabify_word(form, grammar=gram, stress_system=stress)

        phylo = simulate_phylogeny(cfg.tree, seeds)
        geo = simulate_geography(phylo, cfg.geography_rate, seeds, borrowing_config=cfg.borrowing)
        root_inv = sample_proto_inventory(cfg, priors, seeds.generator("phonology", subkey="root_inventory"))
        fam_props = sample_family_rule_propensities(cfg, priors, seeds.generator("phonology", subkey="rule_propensities"))
        init_lex = initialize_proto_lexicon(
            cfg, priors, root_inv.consonants, root_inv.vowels,
            seeds.generator("proto_lexicon", subkey="init"),
            root_variety_id=phylo.root_id, syllabify_fn=_syl,
        )
        if cfg.prosody_tone.initial_tonal and init_lex.tone_realization_map:
            root_inv = root_inv.with_tonal_state(
                is_tonal=True,
                tone_categories=tuple(sorted(init_lex.tone_realization_map)),
                tone_realization_map=dict(init_lex.tone_realization_map),
            )
        root_core, root_pool_raw, root_templates = initialize_paradigms(
            init_lex, cfg.morphology, root_inv.consonants, root_inv.vowels,
            seeds.generator("morphology", subkey="root_paradigms"),
            priors=priors, syllabify_fn=_syl,
        )
        root_pool = {pid: e.model_copy(update={"paradigm": None}) for pid, e in root_pool_raw.items()}
        root_core = sim_mod._ensure_unique_form_ids_for_variety(root_core, variety_id=phylo.root_id)
        concept_profiles = init_lex.concept_profiles_by_id()
        time_grid = sim_mod._build_global_time_grid(phylo)
        branch_records, _, _ = sim_mod._run_track_a_vertical_spine(
            config=cfg, priors=priors, phylogeny=phylo, geography=geo, seeds=seeds,
            grammar=gram, root_inventory=root_inv, root_core=root_core,
            root_pool=root_pool, root_templates=root_templates,
            concept_profiles=concept_profiles, family_propensities=fam_props,
            time_grid=time_grid,
        )
        core_true, _, _, _, _ = sim_mod._replay_chronological(
            config=cfg, priors=priors, phylogeny=phylo, geography=geo, seeds=seeds,
            grammar=gram, root_inventory=root_inv, root_core=root_core,
            root_templates=root_templates, concept_profiles=concept_profiles,
            branch_records=branch_records, time_grid=time_grid,
            enable_borrowing=True, enable_noise=False, record_truth=True,
        )
        core_false, _, _, _, _ = sim_mod._replay_chronological(
            config=cfg, priors=priors, phylogeny=phylo, geography=geo, seeds=seeds,
            grammar=gram, root_inventory=root_inv, root_core=root_core,
            root_templates=root_templates, concept_profiles=concept_profiles,
            branch_records=branch_records, time_grid=time_grid,
            enable_borrowing=True, enable_noise=False, record_truth=False,
        )
        lf_true = sim_mod._collect_leaf_forms(core_true, phylo)
        lf_false = sim_mod._collect_leaf_forms(core_false, phylo)
        assert lf_true == lf_false, f"record_truth=False diverged on {preset}"


def test_oracle_zero_ground_truth_leakage_in_blind_loo_ctmc() -> None:
    """B7: Identical observed leaf data yields identical blind LOO-CTMC MAP tokens regardless of true proto-form."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_B7_001",
        seed=11,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    r_bv = ExecutableSoundRule(
        rule_id="R_BV",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_symbols=("b",),
        target_predicate={"syllabic": "-"},
        explicit_mapping={"b": "v"},
    )
    rbb = {"N00->N01": (r_bv,), "N00->N02": (r_bv,), "N01->L01": (), "N01->L02": (), "N02->L03": (), "N02->L04": ()}
    rforms = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("b", "a")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("v", "a")),
    }
    nforms, lforms = _evolve_along_tree(phylo, rforms, rbb)
    ninvs = {nid: PhonemeInventory.from_forms(list(fm.values())) for nid, fm in nforms.items()}
    pfile = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=tuple(
            build_proto_form_truth(nforms[nid][cid])
            for nid in phylo.internal_node_ids
            for cid in sorted(nforms[nid])
        ),
        node_inventories={nid: inv.all_segments for nid, inv in ninvs.items()},
    )
    ofile, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=lforms,
        proto_lexicons=pfile,
        branch_rules=BranchRulesTruthFile(family_id=cfg.family_id),
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rbb,
        node_inventories=ninvs,
    )
    l2_c1 = next(
        v
        for r in ofile.records
        if r.node_id == "N00" and r.concept_id == "CONCEPT_001"
        for v in r.level_ii_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    l2_c2 = next(
        v
        for r in ofile.records
        if r.node_id == "N00" and r.concept_id == "CONCEPT_002"
        for v in r.level_ii_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert l2_c1.loo_ctmc_map_tokens == l2_c2.loo_ctmc_map_tokens == ("v", "a")
    assert l2_c1.loo_ctmc_exact_match is False
    assert l2_c2.loo_ctmc_exact_match is True


def test_oracle_always_separate_loan_separation_and_oracle_cognacy_regime() -> None:
    """B8/S22: ALWAYS_SEPARATE loans are excluded from blind Level 0/II; ORACLE_COGNACY isolates true cognates."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_B8_001",
        seed=12,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        borrowing=BorrowingConfig(enabled=True, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    proto = _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "t", "a"))
    loan_l3 = _make_word_form(form_id="F_L03_C1", variety_id="L03", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("b", "u", "k", "u"))
    loan_l3 = loan_l3.model_copy(
        update={
            "is_loan": True,
            "loan_event_id": "EVT_LOAN_1",
            "morphs": (loan_l3.morphs[0].model_copy(update={"is_borrowed": True}),),
        }
    )
    loan_l4 = _make_word_form(form_id="F_L04_C1", variety_id="L04", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("b", "u", "k", "u"))
    loan_l4 = loan_l4.model_copy(
        update={
            "is_loan": True,
            "loan_event_id": "EVT_LOAN_1",
            "morphs": (loan_l4.morphs[0].model_copy(update={"is_borrowed": True}),),
        }
    )
    lforms = [
        _make_word_form(form_id="F_L01_C1", variety_id="L01", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "t", "a")),
        _make_word_form(form_id="F_L02_C1", variety_id="L02", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "t", "a")),
        loan_l3,
        loan_l4,
    ]
    inv = PhonemeInventory.from_forms([proto] + lforms)
    ninvs = {n.node_id: inv for n in phylo.nodes}
    pfile = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=(build_proto_form_truth(proto),),
        node_inventories={n.node_id: inv.all_segments for n in phylo.nodes},
    )
    # Also inject a noisy cognate_override hiding L02 in blind mode (restored in ORACLE_COGNACY!).
    overrides = {(lforms[1].form_id, lforms[1].morphs[0].morph_id): ("ETY_LUMPERR_001", True)}
    ofile, updated_pf = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=lforms,
        proto_lexicons=pfile,
        branch_rules=BranchRulesTruthFile(family_id=cfg.family_id),
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch={e.branch_id: () for e in phylo.edges},
        node_inventories=ninvs,
        cognate_overrides=overrides,
    )
    assert len(ofile.summaries) == 18
    assert len(updated_pf.proto_forms[0].validity_by_view) == 9
    rec = ofile.records[0]
    assert rec.level_0.fully_cognate_across_children is False
    # Only L01 matches in blind mode (L02 overridden, L03/L04 separated loans) -> 1/4 = 0.25!
    assert rec.level_0.cognate_leaf_fraction == pytest.approx(0.25)

    l2_blind = next(
        v for v in rec.level_ii_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    l2_oracle = next(
        v for v in rec.level_ii_by_view
        if v.regime is EvaluationRegime.ORACLE_COGNACY and v.view is EvaluationView.RAW_TOKENS
    )
    assert l2_blind.sankoff_predicted_tokens == ("p", "a", "t", "a")
    assert l2_oracle.bcubed_f1 == 1.0
    assert l2_blind.bcubed_f1 is not None and l2_blind.bcubed_f1 < 1.0


def test_oracle_outgroup_reachability_pan_clade_deletion_and_include_outgroup(tmp_path: Path) -> None:
    """B11: Non-root pan-clade deletion remains UNDERDETERMINED with outgroups; include_outgroup=True validates."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_B11_001",
        seed=13,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=False),
    )
    r_delq = ExecutableSoundRule(
        rule_id="R_DEL_Q",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_symbols=("ʔ",),
        target_predicate={"syllabic": "-"},
    )
    rbb = {
        "N00->N01": (),
        "N00->N02": (),
        "N01->L01": (r_delq,),
        "N01->L02": (r_delq,),
        "N02->L03": (r_delq,),
        "N02->L04": (r_delq,),
    }
    rforms = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "ʔ")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("p", "a")),
    }
    nforms, lforms = _evolve_along_tree(phylo, rforms, rbb)
    ninvs = {nid: PhonemeInventory.from_forms(list(fm.values())) for nid, fm in nforms.items()}
    pfile = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=tuple(
            build_proto_form_truth(nforms[nid][cid])
            for nid in phylo.internal_node_ids
            for cid in sorted(nforms[nid])
        ),
        node_inventories={nid: inv.all_segments for nid, inv in ninvs.items()},
    )
    ofile, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=lforms,
        proto_lexicons=pfile,
        branch_rules=BranchRulesTruthFile(family_id=cfg.family_id),
        events=EventsTruthFile(family_id=cfg.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rbb,
        node_inventories=ninvs,
    )
    rec_n01 = next(r for r in ofile.records if r.node_id == "N01" and r.concept_id == "CONCEPT_001")
    l1_out = next(
        v for v in rec_n01.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_WITH_OUTGROUPS and v.view is EvaluationView.RAW_TOKENS
    )
    assert l1_out.exact_fiber_size >= 2
    assert l1_out.recommended_validity is TargetValidity.UNDERDETERMINED

    # Full simulation with include_outgroup=True exports and passes validate_bundle cleanly.
    cfg_out = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_OUTGROUP_001",
        seed=101,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.0, include_outgroup=True),
        lexicon=LexiconConfig(num_core_concepts=16, latent_pool_multiplier=2),
    )
    b_out = simulate_family(cfg_out)
    assert len(b_out.phylogeny.outgroup_leaf_ids) >= 1
    assert b_out.oracle is not None and len(b_out.oracle.summaries) == 18
    res_out = export_simulation_bundle(b_out, tmp_path)
    assert res_out.validation_report.ok, f"Outgroup bundle errors: {res_out.validation_report.errors}"


def test_polytomy_simulation_and_oracle_validity(tmp_path: Path) -> None:
    """High-polytomy trees simulate, compute full 18-summary oracle, and pass strict validate_bundle."""
    cfg_poly = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_POLY_001",
        seed=202,
        tree=TreeConfig(
            num_leaves=8,
            root_depth_ky=3.0,
            polytomy_probability=0.5,
            max_polytomy_degree=4,
        ),
        lexicon=LexiconConfig(num_core_concepts=16, latent_pool_multiplier=2),
    )
    bundle = simulate_family(cfg_poly)
    assert any(len(n.children_ids) >= 3 for n in bundle.phylogeny.nodes)
    assert bundle.oracle is not None
    assert len(bundle.oracle.summaries) == 18
    for s in bundle.oracle.summaries:
        assert s.level_0_etymon_identifiable_rate + 1e-12 >= s.level_i_exact_identifiable_rate
    res = export_simulation_bundle(bundle, tmp_path)
    assert res.validation_report.ok, f"Polytomy bundle errors: {res.validation_report.errors}"
