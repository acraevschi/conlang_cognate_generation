"""Comprehensive tests for the chronological simulation engine and multi-level v1 Identifiability Oracle."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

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
from conlang_cognate_generation.oracle.identifiability import _CascadeEngine
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    apply_intraword_tone_constraints,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import syllabify_word
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    EvaluationRegime,
    EvaluationView,
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    SandhiRegime,
    TargetValidity,
    ToneDomain,
    ToneRegime,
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
    EdgeTag,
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
        PresetName.OPEN,
        PresetName.STANDARD,
        PresetName.ICELANDIC_ISOLATE,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    ],
)
def test_presets_simulate_export_and_validate(tmp_path: Path, preset: PresetName) -> None:
    """All 6 presets (including open) simulate, export, and pass strict validate_bundle."""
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
    """Toggling noise.level (full v0.2 defaults) or decoupled borrowing.enabled preserves vertical CRN."""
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

    b_sterile = simulate_family(base_cfg)
    b_noisy = simulate_family(cfg_noisy)

    vert_kinds = {
        "sound_change",
        "tonogenesis",
        "tone_drift",
        "tone_loss",
        "morphology",
        "semantic_shift",
    }

    def _dropped_zero_hit_keys(b: Any) -> set[tuple[str, str]]:
        return {
            (bid, rid)
            for bid, diag in b.typology_tail_events.branch_diagnostics.items()
            for rid in diag.get("dropped_zero_hit_rules", ())
        }

    def _norm_branch_rules(b: Any, exclude_keys: set[tuple[str, str]]) -> list[Any]:
        return [
            r.model_copy(update={"affected_form_count": 0, "step_order": 0})
            for r in b.branch_rules.rules
            if (r.branch_id, r.rule_id) not in exclude_keys
        ]

    # (a) Toggling noise.level under full v0.2 defaults (shared turnover + areal tone coupling)
    # preserves 100% CRN invariance across all vertical streams (modulo Iter-6 A1.2 realized
    # Track-C affected_form_count and Iter-7 SP2 explicitly logged 0-hit Track-C rule drops).
    assert b_sterile.phylogeny == b_noisy.phylogeny
    assert b_sterile.geography.to_geography_truth() == b_noisy.geography.to_geography_truth()
    assert b_sterile.node_forms_by_node["N00"] == b_noisy.node_forms_by_node["N00"]
    dropped_sn = _dropped_zero_hit_keys(b_sterile) | _dropped_zero_hit_keys(b_noisy)
    assert {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in dropped_sn)
        for bid, rules in b_sterile.executable_rules_by_branch.items()
    } == {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in dropped_sn)
        for bid, rules in b_noisy.executable_rules_by_branch.items()
    }
    assert _norm_branch_rules(b_sterile, dropped_sn) == _norm_branch_rules(b_noisy, dropped_sn)
    assert [
        (e.branch_id, e.event_kind, e.rule_id, e.time_from_root_ky)
        for e in b_sterile.events.events
        if e.event_kind in vert_kinds and (e.branch_id, e.rule_id or "") not in dropped_sn
    ] == [
        (e.branch_id, e.event_kind, e.rule_id, e.time_from_root_ky)
        for e in b_noisy.events.events
        if e.event_kind in vert_kinds and (e.branch_id, e.rule_id or "") not in dropped_sn
    ]
    assert sum(1 for f in b_sterile.leaf_forms if f.has_noise) == 0
    assert sum(1 for f in b_noisy.leaf_forms if f.has_noise) > 0

    # (b) Toggling borrowing.enabled with contact couplings turned off preserves 100% vertical CRN.
    cfg_decoupled_borrow = base_cfg.model_copy(
        update={
            "borrowing": base_cfg.borrowing.model_copy(
                update={"enabled": True, "shared_turnover_coupling": 0.0}
            ),
            "prosody_tone": base_cfg.prosody_tone.model_copy(
                update={"areal_tone_coupling_strength": 0.0}
            ),
        }
    )
    cfg_decoupled_no_borrow = cfg_decoupled_borrow.model_copy(
        update={
            "borrowing": cfg_decoupled_borrow.borrowing.model_copy(update={"enabled": False})
        }
    )
    b_borrow = simulate_family(cfg_decoupled_borrow)
    b_no_borrow = simulate_family(cfg_decoupled_no_borrow)

    assert b_borrow.phylogeny == b_no_borrow.phylogeny
    assert b_borrow.geography.to_geography_truth() == b_no_borrow.geography.to_geography_truth()
    assert b_borrow.node_forms_by_node["N00"] == b_no_borrow.node_forms_by_node["N00"]
    dropped_bn = _dropped_zero_hit_keys(b_borrow) | _dropped_zero_hit_keys(b_no_borrow)
    assert {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in dropped_bn)
        for bid, rules in b_borrow.executable_rules_by_branch.items()
    } == {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in dropped_bn)
        for bid, rules in b_no_borrow.executable_rules_by_branch.items()
    }
    assert _norm_branch_rules(b_borrow, dropped_bn) == _norm_branch_rules(b_no_borrow, dropped_bn)
    assert [
        (e.branch_id, e.event_kind, e.rule_id, e.time_from_root_ky)
        for e in b_borrow.events.events
        if e.event_kind in vert_kinds and (e.branch_id, e.rule_id or "") not in dropped_bn
    ] == [
        (e.branch_id, e.event_kind, e.rule_id, e.time_from_root_ky)
        for e in b_no_borrow.events.events
        if e.event_kind in vert_kinds and (e.branch_id, e.rule_id or "") not in dropped_bn
    ]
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


# ---------------------------------------------------------------------------
# 6. v0.2 Empirical Calibration & Integration Regression Invariants
# ---------------------------------------------------------------------------


def test_v02_zero_phantom_inventory_drop_on_zero_rule_branch() -> None:
    """N00 inventory covers proto forms+pool consistently: 0-rule branches never suffer phantom drops."""
    cfg = SimulationConfig.from_preset(
        PresetName.ICELANDIC_ISOLATE,
        family_id="SYNTH_V02_INV_CHECK",
        seed=202,
        tree=TreeConfig(num_leaves=6, root_depth_ky=2.2),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=3),
        borrowing=BorrowingConfig(enabled=False),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg)
    node_invs = bundle.proto_lexicons.node_inventories
    assert set(bundle.proto_lexicons.node_tone_regimes) == {n.node_id for n in bundle.phylogeny.nodes}
    assert set(bundle.proto_lexicons.node_tone_domains) == {n.node_id for n in bundle.phylogeny.nodes}

    zero_rule_branches = 0
    for edge in bundle.phylogeny.edges:
        branch_rules = bundle.executable_rules_by_branch.get(edge.branch_id, ())
        branch_events = [
            e for e in bundle.events.events
            if e.branch_id == edge.branch_id
            and e.event_kind in {"sound_change", "tonogenesis", "tone_drift", "tone_loss", "morphology", "borrowing", "semantic_shift"}
        ]
        if len(branch_rules) == 0 and len(branch_events) == 0:
            zero_rule_branches += 1
            assert node_invs[edge.parent_id] == node_invs[edge.child_id], (
                f"Phantom inventory drop on 0-rule/0-event branch {edge.branch_id}: "
                f"{len(node_invs[edge.parent_id])} -> {len(node_invs[edge.child_id])}"
            )
    # Even when semantic_shift/morphology occur without sound rules, inventory must stay identical
    # on any branch with 0 sound/tone rules, 0 morphology, and 0 borrowing.
    for edge in bundle.phylogeny.edges:
        if (
            len(bundle.executable_rules_by_branch.get(edge.branch_id, ())) == 0
            and not any(
                e.branch_id == edge.branch_id and e.event_kind in {"morphology", "borrowing", "tone_loss", "tone_drift"}
                for e in bundle.events.events
            )
        ):
            assert node_invs[edge.parent_id] == node_invs[edge.child_id], (
                f"Phantom inventory change on sound-rule-free branch {edge.branch_id}: "
                f"{len(node_invs[edge.parent_id])} -> {len(node_invs[edge.child_id])}"
            )


def test_v02_open_mode_tone_ctmc_tonoexodus_toneless_affixes_and_sandhi() -> None:
    """Open mode exhibits WALS 13A root mix, unified tone CTMC (incl. tonoexodus), TONELESS affixes & sandhi."""
    root_regimes: list[str] = []
    for seed in range(1, 13):
        cfg = SimulationConfig.from_preset(
            PresetName.OPEN,
            seed=seed,
            tree=TreeConfig(num_leaves=4, root_depth_ky=2.0),
            lexicon=LexiconConfig(num_core_concepts=14, latent_pool_multiplier=1),
            borrowing=BorrowingConfig(enabled=False),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        b_open = simulate_family(cfg)
        root_regimes.append(b_open.proto_lexicons.node_tone_regimes[b_open.phylogeny.root_id])
    assert ToneRegime.ATONAL.value in root_regimes
    assert (
        ToneRegime.SIMPLE.value in root_regimes
        or ToneRegime.COMPLEX.value in root_regimes
    )

    # High-rate tonoexodus + complex-tone check: verify tone_loss event, DEL edges, and
    # that tonal suffixes under TONELESS stay toneless while OCP sandhi removes adjacent identical contours.
    cfg_loss = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        family_id="SYNTH_V02_TONOEXODUS",
        seed=17,
        tree=TreeConfig(num_leaves=8, root_depth_ky=4.5),
        lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=2),
        prosody_tone=ProsodyToneConfig(
            initial_tone_mode="simple",
            initial_tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
            affix_tone_policy=AffixTonePolicy.TONELESS,
            sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
            enforce_contour_crowding_simplification=True,
            base_tonoexodus_rate_per_ky=1.4,
            base_tone_merger_rate_per_ky=0.5,
            base_coda_tonogenesis_rate_per_ky=0.25,
            base_denovo_registrogenesis_rate_per_ky=0.25,
        ),
        borrowing=BorrowingConfig(enabled=False),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg_loss)
    loss_events = [e for e in bundle.events.events if e.event_kind == "tone_loss"]
    assert len(loss_events) >= 1, "Expected at least one tonoexodus (tone_loss) event under high rate"
    loss_event_ids = {e.event_id for e in loss_events}
    loss_del_edges = [
        edge for edge in bundle.derivation_traces.edges
        if edge.event_id in loss_event_ids and edge.tag is EdgeTag.DEL
    ]
    assert len(loss_del_edges) >= 1, "Expected lossless EdgeTag.DEL derivation edges on tone_loss"
    atonal_after_loss = 0
    for ev in loss_events:
        child_id = ev.branch_id.split("->")[1]
        retonogen = any(
            e.branch_id == ev.branch_id
            and e.event_kind == "tonogenesis"
            and e.step_order > ev.step_order
            for e in bundle.events.events
        )
        if not retonogen:
            atonal_after_loss += 1
            assert bundle.proto_lexicons.node_tone_regimes[child_id] == ToneRegime.ATONAL
    assert atonal_after_loss >= 1

    # Verify tonal nodes obey TONELESS affix policy and OCP contour ban.
    for nid, forms_map in bundle.node_forms_by_node.items():
        inv = bundle.node_inventories[nid]
        if not inv.is_tonal:
            continue
        for flist in forms_map.values():
            for wf in flist:
                tone_by_id = {t.tone_id: t.surface_chao for t in wf.tones}
                syl_chao = [
                    tone_by_id.get(syl.tone_id, "") if syl.tone_id is not None else ""
                    for syl in wf.syllables
                ]
                # Adjacent identical contour tones must not survive OCP_CONTOUR_BAN.
                for a, b in zip(syl_chao, syl_chao[1:]):
                    if a and b and len(a) >= 2 and a[0] != a[-1]:
                        assert a != b, f"Adjacent identical contour {a} survived OCP sandhi on {wf.form_id}"
                # Affix morphs must remain toneless under AffixTonePolicy.TONELESS.
                if inv.affix_tone_policy is AffixTonePolicy.TONELESS and wf.tones:
                    affix_morph_ids = {
                        m.morph_id
                        for m in wf.morphs
                        if m.role in (MorphRole.PREFIX, MorphRole.SUFFIX, MorphRole.INFIX)
                    }
                    affix_slot_ids = {
                        s.slot_id for s in wf.slots if s.morph_id in affix_morph_ids
                    }
                    for syl in wf.syllables:
                        if syl.nucleus_slot_ids and all(
                            sid in affix_slot_ids for sid in syl.nucleus_slot_ids
                        ):
                            assert syl.tone_id is None, (
                                f"Affix syllable got tone {syl.tone_id!r} under TONELESS on {wf.form_id}"
                            )


def test_v02_natural_class_rule_share_heterotachy_and_word_length_stationarity() -> None:
    """v0.2 achieves ~35-70% natural-class rule share, heterotachous branch rates, and stationary word lengths."""
    total_sub_del = 0
    natural_class_sub_del = 0
    leaf_seg_counts: list[int] = []
    branch_rule_totals: list[int] = []

    for seed in (101, 202, 303, 404):
        cfg = SimulationConfig.from_preset(
            PresetName.STANDARD,
            family_id=f"SYNTH_V02_PHON_{seed}",
            seed=seed,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.5),
            lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=2),
            borrowing=BorrowingConfig(enabled=False),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg)
        family_rules = 0
        for rules in bundle.executable_rules_by_branch.values():
            family_rules += len(rules)
            for r in rules:
                if r.operation in (RuleOperation.SUBSTITUTE, RuleOperation.DELETE):
                    total_sub_del += 1
                    if len(r.target_symbols) != 1:
                        natural_class_sub_del += 1
        branch_rule_totals.append(family_rules)
        for wf in bundle.leaf_forms:
            leaf_seg_counts.append(len(wf.slots))

    assert total_sub_del >= 20
    nc_share = natural_class_sub_del / total_sub_del
    assert 0.20 <= nc_share <= 0.85, f"Unexpected natural-class share: {nc_share:.3f}"
    mean_leaf_len = sum(leaf_seg_counts) / len(leaf_seg_counts)
    assert 3.4 <= mean_leaf_len <= 6.8, f"Word length drifted out of stationarity band: {mean_leaf_len:.2f}"
    assert max(branch_rule_totals) > min(branch_rule_totals), "Expected heterotachous family rule rate variance"


def test_v02_shared_turnover_coupling_and_anti_loan_clobbering() -> None:
    """Shared turnover reduces internal replacement on high-contact lineages & loans are not clobbered."""
    base = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        family_id="SYNTH_V02_TURNOVER",
        seed=505,
        tree=TreeConfig(num_leaves=8, root_depth_ky=3.5),
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    cfg_coupled = base.model_copy(
        update={
            "borrowing": base.borrowing.model_copy(
                update={"enabled": True, "shared_turnover_coupling": 0.90}
            )
        }
    )
    cfg_uncoupled = base.model_copy(
        update={
            "borrowing": base.borrowing.model_copy(
                update={"enabled": True, "shared_turnover_coupling": 0.0}
            )
        }
    )
    b_coupled = simulate_family(cfg_coupled)
    b_uncoupled = simulate_family(cfg_uncoupled)

    sem_coupled = sum(1 for e in b_coupled.events.events if e.event_kind == "semantic_shift")
    sem_uncoupled = sum(1 for e in b_uncoupled.events.events if e.event_kind == "semantic_shift")
    assert sem_coupled <= sem_uncoupled, (
        f"Expected shared_turnover_coupling=0.90 ({sem_coupled}) <= uncoupled ({sem_uncoupled})"
    )

    # Anti-loan-clobbering: no concept on any branch may have a semantic_shift event *after*
    # a borrowing event on that same branch.
    for b in (b_coupled, b_uncoupled):
        borrowed_times: dict[tuple[str, str], float] = {}
        for ev in b.events.events:
            if ev.event_kind == "borrowing":
                for cid in ev.affected_concept_ids:
                    key = (ev.branch_id, cid)
                    borrowed_times[key] = min(
                        borrowed_times.get(key, float("inf")), ev.time_from_root_ky
                    )
        for ev in b.events.events:
            if ev.event_kind == "semantic_shift":
                for cid in ev.affected_concept_ids:
                    key = (ev.branch_id, cid)
                    if key in borrowed_times:
                        assert ev.time_from_root_ky < borrowed_times[key], (
                            f"Track-A semantic_shift at t={ev.time_from_root_ky} clobbered earlier loan "
                            f"at t={borrowed_times[key]} on {key}"
                        )


def test_v02_oracle_100_percent_truth_self_replay_parity() -> None:
    """Level I _CascadeEngine achieves 100% exact self-replay parity across vertical v0.2 branches."""
    checked = 0
    mismatches: list[tuple[int, str, str, tuple[str, ...], tuple[str, ...]]] = []
    for seed in (3, 7, 17, 42):
        cfg = SimulationConfig.from_preset(
            PresetName.OPEN,
            family_id=f"SYNTH_V02_REPLAY_{seed}",
            seed=seed,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.5),
            lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=2),
            borrowing=BorrowingConfig(enabled=False),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg)
        engine = _CascadeEngine(
            phylogeny=bundle.phylogeny,
            prosody_cfg=cfg.prosody_tone,
            executable_rules_by_branch=bundle.executable_rules_by_branch,
            node_inventories=bundle.node_inventories,
            proto_lexicons=bundle.proto_lexicons,
            events=bundle.events,
        )
        non_regular: set[tuple[str, str]] = set()
        for ev in bundle.events.events:
            if ev.event_kind in ("semantic_shift", "borrowing", "morphology", "noise"):
                for cid in ev.affected_concept_ids:
                    non_regular.add((ev.branch_id, cid))
        for edge in bundle.phylogeny.edges:
            for cid, p_forms in bundle.node_forms_by_node[edge.parent_id].items():
                if (edge.branch_id, cid) in non_regular:
                    continue
                pf = p_forms[0]
                cf = bundle.node_forms_by_node[edge.child_id][cid][0]
                if pf.etymon_id != cf.etymon_id:
                    continue
                replayed = engine.replay_branch(edge.branch_id, pf)
                checked += 1
                if replayed.serialize_tokens() != cf.serialize_tokens():
                    mismatches.append(
                        (seed, edge.branch_id, cid, replayed.serialize_tokens(), cf.serialize_tokens())
                    )
    assert checked >= 200
    assert mismatches == [], f"Oracle replay mismatches (first 5): {mismatches[:5]}"


def test_v02_b2_b3_b4_s7_inventory_homeostasis_pre_noise_freeze_and_template_nativization() -> None:
    """B2/B3/B4/S7: Stationary inventories, pre-noise freeze, 0 phantom drops, & extinct affix nativization."""
    from conlang_cognate_generation.morphology.paradigms import (
        ParadigmAffixSpec,
        ParadigmTemplate,
        ParadigmTemplateSet,
        adapt_paradigm_templates_to_inventory,
    )

    # 1. B3 unit check: adapt_paradigm_templates_to_inventory nativizes extinct proto-N00 affix segments.
    tmpl_set = ParadigmTemplateSet(
        templates={
            PartOfSpeech.NOUN: ParadigmTemplate(
                template_id="TMPL_NOUN_TEST",
                profile=MorphologyProfile.FUSIONAL,
                pos=PartOfSpeech.NOUN,
                citation_cell_id="nom_sg",
                cells=(
                    ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, etymon_id="ETY_AFF_NOM", segments=()),
                    ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=False, etymon_id="ETY_AFF_ACC", segments=("p", "ɛ")),
                ),
            ),
        },
        profile=MorphologyProfile.FUSIONAL,
    )
    reduced_inv = PhonemeInventory(
        consonants=("b", "t", "k", "m", "n", "s"),
        vowels=("a", "i", "u", "e", "o"),
    )
    adapted = adapt_paradigm_templates_to_inventory(tmpl_set, reduced_inv)
    acc_segs = adapted.templates[PartOfSpeech.NOUN].cells[1].segments
    assert all(seg in reduced_inv.all_segments for seg in acc_segs)
    assert "p" not in acc_segs and "ɛ" not in acc_segs
    assert acc_segs == ("b", "e")

    # 2. RC5 pre-fieldwork inventory freeze: fieldwork transcription slips NEVER alter
    # node_inventories, while surviving lexical-diffusion / sporadic relics are faithfully
    # accounted for in node_inventories U node_marginal_inventories (0 missing, 0 phantoms).
    base_cfg = SimulationConfig.from_preset(
        PresetName.OPEN,
        family_id="SYNTH_V02_B4_FREEZE",
        seed=3,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=2),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    noisy_cfg = base_cfg.model_copy(
        update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)}
    )
    noisy_no_fw_cfg = base_cfg.model_copy(
        update={
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY).model_copy(
                update={"transcription_slip_rate": 0.0}
            )
        }
    )
    b_sterile = simulate_family(base_cfg)
    b_noisy_no_fw = simulate_family(noisy_no_fw_cfg)
    b_noisy = simulate_family(noisy_cfg)
    assert any(f.has_noise for f in b_noisy.leaf_forms)
    # Toggling fieldwork transcription slips leaves node_inventories 100% identical.
    assert b_noisy_no_fw.proto_lexicons.node_inventories == b_noisy.proto_lexicons.node_inventories
    assert (
        b_noisy_no_fw.proto_lexicons.node_marginal_inventories
        == b_noisy.proto_lexicons.node_marginal_inventories
    )
    for nid in b_noisy_no_fw.node_inventories:
        assert (
            b_noisy_no_fw.node_inventories[nid].all_segments
            == b_noisy.node_inventories[nid].all_segments
        )
        # All sterile segments remain accounted for in the noisy active inventory.
        assert set(b_sterile.node_inventories[nid].all_segments) <= set(
            b_noisy.node_inventories[nid].all_active_segments
        )

    # 3. B3 + S7 end-to-end: 0 extinct segment resurrections & 0 phantom drops on 0-rule branches (seeds 4, 6).
    root_sizes: list[int] = []
    leaf_sizes: list[int] = []
    for seed in (4, 6):
        cfg = SimulationConfig.from_preset(
            PresetName.OPEN,
            family_id=f"SYNTH_V02_B3_S7_{seed}",
            seed=seed,
            lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
            borrowing=BorrowingConfig(enabled=False),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg)
        root_sizes.append(len(bundle.proto_lexicons.node_inventories[bundle.phylogeny.root_id]))
        for lid in bundle.phylogeny.leaf_ids:
            leaf_sizes.append(len(bundle.proto_lexicons.node_inventories[lid]))
        for edge in bundle.phylogeny.edges:
            if len(bundle.executable_rules_by_branch.get(edge.branch_id, ())) == 0 and not any(
                ev.branch_id == edge.branch_id
                and ev.event_kind in {"tonogenesis", "tone_drift", "tone_loss", "morphology"}
                for ev in bundle.events.events
            ):
                p_inv = set(bundle.proto_lexicons.node_inventories[edge.parent_id])
                c_inv = set(bundle.proto_lexicons.node_inventories[edge.child_id])
                assert p_inv == c_inv, (
                    f"B3/S7 violation on 0-rule branch {edge.branch_id} (seed={seed}): "
                    f"added={sorted(c_inv - p_inv)}, dropped={sorted(p_inv - c_inv)}"
                )

    # Large-inventory open seeds (4, 6) must NOT balloon upward; standard preset stays stationary (|delta| <= 2.5).
    assert (sum(leaf_sizes) / len(leaf_sizes)) <= (sum(root_sizes) / len(root_sizes)) + 2.5
    std_roots: list[int] = []
    std_leaves: list[int] = []
    for seed in (101, 102, 103, 104):
        cfg_s = SimulationConfig.from_preset(
            PresetName.STANDARD,
            family_id=f"SYNTH_V02_B2_STD_{seed}",
            seed=seed,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
            lexicon=LexiconConfig(num_core_concepts=35, latent_pool_multiplier=2),
            oracle=OracleConfig(enabled=False),
        )
        b_s = simulate_family(cfg_s)
        std_roots.append(len(b_s.proto_lexicons.node_inventories[b_s.phylogeny.root_id]))
        for lid in b_s.phylogeny.leaf_ids:
            std_leaves.append(len(b_s.proto_lexicons.node_inventories[lid]))
    assert abs((sum(std_leaves) / len(std_leaves)) - (sum(std_roots) / len(std_roots))) <= 2.5


def test_v02_b6_s9_tonoexodus_stress_reanalysis_and_voiced_glottal_mutator() -> None:
    """B6/S9: Unaccented tonoexodus stress reanalysis in replay_branch, Level I node_prosody_cfg, and 'ɦ' mutator."""
    phylo = _make_four_leaf_phylogeny()
    p_cfg_none = ProsodyToneConfig(
        initial_tone_mode="simple",
        initial_tone_domain=ToneDomain.WORD_CULMINATIVE,
        stress_system="none",
    )
    cfg = SimulationConfig(
        family_id="SYNTH_V02_B6_S9",
        seed=21,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        prosody_tone=p_cfg_none,
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
    )

    # 1. B6(1) & B6(2): N00->N01 undergoes tonoexodus with stress reanalysis "none" -> "penultimate".
    #    - CONCEPT_001 (*pata, unaccented: tones=()): child N01->L01 & N01->L02 apply unstressed a > ə -> ('p','a','t','ə').
    #    - CONCEPT_002 (*peta, unaccented): child N01->L01 & N01->L02 merge stressed {e, eː} > i -> ('p','i','t','a').
    #      Level I at N01 MUST use node_prosody_cfg (penultimate stress) and find fiber >= 2 ({'e', 'eː'}) -> UNDERDETERMINED.
    n00_c1 = syllabify_word(
        _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "t", "a")),
        stress_system="none",
    )
    n00_c2 = syllabify_word(
        _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("p", "e", "t", "a")),
        stress_system="none",
    )
    n00_c3 = syllabify_word(
        _make_word_form(form_id="F_N00_C3", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("p", "eː", "k", "a")),
        stress_system="none",
    )
    assert n00_c1.tones == () and all(not s.stressed for s in n00_c1.syllables)

    r_unstressed_a = ExecutableSoundRule(
        rule_id="R_UNSTR_A",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "low": "+"},
        target_symbols=("a",),
        explicit_mapping={"a": "ə"},
        syllable_position="unstressed",
    )
    r_stressed_e_merge = ExecutableSoundRule(
        rule_id="R_STR_E_MERGE",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "back": "-", "high": "-", "low": "-"},
        target_symbols=("e", "eː"),
        explicit_mapping={"e": "i", "eː": "i"},
        syllable_position="stressed",
    )

    p_cfg_penult = p_cfg_none.model_copy(update={"stress_system": "penultimate"})
    n01_forms = {
        cid: syllabify_word(f.model_copy(update={"form_id": f"F_N01_{cid}", "variety_id": "N01"}), stress_system="penultimate")
        for cid, f in (("CONCEPT_001", n00_c1), ("CONCEPT_002", n00_c2), ("CONCEPT_003", n00_c3))
    }
    n02_forms = {
        cid: f.model_copy(update={"form_id": f"F_N02_{cid}", "variety_id": "N02"})
        for cid, f in (("CONCEPT_001", n00_c1), ("CONCEPT_002", n00_c2), ("CONCEPT_003", n00_c3))
    }

    def _apply_child(f: WordForm, lid: str, rules: tuple[ExecutableSoundRule, ...], pcfg: ProsodyToneConfig) -> WordForm:
        cur = f.model_copy(update={"form_id": f"F_{lid}_{f.concept_id}", "variety_id": lid})
        for r in rules:
            cur, _, _ = apply_rule_to_form(cur, r, prosody_cfg=pcfg)
        return cur

    child_rules = (r_unstressed_a, r_stressed_e_merge)
    node_forms: dict[str, dict[str, WordForm]] = {
        "N00": {"CONCEPT_001": n00_c1, "CONCEPT_002": n00_c2, "CONCEPT_003": n00_c3},
        "N01": n01_forms,
        "N02": n02_forms,
        "L01": {cid: _apply_child(f, "L01", child_rules, p_cfg_penult) for cid, f in n01_forms.items()},
        "L02": {cid: _apply_child(f, "L02", child_rules, p_cfg_penult) for cid, f in n01_forms.items()},
        "L03": {cid: _apply_child(f, "L03", (), p_cfg_none) for cid, f in n02_forms.items()},
        "L04": {cid: _apply_child(f, "L04", (), p_cfg_none) for cid, f in n02_forms.items()},
    }
    assert node_forms["L01"]["CONCEPT_001"].serialize_tokens() == ("p", "a", "t", "ə")
    assert node_forms["L01"]["CONCEPT_002"].serialize_tokens() == ("p", "i", "t", "ə")

    inv_atonal = PhonemeInventory(consonants=("p", "t", "k"), vowels=("a", "e", "eː", "i", "ə"))
    inv_tonal = inv_atonal.with_tonal_state(
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map={"H": "⁵"},
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.WORD_CULMINATIVE,
    )
    node_invs = {
        "N00": inv_tonal,
        "N01": inv_atonal,
        "N02": inv_tonal,
        "L01": inv_atonal,
        "L02": inv_atonal,
        "L03": inv_tonal,
        "L04": inv_tonal,
    }
    rules_by_branch = {
        "N00->N01": (),
        "N00->N02": (),
        "N01->L01": child_rules,
        "N01->L02": child_rules,
        "N02->L03": (),
        "N02->L04": (),
    }
    events_b6 = EventsTruthFile(
        family_id=cfg.family_id,
        events=(
            SimulationEventTruth(
                event_id="EVT_TL_N01",
                branch_id="N00->N01",
                step_order=0,
                time_from_root_ky=0.5,
                event_kind="tone_loss",
                details={"reanalyzed_stress_system": "penultimate"},
            ),
        ),
    )
    proto_file = ProtoLexiconTruthFile(
        family_id=cfg.family_id,
        dataset_id=cfg.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=tuple(
            build_proto_form_truth(node_forms[nid][cid])
            for nid in phylo.internal_node_ids
            for cid in sorted(node_forms[nid])
        ),
        node_inventories={nid: inv.all_segments for nid, inv in node_invs.items()},
    )

    # B6(1): _CascadeEngine.replay_branch on unaccented *pata across N00->N01->L01
    engine = _CascadeEngine(
        phylogeny=phylo,
        prosody_cfg=p_cfg_none,
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_invs,
        proto_lexicons=proto_file,
        events=events_b6,
    )
    replayed_n01 = engine.replay_branch("N00->N01", n00_c1)
    assert [s.stressed for s in replayed_n01.syllables] == [True, False]
    replayed_l01 = engine.replay_branch("N01->L01", replayed_n01)
    assert replayed_l01.serialize_tokens() == ("p", "a", "t", "ə")

    # B6(2): Level I at post-tonoexodus N01 catches stressed pan-clade merger {e, eː} > i as UNDERDETERMINED.
    oracle_b6, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=[node_forms[lid][cid] for lid in phylo.leaf_ids for cid in sorted(node_forms[lid])],
        proto_lexicons=proto_file,
        branch_rules=BranchRulesTruthFile(
            family_id=cfg.family_id,
            rules=(
                to_chronological_rule_truth(r_unstressed_a, branch_id="N01->L01", step_order=0, time_from_root_ky=1.4),
                to_chronological_rule_truth(r_stressed_e_merge, branch_id="N01->L01", step_order=1, time_from_root_ky=1.8, caused_merger=True),
                to_chronological_rule_truth(r_unstressed_a, branch_id="N01->L02", step_order=0, time_from_root_ky=1.4),
                to_chronological_rule_truth(r_stressed_e_merge, branch_id="N01->L02", step_order=1, time_from_root_ky=1.8, caused_merger=True),
            ),
        ),
        events=events_b6,
        paradigms=ParadigmTableTruth(family_id=cfg.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_invs,
    )
    rec_n01_c2 = next(r for r in oracle_b6.records if r.node_id == "N01" and r.concept_id == "CONCEPT_002")
    l1_sub = next(
        v for v in rec_n01_c2.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert l1_sub.recommended_validity is TargetValidity.UNDERDETERMINED
    assert {"e", "eː"} <= set(l1_sub.slot_results[1].fiber_candidates)

    # 2. S9: "ɦ" in TONOGENESIS_CODA branch_seg_mutators -> *pah > pa²¹ with {h, ɦ} in N00 is UNDERDETERMINED.
    p_cfg_s9 = ProsodyToneConfig(tonogenesis_probability=1.0, stress_system="none")
    cfg_s9 = SimulationConfig(
        family_id="SYNTH_V02_S9",
        seed=22,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        prosody_tone=p_cfg_s9,
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
    )
    root_s9 = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("p", "a", "h")),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("t", "a", "ɦ")),
    }
    tono_rule = ExecutableSoundRule(
        rule_id="R_TONO_H",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="coda",
    )
    tmap_s9 = {"A": "³³", "B": "⁵⁵", "C": "²¹", "D": "⁴⁴"}
    rbb_s9 = {"N00->N01": (tono_rule,), "N00->N02": (tono_rule,), "N01->L01": (), "N01->L02": (), "N02->L03": (), "N02->L04": ()}
    nf_s9, lf_s9 = _evolve_along_tree(
        phylo,
        root_s9,
        rbb_s9,
        tone_maps_by_node={nid: dict(tmap_s9) for nid in ("N01", "N02", "L01", "L02", "L03", "L04")},
        prosody_cfg=p_cfg_s9,
    )
    ninvs_s9 = {
        nid: (
            PhonemeInventory(consonants=("p", "t", "h", "ɦ"), vowels=("a",), is_tonal=False)
            if nid == "N00"
            else PhonemeInventory(
                consonants=("p", "t"),
                vowels=("a",),
                is_tonal=True,
                tone_categories=("A", "B", "C", "D"),
                tone_realization_map=dict(tmap_s9),
            )
        )
        for nid in nf_s9
    }
    pf_s9 = ProtoLexiconTruthFile(
        family_id=cfg_s9.family_id,
        dataset_id=cfg_s9.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=tuple(
            build_proto_form_truth(nf_s9[nid][cid])
            for nid in phylo.internal_node_ids
            for cid in sorted(nf_s9[nid])
        ),
        node_inventories={nid: inv.all_segments for nid, inv in ninvs_s9.items()},
        node_tone_realizations={nid: dict(tmap_s9) for nid in ("N01", "N02", "L01", "L02", "L03", "L04")},
    )
    eng_s9 = _CascadeEngine(
        phylogeny=phylo,
        prosody_cfg=p_cfg_s9,
        executable_rules_by_branch=rbb_s9,
        node_inventories=ninvs_s9,
        proto_lexicons=pf_s9,
        events=EventsTruthFile(family_id=cfg_s9.family_id),
    )
    assert eng_s9.branch_seg_mutators["N00->N01"] is not None
    assert "ɦ" in eng_s9.branch_seg_mutators["N00->N01"]

    oracle_s9, _ = compute_identifiability_oracle(
        config=cfg_s9,
        phylogeny=phylo,
        leaf_forms=lf_s9,
        proto_lexicons=pf_s9,
        branch_rules=BranchRulesTruthFile(
            family_id=cfg_s9.family_id,
            rules=(
                to_chronological_rule_truth(tono_rule, branch_id="N00->N01", step_order=0, time_from_root_ky=0.5, caused_tonogenesis=True),
                to_chronological_rule_truth(tono_rule, branch_id="N00->N02", step_order=0, time_from_root_ky=0.5, caused_tonogenesis=True),
            ),
        ),
        events=EventsTruthFile(family_id=cfg_s9.family_id),
        paradigms=ParadigmTableTruth(family_id=cfg_s9.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rbb_s9,
        node_inventories=ninvs_s9,
    )
    rec_s9 = next(r for r in oracle_s9.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    l1_s9 = next(
        v for v in rec_s9.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert l1_s9.recommended_validity is TargetValidity.UNDERDETERMINED
    assert {"h", "ɦ"} <= set(l1_s9.slot_results[2].fiber_candidates)


def test_v02_s8_donor_recipient_causal_loan_floor_and_metadata_sync() -> None:
    """S8: Every borrowing event respects donor & recipient causal vertical timestamps and syncs loan metadata."""
    from conlang_cognate_generation.engine.simulator import _build_global_time_grid

    total_loans_checked = 0
    for seed in (501, 505):
        cfg = SimulationConfig.from_preset(
            PresetName.HIGH_CONTACT_SPRACHBUND,
            family_id=f"SYNTH_V02_S8_{seed}",
            seed=seed,
            tree=TreeConfig(num_leaves=8, root_depth_ky=3.5),
            lexicon=LexiconConfig(num_core_concepts=35, latent_pool_multiplier=2),
            noise=NoiseConfig.for_level(NoiseLevel.STERILE),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg)
        time_grid = _build_global_time_grid(bundle.phylogeny)
        root_depth = max(bundle.phylogeny.total_depth_ky, 1e-9)
        cryptic_thresh = cfg.borrowing.cryptic_loan_age_fraction
        vert_kinds = {"sound_change", "tonogenesis", "tone_drift", "tone_loss", "morphology", "semantic_shift"}

        # Map each time slice index to the max vertical timestamp per branch in that slice
        def _slice_idx(t_val: float) -> int:
            for idx in range(len(time_grid) - 1):
                if time_grid[idx] - 1e-9 <= t_val <= time_grid[idx + 1] + 1e-9:
                    return idx
            return len(time_grid) - 2

        max_vert_by_slice_branch: dict[tuple[int, str], float] = {}
        for ev in bundle.events.events:
            if ev.event_kind in vert_kinds:
                key = (_slice_idx(ev.time_from_root_ky), ev.branch_id)
                max_vert_by_slice_branch[key] = max(
                    max_vert_by_slice_branch.get(key, -1.0), ev.time_from_root_ky
                )

        for ev in bundle.events.events:
            if ev.event_kind != "borrowing":
                continue
            total_loans_checked += 1
            s_idx = _slice_idx(ev.time_from_root_ky)
            recip_bid = ev.branch_id
            donor_bid = ev.details.get("donor_branch_id")
            if (s_idx, recip_bid) in max_vert_by_slice_branch:
                assert ev.time_from_root_ky + 1e-9 >= max_vert_by_slice_branch[(s_idx, recip_bid)]
            if isinstance(donor_bid, str) and (s_idx, donor_bid) in max_vert_by_slice_branch:
                assert ev.time_from_root_ky + 1e-9 >= max_vert_by_slice_branch[(s_idx, donor_bid)]
            expected_age = min(1.0, max(0.0, (root_depth - ev.time_from_root_ky) / root_depth))
            assert ev.details["loan_age_fraction"] == pytest.approx(expected_age, abs=1e-4)
            is_ext = bool(ev.details.get("is_external_substrate", False))
            if cfg.borrowing.loan_cognacy_mode is LoanCognacyMode.STRATIFIED:
                assert ev.details["is_cryptic"] == ((not is_ext) and (expected_age >= cryptic_thresh))

    assert total_loans_checked >= 5


# ---------------------------------------------------------------------------
# 7. v0.3 Macro Mechanisms, Dialect Linkage, Prosody/Grammar Drift & Oracle
# ---------------------------------------------------------------------------


def test_v03_sprachbund_areal_diffusion_and_post_split_dialect_linkage(tmp_path: Path) -> None:
    """v0.3 #6 & #7: Non-sister Sprachbund areal diffusion & same-island post-split linkage without echo."""
    cfg = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        family_id="SYNTH_V03_AREAL_LINK",
        seed=404,
        tree=TreeConfig(num_leaves=10, root_depth_ky=4.0),
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
        phonology=PhonologyConfig(
            areal_phon_coupling_strength=0.90,
            linkage_sharing_prob=0.65,
            linkage_window_ky=0.65,
            linkage_radius=4.5,
            initial_max_onset=1,
            initial_max_coda=2,
        ),
        borrowing=BorrowingConfig(
            enabled=True,
            lognormal_mu=1.5,
            marginal_phoneme_import_prob=0.40,
            marginal_phonologization_threshold=2,
            wanderwort_relay_prob=0.50,
        ),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
    )
    bundle = simulate_family(cfg)
    edge_by_id = {e.branch_id: e for e in bundle.phylogeny.edges}
    rule_by_bid_id = {(r.branch_id, r.rule_id): r for r in bundle.branch_rules.rules}
    sound_ev_by_bid_rid = {
        (ev.branch_id, ev.rule_id): ev
        for ev in bundle.events.events
        if ev.event_kind == "sound_change" and ev.rule_id is not None
    }

    # #6 Sprachbund areal diffusion: strictly non-sister source within 0.60 ky lag & event sync.
    areal_rules = [r for r in bundle.branch_rules.rules if r.areal_source_branch_id is not None]
    assert len(areal_rules) >= 1, "Expected >= 1 Sprachbund areal diffused rule"
    for r in areal_rules:
        src_bid = r.areal_source_branch_id
        src_rid = r.areal_source_rule_id
        assert src_bid is not None and src_rid is not None
        assert src_bid != r.branch_id
        assert edge_by_id[src_bid].parent_id != edge_by_id[r.branch_id].parent_id, (
            f"Sprachbund source {src_bid} is sister to recipient {r.branch_id}"
        )
        src_rule = rule_by_bid_id[(src_bid, src_rid)]
        assert src_rule.time_from_root_ky < r.time_from_root_ky
        assert (r.time_from_root_ky - src_rule.time_from_root_ky) <= 0.60 + 1e-6
        ev = sound_ev_by_bid_rid[(r.branch_id, r.rule_id)]
        assert ev.details.get("areal_source_branch_id") == src_bid
        assert ev.details.get("areal_source_rule_id") == src_rid

    # #7 Post-split dialect linkage: shared sister within linkage_window_ky & same island, zero echo.
    lnk_rules = [r for r in bundle.branch_rules.rules if r.linkage_group_id is not None]
    assert len(lnk_rules) >= 2, "Expected >= 1 linkage group (origin + recipient sister)"
    groups: dict[str, list] = {}
    for r in lnk_rules:
        assert r.linkage_group_id is not None and r.linkage_origin_branch_id is not None
        groups.setdefault(r.linkage_group_id, []).append(r)

    lnk_win = float(cfg.phonology.linkage_window_ky)
    for grp_id, members in groups.items():
        origin_bid = members[0].linkage_origin_branch_id
        assert origin_bid is not None
        assert all(m.linkage_origin_branch_id == origin_bid for m in members)
        # No infinite echo: each branch participates at most once in a given linkage group.
        member_bids = [m.branch_id for m in members]
        assert len(member_bids) == len(set(member_bids)), f"Echo duplicate in {grp_id}: {member_bids}"
        assert origin_bid in member_bids
        recip_members = [m for m in members if m.branch_id != origin_bid]
        assert len(recip_members) >= 1
        origin_edge = edge_by_id[origin_bid]
        origin_island = bundle.geography.branch(origin_bid).island_group_id
        for rm in recip_members:
            rec_edge = edge_by_id[rm.branch_id]
            assert rec_edge.parent_id == origin_edge.parent_id
            assert bundle.geography.branch(rm.branch_id).island_group_id == origin_island
            assert 0.0 < (rm.time_from_root_ky - rec_edge.t_start_ky) <= lnk_win + 1e-5
            ev = sound_ev_by_bid_rid[(rm.branch_id, rm.rule_id)]
            assert ev.details.get("linkage_group_id") == grp_id
            assert ev.details.get("linkage_origin_branch_id") == origin_bid

    exported = export_simulation_bundle(bundle, tmp_path)
    assert exported.validation_report.ok, f"Validation errors: {exported.validation_report.errors}"


def test_v03_prosody_shift_grammar_drift_and_oracle_counterfactual_parity() -> None:
    """v0.3 #3: End-to-end prosody_shift/grammar drift + synthetic _ProsodyShiftStep Oracle replay & Level I parity."""
    from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar

    # Part A: End-to-end simulation emits standalone stress shifts & grammar drift, populates truth dicts,
    # and achieves 100% _CascadeEngine.replay_branch parity across prosody_shift branches.
    cfg_e2e = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_V03_PROSODY_E2E",
        seed=404,
        tree=TreeConfig(num_leaves=8, root_depth_ky=4.0),
        lexicon=LexiconConfig(num_core_concepts=35, latent_pool_multiplier=2),
        phonology=PhonologyConfig(initial_max_onset=1, initial_max_coda=2, rule_rate_per_ky=4.0),
        prosody_tone=ProsodyToneConfig(standalone_stress_shift_rate_per_ky=0.55),
        borrowing=BorrowingConfig(enabled=False),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg_e2e)
    all_nids = {n.node_id for n in bundle.phylogeny.nodes}
    assert set(bundle.proto_lexicons.node_stress_systems) == all_nids
    assert set(bundle.proto_lexicons.node_syllable_grammars) == all_nids
    root_gdict = bundle.proto_lexicons.node_syllable_grammars[bundle.phylogeny.root_id]
    assert root_gdict["max_onset"] == 1
    assert root_gdict["max_coda"] == 2
    assert root_gdict["allow_initial_geminates"] is False
    ps_events = [e for e in bundle.events.events if e.event_kind == "prosody_shift"]
    assert len(ps_events) >= 1, "Expected standalone prosody_shift events"
    assert any(e.details.get("reason") == "standalone_stress_shift" for e in ps_events)
    for nid, gdict in bundle.proto_lexicons.node_syllable_grammars.items():
        assert {"max_onset", "max_coda", "allow_initial_geminates"} <= set(gdict)
        assert set(gdict) <= {"max_onset", "max_coda", "allow_initial_geminates", "allow_medial_glide"}
        assert gdict["max_onset"] >= 1 and gdict["max_coda"] >= 0

    engine_e2e = _CascadeEngine(
        phylogeny=bundle.phylogeny,
        prosody_cfg=cfg_e2e.prosody_tone,
        executable_rules_by_branch=bundle.executable_rules_by_branch,
        node_inventories=bundle.node_inventories,
        proto_lexicons=bundle.proto_lexicons,
        events=bundle.events,
        initial_grammar=SyllabificationGrammar(max_onset=1, max_coda=2),
    )
    non_regular: set[tuple[str, str]] = set()
    for ev in bundle.events.events:
        if ev.event_kind in ("semantic_shift", "borrowing", "morphology", "noise"):
            for cid in ev.affected_concept_ids:
                non_regular.add((ev.branch_id, cid))
    ps_branches = {e.branch_id for e in ps_events}
    checked_ps = 0
    for edge in bundle.phylogeny.edges:
        for cid, p_forms in bundle.node_forms_by_node[edge.parent_id].items():
            if (edge.branch_id, cid) in non_regular:
                continue
            pf = p_forms[0]
            cf = bundle.node_forms_by_node[edge.child_id][cid][0]
            if pf.etymon_id != cf.etymon_id:
                continue
            replayed = engine_e2e.replay_branch(edge.branch_id, pf)
            assert replayed.serialize_tokens() == cf.serialize_tokens()
            if edge.branch_id in ps_branches:
                checked_ps += 1
    assert checked_ps >= 10

    # Part B: Synthetic order-sensitive mid-branch _ProsodyShiftStep + Level I counterfactual parity.
    # N00 starts at (stress="initial", max_onset=1, max_coda=2):
    #   *papreta -> [p a p] (stressed) . [r e] . [t a] -> middle `p` is CODA!
    # On N00->N01:
    #   step 0: prosody_shift (stress="initial"->"penultimate", max_onset=1->2, max_coda=2->0)
    #     -> resyllabifies to [p a] . [p r e (stressed)] . [t a] -> middle `p` moves into ONSET & `e` becomes STRESSED!
    #   step 1: onset p > b -> voices BOTH onset `p`s -> `b a b r e t a`!
    # On N01->L01 & N01->L02:
    #   stressed vowel merger {e, eː} > i -> `b a b r i t a` (Level I at N01 MUST find {e, eː} fiber -> UNDERDETERMINED!).
    phylo = _make_four_leaf_phylogeny()
    g_12 = SyllabificationGrammar(max_onset=1, max_coda=2)
    g_20 = SyllabificationGrammar(max_onset=2, max_coda=0)
    p_init = ProsodyToneConfig(stress_system="initial")
    p_pen = ProsodyToneConfig(stress_system="penultimate")
    cfg_syn = SimulationConfig(
        family_id="SYNTH_V03_PS_ORACLE",
        seed=88,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        phonology=PhonologyConfig(initial_max_onset=1, initial_max_coda=2),
        prosody_tone=p_init,
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
    )

    n00_c1 = syllabify_word(
        _make_word_form(
            form_id="F_N00_C1",
            variety_id="N00",
            concept_id="CONCEPT_001",
            etymon_id="ETY_001",
            segments=("p", "a", "p", "r", "e", "t", "a"),
        ),
        grammar=g_12,
        stress_system="initial",
    )
    n00_c2 = syllabify_word(
        _make_word_form(
            form_id="F_N00_C2",
            variety_id="N00",
            concept_id="CONCEPT_002",
            etymon_id="ETY_002",
            segments=("p", "a", "k", "eː", "t", "a"),
        ),
        grammar=g_12,
        stress_system="initial",
    )
    assert n00_c1.syllables[0].coda_slot_ids == ("S_F_N00_C1_2",)
    assert n00_c1.syllables[0].stressed is True

    r_onset_p_to_b = ExecutableSoundRule(
        rule_id="R_ONS_P_B",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "voice": "-", "continuant": "-", "sonorant": "-"},
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
        syllable_position="onset",
    )
    r_stressed_e_merge = ExecutableSoundRule(
        rule_id="R_STR_E_I",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "back": "-", "high": "-", "low": "-"},
        target_symbols=("e", "eː"),
        explicit_mapping={"e": "i", "eː": "i"},
        syllable_position="stressed",
    )

    # Apply N00->N01 truth: prosody_shift (step 0) then onset p>b (step 1).
    n01_c1_shifted = syllabify_word(
        n00_c1.model_copy(update={"form_id": "F_N01_C1", "variety_id": "N01"}),
        grammar=g_20,
        stress_system="penultimate",
    )
    n01_c2_shifted = syllabify_word(
        n00_c2.model_copy(update={"form_id": "F_N01_C2", "variety_id": "N01"}),
        grammar=g_20,
        stress_system="penultimate",
    )
    n01_c1, _, _ = apply_rule_to_form(n01_c1_shifted, r_onset_p_to_b, grammar=g_20, prosody_cfg=p_pen)
    n01_c2, _, _ = apply_rule_to_form(n01_c2_shifted, r_onset_p_to_b, grammar=g_20, prosody_cfg=p_pen)
    assert n01_c1.serialize_tokens() == ("b", "a", "b", "r", "e", "t", "a")
    assert n01_c1.syllables[1].stressed is True

    def _apply_n01_leaf(f: WordForm, lid: str) -> WordForm:
        cur = f.model_copy(update={"form_id": f"F_{lid}_{f.concept_id}", "variety_id": lid})
        out, _, _ = apply_rule_to_form(cur, r_stressed_e_merge, grammar=g_20, prosody_cfg=p_pen)
        return out

    node_forms: dict[str, dict[str, WordForm]] = {
        "N00": {"CONCEPT_001": n00_c1, "CONCEPT_002": n00_c2},
        "N01": {"CONCEPT_001": n01_c1, "CONCEPT_002": n01_c2},
        "N02": {
            "CONCEPT_001": n00_c1.model_copy(update={"form_id": "F_N02_C1", "variety_id": "N02"}),
            "CONCEPT_002": n00_c2.model_copy(update={"form_id": "F_N02_C2", "variety_id": "N02"}),
        },
        "L01": {cid: _apply_n01_leaf(f, "L01") for cid, f in (("CONCEPT_001", n01_c1), ("CONCEPT_002", n01_c2))},
        "L02": {cid: _apply_n01_leaf(f, "L02") for cid, f in (("CONCEPT_001", n01_c1), ("CONCEPT_002", n01_c2))},
        "L03": {
            "CONCEPT_001": n00_c1.model_copy(update={"form_id": "F_L03_C1", "variety_id": "L03"}),
            "CONCEPT_002": n00_c2.model_copy(update={"form_id": "F_L03_C2", "variety_id": "L03"}),
        },
        "L04": {
            "CONCEPT_001": n00_c1.model_copy(update={"form_id": "F_L04_C1", "variety_id": "L04"}),
            "CONCEPT_002": n00_c2.model_copy(update={"form_id": "F_L04_C2", "variety_id": "L04"}),
        },
    }
    assert node_forms["L01"]["CONCEPT_001"].serialize_tokens() == ("b", "a", "b", "r", "i", "t", "a")

    inv_all = PhonemeInventory(
        consonants=("p", "t", "k", "b", "r"),
        vowels=("a", "e", "eː", "i"),
    )
    node_invs = {nid: inv_all for nid in node_forms}
    rules_by_branch = {
        "N00->N01": (r_onset_p_to_b,),
        "N00->N02": (),
        "N01->L01": (r_stressed_e_merge,),
        "N01->L02": (r_stressed_e_merge,),
        "N02->L03": (),
        "N02->L04": (),
    }
    events_ps = EventsTruthFile(
        family_id=cfg_syn.family_id,
        events=(
            SimulationEventTruth(
                event_id="EVT_PS_N01",
                branch_id="N00->N01",
                step_order=0,
                time_from_root_ky=0.3,
                event_kind="prosody_shift",
                details={
                    "reason": "standalone_stress_shift",
                    "previous_stress_system": "initial",
                    "reanalyzed_stress_system": "penultimate",
                    "previous_max_onset": 1,
                    "max_onset": 2,
                    "previous_max_coda": 2,
                    "max_coda": 0,
                },
            ),
            SimulationEventTruth(
                event_id="EVT_SC_N01",
                branch_id="N00->N01",
                step_order=1,
                time_from_root_ky=0.6,
                event_kind="sound_change",
                rule_id="R_ONS_P_B",
            ),
        ),
    )
    proto_ps = ProtoLexiconTruthFile(
        family_id=cfg_syn.family_id,
        dataset_id=cfg_syn.family_id,
        root_node_id="N00",
        newick=phylo.to_newick(),
        proto_forms=tuple(
            build_proto_form_truth(node_forms[nid][cid])
            for nid in phylo.internal_node_ids
            for cid in sorted(node_forms[nid])
        ),
        node_inventories={nid: inv_all.all_segments for nid in node_forms},
        node_stress_systems={
            "N00": "initial",
            "N01": "penultimate",
            "N02": "initial",
            "L01": "penultimate",
            "L02": "penultimate",
            "L03": "initial",
            "L04": "initial",
        },
        node_syllable_grammars={
            "N00": {"max_onset": 1, "max_coda": 2},
            "N01": {"max_onset": 2, "max_coda": 0},
            "N02": {"max_onset": 1, "max_coda": 2},
            "L01": {"max_onset": 2, "max_coda": 0},
            "L02": {"max_onset": 2, "max_coda": 0},
            "L03": {"max_onset": 1, "max_coda": 2},
            "L04": {"max_onset": 1, "max_coda": 2},
        },
    )

    eng_ps = _CascadeEngine(
        phylogeny=phylo,
        prosody_cfg=p_init,
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_invs,
        proto_lexicons=proto_ps,
        events=events_ps,
        initial_grammar=g_12,
    )
    assert eng_ps.node_stress_systems["N01"] == "penultimate"
    assert eng_ps.node_stress_systems["L01"] == "penultimate"
    assert eng_ps.node_grammars["N01"] == g_20
    assert eng_ps.node_grammars["L01"] == g_20

    re_n01 = eng_ps.replay_branch("N00->N01", n00_c1)
    assert re_n01.serialize_tokens() == ("b", "a", "b", "r", "e", "t", "a")
    re_l01 = eng_ps.replay_branch("N01->L01", re_n01)
    assert re_l01.serialize_tokens() == ("b", "a", "b", "r", "i", "t", "a")

    oracle_ps, _ = compute_identifiability_oracle(
        config=cfg_syn,
        phylogeny=phylo,
        leaf_forms=[node_forms[lid][cid] for lid in phylo.leaf_ids for cid in sorted(node_forms[lid])],
        proto_lexicons=proto_ps,
        branch_rules=BranchRulesTruthFile(
            family_id=cfg_syn.family_id,
            rules=(
                to_chronological_rule_truth(r_onset_p_to_b, branch_id="N00->N01", step_order=1, time_from_root_ky=0.6),
                to_chronological_rule_truth(r_stressed_e_merge, branch_id="N01->L01", step_order=0, time_from_root_ky=1.5, caused_merger=True),
                to_chronological_rule_truth(r_stressed_e_merge, branch_id="N01->L02", step_order=0, time_from_root_ky=1.5, caused_merger=True),
            ),
        ),
        events=events_ps,
        paradigms=ParadigmTableTruth(family_id=cfg_syn.family_id, morphology_profile=MorphologyProfile.ISOLATING),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_invs,
    )
    rec_n01 = next(r for r in oracle_ps.records if r.node_id == "N01" and r.concept_id == "CONCEPT_001")
    l1_n01 = next(
        v
        for v in rec_n01.level_i_by_view
        if v.regime is EvaluationRegime.BLIND_SUBTREE_ONLY and v.view is EvaluationView.RAW_TOKENS
    )
    assert l1_n01.recommended_validity is TargetValidity.UNDERDETERMINED
    assert {"e", "eː"} <= set(l1_n01.slot_results[4].fiber_candidates)


def test_v03_mechanisms_1_2_4_5_8_and_zero_noise_inventory_leak_invariance(tmp_path: Path) -> None:
    """v0.3 #1, #2, #4, #5, #8 end-to-end integration + STERILE/LIGHT_DEFAULT/FIELDWORK_NOISY inventory invariance."""
    # 1. Mechanism #1: multi-class InflectionalParadigm.class_id, class migration & contagion.
    cfg_fus = SimulationConfig.from_preset(
        PresetName.FUSIONAL_PARADIGMATIC,
        family_id="SYNTH_V03_MULTICLASS",
        seed=303,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.5),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=2),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=True),
    )
    b_fus = simulate_family(cfg_fus)
    assert {"cls_major", "cls_minor", "cls_archaic"} <= {p.class_id for p in b_fus.leaf_paradigms}
    assert any(
        e.event_kind == "morphology" and int(e.details.get("class_migrations_count", 0) or 0) > 0
        for e in b_fus.events.events
    )
    assert any(
        edge.note is not None and "class_migration:" in edge.note
        for edge in b_fus.derivation_traces.edges
    )
    assert b_fus.oracle is not None and any(r.paradigm_comparison is not None for r in b_fus.oracle.records)
    exp_fus = export_simulation_bundle(b_fus, tmp_path)
    assert exp_fus.cldf_result.has_paradigms_table is True
    assert exp_fus.validation_report.ok

    # 2. Mechanisms #4 (Wanderwoerter), #5 (grammaticalized clade affixes), #8 (core colexification shifts).
    cfg_hc = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        family_id="SYNTH_V03_MECH458",
        seed=404,
        tree=TreeConfig(num_leaves=10, root_depth_ky=4.0),
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
        morphology=MorphologyConfig(grammaticalization_probability=1.0),
        phonology=PhonologyConfig(areal_phon_coupling_strength=0.90, linkage_sharing_prob=0.65),
        borrowing=BorrowingConfig(
            enabled=True,
            lognormal_mu=1.5,
            marginal_phoneme_import_prob=0.40,
            marginal_phonologization_threshold=2,
            wanderwort_relay_prob=0.50,
        ),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    b_hc = simulate_family(cfg_hc)
    ww_events = [
        e for e in b_hc.events.events
        if e.event_kind == "borrowing" and e.details.get("wanderwort_chain_id") is not None
    ]
    assert any(int(e.details.get("wanderwort_hop", 0) or 0) >= 1 for e in ww_events)
    # Zero loan clobbering across direct AND Wanderwort-relayed loans.
    borrowed_times: dict[tuple[str, str], float] = {}
    for ev in b_hc.events.events:
        if ev.event_kind == "borrowing":
            for cid in ev.affected_concept_ids:
                key = (ev.branch_id, cid)
                borrowed_times[key] = min(borrowed_times.get(key, float("inf")), ev.time_from_root_ky)
    for ev in b_hc.events.events:
        if ev.event_kind == "semantic_shift":
            for cid in ev.affected_concept_ids:
                key = (ev.branch_id, cid)
                if key in borrowed_times:
                    assert ev.time_from_root_ky < borrowed_times[key]

    gram_events = [
        e for e in b_hc.events.events
        if e.event_kind == "morphology" and e.details.get("grammaticalized") is True
    ]
    assert len(gram_events) >= 1
    assert all(
        isinstance(e.details.get("grammaticalized_from_etymon_id"), str)
        and isinstance(e.details.get("grammaticalized_from_concept_id"), str)
        and isinstance(e.details.get("grammaticalized_source_form"), str)
        for e in gram_events
    )
    assert any(
        edge.note is not None and ":gram_from=" in edge.note
        for edge in b_hc.derivation_traces.edges
    )

    colex_events = [
        e for e in b_hc.events.events
        if e.event_kind == "semantic_shift" and e.details.get("mechanism") == "core_colex_shift"
    ]
    assert len(colex_events) >= 1
    assert any(
        edge.note is not None and "core_colex_shift:" in edge.note
        for edge in b_hc.derivation_traces.edges
    )

    # 3. Mechanism #2 (marginal loan phoneme $CLASS_ID coverage + K-threshold promotion)
    #    & Zero noise-leak invariance across STERILE vs LIGHT_DEFAULT vs FIELDWORK_NOISY.
    cfg_marg_k2 = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        family_id="SYNTH_V03_MARG_INV",
        seed=707,
        tree=TreeConfig(num_leaves=8, root_depth_ky=4.0),
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
        borrowing=BorrowingConfig(
            enabled=True,
            lognormal_mu=1.8,
            external_substrate_rate_per_100_ky=3.0,
            marginal_phoneme_import_prob=0.80,
            marginal_phonologization_threshold=2,
            wanderwort_relay_prob=0.50,
        ),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    cfg_marg_k15 = cfg_marg_k2.model_copy(
        update={"borrowing": cfg_marg_k2.borrowing.model_copy(update={"marginal_phonologization_threshold": 15})}
    )
    b_k2 = simulate_family(cfg_marg_k2)
    b_k15 = simulate_family(cfg_marg_k15)

    # K=15 keeps unpromoted marginal segments in node_marginal_inventories AND covers them in phoneme_classes.
    assert len(b_k15.proto_lexicons.node_marginal_inventories) >= 1
    pc_members = {m for c in b_k15.phoneme_classes.classes for m in c.members}
    all_core_k15 = {s for segs in b_k15.proto_lexicons.node_inventories.values() for s in segs}
    all_marg_k15 = {s for segs in b_k15.proto_lexicons.node_marginal_inventories.values() for s in segs}
    assert all_marg_k15 <= pc_members
    unpromoted_only = all_marg_k15 - all_core_k15
    if unpromoted_only:
        assert unpromoted_only <= pc_members

    # K=2 promotes marginal segments attested in >= 2 clean forms into core node_inventories.
    promoted_nodes = [
        nid for nid in sorted(b_k2.node_inventories)
        if set(b_k2.proto_lexicons.node_inventories[nid]) > set(b_k15.proto_lexicons.node_inventories[nid])
        and set(b_k15.proto_lexicons.node_marginal_inventories.get(nid, ())) > set(b_k2.proto_lexicons.node_marginal_inventories.get(nid, ()))
    ]
    assert len(promoted_nodes) >= 1, "Expected K=2 threshold to promote >= 1 marginal segment to core"

    # Zero fieldwork noise-leak invariance: toggling fieldwork transcription slips off vs on
    # at any noise level leaves node_inventories & node_marginal_inventories 100% identical,
    # while surviving lexical-diffusion / sporadic relics remain accounted for (RC5).
    b_light = simulate_family(
        cfg_marg_k2.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT)})
    )
    b_light_no_fw = simulate_family(
        cfg_marg_k2.model_copy(
            update={
                "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT).model_copy(
                    update={"transcription_slip_rate": 0.0}
                )
            }
        )
    )
    b_noisy = simulate_family(
        cfg_marg_k2.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)})
    )
    b_noisy_no_fw = simulate_family(
        cfg_marg_k2.model_copy(
            update={
                "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY).model_copy(
                    update={"transcription_slip_rate": 0.0}
                )
            }
        )
    )
    n_sterile_noise = sum(1 for f in b_k2.leaf_forms if f.has_noise)
    n_light_noise = sum(1 for f in b_light.leaf_forms if f.has_noise)
    n_noisy_noise = sum(1 for f in b_noisy.leaf_forms if f.has_noise)
    assert n_sterile_noise == 0 < n_light_noise < n_noisy_noise
    assert b_light_no_fw.proto_lexicons.node_inventories == b_light.proto_lexicons.node_inventories
    assert (
        b_light_no_fw.proto_lexicons.node_marginal_inventories
        == b_light.proto_lexicons.node_marginal_inventories
    )
    assert b_noisy_no_fw.proto_lexicons.node_inventories == b_noisy.proto_lexicons.node_inventories
    assert (
        b_noisy_no_fw.proto_lexicons.node_marginal_inventories
        == b_noisy.proto_lexicons.node_marginal_inventories
    )
    b_k2_fw_only = simulate_family(
        cfg_marg_k2.model_copy(
            update={
                "noise": NoiseConfig.for_level(NoiseLevel.STERILE).model_copy(
                    update={
                        "level": NoiseLevel.FIELDWORK_NOISY,
                        "transcription_slip_rate": 0.08,
                        "lexical_diffusion_exception_rate": 0.0,
                        "sporadic_irregularity_rate": 0.0,
                        "cognate_lumping_error_rate": 0.0,
                    }
                )
            }
        )
    )
    for nid in b_k2.node_inventories:
        assert (
            b_k2.node_inventories[nid].all_active_segments
            == b_k2_fw_only.node_inventories[nid].all_active_segments
        )
        assert (
            b_light_no_fw.node_inventories[nid].all_active_segments
            == b_light.node_inventories[nid].all_active_segments
        )
        assert (
            b_noisy_no_fw.node_inventories[nid].all_active_segments
            == b_noisy.node_inventories[nid].all_active_segments
        )


def test_v03_remediation_b1a_b1b_s2_s4_m3_m6_integration() -> None:
    """v0.3 audit regressions: B1a/B1b CRN isolation & Oracle Level II purity, S2 live snapshot & anti-double-loan, S4 borrowed-source colex guard, M3 Sprachbund 2-hop guard, and M6 clean-form inventory hygiene."""

    def _cfg(
        preset: PresetName,
        seed: int,
        n_core: int,
        *,
        noise_level: NoiseLevel | None = None,
        oracle_enabled: bool = False,
    ) -> SimulationConfig:
        base = SimulationConfig.from_preset(preset, seed=seed)
        upd: dict[str, Any] = {
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": n_core}),
            "oracle": base.oracle.model_copy(update={"enabled": oracle_enabled}),
        }
        if noise_level is not None:
            upd["noise"] = base.noise.model_copy(update={"level": noise_level})
        return base.model_copy(update=upd)

    def _assert_clean_concept_crn_invariance(preset: PresetName, seed: int, n_core: int) -> None:
        r_s = simulate_family(
            _cfg(preset, seed, n_core, noise_level=NoiseLevel.STERILE, oracle_enabled=False)
        )
        r_l = simulate_family(
            _cfg(preset, seed, n_core, noise_level=NoiseLevel.LIGHT_DEFAULT, oracle_enabled=True)
        )
        assert r_l.oracle is not None

        s_forms: dict[tuple[str, str], list[WordForm]] = {}
        for f in r_s.leaf_forms:
            s_forms.setdefault((f.concept_id, f.variety_id), []).append(f)
        l_forms: dict[tuple[str, str], list[WordForm]] = {}
        for f in r_l.leaf_forms:
            l_forms.setdefault((f.concept_id, f.variety_id), []).append(f)
        s_pars = {(p.concept_id, p.variety_id): p for p in r_s.leaf_paradigms}
        l_pars = {(p.concept_id, p.variety_id): p for p in r_l.leaf_paradigms}
        cids = sorted({f.concept_id for f in r_s.leaf_forms})
        lids = sorted({f.variety_id for f in r_s.leaf_forms})

        clean_cids: set[str] = set()
        for cid in cids:
            noisy_anywhere = False
            for lid in lids:
                if any(f.has_noise for f in l_forms[(cid, lid)]):
                    noisy_anywhere = True
                    break
                p = l_pars.get((cid, lid))
                if p is not None and any(c.form.has_noise for c in p.cells):
                    noisy_anywhere = True
                    break
            if not noisy_anywhere:
                clean_cids.add(cid)

        assert len(clean_cids) >= 1
        for cid in sorted(clean_cids):
            for lid in lids:
                fs_list = s_forms[(cid, lid)]
                fl_list = l_forms[(cid, lid)]
                assert [f.serialize_tokens() for f in fs_list] == [
                    f.serialize_tokens() for f in fl_list
                ], (
                    f"B1 CRN leak on {preset.value} seed={seed} {cid}@{lid}: "
                    f"{[f.serialize_tokens() for f in fs_list]} vs "
                    f"{[f.serialize_tokens() for f in fl_list]}"
                )
                assert [f.etymon_id for f in fs_list] == [f.etymon_id for f in fl_list]
                ps = s_pars.get((cid, lid))
                pl = l_pars.get((cid, lid))
                assert (ps.class_id if ps else None) == (pl.class_id if pl else None)

        lump_err_cids = {
            f.concept_id
            for f in r_l.leaf_forms
            if any(fid == f.form_id for fid, _ in r_l.cognate_overrides)
        }
        for rec in r_l.oracle.records:
            if rec.concept_id in clean_cids and rec.concept_id not in lump_err_cids:
                for l2 in rec.level_ii_by_view:
                    if l2.noise_ablation_delta_ned is not None:
                        assert abs(l2.noise_ablation_delta_ned) <= 1e-9, (
                            f"B1 Oracle Level II corruption on {preset.value} seed={seed} "
                            f"{rec.concept_id}@{rec.node_id} {l2.view}: {l2.noise_ablation_delta_ned}"
                        )

    # 1. B1a smoking gun: fusional_paradigmatic seed=400 (35 concepts)
    _assert_clean_concept_crn_invariance(PresetName.FUSIONAL_PARADIGMATIC, 400, 35)

    # 2. B1b smoking gun: open seed=15 (35 concepts)
    _assert_clean_concept_crn_invariance(PresetName.OPEN, 15, 35)

    # 3. S2 smoking gun: open seed=8 (40 concepts) — zero stale-donor causal violations
    res_s2 = simulate_family(_cfg(PresetName.OPEN, 8, 40, oracle_enabled=False))
    loan_events = [ev for ev in res_s2.events.events if ev.event_kind == "borrowing"]
    loan_edges_by_ev = {
        e.event_id: e for e in res_s2.derivation_traces.edges if e.tag is EdgeTag.LOAN
    }
    by_bc: dict[tuple[str, str], list[tuple[float, str, str]]] = {}
    for ev in loan_events:
        edge = loan_edges_by_ev[ev.event_id]
        cid = ev.affected_concept_ids[0]
        by_bc.setdefault((ev.branch_id, cid), []).append(
            (ev.time_from_root_ky, edge.target_form_id, ev.event_id)
        )
    for ev in loan_events:
        edge = loan_edges_by_ev[ev.event_id]
        cid = ev.affected_concept_ids[0]
        dbid = ev.details.get("donor_branch_id")
        if not isinstance(dbid, str):
            continue
        for dt, d_target_fid, dev_id in by_bc.get((dbid, cid), ()):
            if dt < ev.time_from_root_ky and edge.source_form_id != d_target_fid:
                intervening = [
                    e2
                    for e2 in res_s2.events.events
                    if e2.branch_id == dbid
                    and dt < e2.time_from_root_ky < ev.time_from_root_ky
                    and cid in e2.affected_concept_ids
                ]
                assert intervening, (
                    f"S2 stale-donor time-travel loan on {ev.event_id}: borrowed "
                    f"{edge.source_form_id} from {dbid} at t={ev.time_from_root_ky} "
                    f"after {dev_id} produced {d_target_fid} at t={dt}"
                )

    # 4. S4 smoking gun: open seed=3 (40 concepts) — zero core_colex_shift from borrowed source
    res_s4 = simulate_family(_cfg(PresetName.OPEN, 3, 40, oracle_enabled=False))
    parent_branch_of: dict[str, str | None] = {}
    branch_by_child = {e.child_id: e.branch_id for e in res_s4.phylogeny.edges}
    for e in res_s4.phylogeny.edges:
        parent_branch_of[e.branch_id] = branch_by_child.get(e.parent_id)

    loan_times_s4: dict[tuple[str, str], float] = {}
    for ev in res_s4.events.events:
        if ev.event_kind == "borrowing":
            for cid in ev.affected_concept_ids:
                key = (ev.branch_id, cid)
                loan_times_s4[key] = min(loan_times_s4.get(key, 1e9), ev.time_from_root_ky)

    for ev in res_s4.events.events:
        if (
            ev.event_kind == "semantic_shift"
            and ev.details.get("mechanism") == "core_colex_shift"
        ):
            src_cid = ev.details.get("source_core_concept_id")
            assert isinstance(src_cid, str)
            # Must not have been borrowed earlier on the same branch or any ancestor branch.
            cur_b: str | None = ev.branch_id
            while cur_b is not None:
                lt = loan_times_s4.get((cur_b, src_cid))
                if lt is not None:
                    assert cur_b == ev.branch_id and lt >= ev.time_from_root_ky, (
                        f"S4 core_colex_shift {ev.event_id} copied borrowed source {src_cid} "
                        f"(borrowed on {cur_b} at t={lt} before t={ev.time_from_root_ky})"
                    )
                cur_b = parent_branch_of.get(cur_b)

    # 5. M3: Sprachbund adopted areal rules must not be re-broadcast as 2-hop areal donors
    res_m3 = simulate_family(
        _cfg(PresetName.HIGH_CONTACT_SPRACHBUND, 500, 30, oracle_enabled=False)
    )
    for ev in res_m3.events.events:
        src_rid = ev.details.get("areal_source_rule_id")
        if isinstance(src_rid, str):
            assert not src_rid.endswith("_areal"), (
                f"M3 2-hop Sprachbund re-broadcast detected: {ev.event_id} <- {src_rid}"
            )

    # 6. M6 smoking gun: open seed=77 (40 concepts) — zero clean forms with out-of-inventory segments
    res_m6 = simulate_family(_cfg(PresetName.OPEN, 77, 40, oracle_enabled=False))
    for f in res_m6.leaf_forms:
        if not f.has_noise:
            allowed = set(res_m6.node_inventories[f.variety_id].all_active_segments)
            bad = [s.symbol for s in f.slots if s.symbol not in allowed]
            assert not bad, (
                f"M6 out-of-inventory segment {bad} on clean form {f.variety_id} {f.concept_id}: "
                f"{f.serialize_tokens()}"
            )


# ---------------------------------------------------------------------------
# v0.4 Diachronic Paradigm Evolution, Variable-Cell Oracle & CRN Tests
# ---------------------------------------------------------------------------


def test_v04_diachronic_paradigm_evolution_end_to_end_borrowing_isolating_and_crn(
    tmp_path: Path,
) -> None:
    """End-to-end v0.4 check: divergent leaf cell counts, loan cell alignment, isolating grammaticalization, replay parity, and CRN invariance."""
    # 1. Active v0.4 paradigm evolution with borrowing & Oracle enabled
    cfg_v04 = SimulationConfig(
        family_id="SYNTH_V04_E2E",
        seed=4042,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.8),
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=5,
            verb_paradigm_cells=5,
            num_inflectional_classes=2,
            paradigm_evolution_enabled=True,
            feature_gain_rate_per_ky=0.55,
            feature_loss_rate_per_ky=0.45,
            max_paradigm_cells=10,
            e_i_coupling_strength=0.90,
            cell_count_analogy_exponent=1.15,
            export_paradigms=True,
        ),
        lexicon=LexiconConfig(num_core_concepts=22, latent_pool_multiplier=2),
        borrowing=BorrowingConfig(enabled=True, lognormal_mu=1.4),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=True),
    )
    b_sterile = simulate_family(cfg_v04)

    pfe_events = [
        ev
        for ev in b_sterile.events.events
        if ev.event_kind == "morphology"
        and ev.details.get("operation")
        in ("paradigm_feature_gain", "paradigm_feature_loss", "paradigm_class_split")
    ]
    assert len(pfe_events) >= 2, "Expected active v0.4 paradigm feature evolution events"

    # (a) Daughter leaves diverge in active paradigm cell counts within the same family
    leaf_cell_sets_by_pos: dict[tuple[str, PartOfSpeech], set[tuple[str, ...]]] = {}
    for par in b_sterile.leaf_paradigms:
        if par.pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
            key = (par.variety_id, par.pos)
            leaf_cell_sets_by_pos.setdefault(key, set()).add(tuple(c.cell_id for c in par.cells))

    # Every leaf must have a single consistent cell-ID set per POS (including borrowed words!)
    for (lid, pos), cell_sets in leaf_cell_sets_by_pos.items():
        assert len(cell_sets) == 1, f"Inconsistent cell sets on {lid} ({pos.value}): {cell_sets}"

    noun_counts = [
        len(next(iter(csets)))
        for (_, pos), csets in leaf_cell_sets_by_pos.items()
        if pos is PartOfSpeech.NOUN
    ]
    verb_counts = [
        len(next(iter(csets)))
        for (_, pos), csets in leaf_cell_sets_by_pos.items()
        if pos is PartOfSpeech.VERB
    ]
    assert (min(noun_counts) < max(noun_counts)) or (min(verb_counts) < max(verb_counts)), (
        f"Expected divergent leaf cell counts across daughters: nouns={noun_counts}, verbs={verb_counts}"
    )

    # (b) Borrowed lexemes (is_loan=True) match their recipient leaf's active paradigm cell set (0 mismatches)
    loan_checked = 0
    leaf_par_by_key = {(p.variety_id, p.concept_id): p for p in b_sterile.leaf_paradigms}
    for lf in b_sterile.leaf_forms:
        if not lf.is_loan:
            continue
        par = leaf_par_by_key.get((lf.variety_id, lf.concept_id))
        if par is None or par.pos not in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
            continue
        expected_cells = next(iter(leaf_cell_sets_by_pos[(lf.variety_id, par.pos)]))
        assert tuple(c.cell_id for c in par.cells) == expected_cells
        loan_checked += 1
    assert loan_checked >= 1, "Expected >= 1 borrowed noun/verb paradigm checked for cell-set alignment"

    # (c) Zero regular branch & root-to-leaf Oracle replay mismatches across evolved paradigms
    engine = _CascadeEngine(
        phylogeny=b_sterile.phylogeny,
        prosody_cfg=cfg_v04.prosody_tone,
        executable_rules_by_branch=b_sterile.executable_rules_by_branch,
        node_inventories=b_sterile.node_inventories,
        proto_lexicons=b_sterile.proto_lexicons,
        events=b_sterile.events,
    )
    non_regular_branch_cids: set[tuple[str, str]] = set()
    for ev in b_sterile.events.events:
        if ev.event_kind in ("morphology", "semantic_shift", "borrowing", "noise", "sporadic"):
            for cid in ev.affected_concept_ids:
                non_regular_branch_cids.add((ev.branch_id, cid))
    for edge_tr in b_sterile.derivation_traces.edges:
        if edge_tr.tag in (
            EdgeTag.ANALOGY,
            EdgeTag.CITATION_SHIFT,
            EdgeTag.LOAN,
            EdgeTag.SEM_SHIFT,
            EdgeTag.AFFIX,
            EdgeTag.FUSION,
            EdgeTag.COMPOUND,
            EdgeTag.REDUP,
            EdgeTag.NOISE,
        ):
            # Mark concept conservatively via form_id prefix F_<node>_<CONCEPT_NNN>_...
            parts = edge_tr.target_form_id.split("_")
            if len(parts) >= 4 and parts[2] == "CONCEPT":
                non_regular_branch_cids.add((edge_tr.branch_id, f"CONCEPT_{parts[3]}"))

    par_by_node_cid = {(p.variety_id, p.concept_id): p for p in b_sterile.paradigms.paradigms}
    branch_replays_checked = 0
    for edge in b_sterile.phylogeny.preorder_edges():
        for cid in sorted(b_sterile.node_forms_by_node[edge.parent_id]):
            if (edge.branch_id, cid) in non_regular_branch_cids:
                continue
            p_par = par_by_node_cid.get((edge.parent_id, cid))
            c_par = par_by_node_cid.get((edge.child_id, cid))
            if p_par is None or c_par is None or p_par.class_id != c_par.class_id:
                continue
            c_cells = {c.cell_id: c for c in c_par.cells}
            for p_cell in p_par.cells:
                c_cell = c_cells.get(p_cell.cell_id)
                if c_cell is None or c_cell.form.etymon_id != p_cell.form.etymon_id:
                    continue
                if c_cell.form.is_loan or c_cell.form.has_noise:
                    continue
                replayed = engine.replay_branch(edge.branch_id, p_cell.form)
                assert replayed.serialize_tokens() == c_cell.form.serialize_tokens(), (
                    f"Regular branch replay mismatch on {edge.branch_id} {cid}.{p_cell.cell_id}"
                )
                branch_replays_checked += 1
    assert branch_replays_checked >= 20

    # Export & validate evolved bundle
    exp_v04 = export_simulation_bundle(
        b_sterile, tmp_path / "e2e_v04", export_paradigms=True, export_schemas=False
    )
    assert exp_v04.cldf_result.has_paradigms_table is True
    assert validate_bundle(exp_v04.bundle_root, strict_dir_name=True, require_truth=True).ok

    # 2. Isolating-root grammaticalization exports and passes validate_bundle(..., export_paradigms=True)
    cfg_iso_gram = SimulationConfig(
        family_id="SYNTH_V04_ISO_GRAM",
        seed=4042,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.5),
        morphology=MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            paradigm_evolution_enabled=True,
            allow_isolating_grammaticalization=True,
            feature_gain_rate_per_ky=1.20,
            feature_loss_rate_per_ky=0.05,
            max_paradigm_cells=6,
            export_paradigms=True,
        ),
        lexicon=LexiconConfig(num_core_concepts=16, latent_pool_multiplier=2),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    b_iso = simulate_family(cfg_iso_gram)
    root_iso_pars = [p for p in b_iso.paradigms.paradigms if p.variety_id == "N00"]
    assert root_iso_pars and all(len(p.cells) == 1 for p in root_iso_pars)
    max_leaf_iso_cells = max(len(p.cells) for p in b_iso.leaf_paradigms)
    assert max_leaf_iso_cells >= 2, "Expected isolating root to grammaticalize >= 2-cell daughter paradigms"

    exp_iso = export_simulation_bundle(
        b_iso, tmp_path / "iso_gram", export_paradigms=True, export_schemas=False
    )
    assert exp_iso.cldf_result.has_paradigms_table is True
    assert exp_iso.cldf_result.num_paradigm_rows > 0
    assert (exp_iso.bundle_root / "truth" / "paradigms.json").is_file()
    assert (exp_iso.bundle_root / "cldf" / "paradigms.csv").is_file()
    iso_report = validate_bundle(exp_iso.bundle_root, strict_dir_name=True, require_truth=True)
    assert iso_report.ok, f"Isolating grammaticalization validation failed: {iso_report.errors}"

    # 3. CRN noise-ablation invariance (STERILE vs FIELDWORK_NOISY with active paradigm_feature_gain/loss)
    cfg_v04_noisy = cfg_v04.model_copy(
        update={
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=False),
        }
    )
    b_noisy = simulate_family(cfg_v04_noisy)

    assert b_sterile.phylogeny == b_noisy.phylogeny
    # Under Iter-7 SP2, sporadic/diffusion skips on a 1-hit companion rule during Track C may drop
    # that specific 0-hit rule and log it under `branch_diagnostics[bid]["dropped_zero_hit_rules"]`.
    # Every non-dropped rule's identity, ordering, timing, and DSL remain 100% CRN-invariant!
    noisy_dropped_keys: set[tuple[str, str]] = {
        (bid, rid)
        for bid, diag in b_noisy.typology_tail_events.branch_diagnostics.items()
        for rid in diag.get("dropped_zero_hit_rules", ())
    }
    sterile_dropped_keys: set[tuple[str, str]] = {
        (bid, rid)
        for bid, diag in b_sterile.typology_tail_events.branch_diagnostics.items()
        for rid in diag.get("dropped_zero_hit_rules", ())
    }
    either_dropped = noisy_dropped_keys | sterile_dropped_keys
    assert {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in either_dropped)
        for bid, rules in b_sterile.executable_rules_by_branch.items()
    } == {
        bid: tuple(r for r in rules if (bid, r.rule_id) not in either_dropped)
        for bid, rules in b_noisy.executable_rules_by_branch.items()
    }
    assert [
        r.model_copy(update={"affected_form_count": 0, "step_order": 0})
        for r in b_sterile.branch_rules.rules
        if (r.branch_id, r.rule_id) not in either_dropped
    ] == [
        r.model_copy(update={"affected_form_count": 0, "step_order": 0})
        for r in b_noisy.branch_rules.rules
        if (r.branch_id, r.rule_id) not in either_dropped
    ]
    assert sum(1 for f in b_sterile.leaf_forms if f.has_noise) == 0
    assert sum(1 for f in b_noisy.leaf_forms if f.has_noise) > 0

    pfe_ops = ("paradigm_feature_gain", "paradigm_feature_loss", "paradigm_class_split")
    sterile_pfe = [
        (e.event_id, e.branch_id, e.details.get("operation"), e.details.get("added_cells"), e.details.get("removed_cells"))
        for e in b_sterile.events.events
        if e.event_kind == "morphology" and e.details.get("operation") in pfe_ops
    ]
    noisy_pfe = [
        (e.event_id, e.branch_id, e.details.get("operation"), e.details.get("added_cells"), e.details.get("removed_cells"))
        for e in b_noisy.events.events
        if e.event_kind == "morphology" and e.details.get("operation") in pfe_ops
    ]
    assert sterile_pfe == noisy_pfe and len(sterile_pfe) >= 2
    # RC5 pre-fieldwork inventory freeze: toggling fieldwork transcription slips leaves
    # node_inventories 100% identical while diffusion/sporadic relics are faithfully accounted for.
    b_noisy_no_fw = simulate_family(
        cfg_v04_noisy.model_copy(
            update={
                "noise": cfg_v04_noisy.noise.model_copy(update={"transcription_slip_rate": 0.0})
            }
        )
    )
    assert b_noisy_no_fw.node_inventories == b_noisy.node_inventories

    sterile_cs = [
        (e.event_id, e.branch_id, e.affected_concept_ids, e.details.get("to_cell_id"))
        for e in b_sterile.events.events
        if e.event_kind == "morphology" and e.details.get("operation") == "citation_cell_shift"
    ]
    noisy_cs = [
        (e.event_id, e.branch_id, e.affected_concept_ids, e.details.get("to_cell_id"))
        for e in b_noisy.events.events
        if e.event_kind == "morphology" and e.details.get("operation") == "citation_cell_shift"
    ]
    assert sterile_cs == noisy_cs

    sterile_leaf_cell_map = {
        (p.variety_id, p.concept_id): (p.class_id, tuple(c.cell_id for c in p.cells))
        for p in b_sterile.leaf_paradigms
    }
    noisy_leaf_cell_map = {
        (p.variety_id, p.concept_id): (p.class_id, tuple(c.cell_id for c in p.cells))
        for p in b_noisy.leaf_paradigms
    }
    assert sterile_leaf_cell_map == noisy_leaf_cell_map

    sterile_by_fid = {f.form_id: f.serialize_tokens() for f in b_sterile.leaf_forms}
    for f in b_noisy.leaf_forms:
        if f.has_noise or f.is_loan:
            continue
        par = b_noisy.node_paradigms_by_node[f.variety_id].get(f.concept_id)
        if par is not None and any(c.form.has_noise for c in par.cells):
            continue
        assert sterile_by_fid.get(f.form_id) == f.serialize_tokens()


def test_v04_oracle_variable_cell_paradigm_comparison_and_replay() -> None:
    """Variable-cell ParadigmRecoverabilityComparison resolves ambiguity when one sister retains an oblique cell while the other lost it."""
    phylo = _make_four_leaf_phylogeny()
    cfg = SimulationConfig(
        family_id="SYNTH_V04_VARCELL",
        seed=405,
        tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=3,
            verb_paradigm_cells=3,
            paradigm_evolution_enabled=True,
        ),
        lexicon=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=True, compute_level_ii=True, compute_paradigm_comparison=True),
    )

    root_cit = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1_nom", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("r", "a", "d"), cell_id="nom_sg"),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2_nom", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("r", "a", "t"), cell_id="nom_sg"),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3_nom", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("d", "a", "m"), cell_id="nom_sg"),
    }
    root_gen = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1_gen", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("r", "a", "d"), cell_id="gen_sg", suffix_segments=("a",), suffix_etymon_id="ETY_AFFIX_GEN"),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2_gen", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("r", "a", "t"), cell_id="gen_sg", suffix_segments=("a",), suffix_etymon_id="ETY_AFFIX_GEN"),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3_gen", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("d", "a", "m"), cell_id="gen_sg", suffix_segments=("a",), suffix_etymon_id="ETY_AFFIX_GEN"),
    }
    root_loc = {
        "CONCEPT_001": _make_word_form(form_id="F_N00_C1_loc", variety_id="N00", concept_id="CONCEPT_001", etymon_id="ETY_001", segments=("r", "a", "d"), cell_id="loc_sg", suffix_segments=("i",), suffix_etymon_id="ETY_AFFIX_LOC"),
        "CONCEPT_002": _make_word_form(form_id="F_N00_C2_loc", variety_id="N00", concept_id="CONCEPT_002", etymon_id="ETY_002", segments=("r", "a", "t"), cell_id="loc_sg", suffix_segments=("i",), suffix_etymon_id="ETY_AFFIX_LOC"),
        "CONCEPT_003": _make_word_form(form_id="F_N00_C3_loc", variety_id="N00", concept_id="CONCEPT_003", etymon_id="ETY_003", segments=("d", "a", "m"), cell_id="loc_sg", suffix_segments=("i",), suffix_etymon_id="ETY_AFFIX_LOC"),
    }

    devoice_w = ExecutableSoundRule(
        rule_id="R_W_DEV_V04",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
    )
    devoice_e = ExecutableSoundRule(
        rule_id="R_E_DEV_V04",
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
    node_gen, _ = _evolve_along_tree(phylo, root_gen, rules_by_branch)
    node_loc, _ = _evolve_along_tree(phylo, root_loc, rules_by_branch)

    # Clade N01 retains gen_sg & innovates nom_pl (-os) on L01/L02; sister clade N02 loses gen_sg & loc_sg (1 cell!)
    all_paradigms: list[InflectionalParadigm] = []
    for node in phylo.preorder_nodes():
        nid = node.node_id
        for cid in sorted(node_cit[nid]):
            f_cit = node_cit[nid][cid].model_copy(update={"form_id": f"F_{nid}_{cid}_nom", "cell_id": "nom_sg"})
            cells_list: list[ParadigmCell] = [
                ParadigmCell(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, form=f_cit)
            ]
            if nid in ("N00", "N01", "L01", "L02"):
                f_gen = node_gen[nid][cid].model_copy(update={"form_id": f"F_{nid}_{cid}_gen", "cell_id": "gen_sg"})
                cells_list.append(
                    ParadigmCell(cell_id="gen_sg", features=("GEN", "SG"), is_citation=False, form=f_gen)
                )
            if nid == "N00":
                f_loc = node_loc[nid][cid].model_copy(update={"form_id": f"F_{nid}_{cid}_loc", "cell_id": "loc_sg"})
                cells_list.append(
                    ParadigmCell(cell_id="loc_sg", features=("LOC", "SG"), is_citation=False, form=f_loc)
                )
            if nid in ("L01", "L02"):
                # Daughter-innovated nom_pl cell present in >= 2 cognate leaves of N01
                base_segs = tuple(s.symbol for s in root_cit[cid].slots)
                f_pl = _make_word_form(
                    form_id=f"F_{nid}_{cid}_nom_pl_fg1",
                    variety_id=nid,
                    concept_id=cid,
                    etymon_id=f_cit.etymon_id,
                    segments=base_segs,
                    cell_id="nom_pl",
                    suffix_segments=("o", "s"),
                    suffix_etymon_id="ETY_AFFIX_PL_NEW",
                )
                cells_list.append(
                    ParadigmCell(cell_id="nom_pl", features=("NOM", "PL"), is_citation=False, form=f_pl)
                )
            all_paradigms.append(
                InflectionalParadigm(
                    paradigm_id=f"PAR_{nid}_{cid}",
                    variety_id=nid,
                    concept_id=cid,
                    pos=PartOfSpeech.NOUN,
                    class_id="cls_major",
                    stem_etymon_id=f_cit.etymon_id,
                    citation_cell_id="nom_sg",
                    cells=tuple(cells_list),
                )
            )

    # Confirm variable cell counts across sisters: L01/L02 have 3 cells, L03/L04 have 1 cell!
    leaf_cell_counts = {
        p.variety_id: len(p.cells)
        for p in all_paradigms
        if p.concept_id == "CONCEPT_001" and p.variety_id in phylo.leaf_ids
    }
    assert leaf_cell_counts == {"L01": 3, "L02": 3, "L03": 1, "L04": 1}

    node_inventories = {
        nid: PhonemeInventory.from_forms(
            [c.form for p in all_paradigms if p.variety_id == nid for c in p.cells]
        )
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
    events_v04 = EventsTruthFile(
        family_id=cfg.family_id,
        events=(
            SimulationEventTruth(
                event_id="EVT_LOSS_N02",
                branch_id="N00->N02",
                step_order=1,
                time_from_root_ky=0.8,
                event_kind="morphology",
                affected_concept_ids=("CONCEPT_001", "CONCEPT_002", "CONCEPT_003"),
                details={
                    "operation": "paradigm_feature_loss",
                    "pos": "noun",
                    "removed_cells": "gen_sg,loc_sg",
                    "cells_before": 3,
                    "cells_after": 1,
                },
            ),
            SimulationEventTruth(
                event_id="EVT_GAIN_L01",
                branch_id="N01->L01",
                step_order=1,
                time_from_root_ky=1.6,
                event_kind="morphology",
                affected_concept_ids=("CONCEPT_001", "CONCEPT_002", "CONCEPT_003"),
                details={
                    "operation": "paradigm_feature_gain",
                    "pos": "noun",
                    "added_cells": "nom_pl",
                    "cells_before": 2,
                    "cells_after": 3,
                },
            ),
        ),
    )

    # Regular path replay parity check on surviving retained cells
    eng = _CascadeEngine(
        phylogeny=phylo,
        prosody_cfg=cfg.prosody_tone,
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
        proto_lexicons=proto_file,
        events=events_v04,
    )
    for lid in ("L01", "L02"):
        assert eng.replay_path("N00", lid, root_gen["CONCEPT_001"]).serialize_tokens() == (
            "r", "a", "d", "-", "a"
        )
    for lid in phylo.leaf_ids:
        assert eng.replay_path("N00", lid, root_cit["CONCEPT_001"]).serialize_tokens() == ("r", "a", "t")

    oracle_file, _ = compute_identifiability_oracle(
        config=cfg,
        phylogeny=phylo,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_file,
        branch_rules=branch_rules_file,
        events=events_v04,
        paradigms=ParadigmTableTruth(
            family_id=cfg.family_id,
            morphology_profile=MorphologyProfile.AGGLUTINATIVE,
            paradigms=tuple(all_paradigms),
        ),
        executable_rules_by_branch=rules_by_branch,
        node_inventories=node_inventories,
    )

    rec_n00 = next(r for r in oracle_file.records if r.node_id == "N00" and r.concept_id == "CONCEPT_001")
    assert rec_n00.paradigm_comparison is not None
    assert rec_n00.paradigm_comparison.citation_only_fiber_size >= 2
    assert rec_n00.paradigm_comparison.with_paradigms_fiber_size == 1
    assert rec_n00.paradigm_comparison.paradigm_resolves_ambiguity is True
    assert (
        rec_n00.paradigm_comparison.with_paradigms_loo_ctmc_posterior
        >= rec_n00.paradigm_comparison.citation_only_loo_ctmc_posterior
    )




