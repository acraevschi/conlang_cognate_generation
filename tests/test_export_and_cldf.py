"""Tests for CLDF wordlist writer, sidecar bundle writer, WorkbenchPayload adapter, and validator."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unicodedata

import newick
import pycldf
import pytest

from conlang_cognate_generation import __version__
from conlang_cognate_generation.export import (
    SEGMENT_SLICE_PROPERTY_URL,
    build_blind_export_maps,
    build_proto_form_truth,
    build_workbench_payload_dict,
    compute_cldf_dataset_sha256,
    export_workbench_from_bundle,
    resolve_cognate_assignment,
    resolve_paradigm_stem_cognateset,
    validate_bundle,
    write_cldf_wordlist,
    write_sidecar_bundle,
    write_workbench_payload,
)
from conlang_cognate_generation.export.workbench_adapter import (
    _build_proto_lexical_form_dict,
    _select_view_validity,
)
from conlang_cognate_generation.phonology.rules import compile_phoneme_classes_file
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas import (
    EXPORTABLE_SCHEMA_MODELS,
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
    EventsTruthFile,
    GenerationManifest,
    GoldEvidenceKind,
    IdentifiabilityFailureMode,
    IdentifiabilityOracleFile,
    InflectionalParadigm,
    Level0LexicalAssessment,
    LevelIFormReplayResult,
    LevelIIReferenceResult,
    LevelISlotReplayResult,
    LoanCognacyMode,
    Morph,
    MorphologyProfile,
    MorphRole,
    ParadigmCell,
    ParadigmRecoverabilityComparison,
    ParadigmTableTruth,
    PartOfSpeech,
    PhonemeClassDefinition,
    PhonemeClassFile,
    PhonemeEntrySpec,
    PresetName,
    ProtoLexiconTruthFile,
    RuleFamily,
    SegSlot,
    SimulationConfig,
    SimulationEventTruth,
    TargetValidity,
    ToneAuto,
    ViewSliceSummary,
    ViewValidityRecord,
    WordForm,
)
from conlang_cognate_generation.tree import simulate_geography, simulate_phylogeny


# ---------------------------------------------------------------------------
# Rich Multi-Morpheme Tonal + Paradigm + Loan + Tie Fixture Builder
# ---------------------------------------------------------------------------


def _make_multimorpheme_tonal_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    root_onset: str,
    root_vowel: str,
    root_coda: str,
    sfx_vowel: str,
    tone_a: str,
    tone_b: str,
    etymon_root: str = "ETY_001",
    etymon_sfx: str = "ETY_SFX_01",
    cell_id: str = "NOM.SG",
) -> WordForm:
    """Heterosyllabic tonal multi-morpheme form: C V <tone_a> C + V <tone_b>."""
    return WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=(
            SegSlot(slot_id="s0", symbol=root_onset, morph_id="m_root"),
            SegSlot(slot_id="s1", symbol=root_vowel, morph_id="m_root"),
            SegSlot(slot_id="s2", symbol=root_coda, morph_id="m_root"),
            SegSlot(slot_id="s3", symbol=sfx_vowel, morph_id="m_sfx"),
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
            Morph(morph_id="m_root", etymon_id=etymon_root, role=MorphRole.ROOT),
            Morph(morph_id="m_sfx", etymon_id=etymon_sfx, role=MorphRole.SUFFIX),
        ),
        tones=(
            ToneAuto(
                tone_id="t0",
                targets=("H",),
                docked_nucleus_slot_id="s1",
                surface_chao=tone_a,
                tone_category="A",
            ),
            ToneAuto(
                tone_id="t1",
                targets=("M", "L"),
                docked_nucleus_slot_id="s3",
                surface_chao=tone_b,
                tone_category="B",
            ),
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
        etymon_id=etymon_root,
    )


def _make_simple_tonal_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    symbols: tuple[str, ...],
    tone_chao: str,
    etymon_id: str,
) -> WordForm:
    slots = tuple(
        SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="m_root")
        for i, sym in enumerate(symbols)
    )
    return WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        slots=slots,
        morphs=(Morph(morph_id="m_root", etymon_id=etymon_id, role=MorphRole.ROOT),),
        tones=(
            ToneAuto(
                tone_id="t0",
                targets=("M", "H"),
                docked_nucleus_slot_id="s1",
                surface_chao=tone_chao,
                tone_category="C",
            ),
        ),
        syllables=(
            DerivedSyllable(
                syllable_index=0,
                onset_slot_ids=("s0",),
                nucleus_slot_ids=("s1",),
                coda_slot_ids=tuple(f"s{i}" for i in range(2, len(symbols))),
                stressed=True,
                tone_id="t0",
            ),
        ),
        etymon_id=etymon_id,
    )


def _make_dash_boundary_loan_form(
    *,
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_left: str,
    etymon_right: str,
    is_loan: bool,
    loan_event_id: str | None = None,
) -> WordForm:
    return WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        slots=(
            SegSlot(slot_id="s0", symbol="t", morph_id="m_l", is_borrowed=is_loan),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_l", is_borrowed=is_loan),
            SegSlot(slot_id="s2", symbol="k", morph_id="m_r", is_borrowed=is_loan),
            SegSlot(slot_id="s3", symbol="o", morph_id="m_r", is_borrowed=is_loan),
        ),
        boundaries=(
            BoundarySlot(
                boundary_id="b0",
                symbol="-",
                after_slot_index=1,
                left_morph_id="m_l",
                right_morph_id="m_r",
            ),
        ),
        morphs=(
            Morph(
                morph_id="m_l",
                etymon_id=etymon_left,
                role=MorphRole.ROOT,
                is_borrowed=is_loan,
                donor_node_id="L01" if is_loan else None,
            ),
            Morph(
                morph_id="m_r",
                etymon_id=etymon_right,
                role=MorphRole.SUFFIX,
                is_borrowed=is_loan,
                donor_node_id="L01" if is_loan else None,
            ),
        ),
        etymon_id=etymon_left,
        is_loan=is_loan,
        loan_event_id=loan_event_id,
    )


def _build_rich_synthetic_fixture(
    *,
    family_id: str = "SYNTH_GOLDEN_EXPORT",
    loan_mode: LoanCognacyMode = LoanCognacyMode.STRATIFIED,
    export_paradigms: bool = True,
) -> dict[str, object]:
    config = SimulationConfig.from_preset(
        PresetName.GOLDEN_FIXTURE,
        family_id=family_id,
        seed=20260401,
        borrowing={"loan_cognacy_mode": loan_mode},
        morphology={
            "profile": MorphologyProfile.AGGLUTINATIVE,
            "noun_paradigm_cells": 4,
            "verb_paradigm_cells": 4,
            "export_paradigms": export_paradigms,
        },
        emit_workbench_payload=True,
    )
    seeds = SeedHierarchy(master_seed=config.seed)
    phylo = simulate_phylogeny(config.tree, seeds)
    geo = simulate_geography(phylo, config.geography_rate, seeds, borrowing_config=config.borrowing)

    leaf_forms: list[WordForm] = []
    leaf_paradigms: list[InflectionalParadigm] = []
    all_paradigms: list[InflectionalParadigm] = []

    vowel_cycle = ("a", "e", "o", "a", "i", "u")
    tone_cycle = ("⁵⁵", "⁴⁴", "⁵⁵", "³³", "⁵⁵", "²¹⁴")

    for idx, lid in enumerate(phylo.leaf_ids):
        # Concept 1: multi-morpheme tonal word + 2-cell paradigm
        c1_nom = _make_multimorpheme_tonal_form(
            form_id=f"F_{lid}_C001",
            variety_id=lid,
            concept_id="CONCEPT_001",
            root_onset="p" if idx % 2 == 0 else "b",
            root_vowel=vowel_cycle[idx % len(vowel_cycle)],
            root_coda="t",
            sfx_vowel="i",
            tone_a=tone_cycle[idx % len(tone_cycle)],
            tone_b="²¹",
            cell_id="NOM.SG",
        )
        c1_gen = _make_multimorpheme_tonal_form(
            form_id=f"F_{lid}_C001_GEN",
            variety_id=lid,
            concept_id="CONCEPT_001",
            root_onset="p" if idx % 2 == 0 else "b",
            root_vowel=vowel_cycle[idx % len(vowel_cycle)],
            root_coda="t",
            sfx_vowel="u",
            tone_a=tone_cycle[idx % len(tone_cycle)],
            tone_b="³⁵",
            etymon_sfx="ETY_SFX_GEN",
            cell_id="GEN.SG",
        )
        leaf_forms.append(c1_nom)
        par = InflectionalParadigm(
            paradigm_id=f"PAR_{lid}_C001",
            variety_id=lid,
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            stem_etymon_id="ETY_001",
            citation_cell_id="NOM.SG",
            cells=(
                ParadigmCell(cell_id="NOM.SG", features=("NOM", "SG"), is_citation=True, form=c1_nom),
                ParadigmCell(cell_id="GEN.SG", features=("GEN", "SG"), is_citation=False, form=c1_gen),
            ),
        )
        leaf_paradigms.append(par)
        all_paradigms.append(par)

        # Concept 2: tonal word with lost-trigger tie at root
        c2 = _make_simple_tonal_form(
            form_id=f"F_{lid}_C002",
            variety_id=lid,
            concept_id="CONCEPT_002",
            symbols=("k", "y", "t"),
            tone_chao="³⁵" if idx % 2 == 0 else "⁵¹",
            etymon_id="ETY_002",
        )
        leaf_forms.append(c2)

        # Concept 3: dash-boundary form with one borrowed leaf and one leaf synonym
        is_loan = idx == len(phylo.leaf_ids) - 1
        c3 = _make_dash_boundary_loan_form(
            form_id=f"F_{lid}_C003",
            variety_id=lid,
            concept_id="CONCEPT_003",
            etymon_left="ETY_003",
            etymon_right="ETY_SFX_03",
            is_loan=is_loan,
            loan_event_id="LOAN_01" if is_loan else None,
        )
        leaf_forms.append(c3)
        if idx == 0:
            # Add observed-leaf synonym on L01 for CONCEPT_003 (must keep beam_rank=None)
            c3_syn = _make_simple_tonal_form(
                form_id=f"F_{lid}_C003_SYN",
                variety_id=lid,
                concept_id="CONCEPT_003",
                symbols=("m", "a", "n"),
                tone_chao="³³",
                etymon_id="ETY_003_SYN",
            )
            leaf_forms.append(c3_syn)

    # Build internal-node proto forms (every internal node gets C001 validated, C002 underdetermined under raw_tokens / validated under segmental_only, C003 validated).
    proto_forms = []
    for nid in phylo.internal_node_ids:
        pf1_wf = _make_multimorpheme_tonal_form(
            form_id=f"PF_{nid}_C001",
            variety_id=nid,
            concept_id="CONCEPT_001",
            root_onset="p",
            root_vowel="a",
            root_coda="t",
            sfx_vowel="i",
            tone_a="⁵⁵",
            tone_b="²¹",
        )
        proto_forms.append(
            build_proto_form_truth(
                pf1_wf,
                validity_by_view=(
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.RAW_TOKENS,
                        validity=TargetValidity.VALIDATED,
                        note="Uniquely identifiable multi-morpheme tonal proto-form",
                    ),
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.SEGMENTAL_ONLY,
                        validity=TargetValidity.VALIDATED,
                    ),
                ),
            )
        )

        pf2_wf = _make_simple_tonal_form(
            form_id=f"PF_{nid}_C002",
            variety_id=nid,
            concept_id="CONCEPT_002",
            symbols=("k", "u", "t"),
            tone_chao="³⁵",
            etymon_id="ETY_002",
        )
        proto_forms.append(
            build_proto_form_truth(
                pf2_wf,
                validity_by_view=(
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.RAW_TOKENS,
                        validity=TargetValidity.UNDERDETERMINED,
                        note="Secondary split lost trigger + tonal contour tie",
                        tie_alternatives=(
                            ("k", "u", "t", "³⁵"),
                            ("k", "y", "t", "³⁵"),
                            ("k", "u", "t", "⁵¹"),
                            ("k", "y", "t", "⁵¹"),
                            ("k", "o", "t", "³⁵"),  # 5th alt must be capped at K_max=4
                        ),
                    ),
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.SEGMENTAL_ONLY,
                        validity=TargetValidity.VALIDATED,
                        note="Identifiable once tone tokens are stripped",
                    ),
                ),
            )
        )

        pf3_wf = _make_dash_boundary_loan_form(
            form_id=f"PF_{nid}_C003",
            variety_id=nid,
            concept_id="CONCEPT_003",
            etymon_left="ETY_003",
            etymon_right="ETY_SFX_03",
            is_loan=False,
        )
        proto_forms.append(
            build_proto_form_truth(
                pf3_wf,
                validity_by_view=(
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.RAW_TOKENS,
                        validity=TargetValidity.VALIDATED,
                    ),
                    ViewValidityRecord(
                        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                        view=EvaluationView.SEGMENTAL_ONLY,
                        validity=TargetValidity.VALIDATED,
                    ),
                ),
            )
        )

        # Internal paradigm (belongs ONLY in truth/paradigms.json, never in blind CLDF)
        all_paradigms.append(
            InflectionalParadigm(
                paradigm_id=f"PAR_{nid}_C001",
                variety_id=nid,
                concept_id="CONCEPT_001",
                pos=PartOfSpeech.NOUN,
                stem_etymon_id="ETY_001",
                citation_cell_id="NOM.SG",
                cells=(
                    ParadigmCell(
                        cell_id="NOM.SG",
                        features=("NOM", "SG"),
                        is_citation=True,
                        form=pf1_wf,
                    ),
                ),
            )
        )

    proto_lexicons = ProtoLexiconTruthFile(
        family_id=family_id,
        dataset_id=family_id,
        root_node_id=phylo.root_id,
        newick=phylo.to_newick(),
        node_geographies=geo.to_geography_truth(),
        proto_forms=tuple(proto_forms),
        node_inventories={
            phylo.root_id: ("p", "b", "t", "k", "m", "n", "a", "e", "i", "o", "u", "y"),
        },
        node_tone_realizations={
            phylo.root_id: {"H": "⁵⁵", "ML": "²¹", "MH": "³⁵"},
        },
    )

    first_edge = phylo.preorder_edges()[0]
    branch_rules = BranchRulesTruthFile(
        family_id=family_id,
        rules=(
            ChronologicalRuleTruth(
                rule_id="R001",
                branch_id=first_edge.branch_id,
                step_order=0,
                time_from_root_ky=0.5,
                rule_family=RuleFamily.LENITION,
                target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "voice": "-"},
                feature_delta={"voice": "+"},
                dsl_projection="$VOICELESS_STOP > $VOICED_STOP / # _",
                referenced_class_ids=("VOICELESS_STOP", "VOICED_STOP"),
                affected_form_count=3,
            ),
        ),
    )

    events = EventsTruthFile(
        family_id=family_id,
        events=(
            SimulationEventTruth(
                event_id="EV001",
                branch_id=first_edge.branch_id,
                step_order=0,
                time_from_root_ky=0.5,
                event_kind="sound_change",
                rule_id="R001",
                affected_concept_ids=("CONCEPT_001",),
                affected_form_ids=(f"PF_{phylo.root_id}_C001",),
            ),
            SimulationEventTruth(
                event_id="LOAN_01",
                branch_id=phylo.edges[-1].branch_id,
                step_order=1,
                time_from_root_ky=2.2,
                event_kind="borrowing",
                donor_node_id="L01",
                affected_concept_ids=("CONCEPT_003",),
                affected_form_ids=(f"F_{phylo.leaf_ids[-1]}_C003",),
            ),
        ),
    )

    traces = DerivationTracesTruthFile(
        family_id=family_id,
        edges=(
            DerivationEdge(
                edge_id="EDGE_001",
                branch_id=first_edge.branch_id,
                event_id="EV001",
                tag=EdgeTag.SUB,
                source_form_id=f"PF_{phylo.root_id}_C001",
                target_form_id=f"F_{phylo.leaf_ids[0]}_C001",
                source_slot_ids=("s0",),
                target_slot_ids=("s0",),
            ),
        ),
    )

    paradigms_truth = ParadigmTableTruth(
        family_id=family_id,
        morphology_profile=config.morphology.profile,
        paradigms=tuple(all_paradigms),
    )

    oracle = IdentifiabilityOracleFile(
        family_id=family_id,
        dataset_id=family_id,
        k_max_alternatives=config.oracle.k_max_alternatives,
        summaries=(
            ViewSliceSummary(
                regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                view=EvaluationView.RAW_TOKENS,
                subset="all_concepts",
                num_evaluated=3,
                level_0_etymon_identifiable_rate=1.0,
                level_i_exact_identifiable_rate=2.0 / 3.0,
                level_i_up_to_relabel_rate=2.0 / 3.0,
                level_i_consistent_tie_upper_bound=5.0 / 6.0,
                level_i_bayes_tie_expectation=0.75,
                level_ii_sankoff_exact_rate=2.0 / 3.0,
                level_ii_sankoff_mean_ned=0.08,
                level_ii_loo_ctmc_exact_rate=2.0 / 3.0,
                level_ii_loo_ctmc_mean_ned=0.06,
                failure_mode_counts={
                    IdentifiabilityFailureMode.IDENTIFIABLE: 2,
                    IdentifiabilityFailureMode.SECONDARY_SPLIT_TRIGGER_LOST: 1,
                },
            ),
        ),
        records=(
            ConceptNodeOracleRecord(
                node_id=phylo.root_id,
                concept_id="CONCEPT_002",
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
                        candidate_inventory_size=12,
                        exact_fiber_size=4,
                        consistent_tie_upper_bound=0.5,
                        bayes_tie_expectation=0.25,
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
                        sankoff_predicted_tokens=("k", "y", "t", "³⁵"),
                        loo_ctmc_exact_match=False,
                        loo_ctmc_ned=0.25,
                        loo_ctmc_posterior_of_truth=0.25,
                        loo_ctmc_map_tokens=("k", "y", "t", "³⁵"),
                    ),
                ),
                paradigm_comparison=ParadigmRecoverabilityComparison(
                    citation_only_fiber_size=2,
                    with_paradigms_fiber_size=1,
                    citation_only_loo_ctmc_posterior=0.5,
                    with_paradigms_loo_ctmc_posterior=0.95,
                    paradigm_resolves_ambiguity=True,
                ),
            ),
        ),
    )

    phoneme_classes = PhonemeClassFile(
        family_id=family_id,
        classes=(
            PhonemeClassDefinition(
                class_id="VOICELESS_STOP",
                features=("-syllabic", "-sonorant", "-continuant", "-voice"),
                members=("p", "t", "k"),
                description="Family-wide voiceless stops",
            ),
            PhonemeClassDefinition(
                class_id="VOICED_STOP",
                features=("-syllabic", "-sonorant", "-continuant", "+voice"),
                members=("b",),
            ),
            PhonemeClassDefinition(
                class_id="ROOT_ONLY_FRONT_V",
                features=("+syllabic", "-back"),
                members=("e", "i", "y"),
                scope_node_ids=(f"{family_id}:{phylo.root_id}",),
            ),
        ),
        phonemes=(
            PhonemeEntrySpec(
                token="a",
                classes=("VOWEL",),
                features=("+syllabic", "+low"),
            ),
            PhonemeEntrySpec(
                token="e",
                classes=("VOWEL",),
                features=("+syllabic", "-back"),
            ),
            PhonemeEntrySpec(
                token="i",
                classes=("VOWEL",),
                features=("+syllabic", "+high", "-back"),
            ),
            PhonemeEntrySpec(
                token="o",
                classes=("VOWEL",),
                features=("+syllabic", "+back", "+round"),
            ),
            PhonemeEntrySpec(
                token="u",
                classes=("VOWEL",),
                features=("+syllabic", "+high", "+back", "+round"),
            ),
            PhonemeEntrySpec(
                token="y",
                classes=("VOWEL",),
                features=("+syllabic", "+high", "-back", "+round"),
            ),
        ),
    )

    concept_glosses = {
        "CONCEPT_001": "water",
        "CONCEPT_002": "fire",
        "CONCEPT_003": "stone",
    }

    return {
        "config": config,
        "phylogeny": phylo,
        "geography": geo,
        "leaf_forms": tuple(leaf_forms),
        "leaf_paradigms": tuple(leaf_paradigms),
        "proto_lexicons": proto_lexicons,
        "branch_rules": branch_rules,
        "events": events,
        "derivation_traces": traces,
        "paradigms_truth": paradigms_truth,
        "oracle": oracle,
        "phoneme_classes": phoneme_classes,
        "concept_glosses": concept_glosses,
    }


def _export_fixture_bundle(tmp_path: Path, fixture: dict[str, object], **kwargs: object) -> tuple[Path, object, object, object]:
    config: SimulationConfig = fixture["config"]  # type: ignore[assignment]
    bundle_root = tmp_path / config.family_id
    debug_glosses = kwargs.get("debug_glosses")
    expose_loans = bool(kwargs.get("expose_loans_in_cldf", False))
    include_snapshot = bool(kwargs.get("include_config_snapshot", False))
    use_debug_glosses = (
        config.lexicon.debug_glosses if debug_glosses is None else bool(debug_glosses)
    )
    blind_mode = bool(kwargs.get("blind_mode", not (use_debug_glosses or expose_loans or include_snapshot)))
    blind_maps = (
        build_blind_export_maps(
            family_id=config.family_id,
            leaf_forms=fixture["leaf_forms"],  # type: ignore[arg-type]
            loan_cognacy_mode=config.borrowing.loan_cognacy_mode,
            leaf_paradigms=fixture["leaf_paradigms"],  # type: ignore[arg-type]
            proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        )
        if blind_mode
        else None
    )
    cldf_res = write_cldf_wordlist(
        bundle_root,
        config=config,
        phylogeny=fixture["phylogeny"],  # type: ignore[arg-type]
        leaf_forms=fixture["leaf_forms"],  # type: ignore[arg-type]
        concept_glosses=fixture["concept_glosses"],  # type: ignore[arg-type]
        leaf_paradigms=fixture["leaf_paradigms"],  # type: ignore[arg-type]
        branch_lengths=fixture["geography"].effective_branch_lengths("phon"),  # type: ignore[union-attr]
        blind_mode=blind_mode,
        debug_glosses=debug_glosses,  # type: ignore[arg-type]
        expose_loans_in_cldf=expose_loans,
        export_paradigms=kwargs.get("export_paradigms"),  # type: ignore[arg-type]
        proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        blind_maps=blind_maps,
    )
    wb_res = write_workbench_payload(
        bundle_root,
        config=config,
        phylogeny=fixture["phylogeny"],  # type: ignore[arg-type]
        leaf_forms=fixture["leaf_forms"],  # type: ignore[arg-type]
        proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        concept_glosses=fixture["concept_glosses"],  # type: ignore[arg-type]
        blind_mode=blind_mode,
        debug_glosses=debug_glosses,  # type: ignore[arg-type]
        adapter_regime=kwargs.get("adapter_regime"),  # type: ignore[arg-type]
        adapter_view=kwargs.get("adapter_view"),  # type: ignore[arg-type]
        blind_maps=blind_maps,
    )
    sidecar_res = write_sidecar_bundle(
        bundle_root,
        config=config,
        cldf_result=cldf_res,
        proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        branch_rules=fixture["branch_rules"],  # type: ignore[arg-type]
        events=fixture["events"],  # type: ignore[arg-type]
        derivation_traces=fixture["derivation_traces"],  # type: ignore[arg-type]
        paradigms=fixture["paradigms_truth"],  # type: ignore[arg-type]
        oracle=fixture["oracle"],  # type: ignore[arg-type]
        phoneme_classes=fixture["phoneme_classes"],  # type: ignore[arg-type]
        has_workbench_payload=True,
        export_schemas=bool(kwargs.get("export_schemas", True)),
        blind_mode=blind_mode,
        include_config_snapshot=include_snapshot,
        created_utc="2026-12-04T20:00:00Z",
    )
    return bundle_root, cldf_res, sidecar_res, wb_res


# ---------------------------------------------------------------------------
# 1. Standard CLDF Wordlist, Sidecar Bundle & Deterministic Hashing Tests
# ---------------------------------------------------------------------------


def test_full_bundle_export_pycldf_and_validator(tmp_path: Path) -> None:
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    bundle_root, cldf_res, sidecar_res, wb_res = _export_fixture_bundle(tmp_path, fixture)

    # Single *-metadata.json file
    meta_files = list((bundle_root / "cldf").glob("*-metadata.json"))
    assert [p.name for p in meta_files] == ["Wordlist-metadata.json"]

    # pycldf native validation
    ds = pycldf.Dataset.from_metadata(cldf_res.metadata_path)
    assert ds.validate() is True

    # LanguageTable blind-geography compliance: NO Latitude/Longitude, empty Glottocode/Macroarea
    lang_cols = {c.name for c in ds["LanguageTable"].tableSchema.columns}
    assert "Latitude" not in lang_cols
    assert "Longitude" not in lang_cols
    for row in ds["LanguageTable"]:
        assert row["ID"] == row["Name"]
        assert not row["Glottocode"]
        assert not row["Macroarea"]

    # ParameterTable blind mode: opaque CONCEPT_001.. and NO Concepticon_ID
    param_cols = {c.name for c in ds["ParameterTable"].tableSchema.columns}
    assert "Concepticon_ID" not in param_cols
    param_map = {r["ID"]: r["Name"] for r in ds["ParameterTable"]}
    assert param_map == {
        "CONCEPT_001": "CONCEPT_001",
        "CONCEPT_002": "CONCEPT_002",
        "CONCEPT_003": "CONCEPT_003",
    }

    # FormTable: NO Cognateset_ID, Loan=False in blind mode, opaque F_* IDs, NFC tokens w/ tones & boundaries
    form_cols = {c.name for c in ds["FormTable"].tableSchema.columns}
    assert "Cognateset_ID" not in form_cols
    assert "Loan" in form_cols
    forms_by_id = {r["ID"]: r for r in ds["FormTable"]}
    assert all(r["Loan"] is False for r in forms_by_id.values())
    assert "F_L01_CONCEPT_001_01" in forms_by_id
    assert forms_by_id["F_L01_CONCEPT_001_01"]["Segments"] == ["p", "a", "⁵⁵", "t", "+", "i", "²¹"]
    assert forms_by_id["F_L01_CONCEPT_001_01"]["Form"] == "pa⁵⁵ti²¹"

    # CognateTable: exact Segment_Slice propertyUrl + opaque COG_NNNN + tone-inclusive non-boundary slices
    seg_slice_col = ds["CognateTable", "Segment_Slice"]
    assert str(seg_slice_col.propertyUrl) == SEGMENT_SLICE_PROPERTY_URL
    c1_cogs = [r for r in ds["CognateTable"] if r["Form_ID"] == "F_L01_CONCEPT_001_01"]
    assert len(c1_cogs) == 2
    assert [(r["Segment_Slice"], r["Doubt"]) for r in c1_cogs] == [
        (["1:4"], False),
        (["6:7"], False),
    ]
    assert all(r["Cognateset_ID"].startswith("COG_") for r in ds["CognateTable"])

    # Verify truth/proto_lexicons.json stores the exact reverse maps for blind IDs
    truth_proto = ProtoLexiconTruthFile.model_validate_json(
        (bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert truth_proto.blind_form_id_map["F_L01_CONCEPT_001_01"] == "F_L01_C001"
    assert truth_proto.blind_cognateset_map[c1_cogs[0]["Cognateset_ID"]] == "ETY_001"
    assert truth_proto.blind_cognateset_map[c1_cogs[1]["Cognateset_ID"]] == "ETY_SFX_01"

    # trees.csv omits clock-scaled T02 in blind mode; standalone tree.nwk & tree_dataset_scoped.nwk exist
    tree_rows = list(ds["trees.csv"])
    assert len(tree_rows) == 1
    assert tree_rows[0]["ID"] == "T01"
    assert len(newick.loads(cldf_res.tree_path.read_text(encoding="utf-8").strip())) == 1
    assert len(newick.loads(cldf_res.tree_dataset_scoped_path.read_text(encoding="utf-8").strip())) == 1

    # paradigms.csv registered & populated for leaves only, with opaque P_* IDs and matching COG_NNNN Etymon_ID
    par_rows = list(ds["paradigms.csv"])
    assert len(par_rows) == 12  # 6 leaves x 2 cells
    assert all(r["Language_ID"].startswith("L") for r in par_rows)
    assert all(r["ID"].startswith("P_") for r in par_rows)
    assert all(r["Etymon_ID"] == c1_cogs[0]["Cognateset_ID"] for r in par_rows)

    # Sidecars, JSON schemas, and GenerationManifest
    manifest = sidecar_res.manifest
    bundled = load_bundled_priors(verify_sha256=True)
    assert manifest.generator_version == __version__
    assert manifest.dataset_sha256 == cldf_res.dataset_sha256
    assert manifest.bundle_sha256 == cldf_res.dataset_sha256
    assert manifest.held_out_datasets == bundled.manifest.held_out_datasets
    assert manifest.prior_table_sha256 == bundled.manifest.prior_table_sha256
    assert manifest.has_paradigms_table is True
    assert manifest.has_phoneme_classes is True
    assert manifest.has_workbench_payload is True
    assert manifest.config_snapshot is None  # blind-safe default
    assert set(sidecar_res.schema_files) == set(EXPORTABLE_SCHEMA_MODELS)
    assert wb_res.payload_path.is_file()

    # Bundle validator passes with ZERO errors and ZERO warnings!
    report = validate_bundle(bundle_root)
    assert report.ok is True, f"Unexpected errors: {report.errors}"
    assert report.errors == ()
    assert report.warnings == ()
    assert report.dataset_sha256_actual == report.dataset_sha256_expected == manifest.dataset_sha256
    assert report.num_languages == 6
    assert report.num_concepts == 3
    assert report.num_forms == 19  # 6*3 + 1 synonym on L01


def test_deterministic_cldf_sha256_and_options(tmp_path: Path) -> None:
    fixture = _build_rich_synthetic_fixture(
        loan_mode=LoanCognacyMode.FLAGGED_DOUBT,
        export_paradigms=False,
    )
    root_a = tmp_path / "run_a"
    root_b = tmp_path / "run_b"

    bundle_a, cldf_a, sidecar_a, _ = _export_fixture_bundle(
        root_a,
        fixture,
        debug_glosses=True,
        expose_loans_in_cldf=True,
        export_paradigms=False,
        export_schemas=False,
        include_config_snapshot=True,
    )
    bundle_b, cldf_b, sidecar_b, _ = _export_fixture_bundle(
        root_b,
        fixture,
        debug_glosses=True,
        expose_loans_in_cldf=True,
        export_paradigms=False,
        export_schemas=False,
        include_config_snapshot=True,
    )

    assert cldf_a.dataset_sha256 == cldf_b.dataset_sha256
    assert cldf_a.has_paradigms_table is False
    assert not (bundle_a / "cldf" / "paradigms.csv").exists()
    assert sidecar_a.manifest.config_snapshot == fixture["config"]
    assert sidecar_a.manifest.blind_mode is False

    ds = pycldf.Dataset.from_metadata(cldf_a.metadata_path)
    assert ds.validate() is True
    # Non-blind mode includes T02 clock-scaled tree
    assert len(list(ds["trees.csv"])) == 2

    # Debug glosses enabled
    params = {r["ID"]: r["Name"] for r in ds["ParameterTable"]}
    assert params["CONCEPT_001"] == "water"
    assert params["CONCEPT_002"] == "fire"

    # expose_loans_in_cldf=True & LoanCognacyMode.FLAGGED_DOUBT
    forms = {r["ID"]: r for r in ds["FormTable"]}
    loan_fid = f"F_{fixture['phylogeny'].leaf_ids[-1]}_C003"  # type: ignore[union-attr]
    assert forms[loan_fid]["Loan"] is True
    loan_cogs = [r for r in ds["CognateTable"] if r["Form_ID"] == loan_fid]
    assert len(loan_cogs) == 2
    assert all(r["Doubt"] is True for r in loan_cogs)

    # ALWAYS_SEPARATE loan mode splits loan Cognateset_ID (verified in blind mode via reverse map AND non-blind mode)
    fixture_sep = _build_rich_synthetic_fixture(
        family_id="SYNTH_LOAN_SEP",
        loan_mode=LoanCognacyMode.ALWAYS_SEPARATE,
        export_paradigms=False,
    )
    bundle_sep, cldf_sep, _, _ = _export_fixture_bundle(tmp_path / "sep", fixture_sep)
    ds_sep = pycldf.Dataset.from_metadata(cldf_sep.metadata_path)
    last_leaf = fixture_sep["phylogeny"].leaf_ids[-1]  # type: ignore[union-attr]
    blind_loan_fid = f"F_{last_leaf}_CONCEPT_003_01"
    sep_loan_cogs = [r for r in ds_sep["CognateTable"] if r["Form_ID"] == blind_loan_fid]
    assert len(sep_loan_cogs) == 2
    assert all(r["Cognateset_ID"].startswith("COG_") for r in sep_loan_cogs)
    sep_truth = ProtoLexiconTruthFile.model_validate_json(
        (bundle_sep / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert all("__LOAN_LOAN_01" in sep_truth.blind_cognateset_map[r["Cognateset_ID"]] for r in sep_loan_cogs)
    assert validate_bundle(bundle_sep).ok is True


# ---------------------------------------------------------------------------
# 2. Bundle Validator Defect Detection Tests (P2c, SHA-256, Slices, Hygiene)
# ---------------------------------------------------------------------------


def test_validator_catches_dir_mismatch_sha_tamper_and_slice_defects(tmp_path: Path) -> None:
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    bundle_root, _, _, _ = _export_fixture_bundle(tmp_path, fixture)

    # (a) Directory name != manifest.family_id -> warning by default, error in strict_dir_name mode (Patch P2c)
    renamed = tmp_path / "WRONG_DIR_NAME"
    shutil.copytree(bundle_root, renamed)
    warn_report = validate_bundle(renamed)
    assert warn_report.ok is True
    assert any("does not match manifest.family_id" in w for w in warn_report.warnings)
    strict_report = validate_bundle(renamed, strict_dir_name=True)
    assert strict_report.ok is False
    assert any("does not match manifest.family_id" in e for e in strict_report.errors)

    # (b) Tampered CLDF CSV breaks dataset_sha256
    tampered_sha = tmp_path / "tamper_sha" / fixture["config"].family_id  # type: ignore[union-attr]
    shutil.copytree(bundle_root, tampered_sha)
    params_csv = tampered_sha / "cldf" / "parameters.csv"
    params_csv.write_text(
        params_csv.read_text(encoding="utf-8").replace("CONCEPT_001,CONCEPT_001", "CONCEPT_001,TAMPERED"),
        encoding="utf-8",
    )
    sha_report = validate_bundle(tampered_sha)
    assert sha_report.ok is False
    assert any("dataset_sha256 mismatch" in e for e in sha_report.errors)

    # (c) Missing Chao tone coverage in Segment_Slice caught!
    bad_slice = tmp_path / "bad_slice" / fixture["config"].family_id  # type: ignore[union-attr]
    shutil.copytree(bundle_root, bad_slice)
    cogs_csv = bad_slice / "cldf" / "cognates.csv"
    # Truncate slice "6:7" (which covers ["i", "²¹"]) to "6:6" (dropping tone token "²¹")
    cogs_csv.write_text(
        cogs_csv.read_text(encoding="utf-8").replace(",6:7,", ",6:6,", 1),
        encoding="utf-8",
    )
    # Re-seal SHA so we specifically test the slice validator
    m_path = bad_slice / "generation_manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    new_sha = compute_cldf_dataset_sha256(bad_slice / "cldf")
    m_data["dataset_sha256"] = new_sha
    m_data["bundle_sha256"] = new_sha
    m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")

    slice_report = validate_bundle(bad_slice)
    assert slice_report.ok is False
    assert any("Segment_Slice coverage mismatch" in e for e in slice_report.errors)

    # (d) Forbidden slash token & non-NFC token caught!
    bad_tok = tmp_path / "bad_tok" / fixture["config"].family_id  # type: ignore[union-attr]
    shutil.copytree(bundle_root, bad_tok)
    forms_csv = bad_tok / "cldf" / "forms.csv"
    forms_csv.write_text(
        forms_csv.read_text(encoding="utf-8").replace("k y t ³⁵", "k/g y t ³⁵", 1),
        encoding="utf-8",
    )
    tok_report = validate_bundle(bad_tok)
    assert tok_report.ok is False
    assert any("Forbidden slash notation" in e for e in tok_report.errors)

    # (e) Forbidden Latitude column in LanguageTable caught!
    bad_geo = tmp_path / "bad_geo" / fixture["config"].family_id  # type: ignore[union-attr]
    shutil.copytree(bundle_root, bad_geo)
    meta_path = bad_geo / "cldf" / "Wordlist-metadata.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    for tbl in meta_json["tables"]:
        if tbl["url"] == "languages.csv":
            tbl["tableSchema"]["columns"].append({"name": "Latitude", "datatype": "decimal"})
    meta_path.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
    geo_report = validate_bundle(bad_geo)
    assert geo_report.ok is False
    assert any("Latitude" in e for e in geo_report.errors)

    # (f) Invalid sidecar truth JSON caught!
    bad_truth = tmp_path / "bad_truth" / fixture["config"].family_id  # type: ignore[union-attr]
    shutil.copytree(bundle_root, bad_truth)
    (bad_truth / "truth" / "events.json").write_text('{"schema_version": "wrong"}', encoding="utf-8")
    truth_report = validate_bundle(bad_truth)
    assert truth_report.ok is False
    assert any("Invalid truth/events.json" in e for e in truth_report.errors)


# ---------------------------------------------------------------------------
# 3. WorkbenchPayload Adapter View & Splitting Semantics Tests
# ---------------------------------------------------------------------------


def test_workbench_adapter_validity_splitting_k_max_and_view_switch(tmp_path: Path) -> None:
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    family_id = fixture["config"].family_id  # type: ignore[union-attr]
    phylo = fixture["phylogeny"]

    # Default view: RAW_TOKENS -> C001 & C003 VALIDATED, C002 UNDERDETERMINED with K_max=4 ties
    bundle_root, _, _, wb_res = _export_fixture_bundle(tmp_path / "raw", fixture)
    payload = json.loads(wb_res.payload_path.read_text(encoding="utf-8"))

    # Observed leaves omit beam metadata and use dataset-prefixed IDs + SEGMENT_SLICE
    for lex in payload["lexicons"]:
        assert lex["variety_id"].startswith(f"{family_id}:L")
        for form in lex["forms"]:
            assert "beam_rank" not in form
            assert "beam_log_score" not in form
            assert "prior_probability" not in form
            assert form["cognate_set_id"] is None
            assert len(form["cognate_memberships"]) >= 1
            for m in form["cognate_memberships"]:
                assert m["scope"] == "segment_slice"
                assert m["interpretation"] == "partial_cognate"
                assert m["slice_unit"] == "segment"

    bindings = payload["historical_form_bindings"]
    n_internal = len(phylo.internal_node_ids)  # type: ignore[union-attr]
    # Each internal node has 1 validated binding + 1 underdetermined binding
    assert len(bindings) == 2 * n_internal

    by_source = {b["source_variety_id"]: b for b in bindings}
    root_val = by_source[f"synthetic:{family_id}:{phylo.root_id}"]  # type: ignore[union-attr]
    root_und = by_source[f"synthetic:{family_id}:{phylo.root_id}:underdetermined"]  # type: ignore[union-attr]

    assert root_val["target_validity"] == "validated_target"
    assert root_val["gold_evidence_kind"] == "synthetic"
    assert root_val["role"] == "target"
    assert root_val["node_id"] == f"{family_id}:{phylo.root_id}"  # type: ignore[union-attr]
    assert {f["concept_id"] for f in root_val["forms"]} == {
        f"{family_id}:CONCEPT_001",
        f"{family_id}:CONCEPT_003",
    }

    assert root_und["target_validity"] == "underdetermined"
    assert root_und["gold_evidence_kind"] == "synthetic"
    assert root_und["role"] == "target"
    assert "consistent_tie_upper_bound" in root_und["target_validity_note"]
    # 5 tie alternatives capped at K_max=4, all sharing concept_id with unique form_ids
    assert len(root_und["forms"]) == 4
    assert {f["concept_id"] for f in root_und["forms"]} == {f"{family_id}:CONCEPT_002"}
    assert len({f["form_id"] for f in root_und["forms"]}) == 4

    # Switch adapter view to SEGMENTAL_ONLY -> C002 becomes VALIDATED (zero underdetermined bindings!)
    _, _, _, wb_seg = _export_fixture_bundle(
        tmp_path / "seg",
        fixture,
        adapter_view=EvaluationView.SEGMENTAL_ONLY,
    )
    payload_seg = json.loads(wb_seg.payload_path.read_text(encoding="utf-8"))
    assert all(
        b["target_validity"] == "validated_target"
        for b in payload_seg["historical_form_bindings"]
    )
    assert wb_seg.num_underdetermined_forms == 0


# ---------------------------------------------------------------------------
# 4. Optional Cross-Repo Downstream Contract Test (`cognate_reconstruction`)
# ---------------------------------------------------------------------------


def test_downstream_cognate_reconstruction_contract_roundtrip(tmp_path: Path) -> None:
    cr_ingestion_cldf = pytest.importorskip("cognate_reconstruction.ingestion.cldf")
    cr_ingestion_service = pytest.importorskip("cognate_reconstruction.ingestion.service")
    cr_schemas_ingestion = pytest.importorskip("cognate_reconstruction.schemas.ingestion")
    cr_schemas_pc = pytest.importorskip("cognate_reconstruction.schemas.phoneme_classes")
    cr_diagnostics = pytest.importorskip("cognate_reconstruction.evaluation.diagnostics")
    cr_tree = pytest.importorskip("cognate_reconstruction.tree")

    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    family_id = fixture["config"].family_id  # type: ignore[union-attr]
    bundle_root, _, _, wb_res = _export_fixture_bundle(tmp_path, fixture)

    # 1. load_cldf_dataset(bundle_dir) succeeds with dataset-scoped IDs and segment slices
    cldf_loaded = cr_ingestion_cldf.load_cldf_dataset(bundle_root)
    assert cldf_loaded.dataset_id == family_id
    assert len(cldf_loaded.lexicons) == 6
    assert cldf_loaded.num_forms == 19
    assert {c.concept_id for c in cldf_loaded.concepts} == {
        f"{family_id}:CONCEPT_001",
        f"{family_id}:CONCEPT_002",
        f"{family_id}:CONCEPT_003",
    }
    for lex in cldf_loaded.lexicons:
        for form in lex.forms:
            assert form.beam_rank is None
            assert form.cognate_set_id is None
            assert len(form.cognate_memberships) >= 1
            for m in form.cognate_memberships:
                assert m.slice_unit == "segment"
            # task04-units-v1 annotated_units succeeds on every leaf form (including tones!)
            units = cr_diagnostics.annotated_units(form)
            assert units is not None and len(units) == len(form.cognate_memberships)

    # 2. WorkbenchPayload.model_validate_json(...) passes strict=True, extra="forbid"
    payload = cr_schemas_ingestion.WorkbenchPayload.model_validate_json(
        wb_res.payload_path.read_text(encoding="utf-8")
    )
    assert len(payload.lexicons) == 6
    assert len(payload.historical_form_bindings) > 0

    # 3. ingest_payload(payload) passes anti-leakage, Newick normalization, and binding checks
    ingested = cr_ingestion_service.ingest_payload(payload)
    assert len(ingested.lexicons) == 6
    assert len(ingested.historical_form_bindings) == len(payload.historical_form_bindings)

    # 4. annotated_units + token_diagnostics pass cleanly on every historical target form
    for binding in ingested.historical_form_bindings:
        for form in binding.forms:
            assert form.variety_id == binding.node_id
            units = cr_diagnostics.annotated_units(form)
            assert units is not None and len(units) >= 1
            diag = cr_diagnostics.token_diagnostics(form.segments, [form.segments])
            assert diag.analysis_status == "superscript_token_partition_only"
            assert diag.segment_only_exact is True

    # 5. PhonemeClassRegistry instantiated at EVERY internal node in normalized tree passes!
    pc_spec = cr_schemas_pc.load_phoneme_classes_file(bundle_root / "phoneme_classes.json")
    resolved_classes = pc_spec.resolved_classes()
    attested_glyphs = {
        tok for lex in ingested.lexicons for form in lex.forms for tok in form.segments
    }

    tree_root = cr_tree.parse_newick(ingested.tree.newick)
    node_ids = cr_tree.assign_node_ids(tree_root)
    internal_nodes_checked = 0

    def _walk(node: object) -> None:
        nonlocal internal_nodes_checked
        if not node.is_leaf:  # type: ignore[attr-defined]
            nid = node_ids[id(node)]
            child_ids = [node_ids[id(child)] for child in node.children]  # type: ignore[attr-defined]
            registry = cr_schemas_pc.PhonemeClassRegistry(
                resolved_classes,
                node_id=nid,
                child_ids=child_ids,
            )
            registry.validate_against_glyphs(attested_glyphs)
            assert "VOICELESS_STOP" in registry
            assert "VOWEL" in registry
            internal_nodes_checked += 1
            for child in node.children:  # type: ignore[attr-defined]
                _walk(child)

    _walk(tree_root)
    assert internal_nodes_checked == len(fixture["phylogeny"].internal_node_ids)  # type: ignore[union-attr]


def test_writer_and_validator_additional_guardrails(tmp_path: Path) -> None:
    fixture = _build_rich_synthetic_fixture(export_paradigms=False)
    config: SimulationConfig = fixture["config"]  # type: ignore[assignment]
    phylo = fixture["phylogeny"]

    # Reject internal-node WordForm passed into CLDF leaf_forms
    internal_form = _make_simple_tonal_form(
        form_id="F_BAD_INTERNAL",
        variety_id=phylo.root_id,  # type: ignore[union-attr]
        concept_id="CONCEPT_001",
        symbols=("p", "a"),
        tone_chao="⁵⁵",
        etymon_id="ETY_001",
    )
    with pytest.raises(ValueError, match="not an observed leaf"):
        write_cldf_wordlist(
            tmp_path / "bad_leaf",
            config=config,
            phylogeny=phylo,  # type: ignore[arg-type]
            leaf_forms=(internal_form,),
        )

    bundle_root, _, _, _ = _export_fixture_bundle(tmp_path / "good", fixture, export_paradigms=False)

    # Non-NFC token in forms.csv caught by validate_bundle
    nfd_dir = tmp_path / "nfd" / config.family_id
    shutil.copytree(bundle_root, nfd_dir)
    forms_csv = nfd_dir / "cldf" / "forms.csv"
    nfd_a = unicodedata.normalize("NFD", "ã")
    forms_csv.write_text(
        forms_csv.read_text(encoding="utf-8").replace("p a ⁵⁵ t + i ²¹", f"p {nfd_a} ⁵⁵ t + i ²¹", 1),
        encoding="utf-8",
    )
    nfd_report = validate_bundle(nfd_dir)
    assert nfd_report.ok is False
    assert any("not Unicode NFC-normalized" in e for e in nfd_report.errors)

    # Gap literal Ø in forms.csv caught by validate_bundle
    gap_dir = tmp_path / "gap" / config.family_id
    shutil.copytree(bundle_root, gap_dir)
    gap_csv = gap_dir / "cldf" / "forms.csv"
    gap_csv.write_text(
        gap_csv.read_text(encoding="utf-8").replace("k y t ³⁵", "k Ø t ³⁵", 1),
        encoding="utf-8",
    )
    gap_report = validate_bundle(gap_dir)
    assert gap_report.ok is False
    assert any("Forbidden gap/null literal" in e for e in gap_report.errors)

    # Overlapping Segment_Slice caught by validate_bundle
    ov_dir = tmp_path / "overlap" / config.family_id
    shutil.copytree(bundle_root, ov_dir)
    cogs_csv = ov_dir / "cldf" / "cognates.csv"
    cogs_csv.write_text(
        cogs_csv.read_text(encoding="utf-8").replace(",6:7,", ",4:7,", 1),
        encoding="utf-8",
    )
    ov_report = validate_bundle(ov_dir)
    assert ov_report.ok is False
    assert any("overlapping Segment_Slice" in e for e in ov_report.errors)

    # Stripping Segment_Slice propertyUrl caught by validate_bundle
    prop_dir = tmp_path / "bad_prop" / config.family_id
    shutil.copytree(bundle_root, prop_dir)
    meta_path = prop_dir / "cldf" / "Wordlist-metadata.json"
    meta_text = meta_path.read_text(encoding="utf-8").replace(
        SEGMENT_SLICE_PROPERTY_URL,
        "http://example.org/wrong",
    )
    meta_path.write_text(meta_text, encoding="utf-8")
    prop_report = validate_bundle(prop_dir)
    assert prop_report.ok is False
    assert any("Segment_Slice propertyUrl" in e for e in prop_report.errors)


# ---------------------------------------------------------------------------
# 5. Regression Tests for B2, S13, S30, and S31
# ---------------------------------------------------------------------------


def test_s13_loan_cognacy_native_affix_and_no_double_suffix() -> None:
    """S13: gate on morph.is_borrowed (not form.is_loan), avoid double-suffixing, sync paradigms."""
    m_root_presep = Morph(
        morph_id="m_root",
        etymon_id="ETY_LOAN_EVT_LOAN_N00_to_N01_1_CONCEPT_003",
        role=MorphRole.ROOT,
        is_borrowed=True,
        donor_node_id="L01",
    )
    m_native_sfx = Morph(
        morph_id="m_sfx",
        etymon_id="ETY_AFFIX_NOUN_acc_sg",
        role=MorphRole.SUFFIX,
        is_borrowed=False,
    )
    hybrid_form = WordForm(
        form_id="F_L02_CONCEPT_003_loan0",
        variety_id="L02",
        concept_id="CONCEPT_003",
        slots=(
            SegSlot(slot_id="s0", symbol="t", morph_id="m_root", is_borrowed=True),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_root", is_borrowed=True),
            SegSlot(slot_id="s2", symbol="m", morph_id="m_sfx", is_borrowed=False),
            SegSlot(slot_id="s3", symbol="a", morph_id="m_sfx", is_borrowed=False),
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
        morphs=(m_root_presep, m_native_sfx),
        etymon_id=m_root_presep.etymon_id,
        is_loan=True,
        loan_event_id="EVT_LOAN_N00_to_N01_1_CONCEPT_003",
    )

    # FLAGGED_DOUBT: borrowed root is doubtful, native suffix is NOT doubtful.
    assert resolve_cognate_assignment(
        hybrid_form, m_root_presep, loan_cognacy_mode=LoanCognacyMode.FLAGGED_DOUBT
    ) == ("ETY_LOAN_EVT_LOAN_N00_to_N01_1_CONCEPT_003", True)
    assert resolve_cognate_assignment(
        hybrid_form, m_native_sfx, loan_cognacy_mode=LoanCognacyMode.FLAGGED_DOUBT
    ) == ("ETY_AFFIX_NOUN_acc_sg", False)

    # ALWAYS_SEPARATE: already-separated ETY_LOAN_* is NOT double-suffixed, and native suffix is untouched.
    assert resolve_cognate_assignment(
        hybrid_form, m_root_presep, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE
    ) == ("ETY_LOAN_EVT_LOAN_N00_to_N01_1_CONCEPT_003", False)
    assert resolve_cognate_assignment(
        hybrid_form, m_native_sfx, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE
    ) == ("ETY_AFFIX_NOUN_acc_sg", False)

    # Already-separated ETY_EXTLOAN_* is also not double-suffixed.
    m_ext = m_root_presep.model_copy(update={"etymon_id": "ETY_EXTLOAN_N01_001"})
    assert resolve_cognate_assignment(
        hybrid_form, m_ext, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE
    ) == ("ETY_EXTLOAN_N01_001", False)

    # Unseparated borrowed root DOES get __LOAN_<tag>, and paradigm stem resolution matches it.
    m_unsep = m_root_presep.model_copy(update={"etymon_id": "ETY_003"})
    cit_form = hybrid_form.model_copy(
        update={"morphs": (m_unsep, m_native_sfx), "etymon_id": "ETY_003"}
    )
    obl_form = cit_form.model_copy(update={"form_id": "F_L02_CONCEPT_003_gen", "loan_event_id": None})
    par = InflectionalParadigm(
        paradigm_id="PAR_L02_CONCEPT_003",
        variety_id="L02",
        concept_id="CONCEPT_003",
        pos=PartOfSpeech.NOUN,
        stem_etymon_id="ETY_003",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmCell(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, form=cit_form),
            ParadigmCell(cell_id="gen_sg", features=("GEN", "SG"), is_citation=False, form=obl_form),
        ),
    )
    expected_sep, _ = resolve_cognate_assignment(
        cit_form, m_unsep, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE
    )
    assert expected_sep == "ETY_003__LOAN_EVT_LOAN_N00_to_N01_1_CONCEPT_003"
    for cell in par.cells:
        assert (
            resolve_paradigm_stem_cognateset(
                par, cell, loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE
            )
            == expected_sep
        )


def test_b2_blind_anonymization_opacity_and_sha256_ordering(tmp_path: Path) -> None:
    """B2: verify zero provenance leaks in blind CLDF + WorkbenchPayload and shared COG_NNNN IDs."""
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    # Inject provenance-leaking form_ids & etymon_ids into leaf forms to simulate raw simulation output.
    patched_leaves: list[WordForm] = []
    for idx, wf in enumerate(fixture["leaf_forms"]):  # type: ignore[arg-type]
        if idx == 0:
            patched_leaves.append(wf.model_copy(update={"form_id": f"{wf.form_id}_loan0"}))
        elif idx == 1:
            patched_leaves.append(wf.model_copy(update={"form_id": f"{wf.form_id}_ln1_0"}))
        elif idx == 2:
            patched_leaves.append(wf.model_copy(update={"form_id": f"{wf.form_id}_acc_sg"}))
        else:
            patched_leaves.append(wf)
    fixture["leaf_forms"] = tuple(patched_leaves)

    bundle_root, cldf_res, sidecar_res, wb_res = _export_fixture_bundle(tmp_path, fixture)
    report = validate_bundle(bundle_root, strict_dir_name=True)
    assert report.ok is True, f"Unexpected errors: {report.errors}"

    # Zero provenance strings anywhere in blind CLDF CSVs.
    for csv_name in ("forms.csv", "cognates.csv", "paradigms.csv"):
        csv_text = (bundle_root / "cldf" / csv_name).read_text(encoding="utf-8")
        for leak in ("ETY_", "_loan", "_ln", "_coin", "_lump", "_acc_sg"):
            assert leak not in csv_text, f"Leaked {leak!r} in cldf/{csv_name}"

    # WorkbenchPayload leaf & historical cognatesets match cldf/cognates.csv COG_NNNN IDs.
    ds = pycldf.Dataset.from_metadata(cldf_res.metadata_path)
    cldf_cogs = {r["Cognateset_ID"] for r in ds["CognateTable"]}
    wb_data = json.loads(wb_res.payload_path.read_text(encoding="utf-8"))
    wb_leaf_cogs = {
        m["provenance"]["source_cognateset_id"]
        for lex in wb_data["lexicons"]
        for f in lex["forms"]
        for m in f["cognate_memberships"]
    }
    wb_hist_cogs = {
        m["provenance"]["source_cognateset_id"]
        for b in wb_data["historical_form_bindings"]
        for f in b["forms"]
        for m in f["cognate_memberships"]
    }
    assert wb_leaf_cogs == cldf_cogs
    assert wb_hist_cogs <= cldf_cogs
    assert all(c.startswith("COG_") for c in cldf_cogs)

    # Reverse maps in truth/proto_lexicons.json recover every leaking internal ID.
    truth_proto = ProtoLexiconTruthFile.model_validate_json(
        (bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert set(truth_proto.blind_form_id_map.values()) == {f.form_id for f in patched_leaves}
    assert set(truth_proto.blind_cognateset_map.keys()) == cldf_cogs

    # Passing blind_mode=True with debug_glosses=True / include_config_snapshot=True forces blind_mode=False.
    non_blind_root = tmp_path / "non_blind" / fixture["config"].family_id  # type: ignore[union-attr]
    nb_cldf = write_cldf_wordlist(
        non_blind_root,
        config=fixture["config"],  # type: ignore[arg-type]
        phylogeny=fixture["phylogeny"],  # type: ignore[arg-type]
        leaf_forms=fixture["leaf_forms"],  # type: ignore[arg-type]
        concept_glosses=fixture["concept_glosses"],  # type: ignore[arg-type]
        blind_mode=True,
        debug_glosses=True,
    )
    assert nb_cldf.blind_mode is False
    nb_side = write_sidecar_bundle(
        non_blind_root,
        config=fixture["config"],  # type: ignore[arg-type]
        cldf_result=nb_cldf,
        proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        branch_rules=fixture["branch_rules"],  # type: ignore[arg-type]
        events=fixture["events"],  # type: ignore[arg-type]
        derivation_traces=fixture["derivation_traces"],  # type: ignore[arg-type]
        paradigms=fixture["paradigms_truth"],  # type: ignore[arg-type]
        blind_mode=True,
        include_config_snapshot=True,
    )
    assert nb_side.manifest.blind_mode is False
    assert nb_side.manifest.config_snapshot is not None


def test_s30_workbench_contiguous_source_segment_slice(tmp_path: Path) -> None:
    """S30: non-contiguous boundary-spanning memberships emit contiguous slice runs, never spanning '-'."""
    fixture = _build_rich_synthetic_fixture(export_paradigms=False)
    proto_lex: ProtoLexiconTruthFile = fixture["proto_lexicons"]  # type: ignore[assignment]
    # Replace root CONCEPT_002 tie alternative with a boundary-containing form where 1 proto morph spans 2 runs.
    updated_pfs = []
    for pf in proto_lex.proto_forms:
        if pf.node_id == proto_lex.root_node_id and pf.concept_id == "CONCEPT_002":
            new_views = tuple(
                vv.model_copy(
                    update={
                        "tie_alternatives": (
                            ("s", "a", "m", "a", "-", "n", "i", "³³"),
                        )
                    }
                )
                if vv.view is EvaluationView.RAW_TOKENS
                else vv
                for vv in pf.validity_by_view
            )
            updated_pfs.append(pf.model_copy(update={"validity_by_view": new_views}))
        else:
            updated_pfs.append(pf)
    fixture["proto_lexicons"] = proto_lex.model_copy(update={"proto_forms": tuple(updated_pfs)})

    bundle_root, _, _, wb_res = _export_fixture_bundle(tmp_path, fixture)
    wb_data = json.loads(wb_res.payload_path.read_text(encoding="utf-8"))
    alt_forms = [
        f
        for b in wb_data["historical_form_bindings"]
        for f in b["forms"]
        if f["segments"] == ["s", "a", "m", "a", "-", "n", "i", "³³"]
    ]
    assert len(alt_forms) == 1
    mem = alt_forms[0]["cognate_memberships"][0]
    assert mem["segment_indices"] == [0, 1, 2, 3, 5, 6, 7]
    assert mem["provenance"]["source_segment_slice"] == ["1:4", "6:8"]
    assert validate_bundle(bundle_root, strict_dir_name=True).ok is True


def test_s31_validator_blind_opacity_and_integrity_gaps(tmp_path: Path) -> None:
    """S31: validate_bundle catches all blind-mode opacity leaks and integrity bypasses."""
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    family_id = fixture["config"].family_id  # type: ignore[union-attr]
    bundle_root, _, _, _ = _export_fixture_bundle(tmp_path / "base", fixture)
    assert validate_bundle(bundle_root, strict_dir_name=True).ok is True

    def _clone_and_reseal(name: str) -> Path:
        dst = tmp_path / name / family_id
        shutil.copytree(bundle_root, dst)
        return dst

    def _reseal_cldf(dst: Path) -> None:
        mp = dst / "generation_manifest.json"
        md = json.loads(mp.read_text(encoding="utf-8"))
        sha = compute_cldf_dataset_sha256(dst / "cldf")
        md["dataset_sha256"] = sha
        md["bundle_sha256"] = sha
        mp.write_text(json.dumps(md, indent=2), encoding="utf-8")

    # 1. FormTable.Loan=true in blind_mode=True
    d1 = _clone_and_reseal("loan_true")
    fp = d1 / "cldf" / "forms.csv"
    orig_fp = fp.read_text(encoding="utf-8")
    patched_fp = orig_fp.replace(",false", ",true", 1)
    assert patched_fp != orig_fp
    fp.write_text(patched_fp, encoding="utf-8")
    _reseal_cldf(d1)
    r1 = validate_bundle(d1, strict_dir_name=True)
    assert r1.ok is False and any("Loan=True" in e for e in r1.errors)

    # 2. Non-opaque ParameterTable.Name in blind_mode=True
    d2 = _clone_and_reseal("debug_gloss")
    pp = d2 / "cldf" / "parameters.csv"
    pp.write_text(pp.read_text(encoding="utf-8").replace("CONCEPT_001,CONCEPT_001", "CONCEPT_001,water"), encoding="utf-8")
    _reseal_cldf(d2)
    r2 = validate_bundle(d2, strict_dir_name=True)
    assert r2.ok is False and any("non-opaque Name" in e for e in r2.errors)

    # 3. Non-opaque CognateTable.Cognateset_ID in blind_mode=True
    d3 = _clone_and_reseal("raw_cog")
    cp = d3 / "cldf" / "cognates.csv"
    cp.write_text(cp.read_text(encoding="utf-8").replace(",COG_0001,", ",ETY_001,", 1), encoding="utf-8")
    _reseal_cldf(d3)
    r3 = validate_bundle(d3, strict_dir_name=True)
    assert r3.ok is False and any("non-opaque Cognateset_ID" in e for e in r3.errors)

    # 4. Provenance-leaking FormTable.ID (_loan) in blind_mode=True
    d4 = _clone_and_reseal("loan_fid")
    for fname in ("forms.csv", "cognates.csv"):
        p = d4 / "cldf" / fname
        p.write_text(p.read_text(encoding="utf-8").replace("F_L01_CONCEPT_001_01", "F_L01_CONCEPT_001_loan0"), encoding="utf-8")
    _reseal_cldf(d4)
    r4 = validate_bundle(d4, strict_dir_name=True)
    assert r4.ok is False and any("leaks provenance substring" in e for e in r4.errors)

    # 5. Non-opaque paradigms.csv Etymon_ID & non-NFC Form
    d5 = _clone_and_reseal("bad_paradigm")
    parp = d5 / "cldf" / "paradigms.csv"
    par_txt = parp.read_text(encoding="utf-8")
    first_cog = next(tok for tok in par_txt.split(",") if tok.strip().startswith("COG_")).strip()
    nfd_a = unicodedata.normalize("NFD", "ã")
    par_txt = par_txt.replace(first_cog, "ETY_001", 1).replace("pa⁵⁵ti²¹", f"p{nfd_a}⁵⁵ti²¹", 1)
    parp.write_text(par_txt, encoding="utf-8")
    _reseal_cldf(d5)
    r5 = validate_bundle(d5, strict_dir_name=True)
    assert r5.ok is False
    assert any("paradigms.csv" in e and "non-opaque Etymon_ID" in e for e in r5.errors)
    assert any("paradigms.csv" in e and "not NFC-normalized" in e for e in r5.errors)

    # 6. phoneme_classes.json family_id mismatch
    d6 = _clone_and_reseal("pc_fam_mismatch")
    pcp = d6 / "phoneme_classes.json"
    pc_obj = json.loads(pcp.read_text(encoding="utf-8"))
    pc_obj["family_id"] = "OTHER_FAMILY"
    pcp.write_text(json.dumps(pc_obj, indent=2), encoding="utf-8")
    r6 = validate_bundle(d6, strict_dir_name=True)
    assert r6.ok is False and any("phoneme_classes.json family_id" in e for e in r6.errors)

    # 7. require_truth=True fails even when manifest.truth_dir is tampered to null
    d7 = _clone_and_reseal("null_truth")
    shutil.rmtree(d7 / "truth")
    mp7 = d7 / "generation_manifest.json"
    md7 = json.loads(mp7.read_text(encoding="utf-8"))
    md7["truth_dir"] = None
    mp7.write_text(json.dumps(md7, indent=2), encoding="utf-8")
    r7 = validate_bundle(d7, strict_dir_name=True, require_truth=True)
    assert r7.ok is False and any("manifest.truth_dir is null" in e for e in r7.errors)

    # 8. Missing tree.nwk and tree_dataset_scoped.nwk
    d8 = _clone_and_reseal("missing_trees")
    (d8 / "tree.nwk").unlink()
    (d8 / "tree_dataset_scoped.nwk").unlink()
    r8 = validate_bundle(d8, strict_dir_name=True)
    assert r8.ok is False
    assert any("Missing required Newick file" in e for e in r8.errors)
    assert any("Missing required dataset-scoped Newick file" in e for e in r8.errors)

    # 9. Tone-only shattered morph slice in cognates.csv
    d9 = _clone_and_reseal("shattered_tone")
    cp9 = d9 / "cldf" / "cognates.csv"
    lines9 = cp9.read_text(encoding="utf-8").splitlines()
    # Split slice 6:7 (['i', '²¹']) on F_L01_CONCEPT_001_01 into 6:6 and a tone-only 7:7 row.
    new_lines9: list[str] = []
    injected = False
    for line in lines9:
        if not injected and "F_L01_CONCEPT_001_01" in line and ",6:7," in line:
            new_lines9.append(line.replace(",6:7,", ",6:6,", 1))
            extra_row = line.replace("_02,", "_03,", 1).replace(",6:7,", ",7:7,", 1)
            new_lines9.append(extra_row)
            injected = True
        else:
            new_lines9.append(line)
    assert injected
    cp9.write_text("\n".join(new_lines9) + "\n", encoding="utf-8")
    _reseal_cldf(d9)
    r9 = validate_bundle(d9, strict_dir_name=True)
    assert r9.ok is False and any("tone-only shattered morph slice" in e for e in r9.errors)


# ---------------------------------------------------------------------------
# Multi-Slice Tie Alternatives, Non-Blind Hygiene, Bundle Exporter & Hardened Validator
# ---------------------------------------------------------------------------


def test_proto_tie_alternatives_multislice_fused_proportional_and_hygiene() -> None:
    """Multi-slice fused compounds preserve all etymons with doubt=False; boundary-only rejected."""
    from pydantic import ValidationError

    from conlang_cognate_generation.schemas import MorphemeSliceTruth, ProtoFormTruth

    # Fused 2-etymon compound like golden N02 CONCEPT_009: k a b a d a (no '+' boundary)
    fused_pf = ProtoFormTruth(
        form_id="PF_N02_C009",
        node_id="N02",
        concept_id="CONCEPT_009",
        tokens=("k", "a", "b", "a", "d", "a"),
        morpheme_slices=(
            MorphemeSliceTruth(
                morph_id="m_cmp1",
                etymon_id="ETY_CMP_A",
                role=MorphRole.ROOT,
                start_index=1,
                end_index=2,
                tokens=("k", "a"),
            ),
            MorphemeSliceTruth(
                morph_id="m_cmp2",
                etymon_id="ETY_CMP_B",
                role=MorphRole.ROOT,
                start_index=3,
                end_index=6,
                tokens=("b", "a", "d", "a"),
            ),
        ),
        etymon_id="ETY_CMP_A",
    )

    # 1. Same-length fused tie alternative: exact ranges & both etymon IDs preserved with doubt=False.
    alt_same = _build_proto_lexical_form_dict(
        family_id="FAM",
        node_id="N02",
        proto_form=fused_pf,
        form_id_suffix="__alt1",
        tokens=("k", "a", "p", "a", "d", "a"),
        is_primary_truth=False,
        source_row=2,
    )
    assert len(alt_same["cognate_memberships"]) == 2
    assert alt_same["cognate_memberships"][0]["segment_indices"] == [0, 1]
    assert alt_same["cognate_memberships"][0]["cognate_set_id"] == "FAM:ETY_CMP_A"
    assert alt_same["cognate_memberships"][0]["provenance"]["doubt"] is False
    assert alt_same["cognate_memberships"][1]["segment_indices"] == [2, 3, 4, 5]
    assert alt_same["cognate_memberships"][1]["cognate_set_id"] == "FAM:ETY_CMP_B"
    assert alt_same["cognate_memberships"][1]["provenance"]["doubt"] is False

    # 2. Boundary-separated run-matching alternative: doubt=False & exact run mapping.
    alt_runs = _build_proto_lexical_form_dict(
        family_id="FAM",
        node_id="N02",
        proto_form=fused_pf,
        form_id_suffix="__alt2",
        tokens=("k", "a", "+", "p", "a", "t"),
        is_primary_truth=False,
        source_row=3,
    )
    assert len(alt_runs["cognate_memberships"]) == 2
    assert alt_runs["cognate_memberships"][0]["segment_indices"] == [0, 1]
    assert alt_runs["cognate_memberships"][0]["cognate_set_id"] == "FAM:ETY_CMP_A"
    assert alt_runs["cognate_memberships"][0]["provenance"]["doubt"] is False
    assert alt_runs["cognate_memberships"][1]["segment_indices"] == [3, 4, 5]
    assert alt_runs["cognate_memberships"][1]["cognate_set_id"] == "FAM:ETY_CMP_B"
    assert alt_runs["cognate_memberships"][1]["provenance"]["doubt"] is False

    # 3. Different-length fused alternative (5 tokens, 1 run, 2 slices): proportional partition preserves both etymons.
    alt_prop = _build_proto_lexical_form_dict(
        family_id="FAM",
        node_id="N02",
        proto_form=fused_pf,
        form_id_suffix="__alt3",
        tokens=("k", "a", "p", "a", "t"),
        is_primary_truth=False,
        source_row=4,
    )
    assert len(alt_prop["cognate_memberships"]) == 2
    assert alt_prop["cognate_memberships"][0]["cognate_set_id"] == "FAM:ETY_CMP_A"
    assert alt_prop["cognate_memberships"][1]["cognate_set_id"] == "FAM:ETY_CMP_B"
    assert all(m["provenance"]["doubt"] is False for m in alt_prop["cognate_memberships"])
    covered = sorted(i for m in alt_prop["cognate_memberships"] for i in m["segment_indices"])
    assert covered == [0, 1, 2, 3, 4]

    # 4. Fewer non-boundary tokens than slices: falls back to primary etymon_id with doubt=False.
    alt_short = _build_proto_lexical_form_dict(
        family_id="FAM",
        node_id="N02",
        proto_form=fused_pf,
        form_id_suffix="__alt4",
        tokens=("k",),
        is_primary_truth=False,
        source_row=5,
    )
    assert len(alt_short["cognate_memberships"]) == 1
    assert alt_short["cognate_memberships"][0]["segment_indices"] == [0]
    assert alt_short["cognate_memberships"][0]["cognate_set_id"] == "FAM:ETY_CMP_A"
    assert alt_short["cognate_memberships"][0]["provenance"]["doubt"] is False

    # 5. Boundary-only alternative raises ValueError (never emits empty memberships).
    with pytest.raises(ValueError, match="zero non-boundary tokens"):
        _build_proto_lexical_form_dict(
            family_id="FAM",
            node_id="N02",
            proto_form=fused_pf,
            form_id_suffix="__alt_empty",
            tokens=("+", "-"),
            is_primary_truth=False,
            source_row=6,
        )

    # 6. ViewValidityRecord.tie_alternatives validation rejects empty, boundary-only, non-NFC, slash, gap.
    nfd_a = unicodedata.normalize("NFD", "ã")
    for bad_alts in (
        ((),),
        (("+", "-"),),
        ((nfd_a,),),
        (("a/b",),),
        (("Ø",),),
    ):
        with pytest.raises(ValidationError):
            ViewValidityRecord(
                regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
                view=EvaluationView.RAW_TOKENS,
                validity=TargetValidity.UNDERDETERMINED,
                tie_alternatives=bad_alts,
            )

    valid_rec = ViewValidityRecord(
        regime=EvaluationRegime.BLIND_SUBTREE_ONLY,
        view=EvaluationView.RAW_TOKENS,
        validity=TargetValidity.UNDERDETERMINED,
        tie_alternatives=(("p", "a", "⁵⁵", "+", "t", "i", "²¹"),),
    )
    assert len(valid_rec.tie_alternatives) == 1


def test_workbench_adapter_nonblind_hygiene_and_branch_lengths_parity(tmp_path: Path) -> None:
    """Non-blind ID validation, duplicate rejection, effective branch lengths, and bundle exporter parity."""
    from conlang_cognate_generation.engine import simulate_family, write_bundle_to_dir

    fixture = _build_rich_synthetic_fixture(export_paradigms=False)
    config: SimulationConfig = fixture["config"]  # type: ignore[assignment]
    phylo = fixture["phylogeny"]
    leaf_forms: tuple[WordForm, ...] = fixture["leaf_forms"]  # type: ignore[assignment]

    # Duplicate form_id rejected in non-blind mode too.
    dup_leaves = (*leaf_forms, leaf_forms[0])
    with pytest.raises(ValueError, match="Duplicate leaf form_id"):
        build_workbench_payload_dict(
            config=config,
            phylogeny=phylo,  # type: ignore[arg-type]
            leaf_forms=dup_leaves,
            blind_mode=False,
        )

    # Invalid CLDF form_id rejected in non-blind mode too.
    bad_leaf = leaf_forms[0].model_copy(update={"form_id": "BAD.ID"})
    with pytest.raises(ValueError, match="CLDF FormTable.ID"):
        build_workbench_payload_dict(
            config=config,
            phylogeny=phylo,  # type: ignore[arg-type]
            leaf_forms=(bad_leaf, *leaf_forms[1:]),
            blind_mode=False,
        )

    # expose_loans_in_cldf=True disables blind mode in standalone build_workbench_payload_dict.
    nb_payload, _, _ = build_workbench_payload_dict(
        config=config,
        phylogeny=phylo,  # type: ignore[arg-type]
        leaf_forms=leaf_forms,
        proto_lexicons=fixture["proto_lexicons"],  # type: ignore[arg-type]
        blind_mode=True,
        expose_loans_in_cldf=True,
    )
    first_src_fid = nb_payload["lexicons"][0]["forms"][0]["provenance"]["source_form_id"]
    assert first_src_fid in {f.form_id for f in leaf_forms}

    # Simulated family: verify non-blind branch_lengths parity + export_workbench_from_bundle parity.
    sim_cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_PARITY_01",
        seed=77,
    )
    sim_cfg = SimulationConfig.model_validate(
        {
            **sim_cfg.model_dump(mode="python"),
            "tree": {**sim_cfg.tree.model_dump(mode="python"), "num_leaves": 4},
            "lexicon": {**sim_cfg.lexicon.model_dump(mode="python"), "num_core_concepts": 12},
            "emit_workbench_payload": True,
        }
    )
    bundle = simulate_family(sim_cfg)

    # (A) Blind mode export + export_workbench_from_bundle parity.
    blind_root = tmp_path / "blind" / sim_cfg.family_id
    blind_res = write_bundle_to_dir(bundle, blind_root, emit_workbench_payload=True)
    assert blind_res.validation_report.ok is True
    assert blind_res.workbench_result is not None
    orig_blind_wb = json.loads(blind_res.workbench_result.payload_path.read_text(encoding="utf-8"))
    re_blind_path = tmp_path / "re_blind.payload.json"
    export_workbench_from_bundle(blind_root, output_path=re_blind_path)
    re_blind_wb = json.loads(re_blind_path.read_text(encoding="utf-8"))
    for key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
        assert re_blind_wb[key] == orig_blind_wb[key], f"Blind parity mismatch on {key!r}"

    # (B) Non-blind mode export: branch_lengths match effective phon lengths (T02) + parity!
    nb_root = tmp_path / "nonblind" / sim_cfg.family_id
    nb_res = write_bundle_to_dir(
        bundle,
        nb_root,
        emit_workbench_payload=True,
        expose_loans_in_cldf=True,
        debug_glosses=True,
    )
    assert nb_res.validation_report.ok is True
    assert nb_res.workbench_result is not None
    orig_nb_wb = json.loads(nb_res.workbench_result.payload_path.read_text(encoding="utf-8"))
    expected_eff_newick = bundle.phylogeny.to_newick(
        dataset_prefix=sim_cfg.family_id,
        branch_lengths=bundle.geography.effective_branch_lengths("phon"),
    )
    assert orig_nb_wb["newick"] == expected_eff_newick
    assert orig_nb_wb["newick"] != bundle.phylogeny.to_newick(dataset_prefix=sim_cfg.family_id)

    re_nb_path = tmp_path / "re_nb.payload.json"
    export_workbench_from_bundle(nb_root, output_path=re_nb_path)
    re_nb_wb = json.loads(re_nb_path.read_text(encoding="utf-8"))
    for key in ("lexicons", "concepts", "newick", "historical_form_bindings"):
        assert re_nb_wb[key] == orig_nb_wb[key], f"Non-blind parity mismatch on {key!r}"

    # (C) include_targets=False and exclude_flagged_loans=True on non-blind bundle.
    no_targets_path = tmp_path / "no_targets.payload.json"
    nt_res = export_workbench_from_bundle(
        nb_root,
        output_path=no_targets_path,
        include_targets=False,
        exclude_flagged_loans=True,
    )
    nt_wb = json.loads(no_targets_path.read_text(encoding="utf-8"))
    assert nt_wb["historical_form_bindings"] == []
    assert nt_res.num_historical_bindings == 0
    ds_nb = pycldf.Dataset.from_metadata(nb_root / "cldf" / "Wordlist-metadata.json")
    loan_fids = {f"{sim_cfg.family_id}:{r['ID']}" for r in ds_nb["FormTable"] if r.get("Loan")}
    exported_fids = {f["form_id"] for lex in nt_wb["lexicons"] for f in lex["forms"]}
    assert exported_fids.isdisjoint(loan_fids)


def test_compile_phoneme_classes_populates_phonemes_without_class_pollution() -> None:
    """compile_phoneme_classes_file emits sorted BIPA PhonemeEntrySpecs with classes=()."""
    pc = compile_phoneme_classes_file(
        "SYNTH_PC_TEST",
        rules=(),
        inventories=(("p", "t", "k", "a", "i", "u", "⁵⁵", "+"),),
    )
    assert [entry.token for entry in pc.phonemes] == ["a", "i", "k", "p", "t", "u"]
    for entry in pc.phonemes:
        assert entry.classes == ()
        assert entry.scope_node_ids == ()
        assert len(entry.features) >= 1
        assert all(f[0] in {"+", "-"} for f in entry.features)

    # Confirm resolved_classes() keeps clean class-defining features (zero segment feature leakage).
    resolved = {c.class_id: c for c in pc.resolved_classes()}
    assert "VOWEL" in resolved
    assert set(resolved["VOWEL"].members) == {"a", "i", "u"}
    assert resolved["VOWEL"].features == ("+syllabic",)


def test_validator_hardened_workbench_rules_blind_maps_and_blind_only(tmp_path: Path) -> None:
    """Validator enforces strict WorkbenchPayload invariants, class refs, blind maps, and blind-only mode."""
    fixture = _build_rich_synthetic_fixture(export_paradigms=True)
    family_id = fixture["config"].family_id  # type: ignore[union-attr]
    bundle_root, _, _, _ = _export_fixture_bundle(tmp_path / "base", fixture)
    assert validate_bundle(bundle_root, strict_dir_name=True).ok is True

    def _clone(name: str) -> Path:
        dst = tmp_path / name / family_id
        shutil.copytree(bundle_root, dst)
        return dst

    # 1. Blind-only bundle (no truth/, no oracle, no manifest): fails require_truth=True, passes require_truth=False.
    d_blind = _clone("blind_only")
    shutil.rmtree(d_blind / "truth")
    (d_blind / "identifiability_oracle.json").unlink()
    (d_blind / "generation_manifest.json").unlink()
    wb_path_b = d_blind / "workbench" / f"{family_id}.payload.json"
    export_workbench_from_bundle(d_blind, output_path=wb_path_b, include_targets=False)
    assert validate_bundle(d_blind, require_truth=True).ok is False
    rep_blind = validate_bundle(d_blind, require_truth=False)
    assert rep_blind.ok is True, f"Blind-only validation errors: {rep_blind.errors}"
    assert rep_blind.family_id == family_id

    # 2. Extra disallowed top-level key in workbench payload.
    d_extra = _clone("wb_extra")
    wbp = d_extra / "workbench" / f"{family_id}.payload.json"
    wb_obj = json.loads(wbp.read_text(encoding="utf-8"))
    wb_obj["unexpected_field"] = True
    wbp.write_text(json.dumps(wb_obj, indent=2), encoding="utf-8")
    r_extra = validate_bundle(d_extra)
    assert r_extra.ok is False and any("disallowed top-level key" in e for e in r_extra.errors)

    # 3. Historical binding node_id not in workbench newick + form variety_id mismatch + bad enums + bad membership.
    d_wb_bad = _clone("wb_bad")
    wbp2 = d_wb_bad / "workbench" / f"{family_id}.payload.json"
    wb2 = json.loads(wbp2.read_text(encoding="utf-8"))
    wb2["historical_form_bindings"][0]["node_id"] = f"{family_id}:N999"
    wb2["historical_form_bindings"][0]["role"] = "invalid_role"
    wb2["historical_form_bindings"][0]["gold_evidence_kind"] = "bogus_kind"
    wb2["historical_form_bindings"][0]["target_validity"] = "bogus_validity"
    wb2["lexicons"][0]["forms"][0]["cognate_memberships"][0]["segment_indices"] = [999]
    wb2["lexicons"][0]["forms"][0]["cognate_memberships"][0]["slice_unit"] = "syllable"
    wbp2.write_text(json.dumps(wb2, indent=2), encoding="utf-8")
    r_wb_bad = validate_bundle(d_wb_bad)
    assert r_wb_bad.ok is False
    assert any("not an internal node" in e for e in r_wb_bad.errors)
    assert any("invalid role" in e for e in r_wb_bad.errors)
    assert any("invalid gold_evidence_kind" in e for e in r_wb_bad.errors)
    assert any("invalid target_validity" in e for e in r_wb_bad.errors)
    assert any("out of bounds" in e for e in r_wb_bad.errors)
    assert any("invalid slice_unit" in e for e in r_wb_bad.errors)

    # 4. branch_rules.json referencing undefined $CLASS_ID not in phoneme_classes.json.
    d_cls = _clone("bad_class_ref")
    br_path = d_cls / "truth" / "branch_rules.json"
    br_obj = json.loads(br_path.read_text(encoding="utf-8"))
    br_obj["rules"][0]["dsl_projection"] = "$GHOST_CLASS > $VOICED_STOP / # _"
    br_obj["rules"][0]["referenced_class_ids"] = ["GHOST_CLASS", "VOICED_STOP"]
    br_path.write_text(json.dumps(br_obj, indent=2), encoding="utf-8")
    r_cls = validate_bundle(d_cls)
    assert r_cls.ok is False and any("GHOST_CLASS" in e for e in r_cls.errors)

    # 5. truth/proto_lexicons.json blind_cognateset_map / blind_form_id_map missing entries.
    d_maps = _clone("missing_blind_maps")
    pl_path = d_maps / "truth" / "proto_lexicons.json"
    pl_obj = json.loads(pl_path.read_text(encoding="utf-8"))
    pl_obj["blind_cognateset_map"] = {}
    pl_obj["blind_form_id_map"] = {}
    pl_path.write_text(json.dumps(pl_obj, indent=2), encoding="utf-8")
    r_maps = validate_bundle(d_maps)
    assert r_maps.ok is False
    assert any("blind_form_id_map missing" in e for e in r_maps.errors)
    assert any("blind_cognateset_map missing" in e for e in r_maps.errors)

    # 6. MINOR-4: mismatched membership cognate_set_id vs f"{family_id}:{src_cog}" and leaf concept_id absent from concepts.
    d_m4 = _clone("minor4_wb_checks")
    wbp_m4 = d_m4 / "workbench" / f"{family_id}.payload.json"
    wb_m4 = json.loads(wbp_m4.read_text(encoding="utf-8"))
    wb_m4["lexicons"][0]["forms"][0]["cognate_memberships"][0]["cognate_set_id"] = (
        f"WRONG_FAMILY:{wb_m4['lexicons'][0]['forms'][0]['cognate_memberships'][0]['provenance']['source_cognateset_id']}"
    )
    wb_m4["historical_form_bindings"][0]["forms"][0]["cognate_memberships"][0]["cognate_set_id"] = (
        f"{family_id}:COG_9999"
    )
    wb_m4["lexicons"][0]["forms"][0]["concept_id"] = f"{family_id}:CONCEPT_MISSING"
    wbp_m4.write_text(json.dumps(wb_m4, indent=2), encoding="utf-8")
    r_m4 = validate_bundle(d_m4)
    assert r_m4.ok is False
    assert any(
        "leaf membership" in e and "cognate_set_id" in e for e in r_m4.errors
    )
    assert any(
        "historical membership" in e and "cognate_set_id" in e for e in r_m4.errors
    )
    assert any(
        "CONCEPT_MISSING" in e and "not present in concepts" in e for e in r_m4.errors
    )


def test_strict_regime_view_lookup_and_empty_oracle_fallback(tmp_path: Path) -> None:
    """MAJOR-2: missing (regime, view) raises ValueError when validity_by_view is non-empty; empty defaults to VALIDATED."""
    fixture = _build_rich_synthetic_fixture(export_paradigms=False)
    config: SimulationConfig = fixture["config"]  # type: ignore[assignment]
    phylo = fixture["phylogeny"]
    leaf_forms: tuple[WordForm, ...] = fixture["leaf_forms"]  # type: ignore[assignment]
    proto_lex: ProtoLexiconTruthFile = fixture["proto_lexicons"]  # type: ignore[assignment]

    # 1. Direct _select_view_validity raises ValueError naming requested & available pairs.
    first_pf = proto_lex.proto_forms[0]
    with pytest.raises(ValueError) as exc_info:
        _select_view_validity(
            first_pf,
            regime=EvaluationRegime.ORACLE_COGNACY,
            view=EvaluationView.RAW_TOKENS,
        )
    msg = str(exc_info.value)
    assert EvaluationRegime.ORACLE_COGNACY.value in msg
    assert EvaluationView.RAW_TOKENS.value in msg
    assert EvaluationRegime.BLIND_SUBTREE_ONLY.value in msg
    assert EvaluationView.SEGMENTAL_ONLY.value in msg

    # 2. build_workbench_payload_dict raises ValueError on missing (regime, view) when validity_by_view is non-empty.
    with pytest.raises(ValueError, match="oracle_cognacy"):
        build_workbench_payload_dict(
            config=config,
            phylogeny=phylo,  # type: ignore[arg-type]
            leaf_forms=leaf_forms,
            proto_lexicons=proto_lex,
            adapter_regime=EvaluationRegime.ORACLE_COGNACY,
            adapter_view=EvaluationView.RAW_TOKENS,
        )

    # 3. export_workbench_from_bundle raises ValueError on missing (regime, view) and on bogus enum strings.
    bundle_root, _, _, _ = _export_fixture_bundle(tmp_path / "strict_view", fixture)
    with pytest.raises(ValueError) as exc_bundle:
        export_workbench_from_bundle(
            bundle_root,
            output_path=tmp_path / "missing_regime.payload.json",
            regime=EvaluationRegime.ORACLE_COGNACY,
            view=EvaluationView.RAW_TOKENS,
        )
    assert EvaluationRegime.ORACLE_COGNACY.value in str(exc_bundle.value)
    assert EvaluationRegime.BLIND_SUBTREE_ONLY.value in str(exc_bundle.value)

    with pytest.raises(ValueError):
        export_workbench_from_bundle(
            bundle_root,
            output_path=tmp_path / "bogus_regime.payload.json",
            regime="TOTALLY_BOGUS",  # type: ignore[arg-type]
            view="FAKE_VIEW",  # type: ignore[arg-type]
        )

    # 4. Empty validity_by_view (oracle disabled) still defaults cleanly to TargetValidity.VALIDATED.
    empty_vv_proto = proto_lex.model_copy(
        update={
            "proto_forms": tuple(
                pf.model_copy(update={"validity_by_view": ()})
                for pf in proto_lex.proto_forms
            )
        }
    )
    assert (
        _select_view_validity(
            empty_vv_proto.proto_forms[0],
            regime=EvaluationRegime.ORACLE_COGNACY,
            view=EvaluationView.RAW_TOKENS,
        )
        is None
    )
    payload_empty, num_val, num_und = build_workbench_payload_dict(
        config=config,
        phylogeny=phylo,  # type: ignore[arg-type]
        leaf_forms=leaf_forms,
        proto_lexicons=empty_vv_proto,
        adapter_regime=EvaluationRegime.ORACLE_COGNACY,
        adapter_view=EvaluationView.RAW_TOKENS,
    )
    assert num_und == 0
    assert num_val == len(empty_vv_proto.proto_forms)
    assert all(
        b["target_validity"] == TargetValidity.VALIDATED.value
        for b in payload_empty["historical_form_bindings"]
    )

    # Same oracle-disabled fallback through export_workbench_from_bundle.
    oracle_disabled_dir = tmp_path / "oracle_disabled" / config.family_id
    shutil.copytree(bundle_root, oracle_disabled_dir)
    pl_on_disk = ProtoLexiconTruthFile.model_validate_json(
        (oracle_disabled_dir / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    pl_cleared = pl_on_disk.model_copy(
        update={
            "proto_forms": tuple(
                pf.model_copy(update={"validity_by_view": ()})
                for pf in pl_on_disk.proto_forms
            )
        }
    )
    (oracle_disabled_dir / "truth" / "proto_lexicons.json").write_text(
        pl_cleared.model_dump_json(indent=2),
        encoding="utf-8",
    )
    res_empty = export_workbench_from_bundle(
        oracle_disabled_dir,
        output_path=tmp_path / "oracle_disabled.payload.json",
        regime=EvaluationRegime.ORACLE_COGNACY,
        view=EvaluationView.RAW_TOKENS,
    )
    assert res_empty.num_underdetermined_forms == 0
    assert res_empty.num_validated_forms == len(pl_cleared.proto_forms)


def test_export_workbench_from_bundle_rejects_variety_emptied_by_loan_exclusion(
    tmp_path: Path,
) -> None:
    """MAJOR-3: exclude_flagged_loans=True raises ValueError naming emptied variety(ies)."""
    import csv

    fixture = _build_rich_synthetic_fixture(export_paradigms=False)
    bundle_root, _, _, _ = _export_fixture_bundle(
        tmp_path / "nonblind_loans",
        fixture,
        expose_loans_in_cldf=True,
        debug_glosses=True,
    )

    # Mark every form belonging to L01 as Loan=true while leaving all other varieties intact.
    forms_csv = bundle_root / "cldf" / "forms.csv"
    with forms_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or ())
        rows = list(reader)
    l01_rows = 0
    for row in rows:
        if row["Language_ID"] == "L01":
            row["Loan"] = "true"
            l01_rows += 1
    assert l01_rows >= 1
    with forms_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError) as exc_info:
        export_workbench_from_bundle(
            bundle_root,
            output_path=tmp_path / "should_fail.payload.json",
            exclude_flagged_loans=True,
        )
    assert "L01" in str(exc_info.value)

    # Without exclude_flagged_loans, export succeeds cleanly.
    ok_res = export_workbench_from_bundle(
        bundle_root,
        output_path=tmp_path / "keep_loans.payload.json",
        exclude_flagged_loans=False,
    )
    assert ok_res.num_lexicons == len(fixture["phylogeny"].leaf_ids)  # type: ignore[union-attr]




