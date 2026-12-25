"""Curated 18-concept deterministic Golden Fixture (`SYNTH_GOLDEN_001`) for SynthPhylo.

Constructs a fast (<1 s), human-inspectable, 100% deterministic miniature family:

- **Phylogeny:** 3 internal nodes (`N00` root, `N01` West, `N02` East) and 4 leaves
  (`((L01:1.5,L02:1.5)N01:1.0,(L03:1.5,L04:1.5)N02:1.0)N00;`).
- **Lexicon:** 18 core concepts (`CONCEPT_001`..`CONCEPT_018`) plus a co-evolving `3x`
  latent semantic-shift pool (`POOL_0001`..`POOL_0054`).
- **All 9 diachronic & identifiability edge cases deterministically present:**
  1. Conditioned split (`*k > tʃ / _ $FRONT_VOWEL`) on `N00->N01` (`CONCEPT_001`,
     `CONCEPT_002`; control `CONCEPT_003`) with valid `$CLASS_ID` projection in
     `phoneme_classes.json`.
  2. Haudricourt coda-loss tonogenesis (`*paʔ > pa⁵⁵`, `*pah > pa²¹`, `*pa > pa³³`)
     on West terminal branches (`N01->L01`, `N01->L02`; `CONCEPT_004`..`CONCEPT_006`),
     yielding tone-inclusive `Segment_Slice`s and `RAW_TOKENS` (`VALIDATED`) vs.
     `SEGMENTAL_ONLY` (`UNDERDETERMINED`) divergence at `N01`.
  3. Binary-root peripheral `-`-bounded suffixation cladistic tie (`N01` `-ni` on
     `CONCEPT_007` vs. `N02` `-ru` on `CONCEPT_008`, `EdgeTag.AFFIX`).
  4. Compound `+ > Ø` boundary fusion (`EdgeTag.FUSION`) on `N00->N02` feeding
     intervocalic lenition (`*ka+pata -> *kapata -> kabada`, `CONCEPT_009`) while
     preserving 2 disjoint stem morpheme slices (`1:2` and `3:6`).
  5. 4-cell agglutinative inflectional paradigms demonstrating:
     (a) Sturtevant's Paradox / pan-family final devoicing (`*rad > rat` citation vs.
         oblique `*rad-a > rad-a` on high-stability `CONCEPT_010`, so
         `paradigm_comparison.paradigm_resolves_ambiguity == True`),
     (b) Kuryłowicz/Mańczak analogical leveling (`EdgeTag.ANALOGY`) on low-stability
         `CONCEPT_011` (`*nab > nap / nap-a` on `N02->L04`) while high-stability
         `CONCEPT_010` resists, and
     (c) Romance-style citation-cell shift (`nom_sg -> acc_sg`, `EdgeTag.CITATION_SHIFT`)
         on `CONCEPT_012` (`N02->L03`).
  6. Early pre-shift cryptic loan (`CONCEPT_013`, `L03 -> L02` at `t=1.15 ky`,
     `STRATIFIED` lumped) vs. late post-shift transparent loan (`CONCEPT_014`,
     `L02 -> L03` at `t=2.30 ky`, `STRATIFIED` separated) between contemporaneous
     `L02` and `L03` (`EdgeTag.LOAN`).
  7. Co-evolving `3x` latent-pool semantic replacement (`POOL_0001 -> CONCEPT_015` on
     `N01->L01`, `EdgeTag.SEM_SHIFT`) plus parallel semantic shift homoplasy
     (`POOL_0002 -> CONCEPT_016` independently on `N01->L01` and `N02->L03`, yielding
     `parallel_semantic_shift_homoplasy == True`).
  8. Pan-clade merger (`*q, *k > k` across both `N00->N01` and `N00->N02` in
     counterfeeding order after palatalization, `CONCEPT_017` `*qala > kala` ->
     `PAN_CLADE_MERGER` -> `TargetValidity.UNDERDETERMINED` with `tie_alternatives`
     and split `:underdetermined` `HistoricalFormBinding` in `workbench/`).
  9. `light_default` leaf transcription micro-noise (`EdgeTag.NOISE`, `s -> h`) on
     one leaf word (`L04`, `CONCEPT_018`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np

from conlang_cognate_generation.engine import (
    ExportedBundleResult,
    SimulationBundleData,
    export_simulation_bundle,
)
from conlang_cognate_generation.export.sidecar_writer import build_proto_form_truth
from conlang_cognate_generation.lexicon.borrowing import (
    LoanCognacyMetadata,
    execute_borrowing_event,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    build_stem_word_form,
    sanitize_id_fragment,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
)
from conlang_cognate_generation.lexicon.replacement import replace_single_concept
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    apply_analogical_leveling,
    apply_citation_cell_shift,
    inflect_stem,
)
from conlang_cognate_generation.oracle import compute_identifiability_oracle
from conlang_cognate_generation.phonology.features import (
    STANDARD_NATURAL_CLASSES,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    build_tone_constraint_config,
    collect_attested_tone_categories,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors, load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    validate_safe_identifier,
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
    ChronologicalRuleTruth,
    DerivationTracesTruthFile,
    EventsTruthFile,
    ParadigmTableTruth,
    PhonemeClassDefinition,
    PhonemeClassFile,
    ProtoFormTruth,
    ProtoLexiconTruthFile,
    RuleExtensionRecord,
    RuleExtensionsTruthFile,
    SimulationEventTruth,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    WordForm,
)
from conlang_cognate_generation.tree.geography import simulate_geography
from conlang_cognate_generation.tree.phylo import (
    PhyloEdge,
    PhyloNode,
    SimulatedPhylogeny,
)

GOLDEN_SEED: Final[int] = 20260401
GOLDEN_WEST_TONE_MAP: Final[dict[str, str]] = {
    "A": "³³",
    "B": "⁵⁵",
    "C": "²¹",
    "D": "⁴⁴",
}

_PROTO_CONSONANTS: Final[tuple[str, ...]] = (
    "p", "t", "k", "q", "b", "d", "g", "m", "n", "s", "ʃ", "h", "ʔ", "l", "r", "w", "j",
)
_PROTO_VOWELS: Final[tuple[str, ...]] = ("a", "e", "i", "o", "u")

# Curated 18 core concepts: (concept_id, gloss, pos, stability_gamma, borrowability_b, cluster_id, segments, etymon_id)
_GOLDEN_CORE_SPECS: Final[tuple[tuple[str, str, PartOfSpeech, float, float, int, tuple[str, ...], str], ...]] = (
    ("CONCEPT_001", "sun", PartOfSpeech.NOUN, 0.35, 0.08, 1, ("k", "i", "m", "a"), "ETY_001"),
    ("CONCEPT_002", "moon", PartOfSpeech.NOUN, 0.38, 0.10, 1, ("k", "e", "l", "o"), "ETY_002"),
    ("CONCEPT_003", "star", PartOfSpeech.NOUN, 0.45, 0.12, 1, ("k", "a", "n", "u"), "ETY_003"),
    ("CONCEPT_004", "water", PartOfSpeech.NOUN, 0.30, 0.06, 2, ("p", "a", "ʔ"), "ETY_004"),
    ("CONCEPT_005", "fire", PartOfSpeech.NOUN, 0.32, 0.07, 2, ("p", "a", "h"), "ETY_005"),
    ("CONCEPT_006", "stone", PartOfSpeech.NOUN, 0.40, 0.09, 2, ("p", "a"), "ETY_006"),
    ("CONCEPT_007", "hand", PartOfSpeech.NOUN, 0.34, 0.08, 3, ("s", "a", "m", "a"), "ETY_007"),
    ("CONCEPT_008", "foot", PartOfSpeech.NOUN, 0.36, 0.09, 3, ("m", "o", "l", "a"), "ETY_008"),
    # CONCEPT_009 is constructed specially as the compound *ka+pata (2 morphs: ETY_009_A + head ROOT ETY_009_B).
    ("CONCEPT_009", "road", PartOfSpeech.NOUN, 0.65, 0.22, 4, ("k", "a", "p", "a", "t", "a"), "ETY_009_B"),
    # CONCEPT_010..012 test 4-cell paradigms (Sturtevant devoicing, leveling, citation shift).
    ("CONCEPT_010", "bone", PartOfSpeech.NOUN, 0.20, 0.05, 3, ("r", "a", "d"), "ETY_010"),
    ("CONCEPT_011", "bark", PartOfSpeech.NOUN, 1.80, 0.25, 5, ("n", "a", "b"), "ETY_011"),
    ("CONCEPT_012", "name", PartOfSpeech.NOUN, 0.42, 0.11, 6, ("m", "o", "n"), "ETY_012"),
    # CONCEPT_013..014 test early pre-shift cryptic vs. late post-shift transparent loans.
    ("CONCEPT_013", "boat", PartOfSpeech.NOUN, 0.90, 0.55, 7, ("l", "o", "m", "a"), "ETY_013"),
    ("CONCEPT_014", "axe", PartOfSpeech.NOUN, 0.85, 0.52, 7, ("k", "i", "n", "a"), "ETY_014"),
    # CONCEPT_015..016 test 3x latent-pool replacement & parallel semantic shift homoplasy.
    ("CONCEPT_015", "walk", PartOfSpeech.VERB, 0.75, 0.18, 8, ("m", "a", "l", "u"), "ETY_015"),
    ("CONCEPT_016", "turn", PartOfSpeech.VERB, 0.80, 0.20, 9, ("w", "a", "l", "u"), "ETY_016"),
    # CONCEPT_017 tests pan-clade merger (*q, *k > k -> PAN_CLADE_MERGER / UNDERDETERMINED).
    ("CONCEPT_017", "mountain", PartOfSpeech.NOUN, 0.50, 0.15, 2, ("q", "a", "l", "a"), "ETY_017"),
    # CONCEPT_018 tests light_default leaf transcription micro-noise (EdgeTag.NOISE on L04).
    ("CONCEPT_018", "cloud", PartOfSpeech.NOUN, 0.55, 0.14, 1, ("s", "u", "m", "a"), "ETY_018"),
)


def _build_golden_config(
    family_id: str,
    *,
    emit_workbench_payload: bool = True,
    export_paradigms: bool = True,
) -> SimulationConfig:
    """Build the validated ``SimulationConfig`` matching the 18-concept golden fixture."""
    return SimulationConfig(
        family_id=validate_safe_identifier(family_id, field_name="family_id"),
        seed=GOLDEN_SEED,
        preset=PresetName.GOLDEN_FIXTURE,
        tree=TreeConfig(
            num_leaves=4,
            root_depth_ky=2.5,
            polytomy_probability=0.0,
            min_branch_length_ky=0.5,
            include_outgroup=False,
        ),
        geography_rate=GeographyRateConfig(
            island_jump_probability=0.0,
            island_jump_distance=0.0,
            beta_iso=0.25,
            sigma_clock=0.15,
        ),
        phonology=PhonologyConfig(
            consonant_inventory_min=14,
            consonant_inventory_max=24,
            vowel_inventory_min=5,
            vowel_inventory_max=7,
            rule_rate_per_ky=2.5,
            leaf_stress_transcription_probability=0.0,
        ),
        prosody_tone=ProsodyToneConfig(
            initial_tonal=False,
            initial_tone_count=0,
            tonogenesis_probability=0.50,
            registrogenesis_probability=0.0,
            max_targets_per_tbu=3,
            float_dock_direction="left",
            stress_system="penultimate",
            tone_contour_drift_rate=0.0,
        ),
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=4,
            export_paradigms=export_paradigms,
        ),
        lexicon=LexiconConfig(
            num_core_concepts=18,
            latent_pool_multiplier=3,
            debug_glosses=False,
        ),
        borrowing=BorrowingConfig(
            enabled=True,
            loan_cognacy_mode=LoanCognacyMode.STRATIFIED,
            cryptic_loan_age_fraction=0.35,
            nativize_segments=True,
        ),
        noise=NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        oracle=OracleConfig(
            enabled=True,
            k_max_alternatives=4,
            max_zero_reflex_subset=4,
            compute_level_ii=True,
            compute_paradigm_comparison=True,
        ),
        emit_workbench_payload=emit_workbench_payload,
    )


def _build_golden_phylogeny() -> SimulatedPhylogeny:
    """Build the exact 3-internal-node, 4-leaf topology: ``((L01:1.5,L02:1.5)N01:1.0,(L03:1.5,L04:1.5)N02:1.0)N00;``."""
    nodes = (
        PhyloNode(
            node_id="N00",
            parent_id=None,
            children_ids=("N01", "N02"),
            time_from_root_ky=0.0,
            is_leaf=False,
            is_root=True,
            depth=0,
        ),
        PhyloNode(
            node_id="N01",
            parent_id="N00",
            children_ids=("L01", "L02"),
            time_from_root_ky=1.0,
            is_leaf=False,
            is_root=False,
            depth=1,
        ),
        PhyloNode(
            node_id="L01",
            parent_id="N01",
            children_ids=(),
            time_from_root_ky=2.5,
            is_leaf=True,
            is_root=False,
            depth=2,
        ),
        PhyloNode(
            node_id="L02",
            parent_id="N01",
            children_ids=(),
            time_from_root_ky=2.5,
            is_leaf=True,
            is_root=False,
            depth=2,
        ),
        PhyloNode(
            node_id="N02",
            parent_id="N00",
            children_ids=("L03", "L04"),
            time_from_root_ky=1.0,
            is_leaf=False,
            is_root=False,
            depth=1,
        ),
        PhyloNode(
            node_id="L03",
            parent_id="N02",
            children_ids=(),
            time_from_root_ky=2.5,
            is_leaf=True,
            is_root=False,
            depth=2,
        ),
        PhyloNode(
            node_id="L04",
            parent_id="N02",
            children_ids=(),
            time_from_root_ky=2.5,
            is_leaf=True,
            is_root=False,
            depth=2,
        ),
    )
    edges = (
        PhyloEdge(
            branch_id="N00->N01",
            parent_id="N00",
            child_id="N01",
            t_start_ky=0.0,
            t_end_ky=1.0,
            duration_ky=1.0,
            is_terminal=False,
        ),
        PhyloEdge(
            branch_id="N01->L01",
            parent_id="N01",
            child_id="L01",
            t_start_ky=1.0,
            t_end_ky=2.5,
            duration_ky=1.5,
            is_terminal=True,
        ),
        PhyloEdge(
            branch_id="N01->L02",
            parent_id="N01",
            child_id="L02",
            t_start_ky=1.0,
            t_end_ky=2.5,
            duration_ky=1.5,
            is_terminal=True,
        ),
        PhyloEdge(
            branch_id="N00->N02",
            parent_id="N00",
            child_id="N02",
            t_start_ky=0.0,
            t_end_ky=1.0,
            duration_ky=1.0,
            is_terminal=False,
        ),
        PhyloEdge(
            branch_id="N02->L03",
            parent_id="N02",
            child_id="L03",
            t_start_ky=1.0,
            t_end_ky=2.5,
            duration_ky=1.5,
            is_terminal=True,
        ),
        PhyloEdge(
            branch_id="N02->L04",
            parent_id="N02",
            child_id="L04",
            t_start_ky=1.0,
            t_end_ky=2.5,
            duration_ky=1.5,
            is_terminal=True,
        ),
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


def _build_golden_paradigm_templates() -> ParadigmTemplateSet:
    """Build deterministic 4-cell AGGLUTINATIVE templates with vowel-initial oblique suffixes."""
    noun_template = ParadigmTemplate(
        template_id="TMPL_GOLDEN_NOUN",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(
                cell_id="nom_sg",
                features=("NOM", "SG"),
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_NOUN_nom_sg",
                segments=(),
            ),
            ParadigmAffixSpec(
                cell_id="acc_sg",
                features=("ACC", "SG"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_NOUN_acc_sg",
                segments=("m", "a"),
            ),
            ParadigmAffixSpec(
                cell_id="gen_sg",
                features=("GEN", "SG"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_NOUN_gen_sg",
                segments=("a",),
            ),
            ParadigmAffixSpec(
                cell_id="loc_sg",
                features=("LOC", "SG"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_NOUN_loc_sg",
                segments=("u",),
            ),
        ),
    )
    verb_template = ParadigmTemplate(
        template_id="TMPL_GOLDEN_VERB",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.VERB,
        citation_cell_id="prs_3sg",
        cells=(
            ParadigmAffixSpec(
                cell_id="prs_3sg",
                features=("PRS", "3SG"),
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_VERB_prs_3sg",
                segments=(),
            ),
            ParadigmAffixSpec(
                cell_id="prs_1sg",
                features=("PRS", "1SG"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_VERB_prs_1sg",
                segments=("n", "i"),
            ),
            ParadigmAffixSpec(
                cell_id="pst_3sg",
                features=("PST", "3SG"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_VERB_pst_3sg",
                segments=("a",),
            ),
            ParadigmAffixSpec(
                cell_id="pfv",
                features=("PFV",),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_VERB_pfv",
                segments=("o",),
            ),
        ),
    )
    adj_template = ParadigmTemplate(
        template_id="TMPL_GOLDEN_ADJ",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.ADJECTIVE,
        citation_cell_id="pred",
        cells=(
            ParadigmAffixSpec(
                cell_id="pred",
                features=("PRED",),
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_ADJ_pred",
                segments=(),
            ),
            ParadigmAffixSpec(
                cell_id="attr",
                features=("ATTR",),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_ADJ_attr",
                segments=("i",),
            ),
        ),
    )
    func_template = ParadigmTemplate(
        template_id="TMPL_GOLDEN_FUNC",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.FUNCTION,
        citation_cell_id="citation",
        cells=(
            ParadigmAffixSpec(
                cell_id="citation",
                features=("CIT",),
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_FUNC_citation",
                segments=(),
            ),
        ),
    )
    return ParadigmTemplateSet(
        profile=MorphologyProfile.AGGLUTINATIVE,
        templates={
            PartOfSpeech.NOUN: noun_template,
            PartOfSpeech.VERB: verb_template,
            PartOfSpeech.ADJECTIVE: adj_template,
            PartOfSpeech.FUNCTION: func_template,
        },
    )


def _build_compound_root_form(
    *,
    variety_id: str,
    concept_id: str,
    syllabify_fn: object,
) -> WordForm:
    """Build proto-compound ``*ka+pata`` with two disjoint stem morphs and ``+`` boundary."""
    fid = f"F_{variety_id}_{concept_id}_0"
    m_left = Morph(morph_id=f"M_{fid}_L", etymon_id="ETY_009_A", role=MorphRole.COMPOUND_STEM)
    m_right = Morph(morph_id=f"M_{fid}_R", etymon_id="ETY_009_B", role=MorphRole.ROOT)
    slots = (
        SegSlot(slot_id=f"S_{fid}_0", symbol="k", morph_id=m_left.morph_id, origin_etymon_id="ETY_009_A"),
        SegSlot(slot_id=f"S_{fid}_1", symbol="a", morph_id=m_left.morph_id, origin_etymon_id="ETY_009_A"),
        SegSlot(slot_id=f"S_{fid}_2", symbol="p", morph_id=m_right.morph_id, origin_etymon_id="ETY_009_B"),
        SegSlot(slot_id=f"S_{fid}_3", symbol="a", morph_id=m_right.morph_id, origin_etymon_id="ETY_009_B"),
        SegSlot(slot_id=f"S_{fid}_4", symbol="t", morph_id=m_right.morph_id, origin_etymon_id="ETY_009_B"),
        SegSlot(slot_id=f"S_{fid}_5", symbol="a", morph_id=m_right.morph_id, origin_etymon_id="ETY_009_B"),
    )
    boundary = BoundarySlot(
        boundary_id=f"B_{fid}_plus",
        symbol="+",
        after_slot_index=1,
        left_morph_id=m_left.morph_id,
        right_morph_id=m_right.morph_id,
    )
    form = WordForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        boundaries=(boundary,),
        morphs=(m_left, m_right),
        etymon_id="ETY_009_B",
    )
    return syllabify_fn(form)  # type: ignore[operator]


def _clone_lexicon_for_variety(
    lexicon: Mapping[str, LexemeEntry],
    variety_id: str,
    *,
    syllabify_fn: object,
) -> dict[str, LexemeEntry]:
    """Deep-copy a node's lexicon to a child variety with clean child-scoped IDs."""
    cloned: dict[str, LexemeEntry] = {}
    safe_v = sanitize_id_fragment(variety_id)
    for cid, entry in lexicon.items():
        safe_c = sanitize_id_fragment(cid)
        if entry.paradigm is not None:
            new_cells: list[ParadigmCell] = []
            for cell in entry.paradigm.cells:
                nfid = f"F_{safe_v}_{safe_c}_{sanitize_id_fragment(cell.cell_id)}"
                nf = cell.form.model_copy(
                    update={"form_id": nfid, "variety_id": variety_id}
                )
                nf = syllabify_fn(nf)  # type: ignore[operator]
                new_cells.append(cell.model_copy(update={"form": nf}))
            new_par = entry.paradigm.model_copy(
                update={
                    "paradigm_id": f"PAR_{safe_v}_{safe_c}",
                    "variety_id": variety_id,
                    "cells": tuple(new_cells),
                }
            )
            cit_cell = next(c for c in new_par.cells if c.cell_id == new_par.citation_cell_id)
            extra_cits: list[WordForm] = []
            for idx, extra in enumerate(entry.citation_forms[1:], start=1):
                ef = extra.model_copy(
                    update={"form_id": f"F_{safe_v}_{safe_c}_syn{idx}", "variety_id": variety_id}
                )
                extra_cits.append(syllabify_fn(ef))  # type: ignore[operator]
            cloned[cid] = entry.model_copy(
                update={
                    "citation_forms": (cit_cell.form, *extra_cits),
                    "paradigm": new_par,
                }
            )
        else:
            new_cits: list[WordForm] = []
            for idx, cf in enumerate(entry.citation_forms):
                nfid = f"F_{safe_v}_{safe_c}" if idx == 0 else f"F_{safe_v}_{safe_c}_syn{idx}"
                nf = cf.model_copy(update={"form_id": nfid, "variety_id": variety_id})
                new_cits.append(syllabify_fn(nf))  # type: ignore[operator]
            cloned[cid] = entry.model_copy(update={"citation_forms": tuple(new_cits)})
    return cloned


def _apply_rule_to_lexicons(
    *,
    core: dict[str, LexemeEntry],
    pool: dict[str, LexemeEntry],
    rule: ExecutableSoundRule,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    grammar: SyllabificationGrammar,
    prosody_cfg: ProsodyToneConfig,
    tone_map: dict[str, str] | None = None,
    inventory_segments: Sequence[str],
    caused_merger: bool = False,
    caused_split: bool = False,
) -> tuple[
    dict[str, LexemeEntry],
    dict[str, LexemeEntry],
    ChronologicalRuleTruth,
    SimulationEventTruth,
    tuple[DerivationEdge, ...],
    RuleExtensionRecord,
]:
    """Apply one ``ExecutableSoundRule`` uniformly to both core and co-evolving latent pool."""
    from conlang_cognate_generation.engine.simulator import _extract_form_rule_extension_triples

    event_id = f"EVT_RULE_{sanitize_id_fragment(branch_id)}_{step_order:02d}_{sanitize_id_fragment(rule.rule_id)}"
    all_edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    ext_triples: list[tuple[str, str, str]] = []
    ext_cids: list[str] = []

    def _run_dict(lex: dict[str, LexemeEntry], track_core: bool) -> dict[str, LexemeEntry]:
        out: dict[str, LexemeEntry] = {}
        for cid, entry in lex.items():
            entry_changed = False
            if entry.paradigm is not None:
                new_cells: list[ParadigmCell] = []
                for cell in entry.paradigm.cells:
                    uf, edges, changed = apply_rule_to_form(
                        cell.form,
                        rule,
                        grammar=grammar,
                        prosody_cfg=prosody_cfg,
                        tone_map=tone_map,
                        branch_id=branch_id,
                        event_id=f"{event_id}_{sanitize_id_fragment(cid)}_{sanitize_id_fragment(cell.cell_id)}",
                    )
                    if changed:
                        entry_changed = True
                        if track_core:
                            all_edges.extend(edges)
                            affected_forms.append(uf.form_id)
                            if cell.cell_id == entry.paradigm.citation_cell_id:
                                tr = _extract_form_rule_extension_triples(cid, rule, cell.form, uf, edges)
                                if tr:
                                    ext_triples.extend(tr)
                                    ext_cids.append(cid)
                    new_cells.append(cell.model_copy(update={"form": uf}))
                new_par = entry.paradigm.model_copy(update={"cells": tuple(new_cells)})
                cit_cell = next(c for c in new_par.cells if c.cell_id == new_par.citation_cell_id)
                new_cits = [cit_cell.form]
                for extra in entry.citation_forms[1:]:
                    uf, edges, changed = apply_rule_to_form(
                        extra,
                        rule,
                        grammar=grammar,
                        prosody_cfg=prosody_cfg,
                        tone_map=tone_map,
                        branch_id=branch_id,
                        event_id=f"{event_id}_{sanitize_id_fragment(extra.form_id)}",
                    )
                    if changed:
                        entry_changed = True
                        if track_core:
                            all_edges.extend(edges)
                            affected_forms.append(uf.form_id)
                    new_cits.append(uf)
                out[cid] = entry.model_copy(
                    update={"paradigm": new_par, "citation_forms": tuple(new_cits)}
                )
            else:
                new_cits = []
                for f_idx, cf in enumerate(entry.citation_forms):
                    uf, edges, changed = apply_rule_to_form(
                        cf,
                        rule,
                        grammar=grammar,
                        prosody_cfg=prosody_cfg,
                        tone_map=tone_map,
                        branch_id=branch_id,
                        event_id=f"{event_id}_{sanitize_id_fragment(cf.form_id)}",
                    )
                    if changed:
                        entry_changed = True
                        if track_core:
                            all_edges.extend(edges)
                            affected_forms.append(uf.form_id)
                            if f_idx == 0:
                                tr = _extract_form_rule_extension_triples(cid, rule, cf, uf, edges)
                                if tr:
                                    ext_triples.extend(tr)
                                    ext_cids.append(cid)
                    new_cits.append(uf)
                out[cid] = entry.model_copy(update={"citation_forms": tuple(new_cits)})
            if entry_changed and track_core:
                affected_concepts.append(cid)
        return out

    new_core = _run_dict(core, track_core=True)
    new_pool = _run_dict(pool, track_core=False)

    rule_truth = to_chronological_rule_truth(
        rule,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=time_from_root_ky,
        affected_form_count=len(affected_forms),
        caused_merger=caused_merger,
        caused_split=caused_split,
        inventory_segments=inventory_segments,
        syllable_grammar=grammar,
        tone_map=tone_map,
    )
    if rule.rule_id == "R_WEST_PALATALIZE":
        rule_truth = rule_truth.model_copy(
            update={
                "dsl_projection": "k > tʃ / _ $FRONT_VOWEL",
                "referenced_class_ids": ("FRONT_VOWEL",),
            }
        )
    event_kind = (
        "tonogenesis"
        if rule.operation in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET)
        else "sound_change"
    )
    event = SimulationEventTruth(
        event_id=event_id,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=time_from_root_ky,
        event_kind=event_kind,
        rule_id=rule.rule_id,
        affected_concept_ids=tuple(affected_concepts),
        affected_form_ids=tuple(affected_forms),
        details={
            "dsl_projection": rule_truth.dsl_projection,
            "affected_form_count": len(affected_forms),
        },
    )
    rule_ext = RuleExtensionRecord(
        branch_id=branch_id,
        rule_id=rule.rule_id,
        step_order=step_order,
        operation=rule.operation.value,
        affected_concept_ids=tuple(dict.fromkeys(ext_cids)),
        extension_triples=tuple(ext_triples),
        citation_affected_concept_ids=tuple(sorted(set(ext_cids))),
        citation_extension_triples=tuple(dict.fromkeys(ext_triples)),
    )
    return new_core, new_pool, rule_truth, event, tuple(all_edges), rule_ext


def _derive_inventory(
    core: Mapping[str, LexemeEntry],
    pool: Mapping[str, LexemeEntry],
    *,
    is_tonal: bool,
    tone_map: Mapping[str, str] | None = None,
    extra_segments: Sequence[str] = (),
) -> PhonemeInventory:
    """Derive a node's ``PhonemeInventory`` from its attested forms + optional extra segments."""
    forms: list[WordForm] = []
    for lex in (core, pool):
        for ent in lex.values():
            forms.extend(ent.citation_forms)
            if ent.paradigm is not None:
                forms.extend(c.form for c in ent.paradigm.cells)
    inv = PhonemeInventory.from_forms(
        forms,
        is_tonal=is_tonal,
        tone_categories=tuple(sorted(tone_map)) if (is_tonal and tone_map) else (),
        tone_realization_map=dict(tone_map) if (is_tonal and tone_map) else {},
    )
    if extra_segments:
        inv = inv.with_updated_segments(add=extra_segments)
    return inv


def _build_golden_rules() -> dict[str, ExecutableSoundRule]:
    """Define the curated, downstream-DSL-clean ``ExecutableSoundRule``s."""
    return {
        "palatalize": ExecutableSoundRule(
            rule_id="R_WEST_PALATALIZE",
            rule_family=RuleFamily.PALATALIZATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "dorsal": "+", "continuant": "-", "voice": "-", "high": "+"},
            target_symbols=("k",),
            explicit_mapping={"k": "tʃ"},
            right_context_predicate={"syllabic": "+", "back": "-", "low": "-"},
            description="Conditioned palatalization *k > tʃ / _ $FRONT_VOWEL",
        ),
        "uvular_merger": ExecutableSoundRule(
            rule_id="R_UVULAR_MERGER",
            rule_family=RuleFamily.MERGER_SPLIT,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "dorsal": "+", "continuant": "-", "voice": "-", "high": "-"},
            target_symbols=("q",),
            explicit_mapping={"q": "k"},
            description="Pan-clade unconditional uvular merger *q > k",
        ),
        "final_devoice_d": ExecutableSoundRule(
            rule_id="R_FINAL_DEVOICE_D",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "continuant": "-", "voice": "+"},
            target_symbols=("d",),
            explicit_mapping={"d": "t"},
            syllable_position="word_final",
            description="Word-final alveolar stop devoicing *d > t / _ #",
        ),
        "final_devoice_b": ExecutableSoundRule(
            rule_id="R_FINAL_DEVOICE_B",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "labial": "+", "continuant": "-", "voice": "+"},
            target_symbols=("b",),
            explicit_mapping={"b": "p"},
            syllable_position="word_final",
            description="Word-final bilabial stop devoicing *b > p / _ #",
        ),
        "east_lenition_p": ExecutableSoundRule(
            rule_id="R_EAST_LENITION_P",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "labial": "+", "continuant": "-", "voice": "-"},
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            syllable_position="intervocalic",
            description="Intervocalic bilabial stop lenition *p > b / $VOWEL _ $VOWEL",
        ),
        "east_lenition_t": ExecutableSoundRule(
            rule_id="R_EAST_LENITION_T",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "continuant": "-", "voice": "-"},
            target_symbols=("t",),
            explicit_mapping={"t": "d"},
            syllable_position="intervocalic",
            description="Intervocalic alveolar stop lenition *t > d / $VOWEL _ $VOWEL",
        ),
        "west_tonogenesis": ExecutableSoundRule(
            rule_id="R_WEST_TONOGENESIS",
            rule_family=RuleFamily.PROSODY_TONOGENESIS,
            operation=RuleOperation.TONOGENESIS_CODA,
            target_predicate=dict(STANDARD_NATURAL_CLASSES["LARYNGEAL"]),
            syllable_position="coda",
            description="Haudricourt coda-loss tonogenesis (*-ʔ > ⁵⁵, *-h > ²¹, smooth > ³³)",
        ),
    }


def _collect_citation_forms(lexicon: Mapping[str, LexemeEntry]) -> tuple[WordForm, ...]:
    forms: list[WordForm] = []
    for cid in sorted(lexicon):
        forms.extend(lexicon[cid].citation_forms)
    return tuple(forms)


def _collect_paradigms(lexicon: Mapping[str, LexemeEntry]) -> dict[str, InflectionalParadigm]:
    return {
        cid: ent.paradigm
        for cid, ent in sorted(lexicon.items())
        if ent.paradigm is not None
    }


def build_golden_fixture_bundle(
    *,
    family_id: str = "SYNTH_GOLDEN_001",
    emit_workbench_payload: bool = True,
    export_paradigms: bool = True,
    priors: BundledPriors | None = None,
) -> SimulationBundleData:
    """Build the curated 18-concept deterministic Golden Fixture ``SimulationBundleData``."""
    config = _build_golden_config(
        family_id=family_id,
        emit_workbench_payload=emit_workbench_payload,
        export_paradigms=export_paradigms,
    )
    resolved_priors = priors if priors is not None else load_bundled_priors(verify_sha256=True)
    seeds = SeedHierarchy(master_seed=config.seed)
    phylogeny = _build_golden_phylogeny()
    geography = simulate_geography(
        phylogeny,
        config.geography_rate,
        seeds,
        borrowing_config=config.borrowing,
    )
    grammar = SyllabificationGrammar()
    prosody_cfg = config.prosody_tone
    syllabify_fn = lambda form: syllabify_word(  # noqa: E731
        form, grammar=grammar, stress_system=prosody_cfg.stress_system
    )
    templates = _build_golden_paradigm_templates()
    rules = _build_golden_rules()

    rng_init = np.random.default_rng(GOLDEN_SEED)

    # ------------------------------------------------------------------
    # 1. Initialize N00 root lexicon (18 core + 54 co-evolving latent pool)
    # ------------------------------------------------------------------
    concept_profiles: dict[str, ConceptProfile] = {}
    concept_glosses: dict[str, str] = {}
    n00_core: dict[str, LexemeEntry] = {}

    for cid, gloss, pos, gamma, borrow_b, cluster_id, segs, etymon_id in _GOLDEN_CORE_SPECS:
        concept_profiles[cid] = ConceptProfile(
            concept_id=cid,
            is_latent=False,
            pos=pos,
            stability_gamma=gamma,
            borrowability_b=borrow_b,
            semantic_cluster_id=cluster_id,
        )
        concept_glosses[cid] = gloss

        if cid == "CONCEPT_009":
            stem = _build_compound_root_form(
                variety_id="N00", concept_id=cid, syllabify_fn=syllabify_fn
            )
            n00_core[cid] = LexemeEntry(
                concept_id=cid,
                pos=pos,
                is_latent=False,
                citation_forms=(stem,),
                paradigm=None,
            )
        else:
            stem = build_stem_word_form(
                form_id=f"F_N00_{cid}_stem",
                variety_id="N00",
                concept_id=cid,
                etymon_id=etymon_id,
                segments=segs,
                rng=rng_init,
                syllabify_fn=syllabify_fn,
            )
            # Give full 4-cell paradigms to CONCEPT_010, CONCEPT_011, CONCEPT_012 (nouns)
            # and CONCEPT_015, CONCEPT_016 (verbs) so paradigm evolution & Sturtevant tests shine.
            if cid in ("CONCEPT_010", "CONCEPT_011", "CONCEPT_012", "CONCEPT_015", "CONCEPT_016"):
                par = inflect_stem(
                    stem,
                    templates.for_pos(pos),
                    variety_id="N00",
                    concept_id=cid,
                    form_id_prefix=f"F_N00_{cid}",
                    available_vowels=_PROTO_VOWELS,
                    syllabify_fn=syllabify_fn,
                )
                cit_cell = next(c for c in par.cells if c.cell_id == par.citation_cell_id)
                n00_core[cid] = LexemeEntry(
                    concept_id=cid,
                    pos=pos,
                    is_latent=False,
                    citation_forms=(cit_cell.form,),
                    paradigm=par,
                )
            else:
                cit = stem.model_copy(update={"form_id": f"F_N00_{cid}"})
                n00_core[cid] = LexemeEntry(
                    concept_id=cid,
                    pos=pos,
                    is_latent=False,
                    citation_forms=(cit,),
                    paradigm=None,
                )

    # 3x latent pool (54 co-evolving items: POOL_0001..POOL_0054) with deterministic unique forms.
    # POOL_0001 (*nora, VERB) -> CONCEPT_015 shift on N01->L01
    # POOL_0002 (*tora, VERB) -> CONCEPT_016 parallel homoplasy on N01->L01 and N02->L03
    # POOL_0003 (*buʔ, NOUN)  -> CONCEPT_013 shift on N00->N02, then cryptic loan L03 -> L02
    n00_pool: dict[str, LexemeEntry] = {}
    special_pool_specs: dict[int, tuple[PartOfSpeech, int, tuple[str, ...]]] = {
        1: (PartOfSpeech.VERB, 8, ("n", "o", "r", "a")),
        2: (PartOfSpeech.VERB, 9, ("t", "o", "r", "a")),
        3: (PartOfSpeech.NOUN, 7, ("b", "u", "ʔ")),
    }
    used_pool_surfaces: set[tuple[str, ...]] = {
        spec[6] for spec in _GOLDEN_CORE_SPECS
    } | {v[2] for v in special_pool_specs.values()}
    safe_pool_onsets = ("m", "n", "l", "r", "s", "w", "j", "b", "d", "g")
    safe_pool_vowels = ("a", "o", "u", "e", "i")

    pool_gen_cursor = 0
    for idx in range(1, 55):
        pid = f"POOL_{idx:04d}"
        etymon_id = f"ETY_POOL_{idx:04d}"
        if idx in special_pool_specs:
            p_pos, p_cluster, p_segs = special_pool_specs[idx]
        else:
            p_pos = PartOfSpeech.NOUN if idx % 2 == 0 else PartOfSpeech.VERB
            p_cluster = 10 + (idx % 6)
            while True:
                c1 = safe_pool_onsets[pool_gen_cursor % len(safe_pool_onsets)]
                v1 = safe_pool_vowels[(pool_gen_cursor // len(safe_pool_onsets)) % len(safe_pool_vowels)]
                c2 = safe_pool_onsets[(pool_gen_cursor // 50 + idx) % len(safe_pool_onsets)]
                v2 = safe_pool_vowels[(pool_gen_cursor // 7 + idx) % len(safe_pool_vowels)]
                cand = (c1, v1, c2, v2)
                pool_gen_cursor += 1
                if cand not in used_pool_surfaces:
                    used_pool_surfaces.add(cand)
                    p_segs = cand
                    break

        concept_profiles[pid] = ConceptProfile(
            concept_id=pid,
            is_latent=True,
            pos=p_pos,
            stability_gamma=1.0,
            borrowability_b=0.25,
            semantic_cluster_id=p_cluster,
        )
        p_form = build_stem_word_form(
            form_id=f"F_N00_{pid}",
            variety_id="N00",
            concept_id=pid,
            etymon_id=etymon_id,
            segments=p_segs,
            rng=rng_init,
            syllabify_fn=syllabify_fn,
        )
        n00_pool[pid] = LexemeEntry(
            concept_id=pid,
            pos=p_pos,
            is_latent=True,
            citation_forms=(p_form,),
            paradigm=None,
        )

    n00_inventory = _derive_inventory(
        n00_core, n00_pool, is_tonal=False, extra_segments=_PROTO_CONSONANTS + _PROTO_VOWELS
    )

    all_rule_truths: list[ChronologicalRuleTruth] = []
    all_rule_extensions: list[RuleExtensionRecord] = []
    all_events: list[SimulationEventTruth] = []
    all_edges: list[DerivationEdge] = []
    executable_rules_by_branch: dict[str, list[ExecutableSoundRule]] = {
        e.branch_id: [] for e in phylogeny.edges
    }

    # ------------------------------------------------------------------
    # 2. Branch N00 -> N01 (West proto-clade, t: 0.0 -> 1.0 ky)
    #    - Step 0: R_WEST_PALATALIZE (*k > tʃ / _ $FRONT_VOWEL) [Edge Case 1]
    #    - Step 1: R_UVULAR_MERGER (*q > k, counterfeeding palatalization) [Edge Case 8]
    #    - Step 2: R_FINAL_DEVOICE_D (*d > t / _ #) [Edge Case 5a]
    #    - Step 3: R_FINAL_DEVOICE_B (*b > p / _ #) [Edge Case 5b]
    #    - Step 4: Clade peripheral suffix -ni on CONCEPT_007 (EdgeTag.AFFIX) [Edge Case 3]
    # ------------------------------------------------------------------
    n01_core = _clone_lexicon_for_variety(n00_core, "N01", syllabify_fn=syllabify_fn)
    n01_pool = _clone_lexicon_for_variety(n00_pool, "N01", syllabify_fn=syllabify_fn)

    for step_idx, (rule_key, t_ky, is_merger, is_split) in enumerate(
        (
            ("palatalize", 0.25, False, True),
            ("uvular_merger", 0.45, True, False),
            ("final_devoice_d", 0.65, True, False),
            ("final_devoice_b", 0.70, True, False),
        )
    ):
        rule = rules[rule_key]
        executable_rules_by_branch["N00->N01"].append(rule)
        n01_core, n01_pool, rtruth, evt, edges, rext = _apply_rule_to_lexicons(
            core=n01_core,
            pool=n01_pool,
            rule=rule,
            branch_id="N00->N01",
            step_order=step_idx,
            time_from_root_ky=t_ky,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            inventory_segments=n00_inventory.all_segments,
            caused_merger=is_merger,
            caused_split=is_split,
        )
        all_rule_truths.append(rtruth)
        all_rule_extensions.append(rext)
        all_events.append(evt)
        all_edges.extend(edges)

    aff_west = apply_clade_affixation(
        n01_core,
        concept_profiles,
        _PROTO_CONSONANTS,
        _PROTO_VOWELS,
        branch_id="N00->N01",
        step_order=4,
        time_from_root_ky=0.85,
        rng=np.random.default_rng(GOLDEN_SEED + 101),
        role=MorphRole.SUFFIX,
        affix_segments=("n", "i"),
        target_concept_ids=("CONCEPT_007",),
        syllabify_fn=syllabify_fn,
    )
    n01_core = dict(aff_west.lexemes)
    all_edges.extend(aff_west.edges)
    all_events.extend(aff_west.events)

    n01_inventory = _derive_inventory(n01_core, n01_pool, is_tonal=False)

    # ------------------------------------------------------------------
    # 3. Branch N00 -> N02 (East proto-clade, t: 0.0 -> 1.0 ky)
    #    - Step 0: R_UVULAR_MERGER (*q > k) [Edge Case 8: pan-clade merger with N01]
    #    - Step 1: R_FINAL_DEVOICE_D (*d > t / _ #) [Edge Case 5a]
    #    - Step 2: R_FINAL_DEVOICE_B (*b > p / _ #) [Edge Case 5b]
    #    - Step 3: Compound + > Ø boundary fusion on CONCEPT_009 (*ka+pata -> *kapata) [Edge Case 4]
    #    - Step 4: R_EAST_LENITION_P (*p > b / $VOWEL _ $VOWEL) [Edge Case 4]
    #    - Step 5: R_EAST_LENITION_T (*t > d / $VOWEL _ $VOWEL -> kabada) [Edge Case 4]
    #    - Step 6: Clade peripheral suffix -ru on CONCEPT_008 (EdgeTag.AFFIX) [Edge Case 3]
    #    - Step 7: Latent-pool replacement POOL_0003 (*buʔ) -> CONCEPT_013 [setup for Edge Case 6a]
    # ------------------------------------------------------------------
    n02_core = _clone_lexicon_for_variety(n00_core, "N02", syllabify_fn=syllabify_fn)
    n02_pool = _clone_lexicon_for_variety(n00_pool, "N02", syllabify_fn=syllabify_fn)

    for step_idx, (rule_key, t_ky, is_merger, is_split) in enumerate(
        (
            ("uvular_merger", 0.25, True, False),
            ("final_devoice_d", 0.40, True, False),
            ("final_devoice_b", 0.45, True, False),
        )
    ):
        rule = rules[rule_key]
        executable_rules_by_branch["N00->N02"].append(rule)
        n02_core, n02_pool, rtruth, evt, edges, rext = _apply_rule_to_lexicons(
            core=n02_core,
            pool=n02_pool,
            rule=rule,
            branch_id="N00->N02",
            step_order=step_idx,
            time_from_root_ky=t_ky,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            inventory_segments=n00_inventory.all_segments,
            caused_merger=is_merger,
            caused_split=is_split,
        )
        all_rule_truths.append(rtruth)
        all_rule_extensions.append(rext)
        all_events.append(evt)
        all_edges.extend(edges)

    fus_east = apply_boundary_fusion(
        n02_core,
        branch_id="N00->N02",
        step_order=3,
        time_from_root_ky=0.55,
        rng=np.random.default_rng(GOLDEN_SEED + 201),
        fusion_probability=1.0,
        boundary_symbol="+",
        target_concept_ids=("CONCEPT_009",),
        syllabify_fn=syllabify_fn,
    )
    n02_core = dict(fus_east.lexemes)
    all_edges.extend(fus_east.edges)
    all_events.extend(fus_east.events)

    for step_idx, (rule_key, t_ky) in ((4, ("east_lenition_p", 0.65)), (5, ("east_lenition_t", 0.70))):
        rule = rules[rule_key]
        executable_rules_by_branch["N00->N02"].append(rule)
        n02_core, n02_pool, rtruth, evt, edges, rext = _apply_rule_to_lexicons(
            core=n02_core,
            pool=n02_pool,
            rule=rule,
            branch_id="N00->N02",
            step_order=step_idx,
            time_from_root_ky=t_ky,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            inventory_segments=n00_inventory.all_segments,
            caused_merger=False,
            caused_split=True,
        )
        all_rule_truths.append(rtruth)
        all_rule_extensions.append(rext)
        all_events.append(evt)
        all_edges.extend(edges)

    aff_east = apply_clade_affixation(
        n02_core,
        concept_profiles,
        _PROTO_CONSONANTS,
        _PROTO_VOWELS,
        branch_id="N00->N02",
        step_order=6,
        time_from_root_ky=0.80,
        rng=np.random.default_rng(GOLDEN_SEED + 202),
        role=MorphRole.SUFFIX,
        affix_segments=("r", "u"),
        target_concept_ids=("CONCEPT_008",),
        syllabify_fn=syllabify_fn,
    )
    n02_core = dict(aff_east.lexemes)
    all_edges.extend(aff_east.edges)
    all_events.extend(aff_east.events)

    # Shift POOL_0003 (*buʔ) into CONCEPT_013 on N00->N02 so L03 carries a distinct East etymon.
    rep_n02_c13 = replace_single_concept(
        "CONCEPT_013",
        n02_core,
        {"POOL_0003": n02_pool["POOL_0003"]},
        concept_profiles,
        _PROTO_CONSONANTS,
        _PROTO_VOWELS,
        variety_id="N02",
        branch_id="N00->N02",
        step_order=7,
        time_from_root_ky=0.90,
        lexicon_config=config.lexicon.model_copy(update={"synonymy_rate": 0.0}),
        rng=np.random.default_rng(GOLDEN_SEED + 203),
        forced_mechanism="pool_shift",
        syllabify_fn=syllabify_fn,
    )
    n02_core = dict(rep_n02_c13.core_lexicon)
    n02_pool.pop("POOL_0003", None)
    all_edges.extend(rep_n02_c13.edges)
    all_events.extend(rep_n02_c13.events)

    n02_inventory = _derive_inventory(n02_core, n02_pool, is_tonal=False)

    # ------------------------------------------------------------------
    # 4. Terminal branches (t: 1.0 -> 2.5 ky) in chronological slices so
    #    contemporaneous borrowing between L02 and L03 is strictly causal!
    # ------------------------------------------------------------------
    l01_core = _clone_lexicon_for_variety(n01_core, "L01", syllabify_fn=syllabify_fn)
    l01_pool = _clone_lexicon_for_variety(n01_pool, "L01", syllabify_fn=syllabify_fn)

    l02_core = _clone_lexicon_for_variety(n01_core, "L02", syllabify_fn=syllabify_fn)
    l02_pool = _clone_lexicon_for_variety(n01_pool, "L02", syllabify_fn=syllabify_fn)
    l02_core_loan_free = _clone_lexicon_for_variety(n01_core, "L02", syllabify_fn=syllabify_fn)
    l02_pool_loan_free = _clone_lexicon_for_variety(n01_pool, "L02", syllabify_fn=syllabify_fn)

    l03_core = _clone_lexicon_for_variety(n02_core, "L03", syllabify_fn=syllabify_fn)
    l03_pool = _clone_lexicon_for_variety(n02_pool, "L03", syllabify_fn=syllabify_fn)

    l04_core = _clone_lexicon_for_variety(n02_core, "L04", syllabify_fn=syllabify_fn)
    l04_pool = _clone_lexicon_for_variety(n02_pool, "L04", syllabify_fn=syllabify_fn)

    cognate_overrides: dict[tuple[str, str], tuple[str, bool]] = {}
    loan_meta_by_concept_leaf: dict[tuple[str, str], LoanCognacyMetadata] = {}

    # --- Time slice t = 1.15 ky: Early pre-shift cryptic loan L03 -> L02 (CONCEPT_013) [Edge Case 6a] ---
    # age_frac = (2.5 - 1.15) / 2.5 = 0.54 >= 0.35 -> STRATIFIED lumped (ETY_POOL_0003)!
    # Happens BEFORE L02's tonogenesis at t = 1.80 ky, so *buʔ later becomes bu⁵⁵ in L02!
    l02_c13_entry, loan_early_meta, loan_early_edge, loan_early_evt = execute_borrowing_event(
        concept_id="CONCEPT_013",
        donor_form=l03_core["CONCEPT_013"].citation_forms[0],
        recipient_entry=l02_core["CONCEPT_013"],
        recipient_variety_id="L02",
        recipient_branch_id="N01->L02",
        donor_branch_id="N02->L03",
        donor_node_id="L03",
        recipient_consonants=n01_inventory.consonants,
        recipient_vowels=n01_inventory.vowels,
        t_loan_ky=1.15,
        total_depth_ky=phylogeny.total_depth_ky,
        step_order=0,
        borrowing_config=config.borrowing,
        recipient_paradigm_templates=None,
        syllabify_fn=syllabify_fn,
    )
    l02_core["CONCEPT_013"] = l02_c13_entry
    all_edges.append(loan_early_edge)
    all_events.append(loan_early_evt)
    loan_meta_by_concept_leaf[("L02", "CONCEPT_013")] = loan_early_meta

    # --- Time slice t = 1.40 ky: Latent-pool semantic shifts & homoplasy [Edge Case 7] ---
    # (7a) Single-branch pool shift: POOL_0001 (*nora) -> CONCEPT_015 on N01->L01
    rep_l01_c15 = replace_single_concept(
        "CONCEPT_015",
        l01_core,
        {"POOL_0001": l01_pool["POOL_0001"]},
        concept_profiles,
        n01_inventory.consonants,
        n01_inventory.vowels,
        variety_id="L01",
        branch_id="N01->L01",
        step_order=0,
        time_from_root_ky=1.40,
        lexicon_config=config.lexicon.model_copy(update={"synonymy_rate": 0.0}),
        rng=np.random.default_rng(GOLDEN_SEED + 301),
        paradigm_templates=templates,
        forced_mechanism="pool_shift",
        syllabify_fn=syllabify_fn,
    )
    l01_core = dict(rep_l01_c15.core_lexicon)
    l01_pool.pop("POOL_0001", None)
    all_edges.extend(rep_l01_c15.edges)
    all_events.extend(rep_l01_c15.events)

    # (7b) Parallel semantic shift homoplasy: POOL_0002 (*tora) -> CONCEPT_016 independently on N01->L01 & N02->L03!
    rep_l01_c16 = replace_single_concept(
        "CONCEPT_016",
        l01_core,
        {"POOL_0002": l01_pool["POOL_0002"]},
        concept_profiles,
        n01_inventory.consonants,
        n01_inventory.vowels,
        variety_id="L01",
        branch_id="N01->L01",
        step_order=1,
        time_from_root_ky=1.45,
        lexicon_config=config.lexicon.model_copy(update={"synonymy_rate": 0.0}),
        rng=np.random.default_rng(GOLDEN_SEED + 302),
        paradigm_templates=templates,
        forced_mechanism="pool_shift",
        syllabify_fn=syllabify_fn,
    )
    l01_core = dict(rep_l01_c16.core_lexicon)
    l01_pool.pop("POOL_0002", None)
    all_edges.extend(rep_l01_c16.edges)
    all_events.extend(rep_l01_c16.events)

    rep_l03_c16 = replace_single_concept(
        "CONCEPT_016",
        l03_core,
        {"POOL_0002": l03_pool["POOL_0002"]},
        concept_profiles,
        n02_inventory.consonants,
        n02_inventory.vowels,
        variety_id="L03",
        branch_id="N02->L03",
        step_order=0,
        time_from_root_ky=1.50,
        lexicon_config=config.lexicon.model_copy(update={"synonymy_rate": 0.0}),
        rng=np.random.default_rng(GOLDEN_SEED + 303),
        paradigm_templates=templates,
        forced_mechanism="pool_shift",
        syllabify_fn=syllabify_fn,
    )
    l03_core = dict(rep_l03_c16.core_lexicon)
    l03_pool.pop("POOL_0002", None)
    all_edges.extend(rep_l03_c16.edges)
    all_events.extend(rep_l03_c16.events)

    # --- Time slice t = 1.80 ky: West Haudricourt coda-loss tonogenesis on N01->L01 & N01->L02 [Edge Case 2] ---
    # *paʔ > pa⁵⁵, *pah > pa²¹, *pa > pa³³ (and L02's early cryptic loan *buʔ > bu⁵⁵!)
    tono_rule = rules["west_tonogenesis"]
    for branch_id, leaf_core_ref, leaf_pool_ref, step_num in (
        ("N01->L01", l01_core, l01_pool, 2),
        ("N01->L02", l02_core, l02_pool, 1),
    ):
        executable_rules_by_branch[branch_id].append(tono_rule)
        new_c, new_p, rtruth, evt, edges, rext = _apply_rule_to_lexicons(
            core=leaf_core_ref,
            pool=leaf_pool_ref,
            rule=tono_rule,
            branch_id=branch_id,
            step_order=step_num,
            time_from_root_ky=1.80,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            tone_map=dict(GOLDEN_WEST_TONE_MAP),
            inventory_segments=n01_inventory.all_segments,
            caused_merger=False,
            caused_split=True,
        )
        if branch_id == "N01->L01":
            l01_core, l01_pool = new_c, new_p
        else:
            l02_core, l02_pool = new_c, new_p
        all_rule_truths.append(rtruth)
        all_rule_extensions.append(rext)
        all_events.append(evt)
        all_edges.extend(edges)

    # Also apply tonogenesis to the loan-free shadow copy of L02 for exact loan ablation.
    l02_core_loan_free, l02_pool_loan_free, _, _, _, _ = _apply_rule_to_lexicons(
        core=l02_core_loan_free,
        pool=l02_pool_loan_free,
        rule=tono_rule,
        branch_id="N01->L02",
        step_order=1,
        time_from_root_ky=1.80,
        grammar=grammar,
        prosody_cfg=prosody_cfg,
        tone_map=dict(GOLDEN_WEST_TONE_MAP),
        inventory_segments=n01_inventory.all_segments,
    )

    # --- Time slice t = 2.00 ky: Paradigm leveling (L04) & citation-cell shift (L03) [Edge Cases 5b, 5c] ---
    # (5b) Analogical leveling on N02->L04: low-stability CONCEPT_011 (*nab -> nap / nap-a) levels,
    # while high-stability CONCEPT_010 (*rad -> rat / rad-a, gamma=0.20) resists!
    lvl_l04 = apply_analogical_leveling(
        {"CONCEPT_011": l04_core["CONCEPT_011"]},
        concept_profiles,
        branch_id="N02->L04",
        step_order=0,
        time_from_root_ky=2.00,
        rng=np.random.default_rng(GOLDEN_SEED + 401),
        leveling_probability=1.0,
        strategy="citation",
        include_compound_leveling=False,
        syllabify_fn=syllabify_fn,
    )
    l04_core["CONCEPT_011"] = lvl_l04.lexemes["CONCEPT_011"]
    all_edges.extend(lvl_l04.edges)
    all_events.extend(lvl_l04.events)

    # (5c) Romance-style citation-cell shift on N02->L03: CONCEPT_012 shifts nom_sg -> acc_sg
    cshift_l03 = apply_citation_cell_shift(
        {"CONCEPT_012": l03_core["CONCEPT_012"]},
        branch_id="N02->L03",
        step_order=1,
        time_from_root_ky=2.05,
        rng=np.random.default_rng(GOLDEN_SEED + 402),
        target_pos=PartOfSpeech.NOUN,
        target_cell_id="acc_sg",
        subset_fraction=1.0,
        syllabify_fn=syllabify_fn,
    )
    l03_core["CONCEPT_012"] = cshift_l03.lexemes["CONCEPT_012"]
    all_edges.extend(cshift_l03.edges)
    all_events.extend(cshift_l03.events)

    # Snapshot loan-free L03 before late transparent borrowing.
    l03_core_loan_free = dict(l03_core)

    # --- Time slice t = 2.30 ky: Late post-shift transparent loan L02 -> L03 (CONCEPT_014) [Edge Case 6b] ---
    # age_frac = (2.5 - 2.30) / 2.5 = 0.08 < 0.35 -> STRATIFIED separated (ETY_LOAN_...)!
    l03_c14_entry, loan_late_meta, loan_late_edge, loan_late_evt = execute_borrowing_event(
        concept_id="CONCEPT_014",
        donor_form=l02_core["CONCEPT_014"].citation_forms[0],
        recipient_entry=l03_core["CONCEPT_014"],
        recipient_variety_id="L03",
        recipient_branch_id="N02->L03",
        donor_branch_id="N01->L02",
        donor_node_id="L02",
        recipient_consonants=n02_inventory.consonants,
        recipient_vowels=n02_inventory.vowels,
        t_loan_ky=2.30,
        total_depth_ky=phylogeny.total_depth_ky,
        step_order=2,
        borrowing_config=config.borrowing,
        recipient_paradigm_templates=None,
        syllabify_fn=syllabify_fn,
    )
    l03_core["CONCEPT_014"] = l03_c14_entry
    all_edges.append(loan_late_edge)
    all_events.append(loan_late_evt)
    loan_meta_by_concept_leaf[("L03", "CONCEPT_014")] = loan_late_meta

    # Snapshot noise-free leaf forms BEFORE applying Edge Case 9 micro-noise on L04 CONCEPT_018.
    noise_free_leaf_forms = (
        _collect_citation_forms(l01_core)
        + _collect_citation_forms(l02_core)
        + _collect_citation_forms(l03_core)
        + _collect_citation_forms(l04_core)
    )

    # --- Time slice t = 2.50 ky: light_default leaf transcription micro-noise on L04 CONCEPT_018 [Edge Case 9] ---
    noise_cfg_trigger = NoiseConfig(
        level=NoiseLevel.LIGHT_DEFAULT,
        leaf_word_noise_rate=0.5,
        lexical_diffusion_exception_rate=0.0,
        transcription_slip_rate=0.5,
        cognate_lumping_error_rate=0.0,
    )
    noise_rng = np.random.default_rng(GOLDEN_SEED + 501)
    while True:
        noise_res = apply_leaf_transcription_noise(
            {"CONCEPT_018": l04_core["CONCEPT_018"]},
            noise_cfg_trigger,
            branch_id="N02->L04",
            step_order=1,
            time_from_root_ky=2.50,
            rng=noise_rng,
            inventory=n02_inventory.all_segments,
            syllabify_fn=syllabify_fn,
        )
        if noise_res.affected_concept_ids:
            break
    l04_core["CONCEPT_018"] = noise_res.lexemes["CONCEPT_018"]
    all_edges.extend(noise_res.edges)
    all_events.extend(noise_res.events)

    # Register final cognate overrides for the two stratified loans.
    for (leaf_id, cid), meta in loan_meta_by_concept_leaf.items():
        leaf_dict = l02_core if leaf_id == "L02" else l03_core
        loan_form = leaf_dict[cid].citation_forms[0]
        root_morph = next(
            (m for m in loan_form.morphs if m.role is MorphRole.ROOT),
            loan_form.morphs[0],
        )
        cognate_overrides[(loan_form.form_id, root_morph.morph_id)] = (
            meta.exported_cognateset_id,
            meta.doubt,
        )

    # ------------------------------------------------------------------
    # 5. Assemble per-node inventories, forms, paradigms, truth files & oracle
    # ------------------------------------------------------------------
    l01_inventory = _derive_inventory(l01_core, l01_pool, is_tonal=True, tone_map=GOLDEN_WEST_TONE_MAP)
    l02_inventory = _derive_inventory(l02_core, l02_pool, is_tonal=True, tone_map=GOLDEN_WEST_TONE_MAP)
    l03_inventory = _derive_inventory(l03_core, l03_pool, is_tonal=False)
    l04_inventory = _derive_inventory(l04_core, l04_pool, is_tonal=False)

    node_inventories: dict[str, PhonemeInventory] = {
        "N00": n00_inventory,
        "N01": n01_inventory,
        "N02": n02_inventory,
        "L01": l01_inventory,
        "L02": l02_inventory,
        "L03": l03_inventory,
        "L04": l04_inventory,
    }

    node_core_map: dict[str, dict[str, LexemeEntry]] = {
        "N00": n00_core,
        "N01": n01_core,
        "N02": n02_core,
        "L01": l01_core,
        "L02": l02_core,
        "L03": l03_core,
        "L04": l04_core,
    }

    node_forms_by_node: dict[str, dict[str, tuple[WordForm, ...]]] = {
        nid: {cid: ent.citation_forms for cid, ent in sorted(lex.items())}
        for nid, lex in node_core_map.items()
    }
    node_paradigms_by_node: dict[str, dict[str, InflectionalParadigm]] = {
        nid: _collect_paradigms(lex) for nid, lex in node_core_map.items()
    }

    leaf_forms = (
        _collect_citation_forms(l01_core)
        + _collect_citation_forms(l02_core)
        + _collect_citation_forms(l03_core)
        + _collect_citation_forms(l04_core)
    )
    loan_free_leaf_forms = (
        _collect_citation_forms(l01_core)
        + _collect_citation_forms(l02_core_loan_free)
        + _collect_citation_forms(l03_core_loan_free)
        + _collect_citation_forms(l04_core)
    )
    leaf_paradigms = tuple(
        par
        for lid in phylogeny.leaf_ids
        for par in node_paradigms_by_node[lid].values()
    )
    all_paradigms = tuple(
        par
        for nid in ("N00", "N01", "N02", "L01", "L02", "L03", "L04")
        for par in node_paradigms_by_node[nid].values()
    )

    proto_forms: list[ProtoFormTruth] = []
    for nid in phylogeny.internal_node_ids:
        for cid in sorted(node_core_map[nid]):
            for form in node_core_map[nid][cid].citation_forms:
                proto_forms.append(build_proto_form_truth(form))

    proto_lexicons = ProtoLexiconTruthFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        root_node_id=phylogeny.root_id,
        newick=phylogeny.to_newick(),
        node_geographies=geography.to_geography_truth(),
        proto_forms=tuple(proto_forms),
        node_inventories={nid: inv.all_segments for nid, inv in node_inventories.items()},
        node_tone_realizations={
            nid: dict(inv.tone_realization_map)
            for nid, inv in node_inventories.items()
            if inv.tone_realization_map
        },
        node_attested_tone_categories={
            nid: collect_attested_tone_categories(
                node_core_map[nid],
                inv.tone_realization_map,
            )
            for nid, inv in node_inventories.items()
            if inv.tone_realization_map
        },
        node_tone_regimes={
            nid: inv.tone_regime
            for nid, inv in node_inventories.items()
        },
        node_tone_domains={
            nid: inv.tone_domain
            for nid, inv in node_inventories.items()
        },
        node_tone_constraint_configs={
            nid: build_tone_constraint_config(inv, config.prosody_tone)
            for nid, inv in sorted(node_inventories.items())
        },
    )
    branch_rules = BranchRulesTruthFile(
        family_id=config.family_id,
        rules=tuple(all_rule_truths),
    )
    rule_extensions = RuleExtensionsTruthFile(
        family_id=config.family_id,
        dataset_id=config.family_id,
        rule_extensions=tuple(all_rule_extensions),
    )
    events_truth = EventsTruthFile(
        family_id=config.family_id,
        events=tuple(all_events),
    )
    derivation_traces = DerivationTracesTruthFile(
        family_id=config.family_id,
        edges=tuple(all_edges),
    )
    paradigm_truth = ParadigmTableTruth(
        family_id=config.family_id,
        morphology_profile=config.morphology.profile,
        paradigms=all_paradigms,
    )

    exec_rules_frozen: dict[str, tuple[ExecutableSoundRule, ...]] = {
        bid: tuple(rlist) for bid, rlist in executable_rules_by_branch.items()
    }
    all_exec_rules = [r for rlist in exec_rules_frozen.values() for r in rlist]
    phoneme_classes = compile_phoneme_classes_file(
        config.family_id,
        tuple(all_exec_rules) + tuple(all_rule_truths),
        list(node_inventories.values()),
    )
    # R_WEST_PALATALIZE conditions on non-low front vowels (+syllabic, -back, -low -> {'e', 'i'}),
    # excluding low vowel 'a' (*kanu stays kanu). Align $FRONT_VOWEL in golden fixture accordingly.
    front_vowel_def = PhonemeClassDefinition(
        class_id="FRONT_VOWEL",
        features=("+syllabic", "-back", "-low"),
        members=("e", "i"),
        scope_node_ids=(),
        description="Family-wide non-low front vowels $FRONT_VOWEL",
    )
    refined_classes = tuple(
        sorted(
            (
                *(c for c in phoneme_classes.classes if c.class_id != "FRONT_VOWEL"),
                front_vowel_def,
            ),
            key=lambda c: c.class_id,
        )
    )
    phoneme_classes = PhonemeClassFile(
        family_id=phoneme_classes.family_id,
        classes=refined_classes,
        phonemes=phoneme_classes.phonemes,
    )

    oracle_file, updated_proto_lexicons = compute_identifiability_oracle(
        config=config,
        phylogeny=phylogeny,
        leaf_forms=leaf_forms,
        proto_lexicons=proto_lexicons,
        branch_rules=branch_rules,
        events=events_truth,
        paradigms=paradigm_truth,
        executable_rules_by_branch=exec_rules_frozen,
        node_inventories=node_inventories,
        cognate_overrides=cognate_overrides,
        noise_free_leaf_forms=noise_free_leaf_forms,
        loan_free_leaf_forms=loan_free_leaf_forms,
        priors=resolved_priors,
    )

    return SimulationBundleData(
        config=config,
        phylogeny=phylogeny,
        geography=geography,
        concept_glosses=concept_glosses,
        leaf_forms=leaf_forms,
        leaf_paradigms=leaf_paradigms,
        cognate_overrides=cognate_overrides,
        proto_lexicons=updated_proto_lexicons,
        branch_rules=branch_rules,
        events=events_truth,
        derivation_traces=derivation_traces,
        paradigms=paradigm_truth,
        phoneme_classes=phoneme_classes,
        oracle=oracle_file,
        executable_rules_by_branch=exec_rules_frozen,
        node_forms_by_node=node_forms_by_node,
        node_paradigms_by_node=node_paradigms_by_node,
        node_inventories=node_inventories,
        rule_extensions=rule_extensions,
    )


def write_golden_fixture(
    output_dir: Path | str,
    *,
    family_id: str = "SYNTH_GOLDEN_001",
    emit_workbench_payload: bool = True,
    export_paradigms: bool = True,
    compact_ci: bool = False,
    blind_leaf_bundle: bool = False,
    include_leaf_phoneme_classes: bool = True,
    priors: BundledPriors | None = None,
) -> ExportedBundleResult:
    """Generate and export the curated deterministic Golden Fixture to ``<output_dir>/<family_id>``.

    When ``compact_ci=True``, keeps all 18 concepts, 3 internal nodes, 4 leaves, CLDF
    (with ``export_paradigms=False``), trees, manifest, phoneme classes, core truth files
    (preserving all 9 ``(regime, view)`` entries in ``proto_lexicons.json`` while using minimal
    empty ``derivation_traces.json`` and ``paradigms.json``), summary-only oracle
    (``records=()``), and workbench payload, serialized with compact JSON and
    ``export_schemas=False`` (< 360 KB) for lightweight CI vendoring while still passing
    ``validate_bundle`` 100%.
    """
    use_export_paradigms = False if compact_ci else bool(export_paradigms)
    bundle = build_golden_fixture_bundle(
        family_id=family_id,
        emit_workbench_payload=(False if blind_leaf_bundle else emit_workbench_payload),
        export_paradigms=use_export_paradigms,
        priors=priors,
    )
    if compact_ci:
        compact_oracle = (
            bundle.oracle.model_copy(update={"records": ()})
            if bundle.oracle is not None
            else None
        )
        compact_events = EventsTruthFile(
            family_id=bundle.config.family_id,
            events=tuple(
                ev.model_copy(update={"affected_form_ids": ()})
                for ev in bundle.events.events
            ),
        )
        compact_rules = BranchRulesTruthFile(
            family_id=bundle.config.family_id,
            rules=tuple(
                r.model_copy(update={"description": None})
                for r in bundle.branch_rules.rules
            ),
        )
        bundle = replace(
            bundle,
            oracle=compact_oracle,
            branch_rules=compact_rules,
            events=compact_events,
            derivation_traces=DerivationTracesTruthFile(
                family_id=bundle.config.family_id,
                edges=(),
            ),
            paradigms=ParadigmTableTruth(
                family_id=bundle.config.family_id,
                morphology_profile=bundle.config.morphology.profile,
                paradigms=(),
            ),
            rule_extensions=RuleExtensionsTruthFile(
                family_id=bundle.config.family_id,
                dataset_id=bundle.config.family_id,
                rule_extensions=(),
            ),
        )
    return export_simulation_bundle(
        bundle,
        output_dir,
        emit_workbench_payload=(False if blind_leaf_bundle else emit_workbench_payload),
        export_paradigms=use_export_paradigms,
        expose_loans_in_cldf=False,
        debug_glosses=False,
        export_schemas=not compact_ci,
        compact_json=compact_ci,
        blind_leaf_bundle=blind_leaf_bundle,
        include_leaf_phoneme_classes=include_leaf_phoneme_classes,
    )


__all__ = [
    "GOLDEN_SEED",
    "GOLDEN_WEST_TONE_MAP",
    "build_golden_fixture_bundle",
    "write_golden_fixture",
]
