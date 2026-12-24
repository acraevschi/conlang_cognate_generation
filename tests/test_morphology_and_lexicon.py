"""Comprehensive unit tests for morphology/ and lexicon/ (Wave C1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from conlang_cognate_generation.lexicon import (
    EXTERNAL_SUBSTRATE_NODE_ID,
    ConceptProfile,
    apply_leaf_transcription_noise,
    apply_sporadic_branch_mutation,
    assign_loan_cognacy_metadata,
    build_stem_word_form,
    compute_effective_shift_probabilities,
    execute_borrowing_event,
    initialize_proto_lexicon,
    nativize_segment,
    perturb_chao_tone_slip,
    replace_single_concept,
    sample_branch_borrowing_baseline,
    sample_miller_nicely_confusion,
    should_skip_rule_diffusion,
    simulate_time_slice_borrowing,
    trigger_lexical_replacement,
)
from conlang_cognate_generation.lexicon.borrowing import (
    repair_borrowed_stem_phonotactics,
)
from conlang_cognate_generation.morphology import (
    apply_analogical_leveling,
    apply_boundary_fusion,
    apply_citation_cell_shift,
    apply_clade_affixation,
    apply_reduplication,
    build_paradigm_templates,
    initialize_paradigms,
    leveling_resistance_multiplier,
)
from conlang_cognate_generation.morphology.paradigms import (
    adapt_paradigm_templates_to_inventory,
)
from conlang_cognate_generation.phonology.features import (
    feature_distance,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_valid_bipa_token,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    GeographyRateConfig,
    LexiconConfig,
    MorphologyConfig,
    NoiseConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivedSyllable,
    EdgeTag,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)
from conlang_cognate_generation.tree.geography import simulate_geography
from conlang_cognate_generation.tree.phylo import simulate_phylogeny

SAMPLE_CONSONANTS = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "h", "l", "r", "w", "j")
SAMPLE_VOWELS = ("a", "e", "i", "o", "u")


def _dummy_syllabify(form: WordForm) -> WordForm:
    """Minimal deterministic syllabifier callback for verifying syllabify_fn plumbing."""
    vowel_idxs = [
        idx for idx, s in enumerate(form.slots) if get_feature_vector(s.symbol)["syllabic"] == "+"
    ]
    if not vowel_idxs:
        return form
    tone_by_slot = {
        t.docked_nucleus_slot_id: t.tone_id
        for t in form.tones
        if t.docked_nucleus_slot_id is not None
    }
    syls: list[DerivedSyllable] = []
    prev_end = 0
    for s_idx, v_idx in enumerate(vowel_idxs):
        onset_ids = tuple(s.slot_id for s in form.slots[prev_end:v_idx])
        nuc_id = form.slots[v_idx].slot_id
        if s_idx == len(vowel_idxs) - 1:
            coda_ids = tuple(s.slot_id for s in form.slots[v_idx + 1 :])
            prev_end = len(form.slots)
        else:
            coda_ids = ()
            prev_end = v_idx + 1
        syls.append(
            DerivedSyllable(
                syllable_index=s_idx,
                onset_slot_ids=onset_ids,
                nucleus_slot_ids=(nuc_id,),
                coda_slot_ids=coda_ids,
                stressed=(s_idx == 0),
                tone_id=tone_by_slot.get(nuc_id),
                heavy=bool(coda_ids),
            )
        )
    return form.model_copy(update={"syllables": tuple(syls)})


# ---------------------------------------------------------------------------
# 1. Root Proto-Lexicon & 3x Latent Pool Non-Homophony
# ---------------------------------------------------------------------------


def test_proto_lexicon_3x_pool_strict_non_homophony_and_blind_glosses() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=100, latent_pool_multiplier=3, debug_glosses=False),
    )
    rng = SeedHierarchy(cfg.seed).generator("proto_lexicon")

    init = initialize_proto_lexicon(
        cfg,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        rng,
        syllabify_fn=_dummy_syllabify,
    )

    assert len(init.core_concepts) == 100
    assert len(init.pool_concepts) == 300
    assert len(init.core_lexicon) == 100
    assert len(init.latent_pool) == 300
    assert init.debug_glosses == {}  # Blind mode leaks zero glosses!

    assert "CONCEPT_001" in init.core_lexicon
    assert "CONCEPT_100" in init.core_lexicon
    assert "POOL_0001" in init.latent_pool
    assert "POOL_0300" in init.latent_pool

    # Strict surface non-homophony across all 400 core + pool roots at t=0.
    surfaces = [ent.citation_forms[0].serialize_tokens() for ent in init.all_lexemes().values()]
    assert len(surfaces) == 400
    assert len(set(surfaces)) == 400

    # Verify syllabify_fn callback ran and every token is canonical valid BIPA.
    for ent in init.all_lexemes().values():
        f = ent.citation_forms[0]
        assert len(f.syllables) >= 1
        for tok in f.serialize_tokens():
            assert is_valid_bipa_token(tok)

    # Determinism under CRN.
    rng_repeat = SeedHierarchy(cfg.seed).generator("proto_lexicon")
    init_repeat = initialize_proto_lexicon(
        cfg,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        rng_repeat,
        syllabify_fn=_dummy_syllabify,
    )
    assert [
        init.core_lexicon[k].citation_forms[0].serialize_tokens() for k in sorted(init.core_lexicon)
    ] == [
        init_repeat.core_lexicon[k].citation_forms[0].serialize_tokens()
        for k in sorted(init_repeat.core_lexicon)
    ]


def test_proto_lexicon_debug_glosses_and_initial_tonal() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=25, latent_pool_multiplier=3, debug_glosses=True),
        prosody_tone=ProsodyToneConfig(initial_tonal=True, initial_tone_count=4, max_targets_per_tbu=2),
    )
    rng = SeedHierarchy(77).generator("proto_lexicon")
    init = initialize_proto_lexicon(
        cfg,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        rng,
        syllabify_fn=_dummy_syllabify,
    )

    assert len(init.debug_glosses) == 100
    assert len(init.tone_realization_map) == 4
    assert all(is_chao_tone_token(chao) for chao in init.tone_realization_map.values())

    for ent in init.all_lexemes().values():
        form = ent.citation_forms[0]
        vowel_count = sum(1 for s in form.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
        assert len(form.tones) == vowel_count
        tokens = form.serialize_tokens()
        assert any(is_chao_tone_token(t) for t in tokens)
        # Morpheme slices cover every non-boundary token including standalone Chao tones.
        slices = form.compute_morpheme_slices()
        covered = sum(end - start + 1 for _, start, end, _ in slices)
        assert covered == len(tokens)


# ---------------------------------------------------------------------------
# 2. Isolating vs. Agglutinative vs. Fusional Inflectional Paradigms
# ---------------------------------------------------------------------------


def test_isolating_vs_agglutinative_vs_fusional_paradigms() -> None:
    priors = load_bundled_priors()

    # 1. ISOLATING: 1 bare citation cell, zero affixes/boundaries.
    cfg_iso = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=1),
    )
    init_iso = initialize_proto_lexicon(
        cfg_iso, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(1).generator("proto_lexicon")
    )
    core_iso, _, tmpl_iso = initialize_paradigms(
        init_iso,
        cfg_iso.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(1).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    assert tmpl_iso.profile is MorphologyProfile.ISOLATING
    for ent in core_iso.values():
        assert ent.paradigm is not None
        assert len(ent.paradigm.cells) == 1
        assert ent.paradigm.citation_cell_id == "citation"
        assert ent.citation_forms[0].boundaries == ()
        assert len(ent.citation_forms[0].morphs) == 1

    # 2. AGGLUTINATIVE: 4-6 noun/verb cells with consistent - bounded affix etymon_ids.
    cfg_agg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=5,
            verb_paradigm_cells=6,
        ),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=1),
    )
    init_agg = initialize_proto_lexicon(
        cfg_agg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(2).generator("proto_lexicon")
    )
    core_agg, _, _ = initialize_paradigms(
        init_agg,
        cfg_agg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(2).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    nouns = [e for e in core_agg.values() if e.pos is PartOfSpeech.NOUN]
    verbs = [e for e in core_agg.values() if e.pos is PartOfSpeech.VERB]
    assert len(nouns) >= 2 and len(verbs) >= 2

    acc_etymons = set()
    for n_ent in nouns:
        assert n_ent.paradigm is not None
        assert len(n_ent.paradigm.cells) == 5
        assert n_ent.paradigm.citation_cell_id == "nom_sg"
        acc_cell = next(c for c in n_ent.paradigm.cells if c.cell_id == "acc_sg")
        assert any(b.symbol == "-" for b in acc_cell.form.boundaries)
        affix_m = next(m for m in acc_cell.form.morphs if m.role in (MorphRole.SUFFIX, MorphRole.PREFIX))
        acc_etymons.add(affix_m.etymon_id)
    # Consistent affix etymon_id across every noun in the paradigm class!
    assert len(acc_etymons) == 1

    for v_ent in verbs:
        assert v_ent.paradigm is not None
        assert len(v_ent.paradigm.cells) == 6
        assert v_ent.paradigm.citation_cell_id == "prs_3sg"

    # 3. FUSIONAL: 6 noun/verb cells with short -V/-VC/-C endings and metaphony/early fusion.
    cfg_fus = SimulationConfig.from_preset(
        PresetName.FUSIONAL_PARADIGMATIC,
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=1),
    )
    init_fus = initialize_proto_lexicon(
        cfg_fus, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(3).generator("proto_lexicon")
    )
    core_fus, _, tmpl_fus = initialize_paradigms(
        init_fus,
        cfg_fus.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(3).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    noun_tmpl = tmpl_fus.for_pos(PartOfSpeech.NOUN)
    assert len(noun_tmpl.cells) == 6
    assert all(1 <= len(c.segments) <= 2 for c in noun_tmpl.cells)
    # Every fusional cell form validates and has complete disjoint morpheme slices.
    for ent in core_fus.values():
        assert ent.paradigm is not None
        for cell in ent.paradigm.cells:
            slices = cell.form.compute_morpheme_slices()
            non_bound = [t for t in cell.form.serialize_tokens() if not is_boundary_token(t)]
            assert sum(len(toks) for _, _, _, toks in slices) == len(non_bound)


# ---------------------------------------------------------------------------
# 3. Sturtevant's Paradox: Analogical Leveling & Citation-Cell Shift
# ---------------------------------------------------------------------------


def _induce_oblique_stem_allomorphy(entry: LexemeEntry, mutated_vowel: str = "e") -> LexemeEntry:
    """Simulate a conditioned sound change mutating the stem vowel in oblique cells only."""
    assert entry.paradigm is not None
    new_cells = []
    for cell in entry.paradigm.cells:
        if cell.cell_id == entry.paradigm.citation_cell_id:
            new_cells.append(cell)
            continue
        root_mid = next(m.morph_id for m in cell.form.morphs if m.role is MorphRole.ROOT)
        new_slots = list(cell.form.slots)
        for idx, s in enumerate(new_slots):
            if s.morph_id == root_mid and get_feature_vector(s.symbol)["syllabic"] == "+":
                alt = mutated_vowel if s.symbol != mutated_vowel else "i"
                new_slots[idx] = s.model_copy(update={"symbol": alt})
                break
        new_cells.append(
            cell.model_copy(update={"form": cell.form.model_copy(update={"slots": tuple(new_slots), "syllables": ()})})
        )
    new_par = entry.paradigm.model_copy(update={"cells": tuple(new_cells)})
    return entry.model_copy(update={"paradigm": new_par})


def test_analogical_leveling_and_high_stability_relic_resistance() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(11).generator("proto_lexicon")
    )
    core, _, _ = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(11).generator("morphology"),
        priors=priors,
    )

    # Induce stem allomorphy on every multi-cell noun/verb.
    divergent_lex = {
        cid: (_induce_oblique_stem_allomorphy(ent) if ent.paradigm and len(ent.paradigm.cells) >= 2 else ent)
        for cid, ent in core.items()
    }
    profiles = init.concept_profiles_by_id()

    # Deterministic full leveling restores uniform citation stem across all cells.
    res = apply_analogical_leveling(
        divergent_lex,
        profiles,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(123),
        leveling_probability=10.0,  # Forces leveling even after resistance scaling
        strategy="citation",
        syllabify_fn=_dummy_syllabify,
    )
    assert len(res.affected_concept_ids) >= 20
    assert len(res.edges) > 0
    assert all(e.tag is EdgeTag.ANALOGY for e in res.edges)
    assert len(res.events) == 1
    assert res.events[0].event_kind == "morphology"
    assert res.events[0].details["operation"] == "analogical_leveling"

    for cid in res.affected_concept_ids:
        par = res.lexemes[cid].paradigm
        assert par is not None
        stems = set()
        for cell in par.cells:
            rmid = next(m.morph_id for m in cell.form.morphs if m.role is MorphRole.ROOT)
            stems.add(tuple(s.symbol for s in cell.form.slots if s.morph_id == rmid))
        assert len(stems) == 1  # All oblique cells leveled back to citation stem!

    # Monte Carlo test: high-stability relics (gamma < 0.4) resist leveling much more than unstable items!
    assert leveling_resistance_multiplier(0.20) <= 0.15
    assert leveling_resistance_multiplier(1.40) == 1.0

    multi_cids = [cid for cid, ent in divergent_lex.items() if ent.paradigm and len(ent.paradigm.cells) >= 2]
    half = len(multi_cids) // 2
    relic_cids = set(multi_cids[:half])
    unstable_cids = set(multi_cids[half:])

    biased_profiles = dict(profiles)
    for cid in relic_cids:
        biased_profiles[cid] = profiles[cid].model_copy(update={"stability_gamma": 0.25})
    for cid in unstable_cids:
        biased_profiles[cid] = profiles[cid].model_copy(update={"stability_gamma": 1.40})

    relic_leveled = 0
    unstable_leveled = 0
    trials = 60
    rng_mc = np.random.default_rng(999)
    for t_idx in range(trials):
        r_mc = apply_analogical_leveling(
            divergent_lex,
            biased_profiles,
            branch_id="N00->N01",
            step_order=t_idx,
            time_from_root_ky=1.0,
            rng=rng_mc,
            leveling_probability=0.65,
            strategy="citation",
        )
        aff = set(r_mc.affected_concept_ids)
        relic_leveled += len(aff & relic_cids)
        unstable_leveled += len(aff & unstable_cids)

    relic_rate = relic_leveled / (trials * len(relic_cids))
    unstable_rate = unstable_leveled / (trials * len(unstable_cids))
    assert relic_rate < 0.15
    assert unstable_rate > 0.50
    assert unstable_rate > 4.0 * relic_rate


def test_citation_cell_shift_romance_accusative_pattern() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=25, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(21).generator("proto_lexicon")
    )
    core, _, _ = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(21).generator("morphology"),
        priors=priors,
    )

    res = apply_citation_cell_shift(
        core,
        branch_id="N00->N02",
        step_order=5,
        time_from_root_ky=2.1,
        rng=np.random.default_rng(42),
        target_pos=PartOfSpeech.NOUN,
        subset_fraction=1.0,
        syllabify_fn=_dummy_syllabify,
    )

    noun_cids = [cid for cid, ent in core.items() if ent.pos is PartOfSpeech.NOUN]
    assert set(res.affected_concept_ids) == set(noun_cids)
    assert all(e.tag is EdgeTag.CITATION_SHIFT for e in res.edges)
    assert len(res.events) == 1
    assert res.events[0].details["to_cell_id"] == "acc_sg"

    for cid in noun_cids:
        ent = res.lexemes[cid]
        assert ent.paradigm is not None
        assert ent.paradigm.citation_cell_id == "acc_sg"
        assert ent.citation_forms[0].cell_id == "acc_sg"
        # Accusative citation form now carries the old acc_sg suffix!
        assert any(b.symbol == "-" for b in ent.citation_forms[0].boundaries)
        assert sum(1 for c in ent.paradigm.cells if c.is_citation) == 1


# ---------------------------------------------------------------------------
# 4. Clade Affixation, Reduplication & Boundary Fusion
# ---------------------------------------------------------------------------


def test_clade_affixation_reduplication_and_boundary_fusion() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(31).generator("proto_lexicon")
    )
    core, _, _ = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(31).generator("morphology"),
        priors=priors,
    )
    profiles = init.concept_profiles_by_id()
    target_cids = sorted(core)[:4]

    # 1. Clade prefixation (P3 peripheral morpheme scenario).
    aff_res = apply_clade_affixation(
        core,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=0.8,
        rng=np.random.default_rng(7),
        role=MorphRole.PREFIX,
        affix_segments=("k", "a"),
        target_concept_ids=target_cids,
        syllabify_fn=_dummy_syllabify,
    )
    assert set(aff_res.affected_concept_ids) == set(target_cids)
    assert all(e.tag is EdgeTag.AFFIX for e in aff_res.edges)
    affix_etymon = aff_res.events[0].details["affix_etymon_id"]
    for cid in target_cids:
        f = aff_res.lexemes[cid].citation_forms[0]
        assert f.serialize_tokens()[:3] == ("k", "a", "-")
        assert f.morphs[0].role is MorphRole.PREFIX
        assert f.morphs[0].etymon_id == affix_etymon
        slices = f.compute_morpheme_slices()
        assert len(slices) >= 2
        assert slices[0][3] == ("k", "a")

    # 2. Partial CV- reduplication & Full stem reduplication.
    part_res = apply_reduplication(
        core,
        branch_id="N00->N02",
        step_order=3,
        time_from_root_ky=1.1,
        rng=np.random.default_rng(8),
        mode="partial_cv",
        target_concept_ids=[target_cids[0]],
        syllabify_fn=_dummy_syllabify,
    )
    assert all(e.tag is EdgeTag.REDUP for e in part_res.edges)
    f_part = part_res.lexemes[target_cids[0]].citation_forms[0]
    assert f_part.morphs[0].role is MorphRole.REDUPLICANT
    assert f_part.boundaries[0].symbol == "-"
    assert len(f_part.slots) > len(core[target_cids[0]].citation_forms[0].slots)

    full_res = apply_reduplication(
        core,
        branch_id="N00->N02",
        step_order=4,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(9),
        mode="full",
        target_concept_ids=[target_cids[1]],
        syllabify_fn=_dummy_syllabify,
    )
    f_full = full_res.lexemes[target_cids[1]].citation_forms[0]
    assert f_full.morphs[0].role is MorphRole.REDUPLICANT
    assert f_full.boundaries[0].symbol == "+"
    orig_root_len = len(
        [
            s
            for s in core[target_cids[1]].citation_forms[0].slots
            if s.morph_id == core[target_cids[1]].citation_forms[0].morphs[0].morph_id
        ]
    )
    redup_len = len([s for s in f_full.slots if s.morph_id == f_full.morphs[0].morph_id])
    assert redup_len == orig_root_len

    # 3. Boundary fusion (- > Ø, + > Ø) removes BoundarySlots while keeping SegSlot.morph_id intact!
    fus_res = apply_boundary_fusion(
        aff_res.lexemes,
        branch_id="N00->N01",
        step_order=6,
        time_from_root_ky=1.9,
        rng=np.random.default_rng(10),
        fusion_probability=1.0,
        boundary_symbol="-",
        target_concept_ids=target_cids,
        syllabify_fn=_dummy_syllabify,
    )
    assert all(e.tag is EdgeTag.FUSION for e in fus_res.edges)
    for cid in target_cids:
        f_fused = fus_res.lexemes[cid].citation_forms[0]
        assert "-" not in f_fused.serialize_tokens()
        assert f_fused.boundaries == ()
        # SegSlot.morph_id stays intact so morpheme slices remain cleanly disjoint!
        slices = f_fused.compute_morpheme_slices()
        assert len(slices) >= 2
        assert slices[0][3] == ("k", "a")
        assert sum(end - start + 1 for _, start, end, _ in slices) == len(f_fused.slots)


# ---------------------------------------------------------------------------
# 5. Co-Evolving Pool Shift, Compound Partial Cognates, Coinage & Synonymy
# ---------------------------------------------------------------------------


def test_lexical_replacement_pool_shift_compound_coinage_and_synonymy() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(
            num_core_concepts=25,
            latent_pool_multiplier=3,
            synonymy_rate=0.5,  # High for deterministic test coverage
        ),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(41).generator("proto_lexicon")
    )
    core, pool, tmpls = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(41).generator("morphology"),
        priors=priors,
    )
    profiles = init.concept_profiles_by_id()
    target_cid = "CONCEPT_001"

    # A. Pool shift retires item on branch A, leaving sister branch B's clone independent!
    pool_branch_a = dict(pool)
    pool_branch_b = dict(pool)
    res_pool = replace_single_concept(
        target_cid,
        core,
        pool_branch_a,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(101),
        priors=priors,
        paradigm_templates=tmpls,
        forced_mechanism="pool_shift",
        syllabify_fn=_dummy_syllabify,
    )
    assert len(res_pool.retired_pool_ids) == 1
    retired_pid = res_pool.retired_pool_ids[0]
    assert retired_pid not in res_pool.latent_pool
    assert retired_pid in pool_branch_b  # Sister branch still owns its independent pool clone!
    assert res_pool.edges[0].tag is EdgeTag.SEM_SHIFT
    assert res_pool.events[0].details["proto_pool_etymon_id"] == pool[retired_pid].citation_forms[0].etymon_id
    assert res_pool.core_lexicon[target_cid].citation_forms[0].etymon_id == pool[retired_pid].citation_forms[0].etymon_id

    # Pool exhaustion fallback when pool only has an unrelated cluster item.
    unrelated_pid = next(
        pid
        for pid in pool
        if profiles[pid].semantic_cluster_id != profiles[target_cid].semantic_cluster_id
        and str(profiles[pid].semantic_cluster_id)
        not in priors.concept.cluster_adjacency.get(str(profiles[target_cid].semantic_cluster_id), {})
    )
    res_exhaust = replace_single_concept(
        target_cid,
        core,
        {unrelated_pid: pool[unrelated_pid]},
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=1.1,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(102),
        priors=priors,
        paradigm_templates=tmpls,
        forced_mechanism="pool_shift",
    )
    assert res_exhaust.events[0].details["pool_exhaustion"] is True

    # B. Compounding preserves both component etymon_ids with '+' boundary (partial cognates!).
    res_cmpd = replace_single_concept(
        "CONCEPT_002",
        core,
        pool,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.3,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(103),
        priors=priors,
        paradigm_templates=tmpls,
        forced_mechanism="compound",
        syllabify_fn=_dummy_syllabify,
    )
    cmpd_form = res_cmpd.core_lexicon["CONCEPT_002"].citation_forms[0]
    assert "+" in cmpd_form.serialize_tokens()
    assert all(e.tag is EdgeTag.COMPOUND for e in res_cmpd.edges)
    assert len(res_cmpd.edges) == 2
    slices = cmpd_form.compute_morpheme_slices()
    assert len(slices) >= 2
    # Boundaries are never inside slices, and component etymon_ids are preserved in morphs.
    for _, _, _, toks in slices:
        assert "+" not in toks and "-" not in toks
    morph_etymons = {m.etymon_id for m in cmpd_form.morphs}
    assert res_cmpd.events[0].details["left_etymon_id"] in morph_etymons
    assert res_cmpd.events[0].details["right_etymon_id"] in morph_etymons

    # C. Coinage produces a valid inflected form with fresh etymon_id.
    res_coin = replace_single_concept(
        "CONCEPT_003",
        core,
        pool,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order=4,
        time_from_root_ky=1.4,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(104),
        priors=priors,
        paradigm_templates=tmpls,
        forced_mechanism="coinage",
        syllabify_fn=_dummy_syllabify,
    )
    assert res_coin.events[0].details["mechanism"] == "coinage"
    assert res_coin.core_lexicon["CONCEPT_003"].paradigm is not None
    assert res_coin.core_lexicon["CONCEPT_003"].citation_forms[0].etymon_id != core["CONCEPT_003"].citation_forms[0].etymon_id

    # D. Erosion compounding boost triggers when mean segment length < threshold.
    p_pool_norm, p_comp_norm, _, boosted_norm = compute_effective_shift_probabilities(
        cfg.lexicon, 3.8, erosion_compounding_threshold_segments=2.8
    )
    p_pool_low, p_comp_low, _, boosted_low = compute_effective_shift_probabilities(
        cfg.lexicon, 1.9, erosion_compounding_threshold_segments=2.8
    )
    assert not boosted_norm
    assert boosted_low
    assert p_comp_low > p_comp_norm + 0.20
    assert p_pool_low < p_pool_norm

    # E. Branch sweep triggers replacements and retains synonyms at synonymy_rate > 0.
    sweep_res = trigger_lexical_replacement(
        core,
        pool,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order_start=10,
        time_from_root_ky=2.0,
        dt_ky=5.0,
        r_lex_branch=1.5,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(202),
        priors=priors,
        paradigm_templates=tmpls,
    )
    assert len(sweep_res.replaced_concept_ids) >= 5
    synonym_entries = [e for e in sweep_res.core_lexicon.values() if len(e.citation_forms) > 1]
    assert len(synonym_entries) >= 1


# ---------------------------------------------------------------------------
# 6. ContacTrees Borrowing, Feature-Distance Nativization & LoanCognacyMode
# ---------------------------------------------------------------------------


def test_nativization_and_loan_cognacy_modes() -> None:
    recipient_c = ("p", "t", "k", "m", "n", "s", "l", "r")
    recipient_v = ("a", "e", "i", "o", "u")
    recipient_inv = recipient_c + recipient_v

    # Out-of-inventory consonants nativize to closest articulatory consonant; vowels to closest vowel.
    q_map, q_dist = nativize_segment("q", recipient_inv)
    assert q_map == "k" and q_dist > 0.0
    b_map, _ = nativize_segment("b", recipient_inv)
    assert b_map == "p"
    y_map, _ = nativize_segment("y", recipient_inv)
    assert y_map in ("i", "u") and get_feature_vector(y_map)["syllabic"] == "+"
    # Exact in-inventory match has zero distance.
    assert nativize_segment("t", recipient_inv) == ("t", 0.0)
    assert feature_distance("q", "k") == pytest.approx(q_dist)

    # Test STRATIFIED early cryptic vs late detectable + ALWAYS_LUMPED + ALWAYS_SEPARATE + FLAGGED_DOUBT.
    cfg_strat = BorrowingConfig(loan_cognacy_mode=LoanCognacyMode.STRATIFIED, cryptic_loan_age_fraction=0.35)
    early_meta = assign_loan_cognacy_metadata(
        loan_event_id="EVT_1",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        concept_id="CONCEPT_001",
        t_loan_ky=1.0,  # age = 3.0 / 4.0 = 0.75 >= 0.35 -> cryptic!
        total_depth_ky=4.0,
        true_donor_etymon_id="ETY_DONOR_1",
        borrowing_config=cfg_strat,
    )
    assert early_meta.is_cryptic is True
    assert early_meta.exported_cognateset_id == "ETY_DONOR_1"
    assert early_meta.doubt is False

    late_meta = assign_loan_cognacy_metadata(
        loan_event_id="EVT_2",
        recipient_branch_id="N02->L04",
        donor_branch_id="N01->L01",
        donor_node_id="L01",
        concept_id="CONCEPT_001",
        t_loan_ky=3.6,  # age = 0.4 / 4.0 = 0.10 < 0.35 -> separated!
        total_depth_ky=4.0,
        true_donor_etymon_id="ETY_DONOR_1",
        borrowing_config=cfg_strat,
    )
    assert late_meta.is_cryptic is False
    assert late_meta.exported_cognateset_id != "ETY_DONOR_1"
    assert late_meta.doubt is False

    lumped_meta = assign_loan_cognacy_metadata(
        loan_event_id="EVT_3",
        recipient_branch_id="N02->L04",
        donor_branch_id="N01->L01",
        donor_node_id="L01",
        concept_id="CONCEPT_001",
        t_loan_ky=3.8,
        total_depth_ky=4.0,
        true_donor_etymon_id="ETY_DONOR_1",
        borrowing_config=BorrowingConfig(loan_cognacy_mode=LoanCognacyMode.ALWAYS_LUMPED),
    )
    assert lumped_meta.exported_cognateset_id == "ETY_DONOR_1" and lumped_meta.is_cryptic is True

    sep_meta = assign_loan_cognacy_metadata(
        loan_event_id="EVT_4",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        concept_id="CONCEPT_001",
        t_loan_ky=0.5,
        total_depth_ky=4.0,
        true_donor_etymon_id="ETY_DONOR_1",
        borrowing_config=BorrowingConfig(loan_cognacy_mode=LoanCognacyMode.ALWAYS_SEPARATE),
    )
    assert sep_meta.exported_cognateset_id != "ETY_DONOR_1" and sep_meta.is_cryptic is False

    doubt_meta = assign_loan_cognacy_metadata(
        loan_event_id="EVT_5",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        concept_id="CONCEPT_001",
        t_loan_ky=3.0,
        total_depth_ky=4.0,
        true_donor_etymon_id="ETY_DONOR_1",
        borrowing_config=BorrowingConfig(loan_cognacy_mode=LoanCognacyMode.FLAGGED_DOUBT),
    )
    assert doubt_meta.doubt is True
    assert doubt_meta.exported_cognateset_id == "ETY_DONOR_1"

    # Execute full borrowing event with donor multi-morph form -> collapsed + nativized + re-inflected.
    donor_form = WordForm(
        form_id="F_N01_CONCEPT_001",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="S0", symbol="q", morph_id="M0", origin_etymon_id="ETY_D0"),
            SegSlot(slot_id="S1", symbol="y", morph_id="M0", origin_etymon_id="ETY_D0"),
            SegSlot(slot_id="S2", symbol="b", morph_id="M1", origin_etymon_id="ETY_D1"),
            SegSlot(slot_id="S3", symbol="a", morph_id="M1", origin_etymon_id="ETY_D1"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=1, left_morph_id="M0", right_morph_id="M1"),
        ),
        morphs=(
            Morph(morph_id="M0", etymon_id="ETY_D0", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="M1", etymon_id="ETY_D1", role=MorphRole.ROOT),
        ),
        etymon_id="ETY_DONOR_CMPD",
    )
    tmpls = build_paradigm_templates(
        MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        recipient_c,
        recipient_v,
        np.random.default_rng(5),
    )
    recip_entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(
            build_stem_word_form(
                form_id="F_N02_CONCEPT_001",
                variety_id="N02",
                concept_id="CONCEPT_001",
                etymon_id="ETY_OLD",
                segments=("t", "a", "p", "a"),
                rng=np.random.default_rng(1),
            ),
        ),
    )
    new_entry, meta, edge, evt = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=donor_form,
        recipient_entry=recip_entry,
        recipient_variety_id="N02",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        recipient_consonants=recipient_c,
        recipient_vowels=recipient_v,
        t_loan_ky=1.0,
        total_depth_ky=4.0,
        step_order=3,
        borrowing_config=cfg_strat,
        collapse_donor_morphs=True,
        recipient_paradigm_templates=tmpls,
        syllabify_fn=_dummy_syllabify,
    )
    assert edge.tag is EdgeTag.LOAN
    assert evt.event_kind == "borrowing"
    assert meta.nativized_segment_count == 3  # q, y, b nativized; a kept
    borrowed_cit = new_entry.citation_forms[0]
    assert borrowed_cit.is_loan is True
    assert all(s.symbol in recipient_inv for s in borrowed_cit.slots)
    assert len(borrowed_cit.morphs) == 1  # Donor internal morphs collapsed into single borrowed root!
    assert borrowed_cit.morphs[0].is_borrowed is True
    assert new_entry.paradigm is not None and len(new_entry.paradigm.cells) == 4
    # Oblique cell carries native (non-borrowed) recipient affix!
    acc_cell = next(c for c in new_entry.paradigm.cells if c.cell_id == "acc_sg")
    assert any(s.is_borrowed for s in acc_cell.form.slots)
    assert any(not s.is_borrowed for s in acc_cell.form.slots)


def test_contactrees_time_slice_borrowing_contemporaneous_and_island_suppression() -> None:
    priors = load_bundled_priors()
    seed_h = SeedHierarchy(55)
    tree_cfg = TreeConfig(num_leaves=8, root_depth_ky=4.0, polytomy_probability=0.0)
    geo_cfg = GeographyRateConfig(
        domain_radius=4.5,
        island_jump_probability=0.25,
        island_jump_distance=7.0,
        contact_bandwidth=3.0,
    )
    bor_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(25.0),  # Boosted for deterministic multi-loan firing in test
        lognormal_sigma=0.2,
        spatial_decay_scale=3.0,
        external_substrate_rate_per_100_ky=2.0,
        loan_cognacy_mode=LoanCognacyMode.STRATIFIED,
    )
    phylo = simulate_phylogeny(tree_cfg, seed_h)
    geo = simulate_geography(phylo, geo_cfg, seed_h, borrowing_config=bor_cfg)

    sim_cfg = SimulationConfig(
        seed=55,
        tree=tree_cfg,
        geography_rate=geo_cfg,
        borrowing=bor_cfg,
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        sim_cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, seed_h.generator("proto_lexicon")
    )
    profiles = init.concept_profiles_by_id()

    # Query at t_slice = [3.0, 4.0] (terminal slice where all 8 leaves are contemporaneous).
    t_start, t_end = 3.0, 4.0
    t_mid = 3.5
    active_edges = phylo.active_branches_at(t_mid)
    assert len(active_edges) >= 4

    # Give each active branch distinct etymons so borrowed stems are unmistakable.
    contemp_lex: dict[str, dict[str, LexemeEntry]] = {}
    for edge in active_edges:
        branch_lex: dict[str, LexemeEntry] = {}
        for cid, ent in init.core_lexicon.items():
            f0 = ent.citation_forms[0]
            new_ety = f"ETY_{edge.child_id}_{cid}"
            f_branch = f0.model_copy(
                update={
                    "form_id": f"F_{edge.child_id}_{cid}",
                    "variety_id": edge.child_id,
                    "etymon_id": new_ety,
                    "morphs": tuple(m.model_copy(update={"etymon_id": new_ety}) for m in f0.morphs),
                }
            )
            branch_lex[cid] = ent.model_copy(update={"citation_forms": (f_branch,)})
        contemp_lex[edge.branch_id] = branch_lex

    # Pick a mainland branch with highest contact factor.
    mainland_edge = max(
        active_edges,
        key=lambda e: geo.normalized_contact_factor(e.branch_id, t_mid),
    )
    b100 = sample_branch_borrowing_baseline(bor_cfg, seed_h, branch_id=mainland_edge.branch_id)
    assert b100 > 0.0

    res = simulate_time_slice_borrowing(
        recipient_branch_id=mainland_edge.branch_id,
        recipient_variety_id=mainland_edge.child_id,
        recipient_lexicon=contemp_lex[mainland_edge.branch_id],
        contemporaneous_lexicons=contemp_lex,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=b100,
        t_start_ky=t_start,
        t_end_ky=t_end,
        step_order_start=1,
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        rng=seed_h.branch_generator("borrowing", mainland_edge.branch_id),
        priors=priors,
    )
    assert len(res.loan_records) >= 1
    active_branch_ids = {e.branch_id for e in active_edges}
    for rec in res.loan_records:
        if not rec.is_external_substrate:
            assert rec.donor_branch_id in active_branch_ids
            assert rec.donor_branch_id != mainland_edge.branch_id
        else:
            assert rec.donor_node_id == EXTERNAL_SUBSTRATE_NODE_ID


# ---------------------------------------------------------------------------
# 7. Micro-Noise: STERILE (0%) vs. LIGHT_DEFAULT (~2.5%) vs. FIELDWORK_NOISY
# ---------------------------------------------------------------------------


def test_micro_noise_sterile_vs_light_default_and_fieldwork_calibration() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=100, latent_pool_multiplier=1),
        prosody_tone=ProsodyToneConfig(initial_tonal=True, initial_tone_count=3),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(61).generator("proto_lexicon")
    )
    inv = SAMPLE_CONSONANTS + SAMPLE_VOWELS

    # 1. STERILE produces strict 0.0% noise across all channels.
    sterile_cfg = NoiseConfig.for_level(NoiseLevel.STERILE)
    rng_s = np.random.default_rng(1)
    assert not any(should_skip_rule_diffusion(sterile_cfg, 0.5, rng_s) for _ in range(500))

    sp_sterile = apply_sporadic_branch_mutation(
        init.core_lexicon,
        sterile_cfg,
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=3.0,
        rng=rng_s,
        inventory=inv,
    )
    assert sp_sterile.edges == () and sp_sterile.events == ()

    leaf_sterile = apply_leaf_transcription_noise(
        init.core_lexicon,
        sterile_cfg,
        branch_id="N00->L01",
        step_order=2,
        time_from_root_ky=4.0,
        rng=rng_s,
        inventory=inv,
    )
    assert leaf_sterile.edges == () and leaf_sterile.events == ()
    assert sum(1 for e in leaf_sterile.lexemes.values() if e.citation_forms[0].has_noise) == 0

    # 2. LIGHT_DEFAULT (~2.5%) and FIELDWORK_NOISY (~8.0%) leaf calibration over 40 leaves (4000 words).
    light_cfg = NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT)
    noisy_cfg = NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)
    rng_cal = np.random.default_rng(2026)

    total_words = 0
    light_affected = 0
    noisy_affected = 0
    for leaf_idx in range(40):
        res_light = apply_leaf_transcription_noise(
            init.core_lexicon,
            light_cfg,
            branch_id=f"N01->L{leaf_idx:02d}",
            step_order=leaf_idx,
            time_from_root_ky=4.0,
            rng=rng_cal,
            inventory=inv,
            syllabify_fn=_dummy_syllabify,
        )
        res_noisy = apply_leaf_transcription_noise(
            init.core_lexicon,
            noisy_cfg,
            branch_id=f"N01->L{leaf_idx:02d}",
            step_order=leaf_idx,
            time_from_root_ky=4.0,
            rng=rng_cal,
            inventory=inv,
            syllabify_fn=_dummy_syllabify,
        )
        total_words += len(init.core_lexicon)
        light_affected += sum(1 for e in res_light.lexemes.values() if e.citation_forms[0].has_noise)
        noisy_affected += sum(1 for e in res_noisy.lexemes.values() if e.citation_forms[0].has_noise)
        assert all(edge.tag is EdgeTag.NOISE for edge in res_light.edges)
        for ent in res_light.lexemes.values():
            for tok in ent.citation_forms[0].serialize_tokens():
                assert is_valid_bipa_token(tok, allow_chao_tone=True)

    light_rate = light_affected / total_words
    noisy_rate = noisy_affected / total_words
    assert 0.005 <= light_rate <= 0.018, f"LIGHT_DEFAULT transcription slip rate {light_rate:.4f} outside calibrated ~1.0% band"
    assert 0.024 <= noisy_rate <= 0.048, f"FIELDWORK_NOISY transcription slip rate {noisy_rate:.4f} outside calibrated ~3.5% band"

    # 3. Lexical diffusion skip rate modulated by stability_gamma.
    rng_diff = np.random.default_rng(77)
    skips_stable = sum(should_skip_rule_diffusion(light_cfg, 0.35, rng_diff) for _ in range(4000))
    skips_unstable = sum(should_skip_rule_diffusion(light_cfg, 2.0, rng_diff) for _ in range(4000))
    assert skips_stable > skips_unstable > 0

    # 4. Direct Miller-Nicely confusion, Chao tone slip, metathesis, and liquid dissimilation checks.
    rng_u = np.random.default_rng(19)
    for sym in ("p", "t", "s", "a", "i", "u"):
        confused = sample_miller_nicely_confusion(sym, rng_u, inventory=inv)
        assert confused != sym and is_valid_bipa_token(confused)
        assert (get_feature_vector(confused)["syllabic"] == "+") == (get_feature_vector(sym)["syllabic"] == "+")

    for chao in ("⁵⁵", "¹¹", "³⁵", "²¹⁴"):
        slipped = perturb_chao_tone_slip(chao, rng_u)
        assert slipped != chao and is_chao_tone_token(slipped)

    # Liquid dissimilation: r...r -> r...l.
    rr_form = build_stem_word_form(
        form_id="F_L01_RR",
        variety_id="L01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_RR",
        segments=("r", "a", "r", "a"),
        rng=rng_u,
    )
    rr_entry = LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(rr_form,))
    dissim_res = apply_sporadic_branch_mutation(
        {"CONCEPT_001": rr_entry},
        light_cfg,
        branch_id="N01->L01",
        step_order=9,
        time_from_root_ky=3.5,
        rng=rng_u,
        inventory=inv,
        kind="liquid_dissimilation",
        target_concept_ids=["CONCEPT_001"],
    )
    assert dissim_res.edges[0].tag is EdgeTag.NOISE
    assert dissim_res.lexemes["CONCEPT_001"].citation_forms[0].serialize_tokens() == ("r", "a", "l", "a")

    # Metathesis: p a t a -> swaps two adjacent distinct segments.
    pata_form = build_stem_word_form(
        form_id="F_L01_PATA",
        variety_id="L01",
        concept_id="CONCEPT_002",
        etymon_id="ETY_PATA",
        segments=("p", "a", "t", "a"),
        rng=rng_u,
    )
    pata_entry = LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(pata_form,))
    meta_res = apply_sporadic_branch_mutation(
        {"CONCEPT_002": pata_entry},
        light_cfg,
        branch_id="N01->L01",
        step_order=10,
        time_from_root_ky=3.6,
        rng=rng_u,
        inventory=inv,
        kind="metathesis",
        target_concept_ids=["CONCEPT_002"],
    )
    assert meta_res.edges[0].tag is EdgeTag.NOISE
    mut_toks = meta_res.lexemes["CONCEPT_002"].citation_forms[0].serialize_tokens()
    assert mut_toks != ("p", "a", "t", "a")
    assert sorted(mut_toks) == sorted(("p", "a", "t", "a"))


def test_tiny_inventory_strict_non_homophony_escalation() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=3),
    )
    init = initialize_proto_lexicon(
        cfg,
        priors,
        ("p", "t", "k"),
        ("a", "i"),
        SeedHierarchy(808).generator("proto_lexicon"),
    )
    surfaces = [e.citation_forms[0].serialize_tokens() for e in init.all_lexemes().values()]
    assert len(surfaces) == 160
    assert len(set(surfaces)) == 160


def test_simplex_to_compound_analogical_leveling_and_majority_strategy() -> None:
    rng = np.random.default_rng(17)
    simplex_form = build_stem_word_form(
        form_id="F_N01_C001",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_SIMP",
        segments=("k", "a", "t", "a"),
        rng=rng,
    )
    # Compound sharing ETY_SIMP as modifier, whose stem diverged to ("g", "a", "d", "a").
    cmpd_form = WordForm(
        form_id="F_N01_C002",
        variety_id="N01",
        concept_id="CONCEPT_002",
        slots=(
            SegSlot(slot_id="S0", symbol="g", morph_id="M0", origin_etymon_id="ETY_SIMP"),
            SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_SIMP"),
            SegSlot(slot_id="S2", symbol="d", morph_id="M0", origin_etymon_id="ETY_SIMP"),
            SegSlot(slot_id="S3", symbol="a", morph_id="M0", origin_etymon_id="ETY_SIMP"),
            SegSlot(slot_id="S4", symbol="m", morph_id="M1", origin_etymon_id="ETY_HEAD"),
            SegSlot(slot_id="S5", symbol="u", morph_id="M1", origin_etymon_id="ETY_HEAD"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=3, left_morph_id="M0", right_morph_id="M1"),
        ),
        morphs=(
            Morph(morph_id="M0", etymon_id="ETY_SIMP", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="M1", etymon_id="ETY_HEAD", role=MorphRole.ROOT),
        ),
        etymon_id="ETY_CMPD_1",
    )
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(simplex_form,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(cmpd_form,)),
    }
    profiles = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=1.2, borrowability_b=0.2, semantic_cluster_id=1
        ),
        "CONCEPT_002": ConceptProfile(
            concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, stability_gamma=1.2, borrowability_b=0.2, semantic_cluster_id=1
        ),
    }
    res = apply_analogical_leveling(
        lex,
        profiles,
        branch_id="N00->N01",
        step_order=12,
        time_from_root_ky=2.0,
        rng=rng,
        leveling_probability=1.0,
        include_compound_leveling=True,
    )
    assert "CONCEPT_002" in res.affected_concept_ids
    assert res.edges[0].tag is EdgeTag.ANALOGY
    leveled_tokens = res.lexemes["CONCEPT_002"].citation_forms[0].serialize_tokens()
    assert leveled_tokens == ("k", "a", "t", "a", "+", "m", "u")


def test_parallel_sister_pool_shift_homoplasy_and_tonal_borrowing_nativization() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=15, latent_pool_multiplier=2, synonymy_rate=0.0),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(91).generator("proto_lexicon")
    )
    profiles = init.concept_profiles_by_id()
    single_pool_id = next(iter(init.latent_pool))
    single_pool = {single_pool_id: init.latent_pool[single_pool_id]}

    # Sister branches with independent pool clones both promote the same pool item -> parallel homoplasy!
    res_a = replace_single_concept(
        "CONCEPT_001",
        init.core_lexicon,
        dict(single_pool),
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N01",
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.5,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(1),
        priors=priors,
        forced_mechanism="pool_shift",
    )
    res_b = replace_single_concept(
        "CONCEPT_001",
        init.core_lexicon,
        dict(single_pool),
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        variety_id="N02",
        branch_id="N00->N02",
        step_order=1,
        time_from_root_ky=1.5,
        lexicon_config=cfg.lexicon,
        rng=np.random.default_rng(2),
        priors=priors,
        forced_mechanism="pool_shift",
    )
    assert res_a.events[0].details["proto_pool_etymon_id"] == res_b.events[0].details["proto_pool_etymon_id"]
    assert res_a.core_lexicon["CONCEPT_001"].citation_forms[0].etymon_id == res_b.core_lexicon["CONCEPT_001"].citation_forms[0].etymon_id

    # Tonal donor -> atonal recipient strips tones; atonal donor -> tonal recipient assigns valid Chao tone!
    tonal_donor = build_stem_word_form(
        form_id="F_D1_C001",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_TD",
        segments=("p", "a", "t", "a"),
        rng=np.random.default_rng(3),
        tone_realization_map={"T1": "⁵⁵", "T2": "¹¹"},
        tone_targets_map={"T1": ("H",), "T2": ("L",)},
    )
    atonal_donor = build_stem_word_form(
        form_id="F_D2_C001",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_AD",
        segments=("k", "a", "m", "a"),
        rng=np.random.default_rng(4),
    )
    recip_ent = init.core_lexicon["CONCEPT_001"]
    bor_cfg = BorrowingConfig()

    ent_atonal, _, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=tonal_donor,
        recipient_entry=recip_ent,
        recipient_variety_id="N02",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        t_loan_ky=1.0,
        total_depth_ky=4.0,
        step_order=1,
        borrowing_config=bor_cfg,
        recipient_tone_realization_map=None,
    )
    assert ent_atonal.citation_forms[0].tones == ()

    ent_tonal, _, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=atonal_donor,
        recipient_entry=recip_ent,
        recipient_variety_id="N02",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        t_loan_ky=1.0,
        total_depth_ky=4.0,
        step_order=2,
        borrowing_config=bor_cfg,
        recipient_tone_realization_map={"A": "³³", "B": "⁵¹"},
        recipient_tone_targets_map={"A": ("M",), "B": ("H", "L")},
    )
    assert len(ent_tonal.citation_forms[0].tones) == 2
    assert all(t.surface_chao == "³³" for t in ent_tonal.citation_forms[0].tones)


def test_island_barrier_deterministically_suppresses_borrowing() -> None:
    priors = load_bundled_priors()
    seed_h = SeedHierarchy(101)
    tree_cfg = TreeConfig(num_leaves=10, root_depth_ky=4.0, polytomy_probability=0.0)
    geo_cfg = GeographyRateConfig(
        domain_radius=4.5,
        island_jump_probability=0.25,
        island_jump_distance=8.0,
        contact_bandwidth=2.5,
    )
    bor_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(30.0),
        lognormal_sigma=0.1,
        spatial_decay_scale=2.5,
        external_substrate_rate_per_100_ky=1.0,
    )
    phylo = simulate_phylogeny(tree_cfg, seed_h)
    geo = simulate_geography(phylo, geo_cfg, seed_h, borrowing_config=bor_cfg)

    t_start, t_end = 3.0, 4.0
    t_mid = 3.5
    active = phylo.active_branches_at(t_mid)
    group_counts: dict[str | None, int] = {}
    for e in active:
        grp = geo.branch(e.branch_id).island_group_id
        group_counts[grp] = group_counts.get(grp, 0) + 1
    # Select a genuinely isolated island lineage (unique island_group_id among active peers)
    # and a high-contact mainland lineage (normalized_contact_factor > 0.5).
    island_edges = [
        e
        for e in active
        if geo.branch(e.branch_id).is_island_barrier
        and group_counts.get(geo.branch(e.branch_id).island_group_id, 0) == 1
    ]
    mainland_edges = [
        e
        for e in active
        if not geo.branch(e.branch_id).is_island_barrier
        and geo.normalized_contact_factor(e.branch_id, t_mid) > 0.5
    ]
    assert island_edges and mainland_edges
    island_edge = island_edges[0]
    assert geo.normalized_contact_factor(island_edge.branch_id, t_mid) < 1e-4

    sim_cfg = SimulationConfig(
        seed=303,
        tree=tree_cfg,
        geography_rate=geo_cfg,
        borrowing=bor_cfg,
        lexicon=LexiconConfig(num_core_concepts=50, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        sim_cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, seed_h.generator("proto_lexicon")
    )
    profiles = init.concept_profiles_by_id()
    contemp = {e.branch_id: init.core_lexicon for e in active}

    mainland_edge = max(mainland_edges, key=lambda e: geo.normalized_contact_factor(e.branch_id, t_mid))

    res_island = simulate_time_slice_borrowing(
        recipient_branch_id=island_edge.branch_id,
        recipient_variety_id=island_edge.child_id,
        recipient_lexicon=init.core_lexicon,
        contemporaneous_lexicons=contemp,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=30.0,
        t_start_ky=t_start,
        t_end_ky=t_end,
        step_order_start=1,
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        rng=np.random.default_rng(701),
    )
    res_mainland = simulate_time_slice_borrowing(
        recipient_branch_id=mainland_edge.branch_id,
        recipient_variety_id=mainland_edge.child_id,
        recipient_lexicon=init.core_lexicon,
        contemporaneous_lexicons=contemp,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=30.0,
        t_start_ky=t_start,
        t_end_ky=t_end,
        step_order_start=1,
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        rng=np.random.default_rng(701),
    )
    assert len(res_island.loan_records) == 0
    assert len(res_mainland.loan_records) >= 2


# ---------------------------------------------------------------------------
# 8. Remediation Regression Tests (B4, S12-S18 & Minor Guards)
# ---------------------------------------------------------------------------


def test_b4_analogical_leveling_tonal_shorten_lengthen_and_syllable_consistency() -> None:
    from conlang_cognate_generation.morphology.paradigms import _replace_morph_slots_by_analogy
    from conlang_cognate_generation.phonology.syllable import syllabify_word

    # 2-vowel tonal stem (k a ⁵⁵ t a ¹¹) + suffix (- s i ³³) leveled onto 1-vowel model (k a ³³).
    short_model = syllabify_word(
        WordForm(
            form_id="F_MODEL_SHORT",
            variety_id="N01",
            concept_id="CONCEPT_001",
            cell_id="nom_sg",
            slots=(
                SegSlot(slot_id="MS0", symbol="k", morph_id="MM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="MS1", symbol="a", morph_id="MM0", origin_etymon_id="ETY_1"),
            ),
            morphs=(Morph(morph_id="MM0", etymon_id="ETY_1", role=MorphRole.ROOT),),
            tones=(
                ToneAuto(
                    tone_id="MT0",
                    targets=("M",),
                    docked_nucleus_slot_id="MS1",
                    surface_chao="³³",
                    tone_category="T1",
                ),
            ),
            etymon_id="ETY_1",
        )
    )
    long_target = syllabify_word(
        WordForm(
            form_id="F_TARGET_LONG",
            variety_id="N01",
            concept_id="CONCEPT_001",
            cell_id="acc_sg",
            slots=(
                SegSlot(slot_id="TS0", symbol="k", morph_id="TM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="TS1", symbol="a", morph_id="TM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="TS2", symbol="t", morph_id="TM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="TS3", symbol="a", morph_id="TM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="TS4", symbol="s", morph_id="TM1", origin_etymon_id="ETY_AFF"),
                SegSlot(slot_id="TS5", symbol="i", morph_id="TM1", origin_etymon_id="ETY_AFF"),
            ),
            boundaries=(
                BoundarySlot(
                    boundary_id="TB0",
                    symbol="-",
                    after_slot_index=3,
                    left_morph_id="TM0",
                    right_morph_id="TM1",
                ),
            ),
            morphs=(
                Morph(morph_id="TM0", etymon_id="ETY_1", role=MorphRole.ROOT),
                Morph(morph_id="TM1", etymon_id="ETY_AFF", role=MorphRole.SUFFIX),
            ),
            tones=(
                ToneAuto(
                    tone_id="TT0",
                    targets=("H",),
                    docked_nucleus_slot_id="TS1",
                    surface_chao="⁵⁵",
                    tone_category="T2",
                ),
                ToneAuto(
                    tone_id="TT1",
                    targets=("L",),
                    docked_nucleus_slot_id="TS3",
                    surface_chao="¹¹",
                    tone_category="T3",
                ),
                ToneAuto(
                    tone_id="TT2",
                    targets=("M",),
                    docked_nucleus_slot_id="TS5",
                    surface_chao="³³",
                    tone_category="T1",
                ),
            ),
            etymon_id="ETY_1",
        )
    )

    res_short = _replace_morph_slots_by_analogy(
        long_target,
        "TM0",
        short_model.slots,
        new_form_id="F_LEVELED_SHORT",
        model_form=short_model,
    )
    assert res_short is not None
    rebuilt_short, _, _ = res_short
    # Strict 1-to-1 docking (never 2 tones on the same vowel slot) & full revalidation!
    docked_ids = [t.docked_nucleus_slot_id for t in rebuilt_short.tones]
    assert len(docked_ids) == len(set(docked_ids)) == 2
    assert rebuilt_short.serialize_tokens() == ("k", "a", "³³", "-", "s", "i", "³³")
    tone_ids = {t.tone_id for t in rebuilt_short.tones}
    assert all(syl.tone_id in tone_ids for syl in rebuilt_short.syllables)
    assert WordForm.model_validate(rebuilt_short.model_dump()) == rebuilt_short

    # Lengthened tonal stem: 1-vowel stem leveled onto 2-vowel model copies BOTH model tones!
    long_model = syllabify_word(
        WordForm(
            form_id="F_MODEL_LONG",
            variety_id="N01",
            concept_id="CONCEPT_001",
            cell_id="nom_sg",
            slots=(
                SegSlot(slot_id="LM0", symbol="k", morph_id="LMM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="LM1", symbol="a", morph_id="LMM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="LM2", symbol="t", morph_id="LMM0", origin_etymon_id="ETY_1"),
                SegSlot(slot_id="LM3", symbol="i", morph_id="LMM0", origin_etymon_id="ETY_1"),
            ),
            morphs=(Morph(morph_id="LMM0", etymon_id="ETY_1", role=MorphRole.ROOT),),
            tones=(
                ToneAuto(
                    tone_id="LMT0",
                    targets=("H",),
                    docked_nucleus_slot_id="LM1",
                    surface_chao="⁵⁵",
                    tone_category="T2",
                ),
                ToneAuto(
                    tone_id="LMT1",
                    targets=("H", "L"),
                    docked_nucleus_slot_id="LM3",
                    surface_chao="⁵¹",
                    tone_category="T4",
                ),
            ),
            etymon_id="ETY_1",
        )
    )
    res_long = _replace_morph_slots_by_analogy(
        short_model,
        "MM0",
        long_model.slots,
        new_form_id="F_LEVELED_LONG",
        model_form=long_model,
    )
    assert res_long is not None
    rebuilt_long, _, _ = res_long
    assert len(rebuilt_long.tones) == 2
    assert rebuilt_long.serialize_tokens() == ("k", "a", "⁵⁵", "t", "i", "⁵¹")
    assert all(syl.tone_id is not None for syl in rebuilt_long.syllables)
    assert WordForm.model_validate(rebuilt_long.model_dump()) == rebuilt_long


def test_s12_borrowing_borrowability_normalization_matches_calibrated_b100() -> None:
    seed_h = SeedHierarchy(314)
    tree_cfg = TreeConfig(num_leaves=4, root_depth_ky=4.0, polytomy_probability=0.0)
    geo_cfg = GeographyRateConfig(
        domain_radius=2.0,
        island_jump_probability=0.0,
        contact_bandwidth=5.0,
    )
    bor_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(15.0),
        lognormal_sigma=0.01,
        spatial_decay_scale=5.0,
        external_substrate_rate_per_100_ky=0.0,
    )
    phylo = simulate_phylogeny(tree_cfg, seed_h)
    geo = simulate_geography(phylo, geo_cfg, seed_h, borrowing_config=bor_cfg)
    t_start, t_end = 3.0, 4.0
    t_mid = 3.5
    active_edges = phylo.active_branches_at(t_mid)
    rec_edge = active_edges[0]
    c_factor = geo.normalized_contact_factor(rec_edge.branch_id, t_mid)
    assert c_factor > 0.5

    # Build 100 synthetic concepts whose raw WOLD borrowability_b has mean 0.25 (50 low=0.10, 50 high=0.40).
    rng_init = np.random.default_rng(12)
    profiles: dict[str, ConceptProfile] = {}
    base_lex: dict[str, LexemeEntry] = {}
    for i in range(1, 101):
        cid = f"CONCEPT_{i:03d}"
        b_val = 0.10 if i <= 50 else 0.40
        profiles[cid] = ConceptProfile(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=b_val,
            semantic_cluster_id=1,
        )
        form = build_stem_word_form(
            form_id=f"F_N00_{cid}",
            variety_id="N00",
            concept_id=cid,
            etymon_id=f"ETY_{cid}",
            segments=("p", "a", "t", "a"),
            rng=rng_init,
        )
        base_lex[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(form,))

    contemp = {e.branch_id: base_lex for e in active_edges}
    b100 = 15.0
    expected_per_trial = sum(
        1.0 - math.exp(-(b100 / 100.0) * c_factor * (profiles[f"CONCEPT_{i:03d}"].borrowability_b / 0.25))
        for i in range(1, 101)
    )

    total_loans = 0
    low_b_loans = 0
    high_b_loans = 0
    trials = 40
    rng_mc = np.random.default_rng(2026)
    for t_idx in range(trials):
        res = simulate_time_slice_borrowing(
            recipient_branch_id=rec_edge.branch_id,
            recipient_variety_id=rec_edge.child_id,
            recipient_lexicon=base_lex,
            contemporaneous_lexicons=contemp,
            concept_profiles=profiles,
            geography=geo,
            borrowing_config=bor_cfg,
            branch_baseline_b100=b100,
            t_start_ky=t_start,
            t_end_ky=t_end,
            step_order_start=t_idx * 100,
            recipient_consonants=SAMPLE_CONSONANTS,
            recipient_vowels=SAMPLE_VOWELS,
            rng=rng_mc,
        )
        total_loans += len(res.loan_records)
        for rec in res.loan_records:
            assert t_start <= rec.t_loan_ky <= t_end
            if profiles[rec.concept_id].borrowability_b < 0.25:
                low_b_loans += 1
            else:
                high_b_loans += 1

    mean_loans = total_loans / trials
    # Mean loans should closely match normalized expected_per_trial (~13-15), NOT deflated (~3.7)!
    assert abs(mean_loans - expected_per_trial) < 2.5, (
        f"Expected ~{expected_per_trial:.2f} loans/trial after borrowability_b normalization, got {mean_loans:.2f}"
    )
    assert high_b_loans > 2.5 * low_b_loans


def test_s13_hybrid_compound_and_multimorph_loan_cognacy_hygiene() -> None:
    from conlang_cognate_generation.lexicon.replacement import _build_compound_stem_form

    # 1. Hybrid compound (borrowed left + native right) preserves per-morph is_borrowed strictly.
    borrowed_left = WordForm(
        form_id="F_L_LOAN",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="SL0", symbol="k", morph_id="ML0", origin_etymon_id="ETY_LOAN_1", is_borrowed=True),
            SegSlot(slot_id="SL1", symbol="a", morph_id="ML0", origin_etymon_id="ETY_LOAN_1", is_borrowed=True),
        ),
        morphs=(Morph(morph_id="ML0", etymon_id="ETY_LOAN_1", role=MorphRole.ROOT, is_borrowed=True, donor_node_id="N02"),),
        etymon_id="ETY_LOAN_1",
        is_loan=True,
        loan_event_id="EVT_LOAN_1",
    )
    native_right = WordForm(
        form_id="F_R_NAT",
        variety_id="N01",
        concept_id="CONCEPT_002",
        slots=(
            SegSlot(slot_id="SR0", symbol="t", morph_id="MR0", origin_etymon_id="ETY_NAT_2", is_borrowed=False),
            SegSlot(slot_id="SR1", symbol="u", morph_id="MR0", origin_etymon_id="ETY_NAT_2", is_borrowed=False),
        ),
        morphs=(Morph(morph_id="MR0", etymon_id="ETY_NAT_2", role=MorphRole.ROOT, is_borrowed=False),),
        etymon_id="ETY_NAT_2",
        is_loan=False,
    )
    hybrid, *_ = _build_compound_stem_form(
        borrowed_left,
        native_right,
        new_form_id="F_HYBRID_01",
        variety_id="N01",
        concept_id="CONCEPT_003",
        compound_etymon_id="ETY_CMPD_HYB",
    )
    assert hybrid.is_loan is False
    assert hybrid.loan_event_id is None
    assert hybrid.morphs[0].is_borrowed is True and hybrid.morphs[0].donor_node_id == "N02"
    assert hybrid.morphs[1].is_borrowed is False and hybrid.morphs[1].donor_node_id is None
    assert all(s.is_borrowed for s in hybrid.slots if s.morph_id == hybrid.morphs[0].morph_id)
    assert all(not s.is_borrowed for s in hybrid.slots if s.morph_id == hybrid.morphs[1].morph_id)

    # 2. Multi-morph donor with collapse_donor_morphs=False across all 4 LoanCognacyModes.
    donor_cmpd = WordForm(
        form_id="F_D_CMPD",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="DS0", symbol="p", morph_id="DM0", origin_etymon_id="ETY_L"),
            SegSlot(slot_id="DS1", symbol="a", morph_id="DM0", origin_etymon_id="ETY_L"),
            SegSlot(slot_id="DS2", symbol="t", morph_id="DM1", origin_etymon_id="ETY_R"),
            SegSlot(slot_id="DS3", symbol="o", morph_id="DM1", origin_etymon_id="ETY_R"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="DB0", symbol="+", after_slot_index=1, left_morph_id="DM0", right_morph_id="DM1"),
        ),
        morphs=(
            Morph(morph_id="DM0", etymon_id="ETY_L", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="DM1", etymon_id="ETY_R", role=MorphRole.ROOT),
        ),
        etymon_id="ETY_DONOR_CMPD",
    )
    tmpls = build_paradigm_templates(
        MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(7),
    )
    recip_entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(native_right.model_copy(update={"concept_id": "CONCEPT_001"}),),
    )

    mode_cases = [
        (LoanCognacyMode.STRATIFIED, 1.0, False),  # early cryptic -> lumped
        (LoanCognacyMode.STRATIFIED, 3.8, True),   # late -> separated
        (LoanCognacyMode.ALWAYS_LUMPED, 3.8, False),
        (LoanCognacyMode.ALWAYS_SEPARATE, 1.0, True),
        (LoanCognacyMode.FLAGGED_DOUBT, 3.0, False),
    ]
    for step_i, (mode, t_loan, expect_separated) in enumerate(mode_cases):
        b_cfg = BorrowingConfig(loan_cognacy_mode=mode, cryptic_loan_age_fraction=0.35)
        for collapse in (True, False):
            ent, meta, _, _ = execute_borrowing_event(
                concept_id="CONCEPT_001",
                donor_form=donor_cmpd,
                recipient_entry=recip_entry,
                recipient_variety_id="N02",
                recipient_branch_id="N00->N02",
                donor_branch_id="N00->N01",
                donor_node_id="N01",
                recipient_consonants=SAMPLE_CONSONANTS,
                recipient_vowels=SAMPLE_VOWELS,
                t_loan_ky=t_loan,
                total_depth_ky=4.0,
                step_order=step_i * 2 + (0 if collapse else 1),
                borrowing_config=b_cfg,
                collapse_donor_morphs=collapse,
                recipient_paradigm_templates=tmpls,
            )
            cit = ent.citation_forms[0]
            if collapse:
                assert len(cit.morphs) == 1
                assert cit.morphs[0].etymon_id == meta.exported_cognateset_id
            else:
                assert len(cit.morphs) == 2
                if expect_separated:
                    assert cit.morphs[0].etymon_id != "ETY_L"
                    assert cit.morphs[1].etymon_id != "ETY_R"
                    assert cit.morphs[0].etymon_id.startswith("ETY_LOAN_")
                    assert cit.morphs[1].etymon_id.startswith("ETY_LOAN_")
                    assert cit.morphs[0].etymon_id != cit.morphs[1].etymon_id
                else:
                    # Lumped / cryptic / flagged-doubt preserves each constituent donor etymon!
                    assert cit.morphs[0].etymon_id == "ETY_L"
                    assert cit.morphs[1].etymon_id == "ETY_R"

            # Native recipient paradigm affixes on oblique cells are NEVER marked is_borrowed!
            assert ent.paradigm is not None
            for cell in ent.paradigm.cells:
                for m in cell.form.morphs:
                    if m.role in (MorphRole.PREFIX, MorphRole.SUFFIX):
                        assert m.is_borrowed is False
                        assert all(not s.is_borrowed for s in cell.form.slots if s.morph_id == m.morph_id)
                    else:
                        assert m.is_borrowed is True


def test_s14_s17_clade_affixation_single_tone_and_derived_chao_targets() -> None:
    from conlang_cognate_generation.phonology.prosody import chao_to_targets

    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=15, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(71).generator("proto_lexicon")
    )
    core, _, _ = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(71).generator("morphology"),
        priors=priors,
    )
    profiles = init.concept_profiles_by_id()
    tone_map = {"T1": "⁵⁵", "T2": "¹¹", "T3": "³⁵", "T4": "⁵¹"}
    targets_cids = [cid for cid, e in sorted(core.items()) if e.paradigm and len(e.paradigm.cells) >= 4][:3]
    assert len(targets_cids) >= 2

    aff_res = apply_clade_affixation(
        core,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=5,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(13),
        role=MorphRole.PREFIX,
        affix_segments=("k", "a"),
        target_concept_ids=targets_cids,
        tone_realization_map=tone_map,
        tone_targets_map=None,  # Exercises S17 fallback!
    )
    observed_affix_tones: set[tuple[str | None, str | None, tuple[str, ...]]] = set()
    for cid in targets_cids:
        par = aff_res.lexemes[cid].paradigm
        assert par is not None
        for cell in par.cells:
            aff_m = cell.form.morphs[0]
            aff_sids = {s.slot_id for s in cell.form.slots if s.morph_id == aff_m.morph_id}
            aff_tones = [t for t in cell.form.tones if t.docked_nucleus_slot_id in aff_sids]
            assert len(aff_tones) == 1
            t = aff_tones[0]
            assert t.surface_chao is not None
            assert t.targets == chao_to_targets(t.surface_chao)
            observed_affix_tones.add((t.tone_category, t.surface_chao, t.targets))

    # Exactly ONE tonal specification reused across EVERY target concept and EVERY paradigm cell!
    assert len(observed_affix_tones) == 1

    # Also verify S17 on build_stem_word_form, build_paradigm_templates, and execute_borrowing_event.
    stem = build_stem_word_form(
        form_id="F_S17_STEM",
        variety_id="N00",
        concept_id="CONCEPT_001",
        etymon_id="ETY_1",
        segments=("p", "a"),
        rng=np.random.default_rng(1),
        tone_realization_map={"T_FALL": "⁵¹"},
        tone_targets_map=None,
    )
    assert stem.tones[0].surface_chao == "⁵¹"
    assert stem.tones[0].targets == ("H", "L")

    tmpl_set = build_paradigm_templates(
        MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(2),
        tone_realization_map={"T_HIGH": "⁵⁵"},
        tone_targets_map=None,
    )
    for cell_spec in tmpl_set.for_pos(PartOfSpeech.NOUN).cells:
        if cell_spec.surface_chao is not None:
            assert cell_spec.tone_targets == ("H",)

    bor_ent, _, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=stem,
        recipient_entry=LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(stem,)),
        recipient_variety_id="N02",
        recipient_branch_id="N00->N02",
        donor_branch_id="N00->N01",
        donor_node_id="N01",
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        t_loan_ky=1.0,
        total_depth_ky=4.0,
        step_order=1,
        borrowing_config=BorrowingConfig(),
        recipient_tone_realization_map={"T_FALL": "⁵¹", "T_HIGH": "⁵⁵"},
        recipient_tone_targets_map=None,
    )
    assert bor_ent.citation_forms[0].tones[0].surface_chao == "⁵¹"
    assert bor_ent.citation_forms[0].tones[0].targets == ("H", "L")


def test_s15_simplex_to_compound_leveling_updates_all_paradigm_cells() -> None:
    from conlang_cognate_generation.morphology.paradigms import inflect_stem

    rng = np.random.default_rng(23)
    simplex_form = build_stem_word_form(
        form_id="F_N01_C001",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_MOD",
        segments=("k", "a"),
        rng=rng,
    )
    cmpd_stem = WordForm(
        form_id="F_N01_C002_STEM",
        variety_id="N01",
        concept_id="CONCEPT_002",
        slots=(
            SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_MOD"),
            SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_MOD"),
            SegSlot(slot_id="S2", symbol="t", morph_id="M1", origin_etymon_id="ETY_HEAD"),
            SegSlot(slot_id="S3", symbol="a", morph_id="M1", origin_etymon_id="ETY_HEAD"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=1, left_morph_id="M0", right_morph_id="M1"),
        ),
        morphs=(
            Morph(morph_id="M0", etymon_id="ETY_MOD", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="M1", etymon_id="ETY_HEAD", role=MorphRole.ROOT),
        ),
        etymon_id="ETY_CMPD_1",
    )
    tmpls = build_paradigm_templates(
        MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(9),
    )
    cmpd_par = inflect_stem(
        cmpd_stem,
        tmpls.for_pos(PartOfSpeech.NOUN),
        variety_id="N01",
        concept_id="CONCEPT_002",
    )
    cit_cell = next(c for c in cmpd_par.cells if c.cell_id == cmpd_par.citation_cell_id)
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(simplex_form,)),
        "CONCEPT_002": LexemeEntry(
            concept_id="CONCEPT_002",
            pos=PartOfSpeech.NOUN,
            citation_forms=(cit_cell.form,),
            paradigm=cmpd_par,
        ),
    }
    profiles = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=1.3, borrowability_b=0.2, semantic_cluster_id=1
        ),
        "CONCEPT_002": ConceptProfile(
            concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, stability_gamma=1.3, borrowability_b=0.2, semantic_cluster_id=1
        ),
    }
    res = apply_analogical_leveling(
        lex,
        profiles,
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.5,
        rng=rng,
        leveling_probability=1.0,
        include_compound_leveling=True,
    )
    assert "CONCEPT_002" in res.affected_concept_ids
    leveled_par = res.lexemes["CONCEPT_002"].paradigm
    assert leveled_par is not None
    assert len(leveled_par.cells) == 4
    for cell in leveled_par.cells:
        mod_morph = next(m for m in cell.form.morphs if m.etymon_id == "ETY_MOD")
        mod_syms = tuple(s.symbol for s in cell.form.slots if s.morph_id == mod_morph.morph_id)
        assert mod_syms == ("k", "a"), f"Cell {cell.cell_id} remained unleveled: {mod_syms}"
    new_cit = next(c for c in leveled_par.cells if c.cell_id == leveled_par.citation_cell_id)
    assert res.lexemes["CONCEPT_002"].citation_forms[0] == new_cit.form


def test_s16_fusional_metaphony_firing_and_reachable_relic_threshold() -> None:
    from conlang_cognate_generation.morphology.paradigms import _apply_fusional_metaphony_to_slots

    five_vowels = ("a", "e", "i", "o", "u")
    seven_vowels = ("a", "e", "i", "o", "u", "y", "ø")

    def _run_metaphony(v: str, kind: str, inv: tuple[str, ...]) -> str:
        slots = [
            SegSlot(slot_id="S0", symbol="p", morph_id="M0"),
            SegSlot(slot_id="S1", symbol=v, morph_id="M0"),
        ]
        out = _apply_fusional_metaphony_to_slots(slots, kind, inv)  # type: ignore[arg-type]
        return out[1].symbol

    # Fronting fires on back vowels even on a 5-vowel inventory (o->e, u->i) and exact-matches y/ø when present!
    assert _run_metaphony("o", "front", five_vowels) == "e"
    assert _run_metaphony("u", "front", five_vowels) == "i"
    assert _run_metaphony("i", "front", five_vowels) == "i"
    assert _run_metaphony("u", "front", seven_vowels) == "y"
    assert _run_metaphony("o", "front", seven_vowels) == "ø"

    # Rounding fires on unrounded vowels (i->u, e->o, a->o) and exact-matches y/ø when present!
    assert _run_metaphony("i", "round", five_vowels) == "u"
    assert _run_metaphony("e", "round", five_vowels) == "o"
    assert _run_metaphony("a", "round", five_vowels) == "o"
    assert _run_metaphony("u", "round", five_vowels) == "u"
    assert _run_metaphony("i", "round", seven_vowels) == "y"

    # Raising fires on non-high vowels (e->i, o->u, a->i).
    assert _run_metaphony("e", "raise", five_vowels) == "i"
    assert _run_metaphony("o", "raise", five_vowels) == "u"
    assert _run_metaphony("a", "raise", five_vowels) in ("i", "u")
    assert _run_metaphony("i", "raise", five_vowels) == "i"

    # Relic resistance threshold is genuinely reached on empirical low-gamma core concepts (~0.45-0.65)!
    assert leveling_resistance_multiplier(0.45) <= 0.15
    assert leveling_resistance_multiplier(0.65) == pytest.approx(0.15)
    assert leveling_resistance_multiplier(1.20) == pytest.approx(1.0)


def test_s18_noise_liquid_dissimilation_tone_remap_slip_rate_and_sporadic_decoupling() -> None:
    from conlang_cognate_generation.lexicon.noise import _MILLER_NICELY_NEIGHBORS

    # 1. Zero cross-syllabic entries in _MILLER_NICELY_NEIGHBORS (w/j never map to u/i).
    for src, neighbors in _MILLER_NICELY_NEIGHBORS.items():
        src_syl = get_feature_vector(src)["syllabic"] == "+"
        for nb in neighbors:
            assert (get_feature_vector(nb)["syllabic"] == "+") == src_syl, (
                f"Cross-syllabic Miller-Nicely pair: {src!r} -> {nb!r}"
            )
    rng = np.random.default_rng(99)
    for glide in ("w", "j"):
        for _ in range(20):
            c = sample_miller_nicely_confusion(glide, rng, inventory=SAMPLE_CONSONANTS + SAMPLE_VOWELS)
            assert get_feature_vector(c)["syllabic"] != "+"

    # 2. Liquid dissimilation remaps docked ToneAuto slot_id cleanly on syllabic sonorant!
    rr_tonal = WordForm(
        form_id="F_RR_TONAL",
        variety_id="L01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="S0", symbol="r", morph_id="M0", origin_etymon_id="ETY_RR"),
            SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_RR"),
            SegSlot(slot_id="S2", symbol="r", morph_id="M0", origin_etymon_id="ETY_RR"),
        ),
        morphs=(Morph(morph_id="M0", etymon_id="ETY_RR", role=MorphRole.ROOT),),
        tones=(
            ToneAuto(
                tone_id="T0",
                targets=("H",),
                docked_nucleus_slot_id="S2",
                surface_chao="⁵⁵",
                tone_category="T1",
            ),
        ),
        etymon_id="ETY_RR",
    )
    rr_entry = LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(rr_tonal,))
    # Also test sporadic mutation decoupled from leaf_word_noise_rate=0.0!
    decoupled_cfg = NoiseConfig(
        level=NoiseLevel.LIGHT_DEFAULT,
        leaf_word_noise_rate=0.0,
        lexical_diffusion_exception_rate=0.20,
        transcription_slip_rate=0.0,
        cognate_lumping_error_rate=0.0,
    )
    sp_res = apply_sporadic_branch_mutation(
        {"CONCEPT_001": rr_entry},
        decoupled_cfg,
        branch_id="N01->L01",
        step_order=1,
        time_from_root_ky=3.0,
        rng=rng,
        inventory=SAMPLE_CONSONANTS + SAMPLE_VOWELS,
        kind="liquid_dissimilation",
        target_concept_ids=["CONCEPT_001"],
    )
    assert "CONCEPT_001" in sp_res.affected_concept_ids
    mut_form = sp_res.lexemes["CONCEPT_001"].citation_forms[0]
    assert WordForm.model_validate(mut_form.model_dump()) == mut_form
    assert mut_form.tones[0].docked_nucleus_slot_id == mut_form.slots[2].slot_id
    assert mut_form.serialize_tokens() == ("r", "a", "l", "⁵⁵")

    # 3. transcription_slip_rate=0.0 suppresses leaf slips even when leaf_word_noise_rate=0.25!
    lex_50 = {
        f"CONCEPT_{i:03d}": LexemeEntry(
            concept_id=f"CONCEPT_{i:03d}",
            pos=PartOfSpeech.NOUN,
            citation_forms=(
                build_stem_word_form(
                    form_id=f"F_L01_C{i:03d}",
                    variety_id="L01",
                    concept_id=f"CONCEPT_{i:03d}",
                    etymon_id=f"ETY_{i:03d}",
                    segments=("p", "a", "t", "a"),
                    rng=rng,
                ),
            ),
        )
        for i in range(1, 51)
    }
    zero_slip_cfg = NoiseConfig(
        level=NoiseLevel.LIGHT_DEFAULT,
        leaf_word_noise_rate=0.25,
        lexical_diffusion_exception_rate=0.01,
        transcription_slip_rate=0.0,
        cognate_lumping_error_rate=0.0,
    )
    res_zero = apply_leaf_transcription_noise(
        lex_50,
        zero_slip_cfg,
        branch_id="N01->L01",
        step_order=2,
        time_from_root_ky=4.0,
        rng=rng,
        inventory=SAMPLE_CONSONANTS + SAMPLE_VOWELS,
    )
    assert res_zero.affected_form_ids == ()
    assert res_zero.edges == ()

    # Conversely, transcription_slip_rate=0.30 with leaf_word_noise_rate=0.0 fires slips!
    slip_only_cfg = NoiseConfig(
        level=NoiseLevel.LIGHT_DEFAULT,
        leaf_word_noise_rate=0.0,
        lexical_diffusion_exception_rate=0.0,
        transcription_slip_rate=0.30,
        cognate_lumping_error_rate=0.0,
    )
    res_slip = apply_leaf_transcription_noise(
        lex_50,
        slip_only_cfg,
        branch_id="N01->L01",
        step_order=3,
        time_from_root_ky=4.0,
        rng=rng,
        inventory=SAMPLE_CONSONANTS + SAMPLE_VOWELS,
    )
    assert len(res_slip.affected_form_ids) >= 5


def test_minor_guards_zero_rates_empty_affix_ccv_redup_and_level_tones() -> None:
    from conlang_cognate_generation.lexicon.initializer import _build_initial_tone_inventory
    from conlang_cognate_generation.lexicon.replacement import _extract_stem_only_form

    rng = np.random.default_rng(33)
    ccv_form = build_stem_word_form(
        form_id="F_CCV",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_PRATA",
        segments=("p", "r", "a", "t", "a"),
        rng=rng,
    )
    tmpls = build_paradigm_templates(
        MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        rng,
    )
    from conlang_cognate_generation.morphology.paradigms import inflect_stem

    par = inflect_stem(ccv_form, tmpls.for_pos(PartOfSpeech.NOUN), variety_id="N01", concept_id="CONCEPT_001")
    cit_f = next(c.form for c in par.cells if c.cell_id == par.citation_cell_id)
    lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(cit_f,), paradigm=par)}
    profs = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1
        )
    }

    # 1. subset_fraction == 0.0 shifts 0 concepts.
    cs_res = apply_citation_cell_shift(
        lex,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        rng=rng,
        subset_fraction=0.0,
    )
    assert cs_res.affected_concept_ids == ()

    # 2. Empty affix_segments=() returns cleanly with 0 changes.
    aff_res = apply_clade_affixation(
        lex,
        profs,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=1.0,
        rng=rng,
        role=MorphRole.PREFIX,
        affix_segments=(),
        target_concept_ids=["CONCEPT_001"],
    )
    assert aff_res.affected_concept_ids == ()

    # 3. fusion_probability <= 0.0 returns immediately even with target_concept_ids.
    fus_res = apply_boundary_fusion(
        lex,
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.0,
        rng=rng,
        fusion_probability=0.0,
        target_concept_ids=["CONCEPT_001"],
    )
    assert fus_res.affected_concept_ids == ()

    # 4. Partial CV- reduplication on CCV ("p r a t a") copies C1V ("p a"), NOT C2V ("r a")!
    red_res = apply_reduplication(
        lex,
        branch_id="N00->N01",
        step_order=4,
        time_from_root_ky=1.0,
        rng=rng,
        mode="partial_cv",
        target_concept_ids=["CONCEPT_001"],
    )
    red_toks = red_res.lexemes["CONCEPT_001"].citation_forms[0].serialize_tokens()
    assert red_toks[:3] == ("p", "a", "-")

    # 5. _extract_stem_only_form fallback when all slots belong to non-stem morph stays valid!
    suffix_only = WordForm(
        form_id="F_SUF_ONLY",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(SegSlot(slot_id="S0", symbol="a", morph_id="M_SUF"),),
        morphs=(
            Morph(morph_id="M_ROOT", etymon_id="ETY_R", role=MorphRole.ROOT),
            Morph(morph_id="M_SUF", etymon_id="ETY_S", role=MorphRole.SUFFIX),
        ),
        etymon_id="ETY_R",
    )
    extracted = _extract_stem_only_form(
        suffix_only, new_form_id="F_EXT_SAFE", variety_id="N01", concept_id="CONCEPT_001"
    )
    assert WordForm.model_validate(extracted.model_dump()) == extracted

    # 6. _build_initial_tone_inventory with max_targets_per_tbu=1 uses strictly level tones!
    rmap, tmap = _build_initial_tone_inventory(
        ProsodyToneConfig(initial_tonal=True, initial_tone_count=5, max_targets_per_tbu=1)
    )
    assert len(rmap) == 5 and len(set(rmap.values())) == 5
    for cat, chao in rmap.items():
        assert len(set(chao)) == 1  # Strictly level Chao tone (⁵⁵, ¹¹, ³³, ⁴⁴, ²²)
        assert len(tmap[cat]) == 1

    # 7. sample_concept_profiles enforces both NOUN and VERB without double-overwriting [-1]!
    from conlang_cognate_generation.lexicon.initializer import sample_concept_profiles
    from conlang_cognate_generation.priors.loader import ConceptPriorEntry, ConceptPriors

    synth_entries = tuple(
        ConceptPriorEntry(
            wold_id=f"W_{i}",
            concepticon_id=str(i),
            gloss=f"adj_{i}",
            pos_class=PartOfSpeech.ADJECTIVE,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
            core_list=True,
        )
        for i in range(10)
    ) + (
        ConceptPriorEntry(
            wold_id="W_N",
            concepticon_id="100",
            gloss="noun_0",
            pos_class=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
            core_list=False,
        ),
        ConceptPriorEntry(
            wold_id="W_V",
            concepticon_id="101",
            gloss="verb_0",
            pos_class=PartOfSpeech.VERB,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
            core_list=False,
        ),
    )
    synth_priors = ConceptPriors(
        schema_version="test",
        sources=("synthetic",),
        wold_concept_count=len(synth_entries),
        pos_class_distributions={},
        category_pair_family_weights={},
        clics3_clusters=(),
        cluster_adjacency={},
        concepts=synth_entries,
    )
    core_p, _, _ = sample_concept_profiles(
        LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        synth_priors,
        np.random.default_rng(1),
    )
    core_pos = {p.pos for p in core_p}
    assert PartOfSpeech.NOUN in core_pos and PartOfSpeech.VERB in core_pos


# ---------------------------------------------------------------------------
# Stage 2 (SynthPhylo v0.3): Multi-Class Paradigms, Grammaticalization,
# Root CV-Grammar / CLICS3 Init & Shift, Loan Repair, Marginal Phonemes,
# and Multi-Hop Wanderwörter
# ---------------------------------------------------------------------------


def test_v03_multiclass_paradigms_b3_contagion_and_migration() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=5,
            verb_paradigm_cells=5,
            num_inflectional_classes=3,
        ),
        lexicon=LexiconConfig(num_core_concepts=120, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(301).generator("proto_lexicon"),
    )
    core, _, tmpls = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(301).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    profiles = init.concept_profiles_by_id()

    # 1. 3-class template generation for NOUN/VERB vs 1-class for ADJECTIVE/FUNCTION.
    for pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
        pos_classes = tmpls.classes_for_pos(pos)
        assert tuple(t.class_id for t in pos_classes) == ("cls_major", "cls_minor", "cls_archaic")
        assert tmpls.for_pos(pos) == pos_classes[0]
        assert tmpls.for_pos_and_class(pos, "cls_archaic") == pos_classes[2]
        archaic_tpl = pos_classes[2]
        assert any(c.fusional_metaphony != "none" for c in archaic_tpl.cells if not c.is_citation)
        assert any(c.early_fuse for c in archaic_tpl.cells if not c.is_citation)
        # Non-colliding non-empty affixes across classes.
        affix_sets = [
            {c.segments for c in t.cells if not c.is_citation and c.segments}
            for t in pos_classes
        ]
        for i in range(len(affix_sets)):
            for j in range(i + 1, len(affix_sets)):
                assert affix_sets[i].isdisjoint(affix_sets[j])

    assert tuple(t.class_id for t in tmpls.classes_for_pos(PartOfSpeech.ADJECTIVE)) == ("cls_major",)
    assert tuple(t.class_id for t in tmpls.classes_for_pos(PartOfSpeech.FUNCTION)) == ("cls_major",)

    # 2. Stability-biased archaic core assignment: mean stability_gamma increases archaic < minor < major.
    gammas_by_cls: dict[str, list[float]] = {"cls_major": [], "cls_minor": [], "cls_archaic": []}
    for cid, ent in core.items():
        if ent.pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
            assert ent.paradigm is not None
            assert ent.paradigm.class_id in gammas_by_cls
            gammas_by_cls[ent.paradigm.class_id].append(profiles[cid].stability_gamma)

    assert all(len(v) >= 5 for v in gammas_by_cls.values())
    mean_archaic = sum(gammas_by_cls["cls_archaic"]) / len(gammas_by_cls["cls_archaic"])
    mean_minor = sum(gammas_by_cls["cls_minor"]) / len(gammas_by_cls["cls_minor"])
    mean_major = sum(gammas_by_cls["cls_major"]) / len(gammas_by_cls["cls_major"])
    assert mean_archaic < mean_minor < mean_major

    # 3. B3 extinct-affix segment nativization across ALL 3 classes.
    # Inject an extinct consonant "q" and extinct vowel "y" into one oblique cell per class.
    extinct_class_templates: dict[PartOfSpeech, tuple] = {}
    extinct_templates: dict[PartOfSpeech, object] = {}
    for pos, cls_tuple in tmpls.class_templates.items():
        mutated_classes = []
        for t in cls_tuple:
            new_cells = list(t.cells)
            if len(new_cells) >= 2:
                new_cells[1] = new_cells[1].model_copy(update={"segments": ("q", "y")})
            mutated_classes.append(t.model_copy(update={"cells": tuple(new_cells)}))
        extinct_class_templates[pos] = tuple(mutated_classes)
        extinct_templates[pos] = mutated_classes[0]

    tmpls_with_extinct = tmpls.model_copy(
        update={"templates": extinct_templates, "class_templates": extinct_class_templates}
    )
    live_inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s"),
        vowels=("a", "e", "i", "o", "u"),
    )
    adapted = adapt_paradigm_templates_to_inventory(tmpls_with_extinct, live_inv)
    live_set = set(live_inv.consonants) | set(live_inv.vowels)
    for pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
        adapted_classes = adapted.classes_for_pos(pos)
        assert len(adapted_classes) == 3
        assert adapted.for_pos(pos) == adapted_classes[0]
        for cls_tpl in adapted_classes:
            for cell in cls_tpl.cells:
                for seg in cell.segments:
                    assert seg in live_set
            assert "q" not in cls_tpl.cells[1].segments
            assert "y" not in cls_tpl.cells[1].segments
            assert cls_tpl.cells[1].segments[0] == "k"  # nearest articulatory consonant to "q"

    # 4. Class-contagion leveling boost (class_contagion_strength=3.0 > 0.0).
    # Focus on a single large class (NOUN cls_major) with induced allomorphy and uniform gamma.
    major_nouns = {
        cid: _induce_oblique_stem_allomorphy(ent)
        for cid, ent in core.items()
        if ent.pos is PartOfSpeech.NOUN
        and ent.paradigm is not None
        and ent.paradigm.class_id == "cls_major"
    }
    assert len(major_nouns) >= 20
    uniform_profiles = {
        cid: profiles[cid].model_copy(update={"stability_gamma": 1.0})
        for cid in major_nouns
    }

    leveled_zero = 0
    leveled_boost = 0
    contagion_events_seen = 0
    contagion_notes_seen = 0
    for trial in range(12):
        r0 = apply_analogical_leveling(
            major_nouns,
            uniform_profiles,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            rng=np.random.default_rng(700 + trial),
            leveling_probability=0.30,
            strategy="citation",
            class_contagion_strength=0.0,
        )
        r3 = apply_analogical_leveling(
            major_nouns,
            uniform_profiles,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            rng=np.random.default_rng(700 + trial),
            leveling_probability=0.30,
            strategy="citation",
            class_contagion_strength=3.0,
        )
        leveled_zero += len(r0.affected_concept_ids)
        leveled_boost += len(r3.affected_concept_ids)
        if r3.events and int(r3.events[0].details["contagion_boosted_count"]) > 0:
            contagion_events_seen += 1
            assert "noun:cls_major" in str(r3.events[0].details["leveled_classes"])
        contagion_notes_seen += sum(1 for e in r3.edges if ":contagion" in (e.note or ""))

    assert leveled_boost > leveled_zero
    assert contagion_events_seen >= 6
    assert contagion_notes_seen >= 6

    # 5. Inter-class productive migration (cls_minor -> cls_major and cls_archaic -> cls_major).
    minor_or_archaic = {
        cid: ent
        for cid, ent in core.items()
        if ent.pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB)
        and ent.paradigm is not None
        and ent.paradigm.class_id in ("cls_minor", "cls_archaic")
    }
    mig_profiles = {
        cid: profiles[cid].model_copy(update={"stability_gamma": 1.4})
        for cid in minor_or_archaic
    }
    mig_res = apply_analogical_leveling(
        minor_or_archaic,
        mig_profiles,
        branch_id="N00->N02",
        step_order=99,
        time_from_root_ky=2.0,
        rng=np.random.default_rng(555),
        leveling_probability=0.0,
        templates=tmpls,
        class_migration_rate_per_ky=8.0,
        dt_effective_ky=1.0,
        class_contagion_strength=2.0,
        available_vowels=SAMPLE_VOWELS,
        syllabify_fn=_dummy_syllabify,
    )
    assert len(mig_res.affected_concept_ids) >= 4
    assert mig_res.events
    assert int(mig_res.events[0].details["class_migrations_count"]) == len(mig_res.affected_concept_ids)

    mig_notes = {e.note for e in mig_res.edges}
    assert "class_migration:cls_minor->cls_major" in mig_notes
    assert "class_migration:cls_archaic->cls_major" in mig_notes
    assert all(e.tag is EdgeTag.ANALOGY for e in mig_res.edges)

    for cid in mig_res.affected_concept_ids:
        old_ent = minor_or_archaic[cid]
        new_ent = mig_res.lexemes[cid]
        assert old_ent.paradigm is not None and new_ent.paradigm is not None
        assert new_ent.paradigm.class_id == "cls_major"
        assert new_ent.paradigm.stem_etymon_id == old_ent.paradigm.stem_etymon_id
        assert new_ent.citation_forms[0].etymon_id == old_ent.citation_forms[0].etymon_id
        assert new_ent.paradigm.citation_cell_id == old_ent.paradigm.citation_cell_id


def test_v03_grammaticalization_of_free_roots_into_clade_affixes() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        cfg,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(302).generator("proto_lexicon"),
    )
    core, _, _ = initialize_paradigms(
        init,
        cfg.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(302).generator("morphology"),
        priors=priors,
    )
    profiles = init.concept_profiles_by_id()
    cv_grammar = SyllabificationGrammar(max_onset=1, max_coda=0)

    # Build explicit donor_lexemes with FUNCTION short root + NOUN longer root.
    func_donor_form = build_stem_word_form(
        form_id="F_DONOR_FUNC",
        variety_id="N01",
        concept_id="POOL_FUNC_01",
        etymon_id="ETY_DONOR_FUNC",
        segments=("k", "a", "t"),
        rng=np.random.default_rng(1),
    )
    long_noun_form = build_stem_word_form(
        form_id="F_DONOR_NOUN",
        variety_id="N01",
        concept_id="POOL_NOUN_02",
        etymon_id="ETY_DONOR_NOUN",
        segments=("p", "a", "t", "a", "k", "u"),
        rng=np.random.default_rng(2),
    )
    donor_lexemes = {
        "POOL_FUNC_01": LexemeEntry(
            concept_id="POOL_FUNC_01",
            pos=PartOfSpeech.FUNCTION,
            is_latent=True,
            citation_forms=(func_donor_form,),
        ),
        "POOL_NOUN_02": LexemeEntry(
            concept_id="POOL_NOUN_02",
            pos=PartOfSpeech.NOUN,
            is_latent=True,
            citation_forms=(long_noun_form,),
        ),
    }

    target_cids = sorted(core)[:4]
    for step_idx, role in enumerate((MorphRole.PREFIX, MorphRole.SUFFIX), start=1):
        res = apply_clade_affixation(
            core,
            profiles,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N01",
            step_order=step_idx,
            time_from_root_ky=1.5,
            rng=np.random.default_rng(400 + step_idx),
            role=role,
            target_concept_ids=target_cids,
            grammaticalization_probability=1.0,
            donor_lexemes=donor_lexemes,
            grammar=cv_grammar,
            syllabify_fn=syllabify_word,
        )
        assert res.events
        ev = res.events[0]
        assert ev.details["grammaticalized"] is True
        src_ety = ev.details["grammaticalized_from_etymon_id"]
        assert src_ety in ("ETY_DONOR_FUNC", "ETY_DONOR_NOUN")
        assert ev.details["grammaticalized_from_concept_id"] in ("POOL_FUNC_01", "POOL_NOUN_02")
        assert ev.details["grammaticalized_source_form"] in ("kat", "pataku")

        expected_affix_etymon = f"ETY_CLADE_AFFIX_N00_to_N01_{step_idx}"
        assert ev.details["affix_etymon_id"] == expected_affix_etymon

        # Vowel-final open affix reduction under max_onset=1, max_coda=0.
        affix_segs = tuple(str(ev.details["affix_segments"]).split())
        assert 1 <= len(affix_segs) <= 2
        assert get_feature_vector(affix_segs[-1])["syllabic"] == "+"
        if len(affix_segs) == 2:
            assert get_feature_vector(affix_segs[0])["syllabic"] == "-"

        for edge in res.edges:
            assert edge.tag is EdgeTag.AFFIX
            assert f":gram_from={src_ety}" in (edge.note or "")

        for cid in target_cids:
            cit = res.lexemes[cid].citation_forms[0]
            aff_morph = next(m for m in cit.morphs if m.role is role and m.etymon_id == expected_affix_etymon)
            aff_slots = tuple(s for s in cit.slots if s.morph_id == aff_morph.morph_id)
            assert tuple(s.symbol for s in aff_slots) == affix_segs

    # Verify FUNCTION + short (<=4 slots) weighting (6x over long non-FUNCTION) across 100 draws.
    func_picks = 0
    for trial in range(100):
        r_w = apply_clade_affixation(
            core,
            profiles,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N01",
            step_order=10 + trial,
            time_from_root_ky=1.5,
            rng=np.random.default_rng(1000 + trial),
            role=MorphRole.SUFFIX,
            target_concept_ids=[target_cids[0]],
            grammaticalization_probability=1.0,
            donor_lexemes=donor_lexemes,
            grammar=cv_grammar,
        )
        if r_w.events[0].details["grammaticalized_from_concept_id"] == "POOL_FUNC_01":
            func_picks += 1
    assert func_picks >= 75

    # Out-of-inventory donor falls back cleanly to grammar-valid phonotactic sampling.
    alien_form = build_stem_word_form(
        form_id="F_DONOR_ALIEN",
        variety_id="N01",
        concept_id="POOL_ALIEN",
        etymon_id="ETY_DONOR_ALIEN",
        segments=("q", "y", "x"),
        rng=np.random.default_rng(9),
    )
    res_fallback = apply_clade_affixation(
        core,
        profiles,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=200,
        time_from_root_ky=1.5,
        rng=np.random.default_rng(202),
        role=MorphRole.SUFFIX,
        target_concept_ids=[target_cids[0]],
        grammaticalization_probability=1.0,
        donor_lexemes={
            "POOL_ALIEN": LexemeEntry(
                concept_id="POOL_ALIEN",
                pos=PartOfSpeech.FUNCTION,
                is_latent=True,
                citation_forms=(alien_form,),
            )
        },
        grammar=cv_grammar,
    )
    assert res_fallback.events[0].details["grammaticalized"] is False
    fb_segs = tuple(str(res_fallback.events[0].details["affix_segments"]).split())
    assert 1 <= len(fb_segs) <= 2
    assert get_feature_vector(fb_segs[-1])["syllabic"] == "+"


def test_v03_cv_grammar_init_clics3_derivation_colex_and_core_colex_shift() -> None:
    priors = load_bundled_priors()
    cv_grammar = SyllabificationGrammar(max_onset=1, max_coda=0)

    # 1. Root CV-grammar init produces zero cluster/coda violations across core + pool.
    cfg_cv = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(
            num_core_concepts=40,
            latent_pool_multiplier=2,
            initial_derivation_rate=0.0,
            initial_colexification_rate=0.0,
        ),
    )
    init_cv = initialize_proto_lexicon(
        cfg_cv,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(303).generator("proto_lexicon"),
        grammar=cv_grammar,
        syllabify_fn=syllabify_word,
    )
    for ent in init_cv.all_lexemes().values():
        f = ent.citation_forms[0]
        assert find_phonotactic_violations(f.slots, f.boundaries, cv_grammar) == []
        for syl in f.syllables:
            assert len(syl.onset_slot_ids) <= 1
            assert syl.coda_slot_ids == ()

    # 2. initial_derivation_rate > 0: shared root etymon_id + '-' derivational affix, 100% distinct surfaces.
    cfg_deriv = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(
            num_core_concepts=50,
            latent_pool_multiplier=2,
            initial_derivation_rate=0.18,
            initial_colexification_rate=0.0,
        ),
    )
    init_deriv = initialize_proto_lexicon(
        cfg_deriv,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(304).generator("proto_lexicon"),
        grammar=cv_grammar,
        syllabify_fn=syllabify_word,
    )
    all_surfaces = [ent.citation_forms[0].serialize_tokens() for ent in init_deriv.all_lexemes().values()]
    assert len(all_surfaces) == len(set(all_surfaces))

    root_etymon_counts: dict[str, int] = {}
    for ent in init_deriv.core_lexicon.values():
        ety = ent.citation_forms[0].etymon_id
        root_etymon_counts[ety] = root_etymon_counts.get(ety, 0) + 1

    derived_entries = [
        ent
        for ent in init_deriv.core_lexicon.values()
        if any(m.etymon_id.startswith("ETY_DERIV_ROOT_") for m in ent.citation_forms[0].morphs)
    ]
    assert len(derived_entries) >= 5
    for d_ent in derived_entries:
        df = d_ent.citation_forms[0]
        assert any(b.symbol == "-" for b in df.boundaries)
        assert root_etymon_counts[df.etymon_id] >= 2
        assert find_phonotactic_violations(df.slots, df.boundaries, cv_grammar) == []

    # 3. initial_colexification_rate > 0: shared root etymon_id & stem across CLICS3-adjacent concepts + 100% coverage.
    cfg_colex = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(
            num_core_concepts=50,
            latent_pool_multiplier=2,
            initial_derivation_rate=0.0,
            initial_colexification_rate=0.16,
        ),
    )
    init_colex = initialize_proto_lexicon(
        cfg_colex,
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(305).generator("proto_lexicon"),
        grammar=cv_grammar,
    )
    attested_segs = {
        s.symbol
        for ent in init_colex.all_lexemes().values()
        for s in ent.citation_forms[0].slots
    }
    assert (set(SAMPLE_CONSONANTS) | set(SAMPLE_VOWELS)).issubset(attested_segs)

    by_ety: dict[str, list[str]] = {}
    for cid, ent in init_colex.core_lexicon.items():
        by_ety.setdefault(ent.citation_forms[0].etymon_id, []).append(cid)
    colex_groups = [cids for cids in by_ety.values() if len(cids) >= 2]
    assert len(colex_groups) >= 4
    colex_profiles = init_colex.concept_profiles_by_id()
    for grp in colex_groups:
        stem_seqs = {
            tuple(s.symbol for s in init_colex.core_lexicon[cid].citation_forms[0].slots)
            for cid in grp
        }
        assert len(stem_seqs) == 1
        p0 = colex_profiles[grp[0]]
        p1 = colex_profiles[grp[1]]
        adj = priors.concept.cluster_adjacency.get(str(p0.semantic_cluster_id), {})
        assert p0.semantic_cluster_id == p1.semantic_cluster_id or str(p1.semantic_cluster_id) in adj

    # 4. replace_single_concept with core_colex_shift_fraction=1.0 executes both colexification & derivation without pool retirement.
    core_p, pool_p, tmpls_p = initialize_paradigms(
        init_cv,
        cfg_cv.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(303).generator("morphology"),
        priors=priors,
    )
    cv_profiles = init_cv.concept_profiles_by_id()
    # Pick a target concept guaranteed to have a CLICS3-adjacent peer in core_p.
    adj_target = next(
        cid
        for cid, prof in sorted(cv_profiles.items())
        if not prof.is_latent
        and any(
            other_cid != cid
            and not other_prof.is_latent
            and (
                other_prof.semantic_cluster_id == prof.semantic_cluster_id
                or str(other_prof.semantic_cluster_id)
                in priors.concept.cluster_adjacency.get(str(prof.semantic_cluster_id), {})
            )
            for other_cid, other_prof in cv_profiles.items()
        )
    )
    shift_cfg = cfg_cv.lexicon.model_copy(update={"core_colex_shift_fraction": 1.0, "synonymy_rate": 0.0})

    observed_modes: set[str] = set()
    for trial in range(25):
        res = replace_single_concept(
            adj_target,
            core_p,
            pool_p,
            cv_profiles,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            variety_id="N01",
            branch_id="N00->N01",
            step_order=trial + 1,
            time_from_root_ky=1.0,
            lexicon_config=shift_cfg,
            rng=np.random.default_rng(800 + trial),
            priors=priors,
            paradigm_templates=tmpls_p,
            forced_mechanism="pool_shift",
            syllabify_fn=_dummy_syllabify,
        )
        assert res.events[0].details["mechanism"] == "core_colex_shift"
        assert res.retired_pool_ids == ()
        assert len(res.latent_pool) == len(pool_p)
        assert len(res.edges) == 1
        assert res.edges[0].tag is EdgeTag.SEM_SHIFT
        assert "core_colex_shift:" in (res.edges[0].note or "")

        mode = str(res.events[0].details["colex_mode"])
        observed_modes.add(mode)
        src_cid = str(res.events[0].details["source_core_concept_id"])
        src_ety = str(res.events[0].details["source_etymon_id"])
        new_cit = res.core_lexicon[adj_target].citation_forms[0]
        assert new_cit.etymon_id == src_ety
        assert src_cid != adj_target
        if mode == "derivation":
            deriv_ety = str(res.events[0].details["derivational_etymon_id"])
            assert deriv_ety.startswith("ETY_DERIV_")
            assert any(m.etymon_id == deriv_ety for m in new_cit.morphs)
            assert any(b.symbol == "-" for b in new_cit.boundaries)

    assert observed_modes == {"colexification", "derivation"}


def test_v03_loan_phonotactic_repair_marginal_phonemes_and_wanderwort_cascade() -> None:
    cv_grammar = SyllabificationGrammar(max_onset=1, max_coda=0)
    ccvc_donor = WordForm(
        form_id="F_DONOR_CCVC",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="D0", symbol="p", morph_id="DM0", origin_etymon_id="ETY_CCVC"),
            SegSlot(slot_id="D1", symbol="r", morph_id="DM0", origin_etymon_id="ETY_CCVC"),
            SegSlot(slot_id="D2", symbol="a", morph_id="DM0", origin_etymon_id="ETY_CCVC"),
            SegSlot(slot_id="D3", symbol="t", morph_id="DM0", origin_etymon_id="ETY_CCVC"),
        ),
        morphs=(Morph(morph_id="DM0", etymon_id="ETY_CCVC", role=MorphRole.ROOT),),
        etymon_id="ETY_CCVC",
    )
    native_recip = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(
            build_stem_word_form(
                form_id="F_RECIP_NAT",
                variety_id="N02",
                concept_id="CONCEPT_001",
                etymon_id="ETY_RECIP",
                segments=("m", "a"),
                rng=np.random.default_rng(1),
            ),
        ),
    )

    # 1. CCVC borrowed into CV grammar repaired cleanly under "epenthesis" and "deletion" with contiguous slices.
    for strategy in ("epenthesis", "deletion"):
        b_cfg = BorrowingConfig(phonotactic_repair_mode=strategy)
        ent, meta, edge, event = execute_borrowing_event(
            concept_id="CONCEPT_001",
            donor_form=ccvc_donor,
            recipient_entry=native_recip,
            recipient_variety_id="N02",
            recipient_branch_id="N00->N02",
            donor_branch_id="N00->N01",
            donor_node_id="N01",
            recipient_consonants=SAMPLE_CONSONANTS,
            recipient_vowels=SAMPLE_VOWELS,
            t_loan_ky=3.2,
            total_depth_ky=4.0,
            step_order=1,
            borrowing_config=b_cfg,
            recipient_grammar=cv_grammar,
            syllabify_fn=syllabify_word,
        )
        repaired_f = ent.citation_forms[0]
        assert find_phonotactic_violations(repaired_f.slots, repaired_f.boundaries, cv_grammar) == []
        assert meta.phonotactic_repairs >= 2
        assert meta.repair_strategy == strategy
        assert event.details["repair_strategy"] == strategy
        assert f"repaired={meta.phonotactic_repairs}:{strategy}" in (edge.note or "")
        slices = repaired_f.compute_morpheme_slices()
        assert len(slices) == 1
        _, start, end, toks = slices[0]
        assert (start, end) == (1, len(repaired_f.slots))
        assert len(toks) == len(repaired_f.slots)

    # Multi-morph CCVC + CVC repair preserves BoundarySlot indices and contiguous per-morph slices.
    multi_slots = (
        SegSlot(slot_id="MS0", symbol="p", morph_id="MM0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="MS1", symbol="r", morph_id="MM0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="MS2", symbol="a", morph_id="MM0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="MS3", symbol="t", morph_id="MM0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="MS4", symbol="k", morph_id="MM1", origin_etymon_id="ETY_R"),
        SegSlot(slot_id="MS5", symbol="a", morph_id="MM1", origin_etymon_id="ETY_R"),
        SegSlot(slot_id="MS6", symbol="n", morph_id="MM1", origin_etymon_id="ETY_R"),
    )
    multi_bounds = (
        BoundarySlot(boundary_id="MB0", symbol="+", after_slot_index=3, left_morph_id="MM0", right_morph_id="MM1"),
    )
    rep_slots, rep_bounds, n_rep, strat = repair_borrowed_stem_phonotactics(
        multi_slots,
        multi_bounds,
        cv_grammar,
        SAMPLE_VOWELS,
        form_id_fragment="F_MULTI",
        repair_mode="epenthesis",
    )
    assert n_rep >= 3 and strat == "epenthesis"
    assert find_phonotactic_violations(rep_slots, rep_bounds, cv_grammar) == []
    rep_wf = WordForm(
        form_id="F_MULTI_REPAIRED",
        variety_id="N02",
        concept_id="CONCEPT_001",
        slots=rep_slots,
        boundaries=rep_bounds,
        morphs=(
            Morph(morph_id="MM0", etymon_id="ETY_L", role=MorphRole.COMPOUND_STEM, is_borrowed=True),
            Morph(morph_id="MM1", etymon_id="ETY_R", role=MorphRole.ROOT, is_borrowed=True),
        ),
        etymon_id="ETY_CMPD",
    )
    multi_slices = rep_wf.compute_morpheme_slices()
    assert len(multi_slices) == 2
    assert multi_slices[0][0] == "MM0" and multi_slices[1][0] == "MM1"

    # 2. Prestige-gated marginal loan phoneme retention with strict per-word segment consistency.
    repeated_foreign_donor = WordForm(
        form_id="F_DONOR_QAQA",
        variety_id="N01",
        concept_id="CONCEPT_001",
        slots=(
            SegSlot(slot_id="Q0", symbol="q", morph_id="QM0", origin_etymon_id="ETY_QAQA"),
            SegSlot(slot_id="Q1", symbol="a", morph_id="QM0", origin_etymon_id="ETY_QAQA"),
            SegSlot(slot_id="Q2", symbol="q", morph_id="QM0", origin_etymon_id="ETY_QAQA"),
            SegSlot(slot_id="Q3", symbol="a", morph_id="QM0", origin_etymon_id="ETY_QAQA"),
        ),
        morphs=(Morph(morph_id="QM0", etymon_id="ETY_QAQA", role=MorphRole.ROOT),),
        etymon_id="ETY_QAQA",
    )
    marg_cfg = BorrowingConfig(nativize_segments=True, marginal_phoneme_import_prob=0.25)

    def _run_prestige_trials(donor_p: float, recip_p: float) -> int:
        imported_count = 0
        for trial in range(120):
            ent_m, meta_m, _, _ = execute_borrowing_event(
                concept_id="CONCEPT_001",
                donor_form=repeated_foreign_donor,
                recipient_entry=native_recip,
                recipient_variety_id="N02",
                recipient_branch_id="N00->N02",
                donor_branch_id="N00->N01",
                donor_node_id="N01",
                recipient_consonants=SAMPLE_CONSONANTS,
                recipient_vowels=SAMPLE_VOWELS,
                t_loan_ky=3.2,
                total_depth_ky=4.0,
                step_order=trial + 1,
                borrowing_config=marg_cfg,
                donor_prestige=donor_p,
                recipient_prestige=recip_p,
                contact_factor=1.0,
                rng=np.random.default_rng(1200 + trial),
            )
            syms = tuple(s.symbol for s in ent_m.citation_forms[0].slots)
            # Strict per-word consistency: either ("q","a","q","a") or ("k","a","k","a"), never mixed!
            assert syms in (("q", "a", "q", "a"), ("k", "a", "k", "a"))
            if syms == ("q", "a", "q", "a"):
                assert meta_m.imported_marginal_segments == ("q",)
                assert meta_m.nativized_segment_count == 0
                imported_count += 1
            else:
                assert meta_m.imported_marginal_segments == ()
                assert meta_m.nativized_segment_count == 2
        return imported_count

    high_prestige_imports = _run_prestige_trials(donor_p=3.0, recip_p=-1.0)
    low_prestige_imports = _run_prestige_trials(donor_p=-2.0, recip_p=2.0)
    assert high_prestige_imports >= 40
    assert low_prestige_imports <= 12
    assert high_prestige_imports > 3 * max(1, low_prestige_imports)

    # 3. Multi-hop Wanderwörter cascade in simulate_time_slice_borrowing.
    seed_h = SeedHierarchy(909)
    tree_cfg = TreeConfig(num_leaves=5, root_depth_ky=4.0, polytomy_probability=0.0)
    geo_cfg = GeographyRateConfig(
        domain_radius=1.5,
        island_jump_probability=0.0,
        contact_bandwidth=6.0,
    )
    ww_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(80.0),
        lognormal_sigma=0.01,
        spatial_decay_scale=8.0,
        external_substrate_rate_per_100_ky=0.0,
        wanderwort_relay_prob=1.0,
        phonotactic_repair_mode="epenthesis",
    )
    phylo = simulate_phylogeny(tree_cfg, seed_h)
    geo = simulate_geography(phylo, geo_cfg, seed_h, borrowing_config=ww_cfg)
    t_start, t_end = 3.0, 4.0
    causal_floor = 3.15
    active_edges = phylo.active_branches_at(3.5)
    assert len(active_edges) >= 3
    rec_edge = active_edges[0]

    ww_profiles: dict[str, ConceptProfile] = {}
    contemp_lex: dict[str, dict[str, LexemeEntry]] = {e.branch_id: {} for e in active_edges}
    for i in range(1, 21):
        cid = f"CONCEPT_{i:03d}"
        ww_profiles[cid] = ConceptProfile(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.80,  # >= 0.30 enables Wanderwort cascade
            semantic_cluster_id=1,
        )
        for b_idx, edge_b in enumerate(active_edges):
            segs = ("p", "r", "a", "t") if b_idx > 0 else ("m", "a", "t", "a")
            f_b = build_stem_word_form(
                form_id=f"F_{edge_b.child_id}_{cid}",
                variety_id=edge_b.child_id,
                concept_id=cid,
                etymon_id=f"ETY_{edge_b.child_id}_{cid}",
                segments=segs,
                rng=np.random.default_rng(100 * i + b_idx),
            )
            contemp_lex[edge_b.branch_id][cid] = LexemeEntry(
                concept_id=cid,
                pos=PartOfSpeech.NOUN,
                citation_forms=(f_b,),
            )

    peer_grammars = {e.branch_id: cv_grammar for e in active_edges}
    ww_res = simulate_time_slice_borrowing(
        recipient_branch_id=rec_edge.branch_id,
        recipient_variety_id=rec_edge.child_id,
        recipient_lexicon=contemp_lex[rec_edge.branch_id],
        contemporaneous_lexicons=contemp_lex,
        concept_profiles=ww_profiles,
        geography=geo,
        borrowing_config=ww_cfg,
        branch_baseline_b100=80.0,
        t_start_ky=t_start,
        t_end_ky=t_end,
        step_order_start=1,
        recipient_consonants=SAMPLE_CONSONANTS,
        recipient_vowels=SAMPLE_VOWELS,
        rng=np.random.default_rng(4242),
        recipient_grammar=cv_grammar,
        peer_grammars_by_branch=peer_grammars,
        min_t_by_branch={rec_edge.branch_id: causal_floor},
        syllabify_fn=syllabify_word,
    )

    assert len(ww_res.relayed_loan_records) >= 1
    assert ww_res.all_loan_records == ww_res.loan_records + ww_res.relayed_loan_records
    assert ww_res.all_edges == ww_res.edges + ww_res.relayed_edges
    assert ww_res.all_events == ww_res.events + ww_res.relayed_events

    hop0_by_chain = {
        rec.wanderwort_chain_id: rec
        for rec in ww_res.loan_records
        if rec.wanderwort_chain_id is not None
    }
    assert len(hop0_by_chain) >= 1
    for cid_chain, rec0 in hop0_by_chain.items():
        assert rec0.wanderwort_hop == 0
        assert rec0.t_loan_ky >= causal_floor
        chain_relays = sorted(
            (r for r in ww_res.relayed_loan_records if r.wanderwort_chain_id == cid_chain),
            key=lambda r: r.wanderwort_hop,
        )
        assert len(chain_relays) >= 1
        prev_t = rec0.t_loan_ky
        prev_hop = 0
        for r_hop in chain_relays:
            assert r_hop.wanderwort_hop == prev_hop + 1
            assert r_hop.t_loan_ky > prev_t
            assert r_hop.t_loan_ky <= t_end
            relayed_ent = ww_res.relayed_lexicon_updates[r_hop.recipient_branch_id][r_hop.concept_id]
            relayed_f = relayed_ent.citation_forms[0]
            assert relayed_f.is_loan is True
            assert find_phonotactic_violations(relayed_f.slots, relayed_f.boundaries, cv_grammar) == []
            prev_t = r_hop.t_loan_ky
            prev_hop = r_hop.wanderwort_hop


def test_v03_remediation_b1a_s1_s3_m6_m8_m9() -> None:
    """v0.3 audit regressions: S1 pruned marginal segments, M6 noisy-donor guard, M9 epenthetic ID safety, S3 WORD_CULMINATIVE t=0 derivation, B1a CRN factory isolation, and M8 grammar fallback."""
    from conlang_cognate_generation.schemas.common import AffixTonePolicy, ToneDomain

    # --- S1: Deleted marginal loan phonemes pruned from metadata, edge.note, and event.details ---
    donor_form = build_stem_word_form(
        form_id="F_DONOR_S1",
        variety_id="N02",
        concept_id="CONCEPT_001",
        etymon_id="ETY_D",
        segments=("k", "a", "θ"),
        rng=np.random.default_rng(1),
    )
    recip_form = build_stem_word_form(
        form_id="F_RECIP_S1",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_R",
        segments=("p", "a"),
        rng=np.random.default_rng(2),
    )
    recip_entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(recip_form,),
    )
    cv_gram = SyllabificationGrammar(max_onset=1, max_coda=0)
    bor_del_cfg = BorrowingConfig(
        enabled=True,
        marginal_phoneme_import_prob=0.75,
        phonotactic_repair_mode="deletion",
    )
    upd_s1, meta_s1, edge_s1, ev_s1 = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=donor_form,
        recipient_entry=recip_entry,
        recipient_variety_id="N01",
        recipient_branch_id="N00->N01",
        donor_branch_id="N00->N02",
        donor_node_id="N02",
        recipient_consonants=("p", "t", "k", "m", "n", "s"),
        recipient_vowels=("a", "i", "u"),
        t_loan_ky=1.5,
        total_depth_ky=4.0,
        step_order=1,
        borrowing_config=bor_del_cfg,
        recipient_grammar=cv_gram,
        donor_prestige=2.5,
        recipient_prestige=-2.0,
        contact_factor=1.2,
        rng=np.random.default_rng(7),
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    final_syms = tuple(s.symbol for s in upd_s1.citation_forms[0].slots)
    assert final_syms == ("k", "a")
    assert meta_s1.imported_marginal_segments == ()
    assert ev_s1.details["imported_marginal_segments"] is None
    assert "marginal=" not in (edge_s1.note or "")

    # Positive check: when repair is epenthesis, surviving marginal segment θ IS preserved.
    bor_ep_cfg = BorrowingConfig(
        enabled=True,
        marginal_phoneme_import_prob=0.75,
        phonotactic_repair_mode="epenthesis",
    )
    upd_ep, meta_ep, edge_ep, ev_ep = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=donor_form,
        recipient_entry=recip_entry,
        recipient_variety_id="N01",
        recipient_branch_id="N00->N01",
        donor_branch_id="N00->N02",
        donor_node_id="N02",
        recipient_consonants=("p", "t", "k", "m", "n", "s"),
        recipient_vowels=("a", "i", "u"),
        t_loan_ky=1.5,
        total_depth_ky=4.0,
        step_order=2,
        borrowing_config=bor_ep_cfg,
        recipient_grammar=cv_gram,
        donor_prestige=2.5,
        recipient_prestige=-2.0,
        contact_factor=1.2,
        rng=np.random.default_rng(7),
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    assert "θ" in tuple(s.symbol for s in upd_ep.citation_forms[0].slots)
    assert meta_ep.imported_marginal_segments == ("θ",)
    assert ev_ep.details["imported_marginal_segments"] == "θ"
    assert "marginal=θ" in (edge_ep.note or "")

    # --- M6: Noisy donor forms NEVER import marginal phonemes ---
    noisy_donor = donor_form.model_copy(update={"has_noise": True})
    for seed_m6 in range(10):
        upd_m6, meta_m6, edge_m6, ev_m6 = execute_borrowing_event(
            concept_id="CONCEPT_001",
            donor_form=noisy_donor,
            recipient_entry=recip_entry,
            recipient_variety_id="N01",
            recipient_branch_id="N00->N01",
            donor_branch_id="N00->N02",
            donor_node_id="N02",
            recipient_consonants=("p", "t", "k", "m", "n", "s"),
            recipient_vowels=("a", "i", "u"),
            t_loan_ky=1.5,
            total_depth_ky=4.0,
            step_order=3 + seed_m6,
            borrowing_config=bor_ep_cfg,
            recipient_grammar=cv_gram,
            donor_prestige=2.5,
            recipient_prestige=-2.0,
            contact_factor=1.5,
            rng=np.random.default_rng(seed_m6),
            syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
        )
        assert meta_m6.imported_marginal_segments == ()
        assert ev_m6.details["imported_marginal_segments"] is None
        assert "marginal=" not in (edge_m6.note or "")
        assert "θ" not in tuple(s.symbol for s in upd_m6.citation_forms[0].slots)
        # Propagate donor_form.has_noise so multi-hop loans from a noisy donor cannot
        # import noise-induced marginal phonemes or violate clean-concept CRN invariance.
        assert upd_m6.citation_forms[0].has_noise is True

    # --- M9: _insert_epenthetic guards against pre-existing S_<frag>_ep0 slot_id collisions ---
    colliding_slots = (
        SegSlot(slot_id="S_F_COLL_ep0", symbol="p", morph_id="M0", origin_etymon_id="ETY_0"),
        SegSlot(slot_id="S_F_COLL_1", symbol="t", morph_id="M0", origin_etymon_id="ETY_0"),
        SegSlot(slot_id="S_F_COLL_2", symbol="a", morph_id="M0", origin_etymon_id="ETY_0"),
    )
    rep_slots, _, rep_cnt, rep_strat = repair_borrowed_stem_phonotactics(
        colliding_slots,
        (),
        cv_gram,
        ("a", "i", "u"),
        form_id_fragment="F_COLL",
        repair_mode="epenthesis",
    )
    assert rep_cnt == 1
    assert rep_strat == "epenthesis"
    rep_ids = [s.slot_id for s in rep_slots]
    assert len(rep_ids) == len(set(rep_ids))
    assert "S_F_COLL_ep0" in rep_ids
    assert "S_F_COLL_ep1" in rep_ids

    # --- S3: t=0 CLICS3 derivation respects ToneDomain.WORD_CULMINATIVE & WORD_MELODY ---
    priors = load_bundled_priors()
    for dom in (ToneDomain.WORD_CULMINATIVE, ToneDomain.WORD_MELODY):
        cfg_s3 = SimulationConfig(
            seed=7,
            lexicon=LexiconConfig(
                num_core_concepts=30,
                latent_pool_multiplier=1,
                initial_derivation_rate=0.25,
                initial_colexification_rate=0.0,
            ),
            prosody_tone=ProsodyToneConfig(
                initial_tonal=True,
                initial_tone_count=2,
                affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
            ),
        )
        inv_s3 = PhonemeInventory(
            consonants=("p", "t", "k", "m", "n", "s", "l", "r"),
            vowels=("a", "i", "u", "e", "o"),
            is_tonal=True,
            tone_categories=("H", "L"),
            tone_realization_map={"H": "⁵", "L": "¹"},
            tone_domain=dom,
            affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        )
        init_s3 = initialize_proto_lexicon(
            cfg_s3,
            priors,
            inv_s3.consonants,
            inv_s3.vowels,
            np.random.default_rng(7),
            root_variety_id="N00",
            inventory=inv_s3,
            syllabify_fn=syllabify_word,
        )
        derived_cids = [
            cid
            for cid, ent in init_s3.core_lexicon.items()
            if any(
                m.role in (MorphRole.PREFIX, MorphRole.SUFFIX)
                for m in ent.citation_forms[0].morphs
            )
        ]
        assert len(derived_cids) >= 1
        if dom is ToneDomain.WORD_CULMINATIVE:
            for cid, ent in init_s3.core_lexicon.items():
                f0 = ent.citation_forms[0]
                assert len(f0.tones) <= 1, (
                    f"{cid} violated WORD_CULMINATIVE <=1 tone invariant: {f0.serialize_tokens()}"
                )
        else:
            # WORD_MELODY: derived forms never append an extra derivational affix tone.
            for ent in init_s3.core_lexicon.values():
                f0 = ent.citation_forms[0]
                assert not any(t.tone_id.endswith("_deriv") for t in f0.tones)

    # --- B1a unit check: concept_rng_factory isolates Concept B from Concept A stem perturbation ---
    seeds_b1a = SeedHierarchy(909)
    morph_cfg = MorphologyConfig(
        profile=MorphologyProfile.FUSIONAL,
        num_inflectional_classes=2,
        class_migration_rate_per_ky=0.5,
    )
    tpl_set = build_paradigm_templates(
        morph_cfg,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(11),
        priors=priors,
    )
    init_b1a = initialize_proto_lexicon(
        SimulationConfig(seed=11, lexicon=LexiconConfig(num_core_concepts=12, latent_pool_multiplier=1)),
        priors,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(11),
        root_variety_id="N00",
        syllabify_fn=syllabify_word,
    )
    core_a, _, tpl_set = initialize_paradigms(
        init_b1a,
        morph_cfg,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(12),
        priors=priors,
        syllabify_fn=syllabify_word,
    )
    profs_b1a = init_b1a.concept_profiles_by_id()
    # Perturb ONE noun's first non-citation cell to create stem allomorphy on Concept A only.
    noun_cids = sorted(
        c for c, e in core_a.items() if e.pos is PartOfSpeech.NOUN and e.paradigm is not None and len(e.paradigm.cells) >= 2
    )
    assert len(noun_cids) >= 2
    target_a = noun_cids[0]
    core_b = dict(core_a)
    ent_a = core_b[target_a]
    assert ent_a.paradigm is not None
    mut_cells = []
    for c_idx, cell in enumerate(ent_a.paradigm.cells):
        if c_idx == 1:
            new_sl = tuple(
                s.model_copy(update={"symbol": "b" if s.symbol == "p" else ("p" if i == 0 else s.symbol)})
                for i, s in enumerate(cell.form.slots)
            )
            mut_cells.append(cell.model_copy(update={"form": cell.form.model_copy(update={"slots": new_sl})}))
        else:
            mut_cells.append(cell)
    core_b[target_a] = ent_a.model_copy(
        update={"paradigm": ent_a.paradigm.model_copy(update={"cells": tuple(mut_cells)})}
    )

    factory = lambda op_tag, cid: seeds_b1a.derive("morphology", "N00->N01", "lvl_0", op_tag, cid)
    res_a = apply_analogical_leveling(
        core_a,
        profs_b1a,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        rng=seeds_b1a.branch_generator("morphology", "N00->N01", subkey="lvl_0"),
        leveling_rate_per_ky=0.5,
        dt_effective_ky=1.0,
        templates=tpl_set,
        class_migration_rate_per_ky=0.6,
        class_contagion_strength=0.0,
        syllabify_fn=syllabify_word,
        concept_rng_factory=factory,
    )
    res_b = apply_analogical_leveling(
        core_b,
        profs_b1a,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        rng=seeds_b1a.branch_generator("morphology", "N00->N01", subkey="lvl_0"),
        leveling_rate_per_ky=0.5,
        dt_effective_ky=1.0,
        templates=tpl_set,
        class_migration_rate_per_ky=0.6,
        class_contagion_strength=0.0,
        syllabify_fn=syllabify_word,
        concept_rng_factory=factory,
    )
    for other_cid in sorted(core_a):
        if other_cid == target_a:
            continue
        assert res_a.lexemes[other_cid].citation_forms[0].serialize_tokens() == (
            res_b.lexemes[other_cid].citation_forms[0].serialize_tokens()
        )
        par_a = res_a.lexemes[other_cid].paradigm
        par_b = res_b.lexemes[other_cid].paradigm
        assert (par_a.class_id if par_a else None) == (par_b.class_id if par_b else None)

    # --- M8: apply_reduplication & apply_boundary_fusion forward grammar when syllabify_fn=None ---
    strict_cv = SyllabificationGrammar(max_onset=2, max_coda=0, sonority_sequencing=False)
    form_m8 = syllabify_word(
        WordForm(
            form_id="F_M8_BASE",
            variety_id="N01",
            concept_id="CONCEPT_001",
            cell_id="citation",
            slots=(
                SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="E0"),
                SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="E0"),
                SegSlot(slot_id="S2", symbol="t", morph_id="M1", origin_etymon_id="E1"),
                SegSlot(slot_id="S3", symbol="r", morph_id="M1", origin_etymon_id="E1"),
                SegSlot(slot_id="S4", symbol="a", morph_id="M1", origin_etymon_id="E1"),
            ),
            boundaries=(
                BoundarySlot(
                    boundary_id="B0",
                    symbol="-",
                    after_slot_index=1,
                    left_morph_id="M0",
                    right_morph_id="M1",
                ),
            ),
            morphs=(
                Morph(morph_id="M0", etymon_id="E0", role=MorphRole.ROOT),
                Morph(morph_id="M1", etymon_id="E1", role=MorphRole.SUFFIX),
            ),
            etymon_id="E0",
        ),
        grammar=strict_cv,
    )
    lex_m8 = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(form_m8,))}
    res_fus = apply_boundary_fusion(
        lex_m8,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        rng=np.random.default_rng(1),
        fusion_probability=1.0,
        target_concept_ids=("CONCEPT_001",),
        syllabify_fn=None,
        grammar=strict_cv,
    )
    fused_f = res_fus.lexemes["CONCEPT_001"].citation_forms[0]
    assert all(len(syl.coda_slot_ids) == 0 for syl in fused_f.syllables)

    res_red = apply_reduplication(
        lex_m8,
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(2),
        mode="partial_cv",
        target_concept_ids=("CONCEPT_001",),
        syllabify_fn=None,
        grammar=strict_cv,
    )
    redup_f = res_red.lexemes["CONCEPT_001"].citation_forms[0]
    assert all(len(syl.coda_slot_ids) == 0 for syl in redup_f.syllables)


# ---------------------------------------------------------------------------
# v0.4 Diachronic Morphological Feature Evolution, E-I Balance & Cell Pressure
# ---------------------------------------------------------------------------


def test_v04_canonical_1_to_12_feature_catalog_and_paradigm_validation() -> None:
    """Verify 1..12 Noun/VerbFeatureState bijection, legacy 4-6 prefix parity, and 12-cell validation."""
    from conlang_cognate_generation.morphology.paradigms import (
        NOUN_CELL_SPECS,
        NOUN_FEATURE_CATALOG,
        VERB_CELL_SPECS,
        VERB_FEATURE_CATALOG,
        NounFeatureState,
        VerbFeatureState,
    )
    from conlang_cognate_generation.schemas.word_state import InflectionalParadigm

    # 1. Exact 1..12 bijection for NounFeatureState & VerbFeatureState
    for k in range(1, 13):
        ns = NounFeatureState.for_cell_count(k)
        n_cells = ns.active_cell_ids()
        assert len(n_cells) == k
        assert len(set(n_cells)) == k
        assert all(cid in NOUN_FEATURE_CATALOG for cid in n_cells)
        assert NounFeatureState.from_cell_ids(n_cells) == ns

        vs = VerbFeatureState.for_cell_count(k)
        v_cells = vs.active_cell_ids()
        assert len(v_cells) == k
        assert len(set(v_cells)) == k
        assert all(cid in VERB_FEATURE_CATALOG for cid in v_cells)
        assert VerbFeatureState.from_cell_ids(v_cells) == vs

    # 2. Legacy 4..6 prefix parity with NOUN_CELL_SPECS / VERB_CELL_SPECS
    for k in (4, 5, 6):
        assert NounFeatureState.for_cell_count(k).active_cell_ids() == tuple(
            spec[0] for spec in NOUN_CELL_SPECS[:k]
        )
        assert VerbFeatureState.for_cell_count(k).active_cell_ids() == tuple(
            spec[0] for spec in VERB_CELL_SPECS[:k]
        )

    # 3. build_paradigm_templates generates 1..12 cells and preserves feature state through adaptation
    priors = load_bundled_priors()
    iso_tmpl = build_paradigm_templates(
        MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
        ),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(101),
        priors=priors,
    )
    assert [c.cell_id for c in iso_tmpl.for_pos(PartOfSpeech.NOUN).cells] == ["citation"]
    assert [c.cell_id for c in iso_tmpl.for_pos(PartOfSpeech.VERB).cells] == ["citation"]
    assert iso_tmpl.noun_features == NounFeatureState.for_cell_count(1)
    assert iso_tmpl.verb_features == VerbFeatureState.for_cell_count(1)

    for k in (2, 4, 6, 8, 10, 12):
        m_cfg = MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=k,
            verb_paradigm_cells=k,
            max_paradigm_cells=max(10, k),
            num_inflectional_classes=2,
        )
        tset = build_paradigm_templates(
            m_cfg,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            np.random.default_rng(100 + k),
            priors=priors,
        )
        assert len(tset.for_pos(PartOfSpeech.NOUN).cells) == k
        assert len(tset.for_pos(PartOfSpeech.VERB).cells) == k
        assert tuple(c.cell_id for c in tset.for_pos(PartOfSpeech.NOUN).cells) == (
            NounFeatureState.for_cell_count(k).active_cell_ids()
        )
        assert tuple(c.cell_id for c in tset.for_pos(PartOfSpeech.VERB).cells) == (
            VerbFeatureState.for_cell_count(k).active_cell_ids()
        )

    # adapt_paradigm_templates_to_inventory preserves noun_features, verb_features & retired_cells
    t12 = build_paradigm_templates(
        MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=12,
            verb_paradigm_cells=12,
            max_paradigm_cells=12,
        ),
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        np.random.default_rng(212),
        priors=priors,
    ).model_copy(update={"retired_cells": {PartOfSpeech.NOUN: ("ins_sg",)}})
    small_inv = PhonemeInventory(consonants=SAMPLE_CONSONANTS[:8], vowels=SAMPLE_VOWELS[:3])
    adapted = adapt_paradigm_templates_to_inventory(t12, small_inv)
    assert adapted.noun_features == t12.noun_features
    assert adapted.verb_features == t12.verb_features
    assert adapted.retired_cells == {PartOfSpeech.NOUN: ("ins_sg",)}

    # 4. InflectionalParadigm validates and round-trips JSON at full 12-cell scale
    cfg12 = SimulationConfig(
        seed=404,
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=12,
            verb_paradigm_cells=12,
            max_paradigm_cells=12,
            num_inflectional_classes=2,
        ),
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=1),
    )
    init12 = initialize_proto_lexicon(
        cfg12, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(404).generator("proto_lexicon")
    )
    core12, _, _ = initialize_paradigms(
        init12,
        cfg12.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(404).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    nouns12 = [e for e in core12.values() if e.pos is PartOfSpeech.NOUN]
    verbs12 = [e for e in core12.values() if e.pos is PartOfSpeech.VERB]
    assert len(nouns12) >= 2 and len(verbs12) >= 2
    for ent in nouns12 + verbs12:
        assert ent.paradigm is not None
        assert len(ent.paradigm.cells) == 12
        assert InflectionalParadigm.model_validate_json(ent.paradigm.model_dump_json()) == ent.paradigm


def test_v04_ei_complexity_metrics_and_hazard_modulation() -> None:
    """Verify E-score monotonicity, I-score entropy+allomorphy sensitivity, and E-I hazard coupling."""
    from conlang_cognate_generation.morphology.paradigms import (
        apply_paradigm_feature_evolution,
        compute_pos_ei_complexity,
    )

    priors = load_bundled_priors()
    base_cfg = SimulationConfig(
        seed=501,
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        base_cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(501).generator("proto_lexicon")
    )

    # 1. e_score increases monotonically with cell count across 1..12
    e_scores: dict[int, float] = {}
    for k in (1, 2, 4, 6, 8, 10, 12):
        m_cfg = (
            MorphologyConfig(
                profile=MorphologyProfile.ISOLATING,
                noun_paradigm_cells=1,
                verb_paradigm_cells=1,
            )
            if k == 1
            else MorphologyConfig(
                profile=MorphologyProfile.AGGLUTINATIVE,
                noun_paradigm_cells=k,
                verb_paradigm_cells=k,
                max_paradigm_cells=max(10, k),
                num_inflectional_classes=1,
            )
        )
        core_k, _, tmpl_k = initialize_paradigms(
            init,
            m_cfg,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            np.random.default_rng(500 + k),
            priors=priors,
            syllabify_fn=_dummy_syllabify,
        )
        m = compute_pos_ei_complexity(core_k, tmpl_k, PartOfSpeech.NOUN)
        assert m.num_cells == k
        e_scores[k] = m.e_score

    assert e_scores[1] == 0.0
    assert e_scores[2] == 0.0
    assert e_scores[2] < e_scores[4] < e_scores[6] < e_scores[8] < e_scores[10] < e_scores[12]

    # 2. i_score tracks class Shannon entropy AND stem allomorphy rate
    m1_cfg = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=4,
        verb_paradigm_cells=4,
        num_inflectional_classes=1,
    )
    m3_cfg = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=4,
        verb_paradigm_cells=4,
        num_inflectional_classes=3,
    )
    core_1cls, _, tmpl_1cls = initialize_paradigms(
        init, m1_cfg, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(601), priors=priors
    )
    core_3cls, _, tmpl_3cls = initialize_paradigms(
        init, m3_cfg, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(601), priors=priors
    )
    # Assign balanced 3-class distribution across nouns for clean entropy contrast
    noun_cids = sorted(cid for cid, e in core_3cls.items() if e.pos is PartOfSpeech.NOUN and e.paradigm)
    assert len(noun_cids) >= 6
    cls_names = ("cls_major", "cls_minor", "cls_archaic")
    balanced_3cls = dict(core_3cls)
    for idx, cid in enumerate(noun_cids):
        ent = balanced_3cls[cid]
        assert ent.paradigm is not None
        balanced_3cls[cid] = ent.model_copy(
            update={"paradigm": ent.paradigm.model_copy(update={"class_id": cls_names[idx % 3]})}
        )

    met_low_i = compute_pos_ei_complexity(core_1cls, tmpl_1cls, PartOfSpeech.NOUN)
    met_3cls = compute_pos_ei_complexity(balanced_3cls, tmpl_3cls, PartOfSpeech.NOUN)
    assert met_low_i.class_entropy == pytest.approx(0.0)
    assert met_3cls.class_entropy > 1.0
    assert met_3cls.i_score > met_low_i.i_score + 0.45

    allomorphic_3cls = {
        cid: (_induce_oblique_stem_allomorphy(ent) if ent.pos is PartOfSpeech.NOUN else ent)
        for cid, ent in balanced_3cls.items()
    }
    met_high_i = compute_pos_ei_complexity(allomorphic_3cls, tmpl_3cls, PartOfSpeech.NOUN)
    assert met_high_i.stem_allomorphy_rate == pytest.approx(1.0)
    assert met_high_i.stem_allomorphy_rate > met_3cls.stem_allomorphy_rate
    assert met_high_i.i_score > met_3cls.i_score + 0.20

    # 3. High i_score suppresses feature gain under E-I coupling
    gain_only_cfg = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=4,
        verb_paradigm_cells=4,
        paradigm_evolution_enabled=True,
        feature_gain_rate_per_ky=0.80,
        feature_loss_rate_per_ky=0.0,
        max_paradigm_cells=10,
        e_i_coupling_strength=1.4,
    )
    low_i_gains = 0
    high_i_gains = 0
    n_trials = 40
    for trial in range(n_trials):
        r_lo = apply_paradigm_feature_evolution(
            core_1cls,
            tmpl_1cls,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            dt_effective_ky=1.0,
            morphology_config=gain_only_cfg,
            rng=np.random.default_rng(7000 + trial),
            target_pos=PartOfSpeech.NOUN,
        )
        r_hi = apply_paradigm_feature_evolution(
            allomorphic_3cls,
            tmpl_3cls,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            dt_effective_ky=1.0,
            morphology_config=gain_only_cfg,
            rng=np.random.default_rng(7000 + trial),
            target_pos=PartOfSpeech.NOUN,
        )
        if any(e.details.get("operation") == "paradigm_feature_gain" for e in r_lo.events):
            low_i_gains += 1
        if any(e.details.get("operation") == "paradigm_feature_gain" for e in r_hi.events):
            high_i_gains += 1
    assert low_i_gains > high_i_gains + 5, (
        f"Expected high i_score to suppress feature gain: low_i={low_i_gains}, high_i={high_i_gains}"
    )

    # 4. Homophonous eroded cells accelerate peripheral-first feature loss
    eroded_lex = dict(core_1cls)
    for cid, ent in core_1cls.items():
        if ent.pos is not PartOfSpeech.NOUN or ent.paradigm is None:
            continue
        par = ent.paradigm
        cit_cell = next(c for c in par.cells if c.cell_id == par.citation_cell_id)
        new_cells = []
        for cell in par.cells:
            if cell.cell_id == "loc_sg":
                # Make loc_sg surface-identical to citation nom_sg (complete affix erosion)
                hom_form = cit_cell.form.model_copy(
                    update={"form_id": cell.form.form_id, "cell_id": "loc_sg"}
                )
                new_cells.append(cell.model_copy(update={"form": hom_form}))
            else:
                new_cells.append(cell)
        eroded_lex[cid] = ent.model_copy(
            update={"paradigm": par.model_copy(update={"cells": tuple(new_cells)})}
        )

    met_eroded = compute_pos_ei_complexity(eroded_lex, tmpl_1cls, PartOfSpeech.NOUN)
    assert "loc_sg" in met_eroded.eroded_cell_ids
    assert met_eroded.homophonous_cell_fraction > 0.0

    loss_only_cfg = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=4,
        verb_paradigm_cells=4,
        paradigm_evolution_enabled=True,
        feature_gain_rate_per_ky=0.0,
        feature_loss_rate_per_ky=0.35,
        e_i_coupling_strength=0.9,
    )
    clean_losses = 0
    eroded_losses = 0
    eroded_dropped_loc = 0
    for trial in range(n_trials):
        r_cl = apply_paradigm_feature_evolution(
            core_1cls,
            tmpl_1cls,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N02",
            step_order=trial,
            time_from_root_ky=1.0,
            dt_effective_ky=1.0,
            morphology_config=loss_only_cfg,
            rng=np.random.default_rng(8000 + trial),
            target_pos=PartOfSpeech.NOUN,
        )
        r_er = apply_paradigm_feature_evolution(
            eroded_lex,
            tmpl_1cls,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N02",
            step_order=trial,
            time_from_root_ky=1.0,
            dt_effective_ky=1.0,
            morphology_config=loss_only_cfg,
            rng=np.random.default_rng(8000 + trial),
            target_pos=PartOfSpeech.NOUN,
        )
        if any(e.details.get("operation") == "paradigm_feature_loss" for e in r_cl.events):
            clean_losses += 1
        for ev in r_er.events:
            if ev.details.get("operation") == "paradigm_feature_loss":
                eroded_losses += 1
                if "loc_sg" in str(ev.details.get("removed_cells", "")) and ev.details.get(
                    "homophonous_triggered"
                ):
                    eroded_dropped_loc += 1

    assert eroded_losses > clean_losses + 4, (
        f"Expected homophonous eroded cell to accelerate feature loss: eroded={eroded_losses}, clean={clean_losses}"
    )
    assert eroded_dropped_loc >= max(1, eroded_losses // 2)


def test_v04_paradigm_feature_evolution_gain_loss_and_compact_split() -> None:
    """Verify grammaticalized & phonotactic gains, isolating grammaticalization, loss+retired+citation recovery, and compact split."""
    from conlang_cognate_generation.morphology.paradigms import (
        apply_paradigm_feature_evolution,
        synchronize_lexicon_paradigms_to_templates,
    )

    priors = load_bundled_priors()
    cfg4 = SimulationConfig(
        seed=610,
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=4,
            num_inflectional_classes=1,
            grammaticalization_probability=1.0,
            max_paradigm_cells=12,
        ),
        lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=1),
    )
    init4 = initialize_proto_lexicon(
        cfg4, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(610).generator("proto_lexicon")
    )
    core4, pool4, tmpl4 = initialize_paradigms(
        init4,
        cfg4.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(610).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )

    # Induce historical stem allomorphy on existing oblique cells before feature gain
    allo_core4 = {
        cid: (_induce_oblique_stem_allomorphy(ent, mutated_vowel="e") if ent.pos is PartOfSpeech.NOUN else ent)
        for cid, ent in core4.items()
    }
    pre_gain_tokens = {
        (cid, c.cell_id): c.form.serialize_tokens()
        for cid, ent in allo_core4.items()
        if ent.pos is PartOfSpeech.NOUN and ent.paradigm is not None
        for c in ent.paradigm.cells
    }

    # 1a. Grammaticalized paradigm_feature_gain from donor_lexemes preserves existing allomorphy untouched
    res_gram = apply_paradigm_feature_evolution(
        allo_core4,
        tmpl4,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=0.8,
        dt_effective_ky=0.8,
        morphology_config=cfg4.morphology,
        rng=np.random.default_rng(611),
        priors=priors,
        donor_lexemes=pool4,
        syllabify_fn=_dummy_syllabify,
        target_pos=PartOfSpeech.NOUN,
        forced_operation="gain",
    )
    gain_ev = next(e for e in res_gram.events if e.details.get("operation") == "paradigm_feature_gain")
    assert gain_ev.details["grammaticalized"] is True
    assert isinstance(gain_ev.details.get("grammaticalized_from_etymon_id"), str)
    assert isinstance(gain_ev.details.get("grammaticalized_from_concept_id"), str)
    assert isinstance(gain_ev.details.get("grammaticalized_source_form"), str)
    assert int(gain_ev.details["cells_after"]) > int(gain_ev.details["cells_before"])
    assert all(edge.tag is EdgeTag.AFFIX for edge in res_gram.edges)

    # Every pre-existing cell retains its exact historical tokens (including induced oblique stem allomorphy!)
    for (cid, cell_id), old_toks in pre_gain_tokens.items():
        par_after = res_gram.lexemes[cid].paradigm
        assert par_after is not None
        cell_after = next(c for c in par_after.cells if c.cell_id == cell_id)
        assert cell_after.form.serialize_tokens() == old_toks

    # 1b. Phonotactic paradigm_feature_gain (grammaticalization_probability=0.0, donor_lexemes=None)
    cfg_phon = cfg4.morphology.model_copy(update={"grammaticalization_probability": 0.0})
    res_phon = apply_paradigm_feature_evolution(
        res_gram.lexemes,
        res_gram.templates,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=1.4,
        dt_effective_ky=0.6,
        morphology_config=cfg_phon,
        rng=np.random.default_rng(612),
        priors=priors,
        donor_lexemes=None,
        syllabify_fn=_dummy_syllabify,
        target_pos=PartOfSpeech.NOUN,
        forced_operation="gain",
    )
    phon_ev = next(e for e in res_phon.events if e.details.get("operation") == "paradigm_feature_gain")
    assert phon_ev.details["grammaticalized"] is False
    assert "grammaticalized_from_etymon_id" not in phon_ev.details
    assert int(phon_ev.details["cells_after"]) > int(phon_ev.details["cells_before"])

    # 1c. 1-cell ISOLATING "citation" grammaticalizing into nom_sg/prs_3sg + marked cell
    cfg_iso = SimulationConfig(
        seed=613,
        morphology=MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            paradigm_evolution_enabled=True,
            allow_isolating_grammaticalization=True,
            max_paradigm_cells=6,
        ),
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=1),
    )
    init_iso = initialize_proto_lexicon(
        cfg_iso, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(613).generator("proto_lexicon")
    )
    core_iso, pool_iso, tmpl_iso = initialize_paradigms(
        init_iso,
        cfg_iso.morphology,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        SeedHierarchy(613).generator("morphology"),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
    )
    res_iso = apply_paradigm_feature_evolution(
        core_iso,
        tmpl_iso,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.0,
        dt_effective_ky=1.0,
        morphology_config=cfg_iso.morphology,
        rng=np.random.default_rng(614),
        priors=priors,
        donor_lexemes=pool_iso,
        syllabify_fn=_dummy_syllabify,
        forced_operation="gain",
    )
    iso_noun_cells = [c.cell_id for c in res_iso.templates.for_pos(PartOfSpeech.NOUN).cells]
    iso_verb_cells = [c.cell_id for c in res_iso.templates.for_pos(PartOfSpeech.VERB).cells]
    assert iso_noun_cells[0] == "nom_sg" and len(iso_noun_cells) >= 2 and "citation" not in iso_noun_cells
    assert iso_verb_cells[0] == "prs_3sg" and len(iso_verb_cells) >= 2 and "citation" not in iso_verb_cells
    for ent in res_iso.lexemes.values():
        if ent.pos is PartOfSpeech.NOUN and ent.paradigm is not None:
            assert ent.paradigm.citation_cell_id == "nom_sg"
            assert [c.cell_id for c in ent.paradigm.cells] == iso_noun_cells
        elif ent.pos is PartOfSpeech.VERB and ent.paradigm is not None:
            assert ent.paradigm.citation_cell_id == "prs_3sg"
            assert [c.cell_id for c in ent.paradigm.cells] == iso_verb_cells

    synced_pool = synchronize_lexicon_paradigms_to_templates(
        pool_iso,
        res_iso.templates,
        available_vowels=SAMPLE_VOWELS,
        syllabify_fn=_dummy_syllabify,
    )
    for ent in synced_pool.values():
        if ent.pos is PartOfSpeech.NOUN and ent.paradigm is not None:
            assert [c.cell_id for c in ent.paradigm.cells] == iso_noun_cells

    # 2a. paradigm_feature_loss: retired_cells anti-collision prevents re-gaining dropped cells on same lineage
    res_loss = apply_paradigm_feature_evolution(
        core4,
        tmpl4,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N02",
        step_order=1,
        time_from_root_ky=1.0,
        dt_effective_ky=1.0,
        morphology_config=cfg4.morphology,
        rng=np.random.default_rng(615),
        priors=priors,
        syllabify_fn=_dummy_syllabify,
        target_pos=PartOfSpeech.NOUN,
        forced_operation="loss",
    )
    loss_ev = next(e for e in res_loss.events if e.details.get("operation") == "paradigm_feature_loss")
    dropped_ids = set(str(loss_ev.details["removed_cells"]).split(","))
    assert dropped_ids <= set(res_loss.templates.retired_cells.get(PartOfSpeech.NOUN, ()))

    cur_lex, cur_tmpl = res_loss.lexemes, res_loss.templates
    for step_i in range(2, 8):
        r_next = apply_paradigm_feature_evolution(
            cur_lex,
            cur_tmpl,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N02",
            step_order=step_i,
            time_from_root_ky=1.0 + 0.3 * step_i,
            dt_effective_ky=0.5,
            morphology_config=cfg4.morphology,
            rng=np.random.default_rng(620 + step_i),
            priors=priors,
            syllabify_fn=_dummy_syllabify,
            target_pos=PartOfSpeech.NOUN,
            forced_operation="gain",
        )
        cur_lex, cur_tmpl = r_next.lexemes, r_next.templates
        active_now = {c.cell_id for c in cur_tmpl.for_pos(PartOfSpeech.NOUN).cells}
        assert not (active_now & dropped_ids), (
            f"Anti-collision violated: retired cells {dropped_ids} re-gained in {active_now}"
        )

    # 2b. Peripheral-first drop hierarchy on 12-cell nouns
    cfg12_loss = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=12,
        verb_paradigm_cells=4,
        max_paradigm_cells=12,
        num_inflectional_classes=1,
    )
    core12, _, tmpl12 = initialize_paradigms(
        init4, cfg12_loss, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(630), priors=priors
    )
    peripheral_drops = 0
    core_acc_drops = 0
    peripheral_set = {"nom_du", "obl_du", "ins_sg", "loc_pl"}
    for trial in range(40):
        r_p = apply_paradigm_feature_evolution(
            core12,
            tmpl12,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            branch_id="N00->N02",
            step_order=trial,
            time_from_root_ky=1.0,
            dt_effective_ky=1.0,
            morphology_config=cfg12_loss,
            rng=np.random.default_rng(640 + trial),
            target_pos=PartOfSpeech.NOUN,
            forced_operation="loss",
        )
        ev_p = next(e for e in r_p.events if e.details.get("operation") == "paradigm_feature_loss")
        rem = set(str(ev_p.details["removed_cells"]).split(","))
        if rem & peripheral_set:
            peripheral_drops += 1
        if "acc_sg" in rem:
            core_acc_drops += 1
    assert peripheral_drops >= 30 and peripheral_drops > 4 * core_acc_drops

    # 2c. Automatic EdgeTag.CITATION_SHIFT recovery when the dropped cell was citation_cell_id
    # Shift all nouns' citation_cell_id to loc_sg, then build a 2-cell state {nom_sg, acc_sg} or erode loc_sg
    # so forced loss drops loc_sg!
    shifted = apply_citation_cell_shift(
        core4,
        branch_id="N00->N02",
        step_order=1,
        time_from_root_ky=0.5,
        rng=np.random.default_rng(690),
        target_pos=PartOfSpeech.NOUN,
        target_cell_id="loc_sg",
        subset_fraction=1.0,
    )
    # Use a 2-cell noun template {nom_sg, acc_sg} where citation is shifted to acc_sg so the ONLY
    # valid loss transition drops acc_sg (guaranteed deterministic citation recovery!).
    cfg2 = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=2,
        verb_paradigm_cells=2,
        num_inflectional_classes=1,
    )
    core2, _, tmpl2 = initialize_paradigms(
        init4, cfg2, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(691), priors=priors
    )
    shifted2 = apply_citation_cell_shift(
        core2,
        branch_id="N00->N02",
        step_order=1,
        time_from_root_ky=0.5,
        rng=np.random.default_rng(692),
        target_pos=PartOfSpeech.NOUN,
        target_cell_id="acc_sg",
        subset_fraction=1.0,
    )
    assert all(
        e.paradigm.citation_cell_id == "acc_sg"
        for e in shifted2.lexemes.values()
        if e.pos is PartOfSpeech.NOUN and e.paradigm is not None
    )
    res_cit_rec = apply_paradigm_feature_evolution(
        shifted2.lexemes,
        tmpl2,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N02",
        step_order=2,
        time_from_root_ky=1.0,
        dt_effective_ky=1.0,
        morphology_config=cfg2,
        rng=np.random.default_rng(693),
        target_pos=PartOfSpeech.NOUN,
        forced_operation="loss",
    )
    cit_loss_ev = next(e for e in res_cit_rec.events if e.details.get("operation") == "paradigm_feature_loss")
    assert "acc_sg" in str(cit_loss_ev.details["removed_cells"])
    assert int(cit_loss_ev.details["citation_shifts_count"]) > 0
    assert res_cit_rec.edges and all(edge.tag is EdgeTag.CITATION_SHIFT for edge in res_cit_rec.edges)
    for ent in res_cit_rec.lexemes.values():
        if ent.pos is PartOfSpeech.NOUN and ent.paradigm is not None:
            assert ent.paradigm.citation_cell_id == "nom_sg"
            assert [c.cell_id for c in ent.paradigm.cells] == ["nom_sg"]
            assert ent.citation_forms[0].cell_id == "nom_sg"
    assert shifted.affected_concept_ids  # keep earlier check live

    # 3. paradigm_class_split on compact 2-4 cell paradigms (and blocked when num_cells > 4)
    cfg3 = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=3,
        verb_paradigm_cells=3,
        num_inflectional_classes=1,
    )
    core3, _, tmpl3 = initialize_paradigms(
        init4, cfg3, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(701), priors=priors
    )
    res_split = apply_paradigm_feature_evolution(
        core3,
        tmpl3,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.5,
        dt_effective_ky=1.0,
        morphology_config=cfg3,
        rng=np.random.default_rng(702),
        priors=priors,
        concept_profiles=init4.concept_profiles_by_id(),
        syllabify_fn=_dummy_syllabify,
        target_pos=PartOfSpeech.NOUN,
        forced_operation="split",
    )
    split_ev = next(e for e in res_split.events if e.details.get("operation") == "paradigm_class_split")
    assert split_ev.details["new_class_id"] == "cls_minor"
    assert len(res_split.templates.classes_for_pos(PartOfSpeech.NOUN)) == 2
    assert any(
        e.paradigm is not None and e.paradigm.class_id == "cls_minor"
        for e in res_split.lexemes.values()
        if e.pos is PartOfSpeech.NOUN
    )
    assert res_split.edges and all(edge.tag is EdgeTag.ANALOGY for edge in res_split.edges)

    # Large (6-cell) paradigms must NOT undergo compact class split even when forced
    cfg6 = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=6,
        verb_paradigm_cells=6,
        num_inflectional_classes=1,
    )
    core6, _, tmpl6 = initialize_paradigms(
        init4, cfg6, SAMPLE_CONSONANTS, SAMPLE_VOWELS, np.random.default_rng(703), priors=priors
    )
    res_no_split = apply_paradigm_feature_evolution(
        core6,
        tmpl6,
        SAMPLE_CONSONANTS,
        SAMPLE_VOWELS,
        branch_id="N00->N01",
        step_order=4,
        time_from_root_ky=1.5,
        dt_effective_ky=1.0,
        morphology_config=cfg6,
        rng=np.random.default_rng(704),
        target_pos=PartOfSpeech.NOUN,
        forced_operation="split",
    )
    assert not any(e.details.get("operation") == "paradigm_class_split" for e in res_no_split.events)
    assert len(res_no_split.templates.classes_for_pos(PartOfSpeech.NOUN)) == 1


def test_v04_cell_count_driven_analogical_pressure() -> None:
    """Verify M_cells monotonicity and higher leveling (Op A1) & class migration (Op B) on 8-cell vs 2-cell cohorts."""
    from conlang_cognate_generation.morphology.paradigms import (
        ParadigmTemplateSet,
        compute_cell_count_analogy_multiplier,
    )

    # 1. Exact multiplier boundary & monotonicity checks
    m1 = compute_cell_count_analogy_multiplier(1)
    m2 = compute_cell_count_analogy_multiplier(2)
    m4 = compute_cell_count_analogy_multiplier(4)
    m8 = compute_cell_count_analogy_multiplier(8)
    m10 = compute_cell_count_analogy_multiplier(10)
    assert m1 == 0.0
    assert m4 == pytest.approx(1.0)
    assert m2 < m4 < m8 < m10
    assert m10 == pytest.approx(3.20)
    assert compute_cell_count_analogy_multiplier(8, exponent=0.0) == pytest.approx(1.0)

    # 2. Matched 2-cell vs 8-cell multi-lexeme cohorts: Op A1 stem leveling + Op B class migration
    priors = load_bundled_priors()
    base_cfg = SimulationConfig(
        seed=801,
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=1),
    )
    init = initialize_proto_lexicon(
        base_cfg, priors, SAMPLE_CONSONANTS, SAMPLE_VOWELS, SeedHierarchy(801).generator("proto_lexicon")
    )
    profiles = {
        cid: prof.model_copy(update={"stability_gamma": 1.0})
        for cid, prof in init.concept_profiles_by_id().items()
    }

    def _build_cohort(n_cells: int) -> tuple[dict[str, LexemeEntry], ParadigmTemplateSet]:
        m_cfg = MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=n_cells,
            verb_paradigm_cells=n_cells,
            num_inflectional_classes=2,
            max_paradigm_cells=10,
        )
        core, _, tmpl = initialize_paradigms(
            init,
            m_cfg,
            SAMPLE_CONSONANTS,
            SAMPLE_VOWELS,
            np.random.default_rng(810),
            priors=priors,
        )
        # Put every noun/verb in cls_minor (for Op B) AND induce oblique stem allomorphy (for Op A1)
        out: dict[str, LexemeEntry] = {}
        for cid, ent in core.items():
            if ent.pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB) and ent.paradigm is not None:
                mut = _induce_oblique_stem_allomorphy(ent)
                assert mut.paradigm is not None
                out[cid] = mut.model_copy(
                    update={"paradigm": mut.paradigm.model_copy(update={"class_id": "cls_minor"})}
                )
        return out, tmpl

    cohort_2, tmpl_2 = _build_cohort(2)
    cohort_8, tmpl_8 = _build_cohort(8)
    assert set(cohort_2) == set(cohort_8) and len(cohort_2) >= 20

    lvl_2 = mig_2 = 0
    lvl_8 = mig_8 = 0
    for trial in range(18):
        r2 = apply_analogical_leveling(
            cohort_2,
            profiles,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            rng=np.random.default_rng(9000 + trial),
            leveling_rate_per_ky=0.30,
            dt_effective_ky=0.75,
            strategy="citation",
            include_compound_leveling=False,
            templates=tmpl_2,
            class_migration_rate_per_ky=0.20,
            class_contagion_strength=1.2,
            cell_count_analogy_exponent=1.15,
            e_i_coupling_strength=0.90,
        )
        r8 = apply_analogical_leveling(
            cohort_8,
            profiles,
            branch_id="N00->N01",
            step_order=trial,
            time_from_root_ky=1.0,
            rng=np.random.default_rng(9000 + trial),
            leveling_rate_per_ky=0.30,
            dt_effective_ky=0.75,
            strategy="citation",
            include_compound_leveling=False,
            templates=tmpl_8,
            class_migration_rate_per_ky=0.20,
            class_contagion_strength=1.2,
            cell_count_analogy_exponent=1.15,
            e_i_coupling_strength=0.90,
        )
        lvl_2 += len(
            {
                e.target_form_id.split("_CONCEPT_")[1].split("_")[0]
                for e in r2.edges
                if (e.note or "").startswith("paradigm_leveling:") and "_CONCEPT_" in e.target_form_id
            }
        )
        lvl_8 += len(
            {
                e.target_form_id.split("_CONCEPT_")[1].split("_")[0]
                for e in r8.edges
                if (e.note or "").startswith("paradigm_leveling:") and "_CONCEPT_" in e.target_form_id
            }
        )
        mig_2 += sum(int(ev.details.get("class_migrations_count", 0) or 0) for ev in r2.events)
        mig_8 += sum(int(ev.details.get("class_migrations_count", 0) or 0) for ev in r8.events)

    assert lvl_8 > 2.5 * max(1, lvl_2), f"Expected 8-cell Op A1 leveling >> 2-cell: lvl_8={lvl_8}, lvl_2={lvl_2}"
    assert mig_8 > 2.5 * max(1, mig_2), f"Expected 8-cell Op B migration >> 2-cell: mig_8={mig_8}, mig_2={mig_2}"





