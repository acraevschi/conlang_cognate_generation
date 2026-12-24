"""Comprehensive Slice B realism tests: tree, morphology, contact/borrowing, noise & export."""

from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine import simulate_family, write_bundle_to_dir
from conlang_cognate_generation.export.cldf_writer import (
    apply_stress_mark_to_form_tokens,
    validate_cldf_segment_token,
)
from conlang_cognate_generation.lexicon.borrowing import (
    _build_external_substrate_form,
    simulate_time_slice_borrowing,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    build_stem_word_form,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
    apply_sporadic_branch_mutation,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    _extract_stem_only_form,
    trigger_lexical_replacement,
)
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    fuse_word_form_boundaries,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    build_paradigm_templates,
    evolve_paradigm_templates_by_rule,
    inflect_stem,
    resolve_seam_hiatus,
)
from conlang_cognate_generation.phonology.features import get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import ExecutableSoundRule, RuleOperation
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    GeographyRateConfig,
    LexiconConfig,
    MorphologyConfig,
    NoiseConfig,
    OracleConfig,
    SimulationConfig,
    TreeConfig,
    sample_open_simulation_config,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)
from conlang_cognate_generation.tree.geography import simulate_geography
from conlang_cognate_generation.tree.phylo import simulate_phylogeny

SAMPLE_C = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r", "w", "j")
SAMPLE_V = ("a", "e", "i", "o", "u")


def _make_word(
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    segments: tuple[str, ...],
    *,
    morphs: tuple[Morph, ...] | None = None,
    boundaries: tuple[BoundarySlot, ...] = (),
    tones: tuple[ToneAuto, ...] = (),
) -> WordForm:
    if morphs is None:
        mid = f"M_{form_id}_0"
        morphs = (Morph(morph_id=mid, etymon_id=etymon_id, role=MorphRole.ROOT),)
        slots = tuple(
            SegSlot(slot_id=f"S_{form_id}_{i}", symbol=sym, morph_id=mid, origin_etymon_id=etymon_id)
            for i, sym in enumerate(segments)
        )
    else:
        slots = tuple(
            SegSlot(
                slot_id=f"S_{form_id}_{i}",
                symbol=sym,
                morph_id=morphs[0].morph_id,
                origin_etymon_id=morphs[0].etymon_id,
            )
            for i, sym in enumerate(segments)
        )
    return WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        boundaries=boundaries,
        morphs=morphs,
        tones=tones,
        syllables=(),
        etymon_id=etymon_id,
    )


# ---------------------------------------------------------------------------
# 1. Noise Provenance Separation, N00 Core Coverage, Diffusion Retention & Post-Coda Tones
# ---------------------------------------------------------------------------


def test_noise_provenance_channels_and_inventory_refresh() -> None:
    from conlang_cognate_generation.engine.simulator import _refresh_inventory_from_lexicon

    base = _make_word("F1", "L01", "CONCEPT_001", "ETY_001", ("p", "a", "t"))
    assert base.has_noise is False
    assert base.noise_channels == ()
    assert base.has_fieldwork_noise is False

    diff = base.with_noise_channel("diffusion")
    assert diff.has_noise is True
    assert diff.noise_channels == ("diffusion",)
    assert diff.has_fieldwork_noise is False

    spor = diff.with_noise_channel("sporadic")
    assert spor.noise_channels == ("diffusion", "sporadic")
    assert spor.has_fieldwork_noise is False

    fw = spor.with_noise_channel("fieldwork")
    assert fw.has_fieldwork_noise is True
    assert set(fw.noise_channels) == {"diffusion", "sporadic", "fieldwork"}

    # _refresh_inventory_from_lexicon keeps diffusion/sporadic phonemes but excludes fieldwork slips.
    inv = PhonemeInventory(consonants=("p", "t", "k"), vowels=("a", "i"))
    diff_form = _make_word("F_DIFF", "L01", "CONCEPT_001", "ETY_001", ("k", "a", "t")).with_noise_channel("diffusion")
    fw_form = _make_word("F_FW", "L01", "CONCEPT_002", "ETY_002", ("q", "i", "p")).with_noise_channel("fieldwork")
    clean_form = _make_word("F_CLN", "L01", "CONCEPT_003", "ETY_003", ("p", "a", "t"))
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(diff_form,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(fw_form,)),
        "CONCEPT_003": LexemeEntry(concept_id="CONCEPT_003", pos=PartOfSpeech.NOUN, citation_forms=(clean_form,)),
    }
    refreshed = _refresh_inventory_from_lexicon(inv, lex, latent_pool=None, preserve_prev_segments=False)
    assert "k" in refreshed.consonants
    assert "q" not in refreshed.consonants


def test_n00_core_lexicon_100pct_coverage_zero_phantoms() -> None:
    priors = load_bundled_priors()
    for preset in (
        PresetName.STANDARD,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.ICELANDIC_ISOLATE,
    ):
        cfg = SimulationConfig.from_preset(
            preset,
            seed=42,
            lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
            tree=TreeConfig(num_leaves=5, root_depth_ky=3.2),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg, priors=priors)
        n00_declared = set(bundle.proto_lexicons.node_inventories["N00"])
        n00_attested = {
            s.symbol
            for forms in bundle.node_forms_by_node["N00"].values()
            for f in forms
            for s in f.slots
        }
        # Include paradigm cells at N00 too
        for par in bundle.node_paradigms_by_node["N00"].values():
            for cell in par.cells:
                for s in cell.form.slots:
                    n00_attested.add(s.symbol)
        phantoms = n00_declared - n00_attested
        assert not phantoms, f"{preset.value} N00 has unattested phantom phonemes: {phantoms}"


def test_post_coda_tone_serialization_without_syllables() -> None:
    # Closed syllable p a t followed by - k a, with syllables=() (e.g. immediately after redocking).
    m_root = Morph(morph_id="M0", etymon_id="ETY_001", role=MorphRole.ROOT)
    m_suf = Morph(morph_id="M1", etymon_id="ETY_SUF", role=MorphRole.SUFFIX)
    slots = (
        SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S2", symbol="t", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S3", symbol="k", morph_id="M1", origin_etymon_id="ETY_SUF"),
        SegSlot(slot_id="S4", symbol="a", morph_id="M1", origin_etymon_id="ETY_SUF"),
    )
    b = BoundarySlot(
        boundary_id="B0",
        symbol="-",
        after_slot_index=2,
        left_morph_id="M0",
        right_morph_id="M1",
    )
    t = ToneAuto(
        tone_id="T0",
        targets=("H",),
        docked_nucleus_slot_id="S1",
        surface_chao="⁵⁵",
        tone_category="B",
    )
    form_unsyl = WordForm(
        form_id="F_TONE_POSTCODA",
        variety_id="L01",
        concept_id="CONCEPT_001",
        cell_id="citation",
        slots=slots,
        boundaries=(b,),
        morphs=(m_root, m_suf),
        tones=(t,),
        syllables=(),
        etymon_id="ETY_001",
    )
    toks_unsyl = form_unsyl.serialize_tokens()
    # Tone must serialize AFTER coda 't' and strictly BEFORE morpheme boundary '-'.
    assert toks_unsyl == ("p", "a", "t", "⁵⁵", "-", "k", "a")
    form_syl = syllabify_word(form_unsyl, grammar=SyllabificationGrammar(max_onset=1, max_coda=1))
    assert form_syl.serialize_tokens() == toks_unsyl


# ---------------------------------------------------------------------------
# 2. Anti-Stemmy Phylogenies, Icelandic Isolate, & High-Contact Sprachbund
# ---------------------------------------------------------------------------


def test_anti_stemmy_tree_defaults_and_basal_balance() -> None:
    default_tree = TreeConfig()
    assert math.isclose(default_tree.birth_rate, 0.30)
    assert math.isclose(default_tree.death_rate, 0.05)

    for s in range(100, 120):
        cfg = TreeConfig(num_leaves=8, root_depth_ky=3.4)
        phylo = simulate_phylogeny(cfg, SeedHierarchy(s))
        root_edges = phylo.outgoing_edges(phylo.root_id)
        non_singleton_basal = [e.duration_ky for e in root_edges if not e.is_terminal]
        if non_singleton_basal:
            assert max(non_singleton_basal) <= 0.55 * cfg.root_depth_ky + 1e-6

    # Open config samples root_depth_ky in [3.2, 3.5]
    depths = [sample_open_simulation_config(seed=s).tree.root_depth_ky for s in range(1, 20)]
    assert all(3.2 <= d <= 3.5 for d in depths)
    assert len(set(round(d, 3) for d in depths)) > 1


def test_icelandic_isolate_basal_assignment_uninflated_mainland_and_intra_archipelago() -> None:
    for s in (101, 202, 303, 404):
        cfg = SimulationConfig.from_preset(PresetName.ICELANDIC_ISOLATE, seed=s)
        assert cfg.geography_rate.basal_island_isolate is True
        seeds = SeedHierarchy(s)
        phylo = simulate_phylogeny(cfg.tree, seeds)
        geo = simulate_geography(
            phylo,
            cfg.geography_rate,
            seeds,
            borrowing_config=cfg.borrowing,
        )
        island_branches = [b for b in geo.branches if b.is_island_barrier]
        mainland_branches = [b for b in geo.branches if not b.is_island_barrier]
        assert island_branches, f"Seed {s}: icelandic_isolate must assign a basal island isolate"
        # Every island branch belongs to the single basal isolate group (no nested secondary re-splits).
        assert len({b.island_group_id for b in island_branches}) == 1
        # Conservative isolate clock in [0.20, 0.35].
        for ib in island_branches:
            assert 0.20 <= ib.r_phon <= 0.35
            assert 0.20 <= ib.r_lex <= 0.35
        # Mainland renormalization is NOT inflated by the conservative isolate!
        assert math.isclose(
            float(np.mean([b.r_phon for b in mainland_branches])),
            1.0,
            abs_tol=1e-6,
        )
        assert max(b.r_phon for b in mainland_branches) < 2.2

    # Intra-archipelago sisters sharing the same island_group_id retain non-zero borrowing contact.
    from conlang_cognate_generation.lexicon.borrowing import _effective_recipient_contact_factor

    cfg_arch = SimulationConfig.from_preset(PresetName.ICELANDIC_ISOLATE, seed=101)
    seeds_a = SeedHierarchy(101)
    phylo_a = simulate_phylogeny(TreeConfig(num_leaves=8, root_depth_ky=3.5), seeds_a)
    geo_a = simulate_geography(phylo_a, cfg_arch.geography_rate, seeds_a, borrowing_config=cfg_arch.borrowing)
    by_grp: dict[str, list[str]] = {}
    t_present = phylo_a.total_depth_ky
    for e in phylo_a.active_branches_at(t_present):
        grp = geo_a.branch(e.branch_id).island_group_id
        if grp is not None:
            by_grp.setdefault(grp, []).append(e.branch_id)
    for grp, bids in by_grp.items():
        if len(bids) >= 2:
            c_eff = _effective_recipient_contact_factor(geo_a, bids[0], bids, t_present)
            assert c_eff >= 0.45, f"Intra-archipelago sisters in {grp} were wrongly starved: {c_eff}"


def test_high_contact_sprachbund_areal_share_and_prestige_directionality() -> None:
    priors = load_bundled_priors()
    total_rules = 0
    areal_rules = 0
    high_to_low = 0
    total_internal_loans = 0

    for seed in (500, 501, 502):
        cfg = SimulationConfig.from_preset(
            PresetName.HIGH_CONTACT_SPRACHBUND,
            seed=seed,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.4),
            lexicon=LexiconConfig(num_core_concepts=35, latent_pool_multiplier=2),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg, priors=priors)
        for r in bundle.branch_rules.rules:
            total_rules += 1
            if r.areal_source_rule_id is not None:
                areal_rules += 1
                # M3: no 2-hop areal re-broadcasting.
                assert not r.areal_source_rule_id.endswith("_areal")
        for ev in bundle.events.events:
            if ev.event_kind == "borrowing" and not ev.details.get("is_external_substrate"):
                assert "donor_prestige_at_loan" in ev.details
                assert "recipient_prestige_at_loan" in ev.details
                dp = float(ev.details["donor_prestige_at_loan"])
                rp = float(ev.details["recipient_prestige_at_loan"])
                total_internal_loans += 1
                if dp >= rp:
                    high_to_low += 1

    assert total_rules > 0
    areal_frac = areal_rules / float(total_rules)
    assert areal_frac >= 0.10, f"Sprachbund areal rule share too low: {areal_frac:.3f} ({areal_rules}/{total_rules})"
    if total_internal_loans >= 5:
        prestige_frac = high_to_low / float(total_internal_loans)
        assert prestige_frac >= 0.60, f"Expected majority high->low prestige loans, got {prestige_frac:.3f}"


# ---------------------------------------------------------------------------
# 3. Deterministic Dummy-Stem Template Evolution, Balanced Affixes, & Seam Hiatus Repair
# ---------------------------------------------------------------------------


def test_deterministic_dummy_stem_template_evolution_and_allomorphy() -> None:
    inv = PhonemeInventory(consonants=("p", "t", "k", "b", "d", "n", "s"), vowels=("a", "i", "u", "o"))
    spec = ParadigmAffixSpec(
        cell_id="gen_sg",
        features=("GEN", "SG"),
        is_citation=False,
        role=MorphRole.SUFFIX,
        etymon_id="ETY_AFFIX_NOUN_gen_sg",
        segments=("p", "a"),
        early_fuse=True,
    )
    cit_spec = ParadigmAffixSpec(
        cell_id="nom_sg",
        features=("NOM", "SG"),
        is_citation=True,
        role=MorphRole.SUFFIX,
        etymon_id="ETY_AFFIX_NOUN_nom_sg",
        segments=(),
    )
    tmpl = ParadigmTemplate(
        template_id="TMPL_TEST_NOUN",
        profile=MorphologyProfile.FUSIONAL,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(cit_spec, spec),
    )
    tset = ParadigmTemplateSet(
        profile=MorphologyProfile.FUSIONAL,
        templates={PartOfSpeech.NOUN: tmpl},
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    # Rule 1: intervocalic lenition p -> b / V _ V splits C-stem (-pa) vs V-stem (-ba)!
    r_len = ExecutableSoundRule(
        rule_id="R_LEN_P_B",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+"},
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
    )
    tset1 = evolve_paradigm_templates_by_rule(tset, r_len, inventory=inv, grammar=gram)
    gen1 = tset1.for_pos(PartOfSpeech.NOUN).cells[1]
    assert gen1.segments == ("p", "a")
    assert gen1.post_vowel_segments == ("b", "a")

    # Rule 2: unconditional vowel backing a -> o evolves BOTH allomorphs (-po and -bo)!
    r_back = ExecutableSoundRule(
        rule_id="R_A_TO_O",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        target_symbols=("a",),
        explicit_mapping={"a": "o"},
    )
    tset2 = evolve_paradigm_templates_by_rule(tset1, r_back, inventory=inv, grammar=gram)
    gen2 = tset2.for_pos(PartOfSpeech.NOUN).cells[1]
    assert gen2.segments == ("p", "o")
    assert gen2.post_vowel_segments == ("b", "o")

    # Inflecting a C-final stem selects -po; inflecting a V-final stem selects -bo!
    c_stem = _make_word("F_CS", "L01", "CONCEPT_001", "ETY_001", ("k", "o", "t"))
    v_stem = _make_word("F_VS", "L01", "CONCEPT_002", "ETY_002", ("k", "o", "t", "o"))
    par_c = inflect_stem(c_stem, tset2.for_pos(PartOfSpeech.NOUN), grammar=gram)
    par_v = inflect_stem(v_stem, tset2.for_pos(PartOfSpeech.NOUN), grammar=gram)
    assert tuple(s.symbol for s in par_c.cells[1].form.slots[-2:]) == ("p", "o")
    assert tuple(s.symbol for s in par_v.cells[1].form.slots[-2:]) == ("b", "o")


def test_balanced_suffix_shapes_cap_v_initial_and_resolve_seam_hiatus() -> None:
    priors = load_bundled_priors()
    gram_coda = SyllabificationGrammar(max_onset=2, max_coda=2)
    for profile in (MorphologyProfile.AGGLUTINATIVE, MorphologyProfile.FUSIONAL):
        m_cfg = MorphologyConfig(profile=profile, noun_paradigm_cells=6, verb_paradigm_cells=6)
        for seed in range(1, 10):
            tmpls = build_paradigm_templates(
                m_cfg, SAMPLE_C, SAMPLE_V, np.random.default_rng(seed), priors=priors, grammar=gram_coda
            )
            for pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB):
                tmpl = tmpls.for_pos(pos)
                non_empty_sufs = [
                    c for c in tmpl.cells if c.segments and c.role is MorphRole.SUFFIX
                ]
                v_init = [
                    c for c in non_empty_sufs if get_feature_vector(c.segments[0])["syllabic"] == "+"
                ]
                assert len(v_init) <= int(math.floor(0.30 * len(non_empty_sufs))), (
                    f"{profile.value} {pos.value} seed={seed} exceeded 30% V-initial suffix cap"
                )

    # Direct seam hiatus contraction (a + a -> aː when aː in inventory) and elision (otherwise) + VVV+ repair.
    m0 = Morph(morph_id="M0", etymon_id="ETY_001", role=MorphRole.ROOT)
    m1 = Morph(morph_id="M1", etymon_id="ETY_SUF", role=MorphRole.SUFFIX)
    slots_aa = (
        SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S2", symbol="t", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S3", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S4", symbol="a", morph_id="M1", origin_etymon_id="ETY_SUF"),
    )
    b0 = (BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=3, left_morph_id="M0", right_morph_id="M1"),)
    # With long aː available -> contracts to p a t - aː keeping both morphs alive!
    s_long, b_long, m_long, _, _, notes_long = resolve_seam_hiatus(
        slots_aa, b0, (m0, m1), (), available_vowels=("a", "aː", "i", "u")
    )
    assert tuple(s.symbol for s in s_long) == ("p", "a", "t", "aː")
    assert len(m_long) == 2 and len(b_long) == 1
    assert any("hiatus_contract" in n for n in notes_long)

    # Without long aː -> elides one 'a' keeping both morphs alive!
    s_el, b_el, m_el, _, _, notes_el = resolve_seam_hiatus(
        slots_aa, b0, (m0, m1), (), available_vowels=("a", "i", "u")
    )
    assert tuple(s.symbol for s in s_el) == ("p", "a", "t", "a")
    assert len(m_el) == 2 and len(b_el) == 1
    assert any("hiatus_elide_identical" in n for n in notes_el)

    # VVV+ (p a i - u) -> elides hiatus vowel so max vowel run <= 2!
    slots_vvv = (
        SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S2", symbol="i", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S3", symbol="u", morph_id="M1", origin_etymon_id="ETY_SUF"),
    )
    b_vvv = (BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=2, left_morph_id="M0", right_morph_id="M1"),)
    s_v3, _, m_v3, _, _, notes_v3 = resolve_seam_hiatus(
        slots_vvv, b_vvv, (m0, m1), (), available_vowels=("a", "i", "u")
    )
    assert tuple(s.symbol for s in s_v3) == ("p", "a", "u")
    assert len(m_v3) == 2
    assert any("hiatus_elide_vvv" in n for n in notes_v3)


# ---------------------------------------------------------------------------
# 4. Borrowing Hygiene, Lexicalized Fused Morphs, Continuous Timestamps, & Substrate Signature
# ---------------------------------------------------------------------------


def test_lexicalized_fused_morphs_preserved_by_stem_extraction() -> None:
    m_root = Morph(morph_id="M0", etymon_id="ETY_001", role=MorphRole.ROOT)
    m_suf = Morph(morph_id="M1", etymon_id="ETY_AFFIX_NOUN_nom_sg", role=MorphRole.SUFFIX)
    slots = (
        SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S2", symbol="t", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S3", symbol="a", morph_id="M1", origin_etymon_id="ETY_AFFIX_NOUN_nom_sg"),
        SegSlot(slot_id="S4", symbol="s", morph_id="M1", origin_etymon_id="ETY_AFFIX_NOUN_nom_sg"),
    )
    b0 = (BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=2, left_morph_id="M0", right_morph_id="M1"),)
    wf = WordForm(
        form_id="F_UNFUSED",
        variety_id="N01",
        concept_id="CONCEPT_001",
        cell_id="nom_sg",
        slots=slots,
        boundaries=b0,
        morphs=(m_root, m_suf),
        etymon_id="ETY_001",
    )
    # Before fusion: suffix is stripped by _extract_stem_only_form.
    stem_before = _extract_stem_only_form(
        wf,
        variety_id="N01",
        concept_id="CONCEPT_001",
        new_form_id="F_STEM_BEFORE",
    )
    assert tuple(s.symbol for s in stem_before.slots) == ("p", "a", "t")

    # After fusion: suffix role stays SUFFIX (for synthphylo_eval), lexicalized becomes True,
    # and _extract_stem_only_form keeps the fused suffix attached!
    fused, removed = fuse_word_form_boundaries(wf, boundary_symbol="-", new_form_id="F_FUSED")
    assert len(removed) == 1
    assert fused.morphs[1].role is MorphRole.SUFFIX
    assert fused.morphs[1].lexicalized is True
    assert fused.morphs[0].lexicalized is False
    stem_after = _extract_stem_only_form(
        fused,
        variety_id="N01",
        concept_id="CONCEPT_001",
        new_form_id="F_STEM_AFTER",
    )
    assert tuple(s.symbol for s in stem_after.slots) == ("p", "a", "t", "a", "s")


def test_borrowing_anti_self_cognate_anti_ping_pong_and_substrate_length() -> None:
    seed_h = SeedHierarchy(99)
    phylo = simulate_phylogeny(TreeConfig(num_leaves=4, root_depth_ky=3.2, polytomy_probability=0.0), seed_h)
    geo_cfg = GeographyRateConfig(domain_radius=2.0, island_jump_probability=0.0, contact_bandwidth=5.0)
    bor_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(90.0),
        lognormal_sigma=0.01,
        spatial_decay_scale=5.0,
        external_substrate_rate_per_100_ky=0.0,
    )
    geo = simulate_geography(phylo, geo_cfg, seed_h, borrowing_config=bor_cfg)
    active = phylo.active_branches_at(2.8)
    recip_e = active[0]
    profiles = {
        f"CONCEPT_{i:03d}": ConceptProfile(
            concept_id=f"CONCEPT_{i:03d}",
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.5,
            semantic_cluster_id=1,
        )
        for i in range(1, 21)
    }

    # 1. Near-identical sister cognates (distinct variety_id, same etymon_id, NED=0) are skipped!
    contemp_same: dict[str, dict[str, LexemeEntry]] = {}
    for e in active:
        contemp_same[e.branch_id] = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=PartOfSpeech.NOUN,
                citation_forms=(_make_word(f"F_{e.child_id}_{cid}", e.child_id, cid, f"ETY_{cid}", ("p", "a", "t", "a")),),
            )
            for cid in profiles
        }
    res_same = simulate_time_slice_borrowing(
        recipient_branch_id=recip_e.branch_id,
        recipient_variety_id=recip_e.child_id,
        recipient_lexicon=contemp_same[recip_e.branch_id],
        contemporaneous_lexicons=contemp_same,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=90.0,
        t_start_ky=2.4,
        t_end_ky=2.8,
        step_order_start=1,
        recipient_consonants=SAMPLE_C,
        recipient_vowels=SAMPLE_V,
        rng=np.random.default_rng(7),
        jitter_seed=99,
    )
    assert len(res_same.loan_records) == 0

    # 2. Anti-ping-pong blocks borrowing an etymon already in lineage_loan_history.
    contemp_diff: dict[str, dict[str, LexemeEntry]] = {}
    for idx, e in enumerate(active):
        contemp_diff[e.branch_id] = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=PartOfSpeech.NOUN,
                citation_forms=(
                    _make_word(
                        f"F_{e.child_id}_{cid}",
                        e.child_id,
                        cid,
                        f"ETY_{idx}_{cid}",
                        ("p", "a", "t", "a") if idx == 0 else ("k", "o", "l", "u"),
                    ),
                ),
            )
            for cid in profiles
        }
    seen_all = {
        recip_e.branch_id: {cid: {f"ETY_{idx}_{cid}" for idx in range(len(active))} for cid in profiles}
    }
    res_pp = simulate_time_slice_borrowing(
        recipient_branch_id=recip_e.branch_id,
        recipient_variety_id=recip_e.child_id,
        recipient_lexicon=contemp_diff[recip_e.branch_id],
        contemporaneous_lexicons=contemp_diff,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=90.0,
        t_start_ky=2.4,
        t_end_ky=2.8,
        step_order_start=1,
        recipient_consonants=SAMPLE_C,
        recipient_vowels=SAMPLE_V,
        rng=np.random.default_rng(7),
        lineage_loan_history_by_branch=seen_all,
        jitter_seed=99,
    )
    assert len(res_pp.loan_records) == 0

    # 3. External substrate forms have >= 4 segments.
    rng_ext = np.random.default_rng(13)
    for k in range(25):
        ext_f = _build_external_substrate_form(
            concept_id=f"CONCEPT_{k+1:03d}",
            step_order=k,
            recipient_branch_id="N00->N01",
            recipient_consonants=SAMPLE_C,
            recipient_vowels=SAMPLE_V,
            rng=rng_ext,
        )
        assert len(ext_f.slots) >= 4


def test_continuous_replacement_and_borrowing_timestamps_no_grid_spikes() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        seed=777,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.2),
        lexicon=LexiconConfig(num_core_concepts=45, latent_pool_multiplier=2),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg, priors=priors)
    lr_times = [
        ev.time_from_root_ky for ev in bundle.events.events if ev.event_kind == "semantic_shift"
    ]
    loan_times = [
        ev.time_from_root_ky for ev in bundle.events.events if ev.event_kind == "borrowing"
    ]
    if len(lr_times) >= 6:
        # Must not pile onto exact 0.20 / 0.60 / 1.00 midpoint grid ticks.
        on_grid = sum(1 for t in lr_times if abs((t / 0.20) - round(t / 0.20)) < 1e-4)
        assert on_grid / float(len(lr_times)) < 0.25
    if len(loan_times) >= 6:
        on_grid_l = sum(1 for t in loan_times if abs((t / 0.40) - round(t / 0.40)) < 1e-4)
        assert on_grid_l / float(len(loan_times)) < 0.25


# ---------------------------------------------------------------------------
# 5. Noise & Fieldwork Fixes + Clean truth/cldf_truth/cognates.csv + Compound ˈ...ˌ... Stress
# ---------------------------------------------------------------------------


def test_fieldwork_slips_not_starved_by_diffusion_vowel_slip_rules_and_paradigm_coherent_sporadic() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        lexicon=LexiconConfig(num_core_concepts=80, latent_pool_multiplier=1),
        morphology=MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4),
    )
    init = initialize_proto_lexicon(
        cfg, priors, SAMPLE_C, SAMPLE_V, SeedHierarchy(55).generator("proto_lexicon")
    )

    # Mark 50% of lexicon with historical "diffusion" noise -> fieldwork_noisy MUST STILL emit ~3.5% fieldwork slips!
    lex_diffused: dict[str, LexemeEntry] = {}
    for idx, (cid, ent) in enumerate(sorted(init.core_lexicon.items())):
        if idx % 2 == 0:
            lex_diffused[cid] = ent.model_copy(
                update={"citation_forms": (ent.citation_forms[0].with_noise_channel("diffusion"),)}
            )
        else:
            lex_diffused[cid] = ent

    noisy_cfg = NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)
    rng_f = np.random.default_rng(123)
    fw_count = 0
    total = 0
    for leaf_idx in range(25):
        res_f = apply_leaf_transcription_noise(
            lex_diffused,
            noisy_cfg,
            branch_id=f"N01->L{leaf_idx:02d}",
            step_order=leaf_idx,
            time_from_root_ky=3.2,
            rng=rng_f,
            inventory=SAMPLE_C + SAMPLE_V,
            respect_existing_noise=True,
        )
        total += len(lex_diffused)
        fw_count += sum(
            1 for e in res_f.lexemes.values() if e.citation_forms[0].has_fieldwork_noise
        )
    fw_rate = fw_count / float(total)
    assert 0.022 <= fw_rate <= 0.050, f"Fieldwork slips were starved despite diffusion: {fw_rate:.4f}"

    # Vowel confusion NEVER flips front<->back or rounding on high/mid vowels (no i<->u, e<->o).
    rng_v = np.random.default_rng(77)
    for _ in range(300):
        for v in ("i", "e", "u", "o"):
            c_light = sample_miller_nicely_confusion(
                v, rng_v, inventory=SAMPLE_C + SAMPLE_V, noise_level=NoiseLevel.LIGHT_DEFAULT
            )
            assert c_light in SAMPLE_V
            fv_orig = get_feature_vector(v)
            fv_conf = get_feature_vector(c_light)
            assert {fv_orig["back"], fv_conf["back"]} != {"-", "+"}
            assert fv_conf["round"] == fv_orig["round"]

    # Sporadic mutations apply coherently across citation + all paradigm cells.
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    tmpls = build_paradigm_templates(
        cfg.morphology, SAMPLE_C, SAMPLE_V, np.random.default_rng(9), priors=priors, grammar=gram
    )
    par_lex: dict[str, LexemeEntry] = {}
    for cid, ent in list(sorted(init.core_lexicon.items()))[:25]:
        par = inflect_stem(
            ent.citation_forms[0],
            tmpls.for_pos(ent.pos),
            variety_id="N01",
            concept_id=cid,
            available_vowels=SAMPLE_V,
            grammar=gram,
            syllabify_fn=lambda f: syllabify_word(f, grammar=gram),
        )
        cit_c = next(c for c in par.cells if c.cell_id == par.citation_cell_id)
        par_lex[cid] = ent.model_copy(update={"citation_forms": (cit_c.form,), "paradigm": par})

    sp_res = apply_sporadic_branch_mutation(
        par_lex,
        noisy_cfg,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=1.5,
        rng=np.random.default_rng(17),
        inventory=SAMPLE_C + SAMPLE_V,
        mutation_rate=1.0,
        grammar=gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=gram),
    )
    assert sp_res.affected_concept_ids
    for cid in sp_res.affected_concept_ids:
        ent = sp_res.lexemes[cid]
        assert "sporadic" in ent.citation_forms[0].noise_channels
        assert ent.paradigm is not None
        # Stem symbols must match identically across citation and every paradigm cell!
        root_spans = set()
        for cell in ent.paradigm.cells:
            assert "sporadic" in cell.form.noise_channels
            root_mid = next(m.morph_id for m in cell.form.morphs if m.role is MorphRole.ROOT)
            root_spans.add(tuple(s.symbol for s in cell.form.slots if s.morph_id == root_mid))
        assert len(root_spans) == 1, f"Sporadic mutation ruptured paradigm for {cid}: {root_spans}"


def test_truth_cldf_cognates_immune_to_lumping_noise_and_lumping_branch_ids(tmp_path: Path) -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_CLEAN_TRUTH_01",
        seed=88,
        tree=TreeConfig(num_leaves=5, root_depth_ky=3.2),
        lexicon=LexiconConfig(num_core_concepts=30, latent_pool_multiplier=1),
        noise=NoiseConfig(
            level=NoiseLevel.FIELDWORK_NOISY,
            cognate_lumping_error_rate=0.15,
        ),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg, priors=priors)
    assert bundle.cognate_overrides, "Expected non-empty cognate_overrides at 15% rate"

    # Every cognate_lumping event must carry an actual terminal leaf branch ID (not dummy root/edges[0]).
    terminal_bids = {e.branch_id for e in bundle.phylogeny.edges if e.is_terminal}
    lump_events = [
        ev
        for ev in bundle.events.events
        if ev.event_kind == "noise" and ev.details.get("noise_channel") == "cognate_lumping_error"
    ]
    assert lump_events
    for ev in lump_events:
        assert ev.branch_id in terminal_bids
        assert ev.details.get("leaf_id") in set(bundle.phylogeny.leaf_ids)

    # Export blind_leaf_bundle and verify truth/cldf_truth/cognates.csv has ZERO lumping overrides!
    exported = write_bundle_to_dir(
        bundle,
        tmp_path / "SYNTH_CLEAN_TRUTH_01",
        blind_leaf_bundle=True,
    )
    assert exported.zero_leakage_report is not None and exported.zero_leakage_report.ok
    assert exported.validation_report.ok

    cog_path = tmp_path / "SYNTH_CLEAN_TRUTH_01" / "truth" / "cldf_truth" / "cognates.csv"
    with cog_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    # Every row's Cognateset_ID must correspond to the true form/morph cognacy, NOT overridden ETY_LUMPERR!
    assert rows
    assert all("LUMPERR" not in r["Raw_Etymon_ID"] for r in rows)
    # Check directly that overridden (form_id, morph_id) pairs retain their clean ground-truth Cognateset_ID.
    overridden_fids = {fid for fid, _ in bundle.cognate_overrides}
    rows_for_overridden = [r for r in rows if r["Raw_Form_ID"] in overridden_fids]
    assert rows_for_overridden
    blind_maps = exported.blind_cldf_result
    assert blind_maps is not None
    by_fid_raw_ety = {f.form_id: f.morphs[0].etymon_id for f in bundle.leaf_forms}
    for row in rows_for_overridden:
        raw_fid = row["Raw_Form_ID"]
        if row["Segment_Slice"].startswith("1:"):
            assert row["Raw_Etymon_ID"] == by_fid_raw_ety[raw_fid]


def test_compound_stress_subordination_primary_and_secondary() -> None:
    m0 = Morph(morph_id="M0", etymon_id="ETY_001", role=MorphRole.ROOT)
    m1 = Morph(morph_id="M1", etymon_id="ETY_002", role=MorphRole.COMPOUND_STEM)
    slots = (
        SegSlot(slot_id="S0", symbol="p", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S1", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S2", symbol="t", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S3", symbol="a", morph_id="M0", origin_etymon_id="ETY_001"),
        SegSlot(slot_id="S4", symbol="k", morph_id="M1", origin_etymon_id="ETY_002"),
        SegSlot(slot_id="S5", symbol="o", morph_id="M1", origin_etymon_id="ETY_002"),
        SegSlot(slot_id="S6", symbol="l", morph_id="M1", origin_etymon_id="ETY_002"),
        SegSlot(slot_id="S7", symbol="o", morph_id="M1", origin_etymon_id="ETY_002"),
    )
    b = (BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=3, left_morph_id="M0", right_morph_id="M1"),)
    comp = WordForm(
        form_id="F_COMP_STRESS",
        variety_id="L01",
        concept_id="CONCEPT_001",
        cell_id="citation",
        slots=slots,
        boundaries=b,
        morphs=(m0, m1),
        etymon_id="ETY_001",
    )

    comp_init = syllabify_word(comp, stress_system="initial")
    toks_init = apply_stress_mark_to_form_tokens(
        comp_init, transcribe_stress=True, stress_system="initial"
    )
    assert toks_init == ("p", "ˈa", "t", "a", "+", "k", "ˌo", "l", "o")
    assert sum(1 for t in toks_init if t.startswith("ˈ")) == 1
    assert sum(1 for t in toks_init if t.startswith("ˌ")) == 1
    for tok in toks_init:
        assert validate_cldf_segment_token(tok) == tok

    comp_final = syllabify_word(comp, stress_system="final")
    toks_final = apply_stress_mark_to_form_tokens(
        comp_final, transcribe_stress=True, stress_system="final"
    )
    assert toks_final == ("p", "a", "t", "ˌa", "+", "k", "o", "l", "ˈo")
    assert sum(1 for t in toks_final if t.startswith("ˈ")) == 1
    assert sum(1 for t in toks_final if t.startswith("ˌ")) == 1


def test_tonal_onset_devoicing_registrogenesis_coupling_detector() -> None:
    from conlang_cognate_generation.engine.simulator import _is_onset_obstruent_devoicing_rule

    r_devoice_onset = ExecutableSoundRule(
        rule_id="R_DEV_ONS",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="onset",
    )
    r_devoice_coda = ExecutableSoundRule(
        rule_id="R_DEV_CODA",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
    )
    r_vowel = ExecutableSoundRule(
        rule_id="R_VOW",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        feature_delta={"high": "+"},
        syllable_position="any",
    )
    assert _is_onset_obstruent_devoicing_rule(r_devoice_onset) is True
    assert _is_onset_obstruent_devoicing_rule(r_devoice_coda) is False
    assert _is_onset_obstruent_devoicing_rule(r_vowel) is False


def test_track_bc_inherited_loan_replacement_retains_live_parent_form() -> None:
    """When an ancestor-borrowed concept is replaced with retained_synonym=True in a daughter,
    the retained synonym must be the live parent form (never a resurrected extinct Track-A root)."""
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        seed=606,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.4),
        lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2, synonymy_rate=0.40),
        noise=NoiseConfig.for_level(NoiseLevel.STERILE),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg, priors=priors)
    # Every leaf/internal retained synonym form must trace back to an actually living parent form!
    parent_by_child = {e.child_id: e.parent_id for e in bundle.phylogeny.edges}
    for nid, cmap in bundle.node_forms_by_node.items():
        pid = parent_by_child.get(nid)
        if pid is None:
            continue
        for cid, forms in cmap.items():
            if len(forms) >= 2:
                parent_etymons = {f.etymon_id for f in bundle.node_forms_by_node[pid][cid]}
                # Any retained synonym (forms[1:]) that is not newly coined/borrowed on this branch
                # must share its etymon with a form that actually existed at the parent node (or be a loan on this branch).
                for syn in forms[1:]:
                    if not syn.is_loan:
                        assert syn.etymon_id in parent_etymons or any(
                            ev.branch_id == f"{pid}->{nid}" and cid in ev.affected_concept_ids
                            for ev in bundle.events.events
                        )

