"""Comprehensive verification suite for SynthPhylo phonotactics-v2, stress, and realism.

Covers all 5 acceptance test groups:
1. Model C + exact 1D chain FFBS + exact accept/reject + all 7 lexical mutation leak sites.
2. Multi-family leaf-realism benchmark across ``open`` and all scenario presets.
3. Live-lexicon cluster-tension repair hazard boost (same-branch + daughter inheritance).
4. First-class ``"lexical"`` free stress, Verner's Law, ``prosody_shift``, and partial
   fieldwork ``ˈ`` transcription export (export-only RNG isolation, zero-leakage).
5. CRN invariance, Bybee-signed lexeme-wide paradigm diffusion coherence, Oracle 100%
   self-replay parity, and ``truth/rule_extensions.json`` exactness (+ cross-repo check).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import pycldf
import pytest

from conlang_cognate_generation.engine.simulator import (
    _apply_rule_to_lexicon,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.cldf_writer import (
    apply_stress_mark_to_form_tokens,
    resolve_leaf_stress_transcription_map,
    validate_cldf_segment_token,
    verify_zero_leakage_bundle,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import _build_external_substrate_form
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    build_stem_word_form,
    ensure_inventory_coverage,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_sporadic_branch_mutation,
    should_skip_lexeme_diffusion,
)
from conlang_cognate_generation.lexicon.replacement import trigger_lexical_replacement
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
)
from conlang_cognate_generation.morphology.paradigms import (
    build_paradigm_templates,
    inflect_stem,
)
from conlang_cognate_generation.phonology.features import get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import (
    PhonotacticSampler,
    measure_lexicon_cluster_tension,
    select_donor_envelope,
)
from conlang_cognate_generation.phonology.prosody import (
    sample_standalone_stress_shift,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    sample_family_rule_propensities,
    sample_next_sound_rule,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    primary_stressed_syllable_index,
    primary_stressed_vowel_index,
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
    ProtoLexiconTruthFile,
    RuleExtensionsTruthFile,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    WordForm,
)


# ---------------------------------------------------------------------------
# 1. Model C + Exact 1D Chain FFBS + Exact Accept/Reject + All 7 Leak Sites
# ---------------------------------------------------------------------------


def test_model_c_pair_word_contrasts_and_donor_envelope_stratification() -> None:
    priors = load_bundled_priors(verify_sha256=True)
    phono = priors.phonotactic
    assert phono.schema_version == "phonotactic-priors-v2"
    assert phono.phonotactic_model is not None
    assert len(phono.donor_envelopes) >= 250

    # Zero overlap with benchmark families/datasets
    excluded_clades = {"Indo-European", "Romance", "Polynesian", "Burmish", "Lolo-Burmese"}
    excluded_datasets = {
        "walworthpolynesian",
        "hillburmish",
        "iecor",
        "meloniromance",
        "saenkoromance",
    }
    fam_roots = set()
    for env in phono.donor_envelopes:
        fam_roots.add(env["family_root"])
        assert env["family_root"] not in excluded_clades
        assert env["donor_id"].split(":", 1)[0] not in excluded_datasets
    assert len(fam_roots) >= 150

    # Compact Model B + C blob (< 80 KB)
    model_kb = len(json.dumps(phono.phonotactic_model, separators=(",", ":")).encode("utf-8")) / 1024.0
    assert model_kb < 80.0, f"Model B+C JSON blob too large: {model_kb:.2f} KB"

    # Build sampler on rich inventory covering test contrasts
    consonants = ("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "z", "dz", "r", "l", "ʔ", "h", "w", "j")
    vowels = ("a", "e", "i", "o", "u")
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    sampler = PhonotacticSampler(
        consonants,
        vowels,
        phonotactic_priors=phono,
        grammar=gram,
    )

    # Pairwise blind-spot checks
    c_idx = {s: i for i, s in enumerate(sampler.consonants)}
    onset_lp = sampler._log_pot["onset_CC"]
    medial_lp = sampler._log_pot["medial_CC"]
    coda_lp = sampler._log_pot["coda_CC"]

    assert onset_lp[c_idx["t"], c_idx["r"]] > onset_lp[c_idx["r"], c_idx["g"]]
    assert onset_lp[c_idx["p"], c_idx["l"]] > onset_lp[c_idx["l"], c_idx["t"]]
    assert onset_lp[c_idx["s"], c_idx["t"]] > onset_lp[c_idx["m"], c_idx["t"]]
    assert onset_lp[c_idx["p"], c_idx["l"]] > onset_lp[c_idx["m"], c_idx["n"]]
    assert onset_lp[c_idx["t"], c_idx["r"]] > onset_lp[c_idx["ʔ"], c_idx["r"]]

    assert medial_lp[c_idx["m"], c_idx["p"]] > medial_lp[c_idx["n"], c_idx["p"]]
    assert medial_lp[c_idx["k"], c_idx["t"]] > medial_lp[c_idx["g"], c_idx["t"]]

    assert coda_lp[c_idx["n"], c_idx["t"]] > coda_lp[c_idx["dz"], c_idx["n"]]
    assert coda_lp[c_idx["s"], c_idx["t"]] > coda_lp[c_idx["s"], c_idx["r"]]
    assert coda_lp[c_idx["k"], c_idx["s"]] > coda_lp[c_idx["t"], c_idx["n"]]

    # Word-level log-probability contrasts
    assert sampler.score_word_joint_logprob(("k", "a", "m", "p", "a")) > sampler.score_word_joint_logprob(("k", "a", "n", "p", "a"))
    assert sampler.score_word_joint_logprob(("a", "k", "t", "a")) > sampler.score_word_joint_logprob(("a", "g", "t", "a"))
    assert sampler.score_word_joint_logprob(("t", "r", "a", "m", "a")) > sampler.score_word_joint_logprob(("r", "g", "a", "n", "t", "a"))
    assert sampler.score_word_joint_logprob(("p", "l", "i", "n", "a")) > sampler.score_word_joint_logprob(("k", "t", "i", "g", "a"))


def test_ffbs_t0_roots_ety_pool_and_coverage_zero_violations() -> None:
    priors = load_bundled_priors(verify_sha256=True)
    consonants = ("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "f", "r", "l", "w", "j", "ʔ", "h")
    vowels = ("a", "e", "i", "o", "u")

    # 1. N = 2,000 FFBS + exact accept/reject words across diverse donor envelopes -> 0% violations
    n_total = 2000
    n_viols = 0
    n_dbl_laryn = 0
    rng = np.random.default_rng(202612)
    for env_i in range(10):
        cfg = SimulationConfig.from_preset(PresetName.OPEN, seed=100 + env_i)
        env = select_donor_envelope(cfg, priors.phonotactic, np.random.default_rng(700 + env_i))
        assert env is not None
        gram = env.to_grammar()
        sampler = PhonotacticSampler(
            consonants,
            vowels,
            phonotactic_priors=priors.phonotactic,
            donor_envelope=env,
            grammar=gram,
        )
        for _ in range(n_total // 10):
            skel = sampler.sample_skeleton(rng, min_length=2, max_length=7)
            segs = sampler.sample_segments(skel, rng)
            slots = tuple(SegSlot(slot_id=f"s{k}", symbol=s, morph_id="m0") for k, s in enumerate(segs))
            if find_phonotactic_violations(slots, (), gram):
                n_viols += 1
            for a, b in zip(segs, segs[1:]):
                if a in ("h", "ʔ") and b in ("h", "ʔ"):
                    n_dbl_laryn += 1
    assert n_viols == 0, f"Expected 0 grammar violations in 2,000 FFBS roots, got {n_viols}"
    assert n_dbl_laryn == 0, f"Expected 0 double-laryngeal pairs in 2,000 FFBS roots, got {n_dbl_laryn}"

    # 2. Leak sites 1, 2, 3: root core lexicon + ETY_POOL + ensure_inventory_coverage (incl. ʔ)
    cfg_cov = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=888,
        lexicon=LexiconConfig(num_core_concepts=60, latent_pool_multiplier=2),
    )
    env_cov = select_donor_envelope(cfg_cov, priors.phonotactic, np.random.default_rng(888))
    assert env_cov is not None
    gram_cov = env_cov.to_grammar()
    init_res = initialize_proto_lexicon(
        cfg_cov,
        priors,
        consonants,
        vowels,
        np.random.default_rng(888),
        grammar=gram_cov,
        donor_envelope=env_cov,
        syllabify_fn=lambda f: syllabify_word(f, grammar=gram_cov, stress_system="penultimate"),
    )
    all_init_forms = [
        f
        for lex in (init_res.core_lexicon, init_res.latent_pool)
        for ent in lex.values()
        for f in ent.citation_forms
    ]
    assert len(all_init_forms) >= 180
    for f in all_init_forms:
        viols = find_phonotactic_violations(f.slots, f.boundaries, gram_cov)
        assert not viols, f"t=0 form {f.form_id} ({f.serialize_tokens()}) violated grammar: {viols}"
        syms = [s.symbol for s in f.slots]
        # Verify glottal stop never forms #ʔC onset cluster with a true consonant (*ʔrama / *ʔtaka)
        if len(syms) >= 2 and syms[0] == "ʔ":
            assert get_feature_vector(syms[1])["consonantal"] == "-", f"Illegal #ʔC cluster: {syms}"

    # Explicitly stress-test ensure_inventory_coverage with an unattested glottal stop 'ʔ'
    missing_c = ("p", "t", "k", "m", "n", "s", "r", "l", "ʔ")
    small_core = {
        f"CONCEPT_{i:03d}": LexemeEntry(
            concept_id=f"CONCEPT_{i:03d}",
            pos=PartOfSpeech.NOUN,
            citation_forms=(
                build_stem_word_form(
                    form_id=f"F_N00_C{i:03d}",
                    variety_id="N00",
                    concept_id=f"CONCEPT_{i:03d}",
                    etymon_id=f"ETY_{i:03d}",
                    segments=("t", "r", "a", "m", "a") if i % 2 == 0 else ("p", "l", "i", "n", "a"),
                    rng=np.random.default_rng(100 + i),
                    syllabify_fn=lambda f: syllabify_word(f, grammar=gram_cov),
                ),
            ),
        )
        for i in range(1, 12)
    }
    seen_cov = {
        tuple(s.symbol for s in ent.citation_forms[0].slots) for ent in small_core.values()
    }
    cov_sampler = PhonotacticSampler(
        missing_c,
        vowels,
        phonotactic_priors=priors.phonotactic,
        donor_envelope=env_cov,
        grammar=gram_cov,
    )
    injected = ensure_inventory_coverage(
        small_core,
        {},
        missing_c,
        vowels,
        seen_cov,
        grammar=gram_cov,
        sampler=cov_sampler,
        rng=np.random.default_rng(42),
        syllabify_fn=lambda f: syllabify_word(f, grammar=gram_cov),
    )
    assert "ʔ" in injected
    for ent in small_core.values():
        f = ent.citation_forms[0]
        assert not find_phonotactic_violations(f.slots, f.boundaries, gram_cov)
        syms = [s.symbol for s in f.slots]
        if len(syms) >= 2 and syms[0] == "ʔ":
            assert get_feature_vector(syms[1])["consonantal"] == "-", f"Coverage created *ʔC: {syms}"


def test_mutation_leak_sites_4_5_6_7_closed() -> None:
    priors = load_bundled_priors(verify_sha256=True)
    consonants = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "r", "l")
    vowels = ("a", "e", "i", "o", "u")
    cv_gram = SyllabificationGrammar(max_onset=1, max_coda=0)
    cc_gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    # Leak site 4: compound + boundary fusion repairs exposed cluster violations while keeping morphs contiguous
    m_l = Morph(morph_id="m_left", etymon_id="ETY_L", role=MorphRole.COMPOUND_STEM)
    m_r = Morph(morph_id="m_right", etymon_id="ETY_R", role=MorphRole.ROOT)
    # Compound *pak+trama fused under max_onset=1, max_coda=0 -> k+tr is illegal -> repaired via epenthesis!
    comp_slots = tuple(
        SegSlot(slot_id=f"s{i}", symbol=sym, morph_id=("m_left" if i < 3 else "m_right"))
        for i, sym in enumerate(("p", "a", "k", "t", "r", "a", "m", "a"))
    )
    comp_form = syllabify_word(
        WordForm(
            form_id="F_N01_COMP",
            variety_id="N01",
            concept_id="CONCEPT_001",
            slots=comp_slots,
            boundaries=(
                BoundarySlot(
                    boundary_id="b0",
                    symbol="+",
                    after_slot_index=2,
                    left_morph_id="m_left",
                    right_morph_id="m_right",
                ),
            ),
            morphs=(m_l, m_r),
            etymon_id="ETY_R",
        ),
        grammar=cc_gram,
    )
    lex_comp = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(comp_form,)
        )
    }
    fus = apply_boundary_fusion(
        lex_comp,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=0.5,
        rng=np.random.default_rng(7),
        fusion_probability=1.0,
        boundary_symbol="+",
        available_vowels=vowels,
        grammar=cv_gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    fused_form = fus.lexemes["CONCEPT_001"].citation_forms[0]
    assert not find_phonotactic_violations(fused_form.slots, fused_form.boundaries, cv_gram)
    # Slices remain valid & contiguous!
    slices = fused_form.compute_morpheme_slices()
    assert len(slices) == 2

    # Leak site 4b: replacement coinages respect grammar
    profiles = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001",
            is_latent=False,
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
        )
    }
    rep = trigger_lexical_replacement(
        lex_comp,
        {},
        profiles,
        consonants,
        vowels,
        variety_id="N01",
        branch_id="N00->N01",
        step_order_start=2,
        time_from_root_ky=1.0,
        dt_ky=5.0,
        r_lex_branch=5.0,
        lexicon_config=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        rng=np.random.default_rng(11),
        priors=priors,
        grammar=cv_gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    for ent in rep.core_lexicon.values():
        for f in ent.citation_forms:
            if f.form_id != comp_form.form_id and f.etymon_id != comp_form.etymon_id:
                assert not find_phonotactic_violations(f.slots, f.boundaries, cv_gram)

    # Leak site 5: paradigm templates & clade affixation under max_coda=0 never leave bare "C" affixes
    m_cfg = MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4)
    tmpls = build_paradigm_templates(
        m_cfg, consonants, vowels, np.random.default_rng(19), priors=priors, grammar=cv_gram
    )
    for pos, tmpl in tmpls.templates.items():
        for cell in tmpl.cells:
            if cell.segments:
                assert any(get_feature_vector(s)["syllabic"] == "+" for s in cell.segments), (
                    f"Bare consonant paradigm affix {cell.segments} under max_coda=0 ({pos})"
                )
    stem_cv = build_stem_word_form(
        form_id="F_N01_STEM",
        variety_id="N01",
        concept_id="CONCEPT_001",
        etymon_id="ETY_001",
        segments=("p", "a", "t", "a"),
        rng=np.random.default_rng(19),
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    par = inflect_stem(
        stem_cv,
        tmpls.for_pos(PartOfSpeech.NOUN),
        variety_id="N01",
        concept_id="CONCEPT_001",
        form_id_prefix="F_N01_C001",
        available_vowels=vowels,
        grammar=cv_gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    for cell in par.cells:
        assert not find_phonotactic_violations(cell.form.slots, cell.form.boundaries, cv_gram)

    aff_lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(stem_cv,))}
    aff_res = apply_clade_affixation(
        aff_lex,
        profiles,
        consonants,
        vowels,
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(23),
        priors=priors,
        grammar=cv_gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    for f in aff_res.lexemes["CONCEPT_001"].citation_forms:
        assert not find_phonotactic_violations(f.slots, f.boundaries, cv_gram)

    # Leak site 6: external substrate borrowing stem respects grammar
    for k in range(30):
        ext_f = _build_external_substrate_form(
            concept_id="CONCEPT_001",
            step_order=k,
            recipient_branch_id="N00->N01",
            recipient_consonants=consonants,
            recipient_vowels=vowels,
            rng=np.random.default_rng(300 + k),
            priors=priors,
            grammar=cv_gram,
        )
        assert not find_phonotactic_violations(ext_f.slots, ext_f.boundaries, cv_gram)

    # Leak site 7: sporadic branch mutation rejects metathesis creating violations (e.g. b s e dz n -> b e s dz n)
    bad_meta_form = syllabify_word(
        build_stem_word_form(
            form_id="F_N01_META",
            variety_id="N01",
            concept_id="CONCEPT_001",
            etymon_id="ETY_001",
            segments=("p", "a", "t", "a", "k", "a"),
            rng=np.random.default_rng(29),
        ),
        grammar=cv_gram,
    )
    noise_hi = NoiseConfig(
        level=NoiseLevel.FIELDWORK_NOISY,
        leaf_word_noise_rate=0.5,
        lexical_diffusion_exception_rate=0.0,
        transcription_slip_rate=0.0,
        cognate_lumping_error_rate=0.0,
    )
    for k in range(25):
        sp = apply_sporadic_branch_mutation(
            {
                "CONCEPT_001": LexemeEntry(
                    concept_id="CONCEPT_001",
                    pos=PartOfSpeech.NOUN,
                    citation_forms=(bad_meta_form,),
                )
            },
            noise_hi,
            branch_id="N00->N01",
            step_order=k,
            time_from_root_ky=1.0,
            rng=np.random.default_rng(500 + k),
            inventory=consonants + vowels,
            grammar=cv_gram,
            syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
        )
        out_f = sp.lexemes["CONCEPT_001"].citation_forms[0]
        assert not find_phonotactic_violations(out_f.slots, out_f.boundaries, cv_gram), (
            f"Sporadic mutation created violation: {out_f.serialize_tokens()}"
        )


# ---------------------------------------------------------------------------
# 2. Multi-Family Leaf-Realism Benchmark & Single-Site Syncope / DSL Projection
# ---------------------------------------------------------------------------


def test_single_site_syncope_epenthesis_filter_and_dsl_projection() -> None:
    # Single-site post-tonic syncope V > Ø / ˈV C _ C V must NEVER collapse 'hamnopi' -> 'hmnop' or 'atakata' -> 'atkta'
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    pcfg = ProsodyToneConfig(stress_system="initial")
    syncope_rule = ExecutableSoundRule(
        rule_id="R_TEST_POSTTONIC_SYNCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
        syllable_position="unstressed",
        min_domain_slots_after=3,
        min_domain_syllables_before=3,
        enforce_hard_pronounceability=True,
    )
    for segs in (("h", "a", "m", "n", "o", "p", "i"), ("a", "t", "a", "k", "a", "t", "a")):
        form = syllabify_word(
            build_stem_word_form(
                form_id="F_TEST",
                variety_id="N01",
                concept_id="CONCEPT_001",
                etymon_id="ETY_001",
                segments=segs,
                rng=np.random.default_rng(41),
            ),
            grammar=gram,
            stress_system="initial",
        )
        out, _, _ = apply_rule_to_form(form, syncope_rule, grammar=gram, prosody_cfg=pcfg)
        old_v = sum(1 for s in form.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
        new_v = sum(1 for s in out.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
        assert old_v - new_v <= 1, f"Syncope deleted >1 vowel: {segs} -> {[s.symbol for s in out.slots]}"
        assert "".join(s.symbol for s in out.slots) not in ("hmnop", "atkta")

    # DSL projection emits bracketed per-slot $CLASS[@stressed]/$CLASS[@unstressed] + @coda/@onset (B2)
    dsl, _ = compile_rule_dsl_projection(syncope_rule)
    assert "$VOWEL[@stressed]" in dsl and "@unstressed" in dsl and "_" in dsl
    pretonic_rule = ExecutableSoundRule(
        rule_id="R_TEST_PRETONIC_SYNCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+", "_stressed": "+"}),
        syllable_position="unstressed",
    )
    pre_dsl, _ = compile_rule_dsl_projection(pretonic_rule)
    assert "$VOWEL[@stressed]" in pre_dsl and "@stressed @unstressed" not in pre_dsl

    verner_rule = ExecutableSoundRule(
        rule_id="R_TEST_VERNER_DSL",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "-"},
        feature_delta={"voice": "+"},
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        left_context_predicates=({"syllabic": "+", "_stressed": "-"},),
        right_context_predicates=({"syllabic": "+"},),
    )
    verner_dsl, _ = compile_rule_dsl_projection(verner_rule)
    assert "$VOWEL[@unstressed]" in verner_dsl

    coda_del = ExecutableSoundRule(
        rule_id="R_CODA_DEL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        target_symbols=("t",),
        syllable_position="coda",
    )
    coda_dsl, _ = compile_rule_dsl_projection(coda_del)
    assert "@coda" in coda_dsl and "_ #" not in coda_dsl

    # Cross-check downstream cognate_reconstruction ForwardRuleEngine parsing & exact replay (B2)
    try:
        from cognate_reconstruction.rules.forward_engine import (
            ForwardRuleEngine,
            parse_forward_rule,
        )

        parsed_post = parse_forward_rule(dsl, rule_id="POST_SYNC")
        assert parsed_post.left_context[0].prosodic_slot == "stressed"
        assert parsed_post.environment_prosodic_anchor == "unstressed"
        eng = ForwardRuleEngine()
        replay_post = eng.apply_rule(parsed_post, ("p", "ˈa", "t", "a", "k", "a", "t", "a"))
        assert replay_post.output_segments == ("p", "ˈa", "t", "k", "a", "t", "a")

        parsed_pre = parse_forward_rule(pre_dsl, rule_id="PRE_SYNC")
        assert parsed_pre.right_context[1].prosodic_slot == "stressed"
        assert parsed_pre.environment_prosodic_anchor == "unstressed"
        replay_pre = eng.apply_rule(parsed_pre, ("p", "a", "t", "a", "k", "ˈa", "t", "a"))
        assert replay_pre.output_segments == ("p", "a", "t", "k", "ˈa", "t", "a")

        parsed_verner = parse_forward_rule(verner_dsl, rule_id="VERNER")
        assert parsed_verner.left_context[0].prosodic_slot == "unstressed"

        parsed_coda = parse_forward_rule(coda_dsl, rule_id="CODA_DEL")
        assert parsed_coda.environment_prosodic_anchor == "coda"
    except ImportError:
        pass


def test_b1_blind_cc_vowel_delete_and_heldout_seeds_3101_to_3404() -> None:
    """B1 regression: single-site <=1 vowel guard + step-4a upgrade across held-out seeds 3101..3404."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    blind_cc = ExecutableSoundRule(
        rule_id="R_REPRO_BLIND_CC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        left_context_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        syllable_position="any",
    )
    repro_words = (
        ("a", "t", "a", "k", "a", "t", "a"),
        ("h", "a", "m", "n", "o", "p", "i"),
        ("b", "o", "m", "a", "ɲ", "e"),
        ("m", "o", "l", "e", "r", "a", "l"),
        ("p", "a", "t", "a", "k", "a", "t", "a"),
    )
    for ss in ("initial", "penultimate", "lexical", "none"):
        pcfg = ProsodyToneConfig(stress_system=ss)
        for segs in repro_words:
            f = syllabify_word(
                build_stem_word_form(
                    form_id="F_REPRO",
                    variety_id="N01",
                    concept_id="CONCEPT_001",
                    etymon_id="ETY_001",
                    segments=segs,
                    rng=np.random.default_rng(7),
                ),
                grammar=gram,
                stress_system=ss,
            )
            st_idx_before = primary_stressed_vowel_index(f)
            out, _, _ = apply_rule_to_form(f, blind_cc, grammar=gram, prosody_cfg=pcfg)
            old_v = sum(1 for s in f.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
            new_v = sum(1 for s in out.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
            assert old_v - new_v <= 1
            out_str = "".join(s.symbol for s in out.slots)
            # Single-site deletion prevents multi-vowel collapse ("atkta", "bmɲe", "mlral", "ptkata");
            # Iter-7 SP2 evaluates #hmn- onset hard pronounceability at candidate-proposal time
            # rather than silently skipping `h a m n o p i` inside apply_rule_to_form.
            assert out_str not in ("atkta", "bmɲe", "mlral", "ptkata")
            # Primary stressed vowel must never be deleted by an unanchored medial C_C rule
            if ss != "none" and st_idx_before is not None:
                st_sid = next(
                    syl.nucleus_slot_ids[0] for syl in f.syllables if syl.stressed and syl.nucleus_slot_ids
                )
                assert any(s.slot_id == st_sid for s in out.slots), (
                    f"Stressed vowel deleted under {ss}: {segs} -> {out_str}"
                )

    # Held-out seeds 3101..3404 (incl. fusional seed 3303): <3% leaf viols, 0 periph non-sibilant CCC
    priors = load_bundled_priors(verify_sha256=True)
    for preset in (PresetName.FUSIONAL_PARADIGMATIC, PresetName.OPEN):
        tot = viols = periph_ccc = coda_cc = 0
        for seed in (3101, 3202, 3303, 3404):
            base = SimulationConfig.from_preset(preset, seed=seed)
            cfg = base.model_copy(
                update={
                    "family_id": f"HELDOUT_{seed}",
                    "tree": base.tree.model_copy(update={"num_leaves": 6}),
                    "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 30}),
                    "oracle": OracleConfig(enabled=False),
                }
            )
            bundle = simulate_family(cfg, priors=priors)
            # Confirm no step-4a blind `$VOWEL > Ø / $CONSONANT _ $CONSONANT` rule was emitted
            for r in bundle.branch_rules.rules:
                if r.operation == "delete" and r.target_predicate.get("syllabic") == "+":
                    assert r.dsl_projection != "$VOWEL > Ø / $CONSONANT _ $CONSONANT"
            gmap = {
                nid: SyllabificationGrammar(max_onset=gd["max_onset"], max_coda=gd["max_coda"])
                for nid, gd in bundle.proto_lexicons.node_syllable_grammars.items()
            }
            for f in bundle.leaf_forms:
                tot += 1
                if find_phonotactic_violations(f.slots, f.boundaries, gmap[f.variety_id]):
                    viols += 1
                syms = [s.symbol for s in f.slots]
                is_v = [get_feature_vector(s)["syllabic"] == "+" for s in syms]
                i = 0
                while i < len(syms):
                    if not is_v[i]:
                        j = i
                        while j < len(syms) and not is_v[j]:
                            j += 1
                        run = syms[i:j]
                        if j == len(syms) and len(run) >= 2:
                            coda_cc += 1
                        if (
                            len(run) >= 3
                            and (i == 0 or j == len(syms))
                            and not any(x in ("s", "z", "ʃ", "ʒ") for x in run)
                        ):
                            periph_ccc += 1
                        i = j
                    else:
                        i += 1
        assert viols / max(1, tot) < 0.03, f"{preset.value} held-out viols {viols}/{tot}"
        assert periph_ccc == 0, f"{preset.value} held-out periph non-sibilant CCC={periph_ccc}"
        if preset is PresetName.OPEN:
            assert coda_cc > 0, "Expected non-zero realistic coda CC on held-out open families"


def test_m1_geminate_check_m2_hiatus_vowel_index_and_m4_paradigm_recheck() -> None:
    """Regressions for M1 (np.bool_ geminate check + fmax), M2 (stressed_vowel_index), M4 (paradigm seam loop)."""
    priors = load_bundled_priors(verify_sha256=True)
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    sampler = PhonotacticSampler(
        ("p", "t", "k", "m", "n"),
        ("a", "e", "i", "o", "u"),
        phonotactic_priors=priors.phonotactic,
        grammar=gram,
    )
    # M1: consonant geminate MUST be rejected by _has_grammar_or_hard_violation
    assert sampler._has_grammar_or_hard_violation(("a", "p", "p", "a"), gram) is True
    assert sampler._has_grammar_or_hard_violation(("a", "p", "t", "a"), gram) is False

    # M2: Hiatus VV form `l aː i` with stress on `i` yields stressed_vowel_index == 1 (invariant to VV splitting)
    hiatus_form = syllabify_word(
        build_stem_word_form(
            form_id="F_HIATUS",
            variety_id="N00",
            concept_id="CONCEPT_001",
            etymon_id="ETY_001",
            segments=("l", "aː", "i"),
            rng=np.random.default_rng(3),
        ).model_copy(update={"lexical_stress_slot_id": "S_F_HIATUS_2"}),
        grammar=gram,
        stress_system="lexical",
    )
    assert primary_stressed_syllable_index(hiatus_form) == 1
    assert primary_stressed_vowel_index(hiatus_form) == 1

    # M4: Multi-consonant affix attached to closed stem under max_onset=1, max_coda=0 resolves all seam violations
    cv_gram = SyllabificationGrammar(max_onset=1, max_coda=0)
    from conlang_cognate_generation.morphology.paradigms import (
        ParadigmAffixSpec,
        _inflect_single_cell_spec,
    )

    stem = syllabify_word(
        build_stem_word_form(
            form_id="F_M4_STEM",
            variety_id="N01",
            concept_id="CONCEPT_001",
            etymon_id="ETY_001",
            segments=("p", "a", "t", "a"),
            rng=np.random.default_rng(5),
        ),
        grammar=cv_gram,
    )
    bad_affix = ParadigmAffixSpec(
        cell_id="pl",
        features=("PL",),
        is_citation=False,
        role=MorphRole.SUFFIX,
        etymon_id="ETY_AFF_M4",
        segments=("k", "t", "a"),
    )
    cell = _inflect_single_cell_spec(
        stem,
        bad_affix,
        target_variety="N01",
        target_concept="CONCEPT_001",
        base_prefix="F_M4",
        available_vowels=("a", "i", "u"),
        eff_policy=None,  # type: ignore[arg-type]
        eff_tone_map=None,
        tone_targets_map=None,
        eff_checked=(),
        grammar=cv_gram,
        syllabify_fn=lambda f: syllabify_word(f, grammar=cv_gram),
    )
    assert not find_phonotactic_violations(cell.form.slots, cell.form.boundaries, cv_gram), (
        f"M4 residual seam violation: {cell.form.serialize_tokens()}"
    )


def test_multi_family_leaf_realism_across_open_and_presets() -> None:
    priors = load_bundled_priors(verify_sha256=True)
    presets_and_seeds: list[tuple[PresetName, tuple[int, ...]]] = [
        (PresetName.OPEN, (1000, 1017, 1034, 1051)),
        (PresetName.STANDARD, (1000, 1017)),
        (PresetName.TONAL_SINOSPHERE, (1000, 1017)),
        (PresetName.ICELANDIC_ISOLATE, (1000, 1017)),
        (PresetName.FUSIONAL_PARADIGMATIC, (1000, 1017)),
        (PresetName.HIGH_CONTACT_SPRACHBUND, (1000, 1017)),
    ]

    total_roots = 0
    root_viols = 0
    total_leaves = 0
    leaf_viols = 0
    periph_ccc = 0
    zero_v = 0
    dbl_laryn = 0
    cluster_preset_onset_cc = 0
    cluster_preset_leaves = 0

    for preset, seeds in presets_and_seeds:
        p_leaves = 0
        p_viols = 0
        for seed in seeds:
            base = SimulationConfig.from_preset(preset, seed=seed)
            cfg = base.model_copy(
                update={
                    "family_id": f"REALISM_{seed}",
                    "tree": base.tree.model_copy(update={"num_leaves": 5}),
                    "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 30}),
                    "oracle": OracleConfig(enabled=False),
                }
            )
            bundle = simulate_family(cfg, priors=priors)
            gram_by_node = {
                nid: SyllabificationGrammar(
                    max_onset=gd["max_onset"], max_coda=gd["max_coda"]
                )
                for nid, gd in bundle.proto_lexicons.node_syllable_grammars.items()
            }
            root_id = bundle.phylogeny.root_id
            for forms in bundle.node_forms_by_node[root_id].values():
                total_roots += 1
                if find_phonotactic_violations(forms[0].slots, forms[0].boundaries, gram_by_node[root_id]):
                    root_viols += 1

            for f in bundle.leaf_forms:
                g = gram_by_node[f.variety_id]
                total_leaves += 1
                p_leaves += 1
                if find_phonotactic_violations(f.slots, f.boundaries, g):
                    leaf_viols += 1
                    p_viols += 1
                syms = [s.symbol for s in f.slots]
                is_v = [get_feature_vector(s)["syllabic"] == "+" for s in syms]
                if not any(is_v):
                    zero_v += 1
                i = 0
                while i < len(syms):
                    if not is_v[i]:
                        j = i
                        while j < len(syms) and not is_v[j]:
                            j += 1
                        run = syms[i:j]
                        if i == 0 and len(run) >= 2 and preset in (
                            PresetName.ICELANDIC_ISOLATE,
                            PresetName.FUSIONAL_PARADIGMATIC,
                        ):
                            cluster_preset_onset_cc += 1
                        if len(run) >= 3 and (i == 0 or j == len(syms)):
                            # Non-sibilant peripheral CCC collapse (like #hmn- or -sdzn#)
                            if not any(seg in ("s", "z", "ʃ", "ʒ") for seg in run):
                                periph_ccc += 1
                        for a, b in zip(run, run[1:]):
                            if a in ("h", "ʔ") and b in ("h", "ʔ"):
                                dbl_laryn += 1
                        i = j
                    else:
                        i += 1
                if preset in (PresetName.ICELANDIC_ISOLATE, PresetName.FUSIONAL_PARADIGMATIC):
                    cluster_preset_leaves += 1

        preset_viol_rate = p_viols / max(1, p_leaves)
        assert preset_viol_rate < 0.03, (
            f"Preset {preset.value} leaf violation rate {preset_viol_rate:.2%} >= 3%"
        )

    assert root_viols == 0, f"Expected 0 root violations across {total_roots} roots, got {root_viols}"
    assert leaf_viols / max(1, total_leaves) < 0.03
    assert zero_v == 0
    assert dbl_laryn == 0
    assert periph_ccc == 0
    # Non-sterile: cluster-licensing presets retain genuine onset clusters
    assert cluster_preset_onset_cc > 0 and cluster_preset_leaves > 0


# ---------------------------------------------------------------------------
# 3. Live-Lexicon Cluster-Tension Repair Hazard Boost (Same-Branch + Daughter)
# ---------------------------------------------------------------------------


def test_live_lexicon_cluster_tension_same_branch_and_daughter_inheritance() -> None:
    priors = load_bundled_priors(verify_sha256=True)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "r", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=55)
    props = sample_family_rule_propensities(cfg, priors, np.random.default_rng(55))

    def _mk_forms(word_list: list[tuple[str, ...]]) -> tuple[WordForm, ...]:
        return tuple(
            syllabify_word(
                build_stem_word_form(
                    form_id=f"F_N01_C{i:03d}",
                    variety_id="N01",
                    concept_id=f"CONCEPT_{i:03d}",
                    etymon_id=f"ETY_{i:03d}",
                    segments=segs,
                    rng=np.random.default_rng(50 + i),
                ),
                grammar=gram,
            )
            for i, segs in enumerate(word_list, start=1)
        )

    clean_forms = _mk_forms(
        [
            ("p", "a", "t", "a"),
            ("k", "a", "m", "p", "a"),
            ("s", "i", "n", "t", "a"),
            ("m", "o", "l", "a"),
            ("r", "a", "n", "d", "a"),
            ("t", "a", "k", "a"),
            ("b", "e", "l", "a"),
            ("g", "u", "n", "u"),
            ("p", "o", "n", "d", "o"),
            ("l", "i", "m", "b", "a"),
        ]
        * 3
    )
    tense_forms = _mk_forms(
        [
            ("a", "n", "p", "a"),
            ("o", "m", "t", "a"),
            ("i", "n", "k", "a"),
            ("e", "m", "k", "u"),
            ("a", "g", "t", "a"),
            ("o", "b", "k", "a"),
            ("i", "p", "d", "a"),
            ("u", "t", "g", "a"),
            ("a", "m", "p", "t", "r", "a"),
            ("e", "n", "k", "s", "l", "a"),
        ]
        * 3
    )

    t_clean = measure_lexicon_cluster_tension(clean_forms, gram)
    t_tense = measure_lexicon_cluster_tension(tense_forms, gram)
    assert t_clean.is_elevated is False
    assert t_clean.assimilation_family_mult == 1.0
    assert t_clean.de_repair_family_mult == 1.0

    assert t_tense.is_elevated is True
    assert t_tense.excess_het_nc >= 6
    assert t_tense.excess_voice_clash >= 6
    assert t_tense.n_heavy_ccc >= 6
    assert t_tense.assimilation_family_mult > 1.8
    assert t_tense.de_repair_family_mult > 1.8
    assert t_tense.nasal_place_cand_mult > 2.5
    assert t_tense.voicing_assim_cand_mult > 2.5
    assert t_tense.anaptyxis_cand_mult > 2.5

    # Compare repair-rule sampling frequency on clean vs tense live lexicons
    def _count_repairs(forms: tuple[WordForm, ...], n_trials: int = 80) -> int:
        hits = 0
        for k in range(n_trials):
            drawn = sample_next_sound_rule(
                inv,
                forms,
                props,
                cfg,
                priors,
                np.random.default_rng(4000 + k),
                rule_index=k,
                branch_id="N01_to_L01",
                grammar=gram,
            )
            for r in drawn:
                if r.rule_family in (RuleFamily.ASSIMILATION, RuleFamily.DELETION_EPENTHESIS):
                    hits += 1
                    break
        return hits

    clean_repairs = _count_repairs(clean_forms)
    tense_repairs = _count_repairs(tense_forms)
    assert tense_repairs > clean_repairs, (
        f"Expected live tension boost to increase repairs ({tense_repairs} vs {clean_repairs})"
    )

    # Daughter inheritance & automatic turn-off once resolved:
    # Passing tense_forms unchanged into a daughter branch keeps tension elevated,
    # while applying nasal place assimilation + voicing assimilation + anaptyxis turns it off.
    daughter_tension = measure_lexicon_cluster_tension(tense_forms, gram)
    assert daughter_tension.is_elevated is True

    resolved_forms = _mk_forms(
        [
            ("a", "m", "p", "a"),
            ("o", "n", "t", "a"),
            ("i", "ŋ", "k", "a"),
            ("e", "ŋ", "k", "u"),
            ("a", "k", "t", "a"),
            ("o", "p", "k", "a"),
            ("i", "b", "d", "a"),
            ("u", "d", "g", "a"),
            ("a", "m", "p", "a", "t", "r", "a"),
            ("e", "n", "k", "a", "s", "a", "l", "a"),
        ]
        * 3
    )
    resolved_tension = measure_lexicon_cluster_tension(resolved_forms, gram)
    assert resolved_tension.is_elevated is False
    assert resolved_tension.assimilation_family_mult == 1.0
    assert resolved_tension.de_repair_family_mult == 1.0


# ---------------------------------------------------------------------------
# 4. "lexical" Stress, Verner's Law, prosody_shift, & Partial Fieldwork ˈ Export
# ---------------------------------------------------------------------------


def test_lexical_stress_verner_prosody_shift_and_partial_fieldwork_export(tmp_path: Path) -> None:
    # 4a. Lexical stress sampling frequencies in open (~15-20%) and fusional_paradigmatic (~25%)
    open_lex_n = sum(
        1
        for s in range(200)
        if SimulationConfig.from_preset(PresetName.OPEN, seed=s).prosody_tone.stress_system == "lexical"
    )
    fus_lex_n = sum(
        1
        for s in range(200)
        if SimulationConfig.from_preset(PresetName.FUSIONAL_PARADIGMATIC, seed=s).prosody_tone.stress_system == "lexical"
    )
    assert 0.10 <= open_lex_n / 200.0 <= 0.26, f"open lexical share out of band: {open_lex_n}/200"
    assert 0.16 <= fus_lex_n / 200.0 <= 0.35, f"fusional lexical share out of band: {fus_lex_n}/200"

    # 4b. Lexical stress persistence across segmental rules + fallback on stressed vowel deletion
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    pcfg_lex = ProsodyToneConfig(stress_system="lexical")
    # Build two minimal-pair words differing ONLY in lexical stress slot: *ˈpata vs *paˈta
    base_form = build_stem_word_form(
        form_id="F_PIE_1",
        variety_id="N00",
        concept_id="CONCEPT_001",
        etymon_id="ETY_001",
        segments=("p", "a", "t", "a"),
        rng=np.random.default_rng(61),
    )
    stressed_first = syllabify_word(
        base_form.model_copy(update={"lexical_stress_slot_id": base_form.slots[1].slot_id}),
        grammar=gram,
        stress_system="lexical",
    )
    stressed_second = syllabify_word(
        base_form.model_copy(update={"lexical_stress_slot_id": base_form.slots[3].slot_id}),
        grammar=gram,
        stress_system="lexical",
    )
    assert primary_stressed_syllable_index(stressed_first) == 0
    assert primary_stressed_syllable_index(stressed_second) == 1

    # Authentic Verner's Law: VOICELESS_OBSTRUENT > [+voice] / V_unstressed _ V
    verner_rule = ExecutableSoundRule(
        rule_id="R_VERNER",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "-"},
        feature_delta={"voice": "+"},
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        left_context_predicates=({"syllabic": "+", "_stressed": "-"},),
        right_context_predicates=({"syllabic": "+"},),
    )
    out_first, _, chg1 = apply_rule_to_form(stressed_first, verner_rule, grammar=gram, prosody_cfg=pcfg_lex)
    out_second, _, chg2 = apply_rule_to_form(stressed_second, verner_rule, grammar=gram, prosody_cfg=pcfg_lex)
    # ˈpata (preceded by STRESSED vowel) stays pata; paˈta (preceded by UNSTRESSED vowel) voices to paˈda!
    assert not chg1 and out_first.serialize_tokens() == ("p", "a", "t", "a")
    assert chg2 and out_second.serialize_tokens() == ("p", "a", "d", "a")
    assert primary_stressed_syllable_index(out_second) == 1

    # Deleting the stressed vowel in paˈda shifts stress to the surviving adjacent syllable (index 0)
    apocope = ExecutableSoundRule(
        rule_id="R_APOCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        syllable_position="word_final",
    )
    out_apoc, _, chg_apoc = apply_rule_to_form(out_second, apocope, grammar=gram, prosody_cfg=pcfg_lex)
    assert chg_apoc and out_apoc.serialize_tokens() == ("p", "a", "d")
    assert primary_stressed_syllable_index(out_apoc) == 0

    # prosody_shift transitions "lexical" -> fixed/weight-sensitive stress
    inv_atonal = PhonemeInventory(consonants=("p", "t", "k", "m", "n"), vowels=("a", "i", "u"))
    targets = {
        sample_standalone_stress_shift("lexical", inv_atonal, np.random.default_rng(k))
        for k in range(30)
    }
    assert targets <= {"initial", "penultimate", "weight_sensitive", "final"}
    assert "initial" in targets  # PIE -> Germanic stress shift!

    # 4c. Partial fieldwork ˈ export, export-only RNG isolation, & zero-leakage
    cfg_0 = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=2027,
        family_id="SYNTH_STRESS_TEST",
        tree=TreeConfig(num_leaves=10, root_depth_ky=2.0),
        lexicon=LexiconConfig(num_core_concepts=15, latent_pool_multiplier=1),
        phonology=PhonologyConfig(leaf_stress_transcription_probability=0.0),
        prosody_tone=ProsodyToneConfig(stress_system="lexical"),
        oracle=OracleConfig(enabled=False),
    )
    cfg_35 = cfg_0.model_copy(
        update={
            "phonology": cfg_0.phonology.model_copy(
                update={"leaf_stress_transcription_probability": 0.35}
            )
        }
    )
    cfg_100 = cfg_0.model_copy(
        update={
            "phonology": cfg_0.phonology.model_copy(
                update={"leaf_stress_transcription_probability": 1.0}
            )
        }
    )

    sim_0 = simulate_family(cfg_0)
    sim_35 = simulate_family(cfg_35)
    sim_100 = simulate_family(cfg_100)
    # Export-only RNG isolation: simulation leaf_forms are 100% bit-for-bit identical!
    assert [f.serialize_tokens() for f in sim_0.leaf_forms] == [
        f.serialize_tokens() for f in sim_35.leaf_forms
    ] == [f.serialize_tokens() for f in sim_100.leaf_forms]

    # Export p=1.0 standard bundle + p=0.35 blind-leaf bundle
    exp_100 = export_simulation_bundle(
        sim_100, tmp_path / "std_100", blind_leaf_bundle=False, emit_workbench_payload=True
    )
    assert exp_100.validation_report.ok, exp_100.validation_report.errors
    assert all(exp_100.cldf_result.leaf_stress_transcribed.values())

    ds_100 = pycldf.Dataset.from_metadata(exp_100.cldf_result.metadata_path)
    marked_vowels = 0
    for row in ds_100["FormTable"]:
        segs = list(row["Segments"])
        row_marked = [t for t in segs if t.startswith("ˈ")]
        assert len(row_marked) >= 1, f"Expected ˈ mark on p=1.0 stressed leaf row: {segs}"
        for tok in row_marked:
            validate_cldf_segment_token(tok)
            assert get_feature_vector(tok[1:])["syllabic"] == "+", f"ˈ on non-vowel: {tok}"
            marked_vowels += 1
    assert marked_vowels > 0

    # Workbench payload matches cldf/forms.csv 100% on ˈ-marked tokens
    assert exp_100.workbench_result is not None
    wb_json = json.loads(exp_100.workbench_result.payload_path.read_text(encoding="utf-8"))
    cldf_segs_by_fid = {r["ID"]: list(r["Segments"]) for r in ds_100["FormTable"]}
    for lex in wb_json["lexicons"]:
        for form_obj in lex["forms"]:
            raw_fid = form_obj["provenance"]["source_form_id"]
            assert form_obj["segments"] == cldf_segs_by_fid[raw_fid]

    # truth/proto_lexicons.json populates leaf_stress_transcribed (raw leaf IDs) & stressed_syllable_index
    proto_truth = ProtoLexiconTruthFile.model_validate_json(
        (exp_100.bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert set(proto_truth.leaf_stress_transcribed.keys()) == set(sim_100.phylogeny.leaf_ids)
    assert all(proto_truth.leaf_stress_transcribed.values())
    assert all(pf.stressed_syllable_index is not None for pf in proto_truth.proto_forms)
    assert all(pf.stressed_vowel_index is not None for pf in proto_truth.proto_forms)
    # ProtoFormTruth.tokens stay bare segmental BIPA (no ˈ)
    assert all(not tok.startswith("ˈ") for pf in proto_truth.proto_forms for tok in pf.tokens)

    # Blind-leaf bundle at p=0.35 passes zero-leakage audit and validates cleanly
    exp_blind = export_simulation_bundle(sim_35, tmp_path / "blind_35", blind_leaf_bundle=True)
    assert exp_blind.validation_report.ok, exp_blind.validation_report.errors
    assert exp_blind.zero_leakage_report is not None and exp_blind.zero_leakage_report.ok
    blind_proto = ProtoLexiconTruthFile.model_validate_json(
        (exp_blind.bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8")
    )
    assert set(blind_proto.leaf_stress_transcribed.keys()) == set(sim_35.phylogeny.leaf_ids)

    # Empirical ~35% transcription rate across 100 stressed leaves (and 0% for stress_system="none")
    stress_map_100 = {f"L{i:03d}": "penultimate" for i in range(1, 101)}
    drawn_100 = resolve_leaf_stress_transcription_map(cfg_35, list(stress_map_100), stress_map_100)
    frac_on = sum(drawn_100.values()) / len(drawn_100)
    assert 0.22 <= frac_on <= 0.50, f"Expected ~0.35 transcription rate, got {frac_on:.2f}"

    none_map = {f"L{i:03d}": "none" for i in range(1, 21)}
    drawn_none = resolve_leaf_stress_transcription_map(cfg_35, list(none_map), none_map)
    assert not any(drawn_none.values())


# ---------------------------------------------------------------------------
# 5. CRN Invariance, Paradigm Diffusion Coherence, Oracle Parity & Rule Extensions
# ---------------------------------------------------------------------------


def test_bybee_diffusion_sign_and_paradigm_coherence() -> None:
    noise_cfg = NoiseConfig(
        level=NoiseLevel.FIELDWORK_NOISY,
        lexical_diffusion_exception_rate=0.18,
    )
    # Reductive rule (DELETE / LENITION): high-frequency core (low gamma) skips LESS than low-frequency (high gamma)
    n_trials = 600
    red_core_skips = sum(
        should_skip_lexeme_diffusion(
            noise_cfg,
            0.25,  # clamped to 0.45
            master_seed=99,
            branch_id="N00->L01",
            rule_id="R1",
            lexeme_id=f"CONCEPT_{i:03d}",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation="delete",
        )
        for i in range(n_trials)
    )
    red_lowfreq_skips = sum(
        should_skip_lexeme_diffusion(
            noise_cfg,
            1.80,
            master_seed=99,
            branch_id="N00->L01",
            rule_id="R1",
            lexeme_id=f"CONCEPT_{i:03d}",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation="delete",
        )
        for i in range(n_trials)
    )
    red_marked_skips = sum(
        should_skip_lexeme_diffusion(
            noise_cfg,
            0.25,
            master_seed=99,
            branch_id="N00->L01",
            rule_id="R1",
            lexeme_id=f"CONCEPT_{i:03d}",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation="delete",
            marked_cluster_output=True,
        )
        for i in range(n_trials)
    )
    assert red_core_skips < red_lowfreq_skips
    assert red_core_skips < red_marked_skips

    # Non-reductive rule (FORTITION): high-frequency core (low gamma) skips MORE than low-frequency (high gamma)
    nonred_core_skips = sum(
        should_skip_lexeme_diffusion(
            noise_cfg,
            0.25,
            master_seed=99,
            branch_id="N00->L01",
            rule_id="R2",
            lexeme_id=f"CONCEPT_{i:03d}",
            rule_family=RuleFamily.FORTITION,
            operation="substitute",
        )
        for i in range(n_trials)
    )
    nonred_lowfreq_skips = sum(
        should_skip_lexeme_diffusion(
            noise_cfg,
            1.80,
            master_seed=99,
            branch_id="N00->L01",
            rule_id="R2",
            lexeme_id=f"CONCEPT_{i:03d}",
            rule_family=RuleFamily.FORTITION,
            operation="substitute",
        )
        for i in range(n_trials)
    )
    assert nonred_core_skips > nonred_lowfreq_skips

    # Lexeme-wide paradigm coherence: when a lexeme skips in _apply_rule_to_lexicon, ALL cells skip together!
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    m_cfg = MorphologyConfig(profile=MorphologyProfile.AGGLUTINATIVE, noun_paradigm_cells=4, verb_paradigm_cells=4)
    tmpls = build_paradigm_templates(
        m_cfg, ("p", "t", "k", "m", "n"), ("a", "i", "u"), np.random.default_rng(7), grammar=gram
    )
    lex: dict[str, LexemeEntry] = {}
    profiles: dict[str, ConceptProfile] = {}
    for i in range(1, 31):
        cid = f"CONCEPT_{i:03d}"
        stem = build_stem_word_form(
            form_id=f"F_N01_{cid}_stem",
            variety_id="N01",
            concept_id=cid,
            etymon_id=f"ETY_{i:03d}",
            segments=("p", "a", "t", "a"),
            rng=np.random.default_rng(70 + i),
            syllabify_fn=lambda f: syllabify_word(f, grammar=gram),
        )
        par = inflect_stem(
            stem,
            tmpls.for_pos(PartOfSpeech.NOUN),
            variety_id="N01",
            concept_id=cid,
            form_id_prefix=f"F_N01_{cid}",
            available_vowels=("a", "i", "u"),
            grammar=gram,
            syllabify_fn=lambda f: syllabify_word(f, grammar=gram),
        )
        cit_cell = next(c for c in par.cells if c.cell_id == par.citation_cell_id)
        lex[cid] = LexemeEntry(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            citation_forms=(cit_cell.form,),
            paradigm=par,
        )
        profiles[cid] = ConceptProfile(
            concept_id=cid,
            is_latent=False,
            pos=PartOfSpeech.NOUN,
            stability_gamma=0.5,
            borrowability_b=0.1,
            semantic_cluster_id=1,
        )

    rule = ExecutableSoundRule(
        rule_id="R_P_TO_B",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+"},
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
    )
    sim_cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=123,
        noise=NoiseConfig(level=NoiseLevel.FIELDWORK_NOISY, lexical_diffusion_exception_rate=0.45),
    )
    ext_triples: list[tuple[str, str, str]] = []
    ext_cids: list[str] = []
    upd, _, _, aff_cids, _, skipped_cids, _ = _apply_rule_to_lexicon(
        lex,
        rule,
        config=sim_cfg,
        grammar=gram,
        tone_map={},
        branch_id="N00->N01",
        event_id="EVT_TEST",
        concept_profiles=profiles,
        diffusion_master_seed=123,
        evolve_paradigms=True,
        extension_triples_out=ext_triples,
        extension_cids_out=ext_cids,
    )
    assert len(skipped_cids) > 0 and len(aff_cids) > 0
    assert set(skipped_cids).isdisjoint(set(aff_cids))
    assert set(ext_cids) == set(aff_cids)
    for cid in skipped_cids:
        par = upd[cid].paradigm
        assert par is not None
        # Every single cell in a skipped lexeme keeps 'p' unchanged!
        for cell in par.cells:
            assert cell.form.slots[0].symbol == "p", f"Split paradigm diffusion on {cid} {cell.cell_id}"
    for cid in aff_cids:
        par = upd[cid].paradigm
        assert par is not None
        # Every single cell in a non-skipped lexeme shifts 'p' -> 'b'!
        for cell in par.cells:
            assert cell.form.slots[0].symbol == "b", f"Partial application on {cid} {cell.cell_id}"


def test_crn_invariance_oracle_parity_and_rule_extensions_e2e(tmp_path: Path) -> None:
    # 1. CRN invariance across STERILE / LIGHT_DEFAULT / FIELDWORK_NOISY with lexical stress
    base = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=404,
        family_id="SYNTH_CRN_EXT",
        tree=TreeConfig(num_leaves=5, root_depth_ky=2.2),
        lexicon=LexiconConfig(num_core_concepts=18, latent_pool_multiplier=2),
        prosody_tone=ProsodyToneConfig(stress_system="lexical"),
        oracle=OracleConfig(enabled=True),
    )
    sim_s = simulate_family(base.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.STERILE)}))
    sim_l = simulate_family(base.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT)}))
    sim_f = simulate_family(base.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)}))
    sim_s_fw_only = simulate_family(
        base.model_copy(
            update={
                "noise": NoiseConfig.for_level(NoiseLevel.STERILE).model_copy(
                    update={"level": NoiseLevel.FIELDWORK_NOISY, "transcription_slip_rate": 0.08, "lexical_diffusion_exception_rate": 0.0, "sporadic_irregularity_rate": 0.0, "cognate_lumping_error_rate": 0.0}
                )
            }
        )
    )
    sim_f_no_fw = simulate_family(
        base.model_copy(
            update={
                "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY).model_copy(
                    update={"transcription_slip_rate": 0.0}
                )
            }
        )
    )

    # Branch rules (modulo realized Track-C affected_form_count under diffusion skips, Iter-6 A1.2)
    # are identical across noise levels (CRN invariance), and node inventories are 100% invariant
    # to fieldwork transcription slips (RC5: diffusion/sporadic relics accounted for, fieldwork slips never leak).
    def _strip_aff(br_file):
        return [r.model_copy(update={"affected_form_count": 0}) for r in br_file.rules]

    assert _strip_aff(sim_s.branch_rules) == _strip_aff(sim_l.branch_rules) == _strip_aff(sim_f.branch_rules)
    assert {
        nid: inv.all_active_segments for nid, inv in sim_s.node_inventories.items()
    } == {
        nid: inv.all_active_segments for nid, inv in sim_s_fw_only.node_inventories.items()
    }
    assert {
        nid: inv.all_active_segments for nid, inv in sim_f_no_fw.node_inventories.items()
    } == {
        nid: inv.all_active_segments for nid, inv in sim_f.node_inventories.items()
    }

    # Oracle 100% self-replay parity on STERILE (including lexical stress & multi-slot rules!)
    assert sim_s.oracle is not None
    assert len(sim_s.oracle.records) > 0
    for rec in sim_s.oracle.records:
        assert len(rec.level_i_by_view) == 9
        for view_res in rec.level_i_by_view:
            assert view_res.exact_fiber_size >= 1
            for sres in view_res.slot_results:
                assert sres.true_token in sres.fiber_candidates

    # 2. Export both standard and blind-leaf bundles and verify truth/rule_extensions.json exactness
    exp_std = export_simulation_bundle(sim_l, tmp_path / "std", blind_leaf_bundle=False)
    exp_blind = export_simulation_bundle(sim_l, tmp_path / "blind", blind_leaf_bundle=True)
    assert exp_std.validation_report.ok, exp_std.validation_report.errors
    assert exp_blind.validation_report.ok, exp_blind.validation_report.errors
    assert exp_blind.zero_leakage_report is not None and exp_blind.zero_leakage_report.ok

    for label, b_root in (("std", exp_std.bundle_root), ("blind", exp_blind.bundle_root)):
        rext_path = b_root / "truth" / "rule_extensions.json"
        assert rext_path.is_file(), f"Missing truth/rule_extensions.json on {label}"
        rext = RuleExtensionsTruthFile.model_validate_json(rext_path.read_text(encoding="utf-8"))
        assert rext.schema_version == "synthphylo-truth-v1.1"
        assert rext.family_id == "SYNTH_CRN_EXT"
        assert rext.dataset_id == "SYNTH_CRN_EXT"
        rule_ids_truth = {(r.branch_id, r.rule_id, r.step_order) for r in sim_l.branch_rules.rules}
        ext_keys = {(r.branch_id, r.rule_id, r.step_order) for r in rext.rule_extensions}
        assert ext_keys == rule_ids_truth, f"Rule extension keys mismatch on {label}"
        for rec in rext.rule_extensions:
            assert "->" in rec.branch_id
            for cid, bef, aft in rec.extension_triples:
                assert cid.startswith("CONCEPT_")
                assert "ˈ" not in bef and "ˈ" not in aft
                if rec.operation == "delete":
                    assert aft == "Ø"
                elif rec.operation == "epenthesis":
                    assert bef == "Ø"
            assert set(rec.affected_concept_ids) == {t[0] for t in rec.extension_triples}

    # 3. Cross-repo downstream ingestion parity (if cognate_reconstruction is installed)
    try:
        from cognate_reconstruction.ingestion import synthphylo as cr_synth

        truth_loaded = cr_synth.load_synthphylo_truth_bundle(exp_blind.bundle_root)
        assert truth_loaded.rule_extensions is not None
        assert len(truth_loaded.rule_extensions.rule_extensions) == len(sim_l.branch_rules.rules)
        assert set(truth_loaded.proto_lexicons.leaf_stress_transcribed.keys()) == set(
            sim_l.phylogeny.leaf_ids
        )
        assert all(
            pf.stressed_syllable_index is not None for pf in truth_loaded.proto_lexicons.proto_forms
        )
    except ImportError:
        pass
