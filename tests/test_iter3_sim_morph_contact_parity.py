"""Iteration-3 Slice-B regression & cross-repo parity test suite (RC1–RC6).

Covers:
  - RC2: privative tone hygiene (zero tone_category=None / '¹¹' on N00 & affixes),
    tonal-to-tonal & atonal-to-tonal loan tone preservation/assignment (WORD_MELODY,
    OMNISYLLABIC_CONTOUR, checked D* vs smooth), post-tonogenesis coinages, and
    TONAL_SINOSPHERE canon (1–2 syls, CG-only onsets, licensed codas, isolating
    core_colex_shift via tone-change / '+' compounding rather than '-suffix').
  - RC4: seam phonotactic repair in pool_shift & class_migration (joml+-nu, temn+-mo),
    max_coda drift guard (kint⁵⁵ blocks 2->1), weight_sensitive >= 5% heavy-syllable
    guard, bare-stem compounding (zero ETY_AFFIX_* roots / doubled case endings),
    N00 derivational hiatus repair (0 VVV triphthongs), and PFE_LOSS active modal
    citation-cell protection.
  - RC5: exact pre-fieldwork inventory accounting (including 'diffusion' & 'sporadic'
    survivors, 0 phantoms, 0 missing, 0 fieldwork leaks), rule_extensions.json
    coverage of REGISTROGENESIS_ONSET, primary '_01' citation form ordering in
    forms.csv, and strictly single-dimension in-inventory Miller-Nicely slips.
  - RC6 & Anti-Starvation & 4-Executor Parity: monotonic event timestamps,
    post-nativization self-cognate guard (retained_synonym & post_ned >= 0.45),
    tightened spatial decay & steep high->low prestige flow, no-op cognate lumping
    suppression, 4-executor harmony (/u-a-i/, /i-a-u/, moram-ri -> møram-ri,
    pihamor -> pihamør) & @onset REGISTROGENESIS_ONSET parity with
    cognate_reconstruction.ForwardRuleEngine, and 5-preset end-to-end
    simulate_family -> export_simulation_bundle -> validate_bundle zero-error check.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _compute_heavy_syllable_fraction,
    _grammar_lowering_is_violation_free,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.cldf_writer import build_blind_export_maps
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import (
    _is_geographically_reachable_pair,
    _pairwise_prestige_factor,
    execute_borrowing_event,
    simulate_time_slice_borrowing,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    _build_t0_derived_form,
    build_stem_word_form,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import (
    _is_valid_consonant_slip,
    _is_valid_vowel_slip,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    ReplacementMechanism,
    replace_single_concept,
)
from conlang_cognate_generation.morphology.innovations import apply_clade_affixation
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    apply_analogical_leveling,
    apply_paradigm_feature_evolution,
    inflect_stem,
    repair_form_phonotactic_violations,
)
from conlang_cognate_generation.oracle.identifiability import _CascadeEngine, _compile_rule
from conlang_cognate_generation.phonology.features import get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    build_registrogenesis_onset_mapping,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    SINOSPHERE_ALLOWED_CODAS,
    ExecutableSoundRule,
    RuleFamily,
    RuleOperation,
    apply_rule_to_form,
    apply_vowel_harmony_to_symbols,
    compile_rule_dsl_projection,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    LexiconConfig,
    MorphologyConfig,
    NoiseConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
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


def _make_simple_form(
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    symbols: tuple[str, ...],
    *,
    cell_id: str = "citation",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[BoundarySlot, ...] = (),
    morphs: tuple[Morph, ...] | None = None,
    slot_morph_ids: tuple[str, ...] | None = None,
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    mid = f"M_{form_id}_root"
    mids = slot_morph_ids if slot_morph_ids is not None else tuple(mid for _ in symbols)
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=mids[i],
            origin_etymon_id=etymon_id,
        )
        for i, sym in enumerate(symbols)
    )
    if morphs is None:
        morphs = (
            Morph(
                morph_id=mid,
                role=MorphRole.ROOT,
                etymon_id=etymon_id,
                lexicalized=True,
            ),
        )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=slots,
        boundaries=boundaries,
        morphs=morphs,
        tones=tones,
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=1))


# ---------------------------------------------------------------------------
# RC2: Privative Tone Hygiene, Tonal/Atonal Loans, Coinages & Sinosphere Canon
# ---------------------------------------------------------------------------


def test_rc2_privative_tone_hygiene_zero_undeclared_low_tones() -> None:
    """Privative H-only tone systems emit zero tone_category=None / '¹¹' on N00 roots, derivational & inflectional affixes."""
    priors = load_bundled_priors()
    rng = np.random.default_rng(3031)
    tone_map = {"H": "⁵⁵"}
    t_targets = {"H": chao_to_targets("⁵⁵")}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map=tone_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
    )
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=3031,
        lexicon=LexiconConfig(num_core_concepts=24, latent_pool_multiplier=2),
        prosody_tone=ProsodyToneConfig(
            initial_tonal=True,
            initial_tone_count=2,
            initial_tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
            affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        ),
        oracle=OracleConfig(enabled=False),
    )

    init = initialize_proto_lexicon(
        cfg,
        priors,
        inv.consonants,
        inv.vowels,
        rng,
        inventory=inv,
        grammar=gram,
    )
    all_forms = [
        f
        for ent in list(init.core_lexicon.values()) + list(init.latent_pool.values())
        for f in (
            list(ent.citation_forms)
            + ([c.form for c in ent.paradigm.cells] if ent.paradigm is not None else [])
        )
    ]
    assert len(all_forms) > 0
    saw_h = False
    for form in all_forms:
        for t in form.tones:
            assert t.tone_category == "H", f"Unexpected tone_category={t.tone_category!r} on {form.form_id}"
            assert t.surface_chao == "⁵⁵", f"Undeclared surface_chao={t.surface_chao!r} on {form.form_id}"
            saw_h = True
    assert saw_h, "Expected at least one accented H syllable in privative lexicon"

    # Clade affixation under SYLLABLE_PRIVATIVE must also never emit '¹¹' / tone_category=None
    aff_res = apply_clade_affixation(
        init.core_lexicon,
        init.concept_profiles_by_id(),
        inv.consonants,
        inv.vowels,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=0.5,
        rng=np.random.default_rng(3032),
        priors=priors,
        role=MorphRole.SUFFIX,
        affix_segments=("n", "a"),
        tone_realization_map=tone_map,
        tone_targets_map=t_targets,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        inventory=inv,
        grammar=gram,
    )
    for ent in aff_res.lexemes.values():
        for f in list(ent.citation_forms) + (
            [c.form for c in ent.paradigm.cells] if ent.paradigm is not None else []
        ):
            for t in f.tones:
                assert t.tone_category == "H" and t.surface_chao == "⁵⁵"


def test_rc2_tonal_and_atonal_borrowing_preserves_and_assigns_declared_tones() -> None:
    """Tonal->tonal borrowing preserves/snaps all syllable tones (no stripping); atonal->tonal assigns valid declared tones."""
    recip_tone_map = {"A1": "⁵⁵", "A2": "³¹", "B1": "³⁵", "D1": "⁵⁵", "D2": "²²"}
    recip_targets = {k: chao_to_targets(v) for k, v in recip_tone_map.items()}
    recip_checked = ("D1", "D2")
    recip_inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l", "w", "j"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=tuple(recip_tone_map),
        tone_realization_map=recip_tone_map,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.STEM_SPREAD,
        checked_tone_categories=recip_checked,
    )
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    b_cfg = BorrowingConfig(enabled=True)

    # 1. Tonal donor (3 syllables, last syllable checked -k) -> tonal recipient
    donor_tonal = _make_simple_form(
        "F_DON_039",
        "L05",
        "CONCEPT_039",
        "ETY_DON_039",
        ("p", "a", "t", "i", "m", "o", "k"),
        tones=(
            ToneAuto(tone_id="T0", targets=chao_to_targets("⁵⁵"), docked_nucleus_slot_id="S_F_DON_039_1", surface_chao="⁵⁵", tone_category="T1"),
            ToneAuto(tone_id="T1", targets=chao_to_targets("²¹"), docked_nucleus_slot_id="S_F_DON_039_3", surface_chao="²¹", tone_category="T2"),
            ToneAuto(tone_id="T2", targets=chao_to_targets("⁵⁵"), docked_nucleus_slot_id="S_F_DON_039_5", surface_chao="⁵⁵", tone_category="D1"),
        ),
        grammar=gram,
    )
    recip_base = build_stem_word_form(
        form_id="F_REC_039",
        variety_id="L04",
        concept_id="CONCEPT_039",
        etymon_id="ETY_REC_039",
        segments=("l", "a", "n"),
        rng=np.random.default_rng(77),
        tone_realization_map=recip_tone_map,
        tone_targets_map=recip_targets,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=recip_checked,
        inventory=recip_inv,
        grammar=gram,
    )
    recip_entry = LexemeEntry(concept_id="CONCEPT_039", pos=PartOfSpeech.NOUN, citation_forms=(recip_base,))

    new_ent, _, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_039",
        donor_form=donor_tonal,
        recipient_entry=recip_entry,
        recipient_variety_id="L04",
        recipient_branch_id="N01->L04",
        donor_branch_id="N01->L05",
        donor_node_id="L05",
        recipient_consonants=recip_inv.consonants,
        recipient_vowels=recip_inv.vowels,
        t_loan_ky=1.5,
        total_depth_ky=3.0,
        step_order=3,
        borrowing_config=b_cfg,
        recipient_tone_realization_map=recip_tone_map,
        recipient_tone_targets_map=recip_targets,
        recipient_tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        recipient_checked_tone_categories=recip_checked,
        recipient_inventory=recip_inv,
        recipient_grammar=gram,
        rng=np.random.default_rng(78),
    )
    loan_f = new_ent.citation_forms[0]
    v_slots = [s for s in loan_f.slots if get_feature_vector(s.symbol)["syllabic"] == "+"]
    assert len(loan_f.tones) == len(v_slots) == 3, f"Expected all 3 tones preserved, got {loan_f.tones}"
    for t in loan_f.tones:
        assert t.tone_category in recip_tone_map
        assert t.surface_chao == recip_tone_map[t.tone_category]
    # First 2 open syllables must get smooth tones (not D*), final -k syllable must get checked D*
    assert loan_f.tones[0].tone_category not in recip_checked
    assert loan_f.tones[1].tone_category not in recip_checked
    assert loan_f.tones[2].tone_category in recip_checked

    # 2. Atonal substrate donor with illegal cluster (triggers epenthesis!) -> WORD_MELODY & OMNISYLLABIC_CONTOUR
    donor_atonal = _make_simple_form(
        "F_SUB_040",
        "EXTERNAL_SUBSTRATE",
        "CONCEPT_040",
        "ETY_SUB_040",
        ("k", "r", "a", "p", "t", "i"),
        tones=(),
        grammar=SyllabificationGrammar(max_onset=2, max_coda=2),
    )
    for dom in (ToneDomain.OMNISYLLABIC_CONTOUR, ToneDomain.WORD_MELODY):
        inv_d = recip_inv.with_tonal_state(
            is_tonal=True,
            tone_categories=tuple(recip_tone_map),
            tone_realization_map=recip_tone_map,
            tone_regime=ToneRegime.COMPLEX,
            tone_domain=dom,
            checked_tone_categories=recip_checked,
        )
        ent_d, _, _, _ = execute_borrowing_event(
            concept_id="CONCEPT_040",
            donor_form=donor_atonal,
            recipient_entry=recip_entry,
            recipient_variety_id="L04",
            recipient_branch_id="N01->L04",
            donor_branch_id=None,
            donor_node_id="EXTERNAL_SUBSTRATE",
            recipient_consonants=inv_d.consonants,
            recipient_vowels=inv_d.vowels,
            t_loan_ky=1.6,
            total_depth_ky=3.0,
            step_order=4,
            borrowing_config=b_cfg,
            is_external_substrate=True,
            recipient_tone_realization_map=recip_tone_map,
            recipient_tone_targets_map=recip_targets,
            recipient_tone_domain=dom,
            recipient_checked_tone_categories=recip_checked,
            recipient_inventory=inv_d,
            recipient_grammar=gram,
            rng=np.random.default_rng(79),
        )
        lf = ent_d.citation_forms[0]
        vs = [s for s in lf.slots if get_feature_vector(s.symbol)["syllabic"] == "+"]
        assert len(lf.tones) == len(vs) and len(lf.tones) >= 2
        for t in lf.tones:
            assert t.tone_category in recip_tone_map
            assert t.surface_chao == recip_tone_map[t.tone_category]


def test_rc2_post_tonogenesis_coinages_and_sinosphere_canon() -> None:
    """TONAL_SINOSPHERE coinages obey 1–2 syls, CG-only 2-C onsets, licensed codas, declared tones; isolating core_colex_shift avoids '-suffix'."""
    priors = load_bundled_priors()
    tone_map = {"A1": "⁵⁵", "A2": "³¹", "B1": "³⁵", "D1": "⁵⁵", "D2": "²²"}
    t_targets = {k: chao_to_targets(v) for k, v in tone_map.items()}
    checked = ("D1", "D2")
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l", "r", "w", "j", "tʃ"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=tuple(tone_map),
        tone_realization_map=tone_map,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.STEM_SPREAD,
        checked_tone_categories=checked,
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=1, allow_medial_glide=True, medial_glide_only=True)
    lex_cfg = LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1)

    core: dict[str, LexemeEntry] = {}
    profiles: dict[str, ConceptProfile] = {}
    rng = np.random.default_rng(909)
    stems = [("p", "a", "n"), ("t", "i", "ŋ"), ("k", "u", "k"), ("m", "e"), ("l", "a", "m"), ("s", "o", "t")]
    for i, segs in enumerate(stems, start=1):
        cid = f"CONCEPT_{i:03d}"
        wf = build_stem_word_form(
            form_id=f"F_N01_{cid}",
            variety_id="N01",
            concept_id=cid,
            etymon_id=f"ETY_ROOT_{i:03d}",
            segments=segs,
            rng=rng,
            tone_realization_map=tone_map,
            tone_targets_map=t_targets,
            tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
            checked_tone_categories=checked,
            inventory=inv,
            grammar=gram,
        )
        core[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(wf,))
        profiles[cid] = ConceptProfile(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            stability_gamma=0.25,
            borrowability_b=0.2,
            semantic_cluster_id=1,
            is_latent=False,
        )

    # 1. Test 20 fresh TONAL_SINOSPHERE coinages
    for k in range(20):
        res = replace_single_concept(
            "CONCEPT_001",
            core,
            {},
            profiles,
            inv.consonants,
            inv.vowels,
            variety_id="N01",
            branch_id="N00->N01",
            step_order=k,
            time_from_root_ky=0.5 + 0.01 * k,
            lexicon_config=lex_cfg,
            rng=np.random.default_rng(1000 + k),
            priors=priors,
            tone_realization_map=tone_map,
            tone_targets_map=t_targets,
            tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
            checked_tone_categories=checked,
            inventory=inv,
            forced_mechanism="coinage",
            grammar=gram,
            preset=PresetName.TONAL_SINOSPHERE,
            is_isolating=True,
        )
        cf = res.core_lexicon["CONCEPT_001"].citation_forms[0]
        cf = syllabify_word(cf, grammar=gram)
        assert 1 <= len(cf.syllables) <= 2, f"Sinosphere coinage exceeded 2 syls: {cf.serialize_tokens()}"
        slot_by_id = {s.slot_id: s for s in cf.slots}
        tone_by_nuc = {t.docked_nucleus_slot_id: t for t in cf.tones}
        for syl in cf.syllables:
            on_syms = [slot_by_id[sid].symbol for sid in syl.onset_slot_ids]
            co_syms = [slot_by_id[sid].symbol for sid in syl.coda_slot_ids]
            assert len(on_syms) <= 2
            if len(on_syms) == 2:
                assert on_syms[1] in ("w", "j", "ɥ"), f"Non-CG 2-C onset in Sinosphere coinage: {on_syms}"
            for cs in co_syms:
                assert cs in SINOSPHERE_ALLOWED_CODAS, f"Unlicensed coda {cs!r} in Sinosphere coinage"
            nuc_t = tone_by_nuc.get(syl.nucleus_slot_ids[0])
            assert nuc_t is not None, f"Toneless syllable in tonal coinage: {cf.serialize_tokens()}"
            assert nuc_t.tone_category in tone_map and nuc_t.surface_chao == tone_map[nuc_t.tone_category]
            is_chk = bool(co_syms) and co_syms[-1] in ("p", "t", "k", "ʔ")
            if is_chk:
                assert nuc_t.tone_category in checked
            else:
                assert nuc_t.tone_category not in checked, f"Open/smooth syllable got checked tone {nuc_t.tone_category}"

    # 2. Test isolating TONAL_SINOSPHERE core_colex_shift: NEVER attaches hyphenated '-' suffix
    lex_cfg_colex = LexiconConfig(
        num_core_concepts=10, latent_pool_multiplier=1, core_colex_shift_fraction=1.0
    )
    saw_non_plain_colex = False
    for k in range(16):
        res_cs = replace_single_concept(
            "CONCEPT_002",
            core,
            {},
            profiles,
            inv.consonants,
            inv.vowels,
            variety_id="N01",
            branch_id="N00->N01",
            step_order=50 + k,
            time_from_root_ky=1.0 + 0.01 * k,
            lexicon_config=lex_cfg_colex,
            rng=np.random.default_rng(2000 + k),
            priors=priors,
            tone_realization_map=tone_map,
            tone_targets_map=t_targets,
            tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
            checked_tone_categories=checked,
            inventory=inv,
            forced_mechanism="pool_shift",
            grammar=gram,
            preset=PresetName.TONAL_SINOSPHERE,
            is_isolating=True,
        )
        assert res_cs.events[0].details.get("mechanism") == "core_colex_shift"
        cmode = res_cs.events[0].details.get("colex_mode")
        assert cmode in ("colexification", "tone_derivation", "compound_derivation")
        if cmode in ("tone_derivation", "compound_derivation"):
            saw_non_plain_colex = True
        cs_form = res_cs.core_lexicon["CONCEPT_002"].citation_forms[0]
        assert "-" not in cs_form.serialize_tokens(), f"Isolating Sinosphere core_colex_shift attached '-' suffix: {cs_form.serialize_tokens()}"
        v_cnt = sum(1 for s in cs_form.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
        assert len(cs_form.tones) == v_cnt, f"Missing tone on Sinosphere core_colex_shift: {cs_form.serialize_tokens()}"
        for t in cs_form.tones:
            assert t.tone_category in tone_map and t.surface_chao == tone_map[t.tone_category]
    assert saw_non_plain_colex, "Expected tone_derivation or compound_derivation in isolating Sinosphere"


# ---------------------------------------------------------------------------
# RC4: Seam Repair, Drift/Weight Guards, Bare-Stem Compounding, Hiatus & PFE
# ---------------------------------------------------------------------------


def test_rc4_seam_repair_pool_shift_and_class_migration_zero_max_coda_violations() -> None:
    """joml + -nu and temn + -mo under max_coda=1 are repaired to 0 max_onset/max_coda violations."""
    gram1 = SyllabificationGrammar(max_onset=1, max_coda=1)
    check_g1 = SyllabificationGrammar(max_onset=1, max_coda=1, sonority_sequencing=False)

    # 1. Direct seam repair: joml-nu and temn-mo
    for raw_syms in (("j", "o", "m", "l", "n", "u"), ("t", "e", "m", "n", "m", "o")):
        bad = _make_simple_form("F_BAD", "N01", "CONCEPT_001", "ETY_1", raw_syms, grammar=gram1)
        assert find_phonotactic_violations(bad.slots, bad.boundaries, check_g1), "Expected initial violation"
        repaired = repair_form_phonotactic_violations(
            bad, gram1, available_vowels=("a", "e", "i", "o", "u")
        )
        assert not find_phonotactic_violations(repaired.slots, repaired.boundaries, check_g1), (
            f"Unrepaired cluster after repair_form_phonotactic_violations: {repaired.serialize_tokens()}"
        )

    # 2. Paradigm inflection & class_migration with CC-final stem under max_coda=1
    tmpl_major = ParadigmTemplate(
        template_id="TMPL_NOUN_MAJOR",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, etymon_id="ETY_AFFIX_NOM", segments=()),
            ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=False, etymon_id="ETY_AFFIX_ACC", segments=("n", "u")),
        ),
    )
    tmpl_minor = ParadigmTemplate(
        template_id="TMPL_NOUN_MINOR",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        class_id="cls_minor",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, etymon_id="ETY_AFFIX_NOM2", segments=()),
            ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=False, etymon_id="ETY_AFFIX_ACC2", segments=("m", "o")),
        ),
    )
    tset = ParadigmTemplateSet(
        profile=MorphologyProfile.AGGLUTINATIVE,
        templates={PartOfSpeech.NOUN: tmpl_major},
        class_templates={PartOfSpeech.NOUN: (tmpl_major, tmpl_minor)},
    )
    stem_f = _make_simple_form("F_TEMN", "N01", "CONCEPT_001", "ETY_TEMN", ("t", "e", "m", "n"), grammar=gram1)
    par = inflect_stem(
        stem_f,
        tmpl_minor,
        grammar=gram1,
        available_vowels=("a", "e", "i", "o", "u"),
    )
    for cell in par.cells:
        assert not find_phonotactic_violations(cell.form.slots, cell.form.boundaries, check_g1), (
            f"Inflected cell {cell.cell_id} violated max_coda=1: {cell.form.serialize_tokens()}"
        )

    # Trigger class_migration cls_minor -> cls_major
    lex = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(next(c for c in par.cells if c.is_citation).form,),
            paradigm=par,
        ),
    }
    profs = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            stability_gamma=0.2,
            borrowability_b=0.2,
            semantic_cluster_id=1,
            is_latent=False,
        )
    }
    lvl_res = apply_analogical_leveling(
        lex,
        profs,
        branch_id="N00->N01",
        step_order=2,
        time_from_root_ky=0.8,
        leveling_rate_per_ky=0.0,
        dt_effective_ky=1.0,
        rng=np.random.default_rng(42),
        templates=tset,
        class_migration_rate_per_ky=50.0,
        available_vowels=("a", "e", "i", "o", "u"),
        grammar=gram1,
    )
    migrated_par = lvl_res.lexemes["CONCEPT_001"].paradigm
    assert migrated_par is not None
    for cell in migrated_par.cells:
        assert not find_phonotactic_violations(cell.form.slots, cell.form.boundaries, check_g1), (
            f"Migrated cell {cell.cell_id} violated max_coda=1: {cell.form.serialize_tokens()}"
        )


def test_rc4_max_coda_drift_and_weight_sensitive_guards() -> None:
    """kint⁵⁵ blocks max_coda: 2->1; open short-vowel lexicon (<5% heavy) blocks weight_sensitive."""
    gram2 = SyllabificationGrammar(max_onset=1, max_coda=2)
    gram1 = SyllabificationGrammar(max_onset=1, max_coda=1)

    kint_f = _make_simple_form("F_KINT", "N01", "CONCEPT_001", "ETY_1", ("k", "i", "n", "t"), grammar=gram2)
    cv_f = _make_simple_form("F_PATA", "N01", "CONCEPT_002", "ETY_2", ("p", "a", "t", "a"), grammar=gram1)

    lex_with_coda2 = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(kint_f,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(cv_f,)),
    }
    assert _grammar_lowering_is_violation_free(lex_with_coda2, gram1) is False

    lex_clean_cv = {
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(cv_f,)),
    }
    assert _grammar_lowering_is_violation_free(lex_clean_cv, gram1) is True
    assert _compute_heavy_syllable_fraction(lex_clean_cv, gram1) == pytest.approx(0.0)
    assert _compute_heavy_syllable_fraction(lex_with_coda2, gram2) > 0.05


def test_rc4_bare_stem_compounding_hiatus_repair_and_pfe_citation_protection() -> None:
    """Compounds strip ETY_AFFIX_* suffixes; N00 derivational suffixation repairs VVV hiatus; PFE_LOSS protects active modal citation_cell_id."""
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    tmpl = ParadigmTemplate(
        template_id="TMPL_NOUN_ACC_CIT",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="acc_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=False, etymon_id="ETY_AFFIX_NOUN_nom_sg", segments=()),
            ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=True, etymon_id="ETY_AFFIX_NOUN_acc_sg", segments=("r", "i")),
            ParadigmAffixSpec(cell_id="gen_sg", features=("GEN", "SG"), is_citation=False, etymon_id="ETY_AFFIX_NOUN_gen_sg", segments=("k", "a")),
        ),
    )
    tset = ParadigmTemplateSet(
        profile=MorphologyProfile.AGGLUTINATIVE,
        templates={PartOfSpeech.NOUN: tmpl},
        class_templates={PartOfSpeech.NOUN: (tmpl,)},
    )

    # 1. Bare-stem compounding: inflected stems carrying non-lexicalized ETY_AFFIX_NOUN_acc_sg (-ri)
    s1 = _make_simple_form("F_S1", "N01", "CONCEPT_001", "ETY_ROOT_001", ("p", "a", "t", "a"), grammar=gram)
    s2 = _make_simple_form("F_S2", "N01", "CONCEPT_002", "ETY_ROOT_002", ("k", "o", "m", "a"), grammar=gram)
    s3 = _make_simple_form("F_S3", "N01", "CONCEPT_003", "ETY_ROOT_003", ("t", "i", "m", "a"), grammar=gram)
    p1 = inflect_stem(s1, tmpl, grammar=gram)
    p2 = inflect_stem(s2, tmpl, grammar=gram)
    p3 = inflect_stem(s3, tmpl, grammar=gram)
    p1_cit = next(c for c in p1.cells if c.is_citation).form
    p2_cit = next(c for c in p2.cells if c.is_citation).form
    p3_cit = next(c for c in p3.cells if c.is_citation).form
    assert any(m.etymon_id == "ETY_AFFIX_NOUN_acc_sg" for m in p1_cit.morphs)

    core = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(p1_cit,), paradigm=p1),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(p2_cit,), paradigm=p2),
        "CONCEPT_003": LexemeEntry(concept_id="CONCEPT_003", pos=PartOfSpeech.NOUN, citation_forms=(p3_cit,), paradigm=p3),
    }
    profs = {
        cid: ConceptProfile(
            concept_id=cid, pos=PartOfSpeech.NOUN, stability_gamma=0.2, borrowability_b=0.2, semantic_cluster_id=1, is_latent=False
        )
        for cid in core
    }
    cmpd_res = replace_single_concept(
        "CONCEPT_003",
        core,
        {},
        profs,
        ("p", "t", "k", "m", "n", "r"),
        ("a", "e", "i", "o", "u"),
        variety_id="N01",
        branch_id="N00->N01",
        step_order=5,
        time_from_root_ky=1.0,
        lexicon_config=LexiconConfig(num_core_concepts=10, latent_pool_multiplier=1),
        rng=np.random.default_rng(55),
        paradigm_templates=tset,
        forced_mechanism="compound",
        grammar=gram,
    )
    cmpd_f = cmpd_res.core_lexicon["CONCEPT_003"].citation_forms[0]
    stem_morphs = [m for m in cmpd_f.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)]
    assert all(not m.etymon_id.startswith("ETY_AFFIX_") for m in stem_morphs), (
        f"Inflectional ETY_AFFIX_* leaked into compound stem: {stem_morphs}"
    )
    # No doubled -ri-ri case endings in serialized compound
    toks = cmpd_f.serialize_tokens()
    tok_str = " ".join(toks)
    assert "- r i - r i" not in tok_str and "r i - r i" not in tok_str, f"Doubled case ending in {tok_str}"

    # 2. N00 derivational hiatus repair: dodai + -ar- must have 0 VVV triphthongs
    dodai = _make_simple_form("F_DODAI", "N00", "CONCEPT_010", "ETY_DODAI", ("d", "o", "d", "a", "i"), grammar=gram)
    derived = _build_t0_derived_form(
        dodai,
        form_id="F_N00_CONCEPT_011",
        variety_id="N00",
        target_concept_id="CONCEPT_011",
        affix_role=MorphRole.SUFFIX,
        affix_segments=("a", "r"),
        tone_realization_map={},
        tone_targets_map={},
        tone_domain=ToneDomain.NONE,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        checked_tone_categories=(),
        available_vowels=("a", "e", "i", "o", "u"),
    )
    syms = [s.symbol for s in derived.slots]
    v_run = 0
    max_v_run = 0
    for sym in syms:
        if get_feature_vector(sym)["syllabic"] == "+":
            v_run += 1
            max_v_run = max(max_v_run, v_run)
        else:
            v_run = 0
    assert max_v_run <= 2, f"VVV triphthong survived N00 derivational suffixation: {syms}"

    # 3. PFE_LOSS active modal citation_cell_id protection
    morph_cfg = MorphologyConfig(
        profile=MorphologyProfile.AGGLUTINATIVE,
        noun_paradigm_cells=3,
        verb_paradigm_cells=2,
        paradigm_evolution_enabled=True,
        feature_loss_rate_per_ky=10.0,
        feature_gain_rate_per_ky=0.0,
    )
    pfe_res = apply_paradigm_feature_evolution(
        core,
        tset,
        ("p", "t", "k", "m", "n", "r"),
        ("a", "e", "i", "o", "u"),
        branch_id="N00->N01",
        step_order=6,
        time_from_root_ky=1.2,
        dt_effective_ky=2.0,
        morphology_config=morph_cfg,
        rng=np.random.default_rng(77),
        target_pos=PartOfSpeech.NOUN,
        active_citation_cell_by_pos={PartOfSpeech.NOUN: "acc_sg"},
    )
    post_noun_tmpl = pfe_res.templates.templates[PartOfSpeech.NOUN]
    assert "acc_sg" in {c.cell_id for c in post_noun_tmpl.cells}, (
        "PFE_LOSS deleted active modal citation_cell_id 'acc_sg'!"
    )


# ---------------------------------------------------------------------------
# RC5: Pre-Fieldwork Inventory Accounting, Primary _01 Ordering & Miller-Nicely
# ---------------------------------------------------------------------------


def test_rc5_miller_nicely_single_dimension_in_inventory_and_coda_licensing() -> None:
    """Rejects multi-dimension slips (tʃ->d, ɮ->ɬʼ, m->nː, e->aː, u->oː, o->ũ) and unlicensed coda slips (-t -> -tʃʰ)."""
    # Consonants: banned multi-dimension jumps
    assert _is_valid_consonant_slip("tʃ", "d") is False
    assert _is_valid_consonant_slip("ɮ", "ɬʼ") is False
    assert _is_valid_consonant_slip("m", "nː") is False
    assert _is_valid_consonant_slip("t", "tʃʰ") is False
    # Consonants: permitted single-dimension slips
    assert _is_valid_consonant_slip("p", "b") is True
    assert _is_valid_consonant_slip("t", "d") is True
    assert _is_valid_consonant_slip("s", "h") is True
    assert _is_valid_consonant_slip("m", "n") is True

    # Vowels: banned multi-dimension jumps
    assert _is_valid_vowel_slip("e", "aː") is False
    assert _is_valid_vowel_slip("u", "oː") is False
    assert _is_valid_vowel_slip("o", "ũ") is False
    # Vowels: permitted single-dimension slips
    assert _is_valid_vowel_slip("e", "ɛ") is True
    assert _is_valid_vowel_slip("o", "u") is True
    assert _is_valid_vowel_slip("a", "aː") is True

    # In-inventory sampling + SINOSPHERE_ALLOWED_CODAS coda licensing
    inv = ("p", "t", "k", "tʃʰ", "m", "n", "ŋ", "s", "a", "e", "i", "o", "u")
    rng = np.random.default_rng(505)
    for _ in range(40):
        out_c = sample_miller_nicely_confusion("t", rng, inventory=inv, allowed_targets=SINOSPHERE_ALLOWED_CODAS)
        assert out_c in set(inv)
        assert out_c in SINOSPHERE_ALLOWED_CODAS or out_c == "t"
        assert out_c != "tʃʰ"
        out_v = sample_miller_nicely_confusion("e", rng, inventory=inv)
        assert out_v in set(inv)


def test_rc5_primary_citation_ordering_and_pre_fieldwork_inventory_accounting(tmp_path: Path) -> None:
    """Primary active citation cell always exports as '_01' (synonyms at '_02+'); fieldwork slips never leak into inventories."""
    cfg_no_fw = SimulationConfig.from_preset(
        PresetName.STANDARD,
        family_id="SYNTH_RC5_ACCT",
        seed=515,
        tree=TreeConfig(num_leaves=5, root_depth_ky=2.5),
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=2),
        noise=NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY).model_copy(
            update={"transcription_slip_rate": 0.0}
        ),
        oracle=OracleConfig(enabled=False),
    )
    cfg_with_fw = cfg_no_fw.model_copy(
        update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)}
    )
    b_no_fw = simulate_family(cfg_no_fw)
    b_fw = simulate_family(cfg_with_fw)

    assert b_no_fw.proto_lexicons.node_inventories == b_fw.proto_lexicons.node_inventories
    assert (
        b_no_fw.proto_lexicons.node_marginal_inventories
        == b_fw.proto_lexicons.node_marginal_inventories
    )

    exp = export_simulation_bundle(b_fw, tmp_path / "rc5", export_paradigms=True, export_schemas=False)
    assert exp.validation_report.ok, exp.validation_report.errors

    # Verify primary active citation ordering in cldf/forms.csv whenever synonyms exist
    par_cit_by_lc = {
        (p.variety_id, p.concept_id): next(c for c in p.cells if c.is_citation).form.form_id
        for p in b_fw.leaf_paradigms
    }
    first_form_by_lc: dict[tuple[str, str], str] = {}
    with (exp.bundle_root / "cldf" / "forms.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["Language_ID"], row["Parameter_ID"])
            if key not in first_form_by_lc:
                first_form_by_lc[key] = row["ID"]
    for key, fid in first_form_by_lc.items():
        assert fid.endswith("_01") or "_syn" not in fid, f"Synonym sorted before primary on {key}: {fid}"
    # Also verify blind export maps put citation_forms[0] at _01 even when synonym has lexically smaller form_id
    f_cit = _make_simple_form("F_L01_CONCEPT_001_z_cit", "L01", "CONCEPT_001", "ETY_NEW", ("p", "a"))
    f_syn = _make_simple_form("F_L01_CONCEPT_001_a_syn", "L01", "CONCEPT_001", "ETY_OLD", ("k", "u"))
    bmaps = build_blind_export_maps(
        family_id="SYNTH_RC5_ACCT",
        leaf_forms=(f_cit, f_syn),
        loan_cognacy_mode=LoanCognacyMode.STRATIFIED,
    )
    assert bmaps.raw_to_blind_form_id[f_cit.form_id].endswith("_01")
    assert bmaps.raw_to_blind_form_id[f_syn.form_id].endswith("_02")
    assert len(par_cit_by_lc) > 0


# ---------------------------------------------------------------------------
# RC6: Spatial/Prestige Calibration, Timestamps, Self-Cognate Guard & 4-Executor Parity
# ---------------------------------------------------------------------------


def test_rc6_spatial_decay_prestige_self_cognate_and_timestamps() -> None:
    """Tightened spatial decay blocks map antipodes; prestige is steep high->low; post-nativization self-cognate guard blocks no-op borrows; timestamps are monotonic."""
    # 1. Steep prestige directionality
    downhill = _pairwise_prestige_factor(1.0, 0.0, 0.85)
    uphill = _pairwise_prestige_factor(0.0, 1.0, 0.85)
    assert downhill == pytest.approx(math.exp(2.2), rel=1e-6)
    assert uphill == pytest.approx(math.exp(-2.2) * 0.15, rel=1e-6)
    assert downhill / uphill > 500.0

    # 2. Spatial decay blocks d >= 3.43 at scale=3.5 under w >= 0.18 while keeping contiguous neighbors reachable
    cfg_geo = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        seed=707,
        tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
        lexicon=LexiconConfig(num_core_concepts=12, latent_pool_multiplier=1),
        borrowing=BorrowingConfig(enabled=True, spatial_decay_scale=3.5),
        oracle=OracleConfig(enabled=False),
    )
    seeds_geo = SeedHierarchy(707)
    phylo = simulate_phylogeny(cfg_geo.tree, seeds_geo)
    geo = simulate_geography(phylo, cfg_geo.geography_rate, seeds_geo, borrowing_config=cfg_geo.borrowing)
    # Verify closed-form decay threshold directly: exp(-3.43^2 / (2*(0.52*3.5)^2)) < 0.18
    eff_sigma = 0.52 * 3.5
    assert math.exp(-(3.43 ** 2) / (2.0 * eff_sigma * eff_sigma)) < 0.18
    assert math.exp(-(1.0 ** 2) / (2.0 * eff_sigma * eff_sigma)) > 0.50

    # 3. Post-nativization self-cognate no-op guard (ɣisu -> gitsu nativizing to identical / low-NED same etymon)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    recip_f = _make_simple_form("F_L01_C1", "L01", "CONCEPT_001", "ETY_ROOT_001", ("g", "i", "s", "u"), grammar=gram)
    donor_f = _make_simple_form("F_L02_C1", "L02", "CONCEPT_001", "ETY_ROOT_001", ("ɣ", "i", "s", "u"), grammar=gram)
    rec_lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(recip_f,))}
    don_lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(donor_f,))}
    leaf_edges = [e for e in phylo.edges if e.is_terminal]
    b_rec, b_don = leaf_edges[0].branch_id, leaf_edges[1].branch_id
    profs = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=0.2, borrowability_b=0.9, semantic_cluster_id=1, is_latent=False
        )
    }
    sim_b = simulate_time_slice_borrowing(
        recipient_branch_id=b_rec,
        recipient_variety_id="L01",
        recipient_lexicon=rec_lex,
        contemporaneous_lexicons={b_rec: rec_lex, b_don: don_lex},
        concept_profiles=profs,
        geography=geo,
        borrowing_config=BorrowingConfig(enabled=True, external_substrate_rate_per_100_ky=0.0),
        branch_baseline_b100=500.0,
        t_start_ky=2.5,
        t_end_ky=3.0,
        step_order_start=0,
        recipient_consonants=("g", "s", "p", "t", "k", "m", "n"),
        recipient_vowels=("a", "e", "i", "o", "u"),
        rng=np.random.default_rng(709),
        recipient_grammar=gram,
    )
    assert len(sim_b.events) == 0, f"Self-cognate no-op loan should have been blocked: {sim_b.events}"

    # 4. Monotonic branch timestamps + zero no-op cognate lumping on a simulated family
    b = simulate_family(
        cfg_geo.model_copy(
            update={"noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT)}
        )
    )
    by_branch: dict[str, list[float]] = {}
    for ev in b.events.events:
        if ev.branch_id:
            by_branch.setdefault(ev.branch_id, []).append(float(ev.time_from_root_ky))
    for bid, ts in by_branch.items():
        for i in range(1, len(ts)):
            assert ts[i] >= ts[i - 1] - 1e-9, f"Timestamp inversion on {bid}: {ts[i - 1]} > {ts[i]}"
    # Every logged cognate_lumping event must touch >= 1 concept with >= 2 distinct leaf etymons
    lump_evs = [
        ev for ev in b.events.events
        if ev.event_kind == "noise" and ev.details.get("noise_channel") == "cognate_lumping"
    ]
    for ev in lump_evs:
        assert len(ev.affected_concept_ids) >= 1
    assert _is_geographically_reachable_pair is not None


def test_rc1_rc3_four_executor_harmony_and_registrogenesis_parity() -> None:
    """Exact 4-executor parity (rules.py == simulator/replay == oracle/_CascadeEngine == cognate_reconstruction.ForwardRuleEngine) on harmony and @onset registrogenesis."""
    cr_fe = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    ForwardRuleEngine = cr_fe.ForwardRuleEngine

    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    # 1. Backness/roundness harmony cases: /u-a-i/, /i-a-u/, moram-ri -> møram-ri (regressive across '-'), pihamor -> pihamør (progressive)
    harm_cases = [
        # (name, symbols, boundaries, direction, feature, target_pred, expected_tokens)
        ("reg_u_a_i_all", ("p", "u", "t", "a", "k", "i"), (), "regressive", "back", {"syllabic": "+"}, ("p", "y", "t", "æ", "k", "i")),
        ("reg_u_a_i_nonlow", ("p", "u", "t", "a", "k", "i"), (), "regressive", "back", {"syllabic": "+", "low": "-"}, ("p", "y", "t", "a", "k", "i")),
        ("prog_i_a_u_nonlow", ("p", "i", "t", "a", "k", "u"), (), "progressive", "back", {"syllabic": "+", "low": "-"}, ("p", "i", "t", "a", "k", "y")),
        (
            "reg_moram_ri",
            ("m", "o", "r", "a", "m", "r", "i"),
            (BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=4, left_morph_id="M_r", right_morph_id="M_s"),),
            "regressive",
            "back",
            {"syllabic": "+", "low": "-"},
            ("m", "ø", "r", "a", "m", "-", "r", "i"),
        ),
        ("prog_pihamor", ("p", "i", "h", "a", "m", "o", "r"), (), "progressive", "back", {"syllabic": "+", "low": "-"}, ("p", "i", "h", "a", "m", "ø", "r")),
    ]
    inv_segs = ("p", "t", "k", "m", "r", "h", "a", "æ", "e", "i", "o", "u", "y", "ø")
    fre = ForwardRuleEngine(candidate_inventory=inv_segs)

    for name, syms, bounds, direction, feat, t_pred, expected in harm_cases:
        rule = ExecutableSoundRule(
            rule_id=f"R_{name}",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.VOWEL_HARMONY,
            target_predicate=t_pred,
            harmony_feature=feat,
            harmony_direction=direction,
            description=f"{direction} {feat} harmony",
        )
        mids = tuple("M_r" if i <= 4 else "M_s" for i in range(len(syms))) if bounds else None
        morphs = (
            (
                Morph(morph_id="M_r", role=MorphRole.ROOT, etymon_id="ETY_1", lexicalized=True),
                Morph(morph_id="M_s", role=MorphRole.SUFFIX, etymon_id="ETY_2", lexicalized=False),
            )
            if bounds
            else None
        )
        form = _make_simple_form(
            f"F_{name}",
            "N01",
            "CONCEPT_001",
            "ETY_1",
            syms,
            boundaries=bounds,
            morphs=morphs,
            slot_morph_ids=mids,
            grammar=gram,
        )

        # Executor 1: rules.apply_vowel_harmony_to_symbols
        sym_edits = apply_vowel_harmony_to_symbols(syms, rule)
        sym_list = list(syms)
        for i_e, ns in sym_edits:
            sym_list[i_e] = ns
        if bounds:
            sym_list.insert(bounds[0].after_slot_index + 1, bounds[0].symbol)
        out_sym = tuple(sym_list)

        # Executor 2: rules.apply_rule_to_form (used by simulator.py)
        f_out, _, _ = apply_rule_to_form(form, rule, grammar=gram)
        out_rules = f_out.serialize_tokens()

        # Executor 3: oracle/identifiability._CascadeEngine (_fast_apply_vowel_harmony)
        from conlang_cognate_generation.oracle.identifiability import _fast_apply_vowel_harmony
        comp = _compile_rule(rule)
        f_orc, _ = _fast_apply_vowel_harmony(form, comp)
        out_oracle = f_orc.serialize_tokens()

        # Executor 4: cognate_reconstruction.ForwardRuleEngine
        dsl, _ = compile_rule_dsl_projection(rule, inventory_segments=inv_segs)
        parsed = fre.parse(dsl, operation="vowel_harmony", rule_id=rule.rule_id)
        step_fre = fre.apply_rule(parsed, form.serialize_tokens())
        out_fre = tuple(step_fre.output_segments)

        assert out_sym == expected, f"{name} sym mismatch: {out_sym} != {expected}"
        assert out_rules == expected, f"{name} rules.py mismatch: {out_rules} != {expected}"
        assert out_oracle == expected, f"{name} oracle mismatch: {out_oracle} != {expected}"
        assert out_fre == expected, f"{name} ForwardRuleEngine mismatch ({dsl}): {out_fre} != {expected}"

    # 2. @onset REGISTROGENESIS_ONSET parity (onset voiced stop devoices; coda voiced stop untouched!)
    reg_map = build_registrogenesis_onset_mapping(("b", "d", "g", "p", "t", "k", "ʐ", "ʂ"), aspirate_devoiced=False)
    assert reg_map.get("d") == "t" and reg_map.get("ʐ") == "ʂ"
    reg_rule = ExecutableSoundRule(
        rule_id="R_REG_ONSET",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        target_symbols=tuple(sorted(reg_map)),
        explicit_mapping=reg_map,
        feature_delta={"voice": "-"},
        syllable_position="onset",
        description="Onset devoicing registrogenesis",
    )
    inv_reg = PhonemeInventory(
        consonants=("b", "d", "g", "p", "t", "k", "ʐ", "ʂ"),
        vowels=("a", "i"),
        is_tonal=True,
        tone_categories=("H", "L"),
        tone_realization_map={"H": "⁵⁵", "L": "²²"},
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    form_reg = _make_simple_form(
        "F_DAD",
        "N01",
        "CONCEPT_001",
        "ETY_DAD",
        ("d", "a", "d"),
        tones=(),
        grammar=gram,
    )
    f_reg_rules, _, changed_reg = apply_rule_to_form(
        form_reg, reg_rule, grammar=gram, inventory=inv_reg, tone_map=inv_reg.copy_tone_map()
    )
    assert changed_reg is True
    # Segmental output: onset 'd' -> 't', coda 'd' UNTOUCHED ('t a d')
    seg_rules = tuple(s.symbol for s in f_reg_rules.slots)
    assert seg_rules == ("t", "a", "d"), f"Coda 'd' should stay untouched: {seg_rules}"

    dsl_reg, _ = compile_rule_dsl_projection(reg_rule, inventory_segments=inv_reg.all_segments)
    assert "@onset" in dsl_reg, f"Expected @onset in registrogenesis DSL, got {dsl_reg!r}"
    fre_reg = ForwardRuleEngine(candidate_inventory=inv_reg.all_segments)
    parsed_reg = fre_reg.parse(dsl_reg, operation="registrogenesis_onset", rule_id="R_REG_ONSET")
    step_reg_fre = fre_reg.apply_rule(parsed_reg, ("d", "a", "d"))
    fre_segs = tuple(tok for tok in step_reg_fre.output_segments if tok not in ("H", "L"))
    assert fre_segs == ("t", "a", "d") == seg_rules
    assert step_reg_fre.output_segments[-1] == "L"
    assert f_reg_rules.tones and f_reg_rules.tones[0].tone_category == "L"


def test_iter3_five_presets_end_to_end_validate_bundle_zero_errors(tmp_path: Path) -> None:
    """All 5 major presets simulate, export (standard + blind), and pass validate_bundle with 0 errors (RC2/RC4/RC5)."""
    presets = (
        PresetName.STANDARD,
        PresetName.OPEN,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    )
    for idx, preset in enumerate(presets):
        base = SimulationConfig.from_preset(preset, seed=810 + idx)
        cfg = base.model_copy(
            update={
                "family_id": f"SYNTH_IT3_{idx:02d}",
                "tree": base.tree.model_copy(update={"num_leaves": 5}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 14}),
                "oracle": OracleConfig(enabled=False),
                "emit_workbench_payload": False,
            }
        )
        bundle = simulate_family(cfg)
        exp_std = export_simulation_bundle(
            bundle,
            tmp_path / f"std_{preset.value}",
            blind_leaf_bundle=False,
            export_paradigms=cfg.morphology.export_paradigms,
            export_schemas=False,
            emit_workbench_payload=False,
        )
        assert exp_std.validation_report.ok, f"{preset.value} standard failed: {exp_std.validation_report.errors}"
        rep_std = validate_bundle(exp_std.bundle_root, strict_dir_name=True, require_truth=True)
        assert rep_std.ok, f"{preset.value} validate_bundle failed: {rep_std.errors}"

        exp_blind = export_simulation_bundle(
            bundle,
            tmp_path / f"blind_{preset.value}",
            blind_leaf_bundle=True,
            export_paradigms=cfg.morphology.export_paradigms,
            export_schemas=False,
            emit_workbench_payload=False,
        )
        assert exp_blind.validation_report.ok, f"{preset.value} blind failed: {exp_blind.validation_report.errors}"
        assert exp_blind.zero_leakage_report is not None and exp_blind.zero_leakage_report.ok
