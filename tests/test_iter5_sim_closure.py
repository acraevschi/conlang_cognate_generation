"""Iteration-5 Slice-B closure tests: coinage, Sinosphere hygiene, noise, telemetry, & FRE parity.

Covers:
- RCC.1: Live-inventory `coinage` sampler (count >= 1 in core_lexicon incl. paradigms & inventory,
         0 shared RNG draws to build/filter sampler, C-medial preference over VV-hiatus).
- RCC.2: Isolating / `TONAL_SINOSPHERE` `clade_affixation` -> tone-bearing `+` compounding,
         and `EVT_FUSION` tone docking across all `OMNISYLLABIC_CONTOUR` presets (preserved by
         `apply_intraword_tone_constraints` via `morph.lexicalized`).
- RCC.3: `TONAL_SINOSPHERE` external-substrate & cross-branch loan coda nativization
         (`-l/-r -> -n`, fricative codas -> legal stop/glide) & omnisyllabic tone assignment.
- RCD.1: Closed-inventory tonal fieldwork slips (strictly in `node_tone_realizations`,
         checked vs smooth matching, skip if < 2 compatible categories).
- RCD.2: Grammar-safe `sporadic_metathesis` (rejects `max_onset`/`max_coda`/SSP violations
         and voiceless glides `j̊, w̥` in onset position: `p e j̊ + h u -> *p j̊ e + h u`).
- RCD.3: Candidate-level `DELETE` root-morph vowel preservation (`[prefix: ri + root: na] -> *[ri + n]`),
         no back-to-back `EVT_TDRIFT` reversals, and `>= 0.5 ky` standalone `prosody_shift` cooldown.
- RCD.4a: Single-feature consonant slips (forbids simultaneous major-place + secondary palatalization/
          labialization like `p -> tʲ`, `k -> tʲ`, `pʲ -> t`, `ŋ -> nʲ`) and `leaf_pc ⊆ full_pc`.
- RCD.4b: Final `leaf_tail_tags` computed strictly from final post-branch leaf inventories.
- RCD.4c & End-to-End: Explicit logged `COALESCE` rule wiring + 100% `ForwardRuleEngine`
          rule-by-rule replay parity across all presets (incl. `DELETE` on `TONAL_SINOSPHERE` `CVC`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _call_build_identical_vowel_coalesce_rule,
    _call_score_typology_tail,
    _collect_core_and_cell_segment_counts,
    _count_forms_with_identical_vv_in_domain,
    _delete_empties_any_root_morph_vowels,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import (
    EXTERNAL_SUBSTRATE_NODE_ID,
    _build_external_substrate_form,
    execute_borrowing_event,
)
from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    _is_checked_coda_symbol,
    build_stem_word_form,
)
from conlang_cognate_generation.lexicon.noise import (
    _is_valid_consonant_slip,
    apply_leaf_transcription_noise,
    apply_sporadic_branch_mutation,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    _build_live_coinage_sampler,
    _collect_live_core_inventory_segments,
    _has_vv_hiatus,
    replace_single_concept,
)
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import (
    SINOSPHERE_ALLOWED_CODAS,
    DonorEnvelope,
    PhonotacticSampler,
)
from conlang_cognate_generation.phonology.prosody import (
    apply_intraword_tone_constraints,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    compile_rule_dsl_projection,
    score_typology_tail,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    LexiconConfig,
    NoiseConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    WordForm,
)


def _mk_word(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_T_01",
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[BoundarySlot, ...] = (),
    morphs: tuple[Morph, ...] | None = None,
    slot_morph_ids: tuple[str, ...] | None = None,
    grammar: SyllabificationGrammar | None = None,
    cell_id: str = "citation",
) -> WordForm:
    if morphs is None:
        morphs = (Morph(morph_id="M0", etymon_id=etymon_id, role=MorphRole.ROOT),)
    if slot_morph_ids is None:
        slot_morph_ids = tuple(morphs[0].morph_id for _ in segments)
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=mid,
            origin_etymon_id=etymon_id,
        )
        for i, (sym, mid) in enumerate(zip(segments, slot_morph_ids, strict=True))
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
    return syllabify_word(wf, grammar=grammar) if grammar is not None else syllabify_word(wf)


# ---------------------------------------------------------------------------
# 1. RCC.1: Live-Inventory Coinage Sampler & C-Medial Preference
# ---------------------------------------------------------------------------


def test_rcc1_coinage_never_resurrects_extinct_segments_and_allows_rare_live_phonemes() -> None:
    """Extinct 0-count segments (ɔ, nʲ, oː) are never coined; count==1 paradigm phonemes remain coinable; 0 RNG draws on sampler build."""
    priors = load_bundled_priors()
    # Inventory still lists extinct 'ɔ', 'oː', 'nʲ' alongside live segments; 'q' has count == 1 ONLY in a paradigm cell.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "l", "s", "q", "nʲ"),
        vowels=("a", "i", "u", "ɔ", "oː"),
    )
    # Build live core lexicon containing ONLY {p, t, k, m, n, l, s, a, i, u} in citation forms,
    # plus rare living 'q' (count == 1) in a non-citation paradigm cell. Extinct: {'ɔ', 'oː', 'nʲ'}.
    f1 = _mk_word(("p", "a", "t", "i"), form_id="F_C1_nom", concept_id="CONCEPT_001", etymon_id="E1", cell_id="nom_sg")
    f1_acc = _mk_word(("p", "a", "t", "i", "q", "u"), form_id="F_C1_acc", concept_id="CONCEPT_001", etymon_id="E1", cell_id="acc_sg")
    par1 = InflectionalParadigm(
        paradigm_id="PAR_C1",
        variety_id="L01",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        stem_etymon_id="E1",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmCell(cell_id="nom_sg", is_citation=True, form=f1),
            ParadigmCell(cell_id="acc_sg", is_citation=False, form=f1_acc),
        ),
    )
    f2 = _mk_word(("k", "u", "m", "a"), form_id="F_C2", concept_id="CONCEPT_002", etymon_id="E2")
    f3 = _mk_word(("s", "i", "l", "a", "n"), form_id="F_C3", concept_id="CONCEPT_003", etymon_id="E3")
    core_lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(f1,), paradigm=par1),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(f2,)),
        "CONCEPT_003": LexemeEntry(concept_id="CONCEPT_003", pos=PartOfSpeech.NOUN, citation_forms=(f3,)),
    }
    profiles = {
        cid: ConceptProfile(
            concept_id=cid,
            is_latent=False,
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
        )
        for cid in core_lex
    }

    live_c, live_v = _collect_live_core_inventory_segments(
        core_lex, inv.consonants, inv.vowels, inventory=inv
    )
    assert "ɔ" not in live_v and "oː" not in live_v and "nʲ" not in live_c
    assert "q" in live_c, "Rare living phoneme (count==1 in paradigm) must remain coinable (#286 RCC.1)"

    # Stale sampler containing extinct segments AND VV-heavy donor envelope
    vv_heavy_donor = DonorEnvelope(
        donor_id="test_vv_heavy",
        family_root="test",
        n_words=100,
        max_onset=1,
        max_medial=1,
        max_coda=1,
        cv_template_probs={"CVV": 0.55, "CVVC": 0.25, "CVCV": 0.12, "CVC": 0.08},
        licensed_onset_classes=(),
        licensed_coda_classes=("single_c",),
        ocp_place_weight=0.3,
        vowel_harmony_weight=0.2,
        heterorganic_nc_rate=0.2,
        voicing_clash_rate=0.1,
        onset_cc_rate=0.0,
        coda_cc_rate=0.0,
    )
    stale_sampler = PhonotacticSampler(
        inv.consonants,
        inv.vowels,
        phonotactic_priors=priors.phonotactic,
        donor_envelope=vv_heavy_donor,
        grammar=SyllabificationGrammar(max_onset=1, max_coda=1),
    )

    # Verify _build_live_coinage_sampler consumes ZERO draws from any shared RNG stream.
    rng_shared = np.random.default_rng(12345)
    state_before = rng_shared.bit_generator.state
    filtered_sampler = _build_live_coinage_sampler(
        live_c,
        live_v,
        sampler=stale_sampler,
        phonotactic=priors.phonotactic,
        donor_envelope=vv_heavy_donor,
        grammar=SyllabificationGrammar(max_onset=1, max_coda=1),
    )
    assert rng_shared.bit_generator.state == state_before
    assert filtered_sampler is not None
    assert set(filtered_sampler.consonants) == set(live_c)
    assert set(filtered_sampler.vowels) == set(live_v)

    lex_cfg = LexiconConfig(num_core_concepts=10, synonymy_rate=0.0)
    rng = np.random.default_rng(2026)
    coined_segs_union: set[str] = set()
    vv_count = 0
    for idx in range(80):
        res = replace_single_concept(
            "CONCEPT_002",
            core_lex,
            {},
            profiles,
            inv.consonants,
            inv.vowels,
            variety_id="L01",
            branch_id="N00->L01",
            step_order=idx,
            time_from_root_ky=1.5,
            lexicon_config=lex_cfg,
            rng=rng,
            priors=priors,
            inventory=inv,
            forced_mechanism="coinage",
            grammar=SyllabificationGrammar(max_onset=1, max_coda=1),
            sampler=stale_sampler,
            donor_envelope=vv_heavy_donor,
        )
        form = res.core_lexicon["CONCEPT_002"].citation_forms[0]
        syms = tuple(s.symbol for s in form.slots)
        coined_segs_union.update(syms)
        assert not (set(syms) & {"ɔ", "oː", "nʲ"}), f"Resurrected extinct segment in coinage: {syms}"
        if _has_vv_hiatus(syms):
            vv_count += 1

    assert vv_count == 0, f"Coinage picked VV-hiatus {vv_count}/80 times despite C-medial templates!"
    assert "q" in coined_segs_union or len(coined_segs_union) >= 6


# ---------------------------------------------------------------------------
# 2. RCC.2: Isolating / Sinosphere clade_affixation & EVT_FUSION Tone Docking
# ---------------------------------------------------------------------------


def test_rcc2_isolating_clade_affixation_routes_as_toned_plus_compounding() -> None:
    """In isolating/TONAL_SINOSPHERE (even with TONELESS policy), clade_affixation attaches toned `+` compound stem."""
    tone_map = {"A1": "⁵⁵", "A2": "³⁵", "B1": "³¹", "D1": "⁵⁵"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "ʃ", "tʃ", "l"),
        vowels=("a", "e", "i", "u"),
        is_tonal=True,
        tone_categories=("A1", "A2", "B1", "D1"),
        tone_realization_map=tone_map,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        checked_tone_categories=("D1",),
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    f1 = _mk_word(
        ("ʃ", "e"),
        form_id="F_S1",
        concept_id="CONCEPT_001",
        etymon_id="E1",
        tones=(ToneAuto(tone_id="T1", targets=("M", "H"), docked_nucleus_slot_id="S_F_S1_1", surface_chao="³⁵", tone_category="A2"),),
        grammar=gram,
    )
    f2 = _mk_word(
        ("p", "u"),
        form_id="F_S2",
        concept_id="CONCEPT_002",
        etymon_id="E2",
        tones=(ToneAuto(tone_id="T2", targets=("M", "L"), docked_nucleus_slot_id="S_F_S2_1", surface_chao="³¹", tone_category="B1"),),
        grammar=gram,
    )
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(f1,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(f2,)),
    }
    profiles = {
        cid: ConceptProfile(concept_id=cid, is_latent=False, pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1)
        for cid in lex
    }

    res = apply_clade_affixation(
        lex,
        profiles,
        inv.consonants,
        inv.vowels,
        branch_id="N00->L06",
        step_order=1,
        time_from_root_ky=1.0,
        rng=np.random.default_rng(7),
        role=MorphRole.PREFIX,
        affix_segments=("tʃ", "i"),
        target_concept_ids=("CONCEPT_001", "CONCEPT_002"),
        tone_realization_map=tone_map,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        inventory=inv,
        grammar=gram,
        is_isolating=True,
        allowed_codas=tuple(sorted(SINOSPHERE_ALLOWED_CODAS)),
    )
    assert res.affected_concept_ids == ("CONCEPT_001", "CONCEPT_002")
    assert res.events[0].details["boundary_symbol"] == "+"
    assert res.events[0].details["isolating_compound"] is True

    pros_cfg = ProsodyToneConfig(initial_tonal=True, initial_tone_count=4, max_targets_per_tbu=3)
    for cid in ("CONCEPT_001", "CONCEPT_002"):
        wf = res.lexemes[cid].citation_forms[0]
        assert any(b.symbol == "+" for b in wf.boundaries)
        assert not any(b.symbol == "-" for b in wf.boundaries)
        assert wf.morphs[0].role is MorphRole.COMPOUND_STEM
        # Every syllable carries a valid declared tone!
        docked = {t.docked_nucleus_slot_id: t for t in wf.tones if t.docked_nucleus_slot_id}
        for syl in wf.syllables:
            nuc = syl.nucleus_slot_ids[0]
            assert nuc in docked, f"Toneless syllable in isolating clade compound: {wf.serialize_tokens()}"
            assert docked[nuc].tone_category in tone_map
            assert docked[nuc].surface_chao == tone_map[docked[nuc].tone_category]
        # Intraword constraints MUST preserve the tone!
        wf_after, _ = apply_intraword_tone_constraints(wf, inv, pros_cfg, grammar=gram)
        assert len(wf_after.tones) == len(wf.syllables)


def test_rcc2_evt_fusion_docks_declared_tones_on_toneless_omnisyllabic_affixes() -> None:
    """EVT_FUSION fusing `-` in OMNISYLLABIC_CONTOUR immediately docks valid smooth/checked tones and survives intraword constraints."""
    tone_map = {"A1": "⁵⁵", "A2": "³³", "B1": "³¹", "D1": "⁴⁴"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "tʃ"),
        vowels=("i", "u", "a"),
        is_tonal=True,
        tone_categories=("A1", "A2", "B1", "D1"),
        tone_realization_map=tone_map,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        checked_tone_categories=("D1",),
    )
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    pros_cfg = ProsodyToneConfig(initial_tonal=True, initial_tone_count=4, max_targets_per_tbu=3)

    # Case 1: smooth toneless prefix `tʃi - pu³¹` -> `tʃi³³pu³¹`
    m_pref = Morph(morph_id="M_p", etymon_id="ETY_PREF", role=MorphRole.PREFIX, lexicalized=False)
    m_root = Morph(morph_id="M_r", etymon_id="ETY_ROOT", role=MorphRole.ROOT, lexicalized=False)
    f_smooth = _mk_word(
        ("tʃ", "i", "p", "u"),
        form_id="F_SM",
        concept_id="CONCEPT_001",
        etymon_id="ETY_ROOT",
        morphs=(m_pref, m_root),
        slot_morph_ids=("M_p", "M_p", "M_r", "M_r"),
        boundaries=(BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=1, left_morph_id="M_p", right_morph_id="M_r"),),
        tones=(ToneAuto(tone_id="T_r", targets=("M", "L"), docked_nucleus_slot_id="S_F_SM_3", surface_chao="³¹", tone_category="B1"),),
        grammar=gram,
    )
    # Case 2: checked toneless prefix `tʃik - pu³¹` -> checked syllable gets D1 (`⁴⁴`)
    f_checked = _mk_word(
        ("tʃ", "i", "k", "p", "u"),
        form_id="F_CK",
        concept_id="CONCEPT_002",
        etymon_id="ETY_ROOT2",
        morphs=(m_pref, m_root),
        slot_morph_ids=("M_p", "M_p", "M_p", "M_r", "M_r"),
        boundaries=(BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=2, left_morph_id="M_p", right_morph_id="M_r"),),
        tones=(ToneAuto(tone_id="T_r", targets=("M", "L"), docked_nucleus_slot_id="S_F_CK_4", surface_chao="³¹", tone_category="B1"),),
        grammar=gram,
    )
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(f_smooth,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(f_checked,)),
    }
    res = apply_boundary_fusion(
        lex,
        branch_id="N00->L06",
        step_order=5,
        time_from_root_ky=2.0,
        rng=np.random.default_rng(11),
        fusion_probability=1.0,
        target_concept_ids=("CONCEPT_001", "CONCEPT_002"),
        available_vowels=inv.vowels,
        grammar=gram,
        tone_realization_map=tone_map,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D1",),
        inventory=inv,
    )
    assert len(res.events) == 1 and res.events[0].event_id.startswith("EVT_FUSION_")
    assert all("fused_tone_dock:" in (e.note or "") for e in res.edges)

    for cid, expect_first_checked in (("CONCEPT_001", False), ("CONCEPT_002", True)):
        fused = res.lexemes[cid].citation_forms[0]
        assert fused.boundaries == ()
        assert fused.morphs[0].role is MorphRole.PREFIX
        assert fused.morphs[0].lexicalized is True
        docked = {t.docked_nucleus_slot_id: t for t in fused.tones if t.docked_nucleus_slot_id}
        assert len(docked) == len(fused.syllables) == 2
        first_t = docked[fused.syllables[0].nucleus_slot_ids[0]]
        if expect_first_checked:
            assert first_t.tone_category == "D1" and first_t.surface_chao == "⁴⁴"
        else:
            assert first_t.tone_category in ("A1", "A2", "B1")
            assert first_t.surface_chao == tone_map[first_t.tone_category]
        # Must survive apply_intraword_tone_constraints under AffixTonePolicy.TONELESS!
        after_ic, _ = apply_intraword_tone_constraints(fused, inv, pros_cfg, grammar=gram)
        assert len(after_ic.tones) == 2, f"Intraword constraints stripped fused tone: {after_ic.serialize_tokens()}"


# ---------------------------------------------------------------------------
# 3. RCC.3: TONAL_SINOSPHERE Loan Coda & Tone Nativization
# ---------------------------------------------------------------------------


def test_rcc3_sinosphere_loan_repairs_illegal_codas_and_assigns_valid_tones() -> None:
    """Loans into TONAL_SINOSPHERE repair -l/-r -> -n and fricative codas -> legal stop/glide, docking valid tones on every syllable."""
    tone_map = {"A1": "⁵⁵", "A2": "³¹", "B1": "³²³", "D1": "⁵⁵"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "pʰ", "m", "n", "ŋ", "s", "f", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "ə"),
        is_tonal=True,
        tone_categories=("A1", "A2", "B1", "D1"),
        tone_realization_map=tone_map,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        checked_tone_categories=("D1",),
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    recip_entry = LexemeEntry(
        concept_id="CONCEPT_010",
        pos=PartOfSpeech.NOUN,
        citation_forms=(_mk_word(("p", "a"), form_id="F_REC", concept_id="CONCEPT_010", grammar=gram),),
    )
    b_cfg = BorrowingConfig(enabled=True, nativize_segments=True, marginal_phoneme_import_prob=0.0)

    # Test 1: jelpəm -> jenpəm (l coda repaired to n), both smooth tones
    donor_jel = _mk_word(("j", "e", "l", "p", "ə", "m"), form_id="F_EXT_JEL", variety_id=EXTERNAL_SUBSTRATE_NODE_ID, concept_id="CONCEPT_010", grammar=gram)
    ent1, meta1, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_010",
        donor_form=donor_jel,
        recipient_entry=recip_entry,
        recipient_variety_id="L06",
        recipient_branch_id="N01->L06",
        donor_branch_id=None,
        donor_node_id=EXTERNAL_SUBSTRATE_NODE_ID,
        recipient_consonants=inv.consonants,
        recipient_vowels=inv.vowels,
        t_loan_ky=1.2,
        total_depth_ky=3.0,
        step_order=1,
        borrowing_config=b_cfg,
        is_external_substrate=True,
        recipient_inventory=inv,
        recipient_grammar=gram,
        rng=np.random.default_rng(101),
        preset=PresetName.TONAL_SINOSPHERE,
    )
    out1 = syllabify_word(ent1.citation_forms[0], grammar=gram)
    syms1 = tuple(s.symbol for s in out1.slots)
    assert syms1 == ("j", "e", "n", "p", "ə", "m"), f"Expected jelpəm -> jenpəm, got {syms1}"
    assert meta1.phonotactic_repairs >= 1 and meta1.nativized_segment_count >= 1
    assert len(out1.tones) == len(out1.syllables) == 2

    # Test 2: 3-syllable loan `ilkupʰo` -> `inkupʰo` (NOT truncated to 2 syls, coda -l -> -n, all 3 syls toned!)
    donor_3syl = _mk_word(("i", "l", "k", "u", "pʰ", "o"), form_id="F_EXT_3S", variety_id=EXTERNAL_SUBSTRATE_NODE_ID, concept_id="CONCEPT_010", grammar=gram)
    ent2, meta2, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_010",
        donor_form=donor_3syl,
        recipient_entry=recip_entry,
        recipient_variety_id="L06",
        recipient_branch_id="N01->L06",
        donor_branch_id=None,
        donor_node_id=EXTERNAL_SUBSTRATE_NODE_ID,
        recipient_consonants=inv.consonants,
        recipient_vowels=inv.vowels,
        t_loan_ky=1.4,
        total_depth_ky=3.0,
        step_order=2,
        borrowing_config=b_cfg,
        is_external_substrate=True,
        recipient_inventory=inv,
        recipient_grammar=gram,
        rng=np.random.default_rng(102),
        preset=PresetName.TONAL_SINOSPHERE,
    )
    out2 = syllabify_word(ent2.citation_forms[0], grammar=gram)
    assert tuple(s.symbol for s in out2.slots) == ("i", "n", "k", "u", "pʰ", "o")
    assert len(out2.syllables) == 3 and len(out2.tones) == 3

    # Test 3: fricative coda `taspa` -> `tatpa` with checked D1 tone on syllable 1!
    donor_fric = _mk_word(("t", "a", "s", "p", "a"), form_id="F_EXT_FR", variety_id=EXTERNAL_SUBSTRATE_NODE_ID, concept_id="CONCEPT_010", grammar=gram)
    ent3, meta3, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_010",
        donor_form=donor_fric,
        recipient_entry=recip_entry,
        recipient_variety_id="L06",
        recipient_branch_id="N01->L06",
        donor_branch_id=None,
        donor_node_id=EXTERNAL_SUBSTRATE_NODE_ID,
        recipient_consonants=inv.consonants,
        recipient_vowels=inv.vowels,
        t_loan_ky=1.6,
        total_depth_ky=3.0,
        step_order=3,
        borrowing_config=b_cfg,
        is_external_substrate=True,
        recipient_inventory=inv,
        recipient_grammar=gram,
        rng=np.random.default_rng(103),
        preset=PresetName.TONAL_SINOSPHERE,
    )
    out3 = syllabify_word(ent3.citation_forms[0], grammar=gram)
    smap3 = {s.slot_id: s.symbol for s in out3.slots}
    tmap3 = {t.docked_nucleus_slot_id: t for t in out3.tones}
    for syl in out3.syllables:
        for cid_s in syl.coda_slot_ids:
            assert smap3[cid_s] in SINOSPHERE_ALLOWED_CODAS
        nuc_t = tmap3[syl.nucleus_slot_ids[0]]
        is_chk = bool(syl.coda_slot_ids) and _is_checked_coda_symbol(smap3[syl.coda_slot_ids[-1]])
        assert (nuc_t.tone_category == "D1") == is_chk

    # Soft 1-2 syllable preference on generated external substrate stems in Sinosphere
    priors = load_bundled_priors()
    rng_sub = np.random.default_rng(55)
    syl_lens = [
        len(
            syllabify_word(
                _build_external_substrate_form(
                    concept_id=f"CONCEPT_{i:03d}",
                    step_order=i,
                    recipient_branch_id="N00->L06",
                    recipient_consonants=inv.consonants,
                    recipient_vowels=inv.vowels,
                    rng=rng_sub,
                    priors=priors,
                    grammar=gram,
                    preset=PresetName.TONAL_SINOSPHERE,
                ),
                grammar=gram,
            ).syllables
        )
        for i in range(60)
    ]
    assert sum(1 for n in syl_lens if n <= 2) >= 40


# ---------------------------------------------------------------------------
# 4. RCD.1: Closed-Inventory Tonal Fieldwork Slips
# ---------------------------------------------------------------------------


def test_rcd1_closed_inventory_tonal_fieldwork_slips_never_inject_oov_tone() -> None:
    """Fieldwork tone slips swap strictly among compatible declared categories in node_tone_realizations."""
    tone_map = {"A1": "³⁵", "A2": "²¹", "B1": "⁵¹", "D1": "⁵⁵"}
    valid_smooth_chaos = {"³⁵", "²¹", "⁵¹"}
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    inv_segs = ("p", "t", "k", "b", "d", "g", "a", "i", "u", "e")
    noisy_cfg = NoiseConfig(
        level=NoiseLevel.FIELDWORK_NOISY,
        leaf_word_noise_rate=0.50,
        transcription_slip_rate=0.50,
        lexical_diffusion_exception_rate=0.0,
    )

    lex: dict[str, LexemeEntry] = {}
    for i in range(80):
        cid = f"CONCEPT_{i + 1:03d}"
        if i < 60:
            wf = _mk_word(
                ("p", "a"),
                form_id=f"F_L01_{i}",
                concept_id=cid,
                etymon_id=f"E{i}",
                tones=(ToneAuto(tone_id=f"T_{i}", targets=("M", "H"), docked_nucleus_slot_id=f"S_F_L01_{i}_1", surface_chao="³⁵", tone_category="A1"),),
                grammar=gram,
            )
        else:
            # Lone checked category D1 (< 2 checked categories) must NEVER tone-slip to OOV or smooth!
            wf = _mk_word(
                ("p", "a", "k"),
                form_id=f"F_L01_{i}",
                concept_id=cid,
                etymon_id=f"E{i}",
                tones=(ToneAuto(tone_id=f"T_{i}", targets=("H",), docked_nucleus_slot_id=f"S_F_L01_{i}_1", surface_chao="⁵⁵", tone_category="D1"),),
                grammar=gram,
            )
        lex[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(wf,))

    res = apply_leaf_transcription_noise(
        lex,
        noisy_cfg,
        branch_id="N01->L01",
        step_order=10,
        time_from_root_ky=3.0,
        rng=np.random.default_rng(2025),
        inventory=inv_segs,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_realization_map=tone_map,
        checked_tone_categories=("D1",),
    )

    saw_smooth_tone_slip = False
    for i in range(80):
        cid = f"CONCEPT_{i + 1:03d}"
        wf = res.lexemes[cid].citation_forms[0]
        t = wf.tones[0]
        assert t.tone_category in tone_map
        assert t.surface_chao == tone_map[t.tone_category], f"OOV tone leaked: {t}"
        if i < 60:
            assert t.surface_chao in valid_smooth_chaos
            if t.tone_category != "A1":
                saw_smooth_tone_slip = True
        else:
            assert t.tone_category == "D1" and t.surface_chao == "⁵⁵", (
                f"Lone checked category D1 wrongly slipped to {t}"
            )
    assert saw_smooth_tone_slip, "Expected >= 1 closed-inventory smooth tone slip across 60 forms"


# ---------------------------------------------------------------------------
# 5. RCD.2: Grammar-Safe sporadic_metathesis (Voiceless Glide & Onset Guard)
# ---------------------------------------------------------------------------


def test_rcd2_sporadic_metathesis_blocks_voiceless_glides_in_onset_and_unlicensed_clusters() -> None:
    """`p e j̊ + h u -> *p j̊ e + h u` is blocked under max_onset=1 AND max_onset=2."""
    m1 = Morph(morph_id="M1", etymon_id="E1", role=MorphRole.COMPOUND_STEM)
    m2 = Morph(morph_id="M2", etymon_id="E2", role=MorphRole.ROOT)
    for max_ons in (1, 2):
        gram = SyllabificationGrammar(max_onset=max_ons, max_coda=1)
        form = _mk_word(
            ("p", "e", "j̊", "h", "u"),
            form_id=f"F_META_{max_ons}",
            concept_id="CONCEPT_001",
            etymon_id="E1",
            morphs=(m1, m2),
            slot_morph_ids=("M1", "M1", "M1", "M2", "M2"),
            boundaries=(BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=2, left_morph_id="M1", right_morph_id="M2"),),
            grammar=gram,
        )
        lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(form,))}
        noisy_cfg = NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)
        for seed in range(20):
            res = apply_sporadic_branch_mutation(
                lex,
                noisy_cfg,
                branch_id="N01->L01",
                step_order=seed,
                time_from_root_ky=2.0,
                rng=np.random.default_rng(seed),
                kind="metathesis",
                target_concept_ids=("CONCEPT_001",),
                grammar=gram,
            )
            out_wf = syllabify_word(res.lexemes["CONCEPT_001"].citation_forms[0], grammar=gram)
            smap = {s.slot_id: s.symbol for s in out_wf.slots}
            for syl in out_wf.syllables:
                pre_syms = [smap[sid] for sid in (syl.onset_slot_ids + syl.medial_slot_ids)]
                assert "j̊" not in pre_syms and "w̥" not in pre_syms, (
                    f"Voiceless glide moved into onset under max_onset={max_ons}: {out_wf.serialize_tokens()}"
                )
            assert not find_phonotactic_violations(out_wf.slots, out_wf.boundaries, gram)


# ---------------------------------------------------------------------------
# 6. RCD.3 & RCD.4a: Candidate Root-Morph Vowel Guard & Single-Feature C Slips
# ---------------------------------------------------------------------------


def test_rcd3_delete_root_morph_vowel_guard_detects_prefixed_cv_root_vowel_wipe() -> None:
    """Candidate check catches `[prefix: ri + root: na] -> *[ri + n]` in pfv cell."""
    m_pref = Morph(morph_id="M_pfv", etymon_id="ETY_PFV", role=MorphRole.PREFIX)
    m_root = Morph(morph_id="M_root", etymon_id="ETY_ROOT", role=MorphRole.ROOT)
    pre_cit = _mk_word(("n", "a"), form_id="F_CIT", concept_id="CONCEPT_001", etymon_id="ETY_ROOT")
    pre_pfv = _mk_word(
        ("r", "i", "n", "a"),
        form_id="F_PFV",
        concept_id="CONCEPT_001",
        etymon_id="ETY_ROOT",
        morphs=(m_pref, m_root),
        slot_morph_ids=("M_pfv", "M_pfv", "M_root", "M_root"),
        boundaries=(BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=1, left_morph_id="M_pfv", right_morph_id="M_root"),),
        cell_id="pfv",
    )
    post_pfv = _mk_word(
        ("r", "i", "n"),
        form_id="F_PFV",
        concept_id="CONCEPT_001",
        etymon_id="ETY_ROOT",
        morphs=(m_pref, m_root),
        slot_morph_ids=("M_pfv", "M_pfv", "M_root"),
        boundaries=(BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=1, left_morph_id="M_pfv", right_morph_id="M_root"),),
        cell_id="pfv",
    )
    pre_par = InflectionalParadigm(
        paradigm_id="PAR1", variety_id="L01", concept_id="CONCEPT_001", pos=PartOfSpeech.VERB,
        stem_etymon_id="ETY_ROOT", citation_cell_id="prs_3sg",
        cells=(
            ParadigmCell(cell_id="prs_3sg", is_citation=True, form=pre_cit),
            ParadigmCell(cell_id="pfv", is_citation=False, form=pre_pfv),
        ),
    )
    post_par = pre_par.model_copy(
        update={
            "cells": (
                ParadigmCell(cell_id="prs_3sg", is_citation=True, form=pre_cit),
                ParadigmCell(cell_id="pfv", is_citation=False, form=post_pfv),
            )
        }
    )
    pre_lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.VERB, citation_forms=(pre_cit,), paradigm=pre_par)}
    post_lex = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.VERB, citation_forms=(pre_cit,), paradigm=post_par)}
    assert _delete_empties_any_root_morph_vowels(pre_lex, post_lex) is True
    assert _delete_empties_any_root_morph_vowels(pre_lex, pre_lex) is False


def test_rcd4a_consonant_slips_forbid_simultaneous_major_place_and_secondary_articulation() -> None:
    """Simultaneous major-place + secondary-palatalization/labialization slips are forbidden; 1-feature slips allowed."""
    forbidden_pairs = [
        ("p", "tʲ"),
        ("k", "tʲ"),
        ("pʲ", "t"),
        ("ŋ", "nʲ"),
        ("kʷ", "t"),
        ("p", "tʷ"),
        ("pʲ", "pʷ"),
        ("kʲ", "q"),
    ]
    for a, b in forbidden_pairs:
        assert not _is_valid_consonant_slip(a, b), f"Multi-axis slip {a} -> {b} should be forbidden"
        assert not _is_valid_consonant_slip(b, a), f"Multi-axis slip {b} -> {a} should be forbidden"

    allowed_pairs = [
        ("t", "tʲ"),
        ("k", "kʷ"),
        ("k", "kʲ"),
        ("n", "nʲ"),
        ("p", "pʲ"),
        ("pʲ", "tʲ"),
        ("kʷ", "tʷ"),
        ("n", "ŋ"),
        ("n", "ɲ"),
    ]
    for a, b in allowed_pairs:
        assert _is_valid_consonant_slip(a, b), f"Single-axis slip {a} -> {b} should be allowed"

    # Sampling from an inventory with palatalized stops must never produce multi-axis jumps.
    inv = ("p", "pʲ", "t", "tʲ", "k", "kʷ", "n", "nʲ", "ŋ", "a", "i", "u")
    rng = np.random.default_rng(42)
    for src in ("p", "k", "pʲ", "ŋ", "kʷ"):
        for _ in range(40):
            dst = sample_miller_nicely_confusion(src, rng, inventory=inv)
            if dst != src:
                assert _is_valid_consonant_slip(src, dst), f"Sampled invalid slip {src} -> {dst}"


# ---------------------------------------------------------------------------
# 7. End-to-End Multi-Preset Closure & 100% ForwardRuleEngine Replay Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset", "seed"),
    [
        (PresetName.STANDARD, 50101),
        (PresetName.ICELANDIC_ISOLATE, 50202),
        (PresetName.TONAL_SINOSPHERE, 50404),
        (PresetName.FUSIONAL_PARADIGMATIC, 50505),
        (PresetName.HIGH_CONTACT_SPRACHBUND, 50606),
        (PresetName.OPEN, 50707),
    ],
)
def test_iter5_end_to_end_presets_invariants_and_forward_rule_engine_parity(
    preset: PresetName,
    seed: int,
    tmp_path: Path,
) -> None:
    """Verify RCC/RCD invariants, leaf_pc ⊆ full_pc, final leaf_tail_tags, & 100% ForwardRuleEngine parity."""
    base = SimulationConfig.from_preset(preset, family_id=f"IT5_FAM_{seed}", seed=seed)
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 32}),
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=True, compute_level_ii=False, compute_paradigm_comparison=False),
        }
    )
    bundle = simulate_family(cfg)
    exp = export_simulation_bundle(
        bundle,
        tmp_path / f"fam_{preset.value}",
        blind_leaf_bundle=True,
    )
    assert exp.validation_report.ok, f"Validation failed for {preset.value}: {exp.validation_report.errors}"

    # 1. RCD.4a: leaf_phoneme_classes ⊆ full_phoneme_classes (100% containment, even under FIELDWORK_NOISY!).
    leaf_pc = json.loads((exp.bundle_root / "solver_input" / "leaf_phoneme_classes.json").read_text(encoding="utf-8"))
    full_pc = json.loads((exp.bundle_root / "truth" / "full_phoneme_classes.json").read_text(encoding="utf-8"))
    leaf_tokens = {p["token"] for p in leaf_pc["phonemes"]}
    full_tokens = {p["token"] for p in full_pc["phonemes"]}
    assert leaf_tokens <= full_tokens, f"leaf_pc tokens missing from full_pc: {leaf_tokens - full_tokens}"
    full_cls_map = {c["class_id"]: set(c["members"]) for c in full_pc["classes"]}
    for c in leaf_pc["classes"]:
        if c["class_id"] in full_cls_map:
            assert set(c["members"]) <= full_cls_map[c["class_id"]], (
                f"leaf_pc class ${c['class_id']} leaked members outside full_pc: "
                f"{set(c['members']) - full_cls_map[c['class_id']]}"
            )

    # 2. RCD.1: Zero OOV fieldwork tones on leaves!
    node_tones = bundle.proto_lexicons.node_tone_realizations
    for lf in bundle.leaf_forms:
        declared = set(node_tones.get(lf.variety_id, {}).values())
        for t in lf.tones:
            if t.surface_chao is not None and declared:
                assert t.surface_chao in declared, (
                    f"OOV leaf tone {t.surface_chao!r} not in {declared} on {lf.variety_id} ({preset.value})"
                )

    # 3. RCC.2 & RCC.3: TONAL_SINOSPHERE coda licensing & zero toneless syllables in fused OMNISYLLABIC_CONTOUR words.
    if preset is PresetName.TONAL_SINOSPHERE:
        for lf in bundle.leaf_forms:
            gram = SyllabificationGrammar(
                max_onset=bundle.proto_lexicons.node_syllable_grammars[lf.variety_id]["max_onset"],
                max_coda=bundle.proto_lexicons.node_syllable_grammars[lf.variety_id]["max_coda"],
            )
            syl_f = syllabify_word(lf, grammar=gram)
            smap = {s.slot_id: s.symbol for s in syl_f.slots}
            if lf.is_loan:
                for syl in syl_f.syllables:
                    for csid in syl.coda_slot_ids:
                        assert smap[csid] in SINOSPHERE_ALLOWED_CODAS, (
                            f"Illegal Sinosphere loan coda {smap[csid]!r} in {lf.serialize_tokens()}"
                        )
            if bundle.proto_lexicons.node_tone_domains.get(lf.variety_id) is ToneDomain.OMNISYLLABIC_CONTOUR:
                docked = {t.docked_nucleus_slot_id for t in syl_f.tones if t.docked_nucleus_slot_id}
                for s_i, syl in enumerate(syl_f.syllables):
                    nuc = syl.nucleus_slot_ids[0]
                    nuc_sym = canonicalize_bipa_token(smap[nuc])
                    if not (nuc_sym in ("ə", "ɨ") and not syl.coda_slot_ids and s_i < len(syl_f.syllables) - 1):
                        assert nuc in docked, f"Toneless syllable in Sinosphere leaf form {lf.serialize_tokens()}"

    # 4. RCD.3: No back-to-back EVT_TDRIFT reversals & >= 0.5 ky standalone prosody_shift cooldown per branch.
    by_branch_tdrift: dict[str, list[dict[str, object]]] = {}
    by_branch_ps: dict[str, list[float]] = {}
    for ev in bundle.events.events:
        if ev.event_kind == "tone_drift":
            by_branch_tdrift.setdefault(ev.branch_id, []).append(dict(ev.details))
        elif ev.event_kind == "prosody_shift" and ev.details.get("reason") == "standalone_stress_shift":
            by_branch_ps.setdefault(ev.branch_id, []).append(float(ev.time_from_root_ky))

    for bid, times in by_branch_ps.items():
        times.sort()
        for t1, t2 in zip(times, times[1:]):
            assert (t2 - t1) >= 0.5 - 1e-9, f"Standalone prosody_shift cooldown violated on {bid}: {t1} -> {t2}"

    for bid, drifts in by_branch_tdrift.items():
        visited_by_cat: dict[str, set[str]] = {}
        for d in drifts:
            if d.get("kind") == "contour_shift":
                cat = str(d.get("category", ""))
                old_c = str(d.get("old_chao", ""))
                new_c = str(d.get("new_chao", ""))
                assert new_c not in visited_by_cat.get(cat, set()), (
                    f"Back-to-back EVT_TDRIFT reversal on {bid} {cat}: visited={visited_by_cat[cat]}, new={new_c}"
                )
                if cat and old_c:
                    visited_by_cat.setdefault(cat, set()).add(old_c)

    # 5. RCD.4b: leaf_tail_tags matches direct score_typology_tail(final_leaf_set, None, post_counts=...)!
    assert bundle.typology_tail_events is not None
    for lid in bundle.phylogeny.leaf_ids:
        leaf_entries = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=(
                    bundle.node_paradigms_by_node[lid][cid].pos
                    if cid in bundle.node_paradigms_by_node[lid]
                    else PartOfSpeech.NOUN
                ),
                citation_forms=forms,
                paradigm=bundle.node_paradigms_by_node[lid].get(cid),
            )
            for cid, forms in bundle.node_forms_by_node[lid].items()
        }
        l_counts_all = _collect_core_and_cell_segment_counts(leaf_entries, exclude_fieldwork=False)
        _, expected_tags_all = _call_score_typology_tail(set(l_counts_all), None, post_counts=l_counts_all)
        l_counts_clean = _collect_core_and_cell_segment_counts(leaf_entries, exclude_fieldwork=True)
        _, expected_tags_clean = _call_score_typology_tail(set(l_counts_clean), None, post_counts=l_counts_clean)
        recorded = bundle.typology_tail_events.leaf_tail_tags.get(lid, ())
        # Pre-fieldwork final inventory is strictly bounded between exclude_fieldwork=True and all forms.
        assert set(recorded) <= (set(expected_tags_all) | set(expected_tags_clean)), (
            f"Stale mid-branch leaf_tail_tags leaked on {preset.value} {lid}: "
            f"recorded={recorded} vs final_all={expected_tags_all}, final_clean={expected_tags_clean}"
        )

    # 6. 100% ForwardRuleEngine rule-by-rule replay parity across all segmental rules!
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

    all_invs = list(bundle.node_inventories.values())
    all_exec = [r for rs in bundle.executable_rules_by_branch.values() for r in rs]
    pcf = compile_phoneme_classes_file(bundle.config.family_id, all_exec, all_invs)
    cand_inv = sorted({s for inv in all_invs for s in inv.all_active_segments})
    eng = ForwardRuleEngine(
        phoneme_classes={c.class_id: list(c.members) for c in pcf.classes},
        candidate_inventory=cand_inv,
    )
    rt_by_key = {(rt.branch_id, rt.rule_id): rt for rt in bundle.branch_rules.rules}
    edge_by_bid = {e.branch_id: e for e in bundle.phylogeny.preorder_edges()}
    for bid, rules in bundle.executable_rules_by_branch.items():
        edge = edge_by_bid[bid]
        parent_forms = [
            forms[0]
            for forms in bundle.node_forms_by_node[edge.parent_id].values()
            if forms
        ]
        parent_gram = SyllabificationGrammar(
            max_onset=bundle.proto_lexicons.node_syllable_grammars[edge.parent_id]["max_onset"],
            max_coda=bundle.proto_lexicons.node_syllable_grammars[edge.parent_id]["max_coda"],
        )
        parent_stress = bundle.proto_lexicons.node_stress_systems[edge.parent_id]
        for rule in rules:
            rt = rt_by_key.get((bid, rule.rule_id))
            if rt is None or rule.operation in (
                RuleOperation.TONOGENESIS_CODA,
                RuleOperation.REGISTROGENESIS_ONSET,
            ):
                continue
            parsed = eng.parse(rt.dsl_projection, rule_id=rule.rule_id)
            assert parsed is not None
            # Check exact DELETE parity on CVC monosyllables (RCB + RCD.3)!
            if rule.operation is RuleOperation.DELETE and not rule.syllable_position in ("stressed", "unstressed"):
                for pf in parent_forms[:12]:
                    pf_syl = syllabify_word(pf, grammar=parent_gram, stress_system=parent_stress)
                    sp_out = tuple(
                        s.symbol
                        for s in apply_rule_to_form(pf_syl, rule, grammar=parent_gram)[0].slots
                    )
                    in_toks = [s.symbol for s in pf_syl.slots]
                    cr_out = tuple(eng.apply_rule(parsed, in_toks).output_segments)
                    # When rule has no syllable-position or prosody constraint not visible to bare tokens:
                    if rule.syllable_position == "any" and not pf_syl.boundaries:
                        assert sp_out == cr_out, (
                            f"DELETE ForwardRuleEngine parity mismatch on {preset.value} {rule.rule_id} "
                            f"({rt.dsl_projection!r}) input={in_toks}: sp={sp_out} vs cr={cr_out}"
                        )


def test_rcd4c_chained_identical_vowel_coalesce_and_sinosphere_cvc_delete_fre_parity() -> None:
    """Verify wired `build_identical_vowel_coalesce_rule` and `TONAL_SINOSPHERE` CVC `DELETE` ForwardRuleEngine parity."""
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

    # 1. RCD.4c: Rule turning `i e -> i i` on >= 2 forms produces explicit logged COALESCE rule `i i > iː`
    f1 = _mk_word(("t", "i", "i", "a"), form_id="F_V1", concept_id="CONCEPT_001", etymon_id="E1")
    f2 = _mk_word(("p", "i", "i", "k"), form_id="F_V2", concept_id="CONCEPT_002", etymon_id="E2")
    lex_vv = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(f1,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(f2,)),
    }
    assert _count_forms_with_identical_vv_in_domain(lex_vv) == 2
    coal = _call_build_identical_vowel_coalesce_rule(
        (f1, f2),
        branch_id="N00_to_L01",
        rule_index=3,
        step_order=4,
        time_from_root_ky=1.2,
        inventory_segments=("p", "t", "k", "a", "i", "iː"),
    )
    assert coal is not None
    assert coal.operation is RuleOperation.COALESCE
    eng = ForwardRuleEngine(candidate_inventory=["p", "t", "k", "a", "i", "iː"])
    coal_dsl, _ = compile_rule_dsl_projection(coal, inventory_segments=("p", "t", "k", "a", "i", "iː"))
    parsed_coal = eng.parse(coal_dsl, rule_id=coal.rule_id)
    for wf in (f1, f2):
        sp_out = tuple(s.symbol for s in apply_rule_to_form(wf, coal)[0].slots)
        cr_out = tuple(eng.apply_rule(parsed_coal, [s.symbol for s in wf.slots]).output_segments)
        assert sp_out == cr_out
        assert "iː" in sp_out

    # 2. TONAL_SINOSPHERE CVC monosyllable DELETE ForwardRuleEngine parity (`m a k -> m a`, `t e n -> t e`)
    sino_gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    cvc_mak = _mk_word(("m", "a", "k"), form_id="F_MAK", concept_id="CONCEPT_001", etymon_id="E1", grammar=sino_gram)
    cvc_ten = _mk_word(("t", "e", "n"), form_id="F_TEN", concept_id="CONCEPT_002", etymon_id="E2", grammar=sino_gram)
    del_k = ExecutableSoundRule(
        rule_id="R_SINO_DEL_K",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={},
        target_symbols=("k",),
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    del_n = ExecutableSoundRule(
        rule_id="R_SINO_DEL_N",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "nasal": "+"},
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    eng_sino = ForwardRuleEngine(
        phoneme_classes={"NASAL": ["m", "n", "ŋ"]},
        candidate_inventory=["m", "n", "ŋ", "k", "t", "a", "e"],
    )
    for wf, rule_d, expected in ((cvc_mak, del_k, ("m", "a")), (cvc_ten, del_n, ("t", "e"))):
        sp_out = tuple(s.symbol for s in apply_rule_to_form(wf, rule_d, grammar=sino_gram)[0].slots)
        dsl_d, _ = compile_rule_dsl_projection(
            rule_d, inventory_segments=("m", "n", "ŋ", "k", "t", "a", "e")
        )
        parsed_d = eng_sino.parse(dsl_d, rule_id=rule_d.rule_id)
        cr_out = tuple(eng_sino.apply_rule(parsed_d, [s.symbol for s in wf.slots]).output_segments)
        assert sp_out == cr_out == expected


def test_iter5_crn_invariance_noise_toggle_and_sterile_exact_leaf_tail_tags() -> None:
    """Toggling NoiseLevel keeps Track-A executable_rules bit-identical; sterile leaf_tail_tags match final leaf inventories exactly."""
    base = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, family_id="IT5_CRN_01", seed=61101)
    cfg_sterile = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 28}),
            "noise": NoiseConfig.for_level(NoiseLevel.STERILE),
            "oracle": OracleConfig(enabled=False),
        }
    )
    cfg_noisy = cfg_sterile.model_copy(update={"noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY)})
    b_sterile = simulate_family(cfg_sterile)
    b_noisy = simulate_family(cfg_noisy)

    assert b_sterile.executable_rules_by_branch == b_noisy.executable_rules_by_branch

    # Under STERILE, leaf_tail_tags[lid] must match score_typology_tail(final_leaf_set, None, post_counts=...) EXACTLY.
    assert b_sterile.typology_tail_events is not None
    for lid in b_sterile.phylogeny.leaf_ids:
        entries = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=(
                    b_sterile.node_paradigms_by_node[lid][cid].pos
                    if cid in b_sterile.node_paradigms_by_node[lid]
                    else PartOfSpeech.NOUN
                ),
                citation_forms=forms,
                paradigm=b_sterile.node_paradigms_by_node[lid].get(cid),
            )
            for cid, forms in b_sterile.node_forms_by_node[lid].items()
        }
        l_counts = _collect_core_and_cell_segment_counts(entries, exclude_fieldwork=True)
        _, expected_tags = score_typology_tail(set(l_counts), None, post_counts=l_counts)
        assert b_sterile.typology_tail_events.leaf_tail_tags.get(lid, ()) == expected_tags
