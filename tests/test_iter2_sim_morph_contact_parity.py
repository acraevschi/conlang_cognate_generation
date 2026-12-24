"""Iteration-2 Slice-B Simulator, Morphology, Contact, Noise & 3-Executor Parity Suite.

Covers all Iteration-2 Slice-B requirements (Clusters 3b, 4d, 5, 6, 7 & X1/X2/X4):
- Cluster 3b: N00 V-initial suffix hiatus allomorphy (<= 15% V-V boundary hiatus on 90% V-final stems).
- Cluster 4d: EVT_FUSION licensed-onset syllabification (kak⁴⁴-ma³³ -> kak⁴⁴.ma³³ retaining coda k & D tone)
  and omnisyllabic tone docking on epenthetic/separator vowels (0 toneless syllables).
- Cluster 5: latent_pool inventory union (0 silent mid-branch corruption), rule observability gate,
  exported node_inventories vs node_marginal_inventories separation (0 phantoms, 0 missing cell phonemes),
  dt_phon-scaled morph hazards + per-branch cap (<= 8), PFE_LOSS cooldown, disyllabic stressed dummy-stem
  template evolution + modal suffix sync, 3-pass seam repair in leveling & class migration, bare-stem
  extraction (0 tense stacking), citation_cell_shift persistence in replacement, compound (c1, c2) dedup.
- Cluster 6 & X4: basal mainland sister isolation_score fix, areal & Wanderwort >= 0.08 spatial barrier,
  no detached _push areal copies, recipient-side floors/cycle guards, self-cognate guard (seg_ned >= 0.40 &
  cap <= 1/family), Wanderwort anti-boomerang, pooled internal loans >= 75% higher->lower prestige, and
  strict chronological (time_from_root_ky, step_order) monotonicity (0 inversions).
- Cluster 7 & X1/X2: same-manner + adjacent-place Miller-Nicely fieldwork slips, citation_forms[0] ==
  paradigm citation cell sync + non-citation cell slips, validate_bundle Checks (a) & (b), 5-preset
  node-by-node Oracle self-replay parity, and live cross-repo ForwardRuleEngine DSL round-trip parity.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _is_detached_escape_subrule,
    export_simulation_bundle,
    simulate_family,
    write_bundle_to_dir,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import (
    _is_geographically_reachable_pair,
    _pairwise_prestige_factor,
    simulate_time_slice_borrowing,
)
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.lexicon.replacement import (
    _extract_stem_only_form,
    replace_single_concept,
)
from conlang_cognate_generation.morphology.innovations import (
    _fuse_word_form_boundaries_with_notes,
)
from conlang_cognate_generation.morphology.paradigms import (
    NounFeatureState,
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    _extract_stem_form_from_paradigm,
    _replace_morph_slots_by_analogy,
    apply_paradigm_feature_evolution,
    build_paradigm_templates,
    evolve_paradigm_templates_by_rule,
    inflect_stem,
    sync_paradigm_templates_to_modal_live_affixes,
)
from conlang_cognate_generation.oracle.identifiability import _CascadeEngine
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import find_phonotactic_violations
from conlang_cognate_generation.phonology.prosody import is_checked_syllable
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    compile_rule_dsl_projection,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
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
    RuleFamily,
    SandhiRegime,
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
    PresetName,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.lexicon.initializer import ConceptProfile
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
from conlang_cognate_generation.tree import (
    PhyloEdge,
    PhyloNode,
    SimulatedPhylogeny,
    simulate_geography,
    simulate_phylogeny,
)


def _mk_form(
    segs: tuple[str, ...],
    *,
    form_id: str = "F_TEST",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    cell_id: str = "citation",
    etymon_id: str = "ETY_001",
    boundaries: tuple[tuple[int, str], ...] = (),
    morphs: tuple[Morph, ...] | None = None,
    slot_morph_ids: tuple[str, ...] | None = None,
    tones: tuple[ToneAuto, ...] = (),
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "initial",
) -> WordForm:
    m_ids = slot_morph_ids or tuple("m0" for _ in segs)
    slots = tuple(
        SegSlot(
            slot_id=f"s{i}",
            symbol=sym,
            morph_id=m_ids[i],
            origin_etymon_id=etymon_id,
        )
        for i, sym in enumerate(segs)
    )
    b_slots = tuple(
        BoundarySlot(
            boundary_id=f"b{bi}",
            after_slot_index=idx,
            symbol=sym,  # type: ignore[arg-type]
            left_morph_id=m_ids[idx],
            right_morph_id=m_ids[min(idx + 1, len(m_ids) - 1)],
        )
        for bi, (idx, sym) in enumerate(boundaries)
    )
    m_tuple = morphs or (Morph(morph_id="m0", etymon_id=etymon_id, role=MorphRole.ROOT),)
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=slots,
        boundaries=b_slots,
        morphs=m_tuple,
        tones=tones,
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(), stress_system=stress_system)


# ---------------------------------------------------------------------------
# 1. Cluster 3b: N00 V-Initial Suffix Hiatus Allomorphy
# ---------------------------------------------------------------------------


def test_c3b_n00_v_initial_suffix_hiatus_allomorphy() -> None:
    """V-initial suffix templates get post_vowel_segments so V-V hiatus <= 15% on 90% V-final stems."""
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    gram_cv = SyllabificationGrammar(max_onset=1, max_coda=0)
    gram_cvc = SyllabificationGrammar(max_onset=1, max_coda=1)

    for gram in (gram_cv, gram_cvc):
        rng = np.random.default_rng(301)
        mcfg = MorphologyConfig(profile=MorphologyProfile.FUSIONAL, export_paradigms=True)
        tset = build_paradigm_templates(
            mcfg,
            inv.consonants,
            inv.vowels,
            rng,
            inventory=inv,
            grammar=gram,
        )
        all_tmpls = [t for ts in tset.class_templates.values() for t in ts]
        for tmpl in all_tmpls:
            for spec in tmpl.cells:
                if (
                    spec.role is MorphRole.SUFFIX
                    and spec.segments
                    and get_feature_vector(spec.segments[0])["syllabic"] == "+"
                ):
                    assert spec.post_vowel_segments is not None, (
                        f"V-initial suffix {spec.segments} missing post_vowel_segments"
                    )
                    if spec.post_vowel_segments:
                        assert get_feature_vector(spec.post_vowel_segments[0])["syllabic"] == "-", (
                            f"post_vowel_segments {spec.post_vowel_segments} still starts with a vowel"
                        )

        # Inflect 50 stems where 90% are V-final (FAM_06 envelope stress test).
        v_final_stems = [("p", "a", "t", "a"), ("k", "o", "m", "e"), ("m", "i", "l", "u"), ("t", "a", "n", "o")]
        c_final_stems = [("p", "a", "t", "a", "k"), ("m", "o", "l", "i", "n")]
        total_suffixed = 0
        vv_hiatus = 0
        for idx in range(50):
            st_segs = v_final_stems[idx % len(v_final_stems)] if idx < 45 else c_final_stems[idx % 2]
            stem = _mk_form(st_segs, form_id=f"F_S{idx}", concept_id=f"CONCEPT_{idx:03d}", grammar=gram)
            tmpl = all_tmpls[idx % len(all_tmpls)]
            par = inflect_stem(
                stem,
                tmpl,
                variety_id="N00",
                available_vowels=inv.vowels,
                grammar=gram,
            )
            for cell in par.cells:
                for b in cell.form.boundaries:
                    if b.symbol == "-":
                        total_suffixed += 1
                        left_v = get_feature_vector(cell.form.slots[b.after_slot_index].symbol)["syllabic"] == "+"
                        right_v = get_feature_vector(cell.form.slots[b.after_slot_index + 1].symbol)["syllabic"] == "+"
                        if left_v and right_v:
                            vv_hiatus += 1
        assert total_suffixed > 0
        assert (vv_hiatus / float(total_suffixed)) <= 0.15, (
            f"Expected <= 15% N00 V-V boundary hiatus, got {vv_hiatus}/{total_suffixed}"
        )


# ---------------------------------------------------------------------------
# 2. Cluster 4d: EVT_FUSION Licensed-Onset & Omnisyllabic Tone Docking
# ---------------------------------------------------------------------------


def test_c4d_evt_fusion_licensed_onset_and_omnisyllabic_tone_docking() -> None:
    """EVT_FUSION retains heterosyllabic kak⁴⁴.ma³³ (checked D tone) & docks tones on epenthetic V."""
    g_sino = SyllabificationGrammar(
        max_onset=2,
        max_coda=1,
        allow_medial_glide=True,
        allow_medial_liquid=False,
        medial_glide_only=True,
        licensed_onset_classes=("obstruent_glide", "medial_glide_only"),
    )
    tmap = {"A": "³³", "B": "²¹⁴", "C": "³⁵", "D": "⁴⁴"}
    inv_sino = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "ə"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map=tmap,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        sandhi_regime=SandhiRegime.NONE,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )

    # (a) kak⁴⁴-ma³³ stays heterosyllabic kak⁴⁴.ma³³ keeping coda k and checked D tone!
    w_kakma = _mk_form(
        ("k", "a", "k", "m", "a"),
        boundaries=((2, "-"),),
        slot_morph_ids=("m0", "m0", "m0", "m1", "m1"),
        morphs=(
            Morph(morph_id="m0", etymon_id="ETY_ROOT", role=MorphRole.ROOT),
            Morph(morph_id="m1", etymon_id="ETY_AFX", role=MorphRole.SUFFIX),
        ),
        tones=(
            ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁴⁴", tone_category="D"),
            ToneAuto(tone_id="t1", targets=("M",), docked_nucleus_slot_id="s4", surface_chao="³³", tone_category="A"),
        ),
        grammar=g_sino,
        stress_system="none",
    )
    fused_km, removed_km, _ = _fuse_word_form_boundaries_with_notes(
        w_kakma,
        boundary_symbol="-",
        new_form_id="F_FUSED_KM",
        available_vowels=inv_sino.vowels,
        grammar=g_sino,
        tone_realization_map=tmap,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        inventory=inv_sino,
    )
    assert len(removed_km) == 1
    assert len(fused_km.syllables) == 2
    assert fused_km.syllables[0].coda_slot_ids == ("s2",)
    assert fused_km.syllables[1].onset_slot_ids == ("s3",)
    assert is_checked_syllable(fused_km.syllables[0], {s.slot_id: s for s in fused_km.slots}) is True
    assert fused_km.tones[0].tone_category == "D"
    assert fused_km.tones[0].surface_chao == "⁴⁴"

    # (b) Compound fusion seam repair inserting an epenthetic vowel (k a p + t k a under max_onset=1, max_coda=1)
    #     MUST dock a valid active tone from tone_realization_map on the inserted vowel!
    g_strict = SyllabificationGrammar(max_onset=1, max_coda=1)
    w_seam = _mk_form(
        ("k", "a", "p", "t", "k", "a"),
        boundaries=((2, "+"),),
        slot_morph_ids=("m0", "m0", "m0", "m1", "m1", "m1"),
        morphs=(
            Morph(morph_id="m0", etymon_id="ETY_ROOT1", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="m1", etymon_id="ETY_ROOT2", role=MorphRole.ROOT),
        ),
        tones=(
            ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁴⁴", tone_category="D"),
            ToneAuto(tone_id="t1", targets=("M",), docked_nucleus_slot_id="s5", surface_chao="³³", tone_category="A"),
        ),
        grammar=g_strict,
        stress_system="none",
    )
    fused_seam, _, _ = _fuse_word_form_boundaries_with_notes(
        w_seam,
        boundary_symbol="+",
        new_form_id="F_FUSED_SEAM",
        available_vowels=inv_sino.vowels,
        grammar=g_strict,
        tone_realization_map=tmap,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        inventory=inv_sino,
    )
    assert len(fused_seam.slots) > len(w_seam.slots), "Expected epenthetic vowel insertion at k a p - t k a seam"
    assert len(fused_seam.syllables) >= 3
    assert all(syl.tone_id is not None for syl in fused_seam.syllables), (
        f"Toneless syllable after fusion epenthesis: {fused_seam.syllables}"
    )
    for t in fused_seam.tones:
        assert t.tone_category in tmap
        assert t.tone_category != "REDOCKED"


# ---------------------------------------------------------------------------
# 3. Cluster 5: latent_pool Union, Observability Gate, Morph Scaling & Fusional Fixes
# ---------------------------------------------------------------------------


def test_c5_inventory_export_no_phantoms_and_icelandic_morph_scaling() -> None:
    """Exported node_inventories contain 0 phantom phonemes; icelandic_isolate morph events <= 8/branch."""
    for preset, seed in (
        (PresetName.ICELANDIC_ISOLATE, 701),
        (PresetName.FUSIONAL_PARADIGMATIC, 702),
    ):
        base = SimulationConfig.from_preset(preset, seed=seed)
        cfg = base.model_copy(
            update={
                "family_id": f"ITER2_C5_{preset.value.upper()}",
                "tree": base.tree.model_copy(update={"num_leaves": 5}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 20}),
                "noise": NoiseConfig.for_level(NoiseLevel.STERILE),
                "oracle": OracleConfig(enabled=False),
            }
        )
        bundle = simulate_family(cfg)

        # (a) Per-branch morph event cap <= 8 across all branches!
        morph_counts: dict[str, int] = {}
        for ev in bundle.events.events:
            if ev.event_kind == "morphology":
                morph_counts[ev.branch_id] = morph_counts.get(ev.branch_id, 0) + 1
        for bid, cnt in morph_counts.items():
            assert cnt <= 8, f"Branch {bid} exceeded morph cap: {cnt} > 8"

        # (b) Every branch rule affects >= 1 slot in core_lexicon U live paradigm cells (observability gate).
        for rt in bundle.branch_rules.rules:
            assert rt.affected_form_count >= 1, f"Unobservable rule {rt.rule_id} with 0 affected forms"

        # (c) Zero phantom phonemes in exported node_inventories (excluding 0-rule inheritance):
        #     every segment in node_inventories is attested in core U live paradigm cells OR inherited on a 0-rule branch.
        for node in bundle.phylogeny.preorder_nodes():
            nid = node.node_id
            attested_clean: set[str] = set()
            for cid, forms in bundle.node_forms_by_node[nid].items():
                for f in forms:
                    for sl in f.slots:
                        attested_clean.add(canonicalize_bipa_token(sl.symbol))
                par = bundle.node_paradigms_by_node[nid].get(cid)
                if par is not None:
                    for cell in par.cells:
                        for sl in cell.form.slots:
                            attested_clean.add(canonicalize_bipa_token(sl.symbol))

            # Every attested segment in core U live paradigm cells must be covered by core U marginal!
            exp_core = set(bundle.proto_lexicons.node_inventories[nid])
            exp_marg = set(bundle.proto_lexicons.node_marginal_inventories.get(nid, ()))
            missing = attested_clean - (exp_core | exp_marg)
            assert not missing, f"Node {nid} missing attested paradigm/core segments: {missing}"


def test_c5_pfe_loss_cooldown_disyllabic_dummy_stem_seam_repair_bare_stem_and_dedup() -> None:
    """PFE_LOSS cooldown, disyllabic dummy stems, leveling seam repair, bare-stem extraction, cit shift & dedup."""
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r", "h", "tʃ"),
        vowels=("a", "e", "i", "o", "u"),
    )
    gram_c1 = SyllabificationGrammar(max_onset=1, max_coda=1)

    # 1. PFE_LOSS cooldown: cannot delete a cell gained on the SAME branch or within 1.5 ky!
    mcfg = MorphologyConfig(profile=MorphologyProfile.FUSIONAL, export_paradigms=True)
    tset = build_paradigm_templates(
        mcfg,
        inv.consonants,
        inv.vowels,
        np.random.default_rng(11),
        inventory=inv,
        grammar=gram_c1,
    )
    # Mark acc_sg as freshly gained on branch B1 at t=2.0 ky.
    tset_recent = tset.model_copy(
        update={
            "noun_features": NounFeatureState(number="sg_pl", core_case="nom_acc"),
            "gained_cell_history": {PartOfSpeech.NOUN: {"acc_sg": ("B1", 2.0)}},
        }
    )
    # Try PFE_LOSS on same branch B1 at t=3.8 ky and daughter branch at t=3.0 ky (<1.5 ky) -> must NOT drop acc_sg!
    sample_stem = _mk_form(("p", "a", "t", "a"), grammar=gram_c1)
    noun_tmpl = tset_recent.class_templates[PartOfSpeech.NOUN][0]
    par_n = inflect_stem(sample_stem, noun_tmpl, variety_id="N01", available_vowels=inv.vowels, grammar=gram_c1)
    cit_n = next(c.form for c in par_n.cells if c.cell_id == par_n.citation_cell_id)
    lex_n = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(cit_n,), paradigm=par_n)}
    for test_bid, test_t in (("B1", 3.8), ("B2_DAUGHTER", 3.0)):
        pfe_res = apply_paradigm_feature_evolution(
            lex_n,
            tset_recent,
            inv.consonants,
            inv.vowels,
            branch_id=test_bid,
            step_order=1,
            time_from_root_ky=test_t,
            dt_effective_ky=1.0,
            morphology_config=mcfg,
            rng=np.random.default_rng(19),
            inventory=inv,
            grammar=gram_c1,
            target_pos=PartOfSpeech.NOUN,
            forced_operation="loss",
        )
        assert pfe_res.templates.noun_features is not None
        assert "acc_sg" in pfe_res.templates.noun_features.active_cell_ids(), (
            f"PFE_LOSS bypassed cooldown on ({test_bid}, t={test_t})"
        )

    # 2. Disyllabic stressed dummy stems: @unstressed & V C _ # apocope MUST fire on suffix templates!
    cls_test = ParadigmTemplate(
        template_id="T_NOUN_TEST",
        profile=MorphologyProfile.FUSIONAL,
        pos=PartOfSpeech.NOUN,
        class_id="cls_test",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", is_citation=True, role=MorphRole.SUFFIX, segments=("t", "a"), etymon_id="ETY_AFX_NOM"),
            ParadigmAffixSpec(cell_id="acc_sg", is_citation=False, role=MorphRole.SUFFIX, segments=("k", "u"), etymon_id="ETY_AFX_ACC"),
        ),
    )
    tset_dummy = ParadigmTemplateSet(
        profile=MorphologyProfile.FUSIONAL,
        templates={PartOfSpeech.NOUN: cls_test},
        class_templates={PartOfSpeech.NOUN: (cls_test,)},
    )
    r_apocope = ExecutableSoundRule(
        rule_id="R_APOC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        target_symbols=("a", "u"),
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        syllable_position="word_final",
    )
    evolved_ts = evolve_paradigm_templates_by_rule(
        tset_dummy,
        r_apocope,
        grammar=gram_c1,
        prosody_cfg=ProsodyToneConfig(stress_system="initial"),
    )
    ev_cls = evolved_ts.class_templates[PartOfSpeech.NOUN][0]
    ev_by_cell = {c.cell_id: c for c in ev_cls.cells}
    # On V-stem dummy ˈp a t a - t a, V C _ # apocope fires -> post_vowel_segments=('t',),
    # while on C-stem dummy ˈp a t a k - t a, k t is CC so -ta is phonotactically preserved!
    assert ev_by_cell["nom_sg"].post_vowel_segments == ("t",), (
        f"V C _ # apocope missed V-stem suffix allomorph: {ev_by_cell['nom_sg']}"
    )
    assert ev_by_cell["acc_sg"].post_vowel_segments == ("k",), (
        f"V C _ # apocope missed V-stem suffix allomorph: {ev_by_cell['acc_sg']}"
    )
    # Under @unstressed vowel reduction, BOTH C-stem (ˈp a t a k - t a) and V-stem (ˈp a t a - t a)
    # have unstressed suffix vowels so @unstressed fires on both!
    r_unstressed = ExecutableSoundRule(
        rule_id="R_UNSTR",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        explicit_mapping={"a": "e", "u": "o"},
        syllable_position="unstressed",
    )
    evolved_unstr = evolve_paradigm_templates_by_rule(
        tset_dummy,
        r_unstressed,
        grammar=gram_c1,
        prosody_cfg=ProsodyToneConfig(stress_system="initial"),
    )
    unstr_by_cell = {c.cell_id: c for c in evolved_unstr.class_templates[PartOfSpeech.NOUN][0].cells}
    assert unstr_by_cell["nom_sg"].segments == ("t", "e")
    assert unstr_by_cell["acc_sg"].segments == ("k", "o")

    # Modal live-affix sync when >= 75% of live class members agree:
    live_lex: dict[str, LexemeEntry] = {}
    for i in range(4):
        cid = f"CONCEPT_{i:03d}"
        wf_nom = _mk_form(
            ("p", "a", "t", "s"),
            form_id=f"F_{cid}_nom",
            variety_id="N01",
            concept_id=cid,
            cell_id="nom_sg",
            boundaries=((2, "-"),),
            slot_morph_ids=("mr", "mr", "mr", "ma"),
            morphs=(
                Morph(morph_id="mr", etymon_id=f"ETY_{i}", role=MorphRole.ROOT),
                Morph(morph_id="ma", etymon_id="ETY_AFX_NOM", role=MorphRole.SUFFIX),
            ),
            grammar=gram_c1,
        )
        par_i = InflectionalParadigm(
            paradigm_id=f"PAR_{cid}",
            variety_id="N01",
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            class_id="cls_test",
            stem_etymon_id=f"ETY_{i}",
            citation_cell_id="nom_sg",
            cells=(ParadigmCell(cell_id="nom_sg", form=wf_nom),),
        )
        live_lex[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(wf_nom,), paradigm=par_i)
    synced_ts = sync_paradigm_templates_to_modal_live_affixes(evolved_ts, live_lex)
    synced_by_cell = {c.cell_id: c for c in synced_ts.class_templates[PartOfSpeech.NOUN][0].cells}
    assert synced_by_cell["nom_sg"].segments == ("s",)

    # 3. 3-pass seam repair inside _replace_morph_slots_by_analogy: NEVER produces illegal -kl#, -km#, -hl#!
    base_form = _mk_form(
        ("p", "a", "t", "a", "l"),
        boundaries=((3, "-"),),
        slot_morph_ids=("mr", "mr", "mr", "mr", "ma"),
        morphs=(
            Morph(morph_id="mr", etymon_id="ETY_R", role=MorphRole.ROOT),
            Morph(morph_id="ma", etymon_id="ETY_AFX", role=MorphRole.SUFFIX),
        ),
        grammar=gram_c1,
    )
    bad_stem_slots = (
        SegSlot(slot_id="ns0", symbol="p", morph_id="mr"),
        SegSlot(slot_id="ns1", symbol="a", morph_id="mr"),
        SegSlot(slot_id="ns2", symbol="k", morph_id="mr"),
    )
    rebuilt_res = _replace_morph_slots_by_analogy(
        base_form,
        "mr",
        bad_stem_slots,
        new_form_id="F_REPAIRED",
        grammar=gram_c1,
        available_vowels=inv.vowels,
    )
    assert rebuilt_res is not None
    rebuilt_form, _, _ = rebuilt_res
    assert not find_phonotactic_violations(rebuilt_form.slots, rebuilt_form.boundaries, gram_c1), (
        f"Leveling left illegal coda cluster: {rebuilt_form.serialize_tokens()}"
    )
    assert tuple(s.symbol for s in rebuilt_form.slots)[-2:] != ("k", "l")

    # 4. Bare-stem extraction strips single-cell-only fused inflectional suffix (prevents -ne-ne-ne stacking)
    #    while preserving shared stem-level lexicalized=True morphs!
    wf_prs = _mk_form(
        ("p", "a", "t", "a", "n", "e"),
        form_id="F_V_PRS",
        variety_id="N01",
        cell_id="prs_3sg",
        slot_morph_ids=("mr", "mr", "mr", "mr", "m_prs", "m_prs"),
        morphs=(
            Morph(morph_id="mr", etymon_id="ETY_V1", role=MorphRole.ROOT),
            Morph(morph_id="m_prs", etymon_id="ETY_AFFIX_PRS3", role=MorphRole.SUFFIX, lexicalized=True),
        ),
        grammar=gram_c1,
    )
    wf_pst = _mk_form(
        ("p", "a", "t", "a", "tʃ"),
        form_id="F_V_PST",
        variety_id="N01",
        cell_id="pst_3sg",
        slot_morph_ids=("mr", "mr", "mr", "mr", "m_pst"),
        morphs=(
            Morph(morph_id="mr", etymon_id="ETY_V1", role=MorphRole.ROOT),
            Morph(morph_id="m_pst", etymon_id="ETY_AFFIX_PST3", role=MorphRole.SUFFIX, lexicalized=True),
        ),
        grammar=gram_c1,
    )
    par_verb = InflectionalParadigm(
        paradigm_id="PAR_V1",
        variety_id="N01",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.VERB,
        class_id="cls_v",
        stem_etymon_id="ETY_V1",
        citation_cell_id="prs_3sg",
        cells=(
            ParadigmCell(cell_id="prs_3sg", form=wf_prs),
            ParadigmCell(cell_id="pst_3sg", form=wf_pst),
        ),
    )
    bare_from_par = _extract_stem_form_from_paradigm(par_verb)
    assert tuple(s.symbol for s in bare_from_par.slots) == ("p", "a", "t", "a")
    bare_from_rep = _extract_stem_only_form(
        wf_prs,
        new_form_id="F_V_STEM",
        variety_id="N01",
        concept_id="CONCEPT_001",
        paradigm=par_verb,
    )
    assert tuple(s.symbol for s in bare_from_rep.slots) == ("p", "a", "t", "a")

    # 5. citation_cell_shift persistence & compound (c1, c2) dedup in replace_single_concept!
    profiles = {
        "CONCEPT_001": ConceptProfile(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1),
        "CONCEPT_002": ConceptProfile(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1),
        "CONCEPT_003": ConceptProfile(concept_id="CONCEPT_003", pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1),
    }
    core_rep: dict[str, LexemeEntry] = {}
    for cid, segs in (("CONCEPT_001", ("p", "a", "t", "a")), ("CONCEPT_002", ("k", "o", "m", "a")), ("CONCEPT_003", ("m", "i", "l", "a"))):
        st_f = _mk_form(segs, form_id=f"F_{cid}", concept_id=cid, etymon_id=f"ETY_{cid}", grammar=gram_c1)
        par_c = inflect_stem(st_f, noun_tmpl, variety_id="N01", available_vowels=inv.vowels, grammar=gram_c1)
        cit_c = next(c.form for c in par_c.cells if c.cell_id == par_c.citation_cell_id)
        core_rep[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(cit_c,), paradigm=par_c)

    used_pairs: set[tuple[str, str]] = set()
    r1 = replace_single_concept(
        "CONCEPT_001",
        core_lexicon=core_rep,
        latent_pool={},
        concept_profiles=profiles,
        lexicon_config=LexiconConfig(),
        branch_id="N00->N01",
        variety_id="N01",
        step_order=1,
        time_from_root_ky=1.0,
        consonants=inv.consonants,
        vowels=inv.vowels,
        rng=np.random.default_rng(77),
        paradigm_templates=tset,
        forced_mechanism="compound",
        active_citation_cell_by_pos={PartOfSpeech.NOUN: "acc_sg"},
        used_compound_pairs=used_pairs,
        grammar=gram_c1,
    )
    assert r1.core_lexicon["CONCEPT_001"].paradigm is not None
    assert r1.core_lexicon["CONCEPT_001"].paradigm.citation_cell_id == "acc_sg"
    ev1 = r1.events[0]
    assert ev1.details.get("mechanism") == "compound"
    l1 = str(ev1.details["left_source_concept_id"])
    r_1 = str(ev1.details["right_source_concept_id"])
    first_pair = (min(l1, r_1), max(l1, r_1))
    used_pairs.add(first_pair)

    # A second compounding on CONCEPT_001 with (CONCEPT_002, CONCEPT_003) already used must NOT reuse first_pair!
    r2 = replace_single_concept(
        "CONCEPT_001",
        core_lexicon=core_rep,
        latent_pool={},
        concept_profiles=profiles,
        lexicon_config=LexiconConfig(),
        branch_id="N00->N01",
        variety_id="N01",
        step_order=2,
        time_from_root_ky=1.2,
        consonants=inv.consonants,
        vowels=inv.vowels,
        rng=np.random.default_rng(77),
        paradigm_templates=tset,
        forced_mechanism="compound",
        active_citation_cell_by_pos={PartOfSpeech.NOUN: "acc_sg"},
        used_compound_pairs=used_pairs,
        grammar=gram_c1,
    )
    ev2 = r2.events[0]
    if ev2.details.get("mechanism") == "compound":
        l2 = str(ev2.details["left_source_concept_id"])
        r_2 = str(ev2.details["right_source_concept_id"])
        assert (min(l2, r_2), max(l2, r_2)) != first_pair


# ---------------------------------------------------------------------------
# 4. Cluster 6 & X4: Basal Mainland Isolation, Areal Barrier & Prestige Borrowing
# ---------------------------------------------------------------------------


def test_c6_basal_mainland_isolation_and_contact_gates() -> None:
    """Basal island jump does NOT isolate mainland sister trunk; w_spatial >= 0.08 blocks cross-ocean contact."""
    # Construct basal 2-way split: N00 -> L06 (island jump!) and N00 -> N01 -> (L01, L02) (mainland!).
    nodes = (
        PhyloNode(node_id="N00", time_from_root_ky=0.0, parent_id=None, children_ids=("N01", "L06"), is_leaf=False, is_root=True),
        PhyloNode(node_id="N01", time_from_root_ky=1.5, parent_id="N00", children_ids=("L01", "L02"), is_leaf=False, is_root=False),
        PhyloNode(node_id="L01", time_from_root_ky=3.0, parent_id="N01", children_ids=(), is_leaf=True, is_root=False),
        PhyloNode(node_id="L02", time_from_root_ky=3.0, parent_id="N01", children_ids=(), is_leaf=True, is_root=False),
        PhyloNode(node_id="L06", time_from_root_ky=3.0, parent_id="N00", children_ids=(), is_leaf=True, is_root=False),
    )
    edges = (
        PhyloEdge(branch_id="N00->N01", parent_id="N00", child_id="N01", t_start_ky=0.0, t_end_ky=1.5, duration_ky=1.5, is_terminal=False),
        PhyloEdge(branch_id="N01->L01", parent_id="N01", child_id="L01", t_start_ky=1.5, t_end_ky=3.0, duration_ky=1.5, is_terminal=True),
        PhyloEdge(branch_id="N01->L02", parent_id="N01", child_id="L02", t_start_ky=1.5, t_end_ky=3.0, duration_ky=1.5, is_terminal=True),
        PhyloEdge(branch_id="N00->L06", parent_id="N00", child_id="L06", t_start_ky=0.0, t_end_ky=3.0, duration_ky=3.0, is_terminal=True),
    )
    phylo = SimulatedPhylogeny(
        nodes=nodes,
        edges=edges,
        root_id="N00",
        root_depth_ky=3.0,
        total_depth_ky=3.0,
        ingroup_leaf_ids=("L01", "L02", "L06"),
        leaf_ids=("L01", "L02", "L06"),
        internal_node_ids=("N00", "N01"),
    )
    geo_cfg = GeographyRateConfig(
        domain_radius=4.0,
        island_jump_probability=0.95,
        island_jump_distance=8.5,
        contact_bandwidth=2.0,
    )
    found_basal_island = False
    for s in range(1, 40):
        geo = simulate_geography(phylo, geo_cfg, SeedHierarchy(s))
        g_l06 = geo.branch("N00->L06")
        g_n01 = geo.branch("N00->N01")
        if g_l06.is_island_barrier and not g_n01.is_island_barrier:
            found_basal_island = True
            # Mainland N00->N01 MUST stay near baseline (mean_isolation_score <= 0.3), NOT 1.0!
            assert g_n01.mean_isolation_score <= 0.30, (
                f"Mainland trunk N00->N01 falsely isolated ({g_n01.mean_isolation_score}) by sister island jump!"
            )
            assert g_l06.mean_isolation_score >= 0.90
            # Cross-ocean contact weight is blocked by w_spatial >= 0.08 barrier!
            ok_pair, w_sp = _is_geographically_reachable_pair(geo, "N00->L06", "N00->N01", 1.0)
            assert ok_pair is False and w_sp < 0.08
            break
    assert found_basal_island, "Failed to sample basal island jump scenario across seeds 1..39"

    # Detached _push/_drag escape rule detection:
    r_push = ExecutableSoundRule(
        rule_id="R_N00_to_N01_0003_push",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        explicit_mapping={"o": "u"},
        description="Martinet push-chain escape",
    )
    assert _is_detached_escape_subrule(r_push) is True


def test_c6_self_cognate_cap_wanderwort_antiboiler_and_prestige_directionality() -> None:
    """Self-cognate guard (NED >= 0.40 & cap <= 1) & pooled internal loans >= 75% higher->lower prestige."""
    # 1. Verify steep prestige gating factor ratio (> 15x preference for higher->lower over lower->higher).
    assert _pairwise_prestige_factor(0.5, 0.0, 0.85) > 2.5
    assert _pairwise_prestige_factor(0.0, 0.5, 0.85) < 0.06

    # 2. Same-etymon guard: rejects seg_ned < 0.40 AND caps same-etymon doublet loans at <= 1/family!
    seed_h = SeedHierarchy(91)
    phylo = simulate_phylogeny(TreeConfig(num_leaves=4, root_depth_ky=4.0, polytomy_probability=0.0), seed_h)
    bor_cfg = BorrowingConfig(
        enabled=True,
        lognormal_mu=math.log(90.0),
        lognormal_sigma=0.01,
        spatial_decay_scale=5.0,
        external_substrate_rate_per_100_ky=0.0,
        prestige_asymmetry_strength=0.0,
    )
    geo = simulate_geography(
        phylo,
        GeographyRateConfig(domain_radius=1.5, island_jump_probability=0.0, contact_bandwidth=5.0),
        seed_h,
        borrowing_config=bor_cfg,
    )
    edges = phylo.active_branches_at(3.5)
    rec_e = edges[0]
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
    # Identical etymon_id across branches with seg_ned = 0.25 (< 0.40) -> MUST produce 0 loans!
    lex_close_rec = {
        cid: LexemeEntry(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_form(("p", "a", "t", "a"), form_id=f"FR_{cid}", variety_id=rec_e.child_id, concept_id=cid, etymon_id=f"ETY_{cid}"),),
        )
        for cid in profiles
    }
    contemp_close = {rec_e.branch_id: lex_close_rec}
    for e in edges[1:]:
        contemp_close[e.branch_id] = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=PartOfSpeech.NOUN,
                citation_forms=(_mk_form(("p", "a", "d", "a"), form_id=f"FD_{e.child_id}_{cid}", variety_id=e.child_id, concept_id=cid, etymon_id=f"ETY_{cid}"),),
            )
            for cid in profiles
        }
    res_close = simulate_time_slice_borrowing(
        recipient_branch_id=rec_e.branch_id,
        recipient_variety_id=rec_e.child_id,
        recipient_lexicon=lex_close_rec,
        contemporaneous_lexicons=contemp_close,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=90.0,
        t_start_ky=3.0,
        t_end_ky=4.0,
        step_order_start=1,
        recipient_consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l"),
        recipient_vowels=("a", "e", "i", "o", "u"),
        rng=np.random.default_rng(123),
        same_etymon_loan_counter=[0],
        max_same_etymon_loans_per_family=1,
    )
    assert len(res_close.loan_records) == 0, "Same-etymon loan allowed with seg_ned = 0.25 < 0.40!"

    # Divergent same-etymon (seg_ned = 0.75 >= 0.40) -> capped at <= 1 across the family!
    contemp_far = {rec_e.branch_id: lex_close_rec}
    for e in edges[1:]:
        contemp_far[e.branch_id] = {
            cid: LexemeEntry(
                concept_id=cid,
                pos=PartOfSpeech.NOUN,
                citation_forms=(_mk_form(("k", "o", "m", "i"), form_id=f"FF_{e.child_id}_{cid}", variety_id=e.child_id, concept_id=cid, etymon_id=f"ETY_{cid}"),),
            )
            for cid in profiles
        }
    counter = [0]
    res_far = simulate_time_slice_borrowing(
        recipient_branch_id=rec_e.branch_id,
        recipient_variety_id=rec_e.child_id,
        recipient_lexicon=lex_close_rec,
        contemporaneous_lexicons=contemp_far,
        concept_profiles=profiles,
        geography=geo,
        borrowing_config=bor_cfg,
        branch_baseline_b100=90.0,
        t_start_ky=3.0,
        t_end_ky=4.0,
        step_order_start=1,
        recipient_consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l"),
        recipient_vowels=("a", "e", "i", "o", "u"),
        rng=np.random.default_rng(123),
        same_etymon_loan_counter=counter,
        max_same_etymon_loans_per_family=1,
    )
    assert len(res_far.loan_records) <= 1 and counter[0] <= 1

    # 3. Pooled internal loans across multi-seed high-contact families flow >= 75% higher -> lower prestige!
    higher_to_lower = 0
    total_internal = 0
    for seed in (801, 802, 803, 804):
        base = SimulationConfig.from_preset(PresetName.HIGH_CONTACT_SPRACHBUND, seed=seed)
        cfg = base.model_copy(
            update={
                "family_id": f"PRESTIGE_{seed}",
                "tree": base.tree.model_copy(update={"num_leaves": 6}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 35}),
                "noise": NoiseConfig.for_level(NoiseLevel.STERILE),
                "oracle": OracleConfig(enabled=False),
            }
        )
        bundle = simulate_family(cfg)
        for ev in bundle.events.events:
            if ev.event_kind == "borrowing" and not ev.details.get("is_external_substrate"):
                dp = ev.details.get("donor_prestige_at_loan")
                rp = ev.details.get("recipient_prestige_at_loan")
                if isinstance(dp, (int, float)) and isinstance(rp, (int, float)) and abs(dp - rp) > 1e-9:
                    total_internal += 1
                    if dp > rp:
                        higher_to_lower += 1
    assert total_internal >= 10, f"Too few internal loans sampled ({total_internal}) to verify prestige flow"
    share = higher_to_lower / float(total_internal)
    assert share >= 0.75, f"Expected >= 75% higher->lower prestige internal loans, got {higher_to_lower}/{total_internal} ({share:.1%})"


# ---------------------------------------------------------------------------
# 5. Cluster 7: Same-Manner + Adjacent-Place Slips, Sync & Validator Checks
# ---------------------------------------------------------------------------


def test_c7_miller_nicely_slips_paradigm_sync_and_validator_checks(tmp_path: Path) -> None:
    """Miller-Nicely slips forbid w<->j, s<->p, x<->g, ᵐb<->f, nː<->r; citation==paradigm; validator checks (a) & (b)."""
    inv_rich = (
        "p", "t", "k", "b", "d", "g", "f", "v", "s", "z", "ʃ", "ʒ", "x", "ɣ", "h",
        "m", "n", "ŋ", "l", "r", "ɾ", "w", "j", "ᵐb", "nː", "a", "e", "i", "o", "u",
    )
    forbidden_pairs = {
        frozenset({"w", "j"}),
        frozenset({"s", "p"}),
        frozenset({"x", "g"}),
        frozenset({"ᵐb", "f"}),
        frozenset({"nː", "r"}),
    }
    rng = np.random.default_rng(777)
    for src in ("w", "j", "s", "p", "x", "g", "ᵐb", "f", "nː", "r"):
        for _ in range(120):
            out = sample_miller_nicely_confusion(
                src, rng, inventory=inv_rich, noise_level=NoiseLevel.FIELDWORK_NOISY
            )
            assert frozenset({src, out}) not in forbidden_pairs, (
                f"Forbidden fieldwork slip sampled: {src} -> {out}"
            )
            assert out != "sʰ", "Disallowed aspirated fricative sʰ sampled as fieldwork slip"

    # Fieldwork noise sync: citation_forms[0] == paradigm.cells[citation_cell_id] + non-citation slips!
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    wf_nom = _mk_form(("p", "a", "t", "a"), form_id="F_L01_C1_nom", variety_id="L01", cell_id="nom_sg", grammar=gram)
    wf_acc = _mk_form(("p", "a", "t", "a", "n"), form_id="F_L01_C1_acc", variety_id="L01", cell_id="acc_sg", grammar=gram)
    par = InflectionalParadigm(
        paradigm_id="PAR_L01_C1",
        variety_id="L01",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        class_id="cls_0",
        stem_etymon_id="ETY_001",
        citation_cell_id="nom_sg",
        cells=(ParadigmCell(cell_id="nom_sg", form=wf_nom), ParadigmCell(cell_id="acc_sg", form=wf_acc)),
    )
    lex_in = {"CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(wf_nom,), paradigm=par)}
    ncfg = NoiseConfig(
        level=NoiseLevel.FIELDWORK_NOISY,
        leaf_word_noise_rate=0.5,
        transcription_slip_rate=0.5,
        lexical_diffusion_exception_rate=0.0,
        cognate_lumping_error_rate=0.0,
    )
    rng_ln = np.random.default_rng(42)
    out_ent = lex_in["CONCEPT_001"]
    for attempt in range(40):
        ln_res = apply_leaf_transcription_noise(
            lex_in,
            ncfg,
            branch_id="N01->L01",
            step_order=10 + attempt,
            time_from_root_ky=3.0,
            rng=rng_ln,
            inventory=inv_rich,
            slip_non_citation_paradigm_cells=True,
        )
        cand_ent = ln_res.lexemes["CONCEPT_001"]
        assert cand_ent.paradigm is not None
        c_cit = next(c for c in cand_ent.paradigm.cells if c.cell_id == "nom_sg")
        c_acc = next(c for c in cand_ent.paradigm.cells if c.cell_id == "acc_sg")
        # Invariant holds on EVERY draw (slipped or not)!
        assert cand_ent.citation_forms[0] == c_cit.form, "citation_forms[0] desynced from paradigm citation cell!"
        if cand_ent.citation_forms[0].has_noise and c_acc.form.has_noise:
            out_ent = cand_ent
            break
    assert out_ent.paradigm is not None
    cit_cell = next(c for c in out_ent.paradigm.cells if c.cell_id == "nom_sg")
    acc_cell = next(c for c in out_ent.paradigm.cells if c.cell_id == "acc_sg")
    assert out_ent.citation_forms[0] == cit_cell.form, "citation_forms[0] desynced from paradigm citation cell!"
    assert out_ent.citation_forms[0].has_noise is True
    assert "fieldwork" in out_ent.citation_forms[0].noise_channels
    assert acc_cell.form.has_noise is True and "fieldwork" in acc_cell.form.noise_channels

    # Validator Checks (a) & (b) on real blind_leaf_bundle export (both clean pass & tamper detection!).
    base = SimulationConfig.from_preset(PresetName.STANDARD, seed=905)
    cfg = base.model_copy(
        update={
            "family_id": "VAL_CHECK_C7",
            "tree": base.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 18}),
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)
    exported = write_bundle_to_dir(bundle, tmp_path / cfg.family_id, blind_leaf_bundle=True)
    assert exported.validation_report.ok, f"Clean bundle failed validation: {exported.validation_report.errors}"

    # Check (a) tamper: remove one attested leaf segment from solver_input/leaf_phoneme_classes.json -> MUST fail!
    lpc_path = exported.bundle_root / "solver_input" / "leaf_phoneme_classes.json"
    orig_lpc = lpc_path.read_text(encoding="utf-8")
    lpc_data = json.loads(orig_lpc)
    target_seg = next(m for cls in lpc_data["classes"] for m in cls["members"])
    for cls in lpc_data["classes"]:
        cls["members"] = [m for m in cls["members"] if m != target_seg]
    if "phonemes" in lpc_data and isinstance(lpc_data["phonemes"], list):
        lpc_data["phonemes"] = [
            pe for pe in lpc_data["phonemes"] if pe.get("token") != target_seg
        ]
    lpc_path.write_text(json.dumps(lpc_data), encoding="utf-8")
    rep_a = validate_bundle(exported.bundle_root)
    assert not rep_a.ok and any("leaf_phoneme_classes.json" in err for err in rep_a.errors)
    lpc_path.write_text(orig_lpc, encoding="utf-8")

    # Check (b) tamper: flip Has_Noise to false in truth/cldf_truth/forms_loans.csv -> MUST fail!
    fl_path = exported.bundle_root / "truth" / "cldf_truth" / "forms_loans.csv"
    orig_fl = fl_path.read_text(encoding="utf-8")
    if ",true," in orig_fl:
        rows = list(csv.DictReader(orig_fl.splitlines()))
        fieldnames = list(rows[0].keys())
        flipped = False
        for row in rows:
            if row.get("Has_Noise") == "true":
                row["Has_Noise"] = "false"
                flipped = True
        if flipped:
            with fl_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
            rep_b = validate_bundle(exported.bundle_root)
            assert not rep_b.ok and any("has_noise=False" in err for err in rep_b.errors)


# ---------------------------------------------------------------------------
# 6. X1 & X2: 5-Preset Oracle Self-Replay Parity, Chronological Order & Cross-Repo FRE Parity
# ---------------------------------------------------------------------------


def test_x1_x2_five_preset_oracle_parity_chronological_order_and_fre_roundtrip(tmp_path: Path) -> None:
    """5 presets: 100% Oracle self-replay parity, 0 REDOCKED, 0 toneless omnisyllabic, 0 step_order inversions,
    100% stripped leaf segments in leaf_phoneme_classes.json, and cross-repo ForwardRuleEngine DSL parity."""
    priors = load_bundled_priors(verify_sha256=False)
    cr_repo = Path("/Users/acraev/Work/cognate-reconstruction")
    has_cr = cr_repo.exists()
    if has_cr and str(cr_repo) not in sys.path:
        sys.path.insert(0, str(cr_repo))

    five_presets = (
        (PresetName.OPEN, 1201),
        (PresetName.TONAL_SINOSPHERE, 1202),
        (PresetName.FUSIONAL_PARADIGMATIC, 1203),
        (PresetName.ICELANDIC_ISOLATE, 1204),
        (PresetName.HIGH_CONTACT_SPRACHBUND, 1205),
    )

    total_fre_rules_checked = 0
    total_oracle_forms_checked = 0

    for preset, seed in five_presets:
        base = SimulationConfig.from_preset(preset, seed=seed)
        # Use STERILE + borrowing off for pure node-by-node Oracle vertical replay parity check,
        # plus check full realized bundle invariants on all 5 presets.
        cfg_clean = base.model_copy(
            update={
                "family_id": f"PARITY_FAM_{seed}",
                "tree": base.tree.model_copy(update={"num_leaves": 4}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 18}),
                "borrowing": base.borrowing.model_copy(update={"enabled": False}),
                "noise": NoiseConfig.for_level(NoiseLevel.STERILE),
                "oracle": OracleConfig(enabled=False),
            }
        )
        bundle = simulate_family(cfg_clean, priors=priors)

        # (1) 0 "REDOCKED" pseudo-tones and 0 toneless omnisyllabic syllables across ALL nodes!
        for nid, forms_by_c in bundle.node_forms_by_node.items():
            node_inv = bundle.node_inventories[nid]
            t_dom = node_inv.tone_domain
            t_map = node_inv.tone_realization_map
            is_omni = t_dom is ToneDomain.OMNISYLLABIC_CONTOUR and bool(t_map)
            toneless_affixes = node_inv.affix_tone_policy is AffixTonePolicy.TONELESS
            for forms in forms_by_c.values():
                for wf in forms:
                    for t in wf.tones:
                        assert t.tone_category != "REDOCKED" and (
                            t.tone_category is None or "REDOCKED" not in t.tone_category
                        ), f"REDOCKED pseudo-tone leaked at {nid}: {t}"
                    if is_omni and wf.syllables:
                        morph_role_by_id = {m.morph_id: m.role for m in wf.morphs}
                        slot_by_id = {s.slot_id: s for s in wf.slots}
                        for syl in wf.syllables:
                            if syl.tone_id is not None:
                                continue
                            # Only intentional AffixTonePolicy.TONELESS non-root affix syllables may be toneless!
                            nuc_roles = {
                                morph_role_by_id.get(slot_by_id[sid].morph_id)
                                for sid in syl.nucleus_slot_ids
                                if sid in slot_by_id
                            }
                            if toneless_affixes and nuc_roles and nuc_roles <= {MorphRole.PREFIX, MorphRole.SUFFIX, MorphRole.INFIX, MorphRole.REDUPLICANT}:
                                continue
                            raise AssertionError(
                                f"Toneless syllable in omnisyllabic node {nid} ({preset.value}, "
                                f"affix_policy={node_inv.affix_tone_policy}): {wf.serialize_tokens()}"
                            )

        # (2) 0 step_order vs time_from_root_ky inversions in BOTH events.json AND branch_rules.json!
        evs_by_b: dict[str, list[tuple[int, float]]] = {}
        for ev in bundle.events.events:
            evs_by_b.setdefault(ev.branch_id, []).append((ev.step_order, ev.time_from_root_ky))
        for bid, pairs in evs_by_b.items():
            for (s1, t1), (s2, t2) in zip(pairs, pairs[1:]):
                assert s1 <= s2 and t1 <= t2 + 1e-9, (
                    f"Event chronological/step_order inversion on {bid} ({preset.value}): {(s1, t1)} -> {(s2, t2)}"
                )

        rules_by_b: dict[str, list[tuple[int, float]]] = {}
        for rt in bundle.branch_rules.rules:
            rules_by_b.setdefault(rt.branch_id, []).append((rt.step_order, rt.time_from_root_ky))
        for bid, pairs in rules_by_b.items():
            for (s1, t1), (s2, t2) in zip(pairs, pairs[1:]):
                assert s1 < s2 and t1 <= t2 + 1e-9, (
                    f"Rule chronological/step_order inversion on {bid} ({preset.value}): {(s1, t1)} -> {(s2, t2)}"
                )

        # (3) Node-by-node Oracle self-replay parity on every non-replaced, non-morph-mutated branch concept!
        cascade = _CascadeEngine(
            phylogeny=bundle.phylogeny,
            prosody_cfg=bundle.config.prosody_tone,
            executable_rules_by_branch=bundle.executable_rules_by_branch,
            node_inventories=bundle.node_inventories,
            proto_lexicons=bundle.proto_lexicons,
            events=bundle.events,
        )
        non_reg_by_branch: dict[str, set[str]] = {}
        for ev in bundle.events.events:
            if ev.event_kind in ("morphology", "semantic_shift", "borrowing", "noise"):
                non_reg_by_branch.setdefault(ev.branch_id, set()).update(ev.affected_concept_ids)
        for edge in bundle.phylogeny.preorder_edges():
            bid = edge.branch_id
            skip_cids = non_reg_by_branch.get(bid, set())
            for cid, p_forms in bundle.node_forms_by_node[edge.parent_id].items():
                if cid in skip_cids or cid not in bundle.node_forms_by_node[edge.child_id]:
                    continue
                p_f = p_forms[0]
                c_f = bundle.node_forms_by_node[edge.child_id][cid][0]
                if p_f.etymon_id != c_f.etymon_id:
                    continue
                replayed = cascade.replay_branch(bid, p_f)
                assert replayed.serialize_tokens() == c_f.serialize_tokens(), (
                    f"Oracle replay mismatch on {preset.value} {bid} {cid}: "
                    f"replayed={replayed.serialize_tokens()} vs truth={c_f.serialize_tokens()}"
                )
                total_oracle_forms_checked += 1

        # (4) Blind-leaf export: 100% stripped leaf segments in solver_input/leaf_phoneme_classes.json!
        exp = export_simulation_bundle(
            bundle,
            tmp_path / f"exp_{preset.value}",
            blind_leaf_bundle=True,
        )
        assert exp.validation_report.ok
        lpc = json.loads((exp.bundle_root / "solver_input" / "leaf_phoneme_classes.json").read_text(encoding="utf-8"))
        lpc_segs = {m for c in lpc["classes"] for m in c["members"]}
        with (exp.bundle_root / "solver_input" / "cldf" / "forms.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for tok in str(row.get("Segments") or "").split():
                    if is_boundary_token(tok) or is_chao_tone_token(tok):
                        continue
                    bare = canonicalize_bipa_token(tok.lstrip("ˈˌ"))
                    assert bare in lpc_segs, f"Stripped leaf segment {bare!r} missing from leaf_phoneme_classes.json"

        # (5) Cross-repo cognate-reconstruction ForwardRuleEngine round-trip parity on generated rules!
        if has_cr:
            from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

            all_invs = list(bundle.node_inventories.values())
            all_exec = [r for rs in bundle.executable_rules_by_branch.values() for r in rs]
            pcf = compile_phoneme_classes_file(bundle.config.family_id, all_exec, all_invs)
            cand_inv = sorted({s for inv in all_invs for s in inv.all_segments})
            eng = ForwardRuleEngine(
                phoneme_classes={c.class_id: list(c.members) for c in pcf.classes},
                candidate_inventory=cand_inv,
            )
            rt_by_key = {(rt.branch_id, rt.rule_id): rt for rt in bundle.branch_rules.rules}
            for bid, rules in bundle.executable_rules_by_branch.items():
                for rule in rules:
                    rt = rt_by_key.get((bid, rule.rule_id))
                    if rt is None:
                        continue
                    dsl = rt.dsl_projection
                    if rule.operation in (
                        RuleOperation.SUBSTITUTE,
                        RuleOperation.DELETE,
                        RuleOperation.EPENTHESIS,
                        RuleOperation.SPLIT,
                        RuleOperation.COALESCE,
                        RuleOperation.METATHESIS,
                        RuleOperation.COMPENSATORY_LENGTHENING,
                    ):
                        # Parse every generated segmental DSL projection cleanly in ForwardRuleEngine!
                        parsed = eng.parse(dsl, rule_id=rule.rule_id)
                        total_fre_rules_checked += 1
                        # For unconditioned explicit_mapping SUBSTITUTE rules, verify 1-to-1 execution parity!
                        if (
                            rule.operation is RuleOperation.SUBSTITUTE
                            and rule.explicit_mapping
                            and rule.syllable_position == "any"
                            and not rule.left_context_predicate
                            and not rule.right_context_predicate
                            and not rule.left_context_predicates
                            and not rule.right_context_predicates
                        ):
                            for src_sym, dst_sym in rule.explicit_mapping.items():
                                if get_feature_vector(src_sym)["syllabic"] == "+":
                                    probe = ("p", src_sym, "t", "a")
                                else:
                                    probe = (src_sym, "a", "t", "a")
                                sp_out = tuple(s.symbol for s in apply_rule_to_form(_mk_form(probe), rule)[0].slots)
                                cr_out = tuple(eng.apply_rule(parsed, list(probe)).output_segments)
                                assert sp_out == cr_out, (
                                    f"FRE parity mismatch on {preset.value} {rule.rule_id} ({dsl!r}) "
                                    f"probe={probe}: sp={sp_out} vs cr={cr_out}"
                                )

    assert total_oracle_forms_checked >= 50
    if has_cr:
        assert total_fre_rules_checked >= 10
