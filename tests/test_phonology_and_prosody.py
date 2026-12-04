"""Comprehensive tests for syllabification, inventory sampling, 3-stage tonogenesis/REDOCK, 8-family sound changes, `$CLASS_ID` compilation, and 100-branch 8.0 ky deep-evolution homeostasis."""

from __future__ import annotations

import numpy as np
import pytest

from conlang_cognate_generation.phonology import (
    STANDARD_NATURAL_CLASSES,
    ExecutableSoundRule,
    PhonemeInventory,
    RuleOperation,
    SyllabificationGrammar,
    apply_coda_tonogenesis,
    apply_onset_registrogenesis,
    apply_rule_to_form,
    apply_tone_contour_drift,
    compile_phoneme_classes_file,
    compute_functional_load,
    get_feature_vector,
    is_chao_tone_token,
    resolve_floating_tones_on_deletion,
    sample_family_rule_propensities,
    sample_next_sound_rule,
    sample_proto_inventory,
    slot_syllable_map,
    syllabify_word,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas import (
    BoundarySlot,
    EdgeTag,
    Morph,
    MorphemeSliceTruth,
    MorphRole,
    PhonemeClassFile,
    PhonologyConfig,
    PresetName,
    ProsodyToneConfig,
    ProtoFormTruth,
    RuleFamily,
    SegSlot,
    SimulationConfig,
    ToneAuto,
    WordForm,
)

# ---------------------------------------------------------------------------
# Helpers to build compact WordForm fixtures
# ---------------------------------------------------------------------------


def _make_word(
    segments: tuple[str, ...],
    *,
    form_id: str = "F001",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    boundaries: tuple[tuple[int, str], ...] = (),
    tones: tuple[ToneAuto, ...] = (),
    morph_splits: tuple[tuple[int, int, str, MorphRole], ...] | None = None,
) -> WordForm:
    """Build a valid ``WordForm`` from a segment tuple and optional boundary/morph specs."""
    if morph_splits is None:
        morphs = (Morph(morph_id="m_root", etymon_id=etymon_id, role=MorphRole.ROOT),)
        slots = tuple(
            SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="m_root", origin_etymon_id=etymon_id)
            for i, sym in enumerate(segments)
        )
        b_objs = ()
    else:
        morphs = tuple(
            Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=role)
            for _, _, mid, role in morph_splits
        )
        morph_for_idx: dict[int, str] = {}
        for start, end, mid, _ in morph_splits:
            for idx in range(start, end):
                morph_for_idx[idx] = mid
        slots = tuple(
            SegSlot(
                slot_id=f"s{i}",
                symbol=sym,
                morph_id=morph_for_idx[i],
                origin_etymon_id=f"ETY_{morph_for_idx[i]}",
            )
            for i, sym in enumerate(segments)
        )
        b_objs = tuple(
            BoundarySlot(
                boundary_id=f"b{k}",
                symbol=bsym,  # type: ignore[arg-type]
                after_slot_index=after_idx,
                left_morph_id=morph_for_idx[after_idx],
                right_morph_id=morph_for_idx[after_idx + 1],
            )
            for k, (after_idx, bsym) in enumerate(boundaries)
        )

    return WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        slots=slots,
        boundaries=b_objs,
        morphs=morphs,
        tones=tones,
        etymon_id=etymon_id,
    )


def _build_synthetic_lexicon(
    inv: PhonemeInventory,
    rng: np.random.Generator,
    n_words: int = 45,
) -> list[WordForm]:
    """Generate a compact phonotactically varied lexicon from ``inv`` for branch evolution tests."""
    cons = list(inv.consonants)
    vows = list(inv.vowels)
    templates = ("CVCV", "CVC", "CVCCV", "CVCVC", "CV")
    forms: list[WordForm] = []
    for w_idx in range(n_words):
        tmpl = templates[w_idx % len(templates)]
        segs: list[str] = []
        for ch in tmpl:
            if ch == "C":
                segs.append(cons[int(rng.integers(0, len(cons)))])
            else:
                segs.append(vows[int(rng.integers(0, len(vows)))])
        form = _make_word(
            tuple(segs),
            form_id=f"F_{w_idx:03d}",
            concept_id=f"CONCEPT_{w_idx + 1:03d}",
            etymon_id=f"ETY_{w_idx + 1:03d}",
        )
        forms.append(syllabify_word(form))
    return forms


# ---------------------------------------------------------------------------
# 1. Deterministic Syllabification (`B1` Heterosyllabic `-` + `+` Fusion)
# ---------------------------------------------------------------------------


def test_heterosyllabic_affix_resyllabification_and_compound_fusion_feeds_lenition() -> None:
    # `k a t - a` -> syllables `[k a] [t - a]` (t becomes onset of syllable 1 across `-`!)
    affixed = _make_word(
        ("k", "a", "t", "a"),
        boundaries=((2, "-"),),
        morph_splits=((0, 3, "m_root", MorphRole.ROOT), (3, 4, "m_sfx", MorphRole.SUFFIX)),
    )
    syl_affixed = syllabify_word(affixed, stress_system="penultimate")
    assert len(syl_affixed.syllables) == 2
    assert syl_affixed.syllables[0].onset_slot_ids == ("s0",)
    assert syl_affixed.syllables[0].nucleus_slot_ids == ("s1",)
    assert syl_affixed.syllables[0].coda_slot_ids == ()
    assert syl_affixed.syllables[1].onset_slot_ids == ("s2",)
    assert syl_affixed.syllables[1].nucleus_slot_ids == ("s3",)
    assert syl_affixed.syllables[0].stressed is True
    assert syl_affixed.syllables[1].stressed is False

    # Intervocalic lenition rule: voiceless stops voice in V_V
    lenition_rule = ExecutableSoundRule(
        rule_id="R_LEN_IV",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        feature_delta={"voice": "+"},
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
        syllable_position="intervocalic",
    )

    # Across transparent `-`, `t` IS intervocalic (`a _ a`) -> `k a d - a`!
    len_affixed, edges_aff, changed_aff = apply_rule_to_form(
        syl_affixed,
        lenition_rule,
        grammar=SyllabificationGrammar(),
        prosody_cfg=ProsodyToneConfig(),
        tone_map={},
    )
    assert changed_aff is True
    assert len_affixed.serialize_tokens() == ("k", "a", "d", "-", "a")
    assert [e.tag for e in edges_aff] == [EdgeTag.SUB]

    # Across opaque `+` compound boundary (`k a t + a`), `t` stays coda of prosodic word 1!
    compound = _make_word(
        ("k", "a", "t", "a"),
        boundaries=((2, "+"),),
        morph_splits=((0, 3, "m_stem1", MorphRole.ROOT), (3, 4, "m_stem2", MorphRole.COMPOUND_STEM)),
    )
    syl_compound = syllabify_word(compound, stress_system="penultimate")
    assert len(syl_compound.syllables) == 2
    assert syl_compound.syllables[0].coda_slot_ids == ("s2",)
    assert syl_compound.syllables[0].heavy is True
    assert syl_compound.syllables[1].onset_slot_ids == ()
    # Both prosodic words receive primary stress independently across unfused `+`.
    assert syl_compound.syllables[0].stressed is True
    assert syl_compound.syllables[1].stressed is True

    # Intervocalic lenition MUST NOT cross unfused `+`!
    unfused_out, unfused_edges, unfused_changed = apply_rule_to_form(
        syl_compound,
        lenition_rule,
        grammar=SyllabificationGrammar(),
        prosody_cfg=ProsodyToneConfig(),
        tone_map={},
    )
    assert unfused_changed is False
    assert unfused_edges == ()
    assert unfused_out.serialize_tokens() == ("k", "a", "t", "+", "a")

    # Once `+` is fused (boundary removed), resyllabification moves `t` into onset AND feeds lenition!
    fused = syl_compound.model_copy(update={"boundaries": ()})
    syl_fused = syllabify_word(fused, stress_system="penultimate")
    assert syl_fused.syllables[0].coda_slot_ids == ()
    assert syl_fused.syllables[1].onset_slot_ids == ("s2",)
    fused_len, fused_edges, fused_changed = apply_rule_to_form(
        syl_fused,
        lenition_rule,
        grammar=SyllabificationGrammar(),
        prosody_cfg=ProsodyToneConfig(),
        tone_map={},
    )
    assert fused_changed is True
    assert fused_len.serialize_tokens() == ("k", "a", "d", "a")
    assert [e.tag for e in fused_edges] == [EdgeTag.SUB]
    # Morpheme ownership on slots stays preserved cleanly even after boundary fusion!
    assert fused_len.compute_morpheme_slices() == (
        ("m_stem1", 1, 3, ("k", "a", "d")),
        ("m_stem2", 4, 4, ("a",)),
    )


def test_syllabification_medials_weight_stress_and_tone_linking() -> None:
    # k w aː . p a n with docked tones on s2 (aː) and s4 (a)
    form = _make_word(
        ("k", "w", "aː", "p", "a", "n"),
        tones=(
            ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s2", surface_chao="⁵⁵", tone_category="A1"),
            ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s4", surface_chao="²¹", tone_category="A2"),
        ),
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=2, allow_medial_glide=True)
    res_init = syllabify_word(form, grammar=gram, stress_system="initial")
    assert len(res_init.syllables) == 2
    assert res_init.syllables[0].onset_slot_ids == ("s0",)
    assert res_init.syllables[0].medial_slot_ids == ("s1",)
    assert res_init.syllables[0].nucleus_slot_ids == ("s2",)
    assert res_init.syllables[0].heavy is True  # +long vowel
    assert res_init.syllables[0].tone_id == "t0"
    assert res_init.syllables[0].stressed is True
    assert res_init.syllables[1].coda_slot_ids == ("s5",)
    assert res_init.syllables[1].heavy is True  # coda consonant
    assert res_init.syllables[1].tone_id == "t1"
    assert res_init.syllables[1].stressed is False

    # Test final, none, and weight-sensitive stress on 3-syllable words (light vs heavy penult)
    light_penult = syllabify_word(_make_word(("p", "a", "t", "a", "k", "a")), stress_system="weight_sensitive")
    assert [s.stressed for s in light_penult.syllables] == [True, False, False]  # antepenult
    heavy_penult = syllabify_word(_make_word(("p", "a", "t", "a", "n", "k", "a")), stress_system="weight_sensitive")
    assert [s.stressed for s in heavy_penult.syllables] == [False, True, False]  # heavy penult
    none_stress = syllabify_word(_make_word(("p", "a", "t", "a")), stress_system="none")
    assert [s.stressed for s in none_stress.syllables] == [False, False]
    final_stress = syllabify_word(_make_word(("p", "a", "t", "a")), stress_system="final")
    assert [s.stressed for s in final_stress.syllables] == [False, True]
    smap = slot_syllable_map(res_init)
    assert smap["s1"][1] == "medial"
    assert smap["s2"][1] == "nucleus"
    assert smap["s5"][1] == "coda"


# ---------------------------------------------------------------------------
# 2. Proto-Inventory Sampler & Wedel Functional Load
# ---------------------------------------------------------------------------


def test_sample_proto_inventory_bounds_priors_and_tonal_configs() -> None:
    priors = load_bundled_priors()

    # Standard preset across 20 seeds strictly respects bounds and determinism
    for seed in range(20):
        cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=seed)
        inv_a = sample_proto_inventory(cfg, priors, SeedHierarchy(seed).generator("phonology"))
        inv_b = sample_proto_inventory(cfg, priors, SeedHierarchy(seed).generator("phonology"))
        assert inv_a == inv_b
        assert cfg.phonology.consonant_inventory_min <= len(inv_a.consonants) <= cfg.phonology.consonant_inventory_max
        assert cfg.phonology.vowel_inventory_min <= len(inv_a.vowels) <= cfg.phonology.vowel_inventory_max
        assert inv_a.is_tonal is False

    # Tonal Sinosphere preset (high tonogenesis_probability=0.85) guarantees laryngeal codas ʔ, h
    sino_cfg = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=7)
    sino_inv = sample_proto_inventory(sino_cfg, priors, SeedHierarchy(7).generator("phonology"))
    assert "ʔ" in sino_inv.consonant_set
    assert "h" in sino_inv.consonant_set
    assert sino_inv.has_laryngeal_codas is True

    # Initial tonal system initializes exact count of distinct Chao realizations
    init_tonal_cfg = SimulationConfig(
        seed=99,
        prosody_tone=ProsodyToneConfig(initial_tonal=True, initial_tone_count=4),
    )
    tonal_inv = sample_proto_inventory(init_tonal_cfg, priors, SeedHierarchy(99).generator("phonology"))
    assert tonal_inv.is_tonal is True
    assert len(tonal_inv.tone_categories) == 4
    assert len(tonal_inv.tone_realization_map) == 4
    assert len(set(tonal_inv.tone_realization_map.values())) == 4
    assert all(is_chao_tone_token(v) for v in tonal_inv.tone_realization_map.values())


def test_wedel_functional_load_minimal_pairs_vs_complementary_distribution() -> None:
    # High minimal-pair load between p and b; complementary distribution between s (initial) and z (final)
    lexicon = [
        _make_word(("p", "a"), form_id="W1"),
        _make_word(("b", "a"), form_id="W2"),
        _make_word(("p", "i"), form_id="W3"),
        _make_word(("b", "i"), form_id="W4"),
        _make_word(("p", "u"), form_id="W5"),
        _make_word(("b", "u"), form_id="W6"),
        _make_word(("s", "a", "k"), form_id="W7"),
        _make_word(("k", "a", "z"), form_id="W8"),
    ]
    fl_pb = compute_functional_load(("p", "b"), lexicon)
    fl_bp = compute_functional_load(("b", "p"), lexicon)
    fl_sz = compute_functional_load(("s", "z"), lexicon)
    fl_absent = compute_functional_load(("q", "χ"), lexicon)

    assert fl_pb == pytest.approx(fl_bp)
    assert 0.8 <= fl_pb <= 1.0
    assert fl_sz == 0.0
    assert fl_absent == 0.0
    assert fl_pb > fl_sz


# ---------------------------------------------------------------------------
# 3. 3-Stage Tonogenesis, Registrogenesis, Contour Drift & Goldsmith REDOCK
# ---------------------------------------------------------------------------


def test_three_stage_tonogenesis_registrogenesis_drift_and_slices() -> None:
    priors = load_bundled_priors()
    prosody_cfg = ProsodyToneConfig(
        initial_tonal=False,
        tonogenesis_probability=0.85,
        registrogenesis_probability=0.65,
        max_targets_per_tbu=3,
        float_dock_direction="left",
        stress_system="none",
    )
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "ʔ", "h", "l"),
        vowels=("a", "i", "u", "e", "o"),
    )

    # 4 canonical syllable classes: smooth (pa), -ʔ (taʔ), -h (kah), checked (bak), plus disyllabic bimodal (ba.taʔ)
    forms = [
        _make_word(("p", "a"), form_id="F1", concept_id="CONCEPT_001"),
        _make_word(("t", "a", "ʔ"), form_id="F2", concept_id="CONCEPT_002"),
        _make_word(("k", "a", "h"), form_id="F3", concept_id="CONCEPT_003"),
        _make_word(("b", "a", "k"), form_id="F4", concept_id="CONCEPT_004"),
        _make_word(
            ("b", "a", "t", "a", "ʔ"),
            form_id="F5",
            concept_id="CONCEPT_005",
            boundaries=((1, "-"),),
            morph_splits=((0, 2, "m_root", MorphRole.ROOT), (2, 5, "m_sfx", MorphRole.SUFFIX)),
        ),
    ]

    rng = SeedHierarchy(2026).generator("prosody")

    # Stage 1: Coda-driven Haudricourt tonogenesis
    res1 = apply_coda_tonogenesis(forms, inv, prosody_cfg, priors=priors, rng=rng)
    assert res1.inventory.is_tonal is True
    assert {"A", "B", "C", "D"} <= set(res1.inventory.tone_categories)
    # Patch P3.4: EVERY syllable of EVERY word now carries an explicit ToneAuto!
    for f in res1.forms:
        assert len(f.syllables) == len(f.tones)
        for syl in f.syllables:
            assert syl.tone_id is not None
    # Verify category assignment & coda deletion:
    assert res1.forms[0].tones[0].tone_category == "A"
    assert res1.forms[0].tones[0].surface_chao == "³³"
    assert res1.forms[1].tones[0].tone_category == "B"
    assert "ʔ" not in [s.symbol for s in res1.forms[1].slots]
    assert res1.forms[2].tones[0].tone_category == "C"
    assert "h" not in [s.symbol for s in res1.forms[2].slots]
    assert res1.forms[3].tones[0].tone_category == "D"
    assert res1.forms[3].slots[-1].symbol == "k"  # checked stop retained
    # Verify both TRANSPHON and DEL edges emitted for lost ʔ/h codas
    tags1 = {e.tag for e in res1.edges}
    assert EdgeTag.TRANSPHON in tags1
    assert EdgeTag.DEL in tags1

    # Verify tone-inclusive compute_morpheme_slices() validates inside ProtoFormTruth!
    f5_stage1 = res1.forms[4]
    toks5 = f5_stage1.serialize_tokens()
    slices5 = f5_stage1.compute_morpheme_slices()
    assert any(is_chao_tone_token(tok) for tok in toks5)
    pft = ProtoFormTruth(
        form_id="PF_F5",
        node_id="N01",
        concept_id="CONCEPT_005",
        tokens=toks5,
        morpheme_slices=tuple(
            MorphemeSliceTruth(
                morph_id=mid,
                etymon_id=f"ETY_{mid}",
                role=MorphRole.ROOT if mid == "m_root" else MorphRole.SUFFIX,
                start_index=start,
                end_index=end,
                tokens=sl_toks,
            )
            for mid, start, end, sl_toks in slices5
        ),
        etymon_id="ETY_005",
    )
    assert len(pft.morpheme_slices) == 2

    # Stage 2: Onset voicing neutralization & Gedney register split (A->A1/A2, B->B1/B2, C->C1/C2, D->D1/D2)
    res2 = apply_onset_registrogenesis(res1.forms, res1.inventory, prosody_cfg, priors=priors, rng=rng)
    assert res2.inventory.is_tonal is True
    assert {"A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"} <= set(res2.inventory.tone_categories)
    # `pa` (voiceless onset) -> A1; `bak` (voiced onset) -> `pak` with D2!
    assert res2.forms[0].tones[0].tone_category == "A1"
    assert res2.forms[3].slots[0].symbol == "p"
    assert res2.forms[3].tones[0].tone_category == "D2"
    # `ba-ta` -> `pa-ta` with A2 on first syllable and B1 on second syllable!
    assert res2.forms[4].slots[0].symbol == "p"
    assert res2.forms[4].tones[0].tone_category == "A2"
    assert res2.forms[4].tones[1].tone_category == "B1"
    tags2 = {e.tag for e in res2.edges}
    assert EdgeTag.TRANSPHON in tags2
    assert EdgeTag.SUB in tags2

    # Stage 3a: Contour drift / flip-flop preserves tone_category count while mutating surface_chao
    res3_drift = apply_tone_contour_drift(
        res2.forms,
        res2.inventory,
        prosody_cfg,
        priors=priors,
        rng=rng,
        merge_probability=0.0,
    )
    assert res3_drift.stage == "contour_drift"
    assert set(res3_drift.inventory.tone_categories) == set(res2.inventory.tone_categories)
    assert res3_drift.inventory.tone_realization_map != res2.inventory.tone_realization_map

    # Stage 3b: Tone-box merger shrinks tone_categories by 1
    res3_merge = apply_tone_contour_drift(
        res3_drift.forms,
        res3_drift.inventory,
        prosody_cfg,
        priors=priors,
        rng=rng,
        merge_probability=1.0,
    )
    assert res3_merge.stage == "tone_merger"
    assert len(res3_merge.inventory.tone_categories) == len(res3_drift.inventory.tone_categories) - 1


def test_goldsmith_redock_left_right_and_cap() -> None:
    # Trisyllabic tonal word: p a (H) t i (L) k u (H) -> delete final u (s5) docking left onto s3 (L+H -> LH)
    form = syllabify_word(
        _make_word(
            ("p", "a", "t", "i", "k", "u"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="H"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="¹¹", tone_category="L"),
                ToneAuto(tone_id="t2", targets=("H",), docked_nucleus_slot_id="s5", surface_chao="⁵⁵", tone_category="H"),
            ),
        ),
        stress_system="initial",
    )

    # Delete final unstressed vowel `u` -> floating H redocks LEFT onto `i` (L + H = ('L', 'H') -> ¹⁵)!
    del_u = ExecutableSoundRule(
        rule_id="R_APOCOPE_U",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "high": "+", "back": "+", "round": "+"},
        target_symbols=("u",),
        syllable_position="word_final",
    )
    cfg_left = ProsodyToneConfig(float_dock_direction="left", max_targets_per_tbu=2, stress_system="initial")
    out_left, edges_left, changed_left = apply_rule_to_form(
        form, del_u, prosody_cfg=cfg_left, tone_map={"LH": "¹⁵"}
    )
    assert changed_left is True
    assert [s.symbol for s in out_left.slots] == ["p", "a", "t", "i", "k"]
    assert EdgeTag.DEL in {e.tag for e in edges_left}
    assert EdgeTag.REDOCK in {e.tag for e in edges_left}
    t_by_slot = {t.docked_nucleus_slot_id: t for t in out_left.tones}
    assert t_by_slot["s3"].targets == ("L", "H")
    assert t_by_slot["s3"].surface_chao == "¹⁵"

    # Direct test of right docking + max_targets_per_tbu=2 cap when 3 targets merge (H + L + H -> (H, H) or (H, L))
    cfg_right_cap2 = ProsodyToneConfig(float_dock_direction="right", max_targets_per_tbu=2)
    surviving = tuple(s for s in form.slots if s.slot_id != "s1")
    redocked, redock_edges = resolve_floating_tones_on_deletion(
        slots_before=form.slots,
        surviving_slots=surviving,
        deleted_slot_ids={"s1"},
        existing_tones=(
            ToneAuto(tone_id="t0", targets=("H", "M"), docked_nucleus_slot_id="s1", surface_chao="⁵³"),
            ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="¹¹"),
            ToneAuto(tone_id="t2", targets=("H",), docked_nucleus_slot_id="s5", surface_chao="⁵⁵"),
        ),
        prosody_cfg=cfg_right_cap2,
    )
    assert len(redock_edges) == 1
    assert redock_edges[0].tag is EdgeTag.REDOCK
    t_right = {t.docked_nucleus_slot_id: t for t in redocked}
    # Floating ('H', 'M') from left + host ('L',) -> ('H', 'M', 'L') capped to 2 -> ('H', 'L')!
    assert t_right["s3"].targets == ("H", "L")
    assert len(t_right["s3"].targets) <= 2


# ---------------------------------------------------------------------------
# 4. All 8 Rule Families, All DerivationEdge Tags & Counterfactual Replay
# ---------------------------------------------------------------------------


def test_all_eight_rule_families_and_all_derivation_edge_tags() -> None:
    seen_families: set[RuleFamily] = set()
    seen_tags: set[EdgeTag] = set()
    p_cfg = ProsodyToneConfig(stress_system="initial")

    # 1. LENITION (SUB): intervocalic p > b
    r_len = ExecutableSoundRule(
        rule_id="R1",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        feature_delta={"voice": "+"},
        syllable_position="intervocalic",
    )
    f_len, e_len, ch = apply_rule_to_form(_make_word(("a", "p", "a")), r_len, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_len.slots] == ["a", "b", "a"]
    seen_families.add(r_len.rule_family)
    seen_tags.update(e.tag for e in e_len)

    # 2. FORTITION (INS): word-initial prothesis Ø > ʔ / # _ V
    r_fort = ExecutableSoundRule(
        rule_id="R2",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "+"},
        syllable_position="word_initial",
        insert_symbol="ʔ",
        insert_side="before",
    )
    f_fort, e_fort, ch = apply_rule_to_form(_make_word(("a", "t", "a")), r_fort, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_fort.slots] == ["ʔ", "a", "t", "a"]
    seen_families.add(r_fort.rule_family)
    seen_tags.update(e.tag for e in e_fort)

    # 3. PALATALIZATION (COAL across `-` boundary assigning root morph cleanly!)
    r_pal = ExecutableSoundRule(
        rule_id="R3",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "-", "coronal": "+", "anterior": "+"},
        feature_delta={"high": "+", "back": "-"},
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"},
        second_target_symbols=("j",),
    )
    # `k a t - j a` -> `k a tʲ a` with `tʲ` assigned to root morph `m_root` and slices strictly disjoint!
    w_coal = _make_word(
        ("k", "a", "t", "j", "a"),
        boundaries=((2, "-"),),
        morph_splits=((0, 3, "m_root", MorphRole.ROOT), (3, 5, "m_sfx", MorphRole.SUFFIX)),
    )
    f_pal, e_pal, ch = apply_rule_to_form(w_coal, r_pal, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_pal.slots] == ["k", "a", "tʲ", "a"]
    assert f_pal.slots[2].morph_id == "m_root"
    assert f_pal.compute_morpheme_slices() == (
        ("m_root", 1, 3, ("k", "a", "tʲ")),
        ("m_sfx", 4, 4, ("a",)),
    )
    seen_families.add(r_pal.rule_family)
    seen_tags.update(e.tag for e in e_pal)

    # 4. ASSIMILATION (VOWEL_HARMONY + METATHESIS)
    r_harm = ExecutableSoundRule(
        rule_id="R4a",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+"},
        harmony_feature="back",
        harmony_direction="progressive",
    )
    # Front `i` harmonizes following back `u` -> `y`
    f_harm, e_harm, ch = apply_rule_to_form(_make_word(("p", "i", "t", "u")), r_harm, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_harm.slots] == ["p", "i", "t", "y"]
    seen_families.add(r_harm.rule_family)
    seen_tags.update(e.tag for e in e_harm)

    r_meta = ExecutableSoundRule(
        rule_id="R4b",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["STOP"]),
        second_target_predicate=dict(STANDARD_NATURAL_CLASSES["LIQUID"]),
    )
    f_meta, e_meta, ch = apply_rule_to_form(_make_word(("p", "r", "a")), r_meta, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_meta.slots] == ["r", "p", "a"]
    seen_tags.update(e.tag for e in e_meta)

    # 5. VOWEL_SHIFT (SPLIT / diphthongization): eː > i e
    r_vshift = ExecutableSoundRule(
        rule_id="R5",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SPLIT,
        target_predicate={"syllabic": "+", "long": "+", "back": "-"},
        split_outputs=("i", "e"),
    )
    f_vs, e_vs, ch = apply_rule_to_form(_make_word(("p", "eː", "t")), r_vshift, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_vs.slots] == ["p", "i", "e", "t"]
    seen_families.add(r_vshift.rule_family)
    seen_tags.update(e.tag for e in e_vs)

    # 6. DELETION_EPENTHESIS (COMPENSATORY_LENGTHENING: a s > aː Ø emitting COMP_LEN + DEL)
    r_cl = ExecutableSoundRule(
        rule_id="R6",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COMPENSATORY_LENGTHENING,
        target_predicate={"syllabic": "+", "long": "-"},
        feature_delta={"long": "+"},
        second_target_predicate={"syllabic": "-", "coronal": "+", "continuant": "+", "strident": "+"},
        second_target_symbols=("s",),
        syllable_position="coda",
    )
    f_cl, e_cl, ch = apply_rule_to_form(_make_word(("p", "a", "s", "t", "a")), r_cl, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_cl.slots] == ["p", "aː", "t", "a"]
    seen_families.add(r_cl.rule_family)
    seen_tags.update(e.tag for e in e_cl)

    # 7. MERGER_SPLIT (SUB) + lexical diffusion exception skip
    r_ms = ExecutableSoundRule(
        rule_id="R7",
        rule_family=RuleFamily.MERGER_SPLIT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+", "high": "-", "back": "+"},
        feature_delta={"high": "+"},
    )
    # Open-Inventory Counterfactual Replay test: apply feature rule to arbitrary BIPA `q` -> `k`, `ɢ` -> `g`!
    f_ms, e_ms, ch = apply_rule_to_form(_make_word(("q", "a", "ɢ", "a")), r_ms, prosody_cfg=p_cfg)
    assert ch and [s.symbol for s in f_ms.slots] == ["k", "a", "g", "a"]
    seen_families.add(r_ms.rule_family)
    seen_tags.update(e.tag for e in e_ms)

    # Verify skip_exception=True skips rule cleanly
    f_skip, e_skip, ch_skip = apply_rule_to_form(
        _make_word(("q", "a")), r_ms, prosody_cfg=p_cfg, skip_exception=True
    )
    assert ch_skip is False and e_skip == () and [s.symbol for s in f_skip.slots] == ["q", "a"]

    # 8. PROSODY_TONOGENESIS (TRANSPHON + DEL) + REDOCK
    r_tono = ExecutableSoundRule(
        rule_id="R8",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="coda",
    )
    f_tono, e_tono, ch = apply_rule_to_form(_make_word(("p", "a", "ʔ", "t", "i")), r_tono, prosody_cfg=p_cfg)
    assert ch and len(f_tono.tones) == 2
    seen_families.add(r_tono.rule_family)
    seen_tags.update(e.tag for e in e_tono)

    # Delete final toned vowel `i` to trigger REDOCK
    r_del_i = ExecutableSoundRule(
        rule_id="R8_del",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "high": "+", "back": "-"},
        syllable_position="word_final",
    )
    _, e_redock, ch_rd = apply_rule_to_form(f_tono, r_del_i, prosody_cfg=p_cfg)
    assert ch_rd
    seen_tags.update(e.tag for e in e_redock)

    assert seen_families == set(RuleFamily)
    assert {
        EdgeTag.SUB,
        EdgeTag.DEL,
        EdgeTag.INS,
        EdgeTag.COAL,
        EdgeTag.SPLIT,
        EdgeTag.META,
        EdgeTag.COMP_LEN,
        EdgeTag.TRANSPHON,
        EdgeTag.REDOCK,
    } <= seen_tags


# ---------------------------------------------------------------------------
# 5. `$CLASS_ID` Compilation (`B8` Family-Wide Unscoped Union) & Push-Chains
# ---------------------------------------------------------------------------


def test_phoneme_class_file_compilation_and_dsl_hygiene() -> None:
    inv_root = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "ʔ", "h", "l"),
        vowels=("a", "i", "u", "e", "o"),
    )
    inv_daughter = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "ʃ", "l"),
        vowels=("a", "i", "u", "e", "o", "aː", "y"),
        is_tonal=True,
        tone_categories=("A1", "A2"),
        tone_realization_map={"A1": "⁵⁵", "A2": "²¹"},
    )
    rules = [
        ExecutableSoundRule(
            rule_id="R01",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
            feature_delta={"voice": "+"},
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
        ),
        ExecutableSoundRule(
            rule_id="R02",
            rule_family=RuleFamily.PALATALIZATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "strident": "+", "continuant": "+", "voice": "-"},
            feature_delta={"anterior": "-", "distributed": "+"},
            right_context_predicate={"syllabic": "+", "back": "-"},
            target_symbols=("s",),
            explicit_mapping={"s": "ʃ"},
        ),
        ExecutableSoundRule(
            rule_id="R03",
            rule_family=RuleFamily.PROSODY_TONOGENESIS,
            operation=RuleOperation.TONOGENESIS_CODA,
            target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
            syllable_position="coda",
        ),
        ExecutableSoundRule(
            rule_id="R04",
            rule_family=RuleFamily.PROSODY_TONOGENESIS,
            operation=RuleOperation.REGISTROGENESIS_ONSET,
            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"]),
            feature_delta={"voice": "-"},
            syllable_position="onset",
        ),
    ]

    truth_rules = [
        to_chronological_rule_truth(
            r,
            branch_id="N00->L01",
            step_order=idx,
            time_from_root_ky=0.5 * (idx + 1),
            affected_form_count=5,
            inventory_segments=inv_root.all_segments,
        )
        for idx, r in enumerate(rules)
    ]

    for tr in truth_rules:
        assert "!" not in tr.dsl_projection
        for cid in tr.referenced_class_ids:
            assert "__" not in cid
            assert not cid.startswith("$")

    pc_file = compile_phoneme_classes_file(
        family_id="SYNTH_TEST_FAM",
        rules=truth_rules,
        inventories=[inv_root, inv_daughter],
    )
    assert isinstance(pc_file, PhonemeClassFile)
    # Round-trip Pydantic JSON validation
    assert PhonemeClassFile.model_validate_json(pc_file.model_dump_json()) == pc_file

    # B8 invariant: strictly ONE unscoped (scope_node_ids == ()) definition per class_id
    class_ids = [c.class_id for c in pc_file.classes]
    assert len(class_ids) == len(set(class_ids))
    for defn in pc_file.classes:
        assert defn.scope_node_ids == ()
        assert "__" not in defn.class_id
        assert len(defn.members) >= 1
        assert all(not is_chao_tone_token(m) for m in defn.members)

    # Every $CLASS_ID referenced by any rule is defined in PhonemeClassFile!
    defined_set = set(class_ids)
    for tr in truth_rules:
        for ref in tr.referenced_class_ids:
            assert ref in defined_set

    # Verify family-wide union includes both root and daughter segments (e.g. `b, d, g` in STOP / VOICED_STOP)
    by_id = {c.class_id: c for c in pc_file.classes}
    assert {"p", "t", "k", "b", "d", "g"} <= set(by_id["STOP"].members)
    assert {"a", "i", "u", "e", "o", "aː", "y"} <= set(by_id["VOWEL"].members)


def test_martinet_push_chain_emits_escape_rule_before_incoming_rule() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig(
        seed=123,
        phonology=PhonologyConfig(chain_shift_probability=1.0),
    )
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "f", "v", "l", "r", "j", "w"),
        vowels=("i", "e", "a", "o", "u"),
    )
    rng = SeedHierarchy(123).generator("sound_change")
    forms = _build_synthetic_lexicon(inv, rng, n_words=35)
    props = sample_family_rule_propensities(cfg, priors, rng)
    assert sum(props.values()) == pytest.approx(1.0)
    assert set(props.keys()) == set(RuleFamily)

    saw_push_chain = False
    for step in range(25):
        rules = sample_next_sound_rule(
            inv,
            forms,
            props,
            cfg,
            priors,
            rng,
            rule_index=step,
            branch_id="N0->N1",
        )
        if len(rules) == 2:
            escape_rule, incoming_rule = rules
            assert len(incoming_rule.explicit_mapping) == 1
            assert len(escape_rule.explicit_mapping) == 1
            _, incoming_dst = next(iter(incoming_rule.explicit_mapping.items()))
            escape_src, escape_dst = next(iter(escape_rule.explicit_mapping.items()))
            # Martinet push-chain order: Y -> Z MUST precede X -> Y!
            assert escape_src == incoming_dst
            assert escape_dst != escape_src
            saw_push_chain = True
            break

    assert saw_push_chain, "Expected at least one Martinet push-chain pair with chain_shift_probability=1.0"


# ---------------------------------------------------------------------------
# 6. 100-Branch Deep-Evolution Homeostasis Property Test (8.0 ky -> 0% Collapse)
# ---------------------------------------------------------------------------


def test_100_branch_deep_evolution_8ky_zero_inventory_collapse() -> None:
    """Property test: evolve 100 independent branches over 8.0 ky (24 steps/branch) with 0% collapse."""
    priors = load_bundled_priors()
    cfg = SimulationConfig(
        seed=20260401,
        phonology=PhonologyConfig(
            consonant_inventory_min=14,
            consonant_inventory_max=26,
            vowel_inventory_min=5,
            vowel_inventory_max=9,
            rule_rate_per_ky=3.0,
            homeostasis_min_consonants=10,
            homeostasis_min_vowels=3,
            homeostasis_max_inventory=65,
            chain_shift_probability=0.22,
        ),
        prosody_tone=ProsodyToneConfig(
            tonogenesis_probability=0.35,
            registrogenesis_probability=0.25,
            stress_system="penultimate",
        ),
    )
    gram = SyllabificationGrammar()
    min_c = cfg.phonology.homeostasis_min_consonants
    min_v = cfg.phonology.homeostasis_min_vowels
    depth_ky = 8.0
    steps_per_branch = int(round(depth_ky * cfg.phonology.rule_rate_per_ky))  # 24 steps = 8.0 ky

    hier = SeedHierarchy(cfg.seed)
    root_inv = sample_proto_inventory(cfg, priors, hier.generator("phonology", subkey="root_inv"))
    root_forms = _build_synthetic_lexicon(
        root_inv,
        hier.generator("proto_lexicon", subkey="root_lex"),
        n_words=32,
    )
    # Ensure root inventory is well-attested in root forms (or compute from live forms + unattested)
    root_live_c = {s.symbol for f in root_forms for s in f.slots if get_feature_vector(s.symbol)["syllabic"] == "-"}
    root_live_v = {s.symbol for f in root_forms for s in f.slots if get_feature_vector(s.symbol)["syllabic"] == "+"}
    assert len(root_live_c) >= min_c
    assert len(root_live_v) >= min_v

    collapses = 0
    total_rules_applied = 0

    for b_idx in range(100):
        branch_id = f"B{b_idx:03d}"
        b_rng = hier.branch_generator("sound_change", branch_id)
        fam_props = sample_family_rule_propensities(cfg, priors, b_rng)

        cur_inv = root_inv
        cur_forms = list(root_forms)
        prev_fam: RuleFamily | None = None

        for step in range(steps_per_branch):
            sampled_rules = sample_next_sound_rule(
                cur_inv,
                cur_forms,
                fam_props,
                cfg,
                priors,
                b_rng,
                prev_rule_family=prev_fam,
                rule_index=step,
                branch_id=branch_id,
                grammar=gram,
            )
            for rule in sampled_rules:
                tmap = cur_inv.copy_tone_map()
                next_forms: list[WordForm] = []
                for form in cur_forms:
                    updated_form, _, _ = apply_rule_to_form(
                        form,
                        rule,
                        grammar=gram,
                        prosody_cfg=cfg.prosody_tone,
                        tone_map=tmap,
                        branch_id=branch_id,
                    )
                    next_forms.append(updated_form)
                cur_forms = next_forms
                prev_fam = rule.rule_family
                total_rules_applied += 1

                # Recompute live inventory while keeping tone state synced.
                live_inv = PhonemeInventory.from_forms(
                    cur_forms,
                    is_tonal=cur_inv.is_tonal or rule.operation in (
                        RuleOperation.TONOGENESIS_CODA,
                        RuleOperation.REGISTROGENESIS_ONSET,
                    ),
                    tone_realization_map=cur_inv.tone_realization_map,
                )
                cur_inv = live_inv

        # Assert zero collapse & strict structural validity at 8.0 ky leaf!
        if len(cur_inv.consonants) < min_c or len(cur_inv.vowels) < min_v:
            collapses += 1
        assert len(cur_inv.consonants) >= min_c, f"{branch_id} collapsed consonants: {len(cur_inv.consonants)} < {min_c}"
        assert len(cur_inv.vowels) >= min_v, f"{branch_id} collapsed vowels: {len(cur_inv.vowels)} < {min_v}"
        for form in cur_forms:
            assert len(form.slots) >= 1
            assert any(get_feature_vector(s.symbol)["syllabic"] == "+" for s in form.slots)
            assert len(form.syllables) >= 1
            assert len(form.compute_morpheme_slices()) >= 1

    assert collapses == 0
    assert total_rules_applied >= 100 * steps_per_branch


# ---------------------------------------------------------------------------
# 7. Audit Remediation Regressions (B12, B13, S6-S11, Minor Fixes)
# ---------------------------------------------------------------------------


def test_b12_max_targets_per_tbu_1_inventory_and_three_stage_prosody() -> None:
    from conlang_cognate_generation.phonology import (
        build_stage1_tone_map,
        build_stage2_tone_map,
        realize_tone_autosegment,
    )

    priors = load_bundled_priors()
    valid_single_digits = {"⁵", "⁴", "³", "²", "¹"}

    # 1. sample_proto_inventory with initial_tonal=True + max_targets_per_tbu=1 must never crash.
    for k in (2, 3, 4, 5):
        cfg = SimulationConfig(
            seed=100 + k,
            prosody_tone=ProsodyToneConfig(
                initial_tonal=True,
                initial_tone_count=k,
                max_targets_per_tbu=1,
            ),
        )
        inv = sample_proto_inventory(cfg, priors, SeedHierarchy(100 + k).generator("phonology"))
        assert inv.is_tonal is True
        assert len(inv.tone_categories) == k
        vals = list(inv.tone_realization_map.values())
        assert len(vals) == k
        assert len(set(vals)) == k
        assert all(len(v) == 1 and v in valid_single_digits for v in vals)

    # 2. Stage-1 tone map with priors+rng and max_targets_per_tbu=1 produces 4 distinct 1-digit tones.
    p_cfg = ProsodyToneConfig(max_targets_per_tbu=1, stress_system="none")
    rng = SeedHierarchy(777).generator("prosody")
    s1_map = build_stage1_tone_map(p_cfg, priors=priors, rng=rng)
    assert set(s1_map.keys()) == {"A", "B", "C", "D"}
    assert len(set(s1_map.values())) == 4
    assert all(len(v) == 1 and v in valid_single_digits for v in s1_map.values())

    # 3. Stage-2 tone map with max_targets_per_tbu=1 uses distinct 1-digit tones (never collapses all to "³").
    s2_two = build_stage2_tone_map(["A", "B"], p_cfg, priors=priors, rng=rng)
    assert len(set(s2_two.values())) == 4
    assert all(len(v) == 1 and v in valid_single_digits for v in s2_two.values())

    s2_four = build_stage2_tone_map(["A", "B", "C", "D"], p_cfg, priors=priors, rng=rng)
    assert len(set(s2_four.values())) == 5
    assert all(len(v) == 1 and v in valid_single_digits for v in s2_four.values())

    # 4. Stage-3 contour drift with max_targets_per_tbu=1 shifts to an unused 1-digit tone without colliding.
    inv_s1 = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map=s1_map,
    )
    forms_s1 = [
        syllabify_word(
            _make_word(
                ("p", "a"),
                form_id="F_A",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao=s1_map["A"], tone_category="A"),),
            )
        ),
        syllabify_word(
            _make_word(
                ("t", "i"),
                form_id="F_B",
                tones=(ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao=s1_map["B"], tone_category="B"),),
            )
        ),
    ]
    res_drift = apply_tone_contour_drift(
        forms_s1, inv_s1, p_cfg, priors=priors, rng=rng, merge_probability=0.0
    )
    assert res_drift.stage == "contour_drift"
    assert len(set(res_drift.inventory.tone_realization_map.values())) == 4
    assert all(len(v) == 1 and v in valid_single_digits for v in res_drift.inventory.tone_realization_map.values())

    # 5. realize_tone_autosegment respects max_targets=1.
    assert realize_tone_autosegment(("H",), max_targets=1) == "⁵"
    assert realize_tone_autosegment(("L",), max_targets=1) == "¹"


def test_b13_per_compound_domain_vowel_slot_protection_and_bounded_redock() -> None:
    p_cfg = ProsodyToneConfig(float_dock_direction="left", max_targets_per_tbu=3, stress_system="initial")

    # 1. DELETE on compound `p a(H) + t i(L)`: domain 2 (`t i`) must NOT lose its sole vowel `i`.
    comp_pati = syllabify_word(
        _make_word(
            ("p", "a", "t", "i"),
            boundaries=((1, "+"),),
            morph_splits=((0, 2, "m1", MorphRole.ROOT), (2, 4, "m2", MorphRole.COMPOUND_STEM)),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A1"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="¹¹", tone_category="A2"),
            ),
        ),
        stress_system="initial",
    )
    del_i = ExecutableSoundRule(
        rule_id="R_DEL_I",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "high": "+", "back": "-"},
        target_symbols=("i",),
        syllable_position="word_final",
    )
    out_del, edges_del, changed_del = apply_rule_to_form(comp_pati, del_i, prosody_cfg=p_cfg)
    assert changed_del is False
    assert edges_del == ()
    assert [s.symbol for s in out_del.slots] == ["p", "a", "t", "i"]
    assert len(out_del.tones) == 2

    # 2. DELETE on compound `p a + i`: domain 2 (`i`) must NOT lose its sole slot or `+` boundary.
    comp_pai = syllabify_word(
        _make_word(
            ("p", "a", "i"),
            boundaries=((1, "+"),),
            morph_splits=((0, 2, "m1", MorphRole.ROOT), (2, 3, "m2", MorphRole.COMPOUND_STEM)),
        )
    )
    out_pai, _, ch_pai = apply_rule_to_form(comp_pai, del_i, prosody_cfg=p_cfg)
    assert ch_pai is False
    assert out_pai.serialize_tokens() == ("p", "a", "+", "i")

    # 3. SUBSTITUTE devocalization (`i > j / _#`) on `p a(H) + t i(L)`: protected in domain 2!
    sub_ij = ExecutableSoundRule(
        rule_id="R_DEVOC_I",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "high": "+", "back": "-"},
        target_symbols=("i",),
        explicit_mapping={"i": "j"},
        syllable_position="word_final",
    )
    out_sub, _, ch_sub = apply_rule_to_form(comp_pati, sub_ij, prosody_cfg=p_cfg)
    assert ch_sub is False
    assert [s.symbol for s in out_sub.slots] == ["p", "a", "t", "i"]

    # When domain HAS >= 2 vowels (`p a(H) i(L)`), devocalization IS allowed and redocks L onto `a`!
    simplex_pai = syllabify_word(
        _make_word(
            ("p", "a", "i"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A1"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s2", surface_chao="¹¹", tone_category="A2"),
            ),
        )
    )
    out_sub2, edges_sub2, ch_sub2 = apply_rule_to_form(simplex_pai, sub_ij, prosody_cfg=p_cfg)
    assert ch_sub2 is True
    assert [s.symbol for s in out_sub2.slots] == ["p", "a", "j"]
    assert EdgeTag.REDOCK in {e.tag for e in edges_sub2}
    assert len(out_sub2.tones) == 1
    assert out_sub2.tones[0].docked_nucleus_slot_id == "s1"
    assert out_sub2.tones[0].targets == ("H", "L")

    # 4. COALESCE `u + w > w` on `p a(H) + t u(L) w`: protected in domain 2!
    comp_patuw = syllabify_word(
        _make_word(
            ("p", "a", "t", "u", "w"),
            boundaries=((1, "+"),),
            morph_splits=((0, 2, "m1", MorphRole.ROOT), (2, 5, "m2", MorphRole.COMPOUND_STEM)),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A1"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="¹¹", tone_category="A2"),
            ),
        )
    )
    coal_uw = ExecutableSoundRule(
        rule_id="R_COAL_UW",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "+", "high": "+", "back": "+", "round": "+"},
        target_symbols=("u",),
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "round": "+"},
        second_target_symbols=("w",),
        explicit_mapping={"u+w": "w"},
    )
    out_coal, _, ch_coal = apply_rule_to_form(comp_patuw, coal_uw, prosody_cfg=p_cfg)
    assert ch_coal is False
    assert [s.symbol for s in out_coal.slots] == ["p", "a", "t", "u", "w"]

    # 5. Direct resolve_floating_tones_on_deletion NEVER redocks across an opaque `+` boundary.
    surviving = tuple(s for s in comp_pati.slots if s.slot_id != "s3")
    tones_after, redock_edges = resolve_floating_tones_on_deletion(
        slots_before=comp_pati.slots,
        surviving_slots=surviving,
        deleted_slot_ids={"s3"},
        existing_tones=comp_pati.tones,
        prosody_cfg=p_cfg,
        boundaries_before=comp_pati.boundaries,
        respect_compound_boundary=True,
    )
    assert redock_edges == ()
    assert len(tones_after) == 1
    assert tones_after[0].docked_nucleus_slot_id == "s1"
    assert tones_after[0].targets == ("H",)


def test_s6_compile_phoneme_classes_custom_predicates_and_post_sanitization_dedup() -> None:
    from conlang_cognate_generation.schemas.sidecars import ChronologicalRuleTruth

    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "z", "n", "l", "r", "ts", "dz", "ʃ", "ʒ"),
        vowels=("a", "i", "u", "e", "o"),
    )
    # Derived RHS predicate {"coronal": "+", "voice": "+"} is non-standard and matches > 6 segments.
    rule_rhs = ExecutableSoundRule(
        rule_id="R_COR_VOICE",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"coronal": "+"},
        feature_delta={"voice": "+"},
    )
    truth_rhs = to_chronological_rule_truth(
        rule_rhs,
        branch_id="N00->L01",
        step_order=0,
        time_from_root_ky=0.5,
        inventory_segments=inv.all_segments,
    )
    assert "CLS_POS_CORONAL_POS_VOICE" in truth_rhs.referenced_class_ids

    # Both ChronologicalRuleTruth and ExecutableSoundRule compilations must populate exact members!
    for rule_list in ([truth_rhs], [rule_rhs]):
        pcf = compile_phoneme_classes_file("SYNTH_S6", rule_list, [inv])
        by_id = {c.class_id: c for c in pcf.classes}
        assert "CLS_POS_CORONAL_POS_VOICE" in by_id
        members = set(by_id["CLS_POS_CORONAL_POS_VOICE"].members)
        assert members
        # Every member must be coronal=+ and voice=+ (no vowels a/i/u, no non-coronals p/k/b/g).
        assert not (members & {"a", "i", "u", "e", "o", "p", "k", "b", "g", "t", "s"})
        assert {"d", "z", "n", "l", "r"} <= members

    # Custom second_target_predicate on COALESCE must also resolve cleanly without falling back to all segments.
    rule_second = ExecutableSoundRule(
        rule_id="R_COAL_SECOND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-"},
        second_target_predicate={"coronal": "+", "voice": "+"},
        explicit_mapping={"t+d": "d"},
    )
    pcf_second = compile_phoneme_classes_file("SYNTH_S6_2", [rule_second], [inv])
    by_id_2 = {c.class_id: c for c in pcf_second.classes}
    assert "CLS_POS_CORONAL_POS_VOICE" in by_id_2
    assert not (set(by_id_2["CLS_POS_CORONAL_POS_VOICE"].members) & {"a", "i", "u", "p", "k"})

    # Post-sanitization deduplication: two raw IDs colliding after sanitization must not duplicate class_id.
    truth_collide = ChronologicalRuleTruth(
        rule_id="R_COLLIDE",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=1.0,
        rule_family=RuleFamily.LENITION,
        target_predicate={"coronal": "+"},
        feature_delta={"voice": "+"},
        dsl_projection="$CORONAL > $CLS_POS_CORONAL_POS_VOICE",
        referenced_class_ids=("CORONAL", "CLS_POS_CORONAL_POS_VOICE", "cls_pos_coronal_pos_voice"),
    )
    pcf_col = compile_phoneme_classes_file("SYNTH_S6_3", [truth_collide], [inv])
    cids = [c.class_id for c in pcf_col.classes]
    assert len(cids) == len(set(cids))


def test_s7_compile_rule_dsl_projection_epenthesis_and_fallback_refs() -> None:
    from conlang_cognate_generation.phonology.rules import _CLASS_ID_REF_RE, compile_rule_dsl_projection

    # 1. CC cluster anaptyxis: must keep left $CONSONANT anchor AND right $CONSONANT context!
    r_anap = ExecutableSoundRule(
        rule_id="R_ANAP",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="ə",
        insert_side="after",
    )
    dsl_anap, refs_anap = compile_rule_dsl_projection(r_anap)
    assert dsl_anap == "Ø > ə / $CONSONANT _ $CONSONANT"
    assert refs_anap == ("CONSONANT",)

    # 2. Word-initial prothesis: must keep `#` AND right `$VOWEL` anchor!
    r_proth = ExecutableSoundRule(
        rule_id="R_PROTH",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "+"},
        syllable_position="word_initial",
        insert_symbol="ʔ",
        insert_side="before",
    )
    dsl_proth, refs_proth = compile_rule_dsl_projection(r_proth)
    assert dsl_proth == "Ø > ʔ / # _ $VOWEL"
    assert refs_proth == ("VOWEL",)

    # 3. Empty-predicate fallback atoms in DELETE, COALESCE, SPLIT, COMPENSATORY_LENGTHENING, SUBSTITUTE
    # must all appear in referenced_class_ids.
    fallback_rules = [
        ExecutableSoundRule(rule_id="R_DEL_EMPTY", rule_family=RuleFamily.DELETION_EPENTHESIS, operation=RuleOperation.DELETE, target_predicate={}),
        ExecutableSoundRule(rule_id="R_COAL_EMPTY", rule_family=RuleFamily.ASSIMILATION, operation=RuleOperation.COALESCE, target_predicate={}),
        ExecutableSoundRule(rule_id="R_SPLIT_EMPTY", rule_family=RuleFamily.VOWEL_SHIFT, operation=RuleOperation.SPLIT, target_predicate={}),
        ExecutableSoundRule(rule_id="R_CL_EMPTY", rule_family=RuleFamily.DELETION_EPENTHESIS, operation=RuleOperation.COMPENSATORY_LENGTHENING, target_predicate={}),
        ExecutableSoundRule(rule_id="R_SUB_EMPTY", rule_family=RuleFamily.LENITION, operation=RuleOperation.SUBSTITUTE, target_predicate={}),
    ]
    for r in fallback_rules:
        dsl, refs = compile_rule_dsl_projection(r)
        emitted_cids = set(_CLASS_ID_REF_RE.findall(dsl))
        assert emitted_cids, f"Expected fallback $CLASS_ID in {dsl!r}"
        assert emitted_cids == set(refs), f"Mismatch for {r.rule_id}: {emitted_cids} != {set(refs)}"


def test_s8_coalesce_tone_merging_and_vc_consonant_redock() -> None:
    p_cfg = ProsodyToneConfig(float_dock_direction="left", max_targets_per_tbu=3, stress_system="initial")

    # 1. V+V -> V coalescence (`a(H) + i(L) > e`) merges both tones into ('H', 'L') -> ⁵¹ + REDOCK edge!
    w_vv = syllabify_word(
        _make_word(
            ("p", "a", "i", "t"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A1"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s2", surface_chao="¹¹", tone_category="A2"),
            ),
        )
    )
    coal_ai = ExecutableSoundRule(
        rule_id="R_COAL_AI",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "+", "low": "+"},
        target_symbols=("a",),
        second_target_predicate={"syllabic": "+", "high": "+", "back": "-"},
        second_target_symbols=("i",),
        explicit_mapping={"a+i": "e"},
    )
    out_vv, edges_vv, ch_vv = apply_rule_to_form(w_vv, coal_ai, prosody_cfg=p_cfg)
    assert ch_vv is True
    assert [s.symbol for s in out_vv.slots] == ["p", "e", "t"]
    assert {e.tag for e in edges_vv} >= {EdgeTag.COAL, EdgeTag.REDOCK}
    assert len(out_vv.tones) == 1
    assert out_vv.tones[0].targets == ("H", "L")
    assert out_vv.tones[0].surface_chao == "⁵¹"
    assert out_vv.tones[0].tone_category == "REDOCKED"

    # 2. V+C -> C coalescence (`u(H) + w > w` in `p a(L) t u(H) w`) floats H onto `a` instead of docking onto `w`!
    w_vc = syllabify_word(
        _make_word(
            ("p", "a", "t", "u", "w"),
            tones=(
                ToneAuto(tone_id="t0", targets=("L",), docked_nucleus_slot_id="s1", surface_chao="¹¹", tone_category="A2"),
                ToneAuto(tone_id="t1", targets=("H",), docked_nucleus_slot_id="s3", surface_chao="⁵⁵", tone_category="A1"),
            ),
        )
    )
    coal_uw = ExecutableSoundRule(
        rule_id="R_COAL_UW",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "+", "high": "+", "back": "+", "round": "+"},
        target_symbols=("u",),
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "round": "+"},
        second_target_symbols=("w",),
        explicit_mapping={"u+w": "w"},
    )
    out_vc, edges_vc, ch_vc = apply_rule_to_form(w_vc, coal_uw, prosody_cfg=p_cfg)
    assert ch_vc is True
    assert [s.symbol for s in out_vc.slots] == ["p", "a", "t", "w"]
    assert {e.tag for e in edges_vc} >= {EdgeTag.COAL, EdgeTag.REDOCK}
    assert len(out_vc.tones) == 1
    assert out_vc.tones[0].docked_nucleus_slot_id == "s1"
    assert out_vc.tones[0].targets == ("L", "H")
    assert out_vc.tones[0].surface_chao == "¹⁵"
    assert out_vc.serialize_tokens() == ("p", "a", "t", "w", "¹⁵")


def test_s9_redock_multi_vowel_rightward_order_and_persistence_across_init() -> None:
    from conlang_cognate_generation.phonology import initialize_system_wide_tones

    # 1. Multi-vowel rightward deletion: a(H), i(M) + u(L) -> ('H', 'M', 'L') (⁵³¹), NOT ('M', 'H', 'L')!
    form = syllabify_word(
        _make_word(
            ("p", "a", "t", "i", "k", "u"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="A1"),
                ToneAuto(tone_id="t1", targets=("M",), docked_nucleus_slot_id="s3", surface_chao="³³", tone_category="B1"),
                ToneAuto(tone_id="t2", targets=("L",), docked_nucleus_slot_id="s5", surface_chao="¹¹", tone_category="A2"),
            ),
        )
    )
    cfg_right = ProsodyToneConfig(float_dock_direction="right", max_targets_per_tbu=3, stress_system="none")
    surviving = tuple(s for s in form.slots if s.slot_id not in {"s1", "s3"})
    redocked, edges = resolve_floating_tones_on_deletion(
        slots_before=form.slots,
        surviving_slots=surviving,
        deleted_slot_ids={"s1", "s3"},
        existing_tones=form.tones,
        prosody_cfg=cfg_right,
    )
    assert len(edges) == 2
    assert len(redocked) == 1
    assert redocked[0].docked_nucleus_slot_id == "s5"
    assert redocked[0].targets == ("H", "M", "L")
    assert redocked[0].surface_chao == "⁵³¹"
    assert redocked[0].tone_category == "REDOCKED"

    # 2. Subsequent initialize_system_wide_tones (e.g. after EPENTHESIS) must NEVER erase redocked contours!
    tone_map = {"A1": "⁵⁵", "A2": "¹¹", "B1": "³³"}
    redocked_form = syllabify_word(
        _make_word(
            ("p", "t", "k", "u"),
            tones=(
                ToneAuto(
                    tone_id="t2",
                    targets=("H", "M", "L"),
                    docked_nucleus_slot_id="s3",
                    surface_chao="⁵³¹",
                    tone_category="REDOCKED",
                ),
            ),
        )
    )
    ep_rule = ExecutableSoundRule(
        rule_id="R_EP_SCHWA",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="ə",
        insert_side="after",
    )
    after_ep, _, ch_ep = apply_rule_to_form(redocked_form, ep_rule, prosody_cfg=cfg_right, tone_map=tone_map)
    assert ch_ep is True
    by_dock = {t.docked_nucleus_slot_id: t for t in after_ep.tones}
    assert by_dock["s3"].targets == ("H", "M", "L")
    assert by_dock["s3"].surface_chao == "⁵³¹"

    # Also verify initialize_system_wide_tones directly does not overwrite an existing custom surface_chao.
    reinit = initialize_system_wide_tones(after_ep, tone_map=tone_map, prosody_cfg=cfg_right)
    by_dock_re = {t.docked_nucleus_slot_id: t for t in reinit.tones}
    assert by_dock_re["s3"].surface_chao == "⁵³¹"
    assert by_dock_re["s3"].targets == ("H", "M", "L")


def test_s10_normalize_tone_targets_recollapses_after_truncation() -> None:
    from conlang_cognate_generation.phonology import normalize_tone_targets, realize_tone_autosegment

    assert normalize_tone_targets(("H", "L", "H"), max_targets=2, collapse_adjacent=True) == ("H",)
    assert normalize_tone_targets(("H", "L", "H", "L"), max_targets=3, collapse_adjacent=True) == ("H", "L")
    assert realize_tone_autosegment(("H", "L", "H", "L"), max_targets=3) == "⁵¹"
    assert normalize_tone_targets(("H", "L", "H"), max_targets=2, collapse_adjacent=False) == ("H", "H")


def test_s11_colliding_boundaries_prioritize_plus_and_recompute_morph_ids() -> None:
    # `p a - t + k a`: deleting `t` (s2) collapses `-` and `+` to after_slot_index=1.
    # Opaque `+` MUST win over `-`, and left_morph_id/right_morph_id MUST update to m1 / m3!
    form = syllabify_word(
        _make_word(
            ("p", "a", "t", "k", "a"),
            boundaries=((1, "-"), (2, "+")),
            morph_splits=(
                (0, 2, "m1", MorphRole.ROOT),
                (2, 3, "m2", MorphRole.SUFFIX),
                (3, 5, "m3", MorphRole.COMPOUND_STEM),
            ),
        )
    )
    del_t = ExecutableSoundRule(
        rule_id="R_DEL_T",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "coronal": "+", "continuant": "-", "voice": "-"},
        target_symbols=("t",),
    )
    out, _, changed = apply_rule_to_form(form, del_t)
    assert changed is True
    assert [s.symbol for s in out.slots] == ["p", "a", "k", "a"]
    assert len(out.boundaries) == 1
    b = out.boundaries[0]
    assert b.symbol == "+"
    assert b.after_slot_index == 1
    assert b.left_morph_id == "m1"
    assert b.right_morph_id == "m3"
    assert out.serialize_tokens() == ("p", "a", "+", "k", "a")
    # Must re-validate cleanly under strict WordForm validator.
    assert WordForm.model_validate(out.model_dump()) == out


def test_minor_remediations_features_prosody_and_rules() -> None:
    from conlang_cognate_generation.phonology import (
        canonicalize_bipa_token,
        initialize_system_wide_tones,
        is_known_bipa_segment,
    )
    import conlang_cognate_generation.phonology.rules as rules_mod

    # 1. features.py: ring-above -> ring-below for ɳ, ɭ, ʎ and tie-bar + combining mark (d͡z̤ -> dz̤).
    assert canonicalize_bipa_token("ɳ\u030a") == "ɳ\u0325"
    assert canonicalize_bipa_token("ɭ\u030a") == "ɭ\u0325"
    assert canonicalize_bipa_token("ʎ\u030a") == "ʎ\u0325"
    assert canonicalize_bipa_token("d\u0361z\u0324") == "dz\u0324"
    assert is_known_bipa_segment("d\u0361z\u0324") is True

    # 2. prosody.py: Stage-2 prunes obsolete Stage-1 keys; initialize_system_wide_tones picks A1 on Stage-2.
    priors = load_bundled_priors()
    p_cfg = ProsodyToneConfig(stress_system="none")
    inv = PhonemeInventory(consonants=("p", "b", "t", "k", "ʔ", "h"), vowels=("a", "i", "u"))
    forms = [_make_word(("p", "a")), _make_word(("b", "a", "ʔ"))]
    rng = SeedHierarchy(55).generator("prosody")
    res1 = apply_coda_tonogenesis(forms, inv, p_cfg, priors=priors, rng=rng)
    res2 = apply_onset_registrogenesis(res1.forms, res1.inventory, p_cfg, priors=priors, rng=rng)
    assert not ({"A", "B", "C", "D"} & set(res2.inventory.tone_realization_map.keys()))
    assert {"A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"} <= set(res2.inventory.tone_realization_map.keys())

    untoned_word = _make_word(("t", "i"))
    inited = initialize_system_wide_tones(
        untoned_word,
        tone_map=res2.inventory.tone_realization_map,
        prosody_cfg=p_cfg,
    )
    assert inited.tones[0].tone_category == "A1"

    # 3. rules.py: dead _shift_boundaries_on_insert removed.
    assert not hasattr(rules_mod, "_shift_boundaries_on_insert")

    # 4. rules.py: partial rule_family_alpha does not raise KeyError.
    partial_cfg = SimulationConfig(
        seed=42,
        phonology=PhonologyConfig(rule_family_alpha={RuleFamily.LENITION: 5.0}),
    )
    props = sample_family_rule_propensities(partial_cfg, priors, SeedHierarchy(42).generator("sound_change"))
    assert set(props.keys()) == set(RuleFamily)
    assert sum(props.values()) == pytest.approx(1.0)

    # 5. rules.py: 2-slot COALESCE & METATHESIS check right context at idx + 2 and word_final at idx + 2 == end.
    r_coal_before_i = ExecutableSoundRule(
        rule_id="R_COAL_CTX",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "-", "coronal": "+", "anterior": "+"},
        target_symbols=("t",),
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"},
        second_target_symbols=("j",),
        right_context_predicate={"syllabic": "+", "high": "+", "back": "-"},
        explicit_mapping={"t+j": "tʲ"},
    )
    out_hit, _, ch_hit = apply_rule_to_form(_make_word(("t", "j", "i")), r_coal_before_i)
    assert ch_hit is True and [s.symbol for s in out_hit.slots] == ["tʲ", "i"]
    out_miss, _, ch_miss = apply_rule_to_form(_make_word(("t", "j", "a")), r_coal_before_i)
    assert ch_miss is False and [s.symbol for s in out_miss.slots] == ["t", "j", "a"]

    r_meta_final = ExecutableSoundRule(
        rule_id="R_META_FINAL",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
        second_target_predicate={"syllabic": "-", "consonantal": "+", "sonorant": "+", "nasal": "-"},
        syllable_position="word_final",
    )
    out_mf_hit, _, ch_mf_hit = apply_rule_to_form(_make_word(("a", "p", "r")), r_meta_final)
    assert ch_mf_hit is True and [s.symbol for s in out_mf_hit.slots] == ["a", "r", "p"]
    out_mf_miss, _, ch_mf_miss = apply_rule_to_form(_make_word(("p", "r", "a")), r_meta_final)
    assert ch_mf_miss is False and [s.symbol for s in out_mf_miss.slots] == ["p", "r", "a"]

    # 6. rules.py: Martinet push-chain emits (escape_rule, selected_rule) only when escape_rule affects >= 1 form.
    push_cfg = SimulationConfig(
        seed=321,
        phonology=PhonologyConfig(chain_shift_probability=1.0),
    )
    push_inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "f", "v", "l", "r", "j", "w"),
        vowels=("i", "e", "a", "o", "u"),
    )
    push_rng = SeedHierarchy(321).generator("sound_change")
    push_forms = _build_synthetic_lexicon(push_inv, push_rng, n_words=35)
    push_props = sample_family_rule_propensities(push_cfg, priors, push_rng)
    checked_push = 0
    for step in range(25):
        sampled = sample_next_sound_rule(
            push_inv,
            push_forms,
            push_props,
            push_cfg,
            priors,
            push_rng,
            rule_index=step,
            branch_id="N0->N1",
        )
        if len(sampled) == 2:
            esc_rule, _ = sampled
            esc_hits = sum(
                1 for f in push_forms if apply_rule_to_form(f, esc_rule, prosody_cfg=push_cfg.prosody_tone)[2]
            )
            assert esc_hits > 0
            checked_push += 1
            if checked_push >= 2:
                break
    assert checked_push >= 1


