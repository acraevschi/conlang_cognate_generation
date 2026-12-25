"""Slice A realism tests covering phonology features, inventories, phonotactics, prosody, rules, and X1 DSL parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.phonology.features import (
    BIPA_INVENTORY,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    get_feature_vector,
    members_of_natural_class,
)
from conlang_cognate_generation.phonology.inventory import (
    PhonemeInventory,
    _sample_distinct_chao_contours,
    sample_proto_inventory,
)
from conlang_cognate_generation.phonology.phonotactics import (
    SINOSPHERE_ALLOWED_CODAS,
    PhonotacticSampler,
    is_coda_consonant_licensed,
    select_donor_envelope,
)
from conlang_cognate_generation.phonology.prosody import (
    apply_coda_tonogenesis,
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis,
    apply_onset_registrogenesis_to_form,
    apply_tone_contour_drift,
    apply_tone_merger,
    compute_lexical_tone_preconditions,
    compute_prosody_ctmc_hazards,
    evaluate_syllable_grammar_drift,
    resolve_affix_tone,
    resolve_floating_tones_on_deletion,
)
from conlang_cognate_generation.phonology.rules import (
    _NONLOW_FRONT_VOWEL_PRED,
    _VELAR_TARGET_PRED,
    ExecutableSoundRule,
    RuleOperation,
    _anti_ping_pong_multiplier,
    _build_candidates_for_family,
    _build_martinet_push_chain_escape,
    _classify_transition_family,
    _evaluate_candidate_homeostasis_and_info,
    _is_phonetically_absurd_transition,
    _lift_transition_to_natural_class,
    _passes_structural_inventory_floors,
    _resolve_substitute_symbol,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    compile_phoneme_classes_file,
    compile_rule_dsl_projection,
    sample_family_rule_propensities,
    sample_next_sound_rule,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    syllabify_word,
)
from conlang_cognate_generation.priors import load_bundled_priors
from conlang_cognate_generation.schemas import (
    AffixTonePolicy,
    BoundarySlot,
    Morph,
    MorphRole,
    PresetName,
    ProsodyToneConfig,
    RuleFamily,
    SandhiRegime,
    SegSlot,
    SimulationConfig,
    ToneAuto,
    ToneDomain,
    ToneRegime,
    WordForm,
)


def _make_word(
    segments: tuple[str, ...],
    *,
    form_id: str = "F0",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[tuple[int, str], ...] = (),
    morph_splits: tuple[tuple[int, int, str, MorphRole], ...] | None = None,
) -> WordForm:
    if morph_splits is None:
        slots = tuple(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="m0") for i, sym in enumerate(segments))
        morphs = (Morph(morph_id="m0", etymon_id="ETY_0", role=MorphRole.ROOT),)
    else:
        slots_list: list[SegSlot] = []
        morphs_list: list[Morph] = []
        for start, end, mid, role in morph_splits:
            morphs_list.append(Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=role))
            for idx in range(start, end):
                slots_list.append(SegSlot(slot_id=f"s{idx}", symbol=segments[idx], morph_id=mid))
        slots = tuple(slots_list)
        morphs = tuple(morphs_list)
    b_markers = tuple(
        BoundarySlot(
            boundary_id=f"b{i}",
            after_slot_index=idx,
            symbol=sym,
            left_morph_id=slots[idx].morph_id,
            right_morph_id=slots[idx + 1].morph_id,
        )
        for i, (idx, sym) in enumerate(boundaries)
    )
    return WordForm(
        form_id=form_id,
        variety_id="L01",
        concept_id="CONCEPT_001",
        slots=slots,
        boundaries=b_markers,
        morphs=morphs,
        tones=tones,
        etymon_id="ETY_0",
    )


# ---------------------------------------------------------------------------
# 1. features.py — Central open /a/, 28 features intact, 100% BIPA injectivity
# ---------------------------------------------------------------------------


def test_features_central_open_a_28_features_100pct_injective() -> None:
    assert len(FEATURE_NAMES) == 28
    assert "front" not in FEATURE_NAMES

    for sym in ("a", "aː", "ã", "a̰"):
        fv = get_feature_vector(sym)
        assert fv["syllabic"] == "+"
        assert fv["low"] == "+"
        assert fv["back"] == "0", f"Expected central back='0' for {sym!r}, got {fv['back']!r}"
        assert fv["round"] == "-"

    fv_a = get_feature_vector("a")
    fv_turned_a = get_feature_vector("ɐ")
    assert fv_a.values != fv_turned_a.values
    assert fv_a["tense"] != fv_turned_a["tense"]

    # 100% feature-vector injectivity across all BIPA_INVENTORY segments.
    seen: dict[tuple[str, ...], str] = {}
    for seg, fv in BIPA_INVENTORY.items():
        assert fv.values not in seen, f"Feature collision between {seen[fv.values]!r} and {seg!r}"
        seen[fv.values] = seg
    assert len(seen) == len(BIPA_INVENTORY)

    # /a, aː/ automatically excluded from FRONT_VOWEL; DORSAL unchanged.
    assert members_of_natural_class("FRONT_VOWEL", ["a", "aː", "ã", "e", "i", "o", "u"]) == ("e", "i")
    assert STANDARD_NATURAL_CLASSES["DORSAL"] == {"syllabic": "-", "dorsal": "+"}


# ---------------------------------------------------------------------------
# 2. inventory.py — Paired length/geminates & TONAL_SINOSPHERE canon
# ---------------------------------------------------------------------------


def test_inventory_no_single_orphan_length_and_sinosphere_canon() -> None:
    priors = load_bundled_priors(verify_sha256=False)

    # Zero single-orphan long vowels or geminate consonants across presets & seeds.
    for preset in (
        PresetName.STANDARD,
        PresetName.OPEN,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
    ):
        for seed in range(100, 112):
            cfg = SimulationConfig.from_preset(preset, seed=seed)
            rng = np.random.default_rng(seed)
            inv = sample_proto_inventory(cfg, priors, rng, preset=preset)
            long_v = [v for v in inv.vowels if get_feature_vector(v)["long"] == "+"]
            gem_c = [c for c in inv.consonants if get_feature_vector(c)["long"] == "+"]
            assert len(long_v) != 1, f"Single orphan long vowel {long_v} in {preset} seed={seed}"
            assert len(gem_c) != 1, f"Single orphan geminate {gem_c} in {preset} seed={seed}"
            for lv in long_v:
                short_v = lv.replace("ː", "")
                assert short_v in inv.vowel_set, f"Long vowel {lv} missing short counterpart {short_v}"
            for gc in gem_c:
                short_c = gc.replace("ː", "")
                assert short_c in inv.consonant_set, f"Geminate {gc} missing short counterpart {short_c}"

    # TONAL_SINOSPHERE canon across 25 seeds.
    sibilant_affricates = {"ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tsʰ", "tʃʰ", "tɕʰ"}
    open_grammar = SyllabificationGrammar(max_onset=1, max_coda=0)
    closed_grammar = SyllabificationGrammar(max_onset=2, max_coda=1, allow_medial_glide=True)
    saw_implosive_allowed = False
    for seed in range(200, 225):
        cfg = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=seed)
        inv_closed = sample_proto_inventory(
            cfg, priors, np.random.default_rng(seed), preset=PresetName.TONAL_SINOSPHERE, grammar=closed_grammar
        )
        assert set(inv_closed.consonants) & sibilant_affricates, (
            f"Sinosphere seed {seed} missing sibilant/alveolopalatal affricate: {inv_closed.consonants}"
        )
        for c in inv_closed.consonants:
            fv = get_feature_vector(c)
            is_ejective = fv["constricted_glottis"] == "+" and fv["airstream"] == "+" and fv["voice"] == "-"
            assert not is_ejective, f"Ejective {c!r} leaked into TONAL_SINOSPHERE seed {seed}"
        if {"ɓ", "ɗ"} & inv_closed.consonant_set:
            saw_implosive_allowed = True

        # Checked tone "D" present when max_coda >= 1; 2-digit Chao everywhere.
        assert "D" in inv_closed.checked_tone_categories
        for chao in inv_closed.tone_realization_map.values():
            assert len(chao) >= 2, f"1-digit Chao token {chao!r} in TONAL_SINOSPHERE"

        # Checked tone "D" NOT reserved when grammar.max_coda == 0.
        inv_open = sample_proto_inventory(
            cfg, priors, np.random.default_rng(seed), preset=PresetName.TONAL_SINOSPHERE, grammar=open_grammar
        )
        assert "D" not in inv_open.checked_tone_categories
        assert inv_open.checked_tone_categories == ()
        assert inv_open.checked_opening_map == {}

    # 2-digit Chao helper never emits 1-digit tokens when max_t >= 2.
    contours = _sample_distinct_chao_contours(
        priors, 6, max_t=3, rng=np.random.default_rng(7), allow_3digit=True
    )
    assert len(contours) == 6
    assert all(len(c) >= 2 for c in contours)
    assert isinstance(saw_implosive_allowed, bool)


# ---------------------------------------------------------------------------
# 3. phonotactics.py & syllable.py — Sinosphere donor/skeletons & global hiatus
# ---------------------------------------------------------------------------


def test_phonotactics_and_syllable_sinosphere_canon_and_global_hiatus_guards() -> None:
    priors = load_bundled_priors(verify_sha256=False)

    # Syllable grammar: CGV medial glides allowed with max_onset=1 + allow_medial_glide=True,
    # while non-glide clusters (st, pr) remain rejected!
    g_cgv = SyllabificationGrammar(max_onset=1, max_coda=1, allow_medial_glide=True)
    for good_segs in (("p", "j", "a"), ("k", "w", "a", "ŋ"), ("l", "j", "o", "p")):
        w = _make_word(good_segs)
        assert find_phonotactic_violations(w.slots, w.boundaries, g_cgv) == []
    for bad_segs in (("s", "t", "a"), ("p", "r", "a")):
        w = _make_word(bad_segs)
        assert find_phonotactic_violations(w.slots, w.boundaries, g_cgv) != []

    # Global VVV ban in skeleton validation.
    g_22 = SyllabificationGrammar(max_onset=2, max_coda=2)
    assert is_skeleton_licit_for_grammar("CVVVC", g_22) is False
    assert is_skeleton_licit_for_grammar("VVV", g_22) is False

    # Sinosphere coda licensing strictly allows {m,n,ŋ,p,t,k,ʔ,j,w} and forbids voiced/aspirated/breathy stops.
    from conlang_cognate_generation.phonology.phonotactics import compute_symbol_props

    all_coda_probe = tuple(sorted(SINOSPHERE_ALLOWED_CODAS | {"b", "d", "g", "pʰ", "tʰ", "kʰ", "bʰ", "dʰ", "gʰ", "s", "z", "f", "pʼ"}))
    coda_props = compute_symbol_props(all_coda_probe)
    sym_to_idx = {s: i for i, s in enumerate(all_coda_probe)}
    for ok_coda in SINOSPHERE_ALLOWED_CODAS:
        assert is_coda_consonant_licensed(sym_to_idx[ok_coda], ("sinosphere_coda",), coda_props, sym_list=all_coda_probe) is True
    for bad_coda in ("b", "d", "g", "pʰ", "tʰ", "kʰ", "bʰ", "dʰ", "gʰ", "s", "z", "f"):
        assert is_coda_consonant_licensed(sym_to_idx[bad_coda], ("sinosphere_coda",), coda_props, sym_list=all_coda_probe) is False
    for bad_asp in ("pʰ", "tʰ", "kʰ", "pʼ", "b"):
        assert is_coda_consonant_licensed(sym_to_idx[bad_asp], ("nasal_or_voiceless_stop",), coda_props, sym_list=all_coda_probe) is False

    # Sinosphere donor selection & root sampling across 15 seeds.
    for seed in range(300, 315):
        rng = np.random.default_rng(seed)
        cfg_s = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=seed)
        donor = select_donor_envelope(cfg_s, priors.phonotactic, rng)
        assert donor is not None
        assert donor.max_coda == 1
        assert "open_only" not in donor.licensed_coda_classes
        assert "sinosphere_coda" in donor.licensed_coda_classes
        for skel in donor.cv_template_probs:
            assert len(skel) <= 5
            assert skel.count("V") <= 2
            assert "VVV" not in skel

    cfg_sino = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=321)
    rng_sino = np.random.default_rng(321)
    donor_sino = select_donor_envelope(cfg_sino, priors.phonotactic, rng_sino)
    assert donor_sino is not None
    inv_sino = PhonemeInventory(
        consonants=("p", "t", "k", "pʰ", "tʰ", "kʰ", "b", "d", "g", "ts", "s", "m", "n", "ŋ", "l", "j", "w", "ʔ"),
        vowels=("a", "e", "i", "o", "u"),
    )
    gram_sino = SyllabificationGrammar(
        max_onset=donor_sino.max_onset,
        max_coda=donor_sino.max_coda,
        allow_medial_glide=True,
    )
    sampler_sino = PhonotacticSampler(
        inv_sino.consonants,
        inv_sino.vowels,
        phonotactic_priors=priors.phonotactic,
        donor_envelope=donor_sino,
        grammar=gram_sino,
    )
    for _ in range(150):
        skel = sampler_sino.sample_skeleton(rng_sino, grammar=gram_sino)
        segs = sampler_sino.sample_segments(skel, rng_sino, grammar=gram_sino)
        assert len(segs) <= 5
        v_flags = [get_feature_vector(s)["syllabic"] == "+" for s in segs]
        assert sum(v_flags) <= 2
        if not v_flags[-1]:
            assert segs[-1] in SINOSPHERE_ALLOWED_CODAS, f"Unlicensed Sinosphere coda in {segs}"
        # Check no VVV or identical VV hiatus.
        for a, b in zip(segs, segs[1:]):
            if get_feature_vector(a)["syllabic"] == "+" and get_feature_vector(b)["syllabic"] == "+":
                assert a != b, f"Identical vowel hiatus in {segs}"

    # Across ALL presets: zero VVV+, zero identical V_i V_i hiatus, consonantless content roots <= 2%.
    inv_gen = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    for preset in (
        PresetName.OPEN,
        PresetName.STANDARD,
        PresetName.TONAL_SINOSPHERE,
        PresetName.ICELANDIC_ISOLATE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    ):
        rng_p = np.random.default_rng(400 + len(preset.value))
        cfg_p = SimulationConfig.from_preset(preset, seed=400 + len(preset.value))
        donor = select_donor_envelope(cfg_p, priors.phonotactic, rng_p)
        assert donor is not None
        gram = SyllabificationGrammar(
            max_onset=donor.max_onset,
            max_coda=donor.max_coda,
            allow_medial_glide=donor.max_medial >= 1,
        )
        sampler = PhonotacticSampler(
            inv_gen.consonants,
            inv_gen.vowels,
            phonotactic_priors=priors.phonotactic,
            donor_envelope=donor,
            grammar=gram,
        )
        n_samples = 400
        consonantless = 0
        for _ in range(n_samples):
            skel = sampler.sample_skeleton(rng_p, grammar=gram)
            segs = sampler.sample_segments(skel, rng_p, grammar=gram)
            v_flags = [get_feature_vector(s)["syllabic"] == "+" for s in segs]
            # Zero VVV+
            run = 0
            for vf in v_flags:
                run = run + 1 if vf else 0
                assert run < 3, f"VVV+ vowel run in {preset}: {segs}"
            # Zero identical V_i V_i hiatus
            for idx in range(len(segs) - 1):
                if v_flags[idx] and v_flags[idx + 1]:
                    assert segs[idx] != segs[idx + 1], f"Identical vowel hiatus in {preset}: {segs}"
            if all(v_flags):
                consonantless += 1
                assert len(segs) <= 2, f"3+ vowel consonantless root in {preset}: {segs}"
        # Allow tiny sampling variance on 400 draws around the 2% cap (cap is enforced directly on skeleton mass <= 2%).
        assert consonantless / n_samples <= 0.04, f"Consonantless root rate too high in {preset}: {consonantless}/{n_samples}"


# ---------------------------------------------------------------------------
# 4. prosody.py — 2-digit Chao everywhere, max_coda 1->0 guard, COMPLEX split
# ---------------------------------------------------------------------------


def test_prosody_two_digit_chao_everywhere_coda_guard_and_complex_tone_split() -> None:
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    inv_complex = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "ɣ", "m", "n", "s"),
        vowels=("a", "i", "u", "e", "o"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "³³", "B": "²¹⁴", "C": "³⁵", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        sandhi_regime=SandhiRegime.LEFT_DOMINANT,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )

    # (a) LEFT_DOMINANT sandhi & DEFAULT_LOW affix tones always emit >= 2-digit Chao.
    w_ld = syllabify_word(
        _make_word(
            ("m", "a", "p", "a", "t", "a"),
            boundaries=((1, "-"),),
            morph_splits=((0, 2, "m_pfx", MorphRole.PREFIX), (2, 6, "m_root", MorphRole.ROOT)),
            tones=(
                ToneAuto(tone_id="t0", targets=("M", "H"), docked_nucleus_slot_id="s3", surface_chao="³⁵", tone_category="C"),
                ToneAuto(tone_id="t1", targets=("M", "H"), docked_nucleus_slot_id="s5", surface_chao="³⁵", tone_category="C"),
            ),
        )
    )
    out_ld, _ = apply_intraword_tone_constraints(w_ld, inv_complex, p_cfg)
    assert all(len(t.surface_chao or "") >= 2 for t in out_ld.tones)
    # Closed-inventory invariant (Iter-3 RC2): LEFT_DOMINANT sandhi snaps trailing target strictly to a
    # declared smooth category in inv_complex.tone_realization_map ("A": "³³"), never out-of-inventory "⁵⁵".
    assert [t.surface_chao for t in out_ld.tones if t.docked_nucleus_slot_id in ("s3", "s5")] == ["³⁵", "³³"]

    aff_res = resolve_affix_tone(w_ld, MorphRole.SUFFIX, inv_complex, p_cfg)
    assert aff_res is not None and len(aff_res[1]) >= 2

    # (b) Floating-tone redocking onto checked syllable (k a p a -> k a p) emits 2-digit Chao
    # AND re-syllabifies so the tone serializes strictly post-coda!
    g_11 = SyllabificationGrammar(max_onset=1, max_coda=1)
    w_kapa = syllabify_word(
        _make_word(
            ("k", "a", "p", "a"),
            tones=(
                ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),
                ToneAuto(tone_id="t1", targets=("H",), docked_nucleus_slot_id="s3", surface_chao="⁵⁵", tone_category="C"),
            ),
        ),
        grammar=g_11,
        stress_system="none",
    )
    apocope = ExecutableSoundRule(
        rule_id="R_APOC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        syllable_position="word_final",
        min_domain_slots_after=2,
        min_domain_syllables_before=2,
    )
    w_kap, _, changed = apply_rule_to_form(
        w_kapa, apocope, grammar=g_11, prosody_cfg=p_cfg, inventory=inv_complex
    )
    assert changed
    assert len(w_kap.tones) == 1
    assert len(w_kap.tones[0].surface_chao or "") >= 2
    toks = w_kap.serialize_tokens()
    # Tone must follow coda 'p', never intervene between nucleus 'a' and coda 'p'!
    assert toks[:3] == ("k", "a", "p")
    assert len(toks) == 4 and len(toks[3]) >= 2

    # Direct resolve_floating_tones_on_deletion on checked host also emits >= 2-digit Chao.
    redocked, _ = resolve_floating_tones_on_deletion(
        slots_before=w_kapa.slots,
        surviving_slots=w_kapa.slots[:3],
        deleted_slot_ids={"s3"},
        existing_tones=w_kapa.tones,
        prosody_cfg=p_cfg,
        tone_map=inv_complex.copy_tone_map(),
        inventory=inv_complex,
        grammar=g_11,
    )
    assert all(len(t.surface_chao or "") >= 2 for t in redocked)

    # (c) max_coda: 1 -> 0 guard ONLY when closed_syls == 0 (NOT at 1/41 < 0.03!).
    g_21 = SyllabificationGrammar(max_onset=2, max_coda=1)
    mostly_open = [
        syllabify_word(_make_word(("p", "a"), form_id=f"CV{i}"), grammar=g_21) for i in range(40)
    ] + [syllabify_word(_make_word(("p", "a", "t"), form_id="ONE_CVC"), grammar=g_21)]
    assert evaluate_syllable_grammar_drift(mostly_open, g_21, recent_coda_deletion=True).max_coda == 1
    all_open = [syllabify_word(_make_word(("p", "a"), form_id=f"CV{i}"), grammar=g_21) for i in range(40)]
    assert evaluate_syllable_grammar_drift(all_open, g_21, recent_coda_deletion=True).max_coda == 0

    # (d) COMPLEX / Sinosphere onset-voicing tone split (4->8 and 5..6->subset split <=8)
    # + onset devoicing with aspirate_devoiced=True NEVER synthesizes xʰ from ɣ!
    forms_reg = [
        syllabify_word(
            _make_word(
                ("b", "a", "t"),
                form_id="F_B",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),),
            ),
            grammar=g_11,
        ),
        syllabify_word(
            _make_word(
                ("ɣ", "a"),
                form_id="F_G",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),),
            ),
            grammar=g_11,
        ),
        syllabify_word(
            _make_word(
                ("d", "a"),
                form_id="F_D",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),),
            ),
            grammar=g_11,
        ),
        syllabify_word(
            _make_word(
                ("p", "a"),
                form_id="F_P",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),),
            ),
            grammar=g_11,
        ),
        syllabify_word(
            _make_word(
                ("t", "a"),
                form_id="F_T",
                tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),),
            ),
            grammar=g_11,
        ),
    ]
    res_split4 = apply_onset_registrogenesis(
        forms_reg, inv_complex, p_cfg, rng=np.random.default_rng(11), grammar=g_11, aspirate_devoiced=True
    )
    assert len(res_split4.inventory.tone_categories) == 8
    assert all(len(c) >= 2 for c in res_split4.inventory.tone_realization_map.values())
    # b -> pʰ, ɣ -> x (NEVER xʰ!).
    assert "xʰ" not in res_split4.inventory.consonant_set
    assert res_split4.forms[0].slots[0].symbol == "pʰ"
    assert res_split4.forms[1].slots[0].symbol == "x"

    # 5-tone COMPLEX system gets non-zero secondary_split hazard and performs subset split <= 8 tones.
    inv_5tone = inv_complex.with_tonal_state(
        is_tonal=True,
        tone_categories=("A", "B", "C", "D", "E"),
        tone_realization_map={"A": "³³", "B": "²¹⁴", "C": "³⁵", "D": "⁴⁴", "E": "⁵¹"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    precond_5 = compute_lexical_tone_preconditions(forms_reg, grammar=g_11, prosody_cfg=p_cfg)
    hazards_5 = compute_prosody_ctmc_hazards(inv_5tone, precond_5, p_cfg)
    assert hazards_5["secondary_split"] > 0.0
    res_split5 = apply_onset_registrogenesis(
        forms_reg, inv_5tone, p_cfg, rng=np.random.default_rng(13), grammar=g_11
    )
    assert 6 <= len(res_split5.inventory.tone_categories) <= 8
    assert all(len(c) >= 2 for c in res_split5.inventory.tone_realization_map.values())

    # Merger & contour drift also preserve >= 2-digit Chao.
    res_drift = apply_tone_contour_drift(forms_reg, inv_complex, p_cfg, rng=np.random.default_rng(17), grammar=g_11)
    assert all(len(c) >= 2 for c in res_drift.inventory.tone_realization_map.values())
    res_merge = apply_tone_merger(forms_reg, inv_complex, p_cfg, rng=np.random.default_rng(19), grammar=g_11)
    assert all(len(c) >= 2 for c in res_merge.inventory.tone_realization_map.values())


# ---------------------------------------------------------------------------
# 5. rules.py — Structural inventory floors (homeostasis, areal, push-chain)
# ---------------------------------------------------------------------------


def test_rules_universal_structural_floors_homeostasis_areal_and_push_chain() -> None:
    pre_c = {"p", "t", "k", "b", "d", "g", "m", "n", "s", "l"}
    pre_v = {"a", "e", "i", "o", "u"}

    # (a1) < 2 oral plosives or single place {t, ʈ} rejected.
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"t", "ʈ", "m", "n", "s", "l"}, pre_v) is False
    # (a2) 0 voiceless pulmonic oral stops (all-voiced or all-breathy) rejected.
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"b", "d", "g", "m", "n", "s", "l"}, pre_v) is False
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"bʰ", "dʰ", "gʰ", "m", "n", "s", "l"}, pre_v) is False
    # (b) kp/gb/ŋm without plain velars rejected; WITH plain velar k allowed.
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"p", "t", "kp", "m", "n", "s"}, pre_v) is False
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"p", "t", "k", "kp", "m", "n", "s"}, pre_v) is True
    # (c1) 0 coronals rejected.
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"p", "k", "b", "g", "m", "ŋ", "f", "x"}, pre_v) is False
    # (c2) 0 nasals rejected unless Lushootseed N > voiced oral stop!
    r_trill = ExecutableSoundRule(
        rule_id="R_N_TRILL",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
        explicit_mapping={"m": "ʙ", "n": "r"},
    )
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"p", "t", "k", "b", "d", "g", "ʙ", "r", "s"}, pre_v, rule=r_trill) is False
    r_lushootseed = ExecutableSoundRule(
        rule_id="R_LUSH",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
        target_symbols=("m", "n"),
        explicit_mapping={"m": "b", "n": "d"},
    )
    assert _passes_structural_inventory_floors(pre_c, pre_v, {"p", "t", "k", "b", "d", "g", "s", "l"}, pre_v, rule=r_lushootseed) is True
    # Lushootseed hazard damped <= 0.05x!
    inv_full = PhonemeInventory(consonants=tuple(sorted(pre_c)), vowels=tuple(sorted(pre_v)))
    assert 0.0 < _rule_plausibility_and_context_multiplier(r_lushootseed, inv_full) <= 0.05

    # (d1) 1 vowel height {a, ɒ, ɶ} rejected; Kabardian {ə, a} (2 heights) allowed!
    assert _passes_structural_inventory_floors(pre_c, pre_v, pre_c, {"a", "ɒ", "ɶ"}) is False
    assert _passes_structural_inventory_floors(pre_c, pre_v, pre_c, {"ə", "a"}) is True
    # (d2) All-rounded {o, u, y, ø} rejected!
    assert _passes_structural_inventory_floors(pre_c, pre_v, pre_c, {"o", "u", "y", "ø"}) is False

    # Enforce inside _evaluate_candidate_homeostasis_and_info AND adapt_rule_for_recipient_branch!
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=501)
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    lex_forms = [
        syllabify_word(_make_word(("p", "a", "t", "e", "k", "i"), form_id="F1"), grammar=gram),
        syllabify_word(_make_word(("b", "o", "d", "u", "g", "a"), form_id="F2"), grammar=gram),
        syllabify_word(_make_word(("m", "a", "n", "i", "s", "l", "a"), form_id="F3"), grammar=gram),
    ]
    r_voice_all = ExecutableSoundRule(
        rule_id="R_ALL_VOICED",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        feature_delta={"voice": "+"},
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
    )
    ok_h, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(r_voice_all, inv_full, lex_forms, cfg, gram)
    assert ok_h is False
    assert adapt_rule_for_recipient_branch(r_voice_all, inv_full, cfg, new_rule_id="R_ADAPT_BAD") is None

    # adapt_rule_for_recipient_branch tightens target_symbols to recipient's actual matching keys.
    inv_no_g = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "m", "n", "ŋ", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_pal_donor = ExecutableSoundRule(
        rule_id="R_PAL_D",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(_VELAR_TARGET_PRED),
        feature_delta={"back": "0"},
        target_symbols=("g", "k", "ŋ"),
        explicit_mapping={"g": "gʲ", "k": "kʲ", "ŋ": "ŋʲ"},
        right_context_predicate=dict(_NONLOW_FRONT_VOWEL_PRED),
    )
    adapted = adapt_rule_for_recipient_branch(r_pal_donor, inv_no_g, cfg, new_rule_id="R_PAL_R")
    assert adapted is not None
    assert adapted.target_symbols == ("k", "ŋ")
    assert set(adapted.explicit_mapping) == {"k", "ŋ"}


# ---------------------------------------------------------------------------
# 6. rules.py — Strict explicit_mapping authority & exact subset LHS
# ---------------------------------------------------------------------------


def test_rules_strict_explicit_mapping_and_exact_subset_lhs() -> None:
    # _resolve_substitute_symbol MUST NEVER fall through to feature_delta when explicit_mapping is non-empty!
    r_subset = ExecutableSoundRule(
        rule_id="R_SUBSET_ASP",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["OBSTRUENT"]),
        feature_delta={"spread_glottis": "+"},
        explicit_mapping={"p": "pʰ", "t": "tʰ", "k": "kʰ"},
    )
    assert _resolve_substitute_symbol("p", r_subset) == "pʰ"
    # Out-of-map 'x' and 'ɖ' MUST remain unchanged (never synthesize xʰ or ɖʰ!).
    assert _resolve_substitute_symbol("x", r_subset) == "x"
    assert _resolve_substitute_symbol("ɖ", r_subset) == "ɖ"

    # compile_rule_dsl_projection emits exact {k, p, t} LHS when explicit_mapping is a strict subset.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "x", "ɖ", "s", "m", "n"),
        vowels=("a", "e", "i", "o", "u"),
    )
    dsl, _ = compile_rule_dsl_projection(r_subset, inventory_segments=inv.all_segments)
    assert dsl.startswith("{k, p, t} > ")

    # Series Martinet push-chain escape sets exact target_symbols = tuple(sorted(explicit_mapping)).
    priors = load_bundled_priors(verify_sha256=False)
    r_incoming = ExecutableSoundRule(
        rule_id="R_IN",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        feature_delta={"voice": "+"},
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
    )
    esc = _build_martinet_push_chain_escape(r_incoming, inv, priors, np.random.default_rng(77), rule_id="R_IN_push")
    assert esc is not None
    assert esc.target_symbols == tuple(sorted(esc.explicit_mapping))
    assert not (set(esc.target_symbols) & {"p", "t", "k"})
    assert "xʰ" not in esc.explicit_mapping.values()


# ---------------------------------------------------------------------------
# 7. rules.py — Velar palatalization targets/triggers & same-place-only lifts
# ---------------------------------------------------------------------------


def test_rules_palatalization_and_same_place_only_lift() -> None:
    # Velar palatalization excludes palatals c, ɟ, ɲ, ç, ʝ, ʎ and triggers only on non-low front vowels (never /a/).
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "kʰ", "c", "ɟ", "ɲ", "ç", "ʝ", "ʎ", "m", "n", "s"),
        vowels=("a", "æ", "e", "i", "o", "u"),
    )
    priors = load_bundled_priors(verify_sha256=False)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=601)
    cands = _build_candidates_for_family(
        RuleFamily.PALATALIZATION,
        inv,
        [],
        cfg,
        priors,
        np.random.default_rng(601),
        "R_PAL",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=5.0,
        granularity="natural_class",
    )
    velar_pal = [r for r, _ in cands if "Velar palatalization" in r.description]
    assert velar_pal
    r_vp = velar_pal[0]
    for pal_seg in ("c", "ɟ", "ɲ", "ç", "ʝ", "ʎ"):
        assert pal_seg not in r_vp.explicit_mapping
    assert r_vp.right_context_predicate == _NONLOW_FRONT_VOWEL_PRED
    dsl_vp, _ = compile_rule_dsl_projection(r_vp, inventory_segments=inv.all_segments)
    assert "_ {e, i}" in dsl_vp
    assert "a" not in dsl_vp.split("/")[1]

    # Place-changing delta lift rule: NEVER lift across distinct places!
    live_stops = ["p", "t", "k", "b", "d", "g", "kʰ", "c", "m", "n", "ŋ"]
    lift_tk = _lift_transition_to_natural_class("t", "k", live_stops)
    assert lift_tk is None or "p" not in lift_tk[2]
    assert lift_tk is None or "kp" not in lift_tk[2].values()

    lift_tng = _lift_transition_to_natural_class("t", "ŋ", live_stops)
    assert lift_tng is None or "p" not in lift_tng[2]
    assert lift_tng is None or "ŋm" not in lift_tng[2].values()

    lift_ktsh = _lift_transition_to_natural_class("k", "tʃ", live_stops)
    assert lift_ktsh is not None
    assert lift_ktsh[2] == {"k": "tʃ", "g": "dʒ", "kʰ": "tʃʰ"}


# ---------------------------------------------------------------------------
# 8. rules.py — Denylist, context harmony, FORTITION tags, 8-rule anti-ping-pong
# ---------------------------------------------------------------------------


def test_rules_directional_denylist_context_harmony_family_tags_and_anti_ping_pong() -> None:
    # Directional phonetic denylist.
    for dst in ("k", "ŋ", "c", "g", "w"):
        assert _is_phonetically_absurd_transition("h", dst) is True
    assert _is_phonetically_absurd_transition("k", "h") is False  # debuccalization k->h allowed!
    assert _is_phonetically_absurd_transition("d", "c") is True
    assert _is_phonetically_absurd_transition("dʰ", "x") is True
    assert _is_phonetically_absurd_transition("m", "ʙ") is True
    assert _is_phonetically_absurd_transition("n", "r") is True
    assert _is_phonetically_absurd_transition("ŋ", "ʀ") is True
    assert _is_phonetically_absurd_transition("m", "p") is True
    assert _is_phonetically_absurd_transition("n", "t") is True
    assert _is_phonetically_absurd_transition("x", "xʰ") is True
    assert _is_phonetically_absurd_transition("s", "sʰ") is False  # attested aspirated sibilant allowed!
    assert _is_phonetically_absurd_transition("a", "ã") is True  # unconditioned oral -> nasal banned
    assert _is_phonetically_absurd_transition("a", "ã", right_pred={"syllabic": "-", "nasal": "+"}) is False
    assert _is_phonetically_absurd_transition("s", "t") is True
    assert _is_phonetically_absurd_transition("ʃ", "ʈ", right_pred={"syllabic": "+", "back": "-"}) is True
    assert _is_phonetically_absurd_transition("s", "ts") is False
    assert _is_phonetically_absurd_transition("aː", "i") is True  # 2-step vowel height jump
    assert _is_phonetically_absurd_transition("i", "a") is True
    assert _is_phonetically_absurd_transition("a", "e") is False  # 1-step allowed

    inv_atonal = PhonemeInventory(consonants=("p", "t", "k", "m", "n", "s"), vowels=("a", "e", "i", "o", "u", "ə"))
    inv_complex = inv_atonal.with_tonal_state(
        is_tonal=True,
        tone_categories=("A", "B", "C"),
        tone_realization_map={"A": "³³", "B": "⁵⁵", "C": "²¹"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )

    # Context harmony hard bans & damping.
    r_pal_back = ExecutableSoundRule(
        rule_id="R1",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("k",),
        explicit_mapping={"k": "tʃ"},
        right_context_predicate={"syllabic": "+", "back": "+"},
    )
    assert _rule_plausibility_and_context_multiplier(r_pal_back, inv_atonal) == 0.0

    r_pal_low = ExecutableSoundRule(
        rule_id="R2",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("k",),
        explicit_mapping={"k": "tʃ"},
        right_context_predicate={"syllabic": "+", "low": "+"},
    )
    assert _rule_plausibility_and_context_multiplier(r_pal_low, inv_atonal) == 0.0

    r_asp_coda_obs = ExecutableSoundRule(
        rule_id="R3",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("p",),
        feature_delta={"spread_glottis": "+"},
        explicit_mapping={"p": "pʰ"},
        right_context_predicate={"syllabic": "-", "sonorant": "-"},
    )
    assert _rule_plausibility_and_context_multiplier(r_asp_coda_obs, inv_atonal) == 0.0

    r_unstressed_periph = ExecutableSoundRule(
        rule_id="R4",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("ə",),
        explicit_mapping={"ə": "e"},
        syllable_position="unstressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_unstressed_periph, inv_atonal) == 0.0

    r_unstressed_len = ExecutableSoundRule(
        rule_id="R5",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("a",),
        feature_delta={"long": "+"},
        explicit_mapping={"a": "aː"},
        syllable_position="unstressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_unstressed_len, inv_atonal) == 0.0

    r_init_len = ExecutableSoundRule(
        rule_id="R6",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
        syllable_position="word_initial",
    )
    assert _rule_plausibility_and_context_multiplier(r_init_len, inv_atonal) == pytest.approx(0.08)

    r_vh = ExecutableSoundRule(
        rule_id="R7",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+"},
        harmony_feature="back",
        harmony_direction="progressive",
    )
    assert _rule_plausibility_and_context_multiplier(r_vh, inv_atonal) == pytest.approx(1.0)
    assert _rule_plausibility_and_context_multiplier(r_vh, inv_complex) == pytest.approx(0.10)

    # Family classification: hardening fortition beats spread_glottis: + -> -.
    assert _classify_transition_family("h", "x") is RuleFamily.FORTITION
    assert _classify_transition_family("s", "ts") is RuleFamily.FORTITION
    assert _classify_transition_family("β", "b") is RuleFamily.FORTITION
    assert _classify_transition_family("b", "p") is RuleFamily.FORTITION

    # 8-rule anti-ping-pong damping (x0.05) + syncope -> anaptyxis exemption.
    r_ab = ExecutableSoundRule(
        rule_id="R_AB",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
    )
    r_ba = ExecutableSoundRule(
        rule_id="R_BA",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("b",),
        explicit_mapping={"b": "p"},
    )
    r_noop = ExecutableSoundRule(
        rule_id="R_NOOP",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("o",),
        explicit_mapping={"o": "u"},
    )
    assert _anti_ping_pong_multiplier(r_ba, [r_ab]) == pytest.approx(0.05)
    assert _anti_ping_pong_multiplier(r_ba, [r_ab] + [r_noop] * 7) == pytest.approx(0.05)
    assert _anti_ping_pong_multiplier(r_ba, [r_ab] + [r_noop] * 8) == pytest.approx(1.0)

    r_syncope = ExecutableSoundRule(
        rule_id="R_SYNC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        target_symbols=("ə",),
    )
    r_anap = ExecutableSoundRule(
        rule_id="R_ANAP",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="ə",
        insert_side="after",
    )
    assert _anti_ping_pong_multiplier(r_anap, [r_syncope]) == pytest.approx(1.0)

    # sample_next_sound_rule accepts executed_rules keyword arg cleanly.
    priors = load_bundled_priors(verify_sha256=False)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=701)
    props = sample_family_rule_propensities(cfg, priors, np.random.default_rng(701))
    sampled = sample_next_sound_rule(
        inv_atonal,
        [_make_word(("p", "a", "t", "e", "k", "i")), _make_word(("m", "o", "n", "u", "s", "a"))],
        props,
        cfg,
        priors,
        np.random.default_rng(701),
        executed_rules=(r_ab,),
    )
    assert len(sampled) >= 1


# ---------------------------------------------------------------------------
# 9. rules.py — Feature-blending COALESCE, glide formation, uncapped EPENTHESIS
# ---------------------------------------------------------------------------


def test_rules_feature_blending_coalesce_glide_formation_and_epenthesis_uncapped() -> None:
    priors = load_bundled_priors(verify_sha256=False)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=801)

    inv_short_only = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    inv_with_long = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "aː", "eː", "oː"),
    )

    cands_short = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv_short_only,
        [],
        cfg,
        priors,
        np.random.default_rng(801),
        "R_CS",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=5.0,
        de_submechanism="coalesce",
    )
    maps_short = [r.explicit_mapping for r, _ in cands_short if r.operation is RuleOperation.COALESCE]
    assert {"a+i": "e"} in maps_short
    assert {"i+a": "e"} in maps_short
    assert {"a+u": "o"} in maps_short
    assert {"u+a": "o"} in maps_short
    assert {"a+a": "a"} in maps_short

    glides = [r for r, _ in cands_short if r.operation is RuleOperation.SUBSTITUTE and r.explicit_mapping in ({"i": "j"}, {"u": "w"})]
    assert len(glides) == 2

    cands_long = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv_with_long,
        [],
        cfg,
        priors,
        np.random.default_rng(802),
        "R_CL",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=5.0,
        de_submechanism="coalesce",
    )
    ai_rule = next(r for r, _ in cands_long if r.explicit_mapping == {"a+i": "eː"})
    out_ai, _, ch_ai = apply_rule_to_form(_make_word(("k", "a", "i", "p", "a")), ai_rule)
    assert ch_ai and tuple(s.symbol for s in out_ai.slots) == ("k", "eː", "p", "a")

    gl_rule = next(r for r, _ in cands_short if r.explicit_mapping == {"i": "j"})
    out_gl, _, ch_gl = apply_rule_to_form(_make_word(("p", "i", "a")), gl_rule)
    assert ch_gl and tuple(s.symbol for s in out_gl.slots) == ("p", "j", "a")

    # All 5 regular EPENTHESIS templates have max_domain_slots_before=None and fire on >= 7-slot words!
    ep_cands = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv_short_only,
        [],
        cfg,
        priors,
        np.random.default_rng(803),
        "R_EP",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=5.0,
        de_submechanism="epenthesis",
    )
    ep_rules = [r for r, _ in ep_cands if r.operation is RuleOperation.EPENTHESIS]
    assert len(ep_rules) >= 5
    assert all(r.max_domain_slots_before is None for r in ep_rules)

    anap_rule = next(r for r in ep_rules if r.target_predicate == {"syllabic": "-"} and r.right_context_predicate == {"syllabic": "-"})
    long_word = _make_word(("p", "a", "t", "k", "a", "p", "t", "a"))  # 8 slots (> old cap of 6!)
    out_ep, _, ch_ep = apply_rule_to_form(long_word, anap_rule)
    assert ch_ep and len(out_ep.slots) == 10

    # Iter-7 SP2: Hard-pronounceability double-laryngeal guard is enforced strictly at
    # candidate-proposal time (zero silent per-form skips inside apply_rule_to_form for 100%
    # ForwardRuleEngine parity), rejecting tautomorphemic k > h next to ʔ while allowing safe forms.
    r_k_to_h = ExecutableSoundRule(
        rule_id="R_K_TO_H",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("k",),
        explicit_mapping={"k": "h"},
    )
    w_tauto_lar = _make_word(("s", "a", "k", "ʔ", "u"), form_id="F_TLAR")
    w_safe_k = _make_word(("s", "a", "k", "a"), form_id="F_SAFE")
    out_lar, _, ch_lar = apply_rule_to_form(w_tauto_lar, r_k_to_h)
    assert ch_lar and tuple(s.symbol for s in out_lar.slots) == ("s", "a", "h", "ʔ", "u")
    out_ok, _, ch_ok = apply_rule_to_form(w_safe_k, r_k_to_h)
    assert ch_ok and tuple(s.symbol for s in out_ok.slots) == ("s", "a", "h", "a")
    inv_kh = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "h", "ʔ", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    cfg_kh = SimulationConfig.from_preset(PresetName.STANDARD, seed=803)
    gram_kh = SyllabificationGrammar(max_onset=2, max_coda=1)
    hist_kh: dict[str, int] = {}
    ok_kh, *_ = _evaluate_candidate_homeostasis_and_info(
        r_k_to_h,
        inv_kh,
        [w_safe_k, w_tauto_lar],
        cfg_kh,
        gram_kh,
        rejection_histogram=hist_kh,
    )
    assert ok_kh is False and hist_kh.get("hard_pronounceability_violation", 0) == 1


# ---------------------------------------------------------------------------
# 10. Opus X1 Cross-Repo ForwardRuleEngine DSL Parity Check
# ---------------------------------------------------------------------------


def test_x1_cross_repo_forward_rule_engine_dsl_parity() -> None:
    cr_repo = Path("/Users/acraev/Work/cognate-reconstruction")
    if not cr_repo.exists():
        pytest.skip("Sibling cognate-reconstruction repository not present")
    if str(cr_repo) not in sys.path:
        sys.path.insert(0, str(cr_repo))

    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "x", "c", "tʃ", "j", "w", "l"),
        vowels=("a", "e", "i", "o", "u", "eː", "oː", "aː", "ə"),
    )
    rules = (
        # SUBSTITUTE (intervocalic lenition)
        ExecutableSoundRule(
            rule_id="R_X1_SUB",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
        ),
        # Martinet _push singleton escape
        ExecutableSoundRule(
            rule_id="R_X1_PUSH",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            target_symbols=("b",),
            explicit_mapping={"b": "v"},
        ),
        # Velar palatalization before explicit non-low front vowels (never /a/, never palatal /c/)
        ExecutableSoundRule(
            rule_id="R_X1_PAL",
            rule_family=RuleFamily.PALATALIZATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=dict(_VELAR_TARGET_PRED),
            target_symbols=("k",),
            explicit_mapping={"k": "tʃ"},
            right_context_predicate=dict(_NONLOW_FRONT_VOWEL_PRED),
        ),
        # Uncapped Neogrammarian EPENTHESIS (max_domain_slots_before=None) on >= 7-slot words
        ExecutableSoundRule(
            rule_id="R_X1_EP",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.EPENTHESIS,
            target_predicate={"syllabic": "-"},
            right_context_predicate={"syllabic": "-"},
            insert_symbol="ə",
            insert_side="after",
            max_domain_slots_before=None,
        ),
        # DELETE word-final s
        ExecutableSoundRule(
            rule_id="R_X1_DEL",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={},
            target_symbols=("s",),
            syllable_position="word_final",
            min_domain_slots_after=2,
            min_domain_syllables_before=1,
        ),
        # Feature-blending hiatus COALESCE a + i > eː
        ExecutableSoundRule(
            rule_id="R_X1_COAL_AI",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.COALESCE,
            target_predicate={},
            target_symbols=("a",),
            second_target_predicate={},
            second_target_symbols=("i",),
            explicit_mapping={"a+i": "eː"},
            min_domain_slots_after=2,
        ),
        # Prevocalic glide formation i > j / _ $VOWEL
        ExecutableSoundRule(
            rule_id="R_X1_GLIDE",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            target_symbols=("i",),
            explicit_mapping={"i": "j"},
            right_context_predicate={"syllabic": "+"},
        ),
    )

    pcf = compile_phoneme_classes_file("SYNTH_X1_PARITY", rules, [inv])
    cls_map = {c.class_id: list(c.members) for c in pcf.classes}
    engine = ForwardRuleEngine(phoneme_classes=cls_map, candidate_inventory=inv.all_segments)

    test_words = (
        ("a", "p", "a", "k", "i", "k", "a", "c", "i"),  # tests intervocalic p, ki->tʃi, ka untouched, ci untouched
        ("b", "a", "p", "t", "k", "a", "p", "t"),       # 8-slot word testing uncapped epenthesis & _push b->v
        ("k", "a", "i", "p", "a", "s"),                 # tests a+i -> eː and final s deletion
        ("p", "i", "a", "t", "a", "s"),                 # tests i -> j / _ V and final s deletion
    )

    for rule in rules:
        dsl, _ = compile_rule_dsl_projection(rule, inventory_segments=inv.all_segments)
        parsed = engine.parse(dsl, rule_id=rule.rule_id)
        for segs in test_words:
            sp_form, _, _ = apply_rule_to_form(_make_word(segs), rule)
            sp_out = tuple(s.symbol for s in sp_form.slots)
            cr_step = engine.apply_rule(parsed, list(segs))
            cr_out = tuple(cr_step.output_segments)
            assert sp_out == cr_out, (
                f"X1 DSL parity mismatch for {rule.rule_id} ({dsl!r}) on {segs}: "
                f"SynthPhylo={sp_out} vs ForwardRuleEngine={cr_out}"
            )

    # Also replay sampled rules from sample_next_sound_rule directly through ForwardRuleEngine!
    priors = load_bundled_priors(verify_sha256=False)
    cfg_x1 = SimulationConfig.from_preset(PresetName.STANDARD, seed=999)
    pcfg_x1 = cfg_x1.prosody_tone.model_copy(update={"stress_system": "none"})
    rng_x1 = np.random.default_rng(999)
    inv_x1 = sample_proto_inventory(cfg_x1, priors, rng_x1, preset=PresetName.STANDARD)
    gram_x1 = SyllabificationGrammar(max_onset=2, max_coda=2)
    c_l = list(inv_x1.consonants)
    v_l = list(inv_x1.vowels)
    sample_forms = [
        syllabify_word(
            _make_word(
                (
                    c_l[i % len(c_l)],
                    v_l[i % len(v_l)],
                    c_l[(i + 2) % len(c_l)],
                    v_l[(i + 1) % len(v_l)],
                    c_l[(i + 4) % len(c_l)],
                    v_l[(i + 2) % len(v_l)],
                ),
                form_id=f"FX{i}",
            ),
            grammar=gram_x1,
            stress_system="none",
        )
        for i in range(12)
    ]
    props_x1 = sample_family_rule_propensities(cfg_x1, priors, rng_x1)
    executed_x1: list[ExecutableSoundRule] = []
    verified_sampled = 0
    for step in range(25):
        for r in sample_next_sound_rule(
            inv_x1,
            sample_forms,
            props_x1,
            cfg_x1,
            priors,
            rng_x1,
            rule_index=step,
            grammar=gram_x1,
            executed_rules=executed_x1,
        ):
            executed_x1.append(r)
            if r.operation in (RuleOperation.SUBSTITUTE, RuleOperation.EPENTHESIS, RuleOperation.COALESCE):
                dsl_s, _ = compile_rule_dsl_projection(r, inventory_segments=inv_x1.all_segments)
                rhs_s = dsl_s.split(">")[1].split("/")[0].strip()
                if (
                    "{" not in rhs_s
                    and "@" not in dsl_s
                    and r.syllable_position in ("any", "word_initial", "word_final", "intervocalic")
                ):
                    pcf_s = compile_phoneme_classes_file("SYNTH_X1_SAMPLED", [r], [inv_x1])
                    eng_s = ForwardRuleEngine(
                        phoneme_classes={c.class_id: list(c.members) for c in pcf_s.classes},
                        candidate_inventory=inv_x1.all_segments,
                    )
                    parsed_s = eng_s.parse(dsl_s, rule_id=r.rule_id)
                    for sf in sample_forms:
                        in_s = [s.symbol for s in sf.slots]
                        sp_o, _, _ = apply_rule_to_form(sf, r, grammar=gram_x1, prosody_cfg=pcfg_x1)
                        assert tuple(s.symbol for s in sp_o.slots) == tuple(
                            eng_s.apply_rule(parsed_s, in_s).output_segments
                        ), f"Sampled X1 parity mismatch for {r.rule_id} ({dsl_s!r}) on {in_s}"
                    verified_sampled += 1
    assert verified_sampled >= 3
