"""Iteration-3 Slice-A unit & cross-repo parity tests for RC1, RC2, and RC3.

Covers:
- RC1: Strict same-major-manner class invariance & pruning DSL parity, accurate family/description
  sync, universal `is_articulatory_step_plausible` pathway validator, Martinet `_push` non-crossing
  vowel & sonorant escape guards, upgraded `validate_post_rule_inventory_floors` with grandfathering,
  and coherent `N00` proto-inventory initialization.
- RC2: Closed-inventory tone invariant (`snap_tone_to_active_inventory`), Goldsmith floating-tone
  redocking, tone sandhi, entering-tone redistribution on coda loss / smooth->checked on apocope,
  `SYLLABLE_PRIVATIVE` hygiene, Gedney pitch polarity & Series-1 implosives, and `TONAL_SINOSPHERE`
  anaptyxis + apocope coda canon guards.
- RC3: Unidirectional explicit-trigger `VOWEL_HARMONY` and exact `@onset` `REGISTROGENESIS_ONSET`
  DSL + execution parity against `cognate_reconstruction.rules.forward_engine.ForwardRuleEngine`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.schemas import (
    AffixTonePolicy,
    BoundarySlot,
    Morph,
    MorphRole,
    PhonologyConfig,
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
from conlang_cognate_generation.phonology.features import (
    STANDARD_NATURAL_CLASSES,
    get_feature_vector,
    is_disallowed_exotic_synthesis,
)
from conlang_cognate_generation.phonology.inventory import (
    PhonemeInventory,
    _classify_rare_secondary_series,
    _is_geminate_glide_or_lateral,
    _is_geminate_stop,
    sample_proto_inventory,
)
from conlang_cognate_generation.phonology.prosody import (
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis,
    apply_onset_registrogenesis_to_form,
    build_registrogenesis_onset_mapping,
    build_stage2_tone_map,
    _mean_chao_pitch,
    devoice_obstruent_for_registrogenesis,
    enforce_tone_domain_invariants,
    reconcile_checked_tones_on_form,
    resolve_floating_tones_on_deletion,
    snap_tone_to_active_inventory,
)
from conlang_cognate_generation.phonology.rules import (
    SINOSPHERE_ALLOWED_CODAS,
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _build_martinet_push_chain_escape,
    _evaluate_candidate_homeostasis_and_info,
    _lift_transition_to_natural_class,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    apply_vowel_harmony_to_symbols,
    classify_rule_family_from_mapping,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    major_manner_class,
    regenerate_rule_dsl_and_description,
    to_chronological_rule_truth,
    validate_post_rule_inventory_floors,
    vowel_harmony_trigger_pole,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar, syllabify_word
from conlang_cognate_generation.priors import load_bundled_priors


def _make_word(
    symbols: tuple[str, ...],
    *,
    form_id: str = "F_TEST",
    variety_id: str = "N00",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[tuple[int, str], ...] = (),
    morph_splits: tuple[tuple[int, int, str, MorphRole], ...] = (),
    stress_system: str = "none",
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    slots = []
    for i, sym in enumerate(symbols):
        mid = "m_root"
        for lo, hi, m_id, _ in morph_splits:
            if lo <= i < hi:
                mid = m_id
                break
        slots.append(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id=mid))
    if morph_splits:
        morphs = tuple(
            Morph(morph_id=m_id, etymon_id=f"ETY_{m_id}", role=role)
            for _lo, _hi, m_id, role in morph_splits
        )
    else:
        morphs = (Morph(morph_id="m_root", etymon_id="ETY_0", role=MorphRole.ROOT),)
    b_marks = tuple(BoundarySlot(after_slot_index=idx, symbol=sym) for idx, sym in boundaries)  # type: ignore[arg-type]
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id="CONCEPT_001",
        etymon_id="ETY_0",
        cell_id="citation",
        slots=tuple(slots),
        morphs=morphs,
        boundaries=b_marks,
        tones=tones,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(), stress_system=stress_system)


# ============================================================================
# RC1: Same-Manner Class Invariance, Articulatory Validator, _push, Floors, N00
# ============================================================================


def test_rc1_same_manner_class_invariance_pruning_and_family_labels() -> None:
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "sʼ", "z", "ʃ", "r", "l", "f", "θ"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. Mixed-manner rules ($CORONAL affrication; lateralization across nasal/fricative/stop)
    #    MUST be rejected by _rule_plausibility_and_context_multiplier.
    r_cor_aff = ExecutableSoundRule(
        rule_id="R_COR_MIX",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["CORONAL"]),
        feature_delta={"delayed_release": "+", "strident": "+"},
        explicit_mapping={"d": "dz", "s": "ts", "t": "ts", "ʃ": "tʃ"},
    )
    assert _rule_plausibility_and_context_multiplier(r_cor_aff, inv) == 0.0

    r_lat_mix1 = ExecutableSoundRule(
        rule_id="R_LAT_MIX1",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["CORONAL"]),
        feature_delta={"lateral": "+"},
        explicit_mapping={"n": "l", "s": "ɬ", "sʼ": "ɬʼ", "z": "ɮ"},
    )
    assert _rule_plausibility_and_context_multiplier(r_lat_mix1, inv) == 0.0

    r_lat_mix2 = ExecutableSoundRule(
        rule_id="R_LAT_MIX2",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["CORONAL"]),
        feature_delta={"lateral": "+"},
        explicit_mapping={"r": "l", "s": "ɬ", "t": "tɬ"},
    )
    assert _rule_plausibility_and_context_multiplier(r_lat_mix2, inv) == 0.0

    # Lifting NEVER mixes distinct major manner classes.
    assert _lift_transition_to_natural_class("r", "l", list(inv.consonants)) is None
    assert _lift_transition_to_natural_class("s", "ts", list(inv.consonants)) is None

    # 2. Adapting a pruned / manner-partitioned class rule projects strictly explicit {a, b} > {c, d}
    #    (NEVER $CLASS > \1[+delta] after pruning!).
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=11)
    r_donor_mixed = ExecutableSoundRule(
        rule_id="R_DONOR_MIX",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["OBSTRUENT"]),
        feature_delta={"voice": "+"},
        syllable_position="intervocalic",
        explicit_mapping={"p": "b", "t": "d", "k": "g", "s": "z", "f": "v"},
    )
    recip_inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "f", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )
    adapted = adapt_rule_for_recipient_branch(r_donor_mixed, recip_inv, cfg, new_rule_id="R_ADAPT_MANNER")
    assert adapted is not None
    assert len({major_manner_class(k) for k in adapted.explicit_mapping}) == 1
    assert adapted.target_symbols == tuple(sorted(adapted.explicit_mapping))
    dsl_ad, refs_ad = compile_rule_dsl_projection(adapted, inventory_segments=recip_inv.all_active_segments)
    assert dsl_ad.startswith("{")
    assert "$OBSTRUENT" not in dsl_ad
    assert "OBSTRUENT" not in refs_ad

    # 3. Pure manner-preserving secondary palatalization {k, g, ŋ} > {kʲ, gʲ, ŋʲ} / _ front remains allowed.
    r_sec_pal = ExecutableSoundRule(
        rule_id="R_SEC_PAL",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+", "back": "+", "high": "+"},
        feature_delta={"back": "0"},
        target_symbols=("g", "k", "ŋ"),
        explicit_mapping={"g": "gʲ", "k": "kʲ", "ŋ": "ŋʲ"},
        right_context_predicate={"syllabic": "+", "back": "-", "low": "-"},
    )
    assert _rule_plausibility_and_context_multiplier(r_sec_pal, inv) > 0.0

    # 4. Accurate rule_family and description regeneration (no mislabeling as lenition/palatalization).
    r_devoice = ExecutableSoundRule(
        rule_id="R_DEV",
        rule_family=RuleFamily.LENITION,  # intentionally wrong initial label
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"]),
        explicit_mapping={"b": "p", "d": "t", "g": "k"},
        syllable_position="word_final",
        description="Wrongly labeled lenition",
    )
    assert classify_rule_family_from_mapping(r_devoice) is RuleFamily.FORTITION
    synced_dev, _, _ = regenerate_rule_dsl_and_description(r_devoice)
    assert synced_dev.rule_family is RuleFamily.FORTITION
    assert "lenition" not in synced_dev.description.lower()

    r_uvular = ExecutableSoundRule(
        rule_id="R_UV",
        rule_family=RuleFamily.PALATALIZATION,  # intentionally wrong
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["STOP"]),
        explicit_mapping={"k": "q", "g": "ɢ"},
    )
    assert classify_rule_family_from_mapping(r_uvular) is RuleFamily.FORTITION
    synced_uv, _, _ = regenerate_rule_dsl_and_description(r_uvular)
    assert synced_uv.rule_family is RuleFamily.FORTITION
    assert "palatalization" not in synced_uv.description.lower()

    r_vel_front = ExecutableSoundRule(
        rule_id="R_VF",
        rule_family=RuleFamily.PALATALIZATION,  # intentionally wrong
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["STOP"]),
        explicit_mapping={"q": "k", "ɢ": "g"},
    )
    assert classify_rule_family_from_mapping(r_vel_front) is not RuleFamily.PALATALIZATION
    assert classify_rule_family_from_mapping(r_vel_front) is not RuleFamily.LENITION


def test_rc1_universal_articulatory_pathway_validator() -> None:
    front_v = {"syllabic": "+", "back": "-", "low": "-"}
    round_v = {"syllabic": "+", "round": "+"}
    nasal_c = {"syllabic": "-", "nasal": "+"}
    any_v = {"syllabic": "+"}
    vcd_c = {"syllabic": "-", "voice": "+"}

    # (a) Sibilant stopping/affrication banned everywhere except post-nasal N _
    #     (for non-same-manner retroflex `ʃ > ʈ`, pass existing retroflex inventory per Iter-18 SP-18.1b).
    retro_inv = ("p", "t", "ɖ", "ʃ", "s", "z")
    for src, dst in (("s", "t"), ("s", "ts"), ("ʃ", "ʈ"), ("ʃ", "tʃ"), ("z", "d"), ("z", "dz")):
        assert is_articulatory_step_plausible(src, dst, inventory_segments=retro_inv) is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_initial", inventory_segments=retro_inv) is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="intervocalic", inventory_segments=retro_inv) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=front_v, inventory_segments=retro_inv) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal_c, inventory_segments=retro_inv) is True

    # (b) Word-initial fricative-to-stop hardening banned.
    for src, dst in (("f", "p"), ("s", "t"), ("x", "k"), ("ɸ", "p"), ("ʃ", "t"), ("χ", "q")):
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_initial") is False

    # (c) Spontaneous +lateral synthesis banned on stops/fricatives/nasals; COALESCE s+l>ɬ & r>l & d>l/V_V legal.
    for src, dst in (("t", "tɬ"), ("s", "ɬ"), ("z", "ɮ"), ("sʼ", "ɬʼ"), ("ʈ", "l"), ("n", "l")):
        assert is_articulatory_step_plausible(src, dst) is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="intervocalic") is False
    assert is_articulatory_step_plausible("s", "ɬ", operation=RuleOperation.COALESCE) is True
    assert is_articulatory_step_plausible("r", "l") is True
    assert is_articulatory_step_plausible("ɾ", "l") is True
    assert is_articulatory_step_plausible("d", "l") is False
    assert is_articulatory_step_plausible("d", "l", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("d", "l", syllable_pos="intervocalic") is True

    # (d) Dorsal -> coronal sibilant/affricate strictly requires front/palatal trigger.
    for src, dst in (("k", "ts"), ("k", "tʃ"), ("k", "s"), ("k", "ʃ"), ("g", "dz"), ("g", "dʒ"), ("g", "z"), ("g", "ʒ"), ("x", "ʃ"), ("ɣ", "ʒ")):
        assert is_articulatory_step_plausible(src, dst) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=front_v) is True

    # (e) Consonant -> glide (j, w) pathways.
    for src, dst in (("h", "j"), ("ʔ", "j"), ("f", "j"), ("s", "j"), ("h", "w"), ("ʔ", "w"), ("p", "w"), ("pː", "wː")):
        assert is_articulatory_step_plausible(src, dst) is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="intervocalic") is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="coda") is False
    assert is_articulatory_step_plausible("b", "w") is False
    assert is_articulatory_step_plausible("b", "w", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("β", "w") is False
    assert is_articulatory_step_plausible("β", "w", syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("v", "w", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("ɣ", "j", syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("l", "w", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("l", "j", syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("l", "w") is False
    assert is_articulatory_step_plausible("bː", "wː", syllable_pos="intervocalic") is False

    # (f) Non-labialized dorsal -> labial banned; labialized/θ->f/x->f/_[+round] legal.
    for src, dst in (("gʰ", "f"), ("kʰ", "f"), ("g", "v"), ("k", "f")):
        assert is_articulatory_step_plausible(src, dst) is False
    assert is_articulatory_step_plausible("kʷ", "p") is True
    assert is_articulatory_step_plausible("θ", "f") is True
    assert is_articulatory_step_plausible("x", "f", right_ctx=round_v) is True

    # (g) Word-final glide-to-obstruent fortition banned; word-initial glide fortition allowed.
    for src, dst in (("j", "tʃ"), ("w", "p"), ("w", "b"), ("w", "k"), ("w", "g")):
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_final") is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="coda") is False
    assert is_articulatory_step_plausible("j", "dʒ", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("w", "gʷ", syllable_pos="word_initial") is True

    # (h) Spontaneous ejection, implosive-to-ejective devoicing, and prenasalized aspirated synthesis banned.
    assert is_articulatory_step_plausible("ts", "tsʼ") is False
    assert is_articulatory_step_plausible("t", "tʼ") is False
    assert is_articulatory_step_plausible("ɓ", "pʼ") is False
    assert is_articulatory_step_plausible("ɗ", "tʼ") is False
    assert is_disallowed_exotic_synthesis("ɓ", "pʼ") is True
    assert is_disallowed_exotic_synthesis("ɗ", "tʼ") is True
    assert is_disallowed_exotic_synthesis("ⁿd", "ⁿtʰ") is True
    assert is_articulatory_step_plausible("ɓ", "b") is True
    assert is_articulatory_step_plausible("ɗ", "d") is True

    # (i) Vowel-quality-conditioned voicing & voiced-stop-less unconditioned t>d banned.
    for src, dst in (("f", "v"), ("s", "z"), ("θ", "ð")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=front_v) is False
        assert is_articulatory_step_plausible(src, dst, syllable_pos="intervocalic") is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal_c) is True
        assert is_articulatory_step_plausible(src, dst, right_ctx=vcd_c) is True
    assert is_articulatory_step_plausible("t", "d", inventory_segments=("p", "t", "k", "m", "n", "s")) is False
    assert is_articulatory_step_plausible("t", "d", left_ctx=any_v, right_ctx=any_v) is True

    # (j) Unconditioned single-vowel lengthening, @unstressed e>o, w>b/_front, and #ŋ>ʎ banned.
    assert is_articulatory_step_plausible("o", "oː") is False
    assert is_articulatory_step_plausible("y", "yː") is False
    assert is_articulatory_step_plausible("o", "oː", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("e", "o", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("e", "o", syllable_pos="unstressed", right_ctx=round_v) is True
    assert is_articulatory_step_plausible("w", "b", right_ctx=front_v) is False
    assert is_articulatory_step_plausible("w", "b") is False
    assert is_articulatory_step_plausible("w", "b", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("ŋ", "ʎ", syllable_pos="word_initial") is False


def test_rc1_martinet_push_chain_guards() -> None:
    priors = load_bundled_priors()
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "h", "l", "l̥", "r", "ɾ", "j", "w"),
        vowels=("a", "e", "ɛ", "i", "o", "u", "ə"),
    )

    # 1. Vowel push-chain: e > i MUST NEVER push i > ɛ / e / a (leapfrogging incoming e > i).
    r_e_to_i = ExecutableSoundRule(
        rule_id="R_E_TO_I",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "back": "-", "high": "-", "low": "-"},
        feature_delta={"high": "+"},
        target_symbols=("e",),
        explicit_mapping={"e": "i"},
    )
    for seed in range(30):
        esc = _build_martinet_push_chain_escape(r_e_to_i, inv, priors, np.random.default_rng(seed), f"R_ESC_{seed}")
        if esc is None:
            continue
        if esc.operation is RuleOperation.SUBSTITUTE:
            dst = esc.explicit_mapping.get("i")
            assert dst not in ("ɛ", "e", "æ", "a", "ə"), f"Vowel leapfrog i > {dst} ahead of e > i!"
        else:
            assert esc.operation is RuleOperation.SPLIT
            assert esc.split_outputs is not None and esc.split_outputs[1] == "j"

    # 2. Sonorant push-chain: r > l and l̥ > l MUST NEVER push l > h or l > ɬ.
    for r_in in (
        ExecutableSoundRule(
            rule_id="R_R_TO_L",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "vibrant": "+"},
            target_symbols=("r",),
            explicit_mapping={"r": "l"},
        ),
        ExecutableSoundRule(
            rule_id="R_L0_TO_L",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "lateral": "+", "voice": "-"},
            target_symbols=("l̥",),
            explicit_mapping={"l̥": "l"},
        ),
    ):
        for seed in range(30):
            esc_l = _build_martinet_push_chain_escape(r_in, inv, priors, np.random.default_rng(seed), f"R_L_ESC_{seed}")
            if esc_l is None:
                continue
            dst_l = esc_l.explicit_mapping.get("l")
            assert dst_l not in ("h", "ɦ", "ʔ", "ɬ", "ɮ"), f"Forbidden sonorant push l > {dst_l}!"
            assert dst_l in {"ɾ", "j", "w", "ʎ", "ɭ"}


def test_rc1_post_rule_inventory_floors_and_grandfathering() -> None:
    from conlang_cognate_generation.phonology.rules import score_typology_tail

    base_pre = frozenset({"p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "h", "a", "e", "i", "o", "u"})

    # 1. Coronal stop span: Tier-(b) soft penalty (mult < 1.0) & strict_tail=True hard reject (escapes/areal).
    ok, reason = validate_post_rule_inventory_floors(base_pre - {"t", "d"}, base_pre, strict_tail=True)
    assert not ok and "no_coronal_oral_stops" in reason
    mult_c0, tags_c0 = score_typology_tail(base_pre - {"t", "d"}, base_pre)
    assert 0.0 < mult_c0 < 1.0 and "no_coronal_oral_stops" in tags_c0
    ok, reason = validate_post_rule_inventory_floors(base_pre - {"t"}, base_pre, strict_tail=True)
    assert not ok and "no_voiceless_coronal_stop" in reason
    # Grandfathered if pre already lacked /t/:
    pre_no_t = base_pre - {"t"}
    ok_gf, _ = validate_post_rule_inventory_floors(pre_no_t, pre_no_t, strict_tail=True)
    assert ok_gf

    # 2. Dorsal stop span: Tier-(b) soft penalty & strict_tail=True hard reject.
    ok, reason = validate_post_rule_inventory_floors(base_pre - {"k", "g"}, base_pre, strict_tail=True)
    assert not ok and "no_dorsal_oral_stops" in reason
    ok, reason = validate_post_rule_inventory_floors(base_pre - {"k"}, base_pre, strict_tail=True)
    assert not ok and "no_voiceless_dorsal_stop" in reason

    # 3. Labial stop or /f/ tier: p/b -> w rejected under strict_tail=True; keeping /f/ passes; β-only soft-penalized.
    ok, reason = validate_post_rule_inventory_floors((base_pre - {"p", "b"}) | {"w"}, base_pre, strict_tail=True)
    assert not ok and "no_labial_obstruents" in reason
    ok_beta, reason_beta = validate_post_rule_inventory_floors((base_pre - {"p", "b"}) | {"β"}, base_pre, strict_tail=True)
    assert not ok_beta and "no_plain_labial_stop_or_f" in reason_beta
    ok_f, _ = validate_post_rule_inventory_floors((base_pre - {"p", "b"}) | {"f"}, base_pre, strict_tail=True)
    assert ok_f

    # 4. Short low vowel tier: soft penalty & strict_tail=True reject (grandfathered if pre lacked one).
    ok, reason = validate_post_rule_inventory_floors((base_pre - {"a"}) | {"ɔ", "ɛ", "ø", "y"}, base_pre, strict_tail=True)
    assert not ok and "no_short_low_vowel" in reason
    pre_no_a = (base_pre - {"a"}) | {"ɔ"}
    ok_gf_a, _ = validate_post_rule_inventory_floors(pre_no_a, pre_no_a, strict_tail=True)
    assert ok_gf_a

    # 5. Implicational tiers (strict_tail=True + score_typology_tail) & Tier-(a) hard orphan long vowel.
    ok, reason = validate_post_rule_inventory_floors(base_pre | {"ɮ"}, base_pre, strict_tail=True)
    assert not ok and "lateral_fricative_without_voiceless" in reason
    ok_lat, _ = validate_post_rule_inventory_floors(base_pre | {"ɬ", "ɮ"}, base_pre, strict_tail=True)
    assert ok_lat

    ok, reason = validate_post_rule_inventory_floors((base_pre - {"s"}) | {"z"}, base_pre, strict_tail=True)
    assert not ok and "voiced_sibilant_without_voiceless" in reason
    ok_sib, _ = validate_post_rule_inventory_floors(base_pre | {"z"}, base_pre, strict_tail=True)
    assert ok_sib

    r_uncond_len = ExecutableSoundRule(
        rule_id="R_UL",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        target_symbols=("y",),
        explicit_mapping={"y": "yː"},
    )
    ok, reason = validate_post_rule_inventory_floors(base_pre | {"yː"}, base_pre, rule=r_uncond_len)
    assert not ok and reason == "orphan_long_vowel:yː"
    ok_pair, _ = validate_post_rule_inventory_floors(base_pre | {"y", "yː"}, base_pre, rule=r_uncond_len)
    assert ok_pair


def test_rc1_coherent_n00_proto_inventories() -> None:
    priors = load_bundled_priors()
    presets = (
        PresetName.STANDARD,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    )
    for i in range(40):
        preset = presets[i % len(presets)]
        cfg = SimulationConfig.from_preset(preset, seed=7000 + i)
        inv = sample_proto_inventory(cfg, priors, np.random.default_rng(7000 + i))
        c_set = inv.consonant_set

        # Core {p, t, k, m, n} guaranteed.
        assert {"p", "t", "k", "m", "n"} <= c_set, f"Missing core consonant in seed {7000 + i}: {inv.consonants}"
        # /d/ present whenever both /b/ and /g/ are present.
        if "b" in c_set and "g" in c_set:
            assert "d" in c_set, f"Voiced stop gap (/b, g/ without /d/) in seed {7000 + i}: {inv.consonants}"
        # No geminate glides/laterals without geminate stops.
        has_gem_stop = any(_is_geminate_stop(c) for c in c_set)
        if not has_gem_stop:
            assert not any(_is_geminate_glide_or_lateral(c) for c in c_set), (
                f"Geminate glide/lateral without geminate stops in seed {7000 + i}: {inv.consonants}"
            )
        # Rare non-core secondary series capped to <= 1 series and <= 4 marked segments total.
        rare_series = {_classify_rare_secondary_series(c) for c in c_set} - {None}
        rare_count = sum(1 for c in c_set if _classify_rare_secondary_series(c) is not None)
        assert len(rare_series) <= 1, f"Kitchen-sink rare series {rare_series} in seed {7000 + i}"
        assert rare_count <= 4, f"Too many rare marked segments ({rare_count}) in seed {7000 + i}"


# ============================================================================
# RC2: Closed-Inventory Tones, Entering-Tone Redistribution, Gedney, Sinosphere
# ============================================================================


def test_rc2_closed_inventory_tones_redocking_sandhi_and_entering_redistribution() -> None:
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    tmap = {"A": "³³", "B": "³⁵", "C": "²¹", "D": "⁴⁴"}
    inv_checked = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "ʔ", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map=dict(tmap),
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        sandhi_regime=SandhiRegime.LEFT_DOMINANT,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )

    # 1. snap_tone_to_active_inventory strictly enforces closed inventory + checked-vs-smooth partition.
    cat_chk, chao_chk = snap_tone_to_active_inventory(
        "⁵⁵", is_checked_syllable=True, tone_realization_map=tmap
    ) or ("", "")
    assert (cat_chk, chao_chk) == ("D", "⁴⁴")
    cat_sm, chao_sm = snap_tone_to_active_inventory(
        "⁵⁵", is_checked_syllable=False, tone_realization_map=tmap
    ) or ("", "")
    assert cat_sm in ("A", "B", "C") and chao_sm == tmap[cat_sm] and chao_sm != "⁵⁵"

    # 2. Goldsmith floating-tone redocking onto checked host (k i t a -> k i t) NEVER emits out-of-inventory ⁵⁵/¹¹.
    g_11 = SyllabificationGrammar(max_onset=1, max_coda=1)
    w_kita = _make_word(
        ("k", "i", "t", "a"),
        tones=(
            ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),
            ToneAuto(tone_id="t1", targets=("M", "H"), docked_nucleus_slot_id="s3", surface_chao="³⁵", tone_category="B"),
        ),
        grammar=g_11,
    )
    r_apoc = ExecutableSoundRule(
        rule_id="R_APOC_A",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "low": "+"},
        target_symbols=("a",),
        syllable_position="word_final",
        min_domain_slots_after=3,
        min_domain_syllables_before=2,
    )
    out_kit, _, ch_kit = apply_rule_to_form(
        w_kita, r_apoc, grammar=g_11, prosody_cfg=p_cfg, tone_map=tmap, inventory=inv_checked
    )
    assert ch_kit and [s.symbol for s in out_kit.slots] == ["k", "i", "t"]
    assert len(out_kit.tones) == 1
    assert out_kit.tones[0].tone_category == "D"
    assert out_kit.tones[0].surface_chao == "⁴⁴"

    # Direct resolve_floating_tones_on_deletion onto smooth host also stays strictly in-inventory.
    w_kima = _make_word(
        ("k", "i", "m", "a"),
        tones=(
            ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s1", surface_chao="³³", tone_category="A"),
            ToneAuto(tone_id="t1", targets=("M", "H"), docked_nucleus_slot_id="s3", surface_chao="³⁵", tone_category="B"),
        ),
        grammar=g_11,
    )
    surv_kim = syllabify_word(
        w_kima.model_copy(
            update={
                "slots": w_kima.slots[:3],
                "morphs": (Morph(morph_id="m_root", etymon_id="ETY_0", role=MorphRole.ROOT),),
            }
        ),
        grammar=g_11,
    )
    redocked_tones, _ = resolve_floating_tones_on_deletion(
        w_kima.slots,
        surv_kim.slots,
        {"s3"},
        w_kima.tones,
        prosody_cfg=p_cfg,
        tone_map=tmap,
        inventory=inv_checked,
        grammar=g_11,
    )
    assert len(redocked_tones) == 1
    assert redocked_tones[0].tone_category in ("A", "B", "C")
    assert redocked_tones[0].surface_chao == tmap[redocked_tones[0].tone_category]

    # 3. Tone sandhi (LEFT_DOMINANT, RIGHT_DOMINANT, MEEUSSEN_LEFT) is 100% closed-inventory & idempotent.
    for sandhi in (SandhiRegime.LEFT_DOMINANT, SandhiRegime.RIGHT_DOMINANT, SandhiRegime.MEEUSSEN_LEFT):
        inv_s = inv_checked.with_tonal_state(
            is_tonal=True,
            tone_categories=inv_checked.tone_categories,
            tone_realization_map=dict(tmap),
            sandhi_regime=sandhi,
        )
        w_two = _make_word(
            ("p", "a", "t", "a"),
            tones=(
                ToneAuto(tone_id="t0", targets=("L",), docked_nucleus_slot_id="s1", surface_chao="²¹", tone_category="C"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="²¹", tone_category="C"),
            ),
            grammar=g_11,
        )
        out_a, _ = apply_intraword_tone_constraints(w_two, inv_s, p_cfg)
        out_b, _ = apply_intraword_tone_constraints(out_a, inv_s, p_cfg)
        assert out_a == out_b
        for t in out_a.tones:
            assert t.tone_category in ("A", "B", "C")
            assert t.surface_chao == tmap[t.tone_category]
            assert t.surface_chao not in ("⁵⁵", "²⁴", "²²", "¹¹", "⁴⁴")

    # 4. Entering-tone redistribution in apply_rule_to_form on coda loss (DELETE -k/-ʔ and SUBSTITUTE -ʔ > j).
    w_pak = _make_word(
        ("p", "a", "k"),
        tones=(ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁴⁴", tone_category="D"),),
        grammar=g_11,
    )
    r_del_k = ExecutableSoundRule(
        rule_id="R_DEL_K",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "dorsal": "+"},
        target_symbols=("k",),
        syllable_position="word_final",
        min_domain_slots_after=2,
        min_domain_syllables_before=1,
    )
    out_pa, _, ch_pa = apply_rule_to_form(
        w_pak, r_del_k, grammar=g_11, prosody_cfg=p_cfg, tone_map=tmap, inventory=inv_checked
    )
    assert ch_pa and [s.symbol for s in out_pa.slots] == ["p", "a"]
    assert out_pa.tones[0].tone_category == "A"  # checked_opening_map {"D": "A"}
    assert out_pa.tones[0].surface_chao == "³³"

    w_paq = _make_word(
        ("p", "a", "ʔ"),
        tones=(ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁴⁴", tone_category="D"),),
        grammar=g_11,
    )
    r_sub_q = ExecutableSoundRule(
        rule_id="R_SUB_Q",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "consonantal": "-"},
        target_symbols=("ʔ",),
        explicit_mapping={"ʔ": "j"},
        syllable_position="word_final",
    )
    out_paj, _, ch_paj = apply_rule_to_form(
        w_paq, r_sub_q, grammar=g_11, prosody_cfg=p_cfg, tone_map=tmap, inventory=inv_checked
    )
    assert ch_paj and [s.symbol for s in out_paj.slots] == ["p", "a", "j"]
    assert out_paj.tones[0].tone_category == "A"
    assert out_paj.tones[0].surface_chao == "³³"


def test_rc2_privative_gedney_polarity_implosives_and_sinosphere_guards() -> None:
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)

    # 1. SYLLABLE_PRIVATIVE strips undeclared low/None slots; REGISTROGENESIS_ONSET splits unaccented -> L1/L2 (never 'M'/'³³').
    inv_priv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "ɓ", "ɗ", "ⁿd", "m", "n", "s"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map={"H": "⁵⁵"},
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
    )
    w_dirty = _make_word(
        ("b", "a", "t", "a"),
        tones=(
            ToneAuto(tone_id="t0", targets=("L",), docked_nucleus_slot_id="s1", surface_chao="¹¹", tone_category=None),
            ToneAuto(tone_id="t1", targets=("H",), docked_nucleus_slot_id="s3", surface_chao="⁵⁵", tone_category="H"),
        ),
        grammar=gram,
    )
    w_clean = enforce_tone_domain_invariants(w_dirty, inv_priv, p_cfg)
    assert len(w_clean.tones) == 1
    assert w_clean.tones[0].docked_nucleus_slot_id == "s3" and w_clean.tones[0].tone_category == "H"

    w_impl = _make_word(
        ("ɓ", "a", "ɗ", "u"),
        tones=(ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="H"),),
        grammar=gram,
    )
    w_prenas = _make_word(
        ("ⁿd", "a", "g", "u"),
        tones=(),
        grammar=gram,
    )
    reg_res = apply_onset_registrogenesis(
        (w_clean, w_impl, w_prenas),
        inv_priv,
        p_cfg,
        grammar=gram,
        aspirate_devoiced=True,
        rng=np.random.default_rng(42),
    )
    new_tmap = reg_res.inventory.tone_realization_map
    assert "M" not in new_tmap and "M1" not in new_tmap and "M2" not in new_tmap
    assert {"H1", "H2", "L1", "L2"} <= set(new_tmap.keys())
    # Every active tone on every output form is strictly declared in new_tmap.
    for wf in reg_res.forms:
        for t in wf.tones:
            assert t.tone_category in new_tmap
            assert t.surface_chao == new_tmap[t.tone_category]
    # Unaccented 'ba' in w_clean becomes Series 2 L2 (voiced modal onset 'b' -> 'pʰ'), while accented 'ta' becomes H1.
    f_clean_out, f_impl_out, f_prenas_out = reg_res.forms
    assert [s.symbol for s in f_clean_out.slots] == ["pʰ", "a", "t", "a"]
    by_nuc_clean = {t.docked_nucleus_slot_id: t.tone_category for t in f_clean_out.tones}
    assert by_nuc_clean["s1"] == "L2" and by_nuc_clean["s3"] == "H1"
    # Implosives {ɓ, ɗ} stay Series 1 (high register *1) and NEVER devoice to ejectives pʼ, tʼ!
    assert [s.symbol for s in f_impl_out.slots] == ["ɓ", "a", "ɗ", "u"]
    by_nuc_impl = {t.docked_nucleus_slot_id: t.tone_category for t in f_impl_out.tones}
    assert by_nuc_impl["s1"] == "H1" and by_nuc_impl["s3"] in ("L1", "H1")
    # Also verify without sandhi spreading that unaccented ɗu explicitly maps to L1 (never 'M'/'³³').
    f_impl_nosandhi, _, _ = apply_onset_registrogenesis_to_form(
        w_impl,
        tone_map=new_tmap,
        prosody_cfg=p_cfg,
        grammar=gram,
        aspirate_devoiced=True,
        sandhi_regime=SandhiRegime.NONE,
        inventory=inv_priv,
    )
    by_nuc_impl_ns = {t.docked_nucleus_slot_id: t.tone_category for t in f_impl_nosandhi.tones}
    assert by_nuc_impl_ns == {"s1": "H1", "s3": "L1"}
    # Prenasalized ⁿd NEVER becomes ⁿtʰ (remains ⁿd or non-aspirated), while modal g -> kʰ.
    assert "ⁿtʰ" not in [s.symbol for s in f_prenas_out.slots]
    assert "kʰ" in [s.symbol for s in f_prenas_out.slots]
    assert devoice_obstruent_for_registrogenesis("ɓ", aspirate_devoiced=True) is None
    assert devoice_obstruent_for_registrogenesis("ɗ", aspirate_devoiced=True) is None
    assert devoice_obstruent_for_registrogenesis("ⁿd", aspirate_devoiced=True) != "ⁿtʰ"

    # 2. Gedney pitch polarity: mean(X1) >= mean(X2) across 50 seeds for every base set.
    for seed in range(50):
        rng = np.random.default_rng(1000 + seed)
        m_hl = build_stage2_tone_map(("H", "L"), p_cfg, rng=rng)
        assert _mean_chao_pitch(m_hl["H1"]) >= _mean_chao_pitch(m_hl["H2"])
        assert _mean_chao_pitch(m_hl["L1"]) >= _mean_chao_pitch(m_hl["L2"])
        assert _mean_chao_pitch(m_hl["H1"]) >= _mean_chao_pitch(m_hl["L1"])
        assert _mean_chao_pitch(m_hl["H2"]) >= _mean_chao_pitch(m_hl["L2"])

        m_abcd = build_stage2_tone_map(("A", "B", "C", "D"), p_cfg, rng=rng)
        for base in ("A", "B", "C", "D"):
            assert _mean_chao_pitch(m_abcd[f"{base}1"]) >= _mean_chao_pitch(m_abcd[f"{base}2"])

    # 3. TONAL_SINOSPHERE anaptyxis ban & apocope coda canon guard.
    cfg_sino = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=88)
    priors = load_bundled_priors()
    inv_sino = PhonemeInventory(
        consonants=("p", "pʰ", "pː", "t", "k", "tɕ", "ʃ", "m", "n", "ŋ", "ʔ", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "³³", "B": "³⁵", "C": "²¹", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    r_anap = ExecutableSoundRule(
        rule_id="R_SINO_ANAP",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="i",
        insert_side="after",
    )
    assert _rule_plausibility_and_context_multiplier(r_anap, inv_sino, config=cfg_sino) == 0.0

    # Candidate builder for TONAL_SINOSPHERE never emits Ø > V / C _ C anaptyxis.
    sino_forms = [_make_word(("t", "w", "a", "n"), form_id="F1", grammar=gram)]
    ep_cands = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv_sino,
        sino_forms,
        cfg_sino,
        priors,
        np.random.default_rng(12),
        "R_EP",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=3.5,
        de_submechanism="epenthesis",
    )
    assert not any(
        r.operation is RuleOperation.EPENTHESIS
        and r.insert_symbol is not None
        and get_feature_vector(r.insert_symbol)["syllabic"] == "+"
        and r.target_predicate.get("syllabic") == "-"
        and r.right_context_predicate.get("syllabic") == "-"
        for r, _ in ep_cands
    )

    # Apocope stranding illegal Sinosphere codas (-pː, -pʰ, -tɕ, -ʃ) is rejected; legal codas pass.
    r_apoc_v = ExecutableSoundRule(
        rule_id="R_SINO_APOC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"_boundary": "#"},),
        syllable_position="word_final",
        min_domain_slots_after=3,
        min_domain_syllables_before=2,
    )
    bad_sino_forms = [
        _make_word(("p", "a", "pʰ", "a"), form_id="F_BAD1", grammar=gram),
        _make_word(("t", "a", "tɕ", "i"), form_id="F_BAD2", grammar=gram),
        _make_word(("k", "a", "ʃ", "u"), form_id="F_BAD3", grammar=gram),
    ]
    rej_hist: dict[str, int] = {}
    ok_bad, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(
        r_apoc_v, inv_sino, bad_sino_forms, cfg_sino, gram, rejection_histogram=rej_hist
    )
    assert ok_bad is False and rej_hist.get("sinosphere_illegal_apocope_coda", 0) >= 1
    assert (
        adapt_rule_for_recipient_branch(
            r_apoc_v,
            inv_sino,
            cfg_sino,
            new_rule_id="R_AD_BAD",
            lexical_words=(("p", "a", "pʰ", "a"),),
        )
        is None
    )

    good_sino_forms = [
        _make_word(("p", "a", "k", "a"), form_id="F_OK1", grammar=gram),
        _make_word(("t", "a", "n", "i"), form_id="F_OK2", grammar=gram),
        _make_word(("m", "a", "ŋ", "u"), form_id="F_OK3", grammar=gram),
        _make_word(("k", "i", "p", "e"), form_id="F_OK4", grammar=gram),
        _make_word(("p", "u", "t", "o"), form_id="F_OK5", grammar=gram),
    ]
    assert SINOSPHERE_ALLOWED_CODAS == frozenset({"m", "n", "ŋ", "p", "t", "k", "ʔ", "j", "w"})
    rej_hist_ok: dict[str, int] = {}
    ok_good, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(
        r_apoc_v, inv_sino, good_sino_forms, cfg_sino, gram, rejection_histogram=rej_hist_ok
    )
    assert rej_hist_ok.get("sinosphere_illegal_apocope_coda", 0) == 0


# ============================================================================
# RC3: Unidirectional VOWEL_HARMONY & @onset REGISTROGENESIS_ONSET FRE Parity
# ============================================================================


def _import_cr_forward_engine():
    cr_root = Path("/Users/acraev/Work/cognate-reconstruction")
    if cr_root.exists() and str(cr_root) not in sys.path:
        sys.path.insert(0, str(cr_root))
    return pytest.importorskip("cognate_reconstruction.rules.forward_engine")


def test_rc3_vowel_harmony_and_registrogenesis_cross_repo_fre_parity() -> None:
    fe_mod = _import_cr_forward_engine()
    engine = fe_mod.ForwardRuleEngine()
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    inv_vh = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "r", "h", "s"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. Generated VOWEL_HARMONY candidates are strictly unidirectional & emit explicit trigger vowels (NEVER $VOWEL).
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=505)
    sample_forms = [_make_word(("m", "o", "r", "a", "m", "r", "i"), form_id="F1", grammar=gram)]
    for seed in range(15):
        cands = _build_candidates_for_family(
            RuleFamily.ASSIMILATION,
            inv_vh,
            sample_forms,
            cfg,
            priors,
            np.random.default_rng(seed),
            f"R_VH_{seed}",
            need_c_expansion=False,
            need_v_expansion=False,
            near_max_inv=False,
            mean_word_len=6.0,
            granularity="natural_class",
        )
        vh_cands = [r for r, _ in cands if r.operation is RuleOperation.VOWEL_HARMONY]
        for r_vh in vh_cands:
            pole = vowel_harmony_trigger_pole(r_vh)
            assert pole in ("+", "-")
            dsl_vh, _ = compile_rule_dsl_projection(r_vh, inventory_segments=inv_vh.all_active_segments)
            assert dsl_vh.startswith("VOWEL_HARMONY: ")
            assert "$VOWEL" not in dsl_vh
            # Verify strictly unidirectional outputs (all outputs share the single target pole).
            h_feat = r_vh.harmony_feature or "back"
            assert {get_feature_vector(v)[h_feat] for v in r_vh.explicit_mapping.values()} == {pole}

    # 2. Regressive [-back] fronting umlaut with transparent neutral /a/: exact FRE parity!
    r_umlaut_reg = ExecutableSoundRule(
        rule_id="R_VH_REG_FRONT",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "low": "-"},
        feature_delta={"back": "-"},
        right_context_predicate={"syllabic": "+", "back": "-"},
        explicit_mapping={"o": "ø", "u": "y"},
        harmony_feature="back",
        harmony_direction="regressive",
    )
    dsl_reg, _ = compile_rule_dsl_projection(r_umlaut_reg, inventory_segments=inv_vh.all_active_segments)
    assert dsl_reg == "VOWEL_HARMONY: {o, u} > {ø, y} / _ {e, i, y, ø}"
    parsed_reg = fe_mod.parse_forward_rule(dsl_reg, rule_id="R_VH_REG_FRONT")

    reg_cases: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
        (("p", "u", "t", "a", "k", "i"), ("p", "y", "t", "a", "k", "i")),  # /u-a-i/ -> /y-a-i/
        (("p", "i", "t", "a", "k", "u"), ("p", "i", "t", "a", "k", "u")),  # /i-a-u/ unchanged under regressive
        (("m", "o", "r", "a", "m", "r", "i"), ("m", "ø", "r", "a", "m", "r", "i")),  # moram-ri -> møram-ri
        (("p", "u", "t", "o", "k", "i"), ("p", "y", "t", "ø", "k", "i")),  # cascading u-o-i -> y-ø-i
        (("p", "u", "t", "o", "k", "a"), ("p", "u", "t", "o", "k", "a")),  # opaque non-trigger o blocks
    )
    for inp, expected in reg_cases:
        wf = _make_word(inp, grammar=gram)
        out_wf, _, _ = apply_rule_to_form(wf, r_umlaut_reg, grammar=gram, prosody_cfg=p_cfg)
        sim_out = tuple(s.symbol for s in out_wf.slots)
        fre_step = engine.apply_rule(parsed_reg, inp)
        assert sim_out == expected, f"Generator mismatch on {inp}: {sim_out} != {expected}"
        assert fre_step.output_segments == sim_out, f"FRE parity mismatch on {inp}: {fre_step.output_segments} != {sim_out}"

    # 3. Progressive [-back] fronting harmony with transparent neutral /a/: exact FRE parity!
    r_umlaut_prog = ExecutableSoundRule(
        rule_id="R_VH_PROG_FRONT",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "low": "-"},
        feature_delta={"back": "-"},
        left_context_predicate={"syllabic": "+", "back": "-"},
        explicit_mapping={"o": "ø", "u": "y"},
        harmony_feature="back",
        harmony_direction="progressive",
    )
    dsl_prog, _ = compile_rule_dsl_projection(r_umlaut_prog, inventory_segments=inv_vh.all_active_segments)
    assert dsl_prog == "VOWEL_HARMONY: {o, u} > {ø, y} / {e, i, y, ø} _"
    parsed_prog = fe_mod.parse_forward_rule(dsl_prog, rule_id="R_VH_PROG_FRONT")

    prog_cases: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
        (("p", "i", "t", "a", "k", "u"), ("p", "i", "t", "a", "k", "y")),  # /i-a-u/ -> /i-a-y/
        (("p", "i", "h", "a", "m", "o", "r"), ("p", "i", "h", "a", "m", "ø", "r")),  # pihamor -> pihamør
        (("p", "u", "t", "a", "k", "i"), ("p", "u", "t", "a", "k", "i")),  # /u-a-i/ unchanged under progressive
    )
    for inp, expected in prog_cases:
        wf = _make_word(inp, grammar=gram)
        out_wf, _, _ = apply_rule_to_form(wf, r_umlaut_prog, grammar=gram, prosody_cfg=p_cfg)
        sim_out = tuple(s.symbol for s in out_wf.slots)
        fre_step = engine.apply_rule(parsed_prog, inp)
        assert sim_out == expected
        assert fre_step.output_segments == sim_out

    # 3b. Progressive [+back] backing & [+round] rounding harmony with transparent neutral /a/: exact FRE parity!
    inv_vh_ext = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "r"),
        vowels=("a", "e", "i", "o", "u", "ø", "y", "ɯ"),
    )
    r_back_prog = ExecutableSoundRule(
        rule_id="R_VH_PROG_BACK",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "round": "+"},
        feature_delta={"back": "+"},
        left_context_predicate={"syllabic": "+", "back": "+"},
        explicit_mapping={"ø": "o", "y": "u"},
        harmony_feature="back",
        harmony_direction="progressive",
    )
    dsl_bp, _ = compile_rule_dsl_projection(r_back_prog, inventory_segments=inv_vh_ext.all_active_segments)
    assert dsl_bp == "VOWEL_HARMONY: {y, ø} > {u, o} / {o, u, ɯ} _"
    parsed_bp = fe_mod.parse_forward_rule(dsl_bp, rule_id="R_VH_PROG_BACK")
    for inp, expected in (
        (("p", "u", "t", "a", "k", "y"), ("p", "u", "t", "a", "k", "u")),
        (("p", "o", "t", "a", "k", "ø"), ("p", "o", "t", "a", "k", "o")),
    ):
        out_wf, _, _ = apply_rule_to_form(_make_word(inp, grammar=gram), r_back_prog, grammar=gram, prosody_cfg=p_cfg)
        sim_out = tuple(s.symbol for s in out_wf.slots)
        fre_step = engine.apply_rule(parsed_bp, inp)
        assert sim_out == expected and fre_step.output_segments == sim_out

    r_round_prog = ExecutableSoundRule(
        rule_id="R_VH_PROG_ROUND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "high": "+"},
        feature_delta={"round": "+"},
        left_context_predicate={"syllabic": "+", "round": "+"},
        explicit_mapping={"i": "y", "ɯ": "u"},
        harmony_feature="round",
        harmony_direction="progressive",
    )
    dsl_rp, _ = compile_rule_dsl_projection(r_round_prog, inventory_segments=inv_vh_ext.all_active_segments)
    assert dsl_rp == "VOWEL_HARMONY: {i, ɯ} > {y, u} / {o, u, y, ø} _"
    parsed_rp = fe_mod.parse_forward_rule(dsl_rp, rule_id="R_VH_PROG_ROUND")
    for inp, expected in (
        (("p", "o", "t", "a", "k", "i"), ("p", "o", "t", "a", "k", "y")),
        (("p", "u", "t", "a", "k", "ɯ"), ("p", "u", "t", "a", "k", "u")),
    ):
        out_wf, _, _ = apply_rule_to_form(_make_word(inp, grammar=gram), r_round_prog, grammar=gram, prosody_cfg=p_cfg)
        sim_out = tuple(s.symbol for s in out_wf.slots)
        fre_step = engine.apply_rule(parsed_rp, inp)
        assert sim_out == expected and fre_step.output_segments == sim_out

    # 4. REGISTROGENESIS_ONSET: exact explicit_mapping, @onset DSL, & initial + medial parity with FRE!
    inv_reg = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "ʐ", "ʂ", "ɓ", "ɗ", "m", "n"),
        vowels=("a", "æ", "u", "i"),
        is_tonal=True,
        tone_categories=("A",),
        tone_realization_map={"A": "³³"},
        tone_regime=ToneRegime.SIMPLE,
    )
    reg_map_plain = build_registrogenesis_onset_mapping(inv_reg.all_active_segments, aspirate_devoiced=False)
    assert reg_map_plain == {"b": "p", "d": "t", "g": "k", "ʐ": "ʂ"}
    assert "ɓ" not in reg_map_plain and "ɗ" not in reg_map_plain

    r_reg_plain = ExecutableSoundRule(
        rule_id="R_REG_PLAIN",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"]),
        feature_delta={"voice": "-"},
        aspirate_devoiced=False,
    )
    tr_reg = to_chronological_rule_truth(
        r_reg_plain,
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=0.5,
        inventory_segments=inv_reg.all_active_segments,
    )
    assert tr_reg.explicit_mapping == {"b": "p", "d": "t", "g": "k", "ʐ": "ʂ"}
    assert tr_reg.dsl_projection == "REGISTROGENESIS_ONSET: {b, d, g, ʐ} > {p, t, k, ʂ} / _ @onset & REGISTER:=L"
    parsed_reg_plain = fe_mod.parse_forward_rule(tr_reg.dsl_projection, rule_id="R_REG_PLAIN")

    tmap_stage2 = build_stage2_tone_map(("A",), p_cfg)
    reg_test_cases: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
        (("b", "a"), ("p", "a")),  # word-initial onset
        (("n", "æ", "b", "u"), ("n", "æ", "p", "u")),  # medial onset (V.CV)
        (("a", "b", "d", "a"), ("a", "b", "t", "a")),  # VCCV: coda b stays voiced, onset d devoices!
        (("b", "a", "d", "u", "g", "a"), ("p", "a", "t", "u", "k", "a")),  # multi-onset
        (("ʐ", "a"), ("ʂ", "a")),  # retroflex fricative onset
        (("ɓ", "a"), ("ɓ", "a")),  # implosive stays Series 1 & un-devoiced
    )
    for inp, expected_segs in reg_test_cases:
        wf = _make_word(
            inp,
            tones=(ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id=f"s{next(i for i, s in enumerate(inp) if get_feature_vector(s)['syllabic'] == '+')}", surface_chao="³³", tone_category="A"),),
            grammar=SyllabificationGrammar(max_onset=1, max_coda=1),
        )
        out_wf, _, _ = apply_rule_to_form(
            wf,
            r_reg_plain,
            grammar=SyllabificationGrammar(max_onset=1, max_coda=1),
            prosody_cfg=p_cfg,
            tone_map=tmap_stage2,
            inventory=inv_reg,
        )
        sim_segs = tuple(s.symbol for s in out_wf.slots)
        fre_step = engine.apply_rule(parsed_reg_plain, inp)
        fre_segs = tuple(t for t in fre_step.output_segments if t not in ("H", "L", "M"))
        assert sim_segs == expected_segs, f"Generator REGISTROGENESIS mismatch on {inp}: {sim_segs} != {expected_segs}"
        assert fre_segs == sim_segs, f"FRE REGISTROGENESIS parity mismatch on {inp}: {fre_segs} != {sim_segs}"

    # Aspirated registrogenesis also populates exact explicit_mapping & parses in FRE.
    r_reg_asp = ExecutableSoundRule(
        rule_id="R_REG_ASP",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"]),
        feature_delta={"voice": "-", "spread_glottis": "+"},
        aspirate_devoiced=True,
    )
    tr_reg_asp = to_chronological_rule_truth(
        r_reg_asp,
        branch_id="N00->N02",
        step_order=1,
        time_from_root_ky=0.5,
        inventory_segments=("p", "t", "k", "b", "d", "g", "ʐ", "ɓ", "ɗ", "a", "i"),
    )
    assert tr_reg_asp.explicit_mapping == {"b": "pʰ", "d": "tʰ", "g": "kʰ", "ʐ": "ʂ"}
    assert tr_reg_asp.dsl_projection == "REGISTROGENESIS_ONSET: {b, d, g, ʐ} > {pʰ, tʰ, kʰ, ʂ} / _ @onset & REGISTER:=L"
    parsed_reg_asp = fe_mod.parse_forward_rule(tr_reg_asp.dsl_projection, rule_id="R_REG_ASP")
    fre_asp = engine.apply_rule(parsed_reg_asp, ("n", "a", "b", "i"))
    assert tuple(t for t in fre_asp.output_segments if t not in ("H", "L", "M")) == ("n", "a", "pʰ", "i")
