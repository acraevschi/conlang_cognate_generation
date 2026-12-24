"""Iteration-2 Slice-A phonology & sound-change realism unit tests (C1, C2, C3a, C4a-4c, X1, X3, X4)."""

from __future__ import annotations

import numpy as np
import pytest

from conlang_cognate_generation.phonology.features import (
    EXOTIC_SYNTHESIS_BANNED_TARGETS,
    STANDARD_NATURAL_CLASSES,
    apply_feature_delta,
    get_feature_vector,
    is_disallowed_exotic_synthesis,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import (
    DonorEnvelope,
    PhonotacticSampler,
    _donor_c_init_share,
    select_donor_envelope,
)
from conlang_cognate_generation.phonology.prosody import (
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis_to_form,
    is_checked_syllable,
    resolve_floating_tones_on_deletion,
    resolve_redocked_tone_category,
)
from conlang_cognate_generation.phonology.rules import (
    _NONLOW_FRONT_VOWEL_PRED,
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _evaluate_candidate_homeostasis_and_info,
    _is_phonetically_absurd_transition,
    _lift_transition_to_natural_class,
    _resolve_series_delta_mapping,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    compile_leaf_only_phoneme_classes_file,
    compile_rule_dsl_projection,
    regenerate_rule_dsl_and_description,
    resolve_vowel_harmony_target,
    rule_causes_slot_trajectory_cycle,
    sample_family_rule_propensities,
    sample_next_sound_rule,
    validate_post_rule_inventory_floors,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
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
    slot_prefix: str = "s",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[tuple[int, str], ...] = (),
    morph_splits: tuple[tuple[int, int, str, MorphRole], ...] | None = None,
) -> WordForm:
    if morph_splits is None:
        slots = tuple(
            SegSlot(slot_id=f"{slot_prefix}{i}", symbol=sym, morph_id="m0")
            for i, sym in enumerate(segments)
        )
        morphs = (Morph(morph_id="m0", etymon_id="ETY_0", role=MorphRole.ROOT),)
    else:
        slots_list: list[SegSlot] = []
        morphs_list: list[Morph] = []
        for start, end, mid, role in morph_splits:
            morphs_list.append(Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=role))
            for idx in range(start, end):
                slots_list.append(
                    SegSlot(slot_id=f"{slot_prefix}{idx}", symbol=segments[idx], morph_id=mid)
                )
        slots = tuple(slots_list)
        morphs = tuple(morphs_list)
    b_markers = tuple(
        BoundarySlot(
            boundary_id=f"b{i}",
            after_slot_index=idx,
            symbol=sym,  # type: ignore[arg-type]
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
# Cluster 1: Exotica Synthesis Guard, Tightened Floors, Harmony Restraint, X3
# ---------------------------------------------------------------------------


def test_c1_exotica_synthesis_guard_features_and_lifting() -> None:
    # 1. Generic apply_feature_delta NEVER synthesizes clicks, implosives, or ejectives from pulmonics.
    assert apply_feature_delta("p", {"constricted_glottis": "+", "airstream": "+"}) is None
    assert apply_feature_delta("b", {"constricted_glottis": "+", "airstream": "+"}) is None
    assert apply_feature_delta("t", {"airstream": "-"}) is None
    assert apply_feature_delta("ɮ", {"airstream": "-"}, allow_nearest_fallback=True) not in {"ǀ", "ǃ", "ǂ", "ǁ", "ʘ"}

    # Inherited non-pulmonic segments MAY still undergo regular feature shifts (e.g. labialization / de-glottalization).
    assert apply_feature_delta("pʼ", {"airstream": "0", "constricted_glottis": "-"}) == "p"
    assert apply_feature_delta("kʼ", {"round": "+"}) == "kʼʷ"
    assert apply_feature_delta("ɓ", {"round": "+"}) == "ɓʷ"
    assert apply_feature_delta("ǀ", {"round": "+"}) == "ǀʷ"

    # 2. Never synthesize {ʙ, ʀ, ʟ, sʰ, zʰ, ⁿs, ⁿz, ᵐf, ᵑx} via generic feature deltas or fallback.
    for target in ("ʙ", "ʀ", "ʟ", "sʰ", "zʰ", "ⁿs", "ⁿz", "ᵐf", "ᵑx"):
        assert target in EXOTIC_SYNTHESIS_BANNED_TARGETS
        assert is_disallowed_exotic_synthesis("t", target) is True
    assert apply_feature_delta("s", {"spread_glottis": "+"}) is None
    assert apply_feature_delta("s", {"nasal": "+"}) is None
    assert apply_feature_delta("f", {"nasal": "+"}) is None
    assert apply_feature_delta("b", {"vibrant": "+", "sonorant": "+", "continuant": "+"}, allow_nearest_fallback=True) != "ʙ"
    assert apply_feature_delta("g", {"vibrant": "+", "sonorant": "+", "continuant": "+"}, allow_nearest_fallback=True) != "ʀ"
    assert apply_feature_delta("g", {"lateral": "+", "sonorant": "+", "continuant": "+"}, allow_nearest_fallback=True) != "ʟ"

    # 3. Stop -> lateral/rhotic lifts strictly coronal stops only (never b>ʙ, g>ʀ, g>ʟ).
    assert _lift_transition_to_natural_class("d", "l", ["b", "d", "g"]) is None
    assert _lift_transition_to_natural_class("d", "r", ["b", "d", "g"]) is None
    lift_cor = _lift_transition_to_natural_class("d", "l", ["b", "d", "ɖ", "g"])
    assert lift_cor is not None
    assert set(lift_cor[2].keys()) <= {"t", "d", "t̪", "d̪", "ʈ", "ɖ"}
    assert "ʟ" not in lift_cor[2].values()
    assert "ʙ" not in lift_cor[2].values()
    assert "ʀ" not in lift_cor[2].values()

    series_lat = _resolve_series_delta_mapping(
        ["b", "d", "g", "ɖ"],
        {"sonorant": "+", "continuant": "+", "delayed_release": "0", "lateral": "+"},
    )
    assert "b" not in series_lat and "g" not in series_lat
    assert "ʟ" not in series_lat.values()

    # 4. Block multi-segment $SONORANT -> [-sonorant] obstruentization sweeps; keep single #j>dʒ / #w>gʷ legal.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ɲ", "l", "r", "ɾ", "s", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_sweep = ExecutableSoundRule(
        rule_id="R_SON_SWEEP",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["SONORANT"]),
        feature_delta={"sonorant": "-"},
        explicit_mapping={"l": "ɮ", "m": "ᵐb", "n": "ⁿd", "r": "z", "ɲ": "ᵑɟ", "ɾ": "d"},
    )
    assert _rule_plausibility_and_context_multiplier(r_sweep, inv) == 0.0
    assert _lift_transition_to_natural_class("l", "ɮ", ["l", "m", "n", "r", "ɲ", "ɾ"]) is None

    r_j_fort = ExecutableSoundRule(
        rule_id="R_J_FORT",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("j",),
        explicit_mapping={"j": "dʒ"},
        syllable_position="word_initial",
    )
    r_w_fort = ExecutableSoundRule(
        rule_id="R_W_FORT",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("w",),
        explicit_mapping={"w": "gʷ"},
        syllable_position="word_initial",
    )
    assert _rule_plausibility_and_context_multiplier(r_j_fort, inv) > 0.0
    assert _rule_plausibility_and_context_multiplier(r_w_fort, inv) > 0.0


def test_c1_validate_post_rule_inventory_floors() -> None:
    healthy_pre = {"p", "t", "k", "b", "d", "g", "f", "s", "m", "n", "l", "a", "e", "i", "o", "u"}
    ok, reason = validate_post_rule_inventory_floors(healthy_pre, healthy_pre)
    assert ok is True and reason == "ok"

    # (1) Strict tail plain unaspirated voiceless stop floor (enforced on Martinet escapes & areal copies; #277 Q1):
    #     aspirated/ejective/prenasalized/kp/geminates do NOT count under strict_tail=True, while Tier-(a)
    #     hard floor still enforces >= 2 oral stops across >= 2 places (so single-place {t, ʈ} or {kp, t} fail).
    for bad_stops in (
        {"pʰ", "tʰ", "kʰ", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
        {"pʼ", "tʼ", "kʼ", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
        {"ᵐp", "ⁿt", "ᵑk", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
        {"kp", "t", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
        {"pː", "tː", "kː", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
        {"t", "ʈ", "b", "d", "g", "s", "m", "n", "a", "e", "i", "o", "u"},
    ):
        ok_s, r_s = validate_post_rule_inventory_floors(bad_stops, healthy_pre, strict_tail=True)
        assert ok_s is False, f"Expected strict plain-stop rejection for {bad_stops}, got {(ok_s, r_s)}"

    # (2) Tier-(b) soft tail priors (strict_tail=True rejects; Tier-(a) default allows via WALS soft penalty #277 Q1):
    ok_lab, _ = validate_post_rule_inventory_floors(
        {"t", "k", "d", "g", "s", "n", "ŋ", "l", "a", "e", "i", "o", "u"}, healthy_pre, strict_tail=True
    )
    assert ok_lab is False
    ok_lab_obs, r_lo = validate_post_rule_inventory_floors(
        {"t", "k", "d", "g", "s", "m", "n", "l", "a", "e", "i", "o", "u"}, healthy_pre, strict_tail=True
    )
    assert ok_lab_obs is False and "no_labial_obstruents" in r_lo
    ok_fric, r_fr = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "h", "ʔ", "m", "n", "l", "a", "e", "i", "o", "u"},
        healthy_pre,
        strict_tail=True,
    )
    assert ok_fric is False and "no_supralaryngeal_fricative_affricate" in r_fr

    # (3) Plain singleton nasal floor (Tier-(a) hard): prenasalized stops and geminate-only nasals do NOT count!
    for bad_nas in (
        {"p", "t", "k", "ᵐb", "ⁿd", "s", "l", "a", "e", "i", "o", "u"},
        {"p", "t", "k", "b", "d", "g", "nː", "mː", "s", "l", "a", "e", "i", "o", "u"},
    ):
        ok_n, _ = validate_post_rule_inventory_floors(bad_nas, healthy_pre)
        assert ok_n is False

    # (4) >= 3 short modal vowels across >= 2 heights (Tier-(a) hard) + mid vowel in >=5V (Tier-(b) strict_tail).
    ok_all_long, r_al = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "s", "m", "n", "aː", "eː", "iː", "oː", "uː"},
        healthy_pre,
    )
    assert ok_all_long is False and r_al == "short_modal_vowel_floor"
    ok_zero_mid, r_zm = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "s", "m", "n", "æ", "a", "ɑ", "i", "ɯ", "u", "y"},
        healthy_pre,
        strict_tail=True,
    )
    assert ok_zero_mid is False and "no_mid_vowel_in_5v_system" in r_zm
    # Healthy 3-vowel {a, i, u} (< 5 vowels) is valid without a mid vowel!
    ok_3v, _ = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "s", "m", "n", "a", "i", "u"},
        None,
    )
    assert ok_3v is True

    # (5) Zero orphan geminates & no unconditional / word-initial #Cː- geminate creation.
    ok_orphan, r_or = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "s", "m", "n", "vː", "a", "e", "i", "o", "u"},
        healthy_pre,
    )
    assert ok_orphan is False and r_or == "orphan_geminate:vː"
    # Paired singleton + geminate (v + vː) is legal.
    ok_paired, _ = validate_post_rule_inventory_floors(
        {"p", "t", "k", "b", "d", "g", "s", "m", "n", "v", "vː", "a", "e", "i", "o", "u"},
        healthy_pre,
    )
    assert ok_paired is True
    # Already-inherited orphan geminate does not falsely block unrelated rules.
    pre_with_orphan = healthy_pre | {"vː"}
    ok_inh_orphan, _ = validate_post_rule_inventory_floors(pre_with_orphan, pre_with_orphan)
    assert ok_inh_orphan is True

    r_init_gem = ExecutableSoundRule(
        rule_id="R_INIT_GEM",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("n",),
        explicit_mapping={"n": "nː"},
        syllable_position="word_initial",
    )
    ok_ig, r_ig = validate_post_rule_inventory_floors(healthy_pre | {"nː"}, healthy_pre, rule=r_init_gem)
    assert ok_ig is False and r_ig == "word_initial_geminate_creation"

    r_iv_gem = ExecutableSoundRule(
        rule_id="R_IV_GEM",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("n",),
        explicit_mapping={"n": "nː"},
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
        syllable_position="intervocalic",
    )
    ok_ivg, _ = validate_post_rule_inventory_floors(healthy_pre | {"nː"}, healthy_pre, rule=r_iv_gem)
    assert ok_ivg is True


def test_c1_vowel_harmony_restraint() -> None:
    # [back] harmony: allow a <-> æ palatal fronting, NEVER a -> ɑ!
    assert resolve_vowel_harmony_target("a", "back", "-") == "æ"
    assert resolve_vowel_harmony_target("æ", "back", "+") == "a"
    assert resolve_vowel_harmony_target("a", "back", "+") is None
    assert resolve_vowel_harmony_target("aː", "back", "+") is None

    # [round] harmony: NEVER round low /a, aː/ -> /ɒ, ɒː/!
    assert resolve_vowel_harmony_target("a", "round", "+") is None
    assert resolve_vowel_harmony_target("aː", "round", "+") is None
    assert resolve_vowel_harmony_target("i", "round", "+") == "y"

    # Execution of VOWEL_HARMONY preserves /a/ under [+back] and [+round] triggers.
    r_back = ExecutableSoundRule(
        rule_id="R_VH_BACK",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+"},
        harmony_feature="back",
        harmony_direction="progressive",
    )
    out_ua, _, ch_ua = apply_rule_to_form(_make_word(("k", "u", "t", "a")), r_back)
    assert not ch_ua and [s.symbol for s in out_ua.slots] == ["k", "u", "t", "a"]
    out_ia, _, ch_ia = apply_rule_to_form(_make_word(("k", "i", "t", "a")), r_back)
    assert ch_ia and [s.symbol for s in out_ia.slots] == ["k", "i", "t", "æ"]

    r_round = ExecutableSoundRule(
        rule_id="R_VH_ROUND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+"},
        harmony_feature="round",
        harmony_direction="progressive",
    )
    out_oa, _, ch_oa = apply_rule_to_form(_make_word(("k", "o", "t", "a")), r_round)
    assert not ch_oa and [s.symbol for s in out_oa.slots] == ["k", "o", "t", "a"]
    out_oi, _, ch_oi = apply_rule_to_form(_make_word(("k", "o", "t", "i")), r_round)
    assert ch_oi and [s.symbol for s in out_oi.slots] == ["k", "o", "t", "y"]

    # Novel out-of-inventory vowel cap <= 2 enforced on evaluation & candidate generation.
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    gram = SyllabificationGrammar()
    inv_5v = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "m", "n", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    forms_explode = [
        _make_word(("p", "i", "t", "a"), form_id="F1"),
        _make_word(("p", "i", "t", "o"), form_id="F2"),
        _make_word(("p", "i", "t", "u"), form_id="F3"),
        _make_word(("p", "u", "t", "i"), form_id="F4"),
        _make_word(("p", "u", "t", "e"), form_id="F5"),
        _make_word(("b", "a", "d", "e", "g", "o", "s", "m", "n", "l", "k", "u", "i"), form_id="F6"),
    ]
    ok_exp, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(
        r_back, inv_5v, forms_explode, cfg, gram
    )
    assert ok_exp is False  # introduces > 2 novel vowels {æ, ø, y, ɯ, ɤ}


def test_c1_resample_budget_safety_x3() -> None:
    priors = load_bundled_priors(verify_sha256=False)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=901)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "m", "n", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    forms = [_make_word(("p", "a", "t", "e", "k", "i", "m", "o", "n", "u", "s", "l", "b", "d", "g"), form_id="F0")]
    # Block every possible target symbol in slot_recent_history so cycle detector rejects all single-slot shifts!
    all_segs = tuple(inv.all_segments) + ("pʰ", "tʰ", "kʰ", "f", "x", "v", "z", "ɣ", "β", "ð", "ə", "æ", "y", "ø", "ɯ", "ɤ", "aː", "eː", "iː", "oː", "uː", "tʃ", "dʒ", "ʃ", "ʒ", "h", "ʔ")
    adversarial_hist = {s.slot_id: all_segs for s in forms[0].slots}
    props = sample_family_rule_propensities(cfg, priors, np.random.default_rng(901))
    rej_hist: dict[str, int] = {}
    out = sample_next_sound_rule(
        inv,
        forms,
        props,
        cfg,
        priors,
        np.random.default_rng(901),
        slot_recent_history=adversarial_hist,
        cycle_threshold=0.01,
        max_attempts=8,
        rejection_histogram=rej_hist,
    )
    # Terminates cleanly within max_attempts without hanging (returns () or a non-cycling rule).
    assert isinstance(out, tuple)
    assert sum(rej_hist.values()) > 0


# ---------------------------------------------------------------------------
# Cluster 2: Directional & Point-Jump Guards, Cycle Detector, 6165, DSL Parity
# ---------------------------------------------------------------------------


def test_c2_directional_and_point_jump_guards() -> None:
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "pʰ", "tʰ", "kʰ", "dʰ", "gʰ", "s", "z", "v", "x", "h", "m", "n", "ŋ", "l", "r", "w", "j", "kʷ", "gʷ", "q", "c", "ʈ", "ɖ", "t̪", "d̪", "kː"),
        vowels=("a", "e", "i", "o", "u", "aː", "eː", "iː", "oː", "uː"),
    )
    inv_no_k = PhonemeInventory(
        consonants=("p", "t", "b", "d", "g", "s", "m", "n", "l", "h"),
        vowels=("a", "e", "i", "o", "u"),
    )

    def _sub(
        mapping: dict[str, str],
        *,
        fam: RuleFamily = RuleFamily.LENITION,
        lp: dict | None = None,
        rp: dict | None = None,
        lps: tuple[dict[str, str], ...] = (),
        rps: tuple[dict[str, str], ...] = (),
        pos: str = "any",
    ) -> ExecutableSoundRule:
        return ExecutableSoundRule(
            rule_id="R_TEST",
            rule_family=fam,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            target_symbols=tuple(sorted(mapping)),
            explicit_mapping=mapping,
            left_context_predicate=lp or {},
            right_context_predicate=rp or {},
            left_context_predicates=lps,
            right_context_predicates=rps,
            syllable_position=pos,  # type: ignore[arg-type]
        )

    # 1. Word-final / coda bans: obstruent voicing & fricative-to-stop hardening & k>j/_#.
    for bad_wf in (
        _sub({"k": "g"}, pos="word_final"),
        _sub({"t": "d"}, pos="coda"),
        _sub({"s": "z"}, pos="word_final"),
        _sub({"s": "t"}, pos="word_final"),
        _sub({"z": "d"}, pos="word_final"),
        _sub({"s": "t", "v": "p", "x": "k", "z": "t"}, pos="word_final"),
        _sub({"k": "j"}, pos="word_final"),
    ):
        assert _rule_plausibility_and_context_multiplier(bad_wf, inv) == 0.0

    # 2. Intervocalic, V_, & pre-nasal devoicing + V_V voiced-stop -> voiceless geminate.
    for bad_dev in (
        _sub({"dʰ": "tʰ", "gʰ": "kʰ"}, lp={"syllabic": "+"}, rp={"syllabic": "+"}, pos="intervocalic"),
        _sub({"l": "ɬ"}, lp={"syllabic": "+"}, pos="any"),
        _sub({"b": "p"}, rp={"syllabic": "-", "nasal": "+"}),
        _sub({"b": "pː", "g": "kː"}, lp={"syllabic": "+"}, rp={"syllabic": "+"}, pos="intervocalic"),
    ):
        assert _rule_plausibility_and_context_multiplier(bad_dev, inv) == 0.0

    # 3. Vowel shortening: @stressed open/unconditioned banned, closed-syllable _ C C legal!
    assert _rule_plausibility_and_context_multiplier(_sub({"aː": "a"}, fam=RuleFamily.VOWEL_SHIFT, pos="stressed"), inv) == 0.0
    assert (
        _rule_plausibility_and_context_multiplier(
            _sub(
                {"aː": "a"},
                fam=RuleFamily.VOWEL_SHIFT,
                rps=({"syllabic": "-"}, {"syllabic": "-"}),
                pos="stressed",
            ),
            inv,
        )
        > 0.0
    )

    # 4. Cross-major-place oral stop shifts & whitelist (+ Hawaiian t>k only when k absent).
    for bad_place in (
        _sub({"p": "t"}),
        _sub({"b": "d"}, pos="word_initial"),
        _sub({"k": "p"}),
        _sub({"g": "b"}),
        _sub({"b": "d", "p": "t", "pʰ": "tʰ"}),
        _sub({"b": "t"}, rp={"syllabic": "+", "back": "+"}),
        _sub({"t": "k"}),  # k IS in inv -> banned!
    ):
        assert _rule_plausibility_and_context_multiplier(bad_place, inv) == 0.0

    for ok_place in (
        _sub({"kʷ": "p"}),
        _sub({"gʷ": "b"}),
        _sub({"q": "k"}),
        _sub({"q": "ʔ"}),
        _sub({"c": "tʃ"}),
        _sub({"c": "k"}),
        _sub({"ʈ": "t"}),
        _sub({"ɖ": "d"}),
        _sub({"t̪": "t"}),
        _sub({"d̪": "d"}),
    ):
        assert _rule_plausibility_and_context_multiplier(ok_place, inv) > 0.0
    # Hawaiian t > k allowed ONLY when /k/ is absent from inventory!
    assert _rule_plausibility_and_context_multiplier(_sub({"t": "k"}), inv_no_k) > 0.0

    # 5. Palatalization / affrication trigger & _ $BACK_VOWEL bans.
    for bad_pal in (
        _sub({"k": "tʃ"}, fam=RuleFamily.PALATALIZATION, rp={"syllabic": "+"}),
        _sub({"t": "tʃ", "tʰ": "tʃʰ"}, fam=RuleFamily.PALATALIZATION, lp={"syllabic": "+"}),
        _sub({"g": "j"}, fam=RuleFamily.LENITION),
        _sub({"t": "ts"}, fam=RuleFamily.FORTITION, rp={"syllabic": "+", "back": "+"}),
        _sub({"d": "t"}, fam=RuleFamily.FORTITION, rp={"syllabic": "+", "back": "+"}),
    ):
        assert _rule_plausibility_and_context_multiplier(bad_pal, inv) == 0.0
    # Front-vowel palatalization and high-vowel affrication (Japanese tsu) are legal!
    assert _rule_plausibility_and_context_multiplier(_sub({"k": "tʃ"}, fam=RuleFamily.PALATALIZATION, rp=dict(_NONLOW_FRONT_VOWEL_PRED)), inv) > 0.0
    assert _rule_plausibility_and_context_multiplier(_sub({"t": "ts"}, fam=RuleFamily.FORTITION, rp={"syllabic": "+", "high": "+"}), inv) > 0.0

    # 6. Point jumps, post-nasal spirantization, & long-vowel syncope.
    for bad_pt in (
        _sub({"h": "q"}),
        _sub({"h": "ɕ"}),
        _sub({"ŋ": "w"}),
        _sub({"kː": "h"}),
        _sub({"w": "gʷ"}),  # unconditioned banned
        _sub({"t": "h"}, rp=dict(_NONLOW_FRONT_VOWEL_PRED)),  # t>h / _{e,i} banned
        _sub({"p": "f"}, lp={"syllabic": "-"}),  # generic C_ banned
        _sub({"p": "f"}, lp={"syllabic": "-", "nasal": "+"}),  # mp>mf banned
    ):
        assert _rule_plausibility_and_context_multiplier(bad_pt, inv) == 0.0

    # Allowed counterparts: #w>gʷ, t>h/V_V, t>h/_#, p>f/$LIQUID_
    assert _rule_plausibility_and_context_multiplier(_sub({"w": "gʷ"}, fam=RuleFamily.FORTITION, pos="word_initial"), inv) > 0.0
    assert _rule_plausibility_and_context_multiplier(_sub({"t": "h"}, lp={"syllabic": "+"}, rp={"syllabic": "+"}, pos="intervocalic"), inv) > 0.0
    assert _rule_plausibility_and_context_multiplier(_sub({"t": "h"}, pos="word_final"), inv) > 0.0
    assert _rule_plausibility_and_context_multiplier(_sub({"p": "f"}, lp=dict(STANDARD_NATURAL_CLASSES["LIQUID"])), inv) > 0.0

    # Long-vowel syncope banned; short-vowel syncope allowed; duplicate syncope env rejected on same branch!
    r_long_sync = ExecutableSoundRule(
        rule_id="R_LONG_SYNC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "+"},
        target_symbols=("eː",),
        left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
        syllable_position="unstressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_long_sync, inv) == 0.0

    r_short_sync = ExecutableSoundRule(
        rule_id="R_SHORT_SYNC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+", "_stressed": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}),
        syllable_position="unstressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_short_sync, inv) > 0.0

    priors = load_bundled_priors(verify_sha256=False)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=77)
    del_cands = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv,
        [],
        cfg,
        priors,
        np.random.default_rng(77),
        "R_DUP",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=6.0,
        de_submechanism="delete",
        recent_rules=(r_short_sync,),
    )
    # Exact same ˈV C _ C V prosodic environment must NOT appear again!
    assert not any(
        r.operation is RuleOperation.DELETE
        and r.syllable_position == "unstressed"
        and r.left_context_predicates == r_short_sync.left_context_predicates
        and r.right_context_predicates == r_short_sync.right_context_predicates
        for r, _ in del_cands
    )


def test_c2_slot_trajectory_cycle_detector() -> None:
    # #k -> #kʰ -> #ɣ -> #g -> #k revisit on >= 30% of affected slots is blocked!
    hist = {
        "s0": ("k", "kʰ", "ɣ"),
        "s1": ("k", "kʰ", "ɣ"),
        "s2": ("k", "kʰ", "ɣ"),
        "s3": ("p", "pʰ"),
        "s4": ("p", "pʰ"),
    }
    transitions_cycle = [
        ("s0", "g", "k"),  # revisit!
        ("s1", "g", "k"),  # revisit!
        ("s3", "b", "v"),  # fresh
        ("s4", "b", "v"),  # fresh
    ]
    assert rule_causes_slot_trajectory_cycle(transitions_cycle, hist, threshold=0.30) is True  # 50% >= 30%
    transitions_ok = [
        ("s0", "g", "k"),  # 1/4 = 25% < 30%
        ("s3", "b", "v"),
        ("s4", "b", "v"),
        ("s5", "d", "ð"),
    ]
    assert rule_causes_slot_trajectory_cycle(transitions_ok, hist, threshold=0.30) is False

    # Wired into _evaluate_candidate_homeostasis_and_info:
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=88)
    gram = SyllabificationGrammar()
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "m", "n", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    f0 = _make_word(("g", "a", "p", "e", "t", "i", "m", "o", "n", "u", "s", "l", "k", "b", "d", "a", "g"), form_id="F0")
    r_g_to_k = ExecutableSoundRule(
        rule_id="R_BACK_K",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("g",),
        explicit_mapping={"g": "k"},
        syllable_position="word_initial",
    )
    ok_no_hist, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(r_g_to_k, inv, [f0], cfg, gram)
    assert ok_no_hist is True
    rej: dict[str, int] = {}
    ok_with_hist, _, _, _, _ = _evaluate_candidate_homeostasis_and_info(
        r_g_to_k,
        inv,
        [f0],
        cfg,
        gram,
        slot_recent_history={"s0": ("k", "kʰ", "ɣ")},
        rejection_histogram=rej,
    )
    assert ok_with_hist is False
    assert rej.get("slot_trajectory_cycle", 0) == 1


def test_c2_leaf_only_phoneme_classes_preserves_stressed_only_phonemes() -> None:
    # Stressed-only ˈoː and secondary-stressed ˌeː MUST NOT be dropped!
    leaf_pc = compile_leaf_only_phoneme_classes_file(
        "SYNTH_STRESS_ONLY",
        ["p", "ˈoː", "t", "a", "k", "ˌeː", "m", "i", "³³", "-"],
    )
    toks = {e.token for e in leaf_pc.phonemes}
    assert "oː" in toks
    assert "eː" in toks
    assert "ˈoː" not in toks
    assert "ˌeː" not in toks
    cls_by_id = {c.class_id: set(c.members) for c in leaf_pc.classes}
    assert "oː" in cls_by_id["VOWEL"]
    assert "oː" in cls_by_id["LONG_VOWEL"]
    assert "eː" in cls_by_id["LONG_VOWEL"]


def test_c2_dsl_projection_parity_and_regenerate_helper() -> None:
    # 1. Multi-symbol SUBSTITUTE: exact positional alignment preserving duplicate RHS targets!
    r_merge = ExecutableSoundRule(
        rule_id="R_MERGE_MAP",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["STOP"]),
        explicit_mapping={"b": "d", "p": "t", "pʰ": "tʰ", "ʈ": "t"},
    )
    dsl_m, _ = compile_rule_dsl_projection(r_merge)
    assert dsl_m == "{b, p, pʰ, ʈ} > {d, t, tʰ, t}"

    r_v = ExecutableSoundRule(
        rule_id="R_V_LOWER",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["LONG_VOWEL"]),
        explicit_mapping={"oː": "ɔː", "eː": "ɛː"},
    )
    dsl_v, _ = compile_rule_dsl_projection(r_v)
    assert dsl_v == "{eː, oː} > {ɛː, ɔː}"

    # 2. VOWEL_HARMONY: explicit positional mapping instead of degenerate $VOWEL > $VOWEL.
    r_vh = ExecutableSoundRule(
        rule_id="R_VH_DSL",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.VOWEL_HARMONY,
        target_predicate={"syllabic": "+", "high": "+"},
        explicit_mapping={"u": "y", "i": "ɯ"},
        harmony_feature="back",
        harmony_direction="regressive",
    )
    dsl_vh, _ = compile_rule_dsl_projection(r_vh)
    assert dsl_vh == "{i, u} > {ɯ, y} / _ $VOWEL"
    assert "$VOWEL > $VOWEL" not in dsl_vh

    # 3. SPLIT: explicit aː > a ə even when split_outputs=None (derived from target_symbols)!
    r_split = ExecutableSoundRule(
        rule_id="R_SPLIT_DSL",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SPLIT,
        target_predicate={"syllabic": "+", "long": "+"},
        target_symbols=("aː",),
        syllable_position="stressed",
    )
    dsl_sp, _ = compile_rule_dsl_projection(r_split)
    assert dsl_sp == "aː > a ə / _ @stressed"
    assert "$VOWEL $VOWEL" not in dsl_sp

    # 4. COALESCE: space-separated a i > eː AND execution supports both "a+i" and "a i" keys!
    for key_fmt in ("a+i", "a i"):
        r_coal = ExecutableSoundRule(
            rule_id="R_COAL_AI",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.COALESCE,
            target_predicate={},
            target_symbols=("a",),
            second_target_predicate={},
            second_target_symbols=("i",),
            explicit_mapping={key_fmt: "eː"},
        )
        dsl_c, _ = compile_rule_dsl_projection(r_coal)
        assert dsl_c == "a i > eː"
        out_c, _, ch_c = apply_rule_to_form(_make_word(("p", "a", "i", "t")), r_coal)
        assert ch_c and [s.symbol for s in out_c.slots] == ["p", "eː", "t"]

    # 5. regenerate_rule_dsl_and_description re-syncs areal copies after recipient inventory filtering!
    r_stale = ExecutableSoundRule(
        rule_id="R_AREAL",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        target_symbols=("p", "t"),
        explicit_mapping={"p": "b", "t": "d"},
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
        syllable_position="intervocalic",
        description="Stale donor description (p>b, t>d, k>g, q>ɢ)",
    )
    synced, synced_dsl, _ = regenerate_rule_dsl_and_description(r_stale)
    assert synced_dsl == "{p, t} > {b, d} / $VOWEL _ $VOWEL"
    assert synced.description is not None
    assert "q>ɢ" not in synced.description
    assert "k>g" not in synced.description
    assert "{p, t} > {b, d}" in synced.description


# ---------------------------------------------------------------------------
# Cluster 3a: Prefix-Contaminated Donor Filter & [0.60, 0.95] c_init Clip
# ---------------------------------------------------------------------------


def test_c3a_donor_filter_and_c_init_clip() -> None:
    priors = load_bundled_priors(verify_sha256=False)
    for seed in range(100):
        cfg = SimulationConfig.from_preset(PresetName.OPEN, seed=seed)
        donor = select_donor_envelope(cfg, priors.phonotactic, np.random.default_rng(seed))
        assert donor is not None
        assert _donor_c_init_share(donor.cv_template_probs) >= 0.50, (
            f"Prefix-contaminated donor {donor.donor_id} selected on seed {seed}"
        )

    # Smooth [0.60, 0.95] c_init clipping in sample_skeleton:
    cons = ("p", "t", "k", "m", "n", "s", "l")
    vows = ("a", "e", "i", "o", "u")
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    low_c_donor = DonorEnvelope(
        donor_id="test:v_heavy",
        family_root="TestFam",
        n_words=200,
        max_onset=1,
        max_medial=0,
        max_coda=1,
        cv_template_probs={"VCV": 0.45, "VCVC": 0.30, "CVCV": 0.15, "CVC": 0.10},
        licensed_onset_classes=(),
        licensed_coda_classes=(),
        ocp_place_weight=0.5,
        vowel_harmony_weight=0.2,
        heterorganic_nc_rate=0.2,
        voicing_clash_rate=0.1,
        onset_cc_rate=0.0,
        coda_cc_rate=0.0,
    )
    s_low = PhonotacticSampler(cons, vows, donor_envelope=low_c_donor, grammar=gram)
    rng_low = np.random.default_rng(1234)
    draws_low = [s_low.sample_skeleton(rng_low, grammar=gram) for _ in range(1000)]
    c_init_low = sum(1 for sk in draws_low if sk.startswith("C")) / len(draws_low)
    assert 0.55 <= c_init_low <= 0.66

    high_c_donor = DonorEnvelope(
        donor_id="test:c_heavy",
        family_root="TestFam",
        n_words=200,
        max_onset=1,
        max_medial=0,
        max_coda=1,
        cv_template_probs={"CVCV": 0.60, "CVC": 0.395, "VCV": 0.005},
        licensed_onset_classes=(),
        licensed_coda_classes=(),
        ocp_place_weight=0.5,
        vowel_harmony_weight=0.2,
        heterorganic_nc_rate=0.2,
        voicing_clash_rate=0.1,
        onset_cc_rate=0.0,
        coda_cc_rate=0.0,
    )
    s_high = PhonotacticSampler(cons, vows, donor_envelope=high_c_donor, grammar=gram)
    rng_high = np.random.default_rng(5678)
    draws_high = [s_high.sample_skeleton(rng_high, grammar=gram) for _ in range(1000)]
    c_init_high = sum(1 for sk in draws_high if sk.startswith("C")) / len(draws_high)
    assert 0.91 <= c_init_high <= 0.975


# ---------------------------------------------------------------------------
# Cluster 4a-4c: Sinosphere Paragoge Ban, INSERT Tone Docking, REDOCKED, MOP
# ---------------------------------------------------------------------------


def test_c4_tonal_sinosphere_paragoge_ban_epenthesis_docking_redock_and_mop() -> None:
    priors = load_bundled_priors(verify_sha256=False)
    cfg_sino = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=404)
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    inv_sino = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "l", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "ə"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "³³", "B": "²¹⁴", "C": "³⁵", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
        sandhi_regime=SandhiRegime.NONE,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )

    # 1. Hard-ban word-final vowel paragoge in TONAL_SINOSPHERE and ToneRegime.COMPLEX!
    r_paragoge = ExecutableSoundRule(
        rule_id="R_PARAG",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        syllable_position="word_final",
        insert_symbol="ə",
        insert_side="after",
    )
    assert _rule_plausibility_and_context_multiplier(r_paragoge, inv_sino, config=cfg_sino) == 0.0
    assert adapt_rule_for_recipient_branch(r_paragoge, inv_sino, cfg_sino, new_rule_id="R_ADAPT_P") is None

    ep_cands = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv_sino,
        [],
        cfg_sino,
        priors,
        np.random.default_rng(404),
        "R_SINO_EP",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=3.5,
        de_submechanism="epenthesis",
    )
    assert not any(
        r.operation is RuleOperation.EPENTHESIS
        and r.syllable_position == "word_final"
        and r.insert_symbol is not None
        and get_feature_vector(r.insert_symbol)["syllabic"] == "+"
        for r, _ in ep_cands
    )

    # 2. EPENTHESIS inserting vowel nuclei (including ə and before + compound boundaries) in
    #    omnisyllabic tone system ALWAYS docks a valid active tone from tone_realization_map!
    g_sino = SyllabificationGrammar(
        max_onset=2,
        max_coda=1,
        allow_medial_glide=True,
        allow_medial_liquid=False,
        medial_glide_only=True,
        licensed_onset_classes=("obstruent_glide", "medial_glide_only"),
    )
    w_comp = syllabify_word(
        _make_word(
            ("p", "t", "a", "k", "a"),
            boundaries=((2, "+"),),
            morph_splits=((0, 3, "m1", MorphRole.ROOT), (3, 5, "m2", MorphRole.COMPOUND_STEM)),
            tones=(
                ToneAuto(tone_id="t0", targets=("M",), docked_nucleus_slot_id="s2", surface_chao="³³", tone_category="A"),
                ToneAuto(tone_id="t1", targets=("M", "H"), docked_nucleus_slot_id="s4", surface_chao="³⁵", tone_category="C"),
            ),
        ),
        grammar=g_sino,
        stress_system="none",
    )
    r_anap = ExecutableSoundRule(
        rule_id="R_ANAP_SCHWA",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="ə",
        insert_side="after",
    )
    out_ep, _, ch_ep = apply_rule_to_form(
        w_comp,
        r_anap,
        grammar=g_sino,
        prosody_cfg=p_cfg,
        tone_map=inv_sino.copy_tone_map(),
        inventory=inv_sino,
    )
    assert ch_ep is True
    assert len(out_ep.syllables) == 3
    # Every syllable (including epenthesized ə before +) has a valid active tone!
    assert all(syl.tone_id is not None for syl in out_ep.syllables)
    assert len(out_ep.tones) == 3
    for t in out_ep.tones:
        assert t.tone_category in inv_sino.tone_realization_map
        assert t.surface_chao in inv_sino.tone_realization_map.values()

    # 3. resolve_redocked_tone_category eliminates literal "REDOCKED" everywhere (no "REDOCKED1"!).
    tmap_4 = {"A": "³³", "B": "²¹⁴", "C": "³⁵", "D": "⁴⁴", "E": "⁵¹"}
    assert resolve_redocked_tone_category("⁵¹", "³³", tmap_4) == "E"
    assert resolve_redocked_tone_category("⁵³¹", "³³", tmap_4) == "E"
    assert resolve_redocked_tone_category("³⁴", "³³", tmap_4) in ("A", "C")
    assert resolve_redocked_tone_category(None, "³⁵", tmap_4) == "C"
    assert resolve_redocked_tone_category("⁵¹", "¹¹", {}) != "REDOCKED"
    assert resolve_redocked_tone_category("⁵¹", "¹¹", None) != "REDOCKED"

    # Deletion redock -> REGISTROGENESIS_ONSET must NEVER emit "REDOCKED" or "REDOCKED1"!
    w_red = syllabify_word(
        _make_word(
            ("b", "a", "t", "i"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁵⁵", tone_category="C"),
                ToneAuto(tone_id="t1", targets=("L",), docked_nucleus_slot_id="s3", surface_chao="¹¹", tone_category="B"),
            ),
        ),
        grammar=g_sino,
        stress_system="none",
    )
    red_tones, _ = resolve_floating_tones_on_deletion(
        slots_before=w_red.slots,
        surviving_slots=w_red.slots[:3],
        deleted_slot_ids={"s3"},
        existing_tones=w_red.tones,
        prosody_cfg=p_cfg,
        tone_map=inv_sino.copy_tone_map(),
        inventory=inv_sino,
        grammar=g_sino,
    )
    assert len(red_tones) == 1
    assert red_tones[0].tone_category in inv_sino.tone_realization_map
    assert red_tones[0].tone_category != "REDOCKED"

    w_post_red = syllabify_word(
        _make_word(("b", "a", "t"), tones=red_tones),
        grammar=g_sino,
        stress_system="none",
    )
    stage2_map = {"A1": "⁵⁵", "A2": "²¹", "B1": "³⁵", "B2": "¹³", "C1": "⁵¹", "C2": "³¹", "D1": "⁴⁴", "D2": "²²"}
    reg_out, _, _ = apply_onset_registrogenesis_to_form(
        w_post_red,
        tone_map=stage2_map,
        prosody_cfg=p_cfg,
        grammar=g_sino,
    )
    for t in reg_out.tones:
        assert t.tone_category is not None
        assert "REDOCKED" not in t.tone_category
        assert t.tone_category in stage2_map

    # 4. General licensed-onset maximal-onset syllabification (kak.ma, kap.ma, kak.sa heterosyllabic;
    #    Sinosphere kak.ra heterosyllabic; checked D tone retained on kak⁴⁴.ma³³!).
    g_gen = SyllabificationGrammar(max_onset=2, max_coda=1, allow_medial_glide=True)
    for segs, exp_coda_0, exp_ons_1 in (
        (("k", "a", "k", "m", "a"), ("s2",), ("s3",)),
        (("k", "a", "p", "m", "a"), ("s2",), ("s3",)),
        (("k", "a", "k", "s", "a"), ("s2",), ("s3",)),
        (("k", "a", "p", "r", "a"), (), ("s2", "s3")),  # general obstruent+liquid onset stays licit!
    ):
        ws = syllabify_word(_make_word(segs), grammar=g_gen, stress_system="none")
        assert len(ws.syllables) == 2
        assert ws.syllables[0].coda_slot_ids == exp_coda_0, f"Unexpected coda for {segs}: {ws.syllables}"
        assert ws.syllables[1].onset_slot_ids + ws.syllables[1].medial_slot_ids == exp_ons_1

    # Under Sinosphere medial_glide_only=True: kak.ra stays heterosyllabic while ka.kwa stays CGV!
    w_kakra = syllabify_word(_make_word(("k", "a", "k", "r", "a")), grammar=g_sino, stress_system="none")
    assert w_kakra.syllables[0].coda_slot_ids == ("s2",)
    assert w_kakra.syllables[1].onset_slot_ids == ("s3",)

    w_kakwa = syllabify_word(_make_word(("k", "a", "k", "w", "a")), grammar=g_sino, stress_system="none")
    assert w_kakwa.syllables[0].coda_slot_ids == ()
    assert w_kakwa.syllables[1].onset_slot_ids == ("s2",)
    assert w_kakwa.syllables[1].medial_slot_ids == ("s3",)

    # Checked D-tone syllable kak⁴⁴.ma³³ retains coda k and checked D tone through intraword constraints!
    w_kakma = syllabify_word(
        _make_word(
            ("k", "a", "k", "m", "a"),
            tones=(
                ToneAuto(tone_id="t0", targets=("H",), docked_nucleus_slot_id="s1", surface_chao="⁴⁴", tone_category="D"),
                ToneAuto(tone_id="t1", targets=("M",), docked_nucleus_slot_id="s4", surface_chao="³³", tone_category="A"),
            ),
        ),
        grammar=g_sino,
        stress_system="none",
    )
    assert w_kakma.syllables[0].coda_slot_ids == ("s2",)
    assert is_checked_syllable(w_kakma.syllables[0], {s.slot_id: s for s in w_kakma.slots}) is True
    constrained_km, _ = apply_intraword_tone_constraints(w_kakma, inv_sino, p_cfg, grammar=g_sino)
    assert constrained_km.tones[0].tone_category == "D"
    assert constrained_km.tones[0].surface_chao == "⁴⁴"
    assert constrained_km.serialize_tokens() == ("k", "a", "k", "⁴⁴", "m", "a", "³³")


def test_x1_iter2_positional_set_map_split_coalesce_fre_roundtrip() -> None:
    """Verify Iteration-2 positional braced SUBSTITUTE, SPLIT, and COALESCE execute identically in ForwardRuleEngine."""
    from pathlib import Path
    import sys

    cr_repo = Path("/Users/acraev/Work/cognate-reconstruction")
    if not cr_repo.exists():
        pytest.skip("Sibling cognate-reconstruction repository not present")
    if str(cr_repo) not in sys.path:
        sys.path.insert(0, str(cr_repo))

    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
    from conlang_cognate_generation.phonology.rules import compile_phoneme_classes_file

    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "pʰ", "tʰ", "ʈ", "m", "n", "s", "l"),
        vowels=("a", "e", "i", "o", "u", "eː", "oː", "aː", "ɛː", "ɔː", "ə"),
    )
    rules = (
        ExecutableSoundRule(
            rule_id="R_POS_DUP",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            explicit_mapping={"b": "d", "p": "t", "pʰ": "tʰ", "ʈ": "t"},
        ),
        ExecutableSoundRule(
            rule_id="R_POS_VOW",
            rule_family=RuleFamily.VOWEL_SHIFT,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={},
            explicit_mapping={"oː": "ɔː", "eː": "ɛː"},
        ),
        ExecutableSoundRule(
            rule_id="R_SPLIT_EXPLICIT",
            rule_family=RuleFamily.VOWEL_SHIFT,
            operation=RuleOperation.SPLIT,
            target_predicate={"syllabic": "+", "long": "+"},
            target_symbols=("aː",),
        ),
        ExecutableSoundRule(
            rule_id="R_COAL_SPACE",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.COALESCE,
            target_predicate={},
            target_symbols=("a",),
            second_target_predicate={},
            second_target_symbols=("i",),
            explicit_mapping={"a i": "eː"},
        ),
    )
    pcf = compile_phoneme_classes_file("SYNTH_ITER2_X1", rules, [inv])
    eng = ForwardRuleEngine(
        phoneme_classes={c.class_id: list(c.members) for c in pcf.classes},
        candidate_inventory=inv.all_segments,
    )
    probe = ("b", "a", "p", "eː", "pʰ", "oː", "ʈ", "aː", "a", "i", "t")
    for rule in rules:
        dsl, _ = compile_rule_dsl_projection(rule, inventory_segments=inv.all_segments)
        parsed = eng.parse(dsl, rule_id=rule.rule_id)
        sp_out = tuple(s.symbol for s in apply_rule_to_form(_make_word(probe), rule)[0].slots)
        cr_out = tuple(eng.apply_rule(parsed, list(probe)).output_segments)
        assert sp_out == cr_out, f"X1 mismatch on {rule.rule_id} ({dsl!r}): {sp_out} vs {cr_out}"
