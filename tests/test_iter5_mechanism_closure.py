"""Iteration-5 Slice-A regression tests for RCA (Articulatory Discipline & Trigger Coherence),
RCB (100% DELETE Neogrammarian ForwardRuleEngine Parity & Coda C1 Cluster Reduction),
RCD.3 (Candidate-Level Per-Root-Morph Vowel Guard), RCD.4b (`no_high_front_unrounded_vowel` soft tail),
and RCD.4c (`build_identical_vowel_coalesce_rule` explicit COALESCE helper).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _calibrate_delete_minimality_gates,
    _evaluate_candidate_homeostasis_and_info,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    build_identical_vowel_coalesce_rule,
    classify_rule_family_from_mapping,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    regenerate_rule_dsl_and_description,
    sample_next_sound_rule,
    score_typology_tail,
    validate_post_rule_inventory_floors,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar, syllabify_word
from conlang_cognate_generation.priors import load_bundled_priors
from conlang_cognate_generation.schemas import (
    BoundarySlot,
    Morph,
    MorphRole,
    PresetName,
    ProsodyToneConfig,
    RuleFamily,
    SegSlot,
    SimulationConfig,
    ToneAuto,
    WordForm,
)


def _make_word(
    symbols: tuple[str, ...],
    *,
    form_id: str = "F_TEST",
    concept_id: str = "CONCEPT_001",
    variety_id: str = "N00",
    tones: tuple[ToneAuto, ...] = (),
    boundaries: tuple[tuple[int, str], ...] = (),
    morph_roles: tuple[MorphRole, ...] | None = None,
    stress_system: str = "none",
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    if boundaries:
        cut_indices = sorted(idx for idx, _ in boundaries)
        slot_list: list[SegSlot] = []
        seg_morph_ids: list[str] = []
        cur_m = 0
        for i, sym in enumerate(symbols):
            mid = f"m_{cur_m}"
            seg_morph_ids.append(mid)
            slot_list.append(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id=mid))
            if i in cut_indices:
                cur_m += 1
        seen_mids = list(dict.fromkeys(seg_morph_ids))
        roles = morph_roles if morph_roles is not None else tuple(MorphRole.ROOT for _ in seen_mids)
        morphs = tuple(
            Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=roles[idx])
            for idx, mid in enumerate(seen_mids)
        )
        b_marks = tuple(
            BoundarySlot(
                boundary_id=f"b{bi}",
                after_slot_index=idx,
                symbol=sym,  # type: ignore[arg-type]
                left_morph_id=seg_morph_ids[idx],
                right_morph_id=seg_morph_ids[idx + 1],
            )
            for bi, (idx, sym) in enumerate(boundaries)
        )
        slots = tuple(slot_list)
    else:
        role0 = morph_roles[0] if morph_roles else MorphRole.ROOT
        slots = tuple(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="m_root") for i, sym in enumerate(symbols))
        morphs = (Morph(morph_id="m_root", etymon_id="ETY_0", role=role0),)
        b_marks = ()
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        etymon_id="ETY_0",
        cell_id="citation",
        slots=slots,
        morphs=morphs,
        boundaries=b_marks,
        tones=tones,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(), stress_system=stress_system)


def _load_forward_engine():
    cr_root = Path("/Users/acraev/Work/cognate-reconstruction")
    if not cr_root.exists():
        pytest.skip("cognate-reconstruction repo not present")
    if str(cr_root) not in sys.path:
        sys.path.insert(0, str(cr_root))
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, parse_forward_rule

    return ForwardRuleEngine, parse_forward_rule


def _form_to_fer_tokens(form: WordForm, *, include_stress: bool) -> tuple[str, ...]:
    b_map = {b.after_slot_index: b.symbol for b in form.boundaries}
    stressed_nucs = (
        {syl.nucleus_slot_ids[0] for syl in form.syllables if syl.stressed and syl.nucleus_slot_ids}
        if include_stress
        else set()
    )
    out: list[str] = []
    for i, sl in enumerate(form.slots):
        out.append(("ˈ" + sl.symbol) if sl.slot_id in stressed_nucs else sl.symbol)
        if i in b_map:
            out.append(b_map[i])
    return tuple(out)


# ============================================================================
# RCA.1 & RCA.2: Vowel Back+Round Discipline & Nasal-Trigger Coherence
# ============================================================================


def test_rca1_vowel_back_round_discipline_and_low_vowel_carveout() -> None:
    round_v = {"syllabic": "+", "round": "+"}
    back_v = {"syllabic": "+", "back": "+"}

    # FAM_03 #1: simultaneous back '-'->'+' AND round '-'->'+' without round/back trigger is BANNED.
    for src, dst in (("i", "u"), ("e", "o"), ("ɛ", "ɔ"), ("iː", "uː"), ("eː", "oː")):
        for pos in ("any", "stressed", "unstressed", "word_final"):
            assert is_articulatory_step_plausible(src, dst, syllable_pos=pos) is False
        # Allowed when triggered by adjacent [+round] or [+back] segment.
        assert is_articulatory_step_plausible(src, dst, right_ctx=round_v) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=round_v) is True
        assert is_articulatory_step_plausible(src, dst, right_ctx=back_v) is True

    # CRITICAL #286 RCA.1 carve-out: central low /a, aː/ (back == '0') rounding to o / ɔ / ɒ / ɔː stays LEGAL!
    for src, dst in (("a", "o"), ("a", "ɔ"), ("a", "ɒ"), ("aː", "ɔː"), ("aː", "oː")):
        assert is_articulatory_step_plausible(src, dst) is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="stressed") is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_final") is True

    # FAM_03 #1 combined class rule {a, e, i} > {o, o, u} / @stressed is blocked by rule plausibility.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_fam03 = ExecutableSoundRule(
        rule_id="R_FAM03_1",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        target_symbols=("a", "e", "i"),
        explicit_mapping={"a": "o", "e": "o", "i": "u"},
        syllable_position="stressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_fam03, inv) == 0.0


def test_rca2_vowel_fronting_nasal_coherence_and_coronal_carveout() -> None:
    generic_nasal = {"syllabic": "-", "nasal": "+"}
    nasal_class = dict(STANDARD_NATURAL_CLASSES["NASAL"])
    labial_m = {"syllabic": "-", "sonorant": "+", "nasal": "+", "labial": "+", "coronal": "-"}
    velar_ng = {"syllabic": "-", "sonorant": "+", "nasal": "+", "dorsal": "+", "back": "+", "coronal": "-"}
    coronal_n = {"syllabic": "-", "sonorant": "+", "nasal": "+", "coronal": "+", "anterior": "+"}
    coronal_c = {"syllabic": "-", "coronal": "+"}
    palatal_ny = {"syllabic": "-", "sonorant": "+", "nasal": "+", "dorsal": "+", "back": "-", "high": "+"}

    # FAM_01 #2: {a, o, u} > {e, ø, y} / _ [+nasal, -syllabic] (or _ m, _ ŋ) is BANNED!
    for src, dst in (("a", "e"), ("o", "ø"), ("u", "y"), ("u", "i")):
        for bad_ctx in (generic_nasal, nasal_class, labial_m, velar_ng):
            assert is_articulatory_step_plausible(src, dst, right_ctx=bad_ctx) is False
            assert is_articulatory_step_plausible(src, dst, left_ctx=bad_ctx) is False

    # #286 RCA.2 carve-out: coronal fronting before {n, t, s, l} (Lhasa Tibetan *kun > kʏ̃) & palatal ɲ LEGAL!
    for src, dst in (("u", "y"), ("o", "ø"), ("a", "e")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=coronal_n) is True
        assert is_articulatory_step_plausible(src, dst, right_ctx=coronal_c) is True
        assert is_articulatory_step_plausible(src, dst, right_ctx=palatal_ny) is True

    # Nasalization and raising before generic [+nasal] remain 100% legal!
    for src, dst in (("a", "ã"), ("u", "ũ"), ("e", "i"), ("o", "u"), ("a", "ə")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=generic_nasal) is True


# ============================================================================
# RCA.3, RCA.4, RCA.5: Consonant Single-Step Axis Discipline & Carve-Outs
# ============================================================================


def test_rca3_deaffrication_prenasal_voicing_and_rhotacism() -> None:
    v_ctx = {"syllabic": "+"}
    vless_c = {"syllabic": "-", "voice": "-"}
    vcd_c = {"syllabic": "-", "voice": "+"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "z", "ʃ", "ʒ", "dʒ", "dz", "ⁿd", "r", "ɹ", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # FAM_03 #3 & #2: unconditioned dʒ > ʃ and ⁿd > s (or ⁿd > t) BANNED; voicing-preserving legal!
    assert is_articulatory_step_plausible("dʒ", "ʃ") is False
    assert is_articulatory_step_plausible("dʒ", "ʃ", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is False
    assert is_articulatory_step_plausible("dʒ", "ʃ", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("dʒ", "ʒ") is True
    assert is_articulatory_step_plausible("dz", "z") is True
    assert is_articulatory_step_plausible("ⁿd", "s") is False
    assert is_articulatory_step_plausible("ⁿd", "s", syllable_pos="word_final") is False
    assert is_articulatory_step_plausible("ⁿd", "t") is False
    assert is_articulatory_step_plausible("ⁿd", "d") is True
    assert is_articulatory_step_plausible("ⁿd", "n") is True
    assert is_articulatory_step_plausible("ᵐb", "b") is True
    assert is_articulatory_step_plausible("ᵐb", "m") is True

    # #286 RCA.6 carve-out: unconditioned voiced-fricative devoicing ʒ > ʃ, z > s (Spanish) LEGAL!
    assert is_articulatory_step_plausible("ʒ", "ʃ") is True
    assert is_articulatory_step_plausible("z", "s") is True

    # #286 RCA.3 Rhotacism: ban 1-step voiceless sibilant -> voiced rhotic (FAM_01 #4, FAM_07 #2).
    for rhot in ("r", "ɾ", "ɹ"):
        assert is_articulatory_step_plausible("s", rhot) is False
        assert is_articulatory_step_plausible("s", rhot, syllable_pos="word_initial") is False
        assert is_articulatory_step_plausible("s", rhot, syllable_pos="unstressed") is False
        assert is_articulatory_step_plausible("s", rhot, right_ctx=vless_c) is False
        assert is_articulatory_step_plausible("s", rhot, left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is False

    # Keep s > z / V_V, z > r / V_V, z > r / @coda, and low-weight coda sandhi s > r / _ [+voice C] LEGAL!
    assert is_articulatory_step_plausible("s", "z", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("z", "r", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("z", "r", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("z", "r", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("z", "r", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("z", "r") is False
    assert is_articulatory_step_plausible("z", "r", right_ctx=vless_c) is False
    assert is_articulatory_step_plausible("s", "r", right_ctx=vcd_c, syllable_pos="coda") is True

    r_sandhi = ExecutableSoundRule(
        rule_id="R_SANDHI_SR",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("s",),
        explicit_mapping={"s": "r"},
        right_context_predicate={"syllabic": "-", "voice": "+"},
        syllable_position="coda",
    )
    assert 0.0 < _rule_plausibility_and_context_multiplier(r_sandhi, inv) <= 0.25


def test_rca4_nasal_fricative_and_trill_tap_glide_bans_with_carveouts() -> None:
    v_ctx = {"syllabic": "+"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "v", "β", "ɣ", "z", "s", "r", "ɾ", "ɹ", "l", "w", "ʋ"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # FAM_05 #2: 1-step nasal -> oral obstruent fricative (ŋ > ɣ, n > z) BANNED.
    for s, d in (("ŋ", "ɣ"), ("n", "z"), ("n", "ð"), ("m", "f"), ("ŋ", "x")):
        assert is_articulatory_step_plausible(s, d) is False
        assert is_articulatory_step_plausible(s, d, left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is False
    # Non-intervocalic m > v / β also banned.
    assert is_articulatory_step_plausible("m", "v") is False
    assert is_articulatory_step_plausible("m", "v", syllable_pos="word_initial") is False

    # #286 RCA.4 carve-outs: Irish lenition m > v / β / w in V_V (low weight), ŋ > g, ŋ > n LEGAL!
    assert is_articulatory_step_plausible("m", "v", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("m", "β", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("m", "w", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("ŋ", "g") is True
    assert is_articulatory_step_plausible("ŋ", "n") is True
    r_irish_mv = ExecutableSoundRule(
        rule_id="R_IRISH_MV",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("m",),
        explicit_mapping={"m": "v"},
        left_context_predicate=v_ctx,
        right_context_predicate=v_ctx,
        syllable_position="intervocalic",
    )
    assert 0.0 < _rule_plausibility_and_context_multiplier(r_irish_mv, inv) <= 0.25

    # FAM_02 #1: trill/tap (r, ɾ) -> labiovelar glide w BANNED everywhere.
    for rhot in ("r", "ɾ", "ɽ", "ʀ"):
        assert is_articulatory_step_plausible(rhot, "w") is False
        assert is_articulatory_step_plausible(rhot, "w", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is False
        assert is_articulatory_step_plausible(rhot, "w", syllable_pos="coda") is False

    # #286 RCA.4 carve-outs: lateral l > w and approximant ɹ > ʋ / w stay 100% LEGAL!
    assert is_articulatory_step_plausible("l", "w", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("l", "w", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("ɹ", "w", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("ɹ", "w", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("ɹ", "ʋ") is True


def test_rca5_front_vowel_spirantization_and_coronal_assibilation_carveout() -> None:
    front_v = {"syllabic": "+", "back": "-", "low": "-"}
    pal_j = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"}

    # FAM_01 #3: 1-step stop -> secondary-palatalized fricative (p / pʰ > ɸʲ) BANNED everywhere.
    for s, d in (("p", "ɸʲ"), ("pʰ", "ɸʲ"), ("k", "xʲ"), ("t", "sʲ")):
        assert is_articulatory_step_plausible(s, d, right_ctx=front_v) is False
        assert is_articulatory_step_plausible(s, d) is False

    # Non-palatal {p, k} > {ɸ, f, x, ɣ} specifically conditioned on _ $FRONT_VOWEL BANNED.
    for s, d in (("p", "ɸ"), ("p", "f"), ("k", "x"), ("g", "ɣ"), ("b", "β")):
        assert is_articulatory_step_plausible(s, d, right_ctx=front_v) is False

    # #286 RCA.5 carve-out: coronal assibilation t > ts / s / _ {i, j} and palatal k > ç / _ i LEGAL!
    for trig in (front_v, pal_j):
        assert is_articulatory_step_plausible("t", "ts", right_ctx=trig) is True
        assert is_articulatory_step_plausible("t", "s", right_ctx=trig) is True
        assert is_articulatory_step_plausible("t", "tʃ", right_ctx=trig) is True
        assert is_articulatory_step_plausible("k", "ç", right_ctx=trig) is True
        assert is_articulatory_step_plausible("k", "tʃ", right_ctx=trig) is True


# ============================================================================
# RCA.6: Trigger Coherence (Labial Nasals, Labialization, Devoicing, Labels)
# ============================================================================


def test_rca6_trigger_coherence_nasals_labialization_devoicing_and_family_labels() -> None:
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "ɲ", "s", "z", "ʃ", "ʒ", "v", "β", "l", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. Labial nasal neutralization (m > n, m > ŋ): FAM_06 #1 (#m > #n) & FAM_01 #1 (m > ŋ) BANNED!
    assert is_articulatory_step_plausible("m", "n", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("m", "n") is False
    assert is_articulatory_step_plausible("m", "ŋ") is False
    assert is_articulatory_step_plausible("m", "ŋ", syllable_pos="word_initial") is False
    # Final/coda and homorganic consonant trigger remain LEGAL; dorsal/palatal ŋ > n, ɲ > n LEGAL!
    assert is_articulatory_step_plausible("m", "n", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("m", "ŋ", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("m", "n", right_ctx={"syllabic": "-", "coronal": "+"}) is True
    assert is_articulatory_step_plausible("m", "ŋ", right_ctx={"syllabic": "-", "dorsal": "+"}) is True
    assert is_articulatory_step_plausible("ŋ", "n") is True
    assert is_articulatory_step_plausible("ɲ", "n") is True

    # 2. classify_rule_family_from_mapping: ŋ > n -> ASSIMILATION, w > v/b -> FORTITION (never PALATALIZATION!).
    r_ng_n = ExecutableSoundRule(
        rule_id="R_NG_N",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("ŋ",),
        explicit_mapping={"ŋ": "n"},
    )
    assert classify_rule_family_from_mapping(r_ng_n) is RuleFamily.ASSIMILATION
    for w_dst in ("v", "b", "β"):
        r_w = ExecutableSoundRule(
            rule_id="R_W_FORT",
            rule_family=RuleFamily.PALATALIZATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-"},
            target_symbols=("w",),
            explicit_mapping={"w": w_dst},
            syllable_position="word_initial",
        )
        assert classify_rule_family_from_mapping(r_w) is RuleFamily.FORTITION
    # True palatalizations stay PALATALIZATION!
    for p_dst in ("c", "kʲ", "tʃ", "ʃ"):
        r_pal = ExecutableSoundRule(
            rule_id="R_PAL",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-"},
            target_symbols=("k",),
            explicit_mapping={"k": p_dst},
            right_context_predicate={"syllabic": "+", "back": "-", "low": "-"},
        )
        assert classify_rule_family_from_mapping(r_pal) is RuleFamily.PALATALIZATION

    # 3. Consonant labialization: ban _ $CONSONANT (FAM_04 C3) and _ w in SUBSTITUTE; allow _ [+round V] & COALESCE!
    gen_c = {"syllabic": "-"}
    round_v = {"syllabic": "+", "round": "+"}
    glide_w = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "round": "+"}
    assert is_articulatory_step_plausible("k", "kʷ", right_ctx=gen_c) is False
    assert is_articulatory_step_plausible("g", "gʷ", right_ctx=gen_c) is False
    assert is_articulatory_step_plausible("k", "kʷ") is False
    assert is_articulatory_step_plausible("k", "kʷ", right_ctx=glide_w, operation=RuleOperation.SUBSTITUTE) is False
    assert is_articulatory_step_plausible("k", "kʷ", right_ctx=round_v, operation=RuleOperation.SUBSTITUTE) is True
    assert is_articulatory_step_plausible("k", "kʷ", left_ctx=round_v, operation=RuleOperation.SUBSTITUTE) is True
    assert is_articulatory_step_plausible("k", "kʷ", operation=RuleOperation.COALESCE) is True

    # Candidate-level guard rejects SUBSTITUTE creating Cʷ w (e.g. u k w a -> u kʷ w a) in forms OR candidate_forms!
    r_left_lab = ExecutableSoundRule(
        rule_id="R_LEFT_LAB",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+"},
        target_symbols=("k",),
        explicit_mapping={"k": "kʷ"},
        left_context_predicate=round_v,
    )
    safe_words = [
        _make_word(("p", "a", "t", "i", "k"), form_id="W1", concept_id="C1"),
        _make_word(("b", "e", "d", "u", "g"), form_id="W2", concept_id="C2"),
        _make_word(("m", "o", "n", "a", "s"), form_id="W3", concept_id="C3"),
        _make_word(("l", "u", "k", "a"), form_id="W4", concept_id="C4"),
    ]
    bad_kw_word = _make_word(("l", "u", "k", "w", "a"), form_id="W_BAD_KW", concept_id="C5")
    hist_kw: dict[str, int] = {}
    ok_kw, *_ = _evaluate_candidate_homeostasis_and_info(
        r_left_lab, inv, safe_words, cfg, gram, rejection_histogram=hist_kw, candidate_forms=[bad_kw_word]
    )
    assert ok_kw is False and hist_kw.get("substitute_creates_labialized_before_w", 0) == 1
    assert (
        adapt_rule_for_recipient_branch(
            r_left_lab, inv, cfg, new_rule_id="R_AD_KW", lexical_words=[("l", "u", "k", "w", "a")]
        )
        is None
    )

    # 4. Prevocalic/postvocalic obstruent devoicing (FAM_05 #1): b > p / _ $VOWEL & $VOWEL _ BANNED;
    #    #b > p, -b > -p, b > p / _ [-voice], and unconditioned b > p / ʒ > ʃ LEGAL!
    any_v = {"syllabic": "+"}
    vless_c = {"syllabic": "-", "voice": "-"}
    assert is_articulatory_step_plausible("b", "p", right_ctx=any_v) is False
    assert is_articulatory_step_plausible("b", "p", left_ctx=any_v) is False
    assert is_articulatory_step_plausible("d", "t", right_ctx=any_v) is False
    assert is_articulatory_step_plausible("b", "p", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("b", "p", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("b", "p", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("b", "p", right_ctx=vless_c) is True
    assert is_articulatory_step_plausible("b", "p") is True


# ============================================================================
# RCB: Zero-Hidden-Skip DELETE ForwardRuleEngine Parity & Coda C1 Reduction
# ============================================================================


def test_rcb_delete_zero_hidden_skip_parity_and_coda_c1_cluster_reduction() -> None:
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    rng = np.random.default_rng(7)
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=7)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "l", "r", "h", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. _calibrate_delete_minimality_gates returns (1, 1) so 3-slot CVC monosyllables (mak->ma, ten->te)
    #    apply cleanly with 100% ForwardRuleEngine parity (no hidden min_domain_slots_after=3 skips!).
    assert _calibrate_delete_minimality_gates({"syllabic": "-"}, ("k",), "word_final", rng) == (1, 1)
    assert _calibrate_delete_minimality_gates(STANDARD_NATURAL_CLASSES["NASAL"], (), "word_final", rng) == (1, 1)
    assert _calibrate_delete_minimality_gates({"syllabic": "+"}, ("a",), "word_final", rng) == (1, 1)

    r_del_k = ExecutableSoundRule(
        rule_id="R_DEL_K_WF",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "dorsal": "+"},
        target_symbols=("k",),
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    r_del_n = ExecutableSoundRule(
        rule_id="R_DEL_NAS_WF",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    for r_del, raw_in, expected in (
        (r_del_k, ("m", "a", "k"), ("m", "a")),
        (r_del_n, ("t", "e", "n"), ("t", "e")),
    ):
        wf = _make_word(raw_in, grammar=gram)
        out_ccg, _, changed = apply_rule_to_form(wf, r_del, grammar=gram)
        dsl, _ = compile_rule_dsl_projection(r_del, inventory_segments=inv.all_segments)
        out_fer = eng.apply_rule(parse_forward_rule(dsl, rule_id=r_del.rule_id), raw_in).output_segments
        assert changed is True
        assert tuple(s.symbol for s in out_ccg.slots) == expected == out_fer

    # 2. Zero-tolerance hidden-guard parity check: ANY hidden skip (>0, even 1%) rejects candidate!
    r_del_k_hidden = ExecutableSoundRule(
        rule_id="R_DEL_K_HIDDEN3",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "dorsal": "+"},
        target_symbols=("k",),
        syllable_position="word_final",
        min_domain_slots_after=3,  # secretly skips 3-slot `m a k`!
        min_domain_syllables_before=1,
    )
    lex_forms = [
        _make_word(("p", "a", "t", "i", "k"), form_id="F1", concept_id="C1", grammar=gram),
        _make_word(("b", "e", "d", "u", "g"), form_id="F2", concept_id="C2", grammar=gram),
        _make_word(("m", "o", "n", "a", "s"), form_id="F3", concept_id="C3", grammar=gram),
        _make_word(("l", "e", "r", "o", "k"), form_id="F4", concept_id="C4", grammar=gram),
        _make_word(("k", "a", "p", "a"), form_id="F5", concept_id="C5", grammar=gram),
        _make_word(("k", "o", "t", "e"), form_id="F6", concept_id="C6", grammar=gram),
        _make_word(("m", "a", "k"), form_id="F7", concept_id="C7", grammar=gram),
    ]
    hist_hid: dict[str, int] = {}
    ok_hid, *_ = _evaluate_candidate_homeostasis_and_info(
        r_del_k_hidden, inv, lex_forms, cfg, gram, rejection_histogram=hist_hid
    )
    assert ok_hid is False and hist_hid.get("delete_hidden_guard_blocked", 0) == 1
    # Same rule with min_domain_slots_after=1 PASSES cleanly (0 hidden skips)!
    hist_ok: dict[str, int] = {}
    ok_clean, *_ = _evaluate_candidate_homeostasis_and_info(
        r_del_k, inv, lex_forms, cfg, gram, rejection_histogram=hist_ok
    )
    assert ok_clean is True and not hist_ok
    # Recipient areal adaptation ALSO rejects hidden-skip DELETE rules!
    assert (
        adapt_rule_for_recipient_branch(
            r_del_k_hidden, inv, cfg, new_rule_id="R_AD_HID", recipient_forms=lex_forms
        )
        is None
    )
    assert (
        adapt_rule_for_recipient_branch(
            r_del_k_hidden, inv, cfg, new_rule_id="R_AD_HID_W", lexical_words=[("m", "a", "k")]
        )
        is None
    )

    # 3. RCB.2: Generic post-consonantal `$CONSONANT > Ø / $CONSONANT _` BANNED;
    #    pre-consonantal post-vocalic coda deletion `$CONSONANT > Ø / $VOWEL _ $OBSTRUENT` drops C1 cleanly!
    r_bad_onset_del = ExecutableSoundRule(
        rule_id="R_BAD_C_AFTER_C",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        left_context_predicate={"syllabic": "-"},
    )
    assert _rule_plausibility_and_context_multiplier(r_bad_onset_del, inv) == 0.0

    r_good_coda_del = ExecutableSoundRule(
        rule_id="R_GOOD_CODA_C1",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["CONSONANT"]),
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "-", "sonorant": "-"},
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    assert _rule_plausibility_and_context_multiplier(r_good_coda_del, inv) > 0.0
    dsl_c1, _ = compile_rule_dsl_projection(r_good_coda_del, inventory_segments=inv.all_segments)
    parsed_c1 = parse_forward_rule(dsl_c1, rule_id=r_good_coda_del.rule_id)
    for raw_in, expected in (
        (("g", "e", "n", "t", "u"), ("g", "e", "t", "u")),
        (("m", "o", "p", "k", "e"), ("m", "o", "k", "e")),
        (("t", "w", "a"), ("t", "w", "a")),
        (("p", "l", "a"), ("p", "l", "a")),
    ):
        wf = _make_word(raw_in, grammar=gram)
        out_ccg, _, _ = apply_rule_to_form(wf, r_good_coda_del, grammar=gram)
        out_fer = eng.apply_rule(parsed_c1, raw_in).output_segments
        assert tuple(s.symbol for s in out_ccg.slots) == expected == out_fer


def test_rcb_sampled_delete_rules_non_starvation_and_100pct_fre_parity() -> None:
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    priors = load_bundled_priors()
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "f", "h", "ʔ", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    raw_words = [
        ("p", "a", "t", "a", "k"), ("k", "e", "m", "i", "n"), ("b", "o", "n", "u"), ("t", "i", "l", "a"),
        ("s", "u", "r", "e", "t"), ("d", "a", "g", "o"), ("m", "a", "k"), ("t", "e", "n"),
        ("g", "e", "n", "t", "u"), ("m", "o", "p", "k", "e"), ("f", "i", "n", "a", "l", "e"),
        ("k", "o", "l", "o", "m", "a"), ("t", "a", "r", "i", "n", "u"), ("h", "a", "p", "a"),
    ]
    props = {f: (1.0 if f is RuleFamily.DELETION_EPENTHESIS else 0.0) for f in RuleFamily}
    for preset in (PresetName.STANDARD, PresetName.TONAL_SINOSPHERE, PresetName.FUSIONAL_PARADIGMATIC):
        cfg = SimulationConfig.from_preset(preset, seed=123)
        gram = SyllabificationGrammar(
            max_onset=cfg.phonology.initial_max_onset or 2,
            max_coda=cfg.phonology.initial_max_coda or 1,
        )
        forms = [
            _make_word(w, form_id=f"W{i}", concept_id=f"C{i:02d}", stress_system=cfg.prosody_tone.stress_system, grammar=gram)
            for i, w in enumerate(raw_words)
        ]
        del_count = 0
        for seed in range(15):
            sampled = sample_next_sound_rule(
                inv, forms, props, cfg, priors, np.random.default_rng(7000 + seed), grammar=gram
            )
            for r in sampled:
                if r.operation is RuleOperation.DELETE:
                    del_count += 1
                    dsl, _ = compile_rule_dsl_projection(r, inventory_segments=inv.all_segments)
                    parsed = parse_forward_rule(dsl, rule_id=r.rule_id)
                    for f in forms:
                        out_ccg, _, _ = apply_rule_to_form(f, r, grammar=gram, prosody_cfg=cfg.prosody_tone)
                        fer_in = _form_to_fer_tokens(f, include_stress=(cfg.prosody_tone.stress_system != "none"))
                        fer_out = eng.apply_rule(parsed, fer_in).output_segments
                        fer_bare = tuple(t.lstrip("ˈˌ") for t in fer_out if t not in ("+", "-"))
                        assert tuple(s.symbol for s in out_ccg.slots) == fer_bare, (
                            f"Parity mismatch on {preset.value} {dsl}: {fer_in} -> CCG={tuple(s.symbol for s in out_ccg.slots)} vs FER={fer_bare}"
                        )
        assert del_count >= 3, f"DELETE starved on {preset.value}: only {del_count}/15"


# ============================================================================
# RCD.3 (Per-Root-Morph Vowel Guard), RCD.4b (Soft Tail), RCD.4c (COALESCE)
# ============================================================================


def test_rcd3_candidate_level_per_root_morph_vowel_guard() -> None:
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=55)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_apoc_a = ExecutableSoundRule(
        rule_id="R_APOC_A",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "low": "+", "long": "-"},
        target_symbols=("a",),
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"_boundary": "#"},),
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )

    core_forms = [
        _make_word(("p", "a", "t", "a"), form_id="C1", concept_id="C1", grammar=gram),
        _make_word(("k", "e", "m", "i"), form_id="C2", concept_id="C2", grammar=gram),
        _make_word(("b", "o", "n", "u"), form_id="C3", concept_id="C3", grammar=gram),
        _make_word(("d", "u", "g", "o"), form_id="C4", concept_id="C4", grammar=gram),
        _make_word(("n", "a"), form_id="C5", concept_id="C5", grammar=gram),
        _make_word(("s", "a", "l", "e"), form_id="C6", concept_id="C6", grammar=gram),
    ]
    # FAM_07 #3: prefixed paradigm cell `[prefix: r i - root: n a]` would lose root's sole vowel!
    pfv_prefixed = _make_word(
        ("r", "i", "n", "a"),
        form_id="C5_pfv",
        concept_id="C5",
        boundaries=((1, "-"),),
        morph_roles=(MorphRole.PREFIX, MorphRole.ROOT),
        grammar=gram,
    )
    # Suffix-only deletion `[root: p a t - suffix: a] -> [root: p a t]` keeps root's vowel -> ALLOWED!
    suffixed_ok = _make_word(
        ("p", "a", "t", "a"),
        form_id="C1_pl",
        concept_id="C1",
        boundaries=((2, "-"),),
        morph_roles=(MorphRole.ROOT, MorphRole.SUFFIX),
        grammar=gram,
    )

    # 1. Without pfv_prefixed (only suffixed_ok in candidate_forms): PASSES!
    ok_s, *_ = _evaluate_candidate_homeostasis_and_info(
        r_apoc_a, inv, core_forms, cfg, gram, candidate_forms=[suffixed_ok]
    )
    assert ok_s is True

    # 2. With pfv_prefixed in candidate_forms: REJECTED at candidate level!
    hist_rm: dict[str, int] = {}
    ok_rm, *_ = _evaluate_candidate_homeostasis_and_info(
        r_apoc_a, inv, core_forms, cfg, gram, rejection_histogram=hist_rm, candidate_forms=[pfv_prefixed]
    )
    assert ok_rm is False and hist_rm.get("delete_empties_root_morph_vowels", 0) == 1

    # 3. Direct apply_rule_to_form has NO hidden site-level morph guard (preserves 100% FRE parity!).
    out_ccg, _, ch = apply_rule_to_form(pfv_prefixed, r_apoc_a, grammar=gram)
    dsl_ap, _ = compile_rule_dsl_projection(r_apoc_a, inventory_segments=inv.all_segments)
    out_fer = eng.apply_rule(parse_forward_rule(dsl_ap, rule_id=r_apoc_a.rule_id), ("r", "i", "-", "n", "a")).output_segments
    assert ch is True
    assert tuple(s.symbol for s in out_ccg.slots) == ("r", "i", "n")
    assert tuple(t for t in out_fer if t != "-") == ("r", "i", "n")


def test_rcd4b_no_high_front_unrounded_vowel_soft_tail_tag() -> None:
    base = {"p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "a", "e", "i", "o", "u"}

    # 1. Losing {i, iː, ɪ} WITHOUT {y, ø, œ} -> soft tag "no_high_front_unrounded_vowel" (0.35), NOT hard floor!
    no_i = base - {"i"}
    assert validate_post_rule_inventory_floors(no_i, base, strict_tail=False) == (True, "ok")
    mult_no_i, tags_no_i = score_typology_tail(no_i, base)
    assert tags_no_i == ("no_high_front_unrounded_vowel",)
    assert mult_no_i == pytest.approx(0.35)

    # 2. Losing {i, iː, ɪ} WITH {y, ø, œ} present -> stronger "front_rounded_without_i" (0.15)!
    no_i_with_y = (base - {"i"}) | {"y"}
    mult_y, tags_y = score_typology_tail(no_i_with_y, base)
    assert tags_y == ("front_rounded_without_i",)
    assert mult_y == pytest.approx(0.15)

    # 3. Core count >= 2 -> < 2 detection also triggers "no_high_front_unrounded_vowel".
    pre_cnt = {s: 5 for s in base}
    post_cnt = {**pre_cnt, "i": 1}
    mult_cnt, tags_cnt = score_typology_tail(base, base, post_counts=post_cnt, pre_counts=pre_cnt)
    assert tags_cnt == ("no_high_front_unrounded_vowel",)
    assert mult_cnt == pytest.approx(0.35)


def test_rcd4c_build_identical_vowel_coalesce_rule_and_fre_parity() -> None:
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    pcfg = ProsodyToneConfig(stress_system="initial")
    inv_segs = ("p", "t", "k", "m", "n", "a", "e", "i", "o", "u")

    # 1. < 2 forms with adjacent identical vowels (or across `+` compound boundary) -> returns None.
    w_single = _make_word(("t", "i", "i", "a"), form_id="F1", stress_system="initial", grammar=gram)
    w_compound = _make_word(
        ("p", "i", "i", "k"),
        form_id="F2",
        boundaries=((1, "+"),),
        morph_roles=(MorphRole.COMPOUND_STEM, MorphRole.COMPOUND_STEM),
        grammar=gram,
    )
    assert (
        build_identical_vowel_coalesce_rule(
            [w_single, w_compound],
            branch_id="N00->L01",
            rule_index=3,
            step_order=5,
            time_from_root_ky=1.2,
            inventory_segments=inv_segs,
        )
        is None
    )

    # 2. >= 2 forms with adjacent `i i` within `+` domain (FAM_06 Med #1 `t ˈi i a -> t ˈiː a`) -> explicit COALESCE!
    w_second = _make_word(("p", "i", "i", "k"), form_id="F3", stress_system="initial", grammar=gram)
    w_short = _make_word(("i", "i"), form_id="F4", stress_system="initial", grammar=gram)
    coal_rule = build_identical_vowel_coalesce_rule(
        [w_single, w_second, w_short],
        branch_id="N00->L01",
        rule_index=3,
        step_order=5,
        time_from_root_ky=1.2,
        inventory_segments=inv_segs,
    )
    assert coal_rule is not None
    assert coal_rule.operation is RuleOperation.COALESCE
    assert coal_rule.min_domain_slots_after == 1
    dsl, refs = compile_rule_dsl_projection(coal_rule, inventory_segments=inv_segs)
    assert dsl == "i i > iː"
    assert refs == ()

    # Exact replay parity between rules.apply_rule_to_form and ForwardRuleEngine (including stress ˈ!).
    parsed_coal = parse_forward_rule(dsl, rule_id=coal_rule.rule_id)
    for wf, exp_bare, exp_fer in (
        (w_single, ("t", "iː", "a"), ("t", "ˈiː", "a")),
        (w_second, ("p", "iː", "k"), ("p", "ˈiː", "k")),
        (w_short, ("iː",), ("ˈiː",)),
        (w_compound, ("p", "i", "i", "k"), ("p", "i", "+", "i", "k")),
    ):
        out_ccg, _, _ = apply_rule_to_form(wf, coal_rule, grammar=gram, prosody_cfg=pcfg)
        fer_in = _form_to_fer_tokens(wf, include_stress=(wf is not w_compound))
        fer_out = eng.apply_rule(parsed_coal, fer_in).output_segments
        assert tuple(s.symbol for s in out_ccg.slots) == exp_bare
        assert fer_out == exp_fer

    # 3. Never synthesizes banned long schwa `əː`: falls back cleanly to `ə ə > ə`.
    w_s1 = _make_word(("p", "ə", "ə", "t"), form_id="S1", grammar=gram)
    w_s2 = _make_word(("k", "ə", "ə", "n"), form_id="S2", grammar=gram)
    coal_schwa = build_identical_vowel_coalesce_rule(
        [w_s1, w_s2],
        branch_id="N00->L02",
        rule_index=4,
        step_order=6,
        time_from_root_ky=1.5,
        inventory_segments=(*inv_segs, "ə", "aː"),
    )
    assert coal_schwa is not None
    dsl_s, _ = compile_rule_dsl_projection(coal_schwa, inventory_segments=(*inv_segs, "ə", "aː"))
    assert dsl_s == "ə ə > ə"
    assert "əː" not in dsl_s
