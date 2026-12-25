"""Iteration-4 Slice-A unit & cross-repo parity tests for B1, B2, Tier-(a)/(b) floors, B4.1, B4.2, B5.1.

Covers:
- B1.1: Intervocalic (V_V) and word-initial (#_V vs #_C) consonant DELETE target whitelists
  (hard-banning blanket `$CONSONANT > Ø / V_V`, allowing weak singletons/pairs + Spanish `{β,ð,ɣ}` + `#_C` cluster reduction).
- B1.2: Candidate-level `VVV+` / `0-C` polysyllable / `>2%` site-block-rate dry-run guard in
  `_evaluate_candidate_homeostasis_and_info` and `adapt_rule_for_recipient_branch`, plus defense-in-depth in `apply_rule_to_form`.
- B2.1: Front-vowel (`_ $FRONT_VOWEL`) anti-assimilation blacklist (#277 Q2) preserving Finnish `t>s/_i`, `dʒ>ʒ/_i`, `V_i` lenition.
- B2.2: Generic `_ $CONSONANT` vowel polarity flip ban (keeping place-specific triggers legal), `#_` vowel back/round ban (keeping `#e>i`),
  `V_V` obstruent fortition / laryngeal->oral / `+spread_glottis` ban, `C_` voicing `[+voice]` requirement, ejective->voiced-continuant ban,
  and live `ForwardRuleEngine` DSL round-trip parity on `[+continuant, -syllabic]` & `[+continuant, -syllabic, +voice]`.
- B2.3: Bidirectional palatal trigger for `n>ɲ, l>ʎ`, sonorant devoicing trigger (`[-voice]` or `_#`), glide constraints (`#j>h`, `V_V j>ʝ/dʒ`
  low-weight allowed; `w/j>ʔ`, `-j>-dʒ`, `sylpos="any" j>dʒ` banned), single-place vs whole-series breathy stop genesis, exotic `ʔʷ/ʔː/əː` prevention,
  and `TONAL_SINOSPHERE` `@onset` re-scoping before rejection.
- B2.4: Martinet `_push` pre-RNG frequency-ratio guard (0 RNG draws consumed on hapax/low-ratio merger), hard 1-dim cap + Grimm-safe feature
  non-reversal (`bʰ>b>p>f` legal; `g>ɣ...ɣ>kʰ` and `b>p...p>v` banned), and unconditioned `i>y` push ban.
- Tier-(a)/(b) Anti-Vanilla-ization (#277 Q1): minimal non-degeneracy hard floors (`validate_post_rule_inventory_floors`) + WALS-calibrated
  `score_typology_tail` soft priors with core `count >= 2` tracking and per-node `>= 2` pre-tag cap (`mult == 0.0`).
- B4.1: Non-final `ɐ` and `ɜ` always receive/retain tone in `OMNISYLLABIC_CONTOUR` (`_REDUCED_MINOR_VOWELS == {"ə", "ɨ"}`).
- B4.2: Multi-consonant onset cluster devoicing in `REGISTROGENESIS_ONSET` (`z g eː -> s k eː L`, `s b a -> s p a L`, `b l a -> p l a L`,
  `p l a -> p l a H`, `z g a + d b u -> s k a L + t p u L`, `z g a d b u -> s k a d L p u L`) with exact parity against `ForwardRuleEngine`.
- B5.1: Same-branch duplicate `(op, dsl)` guard (`×0.3` with intervening site-creator, hard-reject without) and hard ban on 2nd `@stressed`
  general lengthening unless `had_prosody_shift_since_lengthening=True`.
- Non-starvation check across presets (`STANDARD`, `TONAL_SINOSPHERE`, `HIGH_CONTACT_SPRACHBUND`).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES, get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    _REDUCED_MINOR_VOWELS,
    apply_onset_registrogenesis_to_form,
    build_registrogenesis_onset_mapping,
    is_reduced_minor_presyllable,
)
from conlang_cognate_generation.phonology.rules import (
    SINOSPHERE_ALLOWED_CODAS,
    ExecutableSoundRule,
    RuleOperation,
    _build_martinet_push_chain_escape,
    _evaluate_candidate_homeostasis_and_info,
    _is_valid_martinet_consonant_push_escape,
    _is_valid_vowel_push_escape,
    _passes_martinet_push_frequency_guard,
    _resolve_series_delta_mapping,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    sample_next_sound_rule,
    score_typology_tail,
    to_chronological_rule_truth,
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
    SandhiRegime,
    SegSlot,
    SimulationConfig,
    ToneAuto,
    ToneDomain,
    ToneRegime,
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
    stress_system: str = "none",
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    if boundaries:
        # Build distinct morphs across boundary splits so BoundarySlot morph IDs are valid.
        cut_indices = sorted(idx for idx, _ in boundaries)
        morph_list: list[Morph] = []
        slot_list: list[SegSlot] = []
        seg_morph_ids: list[str] = []
        cur_m = 0
        for i, sym in enumerate(symbols):
            mid = f"m_root_{cur_m}"
            seg_morph_ids.append(mid)
            slot_list.append(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id=mid))
            if i in cut_indices:
                cur_m += 1
        seen_mids = list(dict.fromkeys(seg_morph_ids))
        for mid in seen_mids:
            morph_list.append(Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=MorphRole.ROOT))
        slots = tuple(slot_list)
        morphs = tuple(morph_list)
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
    else:
        slots = tuple(SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="m_root") for i, sym in enumerate(symbols))
        morphs = (Morph(morph_id="m_root", etymon_id="ETY_0", role=MorphRole.ROOT),)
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


# ============================================================================
# B1: Consonant DELETE Whitelist & Candidate-Level Anti-VVV+ / 0-C Guard
# ============================================================================


def test_b1_consonant_delete_whitelists_v_v_and_initial() -> None:
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "z", "h", "ʔ", "j", "w", "β", "ð", "ɣ", "ɸ", "ɾ", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. Blanket $CONSONANT > Ø in V_V and #_V MUST be hard-banned (FAM_02 C1 & FAM_03 H1).
    r_blanket_iv = ExecutableSoundRule(
        rule_id="R_BLANKET_IV",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
        syllable_position="intervocalic",
    )
    assert _rule_plausibility_and_context_multiplier(r_blanket_iv, inv) == 0.0

    r_blanket_init = ExecutableSoundRule(
        rule_id="R_BLANKET_INIT",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        syllable_position="word_initial",
    )
    assert _rule_plausibility_and_context_multiplier(r_blanket_init, inv) == 0.0

    # 2. Non-weak targets in V_V (stops, nasals, sibilants, trills) & >2 unrelated targets rejected.
    for bad_tgts in (("p",), ("t", "k"), ("n",), ("s", "z"), ("r",), ("h", "j", "l"), ("h", "l")):
        r_bad_iv = ExecutableSoundRule(
            rule_id="R_BAD_IV",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={"syllabic": "-"},
            target_symbols=bad_tgts,
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
        )
        assert _rule_plausibility_and_context_multiplier(r_bad_iv, inv) == 0.0, f"Should reject {bad_tgts}"

    # 3. Valid weak targets in V_V (<= 2 same-manner or laryngeals, plus Spanish {β, ð, ɣ} spirants).
    for good_tgts in (("h",), ("h", "ʔ"), ("j", "w"), ("ð",), ("β", "ð", "ɣ"), ("ɸ",), ("ɾ",), ("l",)):
        r_good_iv = ExecutableSoundRule(
            rule_id="R_GOOD_IV",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={"syllabic": "-"},
            target_symbols=good_tgts,
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
        )
        assert _rule_plausibility_and_context_multiplier(r_good_iv, inv) > 0.0, f"Should allow {good_tgts}"

    # 4. Word-initial #_V whitelist vs #_C cluster reduction (#277 Q2: kn>n, ps>s legal!).
    for bad_wi in (("d",), ("k",), ("n",), ("l",), ("ð",), ("h", "j", "w")):
        r_bad_wi = ExecutableSoundRule(
            rule_id="R_BAD_WI",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={"syllabic": "-"},
            target_symbols=bad_wi,
            syllable_position="word_initial",
        )
        assert _rule_plausibility_and_context_multiplier(r_bad_wi, inv) == 0.0

    for good_wi in (("h",), ("h", "ʔ"), ("j", "w"), ("ɸ",)):
        r_good_wi = ExecutableSoundRule(
            rule_id="R_GOOD_WI",
            rule_family=RuleFamily.DELETION_EPENTHESIS,
            operation=RuleOperation.DELETE,
            target_predicate={"syllabic": "-"},
            target_symbols=good_wi,
            syllable_position="word_initial",
        )
        assert _rule_plausibility_and_context_multiplier(r_good_wi, inv) > 0.0

    # Onset cluster reduction (#k > Ø / # _ n) MUST remain allowed.
    r_init_cluster = ExecutableSoundRule(
        rule_id="R_INIT_CLUSTER",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        target_symbols=("k",),
        right_context_predicate={"syllabic": "-", "nasal": "+"},
        syllable_position="word_initial",
    )
    assert _rule_plausibility_and_context_multiplier(r_init_cluster, inv) > 0.0


def test_b1_candidate_level_vvv_zero_c_block_rate_and_defense_in_depth() -> None:
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=7)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "h"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_del_h_iv = ExecutableSoundRule(
        rule_id="R_DEL_H_IV",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        target_symbols=("h",),
        left_context_predicate={"syllabic": "+"},
        right_context_predicate={"syllabic": "+"},
        syllable_position="intervocalic",
        min_domain_slots_after=2,
    )

    # 1. Iter-7 SP2: apply_rule_to_form applies accepted rules regularly with ZERO silent
    #    per-form skips (100% ForwardRuleEngine parity); VVV+ / 0-C / antigemination rejection
    #    is enforced strictly at candidate-proposal & areal-acceptance time (Section 2-4 below).
    w_vvv = _make_word(("p", "a", "h", "e", "i"), form_id="F1")
    out_vvv, _, ch_vvv = apply_rule_to_form(w_vvv, r_del_h_iv, grammar=gram)
    assert ch_vvv is True and tuple(s.symbol for s in out_vvv.slots) == ("p", "a", "e", "i")

    w_zero_c = _make_word(("a", "h", "a"), form_id="F2")
    out_zc, _, ch_zc = apply_rule_to_form(w_zero_c, r_del_h_iv, grammar=gram)
    assert ch_zc is True and tuple(s.symbol for s in out_zc.slots) == ("a", "a")

    w_ok = _make_word(("p", "a", "h", "a"), form_id="F3")
    out_ok, _, ch_ok = apply_rule_to_form(w_ok, r_del_h_iv, grammar=gram)
    assert ch_ok is True and tuple(s.symbol for s in out_ok.slots) == ("p", "a", "a")

    r_del_h_init = ExecutableSoundRule(
        rule_id="R_DEL_H_WI",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        target_symbols=("h",),
        syllable_position="word_initial",
        min_domain_slots_after=1,
    )
    w_mono = _make_word(("h", "a"), form_id="F4")
    out_mono, _, ch_mono = apply_rule_to_form(w_mono, r_del_h_init, grammar=gram)
    assert ch_mono is True and tuple(s.symbol for s in out_mono.slots) == ("a",)

    # 2. Candidate-level rejection in _evaluate_candidate_homeostasis_and_info:
    #    rejects candidate if unguarded deletion would create ANY new VVV+ or 0-C polysyllable!
    base_words = [
        _make_word(("p", "a", "t", "i", "k"), form_id="B1", concept_id="C1"),
        _make_word(("b", "e", "d", "u", "g"), form_id="B2", concept_id="C2"),
        _make_word(("m", "o", "n", "a", "s"), form_id="B3", concept_id="C3"),
        _make_word(("p", "a", "l", "e", "k"), form_id="B4", concept_id="C4"),
        _make_word(("t", "i", "k", "o", "m"), form_id="B5", concept_id="C5"),
        _make_word(("p", "a", "h", "a"), form_id="B6", concept_id="C6"),
    ]
    hist_vvv: dict[str, int] = {}
    ok_vvv, *_ = _evaluate_candidate_homeostasis_and_info(
        r_del_h_iv, inv, [*base_words, w_vvv], cfg, gram, rejection_histogram=hist_vvv
    )
    assert ok_vvv is False and hist_vvv.get("delete_creates_vvv", 0) == 1

    hist_zc: dict[str, int] = {}
    ok_zc, *_ = _evaluate_candidate_homeostasis_and_info(
        r_del_h_iv, inv, [*base_words, w_zero_c], cfg, gram, rejection_histogram=hist_zc
    )
    assert ok_zc is False and hist_zc.get("delete_creates_zero_c_polysyllable", 0) == 1

    # 3. >2% site-level hard-pronounceability block rate rejects candidate (e.g. antigemination p h p -> pp).
    r_del_h_c = ExecutableSoundRule(
        rule_id="R_DEL_H_C",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-"},
        target_symbols=("h",),
        left_context_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        min_domain_slots_after=2,
    )
    w_gem_block = _make_word(("a", "p", "h", "p", "a"), form_id="G1", concept_id="C7")
    hist_blk: dict[str, int] = {}
    ok_blk, *_ = _evaluate_candidate_homeostasis_and_info(
        r_del_h_c, inv, [*base_words, w_gem_block], cfg, gram, rejection_histogram=hist_blk
    )
    assert ok_blk is False and hist_blk.get("delete_site_block_rate_exceeded", 0) == 1

    # 4. Recipient-side areal adaptation ALSO rejects VVV+ / 0-C consonant DELETE on lexical_words.
    assert (
        adapt_rule_for_recipient_branch(
            r_del_h_iv, inv, cfg, new_rule_id="R_AD_VVV", lexical_words=[("p", "a", "h", "e", "i")]
        )
        is None
    )
    assert (
        adapt_rule_for_recipient_branch(
            r_del_h_iv, inv, cfg, new_rule_id="R_AD_ZC", lexical_words=[("a", "h", "a")]
        )
        is None
    )
    assert (
        adapt_rule_for_recipient_branch(
            r_del_h_iv, inv, cfg, new_rule_id="R_AD_OK", lexical_words=[("p", "a", "h", "a")]
        )
        is not None
    )


# ============================================================================
# B2: Context Directionality, DSL Bracket Parity, Sonorants/Glides, Sinosphere, Martinet
# ============================================================================


def test_b2_front_vowel_and_vowel_context_directionality() -> None:
    front_ctx = {"syllabic": "+", "back": "-"}
    gen_c_ctx = {"syllabic": "-"}
    labial_c_ctx = {"syllabic": "-", "labial": "+"}
    palatal_g_ctx = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"}

    # B2.1: Front-vowel anti-assimilation blacklist
    for v_src, v_dst in (("i", "u"), ("a", "o"), ("eː", "oː"), ("i", "e"), ("e", "a")):
        assert is_articulatory_step_plausible(v_src, v_dst, right_ctx=front_ctx) is False
    for v_src, v_dst in (("a", "e"), ("a", "æ"), ("o", "ø"), ("u", "y"), ("e", "i"), ("o", "u")):
        assert is_articulatory_step_plausible(v_src, v_dst, right_ctx=front_ctx) is True

    for c_src, c_dst in (("ɲ", "n"), ("ʃ", "s"), ("ʂ", "h"), ("dʒ", "tʃ"), ("g", "ts"), ("k", "q")):
        assert is_articulatory_step_plausible(c_src, c_dst, right_ctx=front_ctx) is False
    # Finnish t>s/_i, dʒ>ʒ/_i, palatalizations, and V_i lenition ALL remain legal (#277 Q2)!
    for c_src, c_dst in (("k", "tʃ"), ("g", "dʒ"), ("k", "ts"), ("g", "dz"), ("t", "s"), ("dʒ", "ʒ"), ("n", "ɲ"), ("l", "ʎ")):
        assert is_articulatory_step_plausible(c_src, c_dst, right_ctx=front_ctx) is True
    assert is_articulatory_step_plausible("p", "b", left_ctx={"syllabic": "+"}, right_ctx=front_ctx, syllable_pos="intervocalic") is True

    # B2.2: Generic _ $CONSONANT vowel polarity flips banned; place-specific triggers legal.
    for v_src, v_dst in (("e", "u"), ("o", "e"), ("a", "e"), ("u", "y"), ("ə", "u")):
        assert is_articulatory_step_plausible(v_src, v_dst, right_ctx=gen_c_ctx) is False
    assert is_articulatory_step_plausible("ə", "u", right_ctx=labial_c_ctx) is True
    assert is_articulatory_step_plausible("u", "y", right_ctx=palatal_g_ctx) is True
    assert is_articulatory_step_plausible("ə", "u") is False  # abrupt unconditioned ə>u banned

    # B2.2: `# _` vowel backness/rounding flips banned, height raising allowed (#277 Q2).
    for v_src, v_dst in (("a", "e"), ("o", "ø"), ("ɯ", "i")):
        assert is_articulatory_step_plausible(v_src, v_dst, syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("e", "i", syllable_pos="word_initial") is True

    # B2.2: V_V obstruent fortition, laryngeal->oral, and +spread_glottis creation banned.
    v_ctx = {"syllabic": "+"}
    for c_src, c_dst in (("ɸ", "pʰ"), ("ɸ", "p"), ("f", "p"), ("h", "x"), ("b", "bʰ"), ("d", "dʰ"), ("g", "gʰ")):
        assert (
            is_articulatory_step_plausible(
                c_src, c_dst, left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic", inventory_segments=("pʰ", "b", "d", "g", "ɸ", "h")
            )
            is False
        )

    # B2.2: C_ voicing requires [+voice] left context; ejective->voiced continuant banned, kʼ>g allowed at low weight.
    assert is_articulatory_step_plausible("kʲ", "ɣʲ", left_ctx={"syllabic": "-", "continuant": "+"}) is False
    assert is_articulatory_step_plausible("kʲ", "ɣʲ", left_ctx={"syllabic": "-", "continuant": "+", "voice": "+"}) is True
    assert is_articulatory_step_plausible("kʼʲ", "ɣʲ", left_ctx={"syllabic": "-", "continuant": "+", "voice": "+"}) is False
    assert is_articulatory_step_plausible("kʼ", "ɣ") is False
    assert is_articulatory_step_plausible("kʼ", "g") is True
    inv_ej = PhonemeInventory(consonants=("p", "t", "k", "kʼ", "b", "d", "g", "m", "n", "s"), vowels=("a", "e", "i", "o", "u"))
    r_ej_g = ExecutableSoundRule(
        rule_id="R_EJ_G",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("kʼ",),
        explicit_mapping={"kʼ": "g"},
    )
    assert 0.0 < _rule_plausibility_and_context_multiplier(r_ej_g, inv_ej) <= 0.25


def test_b2_dsl_bracket_projection_and_forward_rule_engine_parity() -> None:
    cr_root = Path("/Users/acraev/Work/cognate-reconstruction")
    if not cr_root.exists():
        pytest.skip("cognate-reconstruction repo not present")
    if str(cr_root) not in sys.path:
        sys.path.insert(0, str(cr_root))
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, parse_forward_rule

    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "f", "v", "s", "z", "x", "ɣ", "l", "r", "m", "n", "h"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. {"syllabic": "-", "continuant": "+"} MUST project [+continuant, -syllabic], NEVER $CONSONANT!
    r_cont = ExecutableSoundRule(
        rule_id="R_POST_CONT_SPIR",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
        target_symbols=("k", "p"),
        explicit_mapping={"k": "x", "p": "f"},
        left_context_predicate={"syllabic": "-", "continuant": "+"},
    )
    dsl_cont, refs_cont = compile_rule_dsl_projection(r_cont, inventory_segments=inv.all_segments)
    assert "[+continuant, -syllabic]" in dsl_cont
    assert "$CONSONANT" not in dsl_cont
    assert refs_cont == ()

    # 2. {"syllabic": "-", "continuant": "+", "voice": "+"} MUST project [+continuant, -syllabic, +voice]!
    r_vcont = ExecutableSoundRule(
        rule_id="R_POST_VCONT_VOI",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("k",),
        explicit_mapping={"k": "ɣ"},
        left_context_predicate={"syllabic": "-", "continuant": "+", "voice": "+"},
    )
    dsl_vcont, _ = compile_rule_dsl_projection(r_vcont, inventory_segments=inv.all_segments)
    assert "[+continuant, -syllabic, +voice]" in dsl_vcont
    assert "$CONSONANT" not in dsl_vcont

    # 3. Exact replay parity between rules.apply_rule_to_form and CR ForwardRuleEngine!
    eng = ForwardRuleEngine()
    parsed_cont = parse_forward_rule(dsl_cont, rule_id=r_cont.rule_id)
    parsed_vcont = parse_forward_rule(dsl_vcont, rule_id=r_vcont.rule_id)

    for segs in (("s", "k", "a"), ("z", "k", "a"), ("l", "k", "a"), ("p", "k", "a"), ("n", "k", "a"), ("s", "p", "a"), ("m", "p", "a")):
        wf = _make_word(segs)
        out_ccg_1, _, _ = apply_rule_to_form(wf, r_cont)
        out_fer_1 = eng.apply_rule(parsed_cont, segs).output_segments
        assert tuple(s.symbol for s in out_ccg_1.slots) == out_fer_1, f"Mismatch on {segs} for {dsl_cont}"

        out_ccg_2, _, _ = apply_rule_to_form(wf, r_vcont)
        out_fer_2 = eng.apply_rule(parsed_vcont, segs).output_segments
        assert tuple(s.symbol for s in out_ccg_2.slots) == out_fer_2, f"Mismatch on {segs} for {dsl_vcont}"
    # Verify exact semantics: s k a does NOT voice under r_vcont, while z k a and l k a DO!
    assert eng.apply_rule(parsed_vcont, ("s", "k", "a")).output_segments == ("s", "k", "a")
    assert eng.apply_rule(parsed_vcont, ("z", "k", "a")).output_segments == ("z", "ɣ", "a")
    assert eng.apply_rule(parsed_vcont, ("l", "k", "a")).output_segments == ("l", "ɣ", "a")


def test_b2_sonorants_glides_breathy_exotic_and_sinosphere_onset_rescoping() -> None:
    front_v = {"syllabic": "+", "back": "-"}
    pal_j = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"}
    vless_c = {"syllabic": "-", "voice": "-"}
    v_ctx = {"syllabic": "+"}

    # 1. n>ɲ and l>ʎ require front/palatal trigger on EITHER side (_i, i_, _j, j_), never unconditioned or #_.
    for s, d in (("n", "ɲ"), ("l", "ʎ")):
        assert is_articulatory_step_plausible(s, d) is False
        assert is_articulatory_step_plausible(s, d, syllable_pos="word_initial") is False
        assert is_articulatory_step_plausible(s, d, right_ctx=front_v) is True
        assert is_articulatory_step_plausible(s, d, left_ctx=front_v) is True
        assert is_articulatory_step_plausible(s, d, right_ctx=pal_j) is True
        assert is_articulatory_step_plausible(s, d, left_ctx=pal_j) is True

    # 2. Sonorant devoicing requires adjacent [-voice]/[+sg] OR word-final pausal `_ #` (#277 Q2).
    for s, d in (("l", "l̥"), ("r", "r̥"), ("m", "m̥"), ("n", "n̥")):
        assert is_articulatory_step_plausible(s, d) is False
        assert is_articulatory_step_plausible(s, d, left_ctx=vless_c) is True
        assert is_articulatory_step_plausible(s, d, right_ctx=vless_c) is True
        assert is_articulatory_step_plausible(s, d, syllable_pos="word_final") is True

    # 3. Glides: ban w>ʔ, j>ʔ, w>h, non-init j>h, coda -j>-dʒ/-w>-v, sylpos=any j>dʒ;
    #    allow #j>dʒ, #j>h (Greek), w>v/V_V, j>ʝ/dʒ/V_V (Italian), and post-labial p j > p dʒ.
    assert is_articulatory_step_plausible("w", "ʔ") is False
    assert is_articulatory_step_plausible("j", "ʔ") is False
    assert is_articulatory_step_plausible("w", "h") is False
    assert is_articulatory_step_plausible("w", "h", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("j", "h") is False
    assert is_articulatory_step_plausible("j", "h", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("j", "dʒ") is False
    assert is_articulatory_step_plausible("j", "dʒ", syllable_pos="coda") is False
    assert is_articulatory_step_plausible("w", "v", syllable_pos="coda") is False
    assert is_articulatory_step_plausible("j", "dʒ", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("w", "v", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("j", "ʝ", left_ctx=v_ctx, right_ctx=v_ctx, syllable_pos="intervocalic") is True
    assert is_articulatory_step_plausible("j", "dʒ", left_ctx={"syllabic": "-", "labial": "+"}) is True

    # 4. Single-place breathy genesis banned without aspirated/breathy stop; whole-series allowed (#277 Q2).
    plain_inv = PhonemeInventory(consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l"), vowels=("a", "e", "i", "o", "u"))
    asp_inv = PhonemeInventory(consonants=("p", "t", "k", "pʰ", "b", "d", "g", "m", "n", "s", "l"), vowels=("a", "e", "i", "o", "u"))
    assert is_articulatory_step_plausible("b", "bʰ", syllable_pos="word_initial", inventory_segments=plain_inv.all_segments) is False
    assert is_articulatory_step_plausible("b", "bʰ", syllable_pos="word_initial", inventory_segments=asp_inv.all_segments) is True
    r_series_bh = ExecutableSoundRule(
        rule_id="R_SERIES_BH",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"]),
        target_symbols=("b", "d", "g"),
        explicit_mapping={"b": "bʰ", "d": "dʰ", "g": "gʰ"},
        syllable_position="word_initial",
    )
    assert _rule_plausibility_and_context_multiplier(r_series_bh, plain_inv) > 0.0

    # 5. Exotic ʔʷ / ʔː / əː synthesis banned and cleanly mapped in _resolve_series_delta_mapping.
    assert is_articulatory_step_plausible("kʷ", "ʔʷ") is False
    assert is_articulatory_step_plausible("kː", "ʔː") is False
    assert is_articulatory_step_plausible("aː", "əː", syllable_pos="unstressed") is False
    len_schwa_map = _resolve_series_delta_mapping(("a", "ə"), {"long": "+"})
    assert "ə" not in len_schwa_map  # never lengthens ə -> əː

    # 6. Sinosphere coda re-scoping: p > f re-scopes to @onset before rejecting, grandfathering -c!
    sino_cfg = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=42)
    sino_inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "c", "l", "j", "w", "ʔ"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_p_to_f = ExecutableSoundRule(
        rule_id="R_P_F",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
        syllable_position="any",
    )
    sino_words = [("p", "a", "t"), ("k", "a", "p"), ("t", "a", "c")]
    adapted_sino = adapt_rule_for_recipient_branch(
        r_p_to_f, sino_inv, sino_cfg, new_rule_id="R_SINO_PF", lexical_words=sino_words
    )
    assert adapted_sino is not None
    assert adapted_sino.syllable_position == "onset"
    # Verify on forms: onset p- shifts to f-, coda -p stays -p, grandfathered -c stays -c!
    w_onset_p = _make_word(("p", "a", "t"), form_id="S1")
    w_coda_p = _make_word(("k", "a", "p"), form_id="S2")
    w_gf_c = _make_word(("t", "a", "c"), form_id="S3")
    o1, _, ch1 = apply_rule_to_form(w_onset_p, adapted_sino)
    o2, _, ch2 = apply_rule_to_form(w_coda_p, adapted_sino)
    o3, _, ch3 = apply_rule_to_form(w_gf_c, adapted_sino)
    assert ch1 and tuple(s.symbol for s in o1.slots) == ("f", "a", "t")
    assert not ch2 and tuple(s.symbol for s in o2.slots) == ("k", "a", "p")
    assert not ch3 and tuple(s.symbol for s in o3.slots) == ("t", "a", "c")


def test_b2_martinet_push_frequency_guard_and_1dim_grimm_safe_cap() -> None:
    priors = load_bundled_priors()
    gram = SyllabificationGrammar()
    pcfg = ProsodyToneConfig()
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "pʰ", "tʰ", "kʰ", "b", "d", "g", "bʰ", "ɣ", "f", "s", "m", "n", "l"),
        vowels=("a", "e", "i", "o", "u", "ẽ"),
    )

    # 1. Hard 1-dim cap + Grimm-safe feature non-reversal:
    assert _is_valid_martinet_consonant_push_escape("g", "ɣ", "kʰ") is False  # FAM_05 H1 (3 dims + reverses continuant)
    assert _is_valid_martinet_consonant_push_escape("b", "p", "v") is False   # FAM_03 H5 (2 dims + reverses voice)
    assert _is_valid_martinet_consonant_push_escape("g", "ɣ", "g") is False   # reverses continuant
    # Grimm's Law chain bʰ > b > p > pʰ > f ALL valid!
    assert _is_valid_martinet_consonant_push_escape("bʰ", "b", "p") is True
    assert _is_valid_martinet_consonant_push_escape("b", "p", "pʰ") is True
    assert _is_valid_martinet_consonant_push_escape("b", "p", "f") is True
    assert _is_valid_martinet_consonant_push_escape("p", "pʰ", "f") is True
    assert _is_valid_martinet_consonant_push_escape("k", "x", "h") is True
    assert _is_valid_martinet_consonant_push_escape("g", "ɣ", "ɦ") is True

    # 2. Unconditioned i > y vowel push escape banned; non-crossing / round-triggered allowed.
    assert _is_valid_vowel_push_escape("ẽ", "i", "y", has_round_trigger=False) is False
    assert _is_valid_vowel_push_escape("e", "i", "y", has_round_trigger=False) is False
    assert _is_valid_vowel_push_escape("a", "e", "i", has_round_trigger=False) is True

    # Verify _build_martinet_push_chain_escape NEVER emits ɣ > kʰ for g > ɣ across 50 seeds.
    r_g_gamma = ExecutableSoundRule(
        rule_id="R_G_GAMMA",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("g",),
        explicit_mapping={"g": "ɣ"},
    )
    for seed in range(50):
        esc = _build_martinet_push_chain_escape(r_g_gamma, inv, priors, np.random.default_rng(seed), "R_PUSH")
        if esc is not None and esc.explicit_mapping:
            assert esc.explicit_mapping.get("ɣ") != "kʰ"

    # 3. Pre-RNG frequency-ratio guard: 1 hapax `ẽ` vs 10 words with `i` -> skips push with 0 RNG draws!
    r_en_i = ExecutableSoundRule(
        rule_id="R_EN_I",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        target_symbols=("ẽ",),
        explicit_mapping={"ẽ": "i"},
    )
    hapax_forms = [
        _make_word(("p", "ẽ", "t"), form_id="H0", concept_id="C00"),
        *(_make_word(("p", "i", "t", "i"), form_id=f"H{k}", concept_id=f"C{k:02d}") for k in range(1, 11)),
    ]
    assert _passes_martinet_push_frequency_guard(r_en_i, hapax_forms, gram, pcfg, inv) is False

    # Balanced frequency (>= 3 concepts AND >= 25% of B's slots) -> guard passes!
    balanced_forms = [
        _make_word(("p", "ẽ", "t"), form_id=f"B{k}", concept_id=f"C{k:02d}") for k in range(4)
    ] + [
        _make_word(("k", "i", "m"), form_id=f"I{k}", concept_id=f"D{k:02d}") for k in range(6)
    ]
    assert _passes_martinet_push_frequency_guard(r_en_i, balanced_forms, gram, pcfg, inv) is True


# ============================================================================
# Tier-(a)/(b) Anti-Vanilla-ization Floors & WALS Soft Tail Priors (#277 Q1)
# ============================================================================


def test_tier_a_hard_floors_and_tier_b_wals_tail_priors() -> None:
    healthy = {"p", "t", "k", "b", "d", "g", "f", "s", "h", "m", "n", "l", "r", "a", "e", "i", "o", "u"}

    # 1. Famous natural tail developments MUST PASS Tier-(a) minimal hard floors (strict_tail=False),
    #    receive exact WALS soft penalties in score_typology_tail, and FAIL strict_tail=True!
    # (a) Celtic p-loss / labial obstruent wipeout (m survives)
    celtic = (healthy - {"p", "b", "f"})
    assert validate_post_rule_inventory_floors(celtic, healthy) == (True, "ok")
    mult_c, tags_c = score_typology_tail(celtic, healthy)
    assert "no_labial_obstruents" in tags_c and mult_c == pytest.approx(0.25)
    assert validate_post_rule_inventory_floors(celtic, healthy, strict_tail=True)[0] is False

    # (b) Japonic p > ɸ ({p, b, f} lost, ɸ kept)
    japonic = (healthy - {"p", "b", "f"}) | {"ɸ"}
    assert validate_post_rule_inventory_floors(japonic, healthy) == (True, "ok")
    mult_j, tags_j = score_typology_tail(japonic, healthy)
    assert "no_plain_labial_stop_or_f" in tags_j and mult_j == pytest.approx(0.60)

    # (c) Tahitian k > ʔ (no dorsal oral stops)
    tahitian = (healthy - {"k", "g"}) | {"ʔ"}
    assert validate_post_rule_inventory_floors(tahitian, healthy) == (True, "ok")
    mult_t, tags_t = score_typology_tail(tahitian, healthy)
    assert "no_dorsal_oral_stops" in tags_t and mult_t == pytest.approx(0.20)

    # (d) Hawaiian t > k (no coronal oral stops, coronal s/n/l still present!)
    hawaiian = healthy - {"t", "d"}
    assert validate_post_rule_inventory_floors(hawaiian, healthy) == (True, "ok")
    mult_h, tags_h = score_typology_tail(hawaiian, healthy)
    assert "no_coronal_oral_stops" in tags_h and mult_h == pytest.approx(0.10)

    # (e) Polynesian s > h (no supralaryngeal fricatives/affricates)
    polynesian = (healthy - {"f", "s"}) | {"h"}
    assert validate_post_rule_inventory_floors(polynesian, healthy) == (True, "ok")
    mult_p, tags_p = score_typology_tail(polynesian, healthy)
    assert "no_supralaryngeal_fricative_affricate" in tags_p and mult_p == pytest.approx(0.30)

    # (f) Aspirated-only stops (pʰ, tʰ, kʰ) pass Tier-(a) >=2 oral stops across >=2 places!
    asp_only = (healthy - {"p", "t", "k", "b", "d", "g"}) | {"pʰ", "tʰ", "kʰ"}
    assert validate_post_rule_inventory_floors(asp_only, healthy) == (True, "ok")

    # (g) Core count >= 2 -> < 2 detection in score_typology_tail (prevents 1-token marginal loophole!)
    pre_cnt = {s: 5 for s in healthy}
    post_cnt_marg_t = {**pre_cnt, "t": 1, "d": 0}
    mult_mc, tags_mc = score_typology_tail(healthy - {"d"}, healthy, post_counts=post_cnt_marg_t, pre_counts=pre_cnt)
    assert "no_coronal_oral_stops" in tags_mc and mult_mc == pytest.approx(0.10)

    # (h) Per-node >= 2 pre-existing tail-tag cap -> mult == 0.0 when adding a 3rd tail tag!
    pre_2_tails = (healthy - {"k", "g", "a"}) | {"ʔ", "ɛ"}  # already has no_dorsal_oral_stops + no_short_low_vowel
    post_3_tails = pre_2_tails - {"p", "b", "f"}           # tries to ALSO drop labial obstruents
    mult_cap, tags_cap = score_typology_tail(post_3_tails, pre_2_tails)
    assert mult_cap == 0.0 and "no_labial_obstruents" in tags_cap

    # (i) Small consonant count n in 7..9 soft penalty 0.5^(10-n)
    small_8 = {"p", "t", "k", "m", "n", "s", "l", "h", "a", "e", "i", "o", "u"}
    mult_8, tags_8 = score_typology_tail(small_8, healthy)
    assert "small_consonant_inventory_8" in tags_8
    assert mult_8 <= 0.25 + 1e-9

    # (j) Tier-(a) minimal non-degeneracy HARD failures still rejected:
    assert validate_post_rule_inventory_floors({"p", "b", "s", "m", "n", "a", "e", "i", "o", "u"}, healthy)[0] is False  # <2 stop places
    assert validate_post_rule_inventory_floors({"p", "k", "b", "g", "m", "ŋ", "a", "e", "i", "o", "u"}, healthy)[0] is False  # 0 coronals
    assert validate_post_rule_inventory_floors({"p", "t", "k", "b", "d", "g", "s", "l", "a", "e", "i", "o", "u"}, healthy)[0] is False  # 0 nasals
    assert validate_post_rule_inventory_floors({"p", "t", "k", "b", "d", "g", "m", "n", "s", "aː", "eː", "iː", "oː", "uː"}, healthy)[0] is False  # <3 short modal vowels


# ============================================================================
# B4.1 (Non-final ɐ tone) & B4.2 (Multi-slot onset cluster registrogenesis)
# ============================================================================


def test_b4_1_nonfinal_open_low_vowels_keep_tone() -> None:
    assert _REDUCED_MINOR_VOWELS == frozenset({"ə", "ɨ"})
    pcfg = ProsodyToneConfig(stress_system="none", keep_reduced_presyllables_toneless=True, max_targets_per_tbu=2)
    gram = SyllabificationGrammar()
    # Non-equipollent privative H/Ø system: reduced minor vowels (ə, ɨ) stay toneless while
    # full non-final open vowels (ɐ, ɜ, ɘ) receive/retain tone.
    tmap_priv = {"H": "⁵"}
    # Equipollent OMNISYLLABIC_CONTOUR system (Iter-13 1.1): every syllable retains lexical tone.
    tmap_equip = {"A1": "⁵⁵", "A2": "²¹"}

    for idx_v, (nuc_v, expect_minor) in enumerate((("ɐ", False), ("ɜ", False), ("ɘ", False), ("ə", True), ("ɨ", True))):
        w = _make_word(("k", nuc_v, "t", "a"), form_id=f"F_V{idx_v}", grammar=gram)
        smap = {s.slot_id: s for s in w.slots}
        assert is_reduced_minor_presyllable(w.syllables[0], len(w.syllables), 0, smap, pcfg) is expect_minor
        out_priv, _, _ = apply_onset_registrogenesis_to_form(
            w,
            tone_map=tmap_priv,
            prosody_cfg=pcfg,
            grammar=gram,
            target_regime=ToneRegime.SIMPLE,
            tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
        )
        docked_priv = {t.docked_nucleus_slot_id for t in out_priv.tones}
        first_nuc_priv = out_priv.syllables[0].nucleus_slot_ids[0]
        if expect_minor:
            assert first_nuc_priv not in docked_priv
        else:
            assert first_nuc_priv in docked_priv, f"Non-final {nuc_v} must receive/retain tone!"

        out_equip, _, _ = apply_onset_registrogenesis_to_form(
            w,
            tone_map=tmap_equip,
            prosody_cfg=pcfg,
            grammar=gram,
            target_regime=ToneRegime.COMPLEX,
            tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        )
        docked_equip = {t.docked_nucleus_slot_id for t in out_equip.tones}
        first_nuc_equip = out_equip.syllables[0].nucleus_slot_ids[0]
        assert first_nuc_equip in docked_equip, (
            f"Equipollent OMNISYLLABIC_CONTOUR syllable with {nuc_v} must retain lexical tone!"
        )


def test_b4_2_onset_cluster_registrogenesis_parity_with_forward_rule_engine() -> None:
    cr_root = Path("/Users/acraev/Work/cognate-reconstruction")
    if not cr_root.exists():
        pytest.skip("cognate-reconstruction repo not present")
    if str(cr_root) not in sys.path:
        sys.path.insert(0, str(cr_root))
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, parse_forward_rule

    gram = SyllabificationGrammar(max_onset=3, max_coda=1)
    pcfg = ProsodyToneConfig(max_targets_per_tbu=2, sandhi_regime=SandhiRegime.NONE)
    tmap = {"A1": "⁵⁵", "A2": "²¹"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "z", "l", "m", "n"),
        vowels=("a", "eː", "u"),
    )
    reg_map = build_registrogenesis_onset_mapping(inv.consonants)
    reg_rule = ExecutableSoundRule(
        rule_id="R_REG_CLUSTER",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_OBSTRUENT"]),
        explicit_mapping=reg_map,
        syllable_position="onset",
    )
    tr = to_chronological_rule_truth(
        reg_rule,
        branch_id="N00->L01",
        step_order=0,
        time_from_root_ky=1.0,
        inventory_segments=inv.all_segments,
    )
    parsed_fer = parse_forward_rule(tr.dsl_projection, rule_id=reg_rule.rule_id)
    eng = ForwardRuleEngine()

    cases = [
        # (segments, boundaries, expected_ccg_segs, expected_ccg_regs, expected_fer_segs)
        (("z", "g", "eː"), (), ("s", "k", "eː"), ("A2",), ("s", "k", "eː", "L")),
        (("s", "b", "a"), (), ("s", "p", "a"), ("A2",), ("s", "p", "a", "L")),
        (("b", "l", "a"), (), ("p", "l", "a"), ("A2",), ("p", "l", "a", "L")),
        (("p", "l", "a"), (), ("p", "l", "a"), ("A1",), ("p", "l", "a")),
        (("z", "g", "a", "d", "b", "u"), ((2, "+"),), ("s", "k", "a", "t", "p", "u"), ("A2", "A2"), ("s", "k", "a", "L", "+", "t", "p", "u", "L")),
        (("z", "g", "a", "d", "b", "u"), (), ("s", "k", "a", "d", "p", "u"), ("A2", "A2"), ("s", "k", "a", "d", "L", "p", "u", "L")),
    ]
    for segs, bounds, exp_segs, exp_cats, exp_fer in cases:
        wf = _make_word(segs, boundaries=bounds, grammar=gram)
        out_pros, _, _ = apply_onset_registrogenesis_to_form(
            wf,
            tone_map=tmap,
            prosody_cfg=pcfg,
            grammar=gram,
            target_regime=ToneRegime.COMPLEX,
            tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        )
        out_rule, _, _ = apply_rule_to_form(wf, reg_rule, grammar=gram, prosody_cfg=pcfg, tone_map=tmap)
        assert tuple(s.symbol for s in out_pros.slots) == exp_segs
        assert tuple(s.symbol for s in out_rule.slots) == exp_segs
        assert tuple(t.tone_category for t in out_pros.tones) == exp_cats
        assert tuple(t.tone_category for t in out_rule.tones) == exp_cats

        # Build FER input token sequence (with '+' boundary where present).
        fer_in_list: list[str] = []
        b_map = {idx: sym for idx, sym in bounds}
        for i, sym in enumerate(segs):
            fer_in_list.append(sym)
            if i in b_map:
                fer_in_list.append(b_map[i])
        fer_step = eng.apply_rule(parsed_fer, tuple(fer_in_list))
        assert fer_step.output_segments == exp_fer, f"FER mismatch on {segs}: {fer_step.output_segments} != {exp_fer}"


# ============================================================================
# B5.1: Same-Branch Duplicate-Rule Guard & Multi-Preset Non-Starvation Check
# ============================================================================


def test_b5_1_same_branch_duplicate_and_stressed_lengthening_guard() -> None:
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=99)
    gram = SyllabificationGrammar()
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )
    forms = [
        _make_word(("p", "a", "t", "a"), form_id="F1", concept_id="C1", stress_system="initial", grammar=gram),
        _make_word(("k", "e", "m", "i"), form_id="F2", concept_id="C2", stress_system="initial", grammar=gram),
        _make_word(("b", "o", "n", "u"), form_id="F3", concept_id="C3", stress_system="initial", grammar=gram),
        _make_word(("t", "i", "l", "a"), form_id="F4", concept_id="C4", stress_system="initial", grammar=gram),
        _make_word(("s", "u", "r", "e"), form_id="F5", concept_id="C5", stress_system="initial", grammar=gram),
        _make_word(("d", "a", "g", "o"), form_id="F6", concept_id="C6", stress_system="initial", grammar=gram),
    ]
    prior_len = ExecutableSoundRule(
        rule_id="R_PRIOR_LEN",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["VOWEL"]),
        feature_delta={"long": "+"},
        syllable_position="stressed",
        explicit_mapping={"a": "aː", "e": "eː", "i": "iː", "o": "oː", "u": "uː"},
    )
    # Sample 15 times with prior stressed lengthening & no intervening prosody shift: never re-emits @stressed lengthening!
    props = {f: (1.0 if f is RuleFamily.VOWEL_SHIFT else 0.0) for f in RuleFamily}
    hist: dict[str, int] = {}
    for s in range(15):
        sampled = sample_next_sound_rule(
            inv,
            forms,
            props,
            cfg,
            priors,
            np.random.default_rng(100 + s),
            executed_rules=(prior_len,),
            grammar=gram,
            rejection_histogram=hist,
            had_prosody_shift_since_lengthening=False,
        )
        for r in sampled:
            assert not (
                r.operation is RuleOperation.SUBSTITUTE
                and r.syllable_position == "stressed"
                and r.feature_delta.get("long") == "+"
                and len(r.explicit_mapping) >= 2
            )


def test_non_starvation_multi_preset_rule_sampling() -> None:
    """Confirm B1/B2/Tier-(a)/(b)/B5.1 do NOT starve rule sampling across presets."""
    priors = load_bundled_priors()
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "f", "h", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    base_forms = [
        _make_word(("p", "a", "t", "a"), form_id="W01", concept_id="C01", stress_system="penultimate", grammar=gram),
        _make_word(("k", "e", "m", "i"), form_id="W02", concept_id="C02", stress_system="penultimate", grammar=gram),
        _make_word(("b", "o", "n", "u"), form_id="W03", concept_id="C03", stress_system="penultimate", grammar=gram),
        _make_word(("t", "i", "l", "a"), form_id="W04", concept_id="C04", stress_system="penultimate", grammar=gram),
        _make_word(("s", "u", "r", "e"), form_id="W05", concept_id="C05", stress_system="penultimate", grammar=gram),
        _make_word(("d", "a", "g", "o"), form_id="W06", concept_id="C06", stress_system="penultimate", grammar=gram),
        _make_word(("f", "i", "n", "a"), form_id="W07", concept_id="C07", stress_system="penultimate", grammar=gram),
        _make_word(("h", "u", "p", "e"), form_id="W08", concept_id="C08", stress_system="penultimate", grammar=gram),
        _make_word(("j", "a", "k", "o"), form_id="W09", concept_id="C09", stress_system="penultimate", grammar=gram),
        _make_word(("w", "e", "b", "i"), form_id="W10", concept_id="C10", stress_system="penultimate", grammar=gram),
        _make_word(("m", "a", "ŋ", "a"), form_id="W11", concept_id="C11", stress_system="penultimate", grammar=gram),
        _make_word(("n", "o", "t", "u"), form_id="W12", concept_id="C12", stress_system="penultimate", grammar=gram),
    ]
    props = {f: 1.0 / len(RuleFamily) for f in RuleFamily}
    for preset in (PresetName.STANDARD, PresetName.TONAL_SINOSPHERE, PresetName.HIGH_CONTACT_SPRACHBUND):
        cfg = SimulationConfig.from_preset(preset, seed=2026)
        hist: dict[str, int] = {}
        cur_forms = list(base_forms)
        cur_inv = copy.deepcopy(inv)
        executed: list[ExecutableSoundRule] = []
        for step in range(6):
            sampled = sample_next_sound_rule(
                cur_inv,
                cur_forms,
                props,
                cfg,
                priors,
                np.random.default_rng(500 + step),
                rule_index=step,
                branch_id=f"B_{preset.value}",
                grammar=gram,
                executed_rules=tuple(executed),
                rejection_histogram=hist,
            )
            assert len(sampled) >= 1, f"Starved on {preset.value} step {step}; rejections={hist}"
            for r in sampled:
                executed.append(r)
                cur_forms = [
                    apply_rule_to_form(f, r, grammar=gram, prosody_cfg=cfg.prosody_tone)[0]
                    for f in cur_forms
                ]
        assert len(executed) >= 6
        assert hist.get("budget_exhausted", 0) == 0
