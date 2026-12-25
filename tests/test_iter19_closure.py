"""Iteration-19 SynthPhylo Micro-Closure Tests (`SP-19.1` – `SP-19.4`, `#366` Opus-19 Consensus).

Verifies every Iter-19 invariant:
1. `SP-19.1` (`#16c` & `#16d`):
   - `#16c`: 1-step non-`COALESCE` obstruent -> voiceless coronal rhotic ban (`t > r̥`, `t > ɾ̥`,
     `s > r̥`, `h > r̥`), preserving `r > r̥`, `l > l̥`, post-vocalic `t > ɾ`, `d > r`,
     `s > r / _ [+voice C]`, and `hr`/`sr` `COALESCE`, while causing lifted `{d, t} > {r, r̥}`
     to prune to `< 2` members and drop.
   - `#16d`: Non-intervocalic right-vowel-quality coronal oral stop -> voiced rhotic ban
     (`d > r / _ {e, i}` with empty left context), preserving unconditioned `d > r/ɾ`, `V _ V`,
     `V _`, `_ #`, `@coda`, `# _`, and `COALESCE`.
2. `SP-19.2` (`#11f` only; `SP-19.2a` intentionally untouched):
   - Bare `@stressed` plain non-aspirated oral stop lenition/spirantization ban (`k > x`, `g > ɣ`,
     `b > β`, `d > ɾ`, `ɢ > ɣ`), preserving `t > tʰ`, `t > ts`, `kʰ > x`, `ts > s`, `r > d`,
     `ð > d`, `V _ V` lenition, and `d > t / @unstressed`.
3. `SP-19.3`:
   - `(a)` Pure `[±tense]` vowel fallback in `_resolve_series_delta_mapping` preserves
     `high/low/back/round` (preventing `a > ɘ`, `ɑ > ɤ`, `ɑ̃ > ɤ̃`, `aː > ɘː`, `ã > ɘ̃`, `æ > e`,
     `ɑ > ɐ`, `ɒ > ɔ`), while keeping `ɛ > e`, `ɔ > o`, `{high: '+'}`, `{round: '+'}`, and
     `{long: '+'}` fallbacks untouched.
   - `(b)` `#11e` bare-`@stressed` centralization extension blocks `a > ɘ/ɤ/ʌ/ɜ`, `ɑ̃ > ɤ̃`,
     `e > ɘ`, `o > ɘ`, preserving `ɛ > e`, `ʊ > ʌ`, `ɯ > ɤ`, `ɨ > ɘ`, `ə > a/ʌ`, `a > e`, `a > o`,
     and conditioned `a > ɨ / _ N`.
4. `SP-19.4`:
   - `(a)` `_is_anti_assimilatory_before_front_vowel` step 3 blocks `j/ɥ > coronal rhotic` before
     front vowels (`j > r / _ {i, ĩ}` including Martinet `_push`), preserving unconditioned /
     non-front `j > r` and palatal fortition `j > ʝ/dʒ / _ i`.
   - `(b)` `#17` nasal -> oral affricate guard blocks `n > dz`, `m > bv`, `ŋ > dʒ`, `n > dʒ`,
     preserving `nʲ/ɲ > dʒ/dʑ`, `nʲ > dʲ`, `n > d`, prenasalized stops, and `COALESCE`.
"""

from __future__ import annotations

import time

import numpy as np

from conlang_cognate_generation.engine.simulator import simulate_family
from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _build_martinet_push_chain_escape,
    _is_anti_assimilatory_before_front_vowel,
    _lift_transition_to_natural_class,
    _resolve_series_delta_mapping,
    _rule_plausibility_and_context_multiplier,
    is_articulatory_step_plausible,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import PresetName, RuleFamily
from conlang_cognate_generation.schemas.config import SimulationConfig


# ---------------------------------------------------------------------------
# 1. SP-19.1: Voiceless Coronal Rhotic (#16c) & Right-Vowel-Quality d > r (#16d)
# ---------------------------------------------------------------------------


def test_sp19_1_obstruent_voiceless_rhotic_16c_and_d_front_vowel_16d() -> None:
    """#16c blocks 1-step obstruent -> voiceless coronal rhotic; #16d blocks unmotivated d > r / _ {e,i}."""
    any_v = dict(STANDARD_NATURAL_CLASSES["VOWEL"])
    front_v = dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"])
    high_front_v = {"syllabic": "+", "high": "+", "back": "-"}
    back_v = dict(STANDARD_NATURAL_CLASSES["BACK_VOWEL"])
    voiced_c = {"syllabic": "-", "voice": "+"}
    voiceless_c = {"syllabic": "-", "voice": "-"}

    # --- #16c: Non-COALESCE obstruent -> voiceless coronal rhotic banned ---
    for src, dst in (
        ("t", "r̥"),
        ("t", "ɾ̥"),
        ("s", "r̥"),
        ("h", "r̥"),
        ("d", "r̥"),
        ("ts", "r̥"),
    ):
        assert is_articulatory_step_plausible(src, dst) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=front_v) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=any_v, right_ctx=any_v) is False
    assert is_articulatory_step_plausible("s", "r̥", right_ctx=voiced_c) is False

    # Preserved by #16c:
    assert is_articulatory_step_plausible("r", "r̥", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("r", "r̥", left_ctx=voiceless_c) is True
    assert is_articulatory_step_plausible("l", "l̥", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("t", "ɾ", left_ctx=any_v, right_ctx=any_v) is True
    assert is_articulatory_step_plausible("t", "ɾ", left_ctx=any_v) is True
    assert is_articulatory_step_plausible("d", "r") is True
    assert is_articulatory_step_plausible("s", "r", right_ctx=voiced_c) is True
    assert is_articulatory_step_plausible("h", "r̥", operation=RuleOperation.COALESCE) is True
    assert is_articulatory_step_plausible("s", "r̥", operation=RuleOperation.COALESCE) is True

    # Lifted {d, t} > {r, r̥} prunes t > r̥ and drops (len < 2), and explicit rule scores 0.0:
    live_segs = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "r", "r̥", "a", "e", "i", "o", "u")
    assert _lift_transition_to_natural_class("d", "r", live_segs) is None
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "r", "r̥"),
        vowels=("a", "e", "i", "o", "u"),
    )
    bad_lifted_rhot = ExecutableSoundRule(
        rule_id="R_TEST_DT_RHOT",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "coronal": "+"},
        target_symbols=("d", "t"),
        explicit_mapping={"d": "r", "t": "r̥"},
    )
    assert _rule_plausibility_and_context_multiplier(bad_lifted_rhot, inv) == 0.0

    # --- #16d: Non-intervocalic right-vowel-quality coronal oral stop -> voiced rhotic banned ---
    assert is_articulatory_step_plausible("d", "r", right_ctx=front_v) is False
    assert is_articulatory_step_plausible("d", "ɾ", right_ctx=high_front_v) is False
    assert is_articulatory_step_plausible("d", "r", right_ctx=back_v) is False
    assert (
        is_articulatory_step_plausible("d", "r", syllable_pos="word_initial", right_ctx=front_v)
        is False
    )

    # Preserved by #16d:
    assert is_articulatory_step_plausible("d", "r") is True
    assert is_articulatory_step_plausible("d", "ɾ") is True
    assert is_articulatory_step_plausible("d", "r", left_ctx=any_v, right_ctx=any_v) is True
    assert is_articulatory_step_plausible("d", "r", left_ctx=any_v, right_ctx=front_v) is True
    assert is_articulatory_step_plausible("d", "r", left_ctx=any_v) is True
    assert is_articulatory_step_plausible("d", "r", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("d", "r", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("d", "r", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("d", "r", right_ctx=any_v) is True
    assert (
        is_articulatory_step_plausible(
            "d", "r", right_ctx=front_v, operation=RuleOperation.COALESCE
        )
        is True
    )


# ---------------------------------------------------------------------------
# 2. SP-19.2: Bare `@stressed` Plain Oral Stop Lenition/Spirantization Ban (#11f)
# ---------------------------------------------------------------------------


def test_sp19_2_bare_stressed_stop_lenition_ban_11f_and_sp19_2a_preserved() -> None:
    """#11f blocks bare `@stressed` plain stop lenition/spirantization while keeping SP-19.2a untouched."""
    any_v = dict(STANDARD_NATURAL_CLASSES["VOWEL"])

    # Blocked under bare @stressed (via syllable_pos OR stress_cond):
    for src, dst in (
        ("k", "x"),
        ("g", "ɣ"),
        ("b", "β"),
        ("d", "ɾ"),
        ("d", "r"),
        ("ɢ", "ɣ"),
        ("p", "f"),
    ):
        assert is_articulatory_step_plausible(src, dst, syllable_pos="stressed") is False
        assert is_articulatory_step_plausible(src, dst, stress_cond="stressed") is False

    # Rule-level check for FAM_03-style `{g, k, ɢ} > {ɣ, x, ɣ} / @stressed`:
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "ɢ", "x", "ɣ", "β", "ɾ", "m", "n", "s"),
        vowels=("a", "e", "i", "o", "u"),
    )
    bad_stressed_spir = ExecutableSoundRule(
        rule_id="R_TEST_STRESSED_SPIR",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "dorsal": "+"},
        target_symbols=("g", "k", "ɢ"),
        explicit_mapping={"g": "ɣ", "k": "x", "ɢ": "ɣ"},
        syllable_position="stressed",
    )
    assert _rule_plausibility_and_context_multiplier(bad_stressed_spir, inv) == 0.0

    # Preserved under bare @stressed:
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("t", "ts", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("kʰ", "x", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("ts", "s", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("r", "d", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("ð", "d", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("b", "p", syllable_pos="stressed") is True

    # Preserved with segmental/intervocalic context or unconditioned or COALESCE:
    assert is_articulatory_step_plausible("k", "x", left_ctx=any_v, right_ctx=any_v) is True
    assert (
        is_articulatory_step_plausible(
            "k", "x", left_ctx=any_v, right_ctx=any_v, stress_cond="stressed"
        )
        is True
    )
    assert is_articulatory_step_plausible("g", "ɣ", left_ctx=any_v, right_ctx=any_v) is True
    assert is_articulatory_step_plausible("b", "β", left_ctx=any_v, right_ctx=any_v) is True
    assert is_articulatory_step_plausible("d", "ɾ", left_ctx=any_v, right_ctx=any_v) is True
    assert is_articulatory_step_plausible("k", "x") is True
    assert (
        is_articulatory_step_plausible(
            "k", "x", syllable_pos="stressed", operation=RuleOperation.COALESCE
        )
        is True
    )

    # SP-19.2a intentionally NOT implemented per #366 (test_iter11_closure.py:305 stays green):
    assert is_articulatory_step_plausible("d", "t", syllable_pos="unstressed") is True


# ---------------------------------------------------------------------------
# 3. SP-19.3: Pure [±tense] Series Fallback & `#11e` Stressed Centralization
# ---------------------------------------------------------------------------


def test_sp19_3_pure_tense_series_fallback_and_stressed_centralization_11e() -> None:
    """Pure [±tense] fallback preserves vowel quality; #11e blocks bare-@stressed centralization."""
    # --- (a) _resolve_series_delta_mapping pure [±tense] fallback guard ---
    vowels_plus = ("a", "aː", "ã", "ɑ", "ɑ̃", "æ", "ɒ", "ɛ", "ɔ", "ɪ", "ʊ", "ɜ", "ʌ", "ə")
    tense_plus_map = _resolve_series_delta_mapping(vowels_plus, {"tense": "+"})
    for bad_low in ("a", "aː", "ã", "ɑ", "ɑ̃", "æ", "ɒ"):
        assert bad_low not in tense_plus_map, f"{bad_low} should not fall back under tense:+"
    assert tense_plus_map["ɛ"] == "e"
    assert tense_plus_map["ɔ"] == "o"
    assert tense_plus_map["ɪ"] == "i"
    assert tense_plus_map["ʊ"] == "u"
    assert tense_plus_map["ɜ"] == "ɘ"
    assert tense_plus_map["ʌ"] == "ɤ"
    assert tense_plus_map["ə"] == "ɘ"

    vowels_minus = ("a", "ɑ", "ɒ", "e", "o", "i", "u", "ɯ", "ɨ", "ɘ", "ɤ")
    tense_minus_map = _resolve_series_delta_mapping(vowels_minus, {"tense": "-"})
    for bad_drift in ("ɑ", "ɒ", "ɯ", "ɨ"):
        assert bad_drift not in tense_minus_map, f"{bad_drift} should not drift under tense:-"
    assert tense_minus_map["e"] == "ɛ"
    assert tense_minus_map["o"] == "ɔ"
    assert tense_minus_map["i"] == "ɪ"
    assert tense_minus_map["u"] == "ʊ"
    assert tense_minus_map["ɘ"] == "ɜ"
    assert tense_minus_map["ɤ"] == "ʌ"
    assert tense_minus_map["a"] == "ɐ"

    # Pure {tense, long} and {tense, nasal} also preserve quality; {high:+}, {round:+}, {long:+} untouched:
    assert "a" not in _resolve_series_delta_mapping(("a", "ɑ", "ɛ"), {"tense": "+", "long": "+"})
    assert "a" not in _resolve_series_delta_mapping(("a", "ɑ", "ɛ"), {"tense": "+", "nasal": "+"})
    assert _resolve_series_delta_mapping(("a",), {"high": "+"}) == {"a": "ɨ"}
    assert _resolve_series_delta_mapping(("a",), {"round": "+"}) == {"a": "ɒ"}
    len_map = _resolve_series_delta_mapping(("a", "ə"), {"long": "+"})
    assert len_map == {"a": "aː"}

    # Lifting ɛ > e in FAM_01-like vowel set no longer drags a / ɑ̃ into ɘ / ɤ̃:
    assert _lift_transition_to_natural_class("ɛ", "e", ("a", "ɑ̃", "ɛ", "i", "u")) is None
    lifted_mid = _lift_transition_to_natural_class("ɛ", "e", ("a", "ɑ̃", "ɛ", "ɔ", "i", "u"))
    assert lifted_mid is not None
    assert lifted_mid[2] == {"ɛ": "e", "ɔ": "o"}

    # --- (b) #11e bare-@stressed centralization extension ---
    nasal_c = {"syllabic": "-", "nasal": "+"}
    for src, dst in (
        ("a", "ɘ"),
        ("a", "ɤ"),
        ("a", "ʌ"),
        ("a", "ɜ"),
        ("a", "ə"),
        ("ɑ̃", "ɤ̃"),
        ("e", "ɘ"),
        ("o", "ɘ"),
        ("aː", "ɘː"),
        ("ã", "ɘ̃"),
    ):
        assert is_articulatory_step_plausible(src, dst, syllable_pos="stressed") is False
        assert is_articulatory_step_plausible(src, dst, stress_cond="stressed") is False

    # Preserved under bare @stressed:
    for src, dst in (
        ("ɛ", "e"),
        ("ʊ", "ʌ"),
        ("ɯ", "ɤ"),
        ("ɨ", "ɘ"),
        ("ə", "a"),
        ("ə", "ʌ"),
        ("a", "e"),
        ("a", "o"),
    ):
        assert is_articulatory_step_plausible(src, dst, syllable_pos="stressed") is True

    # Conditioned centralization & unstressed/unconditioned remain legal
    # (note: 2-step [+low]->[+high] `a > ɨ` is independently banned by absurd-transition #6,
    # whereas 1-step `a > ɘ/ʌ / _ N` and `ə > ɨ / _ N` under `@stressed` remain 100% legal):
    assert is_articulatory_step_plausible("a", "ɘ", right_ctx=nasal_c, stress_cond="stressed") is True
    assert is_articulatory_step_plausible("a", "ʌ", right_ctx=nasal_c, stress_cond="stressed") is True
    assert is_articulatory_step_plausible("ə", "ɨ", right_ctx=nasal_c, stress_cond="stressed") is True
    assert is_articulatory_step_plausible("e", "ɘ", right_ctx=nasal_c, stress_cond="stressed") is True
    assert is_articulatory_step_plausible("a", "ɘ", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("a", "ə", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("a", "ɘ") is True


# ---------------------------------------------------------------------------
# 4. SP-19.4: Anti-Palatal j/ɥ > Rhotic Before Front Vowels & #17 Nasal -> Affricate
# ---------------------------------------------------------------------------


def test_sp19_4_glide_rhotic_before_front_vowel_and_nasal_affricate_guard() -> None:
    """SP-19.4a blocks j/ɥ > coronal rhotic before front vowels (incl. _push); SP-19.4b restricts #17."""
    front_v = dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"])
    high_front_v = {"syllabic": "+", "high": "+", "back": "-"}
    low_v = dict(STANDARD_NATURAL_CLASSES["LOW_VOWEL"])
    back_v = dict(STANDARD_NATURAL_CLASSES["BACK_VOWEL"])
    any_v = dict(STANDARD_NATURAL_CLASSES["VOWEL"])

    # --- (a) _is_anti_assimilatory_before_front_vowel step 3 ---
    for src in ("j", "ɥ"):
        for dst in ("r", "ɾ", "ɹ", "ɻ", "ɽ"):
            assert _is_anti_assimilatory_before_front_vowel(src, dst) is True
            assert _is_anti_assimilatory_before_front_vowel(src, dst, is_iv=True) is True
    assert is_articulatory_step_plausible("j", "r", right_ctx=high_front_v) is False
    assert is_articulatory_step_plausible("j", "r", right_ctx=front_v) is False
    assert is_articulatory_step_plausible("j", "ɾ", right_ctx=front_v) is False
    assert is_articulatory_step_plausible("ɥ", "r", right_ctx=high_front_v) is False
    assert is_articulatory_step_plausible("j", "r", left_ctx=any_v, right_ctx=high_front_v) is False

    # Preserved non-front j > r and front-vowel palatal fortition:
    assert is_articulatory_step_plausible("j", "r") is True
    assert is_articulatory_step_plausible("j", "r", right_ctx=low_v) is True
    assert is_articulatory_step_plausible("j", "r", right_ctx=back_v) is True
    assert (
        is_articulatory_step_plausible("j", "ʝ", syllable_pos="word_initial", right_ctx=high_front_v)
        is True
    )
    assert (
        is_articulatory_step_plausible("j", "dʒ", syllable_pos="word_initial", right_ctx=high_front_v)
        is True
    )
    assert is_articulatory_step_plausible("j", "ʝ", left_ctx=any_v, right_ctx=high_front_v) is True

    # Martinet _push end-to-end: incoming rule pushing into j / _ {i, ĩ} never escapes to j > r!
    priors = load_bundled_priors()
    inv_push = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "l", "j", "s", "z", "r", "ʝ", "dʒ"),
        vowels=("a", "e", "i", "ĩ", "o", "u"),
    )
    incoming_to_j = ExecutableSoundRule(
        rule_id="R_IN_L_TO_J",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "lateral": "+"},
        target_symbols=("l",),
        explicit_mapping={"l": "j"},
        right_context_predicate=high_front_v,
    )
    for seed in range(25):
        esc = _build_martinet_push_chain_escape(
            incoming_to_j,
            inv_push,
            priors,
            np.random.default_rng(seed),
            rule_id=f"R_IN_L_TO_J_push_{seed}",
        )
        if esc is not None:
            for dst_esc in esc.explicit_mapping.values():
                assert dst_esc not in ("r", "ɾ", "ɹ", "ɻ", "ɽ")

    # --- (b) #17 non-palatal 1-step nasal -> oral affricate guard ---
    for src, dst in (
        ("n", "dz"),
        ("m", "bv"),
        ("ŋ", "dʒ"),
        ("n", "dʒ"),
        ("n", "ts"),
        ("m", "pf"),
        ("nʲ", "dz"),
    ):
        assert is_articulatory_step_plausible(src, dst) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=high_front_v) is False

    # Preserved attested telescoped palatal hardening, stop denasalization, prenasalized stops, COALESCE:
    assert is_articulatory_step_plausible("nʲ", "dʒ") is True
    assert is_articulatory_step_plausible("ɲ", "dʒ") is True
    assert is_articulatory_step_plausible("nʲ", "dʑ") is True
    assert is_articulatory_step_plausible("ɲ", "dʑ") is True
    assert is_articulatory_step_plausible("nʲ", "dʲ") is True
    assert is_articulatory_step_plausible("n", "d") is True
    assert is_articulatory_step_plausible("m", "b") is True
    assert is_articulatory_step_plausible("ⁿd", "dz") is True
    assert is_articulatory_step_plausible("ⁿd", "d") is True
    assert is_articulatory_step_plausible("n", "dz", operation=RuleOperation.COALESCE) is True


# ---------------------------------------------------------------------------
# 5. End-to-End STANDARD seed=42 Smoke & Performance Budget (< 15.0s)
# ---------------------------------------------------------------------------


def test_iter19_standard_seed42_smoke_and_perf() -> None:
    """Verify STANDARD seed=42 runs cleanly within the 15.0s latency budget after Iter-19 guards."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    t0 = time.perf_counter()
    res = simulate_family(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"STANDARD seed=42 took {elapsed:.2f}s (>= 15.0s)"
    assert len(res.leaf_forms) > 0
    assert len(res.branch_rules.rules) > 0
