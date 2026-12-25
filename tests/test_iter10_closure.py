"""Iteration-10 closure tests (`#316` Opus consensus).

Covers:
1. Bug 2 (`phonology/rules.py`): Pre-/Post-Consonantal Voicing & Devoicing Trigger Conditioning
   - Consonant voicing (`voice: '-' -> '+'` on `[-syllabic]` targets) conditioned on a bare
     adjacent consonant (`{"syllabic": "-"}` / `_ $CONSONANT` or `$CONSONANT _`) tightens at
     construction time to `{"syllabic": "-", "voice": "+"}` (`[-syllabic, +voice]`), so `k`
     NEVER voices before voiceless `k` (`ʃ eː p aː k - k a -> ʃ eː p aː k - k a`) while still
     voicing before voiced `l`/`r`/`d` (`ʃ eː p aː k - l a -> ʃ eː p aː g - l a`, `k r a -> g r a`).
   - Mirror for consonant devoicing (`voice: '+' -> '-'` on `[-syllabic]` targets): bare adjacent
     consonant tightens to `{"syllabic": "-", "voice": "-"}` (`[-syllabic, -voice]`), triggering
     before voiceless obstruents (`d - k a -> t - k a`, `z t a -> s t a`) and NEVER before voiced
     sonorants/glides (`d w a -> d w a`, `d r a -> d r a`).
   - Plausibility validators (`is_articulatory_step_plausible` & `_rule_plausibility_and_context_multiplier`,
     for both explicit-mapping and predicate-only rules) reject bare `$CONSONANT` and explicit
     anti-assimilatory consonant triggers (`[-voice]` for voicing; `[+voice]`/sonorant for devoicing).
   - Guard (i): Tightened `dsl_projection` (`[-syllabic, +voice]` / `[-syllabic, -voice]`) compiles
     cleanly and round-trips through `cognate_reconstruction.rules.forward_engine.ForwardRuleEngine`
     with 100% parity.
   - Guard (ii): Legitimate contexts — word-final (`_ #`), syllable-coda (`_ @coda`), word-initial
     (`# _`), unconditioned obstruent devoicing, and intervocalic (`V _ V`) voicing — remain untouched.

2. Minor Polish (`phonology/prosody.py`, `engine/simulator.py`): Zero-Load `tone_drift` Skip
   - `apply_tone_contour_drift` selects strictly from tone categories attested (`count >= 1`) in
     the live lexicon (never shifting a 0-occurrence category like `D1` in `SYNTH_V11_FAM_04`),
     and skips cleanly when 0 driftable categories are attested or 0 forms change.
   - Track-A skips vacuous 0-hit contour drifts before mutating `tone_realization_map` or appending
     a Track-C action; Track-C keeps `tone_realization_map` 100% synchronized with Track-A while
     suppressing any vacuous 0-hit contour-drift `EVT_TDRIFT` event.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _RecordedVerticalAction,
    _TrackABranchRecord,
    _collect_attested_tone_categories,
    _replay_chronological,
    simulate_family,
)
from conlang_cognate_generation.lexicon.initializer import ConceptProfile
from conlang_cognate_generation.morphology.paradigms import ParadigmTemplateSet
from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    apply_tone_contour_drift,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _rule_plausibility_and_context_multiplier,
    _tighten_consonant_voicing_context_predicates,
    apply_rule_to_form,
    classify_rule_family_from_mapping,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    regenerate_rule_dsl_and_description,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    PartOfSpeech,
    PresetName,
    RuleFamily,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import (
    ProsodyToneConfig,
    SimulationConfig,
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
from conlang_cognate_generation.tree.phylo import PhyloEdge, PhyloNode, SimulatedPhylogeny


def _load_forward_engine():
    """Import ``ForwardRuleEngine`` and ``parse_forward_rule`` from cognate-reconstruction."""
    for candidate in (
        Path(__file__).resolve().parents[2] / "cognate-reconstruction",
        Path("/Users/acraev/Work/cognate-reconstruction"),
    ):
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    fre = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    return fre.ForwardRuleEngine, fre.parse_forward_rule


def _mk_form(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_IT10",
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
    tones: tuple[tuple[int, str, str], ...] = (),
    boundary_after: int | None = None,
) -> WordForm:
    if boundary_after is not None:
        m_root = f"M_{form_id}_R"
        m_suf = f"M_{form_id}_S"
        slots = tuple(
            SegSlot(
                slot_id=f"S_{form_id}_{i}",
                symbol=sym,
                morph_id=(m_root if i <= boundary_after else m_suf),
                origin_etymon_id=etymon_id,
            )
            for i, sym in enumerate(segments)
        )
        boundaries = (
            BoundarySlot(
                boundary_id=f"B_{form_id}_0",
                symbol="-",
                after_slot_index=boundary_after,
                left_morph_id=m_root,
                right_morph_id=m_suf,
            ),
        )
        morphs = (
            Morph(morph_id=m_root, etymon_id=etymon_id, role=MorphRole.ROOT),
            Morph(morph_id=m_suf, etymon_id=f"{etymon_id}_SUF", role=MorphRole.SUFFIX),
        )
    else:
        mid = f"M_{form_id}_0"
        slots = tuple(
            SegSlot(
                slot_id=f"S_{form_id}_{i}",
                symbol=sym,
                morph_id=mid,
                origin_etymon_id=etymon_id,
            )
            for i, sym in enumerate(segments)
        )
        boundaries = ()
        morphs = (Morph(morph_id=mid, etymon_id=etymon_id, role=MorphRole.ROOT),)

    tone_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{idx}",
            targets=chao_to_targets(chao, max_targets=2),
            surface_chao=chao,
            tone_category=cat,
            docked_nucleus_slot_id=slots[s_idx].slot_id,
        )
        for idx, (s_idx, cat, chao) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        boundaries=boundaries,
        morphs=morphs,
        tones=tone_objs,
        syllables=(),
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar, stress_system=stress_system)  # type: ignore[arg-type]


# ============================================================================
# Bug 2: Pre-/Post-Consonantal Voicing & Devoicing Trigger Conditioning
# ============================================================================


def test_bug2_tighten_helper_and_plausibility_validators() -> None:
    """Verify tightening helper and both voicing/devoicing plausibility validators."""
    bare_c: dict[str, str] = {"syllabic": "-"}
    voiced_c: dict[str, str] = {"syllabic": "-", "voice": "+"}
    voiceless_c: dict[str, str] = {"syllabic": "-", "voice": "-"}
    nasal_c: dict[str, str] = {"syllabic": "-", "nasal": "+"}
    liquid_c = dict(STANDARD_NATURAL_CLASSES["LIQUID"])
    glide_c = dict(STANDARD_NATURAL_CLASSES["GLIDE"])
    stop_c = dict(STANDARD_NATURAL_CLASSES["STOP"])
    vowel_c: dict[str, str] = {"syllabic": "+"}

    # 1. Helper tightens bare C -> [+voice, -syllabic] for voicing & [-voice, -syllabic] for devoicing.
    assert _tighten_consonant_voicing_context_predicates({}, bare_c, voice_delta="+") == ({}, voiced_c)
    assert _tighten_consonant_voicing_context_predicates(bare_c, {}, voice_delta="+") == (voiced_c, {})
    assert _tighten_consonant_voicing_context_predicates({}, bare_c, voice_delta="-") == ({}, voiceless_c)
    assert _tighten_consonant_voicing_context_predicates(bare_c, {}, voice_delta="-") == (voiceless_c, {})
    # $STOP + voice_delta='-' tightens to $VOICELESS_STOP; $NASAL stays intact on voicing.
    _, tightened_stop = _tighten_consonant_voicing_context_predicates({}, stop_c, voice_delta="-")
    assert tightened_stop == STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]
    assert _tighten_consonant_voicing_context_predicates(nasal_c, {}, voice_delta="+") == (nasal_c, {})
    # Guard (ii): V_V and empty contexts (_#, @coda) remain untouched!
    assert _tighten_consonant_voicing_context_predicates(vowel_c, vowel_c, voice_delta="+") == (vowel_c, vowel_c)
    assert _tighten_consonant_voicing_context_predicates({}, {}, voice_delta="-") == ({}, {})
    # Explicit opposite voice is not silently flipped; validator rejects it as anti-assimilatory!
    assert _tighten_consonant_voicing_context_predicates({}, voiceless_c, voice_delta="+") == ({}, voiceless_c)
    assert _tighten_consonant_voicing_context_predicates({}, voiced_c, voice_delta="-") == ({}, voiced_c)

    # 2. Step-level validator: consonant voicing rejects bare C and [-voice] C on BOTH sides.
    for src, dst in (("k", "g"), ("p", "b"), ("t", "d"), ("s", "z")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=bare_c) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=bare_c) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=voiceless_c) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=voiceless_c) is False
        # Legitimate voicing contexts stay 100% open!
        assert is_articulatory_step_plausible(src, dst, right_ctx=voiced_c) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=voiced_c) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal_c) is True
        assert is_articulatory_step_plausible(src, dst, right_ctx=nasal_c) is True
        assert is_articulatory_step_plausible(
            src, dst, left_ctx=vowel_c, right_ctx=vowel_c, syllable_pos="intervocalic"
        ) is True

    # 3. Step-level validator: consonant devoicing rejects bare C, [+voice] C, and voiced sonorants on BOTH sides.
    for src, dst in (("d", "t"), ("g", "k"), ("b", "p"), ("z", "s")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=bare_c) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=bare_c) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=voiced_c) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=voiced_c) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=liquid_c) is False
        assert is_articulatory_step_plausible(src, dst, right_ctx=glide_c) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal_c) is False
        # Legitimate devoicing contexts (Guard ii) stay 100% open!
        assert is_articulatory_step_plausible(src, dst, right_ctx=voiceless_c) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=voiceless_c) is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_final") is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="coda") is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_initial") is True
        assert is_articulatory_step_plausible(src, dst) is True

    # 4. Rule-level plausibility rejects BOTH explicit-mapping and predicate-only bad rules!
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "z", "l", "r", "m", "n", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    bad_rules = (
        ExecutableSoundRule(
            rule_id="R_BAD_VOI_BAREC",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "dorsal": "+", "voice": "-"},
            feature_delta={"voice": "+"},
            right_context_predicate={"syllabic": "-"},
            target_symbols=("k",),
            explicit_mapping={"k": "g"},
        ),
        ExecutableSoundRule(
            rule_id="R_BAD_VOI_VLESSC",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "dorsal": "+", "voice": "-"},
            feature_delta={"voice": "+"},
            right_context_predicate={"syllabic": "-", "voice": "-"},
            target_symbols=("k",),
            explicit_mapping={"k": "g"},
        ),
        ExecutableSoundRule(
            rule_id="R_BAD_VOI_PRED_ONLY",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
            feature_delta={"voice": "+"},
            right_context_predicate={"syllabic": "-"},
        ),
        ExecutableSoundRule(
            rule_id="R_BAD_DEV_BAREC",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
            feature_delta={"voice": "-"},
            right_context_predicate={"syllabic": "-"},
            target_symbols=("d",),
            explicit_mapping={"d": "t"},
        ),
        ExecutableSoundRule(
            rule_id="R_BAD_DEV_VOICEDC",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
            feature_delta={"voice": "-"},
            right_context_predicate={"syllabic": "-", "voice": "+"},
            target_symbols=("d",),
            explicit_mapping={"d": "t"},
        ),
        ExecutableSoundRule(
            rule_id="R_BAD_DEV_PRED_ONLY",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"]),
            feature_delta={"voice": "-"},
            left_context_predicate={"syllabic": "-"},
        ),
    )
    for bad_r in bad_rules:
        assert _rule_plausibility_and_context_multiplier(bad_r, inv) == 0.0, f"Expected 0.0 for {bad_r.rule_id}"

    # Good tightened rules pass with > 0.0 and classify accurately!
    good_voi = ExecutableSoundRule(
        rule_id="R_GOOD_VOI",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+", "voice": "-"},
        feature_delta={"voice": "+"},
        right_context_predicate={"syllabic": "-", "voice": "+"},
        target_symbols=("k",),
        explicit_mapping={"k": "g"},
    )
    good_dev = ExecutableSoundRule(
        rule_id="R_GOOD_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        right_context_predicate={"syllabic": "-", "voice": "-"},
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    good_wf_dev = ExecutableSoundRule(
        rule_id="R_GOOD_WF_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    good_coda_dev = ExecutableSoundRule(
        rule_id="R_GOOD_CODA_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="coda",
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    for good_r in (good_voi, good_dev, good_wf_dev, good_coda_dev):
        assert _rule_plausibility_and_context_multiplier(good_r, inv) > 0.0
    assert classify_rule_family_from_mapping(good_voi) is RuleFamily.ASSIMILATION
    assert classify_rule_family_from_mapping(good_dev) is RuleFamily.ASSIMILATION
    assert classify_rule_family_from_mapping(good_wf_dev) is RuleFamily.FORTITION


def test_bug2_execution_and_forward_rule_engine_dsl_roundtrip_parity() -> None:
    """Verify tightened voicing/devoicing execution semantics and 100% ForwardRuleEngine parity."""
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv_segs = ("p", "t", "k", "b", "d", "g", "ʃ", "s", "z", "l", "r", "w", "n", "a", "aː", "eː")

    # 1. Exact SYNTH_V11_FAM_06 regression: k > g / _ [-syllabic, +voice]
    r_voi_r = ExecutableSoundRule(
        rule_id="R_N04_to_L02_0000",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+", "voice": "-"},
        feature_delta={"voice": "+"},
        right_context_predicate={"syllabic": "-", "voice": "+"},
        target_symbols=("k",),
        explicit_mapping={"k": "g"},
    )
    r_voi_r, dsl_voi_r, refs_voi_r = regenerate_rule_dsl_and_description(
        r_voi_r, inventory_segments=inv_segs, syllable_grammar=gram
    )
    assert dsl_voi_r == "k > g / _ [-syllabic, +voice]"
    assert refs_voi_r == ()
    assert "$CONSONANT" not in dsl_voi_r
    parsed_voi_r = parse_forward_rule(dsl_voi_r, rule_id=r_voi_r.rule_id)

    # `ʃ eː p aː k - k a` MUST NOT voice `k` before voiceless `k`!
    f_kk = _mk_form(("ʃ", "eː", "p", "aː", "k", "k", "a"), form_id="F_KK", boundary_after=4, grammar=gram)
    out_kk, _, ch_kk = apply_rule_to_form(f_kk, r_voi_r, grammar=gram)
    assert ch_kk is False
    assert out_kk.serialize_tokens() == ("ʃ", "eː", "p", "aː", "k", "-", "k", "a")
    assert eng.apply_rule(parsed_voi_r, f_kk.serialize_tokens()).output_segments == out_kk.serialize_tokens()

    # `ʃ eː p aː k - l a`, `k r a`, and `k - d a` MUST voice `k -> g` in BOTH engines!
    for fid, segs, b_idx, expected in (
        ("F_KL", ("ʃ", "eː", "p", "aː", "k", "l", "a"), 4, ("ʃ", "eː", "p", "aː", "g", "-", "l", "a")),
        ("F_KR", ("k", "r", "a"), None, ("g", "r", "a")),
        ("F_KD", ("k", "d", "a"), 0, ("g", "-", "d", "a")),
    ):
        wf = _mk_form(segs, form_id=fid, boundary_after=b_idx, grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf, r_voi_r, grammar=gram)
        assert ch_sp is True
        assert out_sp.serialize_tokens() == expected
        out_fe = eng.apply_rule(parsed_voi_r, wf.serialize_tokens()).output_segments
        assert out_fe == expected

    # 2. Mirror devoicing: d > t / _ [-syllabic, -voice]
    r_dev_r = ExecutableSoundRule(
        rule_id="R_DEV_PRE_VLESS",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        right_context_predicate={"syllabic": "-", "voice": "-"},
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    r_dev_r, dsl_dev_r, refs_dev_r = regenerate_rule_dsl_and_description(
        r_dev_r, inventory_segments=inv_segs, syllable_grammar=gram
    )
    assert dsl_dev_r == "d > t / _ [-syllabic, -voice]"
    assert refs_dev_r == ()
    assert "$CONSONANT" not in dsl_dev_r
    parsed_dev_r = parse_forward_rule(dsl_dev_r, rule_id=r_dev_r.rule_id)

    for fid, segs, b_idx, expected, expect_chg in (
        ("F_DK", ("d", "k", "a"), 0, ("t", "-", "k", "a"), True),
        ("F_DT", ("a", "d", "t", "a"), None, ("a", "t", "t", "a"), True),
        ("F_DW", ("d", "w", "a"), None, ("d", "w", "a"), False),
        ("F_DR", ("d", "r", "a"), None, ("d", "r", "a"), False),
        ("F_DL", ("a", "d", "l", "a"), 1, ("a", "d", "-", "l", "a"), False),
    ):
        wf = _mk_form(segs, form_id=fid, boundary_after=b_idx, grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf, r_dev_r, grammar=gram)
        assert ch_sp is expect_chg
        assert out_sp.serialize_tokens() == expected
        out_fe = eng.apply_rule(parsed_dev_r, wf.serialize_tokens()).output_segments
        assert out_fe == expected

    # 3. Progressive voicing & devoicing (`[-syllabic, +voice] _` and `[-syllabic, -voice] _`)
    r_dev_l = ExecutableSoundRule(
        rule_id="R_DEV_POST_VLESS",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "dorsal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        left_context_predicate={"syllabic": "-", "voice": "-"},
        target_symbols=("g",),
        explicit_mapping={"g": "k"},
    )
    dsl_dev_l, _ = compile_rule_dsl_projection(r_dev_l, inventory_segments=inv_segs, syllable_grammar=gram)
    assert dsl_dev_l == "g > k / [-syllabic, -voice] _"
    parsed_dev_l = parse_forward_rule(dsl_dev_l, rule_id=r_dev_l.rule_id)
    for segs, expected in (
        (("a", "s", "g", "a"), ("a", "s", "k", "a")),
        (("a", "n", "g", "a"), ("a", "n", "g", "a")),
        (("a", "l", "g", "a"), ("a", "l", "g", "a")),
    ):
        wf = _mk_form(segs, form_id="F_PL", grammar=gram)
        out_sp, _, _ = apply_rule_to_form(wf, r_dev_l, grammar=gram)
        assert out_sp.serialize_tokens() == expected
        assert eng.apply_rule(parsed_dev_l, segs).output_segments == expected

    # 4. Guard (ii): word-final `_ #` and coda `_ @coda` devoicing remain completely intact!
    r_wf = ExecutableSoundRule(
        rule_id="R_WF_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="word_final",
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    r_coda = ExecutableSoundRule(
        rule_id="R_CODA_DEV",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "voice": "+"},
        feature_delta={"voice": "-"},
        syllable_position="coda",
        target_symbols=("d",),
        explicit_mapping={"d": "t"},
    )
    f_pad = _mk_form(("p", "a", "d"), form_id="F_PAD", grammar=gram)
    f_padka = _mk_form(("p", "a", "d", "k", "a"), form_id="F_PADKA", grammar=gram)
    for r_keep, wf_in, expected in (
        (r_wf, f_pad, ("p", "a", "t")),
        (r_coda, f_pad, ("p", "a", "t")),
        (r_coda, f_padka, ("p", "a", "t", "k", "a")),
    ):
        dsl_k, _ = compile_rule_dsl_projection(r_keep, inventory_segments=inv_segs, syllable_grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf_in, r_keep, grammar=gram)
        assert ch_sp is True and out_sp.serialize_tokens() == expected
        pr_k = parse_forward_rule(dsl_k, rule_id=r_keep.rule_id)
        assert eng.apply_rule(pr_k, wf_in.serialize_tokens()).output_segments == expected


def test_bug2_candidate_builder_never_emits_bare_consonant_voicing_or_devoicing() -> None:
    """Across candidate-building families and seeds, no voicing/devoicing candidate uses bare $CONSONANT."""
    priors = load_bundled_priors()
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "s", "z", "ʃ", "l", "r", "m", "n", "w"),
        vowels=("a", "e", "i", "o", "u"),
    )
    forms = (
        _mk_form(("p", "a", "k", "k", "a"), form_id="F1", grammar=gram),
        _mk_form(("p", "a", "k", "l", "a"), form_id="F2", grammar=gram),
        _mk_form(("p", "a", "d", "k", "a"), form_id="F3", grammar=gram),
        _mk_form(("p", "a", "d", "w", "a"), form_id="F4", grammar=gram),
        _mk_form(("s", "g", "a"), form_id="F5", grammar=gram),
    )
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=16606)
    for seed in (16606, 42, 101, 202):
        rng = np.random.default_rng(seed)
        for fam in (
            RuleFamily.LENITION,
            RuleFamily.FORTITION,
            RuleFamily.ASSIMILATION,
            RuleFamily.MERGER_SPLIT,
        ):
            cands = _build_candidates_for_family(
                fam,
                inv,
                forms,
                cfg,
                priors,
                rng,
                f"R_CAND_{seed}_{fam.value}",
                need_c_expansion=False,
                need_v_expansion=False,
                near_max_inv=False,
                mean_word_len=4.5,
                live_c_pre=list(inv.consonants),
                live_v_pre=list(inv.vowels),
                recent_rules=(),
                grammar=gram,
            )
            for cand, _ in cands:
                if cand.operation is not RuleOperation.SUBSTITUTE:
                    continue
                v_delta = cand.feature_delta.get("voice")
                if v_delta not in ("+", "-") or cand.target_predicate.get("syllabic") == "+":
                    continue
                for pred in (cand.left_context_predicate, cand.right_context_predicate):
                    if pred and pred.get("syllabic") == "-":
                        if v_delta == "+":
                            assert pred.get("voice") == "+" or pred.get("nasal") == "+", (
                                f"Untightened voicing predicate {pred} on {cand}"
                            )
                        else:
                            assert pred.get("voice") == "-" or pred.get("spread_glottis") == "+", (
                                f"Untightened devoicing predicate {pred} on {cand}"
                            )


# ============================================================================
# Minor Polish: Zero-Load tone_drift Skip & Track-A / Track-C Parity
# ============================================================================


def test_zero_load_tone_drift_never_selects_unattested_category() -> None:
    """`apply_tone_contour_drift` skips 0-count categories (e.g. D1/D2 absent from live lexicon)."""
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    tmap = {
        "A1": "⁵⁵",
        "A2": "²¹",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D1": "⁴⁴",
        "D2": "²²",
    }
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=tuple(tmap.keys()),
        tone_realization_map=dict(tmap),
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        sandhi_regime=SandhiRegime.NONE,
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "A1", "D2": "A2"},
    )
    # Only smooth categories A1, B1, C1 are attested; D1 and D2 have 0 occurrences!
    forms = (
        _mk_form(("p", "a"), form_id="F_A1", concept_id="C1", grammar=gram, tones=((1, "A1", "⁵⁵"),)),
        _mk_form(("t", "i"), form_id="F_B1", concept_id="C2", grammar=gram, tones=((1, "B1", "³⁵"),)),
        _mk_form(("k", "u"), form_id="F_C1", concept_id="C3", grammar=gram, tones=((1, "C1", "⁵¹"),)),
    )
    attested = {"A1", "B1", "C1"}
    unattested = {"A2", "B2", "C2", "D1", "D2"}

    # 1. Passing `forms` directly restricts drift strictly to attested categories across 50 seeds.
    for seed in range(50):
        res = apply_tone_contour_drift(
            forms,
            inv,
            p_cfg,
            rng=np.random.default_rng(seed),
            grammar=gram,
            merge_probability=0.0,
        )
        assert not res.details.get("skipped")
        assert res.affected_form_count >= 1
        if res.details.get("kind") == "contour_shift":
            assert res.details["category"] in attested
            assert res.details["category"] not in unattested
        elif res.details.get("kind") == "flip_flop":
            assert res.details["cat_a"] in attested
            assert res.details["cat_b"] in attested
        # Unattested categories keep their exact Chao contours untouched!
        for cat in unattested:
            assert res.inventory.tone_realization_map[cat] == tmap[cat]

    # 2. Passing `attested_categories` with empty `forms=()` (Track-A pattern) also excludes D1/D2.
    for seed in range(30):
        res_att = apply_tone_contour_drift(
            (),
            inv,
            p_cfg,
            rng=np.random.default_rng(100 + seed),
            grammar=gram,
            merge_probability=0.0,
            attested_categories=attested,
        )
        assert not res_att.details.get("skipped")
        for cat in unattested:
            assert res_att.inventory.tone_realization_map[cat] == tmap[cat]

    # 3. When 0 forms carry any declared category, drift skips cleanly without mutating inventory!
    toneless_forms = (_mk_form(("p", "a"), form_id="F_NONE", concept_id="C1", grammar=gram),)
    res_skip_forms = apply_tone_contour_drift(
        toneless_forms,
        inv,
        p_cfg,
        rng=np.random.default_rng(7),
        grammar=gram,
        merge_probability=0.0,
    )
    assert res_skip_forms.details.get("skipped") is True
    assert res_skip_forms.affected_form_count == 0
    assert res_skip_forms.inventory.tone_realization_map == tmap

    res_skip_empty_att = apply_tone_contour_drift(
        (),
        inv,
        p_cfg,
        rng=np.random.default_rng(7),
        grammar=gram,
        merge_probability=0.0,
        attested_categories=frozenset(),
    )
    assert res_skip_empty_att.details.get("skipped") is True
    assert res_skip_empty_att.inventory.tone_realization_map == tmap


def test_zero_load_tone_drift_track_c_replay_sync_and_skip() -> None:
    """Track-C keeps `tone_realization_map` 100% synced with Track A while suppressing 0-hit contour drifts."""
    priors = load_bundled_priors()
    p_cfg = ProsodyToneConfig(
        stress_system="none",
        max_targets_per_tbu=2,
        initial_tonal=True,
        initial_tone_count=3,
    )
    cfg = SimulationConfig.from_preset(
        PresetName.OPEN,
        family_id="SYNTH_IT10_TDRIFT_SYNC",
        seed=1001,
        prosody_tone=p_cfg,
    )
    seeds = SeedHierarchy(1001)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    tmap_pre = {"A1": "⁵⁵", "B1": "³⁵", "D1": "⁵¹"}
    tmap_post_d1 = {"A1": "⁵⁵", "B1": "³⁵", "D1": "⁵³"}
    tmap_post_a1 = {"A1": "⁴⁴", "B1": "³⁵", "D1": "⁵³"}

    inv_pre = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A1", "B1", "D1"),
        tone_realization_map=dict(tmap_pre),
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        sandhi_regime=SandhiRegime.NONE,
        checked_tone_categories=("D1",),
        checked_opening_map={"D1": "A1"},
    )
    inv_post_d1 = inv_pre.with_tonal_state(
        is_tonal=True,
        tone_categories=("A1", "B1", "D1"),
        tone_realization_map=dict(tmap_post_d1),
    )
    inv_post_a1 = inv_pre.with_tonal_state(
        is_tonal=True,
        tone_categories=("A1", "B1", "D1"),
        tone_realization_map=dict(tmap_post_a1),
    )

    # Track-C live lexicon only attests A1 and B1 (D1 has 0 occurrences!).
    wf_a1 = _mk_form(("p", "a"), form_id="F_N00_C1", variety_id="N00", concept_id="CONCEPT_001", grammar=gram, tones=((1, "A1", "⁵⁵"),))
    wf_b1 = _mk_form(("t", "i"), form_id="F_N00_C2", variety_id="N00", concept_id="CONCEPT_002", grammar=gram, tones=((1, "B1", "³⁵"),))
    root_core = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(wf_a1,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(wf_b1,)),
    }
    assert _collect_attested_tone_categories(root_core) == frozenset({"A1", "B1"})
    profiles = {
        "CONCEPT_001": ConceptProfile(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, stability_gamma=0.5, borrowability_b=0.1, semantic_cluster_id=1),
        "CONCEPT_002": ConceptProfile(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, stability_gamma=0.5, borrowability_b=0.1, semantic_cluster_id=1),
    }

    phylogeny = SimulatedPhylogeny(
        root_id="N00",
        ingroup_root_id="N00",
        root_depth_ky=2.0,
        total_depth_ky=2.0,
        include_outgroup=False,
        nodes=(
            PhyloNode(node_id="N00", parent_id=None, children_ids=("L01", "L02", "L03"), time_from_root_ky=0.0, is_leaf=False, is_root=True, depth=0),
            PhyloNode(node_id="L01", parent_id="N00", children_ids=(), time_from_root_ky=2.0, is_leaf=True, is_root=False, depth=1),
            PhyloNode(node_id="L02", parent_id="N00", children_ids=(), time_from_root_ky=2.0, is_leaf=True, is_root=False, depth=1),
            PhyloNode(node_id="L03", parent_id="N00", children_ids=(), time_from_root_ky=2.0, is_leaf=True, is_root=False, depth=1),
        ),
        edges=(
            PhyloEdge(branch_id="N00->L01", parent_id="N00", child_id="L01", t_start_ky=0.0, t_end_ky=2.0, duration_ky=2.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L02", parent_id="N00", child_id="L02", t_start_ky=0.0, t_end_ky=2.0, duration_ky=2.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L03", parent_id="N00", child_id="L03", t_start_ky=0.0, t_end_ky=2.0, duration_ky=2.0, is_terminal=True),
        ),
        ingroup_leaf_ids=("L01", "L02", "L03"),
        outgroup_leaf_ids=(),
        leaf_ids=("L01", "L02", "L03"),
        internal_node_ids=("N00",),
    )
    geography = simulate_geography(phylogeny, cfg.geography_rate, seeds)

    # Step 1: vacuous D1 drift on Track C (0 hits) -> must suppress EVT_TDRIFT yet sync tone_realization_map!
    # Step 2: real A1 drift on Track C (1 hit) -> must emit EVT_TDRIFT and update A1 to ⁴⁴ while preserving D1=⁵³!
    act_d1 = _RecordedVerticalAction(
        time_ky=0.5,
        step_order=1,
        kind="tone_drift",
        tone_map_snapshot=dict(tmap_post_d1),
        post_inventory=inv_post_d1,
        tone_drift_details={"kind": "contour_shift", "category": "D1", "old_chao": "⁵¹", "new_chao": "⁵³"},
        active_stress_system="none",
    )
    act_a1 = _RecordedVerticalAction(
        time_ky=1.2,
        step_order=2,
        kind="tone_drift",
        tone_map_snapshot=dict(tmap_post_a1),
        post_inventory=inv_post_a1,
        tone_drift_details={"kind": "contour_shift", "category": "A1", "old_chao": "⁵⁵", "new_chao": "⁴⁴"},
        active_stress_system="none",
    )
    branch_records = {
        "N00->L01": _TrackABranchRecord(
            edge=phylogeny.edges[0],
            actions=(act_d1, act_a1),
            executable_rules=(),
            rule_truths=(),
            end_inventory=inv_post_a1,
            end_core_lexicon=root_core,
            end_latent_pool={},
            edges=(),
            events=(),
            end_stress_system="none",
            end_grammar=gram,
            rule_extensions=(),
            tail_events=(),
            rejection_reasons={},
        ),
        "N00->L02": _TrackABranchRecord(
            edge=phylogeny.edges[1],
            actions=(act_d1,),
            executable_rules=(),
            rule_truths=(),
            end_inventory=inv_post_d1,
            end_core_lexicon=root_core,
            end_latent_pool={},
            edges=(),
            events=(),
            end_stress_system="none",
            end_grammar=gram,
            rule_extensions=(),
            tail_events=(),
            rejection_reasons={},
        ),
        "N00->L03": _TrackABranchRecord(
            edge=phylogeny.edges[2],
            actions=(),
            executable_rules=(),
            rule_truths=(),
            end_inventory=inv_pre,
            end_core_lexicon=root_core,
            end_latent_pool={},
            edges=(),
            events=(),
            end_stress_system="none",
            end_grammar=gram,
            rule_extensions=(),
            tail_events=(),
            rejection_reasons={},
        ),
    }

    node_lexicons, node_invs, _all_edges, all_events, _cov = _replay_chronological(
        config=cfg,
        priors=priors,
        phylogeny=phylogeny,
        geography=geography,
        seeds=seeds,
        grammar=gram,
        root_inventory=inv_pre,
        root_core=root_core,
        root_templates=ParadigmTemplateSet(profile=cfg.morphology.profile, templates={}),
        concept_profiles=profiles,
        branch_records=branch_records,
        time_grid=(0.0, 2.0),
        enable_borrowing=False,
        enable_noise=False,
        record_truth=True,
    )

    td_l01 = [e for e in all_events if e.event_kind == "tone_drift" and e.branch_id == "N00->L01"]
    assert len(td_l01) == 1, f"Expected only the active A1 tone_drift on L01, got {td_l01}"
    assert td_l01[0].details.get("category") == "A1"
    assert len(td_l01[0].affected_form_ids) == 1
    assert node_invs["L01"].tone_realization_map == tmap_post_a1
    assert node_lexicons["L01"]["CONCEPT_001"].citation_forms[0].tones[0].surface_chao == "⁴⁴"

    # On L02 (ONLY vacuous D1 drift): 0 EVT_TDRIFT emitted, yet tone_realization_map stays 100% synced!
    td_l02 = [e for e in all_events if e.event_kind == "tone_drift" and e.branch_id == "N00->L02"]
    assert td_l02 == []
    assert node_invs["L02"].tone_realization_map == tmap_post_d1


def test_iter10_e2e_no_bare_consonant_voicing_or_zero_hit_tone_drift() -> None:
    """End-to-end verification on STANDARD seed=16606 and TONAL_SINOSPHERE seed=16604."""
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()

    for preset, seed in (
        (PresetName.STANDARD, 16606),
        (PresetName.TONAL_SINOSPHERE, 16604),
    ):
        cfg = SimulationConfig.from_preset(preset, seed=seed)
        bundle = simulate_family(cfg)

        # 1. Zero consonant voicing/devoicing rules with bare $CONSONANT or anti-assimilatory voice trigger!
        for rt in bundle.branch_rules.rules:
            if rt.operation == "substitute" and rt.feature_delta.get("voice") in ("+", "-"):
                if rt.target_predicate.get("syllabic") != "+":
                    v_delta = rt.feature_delta["voice"]
                    for pred in (rt.left_context_predicate, rt.right_context_predicate):
                        if pred and pred.get("syllabic") == "-":
                            if v_delta == "+":
                                assert pred.get("voice") == "+" or pred.get("nasal") == "+", (
                                    f"Bare/anti-assimilatory voicing context on {rt.rule_id}: {rt.dsl_projection}"
                                )
                            else:
                                assert pred.get("voice") == "-" or pred.get("spread_glottis") == "+", (
                                    f"Bare/anti-assimilatory devoicing context on {rt.rule_id}: {rt.dsl_projection}"
                                )
            # Every exported rule DSL parses cleanly in ForwardRuleEngine!
            parsed = parse_forward_rule(
                rt.dsl_projection,
                rule_id=rt.rule_id,
                phoneme_classes={c.class_id: c.members for c in bundle.phoneme_classes.classes},
            )
            assert parsed is not None
            _ = eng

        # 2. Zero vacuous 0-hit contour_shift / flip_flop EVT_TDRIFT events!
        for ev in bundle.events.events:
            if ev.event_kind == "tone_drift" and ev.details.get("kind") in ("contour_shift", "flip_flop"):
                assert len(ev.affected_form_ids) >= 1, (
                    f"Vacuous 0-hit tone_drift emitted: {ev.event_id} {ev.details}"
                )
