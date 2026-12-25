"""Iteration-16 Micro-Closure (`SP-Iter16`, `#350` Opus-16 Consensus) regression suite.

Covers all 6 consensus items:
1. `SP-16.1`: `resolve_floating_tones_on_deletion` preserves `prev_syllables`,
   `lexical_stress_slot_id`, and `lexical_stress_syllable_index` across all 3 `rules.py`
   call sites (devocalization, `DELETE`, and `COALESCE` with `new_lex_stress_sid` remapped
   before calling `resolve_floating_tones_on_deletion`), fixing `SYNTH_V17_FAM_02`
   `N04->N05 CONCEPT_075` (`θ e ³¹ b a ⁵⁵ w ˈaː l ³³⁴` syncopating `a ⁵⁵` -> `³⁵` on syl 0).
2. `SP-16.2`: Non-palatalized labial obstruent -> coronal strident/affricate/`[-anterior]`
   obstruent (`p > ʃ / _ #`) strictly requires a FOLLOWING front/palatal trigger
   (`_pred_is_front_or_palatal_trigger(adj_right)`), while keeping Tswana/Romanian
   `p > tʃ / _ i`, palatalized `pʲ > ʃ / tʃ`, `COALESCE` `p + j > tʃ / ʃ`, `p > t / _ t`,
   and `f > θ` untouched.
3. `SP-16.3`: Coda and preconsonantal stop/affricate post-aspiration (`t > tʰ / _ $CONSONANT`,
   `t > tʰ / _ #`) blocked on `SUBSTITUTE`, while keeping `# _`, `@onset`, `@stressed`,
   unconditioned series shifts, `_ V`, `_ h`, `# t r > # tʰ r`, and `COALESCE t + h > tʰ` legal.
4. `SP-16.4 (4a)`: Check `#11d` blocks strident genesis (`β > v`, `ɸ > f`, `θ > s`) when
   `@unstressed` is the sole conditioning context, while keeping Verner `s > z` / `θ > ð`
   and unconditioned/`# _`/`@stressed` `β > v` legal.
5. `SP-16.4 (4b)`: `_is_anti_assimilatory_before_front_vowel` blocks coronal sibilant
   fricative -> non-strident (`s/z > θ/ð / _ {e, i}`) outside `V _ V`, while preserving
   Castilian affricate `ts/dz > θ/ð / _ {e, i}`, unconditioned ceceo `s > θ`, and `V _ i`.
6. `SP-16.4 (4c)` + `(Q5a)`:
   - Voiced consonantal sonorant (`r, ɾ, l, m, n`, excluding glides `j, w`) -> voiceless
     obstruent (exempting lateral-to-lateral `l > ɬ`) requires an adjacent voiceless/aspirated
     consonant or `is_wf_or_coda` (blocking `r > s / _ $VOWEL`, `#r > #s`, unconditioned `r > s`
     while keeping Yakut `#j > #s`, Welsh `#l > #ɬ` / `l > ɬ`, and Czech-type `r > s / [-voice] _`,
     `rʲ > ʃ / [-voice] _`, `r > s / _ #` legal).
   - Voiceless coronal oral plosive rhotacism (`t, tʰ > ɾ/r`) requires medial/post-vocalic/coda/
     pre-voiced-C lenition context (blocking `#t > #r`, `t > r / @onset`, unconditioned `t > r`
     while keeping Austronesian `d > r` everywhere and American English `t > ɾ / V _ V` legal).
"""

from __future__ import annotations

from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import resolve_floating_tones_on_deletion
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleFamily,
    RuleOperation,
    apply_rule_to_form,
    is_articulatory_step_plausible,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import SandhiRegime, ToneDomain, ToneRegime
from conlang_cognate_generation.schemas.config import ProsodyToneConfig
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)


# ---------------------------------------------------------------------------
# SP-16.1: Lexical stress preservation inside resolve_floating_tones_on_deletion
# ---------------------------------------------------------------------------


def _build_concept_075_form(
    gram: SyllabificationGrammar,
) -> tuple[WordForm, PhonemeInventory, ProsodyToneConfig, dict[str, str]]:
    """Construct `θ e ³¹ b a ⁵⁵ w ˈaː l ³³⁴` (SYNTH_V17_FAM_02 N04->N05 CONCEPT_075)."""
    tmap = {
        "A1": "⁵⁵",
        "A2": "³³⁴",
        "B1": "³⁵",
        "B2": "²²",
        "C1": "³¹",
        "C2": "³³",
    }
    pcfg = ProsodyToneConfig(
        stress_system="lexical",
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        float_dock_direction="left",
    )
    inv = PhonemeInventory(
        consonants=("θ", "b", "w", "l"),
        vowels=("e", "a", "aː"),
        is_tonal=True,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_realization_map=tmap,
    )
    syms = ("θ", "e", "b", "a", "w", "aː", "l")
    slots = tuple(
        SegSlot(slot_id=f"S{i}", symbol=sym, morph_id="M0")
        for i, sym in enumerate(syms)
    )
    tones = (
        ToneAuto(
            tone_id="T0",
            targets=("M", "L"),
            docked_nucleus_slot_id="S1",
            surface_chao="³¹",
            tone_category="C1",
        ),
        ToneAuto(
            tone_id="T1",
            targets=("H",),
            docked_nucleus_slot_id="S3",
            surface_chao="⁵⁵",
            tone_category="A1",
        ),
        ToneAuto(
            tone_id="T2",
            targets=("M", "M", "H"),
            docked_nucleus_slot_id="S5",
            surface_chao="³³⁴",
            tone_category="A2",
        ),
    )
    wf = WordForm(
        form_id="F_N04_CONCEPT_075",
        variety_id="N04",
        concept_id="CONCEPT_075",
        slots=slots,
        boundaries=(),
        morphs=(Morph(morph_id="M0", etymon_id="E0", role=MorphRole.ROOT),),
        tones=tones,
        lexical_stress_slot_id="S5",
        lexical_stress_syllable_index=2,
        etymon_id="E0",
    )
    wf = syllabify_word(wf, grammar=gram, stress_system="lexical")
    return wf, inv, pcfg, tmap


def test_sp16_1_delete_preserves_lexical_stress_on_concept_075() -> None:
    """`DELETE` syncopating `a ⁵⁵` in `θ e ³¹ b a ⁵⁵ w ˈaː l ³³⁴` yields `³⁵` on syllable 0."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    wf, inv, pcfg, tmap = _build_concept_075_form(gram)
    assert [s.stressed for s in wf.syllables] == [False, False, True]

    del_rule = ExecutableSoundRule(
        rule_id="R_SYNC_075",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+", "_stressed": "+"}),
        syllable_position="unstressed",
    )
    out, _, applied = apply_rule_to_form(
        wf,
        del_rule,
        target_form_id="F_N05_CONCEPT_075",
        inventory=inv,
        grammar=gram,
        prosody_cfg=pcfg,
    )
    assert applied is True
    assert [s.symbol for s in out.slots] == ["θ", "e", "b", "w", "aː", "l"]
    assert [s.stressed for s in out.syllables] == [False, True]
    assert out.lexical_stress_slot_id == "S5"
    assert [t.surface_chao for t in out.tones] == ["³⁵", "³³⁴"]

    # Direct call with lexical stress kwargs matches `apply_rule_to_form` (and contrasts with
    # legacy call without stress kwargs, which defaults stress to syllable 0 and yields `³³⁴`).
    kept = tuple(s for s in wf.slots if s.slot_id != "S3")
    fixed_tones, _ = resolve_floating_tones_on_deletion(
        slots_before=wf.slots,
        surviving_slots=kept,
        deleted_slot_ids={"S3"},
        existing_tones=wf.tones,
        prosody_cfg=pcfg,
        tone_map=tmap,
        boundaries_before=wf.boundaries,
        morphs_before=wf.morphs,
        prev_syllables=wf.syllables,
        lexical_stress_slot_id=wf.lexical_stress_slot_id,
        lexical_stress_syllable_index=wf.lexical_stress_syllable_index,
        inventory=inv,
        grammar=gram,
    )
    assert [t.surface_chao for t in fixed_tones] == ["³⁵", "³³⁴"]

    legacy_tones, _ = resolve_floating_tones_on_deletion(
        slots_before=wf.slots,
        surviving_slots=kept,
        deleted_slot_ids={"S3"},
        existing_tones=wf.tones,
        prosody_cfg=pcfg,
        tone_map=tmap,
        boundaries_before=wf.boundaries,
        morphs_before=wf.morphs,
        inventory=inv,
        grammar=gram,
    )
    assert [t.surface_chao for t in legacy_tones] == ["³³⁴", "³³⁴"]


def test_sp16_1_prev_syllables_fallback_and_compound_stress_preservation() -> None:
    """Passing `prev_syllables` with deleted slot/tone IDs succeeds and preserves stress fallback."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    tmap = {
        "A1": "⁵⁵",
        "A2": "³³⁴",
        "B1": "³⁵",
        "B2": "²²",
        "C1": "³¹",
        "C2": "³³",
    }
    pcfg = ProsodyToneConfig(
        stress_system="lexical",
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        float_dock_direction="left",
    )
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "θ", "b", "w", "l"),
        vowels=("a", "e", "aː"),
        is_tonal=True,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_realization_map=tmap,
    )
    # Compound `p a ³¹ + θ e ³¹ b a ⁵⁵ w ˈaː l ³³⁴`:
    # `lexical_stress_slot_id` only records domain 0's stressed slot (`S1`), while domain 1's
    # stress on `S7` (`aː`) is preserved ONLY through `prev_syllables`!
    syms = ("p", "a", "θ", "e", "b", "a", "w", "aː", "l")
    slots = tuple(
        SegSlot(slot_id=f"S{i}", symbol=sym, morph_id="M0" if i < 2 else "M1")
        for i, sym in enumerate(syms)
    )
    bounds = (
        BoundarySlot(
            boundary_id="B0",
            symbol="+",
            after_slot_index=1,
            left_morph_id="M0",
            right_morph_id="M1",
        ),
    )
    tones = (
        ToneAuto(tone_id="T0", targets=("M", "L"), docked_nucleus_slot_id="S1", surface_chao="³¹", tone_category="C1"),
        ToneAuto(tone_id="T1", targets=("M", "L"), docked_nucleus_slot_id="S3", surface_chao="³¹", tone_category="C1"),
        ToneAuto(tone_id="T2", targets=("H",), docked_nucleus_slot_id="S5", surface_chao="⁵⁵", tone_category="A1"),
        ToneAuto(tone_id="T3", targets=("M", "M", "H"), docked_nucleus_slot_id="S7", surface_chao="³³⁴", tone_category="A2"),
    )
    wf = WordForm(
        form_id="F_COMP",
        variety_id="N04",
        concept_id="CONCEPT_COMP",
        slots=slots,
        boundaries=bounds,
        morphs=(
            Morph(morph_id="M0", etymon_id="E0", role=MorphRole.ROOT),
            Morph(morph_id="M1", etymon_id="E1", role=MorphRole.ROOT),
        ),
        tones=tones,
        lexical_stress_slot_id="S7",
        lexical_stress_syllable_index=3,
        etymon_id="E0",
    )
    wf = syllabify_word(wf, grammar=gram, stress_system="lexical")
    # Domain 0 stressed syl=0 (`S1`), Domain 1 stressed syl=3 (`S7`); lexical_stress_slot_id is `S1`!
    assert wf.lexical_stress_slot_id == "S1"
    assert [s.stressed for s in wf.syllables] == [True, False, False, True]

    # Delete `S5` (`a ⁵⁵`) in domain 1: `prev_syllables` must keep domain 1 stress on `S7` (`aː`)
    # so `S3` (`e`) stays unstressed and redocks to `³⁵` (not `³³⁴`)!
    kept = tuple(s for s in wf.slots if s.slot_id != "S5")
    redocked, _ = resolve_floating_tones_on_deletion(
        slots_before=wf.slots,
        surviving_slots=kept,
        deleted_slot_ids={"S5"},
        existing_tones=wf.tones,
        prosody_cfg=pcfg,
        tone_map=tmap,
        boundaries_before=wf.boundaries,
        morphs_before=wf.morphs,
        prev_syllables=wf.syllables,
        lexical_stress_slot_id=wf.lexical_stress_slot_id,
        lexical_stress_syllable_index=wf.lexical_stress_syllable_index,
        inventory=inv,
        grammar=gram,
    )
    assert [t.surface_chao for t in redocked] == ["³¹", "³⁵", "³³⁴"]


def test_sp16_1_devocalization_and_coalesce_call_sites_preserve_lexical_stress() -> None:
    """Devocalization (`i > j`) and `COALESCE` (with remapped `new_lex_stress_sid`) preserve stress."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    tmap = {
        "A1": "⁵⁵",
        "A2": "³³⁴",
        "B1": "³⁵",
        "B2": "²²",
        "C1": "³¹",
        "C2": "³³",
    }
    pcfg = ProsodyToneConfig(
        stress_system="lexical",
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        float_dock_direction="left",
    )

    # (a) Devocalization: `θ e ³¹ b i ⁵⁵ ˈaː l ³³⁴` with `i > j / _ $VOWEL`
    inv_devoc = PhonemeInventory(
        consonants=("θ", "b", "j", "l"),
        vowels=("e", "i", "aː"),
        is_tonal=True,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_realization_map=tmap,
    )
    syms_devoc = ("θ", "e", "b", "i", "aː", "l")
    slots_devoc = tuple(
        SegSlot(slot_id=f"SD{i}", symbol=sym, morph_id="M0")
        for i, sym in enumerate(syms_devoc)
    )
    tones_devoc = (
        ToneAuto(tone_id="TD0", targets=("M", "L"), docked_nucleus_slot_id="SD1", surface_chao="³¹", tone_category="C1"),
        ToneAuto(tone_id="TD1", targets=("H",), docked_nucleus_slot_id="SD3", surface_chao="⁵⁵", tone_category="A1"),
        ToneAuto(tone_id="TD2", targets=("M", "M", "H"), docked_nucleus_slot_id="SD4", surface_chao="³³⁴", tone_category="A2"),
    )
    wf_devoc = syllabify_word(
        WordForm(
            form_id="F_DEVOC",
            variety_id="N04",
            concept_id="CONCEPT_DEVOC",
            slots=slots_devoc,
            boundaries=(),
            morphs=(Morph(morph_id="M0", etymon_id="E0", role=MorphRole.ROOT),),
            tones=tones_devoc,
            lexical_stress_slot_id="SD4",
            lexical_stress_syllable_index=2,
            etymon_id="E0",
        ),
        grammar=gram,
        stress_system="lexical",
    )
    devoc_rule = ExecutableSoundRule(
        rule_id="R_DEVOC",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+"},
        target_symbols=("i",),
        explicit_mapping={"i": "j"},
        right_context_predicate={"syllabic": "+"},
    )
    out_devoc, _, app_devoc = apply_rule_to_form(
        wf_devoc,
        devoc_rule,
        target_form_id="F_DEVOC_OUT",
        inventory=inv_devoc,
        grammar=gram,
        prosody_cfg=pcfg,
    )
    assert app_devoc is True
    assert [s.symbol for s in out_devoc.slots] == ["θ", "e", "b", "j", "aː", "l"]
    assert [s.stressed for s in out_devoc.syllables] == [False, True]
    assert [t.surface_chao for t in out_devoc.tones] == ["³⁵", "³³⁴"]

    # (b) COALESCE: `θ e ³¹ i j ⁵⁵ w ˈa a ³³⁴` where `i + j > j` (V+C->C floats `⁵⁵` left onto `e ³¹`)
    #     AND `a + a > aː` (V+V->V coalesces the stressed vowel, requiring `new_lex_stress_sid` remap
    #     BEFORE `resolve_floating_tones_on_deletion` so `aː` keeps stress and `e` redocks to `³⁵`!).
    inv_coal = PhonemeInventory(
        consonants=("θ", "j", "w", "l"),
        vowels=("e", "i", "a", "aː"),
        is_tonal=True,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_realization_map=tmap,
    )
    syms_coal = ("θ", "e", "i", "j", "w", "a", "a", "l")
    slots_coal = tuple(
        SegSlot(slot_id=f"SC{i}", symbol=sym, morph_id="M0")
        for i, sym in enumerate(syms_coal)
    )
    tones_coal = (
        ToneAuto(tone_id="TC0", targets=("M", "L"), docked_nucleus_slot_id="SC1", surface_chao="³¹", tone_category="C1"),
        ToneAuto(tone_id="TC1", targets=("H",), docked_nucleus_slot_id="SC2", surface_chao="⁵⁵", tone_category="A1"),
        ToneAuto(tone_id="TC2", targets=("M", "M", "H"), docked_nucleus_slot_id="SC5", surface_chao="³³⁴", tone_category="A2"),
    )
    wf_coal = syllabify_word(
        WordForm(
            form_id="F_COAL",
            variety_id="N04",
            concept_id="CONCEPT_COAL",
            slots=slots_coal,
            boundaries=(),
            morphs=(Morph(morph_id="M0", etymon_id="E0", role=MorphRole.ROOT),),
            tones=tones_coal,
            lexical_stress_slot_id="SC5",
            lexical_stress_syllable_index=2,
            etymon_id="E0",
        ),
        grammar=gram,
        stress_system="lexical",
    )
    coal_rule = ExecutableSoundRule(
        rule_id="R_COAL",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.COALESCE,
        target_predicate={},
        target_symbols=("i", "a"),
        second_target_predicate={},
        second_target_symbols=("j", "a"),
        explicit_mapping={"i+j": "j", "a+a": "aː"},
    )
    out_coal, _, app_coal = apply_rule_to_form(
        wf_coal,
        coal_rule,
        target_form_id="F_COAL_OUT",
        inventory=inv_coal,
        grammar=gram,
        prosody_cfg=pcfg,
    )
    assert app_coal is True
    assert [s.symbol for s in out_coal.slots] == ["θ", "e", "j", "w", "aː", "l"]
    assert [s.stressed for s in out_coal.syllables] == [False, True]
    assert out_coal.lexical_stress_slot_id == out_coal.slots[4].slot_id
    assert [t.surface_chao for t in out_coal.tones] == ["³⁵", "³³⁴"]


# ---------------------------------------------------------------------------
# SP-16.2: Non-palatalized labial obstruent -> coronal sibilant/affricate/[-ant]
# ---------------------------------------------------------------------------


def test_sp16_2_labial_obstruent_to_coronal_sibilant_or_affricate() -> None:
    """`p > ʃ / _ #` and left-triggered `p > tʃ / i _` blocked; regressive `_ i`, `pʲ`, COALESCE kept."""
    front_v = {"syllabic": "+", "back": "-"}
    pal_glide = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"}

    # Blocked anti-natural cases:
    assert not is_articulatory_step_plausible("p", "ʃ", syllable_pos="word_final")
    assert not is_articulatory_step_plausible("p", "ʃ", right_ctx=[{"_boundary": "#"}])
    assert not is_articulatory_step_plausible("p", "ʃ")
    assert not is_articulatory_step_plausible("p", "tʃ")
    assert not is_articulatory_step_plausible("b", "dʒ", syllable_pos="word_final")
    assert not is_articulatory_step_plausible("f", "ʃ", syllable_pos="word_final")
    assert not is_articulatory_step_plausible("p", "ɕ", syllable_pos="word_final")
    # Left front/palatal trigger alone must NOT allow labial -> coronal palatalization:
    assert not is_articulatory_step_plausible("p", "tʃ", left_ctx=front_v)
    assert not is_articulatory_step_plausible("p", "ʃ", left_ctx=pal_glide)

    # Preserved positive diachronic pathways:
    assert is_articulatory_step_plausible("p", "tʃ", right_ctx=front_v)
    assert is_articulatory_step_plausible("p", "ʃ", right_ctx=front_v)
    assert is_articulatory_step_plausible("p", "tʃ", right_ctx=pal_glide)
    assert is_articulatory_step_plausible("pʲ", "tʃ")
    assert is_articulatory_step_plausible("pʲ", "ʃ")
    assert is_articulatory_step_plausible("p", "tʃ", operation=RuleOperation.COALESCE)
    assert is_articulatory_step_plausible("p", "ʃ", operation=RuleOperation.COALESCE)
    assert is_articulatory_step_plausible(
        "p", "t", right_ctx={"syllabic": "-", "coronal": "+", "anterior": "+"}
    )
    assert is_articulatory_step_plausible("f", "θ")


# ---------------------------------------------------------------------------
# SP-16.3: Coda & preconsonantal stop/affricate post-aspiration
# ---------------------------------------------------------------------------


def test_sp16_3_coda_and_preconsonantal_stop_aspiration() -> None:
    """`t > tʰ / _ $CONSONANT` & `_ #` blocked; `# _`, `# t r`, `@onset`, `@stressed`, `_ h`, COALESCE kept."""
    cons = {"syllabic": "-"}
    son_c = {"syllabic": "-", "sonorant": "+"}
    obstr_c = {"syllabic": "-", "sonorant": "-"}
    sg_c = {"syllabic": "-", "spread_glottis": "+"}
    vowel = {"syllabic": "+"}

    # Blocked anti-natural cases:
    assert not is_articulatory_step_plausible("t", "tʰ", right_ctx=cons)
    assert not is_articulatory_step_plausible("p", "pʰ", right_ctx=cons)
    assert not is_articulatory_step_plausible("ts", "tsʰ", right_ctx=cons)
    assert not is_articulatory_step_plausible("t", "tʰ", syllable_pos="word_final")
    assert not is_articulatory_step_plausible("t", "tʰ", right_ctx=[{"_boundary": "#"}])
    assert not is_articulatory_step_plausible("t", "tʰ", syllable_pos="coda")
    # Medial preconsonantal before sonorant (not word-initial / onset) and `# _ obstr` blocked:
    assert not is_articulatory_step_plausible("t", "tʰ", right_ctx=son_c)
    assert not is_articulatory_step_plausible("t", "tʰ", syllable_pos="word_initial", right_ctx=obstr_c)

    # Preserved positive diachronic pathways:
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="word_initial")
    assert is_articulatory_step_plausible("t", "tʰ", left_ctx=[{"_boundary": "#"}])
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="onset")
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="stressed")
    assert is_articulatory_step_plausible("t", "tʰ")
    assert is_articulatory_step_plausible("t", "tʰ", right_ctx=vowel)
    assert is_articulatory_step_plausible("t", "tʰ", right_ctx=sg_c)
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="word_initial", right_ctx=son_c)
    assert is_articulatory_step_plausible("t", "tʰ", syllable_pos="onset", right_ctx=son_c)
    assert is_articulatory_step_plausible(
        "t", "tʰ", right_ctx=cons, operation=RuleOperation.COALESCE
    )


# ---------------------------------------------------------------------------
# SP-16.4 (4a, 4b, 4c) + Q5a: Narrow conditioning guards
# ---------------------------------------------------------------------------


def test_sp16_4a_unstressed_strident_fortition() -> None:
    """`β > v / @unstressed` blocked; unconditioned/`#_`/`@stressed` `β > v` & Verner `s > z` kept."""
    assert not is_articulatory_step_plausible("β", "v", syllable_pos="unstressed")
    assert not is_articulatory_step_plausible("β", "v", stress_cond="unstressed")
    assert not is_articulatory_step_plausible("ɸ", "f", syllable_pos="unstressed")
    assert not is_articulatory_step_plausible("θ", "s", syllable_pos="unstressed")

    # Preserved positive pathways:
    assert is_articulatory_step_plausible("β", "v")
    assert is_articulatory_step_plausible("β", "v", syllable_pos="word_initial")
    assert is_articulatory_step_plausible("β", "v", syllable_pos="stressed")
    assert is_articulatory_step_plausible("s", "z", syllable_pos="unstressed")
    assert is_articulatory_step_plausible("θ", "ð", syllable_pos="unstressed")


def test_sp16_4b_coronal_sibilant_fricative_destridentization_before_front_vowel() -> None:
    """`s/z > θ/ð / _ {e, i}` blocked; Castilian `ts/dz > θ/ð / _ {e, i}`, uncond `s > θ`, `V _ i` kept."""
    front_v = {"syllabic": "+", "back": "-"}
    any_v = {"syllabic": "+"}

    assert not is_articulatory_step_plausible("s", "θ", right_ctx=front_v)
    assert not is_articulatory_step_plausible("z", "ð", right_ctx=front_v)

    # Preserved positive pathways:
    assert is_articulatory_step_plausible("ts", "θ", right_ctx=front_v)
    assert is_articulatory_step_plausible("dz", "ð", right_ctx=front_v)
    assert is_articulatory_step_plausible("s", "θ")
    assert is_articulatory_step_plausible("z", "ð")
    assert is_articulatory_step_plausible("s", "θ", left_ctx=any_v, right_ctx=front_v)
    assert is_articulatory_step_plausible("z", "ð", left_ctx=any_v, right_ctx=front_v)


def test_sp16_4c_voiced_consonantal_sonorant_to_voiceless_obstruent() -> None:
    """`r > s / _ $VOWEL`, `#r > #s`, uncond `r > s` blocked; `#j > #s`, `l > ɬ`, `[-voice] _` kept."""
    vowel = {"syllabic": "+"}
    vless_c = {"syllabic": "-", "voice": "-"}
    asp_c = {"syllabic": "-", "spread_glottis": "+"}

    assert not is_articulatory_step_plausible("r", "s", right_ctx=vowel)
    assert not is_articulatory_step_plausible("r", "s", syllable_pos="word_initial")
    assert not is_articulatory_step_plausible("r", "s")
    assert not is_articulatory_step_plausible("ɾ", "s")
    assert not is_articulatory_step_plausible("n", "s", right_ctx=vowel)

    # Preserved positive pathways:
    assert is_articulatory_step_plausible("j", "s", syllable_pos="word_initial")
    assert is_articulatory_step_plausible("l", "ɬ")
    assert is_articulatory_step_plausible("l", "ɬ", syllable_pos="word_initial")
    assert is_articulatory_step_plausible("r", "s", left_ctx=vless_c)
    assert is_articulatory_step_plausible("rʲ", "ʃ", left_ctx=vless_c)
    assert is_articulatory_step_plausible("r", "s", right_ctx=asp_c)
    assert is_articulatory_step_plausible("r", "s", syllable_pos="word_final")
    assert is_articulatory_step_plausible("r", "s", syllable_pos="coda")


def test_sp16_4_q5a_voiceless_coronal_plosive_rhotacism() -> None:
    """Unconditioned/`#_`/`@onset` `t > r` blocked; Austronesian `d > r` & `t > ɾ / V _ V` kept."""
    vowel = {"syllabic": "+"}
    vless_c = {"syllabic": "-", "voice": "-"}
    voiced_c = {"syllabic": "-", "voice": "+"}

    assert not is_articulatory_step_plausible("t", "r")
    assert not is_articulatory_step_plausible("t", "ɾ")
    assert not is_articulatory_step_plausible("tʰ", "r")
    assert not is_articulatory_step_plausible("t", "r", syllable_pos="word_initial")
    assert not is_articulatory_step_plausible("t", "r", syllable_pos="onset")
    assert not is_articulatory_step_plausible("t", "ɾ", left_ctx=vowel, right_ctx=vless_c)

    # Preserved positive pathways:
    assert is_articulatory_step_plausible("d", "r")
    assert is_articulatory_step_plausible("d", "ɾ")
    assert is_articulatory_step_plausible("d", "r", syllable_pos="word_initial")
    assert is_articulatory_step_plausible("d", "r", syllable_pos="onset")
    assert is_articulatory_step_plausible("t", "ɾ", left_ctx=vowel, right_ctx=vowel)
    assert is_articulatory_step_plausible("t", "r", left_ctx=vowel, right_ctx=vowel)
    assert is_articulatory_step_plausible("t", "ɾ", left_ctx=vowel)
    assert is_articulatory_step_plausible("t", "ɾ", syllable_pos="word_final")
    assert is_articulatory_step_plausible("t", "ɾ", right_ctx=voiced_c)
