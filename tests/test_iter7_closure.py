"""Iteration-7 closure tests covering SP1, SP2, SP3, and SP4.

Verifies:
- SP1: Complete 2-overt-contour (`{"H": "⁵⁵", "L": "¹¹"}`) equipollent tone-domain consistency
       across creation (`t=0` `PhonemeInventory` / `sample_proto_inventory`), `REGISTROGENESIS_ONSET`,
       `is_true_privative_zero_tone_system`, `enforce_tone_domain_invariants`, epenthesis
       (`_is_omnisyllabic_tone_system` / `_dock_tones_on_new_nuclei`), borrowing (`execute_borrowing_event`),
       coining (`build_stem_word_form`), paradigms, boundary fusion, and `validate_bundle`, while
       keeping genuine 1-overt-tone `H/Ø` privative systems (`{"H": "⁵⁵"}`) 100% untouched!
- SP2: Zero silent `enforce_hard_pronounceability` skips inside `apply_rule_to_form`,
       heteromorphemic `C_i - C_i` / `h - h` allowed (`t iː m e s - h a d > t iː m e h - h a d`),
       tautomorphemic hard violations (`s a k ʔ u` under `k > h`, `a p h p a` under `h > Ø`, `#Cː`)
       rejected at candidate-proposal / areal-acceptance time, and zero `0`-hit exported rules
       across `branch_rules.json`, `events.json`, and `rule_extensions.json`.
- SP3: Narrow vowel-breaking `SPLIT` monomorphemic `VVV+` guard (blocks `oː > u o` on monomorphemic
       `w oː o - k a` while keeping heteromorphemic `w oː - a` and `k oː t a` open), `t=0`/coinage
       ban on monomorphemic bimodal `VːV`/`VVː` (`oː o`), and collapsed-loan same-base-quality
       long-vowel seam contraction (`iː + i -> iː`, `i + iː -> iː`, `iː + iː -> iː`) without
       altering general cross-morpheme hiatus resolution.
- SP4: Three narrow conditioning guards in `phonology/rules.py`:
       (1) `@unstressed`-only long-vowel fronting (`aː > æː / _ @unstressed`, `ɯː > iː / _ @unstressed`)
           blocked while triggered umlaut (`_ C i`, `_ i`) and shortening (`aː > æ / _ @unstressed`) stay open;
       (2) Martinet `_push` retroflex cross-articulator jump (`ŋ > ɳ`) blocked on
           `_is_valid_martinet_consonant_push_escape` ONLY while Hawaiian `t > k` and general
           retroflexion stay open;
       (3) word-final spontaneous consonant -> palatal (`m > ɲ / _ #`, `t > c / _ #`, `m > mʲ / _ #`)
           blocked while `m > ŋ / _ #`, `m > n / _ #`, and `m > ɲ / _ i` / `_ i #` stay open.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _replay_chronological,
    simulate_family,
    write_bundle_to_dir,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import (
    _repair_collapsed_loan_seam_hiatus,
    execute_borrowing_event,
)
from conlang_cognate_generation.lexicon.initializer import (
    build_stem_word_form,
    generate_phonotactic_segments,
)
from conlang_cognate_generation.morphology.innovations import fuse_word_form_boundaries
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    inflect_stem,
    resolve_seam_hiatus,
)
from conlang_cognate_generation.phonology.features import get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory, sample_proto_inventory
from conlang_cognate_generation.phonology.phonotactics import PhonotacticSampler
from conlang_cognate_generation.phonology.prosody import (
    apply_onset_registrogenesis,
    chao_to_targets,
    enforce_tone_domain_invariants,
    is_equipollent_syllable_tone_system,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _evaluate_candidate_homeostasis_and_info,
    _is_omnisyllabic_tone_system,
    _is_valid_martinet_consonant_push_escape,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import (
    BorrowingConfig,
    LexiconConfig,
    NoiseConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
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


def _mk_form(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_TEST",
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    boundaries: tuple[tuple[int, str], ...] = (),
    morph_splits: tuple[tuple[int, int, str, MorphRole], ...] | None = None,
    tones: tuple[tuple[int, str | None, str], ...] = (),
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
) -> WordForm:
    if morph_splits is None:
        morph_splits = ((0, len(segments), f"M_{form_id}_0", MorphRole.ROOT),)
    morphs = tuple(
        Morph(morph_id=mid, etymon_id=f"{etymon_id}_{i}", role=role)
        for i, (_, _, mid, role) in enumerate(morph_splits)
    )
    mid_by_idx: dict[int, str] = {}
    for start, end, mid, _ in morph_splits:
        for idx in range(start, end):
            mid_by_idx[idx] = mid
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=mid_by_idx[i],
            origin_etymon_id=etymon_id,
        )
        for i, sym in enumerate(segments)
    )
    b_objs = tuple(
        BoundarySlot(
            boundary_id=f"B_{form_id}_{bi}",
            symbol=bsym,  # type: ignore[arg-type]
            after_slot_index=after_i,
            left_morph_id=slots[after_i].morph_id,
            right_morph_id=slots[after_i + 1].morph_id,
        )
        for bi, (after_i, bsym) in enumerate(boundaries)
    )
    t_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{ti}",
            targets=chao_to_targets(chao),
            docked_nucleus_slot_id=slots[s_idx].slot_id,
            surface_chao=chao,
            tone_category=cat,
        )
        for ti, (s_idx, cat, chao) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        boundaries=b_objs,
        morphs=morphs,
        tones=t_objs,
        syllables=(),
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar, stress_system=stress_system)  # type: ignore[arg-type]


# ============================================================================
# SP1: Complete 2-Overt-Contour Equipollent Tone-Domain Consistency
# ============================================================================


def test_sp1_canonical_privative_helper_and_creation_registrogenesis() -> None:
    """Canonical guard separates genuine <=1-overt H/Ø from equipollent >=2-overt H/L at creation & registrogenesis."""
    two_map = {"H": "⁵⁵", "L": "¹¹"}
    one_map = {"H": "⁵⁵"}
    empty_l_map = {"H": "⁵", "L": ""}

    # 1. Canonical helper truth table
    assert is_true_privative_zero_tone_system(ToneDomain.SYLLABLE_PRIVATIVE, one_map) is True
    assert is_true_privative_zero_tone_system(ToneDomain.SYLLABLE_PRIVATIVE, empty_l_map) is True
    assert is_true_privative_zero_tone_system(ToneDomain.SYLLABLE_PRIVATIVE, two_map) is False
    assert is_true_privative_zero_tone_system(ToneDomain.OMNISYLLABIC_CONTOUR, one_map) is False
    assert is_true_privative_zero_tone_system(ToneDomain.WORD_CULMINATIVE, one_map) is False

    assert is_equipollent_syllable_tone_system(ToneDomain.OMNISYLLABIC_CONTOUR, two_map) is True
    assert is_equipollent_syllable_tone_system(ToneDomain.SYLLABLE_PRIVATIVE, two_map) is True
    assert is_equipollent_syllable_tone_system(ToneDomain.SYLLABLE_PRIVATIVE, one_map) is False
    assert is_equipollent_syllable_tone_system(ToneDomain.WORD_CULMINATIVE, two_map) is False

    # 2. PhonemeInventory creation: 2 overt contours NEVER remain SYLLABLE_PRIVATIVE; 1 overt stays SYLLABLE_PRIVATIVE.
    inv_2 = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H", "L"),
        tone_realization_map=two_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
    )
    assert inv_2.tone_domain is ToneDomain.OMNISYLLABIC_CONTOUR

    inv_1 = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map=one_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
    )
    assert inv_1.tone_domain is ToneDomain.SYLLABLE_PRIVATIVE

    # 3. t=0 sampling across many seeds: NEVER assigns SYLLABLE_PRIVATIVE when >=2 overt contours exist.
    priors = load_bundled_priors()
    for seed in range(40):
        cfg = SimulationConfig.from_preset(
            PresetName.STANDARD,
            seed=7100 + seed,
            prosody_tone=ProsodyToneConfig(initial_tone_mode="prior"),
        )
        inv_s = sample_proto_inventory(cfg, priors, np.random.default_rng(7100 + seed))
        overt_n = sum(1 for v in inv_s.tone_realization_map.values() if str(v).strip())
        if overt_n >= 2:
            assert inv_s.tone_domain is not ToneDomain.SYLLABLE_PRIVATIVE, (
                f"Seed {seed}: 2+ overt contours {inv_s.tone_realization_map} assigned SYLLABLE_PRIVATIVE"
            )

    # 4. De novo REGISTROGENESIS_ONSET (ATONAL -> SIMPLE with {"H": "⁵⁵", "L": "¹¹"}) assigns OMNISYLLABIC_CONTOUR.
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    inv_atonal = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n"),
        vowels=("a", "i", "u"),
    )
    forms_atonal = [
        _mk_form(("p", "a", "t", "a"), form_id="F_REG1", grammar=gram),
        _mk_form(("b", "a", "d", "i"), form_id="F_REG2", grammar=gram),
    ]
    res_reg = apply_onset_registrogenesis(
        forms_atonal,
        inv_atonal,
        p_cfg,
        rng=np.random.default_rng(7101),
        grammar=gram,
    )
    assert res_reg.inventory.tone_regime is ToneRegime.SIMPLE
    assert len(res_reg.inventory.tone_realization_map) == 2
    assert res_reg.inventory.tone_domain is ToneDomain.OMNISYLLABIC_CONTOUR
    for rf in res_reg.forms:
        v_cnt = sum(1 for s in rf.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
        assert len(rf.tones) == v_cnt, f"Toneless syllable after registrogenesis: {rf.serialize_tokens()}"


def test_sp1_two_contour_epenthesis_borrowing_and_fusion_vs_true_privative() -> None:
    """2-overt-contour H/L docks tone on epenthesis, borrowing, and fusion; 1-overt H/Ø keeps Ø."""
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    two_map = {"H": "⁵⁵", "L": "¹¹"}
    one_map = {"H": "⁵⁵"}

    inv_eq = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H", "L"),
        tone_realization_map=two_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
    )
    inv_priv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map=one_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.MEEUSSEN_LEFT,
    )

    # 1. _is_omnisyllabic_tone_system returns True for 2-overt-contour H/L, False for 1-overt H/Ø.
    assert _is_omnisyllabic_tone_system(inv_eq, two_map, ()) is True
    assert _is_omnisyllabic_tone_system(None, two_map, ()) is True
    assert _is_omnisyllabic_tone_system(inv_priv, one_map, ()) is False
    assert _is_omnisyllabic_tone_system(None, one_map, ()) is False

    # 2. Epenthesis (Ø > i / C _ C): docks valid tone in 2-overt H/L; leaves Ø in 1-overt H/Ø.
    ep_rule = ExecutableSoundRule(
        rule_id="R_EP_I",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="i",
        insert_side="after",
    )
    wf_eq = _mk_form(
        ("p", "a", "t", "k", "a"),
        form_id="F_EP_EQ",
        tones=((1, "H", "⁵⁵"), (4, "L", "¹¹")),
        grammar=gram,
    )
    out_eq, _, ch_eq = apply_rule_to_form(
        wf_eq, ep_rule, grammar=gram, prosody_cfg=p_cfg, tone_map=two_map, inventory=inv_eq
    )
    assert ch_eq is True
    assert len(out_eq.tones) == 3, f"Epenthetic vowel left toneless in 2-overt H/L: {out_eq.serialize_tokens()}"
    assert {t.surface_chao for t in out_eq.tones} <= {"⁵⁵", "¹¹"}

    wf_priv = _mk_form(
        ("p", "a", "t", "k", "a"),
        form_id="F_EP_PRIV",
        tones=((1, "H", "⁵⁵"),),
        grammar=gram,
    )
    out_priv, _, ch_priv = apply_rule_to_form(
        wf_priv, ep_rule, grammar=gram, prosody_cfg=p_cfg, tone_map=one_map, inventory=inv_priv
    )
    assert ch_priv is True
    assert len(out_priv.tones) == 1, f"True privative H/Ø stamped tone on epenthetic vowel: {out_priv.serialize_tokens()}"

    # 3. Borrowing: 2-overt-contour recipient assigns H/L to EVERY root syllable of atonal, Low, and H+L loans
    #    (even if a legacy caller passes recipient_tone_domain=SYLLABLE_PRIVATIVE!); 1-overt H/Ø keeps Ø!
    donor_atonal = _mk_form(("k", "a", "m", "u"), form_id="F_D_ATON", variety_id="L02", grammar=gram)
    donor_low = _mk_form(
        ("k", "a", "m", "u"),
        form_id="F_D_LOW",
        variety_id="L02",
        tones=((1, "L", "¹¹"), (3, "L", "¹¹")),
        grammar=gram,
    )
    donor_hl = _mk_form(
        ("k", "a", "m", "u"),
        form_id="F_D_HL",
        variety_id="L02",
        tones=((1, "H", "⁵⁵"), (3, "L", "¹¹")),
        grammar=gram,
    )
    base_entry_eq = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(wf_eq,),
    )
    for dom_arg in (ToneDomain.OMNISYLLABIC_CONTOUR, ToneDomain.SYLLABLE_PRIVATIVE):
        for df in (donor_atonal, donor_low, donor_hl):
            loan_entry, _, _, _ = execute_borrowing_event(
                concept_id="CONCEPT_001",
                donor_form=df,
                donor_node_id="L02",
                donor_branch_id="N00->L02",
                recipient_entry=base_entry_eq,
                recipient_variety_id="L01",
                recipient_branch_id="N00->L01",
                recipient_consonants=inv_eq.consonants,
                recipient_vowels=inv_eq.vowels,
                step_order=1,
                t_loan_ky=1.0,
                total_depth_ky=3.0,
                borrowing_config=BorrowingConfig(enabled=True),
                recipient_tone_realization_map=two_map,
                recipient_tone_targets_map={"H": ("H",), "L": ("L",)},
                recipient_tone_domain=dom_arg,
                recipient_inventory=inv_eq,
                recipient_grammar=gram,
                rng=np.random.default_rng(7102),
            )
            lf = loan_entry.citation_forms[0]
            v_cnt = sum(1 for s in lf.slots if get_feature_vector(s.symbol)["syllabic"] == "+")
            assert len(lf.tones) == v_cnt, (
                f"Loan from {df.form_id} into 2-overt H/L (dom={dom_arg}) left toneless vowel: {lf.serialize_tokens()}"
            )
            assert {t.surface_chao for t in lf.tones} <= {"⁵⁵", "¹¹"}
            if df is donor_hl:
                assert [t.surface_chao for t in lf.tones] == ["⁵⁵", "¹¹"]
            if df is donor_low:
                assert [t.surface_chao for t in lf.tones] == ["¹¹", "¹¹"]

    # True 1-overt H/Ø privative recipient: atonal & Low-only loans stay unaccented (tones == ()).
    base_entry_priv = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(wf_priv,),
    )
    for df in (donor_atonal, donor_low):
        loan_priv, _, _, _ = execute_borrowing_event(
            concept_id="CONCEPT_001",
            donor_form=df,
            donor_node_id="L02",
            donor_branch_id="N00->L02",
            recipient_entry=base_entry_priv,
            recipient_variety_id="L01",
            recipient_branch_id="N00->L01",
            recipient_consonants=inv_priv.consonants,
            recipient_vowels=inv_priv.vowels,
            step_order=1,
            t_loan_ky=1.0,
            total_depth_ky=3.0,
            borrowing_config=BorrowingConfig(enabled=True),
            recipient_tone_realization_map=one_map,
            recipient_tone_targets_map={"H": ("H",)},
            recipient_tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
            recipient_inventory=inv_priv,
            recipient_grammar=gram,
            rng=np.random.default_rng(7103),
        )
        assert loan_priv.citation_forms[0].tones == ()

    # 4. enforce_tone_domain_invariants & boundary fusion on 2-overt H/L dock declared tones on toneless syllables.
    wf_missing = _mk_form(("p", "a", "t", "i"), form_id="F_MISS", tones=((1, "H", "⁵⁵"),), grammar=gram)
    enforced = enforce_tone_domain_invariants(
        wf_missing, inv_eq, p_cfg, grammar=gram, rng=np.random.default_rng(7104)
    )
    assert len(enforced.tones) == 2
    assert {t.surface_chao for t in enforced.tones} <= {"⁵⁵", "¹¹"}

    wf_fuse = _mk_form(
        ("p", "a", "t", "a"),
        form_id="F_FUSE",
        boundaries=((1, "-"),),
        morph_splits=((0, 2, "M_ROOT", MorphRole.ROOT), (2, 4, "M_SFX", MorphRole.SUFFIX)),
        tones=((1, "H", "⁵⁵"),),
        grammar=gram,
    )
    fused, _ = fuse_word_form_boundaries(
        wf_fuse,
        new_form_id="F_FUSED",
        tone_realization_map=two_map,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,  # defensive check with 2-overt map!
        grammar=gram,
    )
    assert len(fused.tones) == 2
    assert {t.surface_chao for t in fused.tones} <= {"⁵⁵", "¹¹"}


# ============================================================================
# SP2: Zero Silent enforce_hard_pronounceability Skips & Drop 0-Hit Rules
# ============================================================================


def test_sp2_heteromorphemic_s_to_h_no_silent_skip_and_proposal_time_hard_guard() -> None:
    """Heteromorphemic s > h before -h applies regularly with zero skips; tautomorphemic hard violations reject at proposal time."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=7201)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "f", "s", "h", "ʔ", "l"),
        vowels=("a", "e", "i", "o", "u", "iː"),
    )

    r_s_to_h = ExecutableSoundRule(
        rule_id="R_S_TO_H",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("s",),
        explicit_mapping={"s": "h"},
        enforce_hard_pronounceability=True,
    )

    # Exact FAM_07 #3 paradigm cells: citation `t iː m a s` + inflected `t iː m e s - h a d / - h u / - h i`
    f_cit = _mk_form(("t", "iː", "m", "a", "s"), form_id="F_CIT", grammar=gram)
    f_had = _mk_form(
        ("t", "iː", "m", "e", "s", "h", "a", "d"),
        form_id="F_HAD",
        boundaries=((4, "-"),),
        morph_splits=((0, 5, "M_ROOT", MorphRole.ROOT), (5, 8, "M_SFX", MorphRole.SUFFIX)),
        grammar=gram,
    )
    f_hu = _mk_form(
        ("t", "iː", "m", "e", "s", "h", "u"),
        form_id="F_HU",
        boundaries=((4, "-"),),
        morph_splits=((0, 5, "M_ROOT", MorphRole.ROOT), (5, 7, "M_SFX", MorphRole.SUFFIX)),
        grammar=gram,
    )
    f_hi = _mk_form(
        ("t", "iː", "m", "a", "s", "h", "i"),
        form_id="F_HI",
        boundaries=((4, "-"),),
        morph_splits=((0, 5, "M_ROOT", MorphRole.ROOT), (5, 7, "M_SFX", MorphRole.SUFFIX)),
        grammar=gram,
    )

    # 1. ALL 4 forms apply s > h cleanly with ZERO silent skips!
    for f_in, expected in (
        (f_cit, ("t", "iː", "m", "a", "h")),
        (f_had, ("t", "iː", "m", "e", "h", "h", "a", "d")),
        (f_hu, ("t", "iː", "m", "e", "h", "h", "u")),
        (f_hi, ("t", "iː", "m", "a", "h", "h", "i")),
    ):
        f_out, _, changed = apply_rule_to_form(f_in, r_s_to_h, grammar=gram)
        assert changed is True
        assert tuple(s.symbol for s in f_out.slots) == expected

    # 2. Both candidate proposal AND areal adaptation ACCEPT s > h on heteromorphemic `s - h` forms!
    base_lex = [
        f_cit,
        _mk_form(("p", "a", "k", "u"), form_id="F_B1", concept_id="C2", grammar=gram),
        _mk_form(("b", "e", "g", "o"), form_id="F_B2", concept_id="C3", grammar=gram),
        _mk_form(("d", "u", "n", "a"), form_id="F_B3", concept_id="C4", grammar=gram),
        _mk_form(("l", "i", "ʔ", "o"), form_id="F_B4", concept_id="C5", grammar=gram),
    ]
    hist_het: dict[str, int] = {}
    ok_het, aff_het, *_ = _evaluate_candidate_homeostasis_and_info(
        r_s_to_h,
        inv,
        base_lex,
        cfg,
        gram,
        candidate_forms=[f_had, f_hu, f_hi],
        rejection_histogram=hist_het,
    )
    assert ok_het is True and aff_het >= 1, f"Heteromorphemic h-h rejected: {hist_het}"
    adapted_het = adapt_rule_for_recipient_branch(
        r_s_to_h,
        inv,
        cfg,
        new_rule_id="R_S_TO_H_AREAL",
        recipient_forms=base_lex,
        candidate_forms=[f_had, f_hu, f_hi],
    )
    assert adapted_het is not None

    # 3. Tautomorphemic double laryngeal (`s a k ʔ u` under `k > h`):
    #    - apply_rule_to_form does NOT silently skip (`s a k ʔ u -> s a h ʔ u`)
    #    - proposal / areal evaluation REJECTS `k > h` when active forms contain tautomorphemic `s a k ʔ u`!
    r_k_to_h = ExecutableSoundRule(
        rule_id="R_K_TO_H",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-"},
        target_symbols=("k",),
        explicit_mapping={"k": "h"},
        enforce_hard_pronounceability=True,
    )
    f_tauto_lar = _mk_form(("s", "a", "k", "ʔ", "u"), form_id="F_TLAR", concept_id="C6", grammar=gram)
    out_tauto, _, ch_tauto = apply_rule_to_form(f_tauto_lar, r_k_to_h, grammar=gram)
    assert ch_tauto is True and tuple(s.symbol for s in out_tauto.slots) == ("s", "a", "h", "ʔ", "u")

    hist_tauto: dict[str, int] = {}
    ok_tauto, *_ = _evaluate_candidate_homeostasis_and_info(
        r_k_to_h,
        inv,
        [*base_lex, f_tauto_lar],
        cfg,
        gram,
        rejection_histogram=hist_tauto,
    )
    assert ok_tauto is False and hist_tauto.get("hard_pronounceability_violation", 0) == 1
    assert (
        adapt_rule_for_recipient_branch(
            r_k_to_h,
            inv,
            cfg,
            new_rule_id="R_K_TO_H_AREAL",
            recipient_forms=[*base_lex, f_tauto_lar],
        )
        is None
    )

    # 4. Cross-repo ForwardRuleEngine exact parity on heteromorphemic `t iː m e s - h a d`!
    cr_repo = Path("/Users/acraev/Work/cognate-reconstruction")
    if cr_repo.exists():
        if str(cr_repo) not in sys.path:
            sys.path.insert(0, str(cr_repo))
        from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, parse_forward_rule

        eng = ForwardRuleEngine()
        dsl, _ = compile_rule_dsl_projection(r_s_to_h, inventory_segments=inv.all_segments)
        parsed = parse_forward_rule(dsl, rule_id=r_s_to_h.rule_id)
        for wf_p in (f_cit, f_had, f_hu, f_hi):
            out_sp, _, _ = apply_rule_to_form(wf_p, r_s_to_h, grammar=gram)
            fer_out = eng.apply_rule(parsed, wf_p.serialize_tokens()).output_segments
            assert out_sp.serialize_tokens() == fer_out


def test_sp2_zero_hit_rules_dropped_from_exported_bundle() -> None:
    """Exported branch_rules, events, and rule_extensions contain ZERO 0-hit rules and stay 100% synced."""
    for preset, seed in (
        (PresetName.STANDARD, 42),
        (PresetName.HIGH_CONTACT_SPRACHBUND, 77),
        (PresetName.FUSIONAL_PARADIGMATIC, 99),
    ):
        cfg = SimulationConfig.from_preset(
            preset,
            family_id=f"SYNTH_IT7_SP2_{preset.value.upper()}",
            seed=seed,
            tree=TreeConfig(num_leaves=6, root_depth_ky=3.0),
            lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
            borrowing=BorrowingConfig(enabled=True),
            noise=NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            oracle=OracleConfig(enabled=False),
        )
        bundle = simulate_family(cfg)

        sc_events = {
            (ev.branch_id, ev.rule_id): ev
            for ev in bundle.events.events
            if ev.event_kind in ("sound_change", "tonogenesis") and ev.rule_id is not None
        }
        ext_map = {(rx.branch_id, rx.rule_id): rx for rx in bundle.rule_extensions.rule_extensions}

        # Every exported rule has affected_form_count >= 1 (except pure inventory-changing tonogenesis if ever 0)
        for rt in bundle.branch_rules.rules:
            key = (rt.branch_id, rt.rule_id)
            assert key in sc_events, f"Rule {key} missing from events.json"
            assert key in ext_map, f"Rule {key} missing from rule_extensions.json"
            ev = sc_events[key]
            assert rt.step_order == ev.step_order == ext_map[key].step_order
            assert rt.affected_form_count == ev.details["affected_form_count"] == len(ev.affected_form_ids)
            if ev.event_kind == "sound_change":
                assert rt.affected_form_count > 0, (
                    f"Exported 0-hit sound rule {rt.rule_id} ({rt.dsl_projection}) on {rt.branch_id}!"
                )

        # No orphaned EVT_SC or EVT_DIFF referencing a dropped rule_id
        rule_keys = {(rt.branch_id, rt.rule_id) for rt in bundle.branch_rules.rules}
        for ev in bundle.events.events:
            if ev.rule_id is not None:
                assert (ev.branch_id, ev.rule_id) in rule_keys, (
                    f"Orphan event {ev.event_id} references dropped rule_id={ev.rule_id}"
                )
        for rx in bundle.rule_extensions.rule_extensions:
            assert (rx.branch_id, rx.rule_id) in rule_keys


# ============================================================================
# SP3: Vowel-Breaking SPLIT VVV+ Guard & Collapsed-Loan Long-Vowel Contraction
# ============================================================================


def test_sp3_split_monomorphemic_vvv_guard_and_t0_bimodal_hiatus_ban() -> None:
    """Vowel-breaking SPLIT blocks monomorphemic VVV+; t=0 sampling forbids monomorphemic VːV / VVː."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=7301)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "w", "l"),
        vowels=("a", "e", "i", "o", "u", "oː", "aː", "iː"),
    )

    r_break_o = ExecutableSoundRule(
        rule_id="R_BREAK_O_LONG",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SPLIT,
        target_predicate={"syllabic": "+", "long": "+"},
        target_symbols=("oː",),
        split_outputs=("u", "o"),
        syllable_position="any",
    )

    # 1. Monomorphemic `w oː o - k a` -> `w u o o - k a` (monomorphemic VVV!) -> BLOCKED!
    f_bad_mono = _mk_form(
        ("w", "oː", "o", "k", "a"),
        form_id="F_BAD_MONO",
        concept_id="C1",
        boundaries=((2, "-"),),
        morph_splits=((0, 3, "M_ROOT", MorphRole.ROOT), (3, 5, "M_SFX", MorphRole.SUFFIX)),
        grammar=gram,
    )
    f_good_cvc = _mk_form(("k", "oː", "t", "a"), form_id="F_GOOD_CVC", concept_id="C2", grammar=gram)
    f_good_het = _mk_form(
        ("w", "oː", "a"),
        form_id="F_GOOD_HET",
        concept_id="C3",
        boundaries=((1, "-"),),
        morph_splits=((0, 2, "M_ROOT", MorphRole.ROOT), (2, 3, "M_SFX", MorphRole.SUFFIX)),
        grammar=gram,
    )
    fillers = [
        _mk_form(("p", "a", "t", "i"), form_id="F_F1", concept_id="C4", grammar=gram),
        _mk_form(("b", "e", "d", "u"), form_id="F_F2", concept_id="C5", grammar=gram),
        _mk_form(("m", "aː", "n", "iː"), form_id="F_F3", concept_id="C6", grammar=gram),
        _mk_form(("g", "u", "s", "l", "a"), form_id="F_F4", concept_id="C7", grammar=gram),
    ]

    # Blocked when in forms OR candidate_forms!
    hist_f: dict[str, int] = {}
    ok_f, *_ = _evaluate_candidate_homeostasis_and_info(
        r_break_o, inv, [*fillers, f_good_cvc, f_bad_mono], cfg, gram, rejection_histogram=hist_f
    )
    assert ok_f is False and hist_f.get("split_creates_monomorphemic_vvv", 0) == 1

    hist_c: dict[str, int] = {}
    ok_c, *_ = _evaluate_candidate_homeostasis_and_info(
        r_break_o,
        inv,
        [*fillers, f_good_cvc],
        cfg,
        gram,
        candidate_forms=[f_bad_mono],
        rejection_histogram=hist_c,
    )
    assert ok_c is False and hist_c.get("split_creates_monomorphemic_vvv", 0) == 1

    # Also blocked by areal adaptation!
    assert (
        adapt_rule_for_recipient_branch(
            r_break_o,
            inv,
            cfg,
            new_rule_id="R_BREAK_AREAL",
            recipient_forms=[*fillers, f_good_cvc],
            candidate_forms=[f_bad_mono],
        )
        is None
    )

    # Allowed on heteromorphemic `w oː - a` (breaks to `w u o - a`, NOT monomorphemic VVV) and `k oː t a`!
    hist_ok: dict[str, int] = {}
    ok_ok, aff_ok, *_ = _evaluate_candidate_homeostasis_and_info(
        r_break_o,
        inv,
        [*fillers, f_good_cvc],
        cfg,
        gram,
        candidate_forms=[f_good_het],
        rejection_histogram=hist_ok,
    )
    assert ok_ok is True and aff_ok >= 1, f"Legitimate vowel breaking blocked: {hist_ok}"

    # 2. t=0 / coinage monomorphemic sampling never seeds bimodal same-base-quality VːV / VVː (oː o, o oː, aː a, iː i).
    priors = load_bundled_priors()
    sampler = PhonotacticSampler(
        inv.consonants,
        inv.vowels,
        phonotactic_priors=priors.phonotactic,
        grammar=gram,
    )
    rng = np.random.default_rng(7302)
    for skel in ("CVV", "CVVCV"):
        for _ in range(400):
            segs_s = sampler.sample_segments(skel, rng, grammar=gram)
            segs_f = generate_phonotactic_segments(skel, inv.consonants, inv.vowels, rng, grammar=gram)
            for segs in (segs_s, segs_f):
                for a, b in zip(segs, segs[1:]):
                    if get_feature_vector(a)["syllabic"] == "+" and get_feature_vector(b)["syllabic"] == "+":
                        assert a.replace("ː", "") != b.replace("ː", ""), (
                            f"Sampled monomorphemic same-base-quality hiatus ({a}, {b}) in {segs}"
                        )


def test_sp3_collapsed_loan_same_quality_long_vowel_seam_contraction() -> None:
    """Collapsed-loan seam hiatus contracts iː+i, i+iː, iː+iː -> iː without altering general cross-morpheme hiatus."""
    recip_v = ("a", "e", "i", "o", "u", "iː", "uː")
    recip_c = ("r", "w", "j", "ʔ", "p", "t", "k")

    for left_v, right_v, expected_v in (
        ("iː", "i", "iː"),
        ("i", "iː", "iː"),
        ("iː", "iː", "iː"),
    ):
        slots = tuple(
            SegSlot(slot_id=f"s{i}", symbol=sym, morph_id="M_LOAN", origin_etymon_id="ETY_L", is_borrowed=True)
            for i, sym in enumerate(("r", "w", "uː", "j", left_v, right_v, "ʔ"))
        )
        out_slots, _, _, notes = _repair_collapsed_loan_seam_hiatus(
            slots,
            (),
            collapsed_seam_indices={4},
            recipient_vowels=recip_v,
            recipient_consonants=recip_c,
        )
        assert tuple(s.symbol for s in out_slots) == ("r", "w", "uː", "j", expected_v, "ʔ")
        assert any(
            n.startswith(("loan_hiatus_contract:", "hiatus_elide_identical:"))
            for n in notes
        ), f"Missing contract note: {notes}"

    # Verify general cross-morpheme resolve_seam_hiatus is NOT altered for native iː - i!
    native_slots = (
        SegSlot(slot_id="ns0", symbol="j", morph_id="M_ROOT", origin_etymon_id="E0"),
        SegSlot(slot_id="ns1", symbol="iː", morph_id="M_ROOT", origin_etymon_id="E0"),
        SegSlot(slot_id="ns2", symbol="i", morph_id="M_SFX", origin_etymon_id="E1"),
        SegSlot(slot_id="ns3", symbol="ʔ", morph_id="M_SFX", origin_etymon_id="E1"),
    )
    native_bounds = (
        BoundarySlot(
            boundary_id="nb0",
            symbol="-",
            after_slot_index=1,
            left_morph_id="M_ROOT",
            right_morph_id="M_SFX",
        ),
    )
    native_morphs = (
        Morph(morph_id="M_ROOT", etymon_id="E0", role=MorphRole.ROOT),
        Morph(morph_id="M_SFX", etymon_id="E1", role=MorphRole.SUFFIX),
    )
    nat_out, _, _, _, _, nat_notes = resolve_seam_hiatus(
        native_slots,
        native_bounds,
        native_morphs,
        (),
        None,
        available_vowels=recip_v,
        available_consonants=recip_c,
    )
    assert tuple(s.symbol for s in nat_out) == ("j", "iː", "i", "ʔ")
    assert nat_notes == ()


# ============================================================================
# SP4: Three Narrow Conditioning Guards in phonology/rules.py
# ============================================================================


def test_sp4_three_narrow_conditioning_guards() -> None:
    """Verifies SP4.1 (@unstressed-only long fronting), SP4.2 (_push retroflex), and SP4.3 (_# palatal)."""
    front_v = {"syllabic": "+", "back": "-"}
    any_c = {"syllabic": "-"}
    wb_right = ({"_boundary": "#"},)

    # --- SP4.1: @unstressed-only long-vowel fronting ---
    # Blocked when @unstressed is the SOLE conditioning context and output remains +long:
    assert is_articulatory_step_plausible("aː", "æː", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("ɯː", "iː", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("uː", "yː", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("oː", "eː", syllable_pos="unstressed") is False
    # Allowed: triggered umlaut/harmony (even when @unstressed!), shortening reductions, @stressed, unconditioned:
    assert is_articulatory_step_plausible(
        "aː", "æː", right_ctx=(any_c, front_v), syllable_pos="unstressed"
    ) is True
    assert is_articulatory_step_plausible(
        "ɯː", "iː", right_ctx=front_v, syllable_pos="unstressed"
    ) is True
    assert is_articulatory_step_plausible("aː", "æ", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("ɯː", "i", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("aː", "æː", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("aː", "æː") is True

    # --- SP4.2: Martinet _push retroflex cross-articulator jump ---
    # Blocked on Martinet push-escape path ONLY:
    assert _is_valid_martinet_consonant_push_escape("n", "ŋ", "ɳ") is False
    assert _is_valid_martinet_consonant_push_escape("t", "k", "ʈ") is False
    assert _is_valid_martinet_consonant_push_escape("d", "g", "ɖ") is False
    # Allowed: Hawaiian COR <-> DOR `t > k`, same-articulator `t > ʈ`, and general retroflexion `n > ɳ`
    # (when an existing retroflex is already present in inventory per Iter-18 SP-18.1b):
    assert _is_valid_martinet_consonant_push_escape("d", "t", "k") is True
    assert _is_valid_martinet_consonant_push_escape("d", "t", "ʈ") is True
    assert is_articulatory_step_plausible("n", "ɳ", inventory_segments=("p", "t", "ʈ", "n")) is True

    # --- SP4.3: Word-final coda spontaneous consonant -> palatal ---
    # Blocked when conditioned solely on word-final _ # with zero front-vowel/glide trigger:
    for s_c, d_c in (
        ("m", "ɲ"),
        ("n", "ɲ"),
        ("l", "ʎ"),
        ("t", "c"),
        ("p", "c"),
        ("d", "ɟ"),
        ("s", "ç"),
        ("m", "mʲ"),
        ("t", "tʲ"),
    ):
        assert is_articulatory_step_plausible(s_c, d_c, syllable_pos="word_final") is False, (
            f"Expected {s_c} > {d_c} / _ # (word_final) to be blocked"
        )
        assert is_articulatory_step_plausible(s_c, d_c, right_ctx=wb_right) is False, (
            f"Expected {s_c} > {d_c} / _ # (boundary) to be blocked"
        )
    # Allowed: common word-final nasal neutralizations m > ŋ / _ #, m > n / _ #, and front-triggered m > ɲ / _ i:
    assert is_articulatory_step_plausible("m", "ŋ", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("m", "n", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("m", "ŋ", right_ctx=wb_right) is True
    assert is_articulatory_step_plausible("m", "n", right_ctx=wb_right) is True
    assert is_articulatory_step_plausible("m", "ɲ", right_ctx=front_v) is True
    assert is_articulatory_step_plausible("m", "ɲ", right_ctx=(front_v, {"_boundary": "#"})) is True
    assert is_articulatory_step_plausible("k", "c", right_ctx=(front_v, {"_boundary": "#"})) is True
    assert is_articulatory_step_plausible("t", "tʲ", right_ctx=(front_v, {"_boundary": "#"})) is True
    # Already-palatal final devoicing (ɟ > c / _ #) stays open!
    assert is_articulatory_step_plausible("ɟ", "c", syllable_pos="word_final") is True


def test_iter7_bundle_strict_warnings_and_standard_seed42_runtime(tmp_path: Path) -> None:
    """Smoke-validates exported bundles under --strict-warnings and enforces STANDARD seed=42 < 15.0s."""
    cfg_std = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    t0 = time.perf_counter()
    bundle_std = simulate_family(cfg_std)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"STANDARD seed=42 took {elapsed:.2f}s >= 15.0s budget"

    out_std = tmp_path / cfg_std.family_id
    write_bundle_to_dir(bundle_std, out_std)
    rep_std = validate_bundle(out_std)
    assert rep_std.ok and not rep_std.warnings, (
        f"STANDARD seed=42 validation failed: errors={rep_std.errors} warnings={rep_std.warnings}"
    )

    # Verify SP1 invariant and SP2 zero-hit invariant on every node/rule in bundle
    for nid, dom in bundle_std.proto_lexicons.node_tone_domains.items():
        if dom is ToneDomain.SYLLABLE_PRIVATIVE:
            tmap = bundle_std.proto_lexicons.node_tone_realizations.get(nid, {})
            overt = sum(1 for v in tmap.values() if str(v).strip())
            assert overt <= 1
    sc_rids = {
        (ev.branch_id, ev.rule_id)
        for ev in bundle_std.events.events
        if ev.event_kind == "sound_change" and ev.rule_id is not None
    }
    for rt in bundle_std.branch_rules.rules:
        if (rt.branch_id, rt.rule_id) in sc_rids:
            assert rt.affected_form_count > 0
