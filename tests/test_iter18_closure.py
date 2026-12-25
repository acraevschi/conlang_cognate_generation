"""Iteration-18 SynthPhylo Micro-Closure Tests (`SP-18.1` – `SP-18.6`, `#362` Opus-18 Consensus).

Verifies every Iter-18 invariant:
1. `SP-18.1a`: Nasal unmarked coronal fronting (`is_coronal_unmarked_fronting`: `ŋ, ɲ, ɴ, ɳ > n`)
   stress ban, source-specific vowel-quality discipline (dorsal `ŋ, ɴ` vs palatal `ɲ` vs retroflex
   `ɳ`), and dorsal-to-coronal ban before `$BACK_VOWEL`/`$LOW_VOWEL` (`rules.py:~6424`).
2. `SP-18.1b`: Spontaneous retroflex genesis guard (`SUBSTITUTE` only), unconditional `ʒ > ɻ` ban
   (keeping `ʐ > ɻ` legal), rhotic & same-manner postalveolar exemptions, RUKI left trigger on
   `s/z > ʂ/ʐ`, existing-retroflex inventory relaxation strictly excluding `d_can`, bare coda
   `n > ɳ / _ @coda` block even with retroflex inventory, and `COALESCE` exemption.
3. `SP-18.2`: Stressed-vowel position preservation in `analogical_leveling` (paired `model_sid`,
   clamped `old_span_vowels` ordinal `k`, fallback `0`, and matching post-vowel allomorph fallback).
4. `SP-18.3`: Never strip `@unstressed` from vowel apocope under `stress_system == "final"`,
   belt-and-braces guard in `_evaluate_candidate_homeostasis_and_info` & recipient adaptation, and
   non-misclassification of penultimate syncope `V C _ C V #`.
5. `SP-18.4`: Restrict `ToneRegime.SIMPLE` (`H`-only privative) Haudricourt `TONOGENESIS_CODA`
   strictly to `-ʔ` (leaving `-h/-ɦ` untouched on roots and minor/affix syllables, continuing scan
   on `ʔh` clusters, skipping channel when no live coda `-ʔ` exists, emitting `{ʔ}` DSL, and
   verifying 100% cross-repo `ForwardRuleEngine` parity).
6. `SP-18.5a`: Block stressed schwa reduction (`V(≠ə) > ə / @stressed`) while keeping `@unstressed`
   reduction, `@stressed` fortition `ə > a/e/ʌ`, and unconditioned lax `ɪ/ʊ > ə` open.
7. `SP-18.6a & SP-18.6b`: Symmetric core-only (`count >= 2`) oral-stop floor in
   `validate_post_rule_inventory_floors`; live coda & live attested tone selection in
   `apply_clade_affixation`; and additive `ProtoLexiconTruthFile.node_attested_tone_categories`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.golden import build_golden_fixture_bundle
from conlang_cognate_generation.lexicon.initializer import ConceptProfile
from conlang_cognate_generation.morphology.innovations import apply_clade_affixation
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    _replace_morph_slots_by_analogy,
)
from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    apply_coda_tonogenesis_to_form,
    chao_to_targets,
    collect_attested_tone_categories,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _evaluate_candidate_homeostasis_and_info,
    _is_word_final_vowel_apocope,
    _minimal_predicate_for_symbol,
    _rule_plausibility_and_context_multiplier,
    adapt_rule_for_recipient_branch,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    validate_post_rule_inventory_floors,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar, syllabify_word
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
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


def _mk_form(
    morph_specs: list[tuple[str, MorphRole, tuple[str, ...], bool]],
    *,
    form_id: str = "F_TEST",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    cell_id: str = "citation",
    boundaries: list[tuple[int, str]] = (),
    tones: list[tuple[int, str, str]] = (),
    lexical_stress_slot_idx: int | None = None,
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "penultimate",
) -> WordForm:
    slots: list[SegSlot] = []
    morphs: list[Morph] = []
    idx = 0
    for mid, role, syms, lex_flag in morph_specs:
        morphs.append(
            Morph(
                morph_id=mid,
                role=role,
                etymon_id=f"ETY_{mid}",
                gloss=cell_id if role is not MorphRole.ROOT else None,
                lexicalized=lex_flag,
            )
        )
        for sym in syms:
            slots.append(
                SegSlot(
                    slot_id=f"S_{form_id}_{idx}",
                    symbol=sym,
                    morph_id=mid,
                    origin_etymon_id=f"ETY_{mid}",
                )
            )
            idx += 1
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
            tone_category=cat,
            targets=chao_to_targets(chao, max_targets=3),
            surface_chao=chao,
            docked_nucleus_slot_id=slots[nuc_i].slot_id,
        )
        for ti, (nuc_i, cat, chao) in enumerate(tones)
    )
    lex_sid = (
        slots[lexical_stress_slot_idx].slot_id
        if lexical_stress_slot_idx is not None
        else None
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=tuple(slots),
        morphs=tuple(morphs),
        boundaries=b_objs,
        tones=t_objs,
        etymon_id=morphs[0].etymon_id,
        lexical_stress_slot_id=lex_sid,
    )
    return syllabify_word(
        wf,
        grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=2),
        stress_system=stress_system,  # type: ignore[arg-type]
    )


def _import_forward_rule_engine():
    """Import ``ForwardRuleEngine`` from the sibling ``cognate-reconstruction`` repo if present."""
    try:
        from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

        return ForwardRuleEngine
    except ImportError:
        repo_root = Path(__file__).resolve().parents[1]
        candidates = (
            repo_root.parent / repo_root.name.replace("conlang-cognate-generation", "cognate-reconstruction"),
            Path("/Users/acraev/Work/cognate-reconstruction"),
        )
        for cand in candidates:
            if (cand / "cognate_reconstruction").is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
                try:
                    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine

                    return ForwardRuleEngine
                except ImportError:
                    continue
    return None


# ---------------------------------------------------------------------------
# 1. SP-18.1a: Nasal unmarked coronal fronting & dorsal-to-coronal back/low ban
# ---------------------------------------------------------------------------


def test_sp18_1a_nasal_unmarked_fronting_and_dorsal_back_low_guard() -> None:
    """Enforces stress + source-specific vowel discipline on nasal fronting and dorsal>coronal/_$BACK/$LOW."""
    high_v = dict(STANDARD_NATURAL_CLASSES["HIGH_VOWEL"])
    back_v = dict(STANDARD_NATURAL_CLASSES["BACK_VOWEL"])
    low_v = dict(STANDARD_NATURAL_CLASSES["LOW_VOWEL"])
    front_v = dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"])
    round_v = dict(STANDARD_NATURAL_CLASSES["ROUND_VOWEL"])
    any_v = dict(STANDARD_NATURAL_CLASSES["VOWEL"])
    cor_c = {"syllabic": "-", "sonorant": "-", "coronal": "+"}

    # (i) Prosodic stress never drives unmarked coronal nasal fronting.
    for src_n in ("ŋ", "ɲ", "ɴ", "ɳ"):
        assert is_articulatory_step_plausible(src_n, "n", syllable_pos="stressed") is False
        assert is_articulatory_step_plausible(src_n, "n", syllable_pos="unstressed") is False
        assert is_articulatory_step_plausible(src_n, "n", stress_cond="stressed") is False

    # (ii) Dorsal sources (ŋ, ɴ): reject non-front vowel quality triggers (left OR right).
    for src_d in ("ŋ", "ɴ"):
        assert is_articulatory_step_plausible(src_d, "n", left_ctx=high_v) is False
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=high_v) is False
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=back_v) is False
        assert is_articulatory_step_plausible(src_d, "n", left_ctx=back_v) is False
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=low_v) is False
        assert is_articulatory_step_plausible(src_d, "n", left_ctx=round_v) is False
        # Allowed environments for dorsal -> n:
        assert is_articulatory_step_plausible(src_d, "n") is True
        assert is_articulatory_step_plausible(src_d, "n", syllable_pos="word_initial") is True
        assert is_articulatory_step_plausible(src_d, "n", syllable_pos="word_final") is True
        assert is_articulatory_step_plausible(src_d, "n", syllable_pos="coda") is True
        assert is_articulatory_step_plausible(src_d, "n", syllable_pos="onset") is True
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=any_v) is True
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=front_v) is True
        assert is_articulatory_step_plausible(src_d, "n", left_ctx=front_v) is True
        assert is_articulatory_step_plausible(src_d, "n", right_ctx=cor_c) is True

    # (ii) Palatal ɲ > n: Slavic-type depalatalization legal next to back/unspecified vowels,
    #      blocked next to explicit front vowels on EITHER left or right!
    assert is_articulatory_step_plausible("ɲ", "n") is True
    assert is_articulatory_step_plausible("ɲ", "n", right_ctx=back_v) is True
    assert is_articulatory_step_plausible("ɲ", "n", left_ctx=back_v) is True
    assert is_articulatory_step_plausible("ɲ", "n", right_ctx=any_v) is True
    assert is_articulatory_step_plausible("ɲ", "n", left_ctx=any_v) is True
    assert is_articulatory_step_plausible("ɲ", "n", right_ctx=front_v) is False
    assert is_articulatory_step_plausible("ɲ", "n", left_ctx=front_v) is False

    # (ii) ɳ > n untouched by vowel-quality rule.
    assert is_articulatory_step_plausible("ɳ", "n", right_ctx=back_v) is True
    assert is_articulatory_step_plausible("ɳ", "n", left_ctx=high_v) is True

    # Rule-level checks: {ŋ, ɲ} > n / $HIGH_VOWEL _ and dorsal > coronal / _ $BACK/$LOW blocked,
    # while velarized coronal tˠ/lˠ > t/l / _ $BACK_VOWEL stay legal.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "ɲ", "ŋ", "s", "x", "l", "tˠ", "lˠ"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_ng_nj_high = ExecutableSoundRule(
        rule_id="R_NG_NJ_HIGH",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "nasal": "+"},
        target_symbols=("ŋ", "ɲ"),
        explicit_mapping={"ŋ": "n", "ɲ": "n"},
        left_context_predicate=high_v,
    )
    assert _rule_plausibility_and_context_multiplier(r_ng_nj_high, inv) == 0.0

    for src_c, dst_c, r_ctx in (
        ("k", "t", back_v),
        ("g", "d", low_v),
        ("ŋ", "n", back_v),
        ("x", "s", back_v),
    ):
        r_bad = ExecutableSoundRule(
            rule_id=f"R_{src_c}_{dst_c}",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=_minimal_predicate_for_symbol(src_c),
            target_symbols=(src_c,),
            explicit_mapping={src_c: dst_c},
            right_context_predicate=r_ctx,
        )
        assert _rule_plausibility_and_context_multiplier(r_bad, inv) == 0.0

    for src_vel, dst_plain in (("tˠ", "t"), ("lˠ", "l")):
        r_vel = ExecutableSoundRule(
            rule_id=f"R_{src_vel}_{dst_plain}",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+"},
            target_symbols=(src_vel,),
            explicit_mapping={src_vel: dst_plain},
            right_context_predicate=back_v,
        )
        assert _rule_plausibility_and_context_multiplier(r_vel, inv) > 0.0


# ---------------------------------------------------------------------------
# 2. SP-18.1b: Spontaneous retroflex genesis guard (`SUBSTITUTE` only)
# ---------------------------------------------------------------------------


def test_sp18_1b_spontaneous_retroflex_genesis_guard() -> None:
    """Blocks spontaneous retroflex synthesis & ʒ>ɻ while keeping rhotic, postalveolar, RUKI, COALESCE, and existing-retroflex shifts."""
    inv_no_retro = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "z", "l", "r", "ʃ", "ʒ")
    inv_with_retro = (*inv_no_retro, "ʈ", "ɖ")
    r_pred = _minimal_predicate_for_symbol("r")
    retro_pred = {"syllabic": "-", "coronal": "+", "anterior": "-", "distributed": "-"}
    high_v = dict(STANDARD_NATURAL_CLASSES["HIGH_VOWEL"])
    dorsal_c = dict(STANDARD_NATURAL_CLASSES["DORSAL"])
    low_v = dict(STANDARD_NATURAL_CLASSES["LOW_VOWEL"])

    # Unconditional 2-step ʒ > ɻ ban (even V_V and even with retroflex inventory), while ʐ > ɻ / V_V stays legal.
    assert is_articulatory_step_plausible(
        "ʒ", "ɻ", syllable_pos="intervocalic", inventory_segments=inv_with_retro
    ) is False
    assert is_articulatory_step_plausible(
        "ʒ", "ɻ", left_ctx=r_pred, inventory_segments=inv_with_retro
    ) is False
    assert is_articulatory_step_plausible(
        "ʐ", "ɻ", syllable_pos="intervocalic", inventory_segments=inv_no_retro
    ) is True

    # Exempt rhotic -> retroflex rhotic (no retroflex needed in inventory).
    assert is_articulatory_step_plausible("r", "ɻ", inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("ɾ", "ɽ", inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("ɹ", "ɻ", inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible(
        "r̥", "ɻ", syllable_pos="intervocalic", inventory_segments=inv_no_retro
    ) is True

    # Exempt same-manner postalveolar -> retroflex (no retroflex needed in inventory).
    for src_p, dst_p in (("ʃ", "ʂ"), ("ʒ", "ʐ"), ("tʃ", "tʂ"), ("tʃʰ", "tʂʰ"), ("dʒ", "dʐ")):
        assert is_articulatory_step_plausible(src_p, dst_p, inventory_segments=inv_no_retro) is True

    # Blocked without trigger or other retroflex in inventory (including when inv | {d_can} passes d_can itself!).
    for src_c, dst_c, extra in (
        ("n", "ɳ", {}),
        ("t", "ʈ", {}),
        ("d", "ɖ", {}),
        ("d", "ɽ", {"syllable_pos": "intervocalic"}),
        ("l", "ɭ", {}),
        ("s", "ʂ", {}),
        ("z", "ʐ", {}),
    ):
        assert is_articulatory_step_plausible(
            src_c, dst_c, inventory_segments=inv_no_retro, **extra
        ) is False
        # Strictly exclude d_can itself when checking inventory_segments!
        assert is_articulatory_step_plausible(
            src_c, dst_c, inventory_segments=(*inv_no_retro, dst_c), **extra
        ) is False

    # (a) Adjacent rhotic / retroflex trigger unlocks non-retroflex -> retroflex even without retroflex inventory.
    assert is_articulatory_step_plausible("t", "ʈ", left_ctx=r_pred, inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("n", "ɳ", left_ctx=r_pred, inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("l", "ɭ", right_ctx=r_pred, inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("n", "ɳ", right_ctx=retro_pred, inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible(
        "n", "ɳ", left_ctx=r_pred, syllable_pos="coda", inventory_segments=inv_no_retro
    ) is True

    # (a) RUKI left triggers (high V, rhotic, dorsal) unlock s/z > ʂ/ʐ only.
    for ruki_l in (high_v, r_pred, dorsal_c):
        assert is_articulatory_step_plausible("s", "ʂ", left_ctx=ruki_l, inventory_segments=inv_no_retro) is True
        assert is_articulatory_step_plausible("z", "ʐ", left_ctx=ruki_l, inventory_segments=inv_no_retro) is True
    assert is_articulatory_step_plausible("s", "ʂ", left_ctx=low_v, inventory_segments=inv_no_retro) is False
    assert is_articulatory_step_plausible("t", "ʈ", left_ctx=high_v, inventory_segments=inv_no_retro) is False

    # (b) Existing retroflex in inventory (excluding d_can) unlocks retroflex shifts, EXCEPT bare n > ɳ / _ @coda.
    assert is_articulatory_step_plausible("n", "ɳ", inventory_segments=inv_with_retro) is True
    assert is_articulatory_step_plausible(
        "d", "ɽ", syllable_pos="intervocalic", inventory_segments=inv_with_retro
    ) is True
    assert is_articulatory_step_plausible("l", "ɭ", inventory_segments=inv_with_retro) is True
    assert is_articulatory_step_plausible("s", "ʂ", inventory_segments=inv_with_retro) is True
    assert is_articulatory_step_plausible(
        "n", "ɳ", syllable_pos="coda", inventory_segments=inv_with_retro
    ) is False
    assert is_articulatory_step_plausible(
        "n", "ɳ", syllable_pos="word_final", inventory_segments=inv_with_retro
    ) is False

    # Indic ɖ > ɽ / V_V (source already retroflex) and COALESCE r + t > ʈ stay legal even without retroflex inventory.
    assert is_articulatory_step_plausible(
        "ɖ", "ɽ", syllable_pos="intervocalic", inventory_segments=inv_no_retro
    ) is True
    assert is_articulatory_step_plausible(
        "t", "ʈ", operation=RuleOperation.COALESCE, inventory_segments=inv_no_retro
    ) is True


# ---------------------------------------------------------------------------
# 3. SP-18.2: Preserve stressed-vowel position in analogical_leveling
# ---------------------------------------------------------------------------


def test_sp18_2_analogical_leveling_preserves_stressed_vowel_position() -> None:
    """Preserves lexical stress slot via (a) model pair, (b) old_span_vowels ordinal, (c) fallback 0, and allomorph fallback."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    # (a) Model form carries stress on its 2nd stem vowel (`b a r ˈe`) -> leveled target gets stress on 2nd vowel `e`.
    target_a = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("b", "a", "l", "e"), False),
            ("M_suf", MorphRole.SUFFIX, ("t", "a"), False),
        ],
        boundaries=[(3, "-")],
        lexical_stress_slot_idx=3,  # `e`
        form_id="F_TGT_A",
        grammar=gram,
        stress_system="lexical",
    )
    model_a = _mk_form(
        [("M_mroot", MorphRole.ROOT, ("b", "a", "r", "e"), False)],
        lexical_stress_slot_idx=3,  # `e`
        form_id="F_MOD_A",
        grammar=gram,
        stress_system="lexical",
    )
    res_a = _replace_morph_slots_by_analogy(
        target_a,
        "M_root",
        model_a.slots,
        new_form_id="F_OUT_A",
        model_form=model_a,
        grammar=gram,
    )
    assert res_a is not None
    out_a, _, _ = res_a
    stressed_slot_a = next(s for s in out_a.slots if s.slot_id == out_a.lexical_stress_slot_id)
    assert stressed_slot_a.symbol == "e"
    assert out_a.slots.index(stressed_slot_a) == 3

    # (b) Model has no stem lexical_stress_slot_id -> preserve target's ordinal k=1 (`e`) in old_span_vowels!
    model_b = _mk_form(
        [("M_mroot", MorphRole.ROOT, ("b", "a", "r", "o"), False)],
        lexical_stress_slot_idx=None,
        form_id="F_MOD_B",
        grammar=gram,
        stress_system="lexical",
    ).model_copy(update={"lexical_stress_slot_id": None})
    res_b = _replace_morph_slots_by_analogy(
        target_a,
        "M_root",
        model_b.slots,
        new_form_id="F_OUT_B",
        model_form=model_b,
        grammar=gram,
    )
    assert res_b is not None
    out_b, _, _ = res_b
    stressed_slot_b = next(s for s in out_b.slots if s.slot_id == out_b.lexical_stress_slot_id)
    assert stressed_slot_b.symbol == "o"
    assert out_b.slots.index(stressed_slot_b) == 3

    # (b) Clamping when target ordinal k exceeds new_span_vowels length (k=2 clamped to index 1).
    target_clamp = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("p", "a", "t", "i", "k", "u"), False),
            ("M_suf", MorphRole.SUFFIX, ("n", "a"), False),
        ],
        boundaries=[(5, "-")],
        lexical_stress_slot_idx=5,  # 3rd vowel `u` (k=2)
        form_id="F_TGT_CLAMP",
        grammar=gram,
        stress_system="lexical",
    )
    res_clamp = _replace_morph_slots_by_analogy(
        target_clamp,
        "M_root",
        model_b.slots,  # 2 vowels `a`, `o`
        new_form_id="F_OUT_CLAMP",
        model_form=model_b,
        grammar=gram,
    )
    assert res_clamp is not None
    out_clamp, _, _ = res_clamp
    stressed_clamp = next(s for s in out_clamp.slots if s.slot_id == out_clamp.lexical_stress_slot_id)
    assert stressed_clamp.symbol == "o"  # clamped to last vowel of new span (index 1)

    # Post-vowel allomorph fallback (~L3751): target has stressed suffix `-ˈi m`, leveling copies
    # vowel-final model `b a r ˈe` triggering vowelless post-vowel allomorph `-m` -> stress lands
    # on model's paired 2nd vowel `e`, NOT stem vowel 0 (`a`)!
    cell_spec = ParadigmAffixSpec(
        cell_id="1SG",
        role=MorphRole.SUFFIX,
        segments=("i", "m"),
        post_vowel_segments=("m",),
        etymon_id="ETY_M_aff",
    )
    target_allo = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("b", "a", "l", "e", "t"), False),
            ("M_aff", MorphRole.SUFFIX, ("i", "m"), False),
        ],
        cell_id="1SG",
        boundaries=[(4, "-")],
        lexical_stress_slot_idx=5,  # suffix vowel `i`
        form_id="F_TGT_ALLO",
        grammar=gram,
        stress_system="lexical",
    )
    res_allo = _replace_morph_slots_by_analogy(
        target_allo,
        "M_root",
        model_a.slots,  # vowel-final `b a r ˈe`
        new_form_id="F_OUT_ALLO",
        model_form=model_a,
        cell_spec=cell_spec,
        grammar=gram,
    )
    assert res_allo is not None
    out_allo, _, _ = res_allo
    assert tuple(s.symbol for s in out_allo.slots) == ("b", "a", "r", "e", "m")
    stressed_allo = next(s for s in out_allo.slots if s.slot_id == out_allo.lexical_stress_slot_id)
    assert stressed_allo.symbol == "e"
    assert out_allo.slots.index(stressed_allo) == 3


# ---------------------------------------------------------------------------
# 4. SP-18.3: Never strip @unstressed from vowel apocope under final stress
# ---------------------------------------------------------------------------


def test_sp18_3_final_stress_apocope_preserves_unstressed_and_rejects_unguarded() -> None:
    """Apocope candidates keep @unstressed under stress_system=='final' and unguarded apocope is rejected."""
    priors = load_bundled_priors()
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    base_cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=1803)
    cfg_final = base_cfg.model_copy(
        update={"prosody_tone": ProsodyToneConfig(stress_system="final")}
    )
    cfg_init = base_cfg.model_copy(
        update={"prosody_tone": ProsodyToneConfig(stress_system="initial")}
    )
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )
    forms_final = [
        _mk_form([("M", MorphRole.ROOT, w, False)], form_id=f"FF_{i}", grammar=gram, stress_system="final")
        for i, w in enumerate(
            [("p", "a", "t", "a"), ("k", "i", "n", "u"), ("b", "o", "l", "e"), ("m", "a", "r", "i")]
        )
    ]

    # 1. Candidate generation under stress_system="final" never emits word-final vowel apocope without "unstressed".
    cands = _build_candidates_for_family(
        RuleFamily.DELETION_EPENTHESIS,
        inv,
        forms_final,
        cfg_final,
        priors,
        np.random.default_rng(42),
        "R_BFIN",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=4.0,
        de_submechanism="delete",
        grammar=gram,
    )
    apocope_cands = [r for r, _ in cands if _is_word_final_vowel_apocope(r)]
    assert apocope_cands, "Expected at least one apocope candidate to be generated"
    assert all(r.syllable_position == "unstressed" for r in apocope_cands)

    # 2. Belt-and-braces guard in _evaluate_candidate_homeostasis_and_info rejects unguarded apocope under final stress.
    unguarded_apocope = ExecutableSoundRule(
        rule_id="R_APOC_BAD",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"_boundary": "#"},),
        syllable_position="word_final",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    hist_fin: dict[str, int] = {}
    ok_fin, _, _, _, info_fin = _evaluate_candidate_homeostasis_and_info(
        unguarded_apocope,
        inv,
        forms_final,
        cfg_final,
        gram,
        rejection_histogram=hist_fin,
    )
    assert ok_fin is False
    assert info_fin == 0.0
    assert hist_fin.get("final_stress_apocope_requires_unstressed", 0) == 1

    # Guarded @unstressed apocope passes the final-stress guard (0 affected on final-stressed roots, not rejected by guard).
    guarded_apocope = ExecutableSoundRule(
        rule_id="R_APOC_OK",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"_boundary": "#"},),
        syllable_position="unstressed",
        min_domain_slots_after=1,
        min_domain_syllables_before=1,
    )
    hist_ok: dict[str, int] = {}
    ok_g, aff_g, _, _, _ = _evaluate_candidate_homeostasis_and_info(
        guarded_apocope,
        inv,
        forms_final,
        cfg_final,
        gram,
        rejection_histogram=hist_ok,
    )
    assert "final_stress_apocope_requires_unstressed" not in hist_ok
    assert ok_g is True and aff_g == 0

    # Penultimate syncope (V C _ C V #) is NOT misclassified as word-final apocope!
    penult_syncope = ExecutableSoundRule(
        rule_id="R_PENULT_SYNC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"syllabic": "-"}, {"syllabic": "+"}, {"_boundary": "#"}),
        syllable_position="any",
    )
    assert _is_word_final_vowel_apocope(penult_syncope) is False

    # 3. Recipient adaptation under recipient stress_system="final" rejects donor unguarded apocope,
    #    while recipient stress_system="initial" can adapt it.
    adapted_fin = adapt_rule_for_recipient_branch(
        unguarded_apocope,
        inv,
        cfg_final,
        new_rule_id="R_AREAL_FIN",
        recipient_forms=forms_final,
        syllable_grammar=gram,
    )
    assert adapted_fin is None

    forms_init = [
        _mk_form([("M", MorphRole.ROOT, w, False)], form_id=f"FI_{i}", grammar=gram, stress_system="initial")
        for i, w in enumerate(
            [
                ("p", "a", "t", "a"),
                ("p", "a", "k", "u"),
                ("t", "i", "n", "u"),
                ("t", "i", "m", "a"),
                ("k", "o", "l", "e"),
                ("k", "o", "r", "i"),
                ("b", "e", "d", "a"),
                ("b", "e", "g", "o"),
                ("d", "u", "s", "a"),
                ("d", "u", "l", "e"),
                ("g", "a", "m", "i"),
                ("g", "a", "n", "o"),
                ("m", "a", "r", "i"),
                ("n", "i", "s", "u"),
            ]
        )
    ]
    adapted_init = adapt_rule_for_recipient_branch(
        unguarded_apocope,
        inv,
        cfg_init,
        new_rule_id="R_AREAL_INIT",
        recipient_forms=forms_init,
        syllable_grammar=gram,
    )
    assert adapted_init is not None


# ---------------------------------------------------------------------------
# 5. SP-18.4: ToneRegime.SIMPLE coda tonogenesis strictly -ʔ & ForwardRuleEngine parity
# ---------------------------------------------------------------------------


def test_sp18_4_simple_coda_tonogenesis_glottal_only_and_forward_engine_parity() -> None:
    """SIMPLE coda tonogenesis triggers strictly on -ʔ, leaves -h/-ɦ intact, and matches ForwardRuleEngine 1-to-1."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    pcfg = ProsodyToneConfig(
        stress_system="penultimate",
        max_targets_per_tbu=2,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
    )
    simple_tmap = {"H": "⁵⁵"}
    simple_inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ʔ", "h", "ɦ"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map=simple_tmap,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
    )

    # 1. Root `-h` and `-ɦ` codas are untouched under ToneRegime.SIMPLE (no deletion, no H tone).
    for lar_i, lar in enumerate(("h", "ɦ")):
        wf_h = _mk_form([("M", MorphRole.ROOT, ("p", "a", lar), False)], form_id=f"F_LAR_{lar_i}", grammar=gram)
        out_h, _, ch_h = apply_coda_tonogenesis_to_form(
            wf_h,
            tone_map=simple_tmap,
            prosody_cfg=pcfg,
            grammar=gram,
            target_regime=ToneRegime.SIMPLE,
            inventory=simple_inv,
        )
        assert ch_h is False
        assert out_h.serialize_tokens() == ("p", "a", lar)
        assert out_h.tones == ()

    # 2. Root `-ʔ` deletes `ʔ` and docks `H` (`⁵⁵`).
    wf_g = _mk_form([("M", MorphRole.ROOT, ("p", "a", "ʔ"), False)], form_id="F_GLOT", grammar=gram)
    out_g, _, ch_g = apply_coda_tonogenesis_to_form(
        wf_g,
        tone_map=simple_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.SIMPLE,
        inventory=simple_inv,
    )
    assert ch_g is True
    assert out_g.serialize_tokens() == ("p", "a", "⁵⁵")
    assert len(out_g.tones) == 1 and out_g.tones[0].tone_category == "H"

    # 3. Cluster coda `ʔh`: skips `h` via `continue`, matches `ʔ`, deletes `ʔ` leaving `h`, docks `⁵⁵`!
    wf_gh = _mk_form([("M", MorphRole.ROOT, ("p", "a", "ʔ", "h"), False)], form_id="F_GH", grammar=gram)
    out_gh, _, ch_gh = apply_coda_tonogenesis_to_form(
        wf_gh,
        tone_map=simple_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.SIMPLE,
        inventory=simple_inv,
    )
    assert ch_gh is True
    assert out_gh.serialize_tokens() == ("p", "a", "h", "⁵⁵")

    # 4. Overt affix `-h` stays undeleted; overt affix `-ʔ` deletes `ʔ` without docking tone!
    wf_aff_h = _mk_form(
        [
            ("M_r", MorphRole.ROOT, ("p", "a", "t", "a"), False),
            ("M_s", MorphRole.SUFFIX, ("k", "a", "h"), False),
        ],
        boundaries=[(3, "-")],
        form_id="F_AFF_H",
        grammar=gram,
    )
    out_aff_h, _, ch_aff_h = apply_coda_tonogenesis_to_form(
        wf_aff_h,
        tone_map=simple_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.SIMPLE,
        inventory=simple_inv,
    )
    assert ch_aff_h is False
    assert out_aff_h.serialize_tokens() == ("p", "a", "t", "a", "-", "k", "a", "h")

    wf_aff_g = _mk_form(
        [
            ("M_r", MorphRole.ROOT, ("p", "a", "t", "a"), False),
            ("M_s", MorphRole.SUFFIX, ("k", "a", "ʔ"), False),
        ],
        boundaries=[(3, "-")],
        form_id="F_AFF_G",
        grammar=gram,
    )
    out_aff_g, _, ch_aff_g = apply_coda_tonogenesis_to_form(
        wf_aff_g,
        tone_map=simple_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.SIMPLE,
        inventory=simple_inv,
    )
    assert ch_aff_g is True
    assert out_aff_g.serialize_tokens() == ("p", "a", "t", "a", "-", "k", "a")
    assert out_aff_g.tones == ()

    # 5. COMPLEX coda tonogenesis still converts `-h` -> Category C and deletes `-h`.
    complex_tmap = {"A": "³³", "B": "⁵⁵", "C": "²¹", "D": "⁴⁴"}
    wf_h_cx = _mk_form([("M", MorphRole.ROOT, ("p", "a", "h"), False)], form_id="F_HCX", grammar=gram)
    out_h_cx, _, ch_h_cx = apply_coda_tonogenesis_to_form(
        wf_h_cx,
        tone_map=complex_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
    )
    assert ch_h_cx is True
    assert out_h_cx.serialize_tokens() == ("p", "a", "²¹")

    # 6. DSL projection with target_symbols=("ʔ",) emits `{ʔ}` & matches ForwardRuleEngine 1-to-1!
    simple_rule = ExecutableSoundRule(
        rule_id="R_SIMPLE_TONO",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        target_symbols=("ʔ",),
        syllable_position="coda",
    )
    dsl, _ = compile_rule_dsl_projection(
        simple_rule,
        inventory_segments=simple_inv.all_segments,
        syllable_grammar=gram,
        tone_map=simple_tmap,
        affix_tone_policy=AffixTonePolicy.TONELESS,
    )
    assert dsl == "TONOGENESIS_CODA: {ʔ} > Ø / _ @coda & TONE:=⁵⁵ & AFFIX_TONE:=toneless"

    ForwardRuleEngine = _import_forward_rule_engine()
    if ForwardRuleEngine is not None:
        eng = ForwardRuleEngine()
        parsed = eng.parse(dsl, rule_id="R_SIMPLE_TONO")
        for form_in, expected_out in (
            (wf_g, out_g),
            (wf_gh, out_gh),
            (wf_aff_h, out_aff_h),
            (wf_aff_g, out_aff_g),
            (
                _mk_form([("M", MorphRole.ROOT, ("p", "a", "h"), False)], form_id="F_PH", grammar=gram),
                _mk_form([("M", MorphRole.ROOT, ("p", "a", "h"), False)], form_id="F_PH", grammar=gram),
            ),
            (
                _mk_form([("M", MorphRole.ROOT, ("p", "a", "ɦ"), False)], form_id="F_PHV", grammar=gram),
                _mk_form([("M", MorphRole.ROOT, ("p", "a", "ɦ"), False)], form_id="F_PHV", grammar=gram),
            ),
        ):
            step = eng.apply_rule(parsed, form_in.serialize_tokens())
            assert step.output_segments == expected_out.serialize_tokens(), (
                f"ForwardRuleEngine mismatch on {form_in.serialize_tokens()}: "
                f"{step.output_segments} != {expected_out.serialize_tokens()}"
            )

    # 7. End-to-end simulator check: seed=14202 N04->N05 has weight_sensitive stress + h-only coda (no ʔ),
    #    so SP-18.4 skips SIMPLE coda_tonogenesis (no bogus {h}>Ø & TONE:=⁵⁵ rule emitted, no forced COMPLEX).
    base14 = SimulationConfig.from_preset(PresetName.OPEN, family_id="SYNTH_IT18_14202", seed=14202)
    cfg14 = base14.model_copy(
        update={
            "tree": base14.tree.model_copy(update={"num_leaves": 8}),
            "lexicon": base14.lexicon.model_copy(update={"num_core_concepts": 80}),
        }
    )
    b14 = simulate_family(cfg14)
    assert "ʔ" not in b14.proto_lexicons.node_inventories.get("N04", ())
    assert "h" in b14.proto_lexicons.node_inventories.get("N04", ())
    assert b14.proto_lexicons.node_tone_regimes.get("N05") is ToneRegime.ATONAL
    assert not any(
        r.branch_id == "N04->N05" and r.dsl_projection.startswith("TONOGENESIS_CODA:")
        for r in b14.branch_rules.rules
    )


# ---------------------------------------------------------------------------
# 6. SP-18.5a: Block stressed schwa reduction
# ---------------------------------------------------------------------------


def test_sp18_5a_block_stressed_schwa_reduction() -> None:
    """Blocks V(≠ə) > ə / @stressed while preserving @unstressed reduction, @stressed fortition, and unconditioned lax reduction."""
    assert is_articulatory_step_plausible("a", "ə", syllable_pos="stressed") is False
    assert is_articulatory_step_plausible("e", "ə", syllable_pos="stressed") is False
    assert is_articulatory_step_plausible("o", "ə", syllable_pos="stressed") is False
    assert is_articulatory_step_plausible("ɪ", "ə", stress_cond="stressed") is False
    assert is_articulatory_step_plausible("ʊ", "ə", syllable_pos="stressed") is False

    # Legal directions stay open:
    assert is_articulatory_step_plausible("a", "ə", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("e", "ə", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("ə", "a", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("ə", "e", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("ə", "ʌ", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("ɪ", "ə") is True
    assert is_articulatory_step_plausible("ʊ", "ə") is True


# ---------------------------------------------------------------------------
# 7. SP-18.6a: Symmetric core-only (count >= 2) oral-stop floor
# ---------------------------------------------------------------------------


def test_sp18_6a_symmetric_core_oral_stop_floor() -> None:
    """1-token marginal oral stops cannot mask loss of core oral stops; symmetric pre/post filter prevents over-blocking."""
    pre_segs = {"p", "t", "k", "f", "s", "x", "m", "n", "l", "a", "e", "i", "o", "u"}
    post_segs = {"p", "t", "f", "s", "x", "m", "n", "l", "a", "e", "i", "o", "u"}
    pre_counts_core = {s: 10 for s in pre_segs}
    # Only 1-token marginal diffusion/loan relics survive for `p` and `t`.
    post_counts_relics = {s: (1 if s in ("p", "t") else 10) for s in post_segs}

    # Both count maps present -> core-filtered post has 0 oral stops while core-filtered pre has 3 -> REJECT!
    ok_relic, reason_relic = validate_post_rule_inventory_floors(
        post_segs,
        pre_segs,
        post_counts=post_counts_relics,
        pre_counts=pre_counts_core,
    )
    assert ok_relic is False
    assert reason_relic == "oral_stop_place_floor"

    # Symmetric grandfathering: pre ALREADY had only 1 core stop (`t: 10`, marginal `p: 1`) and rule preserves `t: 10`.
    pre_counts_1stop = {**{s: 10 for s in post_segs}, "p": 1}
    post_counts_1stop = {**{s: 10 for s in post_segs}, "p": 1}
    ok_gf, reason_gf = validate_post_rule_inventory_floors(
        post_segs,
        post_segs,
        post_counts=post_counts_1stop,
        pre_counts=pre_counts_1stop,
    )
    assert ok_gf is True, f"Symmetric grandfather check must not over-block: {reason_gf}"

    # Healthy post with >= 2 core oral stops across >= 2 places passes.
    post_counts_ok = {**{s: 10 for s in post_segs}, "p": 3, "t": 4}
    ok_healthy, _ = validate_post_rule_inventory_floors(
        post_segs,
        pre_segs,
        post_counts=post_counts_ok,
        pre_counts=pre_counts_core,
    )
    assert ok_healthy is True

    # When either post_counts or pre_counts is None, keep unfiltered behavior.
    ok_unfilt, _ = validate_post_rule_inventory_floors(
        post_segs,
        pre_segs,
        post_counts=post_counts_relics,
        pre_counts=None,
    )
    assert ok_unfilt is True


# ---------------------------------------------------------------------------
# 8. SP-18.6b: Live coda & attested tone selection in clade_affixation + sidecar export
# ---------------------------------------------------------------------------


def test_sp18_6b_clade_affix_live_coda_and_attested_tone_selection() -> None:
    """Clade affixation draws codas from live codas only and tones from live attested categories only."""
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    tmap = {"A1": "⁵⁵", "B1": "³⁵", "C1": "²¹", "D1": "⁴⁴", "D2": "²²"}
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A1", "B1", "C1", "D1", "D2"),
        tone_realization_map=tmap,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "A1", "D2": "B1"},
    )
    # Lexicon has ONLY nasal codas `n, ŋ` (stop codas `-p/-t/-k` are extinct!) and ONLY `A1, B1` attested
    # (`C1, D1, D2` are latent with 0 live tokens).
    words_nasal_only = [
        (("p", "a", "n"), "A1", "⁵⁵"),
        (("t", "i", "ŋ"), "B1", "³⁵"),
        (("k", "o"), "A1", "⁵⁵"),
        (("m", "u", "n"), "B1", "³⁵"),
    ]
    lexemes: dict[str, LexemeEntry] = {}
    profiles: dict[str, ConceptProfile] = {}
    for i, (syms, cat, chao) in enumerate(words_nasal_only):
        cid = f"C_{i:03d}"
        wf = _mk_form(
            [("M", MorphRole.ROOT, syms, False)],
            form_id=f"F_{cid}",
            concept_id=cid,
            tones=[(1, cat, chao)],
            grammar=gram,
        )
        lexemes[cid] = LexemeEntry(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            citation_forms=(wf,),
        )
        profiles[cid] = ConceptProfile(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            semantic_cluster_id=1,
            stability_gamma=1.0,
            borrowability_b=0.2,
        )
    # Donor lexicon containing an archaic `-k` coda to test donor grammaticalization trimming!
    donor_wf = _mk_form(
        [("M_d", MorphRole.ROOT, ("p", "a", "k"), False)],
        form_id="F_DONOR_K",
        concept_id="DONOR_01",
        tones=[(1, "D1", "⁴⁴")],
        grammar=gram,
    )
    donor_lexemes = {
        "DONOR_01": LexemeEntry(
            concept_id="DONOR_01",
            pos=PartOfSpeech.FUNCTION,
            citation_forms=(donor_wf,),
        )
    }

    assert collect_attested_tone_categories(lexemes, tmap) == ("A1", "B1")

    for seed in range(30):
        res = apply_clade_affixation(
            lexemes,
            profiles,
            inv.consonants,
            inv.vowels,
            branch_id="B_TEST",
            step_order=seed,
            time_from_root_ky=0.5,
            rng=np.random.default_rng(1000 + seed),
            tone_realization_map=tmap,
            inventory=inv,
            length_modulation=False,
            grammaticalization_probability=0.5,
            donor_lexemes=donor_lexemes,
            grammar=gram,
            is_isolating=True,
        )
        assert res.events
        det = res.events[0].details
        aff_segs = tuple(str(det["affix_segments"]).split())
        aff_tcat = det.get("affix_tone_category")
        if aff_segs[-1] in inv.consonants:
            assert aff_segs[-1] in {"n", "ŋ"}, f"Extinct coda resurrected: {aff_segs}"
        assert aff_tcat in {"A1", "B1"}, f"Latent unattested tone selected: {aff_tcat}"

    # When NO live codas exist (all open CV words), coined affixes must ALWAYS be open!
    open_lexemes: dict[str, LexemeEntry] = {}
    for i, syms in enumerate((("p", "a"), ("t", "i"), ("k", "o"), ("m", "u"))):
        cid = f"C_{i:03d}"
        wf = _mk_form(
            [("M", MorphRole.ROOT, syms, False)],
            form_id=f"FO_{cid}",
            concept_id=cid,
            tones=[(1, "A1", "⁵⁵")],
            grammar=gram,
        )
        open_lexemes[cid] = LexemeEntry(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            citation_forms=(wf,),
        )
    for seed in range(20):
        res_open = apply_clade_affixation(
            open_lexemes,
            profiles,
            inv.consonants,
            inv.vowels,
            branch_id="B_OPEN",
            step_order=seed,
            time_from_root_ky=0.5,
            rng=np.random.default_rng(2000 + seed),
            tone_realization_map=tmap,
            inventory=inv,
            length_modulation=False,
            grammaticalization_probability=0.5,
            donor_lexemes=donor_lexemes,
            grammar=gram,
            is_isolating=True,
        )
        aff_segs_o = tuple(str(res_open.events[0].details["affix_segments"]).split())
        assert aff_segs_o[-1] in inv.vowels, f"Closed affix coined in open-only lexicon: {aff_segs_o}"


def test_sp18_6b_sidecar_node_attested_tone_categories_and_runtime(tmp_path: Path) -> None:
    """`node_attested_tone_categories` is populated in simulator & golden fixture and STANDARD seed=42 < 15s."""
    # 1. Golden fixture populates node_attested_tone_categories cleanly.
    golden_bundle = build_golden_fixture_bundle()
    g_pl = golden_bundle.proto_lexicons
    assert set(g_pl.node_attested_tone_categories.keys()) == set(g_pl.node_tone_realizations.keys())
    for nid, cats in g_pl.node_attested_tone_categories.items():
        assert set(cats) <= set(g_pl.node_tone_realizations[nid].keys())

    # 2. TONAL_SINOSPHERE simulation populates node_attested_tone_categories & passes bundle validator.
    cfg_sino = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=18604)
    res_sino = simulate_family(cfg_sino)
    s_pl = res_sino.proto_lexicons
    assert s_pl.node_tone_realizations
    assert set(s_pl.node_attested_tone_categories.keys()) == set(s_pl.node_tone_realizations.keys())
    for nid, cats in s_pl.node_attested_tone_categories.items():
        assert set(cats) <= set(s_pl.node_tone_realizations[nid].keys())
        assert len(cats) >= 1
    out_dir = tmp_path / "sino_bundle"
    exported = export_simulation_bundle(res_sino, out_dir)
    report = validate_bundle(exported.bundle_root)
    assert report.ok, f"Validation failed: {report.errors}"

    # 3. STANDARD seed=42 runtime < 15.0s and valid bundle.
    t0 = time.perf_counter()
    cfg_std = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    res_std = simulate_family(cfg_std)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"STANDARD seed=42 took {elapsed:.2f}s (>= 15.0s)"
    assert set(res_std.proto_lexicons.node_attested_tone_categories.keys()) == set(
        res_std.proto_lexicons.node_tone_realizations.keys()
    )
