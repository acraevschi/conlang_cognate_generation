"""Iteration-13 SynthPhylo Surgical Closure Tests (Opus `#334` Consensus).

Covers all Iter-13 SynthPhylo fixes:
- Item 1.1: `apply_onset_registrogenesis_to_form` guards `is_minor` on
  `not is_equipollent_syllable_tone_system(eff_domain, tone_map)` and preserves
  existing tones on `is_minor or is_affix` for `reconcile_and_constrain_tones`.
- Item 1.2: `apply_onset_registrogenesis` / `apply_onset_registrogenesis_to_form`
  preserve unsplit checked categories (e.g. `"D"`) and remap `checked_opening_map`.
- Item 1.3: `_allow_contour_on_checked` restricts `checked_pool` to level tones,
  skips cleanly (`no_level_checked_slot`) when exhausted, and excludes checked
  categories from `flip_pool` when checked contours are disallowed.
- Item 2.1: Fused vowel-initial suffix (`right_part == ()`) resyllabifies by MOP
  (`k ɔ . n ɛ n`) and `WordForm.serialize_tokens()` emits `k ɔ ¹¹ n ɛ n ¹¹` with
  contiguous slices, while C-initial fused compounds (`f j o n ³¹ j u ³⁵`) remain
  heterosyllabic.
- Item 2.2: `absorb_fused_vowelless_toned_coda_remnants` absorbs post-nuclear fused
  vowelless coda remnants on toned syllables (`k ʊ ⁴⁴ mʲ i n ⁴⁴`) while leaving
  atonal, overt-boundary, vowel-bearing, and prefixal remnants untouched.
- Item 3.1: `METATHESIS` blocks across all overt boundaries (`'-'` and `'+'`) while
  applying across fused boundary-less stems with contiguous morpheme slices.
- Item 3.2: Post-vocalic `STOP + LIQUID > \2 \1 / $VOWEL _` template + narrow O(syls)
  guards rejecting SSP-violating metathesis (`#pr > #rp`, `-skr- > -srk-`) and
  non-first onset-cluster debuccalization (`#pr > #pʔ`) without touching syncope.
- Item 3.3: Generalized nasal-to-nasal place-change filter blocking bare `$CONSONANT`
  and palatal-triggered velarization (`n > ŋ`) while preserving coda/final, homorganic,
  and unmarked coronal (`ŋ > n`) shifts.
- Item 4.1 & 4.3: `REGISTROGENESIS_ONSET` `target_symbols` auto-population from
  `explicit_mapping.keys()` and additive `stressed_syllable_indices` /
  `stressed_vowel_indices` on `ProtoFormTruth` & JSON schema.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import simulate_family
from conlang_cognate_generation.export.sidecar_writer import build_proto_form_truth
from conlang_cognate_generation.morphology.innovations import fuse_word_form_boundaries
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    _allow_contour_on_checked,
    _derive_post_split_checked_metadata,
    apply_onset_registrogenesis,
    apply_onset_registrogenesis_to_form,
    apply_tone_contour_drift,
    build_tone_constraint_config,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _form_transition_violates_narrow_phonotactic_guards,
    _rule_plausibility_and_context_multiplier,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    absorb_fused_vowelless_toned_coda_remnants,
    all_stressed_syllable_indices,
    all_stressed_vowel_indices,
    syllabify_word,
)
from conlang_cognate_generation.priors import load_bundled_priors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    PresetName,
    RuleFamily,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import ProtoFormTruth
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    EdgeTag,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)


def _mk_form(
    morph_specs: list[tuple[str, MorphRole, tuple[str, ...], bool]],
    *,
    boundaries: list[tuple[int, str]] = (),  # type: ignore[assignment]
    tones: list[tuple[int, str, str, tuple[str, ...]]] = (),  # type: ignore[assignment]
    form_id: str = "F_IT13",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "penultimate",
) -> WordForm:
    morphs: list[Morph] = []
    slots: list[SegSlot] = []
    for mid, role, syms, lex in morph_specs:
        morphs.append(
            Morph(
                morph_id=mid,
                role=role,
                etymon_id=f"ETY_{mid}",
                lexicalized=lex,
            )
        )
        for sym in syms:
            slots.append(
                SegSlot(
                    slot_id=f"S_{form_id}_{len(slots)}",
                    symbol=sym,
                    morph_id=mid,
                )
            )
    b_objs = tuple(
        BoundarySlot(
            boundary_id=f"B_{form_id}_{bi}",
            symbol=bsym,  # type: ignore[arg-type]
            after_slot_index=after_idx,
            left_morph_id=slots[after_idx].morph_id,
            right_morph_id=slots[after_idx + 1].morph_id,
        )
        for bi, (after_idx, bsym) in enumerate(boundaries)
    )
    t_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{ti}",
            docked_nucleus_slot_id=slots[slot_idx].slot_id,
            tone_category=cat,
            surface_chao=chao,
            targets=targets,  # type: ignore[arg-type]
        )
        for ti, (slot_idx, cat, chao, targets) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        slots=tuple(slots),
        boundaries=b_objs,
        morphs=tuple(morphs),
        tones=t_objs,
        etymon_id=f"ETY_{concept_id}",
    )
    return syllabify_word(
        wf,
        grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=2),
        stress_system=stress_system,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Item 1.1: Equipollent Minor Presyllable & Affix Tone Preservation
# ---------------------------------------------------------------------------


def test_item_1_1_registrogenesis_equipollent_minor_and_affix_preservation() -> None:
    """Open Cə- syllables split normally on equipollent systems; affixes preserve tones for reconciliation."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    pcfg = ProsodyToneConfig(
        keep_reduced_presyllables_toneless=True,
        max_targets_per_tbu=2,
        stress_system="final",
    )
    post_tmap = {
        "A1": "⁵⁵",
        "A2": "²²",
        "B1": "⁴⁵",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "²¹",
    }
    post_inv = PhonemeInventory(
        consonants=("p", "t", "k", "l", "m", "n"),
        vowels=("ə", "e", "a", "i", "u"),
        is_tonal=True,
        tone_categories=tuple(post_tmap.keys()),
        tone_realization_map=post_tmap,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
    )

    # 1. POOL_0089 case: `b ə ⁴⁴ l e ⁵⁵` on OMNISYLLABIC_CONTOUR (equipollent).
    #    Syl 0 is open `b ə` (unstressed under final stress) with lexical tone A (⁴⁴).
    form_minor = _mk_form(
        [("M_root", MorphRole.ROOT, ("b", "ə", "l", "e"), False)],
        tones=[(1, "A", "⁴⁴", ("H",)), (3, "B", "⁵⁵", ("H",))],
        form_id="F_POOL0089",
        grammar=gram,
        stress_system="final",
    )
    out_minor, _, changed = apply_onset_registrogenesis_to_form(
        form_minor,
        tone_map=post_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        sandhi_regime=SandhiRegime.NONE,
        inventory=post_inv,
    )
    assert changed is True
    assert out_minor.slots[0].symbol == "p"
    tones_by_nuc = {t.docked_nucleus_slot_id: t for t in out_minor.tones}
    nuc0_id = out_minor.slots[1].slot_id
    nuc1_id = out_minor.slots[3].slot_id
    assert nuc0_id in tones_by_nuc, "Equipollent Cə- syllable must NOT lose its lexical tone!"
    assert tones_by_nuc[nuc0_id].tone_category == "A2"
    assert tones_by_nuc[nuc0_id].surface_chao == "²²"
    assert nuc1_id in tones_by_nuc

    # 2. Sibling bug fix (:3260): lexicalized suffix keeps its lexical tone instead of being wiped,
    #    while non-lexicalized TONELESS affix gets removed cleanly with a traced DEL edge!
    form_lex_affix = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("b", "a"), False),
            ("M_suf", MorphRole.SUFFIX, ("t", "e"), True),
        ],
        tones=[(1, "A", "⁴⁴", ("H",)), (3, "C1", "⁵¹", ("H", "L"))],
        form_id="F_LEX_AFF",
        grammar=gram,
        stress_system="final",
    )
    out_lex, _, _ = apply_onset_registrogenesis_to_form(
        form_lex_affix,
        tone_map=post_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
        inventory=post_inv,
    )
    lex_tones_by_nuc = {t.docked_nucleus_slot_id: t for t in out_lex.tones}
    assert out_lex.slots[3].slot_id in lex_tones_by_nuc
    assert lex_tones_by_nuc[out_lex.slots[3].slot_id].tone_category == "C1"

    form_toneless_affix = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("b", "a"), False),
            ("M_suf", MorphRole.SUFFIX, ("t", "e"), False),
        ],
        boundaries=[(1, "-")],
        tones=[(1, "A", "⁴⁴", ("H",)), (3, "C1", "⁵¹", ("H", "L"))],
        form_id="F_TL_AFF",
        grammar=gram,
        stress_system="final",
    )
    out_tl, edges_tl, _ = apply_onset_registrogenesis_to_form(
        form_toneless_affix,
        tone_map=post_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
        inventory=post_inv,
        emit_edges=True,
    )
    tl_tones_by_nuc = {t.docked_nucleus_slot_id: t for t in out_tl.tones}
    assert out_tl.slots[3].slot_id not in tl_tones_by_nuc
    assert any(
        e.tag is EdgeTag.DEL and out_tl.slots[3].slot_id in e.source_slot_ids
        for e in edges_tl
    ), "Removing TONELESS affix tone must emit a traced DEL edge via reconcile_and_constrain_tones"


# ---------------------------------------------------------------------------
# Item 1.2: Secondary Register Split Preserves Unsplit "D" & Opening Map
# ---------------------------------------------------------------------------


def test_item_1_2_secondary_register_split_preserves_unsplit_d() -> None:
    """Subset secondary register split preserves unsplit 'D' in checked_tone_categories and checked_opening_map."""
    pcfg = ProsodyToneConfig(max_targets_per_tbu=2, enforce_checked_syllable_licensing=True)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    # 5-category COMPLEX inventory: subset split has room = 3 -> splits A, B, C into A1..C2,
    # leaving 'D' preserved unsplit (exact FAM_03 #1 scenario!).
    inv_pre = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "E1", "D"),
        tone_realization_map={"A": "⁵⁵", "B": "³⁵", "C": "²¹", "E1": "³³", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        sandhi_regime=SandhiRegime.NONE,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    form_chk = _mk_form(
        [("M_root", MorphRole.ROOT, ("p", "a", "t"), False)],
        tones=[(1, "D", "⁴⁴", ("H",))],
        form_id="F_CHK",
        grammar=gram,
    )
    res = apply_onset_registrogenesis(
        [form_chk],
        inv_pre,
        pcfg,
        rng=np.random.default_rng(7),
        grammar=gram,
        sandhi_regime=SandhiRegime.NONE,
    )
    assert "D" in res.inventory.tone_realization_map
    assert res.inventory.checked_tone_categories == ("D",)
    assert res.inventory.checked_opening_map == {"D": "A1"}
    assert res.forms[0].tones[0].tone_category == "D"

    # Direct unit test on all 3 remapping fallbacks in _derive_post_split_checked_metadata:
    # (a) target t survives unchanged in tone_map -> maps to t
    cats_a, map_a = _derive_post_split_checked_metadata(
        {"A": "⁵⁵", "B1": "⁴⁵", "B2": "¹³", "D": "⁴⁴"},
        inv_pre,
        target_regime=ToneRegime.COMPLEX,
    )
    assert cats_a == ("D",)
    assert map_a == {"D": "A"}
    # (b) target t split into t1/t2 -> maps to t1
    inv_b = inv_pre.with_tonal_state(
        is_tonal=True,
        tone_categories=inv_pre.tone_categories,
        tone_realization_map=inv_pre.tone_realization_map,
        checked_tone_categories=inv_pre.checked_tone_categories,
        checked_opening_map={"D": "B"},
    )
    cats_b, map_b = _derive_post_split_checked_metadata(
        {"A1": "⁵⁵", "A2": "²²", "B1": "⁴⁵", "B2": "¹³", "D": "⁴⁴"},
        inv_b,
        target_regime=ToneRegime.COMPLEX,
    )
    assert cats_b == ("D",)
    assert map_b == {"D": "B1"}
    # (c) target t absent and t1 absent -> maps to first smooth category in tone_map
    inv_c = inv_pre.with_tonal_state(
        is_tonal=True,
        tone_categories=inv_pre.tone_categories,
        tone_realization_map=inv_pre.tone_realization_map,
        checked_tone_categories=inv_pre.checked_tone_categories,
        checked_opening_map={"D": "Z"},
    )
    cats_c, map_c = _derive_post_split_checked_metadata(
        {"C1": "⁵⁵", "C2": "²²", "D": "⁴⁴"},
        inv_c,
        target_regime=ToneRegime.COMPLEX,
    )
    assert cats_c == ("D",)
    assert map_c == {"D": "C1"}
    # (d) Full D -> D1/D2 split keeps standard D1->B1, D2->C2 mapping
    cats_d, map_d = _derive_post_split_checked_metadata(
        {"A1": "⁵⁵", "A2": "²²", "B1": "⁴⁵", "B2": "¹³", "C1": "⁵¹", "C2": "²¹", "D1": "⁴⁴", "D2": "³³"},
        inv_pre,
        target_regime=ToneRegime.COMPLEX,
    )
    assert cats_d == ("D1", "D2")
    assert map_d == {"D1": "B1", "D2": "C2"}


# ---------------------------------------------------------------------------
# Item 1.3: Checked-Category Contour Drift & Flip-Flop Guards
# ---------------------------------------------------------------------------


def test_item_1_3_checked_contour_drift_and_flip_flop_guards() -> None:
    """When allow_contour_on_checked=False, checked tones never get contours via drift, fallback, or flip-flop."""
    pcfg_strict = ProsodyToneConfig(
        max_targets_per_tbu=2,
        enforce_checked_syllable_licensing=True,
        enforce_contour_crowding_simplification=False,
    )
    pcfg_loose = ProsodyToneConfig(
        max_targets_per_tbu=2,
        enforce_checked_syllable_licensing=False,
        enforce_contour_crowding_simplification=False,
    )
    assert _allow_contour_on_checked(pcfg_strict) is False
    assert _allow_contour_on_checked(pcfg_loose) is True

    level_set = {"⁵⁵", "⁴⁴", "³³", "²²", "¹¹"}

    # Leak (b): Only 1 smooth category ('A2': '²¹') + checked 'D' ('⁴⁴') attested.
    # Flip-flop MUST NOT swap smooth contour '²¹' onto checked 'D'!
    inv_one_smooth = PhonemeInventory(
        consonants=("p", "t", "k"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A2", "D"),
        tone_realization_map={"A2": "²¹", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A2"},
    )
    cfg_dict = build_tone_constraint_config(inv_one_smooth, pcfg_strict)
    assert cfg_dict["allow_contour_on_checked"] is False

    for seed in range(60):
        res = apply_tone_contour_drift(
            (),
            inv_one_smooth,
            pcfg_strict,
            rng=np.random.default_rng(seed),
            merge_probability=0.0,
            attested_categories=("A2", "D"),
        )
        assert res.details.get("kind") != "flip_flop"
        assert res.inventory.tone_realization_map["D"] in level_set, (
            f"Seed {seed}: checked D received non-level tone {res.inventory.tone_realization_map['D']!r}"
        )

    # Leak (a): All 5 level tones occupied -> drifting checked 'D' MUST skip cleanly,
    # NEVER falling through to `_sample_chao_for_role('rising')`!
    inv_full_level = PhonemeInventory(
        consonants=("p", "t", "k"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A1", "A2", "B1", "B2", "D"),
        tone_realization_map={"A1": "⁵⁵", "A2": "³³", "B1": "²²", "B2": "¹¹", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A1"},
    )
    res_skip = apply_tone_contour_drift(
        (),
        inv_full_level,
        pcfg_strict,
        rng=np.random.default_rng(0),
        merge_probability=0.0,
        attested_categories=("D",),
    )
    assert res_skip.details == {"skipped": True, "reason": "no_level_checked_slot"}
    assert res_skip.affected_form_count == 0
    assert res_skip.inventory.tone_realization_map["D"] == "⁴⁴"


# ---------------------------------------------------------------------------
# Item 2.1: Fused Vowel-Initial Suffix Syllabification & Tone Serialization
# ---------------------------------------------------------------------------


def test_item_2_1_fused_vowel_initial_suffix_syllabification_and_serialization() -> None:
    """Fused `k ɔ ¹¹ n - ɛ n ¹¹` syllabifies `k ɔ . n ɛ n` and serializes `k ɔ ¹¹ n ɛ n ¹¹`."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    form_pre = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("k", "ɔ", "n"), False),
            ("M_suf", MorphRole.SUFFIX, ("ɛ", "n"), False),
        ],
        boundaries=[(2, "-")],
        tones=[(1, "L", "¹¹", ("L",)), (3, "L", "¹¹", ("L",))],
        form_id="F_KONEN",
        grammar=gram,
    )
    fused, _ = fuse_word_form_boundaries(
        form_pre,
        boundary_symbol="-",
        new_form_id="F_KONEN_FUSED",
        grammar=gram,
    )
    assert fused.boundaries == ()
    assert len(fused.syllables) == 2
    # MOP resyllabifies intervocalic `n` as onset of syllable 1 (NOT coda of syllable 0).
    assert fused.syllables[0].coda_slot_ids == ()
    assert fused.syllables[1].onset_slot_ids == (fused.slots[2].slot_id,)

    # WordForm.serialize_tokens() emits `k ɔ ¹¹ n ɛ n ¹¹` with contiguous morpheme slices!
    assert fused.serialize_tokens() == ("k", "ɔ", "¹¹", "n", "ɛ", "n", "¹¹")
    slices = fused.compute_morpheme_slices()
    assert slices == (
        ("M_root", 1, 4, ("k", "ɔ", "¹¹", "n")),
        ("M_suf", 5, 7, ("ɛ", "n", "¹¹")),
    )

    # Coda deletion `n > Ø / _ @coda` must delete ONLY the final coda `n`, NEVER intervocalic `n`!
    rule_coda_n_del = ExecutableSoundRule(
        rule_id="R_CODA_N_DEL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "nasal": "+", "coronal": "+"},
        target_symbols=("n",),
        syllable_position="coda",
    )
    post_del, _, changed = apply_rule_to_form(fused, rule_coda_n_del, grammar=gram)
    assert changed is True
    assert post_del.serialize_tokens() == ("k", "ɔ", "¹¹", "n", "ɛ", "¹¹")

    # Contrast: C-initial fused compound `f j o n ³¹ + j u ³⁵` (`right_part = [j]`)
    # MUST keep `n` as coda of syllable 0 (`f j o n . j u`)!
    comp_pre = _mk_form(
        [
            ("M_c1", MorphRole.COMPOUND_STEM, ("f", "j", "o", "n"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("j", "u"), False),
        ],
        boundaries=[(3, "+")],
        tones=[(2, "C", "³¹", ("M", "L")), (5, "B", "³⁵", ("M", "H"))],
        form_id="F_FJONJU",
        grammar=gram,
    )
    comp_fused, _ = fuse_word_form_boundaries(
        comp_pre,
        boundary_symbol="+",
        new_form_id="F_FJONJU_FUSED",
        grammar=gram,
    )
    assert comp_fused.syllables[0].coda_slot_ids == (comp_fused.slots[3].slot_id,)
    assert comp_fused.syllables[1].onset_slot_ids == (comp_fused.slots[4].slot_id,)
    assert comp_fused.serialize_tokens() == ("f", "j", "o", "n", "³¹", "j", "u", "³⁵")


# ---------------------------------------------------------------------------
# Item 2.2: Scoped Vowelless Toned Coda Remnant Absorption
# ---------------------------------------------------------------------------


def test_item_2_2_scoped_remnant_absorption_all_five_conditions() -> None:
    """Absorbs post-nuclear fused vowelless coda remnants on toned syllables; preserves all negative guards."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    pcfg = ProsodyToneConfig(max_targets_per_tbu=2)

    # Order 1: fusion first, then apocope (`k ʊ ⁴⁴ mʲ i ⁴⁴ - n ɛ ⁴⁴` -> fuse -> delete final `ɛ`).
    form1 = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("k", "ʊ", "mʲ", "i"), False),
            ("M_suf", MorphRole.SUFFIX, ("n", "ɛ"), False),
        ],
        boundaries=[(3, "-")],
        tones=[(1, "A", "⁴⁴", ("H",)), (3, "A", "⁴⁴", ("H",)), (5, "A", "⁴⁴", ("H",))],
        form_id="F_FAM02",
        grammar=gram,
    )
    fused1, _ = fuse_word_form_boundaries(
        form1, boundary_symbol="-", new_form_id="F_FAM02_F", grammar=gram
    )
    rule_apocope = ExecutableSoundRule(
        rule_id="R_APOCOPE",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "+"},
        target_symbols=("ɛ",),
        syllable_position="word_final",
    )
    after_apocope, _, changed = apply_rule_to_form(
        fused1, rule_apocope, grammar=gram, prosody_cfg=pcfg, tone_map={"A": "⁴⁴"}
    )
    assert changed is True
    assert after_apocope.serialize_tokens() == ("k", "ʊ", "⁴⁴", "mʲ", "i", "n", "⁴⁴")
    assert [m.morph_id for m in after_apocope.morphs] == ["M_root"]
    assert after_apocope.compute_morpheme_slices() == (
        ("M_root", 1, 7, ("k", "ʊ", "⁴⁴", "mʲ", "i", "n", "⁴⁴")),
    )

    # Order 2: apocope before fusion (`k ʊ ⁴⁴ mʲ i ⁴⁴ - n` keeps M_suf until `-` fuses).
    overt_rem = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("k", "ʊ", "mʲ", "i"), False),
            ("M_suf", MorphRole.SUFFIX, ("n",), False),
        ],
        boundaries=[(3, "-")],
        tones=[(1, "A", "⁴⁴", ("H",)), (3, "A", "⁴⁴", ("H",))],
        form_id="F_OVERT_REM",
        grammar=gram,
    )
    # Condition 2 guard: overt '-' blocks absorption.
    unchanged_overt = absorb_fused_vowelless_toned_coda_remnants(overt_rem)
    assert [m.morph_id for m in unchanged_overt.morphs] == ["M_root", "M_suf"]
    # Once '-' fuses, EVT_FUSION triggers absorption -> `k ʊ ⁴⁴ mʲ i n ⁴⁴`!
    fused_rem, _ = fuse_word_form_boundaries(
        overt_rem, boundary_symbol="-", new_form_id="F_OVERT_REM_F", grammar=gram
    )
    assert fused_rem.serialize_tokens() == ("k", "ʊ", "⁴⁴", "mʲ", "i", "n", "⁴⁴")
    assert [m.morph_id for m in fused_rem.morphs] == ["M_root"]

    # Outer unfused boundary after fused remnant (`mʲ i ⁴⁴ n - k a ⁴⁴`): updates BoundarySlot cleanly!
    outer_b = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("mʲ", "i"), False),
            ("M_rem", MorphRole.SUFFIX, ("n",), True),
            ("M_outer", MorphRole.SUFFIX, ("k", "a"), False),
        ],
        boundaries=[(2, "-")],
        tones=[(1, "A", "⁴⁴", ("H",)), (4, "A", "⁴⁴", ("H",))],
        form_id="F_OUTER_B",
        grammar=gram,
    )
    absorbed_outer = absorb_fused_vowelless_toned_coda_remnants(outer_b)
    assert [m.morph_id for m in absorbed_outer.morphs] == ["M_root", "M_outer"]
    assert absorbed_outer.boundaries[0].left_morph_id == "M_root"
    assert absorbed_outer.boundaries[0].right_morph_id == "M_outer"
    assert absorbed_outer.serialize_tokens() == ("mʲ", "i", "n", "⁴⁴", "-", "k", "a", "⁴⁴")
    assert absorbed_outer.compute_morpheme_slices() == (
        ("M_root", 1, 4, ("mʲ", "i", "n", "⁴⁴")),
        ("M_outer", 6, 8, ("k", "a", "⁴⁴")),
    )

    # Condition 4 guard: non-tonal form (`FAM_05`) is 100% untouched!
    atonal_rem = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("m", "i"), False),
            ("M_suf", MorphRole.SUFFIX, ("n",), True),
        ],
        tones=[],
        form_id="F_ATONAL",
        grammar=gram,
    )
    assert [m.morph_id for m in absorb_fused_vowelless_toned_coda_remnants(atonal_rem).morphs] == [
        "M_root",
        "M_suf",
    ]

    # Condition 5 guard: prefixal onset remnant (`*s-` left of nucleus) stays separate!
    prefix_rem = _mk_form(
        [
            ("M_pre", MorphRole.PREFIX, ("s",), True),
            ("M_root", MorphRole.ROOT, ("p", "a"), False),
        ],
        tones=[(2, "A", "⁴⁴", ("H",))],
        form_id="F_PRE_REM",
        grammar=gram,
    )
    assert [m.morph_id for m in absorb_fused_vowelless_toned_coda_remnants(prefix_rem).morphs] == [
        "M_pre",
        "M_root",
    ]


# ---------------------------------------------------------------------------
# Item 3.1: METATHESIS Overt-Boundary Block & Fused-Stem Contiguity
# ---------------------------------------------------------------------------


def test_item_3_1_metathesis_overt_boundary_block_and_fused_stem_allow() -> None:
    """METATHESIS blocks across '-' and '+' regardless of respect_compound_boundary, and fires across fused seams."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    meta_rule = ExecutableSoundRule(
        rule_id="R_META_PL",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
        second_target_predicate={"syllabic": "-", "sonorant": "+", "consonantal": "+", "nasal": "-"},
        left_context_predicate={"syllabic": "+"},
        respect_compound_boundary=False,
    )

    # 1. Overt '-' boundary: MUST NOT fire.
    f_affix = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("m", "i", "p"), False),
            ("M_suf", MorphRole.SUFFIX, ("l", "a"), False),
        ],
        boundaries=[(2, "-")],
        form_id="F_META_DASH",
        grammar=gram,
    )
    out_affix, _, ch_affix = apply_rule_to_form(f_affix, meta_rule, grammar=gram)
    assert ch_affix is False
    assert out_affix.serialize_tokens() == ("m", "i", "p", "-", "l", "a")

    # 2. Overt '+' boundary: MUST NOT fire even when respect_compound_boundary=False.
    f_comp = _mk_form(
        [
            ("M_c1", MorphRole.COMPOUND_STEM, ("m", "i", "p"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("l", "a"), False),
        ],
        boundaries=[(2, "+")],
        form_id="F_META_PLUS",
        grammar=gram,
    )
    out_comp, _, ch_comp = apply_rule_to_form(f_comp, meta_rule, grammar=gram)
    assert ch_comp is False
    assert out_comp.serialize_tokens() == ("m", "i", "p", "+", "l", "a")

    # 3. Fused stem (no BoundarySlot, distinct morph_ids): FIRES and keeps contiguous morpheme slices!
    f_fused = _mk_form(
        [
            ("M_root", MorphRole.ROOT, ("m", "i", "p"), False),
            ("M_suf", MorphRole.SUFFIX, ("l", "a"), True),
        ],
        boundaries=[],
        form_id="F_META_FUSED",
        grammar=gram,
    )
    out_fused, edges_fused, ch_fused = apply_rule_to_form(f_fused, meta_rule, grammar=gram)
    assert ch_fused is True
    assert out_fused.serialize_tokens() == ("m", "i", "l", "p", "a")
    assert any(e.tag is EdgeTag.META for e in edges_fused)
    slices = out_fused.compute_morpheme_slices()
    assert slices == (
        ("M_root", 1, 3, ("m", "i", "l")),
        ("M_suf", 4, 5, ("p", "a")),
    )


# ---------------------------------------------------------------------------
# Item 3.2: Post-Vocalic METATHESIS Template & Narrow Structural Guards
# ---------------------------------------------------------------------------


def test_item_3_2_metathesis_template_and_narrow_structural_guards() -> None:
    """Template requires $VOWEL _; narrow guards reject #pr>#rp, -skr->-srk-, and #pr>#pʔ without banning syncope."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l", "r", "ʔ", "h"),
        vowels=("a", "e", "i", "o", "u"),
    )
    sample_forms = (
        _mk_form([("M", MorphRole.ROOT, ("k", "a", "p", "l", "a"), False)], form_id="F_S1", grammar=gram),
    )
    cands = _build_candidates_for_family(
        RuleFamily.ASSIMILATION,
        inv,
        sample_forms,
        cfg,
        priors,
        np.random.default_rng(1),
        "R_TEST",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=4.0,
        granularity="natural_class",
        live_c_pre=inv.consonants,
        live_v_pre=inv.vowels,
        grammar=gram,
    )
    meta_cands = [r for r, _ in cands if r.operation is RuleOperation.METATHESIS]
    assert len(meta_cands) >= 1
    for mr in meta_cands:
        assert mr.left_context_predicate == {"syllabic": "+"}
        dsl, refs = compile_rule_dsl_projection(mr, inventory_segments=inv.all_segments)
        assert "/ $VOWEL _" in dsl
        assert "VOWEL" in refs

    # Narrow guard 1: METATHESIS SSP onset & coda checks
    uncond_meta = ExecutableSoundRule(
        rule_id="R_META_UNCOND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
        second_target_predicate={"syllabic": "-", "sonorant": "+", "consonantal": "+", "nasal": "-"},
    )
    # #pr > #rp rejected
    f_pra = _mk_form([("M", MorphRole.ROOT, ("p", "r", "a"), False)], form_id="F_PRA", grammar=gram)
    f_rpa, _, ch = apply_rule_to_form(f_pra, uncond_meta, grammar=gram)
    assert ch is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_pra, f_rpa, uncond_meta, gram) == (
        "metathesis_illicit_onset_cluster"
    )

    # -skr- > -srk- rejected (coda [s, r] rises in sonority!)
    postvoc_meta = ExecutableSoundRule(
        rule_id="R_META_POSTV",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
        second_target_predicate={"syllabic": "-", "sonorant": "+", "consonantal": "+", "nasal": "-"},
        left_context_predicate={"syllabic": "-"},
    )
    f_askra = _mk_form(
        [("M", MorphRole.ROOT, ("a", "s", "k", "r", "a"), False)], form_id="F_ASKRA", grammar=gram
    )
    f_asrka, _, ch_s = apply_rule_to_form(f_askra, postvoc_meta, grammar=gram)
    assert ch_s is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_askra, f_asrka, postvoc_meta, gram) == (
        "metathesis_illicit_coda_cluster"
    )

    # V T L V > V L T V (capitulum > cabildo) ALLOWED!
    f_kapla = _mk_form(
        [("M", MorphRole.ROOT, ("k", "a", "p", "l", "a"), False)], form_id="F_KAPLA", grammar=gram
    )
    f_kalpa, _, ch_k = apply_rule_to_form(f_kapla, uncond_meta, grammar=gram)
    assert ch_k is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_kapla, f_kalpa, uncond_meta, gram) is None

    # Word-initial s+stop exemption (#ts > #st) ALLOWED!
    s_meta = ExecutableSoundRule(
        rule_id="R_META_TS",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.METATHESIS,
        target_predicate={},
        target_symbols=("t",),
        second_target_symbols=("s",),
    )
    f_tsa = _mk_form([("M", MorphRole.ROOT, ("t", "s", "a"), False)], form_id="F_TSA", grammar=gram)
    f_sta, _, ch_ts = apply_rule_to_form(f_tsa, s_meta, grammar=gram)
    assert ch_ts is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_tsa, f_sta, s_meta, gram) is None

    # Narrow guard 2: SUBSTITUTE non-laryngeal -> laryngeal in non-first onset cluster
    r_to_glottal = ExecutableSoundRule(
        rule_id="R_R_GLOT",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("r",),
        explicit_mapping={"r": "ʔ"},
    )
    # #pr > #pʔ REJECTED at step 1!
    f_p_glot, _, ch_pg = apply_rule_to_form(f_pra, r_to_glottal, grammar=gram, _skip_post_syllabify=True)
    assert ch_pg is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_pra, f_p_glot, r_to_glottal, gram) == (
        "substitute_laryngeal_in_onset_cluster"
    )
    # Intervocalic a r a > a ʔ a and coda k a r > k a ʔ ALLOWED!
    for segs, fid in ((("a", "r", "a"), "F_ARA"), (("k", "a", "r"), "F_KAR"), (("r", "a"), "F_RA")):
        f_ok = _mk_form([("M", MorphRole.ROOT, segs, False)], form_id=fid, grammar=gram)
        f_ok_out, _, ch_ok = apply_rule_to_form(f_ok, r_to_glottal, grammar=gram, _skip_post_syllabify=True)
        assert ch_ok is True
        assert _form_transition_violates_narrow_phonotactic_guards(f_ok, f_ok_out, r_to_glottal, gram) is None

    # First-member laryngeal onset (#pr > #hr, Germanic *hring) is NOT rejected by non-first guard!
    p_to_h = ExecutableSoundRule(
        rule_id="R_P_H",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("p",),
        explicit_mapping={"p": "h"},
    )
    f_hra, _, ch_hr = apply_rule_to_form(f_pra, p_to_h, grammar=gram, _skip_post_syllabify=True)
    assert ch_hr is True
    assert _form_transition_violates_narrow_phonotactic_guards(f_pra, f_hra, p_to_h, gram) is None

    # Syncope DELETE creating `#rt` is NOT blanket-banned by narrow guard!
    del_schwa = ExecutableSoundRule(
        rule_id="R_DEL_SCHWA",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={},
        target_symbols=("ə",),
    )
    f_rat = _mk_form(
        [("M", MorphRole.ROOT, ("r", "ə", "t", "u"), False)],
        form_id="F_RAT",
        grammar=gram,
        stress_system="final",
    )
    f_rtu, _, ch_d = apply_rule_to_form(
        f_rat, del_schwa, grammar=gram, prosody_cfg=ProsodyToneConfig(stress_system="final")
    )
    assert ch_d is True
    assert f_rtu.serialize_tokens() == ("r", "t", "u")
    assert _form_transition_violates_narrow_phonotactic_guards(f_rat, f_rtu, del_schwa, gram) is None


# ---------------------------------------------------------------------------
# Item 3.3: Generalized Nasal-to-Nasal Place Change Filter
# ---------------------------------------------------------------------------


def test_item_3_3_generalized_nasal_place_plausibility_and_velar_back_guard() -> None:
    """Blocks bare $CONSONANT & palatal triggers on nasal place shifts while keeping coda/homorganic/ŋ>n legal."""
    bare_c = {"syllabic": "-"}
    velar_obs = {"syllabic": "-", "sonorant": "-", "dorsal": "+", "back": "+"}
    palatal_obs = {"syllabic": "-", "sonorant": "-", "dorsal": "+", "back": "-"}
    labial_obs = {"syllabic": "-", "sonorant": "-", "labial": "+"}
    coronal_obs = {"syllabic": "-", "sonorant": "-", "coronal": "+"}
    vowel_ctx = {"syllabic": "+"}

    # Rejected: bare $CONSONANT (left or right), palatal-triggered velarization, unconditioned n>ŋ/n>m
    assert is_articulatory_step_plausible("n", "ŋ", left_ctx=bare_c) is False
    assert is_articulatory_step_plausible("n", "ŋ", right_ctx=bare_c) is False
    assert is_articulatory_step_plausible("n", "ŋ", right_ctx=palatal_obs) is False
    assert is_articulatory_step_plausible("n", "ŋ", left_ctx=palatal_obs) is False
    assert is_articulatory_step_plausible("n", "ŋ") is False
    assert is_articulatory_step_plausible("n", "ŋ", syllable_pos="word_initial") is False
    assert is_articulatory_step_plausible("n", "ŋ", right_ctx=vowel_ctx) is False
    assert is_articulatory_step_plausible("n", "m", left_ctx=bare_c) is False
    assert is_articulatory_step_plausible("n", "m", right_ctx=bare_c) is False
    assert is_articulatory_step_plausible("n", "m") is False
    assert is_articulatory_step_plausible("m", "n", left_ctx=bare_c) is False
    assert is_articulatory_step_plausible("ŋ", "n", left_ctx=bare_c) is False
    assert is_articulatory_step_plausible("ŋ", "n", right_ctx=bare_c) is False
    assert is_articulatory_step_plausible("n", "ɲ", right_ctx=velar_obs) is False

    # Allowed: coda/final, homorganic consonant triggers, unmarked coronal ŋ>n / ɲ>n, retroflex n>ɳ, ŋʷ>m
    assert is_articulatory_step_plausible("n", "ŋ", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("n", "ŋ", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("n", "ŋ", right_ctx=velar_obs) is True
    assert is_articulatory_step_plausible("n", "ŋ", left_ctx=velar_obs) is True
    assert is_articulatory_step_plausible("n", "m", right_ctx=labial_obs) is True
    assert is_articulatory_step_plausible("m", "n", right_ctx=coronal_obs) is True
    assert is_articulatory_step_plausible("m", "n", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("m", "ŋ", syllable_pos="coda") is True
    assert is_articulatory_step_plausible("ŋ", "n") is True
    assert is_articulatory_step_plausible("ŋ", "n", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("ŋ", "n", right_ctx=vowel_ctx) is True
    assert is_articulatory_step_plausible("ŋ", "n", syllable_pos="word_final") is True
    assert is_articulatory_step_plausible("ɲ", "n") is True
    # Under Iter-18 SP-18.1b, unconditioned retroflexion `n > ɳ` requires an existing retroflex in inventory.
    assert is_articulatory_step_plausible("n", "ɳ", inventory_segments=("p", "t", "ʈ", "n")) is True
    assert is_articulatory_step_plausible("ŋʷ", "m") is True

    # Rule-level plausibility multiplier rejects FAM_06 `n > ŋ / $CONSONANT _`
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
    )
    bad_prog = ExecutableSoundRule(
        rule_id="R_FAM06_BAD",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "nasal": "+", "coronal": "+"},
        target_symbols=("n",),
        explicit_mapping={"n": "ŋ"},
        left_context_predicate={"syllabic": "-"},
    )
    assert _rule_plausibility_and_context_multiplier(bad_prog, inv) == 0.0

    bad_delta_only = ExecutableSoundRule(
        rule_id="R_FAM06_DELTA",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "nasal": "+", "coronal": "+"},
        feature_delta={"coronal": "-", "anterior": "0", "dorsal": "+", "back": "+", "high": "+"},
        left_context_predicate={"syllabic": "-"},
    )
    assert _rule_plausibility_and_context_multiplier(bad_delta_only, inv) == 0.0


# ---------------------------------------------------------------------------
# Items 4.1 & 4.3: REGISTROGENESIS_ONSET target_symbols & Multi-Domain Stress
# ---------------------------------------------------------------------------


def test_item_4_1_and_4_3_registrogenesis_target_symbols_and_multidomain_stress() -> None:
    """REGISTROGENESIS_ONSET populates target_symbols when empty; ProtoFormTruth records all stressed indices."""
    # 4.1: Empty target_symbols populated in insertion order from explicit_mapping.keys()
    reg_rule = ExecutableSoundRule(
        rule_id="R_REG_001",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        explicit_mapping={"d": "t", "b": "p", "g": "k"},
        syllable_position="onset",
    )
    rt = to_chronological_rule_truth(
        reg_rule,
        branch_id="N00_to_N01",
        step_order=1,
        time_from_root_ky=0.5,
    )
    assert rt.target_symbols == ("d", "b", "g")

    # Non-empty target_symbols preserved unchanged
    reg_rule_explicit = ExecutableSoundRule(
        rule_id="R_REG_002",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        feature_delta={"voice": "-"},
        target_symbols=("b",),
        explicit_mapping={"d": "t", "b": "p", "g": "k"},
        syllable_position="onset",
    )
    rt_explicit = to_chronological_rule_truth(
        reg_rule_explicit,
        branch_id="N00_to_N01",
        step_order=2,
        time_from_root_ky=0.6,
    )
    assert rt_explicit.target_symbols == ("b",)

    # 4.3: Multi-domain '+' compound under lexical and final stress
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    comp_lex = _mk_form(
        [
            ("M_c1", MorphRole.COMPOUND_STEM, ("p", "a", "t", "a"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("k", "u", "l", "i"), False),
        ],
        boundaries=[(3, "+")],
        form_id="F_CMP_LEX",
        grammar=gram,
        stress_system="lexical",
    )
    assert all_stressed_syllable_indices(comp_lex) == (0, 2)
    assert all_stressed_vowel_indices(comp_lex) == (0, 2)
    pft_lex = build_proto_form_truth(comp_lex, stress_system="lexical")
    assert pft_lex.stressed_syllable_index == 0
    assert pft_lex.stressed_vowel_index == 0
    assert pft_lex.stressed_syllable_indices == (0, 2)
    assert pft_lex.stressed_vowel_indices == (0, 2)

    comp_fin = _mk_form(
        [
            ("M_c1", MorphRole.COMPOUND_STEM, ("p", "a", "t", "a"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("k", "u", "l", "i"), False),
        ],
        boundaries=[(3, "+")],
        form_id="F_CMP_FIN",
        grammar=gram,
        stress_system="final",
    )
    pft_fin = build_proto_form_truth(comp_fin, stress_system="final")
    # Singular head stays rightmost (3 per SP-C1); plural tuples are sorted ascending superset (1, 3)
    assert pft_fin.stressed_syllable_index == 3
    assert pft_fin.stressed_vowel_index == 3
    assert pft_fin.stressed_syllable_indices == (1, 3)
    assert pft_fin.stressed_vowel_indices == (1, 3)

    # Stressless form -> singular None, plural ()
    comp_none = _mk_form(
        [("M_r", MorphRole.ROOT, ("p", "a", "t", "a"), False)],
        form_id="F_NO_STRESS",
        grammar=gram,
        stress_system="none",
    )
    pft_none = build_proto_form_truth(comp_none, stress_system="none")
    assert pft_none.stressed_syllable_index is None
    assert pft_none.stressed_vowel_index is None
    assert pft_none.stressed_syllable_indices == ()
    assert pft_none.stressed_vowel_indices == ()

    # Validator rejects unsorted / non-superset tuples while allowing legacy empty default ()
    legacy_ok = ProtoFormTruth.model_validate(
        {
            **pft_lex.model_dump(mode="python"),
            "stressed_syllable_indices": (),
            "stressed_vowel_indices": (),
        }
    )
    assert legacy_ok.stressed_syllable_index == 0
    with pytest.raises(ValueError, match="strictly sorted ascending"):
        ProtoFormTruth.model_validate(
            {**pft_lex.model_dump(mode="python"), "stressed_syllable_indices": (2, 0)}
        )
    with pytest.raises(ValueError, match="must belong to stressed_vowel_indices"):
        ProtoFormTruth.model_validate(
            {**pft_lex.model_dump(mode="python"), "stressed_vowel_indices": (1, 2)}
        )

    # Checked-in JSON schema includes both additive fields
    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "proto_lexicon_truth.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    pf_props = schema["$defs"]["ProtoFormTruth"]["properties"]
    assert "stressed_syllable_indices" in pf_props
    assert "stressed_vowel_indices" in pf_props


# ---------------------------------------------------------------------------
# End-to-End STANDARD seed=42 Runtime & Invariant Smoke Check
# ---------------------------------------------------------------------------


def test_iter13_standard_seed42_runtime_and_truth_invariants() -> None:
    """STANDARD seed=42 runs in < 15.0s and satisfies all Iter-13 truth invariants."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    t0 = time.perf_counter()
    bundle = simulate_family(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"STANDARD seed=42 took {elapsed:.2f}s (expected < 15.0s)"

    for pf in bundle.proto_lexicons.proto_forms:
        if pf.stressed_syllable_index is not None:
            assert pf.stressed_syllable_index in pf.stressed_syllable_indices
        if pf.stressed_vowel_index is not None:
            assert pf.stressed_vowel_index in pf.stressed_vowel_indices
        assert list(pf.stressed_syllable_indices) == sorted(set(pf.stressed_syllable_indices))
        assert list(pf.stressed_vowel_indices) == sorted(set(pf.stressed_vowel_indices))

    for rt in bundle.branch_rules.rules:
        if rt.operation == "registrogenesis_onset" and rt.explicit_mapping:
            assert rt.target_symbols, f"{rt.rule_id} missing target_symbols"
