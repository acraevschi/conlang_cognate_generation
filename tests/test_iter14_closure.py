"""Iteration-14 SynthPhylo Micro-Closure Tests (Opus `#340` Consensus).

Covers all Iter-14 SynthPhylo fixes:
- SP-1: `_compute_kept_marginal_segments` / `_recompute_replay_inventory` never demotes
  an inherited core phoneme into marginal on a `marginal -> core` merger (`ts > s`),
  while promoting a marginal phoneme to core when fed by a native core merger (`t > ts`).
- SP-2a: Shared `is_overt_nonlexicalized_affix_morph` helper applied across
  `classify_syllable_role`, `resolve_affix_tone`, `apply_intraword_tone_constraints`
  (affix pass, adjacent donor search, `LEFT_DOMINANT` sandhi anchor),
  `enforce_tone_domain_invariants`, `apply_coda_tonogenesis_to_form`,
  `apply_onset_registrogenesis_to_form`, and `_dock_tones_on_new_nuclei`.
- SP-2c: `_dock_tones_on_fused_toneless_syllables` deletes the bogus `ə/ɨ` skip in
  equipollent tonal systems (`ə - s i ʔ ⁴⁴ -> ə s i ʔ ⁴⁴` gets docked tone on `ə`)
  while keeping still-overt toneless affixes untouched during compound-only `+` fusion.
- SP-2d: `_extract_stem_form_from_paradigm` emits one replacement `BoundarySlot`
  (strongest dropped symbol: `'+'` over `'-'`) when stripping an inner morph between
  two kept spans drops both flanking boundaries; `_inflect_single_cell_spec` docks
  declared tones onto `early_fuse=True` boundary-less affixes in equipollent systems.
- SP-2e: `export/validator.py` enforces equipollent syllable tone completeness on
  `paradigms_truth` while exempting overt non-lexicalized affixes under `TONELESS`.
- SP-3: Four narrow plausibility guards in `is_articulatory_step_plausible` and
  `_rule_plausibility_and_context_multiplier`:
    1. Non-coronal oral stop (`p, pʰ, b, k, kʰ, g, q`) -> coronal rhotic (`r, ɾ, r̥, ɾ̥, ɹ, ɻ, ɽ`) ban.
    2. Obstruent voicing conditioned solely on `@stressed` (`p > b / _ @stressed`) ban.
    3. Pre-nasal (`_ $NASAL`) oral-stop affrication ban while protecting post-nasal `$NASAL _`
       (High German *Kampf/Pflanze/Minze*).
    4. `{ɸ, β} <-> {f, v}` adjacent-nasal-only conditioning ban.
"""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from conlang_cognate_generation.engine.simulator import (
    _compute_kept_marginal_segments,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import (
    _validate_iter3_truth_invariants,
    validate_bundle,
)
from conlang_cognate_generation.morphology.innovations import fuse_word_form_boundaries
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    _extract_stem_form_from_paradigm,
    _inflect_single_cell_spec,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    apply_coda_tonogenesis_to_form,
    apply_intraword_tone_constraints,
    apply_onset_registrogenesis_to_form,
    classify_syllable_role,
    is_overt_nonlexicalized_affix_morph,
    resolve_affix_tone,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _rule_plausibility_and_context_multiplier,
    apply_rule_to_form,
    is_articulatory_step_plausible,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    SandhiRegime,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    ParadigmTableTruth,
    ProtoLexiconTruthFile,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    InflectionalParadigm,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    WordForm,
)


def _mk_form(
    morph_specs: list[tuple[str, MorphRole, tuple[str, ...], bool]],
    *,
    boundaries: list[tuple[int, str]] = (),  # type: ignore[assignment]
    tones: list[tuple[int, str, str, tuple[str, ...]]] = (),  # type: ignore[assignment]
    form_id: str = "F_IT14",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    cell_id: str = "citation",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
    gloss_by_mid: dict[str, str] | None = None,
    etymon_by_mid: dict[str, str] | None = None,
) -> WordForm:
    morphs: list[Morph] = []
    slots: list[SegSlot] = []
    for mid, role, syms, lex in morph_specs:
        morphs.append(
            Morph(
                morph_id=mid,
                role=role,
                etymon_id=(etymon_by_mid or {}).get(mid, f"ETY_{mid}"),
                gloss=(gloss_by_mid or {}).get(mid),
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
            boundary_id=f"B_{form_id}_{i}",
            symbol=sym,  # type: ignore[arg-type]
            after_slot_index=after_idx,
            left_morph_id=slots[after_idx].morph_id,
            right_morph_id=slots[after_idx + 1].morph_id,
        )
        for i, (after_idx, sym) in enumerate(boundaries)
    )
    t_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{i}",
            targets=tgts,  # type: ignore[arg-type]
            docked_nucleus_slot_id=slots[slot_idx].slot_id,
            surface_chao=chao,
            tone_category=cat,
        )
        for i, (slot_idx, cat, chao, tgts) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=tuple(slots),
        boundaries=b_objs,
        morphs=tuple(morphs),
        tones=t_objs,
        etymon_id="ETY_ROOT_001",
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(), stress_system=stress_system)


# ---------------------------------------------------------------------------
# SP-1: Marginal-into-Core Merger Never Demotes Core Phonemes
# ---------------------------------------------------------------------------


def test_sp1_marginal_into_core_merger_preserves_core_and_promotes_core_fed() -> None:
    """SP-1: ts > s keeps inherited core 's' in core; t > ts promotes marginal 'ts' to core."""
    prev_core = {"p", "t", "k", "s", "m", "n", "a", "i", "o", "u"}
    prev_marginal = {"ts", "oː"}

    # 1. Marginal -> core consonant merger (ts > s): 's' MUST NOT enter kept_marginal!
    kept_1 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "t", "k", "s", "m", "n", "a", "i", "o", "u", "oː"},
        c_trans=[("ts", "s")],
    )
    assert "s" not in kept_1, "Marginal->core merger ts > s expelled inherited core 's' to marginal!"
    assert "oː" in kept_1

    # 2. Core -> marginal consonant merger (t > ts): 'ts' IS core_fed, so it promotes to core!
    kept_2 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "k", "s", "ts", "m", "n", "a", "i", "o", "u", "oː"},
        c_trans=[("t", "ts")],
    )
    assert "ts" not in kept_2, "Core->marginal merger t > ts failed to promote 'ts' to core!"
    assert "oː" in kept_2

    # 3. Marginal -> novel shift (ts > tʃ): 'tʃ' is neither prev_core nor core_fed -> stays marginal!
    kept_3 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "t", "k", "s", "tʃ", "m", "n", "a", "i", "o", "u", "oː"},
        c_trans=[("ts", "tʃ")],
    )
    assert kept_3 == {"tʃ", "oː"}

    # 4. Simultaneous core + marginal merger into novel segment (k > c, ts > c) -> promotes 'c' to core!
    kept_4 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "t", "c", "s", "m", "n", "a", "i", "o", "u", "oː"},
        c_trans=[("k", "c"), ("ts", "c")],
    )
    assert "c" not in kept_4

    # 5. Vowel marginal -> core (oː > o) and core -> marginal (u > oː) obey the exact same rule!
    kept_v1 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "t", "k", "s", "ts", "m", "n", "a", "i", "o", "u"},
        c_trans=[("oː", "o")],
    )
    assert "o" not in kept_v1
    assert "ts" in kept_v1

    kept_v2 = _compute_kept_marginal_segments(
        prev_core=prev_core,
        prev_marginal=prev_marginal,
        live_syms={"p", "t", "k", "s", "ts", "m", "n", "a", "i", "o", "oː"},
        c_trans=[("u", "oː")],
    )
    assert "oː" not in kept_v2


def test_sp1_fam07_seed20707_regression(tmp_path: Path) -> None:
    """SYNTH_V15_FAM_07 (HIGH_CONTACT_SPRACHBUND, seed=20707) simulates & validates cleanly."""
    cfg = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        family_id="SYNTH_V15_FAM_07",
        seed=20707,
    )
    bundle = simulate_family(cfg)
    exp = export_simulation_bundle(bundle, tmp_path / "fam07", export_paradigms=True)
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"FAM_07 validation errors: {rep.errors}"
    # Verify core vs marginal partition is disjoint at every node
    for nid, core_segs in bundle.proto_lexicons.node_inventories.items():
        marg_segs = set(bundle.proto_lexicons.node_marginal_inventories.get(nid, ()))
        assert not (set(core_segs) & marg_segs), f"Overlap at {nid}: {set(core_segs) & marg_segs}"


# ---------------------------------------------------------------------------
# SP-2a: Shared Overt-Affix Helper Across All Prosody & Rule Sites
# ---------------------------------------------------------------------------


def test_sp2a_overt_affix_helper_and_classify_syllable_role() -> None:
    """is_overt_nonlexicalized_affix_morph keys on role + not lexicalized + stem-facing '-' boundary."""
    pcfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)

    # Overt prefix w i - w a
    overt_pre = _mk_form(
        [
            ("M_pre", MorphRole.PREFIX, ("w", "i"), False),
            ("M_rt", MorphRole.ROOT, ("w", "a"), False),
        ],
        boundaries=[(1, "-")],
        form_id="F_OVERT_PRE",
    )
    assert is_overt_nonlexicalized_affix_morph(overt_pre, "M_pre") is True
    assert is_overt_nonlexicalized_affix_morph(overt_pre, "M_rt") is False
    assert classify_syllable_role(overt_pre, overt_pre.syllables[0], 2, 0, pcfg)[1] is True

    # Fused prefix w i w a (lexicalized=True, no '-')
    fused_pre = _mk_form(
        [
            ("M_pre", MorphRole.PREFIX, ("w", "i"), True),
            ("M_rt", MorphRole.ROOT, ("w", "a"), False),
        ],
        boundaries=[],
        form_id="F_FUSED_PRE",
    )
    assert is_overt_nonlexicalized_affix_morph(fused_pre, "M_pre") is False
    assert classify_syllable_role(fused_pre, fused_pre.syllables[0], 2, 0, pcfg)[1] is False

    # Boundary-dropped inner suffix k oː m t u - n oː (t u has lexicalized=False, NO '-' before it!)
    dropped_inner = _mk_form(
        [
            ("M_rt", MorphRole.ROOT, ("k", "oː", "m"), False),
            ("M_tu", MorphRole.SUFFIX, ("t", "u"), False),
            ("M_no", MorphRole.SUFFIX, ("n", "oː"), False),
        ],
        boundaries=[(4, "-")],
        form_id="F_DROP_INNER",
    )
    assert is_overt_nonlexicalized_affix_morph(dropped_inner, "M_tu") is False
    assert is_overt_nonlexicalized_affix_morph(dropped_inner, "M_no") is True

    # Compound stem always False
    comp = _mk_form(
        [
            ("M_r1", MorphRole.ROOT, ("p", "a"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("t", "a"), False),
        ],
        boundaries=[(1, "+")],
        form_id="F_COMP",
    )
    assert is_overt_nonlexicalized_affix_morph(comp, "M_c2") is False


def test_sp2a_left_dominant_sandhi_and_registrogenesis_and_coda_tonogenesis() -> None:
    """SP-2a: Fused prefixes anchor LEFT_DOMINANT sandhi, undergo registrogenesis & coda tonogenesis."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    pcfg = ProsodyToneConfig(
        stress_system="none",
        max_targets_per_tbu=2,
        keep_reduced_presyllables_toneless=True,
        enforce_ocp_and_sandhi=True,
    )
    tmap_ld = {"A": "³³", "B": "⁵⁵", "C": "¹¹"}
    inv_ld = PhonemeInventory(
        consonants=("w", "t", "s", "p", "v", "f", "ʔ"),
        vowels=("i", "a", "o", "e", "ə"),
        is_tonal=True,
        tone_categories=("A", "B", "C"),
        tone_realization_map=tmap_ld,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.LEFT_DOMINANT,
    )

    # 1. LEFT_DOMINANT sandhi anchor (CONCEPT_074): fused prefix w i ³³ w a ⁵⁵ t o s ⁵⁵ - p e
    #    anchors on syllable 0 (w i ³³), spreading terminal level ³³ onto w a and neutralizing t o s to ¹¹.
    fused_074 = _mk_form(
        [
            ("M_wi", MorphRole.PREFIX, ("w", "i"), True),
            ("M_rt", MorphRole.ROOT, ("w", "a", "t", "o", "s"), False),
            ("M_pe", MorphRole.SUFFIX, ("p", "e"), False),
        ],
        boundaries=[(6, "-")],
        tones=[
            (1, "A", "³³", ("M",)),
            (3, "B", "⁵⁵", ("H",)),
            (5, "B", "⁵⁵", ("H",)),
        ],
        form_id="F_C074_FUSED",
        grammar=gram,
    )
    out_fused, _ = apply_intraword_tone_constraints(fused_074, inv_ld, pcfg, grammar=gram)
    t_by_nuc_f = {t.docked_nucleus_slot_id: t.surface_chao for t in out_fused.tones}
    assert t_by_nuc_f[out_fused.syllables[0].nucleus_slot_ids[0]] == "³³"
    assert t_by_nuc_f[out_fused.syllables[1].nucleus_slot_ids[0]] == "³³"
    assert t_by_nuc_f[out_fused.syllables[2].nucleus_slot_ids[0]] == "¹¹"
    assert out_fused.syllables[3].nucleus_slot_ids[0] not in t_by_nuc_f  # overt '- p e' stays toneless

    # By contrast, overt prefix w i ³³ - w a ⁵⁵ t o s ¹¹ under STEM_SPREAD skips overt w i as anchor!
    inv_ld_spread = inv_ld.with_tonal_state(
        is_tonal=True,
        tone_categories=("A", "B", "C"),
        tone_realization_map=tmap_ld,
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.STEM_SPREAD,
        sandhi_regime=SandhiRegime.LEFT_DOMINANT,
    )
    overt_074 = _mk_form(
        [
            ("M_wi", MorphRole.PREFIX, ("w", "i"), False),
            ("M_rt", MorphRole.ROOT, ("w", "a", "t", "o", "s"), False),
        ],
        boundaries=[(1, "-")],
        tones=[
            (1, "C", "¹¹", ("L",)),
            (3, "B", "⁵⁵", ("H",)),
            (5, "C", "¹¹", ("L",)),
        ],
        form_id="F_C074_OVERT",
        grammar=gram,
    )
    out_overt, _ = apply_intraword_tone_constraints(overt_074, inv_ld_spread, pcfg, grammar=gram)
    t_by_nuc_o = {t.docked_nucleus_slot_id: t.surface_chao for t in out_overt.tones}
    # Anchor is w a (⁵⁵), so t o s becomes ⁵⁵ (NOT ¹¹)!
    assert t_by_nuc_o[out_overt.syllables[1].nucleus_slot_ids[0]] == "⁵⁵"
    assert t_by_nuc_o[out_overt.syllables[2].nucleus_slot_ids[0]] == "⁵⁵"

    # 2. Onset registrogenesis (FAM_02 #2): fused voiced prefix v i ³³ w a ³³ splits register on v i!
    reg_tmap = {"A1": "⁵⁵", "A2": "²¹"}
    fused_reg = _mk_form(
        [
            ("M_vi", MorphRole.PREFIX, ("v", "i"), True),
            ("M_wa", MorphRole.ROOT, ("p", "a"), False),
        ],
        boundaries=[],
        tones=[(1, "A", "³³", ("M",)), (3, "A", "³³", ("M",))],
        form_id="F_REG_FUSED",
        grammar=gram,
    )
    out_reg_f, _, _ = apply_onset_registrogenesis_to_form(
        fused_reg,
        tone_map=reg_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    reg_tones_f = {t.docked_nucleus_slot_id: (t.tone_category, t.surface_chao) for t in out_reg_f.tones}
    assert out_reg_f.slots[0].symbol == "f"  # v devoiced
    assert reg_tones_f[out_reg_f.syllables[0].nucleus_slot_ids[0]] == ("A2", "²¹")
    assert reg_tones_f[out_reg_f.syllables[1].nucleus_slot_ids[0]] == ("A1", "⁵⁵")

    # Overt prefix v i ³³ - p a ³³ skips register split (and is stripped under TONELESS policy)!
    overt_reg = _mk_form(
        [
            ("M_vi", MorphRole.PREFIX, ("v", "i"), False),
            ("M_wa", MorphRole.ROOT, ("p", "a"), False),
        ],
        boundaries=[(1, "-")],
        tones=[(1, "A", "³³", ("M",)), (3, "A", "³³", ("M",))],
        form_id="F_REG_OVERT",
        grammar=gram,
    )
    out_reg_o, _, _ = apply_onset_registrogenesis_to_form(
        overt_reg,
        tone_map=reg_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
    )
    reg_tones_o = {t.docked_nucleus_slot_id: (t.tone_category, t.surface_chao) for t in out_reg_o.tones}
    assert out_reg_o.syllables[0].nucleus_slot_ids[0] not in reg_tones_o
    assert reg_tones_o[out_reg_o.syllables[1].nucleus_slot_ids[0]] == ("A1", "⁵⁵")

    # 3. Coda tonogenesis: fused prefix p a ʔ t ə p a gets tone B on p a (and equipollent ə gets tone A)
    coda_tmap = {"A": "³³", "B": "⁵⁵", "C": "²¹", "D": "⁴⁴"}
    fused_coda = _mk_form(
        [
            ("M_pre", MorphRole.PREFIX, ("p", "a", "ʔ"), True),
            ("M_rt", MorphRole.ROOT, ("t", "ə", "p", "a"), False),
        ],
        boundaries=[],
        form_id="F_CODA_FUSED",
        grammar=gram,
    )
    out_coda, _, _ = apply_coda_tonogenesis_to_form(
        fused_coda,
        tone_map=coda_tmap,
        prosody_cfg=pcfg,
        grammar=gram,
        target_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    coda_tones = {t.docked_nucleus_slot_id: t.tone_category for t in out_coda.tones}
    assert len(coda_tones) == 3  # p a (B), t ə (A), p a (A)
    assert coda_tones[out_coda.syllables[0].nucleus_slot_ids[0]] == "B"
    assert coda_tones[out_coda.syllables[1].nucleus_slot_ids[0]] == "A"

    # 4. resolve_affix_tone: fused prefix counts as root_toned donor for an outer overt prefix!
    fused_stem_donor = _mk_form(
        [
            ("M_fpre", MorphRole.PREFIX, ("w", "i"), True),
            ("M_rt", MorphRole.ROOT, ("p", "a"), False),
        ],
        boundaries=[],
        tones=[(1, "B", "⁵⁵", ("H",)), (3, "C", "¹¹", ("L",))],
        form_id="F_DONOR",
        grammar=gram,
    )
    res_donor = resolve_affix_tone(
        fused_stem_donor,
        MorphRole.PREFIX,
        inv_ld_spread,
        pcfg,
        grammar=gram,
    )
    assert res_donor is not None and res_donor[1] == "⁵⁵"


def test_sp2a_epenthesis_docks_tone_inside_fused_prefix_concept067() -> None:
    """SP-2a/b (FAM_02 #4b CONCEPT_067): epenthetic u inside fused prefix 'o p' gets docked tone."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    pcfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    inv = PhonemeInventory(
        consonants=("p", "n", "t"),
        vowels=("o", "u", "a"),
        is_tonal=True,
        tone_categories=("A", "B"),
        tone_realization_map={"A": "²²", "B": "⁵⁵"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.NONE,
    )
    ep_rule = ExecutableSoundRule(
        rule_id="R_EP_U",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="u",
        insert_side="after",
    )

    # Fused prefix o p + root n a -> epenthetic u inherits M_op (lexicalized=True, no '-')
    fused_067 = _mk_form(
        [
            ("M_op", MorphRole.PREFIX, ("o", "p"), True),
            ("M_na", MorphRole.ROOT, ("n", "a"), False),
        ],
        boundaries=[],
        tones=[(0, "A", "²²", ("L",)), (3, "B", "⁵⁵", ("H",))],
        form_id="F_C067_FUSED",
        grammar=gram,
    )
    out_f, _, applied_f = apply_rule_to_form(
        fused_067,
        ep_rule,
        grammar=gram,
        prosody_cfg=pcfg,
        inventory=inv,
    )
    assert applied_f is True
    assert len(out_f.syllables) == 3
    docked_f = {t.docked_nucleus_slot_id for t in out_f.tones if t.surface_chao}
    assert all(s.nucleus_slot_ids[0] in docked_f for s in out_f.syllables), (
        f"Epenthetic u inside fused prefix left toneless: {out_f.serialize_tokens()}"
    )

    # Overt prefix o p - n a under TONELESS: epenthetic u inside overt prefix stays toneless!
    overt_067 = _mk_form(
        [
            ("M_op", MorphRole.PREFIX, ("o", "p"), False),
            ("M_na", MorphRole.ROOT, ("n", "a"), False),
        ],
        boundaries=[(1, "-")],
        tones=[(3, "B", "⁵⁵", ("H",))],
        form_id="F_C067_OVERT",
        grammar=gram,
    )
    out_o, _, applied_o = apply_rule_to_form(
        overt_067,
        ep_rule,
        grammar=gram,
        prosody_cfg=pcfg,
        inventory=inv,
    )
    assert applied_o is True
    docked_o = {t.docked_nucleus_slot_id for t in out_o.tones if t.surface_chao}
    # Only root 'a' is toned; overt toneless prefix vowels stay toneless
    slot_by_id_o = {s.slot_id: s for s in out_o.slots}
    for s in out_o.syllables:
        nid = s.nucleus_slot_ids[0]
        if slot_by_id_o[nid].morph_id == "M_op":
            assert nid not in docked_o
        else:
            assert nid in docked_o


# ---------------------------------------------------------------------------
# SP-2c: Equipollent Boundary Fusion Docks Tone on Open Non-Final ə / ɨ
# ---------------------------------------------------------------------------


def test_sp2c_equipollent_fusion_docks_tone_on_schwa_and_skips_still_overt_toneless() -> None:
    """SP-2c (CONCEPT_024): fusing ə - s i ʔ ⁴⁴ docks tone on ə; '+'-only fusion preserves overt '-' toneless."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("s", "ʔ", "p", "k"),
        vowels=("ə", "i", "e", "a"),
        is_tonal=True,
        tone_categories=("A", "D"),
        tone_realization_map={"A": "³³", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        checked_tone_categories=("D",),
    )

    # 1. ə - s i ʔ ⁴⁴ -> ə ³³ s i ʔ ⁴⁴ (0 toneless syllables!)
    form_024 = _mk_form(
        [
            ("M_pre", MorphRole.PREFIX, ("ə",), False),
            ("M_rt", MorphRole.ROOT, ("s", "i", "ʔ"), False),
        ],
        boundaries=[(0, "-")],
        tones=[(2, "D", "⁴⁴", ("H",))],
        form_id="F_C024",
        grammar=gram,
    )
    fused_024, removed = fuse_word_form_boundaries(
        form_024,
        boundary_symbol="-",
        new_form_id="F_C024_FUSED",
        inventory=inv,
        grammar=gram,
    )
    assert len(removed) == 1
    assert not fused_024.boundaries
    docked = {t.docked_nucleus_slot_id: t.surface_chao for t in fused_024.tones}
    assert len(fused_024.syllables) == 2
    assert fused_024.syllables[0].nucleus_slot_ids[0] in docked, (
        f"Fused schwa left toneless in equipollent system: {fused_024.serialize_tokens()}"
    )
    assert docked[fused_024.syllables[0].nucleus_slot_ids[0]] == "³³"
    assert docked[fused_024.syllables[1].nucleus_slot_ids[0]] == "⁴⁴"

    # 2. '+'-only fusion on k a ³³ + p a ³³ - p e leaves overt '- p e' toneless!
    comp_form = _mk_form(
        [
            ("M_r1", MorphRole.ROOT, ("k", "a"), False),
            ("M_r2", MorphRole.COMPOUND_STEM, ("p", "a"), False),
            ("M_pe", MorphRole.SUFFIX, ("p", "e"), False),
        ],
        boundaries=[(1, "+"), (3, "-")],
        tones=[(1, "A", "³³", ("M",)), (3, "A", "³³", ("M",))],
        form_id="F_CMP_PLUS",
        grammar=gram,
    )
    fused_plus, _ = fuse_word_form_boundaries(
        comp_form,
        boundary_symbol="+",
        new_form_id="F_CMP_PLUS_FUSED",
        inventory=inv,
        grammar=gram,
    )
    assert len(fused_plus.boundaries) == 1 and fused_plus.boundaries[0].symbol == "-"
    docked_p = {t.docked_nucleus_slot_id for t in fused_plus.tones}
    assert fused_plus.syllables[2].nucleus_slot_ids[0] not in docked_p


# ---------------------------------------------------------------------------
# SP-2d: _extract_stem_form_from_paradigm Replacement Boundary + early_fuse Tone
# ---------------------------------------------------------------------------


def test_sp2d_extract_stem_preserves_boundary_on_inner_suffix_strip_and_early_fuse_docks_tone() -> None:
    """SP-2d: inner suffix strip preserves '-' (or '+' if stronger) and early_fuse docks tone."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    # 1. k oː m ¹¹ - a n - t u where inner '- a n' (ETY_AFFIX_OLD_CIT) is stripped and 't u' is kept
    cit_form = _mk_form(
        [
            ("M_rt", MorphRole.ROOT, ("k", "oː", "m"), False),
            ("M_in", MorphRole.SUFFIX, ("a", "n"), False),
            ("M_tu", MorphRole.SUFFIX, ("t", "u"), False),
        ],
        boundaries=[(2, "-"), (4, "-")],
        tones=[(1, "A", "¹¹", ("L",))],
        form_id="F_C056",
        concept_id="CONCEPT_056",
        cell_id="nom_sg",
        grammar=gram,
        gloss_by_mid={"M_in": "nom_sg", "M_tu": "deriv"},
        etymon_by_mid={"M_in": "ETY_AFFIX_OLD_NOM", "M_tu": "ETY_DERIV_TU"},
    )
    par = InflectionalParadigm(
        paradigm_id="PAR_C056",
        variety_id="N00",
        concept_id="CONCEPT_056",
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        stem_etymon_id="ETY_ROOT_001",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmCell(cell_id="nom_sg", is_citation=True, form=cit_form),
        ),
    )
    old_tmpl = ParadigmTemplate(
        template_id="TMPL_OLD",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(
                cell_id="nom_sg",
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_OLD_NOM",
                segments=("a", "n"),
            ),
        ),
    )
    stem = _extract_stem_form_from_paradigm(par, old_tmpl)
    assert stem is not None
    assert [s.symbol for s in stem.slots] == ["k", "oː", "m", "t", "u"]
    assert len(stem.boundaries) == 1
    b0 = stem.boundaries[0]
    assert b0.symbol == "-"
    assert b0.after_slot_index == 2
    assert b0.left_morph_id == "M_rt"
    assert b0.right_morph_id == "M_tu"
    assert is_overt_nonlexicalized_affix_morph(stem, "M_tu") is True

    # 2. Strongest dropped symbol ('+' over '-'): k oː m ¹¹ - a n + p a ⁵⁵ -> k oː m ¹¹ + p a ⁵⁵
    cit_comp = _mk_form(
        [
            ("M_rt", MorphRole.ROOT, ("k", "oː", "m"), False),
            ("M_in", MorphRole.SUFFIX, ("a", "n"), False),
            ("M_c2", MorphRole.COMPOUND_STEM, ("p", "a"), False),
        ],
        boundaries=[(2, "-"), (4, "+")],
        tones=[(1, "A", "¹¹", ("L",)), (6, "B", "⁵⁵", ("H",))],
        form_id="F_C056_PLUS",
        concept_id="CONCEPT_056",
        cell_id="nom_sg",
        grammar=gram,
        gloss_by_mid={"M_in": "nom_sg"},
        etymon_by_mid={"M_in": "ETY_AFFIX_OLD_NOM"},
    )
    par_comp = InflectionalParadigm(
        paradigm_id="PAR_C056_PLUS",
        variety_id="N00",
        concept_id="CONCEPT_056",
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        stem_etymon_id="ETY_ROOT_001",
        citation_cell_id="nom_sg",
        cells=(ParadigmCell(cell_id="nom_sg", is_citation=True, form=cit_comp),),
    )
    stem_comp = _extract_stem_form_from_paradigm(par_comp, old_tmpl)
    assert stem_comp is not None
    assert len(stem_comp.boundaries) == 1
    assert stem_comp.boundaries[0].symbol == "+"
    assert stem_comp.boundaries[0].after_slot_index == 2

    # 3. early_fuse=True in equipollent OMNISYLLABIC_CONTOUR + TONELESS docks valid tone (smooth & checked)
    base_stem = _mk_form(
        [("M_rt", MorphRole.ROOT, ("ʔ", "u"), False)],
        tones=[(1, "A", "¹¹", ("L",))],
        form_id="F_BASE_EF",
        grammar=gram,
    )
    tmap_ef = {"A": "¹¹", "C": "³³", "D": "⁴⁴"}
    spec_smooth = ParadigmAffixSpec(
        cell_id="gen_sg",
        is_citation=False,
        role=MorphRole.SUFFIX,
        etymon_id="ETY_AFFIX_GEN",
        segments=("g", "e"),
        early_fuse=True,
    )
    cell_ef_smooth = _inflect_single_cell_spec(
        base_stem,
        spec_smooth,
        target_variety="N00",
        target_concept="CONCEPT_001",
        base_prefix="F_EF_SM",
        eff_policy=AffixTonePolicy.TONELESS,
        eff_tone_map=tmap_ef,
        eff_checked=("D",),
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        grammar=gram,
    )
    ef_sm_syl = syllabify_word(cell_ef_smooth.form, grammar=gram)
    assert not ef_sm_syl.boundaries
    docked_sm = {t.docked_nucleus_slot_id: t.tone_category for t in ef_sm_syl.tones}
    assert len(docked_sm) == 2
    assert docked_sm[ef_sm_syl.syllables[1].nucleus_slot_ids[0]] in ("A", "C")

    spec_chk = ParadigmAffixSpec(
        cell_id="loc_sg",
        is_citation=False,
        role=MorphRole.SUFFIX,
        etymon_id="ETY_AFFIX_LOC",
        segments=("t", "i", "k"),
        early_fuse=True,
    )
    cell_ef_chk = _inflect_single_cell_spec(
        base_stem,
        spec_chk,
        target_variety="N00",
        target_concept="CONCEPT_001",
        base_prefix="F_EF_CHK",
        eff_policy=AffixTonePolicy.TONELESS,
        eff_tone_map=tmap_ef,
        eff_checked=("D",),
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        grammar=gram,
    )
    ef_chk_syl = syllabify_word(cell_ef_chk.form, grammar=gram)
    docked_chk = {t.docked_nucleus_slot_id: t.tone_category for t in ef_chk_syl.tones}
    assert docked_chk[ef_chk_syl.syllables[1].nucleus_slot_ids[0]] == "D"


# ---------------------------------------------------------------------------
# SP-2e: Validator Equipollent Tone Completeness (Exempting Overt Toneless Affixes)
# ---------------------------------------------------------------------------


def test_sp2e_validator_equipollent_tone_completeness() -> None:
    """SP-2e: validator catches toneless stem/fused syllables while exempting overt TONELESS affixes."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    def _run_check(
        form: WordForm,
        *,
        domain: ToneDomain = ToneDomain.OMNISYLLABIC_CONTOUR,
        tmap: dict[str, str] | None = None,
        affix_policy: str = "toneless",
    ) -> list[str]:
        eff_tmap = tmap if tmap is not None else {"A": "³³", "D": "⁴⁴"}
        proto = ProtoLexiconTruthFile(
            family_id="TEST_SP2E",
            dataset_id="TEST_SP2E",
            root_node_id="N00",
            newick="(L01:1.0)N00;",
            node_tone_realizations={"L01": eff_tmap},
            node_tone_regimes={"L01": ToneRegime.COMPLEX},
            node_tone_domains={"L01": domain},
            node_tone_constraint_configs={"L01": {"affix_tone_policy": affix_policy}},
        )
        pars = ParadigmTableTruth(
            family_id="TEST_SP2E",
            morphology_profile=MorphologyProfile.AGGLUTINATIVE,
            paradigms=(
                InflectionalParadigm(
                    paradigm_id="PAR_L01",
                    variety_id="L01",
                    concept_id="CONCEPT_001",
                    pos=PartOfSpeech.NOUN,
                    class_id="cls_major",
                    stem_etymon_id="ETY_ROOT_001",
                    citation_cell_id="citation",
                    cells=(ParadigmCell(cell_id="citation", is_citation=True, form=form),),
                ),
            ),
        )
        errs: list[str] = []
        _validate_iter3_truth_invariants(
            proto_lex_truth=proto,
            paradigms_truth=pars,
            events_truth=None,
            traces_truth=None,
            leaf_form_rows=(),
            errors=errs,
            is_golden_fixture=False,
        )
        return errs

    # 1. Valid: toned stem + overt non-lexicalized toneless suffix (...k - u) under TONELESS
    valid_overt = _mk_form(
        [
            ("M_rt", MorphRole.ROOT, ("p", "a", "k"), False),
            ("M_su", MorphRole.SUFFIX, ("u",), False),
        ],
        boundaries=[(2, "-")],
        tones=[(1, "D", "⁴⁴", ("H",))],
        form_id="F_L01_VALID",
        variety_id="L01",
        grammar=gram,
    )
    assert _run_check(valid_overt, affix_policy="toneless") == []

    # 2. Invalid: same overt toneless suffix when affix_tone_policy == "default_low"
    errs_non_toneless = _run_check(valid_overt, affix_policy="default_low")
    assert any("toneless non-exempt syllable" in e for e in errs_non_toneless)

    # 3. Invalid: fused/lexicalized affix left toneless even under TONELESS policy!
    bad_fused = _mk_form(
        [
            ("M_rt", MorphRole.ROOT, ("p", "a", "k"), False),
            ("M_su", MorphRole.SUFFIX, ("u",), True),
        ],
        boundaries=[],
        tones=[(1, "D", "⁴⁴", ("H",))],
        form_id="F_L01_BAD_FUSED",
        variety_id="L01",
        grammar=gram,
    )
    errs_fused = _run_check(bad_fused, affix_policy="toneless")
    assert any("toneless non-exempt syllable" in e for e in errs_fused)

    # 4. Invalid: toneless stem syllable in equipollent system
    bad_stem = _mk_form(
        [("M_rt", MorphRole.ROOT, ("p", "ə", "t", "a"), False)],
        tones=[(3, "A", "³³", ("M",))],
        form_id="F_L01_BAD_STEM",
        variety_id="L01",
        grammar=gram,
    )
    errs_stem = _run_check(bad_stem, affix_policy="toneless")
    assert any("toneless non-exempt syllable" in e for e in errs_stem)

    # 5. Valid: privative H/Ø (non-equipollent) allows toneless stem syllables!
    priv_stem = _mk_form(
        [("M_rt", MorphRole.ROOT, ("p", "ə", "t", "a"), False)],
        tones=[(3, "H", "⁵", ("H",))],
        form_id="F_L01_PRIV_STEM",
        variety_id="L01",
        grammar=gram,
    )
    assert (
        _run_check(
            priv_stem,
            domain=ToneDomain.SYLLABLE_PRIVATIVE,
            tmap={"H": "⁵"},
            affix_policy="toneless",
        )
        == []
    )


# ---------------------------------------------------------------------------
# SP-3: Four Narrow Plausibility Guards (Protecting High German $NASAL _!)
# ---------------------------------------------------------------------------


def test_sp3_four_narrow_plausibility_guards() -> None:
    """SP-3.1..3.4 exact pass/fail matrix in is_articulatory_step_plausible & feature-delta mirror."""
    nasal = {"syllabic": "-", "sonorant": "+", "nasal": "+"}
    vowel = {"syllabic": "+"}
    front_v = {"syllabic": "+", "back": "-"}
    inv = PhonemeInventory(
        consonants=("p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "g", "q", "r", "ɾ", "ɸ", "β", "f", "v", "m", "n", "pf", "ts"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # SP-3.1: Non-coronal oral stop -> coronal rhotic ban
    for src, dst in (
        ("kʰ", "r"),
        ("k", "r"),
        ("p", "ɾ"),
        ("pʰ", "r̥"),
        ("b", "ɾ̥"),
        ("g", "ɹ"),
        ("q", "ɽ"),
        ("k", "ɻ"),
    ):
        assert is_articulatory_step_plausible(src, dst) is False, f"{src} > {dst} should be banned"
        assert is_articulatory_step_plausible(src, dst, left_ctx=vowel, right_ctx=vowel) is False
    # Coronal rhotacism stays legal
    assert is_articulatory_step_plausible("t", "ɾ", left_ctx=vowel, right_ctx=vowel) is True
    assert is_articulatory_step_plausible("d", "r", left_ctx=vowel, right_ctx=vowel) is True
    # Existing guards on n > r, ɢ > ʀ, ʁ > ʀ remain False (never loosened)
    assert is_articulatory_step_plausible("n", "r") is False
    assert is_articulatory_step_plausible("ɢ", "ʀ") is False
    assert is_articulatory_step_plausible("ʁ", "ʀ") is False

    # SP-3.2: Obstruent voicing conditioned solely on @stressed ban
    assert is_articulatory_step_plausible("p", "b", syllable_pos="stressed") is False
    assert is_articulatory_step_plausible("p", "b", stress_cond="stressed") is False
    assert is_articulatory_step_plausible("k", "g", syllable_pos="stressed") is False
    # @unstressed, Verner, V_V, and N_ stay 100% legal!
    assert is_articulatory_step_plausible("p", "b", syllable_pos="unstressed") is True
    assert is_articulatory_step_plausible("p", "b", left_ctx=vowel, right_ctx=vowel) is True
    assert is_articulatory_step_plausible("p", "b", left_ctx=nasal) is True
    assert is_articulatory_step_plausible("p", "b", left_ctx={"syllabic": "+", "_stressed": "-"}) is True
    # Feature-delta mirror
    bad_voice_delta = ExecutableSoundRule(
        rule_id="R_SP32_DELTA",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "-"},
        feature_delta={"voice": "+"},
        syllable_position="stressed",
    )
    assert _rule_plausibility_and_context_multiplier(bad_voice_delta, inv) == 0.0

    # SP-3.3: Pre-nasal (_ $NASAL) oral-stop affrication ban — PROTECT post-nasal $NASAL _!
    assert is_articulatory_step_plausible("p", "pf", right_ctx=nasal) is False
    assert is_articulatory_step_plausible("t", "ts", right_ctx=nasal) is False
    # Post-nasal $NASAL _ (High German Kampf/Pflanze/Minze), # _, @stressed, _ front, uncond stay LEGAL!
    assert is_articulatory_step_plausible("p", "pf", left_ctx=nasal) is True
    assert is_articulatory_step_plausible("t", "ts", left_ctx=nasal) is True
    assert is_articulatory_step_plausible("p", "pf", syllable_pos="word_initial") is True
    assert is_articulatory_step_plausible("p", "pf", syllable_pos="stressed") is True
    assert is_articulatory_step_plausible("t", "ts", right_ctx=front_v) is True
    assert is_articulatory_step_plausible("p", "pf") is True
    # Feature-delta mirror
    bad_aff_delta = ExecutableSoundRule(
        rule_id="R_SP33_DELTA",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-"},
        feature_delta={"delayed_release": "+"},
        right_context_predicate=nasal,
    )
    assert _rule_plausibility_and_context_multiplier(bad_aff_delta, inv) == 0.0
    ok_aff_postnasal = ExecutableSoundRule(
        rule_id="R_SP33_OK",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "delayed_release": "-"},
        feature_delta={"delayed_release": "+"},
        left_context_predicate=nasal,
    )
    assert _rule_plausibility_and_context_multiplier(ok_aff_postnasal, inv) > 0.0

    # SP-3.4: {ɸ, β} <-> {f, v} adjacent-nasal-only ban
    for src, dst in (("β", "v"), ("v", "β"), ("ɸ", "f"), ("f", "ɸ")):
        assert is_articulatory_step_plausible(src, dst, right_ctx=nasal) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal) is False
        assert is_articulatory_step_plausible(src, dst, left_ctx=nasal, right_ctx=nasal) is False
        assert is_articulatory_step_plausible(src, dst) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=vowel, right_ctx=vowel) is True
        assert is_articulatory_step_plausible(src, dst, syllable_pos="word_initial") is True
    # Feature-delta mirror for bilabial->labiodental stridency shift / _ $NASAL
    bad_lab_fric_delta = ExecutableSoundRule(
        rule_id="R_SP34_DELTA",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "continuant": "+", "sonorant": "-"},
        feature_delta={"strident": "+"},
        right_context_predicate=nasal,
    )
    assert _rule_plausibility_and_context_multiplier(bad_lab_fric_delta, inv) == 0.0


# ---------------------------------------------------------------------------
# End-to-End STANDARD seed=42 Runtime & Validation Smoke Check
# ---------------------------------------------------------------------------


def test_iter14_standard_seed42_runtime_and_validation(tmp_path: Path) -> None:
    """STANDARD seed=42 completes in < 15.0s and passes full validate_bundle (including SP-2e)."""
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=42)
    t0 = time.perf_counter()
    bundle = simulate_family(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"STANDARD seed=42 took {elapsed:.2f}s (expected < 15.0s)"

    exp = export_simulation_bundle(bundle, tmp_path / "std42", export_paradigms=True)
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"STANDARD seed=42 validation failed: {rep.errors}"
