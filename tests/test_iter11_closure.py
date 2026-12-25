"""Iteration-11 SynthPhylo Closure Tests (`SP-A1..A4`, `CR-B2`, `CR-B4`).

Verifies every Iter-11 `#322` consensus invariant:
1. `SP-A1`: Nasal-assimilation delta normalization & place preservation (voiced nasals,
   postalveolar/palatal -> `ɲ` never `ɳ`, retroflex -> `ɳ`, coronal -> `n`, labial -> `m`,
   velar -> `ŋ`, uvular -> `ɴ`, laryngeals excluded, `[-nasal]->[+nasal,-voice]` backstop
   keeping nasal devoicing `m > m̥ / _ #` and affricate `tʃ > ɲ / _ $NASAL` legal).
2. `SP-A2`: Ban `@unstressed`-only consonant fortition (`r > d`, `j > dʒ`, `ð > d`, `β > b`)
   while keeping triggered (`N _`), `@stressed`, `# _`, and devoicing/lenition legal.
3. `SP-A3`: Checked-tone merger partition (`len(checked_set) >= 2` excludes mixed pairs;
   `len(checked_set) == 1` collapses cleanly with 0 snap-backs) + complete committed
   tone-constraint `DerivationEdge` tracing + validator duplicate `edge_id` & `EVT_TDRIFT` checks.
4. `SP-A4`: Synonym (`citation_forms[1:]`) & non-citation paradigm cell segments included in
   `sample_next_sound_rule` compilation (`live_c`, `live_v`, `active_segs_for_dsl_t`).
5. `CR-B2`: Citation-scoped `RuleExtensionRecord` (`citation_affected_concept_ids`,
   `citation_extension_triples` with independent `seen` set) and `COMP_LEN`/`COAL` sub-edge dedup.
6. `CR-B4`: Self-contained `TONOGENESIS_CODA` (`& AFFIX_TONE:=toneless`) & `REGISTROGENESIS_ONSET`
   (`& TONE_SPLIT_H:={...} & TONE_SPLIT_L:={...}`) DSL clauses + 14-key
   `node_tone_constraint_configs` on `ProtoLexiconTruthFile` & `tone_constraint_config_json` in events.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _apply_rule_to_lexicon,
    _apply_tone_drift_map_to_lexicon,
    _extract_form_rule_extension_triples,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.prosody import (
    apply_onset_registrogenesis_to_form,
    apply_tone_merger,
    build_registrogenesis_tone_split_maps,
    build_tone_constraint_config,
    resolve_floating_tones_on_deletion,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _resolve_series_delta_mapping,
    _resolve_substitute_symbol,
    _rule_plausibility_and_context_multiplier,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
    sample_next_sound_rule,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors import load_bundled_priors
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
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    WordForm,
)


def _make_word_form(
    form_id: str,
    symbols: list[str],
    *,
    concept_id: str = "CONCEPT_001",
    variety_id: str = "N00",
    tones: tuple[ToneAuto, ...] = (),
    morphs: tuple[Morph, ...] | None = None,
    boundaries: tuple[BoundarySlot, ...] = (),
    slot_morph_ids: list[str] | None = None,
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "penultimate",
) -> WordForm:
    mid_default = f"M_{form_id}_root"
    eff_morphs = morphs or (
        Morph(morph_id=mid_default, role=MorphRole.ROOT, etymon_id=f"ETY_{concept_id}"),
    )
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=(slot_morph_ids[i] if slot_morph_ids else eff_morphs[0].morph_id),
        )
        for i, sym in enumerate(symbols)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        boundaries=boundaries,
        morphs=eff_morphs,
        tones=tones,
        etymon_id=f"ETY_{concept_id}",
    )
    return syllabify_word(
        wf,
        grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=2),
        stress_system=stress_system,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. SP-A1: Nasal-Assimilation Delta Normalization & Place Preservation
# ---------------------------------------------------------------------------


def test_sp_a1_nasal_assimilation_delta_normalization_and_place_preservation() -> None:
    """Incomplete nasal deltas (#77 & #293) must produce voiced place-preserving nasals."""
    deltas = (
        {"nasal": "+", "sonorant": "+", "strident": "0"},  # prior #77
        {"nasal": "+"},  # prior #293
    )
    expected_place = {
        # labial -> m
        "p": "m",
        "b": "m",
        "ɸ": "m",
        "β": "m",
        "f": "m",
        "v": "m",
        "pf": "m",
        # plain alveolar/dental coronal -> n
        "t": "n",
        "d": "n",
        "s": "n",
        "z": "n",
        "ts": "n",
        "dz": "n",
        "θ": "n",
        "ð": "n",
        # postalveolar / alveolo-palatal / palatal -> ɲ (NEVER retroflex ɳ!)
        "ʃ": "ɲ",
        "ʒ": "ɲ",
        "tʃ": "ɲ",
        "dʒ": "ɲ",
        "ɕ": "ɲ",
        "ʑ": "ɲ",
        "tɕ": "ɲ",
        "dʑ": "ɲ",
        "c": "ɲ",
        "ɟ": "ɲ",
        "ç": "ɲ",
        "ʝ": "ɲ",
        "j": "ɲ",
        # true retroflex -> ɳ
        "ʈ": "ɳ",
        "ɖ": "ɳ",
        "ʂ": "ɳ",
        "ʐ": "ɳ",
        "ɽ": "ɳ",
        # velar / dorsal -> ŋ
        "k": "ŋ",
        "g": "ŋ",
        "x": "ŋ",
        "ɣ": "ŋ",
        # uvular -> ɴ (never ɳ)
        "q": "ɴ",
        "ɢ": "ɴ",
        "χ": "ɴ",
        "ʁ": "ɴ",
    }
    laryngeals = ("ʔ", "h", "ɦ", "ħ", "ʕ")

    for delta in deltas:
        rule = ExecutableSoundRule(
            rule_id="R_TEST_NAS",
            rule_family=RuleFamily.ASSIMILATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-"},
            feature_delta=dict(delta),
            right_context_predicate={"syllabic": "-", "nasal": "+"},
            description="test nasal assimilation",
        )
        for src, exp in expected_place.items():
            got = _resolve_substitute_symbol(src, rule)
            assert got == exp, f"delta={delta} src={src!r}: expected {exp!r}, got {got!r}"

        series_map = _resolve_series_delta_mapping(
            list(expected_place.keys()) + list(laryngeals), delta
        )
        for src, exp in expected_place.items():
            assert series_map.get(src) == exp, (
                f"series delta={delta} src={src!r}: expected {exp!r}, got {series_map.get(src)!r}"
            )
        for lar in laryngeals:
            assert _resolve_substitute_symbol(lar, rule) is None, (
                f"laryngeal {lar!r} must be excluded from consonant nasalization"
            )
            assert lar not in series_map, f"laryngeal {lar!r} leaked into series nasalization"

    # Backstop in is_articulatory_step_plausible:
    nasal_ctx = {"syllabic": "-", "nasal": "+"}
    vless_nasal_ctx = {"syllabic": "-", "nasal": "+", "voice": "-"}

    # Reject [-nasal] -> [+nasal, -voice] without explicit voiceless-nasal trigger:
    for src, vless_nas in (("t", "n̥"), ("p", "m̥"), ("k", "ŋ̊"), ("ts", "n̥"), ("tʃ", "ɳ̥")):
        assert not is_articulatory_step_plausible(src, vless_nas, right_ctx=nasal_ctx)
        assert not is_articulatory_step_plausible(src, vless_nas)

    # Allow [-nasal] -> [+nasal, -voice] when trigger is explicitly [+nasal, -voice]:
    assert is_articulatory_step_plausible("t", "n̥", right_ctx=vless_nasal_ctx)

    # Existing nasal devoicing ([+nasal, +voice] -> [+nasal, -voice], e.g. m > m̥ / _ #) stays legal:
    assert is_articulatory_step_plausible("m", "m̥", syllable_pos="word_final")
    assert is_articulatory_step_plausible("n", "n̥", right_ctx={"syllabic": "-", "voice": "-"})

    # Affricate targets -> voiced place-preserving nasals stay 100% legal:
    assert is_articulatory_step_plausible("ts", "n", right_ctx=nasal_ctx)
    assert is_articulatory_step_plausible("tʃ", "ɲ", right_ctx=nasal_ctx)
    assert is_articulatory_step_plausible("dʒ", "ɲ", right_ctx=nasal_ctx)

    # Laryngeals -> oral nasal stops rejected even with nasal trigger:
    assert not is_articulatory_step_plausible("ʔ", "n", right_ctx=nasal_ctx)
    assert not is_articulatory_step_plausible("h", "ŋ", right_ctx=nasal_ctx)


# ---------------------------------------------------------------------------
# 2. SP-A2: Ban @unstressed-Only Consonant Fortition
# ---------------------------------------------------------------------------


def test_sp_a2_ban_unstressed_only_consonant_fortition() -> None:
    """Ban @unstressed-only consonant fortition while keeping triggered/stressed/devoicing legal."""
    # Banned when @unstressed is the ONLY conditioning environment:
    for src, dst in (("r", "d"), ("j", "dʒ"), ("ð", "d"), ("β", "b"), ("l", "d"), ("w", "b")):
        assert not is_articulatory_step_plausible(src, dst, syllable_pos="unstressed"), (
            f"Expected {src} > {dst} / _ @unstressed to be banned"
        )

    inv = PhonemeInventory(
        consonants=("p", "b", "t", "d", "k", "g", "r", "l", "ð", "β", "j", "m", "n", "s"),
        vowels=("a", "e", "i", "o", "u"),
    )
    r_unstressed_fort = ExecutableSoundRule(
        rule_id="R_TEST_UNSTR_FORT",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("r",),
        explicit_mapping={"r": "d"},
        syllable_position="unstressed",
        description="fortition: r > d (unstressed)",
    )
    assert _rule_plausibility_and_context_multiplier(r_unstressed_fort, inv) == 0.0

    # Predicate-only consonant fortition under @unstressed is also banned:
    r_pred_unstr_fort = ExecutableSoundRule(
        rule_id="R_TEST_PRED_FORT",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "continuant": "+"},
        feature_delta={"continuant": "-"},
        syllable_position="unstressed",
        description="predicate fortition unstressed",
    )
    assert _rule_plausibility_and_context_multiplier(r_pred_unstr_fort, inv) == 0.0

    # Legal: same fortition with a segmental trigger (e.g. post-nasal N _):
    nasal_l = {"syllabic": "-", "nasal": "+"}
    assert is_articulatory_step_plausible("r", "d", left_ctx=nasal_l)
    assert is_articulatory_step_plausible("ð", "d", left_ctx=nasal_l)
    assert is_articulatory_step_plausible("ð", "d", left_ctx=nasal_l, syllable_pos="unstressed")

    # Legal: @stressed or # _ fortition:
    assert is_articulatory_step_plausible("r", "d", syllable_pos="stressed")
    assert is_articulatory_step_plausible("ð", "d", syllable_pos="stressed")
    assert is_articulatory_step_plausible("j", "dʒ", syllable_pos="word_initial")

    # Legal: coda/final/unstressed devoicing and unstressed lenition:
    assert is_articulatory_step_plausible("d", "t", syllable_pos="word_final")
    assert is_articulatory_step_plausible("b", "p", syllable_pos="coda")
    assert is_articulatory_step_plausible("d", "t", syllable_pos="unstressed")
    assert is_articulatory_step_plausible("d", "ð", syllable_pos="unstressed")


# ---------------------------------------------------------------------------
# 3. SP-A3: Checked-Tone Merger Partition & Complete Tone-Constraint Edge Tracing
# ---------------------------------------------------------------------------


def test_sp_a3_checked_tone_merger_partition_and_constraint_edge_tracing(tmp_path: Path) -> None:
    """(i) Partition checked/smooth mergers cleanly; (ii) emit unique edges on all committed tone paths."""
    prosody_cfg = ProsodyToneConfig(
        initial_tone_mode="complex",
        max_targets_per_tbu=3,
        enforce_checked_syllable_licensing=True,
        enforce_contour_crowding_simplification=True,
    )
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    # (i-a) len(checked_set) >= 2: 0 mixed (checked, smooth) mergers across 50 seeds!
    inv_2chk = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"),
        tone_realization_map={
            "A1": "³⁵",
            "A2": "²¹",
            "B1": "⁴⁴",
            "B2": "¹¹",
            "C1": "⁵¹",
            "C2": "³¹",
            "D1": "⁵⁵",
            "D2": "²²",
        },
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "B1", "D2": "C2"},
    )
    chk_form = _make_word_form(
        "F_CHK",
        ["p", "a", "t"],
        tones=(
            ToneAuto(
                tone_id="T_1",
                targets=("L",),
                docked_nucleus_slot_id="S_F_CHK_1",
                surface_chao="²²",
                tone_category="D2",
            ),
        ),
        grammar=gram,
    )
    for seed in range(50):
        res = apply_tone_merger(
            (chk_form,),
            inv_2chk,
            prosody_cfg,
            rng=np.random.default_rng(seed),
            grammar=gram,
            branch_id="N00->N01",
            event_id=f"EVT_TM_{seed}",
        )
        m_from = str(res.details["merged_from"])
        m_into = str(res.details["merged_into"])
        assert (m_from in {"D1", "D2"}) == (m_into in {"D1", "D2"}), (
            f"Seed {seed}: mixed merger {m_from} -> {m_into} allowed when |checked_set|==2"
        )

    # (i-b) len(checked_set) == 1: merging sole D1 into smooth collapses checked_tone_categories -> ()
    # and 0 stop-coda forms snap back to D1.
    inv_1chk = inv_2chk.with_tonal_state(
        is_tonal=True,
        tone_categories=("A1", "B1", "D1"),
        tone_realization_map={"A1": "⁵⁵", "B1": "⁴⁴", "D1": "⁴⁴"},
        checked_tone_categories=("D1",),
        checked_opening_map={"D1": "B1"},
    )
    chk_form_d1 = _make_word_form(
        "F_CHK1",
        ["p", "a", "t"],
        tones=(
            ToneAuto(
                tone_id="T_d1",
                targets=("H",),
                docked_nucleus_slot_id="S_F_CHK1_1",
                surface_chao="⁴⁴",
                tone_category="D1",
            ),
        ),
        grammar=gram,
    )
    res_1chk = apply_tone_merger(
        (chk_form_d1,),
        inv_1chk,
        prosody_cfg,
        rng=np.random.default_rng(7),
        grammar=gram,
        branch_id="N00->N01",
        event_id="EVT_TM_1CHK",
    )
    assert res_1chk.inventory.checked_tone_categories == ()
    assert res_1chk.inventory.checked_opening_map == {}

    # (ii-a) Committed _apply_rule_to_lexicon emits tone-constraint edges (Cə- neutralization on e > ə)
    # with strictly unique monotonic edge_ids!
    inv_wm = PhonemeInventory(
        consonants=("k", "r", "ʔ", "t"),
        vowels=("e", "ə", "u", "i"),
        is_tonal=True,
        tone_categories=("H", "L"),
        tone_realization_map={"H": "⁵⁵", "L": "²¹"},
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.WORD_MELODY,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.MEEUSSEN_LEFT,
    )
    f_minor = _make_word_form(
        "F_MIN",
        ["k", "e", "r", "u"],
        tones=(
            ToneAuto(
                tone_id="T_m0",
                targets=("L",),
                docked_nucleus_slot_id="S_F_MIN_1",
                surface_chao="²¹",
                tone_category="L",
            ),
            ToneAuto(
                tone_id="T_m1",
                targets=("H",),
                docked_nucleus_slot_id="S_F_MIN_3",
                surface_chao="⁵⁵",
                tone_category="H",
            ),
        ),
        grammar=gram,
        stress_system="final",
    )
    lex_minor = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(f_minor,),
        )
    }
    r_schwa = ExecutableSoundRule(
        rule_id="R_SCHWA",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("e",),
        explicit_mapping={"e": "ə"},
        description="e > ə",
    )
    cfg_wm = SimulationConfig(
        family_id="TEST_SPA3",
        seed=1,
        prosody_tone=ProsodyToneConfig(
            initial_tone_mode="simple",
            stress_system="final",
            keep_reduced_presyllables_toneless=True,
        ),
    )
    upd_lex, r_edges, _, _, _, _, _ = _apply_rule_to_lexicon(
        lex_minor,
        r_schwa,
        config=cfg_wm,
        grammar=gram,
        tone_map=inv_wm.tone_realization_map,
        branch_id="N00->N01",
        event_id="EVT_SC_MIN",
        active_inventory=inv_wm,
        record_edges=True,
    )
    out_f = upd_lex["CONCEPT_001"].citation_forms[0]
    # Minor presyllable kə lost its tone, AND a tone DEL edge was emitted!
    assert len(out_f.tones) == 1
    assert any(e.tag is EdgeTag.DEL and e.source_tone_ids == ("T_m0",) for e in r_edges)
    assert len({e.edge_id for e in r_edges}) == len(r_edges)

    # (ii-b) Committed _apply_tone_drift_map_to_lexicon emits sandhi constraint edges monotonically:
    inv_td = inv_2chk
    f_sandhi = _make_word_form(
        "F_SND",
        ["p", "a", "t", "a"],
        tones=(
            ToneAuto(
                tone_id="T_s0",
                targets=("H", "L"),
                docked_nucleus_slot_id="S_F_SND_1",
                surface_chao="⁵¹",
                tone_category="C1",
            ),
            ToneAuto(
                tone_id="T_s1",
                targets=("L", "H"),
                docked_nucleus_slot_id="S_F_SND_3",
                surface_chao="³⁵",
                tone_category="A1",
            ),
        ),
        grammar=gram,
    )
    lex_td = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(f_sandhi,),
        )
    }
    post_tmap = dict(inv_td.tone_realization_map)
    post_tmap["A1"] = "⁵¹"  # Now C1(⁵¹) + A1(⁵¹) triggers RIGHT_DOMINANT dissimilation!
    post_inv_td = inv_td.with_tonal_state(
        is_tonal=True,
        tone_categories=inv_td.tone_categories,
        tone_realization_map=post_tmap,
    )
    _, td_edges, _, _ = _apply_tone_drift_map_to_lexicon(
        lex_td,
        tone_map=post_tmap,
        merged_from=None,
        merged_into=None,
        config=cfg_wm,
        grammar=gram,
        branch_id="N00->N01",
        event_id="EVT_TD_SND",
        post_inventory=post_inv_td,
        prosody_cfg_override=prosody_cfg,
        record_edges=True,
    )
    assert any(e.note and "sandhi/constraint" in e.note for e in td_edges)
    assert len({e.edge_id for e in td_edges}) == len(td_edges)

    # (ii-c) resolve_floating_tones_on_deletion emits constraint edges when emit_edges=True
    # and suppresses them when emit_edges=False:
    f_red = _make_word_form(
        "F_RED",
        ["k", "a", "p", "a", "t"],
        tones=(
            ToneAuto(
                tone_id="T_r0",
                targets=("H",),
                docked_nucleus_slot_id="S_F_RED_1",
                surface_chao="⁵⁵",
                tone_category="H",
            ),
            ToneAuto(
                tone_id="T_r1",
                targets=("H",),
                docked_nucleus_slot_id="S_F_RED_3",
                surface_chao="⁵⁵",
                tone_category="H",
            ),
        ),
        grammar=gram,
    )
    _, rd_edges_on = resolve_floating_tones_on_deletion(
        slots_before=f_red.slots,
        surviving_slots=tuple(s for s in f_red.slots if s.slot_id != "S_F_RED_3"),
        deleted_slot_ids={"S_F_RED_3"},
        existing_tones=f_red.tones,
        prosody_cfg=ProsodyToneConfig(float_dock_direction="left", max_targets_per_tbu=3),
        tone_map=inv_wm.tone_realization_map,
        inventory=inv_wm,
        grammar=gram,
        event_id="EVT_RD",
        emit_edges=True,
    )
    _, rd_edges_off = resolve_floating_tones_on_deletion(
        slots_before=f_red.slots,
        surviving_slots=tuple(s for s in f_red.slots if s.slot_id != "S_F_RED_3"),
        deleted_slot_ids={"S_F_RED_3"},
        existing_tones=f_red.tones,
        prosody_cfg=ProsodyToneConfig(float_dock_direction="left", max_targets_per_tbu=3),
        tone_map=inv_wm.tone_realization_map,
        inventory=inv_wm,
        grammar=gram,
        event_id="EVT_RD",
        emit_edges=False,
    )
    assert len(rd_edges_on) >= 1
    assert rd_edges_off == ()

    # (ii-d) End-to-end tonal Sinosphere bundle passes validator (0 duplicate edge_ids, 0 EVT_TDRIFT issues),
    # and injecting a duplicate edge_id causes validate_bundle to fail cleanly:
    base_sino = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        family_id="TEST_SPA3_SINO",
        seed=42,
    )
    sino_cfg = base_sino.model_copy(
        update={
            "tree": base_sino.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base_sino.lexicon.model_copy(update={"num_core_concepts": 25}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(sino_cfg)
    exp = export_simulation_bundle(bundle, tmp_path)
    out_dir = Path(exp.bundle_root)
    rep = validate_bundle(out_dir)
    assert rep.ok, f"Tonal Sinosphere bundle validation failed: {rep.errors}"

    # Verify duplicate edge_id injection is caught by validator:
    traces_path = out_dir / "truth" / "derivation_traces.json"
    tr_data = json.loads(traces_path.read_text(encoding="utf-8"))
    if tr_data["edges"]:
        tr_data["edges"].append(dict(tr_data["edges"][0]))
        traces_path.write_text(json.dumps(tr_data, ensure_ascii=False), encoding="utf-8")
        rep_dup = validate_bundle(out_dir)
        assert not rep_dup.ok
        assert any("duplicate edge_id" in err for err in rep_dup.errors)


# ---------------------------------------------------------------------------
# 4. SP-A4: Synonym & Paradigm Attested-Segment Inclusion in Rule Compilation
# ---------------------------------------------------------------------------


def test_sp_a4_synonym_and_paradigm_attested_segments_included_in_sampling() -> None:
    """Segments attested ONLY in citation_forms[1:] or oblique cells enter live_c/live_v/DSL compilation."""
    priors = load_bundled_priors()
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    # Inventory has long vowels {aː, iː, uː} where uː is ONLY attested in a secondary synonym
    # (citation_forms[1:]) and tʃ is ONLY attested in an oblique paradigm cell!
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "r", "l"),
        vowels=("a", "i", "u", "aː", "iː"),
        marginal_consonants=("tʃ",),
        marginal_vowels=("uː",),
    )
    primary_forms = tuple(
        _make_word_form(f"F_P{i}", syms, concept_id=f"CONCEPT_{i:03d}", grammar=gram)
        for i, syms in enumerate(
            [
                ["p", "aː", "t", "a"],
                ["k", "iː", "n", "a"],
                ["m", "aː", "r", "i"],
                ["s", "iː", "l", "u"],
                ["t", "a", "p", "u"],
                ["n", "i", "k", "a"],
                ["r", "aː", "s", "i"],
                ["l", "iː", "m", "u"],
            ],
            start=1,
        )
    )
    syn_form = _make_word_form("F_SYN_U", ["t", "r", "e", "f", "uː"], concept_id="CONCEPT_001", grammar=gram)
    oblique_form = _make_word_form("F_OBL_TCH", ["tʃ", "a", "n", "i"], concept_id="CONCEPT_002", grammar=gram)
    all_candidate_forms = primary_forms + (syn_form, oblique_form)

    cfg = SimulationConfig(
        family_id="TEST_SPA4",
        seed=11,
    )
    # Heavily weight VOWEL_SHIFT so a long-vowel shortening/shift rule is proposed quickly.
    props = {fam: 0.01 for fam in RuleFamily}
    props[RuleFamily.VOWEL_SHIFT] = 0.90

    saw_long_vowel_rule_covering_u_long = False
    for seed_i in range(40):
        rules = sample_next_sound_rule(
            inv,
            primary_forms,
            props,
            cfg,
            priors,
            np.random.default_rng(seed_i),
            grammar=gram,
            candidate_forms=all_candidate_forms,
        )
        for r in rules:
            if r.operation is RuleOperation.SUBSTITUTE and r.explicit_mapping:
                # Any rule shortening/shifting ALL long vowels ({aː, iː, ...}) MUST also include uː!
                if "aː" in r.explicit_mapping and "iː" in r.explicit_mapping:
                    assert "uː" in r.explicit_mapping, (
                        f"Rule {r.description!r} omitted synonym-only long vowel uː: {r.explicit_mapping}"
                    )
                    saw_long_vowel_rule_covering_u_long = True
        if saw_long_vowel_rule_covering_u_long:
            break
    assert saw_long_vowel_rule_covering_u_long, "Expected >= 1 multi-long-vowel rule including synonym uː"


# ---------------------------------------------------------------------------
# 5. CR-B2: Citation-Scoped Rule Extensions & COMP_LEN / COAL Sub-Edge Dedup
# ---------------------------------------------------------------------------


def test_cr_b2_citation_extension_triples_and_comp_len_dedup() -> None:
    """COMP_LEN/COAL dedups DEL/SUB sub-edges, and citation_extension_triples uses its own seen set."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    # (a) COMPENSATORY_LENGTHENING dedup: ("CONCEPT_001", "u s", "uː") ONLY, no ("CONCEPT_001", "s", "Ø")!
    f_before = _make_word_form("F_CL", ["p", "u", "s"], concept_id="CONCEPT_001", grammar=gram)
    f_after = _make_word_form("F_CL", ["p", "uː"], concept_id="CONCEPT_001", grammar=gram)
    # Match slot IDs as apply_rule_to_form produces them:
    f_after = f_after.model_copy(
        update={
            "slots": (
                f_before.slots[0],
                f_before.slots[1].model_copy(update={"symbol": "uː"}),
            )
        }
    )
    cl_rule = ExecutableSoundRule(
        rule_id="R_CL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COMPENSATORY_LENGTHENING,
        target_predicate={"syllabic": "+", "long": "-"},
        second_target_symbols=("s",),
        feature_delta={"long": "+"},
        description="V s > Vː",
    )
    cl_edges = (
        DerivationEdge(
            edge_id="E0",
            branch_id="N00->N01",
            event_id="EV0",
            tag=EdgeTag.COMP_LEN,
            source_form_id="F_CL",
            target_form_id="F_CL",
            source_slot_ids=(f_before.slots[1].slot_id, f_before.slots[2].slot_id),
            target_slot_ids=(f_before.slots[1].slot_id,),
            note="u s > uː",
        ),
        DerivationEdge(
            edge_id="E1",
            branch_id="N00->N01",
            event_id="EV0",
            tag=EdgeTag.DEL,
            source_form_id="F_CL",
            target_form_id="F_CL",
            source_slot_ids=(f_before.slots[2].slot_id,),
            target_slot_ids=(),
            note="coda s lost with compensatory lengthening",
        ),
    )
    triples = _extract_form_rule_extension_triples("CONCEPT_001", cl_rule, f_before, f_after, cl_edges)
    assert triples == [("CONCEPT_001", "u s", "uː")]

    # (b) Citation-scoped extraction with oblique-only concept, synonym-only concept,
    # and concept where oblique cell fires FIRST with the SAME (cid, p, f) triple as citation!
    # Put oblique cell BEFORE citation cell in par.cells to test independent seen sets!
    c1_obl = _make_word_form("F_C1_OBL", ["p", "a", "n"], concept_id="CONCEPT_001", grammar=gram)
    c1_cit = _make_word_form("F_C1_CIT", ["p", "a"], concept_id="CONCEPT_001", grammar=gram)
    par1 = InflectionalParadigm(
        paradigm_id="PAR_1",
        variety_id="N00",
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        class_id="N1",
        stem_etymon_id="ETY_CONCEPT_001",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmCell(cell_id="acc_sg", features=("acc", "sg"), form=c1_obl),
            ParadigmCell(cell_id="nom_sg", features=("nom", "sg"), form=c1_cit),
        ),
    )
    # Concept 2: hit ONLY in oblique cell (not citation!)
    c2_cit = _make_word_form("F_C2_CIT", ["t", "a"], concept_id="CONCEPT_002", grammar=gram)
    c2_obl = _make_word_form("F_C2_OBL", ["t", "a", "p"], concept_id="CONCEPT_002", grammar=gram)
    par2 = InflectionalParadigm(
        paradigm_id="PAR_2",
        variety_id="N00",
        concept_id="CONCEPT_002",
        pos=PartOfSpeech.NOUN,
        class_id="N1",
        stem_etymon_id="ETY_CONCEPT_002",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmCell(cell_id="nom_sg", features=("nom", "sg"), form=c2_cit),
            ParadigmCell(cell_id="acc_sg", features=("acc", "sg"), form=c2_obl),
        ),
    )
    # Concept 3: hit ONLY in secondary synonym citation_forms[1] (not citation_forms[0]!)
    c3_cit = _make_word_form("F_C3_CIT", ["k", "a"], concept_id="CONCEPT_003", grammar=gram)
    c3_syn = _make_word_form("F_C3_SYN", ["p", "i"], concept_id="CONCEPT_003", grammar=gram)

    lex = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(c1_cit,),
            paradigm=par1,
        ),
        "CONCEPT_002": LexemeEntry(
            concept_id="CONCEPT_002",
            pos=PartOfSpeech.NOUN,
            citation_forms=(c2_cit,),
            paradigm=par2,
        ),
        "CONCEPT_003": LexemeEntry(
            concept_id="CONCEPT_003",
            pos=PartOfSpeech.NOUN,
            citation_forms=(c3_cit, c3_syn),
        ),
    }
    r_pf = ExecutableSoundRule(
        rule_id="R_PF",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={},
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
        description="p > f",
    )
    all_t: list[tuple[str, str, str]] = []
    all_c: list[str] = []
    cit_t: list[tuple[str, str, str]] = []
    cit_c: list[str] = []
    _apply_rule_to_lexicon(
        lex,
        r_pf,
        config=SimulationConfig(family_id="TEST_CRB2", seed=1),
        grammar=gram,
        tone_map={},
        branch_id="N00->N01",
        event_id="EVT_PF",
        evolve_paradigms=True,
        extension_triples_out=all_t,
        extension_cids_out=all_c,
        citation_extension_triples_out=cit_t,
        citation_extension_cids_out=cit_c,
    )
    assert set(all_c) == {"CONCEPT_001", "CONCEPT_002", "CONCEPT_003"}
    assert set(all_t) == {
        ("CONCEPT_001", "p", "f"),
        ("CONCEPT_002", "p", "f"),
        ("CONCEPT_003", "p", "f"),
    }
    # Citation scope strictly contains CONCEPT_001 ONLY (not blocked by oblique cell hitting first!):
    assert cit_c == ["CONCEPT_001"]
    assert cit_t == [("CONCEPT_001", "p", "f")]


# ---------------------------------------------------------------------------
# 6. CR-B4: Self-Contained TONOGENESIS_CODA / REGISTROGENESIS_ONSET DSL & Configs
# ---------------------------------------------------------------------------


def test_cr_b4_tonogenesis_registrogenesis_dsl_and_tone_constraint_configs(tmp_path: Path) -> None:
    """Verify AFFIX_TONE:=toneless, TONE_SPLIT_H/L parity, node_tone_constraint_configs, and event JSON."""
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)

    # (a) TONOGENESIS_CODA with AFFIX_TONE:=toneless vs non-toneless:
    r_tono = ExecutableSoundRule(
        rule_id="R_TONO",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={},
        target_symbols=("ʔ", "h"),
        syllable_position="coda",
        description="coda tonogenesis",
    )
    dsl_toneless, _ = compile_rule_dsl_projection(
        r_tono,
        syllable_grammar=gram,
        tone_map={"H": "⁵⁵"},
        affix_tone_policy=AffixTonePolicy.TONELESS,
    )
    assert dsl_toneless == "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda[max_onset=1] & TONE:=⁵⁵ & AFFIX_TONE:=toneless"

    dsl_spread, _ = compile_rule_dsl_projection(
        r_tono,
        syllable_grammar=gram,
        tone_map={"H": "⁵⁵"},
        affix_tone_policy=AffixTonePolicy.STEM_SPREAD,
    )
    assert dsl_spread == "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda[max_onset=1] & TONE:=⁵⁵"
    assert "AFFIX_TONE" not in dsl_spread

    # (b) REGISTROGENESIS_ONSET TONE_SPLIT_H / TONE_SPLIT_L matches apply_onset_registrogenesis_to_form 1-to-1!
    pre_tmap = {"A": "⁵⁵", "B": "²¹³", "C": "⁴²", "D": "⁴⁴"}
    post_tmap = {
        "A1": "⁵⁵",
        "A2": "²¹",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D1": "⁴⁴",
        "D2": "²²",
    }
    r_reg = ExecutableSoundRule(
        rule_id="R_REG",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={},
        explicit_mapping={"b": "p", "d": "t", "g": "k"},
        syllable_position="onset",
        description="onset registrogenesis",
    )
    dsl_reg, _ = compile_rule_dsl_projection(
        r_reg,
        syllable_grammar=SyllabificationGrammar(max_onset=2, max_coda=2),
        tone_map=post_tmap,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        pre_tone_map=pre_tmap,
        pre_checked_tone_categories=("D",),
        pre_tone_regime=ToneRegime.COMPLEX,
        post_tone_regime=ToneRegime.COMPLEX,
        post_tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    assert "& REGISTER:=L" in dsl_reg
    assert "& TONE_SPLIT_H:={" in dsl_reg
    assert "& TONE_SPLIT_L:={" in dsl_reg
    assert dsl_reg.endswith("& AFFIX_TONE:=toneless")

    split_h, split_l = build_registrogenesis_tone_split_maps(
        pre_tone_map=pre_tmap,
        post_tone_map=post_tmap,
        pre_checked_tone_categories=("D",),
        pre_tone_regime=ToneRegime.COMPLEX,
        post_tone_regime=ToneRegime.COMPLEX,
        post_tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    pcfg = ProsodyToneConfig(max_targets_per_tbu=3)
    for cat, old_chao in pre_tmap.items():
        coda_s = ["t"] if cat == "D" else []
        f_voiceless = _make_word_form(
            f"F_VL_{cat}",
            ["p", "a"] + coda_s,
            tones=(
                ToneAuto(
                    tone_id=f"T_vl_{cat}",
                    targets=("H",),
                    docked_nucleus_slot_id=f"S_F_VL_{cat}_1",
                    surface_chao=old_chao,
                    tone_category=cat,
                ),
            ),
        )
        f_voiced = _make_word_form(
            f"F_VD_{cat}",
            ["b", "a"] + coda_s,
            tones=(
                ToneAuto(
                    tone_id=f"T_vd_{cat}",
                    targets=("H",),
                    docked_nucleus_slot_id=f"S_F_VD_{cat}_1",
                    surface_chao=old_chao,
                    tone_category=cat,
                ),
            ),
        )
        out_vl, _, _ = apply_onset_registrogenesis_to_form(
            f_voiceless, tone_map=post_tmap, prosody_cfg=pcfg, target_regime=ToneRegime.COMPLEX
        )
        out_vd, _, _ = apply_onset_registrogenesis_to_form(
            f_voiced, tone_map=post_tmap, prosody_cfg=pcfg, target_regime=ToneRegime.COMPLEX
        )
        assert out_vl.tones[0].surface_chao == split_h[old_chao]
        assert out_vd.tones[0].surface_chao == split_l[old_chao]

    # Shared-Chao collision between smooth A and checked D qualifies D as ⁴⁴@checked:
    sh_h, sh_l = build_registrogenesis_tone_split_maps(
        pre_tone_map={"A": "⁴⁴", "D": "⁴⁴"},
        post_tone_map={"A1": "⁵⁵", "A2": "²¹", "D1": "⁴⁴", "D2": "²²"},
        pre_checked_tone_categories=("D",),
        pre_tone_regime=ToneRegime.COMPLEX,
        post_tone_regime=ToneRegime.COMPLEX,
    )
    assert sh_h["⁴⁴"] == "⁵⁵" and sh_h["⁴⁴@checked"] == "⁴⁴"
    assert sh_l["⁴⁴"] == "²¹" and sh_l["⁴⁴@checked"] == "²²"

    # De novo ATONAL -> SIMPLE emits Ø -> H / L:
    dn_h, dn_l = build_registrogenesis_tone_split_maps(
        pre_tone_map={},
        post_tone_map={"H": "⁵⁵", "L": "¹¹"},
        post_tone_regime=ToneRegime.SIMPLE,
        max_targets=3,
    )
    assert dn_h == {"Ø": "⁵⁵"}
    assert dn_l == {"Ø": "¹¹"}

    # (c) 14-key build_tone_constraint_config & end-to-end bundle export check:
    expected_keys = {
        "float_dock_direction",
        "max_targets_per_tbu",
        "affix_tone_policy",
        "sandhi_regime",
        "allow_contour_on_checked",
        "minor_presyllable_neutral",
        "checked_tone_categories",
        "checked_opening_map",
        "checked_opening_chao_map",
        "checked_chao_tones",
        "tone_regime",
        "tone_domain",
        "enforce_checked_syllable_licensing",
        "enforce_ocp_and_sandhi",
    }
    inv_test = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A1", "B1", "C2", "D1", "D2"),
        tone_realization_map={"A1": "⁵⁵", "B1": "⁴⁴", "C2": "³¹", "D1": "⁵⁵", "D2": "²²"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "B1", "D2": "C2"},
    )
    cfg_dict = build_tone_constraint_config(inv_test, pcfg)
    assert set(cfg_dict.keys()) == expected_keys
    assert cfg_dict["checked_opening_chao_map"] == {"²²": "³¹", "⁵⁵": "⁴⁴"}
    assert cfg_dict["checked_chao_tones"] == ["²²", "⁵⁵"]
    assert cfg_dict["allow_contour_on_checked"] is False
    assert cfg_dict["minor_presyllable_neutral"] is False

    # End-to-end export verification (both proto_lexicons.json, events.json, rule_extensions.json):
    base_sino4 = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        family_id="TEST_CRB4_SINO",
        seed=42,
    )
    sino_cfg = base_sino4.model_copy(
        update={
            "tree": base_sino4.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base_sino4.lexicon.model_copy(update={"num_core_concepts": 25}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(sino_cfg)
    exp = export_simulation_bundle(bundle, tmp_path)
    out_dir = Path(exp.bundle_root)
    assert validate_bundle(out_dir).ok

    pl_json = json.loads((out_dir / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    tcc_map = pl_json["node_tone_constraint_configs"]
    assert set(tcc_map.keys()) == set(pl_json["node_inventories"].keys())
    for nid, tcc in tcc_map.items():
        assert set(tcc.keys()) == expected_keys, f"Node {nid} missing keys: {tcc}"

    ev_json = json.loads((out_dir / "truth" / "events.json").read_text(encoding="utf-8"))
    for ev in ev_json["events"]:
        if ev["event_kind"] in ("tonogenesis", "tone_drift", "tone_loss", "prosody_shift"):
            raw_tcc = ev["details"].get("tone_constraint_config_json")
            assert isinstance(raw_tcc, str) and raw_tcc, (
                f"Event {ev['event_id']} ({ev['event_kind']}) missing tone_constraint_config_json"
            )
            parsed_tcc = json.loads(raw_tcc)
            assert set(parsed_tcc.keys()) == expected_keys

    rext_json = json.loads((out_dir / "truth" / "rule_extensions.json").read_text(encoding="utf-8"))
    for rec in rext_json["rule_extensions"]:
        assert rec["citation_affected_concept_ids"] is not None
        assert rec["citation_extension_triples"] is not None

    br_json = json.loads((out_dir / "truth" / "branch_rules.json").read_text(encoding="utf-8"))
    for r_rec in br_json["rules"]:
        if r_rec["operation"] == "registrogenesis_onset":
            assert "TONE_SPLIT_H:={" in r_rec["dsl_projection"]
            assert "TONE_SPLIT_L:={" in r_rec["dsl_projection"]
        if r_rec["operation"] == "tonogenesis_coda":
            assert "TONE:=" in r_rec["dsl_projection"]


# ---------------------------------------------------------------------------
# 7. Iter-11b Regression: Retained-Synonym form_id Demotion & Validator Mid-Branch Resolution
# ---------------------------------------------------------------------------


def test_iter11b_retained_synonym_form_id_demotion_and_tdrift_seed_18404(tmp_path: Path) -> None:
    """Demoted retained synonyms immediately get _syn{k} form_ids; validator checks pre-canonical IDs."""
    from conlang_cognate_generation.lexicon.borrowing import execute_borrowing_event
    from conlang_cognate_generation.schemas.config import BorrowingConfig

    # (a) Unit check: borrowing with retain_inherited_as_synonym=True immediately renames demoted synonym.
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    donor_f = _make_word_form("F_L01_CONCEPT_001_citation", ["k", "u", "n"], variety_id="L01", grammar=gram)
    recip_f = _make_word_form("F_L02_CONCEPT_001_citation", ["p", "a", "t"], variety_id="L02", grammar=gram)
    recip_entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(recip_f,),
    )
    b_entry, _, _, b_ev = execute_borrowing_event(
        concept_id="CONCEPT_001",
        donor_form=donor_f,
        recipient_entry=recip_entry,
        recipient_variety_id="L02",
        recipient_branch_id="N00->L02",
        donor_branch_id="N00->L01",
        donor_node_id="L01",
        recipient_consonants=("p", "t", "k", "n"),
        recipient_vowels=("a", "u"),
        t_loan_ky=0.5,
        total_depth_ky=1.0,
        step_order=7,
        borrowing_config=BorrowingConfig(),
        rng=np.random.default_rng(7),
        retain_inherited_as_synonym=True,
    )
    assert b_ev.details["retained_synonym"] is True
    assert len(b_entry.citation_forms) == 2
    assert b_entry.citation_forms[0].form_id == "F_L02_CONCEPT_001_loan7"
    assert b_entry.citation_forms[1].form_id == "F_L02_CONCEPT_001_syn1"

    # (a2) Unit check: lexical replacement with max_synonyms=3 shifts [primary, syn1] -> [new_primary, syn1, syn2]
    # without dropping the prior synonym due to form_id collision.
    from conlang_cognate_generation.lexicon.initializer import ConceptProfile
    from conlang_cognate_generation.lexicon.replacement import replace_single_concept
    from conlang_cognate_generation.schemas.config import LexiconConfig

    old_prim = _make_word_form("F_L02_CONCEPT_001_citation", ["p", "a", "t"], variety_id="L02", grammar=gram)
    old_syn1 = _make_word_form("F_L02_CONCEPT_001_syn1", ["m", "o", "k"], variety_id="L02", grammar=gram)
    rep_lex = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(old_prim, old_syn1),
        )
    }
    rep_profiles = {
        "CONCEPT_001": ConceptProfile(
            concept_id="CONCEPT_001",
            is_latent=False,
            pos=PartOfSpeech.NOUN,
            stability_gamma=1.0,
            borrowability_b=0.2,
            semantic_cluster_id=1,
        )
    }
    rep_cits: tuple[WordForm, ...] = ()
    for trial_seed in range(32):
        rep_res = replace_single_concept(
            "CONCEPT_001",
            rep_lex,
            {},
            rep_profiles,
            ("p", "t", "k", "m", "n"),
            ("a", "i", "u", "o"),
            variety_id="L02",
            branch_id="N00->L02",
            step_order=11,
            time_from_root_ky=0.6,
            lexicon_config=LexiconConfig(
                num_core_concepts=10,
                synonymy_rate=0.5,
            ),
            rng=np.random.default_rng(trial_seed),
            forced_mechanism="coinage",
            max_synonyms=3,
            grammar=gram,
        )
        if rep_res.events[0].details.get("retained_synonym"):
            rep_cits = rep_res.core_lexicon["CONCEPT_001"].citation_forms
            break
    assert len(rep_cits) == 3
    assert rep_cits[0].form_id == "F_L02_CONCEPT_001_coin11"
    assert rep_cits[1].form_id == "F_L02_CONCEPT_001_syn1"
    assert rep_cits[1].serialize_tokens() == old_prim.serialize_tokens()
    assert rep_cits[2].form_id == "F_L02_CONCEPT_001_syn2"
    assert rep_cits[2].serialize_tokens() == old_syn1.serialize_tokens()

    # (b) End-to-end tonal_sinosphere seed=18404 blind-leaf-bundle regression (CONCEPT_074 on N00->L06).
    base_sino = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        family_id="TEST_ITER11B_18404",
        seed=18404,
    )
    sino_cfg = base_sino.model_copy(
        update={
            "tree": base_sino.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base_sino.lexicon.model_copy(update={"num_core_concepts": 80}),
            "noise": base_sino.noise.model_copy(update={"level": NoiseLevel.LIGHT_DEFAULT}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(sino_cfg)
    exp = export_simulation_bundle(
        bundle,
        tmp_path / "blind_18404",
        emit_workbench_payload=False,
        blind_leaf_bundle=True,
    )
    out_dir = Path(exp.bundle_root)
    rep = validate_bundle(out_dir)
    assert rep.ok, f"seed=18404 blind bundle failed validation: {rep.errors}"
    assert not rep.warnings, f"seed=18404 blind bundle emitted warnings: {rep.warnings}"

    ev_path = out_dir / "truth" / "events.json"
    tr_path = out_dir / "truth" / "derivation_traces.json"
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    tr_data = json.loads(tr_path.read_text(encoding="utf-8"))

    # Confirm the D1->D2 merger EVT_TDRIFT on N00->L06 records the demoted synonym's _syn1 form_id (never _citation!).
    ev_merger = next(
        ev
        for ev in ev_data["events"]
        if ev["branch_id"] == "N00->L06"
        and ev["event_id"].startswith("EVT_TDRIFT_")
        and ev.get("details", {}).get("merged_from") == "D1"
        and ev.get("details", {}).get("merged_into") == "D2"
    )
    merger_ev_id = ev_merger["event_id"]
    assert "F_L06_CONCEPT_074_syn1" in ev_merger["affected_form_ids"]
    assert "F_L06_CONCEPT_074_citation" not in ev_merger["affected_form_ids"]
    tr_merger_c74 = [
        e
        for e in tr_data["edges"]
        if e["event_id"] == merger_ev_id and "CONCEPT_074" in e["target_form_id"]
    ]
    assert tr_merger_c74 and all(e["target_form_id"] == "F_L06_CONCEPT_074_syn1" for e in tr_merger_c74)

    # (c) Validator still catches a pre-canonicalization mid-branch primary form (`_cmpd*`)
    # contradicting a logged EVT_TDRIFT merger surface_chao (zero false negatives!).
    orig_ev_text = ev_path.read_text(encoding="utf-8")
    orig_tr_text = tr_path.read_text(encoding="utf-8")
    try:
        # Inject a fake merger contradiction targeting the mid-branch compound primary
        # `F_L06_CONCEPT_074_cmpd9_citation` (whose final canonical form is `F_L06_CONCEPT_074_citation`
        # with tones ('³⁵', '³⁵') and tone_id `T_F_L06_CONCEPT_074_cmpd9_citation_stem_0`).
        ev_mut = json.loads(orig_ev_text)
        tr_mut = json.loads(orig_tr_text)
        for ev in ev_mut["events"]:
            if ev["event_id"] == merger_ev_id:
                ev["affected_form_ids"].append("F_L06_CONCEPT_074_cmpd9_citation")
                break
        tr_mut["edges"].append(
            {
                "edge_id": "E_TEST_MIDBRANCH_FAKE_TDRIFT",
                "branch_id": "N00->L06",
                "event_id": merger_ev_id,
                "tag": "SUB",
                "source_form_id": "F_L06_CONCEPT_074_cmpd9_citation",
                "target_form_id": "F_L06_CONCEPT_074_cmpd9_citation",
                "source_slot_ids": [],
                "target_slot_ids": [],
                "source_tone_ids": ["T_F_L06_CONCEPT_074_cmpd9_citation_stem_0"],
                "target_tone_ids": ["T_F_L06_CONCEPT_074_cmpd9_citation_stem_0"],
                "note": "tone_drift:D1->D2(²²)",
            }
        )
        ev_path.write_text(json.dumps(ev_mut, ensure_ascii=False), encoding="utf-8")
        tr_path.write_text(json.dumps(tr_mut, ensure_ascii=False), encoding="utf-8")
        rep_mid = validate_bundle(out_dir)
        assert not rep_mid.ok
        assert any(
            "F_L06_CONCEPT_074_cmpd9_citation" in err
            and "contradicting logged merged_into/surface_chao" in err
            for err in rep_mid.errors
        ), f"Expected mid-branch _cmpd* contradiction error, got: {rep_mid.errors}"

        # (d) Simultaneous non-merged category re-realization inside a merger event (e.g.
        # COMPLEX->SIMPLE demotion `tone_drift:B2->B2(³⁵)` as seen on open seed=18707)
        # verifies against the edge's own target Chao tone rather than false-positiving on m_chao.
        tr_mut["edges"][-1]["note"] = "tone_drift:B2->B2(³⁵)"
        tr_path.write_text(json.dumps(tr_mut, ensure_ascii=False), encoding="utf-8")
        rep_rereal = validate_bundle(out_dir)
        assert rep_rereal.ok, f"Expected non-merged re-realization edge to pass, got: {rep_rereal.errors}"
    finally:
        ev_path.write_text(orig_ev_text, encoding="utf-8")
        tr_path.write_text(orig_tr_text, encoding="utf-8")

