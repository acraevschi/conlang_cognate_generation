"""Iteration-15 Micro-Closure (`SP-Iter15`) regression suite.

Verifies:
(a) `_mutate_form_sporadically` blocks `s i t ¹¹ x o ³⁵ -> s i x ¹¹ t o ³⁵` under
    `SINOSPHERE_ALLOWED_CODAS` + `checked_tone_categories=("D1", "D2")`.
(b) Backward-compatible default kwargs (`allowed_codas=None, checked_tone_categories=()`)
    still allow the same metathesis swap.
(c) `_apply_stem_mutation_to_form` and `apply_sporadic_branch_mutation` reject stem
    mutations (both swaps and substitutions) on paradigm cells where a suffix puts the
    mutated segment in coda position and would flip checked status or introduce an illicit
    coda.
(d) Non-Sinosphere (`allowed_codas=None`) checked-tone fieldwork slips in
    `_apply_transcription_slip_to_form` preserve checked-coda status in both in-inventory
    and `inventory=None` fallback paths.
(e) `validate_bundle` (check `(c3)`) flags synthetic `s i x ¹¹ t o ³⁵` (and smooth-tone-on-
    checked-syllable) rows under both `--blind-leaf-bundle` (blind `Language_ID` unblinded
    via `blind_leaf_id_map`) and standard layout, and passes a regenerated
    `tonal_sinosphere` `seed=21404` bundle with 0 errors and 0 warnings.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from conlang_cognate_generation.engine.simulator import (
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.cldf_writer import compute_cldf_dataset_sha256
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.noise import (
    _apply_stem_mutation_to_form,
    _apply_transcription_slip_to_form,
    _is_checked_coda_segment,
    _mutate_form_sporadically,
    apply_sporadic_branch_mutation,
)
from conlang_cognate_generation.phonology.phonotactics import SINOSPHERE_ALLOWED_CODAS
from conlang_cognate_generation.phonology.prosody import is_checked_syllable
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import NoiseLevel, PartOfSpeech, PresetName
from conlang_cognate_generation.schemas.config import NoiseConfig, SimulationConfig
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    InflectionalParadigm,
    LexemeEntry,
    Morph,
    MorphRole,
    ParadigmCell,
    SegSlot,
    ToneAuto,
    WordForm,
)


def _build_sitxo_form(
    *,
    form_id: str = "F_L06_CONCEPT_020_citation",
    variety_id: str = "L06",
    with_tones: bool = True,
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    """Build the canonical Round-15 FAM_04 form `s i t ¹¹ x o ³⁵`."""
    slots = tuple(
        SegSlot(slot_id=f"S_{form_id}_{i}", symbol=sym, morph_id="M_ROOT")
        for i, sym in enumerate(("s", "i", "t", "x", "o"))
    )
    tones: tuple[ToneAuto, ...] = ()
    if with_tones:
        tones = (
            ToneAuto(
                tone_id=f"T_{form_id}_0",
                targets=("L",),
                docked_nucleus_slot_id=slots[1].slot_id,
                surface_chao="¹¹",
                tone_category="D2",
            ),
            ToneAuto(
                tone_id=f"T_{form_id}_1",
                targets=("M", "H"),
                docked_nucleus_slot_id=slots[4].slot_id,
                surface_chao="³⁵",
                tone_category="B1",
            ),
        )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id="CONCEPT_020",
        cell_id="citation",
        slots=slots,
        boundaries=(),
        morphs=(Morph(morph_id="M_ROOT", role=MorphRole.ROOT, etymon_id="E_020"),),
        tones=tones,
        syllables=(),
        etymon_id="E_020",
    )
    return syllabify_word(wf, grammar=grammar)


def _sino_grammar() -> SyllabificationGrammar:
    return SyllabificationGrammar(
        max_onset=2,
        max_coda=1,
        allow_medial_glide=True,
        allow_initial_geminates=False,
        sonority_sequencing=True,
    )


def test_iter15_a_sporadic_metathesis_blocked_under_sinosphere_and_checked_tones() -> None:
    """(a) `s i t ¹¹ x o ³⁵` with Sinosphere codas + checked categories rejects metathesis."""
    gram = _sino_grammar()
    form = _build_sitxo_form(grammar=gram)

    # Guard active with both SINOSPHERE_ALLOWED_CODAS and checked_tone_categories:
    res_both = _mutate_form_sporadically(
        form,
        new_form_id="F_L06_CONCEPT_020_sp1",
        inventory=("s", "i", "t", "x", "o"),
        rng=np.random.default_rng(1501),
        kind="metathesis",
        grammar=gram,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
        checked_tone_categories=("D1", "D2"),
    )
    assert res_both is None

    # Guard active with ONLY checked_tone_categories (non-Sinosphere checked-tone preset):
    res_checked_only = _mutate_form_sporadically(
        form,
        new_form_id="F_L06_CONCEPT_020_sp2",
        inventory=("s", "i", "t", "x", "o"),
        rng=np.random.default_rng(1502),
        kind="metathesis",
        grammar=gram,
        allowed_codas=None,
        checked_tone_categories=("D1", "D2"),
    )
    assert res_checked_only is None

    # Guard active with ONLY allowed_codas (without checked tones):
    # `s i x t o` is blocked because `x` is outside `SINOSPHERE_ALLOWED_CODAS`
    # (any allowed fallback swap must keep all codas inside `SINOSPHERE_ALLOWED_CODAS`).
    res_coda_only = _mutate_form_sporadically(
        form,
        new_form_id="F_L06_CONCEPT_020_sp3",
        inventory=("s", "i", "t", "x", "o"),
        rng=np.random.default_rng(1503),
        kind="metathesis",
        grammar=gram,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
        checked_tone_categories=(),
    )
    if res_coda_only is not None:
        assert [s.symbol for s in res_coda_only[0].slots] != ["s", "i", "x", "t", "o"]


def test_iter15_b_sporadic_metathesis_backward_compatible_default_kwargs() -> None:
    """(b) Default kwargs (`allowed_codas=None, checked_tone_categories=()`) still allow swap."""
    gram = _sino_grammar()
    form = _build_sitxo_form(grammar=gram)

    res_default = _mutate_form_sporadically(
        form,
        new_form_id="F_L06_CONCEPT_020_sp_def",
        inventory=("s", "i", "t", "x", "o"),
        rng=np.random.default_rng(1504),
        kind="metathesis",
        grammar=gram,
    )
    assert res_default is not None
    mutated, applied_kind, _src, _tgt, _op = res_default
    assert applied_kind == "sporadic_metathesis"
    assert [s.symbol for s in mutated.slots] == ["s", "i", "x", "t", "o"]


def test_iter15_c_paradigm_cell_with_suffix_rejects_checked_flip_or_illicit_coda() -> None:
    """(c) Stem mutations on suffixed paradigm cells reject checked-status flips & bad codas."""
    gram = _sino_grammar()

    # 1. Direct `_apply_stem_mutation_to_form` on a suffixed checked cell `s i t ¹¹ - k a ³⁵`:
    #    stem = `s i t` (M_ROOT), suffix = `- k a` (M_SUF).
    #    (i) sub `t -> x` creates illicit coda & flips checked -> smooth => rejected.
    #    (ii) sub `t -> n` keeps licit Sinosphere coda `n` but flips checked -> smooth => rejected.
    #    (iii) sub `t -> k` preserves checked stop & licit Sinosphere coda => allowed.
    suf_slots = (
        SegSlot(slot_id="S0", symbol="s", morph_id="M_ROOT"),
        SegSlot(slot_id="S1", symbol="i", morph_id="M_ROOT"),
        SegSlot(slot_id="S2", symbol="t", morph_id="M_ROOT"),
        SegSlot(slot_id="S3", symbol="k", morph_id="M_SUF"),
        SegSlot(slot_id="S4", symbol="a", morph_id="M_SUF"),
    )
    suf_cell_form = syllabify_word(
        WordForm(
            form_id="F_L06_C01_pl",
            variety_id="L06",
            concept_id="CONCEPT_001",
            cell_id="pl",
            slots=suf_slots,
            boundaries=(
                BoundarySlot(
                    boundary_id="B_C01_0",
                    after_slot_index=2,
                    symbol="-",
                    left_morph_id="M_ROOT",
                    right_morph_id="M_SUF",
                ),
            ),
            morphs=(
                Morph(morph_id="M_ROOT", role=MorphRole.ROOT, etymon_id="E_001"),
                Morph(morph_id="M_SUF", role=MorphRole.SUFFIX, etymon_id="E_SUF_PL"),
            ),
            tones=(
                ToneAuto(
                    tone_id="T0",
                    targets=("L",),
                    docked_nucleus_slot_id="S1",
                    surface_chao="¹¹",
                    tone_category="D2",
                ),
                ToneAuto(
                    tone_id="T1",
                    targets=("M", "H"),
                    docked_nucleus_slot_id="S4",
                    surface_chao="³⁵",
                    tone_category="B1",
                ),
            ),
            syllables=(),
            etymon_id="E_001",
        ),
        grammar=gram,
    )

    assert (
        _apply_stem_mutation_to_form(
            suf_cell_form,
            new_form_id="F_L06_C01_pl_sub_x",
            op_desc=("sub", 2, "t", "x"),
            grammar=gram,
            allowed_codas=SINOSPHERE_ALLOWED_CODAS,
            checked_tone_categories=("D1", "D2"),
        )
        is None
    )
    assert (
        _apply_stem_mutation_to_form(
            suf_cell_form,
            new_form_id="F_L06_C01_pl_sub_n",
            op_desc=("sub", 2, "t", "n"),
            grammar=gram,
            allowed_codas=SINOSPHERE_ALLOWED_CODAS,
            checked_tone_categories=("D1", "D2"),
        )
        is None
    )
    ok_sub = _apply_stem_mutation_to_form(
        suf_cell_form,
        new_form_id="F_L06_C01_pl_sub_k",
        op_desc=("sub", 2, "t", "k"),
        grammar=gram,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
        checked_tone_categories=("D1", "D2"),
    )
    assert ok_sub is not None
    assert [s.symbol for s in ok_sub[0].slots] == ["s", "i", "k", "k", "a"]

    # 2. Swap on a suffixed cell `s i t ¹¹ x o ³⁵ - m a ⁵⁵`: swapping `t`/`x` flips
    #    syllable 0 from checked `sit` to smooth `six` and creates illicit coda `x`.
    swap_suf_slots = (
        SegSlot(slot_id="SW0", symbol="s", morph_id="M_ROOT"),
        SegSlot(slot_id="SW1", symbol="i", morph_id="M_ROOT"),
        SegSlot(slot_id="SW2", symbol="t", morph_id="M_ROOT"),
        SegSlot(slot_id="SW3", symbol="x", morph_id="M_ROOT"),
        SegSlot(slot_id="SW4", symbol="o", morph_id="M_ROOT"),
        SegSlot(slot_id="SW5", symbol="m", morph_id="M_SUF"),
        SegSlot(slot_id="SW6", symbol="a", morph_id="M_SUF"),
    )
    swap_suf_form = syllabify_word(
        WordForm(
            form_id="F_L06_C02_pl",
            variety_id="L06",
            concept_id="CONCEPT_002",
            cell_id="pl",
            slots=swap_suf_slots,
            boundaries=(
                BoundarySlot(
                    boundary_id="B_C02_0",
                    after_slot_index=4,
                    symbol="-",
                    left_morph_id="M_ROOT",
                    right_morph_id="M_SUF",
                ),
            ),
            morphs=(
                Morph(morph_id="M_ROOT", role=MorphRole.ROOT, etymon_id="E_002"),
                Morph(morph_id="M_SUF", role=MorphRole.SUFFIX, etymon_id="E_SUF_PL"),
            ),
            tones=(
                ToneAuto(
                    tone_id="TW0",
                    targets=("L",),
                    docked_nucleus_slot_id="SW1",
                    surface_chao="¹¹",
                    tone_category="D2",
                ),
                ToneAuto(
                    tone_id="TW1",
                    targets=("M", "H"),
                    docked_nucleus_slot_id="SW4",
                    surface_chao="³⁵",
                    tone_category="B1",
                ),
                ToneAuto(
                    tone_id="TW2",
                    targets=("H",),
                    docked_nucleus_slot_id="SW6",
                    surface_chao="⁵⁵",
                    tone_category="A1",
                ),
            ),
            syllables=(),
            etymon_id="E_002",
        ),
        grammar=gram,
    )
    assert (
        _apply_stem_mutation_to_form(
            swap_suf_form,
            new_form_id="F_L06_C02_pl_swap",
            op_desc=("swap", 2, "t", "x"),
            grammar=gram,
            allowed_codas=SINOSPHERE_ALLOWED_CODAS,
            checked_tone_categories=("D1", "D2"),
        )
        is None
    )

    # 3. End-to-end `apply_sporadic_branch_mutation` where citation form has a vowel-initial
    #    suffix (making stem-final `l` an onset, so liquid dissimilation `l..l -> l..r` is
    #    licit in citation `l a . l a`), while the suffixed plural cell has a consonant-initial
    #    suffix putting stem-final `l` in coda (`l a l . m a`), where `r` is outside
    #    `SINOSPHERE_ALLOWED_CODAS`: the citation form mutates, while the suffixed cell is
    #    protected and stays unmutated!
    cit_slots = (
        SegSlot(slot_id="CL0", symbol="l", morph_id="M_ROOT"),
        SegSlot(slot_id="CL1", symbol="a", morph_id="M_ROOT"),
        SegSlot(slot_id="CL2", symbol="l", morph_id="M_ROOT"),
        SegSlot(slot_id="CL3", symbol="a", morph_id="M_SUF_V"),
    )
    cit_form = syllabify_word(
        WordForm(
            form_id="F_L06_C03_sg",
            variety_id="L06",
            concept_id="CONCEPT_003",
            cell_id="sg",
            slots=cit_slots,
            boundaries=(
                BoundarySlot(
                    boundary_id="B_C03_SG",
                    after_slot_index=2,
                    symbol="-",
                    left_morph_id="M_ROOT",
                    right_morph_id="M_SUF_V",
                ),
            ),
            morphs=(
                Morph(morph_id="M_ROOT", role=MorphRole.ROOT, etymon_id="E_003"),
                Morph(morph_id="M_SUF_V", role=MorphRole.SUFFIX, etymon_id="E_SUF_SG"),
            ),
            tones=(
                ToneAuto(
                    tone_id="TC0",
                    targets=("M", "H"),
                    docked_nucleus_slot_id="CL1",
                    surface_chao="³⁵",
                    tone_category="B1",
                ),
                ToneAuto(
                    tone_id="TC1",
                    targets=("H",),
                    docked_nucleus_slot_id="CL3",
                    surface_chao="⁵⁵",
                    tone_category="A1",
                ),
            ),
            syllables=(),
            etymon_id="E_003",
        ),
        grammar=gram,
    )
    pl_slots = (
        SegSlot(slot_id="PL0", symbol="l", morph_id="M_ROOT"),
        SegSlot(slot_id="PL1", symbol="a", morph_id="M_ROOT"),
        SegSlot(slot_id="PL2", symbol="l", morph_id="M_ROOT"),
        SegSlot(slot_id="PL3", symbol="m", morph_id="M_SUF_C"),
        SegSlot(slot_id="PL4", symbol="a", morph_id="M_SUF_C"),
    )
    pl_form = syllabify_word(
        WordForm(
            form_id="F_L06_C03_pl",
            variety_id="L06",
            concept_id="CONCEPT_003",
            cell_id="pl",
            slots=pl_slots,
            boundaries=(
                BoundarySlot(
                    boundary_id="B_C03_PL",
                    after_slot_index=2,
                    symbol="-",
                    left_morph_id="M_ROOT",
                    right_morph_id="M_SUF_C",
                ),
            ),
            morphs=(
                Morph(morph_id="M_ROOT", role=MorphRole.ROOT, etymon_id="E_003"),
                Morph(morph_id="M_SUF_C", role=MorphRole.SUFFIX, etymon_id="E_SUF_PL"),
            ),
            tones=(
                ToneAuto(
                    tone_id="TP0",
                    targets=("M", "H"),
                    docked_nucleus_slot_id="PL1",
                    surface_chao="³⁵",
                    tone_category="B1",
                ),
                ToneAuto(
                    tone_id="TP1",
                    targets=("H",),
                    docked_nucleus_slot_id="PL4",
                    surface_chao="⁵⁵",
                    tone_category="A1",
                ),
            ),
            syllables=(),
            etymon_id="E_003",
        ),
        grammar=gram,
    )
    paradigm = InflectionalParadigm(
        paradigm_id="PAR_L06_C03",
        variety_id="L06",
        concept_id="CONCEPT_003",
        pos=PartOfSpeech.NOUN,
        stem_etymon_id="E_003",
        citation_cell_id="sg",
        cells=(
            ParadigmCell(cell_id="sg", is_citation=True, form=cit_form),
            ParadigmCell(cell_id="pl", is_citation=False, form=pl_form),
        ),
    )
    entry = LexemeEntry(
        concept_id="CONCEPT_003",
        pos=PartOfSpeech.NOUN,
        citation_forms=(cit_form,),
        paradigm=paradigm,
    )
    sp_res = apply_sporadic_branch_mutation(
        {"CONCEPT_003": entry},
        NoiseConfig(level=NoiseLevel.LIGHT_DEFAULT),
        branch_id="N04->L06",
        step_order=10,
        time_from_root_ky=3.5,
        rng=np.random.default_rng(1505),
        inventory=("l", "r", "a", "m"),
        kind="liquid_dissimilation",
        target_concept_ids=("CONCEPT_003",),
        grammar=gram,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS | {"l"},
        checked_tone_categories=("D1", "D2"),
    )
    updated_entry = sp_res.lexemes["CONCEPT_003"]
    assert [s.symbol for s in updated_entry.citation_forms[0].slots] == ["l", "a", "r", "a"]
    assert updated_entry.paradigm is not None
    pl_after = next(c.form for c in updated_entry.paradigm.cells if c.cell_id == "pl")
    # Suffixed cell kept its licit coda `l` instead of introducing illicit coda `r`.
    assert [s.symbol for s in pl_after.slots] == ["l", "a", "l", "m", "a"]


def test_iter15_d_non_sinosphere_checked_tone_fieldwork_slip_preserves_checked_coda() -> None:
    """(d) Non-Sinosphere (`allowed_codas=None`) fieldwork slips preserve checked-coda status."""
    # 1. In-inventory checked coda `-t` with non-checked neighbors (`ɾ`, `n`, `s`) ONLY:
    #    `p` has no neighbor in this minimal inventory, `a` has no neighbor, and coda `t`
    #    cannot slip to `ɾ`, `n`, or `s` because that would flip checked -> smooth.
    def _make_cvc(onset: str, vowel: str, coda: str, cat: str, chao: str) -> WordForm:
        slots = (
            SegSlot(slot_id="S0", symbol=onset, morph_id="M0"),
            SegSlot(slot_id="S1", symbol=vowel, morph_id="M0"),
            SegSlot(slot_id="S2", symbol=coda, morph_id="M0"),
        )
        wf = WordForm(
            form_id=f"F_L01_C_{onset}{vowel}{coda}",
            variety_id="L01",
            concept_id="CONCEPT_001",
            cell_id="citation",
            slots=slots,
            boundaries=(),
            morphs=(Morph(morph_id="M0", role=MorphRole.ROOT, etymon_id="E0"),),
            tones=(
                ToneAuto(
                    tone_id="T0",
                    targets=("H",),
                    docked_nucleus_slot_id="S1",
                    surface_chao=chao,
                    tone_category=cat,
                ),
            ),
            syllables=(),
            etymon_id="E0",
        )
        return syllabify_word(wf)

    checked_form_t = _make_cvc("w", "a", "t", "D1", "⁴⁴")
    # Inventory has NO checked-stop neighbor for `t` (only `ɾ`, `n`, `s`) and no neighbor for `w`/`a`.
    for seed in range(25):
        res_none = _apply_transcription_slip_to_form(
            checked_form_t,
            new_form_id=f"F_SLIP_NONE_{seed}",
            inventory=("w", "a", "t", "ɾ", "n", "s"),
            rng=np.random.default_rng(1510 + seed),
            allowed_codas=None,
            tone_realization_map=None,
            checked_tone_categories=("D1", "D2"),
        )
        assert res_none is None

    # When a checked-stop neighbor `k` IS in inventory alongside `ɾ`, `n`, `s`, coda `t`
    # slips strictly to checked `k`, never to `ɾ`/`n`/`s`.
    seen_codas: set[str] = set()
    for seed in range(30):
        res_ok = _apply_transcription_slip_to_form(
            checked_form_t,
            new_form_id=f"F_SLIP_OK_{seed}",
            inventory=("w", "a", "t", "k", "ɾ", "n", "s"),
            rng=np.random.default_rng(1540 + seed),
            allowed_codas=None,
            tone_realization_map=None,
            checked_tone_categories=("D1", "D2"),
        )
        assert res_ok is not None
        noisy_form = syllabify_word(res_ok[0])
        by_id = {s.slot_id: s for s in noisy_form.slots}
        assert is_checked_syllable(noisy_form.syllables[0], by_id) is True
        seen_codas.add(noisy_form.slots[-1].symbol)
    assert seen_codas == {"k"}

    # 2. Smooth coda `-s` with checked affricate neighbor `ts` in inventory: must NOT slip
    #    smooth `-s` into checked `-ts` under `checked_tone_categories=("D1", "D2")`.
    smooth_form_s = _make_cvc("w", "a", "s", "A1", "⁵⁵")
    for seed in range(20):
        res_s = _apply_transcription_slip_to_form(
            smooth_form_s,
            new_form_id=f"F_SLIP_SM_{seed}",
            inventory=("w", "a", "s", "ts"),
            rng=np.random.default_rng(1580 + seed),
            allowed_codas=None,
            tone_realization_map=None,
            checked_tone_categories=("D1", "D2"),
        )
        assert res_s is None

    # 3. `inventory=None` fallback path on checked coda `-d` (whose curated neighbors include
    #    both checked `t, b, g, dz` and non-checked `ð, ɾ`): whenever a slip lands on the coda
    #    slot, it MUST preserve checked status (`_is_checked_coda_segment(new) == True`).
    checked_form_d = _make_cvc("w", "a", "d", "D2", "²²")
    coda_slips_seen = 0
    for seed in range(80):
        res_fb = _apply_transcription_slip_to_form(
            checked_form_d,
            new_form_id=f"F_SLIP_FB_{seed}",
            inventory=None,
            rng=np.random.default_rng(1600 + seed),
            allowed_codas=None,
            tone_realization_map=None,
            checked_tone_categories=("D1", "D2"),
        )
        if res_fb is None:
            continue
        noisy_fb = res_fb[0]
        new_coda = noisy_fb.slots[2].symbol
        assert _is_checked_coda_segment(new_coda) is True
        if new_coda != "d":
            coda_slips_seen += 1
    assert coda_slips_seen > 0


def test_iter15_e_validator_catches_synthetic_sixto_blind_and_passes_regen_21404(
    tmp_path: Path,
) -> None:
    """(e) `validate_bundle` passes regenerated `tonal_sinosphere` seed=21404 with 0 errors/warnings
    and catches synthetic `s i x ¹¹ t o ³⁵` and checked-on-smooth-tone rows under `--blind-leaf-bundle`."""
    base_cfg = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        family_id="SYNTH_V16_FAM_04",
        seed=21404,
    )
    cfg_data = base_cfg.model_dump(mode="python")
    cfg_data["tree"] = {**cfg_data["tree"], "num_leaves": 6}
    cfg_data["lexicon"] = {**cfg_data["lexicon"], "num_core_concepts": 80}
    cfg = SimulationConfig.model_validate(cfg_data)

    bundle = simulate_family(cfg)
    exp = export_simulation_bundle(bundle, tmp_path, blind_leaf_bundle=True)
    rep_clean = exp.validation_report
    assert rep_clean.ok, f"Unexpected validation errors: {rep_clean.errors}"
    assert len(rep_clean.errors) == 0
    assert len(rep_clean.warnings) == 0

    bundle_root = exp.bundle_root
    # Verify CONCEPT_020 in truth leaf L06 kept its clean checked syllable `s i t ¹¹ ...`
    # (never metathesizing `-t` to illicit fricative coda `-x` as in `s i x ¹¹ t o ³⁵`).
    forms_loans_path = bundle_root / "truth" / "cldf_truth" / "forms_loans.csv"
    l06_c20_rows: list[dict[str, str]] = []
    with forms_loans_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["Raw_Language_ID"] == "L06" and row["Parameter_ID"] == "CONCEPT_020":
                l06_c20_rows.append(row)
    assert len(l06_c20_rows) == 1
    seg_toks_c20 = l06_c20_rows[0]["Segments"].split()
    assert seg_toks_c20[1:4] == ["i", "t", "¹¹"]
    assert l06_c20_rows[0]["Segments"] != "s i x ¹¹ t o ³⁵"
    blind_form_id = l06_c20_rows[0]["Form_ID"]
    blind_lang_id = l06_c20_rows[0]["Language_ID"]
    assert blind_lang_id != "L06"  # Confirm leaf ID is actually blinded!

    # Tamper ONLY `solver_input/cldf/forms.csv` (using blinded Language_ID `blind_lang_id`)
    # to inject `s i x ¹¹ t o ³⁵` and update `cldf_sha256` so only check (c3) fires.
    solver_forms_path = bundle_root / "solver_input" / "cldf" / "forms.csv"
    with solver_forms_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    tampered = False
    for row in rows:
        if row["ID"] == blind_form_id:
            row["Form"] = "six¹¹to³⁵"
            row["Segments"] = "s i x ¹¹ t o ³⁵"
            tampered = True
    assert tampered
    with solver_forms_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Refresh cldf_sha256 in solver_input/blind_manifest.json so hash validation doesn't mask (c3).
    bm_path = bundle_root / "solver_input" / "blind_manifest.json"
    import json

    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    bm["cldf_sha256"] = compute_cldf_dataset_sha256(bundle_root / "solver_input" / "cldf")
    bm_path.write_text(json.dumps(bm, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rep_bad = validate_bundle(bundle_root)
    assert not rep_bad.ok
    assert any(
        "checked-tone syllable licensing" in err and blind_form_id in err
        for err in rep_bad.errors
    ), f"Expected checked-tone licensing error for {blind_form_id}, got: {rep_bad.errors}"
    assert any(
        "illicit coda consonant" in err and blind_form_id in err and "coda(x)" in err
        for err in rep_bad.errors
    ), f"Expected illicit coda error for {blind_form_id}, got: {rep_bad.errors}"

    # Also verify reverse direction: checked stop coda `-t` carrying an exclusively smooth tone
    # (`⁵¹` = C1 on truth L06) is flagged by check (c3) without triggering illicit-coda error.
    for row in rows:
        if row["ID"] == blind_form_id:
            row["Form"] = "sit⁵¹xo³⁵"
            row["Segments"] = "s i t ⁵¹ x o ³⁵"
    with solver_forms_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    bm["cldf_sha256"] = compute_cldf_dataset_sha256(bundle_root / "solver_input" / "cldf")
    bm_path.write_text(json.dumps(bm, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rep_bad_rev = validate_bundle(bundle_root)
    assert not rep_bad_rev.ok
    assert any(
        "checked-tone syllable licensing" in err
        and blind_form_id in err
        and "checked(t)+smooth_tone(⁵¹)" in err
        for err in rep_bad_rev.errors
    ), f"Expected checked+smooth_tone error for {blind_form_id}, got: {rep_bad_rev.errors}"
    assert not any("illicit coda consonant" in err for err in rep_bad_rev.errors)
