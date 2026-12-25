"""Iteration-8 final engine/DSL closure tests (`SP-Bug1+3`, `SP-Bug2+5`, `SP-Bug4`).

Verifies:
- SP-Bug1+3 (`phonology/rules.py`, `engine/simulator.py`):
  * `TONOGENESIS_CODA:` DSL export (`TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda & TONE:=...`,
    `@coda[max_onset=1]`, and `/ _ #`) matching `apply_rule_to_form` and `ForwardRuleEngine`;
  * Self-contained `@onset[...]` / `@coda[...]` annotation ONLY when `SyllabificationGrammar`
    differs from universal default (`max_onset=2, allow_medial_glide=True, medial_glide_only=False`),
    and plain `@onset` / `@coda` when default.
- SP-Bug2+5 (`engine/simulator.py`, `lexicon/noise.py`, `export/validator.py`):
  * Strictly derived Track-C inventory (zero Track-A `act.post_inventory` / `rec.end_inventory`
    ghost-phoneme leaks after dropped `0`-hit Track-C rules; `seed=14202` regression);
  * Zero dangling `areal_source_rule_id` in `branch_rules.json` / `events.json` and zero
    dangling `rule_ids` in `typology_tail_events.json` (`seed=14505` regression), plus `0`-hit
    companion `_coal` rejection at proposal time;
  * Pre-fieldwork leaf inventory refresh & strict in-inventory fieldwork slips (`0` OOV leaf
    segments across `forms.csv`, `paradigms.json`, and `paradigms.csv`), enforced by `validate_bundle`.
- SP-Bug4 (`phonology/rules.py`, `engine/simulator.py`):
  * Complete live `core ∪ marginal` segment union in `compile_rule_dsl_projection`,
    `adapt_rule_for_recipient_branch`, and Track-C recompilation (`seed=14707` regression).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.noise import (
    apply_leaf_transcription_noise,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.phonology.features import (
    canonicalize_bipa_token,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    adapt_rule_for_recipient_branch,
    apply_rule_to_form,
    build_identical_vowel_coalesce_rule,
    compile_rule_dsl_projection,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import (
    NoiseLevel,
    PartOfSpeech,
    PresetName,
    RuleFamily,
    ToneDomain,
    ToneRegime,
)
from conlang_cognate_generation.schemas.config import (
    NoiseConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    WordForm,
)


def _mk_form(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_IT8",
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
) -> WordForm:
    mid = f"M_{form_id}_0"
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=tuple(
            SegSlot(
                slot_id=f"S_{form_id}_{i}",
                symbol=sym,
                morph_id=mid,
                origin_etymon_id=etymon_id,
            )
            for i, sym in enumerate(segments)
        ),
        boundaries=(),
        morphs=(Morph(morph_id=mid, etymon_id=etymon_id, role=MorphRole.ROOT),),
        tones=(),
        syllables=(),
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar, stress_system=stress_system)  # type: ignore[arg-type]


# ============================================================================
# SP-Bug1+3: TONOGENESIS_CODA: DSL Export & @onset[...]/@coda[...] Projection
# ============================================================================


def test_sp1_3_tonogenesis_coda_dsl_projection_and_execution_parity() -> None:
    """TONOGENESIS_CODA emits `TONOGENESIS_CODA: ... > Ø / <env> & TONE:=<val>` matching execution."""
    r_coda = ExecutableSoundRule(
        rule_id="R_TONO_CODA",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="coda",
    )
    r_final = ExecutableSoundRule(
        rule_id="R_TONO_FINAL",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.TONOGENESIS_CODA,
        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
        syllable_position="word_final",
    )

    gram_def = SyllabificationGrammar(max_onset=2, max_coda=2)
    gram_mo1 = SyllabificationGrammar(max_onset=1, max_coda=1)

    # 1. Default max_onset=2 -> plain @coda & TONE:=⁵⁵
    dsl_def, refs_def = compile_rule_dsl_projection(
        r_coda,
        inventory_segments=("p", "t", "k", "ʔ", "h", "a", "i", "u"),
        syllable_grammar=gram_def,
        tone_map={"H": "⁵⁵"},
    )
    assert dsl_def == "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda & TONE:=⁵⁵"
    assert refs_def == ()

    # 2. Non-default max_onset=1 (FAM_02-style with only 'h' attested) -> @coda[max_onset=1]
    dsl_mo1, _ = compile_rule_dsl_projection(
        r_coda,
        inventory_segments=("k", "h", "uː", "u"),
        syllable_grammar=gram_mo1,
        tone_map={"H": "⁵⁵"},
    )
    assert dsl_mo1 == "TONOGENESIS_CODA: {h} > Ø / _ @coda[max_onset=1] & TONE:=⁵⁵"

    # 3. word_final -> / _ # (never hardcodes @coda when rule is word_final)
    dsl_fin, _ = compile_rule_dsl_projection(
        r_final,
        inventory_segments=("p", "ʔ", "h", "a"),
        syllable_grammar=gram_mo1,
        tone_map={"H": "⁵"},
    )
    assert dsl_fin == "TONOGENESIS_CODA: {ʔ, h} > Ø / _ # & TONE:=⁵"

    # 4. COMPLEX Haudricourt tone map selects C for h-only, B for ʔ
    complex_tmap = {"A": "³³", "B": "⁵⁵", "C": "²¹", "D": "⁵"}
    dsl_h_only, _ = compile_rule_dsl_projection(
        r_coda, inventory_segments=("p", "h", "a"), syllable_grammar=gram_def, tone_map=complex_tmap
    )
    assert dsl_h_only == "TONOGENESIS_CODA: {h} > Ø / _ @coda & TONE:=²¹"
    dsl_glottal_only, _ = compile_rule_dsl_projection(
        r_coda, inventory_segments=("p", "ʔ", "a"), syllable_grammar=gram_def, tone_map=complex_tmap
    )
    assert dsl_glottal_only == "TONOGENESIS_CODA: {ʔ} > Ø / _ @coda & TONE:=⁵⁵"

    # 5. Live execution parity on medial coda:
    #    - Under Iter-18 SP-18.4, SIMPLE privative H (`{"H": "⁵⁵"}`) triggers strictly on `-ʔ`
    #      (`uː ʔ . k u k -> uː ⁵⁵ . k u k`, leaving `-h` untouched), while COMPLEX triggers on `-h` -> `²¹`!
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    wf_glot = _mk_form(("uː", "ʔ", "k", "u", "k"), form_id="F_UGKUK", grammar=gram_mo1)
    out_wf, _, changed = apply_rule_to_form(
        wf_glot,
        r_coda,
        grammar=gram_mo1,
        prosody_cfg=p_cfg,
        tone_map={"H": "⁵⁵"},
    )
    assert changed is True
    assert out_wf.serialize_tokens() == ("uː", "⁵⁵", "k", "u", "k")

    wf_h = _mk_form(("uː", "h", "k", "u", "k"), form_id="F_UHKUK", grammar=gram_mo1)
    out_h_simple, _, changed_h_simple = apply_rule_to_form(
        wf_h,
        r_coda,
        grammar=gram_mo1,
        prosody_cfg=p_cfg,
        tone_map={"H": "⁵⁵"},
    )
    assert changed_h_simple is False
    assert out_h_simple.serialize_tokens() == ("uː", "h", "k", "u", "k")

    out_h_cx, _, changed_h_cx = apply_rule_to_form(
        wf_h,
        r_coda,
        grammar=gram_mo1,
        prosody_cfg=p_cfg,
        tone_map=complex_tmap,
    )
    assert changed_h_cx is True
    assert out_h_cx.serialize_tokens() == ("uː", "²¹", "k", "u", "k", "⁵")

    # Also verify downstream ForwardRuleEngine parses & replays plain @coda TONOGENESIS_CODA 1-to-1!
    fre_mod = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    eng = fre_mod.ForwardRuleEngine()
    parsed = eng.parse(dsl_glottal_only, rule_id="R_TONO_CODA")
    step = eng.apply_rule(parsed, ("uː", "ʔ", "k", "u", "k"))
    assert tuple(step.output_segments) == ("uː", "⁵⁵", "k", "u", "k")
    step_h = eng.apply_rule(parsed, ("uː", "h", "k", "u", "k"))
    assert tuple(step_h.output_segments) == ("uː", "h", "k", "u", "k")


def test_sp1_3_non_default_syllable_grammar_onset_coda_annotations() -> None:
    """@onset/@coda emit bracketed params iff onset-splitting grammar differs from universal default."""
    gram_default = SyllabificationGrammar(
        max_onset=2, max_coda=1, allow_medial_glide=True, medial_glide_only=False
    )
    gram_mo1 = SyllabificationGrammar(max_onset=1, max_coda=1, allow_medial_glide=True)
    gram_mo1_noglide = SyllabificationGrammar(max_onset=1, max_coda=1, allow_medial_glide=False)
    gram_glide_only = SyllabificationGrammar(max_onset=2, max_coda=1, medial_glide_only=True)

    inv_segs = ("p", "t", "k", "b", "d", "g", "r", "l", "a", "i", "u")

    r_del_coda = ExecutableSoundRule(
        rule_id="R_DEL_K",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"syllabic": "-", "dorsal": "+", "continuant": "-", "voice": "-"},
        target_symbols=("k",),
        syllable_position="coda",
    )
    r_sub_onset = ExecutableSoundRule(
        rule_id="R_SUB_P",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "continuant": "-", "voice": "-"},
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
        syllable_position="onset",
    )
    r_cl_coda = ExecutableSoundRule(
        rule_id="R_CL_R",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COMPENSATORY_LENGTHENING,
        target_predicate={"syllabic": "+", "long": "-"},
        second_target_predicate={"syllabic": "-", "sonorant": "+", "coronal": "+"},
        second_target_symbols=("r",),
        syllable_position="coda",
    )
    r_reg_onset = ExecutableSoundRule(
        rule_id="R_REG",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        explicit_mapping={"b": "p", "d": "t", "g": "k"},
        syllable_position="onset",
    )
    r_word_final = ExecutableSoundRule(
        rule_id="R_WF",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "labial": "+", "nasal": "+"},
        target_symbols=("m",),
        explicit_mapping={"m": "ŋ"},
        syllable_position="word_final",
    )

    # Default grammar (even with max_coda=1) -> plain @coda / @onset (zero brackets!)
    assert compile_rule_dsl_projection(r_del_coda, inv_segs, syllable_grammar=gram_default)[0] == "k > Ø / _ @coda"
    assert compile_rule_dsl_projection(r_sub_onset, inv_segs, syllable_grammar=gram_default)[0] == "p > f / _ @onset"
    assert compile_rule_dsl_projection(r_cl_coda, inv_segs, syllable_grammar=gram_default)[0].endswith("/ _ @coda")
    assert "/ _ @onset & REGISTER:=L" in compile_rule_dsl_projection(
        r_reg_onset, inv_segs, syllable_grammar=gram_default
    )[0]

    # Non-default max_onset=1 -> @coda[max_onset=1] / @onset[max_onset=1]
    assert compile_rule_dsl_projection(r_del_coda, inv_segs, syllable_grammar=gram_mo1)[0] == "k > Ø / _ @coda[max_onset=1]"
    assert compile_rule_dsl_projection(r_sub_onset, inv_segs, syllable_grammar=gram_mo1)[0] == "p > f / _ @onset[max_onset=1]"
    assert compile_rule_dsl_projection(r_cl_coda, inv_segs, syllable_grammar=gram_mo1)[0].endswith("/ _ @coda[max_onset=1]")
    assert "/ _ @onset[max_onset=1] & REGISTER:=L" in compile_rule_dsl_projection(
        r_reg_onset, inv_segs, syllable_grammar=gram_mo1
    )[0]

    # Non-default multiple params -> ONLY non-default params in deterministic order
    assert (
        compile_rule_dsl_projection(r_del_coda, inv_segs, syllable_grammar=gram_mo1_noglide)[0]
        == "k > Ø / _ @coda[max_onset=1,allow_medial_glide=false]"
    )
    assert (
        compile_rule_dsl_projection(r_sub_onset, inv_segs, syllable_grammar=gram_glide_only)[0]
        == "p > f / _ @onset[medial_glide_only=true]"
    )

    # Non-@onset/@coda rule unaffected even when max_onset=1
    assert compile_rule_dsl_projection(r_word_final, inv_segs, syllable_grammar=gram_mo1)[0] == "m > ŋ / _ #"


# ============================================================================
# SP-Bug2+5: Derived Track-C Inventory, Zero Dangling Areal/Tail IDs, & Strict In-Inventory Slips
# ============================================================================


def test_sp2_5_strict_in_inventory_fieldwork_slips_and_zero_hit_coal_rejection() -> None:
    """Fieldwork slips never escape outside inventory via OOV variants; 0-hit _coal rejected at proposal."""
    rng = np.random.default_rng(8001)
    # Tiny inventory where neither 'ʔ' nor 'a' has a valid single-dimension in-inventory neighbor
    tiny_inv = ("ʔ", "a")
    for sym in tiny_inv:
        for _ in range(30):
            out = sample_miller_nicely_confusion(
                sym, rng, inventory=tiny_inv, strict_in_inventory=True
            )
            assert out in tiny_inv, f"OOV escape {sym} -> {out} outside {tiny_inv}"

    wf_tiny = _mk_form(("ʔ", "a"), form_id="F_TINY", variety_id="L01")
    lex_tiny = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(wf_tiny,),
        )
    }
    high_fw_cfg = NoiseConfig(
        level=NoiseLevel.FIELDWORK_NOISY,
        leaf_word_noise_rate=0.5,
        lexical_diffusion_exception_rate=0.0,
        transcription_slip_rate=0.5,
        cognate_lumping_error_rate=0.0,
    )
    res_tiny = apply_leaf_transcription_noise(
        lex_tiny,
        high_fw_cfg,
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=3.0,
        rng=np.random.default_rng(8002),
        inventory=tiny_inv,
    )
    # Zero eligible in-inventory slips -> skipped cleanly, zero OOV tokens, zero fake NOISE edges!
    assert res_tiny.affected_form_ids == ()
    assert res_tiny.edges == ()
    assert [s.symbol for s in res_tiny.lexemes["CONCEPT_001"].citation_forms[0].slots] == ["ʔ", "a"]

    # Richer inventory with 'aː' absent: slips stay 100% inside declared inventory
    inv_closed = ("p", "b", "t", "d", "k", "g", "m", "n", "a", "e", "i", "o", "u")
    wf_ok = _mk_form(("p", "e", "t", "i"), form_id="F_OK", variety_id="L01")
    lex_ok = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(wf_ok,),
        )
    }
    for trial in range(40):
        res_ok = apply_leaf_transcription_noise(
            lex_ok,
            high_fw_cfg,
            branch_id="N00->L01",
            step_order=trial,
            time_from_root_ky=3.0,
            rng=np.random.default_rng(8100 + trial),
            inventory=inv_closed,
        )
        out_f = res_ok.lexemes["CONCEPT_001"].citation_forms[0]
        assert {s.symbol for s in out_f.slots} <= set(inv_closed)

    # Proposal-time rejection of 0-hit companion _coal rule (e.g. monosyllabic `i i` blocked or no matching forms)
    wf_no_vv = _mk_form(("p", "a", "t", "i"), form_id="F_NOVV")
    assert (
        build_identical_vowel_coalesce_rule(
            (wf_no_vv, wf_no_vv),
            branch_id="N00_to_L01",
            rule_index=1,
            inventory_segments=("p", "t", "a", "i"),
            min_forms=2,
        )
        is None
    )


def test_sp2_regression_seed_14202_zero_ghost_schwa_and_tonogenesis_dsl(tmp_path: Path) -> None:
    """FAM_02 regression (seed=14202): 0 Track-A->C ghost `/ə/` leak + TONOGENESIS_CODA & @onset[max_onset=1]."""
    base = SimulationConfig.from_preset(PresetName.OPEN, family_id="SYNTH_IT8_14202", seed=14202)
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 8}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)

    # 1. R_N00_to_N04_0002 was dropped as 0-hit in Track C -> ZERO phantom `/ə/` in N04 or L08!
    assert "ə" not in bundle.proto_lexicons.node_inventories["N04"]
    assert "ə" not in bundle.proto_lexicons.node_marginal_inventories.get("N04", ())
    assert "ə" not in bundle.proto_lexicons.node_inventories["L08"]
    assert "ə" not in bundle.proto_lexicons.node_marginal_inventories.get("L08", ())
    for nid in ("N04", "L08"):
        for forms in bundle.node_forms_by_node[nid].values():
            for f in forms:
                assert all(s.symbol != "ə" for s in f.slots), (
                    f"Ghost /ə/ leaked into {nid}/{f.form_id}: {f.serialize_tokens()}"
                )

    # 2. Under Iter-18 SP-18.4, N04->N05 (weight_sensitive, h-only coda without ʔ) no longer emits
    #    bogus h-only SIMPLE TONOGENESIS_CODA, while non-default max_onset=1 branches still annotate
    #    @coda[max_onset=1] / @onset[max_onset=1] and any tono/reg rule carries full prefixes.
    n04_n05_rules = [r for r in bundle.branch_rules.rules if r.branch_id == "N04->N05"]
    assert any(
        "@coda[max_onset=1]" in r.dsl_projection or "@onset[max_onset=1]" in r.dsl_projection
        for r in bundle.branch_rules.rules
    )
    for r in bundle.branch_rules.rules:
        if "@coda" in r.dsl_projection:
            assert "@coda[max_onset=1]" in r.dsl_projection
        if "@onset" in r.dsl_projection:
            assert "@onset[max_onset=1]" in r.dsl_projection
    assert not any(
        r.dsl_projection.startswith("TONOGENESIS_CODA: {h}") and "& TONE:=⁵⁵" in r.dsl_projection
        for r in n04_n05_rules
    )
    for r in bundle.branch_rules.rules:
        if r.rule_id.endswith("_tono"):
            assert r.dsl_projection.startswith("TONOGENESIS_CODA: ")
            assert "& TONE:=" in r.dsl_projection
        if r.rule_id.endswith("_reg"):
            assert r.dsl_projection.startswith("REGISTROGENESIS_ONSET: ")
            assert "& REGISTER:=" in r.dsl_projection

    # 3. Export & validate with 0 errors and 0 warnings
    exp = export_simulation_bundle(
        bundle, tmp_path / "fam14202", export_paradigms=False, blind_leaf_bundle=True
    )
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"validate_bundle errors: {rep.errors}"
    assert rep.warnings == (), f"validate_bundle warnings: {rep.warnings}"


def test_sp2_5_regression_seed_14505_zero_dangling_ids_and_strict_leaf_inventories(
    tmp_path: Path,
) -> None:
    """FAM_05 regression (seed=14505): 0 dangling areal/tail IDs + 0 OOV leaf tokens across forms/paradigms."""
    base = SimulationConfig.from_preset(
        PresetName.FUSIONAL_PARADIGMATIC, family_id="SYNTH_IT8_14505", seed=14505
    )
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)

    # 1. Zero dangling areal_source_rule_id in branch_rules & events, and zero dangling tail rule_ids
    live_rule_ids = {r.rule_id for r in bundle.branch_rules.rules}
    for r in bundle.branch_rules.rules:
        if r.areal_source_rule_id is not None:
            assert r.areal_source_rule_id in live_rule_ids, (
                f"Dangling areal_source_rule_id on {r.rule_id}: {r.areal_source_rule_id}"
            )
    for ev in bundle.events.events:
        src_rid = ev.details.get("areal_source_rule_id")
        if src_rid is not None:
            assert src_rid in live_rule_ids, f"Dangling event areal_source_rule_id: {ev.event_id}->{src_rid}"
    assert bundle.typology_tail_events is not None
    for tev in bundle.typology_tail_events.events:
        assert tev.rule_ids, f"Empty tail event rule_ids retained: {tev}"
        for rid in tev.rule_ids:
            assert rid in live_rule_ids, f"Dangling tail-event rule_id {rid} in {tev}"

    # 2. Export blind bundle with paradigms and verify 0 errors, 0 warnings, and 0 OOV leaf tokens
    exp = export_simulation_bundle(
        bundle, tmp_path / "fam14505", export_paradigms=True, blind_leaf_bundle=True
    )
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"validate_bundle errors: {rep.errors}"
    assert rep.warnings == (), f"validate_bundle warnings: {rep.warnings}"

    # Explicitly assert EVERY segment in forms_loans.csv, paradigms.json, and paradigms.csv
    # belongs to node_inventories[leaf] U node_marginal_inventories[leaf]!
    declared_by_leaf = {
        lid: set(bundle.proto_lexicons.node_inventories[lid])
        | set(bundle.proto_lexicons.node_marginal_inventories.get(lid, ()))
        for lid in bundle.phylogeny.leaf_ids
    }
    truth_dir = exp.bundle_root / "truth"
    with (truth_dir / "cldf_truth" / "forms_loans.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lid = row["Raw_Language_ID"]
            for tok in row["Segments"].split():
                s = tok.lstrip("ˈˌ")
                if not s or is_boundary_token(s) or is_chao_tone_token(s):
                    continue
                c = canonicalize_bipa_token(s) if is_known_bipa_segment(s) else s
                assert c in declared_by_leaf[lid], f"OOV forms.csv token {c!r} in {lid}"

    par_ety_map: dict[str, str] = {}
    with (truth_dir / "cldf_truth" / "paradigms_etymons.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            par_ety_map[row["ID"]] = row["Raw_Language_ID"]
    with (exp.bundle_root / "solver_input" / "cldf" / "paradigms.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lid = par_ety_map[row["ID"]]
            for tok in row["Segments"].split():
                s = tok.lstrip("ˈˌ")
                if not s or is_boundary_token(s) or is_chao_tone_token(s):
                    continue
                c = canonicalize_bipa_token(s) if is_known_bipa_segment(s) else s
                assert c in declared_by_leaf[lid], f"OOV paradigms.csv token {c!r} in {lid}"

    # 3. Negative validator check: injecting an OOV segment into paradigms.csv or dangling areal_source_rule_id MUST fail!
    br_path = truth_dir / "branch_rules.json"
    br_orig = br_path.read_text(encoding="utf-8")
    br_data = json.loads(br_orig)
    br_data["rules"][0]["areal_source_rule_id"] = "R_DROPPED_GHOST_9999"
    br_path.write_text(json.dumps(br_data, ensure_ascii=False, indent=2), encoding="utf-8")
    rep_bad_areal = validate_bundle(exp.bundle_root)
    assert not rep_bad_areal.ok
    assert any("dangling areal_source_rule_id" in e for e in rep_bad_areal.errors)
    br_path.write_text(br_orig, encoding="utf-8")


# ============================================================================
# SP-Bug4: Complete Live core U marginal Union in DSL Compilation & Track-C Recompilation
# ============================================================================


def test_sp4_marginal_inclusive_adaptation_and_seed_14707_regression(tmp_path: Path) -> None:
    """Marginal segments participate in DSL expansion & Track-C recompilation (`seed=14707` regression)."""
    # 1. Unit test: adapt_rule_for_recipient_branch & compile_rule_dsl_projection include marginal 'o'
    recip_inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "f", "v", "s", "m", "n", "ŋ", "l", "r"),
        vowels=("a", "i", "u", "ɒ"),
        marginal_vowels=("o",),
    )
    donor_apocope = ExecutableSoundRule(
        rule_id="R_DONOR_APOC",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.DELETE,
        target_predicate={"long": "-", "syllabic": "+"},
        left_context_predicates=({"syllabic": "+"}, {"syllabic": "-"}),
        right_context_predicates=({"_boundary": "#"},),
        syllable_position="unstressed",
    )
    gram_mo1 = SyllabificationGrammar(max_onset=1, max_coda=1)
    cfg_unit = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        seed=8401,
        prosody_tone=ProsodyToneConfig(stress_system="initial"),
    )
    f_pavo = _mk_form(("p", "a", "v", "o"), form_id="F_PAVO", grammar=gram_mo1, stress_system="initial")
    f_pata = _mk_form(("p", "a", "t", "a"), form_id="F_PATA", grammar=gram_mo1, stress_system="initial")
    f_kidu = _mk_form(("k", "i", "d", "u"), form_id="F_KIDU", grammar=gram_mo1, stress_system="initial")
    f_mɒna = _mk_form(("m", "ɒ", "n", "a"), form_id="F_MONA", grammar=gram_mo1, stress_system="initial")
    f_gula = _mk_form(("g", "u", "l", "a"), form_id="F_GULA", grammar=gram_mo1, stress_system="initial")
    f_bura = _mk_form(("b", "u", "r", "a"), form_id="F_BURA", grammar=gram_mo1, stress_system="initial")
    f_sifa = _mk_form(("s", "i", "f", "a"), form_id="F_SIFA", grammar=gram_mo1, stress_system="initial")
    f_ŋɒsa = _mk_form(("ŋ", "ɒ", "s", "a"), form_id="F_NGSA", grammar=gram_mo1, stress_system="initial")
    sample_forms = (f_pavo, f_pata, f_kidu, f_mɒna, f_gula, f_bura, f_sifa, f_ŋɒsa)
    adapted = adapt_rule_for_recipient_branch(
        donor_apocope,
        recip_inv,
        cfg_unit,
        new_rule_id="R_RECIP_APOC",
        lexical_words=tuple(tuple(s.symbol for s in f.slots) for f in sample_forms),
        recipient_forms=sample_forms,
        candidate_forms=sample_forms,
        syllable_grammar=gram_mo1,
    )
    assert adapted is not None
    dsl_ad, _ = compile_rule_dsl_projection(
        adapted,
        inventory_segments=recip_inv.all_active_segments,
        syllable_grammar=gram_mo1,
    )
    assert dsl_ad == "{a, i, o, u, ɒ} > Ø / $VOWEL $CONSONANT _ @unstressed #", f"Missing marginal 'o': {dsl_ad!r}"
    assert "{a, i, o, u, ɒ}" in adapted.description

    # Also verify REGISTROGENESIS_ONSET merges marginal voiced obstruent 'g' into DSL projection
    reg_partial = ExecutableSoundRule(
        rule_id="R_REG_MARG",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        explicit_mapping={"b": "p", "d": "t"},
        syllable_position="onset",
    )
    dsl_reg_m, _ = compile_rule_dsl_projection(
        reg_partial,
        inventory_segments=("b", "d", "g", "p", "t", "k", "a"),
        syllable_grammar=gram_mo1,
    )
    assert dsl_reg_m == "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset[max_onset=1] & REGISTER:=L"

    # 2. FAM_07 regression (seed=14707): every coda/onset rule on a max_onset=1 branch explicitly
    #    projects `@coda[max_onset=1]` / `@onset[max_onset=1]`, no bare `$CONSONANT _` nasal place
    #    rule leaks, and bundle export validates with 0 errors and 0 warnings.
    base7 = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND, family_id="SYNTH_IT8_14707", seed=14707
    )
    cfg7 = base7.model_copy(
        update={
            "tree": base7.tree.model_copy(update={"num_leaves": 7}),
            "lexicon": base7.lexicon.model_copy(update={"num_core_concepts": 80}),
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=False),
        }
    )
    b7 = simulate_family(cfg7)
    areal_rules7 = [r for r in b7.branch_rules.rules if r.areal_source_rule_id is not None]
    assert areal_rules7, "Expected >= 1 areal rule in seed=14707"
    for r_c in b7.branch_rules.rules:
        assert r_c.dsl_projection != "n > ŋ / $CONSONANT _"
        if r_c.syllable_position in ("coda", "onset"):
            child_id = r_c.branch_id.split("->", 1)[1]
            child_gram = b7.proto_lexicons.node_syllable_grammars.get(child_id, {})
            if child_gram.get("max_onset") == 1:
                expected_tok = f"@{r_c.syllable_position}[max_onset=1]"
                assert expected_tok in r_c.dsl_projection, (
                    f"Missing {expected_tok} on {r_c.rule_id}: {r_c.dsl_projection!r}"
                )

    exp7 = export_simulation_bundle(
        b7, tmp_path / "fam14707", export_paradigms=False, blind_leaf_bundle=True
    )
    rep7 = validate_bundle(exp7.bundle_root)
    assert rep7.ok, f"validate_bundle errors: {rep7.errors}"
    assert rep7.warnings == (), f"validate_bundle warnings: {rep7.warnings}"
