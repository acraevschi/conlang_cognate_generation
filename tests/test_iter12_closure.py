"""Iteration-12 SynthPhylo Closure Tests (`SP-C1` & `SP-C2`, Opus `#330` Consensus).

Verifies both Iter-12 closure fixes:
1. `SP-C1`: `primary_stressed_syllable_index` and `primary_stressed_vowel_index`
   respect `"final"` stress head direction (rightmost stressed domain on multi-domain
   `+` compounds), matching `cldf_writer.apply_stress_mark_to_form_tokens` and
   `ForwardRuleEngine` (`STRESS > final`), while preserving leftmost default (`None`).
   Also wired through `build_proto_form_truth(..., stress_system=...)` and `simulator.py`.
2. `SP-C2`: Regressive nasal place assimilation in `_build_candidates_for_family`
   uses the gated obstruent bundle (`-sonorant, -syllabic`, plus `+back` for `DORSAL`)
   for `right_context_predicate` across all 3 places (`LABIAL`, `DORSAL`, `CORONAL`):
   - Emits exact bracketed feature predicates `[+labial, -sonorant, -syllabic]`,
     `[+back, +dorsal, -sonorant, -syllabic]`, and `[+coronal, -sonorant, -syllabic]`
     (NEVER `$DORSAL` / `$LABIAL` / `$CORONAL`, with `referenced_class_ids == ()`).
   - Velar rule (`-> ŋ`) fires on `n k`, `m k`, `n g`, `n x`, `n q`, `n kʷ`, and NEVER
     fires on `#n j u a`, `k ə m w o`, palatals (`c, ɟ, ç, ɲ, ʎ`), or glides (`j, w, ɰ, ɥ`).
   - Labial/coronal rules never fire on glides (`w, ɥ, ʋ`) or nasals/liquids (`m, n, l, r`).
   - 100% round-trip execution parity with `cognate_reconstruction.rules.forward_engine.ForwardRuleEngine`.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
import sys

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import simulate_family
from conlang_cognate_generation.export.cldf_writer import apply_stress_mark_to_form_tokens
from conlang_cognate_generation.export.sidecar_writer import build_proto_form_truth
from conlang_cognate_generation.phonology.features import get_feature_vector, is_boundary_token, is_chao_tone_token
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    _build_candidates_for_family,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    regenerate_rule_dsl_and_description,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    primary_stressed_syllable_index,
    primary_stressed_vowel_index,
    syllabify_word,
)
from conlang_cognate_generation.priors import load_bundled_priors
from conlang_cognate_generation.schemas.common import MorphologyProfile, PresetName, RuleFamily
from conlang_cognate_generation.schemas.config import (
    LexiconConfig,
    MorphologyConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    Morph,
    MorphRole,
    SegSlot,
    WordForm,
)


def _load_forward_engine():
    """Import ``ForwardRuleEngine`` and ``parse_forward_rule`` from cognate-reconstruction."""
    repo_root = Path(__file__).resolve().parents[1]
    parent_dir = repo_root.parent
    candidates = [
        parent_dir / "cognate-reconstruction",
        Path("/Users/acraev/Work/cognate-reconstruction"),
    ]
    # Also support sibling swarm worktree layout (`*-cognate-reconstruction`).
    if repo_root.name.endswith("-conlang-cognate-generation"):
        sibling = parent_dir / (
            repo_root.name[: -len("-conlang-cognate-generation")] + "-cognate-reconstruction"
        )
        candidates.insert(0, sibling)
    for candidate in candidates:
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    fre = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    return fre.ForwardRuleEngine, fre.parse_forward_rule


def _mk_simple_form(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_IT12",
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
) -> WordForm:
    mid = f"M_{form_id}_root"
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=tuple(
            SegSlot(slot_id=f"S_{form_id}_{i}", symbol=sym, morph_id=mid)
            for i, sym in enumerate(segments)
        ),
        boundaries=(),
        morphs=(Morph(morph_id=mid, role=MorphRole.ROOT, etymon_id=f"ETY_{concept_id}"),),
        tones=(),
        etymon_id=f"ETY_{concept_id}",
    )
    return syllabify_word(
        wf,
        grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=2),
        stress_system=stress_system,  # type: ignore[arg-type]
    )


def _mk_compound_form(
    dom1_segs: tuple[str, ...],
    dom2_segs: tuple[str, ...],
    *,
    form_id: str = "F_CMP",
    variety_id: str = "N02",
    concept_id: str = "CONCEPT_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "final",
) -> WordForm:
    m1 = Morph(morph_id=f"M_{form_id}_1", role=MorphRole.COMPOUND_STEM, etymon_id="ETY_CMP_1")
    m2 = Morph(morph_id=f"M_{form_id}_2", role=MorphRole.COMPOUND_STEM, etymon_id="ETY_CMP_2")
    slots: list[SegSlot] = []
    for i, sym in enumerate(dom1_segs):
        slots.append(SegSlot(slot_id=f"S_{form_id}_{i}", symbol=sym, morph_id=m1.morph_id))
    offset = len(dom1_segs)
    for j, sym in enumerate(dom2_segs):
        slots.append(SegSlot(slot_id=f"S_{form_id}_{offset + j}", symbol=sym, morph_id=m2.morph_id))
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=tuple(slots),
        boundaries=(
            BoundarySlot(
                boundary_id=f"B_{form_id}_0",
                after_slot_index=offset - 1,
                symbol="+",
                left_morph_id=m1.morph_id,
                right_morph_id=m2.morph_id,
            ),
        ),
        morphs=(m1, m2),
        tones=(),
        etymon_id=f"ETY_{concept_id}",
    )
    return syllabify_word(
        wf,
        grammar=grammar or SyllabificationGrammar(max_onset=2, max_coda=1),
        stress_system=stress_system,  # type: ignore[arg-type]
    )


def _primary_stress_vowel_ordinal_from_marked_tokens(tokens: tuple[str, ...]) -> int | None:
    """Extract the 0-based vowel ordinal carrying primary stress mark ``ˈ`` in marked CLDF tokens."""
    v_ord = 0
    for tok in tokens:
        if is_boundary_token(tok) or is_chao_tone_token(tok):
            continue
        bare = tok.lstrip("ˈˌ")
        if bare and get_feature_vector(bare)["syllabic"] == "+":
            if tok.startswith("ˈ"):
                return v_ord
            v_ord += 1
    return None


# ---------------------------------------------------------------------------
# 1. SP-C1: Head-Direction on `"final"` Multi-Domain Compounds
# ---------------------------------------------------------------------------


def test_sp_c1_final_stress_compound_head_direction_and_cldf_fre_parity() -> None:
    """2-domain `+` compound under `"final"` records rightmost stressed syllable & vowel index."""
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    # 2-domain compound: `p a . t a + k u . l i` (4 syllables: 0,1 | 2,3; 4 vowels: 0,1 | 2,3)
    # Under "final" stress: domain 1 stresses syl 1 (`t a`), domain 2 stresses syl 3 (`l i`).
    comp_final = _mk_compound_form(
        ("p", "a", "t", "a"),
        ("k", "u", "l", "i"),
        grammar=gram,
        stress_system="final",
    )
    stressed_indices = [s.syllable_index for s in comp_final.syllables if s.stressed]
    assert stressed_indices == [1, 3]

    # Backward-compatible default (`None`) remains leftmost (domain 1 -> 1).
    assert primary_stressed_syllable_index(comp_final) == 1
    assert primary_stressed_vowel_index(comp_final) == 1

    # `"final"` selects rightmost stressed domain (domain 2 -> 3).
    assert primary_stressed_syllable_index(comp_final, stress_system="final") == 3
    assert primary_stressed_vowel_index(comp_final, stress_system="final") == 3

    # Also supports Enum / StrEnum objects normalized via `.value`.
    class _StressEnum(StrEnum):
        FINAL = "final"
        INITIAL = "initial"

    assert primary_stressed_syllable_index(comp_final, stress_system=_StressEnum.FINAL) == 3
    assert primary_stressed_vowel_index(comp_final, stress_system=_StressEnum.FINAL) == 3
    assert primary_stressed_syllable_index(comp_final, stress_system=_StressEnum.INITIAL) == 1
    assert primary_stressed_vowel_index(comp_final, stress_system=_StressEnum.INITIAL) == 1

    # Exact parity with `cldf_writer.apply_stress_mark_to_form_tokens(..., stress_system="final")`!
    marked_final = apply_stress_mark_to_form_tokens(
        comp_final, transcribe_stress=True, stress_system="final"
    )
    assert marked_final == ("p", "a", "t", "ˌa", "+", "k", "u", "l", "ˈi")
    assert _primary_stress_vowel_ordinal_from_marked_tokens(marked_final) == 3

    # Exact parity with `build_proto_form_truth(..., stress_system="final")`!
    pft_final = build_proto_form_truth(comp_final, stress_system="final")
    assert pft_final.stressed_syllable_index == 3
    assert pft_final.stressed_vowel_index == 3
    pft_default = build_proto_form_truth(comp_final)
    assert pft_default.stressed_syllable_index == 1
    assert pft_default.stressed_vowel_index == 1

    # Non-final stress systems (`initial`, `penultimate`) keep leftmost primary domain (domain 1).
    for non_final_sys, expected_syl, expected_v in (
        ("initial", 0, 0),
        ("penultimate", 0, 0),
    ):
        comp_nf = _mk_compound_form(
            ("p", "a", "t", "a"),
            ("k", "u", "l", "i"),
            grammar=gram,
            stress_system=non_final_sys,
        )
        assert primary_stressed_syllable_index(comp_nf, stress_system=non_final_sys) == expected_syl
        assert primary_stressed_vowel_index(comp_nf, stress_system=non_final_sys) == expected_v
        marked_nf = apply_stress_mark_to_form_tokens(
            comp_nf, transcribe_stress=True, stress_system=non_final_sys
        )
        assert _primary_stress_vowel_ordinal_from_marked_tokens(marked_nf) == expected_v

    # Cross-repo `ForwardRuleEngine` (`STRESS > final`) parity on the 2-domain `+` compound!
    eng = ForwardRuleEngine()
    parsed_stress = parse_forward_rule("STRESS > final", rule_id="R_STRESS_FINAL")
    fre_res = eng.apply_rule(parsed_stress, comp_final.serialize_tokens())
    assert _primary_stress_vowel_ordinal_from_marked_tokens(fre_res.output_segments) == 3


def test_sp_c1_simulator_wires_node_stress_to_proto_form_truth() -> None:
    """End-to-end simulator wires `track_a_node_stress[nid]` into `ProtoFormTruth` on `"final"` nodes."""
    cfg = SimulationConfig(
        family_id="TEST_SP_C1_FINAL",
        preset=PresetName.STANDARD,
        seed=1201,
        tree=TreeConfig(num_leaves=4),
        lexicon=LexiconConfig(
            num_core_concepts=40,
            shift_prob_pool=0.35,
            shift_prob_compound=0.55,
            shift_prob_coinage=0.10,
        ),
        prosody_tone=ProsodyToneConfig(stress_system="final"),
        morphology=MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
        ),
        oracle=OracleConfig(enabled=False),
    )
    res = simulate_family(cfg)
    final_nodes = {
        nid for nid, s_sys in res.proto_lexicons.node_stress_systems.items() if s_sys == "final"
    }
    assert final_nodes, "Expected at least one internal node with final stress"

    compound_checked = 0
    for pf in res.proto_lexicons.proto_forms:
        if pf.node_id not in final_nodes or "+" not in pf.tokens:
            continue
        # Count syllabic vowels across domains; final stress on a multi-domain `+` compound
        # must place `stressed_vowel_index` in the rightmost domain (specifically on the last vowel).
        vowel_positions_by_domain: list[list[int]] = [[]]
        v_ord = 0
        for tok in pf.tokens:
            if tok == "+":
                vowel_positions_by_domain.append([])
                continue
            if is_boundary_token(tok) or is_chao_tone_token(tok):
                continue
            bare = tok.lstrip("ˈˌ")
            if bare and get_feature_vector(bare)["syllabic"] == "+":
                vowel_positions_by_domain[-1].append(v_ord)
                v_ord += 1
        non_empty_domains = [d for d in vowel_positions_by_domain if d]
        if len(non_empty_domains) >= 2:
            compound_checked += 1
            assert pf.stressed_vowel_index == non_empty_domains[-1][-1], (
                f"Expected rightmost domain final vowel {non_empty_domains[-1][-1]} for "
                f"{pf.node_id}/{pf.concept_id} tokens={pf.tokens}, got {pf.stressed_vowel_index}"
            )
    assert compound_checked >= 1, "Expected at least one multi-domain '+' compound proto-form under final stress"


# ---------------------------------------------------------------------------
# 2. SP-C2: Regressive Nasal Place Assimilation Context & FRE Parity
# ---------------------------------------------------------------------------


def _build_nasal_place_candidates(
    consonants: tuple[str, ...],
    vowels: tuple[str, ...] = ("a", "e", "i", "o", "u", "ə"),
) -> dict[str, ExecutableSoundRule]:
    """Run `_build_candidates_for_family(ASSIMILATION)` and index regressive nasal rules by target nasal."""
    inv = PhonemeInventory(consonants=consonants, vowels=vowels)
    cfg = SimulationConfig(
        family_id="TEST_SP_C2",
        preset=PresetName.STANDARD,
        seed=1202,
        tree=TreeConfig(num_leaves=4),
        lexicon=LexiconConfig(num_core_concepts=20),
        oracle=OracleConfig(enabled=False),
    )
    priors = load_bundled_priors()
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)
    sample_forms = (
        _mk_simple_form(("n", "k", "a"), form_id="F1", grammar=gram),
        _mk_simple_form(("n", "p", "a"), form_id="F2", grammar=gram),
        _mk_simple_form(("m", "t", "a"), form_id="F3", grammar=gram),
        _mk_simple_form(("n", "j", "u", "a"), form_id="F4", grammar=gram),
        _mk_simple_form(("k", "ə", "m", "w", "o"), form_id="F5", grammar=gram),
    )
    cands = _build_candidates_for_family(
        RuleFamily.ASSIMILATION,
        inv,
        sample_forms,
        cfg,
        priors,
        np.random.default_rng(1202),
        "R_TEST",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=4.0,
        granularity="natural_class",
        live_c_pre=consonants,
        live_v_pre=vowels,
        grammar=gram,
    )
    out: dict[str, ExecutableSoundRule] = {}
    for rule, _weight in cands:
        if rule.description.startswith("Regressive ") and "nasal place assimilation" in rule.description:
            dsts = set(rule.explicit_mapping.values())
            assert len(dsts) == 1
            out[next(iter(dsts))] = rule
    return out


def test_sp_c2_nasal_place_assimilation_obstruent_context_dsl_and_fre_parity() -> None:
    """Regressive nasal place assimilation restricts to homorganic obstruents (+back for velars) with 100% FRE parity."""
    ForwardRuleEngine, parse_forward_rule = _load_forward_engine()
    eng = ForwardRuleEngine()
    gram = SyllabificationGrammar(max_onset=2, max_coda=2)

    consonants = (
        "p", "b", "f", "v", "m", "w", "ɥ", "ʋ",
        "t", "d", "s", "z", "n", "l", "r",
        "c", "ɟ", "ç", "ɲ", "ʎ", "j",
        "k", "g", "x", "ɣ", "q", "ɢ", "χ", "kʷ", "ŋ", "ɰ",
    )
    vowels = ("a", "e", "i", "o", "u", "ə")
    inv_segs = consonants + vowels

    by_dst_with_ng = _build_nasal_place_candidates(consonants, vowels)
    assert {"ŋ", "n"}.issubset(by_dst_with_ng.keys())
    # Without `ŋ` in live_c, `_build_candidates_for_family` emits `n > m / _ [+labial, -sonorant, -syllabic]`
    # (`ŋ > m` is intentionally filtered by `is_articulatory_step_plausible`).
    consonants_no_ng = tuple(c for c in consonants if c != "ŋ")
    by_dst_no_ng = _build_nasal_place_candidates(consonants_no_ng, vowels)
    assert "m" in by_dst_no_ng
    by_dst = {
        "m": by_dst_no_ng["m"],
        "ŋ": by_dst_with_ng["ŋ"],
        "n": by_dst_with_ng["n"],
    }

    # 1. Verify exact tightened right_context_predicate and bracketed DSL projections (NEVER $DORSAL/$LABIAL/$CORONAL).
    expected_specs = {
        "m": (
            {"labial": "+", "sonorant": "-", "syllabic": "-"},
            "[+labial, -sonorant, -syllabic]",
            "$LABIAL",
        ),
        "ŋ": (
            {"dorsal": "+", "back": "+", "sonorant": "-", "syllabic": "-"},
            "[+back, +dorsal, -sonorant, -syllabic]",
            "$DORSAL",
        ),
        "n": (
            {"coronal": "+", "sonorant": "-", "syllabic": "-"},
            "[+coronal, -sonorant, -syllabic]",
            "$CORONAL",
        ),
    }

    compiled_rules: dict[str, tuple[ExecutableSoundRule, str]] = {}
    for dst, (exp_pred, exp_bracket, forbidden_cls) in expected_specs.items():
        rule = by_dst[dst]
        assert rule.right_context_predicate == exp_pred
        dsl, refs = compile_rule_dsl_projection(
            rule, inventory_segments=inv_segs, syllable_grammar=gram
        )
        assert dsl.endswith(f" / _ {exp_bracket}"), f"Unexpected DSL for -> {dst}: {dsl}"
        assert forbidden_cls not in dsl
        assert refs == (), f"Expected no natural-class refs for -> {dst}, got {refs}"

        # Also verify regenerate_rule_dsl_and_description preserves RuleFamily.ASSIMILATION & bracketed DSL.
        regen_rule, regen_dsl, regen_refs = regenerate_rule_dsl_and_description(
            rule, inventory_segments=inv_segs, syllable_grammar=gram
        )
        assert regen_rule.rule_family is RuleFamily.ASSIMILATION
        assert regen_dsl == dsl
        assert regen_refs == ()
        compiled_rules[dst] = (regen_rule, regen_dsl)

    # 2. Velar assimilation (`-> ŋ`): fires on velar/uvular obstruents, NEVER on `j`, `w`, or palatals!
    velar_rule, velar_dsl = compiled_rules["ŋ"]
    parsed_velar = parse_forward_rule(velar_dsl, rule_id=velar_rule.rule_id)

    velar_cases: tuple[tuple[tuple[str, ...], tuple[str, ...], bool], ...] = (
        # Positive triggers: velar & uvular obstruents (including kʷ)
        (("a", "n", "k", "a"), ("a", "ŋ", "k", "a"), True),
        (("a", "m", "k", "a"), ("a", "ŋ", "k", "a"), True),
        (("a", "n", "g", "a"), ("a", "ŋ", "g", "a"), True),
        (("a", "n", "x", "a"), ("a", "ŋ", "x", "a"), True),
        (("a", "n", "ɣ", "a"), ("a", "ŋ", "ɣ", "a"), True),
        (("a", "n", "q", "a"), ("a", "ŋ", "q", "a"), True),
        (("a", "n", "ɢ", "a"), ("a", "ŋ", "ɢ", "a"), True),
        (("a", "n", "χ", "a"), ("a", "ŋ", "χ", "a"), True),
        (("a", "n", "kʷ", "a"), ("a", "ŋ", "kʷ", "a"), True),
        # Negative cases: FAM_03/FAM_01 `#n j u a`, `k ə m w o`, glides, palatals, dorsal nasal
        (("n", "j", "u", "a"), ("n", "j", "u", "a"), False),
        (("k", "ə", "m", "w", "o"), ("k", "ə", "m", "w", "o"), False),
        (("a", "n", "w", "a"), ("a", "n", "w", "a"), False),
        (("a", "n", "ɰ", "a"), ("a", "n", "ɰ", "a"), False),
        (("a", "n", "ɥ", "a"), ("a", "n", "ɥ", "a"), False),
        (("a", "n", "c", "a"), ("a", "n", "c", "a"), False),
        (("a", "n", "ɟ", "a"), ("a", "n", "ɟ", "a"), False),
        (("a", "n", "ç", "a"), ("a", "n", "ç", "a"), False),
        (("a", "n", "ɲ", "a"), ("a", "n", "ɲ", "a"), False),
        (("a", "n", "ʎ", "a"), ("a", "n", "ʎ", "a"), False),
        (("a", "m", "ŋ", "a"), ("a", "m", "ŋ", "a"), False),
    )
    for idx, (inp, expected, should_change) in enumerate(velar_cases):
        wf = _mk_simple_form(inp, form_id=f"F_VEL_{idx}", grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf, velar_rule, grammar=gram)
        assert ch_sp is should_change, f"SynthPhylo mismatch on {inp}: changed={ch_sp}"
        assert out_sp.serialize_tokens() == expected
        out_fre = eng.apply_rule(parsed_velar, wf.serialize_tokens()).output_segments
        assert out_fre == expected, f"ForwardRuleEngine mismatch on {inp} ({velar_dsl}): {out_fre} != {expected}"

    # 3. Labial assimilation (`-> m`): fires on labial obstruents, NEVER on `w, ɥ, ʋ, m`!
    lab_rule, lab_dsl = compiled_rules["m"]
    parsed_lab = parse_forward_rule(lab_dsl, rule_id=lab_rule.rule_id)
    for idx, (inp, expected, should_change) in enumerate(
        (
            (("a", "n", "p", "a"), ("a", "m", "p", "a"), True),
            (("a", "n", "b", "a"), ("a", "m", "b", "a"), True),
            (("a", "n", "f", "a"), ("a", "m", "f", "a"), True),
            (("a", "n", "v", "a"), ("a", "m", "v", "a"), True),
            (("a", "n", "w", "a"), ("a", "n", "w", "a"), False),
            (("a", "n", "ɥ", "a"), ("a", "n", "ɥ", "a"), False),
            (("a", "n", "ʋ", "a"), ("a", "n", "ʋ", "a"), False),
            (("a", "n", "m", "a"), ("a", "n", "m", "a"), False),
        )
    ):
        wf = _mk_simple_form(inp, form_id=f"F_LAB_{idx}", grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf, lab_rule, grammar=gram)
        assert ch_sp is should_change
        assert out_sp.serialize_tokens() == expected
        out_fre = eng.apply_rule(parsed_lab, wf.serialize_tokens()).output_segments
        assert out_fre == expected, f"ForwardRuleEngine mismatch on {inp} ({lab_dsl}): {out_fre} != {expected}"

    # 4. Coronal assimilation (`-> n`): fires on coronal obstruents, NEVER on `n, l, r`!
    cor_rule, cor_dsl = compiled_rules["n"]
    parsed_cor = parse_forward_rule(cor_dsl, rule_id=cor_rule.rule_id)
    for idx, (inp, expected, should_change) in enumerate(
        (
            (("a", "m", "t", "a"), ("a", "n", "t", "a"), True),
            (("a", "ŋ", "d", "a"), ("a", "n", "d", "a"), True),
            (("a", "m", "s", "a"), ("a", "n", "s", "a"), True),
            (("a", "m", "z", "a"), ("a", "n", "z", "a"), True),
            (("a", "m", "n", "a"), ("a", "m", "n", "a"), False),
            (("a", "m", "l", "a"), ("a", "m", "l", "a"), False),
            (("a", "m", "r", "a"), ("a", "m", "r", "a"), False),
        )
    ):
        wf = _mk_simple_form(inp, form_id=f"F_COR_{idx}", grammar=gram)
        out_sp, _, ch_sp = apply_rule_to_form(wf, cor_rule, grammar=gram)
        assert ch_sp is should_change
        assert out_sp.serialize_tokens() == expected
        out_fre = eng.apply_rule(parsed_cor, wf.serialize_tokens()).output_segments
        assert out_fre == expected, f"ForwardRuleEngine mismatch on {inp} ({cor_dsl}): {out_fre} != {expected}"


def test_sp_c2_velar_gate_rejects_palatal_only_dorsal_inventory() -> None:
    """When only palatal/glide dorsals (`c, ɟ, ç, j, w, ɲ, ʎ`) exist (no velar/uvular obstruents), `-> ŋ` is NOT proposed."""
    consonants_no_velar_obs = ("p", "b", "m", "t", "d", "n", "ŋ", "c", "ɟ", "ç", "ɲ", "ʎ", "j", "w")
    by_dst = _build_nasal_place_candidates(consonants_no_velar_obs)
    assert "ŋ" not in by_dst
    assert "n" in by_dst
    by_dst_no_ng = _build_nasal_place_candidates(
        tuple(c for c in consonants_no_velar_obs if c != "ŋ")
    )
    assert "ŋ" not in by_dst_no_ng
    assert "m" in by_dst_no_ng
