"""Iteration-9 final 4-bug micro-closure tests (`#312` Opus consensus).

Covers:
1. Fix 1 (`engine/simulator.py`): Track-C `prosody_shift` replay shadow-state fix
   - Pre-sync block guarded with `act.kind != "prosody_shift"` so `prosody_shift` reads Track C's
     true pre-event `st.prosody_cfg.stress_system` (while `sound_rule` stays synced);
   - Rebuilds `details` strictly from Track C's live pre/post `st.grammar` and `st.prosody_cfg`;
   - Emits `EVT_PROSODY_*` iff `grammar_changed_rep or stress_changed_rep` (zero 0-change phantom
     events and zero silently dropped real stress shifts; `SYNTH_V10_FAM_01` `seed=15101` regression).
2. Fix 2 (`phonology/rules.py`): `min_domain_slots_after = 1` on `COALESCE` &
   `COMPENSATORY_LENGTHENING` + sole-vowel `[+syllabic]` domain safety invariant
   - Monosyllabic `u n ³⁵ -> ũ ³⁵` (`V N > Ṽ / _ #`) and `a h -> aː` (`V C > Vː Ø`) fire cleanly
     with 100% `ForwardRuleEngine` parity (`SYNTH_V10_FAM_04` `seed=15404` regression);
   - Sole-vowel safety blocks any `COALESCE` / `COMPENSATORY_LENGTHENING` that would leave a domain
     with zero `[+syllabic]` slots.
3. Fix 3 (`phonology/rules.py`): Require rounded/labial trigger for assimilatory vowel rounding
   - Glide triggers on vowel rounding (`round: '-' -> '+'`) are tightened at rule construction time
     to `[+round]` (`w, ɥ`, never plain unrounded `j` / bare `$GLIDE`!);
   - Generic/non-labial consonant triggers are tightened/rejected unless `[+round]` or `[+labial]`
     (keeping rounded vowels, `_ C u` umlaut, low-vowel `a > õ / _ N`, and unconditioned `a > o/ɔ` legal);
   - `SYNTH_V10_FAM_04` `seed=15404` `R_N01_to_L03_0004` projects `[-consonantal, +round, +sonorant, -syllabic] _`.
4. Fix 4 (`morphology/innovations.py`, `engine/simulator.py`): `EVT_REDUP` isolating `+` boundary,
   root-adjacent insertion, `lexical_stress_syllable_index` shift, and `partial_cv` onset requirement
   - Uses `+` whenever `is_isolating=True` or `tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR` (or `mode="full"`);
   - Inserts prefixal reduplicant immediately before the `root` morph (updating preceding boundary's
     `right_morph_id`, shifting boundaries at/after insertion, preserving morph order & tones);
   - Shifts `lexical_stress_syllable_index` by inserted syllables before the stressed syllable;
   - Requires `[-syllabic]` onset consonant on root for `partial_cv` (cleanly skipping bare V-initial
     roots like `*i l a i t i` without destructive seam deletion that would orphan `REDUP` slots).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _RecordedVerticalAction,
    _TrackABranchRecord,
    _replay_chronological,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.initializer import ConceptProfile
from conlang_cognate_generation.morphology.innovations import (
    _reduplicate_word_form,
    apply_reduplication,
)
from conlang_cognate_generation.morphology.paradigms import ParadigmTemplateSet
from conlang_cognate_generation.phonology.features import STANDARD_NATURAL_CLASSES
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    _build_candidates_for_family,
    _rule_plausibility_and_context_multiplier,
    apply_rule_to_form,
    compile_rule_dsl_projection,
    is_articulatory_step_plausible,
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
    ToneDomain,
)
from conlang_cognate_generation.schemas.config import (
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    EdgeTag,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)
from conlang_cognate_generation.tree.geography import simulate_geography
from conlang_cognate_generation.tree.phylo import PhyloEdge, PhyloNode, SimulatedPhylogeny


def _mk_form(
    segments: tuple[str, ...],
    *,
    form_id: str = "F_IT9",
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
    tones: tuple[tuple[int, str, str], ...] = (),
    lexical_stress_syllable_index: int | None = None,
    lexical_stress_slot_id: str | None = None,
) -> WordForm:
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
    tone_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{idx}",
            targets=("H",),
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
        boundaries=(),
        morphs=(Morph(morph_id=mid, etymon_id=etymon_id, role=MorphRole.ROOT),),
        tones=tone_objs,
        syllables=(),
        etymon_id=etymon_id,
        lexical_stress_slot_id=lexical_stress_slot_id,
        lexical_stress_syllable_index=lexical_stress_syllable_index,
    )
    return syllabify_word(wf, grammar=grammar, stress_system=stress_system)  # type: ignore[arg-type]


# ============================================================================
# Fix 1: Track-C prosody_shift Replay Shadow-State Fix (SYNTH_V10_FAM_01)
# ============================================================================


def test_fix1_prosody_shift_replay_preserves_live_state_and_drops_phantom_events() -> None:
    """Track-C replay must not pre-overwrite stress before prosody_shift or emit 0-change phantoms."""
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(
        PresetName.OPEN,
        family_id="SYNTH_IT9_FIX1_UNIT",
        seed=9001,
        prosody_tone=ProsodyToneConfig(stress_system="weight_sensitive"),
    )
    seeds = SeedHierarchy(9001)
    gram_coda2 = SyllabificationGrammar(max_onset=2, max_coda=2)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "s", "l", "r"),
        vowels=("a", "e", "i", "o", "u"),
    )
    # Word with a 2-consonant coda (`p a l k`) blocks any max_coda 2 -> 1 lowering on Track C!
    wf_coda2 = _mk_form(
        ("p", "a", "l", "k"),
        form_id="F_N00_C1",
        variety_id="N00",
        concept_id="CONCEPT_001",
        grammar=gram_coda2,
        stress_system="weight_sensitive",
    )
    wf_penult = _mk_form(
        ("p", "a", "t", "a", "k", "a"),
        form_id="F_N00_C2",
        variety_id="N00",
        concept_id="CONCEPT_002",
        grammar=gram_coda2,
        stress_system="weight_sensitive",
    )
    root_core = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(wf_coda2,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(wf_penult,)),
    }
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
            PhyloNode(
                node_id="N00",
                parent_id=None,
                children_ids=("L01", "L02", "L03"),
                time_from_root_ky=0.0,
                is_leaf=False,
                is_root=True,
                depth=0,
            ),
            PhyloNode(
                node_id="L01",
                parent_id="N00",
                children_ids=(),
                time_from_root_ky=2.0,
                is_leaf=True,
                is_root=False,
                depth=1,
            ),
            PhyloNode(
                node_id="L02",
                parent_id="N00",
                children_ids=(),
                time_from_root_ky=2.0,
                is_leaf=True,
                is_root=False,
                depth=1,
            ),
            PhyloNode(
                node_id="L03",
                parent_id="N00",
                children_ids=(),
                time_from_root_ky=2.0,
                is_leaf=True,
                is_root=False,
                depth=1,
            ),
        ),
        edges=(
            PhyloEdge(
                branch_id="N00->L01",
                parent_id="N00",
                child_id="L01",
                t_start_ky=0.0,
                t_end_ky=2.0,
                duration_ky=2.0,
                is_terminal=True,
            ),
            PhyloEdge(
                branch_id="N00->L02",
                parent_id="N00",
                child_id="L02",
                t_start_ky=0.0,
                t_end_ky=2.0,
                duration_ky=2.0,
                is_terminal=True,
            ),
            PhyloEdge(
                branch_id="N00->L03",
                parent_id="N00",
                child_id="L03",
                t_start_ky=0.0,
                t_end_ky=2.0,
                duration_ky=2.0,
                is_terminal=True,
            ),
        ),
        ingroup_leaf_ids=("L01", "L02", "L03"),
        outgroup_leaf_ids=(),
        leaf_ids=("L01", "L02", "L03"),
        internal_node_ids=("N00",),
    )
    geography = simulate_geography(phylogeny, cfg.geography_rate, seeds)

    # Simulate exact Track-A sequence that caused FAM_01 HIGH-1:
    # Step 1: Track A lowers max_coda 2 -> 1 (blocked on Track C because of `p a l k`).
    # Step 2: Track A standalone_stress_shift weight_sensitive -> penultimate (with Track A stale max_coda=1!).
    # Step 3: Track A raises max_coda 1 -> 2 (Track C ALREADY has max_coda=2 -> must NOT emit 0-change phantom!).
    actions = (
        _RecordedVerticalAction(
            time_ky=0.4,
            step_order=1,
            kind="prosody_shift",
            post_inventory=inv,
            active_stress_system="weight_sensitive",
            prosody_shift_details={
                "reason": "syllable_grammar_drift",
                "previous_stress_system": "weight_sensitive",
                "reanalyzed_stress_system": "weight_sensitive",
                "previous_max_onset": 2,
                "max_onset": 2,
                "previous_max_coda": 2,
                "max_coda": 1,
            },
        ),
        _RecordedVerticalAction(
            time_ky=0.9,
            step_order=2,
            kind="prosody_shift",
            post_inventory=inv,
            active_stress_system="penultimate",
            prosody_shift_details={
                "reason": "standalone_stress_shift",
                "previous_stress_system": "weight_sensitive",
                "reanalyzed_stress_system": "penultimate",
                "previous_max_onset": 2,
                "max_onset": 2,
                "previous_max_coda": 1,
                "max_coda": 1,
            },
        ),
        _RecordedVerticalAction(
            time_ky=1.4,
            step_order=3,
            kind="prosody_shift",
            post_inventory=inv,
            active_stress_system="penultimate",
            prosody_shift_details={
                "reason": "areal_syllable_grammar_convergence",
                "previous_stress_system": "penultimate",
                "reanalyzed_stress_system": "penultimate",
                "previous_max_onset": 2,
                "max_onset": 2,
                "previous_max_coda": 1,
                "max_coda": 2,
            },
        ),
    )
    rec = _TrackABranchRecord(
        edge=phylogeny.edges[0],
        actions=actions,
        executable_rules=(),
        rule_truths=(),
        end_inventory=inv,
        end_core_lexicon=root_core,
        end_latent_pool={},
        edges=(),
        events=(),
        end_stress_system="penultimate",
        end_grammar=gram_coda2,
        rule_extensions=(),
        tail_events=(),
        rejection_reasons={},
    )
    rec2 = _TrackABranchRecord(
        edge=phylogeny.edges[1],
        actions=(),
        executable_rules=(),
        rule_truths=(),
        end_inventory=inv,
        end_core_lexicon=root_core,
        end_latent_pool={},
        edges=(),
        events=(),
        end_stress_system="weight_sensitive",
        end_grammar=gram_coda2,
        rule_extensions=(),
        tail_events=(),
        rejection_reasons={},
    )
    rec3 = _TrackABranchRecord(
        edge=phylogeny.edges[2],
        actions=(),
        executable_rules=(),
        rule_truths=(),
        end_inventory=inv,
        end_core_lexicon=root_core,
        end_latent_pool={},
        edges=(),
        events=(),
        end_stress_system="weight_sensitive",
        end_grammar=gram_coda2,
        rule_extensions=(),
        tail_events=(),
        rejection_reasons={},
    )
    node_core, _, _, events, _ = _replay_chronological(
        config=cfg,
        priors=priors,
        phylogeny=phylogeny,
        geography=geography,
        seeds=seeds,
        grammar=gram_coda2,
        root_inventory=inv,
        root_core=root_core,
        root_templates=ParadigmTemplateSet(profile=cfg.morphology.profile, templates={}),
        concept_profiles=profiles,
        branch_records={"N00->L01": rec, "N00->L02": rec2, "N00->L03": rec3},
        time_grid=(0.0, 2.0),
        enable_borrowing=False,
        enable_noise=False,
        record_truth=True,
    )

    ps_events = [e for e in events if e.event_kind == "prosody_shift"]
    # Step 1 blocked, Step 3 no-op phantom skipped -> ONLY Step 2 emitted!
    assert len(ps_events) == 1, f"Expected exactly 1 honest prosody_shift event, got: {ps_events}"
    ev = ps_events[0]
    assert ev.event_id == "EVT_PROSODY_N00_to_L01_0002"
    assert ev.details["reason"] == "standalone_stress_shift"
    assert ev.details["previous_stress_system"] == "weight_sensitive"
    assert ev.details["reanalyzed_stress_system"] == "penultimate"
    # Details rebuilt strictly from Track C's live pre/post grammar (max_coda=2, never stale 1!)
    assert ev.details["previous_max_coda"] == 2
    assert ev.details["max_coda"] == 2
    assert ev.details["previous_max_onset"] == 2
    assert ev.details["max_onset"] == 2
    # And the lexicon was genuinely resyllabified to penultimate stress (`p a t ˈa k a`)!
    f_l01_c2 = node_core["L01"]["CONCEPT_002"].citation_forms[0]
    assert [s.stressed for s in f_l01_c2.syllables] == [False, True, False]


def test_fix1_regression_seed_15101_fam01_clean_prosody_events(tmp_path: Path) -> None:
    """SYNTH_V10_FAM_01 (seed=15101) regression: honest EVT_PROSODY_N02_to_L01_0002 & 0 phantom events."""
    base = SimulationConfig.from_preset(PresetName.OPEN, family_id="SYNTH_IT9_15101", seed=15101)
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)

    n02_l01_ps = [
        ev
        for ev in bundle.events.events
        if ev.branch_id == "N02->L01" and ev.event_kind == "prosody_shift"
    ]
    assert len(n02_l01_ps) == 1, f"Expected single clean N02->L01 prosody shift, got {n02_l01_ps}"
    ev0 = n02_l01_ps[0]
    assert ev0.event_id == "EVT_PROSODY_N02_to_L01_0002"
    assert ev0.details["previous_stress_system"] == "weight_sensitive"
    assert ev0.details["reanalyzed_stress_system"] == "penultimate"
    assert ev0.details["previous_max_coda"] == 2
    assert ev0.details["max_coda"] == 2
    assert len(ev0.affected_concept_ids) > 0

    # Family-wide invariant: ZERO 0-change phantom prosody_shift events anywhere!
    for ev in bundle.events.events:
        if ev.event_kind != "prosody_shift":
            continue
        d = ev.details
        changed_any = (
            d.get("previous_max_onset") != d.get("max_onset")
            or d.get("previous_max_coda") != d.get("max_coda")
            or d.get("previous_stress_system") != d.get("reanalyzed_stress_system")
        )
        assert changed_any, f"0-change phantom prosody_shift emitted: {ev.event_id} {d}"

    exp = export_simulation_bundle(
        bundle, tmp_path / "fam15101", export_paradigms=False, blind_leaf_bundle=True
    )
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"validate_bundle errors: {rep.errors}"
    assert rep.warnings == (), f"validate_bundle warnings: {rep.warnings}"


# ============================================================================
# Fix 2: min_domain_slots_after=1 on COALESCE & COMPENSATORY_LENGTHENING
# ============================================================================


def test_fix2_coalesce_and_comp_len_min_slots_1_and_sole_vowel_invariant() -> None:
    """COALESCE & COMPENSATORY_LENGTHENING builders use min_domain_slots_after=1 with sole-vowel safety."""
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=9002)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "ŋ", "s", "h", "ʔ", "l", "r", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "y"),
    )
    rng = np.random.default_rng(9002)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    forms = (_mk_form(("u", "n"), form_id="F_UN", grammar=gram), _mk_form(("p", "a", "h"), form_id="F_PAH", grammar=gram))

    for fam in (RuleFamily.DELETION_EPENTHESIS, RuleFamily.PALATALIZATION):
        cands = _build_candidates_for_family(
            fam,
            inv,
            forms,
            cfg,
            priors,
            rng,
            "R_N00_to_L01_0000",
            need_c_expansion=False,
            need_v_expansion=False,
            near_max_inv=False,
            mean_word_len=3.0,
            live_c_pre=list(inv.consonants),
            live_v_pre=list(inv.vowels),
            recent_rules=(),
            grammar=gram,
        )
        coal_cl = [
            r
            for r, _ in cands
            if r.operation in (RuleOperation.COALESCE, RuleOperation.COMPENSATORY_LENGTHENING)
        ]
        assert coal_cl, f"Expected COALESCE/COMPENSATORY_LENGTHENING candidates in {fam}"
        for r in coal_cl:
            assert r.min_domain_slots_after == 1, f"Expected min_domain_slots_after=1 on {r.description}"

    # 1. Monosyllabic `u n ³⁵ -> ũ ³⁵` (`V N > Ṽ / _ #`) executes cleanly & matches ForwardRuleEngine!
    r_vn = ExecutableSoundRule(
        rule_id="R_VN_FINAL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "+", "nasal": "-"},
        feature_delta={"nasal": "+"},
        second_target_predicate=dict(STANDARD_NATURAL_CLASSES["NASAL"]),
        syllable_position="word_final",
        allow_nearest_fallback=False,
        min_domain_slots_after=1,
    )
    wf_un = _mk_form(
        ("u", "n"),
        form_id="F_UN_TONE",
        grammar=gram,
        tones=((0, "B", "³⁵"),),
    )
    out_un, edges_un, ch_un = apply_rule_to_form(
        wf_un,
        r_vn,
        grammar=gram,
        prosody_cfg=ProsodyToneConfig(stress_system="none"),
        tone_map={"B": "³⁵"},
    )
    assert ch_un is True
    assert out_un.serialize_tokens() == ("ũ", "³⁵")
    assert any(e.tag is EdgeTag.COAL for e in edges_un)

    dsl_vn, _ = compile_rule_dsl_projection(r_vn, inv.all_active_segments, syllable_grammar=gram)
    fre_mod = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    eng = fre_mod.ForwardRuleEngine()
    parsed_vn = eng.parse(dsl_vn, rule_id="R_VN_FINAL")
    assert tuple(eng.apply_rule(parsed_vn, ("u", "n", "³⁵")).output_segments) == ("ũ", "³⁵")

    # 2. Monosyllabic `a h -> aː` (`COMPENSATORY_LENGTHENING`, min_domain_slots_after=1) fires cleanly!
    r_cl = ExecutableSoundRule(
        rule_id="R_CL_H",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COMPENSATORY_LENGTHENING,
        target_predicate={"syllabic": "+", "long": "-"},
        feature_delta={"long": "+"},
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-", "spread_glottis": "+"},
        second_target_symbols=("h",),
        syllable_position="coda",
        min_domain_slots_after=1,
    )
    wf_ah = _mk_form(("a", "h"), form_id="F_AH", grammar=gram)
    out_ah, edges_ah, ch_ah = apply_rule_to_form(wf_ah, r_cl, grammar=gram)
    assert ch_ah is True
    assert out_ah.serialize_tokens() == ("aː",)
    assert any(e.tag is EdgeTag.COMP_LEN for e in edges_ah)

    # 3. Sole-vowel safety invariant: COALESCE `u + w > w` on `t u w` or `u w` MUST be blocked!
    r_bad_coal = ExecutableSoundRule(
        rule_id="R_BAD_COAL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "+"},
        target_symbols=("u",),
        second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+"},
        second_target_symbols=("w",),
        explicit_mapping={"u+w": "w"},
        min_domain_slots_after=1,
    )
    wf_tuw = _mk_form(("t", "u", "w"), form_id="F_TUW", grammar=gram)
    out_tuw, _, ch_tuw = apply_rule_to_form(wf_tuw, r_bad_coal, grammar=gram)
    assert ch_tuw is False
    assert out_tuw.serialize_tokens() == ("t", "u", "w")

    # Sole-vowel safety on COMPENSATORY_LENGTHENING: non-syllabic output (`i -> j`) cannot wipe sole vowel!
    r_bad_cl = ExecutableSoundRule(
        rule_id="R_BAD_CL",
        rule_family=RuleFamily.DELETION_EPENTHESIS,
        operation=RuleOperation.COMPENSATORY_LENGTHENING,
        target_predicate={"syllabic": "+"},
        target_symbols=("i",),
        feature_delta={"syllabic": "-", "tense": "0"},
        second_target_predicate={"syllabic": "-", "sonorant": "+", "nasal": "+"},
        second_target_symbols=("n",),
        syllable_position="coda",
        min_domain_slots_after=1,
        allow_nearest_fallback=False,
    )
    wf_in = _mk_form(("i", "n"), form_id="F_IN", grammar=gram)
    out_in, _, ch_in = apply_rule_to_form(wf_in, r_bad_cl, grammar=gram)
    assert ch_in is False
    assert out_in.serialize_tokens() == ("i", "n")


# ============================================================================
# Fix 3: Require Rounded/Labial Trigger for Assimilatory Vowel Rounding
# ============================================================================


def test_fix3_vowel_rounding_requires_rounded_glide_or_labial_consonant_trigger() -> None:
    """Assimilatory vowel rounding rejects bare $GLIDE / j / plain coronals; requires [+round] or [+labial]."""
    bare_glide = dict(STANDARD_NATURAL_CLASSES["GLIDE"])
    palatal_j = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"}
    round_glide = {"syllabic": "-", "consonantal": "-", "sonorant": "+", "round": "+"}
    labial_c = {"syllabic": "-", "labial": "+"}
    round_c = {"syllabic": "-", "consonantal": "+", "round": "+"}
    coronal_c = {"syllabic": "-", "coronal": "+"}
    dorsal_c = {"syllabic": "-", "dorsal": "+"}
    generic_c = {"syllabic": "-"}
    nasal_c = dict(STANDARD_NATURAL_CLASSES["NASAL"])
    round_v = {"syllabic": "+", "round": "+"}

    # 1. Bare $GLIDE, unrounded j, generic C, coronal C, dorsal C, plain nasal C -> REJECTED!
    for src, dst in (("e", "ø"), ("i", "y"), ("ẽ", "ø̃"), ("ĩ", "ỹ")):
        for bad_ctx in (bare_glide, palatal_j, generic_c, coronal_c, dorsal_c, nasal_c):
            assert is_articulatory_step_plausible(src, dst, left_ctx=bad_ctx) is False
            assert is_articulatory_step_plausible(src, dst, right_ctx=bad_ctx) is False

    # 2. Rounded glide (w, ɥ), labial C, rounded C (kʷ), rounded V, and `_ C u` umlaut -> ALLOWED!
    for src, dst in (("e", "ø"), ("i", "y"), ("ẽ", "ø̃"), ("ĩ", "ỹ")):
        for good_ctx in (round_glide, labial_c, round_c, round_v):
            assert is_articulatory_step_plausible(src, dst, left_ctx=good_ctx) is True
            assert is_articulatory_step_plausible(src, dst, right_ctx=good_ctx) is True
        # Multi-slot rounding umlaut `_ C u` / `u C _` remains legal!
        assert is_articulatory_step_plausible(src, dst, right_ctx=(generic_c, round_v)) is True
        assert is_articulatory_step_plausible(src, dst, left_ctx=(round_v, generic_c)) is True

    # Low-vowel nasalization-coupled backing `a > õ / _ N` and unconditioned `a > o / ɔ` remain legal!
    assert is_articulatory_step_plausible("a", "õ", right_ctx=nasal_c) is True
    assert is_articulatory_step_plausible("a", "o") is True
    assert is_articulatory_step_plausible("a", "ɔ") is True

    # 3. Rule-level plausibility rejects BOTH explicit-mapping and predicate-only $GLIDE rounding rules!
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n", "j", "w"),
        vowels=("a", "e", "i", "o", "u", "ẽ", "ĩ"),
    )
    r_bad_explicit = ExecutableSoundRule(
        rule_id="R_BAD_GLIDE_ROUND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"]),
        feature_delta={"round": "+"},
        left_context_predicate=bare_glide,
        target_symbols=("e", "i", "ẽ", "ĩ"),
        explicit_mapping={"e": "ø", "i": "y", "ẽ": "ø̃", "ĩ": "ỹ"},
    )
    assert _rule_plausibility_and_context_multiplier(r_bad_explicit, inv) == 0.0

    r_bad_pred_only = ExecutableSoundRule(
        rule_id="R_BAD_PRED_ONLY",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"]),
        feature_delta={"round": "+"},
        left_context_predicate=bare_glide,
    )
    assert _rule_plausibility_and_context_multiplier(r_bad_pred_only, inv) == 0.0

    r_good_round_glide = ExecutableSoundRule(
        rule_id="R_GOOD_W_ROUND",
        rule_family=RuleFamily.ASSIMILATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=dict(STANDARD_NATURAL_CLASSES["FRONT_VOWEL"]),
        feature_delta={"round": "+"},
        left_context_predicate=round_glide,
        target_symbols=("e", "i", "ẽ", "ĩ"),
        explicit_mapping={"e": "ø", "i": "y", "ẽ": "ø̃", "ĩ": "ỹ"},
    )
    assert _rule_plausibility_and_context_multiplier(r_good_round_glide, inv) > 0.0

    # 4. Candidate construction tightens Diachronica FRONT_VOWEL > [+round] / GLIDE _ to [+round] glide!
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.TONAL_SINOSPHERE, seed=9003)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    forms = (
        _mk_form(("t", "j", "e", "t"), form_id="F_TJET", grammar=gram),
        _mk_form(("k", "w", "e"), form_id="F_KWE", grammar=gram),
        _mk_form(("w", "i"), form_id="F_WI", grammar=gram),
    )
    cands = _build_candidates_for_family(
        RuleFamily.ASSIMILATION,
        inv,
        forms,
        cfg,
        priors,
        np.random.default_rng(9003),
        "R_N01_to_L03_0000",
        need_c_expansion=False,
        need_v_expansion=False,
        near_max_inv=False,
        mean_word_len=3.0,
        live_c_pre=list(inv.consonants),
        live_v_pre=list(inv.vowels),
        recent_rules=(),
        grammar=gram,
    )
    v_round_cands = [
        r
        for r, _ in cands
        if r.operation is RuleOperation.SUBSTITUTE
        and r.feature_delta.get("round") == "+"
        and r.target_predicate.get("syllabic") == "+"
    ]
    assert v_round_cands, "Expected tightened FRONT_VOWEL > [+round] / w _ candidate"
    for r in v_round_cands:
        assert r.left_context_predicate.get("round") == "+", f"Glide predicate missing round:+: {r}"
        dsl, _ = compile_rule_dsl_projection(r, inv.all_active_segments, syllable_grammar=gram)
        assert "$GLIDE" not in dsl
        assert "+round" in dsl
        # Verify j e stays unchanged while w e rounds to w ø in both SynthPhylo and ForwardRuleEngine!
        out_j, _, ch_j = apply_rule_to_form(forms[0], r, grammar=gram)
        assert ch_j is False and out_j.serialize_tokens() == ("t", "j", "e", "t")
        out_w, _, ch_w = apply_rule_to_form(forms[1], r, grammar=gram)
        assert ch_w is True and out_w.serialize_tokens() == ("k", "w", "ø")

        fre_mod = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
        eng = fre_mod.ForwardRuleEngine()
        pr = eng.parse(dsl, rule_id=r.rule_id)
        assert tuple(eng.apply_rule(pr, ("t", "j", "e", "t")).output_segments) == ("t", "j", "e", "t")
        assert tuple(eng.apply_rule(pr, ("k", "w", "e")).output_segments) == ("k", "w", "ø")


# ============================================================================
# Fix 4: EVT_REDUP Isolating `+`, Root-Start Insertion, Stress Shift & C-Onset
# ============================================================================


def test_fix4_redup_isolating_plus_root_adjacent_stress_shift_and_onset_guard() -> None:
    """Verify all three Fix 4 guardrails on isolating compounds, prefixed stems, lexical stress, and V-initial roots."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)

    # 1. Isolating compound stem `u ³³ + t u ⁵⁵` (FAM_04 CONCEPT_067 pattern):
    #    partial_cv MUST use `+`, attach immediately before ROOT (`u ³³ + t u ⁵⁵ + t u ⁵⁵`),
    #    update boundary 0 right_morph_id to M_redup, and preserve intact REDUP target_slot_ids!
    f_iso_pref = WordForm(
        form_id="F_ISO_PREF",
        variety_id="L03",
        concept_id="CONCEPT_067",
        cell_id="citation",
        slots=(
            SegSlot(slot_id="S_PREF_0", symbol="u", morph_id="M_PREF", origin_etymon_id="ETY_PREF"),
            SegSlot(slot_id="S_ROOT_0", symbol="t", morph_id="M_ROOT", origin_etymon_id="ETY_ROOT"),
            SegSlot(slot_id="S_ROOT_1", symbol="u", morph_id="M_ROOT", origin_etymon_id="ETY_ROOT"),
        ),
        boundaries=(
            BoundarySlot(
                boundary_id="B_PREF",
                symbol="+",
                after_slot_index=0,
                left_morph_id="M_PREF",
                right_morph_id="M_ROOT",
            ),
        ),
        morphs=(
            Morph(morph_id="M_PREF", etymon_id="ETY_PREF", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="M_ROOT", etymon_id="ETY_ROOT", role=MorphRole.ROOT),
        ),
        tones=(
            ToneAuto(tone_id="T_PREF", targets=("M",), surface_chao="³³", tone_category="A", docked_nucleus_slot_id="S_PREF_0"),
            ToneAuto(tone_id="T_ROOT", targets=("H",), surface_chao="⁵⁵", tone_category="B", docked_nucleus_slot_id="S_ROOT_1"),
        ),
        syllables=(),
        etymon_id="ETY_ROOT",
    )
    f_iso_pref = syllabify_word(f_iso_pref, grammar=gram, stress_system="none")
    lex_iso = {
        "CONCEPT_067": LexemeEntry(concept_id="CONCEPT_067", pos=PartOfSpeech.NOUN, citation_forms=(f_iso_pref,))
    }
    res_iso = apply_reduplication(
        lex_iso,
        branch_id="N01->L03",
        step_order=29,
        time_from_root_ky=2.0,
        rng=np.random.default_rng(42),
        mode="partial_cv",
        target_concept_ids=("CONCEPT_067",),
        grammar=gram,
        is_isolating=True,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    assert res_iso.affected_concept_ids == ("CONCEPT_067",)
    out_iso = res_iso.lexemes["CONCEPT_067"].citation_forms[0]
    assert out_iso.serialize_tokens() == ("u", "³³", "+", "t", "u", "⁵⁵", "+", "t", "u", "⁵⁵")
    assert [m.role for m in out_iso.morphs] == [MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT, MorphRole.ROOT]
    assert all(b.symbol == "+" for b in out_iso.boundaries)
    assert len(out_iso.boundaries) == 2
    assert out_iso.boundaries[0].after_slot_index == 0
    assert out_iso.boundaries[0].left_morph_id == "M_PREF"
    assert out_iso.boundaries[0].right_morph_id == out_iso.morphs[1].morph_id
    assert out_iso.boundaries[1].after_slot_index == 2
    assert out_iso.boundaries[1].left_morph_id == out_iso.morphs[1].morph_id
    assert out_iso.boundaries[1].right_morph_id == "M_ROOT"
    # Verify REDUP edge target_slot_ids all exist in rebuilt form!
    out_sids = {s.slot_id for s in out_iso.slots}
    assert len(res_iso.edges) == 1
    assert set(res_iso.edges[0].target_slot_ids) <= out_sids

    # Also verify `tone_domain=OMNISYLLABIC_CONTOUR` alone triggers `+` even when is_isolating=False!
    res_omni = apply_reduplication(
        lex_iso,
        branch_id="N01->L03",
        step_order=30,
        time_from_root_ky=2.1,
        rng=np.random.default_rng(43),
        mode="partial_cv",
        target_concept_ids=("CONCEPT_067",),
        grammar=gram,
        is_isolating=False,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    assert all(b.symbol == "+" for b in res_omni.lexemes["CONCEPT_067"].citation_forms[0].boundaries)

    # 2. Non-isolating prefixed + suffixed form `k a - t u - n i`:
    #    partial_cv inserts root-adjacently -> `k a - t u - t u - n i`, shifting suffix boundary +2!
    f_aff = WordForm(
        form_id="F_AFF_PREF_SUF",
        variety_id="L01",
        concept_id="CONCEPT_010",
        cell_id="citation",
        slots=(
            SegSlot(slot_id="S0", symbol="k", morph_id="M_P"),
            SegSlot(slot_id="S1", symbol="a", morph_id="M_P"),
            SegSlot(slot_id="S2", symbol="t", morph_id="M_R"),
            SegSlot(slot_id="S3", symbol="u", morph_id="M_R"),
            SegSlot(slot_id="S4", symbol="n", morph_id="M_S"),
            SegSlot(slot_id="S5", symbol="i", morph_id="M_S"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=1, left_morph_id="M_P", right_morph_id="M_R"),
            BoundarySlot(boundary_id="B1", symbol="-", after_slot_index=3, left_morph_id="M_R", right_morph_id="M_S"),
        ),
        morphs=(
            Morph(morph_id="M_P", etymon_id="E_P", role=MorphRole.PREFIX),
            Morph(morph_id="M_R", etymon_id="E_R", role=MorphRole.ROOT),
            Morph(morph_id="M_S", etymon_id="E_S", role=MorphRole.SUFFIX),
        ),
        etymon_id="E_R",
    )
    f_aff = syllabify_word(f_aff, grammar=gram, stress_system="none")
    out_aff, _, _ = _reduplicate_word_form(f_aff, mode="partial_cv", new_form_id="F_AFF_RED", grammar=gram)
    assert out_aff.serialize_tokens() == ("k", "a", "-", "t", "u", "-", "t", "u", "-", "n", "i")
    assert [b.after_slot_index for b in out_aff.boundaries] == [1, 3, 5]

    # 3. `lexical_stress_syllable_index` shifts cleanly when syllables are inserted before stressed syllable!
    f_lex_root = _mk_form(
        ("k", "a", "t", "a"),
        form_id="F_LEX_ROOT",
        grammar=gram,
        stress_system="lexical",
        lexical_stress_slot_id="S_F_LEX_ROOT_3",
        lexical_stress_syllable_index=1,
    )
    assert f_lex_root.lexical_stress_syllable_index == 1
    out_lex_part, _, _ = _reduplicate_word_form(
        f_lex_root,
        mode="partial_cv",
        new_form_id="F_LEX_PART",
        syllabify_fn=lambda wf: syllabify_word(wf, grammar=gram, stress_system="lexical"),
    )
    assert out_lex_part.lexical_stress_syllable_index == 2
    assert [s.stressed for s in out_lex_part.syllables] == [False, False, True]

    out_lex_full_nosyl, _, _ = _reduplicate_word_form(
        f_lex_root.model_copy(update={"syllables": ()}),
        mode="full",
        new_form_id="F_LEX_FULL_NOSYL",
    )
    assert out_lex_full_nosyl.lexical_stress_syllable_index == 3

    out_lex_full, _, _ = _reduplicate_word_form(
        f_lex_root,
        mode="full",
        new_form_id="F_LEX_FULL",
        syllabify_fn=lambda wf: syllabify_word(wf, grammar=gram, stress_system="lexical"),
    )
    # In `+`-delimited full reduplication `k a t ˈa + k a t ˈa`, root domain keeps stress on syl 3!
    assert [s.stressed for s in out_lex_full.syllables] == [False, True, False, True]

    # When lexical_stress_slot_id is None, shifted index alone keeps stress on `t a` (syl 2)!
    f_lex_idx_only = f_lex_root.model_copy(
        update={"lexical_stress_slot_id": None, "syllables": ()}
    )
    out_lex_idx, _, _ = _reduplicate_word_form(
        f_lex_idx_only,
        mode="partial_cv",
        new_form_id="F_LEX_IDX_ONLY",
        syllabify_fn=lambda wf: syllabify_word(wf, grammar=gram, stress_system="lexical"),
    )
    assert out_lex_idx.lexical_stress_syllable_index == 2
    assert [s.stressed for s in out_lex_idx.syllables] == [False, False, True]

    # Also verify lexical_stress_syllable_index stays shifted even when syllabify_fn=None!
    out_lex_nosyl, _, _ = _reduplicate_word_form(
        f_lex_root.model_copy(update={"syllables": ()}),
        mode="partial_cv",
        new_form_id="F_LEX_NOSYL",
    )
    assert out_lex_nosyl.lexical_stress_syllable_index == 2

    # When stress is on a prefix BEFORE the root (`ˈk a - t u`), insertion at root does NOT shift index 0!
    f_lex_pref_st = f_aff.model_copy(
        update={"lexical_stress_slot_id": "S1", "lexical_stress_syllable_index": 0}
    )
    out_pref_st, _, _ = _reduplicate_word_form(
        f_lex_pref_st,
        mode="partial_cv",
        new_form_id="F_PREF_ST",
        syllabify_fn=lambda wf: syllabify_word(wf, grammar=gram, stress_system="lexical"),
    )
    assert out_pref_st.lexical_stress_syllable_index == 0

    # 4. Bare vowel-initial root `*i l a i t i` is skipped cleanly for `partial_cv` (zero `i - i` hiatus)!
    f_v_init = _mk_form(("i", "l", "a", "i", "t", "i"), form_id="F_ILAITI", concept_id="CONCEPT_V", grammar=gram)
    f_c_init = _mk_form(("p", "a", "t", "a"), form_id="F_PATA", concept_id="CONCEPT_C", grammar=gram)
    lex_v_only = {
        "CONCEPT_V": LexemeEntry(concept_id="CONCEPT_V", pos=PartOfSpeech.NOUN, citation_forms=(f_v_init,))
    }
    res_v_skip = apply_reduplication(
        lex_v_only,
        branch_id="N00->L01",
        step_order=5,
        time_from_root_ky=1.0,
        rng=np.random.default_rng(77),
        mode="partial_cv",
        grammar=gram,
    )
    assert res_v_skip.affected_concept_ids == ()
    assert res_v_skip.edges == ()
    assert res_v_skip.events == ()
    assert res_v_skip.lexemes["CONCEPT_V"].citation_forms[0].serialize_tokens() == ("i", "l", "a", "i", "t", "i")

    # Explicit target_concept_ids also skips bare V-initial root for partial_cv, while full still works!
    res_v_exp_skip = apply_reduplication(
        lex_v_only,
        branch_id="N00->L01",
        step_order=6,
        time_from_root_ky=1.1,
        rng=np.random.default_rng(78),
        mode="partial_cv",
        target_concept_ids=("CONCEPT_V",),
        grammar=gram,
    )
    assert res_v_exp_skip.affected_concept_ids == ()
    res_v_full = apply_reduplication(
        lex_v_only,
        branch_id="N00->L01",
        step_order=7,
        time_from_root_ky=1.2,
        rng=np.random.default_rng(79),
        mode="full",
        target_concept_ids=("CONCEPT_V",),
        grammar=gram,
    )
    assert res_v_full.affected_concept_ids == ("CONCEPT_V",)
    assert res_v_full.lexemes["CONCEPT_V"].citation_forms[0].serialize_tokens() == (
        "i", "l", "a", "i", "t", "i", "+", "i", "l", "a", "i", "t", "i"
    )

    # Mixed lexicon: `partial_cv` picks only C-initial `CONCEPT_C` and never V-initial `CONCEPT_V`!
    lex_mixed = {
        "CONCEPT_V": LexemeEntry(concept_id="CONCEPT_V", pos=PartOfSpeech.NOUN, citation_forms=(f_v_init,)),
        "CONCEPT_C": LexemeEntry(concept_id="CONCEPT_C", pos=PartOfSpeech.NOUN, citation_forms=(f_c_init,)),
    }
    res_mix = apply_reduplication(
        lex_mixed,
        branch_id="N00->L01",
        step_order=8,
        time_from_root_ky=1.3,
        rng=np.random.default_rng(80),
        mode="partial_cv",
        max_targets=4,
        grammar=gram,
    )
    assert res_mix.affected_concept_ids == ("CONCEPT_C",)


def test_fix2_3_4_regression_seed_15404_fam04_coalesce_glide_and_isolating_redup(tmp_path: Path) -> None:
    """SYNTH_V10_FAM_04 (seed=15404) regression: COALESCE parity, [+round] glide rounding, & isolating `+` REDUP."""
    base = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE, family_id="SYNTH_IT9_15404", seed=15404
    )
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)

    by_id = {r.rule_id: r for r in bundle.branch_rules.rules}

    # 1. Fix 2: R_N01_to_L03_0000 (COALESCE) has 100% ForwardRuleEngine parity including `u n ³⁵ -> ũ ³⁵`
    r_coal = by_id["R_N01_to_L03_0000"]
    assert r_coal.operation == "coalesce"
    assert bundle.node_forms_by_node["N01"]["CONCEPT_021"][0].serialize_tokens() == ("u", "n", "³⁵")
    assert bundle.node_forms_by_node["L03"]["CONCEPT_021"][0].serialize_tokens() == ("ũ", "³⁵")
    fre_mod = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    p_classes = {c.class_id: tuple(c.members) for c in bundle.phoneme_classes.classes}
    eng = fre_mod.ForwardRuleEngine(phoneme_classes=p_classes)
    parsed_coal = eng.parse(r_coal.dsl_projection, rule_id=r_coal.rule_id)
    assert tuple(eng.apply_rule(parsed_coal, ("u", "n", "³⁵")).output_segments) == ("ũ", "³⁵")

    # 2. Fix 3: No glide-conditioned vowel rounding rule across the entire family may use bare `$GLIDE`
    #    (every glide-triggered vowel rounding rule must require `+round`).
    for r_all in bundle.branch_rules.rules:
        if (
            r_all.operation == "substitute"
            and r_all.feature_delta.get("round") == "+"
            and r_all.target_predicate.get("syllabic") == "+"
        ):
            assert "$GLIDE" not in r_all.dsl_projection, (
                f"Bare $GLIDE on vowel rounding rule {r_all.rule_id}: {r_all.dsl_projection!r}"
            )

    # 3. Fix 4: Zero `-` boundaries in isolating Sinosphere forms across all nodes, and every EVT_REDUP uses `+`!
    redup_evs = [
        ev
        for ev in bundle.events.events
        if ev.event_kind == "morphology" and ev.details.get("operation") == "reduplication"
    ]
    assert redup_evs, "Expected reduplication events in seed=15404"
    for ev in redup_evs:
        assert ev.details.get("boundary_symbol") == "+", f"Non-+ boundary on isolating REDUP: {ev}"
    for nid, lex_map in bundle.node_forms_by_node.items():
        for cid, forms in lex_map.items():
            for f in forms:
                assert all(b.symbol == "+" for b in f.boundaries), (
                    f"Unexpected '-' boundary in isolating Sinosphere {nid}/{cid}: {f.serialize_tokens()}"
                )

    # 4. Bundle export & strict validation pass with 0 errors and 0 warnings
    exp = export_simulation_bundle(
        bundle, tmp_path / "fam15404", export_paradigms=False, blind_leaf_bundle=True
    )
    rep = validate_bundle(exp.bundle_root)
    assert rep.ok, f"validate_bundle errors: {rep.errors}"
    assert rep.warnings == (), f"validate_bundle warnings: {rep.warnings}"
