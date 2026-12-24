"""Iteration-4 Slice-B simulator, morphology, seeding, contact, noise, and tail-event closure tests.

Covers:
- B3.2: Organic N00 inventory pruning without CONCEPT_001..010 hapax stuffing, geminate/coda hygiene.
- B4.2: 4-executor multi-slot onset REGISTROGENESIS_ONSET parity (z g eː -> s k eː L) & rule_extensions.
- B4.3: Minimum-1-root-vowel seam hiatus invariant (sao + -a, foa + -a), clade_affixation seam repair,
        and post_vowel_segments allomorphy selection during analogical leveling.
- B5.2: w_spatial**3 donor-selection sharpening (preserving contact volume), pooled >= 75% downhill
        prestige directionality on fusional_paradigmatic, and fused-loan cognate-suffix dedup.
- B5.3: Strict 1-step adjacent vowel Miller-Nicely slips & SYLLABLE_PRIVATIVE H=⁵⁵ hygiene
        (no ⁵⁵->⁴⁵ contour slips; no spurious H=⁵⁵ on atonal/Low loans).
- Q3  : truth/typology_tail_events.json export, validate_bundle 0 errors/0 warnings, and
        multi-preset non-starvation rules-per-leaf check.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _extract_form_rule_extension_triples,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.borrowing import execute_borrowing_event
from conlang_cognate_generation.lexicon.initializer import (
    _CORE_ANCHOR_SEGMENTS,
    ConceptProfile,
    build_stem_word_form,
    ensure_inventory_coverage,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import (
    _is_valid_vowel_slip,
    apply_leaf_transcription_noise,
    sample_miller_nicely_confusion,
)
from conlang_cognate_generation.morphology.innovations import (
    apply_boundary_fusion,
    apply_clade_affixation,
)
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    apply_analogical_leveling,
    inflect_stem,
    resolve_seam_hiatus,
)
from conlang_cognate_generation.oracle.identifiability import _CascadeEngine
from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    canonicalize_bipa_token,
    get_feature_vector,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.phonotactics import (
    SINOSPHERE_ALLOWED_CODAS,
    select_donor_envelope,
)
from conlang_cognate_generation.phonology.prosody import (
    apply_onset_registrogenesis_to_form,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    apply_rule_to_form,
    build_registrogenesis_onset_mapping,
    compile_rule_dsl_projection,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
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
from conlang_cognate_generation.schemas.sidecars import (
    EventsTruthFile,
    ProtoLexiconTruthFile,
    TypologyTailEventsTruthFile,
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
from conlang_cognate_generation.tree.phylo import PhyloEdge, PhyloNode, SimulatedPhylogeny


def _make_word(
    form_id: str,
    variety_id: str,
    concept_id: str,
    etymon_id: str,
    symbols: tuple[str, ...],
    *,
    boundaries: tuple[BoundarySlot, ...] = (),
    morphs: tuple[Morph, ...] | None = None,
    slot_morph_ids: tuple[str, ...] | None = None,
    tones: tuple[ToneAuto, ...] = (),
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    if morphs is None:
        m0 = Morph(morph_id=f"M_{form_id}_0", etymon_id=etymon_id, role=MorphRole.ROOT)
        morphs = (m0,)
    if slot_morph_ids is None:
        slot_morph_ids = tuple(morphs[0].morph_id for _ in symbols)
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=sym,
            morph_id=slot_morph_ids[i],
            origin_etymon_id=etymon_id,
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
        morphs=morphs,
        tones=tones,
        syllables=(),
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar) if grammar is not None else wf


# ---------------------------------------------------------------------------
# B3.2: Organic N00 Inventory Pruning & Randomized Anchor Coverage
# ---------------------------------------------------------------------------


def test_b32_organic_n00_pruning_no_frontloaded_hapax_and_geminate_coda_hygiene() -> None:
    """N00 seeds only core anchors at randomized indices; zero #Cː- geminates, zero unlicensed Sinosphere codas."""
    priors = load_bundled_priors()

    # 1. Explicit stress test with geminate kː and rare consonants under max_onset=1 + SINOSPHERE_ALLOWED_CODAS
    gram1 = SyllabificationGrammar(max_onset=1, max_coda=1)
    cons_with_rare = ("p", "t", "k", "m", "n", "s", "l", "kː", "c", "ɠ", "ɖ", "ʐ", "qʰ", "χ")
    vows = ("a", "e", "i", "o", "u")
    cfg_sino = SimulationConfig.from_preset(
        PresetName.TONAL_SINOSPHERE,
        seed=4041,
        lexicon=LexiconConfig(num_core_concepts=60, latent_pool_multiplier=2),
        oracle=OracleConfig(enabled=False),
    )
    env_sino = select_donor_envelope(cfg_sino, priors.phonotactic, np.random.default_rng(4041))
    init_sino = initialize_proto_lexicon(
        cfg_sino,
        priors,
        cons_with_rare,
        vows,
        np.random.default_rng(4041),
        grammar=gram1,
        donor_envelope=env_sino,
        syllabify_fn=lambda f: syllabify_word(f, grammar=gram1),
    )
    core_counts: Counter[str] = Counter()
    for ent in init_sino.core_lexicon.values():
        f = ent.citation_forms[0]
        # Zero word-initial geminates #Cː-
        assert get_feature_vector(f.slots[0].symbol)["long"] == "-" or get_feature_vector(f.slots[0].symbol)["syllabic"] == "+", (
            f"Word-initial geminate consonant found in {f.form_id}: {[s.symbol for s in f.slots]}"
        )
        syl_f = syllabify_word(f, grammar=gram1)
        slot_by_id = {s.slot_id: s.symbol for s in syl_f.slots}
        for syl in syl_f.syllables:
            for csid in syl.coda_slot_ids:
                csym = canonicalize_bipa_token(slot_by_id[csid])
                assert csym in SINOSPHERE_ALLOWED_CODAS, (
                    f"Unlicensed Sinosphere coda {csym!r} in {f.form_id}: {[s.symbol for s in f.slots]}"
                )
        for s in f.slots:
            core_counts[s.symbol] += 1

    # Core structural anchors intersected with inventory must each have >= 2 tokens in core_lexicon.
    for anchor in _CORE_ANCHOR_SEGMENTS & set(cons_with_rare + vows):
        assert core_counts[anchor] >= 2, f"Core anchor {anchor!r} under-attested: {core_counts[anchor]}"

    # Direct ensure_inventory_coverage with anchors_only=False still forbids #kː- word-initially!
    small_core = {
        f"CONCEPT_{i:03d}": LexemeEntry(
            concept_id=f"CONCEPT_{i:03d}",
            pos=PartOfSpeech.NOUN,
            citation_forms=(
                _make_word(
                    f"F_N00_C{i:03d}",
                    "N00",
                    f"CONCEPT_{i:03d}",
                    f"ETY_{i:03d}",
                    ("p", "a", "t", "a") if i % 2 == 0 else ("k", "i", "n", "u"),
                    grammar=gram1,
                ),
            ),
        )
        for i in range(1, 21)
    }
    seen = {e.citation_forms[0].serialize_tokens() for e in small_core.values()}
    ensure_inventory_coverage(
        small_core,
        {},
        ("p", "t", "k", "n", "kː"),
        ("a", "i", "u"),
        seen,
        grammar=gram1,
        rng=np.random.default_rng(19),
        anchors_only=False,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
        syllabify_fn=lambda f: syllabify_word(f, grammar=gram1),
    )
    k_long_positions = [
        (cid, idx)
        for cid, e in small_core.items()
        for idx, s in enumerate(e.citation_forms[0].slots)
        if s.symbol == "kː"
    ]
    assert k_long_positions, "Expected geminate kː to be seeded intervocalically"
    for cid, idx in k_long_positions:
        n_s = len(small_core[cid].citation_forms[0].slots)
        assert 0 < idx < n_s - 1, f"Geminate kː placed at word edge ({cid} idx={idx})"

    # 2. Full-simulator N00 check across presets: zero front-loaded CONCEPT_001..010 hapax stuffing!
    for idx_p, preset in enumerate((PresetName.OPEN, PresetName.TONAL_SINOSPHERE, PresetName.ICELANDIC_ISOLATE)):
        cfg = SimulationConfig.from_preset(
            preset,
            seed=4100 + idx_p,
            tree=TreeConfig(num_leaves=4, root_depth_ky=2.5),
            lexicon=LexiconConfig(num_core_concepts=50, latent_pool_multiplier=2),
            oracle=OracleConfig(enabled=False),
            emit_workbench_payload=False,
        )
        b = simulate_family(cfg, priors=priors)
        margs_n00 = set(b.proto_lexicons.node_marginal_inventories.get("N00", ()))
        # Organic N00 marginals should be small (no 9-18 stuffed hapax pileup!)
        assert len(margs_n00) <= 6, f"{preset.value} N00 has excessive marginals ({len(margs_n00)}): {margs_n00}"
        # Count how many 1x marginals sit strictly inside CONCEPT_001..010 vs CONCEPT_011..050
        early_margs = set()
        for cid, forms in b.node_forms_by_node["N00"].items():
            cnum = int(cid.split("_")[-1])
            if cnum <= 10:
                for f in forms:
                    for s in f.slots:
                        if s.symbol in margs_n00:
                            early_margs.add(s.symbol)
        assert len(early_margs) <= 4, f"{preset.value} front-loaded marginals in CONCEPT_001..010: {early_margs}"


# ---------------------------------------------------------------------------
# B4.2: 4-Executor Multi-Slot Onset REGISTROGENESIS_ONSET Parity
# ---------------------------------------------------------------------------


def test_b42_four_executor_multislot_onset_registrogenesis_parity() -> None:
    """All 4 executors (rules.py, prosody/simulator, oracle/_CascadeEngine, CR ForwardRuleEngine)
    devoice EVERY voiced obstruent in multi-consonant onsets (z g eː -> s k eː L, s b a -> s p a L,
    b l a -> p l a L, z g a + d b u -> s k a L + t p u L) with one register mark per syllable."""
    cr_fe = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    ForwardRuleEngine = cr_fe.ForwardRuleEngine

    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    cons = ("b", "d", "g", "z", "p", "t", "k", "s", "l")
    vows = ("a", "eː", "u")
    reg_map = build_registrogenesis_onset_mapping(cons, aspirate_devoiced=False)
    reg_rule = ExecutableSoundRule(
        rule_id="R_B42_REG",
        rule_family=RuleFamily.PROSODY_TONOGENESIS,
        operation=RuleOperation.REGISTROGENESIS_ONSET,
        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
        target_symbols=tuple(sorted(reg_map)),
        explicit_mapping=reg_map,
        feature_delta={"voice": "-"},
        syllable_position="onset",
        description="Multi-slot onset devoicing registrogenesis",
    )
    tmap = {"H": "⁵⁵", "L": "²²"}
    inv_reg = PhonemeInventory(
        consonants=cons,
        vowels=vows,
        is_tonal=True,
        tone_categories=("H", "L"),
        tone_realization_map=tmap,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    p_cfg = ProsodyToneConfig(stress_system="none")

    # Minimal 4-node tree (3 leaves) for oracle _CascadeEngine executor
    phylo = SimulatedPhylogeny(
        root_id="N00",
        nodes=(
            PhyloNode(node_id="N00", parent_id=None, children_ids=("L01", "L02", "L03"), time_from_root_ky=0.0, is_root=True, is_leaf=False),
            PhyloNode(node_id="L01", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_root=False, is_leaf=True),
            PhyloNode(node_id="L02", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_root=False, is_leaf=True),
            PhyloNode(node_id="L03", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_root=False, is_leaf=True),
        ),
        edges=(
            PhyloEdge(branch_id="N00->L01", parent_id="N00", child_id="L01", duration_ky=1.0, t_start_ky=0.0, t_end_ky=1.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L02", parent_id="N00", child_id="L02", duration_ky=1.0, t_start_ky=0.0, t_end_ky=1.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L03", parent_id="N00", child_id="L03", duration_ky=1.0, t_start_ky=0.0, t_end_ky=1.0, is_terminal=True),
        ),
        root_depth_ky=1.0,
        total_depth_ky=1.0,
        ingroup_leaf_ids=("L01", "L02", "L03"),
        leaf_ids=("L01", "L02", "L03"),
        internal_node_ids=("N00",),
    )
    proto_stub = ProtoLexiconTruthFile(
        family_id="SYNTH_B42",
        dataset_id="SYNTH_B42",
        root_node_id="N00",
        newick="(L01:1.0,L02:1.0,L03:1.0)N00;",
        proto_forms=(),
        node_inventories={"N00": inv_reg.all_segments, "L01": inv_reg.all_segments, "L02": inv_reg.all_segments, "L03": inv_reg.all_segments},
        node_tone_realizations={"L01": tmap, "L02": tmap, "L03": tmap},
    )
    cascade = _CascadeEngine(
        phylogeny=phylo,
        prosody_cfg=p_cfg,
        executable_rules_by_branch={"N00->L01": (reg_rule,), "N00->L02": (), "N00->L03": ()},
        node_inventories={"N00": inv_reg, "L01": inv_reg, "L02": inv_reg, "L03": inv_reg},
        proto_lexicons=proto_stub,
        events=EventsTruthFile(family_id="SYNTH_B42", events=()),
        initial_grammar=gram,
    )

    dsl, _ = compile_rule_dsl_projection(reg_rule, inventory_segments=inv_reg.all_segments)
    fre = ForwardRuleEngine(candidate_inventory=inv_reg.all_segments)
    parsed_fre = fre.parse(dsl, operation="registrogenesis_onset", rule_id=reg_rule.rule_id)

    cases = [
        ("zge", ("z", "g", "eː"), (), None, None, ("s", "k", "eː"), ("L",)),
        ("sba", ("s", "b", "a"), (), None, None, ("s", "p", "a"), ("L",)),
        ("bla", ("b", "l", "a"), (), None, None, ("p", "l", "a"), ("L",)),
        ("pla", ("p", "l", "a"), (), None, None, ("p", "l", "a"), ("H",)),
        (
            "zga_plus_dbu",
            ("z", "g", "a", "d", "b", "u"),
            (BoundarySlot(boundary_id="B0", symbol="+", after_slot_index=2, left_morph_id="M0", right_morph_id="M1"),),
            (
                Morph(morph_id="M0", etymon_id="ETY_0", role=MorphRole.COMPOUND_STEM),
                Morph(morph_id="M1", etymon_id="ETY_1", role=MorphRole.ROOT),
            ),
            ("M0", "M0", "M0", "M1", "M1", "M1"),
            ("s", "k", "a", "t", "p", "u"),
            ("L", "L"),
        ),
    ]

    for name, syms, bounds, morphs, smids, exp_segs, exp_regs in cases:
        form = _make_word(
            f"F_{name}",
            "N00",
            "CONCEPT_001",
            "ETY_001",
            syms,
            boundaries=bounds,
            morphs=morphs,
            slot_morph_ids=smids,
            grammar=gram,
        )
        # Executor 1: phonology.rules.apply_rule_to_form
        out_r, _, _ = apply_rule_to_form(
            form, reg_rule, grammar=gram, prosody_cfg=p_cfg, tone_map=tmap, inventory=inv_reg
        )
        # Executor 2: phonology.prosody.apply_onset_registrogenesis_to_form (used by simulator.py)
        out_p, edges_p, _ = apply_onset_registrogenesis_to_form(
            form,
            tone_map=tmap,
            prosody_cfg=p_cfg,
            grammar=gram,
            aspirate_devoiced=False,
            target_regime=ToneRegime.SIMPLE,
            inventory=inv_reg,
        )
        # Executor 3: oracle/identifiability._CascadeEngine
        out_o = cascade.replay_branch("N00->L01", form)
        # Executor 4: cognate_reconstruction.ForwardRuleEngine
        step_fre = fre.apply_rule(parsed_fre, form.serialize_tokens())
        fre_segs = tuple(tok for tok in step_fre.output_segments if tok not in ("H", "L", "+"))
        fre_regs = tuple(tok for tok in step_fre.output_segments if tok in ("H", "L"))

        r_segs = tuple(s.symbol for s in out_r.slots)
        p_segs = tuple(s.symbol for s in out_p.slots)
        o_segs = tuple(s.symbol for s in out_o.slots)
        r_regs = tuple(t.tone_category for t in out_r.tones)
        p_regs = tuple(t.tone_category for t in out_p.tones)
        o_regs = tuple(t.tone_category for t in out_o.tones)

        assert r_segs == p_segs == o_segs == fre_segs == exp_segs, (
            f"{name} segmental mismatch: rules={r_segs}, prosody={p_segs}, oracle={o_segs}, fre={fre_segs}, exp={exp_segs}"
        )
        assert r_regs == p_regs == o_regs == exp_regs, (
            f"{name} register mismatch: rules={r_regs}, prosody={p_regs}, oracle={o_regs}, exp={exp_regs}"
        )
        if exp_regs != ("H",):
            assert fre_regs == exp_regs, f"{name} FRE register mismatch: {fre_regs} != {exp_regs}"

        # Verify simulator rule_extensions triple extraction captures BOTH z->s and g->k on z g eː!
        if name == "zge":
            triples = _extract_form_rule_extension_triples("CONCEPT_001", reg_rule, form, out_p, edges_p)
            assert ("CONCEPT_001", "z", "s") in triples
            assert ("CONCEPT_001", "g", "k") in triples


# ---------------------------------------------------------------------------
# B4.3: Minimum-1-Root-Vowel Seam Invariant, Clade Affixation & Leveling Allomorphy
# ---------------------------------------------------------------------------


def test_b43_minimum_one_root_vowel_hiatus_clade_affixation_and_leveling_allomorphy() -> None:
    """sao + -a never produces vowelless s- or #sj-; clade_affixation & leveling preserve >=1 root vowel and post_vowel_segments."""
    gram1 = SyllabificationGrammar(max_onset=1, max_coda=1)
    m_root = Morph(morph_id="M0", etymon_id="ETY_061", role=MorphRole.ROOT)
    m_suf = Morph(morph_id="M1", etymon_id="ETY_CLADE_AFF", role=MorphRole.SUFFIX)

    # 1. Direct resolve_seam_hiatus on sao + -a and foa + -a WITH glide buffer available -> sao-ja, foa-ja!
    for root_syms in (("s", "a", "o"), ("f", "o", "a")):
        slots = tuple(
            SegSlot(slot_id=f"S{i}", symbol=sym, morph_id="M0", origin_etymon_id="ETY_061")
            for i, sym in enumerate(root_syms)
        ) + (SegSlot(slot_id="S3", symbol="a", morph_id="M1", origin_etymon_id="ETY_CLADE_AFF"),)
        b0 = (BoundarySlot(boundary_id="B0", symbol="-", after_slot_index=2, left_morph_id="M0", right_morph_id="M1"),)
        out_s, _, out_m, _, _, notes = resolve_seam_hiatus(
            slots,
            b0,
            (m_root, m_suf),
            (),
            available_vowels=("a", "e", "i", "o", "u"),
            available_consonants=("p", "t", "k", "s", "f", "j", "w", "n"),
        )
        assert tuple(s.symbol for s in out_s) == root_syms + ("j", "a"), (
            f"Expected glide buffer {root_syms + ('j', 'a')}, got {tuple(s.symbol for s in out_s)}"
        )
        root_v_cnt = sum(
            1 for s in out_s if s.morph_id == "M0" and get_feature_vector(s.symbol)["syllabic"] == "+"
        )
        assert root_v_cnt >= 1
        assert any("hiatus_epenthesis" in n for n in notes)

        # Even WITHOUT available_consonants, root MUST STILL keep >= 1 vowel (NEVER vowelless 's-'!)
        out_s2, _, _, _, _, _ = resolve_seam_hiatus(
            slots, b0, (m_root, m_suf), (), available_vowels=("a", "e", "i", "o", "u")
        )
        root_v_cnt2 = sum(
            1 for s in out_s2 if s.morph_id == "M0" and get_feature_vector(s.symbol)["syllabic"] == "+"
        )
        assert root_v_cnt2 >= 1, f"Vowelless root created without buffer: {[s.symbol for s in out_s2]}"
        # Zero VVV+ runs!
        v_run = 0
        for s in out_s2:
            v_run = (v_run + 1) if get_feature_vector(s.symbol)["syllabic"] == "+" else 0
            assert v_run <= 2, f"VVV+ survived: {[x.symbol for x in out_s2]}"

    # Single-vowel prefix a- + 1-vowel root at -> root MUST keep >= 1 vowel!
    m_pre = Morph(morph_id="MP", etymon_id="ETY_PRE", role=MorphRole.PREFIX)
    m_r_at = Morph(morph_id="MR", etymon_id="ETY_AT", role=MorphRole.ROOT)
    slots_pre = (
        SegSlot(slot_id="P0", symbol="a", morph_id="MP", origin_etymon_id="ETY_PRE"),
        SegSlot(slot_id="R0", symbol="a", morph_id="MR", origin_etymon_id="ETY_AT"),
        SegSlot(slot_id="R1", symbol="t", morph_id="MR", origin_etymon_id="ETY_AT"),
    )
    b_pre = (BoundarySlot(boundary_id="BP", symbol="-", after_slot_index=0, left_morph_id="MP", right_morph_id="MR"),)
    out_sp, _, _, _, _, _ = resolve_seam_hiatus(
        slots_pre, b_pre, (m_pre, m_r_at), (), available_vowels=("a", "e", "i")
    )
    assert sum(1 for s in out_sp if s.morph_id == "MR" and get_feature_vector(s.symbol)["syllabic"] == "+") >= 1

    # Adjacent identical long vowels p eː - eː -> p eː (never eːː!)
    slots_long = (
        SegSlot(slot_id="L0", symbol="p", morph_id="M0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="L1", symbol="eː", morph_id="M0", origin_etymon_id="ETY_L"),
        SegSlot(slot_id="L2", symbol="eː", morph_id="M1", origin_etymon_id="ETY_S"),
    )
    b_long = (BoundarySlot(boundary_id="BL", symbol="-", after_slot_index=1, left_morph_id="M0", right_morph_id="M1"),)
    out_sl, _, _, _, _, _ = resolve_seam_hiatus(
        slots_long, b_long, (m_root, m_suf), (), available_vowels=("e", "eː", "a")
    )
    assert tuple(s.symbol for s in out_sl) == ("p", "eː")

    # 2. Clade affixation -a onto sao paradigm (with acc_sg -jit) -> zero vowelless roots & zero #sj- violations!
    tmpl_sao = ParadigmTemplate(
        template_id="TMPL_SAO",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, etymon_id="ETY_NOM", segments=()),
            ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=False, etymon_id="ETY_ACC", segments=("j", "i", "t")),
        ),
    )
    sao_stem = _make_word("F_SAO", "N01", "CONCEPT_061", "ETY_061", ("s", "a", "o"), grammar=gram1)
    sao_par = inflect_stem(sao_stem, tmpl_sao, grammar=gram1, available_vowels=("a", "e", "i", "o", "u"))
    sao_entry = LexemeEntry(
        concept_id="CONCEPT_061",
        pos=PartOfSpeech.NOUN,
        citation_forms=(next(c for c in sao_par.cells if c.is_citation).form,),
        paradigm=sao_par,
    )
    profs = {
        "CONCEPT_061": ConceptProfile(
            concept_id="CONCEPT_061", pos=PartOfSpeech.NOUN, stability_gamma=1.0, borrowability_b=0.2, semantic_cluster_id=1
        )
    }
    aff_res = apply_clade_affixation(
        {"CONCEPT_061": sao_entry},
        profs,
        ("p", "t", "k", "s", "j", "w", "n"),
        ("a", "e", "i", "o", "u"),
        branch_id="N00->N01",
        step_order=1,
        time_from_root_ky=0.5,
        rng=np.random.default_rng(7),
        role=MorphRole.SUFFIX,
        affix_segments=("a",),
        target_concept_ids=("CONCEPT_061",),
        length_modulation=False,
        grammar=gram1,
    )
    aff_ent = aff_res.lexemes["CONCEPT_061"]
    assert aff_ent.paradigm is not None
    for cell in aff_ent.paradigm.cells:
        root_m = next(m for m in cell.form.morphs if m.role is MorphRole.ROOT)
        root_vs = [
            s for s in cell.form.slots if s.morph_id == root_m.morph_id and get_feature_vector(s.symbol)["syllabic"] == "+"
        ]
        assert len(root_vs) >= 1, f"Clade affixation left vowelless root in {cell.cell_id}: {cell.form.serialize_tokens()}"
        assert not find_phonotactic_violations(cell.form.slots, cell.form.boundaries, gram1), (
            f"Clade affixation violated max_onset=1/max_coda=1 in {cell.cell_id}: {cell.form.serialize_tokens()}"
        )

    # 3. Analogical leveling selects post_vowel_segments (-im/-m, -it/-t) when copying vowel-final stem!
    tmpl_pv = ParadigmTemplate(
        template_id="TMPL_PV",
        profile=MorphologyProfile.FUSIONAL,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(
                cell_id="nom_sg",
                features=("NOM", "SG"),
                is_citation=True,
                etymon_id="ETY_AFFIX_NOM",
                segments=("i", "m"),
                post_vowel_segments=("m",),
            ),
            ParadigmAffixSpec(
                cell_id="acc_sg",
                features=("ACC", "SG"),
                is_citation=False,
                etymon_id="ETY_AFFIX_ACC",
                segments=("i", "t"),
                post_vowel_segments=("t",),
            ),
        ),
    )
    tset_pv = ParadigmTemplateSet(
        profile=MorphologyProfile.FUSIONAL,
        templates={PartOfSpeech.NOUN: tmpl_pv},
        class_templates={PartOfSpeech.NOUN: (tmpl_pv,)},
    )
    # Construct paradigm where nom_sg already lost stem-final -t (ka-m) while acc_sg still has kat-it
    ka_stem = _make_word("F_KA", "N01", "CONCEPT_010", "ETY_010", ("k", "a"), grammar=gram1)
    kat_stem = _make_word("F_KAT", "N01", "CONCEPT_010", "ETY_010", ("k", "a", "t"), grammar=gram1)
    par_ka = inflect_stem(ka_stem, tmpl_pv, grammar=gram1, available_vowels=("a", "i", "u"))
    par_kat = inflect_stem(kat_stem, tmpl_pv, grammar=gram1, available_vowels=("a", "i", "u"))
    nom_ka = next(c for c in par_ka.cells if c.cell_id == "nom_sg")
    acc_kat = next(c for c in par_kat.cells if c.cell_id == "acc_sg")
    assert tuple(s.symbol for s in nom_ka.form.slots) == ("k", "a", "m")
    assert tuple(s.symbol for s in acc_kat.form.slots) == ("k", "a", "t", "i", "t")
    mixed_par = par_ka.model_copy(update={"cells": (nom_ka, acc_kat)})
    lvl_res = apply_analogical_leveling(
        {
            "CONCEPT_010": LexemeEntry(
                concept_id="CONCEPT_010",
                pos=PartOfSpeech.NOUN,
                citation_forms=(nom_ka.form,),
                paradigm=mixed_par,
            )
        },
        {
            "CONCEPT_010": ConceptProfile(
                concept_id="CONCEPT_010", pos=PartOfSpeech.NOUN, stability_gamma=1.2, borrowability_b=0.2, semantic_cluster_id=1
            )
        },
        branch_id="N00->N01",
        step_order=3,
        time_from_root_ky=1.0,
        rng=np.random.default_rng(11),
        leveling_probability=1.0,
        strategy="citation",
        templates=tset_pv,
        available_vowels=("a", "i", "u"),
        grammar=gram1,
    )
    leveled_acc = next(
        c for c in lvl_res.lexemes["CONCEPT_010"].paradigm.cells if c.cell_id == "acc_sg"  # type: ignore[union-attr]
    )
    assert tuple(s.symbol for s in leveled_acc.form.slots) == ("k", "a", "t"), (
        f"Expected post_vowel_segments '-t' -> ka-t, got {leveled_acc.form.serialize_tokens()}"
    )


# ---------------------------------------------------------------------------
# B5.2: w_spatial**3 Donor Sharpening, Prestige Directionality & Suffix Dedup
# ---------------------------------------------------------------------------


def test_b52_w_spatial_cubed_neighbor_weighting_prestige_and_fused_suffix_dedup() -> None:
    """Neighbor-sharpened borrowing & areal diffusion beat random-pair distance; pooled prestige >= 75%; fused laduk + -uk -> lad-uk."""
    priors = load_bundled_priors()

    # 1. Spatial sharpening on HIGH_CONTACT_SPRACHBUND: mean loan/areal distance < random contemporaneous pair baseline
    cfg_hc = SimulationConfig.from_preset(
        PresetName.HIGH_CONTACT_SPRACHBUND,
        seed=4201,
        tree=TreeConfig(num_leaves=10, root_depth_ky=3.5),
        lexicon=LexiconConfig(num_core_concepts=45, latent_pool_multiplier=2),
        oracle=OracleConfig(enabled=False),
        emit_workbench_payload=False,
    )
    b_hc = simulate_family(cfg_hc, priors=priors)
    geo = b_hc.geography
    loan_dists: list[float] = []
    rand_dists: list[float] = []
    for ev in b_hc.events.events:
        if ev.event_kind == "borrowing" and not ev.details.get("is_external_substrate"):
            dbid = ev.details.get("donor_branch_id")
            if isinstance(dbid, str) and ev.branch_id:
                t = float(ev.time_from_root_ky)
                loan_dists.append(float(geo.effective_distance(dbid, ev.branch_id, t)))
                active = [e.branch_id for e in b_hc.phylogeny.active_branches_at(t) if e.branch_id != ev.branch_id]
                if active:
                    rand_dists.append(sum(float(geo.effective_distance(a, ev.branch_id, t)) for a in active) / float(len(active)))
    assert len(loan_dists) >= 5, f"Expected healthy loan count on high_contact_sprachbund, got {len(loan_dists)}"
    assert (sum(loan_dists) / len(loan_dists)) < (sum(rand_dists) / len(rand_dists)), (
        f"Expected sharpened mean loan distance < random-pair baseline: {sum(loan_dists)/len(loan_dists):.3f} vs {sum(rand_dists)/len(rand_dists):.3f}"
    )

    # 2. Pooled >= 75% downhill prestige directionality across FUSIONAL_PARADIGMATIC seeds
    total_down = 0
    total_int = 0
    for seed in (303, 10505, 10507):
        cfg_f = SimulationConfig.from_preset(
            PresetName.FUSIONAL_PARADIGMATIC,
            seed=seed,
            tree=TreeConfig(num_leaves=8, root_depth_ky=3.5),
            lexicon=LexiconConfig(num_core_concepts=40, latent_pool_multiplier=2),
            oracle=OracleConfig(enabled=False),
            emit_workbench_payload=False,
        )
        bf = simulate_family(cfg_f, priors=priors)
        for ev in bf.events.events:
            if ev.event_kind == "borrowing" and not ev.details.get("is_external_substrate"):
                dp = ev.details.get("donor_prestige_at_loan")
                rp = ev.details.get("recipient_prestige_at_loan")
                if isinstance(dp, (int, float)) and isinstance(rp, (int, float)):
                    total_int += 1
                    if float(dp) >= float(rp):
                        total_down += 1
    assert total_int >= 10, f"Expected >= 10 pooled internal loans across fusional_paradigmatic, got {total_int}"
    down_frac = total_down / float(total_int)
    assert down_frac >= 0.75, f"Pooled fusional_paradigmatic downhill prestige {down_frac:.3f} < 0.75 ({total_down}/{total_int})"

    # 3. Fused-loan cognate-suffix dedup: donor fused 'laduk' borrowed into recipient with nom_sg '-uk' -> 'lad-uk' (NOT 'laduk-uk')
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    tmpl_uk = ParadigmTemplate(
        template_id="TMPL_UK",
        profile=MorphologyProfile.FUSIONAL,
        pos=PartOfSpeech.NOUN,
        class_id="cls_major",
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(cell_id="nom_sg", features=("NOM", "SG"), is_citation=True, etymon_id="ETY_NOM", segments=("u", "k")),
            ParadigmAffixSpec(cell_id="acc_sg", features=("ACC", "SG"), is_citation=False, etymon_id="ETY_ACC", segments=("i", "m")),
        ),
    )
    tset_uk = ParadigmTemplateSet(
        profile=MorphologyProfile.FUSIONAL,
        templates={PartOfSpeech.NOUN: tmpl_uk},
        class_templates={PartOfSpeech.NOUN: (tmpl_uk,)},
    )
    donor_lad = _make_word("F_LAD", "L02", "CONCEPT_005", "ETY_LAD", ("l", "a", "d"), grammar=gram)
    donor_par = inflect_stem(donor_lad, tmpl_uk, grammar=gram, available_vowels=("a", "i", "u"))
    donor_ent = LexemeEntry(
        concept_id="CONCEPT_005",
        pos=PartOfSpeech.NOUN,
        citation_forms=(next(c for c in donor_par.cells if c.is_citation).form,),
        paradigm=donor_par,
    )
    fused_res = apply_boundary_fusion(
        {"CONCEPT_005": donor_ent},
        branch_id="N00->L02",
        step_order=1,
        time_from_root_ky=1.0,
        rng=np.random.default_rng(1),
        fusion_probability=1.0,
        target_concept_ids=("CONCEPT_005",),
        length_modulation=False,
        grammar=gram,
    )
    donor_fused_laduk = fused_res.lexemes["CONCEPT_005"].citation_forms[0]
    assert tuple(s.symbol for s in donor_fused_laduk.slots) == ("l", "a", "d", "u", "k")

    recip_old = _make_word("F_REC", "L01", "CONCEPT_005", "ETY_OLD", ("p", "a", "n"), grammar=gram)
    recip_ent = LexemeEntry(concept_id="CONCEPT_005", pos=PartOfSpeech.NOUN, citation_forms=(recip_old,))
    loan_ent, _, _, _ = execute_borrowing_event(
        concept_id="CONCEPT_005",
        donor_form=donor_fused_laduk,
        recipient_entry=recip_ent,
        recipient_variety_id="L01",
        recipient_branch_id="N00->L01",
        donor_branch_id="N00->L02",
        donor_node_id="L02",
        recipient_consonants=("p", "t", "k", "d", "l", "m", "n"),
        recipient_vowels=("a", "i", "u"),
        t_loan_ky=1.5,
        total_depth_ky=3.0,
        step_order=2,
        borrowing_config=BorrowingConfig(enabled=True),
        is_external_substrate=False,
        recipient_paradigm_templates=tset_uk,
        recipient_grammar=gram,
        rng=np.random.default_rng(9),
    )
    loan_cit_syms = tuple(s.symbol for s in loan_ent.citation_forms[0].slots)
    assert loan_cit_syms == ("l", "a", "d", "u", "k"), (
        f"Expected deduped lad-uk (not laduk-uk), got {loan_cit_syms}"
    )


# ---------------------------------------------------------------------------
# B5.3: Strict 1-Step Vowel Slips & Privative H=⁵⁵ Hygiene
# ---------------------------------------------------------------------------


def test_b53_strict_one_step_vowel_slips_and_privative_h_hygiene() -> None:
    """Bans multi-axis/skipping vowel slips; disables ⁵⁵->⁴⁵ contour slips and spurious H=⁵⁵ loans in SYLLABLE_PRIVATIVE."""
    # 1. Banned multi-axis & mid-skipping vowel pairs
    banned_pairs = (
        ("a", "ø"),
        ("æ", "ɘ"),
        ("a", "o"),
        ("a", "e"),
        ("a", "ɛ"),
        ("a", "ɜ"),
        ("a", "ə"),
        ("iː", "ɛː"),
        ("i", "ɛ"),
        ("u", "ɔ"),
        ("e", "aː"),
        ("u", "oː"),
        ("o", "ũ"),
        ("i", "u"),
        ("e", "o"),
    )
    for a, b in banned_pairs:
        assert _is_valid_vowel_slip(a, b) is False, f"Multi-axis/skipping vowel slip should be banned: {a}->{b}"

    # Verify exact allowed target supersets across ALL_BIPA_SEGMENTS for a, e, o, i, u
    all_v = [s for s in ALL_BIPA_SEGMENTS if get_feature_vector(s)["syllabic"] == "+"]
    expected_supersets = {
        "a": {"ɑ", "æ", "ɐ", "aː", "a\u0303", "ã"},
        "e": {"i", "ɪ", "ɛ", "ə", "ø", "eː", "e\u0303", "ẽ"},
        "o": {"u", "ʊ", "ɔ", "ø", "ɤ", "oː", "o\u0303", "õ"},
        "i": {"ɪ", "e", "y", "ɨ", "iː", "i\u0303", "ĩ"},
        "u": {"ʊ", "o", "y", "ɯ", "uː", "u\u0303", "ũ"},
    }
    for src, allowed in expected_supersets.items():
        actual = {cand for cand in all_v if _is_valid_vowel_slip(src, cand)}
        assert actual <= allowed, f"Unexpected vowel slip targets for {src!r}: {actual - allowed}"
        assert len(actual) >= 3, f"Expected >= 3 valid 1-step slips for {src!r}, got {actual}"

    # Verify sampling over a rich vowel inventory never emits a banned pair
    rich_inv = ("p", "t", "k", "m", "n", "a", "ɑ", "æ", "ɐ", "e", "ɛ", "i", "ɪ", "o", "ɔ", "u", "ʊ", "ø", "ɘ", "ə", "iː", "ɛː", "aː")
    rng = np.random.default_rng(5301)
    for _ in range(100):
        for v in ("a", "e", "o", "i", "u", "iː", "æ"):
            out_v = sample_miller_nicely_confusion(v, rng, inventory=rich_inv)
            assert _is_valid_vowel_slip(v, out_v), f"Sampled invalid slip {v}->{out_v}"

    # 2. SYLLABLE_PRIVATIVE fieldwork noise NEVER applies ⁵⁵ -> ⁴⁵ contour pitch slip!
    priv_map = {"H": "⁵⁵"}
    priv_inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "m", "n", "s", "l"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("H",),
        tone_realization_map=priv_map,
        tone_regime=ToneRegime.SIMPLE,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
    )
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    priv_lex: dict[str, LexemeEntry] = {}
    for idx in range(1, 51):
        cid = f"CONCEPT_{idx:03d}"
        wf = _make_word(
            f"F_L01_{cid}",
            "L01",
            cid,
            f"ETY_{idx:03d}",
            ("p", "a", "t", "i"),
            tones=(
                ToneAuto(
                    tone_id=f"T_{idx}_0",
                    targets=("H",),
                    docked_nucleus_slot_id=f"S_F_L01_{cid}_1",
                    surface_chao="⁵⁵",
                    tone_category="H",
                ),
            ),
            grammar=gram,
        )
        priv_lex[cid] = LexemeEntry(concept_id=cid, pos=PartOfSpeech.NOUN, citation_forms=(wf,))

    noisy_cfg = NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY).model_copy(
        update={"transcription_slip_rate": 1.0}
    )
    ln_res = apply_leaf_transcription_noise(
        priv_lex,
        noisy_cfg,
        branch_id="N00->L01",
        step_order=10,
        time_from_root_ky=3.0,
        rng=np.random.default_rng(5302),
        inventory=priv_inv.all_segments,
        tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
        tone_realization_map=priv_map,
    )
    assert len(ln_res.affected_concept_ids) == 50
    for ent in ln_res.lexemes.values():
        for t in ent.citation_forms[0].tones:
            assert t.surface_chao == "⁵⁵", (
                f"Privative H=⁵⁵ suffered contour pitch-slip to {t.surface_chao!r}!"
            )

    # 3. Borrowing into SYLLABLE_PRIVATIVE from atonal OR exclusively-Low donor stays unaccented (tones == ())!
    recip_base = priv_lex["CONCEPT_001"]
    donor_atonal = _make_word("F_ATON", "L02", "CONCEPT_001", "ETY_ATON", ("k", "a", "m", "u"), tones=(), grammar=gram)
    donor_low = _make_word(
        "F_LOW",
        "L03",
        "CONCEPT_001",
        "ETY_LOW",
        ("k", "a", "m", "u"),
        tones=(
            ToneAuto(tone_id="TL0", targets=chao_to_targets("²²"), docked_nucleus_slot_id="S_F_LOW_1", surface_chao="²²", tone_category="L1"),
            ToneAuto(tone_id="TL1", targets=chao_to_targets("²¹"), docked_nucleus_slot_id="S_F_LOW_3", surface_chao="²¹", tone_category="L2"),
        ),
        grammar=gram,
    )
    donor_high = _make_word(
        "F_HIGH",
        "L04",
        "CONCEPT_001",
        "ETY_HIGH",
        ("k", "a", "m", "u"),
        tones=(
            ToneAuto(tone_id="TH0", targets=chao_to_targets("⁵⁵"), docked_nucleus_slot_id="S_F_HIGH_1", surface_chao="⁵⁵", tone_category="H1"),
            ToneAuto(tone_id="TH1", targets=chao_to_targets("¹¹"), docked_nucleus_slot_id="S_F_HIGH_3", surface_chao="¹¹", tone_category="L1"),
        ),
        grammar=gram,
    )
    for donor_f, expect_toned in ((donor_atonal, False), (donor_low, False), (donor_high, True)):
        ent_out, _, _, _ = execute_borrowing_event(
            concept_id="CONCEPT_001",
            donor_form=donor_f,
            recipient_entry=recip_base,
            recipient_variety_id="L01",
            recipient_branch_id="N00->L01",
            donor_branch_id=f"N00->{donor_f.variety_id}",
            donor_node_id=donor_f.variety_id,
            recipient_consonants=priv_inv.consonants,
            recipient_vowels=priv_inv.vowels,
            t_loan_ky=2.0,
            total_depth_ky=3.0,
            step_order=5,
            borrowing_config=BorrowingConfig(enabled=True),
            recipient_tone_realization_map=priv_map,
            recipient_tone_targets_map={"H": ("H",)},
            recipient_tone_domain=ToneDomain.SYLLABLE_PRIVATIVE,
            recipient_inventory=priv_inv,
            recipient_grammar=gram,
            rng=np.random.default_rng(5303),
        )
        out_tones = ent_out.citation_forms[0].tones
        if expect_toned:
            assert len(out_tones) == 1 and out_tones[0].surface_chao == "⁵⁵"
        else:
            assert out_tones == (), (
                f"Expected unaccented loan from {donor_f.form_id} into SYLLABLE_PRIVATIVE, got {out_tones}"
            )


# ---------------------------------------------------------------------------
# Q3: truth/typology_tail_events.json Export, Strict Validation & Non-Starvation
# ---------------------------------------------------------------------------


def test_q3_typology_tail_events_export_validation_and_non_starvation(tmp_path: Path) -> None:
    """Multi-preset export writes valid truth/typology_tail_events.json (0 errors, 0 warnings) with healthy rules-per-leaf."""
    priors = load_bundled_priors()
    presets = (
        PresetName.STANDARD,
        PresetName.OPEN,
        PresetName.TONAL_SINOSPHERE,
        PresetName.FUSIONAL_PARADIGMATIC,
        PresetName.HIGH_CONTACT_SPRACHBUND,
    )
    total_rules_per_leaf: list[float] = []

    for idx, preset in enumerate(presets):
        base = SimulationConfig.from_preset(preset, seed=4500 + idx)
        cfg = base.model_copy(
            update={
                "family_id": f"SYNTH_IT4_{idx:02d}",
                "tree": base.tree.model_copy(update={"num_leaves": 5}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 20}),
                "oracle": OracleConfig(enabled=False),
                "emit_workbench_payload": False,
            }
        )
        bundle = simulate_family(cfg, priors=priors)
        assert bundle.typology_tail_events is not None
        assert bundle.typology_tail_events.family_id == cfg.family_id

        # Non-starvation: verify healthy root-to-leaf rule count across every preset
        leaf_rule_counts: list[int] = []
        for lid in bundle.phylogeny.leaf_ids:
            path_r = 0
            cur = lid
            while True:
                inc = bundle.phylogeny.incoming_edge(cur)
                if inc is None:
                    break
                path_r += len(bundle.executable_rules_by_branch.get(inc.branch_id, ()))
                cur = inc.parent_id
            leaf_rule_counts.append(path_r)
        mean_rpl = sum(leaf_rule_counts) / float(len(leaf_rule_counts))
        total_rules_per_leaf.append(mean_rpl)
        assert mean_rpl >= 2.0, f"{preset.value} starved rules-per-leaf: {mean_rpl:.2f} ({leaf_rule_counts})"

        # Export standard + blind-leaf bundles and verify truth/typology_tail_events.json + 0 errors/0 warnings
        for blind in (False, True):
            tag = "blind" if blind else "std"
            exp = export_simulation_bundle(
                bundle,
                tmp_path / f"{tag}_{preset.value}",
                blind_leaf_bundle=blind,
                export_paradigms=cfg.morphology.export_paradigms,
                export_schemas=False,
                emit_workbench_payload=False,
            )
            assert exp.validation_report.ok, f"{preset.value}/{tag} errors: {exp.validation_report.errors}"
            rep = validate_bundle(exp.bundle_root, strict_dir_name=True, require_truth=True)
            assert rep.ok, f"{preset.value}/{tag} validate_bundle errors: {rep.errors}"
            assert not rep.warnings, f"{preset.value}/{tag} validate_bundle warnings: {rep.warnings}"
            tail_path = exp.bundle_root / "truth" / "typology_tail_events.json"
            assert tail_path.is_file(), f"Missing {tail_path}"
            parsed_tail = TypologyTailEventsTruthFile.model_validate_json(
                tail_path.read_text(encoding="utf-8")
            )
            assert parsed_tail.family_id == cfg.family_id
            assert len(parsed_tail.branch_diagnostics) == len(bundle.phylogeny.edges)

    assert (sum(total_rules_per_leaf) / len(total_rules_per_leaf)) >= 4.0
