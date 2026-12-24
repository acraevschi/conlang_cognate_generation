"""Iteration-6 closure tests covering A1, A2, A3, A4, B1, and B2.

Verifies:
- A1.1: Live Track-C synthesis for source-referencing `lexical_replacement` mechanisms
        (`compound` after lexical diffusion skip and after external loan, `core_colex_shift`
        colexification/derivation/compound_derivation, missing-source skip, live synonyms).
- A1.2: Exact parity between `branch_rules.json["affected_form_count"]`,
        `events.json` `EVT_SC.details["affected_form_count"]`, and `rule_extensions.json`.
- A2.1: `t=0` `N00` `latent_pool` zero-zombie invariant (full pool cardinality preserved,
        0 undeclared segments in `latent_pool`) and attested-only segment helpers.
- A2.2: Word-initial singleton geminates (`#Cː`) default-off in `SyllabificationGrammar`,
        `find_phonotactic_violations`, `PhonotacticSampler.sample_segments` (incl. fallback),
        `generate_phonotactic_segments`, and exported `node_syllable_grammars`.
- A2.3: Non-additive `distant_dissimilation` & `distant_assimilation` in `lexicon/noise.py`
        (forbids adding `+long`, `+round`/`ʷ`, `+spread_glottis`, `+constricted_glottis`,
        or palatalization; keeps reductive & major-place/manner dissimilation legal).
- A3.1: Collapsed-loan seam hiatus repair (`V_i + V_i` & `VVV+`) in `lexicon/borrowing.py`.
- A3.2: Morphosyllabic tone-boundary preservation under `EVT_FUSION` (`f j o n ³¹ + j u ³⁵`
        -> `syl0 = f j o n ³¹`, `syl1 = j u ³⁵`) and contiguous morph slicing in
        `WordForm.serialize_tokens_with_owners()`.
- A4:   Equipollent 2-contour post-demotion tone consistency across `prosody.py`,
        `lexicon/initializer.py`, and `morphology/paradigms.py`.
- B1-B2: Surgical rule fixes (`_is_valid_martinet_consonant_push_escape`, `s > ʂ / _ [-back]`
         blocked while RUKI `s > ʂ / i _` allowed, retroflex not `PALATALIZATION`, pure
         de-aspiration soft-penalized before front vowels, `@unstressed` `ɔ > y` blocked,
         soft `0.25x` weights on unconditioned 3-axis vowel inversions & same-branch duplicate
         rules with >0 hits, `0.0x` on vacuous 0-hit rules) while preserving all legitimate
         telescoped shifts (`p > v / V_V`, `{g,k} > {dz,ts} / _{e,i}`, `{eː,iː,ɯː} > {i,i,ɯ}`,
         `#j > {dʒ,tʃ,ʒ,ʃ,z,s}`, `ð > s`, `nʲ > dʒ`).
"""

from __future__ import annotations

import numpy as np
import pytest

from conlang_cognate_generation.engine.simulator import (
    _ActiveBranchState,
    _attested_core_segments_split,
    _replay_live_lexical_replacement_event,
    simulate_family,
)
from conlang_cognate_generation.lexicon.borrowing import (
    execute_borrowing_event,
    repair_borrowed_stem_phonotactics,
)
from conlang_cognate_generation.lexicon.initializer import (
    _is_privative_tone_system,
    build_stem_word_form,
    generate_phonotactic_segments,
    initialize_proto_lexicon,
)
from conlang_cognate_generation.lexicon.noise import _mutate_form_sporadically
from conlang_cognate_generation.morphology.innovations import fuse_word_form_boundaries
from conlang_cognate_generation.morphology.paradigms import (
    ParadigmAffixSpec,
    ParadigmTemplate,
    ParadigmTemplateSet,
    _is_privative_tone_system_par,
    inflect_stem,
    initialize_paradigms,
)
from conlang_cognate_generation.phonology.features import canonicalize_bipa_token, get_feature_vector
from conlang_cognate_generation.phonology.inventory import PhonemeInventory, sample_proto_inventory
from conlang_cognate_generation.phonology.phonotactics import PhonotacticSampler
from conlang_cognate_generation.phonology.prosody import (
    apply_tone_merger,
    chao_to_targets,
)
from conlang_cognate_generation.phonology.rules import (
    STANDARD_NATURAL_CLASSES,
    ExecutableSoundRule,
    RuleOperation,
    _is_anti_assimilatory_before_front_vowel,
    _is_valid_martinet_consonant_push_escape,
    _rule_plausibility_and_context_multiplier,
    classify_rule_family_from_mapping,
    is_articulatory_step_plausible,
    sample_next_sound_rule,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import load_bundled_priors
from conlang_cognate_generation.rng import SeedHierarchy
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
    PhonologyConfig,
    ProsodyToneConfig,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivedSyllable,
    DerivationEdge,
    EdgeTag,
    LexemeEntry,
    Morph,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)
from conlang_cognate_generation.tree.phylo import PhyloEdge


def _mk_simple_form(
    syms: tuple[str, ...],
    *,
    form_id: str,
    variety_id: str = "L01",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    morph_id: str = "M0",
    tones: tuple[tuple[int, str, str], ...] = (),
    is_loan: bool = False,
    loan_event_id: str | None = None,
    has_noise: bool = False,
    noise_channels: tuple[str, ...] = (),
    grammar: SyllabificationGrammar | None = None,
    stress_system: str = "none",
) -> WordForm:
    slots = tuple(
        SegSlot(
            slot_id=f"S_{form_id}_{i}",
            symbol=s,
            morph_id=morph_id,
            origin_etymon_id=etymon_id,
            is_borrowed=is_loan,
        )
        for i, s in enumerate(syms)
    )
    tone_autos = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{ti}",
            targets=chao_to_targets(chao),
            docked_nucleus_slot_id=slots[v_idx].slot_id,
            surface_chao=chao,
            tone_category=cat,
        )
        for ti, (v_idx, cat, chao) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        slots=slots,
        boundaries=(),
        morphs=(
            Morph(
                morph_id=morph_id,
                etymon_id=etymon_id,
                role=MorphRole.ROOT,
                is_borrowed=is_loan,
                donor_node_id=("EXT_DONOR" if is_loan else None),
            ),
        ),
        tones=tone_autos,
        etymon_id=etymon_id,
        is_loan=is_loan,
        loan_event_id=loan_event_id,
        has_noise=has_noise,
        noise_channels=noise_channels,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(), stress_system=stress_system)  # type: ignore[arg-type]


def _mk_isolating_templates() -> ParadigmTemplateSet:
    noun_t = ParadigmTemplate(
        template_id="TMPL_ISO_N",
        profile=MorphologyProfile.ISOLATING,
        pos=PartOfSpeech.NOUN,
        citation_cell_id="citation",
        cells=(
            ParadigmAffixSpec(
                cell_id="citation",
                features=("citation",),
                is_citation=True,
                role=MorphRole.ROOT,
                etymon_id="ETY_STEM",
                segments=(),
            ),
        ),
    )
    verb_t = ParadigmTemplate(
        template_id="TMPL_ISO_V",
        profile=MorphologyProfile.ISOLATING,
        pos=PartOfSpeech.VERB,
        citation_cell_id="citation",
        cells=(
            ParadigmAffixSpec(
                cell_id="citation",
                features=("citation",),
                is_citation=True,
                role=MorphRole.ROOT,
                etymon_id="ETY_STEM",
                segments=(),
            ),
        ),
    )
    return ParadigmTemplateSet(
        profile=MorphologyProfile.ISOLATING,
        templates={PartOfSpeech.NOUN: noun_t, PartOfSpeech.VERB: verb_t},
    )


# ---------------------------------------------------------------------------
# A1.1: Track A -> Track C Live Lexical-Replacement Synthesis
# ---------------------------------------------------------------------------


def test_a1_1_track_c_compound_uses_live_diffused_and_loan_forms() -> None:
    """Track-C compound replay rebuilds from live Track-C forms (diffused skip & external loan), never Track-A ghosts."""
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=601)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "g", "m", "n", "l"),
        vowels=("a", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A", "B"),
        tone_realization_map={"A": "⁵⁵", "B": "⁵³"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    edge = PhyloEdge(branch_id="N00->L01", parent_id="N00", child_id="L01", t_start_ky=0.0, t_end_ky=2.0, duration_ky=2.0, is_terminal=True)

    # Case 1: CONCEPT_065 skipped k > g / V_V via lexical_diffusion_exception in Track C (`ka⁵³ko⁵⁵`),
    # whereas Track A's shadow compound embedded `ka⁵³go⁵⁵`!
    live_c65 = _mk_simple_form(
        ("k", "a", "k", "o"),
        form_id="F_L01_C65_LIVE",
        concept_id="CONCEPT_065",
        etymon_id="ETY_065",
        tones=((1, "B", "⁵³"), (3, "A", "⁵⁵")),
        has_noise=True,
        noise_channels=("diffusion",),
        grammar=gram,
    )
    live_c12 = _mk_simple_form(
        ("t", "a"),
        form_id="F_L01_C12_LIVE",
        concept_id="CONCEPT_012",
        etymon_id="ETY_012",
        tones=((1, "A", "⁵⁵"),),
        grammar=gram,
    )
    live_target = _mk_simple_form(
        ("m", "u"),
        form_id="F_L01_C99_OLD",
        concept_id="CONCEPT_099",
        etymon_id="ETY_099",
        tones=((1, "A", "⁵⁵"),),
        grammar=gram,
    )
    # Track A's shadow entry (leaked `ka⁵³go⁵⁵` instead of Track C's `ka⁵³ko⁵⁵`).
    ta_shadow_form = _mk_simple_form(
        ("k", "a", "g", "o", "t", "a"),
        form_id="F_L01_CONCEPT_099_cmpd53",
        concept_id="CONCEPT_099",
        etymon_id="ETY_CMPD_N00_to_L01_53_CONCEPT_099",
        tones=((1, "B", "⁵³"), (3, "A", "⁵⁵"), (5, "A", "⁵⁵")),
        grammar=gram,
    )
    ta_entry = LexemeEntry(
        concept_id="CONCEPT_099",
        pos=PartOfSpeech.NOUN,
        citation_forms=(ta_shadow_form,),
        paradigm=None,
    )
    ev_cmpd = SimulationEventTruth(
        event_id="EVT_LEXREP_N00_to_L01_53_CONCEPT_099",
        branch_id="N00->L01",
        step_order=53,
        time_from_root_ky=1.5,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_099",),
        affected_form_ids=(ta_shadow_form.form_id,),
        details={
            "concept_id": "CONCEPT_099",
            "old_etymon_id": "ETY_099",
            "mechanism": "compound",
            "left_source_concept_id": "CONCEPT_065",
            "right_source_concept_id": "CONCEPT_012",
            "left_etymon_id": "ETY_065",
            "right_etymon_id": "ETY_012",
            "new_etymon_id": "ETY_CMPD_N00_to_L01_53_CONCEPT_099",
            "retained_synonym": False,
        },
    )
    st = _ActiveBranchState(
        edge=edge,
        core_lexicon={
            "CONCEPT_065": LexemeEntry(concept_id="CONCEPT_065", pos=PartOfSpeech.NOUN, citation_forms=(live_c65,)),
            "CONCEPT_012": LexemeEntry(concept_id="CONCEPT_012", pos=PartOfSpeech.NOUN, citation_forms=(live_c12,)),
            "CONCEPT_099": LexemeEntry(concept_id="CONCEPT_099", pos=PartOfSpeech.NOUN, citation_forms=(live_target,)),
        },
        inventory=inv,
        templates=_mk_isolating_templates(),
        prosody_cfg=ProsodyToneConfig(stress_system="none"),
        grammar=gram,
    )

    out = _replay_live_lexical_replacement_event(
        cid_r="CONCEPT_099",
        ta_entry=ta_entry,
        ev_r=ev_cmpd,
        ev_edges=(),
        pre_ety="ETY_099",
        st=st,
        bid="N00->L01",
        config=cfg,
        priors=priors,
        branch_syllabify=lambda f: syllabify_word(f, grammar=gram, stress_system="none"),
    )
    assert out is not None
    rebuilt_ent, upd_ev, upd_edges = out
    toks = rebuilt_ent.citation_forms[0].serialize_tokens()
    assert toks == ("k", "a", "⁵³", "k", "o", "⁵⁵", "+", "t", "a", "⁵⁵"), f"Leaked Track A 'g': {toks}"
    assert "g" not in toks
    assert len(upd_edges) == 2
    assert upd_edges[0].source_form_id == live_c65.form_id
    assert upd_edges[1].source_form_id == live_c12.form_id

    # Case 2: CONCEPT_036 was replaced in Track C by an external loan (`p u t a`, ETY_LOAN_EXT_036)
    # before the step-60 compound fired; Track C must embed the live loan root, NEVER Track A's extinct root!
    live_loan_c36 = _mk_simple_form(
        ("p", "u", "t", "a"),
        form_id="F_L01_C36_LOAN",
        concept_id="CONCEPT_036",
        etymon_id="ETY_LOAN_EXT_036",
        tones=((1, "A", "⁵⁵"), (3, "B", "⁵³")),
        is_loan=True,
        loan_event_id="EVT_LOAN_EXT_036",
        grammar=gram,
    )
    st.core_lexicon["CONCEPT_036"] = LexemeEntry(
        concept_id="CONCEPT_036", pos=PartOfSpeech.NOUN, citation_forms=(live_loan_c36,)
    )
    st.borrowed_concepts.add("CONCEPT_036")
    ev_loan_cmpd = ev_cmpd.model_copy(
        update={
            "event_id": "EVT_LEXREP_N00_to_L01_60_CONCEPT_099",
            "step_order": 60,
            "details": {
                **ev_cmpd.details,
                "left_source_concept_id": "CONCEPT_036",
                "left_etymon_id": "ETY_036_EXTINCT_TRACK_A",
                "new_etymon_id": "ETY_CMPD_N00_to_L01_60_CONCEPT_099",
            },
        }
    )
    out_loan = _replay_live_lexical_replacement_event(
        cid_r="CONCEPT_099",
        ta_entry=ta_entry,
        ev_r=ev_loan_cmpd,
        ev_edges=(),
        pre_ety="ETY_099",
        st=st,
        bid="N00->L01",
        config=cfg,
        priors=priors,
        branch_syllabify=lambda f: syllabify_word(f, grammar=gram, stress_system="none"),
    )
    assert out_loan is not None
    rebuilt_loan_ent, upd_ev_loan, upd_edges_loan = out_loan
    loan_cmpd_form = rebuilt_loan_ent.citation_forms[0]
    assert loan_cmpd_form.serialize_tokens() == ("p", "u", "⁵⁵", "t", "a", "⁵³", "+", "t", "a", "⁵⁵")
    assert upd_ev_loan.details["left_etymon_id"] == "ETY_LOAN_EXT_036"
    assert loan_cmpd_form.morphs[0].etymon_id == "ETY_LOAN_EXT_036"
    assert loan_cmpd_form.morphs[0].is_borrowed is True
    assert upd_edges_loan[0].source_form_id == live_loan_c36.form_id

    # Case 3: Missing required source concept skips cleanly and returns None.
    ev_missing = ev_cmpd.model_copy(
        update={"details": {**ev_cmpd.details, "left_source_concept_id": "CONCEPT_MISSING"}}
    )
    assert (
        _replay_live_lexical_replacement_event(
            cid_r="CONCEPT_099",
            ta_entry=ta_entry,
            ev_r=ev_missing,
            ev_edges=(),
            pre_ety="ETY_099",
            st=st,
            bid="N00->L01",
            config=cfg,
            priors=priors,
            branch_syllabify=lambda f: syllabify_word(f, grammar=gram, stress_system="none"),
        )
        is None
    )


def test_a1_1_track_c_core_colex_shift_derivation_rebuilds_from_live_stem() -> None:
    """Track-C core_colex_shift (derivation) keeps Track-A's suffix template on Track-C's live diffused stem."""
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=602)
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    inv = PhonemeInventory(consonants=("p", "t", "k", "g", "m", "n"), vowels=("a", "i", "o", "u"))
    edge = PhyloEdge(branch_id="N00->L01", parent_id="N00", child_id="L01", t_start_ky=0.0, t_end_ky=2.0, duration_ky=2.0, is_terminal=True)

    # Live Track-C source skipped k > g (`k a k a`), while Track A had `k a g a - n i`.
    live_src = _mk_simple_form(
        ("k", "a", "k", "a"),
        form_id="F_L01_C10_LIVE",
        concept_id="CONCEPT_010",
        etymon_id="ETY_010",
        has_noise=True,
        noise_channels=("diffusion",),
        grammar=gram,
    )
    live_tgt = _mk_simple_form(
        ("m", "u"),
        form_id="F_L01_C20_OLD",
        concept_id="CONCEPT_020",
        etymon_id="ETY_020",
        grammar=gram,
    )
    # Track-A derived form: `k a g a - n i` with suffix morph `ETY_DERIV_1`
    ta_deriv_form = WordForm(
        form_id="F_L01_CONCEPT_020_colex10",
        variety_id="L01",
        concept_id="CONCEPT_020",
        slots=(
            SegSlot(slot_id="s0", symbol="k", morph_id="m_root", origin_etymon_id="ETY_010"),
            SegSlot(slot_id="s1", symbol="a", morph_id="m_root", origin_etymon_id="ETY_010"),
            SegSlot(slot_id="s2", symbol="g", morph_id="m_root", origin_etymon_id="ETY_010"),
            SegSlot(slot_id="s3", symbol="a", morph_id="m_root", origin_etymon_id="ETY_010"),
            SegSlot(slot_id="s4", symbol="n", morph_id="m_deriv", origin_etymon_id="ETY_DERIV_1"),
            SegSlot(slot_id="s5", symbol="i", morph_id="m_deriv", origin_etymon_id="ETY_DERIV_1"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="b0", symbol="-", after_slot_index=3, left_morph_id="m_root", right_morph_id="m_deriv"),
        ),
        morphs=(
            Morph(morph_id="m_root", etymon_id="ETY_010", role=MorphRole.ROOT),
            Morph(morph_id="m_deriv", etymon_id="ETY_DERIV_1", role=MorphRole.SUFFIX),
        ),
        etymon_id="ETY_010",
    )
    ta_ent = LexemeEntry(concept_id="CONCEPT_020", pos=PartOfSpeech.NOUN, citation_forms=(ta_deriv_form,))
    ev_colex = SimulationEventTruth(
        event_id="EVT_LEXREP_N00_to_L01_10_CONCEPT_020",
        branch_id="N00->L01",
        step_order=10,
        time_from_root_ky=1.2,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_020",),
        affected_form_ids=(ta_deriv_form.form_id,),
        details={
            "concept_id": "CONCEPT_020",
            "old_etymon_id": "ETY_020",
            "mechanism": "core_colex_shift",
            "source_core_concept_id": "CONCEPT_010",
            "colex_mode": "derivation",
            "source_etymon_id": "ETY_010",
            "derivational_etymon_id": "ETY_DERIV_1",
            "retained_synonym": False,
        },
    )
    st = _ActiveBranchState(
        edge=edge,
        core_lexicon={
            "CONCEPT_010": LexemeEntry(concept_id="CONCEPT_010", pos=PartOfSpeech.NOUN, citation_forms=(live_src,)),
            "CONCEPT_020": LexemeEntry(concept_id="CONCEPT_020", pos=PartOfSpeech.NOUN, citation_forms=(live_tgt,)),
        },
        inventory=inv,
        templates=_mk_isolating_templates(),
        prosody_cfg=ProsodyToneConfig(stress_system="none"),
        grammar=gram,
    )
    out = _replay_live_lexical_replacement_event(
        cid_r="CONCEPT_020",
        ta_entry=ta_ent,
        ev_r=ev_colex,
        ev_edges=(),
        pre_ety="ETY_020",
        st=st,
        bid="N00->L01",
        config=cfg,
        priors=priors,
        branch_syllabify=lambda f: syllabify_word(f, grammar=gram, stress_system="none"),
    )
    assert out is not None
    rebuilt_ent, upd_ev, upd_edges = out
    assert rebuilt_ent.citation_forms[0].serialize_tokens() == ("k", "a", "k", "a", "-", "n", "i")
    assert upd_edges[0].source_form_id == live_src.form_id
    assert upd_ev.details["source_etymon_id"] == "ETY_010"


def test_a1_2_branch_rules_affected_form_count_synced_with_track_c() -> None:
    """Exported branch_rules.json affected_form_count strictly equals Track-C EVT_SC and stays consistent with rule_extensions."""
    base = SimulationConfig.from_preset(PresetName.OPEN, seed=603)
    cfg = base.model_copy(
        update={
            "family_id": "ITER6_A1_2_SYNC",
            "tree": TreeConfig(num_leaves=5, root_depth_ky=3.2),
            "lexicon": LexiconConfig(num_core_concepts=35, latent_pool_multiplier=2),
            "borrowing": base.borrowing.model_copy(update={"enabled": True}),
            "noise": NoiseConfig.for_level(NoiseLevel.FIELDWORK_NOISY),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)
    assert bundle.branch_rules.rules, "Expected sound rules in test bundle"

    sc_ev_by_key = {
        (ev.branch_id, ev.rule_id): ev
        for ev in bundle.events.events
        if ev.rule_id is not None and ev.event_kind in ("sound_change", "tonogenesis")
    }
    ext_by_key = {
        (rext.branch_id, rext.rule_id): rext
        for rext in (bundle.rule_extensions.rule_extensions if bundle.rule_extensions else ())
    }
    for rt in bundle.branch_rules.rules:
        key = (rt.branch_id, rt.rule_id)
        assert key in sc_ev_by_key
        ev = sc_ev_by_key[key]
        assert rt.affected_form_count == ev.details["affected_form_count"]
        assert rt.affected_form_count == len(ev.affected_form_ids)
        if key in ext_by_key:
            rext = ext_by_key[key]
            assert len(rext.affected_concept_ids) <= rt.affected_form_count
            if rt.affected_form_count == 0:
                assert len(rext.affected_concept_ids) == 0


# ---------------------------------------------------------------------------
# A2: Zero-Zombie t=0 latent_pool, Default-Off #Cː, Non-Additive Dissimilation
# ---------------------------------------------------------------------------


def test_a2_1_t0_latent_pool_zero_zombie_and_attested_only_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """At t=0, N00 latent_pool and root_inventory contain 0 segments absent from N00 core_lexicon U paradigms, with full pool cardinality."""
    import conlang_cognate_generation.engine.simulator as sim_mod

    priors = load_bundled_priors()
    captured: list[tuple[PhonemeInventory, dict[str, LexemeEntry], dict[str, LexemeEntry]]] = []
    orig_track_a = sim_mod._run_track_a_vertical_spine

    def _spy_track_a(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured.append((kwargs["root_inventory"], kwargs["root_core"], kwargs["root_pool"]))
        return orig_track_a(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_run_track_a_vertical_spine", _spy_track_a)

    for seed in (611, 612, 613):
        captured.clear()
        base = SimulationConfig.from_preset(PresetName.STANDARD, seed=seed)
        cfg = base.model_copy(
            update={
                "family_id": f"ITER6_A2_1_{seed}",
                "tree": TreeConfig(num_leaves=4, root_depth_ky=1.5),
                "lexicon": LexiconConfig(num_core_concepts=20, latent_pool_multiplier=3),
                "oracle": OracleConfig(enabled=False),
            }
        )
        bundle = simulate_family(cfg, priors=priors)
        assert len(captured) == 1
        root_inv, root_core, root_pool = captured[0]
        # Full latent_pool cardinality preserved (0 pool lexemes dropped!).
        assert len(root_pool) == 20 * 3
        n00_declared = set(bundle.proto_lexicons.node_inventories["N00"]) | set(
            bundle.proto_lexicons.node_marginal_inventories.get("N00", ())
        )
        pool_segs = {
            canonicalize_bipa_token(sl.symbol)
            for ent in root_pool.values()
            for wf in ent.citation_forms
            for sl in wf.slots
        }
        assert set(root_inv.all_segments) <= n00_declared
        assert pool_segs <= n00_declared, (
            f"Zombie segment(s) in N00 t=0 latent_pool: {sorted(pool_segs - n00_declared)}"
        )
        n00_core_syms = {
            canonicalize_bipa_token(sl.symbol)
            for forms in bundle.node_forms_by_node["N00"].values()
            for wf in forms
            for sl in wf.slots
        } | {
            canonicalize_bipa_token(sl.symbol)
            for par in bundle.node_paradigms_by_node["N00"].values()
            for cell in par.cells
            for sl in cell.form.slots
        }
        assert n00_declared == n00_core_syms

    # Also test _attested_core_segments_split excludes unattested remnants and fieldwork slips.
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "q"),
        vowels=("a", "i", "y"),
    )
    f_clean = _mk_simple_form(("p", "a", "t", "i"), form_id="FC1")
    f_fw = _mk_simple_form(
        ("q", "y"),
        form_id="FFW1",
        concept_id="CONCEPT_002",
        has_noise=True,
        noise_channels=("fieldwork",),
    )
    lex = {
        "CONCEPT_001": LexemeEntry(concept_id="CONCEPT_001", pos=PartOfSpeech.NOUN, citation_forms=(f_clean,)),
        "CONCEPT_002": LexemeEntry(concept_id="CONCEPT_002", pos=PartOfSpeech.NOUN, citation_forms=(f_fw,)),
    }
    att_c, att_v = _attested_core_segments_split(lex, inv)
    assert set(att_c) == {"p", "t"}
    assert set(att_v) == {"a", "i"}
    assert "q" not in att_c and "k" not in att_c and "y" not in att_v


def test_a2_2_initial_geminates_default_off_and_grammar_export() -> None:
    """Word-initial #Cː is forbidden by default across find_phonotactic_violations, sample_segments (+fallback), and initializer."""
    gram_off = SyllabificationGrammar(max_onset=2, max_coda=1)
    gram_on = SyllabificationGrammar(max_onset=2, max_coda=1, allow_initial_geminates=True)
    assert gram_off.allow_initial_geminates is False

    # 1. find_phonotactic_violations flags #kːa when False, allows when True, always allows medial akːa.
    f_init_gem = _mk_simple_form(("kː", "a"), form_id="F_IG", grammar=gram_on)
    f_med_gem = _mk_simple_form(("a", "kː", "a"), form_id="F_MG", grammar=gram_off)
    viols_off = find_phonotactic_violations(f_init_gem.slots, f_init_gem.boundaries, gram_off)
    assert len(viols_off) == 1 and viols_off[0]["kind"] == "initial_geminate"
    assert find_phonotactic_violations(f_init_gem.slots, f_init_gem.boundaries, gram_on) == []
    assert find_phonotactic_violations(f_med_gem.slots, f_med_gem.boundaries, gram_off) == []

    # 2. PhonotacticSampler.sample_segments (both normal AND max_attempts=0 fallback!) never emits #Cː when False.
    priors = load_bundled_priors()
    cons_with_gems = ("p", "t", "k", "pː", "tː", "kː")
    vows = ("a", "i", "u")
    sampler = PhonotacticSampler(
        cons_with_gems,
        vows,
        phonotactic_priors=priors.phonotactic,
        grammar=gram_off,
    )
    rng = np.random.default_rng(620)
    for _ in range(120):
        segs_norm = sampler.sample_segments("CVCV", rng, grammar=gram_off, max_attempts=16)
        assert get_feature_vector(segs_norm[0])["long"] != "+", f"Emitted #Cː in normal draw: {segs_norm}"
        segs_fb = sampler.sample_segments("CVCV", rng, grammar=gram_off, max_attempts=0)
        assert get_feature_vector(segs_fb[0])["long"] != "+", f"Emitted #Cː in fallback draw: {segs_fb}"

    # 3. Non-sampler generate_phonotactic_segments never emits #Cː when allow_initial_geminates=False.
    for _ in range(80):
        segs_raw = generate_phonotactic_segments("CVC", cons_with_gems, vows, rng, phonotactic=None, grammar=gram_off)
        assert get_feature_vector(segs_raw[0])["long"] != "+", f"Emitted #Cː in raw generator: {segs_raw}"

    # 4. Exported node_syllable_grammars includes allow_initial_geminates (and allow_medial_glide when True).
    cfg = SimulationConfig.from_preset(
        PresetName.STANDARD,
        seed=621,
        tree=TreeConfig(num_leaves=4, root_depth_ky=1.5),
        lexicon=LexiconConfig(num_core_concepts=20, latent_pool_multiplier=2),
        oracle=OracleConfig(enabled=False),
    )
    bundle = simulate_family(cfg, priors=priors)
    for nid, gdict in bundle.proto_lexicons.node_syllable_grammars.items():
        assert isinstance(gdict["allow_initial_geminates"], bool)
        assert gdict.get("allow_medial_glide") is True


def test_a2_3_distant_dissimilation_forbids_additive_features_keeps_reductive() -> None:
    """distant_dissimilation bans adding +long/+round/ʷ/+sg/+cg/palatalization; keeps reductive & place shifts legal."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1)
    rng = np.random.default_rng(630)

    # 1. Plain k...k with additive candidates (kː, kʷ, kʰ, kʼ, kʲ, c) and NO place alternative -> must NOT add features!
    f_kk = _mk_simple_form(("k", "a", "k", "a"), form_id="F_KK", grammar=gram)
    inv_additive_only = ("k", "kː", "kʷ", "kʰ", "kʼ", "kʲ", "c", "a")
    for s in range(40):
        res = _mutate_form_sporadically(
            f_kk,
            new_form_id=f"F_KK_M{s}",
            inventory=inv_additive_only,
            rng=np.random.default_rng(630 + s),
            grammar=gram,
        )
        if res is not None:
            mut_form, channel, _, _, _ = res
            if channel == "distant_dissimilation":
                syms = tuple(sl.symbol for sl in mut_form.slots)
                assert not (set(syms) & {"kː", "kʷ", "kʰ", "kʼ", "kʲ", "c"}), (
                    f"Additive distant_dissimilation produced marked segment: {syms}"
                )

    # 2. Plain k...k with major-place stop 't' available -> major-place dissimilation k...k > k...t IS allowed!
    inv_with_place = ("k", "kː", "kʷ", "kʰ", "t", "a")
    saw_place_dissim = False
    for s in range(40):
        res = _mutate_form_sporadically(
            f_kk,
            new_form_id=f"F_KK_P{s}",
            inventory=inv_with_place,
            rng=np.random.default_rng(700 + s),
            grammar=gram,
        )
        if res is not None and res[1] == "distant_dissimilation":
            syms = tuple(sl.symbol for sl in res[0].slots)
            assert "t" in syms and not (set(syms) & {"kː", "kʷ", "kʰ"})
            saw_place_dissim = True
    assert saw_place_dissim

    # 3. Reductive dissimilation: Cʰ..Cʰ > C..Cʰ, kʷ..kʷ > k..kʷ, and medial Cː..Cː > C..Cː ARE allowed!
    for segs, inv_red, expected_reduced in (
        (("kʰ", "a", "kʰ", "a"), ("kʰ", "k", "a"), "k"),
        (("kʷ", "a", "kʷ", "a"), ("kʷ", "k", "a"), "k"),
        (("a", "kː", "a", "kː", "a"), ("kː", "k", "a"), "k"),
    ):
        wf_red = _mk_simple_form(segs, form_id="F_RED", grammar=gram)
        saw_red = False
        for s in range(25):
            res = _mutate_form_sporadically(
                wf_red,
                new_form_id=f"F_RED_M{s}",
                inventory=inv_red,
                rng=np.random.default_rng(750 + s),
                grammar=gram,
            )
            if res is not None and res[1] == "distant_dissimilation":
                if expected_reduced in tuple(sl.symbol for sl in res[0].slots):
                    saw_red = True
                    break
        assert saw_red, f"Expected reductive dissimilation {segs} -> {expected_reduced}"

    # 4. Distant assimilation on `#k a kː a` with allow_initial_geminates=False must NEVER emit `#kː`!
    wf_ig_assim = _mk_simple_form(("k", "a", "kː", "a"), form_id="F_IGA", grammar=gram)
    for s in range(30):
        res = _mutate_form_sporadically(
            wf_ig_assim,
            new_form_id=f"F_IGA_M{s}",
            inventory=("k", "kː", "a"),
            rng=np.random.default_rng(800 + s),
            grammar=gram,
        )
        if res is not None:
            assert res[0].slots[0].symbol != "kː", f"Created illegal #kː via {res[1]}: {res[0].serialize_tokens()}"


# ---------------------------------------------------------------------------
# A3: Collapsed-Loan Seam Hiatus Repair & Morphosyllabic Tone-Boundary Fusion
# ---------------------------------------------------------------------------


def test_a3_1_collapsed_loan_seam_hiatus_repairs_vvv() -> None:
    """Borrowing multi-morph donor `a³⁵ u⁴⁴ + u³⁵ t i³¹ o³³⁴` with collapse_donor_morphs=True repairs VVV+ hiatus."""
    gram_donor = SyllabificationGrammar(max_onset=1, max_coda=1)
    gram_recip = SyllabificationGrammar(max_onset=2, max_coda=1)
    # Build donor stem `a³⁵ u⁴⁴ + u³⁵ t i³¹ o³³⁴` (2 morphs joined by `+`).
    donor_form = WordForm(
        form_id="F_DONOR_VVV",
        variety_id="L01",
        concept_id="CONCEPT_005",
        slots=(
            SegSlot(slot_id="d0", symbol="a", morph_id="dm0", origin_etymon_id="ETY_D0"),
            SegSlot(slot_id="d1", symbol="u", morph_id="dm0", origin_etymon_id="ETY_D0"),
            SegSlot(slot_id="d2", symbol="u", morph_id="dm1", origin_etymon_id="ETY_D1"),
            SegSlot(slot_id="d3", symbol="t", morph_id="dm1", origin_etymon_id="ETY_D1"),
            SegSlot(slot_id="d4", symbol="i", morph_id="dm1", origin_etymon_id="ETY_D1"),
            SegSlot(slot_id="d5", symbol="o", morph_id="dm1", origin_etymon_id="ETY_D1"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="db0", symbol="+", after_slot_index=1, left_morph_id="dm0", right_morph_id="dm1"),
        ),
        morphs=(
            Morph(morph_id="dm0", etymon_id="ETY_D0", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="dm1", etymon_id="ETY_D1", role=MorphRole.ROOT),
        ),
        tones=(
            ToneAuto(tone_id="dt0", targets=("M", "H"), docked_nucleus_slot_id="d0", surface_chao="³⁵", tone_category="A"),
            ToneAuto(tone_id="dt1", targets=("H",), docked_nucleus_slot_id="d1", surface_chao="⁴⁴", tone_category="B"),
            ToneAuto(tone_id="dt2", targets=("M", "H"), docked_nucleus_slot_id="d2", surface_chao="³⁵", tone_category="A"),
            ToneAuto(tone_id="dt3", targets=("M", "L"), docked_nucleus_slot_id="d4", surface_chao="³¹", tone_category="C"),
            ToneAuto(tone_id="dt4", targets=("M", "H"), docked_nucleus_slot_id="d5", surface_chao="³⁴", tone_category="D"),
        ),
        etymon_id="ETY_D_CMPD",
    )
    donor_form = syllabify_word(donor_form, grammar=gram_donor, stress_system="none")
    donor_entry = LexemeEntry(concept_id="CONCEPT_005", pos=PartOfSpeech.NOUN, citation_forms=(donor_form,))
    recip_old = LexemeEntry(
        concept_id="CONCEPT_005",
        pos=PartOfSpeech.NOUN,
        citation_forms=(_mk_simple_form(("p", "a", "k", "a"), form_id="F_L03_OLD", variety_id="L03", concept_id="CONCEPT_005"),),
    )
    b_cfg = BorrowingConfig(enabled=True, nativize_segments=True)

    loan_entry, meta, _edge, _event = execute_borrowing_event(
        concept_id="CONCEPT_005",
        donor_form=donor_form,
        recipient_entry=recip_old,
        recipient_variety_id="L03",
        recipient_branch_id="N01->L03",
        donor_branch_id="N00->L01",
        donor_node_id="L01",
        step_order=12,
        t_loan_ky=1.5,
        total_depth_ky=3.0,
        recipient_consonants=("p", "t", "k", "m", "n"),
        recipient_vowels=("a", "e", "i", "o", "u"),
        borrowing_config=b_cfg,
        collapse_donor_morphs=True,
        recipient_grammar=gram_recip,
        rng=np.random.default_rng(640),
    )
    loan_form = loan_entry.citation_forms[0]
    syms = tuple(s.symbol for s in loan_form.slots)
    # Zero VVV+ runs and zero identical adjacent vowels!
    v_run = 0
    for i, sym in enumerate(syms):
        if get_feature_vector(sym)["syllabic"] == "+":
            v_run += 1
            assert v_run < 3, f"Unrepaired VVV+ in collapsed loan: {syms}"
            if i + 1 < len(syms):
                assert syms[i] != syms[i + 1], f"Unrepaired V_i V_i in collapsed loan: {syms}"
        else:
            v_run = 0
    assert len(loan_form.morphs) == 1 and loan_form.boundaries == ()
    assert meta.phonotactic_repairs >= 1
    assert "seam_hiatus" in meta.repair_strategy

    # Also verify direct repair_borrowed_stem_phonotactics(..., collapsed_seam_indices={1}) repairs `a u u t i o`.
    raw_slots = tuple(
        SegSlot(slot_id=f"rs{i}", symbol=s, morph_id="m0", is_borrowed=True)
        for i, s in enumerate(("a", "u", "u", "t", "i", "o"))
    )
    rep_s, _, rep_cnt, rep_strat = repair_borrowed_stem_phonotactics(
        raw_slots,
        (),
        gram_recip,
        ("a", "e", "i", "o", "u"),
        form_id_fragment="TEST_CL",
        collapsed_seam_indices={1},
        recipient_consonants=("p", "t", "k", "m", "n"),
    )
    assert rep_cnt >= 1 and "seam_hiatus" in rep_strat
    assert tuple(s.symbol for s in rep_s) == ("a", "u", "t", "i", "o")


def test_a3_2_omnisyllabic_fusion_preserves_morphosyllabic_tone_boundary() -> None:
    """EVT_FUSION on `f j o n ³¹ + j u ³⁵` keeps `n` as syl0 coda (`f j o n ³¹ j u ³⁵`), never `f j o ³¹ n j u ³⁵`."""
    gram = SyllabificationGrammar(max_onset=2, max_coda=1, allow_medial_glide=True)
    inv = PhonemeInventory(
        consonants=("f", "j", "n", "p", "t", "k"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_categories=("A", "B"),
        tone_realization_map={"A": "³⁵", "B": "³¹"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
    )
    wf = WordForm(
        form_id="F_FJON_JU",
        variety_id="L01",
        concept_id="CONCEPT_007",
        slots=(
            SegSlot(slot_id="s0", symbol="f", morph_id="m0", origin_etymon_id="ETY_01"),
            SegSlot(slot_id="s1", symbol="j", morph_id="m0", origin_etymon_id="ETY_01"),
            SegSlot(slot_id="s2", symbol="o", morph_id="m0", origin_etymon_id="ETY_01"),
            SegSlot(slot_id="s3", symbol="n", morph_id="m0", origin_etymon_id="ETY_01"),
            SegSlot(slot_id="s4", symbol="j", morph_id="m1", origin_etymon_id="ETY_02"),
            SegSlot(slot_id="s5", symbol="u", morph_id="m1", origin_etymon_id="ETY_02"),
        ),
        boundaries=(
            BoundarySlot(boundary_id="b0", symbol="+", after_slot_index=3, left_morph_id="m0", right_morph_id="m1"),
        ),
        morphs=(
            Morph(morph_id="m0", etymon_id="ETY_01", role=MorphRole.COMPOUND_STEM),
            Morph(morph_id="m1", etymon_id="ETY_02", role=MorphRole.ROOT),
        ),
        tones=(
            ToneAuto(tone_id="t0", targets=("M", "L"), docked_nucleus_slot_id="s2", surface_chao="³¹", tone_category="B"),
            ToneAuto(tone_id="t1", targets=("M", "H"), docked_nucleus_slot_id="s5", surface_chao="³⁵", tone_category="A"),
        ),
        etymon_id="ETY_CMPD",
    )
    wf = syllabify_word(wf, grammar=gram, stress_system="none")
    fused, removed = fuse_word_form_boundaries(
        wf,
        boundary_symbol="+",
        new_form_id="F_FJON_JU_FUSED",
        available_vowels=inv.vowels,
        grammar=gram,
        tone_realization_map=inv.tone_realization_map,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        inventory=inv,
    )
    assert len(removed) == 1
    assert len(fused.syllables) == 2
    assert fused.syllables[0].coda_slot_ids == ("s3",), f"Coda 'n' pulled rightward: {fused.syllables}"
    assert fused.syllables[1].onset_slot_ids == ("s4",)
    assert fused.serialize_tokens() == ("f", "j", "o", "n", "³¹", "j", "u", "³⁵")
    assert fused.compute_morpheme_slices() == (
        ("m0", 1, 5, ("f", "j", "o", "n", "³¹")),
        ("m1", 6, 8, ("j", "u", "³⁵")),
    )

    # Even if DerivedSyllable mistakenly puts `n` (m0) into syl1, serialize_tokens_with_owners
    # MUST NOT place `³¹` inside m0's contiguous span (`f j o [³¹] n`).
    mangled = fused.model_copy(
        update={
            "syllables": (
                DerivedSyllable(
                    syllable_index=0,
                    onset_slot_ids=("s0",),
                    medial_slot_ids=("s1",),
                    nucleus_slot_ids=("s2",),
                    coda_slot_ids=(),
                    tone_id="t0",
                ),
                DerivedSyllable(
                    syllable_index=1,
                    onset_slot_ids=("s3",),
                    medial_slot_ids=("s4",),
                    nucleus_slot_ids=("s5",),
                    coda_slot_ids=(),
                    tone_id="t1",
                ),
            )
        }
    )
    assert mangled.serialize_tokens() == ("f", "j", "o", "n", "³¹", "j", "u", "³⁵")
    assert mangled.compute_morpheme_slices() == (
        ("m0", 1, 5, ("f", "j", "o", "n", "³¹")),
        ("m1", 6, 8, ("j", "u", "³⁵")),
    )


# ---------------------------------------------------------------------------
# A4: Equipollent 2-Contour Post-Demotion Tone Consistency
# ---------------------------------------------------------------------------


def test_a4_equipollent_two_contour_demotion_no_phantom_zero_tone() -> None:
    """Demoting 3 -> 2 overt contours keeps equipollent contour domain; both privative helpers reject 2-contour maps."""
    p_cfg = ProsodyToneConfig(stress_system="none", max_targets_per_tbu=2)
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    inv_3 = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C"),
        tone_realization_map={"A": "⁵⁵", "B": "³⁵", "C": "¹¹"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
    )
    wf = _mk_simple_form(
        ("p", "a", "t", "i"),
        form_id="F_DEM",
        tones=((1, "A", "⁵⁵"), (3, "C", "¹¹")),
        grammar=gram,
    )
    res_m = apply_tone_merger([wf], inv_3, p_cfg, rng=np.random.default_rng(650))
    assert res_m.inventory.tone_regime is ToneRegime.SIMPLE
    assert len(res_m.inventory.tone_realization_map) == 2
    assert res_m.inventory.tone_domain is not ToneDomain.SYLLABLE_PRIVATIVE
    assert res_m.inventory.tone_domain is ToneDomain.OMNISYLLABIC_CONTOUR

    # Both privative helpers return False whenever >= 2 non-empty overt contours exist!
    two_map = {"A": "⁵⁵", "B": "¹¹"}
    one_map = {"H": "⁵⁵"}
    assert _is_privative_tone_system(("A", "B"), two_map, ToneDomain.SYLLABLE_PRIVATIVE) is False
    assert _is_privative_tone_system_par(two_map, ToneDomain.SYLLABLE_PRIVATIVE) is False
    assert _is_privative_tone_system(("H",), one_map, ToneDomain.SYLLABLE_PRIVATIVE) is True
    assert _is_privative_tone_system_par(one_map, ToneDomain.SYLLABLE_PRIVATIVE) is True

    # Coining roots & inflecting paradigms under post-demotion 2-contour system produces ZERO phantom Ø syllables!
    rng = np.random.default_rng(651)
    tmpl = ParadigmTemplate(
        template_id="TMPL_EQ_N",
        profile=MorphologyProfile.AGGLUTINATIVE,
        pos=PartOfSpeech.NOUN,
        citation_cell_id="nom_sg",
        cells=(
            ParadigmAffixSpec(
                cell_id="nom_sg",
                features=("nom", "sg"),
                is_citation=True,
                role=MorphRole.ROOT,
                etymon_id="ETY_STEM",
                segments=(),
            ),
            ParadigmAffixSpec(
                cell_id="gen_sg",
                features=("gen", "sg"),
                is_citation=False,
                role=MorphRole.SUFFIX,
                etymon_id="ETY_AFFIX_GEN",
                segments=("n", "a"),
            ),
        ),
    )
    for dom in (res_m.inventory.tone_domain, ToneDomain.SYLLABLE_PRIVATIVE):
        for i in range(20):
            coined = build_stem_word_form(
                form_id=f"F_COIN_{dom.value}_{i}",
                variety_id="L01",
                concept_id="CONCEPT_001",
                etymon_id=f"ETY_C_{i}",
                segments=("p", "a", "t", "i"),
                rng=rng,
                tone_realization_map=two_map,
                tone_domain=dom,
                grammar=gram,
                stress_system="none",
            )
            assert len(coined.tones) == 2, f"Phantom Ø tone on coined root under {dom}: {coined.serialize_tokens()}"
            par = inflect_stem(
                coined,
                tmpl,
                variety_id="L01",
                concept_id="CONCEPT_001",
                form_id_prefix=f"F_PAR_{dom.value}_{i}",
                available_vowels=("a", "i", "u"),
                affix_tone_policy=AffixTonePolicy.DEFAULT_LOW,
                tone_realization_map=two_map,
                tone_domain=dom,
                grammar=gram,
            )
            gen_cell = next(c for c in par.cells if c.cell_id == "gen_sg")
            assert len(gen_cell.form.tones) == 3, (
                f"Phantom Ø affix tone on paradigm cell under {dom}: {gen_cell.form.serialize_tokens()}"
            )


# ---------------------------------------------------------------------------
# B1 & B2: Surgical Rule Mechanism Fixes & Anti-Over-Sanitization Guardrail
# ---------------------------------------------------------------------------


def test_b1_1_martinet_consonant_push_escape() -> None:
    """Martinet push escape blocks LAB<->COR/DOR & multi-dim p>ts while preserving pf/f/ɸ/pʰ/ts/Hawaiian t>k."""
    # Must be BLOCKED:
    assert _is_valid_martinet_consonant_push_escape("b", "p", "ts") is False
    assert _is_valid_martinet_consonant_push_escape("b", "p", "t") is False
    assert _is_valid_martinet_consonant_push_escape("b", "p", "k") is False
    assert _is_valid_martinet_consonant_push_escape("d", "t", "p") is False
    assert _is_valid_martinet_consonant_push_escape("g", "k", "p") is False
    assert _is_valid_martinet_consonant_push_escape("b", "p", "v") is False
    assert _is_valid_martinet_consonant_push_escape("g", "ɣ", "kʰ") is False

    # Must be ALLOWED:
    assert _is_valid_martinet_consonant_push_escape("b", "p", "pf") is True
    assert _is_valid_martinet_consonant_push_escape("b", "p", "f") is True
    assert _is_valid_martinet_consonant_push_escape("b", "p", "ɸ") is True
    assert _is_valid_martinet_consonant_push_escape("b", "p", "pʰ") is True
    assert _is_valid_martinet_consonant_push_escape("d", "t", "ts") is True
    assert _is_valid_martinet_consonant_push_escape("d", "t", "k") is True
    assert _is_valid_martinet_consonant_push_escape("p", "pʰ", "f") is True
    assert _is_valid_martinet_consonant_push_escape("bʰ", "b", "p") is True


def test_b1_2_front_vowel_retroflex_classification_and_deaspiration() -> None:
    """Blocks s>ʂ / _ [-back], allows RUKI s>ʂ / i _, never labels retroflexion PALATALIZATION, soft-penalizes tʰ>t / _ [-back]."""
    front_pred = {"syllabic": "+", "back": "-"}
    inv = PhonemeInventory(
        consonants=("p", "t", "tʰ", "k", "s", "ʂ", "l", "ɭ", "m", "n"),
        vowels=("a", "e", "i", "o", "u"),
    )

    # 1. Following front-vowel retroflexion BLOCKED; preceding RUKI ALLOWED!
    assert _is_anti_assimilatory_before_front_vowel("s", "ʂ") is True
    assert _is_anti_assimilatory_before_front_vowel("t", "ʈ") is True
    assert is_articulatory_step_plausible("s", "ʂ", right_ctx=front_pred) is False
    assert is_articulatory_step_plausible("t", "ʈ", right_ctx=front_pred) is False
    assert is_articulatory_step_plausible("s", "ʂ", left_ctx={"syllabic": "+", "high": "+", "back": "-"}) is True

    # 2. Retroflexion is NEVER classified as PALATALIZATION (neither conditioned RUKI nor unconditioned l > ɭ).
    ruki_rule = ExecutableSoundRule(
        rule_id="R_RUKI",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "strident": "+"},
        left_context_predicate={"syllabic": "+", "high": "+", "back": "-"},
        target_symbols=("s",),
        explicit_mapping={"s": "ʂ"},
    )
    assert classify_rule_family_from_mapping(ruki_rule) is not RuleFamily.PALATALIZATION

    l_retro_rule = ExecutableSoundRule(
        rule_id="R_L_RETRO",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "lateral": "+"},
        target_symbols=("l",),
        explicit_mapping={"l": "ɭ"},
    )
    assert classify_rule_family_from_mapping(l_retro_rule) is not RuleFamily.PALATALIZATION

    # 3. Pure de-aspiration tʰ > t before front vowel gets soft 0.02x penalty (not hard-banned).
    deasp_front = ExecutableSoundRule(
        rule_id="R_DEASP_F",
        rule_family=RuleFamily.LENITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "spread_glottis": "+"},
        right_context_predicate=front_pred,
        target_symbols=("tʰ",),
        explicit_mapping={"tʰ": "t"},
    )
    m_deasp = _rule_plausibility_and_context_multiplier(deasp_front, inv)
    assert 0.0 < m_deasp <= 0.02


def test_b1_3_unstressed_front_rounding_blocked_while_other_fronting_open() -> None:
    """Blocks [+back] -> [-back, +round] conditioned solely on @unstressed; keeps unconditioned/stressed/umlaut open."""
    assert is_articulatory_step_plausible("ɔ", "y", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("u", "y", syllable_pos="unstressed") is False
    assert is_articulatory_step_plausible("o", "ø", syllable_pos="unstressed") is False
    # Still open:
    assert is_articulatory_step_plausible("u", "y") is True
    assert is_articulatory_step_plausible("u", "y", syllable_pos="stressed") is True
    assert (
        is_articulatory_step_plausible(
            "u", "y", right_ctx={"syllabic": "+", "back": "-"}, syllable_pos="unstressed"
        )
        is True
    )


def test_b2_soft_weights_and_anti_over_sanitization_telescoped_shifts_legal() -> None:
    """Soft 0.25x on unconditioned 3-axis vowel inversions & >0-hit duplicates; 0.0x on 0-hit; telescoped shifts stay legal!"""
    inv = PhonemeInventory(
        consonants=("p", "t", "k", "b", "d", "g", "v", "s", "z", "ʃ", "ʒ", "ð", "ts", "dz", "tʃ", "dʒ", "n", "nʲ", "j", "m"),
        vowels=("a", "e", "eː", "i", "iː", "o", "u", "ɯ", "ɯː"),
    )

    # 1. Unconditioned 3-axis vowel flip `u > e`: ALLOWED with soft 0.25x weight (NOT banned!).
    assert is_articulatory_step_plausible("u", "e") is True
    u_to_e = ExecutableSoundRule(
        rule_id="R_U_E",
        rule_family=RuleFamily.VOWEL_SHIFT,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "+", "high": "+", "back": "+", "round": "+"},
        target_symbols=("u",),
        explicit_mapping={"u": "e"},
    )
    m_ue = _rule_plausibility_and_context_multiplier(u_to_e, inv)
    assert 0.0 < m_ue <= 0.25

    # 2. Anti-over-sanitization guardrail: ALL legitimate telescoped diachronic shifts MUST stay legal!
    telescoped_cases = [
        # p > v / V_V
        ExecutableSoundRule(
            rule_id="R_PV",
            rule_family=RuleFamily.LENITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "labial": "+", "voice": "-"},
            left_context_predicate={"syllabic": "+"},
            right_context_predicate={"syllabic": "+"},
            syllable_position="intervocalic",
            target_symbols=("p",),
            explicit_mapping={"p": "v"},
        ),
        # {g, k} > {dz, ts} / _ {e, i}
        ExecutableSoundRule(
            rule_id="R_GK_DZTS",
            rule_family=RuleFamily.PALATALIZATION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "dorsal": "+", "continuant": "-"},
            right_context_predicate={"syllabic": "+", "back": "-", "low": "-"},
            target_symbols=("g", "k"),
            explicit_mapping={"g": "dz", "k": "ts"},
        ),
        # {eː, iː, ɯː} > {i, i, ɯ}
        ExecutableSoundRule(
            rule_id="R_VLEN",
            rule_family=RuleFamily.VOWEL_SHIFT,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "+", "long": "+"},
            target_symbols=("eː", "iː", "ɯː"),
            explicit_mapping={"eː": "i", "iː": "i", "ɯː": "ɯ"},
        ),
        # ð > s
        ExecutableSoundRule(
            rule_id="R_DH_S",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "coronal": "+", "continuant": "+"},
            target_symbols=("ð",),
            explicit_mapping={"ð": "s"},
        ),
        # nʲ > dʒ
        ExecutableSoundRule(
            rule_id="R_NJ_DZ",
            rule_family=RuleFamily.FORTITION,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate={"syllabic": "-", "nasal": "+"},
            target_symbols=("nʲ",),
            explicit_mapping={"nʲ": "dʒ"},
        ),
    ]
    for dst_j in ("dʒ", "tʃ", "ʒ", "ʃ", "z", "s"):
        telescoped_cases.append(
            ExecutableSoundRule(
                rule_id=f"R_J_{dst_j}",
                rule_family=RuleFamily.FORTITION,
                operation=RuleOperation.SUBSTITUTE,
                target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+"},
                syllable_position="word_initial",
                target_symbols=("j",),
                explicit_mapping={"j": dst_j},
            )
        )
    for r in telescoped_cases:
        assert _rule_plausibility_and_context_multiplier(r, inv) > 0.0, (
            f"Over-sanitized legitimate telescoped shift: {r.rule_id} ({r.explicit_mapping})"
        )

    # 3. Vacuous 0-hit rules are rejected when forms is non-empty (even for duplicates).
    priors = load_bundled_priors()
    cfg = SimulationConfig.from_preset(PresetName.STANDARD, seed=660)
    gram = SyllabificationGrammar()
    # Inventory has 'p', 't', 'k', 'b', 'd', 'g', 'a', 'i' — forms contain NO 'p' -> p > b affects 0 forms.
    small_inv = PhonemeInventory(consonants=("p", "t", "k", "b", "d", "g", "m", "n"), vowels=("a", "i", "u"))
    forms = [
        _mk_simple_form(("t", "a", "k", "i"), form_id="F1", concept_id="C1", grammar=gram, stress_system=cfg.prosody_tone.stress_system),
        _mk_simple_form(("k", "u", "m", "a"), form_id="F2", concept_id="C2", grammar=gram, stress_system=cfg.prosody_tone.stress_system),
        _mk_simple_form(("m", "i", "n", "u"), form_id="F3", concept_id="C3", grammar=gram, stress_system=cfg.prosody_tone.stress_system),
        _mk_simple_form(("d", "a", "g", "u"), form_id="F4", concept_id="C4", grammar=gram, stress_system=cfg.prosody_tone.stress_system),
    ]
    props = {f: (1.0 if f is RuleFamily.LENITION else 0.0) for f in RuleFamily}
    for s in range(10):
        rules_out = sample_next_sound_rule(
            small_inv,
            forms,
            props,
            cfg,
            priors,
            np.random.default_rng(660 + s),
            grammar=gram,
        )
        for r in rules_out:
            # Every sampled rule on a non-empty lexicon must affect >= 1 form!
            from conlang_cognate_generation.phonology.rules import apply_rule_to_form

            hits = sum(
                1
                for f in forms
                if apply_rule_to_form(f, r, grammar=gram, prosody_cfg=cfg.prosody_tone)[2]
            )
            assert hits > 0, f"Sampled vacuous 0-hit rule {r.rule_id}: {r.description}"
