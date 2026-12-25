"""Iteration-17 SynthPhylo Closure Tests (`SP-17.1` & `SP-17.2`, `#354` Opus-17 Consensus).

Verifies every Iter-17 invariant:
1. `SP-17.1a`:
   - `_DEFAULT_INITIAL_TONE_LABELS == ("A", "B", "C", "D", "E", "F", "G", "K")` (no `H/L/M`, no digit suffixes).
   - `DEFAULT_STAGE2_CHAO` / `DEFAULT_STAGE2_TARGETS` provide distinct high>low realizations for `E1..K2`.
   - `sample_proto_inventory` excludes `"D"` on open-syllable (`max_coda=0`) / non-checked `COMPLEX`
     and all `SIMPLE` (`explicit_count >= 4`) inventories without shifting RNG streams.
   - `_prune_t0_inventory_and_pool` prunes `0`-token unattested tone categories across `N00`
     (core citations ∪ paradigm cells ∪ latent pool), preserving regime minimum (`3` COMPLEX / `1` SIMPLE).
2. `SP-17.1b`:
   - `apply_tone_merger` accepts `attested_categories` (forwarded by `apply_tone_contour_drift` and
     passed by `simulator.py`), filters both main and fallback candidate loops, triggers `tonoexodus`
     when `len(att_set) == 2`, returns skipped when `len(att_set) < 2`, and matches
     `apply_intraword_tone_constraints` checked-category resolution.
3. `SP-17.1c`:
   - `build_tone_constraint_config` exports all 14 keys (adding `tone_regime`, `tone_domain`,
     `enforce_checked_syllable_licensing`, `enforce_ocp_and_sandhi`) for direct
     `ToneConstraintConfig.from_mapping(node_tone_constraint_configs[nid])` replay parity.
4. `SP-17.2a/b/c`:
   - Track B/C maintains a live co-evolved `st.latent_pool` (evolved strictly after the 0-hit rule
     drop gate with zero RNG; excluded from Track C's exported inventory), matching Track A's
     `end_latent_pool` byte-for-byte on lineages with 0 dropped rules and 0 borrowings.
   - Track C `pool_shift` always pops `source_pool_id` (including on `same_branch_borrowed_concepts`
     early return), rebuilds from Track C's live pool entry via `build_pool_shift_replacement_forms`,
     resolves `POOL_*` `compound` components from `st.latent_pool`, and defensively nativizes any
     Track-A-only OOV segments on `coinage` and `clade_affixation`.
   - Track C `sound_rule` truth compilation prunes phantom `explicit_mapping` arms against
     `rule_dsl_segs | pre_rule_pool_segs`, splitting multi-segment `COALESCE` keys (`"t+j"` / `"t j"`).
5. End-to-end regressions on `SYNTH_V18_FAM_01` (`open`, `seed=23101`) and `SYNTH_V18_FAM_04`
   (`tonal_sinosphere`, `seed=23404`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conlang_cognate_generation.engine import simulator as sim_mod
from conlang_cognate_generation.engine.simulator import (
    _ActiveBranchState,
    _RecordedVerticalAction,
    _TrackABranchRecord,
    _prune_t0_tone_categories,
    _replay_chronological,
    _replay_live_lexical_replacement_event,
    export_simulation_bundle,
    simulate_family,
)
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.lexicon.initializer import ConceptProfile
from conlang_cognate_generation.morphology.innovations import (
    _build_redup_slots_boundaries,
    _entry_eligible_for_partial_cv,
    _entry_eligible_for_reduplication,
    apply_reduplication,
)
from conlang_cognate_generation.morphology.paradigms import build_paradigm_templates
from conlang_cognate_generation.phonology.features import (
    get_feature_vector,
    is_chao_tone_token,
)
from conlang_cognate_generation.phonology.phonotactics import SINOSPHERE_ALLOWED_CODAS
from conlang_cognate_generation.phonology.inventory import (
    _DEFAULT_INITIAL_TONE_LABELS,
    PhonemeInventory,
    sample_proto_inventory,
)
from conlang_cognate_generation.phonology.prosody import (
    DEFAULT_STAGE2_CHAO,
    DEFAULT_STAGE2_TARGETS,
    apply_tone_contour_drift,
    apply_tone_merger,
    build_stage2_tone_map,
    build_tone_constraint_config,
    chao_to_targets,
    parse_chao_tone,
)
from conlang_cognate_generation.phonology.rules import (
    ExecutableSoundRule,
    RuleOperation,
    to_chronological_rule_truth,
)
from conlang_cognate_generation.phonology.syllable import SyllabificationGrammar, syllabify_word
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
    NoiseConfig,
    OracleConfig,
    ProsodyToneConfig,
    SimulationConfig,
)
from conlang_cognate_generation.schemas.sidecars import SimulationEventTruth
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
from conlang_cognate_generation.tree.geography import simulate_geography
from conlang_cognate_generation.tree.phylo import PhyloEdge, PhyloNode, SimulatedPhylogeny


def _mk_word(
    segments: tuple[str, ...],
    *,
    form_id: str,
    variety_id: str = "N00",
    concept_id: str = "CONCEPT_001",
    etymon_id: str = "ETY_001",
    grammar: SyllabificationGrammar | None = None,
    tones: tuple[tuple[int, str, str], ...] = (),
) -> WordForm:
    mid = f"M_{form_id}_0"
    slots = tuple(
        SegSlot(slot_id=f"S_{form_id}_{i}", symbol=sym, morph_id=mid)
        for i, sym in enumerate(segments)
    )
    morphs = (Morph(morph_id=mid, etymon_id=etymon_id, role=MorphRole.ROOT),)
    tone_objs = tuple(
        ToneAuto(
            tone_id=f"T_{form_id}_{ti}",
            tone_category=cat,
            targets=chao_to_targets(chao, max_targets=3),
            surface_chao=chao,
            docked_nucleus_slot_id=slots[nuc_idx].slot_id,
        )
        for ti, (nuc_idx, cat, chao) in enumerate(tones)
    )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id="citation",
        slots=slots,
        morphs=morphs,
        tones=tone_objs,
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(max_onset=1, max_coda=1))


# ---------------------------------------------------------------------------
# SP-17.1a: Root tone-category label hygiene & Stage-2 defaults
# ---------------------------------------------------------------------------


def test_sp17_1a_root_tone_labels_and_stage2_defaults() -> None:
    """`max_coda=0` COMPLEX 4/5/6-tone & SIMPLE >=4 roots never emit 'D' or digit-suffixed labels."""
    assert _DEFAULT_INITIAL_TONE_LABELS == ("A", "B", "C", "D", "E", "F", "G", "K")
    assert all(lbl not in ("H", "L", "M") and not lbl[-1].isdigit() for lbl in _DEFAULT_INITIAL_TONE_LABELS)

    # All 16 A1..K2 Stage-2 default Chao contours must be distinct with Series-1 > Series-2 polarity.
    stage2_keys = [f"{b}{s}" for b in _DEFAULT_INITIAL_TONE_LABELS for s in ("1", "2")]
    for k in stage2_keys:
        assert k in DEFAULT_STAGE2_CHAO, f"Missing {k} in DEFAULT_STAGE2_CHAO"
        assert k in DEFAULT_STAGE2_TARGETS, f"Missing {k} in DEFAULT_STAGE2_TARGETS"
    stage2_vals = [DEFAULT_STAGE2_CHAO[k] for k in stage2_keys]
    assert len(stage2_vals) == len(set(stage2_vals)), f"Duplicate Stage-2 defaults: {stage2_vals}"
    for b in _DEFAULT_INITIAL_TONE_LABELS:
        v1, v2 = DEFAULT_STAGE2_CHAO[f"{b}1"], DEFAULT_STAGE2_CHAO[f"{b}2"]
        m1 = sum(parse_chao_tone(v1)) / len(parse_chao_tone(v1))
        m2 = sum(parse_chao_tone(v2)) / len(parse_chao_tone(v2))
        assert m1 > m2, f"Expected {b}1 ({v1}) > {b}2 ({v2})"
        assert parse_chao_tone(v1[0])[0] > parse_chao_tone(v2[0])[0]

    pcfg = ProsodyToneConfig(max_targets_per_tbu=3)
    s2_map = build_stage2_tone_map(("A", "B", "C", "E", "F"), pcfg, priors=None)
    assert len(s2_map) == 10
    assert len(set(s2_map.values())) == 10

    priors = load_bundled_priors()
    open_gram = SyllabificationGrammar(max_onset=1, max_coda=0)
    closed_gram = SyllabificationGrammar(max_onset=1, max_coda=1)

    for k in (4, 5, 6):
        # COMPLEX + max_coda=0 -> never emits "D", never emits digit-suffixed labels.
        base_c = SimulationConfig.from_preset(PresetName.OPEN, seed=100 + k)
        cfg_c = base_c.model_copy(
            update={
                "prosody_tone": ProsodyToneConfig(
                    initial_tone_mode="complex",
                    initial_tone_count=k,
                    max_targets_per_tbu=3,
                )
            }
        )
        inv_open = sample_proto_inventory(cfg_c, priors, np.random.default_rng(100 + k), grammar=open_gram)
        assert len(inv_open.tone_categories) == k
        assert "D" not in inv_open.tone_categories
        assert all(not c[-1].isdigit() for c in inv_open.tone_categories)
        assert inv_open.checked_tone_categories == ()
        assert inv_open.checked_opening_map == {}

        # COMPLEX + max_coda=1 -> permits "D" as checked and uses E/F beyond D (no digit suffixes).
        inv_closed = sample_proto_inventory(cfg_c, priors, np.random.default_rng(100 + k), grammar=closed_gram)
        assert len(inv_closed.tone_categories) == k
        assert "D" in inv_closed.tone_categories
        assert all(not c[-1].isdigit() for c in inv_closed.tone_categories)
        assert inv_closed.checked_tone_categories == ("D",)

        # SIMPLE + explicit_count >= 4 (via model_construct) -> never emits "D" even with max_coda=1.
        base_pt = ProsodyToneConfig(initial_tone_mode="simple", initial_tone_count=2, max_targets_per_tbu=2)
        cfg_s = base_c.model_copy(
            update={
                "prosody_tone": base_pt.model_copy(update={"initial_tone_count": k})
            }
        )
        inv_simple = sample_proto_inventory(cfg_s, priors, np.random.default_rng(200 + k), grammar=closed_gram)
        assert len(inv_simple.tone_categories) == k
        assert "D" not in inv_simple.tone_categories
        assert all(not c[-1].isdigit() for c in inv_simple.tone_categories)
        assert inv_simple.checked_tone_categories == ()


def test_sp17_1a_t0_unattested_tone_pruning() -> None:
    """`_prune_t0_tone_categories` prunes 0-token tone categories while enforcing regime minimums."""
    inv_4 = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "⁵⁵", "B": "³³", "C": "³¹", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    core_abc = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("p", "a"), form_id="F1", concept_id="CONCEPT_001", tones=((1, "A", "⁵⁵"),)),),
        ),
        "CONCEPT_002": LexemeEntry(
            concept_id="CONCEPT_002",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("t", "i"), form_id="F2", concept_id="CONCEPT_002", tones=((1, "B", "³³"),)),),
        ),
        "CONCEPT_003": LexemeEntry(
            concept_id="CONCEPT_003",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("k", "u"), form_id="F3", concept_id="CONCEPT_003", tones=((1, "C", "³¹"),)),),
        ),
    }
    # 1. "D" has 0 tokens across core + pool -> pruned cleanly!
    cats, tmap, chk_c, chk_m = _prune_t0_tone_categories(inv_4, core_abc, {})
    assert cats == ("A", "B", "C")
    assert set(tmap.keys()) == {"A", "B", "C"}
    assert chk_c == ()
    assert chk_m == {}

    # 2. If "D" IS attested in latent_pool -> preserved!
    pool_d = {
        "POOL_0001": LexemeEntry(
            concept_id="POOL_0001",
            pos=PartOfSpeech.NOUN,
            is_latent=True,
            citation_forms=(_mk_word(("p", "a", "t"), form_id="FP1", concept_id="POOL_0001", tones=((1, "D", "⁴⁴"),)),),
        )
    }
    cats_p, tmap_p, chk_cp, chk_mp = _prune_t0_tone_categories(inv_4, core_abc, pool_d)
    assert cats_p == ("A", "B", "C", "D")
    assert chk_cp == ("D",)
    assert chk_mp == {"D": "A"}

    # 3. Orphaned checked_opening_map target ("A" pruned -> remaps D to first surviving smooth "B").
    inv_5 = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "E", "D"),
        tone_realization_map={"A": "⁵⁵", "B": "³³", "C": "³¹", "E": "⁴⁵", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    core_bced = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("t", "i"), form_id="F1", concept_id="CONCEPT_001", tones=((1, "B", "³³"),)),),
        ),
        "CONCEPT_002": LexemeEntry(
            concept_id="CONCEPT_002",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("k", "u"), form_id="F2", concept_id="CONCEPT_002", tones=((1, "C", "³¹"),)),),
        ),
        "CONCEPT_003": LexemeEntry(
            concept_id="CONCEPT_003",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("m", "a"), form_id="F3", concept_id="CONCEPT_003", tones=((1, "E", "⁴⁵"),)),),
        ),
    }
    cats_5, tmap_5, chk_c5, chk_m5 = _prune_t0_tone_categories(inv_5, core_bced, pool_d)
    assert cats_5 == ("B", "C", "E", "D")
    assert chk_c5 == ("D",)
    assert chk_m5 == {"D": "B"}

    # 4. Skip prune when < 3 COMPLEX categories would survive.
    core_ab = {"CONCEPT_001": core_abc["CONCEPT_001"], "CONCEPT_002": core_abc["CONCEPT_002"]}
    cats_min, _, chk_min, _ = _prune_t0_tone_categories(inv_4, core_ab, {})
    assert cats_min == ("A", "B", "C", "D")
    assert chk_min == ("D",)


# ---------------------------------------------------------------------------
# SP-17.1b: apply_tone_merger attested-category guard & checked alignment
# ---------------------------------------------------------------------------


def test_sp17_1b_apply_tone_merger_attested_guard_and_checked_alignment() -> None:
    """`apply_tone_merger(forms=(), attested_categories=...)` never touches unattested categories."""
    inv_abcd = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "⁵⁵", "B": "³³", "C": "⁴⁵", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    pcfg = ProsodyToneConfig(max_targets_per_tbu=3)

    # 1. Unattested "D" must NEVER be selected as merged_from or merged_into (main or fallback loop).
    for seed in range(25):
        res = apply_tone_merger(
            (),
            inv_abcd,
            pcfg,
            rng=np.random.default_rng(seed),
            attested_categories={"A", "B", "C"},
        )
        assert res.stage == "tone_merger"
        assert not res.details.get("skipped")
        assert res.details["merged_from"] in {"A", "B", "C"}
        assert res.details["merged_into"] in {"A", "B", "C"}
        assert res.details["merged_from"] != "D"
        assert res.details["merged_into"] != "D"

    # 2. Forwarding through apply_tone_contour_drift(..., merge_probability=1.0) also protects "D".
    for seed in range(10):
        res_d = apply_tone_contour_drift(
            (),
            inv_abcd,
            pcfg,
            rng=np.random.default_rng(seed),
            merge_probability=1.0,
            attested_categories={"A", "B", "C"},
        )
        assert res_d.stage == "tone_merger"
        assert res_d.details["merged_from"] in {"A", "B", "C"}
        assert res_d.details["merged_into"] in {"A", "B", "C"}

    # 3. Exactly 2 attested categories triggers tonoexodus (final_contrast_merger).
    res_two = apply_tone_merger(
        (),
        inv_abcd,
        pcfg,
        rng=np.random.default_rng(7),
        attested_categories={"A", "B"},
    )
    assert res_two.stage == "tonoexodus"
    assert res_two.details.get("reason") == "final_contrast_merger"
    assert res_two.inventory.is_tonal is False

    # 4. Fewer than 2 attested categories returns skipped cleanly.
    for att in ({"A"}, set(), {"Z"}):
        res_skip = apply_tone_merger(
            (),
            inv_abcd,
            pcfg,
            rng=np.random.default_rng(7),
            attested_categories=att,
        )
        assert res_skip.stage == "tone_merger"
        assert res_skip.details.get("skipped") is True
        assert res_skip.inventory == inv_abcd

    # 5. Checked-category resolution matches apply_intraword_tone_constraints when checked_tone_categories=().
    inv_implicit_d = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "D1", "D2"),
        tone_realization_map={"A": "⁵⁵", "B": "³¹", "D1": "⁴⁴", "D2": "²²"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        checked_tone_categories=(),
        checked_opening_map={},
    )
    for seed in range(15):
        res_imp = apply_tone_merger(
            (),
            inv_implicit_d,
            pcfg,
            rng=np.random.default_rng(seed),
            attested_categories={"A", "B", "D1", "D2"},
        )
        src_c = res_imp.details["merged_from"]
        dst_c = res_imp.details["merged_into"]
        # With 2 implicit checked categories (D1, D2), never mix checked and smooth pairs!
        assert (src_c in {"D1", "D2"}) == (dst_c in {"D1", "D2"})


# ---------------------------------------------------------------------------
# SP-17.1c: 14-key build_tone_constraint_config
# ---------------------------------------------------------------------------


def test_sp17_1c_build_tone_constraint_config_14_keys() -> None:
    """`build_tone_constraint_config` exports all 14 keys consumed by `ToneConstraintConfig.from_mapping`."""
    expected_14_keys = {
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

    inv_complex = PhonemeInventory(
        consonants=("p", "t", "k", "m", "n"),
        vowels=("a", "i", "u"),
        is_tonal=True,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map={"A": "⁵⁵", "B": "³³", "C": "³¹", "D": "⁴⁴"},
        tone_regime=ToneRegime.COMPLEX,
        tone_domain=ToneDomain.OMNISYLLABIC_CONTOUR,
        affix_tone_policy=AffixTonePolicy.TONELESS,
        sandhi_regime=SandhiRegime.RIGHT_DOMINANT,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    pcfg_custom = ProsodyToneConfig(
        max_targets_per_tbu=3,
        enforce_checked_syllable_licensing=False,
        enforce_ocp_and_sandhi=False,
    )
    cfg_complex = build_tone_constraint_config(inv_complex, pcfg_custom)
    assert set(cfg_complex.keys()) == expected_14_keys
    assert cfg_complex["tone_regime"] == "complex"
    assert cfg_complex["tone_domain"] == "omnisyllabic_contour"
    assert cfg_complex["enforce_checked_syllable_licensing"] is False
    assert cfg_complex["enforce_ocp_and_sandhi"] is False

    inv_atonal = PhonemeInventory(consonants=("p", "t", "k"), vowels=("a", "i", "u"), is_tonal=False)
    cfg_atonal = build_tone_constraint_config(inv_atonal, ProsodyToneConfig())
    assert set(cfg_atonal.keys()) == expected_14_keys
    assert cfg_atonal["tone_regime"] == "atonal"
    assert cfg_atonal["tone_domain"] == "none"
    assert cfg_atonal["enforce_checked_syllable_licensing"] is True
    assert cfg_atonal["enforce_ocp_and_sandhi"] is True

    tonal_mod = pytest.importorskip("cognate_reconstruction.phonology.tonal")
    parsed_c = tonal_mod.ToneConstraintConfig.from_mapping(cfg_complex)
    assert parsed_c.tone_regime == "complex"
    assert parsed_c.tone_domain == "omnisyllabic_contour"
    assert parsed_c.enforce_checked_syllable_licensing is False
    assert parsed_c.enforce_ocp_and_sandhi is False
    parsed_a = tonal_mod.ToneConstraintConfig.from_mapping(cfg_atonal)
    assert parsed_a.tone_regime == "atonal"
    assert parsed_a.tone_domain == "none"


# ---------------------------------------------------------------------------
# SP-17.1 End-to-End: SYNTH_V18_FAM_01 (open, seed=23101)
# ---------------------------------------------------------------------------


def _inject_stress_tokens(
    tokens: list[str] | tuple[str, ...],
    stressed_vowel_indices: list[int] | tuple[int, ...],
) -> tuple[str, ...]:
    if not stressed_vowel_indices:
        return tuple(tokens)
    sv_set = set(stressed_vowel_indices)
    out: list[str] = []
    v_idx = 0
    for tok in tokens:
        clean = tok.replace("ˈ", "").replace("ˌ", "")
        is_v = (
            clean not in ("-", "+")
            and not is_chao_tone_token(clean)
            and get_feature_vector(clean)["syllabic"] == "+"
        )
        if is_v:
            out.append(("ˈ" + tok) if (v_idx in sv_set and not tok.startswith("ˈ")) else tok)
            v_idx += 1
        else:
            out.append(tok)
    return tuple(out)


def test_sp17_1_fam01_zero_zombies_zero_phantom_mergers_and_direct_14key_parity(tmp_path: Path) -> None:
    """SYNTH_V18_FAM_01 (open, seed=23101): 0 zombie tones, 0 phantom mergers, 100% direct 14-key parity."""
    base = SimulationConfig.from_preset(
        PresetName.OPEN,
        family_id="SYNTH_V18_FAM_01",
        seed=23101,
    )
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)
    exp = export_simulation_bundle(bundle, tmp_path)
    val = validate_bundle(exp.bundle_root)
    assert val.ok, f"FAM_01 validation failed: {val.errors}"

    pl = json.loads((exp.bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    ev = json.loads((exp.bundle_root / "truth" / "events.json").read_text(encoding="utf-8"))
    br = json.loads((exp.bundle_root / "truth" / "branch_rules.json").read_text(encoding="utf-8"))

    # 1. N00 has NO "D", NO digit-suffixed labels, and 0 zombie 0-token tone categories.
    n00_tmap: dict[str, str] = pl["node_tone_realizations"]["N00"]
    assert "D" not in n00_tmap
    assert all(not k[-1].isdigit() for k in n00_tmap)
    n00_observed_chao: set[str] = set()
    for pf in pl["proto_forms"]:
        if pf["node_id"] == "N00":
            for tok in pf["tokens"]:
                if is_chao_tone_token(tok):
                    n00_observed_chao.add(tok)
    for cat, chao in n00_tmap.items():
        assert chao in n00_observed_chao, f"Zombie 0-token N00 tone category {cat!r} ({chao!r})"

    # 2. Zero phantom 0-load tone mergers across the entire family.
    for e in ev["events"]:
        if e["event_kind"] == "tone_drift" and e["details"].get("merged_from"):
            assert len(e["affected_form_ids"]) >= 1, f"0-load phantom merger: {e}"

    # 3. All 14 keys present on every node & 100% direct ForwardRuleEngine parity without manual tone_regime injection.
    for nid, tcc_raw in pl["node_tone_constraint_configs"].items():
        assert len(tcc_raw) == 14
        assert tcc_raw["tone_regime"] == pl["node_tone_regimes"][nid]
        assert tcc_raw["tone_domain"] == pl["node_tone_domains"][nid]

    cr_ingest = pytest.importorskip("cognate_reconstruction.ingestion.synthphylo")
    cr_pros = pytest.importorskip("cognate_reconstruction.phonology.prosody")
    cr_tonal = pytest.importorskip("cognate_reconstruction.phonology.tonal")
    cr_fe = pytest.importorskip("cognate_reconstruction.rules.forward_engine")
    cr_rules = pytest.importorskip("cognate_reconstruction.evaluation.synthphylo_rules")

    truth = cr_ingest.load_synthphylo_truth_bundle(exp.bundle_root)
    catalog = cr_rules._build_class_catalog(truth)
    eng = cr_fe.ForwardRuleEngine(phoneme_classes=catalog)

    events_by_branch: dict[str, list[dict[str, Any]]] = {}
    for e in ev["events"]:
        events_by_branch.setdefault(e["branch_id"], []).append(e)
    for b_evs in events_by_branch.values():
        b_evs.sort(key=lambda x: (x["step_order"], x["time_from_root_ky"]))
    rules_by_br = {(r["branch_id"], r["rule_id"]): r for r in br["rules"]}
    proto_by_nc: dict[tuple[str, str], dict[str, Any]] = {}
    for pf in pl["proto_forms"]:
        proto_by_nc.setdefault((pf["node_id"], pf["concept_id"]), pf)

    checked_chains = 0
    for bid, evs in sorted(events_by_branch.items()):
        if "->" not in bid:
            continue
        parent_id, child_id = bid.split("->", 1)
        dirty_cids = {
            cid_d
            for e in evs
            if e["event_kind"] not in ("sound_change", "tonogenesis", "tone_drift", "tone_loss", "prosody_shift")
            for cid_d in e.get("affected_concept_ids", ())
        }
        # Direct 14-key ToneConstraintConfig.from_mapping — ZERO manual tone_regime/tone_domain patching!
        init_tcc = cr_tonal.ToneConstraintConfig.from_mapping(pl["node_tone_constraint_configs"][parent_id])
        init_gram = cr_pros.SyllableGrammar.from_mapping(pl["node_syllable_grammars"].get(parent_id))
        init_stress = pl["node_stress_systems"].get(parent_id)
        init_tmap = dict(pl["node_tone_realizations"].get(parent_id, {}))

        for (nid, cid), p_pf in sorted(proto_by_nc.items()):
            if nid != parent_id or cid in dirty_cids:
                continue
            c_pf = proto_by_nc.get((child_id, cid))
            if c_pf is None or p_pf["etymon_id"] != c_pf["etymon_id"]:
                continue
            cur_toks = _inject_stress_tokens(p_pf["tokens"], p_pf.get("stressed_vowel_indices") or ())
            cur_tcc = init_tcc
            cur_gram = init_gram
            cur_stress = init_stress
            cur_tmap = dict(init_tmap)
            for e in evs:
                ek = e["event_kind"]
                det = e.get("details") or {}
                if ek in ("sound_change", "tonogenesis"):
                    rrec = rules_by_br.get((bid, e["rule_id"]))
                    if rrec is None:
                        continue
                    pr, err = cr_rules._parse_dsl_with_forward_engine(
                        eng,
                        rrec["dsl_projection"],
                        rrec["operation"],
                        explicit_mapping=rrec.get("explicit_mapping"),
                        rule_id=rrec["rule_id"],
                    )
                    assert pr is not None, f"Unparseable DSL on {bid} {rrec['rule_id']}: {err}"
                    if ek == "tonogenesis":
                        if det.get("tone_realization_map_json"):
                            cur_tmap = json.loads(det["tone_realization_map_json"])
                        if det.get("tone_constraint_config_json"):
                            cur_tcc = cr_tonal.ToneConstraintConfig.from_mapping(
                                json.loads(det["tone_constraint_config_json"])
                            )
                    step = eng.apply_rule(
                        pr,
                        cur_toks,
                        syllable_grammar=cur_gram,
                        active_stress_policy=cur_stress,
                        tone_inventory=cur_tmap,
                        tone_constraint_config=cur_tcc,
                    )
                    cur_toks = step.output_segments
                elif ek == "tone_drift":
                    new_tmap = (
                        json.loads(det["tone_realization_map_json"])
                        if det.get("tone_realization_map_json")
                        else dict(cur_tmap)
                    )
                    if det.get("tone_constraint_config_json"):
                        cur_tcc = cr_tonal.ToneConstraintConfig.from_mapping(
                            json.loads(det["tone_constraint_config_json"])
                        )
                    pros = cr_pros.analyze_prosodic_word(cur_toks, syllable_grammar=cur_gram)
                    bare, orig_of_bare, docked_chao, checked_by_nuc, fused_breaks, _ = (
                        cr_tonal.extract_nucleus_docked_tones(cur_toks, pros)
                    )
                    mf, mi = det.get("merged_from"), det.get("merged_into")
                    new_tones_by_nuc = {}
                    for nuc_i, ch in docked_chao.items():
                        cat = cr_tonal.infer_tone_category(
                            ch,
                            is_checked=checked_by_nuc.get(nuc_i, False),
                            tone_map=cur_tmap,
                            checked_tone_categories=cur_tcc.checked_tone_categories,
                        )
                        assert cat is not None
                        if mf and mi and cat == mf:
                            cat = mi
                        new_tones_by_nuc[nuc_i] = (cat, new_tmap.get(cat, ch))
                    stress_pos = bool(cur_stress and cur_stress in ("initial", "penultimate", "final", "weight_sensitive"))
                    aff_roles = cr_tonal.identify_affix_token_roles(
                        bare,
                        docked_tone_by_idx={k: v[1] for k, v in new_tones_by_nuc.items()},
                        analysis=None,
                        orig_idx_of_bare=orig_of_bare,
                        stress_is_positional=stress_pos,
                    )
                    reconciled = cr_tonal.reconcile_and_constrain_tones(
                        bare,
                        new_tones_by_nuc,
                        was_checked_by_nuc=checked_by_nuc,
                        tone_map=new_tmap,
                        config=cur_tcc,
                        syllable_grammar=cur_gram,
                        affix_roles=aff_roles,
                        stress_is_positional=stress_pos,
                    )
                    cur_toks = cr_tonal.serialize_bare_with_docked_tones(
                        bare,
                        {k: v[1] for k, v in reconciled.items()},
                        syllable_grammar=cur_gram,
                        fused_morph_breaks_after=fused_breaks,
                    )
                    cur_tmap = new_tmap
                elif ek == "tone_loss":
                    cur_toks = tuple(t for t in cur_toks if not is_chao_tone_token(t))
                    cur_tmap = {}
                    if det.get("reanalyzed_stress_system"):
                        cur_stress = det["reanalyzed_stress_system"]
                    if det.get("tone_constraint_config_json"):
                        cur_tcc = cr_tonal.ToneConstraintConfig.from_mapping(
                            json.loads(det["tone_constraint_config_json"])
                        )
                elif ek == "prosody_shift":
                    if det.get("max_onset") is not None or det.get("max_coda") is not None:
                        cur_gram = cr_pros.SyllableGrammar(
                            max_onset=int(det.get("max_onset", cur_gram.max_onset)),
                            max_coda=int(det.get("max_coda", cur_gram.max_coda)),
                        )
                    if det.get("reanalyzed_stress_system"):
                        cur_stress = det["reanalyzed_stress_system"]
                    if det.get("tone_constraint_config_json"):
                        cur_tcc = cr_tonal.ToneConstraintConfig.from_mapping(
                            json.loads(det["tone_constraint_config_json"])
                        )
            checked_chains += 1
            strip_s = lambda ts: tuple(t.replace("ˈ", "").replace("ˌ", "") for t in ts)
            assert strip_s(cur_toks) == strip_s(c_pf["tokens"]), (
                f"FAM_01 ForwardRuleEngine mismatch on {bid} {cid}: {cur_toks} != {c_pf['tokens']}"
            )
    assert checked_chains >= 50


# ---------------------------------------------------------------------------
# SP-17.2 Unit Tests: Live Track-C latent_pool, pool_shift/compound, phantom arm pruning, OOV guards
# ---------------------------------------------------------------------------


def test_sp17_2_unit_live_pool_phantom_arms_coalesce_and_oov_guards() -> None:
    """Verify SP-17.2a/b/c mechanics in isolation on a synthetic 2-leaf tree with dropped Track-A rule."""
    gram = SyllabificationGrammar(max_onset=1, max_coda=1)
    priors = load_bundled_priors()
    base = SimulationConfig.from_preset(PresetName.STANDARD, family_id="TEST_SP17_2", seed=77)
    cfg = base.model_copy(
        update={
            "borrowing": BorrowingConfig(enabled=False),
            "noise": NoiseConfig(level=NoiseLevel.STERILE),
            "morphology": base.morphology.model_copy(
                update={"profile": MorphologyProfile.ISOLATING, "export_paradigms": False}
            ),
            "oracle": OracleConfig(enabled=False),
        }
    )
    seeds = SeedHierarchy(77)
    phylo = SimulatedPhylogeny(
        root_id="N00",
        root_depth_ky=1.0,
        total_depth_ky=1.0,
        include_outgroup=False,
        nodes=(
            PhyloNode(node_id="N00", parent_id=None, children_ids=("L01", "L02", "L03"), time_from_root_ky=0.0, is_leaf=False, is_root=True, depth=0),
            PhyloNode(node_id="L01", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_leaf=True, is_root=False, depth=1),
            PhyloNode(node_id="L02", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_leaf=True, is_root=False, depth=1),
            PhyloNode(node_id="L03", parent_id="N00", children_ids=(), time_from_root_ky=1.0, is_leaf=True, is_root=False, depth=1),
        ),
        edges=(
            PhyloEdge(branch_id="N00->L01", parent_id="N00", child_id="L01", t_start_ky=0.0, t_end_ky=1.0, duration_ky=1.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L02", parent_id="N00", child_id="L02", t_start_ky=0.0, t_end_ky=1.0, duration_ky=1.0, is_terminal=True),
            PhyloEdge(branch_id="N00->L03", parent_id="N00", child_id="L03", t_start_ky=0.0, t_end_ky=1.0, duration_ky=1.0, is_terminal=True),
        ),
        ingroup_leaf_ids=("L01", "L02", "L03"),
        outgroup_leaf_ids=(),
        leaf_ids=("L01", "L02", "L03"),
        internal_node_ids=("N00",),
    )
    geo = simulate_geography(phylo, cfg.geography_rate, seeds)

    inv_root = PhonemeInventory(consonants=("p", "t", "k", "j", "m"), vowels=("a", "i", "u"))
    # Core lexicon has `t a` and `t j a` (NO `t i` -> so rule 1 `t > tʲ / _ i` is 0-hit on Track C!).
    root_core = {
        "CONCEPT_001": LexemeEntry(
            concept_id="CONCEPT_001",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("t", "a"), form_id="F_N00_C1", concept_id="CONCEPT_001", etymon_id="ETY_C1", grammar=gram),),
        ),
        "CONCEPT_002": LexemeEntry(
            concept_id="CONCEPT_002",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("t", "j", "a"), form_id="F_N00_C2", concept_id="CONCEPT_002", etymon_id="ETY_C2", grammar=gram),),
        ),
        "CONCEPT_003": LexemeEntry(
            concept_id="CONCEPT_003",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("p", "a"), form_id="F_N00_C3", concept_id="CONCEPT_003", etymon_id="ETY_C3", grammar=gram),),
        ),
        "CONCEPT_004": LexemeEntry(
            concept_id="CONCEPT_004",
            pos=PartOfSpeech.NOUN,
            citation_forms=(_mk_word(("m", "a"), form_id="F_N00_C4", concept_id="CONCEPT_004", etymon_id="ETY_C4", grammar=gram),),
        ),
    }
    # Latent pool has `t i` (POOL_0001) and `k i` (POOL_0002) and `p u` (POOL_0003).
    root_pool = {
        "POOL_0001": LexemeEntry(
            concept_id="POOL_0001",
            pos=PartOfSpeech.NOUN,
            is_latent=True,
            citation_forms=(_mk_word(("t", "i"), form_id="F_N00_P1", concept_id="POOL_0001", etymon_id="ETY_P1", grammar=gram),),
        ),
        "POOL_0002": LexemeEntry(
            concept_id="POOL_0002",
            pos=PartOfSpeech.NOUN,
            is_latent=True,
            citation_forms=(_mk_word(("k", "i"), form_id="F_N00_P2", concept_id="POOL_0002", etymon_id="ETY_P2", grammar=gram),),
        ),
        "POOL_0003": LexemeEntry(
            concept_id="POOL_0003",
            pos=PartOfSpeech.NOUN,
            is_latent=True,
            citation_forms=(_mk_word(("p", "u"), form_id="F_N00_P3", concept_id="POOL_0003", etymon_id="ETY_P3", grammar=gram),),
        ),
    }
    profiles = {
        cid: ConceptProfile(
            concept_id=cid,
            pos=PartOfSpeech.NOUN,
            semantic_cluster_id=0,
            stability_gamma=1.0,
            borrowability_b=0.1,
        )
        for cid in root_core
    }
    templates = build_paradigm_templates(
        cfg.morphology,
        inv_root.consonants,
        inv_root.vowels,
        np.random.default_rng(77),
        inventory=inv_root,
        grammar=gram,
    )

    # Rule 1: t > tʲ / _ i (0-hit on Track C core, so Track C drops it and must NOT run it on latent_pool!)
    r1 = ExecutableSoundRule(
        rule_id="R_L01_0000",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "coronal": "+", "continuant": "-", "voice": "-"},
        target_symbols=("t",),
        explicit_mapping={"t": "tʲ"},
        right_context_predicate={"syllabic": "+", "high": "+", "back": "-"},
    )
    # Rule 2: {t, tʲ, k} > {tʰ, tʰʲ, kʰ} — tʲ is phantom on Track C (must be pruned!), k is pool-only (must be KEPT!)
    r2 = ExecutableSoundRule(
        rule_id="R_L01_0001",
        rule_family=RuleFamily.FORTITION,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-", "voice": "-"},
        target_symbols=("t", "tʲ", "k"),
        explicit_mapping={"t": "tʰ", "tʲ": "tʰʲ", "k": "kʰ"},
    )
    # Rule 3: COALESCE {"tʰ+j": "tɕ", "tʰʲ+j": "tɕʰ"} — multi-segment key splitting must keep "tʰ+j" & prune "tʰʲ+j"!
    r3 = ExecutableSoundRule(
        rule_id="R_L01_0002",
        rule_family=RuleFamily.PALATALIZATION,
        operation=RuleOperation.COALESCE,
        target_predicate={"syllabic": "-", "coronal": "+"},
        target_symbols=("tʰ", "tʰʲ"),
        second_target_predicate={"syllabic": "-", "sonorant": "+"},
        second_target_symbols=("j",),
        explicit_mapping={"tʰ+j": "tɕ", "tʰʲ+j": "tɕʰ"},
    )

    rt1 = to_chronological_rule_truth(r1, branch_id="N00->L01", step_order=0, time_from_root_ky=0.1, affected_form_count=1, inventory_segments=inv_root.segment_set | {"tʲ"}, syllable_grammar=gram)
    rt2 = to_chronological_rule_truth(r2, branch_id="N00->L01", step_order=1, time_from_root_ky=0.2, affected_form_count=2, inventory_segments=inv_root.segment_set | {"tʲ", "tʰ", "tʰʲ", "kʰ"}, syllable_grammar=gram)
    rt3 = to_chronological_rule_truth(r3, branch_id="N00->L01", step_order=2, time_from_root_ky=0.3, affected_form_count=1, inventory_segments=inv_root.segment_set | {"tʰ", "tʰʲ", "tɕ", "tɕʰ"}, syllable_grammar=gram)

    # Track A's stale pool_shift entry (contains Track-A-only tʰʲ!), stale POOL_* compound, and stale coinage with tʰʲ!
    ta_ps_entry = LexemeEntry(
        concept_id="CONCEPT_001",
        pos=PartOfSpeech.NOUN,
        citation_forms=(_mk_word(("tʰʲ", "i"), form_id="F_L01_CONCEPT_001_ps3", variety_id="L01", concept_id="CONCEPT_001", etymon_id="ETY_P1", grammar=gram),),
    )
    ta_cmpd_entry = LexemeEntry(
        concept_id="CONCEPT_003",
        pos=PartOfSpeech.NOUN,
        citation_forms=(_mk_word(("p", "a", "tʰʲ", "i"), form_id="F_L01_CONCEPT_003_cmpd4", variety_id="L01", concept_id="CONCEPT_003", etymon_id="ETY_CMPD_4", grammar=gram),),
    )
    ta_coin_entry = LexemeEntry(
        concept_id="CONCEPT_004",
        pos=PartOfSpeech.NOUN,
        citation_forms=(_mk_word(("tʰʲ", "u"), form_id="F_L01_CONCEPT_004_coin5", variety_id="L01", concept_id="CONCEPT_004", etymon_id="ETY_COIN_5", grammar=gram),),
    )
    ev_ps = SimulationEventTruth(
        event_id="EVT_LR_PS",
        branch_id="N00->L01",
        step_order=3,
        time_from_root_ky=0.5,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_001",),
        affected_form_ids=("F_L01_CONCEPT_001_ps3",),
        details={"mechanism": "pool_shift", "source_pool_id": "POOL_0001", "proto_pool_etymon_id": "ETY_P1"},
    )
    ev_cmpd = SimulationEventTruth(
        event_id="EVT_LR_CMPD",
        branch_id="N00->L01",
        step_order=4,
        time_from_root_ky=0.55,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_003",),
        affected_form_ids=("F_L01_CONCEPT_003_cmpd4",),
        details={"mechanism": "compound", "left_source_concept_id": "CONCEPT_003", "right_source_concept_id": "POOL_0002", "new_etymon_id": "ETY_CMPD_4"},
    )
    ev_coin = SimulationEventTruth(
        event_id="EVT_LR_COIN",
        branch_id="N00->L01",
        step_order=5,
        time_from_root_ky=0.6,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_004",),
        affected_form_ids=("F_L01_CONCEPT_004_coin5",),
        details={"mechanism": "coinage", "new_etymon_id": "ETY_COIN_5"},
    )

    actions_l01 = (
        _RecordedVerticalAction(time_ky=0.1, step_order=0, kind="sound_rule", rule=r1, rule_truth=rt1),
        _RecordedVerticalAction(time_ky=0.2, step_order=1, kind="sound_rule", rule=r2, rule_truth=rt2),
        _RecordedVerticalAction(time_ky=0.3, step_order=2, kind="sound_rule", rule=r3, rule_truth=rt3),
        _RecordedVerticalAction(
            time_ky=0.5,
            step_order=3,
            kind="lexical_replacement",
            replaced_entries={"CONCEPT_001": ta_ps_entry, "CONCEPT_003": ta_cmpd_entry, "CONCEPT_004": ta_coin_entry},
            replacement_events=(ev_ps, ev_cmpd, ev_coin),
            replacement_edges=(
                DerivationEdge(
                    edge_id="E_PS_ORIG",
                    branch_id="N00->L01",
                    event_id="EVT_LR_PS",
                    tag=EdgeTag.SEM_SHIFT,
                    source_form_id="F_TA_P1",
                    target_form_id="F_L01_CONCEPT_001_ps3",
                    source_slot_ids=(),
                    target_slot_ids=(),
                ),
            ),
        ),
        _RecordedVerticalAction(
            time_ky=0.75,
            step_order=6,
            kind="clade_affixation",
            morph_subkey="clade_affixation_0",
            affix_role=MorphRole.SUFFIX,
            affix_segments=("tʰʲ", "a"),
            affix_target_concept_ids=("CONCEPT_002",),
        ),
    )

    branch_records = {
        "N00->L01": _TrackABranchRecord(
            edge=phylo.edges[0],
            actions=actions_l01,
            executable_rules=(r1, r2, r3),
            rule_truths=(rt1, rt2, rt3),
            end_inventory=inv_root,
            end_core_lexicon=root_core,
            end_latent_pool={},
            edges=(),
            events=(),
            end_grammar=gram,
        ),
        "N00->L02": _TrackABranchRecord(
            edge=phylo.edges[1],
            actions=(),
            executable_rules=(),
            rule_truths=(),
            end_inventory=inv_root,
            end_core_lexicon=root_core,
            end_latent_pool=root_pool,
            edges=(),
            events=(),
            end_grammar=gram,
        ),
        "N00->L03": _TrackABranchRecord(
            edge=phylo.edges[2],
            actions=(),
            executable_rules=(),
            rule_truths=(),
            end_inventory=inv_root,
            end_core_lexicon=root_core,
            end_latent_pool=root_pool,
            edges=(),
            events=(),
            end_grammar=gram,
        ),
    }

    dropped_out: dict[str, list[str]] = {}
    recomp_out: dict[tuple[str, str], Any] = {}
    pool_out: dict[str, dict[str, LexemeEntry]] = {}
    node_core, node_inv, edges, _events, _ = _replay_chronological(
        config=cfg,
        priors=priors,
        phylogeny=phylo,
        geography=geo,
        seeds=seeds,
        grammar=gram,
        root_inventory=inv_root,
        root_core=root_core,
        root_pool=root_pool,
        root_templates=templates,
        concept_profiles=profiles,
        branch_records=branch_records,
        time_grid=(0.0, 1.0),
        enable_borrowing=False,
        enable_noise=False,
        record_truth=True,
        dropped_zero_hit_rules_out=dropped_out,
        recompiled_rule_truths_out=recomp_out,
        node_pool_out=pool_out,
    )

    # 1. Rule 1 was dropped on Track C; Track C's POOL_0001 stayed `t i` -> Rule 2 turned it into `tʰ i` (NOT `tʰʲ i`)!
    assert dropped_out.get("N00->L01") == ["R_L01_0000"]
    c1_toks = node_core["L01"]["CONCEPT_001"].citation_forms[0].serialize_tokens()
    assert c1_toks == ("tʰ", "i"), f"Expected live Track-C pool_shift ('tʰ', 'i'), got {c1_toks}"
    ps_evs = [e for e in _events if e.event_id == "EVT_LR_PS"]
    assert len(ps_evs) == 1 and ps_evs[0].affected_form_ids == ("F_L01_CONCEPT_001_ps3",)
    # POOL_0001 popped from L01 latent_pool; POOL_0002 survived as `kʰ i` (Rule 2 evolved live pool!).
    assert "POOL_0001" not in pool_out["L01"]
    assert pool_out["L01"]["POOL_0002"].citation_forms[0].serialize_tokens() == ("kʰ", "i")
    # SEM_SHIFT edge points to Track C's pool form (F_L01_P1 / cloned variety id).
    ps_edges = [e for e in edges if e.event_id == "EVT_LR_PS" and e.tag is EdgeTag.SEM_SHIFT]
    assert len(ps_edges) == 1
    assert ps_edges[0].target_form_id == "F_L01_CONCEPT_001_ps3"
    assert len(ps_edges[0].source_slot_ids) == 2 and len(ps_edges[0].target_slot_ids) == 2

    # 2. POOL_0002 compound resolved from Track C's live pool (`p a` + `kʰ i`), NOT Track A's stale `tʰʲ i`!
    c3_toks = node_core["L01"]["CONCEPT_003"].citation_forms[0].serialize_tokens()
    assert "kʰ" in c3_toks and "tʰʲ" not in c3_toks, f"Unexpected POOL_* compound tokens: {c3_toks}"

    # 3. Coinage & clade_affixation OOV nativization prevented Track-A-only `tʰʲ` from entering L01!
    for cid, ent in node_core["L01"].items():
        for f in ent.citation_forms:
            assert "tʰʲ" not in f.serialize_tokens(), f"OOV tʰʲ leaked into {cid}: {f.serialize_tokens()}"
    assert "tʰʲ" not in node_inv["L01"].all_active_segments

    # 4. SP-17.2c: Rule 2 pruned phantom `tʲ > tʰʲ` while KEEPING real pool-only arm `k > kʰ`!
    rt2_recomp = recomp_out[("N00->L01", "R_L01_0001")]
    assert "tʲ" not in rt2_recomp.explicit_mapping
    assert rt2_recomp.explicit_mapping == {"t": "tʰ", "k": "kʰ"}
    assert "tʰʲ" not in rt2_recomp.dsl_projection
    assert "kʰ" in rt2_recomp.dsl_projection

    # 5. SP-17.2c: Rule 3 (COALESCE) split multi-segment keys, keeping `"tʰ+j": "tɕ"` and pruning `"tʰʲ+j"`!
    rt3_recomp = recomp_out[("N00->L01", "R_L01_0002")]
    assert rt3_recomp.explicit_mapping == {"tʰ+j": "tɕ"}
    assert "tʰʲ" not in rt3_recomp.dsl_projection

    # 6. SP-17.2b: pool_shift MUST still pop source_pool_id when same_branch_borrowed_concepts returns early!
    st_skip = _ActiveBranchState(
        edge=phylo.edges[0],
        core_lexicon=dict(root_core),
        latent_pool=dict(root_pool),
        inventory=inv_root,
        templates=templates,
        prosody_cfg=cfg.prosody_tone,
        grammar=gram,
        same_branch_borrowed_concepts={"CONCEPT_001"},
    )
    res_skip = _replay_live_lexical_replacement_event(
        cid_r="CONCEPT_001",
        ta_entry=ta_ps_entry,
        ev_r=ev_ps,
        ev_edges=(),
        pre_ety="ETY_C1",
        st=st_skip,
        bid="N00->L01",
        config=cfg,
        priors=priors,
        branch_syllabify=lambda f: syllabify_word(f, grammar=gram),
    )
    assert res_skip is None
    assert "POOL_0001" not in st_skip.latent_pool
    assert set(st_skip.latent_pool.keys()) == {"POOL_0002", "POOL_0003"}


# ---------------------------------------------------------------------------
# SP-17.2 End-to-End: SYNTH_V18_FAM_04 + multi-family clean-lineage pool byte parity
# ---------------------------------------------------------------------------


def test_sp17_2_fam04_no_orphan_thj_no_phantom_arms_and_pool_byte_parity(tmp_path: Path) -> None:
    """SYNTH_V18_FAM_04 (`tonal_sinosphere`, seed=23404) + clean-lineage Track-C/Track-A pool parity."""
    orig_ta = sim_mod._run_track_a_vertical_spine
    orig_rep = sim_mod._replay_chronological

    def _run_with_pool_capture(fid: str, preset: PresetName, seed: int):
        base = SimulationConfig.from_preset(preset, family_id=fid, seed=seed)
        cfg = base.model_copy(
            update={
                "tree": base.tree.model_copy(update={"num_leaves": 6}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
                "oracle": OracleConfig(enabled=False),
            }
        )
        ta_records_box: dict[str, Any] = {}
        tc_pools_box: dict[str, dict[str, LexemeEntry]] = {}
        dropped_box: dict[str, list[str]] = {}
        borrow_branches: set[str] = set()

        def spy_ta(*args: Any, **kwargs: Any):
            res = orig_ta(*args, **kwargs)
            ta_records_box["records"] = res[0]
            return res

        def spy_rep(*args: Any, **kwargs: Any):
            if kwargs.get("record_truth", True):
                p_out: dict[str, dict[str, LexemeEntry]] = {}
                kwargs["node_pool_out"] = p_out
                res = orig_rep(*args, **kwargs)
                tc_pools_box.update(p_out)
                if kwargs.get("dropped_zero_hit_rules_out") is not None:
                    dropped_box.update(kwargs["dropped_zero_hit_rules_out"])
                for e in res[3]:
                    if e.event_kind == "borrowing":
                        borrow_branches.add(e.branch_id)
                return res
            return orig_rep(*args, **kwargs)

        sim_mod._run_track_a_vertical_spine = spy_ta  # type: ignore[assignment]
        sim_mod._replay_chronological = spy_rep  # type: ignore[assignment]
        try:
            bundle = simulate_family(cfg)
        finally:
            sim_mod._run_track_a_vertical_spine = orig_ta  # type: ignore[assignment]
            sim_mod._replay_chronological = orig_rep  # type: ignore[assignment]

        ta_recs = ta_records_box["records"]
        parent_branch = {rec.edge.child_id: bid for bid, rec in ta_recs.items()}
        parent_node = {rec.edge.child_id: rec.edge.parent_id for bid, rec in ta_recs.items()}

        def _anc_branches(nid: str) -> list[str]:
            out: list[str] = []
            cur = nid
            while cur in parent_branch:
                out.append(parent_branch[cur])
                cur = parent_node[cur]
            return out

        clean_nodes_checked = 0
        for bid, rec in sorted(ta_recs.items()):
            cid = rec.edge.child_id
            anc = _anc_branches(cid)
            if any(b in dropped_box for b in anc) or any(b in borrow_branches for b in anc):
                continue
            clean_nodes_checked += 1
            ta_pool = rec.end_latent_pool
            tc_pool = tc_pools_box[cid]
            assert set(ta_pool.keys()) == set(tc_pool.keys()), f"{fid} {cid} pool key mismatch"
            for pid in sorted(ta_pool):
                assert ta_pool[pid].model_dump_json() == tc_pool[pid].model_dump_json(), (
                    f"{fid} {cid} {pid}: Track C end_latent_pool diverged from Track A on clean lineage"
                )
        return bundle, clean_nodes_checked

    # 1. SYNTH_V18_FAM_04: L05 has 0 orphan `tʰʲ` phonemes and branch_rules.json has 0 phantom `tʲ > tʰʲ` arms.
    bundle_f4, clean_f4 = _run_with_pool_capture("SYNTH_V18_FAM_04", PresetName.TONAL_SINOSPHERE, 23404)
    exp_f4 = export_simulation_bundle(bundle_f4, tmp_path / "fam04")
    val_f4 = validate_bundle(exp_f4.bundle_root)
    assert val_f4.ok, f"FAM_04 validation failed: {val_f4.errors}"

    pl_f4 = json.loads((exp_f4.bundle_root / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    br_f4 = json.loads((exp_f4.bundle_root / "truth" / "branch_rules.json").read_text(encoding="utf-8"))
    assert "tʰʲ" not in pl_f4["node_inventories"]["L05"]
    assert "tʰʲ" not in pl_f4["node_marginal_inventories"].get("L05", [])
    for wf in bundle_f4.leaf_forms:
        if wf.variety_id == "L05":
            assert "tʰʲ" not in wf.serialize_tokens(), f"Orphan tʰʲ in L05 form: {wf.serialize_tokens()}"
    for r in br_f4["rules"]:
        assert r.get("explicit_mapping", {}).get("tʲ") != "tʰʲ", f"Phantom tʲ > tʰʲ arm in {r}"
        assert "tʰʲ" not in r["dsl_projection"], f"Phantom tʰʲ in DSL projection: {r}"

    # 2. Verify Track C end_latent_pool matches Track A end_latent_pool byte-for-byte on clean lineages!
    #    (FAM_03 icelandic_isolate and FAM_05 fusional_paradigmatic have multiple 0-drop, 0-borrow branches.)
    _, clean_f3 = _run_with_pool_capture("SYNTH_V18_FAM_03", PresetName.ICELANDIC_ISOLATE, 23303)
    assert (clean_f4 + clean_f3) >= 4


# ---------------------------------------------------------------------------
# SP-Iter17b: Phonotactic & coda-licensing eligibility guard in apply_reduplication
# ---------------------------------------------------------------------------


def _mk_affixed_word(
    morph_specs: tuple[tuple[str, MorphRole, tuple[str, ...]], ...],
    boundary_symbols: tuple[str, ...],
    *,
    form_id: str,
    variety_id: str = "N02",
    concept_id: str = "CONCEPT_052",
    cell_id: str = "prs_3sg",
    etymon_id: str = "ETY_052",
    grammar: SyllabificationGrammar | None = None,
) -> WordForm:
    """Build a multi-morph ``WordForm`` with explicit ``MorphRole``s and boundary symbols."""
    assert len(boundary_symbols) == len(morph_specs) - 1
    slots: list[SegSlot] = []
    morphs: list[Morph] = []
    boundaries: list[BoundarySlot] = []
    for m_idx, (mid, role, segs) in enumerate(morph_specs):
        morphs.append(Morph(morph_id=mid, etymon_id=etymon_id, role=role))
        for s_idx, sym in enumerate(segs):
            slots.append(
                SegSlot(
                    slot_id=f"S_{form_id}_{m_idx}_{s_idx}",
                    symbol=sym,
                    morph_id=mid,
                    origin_etymon_id=etymon_id,
                )
            )
        if m_idx < len(boundary_symbols):
            boundaries.append(
                BoundarySlot(
                    boundary_id=f"B_{form_id}_{m_idx}",
                    symbol=boundary_symbols[m_idx],  # type: ignore[arg-type]
                    after_slot_index=len(slots) - 1,
                    left_morph_id=mid,
                    right_morph_id=morph_specs[m_idx + 1][0],
                )
            )
    wf = WordForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        cell_id=cell_id,
        slots=tuple(slots),
        boundaries=tuple(boundaries),
        morphs=tuple(morphs),
        etymon_id=etymon_id,
    )
    return syllabify_word(wf, grammar=grammar or SyllabificationGrammar(max_onset=1, max_coda=1))


def test_sp17b_reduplication_rejects_coda_cluster_on_kirk_aq_but_allows_partial_cv() -> None:
    """`k i r k - a q` (`max_coda=1`): rejected for full `+`, eligible for partial_cv `-`, and checked across all paradigm cells."""
    gram_1_1 = SyllabificationGrammar(max_onset=1, max_coda=1)
    kirk_aq = _mk_affixed_word(
        (("M_ROOT", MorphRole.ROOT, ("k", "i", "r", "k")), ("M_SUF", MorphRole.SUFFIX, ("a", "q"))),
        ("-",),
        form_id="F_KIRK_AQ",
        grammar=gram_1_1,
    )
    kirik_aq = _mk_affixed_word(
        (("M_ROOT", MorphRole.ROOT, ("k", "i", "r", "i", "k")), ("M_SUF", MorphRole.SUFFIX, ("a", "q"))),
        ("-",),
        form_id="F_KIRIK_AQ",
        cell_id="prs_1sg",
        grammar=gram_1_1,
    )

    # Probe helper builds exact post-reduplication slots & boundaries.
    full_slots, full_bounds = _build_redup_slots_boundaries(kirk_aq, mode="full", boundary_symbol="+")
    assert tuple(s.symbol for s in full_slots) == ("k", "i", "r", "k", "k", "i", "r", "k", "a", "q")
    assert [(b.symbol, b.after_slot_index) for b in full_bounds] == [("+", 3), ("-", 7)]

    part_slots, part_bounds = _build_redup_slots_boundaries(kirk_aq, mode="partial_cv", boundary_symbol="-")
    assert tuple(s.symbol for s in part_slots) == ("k", "i", "k", "i", "r", "k", "a", "q")
    assert [(b.symbol, b.after_slot_index) for b in part_bounds] == [("-", 1), ("-", 5)]

    # Single-form entry (`k i r k - a q`): rejected under full `+`, eligible under partial_cv `-`.
    ent_kirk = LexemeEntry(concept_id="CONCEPT_052", pos=PartOfSpeech.VERB, citation_forms=(kirk_aq,))
    assert not _entry_eligible_for_reduplication(
        ent_kirk, mode="full", boundary_symbol="+", grammar=gram_1_1
    )
    assert _entry_eligible_for_reduplication(
        ent_kirk, mode="partial_cv", boundary_symbol="-", grammar=gram_1_1
    )
    assert _entry_eligible_for_partial_cv(ent_kirk) is True

    # Multi-cell paradigm where citation cell (`k i r i k - a q`) is legal for full `+`
    # but another cell (`k i r k - a q`) is not -> whole entry MUST be rejected for full `+`!
    par = InflectionalParadigm(
        paradigm_id="PAR_052",
        variety_id="N02",
        concept_id="CONCEPT_052",
        pos=PartOfSpeech.VERB,
        stem_etymon_id="ETY_052",
        citation_cell_id="prs_1sg",
        cells=(
            ParadigmCell(cell_id="prs_1sg", features=("PRS", "1SG"), is_citation=True, form=kirik_aq),
            ParadigmCell(cell_id="prs_3sg", features=("PRS", "3SG"), form=kirk_aq),
        ),
    )
    ent_par = LexemeEntry(
        concept_id="CONCEPT_052",
        pos=PartOfSpeech.VERB,
        citation_forms=(kirik_aq,),
        paradigm=par,
    )
    assert not _entry_eligible_for_reduplication(
        ent_par, mode="full", boundary_symbol="+", grammar=gram_1_1
    )
    assert _entry_eligible_for_reduplication(
        ent_par, mode="partial_cv", boundary_symbol="-", grammar=gram_1_1
    )

    # End-to-end apply_reduplication filters BOTH target_concept_ids=None and explicit target_concept_ids.
    lex = {"CONCEPT_052": ent_par}
    for explicit_targets in (None, ("CONCEPT_052",)):
        res_full = apply_reduplication(
            lex,
            branch_id="N02->N04",
            step_order=5,
            time_from_root_ky=0.8,
            rng=np.random.default_rng(17),
            mode="full",
            target_concept_ids=explicit_targets,
            length_modulation=False,
            grammar=gram_1_1,
        )
        assert res_full.affected_concept_ids == ()
        assert res_full.events == ()

        res_part = apply_reduplication(
            lex,
            branch_id="N02->N04",
            step_order=5,
            time_from_root_ky=0.8,
            rng=np.random.default_rng(17),
            mode="partial_cv",
            target_concept_ids=explicit_targets,
            length_modulation=False,
            grammar=gram_1_1,
        )
        assert res_part.affected_concept_ids == ("CONCEPT_052",)
        out_3sg = next(
            c.form for c in res_part.lexemes["CONCEPT_052"].paradigm.cells if c.cell_id == "prs_3sg"
        )
        assert out_3sg.serialize_tokens() == ("k", "i", "-", "k", "i", "r", "k", "-", "a", "q")


def test_sp17b_reduplication_rejects_prefix_split_onset_clusters_and_unlicensed_codas() -> None:
    """Prefix-split root-initial clusters (`a - p r i` / `a + p t i`) & unlicensed codas are rejected cleanly."""
    gram_1_1 = SyllabificationGrammar(max_onset=1, max_coda=1, sonority_sequencing=True)
    gram_2_1 = SyllabificationGrammar(max_onset=2, max_coda=1, sonority_sequencing=True)

    # 1. `a - p r i`: legal under max_onset=1 (`a p . r i`), but full `+` produces `a - p r i + p r i`
    #    whose second prosodic domain `p r i` violates `max_onset=1`!
    a_dash_pri = _mk_affixed_word(
        (("M_PREF", MorphRole.PREFIX, ("a",)), ("M_ROOT", MorphRole.ROOT, ("p", "r", "i"))),
        ("-",),
        form_id="F_A_DASH_PRI",
        concept_id="CONCEPT_010",
        grammar=gram_1_1,
    )
    ent_a_dash_pri = LexemeEntry(concept_id="CONCEPT_010", pos=PartOfSpeech.NOUN, citation_forms=(a_dash_pri,))
    assert not _entry_eligible_for_reduplication(
        ent_a_dash_pri, mode="full", boundary_symbol="+", grammar=gram_1_1
    )
    # Under max_onset=2 with SSP, `p r` is a licit rising-sonority onset -> eligible!
    assert _entry_eligible_for_reduplication(
        ent_a_dash_pri, mode="full", boundary_symbol="+", grammar=gram_2_1
    )

    # 2. `a - p t i` (flat sonority `pt`) under max_onset=2, SSP=True: `a p . t i` is clean,
    #    while `a - p t i + p t i` exposes illicit onset `p t` after `+` -> rejected!
    a_dash_pti = _mk_affixed_word(
        (("M_PREF", MorphRole.PREFIX, ("a",)), ("M_ROOT", MorphRole.ROOT, ("p", "t", "i"))),
        ("-",),
        form_id="F_A_DASH_PTI",
        concept_id="CONCEPT_011",
        grammar=gram_2_1,
    )
    ent_a_dash_pti = LexemeEntry(concept_id="CONCEPT_011", pos=PartOfSpeech.NOUN, citation_forms=(a_dash_pti,))
    assert not _entry_eligible_for_reduplication(
        ent_a_dash_pti, mode="full", boundary_symbol="+", grammar=gram_2_1
    )

    # 3. `a + p t i` (pre-existing 1 onset violation): full `+` creates `a + p t i + p t i` (2 violations > 1) -> rejected!
    a_plus_pti = _mk_affixed_word(
        (("M_PREF", MorphRole.PREFIX, ("a",)), ("M_ROOT", MorphRole.ROOT, ("p", "t", "i"))),
        ("+",),
        form_id="F_A_PLUS_PTI",
        concept_id="CONCEPT_012",
        grammar=gram_1_1,
    )
    ent_a_plus_pti = LexemeEntry(concept_id="CONCEPT_012", pos=PartOfSpeech.NOUN, citation_forms=(a_plus_pti,))
    assert not _entry_eligible_for_reduplication(
        ent_a_plus_pti, mode="full", boundary_symbol="+", grammar=gram_1_1
    )

    # 4. Unlicensed coda check (`allowed_codas=SINOSPHERE_ALLOWED_CODAS`):
    #    `k a s - a` (`k a . s a`, 0 codas) -> `k a s + k a s - a` introduces unlicensed coda `s` -> rejected!
    #    `k a m - a` (`k a . m a`, 0 codas) -> `k a m + k a m - a` introduces licensed coda `m` -> eligible!
    kas_a = _mk_affixed_word(
        (("M_ROOT", MorphRole.ROOT, ("k", "a", "s")), ("M_SUF", MorphRole.SUFFIX, ("a",))),
        ("-",),
        form_id="F_KAS_A",
        concept_id="CONCEPT_013",
        grammar=gram_1_1,
    )
    kam_a = _mk_affixed_word(
        (("M_ROOT", MorphRole.ROOT, ("k", "a", "m")), ("M_SUF", MorphRole.SUFFIX, ("a",))),
        ("-",),
        form_id="F_KAM_A",
        concept_id="CONCEPT_014",
        grammar=gram_1_1,
    )
    ent_kas = LexemeEntry(concept_id="CONCEPT_013", pos=PartOfSpeech.NOUN, citation_forms=(kas_a,))
    ent_kam = LexemeEntry(concept_id="CONCEPT_014", pos=PartOfSpeech.NOUN, citation_forms=(kam_a,))
    assert _entry_eligible_for_reduplication(
        ent_kas, mode="full", boundary_symbol="+", grammar=gram_1_1, allowed_codas=None
    )
    assert not _entry_eligible_for_reduplication(
        ent_kas,
        mode="full",
        boundary_symbol="+",
        grammar=gram_1_1,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
    )
    assert _entry_eligible_for_reduplication(
        ent_kam,
        mode="full",
        boundary_symbol="+",
        grammar=gram_1_1,
        allowed_codas=SINOSPHERE_ALLOWED_CODAS,
    )


def test_sp17b_fusional_paradigmatic_seed24505_strict_validation_zero_errors_zero_warnings(
    tmp_path: Path,
) -> None:
    """End-to-end `fusional_paradigmatic` seed=24505 (6 leaves, 80 concepts, light_default, paradigms, blind) passes with 0 errors & 0 warnings."""
    base = SimulationConfig.from_preset(
        PresetName.FUSIONAL_PARADIGMATIC,
        family_id="SYNTH_V18_SEED24505",
        seed=24505,
    )
    cfg = base.model_copy(
        update={
            "tree": base.tree.model_copy(update={"num_leaves": 6}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 80}),
            "morphology": base.morphology.model_copy(update={"export_paradigms": True}),
            "noise": NoiseConfig(level=NoiseLevel.LIGHT_DEFAULT),
            "oracle": OracleConfig(enabled=False),
        }
    )
    bundle = simulate_family(cfg)
    exp = export_simulation_bundle(bundle, tmp_path, blind_leaf_bundle=True)
    val = validate_bundle(exp.bundle_root, strict_dir_name=True)
    assert val.ok, f"seed=24505 validation failed: {val.errors}"
    assert val.errors == ()
    assert val.warnings == ()
